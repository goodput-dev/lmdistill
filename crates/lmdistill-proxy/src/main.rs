mod app_state;
mod cli;
mod cli_handlers;
mod config;
mod config_watcher;
mod handlers;
mod management_handlers;
mod metrics;
mod modes;
mod providers;

use anyhow::Result;
use clap::Parser;
use cli::{Cli, Commands};
use std::time::Duration;

#[actix_web::main]
async fn main() -> Result<()> {
    // Parse CLI arguments
    let cli = Cli::parse();

    // `lmdistill train ...` hands over to the Python training CLI before any setup.
    if let Commands::Train { args } = &cli.command {
        std::process::exit(cli_handlers::run_train(args));
    }

    // Initialize tracing
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(&cli.log_level)),
        )
        .init();

    tracing::info!("LMDistill - Automated LLM Model Distillation");
    tracing::info!("Version: {}", env!("CARGO_PKG_VERSION"));

    // Initialize Prometheus metrics
    if let Err(e) = metrics::init_metrics() {
        tracing::warn!("Failed to initialize metrics: {}", e);
    } else {
        tracing::info!("Prometheus metrics initialized");
    }

    // Load configuration
    let config = if cli.config.exists() {
        tracing::info!("Loading config from: {}", cli.config.display());
        config::Config::from_file(&cli.config)?
    } else {
        tracing::warn!("Config file not found, using defaults");
        config::Config {
            server: Default::default(),
            storage: Default::default(),
            routing: Default::default(),
            plugins: Default::default(),
            tenants: Default::default(),
        }
    };

    // Execute command
    match cli.command {
        Commands::Proxy { bind } => {
            let config_path = if cli.config.exists() {
                Some(cli.config)
            } else {
                None
            };
            modes::run_proxy_mode_with_config_path(&bind, config, config_path).await?;
        }

        Commands::Worker {
            worker_type,
            proxy,
            cluster_interval,
        } => {
            let interval = Duration::from_secs(cluster_interval.max(1));
            modes::run_worker_mode(worker_type, &proxy, config, interval).await?;
        }

        Commands::AllInOne {
            bind,
            num_workers,
            cluster_interval,
        } => {
            let config_path = cli.config.exists().then_some(cli.config);
            let interval = Duration::from_secs(cluster_interval.max(1));
            modes::run_all_in_one_mode(&bind, num_workers, interval, config, config_path).await?;
        }

        Commands::Cluster { action } => {
            tracing::info!("Cluster command: {:?}", action);
            cli_handlers::handle_cluster_command(action, &cli.api_url).await?;
        }

        Commands::Plugin { action } => {
            tracing::info!("Plugin command: {:?}", action);
            cli_handlers::handle_plugin_command(action, &cli.api_url).await?;
        }

        Commands::Export {
            tenant,
            limit,
            output,
        } => {
            cli_handlers::export_observations(&tenant, limit, output.as_deref(), &cli.api_url)
                .await?;
        }

        Commands::Train { .. } => unreachable!("handled before setup"),
    }

    Ok(())
}
