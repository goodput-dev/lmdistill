mod providers;
mod handlers;
mod management_handlers;
mod metrics;
mod app_state;
mod cli;
mod modes;
mod config;
mod config_watcher;

use clap::Parser;
use anyhow::Result;
use cli::{Cli, Commands};

#[actix_web::main]
async fn main() -> Result<()> {
    // Parse CLI arguments
    let cli = Cli::parse();

    // Initialize tracing
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(&cli.log_level))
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

        Commands::Worker { worker_type, proxy } => {
            modes::run_worker_mode(worker_type, &proxy, config).await?;
        }

        Commands::AllInOne { bind, num_workers } => {
            modes::run_all_in_one_mode(&bind, num_workers, config).await?;
        }

        Commands::Cluster { action } => {
            tracing::info!("Cluster command: {:?}", action);
            // TODO: Implement cluster management
            println!("Cluster management not yet implemented");
        }

        Commands::Plugin { action } => {
            tracing::info!("Plugin command: {:?}", action);
            // TODO: Implement plugin management
            println!("Plugin management not yet implemented");
        }
    }

    Ok(())
}
