use clap::{Parser, Subcommand};
use std::path::PathBuf;

/// LMDistill - Automated LLM Model Distillation Proxy
#[derive(Parser, Debug)]
#[command(name = "lmdistill")]
#[command(version, about, long_about = None)]
pub struct Cli {
    /// Configuration file path
    #[arg(short, long, default_value = "config.yaml", env = "LMDISTILL_CONFIG")]
    pub config: PathBuf,

    /// Log level
    #[arg(short, long, default_value = "info", env = "RUST_LOG")]
    pub log_level: String,

    /// API URL for management commands
    #[arg(
        short,
        long,
        default_value = "http://127.0.0.1:8000",
        env = "LMDISTILL_API_URL"
    )]
    pub api_url: String,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Run proxy server only
    Proxy {
        /// Bind address
        #[arg(short, long, default_value = "127.0.0.1:8000")]
        bind: String,
    },

    /// Run worker only
    Worker {
        /// Worker type: cluster, judge, finetune, snapshot, all
        #[arg(short, long, default_value = "all")]
        worker_type: WorkerType,

        /// Proxy address (informational; the worker reads storage directly)
        #[arg(short, long, default_value = "127.0.0.1:8000")]
        proxy: String,

        /// Seconds between clustering runs (the first run starts immediately)
        #[arg(long, default_value_t = 300)]
        cluster_interval: u64,
    },

    /// Run the proxy and background workers in one process
    AllInOne {
        /// Bind address for proxy
        #[arg(short, long, default_value = "127.0.0.1:8000")]
        bind: String,

        /// Number of workers to start, in order: cluster, judge, finetune, snapshot
        #[arg(short, long, default_value = "2")]
        num_workers: usize,

        /// Seconds between clustering runs (the first run starts immediately)
        #[arg(long, default_value_t = 300)]
        cluster_interval: u64,
    },

    /// Cluster management commands
    Cluster {
        #[command(subcommand)]
        action: ClusterAction,
    },

    /// Plugin management commands
    Plugin {
        #[command(subcommand)]
        action: PluginAction,
    },

    /// Export captured observations as JSON Lines (input for `lmdistill train dataset import`)
    Export {
        /// Tenant ID
        #[arg(short, long, default_value = "default")]
        tenant: String,

        /// Only the most recent N observations
        #[arg(long)]
        limit: Option<usize>,

        /// Output file (default: stdout)
        #[arg(short, long)]
        output: Option<PathBuf>,
    },

    /// Train students on hosted services (runs the Python `lmdistill-train`)
    #[command(disable_help_flag = true)]
    Train {
        /// Arguments passed to `lmdistill-train`, e.g. `--backend tinker --config exp.yaml`
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
}

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum WorkerType {
    /// Clustering worker (HDBSCAN)
    Cluster,
    /// Judge worker (LLM-as-Judge)
    Judge,
    /// Fine-tuning orchestrator
    Finetune,
    /// Snapshot exporter
    Snapshot,
    /// All worker types
    All,
}

#[derive(Subcommand, Debug)]
pub enum ClusterAction {
    /// List all clusters for a tenant
    List {
        /// Tenant ID
        #[arg(short, long)]
        tenant: String,
    },

    /// Show cluster details
    Show {
        /// Tenant ID
        #[arg(short, long)]
        tenant: String,

        /// Cluster ID
        #[arg(short, long)]
        cluster: String,
    },

    /// Run clustering analysis
    Analyze {
        /// Tenant ID
        #[arg(short, long)]
        tenant: String,
    },

    /// Delete a cluster
    Delete {
        /// Tenant ID
        #[arg(short, long)]
        tenant: String,

        /// Cluster ID
        #[arg(short, long)]
        cluster: String,
    },
}

#[derive(Subcommand, Debug)]
pub enum PluginAction {
    /// List loaded plugins
    List,

    /// Load a plugin script
    Load {
        /// Plugin name
        #[arg(short, long)]
        name: String,

        /// Plugin script path
        #[arg(short, long)]
        path: PathBuf,

        /// Hook type to register
        #[arg(short = 'k', long)]
        hook: String,
    },

    /// Reload a plugin (hot reload)
    Reload {
        /// Plugin name
        #[arg(short, long)]
        name: String,
    },

    /// Unload a plugin
    Unload {
        /// Plugin name
        #[arg(short, long)]
        name: String,
    },
}
