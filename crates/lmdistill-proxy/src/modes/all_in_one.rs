use crate::cli::WorkerType;
use crate::config::Config;
use anyhow::Result;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// Worker kinds started by `all-in-one`, in order: `--num-workers N` starts the first N.
const WORKER_ORDER: [WorkerType; 4] = [
    WorkerType::Cluster,
    WorkerType::Judge,
    WorkerType::Finetune,
    WorkerType::Snapshot,
];

/// Run the proxy and background workers in one process.
///
/// Everything shares a single storage handle: sled allows only one process per database,
/// so the proxy and the workers must live in the same process to see the same data.
pub async fn run_all_in_one_mode(
    bind: &str,
    num_workers: usize,
    cluster_interval: Duration,
    config: Config,
    config_path: Option<PathBuf>,
) -> Result<()> {
    tracing::info!("Starting LMDistill in ALL-IN-ONE mode...");
    tracing::info!("Bind address: {}", bind);
    tracing::info!("Storage path: {}", config.storage.metadata_path);

    let app_state = super::proxy::build_app_state(&config).await?;

    let n = num_workers.min(WORKER_ORDER.len());
    if num_workers > WORKER_ORDER.len() {
        tracing::warn!(
            "--num-workers {} is more than the {} worker kinds; starting {}",
            num_workers,
            WORKER_ORDER.len(),
            n
        );
    }
    let kinds = &WORKER_ORDER[..n];
    tracing::info!("Starting {} in-process workers: {:?}", n, kinds);

    for kind in kinds {
        let kind = *kind;
        let metadata_store = Arc::clone(&app_state.metadata_store);
        let observation_store = Arc::clone(&app_state.observation_store);
        let embeddings = Arc::clone(&app_state.embeddings);
        let router = Arc::clone(&app_state.router);
        tokio::spawn(async move {
            let name = format!("{:?}", kind);
            if let Err(e) = super::worker::run_workers(
                kind,
                metadata_store,
                observation_store,
                embeddings,
                Some(router),
                cluster_interval,
            )
            .await
            {
                tracing::error!("{} worker stopped: {}", name, e);
            }
        });
    }

    // The HTTP server stops on Ctrl-C / SIGTERM; the worker tasks end with the runtime.
    super::proxy::serve(bind, app_state, config_path).await?;
    tracing::info!("All-in-one shutdown complete");
    Ok(())
}
