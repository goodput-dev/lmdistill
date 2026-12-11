use crate::config::Config;
use anyhow::{Context, Result};
use nix::sys::signal::{self, Signal};
use nix::unistd::{fork, getpid, ForkResult};
use std::collections::HashMap;

/// Run in all-in-one mode - fork proxy + worker processes
pub async fn run_all_in_one_mode(bind: &str, num_workers: usize, config: Config) -> Result<()> {
    tracing::info!("Starting LMDistill in ALL-IN-ONE mode...");
    tracing::info!("Bind address: {}", bind);
    tracing::info!("Number of workers: {}", num_workers);
    tracing::info!("Storage path: {}", config.storage.metadata_path);

    // Parent process tracking
    let parent_pid = getpid();
    let mut child_pids = HashMap::new();

    tracing::info!("Master process PID: {}", parent_pid);

    // Fork proxy process
    match unsafe { fork() }.context("Failed to fork proxy process")? {
        ForkResult::Parent { child } => {
            tracing::info!("Forked proxy process: PID {}", child);
            child_pids.insert("proxy".to_string(), child);
        }
        ForkResult::Child => {
            // Child process - run proxy
            tracing::info!("Running as proxy process (PID: {})", getpid());
            return run_proxy_in_subprocess(bind, config.clone()).await;
        }
    }

    // Fork worker processes
    for i in 0..num_workers {
        match unsafe { fork() }.context(format!("Failed to fork worker {}", i))? {
            ForkResult::Parent { child } => {
                tracing::info!("Forked worker {} process: PID {}", i, child);
                child_pids.insert(format!("worker-{}", i), child);
            }
            ForkResult::Child => {
                // Child process - run worker
                tracing::info!("Running as worker {} process (PID: {})", i, getpid());
                return run_worker_in_subprocess(i, config.clone()).await;
            }
        }
    }

    // Parent process - monitor children
    tracing::info!("All processes forked successfully");
    tracing::info!("Child PIDs: {:?}", child_pids.values().collect::<Vec<_>>());

    // Wait for CTRL+C
    tokio::signal::ctrl_c().await?;
    tracing::info!("Received shutdown signal, terminating children...");

    // Send SIGTERM to all children
    for (name, pid) in &child_pids {
        tracing::info!("Sending SIGTERM to {} (PID: {})", name, pid);
        if let Err(e) = signal::kill(*pid, Signal::SIGTERM) {
            tracing::error!("Failed to send SIGTERM to {}: {}", name, e);
        }
    }

    // Give children 5 seconds to shutdown gracefully
    tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;

    // Force kill any remaining children
    for (name, pid) in &child_pids {
        match signal::kill(*pid, Signal::SIGKILL) {
            Ok(_) => tracing::info!("Force killed {} (PID: {})", name, pid),
            Err(_) => {
                // Process already exited, that's fine
            }
        }
    }

    tracing::info!("All child processes terminated");
    Ok(())
}

/// Run proxy in subprocess
async fn run_proxy_in_subprocess(bind: &str, config: Config) -> Result<()> {
    // Setup signal handler for graceful shutdown
    tokio::select! {
        result = super::proxy::run_proxy_mode(bind, config) => {
            result
        }
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("Proxy subprocess received shutdown signal");
            Ok(())
        }
    }
}

/// Run worker in subprocess
async fn run_worker_in_subprocess(worker_id: usize, config: Config) -> Result<()> {
    // Setup signal handler for graceful shutdown
    let worker_type = match worker_id % 4 {
        0 => crate::cli::WorkerType::Cluster,
        1 => crate::cli::WorkerType::Judge,
        2 => crate::cli::WorkerType::Finetune,
        3 => crate::cli::WorkerType::Snapshot,
        _ => crate::cli::WorkerType::All,
    };

    tokio::select! {
        result = super::worker::run_worker_mode(worker_type, "127.0.0.1:8000", config) => {
            result
        }
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("Worker subprocess {} received shutdown signal", worker_id);
            Ok(())
        }
    }
}
