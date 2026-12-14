use crate::app_state::AppState;
use crate::config::Config;
use anyhow::{Context, Result};
use notify::{Event, EventKind, RecursiveMode, Watcher};
use std::path::Path;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Configuration reload event
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum ConfigEvent {
    Reloaded(Box<Config>),
    Error(String),
}

/// Configuration file watcher
pub struct ConfigWatcher {
    config_path: String,
}

impl ConfigWatcher {
    pub fn new(config_path: String) -> Self {
        Self { config_path }
    }

    /// Start watching the configuration file for changes
    pub async fn watch(&self, app_state: Arc<AppState>) -> Result<()> {
        let config_path = self.config_path.clone();
        let path = Path::new(&config_path);

        if !path.exists() {
            tracing::warn!(
                "Config file {} does not exist, hot-reload disabled",
                config_path
            );
            return Ok(());
        }

        tracing::info!(
            "Starting configuration hot-reload watcher for: {}",
            config_path
        );

        // Create a channel for file system events
        let (tx, mut rx) = mpsc::channel::<Result<Event>>(100);

        // Create a watcher
        // notify calls this from its own thread, outside the Tokio runtime, so it must
        // not spawn tasks; a blocking send hands the event to the async handler below.
        let mut watcher = notify::recommended_watcher(move |res: Result<Event, notify::Error>| {
            let _ = tx.blocking_send(res.map_err(|e| anyhow::anyhow!("Watch error: {}", e)));
        })?;

        // Watch the config file's parent directory ("." for a bare file name)
        let watch_path = if path.is_file() {
            match path.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => parent,
                _ => Path::new("."),
            }
        } else {
            path
        };

        watcher
            .watch(watch_path, RecursiveMode::NonRecursive)
            .context("Failed to start file watcher")?;

        tracing::info!("Watching directory: {:?}", watch_path);

        // Spawn a task to handle file change events
        let config_path_for_handler = config_path.clone();
        tokio::spawn(async move {
            // Keep watcher alive
            let _watcher = watcher;

            while let Some(event_result) = rx.recv().await {
                match event_result {
                    Ok(event) => {
                        // Filter for modify events on our config file
                        if Self::is_config_modified(&event, &config_path_for_handler) {
                            tracing::info!("Configuration file changed, reloading...");

                            // Add a small delay to ensure file write is complete
                            tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

                            match Self::reload_config(&config_path_for_handler, &app_state).await {
                                Ok(()) => {
                                    tracing::info!("Configuration reloaded successfully");
                                }
                                Err(e) => {
                                    tracing::error!("Failed to reload configuration: {}", e);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        tracing::error!("File watcher error: {}", e);
                    }
                }
            }

            tracing::warn!("Configuration watcher stopped");
        });

        Ok(())
    }

    /// Check if the event is a modification of our config file
    fn is_config_modified(event: &Event, config_path: &str) -> bool {
        match event.kind {
            EventKind::Modify(_) | EventKind::Create(_) => {
                // Check if any of the paths match our config file
                event.paths.iter().any(|p| {
                    p.to_str()
                        .map(|s| {
                            s.ends_with(
                                Path::new(config_path)
                                    .file_name()
                                    .unwrap()
                                    .to_str()
                                    .unwrap(),
                            )
                        })
                        .unwrap_or(false)
                })
            }
            _ => false,
        }
    }

    /// Reload configuration and update application state
    async fn reload_config(config_path: &str, app_state: &Arc<AppState>) -> Result<()> {
        // Load new configuration
        let new_config = Config::from_file(Path::new(config_path))
            .context("Failed to load new configuration")?;

        tracing::debug!(
            "Loaded new configuration: {} tenants, {} routing patterns",
            new_config.tenants.len(),
            new_config.routing.patterns.len()
        );

        // Update tenants
        for (tenant_id, tenant_config) in &new_config.tenants {
            let tenant = new_config.to_tenant_config(tenant_id, tenant_config);
            app_state
                .metadata_store
                .set_tenant(&tenant)
                .context("Failed to update tenant")?;
            tracing::debug!("Updated tenant: {}", tenant_id);
        }

        // Update routing patterns
        if !new_config.routing.patterns.is_empty() {
            let patterns: Vec<_> = new_config
                .routing
                .patterns
                .iter()
                .map(|p| (p.name.clone(), p.pattern.clone(), p.model.clone()))
                .collect();

            app_state
                .router
                .add_patterns(patterns)
                .context("Failed to update routing patterns")?;

            tracing::info!(
                "Updated {} routing patterns",
                new_config.routing.patterns.len()
            );
        }

        // Note: We don't reload plugins on hot-reload as they might have state
        // Plugins should be reloaded manually or on restart

        tracing::info!(
            "Configuration hot-reload complete: {} tenants, {} patterns",
            new_config.tenants.len(),
            new_config.routing.patterns.len()
        );

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_watcher_creation() {
        let watcher = ConfigWatcher::new("config.yaml".to_string());
        assert_eq!(watcher.config_path, "config.yaml");
    }
}
