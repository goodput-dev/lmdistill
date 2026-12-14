use super::init::initialize_tenants;
use crate::app_state::AppState;
use crate::config::Config;
use crate::config_watcher::ConfigWatcher;
use actix_web::{middleware, web, App, HttpServer};
use anyhow::Result;
use lmdistill_plugin::PluginEngine;
use lmdistill_router::{EmbeddingService, SemanticRouter};
use lmdistill_storage::{MetadataStore, ObservationStore, SledBackend};
use std::path::PathBuf;
use std::sync::Arc;

/// Run in proxy mode with optional config file path for hot-reload
pub async fn run_proxy_mode_with_config_path(
    bind: &str,
    config: Config,
    config_path: Option<PathBuf>,
) -> Result<()> {
    tracing::info!("Starting LMDistill in PROXY mode...");
    tracing::info!("Bind address: {}", bind);

    let app_state = build_app_state(&config).await?;
    serve(bind, app_state, config_path).await
}

/// Open storage and build every service the proxy needs. The returned state owns the
/// only handle on the sled database, so anything else in the process (such as the
/// all-in-one workers) must reuse its stores rather than open the database again.
pub async fn build_app_state(config: &Config) -> Result<Arc<AppState>> {
    // Initialize storage
    tracing::info!("Initializing storage at: {}", config.storage.metadata_path);
    let backend = Arc::new(SledBackend::new(&config.storage.metadata_path)?);

    let metadata_store = Arc::new(MetadataStore::new(
        Arc::clone(&backend) as Arc<dyn lmdistill_storage::backend::StorageBackend>
    ));
    let observation_store = Arc::new(ObservationStore::new(
        Arc::clone(&backend) as Arc<dyn lmdistill_storage::backend::StorageBackend>
    ));

    // Initialize tenants from config
    initialize_tenants(&metadata_store, config).await?;

    // Initialize embedding service
    tracing::info!(
        "Initializing embedding service (fastembed, cache size: {})...",
        config.routing.embedding_cache_size
    );
    let embeddings = Arc::new(EmbeddingService::new(config.routing.embedding_cache_size)?);

    // Initialize semantic router
    let router = Arc::new(SemanticRouter::new(
        Arc::clone(&embeddings),
        Arc::clone(&metadata_store),
    ));

    // Add routing patterns from config
    if !config.routing.patterns.is_empty() {
        tracing::info!(
            "Loading {} routing patterns...",
            config.routing.patterns.len()
        );
        let patterns: Vec<_> = config
            .routing
            .patterns
            .iter()
            .map(|p| (p.name.clone(), p.pattern.clone(), p.model.clone()))
            .collect();

        if let Err(e) = router.add_patterns(patterns) {
            tracing::error!("Failed to load routing patterns: {}", e);
        } else {
            tracing::info!("Routing patterns loaded successfully");
        }
    }

    // Initialize plugin engine
    let plugin_engine = Arc::new(PluginEngine::new());

    // Load plugins if enabled
    if config.plugins.enabled {
        tracing::info!("Loading {} plugin scripts...", config.plugins.paths.len());
        for path in &config.plugins.paths {
            let name = std::path::Path::new(path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown");

            if let Err(e) = plugin_engine.load_script(name, path) {
                tracing::error!("Failed to load plugin {}: {}", name, e);
            } else {
                tracing::info!("Loaded plugin: {}", name);
            }
        }

        // Attach loaded scripts to hooks: `hooks: { pre_route: [script_name] }`, where the
        // script name is the file stem and the script defines a function named after the hook.
        for (hook_name, scripts) in &config.plugins.hooks {
            let Some(hook) = lmdistill_plugin::HookType::from_name(hook_name) else {
                tracing::error!("Unknown hook '{}' in plugins.hooks", hook_name);
                continue;
            };
            for script in scripts {
                // Accept the older `script::function` form; the function is always the hook name.
                let script = script.split("::").next().unwrap_or(script).to_string();
                tracing::info!("Registered plugin '{}' for hook {}", script, hook_name);
                plugin_engine.register_hook(hook, script);
            }
        }
    }

    // Create app state
    let app_state = Arc::new(AppState::new(
        metadata_store,
        observation_store,
        router,
        embeddings,
        plugin_engine,
    ));

    tracing::info!("All services initialized");

    Ok(app_state)
}

/// Serve the OpenAI-compatible and management API until the server is stopped.
pub async fn serve(
    bind: &str,
    app_state: Arc<AppState>,
    config_path: Option<PathBuf>,
) -> Result<()> {
    // Start configuration hot-reload watcher if config path is provided
    if let Some(ref config_file) = config_path {
        let watcher = ConfigWatcher::new(config_file.to_string_lossy().to_string());
        match watcher.watch(Arc::clone(&app_state)).await {
            Ok(()) => {
                tracing::info!("Configuration hot-reload enabled");
            }
            Err(e) => {
                tracing::warn!("Failed to start config watcher: {}", e);
            }
        }
    } else {
        tracing::info!("Configuration hot-reload disabled (no config path provided)");
    }

    tracing::info!("Starting HTTP server on {}", bind);

    // Start HTTP server
    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(Arc::clone(&app_state)))
            .wrap(middleware::Logger::default())
            .wrap(middleware::Compress::default())
            // OpenAI-compatible API endpoints
            .route(
                "/v1/chat/completions",
                web::post().to(crate::handlers::chat_completions),
            )
            .route("/v1/models", web::get().to(crate::handlers::list_models))
            // Health and metrics
            .route("/health", web::get().to(crate::handlers::health))
            .route("/metrics", web::get().to(crate::handlers::metrics))
            // Management API endpoints
            .route(
                "/api/clusters",
                web::get().to(crate::management_handlers::list_clusters),
            )
            .route(
                "/api/clusters/{cluster_id}",
                web::get().to(crate::management_handlers::get_cluster),
            )
            .route(
                "/api/clusters/{cluster_id}",
                web::delete().to(crate::management_handlers::delete_cluster),
            )
            .route(
                "/api/clusters/trigger",
                web::post().to(crate::management_handlers::trigger_clustering),
            )
            .route(
                "/api/observations/export",
                web::get().to(crate::management_handlers::export_observations),
            )
            .route(
                "/api/tenants",
                web::get().to(crate::management_handlers::list_tenants),
            )
            .route(
                "/api/tenants/{tenant_id}",
                web::get().to(crate::management_handlers::get_tenant),
            )
            .route(
                "/api/stats/ab-testing",
                web::get().to(crate::management_handlers::ab_testing_stats),
            )
            // Plugin management API endpoints
            .route(
                "/api/plugins",
                web::get().to(crate::management_handlers::list_plugins),
            )
            .route(
                "/api/plugins",
                web::post().to(crate::management_handlers::load_plugin),
            )
            .route(
                "/api/plugins/{name}/reload",
                web::post().to(crate::management_handlers::reload_plugin),
            )
            .route(
                "/api/plugins/{name}",
                web::delete().to(crate::management_handlers::unload_plugin),
            )
    })
    .bind(bind)?
    .run()
    .await?;

    Ok(())
}
