use crate::app_state::AppState;
use actix_web::{web, Error as ActixError, HttpResponse};
use lmdistill_core::TenantId;
use lmdistill_worker::ClusteringWorker;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Response for cluster list
#[derive(Debug, Serialize, Deserialize)]
pub struct ClusterListResponse {
    pub clusters: Vec<ClusterInfo>,
    pub total: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ClusterInfo {
    pub id: String,
    pub label: String,
    pub size: usize,
    pub complexity_score: f32,
    pub recommended_model: String,
    pub estimated_savings: f64,
    pub priority_score: f32,
    pub keywords: Vec<String>,
}

/// Response for tenant list
#[derive(Debug, Serialize)]
pub struct TenantListResponse {
    pub tenants: Vec<TenantInfo>,
    pub total: usize,
}

#[derive(Debug, Serialize)]
pub struct TenantInfo {
    pub id: String,
    pub name: String,
    pub mode: String,
    pub routing_enabled: bool,
}

/// Request to trigger clustering
#[derive(Debug, Serialize, Deserialize)]
pub struct TriggerClusteringRequest {
    pub tenant_id: String,
}

/// Response for triggered clustering
#[derive(Debug, Serialize)]
pub struct TriggerClusteringResponse {
    pub status: String,
    pub message: String,
    pub tenant_id: String,
}

/// Stats response for A/B testing
#[derive(Debug, Serialize)]
pub struct ABTestingStatsResponse {
    pub tenant_id: String,
    pub total_requests: usize,
    pub routing_breakdown: RoutingBreakdown,
    pub performance_metrics: PerformanceMetrics,
}

#[derive(Debug, Serialize)]
pub struct RoutingBreakdown {
    pub pattern_routed: usize,
    pub embedding_routed: usize,
    pub fallback: usize,
    pub bypass: usize,
}

#[derive(Debug, Serialize)]
pub struct PerformanceMetrics {
    pub avg_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p99_latency_ms: f64,
}

/// Query for exporting captured observations
#[derive(Debug, Deserialize)]
pub struct ExportQuery {
    pub tenant_id: String,
    /// Most recent N observations (default: all)
    pub limit: Option<usize>,
}

/// GET /api/observations/export
/// Captured observations for a tenant as JSON Lines (one `ObservationEnvelope`
/// per line, oldest first). `lmdistill train dataset import` reads this format.
pub async fn export_observations(
    query: web::Query<ExportQuery>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let tenant_id = TenantId::new(&query.tenant_id);
    let mut observations = state
        .observation_store
        .get_recent(&tenant_id, query.limit.unwrap_or(usize::MAX))
        .map_err(actix_web::error::ErrorInternalServerError)?;
    observations.reverse();

    let mut body = Vec::new();
    for observation in &observations {
        serde_json::to_writer(&mut body, observation)
            .map_err(actix_web::error::ErrorInternalServerError)?;
        body.push(b'\n');
    }

    Ok(HttpResponse::Ok()
        .content_type("application/x-ndjson")
        .insert_header(("x-lmdistill-count", observations.len().to_string()))
        .body(body))
}

/// GET /api/clusters
/// List all discovered clusters for a tenant
pub async fn list_clusters(
    query: web::Query<TenantQuery>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let tenant_id = TenantId::new(&query.tenant_id);

    let clusters = state
        .metadata_store
        .list_clusters(&tenant_id)
        .map_err(actix_web::error::ErrorInternalServerError)?;

    let cluster_infos: Vec<ClusterInfo> = clusters
        .iter()
        .map(|c| ClusterInfo {
            id: c.id.clone(),
            label: c.label.clone(),
            size: c.size,
            complexity_score: c.complexity_score,
            recommended_model: c.recommended_model.clone(),
            estimated_savings: c.estimated_savings,
            priority_score: c.priority_score,
            keywords: c.keywords.clone(),
        })
        .collect();

    let total = cluster_infos.len();

    Ok(HttpResponse::Ok().json(ClusterListResponse {
        clusters: cluster_infos,
        total,
    }))
}

/// GET /api/clusters/:cluster_id
/// Get detailed information about a specific cluster
pub async fn get_cluster(
    path: web::Path<(String,)>,
    query: web::Query<TenantQuery>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let cluster_id = &path.0;
    let tenant_id = TenantId::new(&query.tenant_id);

    let cluster = state
        .metadata_store
        .get_cluster(&tenant_id, cluster_id)
        .map_err(actix_web::error::ErrorInternalServerError)?
        .ok_or_else(|| actix_web::error::ErrorNotFound("Cluster not found"))?;

    Ok(HttpResponse::Ok().json(cluster))
}

/// DELETE /api/clusters/:cluster_id
/// Delete one discovered cluster for a tenant
pub async fn delete_cluster(
    path: web::Path<(String,)>,
    query: web::Query<TenantQuery>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let cluster_id = &path.0;
    let tenant_id = TenantId::new(&query.tenant_id);

    state
        .metadata_store
        .get_cluster(&tenant_id, cluster_id)
        .map_err(actix_web::error::ErrorInternalServerError)?
        .ok_or_else(|| actix_web::error::ErrorNotFound("Cluster not found"))?;
    state
        .metadata_store
        .delete_cluster(&tenant_id, cluster_id)
        .map_err(actix_web::error::ErrorInternalServerError)?;

    tracing::info!("Deleted cluster {} for tenant {}", cluster_id, tenant_id.0);
    Ok(HttpResponse::Ok().json(serde_json::json!({
        "status": "deleted",
        "cluster_id": cluster_id,
        "tenant_id": query.tenant_id,
    })))
}

/// POST /api/clusters/trigger
/// Trigger clustering analysis for a tenant
pub async fn trigger_clustering(
    body: web::Json<TriggerClusteringRequest>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let tenant_id = TenantId::new(&body.tenant_id);

    // Verify tenant exists
    state
        .metadata_store
        .get_tenant(&tenant_id)
        .map_err(actix_web::error::ErrorInternalServerError)?
        .ok_or_else(|| actix_web::error::ErrorNotFound("Tenant not found"))?;

    // Spawn clustering job in background
    let metadata_store = Arc::clone(&state.metadata_store);
    let observation_store = Arc::clone(&state.observation_store);
    let embeddings = Arc::clone(&state.embeddings);
    let router = Arc::clone(&state.router);
    let tenant_id_clone = tenant_id.clone();

    tokio::spawn(async move {
        tracing::info!("Starting clustering job for tenant: {}", tenant_id_clone.0);

        let worker = ClusteringWorker::new(metadata_store.clone(), observation_store, embeddings);

        match worker.process_job(tenant_id_clone.clone()).await {
            Ok(()) => {
                tracing::info!("Clustering completed for tenant {}", tenant_id_clone.0);

                // Fetch the newly created clusters from metadata store
                match metadata_store.list_clusters(&tenant_id_clone) {
                    Ok(clusters) => {
                        tracing::info!("Updating router index with {} clusters", clusters.len());
                        if let Err(e) = router.update_cluster_index(&tenant_id_clone, clusters) {
                            tracing::error!("Failed to update cluster index: {}", e);
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to list clusters for router update: {}", e);
                    }
                }
            }
            Err(e) => {
                tracing::error!("Clustering failed for tenant {}: {}", tenant_id_clone.0, e);
            }
        }
    });

    tracing::info!("Clustering job queued for tenant: {}", body.tenant_id);

    Ok(HttpResponse::Ok().json(TriggerClusteringResponse {
        status: "accepted".to_string(),
        message: "Clustering job started in background".to_string(),
        tenant_id: body.tenant_id.clone(),
    }))
}

/// GET /api/tenants
/// List all tenants
pub async fn list_tenants(state: web::Data<Arc<AppState>>) -> Result<HttpResponse, ActixError> {
    let tenants = state
        .metadata_store
        .list_tenants()
        .map_err(actix_web::error::ErrorInternalServerError)?;

    let tenant_infos: Vec<TenantInfo> = tenants
        .iter()
        .map(|t| TenantInfo {
            id: t.id.0.clone(),
            name: t.name.clone(),
            mode: format!("{:?}", t.mode),
            routing_enabled: t.routing_enabled,
        })
        .collect();

    let total = tenant_infos.len();

    Ok(HttpResponse::Ok().json(TenantListResponse {
        tenants: tenant_infos,
        total,
    }))
}

/// GET /api/tenants/:tenant_id
/// Get detailed tenant configuration
pub async fn get_tenant(
    path: web::Path<(String,)>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let tenant_id = TenantId::new(&path.0);

    let tenant = state
        .metadata_store
        .get_tenant(&tenant_id)
        .map_err(actix_web::error::ErrorInternalServerError)?
        .ok_or_else(|| actix_web::error::ErrorNotFound("Tenant not found"))?;

    // Redact sensitive information (API keys)
    let sanitized = serde_json::json!({
        "id": tenant.id.0,
        "name": tenant.name,
        "mode": tenant.mode,
        "routing_enabled": tenant.routing_enabled,
        "routing_threshold": tenant.routing_threshold,
        "redaction_policy": tenant.redaction_policy,
        "created_at": tenant.created_at,
        "updated_at": tenant.updated_at,
        "providers": tenant.provider_credentials.keys().collect::<Vec<_>>(),
    });

    Ok(HttpResponse::Ok().json(sanitized))
}

/// GET /api/stats/ab-testing
/// Get A/B testing statistics for a tenant
pub async fn ab_testing_stats(
    query: web::Query<TenantQuery>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let tenant_id = TenantId::new(&query.tenant_id);

    // Verify tenant exists
    state
        .metadata_store
        .get_tenant(&tenant_id)
        .map_err(actix_web::error::ErrorInternalServerError)?
        .ok_or_else(|| actix_web::error::ErrorNotFound("Tenant not found"))?;

    // Get recent observations to compute stats
    let observations = state
        .observation_store
        .get_recent(&tenant_id, 1000)
        .map_err(actix_web::error::ErrorInternalServerError)?;

    // Compute routing breakdown
    let mut pattern_count = 0;
    let mut embedding_count = 0;
    let mut fallback_count = 0;
    let mut bypass_count = 0;

    let mut latencies: Vec<u64> = Vec::new();

    for obs in &observations {
        match obs.metadata.routing_strategy {
            lmdistill_core::RoutingStrategy::Pattern => pattern_count += 1,
            lmdistill_core::RoutingStrategy::Embedding => embedding_count += 1,
            lmdistill_core::RoutingStrategy::Fallback => fallback_count += 1,
            lmdistill_core::RoutingStrategy::Bypass => bypass_count += 1,
            _ => {}
        }

        if let Some(latency) = obs.metadata.latency_ms {
            latencies.push(latency);
        }
    }

    // Compute latency percentiles
    latencies.sort();
    let avg_latency = if !latencies.is_empty() {
        latencies.iter().sum::<u64>() as f64 / latencies.len() as f64
    } else {
        0.0
    };

    let p95_idx = (latencies.len() as f64 * 0.95) as usize;
    let p99_idx = (latencies.len() as f64 * 0.99) as usize;

    let p95_latency = latencies.get(p95_idx).copied().unwrap_or(0) as f64;
    let p99_latency = latencies.get(p99_idx).copied().unwrap_or(0) as f64;

    Ok(HttpResponse::Ok().json(ABTestingStatsResponse {
        tenant_id: query.tenant_id.clone(),
        total_requests: observations.len(),
        routing_breakdown: RoutingBreakdown {
            pattern_routed: pattern_count,
            embedding_routed: embedding_count,
            fallback: fallback_count,
            bypass: bypass_count,
        },
        performance_metrics: PerformanceMetrics {
            avg_latency_ms: avg_latency,
            p95_latency_ms: p95_latency,
            p99_latency_ms: p99_latency,
        },
    }))
}

/// Query parameter for tenant ID
#[derive(Debug, Deserialize)]
pub struct TenantQuery {
    pub tenant_id: String,
}

/// Request to load a plugin
#[derive(Debug, Deserialize)]
pub struct LoadPluginRequest {
    pub name: String,
    pub path: String,
    pub hook: String,
}

/// Response for plugin operations
#[derive(Debug, Serialize)]
pub struct PluginResponse {
    pub status: String,
    pub message: String,
}

/// Response for plugin list
#[derive(Debug, Serialize)]
pub struct PluginListResponse {
    pub plugins: Vec<PluginInfo>,
    pub total: usize,
}

#[derive(Debug, Serialize)]
pub struct PluginInfo {
    pub name: String,
    pub hook: String,
    pub loaded: bool,
}

/// GET /api/plugins
/// List all loaded plugins
pub async fn list_plugins(state: web::Data<Arc<AppState>>) -> Result<HttpResponse, ActixError> {
    // Get plugin list from the engine
    let plugins = state.plugin_engine.list_plugins();

    let plugin_infos: Vec<PluginInfo> = plugins
        .into_iter()
        .map(|(name, hook)| PluginInfo {
            name,
            hook,
            loaded: true,
        })
        .collect();

    let total = plugin_infos.len();

    Ok(HttpResponse::Ok().json(PluginListResponse {
        plugins: plugin_infos,
        total,
    }))
}

/// POST /api/plugins
/// Load a new plugin
pub async fn load_plugin(
    body: web::Json<LoadPluginRequest>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let hook_type = match body.hook.as_str() {
        "pre_route" => lmdistill_plugin::HookType::PreRoute,
        "post_route" => lmdistill_plugin::HookType::PostRoute,
        "model_switch_policy" => lmdistill_plugin::HookType::ModelSwitchPolicy,
        "judge_override" => lmdistill_plugin::HookType::JudgeOverride,
        "synthetic_generator" => lmdistill_plugin::HookType::SyntheticGenerator,
        "synthetic_guard" => lmdistill_plugin::HookType::SyntheticGuard,
        "sanitize_override" => lmdistill_plugin::HookType::SanitizeOverride,
        _ => {
            return Ok(HttpResponse::BadRequest().json(PluginResponse {
                status: "error".to_string(),
                message: format!("Unknown hook type: {}. Valid types: pre_route, post_route, model_switch_policy, judge_override, synthetic_generator, synthetic_guard, sanitize_override", body.hook),
            }))
        }
    };

    // Load the script from its path (kept for reload) and attach it to the hook
    state
        .plugin_engine
        .register_plugin_from_path(&body.name, hook_type, &body.path)
        .map_err(|e| {
            actix_web::error::ErrorInternalServerError(format!("Failed to register plugin: {}", e))
        })?;

    tracing::info!("Plugin '{}' loaded from {}", body.name, body.path);

    Ok(HttpResponse::Ok().json(PluginResponse {
        status: "success".to_string(),
        message: format!("Plugin '{}' loaded successfully", body.name),
    }))
}

/// POST /api/plugins/:name/reload
/// Reload an existing plugin
pub async fn reload_plugin(
    path: web::Path<(String,)>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let plugin_name = &path.0;

    // Reload the plugin using its saved path
    state
        .plugin_engine
        .reload_by_name(plugin_name)
        .map_err(|e| {
            actix_web::error::ErrorInternalServerError(format!("Failed to reload plugin: {}", e))
        })?;

    tracing::info!("Plugin '{}' reloaded successfully", plugin_name);

    Ok(HttpResponse::Ok().json(PluginResponse {
        status: "success".to_string(),
        message: format!("Plugin '{}' reloaded successfully", plugin_name),
    }))
}

/// DELETE /api/plugins/:name
/// Unload a plugin
pub async fn unload_plugin(
    path: web::Path<(String,)>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let plugin_name = &path.0;

    // Unregister the plugin
    state
        .plugin_engine
        .unregister_plugin(plugin_name)
        .map_err(|e| {
            actix_web::error::ErrorInternalServerError(format!(
                "Failed to unregister plugin: {}",
                e
            ))
        })?;

    tracing::info!("Plugin '{}' unloaded", plugin_name);

    Ok(HttpResponse::Ok().json(PluginResponse {
        status: "success".to_string(),
        message: format!("Plugin '{}' unloaded successfully", plugin_name),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cluster_info_serialization() {
        let info = ClusterInfo {
            id: "test".to_string(),
            label: "Test Cluster".to_string(),
            size: 100,
            complexity_score: 0.5,
            recommended_model: "gpt-4o-mini".to_string(),
            estimated_savings: 100.0,
            priority_score: 0.8,
            keywords: vec!["test".to_string()],
        };

        let json = serde_json::to_string(&info).unwrap();
        assert!(json.contains("Test Cluster"));
    }
}
