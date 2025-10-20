use actix_web::{web, HttpRequest, HttpResponse, Error as ActixError};
use lmdistill_core::{
    ChatRequest, TenantId, RequestId, RequestMetadata, ObservationEnvelope,
};
use crate::app_state::AppState;
use crate::providers::Provider;
use std::sync::Arc;
use chrono::Utc;

/// POST /v1/chat/completions
pub async fn chat_completions(
    req: HttpRequest,
    body: web::Json<ChatRequest>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let mut chat_request = body.into_inner();
    let request_id = RequestId::new();

    // Extract tenant ID from header or use default
    let tenant_id = req
        .headers()
        .get("X-LMDistill-Tenant")
        .and_then(|v| v.to_str().ok())
        .map(|s| TenantId::new(s))
        .unwrap_or_else(|| TenantId::new("default"));

    let start_time = std::time::Instant::now();

    // Get tenant config
    let tenant_config = state.metadata_store
        .get_tenant(&tenant_id)
        .map_err(|e| actix_web::error::ErrorInternalServerError(e))?
        .ok_or_else(|| actix_web::error::ErrorNotFound("Tenant not found"))?;

    // Route request through semantic router
    let routing_decision = state.router
        .select_model(&tenant_id, &chat_request)
        .await
        .map_err(|e| actix_web::error::ErrorInternalServerError(e))?;

    // Update model in request if routing suggested a different one
    let requested_model = chat_request.model.clone();
    if tenant_config.routing_enabled {
        chat_request.model = routing_decision.model.clone();
    }

    // Get provider credentials
    let provider_creds = tenant_config
        .provider_credentials
        .get("openai")
        .ok_or_else(|| actix_web::error::ErrorInternalServerError("No provider credentials"))?;

    // Create provider
    let provider = crate::providers::OpenAIProvider::new(provider_creds.api_key.clone());

    // Execute hook: pre_route (if plugins enabled)
    // TODO: Call plugin engine pre_route hook

    // Forward request to provider
    let response = provider
        .chat_completion(chat_request.clone())
        .await
        .map_err(|e| actix_web::error::ErrorInternalServerError(e))?;

    let latency_ms = start_time.elapsed().as_millis() as u64;

    // Record metrics
    crate::metrics::record_request(
        &tenant_id.0,
        &requested_model,
        &routing_decision.model,
        &format!("{:?}", routing_decision.strategy),
        start_time.elapsed().as_secs_f64(),
    );

    // Create observation for background analysis
    let metadata = RequestMetadata {
        request_id: request_id.clone(),
        tenant_id: tenant_id.clone(),
        timestamp: Utc::now(),
        requested_model: requested_model.clone(),
        actual_model: routing_decision.model.clone(),
        routing_strategy: routing_decision.strategy,
        routing_confidence: routing_decision.confidence,
        cluster_id: routing_decision.cluster_id.clone(),
        latency_ms: Some(latency_ms),
        cost_usd: None, // Would calculate from usage
        provider: "openai".to_string(),
    };

    let observation = ObservationEnvelope::new(metadata, chat_request, response.clone());

    // Record observation (non-blocking)
    tokio::spawn({
        let obs_store = Arc::clone(&state.observation_store);
        let tenant_id_clone = tenant_id.clone();
        async move {
            if let Err(e) = obs_store.record(&tenant_id_clone, &observation) {
                tracing::error!("Failed to record observation: {}", e);
            } else {
                crate::metrics::record_observation(&tenant_id_clone.0);
            }
        }
    });

    // Execute hook: post_route (if plugins enabled)
    // TODO: Call plugin engine post_route hook

    Ok(HttpResponse::Ok().json(response))
}

/// GET /v1/models
pub async fn list_models(
    _state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    // Return list of available models
    let models = serde_json::json!({
        "object": "list",
        "data": [
            {
                "id": "gpt-4",
                "object": "model",
                "created": 1687882411,
                "owned_by": "openai"
            },
            {
                "id": "gpt-4o-mini",
                "object": "model",
                "created": 1687882411,
                "owned_by": "openai"
            }
        ]
    });

    Ok(HttpResponse::Ok().json(models))
}

/// GET /health
pub async fn health() -> HttpResponse {
    HttpResponse::Ok().json(serde_json::json!({
        "status": "ok",
        "service": "lmdistill-proxy"
    }))
}

/// GET /metrics (Prometheus)
pub async fn metrics() -> HttpResponse {
    match crate::metrics::export_metrics() {
        Ok(metrics_output) => {
            HttpResponse::Ok()
                .content_type("text/plain; version=0.0.4")
                .body(metrics_output)
        }
        Err(e) => {
            tracing::error!("Failed to export metrics: {}", e);
            HttpResponse::InternalServerError().body("Failed to export metrics")
        }
    }
}
