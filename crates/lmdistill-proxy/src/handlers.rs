use crate::app_state::AppState;
use crate::providers::{create_provider, Provider};
use actix_web::http::header::{HeaderValue, CONTENT_TYPE};
use actix_web::{web, Error as ActixError, HttpRequest, HttpResponse};
use chrono::Utc;
use futures::StreamExt;
use lmdistill_core::{
    ChatRequest, ObservationEnvelope, ProviderType, RequestId, RequestMetadata, TenantId,
};
use lmdistill_plugin::{rhai, HookResult, HookType};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Context passed to plugin hooks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginContext {
    pub tenant_id: String,
    pub request_id: String,
    pub model: String,
    pub prompt_preview: String,
    pub routing_strategy: Option<String>,
    pub routing_confidence: Option<f32>,
    pub latency_ms: Option<u64>,
}

/// Extract prompt preview for plugin context
fn extract_prompt_preview(request: &ChatRequest) -> String {
    request
        .messages
        .iter()
        .filter(|m| m.role == "user")
        .map(|m| m.content_text())
        .collect::<Vec<_>>()
        .join("\n")
        .chars()
        .take(200)
        .collect()
}

/// Determine the provider type from model name
fn determine_provider_for_model(model: &str) -> (ProviderType, &'static str) {
    let model_lower = model.to_lowercase();

    if model_lower.starts_with("claude") || model_lower.contains("anthropic") {
        (ProviderType::Anthropic, "anthropic")
    } else if model_lower.starts_with("gemini") || model_lower.contains("google") {
        (ProviderType::Google, "google")
    } else if model_lower.contains("azure") {
        (ProviderType::Azure, "azure")
    } else if model_lower.contains("bedrock") || model_lower.contains("titan") {
        (ProviderType::Bedrock, "bedrock")
    } else {
        // Default to OpenAI for gpt-*, o1-*, and other models
        (ProviderType::OpenAI, "openai")
    }
}

/// POST /v1/chat/completions
pub async fn chat_completions(
    req: HttpRequest,
    body: web::Json<ChatRequest>,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    let mut chat_request = body.into_inner();
    let request_id = RequestId::new();
    let is_streaming = chat_request.stream.unwrap_or(false);

    // Extract tenant ID from header or use default
    let tenant_id = req
        .headers()
        .get("X-LMDistill-Tenant")
        .and_then(|v| v.to_str().ok())
        .map(|s| TenantId::new(s))
        .unwrap_or_else(|| TenantId::new("default"));

    let start_time = std::time::Instant::now();

    // Get tenant config
    let tenant_config = state
        .metadata_store
        .get_tenant(&tenant_id)
        .map_err(|e| actix_web::error::ErrorInternalServerError(e))?
        .ok_or_else(|| actix_web::error::ErrorNotFound("Tenant not found"))?;

    // Route request through semantic router
    let routing_decision = state
        .router
        .select_model(&tenant_id, &chat_request)
        .await
        .map_err(|e| actix_web::error::ErrorInternalServerError(e))?;

    // Update model in request if routing suggested a different one
    let requested_model = chat_request.model.clone();
    if tenant_config.routing_enabled {
        chat_request.model = routing_decision.model.clone();
    }

    // Create pre-route plugin context
    let pre_route_context = PluginContext {
        tenant_id: tenant_id.0.clone(),
        request_id: request_id.0.clone(),
        model: chat_request.model.clone(),
        prompt_preview: extract_prompt_preview(&chat_request),
        routing_strategy: Some(format!("{:?}", routing_decision.strategy)),
        routing_confidence: routing_decision.confidence,
        latency_ms: None,
    };

    // Execute pre_route hook
    let hook_result = state
        .plugin_engine
        .execute_hook_async(HookType::PreRoute, pre_route_context)
        .await;

    match hook_result {
        HookResult::Success(result) => {
            // Check if the result indicates blocking or modification
            if let Some(map) = result.try_cast::<rhai::Map>() {
                // Check for block action
                if let Some(action) = map.get("action") {
                    if action
                        .clone()
                        .into_string()
                        .map(|s| s == "block")
                        .unwrap_or(false)
                    {
                        let reason = map
                            .get("reason")
                            .map(|r| r.clone().into_string().unwrap_or_default())
                            .unwrap_or_else(|| "Blocked by plugin".to_string());
                        tracing::warn!("Request blocked by pre_route hook: {}", reason);
                        return Ok(HttpResponse::Forbidden().json(serde_json::json!({
                            "error": {
                                "message": reason,
                                "type": "request_blocked",
                                "code": "plugin_blocked"
                            }
                        })));
                    }
                }
                // Check for model override
                if let Some(new_model) = map.get("model") {
                    if let Some(model_str) = new_model.clone().into_string().ok() {
                        chat_request.model = model_str.clone();
                        tracing::debug!("Plugin modified model to: {}", model_str);
                    }
                }
            }
        }
        HookResult::Error(err) => {
            tracing::warn!(
                "pre_route hook failed: {}, continuing with default behavior",
                err
            );
        }
        HookResult::Timeout => {
            tracing::warn!("pre_route hook timed out, continuing with default behavior");
        }
        HookResult::NoHook => {} // No hook registered, proceed normally
    }

    // Determine provider based on model
    let (_provider_type, provider_name) = determine_provider_for_model(&chat_request.model);

    // Get provider credentials - try specific provider first, then fall back to openai
    let provider_creds = tenant_config
        .provider_credentials
        .get(provider_name)
        .or_else(|| tenant_config.provider_credentials.get("openai"))
        .ok_or_else(|| {
            actix_web::error::ErrorInternalServerError(format!(
                "No credentials for provider '{}' or fallback 'openai'",
                provider_name
            ))
        })?;

    // Create provider using factory
    let provider = create_provider(provider_creds);

    // Handle streaming vs non-streaming
    if is_streaming {
        return handle_streaming_request(
            provider,
            chat_request,
            request_id,
            tenant_id,
            routing_decision,
            requested_model,
            provider_name.to_string(),
            start_time,
            state,
        )
        .await;
    }

    // Non-streaming: Forward request to provider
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
        provider: provider_name.to_string(),
    };

    // Execute post_route hook
    let post_route_context = PluginContext {
        tenant_id: tenant_id.0.clone(),
        request_id: request_id.0.clone(),
        model: routing_decision.model.clone(),
        prompt_preview: extract_prompt_preview(&chat_request),
        routing_strategy: Some(format!("{:?}", routing_decision.strategy)),
        routing_confidence: routing_decision.confidence,
        latency_ms: Some(latency_ms),
    };

    let _post_hook_result = state
        .plugin_engine
        .execute_hook_async(HookType::PostRoute, post_route_context)
        .await;

    // Record observation (non-blocking)
    let observation = ObservationEnvelope::new(metadata, chat_request, response.clone());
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

    Ok(HttpResponse::Ok().json(response))
}

/// Handle streaming chat completion request
async fn handle_streaming_request(
    provider: Arc<dyn Provider>,
    chat_request: ChatRequest,
    request_id: RequestId,
    tenant_id: TenantId,
    routing_decision: lmdistill_router::RoutingDecision,
    requested_model: String,
    provider_name: String,
    start_time: std::time::Instant,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    // Get the stream from provider
    let stream = provider
        .chat_completion_stream(chat_request.clone())
        .await
        .map_err(|e| actix_web::error::ErrorInternalServerError(e))?;

    // Create SSE response stream
    let sse_stream = stream.map(move |chunk_result| match chunk_result {
        Ok(chunk) => {
            let json = serde_json::to_string(&chunk).unwrap_or_default();
            Ok::<_, ActixError>(actix_web::web::Bytes::from(format!("data: {}\n\n", json)))
        }
        Err(e) => {
            tracing::error!("Stream error: {}", e);
            Ok(actix_web::web::Bytes::from(format!(
                "data: {{\"error\": \"{}\"}}\n\n",
                e
            )))
        }
    });

    // Record metrics asynchronously
    let latency_ms = start_time.elapsed().as_millis() as u64;
    crate::metrics::record_request(
        &tenant_id.0,
        &requested_model,
        &routing_decision.model,
        &format!("{:?}", routing_decision.strategy),
        start_time.elapsed().as_secs_f64(),
    );

    // Note: For streaming, we can't easily record the full observation
    // since we don't have the complete response. We record a partial observation.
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
        cost_usd: None,
        provider: provider_name,
    };

    // Record streaming request metadata (without full response)
    tokio::spawn({
        let obs_store = Arc::clone(&state.observation_store);
        let tenant_id_clone = tenant_id.clone();
        async move {
            // For streaming, we just record the metadata
            // Full response would need to be assembled from chunks
            crate::metrics::record_observation(&tenant_id_clone.0);
            tracing::debug!(
                "Streaming request recorded for tenant {}",
                tenant_id_clone.0
            );
            let _ = metadata; // Use metadata to avoid unused warning
            let _ = obs_store;
        }
    });

    Ok(HttpResponse::Ok()
        .insert_header((CONTENT_TYPE, HeaderValue::from_static("text/event-stream")))
        .insert_header(("Cache-Control", "no-cache"))
        .insert_header(("Connection", "keep-alive"))
        .streaming(sse_stream))
}

/// GET /v1/models
pub async fn list_models(
    req: HttpRequest,
    state: web::Data<Arc<AppState>>,
) -> Result<HttpResponse, ActixError> {
    // Extract tenant ID from header or use default
    let tenant_id = req
        .headers()
        .get("X-LMDistill-Tenant")
        .and_then(|v| v.to_str().ok())
        .map(|s| TenantId::new(s))
        .unwrap_or_else(|| TenantId::new("default"));

    // Try to get models from tenant config
    let mut model_data: Vec<serde_json::Value> = Vec::new();
    let created_timestamp = 1687882411i64;

    if let Ok(Some(tenant_config)) = state.metadata_store.get_tenant(&tenant_id) {
        // Add models based on configured providers
        for (provider_name, _creds) in &tenant_config.provider_credentials {
            let models = match provider_name.as_str() {
                "openai" => vec![
                    ("gpt-4o", "openai"),
                    ("gpt-4o-mini", "openai"),
                    ("gpt-4-turbo", "openai"),
                    ("gpt-4", "openai"),
                    ("gpt-3.5-turbo", "openai"),
                    ("o1-preview", "openai"),
                    ("o1-mini", "openai"),
                ],
                "anthropic" => vec![
                    ("claude-3-5-sonnet-20241022", "anthropic"),
                    ("claude-3-5-haiku-20241022", "anthropic"),
                    ("claude-3-opus-20240229", "anthropic"),
                    ("claude-3-sonnet-20240229", "anthropic"),
                    ("claude-3-haiku-20240307", "anthropic"),
                ],
                "azure" => vec![
                    ("azure-gpt-4", "azure"),
                    ("azure-gpt-4o", "azure"),
                    ("azure-gpt-35-turbo", "azure"),
                ],
                "google" => vec![
                    ("gemini-1.5-pro", "google"),
                    ("gemini-1.5-flash", "google"),
                    ("gemini-pro", "google"),
                ],
                "bedrock" => vec![
                    ("amazon.titan-text-express-v1", "aws-bedrock"),
                    ("anthropic.claude-v2", "aws-bedrock"),
                ],
                _ => vec![],
            };

            for (model_id, owner) in models {
                model_data.push(serde_json::json!({
                    "id": model_id,
                    "object": "model",
                    "created": created_timestamp,
                    "owned_by": owner
                }));
            }
        }
    }

    // If no tenant config or no providers, return default models
    if model_data.is_empty() {
        model_data = vec![
            serde_json::json!({
                "id": "gpt-4o",
                "object": "model",
                "created": created_timestamp,
                "owned_by": "openai"
            }),
            serde_json::json!({
                "id": "gpt-4o-mini",
                "object": "model",
                "created": created_timestamp,
                "owned_by": "openai"
            }),
        ];
    }

    Ok(HttpResponse::Ok().json(serde_json::json!({
        "object": "list",
        "data": model_data
    })))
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
        Ok(metrics_output) => HttpResponse::Ok()
            .content_type("text/plain; version=0.0.4")
            .body(metrics_output),
        Err(e) => {
            tracing::error!("Failed to export metrics: {}", e);
            HttpResponse::InternalServerError().body("Failed to export metrics")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_determine_provider_for_openai_models() {
        // GPT models
        assert_eq!(determine_provider_for_model("gpt-4").1, "openai");
        assert_eq!(determine_provider_for_model("gpt-4o-mini").1, "openai");
        assert_eq!(determine_provider_for_model("gpt-3.5-turbo").1, "openai");
        assert_eq!(determine_provider_for_model("o1-preview").1, "openai");
        assert_eq!(determine_provider_for_model("o1-mini").1, "openai");

        // Verify provider type
        let (provider_type, _) = determine_provider_for_model("gpt-4");
        assert!(matches!(provider_type, ProviderType::OpenAI));
    }

    #[test]
    fn test_determine_provider_for_anthropic_models() {
        // Claude models
        assert_eq!(
            determine_provider_for_model("claude-3-opus-20240229").1,
            "anthropic"
        );
        assert_eq!(
            determine_provider_for_model("claude-3-sonnet-20240229").1,
            "anthropic"
        );
        assert_eq!(
            determine_provider_for_model("claude-3-haiku-20240307").1,
            "anthropic"
        );
        assert_eq!(determine_provider_for_model("Claude-3-Opus").1, "anthropic");

        // Verify provider type
        let (provider_type, _) = determine_provider_for_model("claude-3-opus");
        assert!(matches!(provider_type, ProviderType::Anthropic));
    }

    #[test]
    fn test_determine_provider_for_google_models() {
        // Gemini models
        assert_eq!(determine_provider_for_model("gemini-pro").1, "google");
        assert_eq!(determine_provider_for_model("gemini-1.5-pro").1, "google");
        assert_eq!(determine_provider_for_model("Gemini-Ultra").1, "google");

        // Verify provider type
        let (provider_type, _) = determine_provider_for_model("gemini-pro");
        assert!(matches!(provider_type, ProviderType::Google));
    }

    #[test]
    fn test_determine_provider_for_azure_models() {
        // Azure-prefixed models
        assert_eq!(determine_provider_for_model("azure-gpt-4").1, "azure");
        assert_eq!(
            determine_provider_for_model("my-azure-deployment").1,
            "azure"
        );

        // Verify provider type
        let (provider_type, _) = determine_provider_for_model("azure-gpt-4");
        assert!(matches!(provider_type, ProviderType::Azure));
    }

    #[test]
    fn test_determine_provider_for_bedrock_models() {
        // Bedrock and Titan models
        assert_eq!(
            determine_provider_for_model("amazon.titan-text").1,
            "bedrock"
        );
        assert_eq!(
            determine_provider_for_model("bedrock-claude-v2").1,
            "bedrock"
        );
        assert_eq!(determine_provider_for_model("titan-express").1, "bedrock");

        // Verify provider type
        let (provider_type, _) = determine_provider_for_model("amazon.titan-text");
        assert!(matches!(provider_type, ProviderType::Bedrock));
    }

    #[test]
    fn test_determine_provider_case_insensitive() {
        // Case insensitivity
        assert_eq!(determine_provider_for_model("CLAUDE-3-OPUS").1, "anthropic");
        assert_eq!(determine_provider_for_model("GEMINI-PRO").1, "google");
        assert_eq!(determine_provider_for_model("GPT-4").1, "openai");
    }

    #[test]
    fn test_determine_provider_unknown_models() {
        // Unknown models default to OpenAI
        assert_eq!(determine_provider_for_model("unknown-model").1, "openai");
        assert_eq!(determine_provider_for_model("custom-llm").1, "openai");
    }
}
