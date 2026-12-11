use chrono::Utc;
use futures::Stream;
use lmdistill_core::{
    ChatChoice, ChatCompletionChunk, ChatMessage, ChatRequest, ChatResponse, Error, MessageContent,
    ProviderCredentials, ProviderType, Result, Usage,
};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

/// Type alias for streaming response
pub type ChunkStream = Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk>> + Send>>;

/// Provider trait for different LLM APIs
#[async_trait::async_trait]
pub trait Provider: Send + Sync {
    /// Non-streaming chat completion
    async fn chat_completion(&self, request: ChatRequest) -> Result<ChatResponse>;

    /// Streaming chat completion
    async fn chat_completion_stream(&self, request: ChatRequest) -> Result<ChunkStream>;

    /// Provider name
    #[allow(dead_code)]
    fn name(&self) -> &str;
}

/// OpenAI provider
pub struct OpenAIProvider {
    client: Client,
    api_key: String,
    base_url: String,
}

impl OpenAIProvider {
    pub fn new(api_key: String) -> Self {
        Self {
            client: Client::builder()
                .timeout(Duration::from_secs(60))
                .build()
                .unwrap(),
            api_key,
            base_url: "https://api.openai.com/v1".to_string(),
        }
    }

    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = base_url;
        self
    }
}

#[async_trait::async_trait]
impl Provider for OpenAIProvider {
    async fn chat_completion(&self, request: ChatRequest) -> Result<ChatResponse> {
        let url = format!("{}/chat/completions", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::ProviderError(format!("Request failed: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::ProviderError(format!(
                "API returned {}: {}",
                status, body
            )));
        }

        let chat_response = response
            .json::<ChatResponse>()
            .await
            .map_err(|e| Error::ProviderError(format!("Failed to parse response: {}", e)))?;

        Ok(chat_response)
    }

    async fn chat_completion_stream(&self, mut request: ChatRequest) -> Result<ChunkStream> {
        // Ensure streaming is enabled
        request.stream = Some(true);

        let url = format!("{}/chat/completions", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::ProviderError(format!("Request failed: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::ProviderError(format!(
                "API returned {}: {}",
                status, body
            )));
        }

        // Create a stream from the response bytes
        let byte_stream = response.bytes_stream();

        // Parse SSE events into ChatCompletionChunk
        let chunk_stream = async_stream::stream! {
            use futures::StreamExt;

            let mut buffer = String::new();

            futures::pin_mut!(byte_stream);

            while let Some(chunk_result) = byte_stream.next().await {
                match chunk_result {
                    Ok(bytes) => {
                        buffer.push_str(&String::from_utf8_lossy(&bytes));

                        // Process complete SSE events
                        while let Some(pos) = buffer.find("\n\n") {
                            let event = buffer[..pos].to_string();
                            buffer = buffer[pos + 2..].to_string();

                            // Parse SSE data line
                            for line in event.lines() {
                                if let Some(data) = line.strip_prefix("data: ") {
                                    if data.trim() == "[DONE]" {
                                        // Stream complete
                                        return;
                                    }

                                    match serde_json::from_str::<ChatCompletionChunk>(data) {
                                        Ok(chunk) => yield Ok(chunk),
                                        Err(e) => {
                                            tracing::warn!("Failed to parse chunk: {}", e);
                                            // Continue processing, don't fail the stream
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        yield Err(Error::ProviderError(format!("Stream error: {}", e)));
                        return;
                    }
                }
            }
        };

        Ok(Box::pin(chunk_stream))
    }

    fn name(&self) -> &str {
        "openai"
    }
}

// ============================================================================
// Anthropic Provider (Claude models)
// ============================================================================

/// Anthropic API request format
#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    max_tokens: u32,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: String,
}

/// Anthropic API response format
#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    id: String,
    #[serde(rename = "type")]
    #[allow(dead_code)]
    response_type: String,
    #[allow(dead_code)]
    role: String,
    content: Vec<AnthropicContent>,
    model: String,
    stop_reason: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Debug, Deserialize)]
struct AnthropicContent {
    #[serde(rename = "type")]
    #[allow(dead_code)]
    content_type: String,
    text: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

/// Anthropic provider for Claude models
pub struct AnthropicProvider {
    client: Client,
    api_key: String,
    base_url: String,
}

impl AnthropicProvider {
    pub fn new(api_key: String) -> Self {
        Self {
            client: Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap(),
            api_key,
            base_url: "https://api.anthropic.com".to_string(),
        }
    }

    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = base_url;
        self
    }

    /// Convert OpenAI format to Anthropic format
    fn convert_request(&self, request: &ChatRequest) -> AnthropicRequest {
        let mut system_prompt = None;
        let mut messages = Vec::new();

        for msg in &request.messages {
            if msg.role == "system" {
                system_prompt = Some(msg.content_text());
            } else {
                messages.push(AnthropicMessage {
                    role: if msg.role == "assistant" {
                        "assistant".to_string()
                    } else {
                        "user".to_string()
                    },
                    content: msg.content_text(),
                });
            }
        }

        AnthropicRequest {
            model: request.model.clone(),
            max_tokens: request.max_tokens.unwrap_or(4096),
            messages,
            system: system_prompt,
            temperature: request.temperature,
            stream: request.stream,
        }
    }

    /// Convert Anthropic response to OpenAI format
    fn convert_response(&self, response: AnthropicResponse) -> ChatResponse {
        let content = response
            .content
            .first()
            .map(|c| c.text.clone())
            .unwrap_or_default();

        ChatResponse {
            id: response.id,
            object: "chat.completion".to_string(),
            created: Utc::now().timestamp(),
            model: response.model,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: MessageContent::Text(content),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                finish_reason: response.stop_reason,
                logprobs: None,
            }],
            usage: Some(Usage {
                prompt_tokens: response.usage.input_tokens,
                completion_tokens: response.usage.output_tokens,
                total_tokens: response.usage.input_tokens + response.usage.output_tokens,
            }),
            system_fingerprint: None,
        }
    }
}

#[async_trait::async_trait]
impl Provider for AnthropicProvider {
    async fn chat_completion(&self, request: ChatRequest) -> Result<ChatResponse> {
        let url = format!("{}/v1/messages", self.base_url);
        let anthropic_request = self.convert_request(&request);

        let response = self
            .client
            .post(&url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", "2023-06-01")
            .header("Content-Type", "application/json")
            .json(&anthropic_request)
            .send()
            .await
            .map_err(|e| Error::ProviderError(format!("Anthropic request failed: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::ProviderError(format!(
                "Anthropic API returned {}: {}",
                status, body
            )));
        }

        let anthropic_response: AnthropicResponse = response.json().await.map_err(|e| {
            Error::ProviderError(format!("Failed to parse Anthropic response: {}", e))
        })?;

        Ok(self.convert_response(anthropic_response))
    }

    async fn chat_completion_stream(&self, request: ChatRequest) -> Result<ChunkStream> {
        // Anthropic streaming uses SSE with different event format
        // For now, fall back to non-streaming and return as single chunk
        let response = self.chat_completion(request).await?;

        let chunk = ChatCompletionChunk {
            id: response.id,
            object: "chat.completion.chunk".to_string(),
            created: response.created,
            model: response.model,
            choices: response
                .choices
                .into_iter()
                .map(|c| lmdistill_core::ChunkChoice {
                    index: c.index,
                    delta: lmdistill_core::ChunkDelta {
                        role: Some("assistant".to_string()),
                        content: Some(c.message.content_text()),
                        tool_calls: None,
                    },
                    finish_reason: c.finish_reason,
                    logprobs: None,
                })
                .collect(),
            usage: response.usage,
            system_fingerprint: None,
        };

        let stream = async_stream::stream! {
            yield Ok(chunk);
        };

        Ok(Box::pin(stream))
    }

    fn name(&self) -> &str {
        "anthropic"
    }
}

// ============================================================================
// Azure OpenAI Provider
// ============================================================================

/// Azure OpenAI provider
pub struct AzureOpenAIProvider {
    client: Client,
    api_key: String,
    endpoint: String,
    deployment: String,
    api_version: String,
}

impl AzureOpenAIProvider {
    pub fn new(api_key: String, endpoint: String, deployment: String) -> Self {
        Self {
            client: Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap(),
            api_key,
            endpoint,
            deployment,
            api_version: "2024-02-15-preview".to_string(),
        }
    }

    pub fn with_api_version(mut self, api_version: String) -> Self {
        self.api_version = api_version;
        self
    }
}

#[async_trait::async_trait]
impl Provider for AzureOpenAIProvider {
    async fn chat_completion(&self, request: ChatRequest) -> Result<ChatResponse> {
        let url = format!(
            "{}/openai/deployments/{}/chat/completions?api-version={}",
            self.endpoint, self.deployment, self.api_version
        );

        let response = self
            .client
            .post(&url)
            .header("api-key", &self.api_key)
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::ProviderError(format!("Azure OpenAI request failed: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::ProviderError(format!(
                "Azure OpenAI API returned {}: {}",
                status, body
            )));
        }

        let chat_response = response
            .json::<ChatResponse>()
            .await
            .map_err(|e| Error::ProviderError(format!("Failed to parse Azure response: {}", e)))?;

        Ok(chat_response)
    }

    async fn chat_completion_stream(&self, mut request: ChatRequest) -> Result<ChunkStream> {
        request.stream = Some(true);

        let url = format!(
            "{}/openai/deployments/{}/chat/completions?api-version={}",
            self.endpoint, self.deployment, self.api_version
        );

        let response = self
            .client
            .post(&url)
            .header("api-key", &self.api_key)
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .map_err(|e| Error::ProviderError(format!("Azure OpenAI request failed: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::ProviderError(format!(
                "Azure OpenAI API returned {}: {}",
                status, body
            )));
        }

        // Same SSE parsing as OpenAI (compatible format)
        let byte_stream = response.bytes_stream();

        let chunk_stream = async_stream::stream! {
            use futures::StreamExt;

            let mut buffer = String::new();
            futures::pin_mut!(byte_stream);

            while let Some(chunk_result) = byte_stream.next().await {
                match chunk_result {
                    Ok(bytes) => {
                        buffer.push_str(&String::from_utf8_lossy(&bytes));

                        while let Some(pos) = buffer.find("\n\n") {
                            let event = buffer[..pos].to_string();
                            buffer = buffer[pos + 2..].to_string();

                            for line in event.lines() {
                                if let Some(data) = line.strip_prefix("data: ") {
                                    if data.trim() == "[DONE]" {
                                        return;
                                    }

                                    match serde_json::from_str::<ChatCompletionChunk>(data) {
                                        Ok(chunk) => yield Ok(chunk),
                                        Err(e) => {
                                            tracing::warn!("Failed to parse Azure chunk: {}", e);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        yield Err(Error::ProviderError(format!("Stream error: {}", e)));
                        return;
                    }
                }
            }
        };

        Ok(Box::pin(chunk_stream))
    }

    fn name(&self) -> &str {
        "azure"
    }
}

// ============================================================================
// Google/Vertex AI Provider (Gemini models)
// ============================================================================

/// Google AI request format (Gemini)
#[derive(Debug, Serialize)]
struct GoogleRequest {
    contents: Vec<GoogleContent>,
    #[serde(rename = "generationConfig", skip_serializing_if = "Option::is_none")]
    generation_config: Option<GoogleGenerationConfig>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GoogleContent {
    role: String,
    parts: Vec<GooglePart>,
}

#[derive(Debug, Serialize, Deserialize)]
struct GooglePart {
    text: String,
}

#[derive(Debug, Serialize)]
struct GoogleGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(rename = "maxOutputTokens", skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(rename = "topP", skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
}

/// Google AI response format
#[derive(Debug, Deserialize)]
struct GoogleResponse {
    candidates: Vec<GoogleCandidate>,
    #[serde(rename = "usageMetadata")]
    usage_metadata: Option<GoogleUsageMetadata>,
}

#[derive(Debug, Deserialize)]
struct GoogleCandidate {
    content: GoogleContent,
    #[serde(rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GoogleUsageMetadata {
    #[serde(rename = "promptTokenCount")]
    prompt_token_count: u32,
    #[serde(rename = "candidatesTokenCount")]
    candidates_token_count: u32,
    #[serde(rename = "totalTokenCount")]
    total_token_count: u32,
}

/// Google AI provider for Gemini models
pub struct GoogleProvider {
    client: Client,
    api_key: String,
    base_url: String,
}

impl GoogleProvider {
    pub fn new(api_key: String) -> Self {
        Self {
            client: Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap(),
            api_key,
            base_url: "https://generativelanguage.googleapis.com/v1beta".to_string(),
        }
    }

    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = base_url;
        self
    }

    /// Convert OpenAI format to Google format
    fn convert_request(&self, request: &ChatRequest) -> GoogleRequest {
        let contents: Vec<GoogleContent> = request
            .messages
            .iter()
            .filter(|m| m.role != "system") // Google handles system differently
            .map(|msg| GoogleContent {
                role: if msg.role == "assistant" {
                    "model".to_string()
                } else {
                    "user".to_string()
                },
                parts: vec![GooglePart {
                    text: msg.content_text(),
                }],
            })
            .collect();

        let generation_config = Some(GoogleGenerationConfig {
            temperature: request.temperature,
            max_output_tokens: request.max_tokens,
            top_p: request.top_p,
        });

        GoogleRequest {
            contents,
            generation_config,
        }
    }

    /// Convert Google response to OpenAI format
    fn convert_response(&self, response: GoogleResponse, model: &str) -> ChatResponse {
        let content = response
            .candidates
            .first()
            .and_then(|c| c.content.parts.first())
            .map(|p| p.text.clone())
            .unwrap_or_default();

        let finish_reason = response
            .candidates
            .first()
            .and_then(|c| c.finish_reason.clone());

        let usage = response.usage_metadata.map(|u| Usage {
            prompt_tokens: u.prompt_token_count,
            completion_tokens: u.candidates_token_count,
            total_tokens: u.total_token_count,
        });

        ChatResponse {
            id: format!("google-{}", uuid::Uuid::new_v4()),
            object: "chat.completion".to_string(),
            created: Utc::now().timestamp(),
            model: model.to_string(),
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: MessageContent::Text(content),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                finish_reason,
                logprobs: None,
            }],
            usage,
            system_fingerprint: None,
        }
    }
}

#[async_trait::async_trait]
impl Provider for GoogleProvider {
    async fn chat_completion(&self, request: ChatRequest) -> Result<ChatResponse> {
        let model = request.model.clone();
        let url = format!(
            "{}/models/{}:generateContent?key={}",
            self.base_url, model, self.api_key
        );
        let google_request = self.convert_request(&request);

        let response = self
            .client
            .post(&url)
            .header("Content-Type", "application/json")
            .json(&google_request)
            .send()
            .await
            .map_err(|e| Error::ProviderError(format!("Google AI request failed: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(Error::ProviderError(format!(
                "Google AI API returned {}: {}",
                status, body
            )));
        }

        let google_response: GoogleResponse = response
            .json()
            .await
            .map_err(|e| Error::ProviderError(format!("Failed to parse Google response: {}", e)))?;

        Ok(self.convert_response(google_response, &model))
    }

    async fn chat_completion_stream(&self, request: ChatRequest) -> Result<ChunkStream> {
        // Google streaming uses different endpoint and format
        // For now, fall back to non-streaming
        let response = self.chat_completion(request).await?;

        let chunk = ChatCompletionChunk {
            id: response.id,
            object: "chat.completion.chunk".to_string(),
            created: response.created,
            model: response.model,
            choices: response
                .choices
                .into_iter()
                .map(|c| lmdistill_core::ChunkChoice {
                    index: c.index,
                    delta: lmdistill_core::ChunkDelta {
                        role: Some("assistant".to_string()),
                        content: Some(c.message.content_text()),
                        tool_calls: None,
                    },
                    finish_reason: c.finish_reason,
                    logprobs: None,
                })
                .collect(),
            usage: response.usage,
            system_fingerprint: None,
        };

        let stream = async_stream::stream! {
            yield Ok(chunk);
        };

        Ok(Box::pin(stream))
    }

    fn name(&self) -> &str {
        "google"
    }
}

// ============================================================================
// Provider Factory
// ============================================================================

/// Create a provider based on credentials
pub fn create_provider(credentials: &ProviderCredentials) -> Arc<dyn Provider> {
    match credentials.provider_type {
        ProviderType::OpenAI => {
            let mut provider = OpenAIProvider::new(credentials.api_key.clone());
            if let Some(ref base_url) = credentials.base_url {
                provider = provider.with_base_url(base_url.clone());
            }
            Arc::new(provider)
        }
        ProviderType::Anthropic => {
            let mut provider = AnthropicProvider::new(credentials.api_key.clone());
            if let Some(ref base_url) = credentials.base_url {
                provider = provider.with_base_url(base_url.clone());
            }
            Arc::new(provider)
        }
        ProviderType::Azure => {
            let endpoint = credentials
                .base_url
                .clone()
                .unwrap_or_else(|| "https://your-resource.openai.azure.com".to_string());
            let deployment = credentials
                .deployment
                .clone()
                .unwrap_or_else(|| "gpt-4".to_string());
            let mut provider =
                AzureOpenAIProvider::new(credentials.api_key.clone(), endpoint, deployment);
            if let Some(ref api_version) = credentials.api_version {
                provider = provider.with_api_version(api_version.clone());
            }
            Arc::new(provider)
        }
        ProviderType::Google => {
            let mut provider = GoogleProvider::new(credentials.api_key.clone());
            if let Some(ref base_url) = credentials.base_url {
                provider = provider.with_base_url(base_url.clone());
            }
            Arc::new(provider)
        }
        ProviderType::Bedrock => {
            // Bedrock requires AWS SDK integration
            // For now, fall back to OpenAI-compatible endpoint
            tracing::warn!(
                "Bedrock provider not fully implemented, using OpenAI-compatible fallback"
            );
            let mut provider = OpenAIProvider::new(credentials.api_key.clone());
            if let Some(ref base_url) = credentials.base_url {
                provider = provider.with_base_url(base_url.clone());
            }
            Arc::new(provider)
        }
    }
}

/// Provider registry
#[allow(dead_code)]
pub struct ProviderRegistry {
    providers: std::collections::HashMap<String, Arc<dyn Provider>>,
}

#[allow(dead_code)]
impl ProviderRegistry {
    pub fn new() -> Self {
        Self {
            providers: std::collections::HashMap::new(),
        }
    }

    pub fn register(&mut self, name: String, provider: Arc<dyn Provider>) {
        self.providers.insert(name, provider);
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Provider>> {
        self.providers.get(name).map(Arc::clone)
    }
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_credentials(provider_type: ProviderType) -> ProviderCredentials {
        ProviderCredentials {
            provider_type,
            api_key: "test-key".to_string(),
            base_url: None,
            organization: None,
            deployment: Some("test-deployment".to_string()),
            api_version: Some("2024-02-15-preview".to_string()),
            region: Some("us-east-1".to_string()),
            project_id: Some("test-project".to_string()),
            location: Some("us-central1".to_string()),
        }
    }

    #[test]
    fn test_create_openai_provider() {
        let creds = make_credentials(ProviderType::OpenAI);
        let provider = create_provider(&creds);
        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn test_create_anthropic_provider() {
        let creds = make_credentials(ProviderType::Anthropic);
        let provider = create_provider(&creds);
        assert_eq!(provider.name(), "anthropic");
    }

    #[test]
    fn test_create_azure_provider() {
        let mut creds = make_credentials(ProviderType::Azure);
        creds.base_url = Some("https://test.openai.azure.com".to_string());
        let provider = create_provider(&creds);
        assert_eq!(provider.name(), "azure");
    }

    #[test]
    fn test_create_google_provider() {
        let creds = make_credentials(ProviderType::Google);
        let provider = create_provider(&creds);
        assert_eq!(provider.name(), "google");
    }

    #[test]
    fn test_create_bedrock_provider_fallback() {
        // Bedrock falls back to OpenAI-compatible for now
        let creds = make_credentials(ProviderType::Bedrock);
        let provider = create_provider(&creds);
        // Falls back to OpenAI provider
        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn test_openai_provider_with_custom_base_url() {
        let mut creds = make_credentials(ProviderType::OpenAI);
        creds.base_url = Some("https://custom-api.example.com/v1".to_string());
        let provider = create_provider(&creds);
        assert_eq!(provider.name(), "openai");
    }

    #[test]
    fn test_provider_registry() {
        let mut registry = ProviderRegistry::new();
        let creds = make_credentials(ProviderType::OpenAI);
        let provider = create_provider(&creds);

        registry.register("openai".to_string(), provider);

        let retrieved = registry.get("openai");
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().name(), "openai");

        let missing = registry.get("nonexistent");
        assert!(missing.is_none());
    }
}
