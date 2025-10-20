use serde::{Deserialize, Serialize};
use uuid::Uuid;
use chrono::{DateTime, Utc};
use std::collections::HashMap;

/// Tenant identifier
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TenantId(pub String);

impl TenantId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

/// Request identifier
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RequestId(pub String);

impl RequestId {
    pub fn new() -> Self {
        Self(Uuid::new_v4().to_string())
    }
}

impl Default for RequestId {
    fn default() -> Self {
        Self::new()
    }
}

/// OpenAI chat message
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub content: String,
}

/// OpenAI chat completion request (OpenAI-compatible)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

/// OpenAI chat completion choice
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: Option<String>,
}

/// OpenAI usage statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// OpenAI chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Option<Usage>,
}

/// Request metadata for routing and analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestMetadata {
    pub request_id: RequestId,
    pub tenant_id: TenantId,
    pub timestamp: DateTime<Utc>,
    pub requested_model: String,
    pub actual_model: String,
    pub routing_strategy: RoutingStrategy,
    pub routing_confidence: Option<f32>,
    pub cluster_id: Option<String>,
    pub latency_ms: Option<u64>,
    pub cost_usd: Option<f64>,
    pub provider: String,
}

/// Routing strategy used for a request
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoutingStrategy {
    /// User-provided hint header
    UserHint,
    /// Fast pattern matching
    Pattern,
    /// Semantic embedding similarity
    Embedding,
    /// Fallback to requested model
    Fallback,
    /// Bypass mode (fast mode)
    Bypass,
}

/// Cluster discovered by semantic analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cluster {
    pub id: String,
    pub label: String,
    pub size: usize,
    pub centroid_embedding: Option<Vec<f32>>,
    pub sample_prompts: Vec<String>,
    pub keywords: Vec<String>,
    pub complexity_score: f32,
    pub recommended_model: String,
    pub estimated_savings: f64,
    pub priority_score: f32,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Tenant configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TenantConfig {
    pub id: TenantId,
    pub name: String,
    pub mode: OperationalMode,
    pub routing_enabled: bool,
    pub routing_threshold: f32,
    pub provider_credentials: HashMap<String, ProviderCredentials>,
    pub redaction_policy: RedactionPolicy,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Operational mode
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperationalMode {
    /// Passthrough all requests, collect data
    Observation,
    /// Analyze data, show recommendations
    Analysis,
    /// Route percentage of traffic for A/B testing
    ABTesting,
    /// Route all traffic to optimized models
    Production,
}

/// Provider credentials (encrypted in storage)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderCredentials {
    pub api_key: String,
    pub base_url: Option<String>,
    pub organization: Option<String>,
}

/// Redaction policy for PII
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RedactionPolicy {
    /// Store full prompts/responses
    Full,
    /// Store sanitized text only
    Redacted,
    /// Store only embeddings
    EmbeddingsOnly,
    /// Store hashed tokens
    Hashed,
}

/// Observation envelope for background analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservationEnvelope {
    pub metadata: RequestMetadata,
    pub request: ChatRequest,
    pub response: ChatResponse,
    pub sanitized_prompt: Option<String>,
}

impl ObservationEnvelope {
    pub fn new(
        metadata: RequestMetadata,
        request: ChatRequest,
        response: ChatResponse,
    ) -> Self {
        Self {
            metadata,
            request,
            response,
            sanitized_prompt: None,
        }
    }
}

/// LLM Judge verdict
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeVerdict {
    pub request_id: RequestId,
    pub correctness_score: f32,
    pub completeness_score: f32,
    pub format_score: f32,
    pub overall_score: f32,
    pub verdict: VerdictOutcome,
    pub reasoning: String,
    pub judged_at: DateTime<Utc>,
}

/// Judge verdict outcome
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VerdictOutcome {
    Pass,
    Fail,
}

/// Fine-tuning job status
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FineTuningJob {
    pub id: String,
    pub tenant_id: TenantId,
    pub cluster_id: String,
    pub base_model: String,
    pub provider: String,
    pub provider_job_id: Option<String>,
    pub status: JobStatus,
    pub training_file: String,
    pub validation_file: Option<String>,
    pub model_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub completed_at: Option<DateTime<Utc>>,
    pub training_cost: Option<f64>,
    pub training_time_seconds: Option<u64>,
}

/// Job status
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobStatus {
    Pending,
    Running,
    Completed,
    Failed,
    Cancelled,
}
