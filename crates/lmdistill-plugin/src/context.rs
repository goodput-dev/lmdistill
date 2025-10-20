use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Context passed to pre_route hook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PreRouteContext {
    pub prompt: String,
    pub requested_model: String,
    pub tenant_id: String,
    pub metadata: HashMap<String, String>,
}

/// Context passed to post_route hook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostRouteContext {
    pub prompt: String,
    pub requested_model: String,
    pub actual_model: String,
    pub tenant_id: String,
    pub latency_ms: u64,
    pub cluster_id: Option<String>,
    pub routing_confidence: Option<f32>,
}

/// Context passed to model_switch_policy hook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSwitchContext {
    pub cluster_id: String,
    pub current_model: String,
    pub request_volume: usize,
    pub avg_cost_usd: f64,
    pub avg_latency_ms: u64,
    pub quality_score: Option<f32>,
}

/// Context passed to judge_override hook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JudgeContext {
    pub teacher_output: String,
    pub student_output: String,
    pub prompt: String,
    pub cluster_id: Option<String>,
    pub judge_score: f32,
    pub verdict: String,
}

/// Context passed to synthetic_generator hook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticGeneratorContext {
    pub cluster_id: String,
    pub seed_prompts: Vec<String>,
    pub scenario: String,
}

/// Context passed to synthetic_guard hook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticGuardContext {
    pub prompt: String,
    pub response: String,
    pub cluster_id: String,
    pub judge_score: Option<f32>,
}

/// Context passed to sanitize_override hook
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SanitizeContext {
    pub text: String,
    pub tenant_id: String,
    pub policy: String,
}
