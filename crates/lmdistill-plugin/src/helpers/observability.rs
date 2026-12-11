use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Langfuse adapter for LLM observability and tracing
/// Provides helpers for integrating with Langfuse's LLM observability platform
#[derive(Debug, Clone)]
pub struct LangfuseAdapter {
    api_key: Option<String>,
    secret_key: Option<String>,
    public_key: Option<String>,
    base_url: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LangfuseTrace {
    pub id: Option<String>,
    pub name: String,
    pub user_id: Option<String>,
    pub metadata: Option<HashMap<String, Value>>,
    pub tags: Option<Vec<String>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LangfuseGeneration {
    pub trace_id: String,
    pub name: String,
    pub model: String,
    pub prompt: Value,
    pub completion: Option<String>,
    pub usage: Option<LangfuseUsage>,
    pub metadata: Option<HashMap<String, Value>>,
    pub level: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LangfuseUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct LangfuseScore {
    pub trace_id: String,
    pub name: String,
    pub value: f64,
    pub comment: Option<String>,
}

impl LangfuseAdapter {
    /// Create a new Langfuse adapter
    pub fn new() -> Self {
        Self {
            api_key: None,
            secret_key: None,
            public_key: None,
            base_url: "https://cloud.langfuse.com".to_string(),
        }
    }

    /// Set API credentials
    pub fn with_credentials(mut self, public_key: String, secret_key: String) -> Self {
        self.public_key = Some(public_key);
        self.secret_key = Some(secret_key);
        self
    }

    /// Set API key (alternative auth method)
    pub fn with_api_key(mut self, api_key: String) -> Self {
        self.api_key = Some(api_key);
        self
    }

    /// Set custom base URL (for self-hosted Langfuse)
    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = base_url;
        self
    }

    /// Create a new trace
    pub async fn create_trace(&self, trace: LangfuseTrace) -> Result<String> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(format!("{}/api/public/traces", self.base_url))
            .json(&trace);

        req = self.add_auth_headers(req);

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!("Langfuse trace creation failed: {}", response.status());
        }

        let result: Value = response.json().await?;
        Ok(result["id"].as_str().unwrap_or("").to_string())
    }

    /// Log a generation (LLM call)
    pub async fn log_generation(&self, generation: LangfuseGeneration) -> Result<()> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(format!("{}/api/public/generations", self.base_url))
            .json(&generation);

        req = self.add_auth_headers(req);

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!("Langfuse generation logging failed: {}", response.status());
        }

        Ok(())
    }

    /// Submit a score for a trace
    pub async fn score(&self, score: LangfuseScore) -> Result<()> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(format!("{}/api/public/scores", self.base_url))
            .json(&score);

        req = self.add_auth_headers(req);

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!("Langfuse score submission failed: {}", response.status());
        }

        Ok(())
    }

    fn add_auth_headers(&self, mut req: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let (Some(public_key), Some(secret_key)) = (&self.public_key, &self.secret_key) {
            req = req.header("X-Langfuse-Public-Key", public_key);
            req = req.header("X-Langfuse-Secret-Key", secret_key);
        } else if let Some(api_key) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {}", api_key));
        }
        req
    }
}

impl Default for LangfuseAdapter {
    fn default() -> Self {
        Self::new()
    }
}

/// HoneyHive adapter for LLM observability and evaluation
/// Provides helpers for integrating with HoneyHive's LLM observability platform
#[derive(Debug, Clone)]
pub struct HoneyHiveAdapter {
    api_key: Option<String>,
    base_url: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HoneyHiveEvent {
    pub project: String,
    pub source: String,
    pub event_name: String,
    pub event_type: String,
    pub config: Option<HoneyHiveConfig>,
    pub inputs: HashMap<String, Value>,
    pub outputs: Option<HashMap<String, Value>>,
    pub metrics: Option<HashMap<String, f64>>,
    pub user_properties: Option<HashMap<String, Value>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HoneyHiveConfig {
    pub model: String,
    pub provider: String,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HoneyHiveFeedback {
    pub task_id: String,
    pub feedback_type: String,
    pub value: Value,
    pub metadata: Option<HashMap<String, Value>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HoneyHiveMetric {
    pub task_id: String,
    pub metric_name: String,
    pub value: f64,
    pub metadata: Option<HashMap<String, Value>>,
}

impl HoneyHiveAdapter {
    /// Create a new HoneyHive adapter
    pub fn new() -> Self {
        Self {
            api_key: None,
            base_url: "https://api.honeyhive.ai".to_string(),
        }
    }

    /// Set API key for authentication
    pub fn with_api_key(mut self, api_key: String) -> Self {
        self.api_key = Some(api_key);
        self
    }

    /// Set custom base URL
    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = base_url;
        self
    }

    /// Log an event
    pub async fn log_event(&self, event: HoneyHiveEvent) -> Result<String> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(format!("{}/events", self.base_url))
            .json(&event);

        if let Some(api_key) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {}", api_key));
        }

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!("HoneyHive event logging failed: {}", response.status());
        }

        let result: Value = response.json().await?;
        Ok(result["task_id"].as_str().unwrap_or("").to_string())
    }

    /// Submit feedback for a task
    pub async fn submit_feedback(&self, feedback: HoneyHiveFeedback) -> Result<()> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(format!("{}/feedback", self.base_url))
            .json(&feedback);

        if let Some(api_key) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {}", api_key));
        }

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!(
                "HoneyHive feedback submission failed: {}",
                response.status()
            );
        }

        Ok(())
    }

    /// Log a metric
    pub async fn log_metric(&self, metric: HoneyHiveMetric) -> Result<()> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(format!("{}/metrics", self.base_url))
            .json(&metric);

        if let Some(api_key) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {}", api_key));
        }

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!("HoneyHive metric logging failed: {}", response.status());
        }

        Ok(())
    }

    /// Create event from LLM request/response
    #[allow(clippy::too_many_arguments)]
    pub fn create_llm_event(
        &self,
        project: &str,
        model: &str,
        provider: &str,
        input: &str,
        output: Option<&str>,
        input_tokens: Option<u32>,
        output_tokens: Option<u32>,
    ) -> HoneyHiveEvent {
        let mut inputs = HashMap::new();
        inputs.insert("prompt".to_string(), Value::String(input.to_string()));

        let mut outputs = HashMap::new();
        if let Some(out) = output {
            outputs.insert("completion".to_string(), Value::String(out.to_string()));
        }

        let mut metrics = HashMap::new();
        if let Some(in_tokens) = input_tokens {
            metrics.insert("input_tokens".to_string(), in_tokens as f64);
        }
        if let Some(out_tokens) = output_tokens {
            metrics.insert("output_tokens".to_string(), out_tokens as f64);
        }

        HoneyHiveEvent {
            project: project.to_string(),
            source: "lmdistill".to_string(),
            event_name: "llm_request".to_string(),
            event_type: "model".to_string(),
            config: Some(HoneyHiveConfig {
                model: model.to_string(),
                provider: provider.to_string(),
                temperature: None,
                max_tokens: None,
            }),
            inputs,
            outputs: if outputs.is_empty() {
                None
            } else {
                Some(outputs)
            },
            metrics: if metrics.is_empty() {
                None
            } else {
                Some(metrics)
            },
            user_properties: None,
        }
    }
}

impl Default for HoneyHiveAdapter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_langfuse_adapter_creation() {
        let adapter = LangfuseAdapter::new();
        assert_eq!(adapter.base_url, "https://cloud.langfuse.com");
        assert!(adapter.api_key.is_none());
    }

    #[test]
    fn test_langfuse_with_credentials() {
        let adapter =
            LangfuseAdapter::new().with_credentials("pk_test".to_string(), "sk_test".to_string());

        assert_eq!(adapter.public_key, Some("pk_test".to_string()));
        assert_eq!(adapter.secret_key, Some("sk_test".to_string()));
    }

    #[test]
    fn test_langfuse_trace_creation() {
        let trace = LangfuseTrace {
            id: Some("trace-123".to_string()),
            name: "test-trace".to_string(),
            user_id: Some("user-456".to_string()),
            metadata: None,
            tags: Some(vec!["test".to_string()]),
        };

        assert_eq!(trace.name, "test-trace");
        assert_eq!(trace.user_id, Some("user-456".to_string()));
    }

    #[test]
    fn test_langfuse_generation() {
        let generation = LangfuseGeneration {
            trace_id: "trace-123".to_string(),
            name: "gpt-4".to_string(),
            model: "gpt-4".to_string(),
            prompt: serde_json::json!({"messages": [{"role": "user", "content": "Hello"}]}),
            completion: Some("Hi there!".to_string()),
            usage: Some(LangfuseUsage {
                input_tokens: 10,
                output_tokens: 5,
                total_tokens: 15,
            }),
            metadata: None,
            level: Some("DEFAULT".to_string()),
        };

        assert_eq!(generation.trace_id, "trace-123");
        assert_eq!(generation.model, "gpt-4");
    }

    #[test]
    fn test_honeyhive_adapter_creation() {
        let adapter = HoneyHiveAdapter::new();
        assert_eq!(adapter.base_url, "https://api.honeyhive.ai");
        assert!(adapter.api_key.is_none());
    }

    #[test]
    fn test_honeyhive_with_api_key() {
        let adapter = HoneyHiveAdapter::new().with_api_key("hh_test_key".to_string());

        assert_eq!(adapter.api_key, Some("hh_test_key".to_string()));
    }

    #[test]
    fn test_honeyhive_event_creation() {
        let adapter = HoneyHiveAdapter::new();

        let event = adapter.create_llm_event(
            "test-project",
            "gpt-4",
            "openai",
            "Hello world",
            Some("Hi there!"),
            Some(10),
            Some(5),
        );

        assert_eq!(event.project, "test-project");
        assert_eq!(event.source, "lmdistill");
        assert_eq!(event.event_type, "model");
        assert!(event.config.is_some());
        assert_eq!(event.config.as_ref().unwrap().model, "gpt-4");
    }

    #[test]
    fn test_honeyhive_feedback() {
        let feedback = HoneyHiveFeedback {
            task_id: "task-123".to_string(),
            feedback_type: "thumbs_up".to_string(),
            value: Value::Bool(true),
            metadata: None,
        };

        assert_eq!(feedback.task_id, "task-123");
        assert_eq!(feedback.feedback_type, "thumbs_up");
    }

    #[test]
    fn test_honeyhive_metric() {
        let metric = HoneyHiveMetric {
            task_id: "task-123".to_string(),
            metric_name: "accuracy".to_string(),
            value: 0.95,
            metadata: None,
        };

        assert_eq!(metric.metric_name, "accuracy");
        assert_eq!(metric.value, 0.95);
    }

    #[test]
    fn test_langfuse_custom_base_url() {
        let adapter =
            LangfuseAdapter::new().with_base_url("https://custom.langfuse.io".to_string());

        assert_eq!(adapter.base_url, "https://custom.langfuse.io");
    }
}
