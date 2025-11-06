use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// TensorZero adapter for LLM Gateway integration
/// Provides helpers for integrating with TensorZero's LLM routing and optimization platform
#[derive(Debug, Clone)]
pub struct TensorZeroAdapter {
    api_key: Option<String>,
    base_url: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TensorZeroRequest {
    pub function_name: String,
    pub episode_id: Option<String>,
    pub input: Value,
    pub stream: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TensorZeroResponse {
    pub inference_id: String,
    pub episode_id: String,
    pub variant_name: String,
    pub content: Vec<ContentBlock>,
    pub usage: Usage,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ContentBlock {
    #[serde(rename = "type")]
    pub block_type: String,
    pub text: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TensorZeroFeedback {
    pub inference_id: String,
    pub metric_name: String,
    pub value: f64,
}

impl TensorZeroAdapter {
    /// Create a new TensorZero adapter
    pub fn new() -> Self {
        Self {
            api_key: None,
            base_url: "https://api.tensorzero.com".to_string(),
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

    /// Make an inference request
    pub async fn inference(&self, request: TensorZeroRequest) -> Result<TensorZeroResponse> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(&format!("{}/inference", self.base_url))
            .json(&request);

        if let Some(api_key) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {}", api_key));
        }

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!("TensorZero request failed: {}", response.status());
        }

        Ok(response.json().await?)
    }

    /// Send feedback for an inference
    pub async fn feedback(&self, feedback: TensorZeroFeedback) -> Result<()> {
        let client = reqwest::Client::new();

        let mut req = client
            .post(&format!("{}/feedback", self.base_url))
            .json(&feedback);

        if let Some(api_key) = &self.api_key {
            req = req.header("Authorization", format!("Bearer {}", api_key));
        }

        let response = req.send().await?;

        if !response.status().is_success() {
            anyhow::bail!("TensorZero feedback failed: {}", response.status());
        }

        Ok(())
    }

    /// Convert LMDistill request to TensorZero request
    pub fn convert_request(
        &self,
        function_name: &str,
        messages: Value,
        episode_id: Option<String>,
    ) -> TensorZeroRequest {
        TensorZeroRequest {
            function_name: function_name.to_string(),
            episode_id,
            input: serde_json::json!({
                "messages": messages
            }),
            stream: Some(false),
        }
    }

    /// Convert TensorZero response to standard format
    pub fn extract_content(&self, response: &TensorZeroResponse) -> Option<String> {
        response
            .content
            .iter()
            .find(|block| block.block_type == "text")
            .and_then(|block| block.text.clone())
    }
}

impl Default for TensorZeroAdapter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adapter_creation() {
        let adapter = TensorZeroAdapter::new();
        assert_eq!(adapter.base_url, "https://api.tensorzero.com");
        assert!(adapter.api_key.is_none());
    }

    #[test]
    fn test_with_api_key() {
        let adapter = TensorZeroAdapter::new()
            .with_api_key("test-key".to_string());

        assert_eq!(adapter.api_key, Some("test-key".to_string()));
    }

    #[test]
    fn test_with_base_url() {
        let adapter = TensorZeroAdapter::new()
            .with_base_url("https://custom.tensorzero.com".to_string());

        assert_eq!(adapter.base_url, "https://custom.tensorzero.com");
    }

    #[test]
    fn test_convert_request() {
        let adapter = TensorZeroAdapter::new();

        let messages = serde_json::json!([
            {"role": "user", "content": "Hello"}
        ]);

        let request = adapter.convert_request("chat", messages, Some("episode-123".to_string()));

        assert_eq!(request.function_name, "chat");
        assert_eq!(request.episode_id, Some("episode-123".to_string()));
        assert_eq!(request.stream, Some(false));
    }

    #[test]
    fn test_extract_content() {
        let adapter = TensorZeroAdapter::new();

        let response = TensorZeroResponse {
            inference_id: "inf-123".to_string(),
            episode_id: "ep-123".to_string(),
            variant_name: "variant-1".to_string(),
            content: vec![
                ContentBlock {
                    block_type: "text".to_string(),
                    text: Some("Hello world".to_string()),
                },
            ],
            usage: Usage {
                input_tokens: 10,
                output_tokens: 5,
            },
        };

        let content = adapter.extract_content(&response);
        assert_eq!(content, Some("Hello world".to_string()));
    }

    #[test]
    fn test_feedback_creation() {
        let feedback = TensorZeroFeedback {
            inference_id: "inf-123".to_string(),
            metric_name: "thumbs_up".to_string(),
            value: 1.0,
        };

        assert_eq!(feedback.inference_id, "inf-123");
        assert_eq!(feedback.metric_name, "thumbs_up");
        assert_eq!(feedback.value, 1.0);
    }
}
