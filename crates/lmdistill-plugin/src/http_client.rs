use anyhow::Result;
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;
use parking_lot::RwLock;

/// HTTP client for plugin scripts with URL whitelisting
/// Provides safe HTTP access to plugins with security controls
pub struct PluginHttpClient {
    client: reqwest::Client,
    whitelist: Arc<RwLock<HashSet<String>>>,
}

impl PluginHttpClient {
    /// Create a new HTTP client with default whitelist
    pub fn new() -> Self {
        let mut whitelist = HashSet::new();

        // Default whitelisted domains for common integrations
        whitelist.insert("api.openai.com".to_string());
        whitelist.insert("api.anthropic.com".to_string());
        whitelist.insert("api.langfuse.com".to_string());
        whitelist.insert("api.honeyhive.ai".to_string());
        whitelist.insert("tensorz.ai".to_string());
        whitelist.insert("litellm.ai".to_string());

        Self {
            client: reqwest::Client::new(),
            whitelist: Arc::new(RwLock::new(whitelist)),
        }
    }

    /// Add a domain to the whitelist
    pub fn add_to_whitelist(&self, domain: &str) {
        self.whitelist.write().insert(domain.to_string());
    }

    /// Remove a domain from the whitelist
    pub fn remove_from_whitelist(&self, domain: &str) {
        self.whitelist.write().remove(domain);
    }

    /// Check if a URL is whitelisted
    pub fn is_whitelisted(&self, url: &str) -> bool {
        if let Ok(parsed_url) = url::Url::parse(url) {
            if let Some(host) = parsed_url.host_str() {
                return self.whitelist.read().contains(host);
            }
        }
        false
    }

    /// Make a GET request
    pub async fn get(&self, url: &str) -> Result<String> {
        if !self.is_whitelisted(url) {
            anyhow::bail!("URL not whitelisted: {}", url);
        }

        let response = self.client
            .get(url)
            .send()
            .await?;

        if !response.status().is_success() {
            anyhow::bail!("HTTP request failed with status: {}", response.status());
        }

        Ok(response.text().await?)
    }

    /// Make a GET request and parse JSON
    pub async fn get_json(&self, url: &str) -> Result<Value> {
        let text = self.get(url).await?;
        let json: Value = serde_json::from_str(&text)?;
        Ok(json)
    }

    /// Make a POST request with JSON body
    pub async fn post_json(&self, url: &str, body: &Value) -> Result<String> {
        if !self.is_whitelisted(url) {
            anyhow::bail!("URL not whitelisted: {}", url);
        }

        let response = self.client
            .post(url)
            .json(body)
            .send()
            .await?;

        if !response.status().is_success() {
            anyhow::bail!("HTTP request failed with status: {}", response.status());
        }

        Ok(response.text().await?)
    }

    /// Make a POST request and parse JSON response
    pub async fn post_json_response(&self, url: &str, body: &Value) -> Result<Value> {
        let text = self.post_json(url, body).await?;
        let json: Value = serde_json::from_str(&text)?;
        Ok(json)
    }
}

impl Default for PluginHttpClient {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_http_client_creation() {
        let client = PluginHttpClient::new();
        assert!(client.is_whitelisted("https://api.openai.com/v1/models"));
        assert!(!client.is_whitelisted("https://evil.com/steal-data"));
    }

    #[test]
    fn test_whitelist_management() {
        let client = PluginHttpClient::new();

        assert!(!client.is_whitelisted("https://example.com/api"));

        client.add_to_whitelist("example.com");
        assert!(client.is_whitelisted("https://example.com/api"));

        client.remove_from_whitelist("example.com");
        assert!(!client.is_whitelisted("https://example.com/api"));
    }

    #[test]
    fn test_url_parsing() {
        let client = PluginHttpClient::new();

        // Valid whitelisted URL
        assert!(client.is_whitelisted("https://api.openai.com/v1/models"));

        // Same domain with different path
        assert!(client.is_whitelisted("https://api.openai.com/v1/chat/completions"));

        // Different subdomain
        assert!(!client.is_whitelisted("https://evil.api.openai.com/steal"));

        // Invalid URL
        assert!(!client.is_whitelisted("not a url"));
    }

    #[tokio::test]
    async fn test_get_request_blocks_non_whitelisted() {
        let client = PluginHttpClient::new();

        let result = client.get("https://evil.com/api").await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("not whitelisted"));
    }

    #[tokio::test]
    async fn test_post_request_blocks_non_whitelisted() {
        let client = PluginHttpClient::new();
        let body = serde_json::json!({"test": "data"});

        let result = client.post_json("https://evil.com/api", &body).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("not whitelisted"));
    }
}
