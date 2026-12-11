use anyhow::{Context, Result};
use lmdistill_core::{OperationalMode, ProviderType, RedactionPolicy, TenantId};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;

/// Main application configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub server: ServerConfig,

    #[serde(default)]
    pub storage: StorageConfig,

    #[serde(default)]
    pub routing: RoutingConfig,

    #[serde(default)]
    pub plugins: PluginConfig,

    #[serde(default)]
    pub tenants: HashMap<String, TenantConfigFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    #[serde(default = "default_bind")]
    pub bind: String,

    #[serde(default = "default_workers")]
    pub workers: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind: default_bind(),
            workers: default_workers(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageConfig {
    #[serde(default = "default_metadata_path")]
    pub metadata_path: String,

    #[serde(default = "default_observations_path")]
    pub observations_path: String,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            metadata_path: default_metadata_path(),
            observations_path: default_observations_path(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,

    #[serde(default = "default_similarity_threshold")]
    pub similarity_threshold: f32,

    #[serde(default = "default_cache_size")]
    pub embedding_cache_size: usize,

    #[serde(default)]
    pub patterns: Vec<RoutingPattern>,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            similarity_threshold: default_similarity_threshold(),
            embedding_cache_size: default_cache_size(),
            patterns: vec![],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingPattern {
    pub name: String,
    pub pattern: String,
    pub model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginConfig {
    #[serde(default)]
    pub enabled: bool,

    #[serde(default)]
    pub paths: Vec<String>,

    #[serde(default)]
    pub hooks: HashMap<String, Vec<String>>,
}

impl Default for PluginConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            paths: vec![],
            hooks: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TenantConfigFile {
    pub name: String,

    #[serde(default = "default_observation_mode")]
    pub mode: String,

    #[serde(default)]
    pub routing_enabled: bool,

    #[serde(default = "default_similarity_threshold")]
    pub routing_threshold: f32,

    #[serde(default = "default_redaction_policy")]
    pub redaction_policy: String,

    pub provider_credentials: HashMap<String, ProviderCredentialsFile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderCredentialsFile {
    pub api_key: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub organization: Option<String>,

    /// Provider type (openai, anthropic, azure, bedrock, google)
    #[serde(default)]
    pub provider_type: Option<String>,

    /// Azure deployment name
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deployment: Option<String>,

    /// Azure API version
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_version: Option<String>,

    /// AWS region (for Bedrock)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,

    /// GCP project ID (for Google/Vertex AI)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,

    /// GCP location (for Google/Vertex AI)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
}

impl Config {
    /// Load configuration from YAML file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = std::fs::read_to_string(path.as_ref()).context(format!(
            "Failed to read config file: {}",
            path.as_ref().display()
        ))?;

        // Expand environment variables
        let expanded = Self::expand_env_vars(&content);

        let config: Config =
            serde_yaml::from_str(&expanded).context("Failed to parse config file")?;

        Ok(config)
    }

    /// Expand environment variables in format ${VAR_NAME}
    fn expand_env_vars(content: &str) -> String {
        let re = regex::Regex::new(r"\$\{([A-Za-z0-9_]+)\}").unwrap();

        re.replace_all(content, |caps: &regex::Captures| {
            let var_name = &caps[1];
            std::env::var(var_name).unwrap_or_else(|_| {
                tracing::warn!(
                    "Environment variable {} not found, using empty string",
                    var_name
                );
                String::new()
            })
        })
        .to_string()
    }

    /// Convert file config to runtime TenantConfig
    pub fn to_tenant_config(
        &self,
        tenant_id: &str,
        file_config: &TenantConfigFile,
    ) -> lmdistill_core::TenantConfig {
        use lmdistill_core::{ProviderCredentials, TenantConfig};

        let mode = match file_config.mode.as_str() {
            "observation" => OperationalMode::Observation,
            "analysis" => OperationalMode::Analysis,
            "ab_testing" => OperationalMode::ABTesting,
            "production" => OperationalMode::Production,
            _ => {
                tracing::warn!(
                    "Unknown mode '{}', defaulting to observation",
                    file_config.mode
                );
                OperationalMode::Observation
            }
        };

        let redaction_policy = match file_config.redaction_policy.as_str() {
            "full" => RedactionPolicy::Full,
            "redacted" => RedactionPolicy::Redacted,
            "embeddings_only" => RedactionPolicy::EmbeddingsOnly,
            "hashed" => RedactionPolicy::Hashed,
            _ => {
                tracing::warn!(
                    "Unknown redaction policy '{}', defaulting to redacted",
                    file_config.redaction_policy
                );
                RedactionPolicy::Redacted
            }
        };

        let provider_credentials = file_config
            .provider_credentials
            .iter()
            .map(|(name, creds)| {
                // Parse provider type from string
                let provider_type = creds
                    .provider_type
                    .as_ref()
                    .map(|s| match s.to_lowercase().as_str() {
                        "openai" => ProviderType::OpenAI,
                        "anthropic" => ProviderType::Anthropic,
                        "azure" => ProviderType::Azure,
                        "bedrock" => ProviderType::Bedrock,
                        "google" | "vertex" => ProviderType::Google,
                        _ => ProviderType::OpenAI,
                    })
                    .unwrap_or(ProviderType::OpenAI);

                (
                    name.clone(),
                    ProviderCredentials {
                        provider_type,
                        api_key: creds.api_key.clone(),
                        base_url: creds.base_url.clone(),
                        organization: creds.organization.clone(),
                        deployment: creds.deployment.clone(),
                        api_version: creds.api_version.clone(),
                        region: creds.region.clone(),
                        project_id: creds.project_id.clone(),
                        location: creds.location.clone(),
                    },
                )
            })
            .collect();

        TenantConfig {
            id: TenantId::new(tenant_id),
            name: file_config.name.clone(),
            mode,
            routing_enabled: file_config.routing_enabled,
            routing_threshold: file_config.routing_threshold,
            provider_credentials,
            redaction_policy,
            created_at: chrono::Utc::now(),
            updated_at: chrono::Utc::now(),
        }
    }
}

// Default value functions
fn default_bind() -> String {
    "127.0.0.1:8000".to_string()
}

fn default_workers() -> usize {
    4
}

fn default_metadata_path() -> String {
    "data/metadata".to_string()
}

fn default_observations_path() -> String {
    "data/observations".to_string()
}

fn default_true() -> bool {
    true
}

fn default_similarity_threshold() -> f32 {
    0.85
}

fn default_cache_size() -> usize {
    10_000
}

fn default_observation_mode() -> String {
    "observation".to_string()
}

fn default_redaction_policy() -> String {
    "redacted".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_env_var_expansion() {
        std::env::set_var("TEST_API_KEY", "sk-test123");

        let content = r#"
api_key: "${TEST_API_KEY}"
other: "no_var"
"#;

        let expanded = Config::expand_env_vars(content);
        assert!(expanded.contains("sk-test123"));
        assert!(expanded.contains("no_var"));
    }
}
