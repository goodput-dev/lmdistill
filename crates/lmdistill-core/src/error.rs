use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Tenant not found: {0}")]
    TenantNotFound(String),

    #[error("Cluster not found: {0}")]
    ClusterNotFound(String),

    #[error("Provider error: {0}")]
    ProviderError(String),

    #[error("Storage error: {0}")]
    StorageError(String),

    #[error("Routing error: {0}")]
    RoutingError(String),

    #[error("Plugin error: {0}")]
    PluginError(String),

    #[error("Serialization error: {0}")]
    SerializationError(String),

    #[error("Timeout error: {0}")]
    Timeout(String),

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("Internal error: {0}")]
    Internal(String),
}

pub type Result<T> = std::result::Result<T, Error>;

// =============================================================================
// From implementations for common error types
// =============================================================================

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Internal(format!("IO error: {}", e))
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::SerializationError(format!("JSON error: {}", e))
    }
}

impl From<reqwest::Error> for Error {
    fn from(e: reqwest::Error) -> Self {
        if e.is_timeout() {
            Error::Timeout(format!("Request timeout: {}", e))
        } else if e.is_connect() {
            Error::ProviderError(format!("Connection error: {}", e))
        } else {
            Error::ProviderError(format!("HTTP error: {}", e))
        }
    }
}

impl From<anyhow::Error> for Error {
    fn from(e: anyhow::Error) -> Self {
        Error::Internal(e.to_string())
    }
}

impl From<String> for Error {
    fn from(s: String) -> Self {
        Error::Internal(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Self {
        Error::Internal(s.to_string())
    }
}

// =============================================================================
// Utility methods for Error
// =============================================================================

impl Error {
    /// Check if this is a retryable error
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Error::Timeout(_) | Error::ProviderError(_)
        )
    }

    /// Check if this is a client error (bad request)
    pub fn is_client_error(&self) -> bool {
        matches!(
            self,
            Error::InvalidRequest(_)
                | Error::ModelNotFound(_)
                | Error::TenantNotFound(_)
                | Error::ClusterNotFound(_)
        )
    }

    /// Get HTTP status code for this error
    pub fn status_code(&self) -> u16 {
        match self {
            Error::InvalidRequest(_) => 400,
            Error::ModelNotFound(_) => 404,
            Error::TenantNotFound(_) => 404,
            Error::ClusterNotFound(_) => 404,
            Error::ProviderError(_) => 502,
            Error::Timeout(_) => 504,
            Error::ConfigError(_) => 500,
            _ => 500,
        }
    }
}
