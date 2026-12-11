use crate::config::Config;
use anyhow::Result;
use lmdistill_storage::MetadataStore;
use std::sync::Arc;

/// Initialize tenants from configuration
pub async fn initialize_tenants(
    metadata_store: &Arc<MetadataStore>,
    config: &Config,
) -> Result<()> {
    tracing::info!(
        "Initializing {} tenants from config...",
        config.tenants.len()
    );

    for (tenant_id, tenant_config) in &config.tenants {
        // Check if tenant already exists
        let tenant = config.to_tenant_config(tenant_id, tenant_config);

        match metadata_store.get_tenant(&tenant.id) {
            Ok(Some(_existing)) => {
                tracing::debug!("Tenant '{}' already exists, updating...", tenant_id);
                // Update existing tenant
                metadata_store.set_tenant(&tenant)?;
                tracing::info!("Updated tenant: {} (mode: {:?})", tenant_id, tenant.mode);
            }
            Ok(None) => {
                // Create new tenant
                metadata_store.set_tenant(&tenant)?;
                tracing::info!("Created tenant: {} (mode: {:?})", tenant_id, tenant.mode);
            }
            Err(e) => {
                tracing::error!("Failed to check tenant '{}': {}", tenant_id, e);
            }
        }
    }

    // Ensure default tenant exists if not in config
    if !config.tenants.contains_key("default") {
        tracing::warn!("No 'default' tenant in config, creating with defaults");
        let default_tenant = create_default_tenant();
        metadata_store.set_tenant(&default_tenant)?;
        tracing::info!("Created default tenant");
    }

    Ok(())
}

/// Create a default tenant configuration
fn create_default_tenant() -> lmdistill_core::TenantConfig {
    use lmdistill_core::{OperationalMode, RedactionPolicy, TenantConfig, TenantId};
    use std::collections::HashMap;

    TenantConfig {
        id: TenantId::new("default"),
        name: "Default Tenant".to_string(),
        mode: OperationalMode::Observation,
        routing_enabled: false,
        routing_threshold: 0.85,
        provider_credentials: HashMap::new(),
        redaction_policy: RedactionPolicy::Redacted,
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
    }
}
