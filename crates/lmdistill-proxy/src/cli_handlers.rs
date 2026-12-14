use crate::cli::{ClusterAction, PluginAction};
use crate::management_handlers::{ClusterListResponse, TriggerClusteringRequest};
use anyhow::Result;
use serde_json::Value;

/// Execute cluster management command
pub async fn handle_cluster_command(action: ClusterAction, api_url: &str) -> Result<()> {
    match action {
        ClusterAction::List { tenant } => {
            list_clusters(&tenant, api_url).await?;
        }
        ClusterAction::Show { tenant, cluster } => {
            show_cluster(&tenant, &cluster, api_url).await?;
        }
        ClusterAction::Analyze { tenant } => {
            analyze_clusters(&tenant, api_url).await?;
        }
        ClusterAction::Delete { tenant, cluster } => {
            delete_cluster(&tenant, &cluster, api_url).await?;
        }
    }
    Ok(())
}

/// Execute plugin management command
pub async fn handle_plugin_command(action: PluginAction, api_url: &str) -> Result<()> {
    match action {
        PluginAction::List => {
            list_plugins(api_url).await?;
        }
        PluginAction::Load { name, path, hook } => {
            load_plugin(&name, &path.to_string_lossy(), &hook, api_url).await?;
        }
        PluginAction::Reload { name } => {
            reload_plugin(&name, api_url).await?;
        }
        PluginAction::Unload { name } => {
            unload_plugin(&name, api_url).await?;
        }
    }
    Ok(())
}

/// List all clusters for a tenant
async fn list_clusters(tenant_id: &str, api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("{}/api/clusters?tenant_id={}", api_url, tenant_id);

    let response = client.get(&url).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to list clusters: {}", response.status());
    }

    let cluster_list: ClusterListResponse = response.json().await?;

    println!("Clusters for tenant '{}':", tenant_id);
    println!("Total: {}\n", cluster_list.total);

    if cluster_list.clusters.is_empty() {
        println!("No clusters found.");
        return Ok(());
    }

    for cluster in &cluster_list.clusters {
        println!("Cluster ID: {}", cluster.id);
        println!("  Label: {}", cluster.label);
        println!("  Size: {} samples", cluster.size);
        println!("  Complexity Score: {:.2}", cluster.complexity_score);
        println!("  Recommended Model: {}", cluster.recommended_model);
        println!("  Estimated Savings: ${:.4}", cluster.estimated_savings);
        println!("  Priority Score: {:.2}", cluster.priority_score);
        if !cluster.keywords.is_empty() {
            println!("  Keywords: {}", cluster.keywords.join(", "));
        }
        println!();
    }

    Ok(())
}

/// Show detailed information about a specific cluster
async fn show_cluster(tenant_id: &str, cluster_id: &str, api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!(
        "{}/api/clusters/{}?tenant_id={}",
        api_url, cluster_id, tenant_id
    );

    let response = client.get(&url).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to get cluster: {}", response.status());
    }

    let cluster: Value = response.json().await?;

    println!("Cluster Details:");
    println!("{}", serde_json::to_string_pretty(&cluster)?);

    Ok(())
}

/// Trigger clustering analysis for a tenant
async fn analyze_clusters(tenant_id: &str, api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("{}/api/clusters/trigger", api_url);

    let request = TriggerClusteringRequest {
        tenant_id: tenant_id.to_string(),
    };

    let response = client.post(&url).json(&request).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to trigger clustering: {}", response.status());
    }

    let result: Value = response.json().await?;

    println!("Clustering Analysis Triggered:");
    println!(
        "  Status: {}",
        result["status"].as_str().unwrap_or("unknown")
    );
    println!("  Message: {}", result["message"].as_str().unwrap_or(""));
    println!(
        "  Tenant ID: {}",
        result["tenant_id"].as_str().unwrap_or(tenant_id)
    );

    Ok(())
}

/// Delete a cluster
async fn delete_cluster(tenant_id: &str, cluster_id: &str, api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!(
        "{}/api/clusters/{}?tenant_id={}",
        api_url, cluster_id, tenant_id
    );

    let response = client.delete(&url).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to delete cluster: {}", response.status());
    }

    println!(
        "Cluster '{}' deleted successfully for tenant '{}'",
        cluster_id, tenant_id
    );

    Ok(())
}

/// List all loaded plugins
async fn list_plugins(api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("{}/api/plugins", api_url);

    let response = client.get(&url).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to list plugins: {}", response.status());
    }

    let plugins: Value = response.json().await?;

    println!("Loaded Plugins:");
    println!("{}", serde_json::to_string_pretty(&plugins)?);

    Ok(())
}

/// Load a plugin
async fn load_plugin(name: &str, path: &str, hook: &str, api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("{}/api/plugins", api_url);

    let body = serde_json::json!({
        "name": name,
        "path": path,
        "hook": hook,
    });

    let response = client.post(&url).json(&body).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to load plugin: {}", response.status());
    }

    println!("Plugin '{}' loaded successfully", name);
    println!("  Path: {}", path);
    println!("  Hook: {}", hook);

    Ok(())
}

/// Reload a plugin (hot reload)
async fn reload_plugin(name: &str, api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("{}/api/plugins/{}/reload", api_url, name);

    let response = client.post(&url).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to reload plugin: {}", response.status());
    }

    println!("Plugin '{}' reloaded successfully", name);

    Ok(())
}

/// Unload a plugin
async fn unload_plugin(name: &str, api_url: &str) -> Result<()> {
    let client = reqwest::Client::new();
    let url = format!("{}/api/plugins/{}", api_url, name);

    let response = client.delete(&url).send().await?;

    if !response.status().is_success() {
        anyhow::bail!("Failed to unload plugin: {}", response.status());
    }

    println!("Plugin '{}' unloaded successfully", name);

    Ok(())
}

/// Download captured observations as JSON Lines from a running proxy.
pub async fn export_observations(
    tenant_id: &str,
    limit: Option<usize>,
    output: Option<&std::path::Path>,
    api_url: &str,
) -> Result<()> {
    let client = reqwest::Client::new();
    let mut request = client
        .get(format!("{}/api/observations/export", api_url))
        .query(&[("tenant_id", tenant_id)]);
    if let Some(limit) = limit {
        request = request.query(&[("limit", limit)]);
    }
    let response = request.send().await?;
    if !response.status().is_success() {
        anyhow::bail!("Failed to export observations: {}", response.status());
    }
    let body = response.bytes().await?;
    let count = body.iter().filter(|b| **b == b'\n').count();
    match output {
        Some(path) => {
            std::fs::write(path, &body)?;
            eprintln!(
                "Exported {} observations for tenant '{}' to {}",
                count,
                tenant_id,
                path.display()
            );
        }
        None => {
            use std::io::Write;
            std::io::stdout().write_all(&body)?;
        }
    }
    Ok(())
}

/// Run the Python training CLI (`lmdistill-train`) with the given arguments and
/// return its exit code. `LMDISTILL_TRAIN_BIN` overrides the program name.
pub fn run_train(args: &[String]) -> i32 {
    let program =
        std::env::var("LMDISTILL_TRAIN_BIN").unwrap_or_else(|_| "lmdistill-train".to_string());
    match std::process::Command::new(&program).args(args).status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            eprintln!(
                "error: `lmdistill train` needs the Python package: \
                 pip install 'lmdistill @ git+https://github.com/goodput-dev/lmdistill#subdirectory=python' \
                 (or `pip install -e python/` from a checkout); {} was not found on PATH",
                program
            );
            127
        }
        Err(err) => {
            eprintln!("error: failed to run {}: {}", program, err);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cluster_command_construction() {
        // Test that we can construct cluster commands
        let action = ClusterAction::List {
            tenant: "test-tenant".to_string(),
        };
        assert!(matches!(action, ClusterAction::List { .. }));
    }

    #[test]
    fn test_plugin_command_construction() {
        // Test that we can construct plugin commands
        let action = PluginAction::List;
        assert!(matches!(action, PluginAction::List));
    }
}
