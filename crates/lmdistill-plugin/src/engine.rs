use crate::hooks::{HookType, HookResult};
use crate::metrics::PluginMetrics;
use lmdistill_core::{Error, Result};
use rhai::{Engine, AST, Scope, Dynamic};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use parking_lot::RwLock;
use std::time::{Duration, Instant};

/// Plugin configuration
#[derive(Debug, Clone)]
pub struct PluginConfig {
    pub script_path: String,
    pub enabled: bool,
    pub timeout_ms: u64,
}

/// Plugin engine for executing Rhai scripts
pub struct PluginEngine {
    engine: Engine,
    scripts: RwLock<HashMap<String, Arc<AST>>>,
    hooks: RwLock<HashMap<HookType, Vec<String>>>,
    metrics: Arc<PluginMetrics>,
}

impl PluginEngine {
    pub fn new() -> Self {
        let mut engine = Engine::new();

        // Configure sandbox restrictions
        engine.set_max_expr_depths(100, 50); // Limit recursion
        engine.set_max_operations(10_000); // Limit operations
        engine.set_max_string_size(1_000_000); // 1MB max string

        // Disable dangerous operations
        engine.set_allow_looping(false);
        engine.set_allow_shadowing(false);

        // Register helper functions
        Self::register_helpers(&mut engine);

        Self {
            engine,
            scripts: RwLock::new(HashMap::new()),
            hooks: RwLock::new(HashMap::new()),
            metrics: Arc::new(PluginMetrics::new()),
        }
    }

    /// Load a plugin script from file
    pub fn load_script<P: AsRef<Path>>(&self, name: &str, path: P) -> Result<()> {
        let script = std::fs::read_to_string(path)
            .map_err(|e| Error::PluginError(format!("Failed to read script: {}", e)))?;

        let ast = self.engine
            .compile(&script)
            .map_err(|e| Error::PluginError(format!("Failed to compile script: {}", e)))?;

        self.scripts.write().insert(name.to_string(), Arc::new(ast));

        tracing::info!("Loaded plugin script: {}", name);
        Ok(())
    }

    /// Register a hook handler
    pub fn register_hook(&self, hook_type: HookType, script_name: String) {
        self.hooks.write()
            .entry(hook_type)
            .or_insert_with(Vec::new)
            .push(script_name);
    }

    /// Execute a hook with timeout
    pub fn execute_hook<T: serde::Serialize>(
        &self,
        hook_type: HookType,
        context: &T,
    ) -> HookResult {
        let start = Instant::now();

        // Get hooks for this type
        let hooks = self.hooks.read();
        let script_names = match hooks.get(&hook_type) {
            Some(names) if !names.is_empty() => names.clone(),
            _ => return HookResult::NoHook,
        };
        drop(hooks);

        // Execute first matching hook (for now, could support chaining)
        for script_name in &script_names {
            let result = self.execute_script_hook(script_name, hook_type, context);

            // Record metrics
            let duration = start.elapsed();
            self.metrics.record_execution(hook_type, &script_name, duration, result.is_success());

            if result.is_success() {
                return result;
            }
        }

        HookResult::NoHook
    }

    /// Execute a specific script hook
    fn execute_script_hook<T: serde::Serialize>(
        &self,
        script_name: &str,
        hook_type: HookType,
        context: &T,
    ) -> HookResult {
        // Get script AST
        let scripts = self.scripts.read();
        let ast = match scripts.get(script_name) {
            Some(ast) => Arc::clone(ast),
            None => return HookResult::Error(format!("Script not found: {}", script_name)),
        };
        drop(scripts);

        // Prepare scope with context
        let mut scope = Scope::new();

        // Convert context to Rhai Dynamic
        let context_json = match serde_json::to_string(context) {
            Ok(json) => json,
            Err(e) => return HookResult::Error(format!("Failed to serialize context: {}", e)),
        };

        // Parse JSON in Rhai (simplified - in production would use better serialization)
        scope.push("context_json", context_json);

        // Call hook function
        let hook_fn = hook_type.as_str();
        let timeout = Duration::from_millis(hook_type.timeout_ms());

        // Execute with timeout (simplified - would use tokio timeout in production)
        match self.engine.call_fn::<Dynamic>(&mut scope, &ast, hook_fn, ()) {
            Ok(result) => HookResult::Success(result),
            Err(e) => HookResult::Error(format!("Hook execution failed: {}", e)),
        }
    }

    /// Register helper functions available to scripts
    fn register_helpers(engine: &mut Engine) {
        // Register JSON parsing helper
        engine.register_fn("parse_json", |s: &str| -> rhai::Map {
            serde_json::from_str::<serde_json::Value>(s)
                .ok()
                .and_then(|v| {
                    if let serde_json::Value::Object(map) = v {
                        let mut rhai_map = rhai::Map::new();
                        for (k, v) in map {
                            if let serde_json::Value::String(s) = v {
                                rhai_map.insert(k.into(), s.into());
                            }
                        }
                        Some(rhai_map)
                    } else {
                        None
                    }
                })
                .unwrap_or_default()
        });

        // Register logging helper
        engine.register_fn("log_info", |msg: &str| {
            tracing::info!("[plugin] {}", msg);
        });

        engine.register_fn("log_warn", |msg: &str| {
            tracing::warn!("[plugin] {}", msg);
        });

        // Would register more helpers for:
        // - http_post_safe: Make HTTP requests to whitelisted URLs
        // - get_pricing: Access LiteLLM pricing data
        // - emit_metric: Record custom metrics
    }

    /// Reload a script (hot reload)
    pub fn reload_script<P: AsRef<Path>>(&self, name: &str, path: P) -> Result<()> {
        self.load_script(name, path)?;
        tracing::info!("Reloaded plugin script: {}", name);
        Ok(())
    }

    /// Get metrics
    pub fn metrics(&self) -> Arc<PluginMetrics> {
        Arc::clone(&self.metrics)
    }
}

impl Default for PluginEngine {
    fn default() -> Self {
        Self::new()
    }
}
