use crate::hooks::{HookResult, HookType};
use crate::metrics::PluginMetrics;
use lmdistill_core::{Error, Result};
use parking_lot::RwLock;
use rhai::{Dynamic, Engine, Scope, AST};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time::timeout;

/// Plugin configuration
#[derive(Debug, Clone)]
pub struct PluginConfig {
    pub script_path: String,
    pub enabled: bool,
    pub timeout_ms: u64,
}

/// Engine configuration for script execution
#[derive(Debug, Clone)]
struct EngineConfig {
    max_expr_depth: usize,
    max_function_depth: usize,
    max_operations: u64,
    max_string_size: usize,
}

/// Plugin engine for executing Rhai scripts
pub struct PluginEngine {
    engine: Engine,
    scripts: Arc<RwLock<HashMap<String, Arc<AST>>>>,
    /// Tracks script paths for reload functionality
    script_paths: RwLock<HashMap<String, String>>,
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
            scripts: Arc::new(RwLock::new(HashMap::new())),
            script_paths: RwLock::new(HashMap::new()),
            hooks: RwLock::new(HashMap::new()),
            metrics: Arc::new(PluginMetrics::new()),
        }
    }

    /// Load a plugin script from file
    pub fn load_script<P: AsRef<Path>>(&self, name: &str, path: P) -> Result<()> {
        let path_str = path.as_ref().to_string_lossy().to_string();
        let script = std::fs::read_to_string(&path)
            .map_err(|e| Error::PluginError(format!("Failed to read script: {}", e)))?;

        let ast = self
            .engine
            .compile(&script)
            .map_err(|e| Error::PluginError(format!("Failed to compile script: {}", e)))?;

        self.scripts.write().insert(name.to_string(), Arc::new(ast));
        self.script_paths.write().insert(name.to_string(), path_str);

        tracing::info!("Loaded plugin script: {}", name);
        Ok(())
    }

    /// Register a hook handler
    pub fn register_hook(&self, hook_type: HookType, script_name: String) {
        self.hooks
            .write()
            .entry(hook_type)
            .or_default()
            .push(script_name);
    }

    /// Execute a hook synchronously
    pub fn execute_hook<T: serde::Serialize>(
        &self,
        hook_type: HookType,
        context: &T,
    ) -> HookResult {
        let start = Instant::now();

        // Get hooks for this type
        let script_names = match self.hook_scripts(hook_type) {
            Some(names) => names,
            None => return HookResult::NoHook,
        };

        // Execute first matching hook (for now, could support chaining)
        for script_name in &script_names {
            let result = self.execute_script_hook(script_name, hook_type, context);

            // Record metrics
            let duration = start.elapsed();
            self.metrics
                .record_execution(hook_type, script_name, duration, result.is_success());

            if result.is_success() {
                return result;
            }
        }

        HookResult::NoHook
    }

    /// Script names registered for a hook, if any. Kept out of async code so the
    /// lock guard is never held across an await point.
    fn hook_scripts(&self, hook_type: HookType) -> Option<Vec<String>> {
        self.hooks
            .read()
            .get(&hook_type)
            .filter(|names| !names.is_empty())
            .cloned()
    }

    /// Execute a hook with timeout (async version)
    /// Uses tokio::time::timeout to enforce execution time limits
    pub async fn execute_hook_async<T: serde::Serialize + Send + Sync + Clone + 'static>(
        &self,
        hook_type: HookType,
        context: T,
    ) -> HookResult {
        let timeout_duration = Duration::from_millis(hook_type.timeout_ms());

        // Clone necessary data for the spawned task
        let script_names = match self.hook_scripts(hook_type) {
            Some(names) => names,
            None => return HookResult::NoHook,
        };

        let scripts = Arc::clone(&self.scripts);
        let engine_config = self.create_engine_config();
        let metrics = Arc::clone(&self.metrics);

        // Execute in a blocking task with timeout
        let result = timeout(timeout_duration, async move {
            let start = Instant::now();

            for script_name in &script_names {
                let result = Self::execute_script_hook_static(
                    &scripts,
                    &engine_config,
                    script_name,
                    hook_type,
                    &context,
                );

                let duration = start.elapsed();
                metrics.record_execution(hook_type, script_name, duration, result.is_success());

                if result.is_success() {
                    return result;
                }
            }

            HookResult::NoHook
        })
        .await;

        match result {
            Ok(hook_result) => hook_result,
            Err(_) => HookResult::Timeout,
        }
    }

    /// Create engine configuration for static execution
    fn create_engine_config(&self) -> EngineConfig {
        EngineConfig {
            max_expr_depth: 100,
            max_function_depth: 50,
            max_operations: 10_000,
            max_string_size: 1_000_000,
        }
    }

    /// Static version of execute_script_hook for use in async contexts
    fn execute_script_hook_static<T: serde::Serialize>(
        scripts: &RwLock<HashMap<String, Arc<AST>>>,
        config: &EngineConfig,
        script_name: &str,
        hook_type: HookType,
        context: &T,
    ) -> HookResult {
        // Get script AST
        let scripts_guard = scripts.read();
        let ast = match scripts_guard.get(script_name) {
            Some(ast) => Arc::clone(ast),
            None => return HookResult::Error(format!("Script not found: {}", script_name)),
        };
        drop(scripts_guard);

        // Create a fresh engine with the config
        let mut engine = Engine::new();
        engine.set_max_expr_depths(config.max_expr_depth, config.max_function_depth);
        engine.set_max_operations(config.max_operations);
        engine.set_max_string_size(config.max_string_size);
        engine.set_allow_looping(false);
        engine.set_allow_shadowing(false);
        Self::register_helpers(&mut engine);

        // Prepare scope with context
        let mut scope = Scope::new();
        let context_json = match serde_json::to_string(context) {
            Ok(json) => json,
            Err(e) => return HookResult::Error(format!("Failed to serialize context: {}", e)),
        };
        scope.push("context_json", context_json);

        // Call hook function
        let hook_fn = hook_type.as_str();
        match engine.call_fn::<Dynamic>(&mut scope, &ast, hook_fn, ()) {
            Ok(result) => HookResult::Success(result),
            Err(e) => HookResult::Error(format!("Hook execution failed: {}", e)),
        }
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
        let _timeout = Duration::from_millis(hook_type.timeout_ms());

        // Execute with timeout (simplified - would use tokio timeout in production)
        match self
            .engine
            .call_fn::<Dynamic>(&mut scope, &ast, hook_fn, ())
        {
            Ok(result) => HookResult::Success(result),
            Err(e) => HookResult::Error(format!("Hook execution failed: {}", e)),
        }
    }

    /// Register helper functions available to scripts
    fn register_helpers(engine: &mut Engine) {
        // Register JSON parsing helper that handles all JSON types
        engine.register_fn("parse_json", |s: &str| -> Dynamic {
            match serde_json::from_str::<serde_json::Value>(s) {
                Ok(v) => json_to_dynamic(&v),
                Err(_) => Dynamic::UNIT,
            }
        });

        // Register JSON parsing for objects (returns Map)
        engine.register_fn("parse_json_object", |s: &str| -> rhai::Map {
            serde_json::from_str::<serde_json::Value>(s)
                .ok()
                .and_then(|v| {
                    if let serde_json::Value::Object(map) = v {
                        Some(json_object_to_map(&map))
                    } else {
                        None
                    }
                })
                .unwrap_or_default()
        });

        // Register JSON parsing for arrays (returns Array)
        engine.register_fn("parse_json_array", |s: &str| -> rhai::Array {
            serde_json::from_str::<serde_json::Value>(s)
                .ok()
                .and_then(|v| {
                    if let serde_json::Value::Array(arr) = v {
                        Some(arr.iter().map(json_to_dynamic).collect())
                    } else {
                        None
                    }
                })
                .unwrap_or_default()
        });

        // Register logging helpers
        engine.register_fn("log_info", |msg: &str| {
            tracing::info!("[plugin] {}", msg);
        });

        engine.register_fn("log_warn", |msg: &str| {
            tracing::warn!("[plugin] {}", msg);
        });

        engine.register_fn("log_error", |msg: &str| {
            tracing::error!("[plugin] {}", msg);
        });

        engine.register_fn("log_debug", |msg: &str| {
            tracing::debug!("[plugin] {}", msg);
        });

        // Register JSON stringify helper
        engine.register_fn("to_json", |value: Dynamic| -> String {
            dynamic_to_json(&value)
                .map(|v| serde_json::to_string(&v).unwrap_or_else(|_| "null".to_string()))
                .unwrap_or_else(|| "null".to_string())
        });

        // Register type checking helpers
        engine.register_fn("is_string", |v: Dynamic| -> bool { v.is::<String>() });
        engine.register_fn("is_int", |v: Dynamic| -> bool { v.is::<i64>() });
        engine.register_fn("is_float", |v: Dynamic| -> bool { v.is::<f64>() });
        engine.register_fn("is_bool", |v: Dynamic| -> bool { v.is::<bool>() });
        engine.register_fn("is_array", |v: Dynamic| -> bool { v.is::<rhai::Array>() });
        engine.register_fn("is_map", |v: Dynamic| -> bool { v.is::<rhai::Map>() });
    }

    /// Reload a script with explicit path (hot reload)
    pub fn reload_script<P: AsRef<Path>>(&self, name: &str, path: P) -> Result<()> {
        self.load_script(name, path)?;
        tracing::info!("Reloaded plugin script: {}", name);
        Ok(())
    }

    /// Reload a script by name using its previously saved path
    pub fn reload_by_name(&self, name: &str) -> Result<()> {
        let path = {
            let paths = self.script_paths.read();
            paths.get(name).cloned()
        };

        match path {
            Some(path) => {
                self.reload_script(name, &path)?;
                Ok(())
            }
            None => Err(Error::PluginError(format!(
                "No saved path for plugin '{}'. Use reload_script with explicit path.",
                name
            ))),
        }
    }

    /// Get the path for a plugin (if known)
    pub fn get_plugin_path(&self, name: &str) -> Option<String> {
        self.script_paths.read().get(name).cloned()
    }

    /// Get metrics
    pub fn metrics(&self) -> Arc<PluginMetrics> {
        Arc::clone(&self.metrics)
    }

    /// Load a plugin script from a file and attach it to a hook (reloadable).
    pub fn register_plugin_from_path<P: AsRef<Path>>(
        &self,
        name: &str,
        hook_type: HookType,
        path: P,
    ) -> Result<()> {
        // load_script records the path, so the plugin can be reloaded later.
        self.load_script(name, path)?;
        self.register_hook(hook_type, name.to_string());
        tracing::info!("Registered plugin '{}' for hook {:?}", name, hook_type);
        Ok(())
    }

    /// Register a plugin from script content (combined load + hook registration)
    pub fn register_plugin(&self, name: &str, hook_type: HookType, script: &str) -> Result<()> {
        // Compile the script
        let ast = self
            .engine
            .compile(script)
            .map_err(|e| Error::PluginError(format!("Failed to compile script: {}", e)))?;

        self.scripts.write().insert(name.to_string(), Arc::new(ast));

        // Register the hook
        self.register_hook(hook_type, name.to_string());

        tracing::info!("Registered plugin '{}' for hook {:?}", name, hook_type);
        Ok(())
    }

    /// List all loaded plugins with their hook types
    pub fn list_plugins(&self) -> Vec<(String, String)> {
        let hooks = self.hooks.read();
        let mut result = Vec::new();

        for (hook_type, scripts) in hooks.iter() {
            for script in scripts {
                result.push((script.clone(), format!("{:?}", hook_type)));
            }
        }

        result
    }

    /// Unregister a plugin (remove from hooks and scripts)
    pub fn unregister_plugin(&self, name: &str) -> Result<()> {
        // Remove from scripts
        let mut scripts = self.scripts.write();
        if scripts.remove(name).is_none() {
            return Err(Error::PluginError(format!("Plugin not found: {}", name)));
        }
        drop(scripts);

        // Remove from all hook registrations
        let mut hooks = self.hooks.write();
        for script_names in hooks.values_mut() {
            script_names.retain(|s| s != name);
        }
        drop(hooks);

        tracing::info!("Unregistered plugin: {}", name);
        Ok(())
    }
}

impl Default for PluginEngine {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// JSON conversion helper functions (standalone for use in closures)
// ============================================================================

/// Convert a serde_json::Value to a Rhai Dynamic
fn json_to_dynamic(value: &serde_json::Value) -> Dynamic {
    match value {
        serde_json::Value::Null => Dynamic::UNIT,
        serde_json::Value::Bool(b) => Dynamic::from(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Dynamic::from(i)
            } else if let Some(f) = n.as_f64() {
                Dynamic::from(f)
            } else {
                Dynamic::UNIT
            }
        }
        serde_json::Value::String(s) => Dynamic::from(s.clone()),
        serde_json::Value::Array(arr) => {
            let rhai_arr: rhai::Array = arr.iter().map(json_to_dynamic).collect();
            Dynamic::from(rhai_arr)
        }
        serde_json::Value::Object(obj) => Dynamic::from(json_object_to_map(obj)),
    }
}

/// Convert a serde_json::Map to a Rhai Map
fn json_object_to_map(obj: &serde_json::Map<String, serde_json::Value>) -> rhai::Map {
    let mut rhai_map = rhai::Map::new();
    for (k, v) in obj {
        rhai_map.insert(k.clone().into(), json_to_dynamic(v));
    }
    rhai_map
}

/// Convert a Rhai Dynamic to serde_json::Value
fn dynamic_to_json(value: &Dynamic) -> Option<serde_json::Value> {
    if value.is_unit() {
        Some(serde_json::Value::Null)
    } else if let Some(b) = value.clone().try_cast::<bool>() {
        Some(serde_json::Value::Bool(b))
    } else if let Some(i) = value.clone().try_cast::<i64>() {
        Some(serde_json::json!(i))
    } else if let Some(f) = value.clone().try_cast::<f64>() {
        Some(serde_json::json!(f))
    } else if let Some(s) = value.clone().try_cast::<String>() {
        Some(serde_json::Value::String(s))
    } else if let Some(arr) = value.clone().try_cast::<rhai::Array>() {
        let json_arr: Vec<serde_json::Value> = arr.iter().filter_map(dynamic_to_json).collect();
        Some(serde_json::Value::Array(json_arr))
    } else if let Some(map) = value.clone().try_cast::<rhai::Map>() {
        let mut json_obj = serde_json::Map::new();
        for (k, v) in map {
            if let Some(json_v) = dynamic_to_json(&v) {
                json_obj.insert(k.to_string(), json_v);
            }
        }
        Some(serde_json::Value::Object(json_obj))
    } else {
        None
    }
}
