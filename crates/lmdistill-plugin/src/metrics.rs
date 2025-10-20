use crate::hooks::HookType;
use prometheus::{
    Counter, CounterVec, Histogram, HistogramVec, Opts, Registry,
};
use std::time::Duration;
use std::sync::Arc;

/// Plugin metrics collector
pub struct PluginMetrics {
    pub invocations: CounterVec,
    pub failures: CounterVec,
    pub duration: HistogramVec,
    pub fallbacks: CounterVec,
}

impl PluginMetrics {
    pub fn new() -> Self {
        let invocations = CounterVec::new(
            Opts::new("lmdistill_plugin_invocations_total", "Total plugin invocations"),
            &["hook", "script", "tenant"],
        )
        .unwrap();

        let failures = CounterVec::new(
            Opts::new("lmdistill_plugin_failures_total", "Plugin execution failures"),
            &["hook", "script"],
        )
        .unwrap();

        let duration = HistogramVec::new(
            prometheus::HistogramOpts::new(
                "lmdistill_plugin_duration_seconds",
                "Plugin execution duration",
            ),
            &["hook", "script"],
        )
        .unwrap();

        let fallbacks = CounterVec::new(
            Opts::new("lmdistill_plugin_fallback_total", "Fallbacks triggered"),
            &["hook"],
        )
        .unwrap();

        Self {
            invocations,
            failures,
            duration,
            fallbacks,
        }
    }

    pub fn record_execution(
        &self,
        hook_type: HookType,
        script: &str,
        duration: Duration,
        success: bool,
    ) {
        let hook_name = hook_type.as_str();

        self.invocations
            .with_label_values(&[hook_name, script, "default"])
            .inc();

        self.duration
            .with_label_values(&[hook_name, script])
            .observe(duration.as_secs_f64());

        if !success {
            self.failures
                .with_label_values(&[hook_name, script])
                .inc();

            self.fallbacks
                .with_label_values(&[hook_name])
                .inc();
        }
    }
}

impl Default for PluginMetrics {
    fn default() -> Self {
        Self::new()
    }
}
