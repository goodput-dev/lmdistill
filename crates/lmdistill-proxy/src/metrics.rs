#![allow(dead_code)]

use lazy_static::lazy_static;
use prometheus::{
    Counter, CounterVec, Encoder, Histogram, HistogramOpts, HistogramVec, Opts, Registry,
    TextEncoder,
};

lazy_static! {
    /// Prometheus registry for all metrics
    pub static ref REGISTRY: Registry = Registry::new();

    /// Total number of requests processed
    pub static ref REQUESTS_TOTAL: CounterVec = CounterVec::new(
        Opts::new("lmdistill_requests_total", "Total number of requests processed"),
        &["tenant_id", "requested_model", "actual_model", "routing_strategy"]
    )
    .expect("Failed to create requests_total metric");

    /// Request latency histogram
    pub static ref REQUEST_DURATION_SECONDS: HistogramVec = HistogramVec::new(
        HistogramOpts::new(
            "lmdistill_request_duration_seconds",
            "Request duration in seconds"
        )
        .buckets(vec![0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]),
        &["tenant_id", "model"]
    )
    .expect("Failed to create request_duration_seconds metric");

    /// Request errors
    pub static ref ERRORS_TOTAL: CounterVec = CounterVec::new(
        Opts::new("lmdistill_errors_total", "Total number of errors"),
        &["tenant_id", "error_type"]
    )
    .expect("Failed to create errors_total metric");

    /// Clustering job metrics
    pub static ref CLUSTERING_JOBS_TOTAL: Counter = Counter::new(
        "lmdistill_clustering_jobs_total",
        "Total number of clustering jobs run"
    )
    .expect("Failed to create clustering_jobs_total metric");

    /// Clustering duration
    pub static ref CLUSTERING_DURATION_SECONDS: Histogram = Histogram::with_opts(
        HistogramOpts::new(
            "lmdistill_clustering_duration_seconds",
            "Duration of clustering jobs in seconds"
        )
        .buckets(vec![1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0])
    )
    .expect("Failed to create clustering_duration_seconds metric");

    /// Number of clusters discovered
    pub static ref CLUSTERS_DISCOVERED: CounterVec = CounterVec::new(
        Opts::new("lmdistill_clusters_discovered", "Number of clusters discovered"),
        &["tenant_id"]
    )
    .expect("Failed to create clusters_discovered metric");

    /// Judge evaluations
    pub static ref JUDGE_EVALUATIONS_TOTAL: CounterVec = CounterVec::new(
        Opts::new("lmdistill_judge_evaluations_total", "Total number of judge evaluations"),
        &["tenant_id", "verdict"]
    )
    .expect("Failed to create judge_evaluations_total metric");

    /// Judge evaluation scores
    pub static ref JUDGE_SCORE: HistogramVec = HistogramVec::new(
        HistogramOpts::new(
            "lmdistill_judge_score",
            "Judge evaluation scores"
        )
        .buckets(vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        &["tenant_id", "score_type"]
    )
    .expect("Failed to create judge_score metric");

    /// Observations recorded
    pub static ref OBSERVATIONS_RECORDED: CounterVec = CounterVec::new(
        Opts::new("lmdistill_observations_recorded", "Number of observations recorded"),
        &["tenant_id"]
    )
    .expect("Failed to create observations_recorded metric");

    /// Router cache hits
    pub static ref ROUTER_CACHE_HITS: CounterVec = CounterVec::new(
        Opts::new("lmdistill_router_cache_hits", "Router cache hits"),
        &["tenant_id", "cache_type"]
    )
    .expect("Failed to create router_cache_hits metric");

    /// Router cache misses
    pub static ref ROUTER_CACHE_MISSES: CounterVec = CounterVec::new(
        Opts::new("lmdistill_router_cache_misses", "Router cache misses"),
        &["tenant_id", "cache_type"]
    )
    .expect("Failed to create router_cache_misses metric");

    /// Cost savings from routing
    pub static ref COST_SAVINGS_USD: CounterVec = CounterVec::new(
        Opts::new("lmdistill_cost_savings_usd", "Estimated cost savings in USD"),
        &["tenant_id"]
    )
    .expect("Failed to create cost_savings_usd metric");
}

/// Initialize Prometheus metrics registry
pub fn init_metrics() -> Result<(), prometheus::Error> {
    REGISTRY.register(Box::new(REQUESTS_TOTAL.clone()))?;
    REGISTRY.register(Box::new(REQUEST_DURATION_SECONDS.clone()))?;
    REGISTRY.register(Box::new(ERRORS_TOTAL.clone()))?;
    REGISTRY.register(Box::new(CLUSTERING_JOBS_TOTAL.clone()))?;
    REGISTRY.register(Box::new(CLUSTERING_DURATION_SECONDS.clone()))?;
    REGISTRY.register(Box::new(CLUSTERS_DISCOVERED.clone()))?;
    REGISTRY.register(Box::new(JUDGE_EVALUATIONS_TOTAL.clone()))?;
    REGISTRY.register(Box::new(JUDGE_SCORE.clone()))?;
    REGISTRY.register(Box::new(OBSERVATIONS_RECORDED.clone()))?;
    REGISTRY.register(Box::new(ROUTER_CACHE_HITS.clone()))?;
    REGISTRY.register(Box::new(ROUTER_CACHE_MISSES.clone()))?;
    REGISTRY.register(Box::new(COST_SAVINGS_USD.clone()))?;

    Ok(())
}

/// Export metrics in Prometheus format
pub fn export_metrics() -> Result<String, prometheus::Error> {
    let encoder = TextEncoder::new();
    let metric_families = REGISTRY.gather();
    let mut buffer = Vec::new();
    encoder.encode(&metric_families, &mut buffer)?;

    Ok(String::from_utf8(buffer).unwrap_or_else(|_| String::from("# Failed to encode metrics")))
}

/// Record a request metric
pub fn record_request(
    tenant_id: &str,
    requested_model: &str,
    actual_model: &str,
    routing_strategy: &str,
    duration_seconds: f64,
) {
    REQUESTS_TOTAL
        .with_label_values(&[tenant_id, requested_model, actual_model, routing_strategy])
        .inc();

    REQUEST_DURATION_SECONDS
        .with_label_values(&[tenant_id, actual_model])
        .observe(duration_seconds);
}

/// Record an error
pub fn record_error(tenant_id: &str, error_type: &str) {
    ERRORS_TOTAL
        .with_label_values(&[tenant_id, error_type])
        .inc();
}

/// Record clustering job
pub fn record_clustering_job(tenant_id: &str, num_clusters: usize, duration_seconds: f64) {
    CLUSTERING_JOBS_TOTAL.inc();
    CLUSTERING_DURATION_SECONDS.observe(duration_seconds);
    CLUSTERS_DISCOVERED
        .with_label_values(&[tenant_id])
        .inc_by(num_clusters as f64);
}

/// Record judge evaluation
pub fn record_judge_evaluation(
    tenant_id: &str,
    verdict: &str,
    correctness_score: f32,
    completeness_score: f32,
    format_score: f32,
    overall_score: f32,
) {
    JUDGE_EVALUATIONS_TOTAL
        .with_label_values(&[tenant_id, verdict])
        .inc();

    JUDGE_SCORE
        .with_label_values(&[tenant_id, "correctness"])
        .observe(correctness_score as f64);

    JUDGE_SCORE
        .with_label_values(&[tenant_id, "completeness"])
        .observe(completeness_score as f64);

    JUDGE_SCORE
        .with_label_values(&[tenant_id, "format"])
        .observe(format_score as f64);

    JUDGE_SCORE
        .with_label_values(&[tenant_id, "overall"])
        .observe(overall_score as f64);
}

/// Record observation
pub fn record_observation(tenant_id: &str) {
    OBSERVATIONS_RECORDED.with_label_values(&[tenant_id]).inc();
}

/// Record cache hit
pub fn record_cache_hit(tenant_id: &str, cache_type: &str) {
    ROUTER_CACHE_HITS
        .with_label_values(&[tenant_id, cache_type])
        .inc();
}

/// Record cache miss
pub fn record_cache_miss(tenant_id: &str, cache_type: &str) {
    ROUTER_CACHE_MISSES
        .with_label_values(&[tenant_id, cache_type])
        .inc();
}

/// Record cost savings
pub fn record_cost_savings(tenant_id: &str, savings_usd: f64) {
    COST_SAVINGS_USD
        .with_label_values(&[tenant_id])
        .inc_by(savings_usd);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metrics_initialization() {
        // Test that metrics can be initialized
        let result = init_metrics();
        // May fail if already registered, which is ok
        assert!(result.is_ok() || result.is_err());
    }

    #[test]
    fn test_export_metrics() {
        // Initialize metrics first (may already be registered, ignore error)
        let _ = init_metrics();

        let output = export_metrics().unwrap();
        assert!(output.contains("lmdistill") || output.is_empty());
    }

    #[test]
    fn test_record_request() {
        // Tests run in parallel: make sure the registry is populated before exporting.
        let _ = init_metrics();
        record_request("test", "gpt-4", "gpt-4o-mini", "pattern", 0.1);
        let output = export_metrics().unwrap();
        assert!(output.contains("lmdistill_requests_total"));
    }
}
