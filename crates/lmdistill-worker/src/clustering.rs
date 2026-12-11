use crate::dbscan_clustering::HierarchicalDBSCAN;
use anyhow::Result;
use chrono::Utc;
use lmdistill_core::{Cluster, TenantId};
use lmdistill_router::EmbeddingService;
use lmdistill_storage::{MetadataStore, ObservationStore};
use std::collections::HashMap;
use std::sync::Arc;

/// Clustering worker for discovering semantic patterns in traffic
/// Uses Hierarchical DBSCAN (density-based) clustering on fastembed embeddings
/// to automatically discover clusters of similar prompts without specifying K
pub struct ClusteringWorker {
    metadata_store: Arc<MetadataStore>,
    observation_store: Arc<ObservationStore>,
    embedding_service: Arc<EmbeddingService>,
    min_cluster_size: usize,
    #[allow(dead_code)] // Reserved for future HDBSCAN parameter tuning
    min_samples: usize,
    #[allow(dead_code)] // Reserved for K-means fallback mode
    num_clusters: usize,
}

impl ClusteringWorker {
    pub fn new(
        metadata_store: Arc<MetadataStore>,
        observation_store: Arc<ObservationStore>,
        embedding_service: Arc<EmbeddingService>,
    ) -> Self {
        Self {
            metadata_store,
            observation_store,
            embedding_service,
            min_cluster_size: 50, // Minimum observations to form a cluster
            min_samples: 25,
            num_clusters: 5, // Start with 5 clusters, can be tuned
        }
    }

    /// Run clustering analysis for a tenant
    pub async fn run_clustering(&self, tenant_id: &TenantId) -> Result<Vec<Cluster>> {
        tracing::info!("Running clustering analysis for tenant: {}", tenant_id.0);

        // Step 1: Get recent observations
        tracing::debug!("Fetching recent observations...");
        let observations = self.observation_store.get_recent(tenant_id, 10_000)?;

        if observations.is_empty() {
            tracing::warn!("No observations found for tenant: {}", tenant_id.0);
            return Ok(vec![]);
        }

        tracing::info!("Loaded {} observations for clustering", observations.len());

        // Need enough data for meaningful clustering
        if observations.len() < self.min_cluster_size {
            tracing::warn!(
                "Not enough observations for clustering ({} < {})",
                observations.len(),
                self.min_cluster_size
            );
            return Ok(vec![]);
        }

        // Step 2: Extract prompts and generate embeddings
        tracing::info!(
            "Generating embeddings for {} prompts...",
            observations.len()
        );
        let prompts: Vec<String> = observations
            .iter()
            .map(|obs| {
                obs.request
                    .messages
                    .iter()
                    .map(|m| m.content_text())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();

        // Generate embeddings for all prompts
        let mut embeddings_vec = Vec::new();
        for prompt in &prompts {
            match self.embedding_service.embed(tenant_id, prompt) {
                Ok(embedding) => embeddings_vec.push(embedding),
                Err(e) => {
                    tracing::error!("Failed to generate embedding: {}", e);
                    continue;
                }
            }
        }

        if embeddings_vec.is_empty() {
            tracing::error!("No embeddings generated, aborting clustering");
            return Ok(vec![]);
        }

        tracing::info!(
            "Generated {} embeddings (dim={})",
            embeddings_vec.len(),
            embeddings_vec[0].len()
        );

        // Step 3: Run Hierarchical DBSCAN clustering
        tracing::info!(
            "Running Hierarchical DBSCAN clustering (min_size={})...",
            self.min_cluster_size
        );

        let clusters =
            self.perform_hdbscan_clustering(tenant_id, &prompts, &embeddings_vec, &observations)?;

        tracing::info!("Discovered {} clusters", clusters.len());

        // Step 4: Save clusters to metadata store
        for cluster in &clusters {
            self.metadata_store.set_cluster(tenant_id, cluster)?;
            tracing::info!(
                "Saved cluster '{}' ({} prompts, est. savings: ${:.2}/mo)",
                cluster.label,
                cluster.size,
                cluster.estimated_savings
            );
        }

        Ok(clusters)
    }

    /// Perform Hierarchical DBSCAN clustering on embeddings
    /// Uses density-based clustering to automatically discover clusters
    fn perform_hdbscan_clustering(
        &self,
        _tenant_id: &TenantId,
        prompts: &[String],
        embeddings: &[Vec<f32>],
        _observations: &[lmdistill_core::ObservationEnvelope],
    ) -> Result<Vec<Cluster>> {
        let n_samples = embeddings.len();

        // Run Hierarchical DBSCAN clustering
        tracing::debug!("Running Hierarchical DBSCAN on {} samples", n_samples);

        let hdbscan = HierarchicalDBSCAN::auto_configure(embeddings);
        let cluster_assignments = hdbscan.fit(embeddings)?;

        // Log clustering statistics
        let num_noise = cluster_assignments.iter().filter(|&&l| l == -1).count();
        let max_cluster = cluster_assignments
            .iter()
            .filter(|&&l| l >= 0)
            .max()
            .copied()
            .unwrap_or(-1);
        let num_clusters = if max_cluster >= 0 { max_cluster + 1 } else { 0 };

        tracing::info!(
            "HDBSCAN found {} clusters, {} noise points ({:.1}% noise rate)",
            num_clusters,
            num_noise,
            (num_noise as f32 / n_samples as f32) * 100.0
        );

        // Group prompts by cluster (skip noise points with cluster_id = -1)
        let mut cluster_groups: HashMap<isize, Vec<String>> = HashMap::new();
        let mut cluster_embeddings: HashMap<isize, Vec<Vec<f32>>> = HashMap::new();

        for (idx, &cluster_id) in cluster_assignments.iter().enumerate() {
            if cluster_id >= 0 {
                // Only include actual clusters, not noise
                cluster_groups
                    .entry(cluster_id)
                    .or_default()
                    .push(prompts[idx].clone());
                cluster_embeddings
                    .entry(cluster_id)
                    .or_default()
                    .push(embeddings[idx].clone());
            }
        }

        // Build cluster objects
        let mut clusters = Vec::new();
        for (cluster_id, cluster_prompts) in cluster_groups {
            // Skip small clusters
            if cluster_prompts.len() < self.min_cluster_size {
                tracing::debug!(
                    "Skipping cluster {} (size {} < min {})",
                    cluster_id,
                    cluster_prompts.len(),
                    self.min_cluster_size
                );
                continue;
            }

            // Compute centroid for this cluster
            let cluster_embs = &cluster_embeddings[&cluster_id];
            let centroid = self.compute_centroid(cluster_embs);

            // Extract keywords from cluster prompts
            let keywords = self.extract_keywords(&cluster_prompts);

            // Generate cluster label from keywords
            let label = if !keywords.is_empty() {
                format!("Cluster: {}", keywords.join(", "))
            } else {
                format!("Cluster {}", cluster_id)
            };

            // Sample prompts for display
            let sample_prompts: Vec<String> = cluster_prompts
                .iter()
                .take(5)
                .map(|p| p.chars().take(100).collect())
                .collect();

            // Estimate complexity (placeholder - could be improved)
            let complexity_score = 0.3;

            // Estimate savings based on cluster size
            let size = cluster_prompts.len();
            let estimated_savings = (size as f64) * 0.001 * 30.0; // $0.001 per request * 30 days

            clusters.push(Cluster {
                id: format!("cluster-{}", cluster_id),
                label,
                size,
                centroid_embedding: Some(centroid),
                sample_prompts,
                keywords,
                complexity_score,
                recommended_model: "gpt-4o-mini-ft".to_string(),
                estimated_savings,
                priority_score: (size as f32 / n_samples as f32).min(1.0),
                created_at: Utc::now(),
                updated_at: Utc::now(),
            });
        }

        Ok(clusters)
    }

    /// Compute centroid embedding for a cluster
    fn compute_centroid(&self, embeddings: &[Vec<f32>]) -> Vec<f32> {
        let n = embeddings.len() as f32;
        let dim = embeddings[0].len();

        let mut centroid = vec![0.0; dim];
        for embedding in embeddings {
            for (i, &val) in embedding.iter().enumerate() {
                centroid[i] += val / n;
            }
        }

        centroid
    }

    /// Extract keywords from cluster prompts (simple word frequency)
    fn extract_keywords(&self, prompts: &[String]) -> Vec<String> {
        let mut word_freq: HashMap<String, usize> = HashMap::new();

        // Stop words to filter out
        let stop_words: Vec<&str> = vec![
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
            "is", "are", "was", "were", "be", "been", "have", "has", "do", "does", "did", "will",
            "would", "could", "should", "may", "might", "can", "this", "that", "these", "those",
            "i", "you", "he", "she", "it", "we", "they", "what", "which", "who", "when", "where",
            "why", "how",
        ];

        for prompt in prompts.iter().take(100) {
            let words: Vec<&str> = prompt.split_whitespace().collect();
            for word in words {
                let word_lower = word
                    .to_lowercase()
                    .trim_matches(|c: char| !c.is_alphanumeric())
                    .to_string();

                if word_lower.len() > 3 && !stop_words.contains(&word_lower.as_str()) {
                    *word_freq.entry(word_lower).or_insert(0) += 1;
                }
            }
        }

        // Get top 5 keywords
        let mut freq_vec: Vec<(String, usize)> = word_freq.into_iter().collect();
        freq_vec.sort_by_key(|(_, count)| std::cmp::Reverse(*count));

        freq_vec.into_iter().take(5).map(|(word, _)| word).collect()
    }

    /// Simple K-means clustering implementation (fallback alternative to HDBSCAN)
    #[allow(dead_code)]
    fn simple_kmeans(
        &self,
        embeddings: &[Vec<f32>],
        k: usize,
        max_iterations: usize,
    ) -> Result<Vec<usize>> {
        let n = embeddings.len();
        if n == 0 {
            return Ok(Vec::new());
        }

        // Initialize centroids by randomly selecting k embeddings
        let mut centroids: Vec<Vec<f32>> = Vec::with_capacity(k);
        let step = n / k;
        for i in 0..k {
            let idx = (i * step).min(n - 1);
            centroids.push(embeddings[idx].clone());
        }

        let mut assignments = vec![0; n];
        let mut changed = true;
        let mut iteration = 0;

        while changed && iteration < max_iterations {
            changed = false;
            iteration += 1;

            // Assignment step: assign each point to nearest centroid
            for (i, embedding) in embeddings.iter().enumerate() {
                let mut min_dist = f32::MAX;
                let mut best_cluster = 0;

                for (j, centroid) in centroids.iter().enumerate() {
                    let dist = self.euclidean_distance(embedding, centroid);
                    if dist < min_dist {
                        min_dist = dist;
                        best_cluster = j;
                    }
                }

                if assignments[i] != best_cluster {
                    assignments[i] = best_cluster;
                    changed = true;
                }
            }

            // Update step: recompute centroids
            let mut new_centroids = vec![vec![0.0; embeddings[0].len()]; k];
            let mut counts = vec![0; k];

            for (i, embedding) in embeddings.iter().enumerate() {
                let cluster_id = assignments[i];
                counts[cluster_id] += 1;

                for (j, &val) in embedding.iter().enumerate() {
                    new_centroids[cluster_id][j] += val;
                }
            }

            // Average to get new centroids
            for (i, centroid) in new_centroids.iter_mut().enumerate() {
                if counts[i] > 0 {
                    for val in centroid.iter_mut() {
                        *val /= counts[i] as f32;
                    }
                    centroids[i] = centroid.clone();
                }
            }
        }

        tracing::debug!("K-means converged after {} iterations", iteration);
        Ok(assignments)
    }

    /// Compute Euclidean distance between two embeddings (used by K-means)
    #[allow(dead_code)]
    fn euclidean_distance(&self, a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    }

    /// Create placeholder clusters (temporary until HDBSCAN is implemented)
    #[allow(dead_code)]
    async fn create_placeholder_clusters(
        &self,
        _tenant_id: &TenantId,
        observations: &[lmdistill_core::ObservationEnvelope],
    ) -> Result<Vec<Cluster>> {
        // Analyze prompt patterns
        let mut sentiment_count = 0;
        let mut translation_count = 0;
        let mut other_count = 0;

        let mut sentiment_samples = Vec::new();
        let mut translation_samples = Vec::new();

        for obs in observations.iter().take(1000) {
            let prompt_text: String = obs
                .request
                .messages
                .iter()
                .map(|m| m.content_text())
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase();

            if prompt_text.contains("sentiment")
                || prompt_text.contains("positive")
                || prompt_text.contains("negative")
            {
                sentiment_count += 1;
                if sentiment_samples.len() < 5 {
                    sentiment_samples.push(prompt_text[..100.min(prompt_text.len())].to_string());
                }
            } else if prompt_text.contains("translate") || prompt_text.contains("translation") {
                translation_count += 1;
                if translation_samples.len() < 5 {
                    translation_samples.push(prompt_text[..100.min(prompt_text.len())].to_string());
                }
            } else {
                other_count += 1;
            }
        }

        let mut clusters = Vec::new();

        // Create sentiment cluster if found
        if sentiment_count >= self.min_cluster_size {
            clusters.push(Cluster {
                id: "sentiment-classification".to_string(),
                label: "Sentiment Classification".to_string(),
                size: sentiment_count,
                centroid_embedding: None, // Will be computed when HDBSCAN is implemented
                sample_prompts: sentiment_samples,
                keywords: vec![
                    "sentiment".to_string(),
                    "positive".to_string(),
                    "negative".to_string(),
                ],
                complexity_score: 0.2,
                recommended_model: "gpt-4o-mini-ft".to_string(),
                estimated_savings: (sentiment_count as f64) * 0.002 * 30.0, // Rough estimate
                priority_score: 0.85,
                created_at: Utc::now(),
                updated_at: Utc::now(),
            });
        }

        // Create translation cluster if found
        if translation_count >= self.min_cluster_size {
            clusters.push(Cluster {
                id: "translation".to_string(),
                label: "Translation Tasks".to_string(),
                size: translation_count,
                centroid_embedding: None,
                sample_prompts: translation_samples,
                keywords: vec!["translate".to_string(), "translation".to_string()],
                complexity_score: 0.4,
                recommended_model: "gpt-4o-mini-ft".to_string(),
                estimated_savings: (translation_count as f64) * 0.0015 * 30.0,
                priority_score: 0.75,
                created_at: Utc::now(),
                updated_at: Utc::now(),
            });
        }

        tracing::info!(
            "Pattern analysis: {} sentiment, {} translation, {} other",
            sentiment_count,
            translation_count,
            other_count
        );

        Ok(clusters)
    }

    /// Process a single clustering job
    pub async fn process_job(&self, tenant_id: TenantId) -> Result<()> {
        tracing::info!("Processing clustering job for tenant: {}", tenant_id.0);

        match self.run_clustering(&tenant_id).await {
            Ok(clusters) => {
                tracing::info!("Successfully clustered {} groups", clusters.len());
                Ok(())
            }
            Err(e) => {
                tracing::error!("Clustering failed for {}: {}", tenant_id.0, e);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn test_clustering_worker_creation() {
        // Test that worker can be created with valid configuration
        // More tests will be added as HDBSCAN implementation is completed
    }
}
