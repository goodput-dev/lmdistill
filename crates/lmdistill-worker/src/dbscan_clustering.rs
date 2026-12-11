use anyhow::Result;

/// DBSCAN (Density-Based Spatial Clustering of Applications with Noise)
/// A density-based clustering algorithm that can find clusters of arbitrary shape
/// and identify outliers/noise points.
///
/// Unlike K-means, DBSCAN doesn't require knowing the number of clusters in advance.
pub struct DBSCANCluster {
    /// Minimum number of points required to form a dense region (core point)
    min_points: usize,
    /// Maximum distance between two points to be considered neighbors
    epsilon: f32,
}

impl DBSCANCluster {
    pub fn new(min_points: usize, epsilon: f32) -> Self {
        Self {
            min_points,
            epsilon,
        }
    }

    /// Run DBSCAN clustering on embeddings
    /// Returns cluster assignments (-1 for noise/outliers, 0+ for cluster IDs)
    pub fn fit(&self, embeddings: &[Vec<f32>]) -> Result<Vec<isize>> {
        let n = embeddings.len();
        let mut labels = vec![-1isize; n]; // -1 = unvisited
        let mut cluster_id = 0isize;

        for i in 0..n {
            // Skip if already processed
            if labels[i] != -1 {
                continue;
            }

            // Find neighbors of point i
            let neighbors = self.range_query(embeddings, i);

            // Check if this is a core point
            if neighbors.len() < self.min_points {
                labels[i] = -2; // Mark as noise (will be -1 in final output)
                continue;
            }

            // Start a new cluster
            cluster_id += 1;
            self.expand_cluster(embeddings, i, neighbors, cluster_id, &mut labels);
        }

        // Convert noise marker (-2) to -1 for consistency
        for label in labels.iter_mut() {
            if *label == -2 {
                *label = -1;
            }
        }

        Ok(labels)
    }

    /// Expand a cluster from a core point
    fn expand_cluster(
        &self,
        embeddings: &[Vec<f32>],
        point_idx: usize,
        mut neighbors: Vec<usize>,
        cluster_id: isize,
        labels: &mut [isize],
    ) {
        labels[point_idx] = cluster_id;

        let mut i = 0;
        while i < neighbors.len() {
            let neighbor_idx = neighbors[i];

            // If this point was marked as noise, it's now a border point
            if labels[neighbor_idx] == -2 {
                labels[neighbor_idx] = cluster_id;
            }

            // If already visited, skip
            if labels[neighbor_idx] != -1 {
                i += 1;
                continue;
            }

            // Assign to cluster
            labels[neighbor_idx] = cluster_id;

            // Check if this neighbor is also a core point
            let neighbor_neighbors = self.range_query(embeddings, neighbor_idx);
            if neighbor_neighbors.len() >= self.min_points {
                // Add new neighbors to the list for expansion
                for &nn in &neighbor_neighbors {
                    if !neighbors.contains(&nn) {
                        neighbors.push(nn);
                    }
                }
            }

            i += 1;
        }
    }

    /// Find all points within epsilon distance of point i
    fn range_query(&self, embeddings: &[Vec<f32>], point_idx: usize) -> Vec<usize> {
        let mut neighbors = Vec::new();

        for (j, embedding) in embeddings.iter().enumerate() {
            let dist = self.euclidean_distance(&embeddings[point_idx], embedding);
            if dist <= self.epsilon {
                neighbors.push(j);
            }
        }

        neighbors
    }

    /// Compute Euclidean distance between two embeddings
    fn euclidean_distance(&self, a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f32>()
            .sqrt()
    }

    /// Estimate optimal epsilon using k-distance graph
    /// This is a heuristic: use the median of distances to the k-th nearest neighbor
    pub fn estimate_epsilon(embeddings: &[Vec<f32>], k: usize) -> f32 {
        if embeddings.len() < k {
            return 0.5; // Default fallback
        }

        let mut k_distances = Vec::new();

        for (i, emb_i) in embeddings.iter().enumerate() {
            // Calculate distances to all other points
            let mut distances: Vec<f32> = embeddings
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, emb_j)| {
                    emb_i
                        .iter()
                        .zip(emb_j.iter())
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .collect();

            // Sort to find k-th nearest neighbor
            distances.sort_by(|a, b| a.partial_cmp(b).unwrap());

            if distances.len() >= k {
                k_distances.push(distances[k - 1]);
            }
        }

        // Return median k-distance as epsilon estimate
        k_distances.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_idx = k_distances.len() / 2;
        k_distances.get(median_idx).copied().unwrap_or(0.5)
    }
}

/// Hierarchical DBSCAN variant that tries multiple epsilon values
/// This approximates HDBSCAN by running DBSCAN at multiple scales
pub struct HierarchicalDBSCAN {
    min_points: usize,
    epsilon_range: Vec<f32>,
}

impl HierarchicalDBSCAN {
    pub fn new(min_points: usize) -> Self {
        // Try multiple epsilon values to find stable clusters
        let epsilon_range = vec![0.3, 0.5, 0.7, 1.0, 1.5];

        Self {
            min_points,
            epsilon_range,
        }
    }

    /// Run hierarchical DBSCAN and return the clustering with best stability
    pub fn fit(&self, embeddings: &[Vec<f32>]) -> Result<Vec<isize>> {
        let mut best_labels = Vec::new();
        let mut best_score = 0.0;

        for &epsilon in &self.epsilon_range {
            let dbscan = DBSCANCluster::new(self.min_points, epsilon);
            let labels = dbscan.fit(embeddings)?;

            // Score based on number of non-noise points and cluster count
            let num_clusters = labels.iter().filter(|&&l| l >= 0).max().unwrap_or(&-1) + 1;
            let num_clustered = labels.iter().filter(|&&l| l >= 0).count();

            if num_clusters > 0 && num_clustered > 0 {
                // Prefer clusterings with more points clustered and reasonable cluster count
                let score = num_clustered as f32 / embeddings.len() as f32
                    * (1.0 / (1.0 + (num_clusters as f32 - 5.0).abs() / 5.0));

                tracing::debug!(
                    "DBSCAN epsilon={:.2}: {} clusters, {} points clustered, score={:.3}",
                    epsilon,
                    num_clusters,
                    num_clustered,
                    score
                );

                if score > best_score {
                    best_score = score;
                    best_labels = labels;
                }
            }
        }

        // If no good clustering found, fall back to all noise
        if best_labels.is_empty() {
            best_labels = vec![-1; embeddings.len()];
        }

        Ok(best_labels)
    }

    /// Estimate optimal parameters from data
    pub fn auto_configure(embeddings: &[Vec<f32>]) -> Self {
        // Use sqrt(n) as min_points heuristic
        let min_points = (embeddings.len() as f32).sqrt().ceil() as usize;
        let min_points = min_points.max(5).min(50); // Clamp to reasonable range

        tracing::info!(
            "Auto-configured HierarchicalDBSCAN: min_points={}",
            min_points
        );

        Self::new(min_points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dbscan_basic() {
        // Create simple 2D test data with two clear clusters
        let embeddings = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![5.0, 5.0],
            vec![5.1, 5.1],
            vec![5.0, 5.2],
        ];

        let dbscan = DBSCANCluster::new(2, 0.5);
        let labels = dbscan.fit(&embeddings).unwrap();

        // Should find 2 clusters (labels 0 and 1 or 1 and 2)
        let unique_clusters: std::collections::HashSet<_> =
            labels.iter().filter(|&&l| l >= 0).collect();

        assert!(unique_clusters.len() >= 1);
    }

    #[test]
    fn test_dbscan_two_clusters() {
        // Create clear two-cluster scenario
        let embeddings = vec![
            // Cluster 1: around origin
            vec![0.0, 0.0],
            vec![0.1, 0.0],
            vec![0.0, 0.1],
            vec![0.1, 0.1],
            // Cluster 2: around (10, 10)
            vec![10.0, 10.0],
            vec![10.1, 10.0],
            vec![10.0, 10.1],
            vec![10.1, 10.1],
        ];

        let dbscan = DBSCANCluster::new(3, 0.5);
        let labels = dbscan.fit(&embeddings).unwrap();

        // Should find exactly 2 clusters
        let unique_clusters: std::collections::HashSet<_> =
            labels.iter().filter(|&&l| l >= 0).copied().collect();

        assert_eq!(
            unique_clusters.len(),
            2,
            "Expected 2 clusters, got {}",
            unique_clusters.len()
        );
    }

    #[test]
    fn test_dbscan_noise_detection() {
        // Create clusters with outliers
        let embeddings = vec![
            // Dense cluster
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![0.0, 0.2],
            // Outlier
            vec![100.0, 100.0],
        ];

        let dbscan = DBSCANCluster::new(3, 0.5);
        let labels = dbscan.fit(&embeddings).unwrap();

        // Last point should be noise
        assert_eq!(labels[4], -1, "Outlier should be marked as noise");

        // First 4 should form a cluster
        let num_clustered = labels[..4].iter().filter(|&&l| l >= 0).count();
        assert_eq!(num_clustered, 4, "First 4 points should be clustered");
    }

    #[test]
    fn test_hierarchical_dbscan() {
        let embeddings = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![0.0, 0.2],
            vec![5.0, 5.0],
            vec![5.1, 5.1],
            vec![5.0, 5.2],
        ];

        let hdbscan = HierarchicalDBSCAN::new(2);
        let labels = hdbscan.fit(&embeddings).unwrap();

        // Should find at least 1 cluster
        let num_clustered = labels.iter().filter(|&&l| l >= 0).count();
        assert!(num_clustered > 0);
    }

    #[test]
    fn test_hierarchical_dbscan_auto_configure() {
        // Test auto-configuration with larger dataset
        let mut embeddings = Vec::new();

        // Create 100 points in 3 clusters
        for i in 0..30 {
            let x = (i as f32) * 0.1;
            embeddings.push(vec![x, 0.0]);
        }
        for i in 0..30 {
            let x = 10.0 + (i as f32) * 0.1;
            embeddings.push(vec![x, 0.0]);
        }
        for i in 0..40 {
            let x = 20.0 + (i as f32) * 0.1;
            embeddings.push(vec![x, 0.0]);
        }

        let hdbscan = HierarchicalDBSCAN::auto_configure(&embeddings);
        let labels = hdbscan.fit(&embeddings).unwrap();

        // Should find multiple clusters
        let unique_clusters: std::collections::HashSet<_> =
            labels.iter().filter(|&&l| l >= 0).copied().collect();

        assert!(unique_clusters.len() >= 2, "Expected at least 2 clusters");

        // Most points should be clustered
        let num_clustered = labels.iter().filter(|&&l| l >= 0).count();
        let cluster_rate = num_clustered as f32 / embeddings.len() as f32;
        assert!(
            cluster_rate > 0.5,
            "At least 50% of points should be clustered"
        );
    }

    #[test]
    fn test_epsilon_estimation() {
        let embeddings = vec![
            vec![0.0, 0.0],
            vec![0.1, 0.1],
            vec![0.2, 0.0],
            vec![5.0, 5.0],
        ];

        let epsilon = DBSCANCluster::estimate_epsilon(&embeddings, 2);
        assert!(epsilon > 0.0 && epsilon < 10.0);
    }

    #[test]
    fn test_epsilon_estimation_with_larger_dataset() {
        // Create a dataset with known distances
        let embeddings = vec![
            vec![0.0, 0.0],
            vec![1.0, 0.0],
            vec![2.0, 0.0],
            vec![3.0, 0.0],
            vec![4.0, 0.0],
        ];

        let epsilon = DBSCANCluster::estimate_epsilon(&embeddings, 2);

        // With k=2, k-distance should be around 1.0-2.0 (median)
        assert!(
            epsilon >= 1.0 && epsilon <= 3.0,
            "Epsilon should be between 1.0 and 3.0, got {}",
            epsilon
        );
    }

    #[test]
    fn test_dbscan_empty_input() {
        let embeddings: Vec<Vec<f32>> = vec![];
        let dbscan = DBSCANCluster::new(2, 0.5);
        let labels = dbscan.fit(&embeddings).unwrap();

        assert!(labels.is_empty());
    }

    #[test]
    fn test_dbscan_single_point() {
        let embeddings = vec![vec![0.0, 0.0]];
        let dbscan = DBSCANCluster::new(2, 0.5);
        let labels = dbscan.fit(&embeddings).unwrap();

        // Single point should be noise (can't form a cluster)
        assert_eq!(labels[0], -1);
    }

    #[test]
    fn test_euclidean_distance() {
        let dbscan = DBSCANCluster::new(2, 0.5);

        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];

        let dist = dbscan.euclidean_distance(&a, &b);
        assert!(
            (dist - 5.0).abs() < 0.001,
            "Expected distance 5.0, got {}",
            dist
        );
    }

    #[test]
    fn test_high_dimensional_clustering() {
        // Test with high-dimensional embeddings (e.g., 384-dim like fastembed)
        let dim = 384;
        let mut embeddings = Vec::new();

        // Create 2 clusters in high-dimensional space
        for _ in 0..10 {
            let mut emb = vec![0.0; dim];
            emb[0] = 1.0; // Cluster 1 has positive first dimension
            embeddings.push(emb);
        }

        for _ in 0..10 {
            let mut emb = vec![0.0; dim];
            emb[0] = -1.0; // Cluster 2 has negative first dimension
            embeddings.push(emb);
        }

        let hdbscan = HierarchicalDBSCAN::auto_configure(&embeddings);
        let labels = hdbscan.fit(&embeddings).unwrap();

        // Should find at least 1 cluster
        let num_clustered = labels.iter().filter(|&&l| l >= 0).count();
        assert!(num_clustered > 0, "Should find at least some clusters");
    }
}
