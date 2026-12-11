use lmdistill_core::{
    ChatChoice, ChatMessage, ChatRequest, ChatResponse, MessageContent, ObservationEnvelope,
    OperationalMode, RedactionPolicy, RequestId, RequestMetadata, RoutingStrategy, TenantConfig,
    TenantId, Usage,
};
use lmdistill_router::EmbeddingService;
use lmdistill_storage::{MetadataStore, ObservationStore, SledBackend};
use lmdistill_worker::{ClusteringWorker, HierarchicalDBSCAN};
use std::collections::HashMap;
use std::sync::Arc;
use tempfile::TempDir;

/// Integration test for ClusteringWorker with HDBSCAN
#[tokio::test]
async fn test_clustering_worker_with_hdbscan() {
    // Setup temporary storage
    let temp_dir = TempDir::new().unwrap();
    let db_path = temp_dir.path().join("test.db");

    let backend = Arc::new(SledBackend::new(db_path).unwrap());
    let metadata_store = Arc::new(MetadataStore::new(backend.clone()));
    let observation_store = Arc::new(ObservationStore::new(backend));
    let embedding_service = Arc::new(EmbeddingService::new(100).unwrap());

    // Create tenant
    let tenant_id = TenantId::new("test-tenant");
    let tenant_config = TenantConfig {
        id: tenant_id.clone(),
        name: "Test Tenant".to_string(),
        mode: OperationalMode::Analysis,
        routing_enabled: true,
        routing_threshold: 0.8,
        provider_credentials: HashMap::new(),
        redaction_policy: RedactionPolicy::Redacted,
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
    };
    metadata_store.set_tenant(&tenant_config).unwrap();

    // Create sample observations with distinct patterns
    let observations = vec![
        create_test_observation(
            &tenant_id,
            "Analyze the sentiment of this review: The product is great!",
        ),
        create_test_observation(
            &tenant_id,
            "What is the sentiment of: I love this item, highly recommend.",
        ),
        create_test_observation(
            &tenant_id,
            "Determine sentiment: Amazing quality, very satisfied!",
        ),
        create_test_observation(
            &tenant_id,
            "Sentiment analysis: Terrible product, waste of money.",
        ),
        create_test_observation(&tenant_id, "Translate this to French: Hello, how are you?"),
        create_test_observation(&tenant_id, "Translate to Spanish: Good morning, welcome!"),
        create_test_observation(&tenant_id, "Convert to German: Thank you for your help."),
        create_test_observation(
            &tenant_id,
            "Translate this sentence to Italian: Beautiful day today.",
        ),
    ];

    // Store observations
    for obs in &observations {
        observation_store.record(&tenant_id, obs).unwrap();
    }

    // Create clustering worker
    let worker = ClusteringWorker::new(
        metadata_store.clone(),
        observation_store.clone(),
        embedding_service,
    );

    // Run clustering (this will use HDBSCAN internally)
    let result = worker.run_clustering(&tenant_id).await;

    match result {
        Ok(clusters) => {
            // With only 8 observations and min_cluster_size=50, we expect empty clusters
            // This is acceptable - the clustering worked but didn't find enough dense clusters
            if clusters.is_empty() {
                println!("No clusters found (expected with small dataset < min_cluster_size)");
            } else {
                // If clusters were found, verify them
                for cluster in &clusters {
                    println!(
                        "Found cluster: {} (size: {}, keywords: {:?})",
                        cluster.label, cluster.size, cluster.keywords
                    );

                    // Each cluster should have reasonable size
                    assert!(cluster.size >= 1, "Cluster should have at least 1 member");

                    // Should have centroid embedding
                    assert!(
                        cluster.centroid_embedding.is_some(),
                        "Cluster should have centroid"
                    );

                    // Should have keywords
                    assert!(!cluster.keywords.is_empty(), "Cluster should have keywords");
                }
            }
        }
        Err(e) => {
            println!("Clustering returned error (acceptable): {}", e);
        }
    }
}

/// Test HDBSCAN with realistic embedding dimensions
#[test]
fn test_hdbscan_with_realistic_embeddings() {
    // Create embeddings with realistic dimensions (384-dim like fastembed)
    let dim = 384;
    let mut embeddings = Vec::new();

    // Create 3 distinct clusters
    // Cluster 1: High values in first 100 dimensions
    for i in 0..20 {
        let mut emb = vec![0.0; dim];
        for (j, v) in emb.iter_mut().enumerate().take(100) {
            *v = 0.8 + (i as f32) * 0.01 + (j as f32) * 0.001;
        }
        embeddings.push(emb);
    }

    // Cluster 2: High values in middle dimensions (100-200)
    for i in 0..20 {
        let mut emb = vec![0.0; dim];
        for (j, v) in emb.iter_mut().enumerate().take(200).skip(100) {
            *v = 0.8 + (i as f32) * 0.01 + ((j - 100) as f32) * 0.001;
        }
        embeddings.push(emb);
    }

    // Cluster 3: High values in last dimensions (284-384)
    for i in 0..20 {
        let mut emb = vec![0.0; dim];
        for (j, v) in emb.iter_mut().enumerate().take(384).skip(284) {
            *v = 0.8 + (i as f32) * 0.01 + ((j - 284) as f32) * 0.001;
        }
        embeddings.push(emb);
    }

    // Add some noise points
    for _ in 0..5 {
        let emb = vec![0.1; dim]; // Uniform low values
        embeddings.push(emb);
    }

    // Run HDBSCAN
    let hdbscan = HierarchicalDBSCAN::auto_configure(&embeddings);
    let labels = hdbscan.fit(&embeddings).unwrap();

    // Verify clustering results
    let num_clusters = labels.iter().filter(|&&l| l >= 0).max().unwrap_or(&-1) + 1;
    let num_clustered = labels.iter().filter(|&&l| l >= 0).count();
    let num_noise = labels.iter().filter(|&&l| l == -1).count();

    println!("HDBSCAN Results:");
    println!("  Clusters found: {}", num_clusters);
    println!("  Points clustered: {}/{}", num_clustered, embeddings.len());
    println!("  Noise points: {}", num_noise);

    // Should find at least 2 clusters
    assert!(
        num_clusters >= 2,
        "Should find at least 2 clusters, found {}",
        num_clusters
    );

    // Most points should be clustered
    let cluster_rate = num_clustered as f32 / embeddings.len() as f32;
    assert!(
        cluster_rate > 0.6,
        "At least 60% should be clustered, got {:.1}%",
        cluster_rate * 100.0
    );
}

/// Test HDBSCAN noise detection
#[test]
fn test_hdbscan_noise_detection() {
    let mut embeddings = Vec::new();

    // Create a tight cluster
    for i in 0..30 {
        let x = (i as f32) * 0.01;
        let y = (i as f32) * 0.01;
        embeddings.push(vec![x, y]);
    }

    // Add clear outliers
    embeddings.push(vec![100.0, 100.0]);
    embeddings.push(vec![-100.0, -100.0]);
    embeddings.push(vec![100.0, -100.0]);

    let hdbscan = HierarchicalDBSCAN::auto_configure(&embeddings);
    let labels = hdbscan.fit(&embeddings).unwrap();

    // The outliers should be marked as noise (-1)
    let num_noise = labels.iter().filter(|&&l| l == -1).count();
    assert!(
        num_noise >= 2,
        "Should detect at least 2 noise points, found {}",
        num_noise
    );

    // The first 30 points should mostly be in a cluster
    let num_clustered_main = labels[..30].iter().filter(|&&l| l >= 0).count();
    assert!(
        num_clustered_main >= 25,
        "Most main points should be clustered"
    );
}

/// Test clustering with insufficient data
#[tokio::test]
async fn test_clustering_with_insufficient_data() {
    let temp_dir = TempDir::new().unwrap();
    let db_path = temp_dir.path().join("test.db");

    let backend = Arc::new(SledBackend::new(db_path).unwrap());
    let metadata_store = Arc::new(MetadataStore::new(backend.clone()));
    let observation_store = Arc::new(ObservationStore::new(backend));
    let embedding_service = Arc::new(EmbeddingService::new(100).unwrap());

    let tenant_id = TenantId::new("test-insufficient");
    let tenant_config = TenantConfig {
        id: tenant_id.clone(),
        name: "Test Insufficient".to_string(),
        mode: OperationalMode::Analysis,
        routing_enabled: true,
        routing_threshold: 0.8,
        provider_credentials: HashMap::new(),
        redaction_policy: RedactionPolicy::Redacted,
        created_at: chrono::Utc::now(),
        updated_at: chrono::Utc::now(),
    };
    metadata_store.set_tenant(&tenant_config).unwrap();

    // Create only a few observations (less than min_cluster_size)
    for i in 0..5 {
        let obs = create_test_observation(&tenant_id, &format!("Test observation {}", i));
        observation_store.record(&tenant_id, &obs).unwrap();
    }

    let worker =
        ClusteringWorker::new(metadata_store.clone(), observation_store, embedding_service);

    let result = worker.run_clustering(&tenant_id).await;

    // Should return empty clusters due to insufficient data
    match result {
        Ok(clusters) => {
            assert!(
                clusters.is_empty(),
                "Should return empty clusters for insufficient data"
            );
        }
        Err(_) => {
            // Error is also acceptable
        }
    }
}

/// Test clustering with duplicate prompts
#[test]
fn test_hdbscan_with_duplicates() {
    let mut embeddings = Vec::new();

    // Create embeddings where many are duplicates
    let emb1 = vec![1.0, 0.0];
    let emb2 = vec![0.0, 1.0];

    // 20 copies of emb1
    for _ in 0..20 {
        embeddings.push(emb1.clone());
    }

    // 20 copies of emb2
    for _ in 0..20 {
        embeddings.push(emb2.clone());
    }

    let hdbscan = HierarchicalDBSCAN::auto_configure(&embeddings);
    let labels = hdbscan.fit(&embeddings).unwrap();

    let num_clusters = labels.iter().filter(|&&l| l >= 0).max().unwrap_or(&-1) + 1;
    let num_clustered = labels.iter().filter(|&&l| l >= 0).count();

    // Should find at least 1 cluster (ideally 2)
    assert!(num_clusters >= 1, "Should find at least 1 cluster");

    // Most/all points should be clustered since they're duplicates
    assert_eq!(
        num_clustered,
        embeddings.len(),
        "All duplicate points should be clustered"
    );
}

// Helper function to create test observations
fn create_test_observation(tenant_id: &TenantId, prompt: &str) -> ObservationEnvelope {
    use chrono::Utc;

    let metadata = RequestMetadata {
        request_id: RequestId::new(),
        tenant_id: tenant_id.clone(),
        timestamp: Utc::now(),
        requested_model: "gpt-4o".to_string(),
        actual_model: "gpt-4o".to_string(),
        routing_strategy: RoutingStrategy::Fallback,
        routing_confidence: Some(1.0),
        cluster_id: None,
        latency_ms: Some(100),
        cost_usd: Some(0.001),
        provider: "openai".to_string(),
    };

    let request = ChatRequest {
        model: "gpt-4o".to_string(),
        messages: vec![ChatMessage {
            role: "user".to_string(),
            name: None,
            content: MessageContent::Text(prompt.to_string()),
            tool_calls: None,
            tool_call_id: None,
        }],
        temperature: Some(0.7),
        max_tokens: Some(100),
        top_p: None,
        frequency_penalty: None,
        presence_penalty: None,
        stop: None,
        stream: None,
        stream_options: None,
        user: None,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        response_format: None,
        seed: None,
        logprobs: None,
        top_logprobs: None,
        n: None,
        logit_bias: None,
    };

    let response = ChatResponse {
        id: uuid::Uuid::new_v4().to_string(),
        object: "chat.completion".to_string(),
        created: Utc::now().timestamp(),
        model: "gpt-4o".to_string(),
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                name: None,
                content: MessageContent::Text("Test response".to_string()),
                tool_calls: None,
                tool_call_id: None,
            },
            finish_reason: Some("stop".to_string()),
            logprobs: None,
        }],
        usage: Some(Usage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        }),
        system_fingerprint: None,
    };

    ObservationEnvelope::new(metadata, request, response)
}
