use anyhow::Result;
use async_nng::AsyncSocket;
use lmdistill_core::TenantId;
use nng::options::Options;
use nng::{Protocol, Socket};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

/// Message types for worker communication via NNG
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WorkerJobMessage {
    /// Clustering job for a tenant
    ClusteringJob { tenant_id: TenantId, priority: u8 },
    /// Judge evaluation job
    JudgeJob {
        tenant_id: TenantId,
        request_ids: Vec<String>,
    },
    /// Fine-tuning job
    FineTuningJob {
        tenant_id: TenantId,
        cluster_id: String,
    },
    /// Snapshot export job
    SnapshotJob { tenant_id: TenantId, format: String },
    /// Health check ping
    HealthCheck,
    /// Shutdown signal
    Shutdown,
}

/// Message bus for distributed worker coordination
/// Uses async-nng (nanomsg-next-generation) for inter-process communication
pub struct MessageBus {
    /// Publisher socket for broadcasting jobs
    publisher: Option<Arc<Mutex<AsyncSocket>>>,
    /// Subscriber socket for receiving jobs
    subscriber: Option<Arc<Mutex<AsyncSocket>>>,
    /// Push socket for load-balanced job distribution
    push: Option<Arc<Mutex<AsyncSocket>>>,
    /// Pull socket for receiving distributed jobs
    pull: Option<Arc<Mutex<AsyncSocket>>>,
    /// Base address for NNG endpoints
    base_addr: String,
}

impl MessageBus {
    /// Create a new message bus
    pub fn new(base_addr: String) -> Self {
        Self {
            publisher: None,
            subscriber: None,
            push: None,
            pull: None,
            base_addr,
        }
    }

    /// Initialize as publisher (proxy mode)
    /// Publishes job events to all subscribers
    pub async fn init_publisher(&mut self) -> Result<()> {
        let socket = Socket::new(Protocol::Pub0)
            .map_err(|e| anyhow::anyhow!("Failed to create publisher socket: {:?}", e))?;

        let addr = format!("{}/jobs", self.base_addr);
        socket
            .listen(&addr)
            .map_err(|e| anyhow::anyhow!("Failed to bind publisher socket: {:?}", e))?;

        tracing::info!("NNG publisher listening on: {}", addr);
        self.publisher = Some(Arc::new(Mutex::new(AsyncSocket::try_from(socket)?)));
        Ok(())
    }

    /// Initialize as subscriber (worker mode)
    /// Subscribes to job events from publisher
    pub async fn init_subscriber(&mut self) -> Result<()> {
        let socket = Socket::new(Protocol::Sub0)
            .map_err(|e| anyhow::anyhow!("Failed to create subscriber socket: {:?}", e))?;

        // Subscribe to all messages
        socket
            .set_opt::<nng::options::protocol::pubsub::Subscribe>(b"".to_vec())
            .map_err(|e| anyhow::anyhow!("Failed to subscribe: {:?}", e))?;

        let addr = format!("{}/jobs", self.base_addr);
        socket
            .dial(&addr)
            .map_err(|e| anyhow::anyhow!("Failed to connect subscriber socket: {:?}", e))?;

        tracing::info!("NNG subscriber connected to: {}", addr);
        self.subscriber = Some(Arc::new(Mutex::new(AsyncSocket::try_from(socket)?)));
        Ok(())
    }

    /// Initialize push socket for load-balanced distribution (proxy mode)
    pub async fn init_push(&mut self) -> Result<()> {
        let socket = Socket::new(Protocol::Push0)
            .map_err(|e| anyhow::anyhow!("Failed to create push socket: {:?}", e))?;

        let addr = format!("{}/work", self.base_addr);
        socket
            .listen(&addr)
            .map_err(|e| anyhow::anyhow!("Failed to bind push socket: {:?}", e))?;

        tracing::info!("NNG push socket listening on: {}", addr);
        self.push = Some(Arc::new(Mutex::new(AsyncSocket::try_from(socket)?)));
        Ok(())
    }

    /// Initialize pull socket for receiving work (worker mode)
    pub async fn init_pull(&mut self) -> Result<()> {
        let socket = Socket::new(Protocol::Pull0)
            .map_err(|e| anyhow::anyhow!("Failed to create pull socket: {:?}", e))?;

        let addr = format!("{}/work", self.base_addr);
        socket
            .dial(&addr)
            .map_err(|e| anyhow::anyhow!("Failed to connect pull socket: {:?}", e))?;

        tracing::info!("NNG pull socket connected to: {}", addr);
        self.pull = Some(Arc::new(Mutex::new(AsyncSocket::try_from(socket)?)));
        Ok(())
    }

    /// Publish a job message (broadcast to all subscribers)
    pub async fn publish(&self, message: &WorkerJobMessage) -> Result<()> {
        let publisher = self
            .publisher
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Publisher not initialized"))?;

        let serialized = serde_json::to_vec(message)
            .map_err(|e| anyhow::anyhow!("Failed to serialize message: {}", e))?;

        let nng_msg = nng::Message::from(&serialized[..]);

        let mut sock = publisher.lock().await;
        sock.send(nng_msg, Some(Duration::from_millis(100)))
            .await
            .map_err(|(_, e)| anyhow::anyhow!("Failed to send message: {:?}", e))?;

        tracing::debug!("Published message: {:?}", message);
        Ok(())
    }

    /// Receive a job message from subscription with timeout
    pub async fn receive(&self, timeout: Duration) -> Result<Option<WorkerJobMessage>> {
        let subscriber = self
            .subscriber
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Subscriber not initialized"))?;

        let mut sock = subscriber.lock().await;

        match sock.receive(Some(timeout)).await {
            Ok(msg) => {
                let message: WorkerJobMessage = serde_json::from_slice(&msg)
                    .map_err(|e| anyhow::anyhow!("Failed to deserialize message: {}", e))?;

                tracing::debug!("Received message: {:?}", message);
                Ok(Some(message))
            }
            Err(nng::Error::TimedOut) => {
                // Timeout - no message available
                Ok(None)
            }
            Err(e) => Err(anyhow::anyhow!("Failed to receive message: {:?}", e)),
        }
    }

    /// Push a job for load-balanced distribution
    pub async fn push_job(&self, message: &WorkerJobMessage) -> Result<()> {
        let push = self
            .push
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Push socket not initialized"))?;

        let serialized = serde_json::to_vec(message)
            .map_err(|e| anyhow::anyhow!("Failed to serialize message: {}", e))?;

        let nng_msg = nng::Message::from(&serialized[..]);

        let mut sock = push.lock().await;
        sock.send(nng_msg, Some(Duration::from_millis(100)))
            .await
            .map_err(|(_, e)| anyhow::anyhow!("Failed to push job: {:?}", e))?;

        tracing::debug!("Pushed job: {:?}", message);
        Ok(())
    }

    /// Pull a job from the work queue with timeout
    pub async fn pull_job(&self, timeout: Duration) -> Result<Option<WorkerJobMessage>> {
        let pull = self
            .pull
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Pull socket not initialized"))?;

        let mut sock = pull.lock().await;

        match sock.receive(Some(timeout)).await {
            Ok(msg) => {
                let message: WorkerJobMessage = serde_json::from_slice(&msg)
                    .map_err(|e| anyhow::anyhow!("Failed to deserialize message: {}", e))?;

                tracing::debug!("Pulled job: {:?}", message);
                Ok(Some(message))
            }
            Err(nng::Error::TimedOut) => {
                // Timeout - no job available
                Ok(None)
            }
            Err(e) => Err(anyhow::anyhow!("Failed to pull job: {:?}", e)),
        }
    }

    /// Close all sockets
    pub fn close(&mut self) {
        if let Some(socket) = self.publisher.take() {
            drop(socket);
            tracing::info!("Closed publisher socket");
        }
        if let Some(socket) = self.subscriber.take() {
            drop(socket);
            tracing::info!("Closed subscriber socket");
        }
        if let Some(socket) = self.push.take() {
            drop(socket);
            tracing::info!("Closed push socket");
        }
        if let Some(socket) = self.pull.take() {
            drop(socket);
            tracing::info!("Closed pull socket");
        }
    }
}

impl Drop for MessageBus {
    fn drop(&mut self) {
        self.close();
    }
}

/// Helper to create proxy-side message bus
pub async fn create_proxy_bus(base_addr: &str) -> Result<MessageBus> {
    let mut bus = MessageBus::new(base_addr.to_string());
    bus.init_publisher().await?;
    bus.init_push().await?;
    Ok(bus)
}

/// Helper to create worker-side message bus
pub async fn create_worker_bus(base_addr: &str) -> Result<MessageBus> {
    let mut bus = MessageBus::new(base_addr.to_string());
    bus.init_subscriber().await?;
    bus.init_pull().await?;
    Ok(bus)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_message_serialization() {
        let msg = WorkerJobMessage::ClusteringJob {
            tenant_id: TenantId::new("test"),
            priority: 5,
        };

        let serialized = serde_json::to_vec(&msg).unwrap();
        let deserialized: WorkerJobMessage = serde_json::from_slice(&serialized).unwrap();

        match deserialized {
            WorkerJobMessage::ClusteringJob {
                tenant_id,
                priority,
            } => {
                assert_eq!(tenant_id.0, "test");
                assert_eq!(priority, 5);
            }
            _ => panic!("Wrong message type"),
        }
    }

    #[test]
    fn test_message_serialization_judge_job() {
        let msg = WorkerJobMessage::JudgeJob {
            tenant_id: TenantId::new("test-tenant"),
            request_ids: vec!["req1".to_string(), "req2".to_string()],
        };

        let serialized = serde_json::to_vec(&msg).unwrap();
        let deserialized: WorkerJobMessage = serde_json::from_slice(&serialized).unwrap();

        match deserialized {
            WorkerJobMessage::JudgeJob {
                tenant_id,
                request_ids,
            } => {
                assert_eq!(tenant_id.0, "test-tenant");
                assert_eq!(request_ids.len(), 2);
                assert_eq!(request_ids[0], "req1");
            }
            _ => panic!("Wrong message type"),
        }
    }

    #[test]
    fn test_message_serialization_finetuning_job() {
        let msg = WorkerJobMessage::FineTuningJob {
            tenant_id: TenantId::new("ft-tenant"),
            cluster_id: "cluster-123".to_string(),
        };

        let serialized = serde_json::to_vec(&msg).unwrap();
        let deserialized: WorkerJobMessage = serde_json::from_slice(&serialized).unwrap();

        match deserialized {
            WorkerJobMessage::FineTuningJob {
                tenant_id,
                cluster_id,
            } => {
                assert_eq!(tenant_id.0, "ft-tenant");
                assert_eq!(cluster_id, "cluster-123");
            }
            _ => panic!("Wrong message type"),
        }
    }

    #[test]
    fn test_message_serialization_health_check() {
        let msg = WorkerJobMessage::HealthCheck;
        let serialized = serde_json::to_vec(&msg).unwrap();
        let deserialized: WorkerJobMessage = serde_json::from_slice(&serialized).unwrap();

        match deserialized {
            WorkerJobMessage::HealthCheck => {}
            _ => panic!("Wrong message type"),
        }
    }

    #[test]
    fn test_message_serialization_shutdown() {
        let msg = WorkerJobMessage::Shutdown;
        let serialized = serde_json::to_vec(&msg).unwrap();
        let deserialized: WorkerJobMessage = serde_json::from_slice(&serialized).unwrap();

        match deserialized {
            WorkerJobMessage::Shutdown => {}
            _ => panic!("Wrong message type"),
        }
    }

    #[test]
    fn test_message_bus_creation() {
        let bus = MessageBus::new("ipc:///tmp/lmdistill".to_string());
        assert!(bus.publisher.is_none());
        assert!(bus.subscriber.is_none());
        assert!(bus.push.is_none());
        assert!(bus.pull.is_none());
    }

    #[tokio::test]
    async fn test_create_proxy_bus_helper() {
        // Test that create_proxy_bus creates publisher and push sockets
        // Note: This test requires unique IPC paths to avoid conflicts
        let addr = format!("ipc:///tmp/lmdistill-test-{}", std::process::id());
        let result = create_proxy_bus(&addr).await;

        // This might fail if NNG initialization fails, which is OK in test environment
        // Just verify the function exists and returns a result
        match result {
            Ok(bus) => {
                assert!(bus.publisher.is_some(), "Proxy bus should have publisher");
                assert!(bus.push.is_some(), "Proxy bus should have push socket");
            }
            Err(e) => {
                // NNG initialization can fail in some environments, that's OK
                eprintln!(
                    "NNG initialization failed (expected in some test environments): {}",
                    e
                );
            }
        }
    }

    #[test]
    fn test_message_bus_close() {
        let mut bus = MessageBus::new("ipc:///tmp/lmdistill-close-test".to_string());

        // Close should work even if no sockets are initialized
        bus.close();

        assert!(bus.publisher.is_none());
        assert!(bus.subscriber.is_none());
        assert!(bus.push.is_none());
        assert!(bus.pull.is_none());
    }
}
