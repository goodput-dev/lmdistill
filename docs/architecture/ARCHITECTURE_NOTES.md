# Architecture Notes - Single Binary Design

## Overview

LMDistill is implemented as a **single binary** (`lmdistill`) with multiple operational modes. This design provides flexibility for both single-machine and distributed deployments.

## Design Rationale

### Why Single Binary?

1. **Simplified Deployment**: One artifact to build, version, and distribute
2. **Consistent Versioning**: All components guaranteed to be compatible
3. **Reduced Complexity**: No need to manage separate binaries for different roles
4. **Flexible Scaling**: Same binary can run as proxy, worker, or both
5. **Development Convenience**: Single build command, easier debugging

### Mode Architecture

```
lmdistill
├── proxy        # HTTP server mode
├── worker       # Background processing mode
│   ├── cluster  # Clustering worker
│   ├── judge    # LLM-as-Judge worker
│   ├── finetune # Fine-tuning orchestrator
│   ├── snapshot # Snapshot exporter
│   └── all      # All workers in one process
├── all-in-one   # Fork proxy + workers (single machine)
├── cluster      # Cluster management CLI
└── plugin       # Plugin management CLI
```

## Single-Machine Deployment (all-in-one mode)

### Process Forking

When run in `all-in-one` mode, the master process forks child processes:

```
Master (PID 1000)
├─ Proxy (PID 1001)      - HTTP server on :8000
├─ Worker 0 (PID 1002)   - Clustering (HDBSCAN)
├─ Worker 1 (PID 1003)   - Judge (LLM-as-Judge)
├─ Worker 2 (PID 1004)   - Fine-tuning orchestrator
└─ Worker 3 (PID 1005)   - Snapshot exporter
```

### Implementation

- Uses `nix::unistd::fork()` for process forking
- Master process monitors children
- Graceful shutdown with SIGTERM → SIGKILL cascade
- Each worker gets assigned a specific role based on `worker_id % 4`

### Inter-Process Communication

- **NNG Message Bus** (future): Workers subscribe to job queues
- **Shared Storage**: All processes access same sled database
- **File-based Coordination**: Workers coordinate via sled metadata

## Distributed Deployment

### Multi-Machine Setup

```
┌──────────────────┐         ┌──────────────────┐
│   Machine 1      │         │   Machine 2      │
│                  │         │                  │
│  lmdistill proxy │◄───────►│  lmdistill worker│
│  :8000           │   NNG   │  (cluster)       │
└──────────────────┘         └──────────────────┘
         │                            │
         │                            │
         ▼                            ▼
┌──────────────────┐         ┌──────────────────┐
│   Shared Storage │         │   Machine 3      │
│   (sled + S3)    │         │                  │
│                  │◄────────┤  lmdistill worker│
│                  │         │  (judge)         │
└──────────────────┘         └──────────────────┘
```

### Coordination

1. **Storage Layer**:
   - Metadata: Sled (replicated or shared filesystem)
   - Observations: rkyv segments → object storage
   - Indexes: usearch indexes (replicated)

2. **Messaging**:
   - NNG BUS/SURVEY pattern for job distribution
   - Workers subscribe to job types
   - Proxy publishes observation events

3. **Service Discovery**:
   - Workers register via sled metadata
   - Heartbeats track worker health
   - Proxy balances load across available workers

## Process Lifecycle

### Startup Sequence (all-in-one)

1. **Master Process**:
   - Parse CLI arguments
   - Initialize logging
   - Fork proxy process
   - Fork N worker processes
   - Enter monitoring loop

2. **Proxy Process**:
   - Initialize storage (sled)
   - Initialize embedding service (fastembed)
   - Initialize router
   - Initialize plugin engine
   - Start HTTP server

3. **Worker Processes**:
   - Initialize storage connection
   - Connect to NNG bus
   - Subscribe to job queues
   - Enter processing loop

### Shutdown Sequence

1. Master receives SIGTERM/SIGINT
2. Master sends SIGTERM to all children
3. Children gracefully shutdown:
   - Proxy: Stop accepting requests, drain connections
   - Workers: Finish current jobs, ack completions
4. Master waits 5 seconds
5. Master sends SIGKILL to stragglers
6. Master exits

## Configuration

### Mode-Specific Settings

```yaml
# proxy mode
server:
  bind: "0.0.0.0:8000"
  workers: 4

# worker mode
worker:
  types: ["cluster", "judge"]
  proxy_addr: "127.0.0.1:8000"
  nng_addr: "tcp://127.0.0.1:5555"

# all-in-one mode
all_in_one:
  num_workers: 4
  bind: "127.0.0.1:8000"
```

## Advantages of This Design

1. **Operational Simplicity**:
   - Single binary to deploy
   - Consistent configuration
   - Unified logging

2. **Development Workflow**:
   - Run everything with one command
   - Easy to debug (all logs in one place)
   - Faster iteration

3. **Deployment Flexibility**:
   - Start small (all-in-one)
   - Scale horizontally (distributed)
   - Mix and match (some all-in-one, some dedicated)

4. **Resource Efficiency**:
   - Share embedding model across workers
   - Shared storage connections
   - Better cache locality

## Trade-offs

1. **Binary Size**: Larger binary includes all components
2. **Memory**: Each process loads full binary (but Linux uses copy-on-write)
3. **Isolation**: All components in same codebase (but processes are isolated)

## Future Enhancements

1. **Hot Reload**: Reload worker code without restart
2. **Dynamic Scaling**: Fork/kill workers based on load
3. **Kubernetes Native**: StatefulSet for proxy, Deployment for workers
4. **Health Checks**: Better worker health monitoring
5. **Graceful Degradation**: Continue with fewer workers if some fail
