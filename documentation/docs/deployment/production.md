# Production Deployment

This guide covers deploying LMDistill in production environments.

## Deployment Patterns

### Pattern 1: Single Server (All-in-One)

Best for: Development, small teams, initial rollout.

```bash
lmdistill all-in-one --bind 0.0.0.0:8000 --num-workers 4
```

```
┌─────────────────────────────────────┐
│           Single Server             │
│                                     │
│  ┌─────────────────────────────┐   │
│  │    LMDistill (all-in-one)   │   │
│  │                             │   │
│  │  Proxy (:8000)              │   │
│  │  Clustering Worker          │   │
│  │  Judge Worker               │   │
│  │  Fine-tuning Worker         │   │
│  └─────────────────────────────┘   │
│                                     │
│  ┌─────────────────────────────┐   │
│  │    Sled Database            │   │
│  │    /var/lib/lmdistill/      │   │
│  └─────────────────────────────┘   │
└─────────────────────────────────────┘
```

### Pattern 2: Separated Proxy and Workers

Best for: Medium scale, separate scaling of proxy and workers.

```bash
# Proxy servers (multiple)
lmdistill proxy --bind 0.0.0.0:8000

# Worker servers (dedicated)
lmdistill worker --worker-type cluster --proxy lb.internal:8000
lmdistill worker --worker-type judge --proxy lb.internal:8000
lmdistill worker --worker-type finetune --proxy lb.internal:8000
```

```
┌────────────────────────────────────────────────────────────┐
│                                                            │
│  ┌─────────────┐     ┌─────────────┐                      │
│  │   Proxy 1   │     │   Proxy 2   │  (load balanced)     │
│  └──────┬──────┘     └──────┬──────┘                      │
│         │                   │                              │
│         └─────────┬─────────┘                              │
│                   │                                        │
│          ┌────────▼────────┐                              │
│          │  Shared Storage │  (NFS / S3)                  │
│          └─────────────────┘                              │
│                   │                                        │
│    ┌──────────────┼──────────────┐                        │
│    │              │              │                        │
│  ┌─▼──────┐  ┌────▼─────┐  ┌────▼──────┐                 │
│  │Cluster │  │  Judge   │  │Fine-tune  │  (workers)      │
│  │ Worker │  │  Worker  │  │  Worker   │                 │
│  └────────┘  └──────────┘  └───────────┘                 │
│                                                            │
└────────────────────────────────────────────────────────────┘
```

### Pattern 3: Kubernetes

Best for: Large scale, auto-scaling, cloud-native.

See [Kubernetes Guide](kubernetes.md).

## System Requirements

### Minimum (Development)

| Resource | Requirement |
|----------|-------------|
| CPU | 2 cores |
| RAM | 4 GB |
| Disk | 20 GB SSD |

### Recommended (Production)

| Resource | Requirement |
|----------|-------------|
| CPU | 4+ cores |
| RAM | 8+ GB |
| Disk | 100+ GB SSD |
| Network | 100+ Mbps |

### Scaling Guidelines

| Metric | Resource Impact |
|--------|-----------------|
| Requests/sec | +CPU, +Proxy replicas |
| Observation storage | +Disk |
| Embedding cache | +RAM |
| Concurrent tenants | +RAM, +CPU |

## Configuration

### Production Config Example

```yaml
# /etc/lmdistill/config.yaml

server:
  bind: "0.0.0.0:8000"

storage:
  metadata_path: "/var/lib/lmdistill/metadata"
  observations_path: "/var/lib/lmdistill/observations"

routing:
  enabled: true
  similarity_threshold: 0.85
  embedding_cache_size: 50000

plugins:
  enabled: true
  paths:
    - /etc/lmdistill/plugins/observability.rhai

tenants:
  production:
    mode: production
    routing_enabled: true
    redaction_policy: hash
    provider_credentials:
      openai:
        api_key: "${OPENAI_API_KEY}"
      anthropic:
        api_key: "${ANTHROPIC_API_KEY}"
```

### Environment Variables

```bash
# Required
export OPENAI_API_KEY="sk-..."

# Optional
export LMDISTILL_CONFIG="/etc/lmdistill/config.yaml"
export RUST_LOG="info"
export RUST_BACKTRACE="1"
```

## Systemd Service

Create `/etc/systemd/system/lmdistill.service`:

```ini
[Unit]
Description=LMDistill Proxy
After=network.target

[Service]
Type=simple
User=lmdistill
Group=lmdistill
WorkingDirectory=/var/lib/lmdistill
ExecStart=/usr/local/bin/lmdistill all-in-one --config /etc/lmdistill/config.yaml
Restart=always
RestartSec=5
StandardOutput=journal
StandardError=journal

# Security
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/lmdistill

# Resource limits
LimitNOFILE=65536
MemoryMax=8G

# Environment
Environment=RUST_LOG=info
EnvironmentFile=/etc/lmdistill/environment

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable lmdistill
sudo systemctl start lmdistill
sudo systemctl status lmdistill
```

## Reverse Proxy

### Nginx

```nginx
upstream lmdistill {
    server 127.0.0.1:8000;
    keepalive 32;
}

server {
    listen 443 ssl http2;
    server_name api.example.com;

    ssl_certificate /etc/ssl/certs/api.example.com.crt;
    ssl_certificate_key /etc/ssl/private/api.example.com.key;

    location / {
        proxy_pass http://lmdistill;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # SSE streaming support
        proxy_set_header Connection '';
        proxy_buffering off;
        proxy_cache off;
        chunked_transfer_encoding off;

        # Timeouts for long requests
        proxy_connect_timeout 60s;
        proxy_send_timeout 120s;
        proxy_read_timeout 120s;
    }
}
```

### Caddy

```
api.example.com {
    reverse_proxy localhost:8000 {
        flush_interval -1
    }
}
```

## Monitoring

### Health Checks

```bash
# Basic health
curl http://localhost:8000/health

# Detailed metrics
curl http://localhost:8000/metrics
```

### Prometheus Integration

Add to `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'lmdistill'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: /metrics
```

### Key Metrics to Alert On

| Metric | Alert Threshold |
|--------|-----------------|
| `lmdistill_request_duration_seconds` p99 | > 5s |
| `lmdistill_requests_total` rate | sudden drop |
| `lmdistill_plugin_failures_total` rate | > 1/min |
| `lmdistill_provider_errors_total` rate | > 5/min |

### Grafana Dashboard

Import dashboard from: `docs/monitoring/grafana-dashboard.json`

## Logging

### Log Format

LMDistill outputs structured JSON logs:

```json
{
  "timestamp": "2024-01-15T12:34:56.789Z",
  "level": "INFO",
  "target": "lmdistill::handlers",
  "fields": {
    "message": "Request completed",
    "request_id": "req_abc123",
    "tenant_id": "production",
    "model": "gpt-4",
    "latency_ms": 234
  }
}
```

### Log Aggregation

Forward to your log aggregation system:

```bash
# With journald
journalctl -u lmdistill -f -o json | your-log-shipper

# With file output
lmdistill all-in-one 2>&1 | tee /var/log/lmdistill/app.log
```

## Backup and Recovery

### What to Backup

1. **Configuration**: `/etc/lmdistill/`
2. **Data**: `/var/lib/lmdistill/`
3. **Plugins**: `/etc/lmdistill/plugins/`

### Backup Script

```bash
#!/bin/bash
BACKUP_DIR="/backup/lmdistill/$(date +%Y%m%d)"
mkdir -p "$BACKUP_DIR"

# Stop service for consistent backup
systemctl stop lmdistill

# Backup data
tar -czf "$BACKUP_DIR/data.tar.gz" /var/lib/lmdistill/
cp -r /etc/lmdistill "$BACKUP_DIR/config"

# Restart
systemctl start lmdistill

# Retention (keep 7 days)
find /backup/lmdistill -type d -mtime +7 -exec rm -rf {} \;
```

### Recovery

```bash
# Stop service
systemctl stop lmdistill

# Restore data
tar -xzf /backup/lmdistill/20240115/data.tar.gz -C /

# Restore config
cp -r /backup/lmdistill/20240115/config/* /etc/lmdistill/

# Start service
systemctl start lmdistill
```

## Security Checklist

- [ ] Run as non-root user
- [ ] Enable TLS (via reverse proxy)
- [ ] Restrict network access
- [ ] Rotate API keys regularly
- [ ] Enable redaction policy
- [ ] Review plugin permissions
- [ ] Monitor for anomalies
- [ ] Regular backups

## Troubleshooting

### High Latency

1. Check provider latency (upstream issue)
2. Increase embedding cache size
3. Add more proxy replicas

### Out of Memory

1. Reduce embedding cache size
2. Enable observation cleanup
3. Increase system RAM

### Storage Full

1. Enable retention policy
2. Cleanup old observations
3. Archive to object storage

## Next Steps

- [Docker](docker.md): Container deployment
- [Kubernetes](kubernetes.md): K8s deployment
- [Metrics](../reference/metrics.md): Monitoring reference
