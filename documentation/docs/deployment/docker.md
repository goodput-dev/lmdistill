# Docker Deployment

Deploy LMDistill using Docker containers.

## Quick Start

### Using Pre-built Image

```bash
docker run -d \
  --name lmdistill \
  -p 8000:8000 \
  -v lmdistill-data:/data \
  -e OPENAI_API_KEY="sk-..." \
  lmdistill/lmdistill:latest
```

### Building from Source

```dockerfile
# Dockerfile
FROM rust:1.75-bookworm as builder

WORKDIR /app
COPY . .

RUN cargo build --release

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y \
    ca-certificates \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /app/target/release/lmdistill /usr/local/bin/

# Create non-root user
RUN useradd -m -u 1000 lmdistill
USER lmdistill

WORKDIR /data
VOLUME /data

EXPOSE 8000

ENTRYPOINT ["lmdistill"]
CMD ["all-in-one", "--bind", "0.0.0.0:8000"]
```

Build and run:

```bash
docker build -t lmdistill:local .
docker run -d -p 8000:8000 -e OPENAI_API_KEY="sk-..." lmdistill:local
```

## Docker Compose

### Basic Setup

```yaml
# docker-compose.yml
version: '3.8'

services:
  lmdistill:
    image: lmdistill/lmdistill:latest
    ports:
      - "8000:8000"
    volumes:
      - lmdistill-data:/data
      - ./config.yaml:/etc/lmdistill/config.yaml:ro
      - ./plugins:/etc/lmdistill/plugins:ro
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - RUST_LOG=info
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

volumes:
  lmdistill-data:
```

### With Monitoring

```yaml
# docker-compose.monitoring.yml
version: '3.8'

services:
  lmdistill:
    image: lmdistill/lmdistill:latest
    ports:
      - "8000:8000"
    volumes:
      - lmdistill-data:/data
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    restart: unless-stopped

  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    volumes:
      - grafana-data:/var/lib/grafana
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    depends_on:
      - prometheus

volumes:
  lmdistill-data:
  prometheus-data:
  grafana-data:
```

Prometheus config:

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'lmdistill'
    static_configs:
      - targets: ['lmdistill:8000']
```

### Separated Proxy and Workers

```yaml
# docker-compose.distributed.yml
version: '3.8'

services:
  proxy:
    image: lmdistill/lmdistill:latest
    command: ["proxy", "--bind", "0.0.0.0:8000"]
    ports:
      - "8000:8000"
    volumes:
      - shared-data:/data
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    restart: unless-stopped

  worker-cluster:
    image: lmdistill/lmdistill:latest
    command: ["worker", "--worker-type", "cluster", "--proxy", "proxy:8000"]
    volumes:
      - shared-data:/data
    depends_on:
      - proxy
    restart: unless-stopped

  worker-judge:
    image: lmdistill/lmdistill:latest
    command: ["worker", "--worker-type", "judge", "--proxy", "proxy:8000"]
    volumes:
      - shared-data:/data
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    depends_on:
      - proxy
    restart: unless-stopped

  worker-finetune:
    image: lmdistill/lmdistill:latest
    command: ["worker", "--worker-type", "finetune", "--proxy", "proxy:8000"]
    volumes:
      - shared-data:/data
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
    depends_on:
      - proxy
    restart: unless-stopped

volumes:
  shared-data:
```

## Configuration

### Mount Configuration File

```yaml
services:
  lmdistill:
    volumes:
      - ./config.yaml:/etc/lmdistill/config.yaml:ro
    command: ["all-in-one", "--config", "/etc/lmdistill/config.yaml"]
```

### Environment Variables

```yaml
services:
  lmdistill:
    environment:
      - LMDISTILL_CONFIG=/etc/lmdistill/config.yaml
      - RUST_LOG=info
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
```

Or use an env file:

```yaml
services:
  lmdistill:
    env_file:
      - .env
```

```bash
# .env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
RUST_LOG=info
```

## Networking

### Internal Network

```yaml
services:
  lmdistill:
    networks:
      - lmdistill-net

networks:
  lmdistill-net:
    driver: bridge
```

### Expose to Host Only

```yaml
services:
  lmdistill:
    ports:
      - "127.0.0.1:8000:8000"  # Only localhost
```

## Resource Limits

```yaml
services:
  lmdistill:
    deploy:
      resources:
        limits:
          cpus: '4'
          memory: 8G
        reservations:
          cpus: '2'
          memory: 4G
```

## Logging

### JSON Logging

```yaml
services:
  lmdistill:
    logging:
      driver: json-file
      options:
        max-size: "100m"
        max-file: "5"
```

### Send to Loki

```yaml
services:
  lmdistill:
    logging:
      driver: loki
      options:
        loki-url: "http://loki:3100/loki/api/v1/push"
        loki-batch-size: "400"
```

## Security

### Read-only Root Filesystem

```yaml
services:
  lmdistill:
    read_only: true
    tmpfs:
      - /tmp
    volumes:
      - lmdistill-data:/data
```

### Non-root User

The image runs as non-root by default (UID 1000).

### Secrets

```yaml
services:
  lmdistill:
    secrets:
      - openai_api_key

secrets:
  openai_api_key:
    file: ./secrets/openai_api_key.txt
```

## Health Checks

```yaml
services:
  lmdistill:
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 10s
```

## Scaling

### Docker Compose Scale

```bash
docker-compose up -d --scale worker-cluster=3
```

### Swarm Mode

```yaml
services:
  proxy:
    image: lmdistill/lmdistill:latest
    deploy:
      replicas: 2
      update_config:
        parallelism: 1
        delay: 10s
      restart_policy:
        condition: on-failure
```

## Commands

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f lmdistill

# Restart
docker-compose restart lmdistill

# Stop
docker-compose down

# Stop and remove volumes
docker-compose down -v

# Execute command in container
docker-compose exec lmdistill lmdistill cluster list --tenant default
```

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker logs lmdistill

# Interactive shell
docker run -it --entrypoint /bin/bash lmdistill/lmdistill:latest
```

### Permission Issues

```bash
# Fix volume permissions
docker run --rm -v lmdistill-data:/data busybox chown -R 1000:1000 /data
```

### Network Issues

```bash
# Test connectivity
docker-compose exec lmdistill curl http://proxy:8000/health
```

## Next Steps

- [Kubernetes](kubernetes.md): K8s deployment
- [Production](production.md): Production best practices
