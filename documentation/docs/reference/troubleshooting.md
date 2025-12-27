# Troubleshooting Guide

Common issues and their solutions.

## Startup Issues

### Configuration Error

**Symptom:**
```
ERROR: Configuration error: missing required field 'tenants'
```

**Solution:**
1. Check your config.yaml syntax
2. Ensure all required fields are present
3. Validate YAML formatting

```bash
# Validate YAML
python -c "import yaml; yaml.safe_load(open('config.yaml'))"
```

### Port Already in Use

**Symptom:**
```
ERROR: Address already in use (os error 98)
```

**Solution:**
```bash
# Find process using the port
lsof -i :8000

# Kill the process or use different port
lmdistill proxy --bind 0.0.0.0:8001
```

### API Key Missing

**Symptom:**
```
ERROR: No API key configured for provider 'openai'
```

**Solution:**
```bash
# Set environment variable
export OPENAI_API_KEY="sk-..."

# Or check config.yaml uses correct variable
provider_credentials:
  openai:
    api_key: "${OPENAI_API_KEY}"  # Not ${OPENAI_KEY}
```

## Request Errors

### 401 Unauthorized

**Symptom:**
```json
{"error": {"message": "Invalid API key", "type": "authentication_error"}}
```

**Causes:**
1. Invalid or expired API key
2. API key for wrong provider
3. Missing Authorization header

**Solution:**
```bash
# Test API key directly
curl https://api.openai.com/v1/models \
  -H "Authorization: Bearer $OPENAI_API_KEY"

# Check header format
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer sk-..."  # Not "ApiKey sk-..."
```

### 404 Model Not Found

**Symptom:**
```json
{"error": {"message": "Model not found: gpt-5", "code": "model_not_found"}}
```

**Solution:**
```bash
# List available models
curl http://localhost:8000/v1/models

# Use correct model name
# GPT-4 → gpt-4, gpt-4-turbo, gpt-4o
# Claude → claude-3-sonnet-20240229
```

### 429 Rate Limited

**Symptom:**
```json
{"error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}}
```

**Solution:**
1. Implement client-side retry with backoff
2. Increase provider rate limits
3. Distribute across multiple API keys

### 502 Bad Gateway

**Symptom:**
```json
{"error": {"message": "Upstream error", "type": "proxy_error"}}
```

**Causes:**
1. Provider API down
2. Network connectivity issues
3. Invalid request forwarded

**Solution:**
```bash
# Check provider status
curl https://status.openai.com/api/v2/status.json

# Test direct connection
curl https://api.openai.com/v1/chat/completions \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "gpt-4", "messages": [{"role": "user", "content": "test"}]}'

# Check proxy logs
RUST_LOG=debug lmdistill proxy
```

## Routing Issues

### Requests Not Being Routed

**Symptom:**
Routing enabled but all requests use original model.

**Causes:**
1. No clusters discovered yet
2. Similarity threshold too high
3. Routing disabled for tenant

**Solution:**
```bash
# Check cluster count
lmdistill cluster list --tenant default

# Trigger clustering if needed
lmdistill cluster analyze --tenant default

# Check tenant config
cat config.yaml | grep -A 5 "default:"
# Ensure: routing_enabled: true

# Lower threshold temporarily
routing:
  similarity_threshold: 0.75  # Lower from 0.85
```

### Wrong Model Selected

**Symptom:**
Queries routed to incorrect cluster/model.

**Solution:**
1. Review cluster contents
2. Adjust similarity threshold
3. Delete and re-cluster

```bash
# Inspect cluster
lmdistill cluster show --tenant default --cluster cluster_xyz

# Export and review data
lmdistill cluster export --tenant default --cluster cluster_xyz -o cluster.jsonl
head -5 cluster.jsonl

# Delete problematic cluster
lmdistill cluster delete --tenant default --cluster cluster_xyz
```

## Storage Issues

### Disk Full

**Symptom:**
```
ERROR: No space left on device
```

**Solution:**
```bash
# Check disk usage
df -h /var/lib/lmdistill

# Clean old observations
lmdistill storage cleanup --tenant default --older-than 30d

# Or enable automatic cleanup in config
storage:
  retention_days: 30
```

### Slow Queries

**Symptom:**
High latency on observation reads.

**Solution:**
```bash
# Check observation count
lmdistill storage stats --tenant default

# Compact database
lmdistill storage compact

# Consider archiving old data
lmdistill storage export --older-than 90d -o archive.jsonl
lmdistill storage cleanup --older-than 90d
```

### Database Corruption

**Symptom:**
```
ERROR: sled corruption detected
```

**Solution:**
```bash
# Stop service
systemctl stop lmdistill

# Backup current data
cp -r /var/lib/lmdistill /var/lib/lmdistill.bak

# Try repair
lmdistill storage repair

# If repair fails, restore from backup
rm -rf /var/lib/lmdistill
tar -xzf /backup/lmdistill-20240115.tar.gz -C /var/lib/
```

## Plugin Issues

### Plugin Not Loading

**Symptom:**
```
ERROR: Failed to compile plugin 'my_plugin': syntax error
```

**Solution:**
```bash
# Validate plugin syntax
lmdistill plugin validate --path plugins/my_plugin.rhai

# Check for common issues:
# - Missing semicolons
# - Undefined variables
# - Wrong hook function name
```

### Plugin Timeout

**Symptom:**
```
WARN: Plugin 'my_plugin' timed out, using default
```

**Solution:**
1. Simplify plugin logic
2. Use async operations for I/O
3. Increase timeout (if justified)

```rhai
// BAD: Blocking HTTP in sync hook
fn pre_route(ctx) {
    let result = http_get("https://slow-api.com/data");  // May timeout
    ctx
}

// GOOD: Use async hook or cache
fn post_route(ctx) {  // async hook has longer timeout
    http_post_async("https://api.example.com/log", ctx);
    ctx
}
```

### Plugin Access Denied

**Symptom:**
```
ERROR: Plugin attempted unauthorized operation: filesystem access
```

**Solution:**
Plugins run in a sandbox. Use provided helpers:

```rhai
// BAD: Direct file access
let data = read_file("/etc/passwd");  // Blocked

// GOOD: Use approved helpers
let data = http_get("https://allowed-api.com/data");  // If whitelisted
log_info("Processing request");  // Logging allowed
```

## Worker Issues

### Worker Not Connecting

**Symptom:**
```
ERROR: Failed to connect to proxy at 10.0.1.100:8000
```

**Solution:**
```bash
# Test connectivity
curl http://10.0.1.100:8000/health

# Check firewall
sudo iptables -L -n | grep 8000

# Verify proxy is running
ssh 10.0.1.100 "ps aux | grep lmdistill"
```

### Clustering Takes Too Long

**Symptom:**
Clustering job runs for hours.

**Causes:**
1. Too many observations
2. Insufficient resources

**Solution:**
```yaml
# Limit clustering batch size
clustering:
  max_observations: 50000

# Or increase worker resources
# CPU: 4+ cores
# RAM: 8+ GB
```

### Fine-tuning Job Stuck

**Symptom:**
Job status remains "pending" for hours.

**Solution:**
```bash
# Check job status with OpenAI
curl https://api.openai.com/v1/fine_tuning/jobs/<job_id> \
  -H "Authorization: Bearer $OPENAI_API_KEY"

# If stuck, cancel and retry
lmdistill finetune cancel --job-id <job_id>
lmdistill finetune create --tenant default --cluster <cluster_id>
```

## Performance Issues

### High Memory Usage

**Symptom:**
Process consuming excessive memory.

**Solution:**
```yaml
# Reduce embedding cache
routing:
  embedding_cache_size: 5000  # Down from 10000

# Enable observation cleanup
storage:
  retention_days: 7
```

### High CPU Usage

**Symptom:**
CPU constantly at 100%.

**Causes:**
1. Too many concurrent requests
2. Embedding generation overload

**Solution:**
```bash
# Add more proxy replicas
# Or rate limit at ingress

# For embedding:
# - Increase cache size
# - Use GPU acceleration (future)
```

### Slow Response Times

**Symptom:**
P99 latency > 5 seconds.

**Diagnosis:**
```bash
# Check metrics
curl http://localhost:8000/metrics | grep duration

# Enable debug logging
RUST_LOG=debug lmdistill proxy 2>&1 | tee debug.log

# Analyze logs
grep "latency" debug.log | sort -t= -k2 -n | tail -20
```

**Solutions:**
1. Provider latency → nothing to do (upstream issue)
2. Routing latency → increase cache
3. Plugin latency → optimize or remove plugins

## Getting Help

1. **Logs**: Enable debug logging
   ```bash
   RUST_LOG=debug lmdistill proxy
   ```

2. **Metrics**: Check `/metrics` endpoint

3. **Health**: Verify with `/health`

4. **GitHub Issues**: Report at repository

5. **Community**: Join Discord/Slack (if available)
