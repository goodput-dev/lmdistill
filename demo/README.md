# LMDistill Demo

Interactive demonstrations of LMDistill's capabilities.

## Quick Demo

Run the visual demo to see LMDistill in action:

```bash
python3 demo.py
```

This demo shows:
1. **Startup sequence** - Watch LMDistill initialize
2. **Observation mode** - See traffic being collected
3. **HDBSCAN clustering** - Watch patterns emerge
4. **Semantic routing** - See intelligent model selection
5. **Fine-tuning** - Automated model specialization
6. **Dashboard** - Cost savings visualization

## Requirements

- Python 3.7+
- Terminal with ANSI color support

## Sample API Calls

Once LMDistill is running, try these:

```bash
# Basic chat completion
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "What is 2+2?"}]
  }'

# With streaming
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -d '{
    "model": "gpt-4",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'

# Check health
curl http://localhost:8000/health

# View metrics
curl http://localhost:8000/metrics

# List clusters (after analysis)
curl http://localhost:8000/api/clusters?tenant_id=default
```

## Simulated Workload

Generate realistic traffic to see clustering in action:

```bash
python3 simulate_traffic.py
```

## Screenshots

### Startup
```
    ██╗     ███╗   ███╗██████╗ ██╗███████╗████████╗██╗██╗     ██╗
    ██║     ████╗ ████║██╔══██╗██║██╔════╝╚══██╔══╝██║██║     ██║
    ...

✓ Initializing storage layer (sled)
✓ Loading embedding model (all-MiniLM-L6-v2)
✓ Starting HTTP server on 0.0.0.0:8000
...
✓ LMDistill ready!
```

### Routing in Action
```
▶ What is the capital of Japan?
  ├─ Computing embedding... ✓
  ├─ Searching clusters... ✓ matched cluster_faq (95% similarity)
  └─ Routing: gpt-4 → gpt-4o-mini (↓95% cost)
```

### Dashboard
```
┌─────────────────────────────────────────────────────────────────┐
│  COST ANALYSIS                                                   │
│                                                                  │
│  Without LMDistill  $1,847.23        Clusters           15      │
│  With LMDistill     $  187.45        Fine-tuned Models  4       │
│  Total Savings      $1,659.78 (89.8%)                           │
└─────────────────────────────────────────────────────────────────┘
```
