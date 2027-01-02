# Hosted training: train students on Tinker, Fireworks, OpenAI, Together, Bedrock and Vertex

lmdistill's proxy captures what your application sends to a large "teacher" model and what the teacher answers. `lmdistill train` turns that capture into a dataset and trains a smaller "student" on a hosted training service. It then gives you an [ultrallm](https://github.com/goodput-dev/ultrallm) config entry for the student and sends its eval scores to [LMStore](https://github.com/goodput-dev/lmstore).

> **Live runs need your own provider account and API keys, and they cost money.** Nothing in this repository has been run against a live provider: every test and screenshot uses mocks, a fake Tinker client and [simllm](https://github.com/goodput-dev/simllm). Run `--dry-run` first: it converts your data, prints the exact request and a cost estimate, and makes no network calls. Set `max_cost_usd` in the experiment file to refuse runs whose estimate is above it.

The design, provider research (2026-12-12) and capability matrix are in [design/hosted-training.md](design/hosted-training.md).

## Install

The training CLI is a Python package (Python 3.10 or newer) in [`python/`](../python). The Rust `lmdistill` binary forwards `lmdistill train ...` to it, and it is also installed on its own as `lmdistill-train`.

```bash
pip install -e 'python[tinker]'     # from a checkout; extras: tinker, fireworks, bedrock, vertex, all
lmdistill train backends            # or: lmdistill-train backends
```

The provider SDKs are optional extras:

| Backend | Extra | Credentials (environment only) |
|---|---|---|
| `tinker` | `[tinker]` | `TINKER_API_KEY` |
| `fireworks` | `[fireworks]` | `FIREWORKS_API_KEY`, `FIREWORKS_ACCOUNT_ID` |
| `openai` | none (httpx) | `OPENAI_API_KEY` |
| `azure` | none | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` |
| `nebius` | none | `NEBIUS_API_KEY` |
| `together` | none | `TOGETHER_API_KEY` |
| `bedrock` | `[bedrock]` | the AWS default chain (env, profile, SSO, role), plus an IAM service role and an S3 bucket |
| `vertex` | `[vertex]` | Google Application Default Credentials, plus a project and a GCS bucket |

Experiment files never contain secrets. Any key named like `api_key`, `token`, `secret` or `password` is rejected; name the variable instead (`api_key_env: TEACHER_API_KEY`). Other values may use `${VAR}`. Keys are never printed or logged: provider error messages are redacted before they are shown.

<p align="center">
  <img src="assets/train-backends.png" alt="Terminal: lmdistill train backends prints the capability matrix: tinker and fireworks support SFT and on-policy distillation with LoRA and downloadable weights; openai, together, vertex and azure support SFT and DPO; bedrock supports SFT and provider-side distillation; together and nebius support LoRA and full fine-tuning; the last column lists the credential environment variables for each" width="860">
</p>

## 1. Build a dataset

Export what the proxy captured, then convert it to the canonical dataset (`lmdistill.dataset.v1`: chat messages, the teacher's logprobs when the request asked for them, and metadata such as the discovered cluster):

```bash
lmdistill -a http://127.0.0.1:8000 export --tenant default -o captures.jsonl
lmdistill train dataset import captures.jsonl -o canonical.jsonl            # or --from-proxy http://127.0.0.1:8000
lmdistill train dataset import captures.jsonl --cluster <cluster-id> -o support.jsonl
lmdistill train dataset stats canonical.jsonl
```

The import drops truncated answers (`finish_reason: length`), multimodal messages and tool calls, and removes duplicate prompts. It reports how many records it dropped and why.

<p align="center">
  <img src="assets/train-import.png" alt="Terminal: lmdistill export writes the observations captured by the proxy for tenant default to captures.jsonl; lmdistill train dataset import converts them to canonical.jsonl and removes duplicate prompts; dataset stats shows the record count, approximate tokens and unique prompts" width="860">
</p>

You can also have any OpenAI-compatible teacher answer a prompt file:

```bash
lmdistill train dataset generate --prompts prompts.jsonl \
  --base-url https://api.openai.com/v1 --model gpt-4.1 --api-key-env OPENAI_API_KEY -o canonical.jsonl
```

Plain OpenAI chat JSONL (`{"messages": [...]}`) and `{"prompt", "completion"}` files are read as they are.

## 2. Write an experiment file

```yaml
name: support-sft
backend: tinker            # or pass --backend
recipe: sft                # sft | on_policy_distill | dpo
base_model: Qwen/Qwen3-8B
dataset:
  path: canonical.jsonl
  validation_fraction: 0.05
  cluster_id: null         # restrict to one discovered cluster
hyperparameters:
  epochs: 2
  batch_size: 16
  learning_rate: 0.0002
  lora_rank: 32
max_cost_usd: 25
backend_options:
  tinker: {}
```

[`python/examples/`](../python/examples) has one file per backend and recipe:
- `tinker-sft.yaml`
- `tinker-on-policy.yaml`
- `tinker-on-policy-vllm-teacher.yaml`
- `fireworks-on-policy.yaml`
- `openai-sft.yaml`
- `together-dpo.yaml`
- `bedrock-distill.yaml`
- `vertex-sft.yaml`

## 3. Train

```bash
lmdistill train --backend tinker --config support.yaml --dry-run
lmdistill train --backend tinker --config support.yaml
lmdistill train status <job> [--watch]
lmdistill train cancel <job>
lmdistill train jobs
lmdistill train models --backend tinker
```

There are two kinds of backend:

- **Training loops** (`tinker`, `fireworks`): the loop runs on your machine in the foreground and the GPU work runs on the service. Progress is recorded after every step in `~/.lmdistill/jobs/<job>.json`; set `LMDISTILL_HOME` to change where.
  - `lmdistill train cancel <job>` from another shell stops the loop after the current step. It then saves a final checkpoint.
  - Ctrl-C does the same.
- **Hosted jobs** (`openai`, `azure`, `nebius`, `together`, `bedrock`, `vertex`): `train` uploads the data and creates the job. It then polls until the job finishes.
  - `--no-wait` returns right after submitting; check back later with `status --watch`.
  - Ctrl-C stops watching but does not cancel the job.

### Recipes

**(a) Off-policy SFT** (every backend) trains on the teacher's captured answers.
- Loop backends use Tinker's `cross_entropy` loss, with weight 1 on assistant tokens only.
- Hosted backends upload the provider's format:

  | Backend | Format |
  |---|---|
  | OpenAI, Azure, Nebius, Together | OpenAI chat JSONL |
  | Bedrock | `bedrock-conversation-2024`, or prompt/completion for Llama 3.1 and Titan |
  | Vertex | Gemini `contents` |

- With `backend_options.bedrock.teacher_model` set, Bedrock runs its own distillation instead: you upload the prompts and Bedrock calls the teacher.

**(b) On-policy distillation** (`tinker`, `fireworks`) follows Thinking Machines' method:
1. The student samples completions for your captured prompts.
2. The teacher scores exactly those tokens.
3. Each token's advantage is the negative reverse KL, `−(log p_student − log p_teacher)`.
4. The update uses the `importance_sampling` loss.

Watch `reverse_kl` fall. The teacher is one of:

- a model on the same service (`kind: service`), scored with `compute_logprobs`;
- an OpenAI-compatible server that echoes prompt logprobs (`kind: openai_compatible`), such as vLLM or SGLang `/v1/completions`. lmdistill probes the endpoint before it starts training. OpenAI's own API does not return prompt logprobs.

Either way, the teacher must use the student's tokenizer.

<p align="center">
  <img src="assets/train-tinker-opd.png" alt="Terminal: lmdistill train runs the on-policy distillation recipe on the tinker backend with the offline fake client; it prints a cost estimate, then eight steps whose reverse KL against the teacher falls from 0.80 to about 0.32, and finishes with the final sampler checkpoint path and the command to download the LoRA adapter" width="860">
</p>

The run above uses the bundled fake client (`LMDISTILL_TINKER_CLIENT=lmdistill.testing.fake_tinker:FakeServiceClient`). That client is a tiny unigram model, trained with real gradients, so the falling KL shows that the loop and the math work end to end. It says nothing about what a real model will do.

**(c) DPO** (`openai`, `azure`, `together`, `vertex`) needs canonical records with a `preference: {chosen, rejected}` pair. On Vertex this is preference tuning (Gemini 2.5 Flash and Flash-Lite).

## 4. Serve it: ultrallm

```bash
lmdistill train export-ultrallm-config <job> --model-name support-small >> ultrallm.yaml
```

This prints a `model_list` entry. Credentials are written as `${VAR}` references, and `model_info` records the job, backend, base model and recipe.

Some providers only serve a tuned model after you deploy it. The entry then carries a comment and a `<placeholder>` to fill in once you have deployed it. lmdistill does not deploy for you, because deploying starts hosting charges.

| Provider | What you need to deploy |
|---|---|
| Together | A dedicated endpoint |
| Azure | A deployment |
| Bedrock | An on-demand deployment for Nova or Llama 3.3; Provisioned Throughput otherwise |
| Fireworks | An on-demand deployment, unless the base model supports serverless Specialized Model Inference |
| Tinker Serving | A serving-eligible base model; set `backend_options.tinker.serving_model_id` |

<p align="center">
  <img src="assets/train-openai-mock.png" alt="Terminal: lmdistill train submits the support dataset to the OpenAI backend pointed at the local mock fine-tuning API; the job moves from queued through running to succeeded with model ft:gpt-4.1-mini-2025-04-14:org-mock:support; export-ultrallm-config then prints a model_list entry with model openai/ft:..., api_key ${OPENAI_API_KEY} and model_info naming the lmdistill job" width="860">
</p>

## 5. Evaluate it: LMStore

```bash
lmdistill train eval <job> --dataset held_out.jsonl --lmstore-otlp http://127.0.0.1:4318
```

The eval runs every held-out prompt through the student and scores each answer against the teacher's.
- **Endpoint:** the student's OpenAI-compatible endpoint, or the one given with `--base-url` / `--model`.
- **Scores:** token F1 and exact match.
- **Promotion gate:** ported from the earlier lmdistill-py prototype; it checks the minimum number of samples, the pass rate and the mean score.
- **LMStore** (with `--lmstore-otlp`): each sample is sent as a `chat` span with `gen_ai.*` attributes, and each score as an `lmstore.score` event linked to that span. `lmstore eval --emit` writes the same shape. Set `LMSTORE_INGEST_KEY` if the server needs auth.

```lmql
from events() | where event.name = "lmstore.score"
| summarize mean = avg(event.attributes.score.value) by event.attributes.score.name
```

## Costs and what you need for a live run

Rates were read from the providers' pages on 2026-12-12 and change often. Check the provider's pricing page before you run.

| Backend | Billing | You provide |
|---|---|---|
| Tinker | Per 1M tokens: prefill, sample and train. Qwen3-8B is $0.195 / $0.60 / $0.44. Checkpoint storage is billed separately | `TINKER_API_KEY` |
| Fireworks Training API | Per 1M tokens on Serverless, e.g. Qwen 3.6 35B A3B trains at $2.14/M. There is a free tier for some models (`FIREWORKS_TRAINING_TIER=free`). Deployments are billed per GPU-hour | `FIREWORKS_API_KEY`, `FIREWORKS_ACCOUNT_ID` |
| OpenAI | Per training token. **New jobs end 2026-12-15**, and job lookups through the API end with them | `OPENAI_API_KEY`, and an organisation still eligible to fine-tune |
| Azure | Per training token × epochs, plus an hourly hosting fee for Standard deployments | Endpoint, key and a deployment |
| Together | Per token processed. $4 minimum per job. Dedicated endpoints are billed per minute | `TOGETHER_API_KEY` |
| Bedrock | Per 1K training tokens × epochs, plus $1.95 per model per month. Teacher inference for distillation. Provisioned Throughput per hour | AWS credentials, an IAM role, an S3 bucket |
| Vertex | Per 1K training tokens × epochs, e.g. Gemini 2.5 Flash $0.005/1K | ADC credentials, a project, a GCS bucket |

`--dry-run` prints an estimate.
- **Tinker and Vertex:** from the dated price tables in `lmdistill/pricing.py`.
- **Together:** from its `estimate-price` API.
- **Others:** from the `pricing.train_per_mtok` value in your experiment file.

Each of `pricing.train_per_mtok`, `pricing.sample_per_mtok` and `pricing.prefill_per_mtok` can be overridden on its own in your experiment file; the fields you leave out keep their table values. Unknown keys under `pricing:` are rejected when the file loads.

The token counts behind every estimate are approximate (about 4 characters per token). For on-policy distillation the estimate is an upper bound, because it assumes every sample uses `max_tokens`.

## Development

```bash
cd python && python -m pip install -e '.[dev]'
ruff check . && ruff format --check . && mypy && pytest
SIMLLM_BIN=/path/to/simllm pytest tests/test_e2e_simllm.py     # end to end, no keys
python -m lmdistill.testing.mock_server --port 8799            # mock OpenAI fine-tuning API
```

The tests mock every provider:

| Provider | How it is mocked |
|---|---|
| OpenAI-shaped APIs, Together | respx, with fixtures shaped like the documented responses |
| Bedrock | botocore's Stubber, which validates requests against the AWS service model |
| Vertex | A fake `genai` client fed the real `google.genai.types` |
| Tinker, Fireworks | An in-process fake of the Tinker SDK |

The end-to-end test uses simllm as the teacher. The screenshots are regenerated with [`scripts/screenshots/training.sh`](../scripts/screenshots/training.sh).
