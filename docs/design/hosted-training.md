# Design: hosted training backends for lmdistill

- **Status:** accepted; P0 implementation follows in a separate PR
- **Research date:** 2026-12-12. Every provider fact below was read from that provider's own docs, API reference or pricing page on that date. The sources are listed in [Sources](#sources).
- **Scope:** turning lmdistill's captured teacher traffic into trained student models on hosted training services, then getting those models back into the Goodput suite (ultrallm for serving, LMStore for evals).

## 1. Summary

lmdistill already captures teacher traffic through its Rust proxy. This design adds the second half of the loop: train a student on a hosted service, then register and evaluate it.

- **Package:** a new Python package, `lmdistill`, in `python/`. It installs a `lmdistill-train` command, and the Rust binary forwards `lmdistill train ...` to it.
- **Backends:** one interface, `TrainingBackend`. It has six operations: prepare the dataset, submit, poll status, cancel, fetch the result, and estimate cost.
- **P0 backends:** Tinker, OpenAI, Together, Fireworks, Amazon Bedrock and Google Vertex AI.
- **Cheap P1 backends:** Azure OpenAI / Foundry and Nebius Token Factory. Both reuse the OpenAI-shaped adapter.
- **Recipes:**
  - (a) Off-policy SFT on captured teacher outputs, on every backend.
  - (b) On-policy distillation, on Tinker and on Tinker-protocol services.
  - (c) DPO, where the backend supports it.
- **Data:** one canonical JSONL format sits between the capture proxy and the backends.
- **Rust:** the capture proxy stays in Rust and gains an export endpoint that writes that canonical format.

The research found the market in flux. Three findings shape the design:

1. **OpenAI's self-serve fine-tuning API closes to new jobs on 2026-12-15**, three days after this research date.
   - On that date the API also stops serving job lookups, events and checkpoints by job id.
   - Fine-tuned model ids keep serving until their base model is retired.
   - The OpenAI backend is still built, because the same OpenAI-shaped `/fine_tuning/jobs` protocol is now served by Azure Foundry, Nebius Token Factory and Amazon Bedrock's OpenAI-compatible ("mantle") endpoint.
   - The adapter is written once against that protocol and pointed at different base URLs.
2. **Fireworks retired its managed REST fine-tuning.**
   - Its docs say "Managed SFT and DPO no longer accept new jobs", and creating datasets is disabled.
   - New training runs through the Fireworks Training API. That API is a Tinker-compatible Python SDK (`fireworks.training.sdk.FiretitanServiceClient`), and Fireworks publishes a "Migrate from Tinker" guide.
3. **The Tinker protocol is becoming a de facto standard.** Fireworks Training API, Baseten Loops, Modal Spindle (self-hosted) and Azure "Programmed Training" (preview) all expose Tinker-style client-side training loops: `forward_backward`, `optim_step`, `sample`, `save_weights_for_sampler`.
   - lmdistill therefore implements its training loops once, against a narrow structural protocol.
   - Tinker and Fireworks then share one loop engine, and so will any later Tinker-protocol service.

Several services named in the brief are gone or closed to new work:

| Service | Status |
|---|---|
| OpenPipe | Shut down 2026-07-30; moved to W&B / CoreWeave |
| Predibase | Absorbed into Rubrik; no public API |
| Cohere fine-tuning | Deprecated 2025-09-15 |
| Gemini API / AI Studio tuning | No tunable model; points to Vertex |
| Anyscale Endpoints | Multi-tenant service ended 2024-08-01 |
| Databricks Foundation Model Fine-tuning | End of life |
| IBM watsonx.ai on IBM Cloud | Tuning removed 2026-09-10 |
| Mistral fine-tuning | Docs marked "deprecated and no longer actively supported" |

## 2. Provider research

### 2.1 Thinking Machines Tinker

Tinker is a training API, not a fine-tuning job service. Your Python process runs the training loop; Tinker runs each forward/backward pass, optimizer step and sampling call on its GPUs and returns futures.

- **Install and auth:**
  - `pip install tinker` (version 0.43.0 on PyPI when this was written); the recipes live in `tinker-cookbook`.
  - `ServiceClient(api_key=None, base_url=None, project_id=None, ...)` reads `TINKER_API_KEY`, `TINKER_BASE_URL` and `TINKER_PROJECT_ID` from the environment.
- **ServiceClient:**
  - `create_lora_training_client(base_model, rank=32, seed=None, train_mlp=True, train_attn=True, train_unembed=True, user_metadata=None, optimizer=None)` gives a future of a `TrainingClient`.
  - `create_sampling_client(model_path=None, base_model=None)` gives a future of a `SamplingClient`.
  - `create_training_client_from_state[_with_optimizer](path)`.
  - `RestClient().get_server_capabilities().result().supported_models` lists `SupportedModel(model_name, max_context_length, trainable, sampleable)`.
- **TrainingClient** methods return `APIFuture`s. Resolve them with `.result()` or `await`. Requests on one client run in submission order, so you can queue `optim_step` before waiting on the gradients.
  - `forward_backward(data, loss_fn, loss_fn_config=None)`. Built-in `loss_fn` values are `cross_entropy`, `importance_sampling`, `ppo`, `cispo`, `dro`, `gspo` and `stable-reinforce`. The result is `ForwardBackwardOutput(loss_fn_outputs, metrics)`, with metrics such as `loss:sum`.
  - `forward_backward_custom(data, fn)`.
  - `optim_step(AdamParams(learning_rate, beta1, beta2, eps, weight_decay, grad_clip_norm))`.
  - `save_state(name)` writes a training checkpoint (weights plus optimizer state) at `tinker://<run>/weights/<name>`.
  - `save_weights_for_sampler(name)` writes a sampler checkpoint at `tinker://<run>/sampler_weights/<name>`.
  - `save_weights_external(name)` writes downloadable weights at `tinker://<run>/external_weights/<name>`.
  - `save_weights_and_get_sampling_client()` and `get_tokenizer()` (a HF-compatible tokenizer).
- **Data:**
  - `Datum(model_input=ModelInput.from_ints(tokens), loss_fn_inputs={...})`.
  - `loss_fn_inputs` takes lists, NumPy arrays, torch tensors or `TensorData`.
  - The `cross_entropy` loss needs `target_tokens` and `weights`.
  - The `importance_sampling` loss needs `target_tokens`, `logprobs` (the sampler's) and `advantages`. Its objective is E_{x~q}[(p_θ(x)/q(x))·A(x)].
- **SamplingClient:**
  - `sample(prompt, num_samples, sampling_params, include_prompt_logprobs=False, topk_prompt_logprobs=0, ...)` returns a `SampleResponse` whose `sequences[i]` has `.tokens`, `.logprobs` and `.stop_reason`.
  - `compute_logprobs(prompt)` returns one logprob per prompt token, with `None` for the first. This is the "teacher scores the student's tokens" call.
  - `SamplingParams(max_tokens, temperature, top_p, top_k, stop, seed)`.
- **Models and LoRA:**
  - Training is LoRA-only through `create_lora_training_client`.
  - The Models & Pricing page listed 43 training SKUs on 2026-12-12. Among them: Qwen3-8B, Qwen3.5-4B/9B, Qwen3.6-35B-A3B, Qwen4-35B-A3B, GPT-OSS-20B/120B, Kimi-K2.6, DeepSeek-V4.1-Flash, Nemotron-3.x and the Inkling family. Several are scheduled to retire on 2026-12-14.
- **Pricing:** USD per 1M tokens on three meters: prefill (cached prefill is discounted), sample and train. Some examples:

  | Model | Prefill | Sample | Train |
  |---|---|---|---|
  | Qwen3-8B | $0.195 | $0.60 | $0.44 |
  | Qwen3.5-4B | $0.10 | $0.50 | $0.737 |
  | GPT-OSS-20B | $0.18 | $0.45 | $0.396 |

  - An **"Inkling 2 Mini (free)"** SKU costs $0 for training and sampling, but is rate-limited.
  - Checkpoint storage is billed separately.
- **Weights and serving:**
  - `tinker checkpoint download tinker://<run>/sampler_weights/final`, or `tinker_cookbook.weights.download(...)`, fetches the LoRA adapter. The cookbook can turn it into a merged HF model or a PEFT adapter for vLLM or SGLang.
  - **Tinker Serving (beta)** exposes OpenAI-compatible `POST /chat/completions` and `/completions` at `https://serving.thinkingmachines.dev/prod/oai/api/v1`. The model is given as `<serving model id>;<tinker sampler checkpoint path>`, for LoRAs of serving-eligible bases.
- **On-policy distillation:** described in the 2025-10-27 post "On-Policy Distillation" and implemented in `tinker_cookbook/distillation/train_on_policy.py`.
  1. The student samples a completion for each prompt, keeping its own per-token logprobs.
  2. The teacher scores the same token sequence with `compute_logprobs`, one forward pass and no sampling.
  3. The per-token reverse KL is `student_logprob − teacher_logprob`.
  4. The advantage is `−kl_penalty_coef · mask · reverse_kl`. The cookbook defaults are `kl_penalty_coef=1.0` and `kl_discount_factor=0.0`; a nonzero discount adds the discounted sum of future KL.
  5. The update is `forward_backward(..., "importance_sampling")` followed by `optim_step`.
  - The post reports the AIME'24 70% mark in about 150 steps. It estimates 9–30× less compute than SFT, and 50–100× less than RL in self-distillation. It warns that the method works best when the student already puts mass on the teacher's tokens.
  - The teacher must share the student's tokenizer, because logprobs are compared token by token.

### 2.2 Tinker-protocol services

These use the same client-side loop model. Only Fireworks is implemented in P0.

| Service | Entry point | Billing | Notes |
|---|---|---|---|
| **Fireworks Training API** (Serverless) | `pip install "fireworks-ai[training]"`; `FiretitanServiceClient(api_key=$FIREWORKS_API_KEY, base_url="https://api.fireworks.ai/training/v1/serverless")` | Per 1M tokens: prefill, cached prefill, sample, train (e.g. Qwen 3.6 35B A3B train $2.14) | LoRA only on Serverless. The free tier is selected with `FIREWORKS_TRAINING_TIER=free`, e.g. for GLM 5.3 Flash. Sampler checkpoints are promoted to account models with `FireworksClient.promote_session_checkpoint(name, output_model_id, base_model)`. |
| Fireworks Dedicated Training | same SDK | GPU time | LoRA and full-parameter |
| Baseten Loops | `pip install baseten-loops` | Per token (serverless) or GPU-hour | LoRA only. SFT via `cross_entropy`, RL via `ppo`/`cispo` |
| Modal Spindle | Self-hosted on your Modal workspace | GPU time | Open source. Not a managed service |
| Azure Programmed Training | Preview, sign-up only | n/a | Not evaluated |

Fireworks serving:

- Promoted LoRA models serve on the OpenAI-compatible `https://api.fireworks.ai/inference/v1/chat/completions` with `model="accounts/<acct>/models/<id>"`.
- Serverless "Specialized Model Inference" needs no deployment, but only for a few bases (GLM 5.3 Flash, Kimi K3, Muse Glimmer 30B), with LoRA rank at most 64. Anything else needs an on-demand deployment.
- `GET /v1/accounts/{a}/models/{id}:getDownloadEndpoint` returns signed URLs for the weights.

### 2.3 OpenAI-shaped fine-tuning job APIs

All of these speak `POST /files` (multipart, `purpose=fine-tune`), `POST /fine_tuning/jobs`, `GET /fine_tuning/jobs/{id}`, `.../events`, `.../checkpoints` and `POST .../cancel`.

| Provider | Base URL / auth | Methods | Status / notes |
|---|---|---|---|
| **OpenAI** | `https://api.openai.com/v1`, `OPENAI_API_KEY` | `method.type`: `supervised`, `dpo` (`beta`), `reinforcement`. Supported models: gpt-4.1 and gpt-4.1-mini for SFT and DPO; gpt-4o for vision | **New jobs end 2026-12-15.** Already restricted to orgs with recent fine-tuning use (2026-05-07, 2026-07-02). Job lookups through the API end the same day. `ft:` model ids keep serving until their base model retires. Stored-completions distillation is not mentioned in the current guide. |
| **Azure OpenAI / Foundry** ("Managed Training") | `$AZURE_OPENAI_ENDPOINT/openai/v1/`, `api-key: $AZURE_OPENAI_API_KEY` header, no api-version on v1 | SFT and DPO (gpt-4o, 4.1, 4.1-mini, 4.1-nano), RFT (o4-mini). Open models: Llama-3.3-70B, Qwen3-32B, gpt-oss-20b, Ministral-3B | Extra `trainingType` (`Standard`, `GlobalStandard`, `Developer`). **A deployment step is needed before serving**, and Standard deployments have an hourly hosting fee. The stored-completions "Distill" flow was retired on 2026-10-15. |
| **Nebius Token Factory** | `https://api.tokenfactory.nebius.com/v1`, `NEBIUS_API_KEY` | SFT; LoRA with `hyperparameters.lora=true` (default is full). Qwen3, Llama 3.x, gpt-oss, Gemma 4 | States run `validating_files` → `queued` → `running` → `succeeded`/`failed`/`cancelled`. Weights download through `result_files`. Serving is on dedicated endpoints only. |
| **Bedrock "mantle"** | `https://bedrock-mantle.us-west-2.api.aws/v1`, Bedrock API key | RFT only (gpt-oss-20b, qwen3-32b) | The `ft:` model serves on-demand through mantle chat completions. |
| Mistral (legacy) | `https://api.mistral.ai/v1`, `MISTRAL_API_KEY` | SFT LoRA | Docs marked deprecated. Differs from OpenAI's shape: `training_files: [{file_id, weight}]` and a separate `/start` call. Not implemented. |

OpenAI job details:

- **Job statuses:** `validating_files`, `queued`, `running`, `pausing`, `paused`, `succeeded`, `failed`, `cancelled`.
- **Result:** `fine_tuned_model`, which is null until the job succeeds.
- **Other fields:** `trained_tokens`, `error{code,message,param}`, `estimated_finish`, `result_files`.

The data formats are:

- **SFT:** OpenAI chat `{"messages":[...]}`.
- **DPO:** `{"input":{"messages":[...]},"preferred_output":[{"role":"assistant",...}],"non_preferred_output":[...]}`.

### 2.4 Together AI

- **Base URL and auth:** `https://api.together.ai`, `Authorization: Bearer $TOGETHER_API_KEY`.
- **Upload:**
  - `POST /v1/files/upload`, multipart, with `purpose=fine-tune`, `file_name`, `file_type=jsonl` and `file`.
  - Poll `GET /v1/files/{id}` until `processing_status` is `COMPLETED`. Other values are `PENDING`, `QUEUED`, `RUNNING`, `FAILED` and `INVALID_FORMAT`.
- **Formats:**
  - Conversational: `{"messages":[...]}`.
  - Instruction: `{"prompt","completion"}`.
  - Generic text: `{"text"}`.
  - Preference: `input` / `preferred_output` / `non_preferred_output`, as for OpenAI.
- **Create a job:** `POST /v1/fine-tunes` with:
  - `model` and `training_file`;
  - `n_epochs`, `learning_rate`, `batch_size`, `suffix`, `n_checkpoints` and so on;
  - `training_method: {"method":"sft"}` or `{"method":"dpo","dpo_beta":...}`;
  - `training_type: {"type":"Lora","lora_r":..,"lora_alpha":..}` or `{"type":"Full"}`.
- **Manage jobs:** `GET /v1/fine-tunes/{id}`, `GET /v1/fine-tunes`, `POST /v1/fine-tunes/{id}/cancel`, `GET /v1/fine-tunes/{id}/events`.
- **Statuses:** `pending`, `queued`, `running`, `compressing`, `uploading`, `cancel_requested`, `cancelled`, `error`, `completed`.
- **Result:**
  - `model_output_name`. The docs say this name "isn't deployable".
  - To serve, deploy `model_object_name` to a **dedicated endpoint** (billed per replica-minute). It is then called OpenAI-style at `https://api-inference.together.ai/v1/chat/completions`.
  - Multi-LoRA uses `model=<slug>/<endpoint>:<adapter_object_id>`.
- **Weights:** `GET /v1/finetune/download?ft_id=...&checkpoint=merged|adapter` returns a `.tar.zst`.
- **Cost:**
  - `POST /v1/fine-tunes/estimate-price` returns `estimated_total_price`, but only once the file has been validated.
  - Pricing is per token processed (epochs × train tokens + evals × val tokens), by model size × method × LoRA/full.
  - There is a $4 minimum per job.

### 2.5 Amazon Bedrock (native model customization)

- **Auth:** AWS IAM through boto3's normal credential chain. The job needs a **service role** that trusts `bedrock.amazonaws.com`, with S3 read on the input and write on the output. The caller needs `iam:PassRole`.
- **Create a job:** `bedrock.create_model_customization_job` with:
  - `jobName`, `customModelName`, `roleArn`, `baseModelIdentifier`;
  - `customizationType`: `FINE_TUNING`, `CONTINUED_PRE_TRAINING`, `DISTILLATION`, or `REINFORCEMENT_FINE_TUNING` (boto3 model);
  - `trainingDataConfig{s3Uri | invocationLogsConfig}`, `validationDataConfig{validators:[{s3Uri}]}`, `outputDataConfig{s3Uri}`;
  - `hyperParameters`, a map of strings, keyed per model: Nova takes `epochCount`, `learningRate`, `learningRateWarmupSteps`; Llama takes `epochCount`, `batchSize`, `learningRate`;
  - `customizationConfig.distillationConfig.teacherModelConfig{teacherModelIdentifier, maxResponseLengthForInference}`.
  - It returns `jobArn`.
- **Manage jobs:** `get_model_customization_job(jobIdentifier)` returns `status`, plus `outputModelArn`, `outputModelName`, `failureMessage`, `statusDetails` (distillation sub-stages) and `trainingMetrics.trainingLoss`. Also `stop_model_customization_job`, `list_model_customization_jobs` and `list_custom_models`.
- **Statuses:** `InProgress`, `Completed`, `Failed`, `Stopping`, `Stopped`.
- **Formats:**
  - Nova and Llama 3.2/3.3 use `{"schemaVersion":"bedrock-conversation-2024","system":[{"text"}],"messages":[{"role","content":[{"text"}]}]}`.
  - Llama 3.1 and Titan use `{"prompt","completion"}`.
  - Distillation takes the same conversation schema, ending on a user turn. It can also read Bedrock invocation logs.
- **Distillation pairs:**
  - Nova Pro or Nova Premier teaching Nova Lite or Micro (us-east-1).
  - Llama 3.1 405B or 70B teaching smaller Llamas (us-west-2).
  - Anthropic distillation is "not currently available".
- **Serving:**
  - *On-demand:* `create_custom_model_deployment(modelDeploymentName, modelArn)` returns an ARN to pass as `modelId` to Converse or InvokeModel. Only Nova and Llama 3.3 70B, for models customized on or after 2025-07-16.
  - *Provisioned Throughput:* `create_provisioned_model_throughput`, billed per model-unit-hour. Every other custom model needs this.
  - Bedrock's OpenAI-compatible chat completions endpoint (`bedrock-runtime.{region}.amazonaws.com/openai/v1`) is not documented for custom-model deployment ARNs. lmdistill therefore emits a native `bedrock/` ultrallm entry.
- **Weights:** no export API is documented.
- **Pricing:** per 1K training tokens × epochs, plus $1.95 per model per month storage. Distillation also pays teacher inference. RFT is billed per hour.

### 2.6 Google Vertex AI (Gemini tuning)

- **Auth:** Google ADC (`gcloud auth application-default login` or a service account via `GOOGLE_APPLICATION_CREDENTIALS`). Project and location come from config or `GOOGLE_CLOUD_PROJECT` / `GOOGLE_CLOUD_LOCATION`.
- **SDK:** `google-genai` (3.9.0 when this was written).
  - `genai.Client(vertexai=True, project, location)`.
  - `client.tunings.tune(base_model, training_dataset=TuningDataset(gcs_uri), config=CreateTuningJobConfig(...))`.
  - Config fields: `method` (`SUPERVISED_FINE_TUNING`, `PREFERENCE_TUNING`, `DISTILLATION`, `REINFORCEMENT_TUNING`), `epoch_count`, `learning_rate_multiplier`, `adapter_size` (`ADAPTER_SIZE_ONE` … `THIRTY_TWO`), `tuned_model_display_name`, `validation_dataset`, `beta`.
  - Also `tunings.get(name)`, `tunings.list()` and `tunings.cancel(name)`.
- **States:** `JOB_STATE_QUEUED`, `PENDING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `CANCELLING`, `CANCELLED`, `PAUSED`, `EXPIRED`, `UPDATING`, `PARTIALLY_SUCCEEDED`.
- **Result:** `tuned_model.model` and `tuned_model.endpoint`. The tuned model is auto-deployed to a Vertex endpoint and called with `generateContent`. No weight download is documented for Gemini.
- **Models:**
  - SFT: Gemini 2.5 Pro/Flash/Flash-Lite, 3.1 Flash-Lite, 3.5 Flash/Flash-Lite, 3.8 Flash. Gemini 3+ requires location `us` or `eu`.
  - Preference tuning (chosen/rejected with a beta, DPO-style): 2.5 Flash and Flash-Lite.
  - RL tuning (Pre-GA): 3.5 Flash and 3.1 Flash-Lite.
  - No Gemini distillation is offered. Distillation exists only for open models (Qwen3 and Gemma 3 students), and open-model tuning is a separate SDK path whose weights go to GCS.
- **Formats:**
  - SFT: `{"systemInstruction":{"parts":[{"text"}]},"contents":[{"role":"user"|"model","parts":[{"text"}]}]}`.
  - Preference: `contents` ending on a user turn, plus `completions:[{"score":1,"completion":{...}},{"score":0,...}]`.
  - Data is uploaded to GCS first.
- **Pricing:** per 1K training tokens × epochs, e.g. 2.5 Flash $0.005, 2.5 Pro $0.025, 3.8 Flash $0.01. Inference on the tuned endpoint is billed at base-model rates (not confirmed on the pricing page).
- **OpenAI-compatible serving:** Vertex has an OpenAI-compatible endpoint for Gemini (`.../endpoints/openapi`), but no primary doc shows a tuned-Gemini model string for it. lmdistill emits a native `vertex_ai/` ultrallm entry.

### 2.7 Others (design doc only)

| Provider | Status (2026-12-12) | Shape | Notes |
|---|---|---|---|
| Amazon SageMaker AI serverless model customization | Live (launched 2025-12) | SageMaker Python SDK `SFTTrainer` / `DPOTrainer` / `RLVRTrainer`, data in S3 | Open-weight models, LoRA or full. Weights land in S3 and can be imported into Bedrock. Separate from Bedrock customization. |
| W&B / CoreWeave Serverless Training (OpenPipe successor) | Public preview | REST `/v1/preview/sft-training-jobs`, ART framework, `WANDB_API_KEY` | Fixed-rank LoRA. Checkpoints auto-hosted |
| Baseten Training Jobs | Live | Bring your own container (Axolotl / TRL / VeRL) | Checkpoints are downloadable and deployable |
| Prime Intellect Hosted Training | Live, changing | `prime rl run` (RL and SFT on prime-rl), GPU-hour billing | Shared LoRA training retired 2026-10 |
| Hugging Face Jobs | Live (generic compute) | `hf jobs uv run` + TRL scripts, `HF_TOKEN` | AutoTrain is "no longer maintained" |
| Replicate trainings | Live, image models only | `POST /v1/models/{o}/{n}/versions/{v}/trainings` | No LLM trainers in current docs |
| Modal | Compute only, plus Spindle | Your own code | |
| Unsloth Studio | Local tool, no hosted API | n/a | |
| Lamini | Uncertain (team joined AMD 2025-06) | Unconfirmed | Treat as at risk |
| OpenPipe, Predibase, Cohere, Gemini API, Anyscale, Databricks FMFT, IBM watsonx (Cloud) | Dead or closed (see §1) | n/a | |

### 2.8 Capability matrix

Legend: ✅ supported · ❌ not supported · ◐ partial or with conditions (see note) · n/a not applicable. "Serving" means the provider can serve the tuned model; "OAI" means an OpenAI-compatible endpoint serves it.

| Provider | SFT | DPO | On-policy distill | Provider-side distill | RL/RFT | LoRA | Full | Download weights | Serving | OAI serving | lmdistill |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Tinker | ✅ (loop) | ✅ (loop) | ✅ | n/a | ✅ | ✅ | ❌ | ✅ | ◐ beta, eligible bases | ✅ | **P0** |
| Fireworks Training API | ✅ | ✅ | ✅ | n/a | ✅ | ✅ | ◐ dedicated | ✅ | ◐ deploy, or SMI for 3 bases | ✅ | **P0** |
| OpenAI | ✅ | ✅ | ❌ | ◐ stored completions (not in current guide) | ✅ | n/a | n/a | ❌ | ✅ | ✅ | **P0** (new jobs end 2026-12-15) |
| Together | ✅ | ✅ | ❌ | ❌ | ◐ separate GPU product | ✅ | ✅ | ✅ | ◐ dedicated endpoint | ✅ | **P0** |
| Amazon Bedrock | ✅ | ❌ | ❌ | ✅ (Nova, Llama pairs) | ✅ | ◐ undocumented | ◐ undocumented | ❌ | ◐ on-demand (Nova, Llama 3.3) or PT | ◐ mantle RFT only | **P0** |
| Vertex AI (Gemini) | ✅ | ✅ (preference tuning) | ❌ | ◐ open models only | ◐ Pre-GA | ✅ (adapter) | ❌ | ❌ | ✅ auto endpoint | ◐ unconfirmed for tuned | **P0** |
| Azure OpenAI / Foundry | ✅ | ✅ | ❌ | ◐ retired flow, SFT from teacher | ✅ | n/a | n/a | ❌ | ◐ deploy step | ✅ | **P1** (OpenAI adapter) |
| Nebius Token Factory | ✅ | ❌ | ❌ | ❌ | ❌ | ✅ | ✅ | ✅ | ◐ dedicated endpoint | ✅ | **P1** (OpenAI adapter) |
| Baseten Loops | ✅ | ✅ (loop) | ✅ | n/a | ✅ | ✅ | ❌ | ✅ | ✅ | unconfirmed | Roadmap (Tinker protocol) |
| SageMaker AI serverless | ✅ | ✅ | ❌ | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ | unconfirmed | Roadmap |
| Mistral | ◐ deprecated | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ | unconfirmed | ✅ | ❌ | No |
| W&B Serverless Training | ✅ | ❌ | ❌ | ❌ | ✅ | ✅ | ❌ | unconfirmed | ✅ | unconfirmed | No |

## 3. Decisions

### 3.1 Rust and Python split

**Decision:**
- Keep the capture proxy, discovery and clustering in Rust.
- Put training, dataset conversion, eval and the backends in a new Python package, `python/` (`lmdistill` on PyPI, `lmdistill-train` console script).
- The Rust CLI gets one forwarding subcommand, `lmdistill train ...`, which execs `lmdistill-train ...`.
- The Rust proxy gets a capture export endpoint, `GET /api/observations/export`, and a CLI command, `lmdistill export`.

**Why:**
- **The SDKs are Python.**
  - Tinker, the Fireworks Training API, Baseten Loops, google-genai, the SageMaker SDK and the tokenizers that on-policy distillation needs (`transformers`) are Python-first, and several are Python-only.
  - On-policy distillation runs a client-side training loop that calls these SDKs every step.
  - A Rust implementation would mean reimplementing private wire protocols (Tinker's futures and sampling sessions) that the vendors don't document.
- **The research audience works in Python.** lmdistill's stated goal is a research framework; recipes, losses and evals are what people will change.
- **The proxy is in the right language already.** It sits on the request path, where Rust's latency and footprint matter. Training is a batch process that runs for minutes to hours, where they don't.
- **The interface is a file format,** canonical JSONL (§4). The two halves can be developed, released and tested separately, and either can be used without the other: the Python side also reads plain OpenAI chat JSONL.
- **This matches the agreed suite direction:** lmdistill becomes a Python research core, and the archived `lmdistill-py` is folded in.

**From `lmdistill-py`:**
- *Reused:*
  - The promotion gate (`PromotionCriteria`: minimum judgments, pass rate, average score, cost reduction, p-value) is ported as `lmdistill.promotion` and used by `lmdistill train eval`.
  - Its idea of a per-variant record (base model, fine-tuned model, training job id, dataset size, cost) becomes the local job record.
- *Left in the archive:*
  - The DuckDB program registry, A/B router and shadow executor. These belong in the serving path (ultrallm) and are on the Roadmap.
  - Its OpenAI fine-tuning code, which was a placeholder that never submitted a job.

### 3.2 Command line

```
lmdistill train --backend tinker --config exp.yaml [--dry-run] [--no-wait]
lmdistill train status <job> [--watch]
lmdistill train cancel <job>
lmdistill train models --backend <b>
lmdistill train export-ultrallm-config <job> [--model-name NAME]
lmdistill train jobs
lmdistill train backends                       # capability matrix
lmdistill train dataset import|generate|convert|stats
lmdistill train eval <job> --dataset held_out.jsonl [--lmstore-otlp URL]
```

- `lmdistill-train` accepts the same arguments without the `train` word.
- If the first argument is not a subcommand, the command means "start a training run".
- `--dry-run` converts and validates the dataset, prints the request that would be sent and a cost estimate where one is available, and makes no network calls.

### 3.3 Secrets

Secrets come from environment variables only:

| Backend | Variables |
|---|---|
| Tinker | `TINKER_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Together | `TOGETHER_API_KEY` |
| Fireworks | `FIREWORKS_API_KEY` (and `FIREWORKS_ACCOUNT_ID`) |
| Azure | `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_ENDPOINT` |
| Nebius | `NEBIUS_API_KEY` |
| Bedrock | the AWS default chain |
| Vertex | Google ADC |

- Experiment files hold the *names* of variables (`api_key_env:`) and never their values.
- The config loader rejects any key named like a secret (`api_key`, `token`, `secret`, `password`) whose value is not a `${ENV}` reference.
- A logging filter redacts any loaded secret value.
- HTTP client logging never prints headers.

## 4. Data path

```
app ──► lmdistill proxy (Rust) ──► sled observations
                                     │  GET /api/observations/export  (lmdistill export)
                                     ▼
                        captures.jsonl (ObservationEnvelope per line)
                                     │  lmdistill train dataset import
                                     ▼
                        canonical.jsonl  ◄── dataset generate (teacher via OpenAI-compatible API)
                                     │  backend adapter (prepare_dataset)
              ┌──────────┬───────────┼──────────────┬──────────────┬──────────────┐
              ▼          ▼           ▼              ▼              ▼              ▼
        OpenAI chat   Together   bedrock-conv.   Vertex         Tinker/Fireworks
        / DPO JSONL   JSONL      2024 JSONL      contents JSONL tokenized Datums
```

### 4.1 Canonical record (`lmdistill.dataset.v1`)

One JSON object per line:

```json
{
  "schema": "lmdistill.dataset.v1",
  "id": "req_01H...",
  "messages": [
    {"role": "system", "content": "You are a support agent."},
    {"role": "user", "content": "Where is my order?"},
    {"role": "assistant", "content": "Let me check that for you..."}
  ],
  "teacher": {
    "model": "gpt-4o",
    "provider": "openai",
    "logprobs": [{"token": "Let", "logprob": -0.01, "top_logprobs": [{"token": "Let", "logprob": -0.01}]}]
  },
  "preference": {
    "chosen": {"role": "assistant", "content": "..."},
    "rejected": {"role": "assistant", "content": "..."}
  },
  "metadata": {"tenant": "default", "cluster_id": "c3", "latency_ms": 812, "cost_usd": 0.0021, "source": "lmdistill-proxy"}
}
```

- **`messages`:** OpenAI chat messages, text content only in v1. Multimodal parts are dropped on import with a warning. For SFT, the last message must be from the assistant; that message is the teacher's output.
- **`teacher`:** optional. `logprobs` mirrors OpenAI's `choices[].logprobs.content` and is present when the proxied request asked for logprobs. It is kept for research, e.g. to measure student–teacher divergence. No hosted SFT API accepts soft targets: every SFT backend trains on the text only, and on-policy distillation re-scores tokens with the live teacher.
- **`preference`:** optional, for DPO. `messages` then holds only the prompt, ending on a user turn.
- **`metadata`:** free-form. The importer fills it from `RequestMetadata`.

### 4.2 Adapters

| Backend | SFT output | DPO output |
|---|---|---|
| OpenAI / Azure / Nebius | `{"messages":[...]}` | `{"input":{"messages":[prompt]},"preferred_output":[chosen],"non_preferred_output":[rejected]}` |
| Together | `{"messages":[...]}` | same as OpenAI |
| Bedrock | `bedrock-conversation-2024` (Nova, Llama 3.2/3.3) or `{"prompt","completion"}` (Llama 3.1, Titan), chosen per base model. For `DISTILLATION`, prompts only | n/a |
| Vertex | `{"systemInstruction","contents":[{"role":"user"/"model","parts":[{"text"}]}]}` | `{"contents":[prompt],"completions":[{"score":1,...},{"score":0,...}]}` |
| Tinker / Fireworks | Rendered with the student tokenizer's chat template into `Datum(target_tokens, weights)`, where weights are 1 on assistant tokens | `cross_entropy`-based DPO is Roadmap |

Every adapter validates its input and reports dropped records with a reason, for example "multimodal" or "no assistant turn".

## 5. Backend abstraction

```python
class TrainingBackend(Protocol):
    name: str
    capabilities: Capabilities            # sft, dpo, on_policy_distill, provider_distill, lora, full, download, serving, oai_serving

    def prepare_dataset(self, records, recipe, workdir) -> PreparedDataset   # convert + validate, no network
    def estimate_cost(self, cfg, prepared) -> CostEstimate | None              # local price table or provider API
    def submit(self, cfg, prepared) -> JobRecord                               # uploads + creates job (or runs the loop)
    def refresh(self, job) -> JobRecord                                        # poll provider, map state
    def cancel(self, job) -> JobRecord
    def result(self, job) -> TrainedModel | None                               # model id / checkpoint / weights URI + serving info
    def list_models(self) -> list[ModelInfo]
```

- **Jobs:** every job is stored locally as `JobRecord`, in `$LMDISTILL_HOME/jobs/<id>.json` (default `~/.lmdistill`). A record holds the lmdistill job id, backend, remote id, normalized state, raw provider state, base model, recipe, timestamps, cost estimate, result and the config path.
- **Normalized states:** `pending`, `running`, `succeeded`, `failed`, `cancelled`, `cancelling`. The raw provider state is always kept.

| Normalized | OpenAI / Azure / Nebius | Together | Bedrock | Vertex |
|---|---|---|---|---|
| pending | validating_files, queued | pending, queued | n/a | JOB_STATE_QUEUED, PENDING |
| running | running | running, compressing, uploading | InProgress | RUNNING, UPDATING |
| succeeded | succeeded | completed | Completed | SUCCEEDED, PARTIALLY_SUCCEEDED |
| failed | failed | error | Failed | FAILED, EXPIRED |
| cancelling | pausing | cancel_requested | Stopping | CANCELLING |
| cancelled | cancelled | cancelled | Stopped | CANCELLED |

`paused` maps to `pending`.

- **Loop backends** (Tinker, Fireworks) run in the foreground of `lmdistill train`. The job record is updated after every step with step, loss and KL, and the last checkpoint path. `cancel` writes a cancel marker that the loop checks between steps, then saves a final sampler checkpoint. A loop interrupted by Ctrl-C saves a checkpoint and is marked `cancelled`.
- **Cost estimates:**
  - Tinker and Fireworks: token counts × the price table in `lmdistill/pricing.py`, dated, which the user can override in config.
  - Together: its `estimate-price` endpoint.
  - OpenAI, Bedrock, Vertex: token counts × epochs × a price from config (no default price is shipped where the provider's price page is templated or account-specific).
  - Estimates are printed as estimates and never used to gate a run unless the config sets `max_cost_usd`.

## 6. Recipes

### (a) Off-policy SFT distillation (every backend)

1. Import the captures, or generate teacher outputs with `dataset generate` against any OpenAI-compatible teacher.
2. Filter: drop non-200 responses and empty or truncated completions (`finish_reason == "length"`), then deduplicate on the prompt.
3. Optionally restrict to one discovered cluster (`metadata.cluster_id`).
4. Split train/validation (deterministic hash split).
5. Convert with the backend adapter, then submit.
6. Hosted job backends use the provider's SFT job. Loop backends run `cross_entropy` with weights on assistant tokens, `AdamParams(learning_rate)`, `epochs × ceil(n / batch_size)` steps, and save a sampler checkpoint every `save_every` steps and at the end.

### (b) On-policy distillation (Tinker, Fireworks)

Each step:

1. Take B prompts (the captured `messages` without the final assistant turn).
2. Render them with the student's chat template.
3. Sample `group_size` completions from the current student sampler, keeping its `logprobs`.
4. Get teacher logprobs for `prompt + completion`.
   - **Tinker-hosted teacher** (default): `ServiceClient.create_sampling_client(base_model=teacher)`, then `compute_logprobs`. This needs the teacher to share the student's tokenizer (e.g. Qwen3-8B student with a Qwen3-32B or Qwen3.5 teacher).
   - **OpenAI-compatible teacher:** `POST /v1/completions` with `prompt` set to the token id array, `max_tokens: 0`, `echo: true`, `logprobs: 0`, reading `choices[0].logprobs.token_logprobs`. This is the vLLM / SGLang prompt-logprobs convention. It works only when the teacher endpoint serves a model with the student's tokenizer and supports prompt logprobs. OpenAI's own API does not, and lmdistill checks for it at startup.
5. Compute `reverse_kl = student_lp − teacher_lp` on completion tokens, then `advantage = −coef · reverse_kl`, with an optional discounted future sum.
6. Build `Datum(target_tokens, logprobs=student_lp, advantages)`, masked to completion tokens.
7. Call `forward_backward(..., "importance_sampling")` and `optim_step`.
8. Log mean reverse KL (a falling KL is the progress signal). Refresh the sampler from the new weights every step.

The math lives in pure functions (`lmdistill.recipes.opd_math`) with no SDK dependency, so it can be unit-tested.

### (c) DPO from feedback

- **Data:** records with `preference.chosen` and `preference.rejected`. They come from:
  - LMStore scores via `lmstore eval`, pairing the highest- and lowest-scored responses to the same prompt (Roadmap importer);
  - or user thumbs-up/down feedback exported to JSONL.
- **Backends:** OpenAI, Azure, Together (`training_method.method=dpo`, `dpo_beta`) and Vertex (`PREFERENCE_TUNING`, `beta`). Bedrock and Nebius reject DPO at config validation.
- **P0:** dataset conversion and submission for these backends. The Tinker-loop DPO loss is Roadmap.

## 7. Closing the loop

- **ultrallm:** `lmdistill train export-ultrallm-config <job>` prints a `model_list` entry. The environment variable names are always `${VAR}` references.

  | Backend | `litellm_params` |
  |---|---|
  | OpenAI | `model: openai/ft:...`, `api_key: ${OPENAI_API_KEY}` |
  | Azure | `model: azure/<deployment>`, `api_base: ${AZURE_OPENAI_ENDPOINT}`, with a comment that a deployment must be created first |
  | Together | `model: together_ai/<endpoint>`, with a comment that a dedicated endpoint must be created first |
  | Fireworks | `model: fireworks_ai/accounts/<a>/models/<id>` |
  | Tinker | `model: openai/<serving id>;<tinker path>`, `api_base: https://serving.thinkingmachines.dev/prod/oai/api/v1`, `api_key: ${TINKER_API_KEY}` |
  | Bedrock | `model: bedrock/<deployment or PT ARN>`, `aws_region_name` |
  | Vertex | `model: vertex_ai/<endpoint resource>`, `vertex_project`, `vertex_location` |

  Each entry also carries `model_info` (`lmdistill_job`, `base_model`, `backend`, `recipe`).
- **LMStore:** `lmdistill train eval <job> --dataset held_out.jsonl` sends each held-out prompt to the student through its OpenAI-compatible endpoint (or any base URL given). It scores the answer against the teacher's (exact match and token F1, with an optional LLM judge).
  - With `--lmstore-otlp http://host:4318`, it sends one `chat` span per sample over OTLP/HTTP JSON, with `gen_ai.*` attributes and `lmdistill.*` job attributes. Each score becomes an `lmstore.score` log event linked to its span (`score.name`, `score.value`, `score.passed`, `score.label`).
  - Results can then be queried with LMQL, or re-scored with `lmstore eval`.
  - The ported promotion gate prints whether the student passes.
- **Goodput (Roadmap only):** a `goodput` backend targeting Goodput's planned `/v1/fine-tunes` API. It would reuse the OpenAI-shaped or Together-shaped adapter, depending on the final API, and authenticate through the shared goodput client login. It is not built until that API exists.

## 8. Testing

- **REST backends** (OpenAI-shaped, Together): `respx` mocks with fixtures shaped from the documented responses in §2. They cover upload, create, the status walk through each state, cancel, events, the estimate and error mapping.
- **Bedrock:** `botocore.stub.Stubber` on `bedrock` and `s3` clients, validated against botocore's service model.
- **Vertex:** a fake `genai.Client` and GCS client implementing the calls we use.
- **Tinker and Fireworks:** `lmdistill.testing.fake_tinker`, an in-process implementation of the protocol subset (service, training and sampling clients, futures). Its fake model has deterministic logprobs, so the loop runs offline. Unit tests check the loss and advantage math (reverse KL, masking, discounting, datum shapes) against hand-computed values.
- **End to end:** simllm serves as the OpenAI-compatible teacher.
  1. `dataset generate` builds a canonical dataset from simllm.
  2. `train --dry-run` converts it for every backend.
  3. A mocked OpenAI run and a fake-Tinker run each go through to `export-ultrallm-config`.
  - CI downloads the simllm release binary for this test.
- **No live provider calls** in tests or CI. Live runs need the user's keys and cost money. Neither the README nor the docs claim live verification.

## 9. Roadmap

- **Goodput backend** for `/v1/fine-tunes`, once that API exists.
- **More Tinker-protocol services:** Baseten Loops and Modal Spindle should reuse the loop engine with a client factory each. Also a Tinker-loop DPO loss.
- **More hosted services:** a SageMaker AI serverless customization backend, Bedrock RFT and Vertex RL tuning.
- **Pipeline features:**
  - LMStore preference importer for building DPO pairs from scores.
  - Auto-deploy helpers: Together dedicated endpoints, Fireworks deployments, Bedrock on-demand deployments and Azure deployments. These are not automatic in P0, because they start billing for hosting.
  - Port the `lmdistill-py` A/B router and shadow executor into the ultrallm serving path.

## Sources

All accessed 2026-12-12.

- **Tinker:**
  - https://tinker-docs.thinkingmachines.ai/ (overview)
  - /tinker/sdk-cheatsheet/
  - /tinker/api-reference/serviceclient/
  - /tinker/api-reference/trainingclient/
  - /tinker/api-reference/samplingclient/
  - /tinker/api-reference/restclient/
  - /tinker/api-reference/types/
  - /tinker/losses/importance-sampling/
  - /tinker/models/models_and_pricing/
  - /tinker/checkpoints-and-weights/
  - /tinker/reference/openai/overview/
  - /tinker/serving/quickstart/
  - /cookbook/deployment/basics/
  - /cookbook/recipes/distillation/
  - https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/distillation/train_on_policy.py
  - https://thinkingmachines.ai/blog/on-policy-distillation/
  - the `tinker` 0.43.0 package source on PyPI
- **OpenAI:**
  - https://developers.openai.com/api/reference/resources/fine_tuning
  - https://developers.openai.com/api/docs/guides/model-optimization
  - https://developers.openai.com/api/docs/deprecations
- **Together:**
  - https://docs.together.ai/reference/post-fine-tunes
  - /reference/upload-file
  - /reference/get-fine-tunes-id
  - /reference/get-fine-tunes
  - /reference/post-fine-tunes-id-cancel
  - /reference/get-fine-tunes-id-events
  - /reference/post-fine-tunes-estimate-price
  - /reference/get-fine-tunes-models-supported
  - /reference/get-finetune-download
  - /docs/fine-tuning-data-preparation
  - /docs/fine-tuning-quickstart
  - /docs/fine-tuning/deployment
  - /docs/fine-tuning/pricing
- **Fireworks:**
  - https://docs.fireworks.ai/fine-tuning/migrate-from-managed-training
  - /fine-tuning/training-api/introduction
  - /fine-tuning/training-api/serverless
  - /fine-tuning/training-api/cookbook/dpo
  - /fine-tuning/deploying-loras
  - /fine-tuning/models
  - /api-reference/create-supervised-fine-tuning-job
  - /api-reference/get-supervised-fine-tuning-job
  - /api-reference/get-model-download-endpoint
  - /serverless/specialized-model-inference/overview
- **Amazon Bedrock:**
  - https://docs.aws.amazon.com/bedrock/latest/APIReference/API_CreateModelCustomizationJob.html
  - API_GetModelCustomizationJob.html
  - API_ListModelCustomizationJobs.html
  - API_ListCustomModels.html
  - API_GetCustomModel.html
  - API_TeacherModelConfig.html
  - API_RFTConfig.html
  - API_CreateProvisionedModelThroughput.html
  - https://docs.aws.amazon.com/boto3/latest/reference/services/bedrock/client/create_model_customization_job.html
  - userguide: custom-models.html, custom-model-fine-tuning.html, custom-models-hp.html, custom-model-supported.html, model-customization-prepare.html, distillation-prepare-datasets.html, model-distillation.html, prequisites-model-distillation.html, model-customization-use.html, deploy-custom-model-on-demand.html, model-customization-iam-role.html, reinforcement-fine-tuning.html, fine-tuning-openai-apis.html, inference-chat-completions.html
  - https://aws.amazon.com/bedrock/pricing/
- **Google Vertex AI:**
  - https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-use-supervised-tuning
  - /tune-models
  - /gemini-supervised-tuning-prepare
  - /gemini-use-preference-tuning
  - /gemini-preference-tuning-prepare
  - /open-model-tuning
  - https://docs.cloud.google.com/vertex-ai/docs/reference/rest/v1/JobState
  - https://docs.cloud.google.com/vertex-ai/generative-ai/docs/start/openai
  - https://cloud.google.com/vertex-ai/generative-ai/pricing
  - the `google-genai` 3.9.0 package source
- **Azure:**
  - https://learn.microsoft.com/en-us/azure/foundry/fine-tuning/overview
  - /cost-management
  - /deploy-fine-tuned-models
  - https://learn.microsoft.com/en-us/azure/foundry-classic/openai/how-to/stored-completions-retirement
- **Nebius:**
  - https://docs.tokenfactory.nebius.com/post-training/how-to-fine-tune
  - /post-training/overview
  - /post-training/models
  - /post-training/datasets
  - /ai-models-inference/dedicated-endpoints/custom-weights
- **Mistral:**
  - https://docs.mistral.ai/resources/deprecated/finetuning/text_vision_finetuning
  - https://docs.mistral.ai/resources/deprecated/customization
- **Others:**
  - SageMaker:
    - https://docs.aws.amazon.com/sagemaker/latest/dg/customizing-models-sft.html
    - https://aws.amazon.com/about-aws/whats-new/2025/12/new-serverless-model-customization-capability-amazon-sagemaker-ai/
  - Gemini API: https://aistudio.google.com/docs/model-tuning
  - Cohere: https://docs.cohere.com/docs/fine-tuning
  - Hugging Face: https://huggingface.co/docs/huggingface_hub/guides/jobs
  - Modal: https://modal.com/blog/introducing-training-api
  - Anyscale: https://docs.anyscale.com/llms/finetuning/intro
  - Lamini: https://docs.lamini.ai/
  - Replicate: https://replicate.com/docs/reference/http#trainings.create
  - Baseten:
    - https://docs.baseten.co/training/overview
    - https://docs.baseten.co/loops/overview
  - Databricks: https://docs.databricks.com/aws/en/large-language-models/foundation-model-training/
  - IBM: https://dataplatform.cloud.ibm.com/docs/content/wsj/getting-started/whats-new.html
  - Prime Intellect: https://docs.primeintellect.ai/hosted-training/what-is-lab
  - OpenPipe: https://openpipe.ai/
  - Predibase: https://docs.predibase.com/ (redirects to rubrik.com)
  - W&B / CoreWeave: https://docs.coreweave.com/serverless-rl/sft
