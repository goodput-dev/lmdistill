"""An in-process fake of the Tinker SDK subset that lmdistill uses.

It lets the training loops run offline and deterministically: no network, no
keys, no cost. The "model" is a unigram distribution over a byte vocabulary
(a softmax over one logit per token), trained by real gradients of the
``cross_entropy`` and ``importance_sampling`` losses. Loss and reverse KL
therefore really go down, but nothing here says anything about how a real
model on Tinker will behave.

Select it with ``LMDISTILL_TINKER_CLIENT=lmdistill.testing.fake_tinker:FakeServiceClient``
(or ``LMDISTILL_FIREWORKS_CLIENT=...`` for the Fireworks backend).
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

EOS = 256
VOCAB = 257


# -- futures and types ---------------------------------------------------------


class FakeFuture:
    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


@dataclass
class ModelInput:
    tokens: list[int]

    @classmethod
    def from_ints(cls, tokens: Sequence[int]) -> ModelInput:
        return cls(tokens=[int(t) for t in tokens])

    def to_ints(self) -> list[int]:
        return list(self.tokens)

    @property
    def length(self) -> int:
        return len(self.tokens)


@dataclass
class Datum:
    model_input: ModelInput
    loss_fn_inputs: dict[str, list[Any]] = field(default_factory=dict)


@dataclass
class SamplingParams:
    max_tokens: int | None = None
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop: Any = None
    seed: int | None = None


@dataclass
class AdamParams:
    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-12
    weight_decay: float = 0.0
    grad_clip_norm: float = 0.0


types = SimpleNamespace(
    ModelInput=ModelInput, Datum=Datum, SamplingParams=SamplingParams, AdamParams=AdamParams
)

LOSS_INPUTS = {
    "cross_entropy": ("target_tokens", "weights"),
    "importance_sampling": ("target_tokens", "logprobs", "advantages"),
}


# -- tokenizer -----------------------------------------------------------------


class FakeTokenizer:
    """Byte-level tokenizer with a simple chat template; EOS is token 256."""

    eos_token_id = EOS

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: Sequence[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        ids: list[int] = []
        for m in messages:
            ids += self.encode(f"<|{m['role']}|>\n{m['content']}")
            if m["role"] == "assistant":
                ids.append(EOS)
            ids += self.encode("\n")
        if add_generation_prompt:
            ids += self.encode("<|assistant|>\n")
        return ids


# -- the model -------------------------------------------------------------------


def _seeded_logits(name: str) -> list[float]:
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    logits = [rng.gauss(0.0, 1.0) for _ in range(VOCAB)]
    # Make printable ASCII and EOS likely so samples look like text.
    for t in range(32, 127):
        logits[t] += 3.0
    logits[EOS] += 2.0
    return logits


class UnigramModel:
    def __init__(self, logits: list[float]) -> None:
        self.logits = list(logits)

    def logprobs(self) -> list[float]:
        m = max(self.logits)
        z = m + math.log(sum(math.exp(x - m) for x in self.logits))
        return [x - z for x in self.logits]

    def copy(self) -> UnigramModel:
        return UnigramModel(self.logits)


@dataclass
class SampledSequence:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str


@dataclass
class SampleResponse:
    sequences: list[SampledSequence]


@dataclass
class ForwardBackwardOutput:
    loss_fn_output_type: str
    loss_fn_outputs: list[dict[str, list[float]]]
    metrics: dict[str, float]


@dataclass
class SaveWeightsResponse:
    path: str


class FakeSamplingClient:
    def __init__(self, model: UnigramModel, seed: int = 0) -> None:
        self.model = model
        self.rng = random.Random(seed)

    def sample(
        self, prompt: ModelInput, num_samples: int, sampling_params: SamplingParams, **_: Any
    ) -> FakeFuture:
        lps = self.model.logprobs()
        temp = max(sampling_params.temperature, 1e-6)
        weights = [math.exp(lp / temp) for lp in lps]
        max_tokens = sampling_params.max_tokens or 64
        seqs = []
        for _sample in range(num_samples):
            tokens: list[int] = []
            while len(tokens) < max_tokens:
                t = self.rng.choices(range(VOCAB), weights=weights)[0]
                tokens.append(t)
                if t == EOS:
                    break
            seqs.append(
                SampledSequence(
                    tokens=tokens,
                    logprobs=[lps[t] for t in tokens],
                    stop_reason="stop" if tokens and tokens[-1] == EOS else "length",
                )
            )
        return FakeFuture(SampleResponse(sequences=seqs))

    def compute_logprobs(self, prompt: ModelInput, **_: Any) -> FakeFuture:
        lps = self.model.logprobs()
        tokens = prompt.to_ints()
        return FakeFuture([None] + [lps[t] for t in tokens[1:]])

    def get_tokenizer(self) -> FakeTokenizer:
        return FakeTokenizer()


class FakeTrainingClient:
    def __init__(self, service: FakeServiceClient, base_model: str, rank: int) -> None:
        self.service = service
        self.base_model = base_model
        self.rank = rank
        self.model = UnigramModel(_seeded_logits(base_model))
        self.run_id = f"fake-run-{len(service.runs) + 1}"
        self.grad = [0.0] * VOCAB
        self.m = [0.0] * VOCAB
        self.v = [0.0] * VOCAB
        self.t = 0
        self.calls: list[str] = []

    def get_tokenizer(self) -> FakeTokenizer:
        return FakeTokenizer()

    def forward_backward(
        self, data: list[Datum], loss_fn: str, loss_fn_config: Any = None
    ) -> FakeFuture:
        if loss_fn not in LOSS_INPUTS:
            raise ValueError(f"fake tinker: unsupported loss_fn {loss_fn!r}")
        self.calls.append(f"forward_backward:{loss_fn}")
        lps = self.model.logprobs()
        probs = [math.exp(x) for x in lps]
        outputs = []
        loss = 0.0
        for d in data:
            missing = [k for k in LOSS_INPUTS[loss_fn] if k not in d.loss_fn_inputs]
            if missing:
                raise ValueError(f"fake tinker: {loss_fn} needs loss_fn_inputs {missing}")
            n = d.model_input.length
            for k, v in d.loss_fn_inputs.items():
                if len(v) != n:
                    raise ValueError(
                        f"fake tinker: loss_fn_inputs[{k!r}] has length {len(v)}, model_input {n}"
                    )
            targets = [int(t) for t in d.loss_fn_inputs["target_tokens"]]
            target_lps = [lps[t] for t in targets]
            outputs.append({"logprobs": target_lps})
            if loss_fn == "cross_entropy":
                coeffs = [float(w) for w in d.loss_fn_inputs["weights"]]
                loss += -sum(c * lp for c, lp in zip(coeffs, target_lps))
            else:
                old = d.loss_fn_inputs["logprobs"]
                adv = d.loss_fn_inputs["advantages"]
                ratios = [math.exp(n_ - float(o)) for n_, o in zip(target_lps, old)]
                coeffs = [r * float(a) for r, a in zip(ratios, adv)]
                loss += -sum(coeffs)
            # d(-sum c_t * lp(y_t))/d logit_j = -sum c_t * (1[j == y_t] - p_j)
            total_c = sum(coeffs)
            for t, c in zip(targets, coeffs):
                self.grad[t] -= c
            for j in range(VOCAB):
                self.grad[j] += total_c * probs[j]
        return FakeFuture(
            ForwardBackwardOutput(
                loss_fn_output_type=loss_fn, loss_fn_outputs=outputs, metrics={"loss:sum": loss}
            )
        )

    def optim_step(self, adam_params: AdamParams) -> FakeFuture:
        self.calls.append("optim_step")
        self.t += 1
        # Scale the fake's learning rate so LoRA-sized rates (1e-4) move it visibly.
        lr = adam_params.learning_rate * 2000
        for j in range(VOCAB):
            g = self.grad[j]
            self.m[j] = adam_params.beta1 * self.m[j] + (1 - adam_params.beta1) * g
            self.v[j] = adam_params.beta2 * self.v[j] + (1 - adam_params.beta2) * g * g
            mh = self.m[j] / (1 - adam_params.beta1**self.t)
            vh = self.v[j] / (1 - adam_params.beta2**self.t)
            self.model.logits[j] -= lr * mh / (math.sqrt(vh) + 1e-8)
            self.grad[j] = 0.0
        return FakeFuture({"step": self.t})

    def save_weights_for_sampler(self, name: str, **_: Any) -> FakeFuture:
        self.calls.append(f"save:{name}")
        path = f"tinker://{self.run_id}/sampler_weights/{name}"
        self.service.checkpoints[path] = self.model.copy()
        return FakeFuture(SaveWeightsResponse(path=path))

    def save_weights_and_get_sampling_client(self, **_: Any) -> FakeFuture:
        return FakeFuture(FakeSamplingClient(self.model.copy(), seed=self.t))


class FakeServiceClient:
    """Stands in for ``tinker.ServiceClient`` / ``FiretitanServiceClient``."""

    types = types
    supported = ("Qwen/Qwen3-8B", "Qwen/Qwen3-32B", "Qwen/Qwen3.5-4B", "openai/gpt-oss-20b")

    def __init__(self, *_: Any, **__: Any) -> None:
        self.runs: list[FakeTrainingClient] = []
        self.checkpoints: dict[str, UnigramModel] = {}
        self.training_session_name = "accounts/fake/trainingSessions/ts-fake"

    def create_lora_training_client(self, base_model: str, rank: int = 32, **_: Any) -> FakeFuture:
        client = FakeTrainingClient(self, base_model, rank)
        self.runs.append(client)
        return FakeFuture(client)

    def create_sampling_client(
        self, model_path: str | None = None, base_model: str | None = None, **_: Any
    ) -> FakeFuture:
        if model_path is not None:
            if model_path not in self.checkpoints:
                raise ValueError(f"fake tinker: unknown checkpoint {model_path}")
            return FakeFuture(FakeSamplingClient(self.checkpoints[model_path].copy()))
        if base_model is None:
            raise ValueError("model_path or base_model is required")
        return FakeFuture(FakeSamplingClient(UnigramModel(_seeded_logits(base_model))))

    def get_server_capabilities(self) -> Any:
        return SimpleNamespace(
            supported_models=[
                SimpleNamespace(
                    model_name=m, max_context_length=32768, trainable=True, sampleable=True
                )
                for m in self.supported
            ]
        )


class FakeFireworksControl:
    """Stands in for ``fireworks.training.sdk.FireworksClient`` (checkpoint promotion)."""

    def __init__(self, service: FakeServiceClient, account: str = "fake") -> None:
        self.service = service
        self.account = account
        self.promoted: list[dict[str, str]] = []

    def list_training_session_checkpoints(self, session_name: str) -> list[dict[str, Any]]:
        rows = []
        for i, path in enumerate(self.service.checkpoints):
            rows.append(
                {
                    "name": f"{session_name}/checkpoints/ckpt-{i}",
                    "checkpointName": path.rsplit("/", 1)[-1],
                    "checkpointType": "CHECKPOINT_TYPE_INFERENCE_LORA",
                    "promotable": True,
                    "createTime": f"2026-12-12T00:00:{i:02d}Z",
                }
            )
        return rows

    def promote_session_checkpoint(
        self, name: str, output_model_id: str, base_model: str
    ) -> dict[str, str]:
        model = {
            "name": f"accounts/{self.account}/models/{output_model_id}",
            "baseModel": base_model,
        }
        self.promoted.append({"checkpoint": name, **model})
        return model
