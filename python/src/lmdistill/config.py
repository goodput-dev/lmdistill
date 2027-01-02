"""Experiment files (YAML).

Secrets never live in the file. Keys that look like secrets (``api_key``,
``token``, ``secret``, ``password``) are rejected; name the environment
variable instead (``api_key_env: TEACHER_API_KEY``). Other string values may
use ``${VAR}`` substitution.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from lmdistill.errors import ConfigError
from lmdistill.secrets import looks_like_secret_key

Recipe = Literal["sft", "on_policy_distill", "dpo"]
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(_Strict):
    path: str
    validation_fraction: float = Field(default=0.0, ge=0.0, lt=1.0)
    cluster_id: str | None = None
    max_records: int | None = Field(default=None, gt=0)
    dedupe: bool = True


class Hyperparameters(_Strict):
    epochs: int = Field(default=1, ge=1)
    learning_rate: float | None = Field(default=None, gt=0)
    learning_rate_multiplier: float | None = Field(default=None, gt=0)
    batch_size: int | None = Field(default=None, ge=1)
    lora_rank: int | None = Field(default=None, ge=1)
    lora_alpha: int | None = Field(default=None, ge=1)
    full_weights: bool = False
    beta: float | None = Field(default=None, gt=0)
    warmup_steps: int | None = Field(default=None, ge=0)
    seed: int | None = None


class TeacherConfig(_Strict):
    kind: Literal["tinker", "service", "openai_compatible"] = "service"
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    checkpoint: str | None = None


class DistillConfig(_Strict):
    teacher: TeacherConfig
    steps: int = Field(default=50, ge=1)
    prompts_per_step: int = Field(default=8, ge=1)
    group_size: int = Field(default=4, ge=1)
    max_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    kl_penalty_coef: float = Field(default=1.0, ge=0.0)
    kl_discount_factor: float = Field(default=0.0, ge=0.0, le=1.0)


class OutputConfig(_Strict):
    suffix: str | None = None
    save_every: int = Field(default=0, ge=0)
    model_name: str | None = None


class ExperimentConfig(_Strict):
    name: str
    backend: str | None = None
    recipe: Recipe = "sft"
    base_model: str
    dataset: DatasetConfig
    hyperparameters: Hyperparameters = Field(default_factory=Hyperparameters)
    distill: DistillConfig | None = None
    output: OutputConfig = Field(default_factory=OutputConfig)
    max_cost_usd: float | None = Field(default=None, gt=0)
    backend_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    pricing: dict[str, float] = Field(default_factory=dict)

    source_path: str | None = Field(default=None, exclude=True)

    @field_validator("pricing")
    @classmethod
    def _pricing_keys(cls, value: dict[str, float]) -> dict[str, float]:
        valid = {"train_per_mtok", "sample_per_mtok", "prefill_per_mtok"}
        unknown = sorted(set(value) - valid)
        if unknown:
            raise ValueError(
                f"pricing: unknown key(s) {', '.join(unknown)}; "
                f"valid keys are {', '.join(sorted(valid))}"
            )
        return value

    @model_validator(mode="after")
    def _recipe_needs(self) -> ExperimentConfig:
        if self.recipe == "on_policy_distill" and self.distill is None:
            raise ValueError("recipe on_policy_distill needs a 'distill:' section with a teacher")
        return self

    def options(self, backend: str) -> dict[str, Any]:
        return dict(self.backend_options.get(backend, {}))

    def dataset_path(self) -> Path:
        p = Path(self.dataset.path)
        if not p.is_absolute() and self.source_path:
            p = Path(self.source_path).parent / p
        return p


def _check_and_substitute(node: Any, where: str) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            path = f"{where}.{key}" if where else str(key)
            if isinstance(key, str) and looks_like_secret_key(key):
                raise ConfigError(
                    f"{path}: secrets are not allowed in experiment files; "
                    f"set '{key}_env: VAR_NAME' and export the variable instead"
                )
            out[key] = _check_and_substitute(value, path)
        return out
    if isinstance(node, list):
        return [_check_and_substitute(v, f"{where}[{i}]") for i, v in enumerate(node)]
    if isinstance(node, str):

        def repl(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ConfigError(f"{where}: environment variable {name} is not set")
            return os.environ[name]

        return _ENV.sub(repl, node)
    return node


def parse(raw: Any, *, source: str | None = None) -> ExperimentConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"{source or 'config'}: expected a mapping at the top level")
    data = _check_and_substitute(raw, "")
    try:
        cfg = ExperimentConfig.model_validate(data)
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err["loc"]) or "config"
            lines.append(f"  {loc}: {err['msg']}")
        raise ConfigError(f"{source or 'config'} is invalid:\n" + "\n".join(lines)) from exc
    cfg.source_path = source
    return cfg


def load(path: str | Path) -> ExperimentConfig:
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read {p}: {exc.strerror}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"{p}: invalid YAML: {exc}") from exc
    return parse(raw, source=str(p))
