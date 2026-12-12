"""The backend interface shared by every hosted training service."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from lmdistill import dataset as ds
from lmdistill.config import ExperimentConfig
from lmdistill.dataset import LoadReport, Record
from lmdistill.errors import UnsupportedError
from lmdistill.jobs import CostEstimate, JobRecord, JobStore, TrainedModel

Converter = Callable[[Record], "tuple[dict[str, Any] | None, str | None]"]


@dataclass(frozen=True)
class Capabilities:
    sft: bool = False
    dpo: bool = False
    on_policy_distill: bool = False
    provider_distill: bool = False
    lora: bool = False
    full_weights: bool = False
    download_weights: bool = False
    serving: str = "no"
    openai_compatible_serving: str = "no"
    notes: str = ""

    def supports(self, recipe: str) -> bool:
        return {
            "sft": self.sft,
            "dpo": self.dpo,
            "on_policy_distill": self.on_policy_distill,
        }.get(recipe, False)


@dataclass
class PreparedDataset:
    recipe: str
    train: list[Record]
    validation: list[Record]
    files: dict[str, Path] = field(default_factory=dict)
    report: LoadReport = field(default_factory=LoadReport)
    train_tokens: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class ModelInfo:
    id: str
    detail: str = ""


class TrainingBackend(ABC):
    name: ClassVar[str]
    title: ClassVar[str]
    capabilities: ClassVar[Capabilities]
    env_vars: ClassVar[tuple[str, ...]] = ()

    def __init__(
        self,
        store: JobStore | None = None,
        options: dict[str, Any] | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        self.store = store or JobStore()
        self.options: dict[str, Any] = options or {}
        self.progress = progress

    def warnings(self) -> list[str]:
        return []

    # -- dataset ---------------------------------------------------------
    def check_recipe(self, cfg: ExperimentConfig) -> None:
        if not self.capabilities.supports(cfg.recipe):
            raise UnsupportedError(f"backend {self.name} does not support recipe {cfg.recipe}")

    def converter(self, cfg: ExperimentConfig) -> Converter | None:
        """Row converter for file-based backends; None for loop backends."""
        return None

    def prepare_dataset(
        self, cfg: ExperimentConfig, records: list[Record], workdir: Path
    ) -> PreparedDataset:
        self.check_recipe(cfg)
        chosen = ds.select(
            records,
            cluster_id=cfg.dataset.cluster_id,
            max_records=cfg.dataset.max_records,
            dedupe_prompts=cfg.dataset.dedupe,
        )
        train, val = ds.split(chosen, cfg.dataset.validation_fraction)
        prepared = PreparedDataset(recipe=cfg.recipe, train=train, validation=val)
        convert = self.converter(cfg)
        if convert is not None:
            for split_name, recs in (("train", train), ("validation", val)):
                if not recs:
                    continue
                rows = []
                kept: list[Record] = []
                for rec in recs:
                    row, reason = convert(rec)
                    if row is None:
                        prepared.report.drop(reason or "unconvertible")
                    else:
                        rows.append(row)
                        kept.append(rec)
                path = workdir / f"{self.name}-{split_name}.jsonl"
                ds.write_jsonl(rows, path)
                prepared.files[split_name] = path
                if split_name == "train":
                    prepared.train = kept
                else:
                    prepared.validation = kept
        prepared.report.kept = len(prepared.train) + len(prepared.validation)
        prepared.train_tokens = sum(ds.record_tokens(r) for r in prepared.train)
        return prepared

    # -- lifecycle -------------------------------------------------------
    def estimate_cost(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> CostEstimate | None:
        return None

    def describe_submission(
        self, cfg: ExperimentConfig, prepared: PreparedDataset
    ) -> dict[str, Any]:
        """What submit() would send; printed by --dry-run. Must not touch the network."""
        return {}

    @abstractmethod
    def submit(self, cfg: ExperimentConfig, prepared: PreparedDataset, job: JobRecord) -> JobRecord:
        """Upload data and create the job (or run the loop). Saves and returns the job."""

    @abstractmethod
    def refresh(self, job: JobRecord) -> JobRecord:
        """Fetch the provider state and update the job record."""

    @abstractmethod
    def cancel(self, job: JobRecord) -> JobRecord: ...

    def result(self, job: JobRecord) -> TrainedModel | None:
        return job.result

    def list_models(self) -> list[ModelInfo]:
        raise UnsupportedError(f"backend {self.name} cannot list models")
