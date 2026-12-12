"""Training backends. ``get(name)`` returns a configured instance."""

from __future__ import annotations

from typing import Any

from lmdistill.backends.base import Capabilities, ModelInfo, PreparedDataset, TrainingBackend
from lmdistill.backends.bedrock import BedrockBackend
from lmdistill.backends.openai_ft import AzureOpenAIBackend, NebiusBackend, OpenAIFineTuningBackend
from lmdistill.backends.tinker import FireworksBackend, TinkerBackend
from lmdistill.backends.together import TogetherBackend
from lmdistill.backends.vertex import VertexBackend
from lmdistill.errors import ConfigError

REGISTRY: dict[str, type[TrainingBackend]] = {
    cls.name: cls
    for cls in (
        TinkerBackend,
        FireworksBackend,
        OpenAIFineTuningBackend,
        TogetherBackend,
        BedrockBackend,
        VertexBackend,
        AzureOpenAIBackend,
        NebiusBackend,
    )
}


def get(name: str, **kwargs: Any) -> TrainingBackend:
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ConfigError(f"unknown backend {name!r}; choose from {', '.join(REGISTRY)}") from None
    return cls(**kwargs)


__all__ = [
    "REGISTRY",
    "Capabilities",
    "ModelInfo",
    "PreparedDataset",
    "TrainingBackend",
    "get",
]
