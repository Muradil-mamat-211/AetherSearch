from pathlib import Path
from typing import Any, Mapping

import yaml


RETRIEVER_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs/retriever_external.yaml"


def load_retriever_policy() -> dict[str, Any]:
    """Read the shared retriever settings without resolving unrelated RL assets."""
    with RETRIEVER_CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)["retriever"]


def validate_retriever_policy(settings: Mapping[str, Any]) -> None:
    canonical = load_retriever_policy()
    for key in ("mode", "fusion_method", "rrf_k", "bm25_top_n", "dense_top_n", "top_k"):
        if settings.get(key) != canonical[key]:
            raise ValueError(f"retriever.{key} must be {canonical[key]!r}")


def expected_retriever_health() -> dict[str, Any]:
    policy = load_retriever_policy()
    return {
        "fusion_method": policy["fusion_method"],
        "rrf_k": policy["rrf_k"],
        "bm25_topn": policy["bm25_top_n"],
        "dense_topn": policy["dense_top_n"],
        "topk": policy["top_k"],
    }
