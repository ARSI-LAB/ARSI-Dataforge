"""Versioned faultsrc release recipes.

A recipe captures the factories and frozen release inputs needed to reproduce a
dataset without embedding task counts, fingerprints, or digests in the CLI.
The full recipe loads the canonical initial catalog directly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import importlib
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenarios.initial_catalog import (
    initial_catalog,
    initial_spec,
)
from data_designer.pipelines.faultsrc.split import RootCoveragePolicy


DEFAULT_CLONE_ROOT = Path("/tmp/ascend-pins")

_CLONE_SUBDIRS = {
    "cann/hccl": "hccl",
    "cann/hcomm": "hcomm",
    "cann/runtime": "runtime",
    "cann/driver": "driver",
    "cann/ops-nn": "ops-nn",
    "Ascend/pytorch": "pytorch",
    "volcano-sh/volcano": "volcano",
    "MindIE-LLM": "mindie-llm",
    "MindSpeed-RL": "mindspeed-rl",
    "ascend-device-plugin": "mind-cluster",
    "ascend-docker-runtime": "mind-cluster",
    "ascend-for-volcano": "mind-cluster",
    "noded": "mind-cluster",
    "npu-exporter": "mind-cluster",
    "clusterd": "mind-cluster",
    "taskd": "mind-cluster",
    "ascend-operator": "mind-cluster",
}


def frozen_catalog() -> tuple[FaultScenario, ...]:
    """Return the complete initial faultsrc catalog."""
    return initial_catalog()


def _default_source_checkout_roots() -> dict[str, Path]:
    return {
        repo: DEFAULT_CLONE_ROOT / subdir
        for repo, subdir in _CLONE_SUBDIRS.items()
    }


@dataclass(frozen=True)
class ReleaseRecipe:
    """Validated inputs for one reproducible faultsrc release."""

    name: str
    catalog_factory: Callable[[], Sequence[FaultScenario]]
    spec_factory: Callable[[], ScenarioSpec]
    holdout_families: tuple[str, ...]
    ref_id: str
    version: int
    seed: int = 42
    root_coverage_policy: RootCoveragePolicy = field(
        default_factory=RootCoveragePolicy
    )
    release_mode: str = "final"
    source_checkout_roots: Mapping[str, str | Path] = field(default_factory=dict)
    strategies_module: str | None = None
    expert_evidence_path: str | Path | None = None
    expert_review: Mapping[str, Any] | None = None
    scoring: Mapping[str, Any] = field(
        default_factory=lambda: {"pass_score": 0.7}
    )
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("ReleaseRecipe schema_version must be 1")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ReleaseRecipe.name must be a non-empty string")
        if not callable(self.catalog_factory):
            raise ValueError("ReleaseRecipe.catalog_factory must be callable")
        if not callable(self.spec_factory):
            raise ValueError("ReleaseRecipe.spec_factory must be callable")
        if (
            not isinstance(self.holdout_families, tuple)
            or not self.holdout_families
            or any(not isinstance(family, str) or not family.strip() for family in self.holdout_families)
        ):
            raise ValueError(
                "ReleaseRecipe.holdout_families must be a non-empty tuple of strings"
            )
        if not isinstance(self.ref_id, str) or not self.ref_id.strip():
            raise ValueError("ReleaseRecipe.ref_id must be a non-empty string")
        if (
            not isinstance(self.version, int)
            or isinstance(self.version, bool)
            or self.version < 1
        ):
            raise ValueError("ReleaseRecipe.version must be a positive integer")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("ReleaseRecipe.seed must be an integer")
        if not isinstance(self.root_coverage_policy, RootCoveragePolicy):
            raise ValueError(
                "ReleaseRecipe.root_coverage_policy must be a RootCoveragePolicy"
            )
        if self.release_mode not in {"candidate", "final"}:
            raise ValueError(
                "ReleaseRecipe.release_mode must be 'candidate' or 'final'"
            )
        if not isinstance(self.source_checkout_roots, Mapping):
            raise ValueError(
                "ReleaseRecipe.source_checkout_roots must be a mapping"
            )
        for repo, path in self.source_checkout_roots.items():
            if not isinstance(repo, str) or not repo.strip():
                raise ValueError("source_checkout_roots keys must be non-empty strings")
            if not isinstance(path, (str, Path)):
                raise ValueError(
                    f"source_checkout_roots[{repo!r}] must be a string or Path"
                )
        if self.strategies_module is not None and (
            not isinstance(self.strategies_module, str)
            or len(self.strategies_module.split(":")) != 2
        ):
            raise ValueError(
                "ReleaseRecipe.strategies_module must be 'module:attr' or None"
            )
        if self.expert_evidence_path is not None and not isinstance(
            self.expert_evidence_path, (str, Path)
        ):
            raise ValueError(
                "ReleaseRecipe.expert_evidence_path must be a path or None"
            )
        if self.expert_review is not None and not isinstance(
            self.expert_review, Mapping
        ):
            raise ValueError("ReleaseRecipe.expert_review must be a mapping or None")
        if not isinstance(self.scoring, Mapping):
            raise ValueError("ReleaseRecipe.scoring must be a mapping")
        pass_score = self.scoring.get("pass_score")
        if (
            isinstance(pass_score, bool)
            or not isinstance(pass_score, (int, float))
            or not 0 <= float(pass_score) <= 1
        ):
            raise ValueError(
                "ReleaseRecipe.scoring.pass_score must be an explicit number in [0, 1]"
            )


_FULL_RECIPE = ReleaseRecipe(
    name="full",
    catalog_factory=initial_catalog,
    spec_factory=initial_spec,
    holdout_families=(
        "execution-sync",
        "inner-runtime",
        "inference-runtime",
        "train-infer-integration",
    ),
    ref_id="ascend-faultsrc",
    version=1,
    seed=42,
    root_coverage_policy=RootCoveragePolicy(
        critical_root_causes=(
            "host_memory_exhausted",
            "fault_persistent",
            "network_degradation",
            "slow_node",
        ),
        confusion_pairs=(
            ("host_memory_exhausted", "host_alloc_limit_misconfig"),
            ("retry_strategy_missing", "fault_persistent"),
            ("network_degradation", "link_unstable"),
            ("network_unreachable", "slow_node"),
        ),
    ),
    release_mode="final",
    source_checkout_roots=_default_source_checkout_roots(),
)

_CANDIDATE_RECIPE = replace(
    _FULL_RECIPE,
    name="full-candidate",
    release_mode="candidate",
)

BUILTIN_RECIPES: Mapping[str, ReleaseRecipe] = MappingProxyType(
    {
        "full": _FULL_RECIPE,
        "full-candidate": _CANDIDATE_RECIPE,
    }
)


def load_recipe(ref: str) -> ReleaseRecipe:
    """Load a builtin recipe or an imported ``module:attr`` recipe."""
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("recipe ref must be a non-empty string")
    if ref in BUILTIN_RECIPES:
        return BUILTIN_RECIPES[ref]

    parts = ref.split(":")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(
            "recipe ref must be a builtin name or 'module:attr', got "
            f"{ref!r}"
        )
    module_name, attribute = parts
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ValueError(f"cannot import recipe module {module_name!r}: {error}") from error
    try:
        recipe = getattr(module, attribute)
    except AttributeError as error:
        raise ValueError(
            f"recipe module {module_name!r} has no attribute {attribute!r}"
        ) from error
    if not isinstance(recipe, ReleaseRecipe):
        raise ValueError(
            f"{ref!r} must be a ReleaseRecipe, got {type(recipe).__name__}"
        )
    return recipe


__all__ = [
    "BUILTIN_RECIPES",
    "DEFAULT_CLONE_ROOT",
    "ReleaseRecipe",
    "frozen_catalog",
    "load_recipe",
]
