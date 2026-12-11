"""Versioned faultsrc release recipes.

A recipe captures the factories and frozen release inputs needed to reproduce a
dataset without embedding task counts, fingerprints, or digests in the CLI.

Honest boundary: the stage gates in :mod:`release` currently recognize only the
S0/S1/S2 ID prefixes. A genuinely new stage requires extending ``release.py``
and the catalog stage classifier; that is future work outside this recipe
protocol.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import importlib
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import all_s1_scenarios
from data_designer.pipelines.faultsrc.scenarios.operator_manifest import (
    all_s2_scenarios,
    make_s2_combined_spec,
)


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


def _build_s2_catalog() -> tuple[FaultScenario, ...]:
    return (
        tuple(build_scenarios())
        + all_s1_scenarios()
        + all_s2_scenarios()
    )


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
    release_mode: str = "final"
    source_checkout_roots: Mapping[str, str | Path] = field(default_factory=dict)
    strategies_module: str | None = None
    expert_evidence_path: str | Path | None = None
    expert_review: Mapping[str, Any] | None = None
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


_S2_RECIPE = ReleaseRecipe(
    name="full",
    catalog_factory=_build_s2_catalog,
    spec_factory=make_s2_combined_spec,
    holdout_families=(
        "execution-sync",
        "inner-runtime",
        "inference-runtime",
        "train-infer-integration",
    ),
    ref_id="ascend-faultsrc",
    version=1,
    seed=42,
    release_mode="final",
    source_checkout_roots=_default_source_checkout_roots(),
)

BUILTIN_RECIPES: Mapping[str, ReleaseRecipe] = MappingProxyType(
    {"full": _S2_RECIPE}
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
    "load_recipe",
]
