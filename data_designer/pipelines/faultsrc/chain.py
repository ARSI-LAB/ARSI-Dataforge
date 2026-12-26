"""Causal chain with an explicit clock model (design §2.1/§2.2).

``single_reference`` (S0): every evidence timestamp is normalized to one
reference clock, so cross-rank ordering is directly comparable.
``per_rank_skew`` (S1): evidence timestamps are local to the emitting rank;
``skew_by_rank`` records local-minus-reference offsets in milliseconds, and
any cross-rank comparison must subtract the emitting rank's skew first.
``ChainStep.timestamp_ms`` is always reference-clock milliseconds: the chain
is the generator's ground-truth causal model, not an observed log.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from data_designer.pipelines.faultsrc.error_sites import (
    AnchorRef,
    grade_for_anchor_kinds,
)


def _non_empty(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class Clock:
    mode: str = "single_reference"
    timezone: str = "UTC"
    skew_ms: int = 0
    skew_by_rank: tuple[tuple[str, int], ...] = ()

    def validate(self) -> "Clock":
        if self.mode not in ("single_reference", "per_rank_skew"):
            raise ValueError("clock.mode must be single_reference or per_rank_skew")
        if not _non_empty(self.timezone):
            raise ValueError("clock.timezone must be non-empty")
        if isinstance(self.skew_ms, bool) or not isinstance(self.skew_ms, int):
            raise ValueError("clock.skew_ms must be an integer")
        if self.mode == "single_reference":
            if self.skew_ms != 0:
                raise ValueError("single_reference clock requires skew_ms=0")
            if self.skew_by_rank:
                raise ValueError("single_reference clock requires an empty skew_by_rank")
        else:
            if self.skew_ms != 0:
                raise ValueError("per_rank_skew clock keeps skew_ms=0; offsets live in skew_by_rank")
            if not self.skew_by_rank:
                raise ValueError("per_rank_skew clock requires a non-empty skew_by_rank")
            seen: set[str] = set()
            for rank, offset in self.skew_by_rank:
                if not _non_empty(rank):
                    raise ValueError("skew_by_rank keys must be non-empty rank names")
                if rank in seen:
                    raise ValueError(f"duplicate skew_by_rank entry for {rank!r}")
                seen.add(rank)
                if isinstance(offset, bool) or not isinstance(offset, int):
                    raise ValueError("skew_by_rank offsets must be integers (ms)")
        return self

    @property
    def skew_ms_by_rank(self) -> dict[str, int]:
        return dict(self.skew_by_rank)


@dataclass(frozen=True)
class ChainStep:
    step: int
    node: str
    domain: str
    component: str
    evidence: AnchorRef
    rank: str = ""
    timestamp_ms: Optional[int] = None
    # Marks the step that reports an entry error code; such steps must carry
    # a verified source anchor (enforced by validate_scenario, design §6.1).
    entry_code: str = ""
    # Root-step-only declaration: the cause is an environmental event (process
    # exit, link down, app divergence) with no single source line; a doc
    # anchor is then acceptable instead of a source anchor.
    environmental_event: bool = False

    def validate(self) -> "ChainStep":
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step < 0:
            raise ValueError("chain step must be a non-negative integer")
        for name in ("node", "domain", "component"):
            if not _non_empty(getattr(self, name)):
                raise ValueError(f"ChainStep.{name} must be a non-empty string")
        if not isinstance(self.evidence, AnchorRef):
            raise ValueError(f"chain step {self.node!r} requires an AnchorRef")
        self.evidence.validate()
        if self.timestamp_ms is not None and (
            isinstance(self.timestamp_ms, bool) or not isinstance(self.timestamp_ms, int)
        ):
            raise ValueError("timestamp_ms must be an integer")
        if not isinstance(self.entry_code, str):
            raise ValueError("entry_code must be a string")
        if not isinstance(self.environmental_event, bool):
            raise ValueError("environmental_event must be a boolean")
        return self


@dataclass(frozen=True)
class CausalChain:
    steps: tuple[ChainStep, ...]
    clock: Clock = Clock()
    # The chain is ordered chronologically so an entry-code reporter can
    # precede the actual root cause. Existing scenarios default to step 0.
    root_step_index: int = 0

    def validate(self) -> "CausalChain":
        if not self.steps:
            raise ValueError("causal chain requires at least one step")
        self.clock.validate()
        if (
            isinstance(self.root_step_index, bool)
            or not isinstance(self.root_step_index, int)
            or not 0 <= self.root_step_index < len(self.steps)
        ):
            raise ValueError(
                "root_step_index must identify an existing chain step"
            )
        nodes: set[str] = set()
        previous_ts: Optional[int] = None
        for index, step in enumerate(self.steps):
            step.validate()
            if step.step != index:
                raise ValueError("chain steps must be contiguous and ordered from 0")
            if step.node in nodes:
                raise ValueError(f"duplicate chain node {step.node!r}")
            nodes.add(step.node)
            if step.environmental_event:
                if index != self.root_step_index:
                    raise ValueError(
                        "environmental_event may only be declared on the root step"
                    )
                if step.evidence.kind != "doc_anchor":
                    raise ValueError(
                        "environmental_event declaration requires a doc_anchor fallback"
                    )
            if step.timestamp_ms is not None:
                if previous_ts is not None and step.timestamp_ms < previous_ts:
                    raise ValueError("chain timestamps must be causally ordered")
                previous_ts = step.timestamp_ms
        return self

    @property
    def root_step(self) -> ChainStep:
        return self.steps[self.root_step_index]

    @property
    def grade(self) -> str:
        return grade_for_anchor_kinds([step.evidence.kind for step in self.steps])

    @property
    def root_node(self) -> str:
        return self.root_step.node


__all__ = ["CausalChain", "ChainStep", "Clock"]
