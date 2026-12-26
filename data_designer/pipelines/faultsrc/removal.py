"""Root-cause removal operator boundary checks (design §3.3).

Removal deletes the root cause's expression and direct evidence while keeping
the fault state it produced. ``retained ∪ absence`` must stay sufficient for a
reference strategy, and removed artifacts must not overlap retained clues.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from data_designer.pipelines.faultsrc.chain import CausalChain


def _non_empty(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class RetainedClue:
    id: str
    kind: str
    target: str
    expected: str

    def validate(self) -> "RetainedClue":
        for name in ("id", "kind", "target", "expected"):
            if not _non_empty(getattr(self, name)):
                raise ValueError(f"RetainedClue.{name} must be a non-empty string")
        return self


@dataclass(frozen=True)
class RemovalSpec:
    removed_nodes: tuple[str, ...]
    removed_artifacts: tuple[str, ...]
    retained_clues: tuple[RetainedClue, ...]
    absence_signals: tuple[str, ...]
    # Preserved text of each removed artifact (sealed; never public). Required
    # for the root_reinsertion counterfactual fixture (§3.8); when absent the
    # fixture stays explicitly unexecuted and the grade stays fail-closed.
    removed_content: Mapping[str, str] = field(default_factory=dict)

    def validate(self, chain: CausalChain) -> "RemovalSpec":
        chain.validate()
        nodes = {step.node for step in chain.steps}
        if not self.removed_nodes:
            raise ValueError("removal must delete at least the root node")
        for node in self.removed_nodes:
            if node not in nodes:
                raise ValueError(f"removed node {node!r} is not in the chain")
        if chain.root_node not in self.removed_nodes:
            raise ValueError("removal must include the root cause node")
        for clue in self.retained_clues:
            clue.validate()
        for signal in self.absence_signals:
            if not _non_empty(signal):
                raise ValueError("absence_signals entries must be non-empty")
        if not self.retained_clues and not self.absence_signals:
            raise ValueError("retained clues and absence signals cannot both be empty")
        clue_ids = {clue.id for clue in self.retained_clues}
        overlap = clue_ids & set(self.removed_artifacts)
        if overlap:
            raise ValueError(f"removed artifacts overlap retained clues: {sorted(overlap)}")
        removed = set(self.removed_artifacts)
        for name, text in self.removed_content.items():
            if name not in removed:
                raise ValueError(
                    f"removed_content key {name!r} is outside the removal boundary"
                )
            if not _non_empty(text):
                raise ValueError(
                    f"removed_content[{name!r}] must be non-empty preserved text"
                )
        return self


__all__ = ["RemovalSpec", "RetainedClue"]
