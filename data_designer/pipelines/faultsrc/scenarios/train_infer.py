"""S1-B13: MindSpeed-RL train/inference integration scenarios."""

# Frozen scenario content lives in data/train_infer.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def train_infer_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("train_infer")

__all__ = ["train_infer_scenarios"]
