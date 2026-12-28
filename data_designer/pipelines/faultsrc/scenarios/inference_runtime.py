"""S1-B12: MindIE-LLM request and callback lifecycle scenarios."""

# Frozen scenario content lives in data/inference_runtime.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def inference_runtime_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("inference_runtime")

__all__ = ["inference_runtime_scenarios"]
