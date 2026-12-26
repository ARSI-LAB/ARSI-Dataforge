"""S0 authored scenario catalog (design §3.5/§7.1/§7.2).

19 static diagnosis scenarios across the five S0 families, built on four
verified entry error codes (EI0006/EI0002/EI0015/EI0014), each with >=3 base
scenarios and >=2 semantically distinct hidden root causes. Every chain
anchor comes from the verified anchor catalog in ``ascend.py`` (pinned
commits, 2026-11-25); evidence texts are synthetic reconstructions of the
verified log formats, not production captures. Human review per design
§3.1/§6.1 is still required before real packaging.
"""

# Frozen scenario content lives in data/hccl_catalog.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def build_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("hccl_catalog")

__all__ = ["build_scenarios"]
