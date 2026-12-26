"""S1 eleventh batch: ascend-operator ranktable control-plane branches.

All six scenarios share ``ascend-operator.ranktable.control``. The retained
evidence reconstructs the first failed stage in the Reconcile/ranktable
pipeline pinned at mind-cluster 97641a55.
"""

# Frozen scenario content lives in data/ranktable_control.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def ranktable_control_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("ranktable_control")

__all__ = ["ranktable_control_scenarios"]
