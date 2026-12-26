"""S1 tenth batch: taskd recovery-flow state-machine scenarios.

The six tasks share one event signature, ``taskd.recovery.flow``. They are
kept in one batch because the diagnostic distinction is the owner transition
and terminal state, not a new entry-code vocabulary. Evidence is a synthetic
reconstruction of the pinned taskd source behavior.
"""

# Frozen scenario content lives in data/taskd_recovery.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def taskd_recovery_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("taskd_recovery")

__all__ = ["taskd_recovery_scenarios"]
