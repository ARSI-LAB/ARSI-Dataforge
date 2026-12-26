"""S1 third batch: fault-recovery scenarios (design §3.5/§7.2/§8).

Six static diagnosis scenarios over one verified clusterd entry code on pinned
ascend/mind-cluster: 8C1F8608 device CQE fault (DevCqeFaultCode) with six new
source-anchored root types covering the two faces of process-recovery failure.
Recovery never armed: process-recover-enable label off, high-availability
switch off past its timeout, mindio import missing. Recovery started but fell
back: ranktable annotation false, device fault persisting past the retry
budget, taskd agent connection lost so no strategy is reported. Evidence texts
are synthetic reconstructions of the verified log formats, not production
captures. Expert review per design §3.1/§6.1 is required before real packaging.
"""

# Frozen scenario content lives in data/fault_recovery.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def fault_recovery_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("fault_recovery")

__all__ = ["fault_recovery_scenarios"]
