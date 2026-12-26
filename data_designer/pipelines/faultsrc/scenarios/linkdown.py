"""S1 seventh batch: device link-down 81078603 retry lifecycle (design §3.5/§7.2/§8).

Six static diagnosis scenarios over one verified entry code on pinned
ascend/mind-cluster: 81078603 device link-down (clusterd LinkDownFaultCode /
device-plugin LinkDownFaultCode) with six new source-anchored root types.
81078603 is a NotHandleFault code by default (build/faultCode.json), so the
retry plane skips it (retry_fault_processor.go:470-472); a legal FaultDuration
customization with FaultHandling RestartRequest escalates the PER-CODE level
after FaultTimeout and resets FaultTime to the escalation moment
(fault_code.go:1662-1667). Scenarios are authored under two explicit configs:
D (empty FaultDuration customization, NotHandleFault) and C (FaultDuration
escalation to RestartRequest). The factory build/faultCustomization.json
ships a legal 81078603 entry (FaultTimeout 20, RecoverTimeout 60,
FaultHandling PreSeparateNPU), so config D is a configmap override that
empties the list, not the factory default.
Evidence texts are synthetic reconstructions of the verified log formats, not
production captures. Expert review per design §3.1/§6.1 is required before
real packaging.
"""

# Frozen scenario content lives in data/linkdown.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def linkdown_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("linkdown")

__all__ = ["linkdown_scenarios"]
