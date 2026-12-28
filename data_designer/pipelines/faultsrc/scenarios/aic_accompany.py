"""S1 sixth batch: AIC bus error accompany filtering (design §3.5/§7.2/§8).

Six static diagnosis scenarios over one verified entry code on pinned
ascend/mind-cluster: 80C98009 AIC bus error (clusterd AicFaultCode /
device-plugin AicBusFaultCode) with six new source-anchored root types.
The data path is serial: ascend-device-plugin writes the DeviceInfo CM that
clusterd reads, and its HBM association queue is gated on a FaultDuration
customization for 80e01801 (fault_code.go:1015). Scenarios are authored under
two explicit configs: pass-through (default; clusterd decides) and
queuing-active (the exactly-5000ms boundary where device-plugin's strict <
and clusterd's inclusive <= split verdicts). Evidence texts are synthetic
reconstructions of the verified log formats, not production captures. Expert
review per design §3.1/§6.1 is required before real packaging.
"""

# Frozen scenario content lives in data/aic_accompany.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def aic_accompany_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("aic_accompany")

__all__ = ["aic_accompany_scenarios"]
