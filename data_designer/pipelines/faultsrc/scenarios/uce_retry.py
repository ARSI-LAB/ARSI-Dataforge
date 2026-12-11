"""S1 fourth batch: UCE retry demotion/failure scenarios (design §3.5/§7.2/§8).

Six static diagnosis scenarios over one verified clusterd entry code on pinned
ascend/mind-cluster: 80E01801 UCE fault (UceFaultCode) with six new
source-anchored root types covering the two faces of process-retry failure.
Retry demoted to normal-fault handling: retry strategy missing, platform
retry-strategy mismatch, mixed retry fault types. Retry path taken then failed:
platform result-fault timeout, platform merged a normal fault, stale platform
confirm-fault annotation. Evidence texts are synthetic reconstructions of the
verified log formats, not production captures. Expert review per design
§3.1/§6.1 is required before real packaging.
"""

# Frozen scenario content lives in data/uce_retry.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def uce_retry_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("uce_retry")

__all__ = ["uce_retry_scenarios"]
