"""S1 fifth batch: HCCL retry denial/reinject scenarios (design §3.5/§7.2/§8).

Six static diagnosis scenarios over one verified clusterd entry code on pinned
ascend/mind-cluster: 8C1F860B HCCL retry fault (HcclRetryFaultCode) with six new
source-anchored root types covering the two faces of HCCL step-retry failure.
Step retry denied -> normal-fault handling: recover never reported, recover
window expired, retry annotation missing. Retry-processor filter/reinject
lifecycle: grace reinject upgraded to RestartBusiness, recover report TTL
expired, link-down accompaniment. Evidence texts are synthetic reconstructions
of the verified log formats, not production captures. Expert review per design
§3.1/§6.1 is required before real packaging.
"""

# Frozen scenario content lives in data/hccl_retry.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def hccl_retry_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("hccl_retry")

__all__ = ["hccl_retry_scenarios"]
