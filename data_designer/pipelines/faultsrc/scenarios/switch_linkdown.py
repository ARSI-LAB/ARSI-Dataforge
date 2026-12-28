"""S1 eighth batch: switch link-down TTL, relation and timeout lifecycle.

Five static diagnosis scenarios over the pinned clusterd switch link-down
entry code ``[0x08520003,na,L2,na]``. The L2 token is the switch-port plane
label, not a device FaultLevel. Evidence is a synthetic reconstruction of the
verified configmap, retry-cache and relation-processor formats; every cited
source site resolves against the pinned mind-cluster commit.
"""

# Frozen scenario content lives in data/switch_linkdown.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def switch_linkdown_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("switch_linkdown")

__all__ = ["switch_linkdown_scenarios"]
