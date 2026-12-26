"""S1 second batch: device-link scenarios (design §3.5/§7.2/§8).

Six static diagnosis scenarios over two verified driver entry codes on pinned
cann/driver: EL0020 device occupied by multiple containers (device-share not
enabled vs an exited master's stale orphan) and EL0018 HDC host-memory
allocation failure (general host exhaustion, HDC buffer leak, huge-page
exhaustion). Evidence texts are synthetic reconstructions of the verified log
formats (HDC memory statistics are compiled under HDC_DFX), not production
captures. Expert review per design §3.1/§6.1 is required before real packaging.

The EL0020 family has exactly two root types, so its competing tuple lists both
(including gold). This is a documented exception: the public goal carries no
candidate list and a concluded gold submission has empty competing_causes, so
there is no leak path.
"""

# Frozen scenario content lives in data/device_link.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def device_link_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("device_link")

__all__ = ["device_link_scenarios"]
