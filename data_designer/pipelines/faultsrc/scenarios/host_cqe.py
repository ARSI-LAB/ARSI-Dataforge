"""S1 ninth batch: Host CQE relation and timeout lifecycle.

Four static diagnosis scenarios over the pinned clusterd Host CQE entry code
``4C1F8608``. The scenarios separate a normal relation match, the A3 delayed
timeout-trigger path, an expired relation window, and the standalone default.
Evidence is a synthetic reconstruction of the pinned config and processor
formats; every source anchor resolves against the pinned repositories.
"""

# Frozen scenario content lives in data/host_cqe.json; the generic renderer is
# faultsrc.scenario_data. Data edits pass the same validators and quality gates.

from __future__ import annotations

from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc.scenario_data import load_family


def host_cqe_scenarios() -> tuple[FaultScenario, ...]:
    return load_family("host_cqe")

__all__ = ["host_cqe_scenarios"]
