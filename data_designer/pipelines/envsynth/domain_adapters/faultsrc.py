"""Domain adapter for source-anchored faultsrc scenarios (terminal profile)."""

from __future__ import annotations

from typing import Any, Mapping

from data_designer.pipelines.envsynth.domain_adapters.base import (
    register_domain_adapter,
)
from data_designer.pipelines.envsynth.domain_adapters.builtin import (
    TerminalDomainAdapter,
)
from data_designer.pipelines.envsynth.domains import faultsrc_profile as profile


class FaultsrcDomainAdapter(TerminalDomainAdapter):
    """Terminal-profile adapter for the faultsrc scenario family."""

    family = profile.FAMILY

    def supports(self, domain: Mapping[str, Any], draft: Mapping[str, Any]) -> bool:
        del draft
        return (
            domain.get("family") == self.family
            or domain.get("schemaVersion") == profile.DOMAIN_SCHEMA_VERSION
        )


register_domain_adapter(FaultsrcDomainAdapter(), replace=True)


__all__ = ["FaultsrcDomainAdapter"]
