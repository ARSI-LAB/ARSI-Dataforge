"""The legacy Ascend fault adapter is retired."""

from __future__ import annotations

import importlib.util

import pytest

from data_designer.pipelines.envsynth import domain_adapters
from data_designer.pipelines.envsynth.domain_adapters import DomainAdapterError


LEGACY_MODULE = "data_designer.pipelines.envsynth.domain_adapters.ascend_fault"
LEGACY_EXPORT = "AscendFaultDiagnosisDomainAdapter"


def test_legacy_ascend_fault_adapter_module_is_absent():
    assert importlib.util.find_spec(LEGACY_MODULE) is None


def test_legacy_ascend_fault_adapter_is_not_exported_or_registered():
    assert LEGACY_EXPORT not in domain_adapters.__all__
    with pytest.raises(AttributeError):
        getattr(domain_adapters, LEGACY_EXPORT)
    with pytest.raises(DomainAdapterError):
        domain_adapters.resolve_domain_adapter(
            {"family": "ascend-fault-diagnosis"},
            {},
        )
