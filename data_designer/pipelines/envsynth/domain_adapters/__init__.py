"""Public domain-adapter API with lazy adapter registration."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Mapping, Optional, Sequence

from data_designer.pipelines.envsynth.domain_adapters.base import (
    DomainAdapter,
    DomainAdapterError,
    adapt_environment as _adapt_environment,
    register_domain_adapter,
    resolve_domain_adapter as _resolve_domain_adapter,
    unregister_domain_adapter,
)
from data_designer.pipelines.envsynth.environment_model import EnvironmentModel


_ACTIVE_ADAPTER_MODULES = (".builtin", ".faultsrc")
_ACTIVE_ADAPTERS_LOADED = False

_LAZY_EXPORTS = {
    "FaultsrcDomainAdapter": ".faultsrc",
    "PowerTicketDomainAdapter": ".builtin",
    "TerminalDomainAdapter": ".builtin",
}


def _load_active_adapters() -> None:
    """Register shipped non-deprecated adapters on first domain resolution."""
    global _ACTIVE_ADAPTERS_LOADED
    if _ACTIVE_ADAPTERS_LOADED:
        return
    for module_name in _ACTIVE_ADAPTER_MODULES:
        import_module(module_name, __package__)
    _ACTIVE_ADAPTERS_LOADED = True


def resolve_domain_adapter(
    domain: Mapping[str, Any], draft: Mapping[str, Any]
) -> DomainAdapter:
    try:
        return _resolve_domain_adapter(domain, draft)
    except DomainAdapterError:
        _load_active_adapters()
        return _resolve_domain_adapter(domain, draft)


def adapt_environment(
    domain: Mapping[str, Any],
    draft: Mapping[str, Any],
    *,
    grounding_chunks: Sequence[Mapping[str, Any]] = (),
    adapter: Optional[DomainAdapter] = None,
) -> EnvironmentModel:
    selected = adapter or resolve_domain_adapter(domain, draft)
    return _adapt_environment(
        domain,
        draft,
        grounding_chunks=grounding_chunks,
        adapter=selected,
    )


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_name, __package__), name)


__all__ = [
    "DomainAdapter",
    "DomainAdapterError",
    "FaultsrcDomainAdapter",
    "PowerTicketDomainAdapter",
    "TerminalDomainAdapter",
    "adapt_environment",
    "register_domain_adapter",
    "resolve_domain_adapter",
    "unregister_domain_adapter",
]
