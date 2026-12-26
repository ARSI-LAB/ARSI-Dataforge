"""Resolve source-pin checkouts from the test environment.

Tests must not assume a machine-local checkout directory. The harness supplies
one of the documented environment variables at run time; an unset value means
the live-clone assertions cannot run and should be skipped explicitly.
"""

from __future__ import annotations

import os
from pathlib import Path


_PIN_ROOT_ENV_NAMES = (
    "FAULTSRC_PIN_ROOT",
    "FAULTSRC_PINNED_CLONE_ROOT",
    "FAULTSRC_SOURCE_PIN_ROOT",
)


class _MissingPinRoot:
    """False-y filesystem stand-in when no source-pin root is configured."""

    def __bool__(self) -> bool:
        return False

    def is_dir(self) -> bool:
        return False

    def exists(self) -> bool:
        return False

    def __truediv__(self, _name: str) -> "_MissingPinRoot":
        return self

    def __str__(self) -> str:
        return "<source-pin root not configured>"

    __repr__ = __str__


_MISSING_PIN_ROOT = _MissingPinRoot()


def configured_pin_root() -> Path | _MissingPinRoot:
    for name in _PIN_ROOT_ENV_NAMES:
        value = os.environ.get(name, "").strip()
        if value:
            return Path(value).expanduser()
    return _MISSING_PIN_ROOT


def pinned_repo(name: str) -> Path | _MissingPinRoot:
    root = configured_pin_root()
    return root / name
