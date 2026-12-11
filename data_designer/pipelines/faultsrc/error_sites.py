"""Error sites, anchor references and the frozen evidence-grade mapping (§2.2).

Anchor kind -> grade is a frozen rule: source/doc anchors support
``source-anchored``; parser anchors only ``parser-anchored``; log anchors only
``report-derived``/``log-replay``; expert anchors never stand alone. A chain's
grade is the weakest anchor grade among its nodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

ANCHOR_KINDS = (
    "source_anchor",
    "doc_anchor",
    "parser_anchor",
    "log_anchor",
    "expert_anchor",
)

_GRADE_BY_KIND = {
    "source_anchor": "source-anchored",
    "doc_anchor": "source-anchored",
    "parser_anchor": "parser-anchored",
    "log_anchor": "report-derived",
}

_GRADE_RANK = {"source-anchored": 2, "parser-anchored": 1, "report-derived": 0}


def _non_empty(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class AnchorRef:
    kind: str
    repo: str = ""
    file: str = ""
    line: Optional[int] = None
    function: str = ""
    ref: str = ""
    expected_text: str = ""
    expected_guard: str = ""

    def validate(self) -> "AnchorRef":
        if self.kind not in ANCHOR_KINDS:
            raise ValueError(f"anchor kind must be one of {ANCHOR_KINDS}")
        if not isinstance(self.expected_text, str):
            raise ValueError("source_anchor expected_text must be a string")
        if not isinstance(self.expected_guard, str):
            raise ValueError("source_anchor expected_guard must be a string")
        if self.kind == "source_anchor":
            if not _non_empty(self.repo) or not _non_empty(self.file):
                raise ValueError("source_anchor requires repo and file")
            has_line = isinstance(self.line, int) and not isinstance(self.line, bool)
            if not has_line and not _non_empty(self.function):
                raise ValueError("source_anchor requires line or function")
        elif self.kind == "parser_anchor":
            if not _non_empty(self.repo) or not (
                _non_empty(self.ref) or _non_empty(self.file)
            ):
                raise ValueError("parser_anchor requires repo and ref/file")
        elif not _non_empty(self.ref):
            raise ValueError(f"{self.kind} requires a non-empty ref")
        return self


def grade_for_anchor_kinds(kinds: Sequence[str]) -> str:
    """Weakest-link evidence grade for a set of anchor kinds (frozen rule)."""
    if not kinds:
        raise ValueError("at least one anchor kind is required")
    grades = []
    for kind in kinds:
        if kind not in ANCHOR_KINDS:
            raise ValueError(f"anchor kind must be one of {ANCHOR_KINDS}")
        grade = _GRADE_BY_KIND.get(kind)
        if grade is not None:
            grades.append(grade)
    if not grades:
        raise ValueError("expert_anchor cannot stand alone as evidence")
    return min(grades, key=lambda grade: _GRADE_RANK[grade])


@dataclass(frozen=True)
class ErrorSite:
    code: str
    message_template: str
    domain: str
    anchor: AnchorRef
    file: str = ""
    line: Optional[int] = None
    function: str = ""
    conditions: str = ""
    docs_ref: str = ""

    def validate(self) -> "ErrorSite":
        for name in ("code", "message_template", "domain"):
            if not _non_empty(getattr(self, name)):
                raise ValueError(f"ErrorSite.{name} must be a non-empty string")
        if not isinstance(self.anchor, AnchorRef):
            raise ValueError("ErrorSite.anchor must be an AnchorRef")
        self.anchor.validate()
        return self


__all__ = ["ANCHOR_KINDS", "AnchorRef", "ErrorSite", "grade_for_anchor_kinds"]
