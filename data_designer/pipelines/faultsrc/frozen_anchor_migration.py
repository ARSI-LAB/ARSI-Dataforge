"""Freeze meaningful source-anchor proofs from immutable Git objects.

This is an offline authoring utility. It reads scenario coordinates only and
derives ``expected_text``/``expected_guard`` from the exact pinned object named
by ``pins.json``. The package build does not run this derivation or treat it as
proof; tests independently resolve the committed proof against the same pin.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import os
import shutil
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data_designer.pipelines.faultsrc.error_sites import (
    AnchorRef,
    classify_anchor_proof,
    is_declaration_or_signature,
    is_mechanism_proof,
    source_symbol_plane,
    statement_span_for_line,
)
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import resolve_source_anchor


_PIN_ROOT_ENV = "FAULTSRC_PIN_ROOT"
_REQUIRE_PROOFS_ENV = "FAULTSRC_REQUIRE_SOURCE_PIN_PROOFS"

CHECKOUT_DIRS: Mapping[str, str] = {
    "Ascend/pytorch": "pytorch",
    "MindIE-LLM": "mindie-llm",
    "MindSpeed-RL": "mindspeed-rl",
    "ascend-device-plugin": "mind-cluster",
    "ascend-docker-runtime": "mind-cluster",
    "ascend-for-volcano": "mind-cluster",
    "ascend-operator": "mind-cluster",
    "cann/driver": "driver",
    "cann/hccl": "hccl",
    "cann/hcomm": "hcomm",
    "cann/ops-nn": "ops-nn",
    "cann/runtime": "runtime",
    "clusterd": "mind-cluster",
    "noded": "mind-cluster",
    "npu-exporter": "mind-cluster",
    "taskd": "mind-cluster",
    "volcano-sh/volcano": "volcano",
}

_COMMIT_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
_ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,}[A-Z0-9_-]*\d+[A-Z0-9_-]*\b")
_CONTROL_PREFIXES = (
    "if ",
    "if(",
    "else if",
    "elif ",
    "for ",
    "for(",
    "while ",
    "while(",
    "switch ",
    "switch(",
    "case ",
    "return",
    "raise ",
    "throw ",
    "assert ",
    "goto ",
    "catch ",
    "with ",
)
_DIAGNOSTIC_TOKENS = (
    "error",
    "fail",
    "fault",
    "timeout",
    "exception",
    "recover",
    "retry",
    "status",
    "log",
    "report",
    "rpt_",
)


@dataclasses.dataclass(frozen=True)
class FrozenAnchorProof:
    expected_text: str
    expected_guard: str = ""


@dataclasses.dataclass(frozen=True)
class AnchorMigrationFailure:
    scenario_id: str
    step: int | None
    repo: str
    file: str
    line: int | None
    reason: str

    def as_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class AnchorMigrationReport:
    files_scanned: int
    anchors_scanned: int
    anchors_migrated: int
    anchors_already_mechanism: int
    updated_files: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        payload = dataclasses.asdict(self)
        payload["updated_files"] = list(self.updated_files)
        return payload


class UnprovableAnchorError(ValueError):
    """Raised when a coordinate has no meaningful executable proof nearby."""


class AnchorMigrationError(ValueError):
    """Raised after all failures are collected; no scenario file is written."""

    def __init__(self, failures: Sequence[AnchorMigrationFailure]):
        self.failures = tuple(failures)
        details = "; ".join(
            f"{failure.scenario_id}:{failure.repo}:{failure.file}:"
            f"{failure.line} ({failure.reason})"
            for failure in self.failures
        )
        super().__init__(f"{len(self.failures)} source anchor(s) are unprovable: {details}")


def _clean_relative_path(path: str, *, repo: str) -> str:
    if (
        not isinstance(path, str)
        or not path
        or path.startswith("/")
        or ".." in Path(path).parts
    ):
        raise UnprovableAnchorError(
            f"{repo}: source anchor path is invalid: {path!r}"
        )
    return path


def _read_pinned_blob(
    repo_root: Path,
    repo: str,
    commit: str,
    path: str,
) -> str:
    if not _COMMIT_RE.fullmatch(commit):
        raise UnprovableAnchorError(
            f"{repo}: pinned commit must be a lowercase Git object id"
        )
    clean_path = _clean_relative_path(path, repo=repo)
    try:
        result = subprocess.run(
            [shutil.which("git") or "git", "-C", str(repo_root), "show", f"{commit}:{clean_path}"],
            capture_output=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise UnprovableAnchorError(
            f"{repo}: pinned object read failed for {commit}:{path}: {error}"
        ) from error
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise UnprovableAnchorError(
            f"{repo}: pinned object is missing for {commit}:{path}: {detail}"
        )
    try:
        return result.stdout.decode("utf-8")
    except UnicodeDecodeError as error:
        raise UnprovableAnchorError(
            f"{repo}: pinned source is not valid UTF-8: {path}"
        ) from error


def _python_parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    return {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }


def _python_class_scope(
    node: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
) -> tuple[str, ...]:
    classes: list[str] = []
    parent = parents.get(node)
    while parent is not None:
        if isinstance(parent, ast.ClassDef):
            classes.append(parent.name)
        parent = parents.get(parent)
    return tuple(reversed(classes))


def _assert_python_coordinate(
    anchor: AnchorRef,
    source: str,
    bare: str,
) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        raise UnprovableAnchorError(
            f"{anchor.repo}: pinned Python source is invalid: {anchor.file}"
        ) from error
    parents = _python_parents(tree)
    expected_classes = tuple(
        part.strip()
        for part in re.split(r"::|\.", anchor.function)
        if part.strip()
    )[:-1]
    function_matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == bare
    ]
    symbol_matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Name) and target.id == bare
            for target in (
                node.targets
                if isinstance(node, ast.Assign)
                else (node.target,)
            )
        )
    ]
    matches = [*function_matches, *symbol_matches]
    line_matches = [
        node
        for node in matches
        if node.lineno <= (anchor.line or 0) <= (node.end_lineno or node.lineno)
    ]
    if not line_matches:
        raise UnprovableAnchorError(
            f"{anchor.repo}: anchor line {anchor.line} is outside "
            f"{anchor.function!r} in {anchor.file}"
        )
    if expected_classes and not any(
        _python_class_scope(node, parents) == expected_classes
        for node in line_matches
    ):
        raise UnprovableAnchorError(
            f"{anchor.repo}: anchor function {anchor.function!r} is outside "
            f"class scope {'.'.join(expected_classes)!r} in {anchor.file}"
        )


def _assert_anchor_coordinate(anchor: AnchorRef, source: str, lines: list[str]) -> None:
    if not anchor.function:
        return
    parts = [
        part.strip()
        for part in re.split(r"::|\.", anchor.function)
        if part.strip()
    ]
    if not parts:
        return
    bare = parts[-1]
    if Path(anchor.file).suffix == ".py":
        _assert_python_coordinate(anchor, source, bare)
        return
    visible_lines = source_symbol_plane(
        source,
        suffix=Path(anchor.file).suffix,
    ).splitlines()
    prefix = "\n".join(visible_lines[: (anchor.line or 0) + 3])
    if bare not in prefix:
        raise UnprovableAnchorError(
            f"{anchor.repo}: anchor function {anchor.function!r} is not "
            f"visible near {anchor.file}:{anchor.line}"
        )


def _code_for_classification(line: str, suffix: str) -> str:
    stripped = line.strip()
    if not stripped:
        return ""
    if stripped.startswith(("//", "/*", "*/")):
        return ""
    if stripped in {"*", "*/"}:
        return ""
    if suffix in {".py", ".sh"} and stripped.startswith("#"):
        return ""
    if suffix == ".py" and stripped.startswith("#"):
        return ""
    return stripped


def _is_declaration_only(code: str) -> bool:
    return is_declaration_or_signature(code, "source")


def _is_meaningful(code: str, suffix: str) -> bool:
    if not code or _is_declaration_only(code):
        return False
    return is_mechanism_proof(code, f"source{suffix}")


def _candidate_score(code: str, distance: int) -> int:
    lowered = code.lower()
    score = max(0, 4 - distance)
    if lowered.startswith(_CONTROL_PREFIXES):
        score += 8
    if any(token in lowered for token in _DIAGNOSTIC_TOKENS):
        score += 4
    if _ERROR_CODE_RE.search(code):
        score += 3
    if re.search(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(", code):
        score += 2
    if any(operator in code for operator in ("==", "!=", ">=", "<=", "=", ">", "<")):
        score += 1
    if '"' in code or "'" in code:
        score += 1
    return score


def _select_statement(
    lines: list[str],
    anchor_line: int,
    suffix: str,
) -> tuple[int, str]:
    coordinate_code = _code_for_classification(lines[anchor_line - 1], suffix)
    if coordinate_code and is_declaration_or_signature(
        coordinate_code, f"source{suffix}"
    ):
        raise UnprovableAnchorError(
            f"anchor line {anchor_line} is a declaration/signature, not a "
            "meaningful executable statement; move the coordinate to mechanism "
            "source instead of relabeling it"
        )
    try:
        span = statement_span_for_line("\n".join(lines), anchor_line)
    except ValueError as error:
        raise UnprovableAnchorError(
            f"anchor line {anchor_line} has no complete executable statement: "
            f"{error}"
        ) from error
    if not _is_meaningful(span.text, suffix):
        raise UnprovableAnchorError(
            f"anchor line {anchor_line} resolves to a declaration, comment, or "
            "non-meaningful statement"
        )
    return span.start_line, span.text


def _is_descendant_via_body(
    child: ast.AST,
    ancestor: ast.If,
    parents: Mapping[ast.AST, ast.AST],
) -> bool:
    node: ast.AST | None = child
    while node is not None and node is not ancestor:
        parent = parents.get(node)
        if parent is ancestor:
            return node in ancestor.body
        node = parent
    return False


def _python_guard_for_anchor(source: str, anchor_line: int) -> str:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ""
    parents = _python_parents(tree)
    statements = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.stmt)
        and node.lineno <= anchor_line <= (node.end_lineno or node.lineno)
    ]
    for statement in statements:
        child: ast.AST = statement
        parent = parents.get(child)
        while parent is not None:
            if isinstance(parent, ast.If) and _is_descendant_via_body(
                child, parent, parents
            ):
                header_line = parent.lineno
                header_end = parent.body[0].lineno
                if header_end - header_line == 1:
                    guard = source.splitlines()[header_line - 1].strip()
                    if (
                        guard.startswith("if ")
                        and guard.endswith(":")
                        and "\n" not in guard
                    ):
                        try:
                            ast.parse(f"{guard}\n    pass\n")
                        except SyntaxError:
                            return ""
                        return guard
                return ""
            child = parent
            parent = parents.get(child)
    return ""


def derive_frozen_anchor_proof(
    anchor: AnchorRef,
    repo_root: str | Path,
    *,
    commit: str,
) -> FrozenAnchorProof:
    """Derive one proof from coordinates and pinned object bytes only."""
    if anchor.kind != "source_anchor":
        raise ValueError("derive_frozen_anchor_proof requires a source_anchor")
    if not isinstance(anchor.line, int) or isinstance(anchor.line, bool):
        raise UnprovableAnchorError(
            f"{anchor.repo}: source anchor requires an integer line"
        )
    source = _read_pinned_blob(
        Path(repo_root),
        anchor.repo,
        commit,
        anchor.file,
    )
    lines = source.splitlines()
    if not 1 <= anchor.line <= len(lines):
        raise UnprovableAnchorError(
            f"{anchor.repo}: anchor line {anchor.line} is out of range for "
            f"{anchor.file} ({len(lines)} lines)"
        )
    _assert_anchor_coordinate(anchor, source, lines)
    try:
        _, expected_text = _select_statement(
            lines,
            anchor.line,
            Path(anchor.file).suffix,
        )
    except UnprovableAnchorError as error:
        raise UnprovableAnchorError(
            f"{anchor.repo}:{anchor.file}: {error}"
        ) from error
    expected_guard = (
        _python_guard_for_anchor(source, anchor.line)
        if Path(anchor.file).suffix == ".py"
        else ""
    )
    return FrozenAnchorProof(
        expected_text=expected_text,
        expected_guard=expected_guard,
    )


def resolve_pin_root(
    pin_root: str | Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the explicit source-pin checkout root.

    There is deliberately no personal-directory default. Automation must pass
    ``pin_root``/``--pin-root`` or set ``FAULTSRC_PIN_ROOT``. Formal validation
    additionally sets ``FAULTSRC_REQUIRE_SOURCE_PIN_PROOFS=1`` so a missing root
    fails instead of being reported as a skipped proof run.
    """
    values = environ if environ is not None else os.environ
    if pin_root is not None and str(pin_root).strip():
        return Path(pin_root).expanduser()
    configured = values.get(_PIN_ROOT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    require = values.get(_REQUIRE_PROOFS_ENV, "").strip()
    if require == "1":
        raise ValueError(
            f"{_REQUIRE_PROOFS_ENV}=1 requires an explicit {_PIN_ROOT_ENV}"
        )
    raise ValueError(
        f"{_PIN_ROOT_ENV} is required for source-pin proof validation"
    )


def _scenario_paths(data_dir: Path) -> list[Path]:
    paths = [
        path
        for path in sorted(data_dir.glob("*.json"))
        if path.name != "pins.json"
    ]
    initial_dir = data_dir / "initial"
    if initial_dir.is_dir():
        paths.extend(sorted(initial_dir.glob("*.json")))
    return paths


def _anchor_ref(payload: Mapping[str, Any]) -> AnchorRef:
    return AnchorRef(**dict(payload))


def _iter_source_anchor_payloads(
    payload: Any,
    *,
    path: Path,
) -> Iterable[tuple[str, int | None, dict[str, Any]]]:
    if not isinstance(payload, list):
        return
    for scenario in payload:
        if not isinstance(scenario, dict):
            continue
        scenario_id = str(scenario.get("scenario_id", path.stem))
        chain = scenario.get("chain")
        if not isinstance(chain, dict):
            continue
        steps = chain.get("steps")
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict):
                continue
            evidence = step.get("evidence")
            if not isinstance(evidence, dict) or evidence.get("kind") != "source_anchor":
                continue
            step_number = step.get("step")
            yield (
                scenario_id,
                step_number if isinstance(step_number, int) else None,
                evidence,
            )


def _atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def migrate_frozen_anchor_proofs(
    *,
    data_dir: str | Path,
    pin_root: str | Path,
    repair_invalid: bool = False,
) -> AnchorMigrationReport:
    """Fill source-anchor proofs transactionally from pinned Git objects.

    Existing mechanism proofs are preserved by default. ``repair_invalid``
    explicitly re-derives proofs that are coordinate-only or no longer resolve
    against the pin while keeping the authored coordinate unchanged.
    """
    root = Path(data_dir)
    pins = load_pin_entries(root / "pins.json")
    paths = _scenario_paths(root)
    pending: list[tuple[Path, Any]] = []
    failures: list[AnchorMigrationFailure] = []
    anchors_scanned = 0
    anchors_migrated = 0
    already_mechanism = 0
    cache: dict[tuple[str, str, int, str, str], FrozenAnchorProof] = {}

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        changed = False
        for scenario_id, step_number, evidence_payload in _iter_source_anchor_payloads(
            payload,
            path=path,
        ):
            anchors_scanned += 1
            anchor = _anchor_ref(evidence_payload)
            if anchor.expected_text.strip() or anchor.expected_guard.strip():
                proof_class = classify_anchor_proof(anchor)
                if proof_class == "mechanism":
                    if not repair_invalid:
                        already_mechanism += 1
                        continue
                    try:
                        pin = pins[anchor.repo]["commit"]
                        checkout_name = CHECKOUT_DIRS[anchor.repo]
                        resolve_source_anchor(
                            anchor,
                            Path(pin_root) / checkout_name,
                            commit=pin,
                        )
                    except (KeyError, ValueError):
                        pass
                    else:
                        already_mechanism += 1
                        continue
                elif not repair_invalid:
                    failures.append(
                        AnchorMigrationFailure(
                            scenario_id=scenario_id,
                            step=step_number,
                            repo=anchor.repo,
                            file=anchor.file,
                            line=anchor.line,
                            reason=(
                                "existing frozen proof is "
                                f"{proof_class}; replace it with pinned "
                                "executable source evidence"
                            ),
                        )
                    )
                    continue
            try:
                pin = pins[anchor.repo]["commit"]
                checkout_name = CHECKOUT_DIRS[anchor.repo]
            except KeyError as error:
                failures.append(
                    AnchorMigrationFailure(
                        scenario_id=scenario_id,
                        step=step_number,
                        repo=anchor.repo,
                        file=anchor.file,
                        line=anchor.line,
                        reason=f"missing pin or checkout mapping: {error}",
                    )
                )
                continue
            cache_key = (
                anchor.repo,
                anchor.file,
                anchor.line or 0,
                anchor.function,
                pin,
            )
            try:
                proof = cache.get(cache_key)
                if proof is None:
                    proof = derive_frozen_anchor_proof(
                        anchor,
                        Path(pin_root) / checkout_name,
                        commit=pin,
                    )
                    cache[cache_key] = proof
            except UnprovableAnchorError as error:
                failures.append(
                    AnchorMigrationFailure(
                        scenario_id=scenario_id,
                        step=step_number,
                        repo=anchor.repo,
                        file=anchor.file,
                        line=anchor.line,
                        reason=str(error),
                    )
                )
                continue
            evidence_payload["expected_text"] = proof.expected_text
            evidence_payload["expected_guard"] = proof.expected_guard
            anchors_migrated += 1
            changed = True
        if changed:
            pending.append((path, payload))

    if failures:
        raise AnchorMigrationError(failures)
    for path, payload in pending:
        _atomic_write_json(path, payload)
    return AnchorMigrationReport(
        files_scanned=len(paths),
        anchors_scanned=anchors_scanned,
        anchors_migrated=anchors_migrated,
        anchors_already_mechanism=already_mechanism,
        updated_files=tuple(str(path) for path, _payload in pending),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze empty faultsrc source-anchor proofs from pinned Git objects"
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=(
            Path(__file__).parent / "scenarios" / "data"
        ),
    )
    parser.add_argument(
        "--pin-root",
        type=Path,
        help=(
            "explicit pinned source checkout root; defaults to "
            f"${_PIN_ROOT_ENV}, with no personal-directory fallback"
        ),
    )
    parser.add_argument(
        "--repair-invalid-proofs",
        action="store_true",
        help=(
            "explicitly re-derive coordinate-only or stale frozen proofs while "
            "keeping each authored source coordinate unchanged"
        ),
    )
    args = parser.parse_args(argv)
    try:
        pin_root = resolve_pin_root(args.pin_root)
        report = migrate_frozen_anchor_proofs(
            data_dir=args.data_dir,
            pin_root=pin_root,
            repair_invalid=args.repair_invalid_proofs,
        )
    except AnchorMigrationError as error:
        print(
            json.dumps(
                {"failures": [failure.as_dict() for failure in error.failures]},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    except ValueError as error:
        print(
            json.dumps(
                {"error": str(error)},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
