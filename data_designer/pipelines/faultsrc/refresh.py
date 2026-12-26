"""Source-pin refresh flow (design §12.3).

Manual, report-first: resolve target commits without touching checkout
HEAD/worktree, classify every source anchor INTACT/MOVED/GONE/REVIEW against
the new commit, scan the old..new delta for new error codes, and only then
apply (pins.json + append-only pin history + surgical scenario-data edits).
MOVED auto-relocates only when the frozen text has a unique hit in the same
file at the new commit; anything ambiguous stays in the review queue and
blocks apply. Holdout content changes require explicit approval.
"""

from __future__ import annotations

import json
import hashlib
import re
import subprocess
import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import FaultScenario
from data_designer.pipelines.faultsrc import persistent_transaction
from data_designer.pipelines.faultsrc.ledger_lock import ledger_lock
from data_designer.pipelines.faultsrc.scenario_data import (
    scenario_from_dict,
    scenario_to_dict,
)
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.source_pins import (
    canonical_repo,
    resolve_source_anchor,
    validate_source_pin_credentials,
    verify_license_evidence_for_commit,
)

STATUSES = ("INTACT", "MOVED", "GONE", "REVIEW")
_INITIAL_DATA_LOCK_NAME = ".faultsrc-initial-data"
_ANALYSIS_FIELDS = (
    "targets",
    "checkout_roots",
    "anchor_stats",
    "findings",
    "relocations",
    "retirements",
    "review_queue",
    "needs_review",
    "inherited_verdicts",
    "holdout_affected",
    "new_error_codes",
)


def _derive_code_patterns(known_codes: Sequence[str]) -> tuple[str, ...]:
    """Derive broad code-family regexes from the registered entry codes."""
    patterns: set[str] = set()
    for code in known_codes:
        if not isinstance(code, str) or not code:
            continue
        if "." in code:
            patterns.add(r"\b[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+\b")
        elif code.startswith("0x") or code.startswith("0X"):
            patterns.add(r"\b0[xX][0-9A-Fa-f]+\b")
        elif "_" in code and code.isupper():
            patterns.add(r"\b[A-Z0-9]+(?:_[A-Z0-9]+)+\b")
        elif re.fullmatch(r"[0-9A-Fa-f]+", code):
            patterns.add(r"\b[0-9A-Fa-f]+\b")
        elif re.fullmatch(r"[A-Z]+\d+", code):
            patterns.add(r"\b[A-Z]+\d+\b")
        else:
            patterns.add(rf"\b{re.escape(code)}\b")
    return tuple(sorted(patterns))


class RefreshError(RuntimeError):
    """The refresh plan cannot be applied safely; nothing is written."""


def _git(root: Path, *args: str, allow_exit_one: bool = False) -> str:
    result = subprocess.run(
        [shutil.which("git") or "git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if result.returncode != 0 and not (allow_exit_one and result.returncode == 1):
        detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
        raise RefreshError(f"git {' '.join(args[:2])} failed in {root}: {detail}")
    return result.stdout


def _canonical_repo_commits(
    values: Mapping[str, str], *, label: str
) -> dict[str, str]:
    commits: dict[str, str] = {}
    for raw_repo, commit in values.items():
        repo = canonical_repo(raw_repo)
        if repo in commits and commits[repo] != commit:
            raise ValueError(f"conflicting {label} entries for repository {repo!r}")
        commits[repo] = commit
    return commits


def _digest(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _scenario_state_payload(scenarios: Sequence[FaultScenario]) -> list[dict[str, Any]]:
    rows = [scenario_to_dict(scenario) for scenario in scenarios]
    return sorted(rows, key=lambda row: row["scenario_id"])


def _scenario_data_digest(scenarios: Sequence[FaultScenario]) -> str:
    return _digest(_scenario_state_payload(scenarios))


def resolve_target_commit(root: str | Path, to: str) -> str:
    """Resolve ``latest`` or an explicit tag/sha to a commit without mutating
    the checkout: fetch updates object storage only, HEAD stays pinned."""
    root = Path(root)
    if to == "latest":
        url = _git(root, "remote", "get-url", "origin").strip()
        head = _git(root, "ls-remote", url, "HEAD").strip()
        if not head:
            raise RefreshError(f"remote HEAD is empty for {root}")
        sha = head.split()[0]
    else:
        sha = ""
    _ = _git(root, "fetch", "--quiet", "origin")
    if not sha:
        sha = _git(root, "rev-parse", "--verify", f"{to}^{{commit}}").strip()
    _ = _git(root, "cat-file", "-e", f"{sha}^{{commit}}")
    return sha


@dataclass(frozen=True)
class AnchorFinding:
    repo: str
    file: str
    line: int | None
    status: str
    new_line: int | None = None
    match_lines: tuple[int, ...] = ()
    detail: str = ""


def _search_text(anchor: AnchorRef) -> str:
    if anchor.expected_text:
        return anchor.expected_text
    if anchor.function:
        parts = [p.strip() for p in re.split(r"::|\.", anchor.function) if p.strip()]
        if parts:
            return parts[-1]
    return ""


def classify_anchor(
    anchor: AnchorRef, root: str | Path, new_sha: str
) -> AnchorFinding:
    """Tri-state (+REVIEW) classification of one anchor at the new commit."""
    root = Path(root)
    repo = canonical_repo(anchor.repo)
    try:
        resolve_source_anchor(anchor, root, commit=new_sha)
        return AnchorFinding(repo, anchor.file, anchor.line, "INTACT")
    except ValueError:
        pass
    text = _search_text(anchor)
    if not text:
        return AnchorFinding(
            repo, anchor.file, anchor.line, "REVIEW",
            detail="anchor has neither expected_text nor function to search",
        )
    out = _git(root, "grep", "-n", "-F", "-e", text, new_sha, allow_exit_one=True)
    matches: list[tuple[str, int]] = []
    for line in out.splitlines():
        # format: <sha>:<file>:<line>:<content>
        parts = line.split(":", 3)
        if len(parts) >= 3 and parts[0] == new_sha:
            try:
                matches.append((parts[1], int(parts[2])))
            except ValueError:
                continue
    if not matches:
        return AnchorFinding(
            repo, anchor.file, anchor.line, "GONE",
            detail=f"frozen text absent at {new_sha[:12]}",
        )
    same_file = sorted(line for file, line in matches if file == anchor.file)
    if len(matches) == 1 and same_file:
        return AnchorFinding(
            repo, anchor.file, anchor.line, "MOVED",
            new_line=same_file[0], match_lines=(same_file[0],),
        )
    return AnchorFinding(
        repo, anchor.file, anchor.line, "REVIEW",
        match_lines=tuple(same_file),
        detail=f"{len(matches)} hits in repo (ambiguous); manual adjudication required",
    )


def scan_new_codes(
    root: str | Path,
    old_sha: str,
    new_sha: str,
    *,
    files: Sequence[str],
    known_codes: Sequence[str],
) -> list[str]:
    """Extract error-code tokens from added diff lines in anchor neighborhoods."""
    if not files:
        return []
    diff = _git(Path(root), "diff", old_sha, new_sha, "--", *files)
    found: set[str] = set()
    code_patterns = _derive_code_patterns(known_codes)
    for line in diff.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        for pattern in code_patterns:
            found.update(re.findall(pattern, line))
    return sorted(found - set(known_codes))


def plan_refresh(
    scenarios: Sequence[FaultScenario],
    *,
    pins: Mapping[str, str],
    targets: Mapping[str, str],
    checkout_roots: Mapping[str, str | Path],
    known_codes: Sequence[str],
    holdout_families: Sequence[str],
) -> dict[str, Any]:
    """Deterministic refresh plan; report-only, writes nothing."""
    pins = _canonical_repo_commits(pins, label="pins")
    targets = _canonical_repo_commits(targets, label="targets")
    checkout_roots = {
        canonical_repo(repo): root
        for (repo, root) in checkout_roots.items()
    }
    missing_pins = sorted(set(targets) - set(pins))
    if missing_pins:
        raise ValueError(f"refresh targets are not pinned: {missing_pins}")
    stats = {status: 0 for status in STATUSES}
    findings: list[dict[str, Any]] = []
    relocations: list[dict[str, Any]] = []
    retirements: dict[str, dict[str, Any]] = {}
    review_queue: list[dict[str, Any]] = []
    needs_review: set[str] = set()
    inherited: list[str] = []
    files_by_repo: dict[str, set[str]] = {}
    known_codes = list(known_codes)
    holdout_families = list(holdout_families)
    holdout = set(holdout_families)
    for scenario in scenarios:
        if scenario.retired:
            continue
        statuses: list[str] = []
        for step in scenario.chain.steps:
            anchor = step.evidence
            if anchor.kind != "source_anchor":
                continue
            repo = canonical_repo(anchor.repo)
            if repo not in targets:
                continue
            try:
                checkout_root = checkout_roots[repo]
            except KeyError as error:
                raise ValueError(
                    f"no checkout root recorded for source repository {repo!r}"
                ) from error
            finding = classify_anchor(anchor, checkout_root, targets[repo])
            stats[finding.status] += 1
            statuses.append(finding.status)
            files_by_repo.setdefault(repo, set()).add(anchor.file)
            record = {
                "scenario_id": scenario.scenario_id,
                "family": scenario.family,
                "step": step.step,
                "repo": repo,
                "file": anchor.file,
                "line": anchor.line,
                "status": finding.status,
                "new_line": finding.new_line,
                "match_lines": list(finding.match_lines),
                "detail": finding.detail,
            }
            findings.append(record)
            if finding.status == "MOVED":
                relocations.append({
                    "scenario_id": scenario.scenario_id,
                    "family": scenario.family,
                    "step": step.step,
                    "repo": repo,
                    "file": anchor.file,
                    "old_line": anchor.line,
                    "new_line": finding.new_line,
                })
                needs_review.add(scenario.scenario_id)
            elif finding.status == "GONE":
                retirements[scenario.scenario_id] = {
                    "scenario_id": scenario.scenario_id,
                    "family": scenario.family,
                    "reason": (
                        f"anchor text gone at {targets[repo][:12]} "
                        f"({repo}/{anchor.file}); retired by refresh default"
                    ),
                }
                needs_review.add(scenario.scenario_id)
            elif finding.status == "REVIEW":
                review_queue.append(record)
                needs_review.add(scenario.scenario_id)
        if statuses and all(status == "INTACT" for status in statuses):
            inherited.append(scenario.scenario_id)
    holdout_affected = sorted(
        record["scenario_id"]
        for record in list(relocations) + list(retirements.values()) + review_queue
        if record["family"] in holdout
    )
    new_codes: set[str] = set()
    for repo, sha in targets.items():
        new_codes.update(
            scan_new_codes(
                checkout_roots[repo], pins[repo], sha,
                files=sorted(files_by_repo.get(repo, ())),
                known_codes=known_codes,
            )
        )
    return {
        "schemaVersion": 1,
        "targets": dict(targets),
        "pins": dict(pins),
        "pins_digest": _digest(dict(pins)),
        "scenario_data_digest": _scenario_data_digest(scenarios),
        "known_codes": known_codes,
        "holdout_families": holdout_families,
        "checkout_roots": {
            canonical_repo(repo): str(Path(root).resolve())
            for repo, root in checkout_roots.items()
        },
        "anchor_stats": stats,
        "findings": findings,
        "relocations": relocations,
        "retirements": sorted(retirements.values(), key=lambda r: r["scenario_id"]),
        "review_queue": review_queue,
        "needs_review": sorted(needs_review),
        "inherited_verdicts": sorted(inherited),
        "holdout_affected": holdout_affected,
        "new_error_codes": sorted(new_codes),
    }


def _validated_pin_entries(pins_path: Path) -> dict[str, dict[str, str]]:
    try:
        entries = load_pin_entries(pins_path)
        for repo, entry in entries.items():
            validate_source_pin_credentials(
                repo,
                entry["url"],
                entry["commit"],
                entry["license"],
            )
    except (OSError, ValueError) as error:
        raise RefreshError(f"source pin validation failed: {error}") from error
    return entries


def _scenario_paths(data_dir: Path) -> tuple[Path, ...]:
    paths = list(sorted(data_dir.glob("*.json")))
    initial_dir = data_dir / "initial"
    if initial_dir.is_dir():
        paths.extend(sorted(initial_dir.glob("*.json")))
    return tuple(paths)


def _load_scenario_rows(
    data_dir: Path, *, pins_path: Path
) -> tuple[dict[Path, list[dict[str, Any]]], tuple[FaultScenario, ...]]:
    files: dict[Path, list[dict[str, Any]]] = {}
    scenarios: list[FaultScenario] = []
    excluded = {pins_path.resolve()}
    for path in _scenario_paths(data_dir):
        if path.resolve() in excluded:
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            continue
        if any(not isinstance(row, dict) for row in rows):
            raise RefreshError(f"scenario data {path} must contain JSON objects")
        files[path] = rows
        for row in rows:
            try:
                scenarios.append(scenario_from_dict(row))
            except (KeyError, TypeError, ValueError) as error:
                raise RefreshError(
                    f"invalid scenario row in {path}: {error}"
                ) from error
    return files, tuple(scenarios)


def _require_report_fields(report: Mapping[str, Any]) -> None:
    required = (
        "targets",
        "checkout_roots",
        "pins",
        "pins_digest",
        "scenario_data_digest",
        "known_codes",
        "holdout_families",
        *_ANALYSIS_FIELDS,
    )
    missing = [field for field in required if field not in report]
    if missing:
        raise RefreshError(f"refresh report is missing required fields: {missing}")


def _report_value_mismatches(
    report: Mapping[str, Any], recomputed: Mapping[str, Any]
) -> list[str]:
    fields = (
        "pins",
        "pins_digest",
        "scenario_data_digest",
        "known_codes",
        "holdout_families",
        *_ANALYSIS_FIELDS,
    )
    return [
        field for field in fields
        if report.get(field) != recomputed.get(field)
    ]


def _verify_target_commits(
    targets: Mapping[str, str], checkout_roots: Mapping[str, str | Path]
) -> None:
    for repo, sha in sorted(targets.items()):
        try:
            root = Path(checkout_roots[repo])
        except KeyError as error:
            raise RefreshError(
                f"refresh report has no checkout root for {repo!r}"
            ) from error
        try:
            _git(root, "cat-file", "-e", f"{sha}^{{commit}}")
        except RefreshError as error:
            raise RefreshError(
                f"target commit {sha} for {repo!r} is not available locally; "
                "recreate the refresh report"
            ) from error


def _history_payload(entries: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(
        json.dumps(dict(entry), sort_keys=True, ensure_ascii=False) + "\n"
        for entry in entries
    ).encode("utf-8")


def apply_refresh(
    report: Mapping[str, Any],
    *,
    data_dir: str | Path,
    pins_path: str | Path,
    history_path: str | Path,
    version: int,
    approve_holdout: bool = False,
) -> dict[str, Any]:
    """Apply a reviewed refresh plan: pins + history + surgical data edits.

    Fail-closed: an open review queue or unapproved holdout change refuses the
    whole apply. Scenario IDs are never deleted; GONE tasks keep their row with
    a retired marker and reason (§12.3 append-only retirement).
    """
    if type(version) is not int or version <= 0:
        raise RefreshError("refresh version must be a positive integer")
    if not isinstance(report, Mapping):
        raise RefreshError("refresh report must be a mapping")
    _require_report_fields(report)
    try:
        report_pins = _canonical_repo_commits(report["pins"], label="report pins")
        canonical_targets = _canonical_repo_commits(
            report["targets"], label="report targets"
        )
        checkout_roots = {
            canonical_repo(repo): str(root)
            for repo, root in report["checkout_roots"].items()
        }
    except (AttributeError, TypeError, ValueError) as error:
        raise RefreshError(f"invalid refresh report state binding: {error}") from error
    if _digest(report_pins) != report["pins_digest"]:
        raise RefreshError("refresh report pins digest is stale or invalid")
    if any(
        not isinstance(root, str) or not root
        for root in checkout_roots.values()
    ):
        raise RefreshError("refresh report checkout_roots values must be paths")
    for field in ("known_codes", "holdout_families"):
        values = report[field]
        if (
            not isinstance(values, (list, tuple))
            or any(not isinstance(value, str) or not value for value in values)
        ):
            raise RefreshError(f"refresh report {field} must be string arrays")
    known_codes = list(report["known_codes"])
    holdout_families = list(report["holdout_families"])
    missing_pins = sorted(set(canonical_targets) - set(report_pins))
    if missing_pins:
        raise RefreshError(
            f"refresh report targets are not pinned: {missing_pins}"
        )
    data_dir = Path(data_dir)
    pins_path = Path(pins_path)
    history_path = Path(history_path)
    initial_dir = data_dir / "initial"
    journal_root = persistent_transaction.common_transaction_root(
        (pins_path, history_path, data_dir, initial_dir)
    )
    with ExitStack() as locks:
        locks.enter_context(ledger_lock(pins_path))
        locks.enter_context(ledger_lock(history_path))
        locks.enter_context(
            ledger_lock(data_dir / _INITIAL_DATA_LOCK_NAME)
        )
        persistent_transaction.recover_pending_transactions(journal_root)
        pins = _validated_pin_entries(pins_path)
        missing_reported_pins = sorted(set(report_pins) - set(pins))
        if missing_reported_pins:
            raise RefreshError(
                "refresh report references unpinned repositories: "
                f"{missing_reported_pins}"
            )
        current_pins = {repo: pins[repo]["commit"] for repo in report_pins}
        if current_pins != report_pins:
            raise RefreshError(
                "refresh report pins are stale; regenerate the report before apply"
            )
        if _digest(current_pins) != report["pins_digest"]:
            raise RefreshError("refresh report pins digest is stale or invalid")
        scenario_files, scenarios = _load_scenario_rows(
            data_dir, pins_path=pins_path
        )
        current_scenario_digest = _scenario_data_digest(scenarios)
        if current_scenario_digest != report["scenario_data_digest"]:
            raise RefreshError(
                "scenario data digest is stale; regenerate the refresh report"
            )
        _verify_target_commits(canonical_targets, checkout_roots)
        for repo, sha in sorted(canonical_targets.items()):
            entry = pins[repo]
            try:
                validate_source_pin_credentials(
                    repo,
                    entry["url"],
                    sha,
                    entry["license"],
                )
                verify_license_evidence_for_commit(
                    checkout_roots[repo],
                    repo,
                    sha,
                    entry["license_evidence_sha256"],
                )
            except (KeyError, ValueError) as error:
                raise RefreshError(
                    f"source pin or license evidence validation failed for "
                    f"{repo!r}: {error}"
                ) from error

        recomputed = plan_refresh(
            scenarios,
            pins=report_pins,
            targets=canonical_targets,
            checkout_roots=checkout_roots,
            known_codes=known_codes,
            holdout_families=holdout_families,
        )
        bound_report = {
            **report,
            "targets": canonical_targets,
            "pins": report_pins,
            "checkout_roots": checkout_roots,
            "known_codes": known_codes,
            "holdout_families": holdout_families,
        }
        mismatches = _report_value_mismatches(bound_report, recomputed)
        if mismatches:
            raise RefreshError(
                "refresh report does not match revalidated source state: "
                f"{mismatches}"
            )
        if recomputed["review_queue"]:
            raise RefreshError(
                "open review queue: resolve ambiguous anchors before apply"
            )
        if recomputed["holdout_affected"] and not approve_holdout:
            raise RefreshError(
                "holdout tasks are affected; explicit approval required "
                "(--approve-holdout) before apply"
            )

        relocations = list(recomputed["relocations"])
        retirements = list(recomputed["retirements"])
        affected = {r["scenario_id"] for r in relocations} | {
            r["scenario_id"] for r in retirements
        }
        updates: dict[Path, bytes] = {}
        history_entries: list[dict[str, Any]] = []
        refreshed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        for repo, sha in sorted(canonical_targets.items()):
            entry = pins[repo]
            old_sha = entry["commit"]
            if old_sha == sha:
                continue
            entry["commit"] = sha
            history_entries.append({
                "repo": repo,
                "old_sha": old_sha,
                "new_sha": sha,
                "version": int(version),
                "refreshedAt": refreshed_at,
            })

        edited_files: dict[Path, list[dict[str, Any]]] = {}
        if affected:
            for path, rows in scenario_files.items():
                if any(row.get("scenario_id") in affected for row in rows):
                    edited_files[path] = rows
            located = {
                row.get('scenario_id')
                for rows in edited_files.values()
                for row in rows
            }
            missing = sorted(affected - located)
            if missing:
                raise RefreshError(
                    f"refresh targets not found in scenario data: {missing}"
                )
        for record in relocations:
            for rows in edited_files.values():
                for row in rows:
                    if row.get("scenario_id") != record["scenario_id"]:
                        continue
                    step = row["chain"]["steps"][record["step"]]
                    evidence = step["evidence"]
                    if evidence.get("line") != record["old_line"]:
                        raise RefreshError(
                            f"anchor line drift for {record['scenario_id']} step "
                            f"{record['step']}: expected {record['old_line']}, "
                            f"found {evidence.get('line')}"
                        )
                    evidence["line"] = record["new_line"]
        for record in retirements:
            for rows in edited_files.values():
                for row in rows:
                    if row.get("scenario_id") == record["scenario_id"]:
                        row["retired"] = True
                        row["retired_reason"] = record["reason"]
        for rows in edited_files.values():
            for row in rows:
                scenario_from_dict(row)

        for path, rows in edited_files.items():
            updates[path] = (
                json.dumps(rows, ensure_ascii=False, indent=1) + "\n"
            ).encode("utf-8")
        if history_entries:
            updates[pins_path] = (
                json.dumps(
                    {"schemaVersion": 1, "repos": pins},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            ).encode("utf-8")
            history_before = (
                history_path.read_bytes() if history_path.exists() else b""
            )
            separator = (
                b""
                if not history_before or history_before.endswith(b"\n")
                else b"\n"
            )
            updates[history_path] = (
                history_before
                + separator
                + _history_payload(history_entries)
            )
        if updates:
            persistent_transaction.commit_file_updates(
                updates, journal_root=journal_root
            )
    return {
        "relocated": sorted({r["scenario_id"] for r in relocations}),
        "retired": sorted({r["scenario_id"] for r in retirements}),
        "pins_updated": sorted(e["repo"] for e in history_entries),
    }


__all__ = [
    "AnchorFinding",
    "RefreshError",
    "STATUSES",
    "apply_refresh",
    "classify_anchor",
    "plan_refresh",
    "resolve_target_commit",
    "scan_new_codes",
]
