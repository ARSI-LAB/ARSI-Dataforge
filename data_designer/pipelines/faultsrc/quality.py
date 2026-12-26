"""Quality report and data card (design §6.1/§6.3/§7.5).

The report is split into a public aggregate disclosure and a private
per-sample record: root-cause mappings, causal summaries and per-task
fixture results never enter the public side. Gate counting is fail-closed:
unexecuted applicable checks stay in the denominator, and a waived expert
review can never reach G2.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import product
from typing import Any, Mapping, Optional, Sequence

from data_designer.pipelines.envsynth.package import EnvPackageBundle
from data_designer.pipelines.faultsrc.error_sites import classify_anchor_proof
from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.package import (
    FAULTSRC_RESULT_CONTRACT,
    canonical_submission_text,
)
from data_designer.pipelines.faultsrc.readiness import (
    GATE_DATA_BASIS,
    evaluate_publication_readiness,
)
from data_designer.pipelines.faultsrc.scoring import score_scenario_submission
from data_designer.pipelines.faultsrc.split import (
    difficulty_by_split,
    validate_split_plan,
)

QUALITY_REPORT_SCHEMA_VERSION = 1

_G1_GATES = ("SourcePin", "Schema/Completeness", "Provenance/License", "Determinism")
_G2_GATES = (
    "DomainConsistency",
    "AnchorMechanism",
    "AnchorValidity",
    "SliceValidity",
    "ForwardConsistency",
    "RemovalConsistency",
    "Solvability",
    "Identifiability",
    "Leakage",
    "NegativeControls",
    "Counterfactual",
    "ExpertReview",
    "Safety/Privacy",
    "ScoreClosure",
)


def _gate(
    name: str,
    *,
    input_total: int,
    passed: int = 0,
    failed: int = 0,
    not_applicable: int = 0,
    unexecuted: int = 0,
    basis: str,
    proof_classes: Optional[Mapping[str, int]] = None,
) -> dict[str, Any]:
    applicable = passed + failed + unexecuted
    gate = {
        "gate": name,
        "input_total": input_total,
        "not_applicable": not_applicable,
        "applicable_total": applicable,
        "passed": passed,
        "failed": failed,
        "skipped_or_unexecuted": unexecuted,
        "pass_rate": (passed / applicable) if applicable else None,
        "basis": basis,
        "data_basis": GATE_DATA_BASIS[name],
    }
    if proof_classes is not None:
        gate["proof_classes"] = dict(proof_classes)
    return gate


def _build_time_gate(name: str, n: int, basis: str) -> dict[str, Any]:
    # Build-time validators raise on any violation; a finalized bundle is
    # positive evidence that every sample passed the named check.
    return _gate(name, input_total=n, passed=n, basis=basis)


def _public_jsonl(
    bundle: EnvPackageBundle, path: str, fields: Sequence[str]
) -> list[dict[str, str]]:
    try:
        raw = bundle.files[path]
        rows = [
            json.loads(line)
            for line in raw.decode("utf-8").splitlines()
            if line.strip()
        ]
        if not all(isinstance(row, dict) for row in rows):
            raise ValueError("rows must be objects")
        projected = []
        for row in rows:
            values = {field: row.get(field) for field in fields}
            if not all(isinstance(value, str) for value in values.values()):
                raise ValueError("public fields must be strings")
            projected.append(values)
        return projected
    except (KeyError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as error:
        raise ValueError(f"{path} is missing or not valid public JSONL") from error


def _manifest_product_name(manifest: Mapping[str, Any]) -> str:
    for key in ("productName", "product_name", "displayName"):
        value = manifest.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    product = manifest.get("product")
    if isinstance(product, Mapping):
        for key in ("name", "productName", "product_name", "displayName"):
            value = product.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    contract = manifest.get("contract")
    if isinstance(contract, Mapping):
        for key in ("productName", "product_name", "displayName", "name", "title"):
            value = contract.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()

    contract_id = manifest.get("result_contract")
    if contract_id is None and isinstance(contract, str):
        contract_id = contract
    if isinstance(contract, Mapping):
        contract_id = contract_id or contract.get("id") or contract.get(
            "result_contract"
        )
    if contract_id == FAULTSRC_RESULT_CONTRACT:
        return "Ascend-FaultBench"
    return "Ascend Fault Environment"


def _submission_payloads(
    scenario: FaultScenario,
) -> tuple[dict[str, Any], dict[str, Any]]:
    gold = scenario.gold_submission()
    negative = {
        "schema_version": gold["schema_version"],
        "task_id": scenario.scenario_id,
        **scenario.negative_submission,
    }
    return gold, negative


def _sealed_texts(scenario: FaultScenario) -> tuple[str, ...]:
    gold, negative = _submission_payloads(scenario)
    texts = [
        *(entry.get("description") for entry in scenario.evidence_catalog),
        scenario.causal_summary,
        *scenario.removal.removed_content.values(),
        canonical_submission_text(gold),
        canonical_submission_text(negative),
        json.dumps(gold, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        json.dumps(negative, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
    ]
    return tuple(text for text in texts if isinstance(text, str) and text.strip())


_MAX_COMBINATIONS = 256
_MAX_UNWRAP_DEPTH = 4


class _CombinationCapExceeded(Exception):
    """A duplicate-key object needs more than _MAX_COMBINATIONS variants."""


class _Pairs(list):
    """JSON object kept as ordered (key, value) pairs, duplicates included."""


_PAIRS_DECODER = json.JSONDecoder(object_pairs_hook=_Pairs)


def _value_variants(value: Any) -> list[Any]:
    if isinstance(value, _Pairs):
        return _object_variants(value)
    if isinstance(value, list):
        choices = [_value_variants(item) for item in value]
        total = 1
        for variants in choices:
            total *= len(variants)
            if total > _MAX_COMBINATIONS:
                raise _CombinationCapExceeded()
        return [list(combination) for combination in product(*choices)]
    return [value]


def _object_variants(pairs: _Pairs) -> list[dict[str, Any]]:
    """Per-key duplicate normalization: Cartesian product of distinct values.

    First-wins and last-wins are members of the product. The combination
    count is capped at _MAX_COMBINATIONS; exceeding it fails closed.
    """
    choices: dict[str, list[Any]] = {}
    for key, value in pairs:
        bucket = choices.setdefault(key, [])
        for variant in _value_variants(value):
            if variant not in bucket:
                bucket.append(variant)
                if len(bucket) > _MAX_COMBINATIONS:
                    raise _CombinationCapExceeded()
    keys = list(choices)
    total = 1
    for key in keys:
        total *= len(choices[key])
        if total > _MAX_COMBINATIONS:
            raise _CombinationCapExceeded()
    return [
        dict(zip(keys, combination))
        for combination in product(*(choices[key] for key in keys))
    ]


def _json_object_candidates(text: str, depth: int = 0) -> list[dict[str, Any]]:
    """Every JSON object embedded in ``text``, at any nesting depth.

    Duplicate keys are normalized per key (bounded product). JSON string
    literals whose decoded value carries JSON are unwrapped recursively up
    to _MAX_UNWRAP_DEPTH, covering double-encoded payloads and surfaces that
    are entirely one string literal.
    """
    candidates: list[dict[str, Any]] = []
    start = text.find("{")
    while start != -1:
        try:
            value, _ = _PAIRS_DECODER.raw_decode(text, start)
        except ValueError:
            value = None
        if isinstance(value, _Pairs):
            candidates.extend(_object_variants(value))
        start = text.find("{", start + 1)
    if depth < _MAX_UNWRAP_DEPTH:
        start = text.find('"')
        while start != -1:
            try:
                value, end = _PAIRS_DECODER.raw_decode(text, start)
            except ValueError:
                value = None
            if isinstance(value, str):
                if "{" in value or '"' in value:
                    candidates.extend(_json_object_candidates(value, depth + 1))
                start = text.find('"', end)
            else:
                start = text.find('"', start + 1)
    return candidates


def _leakage_gate(
    scenarios: Sequence[FaultScenario],
    bundle: EnvPackageBundle,
    spec: Optional[ScenarioSpec] = None,
) -> dict[str, Any]:
    n = len(scenarios)
    try:
        snapshot = _public_jsonl(
            bundle, "fs/snapshot.jsonl", ("path", "content")
        )
        has_replay = "replay/replay.jsonl" in bundle.files
        if has_replay:
            replay = _public_jsonl(
                bundle, "replay/replay.jsonl", ("cmd", "stdout")
            )
        elif bundle.manifest.get("profile") == "neutral":
            replay = []
        else:
            raise ValueError(
                "replay/replay.jsonl is required for a terminal package"
            )
        tasks = _public_jsonl(bundle, "tasks.jsonl", ("task_id", "goal"))
        goals = {}
        for task in tasks:
            if task["task_id"] in goals:
                raise ValueError("duplicate public task id")
            goals[task["task_id"]] = task["goal"]
    except ValueError as error:
        return _gate(
            "Leakage",
            input_total=n,
            failed=n,
            basis=f"agent-visible surface scan could not execute: {error}",
        )

    shared_surfaces = [
        value
        for row in (*snapshot, *replay)
        for value in row.values()
    ]
    shared_candidates: list[dict[str, Any]] = []
    shared_cap_exceeded = False
    for surface in shared_surfaces:
        try:
            shared_candidates.extend(_json_object_candidates(surface))
        except _CombinationCapExceeded:
            shared_cap_exceeded = True
    provenance_tokens = ("pinned_commit",)
    if spec is not None:
        provenance_tokens += tuple(pin.commit.lower() for pin in spec.pins)
    public_provenance_leak = any(
        token in surface.lower()
        for token in provenance_tokens
        for surface in shared_surfaces
    )
    failed = 0
    capped = 0
    for scenario in scenarios:
        goal = goals.get(scenario.scenario_id)
        if goal is None:
            failed += 1
            continue
        if shared_cap_exceeded:
            failed += 1
            capped += 1
            continue
        try:
            goal_candidates = _json_object_candidates(goal)
        except _CombinationCapExceeded:
            failed += 1
            capped += 1
            continue
        surfaces = [*shared_surfaces, goal]
        candidates = [*shared_candidates, *goal_candidates]
        payloads = _submission_payloads(scenario)
        if public_provenance_leak or any(
            token in goal.lower() for token in provenance_tokens
        ):
            failed += 1
        elif any(
            sealed in surface
            for sealed in _sealed_texts(scenario)
            for surface in surfaces
        ) or any(
            candidate == payload
            for candidate in candidates
            for payload in payloads
        ):
            failed += 1
    passed = n - failed
    cap_note = (
        f"; {capped} task(s) failed closed: a public JSON object exceeded the "
        f"{_MAX_COMBINATIONS}-combination duplicate-key cap"
        if capped
        else ""
    )
    return _gate(
        "Leakage",
        input_total=n,
        passed=passed,
        failed=failed,
        basis=(
            "scanned every fs/snapshot.jsonl path/content, "
            + (
                "replay/replay.jsonl command/stdout, "
                if has_replay
                else "the neutral package's available public surfaces, "
            )
            + "and tasks.jsonl goal against full sealed evidence "
            "descriptions, summaries, submissions (compared structurally under "
            "any JSON whitespace/key-order serialization, per-key duplicate "
            "resolution, and up to 4 layers of JSON string encoding), and "
            "removed-artifact text; "
            f"{failed - capped} task(s) exposed sealed text or lacked a goal"
            + cap_note
        ),
    )


def _split_gates(
    scenarios: Sequence[FaultScenario],
    split_plan: Mapping[str, Any],
    internal_bundle: Optional[EnvPackageBundle],
    *,
    require_strict_quota: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        validate_split_plan(
            split_plan,
            scenarios,
            require_strict_quota=require_strict_quota,
        )
    except ValueError as error:
        basis = f"split.validate_split_plan rejected plan: {error}"
        return (
            _gate("AntiMemorization", input_total=1, failed=1, basis=basis),
            _gate("SplitIndependence", input_total=1, failed=1, basis=basis),
        )

    holdout = sorted(split_plan["holdout"])
    if internal_bundle is None:
        anti = _gate(
            "AntiMemorization",
            input_total=1,
            not_applicable=1,
            basis=(
                "pre-projection internal bundle not supplied; the holdout "
                "perturbation audit cannot be measured"
            ),
        )
    else:
        perturbation = internal_bundle.files.get("audit/holdout_perturbation.json")
        if perturbation is None:
            basis = (
                "holdout perturbation audit record is missing; cannot prove "
                "identifier isolation"
            )
            anti = _gate(
                "AntiMemorization", input_total=1, failed=1, basis=basis
            )
        else:
            try:
                record = json.loads(perturbation.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                anti = _gate(
                    "AntiMemorization",
                    input_total=1,
                    failed=1,
                    basis="holdout perturbation audit record is not valid UTF-8 JSON",
                )
            else:
                recorded = record.get("perturbed_task_ids")
                passed = recorded == holdout
                anti = _gate(
                    "AntiMemorization",
                    input_total=1,
                    passed=1 if passed else 0,
                    failed=0 if passed else 1,
                    basis=(
                        "audit/holdout_perturbation.json matches all holdout task ids"
                        if passed
                        else "holdout perturbation audit record does not match split plan"
                    ),
                )
    independence_manifest = split_plan.get("holdout_independence") or {}
    groups = independence_manifest.get("groups") or {}
    unseen_summary = "; ".join(
        "{}:{}".format(
            family,
            "/".join((record.get("unseen_claims") or {}).get("dimensions", [])),
        )
        for family, record in sorted(groups.items())
    )
    near_duplicate_review = (
        independence_manifest.get("near_duplicate_review") or {}
    )
    near_dup = near_duplicate_review.get("status", "absent")
    near_dup_algorithm = near_duplicate_review.get("algorithm", "missing")
    near_dup_version = near_duplicate_review.get("version", "missing")
    near_dup_threshold = near_duplicate_review.get("threshold", "missing")
    near_dup_matches = near_duplicate_review.get("cross_split_matches") or []
    near_dup_passed = near_dup == "passed" and not near_dup_matches
    independence = _gate(
        "SplitIndependence",
        input_total=1,
        passed=1 if near_dup_passed else 0,
        failed=0 if near_dup_passed else 1,
        basis=(
            "split.validate_split_plan: base_scene_group lineages stay within one "
            "split, complete chain anchor sequences stay within one logical "
            "split, and holdout families are disjoint from "
            "search_train/validation; "
            f"unseen dimensions per holdout family [{unseen_summary}]; semantic "
            f"near-duplicate review status={near_dup}, "
            f"algorithm={near_dup_algorithm}, version={near_dup_version}, "
            f"threshold={near_dup_threshold}, "
            f"cross_split_matches={len(near_dup_matches)}"
            + (
                " blocks independence because the cross-split semantic review "
                "is not explicitly passed"
                if not near_dup_passed
                else ""
            )
        ),
    )
    return anti, independence


def _coverage_block(scenarios: Sequence[FaultScenario]) -> dict[str, Any]:
    by_entry: Counter[str] = Counter()
    roots_by_entry: dict[str, set[str]] = {}
    for scenario in scenarios:
        for code in scenario.symptom.get("entry_codes", ()):
            by_entry[code] += 1
            roots_by_entry.setdefault(code, set()).update(scenario.root_cause.types)
    asymmetric: Counter[str] = Counter()
    for scenario in scenarios:
        if scenario.symptom.get("multi_rank_asymmetric") is True:
            asymmetric[scenario.family] += 1
    environmental = sum(
        1 for s in scenarios if s.chain.root_step.environmental_event
    )
    total = len(scenarios)
    return {
        "total": total,
        "by_family": dict(sorted(Counter(s.family for s in scenarios).items())),
        "by_domain": dict(
            sorted(Counter(d for s in scenarios for d in s.root_cause.domains).items())
        ),
        "by_grade": dict(sorted(Counter(s.evidence_grade for s in scenarios).items())),
        "by_difficulty": dict(sorted(Counter(s.difficulty for s in scenarios).items())),
        "by_entry_code": dict(sorted(by_entry.items())),
        "ambiguous": sum(1 for s in scenarios if s.ambiguous),
        "asymmetric_by_family": dict(sorted(asymmetric.items())),
        "environmental_roots": environmental,
        "environmental_ratio": (environmental / total) if total else 0.0,
        "_roots_by_entry_code": {
            code: sorted(roots) for code, roots in sorted(roots_by_entry.items())
        },
    }


def _rubric_freeze(bundle: EnvPackageBundle) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {"identifiable": [], "ambiguous": []}
    rows = [
        json.loads(line)
        for line in bundle.files["tasks.jsonl"].decode("utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        payload = row["success_check"]["verifier_spec"]["payload"]
        kind = "identifiable" if "abstain" in payload else "ambiguous"
        groups[kind].append(payload)
    freeze: dict[str, Any] = {"per_task_consistent": True}
    for kind, payloads in groups.items():
        if not payloads:
            continue
        first = payloads[0]
        weights = {
            name: {"weight": field["weight"], "type": field["type"]}
            for name, field in first["fields"].items()
        }
        freeze[f"{kind}_fields"] = weights
        freeze[f"{kind}_pass_score"] = first["pass_score"]
        if kind == "identifiable":
            freeze["abstain"] = first.get("abstain")
            freeze["gate"] = first.get("gate")
        for payload in payloads:
            same = (
                payload["pass_score"] == first["pass_score"]
                and {
                    name: {"weight": f["weight"], "type": f["type"]}
                    for name, f in payload["fields"].items()
                }
                == weights
            )
            if not same:
                freeze["per_task_consistent"] = False
    return freeze


def _label_digest(scenarios: Sequence[FaultScenario]) -> str:
    pairs = {
        s.scenario_id: {
            "gold": json.loads(canonical_submission_text(s.gold_submission())),
            "negative": json.loads(
                canonical_submission_text(
                    {
                        "schema_version": s.gold_submission()["schema_version"],
                        "task_id": s.scenario_id,
                        **s.negative_submission,
                    }
                )
            ),
        }
        for s in scenarios
    }
    text = json.dumps(pairs, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_DRIFT_DETECTOR_BASIS = (
    "anchor re-resolution on pinned source clones "
    "(source_pins.verify_source_pins, called by release._verify_release_sources) "
    "re-resolves every source anchor against the frozen pin commit and raises "
    "on any HEAD, license or anchor mismatch"
)


def _version_drift_gate(signal: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """VersionDrift executes only on a supplied tag-change signal.

    ``signal`` is an optional mapping ``{"tag_changed": bool, "resolved": bool,
    "basis": str}`` taken from pin verification or a tag-change record. A
    reported tag change passes only when it is marked resolved (anchors
    re-resolved / pins updated); a signal without a boolean ``tag_changed``
    stays applicable and unexecuted. Without any signal the gate is
    not-applicable and names the de-facto detector.
    """
    if signal is None:
        return _gate(
            "VersionDrift", input_total=1, not_applicable=1,
            basis="no source-tag change signal supplied to this build; drift "
            "detection is " + _DRIFT_DETECTOR_BASIS,
        )
    detail = signal.get("basis")
    suffix = f"; {detail}" if isinstance(detail, str) and detail.strip() else ""
    changed = signal.get("tag_changed")
    if not isinstance(changed, bool):
        return _gate(
            "VersionDrift", input_total=1, unexecuted=1,
            basis="drift signal supplied without a boolean tag_changed flag; "
            "the tag-change event cannot be decided (fail-closed)" + suffix,
        )
    if not changed:
        return _gate(
            "VersionDrift", input_total=1, passed=1,
            basis="pin verification reported no source-tag change; "
            + _DRIFT_DETECTOR_BASIS + suffix,
        )
    if signal.get("resolved") is True:
        return _gate(
            "VersionDrift", input_total=1, passed=1,
            basis="source-tag change reported and resolved: anchors re-resolved "
            "and source pins updated on the pinned clones" + suffix,
        )
    return _gate(
        "VersionDrift", input_total=1, failed=1,
        basis="source-tag change reported without evidence that anchors were "
        "re-resolved / pins updated (fail-closed)" + suffix,
    )


def build_quality_report(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    bundle: EnvPackageBundle,
    split_plan: Optional[Mapping[str, Any]],
    *,
    internal_bundle: Optional[EnvPackageBundle] = None,
    counterfactual_report: Mapping[str, Any],
    determinism: Mapping[str, Any],
    negative_controls: Optional[Mapping[str, Any]] = None,
    coverage: Optional[Mapping[str, Any]] = None,
    consistency_report: Optional[Mapping[str, Any]] = None,
    version_drift: Optional[Mapping[str, Any]] = None,
    release_mode: str = "candidate",
) -> dict[str, Any]:
    """Return ``{"public": aggregate, "private": per-sample}`` report parts.

    ``version_drift`` is an optional tag-change signal, e.g.
    ``{"tag_changed": True, "resolved": False, "basis": "..."}``, from pin
    verification or a tag-change record. Supplying it executes the VersionDrift
    gate; without it the gate stays not-applicable and cites anchor
    re-resolution on pinned source clones as the de-facto drift detector.
    """
    n = len(scenarios)
    expert = bundle.gate_report.get("expertReview", {})
    reviewed_suffix = (
        "timelines remain witnessed by independent expert review"
        if expert.get("status") == "passed"
        else "timelines remain unreviewed because ExpertReview is not passed"
    )
    gates: list[dict[str, Any]] = []
    gates.append(
        _gate(
            "SourcePin",
            input_total=len(spec.pins),
            passed=len(spec.pins),
            basis="ScenarioSpec.validate checks repo/url/commit/license per pin at build",
        )
    )
    gates.append(
        _build_time_gate(
            "DomainConsistency", n,
            "validators.py: chain domains within spec.domains; evidence_grade "
            "equals weakest chain anchor grade",
        )
    )
    proof_classes = Counter(
        classify_anchor_proof(step.evidence)
        for scenario in scenarios
        for step in scenario.chain.steps
    )
    gates.append(
        _gate(
            "AnchorMechanism",
            input_total=sum(proof_classes.values()),
            passed=proof_classes["mechanism"],
            failed=proof_classes["coordinate-only"],
            not_applicable=proof_classes["external"],
            basis="error_sites.classify_anchor_proof: source anchors with "
            "executable statements, control flow, calls, assignments, or "
            "structured table entries prove a code mechanism; declarations, "
            "signatures, prose, and bare guard expressions remain "
            "coordinate-only; non-source anchors are disclosed as external "
            "evidence",
            proof_classes={
                "mechanism": proof_classes["mechanism"],
                "coordinate-only": proof_classes["coordinate-only"],
                "external": proof_classes["external"],
            },
        )
    )
    gates.append(
        _build_time_gate(
            "AnchorValidity", n,
            "validators.py: entry steps cite the verified anchor catalog; root "
            "step source-anchored or allowlisted environmental doc_anchor; "
            "pinned-clone resolution covered by test_verified_anchors",
        )
    )
    gates.append(
        _build_time_gate(
            "SliceValidity", n,
            "chain.validate: every step carries a validated AnchorRef, "
            "contiguous ordering, no duplicate nodes",
        )
    )
    if consistency_report is not None:
        cs = consistency_report["summary"]
        gates.append(
            _gate(
                "ForwardConsistency",
                input_total=n + cs["executed"] + cs["not_applicable"],
                passed=n + cs["passed"],
                failed=cs["failed"],
                not_applicable=cs["not_applicable"],
                basis="chain.validate: causal timestamp order + declared clock "
                "model (manifest clock); consistency.run_catalog quantitative "
                "replay (skew-normalized under per_rank_skew): timeout report "
                ">= recorded wait start + inline budget, inline budget agrees "
                "with HCCL_CONNECT_TIMEOUT; scenarios without a recorded "
                "budget/wait start or with an undeclared rank skew are "
                "not-applicable with reason; " + reviewed_suffix,
            )
        )
    else:
        gates.append(
            _gate(
                "ForwardConsistency", input_total=n + 1, passed=n, unexecuted=1,
                basis="chain.validate structural checks passed; quantitative "
                "timeout-budget checker report not supplied (fail-closed)",
            )
        )
    gates.append(
        _build_time_gate(
            "RemovalConsistency", n,
            "removal.validate: root removed, removed artifacts disjoint from "
            "retained clues, retained clues or absence signals non-empty",
        )
    )
    families = sorted({s.family for s in scenarios})
    # Coverage is per scenario family: only the exact asset path a family is
    # built with counts, so extra files for unknown families cannot inflate it.
    family_by_path = {f"audit/strategies/{family}.md": family for family in families}
    if internal_bundle is None:
        gates.append(
            _gate(
                "Solvability",
                input_total=len(families),
                not_applicable=len(families),
                basis=(
                    "pre-projection internal bundle not supplied; generated "
                    "task reference-strategy audit assets cannot be measured"
                ),
            )
        )
    else:
        covered: set[str] = set()
        unmatched: list[str] = []
        for path in internal_bundle.files:
            if not path.startswith("audit/strategies/"):
                continue
            family = family_by_path.get(path)
            if family is None:
                unmatched.append(path)
            else:
                covered.add(family)
        solvability_basis = (
            "api audit assets require one reference strategy per "
            "family; reference-strategy scores witnessed by discrimination "
            "evidence when supplied"
        )
        if unmatched:
            solvability_basis += (
                "; strategy files match no scenario family: {}".format(
                    ", ".join(sorted(unmatched))
                )
            )
        gates.append(
            _gate(
                "Solvability",
                input_total=len(families),
                passed=len(covered),
                failed=len(families) - len(covered),
                basis=solvability_basis,
            )
        )
    gates.append(
        _build_time_gate(
            "Identifiability", n,
            "validators.py: >=2 competing causes in frozen vocab; ambiguous "
            "tasks carry requested_observations + distinguishing_observables; "
            "negative root types differ from gold",
        )
    )
    gates.append(_leakage_gate(scenarios, bundle, spec))
    if split_plan is not None:
        anti, independence = _split_gates(
            scenarios,
            split_plan,
            internal_bundle,
            require_strict_quota=release_mode == "final",
        )
        gates.extend((anti, independence))
    else:
        for name in ("AntiMemorization", "SplitIndependence"):
            gates.append(
                _gate(
                    name, input_total=1, not_applicable=1,
                    basis="no split plan supplied to this build",
                )
            )
    anchor_checks = bundle.gate_report.get("anchorReplay", {}).get("checks", [])
    anchor_passed = sum(
        1
        for check in anchor_checks
        if check.get("positivePassed")
        and not check.get("negativePassed")
        and check.get("expectedMatches")
        and check.get("negativeMatches")
    )
    gates.append(
        _gate(
            "NegativeControls",
            input_total=n,
            passed=anchor_passed,
            failed=n - anchor_passed,
            basis="envsynth anchor gate: gold passes, negative fails, expected "
            "artifacts match; discrimination summary attached when supplied",
        )
    )
    closure_passed = 0
    closure_failed: list[str] = []
    for scenario in scenarios:
        gold, negative = _submission_payloads(scenario)
        gold_result = score_scenario_submission(scenario, gold)
        negative_result = score_scenario_submission(scenario, negative)
        if gold_result["passed"] and gold_result["score"] == 1.0:
            closure_passed += 1
        else:
            closure_failed.append(f"{scenario.scenario_id}:gold")
        if not negative_result["passed"]:
            closure_passed += 1
        else:
            closure_failed.append(f"{scenario.scenario_id}:negative")
    gates.append(
        _gate(
            "ScoreClosure",
            input_total=2 * n,
            passed=closure_passed,
            failed=len(closure_failed),
            basis="scoring.score_scenario_submission executes each frozen "
            "rubric: every effective gold must score exactly 1.0 and every "
            "negative must remain below the configured pass score"
            + (
                "; failures: " + ", ".join(sorted(closure_failed))
                if closure_failed
                else ""
            ),
        )
    )
    gates.append(_version_drift_gate(version_drift))
    identical = bool(determinism.get("identical"))
    gates.append(
        _gate(
            "Determinism",
            input_total=1,
            passed=1 if identical else 0,
            failed=0 if identical else 1,
            basis="release entry rebuilds from identical frozen inputs and "
            "compares package bytes, zip bytes and SHA-256",
        )
    )
    gates.append(
        _build_time_gate(
            "Provenance/License", n,
            "evidence_grade declared per scenario and equal to weakest chain "
            "grade; per-pin license recorded in SourcePin",
        )
    )
    gates.append(
        _build_time_gate(
            "Schema/Completeness", n,
            "gym_contract.validate_tasks + validators full-field checks at build",
        )
    )
    cf = counterfactual_report["summary"]
    gates.append(
        _gate(
            "Counterfactual",
            input_total=cf["executed"] + cf["unexecuted"] + cf["not_applicable"],
            passed=cf["passed"],
            failed=cf["failed"],
            not_applicable=cf["not_applicable"],
            unexecuted=cf["unexecuted"],
            basis="counterfactual.run_catalog pre-registered boolean fixtures; "
            "root_reinsertion executes when RemovalSpec.removed_content preserves "
            "every removed artifact text, otherwise stays unexecuted; "
            "reference_consistency exercises the identifier-perturbation "
            "operator (roundtrip identity, label sync, timestamp preservation)",
        )
    )
    if coverage is not None:
        gates.append(
            _gate(
                "Coverage", input_total=1,
                passed=1 if coverage.get("passed") else 0,
                failed=0 if coverage.get("passed") else 1,
                basis=str(coverage.get("basis", "coverage budget validation")),
            )
        )
    else:
        gates.append(
            _gate(
                "Coverage", input_total=1, not_applicable=1,
                basis="coverage budget check not supplied (release entry computes it)",
            )
        )
    if expert.get("status") == "passed":
        reviewed = int(expert.get("reviewedTaskCount", 0))
        gates.append(
            _gate(
                "ExpertReview", input_total=n,
                passed=reviewed, failed=n - reviewed,
                basis="independent reviewer evidence, required mode; "
                "reviewer: {}".format(expert.get("reviewer", "")),
            )
        )
    else:
        gates.append(
            _gate(
                "ExpertReview", input_total=n, unexecuted=n,
                basis="expert review status {!r}; required mode requires 100% "
                "independent review".format(expert.get("status")),
            )
        )
    gates.append(
        _build_time_gate(
            "Safety/Privacy", n,
            "spec.validate: danger_patterns and real_exec_allowlist non-empty; "
            "envsynth redaction applied; write_root confined to /out; frozen vocab",
        )
    )

    by_name = {gate["gate"]: gate for gate in gates}

    def _level(names: Sequence[str]) -> str:
        for name in names:
            gate = by_name[name]
            if gate["applicable_total"] == 0 or gate["pass_rate"] != 1.0:
                return "conditional"
        return "passed"

    g1 = _level(_G1_GATES)
    g2 = _level(_G2_GATES)
    coverage_passed = coverage is not None and bool(coverage.get("passed"))
    grade = (
        "dataset-preview"
        if g1 == "passed" and g2 == "passed" and coverage_passed
        else "preview-candidate"
    )

    coverage_block = _coverage_block(scenarios)
    roots_by_entry = coverage_block.pop("_roots_by_entry_code")
    split_block: dict[str, Any] = {"supplied": split_plan is not None}
    if split_plan is not None:
        split_block.update(
            {
                "counts": {
                    key: len(split_plan.get(key, ()))
                    for key in ("search_train", "validation", "holdout")
                },
                "holdout_families": split_plan.get("holdout_families", []),
                "ambiguity_coverage": split_plan.get("ambiguity_coverage"),
            }
        )
        by_id = {s.scenario_id: s for s in scenarios}
        split_block["difficulty"] = difficulty_by_split(
            {
                key: [
                    by_id[sid]
                    for sid in split_plan.get(key, ())
                    if sid in by_id
                ]
                for key in ("search_train", "validation", "holdout")
            }
        )
    known_gaps: list[str] = []
    if consistency_report is None:
        known_gaps.append(
            "ForwardConsistency quantitative timeout-budget checker report not "
            "supplied to this build"
        )
    else:
        cs = consistency_report["summary"]
        if cs["failed"]:
            known_gaps.append(
                "ForwardConsistency quantitative timeout-budget failures: "
                "{}".format(cs["failed"])
            )
        if cs["not_applicable"]:
            known_gaps.append(
                "ForwardConsistency quantitative check not applicable to {} "
                "recorded events/scenarios (no connect-timeout budget or wait "
                "start in evidence); {}".format(
                    cs["not_applicable"],
                    reviewed_suffix,
                )
            )
    reinsertion_unexecuted = any(
        u["fixture_id"] == "root_reinsertion"
        for record in counterfactual_report.get("records", [])
        for u in record.get("unexecuted", [])
    )
    if reinsertion_unexecuted:
        known_gaps.insert(
            0,
            "root_reinsertion counterfactual fixture unexecuted: RemovalSpec does "
            "not preserve removed artifact text (§3.8 follow-up)",
        )
    if expert.get("status") != "passed":
        known_gaps.append("ExpertReview not in required/passed mode")
    if not coverage_passed:
        known_gaps.append("coverage budget not validated for this build")

    public: dict[str, Any] = {
        "schemaVersion": QUALITY_REPORT_SCHEMA_VERSION,
        "refId": bundle.manifest["ref_id"],
        "product": {
            "name": _manifest_product_name(bundle.manifest),
            "refId": bundle.manifest["ref_id"],
        },
        "version": int(bundle.compile_context.version) if bundle.compile_context else 1,
        "release_grade": grade,
        "quality_levels": {"G1": g1, "G2": g2, "G3": "not_claimed"},
        "gates": gates,
        "coverage": coverage_block,
        "split": split_block,
        "rubric_freeze": _rubric_freeze(bundle),
        "counterfactual": {
            key: cf[key]
            for key in (
                "scenarios", "executed", "passed", "failed", "unexecuted",
                "not_applicable", "applicable_total", "pass_rate",
            )
        },
        "forward_consistency": (
            dict(consistency_report["summary"])
            if consistency_report is not None
            else None
        ),
        "expert_review": {
            "status": expert.get("status"),
            "reviewed": int(expert.get("reviewedTaskCount", 0)),
            "sample_rate": expert.get("sampleRate"),
        },
        "determinism": dict(determinism),
        "digests": {
            "content_digest": bundle.content_digest,
            "asset_sha256": bundle.asset_sha256,
            "label_digest": _label_digest(scenarios),
        },
        "quarantine": {"count": 0, "items": []},
        "known_gaps": known_gaps,
    }
    if negative_controls is not None:
        public["negative_controls"] = {
            "anchor_gate_passed": anchor_passed,
            "discrimination_summary": negative_controls.get("summary"),
        }
    public["publication_readiness"] = evaluate_publication_readiness(
        public,
        release_mode=release_mode,
    )
    private: dict[str, Any] = {
        "coverage": {"root_causes_by_entry_code": roots_by_entry},
        "counterfactual_records": counterfactual_report.get("records", []),
        "forward_consistency_records": (
            consistency_report.get("records", [])
            if consistency_report is not None
            else []
        ),
        "per_task_discrimination": (
            negative_controls.get("per_task") if negative_controls else None
        ),
    }
    return {"public": public, "private": private}


def build_data_card(public_report: Mapping[str, Any], spec: ScenarioSpec) -> str:
    """Public data card (§7.5); aggregate disclosure only, no answer content."""
    coverage = public_report["coverage"]
    split = public_report["split"]
    digests = public_report["digests"]
    levels = public_report["quality_levels"]
    product = public_report.get("product")
    product_name = (
        product.get("name")
        if isinstance(product, Mapping)
        and isinstance(product.get("name"), str)
        and product["name"].strip()
        else "Ascend Fault Environment"
    )
    lines = [
        f"# {product_name} 数据卡",
        "",
        "## 目的与边界",
        "",
        "- 目的：为昇腾训练/推理故障诊断 Agent 提供源码锚定的静态诊断环境包。",
        "- 目标用户：故障诊断 Agent 研发与评测团队。",
        "- 支持任务：单任务静态根因诊断（diagnosis-static），含证据不足时的合法升级。",
        "- 非目标：真实事故回放、交互式探针、恢复验证、跨版本能力结论。",
        "",
        "## 来源与许可",
        "",
        "| 仓库 | commit | 许可证 |",
        "|---|---|---|",
    ]
    for pin in spec.pins:
        lines.append(f"| {pin.repo} | {pin.commit} | {pin.license} |")
    lines += [
        "",
        "证据为钉死版本日志格式的合成重建，不是生产日志采集；源码以锚点索引交付，不整仓复制。",
        "",
        "## 分布",
        "",
        f"- 场景总数：{coverage['total']}；歧义任务：{coverage['ambiguous']}。",
        f"- 任务族：{json.dumps(coverage['by_family'], ensure_ascii=False)}。",
        f"- 故障域：{json.dumps(coverage['by_domain'], ensure_ascii=False)}。",
        f"- 难度：{json.dumps(coverage['by_difficulty'], ensure_ascii=False)}。",
        f"- 证据等级：{json.dumps(coverage['by_grade'], ensure_ascii=False)}。",
        f"- 入口错误码：{json.dumps(coverage['by_entry_code'], ensure_ascii=False)}。",
    ]
    if split.get("supplied"):
        lines.append(
            f"- 切分：{json.dumps(split['counts'], ensure_ascii=False)}；"
            f"holdout 族：{json.dumps(split['holdout_families'], ensure_ascii=False)}。"
        )
        if split.get("difficulty") is not None:
            lines.append(
                f"- 每切分难度：{json.dumps(split['difficulty'], ensure_ascii=False)}。"
            )
    lines += [
        "",
        "## 根因移除与标签粒度",
        "",
        "- 根因移除算子删除根因表达与直接证据，保留下游症状与缺席信号；保留线索集即参考证据集。",
        "- 标签粒度：根因类型/目标对象/故障域/位置四元组 + 规范证据 ID 集；受控词表冻结。",
        "- 可辨识性：竞争根因须可被保留证据区分，否则标记歧义并以升级提交为真值。",
        "",
        "## 质量结论与已知缺口",
        "",
        f"- 发布等级：{public_report['release_grade']}。",
        f"- G1 结构有效：{levels['G1']}；G2 语义有效：{levels['G2']}；G3 评测有效：{levels['G3']}。",
        f"- 反事实 fixture：执行 {public_report['counterfactual']['executed']}，"
        f"通过 {public_report['counterfactual']['passed']}，"
        f"未执行 {public_report['counterfactual']['unexecuted']}。",
        f"- 隔离样本：{public_report['quarantine']['count']}。",
        "- 已知缺口：",
    ]
    for gap in public_report["known_gaps"]:
        lines.append(f"  - {gap}")
    lines += [
        "",
        "## source-anchored 的含义",
        "",
        "source-anchored 表示因果链关键节点锚定到钉死版本的源码/文档位点，日志文本按核验格式合成重建；",
        "它不证明真实世界发生过该事故，也不能据此宣称真实故障诊断准确率（仅 calibrated 轨道可宣称）。",
        "",
        "## 包结构与访问方式",
        "",
        "- surface-neutral 核心公开包：tasks.jsonl、证据快照 fs/snapshot.jsonl、"
        "公开审计清单、faultsrc-diagnosis-v1 诊断结果契约，以及必要的 "
        "provenance/quality 信息；Agent 经评测服务只读访问。",
        "- 可选 terminal 执行投影：仅在显式请求 terminal 执行面时，由 Gym 生成 "
        "replay 视图与工具目录；它不属于 surface-neutral 核心公开包，"
        "也不会由核心包隐式发布。",
        "- 密封审计区：gold/negative 锚点对、参考策略、切分计划由评测服务装载，对 Agent 进程密封。",
        "- holdout：默认私有，经保护评测服务运行；逐样本审核证据留在受控审核区。",
        "",
        "## 摘要与构建",
        "",
        f"- refId：{public_report['refId']}；version 是内部账本 epoch，"
        f"仅用于发布审计，不参与包选择。",
        f"- content_digest：{digests['content_digest']}。",
        f"- asset_sha256：{digests['asset_sha256']}。",
        f"- label_digest：{digests['label_digest']}。",
        f"- 确定性：{public_report['determinism'].get('builds')} 次重建一致"
        f"（{public_report['determinism'].get('identical')}）。",
        "- 变更/纠错/撤回：通过新 release 登记，不原地修改已发布版本。",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "QUALITY_REPORT_SCHEMA_VERSION",
    "build_data_card",
    "build_quality_report",
]
