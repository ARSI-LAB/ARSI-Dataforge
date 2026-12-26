"""Pre-freeze gates: anchor replay, distribution, expert review (design §3.5)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from data_designer.pipelines.envsynth import grounding
from data_designer.pipelines.envsynth.package import EnvPackageBundle
from data_designer.verifiers import (
    VerifierDispatchError,
    run_verifier,
    validate_spec,
)


GATE_REPORT_SCHEMA_VERSION = "env-gate-report-v1"

#: Provenance-only evidence fields excluded from the semantic content digest
#: (design §12.2b). A pin bump alone must not invalidate expert verdicts.
DEFAULT_CONTENT_DIGEST_EXCLUSIONS = ("pinned_commit",)


class GateError(RuntimeError):
    """Gate inputs are malformed (as opposed to a gate verdict of failed)."""


def _validated_content_digest_exclusions(value: Any) -> List[str]:
    if (
        not isinstance(value, (list, tuple))
        or tuple(value) != DEFAULT_CONTENT_DIGEST_EXCLUSIONS
    ):
        raise GateError(
            "contentDigestExclusions must be exactly {}".format(
                list(DEFAULT_CONTENT_DIGEST_EXCLUSIONS)
            )
        )
    return list(DEFAULT_CONTENT_DIGEST_EXCLUSIONS)


def _strip_excluded_fields(value: Any, exclusions: Sequence[str]) -> Any:
    if isinstance(value, dict):
        return {
            key: _strip_excluded_fields(item, exclusions)
            for key, item in value.items()
            if key not in exclusions
        }
    if isinstance(value, list):
        return [_strip_excluded_fields(item, exclusions) for item in value]
    return value


def _normalized_evidence_content(content: str, exclusions: Sequence[str]) -> Any:
    try:
        payload = json.loads(content)
    except ValueError:
        return content
    if not isinstance(payload, (dict, list)):
        return content
    return _strip_excluded_fields(payload, exclusions)


def _logical_virtual_path(path: str) -> str:
    return path[1:] if path.startswith("/") else path


def _normalized_catalog_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: (
                _logical_virtual_path(item)
                if key == "path" and isinstance(item, str)
                else _normalized_catalog_paths(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_normalized_catalog_paths(item) for item in value]
    return value


def task_content_digest(
    task: Mapping[str, Any],
    files: Mapping[str, bytes],
    *,
    exclusions: Sequence[str] = DEFAULT_CONTENT_DIGEST_EXCLUSIONS,
) -> str:
    """Semantic digest of one task's public content (design §12.2b).

    Covers goal, step budget, success_check, every evidence file under
    ``data/evidence/<task_id>/``, and that task's slice of the global evidence
    catalog; absolute and neutral virtual-path projections are equivalent.
    JSON is canonicalized with the declared provenance-only fields removed.
    Release identity (version, fingerprint) and derived seeds are intentionally
    excluded.
    """
    exclusions = _validated_content_digest_exclusions(exclusions)
    task_id = str(task.get("task_id"))
    prefix = "data/evidence/{}/".format(task_id)
    snapshot = files.get("fs/snapshot.jsonl")
    if snapshot is None:
        raise GateError("package files are missing fs/snapshot.jsonl")
    evidence: Dict[str, Any] = {}
    catalog_payload: Any = None
    for line in snapshot.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        path = _logical_virtual_path(str(row.get("path", "")))
        if path.startswith(prefix):
            evidence[path[len(prefix):]] = _normalized_evidence_content(
                str(row.get("content", "")), exclusions
            )
        elif path == "data/tools/catalog.json":
            catalog_payload = _normalized_evidence_content(
                str(row.get("content", "")), exclusions
            )
    catalog_slice: Any = None
    if catalog_payload is not None:
        if not isinstance(catalog_payload, dict):
            raise GateError("package catalog must be a JSON object")
        evidence_by_task = catalog_payload.get("evidence")
        if not isinstance(evidence_by_task, dict):
            raise GateError("package catalog evidence must be keyed by task_id")
        catalog_slice = _normalized_catalog_paths(evidence_by_task.get(task_id))
    payload = {
        "goal": task.get("goal"),
        "max_steps": task.get("max_steps"),
        "success_check": task.get("success_check"),
        "evidence": evidence,
        "catalog": catalog_slice,
    }
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def bind_verdict_digests(
    evidence: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    files: Mapping[str, bytes],
    *,
    exclusions: Sequence[str] = DEFAULT_CONTENT_DIGEST_EXCLUSIONS,
) -> Dict[str, Any]:
    """Return a copy of expert evidence with contentSha256 bound per verdict."""
    exclusions = _validated_content_digest_exclusions(exclusions)
    by_id = {str(task.get("task_id")): task for task in tasks}
    bound = dict(evidence)
    verdicts = []
    for entry in evidence.get("verdicts", []):
        verdict = dict(entry)
        task_id = str(verdict.get("taskId"))
        if task_id not in by_id:
            raise GateError(f"expert evidence contains an unknown taskId: {task_id}")
        verdict["contentSha256"] = task_content_digest(
            by_id[task_id], files, exclusions=exclusions
        )
        verdicts.append(verdict)
    bound["verdicts"] = verdicts
    return bound


def _state_projection(bundle: EnvPackageBundle):
    model = bundle.model
    if model is None or len(model.state_collections) != 1:
        return None
    collection = model.state_collections[0]
    state_field = collection.state_field
    if not isinstance(state_field, str) or not state_field:
        state_field = next(
            (
                name
                for name, spec in collection.fields.items()
                if isinstance(spec, dict) and spec.get("enum")
            ),
            "",
        )
    if not state_field:
        return None
    return collection, state_field


def _expected_anchor_artifacts(
    anchor: Dict[str, Any], bundle: EnvPackageBundle
) -> Optional[tuple[Dict[str, Any], Dict[str, Any]]]:
    gold = anchor.get("gold_solution")
    negative = anchor.get("negative_solution")
    if isinstance(gold, dict) and isinstance(negative, dict):
        return dict(gold), dict(negative)

    expected = anchor.get("expected")
    negative = anchor.get("negative")
    if not isinstance(expected, dict) or not isinstance(negative, dict):
        return None
    state = _state_projection(bundle)
    if state is None:
        return None
    collection, state_field = state
    object_id = expected.get(collection.key)
    status = expected.get(state_field)
    negative_status = negative.get(state_field)
    if not all(
        isinstance(value, str) and value
        for value in (object_id, status, negative_status)
    ):
        return None
    for action in (bundle.model.actions if bundle.model else ()):
        for transition in action.transitions:
            if transition.from_state != status:
                continue
            return (
                {
                    collection.key: object_id,
                    "action": action.name,
                    "next_status": transition.to_state,
                },
                {
                    collection.key: object_id,
                    "action": action.name,
                    "next_status": negative_status,
                },
            )
    return (
        {collection.key: object_id, state_field: status},
        {collection.key: object_id, state_field: negative_status},
    )


def _anchor_gate(bundle: EnvPackageBundle) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []
    failed: List[str] = []
    anchor_ids = {str(anchor.get("anchor_id")) for anchor in bundle.anchors}
    anchors_by_id = {
        str(anchor.get('anchor_id')): anchor
        for anchor in bundle.anchors
    }
    if not anchor_ids:
        return {
            "passed": False,
            "checks": checks,
            "failedChecks": ["anchor_gate:no_anchors"],
        }
    for task in bundle.tasks:
        anchor_id = str(task.get("anchor_id") or "")
        if not anchor_id:
            checks.append(
                {"taskId": task.get("task_id"), "error": "missing anchor_id"}
            )
            failed.append(
                "anchor_gate:{}:missing_anchor_id".format(task.get("task_id"))
            )
            continue
        try:
            validate_spec(task.get("verifier_spec"))
            positive = run_verifier(task["verifier_spec"], task.get("gold_solution"))
            negative = run_verifier(task["verifier_spec"], task.get("negative_solution"))
        except (VerifierDispatchError, KeyError, TypeError) as error:
            checks.append(
                {"taskId": task.get("task_id"), "anchorId": anchor_id, "error": str(error)}
            )
            failed.append("anchor_gate:{}:{}".format(task.get("task_id"), error))
            continue
        positive_passed = bool(positive.get("passed"))
        negative_passed = bool(negative.get("passed"))
        anchor = anchors_by_id.get(anchor_id) or {}
        artifacts = _expected_anchor_artifacts(anchor, bundle)
        gold_solution = task.get("gold_solution")
        negative_solution = task.get("negative_solution")
        expected_matches = artifacts is not None and gold_solution == artifacts[0]
        negative_matches = artifacts is not None and negative_solution == artifacts[1]
        check = {
            "taskId": task.get("task_id"),
            "anchorId": anchor_id,
            "positivePassed": positive_passed,
            "negativePassed": negative_passed,
            "expectedMatches": expected_matches,
            "negativeMatches": negative_matches,
        }
        checks.append(check)
        if not positive_passed:
            failed.append("anchor_gate:{}:positive_failed".format(task.get("task_id")))
        if negative_passed:
            failed.append("anchor_gate:{}:negative_passed".format(task.get("task_id")))
        if not expected_matches:
            failed.append(
                "anchor_gate:{}:expected_mismatch".format(task.get("task_id"))
            )
        if not negative_matches:
            failed.append(
                "anchor_gate:{}:negative_mismatch".format(task.get("task_id"))
            )
    seen_anchor_ids = {str(check.get("anchorId")) for check in checks}
    for anchor_id in sorted(anchor_ids - seen_anchor_ids):
        failed.append("anchor_gate:{}:missing_task".format(anchor_id))
    return {"passed": not failed, "checks": checks, "failedChecks": failed}


def _mean_vector(vectors: Sequence[Sequence[float]]) -> List[float]:
    if not vectors:
        return []
    dim = len(vectors[0])
    sums = [0.0] * dim
    for vector in vectors:
        for index, value in enumerate(vector[:dim]):
            sums[index] += float(value)
    return [value / len(vectors) for value in sums]


def _audit_yaml_mapping(bundle: EnvPackageBundle, path: str) -> Optional[Mapping[str, Any]]:
    raw = bundle.files.get(path)
    if raw is None:
        return None
    try:
        import yaml
    except ImportError as error:
        raise GateError("PyYAML is required to read faultsrc audit vocabulary") from error
    try:
        payload = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise GateError(f"{path} is not valid UTF-8 YAML: {error}") from error
    if not isinstance(payload, Mapping):
        raise GateError(f"{path} must contain a YAML object")
    return payload


def _audit_vocabulary(bundle: EnvPackageBundle) -> tuple[List[str], Optional[str]]:
    env_spec = _audit_yaml_mapping(bundle, "audit/env_spec.yaml")
    rules = _audit_yaml_mapping(bundle, "audit/rules.yaml")
    audit_assets_present = env_spec is not None or rules is not None

    if env_spec is not None and "glossary" in env_spec:
        values = env_spec["glossary"]
        source = "audit/env_spec.yaml"
    elif rules is not None and "glossary" in rules:
        values = rules["glossary"]
        source = "audit/rules.yaml"
    elif audit_assets_present:
        return [], None
    else:
        values = bundle.manifest.get("glossary") or []
        source = "manifest.glossary"

    if not isinstance(values, (list, tuple)) or any(
        not isinstance(term, str) or not term.strip() for term in values
    ):
        raise GateError(f"{source} glossary must be an array of non-empty strings")
    terms = list(dict.fromkeys(term.strip() for term in values))
    return terms, source


def _task_text(task: Mapping[str, Any]) -> str:
    return " ".join(
        str(task.get(field) or "")
        for field in ("instruction", "goal")
    ).strip()


def _task_distribution_text(task: Mapping[str, Any]) -> str:
    metadata = task.get("metadata")
    if isinstance(metadata, Mapping):
        context = metadata.get("distribution_context")
        if isinstance(context, str) and context.strip():
            return context.strip()
    return _task_text(task)


def _distribution_gate(
    bundle: EnvPackageBundle, *, quality_threshold: float
) -> Dict[str, Any]:
    failed: List[str] = []
    schema_errors: List[str] = []
    schema_checks = 0
    for task in bundle.tasks:
        schema_checks += 2
        try:
            validate_spec(task.get("verifier_spec"))
        except VerifierDispatchError as error:
            schema_errors.append("{}: {}".format(task.get("task_id"), error))
        if not _task_text(task):
            schema_errors.append("{}: empty instruction/goal".format(task.get("task_id")))
    schema_pass_rate = (
        1.0
        if not schema_checks
        else round(max(0, schema_checks - len(schema_errors)) / schema_checks, 4)
    )
    if schema_errors:
        failed.append("distribution_gate:schema")

    generated_text = " ".join(_task_text(task) for task in bundle.tasks)
    for path in (
        "rules.yaml",
        "audit/rules.yaml",
        "simulator_prompt.md",
        "audit/simulator_prompt.md",
    ):
        generated_text += " " + bundle.files.get(path, b"").decode(
            "utf-8", errors="ignore"
        )
    glossary, vocabulary_source = _audit_vocabulary(bundle)
    term_coverage = (
        round(
            sum(1 for term in glossary if term in generated_text) / len(glossary),
            4,
        )
        if glossary
        else None
    )
    term_coverage_applicable = term_coverage is not None
    term_coverage_reason = (
        None
        if term_coverage_applicable
        else "no glossary/controlled vocabulary in audit/env_spec.yaml or audit/rules.yaml"
    )
    # Domain glossaries can legitimately be broader than the vocabulary
    # exercised by a small generated task corpus. Keep a real lower bound while
    # allowing bounded tolerance below the overall package quality threshold.
    term_threshold = max(0.4, min(0.95, float(quality_threshold) - 0.1))
    if term_coverage_applicable and term_coverage < term_threshold:
        failed.append("distribution_gate:term_coverage")

    backend = grounding.CharNgramEmbeddingBackend()
    generated_vectors = backend.embed(
        [_task_distribution_text(task) for task in bundle.tasks]
    )
    anchor_vectors = backend.embed([str(anchor.get("text") or "") for anchor in bundle.anchors])
    similarity = grounding.cosine_similarity(
        _mean_vector(generated_vectors), _mean_vector(anchor_vectors)
    )
    similarity = round(max(-1.0, min(1.0, similarity)), 6)
    # Similarity is computed over public symptom context rather than the full
    # submission contract; short contexts need a lower floor than the old
    # contract-inflated vectors.
    similarity_threshold = max(0.25, float(quality_threshold) - 0.25)
    similarity_applicable = len(bundle.tasks) >= 10
    if similarity_applicable and similarity < similarity_threshold:
        failed.append("distribution_gate:embedding_similarity")

    return {
        "passed": not failed,
        "schemaPassRate": schema_pass_rate,
        "schemaErrors": schema_errors,
        "termCoverage": term_coverage,
        "termCoverageApplicable": term_coverage_applicable,
        "termCoverageReason": term_coverage_reason,
        "termVocabularySource": vocabulary_source,
        "termThreshold": term_threshold,
        "distributionSimilarity": similarity,
        "distributionSimilarityApplicable": similarity_applicable,
        "distributionSimilarityReason": (
            None
            if similarity_applicable
            else "small fixture catalogs cannot produce a stable distribution estimate"
        ),
        "similarityThreshold": round(similarity_threshold, 6),
        "generatedTaskCount": len(bundle.tasks),
        "anchorCount": len(bundle.anchors),
        "failedChecks": failed,
    }


def _load_expert_evidence(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        raise GateError("evidencePath is required when expertReview.mode=required")
    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GateError(f"Expert-review evidence is unreadable: {error}") from error
    if not isinstance(payload, dict) or payload.get("schemaVersion") != 1:
        raise GateError("expert evidence must be {schemaVersion:1, ...}")
    for key in ("reviewer", "reviewedAt"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise GateError(f"expert evidence is missing {key}")
    if not isinstance(payload.get("sampleRate"), (int, float)) or isinstance(
        payload.get("sampleRate"), bool
    ):
        raise GateError("expert evidence.sampleRate must be numeric")
    if not isinstance(payload.get("verdicts"), list):
        raise GateError("expert evidence.verdicts must be an array")
    return payload


def _expert_gate(
    bundle: EnvPackageBundle,
    *,
    expert_review: Dict[str, Any],
    evidence_path: Optional[str],
) -> Dict[str, Any]:
    exclusions = _validated_content_digest_exclusions(
        expert_review.get(
            "contentDigestExclusions",
            DEFAULT_CONTENT_DIGEST_EXCLUSIONS,
        )
    )
    require_digest = expert_review.get("requireContentDigest", False)
    if not isinstance(require_digest, bool):
        raise GateError("expertReview.requireContentDigest must be a boolean")
    mode = expert_review.get("mode", "waived")
    if mode == "waived":
        return {
            "passed": False,
            "status": "waived",
            "sampleRate": float(expert_review.get("sampleRate") or 0.0),
            "requireContentDigest": require_digest,
            "contentDigestExclusions": exclusions,
            "formal_release_eligible": False,
            "build_blocking": False,
            "note": "Expert review was waived; candidate builds are allowed but formal release is blocked",
        }
    if mode != "required":
        raise GateError("expertReview.mode must be required or waived")
    evidence = _load_expert_evidence(evidence_path)
    requested_rate = float(expert_review.get("sampleRate") or 0.0)
    if float(evidence["sampleRate"]) < requested_rate:
        raise GateError("Expert-review sampleRate is below the requested value")
    task_ids = {str(task.get("task_id")) for task in bundle.tasks}
    # Experts review the published Gym projection, not the DD draft: digest
    # binding must use the public task rows (§12.2b).
    gym_tasks = getattr(bundle, "gym_tasks", None) or []
    tasks_by_id = {str(task.get("task_id")): task for task in gym_tasks}
    if not tasks_by_id:
        raise GateError("bundle has no Gym task projection for digest binding")
    verdicts = evidence["verdicts"]
    sampled = []
    failed: List[str] = []
    unbound = 0
    for entry in verdicts:
        if not isinstance(entry, dict) or str(entry.get("taskId")) not in task_ids:
            raise GateError("expert evidence contains an unknown taskId")
        if entry.get("verdict") not in ("pass", "fail"):
            raise GateError("expert verdict must be pass/fail")
        task_id = str(entry["taskId"])
        sampled.append(task_id)
        bound_digest = entry.get("contentSha256")
        if bound_digest is None:
            if require_digest:
                raise GateError(
                    f"expert verdict for {task_id} is missing contentSha256 "
                    "(requireContentDigest is set)"
                )
            unbound += 1
        else:
            if task_id not in tasks_by_id:
                raise GateError(
                    f"expert verdict for {task_id} has no Gym task projection"
                )
            actual = task_content_digest(
                tasks_by_id[task_id], bundle.files, exclusions=exclusions
            )
            if bound_digest != actual:
                raise GateError(
                    f"expert verdict contentSha256 mismatch for {task_id}: "
                    "task content changed since review (stale verdict)"
                )
        if entry.get("verdict") != "pass":
            failed.append(task_id)
    required_count = int(math.ceil(requested_rate * len(bundle.tasks)))
    if len(set(sampled)) < required_count:
        raise GateError(
            "Expert-review sample is insufficient: required {}, actual {}".format(required_count, len(set(sampled)))
        )
    if failed:
        return {
            "passed": False,
            "status": "failed",
            "formal_release_eligible": False,
            "build_blocking": True,
            "sampleRate": float(evidence["sampleRate"]),
            "reviewer": evidence["reviewer"],
            "failedTaskIds": sorted(failed),
            "requireContentDigest": require_digest,
            "contentDigestExclusions": exclusions,
            "unboundVerdictCount": unbound,
        }
    return {
        "passed": True,
        "status": "passed",
        "formal_release_eligible": True,
        "build_blocking": False,
        "sampleRate": float(evidence["sampleRate"]),
        "reviewer": evidence["reviewer"],
        "reviewedAt": evidence["reviewedAt"],
        "reviewedTaskCount": len(set(sampled)),
        "requireContentDigest": require_digest,
        "contentDigestExclusions": exclusions,
        "unboundVerdictCount": unbound,
    }



def run_gate(
    kind: str,
    bundle: EnvPackageBundle,
    *,
    quality_threshold: float = 0.6,
    expert_review: Optional[Dict[str, Any]] = None,
    expert_evidence_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one gate for the agent self_check tool."""
    if kind == "anchor_replay":
        result = _anchor_gate(bundle)
    elif kind == "distribution":
        result = _distribution_gate(bundle, quality_threshold=quality_threshold)
    elif kind == "expert_review":
        result = _expert_gate(
            bundle,
            expert_review=dict(expert_review or {"mode": "waived", "sampleRate": 0.0}),
            evidence_path=expert_evidence_path,
        )
    else:
        raise GateError("Unknown gate: {!r}".format(kind))
    return {"gate": kind, **result}


def run_gates(
    bundle: EnvPackageBundle,
    *,
    quality_threshold: float = 0.6,
    expert_review: Optional[Dict[str, Any]] = None,
    expert_evidence_path: Optional[str] = None,
) -> Dict[str, Any]:
    expert_review = dict(expert_review or {"mode": "waived", "sampleRate": 0.0})
    anchor = run_gate(
        "anchor_replay",
        bundle,
        quality_threshold=quality_threshold,
        expert_review=expert_review,
        expert_evidence_path=expert_evidence_path,
    )
    distribution = run_gate(
        "distribution",
        bundle,
        quality_threshold=quality_threshold,
        expert_review=expert_review,
        expert_evidence_path=expert_evidence_path,
    )
    expert = run_gate(
        "expert_review",
        bundle,
        quality_threshold=quality_threshold,
        expert_review=expert_review,
        expert_evidence_path=expert_evidence_path,
    )
    failed_checks = list(anchor["failedChecks"]) + list(distribution["failedChecks"])
    if expert.get("build_blocking", not expert["passed"]):
        failed_checks.append("expert_review:failed")
    gates = {
        "anchor_replay": "passed" if anchor["passed"] else "failed",
        "distribution": "passed" if distribution["passed"] else "failed",
        "expert_review": expert["status"],
    }
    return {
        "schemaVersion": GATE_REPORT_SCHEMA_VERSION,
        "passed": not failed_checks,
        "gates": gates,
        "failedChecks": failed_checks,
        "anchorReplay": anchor,
        "distribution": distribution,
        "expertReview": expert,
    }


__all__ = [
    "DEFAULT_CONTENT_DIGEST_EXCLUSIONS",
    "GATE_REPORT_SCHEMA_VERSION",
    "GateError",
    "bind_verdict_digests",
    "run_gate",
    "run_gates",
    "task_content_digest",
]
