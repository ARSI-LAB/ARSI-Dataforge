"""Build-time scenario validators (design §3.6/§5.2/§6.1 subset).

Covers the checks that do not need pinned repositories: naming hard rule,
controlled vocabulary, catalog referential integrity, grade consistency and
ambiguity declarations. Anchor resolvability against real sources
(``AnchorValidity``) is a separate build-time gate.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Mapping

from data_designer.pipelines.faultsrc.generator import (
    DIFFICULTY_LEVELS,
    SUBMISSION_FIELDS,
    FaultScenario,
    ScenarioSpec,
)
from data_designer.pipelines.faultsrc.leakage import symptom_leakage
from data_designer.pipelines.faultsrc.scenario_data import (
    DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION,
    DEPLOYMENT_TOPOLOGY_SOURCE_KIND,
    DEPLOYMENT_TOPOLOGY_SOURCE_REVISION,
)

_SCENARIO_ID_RE = re.compile(r"^fault\.[a-z0-9_]+\.[a-z0-9_]+\.\d{3}$")

# Identity keys are injected by the projection layer; negatives carry the
# remaining submission fields only.
_NEGATIVE_FIELDS = tuple(
    name for name in SUBMISSION_FIELDS if name not in ("schema_version", "task_id")
)

_ROOT_ANCHOR_BY_GRADE = {
    "source-anchored": "source_anchor",
    "parser-anchored": "parser_anchor",
    "report-derived": "log_anchor",
    "log-replay": "replay_anchor",
    "calibrated": "calibration_anchor",
}
_RANK_RE = re.compile(r"\brank-\d+\b", re.IGNORECASE)
_NODE_RE = re.compile(r"\bnode-[a-z0-9_.-]+\b", re.IGNORECASE)


def _non_empty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _public_scenario_texts(scenario: FaultScenario) -> tuple[str, ...]:
    """Return text projected to the agent-visible evidence surface."""
    texts = list(scenario.evidence_files.values())
    for entry in scenario.evidence_catalog:
        texts.append(json.dumps(entry, ensure_ascii=False, sort_keys=True))
    for view in scenario.replay_views:
        texts.append(json.dumps(view, ensure_ascii=False, sort_keys=True))
    return tuple(text for text in texts if isinstance(text, str))


def _validate_public_provenance(
    scenario: FaultScenario, spec: ScenarioSpec
) -> None:
    public_text = "\n".join(_public_scenario_texts(scenario))
    lowered = public_text.lower()
    if "pinned_commit" in lowered:
        raise ValueError(
            "public evidence/catalog/replay surfaces must not expose pinned_commit"
        )
    if any(pin.commit.lower() in lowered for pin in spec.pins):
        raise ValueError(
            "public evidence/catalog/replay surfaces must not expose a source pin commit"
        )


def _structured_fact(entry: Mapping[str, object]) -> bool:
    return _non_empty(entry.get("target")) and _non_empty(entry.get("expected"))


def _normalize_rank(value: object) -> str | None:
    text = str(value).strip().lower()
    if text.isdigit():
        return f"rank-{text}"
    return text if _RANK_RE.fullmatch(text) else None


def _normalize_node(value: object) -> str | None:
    text = str(value).strip().lower()
    return text if _NODE_RE.fullmatch(text) else None


def _rank_node_tokens(value: str) -> tuple[set[str], set[str]]:
    text = value.lower()
    return (
        {token for token in _RANK_RE.findall(text)},
        {token for token in _NODE_RE.findall(text)},
    )


def _authoritative_topology_mappings(
    scenario: FaultScenario,
    refs: tuple[str, ...] | list[str],
) -> dict[str, set[str]]:
    """Read rank placement only from cited deployment-topology evidence."""
    entries_by_id = {
        entry.get('id'): entry
        for entry in scenario.evidence_catalog
    }
    mappings: dict[str, set[str]] = {}
    for ref in refs:
        entry = entries_by_id.get(ref)
        if entry is None or entry.get("kind") != "deployment_topology":
            continue
        path = entry.get("path")
        if not isinstance(path, str) or path not in scenario.evidence_files:
            raise ValueError(
                f"deployment topology evidence {ref!r} has no readable path"
            )
        try:
            document = json.loads(scenario.evidence_files[path])
        except (json.JSONDecodeError, TypeError) as error:
            raise ValueError(
                f"deployment topology evidence {ref!r} is not valid JSON"
            ) from error
        if not isinstance(document, Mapping):
            raise ValueError(
                f"deployment topology evidence {ref!r} must be a JSON object"
            )
        if document.get("schema_version") != DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION:
            raise ValueError(
                f"deployment topology evidence {ref!r} requires schema_version "
                f"{DEPLOYMENT_TOPOLOGY_SCHEMA_VERSION!r}"
            )
        source = document.get("source")
        if not isinstance(source, Mapping):
            raise ValueError(
                f"deployment topology evidence {ref!r} requires source provenance"
            )
        if source.get("kind") != DEPLOYMENT_TOPOLOGY_SOURCE_KIND:
            raise ValueError(
                f"deployment topology evidence {ref!r} requires source.kind "
                f"{DEPLOYMENT_TOPOLOGY_SOURCE_KIND!r}"
            )
        if source.get("revision") != DEPLOYMENT_TOPOLOGY_SOURCE_REVISION:
            raise ValueError(
                f"deployment topology evidence {ref!r} requires source.revision "
                f"{DEPLOYMENT_TOPOLOGY_SOURCE_REVISION!r}"
            )
        server_list = document.get("server_list")
        if not isinstance(server_list, list):
            raise ValueError(
                f"deployment topology evidence {ref!r} requires server_list"
            )
        for server in server_list:
            if not isinstance(server, Mapping):
                raise ValueError(
                    f"deployment topology evidence {ref!r} has a non-object server"
                )
            node = _normalize_node(server.get("server_id"))
            devices = server.get("device")
            if node is None or not isinstance(devices, list):
                raise ValueError(
                    f"deployment topology evidence {ref!r} requires server_id and device"
                )
            for device in devices:
                if not isinstance(device, Mapping):
                    raise ValueError(
                        f"deployment topology evidence {ref!r} has a non-object device"
                    )
                rank = _normalize_rank(device.get("rank_id"))
                if rank is None:
                    raise ValueError(
                        f"deployment topology evidence {ref!r} has an invalid rank_id"
                    )
                mappings.setdefault(rank, set()).add(node)
    return mappings


def _cited_evidence_units(
    scenario: FaultScenario,
    refs: tuple[str, ...] | list[str],
) -> dict[str, str]:
    entries_by_id = {
        entry.get('id'): entry
        for entry in scenario.evidence_catalog
    }
    retained_by_id = {
        clue.id: clue
        for clue in scenario.removal.retained_clues
    }
    units: dict[str, str] = {}
    for ref in refs:
        parts: list[str] = []
        entry = entries_by_id.get(ref)
        if entry is not None:
            parts.extend(
                str(value)
                for key, value in entry.items()
                if key != "path" and value is not None
            )
            path = entry.get("path")
            if isinstance(path, str) and path in scenario.evidence_files:
                content = scenario.evidence_files[path]
                parts.append(content)
        clue = retained_by_id.get(ref)
        if clue is not None:
            parts.extend((clue.id, clue.kind, clue.target, clue.expected))
        if parts:
            units[ref] = "\n".join(parts).lower()
    return units


def _validate_gold_evidence_support(
    scenario: FaultScenario,
    gold: Mapping[str, object],
) -> None:
    target_values = tuple(gold.get("root_cause_targets", ()))
    location_values = tuple(gold.get("locations", ()))
    if not target_values and not location_values:
        return
    refs = tuple(gold.get("evidence_refs", ()))
    evidence_units = _cited_evidence_units(scenario, refs)
    support_text = "\n".join(evidence_units.values())
    topology_refs = {
        entry.get("id")
        for entry in scenario.evidence_catalog
        if entry.get("kind") == "deployment_topology"
    }
    cause_support_text = "\n".join(
        unit for ref, unit in evidence_units.items() if ref not in topology_refs
    )
    support_ranks, support_nodes = _rank_node_tokens(support_text)
    cause_support_ranks, cause_support_nodes = _rank_node_tokens(
        cause_support_text
    )
    for target in target_values:
        target_text = str(target).lower()
        target_rank_tokens, target_node_tokens = _rank_node_tokens(target_text)
        if target_rank_tokens or target_node_tokens:
            supported = (
                target_rank_tokens <= support_ranks
                and target_node_tokens <= support_nodes
            )
        else:
            supported = target_text in support_text
        if not supported:
            raise ValueError(
                f"gold root-cause target {target!r} is not supported by cited evidence"
            )
        if (
            not target_rank_tokens <= cause_support_ranks
            or not target_node_tokens <= cause_support_nodes
        ):
            raise ValueError(
                f"gold root-cause target {target!r} is supported only by "
                "deployment topology, not by cited causal evidence"
            )

    target_ranks = {
        token.lower()
        for target in target_values
        for token in _RANK_RE.findall(str(target))
    }
    normalized_chain_ranks = set()
    for step in scenario.chain.steps:
        rank = _normalize_rank(step.rank)
        if rank is not None:
            normalized_chain_ranks.add(rank)
    missing_chain_ranks = sorted(target_ranks - normalized_chain_ranks)
    if missing_chain_ranks:
        raise ValueError(
            "gold root-cause target ranks must appear in chain steps; missing "
            f"{missing_chain_ranks!r} from chain ranks "
            f"{sorted(normalized_chain_ranks)!r}"
        )
    target_nodes = {
        token.lower()
        for target in target_values
        for token in _NODE_RE.findall(str(target))
    }
    location_ranks = {
        token.lower()
        for location in location_values
        for token in _RANK_RE.findall(str(location))
    }
    location_nodes = {
        token.lower()
        for location in location_values
        for token in _NODE_RE.findall(str(location))
    }
    rank_conflicts = target_ranks - location_ranks if location_ranks else set()
    node_conflicts = target_nodes - location_nodes if location_nodes else set()
    if rank_conflicts or node_conflicts:
        raise ValueError(
            "gold root-cause targets conflict with gold locations: "
            f"ranks={sorted(rank_conflicts)}, nodes={sorted(node_conflicts)}"
        )

    mappings = _authoritative_topology_mappings(scenario, refs)
    conflicts = {
        rank: sorted(nodes)
        for rank, nodes in mappings.items()
        if len(nodes) > 1
    }
    if conflicts:
        raise ValueError(
            "gold rank/node mapping conflicts across cited evidence: "
            f"{conflicts}"
        )
    for location in location_values:
        rank_tokens = {
            token.lower()
            for token in _RANK_RE.findall(str(location))
        }
        node_tokens = {
            token.lower()
            for token in _NODE_RE.findall(str(location))
        }
        identity_tokens = rank_tokens | node_tokens
        if rank_tokens and node_tokens:
            for rank in rank_tokens:
                observed_nodes = mappings.get(rank)
                if not observed_nodes:
                    raise ValueError(
                        f"gold root-cause location {location!r} has rank/node "
                        "tokens without cited evidence for authoritative "
                        "deployment topology"
                    )
                for node in node_tokens:
                    if node not in observed_nodes:
                        raise ValueError(
                            "gold root-cause rank/node mapping conflicts with "
                            f"authoritative deployment topology for {rank}: "
                            f"expected {sorted(observed_nodes)}, got {node!r}"
                        )
        elif identity_tokens:
            evidence_rank_tokens = {
                token
                for unit in evidence_units.values()
                for token in _RANK_RE.findall(unit)
            }
            evidence_node_tokens = {
                token
                for unit in evidence_units.values()
                for token in _NODE_RE.findall(unit)
            }
            missing = {
                token
                for token in identity_tokens
                if token not in evidence_rank_tokens | evidence_node_tokens
            }
            if missing:
                raise ValueError(
                    f"gold root-cause location {location!r} has rank/node tokens "
                    f"without cited evidence: {sorted(missing)}"
                )
        elif not (
            str(location).lower() in support_text
            or _source_directory_matches_root_anchor(scenario, str(location))
        ):
            raise ValueError(
                f"gold root-cause location {location!r} is not supported by "
                "cited evidence or does not match sealed root anchor"
            )


def _source_directory_matches_root_anchor(
    scenario: FaultScenario,
    location: str,
) -> bool:
    anchor = scenario.chain.root_step.evidence
    if anchor.kind not in ("source_anchor", "parser_anchor"):
        return False
    path = anchor.file if anchor.kind == "source_anchor" else (anchor.file or anchor.ref)
    if not _non_empty(path):
        return False
    directory = posixpath.dirname(path.replace("\\", "/")).strip("/")
    if not directory:
        return False
    anchor_directory = f"{anchor.repo.rstrip('/')}/{directory}"
    return location.replace("\\", "/").rstrip("/").lower() == anchor_directory.lower()


def _check_submission_vocab(
    submission: dict,
    spec: ScenarioSpec,
    catalog_ids: set[str],
    label: str,
    required_fields: tuple[str, ...] = SUBMISSION_FIELDS,
) -> None:
    missing = [name for name in required_fields if name not in submission]
    if missing:
        raise ValueError(f"{label} submission missing fields: {missing}")
    for key in ("root_cause_types", "root_cause_targets", "locations"):
        for value in submission[key]:
            if value not in spec.vocab[key]:
                raise ValueError(f"{label} {key} value {value!r} outside frozen vocab")
    for value in submission["domains"]:
        if value not in spec.domains:
            raise ValueError(f"{label} domains value {value!r} outside spec.domains")
    refs = submission["evidence_refs"]
    if not refs:
        raise ValueError(f"{label} evidence_refs must be non-empty")
    for ref in refs:
        if ref not in catalog_ids:
            raise ValueError(f"{label} evidence ref {ref!r} not in evidence catalog")


def validate_scenario(scenario: FaultScenario, spec: ScenarioSpec) -> None:
    spec.validate()
    _validate_public_provenance(scenario, spec)
    if not _SCENARIO_ID_RE.match(scenario.scenario_id):
        raise ValueError(
            "scenario_id must encode entry code and neutral index only: "
            f"{scenario.scenario_id!r}"
        )
    vocab_words = spec.vocab["root_cause_types"]
    vocab_tokens = {
        token
        for word in vocab_words
        for token in word.lower().split("_")
        if len(token) >= 4
    }
    id_segments = scenario.scenario_id.lower().split(".")[1:]
    path_texts = [path.lower() for path in scenario.evidence_files]
    for word in vocab_words:
        if any(word.lower() in text for text in path_texts) or any(
            word.lower() in segment for segment in id_segments
        ):
            raise ValueError(
                f"scenario_id/evidence paths leak root-cause word {word!r} (§3.6)"
            )
    for segment in id_segments:
        tokens = set(segment.split("_"))
        leaked = tokens & vocab_tokens
        if leaked:
            raise ValueError(
                f"scenario_id segment {segment!r} leaks root-cause semantics "
                f"{sorted(leaked)} (§3.6)"
            )
    leaked_phrases = symptom_leakage(scenario)
    if leaked_phrases:
        raise ValueError(
            "symptom summary leaks root-cause mechanism phrases "
            f"{list(leaked_phrases)} (§3.6)"
        )
    if scenario.family not in spec.families:
        raise ValueError(f"family {scenario.family!r} not in spec.families")
    if scenario.difficulty not in DIFFICULTY_LEVELS:
        raise ValueError(
            f"difficulty {scenario.difficulty!r} outside frozen vocabulary "
            f"{DIFFICULTY_LEVELS} (§3.7)"
        )
    if not scenario.track:
        raise ValueError("track must be non-empty")
    if (
        not isinstance(scenario.base_scene_group, str)
        or not scenario.base_scene_group.strip()
    ):
        raise ValueError(
            "base_scene_group must identify the frozen variant lineage"
        )
    scenario.chain.validate()
    scenario.removal.validate(scenario.chain)
    # Anchor-quality gate (§6.1): the root cause must carry the strongest
    # anchor available for its declared evidence grade. Environmental events
    # use a doc fallback and are separately constrained by the frozen
    # allowlist below.
    root_step = scenario.chain.root_step
    if not root_step.environmental_event:
        expected_kind = _ROOT_ANCHOR_BY_GRADE.get(scenario.evidence_grade)
        if expected_kind is None or root_step.evidence.kind != expected_kind:
            raise ValueError(
                "root-cause step anchor does not match evidence grade "
                f"{scenario.evidence_grade!r}; expected {expected_kind!r}, "
                f"got {root_step.evidence.kind!r} (§6.1)"
            )
    if root_step.environmental_event and spec.environmental_root_types is not None:
        outside = set(scenario.root_cause.types) - set(spec.environmental_root_types)
        if outside:
            raise ValueError(
                f"environmental declaration types {sorted(outside)} outside the "
                "frozen environmental allowlist (§6.1)"
            )
    entry_codes = set(scenario.symptom.get("entry_codes", ()))
    covered_codes: set[str] = set()
    for step in scenario.chain.steps:
        if not step.entry_code:
            continue
        if step.evidence.kind != "source_anchor":
            raise ValueError(
                f"entry-code report step {step.node!r} requires a source_anchor (§6.1)"
            )
        verified_entry_anchors = (
            spec.entry_anchors.get(step.entry_code, ())
            if spec.entry_anchors is not None
            else ()
        )
        if spec.entry_anchors is not None and not any(
            step.evidence.same_reference(anchor)
            for anchor in verified_entry_anchors
        ):
            raise ValueError(
                f"entry-code report step {step.node!r} anchor is not in the "
                f"verified anchor catalog for {step.entry_code} (§6.1)"
            )
        if step.entry_code not in entry_codes:
            raise ValueError(
                f"step entry_code {step.entry_code!r} outside symptom.entry_codes"
            )
        covered_codes.add(step.entry_code)
    uncovered = entry_codes - covered_codes
    if uncovered:
        raise ValueError(
            f"symptom entry codes {sorted(uncovered)} not reported by any chain step"
        )
    if scenario.evidence_grade != scenario.chain.grade:
        raise ValueError(
            "evidence_grade must equal the weakest chain anchor grade: "
            f"{scenario.evidence_grade!r} != {scenario.chain.grade!r}"
        )
    scenario.root_cause.validate()
    for step in scenario.chain.steps:
        if step.domain not in spec.domains:
            raise ValueError(f"chain domain {step.domain!r} outside spec.domains")
    for path, content in scenario.evidence_files.items():
        if not path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"evidence path must be absolute and non-escaping: {path!r}")
        if not isinstance(content, str):
            raise ValueError(f"evidence file {path!r} content must be text")
        if path.lower().endswith(".json"):
            try:
                json.loads(content)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"evidence file {path!r} has a .json suffix but is not valid JSON"
                ) from exc
    retained_clues_by_id = {
        clue.id: clue
        for clue in scenario.removal.retained_clues
    }
    catalog_ids: set[str] = set()
    evidence_paths: set[str] = set()
    for entry in scenario.evidence_catalog:
        entry_id = entry.get("id")
        if not entry_id or entry_id in catalog_ids:
            raise ValueError(f"evidence catalog id missing or duplicated: {entry_id!r}")
        catalog_ids.add(entry_id)
        retained = retained_clues_by_id.get(entry_id)
        if retained is not None and retained.kind != entry.get("kind"):
            raise ValueError(
                f"retained clue {entry_id!r} kind {retained.kind!r} disagrees "
                f"with catalog kind {entry.get('kind')!r}"
            )
        path = entry.get("path")
        if _non_empty(path):
            if path in evidence_paths:
                raise ValueError(
                    f"duplicate evidence path in catalog for {entry_id!r}: {path!r}"
                )
            evidence_paths.add(path)
        if entry.get("kind") == "deployment_topology":
            _ = _authoritative_topology_mappings(scenario, (entry_id,))
        if entry.get("kind") == "absence_signal":
            retained = retained_clues_by_id.get(entry_id)
            has_retained_fact = retained is not None and bool(
                retained.target.strip() and retained.expected.strip()
            )
            if _non_empty(path):
                if path not in scenario.evidence_files:
                    raise ValueError(
                        f"absence catalog entry {entry_id!r} path not in evidence files"
                    )
            elif not (_structured_fact(entry) or has_retained_fact):
                raise ValueError(
                    f"absence catalog entry {entry_id!r} requires an evidence path "
                    "or structured target/expected fact"
                )
        elif path not in scenario.evidence_files:
            raise ValueError(f"catalog entry {entry_id!r} path not in evidence files")
    orphan_evidence_paths = sorted(
        set(scenario.evidence_files) - evidence_paths
    )
    if orphan_evidence_paths:
        raise ValueError(
            "evidence files are not covered by any path-backed catalog entry: "
            f"{orphan_evidence_paths}"
        )
    gold = scenario.gold_submission()
    _check_submission_vocab(gold, spec, catalog_ids, "gold")
    _validate_gold_evidence_support(scenario, gold)
    _check_submission_vocab(
        dict(scenario.negative_submission), spec, catalog_ids, "negative", _NEGATIVE_FIELDS
    )
    if len(scenario.competing_causes) < 2:
        raise ValueError("at least two competing causes are required")
    for cause in scenario.competing_causes:
        if cause not in spec.vocab["root_cause_types"]:
            raise ValueError(f"competing cause {cause!r} outside frozen vocab")
    if scenario.ambiguous:
        if not scenario.requested_observations or not scenario.distinguishing_observables:
            raise ValueError(
                "ambiguous scenario requires requested_observations and "
                "distinguishing_observables"
            )
        if gold["status"] != "insufficient_evidence":
            raise ValueError(
                "ambiguous scenario gold must request evidence, not conclude: "
                f"expected insufficient_evidence, got {gold['status']!r}"
            )
        public_evidence = "\n".join(
            (
                *scenario.evidence_files.values(),
                *(
                    str(entry)
                    for entry in scenario.evidence_catalog
                    if entry.get("kind") != "absence_signal"
                ),
                *(view.get("stdout", "") for view in scenario.replay_views),
            )
        )
        present = [
            observation
            for observation in scenario.requested_observations
            if observation in public_evidence
        ]
        if present:
            raise ValueError(
                "ambiguous requested observations are already present in "
                f"public evidence: {present}"
            )
        related = any(
            set(observation.lower().split())
            & set(observable.lower().split())
            for observation in scenario.requested_observations
            for observable in scenario.distinguishing_observables
        )
        if not related:
            raise ValueError(
                "ambiguous requested observations are unrelated to "
                "distinguishing observables"
            )
        if scenario.negative_submission.get("status") != "concluded":
            raise ValueError(
                "ambiguous negative submission must be a concluded competing guess"
            )
        outside_competing = set(
            scenario.negative_submission["root_cause_types"]
        ) - set(scenario.competing_causes)
        if outside_competing:
            raise ValueError(
                "ambiguous negative root causes must be drawn from competing_causes: "
                f"{sorted(outside_competing)}"
            )
    elif list(scenario.negative_submission["root_cause_types"]) == gold["root_cause_types"]:
        raise ValueError("negative submission must differ from gold root cause types")


__all__ = ["validate_scenario"]
