"""Regression coverage for A2 review fixes across HCCL and IC scenarios."""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import pytest

from tests.faultsrc.pin_roots import configured_pin_root


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = (
    REPO_ROOT / "data_designer" / "pipelines" / "faultsrc" / "scenarios" / "data"
)
DATA_FILES = (
    DATA_ROOT / "hccl_catalog.json",
    DATA_ROOT / "initial" / "execution-sync.json",
    DATA_ROOT / "initial" / "build-handshake.json",
    DATA_ROOT / "initial" / "ranktable-config.json",
)

TARGET_IDS = (
    "fault.hccl.ei0002.001",
    "fault.hccl.ei0015.003",
    "fault.ic.ei0002.001",
    "fault.ic.ei0002.201",
    "fault.ic.ei0002.204",
    "fault.ic.ei0015.203",
    "fault.ic.ei0016.001",
    "fault.ic.ei0016.002",
    "fault.ic.ei0016.003",
    "fault.ic.ei0016.004",
    "fault.ic.ei0016.005",
)

EI0002_TARGETS = {
    "fault.hccl.ei0002.001": tuple(range(4)),
    "fault.ic.ei0002.001": tuple(range(8)),
    "fault.ic.ei0002.201": tuple(range(1, 5)),
    "fault.ic.ei0002.204": tuple(range(2, 6)),
}


def _walk_nodes(value: Any) -> Iterator[Any]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_nodes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_nodes(child)


def _iter_mappings(
    value: Any, key_hint: str | None = None
) -> Iterator[tuple[str | None, dict[str, Any]]]:
    if isinstance(value, dict):
        yield key_hint, value
        for key, child in value.items():
            yield from _iter_mappings(
                child, key if isinstance(key, str) else None
            )
    elif isinstance(value, list):
        for child in value:
            yield from _iter_mappings(child, None)


@lru_cache(maxsize=1)
def _load_data_files() -> dict[Path, Any]:
    return {
        path: json.loads(path.read_text(encoding="utf-8"))
        for path in DATA_FILES
    }


@lru_cache(maxsize=None)
def _scenario(scenario_id: str) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    id_fields = (
        "id",
        "scenario_id",
        "case_id",
        "fault_id",
        "name",
        "scenario",
    )
    for root in _load_data_files().values():
        for key_hint, node in _iter_mappings(root):
            matched = key_hint == scenario_id or any(
                node.get(field) == scenario_id for field in id_fields
            )
            if not matched:
                continue
            serialized = json.dumps(node, ensure_ascii=False, sort_keys=True)
            if serialized in seen:
                continue
            seen.add(serialized)
            candidates.append(node)
    assert candidates, f"scenario {scenario_id} not found in faultsrc data"
    return max(candidates, key=lambda node: len(json.dumps(node)))


def _serialized(scenario: dict[str, Any]) -> str:
    return json.dumps(scenario, ensure_ascii=False, sort_keys=True)


def _values_for_key(value: Any, target_key: str) -> Iterator[Any]:
    for node in _walk_nodes(value):
        if target_key in node:
            yield node[target_key]


def _flatten_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _flatten_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _flatten_strings(child)


def _evidence_blobs(
    scenario: dict[str, Any], predicate: Any
) -> list[str]:
    blobs: list[str] = []
    for node in _walk_nodes(scenario):
        for key in ("evidence_files", "files"):
            files = node.get(key)
            if not isinstance(files, dict):
                continue
            for path, value in files.items():
                if not isinstance(path, str):
                    continue
                if not predicate(path.replace("\\", "/")):
                    continue
                if isinstance(value, str):
                    blobs.append(value)
                else:
                    blobs.extend(_flatten_strings(value))
        paths = [
            node.get(key)
            for key in (
                "path",
                "file",
                "filename",
                "name",
                "relative_path",
            )
            if isinstance(node.get(key), str)
        ]
        if not any(predicate(path.replace("\\", "/")) for path in paths):
            continue
        for key in ("content", "text", "data", "body", "excerpt", "sample", "lines"):
            value = node.get(key)
            if isinstance(value, str):
                blobs.append(value)
            elif isinstance(value, list):
                blobs.append("\n".join(str(item) for item in value))
    return blobs


def _anchors(scenario: dict[str, Any]) -> list[tuple[str, int]]:
    anchors: list[tuple[str, int]] = []
    for node in _walk_nodes(scenario):
        file_value = next(
            (
                node.get(key)
                for key in (
                    "file",
                    "path",
                    "file_path",
                    "source_file",
                    "relative_path",
                )
                if isinstance(node.get(key), str) and node.get(key)
            ),
            None,
        )
        if file_value is None:
            continue
        lines: set[int] = set()
        for key in ("line", "start_line", "line_no"):
            value = node.get(key)
            if isinstance(value, int):
                lines.add(value)
            elif isinstance(value, str) and value.isdigit():
                lines.add(int(value))
        values = node.get("lines")
        if isinstance(values, list):
            for value in values:
                if isinstance(value, int):
                    lines.add(value)
                elif isinstance(value, str) and value.isdigit():
                    lines.add(int(value))
        normalized = file_value.replace("\\", "/")
        anchors.extend((normalized, line) for line in lines)
    return anchors


def _has_anchor(
    anchors: list[tuple[str, int]], suffix: str, line: int
) -> bool:
    return any(path.endswith(suffix) and found_line == line for path, found_line in anchors)


def _has_rank(text: str, rank: int) -> bool:
    for match in re.finditer(
        r"\brank(?:\s*[:=_-]?\s*|\s*[\[\(]\s*)(\d+)", text, re.I
    ):
        if int(match.group(1)) == rank:
            return True
    for match in re.finditer(
        r"\brank[-_ ]?(\d+)\s*(?:\.\.|-|to|through)\s*rank[-_ ]?(\d+)",
        text,
        re.I,
    ):
        start, end = int(match.group(1)), int(match.group(2))
        if start <= rank <= end:
            return True
    return False


def _catalog_entries(scenario: dict[str, Any]) -> dict[str, dict[str, Any]]:
    catalogs = [
        value
        for value in _values_for_key(scenario, "evidence_catalog")
        if isinstance(value, (dict, list))
    ]
    assert catalogs, "scenario has no evidence_catalog"

    entries: dict[str, dict[str, Any]] = {}
    for catalog in catalogs:
        if isinstance(catalog, dict):
            for key, value in catalog.items():
                if isinstance(key, str) and isinstance(value, dict):
                    entries.setdefault(key, value)
        for node in _walk_nodes(catalog):
            if isinstance(node, dict) and isinstance(node.get("id"), str):
                entries.setdefault(node["id"], node)
    return entries


def test_a2_review_target_scenarios_are_present() -> None:
    for scenario_id in TARGET_IDS:
        assert _scenario(scenario_id)


def test_a2_review_ei0002_targets_rule_out_task_sequence_mismatch() -> None:
    for scenario_id in EI0002_TARGETS:
        scenario = _scenario(scenario_id)
        serialized = _serialized(scenario)
        assert "ev.absence.signal" not in serialized, scenario_id
        retained_ids = {
            clue.get("id")
            for clue in scenario.get("removal", {}).get("retained_clues", [])
            if isinstance(clue, dict)
        }
        assert {
            "ev.entry.all_entered",
            "ev.taskseq.aligned",
        } <= retained_ids, scenario_id
        distinguishing = " ".join(
            str(item) for item in scenario.get("distinguishing_observables", [])
        )
        assert re.search(r"task[-_ ]?sequence", distinguishing, re.I), scenario_id
        assert (
            "task_sequence_mismatch" in serialized
            or re.search(r"task sequence mismatch", serialized, re.I) is not None
        ), scenario_id


def test_a2_review_ei0002_evidence_covers_all_ranks_and_sequence_alignment() -> None:
    for scenario_id, ranks in EI0002_TARGETS.items():
        scenario = _scenario(scenario_id)
        entry_blobs = _evidence_blobs(
            scenario, lambda path: path.endswith("entry-times.log")
        )
        sequence_blobs = _evidence_blobs(
            scenario,
            lambda path: "task" in path.lower() and "seq" in path.lower(),
        )
        assert entry_blobs, f"{scenario_id}: missing entry-times.log evidence"
        assert sequence_blobs, f"{scenario_id}: missing task-sequence alignment evidence"
        entry_text = "\n".join(entry_blobs)
        sequence_text = "\n".join(sequence_blobs)
        for rank in ranks:
            assert _has_rank(entry_text, rank), f"{scenario_id}: entry-times rank-{rank}"
            assert _has_rank(
                sequence_text, rank
            ), f"{scenario_id}: task-sequence rank-{rank}"


def test_a2_review_ei0002_plog_timeouts_match_trace_ranks() -> None:
    for scenario_id, ranks in EI0002_TARGETS.items():
        scenario = _scenario(scenario_id)
        plog_blobs = _evidence_blobs(
            scenario, lambda path: "/plog/" in path
        )
        assert plog_blobs, scenario_id
        timeout_lines = [
            line
            for line in "\n".join(plog_blobs).splitlines()
            if "timeout" in line.lower()
            and ("ei0002" in line.lower() or "notify wait" in line.lower())
        ]
        stalled: set[int] = set()
        for target in scenario.get("root_cause", {}).get("targets", []):
            if not isinstance(target, str):
                continue
            match = re.search(r"rank[-_ ]?(\d+)", target, re.I)
            if match:
                stalled.add(int(match.group(1)))
        assert len(timeout_lines) == len(ranks) - len(stalled), scenario_id
        if scenario_id == "fault.ic.ei0002.001":
            reported = {
                int(match.group(1))
                for line in timeout_lines
                for match in re.finditer(r"rank\[(\d+)\]", line)
            }
            assert reported == set(ranks) - {6}, scenario_id


@pytest.mark.parametrize(
    "scenario_id",
    (
        "fault.hccl.ei0015.003",
        "fault.ic.ei0015.203",
        "fault.ic.ei0016.003",
    ),
)
def test_a2_review_ei0015_anchors_timeout_budget_and_report(
    scenario_id: str,
) -> None:
    anchors = _anchors(_scenario(scenario_id))
    assert _has_anchor(anchors, "topoinfo_exchange_agent.cc", 448), scenario_id
    assert _has_anchor(anchors, "topoinfo_exchange_agent.cc", 456), scenario_id
    assert not _has_anchor(anchors, "topoinfo_exchange_agent.cc", 455), scenario_id


def test_a2_review_ic_ei0016_003_timeline_explains_120s_timeout() -> None:
    text = _serialized(_scenario("fault.ic.ei0016.003"))
    for timestamp in ("11:56:37", "11:58:37", "11:58:50", "11:58:52"):
        assert timestamp in text, timestamp
    assert "120" in text


def test_a2_review_ic_ei0016_004_uses_controller_anchors() -> None:
    anchors = _anchors(_scenario("fault.ic.ei0016.004"))
    assert _has_anchor(anchors, "pod.go", 195)
    assert _has_anchor(anchors, "pod.go", 219)
    assert _has_anchor(anchors, "topoinfo_exchange_agent.cc", 456)
    assert not any("topoinfo_ranktableParser.cc" in path for path, _ in anchors)


def test_a2_review_ic_ei0016_005_uses_job_launcher_and_parser_anchors() -> None:
    anchors = _anchors(_scenario("fault.ic.ei0016.005"))
    assert _has_anchor(anchors, "pod.go", 178)
    assert _has_anchor(anchors, "common.go", 152)
    assert _has_anchor(anchors, "topoinfo_ranktableParser.cc", 117)


def test_a2_review_ic_ei0015_203_logs_cover_all_participating_ranks() -> None:
    scenario = _scenario("fault.ic.ei0015.203")
    entry_blobs = _evidence_blobs(
        scenario, lambda path: path.endswith("entry-times.log")
    )
    nic_blobs = _evidence_blobs(
        scenario, lambda path: path.endswith("nic-config.log")
    )
    assert entry_blobs
    assert nic_blobs
    entry_text = "\n".join(entry_blobs)
    nic_text = "\n".join(nic_blobs)
    for rank in range(1, 5):
        assert _has_rank(entry_text, rank), f"entry-times rank-{rank}"
        assert _has_rank(nic_text, rank), f"nic-config rank-{rank}"
    for token in (
        "7989",
        "7991",
        "04:14:01.100.000",
        "04:14:03.100.000",
        "deviceLogicId[1]",
    ):
        assert token in entry_text, token
    assert "HCCL_SOCKET_IFNAME=eth0" in nic_text


def test_a2_review_absence_signals_are_specific_and_resolvable() -> None:
    for scenario_id in TARGET_IDS:
        scenario = _scenario(scenario_id)
        signal_lists = [
            value
            for value in _values_for_key(scenario, "absence_signals")
            if isinstance(value, list)
        ]
        if not signal_lists:
            continue
        entries = _catalog_entries(scenario)
        for signals in signal_lists:
            assert len(signals) == len(set(signals)), scenario_id
            for signal in signals:
                assert isinstance(signal, str) and signal, scenario_id
                assert signal != "ev.absence.signal", scenario_id
                assert signal in entries, f"{scenario_id}: missing catalog entry {signal}"
                entry = entries[signal]
                assert entry.get("kind") == "absence_signal", (
                    scenario_id,
                    signal,
                )
                assert str(entry.get("target") or "").strip(), (
                    scenario_id,
                    signal,
                )
                assert str(entry.get("expected") or "").strip(), (
                    scenario_id,
                    signal,
                )


_A2_ANCHOR_PATTERN = re.compile(
    r"([A-Za-z0-9_./-]+\.(?:cc|cpp|c|h|hpp|go)):(\d+)"
)


def _a2_walk_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _a2_walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _a2_walk_dicts(child)


def _a2_find_scenario(scenario_id):
    for path in DATA_FILES:
        payload = json.loads(path.read_text(encoding="utf-8"))

        for node in _a2_walk_dicts(payload):
            if scenario_id in node and isinstance(node[scenario_id], dict):
                return node[scenario_id]
            for key in ("scenario_id", "case_id", "id", "name"):
                if node.get(key) == scenario_id:
                    return node

        candidates = []
        for node in _a2_walk_dicts(payload):
            if scenario_id not in json.dumps(node, ensure_ascii=False):
                continue
            keys = set(node)
            if keys.intersection(
                {
                    "evidence",
                    "evidence_refs",
                    "retained_clues",
                    "root_cause",
                    "steps",
                }
            ):
                candidates.append(node)
        if candidates:
            return min(
                candidates,
                key=lambda node: len(json.dumps(node, ensure_ascii=False)),
            )
    raise AssertionError(f"scenario not found: {scenario_id}")


def _a2_scenario_text(scenario_id):
    return json.dumps(_a2_find_scenario(scenario_id), ensure_ascii=False)


def _a2_anchor_pairs(scenario):
    pairs = set()
    for match in _A2_ANCHOR_PATTERN.finditer(
        json.dumps(scenario, ensure_ascii=False)
    ):
        pairs.add((Path(match.group(1)).name, int(match.group(2))))

    for node in _a2_walk_dicts(scenario):
        path_value = None
        for key in ("path", "file", "file_path", "source_path", "repo_path"):
            value = node.get(key)
            if isinstance(value, str) and value:
                path_value = value
                break
        line_value = None
        for key in ("line", "line_number", "start_line"):
            value = node.get(key)
            if isinstance(value, int):
                line_value = value
                break
        if path_value is not None and line_value is not None:
            pairs.add((Path(path_value).name, line_value))
    return pairs


def _a2_pin_root():
    root = configured_pin_root()
    if not root.is_dir():
        pytest.skip("source pin root is not configured or unavailable")
    return Path(root)


def _a2_pin_line(root, basename, line_number, repo_hint, expected_token=None):
    candidates = []
    for path in root.rglob(basename):
        if repo_hint not in path.parts:
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        if line_number > len(lines):
            continue
        text = lines[line_number - 1]
        if expected_token is None or expected_token in text:
            candidates.append((path, text))
    return candidates


def test_a2_review_pin_anchors_exist_in_real_source():
    pin_root = _a2_pin_root()
    expected_anchors = {
        "fault.hccl.ei0015.003": {
            ("topoinfo_exchange_agent.cc", 448, "hcomm"),
            ("topoinfo_exchange_agent.cc", 456, "hcomm"),
        },
        "fault.ic.ei0015.203": {
            ("topoinfo_exchange_agent.cc", 448, "hcomm"),
            ("topoinfo_exchange_agent.cc", 456, "hcomm"),
        },
        "fault.ic.ei0016.002": {
            ("host_rdma_connection.cc", 125, "hcomm"),
            ("rs_rdma.c", 2395, "hcomm"),
            ("hccl_socket_manager.cc", 820, "hcomm"),
        },
        "fault.ic.ei0016.003": {
            ("topoinfo_exchange_agent.cc", 448, "hcomm"),
            ("topoinfo_exchange_agent.cc", 456, "hcomm"),
        },
        "fault.ic.ei0016.004": {
            ("pod.go", 195, "mind-cluster"),
            ("pod.go", 219, "mind-cluster"),
            ("topoinfo_exchange_agent.cc", 456, "hcomm"),
        },
        "fault.ic.ei0016.005": {
            ("pod.go", 178, "mind-cluster"),
            ("common.go", 152, "mind-cluster"),
            ("topoinfo_ranktableParser.cc", 117, "hcomm"),
        },
    }

    for scenario_id, anchors in expected_anchors.items():
        actual = _a2_anchor_pairs(_a2_find_scenario(scenario_id))
        for basename, line_number, repo_hint in anchors:
            assert (basename, line_number) in actual, (
                scenario_id,
                basename,
                line_number,
                sorted(actual),
            )
            assert _a2_pin_line(
                pin_root, basename, line_number, repo_hint
            ), f"{scenario_id}: {basename}:{line_number} does not resolve in {repo_hint}"


def test_a2_review_pin_mechanisms_match_scenario_semantics():
    pin_root = _a2_pin_root()

    timeout_lines = _a2_pin_line(
        pin_root,
        "topoinfo_exchange_agent.cc",
        448,
        "hcomm",
        "GetExternalInputHcclLinkTimeOut",
    )
    assert timeout_lines
    assert _a2_pin_line(
        pin_root,
        "topoinfo_exchange_agent.cc",
        456,
        "hcomm",
        "RPT_INPUT_ERR",
    )
    assert _a2_pin_line(
        pin_root,
        "topoinfo_exchange_agent.cc",
        457,
        "hcomm",
        "EI0015",
    )
    assert _a2_pin_line(
        pin_root,
        "topoinfo_ranktableParser.cc",
        117,
        "hcomm",
        "RPT_INPUT_ERR",
    )
    assert _a2_pin_line(
        pin_root,
        "topoinfo_ranktableParser.cc",
        118,
        "hcomm",
        "EI0004",
    )
    assert _a2_pin_line(
        pin_root,
        "pod.go",
        195,
        "mind-cluster",
    )
    assert _a2_pin_line(
        pin_root,
        "pod.go",
        219,
        "mind-cluster",
    )
    assert _a2_pin_line(
        pin_root,
        "pod.go",
        178,
        "mind-cluster",
    )
    assert _a2_pin_line(
        pin_root,
        "common.go",
        152,
        "mind-cluster",
        "os.OpenFile",
    )
    assert _a2_pin_line(
        pin_root,
        "ascend910.go",
        1402,
        "mind-cluster",
        "WaitNpuReadyTime",
    )

    fault_code = _a2_pin_line(
        pin_root,
        "fault_code.go",
        75,
        "mind-cluster",
        "WaitNpuReadyTime",
    )
    assert fault_code
    assert "30" in fault_code[0][1]


def test_a2_review_scenario_evidence_and_timeline_contracts():
    for scenario_id in (
        "fault.hccl.ei0002.001",
        "fault.ic.ei0002.001",
        "fault.ic.ei0002.201",
        "fault.ic.ei0002.204",
    ):
        text = _a2_scenario_text(scenario_id)
        assert "ev.entry.all_entered" in text, scenario_id
        assert "ev.taskseq.aligned" in text, scenario_id
        assert "ev.absence.signal" not in text, scenario_id

    expected_absences = {
        "fault.hccl.ei0002.001": "ev.rank2.no_cqe",
        "fault.ic.ei0002.001": "ev.rank6.no_cqe",
        "fault.ic.ei0002.201": "ev.rank3.no_cqe",
        "fault.ic.ei0002.204": "ev.rank4.no_cqe",
    }
    for scenario_id, absence_id in expected_absences.items():
        assert absence_id in _a2_scenario_text(scenario_id), scenario_id

    retained_state_records = {
        "fault.ic.ei0016.001": "ev.host.interfaces",
        "fault.ic.ei0016.004": "ev.events.no_complete",
        "fault.ic.ei0016.005": "ev.dir.no_file",
    }
    for scenario_id, retained_id in retained_state_records.items():
        scenario = _scenario(scenario_id)
        assert scenario["removal"]["absence_signals"] == [], scenario_id
        retained_ids = {
            clue["id"]
            for clue in scenario["removal"]["retained_clues"]
        }
        assert retained_id in retained_ids, (scenario_id, retained_id)
        entry = _catalog_entries(scenario)[retained_id]
        assert entry.get("kind") == "state_record", (scenario_id, retained_id)
        assert entry.get("path"), (scenario_id, retained_id)

    ei0015_203 = _a2_scenario_text("fault.ic.ei0015.203")
    for token in (
        "04:14:01.100.000",
        "04:14:03.100.000",
        "7989",
        "7991",
        "HCCL_SOCKET_IFNAME=eth0",
    ):
        assert token in ei0015_203, token

    ei0016_003 = _a2_scenario_text("fault.ic.ei0016.003")
    for token in ("11:56:37", "11:58:37", "11:58:50", "11:58:52"):
        assert token in ei0016_003, token

    for scenario_id in TARGET_IDS:
        scenario = _a2_find_scenario(scenario_id)
        assert scenario

def test_a2_source_anchors_resolve_strictly_against_pins():
    import os
    from pathlib import Path

    from data_designer.pipelines.faultsrc.frozen_anchor_migration import (
        CHECKOUT_DIRS,
    )
    from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
    from data_designer.pipelines.faultsrc.source_pins import (
        AnchorRef,
        resolve_source_anchor,
    )

    pin_root = _a2_pin_root()
    pins = load_pin_entries()

    resolved_by_scenario = {}
    for scenario_id in TARGET_IDS:
        count = 0
        for evidence in _walk_nodes(_scenario(scenario_id)):
            if evidence.get("kind") != "source_anchor":
                continue
            assert str(evidence.get("expected_text") or "").strip(), (
                scenario_id,
                evidence.get("file"),
                evidence.get("line"),
            )
            repo = evidence["repo"]
            checkout = CHECKOUT_DIRS[repo]
            pin_entry = pins[repo]
            commit = (
                pin_entry["commit"]
                if isinstance(pin_entry, dict)
                else pin_entry.commit
            )
            resolve_source_anchor(
                AnchorRef(**evidence),
                pin_root / checkout,
                commit=commit,
            )
            count += 1
        resolved_by_scenario[scenario_id] = count

    assert all(count > 0 for count in resolved_by_scenario.values())


def test_d2_ei0016_003_uses_environmental_slow_node_anchor() -> None:
    scenario = _scenario("fault.ic.ei0016.003")
    root = scenario["chain"]["steps"][0]

    assert scenario["root_cause"]["types"] == ["slow_node"]
    assert root["environmental_event"] is True
    assert root["evidence"]["kind"] == "doc_anchor"
    assert root["evidence"]["ref"].endswith(
        "rank_server_socket_timeout_EI0015.md"
    )
    assert root["evidence"].get("line") is None
    assert "WaitNpuReadyTime" not in _serialized(scenario)


def test_d2_ei0016_201_reports_only_observed_ranks_and_tls_switch_check() -> None:
    scenario = _scenario("fault.ic.ei0016.201")
    steps = scenario["chain"]["steps"]

    assert scenario["symptom"]["observed_scope"] == "partial-ranks"
    assert scenario["symptom"]["summary"].endswith(
        "on rank-1 and rank-2 while both processes remain alive"
    )
    assert [step["evidence"]["line"] for step in steps] == [397, 1071, 1146]
    assert steps[1]["node"] == "tls_switch_inconsistent"
    assert steps[1]["evidence"]["function"].endswith(
        "VerifyClusterTlsConsistency"
    )
    replay = scenario["replay_views"][0]["stdout"]
    assert "rank-1" in replay and "rank-2" in replay
    assert "rank-3" not in replay and "rank-4" not in replay


def test_d2_ei0017_002_absence_is_no_process_exit_not_presence() -> None:
    scenario = _scenario("fault.ic.ei0017.002")
    catalog = _catalog_entries(scenario)

    assert scenario["removal"]["absence_signals"] == [
        "no-peer-process-exit-record"
    ]
    assert "ev.absence.signal" not in catalog
    absence = catalog["ev.absence.peer_process_exit"]
    assert absence["kind"] == "absence_signal"
    assert "no peer process exit record" in absence["expected"]
    process = catalog["ev.peer.process_presence"]
    assert process["path"].endswith("process-heartbeat.log")
    assert any(
        clue["id"] == "ev.peer.process_presence"
        for clue in scenario["removal"]["retained_clues"]
    )
