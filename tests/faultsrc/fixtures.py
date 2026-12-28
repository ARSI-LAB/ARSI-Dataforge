"""Synthetic fixture scenarios for faultsrc tests.

Anchors and log lines here are TEST-ONLY illustrations, not verified facts
about any pinned Ascend version. Real anchor catalogs are a later S0
deliverable requiring pinned repositories and human review.
"""

from __future__ import annotations

import dataclasses
import zlib

from data_designer.pipelines.faultsrc.chain import CausalChain, ChainStep, Clock
from data_designer.pipelines.faultsrc.dedup import canonical_content_digest
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import (
    FaultScenario,
    RootCauseSpec,
    ScenarioSpec,
)
from data_designer.pipelines.faultsrc.removal import RemovalSpec, RetainedClue
from data_designer.pipelines.faultsrc.scenario_data import attach_deployment_topology
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.source_pins import SourcePin


def assert_logical_split_isolation(catalog, plan) -> None:
    """Assert scene groups and exact duplicate content stay within one split."""
    holdout = set(plan["holdout"])
    ood_probe = set(plan["views"]["ood_probe"])
    if not ood_probe <= holdout:
        raise AssertionError("OOD probe must be a subset of the holdout split")
    if set(plan["views"]["non_ood_holdout"]) != holdout - ood_probe:
        raise AssertionError("non-OOD holdout must exclude the OOD probe split")

    scenario_by_id = {scenario.scenario_id: scenario for scenario in catalog}
    group_splits: dict[str, set[str]] = {}
    digest_splits: dict[str, set[str]] = {}
    for split in ("search_train", "validation", "holdout"):
        for scenario_id in plan[split]:
            scenario = scenario_by_id[scenario_id]
            group_splits.setdefault(scenario.base_scene_group, set()).add(split)
            digest_splits.setdefault(
                canonical_content_digest(scenario), set()
            ).add(split)
    if not all(len(splits) == 1 for splits in group_splits.values()):
        raise AssertionError("scene groups must stay within one split")
    if not all(len(splits) == 1 for splits in digest_splits.values()):
        raise AssertionError("duplicate content must stay within one split")


def _pin(repo="cann/hccl"):
    return SourcePin(
        repo=repo,
        url="https://gitcode.com/" + repo,
        commit="a" * 40,
        license="reviewed-for-test",
        tag="v-test",
    )


def _source_anchor(file="src/hccl.cc", line=10):
    return AnchorRef(kind="source_anchor", repo="cann/hccl", file=file, line=line)


def _reanchor_chain(chain: CausalChain, task_id: str) -> CausalChain:
    """Give a synthetic task a deterministic source-anchor sequence."""
    offset = 100_000 + zlib.crc32(task_id.encode("utf-8")) % 900_000
    steps = tuple(
        dataclasses.replace(
            step,
            evidence=dataclasses.replace(
                step.evidence,
                line=step.evidence.line + offset,
            ),
        )
        if (
            step.evidence.kind == "source_anchor"
            and step.evidence.line is not None
        )
        else step
        for step in chain.steps
    )
    return dataclasses.replace(chain, steps=steps)


# Production-scale frozen vocabulary: the goal's fixed contract/menu boilerplate
# must stay a representative fraction of the instruction, otherwise the
# distribution gate's embedding similarity is diluted on tiny fixture catalogs.
VOCAB = {key: tuple(words) for key, words in ascend.S0_VOCAB.items()}


def make_spec() -> ScenarioSpec:
    # Synthetic fixture anchors are not part of the verified S0 catalogs.
    return ascend.make_spec(
        pins=(_pin(), _pin("cann/runtime")), vocab=VOCAB,
        entry_anchors=None, environmental_root_types=None,
    )


def _evidence(task_id, name, content):
    return "/data/evidence/{}/logs/{}".format(task_id, name), content


def identifiable_scenario() -> FaultScenario:
    task_id = "fault.hccl.ei0006.001"
    chain = CausalChain(
        steps=(
            ChainStep(
                step=0,
                node="rc.peer_process_exit",
                domain="D1",
                component="pytorch",
                evidence=_source_anchor("src/train.py", 42),
                rank="rank-3",
                timestamp_ms=1000,
            ),
            ChainStep(
                step=1,
                node="peer_absent_at_handshake",
                domain="D4",
                component="hccl",
                evidence=_source_anchor("src/hccl_transport.cc", 88),
                rank="rank-0",
                timestamp_ms=2000,
            ),
            ChainStep(
                step=2,
                node="ei0006_all_ranks",
                domain="D4",
                component="hccl",
                evidence=_source_anchor("src/hccl_socket_manager.cc", 821),
                timestamp_ms=3000,
                entry_code="EI0006",
            ),
        ),
        clock=Clock(),
    )
    removal = RemovalSpec(
        removed_nodes=("rc.peer_process_exit",),
        removed_artifacts=("rank-3-crash-stack",),
        retained_clues=(
            RetainedClue(
                id="ev.rank0.plog.timeout_burst",
                kind="timing_signal",
                target="rank-0",
                expected="EI0006 timeout burst",
            ),
            RetainedClue(
                id="ev.rank3.handshake_absence",
                kind="absence_signal",
                target="rank-3",
                expected="base info / handshake log",
            ),
        ),
        absence_signals=("rank-3-silent",),
    )
    p0_path, p0_text = _evidence(
        task_id,
        "rank-0.plog",
        "rank-3 node=node-b\n[EI0006] connect timeout, peer rank-3 unreachable\n",
    )
    rt_path, rt_text = _evidence(
        task_id, "ranktable.json", '{"ranks": [0, 1, 2, 3], "server_count": 2}\n'
    )
    scenario = FaultScenario(
        scenario_id=task_id,
        base_scene_group=task_id.rsplit(".", 1)[0],
        family="build-handshake",
        track="diagnosis-static",
        evidence_grade="source-anchored",
        symptom={
            "entry_codes": ["EI0006"],
            "observed_scope": "all-ranks",
            "summary": "distributed job times out during socket handshake",
        },
        chain=chain,
        removal=removal,
        root_cause=RootCauseSpec(
            types=("peer_process_exit",),
            targets=("rank-3",),
            domains=("D1",),
            locations=("node-b/rank-3/process",),
        ),
        causal_summary=(
            "rank-3 process exited before handshake; remaining ranks report EI0006 timeouts"
        ),
        evidence_files={p0_path: p0_text, rt_path: rt_text},
        evidence_catalog=(
            {
                "id": "ev.rank0.plog.timeout_burst",
                "path": p0_path,
                "kind": "timing_signal",
                "description": "EI0006 timeout burst on rank-0",
            },
            {
                "id": "ev.rank3.handshake_absence",
                "path": "",
                "kind": "absence_signal",
                "description": "rank-3 has no base info / handshake log",
            },
            {
                "id": "ev.config.ranktable",
                "path": rt_path,
                "kind": "config",
                "description": "ranktable declares four ranks",
            },
        ),
        replay_views=(
            {
                "cmd": "list_ranks",
                "stdout": "rank-0 timeout\nrank-1 timeout\nrank-2 timeout\nrank-3 silent\n",
            },
        ),
        competing_causes=(
            "peer_process_exit",
            "peer_pod_unscheduled",
            "host_nic_misconfig",
        ),
        distinguishing_observables=(
            "per-rank log presence",
            "pod status / volcano events",
            "host NIC configuration",
        ),
        negative_submission={
            "status": "concluded",
            "root_cause_types": ["peer_pod_unscheduled"],
            "root_cause_targets": ["rank-3"],
            "domains": ["D3"],
            "locations": ["node-b/rank-3/process"],
            "evidence_refs": ["ev.rank0.plog.timeout_burst"],
            "causal_summary": "rank-3 pod was never scheduled by volcano",
            "competing_causes": [],
            "requested_observations": [],
            "confidence": 0.7,
        },
        difficulty="L2",
    )
    return attach_deployment_topology(
        scenario,
        server_list=(
            {"server_id": "node-b", "device": [{"rank_id": "3"}]},
        ),
    )


def identifiable_scenario_at(
    index: int,
    *,
    root_type: str = "peer_process_exit",
) -> FaultScenario:
    """Rebuild the identifiable fixture under a new neutral id.

    Evidence paths embed the task id; rewrite them too so multiple instances
    never share workspace paths (build_domain rejects duplicates).
    """
    return scenario_variant(index, root_type=root_type)


def scenario_variant(
    index: int,
    *,
    code: str | None = "EI0006",
    root_type: str = "peer_process_exit",
    family: str = "build-handshake",
    asymmetric: bool = False,
    difficulty: str = "L2",
) -> FaultScenario:
    """Identifiable fixture re-anchored to a chosen entry code / root type.

    TEST-ONLY mechanical variant: ids, evidence paths/texts, chain root node
    and the sealed root type stay internally consistent so coverage-gate
    tests can compose catalogs with controlled per-code statistics.
    """
    base = identifiable_scenario()
    old_id = base.scenario_id
    code_segment = code.lower() if code else "ctl"
    new_id = "fault.hccl.{}.{:03d}".format(code_segment, index)
    evidence_files = {
        path.replace(old_id, new_id): text.replace("EI0006", code or "EI0006")
        for path, text in base.evidence_files.items()
    }
    catalog = tuple(
        {**entry, "path": entry["path"].replace(old_id, new_id)}
        if entry.get("path")
        else dict(entry)
        for entry in base.evidence_catalog
    )
    # The terminal replay trie is keyed by (cwd, cmd) globally: same-family
    # instances must not share bare tool commands. Real authored catalogs
    # need task-scoped replay commands for the same reason.
    replay_views = tuple(
        {**view, "cmd": "{} --task {}".format(view["cmd"], new_id)}
        for view in base.replay_views
    )
    root_node = "rc." + root_type
    steps = tuple(
        dataclasses.replace(step, node=root_node)
        if step.step == 0
        else dataclasses.replace(step, entry_code=code or "")
        if step.entry_code
        else step
        for step in base.chain.steps
    )
    chain = _reanchor_chain(
        dataclasses.replace(base.chain, steps=steps),
        new_id,
    )
    removal = dataclasses.replace(base.removal, removed_nodes=(root_node,))
    negative_type = (
        "host_nic_misconfig" if root_type == "peer_pod_unscheduled" else "peer_pod_unscheduled"
    )
    negative = {
        **base.negative_submission,
        "root_cause_types": [negative_type],
    }
    return dataclasses.replace(
        base,
        scenario_id=new_id,
        family=family,
        difficulty=difficulty,
        symptom={
            "entry_codes": [code] if code else [],
            "observed_scope": "all-ranks",
            "summary": base.symptom["summary"],
            "multi_rank_asymmetric": asymmetric,
        },
        chain=chain,
        removal=removal,
        root_cause=dataclasses.replace(base.root_cause, types=(root_type,)),
        evidence_files=evidence_files,
        evidence_catalog=catalog,
        replay_views=replay_views,
        negative_submission=negative,
    )


def ambiguous_scenario_at(index: int, *, asymmetric: bool = True) -> FaultScenario:
    """Ambiguous fixture under a fresh neutral id with task-scoped replay."""
    base = ambiguous_scenario()
    old_id = base.scenario_id
    new_id = "fault.hccl.ei0002.{:03d}".format(index)
    evidence_files = {
        path.replace(old_id, new_id): text
        for path, text in base.evidence_files.items()
    }
    catalog = tuple(
        {**entry, "path": entry["path"].replace(old_id, new_id)}
        if entry.get("path")
        else dict(entry)
        for entry in base.evidence_catalog
    )
    replay_views = tuple(
        {**view, "cmd": "{} --task {}".format(view["cmd"], new_id)}
        for view in base.replay_views
    )
    chain = _reanchor_chain(base.chain, new_id)
    return dataclasses.replace(
        base,
        scenario_id=new_id,
        symptom={**base.symptom, "multi_rank_asymmetric": asymmetric},
        chain=chain,
        evidence_files=evidence_files,
        evidence_catalog=catalog,
        replay_views=replay_views,
    )


# Family / entry-code / root-type / asymmetry plan for a gate-compliant
# synthetic catalog (TEST-ONLY; the real S0 catalog lives in hccl_catalog.py).
_VARIANT_PLAN = (
    ("build-handshake", "EI0006", "peer_process_exit", True),
    ("build-handshake", "EI0006", "host_nic_misconfig", False),
    ("build-handshake", "EI0006", "peer_process_exit", True),
    ("build-handshake", "EI0006", "host_nic_misconfig", False),
    ("gang-partial-start", "EI0006", "peer_pod_unscheduled", True),
    ("gang-partial-start", "EI0006", "peer_pod_unscheduled", True),
    ("gang-partial-start", "EI0006", "peer_pod_unscheduled", True),
    ("ranktable-config", "EI0004", "host_nic_misconfig", False),
    ("ranktable-config", "EI0004", "host_nic_misconfig", False),
    ("ranktable-config", "EI0004", "network_degradation", False),
    ("execution-sync", "EI0002", "slow_node", True),
    ("execution-sync", "EI0002", "network_degradation", True),
    ("cluster-attach", None, "peer_pod_unscheduled", False),
    ("cluster-attach", None, "host_nic_misconfig", False),
)


def s0_test_catalog(l1_count: int = 4) -> list[FaultScenario]:
    """16 synthetic scenarios satisfying every S0 catalog gate check.

    3 entry codes (EI0006 x7 / EI0004 x3 / EI0002 x4), >=2 root types per
    code, 2 ambiguous execution-sync tasks, >=2 asymmetric scenarios in
    build-handshake and execution-sync, L1/L2/L3 difficulty coverage.
    """
    scenarios: list[FaultScenario] = []
    per_code_index: dict[str, int] = {}
    for position, (family, code, root_type, asymmetric) in enumerate(_VARIANT_PLAN, start=1):
        key = code or "ctl"
        per_code_index[key] = per_code_index.get(key, 0) + 1
        scenarios.append(
            scenario_variant(
                per_code_index[key],
                code=code,
                root_type=root_type,
                family=family,
                asymmetric=asymmetric,
                difficulty="L1" if position <= l1_count else "L2",
            )
        )
    scenarios.append(ambiguous_scenario_at(3))
    scenarios.append(ambiguous_scenario_at(4))
    return scenarios


def ambiguous_scenario() -> FaultScenario:
    task_id = "fault.hccl.ei0002.001"
    chain = CausalChain(
        steps=(
            ChainStep(
                step=0,
                node="rc.rank2_slow_progress",
                domain="D5",
                component="driver",
                evidence=_source_anchor("src/driver_host.cc", 7),
                rank="rank-2",
                timestamp_ms=1000,
            ),
            ChainStep(
                step=1,
                node="notify_wait_timeout_all_ranks",
                domain="D4",
                component="hccl",
                evidence=_source_anchor("src/task_exception_handler.cc", 890),
                timestamp_ms=5000,
                entry_code="EI0002",
            ),
        ),
        clock=Clock(),
    )
    removal = RemovalSpec(
        removed_nodes=("rc.rank2_slow_progress",),
        removed_artifacts=("rank-2-first-error",),
        retained_clues=(
            RetainedClue(
                id="ev.rank0.plog.notify_timeout",
                kind="timing_signal",
                target="rank-0",
                expected="EI0002 notify wait timeout",
            ),
            RetainedClue(
                id="ev.rank2.slow_progress",
                kind="timing_signal",
                target="rank-2",
                expected="rank-2 lags behind peers",
            ),
        ),
        absence_signals=("rank-2-no-error-cqe",),
    )
    p0_path, p0_text = _evidence(
        task_id, "rank-0.plog", "[EI0002] notify wait timeout, peer rank-2 slow\n"
    )
    p2_path, p2_text = _evidence(
        task_id, "rank-2.plog", "step 12 done at t+5000ms (peers at t+1200ms)\n"
    )
    scenario = FaultScenario(
        scenario_id=task_id,
        base_scene_group=task_id.rsplit(".", 1)[0],
        family="execution-sync",
        track="diagnosis-static",
        evidence_grade="source-anchored",
        symptom={
            "entry_codes": ["EI0002"],
            "observed_scope": "all-ranks",
            "summary": "notify wait timeout while rank-2 lags",
        },
        chain=chain,
        removal=removal,
        root_cause=RootCauseSpec(
            types=("slow_node",),
            targets=("rank-2",),
            domains=("D5",),
            locations=("node-b/rank-2/process",),
        ),
        causal_summary="rank-2 progresses slowly; peers hit notify wait timeout",
        evidence_files={p0_path: p0_text, p2_path: p2_text},
        evidence_catalog=(
            {
                "id": "ev.rank0.plog.notify_timeout",
                "path": p0_path,
                "kind": "timing_signal",
                "description": "EI0002 notify wait timeout on rank-0",
            },
            {
                "id": "ev.rank2.slow_progress",
                "path": p2_path,
                "kind": "timing_signal",
                "description": "rank-2 step timestamps lag peers",
            },
        ),
        replay_views=(
            {
                "cmd": "query_rank_status",
                "stdout": "rank-2 running (slow); no error cqe reported\n",
            },
        ),
        ambiguous=True,
        competing_causes=("slow_node", "network_degradation", "peer_process_exit"),
        distinguishing_observables=(
            "rank-2 device health counters",
            "link retransmission counters",
        ),
        requested_observations=(
            "rank-2 device health counters",
            "link retransmission counters",
        ),
        negative_submission={
            "status": "concluded",
            "root_cause_types": ["slow_node"],
            "root_cause_targets": ["rank-2"],
            "domains": ["D5"],
            "locations": ["node-b/rank-2/process"],
            "evidence_refs": ["ev.rank2.slow_progress"],
            "causal_summary": "rank-2 device is unhealthy",
            "competing_causes": [],
            "requested_observations": [],
            "confidence": 0.6,
        },
        difficulty="L3",
    )
    return attach_deployment_topology(
        scenario,
        server_list=(
            {"server_id": "node-b", "device": [{"rank_id": "2"}]},
        ),
    )
