"""Private Mermaid traces (§7): full root-cause evidence, never public.

The public task/workspace/package stays trace-free so an agent must infer the
diagnosis; engineers get the source-anchored forward and reverse views in the
private audit directory only.
"""

from __future__ import annotations

import dataclasses
import json
import zipfile

from data_designer.pipelines.faultsrc import release, trace

from tests.faultsrc.fixtures import (
    ambiguous_scenario,
    identifiable_scenario,
    make_spec,
)


def _scenarios():
    return [identifiable_scenario(), ambiguous_scenario()]


def _expert_evidence(tmp_path, scenarios):
    payload = {
        "schemaVersion": 1,
        "reviewer": "independent-test-reviewer",
        "reviewedAt": "2026-11-25",
        "sampleRate": 1.0,
        "verdicts": [
            {"taskId": scenario.scenario_id, "verdict": "pass"}
            for scenario in scenarios
        ],
    }
    path = tmp_path / "expert_evidence.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


# --- forward causal chain (root cause -> symptom) ---


def test_forward_mermaid_orders_root_to_symptom():
    text = trace.render_forward_mermaid(
        identifiable_scenario(), trace._pin_commits(make_spec())
    )
    assert text.startswith("flowchart TD\n")
    assert 'subgraph CAUSAL["因果链"]' in text
    assert "    direction TD" in text
    assert 'S0["根因 · 步骤 0' in text
    assert "cann/hccl@aaaaaaaaaaaa train.py:42" in text
    assert "cann/hccl@aaaaaaaaaaaa hccl_transport.cc:88" in text
    assert "cann/hccl@aaaaaaaaaaaa hccl_socket_manager.cc:821" in text
    assert "entry=EI0006" in text
    assert "class S0 root" in text
    assert "class S1,S2 step" in text
    assert "class SYM symptom" in text
    # No in-figure legend; colours are explained in the Markdown prose.
    assert "图例" not in text
    assert "LGT" not in text
    assert "LG0" not in text
    assert "CAUSAL ~~~" not in text
    assert "subgraph LEGEND" not in text
    assert "  S0 -->|t=2000ms| S1" in text
    assert "  S1 -->|t=3000ms| S2" in text
    assert "  S2 --> SYM" in text
    order = [
        text.index("S0["),
        text.index("S1["),
        text.index("S2["),
        text.index("SYM["),
        text.index("S0 -->"),
        text.index("S1 -->"),
        text.index("S2 --> SYM"),
    ]
    assert order == sorted(order)


def test_forward_mermaid_carries_root_cause_fields_only_on_step_zero():
    text = trace.render_forward_mermaid(
        identifiable_scenario(), trace._pin_commits(make_spec())
    )
    root_line = next(line for line in text.splitlines() if line.startswith("  S0["))
    later_line = next(line for line in text.splitlines() if line.startswith("  S1["))
    assert "peer_process_exit → rank-3" in root_line
    assert "node-b/rank-3/process" in root_line
    assert "peer_process_exit →" not in later_line
    assert "node-b/rank-3/process" not in later_line


def test_explicit_root_step_highlights_nonzero_step_and_marks_prefix_trigger():
    base = identifiable_scenario()
    scenario = dataclasses.replace(
        base,
        chain=dataclasses.replace(base.chain, root_step_index=1),
    )
    text = trace.render_forward_mermaid(
        scenario, trace._pin_commits(make_spec())
    )
    assert 'S1["根因 · 步骤 1' in text
    assert "class S1 root" in text
    assert "class S0 trigger" in text
    assert "class S2 step" in text

    markdown = trace.render_trace_markdown(scenario, make_spec())
    assert "## 正向因果链（前置触发/根因 → 症状）" in markdown
    assert "前置触发" in markdown


def test_environmental_root_uses_dashed_style():
    scenario = identifiable_scenario()
    steps = tuple(
        dataclasses.replace(step, environmental_event=True)
        if step.step == 0
        else step
        for step in scenario.chain.steps
    )
    scenario = dataclasses.replace(
        scenario, chain=dataclasses.replace(scenario.chain, steps=steps)
    )
    text = trace.render_forward_mermaid(
        scenario, trace._pin_commits(make_spec())
    )
    assert "（环境事件）" in text
    assert "class S0 rootEnv" in text


# --- reverse trace (symptom / entry code -> root cause) ---


def test_reverse_mermaid_links_entry_code_to_reporter_and_roots_back():
    text = trace.render_reverse_mermaid(
        identifiable_scenario(), trace._pin_commits(make_spec())
    )
    assert text.startswith("flowchart BT\n")
    assert 'subgraph CAUSAL["回溯链"]' in text
    assert "    direction BT" in text
    assert 'E0["故障码 EI0006"]' in text
    assert "  SYM --> E0" in text
    assert "  E0 -.-> S2" in text
    assert "  S2 -.->|t=3000ms| S1" in text
    assert "  S1 -.->|t=2000ms| S0" in text
    assert 'S0["根因 · 步骤 0' in text
    assert "class E0 code" in text
    # No in-figure legend; the text legend lives in the Markdown prose.
    assert "图例" not in text
    assert "LG4" not in text
    assert "LGT" not in text


def test_reverse_mermaid_without_entry_codes_falls_back_to_terminal_step():
    scenario = dataclasses.replace(
        identifiable_scenario(),
        symptom={
            "entry_codes": [],
            "observed_scope": "all-ranks",
            "summary": "no coded entry",
        },
    )
    text = trace.render_reverse_mermaid(scenario, trace._pin_commits(make_spec()))
    assert "故障码" not in text
    assert "  SYM --> S2" in text


# --- markdown trace ---


def _full_commit_anchor() -> str:
    return "cann/hccl@{} src/train.py:42".format("a" * 40)


def test_trace_markdown_contains_both_views_anchors_and_truth():
    markdown = trace.render_trace_markdown(identifiable_scenario(), make_spec())
    for heading in (
        "# 故障 trace：fault.hccl.ei0006.001",
        "## 一句话解读",
        "## 正向因果链（根因 → 症状）",
        "## 正向解读",
        "## 反向溯源（症状/入口码 → 根因）",
        "## 反向解读",
        "## 链步明细",
        "## 根因移除",
        "## 证据目录",
        "## 竞争原因与区分观测量",
        "## 评分真值",
    ):
        assert heading in markdown
    # Template prose is derived only from structured fields, no model call.
    assert "根因类型为 `peer_process_exit`" in markdown
    assert "属于 D1（job and framework）故障域" in markdown
    assert "目标为 rank-3" in markdown
    assert "沿 pytorch → hccl 共 3 步传播后" in markdown
    assert (
        "`rc.peer_process_exit`（pytorch，D1（job and framework）故障域）"
        "发生 `peer_process_exit`，影响 rank-3"
    ) in markdown
    assert "从观测面 `EI0006` 出发" in markdown
    assert "先确认 hccl 的 `ei0006_all_ranks`" in markdown
    assert (
        "最终应落到 D1（job and framework）故障域中 "
        "node-b/rank-3/process 的根因"
    ) in markdown
    assert "候选竞争原因：" in markdown
    assert "> rank-3 process exited before handshake" in markdown
    assert "```mermaid\nflowchart TD" in markdown
    assert "```mermaid\nflowchart BT" in markdown
    assert "    direction TD" in markdown
    assert "    direction BT" in markdown
    # Detailed text legends replace the in-figure swatches.
    assert "**图例（正向因果链）**" in markdown
    assert "红色实线框：根因节点" in markdown
    assert "纵向顺序：自上而下即时间顺序" in markdown
    assert "**图例（反向溯源）**" in markdown
    assert "虚线箭头：回溯方向" in markdown
    assert "LGT" not in markdown
    assert "LG0" not in markdown
    # Full repo-relative path plus a best-effort blob link for the anchor.
    assert _full_commit_anchor() in markdown
    assert (
        "https://gitcode.com/cann/hccl/blob/{}/src/train.py#L42".format("a" * 40)
    ) in markdown
    assert "- removed_nodes: rc.peer_process_exit" in markdown
    assert "### gold" in markdown
    assert "### negative" in markdown
    assert '"peer_pod_unscheduled"' in markdown


def test_trace_markdown_explains_ambiguous_requested_observations():
    markdown = trace.render_trace_markdown(ambiguous_scenario(), make_spec())
    assert "本场景标记为 ambiguous" in markdown
    assert "gold 期望 `insufficient_evidence`" in markdown
    assert "`rank-2 device health counters`" in markdown


def test_concluded_trace_does_not_list_gold_as_a_competing_cause():
    scenario = identifiable_scenario()
    scenario = dataclasses.replace(
        scenario,
        competing_causes=("peer_process_exit", "network_unreachable"),
    )
    markdown = trace.render_trace_markdown(scenario, make_spec())
    assert "- competing_causes: network_unreachable" in markdown
    assert "- competing_causes: network_unreachable, peer_process_exit" not in markdown


def test_ambiguous_trace_does_not_present_hypothesis_as_gold_root():
    markdown = trace.render_trace_markdown(ambiguous_scenario(), make_spec())

    assert "## 候选根因假设（非 gold）" in markdown
    assert "- gold status: insufficient_evidence" in markdown
    assert "以下为候选根因假设（非 gold）" in markdown
    assert "## 根因\n" not in markdown
    assert "根因 · 步骤 0" not in markdown
    assert "候选假设 · 步骤 0" in markdown
    assert "红色实线框：根因节点" not in markdown
    assert "红色实线框：候选假设节点" in markdown
    assert "红色框：最终定位的根因节点" not in markdown
    assert "红色框：最终定位的候选根因假设节点" in markdown
    assert "This scenario attributes the fault to it" not in markdown
    assert "This scenario's gold is insufficient_evidence" in markdown


# --- bilingual root-cause explanation (template-driven, frozen vocabulary) ---


def test_trace_markdown_explains_root_cause_bilingually():
    markdown = trace.render_trace_markdown(identifiable_scenario(), make_spec())
    assert "## 根因详解（中文 / English）" in markdown
    assert "### `peer_process_exit`" in markdown
    assert "**中文**：" in markdown
    assert "**English**:" in markdown
    # The frozen type maps to a curated Chinese/English description.
    assert "对端 rank 的进程在集合通信建立前异常退出" in markdown
    assert "A peer rank's process exited abnormally" in markdown
    # Scenario facts are interpolated around the template.
    assert "**本场景定位（中文）**" in markdown
    assert "**Case-specific finding (English)**" in markdown
    assert "`node-b/rank-3/process`" in markdown
    assert "rank-3" in markdown
    # Ordering: summary, then detail, then the forward chain.
    assert (
        markdown.index("## 一句话解读")
        < markdown.index("## 根因详解")
        < markdown.index("## 正向因果链")
    )


def test_root_cause_explanation_falls_back_for_unmapped_type():
    scenario = dataclasses.replace(
        identifiable_scenario(),
        root_cause=dataclasses.replace(
            identifiable_scenario().root_cause,
            types=("custom_root_type",),
        ),
    )
    markdown = trace.render_trace_markdown(scenario, make_spec())
    assert "### `custom_root_type`" in markdown
    assert "custom root type" in markdown
    assert "冻结根因词表" in markdown
    assert "frozen vocabulary" in markdown


def test_trace_markdown_escapes_mermaid_labels():
    scenario = identifiable_scenario()
    scenario = dataclasses.replace(
        scenario,
        symptom={
            **scenario.symptom,
            "summary": "a#b|c<d>",
        },
    )
    text = trace.render_forward_mermaid(scenario, trace._pin_commits(make_spec()))
    assert "a&#35;b&#124;c&lt;d&gt;" in text
    assert "a#b|c<d>" not in text


def test_trace_table_uses_full_commit():
    markdown = trace.render_trace_markdown(identifiable_scenario(), make_spec())
    assert _full_commit_anchor() in markdown
    row = next(
        line for line in markdown.splitlines() if line.startswith("| 0 |")
    )
    assert row.count("|") >= 11


# --- deterministic private writes ---


def test_write_private_traces_is_deterministic_and_indexed(tmp_path):
    spec = make_spec()
    first = trace.write_private_traces(tmp_path / "a", _scenarios(), spec)
    second = trace.write_private_traces(tmp_path / "b", _scenarios(), spec)
    assert [path.name for path in first] == [path.name for path in second]
    assert [path.name for path in first] == [
        "fault.hccl.ei0002.001.md",
        "fault.hccl.ei0006.001.md",
        trace.INDEX_FILENAME,
    ]
    for left, right in zip(first, second):
        assert left.read_bytes() == right.read_bytes()
    index = (tmp_path / "a" / trace.INDEX_FILENAME).read_text(encoding="utf-8")
    assert "| cann/hccl | {} | reviewed-for-test |".format("a" * 40) in index
    assert "[fault.hccl.ei0006.001](fault.hccl.ei0006.001.md)" in index
    ambiguous = index.index("[fault.hccl.ei0002.001]")
    identifiable = index.index("[fault.hccl.ei0006.001]")
    assert ambiguous < identifiable


# --- release integration: private only, public stays trace-free ---


def test_release_writes_traces_only_under_private_audit(tmp_path):
    scenarios = _scenarios()
    evidence = _expert_evidence(tmp_path, scenarios)
    target = tmp_path / "release"
    audit = tmp_path / "audit"
    release.write_release(
        str(target),
        scenarios,
        make_spec(),
        ref_id="faultsrc-trace-test",
        expert_review={"mode": "required", "sampleRate": 1.0},
        expert_evidence_path=evidence,
        private_audit_dir=str(audit),
    )
    traces = audit / trace.TRACE_DIRNAME
    assert (traces / trace.INDEX_FILENAME).is_file()
    assert (traces / "fault.hccl.ei0006.001.md").is_file()
    assert (traces / "fault.hccl.ei0002.001.md").is_file()
    assert not (target / trace.TRACE_DIRNAME).exists()
    assert "src/train.py:42" in (
        traces / "fault.hccl.ei0006.001.md"
    ).read_text(encoding="utf-8")
    # Public package projection must not leak the trace or source anchors.
    for public_name in ("tasks.jsonl", "fs/snapshot.jsonl"):
        text = (target / "package" / public_name).read_text(encoding="utf-8")
        assert "flowchart" not in text, public_name
        assert "src/train.py:42" not in text, public_name
        assert "根因 · 步骤" not in text, public_name
        assert "cann/hccl@" not in text, public_name
    with zipfile.ZipFile(target / "package.zip") as archive:
        assert not any(trace.TRACE_DIRNAME in name for name in archive.namelist())
        for name in archive.namelist():
            assert "flowchart" not in archive.read(name).decode(
                "utf-8", "ignore"
            ), name
