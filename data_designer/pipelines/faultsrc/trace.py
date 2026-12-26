"""Private per-scenario source traces (Mermaid-first, never public).

Rendered at release time into the private audit directory only. The public
task projection, workspace and package manifest stay trace-free so an agent
must infer the diagnosis from evidence; engineers get the full
root-cause -> component -> repo@commit file:line chain here.
"""

from __future__ import annotations

import html
import json
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_designer.pipelines.faultsrc.chain import ChainStep
from data_designer.pipelines.faultsrc.error_sites import AnchorRef
from data_designer.pipelines.faultsrc.generator import (
    FaultScenario,
    ScenarioSpec,
    effective_competing_causes,
)
from data_designer.pipelines.faultsrc.source_pins import canonical_repo

TRACE_DIRNAME = "traces"
INDEX_FILENAME = "index.md"
_COMMIT_ABBREV = 12

# Bilingual explanations for the frozen root-cause vocabulary (§5.2). Each
# entry states what the method-level category means and how it surfaces; the
# scenario-specific attribution (target/location/domain/anchor) is interpolated
# separately so the prose stays derived from structured fields only.
_ROOT_CAUSE_TEMPLATES: dict[str, dict[str, str]] = {
    "peer_process_exit": {
        "zh": "对端 rank 的进程在集合通信建立前异常退出（崩溃、OOM 或被杀死），"
        "该 rank 不再参与建链；其余 rank 一直等待对端，最终以建链超时等形式暴露。",
        "en": "A peer rank's process exited abnormally (crash, OOM, or kill) "
        "before collective setup, so it never joins the handshake; the "
        "remaining ranks wait for it and eventually surface a setup timeout.",
    },
    "peer_pod_unscheduled": {
        "zh": "对端 rank 的 Pod 从未被调度成功（Pending 或不可调度），进程根本没有"
        "启动，因此不会产生任何通信日志。",
        "en": "The peer rank's Pod was never scheduled (Pending or unschedulable), "
        "so its process never started and emitted no communication logs.",
    },
    "image_pull_failure": {
        "zh": "容器镜像拉取失败，Pod 已调度但容器无法启动，对端 rank 始终缺席。",
        "en": "The container image failed to pull; the Pod was scheduled but the "
        "container never started, leaving the peer rank absent.",
    },
    "gang_missing_member": {
        "zh": "gang 调度未凑齐最小成员数（minMember），作业只启动了部分 rank，"
        "其余成员保持未启动状态。",
        "en": "Gang scheduling did not reach minMember, so only part of the ranks "
        "started and the remaining members stayed unlaunched.",
    },
    "queue_quota_insufficient": {
        "zh": "队列配额不足，作业的 Pod 被拒绝或长期 Pending，导致部分 rank 无法"
        "进入运行态。",
        "en": "The queue quota is insufficient, so the job's Pods are rejected or "
        "left Pending and some ranks never reach a running state.",
    },
    "volcano_config_error": {
        "zh": "Volcano 调度配置错误（作业、队列、PodGroup 配置或插件参数不一致），"
        "使作业无法被正确调度。",
        "en": "A Volcano scheduling configuration error (job, queue, PodGroup "
        "settings, or plugin parameters) prevents the job from being scheduled "
        "correctly.",
    },
    "rank_topology_mismatch": {
        "zh": "ranktable 描述的拓扑与实际节点/设备布局不一致（如 server_count、"
        "rank 与节点的映射不符），rank 按错误拓扑组网。",
        "en": "The ranktable topology disagrees with the actual node/device layout "
        "(for example server_count or the rank-to-node mapping), so ranks form "
        "the wrong communication topology.",
    },
    "ranktable_field_missing": {
        "zh": "ranktable 缺少必填字段（如 device_ip 或 server_list 项），解析阶段"
        "即失败，后续建链无法进行。",
        "en": "The ranktable is missing a required field (such as device_ip or a "
        "server_list entry), so parsing fails and later setup cannot proceed.",
    },
    "ranktable_value_invalid": {
        "zh": "ranktable 字段值格式或取值非法（如非法 IP、越界 ID），在解析或校验"
        "阶段被拒绝。",
        "en": "A ranktable value is malformed or out of range (such as an invalid "
        "IP or ID), so it is rejected during parsing or validation.",
    },
    "duplicate_device_id": {
        "zh": "同一 device_id 在 ranktable 中重复出现，设备身份无法唯一确定，拓扑"
        "校验失败。",
        "en": "A device_id appears more than once in the ranktable, so device "
        "identity is ambiguous and topology validation fails.",
    },
    "device_plugin_discovery_error": {
        "zh": "Device Plugin 发现设备失败，容器视图内看不到预期 NPU，rank 无法绑定"
        "设备。",
        "en": "The device plugin fails to discover devices, so the expected NPUs "
        "are invisible inside the container and the rank cannot bind a device.",
    },
    "device_plugin_alloc_failure": {
        "zh": "Device Plugin 分配设备失败（设备被占用或资源不足），Pod 无法获得"
        "可用的 NPU。",
        "en": "The device plugin fails to allocate a device (busy or insufficient "
        "resources), so the Pod cannot obtain a usable NPU.",
    },
    "docker_runtime_mount_failure": {
        "zh": "Docker/容器运行时挂载失败，驱动或 HCCL 库没有进入容器，rank 启动时"
        "报缺失或初始化失败。",
        "en": "A Docker/container-runtime mount failed, so the driver or HCCL "
        "libraries are missing inside the container and rank startup fails at "
        "initialization.",
    },
    "host_nic_misconfig": {
        "zh": "主机网卡配置错误（端口、IP 或子网与 ranktable/对端不一致），通信"
        "端点不可达或绑定失败。",
        "en": "The host NIC is misconfigured (port, IP, or subnet disagrees with "
        "the ranktable or the peer), so the communication endpoint is "
        "unreachable or fails to bind.",
    },
    "network_unreachable": {
        "zh": "两端进程均正常，但网络路径不可达（路由、防火墙或链路中断），报文"
        "到不了对端。",
        "en": "Both processes are healthy but the network path is unreachable "
        "(routing, firewall, or link outage), so packets never reach the peer.",
    },
    "link_unstable": {
        "zh": "链路不稳定，出现间歇性重传超时或误码，表现为时通时断而非持续"
        "不可达。",
        "en": "The link is unstable, with intermittent retransmission timeouts or "
        "bit errors, so connectivity flaps instead of being persistently "
        "unreachable.",
    },
    "network_degradation": {
        "zh": "网络性能退化（时延升高、带宽下降或丢包），通信仍能进行但集合操作"
        "明显变慢并触发超时。",
        "en": "Network performance degrades (higher latency, lower bandwidth, or "
        "packet loss); communication still works but collectives slow down and "
        "time out.",
    },
    "slow_node": {
        "zh": "单个节点整体变慢（CPU/内存争用或降频），其上 rank 的任务进度落后，"
        "拖慢其余 rank 的同步。",
        "en": "One node is globally slow (CPU/memory contention or throttling), so "
        "its rank lags in task progress and holds back the other ranks' "
        "synchronization.",
    },
    "rank_process_hang": {
        "zh": "rank 进程仍然存活但卡死（如 futex 等待），没有任何任务进展，也不"
        "产生退出或设备错误记录。",
        "en": "The rank process is still alive but hung (for example in a futex "
        "wait); it makes no task progress and emits neither exit nor "
        "device-error records.",
    },
    "rank_device_error": {
        "zh": "rank 对应的 NPU 设备报致命错误（如 HBM/总线错误），设备侧记录错误 "
        "cqe 并终止相关任务。",
        "en": "The rank's NPU reports a fatal error (such as an HBM or bus error); "
        "the device records an error cqe and terminates the affected tasks.",
    },
    "task_sequence_mismatch": {
        "zh": "各 rank 的集合通信任务序列不一致（算子或顺序错位），导致相互等待"
        "或任务号对不上。",
        "en": "The collective task sequences on different ranks disagree (operator "
        "or ordering mismatch), so ranks wait on different tasks and fail to "
        "match.",
    },
    "tls_cert_mismatch": {
        "zh": "集群内 TLS 开关或证书配置不一致，部分 rank 拒绝建立安全连接。",
        "en": "TLS switches or certificates are inconsistent across the cluster, "
        "so some ranks refuse to establish the secure connection.",
    },
    "device_memory_exhausted": {
        "zh": "设备侧显存（HBM/workspace）耗尽，算子申请显存失败，流创建或执行"
        "被拒绝。",
        "en": "Device memory (HBM/workspace) is exhausted, so operator allocation "
        "fails and stream creation or execution is rejected.",
    },
    "host_memory_exhausted": {
        "zh": "主机内存耗尽，流或算子所需的 host 侧内存申请失败。",
        "en": "Host memory is exhausted, so host-side allocations needed by "
        "streams or operators fail.",
    },
    "huge_page_policy_misconfig": {
        "zh": "大页（huge page）策略或预留配置错误，运行时无法获得所需的大页内存。",
        "en": "The huge-page policy or reservation is misconfigured, so the "
        "runtime cannot obtain the required huge-page memory.",
    },
    "stream_leak": {
        "zh": "长时间运行中 stream 只创建不销毁，句柄持续累积，最终触发资源上限。",
        "en": "Streams are created without being destroyed over time, so handles "
        "accumulate until the resource limit is hit.",
    },
    "stream_overprovision": {
        "zh": "单设备并发 stream 数超出合理配置，资源被过量占用，后续申请失败或"
        "性能下降。",
        "en": "Too many concurrent streams are provisioned on one device, "
        "over-consuming resources and causing later allocation failures or "
        "slowdowns.",
    },
    "stream_resource_contention": {
        "zh": "同设备上多进程或多流竞争 stream 资源，某进程拿不到句柄而报错。",
        "en": "Multiple processes or streams contend for stream resources on the "
        "same device, so one process cannot get a handle and errors out.",
    },
    "matmul_shape_contract_mismatch": {
        "zh": "MatMul 的 shape/属性契约不满足（如维度、转置标志与算子要求不一致），"
        "aclnn 参数校验失败。",
        "en": "The matmul shape/attribute contract is violated (dimensions or "
        "transpose flags disagree with the operator), so aclnn parameter "
        "validation fails.",
    },
    "matmul_dtype_format_soc_capability_mismatch": {
        "zh": "MatMul 的 dtype/format 组合超出 SoC 能力集，算子不支持该输入组合。",
        "en": "The matmul dtype/format combination exceeds the SoC capability set, "
        "so the operator does not support that input combination.",
    },
    "convolution_shape_attr_contract_mismatch": {
        "zh": "卷积的 shape/属性契约不满足（如 kernel、stride、padding 与输入不"
        "匹配），aclnn 校验失败。",
        "en": "The convolution shape/attribute contract is violated (kernel, "
        "stride, or padding disagree with the input), so aclnn validation fails.",
    },
    "convolution_dtype_format_soc_capability_mismatch": {
        "zh": "卷积的 dtype/format 组合超出 SoC 能力集，算子不支持该输入组合。",
        "en": "The convolution dtype/format combination exceeds the SoC capability "
        "set, so the operator does not support that input combination.",
    },
}


def _pin_commits(spec: ScenarioSpec) -> dict[str, str]:
    commits: dict[str, str] = {}
    for pin in spec.pins:
        try:
            repo = canonical_repo(pin.repo)
        except (TypeError, ValueError):
            repo = pin.repo
        commits[repo] = pin.commit
    return commits


def _escaped(value: Any) -> str:
    text = html.escape(str(value).replace("\r", " ").replace("\n", " "), quote=True)
    return text.replace("#", "&#35;").replace("|", "&#124;")


def _label(value: Any) -> str:
    return '["{}"]'.format(_escaped(value))


def _label_lines(values: Sequence[Any]) -> str:
    return '["{}"]'.format("<br/>".join(_escaped(value) for value in values))


def _cell(value: Any) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|")


def _repo_of(anchor: AnchorRef) -> str:
    if not anchor.repo:
        return ""
    try:
        return canonical_repo(anchor.repo)
    except (TypeError, ValueError):
        return anchor.repo


def _basename(path: str) -> str:
    text = str(path or "").replace("\\", "/").rstrip("/")
    return text.rsplit("/", 1)[-1]


def _function_name(function: str) -> str:
    text = str(function or "").strip()
    if not text:
        return ""
    return text.rsplit("::", 1)[-1].rsplit(".", 1)[-1]


def _compact_anchor_lines(
    anchor: AnchorRef, commits: Mapping[str, str]
) -> list[str]:
    """Diagram-safe anchor: repo@commit + basename file:line, not full paths.

    The full path and commit stay in the step table; the diagram only needs
    enough to be recognizable without stretching the node wide.
    """
    repo = _repo_of(anchor)
    if anchor.kind == "source_anchor":
        commit = commits.get(repo, "")
        head = "{}@{}".format(repo, commit[:_COMMIT_ABBREV]) if commit else repo
        target = _basename(anchor.file)
        if isinstance(anchor.line, int) and not isinstance(anchor.line, bool):
            target = "{}:{}".format(target, anchor.line)
        lines = ["{} {}".format(head, target).strip()]
        function = _function_name(anchor.function)
        if function:
            lines.append(function)
        return lines
    if anchor.kind == "doc_anchor":
        ref = (anchor.ref or anchor.file).strip()
        # Keep the full "<repo> <path>" so the reader can locate the file.
        if ref:
            return ["doc {}".format(ref)]
        return ["doc {}".format(repo)] if repo else ["doc"]
    if anchor.kind == "parser_anchor":
        parts = [
            part
            for part in (repo, _basename(anchor.ref or anchor.file))
            if part
        ]
        return ["parser {}".format(" ".join(parts))]
    if anchor.kind == "log_anchor":
        return ["log {}".format(_basename(anchor.ref))]
    if anchor.kind == "expert_anchor":
        return ["expert {}".format(anchor.ref)]
    return ["{} {}".format(anchor.kind, anchor.ref).strip()]


def anchor_location(
    anchor: AnchorRef,
    commits: Mapping[str, str],
    *,
    abbreviate_commit: bool = True,
) -> str:
    """Human-readable anchor; source anchors pin repo@commit file:line function."""
    repo = _repo_of(anchor)
    if anchor.kind == "source_anchor":
        commit = commits.get(repo, "")
        commit_text = commit[:_COMMIT_ABBREV] if abbreviate_commit else commit
        head = "{}@{}".format(repo, commit_text) if commit else repo
        location = (
            "{}:{}".format(anchor.file, anchor.line)
            if isinstance(anchor.line, int) and not isinstance(anchor.line, bool)
            else anchor.file
        )
        text = "{} {}".format(head, location).strip()
        if anchor.function:
            text += " {}".format(anchor.function)
        return text
    if anchor.kind == "doc_anchor":
        return "doc {}".format(anchor.ref or anchor.file)
    if anchor.kind == "parser_anchor":
        target = anchor.ref or anchor.file
        return "parser {}{}".format(repo + " " if repo else "", target).strip()
    if anchor.kind == "log_anchor":
        return "log {}".format(anchor.ref)
    if anchor.kind == "expert_anchor":
        return "expert {}".format(anchor.ref)
    return "{} {}".format(anchor.kind, anchor.ref).strip()


def _pin_urls(spec: ScenarioSpec) -> dict[str, str]:
    urls: dict[str, str] = {}
    for pin in spec.pins:
        try:
            repo = canonical_repo(pin.repo)
        except (TypeError, ValueError):
            repo = pin.repo
        if pin.url:
            urls[repo] = pin.url
    return urls


def _blob_url(
    base: str,
    commit: str,
    path: str,
    line: Any = None,
) -> str:
    """Best-effort source-browser URL for a pinned commit and repo-relative path."""
    if not base or not commit or not path:
        return ""
    url = "{}/blob/{}/{}".format(
        base.rstrip("/"), commit, str(path).lstrip("/")
    )
    if isinstance(line, int) and not isinstance(line, bool):
        url += "#L{}".format(line)
    return url


def _split_doc_ref(ref: str) -> tuple[str, str]:
    """Split a doc anchor ref like 'cann/hccl docs/.../x.md' into repo and path."""
    text = str(ref or "").strip()
    if not text:
        return "", ""
    parts = text.split(None, 1)
    if len(parts) == 1:
        return "", parts[0]
    return parts[0], parts[1].strip()


def _anchor_reference(
    anchor: AnchorRef,
    commits: Mapping[str, str],
    pin_urls: Mapping[str, str],
    *,
    abbreviate_commit: bool = True,
) -> str:
    """Full repo + full path, wrapped in a best-effort blob link when pinnable."""
    repo = _repo_of(anchor)
    if anchor.kind == "source_anchor":
        commit = commits.get(repo, "")
        display = anchor_location(
            anchor, commits, abbreviate_commit=abbreviate_commit
        )
        url = _blob_url(pin_urls.get(repo, ""), commit, anchor.file, anchor.line)
        return "[{}]({})".format(display, url) if url else display
    if anchor.kind == "doc_anchor":
        ref = (anchor.ref or anchor.file).strip()
        doc_repo, path = _split_doc_ref(ref)
        url = _blob_url(
            pin_urls.get(doc_repo, ""), commits.get(doc_repo, ""), path
        )
        return "[{}]({})".format(ref, url) if url else ref
    if anchor.kind == "parser_anchor":
        display = anchor_location(
            anchor, commits, abbreviate_commit=abbreviate_commit
        )
        target = anchor.ref or anchor.file
        url = _blob_url(
            pin_urls.get(repo, ""), commits.get(repo, ""), target
        )
        return "[{}]({})".format(display, url) if url else display
    return anchor_location(anchor, commits, abbreviate_commit=abbreviate_commit)


def _step_label_lines(
    step: ChainStep,
    commits: Mapping[str, str],
    root_cause: Any = None,
    *,
    ambiguous: bool = False,
) -> list[str]:
    title = "步骤 {}".format(step.step)
    if root_cause is not None:
        root_label = "候选假设" if ambiguous else "根因"
        title = "{} · 步骤 {}".format(root_label, step.step)
        if step.environmental_event:
            title += "（环境事件）"
    lines = [
        title,
        "{} · {} · {}".format(step.component, step.domain, step.node),
    ]
    if root_cause is not None:
        lines.append(
            "{} → {}".format(
                ", ".join(root_cause.types), ", ".join(root_cause.targets)
            )
        )
        lines.append(", ".join(root_cause.locations))
    lines.extend(_compact_anchor_lines(step.evidence, commits))
    meta: list[str] = []
    if step.rank:
        meta.append("rank={}".format(step.rank))
    if step.timestamp_ms is not None:
        meta.append("t={}ms".format(step.timestamp_ms))
    if step.entry_code:
        meta.append("entry={}".format(step.entry_code))
    if meta:
        lines.append(" · ".join(meta))
    return lines


def _symptom_label_lines(scenario: FaultScenario) -> list[str]:
    codes = ", ".join(str(code) for code in scenario.symptom.get("entry_codes", ()))
    scope = scenario.symptom.get("observed_scope")
    head = codes or "none"
    if scope:
        head = "{} · {}".format(head, scope)
    lines = ["症状", head]
    summary = scenario.symptom.get("summary")
    if summary:
        lines.extend(textwrap.wrap(str(summary), width=34) or [str(summary)])
    return lines


def _edge(
    source: str, target: str, step: ChainStep, *, reverse: bool = False
) -> str:
    arrow = "-.->" if reverse else "-->"
    if step.timestamp_ms is not None:
        return "  {} {}|t={}ms| {}".format(source, arrow, step.timestamp_ms, target)
    return "  {} {} {}".format(source, arrow, target)


def _mermaid_style_lines(
    steps: Sequence[ChainStep],
    *,
    root_step_index: int,
    environmental_root: bool,
    entry_codes: int,
) -> list[str]:
    lines = [
        "classDef root fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d",
        "classDef rootEnv fill:#fee2e2,stroke:#dc2626,stroke-width:2px,"
        "stroke-dasharray: 5 5,color:#7f1d1d",
        "classDef trigger fill:#f1f5f9,stroke:#64748b,stroke-width:1.5px,"
        "color:#334155",
        "classDef step fill:#e0f2fe,stroke:#0284c7,stroke-width:1.5px,"
        "color:#0c4a6e",
        "classDef symptom fill:#fef3c7,stroke:#d97706,stroke-width:2px,"
        "color:#78350f",
        "classDef code fill:#ede9fe,stroke:#7c3aed,stroke-width:1.5px,"
        "color:#4c1d95",
    ]
    if steps:
        root_class = "rootEnv" if environmental_root else "root"
        root_step = steps[root_step_index]
        lines.append("class S{} {}".format(root_step.step, root_class))
        triggers = [step for step in steps[:root_step_index]]
        if triggers:
            lines.append(
                "class {} trigger".format(
                    ",".join("S{}".format(step.step) for step in triggers)
                )
            )
        downstream = [
            step
            for step in steps[root_step_index + 1:]
        ]
        if downstream:
            lines.append(
                "class {} step".format(
                    ",".join("S{}".format(step.step) for step in downstream)
                )
            )
    lines.append("class SYM symptom")
    if entry_codes:
        lines.append(
            "class {} code".format(
                ",".join("E{}".format(index) for index in range(entry_codes))
            )
        )
    return lines


def _forward_legend_lines(*, ambiguous: bool = False) -> list[str]:
    """Detailed text legend for the forward diagram (no in-figure swatches)."""
    root_node = "候选假设节点" if ambiguous else "根因节点"
    root_type = "候选根因假设" if ambiguous else "根因"
    root_anchor = "候选假设" if ambiguous else "根因"
    return [
        "> **图例（正向因果链）**",
        ">",
        "> - 红色实线框：{}，框内注明{}类型、目标对象和位置。".format(
            root_node, root_type
        ),
        "> - 红色虚线框：{}，且该{}被标记为环境事件。".format(
            root_node, root_anchor
        ),
        "> - 灰色框：根因之前的前置触发或入口码上报步骤。",
        "> - 蓝色框：根因之后沿组件传播的中间步骤，框内为「组件 · 故障域 · 节点」"
        "及源码/文档锚点。",
        "> - 黄色框：最终暴露的症状面（入口码、观测范围、摘要）。",
        "> - 实线箭头：因果传播方向，由上游指向下游，边上标注该步骤时间戳"
        "（t=毫秒）。",
        "> - 纵向顺序：自上而下即时间顺序，{}在上、症状在下。".format(
            root_anchor
        ),
    ]


def _reverse_legend_lines(
    *,
    entry_codes: bool,
    ambiguous: bool = False,
) -> list[str]:
    """Detailed text legend for the reverse diagram (no in-figure swatches)."""
    root_node = "候选根因假设节点" if ambiguous else "根因节点"
    root_anchor = "候选假设" if ambiguous else "根因"
    lines = [
        "> **图例（反向溯源）**",
        ">",
        "> - 黄色框：观测到的症状面（入口码、观测范围、摘要）。",
    ]
    if entry_codes:
        lines.append(
            "> - 紫色框：从症状提取的故障码；可能连接到一个或多个上报该码的步骤。"
        )
    lines += [
        "> - 蓝色框：回溯经过的中间步骤，框内为「组件 · 故障域 · 节点」"
        "及源码/文档锚点。",
        "> - 红色框：最终定位的{}；虚线框表示环境事件。".format(root_node),
        "> - 虚线箭头：回溯方向，由下游症状/故障码指向上游环节，边上标注时间戳。",
    ]
    if entry_codes:
        lines.append(
            "> - 纵向顺序：自下而上回溯，症状/故障码在下、{}在上。".format(
                root_anchor
            )
        )
    else:
        lines.append(
            "> - 无入口码时，症状框直接连到最下游步骤，再逐级向上回溯到{}。".format(
                root_anchor
            )
        )
    return lines


def _assemble_mermaid(
    body: Sequence[str],
    *,
    direction: str,
    title: str,
    steps: Sequence[ChainStep],
    root_step_index: int,
    environmental_root: bool,
    entry_codes: int,
) -> str:
    """Causal subgraph only; colours are explained in the Markdown prose."""
    lines = [
        "flowchart {}".format(direction),
        '  subgraph CAUSAL["{}"]'.format(title),
        "    direction {}".format(direction),
        *body,
        "  end",
        "",
        *_mermaid_style_lines(
            steps,
            root_step_index=root_step_index,
            environmental_root=environmental_root,
            entry_codes=entry_codes,
        ),
    ]
    return "\n".join(lines) + "\n"


def render_forward_mermaid(
    scenario: FaultScenario, commits: Mapping[str, str]
) -> str:
    """Chronological trigger/root steps -> downstream steps -> symptom."""
    steps = scenario.chain.steps
    root_step_index = scenario.chain.root_step_index
    body: list[str] = []
    for step in steps:
        root_cause = (
            scenario.root_cause if step.step == root_step_index else None
        )
        label = _label_lines(
            _step_label_lines(
                step,
                commits,
                root_cause,
                ambiguous=scenario.ambiguous,
            )
        )
        body.append("  S{}{}".format(step.step, label))
    body.append("  SYM{}".format(_label_lines(_symptom_label_lines(scenario))))
    for step in steps[1:]:
        body.append(_edge("S{}".format(step.step - 1), "S{}".format(step.step), step))
    body.append("  S{} --> SYM".format(steps[-1].step))
    return _assemble_mermaid(
        body,
        direction="TD",
        title="因果链",
        steps=steps,
        root_step_index=root_step_index,
        environmental_root=scenario.chain.root_step.environmental_event,
        entry_codes=0,
    )


def render_reverse_mermaid(
    scenario: FaultScenario, commits: Mapping[str, str]
) -> str:
    """Observed symptom / entry code -> downstream steps -> root cause."""
    steps = scenario.chain.steps
    root_step_index = scenario.chain.root_step_index
    body: list[str] = []
    for step in steps:
        root_cause = (
            scenario.root_cause if step.step == root_step_index else None
        )
        label = _label_lines(
            _step_label_lines(
                step,
                commits,
                root_cause,
                ambiguous=scenario.ambiguous,
            )
        )
        body.append("  S{}{}".format(step.step, label))
    body.append("  SYM{}".format(_label_lines(_symptom_label_lines(scenario))))
    codes = list(scenario.symptom.get("entry_codes", ()))
    for index, code in enumerate(codes):
        entry = "E{}".format(index)
        body.append("  {}{}".format(entry, _label("故障码 {}".format(code))))
        body.append("  SYM --> {}".format(entry))
        reporters = [step for step in steps if step.entry_code == code]
        if not reporters:
            body.append("  {} -.-> S{}".format(entry, steps[-1].step))
        for step in reporters:
            body.append("  {} -.-> S{}".format(entry, step.step))
    for step in steps[1:]:
        body.append(
            _edge(
                "S{}".format(step.step),
                "S{}".format(step.step - 1),
                step,
                reverse=True,
            )
        )
    if not codes:
        body.append("  SYM --> S{}".format(steps[-1].step))
    return _assemble_mermaid(
        body,
        direction="BT",
        title="回溯链",
        steps=steps,
        root_step_index=root_step_index,
        environmental_root=scenario.chain.root_step.environmental_event,
        entry_codes=len(codes),
    )


def _list(values: Sequence[Any]) -> str:
    return ", ".join(str(value) for value in values) if values else "none"


def _step_table(
    step: ChainStep,
    commits: Mapping[str, str],
    pin_urls: Mapping[str, str],
) -> str:
    anchor = _anchor_reference(
        step.evidence, commits, pin_urls, abbreviate_commit=False
    )
    return "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
        step.step,
        _cell(step.node),
        _cell(step.component),
        _cell(step.domain),
        _cell(step.rank),
        "" if step.timestamp_ms is None else step.timestamp_ms,
        _cell(step.entry_code),
        _cell(anchor),
        _cell(step.evidence.expected_text),
        _cell(step.evidence.expected_guard),
    )


def _unique(values: Sequence[Any]) -> list[Any]:
    seen: set[Any] = set()
    ordered: list[Any] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _domain_name(code: str, labels: Mapping[str, str]) -> str:
    label = labels.get(code, "")
    return "{}（{}）".format(code, label) if label else str(code)


def _root_cause_text(
    type_name: str,
    *,
    ambiguous: bool = False,
) -> tuple[str, str]:
    """Bilingual meaning of one frozen root-cause type (generic fallback)."""
    template = _ROOT_CAUSE_TEMPLATES.get(type_name)
    if template is not None:
        return template["zh"], template["en"]
    readable = str(type_name).replace("_", " ")
    if ambiguous:
        zh = (
            "`{}` 是冻结候选词表中的类型标识（字面含义：{}）。本场景 gold 为 "
            "`insufficient_evidence`，这里仅将其作为候选假设，不作为真值断言。"
        ).format(type_name, readable)
        en = (
            "`{}` is a candidate root-cause type identifier from the frozen "
            "vocabulary (literal reading: {}). This scenario's gold is "
            "insufficient_evidence; this type is only a candidate hypothesis, "
            "not a gold attribution."
        ).format(type_name, readable)
        return zh, en
    zh = (
        "`{}` 是冻结根因词表中的类型标识（字面含义：{}）。本场景按该类型归因，"
        "具体触发点以本 trace 的源码锚点、证据目录和移除线索为准。"
    ).format(type_name, readable)
    en = (
        "`{}` is a root-cause type identifier from the frozen vocabulary "
        "(literal reading: {}). This scenario attributes the fault to it; the "
        "exact trigger is given by the source anchor, evidence catalog, and "
        "removal clues in this trace."
    ).format(type_name, readable)
    return zh, en


def _root_cause_explanation_lines(
    scenario: FaultScenario, spec: ScenarioSpec
) -> list[str]:
    """Bilingual, template-driven explanation of this case's root cause."""
    root = scenario.root_cause
    steps = scenario.chain.steps
    root_step = scenario.chain.root_step if steps else None
    domains = (
        "、".join(_domain_name(code, spec.domain_labels) for code in root.domains)
        or "未标注"
    )
    targets = "、".join(root.targets) or "未标注"
    locations = (
        "、".join("`{}`".format(item) for item in root.locations) or "未标注"
    )
    lines = ["## 根因详解（中文 / English）", ""]
    if scenario.ambiguous:
        lines += [
            "> 本场景 gold 期望 `insufficient_evidence`；以下为候选根因假设（非 gold），"
            "仅用于解释场景构造和竞争原因。",
            "> Expert note: This scenario's gold is insufficient_evidence; the "
            "candidate hypothesis below is not the answer.",
            "",
        ]
    for type_name in root.types:
        zh, en = _root_cause_text(type_name, ambiguous=scenario.ambiguous)
        lines += [
            "### `{}`".format(type_name),
            "",
            "**中文**：{}".format(zh),
            "",
            "**English**: {}".format(en),
            "",
        ]
    if root_step is not None:
        environmental = root_step.environmental_event
        kind_zh = (
            "环境事件（没有单行源码可以佐证，仅能由文档锚点兜底）"
            if environmental
            else "源码锚定的触发点"
        )
        kind_en = (
            "an environmental event (no single source line can witness it; a "
            "document anchor is the fallback)"
            if environmental
            else "a source-anchored trigger"
        )
        placement_zh = (
            "候选根因假设（非 gold）出现在节点"
            if scenario.ambiguous
            else "根因出现在节点"
        )
        placement_en = (
            "The candidate root-cause hypothesis (not gold) appears at node"
            if scenario.ambiguous
            else "The root cause appears at node"
        )
        lines += [
            "**本场景定位（中文）**：{} `{}`（组件 {}），归属 {}"
            "故障域，目标对象为 {}，位置为 {}；{}属于{}。".format(
                placement_zh,
                root_step.node,
                root_step.component,
                domains,
                targets,
                locations,
                "该候选假设节点" if scenario.ambiguous else "该根因节点",
                kind_zh,
            ),
            "",
            "**Case-specific finding (English)**: {} "
            "`{}` in component {}, under fault domain {}; it affects {} at {} "
            "and is {}.".format(
                placement_en,
                root_step.node,
                root_step.component,
                domains,
                targets,
                locations,
                kind_en,
            ),
            "",
        ]
    return lines


def _overview_lines(scenario: FaultScenario, spec: ScenarioSpec) -> list[str]:
    """Deterministic one-paragraph reading of root cause -> symptom."""
    root = scenario.root_cause
    steps = scenario.chain.steps
    symptom = scenario.symptom
    codes = [str(code) for code in symptom.get("entry_codes", ())]
    scope = symptom.get("observed_scope") or "未知范围"
    components = " → ".join(_unique(step.component for step in steps))
    domains = "、".join(
        _domain_name(code, spec.domain_labels) for code in root.domains
    )
    summary = symptom.get("summary") or scenario.causal_summary
    if codes:
        exposure = "以 {}（{}）暴露".format(
            "、".join("`{}`".format(code) for code in codes), scope
        )
    else:
        exposure = "在 {} 层面暴露（无入口码）".format(scope)
    lines = [
        "## 一句话解读",
        "",
        "根因类型为 {}，属于 {}故障域，目标为 {}，位置在 {}；"
        "沿 {} 共 {} 步传播后，{}：{}".format(
            "、".join("`{}`".format(item) for item in root.types),
            domains,
            "、".join(root.targets),
            "、".join("`{}`".format(item) for item in root.locations),
            components,
            len(steps),
            exposure,
            summary,
        ),
    ]
    if scenario.ambiguous:
        lines[2] = (
            "本场景 gold 期望 `insufficient_evidence`；以下为候选根因假设（非 gold）。\n\n"
            + lines[2].replace("根因类型为", "候选根因假设类型为", 1)
        )
    if scenario.causal_summary and scenario.causal_summary != summary:
        lines += ["", "> {}".format(scenario.causal_summary)]
    return lines


def _forward_reading_lines(
    scenario: FaultScenario,
    spec: ScenarioSpec,
    commits: Mapping[str, str],
    pin_urls: Mapping[str, str],
) -> list[str]:
    """Per-step prose derived only from the frozen chain fields."""
    lines = ["## 正向解读", ""]
    root = scenario.root_cause
    root_step_index = scenario.chain.root_step_index
    root_label = "候选根因假设（非 gold）" if scenario.ambiguous else "根因"
    for step in scenario.chain.steps:
        reference = _anchor_reference(step.evidence, commits, pin_urls)
        domain = _domain_name(step.domain, spec.domain_labels)
        if step.step == root_step_index:
            text = (
                "{}. **{}**：`{}`（{}，{}故障域）发生 {}，影响 {}，位置 {}。"
                .format(
                    step.step,
                    root_label,
                    step.node,
                    step.component,
                    domain,
                    "、".join("`{}`".format(item) for item in root.types),
                    "、".join(root.targets),
                    "、".join("`{}`".format(item) for item in root.locations),
                )
            )
            if step.timestamp_ms is not None:
                text += " 根因时间 t={}ms。".format(step.timestamp_ms)
        else:
            when = (
                "t={}ms".format(step.timestamp_ms)
                if step.timestamp_ms is not None
                else "时间未标注"
            )
            role = "前置触发" if step.step < root_step_index else "传播"
            text = (
                "{}. **{}**：`{}`（{}，{}故障域）记录到该环节（{}）。".format(
                    step.step, role, step.node, step.component, domain, when
                )
            )
            if step.entry_code:
                text += " 该步骤上报入口码 `{}`。".format(step.entry_code)
        text += " 依据：{}。".format(reference)
        lines.append(text)
    return lines


def _reverse_reading_lines(
    scenario: FaultScenario, spec: ScenarioSpec
) -> list[str]:
    """How a reviewer walks the observed symptom back to the root cause."""
    steps = scenario.chain.steps
    symptom = scenario.symptom
    codes = [str(code) for code in symptom.get("entry_codes", ())]
    if codes:
        head = "、".join(codes)
    else:
        head = "症状（{}）".format(
            symptom.get("observed_scope") or "未知范围"
        )
    root = scenario.root_cause
    root_step_index = scenario.chain.root_step_index
    path = [head]
    path.extend(
        "{}（{}）".format(step.node, step.component)
        for step in reversed(steps[root_step_index:])
    )
    path.append(
        "{} @ {}".format("、".join(root.types), "、".join(root.locations))
    )
    lines = [
        "## 反向解读",
        "",
        "从观测面 `{}` 出发，沿链回溯的路径为：".format(head),
        "",
        "`{}`".format(" → ".join(path)),
        "",
    ]
    if root_step_index > 0:
        triggers = "、".join(
            "`{}`（{}）".format(step.node, step.component)
            for step in steps[:root_step_index]
        )
        lines += [
            "根因之前的前置触发（仅作输入上下文，不属于回溯根因路径）：{}。".format(
                triggers
            ),
            "",
        ]
    if len(steps) > 1:
        terminal = steps[-1]
        clause = (
            "是否上报入口码"
            if terminal.entry_code
            else "是否呈现出该症状"
        )
        domains = "、".join(
            _domain_name(code, spec.domain_labels) for code in root.domains
        )
        target_word = "候选假设" if scenario.ambiguous else "根因"
        lines.append(
            "先确认 {} 的 `{}` {}，再依次核对上游环节，"
            "最终应落到 {}故障域中 {} 的{}。".format(
                terminal.component,
                terminal.node,
                clause,
                domains,
                "、".join(root.locations),
                target_word,
            )
        )
    competing_causes = effective_competing_causes(scenario)
    if competing_causes:
        lines += [
            "",
            "候选竞争原因：{}；区分它们需要观测：{}。".format(
                "、".join("`{}`".format(item) for item in competing_causes),
                "、".join(scenario.distinguishing_observables) or "（未标注）",
            ),
        ]
    if scenario.ambiguous:
        lines += [
            "",
            "本场景标记为 ambiguous，gold 期望 `insufficient_evidence`；"
            "需补充观测：{}。".format(
                "、".join(
                    "`{}`".format(item) for item in scenario.requested_observations
                )
                or "（未标注）"
            ),
        ]
    return lines


def _removal_lines(scenario: FaultScenario) -> list[str]:
    removal = scenario.removal
    lines = [
        "## 根因移除",
        "",
        "移除根因节点 {} 后链上不再出现该环节；下列 {} 条线索与缺席信号仍保留，"
        "agent 需据此反推根因。".format(
            _list(removal.removed_nodes), len(removal.retained_clues)
        ),
        "",
        "- removed_nodes: {}".format(_list(removal.removed_nodes)),
        "- removed_artifacts: {}".format(_list(removal.removed_artifacts)),
        "",
        "### 保留线索",
        "",
        "| id | kind | target | expected |",
        "|---|---|---|---|",
    ]
    for clue in removal.retained_clues:
        lines.append(
            "| {} | {} | {} | {} |".format(
                _cell(clue.id),
                _cell(clue.kind),
                _cell(clue.target),
                _cell(clue.expected),
            )
        )
    lines += ["", "### 缺席信号", "", "- {}".format(_list(removal.absence_signals))]
    if removal.removed_content:
        lines += ["", "### 被删除内容", ""]
        for name in sorted(removal.removed_content):
            text = removal.removed_content[name]
            lines += [
                "#### {}".format(name),
                "",
                "```text",
                text.rstrip("\n"),
                "```",
                "",
            ]
    return lines


def _evidence_lines(scenario: FaultScenario) -> list[str]:
    lines = [
        "## 证据目录",
        "",
        "证据文件位于发布包工作区（公开侧），本 trace 仅引用其 id/path。",
        "",
        "| id | kind | path | description |",
        "|---|---|---|---|",
    ]
    for entry in scenario.evidence_catalog:
        lines.append(
            "| {} | {} | {} | {} |".format(
                _cell(entry.get("id", "")),
                _cell(entry.get("kind", "")),
                _cell(entry.get("path", "")),
                _cell(entry.get("description", "")),
            )
        )
    return lines


def _truth_lines(scenario: FaultScenario) -> list[str]:
    gold = scenario.gold_submission()
    negative = {
        "schema_version": gold["schema_version"],
        "task_id": scenario.scenario_id,
        **scenario.negative_submission,
    }
    return [
        "## 评分真值",
        "",
        "### gold",
        "",
        "```json",
        json.dumps(gold, ensure_ascii=False, sort_keys=True, indent=2),
        "```",
        "",
        "### negative",
        "",
        "```json",
        json.dumps(negative, ensure_ascii=False, sort_keys=True, indent=2),
        "```",
    ]


def render_trace_markdown(scenario: FaultScenario, spec: ScenarioSpec) -> str:
    """Full private trace: root cause, both Mermaid views, anchors and truth."""
    commits = _pin_commits(spec)
    pin_urls = _pin_urls(spec)
    clock = scenario.chain.clock
    root_heading = (
        "## 候选根因假设（非 gold）"
        if scenario.ambiguous
        else "## 根因"
    )
    root_fields = []
    if scenario.ambiguous:
        root_fields = [
            "- gold status: insufficient_evidence",
            "- 下列 types/targets/domains/locations 仅用于构造场景与竞争原因，不写入 gold。",
            "",
        ]
    if scenario.chain.root_step_index > 0:
        forward_heading = (
            "## 正向因果链（前置触发/候选假设 → 症状）"
            if scenario.ambiguous
            else "## 正向因果链（前置触发/根因 → 症状）"
        )
    else:
        forward_heading = (
            "## 正向因果链（候选假设 → 症状）"
            if scenario.ambiguous
            else "## 正向因果链（根因 → 症状）"
        )
    reverse_heading = (
        "## 反向溯源（症状/入口码 → 候选假设）"
        if scenario.ambiguous
        else "## 反向溯源（症状/入口码 → 根因）"
    )
    lines = [
        "# 故障 trace：{}".format(scenario.scenario_id),
        "",
        "> 仅私有审计区可见；公开任务、工作区与 package manifest 均不包含本文件内容。",
        "",
        "## 元信息",
        "",
        "- family: {}".format(scenario.family),
        "- track: {}".format(scenario.track),
        "- evidence_grade: {}".format(scenario.evidence_grade),
        "- difficulty: {}".format(scenario.difficulty),
        "- ambiguous: {}".format(scenario.ambiguous),
        "",
        "## 症状",
        "",
        "- entry_codes: {}".format(_list(scenario.symptom.get("entry_codes", ()))),
        "- observed_scope: {}".format(
            scenario.symptom.get("observed_scope", "none")
        ),
        "- summary: {}".format(scenario.symptom.get("summary", "")),
        "",
        root_heading,
        "",
        *root_fields,
        "- types: {}".format(_list(scenario.root_cause.types)),
        "- targets: {}".format(_list(scenario.root_cause.targets)),
        "- domains: {}".format(_list(scenario.root_cause.domains)),
        "- locations: {}".format(_list(scenario.root_cause.locations)),
        "",
        *_overview_lines(scenario, spec),
        "",
        *_root_cause_explanation_lines(scenario, spec),
        "",
        forward_heading,
        "",
        *_forward_legend_lines(ambiguous=scenario.ambiguous),
        "",
        "```mermaid",
        render_forward_mermaid(scenario, commits).rstrip("\n"),
        "```",
        "",
        *_forward_reading_lines(scenario, spec, commits, pin_urls),
        "",
        reverse_heading,
        "",
        *_reverse_legend_lines(
            entry_codes=bool(scenario.symptom.get("entry_codes", ())),
            ambiguous=scenario.ambiguous,
        ),
        "",
        "```mermaid",
        render_reverse_mermaid(scenario, commits).rstrip("\n"),
        "```",
        "",
        *_reverse_reading_lines(scenario, spec),
        "",
        "## 链步明细",
        "",
        (
            "| step | node | component | domain | rank | timestamp_ms | "
            "entry_code | anchor | expected_text | expected_guard |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for step in scenario.chain.steps:
        lines.append(_step_table(step, commits, pin_urls))
    lines += [
        "",
        "## 时钟模型",
        "",
        "- mode: {}".format(clock.mode),
        "- timezone: {}".format(clock.timezone),
        "- skew_ms: {}".format(clock.skew_ms),
    ]
    if clock.skew_by_rank:
        lines.append(
            "- skew_by_rank: {}".format(
                ", ".join(
                    "{}={}ms".format(rank, offset)
                    for rank, offset in clock.skew_by_rank
                )
            )
        )
    lines += [""] + _removal_lines(scenario)
    lines += [""] + _evidence_lines(scenario)
    lines += [
        "",
        "## 竞争原因与区分观测量",
        "",
        "- competing_causes: {}".format(
            _list(effective_competing_causes(scenario))
        ),
        "- distinguishing_observables: {}".format(
            _list(scenario.distinguishing_observables)
        ),
    ]
    lines += [""] + _truth_lines(scenario)
    return "\n".join(lines) + "\n"


def render_trace_index(
    scenarios: Sequence[FaultScenario], spec: ScenarioSpec
) -> str:
    lines = [
        "# 私有故障 trace 索引",
        "",
        "> 仅供工程师审查；不随公开任务、工作区或 package manifest 发布。",
        "",
        "## 固定源码版本",
        "",
        "| repo | commit | license |",
        "|---|---|---|",
    ]
    for pin in spec.pins:
        lines.append("| {} | {} | {} |".format(pin.repo, pin.commit, pin.license))
    lines += [
        "",
        "## 任务",
        "",
        (
            "| scenario | family | grade | difficulty | entry_codes | "
            "root_cause_types | trace |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for scenario in scenarios:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | [{}]({}.md) |".format(
                scenario.scenario_id,
                scenario.family,
                scenario.evidence_grade,
                scenario.difficulty,
                _list(scenario.symptom.get("entry_codes", ())),
                _list(scenario.root_cause.types),
                scenario.scenario_id,
                scenario.scenario_id,
            )
        )
    return "\n".join(lines) + "\n"


def write_private_traces(
    directory: str | Path,
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
) -> list[Path]:
    """Write one full trace per scenario plus an index; private audit only."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    ordered = sorted(scenarios, key=lambda scenario: scenario.scenario_id)
    written: list[Path] = []
    for scenario in ordered:
        path = root / "{}.md".format(scenario.scenario_id)
        path.write_text(
            render_trace_markdown(scenario, spec), encoding="utf-8", newline="\n"
        )
        written.append(path)
    index = root / INDEX_FILENAME
    index.write_text(
        render_trace_index(ordered, spec), encoding="utf-8", newline="\n"
    )
    written.append(index)
    return written


__all__ = [
    "INDEX_FILENAME",
    "TRACE_DIRNAME",
    "anchor_location",
    "render_forward_mermaid",
    "render_reverse_mermaid",
    "render_trace_index",
    "render_trace_markdown",
    "write_private_traces",
]
