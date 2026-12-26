"""Authoritative S1 batch inventory and append-only delta gate.

Tests, release builds, and quality reports consume this manifest instead of
reassembling factories by hand. Each batch freezes its expected IDs, entry
codes, root-cause delta, family, strategy key, and source-pin fingerprints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from data_designer.pipelines.faultsrc.generator import FaultScenario, ScenarioSpec
from data_designer.pipelines.faultsrc.scenarios.pins_data import load_pin_entries
from data_designer.pipelines.faultsrc.scenarios import ascend
from data_designer.pipelines.faultsrc.scenarios.catalog import validate_s1_catalog
from data_designer.pipelines.faultsrc.scenarios.aic_accompany import (
    aic_accompany_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.inner_runtime import (
    inner_runtime_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.device_link import (
    device_link_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.fault_recovery import (
    fault_recovery_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.hccl_retry import (
    hccl_retry_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.host_cqe import (
    host_cqe_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.inference_runtime import (
    inference_runtime_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.linkdown import (
    linkdown_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.ranktable_control import (
    ranktable_control_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.switch_linkdown import (
    switch_linkdown_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.taskd_recovery import (
    taskd_recovery_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.train_infer import (
    train_infer_scenarios,
)
from data_designer.pipelines.faultsrc.scenarios.uce_retry import (
    uce_retry_scenarios,
)


ScenarioFactory = Callable[[], tuple[FaultScenario, ...]]
SpecFactory = Callable[[], ScenarioSpec]


@dataclass(frozen=True)
class StageBatchManifest:
    batch_id: str
    factory: ScenarioFactory
    expected_count: int
    expected_ids: tuple[str, ...]
    entry_codes: tuple[str, ...]
    root_types: tuple[str, ...]
    expected_new_root_types: tuple[str, ...]
    family: str
    strategy_key: str
    spec_factory: SpecFactory
    expected_pins: tuple[str, ...]
    allowed_s0_families: tuple[str, ...] = ()
    root_anchor_contracts: tuple[
        tuple[str, str, int, str, str, str], ...
    ] = ()


# Pin fingerprints derive from the single editing surface ``data/pins.json``
# (§12.2a): a sanctioned refresh is a data edit, so the manifest freezes each
# batch's repository scope/order while commits evolve through refresh +
# pin-history ledger. Hardcoded commits here would reject every refresh.
_B1_B2_REPOS = (
    "cann/hccl",
    "cann/hcomm",
    "cann/runtime",
    "cann/driver",
    "Ascend/pytorch",
    "ascend-device-plugin",
    "ascend-docker-runtime",
    "ascend-for-volcano",
    "volcano-sh/volcano",
    "noded",
    "npu-exporter",
)


def _pins_for(repos: tuple[str, ...]) -> tuple[str, ...]:
    entries = load_pin_entries()
    return tuple(f"{repo}@{entries[repo]['commit']}" for repo in repos)


_PINS_B1_B2 = _pins_for(_B1_B2_REPOS)
_PINS_B3_PLUS = _PINS_B1_B2 + _pins_for(("clusterd", "taskd"))
_PINS_B11 = _PINS_B3_PLUS + _pins_for(("ascend-operator",))
_PINS_B12 = _PINS_B11 + _pins_for(("MindIE-LLM",))
_PINS_B13 = _PINS_B12 + _pins_for(("MindSpeed-RL",))


S1_BATCH_MANIFEST: tuple[StageBatchManifest, ...] = (
    StageBatchManifest(
        batch_id="S1-B1",
        factory=inner_runtime_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.cann.mem207001.001",
            "fault.cann.mem207001.002",
            "fault.cann.mem207001.003",
            "fault.cann.ee1023.001",
            "fault.cann.ee1023.002",
            "fault.cann.ee1023.003",
        ),
        entry_codes=("207001", "EE1023"),
        root_types=(
            "device_memory_exhausted",
            "host_memory_exhausted",
            "huge_page_policy_misconfig",
            "stream_overprovision",
            "stream_leak",
            "stream_resource_contention",
        ),
        expected_new_root_types=(
            "device_memory_exhausted",
            "host_memory_exhausted",
            "huge_page_policy_misconfig",
            "stream_overprovision",
            "stream_leak",
            "stream_resource_contention",
        ),
        family="inner-runtime",
        strategy_key="inner-runtime",
        spec_factory=ascend.make_s1_spec,
        expected_pins=_PINS_B1_B2,
    ),
    StageBatchManifest(
        batch_id="S1-B2",
        factory=device_link_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.driver.el0020.001",
            "fault.driver.el0020.002",
            "fault.driver.el0020.003",
            "fault.driver.el0018.001",
            "fault.driver.el0018.002",
            "fault.driver.el0018.003",
        ),
        entry_codes=("EL0018", "EL0020"),
        root_types=(
            "device_share_not_enabled",
            "hdc_buffer_leak",
            "hdc_huge_page_exhaustion",
            "host_memory_exhausted",
            "stale_process_holding_device",
        ),
        expected_new_root_types=(
            "device_share_not_enabled",
            "hdc_buffer_leak",
            "hdc_huge_page_exhaustion",
            "stale_process_holding_device",
        ),
        family="device-link",
        strategy_key="device-link",
        spec_factory=ascend.make_s1b2_spec,
        expected_pins=_PINS_B1_B2,
    ),
    StageBatchManifest(
        batch_id="S1-B3",
        factory=fault_recovery_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.mindcluster.cqe8608.001",
            "fault.mindcluster.cqe8608.002",
            "fault.mindcluster.cqe8608.003",
            "fault.mindcluster.cqe8608.004",
            "fault.mindcluster.cqe8608.005",
            "fault.mindcluster.cqe8608.006",
        ),
        entry_codes=("8C1F8608",),
        root_types=(
            "agent_report_lost",
            "fault_persistent",
            "ha_switch_off",
            "mindio_missing",
            "process_recover_label_off",
            "ranktable_not_ready",
        ),
        expected_new_root_types=(
            "agent_report_lost",
            "fault_persistent",
            "ha_switch_off",
            "mindio_missing",
            "process_recover_label_off",
            "ranktable_not_ready",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b3_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B4",
        factory=uce_retry_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.mindcluster.uce1801.001",
            "fault.mindcluster.uce1801.002",
            "fault.mindcluster.uce1801.003",
            "fault.mindcluster.uce1801.004",
            "fault.mindcluster.uce1801.005",
            "fault.mindcluster.uce1801.006",
        ),
        entry_codes=("80E01801",),
        root_types=(
            "mixed_retry_fault_types",
            "plat_confirm_stale",
            "plat_merge_normal_fault",
            "plat_result_fault_timeout",
            "plat_retry_strategy_mismatch",
            "retry_strategy_missing",
        ),
        expected_new_root_types=(
            "mixed_retry_fault_types",
            "plat_confirm_stale",
            "plat_merge_normal_fault",
            "plat_result_fault_timeout",
            "plat_retry_strategy_mismatch",
            "retry_strategy_missing",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b4_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B5",
        factory=hccl_retry_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.mindcluster.hccl860b.001",
            "fault.mindcluster.hccl860b.002",
            "fault.mindcluster.hccl860b.003",
            "fault.mindcluster.hccl860b.004",
            "fault.mindcluster.hccl860b.005",
            "fault.mindcluster.hccl860b.006",
        ),
        entry_codes=("8C1F860B",),
        root_types=(
            "hccl_grace_reinject_restart_business",
            "hccl_link_down_accompany",
            "hccl_recover_not_reported",
            "hccl_recover_report_expired",
            "hccl_recover_window_expired",
            "hccl_retry_annotation_missing",
        ),
        expected_new_root_types=(
            "hccl_grace_reinject_restart_business",
            "hccl_link_down_accompany",
            "hccl_recover_not_reported",
            "hccl_recover_report_expired",
            "hccl_recover_window_expired",
            "hccl_retry_annotation_missing",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b5_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B6",
        factory=aic_accompany_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.mindcluster.aic8009.001",
            "fault.mindcluster.aic8009.002",
            "fault.mindcluster.aic8009.003",
            "fault.mindcluster.aic8009.004",
            "fault.mindcluster.aic8009.005",
            "fault.mindcluster.aic8009.006",
        ),
        entry_codes=("80C98009",),
        root_types=(
            "aic_accompany_hbm_uce",
            "aic_boundary_split_verdict",
            "aic_business_plane_accompany",
            "aic_pending_diagnosis_window",
            "aic_standalone_bus_error",
            "aic_uce_outside_window",
        ),
        expected_new_root_types=(
            "aic_accompany_hbm_uce",
            "aic_boundary_split_verdict",
            "aic_business_plane_accompany",
            "aic_pending_diagnosis_window",
            "aic_standalone_bus_error",
            "aic_uce_outside_window",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b6_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B7",
        factory=linkdown_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.mindcluster.ld8603.001",
            "fault.mindcluster.ld8603.002",
            "fault.mindcluster.ld8603.003",
            "fault.mindcluster.ld8603.004",
            "fault.mindcluster.ld8603.005",
            "fault.mindcluster.ld8603.006",
        ),
        entry_codes=("81078603",),
        root_types=(
            "linkdown_clear_on_hccl_report",
            "linkdown_duration_escalation",
            "linkdown_l1_default_invisible",
            "linkdown_normal_window_filtered",
            "linkdown_rank0_blocks_filter",
            "linkdown_stale_normal_retained",
        ),
        expected_new_root_types=(
            "linkdown_clear_on_hccl_report",
            "linkdown_duration_escalation",
            "linkdown_l1_default_invisible",
            "linkdown_normal_window_filtered",
            "linkdown_rank0_blocks_filter",
            "linkdown_stale_normal_retained",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b7_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B8",
        factory=switch_linkdown_scenarios,
        expected_count=5,
        expected_ids=(
            "fault.mindcluster.swld0852.001",
            "fault.mindcluster.swld0852.002",
            "fault.mindcluster.swld0852.003",
            "fault.mindcluster.swld0852.004",
            "fault.mindcluster.swld0852.005",
        ),
        entry_codes=("[0x08520003,na,L2,na]",),
        root_types=(
            "switch_link_clear_on_hccl_report",
            "switch_link_relation_separate_860b",
            "switch_link_relation_subhealth_8609",
            "switch_link_ttl_expired",
            "switch_link_timeout_default_subhealth",
        ),
        expected_new_root_types=(
            "switch_link_clear_on_hccl_report",
            "switch_link_relation_separate_860b",
            "switch_link_relation_subhealth_8609",
            "switch_link_ttl_expired",
            "switch_link_timeout_default_subhealth",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b8_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B9",
        factory=host_cqe_scenarios,
        expected_count=4,
        expected_ids=(
            "fault.mindcluster.hostcqe4c1f.001",
            "fault.mindcluster.hostcqe4c1f.002",
            "fault.mindcluster.hostcqe4c1f.003",
            "fault.mindcluster.hostcqe4c1f.004",
        ),
        entry_codes=("4C1F8608",),
        root_types=(
            "host_cqe_a3_timeout_trigger_separate",
            "host_cqe_relation_separate",
            "host_cqe_relation_window_expired",
            "host_cqe_standalone_not_handled",
        ),
        expected_new_root_types=(
            "host_cqe_a3_timeout_trigger_separate",
            "host_cqe_relation_separate",
            "host_cqe_relation_window_expired",
            "host_cqe_standalone_not_handled",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b9_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B10",
        factory=taskd_recovery_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.mindcluster.taskdflow.001",
            "fault.mindcluster.taskdflow.002",
            "fault.mindcluster.taskdflow.003",
            "fault.mindcluster.taskdflow.004",
            "fault.mindcluster.taskdflow.005",
            "fault.mindcluster.taskdflow.006",
        ),
        entry_codes=("taskd.recovery.flow",),
        root_types=(
            "taskd_action_dispatch_failed",
            "taskd_ha_switch_timeout",
            "taskd_kill_master_terminal",
            "taskd_process_recover_disabled",
            "taskd_register_retry_exhausted",
            "taskd_worker_terminal_state_routing",
        ),
        expected_new_root_types=(
            "taskd_action_dispatch_failed",
            "taskd_ha_switch_timeout",
            "taskd_kill_master_terminal",
            "taskd_process_recover_disabled",
            "taskd_register_retry_exhausted",
            "taskd_worker_terminal_state_routing",
        ),
        family="fault-recovery",
        strategy_key="fault-recovery",
        spec_factory=ascend.make_s1b10_spec,
        expected_pins=_PINS_B3_PLUS,
    ),
    StageBatchManifest(
        batch_id="S1-B11",
        factory=ranktable_control_scenarios,
        expected_count=6,
        expected_ids=(
            "fault.mindcluster.opctl.001",
            "fault.mindcluster.opctl.002",
            "fault.mindcluster.opctl.003",
            "fault.mindcluster.opctl.004",
            "fault.mindcluster.opctl.005",
            "fault.mindcluster.opctl.006",
        ),
        entry_codes=("ascend-operator.ranktable.control",),
        root_types=(
            "ascendjob_validation_rejected",
            "ranktable_jobinfo_build_failed",
            "ranktable_generator_missing",
            "ranktable_configmap_unavailable",
            "ranktable_spblock_invalid_zero",
            "ranktable_timestamp_not_advanced",
        ),
        expected_new_root_types=(
            "ascendjob_validation_rejected",
            "ranktable_jobinfo_build_failed",
            "ranktable_generator_missing",
            "ranktable_configmap_unavailable",
            "ranktable_spblock_invalid_zero",
            "ranktable_timestamp_not_advanced",
        ),
        family="cluster-attach",
        strategy_key="cluster-attach",
        spec_factory=ascend.make_s1b11_spec,
        expected_pins=_PINS_B11,
        allowed_s0_families=("cluster-attach",),
    ),
    StageBatchManifest(
        batch_id="S1-B12",
        factory=inference_runtime_scenarios,
        expected_count=3,
        expected_ids=(
            "fault.mindie.flow.001",
            "fault.mindie.flow.002",
            "fault.mindie.flow.003",
        ),
        entry_codes=("mindie.request.lifecycle",),
        root_types=(
            "prefill_request_json_invalid",
            "prefill_response_callback_timeout",
            "prefill_decode_dispatch_failed",
        ),
        expected_new_root_types=(
            "prefill_request_json_invalid",
            "prefill_response_callback_timeout",
            "prefill_decode_dispatch_failed",
        ),
        family="inference-runtime",
        strategy_key="inference-runtime",
        spec_factory=ascend.make_s1b12_spec,
        expected_pins=_PINS_B12,
    ),
    StageBatchManifest(
        batch_id="S1-B13",
        factory=train_infer_scenarios,
        expected_count=3,
        expected_ids=(
            "fault.mindspeed.flow.001",
            "fault.mindspeed.flow.002",
            "fault.mindspeed.flow.003",
        ),
        entry_codes=("mindspeed.train_infer.sync",),
        root_types=(
            "vllm_weight_container_config_invalid",
            "infer_parallel_config_invalid",
            "megatron_weight_adaptor_unsupported_arch",
        ),
        expected_new_root_types=(
            "vllm_weight_container_config_invalid",
            "infer_parallel_config_invalid",
            "megatron_weight_adaptor_unsupported_arch",
        ),
        family="train-infer-integration",
        strategy_key="train-infer-integration",
        spec_factory=ascend.make_s1b13_spec,
        expected_pins=_PINS_B13,
        root_anchor_contracts=(
            (
                "vllm_weight_container_config_invalid",
                "mindspeed_rl/workers/resharding/vllm_weight_container.py",
                154,
                "MegatronStyleVllmWeightContainer._validate_parallel_config",
                'raise ValueError("infer_pp_size != 1 not supported yet")',
                "if self._infer_pp_size != 1:",
            ),
            (
                "infer_parallel_config_invalid",
                "mindspeed_rl/models/rollout/vllm_adapter/vllm_parallel_state.py",
                171,
                "get_allgather_tp_group_ranks",
                "if train_tensor_model_parallel_size < "
                "infer_tensor_model_parallel_size or "
                "train_tensor_model_parallel_size % "
                "infer_tensor_model_parallel_size != 0:\n"
                "            raise ValueError(\n"
                '                f"Can\'t gather train tp size '
                '{train_tensor_model_parallel_size} to infer tp size '
                '{infer_tensor_model_parallel_size}")',
                "",
            ),
            (
                "megatron_weight_adaptor_unsupported_arch",
                "mindspeed_rl/workers/resharding/megatron_sharding_manager.py",
                74,
                "MegatronShardingManager.__init__",
                "weight_adaptor = get_weight_adaptor("
                "self.inference_engine.model.__class__.__name__)",
                "",
            ),
        ),
    ),
)

_S1_SCENARIO_IDS = frozenset(
    scenario_id
    for batch in S1_BATCH_MANIFEST
    for scenario_id in batch.expected_ids
)


@dataclass(frozen=True)
class StageManifest:
    """One registered release stage: frozen IDs plus its validation gates."""

    stage_id: str
    scenario_ids: frozenset[str]
    catalog_validator: Callable[[Sequence[FaultScenario], ScenarioSpec], None]
    manifest_validator: Callable[..., None]


# Registration order is dispatch precedence: the latest registered stage
# whose IDs appear in a catalog wins, and a final release requires that
# latest stage. Adding a round is a manifest registration, not a release edit.
_STAGE_REGISTRY: dict[str, StageManifest] = {}


def register_stage(stage: StageManifest) -> None:
    if stage.stage_id in _STAGE_REGISTRY:
        raise ValueError(f"stage {stage.stage_id!r} is already registered")
    _STAGE_REGISTRY[stage.stage_id] = stage


def stage_registry() -> tuple[StageManifest, ...]:
    return tuple(_STAGE_REGISTRY.values())


def stage_scenario_ids(stage_id: str) -> frozenset[str]:
    return _STAGE_REGISTRY[stage_id].scenario_ids


def resolve_catalog_stage(
    scenarios: Sequence[FaultScenario],
) -> StageManifest | None:
    """Return the latest registered stage represented in ``scenarios``."""
    resolved: StageManifest | None = None
    for stage in _STAGE_REGISTRY.values():
        if any(
            scenario.scenario_id in stage.scenario_ids for scenario in scenarios
        ):
            resolved = stage
    return resolved


def is_s1_stage_scenario(scenario: FaultScenario) -> bool:
    """Return whether a catalog entry belongs to the S1 stage.

    Delegates to the stage registry. Membership stays deliberately explicit;
    family-based inference would absorb later stages such as ``operator-exec``
    into S1.
    """
    return scenario.scenario_id in stage_scenario_ids("S1")


def pin_fingerprints(spec: ScenarioSpec) -> tuple[str, ...]:
    return tuple(f"{pin.repo}@{pin.commit}" for pin in spec.pins)


def _index_unique(
    scenarios: Sequence[FaultScenario], label: str
) -> dict[str, FaultScenario]:
    indexed: dict[str, FaultScenario] = {}
    for scenario in scenarios:
        if scenario.scenario_id in indexed:
            raise ValueError(f"{label} contains duplicate scenario id {scenario.scenario_id!r}")
        indexed[scenario.scenario_id] = scenario
    return indexed


def all_s1_scenarios() -> tuple[FaultScenario, ...]:
    scenarios: list[FaultScenario] = []
    for batch in S1_BATCH_MANIFEST:
        generated = batch.factory()
        if len(generated) != batch.expected_count:
            raise ValueError(
                f"{batch.batch_id} expected {batch.expected_count} scenarios, "
                f"got {len(generated)}"
            )
        if tuple(scenario.scenario_id for scenario in generated) != batch.expected_ids:
            raise ValueError(
                f"{batch.batch_id} factory output differs from frozen scenario IDs"
            )
        scenarios.extend(generated)
    _ = _index_unique(scenarios, "S1 manifest")
    return tuple(scenarios)


def validate_batch_delta(
    previous: Sequence[FaultScenario],
    current: Sequence[FaultScenario],
    batch: StageBatchManifest,
) -> None:
    """Require an append-only union whose new surface exactly matches ``batch``."""
    previous_index = _index_unique(previous, "previous catalog")
    current_index = _index_unique(current, "current catalog")

    for scenario_id, prior in previous_index.items():
        if scenario_id not in current_index:
            raise ValueError(f"prior scenario {scenario_id!r} is missing from current catalog")
        if current_index[scenario_id] != prior:
            raise ValueError(f"prior scenario changed: {scenario_id!r}")

    generated = batch.factory()
    generated_index = _index_unique(generated, batch.batch_id)
    expected_ids = set(batch.expected_ids)
    if len(generated) != batch.expected_count:
        raise ValueError(
            f"{batch.batch_id} expected {batch.expected_count} scenarios, got {len(generated)}"
        )
    if set(generated_index) != expected_ids:
        missing = sorted(expected_ids - set(generated_index))
        extra = sorted(set(generated_index) - expected_ids)
        raise ValueError(
            f"{batch.batch_id} factory IDs differ from manifest "
            f"(missing={missing}, extra={extra})"
        )
    missing_expected = expected_ids - set(current_index)
    if missing_expected:
        raise ValueError(
            f"{batch.batch_id} missing expected scenario IDs {sorted(missing_expected)}"
        )

    expected_current_ids = set(previous_index) | expected_ids
    if set(current_index) != expected_current_ids:
        unexpected = sorted(set(current_index) - expected_current_ids)
        raise ValueError(
            f"{batch.batch_id} current catalog is not prior plus manifest "
            f"(unexpected={unexpected})"
        )

    for scenario_id in batch.expected_ids:
        if current_index[scenario_id] != generated_index[scenario_id]:
            raise ValueError(
                f"{batch.batch_id} current scenario differs from factory output: "
                f"{scenario_id!r}"
            )

    batch_scenarios = tuple(generated_index[scenario_id] for scenario_id in batch.expected_ids)
    families = {scenario.family for scenario in batch_scenarios}
    if families != {batch.family}:
        raise ValueError(
            f"{batch.batch_id} family mismatch: expected {batch.family!r}, got {sorted(families)}"
        )
    roots = {
        root
        for scenario in batch_scenarios
        for root in scenario.root_cause.types
    }
    if roots != set(batch.root_types):
        raise ValueError(
            f"{batch.batch_id} root types differ from manifest "
            f"(missing={sorted(set(batch.root_types) - roots)}, "
            f"extra={sorted(roots - set(batch.root_types))})"
        )
    codes = {
        code
        for scenario in batch_scenarios
        for code in scenario.symptom.get("entry_codes", ())
    }
    if codes != set(batch.entry_codes):
        raise ValueError(
            f"{batch.batch_id} entry codes differ from manifest: "
            f"expected {sorted(batch.entry_codes)}, got {sorted(codes)}"
        )

    previous_roots = {
        root
        for scenario in previous
        for root in scenario.root_cause.types
    }
    current_roots = {
        root
        for scenario in current
        for root in scenario.root_cause.types
    }
    root_delta = current_roots - previous_roots
    if root_delta != set(batch.expected_new_root_types):
        raise ValueError(
            f"{batch.batch_id} expected new root causes differ from catalog delta "
            f"(expected={sorted(batch.expected_new_root_types)}, got={sorted(root_delta)})"
        )
    removed_roots = previous_roots - current_roots
    if removed_roots:
        raise ValueError(
            f"{batch.batch_id} removed prior root causes {sorted(removed_roots)}"
        )

    if not batch.strategy_key:
        raise ValueError(f"{batch.batch_id} strategy key must be non-empty")
    if batch.root_anchor_contracts:
        actual_contracts = _root_anchor_contracts(
            batch_scenarios,
            batch.root_types,
        )
        if actual_contracts != batch.root_anchor_contracts:
            raise ValueError(
                f"{batch.batch_id} root anchor contracts differ from manifest"
            )
    spec = batch.spec_factory()
    actual_pins = pin_fingerprints(spec)
    if actual_pins != batch.expected_pins:
        raise ValueError(
            f"{batch.batch_id} pin fingerprints differ from manifest: "
            f"expected {list(batch.expected_pins)}, got {list(actual_pins)}"
        )


def _root_anchor_contracts(
    scenarios: Sequence[FaultScenario],
    root_types: Sequence[str],
) -> tuple[tuple[str, str, int, str, str, str], ...]:
    anchors: dict[str, tuple[str, str, int, str, str, str]] = {}
    for scenario in scenarios:
        root = scenario.chain.root_step.evidence
        if root.kind != "source_anchor":
            raise ValueError(
                f"{scenario.scenario_id} root anchor contracts require source anchors"
            )
        if not isinstance(root.line, int) or isinstance(root.line, bool):
            raise ValueError(
                f"{scenario.scenario_id} root anchor contracts require line numbers"
            )
        for root_type in scenario.root_cause.types:
            anchors[root_type] = (
                root_type,
                root.file,
                root.line,
                root.function,
                root.expected_text,
                root.expected_guard,
            )
    missing = sorted(set(root_types) - set(anchors))
    if missing:
        raise ValueError(f"root anchor contracts missing root causes {missing}")
    return tuple(anchors[root_type] for root_type in root_types)


def validate_manifest_catalog(
    scenarios: Sequence[FaultScenario],
    spec: ScenarioSpec,
    *,
    require_complete: bool = False,
) -> None:
    """Validate a canonical S0 plus complete-prefix S1 manifest catalog.

    Cumulative catalog checks prove the current surface is internally valid;
    this gate additionally proves each batch still equals its factory output
    and that later batches were appended without changing earlier ones.
    Partial S1 catalogs are accepted only as a complete prefix of the manifest,
    which keeps per-batch development and release tests executable.
    """
    del spec  # The cumulative catalog gate validates the supplied combined spec.
    s0_scenarios = [
        scenario
        for scenario in scenarios
        if not is_s1_stage_scenario(scenario)
    ]
    s1_scenarios = [
        scenario
        for scenario in scenarios
        if is_s1_stage_scenario(scenario)
    ]
    s1_index = _index_unique(s1_scenarios, "manifest S1 catalog")

    unexpected = sorted(set(s1_index) - _S1_SCENARIO_IDS)
    if unexpected:
        raise ValueError(
            f"manifest S1 catalog contains unexpected scenario IDs {unexpected}"
        )

    included: list[StageBatchManifest] = []
    found_gap = False
    for batch in S1_BATCH_MANIFEST:
        present = [
            scenario_id
            for scenario_id in batch.expected_ids
            if scenario_id in s1_index
        ]
        if not present:
            found_gap = True
            continue
        if found_gap:
            raise ValueError(
                f"{batch.batch_id} cannot start before the prior manifest batch"
            )
        missing = sorted(set(batch.expected_ids) - set(present))
        if missing:
            raise ValueError(
                f"{batch.batch_id} missing expected scenario IDs {missing}"
            )
        included.append(batch)

    previous: list[FaultScenario] = list(s0_scenarios)
    for batch in included:
        current = previous + [
            s1_index[scenario_id] for scenario_id in batch.expected_ids
        ]
        validate_batch_delta(previous, current, batch)
        previous = current
    if require_complete and len(included) != len(S1_BATCH_MANIFEST):
        missing_batches = [
            batch.batch_id
            for batch in S1_BATCH_MANIFEST[len(included):]
        ]
        raise ValueError(
            "complete S1 manifest required; missing batches "
            f"{missing_batches}"
        )


register_stage(
    StageManifest(
        stage_id="S1",
        scenario_ids=_S1_SCENARIO_IDS,
        catalog_validator=validate_s1_catalog,
        manifest_validator=validate_manifest_catalog,
    )
)


__all__ = [
    "StageBatchManifest",
    "S1_BATCH_MANIFEST",
    "StageManifest",
    "all_s1_scenarios",
    "is_s1_stage_scenario",
    "pin_fingerprints",
    "register_stage",
    "resolve_catalog_stage",
    "stage_registry",
    "stage_scenario_ids",
    "validate_batch_delta",
    "validate_manifest_catalog",
]
