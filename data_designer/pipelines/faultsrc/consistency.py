"""Quantitative timeout-budget self-consistency (§6.1 ForwardConsistency).

Replays the retained evidence timeline against the recorded connect-timeout
budget: a timeout report must not precede the budget expiry measured from
the reporting rank's recorded wait start (communicator init issuance). The
inline ``timeout[N s]`` budget must also agree with any recorded
``HCCL_CONNECT_TIMEOUT`` config. Scenarios without a recorded budget or wait
start stay explicitly not-applicable with a reason; their timelines remain
witnessed by the independent expert review. Under the single_reference clock
(skew_ms=0) timestamps compare directly; under per_rank_skew both records are
normalized to the reference clock by the emitting rank's declared skew, and
an undeclared skew is fail-closed not-applicable.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from typing import Any, Sequence

from data_designer.pipelines.faultsrc import fd_layout
from data_designer.pipelines.faultsrc.generator import FaultScenario

CHECKER_VERSION = "faultsrc-forward-consistency-v3"

_PLOG_TS = re.compile(
    r"HCCL\(\d+,[^)]*\):(\d{4}-\d{2}-\d{2}-\d{2}:\d{2}:\d{2}\.\d{3}\.\d{3})"
)
_INLINE_BUDGET = re.compile(r"timeout\[(\d+) s\]")
_CONFIG_BUDGET = re.compile(r"HCCL_CONNECT_TIMEOUT=(\d+)")
_INIT_RANK = re.compile(
    r"Entry-HcclCommInitRootInfoInner:ranks\[\d+\], rank\[(\d+)\]"
)
_ENTRY_RANK_TIME = re.compile(
    r"\brank-?(\d+)\s+(\d{1,2}):(\d{2}):(\d{2})\b"
)
_EPOCH = datetime(1970, 1, 1)

_TIMEOUT_ASSERTION = (
    "the timeout report is emitted no earlier than the reporting rank's "
    "recorded wait start plus the inline timeout budget (single_reference "
    "clock, skew_ms=0)"
)
_TIMEOUT_ASSERTION_PER_RANK = (
    "the timeout report is emitted no earlier than the reporting rank's "
    "recorded wait start plus the inline timeout budget, after normalizing "
    "both records to the reference clock by the declared per-rank skew "
    "(per_rank_skew clock)"
)
_AGREEMENT_ASSERTION = (
    "the inline timeout budget in the error report agrees with the recorded "
    "HCCL_CONNECT_TIMEOUT configuration"
)


def _ts_us(ts: str) -> int:
    # plog format: YYYY-MM-DD-HH:MM:SS.mmm.uuu (milliseconds.microseconds)
    delta = datetime.strptime(ts[:19], "%Y-%m-%d-%H:%M:%S") - _EPOCH
    return (
        (delta.days * 86400 + delta.seconds) * 1_000_000
        + delta.microseconds
        + int(ts[20:23]) * 1000
        + int(ts[24:27])
    )


def _time_of_day_us(hour: str, minute: str, second: str) -> int:
    return (
        (int(hour) * 3600 + int(minute) * 60 + int(second)) * 1_000_000
    )


def _combine_time_of_day(error_us: int, time_of_day_us: int) -> int:
    """Place a date-less wait-start time on the error's local calendar day."""
    day_start = error_us - error_us % 86_400_000_000
    candidate = day_start + time_of_day_us
    if candidate > error_us:
        candidate -= 86_400_000_000
    return candidate


def _digest(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _check(
    check_id: str, scenario_id: str, inputs: Any, assertion: str,
    passed: bool, detail: dict[str, Any],
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "input_sha256": _digest({"scenario_id": scenario_id, "inputs": inputs}),
        "assertion": assertion,
        "passed": bool(passed),
        "detail": detail,
    }


def run_scenario(scenario: FaultScenario) -> dict[str, Any]:
    """Run every applicable quantitative check; never raise on failure."""
    clock = scenario.chain.clock
    per_rank = clock.mode == "per_rank_skew"
    skew = clock.skew_ms_by_rank if per_rank else {}
    inline_budgets: set[int] = set()
    config_budgets: set[int] = set()
    events: list[dict[str, Any]] = []
    wait_starts: dict[int, int] = {}
    wait_start_times: dict[int, int] = {}
    for path, text in scenario.evidence_files.items():
        inline_budgets.update(int(m) for m in _INLINE_BUDGET.findall(text))
        config_budgets.update(int(m) for m in _CONFIG_BUDGET.findall(text))
        file_rank = fd_layout.rank_of_plog(path)
        for line in text.splitlines():
            if path.endswith("entry-times.log"):
                simple_match = _ENTRY_RANK_TIME.search(line)
                if simple_match:
                    rank = int(simple_match.group(1))
                    wait_start_times[rank] = _time_of_day_us(
                        simple_match.group(2),
                        simple_match.group(3),
                        simple_match.group(4),
                    )
            ts_match = _PLOG_TS.search(line)
            if not ts_match:
                continue
            ts_us = _ts_us(ts_match.group(1))
            if path.endswith("entry-times.log"):
                init_match = _INIT_RANK.search(line)
                if init_match:
                    rank = int(init_match.group(1))
                    wait_starts[rank] = min(wait_starts.get(rank, ts_us), ts_us)
            budget_match = _INLINE_BUDGET.search(line)
            if budget_match:
                events.append({
                    "path": path,
                    "rank": file_rank,
                    "budget_s": int(budget_match.group(1)),
                    "error_us": ts_us,
                })

    checks: list[dict[str, Any]] = []
    not_applicable: list[dict[str, Any]] = []
    if inline_budgets and config_budgets:
        checks.append(_check(
            "budget_agreement", scenario.scenario_id,
            {"inline": sorted(inline_budgets), "config": sorted(config_budgets)},
            _AGREEMENT_ASSERTION,
            len(inline_budgets | config_budgets) == 1,
            {"inline": sorted(inline_budgets), "config": sorted(config_budgets)},
        ))
    if not events:
        not_applicable.append({
            "check_id": "timeout_budget",
            "reason": "no connect-timeout report with an inline budget is "
            "recorded in the evidence",
        })
    for event in events:
        if event["rank"] is None:
            not_applicable.append({
                "check_id": "timeout_budget",
                "reason": "reporting rank is not identifiable from the evidence "
                "file name ({})".format(event["path"].rsplit("/", 1)[-1]),
            })
            continue
        start_us = wait_starts.get(event["rank"])
        if start_us is None:
            time_of_day_us = wait_start_times.get(event["rank"])
            if time_of_day_us is not None:
                start_us = _combine_time_of_day(event["error_us"], time_of_day_us)
        if start_us is None:
            not_applicable.append({
                "check_id": "timeout_budget",
                "reason": "wait start for rank-{} is not recorded in "
                "entry-times.log".format(event["rank"]),
            })
            continue
        error_us = event["error_us"]
        inputs = {
            "file": event["path"], "rank": event["rank"],
            "budget_s": event["budget_s"],
            "wait_start_us": start_us, "error_us": error_us,
        }
        detail = {
            "file": event["path"], "rank": event["rank"],
            "budget_s": event["budget_s"],
        }
        assertion = _TIMEOUT_ASSERTION
        if per_rank:
            offset = skew.get("rank-{}".format(event["rank"]))
            if offset is None:
                not_applicable.append({
                    "check_id": "timeout_budget",
                    "reason": "clock skew for rank-{} is not declared in the "
                    "per_rank_skew clock model".format(event["rank"]),
                })
                continue
            # Both records are emitted by the reporting rank's local clock;
            # subtracting the same offset keeps same-rank elapsed invariant.
            error_us -= offset * 1000
            start_us -= offset * 1000
            inputs["clock_skew_ms"] = offset
            detail["clock_skew_ms"] = offset
            assertion = _TIMEOUT_ASSERTION_PER_RANK
        elapsed_us = error_us - start_us
        detail["elapsed_ms"] = elapsed_us / 1000.0
        checks.append(_check(
            "timeout_budget", scenario.scenario_id,
            inputs,
            assertion,
            elapsed_us >= event["budget_s"] * 1_000_000,
            detail,
        ))
    deduplicated: list[dict[str, Any]] = []
    seen_not_applicable: set[tuple[Any, Any]] = set()
    for item in not_applicable:
        key = (item.get("check_id"), item.get("reason"))
        if key in seen_not_applicable:
            continue
        seen_not_applicable.add(key)
        deduplicated.append(item)
    return {
        "scenario_id": scenario.scenario_id,
        "checker_version": CHECKER_VERSION,
        "checks": checks,
        "not_applicable": deduplicated,
    }


def run_catalog(scenarios: Sequence[FaultScenario]) -> dict[str, Any]:
    records = [run_scenario(scenario) for scenario in scenarios]
    executed = sum(len(record["checks"]) for record in records)
    passed = sum(
        1 for record in records for check in record["checks"] if check["passed"]
    )
    not_applicable = sum(len(record["not_applicable"]) for record in records)
    return {
        "checker_version": CHECKER_VERSION,
        "records": records,
        "summary": {
            "scenarios": len(records),
            "executed": executed,
            "passed": passed,
            "failed": executed - passed,
            "not_applicable": not_applicable,
            "applicable_total": executed,
            "pass_rate": (passed / executed) if executed else None,
        },
    }


__all__ = ["CHECKER_VERSION", "run_catalog", "run_scenario"]
