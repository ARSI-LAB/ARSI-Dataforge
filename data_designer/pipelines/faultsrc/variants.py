"""Deterministic identifier-perturbation operator (design §3.8, fix I4).

Scope: rank / node / pod / device-name / device-IP identifiers. Timestamps,
pids, error codes, log templates, config values (timeout budgets, ports),
node-local device indices (device_id=N / deviceId=N / deviceLogicId[N] /
Device ID: N) and the frozen scenario_id are never touched. The permutation is an involution
(apply twice = identity), which the reference_consistency counterfactual
fixture asserts mechanically. Since operator v4 the shipped holdout members
are perturbed twins (perturb_holdout, design §10); other splits stay canonical.

The maps are structural involutions rather than S0-only literals, so the S1
identifier classes perturb too while the S0 mapping is reproduced exactly:

* rank / device-name / pod-uid index r -> r XOR 2 (0<->2, 1<->3, 4<->6, 5<->7).
  job-worker-N pod names and ranktable rank_id move with the rank.
* node name node-<letter>, letter index i -> i XOR 1 (a<->b, c<->d). Single
  letters are recognized at a token boundary or before a filename/alias suffix
  (for example, node-c-load.txt), while adjective compounds (node-level) and
  lookalikes (node-alpha) are left untouched by the rewrite.
* device IP 192.168.{1<->2}.{10,11} and 10.20.0.{7<->8}.

The S0 topology invariant holds: ranks 0/1 on node-a (subnet 192.168.1.x),
ranks 2/3 on node-b (192.168.2.x); XOR-2 preserves rank parity, so the frozen
node-local device index (rank % 2) still lines up after the swap.

Coverage assertion (fix I4): every identifier present in the scenario's
identifier-bearing fields must be perturbable. A detected identifier outside
the structural maps (an unsupported IP, a multi-letter node hostname, ...)
fails closed with UncoveredIdentifierError instead of shipping an unperturbed
memorization anchor with changed=True. This is the prerequisite for expanding
holdout beyond the S0 execution-sync families.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Mapping, Sequence

from data_designer.pipelines.faultsrc import fd_layout
from data_designer.pipelines.faultsrc.generator import FaultScenario

OPERATOR_VERSION = "faultsrc-identifier-perturbation-v5"


_TENSOR_RANK_CONTEXT = re.compile(
    r"(?i)(?:\b(?:input|output|weight|tensor)\s+$"
    r"|\btensor\b[^.;\r\n]{0,40}\b(?:arrived\s+with|has|with)\s+$)"
)


class UncoveredIdentifierError(ValueError):
    """An identifier present in evidence is outside the perturbation map (I4).

    Raised fail-closed by perturb_identifiers so a holdout twin can never ship
    an unperturbed memorization anchor while changed=True. ``uncovered`` is the
    sorted tuple of (identifier_class, value) pairs the map could not perturb.
    """

    def __init__(self, scenario_id: str, uncovered: Sequence[tuple[str, str]]):
        self.scenario_id = scenario_id
        self.uncovered = tuple(uncovered)
        detail = ", ".join(
            "{}:{}".format(cls, value) for cls, value in self.uncovered
        )
        super().__init__(
            "perturbation coverage failed for {}: uncovered identifiers [{}]".format(
                scenario_id, detail
            )
        )


def _perturb_identifier(cls: str, value: str) -> str | None:
    """Structural involution for one identifier; None when unsupported.

    A returned value always differs from the input (no fixed points), so a
    non-None result means the identifier is both mapped and perturbed.
    """
    if cls in ("rank", "device", "pod"):
        return str(int(value) ^ 2)
    if cls == "node":
        suffix = value[len("node-"):] if value.startswith("node-") else value
        if len(suffix) == 1 and "a" <= suffix <= "z":
            paired = chr(ord("a") + ((ord(suffix) - ord("a")) ^ 1))
            return "node-" + paired
        return None
    if cls == "ip":
        parts = value.split(".")
        if len(parts) == 4:
            a, b, c, d = parts
            if a == "192" and b == "168" and c in ("1", "2") and d in ("10", "11"):
                return ".".join((a, b, str(3 - int(c)), d))
            if a == "10" and b == "20" and c == "0" and d in ("7", "8"):
                return ".".join((a, b, c, str(15 - int(d))))
        return None
    return None


def _is_tensor_rank_context(text: str, rank_start: int) -> bool:
    """Return whether a spaced/numbered "rank" denotes a tensor dimension.

    Process/worker/Job/Pod ranks remain perturbation targets. Tensor contract
    dimensions (for example ``input rank 4`` or ``tensor arrived with rank 0``)
    are semantic values rather than scheduling identities and must stay frozen.
    """
    return _TENSOR_RANK_CONTEXT.search(text[:rank_start]) is not None


# Single-pass alternation; longer prefixes first so "rank-3" / "rank[3]"
# never fall through to the bare "rank3" branch. Rank expressions are matched
# as a whole so a range or comma-separated list is expanded, permuted, and
# repacked as contiguous runs. Rewriting endpoints independently corrupts
# "rank-2..rank-5" into a different rank set.
#
# Covers file names, catalog ids (ev.rank0.*), evidence paths, replay text and
# ranktable JSON (spaced or compact). Boundary guards keep embedded lookalikes
# untouched: "frank0", "node-alpha", "node-level", "192.168.1.100",
# "10.192.168.1.10", and the node-local device indices device_id=N /
# deviceId=N / deviceLogicId[N] / Device ID: N.
_RANK_EXPR_PATTERN = (
    r"[Rr]ank-\d+"
    r"(?:(?:\s*\.\.\s*(?:[Rr]ank-)?\d+)|(?:\s*,\s*[Rr]ank-\d+))*"
)
_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])(?P<rank_expr>" + _RANK_EXPR_PATTERN + r")"
    r"|(?<![A-Za-z0-9])[Rr]ank\[(?P<rank_bracket>\d+)\]"
    r"|(?<![A-Za-z0-9])[Rr]ank(?P<rank_bare>\d+)"
    r"|(?<![A-Za-z0-9])[Rr]ank(?P<rank_space_gap>\s+)(?P<rank_space>\d+)"
    r"|(?<![A-Za-z0-9])job-worker-(?P<worker>\d+)"
    r'|(?P<rt_prefix>"rank_id":\s*")(?P<ranktable>\d+)"'
    r"|(?<![A-Za-z0-9_-])pod-uid-(?P<pod>\d+)"
    r"|(?<![A-Za-z0-9_-])device-(?P<device>\d+)"
    r"|(?<![A-Za-z0-9_-])[Dd]evice\s+(?P<device_space>\d+)\b"
    r"|(?<![A-Za-z0-9-])(?P<node>node-[a-z])"
    r"(?=$|[/\s\"'.,;:()[\]{}]|-[A-Za-z0-9])"
    r"|(?<![\d.])(?P<ip>192\.168\.[12]\.(?:10|11)|10\.20\.0\.[78])(?!\d)"
)

_RANK_EXPR_ITEM = re.compile(
    r"^[Rr]ank-(\d+)(?:\s*\.\.\s*(?:[Rr]ank-)?(\d+))?$"
)


def _format_rank_set(values: set[int], prefix: str) -> str:
    """Canonicalise a rank set as ascending contiguous ranges and singletons."""
    ordered = sorted(values)
    if not ordered:
        return ""
    runs: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        runs.append((start, previous))
        start = previous = value
    runs.append((start, previous))

    parts = [
        "{}-{}".format(prefix, start)
        if start == end
        else "{}-{}..{}-{}".format(prefix, start, prefix, end)
        for start, end in runs
    ]
    return ", ".join(parts)


def _replace_rank_expression(match: re.Match) -> str:
    expression = match.group("rank_expr")
    prefix = "Rank" if expression.startswith("Rank") else "rank"
    values: set[int] = set()
    for item in expression.split(","):
        item_match = _RANK_EXPR_ITEM.fullmatch(item.strip())
        if item_match is None:
            return match.group(0)
        start = int(item_match.group(1))
        end = int(item_match.group(2) or item_match.group(1))
        if start > end:
            start, end = end, start
        values.update(range(start, end + 1))
    mapped = {value ^ 2 for value in values}
    return _format_rank_set(mapped, prefix)


def _replace(match: re.Match) -> str:
    if _is_tensor_rank_context(match.string, match.start()):
        return match.group(0)
    rank_prefix = "Rank" if match.group(0).startswith("Rank") else "rank"
    if match.group("rank_expr") is not None:
        return _replace_rank_expression(match)
    if match.group("rank_bracket") is not None:
        return rank_prefix + "[{}]".format(
            _perturb_identifier("rank", match.group("rank_bracket"))
        )
    if match.group("rank_bare") is not None:
        return rank_prefix + "{}".format(
            _perturb_identifier("rank", match.group("rank_bare"))
        )
    if match.group("rank_space") is not None:
        return rank_prefix + "{}{}".format(
            match.group("rank_space_gap"),
            _perturb_identifier("rank", match.group("rank_space")),
        )
    if match.group("worker") is not None:
        return "job-worker-{}".format(
            _perturb_identifier("rank", match.group("worker"))
        )
    if match.group("ranktable") is not None:
        return '{}{}"'.format(
            match.group("rt_prefix"),
            _perturb_identifier("rank", match.group("ranktable")),
        )
    if match.group("pod") is not None:
        return "pod-uid-{}".format(_perturb_identifier("pod", match.group("pod")))
    if match.group("device") is not None:
        return "device-{}".format(
            _perturb_identifier("device", match.group("device"))
        )
    if match.group("device_space") is not None:
        prefix = "Device" if match.group(0).startswith("Device") else "device"
        return "{} {}".format(
            prefix,
            _perturb_identifier("device", match.group("device_space")),
        )
    if match.group("node") is not None:
        return _perturb_identifier("node", match.group("node"))
    return _perturb_identifier("ip", match.group("ip"))


# FD canonical host-plog name carries no rank token; the pid encodes the
# emitting rank (fd_layout.plog_pid). Rewrite the pid together with the rank so
# a perturbed twin stays internally consistent and the involution holds.
_FD_PLOG = re.compile(r"(?<![A-Za-z0-9_])(plog-)(\d+)(_\d+\.log)")


def _replace_plog(match: re.Match) -> str:
    pid = int(match.group(2))
    rank = fd_layout.plog_rank(pid)
    if rank is None:
        return match.group(0)
    return "{}{}{}".format(
        match.group(1),
        fd_layout.plog_pid(rank ^ 2, fd_layout.plog_salt(pid)),
        match.group(3),
    )


def _sub(text: str) -> str:
    return _FD_PLOG.sub(_replace_plog, _TOKEN.sub(_replace, text))


# Coverage detectors. These recognize identifier tokens at least as broadly as
# the rewrite map supports, so a detected-but-unsupported identifier (e.g. an
# IP outside the swapped families, or a multi-letter node hostname) is caught
# and failed closed rather than silently left untouched. Node/IP detectors are
# intentionally broader than _TOKEN: _TOKEN keeps lookalikes unchanged, while
# coverage rejects a scenario that actually ships such an identifier.
_RANK_DETECT = re.compile(
    r"(?<![A-Za-z0-9])[Rr]ank-(\d+)"
    r"|(?<![A-Za-z0-9])[Rr]ank\[(\d+)\]"
    r"|(?<![A-Za-z0-9])[Rr]ank(\d+)"
    r"|(?<![A-Za-z0-9])[Rr]ank\s+(\d+)"
    r"|(?<![A-Za-z0-9])job-worker-(\d+)"
    r'|"rank_id":\s*"(\d+)"'
)
_NODE_DETECT = re.compile(
    r"(?<![A-Za-z0-9-])(node-[a-z])(?=$|[/\s\"'.,;:()[\]{}]|-[A-Za-z0-9])"
    r"|(?<![A-Za-z0-9-])(node-[a-z][a-z0-9]*)(?![A-Za-z0-9-])"
)
_DEVICE_DETECT = re.compile(
    r"(?<![A-Za-z0-9_-])device-(\d+)(?![A-Za-z0-9-])"
    r"|(?<![A-Za-z0-9_-])[Dd]evice\s+(\d+)\b"
)
_POD_DETECT = re.compile(r"(?<![A-Za-z0-9_-])pod-uid-(\d+)(?![A-Za-z0-9-])")
_IP_DETECT = re.compile(r"(?<![\d.])(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?![\d.])")


def _detect_identifiers(text: str):
    for match in _RANK_DETECT.finditer(text):
        if _is_tensor_rank_context(text, match.start()):
            continue
        yield "rank", next(g for g in match.groups() if g is not None)
    for match in _NODE_DETECT.finditer(text):
        yield "node", next(g for g in match.groups() if g is not None)
    for match in _DEVICE_DETECT.finditer(text):
        yield "device", next(g for g in match.groups() if g is not None)
    for match in _POD_DETECT.finditer(text):
        yield "pod", match.group(1)
    for match in _IP_DETECT.finditer(text):
        yield "ip", match.group(1)


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                yield key
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _scenario_identifier_texts(scenario: FaultScenario):
    """Yield every string perturb_identifiers rewrites (keep in sync with it).

    Frozen fields (scenario_id, family, root_cause.types/domains, chain anchors,
    competing_causes, difficulty) are excluded: they are not identifier-bearing
    targets of the operator.
    """
    yield from _strings(scenario.symptom)
    yield scenario.causal_summary
    for step in scenario.chain.steps:
        yield step.node
        yield step.rank
    for rank, _offset in scenario.chain.clock.skew_by_rank:
        yield rank
    removal = scenario.removal
    yield from removal.removed_nodes
    yield from removal.removed_artifacts
    for clue in removal.retained_clues:
        yield clue.id
        yield clue.target
        yield clue.expected
    yield from removal.absence_signals
    for name, text in removal.removed_content.items():
        yield name
        yield text
    yield from scenario.root_cause.targets
    yield from scenario.root_cause.locations
    for path, text in scenario.evidence_files.items():
        yield path
        yield text
    for entry in scenario.evidence_catalog:
        yield from _strings(entry)
    for view in scenario.replay_views:
        yield from _strings(view)
    yield from scenario.distinguishing_observables
    yield from scenario.requested_observations
    yield from _strings(scenario.negative_submission)


def _uncovered_identifiers(scenario: FaultScenario) -> list[tuple[str, str]]:
    uncovered: set[tuple[str, str]] = set()
    for text in _scenario_identifier_texts(scenario):
        for cls, value in _detect_identifiers(text):
            if _perturb_identifier(cls, value) is None:
                uncovered.add((cls, value))
    return sorted(uncovered)


def _walk(value: Any) -> Any:
    """Rewrite identifier tokens in nested strings, preserving container types."""
    if isinstance(value, str):
        return _sub(value)
    if isinstance(value, Mapping):
        return {_sub(key): _walk(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_walk(item) for item in value)
    if isinstance(value, list):
        return [_walk(item) for item in value]
    return value


def perturb_identifiers(scenario: FaultScenario) -> FaultScenario:
    """Return the identifier-perturbed twin; semantics and gold labels hold.

    Root-cause types/domains, competing causes, difficulty, ambiguity and the
    scenario_id stay frozen; only targets/locations and identifier-bearing
    text move. Chain anchors (pinned source references) are never rewritten.
    Per-rank clock skew tables move with the rank permutation: keys are
    remapped, offset values stay frozen (v3; a no-op for single_reference).
    """
    uncovered = _uncovered_identifiers(scenario)
    if uncovered:
        raise UncoveredIdentifierError(scenario.scenario_id, uncovered)
    chain = dataclasses.replace(
        scenario.chain,
        steps=tuple(
            dataclasses.replace(step, node=_sub(step.node), rank=_sub(step.rank))
            for step in scenario.chain.steps
        ),
        clock=dataclasses.replace(
            scenario.chain.clock,
            skew_by_rank=tuple(
                (_sub(rank), offset)
                for rank, offset in scenario.chain.clock.skew_by_rank
            ),
        ),
    )
    removal = dataclasses.replace(
        scenario.removal,
        removed_nodes=tuple(_sub(node) for node in scenario.removal.removed_nodes),
        removed_artifacts=tuple(
            _sub(name) for name in scenario.removal.removed_artifacts
        ),
        retained_clues=tuple(
            dataclasses.replace(
                clue, id=_sub(clue.id), target=_sub(clue.target),
                expected=_sub(clue.expected),
            )
            for clue in scenario.removal.retained_clues
        ),
        absence_signals=tuple(
            _sub(signal) for signal in scenario.removal.absence_signals
        ),
        removed_content={
            _sub(name): _sub(text)
            for name, text in scenario.removal.removed_content.items()
        },
    )
    root_cause = dataclasses.replace(
        scenario.root_cause,
        targets=tuple(_sub(target) for target in scenario.root_cause.targets),
        locations=tuple(_sub(loc) for loc in scenario.root_cause.locations),
    )
    return dataclasses.replace(
        scenario,
        symptom=_walk(scenario.symptom),
        causal_summary=_sub(scenario.causal_summary),
        chain=chain,
        removal=removal,
        root_cause=root_cause,
        evidence_files={
            _sub(path): _sub(text) for path, text in scenario.evidence_files.items()
        },
        evidence_catalog=tuple(_walk(entry) for entry in scenario.evidence_catalog),
        replay_views=tuple(_walk(view) for view in scenario.replay_views),
        distinguishing_observables=tuple(
            _sub(item) for item in scenario.distinguishing_observables
        ),
        requested_observations=tuple(
            _sub(item) for item in scenario.requested_observations
        ),
        negative_submission=_walk(scenario.negative_submission),
    )


def perturb_holdout(
    scenarios: Sequence[FaultScenario], split_plan: Mapping[str, Any]
) -> list[FaultScenario]:
    """Replace holdout members with their perturbed twins (design §10).

    Anti-memorization: shipped holdout evidence/labels/replay carry perturbed
    identifiers while frozen scenario ids, the task budget and the split stay
    unchanged. Non-holdout scenarios pass through untouched. The involution
    keeps the canonical catalog recoverable for audit.
    """
    holdout = set(split_plan["holdout"])
    return [
        perturb_identifiers(scenario)
        if scenario.scenario_id in holdout
        else scenario
        for scenario in scenarios
    ]


__all__ = [
    "OPERATOR_VERSION",
    "UncoveredIdentifierError",
    "perturb_holdout",
    "perturb_identifiers",
]
