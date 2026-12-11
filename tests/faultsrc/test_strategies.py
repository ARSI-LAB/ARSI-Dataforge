"""Reference diagnosis strategies cover the combined faultsrc catalog."""

from __future__ import annotations

from collections import Counter
from pathlib import PurePosixPath
import subprocess
import sys

from data_designer.pipelines.faultsrc.scenarios.hccl_catalog import build_scenarios
from data_designer.pipelines.faultsrc.scenarios.batch_manifest import all_s1_scenarios
from data_designer.pipelines.faultsrc.scenarios.operator_manifest import all_s2_scenarios
from data_designer.pipelines.faultsrc.scenarios.strategies import REFERENCE_STRATEGIES


EXPECTED_FAMILIES = {
    "build-handshake",
    "cluster-attach",
    "device-link",
    "execution-sync",
    "fault-recovery",
    "gang-partial-start",
    "inference-runtime",
    "inner-runtime",
    "operator-exec",
    "ranktable-config",
    "train-infer-integration",
}

EXPECTED_TASK_COUNTS = {
    "build-handshake": 5,
    "cluster-attach": 9,
    "device-link": 6,
    "execution-sync": 4,
    "fault-recovery": 45,
    "gang-partial-start": 3,
    "inference-runtime": 3,
    "inner-runtime": 6,
    "operator-exec": 6,
    "ranktable-config": 4,
    "train-infer-integration": 3,
}


def _combined_catalog():
    scenarios = tuple(build_scenarios()) + all_s1_scenarios() + all_s2_scenarios()
    assert len(scenarios) == 94
    return scenarios


def test_reference_strategies_cover_exact_combined_catalog_families():
    scenarios = _combined_catalog()

    assert set(REFERENCE_STRATEGIES) == EXPECTED_FAMILIES
    assert {scenario.family for scenario in scenarios} == EXPECTED_FAMILIES
    assert Counter(scenario.family for scenario in scenarios) == EXPECTED_TASK_COUNTS


def test_reference_strategies_use_catalog_grounded_family_vocabulary():
    scenarios = _combined_catalog()

    for family in EXPECTED_FAMILIES:
        strategy = REFERENCE_STRATEGIES[family]
        assert isinstance(strategy, str) and strategy.strip()
        family_scenarios = [
            scenario for scenario in scenarios if scenario.family == family
        ]
        expected_tokens = {
            token
            for scenario in family_scenarios
            for token in (
                *scenario.symptom.get("entry_codes", ()),
                *(PurePosixPath(path).name for path in scenario.evidence_files),
            )
            if token
        }
        assert expected_tokens
        assert any(token in strategy for token in expected_tokens), family

        expected_codes = {
            code
            for scenario in family_scenarios
            for code in scenario.symptom.get("entry_codes", ())
        }
        assert all(code in strategy for code in expected_codes), family
        replay_commands = {
            view["cmd"]
            for scenario in family_scenarios
            for view in scenario.replay_views
        }
        assert any(command in strategy for command in replay_commands), family

        # Every discriminatable root-cause vocabulary entry must have a branch
        # in the family playbook; a shared entry-code description is not enough.
        expected_roots = {
            root
            for scenario in family_scenarios
            for root in scenario.root_cause.types
        }
        assert all(root in strategy for root in expected_roots), family


def test_constructed_ambiguous_strategies_include_gold_abstain_details():
    ambiguous = [
        scenario for scenario in _combined_catalog() if scenario.ambiguous
    ]
    assert len(ambiguous) == 4

    for scenario in ambiguous:
        strategy = REFERENCE_STRATEGIES[scenario.family]
        gold = scenario.gold_submission()
        for field in (
            "competing_causes",
            "requested_observations",
        ):
            for value in gold[field]:
                assert value in strategy, (scenario.scenario_id, field, value)
        # DG2 (§5.2): evidence_refs is the acceptable assertion set (retained
        # clues + task absence/config). The reference strategy must document the
        # minimal sufficient retained clues it reasons about; optional acceptable
        # citations need not be enumerated in the strategy text.
        for clue in scenario.removal.retained_clues:
            assert clue.id in strategy, (scenario.scenario_id, "retained_clue", clue.id)


def test_reference_strategies_state_output_and_abstain_contract():
    for family, strategy in REFERENCE_STRATEGIES.items():
        assert "/out/diagnosis.json" in strategy, family
        assert "insufficient_evidence" in strategy, family


def test_strategies_import_does_not_load_optional_heavy_dependencies():
    code = """\
import sys

BLOCKED = {
    "PIL", "cv2", "docx", "librosa", "openpyxl", "pandas", "pypdf",
    "torch", "transformers",
}

class BlockHeavyImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in BLOCKED:
            raise AssertionError(f"heavy optional dependency imported: {fullname}")
        return None

sys.meta_path.insert(0, BlockHeavyImports())
from data_designer.pipelines.faultsrc.scenarios.strategies import REFERENCE_STRATEGIES
assert len(REFERENCE_STRATEGIES) == 11
assert not BLOCKED.intersection(sys.modules)
"""

    subprocess.run([sys.executable, "-c", code], check=True)
