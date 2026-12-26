from __future__ import annotations

from pathlib import Path

import pytest

from data_designer.pipelines.benchmarks.contracts import BenchmarkError
from data_designer.pipelines.benchmarks.families import workbuddy_audit


def test_xlsx_sheet_split_converts_workbook_read_errors_to_unavailable(
    tmp_path: Path, monkeypatch
):
    gold = {
        "headers": ["record_id"],
        "sheet1_record_ids": ["1"],
    }

    def fail_read(*_args, **_kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(workbuddy_audit, "_xlsx_input_rows", fail_read)

    with pytest.raises(
        workbuddy_audit.SynthesisUnavailable,
        match="cannot read xlsx input workbook: disk unavailable",
    ):
        workbuddy_audit._xlsx_synth_sheet_split(
            gold,
            tmp_path / "workspace",
            tmp_path / "result.xlsx",
        )


@pytest.mark.parametrize("direction", ["reference", "negative"])
def test_workbuddy_synthesis_contextualizes_oracle_preparation_errors(
    tmp_path: Path, direction: str
):
    record = {"seed_id": "task-1"}
    output_root = str(tmp_path / "output")
    archive_path = str(tmp_path / "seed.tar.gz")

    with pytest.raises(
        BenchmarkError,
        match=(
            "cannot prepare oracle for task-1: "
            "native record needs a workspace pin"
        ),
    ):
        if direction == "reference":
            workbuddy_audit.iterate_reference_synthesis(
                record,
                output_root,
                archive_path=archive_path,
            )
        else:
            workbuddy_audit.iterate_negative_check(
                record,
                output_root,
                archive_path=archive_path,
                reference_score=1.0,
            )
