"""Refresh delta scanning must follow registered entry-code families."""

from __future__ import annotations

from pathlib import Path

from data_designer.pipelines.faultsrc import refresh


def test_scan_new_codes_derives_hex_and_dotted_families(monkeypatch):
    diff = (
        '+ LOG(ERROR) << "9D3A7B2F new hex code";\n'
        '+ LOG(ERROR) << "taskd.recovery.new dotted code";\n'
    )
    monkeypatch.setattr(refresh, "_git", lambda *args, **kwargs: diff)

    codes = refresh.scan_new_codes(
        Path("/unused"),
        "old",
        "new",
        files=["src/mod.cc"],
        known_codes={
            "EI0006",
            "8C1F8608",
            "taskd.recovery.flow",
            "aclnn.matmul.param_invalid",
        },
    )

    assert "9D3A7B2F" in codes
    assert "taskd.recovery.new" in codes
