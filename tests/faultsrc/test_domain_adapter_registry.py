"""Domain-adapter registration must not expose retired families."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_retired_ascend_fault_adapter_is_not_auto_registered():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            dedent(
                """
                import sys
                from data_designer.pipelines.envsynth import resolve_domain_adapter
                from data_designer.pipelines.envsynth import domain_adapters
                from data_designer.pipelines.envsynth.domain_adapters import DomainAdapterError

                try:
                    resolve_domain_adapter({"family": "ascend-fault-diagnosis"}, {})
                except DomainAdapterError:
                    pass
                else:
                    raise AssertionError("retired adapter family resolved")

                legacy = (
                    "data_designer.pipelines.envsynth.domain_adapters.ascend_fault"
                )
                assert legacy not in sys.modules
                assert "AscendFaultDiagnosisDomainAdapter" not in domain_adapters.__all__
                try:
                    domain_adapters.AscendFaultDiagnosisDomainAdapter
                except AttributeError:
                    pass
                else:
                    raise AssertionError("retired adapter export is still public")
                """
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, result.stdout + result.stderr
