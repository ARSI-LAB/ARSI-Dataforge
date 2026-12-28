from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from textwrap import dedent


REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTER_MODULES = (
    "data_designer.pipelines.envsynth.domain_adapters.builtin",
    "data_designer.pipelines.envsynth.domain_adapters.faultsrc",
    "data_designer.pipelines.envsynth.domain_adapters.ascend_fault",
)


def _run_import_check(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", dedent(code)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_importing_envsynth_does_not_eagerly_load_domain_adapters():
    _run_import_check(
        """
        import sys
        import data_designer.pipelines.envsynth
        for module in {modules!r}:
            assert module not in sys.modules, module
        """.format(
            modules=ADAPTER_MODULES
        )
    )


def test_adapter_resolution_is_lazy_and_skips_deprecated_adapter():
    _run_import_check(
        """
        import sys
        from data_designer.pipelines.envsynth import resolve_domain_adapter
        adapter = resolve_domain_adapter({{"family": "power-ticket"}}, {{}})
        assert adapter.family == "power-ticket"
        assert "data_designer.pipelines.envsynth.domain_adapters.ascend_fault" not in sys.modules
        """.format()
    )
