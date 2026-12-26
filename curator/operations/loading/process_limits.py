"""Best-effort resource limits for spawned parsing and OCR children."""
from __future__ import annotations

import math
import os
import sys


def apply_child_resource_limits(
    *,
    max_memory_mb: int,
    max_file_mb: float,
    cpu_timeout_s: float,
) -> None:
    """Apply memory, CPU and output-file limits to the current process."""
    if os.name == "posix":
        try:
            import resource

            budget = int(max_memory_mb) * 1024 * 1024
            # RLIMIT_AS also counts reserved virtual mappings from libraries
            # such as openpyxl/OpenBLAS and can reject a healthy parser before
            # it reads any input. On Linux, cap the additional mutable data
            # mappings relative to the already-imported interpreter baseline.
            # Other POSIX platforms keep the absolute RLIMIT_AS fallback.
            data_limit = getattr(resource, "RLIMIT_DATA", None)
            baseline = 0
            if sys.platform.startswith("linux") and data_limit is not None:
                try:
                    with open("/proc/self/status", "r", encoding="ascii") as handle:
                        for line in handle:
                            if line.startswith("VmData:"):
                                baseline = int(line.split()[1]) * 1024
                                break
                except (OSError, ValueError):
                    baseline = 0
            if baseline > 0:
                limit_value = baseline + budget
                resource.setrlimit(data_limit, (limit_value, limit_value))
            else:
                limit_kind = data_limit if data_limit is not None else resource.RLIMIT_AS
                resource.setrlimit(limit_kind, (budget, budget))
        except Exception:
            pass
        try:
            import resource

            cpu_seconds = max(1, int(math.ceil(cpu_timeout_s)))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        except Exception:
            pass
        try:
            import resource

            max_write = int(max_file_mb * 1024 * 1024) + 64 * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_write, max_write))
        except Exception:
            pass


__all__ = ["apply_child_resource_limits"]
