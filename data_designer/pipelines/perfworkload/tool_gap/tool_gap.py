"""Define the SWE-bench tool-gap grid and size each round's combined results."""

import random
from itertools import product

from .._common import _require
from ..swebench_seed_data import issue_source
from ..tokenization import token_counter

WIDTHS = (2, 4, 8)
GAPS = (2, 6, 12, 20, 45)
ROUNDS = (1, 2, 4)
RESULT_BUDGETS = (1000, 8000, 32000, 38000)


def grid():
    """Use exact wait times so cases in the same latency class remain distinct."""
    for width, gap, rounds, budget in product(WIDTHS, GAPS, ROUNDS, RESULT_BUDGETS):
        yield {
            "workload_id": f"tools{width}.gap{gap}s.round{rounds}.result{budget // 1000}k",
            "parallel_width": width,
            "gap_seconds": gap,
            "rounds": rounds,
            "result_token_target": budget,
        }


def _excerpt(text, target, count):
    """Fit repeated source text to a tool's share without exceeding it."""
    length = count(text)
    _require(length > 0, "tool result source must contain tokens")
    body = text * (target // length + 2)
    while count(body) < target:
        body += text
    low, high = 0, len(body)
    while low < high:
        mid = (low + high + 1) // 2
        if count(body[:mid]) <= target:
            low = mid
        else:
            high = mid - 1
    return body[:low]


def sampled_cells(issues, seed):
    """Pair the canonical grid with its deterministic issue selection."""
    cells = list(grid())
    _require(len(issues) >= len(cells), f"Harbor snapshot needs at least {len(cells)} distinct issues")
    return zip(cells, random.Random(seed).sample(issues, len(cells)))


def generate(issues, seed, asset):
    """Assign one reproducible issue per cell and allocate the budget across parallel calls."""
    pairs = sampled_cells(issues, seed)
    count = token_counter(asset)
    for cell, issue in pairs:
        width = cell["parallel_width"]
        budget = cell["result_token_target"]
        share, remainder = divmod(budget, width)
        tools = []
        text = issue["problem_statement"].strip() + "\n"
        for i in range(width):
            offset = i * len(text) // width
            result = _excerpt(text[offset:] + text[:offset], share + int(i < remainder), count)
            tools.append(
                {
                    "name": f"get_issue_section_{i + 1}",
                    "description": f"Read issue excerpt {i + 1} independently.",
                    "latency_seconds": cell["gap_seconds"],
                    "result": result,
                }
            )
        total = sum(count(tool["result"]) for tool in tools)
        _require(budget * 0.95 <= total <= budget, f"Invalid round budget for {cell['workload_id']}")
        names = ", ".join(tool["name"] for tool in tools)
        task = (
            f"{text}\nRun {cell['rounds']} review round(s). In every round call all of these tools "
            f"in parallel: {names}. After the final round summarize the defect and suggest a fix."
        )
        context = f"Review the issue in {issue['repo']} at commit {issue['base_commit']}."
        case = {
            "workload_id": cell["workload_id"],
            "task_text": task,
            "context": context,
            "rounds": cell["rounds"],
            "tools": tools,
        }
        metadata = dict(
            cell, source=issue_source(issue), result_tokens=total, initial_tokens=count(task) + count(context)
        )
        yield case, metadata
