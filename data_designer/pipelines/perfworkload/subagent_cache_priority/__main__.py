"""Generate a controlled subagent cache priority package from a local tokenizer."""

import argparse
from pathlib import Path

from ..prepare import prepare_controlled
from .profile import DEFAULT_SEED


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    print(prepare_controlled(args.output, args.tokenizer, args.seed)["workload_digest"])


if __name__ == "__main__":
    main()
