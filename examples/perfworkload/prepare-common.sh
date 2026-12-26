#!/usr/bin/env bash
set -euo pipefail

scenario=$1
shift
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
tokenizer=(--tokenizer-job "$root/tokenizer/tokenizer-profile.json")
if [[ "$scenario" == subagent_cache_priority ]]; then tokenizer=(); fi

for arg in "$@"; do
  case "$arg" in
    --scenario|--scenario=*)
      echo "This script fixes the workload scenario to $scenario." >&2
      exit 2
      ;;
    --tokenizer-job|--tokenizer-job=*) tokenizer=() ;;
  esac
done

exec dataforge workload prepare --scenario "$scenario" "${tokenizer[@]}" "$@"
