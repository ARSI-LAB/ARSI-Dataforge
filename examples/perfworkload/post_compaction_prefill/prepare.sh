#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
args=("$@")
default_tokenizer=(--tokenizer-job "$script_dir/../tokenizer/tokenizer-profile.json")

for arg in "${args[@]}"; do
  case "$arg" in
    --scenario|--scenario=*)
      echo "This script fixes the workload scenario to post_compaction_prefill." >&2
      exit 2
      ;;
    --tokenizer-job|--tokenizer-job=*) default_tokenizer=() ;;
  esac
done

exec dataforge workload prepare --scenario post_compaction_prefill "${default_tokenizer[@]}" "${args[@]}"
