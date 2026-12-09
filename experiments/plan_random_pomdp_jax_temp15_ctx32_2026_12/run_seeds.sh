#!/usr/bin/env bash
# Usage: bash run_seeds.sh LEAF [SEED ...]; trains LEAF (e.g. random_14_transformer) sequentially, default seeds 42-44.
set -euo pipefail
leaf=$1; shift
for seed in "${@:-42 43 44}"; do
  for s in $seed; do
    rl-harness "experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.${leaf}.experiment" --seed "$s" --upload-artifacts
  done
done
