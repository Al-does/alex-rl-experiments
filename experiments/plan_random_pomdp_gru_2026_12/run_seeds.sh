#!/usr/bin/env bash
# Usage: bash run_seeds.sh LEAF SEED [SEED ...]; trains LEAF (e.g. random_14_gru128_posbase_dualclip) one seed after another.
# Vast drops a --run value containing shell loop syntax, so remote queues call this file instead.
set -uo pipefail
leaf=$1; shift
status=0
for s in "$@"; do
  rl-harness "experiments.plan_random_pomdp_gru_2026_12.${leaf}.experiment" --seed "$s" --upload-artifacts || status=$?
done
exit "$status"
