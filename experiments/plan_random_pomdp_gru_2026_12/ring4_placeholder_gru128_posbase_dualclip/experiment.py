"""ring4_placeholder with the random_14_gru128_posbase_dualclip recipe (written by make_environment)."""

from experiments.plan_random_pomdp_gru_2026_12.random_14_gru128_posbase_dualclip.experiment import (
    run_condition,
)


def run(context):
    return run_condition(context, condition="ring4_placeholder")
