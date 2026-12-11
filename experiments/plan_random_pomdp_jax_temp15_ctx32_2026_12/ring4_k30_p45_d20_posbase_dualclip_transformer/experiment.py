"""ring4_k30_p45_d20 with the random_14_posbase_dualclip_transformer recipe (written by make_environment)."""

from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_dualclip_transformer.experiment import (
    RECIPE_EXTRA,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.shared import run_condition


def run(context):
    return run_condition(context, condition="ring4_k30_p45_d20", trainer=posbase_dualclip.train,
                         recipe_extra=RECIPE_EXTRA)
