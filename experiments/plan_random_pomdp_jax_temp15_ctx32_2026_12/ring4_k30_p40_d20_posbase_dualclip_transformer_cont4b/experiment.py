"""ring4_k30_p40_d20_posbase_dualclip_transformer continued from its final checkpoint for another 2B steps.

Restores the parent leaf's completed run of the same seed (2,012,217,344 steps; B2 prefix in its
``run_manifest.json``) and repeats the parent recipe, so recorded steps run to 4,024,434,688.
"""

from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_dualclip_transformer.experiment import (
    RECIPE_EXTRA,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.shared import run_condition

PARENT_LEAF = "ring4_k30_p40_d20_posbase_dualclip_transformer"


def run(context):
    return run_condition(context, condition="ring4_k30_p40_d20", trainer=posbase_dualclip.train,
                         recipe_extra=RECIPE_EXTRA, continue_from_leaf=PARENT_LEAF)
