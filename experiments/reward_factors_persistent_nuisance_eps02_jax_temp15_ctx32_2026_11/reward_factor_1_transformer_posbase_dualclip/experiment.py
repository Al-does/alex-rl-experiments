from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11.shared import run_condition


def run(context):
    return run_condition(context, condition="reward_factor_1", training_backend=posbase_dualclip)
