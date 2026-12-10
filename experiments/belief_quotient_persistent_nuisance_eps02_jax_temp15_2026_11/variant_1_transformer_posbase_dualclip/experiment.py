from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11.shared import run_condition


def run(context):
    return run_condition(context, variant=1, architecture="transformer", training_backend=posbase_dualclip)
