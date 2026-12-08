from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_cont16b_2026_12.shared import run_condition


def run(context):
    return run_condition(context, variant=3, architecture="transformer")
