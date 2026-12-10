"""random_14 with the per-position return baseline plus negative-advantage dual clipping (cap 3)."""

from dataclasses import asdict

from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.shared import run_condition

RECIPE_EXTRA = {
    "advantage_baseline": "per_position_mean",
    "posbase_dualclip": {
        key: value for key, value in asdict(posbase_dualclip.TrainConfig(total_env_steps=1)).items()
        if key in ("advantage_baseline", "dual_clip_cap", "dual_clip_applies_to", "diagnostics_reduction")
    },
}


def run(context):
    return run_condition(context, condition="random_14", trainer=posbase_dualclip.train,
                         recipe_extra=RECIPE_EXTRA)
