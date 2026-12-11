"""random_14_gru128 with the per-position return baseline plus negative-advantage dual clipping (cap 3)."""

from dataclasses import asdict, replace

from experiments.belief_quotient_history_jax_2026_11.shared import model_spec, train_config
from experiments.belief_quotient_history_jax_2026_11.training import run_study
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.shared import (
    ENTROPY_SCHEDULE,
    TEMPERATURE,
    TOTAL_ENV_STEPS,
    environment,
    plan_targets_for,
    random_process,
)

STUDY = "plan_random_pomdp_gru_2026_12"
CONDITION = "random_14"
ARCHITECTURE = "gru128"

RECIPE_EXTRA = {
    "advantage_baseline": "per_position_mean",
    "posbase_dualclip": {
        key: value for key, value in asdict(posbase_dualclip.TrainConfig(total_env_steps=1)).items()
        if key in ("advantage_baseline", "dual_clip_cap", "dual_clip_applies_to", "diagnostics_reduction")
    },
}


def run(context):
    return run_condition(context, condition=CONDITION)


def run_condition(context, *, condition):
    env = environment(condition)
    process = random_process(env)
    config = replace(
        train_config(context.smoke, TOTAL_ENV_STEPS),
        entropy_schedule=ENTROPY_SCHEDULE,
        temperature=TEMPERATURE,
    )
    if context.smoke:
        config = replace(config, total_env_steps=2_048)
    return run_study(
        context,
        study=STUDY,
        condition=condition,
        architecture=ARCHITECTURE,
        process=process,
        spec=model_spec(ARCHITECTURE, process),
        config=config,
        targets=plan_targets_for(env),
        representation="residual",
        recipe_extra={
            "environment": env["description"],
            "plan_relevant": env["plan_relevant"],
            "reward": "pre-transition state reward r[s]",
            "representation": "pre_final_layer_norm",
            **RECIPE_EXTRA,
        },
        trainer=posbase_dualclip.train,
    )
