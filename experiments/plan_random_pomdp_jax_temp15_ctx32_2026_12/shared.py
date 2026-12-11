"""Random 5-state controlled POMDP trained with the manuscript ladder recipe (PR #234 settings)."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from experiments.belief_quotient_history_jax_2026_11.continuation import load_parent_checkpoint
from experiments.belief_quotient_history_jax_2026_11.env import make_process
from experiments.belief_quotient_history_jax_2026_11.shared import model_spec, train_config
from experiments.belief_quotient_history_jax_2026_11.training import run_study
from experiments.belief_quotient_persistent_nuisance_jax_temp15_2026_11.shared import (
    ENTROPY_SCHEDULE, TEMPERATURE, TOTAL_ENV_STEPS,
)

STUDY = "plan_random_pomdp_jax_temp15_ctx32_2026_12"
ARCHITECTURE = "transformer"
CONTEXT_LEN = 32


def environment(condition):
    """``environment_<condition>.json`` beside this file; ``make_environment.py`` installs new ones."""

    path = Path(__file__).with_name(f"environment_{condition}.json")
    if not path.is_file():
        raise ValueError(f"unknown condition {condition!r}: no {path.name}")
    return json.loads(path.read_text())


def random_process(env):
    reward = np.asarray(env["reward"])
    return make_process(env["initial"], env["transitions"], env["emission"], reward, reward[None])


def plan_targets_for(env):
    directions = np.asarray(env["plan_relevant"]["directions"])

    def targets(belief):
        coordinates = np.asarray(belief) @ directions.T
        return {"belief": belief, **{f"y{k + 1}": coordinates[:, k:k + 1] for k in range(len(directions))}}
    return targets


def run_condition(context, *, condition, architecture=ARCHITECTURE, trainer=None, recipe_extra=None,
                  continue_from_leaf=None):
    """``continue_from_leaf`` names a leaf of this study: its completed run of the same seed is restored
    from the final checkpoint and trained for another ``TOTAL_ENV_STEPS`` (parameters only; Adam restarts)."""

    if architecture != ARCHITECTURE:
        raise ValueError("only the transformer is defined")
    env = environment(condition)
    process = random_process(env)
    config = replace(train_config(context.smoke, TOTAL_ENV_STEPS),
                     entropy_schedule=ENTROPY_SCHEDULE, temperature=TEMPERATURE)
    spec = replace(model_spec(architecture, process), context_len=CONTEXT_LEN)
    kwargs = {"trainer": trainer} if trainer is not None else {}
    if continue_from_leaf is not None:
        kwargs["continue_from"] = load_parent_checkpoint(
            context, parent_leaf_dir=Path(__file__).with_name(continue_from_leaf), study=STUDY, spec=spec)
    return run_study(
        context, study=STUDY, condition=condition, architecture=architecture, process=process,
        spec=spec, config=config, targets=plan_targets_for(env), representation="residual",
        recipe_extra={"environment": env["description"],
                      "plan_relevant": env["plan_relevant"],
                      "reward": "pre-transition state reward r[s]",
                      "representation": "pre_final_layer_norm",
                      **(recipe_extra or {})},
        **kwargs,
    )
