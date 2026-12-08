"""Random 5-state controlled POMDP trained with the manuscript ladder recipe (PR #234 settings)."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from experiments.belief_quotient_history_jax_2026_11.env import make_process
from experiments.belief_quotient_history_jax_2026_11.shared import model_spec, train_config
from experiments.belief_quotient_history_jax_2026_11.training import run_study
from experiments.belief_quotient_persistent_nuisance_jax_temp15_2026_11.shared import (
    ENTROPY_SCHEDULE, TEMPERATURE, TOTAL_ENV_STEPS,
)

STUDY = "plan_random_pomdp_jax_temp15_ctx32_2026_12"
ARCHITECTURE = "transformer"
CONTEXT_LEN = 32
ENVIRONMENT = json.loads((Path(__file__).with_name("environment.json")).read_text())
DIRECTIONS = np.asarray(ENVIRONMENT["plan_relevant"]["directions"])


def random_process():
    reward = np.asarray(ENVIRONMENT["reward"])
    return make_process(ENVIRONMENT["initial"], ENVIRONMENT["transitions"], ENVIRONMENT["emission"],
                        reward, reward[None])


def plan_targets(belief):
    coordinates = np.asarray(belief) @ DIRECTIONS.T
    return {"belief": belief, **{f"y{k + 1}": coordinates[:, k:k + 1] for k in range(len(DIRECTIONS))}}


def run_condition(context, *, condition="random_1", architecture=ARCHITECTURE):
    if condition != "random_1" or architecture != ARCHITECTURE:
        raise ValueError("only random_1 with the transformer is defined")
    process = random_process()
    config = replace(train_config(context.smoke, TOTAL_ENV_STEPS),
                     entropy_schedule=ENTROPY_SCHEDULE, temperature=TEMPERATURE)
    spec = replace(model_spec(architecture, process), context_len=CONTEXT_LEN)
    return run_study(
        context, study=STUDY, condition=condition, architecture=architecture, process=process,
        spec=spec, config=config, targets=plan_targets, representation="residual",
        recipe_extra={"environment": ENVIRONMENT["description"],
                      "plan_relevant": ENVIRONMENT["plan_relevant"],
                      "reward": "pre-transition state reward r[s]",
                      "representation": "pre_final_layer_norm"},
    )
