from unittest.mock import patch

import numpy as np
import pytest

from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import shared as ladder
from experiments.belief_quotient_persistent_nuisance_jax_2026_11 import shared as ladder_base
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12 import shared
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_1_transformer import experiment
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_transformer import experiment as experiment_14


@pytest.mark.parametrize("seed", [1, 14])
def test_environment_matches_generator(seed):
    env = shared.environment(f"random_{seed}")
    rng = np.random.default_rng(seed)
    np.testing.assert_allclose(env["transitions"], rng.dirichlet(np.full(5, .3), (3, 5)))
    np.testing.assert_allclose(env["emission"], rng.dirichlet(np.full(4, .5), 5))
    np.testing.assert_allclose(env["reward"], rng.random(5))
    process = shared.random_process(env)
    assert process.transitions.shape == (3, 5, 5) and process.obs_dim == 7


@pytest.mark.parametrize("leaf", [experiment, experiment_14])
def test_recipe_matches_manuscript_ladder(leaf):
    def call(module, base, **kw):
        with patch.object(base, "run_study", side_effect=lambda *a, **k: k):
            return module(type("Context", (), {"smoke": False})(), **kw)
    ours = call(lambda c: leaf.run(c), shared)
    ref = call(ladder.run_condition, ladder_base, variant=3, architecture="transformer")
    assert ours["config"] == ref["config"]
    assert ours["spec"].context_len == ref["spec"].context_len == 32
    assert (ours["spec"].width, ours["spec"].n_layers, ours["spec"].n_heads) == (
        ref["spec"].width, ref["spec"].n_layers, ref["spec"].n_heads)
    assert ours["representation"] == "residual"


def test_plan_targets():
    belief = np.array([[.1, .2, .3, .4, 0.], [.5, 0., 0., .25, .25]])
    env = shared.environment("random_14")
    targets = shared.plan_targets_for(env)(belief)
    assert set(targets) == {"belief", "y1", "y2", "y3", "y4"}
    np.testing.assert_allclose(targets["y2"][:, 0], belief @ np.asarray(env["plan_relevant"]["directions"][1]))
