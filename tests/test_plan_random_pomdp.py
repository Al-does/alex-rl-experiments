from unittest.mock import patch

import numpy as np

from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import shared as ladder
from experiments.belief_quotient_persistent_nuisance_jax_2026_11 import shared as ladder_base
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12 import shared
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_1_transformer import experiment


def test_environment_matches_generator():
    rng = np.random.default_rng(1)
    np.testing.assert_allclose(shared.ENVIRONMENT["transitions"], rng.dirichlet(np.full(5, .3), (3, 5)))
    np.testing.assert_allclose(shared.ENVIRONMENT["emission"], rng.dirichlet(np.full(4, .5), 5))
    np.testing.assert_allclose(shared.ENVIRONMENT["reward"], rng.random(5))
    process = shared.random_process()
    assert process.transitions.shape == (3, 5, 5) and process.obs_dim == 7


def test_recipe_matches_manuscript_ladder():
    def call(module, base, **kw):
        with patch.object(base, "run_study", side_effect=lambda *a, **k: k):
            return module(type("Context", (), {"smoke": False})(), **kw)
    ours = call(lambda c: experiment.run(c), shared)
    ref = call(ladder.run_condition, ladder_base, variant=3, architecture="transformer")
    assert ours["config"] == ref["config"]
    assert ours["spec"].context_len == ref["spec"].context_len == 32
    assert (ours["spec"].width, ours["spec"].n_layers, ours["spec"].n_heads) == (
        ref["spec"].width, ref["spec"].n_layers, ref["spec"].n_heads)
    assert ours["representation"] == "residual"


def test_plan_targets():
    belief = np.array([[.1, .2, .3, .4, 0.], [.5, 0., 0., .25, .25]])
    targets = shared.plan_targets(belief)
    assert set(targets) == {"belief", "y1", "y2", "y3", "y4"}
    np.testing.assert_allclose(targets["y1"][:, 0], belief @ shared.DIRECTIONS[0])
