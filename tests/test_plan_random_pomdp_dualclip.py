from unittest.mock import patch

import jax.numpy as jnp
import numpy as np

from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12 import shared
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_dualclip_transformer import (
    experiment as gate,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_transformer import (
    experiment as posbase,
)


def test_ported_positional_advantages_bit_identical():
    rewards = jnp.asarray(np.random.default_rng(3).random((16, 64)), dtype=jnp.float32)
    for a, b in zip(posbase.positional_advantage_batch(rewards, .99),
                    posbase_dualclip.positional_advantage_batch(rewards, .99)):
        np.testing.assert_array_equal(a, b)


def test_gate_recipe_matches_posbase_except_dual_clip():
    def call(module):
        with patch.object(shared, "run_study", side_effect=lambda *a, **k: k):
            return module.run(type("Context", (), {"smoke": False})())

    before, result = call(posbase), call(gate)
    for key in ("config", "spec", "representation", "condition", "study", "architecture"):
        assert result[key] == before[key]
    for name, value in before["process"]._asdict().items():
        np.testing.assert_array_equal(np.asarray(result["process"]._asdict()[name]), np.asarray(value))
    assert result["trainer"] is posbase_dualclip.train
    extra = dict(result["recipe_extra"])
    assert extra.pop("posbase_dualclip") == {
        "advantage_baseline": "per_position_mean", "dual_clip_cap": 3.0,
        "dual_clip_applies_to": "negative_advantages", "diagnostics_reduction": "max_over_minibatches"}
    assert extra == before["recipe_extra"]
