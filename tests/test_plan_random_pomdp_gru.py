from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np

from experiments.belief_quotient_history_jax_2026_11.models import init_params, parameter_count
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_gru_2026_12.random_14_gru128 import experiment as gru
from experiments.plan_random_pomdp_gru_2026_12.random_14_gru128_posbase_dualclip import (
    experiment as gru_dualclip,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12 import shared
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_dualclip_transformer import (
    experiment as transformer_dualclip,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_transformer import (
    experiment as transformer,
)


def test_random_14_gru_matches_transformer_training_recipe():
    context = SimpleNamespace(smoke=False)
    with (
        patch.object(gru, "run_study", side_effect=lambda _, **kwargs: kwargs),
        patch.object(shared, "run_study", side_effect=lambda _, **kwargs: kwargs),
    ):
        recurrent = gru.run(context)
        baseline = transformer.run(context)

    assert recurrent["condition"] == baseline["condition"] == "random_14"
    assert recurrent["config"] == baseline["config"]
    assert recurrent["representation"] == baseline["representation"] == "residual"
    for left, right in zip(recurrent["process"], baseline["process"], strict=True):
        np.testing.assert_array_equal(left, right)
    belief = np.eye(5)
    for name, target in baseline["targets"](belief).items():
        np.testing.assert_array_equal(recurrent["targets"](belief)[name], target)

    spec = recurrent["spec"]
    assert (spec.kind, spec.n_layers, spec.width, spec.chunk_len) == ("gru", 2, 128, 32)
    key = jax.random.PRNGKey(0)
    assert parameter_count(init_params(spec, key)) == 199_811
    assert parameter_count(init_params(baseline["spec"], key)) == 200_771


def test_random_14_gru_posbase_dualclip_matches_gru_except_trainer_and_recipe_entries():
    def call(module):
        with patch.object(module, "run_study", side_effect=lambda _, **kwargs: kwargs):
            return module.run(SimpleNamespace(smoke=False))

    baseline, result = call(gru), call(gru_dualclip)
    assert set(result) == set(baseline) | {"trainer"}
    assert "trainer" not in baseline
    assert result["trainer"] is posbase_dualclip.train
    for key in ("study", "condition", "architecture", "spec", "config", "representation"):
        assert result[key] == baseline[key]
    assert (result["study"], result["condition"], result["architecture"]) == (
        "plan_random_pomdp_gru_2026_12", "random_14", "gru128")
    for left, right in zip(result["process"], baseline["process"], strict=True):
        np.testing.assert_array_equal(left, right)
    belief = np.eye(5)
    for name, target in baseline["targets"](belief).items():
        np.testing.assert_array_equal(result["targets"](belief)[name], target)

    extra = dict(result["recipe_extra"])
    added = {key: extra.pop(key) for key in ("advantage_baseline", "posbase_dualclip")}
    assert extra == baseline["recipe_extra"]
    assert added == transformer_dualclip.RECIPE_EXTRA == {
        "advantage_baseline": "per_position_mean",
        "posbase_dualclip": {
            "advantage_baseline": "per_position_mean", "dual_clip_cap": 3.0,
            "dual_clip_applies_to": "negative_advantages", "diagnostics_reduction": "max_over_minibatches"},
    }
