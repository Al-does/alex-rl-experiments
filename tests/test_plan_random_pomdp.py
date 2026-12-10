from hashlib import sha256
import json
from pathlib import Path
import re
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.belief_quotient_history_jax_2026_11.reinforce import standardized_advantages
from experiments.belief_quotient_history_jax_2026_11.continuation import locate_parent_run
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import shared as ladder
from experiments.belief_quotient_persistent_nuisance_jax_2026_11 import shared as ladder_base
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12 import shared
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_1_transformer import experiment
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_transformer import experiment as experiment_14
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_transformer import (
    experiment as experiment_14_posbase,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_transformer.experiment import (
    positional_advantage_batch,
)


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


def test_positional_advantages_zero_position_mean_unit_std():
    rng = np.random.default_rng(7)
    rewards = jnp.asarray(rng.random((12, 64)), dtype=jnp.float32)
    _, centered, advantages = positional_advantage_batch(rewards, 0.99)
    np.testing.assert_allclose(np.asarray(centered.mean(axis=0)), 0.0, atol=5e-6)
    np.testing.assert_allclose(np.asarray(advantages.std()), 1.0, rtol=2e-6)


def test_baseline_advantages_bit_identical():
    rng = np.random.default_rng(7)
    rewards = jnp.asarray(rng.random((6, 32)), dtype=jnp.float32)
    advantages = standardized_advantages(rewards, 0.99)
    digest = sha256(np.asarray(advantages).tobytes()).hexdigest()
    assert digest == "1cb4463eee7e846c5c8080bcd3e52e5e843cbc420c6e894a19e45523f11cb004"


def test_posbase_recipe_matches_baseline_except_advantages():
    def call(module):
        with patch.object(shared, "run_study", side_effect=lambda *a, **k: k):
            return module.run(type("Context", (), {"smoke": False})())

    baseline = call(experiment_14)
    posbase = call(experiment_14_posbase)
    assert posbase["config"] == baseline["config"]
    assert posbase["spec"] == baseline["spec"]
    for name, value in baseline["process"]._asdict().items():
        np.testing.assert_array_equal(np.asarray(posbase["process"]._asdict()[name]), np.asarray(value))
    assert posbase["representation"] == baseline["representation"]
    assert posbase["recipe_extra"]["advantage_baseline"] == "per_position_mean"
    assert "advantage_baseline" not in baseline["recipe_extra"]
    assert posbase["trainer"] is experiment_14_posbase.positional_trainer
    assert "trainer" not in baseline


@pytest.mark.parametrize(("study", "leaf"), [
    (shared.STUDY, "random_1_transformer"),
    (shared.STUDY, "random_14_transformer"),
    ("plan_random_pomdp_gru_2026_12", "random_14_gru128"),
])
def test_archived_results_keep_final_metrics_and_full_b2_reference(study, leaf):
    leaf_dir = Path(__file__).resolve().parents[1] / "experiments" / study / leaf
    for seed in (42, 43, 44):
        parent = locate_parent_run(leaf_dir, study=study, seed=seed)
        run = leaf_dir / "results" / parent["run_id"]
        summary = json.loads((run / "condition_summary.json").read_text())
        final = summary["final_checkpoint"]
        last_batch = json.loads((run / "training_curves.jsonl").read_text().splitlines()[-1])
        reference = summary["full_probe_summary"]

        assert "checkpoint_reports" not in summary
        assert summary["seed"] == seed
        assert final["checkpoint_step"] == last_batch["env_steps"] == parent["final_step"]
        assert summary["training"]["final_episode_return_mean"] == last_batch["episode_return_mean"]
        assert final["policy_mode"] == "greedy"
        assert set(final["probe_r_squared"]) == {"belief", "y1", "y2", "y3", "y4"}
        assert reference["bucket"] == parent["b2_bucket"]
        assert reference["key"] == f"{parent['b2_prefix']}/compact-results/condition_summary.json"
        assert re.fullmatch(r"[0-9a-f]{64}", reference["sha256"])
