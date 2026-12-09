import json
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import pytest

from experiments.belief_quotient_history_jax_2026_11.continuation import locate_parent_run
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
