"""Environments installed by make_environment, checked on the four-action ring placeholder."""

from dataclasses import replace
import importlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import jax
import numpy as np
import pytest

from experiments.belief_quotient_history_jax_2026_11 import reinforce
from experiments.belief_quotient_history_jax_2026_11.probe import probe_checkpoint
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_gru_2026_12.random_14_gru128_posbase_dualclip import (
    experiment as gru_recipe,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12 import make_environment, seed_queue, shared

NAME = "ring4_placeholder"
REFERENCE_LEAVES = ("random_14_posbase_dualclip_transformer", "random_14_gru128_posbase_dualclip")


def leaf(name):
    return importlib.import_module(seed_queue.leaf_module(name))


def recipe(module):
    with (patch.object(shared, "run_study", side_effect=lambda _, **kwargs: kwargs),
          patch.object(gru_recipe, "run_study", side_effect=lambda _, **kwargs: kwargs)):
        return module.run(SimpleNamespace(smoke=False))


def test_placeholder_is_the_four_action_ring():
    env = shared.environment(NAME)
    identity, uniform = np.eye(5), np.full((5, 5), .2)
    moves = [np.roll(identity, shift, axis=1) for shift in (-1, 1, 0, 2)]  # left, right, hold, two steps
    np.testing.assert_allclose(env["transitions"], [.8 * identity + .2 * (.9 * m + .1 * uniform) for m in moves])
    emission = np.full((5, 4), .2) + .2 * np.eye(5, 4)
    emission[4] = [.3, .2, .3, .2]
    np.testing.assert_allclose(env["emission"], emission)
    assert env["reward"] == [1, 0, 0, 0, 0] and env["initial"] == [.2] * 5
    process = shared.random_process(env)
    assert (process.n_actions, process.n_tokens, process.obs_dim) == (4, 4, 8)
    plan = env["plan_relevant"]
    directions = np.asarray(plan["directions"])
    np.testing.assert_allclose(directions @ directions.T, np.eye(4), atol=1e-9)
    np.testing.assert_allclose(directions.sum(1), 0, atol=1e-9)
    per_step = plan["reward_per_step"]["training_episode"]
    np.testing.assert_allclose(per_step["constant_by_action"], .2)  # doubly stochastic transitions
    assert plan["optimal_return"] == plan["return_by_k"][-1] > plan["constant_return"]
    assert per_step["solver"] > per_step["best_constant"]


@pytest.mark.parametrize(("new", "reference"), list(zip(make_environment.leaf_names(NAME), REFERENCE_LEAVES)))
def test_leaf_recipe_is_random_14_except_environment(new, reference):
    ours, ref = recipe(leaf(new)), recipe(leaf(reference))
    env = shared.environment(NAME)
    assert set(ours) == set(ref) and ours["condition"] == NAME
    for key in ("study", "architecture", "config", "representation", "trainer"):
        assert ours[key] == ref[key]
    assert ours["trainer"] is posbase_dualclip.train
    assert ours["spec"] == replace(ref["spec"], obs_dim=8, n_actions=4)
    np.testing.assert_array_equal(ours["process"].transitions, np.asarray(env["transitions"], np.float32))
    extra = dict(ours["recipe_extra"])
    assert extra.pop("environment") == env["description"] and extra.pop("plan_relevant") == env["plan_relevant"]
    assert extra == {k: v for k, v in ref["recipe_extra"].items() if k not in ("environment", "plan_relevant")}
    targets = ours["targets"](np.eye(5))
    assert set(targets) == {"belief", "y1", "y2", "y3", "y4"}
    np.testing.assert_array_equal(targets["y4"][:, 0], env["plan_relevant"]["directions"][3])


@pytest.mark.parametrize("name", make_environment.leaf_names(NAME))
def test_four_actions_train_and_probe(name):
    kwargs = recipe(leaf(name))
    process, spec = kwargs["process"], replace(kwargs["spec"], width=16, n_layers=1)
    config = replace(kwargs["config"], total_env_steps=2 * 8 * 64, num_envs=8, episode_length=64,
                     num_minibatches=2)
    params, curves, _ = kwargs["trainer"](spec, process, config, seed=0)
    assert params["input"]["w"].shape == (8, 16) and params["policy"]["w"].shape == (16, 4)
    assert len(curves) == 2 and all(np.isfinite(c["max_grad_norm"]) and c["max_grad_norm"] > 0 for c in curves)
    fractions = np.asarray(curves[-1]["action_fractions"])
    assert fractions.shape == (4,) and fractions.min() > 0 and np.isclose(fractions.sum(), 1)

    records = jax.device_get(reinforce.rollout(spec, process, params, jax.random.PRNGKey(1), 8, 64,
                                               track_belief=True, temperature=config.temperature))
    tokens, actions = records["obs"][..., :4].argmax(-1), records["action"]
    assert set(np.unique(actions)) == {0, 1, 2, 3}
    np.testing.assert_array_equal(records["obs"][:, 0, 4:], 0)
    np.testing.assert_array_equal(records["obs"][:, 1:, 4:], np.eye(4)[actions[:, :-1]])
    transitions, emission = np.asarray(process.transitions, float), np.asarray(process.emission, float)
    belief = np.asarray(process.initial, float) * emission[:, tokens[:, 0]].T
    for t in range(64):
        belief /= belief.sum(1, keepdims=True)
        np.testing.assert_allclose(records["belief"][:, t], belief, atol=1e-4)
        if t + 1 < 64:
            belief = np.einsum("ni,nij->nj", belief, transitions[actions[:, t]]) * emission[:, tokens[:, t + 1]].T

    report = probe_checkpoint(spec, process, params, jax.random.PRNGKey(2), smoke=True, episode_length=64,
                              representation=kwargs["representation"], targets=kwargs["targets"])
    greedy = np.asarray(report["policy"]["action_fractions"])
    assert greedy.shape == (4,) and np.isclose(greedy.sum(), 1)
    assert set(report["targets"]) == {"belief", "y1", "y2", "y3", "y4"}
    assert all(np.isfinite(value["r_squared"]) for value in report["targets"].values())


def test_constant_action_references_are_exact():
    transitions = np.array([[[.9, .1], [.2, .8]], [[.5, .5], [.5, .5]]])
    rewards = make_environment.constant_rewards(transitions, np.array([1., 0.]), np.array([1., 0.]), 3)
    np.testing.assert_allclose(rewards, [[1, .9, .83], [1, .5, .5]])


def test_install_writes_environment_and_leaf_pair(tmp_path, monkeypatch):
    study, gru_study = tmp_path / "study", tmp_path / "gru"
    study.mkdir()
    monkeypatch.setattr(make_environment, "HERE", study)
    monkeypatch.setattr(make_environment, "GRU_STUDY", gru_study)
    monkeypatch.setattr(make_environment, "analyse", lambda *a: {"directions": []})
    env = shared.environment(NAME)
    plain = tmp_path / "plain.json"
    plain.write_text(json.dumps({key: env[key] for key in ("transitions", "emission", "reward")}))
    written = make_environment.install("demo", plain)
    transformer, gru = make_environment.leaf_names("demo")
    assert {p.relative_to(tmp_path).as_posix() for p in written} == {
        "study/environment_demo.json", f"study/{transformer}/__init__.py", f"study/{transformer}/experiment.py",
        f"gru/{gru}/__init__.py", f"gru/{gru}/experiment.py"}
    installed = json.loads((study / "environment_demo.json").read_text())
    assert installed["initial"] == [.2] * 5 and installed["transitions"] == env["transitions"]
    assert 'condition="demo"' in (gru_study / gru / "experiment.py").read_text()
    with pytest.raises(FileExistsError):
        make_environment.install("demo", plain)
    plain.write_text(json.dumps({"transitions": env["transitions"], "emission": env["emission"], "reward": [1, 0]}))
    with pytest.raises(ValueError):
        make_environment.install("other", plain)


@pytest.mark.slow
def test_helper_reproduces_stored_random_14_plan_block():
    stored = shared.environment("random_14")
    block = make_environment.analyse(*make_environment.load_plain(make_environment.HERE / "environment_random_14.json")[:4])
    for key in ("sigma", "mean_belief", "regret_by_k", "regret_se", "return_by_k"):
        np.testing.assert_allclose(block[key], stored["plan_relevant"][key], rtol=0, atol=1e-9)
    ours, theirs = np.asarray(block["directions"]), np.asarray(stored["plan_relevant"]["directions"])
    np.testing.assert_allclose(ours * np.sign((ours * theirs).sum(1))[:, None], theirs, atol=1e-9)
    assert block["optimal_return"] == pytest.approx(43.425, abs=1e-3)
    assert block["constant_return"] == pytest.approx(28.602, abs=1e-3)
    assert max(block["constant_return_exact_by_action"]) == pytest.approx(block["constant_return"], abs=0.1)


def test_seed_queue_resolves_both_studies_and_rejects_unknown_leaves():
    transformer, gru = make_environment.leaf_names(NAME)
    assert seed_queue.leaf_module(transformer) == (
        f"experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.{transformer}.experiment")
    assert seed_queue.leaf_module(gru) == f"experiments.plan_random_pomdp_gru_2026_12.{gru}.experiment"
    assert seed_queue.command("m", 42, smoke=False, hardware_profile=None, upload_artifacts=True)[2:] == [
        "harness.cli", "m", "--seed", "42", "--upload-artifacts"]
    with pytest.raises(SystemExit):
        seed_queue.leaf_module("no_such_leaf")


@pytest.mark.parametrize("parent_leaf, parent_run_id", [
    ("ring4_k30_p40_d20_posbase_dualclip_transformer", "20261211T213840Z-1585d797"),
    ("ring4_k40_p45_d20_posbase_dualclip_transformer", "20261211T223700Z-560b17d7"),
])
def test_continuation_leaf_repeats_the_parent_recipe_from_its_checked_in_run(parent_leaf, parent_run_id):
    from experiments.belief_quotient_history_jax_2026_11.continuation import locate_parent_run

    restored = {"params": object(), "step_offset": 2_012_217_344, "parent": {"run_id": "p"}}
    context = SimpleNamespace(smoke=False, seed=42)
    with (patch.object(shared, "run_study", side_effect=lambda _, **kwargs: kwargs),
          patch.object(shared, "load_parent_checkpoint", return_value=restored) as load):
        ours, ref = leaf(f"{parent_leaf}_cont4b").run(context), leaf(parent_leaf).run(context)
    assert load.call_args.kwargs["parent_leaf_dir"].name == parent_leaf
    assert load.call_args.kwargs["study"] == shared.STUDY and load.call_args.kwargs["spec"] == ref["spec"]
    assert ours.pop("continue_from") is restored and "continue_from" not in ref
    assert set(ours) == set(ref)
    for key in ("study", "condition", "architecture", "config", "spec", "representation", "trainer",
                "recipe_extra"):
        assert ours[key] == ref[key]
    found = locate_parent_run(load.call_args.kwargs["parent_leaf_dir"], study=shared.STUDY, seed=42)
    assert found["run_id"] == parent_run_id
    assert found["final_step"] == 2_012_217_344 and found["b2_prefix"]
    assert seed_queue.leaf_module(f"{parent_leaf}_cont4b").endswith(f"{parent_leaf}_cont4b.experiment")
