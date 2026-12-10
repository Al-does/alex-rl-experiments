import importlib
from dataclasses import asdict
from functools import partial
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from experiments.belief_quotient_history_jax_2026_11 import models, reinforce
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import environment as env
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip as pd
from experiments.reward_factors_persistent_nuisance_jax_2026_11.shared import factor_process

LADDER = "belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11"
FACTORS = "reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11"
LEAVES = [(LADDER, f"variant_{v}_transformer") for v in (1, 2, 3)] + [
    (FACTORS, f"{c}_transformer") for c in ("reward_both", "reward_factor_1")]
NEW_FIELDS = ("advantage_baseline", "dual_clip_cap", "dual_clip_applies_to", "diagnostics_reduction")


def standard_surrogate(ratio, advantages, clip_param=0.2):
    return jnp.minimum(advantages * ratio, advantages * jnp.clip(ratio, 1 - clip_param, 1 + clip_param))


def grid():
    ratio = jnp.linspace(0.0, 6.0, 601)
    advantages = jnp.array([-2.5, -1.0, -1e-3, 0.0, 1e-3, 1.0, 2.5])
    return jnp.meshgrid(ratio, advantages)


def test_surrogate_equals_standard_for_ratio_at_most_three():
    ratio, advantages = grid()
    surrogate, active = pd.dual_clip_surrogate(ratio, advantages, 0.2)
    keep = ratio <= 3
    np.testing.assert_array_equal(surrogate[keep], standard_surrogate(ratio, advantages)[keep])
    assert not active[keep].any()
    np.testing.assert_array_equal(surrogate[advantages >= 0], standard_surrogate(ratio, advantages)[advantages >= 0])
    np.testing.assert_array_equal(active, (advantages < 0) & (ratio > 3))
    np.testing.assert_array_equal(surrogate[active], 3 * advantages[active])


def test_gradient_zero_for_negative_advantage_and_large_ratio():
    ratio, advantages = grid()
    grad = jax.grad(lambda r: pd.dual_clip_surrogate(r, advantages, 0.2)[0].sum())(ratio)
    standard = jax.grad(lambda r: standard_surrogate(r, advantages).sum())(ratio)
    capped = (advantages < 0) & (ratio > 3)
    assert capped.any()
    np.testing.assert_array_equal(grad[capped], 0.0)
    assert np.all(standard[capped] != 0)
    np.testing.assert_array_equal(grad[ratio < 3], standard[ratio < 3])


def small_case(process, minibatches=4):
    obs_dim = process.emission.shape[1] + process.transitions.shape[0]
    spec = models.ModelSpec("transformer", obs_dim, process.transitions.shape[0], 16, 2, 1, 8)
    config = reinforce.TrainConfig(total_env_steps=8 * 16, num_envs=8, episode_length=16,
                                   num_minibatches=minibatches, temperature=1.5)
    return spec, config, models.init_params(spec, jax.random.PRNGKey(0))


def test_loss_gradient_zero_when_cap_active():
    spec, config, params = small_case(env.ladder_process(3))
    config = pd.configure(config)
    records = reinforce.rollout(spec, env.ladder_process(3), params, jax.random.PRNGKey(1), 8, 16,
                                temperature=1.5)
    batch = {k: records[k] for k in ("obs", "action")}
    batch["logp"] = records["logp"] - 2.0  # every ratio = e^2 * pi_new / pi_old > 3
    batch.update(var_g_minus_batch_mean=jnp.zeros((8, 1)), var_c=jnp.zeros((8, 1)))
    batch["advantages"] = -jnp.ones((8, 16))
    (_, info), grads = jax.value_and_grad(pd.loss, argnums=2, has_aux=True)(spec, config, params, batch, 0.0)
    assert info["dual_clip_active_frac"] == 1.0
    assert all(np.all(np.asarray(g) == 0) for g in jax.tree.leaves(grads))
    batch["advantages"] = jnp.ones((8, 16))
    (_, info), grads = jax.value_and_grad(pd.loss, argnums=2, has_aux=True)(spec, config, params, batch, 0.0)
    assert info["dual_clip_active_frac"] == 0.0


def test_positional_advantages():
    rng = np.random.default_rng(7)
    rewards = jnp.asarray(rng.random((12, 64)), dtype=jnp.float32)
    returns, centered, advantages = pd.positional_advantage_batch(rewards, 0.99)
    np.testing.assert_allclose(returns, reinforce.discounted_returns(rewards, 0.99))
    np.testing.assert_allclose(np.asarray(centered.mean(axis=0)), 0.0, atol=5e-6)
    np.testing.assert_allclose(np.asarray(advantages.std()), 1.0, rtol=2e-6)


def test_summary_takes_max_over_all_minibatches():
    info = {key: jnp.array([[0.1, 0.9, 0.3, 0.2]]) for key in pd.MAX_KEYS}
    info["entropy"] = jnp.array([[1.0, 2.0, 3.0, 4.0]])
    summary = pd.summarize_info(info)
    for key in pd.MAX_KEYS:
        assert summary[f"max_{key}"] == np.float32(0.9) and summary[key] == np.float32(0.2)
    assert summary["entropy"] == 4.0
    np.testing.assert_allclose(summary["mean_dual_clip_active_frac"], 0.375)


# Verbatim copies of the baseline formulas at origin/main cb274337, before this change.
def reference_advantages(rewards, gamma):
    returns = reinforce.discounted_returns(rewards, gamma)
    return (returns - returns.mean()) / jnp.maximum(1e-4, returns.std())


def reference_loss(spec, config, params, batch, entropy_coeff):
    logits, _, _ = models.sequence(spec, params, batch["obs"], batch.get("chunk_starts"))
    log_probs = jax.nn.log_softmax(logits / config.temperature)
    behaviour = reinforce.behaviour_log_probs(logits, config.temperature, config.exploration_epsilon)
    logp = jnp.take_along_axis(behaviour, batch["action"][..., None], -1)[..., 0]
    ratio = jnp.exp(logp - batch["logp"])
    advantages = batch["advantages"]
    clipped = jnp.clip(ratio, 1 - config.clip_param, 1 + config.clip_param)
    surrogate = jnp.minimum(advantages * ratio, advantages * clipped)
    entropy = -(jnp.exp(log_probs) * log_probs).sum(-1)
    loss = jnp.mean(-surrogate - entropy_coeff * entropy)
    return loss, {"policy_loss": -surrogate.mean(), "entropy": entropy.mean()}


def reference_make_iteration(spec, process, config, optimizer, *,
                             loss_fn=reference_loss, prepare_batch=None):
    def update(params, opt_state, batch, entropy_coeff, key):
        n = config.num_envs
        size = n // config.num_minibatches

        def epoch(carry, epoch_key):
            def minibatch(carry, indices):
                params, opt_state = carry
                sub = jax.tree_util.tree_map(lambda a: a[indices], batch)
                (_, info), grads = jax.value_and_grad(
                    partial(loss_fn, spec, config), has_aux=True
                )(params, sub, entropy_coeff)
                updates, opt_state = optimizer.update(grads, opt_state, params)
                info["grad_norm"] = optax.tree.norm(grads)
                return (optax.apply_updates(params, updates), opt_state), info

            order = jnp.arange(n) if config.num_minibatches == 1 else jax.random.permutation(epoch_key, n)
            return jax.lax.scan(minibatch, carry, order[: size * config.num_minibatches].reshape(-1, size))

        (params, opt_state), info = jax.lax.scan(
            epoch, (params, opt_state), jax.random.split(key, config.num_epochs)
        )
        return params, opt_state, jax.tree_util.tree_map(lambda a: a[-1, -1], info)

    @jax.jit
    def iteration(params, opt_state, key, entropy_coeff):
        rollout_key, update_key = jax.random.split(key)
        records = reinforce.rollout(spec, process, params, rollout_key, config.num_envs, config.episode_length,
                                    temperature=config.temperature, epsilon=config.exploration_epsilon)
        batch = {name: records[name] for name in ("obs", "action", "logp")}
        if spec.kind == "gru":
            batch["chunk_starts"] = records["chunk_starts"]
        if prepare_batch is None:
            batch["advantages"] = reference_advantages(records["reward"], config.gamma)
        else:
            batch.update(prepare_batch(spec, config, params, records))
        params, opt_state, info = update(params, opt_state, batch, entropy_coeff, update_key)
        actions = jax.nn.one_hot(records["action"], spec.n_actions).mean((0, 1))
        metrics = {
            **info,
            "episode_return_mean": records["reward"].sum(1).mean(),
            "reward_per_step": records["reward"].mean(),
            "reward_components_per_step": records["components"].mean((0, 1)),
            "sampled_entropy": records["entropy"].mean(),
            "action_fractions": actions,
        }
        return params, opt_state, metrics

    return iteration


def assert_trees_equal(a, b):
    assert jax.tree.structure(a) == jax.tree.structure(b)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("process", [env.ladder_process(2), factor_process("reward_both", env)],
                         ids=["ladder", "factors"])
def test_baseline_loss_advantages_and_iteration_bit_identical(process):
    spec, config, params = small_case(process)
    records = reinforce.rollout(spec, process, params, jax.random.PRNGKey(1), 8, 16, temperature=1.5)
    np.testing.assert_array_equal(reinforce.standardized_advantages(records["reward"], .99),
                                  reference_advantages(records["reward"], .99))
    batch = {k: records[k] for k in ("obs", "action")}
    batch["logp"] = records["logp"] - 0.3 * jnp.sin(jnp.arange(16.))
    batch["advantages"] = reference_advantages(records["reward"], .99)
    assert_trees_equal(
        jax.value_and_grad(reinforce.surrogate_loss, argnums=2, has_aux=True)(spec, config, params, batch, 0.0),
        jax.value_and_grad(reference_loss, argnums=2, has_aux=True)(spec, config, params, batch, 0.0))
    optimizer = optax.adam(config.lr)
    args = (params, optimizer.init(params), jax.random.PRNGKey(3), jnp.float32(0))
    assert_trees_equal(reinforce.make_iteration(spec, process, config, optimizer)(*args),
                       reference_make_iteration(spec, process, config, optimizer)(*args))


def test_new_iteration_logs_maxima_and_runs():
    process = env.ladder_process(2)
    spec, config, params = small_case(process)
    config = pd.configure(config)
    optimizer = optax.adam(config.lr)
    _, _, metrics = pd.make_iteration(spec, process, config, optimizer)(
        params, optimizer.init(params), jax.random.PRNGKey(3), jnp.float32(0))
    for key in pd.MAX_KEYS:
        assert metrics[f"max_{key}"] >= metrics[key]
    assert np.isfinite(metrics["max_grad_norm"]) and metrics["max_ratio_max"] > 0


@pytest.mark.parametrize("study,leaf", LEAVES)
def test_leaf_wiring(study, leaf):
    shared = importlib.import_module(f"experiments.{study}.shared")
    baseline = importlib.import_module(f"experiments.{study}.{leaf}.experiment")
    new = importlib.import_module(f"experiments.{study}.{leaf}_posbase_dualclip.experiment")
    for smoke in (False, True):
        context = type("Context", (), {"smoke": smoke})()
        with patch.object(shared.base, "run_study", side_effect=lambda *a, **kw: kw):
            before, result = baseline.run(context), new.run(context)
        assert "trainer" not in before and type(before["config"]) is reinforce.TrainConfig
        assert result["trainer"] is pd.train and type(result["config"]) is pd.TrainConfig
        expected = asdict(result["config"])
        assert {k: expected.pop(k) for k in NEW_FIELDS} == {
            "advantage_baseline": "per_position_mean", "dual_clip_cap": 3.0,
            "dual_clip_applies_to": "negative_advantages", "diagnostics_reduction": "max_over_minibatches"}
        assert expected == asdict(before["config"])
        config = result["config"]
        assert config.clip_param == .2 and config.temperature == 1.5 and config.lr == 4.2e-4
        assert config.entropy_schedule == ((0, 0.),) and config.num_epochs == 1
        assert config.num_envs == 19456 and config.num_minibatches == 64 and config.episode_length == 1024
        assert config.total_env_steps == (4096 if smoke else 2_000_000_000)
        for key in ("spec", "representation", "condition", "study", "architecture", "recipe_extra"):
            assert result[key] == before[key]
        for name in before["process"]._fields:
            np.testing.assert_array_equal(getattr(result["process"], name), getattr(before["process"], name))
