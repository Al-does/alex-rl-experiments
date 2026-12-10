"""Critic-free Monte Carlo policy gradient in the RLlib PPO shell, fully in JAX.

Advantages are discounted episode reward-to-go (``use_critic=False``,
``lambda_=1``), standardized over the whole batch with RLlib's
``max(1e-4, std)`` floor. Every iteration samples ``num_envs`` synchronized
complete episodes, then takes one Adam step per minibatch of whole episodes
with the clipped PPO surrogate plus an additive entropy bonus. With one
minibatch the ratio is exactly one (REINFORCE); with more, later minibatches
are off-policy and the clip is active. Rollout, returns, loss and updates run
inside a single jitted function.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import time
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.belief_quotient_history_jax_2026_11 import env as hmm
from experiments.belief_quotient_history_jax_2026_11 import models


@dataclass(frozen=True)
class TrainConfig:
    total_env_steps: int
    num_envs: int = 352
    episode_length: int = 1024
    lr: float = 4.2e-4
    gamma: float = 0.99
    clip_param: float = 0.2
    num_epochs: int = 1
    num_minibatches: int = 1
    entropy_schedule: tuple[tuple[int, float], ...] = ((0, 0.0),)
    temperature: float = 1.0  # softmax temperature for sampling and the PPO likelihoods
    exploration_epsilon: float = 0.0  # uniform-action mixture weight in sampling and the PPO likelihoods

    def __post_init__(self):
        if self.num_envs % self.num_minibatches:
            raise ValueError("num_envs must be divisible by num_minibatches")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0 <= self.exploration_epsilon < 1:
            raise ValueError("exploration_epsilon must be in [0, 1)")

    @property
    def batch_steps(self) -> int:
        return self.num_envs * self.episode_length

    @property
    def iterations(self) -> int:
        return -(-self.total_env_steps // self.batch_steps)


def entropy_coefficient(schedule, steps):
    """RLlib piecewise-linear schedule, held constant after the last point."""

    points = np.asarray(schedule, dtype=np.float64)
    return float(np.interp(steps, points[:, 0], points[:, 1]))


def behaviour_log_probs(logits, temperature, epsilon):
    """Log-probabilities of ``(1 - epsilon) * softmax(logits / temperature) + epsilon / A``."""

    log_probs = jax.nn.log_softmax(logits / temperature)
    if not epsilon:
        return log_probs
    return jnp.logaddexp(jnp.log1p(-epsilon) + log_probs, jnp.log(epsilon / logits.shape[-1]))


def rollout(spec, process, params, key, num_envs, episode_length, *, greedy=False,
            track_belief=False, temperature=1.0, epsilon=0.0):
    """Sample ``num_envs`` synchronized episodes with ``lax.scan``.

    Actions are drawn from the epsilon-greedy mixture of ``softmax(logits /
    temperature)`` with the uniform policy and ``logp`` is recorded under that
    same behaviour policy; greedy rollouts ignore both. ``entropy`` is that of
    the tempered softmax."""

    reset_key, key = jax.random.split(key)
    env_state = jax.vmap(hmm.reset, (None, 0))(process, jax.random.split(reset_key, num_envs))
    belief = jax.vmap(hmm.belief_reset, (None, 0))(process, env_state.token)
    carry = models.init_carry(spec, num_envs)
    chunk = spec.chunk_len if spec.kind == "gru" else episode_length
    if episode_length % chunk:
        raise ValueError("episode length must be a multiple of the GRU chunk length")

    def decision(state, t):
        env_state, carry, belief, key = state
        key, action_key, step_key = jax.random.split(key, 3)
        obs = jax.vmap(hmm.observe, (None, 0))(process, env_state)
        logits, residual, embedding, carry = models.step(spec, params, carry, obs, t)
        log_probs = jax.nn.log_softmax(logits / temperature)
        behaviour = behaviour_log_probs(logits, temperature, epsilon)
        if greedy:
            action = jnp.argmax(logits, -1)
        else:
            action = jax.random.categorical(action_key, behaviour if epsilon else logits / temperature, -1)
        logp = jnp.take_along_axis(behaviour, action[:, None], -1)[:, 0]
        next_env, reward, components = jax.vmap(hmm.step, (None, 0, 0, 0))(
            process, jax.random.split(step_key, num_envs), env_state, action
        )
        record = {"obs": obs, "action": action, "logp": logp, "reward": reward,
                  "components": components, "entropy": -(jnp.exp(log_probs) * log_probs).sum(-1)}
        if track_belief:
            record.update(belief=belief, residual=residual, embedding=embedding,
                          state=env_state.state)
            belief = jax.vmap(hmm.belief_update, (None, 0, 0, 0))(
                process, belief, action, next_env.token
            )
        return (next_env, carry, belief, key), record

    def chunk_body(state, chunk_index):
        start_carry = state[1]
        times = chunk_index * chunk + jnp.arange(chunk)
        state, records = jax.lax.scan(decision, state, times)
        return state, (records, start_carry if spec.kind == "gru" else ())

    _, (records, starts) = jax.lax.scan(
        chunk_body, (env_state, carry, belief, key), jnp.arange(episode_length // chunk)
    )
    # records: (n_chunks, chunk, B, ...) -> (B, T, ...)
    records = jax.tree_util.tree_map(
        lambda a: jnp.moveaxis(a.reshape(episode_length, *a.shape[2:]), 0, 1), records
    )
    if spec.kind == "gru":
        records["chunk_starts"] = jnp.transpose(starts, (2, 1, 0, 3))  # (B, L, C, H)
    return records


def discounted_returns(rewards, gamma):
    def body(future, reward):
        value = reward + gamma * future
        return value, value

    _, returns = jax.lax.scan(body, jnp.zeros(rewards.shape[0]), rewards.T, reverse=True)
    return returns.T


def standardized_advantages(rewards, gamma):
    returns = discounted_returns(rewards, gamma)
    return (returns - returns.mean()) / jnp.maximum(1e-4, returns.std())


def surrogate_loss(spec, config, params, batch, entropy_coeff):
    logits, _, _ = models.sequence(spec, params, batch["obs"], batch.get("chunk_starts"))
    log_probs = jax.nn.log_softmax(logits / config.temperature)
    behaviour = behaviour_log_probs(logits, config.temperature, config.exploration_epsilon)
    logp = jnp.take_along_axis(behaviour, batch["action"][..., None], -1)[..., 0]
    ratio = jnp.exp(logp - batch["logp"])
    advantages = batch["advantages"]
    clipped = jnp.clip(ratio, 1 - config.clip_param, 1 + config.clip_param)
    surrogate = jnp.minimum(advantages * ratio, advantages * clipped)
    entropy = -(jnp.exp(log_probs) * log_probs).sum(-1)
    loss = jnp.mean(-surrogate - entropy_coeff * entropy)
    return loss, {"policy_loss": -surrogate.mean(), "entropy": entropy.mean()}


def make_iteration(spec, process, config: TrainConfig, optimizer, *,
                   loss_fn=surrogate_loss, prepare_batch=None, summarize_info=None):
    """``summarize_info`` maps the per-(epoch, minibatch) info tree to the logged
    metrics; the default keeps the last minibatch of the last epoch."""

    if summarize_info is None:
        summarize_info = partial(jax.tree_util.tree_map, lambda a: a[-1, -1])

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
        return params, opt_state, summarize_info(info)

    @jax.jit
    def iteration(params, opt_state, key, entropy_coeff):
        rollout_key, update_key = jax.random.split(key)
        records = rollout(spec, process, params, rollout_key, config.num_envs, config.episode_length,
                          temperature=config.temperature, epsilon=config.exploration_epsilon)
        batch = {name: records[name] for name in ("obs", "action", "logp")}
        if spec.kind == "gru":
            batch["chunk_starts"] = records["chunk_starts"]
        if prepare_batch is None:
            batch["advantages"] = standardized_advantages(records["reward"], config.gamma)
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


def train(spec, process, config: TrainConfig, *, seed: int, checkpoint_steps=(),
          on_checkpoint: Callable | None = None, log: Callable | None = None,
          initial_params=None, step_offset: int = 0, init_fn=models.init_params,
          iteration_fn=make_iteration):
    """Run the recipe; ``on_checkpoint(steps, params)`` fires at the start, each
    requested threshold crossing, and the end.

    ``initial_params``/``step_offset`` continue a finished run: training starts
    from the given parameters, step counts are absolute (offset + new steps),
    and the per-iteration RNG keys continue past the parent's iterations. Only
    parameters are checkpointed, so Adam moments restart from zero."""

    root = jax.random.PRNGKey(seed)
    params = initial_params if initial_params is not None else init_fn(
        spec, jax.random.fold_in(root, 0))
    optimizer = optax.adam(config.lr)
    opt_state = optimizer.init(params)
    iteration = iteration_fn(spec, process, config, optimizer)
    if step_offset % config.batch_steps:
        raise ValueError("step_offset must be a whole number of rollouts")
    first_index = step_offset // config.batch_steps
    if on_checkpoint:
        on_checkpoint(step_offset, params)
    pending = sorted(set(int(s) for s in checkpoint_steps if step_offset < s))
    curves, steps, compile_seconds, train_seconds = [], step_offset, None, 0.0
    for index in range(config.iterations):
        coeff = jnp.float32(entropy_coefficient(config.entropy_schedule, steps))
        key = jax.random.fold_in(jax.random.fold_in(root, 1), first_index + index)
        start = time.perf_counter()
        if index == 0:
            compiled = iteration.lower(params, opt_state, key, coeff).compile()
            compile_seconds = time.perf_counter() - start
            start = time.perf_counter()
        params, opt_state, metrics = compiled(params, opt_state, key, coeff)
        metrics = jax.device_get(metrics)
        elapsed = time.perf_counter() - start
        train_seconds += elapsed
        steps += config.batch_steps
        record = {
            "iteration": index + 1, "env_steps": steps, "iteration_seconds": elapsed,
            "entropy_coeff": float(coeff),
            **{name: np.asarray(value).tolist() for name, value in metrics.items()},
        }
        curves.append(record)
        if log:
            log(record)
        while pending and steps >= pending[0]:
            pending.pop(0)
            if on_checkpoint and index + 1 < config.iterations:
                on_checkpoint(steps, params)
    if on_checkpoint:
        on_checkpoint(steps, params)
    summary = {
        "env_steps": steps,
        "step_offset": step_offset,
        "iterations": config.iterations,
        "batch_steps": config.batch_steps,
        "compile_seconds": compile_seconds,
        "train_seconds": train_seconds,
        "env_steps_per_second": steps / train_seconds if train_seconds else None,
        "steady_env_steps_per_second": (
            (steps - step_offset - config.batch_steps) / (train_seconds - curves[0]["iteration_seconds"])
            if len(curves) > 1 else None
        ),
        "parameter_count": models.parameter_count(params),
        "device": str(jax.devices()[0]),
        "final_reward_per_step": curves[-1]["reward_per_step"],
    }
    return params, curves, summary
