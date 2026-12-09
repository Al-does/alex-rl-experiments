"""random_14 with the episode-position return mean removed from advantages."""

import jax.numpy as jnp

from experiments.belief_quotient_history_jax_2026_11.reinforce import (
    discounted_returns, make_iteration, surrogate_loss, train,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.shared import run_condition


def positional_advantage_batch(rewards, gamma):
    returns = discounted_returns(rewards, gamma)
    centered = returns - returns.mean(axis=0, keepdims=True)
    advantages = centered / jnp.maximum(1e-4, centered.std())
    return returns, centered, advantages


def prepare_positional_batch(spec, config, params, records):
    del spec, params
    returns, centered, advantages = positional_advantage_batch(records["reward"], config.gamma)
    batch_centered = returns - returns.mean()
    shape = (config.num_envs, 1)
    return {
        "advantages": advantages,
        "var_g_minus_batch_mean": jnp.full(shape, jnp.var(batch_centered)),
        "var_c": jnp.full(shape, jnp.var(centered)),
    }


def positional_loss(spec, config, params, batch, entropy_coeff):
    loss, info = surrogate_loss(spec, config, params, batch, entropy_coeff)
    info["var_g_minus_batch_mean"] = batch["var_g_minus_batch_mean"].mean()
    info["var_c"] = batch["var_c"].mean()
    return loss, info


def make_positional_iteration(spec, process, config, optimizer):
    return make_iteration(
        spec, process, config, optimizer,
        loss_fn=positional_loss, prepare_batch=prepare_positional_batch,
    )


def positional_trainer(spec, process, config, **kwargs):
    return train(spec, process, config, iteration_fn=make_positional_iteration, **kwargs)


def run(context):
    return run_condition(
        context, condition="random_14", trainer=positional_trainer,
        recipe_extra={"advantage_baseline": "per_position_mean"},
    )
