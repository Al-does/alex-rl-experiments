"""REINFORCE recipe with a per-position return baseline and negative-advantage dual clipping.

Advantages: C = G - mean over episodes of G at each episode position,
A = C / max(1e-4, std(C)) (``positional_advantage_batch``, ported from
plan_random_pomdp_jax_temp15_ctx32_2026_12/random_14_posbase_transformer at 72ecd9da).
Surrogate: s = min(A*r, A*clip(r, 1-eps, 1+eps)); where A < 0, s = max(s, cap*A)
with the fixed cap 3. Everything else is the parent ``reinforce`` recipe.
Diagnostics are logged as the maximum over all minibatches of the iteration.
"""

from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp

from experiments.belief_quotient_history_jax_2026_11 import models, reinforce

DUAL_CLIP_CAP = 3.0
MAX_KEYS = ("grad_norm", "ratio_max", "log_ratio_mean", "dual_clip_active_frac")


@dataclass(frozen=True)
class TrainConfig(reinforce.TrainConfig):
    advantage_baseline: str = "per_position_mean"
    dual_clip_cap: float = DUAL_CLIP_CAP
    dual_clip_applies_to: str = "negative_advantages"
    diagnostics_reduction: str = "max_over_minibatches"


def configure(config):
    return config if isinstance(config, TrainConfig) else TrainConfig(**asdict(config))


def positional_advantage_batch(rewards, gamma):
    returns = reinforce.discounted_returns(rewards, gamma)
    centered = returns - returns.mean(axis=0, keepdims=True)
    advantages = centered / jnp.maximum(1e-4, centered.std())
    return returns, centered, advantages


def prepare_batch(spec, config, params, records):
    del spec, params
    returns, centered, advantages = positional_advantage_batch(records["reward"], config.gamma)
    shape = (config.num_envs, 1)
    return {
        "advantages": advantages,
        "var_g_minus_batch_mean": jnp.full(shape, jnp.var(returns - returns.mean())),
        "var_c": jnp.full(shape, jnp.var(centered)),
    }


def dual_clip_surrogate(ratio, advantages, clip_param, cap=DUAL_CLIP_CAP):
    """Returns the per-sample surrogate and where the dual-clip cap is active."""

    clipped = jnp.clip(ratio, 1 - clip_param, 1 + clip_param)
    standard = jnp.minimum(advantages * ratio, advantages * clipped)
    negative = advantages < 0
    surrogate = jnp.where(negative, jnp.maximum(standard, cap * advantages), standard)
    return surrogate, negative & (cap * advantages > standard)


def loss(spec, config, params, batch, entropy_coeff):
    logits, _, _ = models.sequence(spec, params, batch["obs"], batch.get("chunk_starts"))
    log_probs = jax.nn.log_softmax(logits / config.temperature)
    behaviour = reinforce.behaviour_log_probs(logits, config.temperature, config.exploration_epsilon)
    logp = jnp.take_along_axis(behaviour, batch["action"][..., None], -1)[..., 0]
    log_ratio = logp - batch["logp"]
    ratio = jnp.exp(log_ratio)
    surrogate, active = dual_clip_surrogate(
        ratio, batch["advantages"], config.clip_param, config.dual_clip_cap)
    entropy = -(jnp.exp(log_probs) * log_probs).sum(-1)
    return jnp.mean(-surrogate - entropy_coeff * entropy), {
        "policy_loss": -surrogate.mean(), "entropy": entropy.mean(),
        "ratio_max": ratio.max(), "log_ratio_mean": log_ratio.mean(),
        "dual_clip_active_frac": active.mean(),
        "var_g_minus_batch_mean": batch["var_g_minus_batch_mean"].mean(),
        "var_c": batch["var_c"].mean(),
    }


def summarize_info(info):
    """Last-minibatch values (as in the parent) plus maxima over every minibatch."""

    summary = jax.tree_util.tree_map(lambda a: a[-1, -1], info)
    summary.update({f"max_{key}": info[key].max() for key in MAX_KEYS})
    summary["mean_dual_clip_active_frac"] = info["dual_clip_active_frac"].mean()
    return summary


def make_iteration(spec, process, config, optimizer):
    return reinforce.make_iteration(
        spec, process, config, optimizer,
        loss_fn=loss, prepare_batch=prepare_batch, summarize_info=summarize_info,
    )


def train(spec, process, config, **kwargs):
    return reinforce.train(spec, process, configure(config), iteration_fn=make_iteration, **kwargs)
