# reward_factors_persistent_nuisance_eps02_jax_temp15_ctx32_2026_11

Copy of the PR #231 recipe with emission epsilon 0.02 (not exploration).
T0, effect size 2.5, uniform initial distribution, reward state 2, architecture,
training budgets, temperature 1.5, entropy 0, and probes are unchanged.
No epsilon-greedy exploration. Smoke retains 4,096 steps.
The effect size scales the existing destination-state-2 log-odds tilt directions.
The reward-factor study uses two independent variant-3 factors with Kronecker
transitions/emissions and uniform joint initialization.
No historical analytic optima are asserted for this emission matrix.

## `*_transformer_posbase_dualclip` leaves

Siblings of the transformer leaves with two REINFORCE changes (`posbase_dualclip.py`
in the ladder study): per-position return baseline C = G - mean over episodes of G
at each position, A = C / max(1e-4, std(C)); and dual clipping for A < 0 only,
s = max(min(A*r, A*clip(r, .8, 1.2)), 3*A), with the cap fixed at 3.
Everything else (2B steps, 19,456 x 1,024 batch, 64 minibatches, lr, clip .2,
temperature 1.5, entropy 0, no gradient clipping, checkpoints, probes) is the
baseline's. `resolved_recipe.json` records `training.advantage_baseline`,
`dual_clip_cap`, `dual_clip_applies_to` and `diagnostics_reduction`. Curves add
`max_{grad_norm,ratio_max,log_ratio_mean,dual_clip_active_frac}` over all 64
minibatches and `mean_dual_clip_active_frac`; unprefixed keys stay last-minibatch.
Baseline leaves' code path is unchanged (`uv run --group jax pytest -q tests/test_posbase_dualclip.py`).
