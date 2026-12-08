# plan_random_pomdp_jax_temp15_ctx32_2026_12

One leaf, `random_1_transformer`: the random 5-state, 3-action, 4-token controlled
POMDP `random_1` from deep-beliefs `experiments/plan_relevant_beliefs/run_other.py`
(numpy `default_rng(1)`; explicit matrices frozen in `environment.json`, uniform
initial distribution, pre-transition state reward `r[s]`, zero-delay emission).

Training is the manuscript ladder recipe (PR #234): 2B-step target, 19,456 envs x
1,024 steps, 64 minibatches, temperature 1.5 in sampling and likelihoods, entropy 0,
no epsilon, gamma 0.99, transformer 64x4 with a 32-position band. Probes use the
pre-final-LayerNorm residual against the exact filtered belief and the four
plan-relevant coordinates `y_k = b v_k` (`environment.json` -> `plan_relevant`).
Probe R^2 is linear accessibility, not causal use. Smoke outputs stay in `.smoke/`.

```bash
uv run --group jax pytest -q tests/test_plan_random_pomdp.py
uv run --group jax rl-harness experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_1_transformer.experiment --smoke --hardware-profile cpu --no-upload-artifacts
```
