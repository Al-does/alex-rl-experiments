# plan_random_pomdp_jax_temp15_ctx32_2026_12

Leaves `random_1_transformer` and `random_14_transformer`: random 5-state, 3-action,
4-token controlled POMDPs `random_<seed>` from deep-beliefs
`experiments/plan_relevant_beliefs/run_other.py` (numpy `default_rng(<seed>)`; explicit
matrices frozen in `environment_random_<seed>.json`, uniform initial distribution,
pre-transition state reward `r[s]`, zero-delay emission). `random_14` has the larger
control gap (optimal return 43.4 vs 28.6 for the best constant action) and graded
drop-one regrets across `y_1..y_3`.

Training is the manuscript ladder recipe (PR #234): 2B-step target, 19,456 envs x
1,024 steps, 64 minibatches, temperature 1.5 in sampling and likelihoods, entropy 0,
no epsilon, gamma 0.99, transformer 64x4 with a 32-position band. Probes use the
pre-final-LayerNorm residual against the exact filtered belief and the four
plan-relevant coordinates `y_k = b v_k` (`environment_random_<seed>.json` -> `plan_relevant`).
Probe R^2 is linear accessibility, not causal use. Smoke outputs stay in `.smoke/`.

The archived transformer runs here and GRU runs in `plan_random_pomdp_gru_2026_12`
keep final metrics in Git's `condition_summary.json`: use `training` for the last
batch and `final_checkpoint` for greedy policy and held-out probe metrics.
For checkpoint trajectories, fetch the original JSON from the
`full_probe_summary.bucket` and `full_probe_summary.key` in that file and verify
it against `full_probe_summary.sha256` before reading `checkpoint_reports`.

```bash
uv run --group jax pytest -q tests/test_plan_random_pomdp.py
uv run --group jax rl-harness experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_1_transformer.experiment --smoke --hardware-profile cpu --no-upload-artifacts
```

`random_14_posbase_dualclip_transformer` is the seed-43 gate for the eps02
`*_posbase_dualclip` reruns: `random_14_posbase_transformer` plus dual clipping for
negative advantages, s = max(min(A*r, A*clip(r, .8, 1.2)), 3*A), cap fixed at 3
(shared `posbase_dualclip.py` from the eps02 ladder study; recorded under
`recipe_extra.posbase_dualclip`). Pass: final reward/step > 0.432 and no
iteration-to-iteration reward/step drop above 1%.
`tests/test_plan_random_pomdp.py::test_baseline_advantages_bit_identical` hashes
float bytes and fails on macOS CPU even on the unmodified branch.

## Installing another environment (`make_environment.py`)

```bash
uv run --group jax python -m experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.make_environment NAME PLAIN.json
```

`PLAIN.json` has `transitions[a][s][s']`, `emission[s'][o]`, `reward[s]` (same conventions as
`random_14`; any number of actions). The command writes `environment_NAME.json` and the leaf pair
`NAME_posbase_dualclip_transformer` (here) and `NAME_gru128_posbase_dualclip`
(`plan_random_pomdp_gru_2026_12`); both reuse the `random_14` posbase-dualclip recipes and differ only
in the environment. It refuses to overwrite without `--force`. `ring4_placeholder` is a four-action
test environment (five-state ring), not a research condition.

`plan_relevant` comes from the same solver call as `random_14` (`plan_belief.py` is a verbatim copy of
deep-beliefs `experiments/plan_relevant_beliefs/plan_belief.py`); regenerating `random_14` reproduces
the stored sigma, returns and regrets to 1e-12 and the directions up to sign. New files add reference
values: `optimal_return`, `constant_return` (discounted, gamma 0.99, from the first belief) and
`reward_per_step` in the units of the logs. `training_episode` is the mean over all 1,024 steps
(compare with `reward_per_step` in `training_curves.jsonl`; `episode_return_mean` is 1,024 times
that); `greedy_evaluation` drops the first 64 steps (compare with
`checkpoint_reports[-1].policy.reward_per_step` in `condition_summary.json`). Share of the gap
closed = `(agent - best_constant) / (solver - best_constant)`. `solver` is the point-based
discounted-optimal policy on the exact belief, not a certified upper bound. The whole block is copied
into each run's `resolved_recipe.json`.

Remote queues call a module, because Vast drops `--run` values containing shell loops:

```bash
python -m experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.seed_queue --leaf NAME_posbase_dualclip_transformer --seeds 42
uv run --group jax pytest -q tests/test_plan_random_pomdp_environments.py
```

## Continuing a finished run (`*_cont4b`)

`ring4_k30_p40_d20_posbase_dualclip_transformer_cont4b` and
`ring4_k40_p45_d20_posbase_dualclip_transformer_cont4b` pass `continue_from_leaf=` to
`shared.run_condition`, which uses `belief_quotient_history_jax_2026_11.continuation` like the eps02
`cont4b` study: it finds the parent leaf's single completed checked-in run of the same seed, fetches
its final `step_<N>.npz` (local `artifacts/` or the B2 prefix in the parent's `run_manifest.json`;
needs B2 credentials, also in smoke runs) and trains another `TOTAL_ENV_STEPS` with the unchanged
recipe. Only parameters are checkpointed, so Adam moments restart from zero at the join; the learning
rate and entropy coefficient are constant, and the per-iteration random keys continue after the
parent's. `env_steps` and `checkpoint_step` are absolute (2,012,217,344 to 4,024,434,688) while
`iteration` restarts at 1; the first checkpoint report (`is_restored: true`) re-probes the restored
parameters, and `continued_from` in `resolved_recipe.json` and `condition_summary.json` names the
parent run.
