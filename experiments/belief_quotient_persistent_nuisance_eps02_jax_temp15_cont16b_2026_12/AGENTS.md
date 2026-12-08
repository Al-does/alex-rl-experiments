# belief_quotient_persistent_nuisance_eps02_jax_temp15_cont16b_2026_12

Continues the Full-State Quotient transformer (`variant_3_transformer`) of
`belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11` to 16B absolute env
steps for seeds 42, 43 and 44. Each seed restores a pinned parent run's final
`step_<N>.npz` (local `artifacts/` tree or the B2 prefix in its `run_manifest.json`):

| Seed | Parent study | Parent run | Restored step |
|------|--------------|------------|---------------|
| 42 | `..._temp15_cont4b_2026_11` | `20261115T210506Z-e539da7f` | 4,024,434,688 |
| 43 | `..._temp15_2026_11` | `20261116T193810Z-8ff5b38c` | 2,012,217,344 |
| 44 | `..._temp15_2026_11` | `20261116T194122Z-e46b1711` | 2,012,217,344 |

The additional budget is `16e9 - restored step`, rounded up to whole 19,922,944-step
rollouts, so every seed ends at 16,018,046,976 steps (804 rollouts). The recipe is
the parent's (epsilon-0.02 emissions, model, lr, entropy 0.0, temperature 1.5, batch,
probes). As in cont4b, only parameters are checkpointed, so Adam moments restart from
zero at the join; checkpoints are saved at every 2M-step crossing (each rollout) and
uploaded to B2. Smoke runs also restore the real parent checkpoint (needs B2 credentials).

```bash
uv run --group jax rl-harness experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_cont16b_2026_12.variant_3_transformer.experiment --seed 43 --smoke --hardware-profile cpu --no-upload-artifacts
```
