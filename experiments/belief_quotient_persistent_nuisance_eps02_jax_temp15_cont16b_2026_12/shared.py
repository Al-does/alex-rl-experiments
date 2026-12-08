"""Continue the three Full-State transformer seeds (42-44) of
``belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11`` to 16B absolute steps.

Seed 42 restores the cont4b continuation's final checkpoint (~4.02B); seeds 43 and 44
restore the parent study's final checkpoints (~2.01B). The recipe is unchanged
(epsilon-0.02 emissions, entropy 0.0, temperature 1.5); Adam moments restart at the join."""

from pathlib import Path

from experiments.belief_quotient_history_jax_2026_11.continuation import load_parent_checkpoint
from experiments.belief_quotient_persistent_nuisance_jax_2026_11 import shared as base
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import (
    environment, shared as parent,
)
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_cont4b_2026_11 import (
    shared as cont4b,
)

STUDY = "belief_quotient_persistent_nuisance_eps02_jax_temp15_cont16b_2026_12"
TARGET_ABSOLUTE_ENV_STEPS = 16_000_000_000
LEAF = "variant_3_transformer"
PARENT_RUNS = {
    42: (Path(cont4b.__file__).resolve().parent / LEAF, cont4b.STUDY, "20261115T210506Z-e539da7f"),
    43: (cont4b.PARENT_ROOT / LEAF, parent.STUDY, "20261116T193810Z-8ff5b38c"),
    44: (cont4b.PARENT_ROOT / LEAF, parent.STUDY, "20261116T194122Z-e46b1711"),
}


def run_condition(context, *, variant, architecture):
    if context.seed not in PARENT_RUNS:
        raise ValueError(f"seed must be one of {sorted(PARENT_RUNS)}")
    parent_leaf_dir, parent_study, parent_run_id = PARENT_RUNS[context.seed]
    continue_from = load_parent_checkpoint(
        context, parent_leaf_dir=parent_leaf_dir, study=parent_study,
        spec=base.model_spec(architecture, environment.ladder_process(variant)),
    )
    if continue_from["parent"]["run_id"] != parent_run_id:
        raise ValueError(f"seed {context.seed} resolved parent run "
                         f"{continue_from['parent']['run_id']}, expected {parent_run_id}")
    return base.run_condition(
        context, variant=variant, architecture=architecture, study=STUDY,
        total_env_steps=TARGET_ABSOLUTE_ENV_STEPS - continue_from["step_offset"],
        entropy_schedule_points=parent.ENTROPY_SCHEDULE, temperature=parent.TEMPERATURE,
        environment=environment, continue_from=continue_from,
    )
