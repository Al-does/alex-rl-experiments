from dataclasses import asdict
from unittest.mock import patch

import pytest

from experiments.belief_quotient_history_jax_2026_11.continuation import locate_parent_run
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import shared as parent
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11.variant_3_transformer import (
    experiment as parent_experiment,
)
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_cont16b_2026_12 import shared as cont
from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_cont16b_2026_12.variant_3_transformer import (
    experiment,
)

FINAL_STEP = 16_018_046_976


@pytest.mark.parametrize("seed", sorted(cont.PARENT_RUNS))
def test_continuation_matches_parent_recipe(seed):
    leaf_dir, study, run_id = cont.PARENT_RUNS[seed]
    found = locate_parent_run(leaf_dir, study=study, seed=seed)
    restored = {"params": object(), "step_offset": found["final_step"], "parent": found}
    context = type("Context", (), {"smoke": False, "seed": seed})()
    with patch.object(cont.base, "run_study", side_effect=lambda *a, **kw: kw), \
            patch.object(cont, "load_parent_checkpoint", return_value=restored):
        result = experiment.run(context)
        reference = parent_experiment.run(context)
    assert found["run_id"] == run_id and found["b2_prefix"]
    assert result["continue_from"] is restored and result["study"] == cont.STUDY
    config = result["config"]
    assert found["final_step"] + config.iterations * config.batch_steps == FINAL_STEP
    assert {**asdict(config), "total_env_steps": 0} == {**asdict(reference["config"]), "total_env_steps": 0}
    assert result["spec"] == reference["spec"]


def test_unknown_seed_rejected():
    with pytest.raises(ValueError):
        experiment.run(type("Context", (), {"smoke": False, "seed": 45})())
