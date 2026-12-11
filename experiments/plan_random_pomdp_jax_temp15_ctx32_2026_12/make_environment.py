"""Install a controlled-HMM environment for the posbase-dualclip transformer and GRU-128 leaves.

    python -m experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.make_environment NAME PLAIN.json

PLAIN.json holds ``transitions[a][s][s']``, ``emission[s'][o]`` and ``reward[s]`` (optional ``initial``,
default uniform; optional ``description``). Conventions are those of ``random_14``: reward of the
pre-transition state, token emitted by the new state, discount 0.99. Writes ``environment_NAME.json``
beside this file and, unless ``--no-leaves``, the leaf pair ``NAME_posbase_dualclip_transformer`` (here)
and ``NAME_gru128_posbase_dualclip`` (``plan_random_pomdp_gru_2026_12``).

The ``plan_relevant`` block is ``plan_belief.analyse(*from_hmm(T, E, r, initial), gamma=0.99, seed=0,
n_ret=2048)``, the call that produced ``random_14`` (deep-beliefs ``plan_relevant_beliefs/run_other.py``;
``plan_belief.py`` is a verbatim copy). Directions are sign-fixed so their largest entry is positive.

Units. ``*_return`` values are discounted sums (gamma 0.99, 1,500 steps, expected reward given the
belief) from the first belief. Training logs report undiscounted reward: ``reward_per_step`` is the mean
over every step of every 1,024-step episode and ``episode_return_mean`` is 1,024 times that. Greedy
probe evaluation (``checkpoint_reports[*].policy.reward_per_step``) drops the first 64 steps of each
episode. ``reward_per_step`` below gives references in both of those units; ``return * (1 - gamma)`` is
only the stationary approximation. Share of the gap closed:
``(agent - best_constant) / (solver - best_constant)`` with all three in the same unit. ``solver`` is the
point-based discounted-optimal policy acting on the exact belief, not a certified upper bound.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.belief_quotient_history_jax_2026_11.probe import probe_budget
from experiments.belief_quotient_history_jax_2026_11.shared import EPISODE_LENGTH
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12 import plan_belief

HERE = Path(__file__).resolve().parent
GRU_STUDY = HERE.parent / "plan_random_pomdp_gru_2026_12"
GAMMA = 0.99
RETURN_HORIZON = 1500  # plan_belief.returns default
N_RETURNS = 2048
N_EPISODES = 4096
TRANSFORMER_LEAF = '''"""{name} with the random_14_posbase_dualclip_transformer recipe (written by make_environment)."""

from experiments.belief_quotient_persistent_nuisance_eps02_jax_temp15_2026_11 import posbase_dualclip
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.random_14_posbase_dualclip_transformer.experiment import (
    RECIPE_EXTRA,
)
from experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.shared import run_condition


def run(context):
    return run_condition(context, condition="{name}", trainer=posbase_dualclip.train,
                         recipe_extra=RECIPE_EXTRA)
'''
GRU_LEAF = '''"""{name} with the random_14_gru128_posbase_dualclip recipe (written by make_environment)."""

from experiments.plan_random_pomdp_gru_2026_12.random_14_gru128_posbase_dualclip.experiment import (
    run_condition,
)


def run(context):
    return run_condition(context, condition="{name}")
'''


def leaf_names(name):
    """(transformer leaf, GRU leaf) directory names for environment ``name``."""

    return f"{name}_posbase_dualclip_transformer", f"{name}_gru128_posbase_dualclip"


def load_plain(path):
    plain = json.loads(Path(path).read_text())
    T, E, r = (np.asarray(plain[key], dtype=float) for key in ("transitions", "emission", "reward"))
    if T.ndim != 3 or T.shape[1] != T.shape[2] or E.ndim != 2 or E.shape[0] != T.shape[1] or r.shape != T.shape[1:2]:
        raise ValueError(f"expected transitions (A,S,S), emission (S,O), reward (S,); got {T.shape}, {E.shape}, {r.shape}")
    initial = np.asarray(plain.get("initial", np.full(len(r), 1 / len(r))), dtype=float)
    for label, rows in (("transitions", T), ("emission", E), ("initial", initial)):
        if rows.min() < 0 or not np.allclose(rows.sum(-1), 1.0, atol=1e-9):
            raise ValueError(f"{label} rows must be probability distributions")
    return T, E, r, initial, plain.get("description")


def constant_rewards(T, r, initial, steps):
    """Exact expected reward at each step under each constant action: out[a, t]."""

    out = np.empty((len(T), steps))
    for a, matrix in enumerate(T):
        state = initial
        for t in range(steps):
            out[a, t] = state @ r
            state = state @ matrix
    return out


def solver_rewards(sv, episodes, steps, seed):
    """Expected reward given the belief at each step of fresh episodes under the solver policy."""

    rng = np.random.default_rng(seed)
    belief = sv.b0[rng.choice(len(sv.p0), episodes, p=sv.p0)]
    out = np.empty((episodes, steps))
    for t in range(steps):
        out[:, t] = belief @ sv.r
        belief = plan_belief.step(sv.K, belief, sv.policy(belief), rng.random(episodes))
    return out


def per_step_block(constant, solver, start):
    by_action = constant[:, start:].mean(1)
    episodes = solver[:, start:].mean(1)
    return {
        "constant_by_action": by_action.tolist(),
        "best_constant": float(by_action.max()),
        "best_constant_action": int(by_action.argmax()),
        "solver": float(episodes.mean()),
        "solver_se": float(episodes.std(ddof=1) / np.sqrt(len(episodes))),
    }


def analyse(T, E, r, initial, *, seed=0):
    sv, res = plan_belief.analyse(*plan_belief.from_hmm(T, E, r, initial), gamma=GAMMA, seed=seed, n_ret=N_RETURNS)
    directions = np.asarray(res["directions"])
    directions *= np.sign(directions[np.arange(len(directions)), np.abs(directions).argmax(1)])[:, None]
    discounted = constant_rewards(T, r, initial, RETURN_HORIZON) @ GAMMA ** np.arange(RETURN_HORIZON)
    warmup = probe_budget(False)["warmup"]
    constant = constant_rewards(T, r, initial, EPISODE_LENGTH)
    solver = solver_rewards(sv, N_EPISODES, EPISODE_LENGTH, seed + 1)
    return {
        "source": "make_environment.py: plan_belief.analyse(*from_hmm(T, E, r, initial), "
                  f"gamma={GAMMA}, seed={seed}, n_ret={N_RETURNS})",
        "gamma": GAMMA,
        "sigma": res["sigma"],
        "directions": directions.tolist(),
        "mean_belief": res["mean_belief"],
        "regret_by_k": res["regret_by_k"],
        "regret_se": res["regret_se"],
        "return_by_k": res["by_k"],
        "plans": res["plans"],
        "optimal_return": res["by_k"][-1],
        "optimal_return_se": res["full_se"],
        "constant_return": res["constant"],
        "constant_return_exact_by_action": discounted.tolist(),
        "reward_per_step": {
            "episode_length": EPISODE_LENGTH,
            "solver_episodes": N_EPISODES,
            "training_episode": per_step_block(constant, solver, 0),
            "greedy_evaluation": {"warmup": warmup, **per_step_block(constant, solver, warmup)},
        },
    }


def install(name, plain_path, *, leaves=True, force=False):
    if not name.isidentifier():
        raise ValueError("NAME must be a Python identifier (it names packages)")
    T, E, r, initial, description = load_plain(plain_path)
    target = HERE / f"environment_{name}.json"
    written = {target: None}
    if leaves:
        for study, leaf, source in zip((HERE, GRU_STUDY), leaf_names(name), (TRANSFORMER_LEAF, GRU_LEAF)):
            written[study / leaf / "__init__.py"] = ""
            written[study / leaf / "experiment.py"] = source.format(name=name)
    existing = [path for path in written if path.exists()]
    if existing and not force:
        raise FileExistsError(f"refusing to overwrite {existing}; pass --force")
    written[target] = json.dumps({
        "description": description or (
            f"Controlled HMM '{name}': {T.shape[1]} states, {T.shape[0]} actions, {E.shape[1]} tokens; "
            f"installed from {Path(plain_path).name}."),
        "solver_numpy_version": np.__version__,
        "initial": initial.tolist(),
        "transitions": T.tolist(),
        "emission": E.tolist(),
        "reward": r.tolist(),
        "plan_relevant": analyse(T, E, r, initial),
    }, indent=2) + "\n"
    for path, text in written.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return list(written)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("name")
    parser.add_argument("plain", type=Path)
    parser.add_argument("--no-leaves", action="store_true", help="write only environment_NAME.json")
    parser.add_argument("--force", action="store_true", help="overwrite an installed environment and its leaves")
    args = parser.parse_args(argv)
    for path in install(args.name, args.plain, leaves=not args.no_leaves, force=args.force):
        print(path)


if __name__ == "__main__":
    main()
