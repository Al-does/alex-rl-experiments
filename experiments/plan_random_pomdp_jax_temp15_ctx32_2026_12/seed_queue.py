"""Train one leaf for the given seeds, one after another, each in a fresh process.

    python -m experiments.plan_random_pomdp_jax_temp15_ctx32_2026_12.seed_queue --leaf LEAF --seeds 42

LEAF is a leaf directory of this study or of ``plan_random_pomdp_gru_2026_12``. Every seed runs
``rl-harness <leaf module> --seed S --upload-artifacts``, the command of the random_14 queues. Vast
drops a ``--run`` value containing shell loop syntax, so remote launches call this module. The exit
status is non-zero when the leaf is unknown or any seed fails; the Vast runner then keeps the box
(no result push) until its max-age cap.
"""

import argparse
from pathlib import Path
import subprocess
import sys

STUDIES = ("plan_random_pomdp_jax_temp15_ctx32_2026_12", "plan_random_pomdp_gru_2026_12")
EXPERIMENTS = Path(__file__).resolve().parents[1]


def leaf_module(leaf):
    found = [study for study in STUDIES if (EXPERIMENTS / study / leaf / "experiment.py").is_file()]
    if len(found) != 1:
        raise SystemExit(f"[seed_queue] leaf {leaf!r} found in {found}; expected exactly one of {STUDIES}")
    return f"experiments.{found[0]}.{leaf}.experiment"


def command(module, seed, *, smoke, hardware_profile, upload_artifacts):
    return [sys.executable, "-m", "harness.cli", module, "--seed", str(seed),
            *(["--smoke"] if smoke else []),
            *(["--hardware-profile", hardware_profile] if hardware_profile else []),
            "--upload-artifacts" if upload_artifacts else "--no-upload-artifacts"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--leaf", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hardware-profile", default=None)
    parser.add_argument("--upload-artifacts", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    module = leaf_module(args.leaf)
    failed = []
    for seed in args.seeds:
        run = command(module, seed, smoke=args.smoke, hardware_profile=args.hardware_profile,
                      upload_artifacts=args.upload_artifacts)
        print(f"[seed_queue] start seed={seed}: {' '.join(run)}", flush=True)
        status = subprocess.run(run, cwd=EXPERIMENTS.parent).returncode
        print(f"[seed_queue] seed={seed} exit={status}", flush=True)
        if status:
            failed.append(seed)
    print(f"[seed_queue] finished {module}: seeds {args.seeds}, failed {failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
