#!/usr/bin/env python3
"""make_configs_dim.py - run configs and chunk files of the Dimitrov 2023 experiment.

Usage (dimitrov/PRE_SPEC.md "Models and training")
  python3 -I -B make_configs_dim.py --stage 1 --out dimitrov_data/configs
  python3 -I -B make_configs_dim.py --stage 2 --out dimitrov_data/configs --selection <blind>/selection.json

camargo/scripts/make_configs.py runs unchanged (same 83-config stage-1 grid, same config ids, same stage-2
rule with A at B's config) except for the fixed values that depend on the dataset size, set here before
the grid is generated (dimitrov/PRE_SPEC.md "Models and training" and Amendment D4):
  MLP_FIXED / TCN_FIXED: max_epochs 60 -> 600, patience 10 -> 30; MLP batch 4096 -> 512 so that an MLP epoch
  of the 16 315 training rows is 32 optimiser steps (as a TCN epoch: 509 tiles / 16), at most 19 200 steps
  and a patience of 960 steps (Amendment D4; the frozen text's 'a tenth of a Camargo epoch' was wrong, the
  ratio is about 1/290); KRR n_sub stays 50 000 (all training rows).
  BUDGET_GPU_HOURS: the Dimitrov limits of Amendment D4 (stage 1 <= 12 GCD-hours, stages 1+2 <= 20) instead of
  Camargo's 100/150.
Defaults changed for this experiment: --dataset data/dataset_final, --results results, --npar 1 (every run has
its GCD to itself: S1 wall seconds are exclusive single-GCD seconds, Amendment D4), --work the dimitrov_pinn
scratch directory, --chunk-minutes 45, and per-model minute estimates for the tiny dataset (DIM_ESTIMATES,
written next to the configs as dim_estimates.json) unless --estimates is given.  Every other option is
make_configs.py's.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, "..", "..", "camargo", "scripts"))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import make_configs as MC  # noqa: E402

EPOCHS = dict(max_epochs=600, patience=30)
MLP_BATCH = 512                       # Amendment D4 (32 steps per epoch on 16 315 rows)
MC.MLP_FIXED.update(EPOCHS, batch=MLP_BATCH)
MC.TCN_FIXED.update(EPOCHS)
MC.LUMI_WORK = "/scratch/PROJECT_ID/USERNAME/dimitrov_pinn"
MC.BUDGET_GPU_HOURS = {"1": 12.0, "total": 20.0}      # Amendment D4 (GCD-hours; S4 limit 10 is checked by s4_subsets_dim.py)
# planning minutes per run on one MI250X GCD (about 17 k training frames, 600 epochs at most, early
# stopping; includes module load and data transfer).  Planning only: the chunk packing, never a result.
DIM_ESTIMATES = {"A": 5.0, "B": 6.0, "C": 6.0, "D": 5.0, "E": 3.0, "F": 6.0, "G": 15.0, "H": 4.0, "oracle": 2.0}
DEFAULTS = {"--dataset": "data/dataset_final", "--results": "results", "--chunk-minutes": "45", "--npar": "1"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for k, v in DEFAULTS.items():
        if not any(a == k or a.startswith(k + "=") for a in argv):
            argv += [k, v]
    if not any(a == "--estimates" or a.startswith("--estimates=") for a in argv):
        out = None
        for i, a in enumerate(argv):
            if a == "--out" and i + 1 < len(argv):
                out = argv[i + 1]
            elif a.startswith("--out="):
                out = a.split("=", 1)[1]
        if out is None:
            print("ERROR: --out is required")
            return 2
        os.makedirs(out, exist_ok=True)
        est = os.path.join(out, "dim_estimates.json")
        with open(est, "w") as fh:
            json.dump(DIM_ESTIMATES, fh, indent=1)
        argv += ["--estimates", est]
    for m in ("A", "B", "C", "D"):
        for cid, hp in MC.model_grid(m):
            if hp["max_epochs"] != 600 or hp["patience"] != 30 or hp["batch"] != MLP_BATCH:
                raise SystemExit(f"{m} {cid}: max_epochs/patience/batch not patched ({hp})")
    for cid, hp in MC.model_grid("G"):
        if hp["max_epochs"] != 600 or hp["patience"] != 30 or hp["window"] != 201:
            raise SystemExit(f"G {cid}: hparams not as intended ({hp})")
    print("make_configs_dim: MLP/TCN max_epochs 600, patience 30, MLP batch %d, NPAR 1, budget %s GCD-hours; work dir %s"
          % (MLP_BATCH, MC.BUDGET_GPU_HOURS, MC.LUMI_WORK))
    return MC.main(argv)


if __name__ == "__main__":
    sys.exit(main())
