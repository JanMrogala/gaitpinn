#!/usr/bin/env python3
"""evaluate_dim.py - evaluation of the Dimitrov 2023 experiment with camargo/scripts/evaluate.py.

    python3 -I -B evaluate_dim.py --results DIR --dataset dimitrov_data/dataset_final --out OUT \
        [--select-stage1 [--allow-partial]] [--selection OUT1/selection.json] [--configs ...] [--n-boot 1000 --seed 0]

evaluate.py runs unchanged (recomputed RMSE from the stored predictions, seed-0 validation selection, K2/K3/K4
with the paired subject bootstrap, blind --select-stage1 mode, wording scan) with:
  - its split module replaced by splits_dim (version "3" only; validation subjects P03 and P08; the table
    cells of splits_dim.condition_groups: four level labels, ramp 5/15 deg ascent/descent, stair ascent/descent);
  - subject names Pxx instead of ABxx;
  - every finished run required to record dataset_created (a run from another build is 'wrong_dataset');
  - the TCN span text at 100 Hz (Camargo: 200 Hz);
  - the Methods text of summary.md rewritten for this dataset (Dimitrov et al. 2023, 10 healthy adults, 20 Hz
    wrench filter, ramp/stair model mass, height proxy, patience 30, no secondary subject split), then scanned
    with evaluate.FORBIDDEN again.  A replacement whose Camargo text is not found is printed as a warning (the
    summary is still written); the selected-G span line and the 'PRE_SPEC line 36/38' references are rewritten;
  - the kill criteria of dimitrov/PRE_SPEC.md (Gates; Amendment D4) applied on top of evaluate.gates: a K3/K4 CI
    half-width above 0.15 -> 'inconclusive' (pass null, ratio-rule verdict kept), K2 fail -> 'not interpretable as
    a shift test', kernel-ridge (E) validation R2 per joint with the underpowered flag (knee or ankle < 0.8; this
    uses validation frames only and is also written in blind mode);
  - gates.json also gets 'early_stopping' (network runs whose stop_reason is max_epochs) and 'seed_invariance'
    (E, F, H fit all training rows whatever the seed: their seed SD is 0 by construction).
Everything else (runs.csv, selection.json, exit codes) is evaluate.py's.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, "..", "..", "camargo", "scripts"))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import splits_dim as SD  # noqa: E402
import evaluate as EV  # noqa: E402

EV.S = SD
EV.SPLIT_CODE = {"val": SD.SPLIT_VAL, "test_primary": SD.SPLIT_TEST_PRIMARY, "test_secondary": SD.SPLIT_TEST_SECONDARY}
RATE_HZ = 100.0
KILL_HALF_WIDTH = 0.15      # dimitrov/PRE_SPEC.md Gates, kill criteria (Amendment D4)
KILL_R2 = 0.8
SEED_INVARIANT = ("E", "F", "H")
NETWORK_MODELS = ("A", "B", "C", "D", "G")
DATA_TEXT = ("Data: Dimitrov et al. 2023 (figshare 22227337, CC BY 4.0), 10 healthy adults walking overground on "
             "level ground, two ramps (5 and 15 deg) and a staircase, two force plates; this dataset build holds "
             "{nsub} of them. Level-ground trials were captured in one session and the ramp and stair trials in another "
             "(different model scaling and plate placement), so the tested shift is condition plus session "
             "(dimitrov/PRE_SPEC.md, Data). ")
WRENCH_TEXT = ("physics layer with the measured, 20 Hz filtered right-foot wrench (dimitrov/PRE_SPEC.md, Physics "
               "layer; the shipped per-condition Gait2392 models and inverse kinematics), ")
MASS_TEXT = ("divided by the subject's ramp/stair OpenSim model mass (one value per subject for every trial, "
             "dimitrov/PRE_SPEC.md, Data). ")
# (old, new, must_exist): replacements applied to summary.md after evaluate.write_summary
REPLACEMENTS = (
    ("# Camargo joint-moment experiment: evaluation summary",
     "# Dimitrov 2023 joint-moment experiment: evaluation summary", True),
    ("by evaluate.py", "by evaluate_dim.py (camargo/scripts/evaluate.py with the Dimitrov split module splits_dim)", True),
    ("physics layer with the measured, 6 Hz filtered right-foot wrench (PRE_SPEC A1 item 5), ", WRENCH_TEXT, True),
    ("divided by the OpenSim model mass. ", MASS_TEXT, True),
    ("pooled RMSE (patience 10, best epoch restored)", "pooled RMSE (patience 30, at most 600 epochs, MLP batch 512, best "
     "epoch restored; dimitrov/PRE_SPEC.md, Models and training, Amendment D4)", True),
    ("Pass rule of K3 (PRE_SPEC line 36) and K4 (line 38, 'by the same margin')",
     "Pass rule of K3 and K4 ('by the same margin'; dimitrov/PRE_SPEC.md, Gates and primary endpoint, with the kill "
     "criteria of Amendment D4: CI half-width above 0.15 -> inconclusive, K2 fail -> not interpretable as a shift test)",
     False),
    ("The pre-specified secondary subject split (5-fold leave-subjects-out within all conditions) was deferred by "
     "Amendment A3 item 2 before stage 1 and is not part of these results. ",
     "No secondary subject split is defined for this dataset (dimitrov/PRE_SPEC.md). ", True),
    ("run evaluate.py with", "run evaluate_dim.py with", False),
    ("(evaluate.py with --selection)", "(evaluate_dim.py with --selection)", False),
)
NOTE = ("\n## Note on rule references\n\nRules cited as 'Amendment Ax' or 'A1 item n' are those of camargo/PRE_SPEC.md; "
        "dimitrov/PRE_SPEC.md (written 2026-11-01T17:53Z) adopts them for this dataset and names its own deviations "
        "(20 Hz cutoff, shipped per-condition models, one model mass per subject, height proxy = hip-to-ankle distance "
        "/ 0.491, MLP/TCN patience 30 and 600 epochs at most, MLP batch 512 and one run per GCD (Amendment D4), "
        "validation subjects P03 and P08, no treadmill data). The height input is a proxy, not a measured stature. "
        "E, F and H fit every training row whatever the seed (kernel ridge: n_sub 50 000 exceeds the pool; gradient "
        "boosting: early stopping off, max_features 1.0, fewer rows than the 200 000-row binning subsample), so their "
        "'sd over seeds' is 0 by construction (float rounding at most), their stage-2 seeds are a determinism check "
        "and S7 does not apply to them. Kill criteria (Gates; Amendment D4): a K3/K4 CI half-width above 0.15 makes "
        "that gate inconclusive; a K2 fail makes K3/K4 not interpretable as a shift test; kernel-ridge validation R2 "
        "below 0.8 on knee or ankle marks the dataset underpowered (gates.json kill_criteria).\n")


def split_version(meta):
    v = str((meta.get("split_definition") or {}).get("version"))
    if v != SD.VERSION:
        raise ValueError(f"split_definition version {v!r}: evaluate_dim.py evaluates version {SD.VERSION!r} (splits_dim) only")
    return v


def groups_for(meta):
    split_version(meta)
    return {sp: tuple((n, m, c, None if labs is None else tuple(labs)) for n, m, c, labs in cells)
            for sp, cells in SD.condition_groups().items()}


EV.split_version = split_version
EV.groups_for = groups_for


class Data(EV.Data):
    def __init__(self, ds):
        super().__init__(ds)
        self.subject_names = [f"P{k:02d}" for k in self.subject_nums]
        if list(self.meta.get("labels", [])) != list(SD.LABEL_VOCAB):
            raise ValueError(f"{ds}: meta.labels {self.meta.get('labels')} differ from splits_dim.LABEL_VOCAB")


EV.Data = Data
_orig_load_run = EV.load_run


def load_run(path, data, blind=False):
    r = _orig_load_run(path, data, blind=blind)
    if r.status == "ok":
        rec = r.config.get("dataset_created") if isinstance(r.config, dict) else None
        if rec is None:
            r.status = "wrong_dataset"
            r.problems.append("config.json records no dataset_created; every run of this experiment records the "
                              "build stamp of its dataset (train.py / train_sklearn.py)")
    return r


EV.load_run = load_run


def _splits_text(data):
    return ("The splits are pre-specified (dimitrov/PRE_SPEC.md, Splits, split version 3, frozen 2026-11-01T17:53Z "
            "before any conversion): training uses the level-ground trials (walk, sidestep, sit-stand-walk and "
            "stand-to-walk labels) of P01, P02, P04, P05, P06, P07, P09 and P10; validation is the level-ground data "
            "of P03 and P08; the test conditions are the ramp trials (5 and 15 deg, ascent and descent, three speeds; "
            "primary) and the stair trials (ascent and descent; secondary) of all 10 subjects. ")


SELECTION_RULE_TEXT = (
    "Selection rule (camargo/PRE_SPEC.md Amendment A3 item 1, adopted by dimitrov/PRE_SPEC.md; tuning on in-distribution "
    "validation only): among the configs of the model's stage-1 grid, the one whose seed-0 run has the lowest validation "
    "pooled RMSE (validation subjects P03 and P08, level ground only). Seeds 1 and 2 are run for the selected "
    "configurations only (stage 2), and all seeds of the selected configuration are used, averaging per-subject MSE "
    "over seeds.\n")


def _tcn_text(agg):
    g = agg["G"].get("tcn") if "G" in agg else None
    if not g:
        return (f"its receptive field is 57 frames ({56 / RATE_HZ:.2f} s) with 3 levels and 121 frames "
                f"({120 / RATE_HZ:.2f} s) with 4 levels at {RATE_HZ:g} Hz")
    rf, span, win = g["receptive_field"], g["input_span"], g["window"]
    clip = f"; its receptive field of {rf} frames is limited by the window" if rf > win else ""
    return (f"the selected configuration {agg['G']['config_id']} uses {span} of the {win} window frames, "
            f"{(span - 1) / RATE_HZ:.2f} s from first to last frame at {RATE_HZ:g} Hz{clip}")


def _inputs_text(agg, data):
    meta = data.meta
    n_feat = len(meta.get("feature_names") or [])
    iset = meta.get("input_set") or {}
    dropped = list(iset.get("dropped") or [])
    wfm = meta.get("wrench_frame") or {}
    feat = (f"{n_feat} per-frame features: the {n_feat + len(dropped)} features of the Camargo layout (q, qd, qdd of "
            "the 18 non-constant coordinates plus the subject's model mass and a height proxy, the hip-to-ankle "
            "distance of the ramp model divided by 0.491; both constant per subject)")
    if dropped:
        feat += (f" without the {len(dropped)} laboratory-frame pelvis features {', '.join(dropped)} "
                 f"({iset.get('source', 'dimitrov/PRE_SPEC.md, Dataset')})")
    if wfm:
        frame = (f"; the wrench w and the map Bg are expressed in the {wfm.get('frame', 'pelvis heading')} frame "
                 f"({wfm.get('source', 'dimitrov/PRE_SPEC.md, Dataset')}), which rotates with the pelvis yaw, so the "
                 "same ground reaction is the same wrench whichever way the walkway is faced")
    else:
        frame = "; the wrench w and the map Bg are expressed in the laboratory (OpenSim ground) frame"
    return (f"Inputs: every model receives {feat}, standardised with training statistics; no condition label is "
            "given to any model. In addition, D receives tau0n and Bg (21 values, standardised with training "
            "statistics) as inputs; B and H map a predicted right-foot wrench through the physics layer "
            f"tau = tau0n + Bg w, and C uses tau0n and Bg in its penalty{frame}; the TCN (G) receives the same "
            f"features over a centred 201-frame window ({200 / RATE_HZ:.1f} s at {RATE_HZ:g} Hz) of the same trial "
            f"({_tcn_text(agg)}). ")


def krr_val_r2(agg, data):
    """Centred R2 per target of arm E (selected kernel-ridge config, seed-averaged MSE) on the usable validation
    frames: 1 - SSE / SST with SST about the validation mean of the joint.  Validation only (allowed in blind mode)."""
    if "E" not in agg:
        return dict(available=False, note="no selected E run")
    sse = agg["E"]["sse"]["val"].sum(axis=(0, 1, 2))
    y = data.sp["val"]["y"]
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    r2 = {t: float(1.0 - s / d) if d > 0 else float("nan") for t, s, d in zip(data.targets, sse, sst)}
    ka = [t for t in data.targets if "knee" in t or "ankle" in t]
    vals = [r2[t] for t in ka if EV._isfin(r2[t])]
    return dict(available=True, model="E", config_id=agg["E"]["config_id"], seeds=agg["E"]["seeds"], split="val",
                r2=r2, threshold=KILL_R2, joints_checked=ka,
                underpowered=(bool(any(v < KILL_R2 for v in vals)) if len(vals) == len(ka) and ka else None),
                definition="1 - SSE/SST per joint over the usable validation frames; SSE from the seed-averaged MSE of "
                           "the selected kernel-ridge config, SST about the validation mean of the joint",
                rule=f"dimitrov/PRE_SPEC.md Gates, kill criteria: kernel ridge R2 below {KILL_R2:g} on knee or ankle "
                     "(validation, in-distribution) -> dataset underpowered for this question (Amendment D4: either joint)")


def seed_invariance(agg):
    out = {}
    for m in SEED_INVARIANT:
        a = agg.get(m)
        if not a:
            continue
        diffs = {}
        for sp, v in a["per_seed"].items():
            diffs[sp] = float(max(v) - min(v)) if len(v) > 1 and all(EV._isfin(x) for x in v) else None
        out[m] = dict(seeds=a["seeds"], max_minus_min_rmse_per_split=diffs,
                      note="seed-invariant on this dataset: every training row is fitted whatever the seed (kernel ridge "
                           "n_sub 50 000 > pool; gradient boosting early_stopping off, max_features 1.0, below the "
                           "200 000-row binning subsample); 'sd over seeds' is 0 by construction (float rounding at "
                           "most), the stage-2 seeds are a determinism check and S7 does not apply")
    return out


def early_stop_report(runs, agg):
    """Network runs (A-D, G) whose stop_reason is 'max_epochs' (Amendment D4: counted and reported, not rerun)."""
    sel_names = {n for a in agg.values() for n in a.get("runs", [])}
    tot, capped, sel_capped = 0, [], []
    for r in runs:
        if not r.ok or r.model not in NETWORK_MODELS or not isinstance(r.metrics, dict):
            continue
        tot += 1
        if r.metrics.get("stop_reason") == "max_epochs":
            capped.append(r.name)
            if r.name in sel_names:
                sel_capped.append(r.name)
    return dict(network_runs=tot, ended_at_max_epochs=len(capped), runs=capped, selected_runs_capped=sel_capped,
                rule="Amendment D4: runs whose metrics.json stop_reason is 'max_epochs' are counted here; a capped "
                     "selected run is reported as a limitation of S1 and of that arm, not rerun")


_orig_gates = EV.gates


def gates(agg, data, n_boot, seed):
    G = _orig_gates(agg, data, n_boot, seed)
    k2_fail = (G.get("K2") or {}).get("pass") is False
    for k in ("K3", "K4"):
        g = G.get(k)
        if not isinstance(g, dict):
            continue
        hw = g.get("half_width")
        g["verdict_ratio_rule"] = g.get("verdict")
        g["pass_ratio_rule"] = g.get("pass")
        g["kill_inconclusive"] = bool(hw > KILL_HALF_WIDTH) if (hw is not None and EV._isfin(hw)) else None
        if g["kill_inconclusive"]:
            g["verdict"] = (f"inconclusive (95 % CI half-width {hw:.3f} > {KILL_HALF_WIDTH:.2f}, dimitrov/PRE_SPEC.md "
                            f"Gates kill criterion); ratio rule: {g['verdict_ratio_rule']}")
            g["pass"] = None
        if k2_fail:
            g["k2_qualifier"] = "K2 failed: not interpretable as a shift test (dimitrov/PRE_SPEC.md, Gates)"
            g["verdict"] = "not interpretable as a shift test (K2 fail, PRE_SPEC Gates); " + g["verdict"]
    k4 = G.get("K4")
    if isinstance(k4, dict) and isinstance(k4.get("definition"), str):
        k4["definition"] = k4["definition"].replace("PRE_SPEC line 38",
                                                    "dimitrov/PRE_SPEC.md, Gates and primary endpoint, K4")
    G["kill_criteria"] = dict(
        ci_half_width_threshold=KILL_HALF_WIDTH, k2_fail=k2_fail, krr_r2=krr_val_r2(agg, data),
        rule=(f"dimitrov/PRE_SPEC.md Gates, kill criteria (Amendment D4): 95 % CI half-width of K3 or K4 above "
              f"{KILL_HALF_WIDTH:.2f} -> that gate is inconclusive (pass null, ratio-rule verdict kept alongside); K2 fail "
              f"-> K3/K4 not interpretable as a shift test; kernel ridge validation R2 below {KILL_R2:g} on knee or ankle "
              "-> dataset underpowered"))
    G["seed_invariance"] = seed_invariance(agg)
    return G


EV.gates = gates
EV._splits_text = _splits_text
EV.SELECTION_RULE_TEXT = SELECTION_RULE_TEXT
EV._tcn_text = _tcn_text
EV._inputs_text = _inputs_text
_orig_write_summary = EV.write_summary


def write_summary(path, data, *args, **kwargs):
    _orig_write_summary(path, data, *args, **kwargs)
    runs = args[0] if args else kwargs.get("runs", [])
    agg = args[3] if len(args) > 3 else kwargs.get("agg", {})
    G = args[5] if len(args) > 5 else kwargs.get("G")
    with open(path) as fh:
        text = fh.read()
    nsub = len(data.subject_names)
    g = (agg.get("G") or {}).get("tcn") if isinstance(agg, dict) else None
    if g:
        old_g = f"({(g['input_span'] - 1) / 200.0:.2f} s from first to last frame)."
        new_g = f"({(g['input_span'] - 1) / RATE_HZ:.2f} s from first to last frame at {RATE_HZ:g} Hz)."
        if old_g in text:
            text = text.replace(old_g, new_g)
        else:
            print("WARNING: summary.md: the selected-G span sentence was not found; not corrected to 100 Hz")
    extra = []
    if isinstance(agg, dict):
        es = early_stop_report(runs, agg)
        extra.append(f"Early stopping: {es['ended_at_max_epochs']} of {es['network_runs']} usable network runs (A-D, G) "
                     f"ended at the 600-epoch cap (stop_reason max_epochs)"
                     + (f": {', '.join(es['runs'])}" if es['runs'] else "")
                     + (f"; among the selected runs: {', '.join(es['selected_runs_capped'])}" if es['selected_runs_capped']
                        else "; none of the selected runs") + " (Amendment D4: reported, not rerun).")
        r2 = krr_val_r2(agg, data)
        if r2.get("available"):
            extra.append("Kernel ridge (E, %s) validation R2 per joint: %s; underpowered (knee or ankle below %.1f): %s."
                         % (r2["config_id"], ", ".join(f"{t} {v:.3f}" for t, v in r2["r2"].items()), KILL_R2,
                            r2["underpowered"]))
        if isinstance(G, dict):
            G["early_stopping"] = es
            if "kill_criteria" not in G:
                G["kill_criteria"] = dict(blinded=True, krr_r2=r2, ci_half_width_threshold=KILL_HALF_WIDTH,
                                          note="blind stage-1 run: the validation-only kill criterion (kernel ridge R2) "
                                               "only; the CI half-width rule is applied in the final evaluation")
            if "seed_invariance" not in G:
                G["seed_invariance"] = seed_invariance(agg)
    old = f"Data: Camargo et al. 2021, 22 healthy adults; this dataset build holds {nsub} of them. "
    if old in text:
        text = text.replace(old, DATA_TEXT.format(nsub=nsub))
    else:
        print("WARNING: summary.md: the Camargo data sentence was not found; not replaced")
    for o, n, must in REPLACEMENTS:
        if o in text:
            text = text.replace(o, n)
        elif must:
            print(f"WARNING: summary.md: expected text not found, not replaced: {o[:60]!r}")
    left = sorted(set(re.findall(r"\bAB\d\d\b|Camargo et al|22 healthy|6 Hz|SubjectInfo|treadmill", text)))
    if left:
        print(f"WARNING: summary.md still mentions {left}")
    text = text.rstrip("\n") + "\n" + NOTE + "".join(f"\n{e}\n" for e in extra)
    EV.check_wording(text)
    with open(path, "w") as fh:
        fh.write(text)


EV.write_summary = write_summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rc = EV.main(argv)
    out = None
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            out = argv[i + 1]
        elif a.startswith("--out="):
            out = a.split("=", 1)[1]
    gj = os.path.join(out, "gates.json") if out else None
    if rc == 0 and gj and os.path.exists(gj):
        with open(gj) as fh:
            G = json.load(fh)
        G["evaluator"] = "evaluate_dim.py (camargo/scripts/evaluate.py with splits_dim version %s)" % SD.VERSION
        if isinstance(G.get("note"), str):
            G["note"] = G["note"].replace("run evaluate.py with", "run evaluate_dim.py with")
        with open(gj, "w") as fh:
            json.dump(G, fh, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
