#!/usr/bin/env python3
"""finish_dim_dataset.py - the training dataset of the Dimitrov 2023 experiment (dimitrov/PRE_SPEC.md "Dataset").

    python3 -I -B finish_dim_dataset.py --src dimitrov_data/dataset_v1 --out dimitrov_data/dataset_final \
        --created ISO [--overwrite] [--no-expected]

Does for this dataset what camargo/scripts/make_dataset_a7.py did for Camargo (Amendments A8 and A9), with
its helpers (write_columns, write_heading_frame, norm_stats) and the same checks, from a build_dim.py
dataset_v1 whose split is already version "3":
  - X.npy: the 48-feature input set, the source X without the 8 laboratory-frame pelvis features
    q_pelvis_tx, q_pelvis_ty, q_pelvis_tz, q_pelvis_rotation, qd_pelvis_tx, qd_pelvis_tz, qdd_pelvis_tx,
    qdd_pelvis_tz (written and verified column by column);
  - Bg.npy, w_bw.npy: written anew in the pelvis-heading frame (psi = q_pelvis_rotation of the source X);
    refused unless the identity Y = tau0n + Bg_h w_h holds within the source tolerance and the pelvis
    velocity of the level-ground 'walk' frames (train and val, > 0.5 m/s) points forward in that frame;
  - Y.npy, tau0n.npy: copies (the dataset is small; links would not survive the upload);
  - frames.npz: the source arrays, the split recomputed trial by trial with splits_dim.assign_split and
    required to equal the source split; trials.csv: the source rows, trial_split test_cond for ramp and
    stair trials and train_cond otherwise;
  - meta.json: norm (mean, population std, floor 1e-6) over the training rows (split 0, valid, finite Y) of
    the kept columns; counts; input_set; wrench_frame; split_definition version "3"; source.derived_from.
Refuses to write unless every level-ground frame has code 0, 1 or -1 (1 exactly for P03 and P08), every
ramp frame 2 or -1 with a ramp label, every stair frame 3 or -1 with a stair label, no 'idle' frame is
kept, and the usable frames per mode and condition equal EXPECTED (notes/G6_conversion.md; --no-expected
reports instead of refusing).  Exit 0 only when the dataset was written.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, "..", "..", "camargo", "scripts"))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import splits_dim as SD  # noqa: E402
import make_dataset_a7 as A7  # noqa: E402

SCHEMA, STD_FLOOR, ARRAY_FILES, CHUNK = A7.SCHEMA, A7.STD_FLOOR, A7.ARRAY_FILES, A7.CHUNK
SPLIT_ORDER = (SD.SPLIT_TRAIN, SD.SPLIT_VAL, SD.SPLIT_TEST_PRIMARY, SD.SPLIT_TEST_SECONDARY, SD.SPLIT_EXCLUDED)
DROP = ("q_pelvis_tx", "q_pelvis_ty", "q_pelvis_tz", "q_pelvis_rotation",
        "qd_pelvis_tx", "qd_pelvis_tz", "qdd_pelvis_tx", "qdd_pelvis_tz")
HEADING_FEATURES = ("q_pelvis_rotation", "qd_pelvis_tx", "qd_pelvis_tz")
# dimitrov/notes/G6_conversion.md: valid frames per mode and condition of the 776 converted trials.  The
# usable frames (valid and finite Y) must equal them: every valid frame has a finite target by construction.
EXPECTED = {
    "usable_by_mode": {"levelground": 21464, "ramp": 15391 + 16773, "stair": 22048},
    "usable_by_ramp_incline": {"5": 15391, "15": 16773},
    "n_trials": 776,
    "n_usable": 75676,
    "usable_by_split": {"excluded": 0},
}
WALK_ROWS_NOTE = "level-ground 'walk', train and val, horizontal speed > 0.5 m/s"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Derive the Dimitrov training dataset (48 features, heading frame)")
    ap.add_argument("--src", required=True, help="build_dim.py dataset_v1 directory")
    ap.add_argument("--out", required=True, help="output directory (must not exist unless --overwrite)")
    ap.add_argument("--created", required=True, help="ISO time stored in meta.json")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-expected", action="store_true",
                    help="report instead of refusing when the counts differ from EXPECTED (G6)")
    a = ap.parse_args(argv)
    tic = time.perf_counter()
    src = os.path.abspath(a.src.rstrip("/"))
    out = os.path.abspath(a.out.rstrip("/"))
    partial = out + ".partial"
    try:
        datetime.fromisoformat(a.created.replace("Z", "+00:00"))
    except ValueError:
        print(f"WARNING: --created {a.created!r} is not an ISO 8601 time; stored verbatim")
    if os.path.realpath(src) == os.path.realpath(out):
        print("ERROR: --src and --out are the same directory")
        return 2
    if os.path.exists(out) and os.listdir(out) and not a.overwrite:
        print(f"ERROR: {out} exists and is not empty (use --overwrite)")
        return 2
    for f in ARRAY_FILES + ("frames.npz", "trials.csv", "meta.json"):
        if not os.path.exists(os.path.join(src, f)):
            print(f"ERROR: {src} lacks {f}")
            return 2
    with open(os.path.join(src, "meta.json")) as fh:
        meta = json.load(fh)
    if meta.get("schema_version") != SCHEMA:
        print(f"ERROR: {src}: schema_version {meta.get('schema_version')!r}, expected {SCHEMA!r}")
        return 2
    sdef = meta.get("split_definition") or {}
    src_version = str(sdef.get("version"))
    if src_version != SD.VERSION:
        print(f"ERROR: {src}: split_definition version {src_version!r}, expected {SD.VERSION!r} (build_dim.py)")
        return 2
    if sdef != SD.split_definition():
        print("ERROR: the source split_definition differs from splits_dim.split_definition()")
        return 2
    print(f"source {src} (created {meta.get('created')}, split version {src_version}, builder "
          f"{(meta.get('source') or {}).get('builder')})")
    fnames_src = list(meta["feature_names"])
    missing = [d for d in DROP + HEADING_FEATURES if d not in fnames_src]
    if missing or len(fnames_src) != 56:
        print(f"ERROR: source feature_names ({len(fnames_src)}) lack {missing}")
        return 2
    keep = [i for i, n in enumerate(fnames_src) if n not in DROP]
    fnames = [fnames_src[i] for i in keep]
    iq, ivx, ivz = (fnames_src.index(n) for n in HEADING_FEATURES)
    print(f"input set: {len(keep)} of {len(fnames_src)} features kept; dropped {list(DROP)}")

    with np.load(os.path.join(src, "frames.npz"), allow_pickle=False) as z:
        frames = {k: np.asarray(z[k]) for k in z.files}
    for k in ("valid", "stance", "subj", "mode", "cond", "label_id", "trial_id", "split"):
        if k not in frames:
            print(f"ERROR: frames.npz lacks {k!r}")
            return 2
    N = frames["split"].shape[0]
    header, rows = A7.read_trials(os.path.join(src, "trials.csv"))
    col = {c: i for i, c in enumerate(header)}
    for c in ("trial_id", "subject", "mode", "trial", "incline_deg", "stair_in", "n_frames", "start_row",
              "trial_split"):
        if c not in col:
            print(f"ERROR: trials.csv lacks column {c!r}")
            return 2
    if list(meta["labels"]) != list(SD.LABEL_VOCAB):
        print(f"ERROR: meta.labels {meta['labels']} differ from splits_dim.LABEL_VOCAB")
        return 2
    labels = np.array(list(meta["labels"]) + [""])          # label_id -1 -> ''
    label_id = frames["label_id"].astype(np.int64)
    if label_id.min() < -1 or label_id.max() >= len(meta["labels"]):
        print("ERROR: label_id outside the meta.labels range")
        return 2
    lab = labels[label_id]
    split_src = frames["split"].astype(np.int8)
    valid = frames["valid"].astype(bool)
    mode = frames["mode"].astype(np.int64)
    subj = frames["subj"].astype(np.int64)
    cond = frames["cond"].astype(np.float64)

    # ---- the split, recomputed trial by trial, must be the source split
    split = np.full(N, SD.SPLIT_EXCLUDED, dtype=np.int8)
    covered = np.zeros(N, dtype=bool)
    problems, new_rows = [], []
    for r in rows:
        tid, st, n = int(r[col["trial_id"]]), int(r[col["start_row"]]), int(r[col["n_frames"]])
        m = r[col["mode"]]
        inc, sti = A7._as_float(r[col["incline_deg"]]), A7._as_float(r[col["stair_in"]])
        try:
            sp = SD.assign_split(r[col["subject"]], m, inc, sti, lab[st:st + n])
            test = SD.is_test_trial(m, inc, sti)
        except ValueError as e:
            problems.append(f"trial {tid} ({r[col['subject']]} {m} {r[col['trial']]}): {e}")
            continue
        if (frames["trial_id"][st:st + n] != tid).any() or covered[st:st + n].any():
            problems.append(f"trial {tid}: rows {st}..{st + n} do not belong to it alone")
            continue
        if (mode[st:st + n] != SD.MODE_CODES[m]).any() or (subj[st:st + n] != SD.subject_num(r[col["subject"]])).any():
            problems.append(f"trial {tid}: frames.npz mode/subj disagree with trials.csv")
            continue
        split[st:st + n] = sp
        covered[st:st + n] = True
        nr = list(r)
        nr[col["trial_split"]] = "test_cond" if test else "train_cond"
        new_rows.append(nr)
    if not covered.all():
        problems.append(f"{int((~covered).sum())} frames belong to no trial")
    if problems:
        for p in problems[:20]:
            print(f"ERROR: {p}")
        print(f"{len(problems)} problems; nothing written")
        return 2
    if not np.array_equal(split, split_src):
        print(f"ERROR: the recomputed split differs from the source split on {int((split != split_src).sum())} frames")
        return 2

    # ---- checks
    Y = np.load(os.path.join(src, "Y.npy"), mmap_mode="r")
    finite = np.zeros(N, dtype=bool)
    for a0 in range(0, N, CHUNK):
        finite[a0:a0 + CHUNK] = np.isfinite(Y[a0:a0 + CHUNK]).all(axis=1)
    usable = valid & finite
    lvl = mode == SD.MODE_CODES["levelground"]
    is_ramp, is_stair = mode == SD.MODE_CODES["ramp"], mode == SD.MODE_CODES["stair"]
    val_subj = np.isin(subj, list(SD.VAL_SUBJECTS))
    errs = []
    if (mode == SD.MODE_CODES["treadmill"]).any():
        errs.append("a frame has the treadmill mode code")
    if not np.isin(split[lvl], [SD.SPLIT_TRAIN, SD.SPLIT_VAL, SD.SPLIT_EXCLUDED]).all():
        errs.append("a level-ground frame has a test code")
    if (split[lvl & val_subj] == SD.SPLIT_TRAIN).any() or (split[lvl & ~val_subj] == SD.SPLIT_VAL).any():
        errs.append("a validation subject's level frame has code 0, or another subject's level frame code 1")
    if not np.isin(split[is_ramp], [SD.SPLIT_TEST_PRIMARY, SD.SPLIT_EXCLUDED]).all():
        errs.append("a ramp frame has a code other than 2 or -1")
    if not np.isin(split[is_stair], [SD.SPLIT_TEST_SECONDARY, SD.SPLIT_EXCLUDED]).all():
        errs.append("a stair frame has a code other than 3 or -1")
    if ((split == SD.SPLIT_TEST_PRIMARY) & ~np.isin(lab, SD.PRIMARY_TEST_LABELS)).any() or \
            ((split == SD.SPLIT_TEST_SECONDARY) & ~np.isin(lab, SD.SECONDARY_TEST_LABELS)).any():
        errs.append("a test frame carries a label outside the ramp/stair labels")
    if (split[np.isin(lab, SD.EXCLUDED_LABELS)] != SD.SPLIT_EXCLUDED).any():
        errs.append("an 'idle' frame is not excluded")
    if (usable & (split >= 0) & (lab == "")).any():
        errs.append("a usable kept frame has no label")
    if int((valid & ~finite).sum()):
        print(f"WARNING: {int((valid & ~finite).sum())} valid frames have a non-finite target")

    # ---- counts
    names = {c: SD.SPLIT_NAMES[c] for c in SPLIT_ORDER}
    usable_by_split = {names[c]: int((usable & (split == c)).sum()) for c in SPLIT_ORDER}
    valid_by_split = {names[c]: int((valid & (split == c)).sum()) for c in SPLIT_ORDER}
    usable_by_split_mode = {names[c]: {m: int((usable & (split == c) & (mode == SD.MODE_CODES[m])).sum())
                                       for m in SD.MODES} for c in SPLIT_ORDER}
    valid_by_split_mode = {names[c]: {m: int((valid & (split == c) & (mode == SD.MODE_CODES[m])).sum())
                                      for m in SD.MODES} for c in SPLIT_ORDER}
    subj_list = list(meta["subjects"])
    usable_by_subject, valid_by_subject = {}, {}
    for s in subj_list:
        sm = subj == SD.subject_num(s)
        usable_by_subject[s] = {names[c]: int((usable & sm & (split == c)).sum()) for c in SPLIT_ORDER}
        valid_by_subject[s] = {names[c]: int((valid & sm & (split == c)).sum()) for c in SPLIT_ORDER}
    groups = SD.condition_groups()
    cells = {}
    for sp in ("val", "test_primary", "test_secondary"):
        code = SD.SPLIT_CODES[sp]
        for name, mcode, cv, labs in groups[sp]:
            m = usable & (split == code) & (mode == mcode) & np.isin(lab, labs)
            if cv is not None:
                m &= np.abs(cond - cv) <= SD.COND_TOL
            cells[name] = dict(split=sp, mode=SD.MODES[mcode], cond=cv, labels=list(labs),
                               usable=int(m.sum()), usable_val_subjects=int((m & val_subj).sum()),
                               subjects=int(np.unique(subj[m]).size))
    lg_walk_val = int((usable & (split == SD.SPLIT_VAL) & lvl & (lab == "walk")).sum())
    usable_by_mode = {m: int((usable & (mode == SD.MODE_CODES[m])).sum()) for m in SD.MODES if m != "treadmill"}
    usable_by_inc = {f"{inc:g}": int((usable & is_ramp & (np.abs(cond - inc) <= SD.COND_TOL)).sum())
                     for inc in SD.ALL_RAMP_INCLINES}
    got = {"usable_by_mode": usable_by_mode, "usable_by_ramp_incline": usable_by_inc, "n_trials": len(rows),
           "n_usable": int(usable.sum()), "usable_by_split": {"excluded": usable_by_split["excluded"]}}
    mism = []
    for k, exp in EXPECTED.items():
        if isinstance(exp, dict):
            for kk, vv in exp.items():
                if got[k].get(kk) != vv:
                    mism.append(f"{k}[{kk}] = {got[k].get(kk)} (G6: {vv})")
        elif got[k] != exp:
            mism.append(f"{k} = {got[k]} (G6: {exp})")
    if sum(usable_by_split.values()) != int(usable.sum()):
        mism.append("usable counts do not sum to the usable frames")
    if sum(c["usable"] for c in cells.values() if c["split"] != "val") != \
            usable_by_split["test_primary"] + usable_by_split["test_secondary"]:
        mism.append("the test cells do not cover every test frame")
    if sum(c["usable"] for c in cells.values() if c["split"] == "val") != usable_by_split["val"]:
        mism.append("the validation cells do not cover every validation frame")
    if mism:
        for mmsg in mism:
            print(("WARNING: " if a.no_expected else "ERROR: ") + "(counts) " + mmsg)
        if not a.no_expected:
            errs.append(f"{len(mism)} count(s) differ from G6 / do not add up")
    print("usable by split: " + ", ".join(f"{k} {v}" for k, v in usable_by_split.items()))
    print("usable by mode: " + ", ".join(f"{k} {v}" for k, v in usable_by_mode.items())
          + "; ramp by incline: " + ", ".join(f"{k} deg {v}" for k, v in usable_by_inc.items()))
    for s in subj_list:
        print(f"  {s}: " + ", ".join(f"{k} {v}" for k, v in usable_by_subject[s].items() if v))
    for name, c in cells.items():
        print(f"  {name:22s} usable {c['usable']:6d}  val subjects {c['usable_val_subjects']:5d}  subjects {c['subjects']}")
    print(f"level-ground 'walk' usable frames of the validation subjects: {lg_walk_val}")
    if errs:
        for e in errs:
            print(f"ERROR: {e}")
        print("nothing written")
        return 2

    # ---- normalisation over the training rows, kept columns
    X = np.load(os.path.join(src, "X.npy"), mmap_mode="r")
    if X.shape != (N, len(fnames_src)) or X.dtype != np.float32:
        print(f"ERROR: X.npy {X.shape} {X.dtype}: expected ({N}, {len(fnames_src)}) float32")
        return 2
    nm = (split == SD.SPLIT_TRAIN) & usable
    n_norm, mean, raw_std = A7.norm_stats(X, nm)
    mean, raw_std = mean[keep], raw_std[keep]
    std = np.maximum(raw_std, STD_FLOOR)
    floored = [fnames[i] for i in np.flatnonzero(~(raw_std > STD_FLOOR))]
    if floored:
        print(f"WARNING: norm std at the floor for {floored}")
    old = meta["norm"]
    dmean = float(np.max(np.abs(mean - np.asarray(old["mean"])[keep])))
    rstd = float(np.max(np.asarray(old["std"])[keep] / std))
    print(f"norm over {n_norm} training rows: max |mean - v1 mean| {dmean:.4g}; max v1 std / std {rstd:.4g} "
          "(the v1 build normalised over the same rows, so both should be about 0 and 1)")

    # ---- write
    if os.path.exists(partial):
        shutil.rmtree(partial)
    os.makedirs(partial)
    frames_out = dict(frames)
    frames_out["split"] = split
    np.savez(os.path.join(partial, "frames.npz"), **frames_out)
    with open(os.path.join(partial, "trials.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(new_rows)
    A7.write_columns(X, keep, os.path.join(partial, "X.npy"))
    print(f"wrote X.npy: {len(keep)} kept columns, verified against the source")
    for f in ("Y.npy", "tau0n.npy"):
        shutil.copyfile(os.path.join(src, f), os.path.join(partial, f))
    walk_rows = usable & lvl & (lab == "walk") & np.isin(split, [SD.SPLIT_TRAIN, SD.SPLIT_VAL])
    stance_rows = walk_rows & frames["stance"].astype(bool)
    tol = float(meta.get("identity_tolerance", 1e-4))
    try:
        wf = A7.write_heading_frame(src, partial, X, iq, ivx, ivz, usable, walk_rows, stance_rows, tol)
    except RuntimeError as e:
        print(f"ERROR: wrench frame: {e}")
        shutil.rmtree(partial)
        print("nothing written")
        return 2
    print(f"wrote Bg.npy and w_bw.npy in the pelvis-heading frame: identity max |Y - tau0n - Bg_h w_h| "
          f"{wf['identity_max_abs_diff']:.3e} (source frame {wf['identity_max_abs_diff_source']:.3e}, tolerance "
          f"{tol:g}); max |Bg_h w_h - Bg w| before rounding {wf['invariance_max_abs_diff']:.3e}; walking direction "
          f"forward on {wf['walking_direction']['fraction_forward']:.4f} of {wf['walking_direction']['frames']} "
          f"level-ground walk frames; non-finite rows {wf['nonfinite_rows']} (source {wf['nonfinite_rows_source']})")
    for h in ("N", "S"):
        c = wf["level_walk_stance_mean"].get(h)
        if c:
            print(f"  level walk stance, heading {h} (n {c['n']}): mean wrench source frame "
                  f"{np.array2string(np.asarray(c['source']), precision=3, suppress_small=True)}, heading frame "
                  f"{np.array2string(np.asarray(c['heading']), precision=3, suppress_small=True)}")
    del X
    counts = dict(
        n_trials=len(rows), n_frames=int(N), n_valid=int(valid.sum()), n_usable=int(usable.sum()),
        n_finite_Y=int(finite.sum()), n_norm_frames=int(n_norm),
        trials_by_mode={m: int(sum(1 for r in rows if r[col["mode"]] == m)) for m in SD.MODES},
        valid_by_split=valid_by_split, valid_by_split_mode=valid_by_split_mode,
        valid_by_subject=valid_by_subject, usable_by_split=usable_by_split,
        usable_by_split_mode=usable_by_split_mode, usable_by_subject=usable_by_subject,
        usable_by_condition=cells, usable_by_ramp_incline=usable_by_inc,
        val_subjects_levelground_walk_usable=lg_walk_val, expected=EXPECTED, expected_source="dimitrov/notes/G6_conversion.md",
        note="valid = frames with valid == True; usable = valid and all three Y finite")
    meta2 = dict(meta)
    # camargo/PRE_SPEC.md A9 correction item 6: the top-level identity residual is the one of the arrays written here
    meta2["identity_max_abs_diff"] = wf["identity_max_abs_diff"]
    meta2["identity_max_abs_diff_source_frame"] = meta.get("identity_max_abs_diff")   # laboratory frame, source build
    meta2["created"] = a.created
    meta2["split_definition"] = SD.split_definition()
    meta2["norm"] = dict(mean=[float(x) for x in mean], std=[float(x) for x in std], n_frames=int(n_norm),
                         definition="mean and population std (ddof 0) of X over frames with split == 0, "
                                    f"valid and finite Y; std floored at {STD_FLOOR:g}",
                         std_floored=list(floored))
    meta2["counts"] = counts
    meta2["feature_names"] = fnames
    meta2["files"] = dict(meta.get("files", {}), X=f"(N,{len(keep)}) float32",
                          Bg="(N,3,6) float32, pelvis-heading frame (Bg_h = B_h g)",
                          w_bw="(N,6) float32, pelvis-heading frame")
    meta2["input_set"] = dict(n_features=len(keep), dropped=list(DROP), kept=fnames,
                              source="dimitrov/PRE_SPEC.md (Dataset), after camargo/PRE_SPEC.md Amendment A8 item 2",
                              note="X.npy holds the kept columns of the source X in the source order; "
                                   "feature_coords lists the coordinates of the source X; Y and tau0n are the "
                                   "source arrays; mass is the subject's ramp/stair model mass and height the "
                                   "hip-to-ankle proxy (dimitrov/PRE_SPEC.md Data)")
    meta2["wrench_frame"] = dict(
        frame="pelvis heading", source="dimitrov/PRE_SPEC.md (Dataset), after camargo/PRE_SPEC.md Amendment A9 item 2",
        psi="q_pelvis_rotation of the source X (column %d), approximately the pelvis yaw about the vertical ground axis Y "
            "(the innermost of the body-fixed Z-X-Y Euler angles pelvis_tilt, pelvis_list, pelvis_rotation)" % iq,
        definition="R(psi) = [[cos psi, 0, sin psi], [0, 1, 0], [-sin psi, 0, cos psi]]; w_h = blockdiag(R, R)^T w "
                   "(force and moment rotated), Bg_h = Bg blockdiag(R, R); tau0n + Bg_h w_h = tau0n + Bg w. Axes of "
                   "the frame: approximately the pelvis forward direction projected on the horizontal plane, vertical, "
                   "pelvis right",
        checks=wf)
    meta2["source"] = dict(meta.get("source", {}), derived_from=src, derived_from_created=meta.get("created"),
                           derived_from_split_version=src_version, builder="finish_dim_dataset.py",
                           builder_helpers="camargo/scripts/make_dataset_a7.py (write_columns, write_heading_frame, norm_stats)",
                           arrays="X.npy rebuilt with the kept columns of the source X; Y, tau0n copied; Bg.npy and "
                                  "w_bw.npy written anew in the pelvis-heading frame from the source Bg, w_bw and "
                                  "q_pelvis_rotation",
                           frames_npz="source arrays; the split recomputed with splits_dim and equal to the source",
                           trials_csv="source rows with trial_split recomputed")
    meta2["n_warnings"] = len(floored)
    with open(os.path.join(partial, "meta.json"), "w") as fh:
        json.dump(meta2, fh, indent=1)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.rename(partial, out)
    for f in ARRAY_FILES:
        if not os.path.exists(os.path.join(out, f)):
            print(f"ERROR: {os.path.join(out, f)} missing after the write")
            return 2
    print(f"wrote {out} in {time.perf_counter() - tic:.1f} s (created {a.created})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
