#!/usr/bin/env python3
"""Derive dataset_a7 (split version 2, PRE_SPEC.md Amendment A7 items 2 and 3) from dataset_v1.

    python -I make_dataset_a7.py --src DIR_v1 --out DIR_a7 --created ISO [--overwrite] [--copy-arrays]
                                 [--no-expected] [--drop-features NAME,NAME,...] [--wrench-frame ground|heading]

Writes OUT/frames.npz (the version-2 split array of splits_a7.assign_split; every other array is the
source's), OUT/trials.csv (identical except trial_split: test_cond for ramp and stair trials),
OUT/meta.json (the source's meta with split_definition version 2, its own created time,
source.derived_from, counts and norm recomputed over the version-2 training rows with the unchanged
definition: mean and population std of X over split 0, valid, finite Y, floor 1e-6) and relative
symbolic links X.npy, Y.npy, tau0n.npy, Bg.npy, w_bw.npy -> ../<src dir name>/<file> (--copy-arrays
copies the files instead).  With --drop-features (PRE_SPEC.md Amendment A8 items 2-3) X.npy is instead
written anew with the kept columns of the source X in the source order (float32, verified column by
column against the source), feature_names, files.X and norm describe the kept columns, and
meta.input_set records the dropped names.  With --wrench-frame heading (PRE_SPEC.md Amendment A9 item 2) Bg.npy
and w_bw.npy are written anew in the pelvis-heading frame: with psi = q_pelvis_rotation of the source X and
R(psi) = [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]] (right-handed rotation about the vertical ground axis),
w_h = blockdiag(R, R)^T w and Bg_h = Bg blockdiag(R, R), so that tau0n + Bg_h w_h = tau0n + Bg w frame for
frame; the builder refuses unless the non-finite rows of w_h are those of w, max |Y - tau0n - Bg_h w_h| over
the usable frames is within the source's identity_tolerance, and the pelvis velocity of the level-ground
'walk' frames (train and val, horizontal speed > 0.5 m/s) projects positively on the frame's forward axis
(cos psi, -sin psi) for at least 99 % of them (the sign convention); meta.wrench_frame records the
definition and the check values.  Refuses to write unless (i) the version-2 codes equal the version-1 codes
on every treadmill and level-ground frame, (ii) the version-1 test frames map as A7 item 2(b) says
(A7 correction of 2026-10-22): the 18 deg ramp frames of code 2 keep code 2, the 7 in stair frames of
code 2 have code 3 and every frame of code 3 (the transition labels) has code -1, (iii) every ramp and
stair frame is 2, 3 or -1 and every
treadmill and level-ground frame 0, 1 or -1, (iv) no usable frame of a ramp trial has code 3 and none
of a stair trial code 2, (v) the usable counts per split and per condition cell equal A7 item 2(e)
(EXPECTED below; --no-expected reports instead of refusing).  Exit 0 only when the dataset was written.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402

import splits as S1  # noqa: E402
import splits_a7 as S2  # noqa: E402

SCHEMA = "dataset_v1"
STD_FLOOR = 1e-6
ARRAY_FILES = ("X.npy", "Y.npy", "tau0n.npy", "Bg.npy", "w_bw.npy")
CHUNK = 1 << 20
SPLIT_ORDER = (S1.SPLIT_TRAIN, S1.SPLIT_VAL, S1.SPLIT_TEST_PRIMARY, S1.SPLIT_TEST_SECONDARY,
               S1.SPLIT_EXCLUDED)
# PRE_SPEC.md A7 item 2(e): usable frames (valid, finite Y) per split and per condition cell
EXPECTED = {
    "usable_by_split": {"train": 4721249, "val": 1004739, "test_primary": 912211,
                        "test_secondary": 472312, "excluded": 1420765},
    "train_by_mode": {"treadmill": 3684336, "levelground": 1036913},
    "val_by_mode": {"treadmill": 796642, "levelground": 208097},
    "cells": {
        "ramp 5.2 deg ascent": 75216, "ramp 5.2 deg descent": 77427,
        "ramp 7.795 deg ascent": 74036, "ramp 7.795 deg descent": 74972,
        "ramp 9.207 deg ascent": 73110, "ramp 9.207 deg descent": 74745,
        "ramp 10.989 deg ascent": 72967, "ramp 10.989 deg descent": 73379,
        "ramp 12.416 deg ascent": 74834, "ramp 12.416 deg descent": 75780,
        "ramp 18 deg ascent": 82774, "ramp 18 deg descent": 82971,
        "stair 4 in ascent": 59662, "stair 4 in descent": 53950,
        "stair 5 in ascent": 62248, "stair 5 in descent": 56593,
        "stair 6 in ascent": 62652, "stair 6 in descent": 56204,
        "stair 7 in ascent": 63437, "stair 7 in descent": 57566,
    },
    "val_subjects_levelground_walk": 61768,
}


def _as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def read_trials(path):
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        rows = [r for r in rd]
    return header, rows


def norm_stats(X, mask):
    """Mean and population std (ddof 0) of X[mask] in float64, two passes over chunks of rows."""
    n = int(mask.sum())
    d = X.shape[1]
    s = np.zeros(d)
    for a in range(0, X.shape[0], CHUNK):
        m = mask[a:a + CHUNK]
        if m.any():
            s += np.asarray(X[a:a + CHUNK][m], dtype=np.float64).sum(axis=0)
    mean = s / n
    m2 = np.zeros(d)
    for a in range(0, X.shape[0], CHUNK):
        m = mask[a:a + CHUNK]
        if m.any():
            m2 += ((np.asarray(X[a:a + CHUNK][m], dtype=np.float64) - mean) ** 2).sum(axis=0)
    return n, mean, np.sqrt(m2 / n)


def write_columns(X, keep, dst, chunk=1 << 20):
    """Write X[:, keep] to dst as a float32 .npy file in row chunks, then verify it against the source."""
    N = int(X.shape[0])
    keep = np.asarray(keep, dtype=np.int64)
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float32, shape=(N, int(keep.size)))
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        out[i:j] = np.asarray(X[i:j])[:, keep]
    out.flush()
    del out
    chk = np.load(dst, mmap_mode="r")
    if chk.shape != (N, int(keep.size)) or chk.dtype != np.float32:
        raise RuntimeError(f"{dst}: shape {chk.shape} dtype {chk.dtype}")
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        if not np.array_equal(np.asarray(chk[i:j]), np.asarray(X[i:j])[:, keep], equal_nan=True):
            raise RuntimeError(f"{dst}: rows {i}-{j} differ from the source columns")
    del chk


def rot_y(psi):
    """(n,3,3) right-handed rotation matrices about the vertical ground axis Y by psi (float64)."""
    c, s = np.cos(psi), np.sin(psi)
    z, o = np.zeros_like(c), np.ones_like(c)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def write_heading_frame(src, dst_dir, X, iq, ivx, ivz, usable, walk_rows, stance_rows, tol, chunk=1 << 20):
    """Write dst_dir/Bg.npy and dst_dir/w_bw.npy in the pelvis-heading frame (PRE_SPEC.md Amendment A9 item 2).

    psi = X[:, iq] (q_pelvis_rotation of the source X), R = rot_y(psi), w_h = blockdiag(R, R)^T w,
    Bg_h = Bg blockdiag(R, R), computed in float64 and stored as float32.  Verified from the written files:
    the non-finite rows of w_h are those of w; max |Y - tau0n - Bg_h w_h| over the usable rows <= tol; and on
    walk_rows moving faster than 0.5 m/s the pelvis velocity (X[:, ivx], X[:, ivz]) projects positively on the
    frame's forward axis (cos psi, -sin psi) for at least 99 % of the rows (sign convention).  Reported: the
    mean wrench over stance_rows per walking direction (N: sin psi > 0.7, S: sin psi < -0.7) in both frames.
    Returns the check values; raises RuntimeError when a check fails."""
    Bg = np.load(os.path.join(src, "Bg.npy"), mmap_mode="r")
    W = np.load(os.path.join(src, "w_bw.npy"), mmap_mode="r")
    Y = np.load(os.path.join(src, "Y.npy"), mmap_mode="r")
    T0 = np.load(os.path.join(src, "tau0n.npy"), mmap_mode="r")
    N = int(X.shape[0])
    if Bg.shape != (N, 3, 6) or W.shape != (N, 6) or Bg.dtype != np.float32 or W.dtype != np.float32:
        raise RuntimeError(f"source Bg {Bg.shape} {Bg.dtype} / w_bw {W.shape} {W.dtype}: expected (N,3,6)/(N,6) float32")
    bg_path, w_path = os.path.join(dst_dir, "Bg.npy"), os.path.join(dst_dir, "w_bw.npy")
    out_bg = np.lib.format.open_memmap(bg_path, mode="w+", dtype=np.float32, shape=(N, 3, 6))
    out_w = np.lib.format.open_memmap(w_path, mode="w+", dtype=np.float32, shape=(N, 6))
    inv_max = 0.0
    n_dir = n_fwd = 0
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        xb = np.asarray(X[i:j], dtype=np.float64)
        R = rot_y(xb[:, iq])
        w = np.asarray(W[i:j], dtype=np.float64)
        bg = np.asarray(Bg[i:j], dtype=np.float64)
        wh = np.concatenate([np.einsum("nji,nj->ni", R, w[:, :3]), np.einsum("nji,nj->ni", R, w[:, 3:])], 1)
        bgh = np.concatenate([np.einsum("nkj,njl->nkl", bg[:, :, :3], R),
                              np.einsum("nkj,njl->nkl", bg[:, :, 3:], R)], 2)
        u = usable[i:j]
        if u.any():
            d = np.abs(np.einsum("nkj,nj->nk", bgh[u], wh[u]) - np.einsum("nkj,nj->nk", bg[u], w[u]))
            inv_max = max(inv_max, float(d.max()))
        out_w[i:j] = wh.astype(np.float32)
        out_bg[i:j] = bgh.astype(np.float32)
        m = walk_rows[i:j]
        if m.any():
            psi, vx, vz = xb[m, iq], xb[m, ivx], xb[m, ivz]
            fast = np.hypot(vx, vz) > 0.5
            fwd = vx * np.cos(psi) - vz * np.sin(psi)
            n_dir += int(fast.sum())
            n_fwd += int((fwd[fast] > 0).sum())
    out_w.flush()
    out_bg.flush()
    del out_w, out_bg
    bgh_f = np.load(bg_path, mmap_mode="r")
    wh_f = np.load(w_path, mmap_mode="r")
    if bgh_f.shape != (N, 3, 6) or wh_f.shape != (N, 6) or bgh_f.dtype != np.float32 or wh_f.dtype != np.float32:
        raise RuntimeError("written Bg.npy / w_bw.npy have the wrong shape or dtype")
    id_max = id_src = 0.0
    n_nonfinite = n_nonfinite_src = 0
    nan_rows_equal = True
    sums = {h: dict(source=np.zeros(6), heading=np.zeros(6), n=0) for h in ("N", "S")}
    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        wh = np.asarray(wh_f[i:j], dtype=np.float64)
        bgh = np.asarray(bgh_f[i:j], dtype=np.float64)
        w = np.asarray(W[i:j], dtype=np.float64)
        bg = np.asarray(Bg[i:j], dtype=np.float64)
        fin_h, fin_s = np.isfinite(wh).all(axis=1), np.isfinite(w).all(axis=1)
        nan_rows_equal &= bool(np.array_equal(np.isfinite(wh), np.isfinite(w)))
        n_nonfinite += int((~fin_h).sum())
        n_nonfinite_src += int((~fin_s).sum())
        if not np.isfinite(bgh).all():
            raise RuntimeError(f"rows {i}-{j}: non-finite Bg_h")
        u = usable[i:j]
        if u.any():
            y = np.asarray(Y[i:j], dtype=np.float64)[u]
            t0 = np.asarray(T0[i:j], dtype=np.float64)[u]
            id_max = max(id_max, float(np.abs(y - t0 - np.einsum("nkj,nj->nk", bgh[u], wh[u])).max()))
            id_src = max(id_src, float(np.abs(y - t0 - np.einsum("nkj,nj->nk", bg[u], w[u])).max()))
        st = stance_rows[i:j]
        if st.any():
            sn = np.sin(np.asarray(X[i:j], dtype=np.float64)[st, iq])
            for h, k in (("N", sn > 0.7), ("S", sn < -0.7)):
                if k.any():
                    sums[h]["source"] += w[st][k].sum(axis=0)
                    sums[h]["heading"] += wh[st][k].sum(axis=0)
                    sums[h]["n"] += int(k.sum())
    del bgh_f, wh_f
    if not nan_rows_equal:
        raise RuntimeError("the non-finite entries of w_h differ from those of w")
    if not np.isfinite(id_max) or id_max > tol:
        raise RuntimeError(f"identity max |Y - tau0n - Bg_h w_h| = {id_max:.3e} exceeds the tolerance {tol:g}")
    frac = n_fwd / n_dir if n_dir else float("nan")
    if not (n_dir > 0 and frac >= 0.99):
        raise RuntimeError(f"sign convention: the pelvis velocity projects forward on {frac:.4f} of {n_dir} "
                           "level-ground walk frames (at least 0.99 required)")
    means = {h: dict(n=c["n"], source=[float(v) for v in c["source"] / max(c["n"], 1)],
                     heading=[float(v) for v in c["heading"] / max(c["n"], 1)]) for h, c in sums.items() if c["n"]}
    return dict(identity_max_abs_diff=id_max, identity_max_abs_diff_source=id_src, identity_tolerance=tol,
                invariance_max_abs_diff=inv_max, nonfinite_rows=n_nonfinite, nonfinite_rows_source=n_nonfinite_src,
                nan_rows_equal=nan_rows_equal,
                walking_direction=dict(frames=n_dir, fraction_forward=frac, min_fraction=0.99,
                                       rows="level-ground 'walk', train and val, horizontal speed > 0.5 m/s"),
                level_walk_stance_mean=means)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Derive dataset_a7 (split version 2) from dataset_v1")
    ap.add_argument("--src", required=True, help="dataset_v1 directory")
    ap.add_argument("--out", required=True, help="dataset_a7 directory (must not exist unless --overwrite)")
    ap.add_argument("--created", required=True, help="ISO time stored in meta.json")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--copy-arrays", action="store_true", help="copy the five arrays instead of linking")
    ap.add_argument("--no-expected", action="store_true",
                    help="report instead of refusing when the counts differ from A7 item 2(e)")
    ap.add_argument("--drop-features", default="",
                    help="comma-separated feature names removed from the inputs (PRE_SPEC.md Amendment A8 item 2); "
                         "X.npy is then written with the kept columns of the source X instead of being linked")
    ap.add_argument("--wrench-frame", default="ground", choices=("ground", "heading"),
                    help="'heading' (PRE_SPEC.md Amendment A9 item 2): Bg.npy and w_bw.npy are written anew in the "
                         "pelvis-heading frame instead of being linked; 'ground' keeps the source arrays")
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
    src_version = str((meta.get("split_definition") or {}).get("version"))
    if src_version != "1":
        print(f"ERROR: {src}: split_definition version {src_version!r}, expected '1'")
        return 2
    print(f"source {src} (created {meta.get('created')}, split version {src_version})")
    fnames_src = list(meta["feature_names"])
    drop = [d for d in a.drop_features.split(",") if d]
    bad = [d for d in drop if d not in fnames_src]
    if bad or len(set(drop)) != len(drop):
        print(f"ERROR: --drop-features: unknown or repeated names {bad or drop}")
        return 2
    keep = [i for i, n in enumerate(fnames_src) if n not in drop]
    if drop:
        print(f"input set: {len(keep)} of {len(fnames_src)} features kept; dropped {drop}")
    heading = a.wrench_frame == "heading"
    if heading:
        for n in ("q_pelvis_rotation", "qd_pelvis_tx", "qd_pelvis_tz"):
            if n not in fnames_src:
                print(f"ERROR: --wrench-frame heading needs the source feature {n!r}")
                return 2
        iq, ivx, ivz = (fnames_src.index(n) for n in ("q_pelvis_rotation", "qd_pelvis_tx", "qd_pelvis_tz"))

    with np.load(os.path.join(src, "frames.npz"), allow_pickle=False) as z:
        frames = {k: np.asarray(z[k]) for k in z.files}
    for k in ("valid", "stance", "subj", "mode", "cond", "label_id", "trial_id", "split"):
        if k not in frames:
            print(f"ERROR: frames.npz lacks {k!r}")
            return 2
    N = frames["split"].shape[0]
    header, rows = read_trials(os.path.join(src, "trials.csv"))
    col = {c: i for i, c in enumerate(header)}
    for c in ("trial_id", "subject", "mode", "incline_deg", "stair_in", "n_frames", "start_row",
              "trial_split"):
        if c not in col:
            print(f"ERROR: trials.csv lacks column {c!r}")
            return 2
    labels = np.array(list(meta["labels"]) + [""])          # label_id -1 -> ''
    label_id = frames["label_id"].astype(np.int64)
    if label_id.min() < -1 or label_id.max() >= len(meta["labels"]):
        print("ERROR: label_id outside the meta.labels range")
        return 2
    lab = labels[label_id]
    split1 = frames["split"].astype(np.int8)
    valid = frames["valid"].astype(bool)
    mode = frames["mode"].astype(np.int64)
    subj = frames["subj"].astype(np.int64)
    cond = frames["cond"].astype(np.float64)

    # ---- version-2 split, trial by trial
    split2 = np.full(N, S1.SPLIT_EXCLUDED, dtype=np.int8)
    covered = np.zeros(N, dtype=bool)
    problems = []
    new_rows = []
    for r in rows:
        tid, st, n = int(r[col["trial_id"]]), int(r[col["start_row"]]), int(r[col["n_frames"]])
        m = r[col["mode"]]
        inc, sti = _as_float(r[col["incline_deg"]]), _as_float(r[col["stair_in"]])
        try:
            sp = S2.assign_split(r[col["subject"]], m, inc, sti, lab[st:st + n])
            test = S2.is_test_trial(m, inc, sti)
        except ValueError as e:
            problems.append(f"trial {tid} ({r[col['subject']]} {m} {r[col.get('trial', 0)]}): {e}")
            continue
        if (frames["trial_id"][st:st + n] != tid).any() or covered[st:st + n].any():
            problems.append(f"trial {tid}: rows {st}..{st + n} do not belong to it alone")
            continue
        if (mode[st:st + n] != S1.MODE_CODES[m]).any() or (subj[st:st + n] != S1.subject_num(r[col["subject"]])).any():
            problems.append(f"trial {tid}: frames.npz mode/subj disagree with trials.csv")
            continue
        split2[st:st + n] = sp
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

    # ---- checks (i)-(iv) of the docstring
    Y = np.load(os.path.join(src, "Y.npy"), mmap_mode="r")
    finite = np.zeros(N, dtype=bool)
    for a0 in range(0, N, CHUNK):
        finite[a0:a0 + CHUNK] = np.isfinite(Y[a0:a0 + CHUNK]).all(axis=1)
    usable = valid & finite
    lvl = np.isin(mode, [S1.MODE_CODES[m] for m in S2.TRAIN_MODES])
    tst = np.isin(mode, [S1.MODE_CODES[m] for m in S2.TEST_MODES])
    errs = []
    if not np.array_equal(split1[lvl], split2[lvl]):
        errs.append(f"(i) version-2 codes differ from version 1 on {int((split1[lvl] != split2[lvl]).sum())} "
                    "treadmill/level-ground frames")
    v1p, v1s = split1 == S1.SPLIT_TEST_PRIMARY, split1 == S1.SPLIT_TEST_SECONDARY
    is_ramp, is_stair = mode == S1.MODE_CODES["ramp"], mode == S1.MODE_CODES["stair"]
    if not (is_ramp | is_stair)[v1p | v1s].all():
        errs.append("(ii) a version-1 test frame lies outside the ramp and stair trials")
    bad_ramp = int((v1p & is_ramp & (split2 != S1.SPLIT_TEST_PRIMARY)).sum())
    if bad_ramp:
        errs.append(f"(ii) {bad_ramp} version-1 18 deg ramp test frames (code 2) do not keep code 2")
    bad_stair = int((v1p & is_stair & (split2 != S1.SPLIT_TEST_SECONDARY)).sum())
    if bad_stair:
        errs.append(f"(ii) {bad_stair} version-1 7 in stair frames of code 2 do not have code 3")
    bad_trans = int((v1s & (split2 != S1.SPLIT_EXCLUDED)).sum())
    if bad_trans:
        errs.append(f"(ii) {bad_trans} version-1 transition frames (code 3) are not excluded")
    print(f"version-1 test frames: 18 deg ramp code 2 -> 2: {int((v1p & is_ramp).sum())}; 7 in stair code 2 -> 3: "
          f"{int((v1p & is_stair).sum())}; transitions code 3 -> -1: {int(v1s.sum())}")
    if not np.isin(split2[tst], [S1.SPLIT_TEST_PRIMARY, S1.SPLIT_TEST_SECONDARY, S1.SPLIT_EXCLUDED]).all():
        errs.append("(iii) a ramp/stair frame has a training or validation code")
    if not np.isin(split2[lvl], [S1.SPLIT_TRAIN, S1.SPLIT_VAL, S1.SPLIT_EXCLUDED]).all():
        errs.append("(iii) a treadmill/level-ground frame has a test code")
    if ((mode == S1.MODE_CODES["ramp"]) & (split2 == S1.SPLIT_TEST_SECONDARY)).any() or \
            ((mode == S1.MODE_CODES["stair"]) & (split2 == S1.SPLIT_TEST_PRIMARY)).any():
        errs.append("(iv) a ramp frame has code 3 or a stair frame code 2")
    if ((split2 == S1.SPLIT_TEST_PRIMARY) & ~np.isin(lab, S2.PRIMARY_TEST_LABELS)).any() or \
            ((split2 == S1.SPLIT_TEST_SECONDARY) & ~np.isin(lab, S2.SECONDARY_TEST_LABELS)).any():
        errs.append("(iv) a test frame carries a label outside the steady ramp/stair labels")
    if (split2[np.isin(lab, S1.EXCLUDED_LABELS)] != S1.SPLIT_EXCLUDED).any():
        errs.append("an 'idle' frame is not excluded")

    # ---- counts
    names = {c: S1.SPLIT_NAMES[c] for c in SPLIT_ORDER}
    usable_by_split = {names[c]: int((usable & (split2 == c)).sum()) for c in SPLIT_ORDER}
    valid_by_split = {names[c]: int((valid & (split2 == c)).sum()) for c in SPLIT_ORDER}
    usable_by_split_mode = {names[c]: {m: int((usable & (split2 == c) & (mode == S1.MODE_CODES[m])).sum())
                                       for m in S1.MODES} for c in SPLIT_ORDER}
    valid_by_split_mode = {names[c]: {m: int((valid & (split2 == c) & (mode == S1.MODE_CODES[m])).sum())
                                      for m in S1.MODES} for c in SPLIT_ORDER}
    subj_list = list(meta["subjects"])
    usable_by_subject, valid_by_subject = {}, {}
    for s in subj_list:
        sm = subj == S1.subject_num(s)
        usable_by_subject[s] = {names[c]: int((usable & sm & (split2 == c)).sum()) for c in SPLIT_ORDER}
        valid_by_subject[s] = {names[c]: int((valid & sm & (split2 == c)).sum()) for c in SPLIT_ORDER}
    val_mask = np.isin(subj, list(S1.VAL_SUBJECTS))
    groups = S2.condition_groups()
    cells = {}
    for sp in ("test_primary", "test_secondary"):
        code = S1.SPLIT_CODES[sp]
        for name, mcode, cv, labs in groups[sp]:
            m = usable & (split2 == code) & (mode == mcode) & (np.abs(cond - cv) <= S1.COND_TOL) & np.isin(lab, labs)
            cells[name] = dict(split=sp, mode=S1.MODES[mcode], cond=cv, labels=list(labs),
                               usable=int(m.sum()), usable_val_subjects=int((m & val_mask).sum()),
                               subjects=int(np.unique(subj[m]).size))
    lg_walk_val = int((usable & (split2 == S1.SPLIT_VAL) & (mode == S1.MODE_CODES["levelground"])
                       & (lab == "walk")).sum())
    got = {"usable_by_split": usable_by_split,
           "train_by_mode": {m: usable_by_split_mode["train"][m] for m in S2.TRAIN_MODES},
           "val_by_mode": {m: usable_by_split_mode["val"][m] for m in S2.TRAIN_MODES},
           "cells": {k: v["usable"] for k, v in cells.items()},
           "val_subjects_levelground_walk": lg_walk_val}
    mism = []
    for k, exp in EXPECTED.items():
        if isinstance(exp, dict):
            for kk, vv in exp.items():
                if got[k].get(kk) != vv:
                    mism.append(f"{k}[{kk}] = {got[k].get(kk)} (A7 item 2(e): {vv})")
            extra = sorted(set(got[k]) - set(exp))
            if extra:
                mism.append(f"{k}: unexpected keys {extra}")
        elif got[k] != exp:
            mism.append(f"{k} = {got[k]} (A7 item 2(e): {exp})")
    if sum(usable_by_split.values()) != int(usable.sum()):
        mism.append("usable counts do not sum to the usable frames")
    if mism:
        for mmsg in mism:
            print(("WARNING: " if a.no_expected else "ERROR: ") + "(v) " + mmsg)
        if not a.no_expected:
            errs.append(f"(v) {len(mism)} count(s) differ from A7 item 2(e)")
    print("usable by split: " + ", ".join(f"{k} {v}" for k, v in usable_by_split.items()))
    print("train by mode: " + ", ".join(f"{m} {usable_by_split_mode['train'][m]}" for m in S1.MODES))
    print("val by mode: " + ", ".join(f"{m} {usable_by_split_mode['val'][m]}" for m in S1.MODES))
    for name, c in cells.items():
        print(f"  {name:26s} usable {c['usable']:7d}  val subjects {c['usable_val_subjects']:6d}  "
              f"subjects {c['subjects']}")
    print(f"level-ground 'walk' usable frames of the validation subjects: {lg_walk_val}")
    if errs:
        for e in errs:
            print(f"ERROR: {e}")
        print("nothing written")
        return 2

    # ---- normalisation over the version-2 training rows
    X = np.load(os.path.join(src, "X.npy"), mmap_mode="r")
    nm = (split2 == S1.SPLIT_TRAIN) & usable
    n_norm, mean, raw_std = norm_stats(X, nm)
    mean, raw_std = mean[keep], raw_std[keep]          # per-column statistics: the kept columns' values
    std = np.maximum(raw_std, STD_FLOOR)
    fnames = [fnames_src[i] for i in keep]
    floored = [fnames[i] for i in np.flatnonzero(~(raw_std > STD_FLOOR))]
    if floored:
        print(f"WARNING: norm std at the floor for {floored}")
    old = meta["norm"]
    dmean = float(np.max(np.abs(mean - np.asarray(old["mean"])[keep])))
    rstd = float(np.max(np.asarray(old["std"])[keep] / std))
    print(f"norm over {n_norm} training rows: max |mean - v1 mean| {dmean:.4g}; max v1 std / std {rstd:.4g}")

    # ---- write
    if os.path.exists(partial):
        shutil.rmtree(partial)
    os.makedirs(partial)
    frames_out = dict(frames)
    frames_out["split"] = split2
    np.savez(os.path.join(partial, "frames.npz"), **frames_out)
    with open(os.path.join(partial, "trials.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(header)
        wr.writerows(new_rows)
    for f in ARRAY_FILES:
        dst = os.path.join(partial, f)
        if f == "X.npy" and drop:
            write_columns(X, keep, dst)
            print(f"wrote {dst}: {len(keep)} kept columns, verified against the source")
        elif f in ("Bg.npy", "w_bw.npy") and heading:
            continue                                      # written together below
        elif a.copy_arrays:
            shutil.copyfile(os.path.join(src, f), dst)
        else:
            os.symlink(os.path.join("..", os.path.basename(src), f), dst)
    wf = None
    if heading:
        lvl_walk = usable & (mode == S1.MODE_CODES["levelground"]) & (lab == "walk") \
            & np.isin(split2, [S1.SPLIT_TRAIN, S1.SPLIT_VAL])
        stance_lvl = lvl_walk & frames["stance"].astype(bool)
        tol = float(meta.get("identity_tolerance", 1e-4))
        try:
            wf = write_heading_frame(src, partial, X, iq, ivx, ivz, usable, lvl_walk, stance_lvl, tol)
        except RuntimeError as e:
            print(f"ERROR: wrench frame: {e}")
            shutil.rmtree(partial)
            print("nothing written")
            return 2
        print(f"wrote Bg.npy and w_bw.npy in the pelvis-heading frame: identity max |Y - tau0n - Bg_h w_h| "
              f"{wf['identity_max_abs_diff']:.3e} (source frame {wf['identity_max_abs_diff_source']:.3e}, tolerance "
              f"{tol:g}); max |Bg_h w_h - Bg w| before rounding {wf['invariance_max_abs_diff']:.3e}; walking direction "
              f"forward on {wf['walking_direction']['fraction_forward']:.4f} of {wf['walking_direction']['frames']} "
              f"level-ground walk frames; non-finite rows {wf['nonfinite_rows']} (as the source)")
        for h in ("N", "S"):
            c = wf["level_walk_stance_mean"].get(h)
            if c:
                print(f"  level-ground walk stance, heading {h} (n {c['n']}): mean wrench source frame "
                      f"{np.array2string(np.asarray(c['source']), precision=3, suppress_small=True)}, heading frame "
                      f"{np.array2string(np.asarray(c['heading']), precision=3, suppress_small=True)}")
    del X
    counts = dict(
        n_trials=len(rows), n_frames=int(N), n_valid=int(valid.sum()), n_usable=int(usable.sum()),
        n_finite_Y=int(finite.sum()), n_norm_frames=int(n_norm),
        trials_by_mode={m: int(sum(1 for r in rows if r[col["mode"]] == m)) for m in S1.MODES},
        valid_by_split=valid_by_split, valid_by_split_mode=valid_by_split_mode,
        valid_by_subject=valid_by_subject, usable_by_split=usable_by_split,
        usable_by_split_mode=usable_by_split_mode, usable_by_subject=usable_by_subject,
        usable_by_condition=cells, val_subjects_levelground_walk_usable=lg_walk_val,
        note=meta.get("counts", {}).get("note", "valid = frames with valid == True; usable = valid and "
                                                 "all three Y finite"))
    meta2 = dict(meta)
    meta2["created"] = a.created
    meta2["split_definition"] = S2.split_definition()
    meta2["norm"] = dict(mean=[float(x) for x in mean], std=[float(x) for x in std], n_frames=int(n_norm),
                         definition="mean and population std (ddof 0) of X over frames with split == 0, "
                                    f"valid and finite Y; std floored at {STD_FLOOR:g}",
                         std_floored=list(floored))
    meta2["counts"] = counts
    meta2["feature_names"] = fnames
    arrays_text = "copied" if a.copy_arrays else "symbolic links to the source arrays"
    if drop:
        meta2["files"] = dict(meta.get("files", {}), X=f"(N,{len(keep)}) float32")
        meta2["input_set"] = dict(n_features=len(keep), dropped=drop, kept=fnames,
                                  source="PRE_SPEC.md Amendment A8 item 2",
                                  note="X.npy holds the kept columns of the source X in the source order; "
                                       "feature_coords lists the coordinates of the source X; Y, tau0n, Bg and "
                                       "w_bw are the source arrays")
        arrays_text = "X.npy rebuilt with the kept columns of the source X; Y, tau0n, Bg, w_bw " + arrays_text
    if heading:
        meta2["wrench_frame"] = dict(
            frame="pelvis heading", source="PRE_SPEC.md Amendment A9 item 2",
            psi="q_pelvis_rotation of the source X (column %d), the pelvis yaw about the vertical ground axis Y" % iq,
            definition="R(psi) = [[cos psi, 0, sin psi], [0, 1, 0], [-sin psi, 0, cos psi]]; w_h = blockdiag(R, R)^T w "
                       "(force and moment rotated), Bg_h = Bg blockdiag(R, R); tau0n + Bg_h w_h = tau0n + Bg w. Axes of "
                       "the frame: pelvis forward direction projected on the horizontal plane, vertical, pelvis right",
            checks=wf)
        meta2["files"] = dict(meta2.get("files", {}), Bg="(N,3,6) float32, pelvis-heading frame (Bg_h = B_h g)",
                              w_bw="(N,6) float32, pelvis-heading frame")
        arrays_text += ("; Bg.npy and w_bw.npy written anew in the pelvis-heading frame from the source Bg, w_bw and "
                        "q_pelvis_rotation (Y and tau0n are the source arrays)")
    meta2["source"] = dict(meta.get("source", {}), derived_from=src, derived_from_created=meta.get("created"),
                           derived_from_split_version=src_version, builder="make_dataset_a7.py",
                           arrays=arrays_text,
                           frames_npz="source arrays with the version-2 split",
                           trials_csv="source rows with trial_split recomputed")
    meta2["n_warnings"] = len(floored)
    with open(os.path.join(partial, "meta.json"), "w") as fh:
        json.dump(meta2, fh, indent=1)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.rename(partial, out)
    for f in ARRAY_FILES:
        if not os.path.exists(os.path.join(out, f)):
            print(f"ERROR: {os.path.join(out, f)} does not resolve (link target missing)")
            return 2
    print(f"wrote {out} in {time.perf_counter() - tic:.1f} s (created {a.created})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
