#!/usr/bin/env python3
"""Build dataset_v1 (one set of contiguous frame arrays) from the per-trial npz files (schema '1').

    python -I build_dataset.py --npz-root R --out DS --created ISO [--subjects AB06 AB09 ...]
                               [--workers N] [--overwrite]

Input: R/AB*/<mode>/<trial>.npz written by convert_trial.py (or synth_npz.py).  Trials are ordered by
subject number, then mode (treadmill, levelground, ramp, stair), then trial name (plain string
order), and their frames are stored contiguously in that order (= trials.csv order).

Output DS/ (written to DS.partial/, renamed to DS at the end; an existing DS is replaced only with
--overwrite and only if it is a dataset_v1 directory):
  X.npy      (N, 56) float32  q, qd, qdd of the 18 feature coordinates (coord_names order without
                              mtp_angle_r/l and lumbar_*), then mass_info [kg], height_m [m]; raw
  Y.npy      (N, 3)  float32  tau_target / mass_model [N m/kg], NaN where unknown
  tau0n.npy  (N, 3)  float32  tau0[:, targets] / mass_model
  Bg.npy     (N,3,6) float32  B * 9.80665
  w_bw.npy   (N, 6)  float32  w_filt / (mass_model * 9.80665), NaN where unknown
             identity Y == tau0n + einsum('nij,nj->ni', Bg, w_bw) wherever Y is finite (checked)
  frames.npz (np.savez) valid, stance (= stance_r) bool; subj int16 (6 for AB06); mode int8 (0
             treadmill, 1 levelground, 2 ramp, 3 stair); cond float32 (belt speed m/s, ramp incline
             deg, stair height in, 0 on level ground); label_id int16 (index into meta.labels, -1
             without a conditions label, i.e. on the treadmill); trial_id int32 (row of trials.csv);
             split int8 (splits.py: 0 train, 1 val, 2 test_primary, 3 test_secondary, -1 excluded)
  trials.csv trial_id, subject, mode, trial, incline_deg, stair_in, leading_leg, mass_model,
             mass_info, height_m, n_frames, n_valid, start_row, trial_split (train_cond|test_cond)
  meta.json  feature_names, target_names, subjects, modes, labels, split_definition, norm {mean,
             std} over frames with split == 0, valid and finite Y (population std, floor 1e-6;
             norm.std_floored lists the features raised to the floor, with a WARNING: constant
             over the training frames, e.g. mass_info and height_m in a build with one training
             subject, so other subjects' standardised values become huge; such a build is fit for
             code tests only), counts, created (= --created), schema_version 'dataset_v1', and
             provenance fields.
Two passes over the files (1: headers, labels, masks, scalars and every schema check; 2: the large
arrays, written straight into preallocated .npy memmaps), so memory stays at a few hundred MB plus
one trial per worker.  Exit status 2 on any schema violation (missing key, wrong shape or dtype,
unknown label, mode, incline or stair height, path/scalar mismatch, identity error above 1e-4,
non-finite inputs on a valid frame).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from datetime import datetime  # noqa: E402

import numpy as np  # noqa: E402

import splits as S  # noqa: E402

SCHEMA_IN = "1"
SCHEMA_OUT = "dataset_v1"
G = 9.80665
COORD_NAMES = ("pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz",
               "hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r",
               "subtalar_angle_r", "mtp_angle_r", "hip_flexion_l", "hip_adduction_l",
               "hip_rotation_l", "knee_angle_l", "ankle_angle_l", "subtalar_angle_l", "mtp_angle_l",
               "lumbar_extension", "lumbar_bending", "lumbar_rotation")
TARGET_NAMES = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
ZERO_COORDS = ("mtp_angle_r", "mtp_angle_l", "lumbar_extension", "lumbar_bending", "lumbar_rotation")
FEATURE_COORDS = tuple(c for c in COORD_NAMES if c not in ZERO_COORDS)
FIDX = np.array([COORD_NAMES.index(c) for c in FEATURE_COORDS])
TIDX = np.array([COORD_NAMES.index(c) for c in TARGET_NAMES])
ZIDX = np.array([COORD_NAMES.index(c) for c in ZERO_COORDS])
FEATURE_NAMES = ([f"q_{c}" for c in FEATURE_COORDS] + [f"qd_{c}" for c in FEATURE_COORDS]
                 + [f"qdd_{c}" for c in FEATURE_COORDS] + ["mass_info", "height_m"])
N_FEAT = len(FEATURE_NAMES)
assert N_FEAT == 56 and len(FEATURE_COORDS) == 18
STD_FLOOR = 1e-6
IDENTITY_TOL = 1e-4   # N m/kg; float32 rounding gives ~1e-6 (AB06 1.3e-6); a g slip in Bg or w_bw alone ~3e-4
ZERO_TOL = 1e-6
LABELS = S.LABEL_VOCAB                      # meta.labels (sorted); label_id indexes this list
LABEL_INDEX = {lab: i for i, lab in enumerate(LABELS)}
SPLIT_ORDER = (S.SPLIT_TRAIN, S.SPLIT_VAL, S.SPLIT_TEST_PRIMARY, S.SPLIT_TEST_SECONDARY,
               S.SPLIT_EXCLUDED)
OUT_ARRAYS = {"X": (N_FEAT,), "Y": (3,), "tau0n": (3,), "Bg": (3, 6), "w_bw": (6,)}

# key -> (dtype kind(s), shape with 'n' = frames)
SCHEMA = {
    "t": ("f", ("n",)), "q": ("f", ("n", 23)), "qd": ("f", ("n", 23)), "qdd": ("f", ("n", 23)),
    "tau0": ("f", ("n", 23)), "B": ("f", ("n", 3, 6)), "p_ref": ("f", ("n", 3)),
    "w_raw": ("f", ("n", 6)), "w_filt": ("f", ("n", 6)), "tau_target": ("f", ("n", 3)),
    "tau_id": ("f", ("n", 23)), "valid": ("b", ("n",)), "stance_r": ("b", ("n",)),
    "on_plate_r": ("b", ("n",)), "known": ("b", ("n",)), "mixed": ("b", ("n",)),
    "label": ("U", ("n",)), "speed_mps": ("f", ("n",)), "gc_right": ("f", ("n",)),
    "subject": ("U", ()), "mode": ("U", ()), "trial": ("U", ()), "incline_deg": ("fi", ()),
    "stair_in": ("fi", ()), "leading_leg": ("U", ()), "mass_model": ("fi", ()),
    "mass_info": ("fi", ()), "height_m": ("fi", ()), "coord_names": ("U", (23,)),
    "target_names": ("U", (3,)), "schema_version": ("U", ()),
}
_STEM_COND = re.compile(r"^(ramp|stair)_(\d+)_", re.IGNORECASE)


# --------------------------------------------------------------------------------------------
# helpers
def npz_headers(path):
    """{key: (shape, dtype)} of every member of an npz, from the npy headers only (no decompression
    of the data)."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".npy"):
                continue
            with zf.open(name) as fh:
                version = np.lib.format.read_magic(fh)
                if version == (1, 0):
                    shape, _fortran, dtype = np.lib.format.read_array_header_1_0(fh)
                else:
                    shape, _fortran, dtype = np.lib.format.read_array_header_2_0(fh)
            out[name[:-4]] = (tuple(shape), np.dtype(dtype))
    return out


def npy_data_offset(path):
    """(byte offset of the data, shape, dtype) of an .npy file."""
    with open(path, "rb") as fh:
        version = np.lib.format.read_magic(fh)
        if version == (1, 0):
            shape, _fortran, dtype = np.lib.format.read_array_header_1_0(fh)
        else:
            shape, _fortran, dtype = np.lib.format.read_array_header_2_0(fh)
        return fh.tell(), tuple(shape), np.dtype(dtype)


def _scalar(z, key):
    return z[key][()]


def _fmt_float(x):
    x = float(x)
    return "nan" if not math.isfinite(x) else repr(x)


def discover(root, subjects=None):
    """Sorted list of (subject, mode, stem, path); problems (list of str)."""
    problems = []
    files = glob.glob(os.path.join(root, "AB*", "*", "*.npz"))
    entries = []
    for p in files:
        mode_dir = os.path.basename(os.path.dirname(p))
        subj_dir = os.path.basename(os.path.dirname(os.path.dirname(p)))
        stem = os.path.basename(p)[:-4]
        try:
            num = S.subject_num(subj_dir)
        except ValueError as e:
            problems.append(f"{p}: {e}")
            continue
        if mode_dir not in S.MODES:
            problems.append(f"{p}: unknown mode directory {mode_dir!r}")
            continue
        if subjects is not None and subj_dir not in subjects:
            continue
        entries.append((num, S.MODES.index(mode_dir), stem, subj_dir, mode_dir, p))
    entries.sort(key=lambda e: (e[0], e[1], e[2]))
    if subjects is not None:
        found = {e[3] for e in entries}
        for s in subjects:
            if s not in found:
                problems.append(f"--subjects {s}: no npz files under {root}/{s}/")
    return [(e[3], e[4], e[2], e[5]) for e in entries], problems


# --------------------------------------------------------------------------------------------
# pass 1: headers, scalars, labels, masks
def scan_trial(task):
    subject, mode, stem, path = task
    res = dict(path=path, subject=subject, mode=mode, trial=stem, errors=[], warnings=[])
    err, warn = res["errors"], res["warnings"]
    try:
        hdr = npz_headers(path)
    except Exception as e:  # noqa: BLE001
        err.append(f"{path}: cannot read npz ({e!r})")
        return res
    missing = [k for k in SCHEMA if k not in hdr]
    if missing:
        err.append(f"{path}: missing keys {missing}")
        return res
    if "t" not in hdr or len(hdr["t"][0]) != 1:
        err.append(f"{path}: t must be 1-D")
        return res
    n = int(hdr["t"][0][0])
    if n < 1:
        err.append(f"{path}: no frames")
        return res
    for k, (kinds, shp) in SCHEMA.items():
        shape, dtype = hdr[k]
        want = tuple(n if s == "n" else s for s in shp)
        if shape != want:
            err.append(f"{path}: {k} has shape {shape}, expected {want}")
        if dtype.kind not in kinds:
            err.append(f"{path}: {k} has dtype {dtype}, expected kind {kinds!r}")
    extra = sorted(set(hdr) - set(SCHEMA))
    if extra:
        warn.append(f"{path}: extra keys ignored {extra}")
    if err:
        return res
    try:
        with np.load(path, allow_pickle=False) as z:
            sv = str(_scalar(z, "schema_version"))
            if sv != SCHEMA_IN:
                err.append(f"{path}: schema_version {sv!r}, expected {SCHEMA_IN!r}")
            for key, want in (("subject", subject), ("mode", mode), ("trial", stem)):
                got = str(_scalar(z, key))
                if got != want:
                    err.append(f"{path}: {key} {got!r} does not match the path ({want!r})")
            cn = tuple(str(x) for x in z["coord_names"])
            if cn != COORD_NAMES:
                err.append(f"{path}: coord_names differ from the expected 23 names: {cn}")
            tn = tuple(str(x) for x in z["target_names"])
            if tn != TARGET_NAMES:
                err.append(f"{path}: target_names {tn}, expected {TARGET_NAMES}")
            inc = float(_scalar(z, "incline_deg"))
            stair = float(_scalar(z, "stair_in"))
            for prob in S.check_condition(mode, inc, stair):
                err.append(f"{path}: {prob}")
            m = _STEM_COND.match(stem)
            if m and m.group(1).lower() == mode:
                kcond = int(m.group(2))
                table = S.ALL_RAMP_INCLINES if mode == "ramp" else S.ALL_STAIR_IN
                value = inc if mode == "ramp" else stair
                if not 1 <= kcond <= len(table) or not abs(value - table[kcond - 1]) <= S.COND_TOL:
                    err.append(f"{path}: stem condition {mode}_{kcond} does not match the "
                               f"{'incline' if mode == 'ramp' else 'stair height'} {value}")
            elif mode in ("ramp", "stair"):
                warn.append(f"{path}: stem does not encode the condition; not cross-checked")
            mass_model = float(_scalar(z, "mass_model"))
            mass_info = float(_scalar(z, "mass_info"))
            height = float(_scalar(z, "height_m"))
            for key, v, lo, hi in (("mass_model", mass_model, 20, 250), ("mass_info", mass_info, 20, 250),
                                   ("height_m", height, 1.0, 2.5)):
                if not (math.isfinite(v) and lo <= v <= hi):
                    err.append(f"{path}: {key} = {v} outside [{lo}, {hi}]")
            lead = str(_scalar(z, "leading_leg"))
            label = z["label"]
            bad = S.unknown_labels(mode, label)
            if bad:
                err.append(f"{path}: unknown labels for mode {mode}: {bad}")
            valid = np.asarray(z["valid"], dtype=bool)
            stance = np.asarray(z["stance_r"], dtype=bool)
            speed = np.asarray(z["speed_mps"], dtype=np.float64)
            known = np.asarray(z["known"], dtype=bool)
            if err:
                return res
            split = S.assign_split(S.subject_num(subject), mode, inc, stair, label)
            lab = label.astype(str)
            label_id = np.full(n, -1, dtype=np.int16)
            for u in np.unique(lab):
                if u in LABEL_INDEX:
                    label_id[lab == u] = LABEL_INDEX[u]
            if mode == "treadmill":
                cond = speed.astype(np.float32)
                if not np.isfinite(speed[valid]).all():
                    warn.append(f"{path}: belt speed NaN on {int((~np.isfinite(speed[valid])).sum())}"
                                " valid frames (cond NaN there)")
            elif mode == "levelground":
                cond = np.zeros(n, dtype=np.float32)
            elif mode == "ramp":
                cond = np.full(n, inc, dtype=np.float32)
            else:
                cond = np.full(n, stair, dtype=np.float32)
            n_vk = int((valid & ~known).sum())
            if n_vk:
                warn.append(f"{path}: {n_vk} valid frames with known == False")
            n_idle_valid = int((valid & (lab == "idle")).sum())
            if n_idle_valid:
                warn.append(f"{path}: {n_idle_valid} valid frames labelled 'idle' (split -1)")
    except Exception as e:  # noqa: BLE001
        err.append(f"{path}: cannot read ({e!r})")
        return res
    res.update(n=n, n_valid=int(valid.sum()), incline_deg=inc, stair_in=stair, leading_leg=lead,
               mass_model=mass_model, mass_info=mass_info, height_m=height,
               test_cond=bool(S.is_test_trial(mode, inc, stair)),
               valid=valid, stance=stance, split=split, label_id=label_id, cond=cond)
    return res


# --------------------------------------------------------------------------------------------
# pass 2: large arrays
def fill_trial(task):
    path, start, n, split, valid_ref, out_files = task
    res = dict(path=path, errors=[], warnings=[])
    err, warn = res["errors"], res["warnings"]
    try:
        with np.load(path, allow_pickle=False) as z:
            q, qd, qdd = z["q"], z["qd"], z["qdd"]
            tau0, B, w_filt, tau_target = z["tau0"], z["B"], z["w_filt"], z["tau_target"]
            valid = np.asarray(z["valid"], dtype=bool)
            mass_model = float(_scalar(z, "mass_model"))
            mass_info = float(_scalar(z, "mass_info"))
            height = float(_scalar(z, "height_m"))
    except Exception as e:  # noqa: BLE001
        err.append(f"{path}: cannot read ({e!r})")
        return res
    if q.shape[0] != n or not np.array_equal(valid, valid_ref):
        err.append(f"{path}: changed between pass 1 and pass 2")
        return res
    X = np.empty((n, N_FEAT), dtype=np.float32)
    X[:, 0:18] = q[:, FIDX]
    X[:, 18:36] = qd[:, FIDX]
    X[:, 36:54] = qdd[:, FIDX]
    X[:, 54] = mass_info
    X[:, 55] = height
    Y = (np.asarray(tau_target, np.float64) / mass_model).astype(np.float32)
    tau0n = (np.asarray(tau0[:, TIDX], np.float64) / mass_model).astype(np.float32)
    Bg = (np.asarray(B, np.float64) * G).astype(np.float32)
    w_bw = (np.asarray(w_filt, np.float64) / (mass_model * G)).astype(np.float32)

    fin_y = np.isfinite(Y).all(axis=1)
    fin_w = np.isfinite(w_bw).all(axis=1)
    part_y = int((np.isfinite(Y).any(axis=1) & ~fin_y).sum())
    if part_y:
        warn.append(f"{path}: {part_y} frames with some but not all targets finite (treated as unknown)")
    n_yw = int((fin_y & ~fin_w).sum())
    if n_yw:
        err.append(f"{path}: {n_yw} frames with finite Y but non-finite w_bw (identity not checkable)")
    n_wy = int((~fin_y & fin_w).sum())
    if n_wy:
        warn.append(f"{path}: {n_wy} frames with finite w_bw but non-finite Y")
    chk = fin_y & fin_w
    idmax = 0.0
    if chk.any():
        rec = (tau0n[chk].astype(np.float64)
               + np.einsum("nij,nj->ni", Bg[chk].astype(np.float64), w_bw[chk].astype(np.float64)))
        idmax = float(np.max(np.abs(Y[chk].astype(np.float64) - rec)))
        if not math.isfinite(idmax):
            err.append(f"{path}: identity check gives a non-finite difference")
            idmax = float("inf")
    if idmax > IDENTITY_TOL:
        err.append(f"{path}: identity |Y - (tau0n + Bg w_bw)| max {idmax:.3g} > {IDENTITY_TOL}")
    for name, arr in (("X", X), ("tau0n", tau0n), ("Bg", Bg.reshape(n, -1))):
        bad = valid & ~np.isfinite(arr).all(axis=1)
        if bad.any():
            err.append(f"{path}: {int(bad.sum())} valid frames with non-finite {name}")
    n_x_nonfinite = int((~np.isfinite(X).all(axis=1)).sum())
    if n_x_nonfinite:
        warn.append(f"{path}: {n_x_nonfinite} frames (none valid) with non-finite X")
    n_valid_nan_y = int((valid & ~fin_y).sum())
    if n_valid_nan_y:
        warn.append(f"{path}: {n_valid_nan_y} valid frames without a finite Y (masked everywhere)")
    zmax = max(float(np.max(np.abs(a[:, ZIDX]))) if n else 0.0 for a in (q, qd, qdd))
    if not zmax <= ZERO_TOL:
        warn.append(f"{path}: coordinates expected to be zero reach {zmax:.3g} (not features)")

    # normalisation statistics over split 0, valid, finite Y (float64 of the stored float32)
    nm = (split == S.SPLIT_TRAIN) & valid & fin_y
    cnt = int(nm.sum())
    if cnt:
        Xs = X[nm].astype(np.float64)
        mean = Xs.mean(axis=0)
        m2 = ((Xs - mean) ** 2).sum(axis=0)
    else:
        mean = np.zeros(N_FEAT)
        m2 = np.zeros(N_FEAT)
    usable = valid & fin_y
    res.update(idmax=idmax, n_fin_y=int(fin_y.sum()), norm_n=cnt, norm_mean=mean, norm_m2=m2,
               usable_by_split={int(c): int((usable & (split == c)).sum()) for c in SPLIT_ORDER},
               n_usable=int(usable.sum()))
    if err:
        return res
    for name, arr in (("X", X), ("Y", Y), ("tau0n", tau0n), ("Bg", Bg), ("w_bw", w_bw)):
        fpath, off, shape, dtype = out_files[name]
        rowbytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        mm = np.memmap(fpath, dtype=dtype, mode="r+", offset=off + start * rowbytes,
                       shape=(n,) + tuple(shape[1:]))
        mm[...] = arr
        mm.flush()
        del mm
    return res


# --------------------------------------------------------------------------------------------
def _pool_map(func, tasks, workers):
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            yield func(t)
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        for r in pool.imap(func, tasks, chunksize=1):
            yield r


def _combine_stats(parts):
    """Chan et al. pairwise combination of (n, mean, M2) in the given order."""
    n_tot, mean, m2 = 0, np.zeros(N_FEAT), np.zeros(N_FEAT)
    for n_b, mean_b, m2_b in parts:
        if n_b == 0:
            continue
        if n_tot == 0:
            n_tot, mean, m2 = n_b, mean_b.copy(), m2_b.copy()
            continue
        n_new = n_tot + n_b
        delta = mean_b - mean
        mean = mean + delta * (n_b / n_new)
        m2 = m2 + m2_b + delta ** 2 * (n_tot * n_b / n_new)
        n_tot = n_new
    return n_tot, mean, m2


def _is_dataset_dir(path):
    try:
        with open(os.path.join(path, "meta.json")) as fh:
            return json.load(fh).get("schema_version") == SCHEMA_OUT
    except (OSError, ValueError):
        return False


def _print_table(title, rows, header):
    print(title)
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
              for i, h in enumerate(header)]
    print("  " + "  ".join(str(h).rjust(w) for h, w in zip(header, widths)))
    for r in rows:
        print("  " + "  ".join(str(x).rjust(w) for x, w in zip(r, widths)))


def _spot_check(out_dir, trial, start, n):
    """Re-derive Y and X of one trial from its npz and compare with the written rows."""
    with np.load(trial["path"], allow_pickle=False) as z:
        Y = (np.asarray(z["tau_target"], np.float64) / float(_scalar(z, "mass_model"))).astype(np.float32)
        q = z["q"][:, FIDX]
    Yd = np.load(os.path.join(out_dir, "Y.npy"), mmap_mode="r")[start:start + n]
    Xd = np.load(os.path.join(out_dir, "X.npy"), mmap_mode="r")[start:start + n, 0:18]
    return np.array_equal(Yd, Y, equal_nan=True) and np.array_equal(Xd, q)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build dataset_v1 from npz schema v1 trials")
    ap.add_argument("--npz-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--created", required=True, help="ISO time stored in meta.json")
    ap.add_argument("--subjects", nargs="+", default=None, help="e.g. AB06 AB09 (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing dataset_v1 dir")
    a = ap.parse_args(argv)
    tic0 = time.perf_counter()
    root = os.path.abspath(a.npz_root)
    out = os.path.abspath(a.out.rstrip("/"))
    partial = out + ".partial"
    try:
        datetime.fromisoformat(a.created.replace("Z", "+00:00"))
    except ValueError:
        print(f"WARNING: --created {a.created!r} is not an ISO 8601 time; stored verbatim")
    if os.path.exists(out) and os.listdir(out):
        if not a.overwrite:
            print(f"ERROR: {out} exists and is not empty (use --overwrite)")
            return 2
        if not _is_dataset_dir(out):
            print(f"ERROR: {out} is not a {SCHEMA_OUT} directory; refusing to replace it")
            return 2
    subjects = None
    if a.subjects:
        try:
            subjects = sorted(set(a.subjects), key=S.subject_num)
        except ValueError as e:
            print(f"ERROR: {e}")
            return 2

    entries, problems = discover(root, subjects)
    if not entries:
        problems.append(f"no npz files found under {root}/AB*/<mode>/")
    if problems:
        for p in problems:
            print(f"ERROR: {p}")
        return 2
    print(f"{len(entries)} trial files under {root} "
          f"({len({e[0] for e in entries})} subjects); workers {a.workers}")

    # ---- pass 1
    tic = time.perf_counter()
    scans = list(_pool_map(scan_trial, entries, a.workers))
    errors = [e for r in scans for e in r["errors"]]
    warnings = [w for r in scans for w in r["warnings"]]
    masses = {}
    for r in scans:
        if not r["errors"]:
            masses.setdefault(r["subject"], set()).add((r["mass_model"], r["mass_info"], r["height_m"]))
    for subj, vals in masses.items():
        if len(vals) > 1:
            warnings.append(f"{subj}: mass_model/mass_info/height_m differ between trials: {sorted(vals)}")
    print(f"pass 1 (scan): {time.perf_counter() - tic:.1f} s")
    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        print(f"{len(errors)} schema violations; nothing written")
        return 2

    starts = np.cumsum([0] + [r["n"] for r in scans])
    N = int(starts[-1])
    T = len(scans)
    frames = dict(
        valid=np.concatenate([r["valid"] for r in scans]),
        stance=np.concatenate([r["stance"] for r in scans]),
        subj=np.concatenate([np.full(r["n"], S.subject_num(r["subject"]), np.int16) for r in scans]),
        mode=np.concatenate([np.full(r["n"], S.MODE_CODES[r["mode"]], np.int8) for r in scans]),
        cond=np.concatenate([r["cond"] for r in scans]).astype(np.float32),
        label_id=np.concatenate([r["label_id"] for r in scans]).astype(np.int16),
        trial_id=np.concatenate([np.full(r["n"], i, np.int32) for i, r in enumerate(scans)]),
        split=np.concatenate([r["split"] for r in scans]).astype(np.int8))
    for k, v in frames.items():
        assert v.shape == (N,), (k, v.shape)

    # ---- output files
    if os.path.exists(partial):
        shutil.rmtree(partial)
    os.makedirs(partial)
    out_files = {}
    for name, shp in OUT_ARRAYS.items():
        fpath = os.path.join(partial, f"{name}.npy")
        mm = np.lib.format.open_memmap(fpath, mode="w+", dtype=np.float32, shape=(N,) + shp)
        del mm
        off, shape, dtype = npy_data_offset(fpath)
        out_files[name] = (fpath, off, shape, dtype)

    # ---- pass 2
    tic = time.perf_counter()
    tasks = [(r["path"], int(starts[i]), r["n"], r["split"], r["valid"], out_files)
             for i, r in enumerate(scans)]
    fills = list(_pool_map(fill_trial, tasks, a.workers))
    print(f"pass 2 (fill): {time.perf_counter() - tic:.1f} s")
    errors = [e for r in fills for e in r["errors"]]
    warnings += [w for r in fills for w in r["warnings"]]
    idmax = max((r.get("idmax", 0.0) for r in fills), default=0.0)
    print(f"identity check: max |Y - (tau0n + Bg @ w_bw)| = {idmax:.3e} N m/kg "
          f"(tolerance {IDENTITY_TOL:g})")
    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        print(f"{len(errors)} violations in pass 2; dataset NOT finalised (partial files in {partial})")
        return 2

    n_norm, mean, m2 = _combine_stats([(r["norm_n"], r["norm_mean"], r["norm_m2"]) for r in fills])
    floored = []
    floor_msg = None
    if n_norm == 0:
        print("WARNING: no training frames (split 0, valid, finite Y): norm mean 0, std 1")
        mean, std = np.zeros(N_FEAT), np.ones(N_FEAT)
    else:
        raw_std = np.sqrt(m2 / n_norm)
        std = np.maximum(raw_std, STD_FLOOR)
        floored = [FEATURE_NAMES[i] for i in np.flatnonzero(~(raw_std > STD_FLOOR))]
        if floored:
            n_tr_subj = len({r["subject"] for r in scans
                             if np.any((r["split"] == S.SPLIT_TRAIN) & r["valid"])})
            cols = [FEATURE_NAMES.index(f) for f in floored]
            Xd = np.load(os.path.join(partial, "X.npy"), mmap_mode="r")
            zmax = 0.0
            for a0 in range(0, N, 1 << 20):
                vm = frames["valid"][a0:a0 + (1 << 20)]
                if vm.any():
                    blk = np.asarray(Xd[a0:a0 + (1 << 20)], dtype=np.float64)[vm][:, cols]
                    zmax = max(zmax, float(np.nanmax(np.abs(blk - mean[cols]) / std[cols])))
            del Xd
            floor_msg = (f"norm std of {len(floored)} feature(s) raised to the floor {STD_FLOOR:g} "
                         f"(constant over the {n_norm} training frames of {n_tr_subj} training "
                         f"subject(s)): {', '.join(floored)}; their standardised values reach "
                         f"{zmax:.3g} on valid frames, so models trained on this build are "
                         "meaningless; use it for code tests only")
            warnings.append(floor_msg)        # printed with the other warnings and again at the end

    # ---- counts
    valid = frames["valid"]
    split = frames["split"]
    mode = frames["mode"]
    subj = frames["subj"]
    names = {c: S.SPLIT_NAMES[c] for c in SPLIT_ORDER}
    by_split = {names[c]: int((valid & (split == c)).sum()) for c in SPLIT_ORDER}
    by_split_mode = {names[c]: {m: int((valid & (split == c) & (mode == S.MODE_CODES[m])).sum())
                                for m in S.MODES} for c in SPLIT_ORDER}
    usable_by_split = {names[c]: 0 for c in SPLIT_ORDER}
    usable_by_split_mode = {names[c]: {m: 0 for m in S.MODES} for c in SPLIT_ORDER}
    usable_by_subject = {}
    for r, f in zip(scans, fills):
        for c, k in f["usable_by_split"].items():
            usable_by_split[names[c]] += k
            usable_by_split_mode[names[c]][r["mode"]] += k
            usable_by_subject.setdefault(r["subject"], {names[cc]: 0 for cc in SPLIT_ORDER})
            usable_by_subject[r["subject"]][names[c]] += k
    subj_list = sorted({r["subject"] for r in scans}, key=S.subject_num)
    by_subject = {}
    for s in subj_list:
        sm = valid & (subj == S.subject_num(s))
        by_subject[s] = {names[c]: int((sm & (split == c)).sum()) for c in SPLIT_ORDER}
    counts = dict(
        n_trials=T, n_frames=N, n_valid=int(valid.sum()),
        n_usable=int(sum(f["n_usable"] for f in fills)), n_finite_Y=int(sum(f["n_fin_y"] for f in fills)),
        n_norm_frames=int(n_norm),
        trials_by_mode={m: int(sum(1 for r in scans if r["mode"] == m)) for m in S.MODES},
        valid_by_split=by_split, valid_by_split_mode=by_split_mode, valid_by_subject=by_subject,
        usable_by_split=usable_by_split, usable_by_split_mode=usable_by_split_mode,
        usable_by_subject=usable_by_subject,
        note="valid = frames with valid == True; usable = valid and all three Y finite (the frames "
             "every model and metric uses)")

    # ---- frames.npz, trials.csv, meta.json
    np.savez(os.path.join(partial, "frames.npz"), **frames)
    cols = ["trial_id", "subject", "mode", "trial", "incline_deg", "stair_in", "leading_leg",
            "mass_model", "mass_info", "height_m", "n_frames", "n_valid", "start_row", "trial_split"]
    with open(os.path.join(partial, "trials.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(cols)
        for i, r in enumerate(scans):
            wr.writerow([i, r["subject"], r["mode"], r["trial"], _fmt_float(r["incline_deg"]),
                         _fmt_float(r["stair_in"]), r["leading_leg"], _fmt_float(r["mass_model"]),
                         _fmt_float(r["mass_info"]), _fmt_float(r["height_m"]), r["n"], r["n_valid"],
                         int(starts[i]), "test_cond" if r["test_cond"] else "train_cond"])
    meta = dict(
        schema_version=SCHEMA_OUT,
        created=a.created,
        feature_names=FEATURE_NAMES,
        feature_coords=list(FEATURE_COORDS),
        zero_coords=list(ZERO_COORDS),
        target_names=list(TARGET_NAMES),
        subjects=subj_list,
        modes=list(S.MODES),
        mode_codes=dict(S.MODE_CODES),
        labels=list(LABELS),
        label_id_none=-1,
        split_definition=S.split_definition(),
        norm=dict(mean=[float(x) for x in mean], std=[float(x) for x in std], n_frames=int(n_norm),
                  definition="mean and population std (ddof 0) of X over frames with split == 0, "
                             f"valid and finite Y; std floored at {STD_FLOOR:g}",
                  std_floored=list(floored)),
        counts=counts,
        g=G,
        identity_max_abs_diff=idmax,
        identity_tolerance=IDENTITY_TOL,
        units=dict(X="rad, rad/s, rad/s^2 (m, m/s, m/s^2 for pelvis_tx/ty/tz); kg; m",
                   Y="N m/kg (OpenSim model mass)", tau0n="N m/kg", Bg="m/s^2 times the B units "
                   "(B * g)", w_bw="body weights (N / (mass_model g)) and N m / (mass_model g)",
                   cond="treadmill m/s (belt speed per frame), ramp deg, stair in, level ground 0"),
        files=dict(X="(N,56) float32", Y="(N,3) float32", tau0n="(N,3) float32",
                   Bg="(N,3,6) float32", w_bw="(N,6) float32",
                   frames="valid, stance, subj, mode, cond, label_id, trial_id, split",
                   trials="trials.csv"),
        source=dict(npz_root=root, npz_schema_version=SCHEMA_IN, n_files=T,
                    subjects_filter=subjects, builder="build_dataset.py"),
        n_warnings=len(warnings),
    )
    with open(os.path.join(partial, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)

    # ---- verification of the written arrays
    Yd = np.load(os.path.join(partial, "Y.npy"), mmap_mode="r")
    n_fin = 0
    for a0 in range(0, N, 1 << 20):
        n_fin += int(np.isfinite(Yd[a0:a0 + (1 << 20)]).all(axis=1).sum())
    del Yd
    if n_fin != counts["n_finite_Y"]:
        print(f"ERROR: Y.npy has {n_fin} finite rows, workers reported {counts['n_finite_Y']}")
        return 2
    for i in sorted({0, T // 2, T - 1}):
        if not _spot_check(partial, scans[i], int(starts[i]), scans[i]["n"]):
            print(f"ERROR: spot check of trial {i} ({scans[i]['path']}) failed")
            return 2

    if os.path.exists(out):
        shutil.rmtree(out)
    os.replace(partial, out)

    # ---- report
    for w in warnings[:200]:
        print(f"WARNING: {w}")
    if len(warnings) > 200:
        print(f"WARNING: ... {len(warnings) - 200} more warnings")
    print(f"dataset {out}: {T} trials, {N} frames, {counts['n_valid']} valid, "
          f"{counts['n_usable']} valid with finite Y; norm over {n_norm} frames")
    _print_table("valid frames per split:",
                 [[names[c], by_split[names[c]], usable_by_split[names[c]]] for c in SPLIT_ORDER],
                 ["split", "valid", "valid&finiteY"])
    _print_table("valid frames per split x mode:",
                 [[names[c]] + [by_split_mode[names[c]][m] for m in S.MODES] for c in SPLIT_ORDER],
                 ["split"] + list(S.MODES))
    _print_table("valid frames per subject:",
                 [[s] + [by_subject[s][names[c]] for c in SPLIT_ORDER] + [sum(by_subject[s].values())]
                  for s in subj_list],
                 ["subject"] + [names[c] for c in SPLIT_ORDER] + ["total"])
    if floor_msg:
        print(f"WARNING: {floor_msg}")
    print(f"done in {time.perf_counter() - tic0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
