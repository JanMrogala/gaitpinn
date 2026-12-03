#!/usr/bin/env python3
"""Kinematic right-foot wrench from the whole-body (pelvis) balance and the contact sets of PRE_SPEC.md
Amendment A10 (items 2, 4 and 7(a), with the builder checks of item 8), for every frame of dataset_a7.

    python -I -B balance_a10.py [--dataset DIR] [--out DIR] [--workers N] [--trials K] [--npz-check M]
                                [--trial-table FILE.csv] [--overwrite]

Run it only in the camargo_osim environment (OpenSim 4.5.2; camargo_io decodes the MATLAB tables in a
base-python subprocess); it refuses to run when OpenSim 4.5.2 cannot be imported.  Defaults: --dataset
camargo_data/dataset_a7, --out camargo_data/balance_a10, --workers 16, --npz-check 3.  --trials K processes
only the first K trials of trials.csv (tests; the rows of every other trial stay NaN / False and every count
covers the processed rows only).  --npz-check M recomputes tau0, B (target rows), p_ref (and w_filt, stance_r,
valid) of M trials per mode, evenly spaced over the processed trials of that mode, and compares them with
the stored npz (camargo_data/npz).  --trial-table writes one csv row of counts, checks and timings per trial.

Per trial (the A9 pipeline of convert_trial.convert_trial, argument for argument; trials are grouped by
subject into tasks and a worker builds PhysicsModel once per subject it meets):
  tr = camargo_io.load_trial(ab, mode, stem); r = pm.run_ik_table(tr['ik'], 6.0);
  fpd = grf_wrench.plates_at(fp, t); contacts = plate_contacts(fp, markers, t, fpd=fpd);
  rw = right_wrench(fp, markers, t, r['p_ref'], mode=mode, contacts=contacts,
                    demand_y=r['tau0'][:, pelvis_ty], body_weight=pm.mass |g|,
                    partial_bw=PARTIAL_BW_LEVELGROUND (0.05) on level ground, else PARTIAL_BW (0.15)).
Balance (A10 item 2).  The six pelvis coordinates p = (pelvis_tilt, pelvis_list, pelvis_rotation, pelvis_tx,
  pelvis_ty, pelvis_tz), looked up by name and asserted to be coord_names[0:6] in this order, carry no
  actuator; with the right foot the only loaded body, tau0_p + B_p w = 0 and w* = -B_p^-1 tau0_p, solved
  frame by frame (N and N m about p_ref, laboratory frame).  A frame with a non-finite B_p or tau0_p, or a
  singular B_p, gets NaN (counted).  w*_h = blockdiag(R, R)^T w* / (mass_model 9.80665 m/s^2) with
  R = make_dataset_a7.rot_y(psi) and psi = q_pelvis_rotation of r['q'], the frame and units of dataset_a7's
  w_bw (A9 item 2).  w* is computed on every frame; it is a measured wrench only in right single support.
Contact sets (A10 item 4).  air_l_ss = right_wrench(...)['air_l_ss'] (grf_wrench.left_airborne, A4 part (ii):
  marker rule, no left-assigned or mixed plate contact, heel more than 3 cm above its running minimum within
  +-1 s, 10 frames from any failing frame; treadmill: heel and toe, no marker rule).  air_l = ~fsr_l &
  ~on_plate_l & ~mixed overground and ~on_plate_l & ~mixed on the treadmill (fsr_l is None there), from the
  returned arrays.  usable = frames.npz valid & finite Y (evaluate.Data); stance = frames.npz stance
  (= right_wrench's stance_r, checked frame by frame).
  S1 = usable & stance & air_l_ss & finite_wstar;  S2 = usable & stance & air_l & finite_wstar.

Outputs (written to OUT.partial/, renamed to OUT at the end; an existing OUT is replaced only with --overwrite
and only when its meta.json says it is a balance_a10 directory):
  w_star.npy (N,6) float32  w*_h [Fx Fy Fz Mx My Mz] in the pelvis-heading frame, in body weights and BW m;
                            NaN outside stance (frames.npz), where the balance had no finite solution, and
                            on the rows of trials that were not processed
  flags.npz (np.savez)      bool (N,) arrays S1, S2, finite_wstar (all six components of w* finite on the
                            frame, evaluated on every frame, also outside stance; hence
                            isfinite(w_star).all(1) == stance & finite_wstar), air_l_ss, air_l
                            (False on the rows of trials that were not processed)
  lumbar.json               min, max, mean, population std of lumbar_extension, lumbar_bending and
                            lumbar_rotation of r['q'] (rad) per mode over every frame of the processed trials
  meta.json                 created (UTC), the dataset's stamps and md5 sums, definitions, counts per split
                            (usable, usable stance, S1, S2, non-finite w*, stance and valid mismatches), the
                            checks of A10 item 8, the diagnostics of item 7(a) (train and val only), timings,
                            workers, versions and provenance (sha256 of this script and the modules it uses)
Checks (A10 item 8, builder part; tolerances in TOL): every trial's ik frame count equals trials.csv
  n_frames, the start rows are contiguous and frames.npz trial_id (and mode, subj) of every mapped row equal
  the trial's; stored stance equals the recomputed stance_r and stored valid the recomputed valid_mask
  (expected 0 mismatches); blockdiag(R,R)^T w_filt / (mass g) against w_bw on every row where w_bw is finite
  (max abs below 1e-5 BW; the rows where only one of them is finite are counted); the pelvis translation rows
  of B equal [-I, 0] to 1e-9; the force part of w* equals tau0[pelvis_t*]; pm.mass equals trials.csv
  mass_model; the npz comparison of --npz-check (below 1e-3 in the npz units); S1 is a subset of S2; the
  arrays reloaded from the written files equal the computed ones.
Blinding (A10 item 7(a)).  The only comparison of w* with the measured wrench is the diagnostic block, computed
  on rows of split 0 (train) and 1 (val) only (a guard refuses any other row); on rows of splits 2 and 3 only
  frame counts and reproduction differences of recomputed data (heading check, npz check) are computed.
Exit status: 0 written and every check passed; 1 written and a check failed (listed in meta.json
  checks.failed and printed); 2 nothing written (a trial failed, the row mapping or another structural check
  failed, the environment or the output directory was refused).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import resource  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

import camargo_io as C  # noqa: E402
import convert_trial as CT  # noqa: E402
import evaluate as E  # noqa: E402
import grf_wrench as G  # noqa: E402
import make_dataset_a7 as M7  # noqa: E402
from physics_layer import PhysicsModel, TARGETS  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
DATASET_DEFAULT = os.path.join(PROJECT, "camargo_data", "dataset_a7")
OUT_DEFAULT = os.path.join(PROJECT, "camargo_data", "balance_a10")
SCHEMA = "balance_a10"
OSIM_VERSION = "4.5.2"
PELVIS = ("pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz")
LUMBAR = ("lumbar_extension", "lumbar_bending", "lumbar_rotation")
COMPONENTS = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
G0 = 9.80665                     # m/s^2, the g of dataset_v1 / dataset_a7 (BW = mass_model * G0)
SPLITS = (("train", 0), ("val", 1), ("test_primary", 2), ("test_secondary", 3), ("excluded", -1))
SPLIT_NAME = {c: s for s, c in SPLITS}
DIAG_SPLITS = (0, 1)             # A10 item 7(a): w* against the measured wrench on train and val rows only
MODE_CODE = {m: i for i, m in enumerate(C.MODES)}
TOL = dict(npz=1e-3, pelvis_rows=1e-9, heading_bw=1e-5, mass_kg=1e-9, force_part_n=1e-6)
OUT_FILES = ("w_star.npy", "flags.npz", "lumbar.json", "meta.json")
FLAG_KEYS = ("S1", "S2", "finite_wstar", "air_l_ss", "air_l")
RW_KEYS = ("w_filt", "known_filt", "stance_r", "air_l_ss", "fsr_l", "on_plate_l", "mixed", "treadmill")
SEC_PER_TRIAL, SEC_PER_FRAME = 0.6, 40e-6   # task cost model (probe: ~0.5-0.8 s load, 39 us/frame)
CHUNK = 1 << 20


# --------------------------------------------------------------------------------------------
# the balance and the frame
# --------------------------------------------------------------------------------------------
def balance_solve(Bp, tau0p):
    """w* = -Bp^-1 tau0p frame by frame (Bp (n,6,6), tau0p (n,6)).  Returns (w (n,6) float64 with NaN rows
    where Bp or tau0p is not finite or Bp is singular, number of non-finite inputs, number of singular)."""
    Bp = np.asarray(Bp, dtype=np.float64)
    tau0p = np.asarray(tau0p, dtype=np.float64)
    n = tau0p.shape[0]
    w = np.full((n, 6), np.nan)
    ok = np.isfinite(Bp).all(axis=(1, 2)) & np.isfinite(tau0p).all(axis=1)
    idx = np.flatnonzero(ok)
    n_sing = 0
    if idx.size:
        try:  # numpy >= 2: b must be (..., 6, 1) to be solved per frame
            w[idx] = -np.linalg.solve(Bp[idx], tau0p[idx][:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            for k in idx:
                try:
                    w[k] = -np.linalg.solve(Bp[k], tau0p[k])
                except np.linalg.LinAlgError:
                    n_sing += 1
    w[~np.isfinite(w).all(axis=1)] = np.nan
    return w, int((~ok).sum()), n_sing


def heading_wrench(w, psi, body_weight_n):
    """blockdiag(R, R)^T w / body_weight_n, R = make_dataset_a7.rot_y(psi) (A9 item 2), float64."""
    w = np.asarray(w, dtype=np.float64)
    R = M7.rot_y(np.asarray(psi, dtype=np.float64))
    return np.concatenate([np.einsum("nji,nj->ni", R, w[:, :3]),
                           np.einsum("nji,nj->ni", R, w[:, 3:])], axis=1) / float(body_weight_n)


def _bool_n(rw, key, n):
    v = rw.get(key)
    if not isinstance(v, np.ndarray) or v.dtype != np.bool_ or v.shape != (n,):
        raise TypeError(f"right_wrench()['{key}'] is not a bool ({n},) array: {type(v).__name__} "
                        f"{getattr(v, 'dtype', None)} {getattr(v, 'shape', None)}")
    return v


# --------------------------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------------------------
_W = {}


def _init(ds):
    _W.clear()
    _W.update(ab=None, pm=None, n_models=0,
              wbw=np.load(os.path.join(ds, "w_bw.npy"), mmap_mode="r", allow_pickle=False))


def _model(ab):
    """PhysicsModel of subject ab, built once per subject per worker (the last one is kept)."""
    if _W["ab"] != ab:
        _W["pm"] = _W["ab"] = None
        _W["pm"] = PhysicsModel(C.model_path(ab))
        _W["ab"] = ab
        _W["n_models"] += 1
        return _W["pm"], True
    return _W["pm"], False


def _trial(job):
    ab, mode, stem = job["subject"], job["mode"], job["trial"]
    a, nf = job["start_row"], job["n_frames"]
    res = dict(trial_id=job["trial_id"], subject=ab, mode=mode, trial=stem, status="ok")
    tm = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tic = time.perf_counter()
        pm, built = _model(ab)
        tm["model"] = time.perf_counter() - tic
        # ---- convert_trial.convert_trial, argument for argument (A9 pipeline; A10 item 4)
        tic = time.perf_counter()
        tr = C.load_trial(ab, mode, stem)
        tm["load"] = time.perf_counter() - tic
        t = tr["t"]
        n = int(t.size)
        if n != nf:
            raise RuntimeError(f"ik has {n} frames, trials.csv n_frames is {nf} (row mapping)")
        tic = time.perf_counter()
        r = pm.run_ik_table(tr["ik"], CT.CUTOFF_HZ)
        tm["physics"] = time.perf_counter() - tic
        if r["t"].shape != t.shape or np.max(np.abs(r["t"] - t)) > 0:
            raise RuntimeError("physics_layer returned a different time vector")
        tic = time.perf_counter()
        fp, mk = tr["fp"], tr["markers"]
        fpd = G.plates_at(fp, t)
        contacts = G.plate_contacts(fp, mk, t, fpd=fpd)
        ity = pm.coord_names.index("pelvis_ty")
        rw = G.right_wrench(fp, mk, t, r["p_ref"], mode=mode, contacts=contacts,
                            demand_y=r["tau0"][:, ity],
                            body_weight=pm.mass * float(np.linalg.norm(pm.g)),  # A4
                            partial_bw=(G.PARTIAL_BW_LEVELGROUND if mode == "levelground"
                                        else G.PARTIAL_BW))  # A5: 0.05 BW on level ground, else 0.15
        tm["wrench"] = time.perf_counter() - tic

        # ---- the pelvis balance (A10 item 2)
        tic = time.perf_counter()
        names = list(pm.coord_names)
        ip = [names.index(c) for c in PELVIS]
        if ip != list(range(6)):
            raise RuntimeError(f"pelvis coordinates at indices {ip}, expected 0-5 in the order {PELVIS}")
        Bp = np.asarray(r["B"][:, ip, :], dtype=np.float64)
        tau0p = np.asarray(r["tau0"][:, ip], dtype=np.float64)
        w_lab, n_bad_in, n_sing = balance_solve(Bp, tau0p)
        fin = np.isfinite(w_lab).all(axis=1)
        fin_in = np.isfinite(Bp).all(axis=(1, 2))
        cond = np.linalg.cond(Bp[fin_in]) if fin_in.any() else np.array([np.nan])
        bw_n = pm.mass * G0
        psi = np.asarray(r["q"][:, names.index("pelvis_rotation")], dtype=np.float64)
        w_h = heading_wrench(w_lab, psi, bw_n)
        w_h[~fin] = np.nan
        tm["balance"] = time.perf_counter() - tic

        # ---- contact sets (A10 item 4)
        tic = time.perf_counter()
        miss = [k for k in RW_KEYS if k not in rw]
        if miss:
            raise KeyError(f"right_wrench() returned no {miss}")
        stance_r = _bool_n(rw, "stance_r", n)
        air_l_ss = _bool_n(rw, "air_l_ss", n)
        on_l = _bool_n(rw, "on_plate_l", n)
        mixed = _bool_n(rw, "mixed", n)
        if bool(rw["treadmill"]) != (mode == "treadmill"):
            raise RuntimeError(f"right_wrench() treadmill={rw['treadmill']} for mode {mode}")
        if mode == "treadmill":
            if rw["fsr_l"] is not None:
                raise RuntimeError("right_wrench()['fsr_l'] is not None on the treadmill")
            air_l = ~on_l & ~mixed
        else:
            air_l = ~_bool_n(rw, "fsr_l", n) & ~on_l & ~mixed
        valid_re = np.asarray(G.valid_mask(np.asarray(rw["known_filt"], dtype=bool), tr["label"], t),
                              dtype=bool)

        # ---- checks (A10 item 8): heading conversion against the dataset's w_bw, pelvis rows, force part
        wbw = np.asarray(_W["wbw"][a:a + n], dtype=np.float64)
        wf_h = heading_wrench(rw["w_filt"], psi, bw_n)
        fd, fr = np.isfinite(wbw).all(axis=1), np.isfinite(wf_h).all(axis=1)
        both = fd & fr
        dh = np.abs(wf_h[both] - wbw[both]).max(axis=1) if both.any() else np.zeros(0)
        dh_st = dh[stance_r[both]] if both.any() else np.zeros(0)
        chk = dict(
            pelvis_F_dev=float(np.max(np.abs(Bp[:, 3:6, 0:3] + np.eye(3)))),
            pelvis_M_dev=float(np.max(np.abs(Bp[:, 3:6, 3:6]))),
            force_part_dev=float(np.max(np.abs(w_lab[fin, 0:3] - tau0p[fin, 3:6]))) if fin.any() else 0.0,
            cond_max=float(np.max(cond)), cond_median=float(np.median(cond)),
            n_nonfinite_input=n_bad_in, n_singular=n_sing, n_nonfinite_w=int((~fin).sum()),
            heading_max=float(dh.max()) if dh.size else 0.0,
            heading_max_stance=float(dh_st.max()) if dh_st.size else 0.0,
            heading_rows=int(both.sum()), heading_nan_mismatch=int((fd != fr).sum()),
            air_l_ss_not_air_l=int((air_l_ss & ~air_l).sum()),
            mass_model=float(pm.mass))
        if job["npz_check"]:
            it = [pm.target_idx[nm] for nm in TARGETS]
            with np.load(CT.npz_path(ab, mode, stem), allow_pickle=False) as z:
                zt, zB, zp = z["tau0"], z["B"], z["p_ref"]
                zw, zs, zv = z["w_filt"], z["stance_r"], z["valid"]
            if zt.shape != r["tau0"].shape or zB.shape != (n, 3, 6) or zp.shape != (n, 3):
                raise RuntimeError(f"npz shapes {zt.shape} {zB.shape} {zp.shape} differ from the recomputation")
            wf = np.asarray(rw["w_filt"], dtype=np.float64)
            fz, fw = np.isfinite(zw).all(axis=1), np.isfinite(wf).all(axis=1)
            res["npz"] = dict(
                tau0=float(np.max(np.abs(r["tau0"] - zt))),
                B=float(np.max(np.abs(r["B"][:, it, :] - zB))),
                p_ref=float(np.max(np.abs(r["p_ref"] - zp))),
                w_filt=float(np.max(np.abs(wf[fz & fw] - zw[fz & fw]))) if (fz & fw).any() else 0.0,
                w_filt_nan_mismatch=int((fz != fw).sum()),
                stance_r_mismatch=int((zs != stance_r).sum()), valid_mismatch=int((zv != valid_re).sum()))
        L = np.asarray(r["q"][:, [names.index(c) for c in LUMBAR]], dtype=np.float64)
        mu = L.mean(axis=0)
        res["lumbar"] = dict(n=n, mean=mu.tolist(), m2=((L - mu) ** 2).sum(axis=0).tolist(),
                             min=L.min(axis=0).tolist(), max=L.max(axis=0).tolist())
        tm["checks"] = time.perf_counter() - tic
        res.update(n=n, model_built=bool(built), checks=chk)
        res["arrays"] = dict(w_h=w_h.astype(np.float32), finite=fin, air_l_ss=np.array(air_l_ss, dtype=bool),
                             air_l=np.asarray(air_l, dtype=bool), stance_r=np.array(stance_r, dtype=bool),
                             valid=valid_re)
    res["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught]
    res["timings"] = tm
    return res


def _vm_hwm_kb():
    """Peak RSS of this process image (VmHWM; resets at exec, unlike ru_maxrss, which keeps the forked parent's)."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _task(jobs):
    out = []
    for job in jobs:
        tic = time.perf_counter()
        try:
            res = _trial(job)
        except Exception as exc:
            res = dict(trial_id=job["trial_id"], subject=job["subject"], mode=job["mode"], trial=job["trial"],
                       status="error", reason=f"{type(exc).__name__}: {exc}"[:500].replace("\n", " "),
                       traceback=traceback.format_exc()[-4000:])
        res["seconds"] = time.perf_counter() - tic
        out.append(res)
    return dict(results=out, pid=os.getpid(), n_models=_W.get("n_models", 0),
                maxrss_kb=_vm_hwm_kb(),
                maxrss_children_kb=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                flags=dict(isolated=sys.flags.isolated, dont_write_bytecode=sys.flags.dont_write_bytecode))


# --------------------------------------------------------------------------------------------
# parent helpers
# --------------------------------------------------------------------------------------------
def _say(msg=""):
    print(msg, flush=True)


def _utc(t=None):
    t = time.time() if t is None else t
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _digest(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def _clean(o):
    """JSON-safe copy: numpy scalars and arrays to Python, NaN and inf to None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


def _write_json(path, obj):
    text = json.dumps(_clean(obj), indent=1, allow_nan=False)
    with open(path, "w") as fh:
        fh.write(text + "\n")


def authored_texts(meta, lumbar):
    """The texts this script writes itself (not paths, versions or quoted library warnings), for
    evaluate.check_wording (A10 items 8 and 10)."""
    return [meta["source"], meta["diagnostics"]["what"], lumbar["source"], lumbar["frames"]] + list(
        meta["definitions"].values()) + [v["text"] for v in meta["checks"]["items"].values()]


def read_trials(path):
    out = []
    with open(path, newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            out.append(dict(trial_id=int(r["trial_id"]), subject=r["subject"], mode=r["mode"], trial=r["trial"],
                            mass_model=float(r["mass_model"]), n_frames=int(r["n_frames"]),
                            start_row=int(r["start_row"]), trial_split=r["trial_split"], row=i))
    return out


def npz_check_ids(sel, m):
    """M trials per mode, evenly spaced over the selected trials of that mode (all when fewer)."""
    ids = set()
    if m <= 0:
        return ids
    for mode in C.MODES:
        tid = [t["trial_id"] for t in sel if t["mode"] == mode]
        if tid:
            pos = np.unique(np.round(np.linspace(0, len(tid) - 1, min(m, len(tid)))).astype(int))
            ids |= {tid[p] for p in pos}
    return ids


def make_tasks(sel, workers, npz_ids):
    """Consecutive trials of one subject per task, about total cost / (10 workers) seconds each."""
    cost = [SEC_PER_TRIAL + SEC_PER_FRAME * t["n_frames"] for t in sel]
    target = max(3.0, sum(cost) / (10.0 * max(workers, 1)))
    tasks, cur, cur_cost, cur_ab = [], [], 0.0, None
    for t, c in zip(sel, cost):
        if cur and (t["subject"] != cur_ab or cur_cost + c > target):
            tasks.append(cur)
            cur, cur_cost = [], 0.0
        cur.append(dict(trial_id=t["trial_id"], subject=t["subject"], mode=t["mode"], trial=t["trial"],
                        start_row=t["start_row"], n_frames=t["n_frames"], npz_check=t["trial_id"] in npz_ids))
        cur_cost += c
        cur_ab = t["subject"]
    if cur:
        tasks.append(cur)
    return tasks, target


def combine_lumbar(stats):
    """Pooled n, mean, population std, min, max of per-trial (n, mean, m2, min, max) (Chan et al.)."""
    n, mean, m2 = 0, np.zeros(3), np.zeros(3)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for s in stats:
        nb, mb, m2b = s["n"], np.asarray(s["mean"]), np.asarray(s["m2"])
        if nb == 0:
            continue
        d = mb - mean
        tot = n + nb
        mean = mean + d * nb / tot
        m2 = m2 + m2b + d ** 2 * n * nb / tot
        n = tot
        lo = np.minimum(lo, s["min"])
        hi = np.maximum(hi, s["max"])
    if n == 0:
        return dict(n_frames=0)
    out = dict(n_frames=int(n))
    for j, c in enumerate(LUMBAR):
        out[c] = dict(min=float(lo[j]), max=float(hi[j]), mean=float(mean[j]), std=float(math.sqrt(m2[j] / n)),
                      range=float(hi[j] - lo[j]))
    out["constant"] = bool(all(hi[j] == lo[j] for j in range(3)))
    return out


def _err_stats(w_star, W, idx, n_base):
    """RMSE, bias of w*_h - w_bw and RMS of w_bw per component over rows idx (float64, in chunks)."""
    n = int(idx.size)
    se, sm, s2 = np.zeros(6), np.zeros(6), np.zeros(6)
    for i in range(0, n, CHUNK):
        j = idx[i:i + CHUNK]
        ws = np.asarray(w_star[j], dtype=np.float64)
        wb = np.asarray(W[j], dtype=np.float64)
        if not (np.isfinite(ws).all() and np.isfinite(wb).all()):
            raise RuntimeError("non-finite w* or w_bw on a frame of a contact set")
        e = ws - wb
        se += (e ** 2).sum(axis=0)
        sm += e.sum(axis=0)
        s2 += (wb ** 2).sum(axis=0)
    if n == 0:
        return dict(n=0, share=0.0 if n_base else None)
    return dict(n=n, share=n / n_base if n_base else None,
                rmse=dict(zip(COMPONENTS, np.sqrt(se / n).tolist())),
                bias=dict(zip(COMPONENTS, (sm / n).tolist())),
                rms_w_bw=dict(zip(COMPONENTS, np.sqrt(s2 / n).tolist())))


def wstar_diagnostics(w_star, W, split, mode, base, sets):
    """A10 item 7(a): w*_h against the measured w_bw per split (train and val ONLY) and mode, on the frames
    of each contact set; base = covered & usable & stance.  A guard refuses any row outside DIAG_SPLITS."""
    out = {}
    for code in DIAG_SPLITS:
        in_split = base & (split == code)
        d_split = {}
        for mname, mcode in (("treadmill", MODE_CODE["treadmill"]), ("levelground", MODE_CODE["levelground"]),
                             ("all", None)):
            m = in_split if mcode is None else in_split & (mode == mcode)
            n_base = int(m.sum())
            d = dict(usable_stance=n_base)
            for sname, S in sets.items():
                idx = np.flatnonzero(m & S)
                if idx.size and not np.isin(split[idx], DIAG_SPLITS).all():
                    raise RuntimeError("blinding guard: a diagnostic row outside the train and val splits")
                d[sname] = _err_stats(w_star, W, idx, n_base)
            d_split[mname] = d
        out[SPLIT_NAME[code]] = d_split
    return out


def provenance():
    mods = (("balance_a10.py", os.path.abspath(__file__)), ("physics_layer.py", sys.modules["physics_layer"].__file__),
            ("grf_wrench.py", G.__file__), ("convert_trial.py", CT.__file__), ("camargo_io.py", C.__file__),
            ("make_dataset_a7.py", M7.__file__), ("evaluate.py", E.__file__),
            ("mcos_table.py", os.path.join(HERE, "mcos_table.py")))
    out = {}
    for name, p in mods:
        p = os.path.abspath(p)
        try:
            out[name] = dict(path=p, modified_utc=_utc(os.stat(p).st_mtime), sha256=_digest(p, "sha256"))
        except OSError as e:
            out[name] = dict(path=p, error=str(e))
    return out


def _fmt(x, f="{:.4f}"):
    return "nan" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f.format(x)


def print_summary(meta, lumbar):
    c = meta["checks"]
    _say("\n== counts per split (frames of the processed trials)")
    _say(f"{'split':15s} {'rows':>10s} {'usable':>10s} {'us.stance':>10s} {'S1':>9s} {'S2':>9s} "
         f"{'nonfin_w*':>9s} {'stance_mis':>10s} {'valid_mis':>9s}")
    for s, _ in SPLITS + (("all", None),):
        k = meta["counts"]["by_split"][s] if s != "all" else meta["counts"]["all"]
        _say(f"{s:15s} {k['rows']:10d} {k['usable']:10d} {k['usable_stance']:10d} {k['S1']:9d} {k['S2']:9d} "
             f"{k['nonfinite_wstar_usable_stance']:9d} {k['stance_mismatch']:10d} {k['valid_mismatch']:9d}")
    _say("\n== checks (A10 item 8, builder part)")
    for name, v in c["items"].items():
        _say(f"  {'PASS' if v['pass'] else 'FAIL'}  {name}: {v['text']}")
    if meta.get("npz_check", {}).get("trials"):
        _say("  npz check per trial (max abs diff: tau0 N m|N, B, p_ref m, w_filt N|N m; mismatching frames):")
        for row in meta["npz_check"]["trials"]:
            _say(f"    {row['subject']} {row['mode']:11s} {row['trial']:30s} tau0 {row['tau0']:.2e} B {row['B']:.2e} "
                 f"p_ref {row['p_ref']:.2e} w_filt {row['w_filt']:.2e} nan/stance/valid "
                 f"{row['w_filt_nan_mismatch']}/{row['stance_r_mismatch']}/{row['valid_mismatch']}")
    _say("\n== diagnostics, A10 item 7(a): w*_h against w_bw (train and val only; BW, BW m)")
    for s, dm in meta["diagnostics"]["by_split_mode"].items():
        for m, d in dm.items():
            if not d["usable_stance"]:
                continue
            _say(f"  {s:5s} {m:11s} usable stance {d['usable_stance']:9d}; S1 {d['S1']['n']:8d} "
                 f"(share {_fmt(d['S1']['share'], '{:.3f}')}), S2 {d['S2']['n']:8d} (share {_fmt(d['S2']['share'], '{:.3f}')})")
            for sn in ("S1", "S2"):
                e = d[sn]
                if not e["n"]:
                    continue
                _say(f"      {sn} RMSE " + " ".join(f"{k} {_fmt(e['rmse'][k])}" for k in COMPONENTS)
                     + " | RMS w_bw " + " ".join(f"{_fmt(e['rms_w_bw'][k])}" for k in COMPONENTS))
                _say(f"      {sn} bias " + " ".join(f"{k} {_fmt(e['bias'][k], '{:+.4f}')}" for k in COMPONENTS))
    _say("\n== lumbar coordinates of r['q'] (rad), per mode over every frame of the processed trials")
    for m, d in lumbar["by_mode"].items():
        if not d.get("n_frames"):
            continue
        _say(f"  {m:11s} {d['n_frames']:9d} frames, constant {d['constant']}: " + "; ".join(
            f"{k} min {d[k]['min']:+.3e} max {d[k]['max']:+.3e} std {d[k]['std']:.3e}" for k in LUMBAR))
    tmg = meta["timings"]
    _say(f"\n== timings: total {tmg['total_s']:.1f} s wall (setup {tmg['setup_s']:.1f}, pool {tmg['pool_s']:.1f}, "
         f"post {tmg['post_s']:.1f}, write {tmg['write_s']:.1f}); worker sums: "
         + ", ".join(f"{k} {v:.0f} s" for k, v in tmg["worker_sum_s"].items())
         + f"; physics {tmg['physics_us_per_frame']:.1f} us/frame; {tmg['n_tasks']} tasks, "
         f"{tmg['n_models_built']} models built; peak RSS worker {tmg['peak_rss_worker_mb']:.0f} MB, decoder "
         f"{tmg['peak_rss_decoder_mb']:.0f} MB")


# --------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="A10 builder: kinematic wrench w* and contact sets S1/S2")
    ap.add_argument("--dataset", default=DATASET_DEFAULT)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--trials", type=int, default=None, metavar="K", help="first K trials of trials.csv (tests)")
    ap.add_argument("--npz-check", type=int, default=3, metavar="M", help="trials per mode compared with the npz")
    ap.add_argument("--trial-table", default=None, metavar="CSV", help="per-trial counts, checks and timings")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    t_start = time.time()
    started = _utc(t_start)
    prov = provenance()   # hashed at startup: the code that runs
    if a.workers < 1 or (a.trials is not None and a.trials < 1) or a.npz_check < 0:
        _say("refused: --workers and --trials must be >= 1, --npz-check >= 0")
        return 2
    try:
        import opensim
        osim_version = opensim.GetVersionAndDate()
    except Exception as exc:
        _say(f"refused: OpenSim cannot be imported ({exc!r}); run this in the camargo_osim environment")
        return 2
    if not str(osim_version).startswith(f"version {OSIM_VERSION}"):
        _say(f"refused: OpenSim {osim_version!r}, expected {OSIM_VERSION} (camargo_osim)")
        return 2
    ds = os.path.abspath(a.dataset)
    out = os.path.abspath(a.out)
    partial = out + ".partial"
    if os.path.exists(out):
        try:
            with open(os.path.join(out, "meta.json")) as fh:
                old_schema = json.load(fh).get("schema")
        except Exception:
            old_schema = None
        if not a.overwrite or old_schema != SCHEMA:
            _say(f"refused: {out} exists" + (" (use --overwrite)" if old_schema == SCHEMA
                                             else " and is not a balance_a10 directory"))
            return 2
    if os.path.exists(partial):
        extra = [f for f in os.listdir(partial) if f not in OUT_FILES]
        if extra:
            _say(f"refused: {partial} holds files this script does not write: {extra[:5]}")
            return 2
        shutil.rmtree(partial)

    # ---- dataset
    with open(os.path.join(ds, "meta.json")) as fh:
        dmeta = json.load(fh)
    want_codes = {s: c for s, c in SPLITS}
    if dmeta.get("schema_version") != "dataset_v1" or dmeta["split_definition"]["split_codes"] != want_codes:
        _say(f"refused: {ds} is not a dataset_v1 build with the split codes {want_codes}")
        return 2
    if (dmeta.get("wrench_frame") or {}).get("frame") != "pelvis heading":
        _say(f"refused: {ds}: w_bw is not in the pelvis-heading frame (meta.wrench_frame)")
        return 2
    if dmeta.get("modes") != list(C.MODES):
        _say(f"refused: {ds}: modes {dmeta.get('modes')} differ from {list(C.MODES)}")
        return 2
    N = int(dmeta["counts"]["n_frames"])
    trials = read_trials(os.path.join(ds, "trials.csv"))
    with np.load(os.path.join(ds, "frames.npz"), allow_pickle=False) as fr:
        valid = fr["valid"].astype(bool)
        stance = fr["stance"].astype(bool)
        split = fr["split"].astype(np.int8)
        mode = fr["mode"].astype(np.int8)
        trial_id = fr["trial_id"].astype(np.int32)
        subj = fr["subj"].astype(np.int16)
    Y = np.load(os.path.join(ds, "Y.npy"), mmap_mode="r", allow_pickle=False)
    W = np.load(os.path.join(ds, "w_bw.npy"), mmap_mode="r", allow_pickle=False)
    struct = []   # structural problems: nothing is written
    for nm, arr in (("valid", valid), ("stance", stance), ("split", split), ("mode", mode), ("trial_id", trial_id),
                    ("subj", subj)):
        if arr.shape != (N,):
            struct.append(f"frames.npz {nm} has shape {arr.shape}, expected ({N},)")
    if Y.shape != (N, 3) or W.shape != (N, 6):
        struct.append(f"Y {Y.shape} / w_bw {W.shape}, expected ({N}, 3) / ({N}, 6)")
    # row mapping of every trial (A10 item 8)
    T = len(trials)
    tids = np.array([t["trial_id"] for t in trials], dtype=np.int64)
    starts = np.array([t["start_row"] for t in trials], dtype=np.int64)
    nfr = np.array([t["n_frames"] for t in trials], dtype=np.int64)
    rowmap = dict(n_trials=T, ids_are_row_numbers=bool(np.array_equal(tids, np.arange(T))),
                  contiguous=bool(T > 0 and starts[0] == 0 and np.array_equal(starts[1:], starts[:-1] + nfr[:-1])
                                  and int(starts[-1] + nfr[-1]) == N and (nfr > 0).all()))
    if not struct and rowmap["ids_are_row_numbers"] and rowmap["contiguous"]:
        exp = np.repeat(np.arange(T, dtype=np.int32), nfr)
        bad_t = exp != trial_id
        rowmap["trial_id_mismatch_rows"] = int(bad_t.sum())
        rowmap["trial_id_mismatch_trials"] = int(np.unique(exp[bad_t]).size)
        del exp, bad_t
        exp = np.repeat(np.array([MODE_CODE[t["mode"]] for t in trials], dtype=np.int8), nfr)
        rowmap["mode_mismatch_rows"] = int((exp != mode).sum())
        exp = np.repeat(np.array([int(t["subject"][2:]) for t in trials], dtype=np.int16), nfr)
        rowmap["subj_mismatch_rows"] = int((exp != subj).sum())
        del exp
        if rowmap["trial_id_mismatch_rows"] or rowmap["mode_mismatch_rows"] or rowmap["subj_mismatch_rows"]:
            struct.append(f"row mapping: {rowmap}")
    else:
        struct.append(f"row mapping: trial ids or start rows of trials.csv are not contiguous: {rowmap}")
    del trial_id, subj
    if struct:
        for s in struct:
            _say(f"refused: {s}")
        return 2
    finite_y = np.zeros(N, dtype=bool)
    for i in range(0, N, CHUNK):
        finite_y[i:i + CHUNK] = np.isfinite(Y[i:i + CHUNK]).all(axis=1)
    usable = valid & finite_y
    del finite_y

    sel = trials[:a.trials] if a.trials else list(trials)
    npz_ids = npz_check_ids(sel, a.npz_check)
    tasks, target = make_tasks(sel, a.workers, npz_ids)
    nw = max(1, min(a.workers, len(tasks)))
    _say(f"=== {started} balance_a10: dataset {ds} (created {dmeta.get('created')}), out {out}")
    _say(f"    {len(sel)} of {T} trials ({int(sum(t['n_frames'] for t in sel))} of {N} frames), {len(tasks)} tasks "
         f"(target {target:.1f} s), {nw} workers, npz check on {len(npz_ids)} trials; OpenSim {osim_version}; "
         f"python {platform.python_version()} numpy {np.__version__} at {sys.prefix}")

    # ---- outputs, preallocated; filled from the workers' per-trial arrays
    w_star = np.full((N, 6), np.nan, dtype=np.float32)
    finite_w = np.zeros(N, dtype=bool)
    air_ss = np.zeros(N, dtype=bool)
    air_l = np.zeros(N, dtype=bool)
    covered = np.zeros(N, dtype=bool)
    stance_mis = np.zeros(N, dtype=bool)
    valid_mis = np.zeros(N, dtype=bool)
    t_setup = time.time() - t_start

    results, errors, packs = {}, [], []
    t_pool0 = time.time()
    n_done_frames, n_done, next_pct = 0, 0, 5.0
    total_frames = max(1, int(sum(t["n_frames"] for t in sel)))
    try:
        with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn"), initializer=_init,
                                 initargs=(ds,)) as ex:
            futs = [ex.submit(_task, tk) for tk in tasks]
            for f in as_completed(futs):
                pack = f.result()
                for res in pack.pop("results"):
                    n_done += 1
                    if res["status"] != "ok":
                        errors.append(res)
                        continue
                    tinfo = trials[res["trial_id"]]
                    n = int(res["n"])
                    lo, hi = tinfo["start_row"], tinfo["start_row"] + n
                    if n != tinfo["n_frames"] or covered[lo:hi].any():
                        errors.append(dict(res, status="error", reason=f"row mapping: n {n} vs n_frames "
                                           f"{tinfo['n_frames']} or rows already filled"))
                        res.pop("arrays", None)
                        continue
                    arr = res.pop("arrays")
                    st = stance[lo:hi]
                    w = arr["w_h"]
                    w[~st] = np.nan
                    w_star[lo:hi] = w
                    finite_w[lo:hi] = arr["finite"]
                    air_ss[lo:hi] = arr["air_l_ss"]
                    air_l[lo:hi] = arr["air_l"]
                    stance_mis[lo:hi] = arr["stance_r"] != st
                    valid_mis[lo:hi] = arr["valid"] != valid[lo:hi]
                    covered[lo:hi] = True
                    res["n_stance_mismatch"] = int(stance_mis[lo:hi].sum())
                    res["n_valid_mismatch"] = int(valid_mis[lo:hi].sum())
                    results[res["trial_id"]] = res
                    n_done_frames += n
                packs.append(pack)
                pct = 100.0 * n_done_frames / total_frames
                if pct >= next_pct or n_done == len(sel):
                    _say(f"  [{time.time() - t_pool0:7.1f} s] {n_done}/{len(sel)} trials, {n_done_frames} frames "
                         f"({pct:.1f} %), {len(errors)} errors")
                    while next_pct <= pct:
                        next_pct += 5.0
    except BrokenProcessPool as exc:
        _say(f"refused: a worker process died ({exc!r}); nothing written")
        return 2
    t_pool = time.time() - t_pool0
    if errors:
        _say(f"refused: {len(errors)} trials failed; nothing written. First ones:")
        for e in errors[:5]:
            _say(f"  {e['subject']} {e['mode']} {e['trial']}: {e.get('reason')}")
            if e.get("traceback"):
                _say("    " + e["traceback"].strip().splitlines()[-1][:300])
        return 2

    # ---- sets, counts, checks, diagnostics
    t_post0 = time.time()
    S1 = usable & stance & air_ss & finite_w
    S2 = usable & stance & air_l & finite_w
    us_st = covered & usable & stance
    counts = dict(by_split={})
    for s, code in SPLITS + (("all", None),):
        m = covered if code is None else covered & (split == code)
        k = dict(rows=int(m.sum()), stance=int((m & stance).sum()), usable=int((m & usable).sum()),
                 usable_stance=int((m & us_st).sum()),
                 usable_stance_air_l_ss=int((m & us_st & air_ss).sum()),
                 usable_stance_air_l=int((m & us_st & air_l).sum()),
                 S1=int((m & S1).sum()), S2=int((m & S2).sum()),
                 nonfinite_wstar_usable_stance=int((m & us_st & ~finite_w).sum()),
                 nonfinite_wstar_rows=int((m & ~finite_w).sum()),
                 stance_mismatch=int((m & stance_mis).sum()), valid_mismatch=int((m & valid_mis).sum()))
        if code is None:
            counts["all"] = k
        else:
            counts["by_split"][s] = k
    counts["by_mode"] = {mname: dict(rows=int((covered & (mode == mc)).sum()), S1=int((S1 & (mode == mc)).sum()),
                                     S2=int((S2 & (mode == mc)).sum()),
                                     usable_stance=int((us_st & (mode == mc)).sum()))
                         for mname, mc in MODE_CODE.items()}
    counts["by_split_mode"] = {s: {mname: dict(rows=int((covered & (split == code) & (mode == mc)).sum()),
                                               usable_stance=int((us_st & (split == code) & (mode == mc)).sum()),
                                               S1=int((S1 & (split == code) & (mode == mc)).sum()),
                                               S2=int((S2 & (split == code) & (mode == mc)).sum()))
                                   for mname, mc in MODE_CODE.items() if ((split == code) & (mode == mc)).any()}
                               for s, code in SPLITS}
    R = [results[k] for k in sorted(results)]
    ch = [r["checks"] for r in R]

    def mx(key):
        v = [c[key] for c in ch]
        return float(np.max(v)) if v else 0.0

    def sm(key):
        return int(sum(c[key] for c in ch))

    head_by_mode = {m: float(max(r["checks"]["heading_max"] for r in R if r["mode"] == m))
                    for m in C.MODES if any(r["mode"] == m for r in R)}   # modes with processed trials
    mass_dev = float(max([abs(r["checks"]["mass_model"] - trials[r["trial_id"]]["mass_model"]) for r in R],
                         default=0.0))
    npz_rows = [dict(trial_id=r["trial_id"], subject=r["subject"], mode=r["mode"], trial=r["trial"], **r["npz"])
                for r in R if "npz" in r]
    npz_by_mode = {m: {k: float(max([x[k] for x in npz_rows if x["mode"] == m], default=float("nan")))
                       for k in ("tau0", "B", "p_ref", "w_filt")} for m in C.MODES}
    fin_pattern_ok = True
    fin_expect = stance & finite_w & covered
    for i in range(0, N, CHUNK):
        if not np.array_equal(np.isfinite(w_star[i:i + CHUNK]).all(axis=1), fin_expect[i:i + CHUNK]):
            fin_pattern_ok = False
            break
    del fin_expect
    items = {}

    def item(name, ok, text, **values):
        items[name] = dict(pass_=bool(ok), text=text, values=values)

    item("row_mapping", True,
         f"{T} trials, start rows contiguous, frames.npz trial_id/mode/subj equal on every mapped row "
         f"(mismatching rows {rowmap['trial_id_mismatch_rows']}/{rowmap['mode_mismatch_rows']}/"
         f"{rowmap['subj_mismatch_rows']}); ik frames == n_frames for all {len(R)} processed trials",
         n_processed=len(R), **rowmap)
    item("stance_mismatch", counts["all"]["stance_mismatch"] == 0,
         f"{counts['all']['stance_mismatch']} rows where frames.npz stance != right_wrench stance_r (expected 0)",
         rows=counts["all"]["stance_mismatch"])
    item("valid_mismatch", counts["all"]["valid_mismatch"] == 0,
         f"{counts['all']['valid_mismatch']} rows where frames.npz valid != valid_mask(known_filt) (expected 0)",
         rows=counts["all"]["valid_mismatch"])
    item("heading_conversion", mx("heading_max") <= TOL["heading_bw"] and sm("heading_nan_mismatch") == 0,
         f"max |blockdiag(R,R)^T w_filt/(m g) - w_bw| {mx('heading_max'):.3e} BW over {sm('heading_rows')} rows "
         f"with finite w_bw ({mx('heading_max_stance'):.3e} on stance rows; per mode "
         + ", ".join(f"{m} {v:.2e}" for m, v in head_by_mode.items())
         + f"); rows finite in only one of them {sm('heading_nan_mismatch')}; tolerance {TOL['heading_bw']:g}",
         max_bw=mx("heading_max"), max_bw_stance_rows=mx("heading_max_stance"), rows=sm("heading_rows"),
         rows_finite_in_one_only=sm("heading_nan_mismatch"), max_bw_by_mode=head_by_mode, tolerance=TOL["heading_bw"])
    item("pelvis_translation_rows", max(mx("pelvis_F_dev"), mx("pelvis_M_dev")) <= TOL["pelvis_rows"],
         f"max |B[pelvis_t*, F] + I| {mx('pelvis_F_dev'):.1e}, max |B[pelvis_t*, M]| {mx('pelvis_M_dev'):.1e} "
         f"(tolerance {TOL['pelvis_rows']:g})", max_force_block_dev=mx("pelvis_F_dev"),
         max_moment_block_dev=mx("pelvis_M_dev"), tolerance=TOL["pelvis_rows"])
    item("force_part", mx("force_part_dev") <= TOL["force_part_n"],
         f"max |w*[F] - tau0[pelvis_t*]| {mx('force_part_dev'):.2e} N (tolerance {TOL['force_part_n']:g})",
         max_n=mx("force_part_dev"), tolerance=TOL["force_part_n"])
    item("mass_model", mass_dev <= TOL["mass_kg"],
         f"max |pm.mass - trials.csv mass_model| {mass_dev:.1e} kg (tolerance {TOL['mass_kg']:g})",
         max_kg=mass_dev, tolerance=TOL["mass_kg"])
    if npz_rows:
        worst = max(max(x["tau0"], x["B"], x["p_ref"]) for x in npz_rows)
        mism = sum(x["stance_r_mismatch"] + x["valid_mismatch"] + x["w_filt_nan_mismatch"] for x in npz_rows)
        item("npz_recompute", worst <= TOL["npz"] and mism == 0,
             f"{len(npz_rows)} trials: max abs diff tau0 {max(x['tau0'] for x in npz_rows):.2e}, "
             f"B {max(x['B'] for x in npz_rows):.2e}, p_ref {max(x['p_ref'] for x in npz_rows):.2e}, "
             f"w_filt {max(x['w_filt'] for x in npz_rows):.2e}; stance/valid/w_filt-NaN mismatches {mism} "
             f"(tolerance {TOL['npz']:g})", n_trials=len(npz_rows), tau0=max(x["tau0"] for x in npz_rows),
             B=max(x["B"] for x in npz_rows), p_ref=max(x["p_ref"] for x in npz_rows),
             w_filt=max(x["w_filt"] for x in npz_rows), mismatching_frames=mism, tolerance=TOL["npz"])
    else:
        item("npz_recompute", a.npz_check == 0, "not run (--npz-check 0)")
    item("balance_solve", True,
         f"non-finite w* on {sm('n_nonfinite_w')} frames ({sm('n_nonfinite_input')} non-finite inputs, "
         f"{sm('n_singular')} singular B_p); cond(B_p) max {mx('cond_max'):.2f}, largest per-trial median "
         f"{mx('cond_median'):.2f}", nonfinite_w=sm("n_nonfinite_w"), nonfinite_input=sm("n_nonfinite_input"),
         singular=sm("n_singular"), cond_max=mx("cond_max"), cond_median_max=mx("cond_median"))
    item("S1_subset_S2", not (S1 & ~S2).any() and sm("air_l_ss_not_air_l") == 0,
         f"S1 & ~S2 on {int((S1 & ~S2).sum())} rows; air_l_ss & ~air_l on {sm('air_l_ss_not_air_l')} frames",
         rows=int((S1 & ~S2).sum()), air_l_ss_not_air_l=sm("air_l_ss_not_air_l"))
    item("w_star_finite_pattern", fin_pattern_ok, "isfinite(w_star).all(1) == stance & finite_wstar on every row")
    n_warn = sum(len(r["warnings"]) for r in R)
    t_diag0 = time.time()
    diag = wstar_diagnostics(w_star, W, split, mode, us_st, {"S1": S1, "S2": S2})
    t_diag = time.time() - t_diag0
    lumbar = dict(
        source="PRE_SPEC.md Amendment A10 item 2 (range of the three lumbar coordinates over the trials)",
        units="rad", frames="every frame of every processed trial; q of PhysicsModel.run_ik_table (6 Hz)",
        by_mode={m: combine_lumbar([r["lumbar"] for r in R if r["mode"] == m]) for m in C.MODES},
        all=combine_lumbar([r["lumbar"] for r in R]))
    lumbar["constant_in_every_mode"] = bool(all(d.get("constant", True) for d in lumbar["by_mode"].values()))
    t_post = time.time() - t_post0

    # ---- write
    t_w0 = time.time()
    os.makedirs(partial)
    np.save(os.path.join(partial, "w_star.npy"), w_star)
    flags = dict(S1=S1, S2=S2, finite_wstar=finite_w, air_l_ss=air_ss, air_l=air_l)
    with open(os.path.join(partial, "flags.npz"), "wb") as fh:
        np.savez(fh, **flags)
    chk_w = np.load(os.path.join(partial, "w_star.npy"), mmap_mode="r", allow_pickle=False)
    reload_ok = chk_w.shape == (N, 6) and chk_w.dtype == np.float32
    for i in range(0, N, CHUNK):
        if not reload_ok:
            break
        reload_ok = np.array_equal(np.asarray(chk_w[i:i + CHUNK]), w_star[i:i + CHUNK], equal_nan=True)
    del chk_w
    with np.load(os.path.join(partial, "flags.npz"), allow_pickle=False) as z:
        reload_ok = reload_ok and sorted(z.files) == sorted(FLAG_KEYS) and all(
            z[k].dtype == np.bool_ and np.array_equal(z[k], v) for k, v in flags.items())
    item("written_files", reload_ok, "w_star.npy and flags.npz reloaded and equal to the computed arrays")
    failed = [k for k, v in items.items() if not v["pass_"]]
    for v in items.values():
        v["pass"] = v.pop("pass_")
    _write_json(os.path.join(partial, "lumbar.json"), lumbar)
    worker_sum = {k: float(sum(r["timings"].get(k, 0.0) for r in R))
                  for k in ("model", "load", "physics", "wrench", "balance", "checks")}
    worker_sum["trial"] = float(sum(r["seconds"] for r in R))
    n_frames_done = int(sum(r["n"] for r in R))
    problems = []
    for r in R:
        c = r["checks"]
        why = []
        if r["n_stance_mismatch"]:
            why.append(f"stance mismatch {r['n_stance_mismatch']}")
        if r["n_valid_mismatch"]:
            why.append(f"valid mismatch {r['n_valid_mismatch']}")
        if c["heading_max"] > TOL["heading_bw"] or c["heading_nan_mismatch"]:
            why.append(f"heading {c['heading_max']:.2e} BW, NaN pattern {c['heading_nan_mismatch']}")
        if c["n_nonfinite_w"]:
            why.append(f"non-finite w* {c['n_nonfinite_w']}")
        if r["warnings"]:
            why.append(f"{len(r['warnings'])} warnings: " + " | ".join(r["warnings"][:2])[:300])
        if why:
            problems.append(dict(trial_id=r["trial_id"], subject=r["subject"], mode=r["mode"], trial=r["trial"],
                                 issues=why))
    files = {}
    for name in ("trials.csv", "frames.npz", "w_bw.npy", "Y.npy", "meta.json"):
        p = os.path.join(ds, name)
        files[name] = dict(path=os.path.realpath(p), bytes=os.path.getsize(p), md5=_digest(p, "md5"))
    t_write = time.time() - t_w0
    meta = dict(
        schema=SCHEMA, created=_utc(), started=started,
        source="PRE_SPEC.md Amendment A10 items 2, 4 and 7(a); builder checks of item 8",
        command=dict(argv=sys.argv, executable=sys.executable, cwd=os.getcwd()),
        dataset=dict(path=ds, created=dmeta.get("created"),
                     derived_from_created=(dmeta.get("source") or {}).get("derived_from_created"),
                     split_definition_version=dmeta["split_definition"].get("version"),
                     wrench_frame=dict(frame=dmeta["wrench_frame"].get("frame"),
                                       definition=dmeta["wrench_frame"].get("definition")),
                     n_frames=N, n_trials=T, files=files),
        definitions=dict(
            w_star="w* = -B_p^-1 tau0_p per frame (B_p = PhysicsModel.tau0_B B rows of the six pelvis coordinates, "
                   "coord_names[0:6]; tau0_p their unloaded inverse dynamics), N and N m about p_ref (calcn_r origin) "
                   "in the laboratory frame; stored as w*_h = blockdiag(R, R)^T w* / (mass_model 9.80665), "
                   "R = make_dataset_a7.rot_y(q_pelvis_rotation of run_ik_table q): the frame and units of w_bw; "
                   "NaN outside frames.npz stance and where w* is not finite",
            finite_wstar="all six components of w* finite (the 6x6 solve succeeded), on every frame",
            air_l_ss="right_wrench(...)['air_l_ss'] = grf_wrench.left_airborne (A4 part (ii))",
            air_l="~fsr_l & ~on_plate_l & ~mixed overground, ~on_plate_l & ~mixed on the treadmill "
                  "(arrays returned by right_wrench)",
            usable="frames.npz valid & all three Y finite (evaluate.Data)",
            S1="usable & stance & air_l_ss & finite_wstar", S2="usable & stance & air_l & finite_wstar",
            pipeline="convert_trial.convert_trial arguments: load_trial; run_ik_table(ik, 6.0); plates_at; "
                     "plate_contacts(fpd=...); right_wrench(mode, contacts, demand_y=tau0[pelvis_ty], "
                     "body_weight=mass |g|, partial_bw 0.05 level ground / 0.15 otherwise)",
            not_processed_rows="rows of trials not processed (--trials) are NaN in w_star and False in flags"),
        trials=dict(selected=len(sel), processed=len(R), first_k=a.trials,
                    trial_ids=None if len(sel) == T else [t["trial_id"] for t in sel],
                    frames_processed=n_frames_done),
        counts=counts,
        checks=dict(items=items, failed=failed, tolerances=TOL, row_mapping=rowmap,
                    heading_max_by_mode=head_by_mode, right_wrench_keys=list(RW_KEYS),
                    n_warnings=n_warn, trials_with_issues=len(problems), issues=problems[:200]),
        npz_check=dict(m_per_mode=a.npz_check, trials=npz_rows, max_by_mode=npz_by_mode),
        diagnostics=dict(
            what="w*_h against the measured w_bw (A10 item 7(a)); per split and mode; RMSE, bias (w*_h - w_bw) "
                 "and RMS of w_bw per component in BW and BW m; share = frames of the set / usable stance frames",
            splits=[SPLIT_NAME[c] for c in DIAG_SPLITS], by_split_mode=diag),
        lumbar=dict(constant_in_every_mode=lumbar["constant_in_every_mode"], file="lumbar.json"),
        timings=dict(total_s=time.time() - t_start, setup_s=t_setup, pool_s=t_pool, post_s=t_post,
                     diagnostics_s=t_diag, write_s=t_write, worker_sum_s=worker_sum,
                     physics_us_per_frame=1e6 * worker_sum["physics"] / max(n_frames_done, 1),
                     n_tasks=len(tasks), task_target_s=target,
                     n_models_built=int(sum(r.get("model_built", False) for r in R)),
                     peak_rss_worker_mb=max([p["maxrss_kb"] for p in packs], default=0) / 1024.0,
                     peak_rss_decoder_mb=max([p["maxrss_children_kb"] for p in packs], default=0) / 1024.0,
                     rss_note="worker: VmHWM of the worker process; decoder: ru_maxrss of the camargo_io decoder "
                              "subprocesses, which includes the forked worker image before exec",
                     worker_pids=len({p["pid"] for p in packs})),
        workers=nw,
        worker_flags=sorted({json.dumps(p["flags"], sort_keys=True) for p in packs}),
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      scipy=sys.modules["scipy"].__version__, pandas=sys.modules["pandas"].__version__,
                      opensim=osim_version, prefix=sys.prefix, platform=platform.platform()),
        provenance=prov)
    meta["timings"]["total_s"] = time.time() - t_start
    E.check_wording("\n".join(authored_texts(meta, lumbar)))
    _write_json(os.path.join(partial, "meta.json"), meta)
    if a.trial_table:
        cols = ["trial_id", "subject", "mode", "trial", "n", "n_usable_stance", "n_S1", "n_S2", "n_stance_mismatch",
                "n_valid_mismatch", "n_nonfinite_w", "n_singular", "cond_max", "heading_max", "heading_nan_mismatch",
                "pelvis_F_dev", "pelvis_M_dev", "npz_tau0", "npz_B", "npz_p_ref", "npz_w_filt", "n_warnings",
                "sec_model", "sec_load", "sec_physics", "sec_wrench", "sec_balance", "sec_checks", "seconds"]
        with open(a.trial_table, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(cols)
            for r in R:
                lo, hi = trials[r["trial_id"]]["start_row"], trials[r["trial_id"]]["start_row"] + r["n"]
                c, z, tm = r["checks"], r.get("npz", {}), r["timings"]
                wr.writerow([r["trial_id"], r["subject"], r["mode"], r["trial"], r["n"], int(us_st[lo:hi].sum()),
                             int(S1[lo:hi].sum()), int(S2[lo:hi].sum()), r["n_stance_mismatch"],
                             r["n_valid_mismatch"], c["n_nonfinite_w"], c["n_singular"], f"{c['cond_max']:.4f}",
                             f"{c['heading_max']:.3e}", c["heading_nan_mismatch"], f"{c['pelvis_F_dev']:.1e}",
                             f"{c['pelvis_M_dev']:.1e}"] + [f"{z[k]:.3e}" if k in z else ""
                                                             for k in ("tau0", "B", "p_ref", "w_filt")]
                            + [len(r["warnings"])] + [f"{tm.get(k, 0.0):.3f}" for k in
                                                      ("model", "load", "physics", "wrench", "balance", "checks")]
                            + [f"{r['seconds']:.3f}"])
    if os.path.exists(out):
        old = f"{out}.old{os.getpid()}"
        os.replace(out, old)
        os.replace(partial, out)
        shutil.rmtree(old)
    else:
        os.replace(partial, out)
    print_summary(meta, lumbar)
    _say(f"\nwrote {out} ({', '.join(OUT_FILES)}); checks failed: {failed if failed else 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
