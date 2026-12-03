"""convert_dim.py - Dimitrov 2023 trials -> per-trial npz in the Camargo schema '1'.

Implements dimitrov/PRE_SPEC.md (sections "Physics layer" and "Dataset", frozen 2026-11-01T17:53Z):
  kinematics   shipped IK, 20 Hz OpenSim low-pass (padded 3rd-order Butterworth, forward-backward), quintic spline
  tau0, B      camargo/scripts/physics_layer.PhysicsModel of the subject's shipped model of that condition
               (the model the closure gate G5 compared with the shipped inverse dynamics), ref body calcn_r
  wrench       the plate the shipped external-loads XML assigns to calcn_r: force + free moment moved to the
               calcn_r origin, resampled 1000 -> 100 Hz (IK clock), 20 Hz low-pass per known segment
               (OpenSim design, segments < 25 frames unfiltered -> NaN)
  known        (a) right plate Fy > 20 N and not `mixed`; (b) right plate unloaded and right foot airborne
               (R.Heel and R.Toe.Tip both faster than 0.5 m/s, mask eroded by 3 frames per run end) -> w = 0
  mixed        left-foot marker centroid (L.Heel, L.Toe.Tip, L.Midfoot.Lat, L.Ankle.Lat) horizontally inside the
               right plate's footprint (+5 cm) while the right plate is loaded and the left foot is not airborne
  valid        grf_wrench.valid_mask(known, label, t, margin=10, edge_s=0.5)
  scalars      mass_model = mass_info = the subject's ramp/stair model mass; height_m = d / 0.491 (proxy, G3_G5 note)
Trials: inventory trials with ik, id, mot, trc and xml that passed the closure rule (0.05 N m/kg, r >= 0.98).

Usage (conda env camargo_osim, untrusted raw tree -> python -I -B, absolute paths):
  python -I -B convert_dim.py --extract .../dimitrov_raw/extract --inventory .../notes/g1_inventory.json \
      --closure .../notes/g5_closure_full.json --out .../dimitrov_data/raw_npz --note .../notes/G6_conversion.md \
      [--subjects P02 P05] [--limit N] [--workers 18] [--overwrite]
Writes <out>/Pxx/<mode>/<stem>.npz, <out>/index.csv, <out>/footprints.json, <out>/conversion.json and the G6 note.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                      # python -I drops the script directory
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from collections import defaultdict  # noqa: E402

import numpy as np  # noqa: E402

import dim_io  # noqa: E402
import dim_physics as dp  # noqa: E402  (adds camargo/scripts to sys.path)
import splits_dim as S  # noqa: E402
import grf_wrench as G  # noqa: E402
import convert_trial as CT  # noqa: E402  (schema constants and the atomic npz writer)
from physics_layer import TARGETS  # noqa: E402

CUTOFF_HZ = 20.0            # the authors' fcut_coordinates (OpenSimBatchProcessing.m)
FY_ON = 20.0                # plate loaded [N]
FY_FOOT = 50.0              # COP frames used for the plate footprint [N] (COP is unreliable at low load)
AIR_SPEED = 0.5             # [m/s]
AIR_ERODE = 3               # frames
VALID_MARGIN = 10           # frames (valid_mask margin: >= 10 frames from every unknown frame)
EDGE_S = 0.5                # s
FOOT_MARGIN_M = 0.05
WRENCH_MIN_LEN = 25         # frames
STAIR_IN = 6.5
RAMP_DEG = {"ramp5": 5.0, "ramp15": 15.0}
RAMP_K = {"ramp5": 1, "ramp15": 2}
MODE_OF = {"level": "levelground", "ramp5": "ramp", "ramp15": "ramp", "stairs": "stair"}
LABEL_OF_TASK = {"walk_fast": "walk", "walk_slow": "walk", "walk_ss": "walk", "side_step": "sidestep",
                 "sit_stand_walk": "sitstandwalk", "stand_to_walk": "standtowalk",
                 "ascent": None, "descent": None}      # ramp/stair labels depend on the mode
RIGHT_FOOT = ("R.Heel", "R.Toe.Tip")
LEFT_FOOT = ("L.Heel", "L.Toe.Tip")
LEFT_CENTROID = ("L.Heel", "L.Toe.Tip", "L.Midfoot.Lat", "L.Ankle.Lat")
RIGHT_CENTROID = ("R.Heel", "R.Toe.Tip", "R.Midfoot.Lat", "R.Ankle.Lat")
OFFSET_WARN_N = 5.0         # unloaded-plate reading beyond this is reported (plate not zeroed)
COP_FOOT_WARN_M = 0.30      # COP farther than this from the right-foot centroid while loaded > 0.3 BW is reported
RAMP5_FOLDER = "RawData/Stairs and Ramps/Ramps/5degree_Incline"
RAMP15_FOLDER = "RawData/Stairs and Ramps/Ramps/15degree_Incline"
STAIRS_FOLDER = "RawData/Stairs and Ramps/Stairs"
# height proxy (notes/G3_G5_gates.md "Height proxy"): hip_r -> ankle_r joint-centre distance of the ramp-5 model
HEIGHT_D = {"P01": 0.8602, "P02": 0.9303, "P03": 0.8699, "P04": 0.7367, "P05": 0.7274, "P06": 0.7769,
            "P07": 0.8879, "P08": 0.7934, "P09": 0.8028, "P10": 0.7244}
HEIGHT_RATIO = 0.491
# closure failures listed in notes/G3_G5_gates.md (cross-checked against the rule recomputed from the closure json)
CLOSURE_FAIL_NOTE = {
    ("P01", "LG_SideStep02"), ("P01", "LG_Stand_to_Walk02"), ("P03", "SideStep05"),
    ("P04", "LG_SideStep01"), ("P04", "LG_Stand_Walk022"), ("P04", "LG_Stand_Walk032"), ("P04", "LG_Walk_Fast0112"),
    ("P04", "LG_Walk_Fast0132"), ("P04", "LG_Walk_Normal072"), ("P04", "LG_Walk_Slow0112"), ("P04", "LG_Walk_Slow0122"),
    ("P05", "LG_Stand_to_Walkg_Normal04"), ("P05", "LG_Stand_to_Walkg_Normal02"), ("P05", "LG_Walking_faster04"),
    ("P06", "LG_Stand_Walk07"), ("P08", "LG_Stand_Walk05"), ("P09", "LG_Walking_Faster01"),
    ("P10", "SideStep13"), ("P10", "LG_Walking_Faster02")}
CLOSURE_MAX_NMKG = 0.05
CLOSURE_MIN_R = 0.98
CLOSURE_JOINTS = dp.JOINTS_R + dp.JOINTS_L
CLOSURE_CUTOFF_KEY = "20.0"
ID_WARN_NMKG = 0.02         # per-joint RMS(tau_target - shipped id) over valid frames above this is reported

_MODELS = {}                # per worker process: osim path -> PhysicsModel


# --------------------------------------------------------------------------------------------- helpers
def find_models(extract, subject, folder):
    """All .osim files in the nearest ancestor folder (of the trial folder) that has one (as g5_closure.py)."""
    parts = folder.replace("\\", "/").split("/")
    for k in range(len(parts), 0, -1):
        d = os.path.join(extract, subject, *parts[:k])
        ms = sorted(f for f in os.listdir(d) if f.lower().endswith(".osim"))
        if ms:
            return [os.path.join(d, m) for m in ms]
    return []


def get_model(path):
    pm = _MODELS.get(path)
    if pm is None:
        pm = dp.load_model(path)
        _MODELS[path] = pm
    return pm


def erode_runs(mask, k):
    """Each True run [a, b) shrinks to [a + k, b - k)."""
    out = np.zeros(mask.shape, dtype=bool)
    s, e = dim_io.runs(mask)
    for a, b in zip(s, e):
        if b - a > 2 * k:
            out[a + k:b - k] = True
    return out


def marker_speed(trc, name, t):
    """Speed [m/s] of a marker at the times t (positions interpolated, central differences); NaN where unknown."""
    if name not in trc["markers"]:
        return np.full(t.size, np.nan)
    p = dim_io.interp_marker(trc, name, t)
    if t.size < 3:
        return np.full(t.size, np.nan)
    v = np.gradient(p, t, axis=0)
    sp = np.linalg.norm(v, axis=1)
    sp[~np.isfinite(p).all(axis=1)] = np.nan
    return sp


def airborne_mask(trc, names, t):
    """Both markers faster than AIR_SPEED (NaN -> False); the raw mask and the mask eroded by AIR_ERODE."""
    raw = np.ones(t.size, dtype=bool)
    for nm in names:
        sp = marker_speed(trc, nm, t)
        raw &= np.isfinite(sp) & (sp > AIR_SPEED)
    return raw, erode_runs(raw, AIR_ERODE)


def centroid(trc, names, t):
    pts = [dim_io.interp_marker(trc, nm, t) for nm in names if nm in trc["markers"]]
    if not pts:
        return np.full((t.size, 3), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows
        return np.nanmean(np.stack(pts, 0), 0)


def right_plate(mapping):
    ks = [k for k in (1, 2) if mapping.get(f"force{k}") == "calcn_r"]
    return ks[0] if len(ks) == 1 else None


def label_of(condition, task):
    if condition == "level":
        return LABEL_OF_TASK.get(task)
    if condition in RAMP_DEG:
        return {"ascent": "rampascent", "descent": "rampdescent"}.get(task)
    if condition == "stairs":
        return {"ascent": "stairascent", "descent": "stairdescent"}.get(task)
    return None


def out_stem(condition, stem):
    if condition in RAMP_K:
        return f"ramp_{RAMP_K[condition]}_{stem}"
    if condition == "stairs":
        return f"stair_1_{stem}"
    return stem


def id_column(coord):
    return coord + ("_force" if coord in CT.PELVIS_FORCES else "_moment")


def closure_pass(rec, mass_rs):
    """The G5 rule on a closure record: max RMS difference over the six sagittal joints / ramp-stair mass
    <= 0.05 N m/kg and min r >= 0.98 (returns (passed, worst_nmkg, min_r)); None when no result."""
    res = (rec.get("results") or {}).get(CLOSURE_CUTOFF_KEY)
    if not res:
        return None
    worst = max(res[j]["rms_diff"] for j in CLOSURE_JOINTS) / mass_rs
    rmin = min(res[j]["r"] for j in CLOSURE_JOINTS)
    return (worst <= CLOSURE_MAX_NMKG and rmin >= CLOSURE_MIN_R), worst, rmin


# --------------------------------------------------------------------------------------------- footprints
def footprint_one(task):
    """Per plate: COP bounding boxes (x, z) over frames with Fy > FY_FOOT and > FY_ON; frame counts."""
    subject, condition, folder, stem, mot_path = task
    out = dict(subject=subject, condition=condition, stem=stem, plates={}, error="")
    try:
        mot = dim_io.read_sto(mot_path)
        for k, pl in dim_io.force_plates(mot).items():
            F, P = pl["F"], pl["P"]
            rec = {}
            for name, thr in (("foot", FY_FOOT), ("on", FY_ON)):
                m = F[:, 1] > thr
                m &= np.isfinite(P).all(axis=1)
                if m.any():
                    rec[name] = dict(n=int(m.sum()), xmin=float(P[m, 0].min()), xmax=float(P[m, 0].max()),
                                     zmin=float(P[m, 2].min()), zmax=float(P[m, 2].max()),
                                     ymean=float(P[m, 1].mean()))
            out["plates"][str(k)] = rec
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)
    return out


def aggregate_footprints(recs):
    """{subject: {condition: {plate: {foot: bbox, on: bbox}}}}; bbox = [xmin, xmax, zmin, zmax, n, ymean]."""
    agg = {}
    for r in recs:
        if r["error"]:
            continue
        for k, rec in r["plates"].items():
            for name in ("foot", "on"):
                if name not in rec:
                    continue
                b = rec[name]
                cell = agg.setdefault(r["subject"], {}).setdefault(r["condition"], {}).setdefault(k, {})
                if name in cell:
                    c = cell[name]
                    c["xmin"] = min(c["xmin"], b["xmin"]); c["xmax"] = max(c["xmax"], b["xmax"])
                    c["zmin"] = min(c["zmin"], b["zmin"]); c["zmax"] = max(c["zmax"], b["zmax"])
                    c["ymean"] = (c["ymean"] * c["n"] + b["ymean"] * b["n"]) / (c["n"] + b["n"])
                    c["n"] += b["n"]; c["trials"] += 1
                else:
                    cell[name] = dict(b, trials=1)
    return agg


# --------------------------------------------------------------------------------------------- conversion
def convert_one(task):
    """Convert one trial; returns the index row (dict with status ok/error)."""
    tic0 = time.perf_counter()
    row = dict(subject=task["subject"], condition=task["condition"], task=task["task"], speed=task["speed"] or "",
               mode=task["mode"], trial=task["out_stem"], stem=task["stem"], folder=task["folder"],
               model=os.path.basename(task["model"]), status="error", reason="", warnings="", file="")
    warns = []
    try:
        folder = os.path.join(task["extract"], task["subject"], task["folder"])
        f = task["files"]
        pm = get_model(task["model"])
        row["mass_trial_model"] = round(float(pm.mass), 3)

        # ---- kinematics, tau0, B, p_ref (shipped IK, 20 Hz)
        ik = dim_io.read_sto(os.path.join(folder, f["ik"]))
        if ik["cols"] != dp.COORD_NAMES:
            raise ValueError(f"ik columns {ik['cols']} differ from the 23 coordinates")
        if str(ik["header"].get("inDegrees", "yes")).lower() != "yes":
            raise ValueError("ik file is not in degrees")
        t, q, qd, qdd = pm.kinematics_from_ik(dp.ik_dataframe(ik), CUTOFF_HZ)
        n = t.size
        dt = float((t[-1] - t[0]) / (n - 1))
        tau0, B, p_ref = pm.tau0_B(q, qd, qdd)
        idx = [pm.coord_names.index(nm) for nm in TARGETS]

        # ---- plate wrench on the IK clock
        mot = dim_io.read_sto(os.path.join(folder, f["mot"]))
        plates = dim_io.force_plates(mot)
        kr = task["plate_r"]
        if kr not in plates:
            raise ValueError(f"right plate force{kr} not in the MOT file (plates {sorted(plates)})")
        tm = mot["t"]
        in_mot = (t >= tm[0] - 1e-6) & (t <= tm[-1] + 1e-6)
        pl = plates[kr]
        F = dp.interp_rows(tm, pl["F"], t); P = dp.interp_rows(tm, pl["P"], t); T = dp.interp_rows(tm, pl["T"], t)
        w_plate = dp.plate_wrench(F, P, T, p_ref)
        loaded = in_mot & (F[:, 1] > FY_ON)
        if not in_mot.all():
            warns.append(f"{int((~in_mot).sum())} ik frames outside the MOT time range (unknown)")
        if not np.isfinite(w_plate[loaded]).all():
            raise ValueError("non-finite plate wrench on loaded frames")
        fy_other = None
        ko = 3 - kr
        if ko in plates:
            fy_other = dp.interp_rows(tm, plates[ko]["F"], t)[:, 1]
        # plate zero offsets: median vertical force over the unloaded frames of the 1000 Hz record (diagnostic)
        unl = pl["F"][:, 1] <= FY_ON
        fy_off_r = float(np.median(pl["F"][unl, 1])) if unl.sum() >= 50 else float("nan")
        fy_off_o = float("nan")
        if ko in plates:
            unl_o = plates[ko]["F"][:, 1] <= FY_ON
            fy_off_o = float(np.median(plates[ko]["F"][unl_o, 1])) if unl_o.sum() >= 50 else float("nan")
        if abs(fy_off_r) > OFFSET_WARN_N:
            warns.append(f"right plate unloaded reading {fy_off_r:.1f} N (zero offset, kept as shipped)")

        # ---- markers: right foot airborne, left foot on the right plate (mixed)
        trc = dim_io.read_trc(os.path.join(folder, f["trc"]))
        air_raw, air_r = airborne_mask(trc, RIGHT_FOOT, t)
        _, air_l = airborne_mask(trc, LEFT_FOOT, t)
        cl = centroid(trc, LEFT_CENTROID, t)
        cr = centroid(trc, RIGHT_CENTROID, t)
        d_cop = np.hypot(P[:, 0] - cr[:, 0], P[:, 2] - cr[:, 2])          # COP to right-foot centroid, horizontal
        d_ld = d_cop[loaded & (F[:, 1] > 0.3 * task["mass_rs"] * 9.80665) & np.isfinite(d_cop)]
        d_cop_p99 = float(np.percentile(d_ld, 99)) if d_ld.size else float("nan")
        d_cop_max = float(d_ld.max()) if d_ld.size else float("nan")
        if d_ld.size and d_cop_max > COP_FOOT_WARN_M:
            warns.append(f"plate COP up to {d_cop_max:.2f} m from the right-foot centroid on loaded frames")
        fp = task["footprint"]                     # [xmin, xmax, zmin, zmax] of the right plate (+ margin applied here)
        inside = (np.isfinite(cl[:, 0]) & np.isfinite(cl[:, 2])
                  & (cl[:, 0] >= fp[0] - FOOT_MARGIN_M) & (cl[:, 0] <= fp[1] + FOOT_MARGIN_M)
                  & (cl[:, 2] >= fp[2] - FOOT_MARGIN_M) & (cl[:, 2] <= fp[3] + FOOT_MARGIN_M))
        left_unknown = ~np.isfinite(cl[:, [0, 2]]).all(axis=1) & loaded      # cannot test: treated as mixed
        mixed = loaded & ((inside & ~air_l) | left_unknown)
        if left_unknown.any():
            warns.append(f"{int(left_unknown.sum())} loaded frames without left-foot markers (mixed)")
        known_a = loaded & ~mixed
        known_b = in_mot & ~loaded & air_r
        known = known_a | known_b
        conflict_raw = int((air_raw & loaded).sum())
        conflict = int((air_r & loaded).sum())

        # ---- w_raw, w_filt, targets
        w_raw = np.full((n, 6), np.nan)
        w_raw[known_a] = w_plate[known_a]
        w_raw[known_b] = 0.0
        w_filt, done = G.filter_known_segments(w_raw, known, dt, CUTOFF_HZ, design="opensim", min_len=WRENCH_MIN_LEN)
        n_short = int((known & ~done).sum())
        if n_short:
            warns.append(f"{n_short} known frames in segments shorter than {WRENCH_MIN_LEN} frames (unfiltered, NaN)")
        known_f = known & done
        label = np.asarray([task["label"]] * n, dtype=str)
        valid = G.valid_mask(known_f, label, t, margin=VALID_MARGIN, edge_s=EDGE_S)
        tau_t = tau0[:, idx] + np.einsum("nij,nj->ni", B[:, idx, :], np.where(np.isfinite(w_filt), w_filt, 0.0))
        tau_t[~known_f] = np.nan
        bad = valid & ~np.isfinite(tau_t).all(axis=1)
        if bad.any():
            raise RuntimeError(f"{int(bad.sum())} valid frames without a finite tau_target")

        # ---- shipped inverse dynamics on the IK clock
        ids = dim_io.read_sto(os.path.join(folder, f["id"]))
        idcols = [id_column(c) for c in pm.coord_names]
        miss = [c for c in idcols if c not in ids["cols"]]
        if miss:
            raise KeyError(f"id file lacks {miss}")
        cols = [ids["cols"].index(c) for c in idcols]
        if ids["t"].size == n and np.max(np.abs(ids["t"] - t)) <= 1e-6:
            tau_id = ids["data"][:, cols]
        else:
            tau_id = dp.interp_rows(ids["t"], ids["data"][:, cols], t)
            warns.append("shipped id interpolated to the ik clock")
        d = (tau_t - tau_id[:, idx])[valid]
        id_rms = (np.sqrt(np.mean(d ** 2, axis=0)) / pm.mass) if d.size else np.full(3, np.nan)
        if d.size and np.nanmax(id_rms) > ID_WARN_NMKG:
            warns.append(f"tau_target vs shipped id RMS {np.array2string(id_rms, precision=4)} N m/kg on valid frames")

        # ---- descriptors
        ivx, ivz = pm.coord_names.index("pelvis_tx"), pm.coord_names.index("pelvis_tz")
        speed_val = float(np.mean(np.hypot(qd[:, ivx], qd[:, ivz])))
        incline = RAMP_DEG.get(task["condition"], float("nan"))
        stair = STAIR_IN if task["condition"] == "stairs" else float("nan")
        arrays = dict(
            t=np.asarray(t, dtype=np.float64), q=q, qd=qd, qdd=qdd, tau0=tau0, B=B[:, idx, :], p_ref=p_ref,
            w_raw=w_raw, w_filt=w_filt, tau_target=tau_t, tau_id=tau_id,
            speed_mps=np.full(n, speed_val), gc_right=np.full(n, np.nan),
            valid=valid, stance_r=loaded, on_plate_r=loaded, known=known_f, mixed=mixed,
            label=label, subject=np.array(task["subject"]), mode=np.array(task["mode"]), trial=np.array(task["out_stem"]),
            incline_deg=np.float64(incline), stair_in=np.float64(stair), leading_leg=np.array(""),
            mass_model=np.float64(task["mass_rs"]), mass_info=np.float64(task["mass_rs"]),
            height_m=np.float64(task["height_m"]),
            coord_names=np.array(pm.coord_names, dtype=str), target_names=np.array(TARGETS, dtype=str),
            schema_version=np.array(CT.SCHEMA_VERSION))
        for k in CT.F32_KEYS:
            arrays[k] = np.ascontiguousarray(arrays[k], dtype=np.float32)
        for k in CT.BOOL_KEYS:
            arrays[k] = np.ascontiguousarray(arrays[k], dtype=bool)
        if set(arrays) != set(CT.NPZ_KEYS):
            raise RuntimeError(f"schema mismatch: {sorted(set(arrays) ^ set(CT.NPZ_KEYS))}")
        out = task["out"]
        CT._write_npz(out, arrays, compress=True)

        fy_max = float(F[loaded, 1].max()) if loaded.any() else 0.0
        row.update(
            status="ok", n=n, dt=round(dt, 6), t0=round(float(t[0]), 3), dur_s=round(float(t[-1] - t[0]), 3),
            n_in_mot=int(in_mot.sum()), n_loaded_r=int(loaded.sum()), n_mixed=int(mixed.sum()),
            n_mixed_inside=int((loaded & inside & ~air_l).sum()), n_left_unknown=int(left_unknown.sum()),
            n_air_r=int(air_r.sum()), n_air_raw=int(air_raw.sum()), n_air_conflict_raw=conflict_raw,
            n_air_conflict=conflict, n_known_a=int(known_a.sum()), n_known_b=int(known_b.sum()),
            n_known=int(known.sum()), n_short_known=n_short, n_valid=int(valid.sum()),
            frac_valid=round(float(valid.mean()), 4), n_valid_stance=int((valid & loaded).sum()),
            n_valid_swing=int((valid & ~loaded).sum()),
            n_both_loaded=int((loaded & (fy_other > FY_ON)).sum()) if fy_other is not None else -1,
            fy_max_bw=round(fy_max / (task["mass_rs"] * 9.80665), 3),
            fy_offset_r=round(fy_off_r, 2), fy_offset_other=round(fy_off_o, 2),
            cop_foot_d_p99=round(d_cop_p99, 3), cop_foot_d_max=round(d_cop_max, 3),
            id_rms_hip=round(float(id_rms[0]), 5), id_rms_knee=round(float(id_rms[1]), 5),
            id_rms_ankle=round(float(id_rms[2]), 5),
            speed_mps=round(speed_val, 4), label=task["label"], incline_deg=incline, stair_in=stair,
            mass_rs=task["mass_rs"], height_m=round(task["height_m"], 4),
            file=os.path.relpath(out, task["out_root"]), bytes=os.path.getsize(out))
    except Exception as e:  # noqa: BLE001
        row["reason"] = f"{e!r}"
        row["traceback"] = traceback.format_exc(limit=4)
    row["warnings"] = " | ".join(warns)
    row["seconds"] = round(time.perf_counter() - tic0, 3)
    return row


def _pool_map(func, tasks, workers):
    if workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            yield func(t)
        return
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for r in pool.imap_unordered(func, tasks, chunksize=1):
            yield r


# --------------------------------------------------------------------------------------------- note
def _fmt(x, nd=3):
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def write_note(path, summary, rows, footprints, created):
    ok = [r for r in rows if r["status"] == "ok"]
    L = [f"# Dimitrov 2023 - Gate G6: conversion to per-trial npz (written {created})\n",
         "Script `scripts/convert_dim.py` (conda env `camargo_osim`, OpenSim 4.5.2, `python -I -B`), rules of "
         "`PRE_SPEC.md` (Physics layer, Dataset). Output `dimitrov_data/raw_npz/Pxx/<mode>/<stem>.npz` (Camargo schema "
         "'1'), `index.csv` (one row per trial), `footprints.json`, `conversion.json`.\n",
         f"Trials: {summary['n_candidates']} with ik/id/mot/trc/xml, {summary['n_closure_fail']} closure failures "
         f"removed (the list recomputed from `g5_closure_full.json` equals the one in G3_G5_gates.md: "
         f"{summary['closure_list_agrees']}), {summary['n_converted']} converted, {summary['n_errors']} errors.\n"]
    if summary["n_errors"]:
        L.append("Errors:\n")
        for r in rows:
            if r["status"] != "ok":
                L.append(f"- {r['subject']} {r['stem']}: {r['reason']}")
        L.append("")
    L.append("## Masses and height proxy\n")
    L.append("| subject | level model mass (kg) | ramp/stair model mass (kg) used as mass_model = mass_info | "
             "level/ramp ratio | height proxy (m) |")
    L.append("|---|---|---|---|---|")
    for s, m in sorted(summary["masses"].items()):
        L.append(f"| {s} | {_fmt(m['level'], 1)} | {_fmt(m['ramp_stair'], 1)} | {_fmt(m['level'] / m['ramp_stair'], 3)} | "
                 f"{_fmt(m['height_m'], 3)} |")
    L.append("\nThe level-session models are lighter than the ramp/stair-session models for every subject (two "
             "sessions, two scalings); all moments of a subject are divided by one mass (the ramp/stair model's), "
             "so the level-ground targets of a subject are the level model's moments over the ramp/stair mass. "
             "This is part of the session confound reported with every result.\n")
    L.append("## Plate footprints (COP bounding boxes, Fy > 50 N, metres; used for `mixed` with a 5 cm margin)\n")
    L.append("| subject | condition | plate | x min | x max | z min | z max | y mean | frames | trials | bbox(Fy>20) minus bbox(Fy>50), max side growth (m) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted(footprints):
        for c in ("level", "ramp5", "ramp15", "stairs"):
            for k in sorted(footprints[s].get(c, {})):
                cell = footprints[s][c][k]
                b = cell.get("foot")
                if not b:
                    continue
                o = cell.get("on", b)
                grow = max(b["xmin"] - o["xmin"], o["xmax"] - b["xmax"], b["zmin"] - o["zmin"], o["zmax"] - b["zmax"])
                L.append(f"| {s} | {c} | {k} | {b['xmin']:.3f} | {b['xmax']:.3f} | {b['zmin']:.3f} | {b['zmax']:.3f} | "
                         f"{b['ymean']:.3f} | {b['n']} | {b['trials']} | {grow:.3f} |")
    L.append("")
    L.append("## Frames per task\n")
    L.append("| condition | task | trials | frames | loaded right | mixed | known (a) plate | known (b) airborne | valid | "
             "valid fraction | valid stance | valid swing | airborne-vs-plate conflicts raw / eroded | both plates loaded |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    groups = defaultdict(list)
    for r in ok:
        groups[(r["condition"], r["task"])].append(r)
    order = {"level": 0, "ramp5": 1, "ramp15": 2, "stairs": 3}
    for (c, tk), rs in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
        tot = lambda key: sum(r[key] for r in rs)  # noqa: E731
        nf = tot("n")
        L.append(f"| {c} | {tk} | {len(rs)} | {nf} | {tot('n_loaded_r')} | {tot('n_mixed')} | {tot('n_known_a')} | "
                 f"{tot('n_known_b')} | {tot('n_valid')} | {tot('n_valid') / nf:.3f} | {tot('n_valid_stance')} | "
                 f"{tot('n_valid_swing')} | {tot('n_air_conflict_raw')} / {tot('n_air_conflict')} | {tot('n_both_loaded')} |")
    L.append("")
    L.append("## Agreement with the shipped inverse dynamics on valid frames (RMS, N m/kg of the trial's model mass)\n")
    L.append("| condition | trials | hip median | hip max | knee median | knee max | ankle median | ankle max |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in ("level", "ramp5", "ramp15", "stairs"):
        rs = [r for r in ok if r["condition"] == c and r["n_valid"] > 0]
        if not rs:
            continue
        cells = []
        for j in ("hip", "knee", "ankle"):
            v = np.array([r[f"id_rms_{j}"] for r in rs], dtype=float)
            cells += [f"{np.nanmedian(v):.4f}", f"{np.nanmax(v):.4f}"]
        L.append(f"| {c} | {len(rs)} | " + " | ".join(cells) + " |")
    L.append("\nThe shipped inverse dynamics applies the right plate to calcn_r as well, so this agreement checks the "
             "plate assignment, the resampling, the wrench transport and the filtering of this converter, not the "
             "`mixed` rule (the shipped ID has no such rule).\n")
    L.append("## Checks of the `mixed` rule and of the plate records\n")
    offs = [r["fy_offset_r"] for r in ok if r["fy_offset_r"] == r["fy_offset_r"]] + \
           [r["fy_offset_other"] for r in ok if r["fy_offset_other"] == r["fy_offset_other"]]
    nbad = [r for r in ok if abs(r["fy_offset_r"]) > OFFSET_WARN_N or abs(r["fy_offset_other"]) > OFFSET_WARN_N]
    L.append(f"- `mixed` frames (left foot inside the right plate's COP footprint + 5 cm while the plate is loaded and "
             f"the left foot not airborne): {sum(r['n_mixed'] for r in ok)} in {sum(1 for r in ok if r['n_mixed'])} trials. "
             f"Cross-check independent of the footprint: the horizontal distance from the plate COP to the right-foot "
             f"marker centroid on frames with more than 0.3 body weight on the right plate has a per-trial 99th percentile "
             f"of at most {max(r['cop_foot_d_p99'] for r in ok if r['cop_foot_d_p99'] == r['cop_foot_d_p99']):.2f} m and a "
             f"maximum of {max(r['cop_foot_d_max'] for r in ok if r['cop_foot_d_max'] == r['cop_foot_d_max']):.2f} m "
             f"(a second foot on the plate would pull the COP between the feet, i.e. 0.3 m or more away). "
             f"In the sit-stand-walk trials the subjects stand up with both feet on the first plate and step with the right "
             f"foot onto the second; frames with the right foot standing on the plate assigned to the left foot are unknown "
             f"(right plate unloaded, right foot not airborne).")
    L.append(f"- Plate zero offsets (median vertical force over the unloaded frames of the 1000 Hz record): "
             f"{len(offs)} plate-trials, range {min(offs):.1f} to {max(offs):.1f} N; {len(nbad)} trials beyond "
             f"{OFFSET_WARN_N:.0f} N: " + ", ".join(f"{r['subject']} {r['stem']} ({r['fy_offset_r']:.1f} / {r['fy_offset_other']:.1f} N)" for r in nbad) +
             ". The shipped records are used as they are (PRE_SPEC: the wrench is the shipped plate force); in these trials "
             "the stance force carries that offset (about 4 % of body weight for P01), and the shipped inverse dynamics "
             "applies the offset force at the plate's resting COP during swing, which is why those trials show the largest "
             "disagreement with the shipped moments below while the converter sets the swing wrench to zero.")
    L.append("")
    L.append("## Per-subject valid frames\n")
    L.append("| subject | level trials | level valid | ramp5 valid | ramp15 valid | stairs valid | total valid |")
    L.append("|---|---|---|---|---|---|---|")
    for s in sorted({r["subject"] for r in ok}):
        rs = [r for r in ok if r["subject"] == s]
        v = {c: sum(r["n_valid"] for r in rs if r["condition"] == c) for c in order}
        L.append(f"| {s} | {sum(1 for r in rs if r['condition'] == 'level')} | {v['level']} | {v['ramp5']} | "
                 f"{v['ramp15']} | {v['stairs']} | {sum(v.values())} |")
    L.append("")
    nw = [r for r in ok if r["warnings"]]
    L.append(f"## Warnings ({len(nw)} trials)\n")
    kinds = defaultdict(int)
    for r in nw:
        for w in r["warnings"].split(" | "):
            kinds[w.split(" (")[0].split(":")[0][:60]] += 1
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        L.append(f"- {v} x {k}")
    L.append("")
    L.append(f"Wall time {summary['seconds']:.0f} s with {summary['workers']} workers; total frames "
             f"{sum(r['n'] for r in ok)}, valid {sum(r['n_valid'] for r in ok)}.")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extract", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--closure", required=True)
    ap.add_argument("--out", required=True, help="raw_npz root")
    ap.add_argument("--note", default=None, help="G6 markdown note path")
    ap.add_argument("--subjects", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N trials per subject x condition x task")
    ap.add_argument("--workers", type=int, default=max(1, min(18, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    tic0 = time.perf_counter()
    created = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())
    extract = os.path.abspath(a.extract)
    out_root = os.path.abspath(a.out)
    os.makedirs(out_root, exist_ok=True)

    with open(a.inventory) as fh:
        inv = json.load(fh)
    with open(a.closure) as fh:
        closure = json.load(fh)
    clos = {(r["subject"], r["stem"]): r for r in closure}

    # ---- subjects, masses (ramp/stair models), heights
    subjects = sorted({r["subject"] for r in inv["trials"]}, key=S.subject_num)
    if a.subjects:
        subjects = [s for s in subjects if s in set(a.subjects)]
    masses = {}
    for s in subjects:
        m5 = find_models(extract, s, RAMP5_FOLDER)
        m15 = find_models(extract, s, RAMP15_FOLDER)
        mst = find_models(extract, s, STAIRS_FOLDER)
        mlv = find_models(extract, s, "RawData/Level Ground")
        if len(m5) != 1:
            print(f"ERROR: {s}: expected one ramp-5 model, found {m5}")
            return 2
        pm5 = dp.load_model(m5[0])
        others = {os.path.basename(p): dp.load_model(p).mass for p in m15 + mst}
        for nm, mm in others.items():
            if abs(mm - pm5.mass) > 0.05:
                print(f"WARNING: {s}: {nm} mass {mm:.2f} differs from the ramp-5 model {pm5.mass:.2f}")
        lv = {os.path.basename(p): dp.load_model(p).mass for p in mlv}
        if s not in HEIGHT_D:
            print(f"ERROR: {s}: no height proxy in HEIGHT_D")
            return 2
        masses[s] = dict(ramp_stair=float(pm5.mass), ramp_stair_model=os.path.basename(m5[0]), others=others,
                         level=float(min(lv.values())) if lv else float("nan"), level_models=lv,
                         height_m=HEIGHT_D[s] / HEIGHT_RATIO)
        print(f"{s}: mass ramp/stair {pm5.mass:.2f} kg ({os.path.basename(m5[0])}; others {others}); level {lv}; "
              f"height proxy {masses[s]['height_m']:.3f} m")

    # ---- candidate trials and the closure rule
    cands, fails, no_closure = [], [], []
    per_group = defaultdict(int)
    for r in inv["trials"]:
        if r["subject"] not in masses or r["task"] == "static":
            continue
        if not all(k in r["files"] for k in ("ik", "id", "mot", "trc", "xml")):
            continue
        key = (r["subject"], r["stem"])
        rec = clos.get(key)
        cp = closure_pass(rec, masses[r["subject"]]["ramp_stair"]) if rec else None
        if cp is None:
            no_closure.append(key)
            continue
        if not cp[0]:
            fails.append(key)
            continue
        g = (r["subject"], r["condition"], r["task"])
        per_group[g] += 1
        if a.limit and per_group[g] > a.limit:
            continue
        cands.append((r, rec))
    fail_set = set(fails)
    note_set = {k for k in CLOSURE_FAIL_NOTE if k[0] in masses}
    agrees = fail_set == note_set
    print(f"{len(cands)} candidate trials; closure failures {len(fails)} (note lists {len(note_set)}; "
          f"agree: {agrees}); without closure result {len(no_closure)}")
    if not agrees:
        print(f"  recomputed - note: {sorted(fail_set - note_set)}; note - recomputed: {sorted(note_set - fail_set)}")
    if no_closure:
        print(f"  no closure result (skipped): {no_closure[:10]}")

    # ---- footprints (pre-pass over the MOT files of the candidate trials)
    tic = time.perf_counter()
    ftasks = [(r["subject"], r["condition"], r["folder"], r["stem"],
               os.path.join(extract, r["subject"], r["folder"], r["files"]["mot"])) for r, _ in cands]
    frecs = list(_pool_map(footprint_one, ftasks, a.workers))
    ferr = [x for x in frecs if x["error"]]
    if ferr:
        for x in ferr[:10]:
            print(f"ERROR: footprint pass {x['subject']} {x['stem']}: {x['error']}")
        return 2
    footprints = aggregate_footprints(frecs)
    with open(os.path.join(out_root, "footprints.json"), "w") as fh:
        json.dump(dict(created=created, fy_foot=FY_FOOT, fy_on=FY_ON, margin_m=FOOT_MARGIN_M,
                       definition="per subject, condition and plate: bounding box of the plate COP (x, z, ground frame) "
                                  "over the frames with Fy > fy_foot of every candidate trial; 'on' the same with Fy > fy_on "
                                  "(reported, not used)", footprints=footprints), fh, indent=1)
    print(f"footprints: {time.perf_counter() - tic:.1f} s")

    # ---- conversion tasks
    tasks = []
    for r, rec in cands:
        mapping = dict(r.get("mapping") or {})
        kr = right_plate(mapping)
        src = "xml"
        if kr is None:
            mapping = dict(rec.get("mapping") or {})
            kr = right_plate(mapping)
            src = rec.get("mapping_source", "closure")
        if kr is None:
            print(f"ERROR: {r['subject']} {r['stem']}: no plate assigned to calcn_r")
            return 2
        model_base = (rec["results"].get(CLOSURE_CUTOFF_KEY) or {}).get("model")
        mpaths = [p for p in find_models(extract, r["subject"], r["folder"]) if os.path.basename(p) == model_base]
        if len(mpaths) != 1:
            print(f"ERROR: {r['subject']} {r['stem']}: closure model {model_base!r} not found ({mpaths})")
            return 2
        cell = footprints.get(r["subject"], {}).get(r["condition"], {}).get(str(kr), {}).get("foot")
        if not cell:
            print(f"ERROR: {r['subject']} {r['condition']} plate {kr}: no footprint")
            return 2
        label = label_of(r["condition"], r["task"])
        mode = MODE_OF.get(r["condition"])
        if label is None or mode is None or label not in S.LABELS_BY_MODE[mode]:
            print(f"ERROR: {r['subject']} {r['stem']}: no label for condition {r['condition']} task {r['task']}")
            return 2
        ostem = out_stem(r["condition"], r["stem"])
        out = os.path.join(out_root, r["subject"], mode, ostem + ".npz")
        if os.path.exists(out) and not a.overwrite:
            print(f"ERROR: {out} exists (use --overwrite)")
            return 2
        tasks.append(dict(extract=extract, subject=r["subject"], condition=r["condition"], task=r["task"],
                          speed=r.get("speed"), folder=r["folder"], stem=r["stem"], out_stem=ostem, files=r["files"],
                          mode=mode, label=label, plate_r=kr, mapping_source=src, model=mpaths[0],
                          footprint=[cell["xmin"], cell["xmax"], cell["zmin"], cell["zmax"]],
                          mass_rs=masses[r["subject"]]["ramp_stair"], height_m=masses[r["subject"]]["height_m"],
                          out=out, out_root=out_root))
    tasks.sort(key=lambda t: (t["model"], t["subject"], t["stem"]))
    print(f"{len(tasks)} trials to convert with {a.workers} workers")

    tic = time.perf_counter()
    rows = []
    for i, row in enumerate(_pool_map(convert_one, tasks, a.workers)):
        rows.append(row)
        if row["status"] != "ok":
            print(f"ERROR: {row['subject']} {row['stem']}: {row['reason']}")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(tasks)} trials, {time.perf_counter() - tic:.0f} s", flush=True)
    rows.sort(key=lambda r: (S.subject_num(r["subject"]), r["condition"], r["task"], r["stem"]))
    print(f"conversion: {time.perf_counter() - tic:.1f} s")

    # ---- index.csv, conversion.json, note
    cols = ["subject", "condition", "task", "speed", "mode", "trial", "stem", "folder", "model", "mass_trial_model",
            "status", "reason", "n", "dt", "t0", "dur_s", "n_in_mot", "n_loaded_r", "n_mixed", "n_mixed_inside",
            "n_left_unknown", "n_air_r", "n_air_raw", "n_air_conflict_raw", "n_air_conflict", "n_known_a", "n_known_b",
            "n_known", "n_short_known", "n_valid", "frac_valid", "n_valid_stance", "n_valid_swing", "n_both_loaded",
            "fy_max_bw", "fy_offset_r", "fy_offset_other", "cop_foot_d_p99", "cop_foot_d_max", "id_rms_hip", "id_rms_knee", "id_rms_ankle", "speed_mps", "label", "incline_deg", "stair_in",
            "mass_rs", "height_m", "file", "bytes", "seconds", "warnings"]
    with open(os.path.join(out_root, "index.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    summary = dict(created=created, n_candidates=len(cands) + len(fails), n_closure_fail=len(fails),
                   closure_failures=sorted(fails), closure_list_agrees=agrees, n_no_closure=len(no_closure),
                   n_converted=len(ok), n_errors=len(rows) - len(ok), masses=masses, workers=a.workers,
                   seconds=time.perf_counter() - tic0, limit=a.limit, subjects=subjects,
                   rules=dict(cutoff_hz=CUTOFF_HZ, fy_on=FY_ON, fy_foot=FY_FOOT, air_speed=AIR_SPEED, air_erode=AIR_ERODE,
                              valid_margin=VALID_MARGIN, edge_s=EDGE_S, foot_margin_m=FOOT_MARGIN_M,
                              wrench_min_len=WRENCH_MIN_LEN, height_ratio=HEIGHT_RATIO, stair_in=STAIR_IN,
                              ramp_deg=RAMP_DEG))
    with open(os.path.join(out_root, "conversion.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    if a.note:
        write_note(a.note, summary, rows, footprints, created)
    nv = sum(r["n_valid"] for r in ok)
    print(f"{len(ok)} trials converted ({len(rows) - len(ok)} errors): {sum(r['n'] for r in ok)} frames, {nv} valid; "
          f"{time.perf_counter() - tic0:.0f} s")
    for c in ("level", "ramp5", "ramp15", "stairs"):
        rs = [r for r in ok if r["condition"] == c]
        if rs:
            print(f"  {c:7s} {len(rs):3d} trials, valid {sum(r['n_valid'] for r in rs):6d} "
                  f"({np.mean([r['frac_valid'] for r in rs]):.3f} per trial), mixed {sum(r['n_mixed'] for r in rs)}, "
                  f"airborne conflicts eroded {sum(r['n_air_conflict'] for r in rs)}, "
                  f"id RMS max {max(max(r['id_rms_hip'], r['id_rms_knee'], r['id_rms_ankle']) for r in rs):.4f} N m/kg")
    return 0 if len(ok) == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
