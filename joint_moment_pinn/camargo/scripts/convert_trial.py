#!/usr/bin/env python3
"""Convert one Camargo et al. 2021 trial into one npz file (schema_version '1').

    python -I convert_trial.py ABxx MODE TRIAL [--out FILE.npz] [--overwrite] [--no-compress]

Default output: camargo_data/npz/<ABxx>/<MODE>/<TRIAL>.npz (written atomically: temp file, then
rename).  The subject batch runner is convert_subject.py; it imports convert_trial() from here.

Pipeline (PRE_SPEC.md Amendment A1 items 2-5 with Amendment A2 items 1-2, and the force-balance
check proposed as Amendment A4 on 2026-10-20, parts (i) and (ii); A4 is not yet in PRE_SPEC.md)
  1. camargo_io.load_trial: ik, id, fp, markers, gcRight, conditions (labels, belt speed, metadata).
  2. physics_layer.PhysicsModel.run_ik_table(ik, 6 Hz): InverseDynamicsTool kinematics (pad,
     3rd-order Butterworth forward-backward at 6 Hz, natural quintic spline derivatives) and, per
     frame, tau0 (no external load), B = -J^T of the calcn_r frame Jacobian, p_ref = calcn_r origin.
  3. grf_wrench.right_wrench(fp, markers, t, p_ref, mode, demand_y=tau0[:, pelvis_ty],
     body_weight=model mass x |g|, partial_bw=0.05 on level ground (A5) else 0.15 (A4 ii)) with
     the module defaults otherwise (contacts: vy > 20 N for >= 50 ms,
     foot nearer in >= 90 % of frames, mixed contacts unknown for both legs; gap_tol=25 = A2.1 as
     worded: a marker-stance run without a loaded right plate of at most 25 frames next to a
     right plate contact counts as known with zero wrench; w_filt = OpenSim's coordinate filter
     per known segment, segments shorter than 51 frames unfiltered).
     Vertical force balance (proposed Amendment A4, 2026-10-20; not yet in PRE_SPEC.md):
     (i) where both feet's loads are known, resid = (tau0[pelvis_ty] - filt6(Fy_R + Fy_L)) / (m g);
     runs of >= 10 frames with |resid| > 0.25, and runs of >= 20 frames with resid > 0.20 in right
     single support, are unknown (right foot partly off its plate: level-ground turn2 on FP5);
     (ii) a right plate contact (run of on_plate_r) with >= 20 consecutive frames of
     (tau0[pelvis_ty] - filt6(Fy_R per A1/A2-known segment)) / (m g) > 0.15 while the left foot is
     provably airborne (marker rule, on no plate, heel > 3 cm above its local minimum within
     +-1 s, >= 10 frames from any left ground contact; treadmill: heel and toe) is unknown as a
     whole (the foot stays planted partly off the plate for the whole contact).
  4. known = right_wrench's known_filt (A2.2: known segments shorter than 51 frames stay
     unknown); valid = grf_wrench.valid_mask(known, label, t) (25-frame margin, 0.5 s edges, not
     'idle').
  5. tau_target = tau0[targets] + B[targets] @ w_filt (float64, then stored as float32), NaN where
     not known.

npz keys (float32 unless stated; n = ik frames; coordinates in model CoordinateSet order = ik
column order; generalised forces in N m, pelvis_t* in N; nothing is mass-normalised)
  t (n,) float64 s         ik Header
  q, qd, qdd (n, 23)       rad, rad/s, rad/s^2 (m, m/s, m/s^2 for pelvis_tx/ty/tz)
  tau0 (n, 23)             inverse dynamics without external load
  B (n, 3, 6)              rows hip_flexion_r, knee_angle_r, ankle_angle_r; columns Fx Fy Fz Mx My Mz
  p_ref (n, 3) m           calcn_r origin in ground (wrench reference point)
  w_raw (n, 6)             right-foot wrench [F; M about p_ref] in ground, plates unfiltered
                           (0 where no right-assigned contact is loaded; trust only where known)
  w_filt (n, 6)            6 Hz filtered per known segment, NaN where not known
  tau_target (n, 3)        tau0[targets] + B @ w_filt, NaN where not known
  tau_id (n, 23)           released id table (<coord>_moment / pelvis_t*_force), NaN preserved
  valid, stance_r, on_plate_r, known, mixed (n,) bool
  label (n,) str           conditions label at each frame; 'treadmill' on the treadmill
  speed_mps (n,)           treadmill belt speed (conditions 'speed'), NaN in other modes
  gc_right (n,)            gcRight HeelStrike gait-cycle percentage
  scalars: subject, mode, trial, leading_leg ('r'/'l', '' on the treadmill), schema_version (str);
           incline_deg (NaN unless ramp), stair_in (NaN unless stair), mass_model (OpenSim model
           total mass, kg), mass_info (SubjectInfo Weight, kg), height_m (SubjectInfo Height) as
           float64 (float32 would turn 12.416 into 12.41600037 and break threshold comparisons);
           coord_names (23,) str, target_names (3,) str.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

import camargo_io as C  # noqa: E402
import grf_wrench as G  # noqa: E402
from physics_layer import PhysicsModel, TARGETS  # noqa: E402

OUT_ROOT = "/path/to/pinn_feasibility/camargo_data/npz"
SCHEMA_VERSION = "1"
CUTOFF_HZ = 6.0
PELVIS_FORCES = ("pelvis_tx", "pelvis_ty", "pelvis_tz")
F32_KEYS = ("q", "qd", "qdd", "tau0", "B", "p_ref", "w_raw", "w_filt", "tau_target", "tau_id",
            "speed_mps", "gc_right")
BOOL_KEYS = ("valid", "stance_r", "on_plate_r", "known", "mixed")
NPZ_KEYS = (("t",) + F32_KEYS + BOOL_KEYS +
            ("label", "subject", "mode", "trial", "incline_deg", "stair_in", "leading_leg",
             "mass_model", "mass_info", "height_m", "coord_names", "target_names", "schema_version"))

__all__ = ["convert_trial", "npz_path", "id_column", "row_from_npz", "OUT_ROOT", "NPZ_KEYS",
           "SCHEMA_VERSION"]


def npz_path(ab, mode, stem, root=None):
    """<root>/<ab>/<mode>/<stem>.npz; root defaults to the module's OUT_ROOT at call time."""
    return os.path.join(root or OUT_ROOT, ab, mode, stem + ".npz")


def id_column(coord):
    """Released id column of a model coordinate."""
    return coord + ("_force" if coord in PELVIS_FORCES else "_moment")


def _on_clock(t, df, cols, what, warns):
    """Columns of df at the ik times t.  Direct when df's Header equals t (every AB06/AB09 trial);
    otherwise the nearest sample within a quarter frame, NaN where there is none (with a warning)."""
    th = df["Header"].to_numpy(dtype=float)
    X = df[cols].to_numpy(dtype=float)
    if th.size == t.size and np.max(np.abs(th - t)) <= 1e-6:
        return X
    dt = float(np.median(np.diff(t)))
    j = np.clip(np.searchsorted(th, t), 1, th.size - 1)
    j = np.where(np.abs(t - th[j - 1]) <= np.abs(th[j] - t), j - 1, j)
    ok = np.abs(th[j] - t) <= 0.25 * dt
    out = np.full((t.size, len(cols)), np.nan)
    out[ok] = X[j[ok]]
    warns.append(f"{what} clock differs from ik ({th.size} vs {t.size} frames, start "
                 f"{th[0] - t[0]:+.4f} s); matched {int(ok.sum())}/{t.size} frames by time")
    return out


def _condition_value(mode, stem, meta, warns):
    """incline_deg, stair_in from the conditions metadata, checked against the stem's condition."""
    incline, stair = np.nan, np.nan
    st = C.parse_stem(stem)
    cond = st.get("cond")
    if mode == "ramp":
        incline = float(meta.get("rampIncline", np.nan))
        exp = C.RAMP_INCLINES[cond - 1] if cond and 1 <= cond <= len(C.RAMP_INCLINES) else None
        if exp is None or not np.isfinite(incline) or abs(incline - exp) > 1e-6:
            warns.append(f"rampIncline {incline} does not match the stem condition {cond} "
                         f"(expected {exp})")
    elif mode == "stair":
        stair = float(meta.get("stairHeight", np.nan))
        exp = C.STAIR_HEIGHTS[cond - 1] if cond and 1 <= cond <= len(C.STAIR_HEIGHTS) else None
        if exp is None or not np.isfinite(stair) or abs(stair - exp) > 1e-6:
            warns.append(f"stairHeight {stair} does not match the stem condition {cond} "
                         f"(expected {exp})")
    return incline, stair


def _labels_summary(label):
    return ";".join(sorted(set(np.asarray(label).tolist())))


def _write_npz(path, arrays, compress=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as fh:
            (np.savez_compressed if compress else np.savez)(fh, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def convert_trial(pm, ab, mode, stem, out=None, info=None, compress=True):
    """Convert one trial; returns an index row (dict).  Exceptions propagate to the caller.

    pm: PhysicsModel of subject ab (load once, reuse for all its trials).
    info: (mass_kg, height_m) from SubjectInfo; looked up when None.
    """
    tm = {}
    warns = []
    out = out or npz_path(ab, mode, stem)
    if info is None:
        si = C.subject_info().loc[ab]
        info = (float(si["mass_kg"]), float(si["height_m"]))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tic = time.perf_counter()
        tr = C.load_trial(ab, mode, stem)
        tm["load"] = time.perf_counter() - tic
        t = tr["t"]
        n = t.size
        if mode != "treadmill" and tr["labels"] is None:
            # camargo_io would label every frame 'treadmill'; A1 4(c) could not drop 'idle'
            raise ValueError("conditions file has no 'labels' table")
        if mode == "treadmill" and tr["speed"] is None:
            warns.append("conditions file has no 'speed' table: speed_mps is NaN")

        # ---- kinematics, tau0, B, p_ref (PRE_SPEC A1 item 2)
        tic = time.perf_counter()
        r = pm.run_ik_table(tr["ik"], CUTOFF_HZ)
        tm["physics"] = time.perf_counter() - tic
        if r["t"].shape != t.shape or np.max(np.abs(r["t"] - t)) > 0:
            raise RuntimeError("physics_layer returned a different time vector")
        idx = [pm.target_idx[nm] for nm in TARGETS]

        # ---- right-foot wrench and mask (A1 items 3-4, A2 items 1-2)
        tic = time.perf_counter()
        fp, mk = tr["fp"], tr["markers"]
        fpd = G.plates_at(fp, t)
        contacts = G.plate_contacts(fp, mk, t, fpd=fpd)
        sides = G.authors_plate_sides(fp, mk, t, fpd=fpd)
        ity = pm.coord_names.index("pelvis_ty")
        rw = G.right_wrench(fp, mk, t, r["p_ref"], mode=mode, contacts=contacts,
                            demand_y=r["tau0"][:, ity],
                            body_weight=pm.mass * float(np.linalg.norm(pm.g)),  # A4
                            partial_bw=(G.PARTIAL_BW_LEVELGROUND if mode == "levelground"
                                        else G.PARTIAL_BW))  # A5: 0.05 BW on level ground, else 0.15
        known = np.asarray(rw["known_filt"], dtype=bool)   # A2.2: short known segments stay unknown
        valid = G.valid_mask(known, tr["label"], t)
        w_filt = np.asarray(rw["w_filt"], dtype=float)
        tau0_t = r["tau0"][:, idx]
        B_t = r["B"][:, idx, :]
        tau_target = tau0_t + np.einsum("nij,nj->ni", B_t, w_filt)
        tau_target[~known] = np.nan
        tm["wrench"] = time.perf_counter() - tic
        bad = valid & ~np.isfinite(tau_target).all(axis=1)
        if bad.any():
            warns.append(f"{int(bad.sum())} valid frames without a finite tau_target")
        n_bug = sum(1 for c in contacts if c["foot"] in ("r", "l") and c["foot"] != sides[c["plate"]])
        if n_bug:
            warns.append(f"{n_bug} contacts on a plate the authors' per-trial rule gave to the other "
                         f"foot (" + ",".join(sorted({c['plate'] for c in contacts if c['foot'] in ('r', 'l')
                                                       and c['foot'] != sides[c['plate']]})) + ")")
        unb = np.asarray(rw["unbalanced"], dtype=bool)
        if unb.any():
            ur = list(zip(*G._runs(unb)))
            warns.append(f"force balance: {int(unb.sum())} frames in {len(ur)} runs unknown ("
                         + ", ".join(f"{t[a]:.2f}-{t[b - 1]:.2f} s {tr['label'][a]}" for a, b in ur[:4])
                         + (", ..." if len(ur) > 4 else "") + ")")
        part = np.asarray(rw["partial"], dtype=bool)
        if part.any():
            pr = list(zip(*G._runs(part)))
            warns.append(f"partial right contacts (A4 ii): {len(pr)} contacts, {int(part.sum())} frames unknown ("
                         + ", ".join(f"{t[a]:.2f}-{t[b - 1]:.2f} s {tr['label'][a]}" for a, b in pr[:4])
                         + (", ..." if len(pr) > 4 else "") + ")")
        n_mixed_c = sum(1 for c in contacts if c["foot"] == "mixed")
        if n_mixed_c:
            warns.append(f"{n_mixed_c} mixed contacts ("
                         + ",".join(sorted({c['plate'] for c in contacts if c['foot'] == 'mixed'})) + ")")

        # ---- released id, gait cycle, labels, speed, metadata
        idcols = [id_column(c) for c in pm.coord_names]
        miss = [c for c in idcols if c not in tr["id"].columns]
        if miss:
            raise KeyError(f"id table lacks {miss}")
        tau_id = _on_clock(t, tr["id"], idcols, "id", warns)
        if tr["gcRight"] is not None:
            gc_right = _on_clock(t, tr["gcRight"], ["HeelStrike"], "gcRight", warns)[:, 0]
        else:
            gc_right = np.full(n, np.nan)
            warns.append("gcRight file missing: gc_right is NaN")
        label = np.asarray([str(x) for x in tr["label"]], dtype=str)
        speed = np.asarray(tr["speed_mps"], dtype=float)
        if mode == "treadmill":
            if not np.isfinite(speed).all():
                warns.append(f"belt speed NaN on {int((~np.isfinite(speed)).sum())} frames")
        else:
            speed = np.full(n, np.nan)
        meta = tr["meta"]
        incline, stair = _condition_value(mode, stem, meta, warns)
        lead = meta.get("leading_leg") or ""
    for w in caught:
        warns.append(f"{w.category.__name__}: {w.message}")

    arrays = dict(
        t=np.asarray(t, dtype=np.float64),
        q=r["q"], qd=r["qd"], qdd=r["qdd"], tau0=r["tau0"], B=B_t, p_ref=r["p_ref"],
        w_raw=rw["w_raw"], w_filt=w_filt, tau_target=tau_target, tau_id=tau_id,
        speed_mps=speed, gc_right=gc_right,
        valid=valid, stance_r=rw["stance_r"], on_plate_r=rw["on_plate_r"], known=known,
        mixed=rw["mixed"],
        label=label,
        subject=np.array(ab), mode=np.array(mode), trial=np.array(stem),
        incline_deg=np.float64(incline), stair_in=np.float64(stair), leading_leg=np.array(str(lead)),
        mass_model=np.float64(pm.mass), mass_info=np.float64(info[0]), height_m=np.float64(info[1]),
        coord_names=np.array(pm.coord_names, dtype=str), target_names=np.array(TARGETS, dtype=str),
        schema_version=np.array(SCHEMA_VERSION))
    for k in F32_KEYS:
        arrays[k] = np.ascontiguousarray(arrays[k], dtype=np.float32)
    for k in BOOL_KEYS:
        arrays[k] = np.ascontiguousarray(arrays[k], dtype=bool)
    if set(arrays) != set(NPZ_KEYS):
        raise RuntimeError(f"schema mismatch: {sorted(set(arrays) ^ set(NPZ_KEYS))}")
    tic = time.perf_counter()
    _write_npz(out, arrays, compress=compress)
    tm["save"] = time.perf_counter() - tic

    tid = tau_id[:, idx]
    return dict(
        subject=ab, mode=mode, trial=stem, status="ok", reason="", n=n,
        n_valid=int(valid.sum()), n_valid_stance=int((valid & arrays["stance_r"]).sum()),
        frac_valid=round(float(valid.mean()), 4) if n else 0.0,
        incline_deg=incline, stair_in=stair, leading_leg=str(lead), labels=_labels_summary(label),
        n_known=int(known.sum()), n_mixed=int(arrays["mixed"].sum()),
        n_on_plate_r=int(arrays["on_plate_r"].sum()),
        n_tolerated=int(np.asarray(rw["tolerated"]).sum()), n_unbalanced=int(unb.sum()),
        n_partial=int(part.sum()),
        n_valid_id_nan=int((valid & ~np.isfinite(tid).all(axis=1)).sum()),
        assign_bug=int(n_bug > 0),
        warnings=" | ".join(warns), file=os.path.relpath(out, os.path.dirname(os.path.dirname(os.path.dirname(out)))),
        bytes=os.path.getsize(out),
        sec_load=round(tm["load"], 3), sec_physics=round(tm["physics"], 3),
        sec_wrench=round(tm["wrench"], 3), sec_save=round(tm["save"], 3),
        seconds=round(sum(tm.values()), 3))


def row_from_npz(path):
    """Index statistics recomputed from an existing npz (used when a trial is not reconverted)."""
    with np.load(path, allow_pickle=False) as z:
        valid, st = z["valid"], z["stance_r"]
        names = [str(x) for x in z["target_names"]]
        coords = [str(x) for x in z["coord_names"]]
        tid = z["tau_id"][:, [coords.index(c) for c in names]]
        n = int(valid.size)
        return dict(
            subject=str(z["subject"]), mode=str(z["mode"]), trial=str(z["trial"]), status="exists",
            reason="", n=n, n_valid=int(valid.sum()), n_valid_stance=int((valid & st).sum()),
            frac_valid=round(float(valid.mean()), 4) if n else 0.0,
            incline_deg=float(z["incline_deg"]), stair_in=float(z["stair_in"]),
            leading_leg=str(z["leading_leg"]), labels=_labels_summary(z["label"]),
            n_known=int(z["known"].sum()), n_mixed=int(z["mixed"].sum()),
            n_on_plate_r=int(z["on_plate_r"].sum()), n_tolerated="", n_unbalanced="", n_partial="",
            n_valid_id_nan=int((valid & ~np.isfinite(tid).all(axis=1)).sum()),
            assign_bug="", warnings="", bytes=os.path.getsize(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert one Camargo trial to npz (schema 1)")
    ap.add_argument("subject")
    ap.add_argument("mode", choices=C.MODES)
    ap.add_argument("trial", help="file stem, e.g. treadmill_01_01")
    ap.add_argument("--out", help="output npz (default camargo_data/npz/<subject>/<mode>/<trial>.npz)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-compress", action="store_true")
    a = ap.parse_args(argv)
    out = a.out or npz_path(a.subject, a.mode, a.trial)
    if os.path.exists(out) and not a.overwrite:
        print(f"{out} exists (use --overwrite)")
        return 0
    tic = time.perf_counter()
    pm = PhysicsModel(C.model_path(a.subject))
    t_model = time.perf_counter() - tic
    row = convert_trial(pm, a.subject, a.mode, a.trial, out=out, compress=not a.no_compress)
    print(f"model load {t_model:.2f} s")
    for k, v in row.items():
        print(f"  {k}: {v}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
