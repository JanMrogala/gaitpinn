#!/usr/bin/env python3
"""Independent verifier of gate K1 (closure) and of the valid-frame mask (PRE_SPEC A1 items 3-6, A2 items 1-4,
and the vertical force-balance rule drafted as Amendment A4 on 2026-10-20 (parts (i) frames and (ii) whole right
contacts; appended to PRE_SPEC.md at 20:40, text identical to scratchpad/partialfix/A4_draft.txt), which the npz
masks contain).

    python -I k1_closure.py run    [--subjects AB06 AB09 AB10] [--workers 6] [--md PATH] [--out DIR]
    python -I k1_closure.py render [--md PATH] [--out DIR]     (markdown again from the pickled results of `run`)
    python -I k1_closure.py probe ABxx MODE TRIAL          (per-trial numbers, for inspection)
    other subcommands (leak, cop, lag, shear, mlcheck, window, extent, episodes, a1diff): targeted diagnostics
    behind section G of the tables.

Inputs: the converted npz files (camargo_data/npz/<ABxx>/<mode>/<trial>.npz, written by
convert_trial.py) and, for the raw cross-checks only, the raw .mat files read through
camargo_io.decode_mat (mcos_table in an isolated scipy<1.17 subprocess).  Nothing from
grf_wrench / convert_trial is used to compute a checked quantity, except
grf_wrench.foot_on_ground_markers (the port of the authors' marker rule), which is itself
checked here by rebuilding the authors' released-id NaN mask (RemoveInvalidRegions.m).
The mask is rebuilt here from raw fp/markers (contacts, feet, marker rule) plus the npz tau0[pelvis_ty]
(the whole-body vertical force demand used by A4), with my own code for A1 4(a), A2.1 (as worded),
A4 (i) and (ii) (as worded in PRE_SPEC.md Amendment A4), A2.2 and A1 4(b),(c).

filt6 = Vicon.Filter as in RUN_OSIM.m:33 / Filter.m:31-52: butter(2, k*fc*2*dt), k=(sqrt(2)-1)^-0.25,
MATLAB filtfilt (odd reflection, 3*(nfilt-1) = 6 padding samples, steady-state initial conditions;
identical to scipy filtfilt(padtype='odd', padlen=6)), applied column-wise to each NaN-free run
(runs of <= 6 samples are left unfiltered).  K1 is computed with filt6 on the whole trial ('whole', what
RUN_OSIM.m:33 did) and per contiguous known segment ('seg', unknown frames set to NaN first); both are reported.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402

import camargo_io as C  # noqa: E402

NPZ_ROOT = "/path/to/pinn_feasibility/camargo_data/npz"
MD_DEFAULT = "/path/to/pinn_feasibility/camargo/notes/k1_closure_tables.md"
TARGETS = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
JOINT = ("hip", "knee", "ankle")
G0 = 9.80665
MARGIN = 25
EDGE_S = 0.5


# ------------------------------------------------------------------------------------------
# signal helpers
# ------------------------------------------------------------------------------------------
def runs(mask):
    """(starts, ends) of True runs, ends exclusive."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


_VB = {}


def _vicon_ba(dt, fc):
    key = (round(dt, 9), fc)
    if key not in _VB:
        k = (np.sqrt(2.0) - 1.0) ** -0.25
        _VB[key] = butter(2, k * fc * 2.0 * dt)
    return _VB[key]


def vicon_filter(x, dt, fc=6.0):
    """Vicon.Filter (Filter.m): per column, per NaN-free run, MATLAB filtfilt of butter(2, k*2*fc*dt)."""
    x = np.asarray(x, dtype=float)
    one = x.ndim == 1
    X = x[:, None] if one else x
    b, a = _vicon_ba(dt, fc)
    out = np.full(X.shape, np.nan)
    for j in range(X.shape[1]):
        col = X[:, j]
        for s, e in zip(*runs(np.isfinite(col))):
            if e - s <= 6:
                out[s:e, j] = col[s:e]
            else:
                out[s:e, j] = filtfilt(b, a, col[s:e], padtype="odd", padlen=6)
    return out[:, 0] if one else out


def osim_pad(x, npad):
    """Signal::Pad (OpenSim Signal.cpp): s[i] = 2 x[0] - x[npad - i] (prefix), s[npad+N+k] = 2 x[N-1] - x[N-2-k]."""
    N = x.shape[0]
    pre = np.stack([2.0 * x[0] - x[npad - i] for i in range(npad)]) if npad else x[:0]
    post = np.stack([2.0 * x[N - 1] - x[N - 2 - k] for k in range(npad)]) if npad else x[:0]
    return np.concatenate([pre, x, post], axis=0)


def osim_lowpass(x, dt, fc):
    """Signal::LowpassIIR as a direct recursion (coefficients from wa = tan(pi fc T)), forward then backward,
    each pass copying its first 3 inputs."""
    wa = np.tan(2.0 * np.pi * fc * dt / 2.0)
    wa2, wa3 = wa * wa, wa * wa * wa
    den = (wa + 1.0) * (wa * wa + wa + 1.0)
    a0 = wa3 / den
    a1 = a2 = 3.0 * a0
    a3 = a0
    b1 = (3.0 * wa3 + 2.0 * wa2 - 2.0 * wa - 3.0) / den
    b2 = (3.0 * wa3 - 2.0 * wa2 - 2.0 * wa + 3.0) / den
    b3 = (wa - 1.0) * (wa2 - wa + 1.0) / den

    def one(sig):
        f = np.empty_like(sig)
        f[:3] = sig[:3]
        for i in range(3, sig.shape[0]):
            f[i] = (a0 * sig[i] + a1 * sig[i - 1] + a2 * sig[i - 2] + a3 * sig[i - 3]
                    - b1 * f[i - 1] - b2 * f[i - 2] - b3 * f[i - 3])
        return f
    y = one(np.asarray(x, dtype=float))
    return one(y[::-1].copy())[::-1].copy()


def movmean(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")


# ------------------------------------------------------------------------------------------
# data access
# ------------------------------------------------------------------------------------------
def npz_path(ab, mode, stem):
    return os.path.join(NPZ_ROOT, ab, mode, stem + ".npz")


def load_npz(ab, mode, stem):
    with np.load(npz_path(ab, mode, stem), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_raw(ab, mode, stem, sensors=("fp", "markers", "id", "conditions")):
    """Raw tables/metadata of one trial: {sensor: {var: DataFrame | metadata}} via camargo_io.decode_mat."""
    md = C.mode_dir(ab, mode)
    paths = [os.path.join(md, s, stem + ".mat") for s in sensors]
    dec = C.decode_mat(paths)
    out = {}
    for s, d in zip(sensors, dec):
        out[s] = d
    return out


def table(d):
    import pandas as pd
    tabs = [v for v in d.values() if isinstance(v, pd.DataFrame)]
    if len(tabs) != 1:
        raise RuntimeError(f"expected one table, got {list(d)}")
    return tabs[0]


def plate_list(fp):
    return [c[:-3] for c in fp.columns if c.endswith("_vx")]


def fp_at(fp, t):
    """{plate: (F (n,3), P (n,3))} sampled at times t by linear interpolation of the 1000 Hz samples."""
    tf = fp["Header"].to_numpy(dtype=float)
    out = {}
    for p in plate_list(fp):
        F = np.column_stack([np.interp(t, tf, fp[f"{p}_v{a}"].to_numpy(dtype=float)) for a in "xyz"])
        P = np.column_stack([np.interp(t, tf, fp[f"{p}_p{a}"].to_numpy(dtype=float)) for a in "xyz"])
        out[p] = (F, P)
    return out


def marker_xyz(mk, t, name):
    """Marker (n,3) in m at times t (direct when the clocks agree)."""
    tm = mk["Header"].to_numpy(dtype=float)
    X = mk[[f"{name}_{a}" for a in "xyz"]].to_numpy(dtype=float) / 1000.0
    if tm.size == t.size and np.max(np.abs(tm - t)) < 1e-6:
        return X
    return np.column_stack([np.interp(t, tm, X[:, j]) for j in range(3)])


def foot_mid(mk, t, side):
    S = side.upper()
    return 0.5 * (marker_xyz(mk, t, f"{S}_Heel") + marker_xyz(mk, t, f"{S}_Toe_Tip"))


# ------------------------------------------------------------------------------------------
# authors' per-trial plate sides (correlateForcePlates.m) and loads (createExternalLoads.m)
# ------------------------------------------------------------------------------------------
def authors_sides(fp, mk):
    """correlateForcePlates.m: fp interpolated to the marker clock (:31); foot point = mean(Heel,
    Toe_Tip)/1000 (:45-55); pressed = vy > 100 N (:60-62); leftAmount = mean(dL < dR) over pressed
    samples (NaN compares False); 'l' iff leftAmount > 0.5, default 'r' (:73, :88-90)."""
    tm = mk["Header"].to_numpy(dtype=float)
    fpm = fp_at(fp, tm)
    mr, ml = foot_mid(mk, tm, "r"), foot_mid(mk, tm, "l")
    sides = {}
    for p, (F, P) in fpm.items():
        pressed = F[:, 1] > 100.0
        with np.errstate(invalid="ignore"):
            left = np.linalg.norm(P - ml, axis=1) < np.linalg.norm(P - mr, axis=1)
        sides[p] = "l" if (pressed.any() and left[pressed].mean() > 0.5) else "r"
    return sides


def wrench_from(Fs, Ps, p_ref):
    """Sum of forces F (at COP P) moved to p_ref: [F, (P - p_ref) x F]."""
    w = np.zeros((p_ref.shape[0], 6))
    for F, P in zip(Fs, Ps):
        w[:, :3] += F
        w[:, 3:] += np.cross(P - p_ref, F)
    return w


def contacts_of(fpd, mr, ml, vy_min=20.0, nmin=10, frac=0.9):
    """Plate contacts on the given grid: runs of vy > vy_min lasting >= nmin samples; foot 'r'/'l' if
    that foot's heel-toe midpoint is strictly nearer to the COP in >= frac of the samples, else 'mixed'."""
    out = []
    for p, (F, P) in fpd.items():
        s, e = runs(F[:, 1] > vy_min)
        dR = np.linalg.norm(P - mr, axis=1)
        dL = np.linalg.norm(P - ml, axis=1)
        for a, b in zip(s, e):
            if b - a < nmin:
                continue
            with np.errstate(invalid="ignore"):
                fr = float(np.mean(dR[a:b] < dL[a:b]))
                fl = float(np.mean(dL[a:b] < dR[a:b]))
            foot = "r" if fr >= frac else ("l" if fl >= frac else "mixed")
            out.append(dict(plate=p, i0=int(a), i1=int(b), foot=foot, fr=fr, fl=fl,
                            peak=float(F[a:b, 1].max()),
                            n_nan=int((~(np.isfinite(dR[a:b]) & np.isfinite(dL[a:b]))).sum())))
    out.sort(key=lambda c: (c["i0"], c["plate"]))
    return out


# ------------------------------------------------------------------------------------------
# per-trial analysis
# ------------------------------------------------------------------------------------------
VARIANTS = ("A1_whole", "A1_seg", "A2_whole", "A2_seg", "A2_thr20", "B_target")
PELVIS_T = ("pelvis_tx", "pelvis_ty", "pelvis_tz")


def _acc():
    return dict(n=0, sse=np.zeros(3), ssr=np.zeros(3), maxabs=np.zeros(3), sum_e=np.zeros(3))


def _add(acc, est, ref, sel):
    if not sel.any():
        return
    e = est[sel] - ref[sel]
    acc["n"] += int(sel.sum())
    acc["sse"] += np.sum(e * e, axis=0)
    acc["ssr"] += np.sum(ref[sel] ** 2, axis=0)
    acc["sum_e"] += np.sum(e, axis=0)
    acc["maxabs"] = np.maximum(acc["maxabs"], np.max(np.abs(e), axis=0))


def _raw_label_on(t, labels_df):
    th = labels_df["Header"].to_numpy(dtype=float)
    lab = labels_df["Label"].astype(str).to_numpy()
    j = np.clip(np.searchsorted(th, t), 0, th.size - 1)
    jm = np.clip(j - 1, 0, th.size - 1)
    j = np.where(np.abs(th[jm] - t) < np.abs(th[j] - t), jm, j)
    return lab[j], np.abs(th[j] - t)


def _speed_rel(X, dt):
    """|velocity| of a marker (n,3) [m/s], central differences, 5-frame moving mean."""
    v = np.gradient(X, dt, axis=0)
    s = np.linalg.norm(v, axis=1)
    s = np.where(np.isfinite(s), s, np.nan)
    return movmean(np.nan_to_num(s, nan=0.0), 5)


def _near_any(mask, m):
    """True where a True frame of mask lies within |i - j| < m."""
    n = mask.size
    c = np.concatenate([[0], np.cumsum(mask)])
    lo = np.clip(np.arange(n) - (m - 1), 0, n)
    hi = np.clip(np.arange(n) + m, 0, n)
    return (c[hi] - c[lo]) > 0


def osim_mass(path):
    """Sum of <mass> elements of the .osim (regex; the file is treated as text data)."""
    with open(path, "r", errors="replace") as fh:
        txt = fh.read()
    body = re.findall(r"<Body\b[^>]*>.*?</Body>", txt, flags=re.S)
    return float(sum(float(m) for b in body for m in re.findall(r"<mass>\s*([-+0-9.eE]+)\s*</mass>", b)[:1]))


def _long_runs(mask, nmin):
    """True on the True runs of mask lasting >= nmin frames."""
    out = np.zeros(mask.size, bool)
    for a, b in zip(*runs(mask)):
        if b - a >= nmin:
            out[a:b] = True
    return out


def _drop_short(mask, nmin):
    """mask with its True runs shorter than nmin frames set False."""
    out = mask.copy()
    for a, b in zip(*runs(mask)):
        if b - a < nmin:
            out[a:b] = False
    return out


def _tolerate(gap, on_plate, tol=MARGIN):
    """A2.1 as worded: runs of gap frames of at most tol frames whose neighbour (frame before or after the run)
    lies inside a plate contact of that foot."""
    n = gap.size
    out = np.zeros(n, bool)
    for a, b in zip(*runs(gap)):
        if b - a <= tol and ((a > 0 and on_plate[a - 1]) or (b < n and on_plate[b])):
            out[a:b] = True
    return out


def _vicon_per_segment(x, seg, dt, min_len):
    """filt6 (Vicon.Filter) of a 1-D signal per contiguous True run of seg lasting >= min_len frames; NaN elsewhere."""
    b, a = _vicon_ba(dt, 6.0)
    out = np.full(x.size, np.nan)
    for s, e in zip(*runs(seg)):
        if e - s >= min_len:
            out[s:e] = filtfilt(b, a, x[s:e], padtype="odd", padlen=6)
    return out


def _majority(lab):
    vals, cnt = np.unique(np.asarray(lab, dtype=str), return_counts=True)
    return str(vals[np.argmax(cnt)]) if vals.size else ""


def analyse(ab, mode, stem, frames_vs=(), frames_inv=(), keep_series=False):
    """All per-trial checks; returns a dict (accumulators, per-trial rows, raw inspections)."""
    import grf_wrench as G  # only foot_on_ground_markers (the authors' marker rule port) is used
    tic = time.perf_counter()
    z = load_npz(ab, mode, stem)
    raw = load_raw(ab, mode, stem)
    fp, mk, idt = table(raw["fp"]), table(raw["markers"]), table(raw["id"])
    cond = raw["conditions"]
    t = z["t"].astype(float)
    n = t.size
    dt = float(np.median(np.diff(t)))
    names = [str(x) for x in z["coord_names"]]
    idx = [names.index(c) for c in TARGETS]
    mass = float(z["mass_model"])
    BW = mass * G0
    tau0 = z["tau0"].astype(float)
    B = z["B"].astype(float)
    p_ref = z["p_ref"].astype(float)
    w_raw = z["w_raw"].astype(float)
    known, valid, stance = z["known"], z["valid"], z["stance_r"]
    on_r, mixed = z["on_plate_r"], z["mixed"]
    tau_id = z["tau_id"][:, idx].astype(float)
    target = z["tau_target"].astype(float)
    label = z["label"].astype(str)
    treadmill = mode == "treadmill"
    out = dict(ab=ab, mode=mode, stem=stem, n=n, mass=mass, mass_info=float(z["mass_info"]))
    out["test_cond"] = bool((mode == "ramp" and abs(float(z["incline_deg"]) - 18.0) < 1e-9)
                            or (mode == "stair" and abs(float(z["stair_in"]) - 7.0) < 1e-9))
    chk = {}
    tp = tau0[:, [names.index(c) for c in PELVIS_T]]

    # ---- raw cross-checks of stored arrays: released id, clocks
    th = idt["Header"].to_numpy(dtype=float)
    chk["id_clock_equal"] = bool(th.size == n and np.max(np.abs(th - t)) < 1e-9)
    rid = idt[[c + "_moment" for c in TARGETS]].to_numpy(dtype=float)
    if chk["id_clock_equal"]:
        fin = np.isfinite(rid)
        chk["id_nan_pattern_equal"] = bool(np.array_equal(fin, np.isfinite(tau_id)))
        chk["id_maxdiff"] = float(np.max(np.abs(rid[fin] - tau_id[fin]))) if fin.any() else 0.0
    tf = fp["Header"].to_numpy(dtype=float)
    jj = np.clip(np.searchsorted(tf, t), 1, tf.size - 1)
    chk["ik_to_fp_grid_max_s"] = float(np.max(np.minimum(np.abs(tf[jj] - t), np.abs(tf[jj - 1] - t))))
    tm = mk["Header"].to_numpy(dtype=float)
    chk["markers_clock_equal"] = bool(tm.size == n and np.max(np.abs(tm - t)) < 1e-9)

    # ---- plates at the ik times, feet, contacts (independent re-implementation of A1 item 3)
    fpd = fp_at(fp, t)
    plates = list(fpd)
    mr, ml = foot_mid(mk, t, "r"), foot_mid(mk, t, "l")
    cons = contacts_of(fpd, mr, ml)
    sides = authors_sides(fp, mk)
    my_on_r = np.zeros(n, bool)
    my_on_l = np.zeros(n, bool)
    my_mixed = np.zeros(n, bool)
    FR = np.zeros((n, 3))
    FL = np.zeros((n, 3))
    w_my = np.zeros((n, 6))
    cop_y_r = np.full(n, np.nan)
    for c in cons:
        a, b = c["i0"], c["i1"]
        F, P = fpd[c["plate"]]
        if c["foot"] == "r":
            my_on_r[a:b] = True
            FR[a:b] += F[a:b]
            w_my[a:b] += wrench_from([F[a:b]], [P[a:b]], p_ref[a:b])
            cop_y_r[a:b] = P[a:b, 1]
        elif c["foot"] == "l":
            my_on_l[a:b] = True
            FL[a:b] += F[a:b]
        else:
            my_mixed[a:b] = True
    bug_contacts = [c for c in cons if c["foot"] in ("r", "l") and c["foot"] != sides[c["plate"]]]
    out["bug"] = bool(bug_contacts)
    out["bug_desc"] = ";".join(f"{c['plate']}@{t[c['i0']]:.2f}s:{c['foot']}(side {sides[c['plate']]})"
                               for c in bug_contacts)
    out["n_contacts"] = dict(r=sum(c["foot"] == "r" for c in cons), l=sum(c["foot"] == "l" for c in cons),
                             mixed=sum(c["foot"] == "mixed" for c in cons))
    out["sides"] = "".join(sides[p] for p in plates)
    out["plates"] = ",".join(plates)
    chk["w_raw_maxdiff_N_or_Nm"] = float(np.max(np.abs(w_my - w_raw)))
    chk["on_plate_r_equal"] = bool(np.array_equal(my_on_r, on_r))
    chk["mixed_equal"] = bool(np.array_equal(my_mixed, mixed))
    # marker rule (authors' simulatedFSRFromTRC port, verified below by rebuilding the released NaN mask)
    if not treadmill:
        fsr_r = G.foot_on_ground_markers(mk, t, "r")
        fsr_l = G.foot_on_ground_markers(mk, t, "l")
    else:
        fsr_r = fsr_l = None
    # right contacts with frames whose COP is nearer the left foot (shared-plate leak inside an 'r' contact)
    leak = np.zeros(n, bool)
    far = np.zeros(n, bool)
    for c in cons:
        if c["foot"] != "r":
            continue
        F, P = fpd[c["plate"]]
        a, b = c["i0"], c["i1"]
        dR = np.linalg.norm(P[a:b] - mr[a:b], axis=1)
        dL = np.linalg.norm(P[a:b] - ml[a:b], axis=1)
        leak[a:b] |= dL <= dR
        far[a:b] |= dR > 0.3
    out["leak_valid"] = int((leak & valid).sum())
    out["far_valid"] = int((far & valid).sum())
    out["leak_valid_maxFy"] = float(np.max(np.abs(FR[leak & valid, 1]))) if (leak & valid).any() else 0.0
    out["far_valid_maxFy"] = float(np.max(np.abs(FR[far & valid, 1]))) if (far & valid).any() else 0.0
    # left foot on the ground (independent, height based): heel or toe marker within 3 cm of the
    # lowest point it reaches within +-1 s (works on the treadmill, stairs and ramps)
    from scipy.ndimage import minimum_filter1d
    lgr = np.zeros(n, bool)
    lgr_heel = np.zeros(n, bool)
    for nm in ("L_Heel", "L_Toe_Tip"):
        y = marker_xyz(mk, t, nm)[:, 1]
        yy = np.where(np.isfinite(y), y, np.inf)
        low = (y - minimum_filter1d(yy, size=401, mode="nearest")) < 0.03
        lgr |= low
        if nm == "L_Heel":
            lgr_heel = low
    # lowest left heel/toe marker relative to the right contact's COP height: during plate contacts the lower
    # marker is 0.00-0.05 m above the COP (AB06/AB09/AB10 stair, ramp, level ground), so a left foot on the
    # same plate must lie within [-0.04, +0.07] m of the COP height
    yl = np.fmin(marker_xyz(mk, t, "L_Heel")[:, 1], marker_xyz(mk, t, "L_Toe_Tip")[:, 1])
    with np.errstate(invalid="ignore"):
        l_at_h = (yl - cop_y_r > -0.04) & (yl - cop_y_r < 0.07)
    if treadmill:
        # left foot low, on no left contact and with its midpoint over the right belt
        cx = {}
        for p in ("Treadmill_R", "Treadmill_L"):
            F, P = fpd[p]
            sel_ = F[:, 1] > 200.0
            cx[p] = float(np.median(P[sel_, 0])) if sel_.any() else np.nan
        xb = 0.5 * (cx["Treadmill_R"] + cx["Treadmill_L"])
        side_r = np.sign(cx["Treadmill_R"] - cx["Treadmill_L"])
        over_r = side_r * (ml[:, 0] - xb) > 0
        shared0 = leak & lgr & ~my_on_l & over_r
        shared = shared0 & l_at_h
    else:
        shared0 = leak & fsr_l & ~my_on_l
        shared = shared0 & l_at_h
    out["shared0_valid"] = int((shared0 & valid).sum())
    out["shared_valid"] = int((shared & valid).sum())
    out["shared0_valid_maxFy"] = float(np.max(FR[shared0 & valid, 1])) if (shared0 & valid).any() else 0.0
    out["shared_valid_maxFy"] = float(np.max(FR[shared & valid, 1])) if (shared & valid).any() else 0.0
    with np.errstate(invalid="ignore"):
        dyl = yl - cop_y_r
    out["shared0_dy"] = (float(np.nanmin(dyl[shared0 & valid])), float(np.nanmax(dyl[shared0 & valid]))) \
        if (shared0 & valid).any() else None

    # ---- w_filt (A2.2) re-derived: OpenSim pad (half segment) + LowpassIIR(6 Hz) per known segment, my own code
    wf_my = np.full((n, 6), np.nan)
    for a, b in zip(*runs(known)):
        L_ = b - a
        npad = L_ // 2
        wf_my[a:b] = osim_lowpass(osim_pad(w_raw[a:b], npad), dt, 6.0)[npad:npad + L_]
    wfz = z["w_filt"].astype(float)
    kk_ = known & np.isfinite(wfz).all(axis=1)
    chk["w_filt_maxdiff"] = float(np.max(np.abs(wf_my[kk_] - wfz[kk_]))) if kk_.any() else 0.0
    chk["w_filt_nan_outside_known"] = bool(np.all(~np.isfinite(wfz[~known])))
    chk["w_filt_finite_inside_known"] = bool(np.all(np.isfinite(wfz[known])))
    tt_ = tau0[:, idx] + np.einsum("nij,nj->ni", B, wfz)
    chk["tau_target_identity_maxdiff"] = float(np.max(np.abs(tt_[known] - target[known]))) if known.any() else 0.0
    chk["tau_target_nan_outside_known"] = bool(np.all(~np.isfinite(target[~known])))
    chk["tau_target_finite_on_valid"] = bool(np.all(np.isfinite(target[valid])))

    # ---- authors' loads (A2.3): per-trial sides, no threshold, all right plates, F at COP, no free moment
    rp = [p for p in plates if sides[p] == "r"]
    w_auth = wrench_from([fpd[p][0] for p in rp], [fpd[p][1] for p in rp], p_ref)
    w_thr = wrench_from([fpd[p][0] * (fpd[p][0][:, 1:2] > 20.0) for p in rp], [fpd[p][1] for p in rp], p_ref)
    chk["w_auth_finite"] = bool(np.isfinite(w_auth).all())
    t0 = tau0[:, idx]
    tA1 = t0 + np.einsum("nij,nj->ni", B, w_raw)
    tA2 = t0 + np.einsum("nij,nj->ni", B, w_auth)
    tA2t = t0 + np.einsum("nij,nj->ni", B, w_thr)
    kn3 = known[:, None]
    est = {
        "A1_whole": vicon_filter(tA1, dt),
        "A1_seg": vicon_filter(np.where(kn3, tA1, np.nan), dt),
        "A2_whole": vicon_filter(tA2, dt),
        "A2_seg": vicon_filter(np.where(kn3, tA2, np.nan), dt),
        "A2_thr20": vicon_filter(tA2t, dt),
        "B_target": target,
    }
    fin_id = np.isfinite(tau_id).all(axis=1)
    cmp_ = valid & fin_id
    out["n_cmp"] = int(cmp_.sum())
    # frames where the authors' right-side load differs from the npz w_raw by > 10 N vertically (sub-20 N and
    # negative plate readings, contacts < 50 ms), widened by +-40 frames (0.2 s) for the 6 Hz output filter
    art = np.abs(w_auth[:, 1] - w_raw[:, 1]) > 10.0
    art_d = _near_any(art, 40)
    out["n_cmp_art"] = int((cmp_ & art_d).sum())
    Fy_auth = w_auth[:, 1]
    sw_auth = cmp_ & ~my_on_r
    out["auth_swing_Fy_minmax"] = (float(Fy_auth[sw_auth].min()), float(Fy_auth[sw_auth].max())) if sw_auth.any() else (0.0, 0.0)
    acc = {}
    for v, x in est.items():
        for suf, sel in (("", cmp_), ("|stance", cmp_ & stance), ("|swing", cmp_ & ~stance)):
            a_ = _acc()
            _add(a_, x, tau_id, sel)
            acc[v + suf] = a_
    a_ = _acc()
    _add(a_, est["A1_whole"], tau_id, cmp_ & ~art_d)
    acc["A1_whole|noart"] = a_
    a_ = _acc()
    _add(a_, est["A1_whole"], tau_id, cmp_ & art_d)
    acc["A1_whole|art"] = a_
    a_ = _acc()
    _add(a_, est["B_target"], tau_id, cmp_ & ~art_d)
    acc["B_target|noart"] = a_
    out["acc"] = acc
    out["whole_vs_seg_A1_max"] = float(np.max(np.abs(est["A1_whole"][cmp_] - est["A1_seg"][cmp_]))) if cmp_.any() else 0.0
    out["whole_vs_seg_A2_max"] = float(np.max(np.abs(est["A2_whole"][cmp_] - est["A2_seg"][cmp_]))) if cmp_.any() else 0.0
    # A2 whole on all frames where the released id is finite (not only valid): physics-layer check
    allfin = fin_id & (t - t[0] >= EDGE_S) & (t[-1] - t >= EDGE_S)
    a_ = _acc()
    _add(a_, est["A2_whole"], tau_id, allfin)
    out["acc_A2_allfinite"] = a_

    # ---- garbage indicators (C)
    with np.errstate(invalid="ignore"):
        out["max_abs_id_perkg"] = [float(np.nanmax(np.abs(tau_id[:, j]))) / mass if np.isfinite(tau_id[:, j]).any()
                                   else np.nan for j in range(3)]
        out["max_abs_id_valid_perkg"] = [float(np.max(np.abs(tau_id[cmp_, j]))) / mass if cmp_.any() else np.nan
                                         for j in range(3)]
        out["max_abs_target_valid_perkg"] = [float(np.max(np.abs(target[valid, j]))) / mass if valid.any() else np.nan
                                             for j in range(3)]
        sw = cmp_ & ~stance
        out["max_ankle_id_swing_perkg"] = float(np.max(np.abs(tau_id[sw, 2]))) / mass if sw.any() else np.nan
        swt = valid & ~stance
        out["max_ankle_target_swing_perkg"] = float(np.max(np.abs(target[swt, 2]))) / mass if swt.any() else np.nan
        # where is the largest released moment? (any finite frame)
        aid = np.where(np.isfinite(tau_id), np.abs(tau_id), -1.0) / mass
        k_, j_ = np.unravel_index(int(np.argmax(aid)), aid.shape)
        out["id_max_at"] = dict(t=float(t[k_]), joint=JOINT[j_], perkg=float(tau_id[k_, j_] / mass), label=str(label[k_]),
                                valid=bool(valid[k_]), known=bool(known[k_]), stance=bool(stance[k_]),
                                target_perkg=float(target[k_, j_] / mass) if np.isfinite(target[k_, j_]) else np.nan,
                                tau0_ty_bw=float(tp[k_, 1] / BW))
        g4 = (aid > 4.0).any(axis=1)
        out["n_id_gt4"] = int(g4.sum())
        out["n_id_gt4_valid"] = int((g4 & valid).sum())
        out["n_id_gt4_known"] = int((g4 & known).sum())
        tv = np.abs(target[valid]) / mass
        out["n_target_valid_gt25"] = [int((tv[:, j] > 2.5).sum()) for j in range(3)]
        out["n_target_valid_gt4"] = int((tv > 4.0).any(axis=1).sum()) if tv.size else 0
        out["target_at_id_gt4_max_perkg"] = float(np.max(np.abs(target[g4 & known]))) / mass if (g4 & known).any() else np.nan
    out["n_valid"] = int(valid.sum())
    out["n_valid_nan"] = int((valid & ~fin_id).sum())
    out["n_inval_fin"] = int((~valid & fin_id).sum())
    out["n_inval_nan"] = int((~valid & ~fin_id).sum())
    out["n_valid_stance"] = int((valid & stance).sum())

    # ---- valid-mask reconstruction from npz fields (A1 item 4(b),(c)): reason for every invalid frame
    edge = (t - t[0] < EDGE_S - 1e-6) | (t[-1] - t < EDGE_S - 1e-6)
    idle = label == "idle"
    unk = ~known
    marg = _near_any(unk, MARGIN) & known
    reason = np.full(n, "", dtype=object)
    reason[idle] = "idle"
    reason[edge] = "edge"
    reason[marg] = "margin"
    reason[unk] = "unknown"
    reason[valid] = "valid"
    out["n_invalid_without_reason"] = int(((reason == "") & ~valid).sum())
    out["valid_rebuild_equal"] = bool(np.array_equal(valid, known & ~_near_any(unk, MARGIN) & ~edge & ~idle))
    out["inval_fin_reason"] = {r: int(((reason == r) & fin_id).sum()) for r in ("unknown", "margin", "edge", "idle")}
    out["inval_reason"] = {r: int((reason == r).sum()) for r in ("unknown", "margin", "edge", "idle")}

    # ---- independent mask rebuild from raw fp/markers + npz tau0, written from the PRE_SPEC text and the A4 draft
    # (PRE_SPEC.md Amendment A4 = scratchpad/partialfix/A4_draft.txt): A1 4(a) with A2.1 as worded, A4 part (i)
    # (vertical force balance, frames), A4 part (ii) (whole right contacts), A2.2 (known segments < 51
    # frames unknown), A1 4(b),(c)
    if not treadmill:
        gap_r = fsr_r & ~my_on_r & ~my_mixed
        tol_r = _tolerate(gap_r, my_on_r)
        kR = ~my_mixed & (~fsr_r | my_on_r | tol_r)
        gap_l = fsr_l & ~my_on_l & ~my_mixed
        kL = ~my_mixed & (~fsr_l | my_on_l | _tolerate(gap_l, my_on_l))
        air_l = ~fsr_l & ~my_on_l & ~my_mixed
    else:
        tol_r = np.zeros(n, bool)
        kR = ~my_mixed
        kL = ~my_mixed
        air_l = ~my_on_l & ~my_mixed
    both = kR & kL
    r3 = (tp[:, 1] - _vicon_per_segment(FR[:, 1] + FL[:, 1], both, dt, 21)) / BW
    fin3 = np.isfinite(r3)
    with np.errstate(invalid="ignore"):
        ss3 = both & my_on_r & air_l
        unb_abs = _long_runs(fin3 & (np.abs(r3) > 0.25), 10)
        unb_ss = _long_runs(fin3 & ss3 & (r3 > 0.20), 20)
    unb = unb_abs | unb_ss
    # A4 (ii): left foot provably airborne = airborne by the marker rule, inside no left-assigned or mixed
    # contact, heel marker > 3 cm above its lowest height within +-1 s (treadmill: inside no such contact, heel and toe
    # > 3 cm up), and >= 10 frames from every frame where this fails; s = (demand - filt6(Fy_R per A1/A2-known segment
    # of >= 20 frames)) / BW; D = the largest value that s exceeds throughout 20 consecutive provably-airborne frames of
    # a run of right-contact frames; the run is unknown as a whole if D > thr4 (0.15; level ground 0.05, A5)
    pa = (~my_on_l & ~my_mixed & ~lgr) if treadmill else (~fsr_l & ~my_on_l & ~my_mixed & ~lgr_heel)
    pa_m = pa & ~_near_any(~pa, 10)
    s4 = (tp[:, 1] - _vicon_per_segment(FR[:, 1], kR, dt, 20)) / BW
    cand4 = my_on_r & pa_m & np.isfinite(s4)
    win_min = np.full(n, -np.inf)            # min of s over frames k..k+19 when all 20 are candidates, else -inf
    if n >= 20:
        wm = sliding_window_view(np.where(cand4, s4, -np.inf), 20).min(axis=1)
        win_min[:wm.size] = wm
    rruns = list(zip(*runs(my_on_r)))
    Dr = [float(np.max(win_min[a_:b_ - 19])) if b_ - a_ >= 20 else -np.inf for a_, b_ in rruns]

    def _whole(thr):
        drop = np.zeros(n, bool)
        for (a_, b_), d_ in zip(rruns, Dr):
            if d_ > thr:
                drop[a_:b_] = True
        return drop
    thr4 = 0.05 if mode == "levelground" else 0.15     # A4 (ii) threshold; A5 lowers it on level ground
    part4 = _whole(thr4)
    kA2 = _drop_short(kR, 2 * MARGIN + 1)                  # A1 + A2 as written (no balance check)
    kA3 = _drop_short(kR & ~unb, 2 * MARGIN + 1)           # + A4 (i)
    kA4 = _drop_short(kR & ~unb & ~part4, 2 * MARGIN + 1)  # + A4 (ii): what the npz should hold
    vA2 = kA2 & ~_near_any(~kA2, MARGIN) & ~edge & ~idle
    vA3 = kA3 & ~_near_any(~kA3, MARGIN) & ~edge & ~idle
    vA4 = kA4 & ~_near_any(~kA4, MARGIN) & ~edge & ~idle
    st_my = my_on_r | (fsr_r if fsr_r is not None else np.zeros(n, bool))
    rem = vA2 & ~vA3
    rem4 = vA3 & ~vA4
    out["mask_rebuild"] = dict(
        known_eq=bool(np.array_equal(kA4, known)), valid_eq=bool(np.array_equal(vA4, valid)),
        stance_eq=bool(np.array_equal(st_my, stance)),
        known_ndiff=int((kA4 != known).sum()), valid_ndiff=int((vA4 != valid).sum()),
        valid_ndiff_without_ii=int((vA3 != valid).sum()),
        npz_valid_not_A2=int((valid & ~vA2).sum()), a2_valid=int(vA2.sum()),
        a3_unbalanced=int(unb.sum()), a3_unb_abs=int(unb_abs.sum()), a3_unb_ss=int(unb_ss.sum()),
        a3_runs=int(len(runs(unb)[0])), a3_removed_valid=int(rem.sum()), a3_removed_valid_stance=int((rem & stance).sum()),
        a3_removed_valid_finite_id=int((rem & fin_id).sum()),
        a3_removed_labels={str(k): int(v) for k, v in zip(*np.unique(label[rem], return_counts=True))} if rem.any() else {},
        a4_runs=int(sum(1 for d_ in Dr if d_ > thr4)), a4_frames=int(part4.sum()), a4_threshold=thr4,
        a4_new_frames=int((part4 & kR & ~unb).sum()),
        a4_removed_valid=int(rem4.sum()), a4_removed_valid_stance=int((rem4 & stance).sum()),
        a4_removed_labels={str(k): int(v) for k, v in zip(*np.unique(label[rem4], return_counts=True))} if rem4.any() else {},
        a3_checked_valid=int((vA4 & fin3).sum()), tol_frames=int(tol_r.sum()), tol_valid=int((tol_r & valid).sum()))
    out["a3_runs_desc"] = [(float(t[a]), float(t[b - 1]), int(b - a), float(np.nanmax(np.abs(r3[a:b]))),
                            _majority(label[a:b]), "abs" if unb_abs[a:b].any() else "ss",
                            "Rstance" if stance[a:b].mean() > 0.5 else "Rswing") for a, b in zip(*runs(unb))]

    # ---- authors' released-id NaN mask rebuilt (RemoveInvalidRegions.m) -> who is right
    if not treadmill:
        dtf = float(np.median(np.diff(tf)))
        vy = np.column_stack([fp[f"{p}_vy"].to_numpy(dtype=float) for p in plates])
        vyf = vicon_filter(vy, dtf, 6.0)
        pressed = (vyf > 200.0)[::5]
        if pressed.shape[0] < n:
            pressed = np.vstack([pressed, np.repeat(pressed[-1:], n - pressed.shape[0], axis=0)])
        pressed = pressed[:n]
        sr = np.array([sides[p] == "r" for p in plates])
        rnan = ~(~fsr_r | pressed[:, sr].any(axis=1))
        s_, e_ = runs(rnan)
        for a, b in zip(s_, e_):
            if b - a < 25:
                rnan[a:b] = False
        id_nan = ~np.isfinite(rid).all(axis=1) if chk["id_clock_equal"] else ~fin_id
        out["authors_nanmask_agree"] = float(np.mean(rnan == id_nan))
        out["authors_nanmask_ndiff"] = int(np.sum(rnan != id_nan))
        # why are valid frames NaN in the released id?
        vn = valid & ~fin_id
        my_plate_side = np.full(n, "", dtype=object)
        my_plate_vyf = np.full(n, np.nan)
        vyf200 = vyf[::5][:n] if vyf[::5].shape[0] >= n else np.vstack([vyf[::5], np.repeat(vyf[::5][-1:], n - vyf[::5].shape[0], axis=0)])
        for c in cons:
            if c["foot"] == "r":
                j = plates.index(c["plate"])
                my_plate_side[c["i0"]:c["i1"]] = sides[c["plate"]]
                my_plate_vyf[c["i0"]:c["i1"]] = vyf200[c["i0"]:c["i1"], j]
        cls = {}
        cls["swing_or_air_by_markers"] = int((vn & ~fsr_r).sum())
        cls["on_right_plate_authors_side_l"] = int((vn & fsr_r & my_on_r & (my_plate_side == "l")).sum())
        cls["on_right_plate_vyf_le_200N"] = int((vn & fsr_r & my_on_r & (my_plate_side == "r")
                                                 & ~(my_plate_vyf > 200.0)).sum())
        cls["gap_tolerated_A2.1"] = int((vn & fsr_r & ~my_on_r).sum())
        cls["other"] = int(vn.sum()) - sum(cls.values())
        out["valid_nan_class"] = cls
        # why are unknown frames finite in the released id?
        uf = unk & fin_id
        pr_r = pressed[:, sr].any(axis=1)
        short_gap = np.zeros(n, bool)
        rnan0 = ~(~fsr_r | pr_r)
        for a, b in zip(*runs(rnan0)):
            if b - a < 25:
                short_gap[a:b] = True
        base_ = kR & ~unb & ~part4
        kR_short = base_ & ~_drop_short(base_, 2 * MARGIN + 1)   # known by 4(a)/A2.1/A4 but in a segment < 51
        x_ = uf & ~my_mixed & ~unb & ~part4
        c2 = {}
        c2["mixed_contact"] = int((uf & my_mixed).sum())
        c2["A4i_unbalanced"] = int((uf & ~my_mixed & unb).sum())
        c2["A4ii_partial_contact"] = int((uf & ~my_mixed & ~unb & part4).sum())
        c2["short_known_segment_A2.2"] = int((x_ & kR_short).sum())
        c2["authors_right_plate_pressed"] = int((x_ & ~kR_short & pr_r).sum())
        c2["authors_short_gap_lt25"] = int((x_ & ~kR_short & ~pr_r & short_gap).sum())
        c2["other"] = int(uf.sum()) - sum(c2.values())
        out["unknown_finite_class"] = c2
    else:
        out["authors_nanmask_agree"] = float(np.mean(fin_id))
        out["unknown_finite_class"] = dict(mixed_contact=int((unk & fin_id & my_mixed).sum()),
                                           A4i_unbalanced=int((unk & fin_id & ~my_mixed & unb).sum()),
                                           A4ii_partial_contact=int((unk & fin_id & ~my_mixed & ~unb & part4).sum()),
                                           other=int((unk & fin_id & ~my_mixed & ~unb & ~part4).sum()))

    # ---- vertical force balance in valid frames (A3 residual r3, other criteria than the A3 rule)
    sel = valid & fin3
    out["res_sel"] = int(sel.sum())
    out["res_y"] = r3[sel].astype(np.float32)
    lk = both
    Ftot = np.where(lk[:, None], FR + FL, np.nan)
    Ff = vicon_filter(Ftot, dt)
    resxz = (tp - Ff) / BW
    out["res_xz"] = np.linalg.norm(resxz[sel][:, [0, 2]], axis=1).astype(np.float32)
    # (i) short spikes left by the rule: valid frames with |r3| > 0.25 (runs < 10 frames by construction);
    # which foot changes state nearby?
    spike = sel & (np.abs(np.where(fin3, r3, 0.0)) > 0.25)
    rtr = np.zeros(n, bool)
    rtr[1:] = stance[1:] != stance[:-1]
    lstate = (my_on_l | fsr_l) if not treadmill else my_on_l
    ltr = np.zeros(n, bool)
    ltr[1:] = lstate[1:] != lstate[:-1]
    nr, nl = _near_any(rtr, 26), _near_any(ltr, 26)
    bedge = np.zeros(n, bool)
    bedge[1:] = both[1:] != both[:-1]
    ron = np.zeros(n, bool)
    ron[1:] = my_on_r[1:] & ~my_on_r[:-1]
    pre_ron = np.zeros(n, bool)       # up to 10 frames before a right plate onset
    for k_ in np.flatnonzero(ron):
        pre_ron[max(0, k_ - 10):k_] = True
    nb = _near_any(bedge, 11)
    out["spike"] = dict(frames=int(spike.sum()), runs=int(len(runs(spike)[0])),
                        near_left_only=int((spike & nl & ~nr).sum()), near_right_only=int((spike & nr & ~nl).sum()),
                        near_both=int((spike & nr & nl).sum()), near_none=int((spike & ~nr & ~nl).sum()),
                        near_segment_edge=int((spike & nb).sum()), pre_right_onset=int((spike & ~nb & pre_ron).sum()),
                        other=int((spike & ~nb & ~pre_ron).sum()), negative=int((spike & (np.where(fin3, r3, 0.0) < 0)).sum()),
                        max=float(np.max(np.abs(r3[spike]))) if spike.any() else 0.0)
    tolv = tol_r & valid & fin3
    out["tol_r3"] = dict(frames=int(tolv.sum()), gt025=int((tolv & (np.abs(np.where(fin3, r3, 0.0)) > 0.25)).sum()),
                         p99=float(np.percentile(np.abs(r3[tolv]), 99)) if tolv.any() else np.nan,
                         max=float(np.max(np.abs(r3[tolv]))) if tolv.any() else np.nan)
    nanm = np.zeros(n, bool)
    for nm_ in ("R_Heel", "R_Toe_Tip", "L_Heel", "L_Toe_Tip"):
        nanm |= ~np.isfinite(marker_xyz(mk, t, nm_)).all(axis=1)
    out["nan_marker"] = dict(frames=int(nanm.sum()), valid=int((nanm & valid).sum()))
    # (ii) sub-threshold sustained imbalance in valid frames: >= 20 frames with |r3| > 0.15 BW
    sub = _long_runs(sel & (np.abs(np.where(fin3, r3, 0.0)) > 0.15), 20)
    out["sub_episodes"] = [(float(t[a]), float(t[b - 1]), int(b - a), float(np.max(np.abs(r3[a:b]))), float(np.mean(r3[a:b])),
                            _majority(label[a:b]), "Rstance" if stance[a:b].mean() > 0.5 else "Rswing",
                            "Lplate" if my_on_l[a:b].mean() > 0.5 else ("Lground" if (lstate[a:b].mean() > 0.5) else "Lair"))
                           for a, b in zip(*runs(sub))]
    # (iii) right contacts that lost frames to A3: residual over their remaining valid frames
    rem_rows = []
    for a, b in zip(*runs(my_on_r)):
        if unb[a:b].any():
            vv = sel[a:b]
            rem_rows.append((float(t[a]), int(b - a), int(unb[a:b].sum()), int(vv.sum()),
                             float(np.max(np.abs(r3[a:b][vv]))) if vv.any() else np.nan, _majority(label[a:b])))
    out["a3_contacts"] = rem_rows
    out["res_top"] = None
    if sel.any():
        kmax = np.flatnonzero(sel)[int(np.argmax(np.abs(r3[sel])))]
        out["res_top"] = (float(t[kmax]), float(r3[kmax]), str(label[kmax]), bool(stance[kmax]))

    # ---- kinematic glitches: whole-body vertical force demand outside [-0.05, 2.5] BW in valid frames
    tyb = tp[:, 1] / BW
    gl = valid & ((tyb < -0.05) | (tyb > 2.5))
    out["glitch_valid"] = int(gl.sum())
    out["glitch_runs"] = int(len(runs(gl)[0]))
    out["glitch_minmax"] = (float(tyb[valid].min()), float(tyb[valid].max())) if valid.any() else (np.nan, np.nan)

    # ---- right single support, independent definition (left foot airborne by marker height, not only by the
    # marker rule): res1 = (tau0[pelvis_ty] - filt6(Fy_right)) / BW. All body weight passes through the right
    # plate(s): a sustained positive residual means right-foot load that no plate measured.
    if treadmill:
        l_air = ~my_on_l & ~lgr
    else:
        l_air = ~fsr_l & ~my_on_l & ~lgr_heel
    l_air_m = l_air & ~_near_any(~l_air, 10)
    Fy_r = vicon_filter(np.where(known, FR[:, 1], np.nan), dt)
    ss = valid & my_on_r & l_air_m & np.isfinite(Fy_r)
    res1 = (tp[:, 1] - Fy_r) / BW
    out["ss_n"] = int(ss.sum())
    out["ss_res"] = res1[ss].astype(np.float32)
    eps1 = {}
    for thr in (0.20, 0.10):
        e_ = []
        for a_, b_ in zip(*runs(ss & (res1 > thr))):
            if b_ - a_ >= 20:
                pls = sorted({c["plate"] for c in cons if c["foot"] == "r" and c["i0"] < b_ and c["i1"] > a_})
                e_.append((float(t[a_]), float(t[b_ - 1]), int(b_ - a_), float(np.max(res1[a_:b_])), _majority(label[a_:b_]),
                           ",".join(pls), int(valid[a_:b_].sum())))
        eps1[thr] = e_
    out["ss_episodes"] = eps1[0.20]
    out["ss_episodes_010"] = eps1[0.10]
    out["ss_bad_frames"] = int(sum(e[6] for e in eps1[0.20]))
    out["ss_bad_frames_010"] = int(sum(e[6] for e in eps1[0.10]))
    # target error implied by a missing vertical load of res1 * BW under the right heel or toe marker
    dts = []
    if eps1[0.10]:
        rhm, rtm = marker_xyz(mk, t, "R_Heel"), marker_xyz(mk, t, "R_Toe_Tip")
        for a_, b_ in zip(*runs(ss & (res1 > 0.10))):
            if b_ - a_ < 20:
                continue
            for mkp in (rhm, rtm):
                pt = mkp[a_:b_].copy()
                pt[:, 1] = cop_y_r[a_:b_]
                dF = np.zeros((b_ - a_, 3))
                dF[:, 1] = res1[a_:b_] * BW
                dw = np.concatenate([dF, np.cross(pt - p_ref[a_:b_], dF)], axis=1)
                dts.append(np.max(np.abs(np.einsum("nij,nj->ni", B[a_:b_], dw)), axis=0) / mass)
    out["ss_dtau_max"] = np.max(np.array(dts), axis=0).tolist() if dts else [0.0, 0.0, 0.0]
    # A4 (ii) at three thresholds: contacts flagged, npz-valid frames left inside them, valid frames lost relative to
    # A1/A2 + A4 (i) (cost of the whole-contact rule), and the difference to the npz valid mask
    part = {}
    for thr in (0.20, 0.15, 0.10, 0.05, 0.03):
        drop = _whole(thr)
        kX = _drop_short(kR & ~unb & ~drop, 2 * MARGIN + 1)
        vX = kX & ~_near_any(~kX, MARGIN) & ~edge & ~idle
        labs = [_majority(label[a_:b_]) for (a_, b_), d_ in zip(rruns, Dr) if d_ > thr]
        part[f"{thr:.2f}"] = dict(contacts=len(labs), valid_in=int((valid & drop).sum()), lost=int((vA3 & ~vX).sum()),
                                  vs_npz_lost=int((valid & ~vX).sum()), vs_npz_gained=int((~valid & vX).sum()),
                                  labels=labs)
    out["partial"] = part
    # per right-contact run: D, provable single-support frames, valid frames, s over its valid frames, COP progression
    # along the right heel->toe axis (0 = heel marker, 1 = toe-tip marker) early and late in the contact
    rh_, rt_ = marker_xyz(mk, t, "R_Heel"), marker_xyz(mk, t, "R_Toe_Tip")
    crow = []
    for (a_, b_), d_ in zip(rruns, Dr):
        pls = sorted({c["plate"] for c in cons if c["foot"] == "r" and c["i0"] < b_ and c["i1"] > a_})
        km = a_ + (b_ - a_) // 2
        ax_ = rt_[km] - rh_[km]
        ax_[1] = 0.0
        L2 = float(np.dot(ax_, ax_)) if np.all(np.isfinite(ax_)) else np.nan
        Pm = np.zeros((b_ - a_, 3))
        Fy_ = FR[a_:b_, 1]
        for p_ in pls:
            F_, P_ = fpd[p_]
            Pm += np.nan_to_num(P_[a_:b_]) * F_[a_:b_, 1:2]
        with np.errstate(invalid="ignore", divide="ignore"):
            Pm = Pm / Fy_[:, None]
            sc = np.sum((Pm - rh_[km]) * ax_, axis=1) / L2
        hi_ = np.flatnonzero(Fy_ > 200.0)
        q_ = max(1, hi_.size // 5)
        vv_ = valid[a_:b_]
        ssv_ = vv_ & cand4[a_:b_]                     # valid frames of provable right single support
        sv_ = s4[a_:b_][ssv_]
        # target error implied by the sustained deficit: a vertical force max(D, 0) * BW acting anywhere between the
        # right heel and toe-tip markers (at the plate's COP height); linear in the point, so the larger of the two end
        # points bounds it; per joint, median and maximum over the contact's valid frames [N m/kg]
        ub_ = np.zeros(3)
        med_ = np.zeros(3)
        if vv_.any() and d_ > 0:
            ff_ = a_ + np.flatnonzero(vv_)
            dF = np.zeros((ff_.size, 3))
            dF[:, 1] = d_ * BW
            e_ = np.zeros((ff_.size, 3))
            for mkp in (rh_, rt_):
                pt_ = mkp[ff_].copy()
                pt_[:, 1] = np.where(np.isfinite(cop_y_r[ff_]), cop_y_r[ff_], pt_[:, 1])
                dw_ = np.concatenate([dF, np.cross(pt_ - p_ref[ff_], dF)], axis=1)
                e_ = np.fmax(e_, np.abs(np.einsum("nij,nj->ni", B[ff_], dw_)) / mass)
            ub_ = np.nanmax(e_, axis=0)
            med_ = np.nanmedian(e_, axis=0)
        crow.append(dict(t0=float(t[a_]), t1=float(t[b_ - 1]), n=int(b_ - a_), plates=",".join(pls),
                         label=_majority(label[a_:b_]), D=d_, n_pa=int(cand4[a_:b_].sum()), n_valid=int(vv_.sum()),
                         n_valid_a3=int(vA3[a_:b_].sum()), known_any=bool(known[a_:b_].any()),
                         n_valid_ss=int(ssv_.sum()), err_ub=ub_.tolist(), err_med=med_.tolist(),
                         s_valid_max=float(sv_.max()) if sv_.size else np.nan,
                         s_valid_mean=float(sv_.mean()) if sv_.size else np.nan,
                         cop_s_early=float(np.nanmean(sc[hi_[:q_]])) if hi_.size else np.nan,
                         cop_s_late=float(np.nanmean(sc[hi_[-q_:]])) if hi_.size else np.nan,
                         heel_xz=(float(rh_[km, 0]), float(rh_[km, 2])), toe_xz=(float(rt_[km, 0]), float(rt_[km, 2])),
                         cop_xz=(float(np.nanmean(Pm[:, 0])), float(np.nanmean(Pm[:, 2])))))
    out["contacts_D"] = crow
    # mirror statistic for LEFT contacts (right foot provably airborne; same definition with the feet swapped): the
    # noise floor of D in the same manoeuvres (e.g. the left foot on FP6 in the turn2 step that puts the right on FP5)
    rlow = np.zeros(n, bool)
    rlow_heel = np.zeros(n, bool)
    for nm in ("R_Heel", "R_Toe_Tip"):
        y_ = marker_xyz(mk, t, nm)[:, 1]
        lo_ = (y_ - minimum_filter1d(np.where(np.isfinite(y_), y_, np.inf), size=401, mode="nearest")) < 0.03
        rlow |= lo_
        if nm == "R_Heel":
            rlow_heel = lo_
    pr_ = (~my_on_r & ~my_mixed & ~rlow) if treadmill else (~fsr_r & ~my_on_r & ~my_mixed & ~rlow_heel)
    pr_m = pr_ & ~_near_any(~pr_, 10)
    sL = (tp[:, 1] - _vicon_per_segment(FL[:, 1], kL, dt, 20)) / BW
    candL = my_on_l & pr_m & np.isfinite(sL)
    wmL = np.full(n, -np.inf)
    if n >= 20:
        w_ = sliding_window_view(np.where(candL, sL, -np.inf), 20).min(axis=1)
        wmL[:w_.size] = w_
    lrow = []
    for a_, b_ in zip(*runs(my_on_l)):
        if b_ - a_ < 20:
            continue
        d_ = float(np.max(wmL[a_:b_ - 19]))
        if d_ > -np.inf:
            pls = sorted({c["plate"] for c in cons if c["foot"] == "l" and c["i0"] < b_ and c["i1"] > a_})
            lrow.append(dict(t0=float(t[a_]), plates=",".join(pls), label=_majority(label[a_:b_]), D=d_))
    out["contacts_DL"] = lrow
    # right swing (valid, not stance) with the left foot alone on a left plate and the right foot not on any plate
    FL_f = vicon_filter(np.where(lk, FL[:, 1], np.nan), dt)
    sw2 = valid & ~stance & my_on_l & ~my_mixed & np.isfinite(FL_f) & ~_near_any(stance, 10)
    res2 = (tp[:, 1] - FL_f) / BW
    out["sw_n"] = int(sw2.sum())
    out["sw_res"] = res2[sw2].astype(np.float32)
    eps2 = []
    for a_, b_ in zip(*runs(sw2 & (np.abs(res2) > 0.15))):
        if b_ - a_ >= 20:
            eps2.append((float(t[a_]), float(t[b_ - 1]), int(b_ - a_), float(res2[a_:b_][np.argmax(np.abs(res2[a_:b_]))]),
                         _majority(label[a_:b_])))
    out["sw_episodes"] = eps2

    # ---- force peaks and treadmill ankle at mid-stance (E)
    pk = []
    for a, b in zip(*runs(on_r)):
        if a == 0 or b == n:
            continue
        fv = valid[a:b]
        if not fv.any():
            continue
        pk.append((float(np.max(w_raw[a:b][fv, 1])) / BW, bool(fv.all()),
                   float(np.max(w_raw[a:b][fv, 1])) / (out["mass_info"] * G0)))
    out["peaks"] = pk
    mid = []
    if treadmill:
        for a, b in zip(*runs(on_r)):
            if a == 0 or b == n or not valid[a:b].all():
                continue
            k = a + (b - a) // 2
            ks = [a + int(round(f * (b - a - 1))) for f in (0.3, 0.5, 0.7)]
            mid.append((target[k, 2] / mass, tau_id[k, 2] / mass, float(np.min(target[a:b, 2])) / mass,
                        float(np.min(tau_id[a:b, 2])) / mass, (b - a) * dt, float(np.nanmean(z["speed_mps"][a:b])),
                        target[ks[0], 2] / mass, target[ks[2], 2] / mass))
    out["mid"] = mid
    # moment distributions over valid frames (N m/kg)
    vv = np.flatnonzero(valid)
    out["tgt_valid_perkg"] = (target[vv] / mass).astype(np.float32)
    out["tgt_valid_label"] = label[vv]
    vf = np.flatnonzero(cmp_)
    out["id_valid_perkg"] = (tau_id[vf] / mass).astype(np.float32)

    # ---- metadata (F) against the raw conditions file
    meta = {}
    st = C.parse_stem(stem)
    import pandas as pd
    if treadmill:
        sp = cond.get("speed")
        if isinstance(sp, pd.DataFrame):
            sraw = np.interp(t, sp["Header"].to_numpy(dtype=float), sp["Speed"].to_numpy(dtype=float))
            meta["speed_maxdiff"] = float(np.nanmax(np.abs(sraw - z["speed_mps"].astype(float))))
            meta["speed_header_start"] = float(sp["Header"].iloc[0])
        # independent: right heel speed along the walking axis during mid-stance (middle 40 %)
        hz = marker_xyz(mk, t, "R_Heel")
        vz = np.gradient(hz[:, 2], dt)
        ests = []
        for a, b in zip(*runs(on_r)):
            if b - a < 40:
                continue
            k0, k1 = a + int(0.3 * (b - a)), a + int(0.7 * (b - a))
            ests.append((float(np.mean(vz[k0:k1])), float(np.mean(z["speed_mps"][k0:k1]))))
        if ests:
            e = np.array(ests)
            meta["belt_from_heel_rms"] = float(np.sqrt(np.mean((np.abs(e[:, 0]) - e[:, 1]) ** 2)))
            meta["belt_from_heel_sign"] = float(np.sign(np.median(e[:, 0])))
            meta["belt_n"] = int(e.shape[0])
        # clock offset of the speed table: heel-marker belt speed per stance vs the raw table at t + offset
        if ests and isinstance(sp, pd.DataFrame):
            tmid = np.array([t[a + (b - a) // 2] for a, b in zip(*runs(on_r)) if b - a >= 40])
            hv = np.abs(np.array([q[0] for q in ests]))
            th_, sv_ = sp["Header"].to_numpy(dtype=float), sp["Speed"].to_numpy(dtype=float)
            offs = np.arange(-5.0, 5.0001, 0.25)
            rms_ = [float(np.sqrt(np.nanmean((hv - np.interp(tmid + o, th_, sv_)) ** 2))) for o in offs]
            meta["speed_best_offset_s"] = float(offs[int(np.argmin(rms_))])
            meta["speed_rms_at_best"] = float(min(rms_))
            meta["speed_rms_at_0"] = float(rms_[int(np.argmin(np.abs(offs)))])
        meta["label_ok"] = bool(np.all(label == "treadmill"))
        meta["lead_ok"] = str(z["leading_leg"]) == ""
    else:
        lab = cond.get("labels")
        if isinstance(lab, pd.DataFrame):
            rl, dtl = _raw_label_on(t, lab)
            meta["label_mismatch"] = int(np.sum(rl != label))
            meta["label_clock_max_s"] = float(np.max(dtl))
        if mode == "levelground":
            lls = cond.get("leadingLegStart")
            lls = lls[0] if isinstance(lls, (list, tuple)) and len(lls) == 1 else lls
            meta["lead_raw"] = str(lls)
            meta["lead_ok"] = str(z["leading_leg"]) == str(lls).lower()
        else:
            tla = cond.get("transLegAscent")
            meta["lead_raw"] = f"stem {st.get('leading_leg')} transLegAscent {tla}"
            meta["lead_ok"] = str(z["leading_leg"]) == st.get("leading_leg")
            meta["lead_vs_transLegAscent0"] = (str(tla[0]).lower() == str(z["leading_leg"])) if isinstance(tla, (list, tuple)) and tla else None
    ri, sh = cond.get("rampIncline"), cond.get("stairHeight")
    ri = ri[0] if isinstance(ri, (list, tuple)) and len(ri) == 1 else ri
    sh = sh[0] if isinstance(sh, (list, tuple)) and len(sh) == 1 else sh
    meta["incline_ok"] = (abs(float(ri) - float(z["incline_deg"])) < 1e-9) if mode == "ramp" else bool(np.isnan(z["incline_deg"]))
    meta["stair_ok"] = (abs(float(sh) - float(z["stair_in"])) < 1e-9) if mode == "stair" else bool(np.isnan(z["stair_in"]))
    meta["incline_raw"] = ri if mode == "ramp" else None
    meta["stair_raw"] = sh if mode == "stair" else None
    if mode == "ramp":
        meta["incline_vs_stem_ok"] = bool(st.get("cond") and abs(C.RAMP_INCLINES[st["cond"] - 1] - float(ri)) < 1e-9)
    if mode == "stair":
        meta["stair_vs_stem_ok"] = bool(st.get("cond") and abs(C.STAIR_HEIGHTS[st["cond"] - 1] - float(sh)) < 1e-9)
    meta["strings_ok"] = (str(z["subject"]) == ab and str(z["mode"]) == mode and str(z["trial"]) == stem)
    meta["dtype_ok"] = bool(z["incline_deg"].dtype == np.float64 and z["stair_in"].dtype == np.float64)
    out["meta"] = meta
    out["npz_meta"] = dict(incline=float(z["incline_deg"]), stair=float(z["stair_in"]), lead=str(z["leading_leg"]),
                           mass_model=mass, mass_info=float(z["mass_info"]), height=float(z["height_m"]))
    out["chk"] = chk

    # ---- raw inspection of requested frames (D)
    hs = _speed_rel(marker_xyz(mk, t, "R_Heel"), dt)
    ts = _speed_rel(marker_xyz(mk, t, "R_Toe_Tip"), dt)
    hsr, tsr = hs / max(np.max(hs), 1e-9), ts / max(np.max(ts), 1e-9)
    con_at = {}
    for c in cons:
        for k in range(c["i0"], c["i1"]):
            con_at.setdefault(k, []).append(c)
    lab_raw = _raw_label_on(t, cond["labels"])[0] if not treadmill else np.full(n, "treadmill", dtype=object)

    def plate_facts(k):
        fx = []
        for p in plates:
            F, P = fpd[p]
            if F[k, 1] > 20.0:
                dR = float(np.linalg.norm(P[k] - mr[k]))
                dL = float(np.linalg.norm(P[k] - ml[k]))
                cc = [c for c in con_at.get(k, []) if c["plate"] == p]
                fx.append(dict(plate=p, vy=round(float(F[k, 1]), 1), dR=round(dR, 3), dL=round(dL, 3),
                               dyL=round(float(yl[k] - P[k, 1]), 3),
                               contact=(cc[0]["foot"] if cc else "none(<50ms)"), side_authors=sides[p]))
        return fx

    # raw evidence of an unknown right-foot load: marker rule says ground (authors' rule) and no loaded plate under
    # the right foot (COP within 0.3 m of the right heel-toe midpoint and either nearer to it than to the left one or
    # the left foot not at that plate's height), or a loaded plate whose contact is mixed
    if not treadmill:
        near_r = np.zeros(n, bool)
        for p in plates:
            F, P = fpd[p]
            dR = np.linalg.norm(P - mr, axis=1)
            dL = np.linalg.norm(P - ml, axis=1)
            with np.errstate(invalid="ignore"):
                l_off = ~(((yl - P[:, 1]) > -0.04) & ((yl - P[:, 1]) < 0.07)) | ~fsr_l
            near_r |= (F[:, 1] > 20.0) & (dR <= 0.3) & ((dR < dL) | l_off)
        raw_unknown = ((fsr_r & ~near_r) | my_mixed) & ~tol_r
    else:
        raw_unknown = my_mixed.copy()
    raw_unknown_a3 = raw_unknown | unb | part4
    short_known = np.zeros(n, bool)
    for a, b in zip(*runs(~raw_unknown_a3)):
        if b - a < 2 * MARGIN + 1:
            short_known[a:b] = True
    out["raw_unknown_vs_npz_unknown"] = dict(both=int((raw_unknown_a3 & ~known).sum()), raw_only=int((raw_unknown_a3 & known).sum()),
                                            npz_only=int((~raw_unknown_a3 & ~known).sum()),
                                            raw_only_valid=int((raw_unknown_a3 & valid).sum()),
                                            raw_only_valid_t=[float(x) for x in t[raw_unknown_a3 & valid][:5]])
    insp_vs = []
    for k in frames_vs:
        fx = plate_facts(k)
        okp = [f for f in fx if f["dR"] <= 0.3 and f["contact"] == "r"
               and (f["dR"] < f["dL"] or not (-0.04 < f["dyL"] < 0.07) or (fsr_l is not None and not fsr_l[k]))]
        sumF = sum(fpd[f["plate"]][0][k] for f in okp) if okp else np.zeros(3)
        insp_vs.append(dict(k=int(k), t=round(float(t[k]), 3), label=str(lab_raw[k]), plates=fx,
                            heel_speed_rel=round(float(hsr[k]), 3), toe_speed_rel=round(float(tsr[k]), 3),
                            w_raw_F_match=bool(np.allclose(sumF, w_raw[k, :3], atol=0.05, rtol=1e-4)),
                            r3=round(float(r3[k]), 3) if fin3[k] else None,
                            verdict="OK" if okp and all(f["contact"] != "mixed" for f in fx)
                            and np.allclose(sumF, w_raw[k, :3], atol=0.05, rtol=1e-4) else "CHECK"))
    out["insp_vs"] = insp_vs
    insp_inv = []
    for k in frames_inv:
        why = []
        if edge[k]:
            why.append(f"edge(t-t0={t[k]-t[0]:.2f}s,t1-t={t[-1]-t[k]:.2f}s)")
        if lab_raw[k] == "idle":
            why.append("idle(raw label)")
        if raw_unknown[k]:
            why.append("unknown(raw: " + ("mixed plate" if my_mixed[k] else
                                          f"marker stance, heel {hsr[k]:.2f} toe {tsr[k]:.2f} of max, no loaded plate under the right foot") + ")")
        elif unb[k]:
            why.append(f"unknown(A4 i: vertical residual {r3[k]:+.2f} BW in a run of {int(np.sum(unb[max(0, k - 200):k + 200]))} unbalanced frames)")
        elif part4[k]:
            d_ = max([d for (a_, b_), d in zip(rruns, Dr) if a_ <= k < b_] or [np.nan])
            why.append(f"unknown(A4 ii: right contact with a sustained single-support deficit, D {d_:.3f} BW)")
        else:
            lo, hi = max(0, k - MARGIN + 1), min(n, k + MARGIN)
            jj_ = np.flatnonzero(raw_unknown_a3[lo:hi])
            if jj_.size:
                j = lo + int(jj_[np.argmin(np.abs(lo + jj_ - k))])
                why.append(f"margin(raw unknown at {j - k:+d} frames{', A4 i' if unb[j] and not raw_unknown[j] else ''}"
                           f"{', A4 ii' if part4[j] and not raw_unknown[j] and not unb[j] else ''})")
            elif short_known[k]:
                why.append("short known segment (<51 frames) between raw-unknown frames")
            elif not known[k]:
                why.append("npz unknown but raw shows a load under the right foot and no imbalance")
        insp_inv.append(dict(k=int(k), t=round(float(t[k]), 3), label=str(lab_raw[k]), npz_known=bool(known[k]),
                             plates=plate_facts(k), why=why,
                             verdict="OK" if why and not why[-1].startswith("npz unknown") else "CHECK"))
    out["insp_inv"] = insp_inv

    # ---- run-level evidence for the D audit (who is right where our mask and the released NaN pattern disagree)
    def runs_evidence(selm, maxruns=6):
        rows = []
        for a, b in zip(*runs(selm)):
            k = a + (b - a) // 2
            fx = plate_facts(k)
            cc = [c for c in cons if c["i0"] <= k < c["i1"]]
            rows.append(dict(t0=round(float(t[a]), 3), t1=round(float(t[b - 1]), 3), n=int(b - a), label=_majority(label[a:b]),
                             stance=bool(stance[k]), fsr_r=bool(fsr_r[k]) if fsr_r is not None else None,
                             known=bool(known[k]), unb=bool(unb[a:b].any()), mixed=bool(my_mixed[a:b].any()),
                             part4=bool(part4[a:b].any()),
                             D=max([d for (a_, b_), d in zip(rruns, Dr) if a_ < b and b_ > a] or [np.nan]),
                             r3=round(float(np.nanmax(np.abs(r3[a:b]))), 3) if fin3[a:b].any() else None,
                             plates=fx, contacts=[(c["plate"], c["foot"], round(c["fr"], 2), round(c["fl"], 2), sides[c["plate"]],
                                                   round(c["n_nan"] / max(c["i1"] - c["i0"], 1), 2)) for c in cc]))
        rows.sort(key=lambda r: -r["n"])
        return rows[:maxruns]
    out["ev_valid_nan"] = runs_evidence(valid & ~fin_id)
    out["ev_invalid_fin"] = runs_evidence(~valid & fin_id & ~edge & ~idle)
    if keep_series:
        out["series"] = dict(t=t, est=est, tau_id=tau_id, valid=valid, known=known, stance=stance, w_raw=w_raw,
                             w_auth=w_auth, sides=sides, fpd=fpd, mr=mr, ml=ml, cons=cons, res=np.column_stack([resxz[:, 0], r3, resxz[:, 2]]),
                             fsr_r=fsr_r, fsr_l=fsr_l, tau0=tau0, label=label, raw_unknown=raw_unknown, unb=unb, r3=r3, kA3=kA3,
                             vA3=vA3, kR=kR, kL=kL, both=both, res1=res1, unb_ss=unb_ss, unb_abs=unb_abs,
                             pa_m=pa_m, s4=s4, part4=part4, kA4=kA4, vA4=vA4, l_air_m=l_air_m, my_on_l=my_on_l,
                             my_on_r=my_on_r, my_mixed=my_mixed, FR=FR, FL=FL, cand4=cand4)
    out["sec"] = time.perf_counter() - tic
    return out


# ------------------------------------------------------------------------------------------
def _rmse_pct(a):
    n = max(a["n"], 1)
    rmse = np.sqrt(a["sse"] / n)
    rms = np.sqrt(a["ssr"] / n)
    return rmse, 100.0 * rmse / np.where(rms > 0, rms, np.nan), a["maxabs"], a["n"]


def cmd_probe(a):
    r = analyse(a.subject, a.mode, a.trial, keep_series=False)
    print(f"{a.subject} {a.mode} {a.trial}: n {r['n']}, cmp {r['n_cmp']}, bug {r['bug']} {r['bug_desc']}, "
          f"plates {r['plates']} sides {r['sides']}, contacts {r['n_contacts']}, {r['sec']:.2f} s")
    print("  chk", json.dumps(r["chk"]))
    for v in VARIANTS:
        rm, pc, mx, nn = _rmse_pct(r["acc"][v])
        print(f"  {v:9s} RMSE {np.round(rm, 3)} N m = {np.round(pc, 2)} %  max {np.round(mx, 2)}  n {nn}")
    print("  whole-vs-seg max |diff| A1 %.4f A2 %.4f N m" % (r["whole_vs_seg_A1_max"], r["whole_vs_seg_A2_max"]))
    rm, pc, mx, nn = _rmse_pct(r["acc_A2_allfinite"])
    print(f"  A2 whole on all finite released frames: RMSE {np.round(rm, 3)} max {np.round(mx, 2)} n {nn}")
    for k in ("max_abs_id_perkg", "max_abs_id_valid_perkg", "max_abs_target_valid_perkg", "max_ankle_id_swing_perkg",
              "max_ankle_target_swing_perkg", "n_valid", "n_valid_nan", "n_inval_fin", "n_inval_nan", "leak_valid",
              "far_valid", "leak_valid_maxFy", "authors_nanmask_agree", "authors_nanmask_ndiff", "valid_nan_class",
              "unknown_finite_class", "inval_fin_reason", "inval_reason", "n_invalid_without_reason",
              "valid_rebuild_equal", "res_sel", "raw_unknown_vs_npz_unknown", "mask_rebuild", "a3_runs_desc", "a3_contacts",
              "spike", "sub_episodes", "ss_episodes", "ss_episodes_010", "sw_episodes", "shared0_valid", "shared_valid",
              "shared0_dy", "id_max_at", "n_id_gt4", "n_id_gt4_valid", "n_target_valid_gt25", "auth_swing_Fy_minmax",
              "n_cmp_art", "ev_valid_nan", "ev_invalid_fin", "meta", "npz_meta"):
        if k in r:
            print(f"  {k}: {r[k]}")
    for v in ("A1_whole|noart", "A1_whole|art"):
        rm, pc, mx, nn = _rmse_pct(r["acc"][v])
        print(f"  {v:15s} RMSE {np.round(rm, 3)} N m = {np.round(pc, 2)} %  max {np.round(mx, 2)}  n {nn}")
    if r["res_sel"]:
        ry = np.abs(r["res_y"])
        print(f"  |r3| BW over valid checked frames: median {np.median(ry):.3f} p95 {np.percentile(ry, 95):.3f} p99 {np.percentile(ry, 99):.3f} max {ry.max():.3f}")
    print(f"  peaks (BW model) n {len(r['peaks'])}: " + (f"{np.min([p[0] for p in r['peaks']]):.2f}..{np.max([p[0] for p in r['peaks']]):.2f}" if r['peaks'] else ""))
    if r["mid"]:
        m = np.array(r["mid"])
        print(f"  treadmill mid-stance ankle (target, id) N m/kg: {m[:, 0].mean():.3f} {m[:, 1].mean():.3f}; min {m[:, 2].mean():.3f} {m[:, 3].mean():.3f}")



def cmd_leak(a):
    """Print right-contact frames whose COP is nearer the left foot or > 0.3 m from the right foot."""
    r = analyse(a.subject, a.mode, a.trial, keep_series=True)
    S = r["series"]
    t, fpd, mr, ml, valid = S["t"], S["fpd"], S["mr"], S["ml"], S["valid"]
    raw = load_raw(a.subject, a.mode, a.trial, sensors=("markers",))
    mk = table(raw["markers"])
    rh, rt = marker_xyz(mk, t, "R_Heel"), marker_xyz(mk, t, "R_Toe_Tip")
    lh, lt = marker_xyz(mk, t, "L_Heel"), marker_xyz(mk, t, "L_Toe_Tip")
    shown = 0
    for c in S["cons"]:
        if c["foot"] != "r":
            continue
        F, P = fpd[c["plate"]]
        i0, i1 = c["i0"], c["i1"]
        dR = np.linalg.norm(P[i0:i1] - mr[i0:i1], axis=1)
        dL = np.linalg.norm(P[i0:i1] - ml[i0:i1], axis=1)
        bad = ((dL <= dR) | (dR > 0.3)) & (F[i0:i1, 1] > a.fmin)
        if not bad.any():
            continue
        if shown < a.max:
            print(f"contact {c['plate']} {t[i0]:.3f}-{t[i1-1]:.3f} s ({i1-i0} fr) fr {c['fr']:.2f} fl {c['fl']:.2f}; bad frames {int(bad.sum())}, valid among them {int(valid[i0:i1][bad].sum())}")
            for k in np.flatnonzero(bad)[:: max(1, int(bad.sum()) // 6)]:
                kk = i0 + k
                print(f"   t {t[kk]:.3f} rel {k}/{i1-i0} Fy {F[kk,1]:7.1f} COP {np.round(P[kk],3)} Rmid {np.round(mr[kk],3)} Lmid {np.round(ml[kk],3)} dR {dR[k]:.3f} dL {dL[k]:.3f} | Rheel {np.round(rh[kk],3)} Rtoe {np.round(rt[kk],3)} Lheel {np.round(lh[kk],3)} Ltoe {np.round(lt[kk],3)} valid {bool(valid[kk])}")
        shown += 1
    print("contacts with bad frames:", shown)


def cop_offsets(ab, mode, stem):
    """Per right contact (npz on_plate_r runs, interior, all frames valid): belt speed, and the COP
    position relative to the right foot at 30-70 % of the contact: along the heel->toe axis
    (s: 0 = heel marker, 1 = toe-tip marker) and the lab-z offset COP - heel-toe midpoint [m]."""
    z = load_npz(ab, mode, stem)
    raw = load_raw(ab, mode, stem, sensors=("fp", "markers"))
    fp, mk = table(raw["fp"]), table(raw["markers"])
    t = z["t"]
    n = t.size
    fpd = fp_at(fp, t)
    rh, rt = marker_xyz(mk, t, "R_Heel"), marker_xyz(mk, t, "R_Toe_Tip")
    mr = 0.5 * (rh + rt)
    rows = []
    for a, b in zip(*runs(z["on_plate_r"])):
        if a == 0 or b == n or b - a < 40 or not z["valid"][a:b].all():
            continue
        # the loaded plate: the one with the largest vy at mid contact
        k = a + (b - a) // 2
        p = max(fpd, key=lambda q: fpd[q][0][k, 1])
        F, P = fpd[p]
        k0, k1 = a + int(0.3 * (b - a)), a + int(0.7 * (b - a))
        ax = rt[k0:k1] - rh[k0:k1]
        ax[:, 1] = 0.0
        L = np.linalg.norm(ax, axis=1)
        s = np.sum((P[k0:k1] - rh[k0:k1]) * ax, axis=1) / L ** 2
        # s at the first frame above 200 N (heel strike) and at the last above 200 N
        hi = np.flatnonzero(F[a:b, 1] > 200.0)
        def s_at(kk):
            v = rt[kk] - rh[kk]
            v[1] = 0.0
            return float(np.dot(P[kk] - rh[kk], v) / np.dot(v, v))
        rows.append(dict(plate=p, v=float(np.mean(z["speed_mps"][k0:k1])) if mode == "treadmill" else np.nan,
                         s_mid=float(np.mean(s)), dz_mid=float(np.mean(P[k0:k1, 2] - mr[k0:k1, 2])),
                         s_on=s_at(a + hi[0]) if hi.size else np.nan, s_off=s_at(a + hi[-1]) if hi.size else np.nan,
                         foot_len=float(np.mean(L)), dur=(b - a) * 0.005))
    return rows


def cmd_cop(a):
    allrows = []
    for stem in a.trials:
        rows = cop_offsets(a.subject, a.mode, stem)
        allrows += rows
        if not rows:
            continue
        R = {k: np.array([r[k] for r in rows]) for k in ("v", "s_mid", "dz_mid", "s_on", "s_off", "foot_len")}
        print(f"{a.subject} {a.mode} {stem}: {len(rows)} contacts, plates {sorted(set(r['plate'] for r in rows))}, "
              f"foot len {np.median(R['foot_len']):.3f} m, s_on {np.nanmedian(R['s_on']):.2f}, s_mid {np.median(R['s_mid']):.2f}, "
              f"s_off {np.nanmedian(R['s_off']):.2f}, dz_mid {np.median(R['dz_mid']):+.3f} m")
    if a.mode == "treadmill" and allrows:
        v = np.array([r["v"] for r in allrows])
        for key in ("s_mid", "s_on", "s_off", "dz_mid"):
            y = np.array([r[key] for r in allrows])
            ok = np.isfinite(y) & np.isfinite(v)
            c1, c0 = np.polyfit(v[ok], y[ok], 1)
            print(f"  {key}: = {c0:+.3f} {c1:+.3f} * v  (n {ok.sum()}, v {v[ok].min():.2f}-{v[ok].max():.2f} m/s)")
        for lo, hi in ((0.4, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 2.2)):
            sel = (v >= lo) & (v < hi)
            if sel.any():
                print(f"  v {lo}-{hi}: n {sel.sum()}, s_on {np.nanmedian(np.array([r['s_on'] for r in allrows])[sel]):.2f} "
                      f"s_mid {np.median(np.array([r['s_mid'] for r in allrows])[sel]):.2f} s_off {np.nanmedian(np.array([r['s_off'] for r in allrows])[sel]):.2f}")


def impact_lags(ab, mode, stem):
    """Per right contact: lag [ms] between the plate onset (first frame vy > 20 N) and the heel-marker
    impact (frame of maximal upward heel acceleration within +-100 ms of the onset)."""
    z = load_npz(ab, mode, stem)
    raw = load_raw(ab, mode, stem, sensors=("fp", "markers"))
    fp, mk = table(raw["fp"]), table(raw["markers"])
    t = z["t"]
    dt = float(np.median(np.diff(t)))
    tf = fp["Header"].to_numpy(dtype=float)
    hy = marker_xyz(mk, t, "R_Heel")[:, 1]
    acc_ = np.gradient(np.gradient(movmean(hy, 3), dt), dt)
    lags = []
    for a, b in zip(*runs(z["on_plate_r"])):
        if a < 30 or b > t.size - 30 or b - a < 40:
            continue
        # 1000 Hz onset on the loaded plate
        k = a + (b - a) // 2
        best = None
        for c in fp.columns:
            if c.endswith("_vy"):
                v = np.interp(t[k], tf, fp[c].to_numpy(dtype=float))
                if best is None or v > best[1]:
                    best = (c, v)
        vy = fp[best[0]].to_numpy(dtype=float)
        j0 = np.searchsorted(tf, t[a]) - 30
        j = j0 + int(np.argmax(vy[j0:j0 + 60] > 20.0))
        t_on = tf[j]
        lo, hi = a - 20, a + 20
        ki = lo + int(np.argmax(acc_[lo:hi]))
        lags.append((t[ki] - t_on) * 1000.0)
    return np.array(lags)


def cmd_lag(a):
    for stem in a.trials:
        L = impact_lags(a.subject, a.mode, stem)
        if L.size:
            print(f"{a.subject} {a.mode} {stem}: n {L.size}, heel impact - plate onset: median {np.median(L):+.1f} ms, "
                  f"IQR {np.percentile(L, 25):+.1f}..{np.percentile(L, 75):+.1f} ms")


# ------------------------------------------------------------------------------------------
# full run: all trials of the K1 subjects, aggregation, markdown tables
# ------------------------------------------------------------------------------------------
K1_DECIDING = {"AB06": ("treadmill", "levelground"), "AB09": ("treadmill", "levelground", "stair"),
               "AB10": ("treadmill", "levelground", "ramp", "stair")}   # PRE_SPEC A2.4
MODE_ORDER = {m: i for i, m in enumerate(C.MODES)}


def list_npz_trials(ab):
    out = []
    for mode in C.MODES:
        d = os.path.join(NPZ_ROOT, ab, mode)
        if os.path.isdir(d):
            out += [(ab, mode, f[:-4]) for f in sorted(os.listdir(d)) if f.endswith(".npz")]
    return out


def _job(args):
    ab, mode, stem, fvs, finv = args
    try:
        r = analyse(ab, mode, stem, fvs, finv)
        return r, None
    except Exception:
        return dict(ab=ab, mode=mode, stem=stem), traceback.format_exc()


def _merge(accs):
    m = _acc()
    for a in accs:
        m["n"] += a["n"]
        m["sse"] += a["sse"]
        m["ssr"] += a["ssr"]
        m["sum_e"] += a["sum_e"]
        m["maxabs"] = np.maximum(m["maxabs"], a["maxabs"])
    return m


def _fmt3(x, nd=2):
    return " / ".join("nan" if not np.isfinite(v) else f"{v:.{nd}f}" for v in x)


def _read_index(ab):
    import csv
    p = os.path.join(NPZ_ROOT, ab, "index.csv")
    rows = {}
    if os.path.exists(p):
        with open(p, newline="") as fh:
            for r in csv.DictReader(fh):
                rows[(r["mode"], r["trial"])] = r
    return rows


def cmd_run(a):
    t_start = time.time()
    rng = np.random.default_rng(a.seed)
    trials = [x for ab in a.subjects for x in list_npz_trials(ab)]
    print(f"{len(trials)} npz trials for {a.subjects}", flush=True)
    # ---- sample frames for the raw inspections (per subject x mode: a.nsample valid-stance, a.nsample invalid)
    fvs, finv = {}, {}
    groups = {}
    for ab, mode, stem in trials:
        groups.setdefault((ab, mode), []).append(stem)
    for (ab, mode), stems in sorted(groups.items()):
        pv, pi = [], []
        for stem in stems:
            with np.load(npz_path(ab, mode, stem), allow_pickle=False) as z:
                v, st = z["valid"], z["stance_r"]
            pv += [(stem, int(k)) for k in np.flatnonzero(v & st)]
            pi += [(stem, int(k)) for k in np.flatnonzero(~v)]
        for pool_, dst in ((pv, fvs), (pi, finv)):
            if pool_:
                for j in rng.choice(len(pool_), size=min(a.nsample, len(pool_)), replace=False):
                    stem, k = pool_[j]
                    dst.setdefault((ab, mode, stem), []).append(k)
    jobs = [(ab, mode, stem, sorted(fvs.get((ab, mode, stem), [])), sorted(finv.get((ab, mode, stem), [])))
            for ab, mode, stem in trials]
    # big treadmill trials first
    jobs.sort(key=lambda j: (j[1] != "treadmill",))
    from multiprocessing import get_context
    res, errs = [], []
    with get_context("fork").Pool(a.workers) as pool:
        for k, (r, tb) in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
            if tb:
                errs.append((r, tb))
                print(f"[{k}/{len(jobs)}] ERROR {r['ab']} {r['mode']} {r['stem']}\n{tb}", flush=True)
            else:
                res.append(r)
                if k % 50 == 0 or k == len(jobs):
                    print(f"[{k}/{len(jobs)}] {time.time() - t_start:.0f} s", flush=True)
    res.sort(key=lambda r: (r["ab"], MODE_ORDER[r["mode"]], r["stem"]))
    os.makedirs(a.out, exist_ok=True)
    import pickle
    with open(os.path.join(a.out, "k1_results.pkl"), "wb") as fh:       # for `render` (markdown only, no recompute)
        pickle.dump(dict(res=res, errs=errs, secs=time.time() - t_start, seed=a.seed,
                         npz_mtimes={f"{ab}/{m}/{s}": os.path.getmtime(npz_path(ab, m, s)) for ab, m, s in trials}), fh)
    md = build_markdown(res, errs, a, time.time() - t_start)
    with open(a.md, "w") as fh:
        fh.write(md)
    # per-trial TSV (scratch)
    with open(os.path.join(a.out, "k1_per_trial.tsv"), "w") as fh:
        cols = ["ab", "mode", "stem", "bug", "n", "n_cmp", "n_valid", "n_valid_nan", "n_inval_fin"]
        fh.write("\t".join(cols + [f"{v}_{j}_pct" for v in VARIANTS for j in JOINT]) + "\tbug_desc\n")
        for r in res:
            row = [str(r[c]) for c in cols]
            for v in VARIANTS:
                rm, pc, mx, nn = _rmse_pct(r["acc"][v])
                row += [f"{x:.3f}" for x in pc]
            fh.write("\t".join(row) + "\t" + r["bug_desc"] + "\n")
    print(f"wrote {a.md} and {a.out}/k1_per_trial.tsv; {len(res)} trials ok, {len(errs)} errors, "
          f"{time.time() - t_start:.0f} s")
    return 1 if errs else 0


TASK_SUBJECTS = ("AB06", "AB09")


def _verdict_valid_nan(ev):
    cs = ev["contacts"]
    if any(c[1] == "r" and c[4] == "l" for c in cs):
        c = [c for c in cs if c[1] == "r" and c[4] == "l"][0]
        return (f"ours: right foot alone on {c[0]} (COP nearer the right foot in {100 * c[2]:.0f} % of the contact), "
                f"but the authors' once-per-trial rule gave {c[0]} to the left foot, so their right id is NaN here")
    if any(c[1] == "r" for c in cs):
        c = [c for c in cs if c[1] == "r"][0]
        vy = max([p["vy"] for p in ev["plates"] if p["plate"] == c[0]] or [0.0])
        return (f"ours: right foot on its own plate {c[0]} (vy {vy:.0f} N mid-run); NaN in the released id because the "
                f"authors' 6 Hz-filtered vy is <= 200 N there (loading/unloading or light stance)")
    return ("by definition (A2.1): marker stance next to a right contact, plate < 20 N, <= 25 frames; the authors' "
            "shortGapThresh is measured against their 200 N filtered threshold, so they NaN it")


def _verdict_invalid_fin(ev):
    cs = ev["contacts"]
    if ev["mixed"]:
        c = [c for c in cs if c[1] == "mixed"]
        c = c[0] if c else ("?", "mixed", 0, 0, "?", 0.0)
        if c[5] > 0.1:
            return (f"ours (conservative): a foot marker is missing in {100 * c[5]:.0f} % of the {c[0]} contact, so it cannot "
                    f"be assigned to a foot and is treated as mixed (unknown); the authors gave {c[0]} to '{c[4]}'")
        return (f"ours: both feet on {c[0]} (COP nearer the right foot in {100 * c[2]:.0f} %, left {100 * c[3]:.0f} % "
                f"of the contact); the authors gave it to '{c[4]}', so the released right id carries "
                + ("both feet's load" if c[4] == "r" else "no load of that plate") + " here")
    if ev.get("part4"):
        return (f"ours, with the A4 (ii): a right contact whose single-support deficit stays above 0.15 BW "
                f"(D {ev['D']:.3f} BW; foot partly off its plate) is unknown as a whole; the released id applies the partial plate load")
    if ev["unb"]:
        return (f"ours, with the A4 (i): plates under-measure the body's vertical force by up to {ev['r3']:.2f} BW "
                "(foot partly off its plate / on the floor); the released id applies the partial plate load")
    if not ev["known"]:
        return "ours: marker stance on the floor with no plate under the right foot (load unknown)"
    return "by definition: within 25 frames of an unknown frame (A1 4(b))"


D_BANDS = ((-np.inf, 0.03), (0.03, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, np.inf))


def _band_name(lo, hi):
    if lo == -np.inf:
        return f"D <= {hi:.2f}"
    if hi == np.inf:
        return f"D > {lo:.2f}"
    return f"{lo:.2f} < D <= {hi:.2f}"


def _d_groups(res):
    """Right-contact rows (checkable or not) and left-contact rows (checkable only) with subject and mode."""
    crs = [dict(ab=r["ab"], mode=r["mode"], stem=r["stem"], **c) for r in res for c in r.get("contacts_D", [])]
    lcs = [dict(ab=r["ab"], mode=r["mode"], stem=r["stem"], **c) for r in res for c in r.get("contacts_DL", [])]
    return crs, lcs


def _d_summary(res):
    crs, lcs = _d_groups(res)
    if not crs:
        return ""
    t2 = [c for c in crs if c["mode"] == "levelground" and c["plates"] == "FP5" and c["label"] == "turn2" and c["D"] > -1e9]
    oth = [c["D"] for c in crs if c["mode"] == "levelground" and not (c["plates"] == "FP5" and c["label"] == "turn2")
           and c["D"] > -1e9]
    lsame = [c["D"] for c in lcs if c["mode"] == "levelground" and c["plates"] == "FP6" and c["label"] == "turn2"]
    parts = []
    for lo, hi in D_BANDS:
        rr = [c for c in t2 if lo < c["D"] <= hi]
        vv = [c for c in rr if c["n_valid"]]
        md = np.median(np.array([c["err_med"] for c in vv]), axis=0) if vv else np.zeros(3)
        ub = np.max(np.array([c["err_ub"] for c in vv]), axis=0) if vv else np.zeros(3)
        per = ", ".join(f"{ab} {sum(1 for c in rr if c['ab'] == ab)}" for ab in sorted({c["ab"] for c in rr}))
        parts.append(f"{_band_name(lo, hi)}: {len(rr)} contacts ({per or '-'}), {sum(c['n_valid'] for c in rr)} valid frames"
                     + (f" (target error implied by D over these frames, h/k/a median {_fmt3(md)}, max {_fmt3(ub)} N m/kg)"
                        if vv and lo >= 0.03 else ""))
    res_ = [c for c in t2 if 0.05 < c["D"] <= 0.15]
    return (f"- **A4 (ii) residue.** D of the {len(t2)} checkable right turn2 contacts on FP5 (every other level-ground "
            f"right contact has D <= {max(oth) if oth else float('nan'):.3f}): " + "; ".join(parts) + ". Noise floor of D "
            f"in the same subjects: other level-ground right contacts max {max(oth) if oth else float('nan'):.3f} BW (n {len(oth)}), "
            f"left contacts on FP6 in the same turn2 steps max {max(lsame) if lsame else float('nan'):.3f} BW (n {len(lsame)}). "
            f"The {len(res_)} contacts with 0.05 < D <= 0.15 (>= 1.7 x that maximum) keep {sum(c['n_valid'] for c in res_)} "
            f"valid frames although their sustained single-support deficit shows that part of the right-foot load bypasses FP5 "
            f"(the A4 draft's '7 runs, 162 frames' counts only their single-support frames with s > 0.10).")


def _d_table(res):
    crs, lcs = _d_groups(res)
    L = []
    P = L.append
    P("| subject | mode | side | plate, label | contacts | checkable | D median / p90 / max | D > 0.15 | 0.10 < D <= 0.15: n (valid frames) | 0.05 < D <= 0.10: n (valid frames) | 0.03 < D <= 0.05: n (valid frames) |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")

    def row(ab, m, side, key, rr, with_valid=True):
        ck = [c for c in rr if c["D"] > -1e9]
        if not ck:
            return
        D = np.array([c["D"] for c in ck])

        def band(lo, hi):
            bb = [c for c in ck if lo < c["D"] <= hi]
            return f"{len(bb)} ({sum(c['n_valid'] for c in bb)})" if with_valid else f"{len(bb)}"
        P(f"| {ab} | {m} | {side} | {key} | {len(rr)} | {len(ck)} | {np.median(D):+.3f} / {np.percentile(D, 90):+.3f} / "
          f"{D.max():+.3f} | {int((D > 0.15).sum())} | {band(0.10, 0.15)} | {band(0.05, 0.10)} | {band(0.03, 0.05)} |")
    for ab in sorted({c["ab"] for c in crs}):
        for m in C.MODES:
            rr = [c for c in crs if c["ab"] == ab and c["mode"] == m]
            if not rr:
                continue
            if m == "levelground":
                for key in sorted({(c["plates"], c["label"]) for c in rr}):
                    row(ab, m, "R", f"{key[0]}, {key[1]}", [c for c in rr if (c["plates"], c["label"]) == key])
                ll = [c for c in lcs if c["ab"] == ab and c["mode"] == m]
                row(ab, m, "L", "FP6, turn2", [c for c in ll if c["plates"] == "FP6" and c["label"] == "turn2"], False)
                row(ab, m, "L", "all other", [c for c in ll if not (c["plates"] == "FP6" and c["label"] == "turn2")], False)
            else:
                row(ab, m, "R", "all", rr)
                row(ab, m, "L", "all", [c for c in lcs if c["ab"] == ab and c["mode"] == m], False)
    return L


PRE_SPEC_PATH = "/path/to/pinn_feasibility/camargo/PRE_SPEC.md"


def _a4_in_prespec():
    try:
        with open(PRE_SPEC_PATH) as fh:
            return "## Amendment A4" in fh.read()
    except OSError:
        return False


def _per_subject(rows):
    """'AB06 9 (1525), AB09 ...': contacts and their valid frames per subject."""
    return ", ".join(f"{ab} {sum(1 for c in rows if c['ab'] == ab)} ({sum(c['n_valid'] for c in rows if c['ab'] == ab)} frames)"
                     for ab in sorted({c["ab"] for c in rows}))


def _verdict(res, dec_rows, modes):
    """Verdict paragraph (round 3): gate, mask, specification, targets, metadata; numbers computed here."""
    L = ["## Verdict (round 3)\n"]
    ok_k1 = bool(dec_rows) and all(np.all(q[2] <= 5) for q in dec_rows)
    L.append(f"- **Gate K1 (A1.6 as amended by A2.3/A2.4): {'PASS' if ok_k1 else 'FAIL'}** (worst deciding subject-mode "
             f"{max(float(np.nanmax(q[2])) for q in dec_rows):.2f} %)." if dec_rows else "- Gate K1: no deciding trials.")
    crs, _ = _d_groups(res)
    t2 = [c for c in crs if c["mode"] == "levelground" and c["plates"] == "FP5" and c["label"] == "turn2"]
    bl = [c for c in t2 if 0.05 < c["D"] <= 0.15]
    lg = [r for r in res if r["mode"] == "levelground"]
    c05 = sum(r["partial"]["0.05"]["lost"] for r in lg) - sum(r["partial"]["0.15"]["lost"] for r in lg)
    L.append(f"- **Mask: right-foot wrench not known in valid frames (blocker by the review rule).** {len(bl)} right turn2 "
             f"contacts on FP5 with 0.05 < D <= 0.15 BW ({_per_subject(bl)}) "
             f"keep {sum(c['n_valid'] for c in bl)} valid frames (0 in test-condition trials) although D is 1.7-5 x the "
             f"noise maximum of the same subjects and rises with the foot's position toward the plate edge (G4). "
             f"Their mean single-support deficit is positive (G16), unlike the ramp contacts with D up to 0.144, whose D comes "
             f"from oscillations of the kinematic demand (G17). Fix options: a level-ground threshold of 0.05 BW (ramp/stair kept "
             f"at 0.15) would remove {c05} more level-ground valid frames here (9310 over all 22 subjects, none in test "
             f"conditions), or a sustained-mean criterion (e.g. mean s over the provable single-support frames > 0.03 BW). "
             f"A4 item 6 states the residue as '7 runs ... 162 frames': that counts only the provable single-support frames with "
             f"s > 0.10 of these contacts.")
    has_a4 = _a4_in_prespec()
    mr_ = [r["mask_rebuild"] for r in res]
    L.append(f"- **Specification: {'A4 is in PRE_SPEC.md; the npz masks equal my rebuild from the PRE_SPEC text (A1 + A2 + A4) in ' + str(sum(m['valid_eq'] for m in mr_)) + '/' + str(len(mr_)) + ' trials' if has_a4 else 'A4 is not in PRE_SPEC.md (major: deviation from A1/A2)'}.** "
             f"The npz masks drop {sum(m['a3_removed_valid'] for m in mr_) + sum(m['a4_removed_valid'] for m in mr_)} of "
             f"{sum(m['a2_valid'] for m in mr_)} A1/A2-valid frames (part (i) {sum(m['a3_removed_valid'] for m in mr_)}, part (ii) "
             f"{sum(m['a4_removed_valid'] for m in mr_)}).")
    L.append(f"- Targets: valid frames with abs(tau_target) > 4 N m/kg: {sum(r['n_target_valid_gt4'] for r in res)}; known-bug "
             f"garbage absent from tau_target (section C). Metadata mismatches: {sum(1 for r in res if not _meta_ok(r))}.\n")
    return "\n".join(L)


def build_markdown(res, errs, a, secs):
    L = []
    P = L.append
    subs = sorted({r["ab"] for r in res})
    modes = [m for m in C.MODES if any(r["mode"] == m for r in res)]
    P("# K1 closure and valid-mask verification (independent check)\n")
    P(f"Generated by `scripts/k1_closure.py run` on {time.strftime('%Y-%m-%d %H:%M')} from the npz files of "
      f"{', '.join(subs)} ({len(res)} trials, {len(errs)} errors, {secs:.0f} s) plus raw fp/markers/id/conditions "
      f"read through camargo_io. Moments in N m unless stated; N m/kg divides by the OpenSim model mass (A1.7); "
      f"BW = model mass x 9.80665 unless stated. Third verification round: the npz masks (converted 2026-10-20 20:27) "
      f"contain A2.1 as worded and the vertical force-balance rule of Amendment A4 (part (i) frames, part (ii) whole right "
      f"contacts with D > 0.15 BW; "
      + ("appended to PRE_SPEC.md on 2026-10-20" if _a4_in_prespec() else "draft scratchpad/partialfix/A4_draft.txt, not yet in PRE_SPEC.md")
      + ").\n")
    P("Definitions. filt6 = Vicon.Filter (butter(2, k*6*2*dt), k = (sqrt 2 - 1)^-0.25, MATLAB filtfilt with 6 "
      "odd-reflection padding samples, per NaN-free run). Compared frames = npz `valid` and released id finite on "
      "all three targets. %: RMSE / RMS(released id) over the compared frames of that subject-mode (A1.6). "
      "Variants: **A2** (gate, A2.3) = filt6(tau0 + B w_auth) with the authors' loads (per-trial plate sides by "
      "correlateForcePlates.m, no force threshold, every right plate summed, force at COP, no free moment); "
      "**A1** (A1.6 as first written) = filt6(tau0 + B w_raw) with the npz per-contact, 20 N-zeroed wrench; "
      "**A2thr** = authors' sides but plate force zeroed at vy <= 20 N; **B** = npz tau_target vs released id. "
      "`whole` filters the whole trial (what RUN_OSIM.m did), `seg` sets not-known frames to NaN first (each "
      "known segment filtered separately). Known-bug trial = a contact (my per-contact rule) on a plate the "
      "per-trial rule gave to the other foot (A2.3). Mask rebuild = my code from raw fp/markers + npz tau0: "
      "contacts (vy > 20 N >= 10 frames, nearer foot in >= 90 %), A1 4(a), A2.1 as worded, A4 (i) "
      "(r3 = (tau0[pelvis_ty] - filt6(Fy_R + Fy_L)) / BW per both-feet-known segment >= 21 frames; unknown in "
      ">= 10-frame runs with abs(r3) > 0.25 or >= 20-frame runs with r3 > 0.20 in right single support), "
      "A4 (ii) (left foot provably airborne = marker rule airborne, on no left or mixed contact, heel > 3 cm above its "
      "lowest height within +-1 s, >= 10 frames from any frame where this fails; treadmill: heel and toe; s = "
      "(tau0[pelvis_ty] - filt6(Fy_R per A1/A2-known segment >= 20 frames)) / BW; D = the largest value s exceeds "
      "throughout 20 consecutive provably-airborne frames of a run of right-contact frames; the run is unknown if "
      "D > 0.15), A2.2, A1 4(b),(c), all from the PRE_SPEC wording (A1, A2, A4), not from grf_wrench.\n")

    def grp(ab=None, m=None, bug=None, subjects=None):
        return [r for r in res if (ab is None or r["ab"] == ab) and (m is None or r["mode"] == m)
                and (bug is None or r["bug"] == bug) and (subjects is None or r["ab"] in subjects)]

    # ---------------- summary
    P("## Summary (computed)\n")
    dec_rows = []
    for ab in subs:
        for m in K1_DECIDING.get(ab, ()):
            rr = grp(ab, m, bug=False)
            if rr:
                dec_rows.append((ab, m, _rmse_pct(_merge([r["acc"]["A2_whole"] for r in rr]))[1],
                                 _rmse_pct(_merge([r["acc"]["A1_whole"] for r in rr]))[1],
                                 _rmse_pct(_merge([r["acc"]["A1_whole|noart"] for r in rr]))[1]))
    if dec_rows:
        worst = max(dec_rows, key=lambda q: np.nanmax(q[2]))
        P(f"- K1 as amended (A2.3 loads, A2.4 subject-modes, known-bug trials out): worst {worst[0]} {worst[1]} "
          f"{_fmt3(worst[2])} % -> **{'PASS' if all(np.all(q[2] <= 5) for q in dec_rows) else 'FAIL'}**.")
        bad1 = [q for q in dec_rows if np.any(q[3] > 5)]
        P(f"- A1.6 as first written (npz w_raw) on the same subject-modes: "
          + ("all <= 5 %." if not bad1 else "exceeds 5 % in " + "; ".join(
              f"{q[0]} {q[1]} {_fmt3(q[3])} % ({_fmt3(q[4])} % without the frames within 0.2 s of a > 10 N difference "
              f"between the authors' right-side load and w_raw)" for q in bad1) + "."))
    nt = len(res)
    mr_ = [r["mask_rebuild"] for r in res]
    P(f"- Mask rebuilt from raw data with A1 4(a) + A2.1 (as worded) + A4 (i) + (ii) + A2.2 + A1 4(b),(c): `known` "
      f"identical in {sum(m['known_eq'] for m in mr_)}/{nt} trials, `valid` in {sum(m['valid_eq'] for m in mr_)}/{nt} "
      f"({sum(m['valid_ndiff'] for m in mr_)} differing frames; without part (ii) the rebuild would differ in "
      f"{sum(m['valid_ndiff_without_ii'] for m in mr_)} frames); `stance_r` identical in {sum(m['stance_eq'] for m in mr_)}/{nt}.")
    a3rem = sum(m["a3_removed_valid"] for m in mr_)
    a4rem = sum(m["a4_removed_valid"] for m in mr_)
    a2v = sum(m["a2_valid"] for m in mr_)
    tst = [r for r in res if r["test_cond"]]
    P(f"- A4 ({'in PRE_SPEC.md' if _a4_in_prespec() else 'not in PRE_SPEC.md: the npz masks deviate from A1/A2 as written until it is appended'}): part (i) makes "
      f"{sum(m['a3_unbalanced'] for m in mr_)} frames unknown in {sum(m['a3_runs'] for m in mr_)} runs and removes {a3rem} of "
      f"{a2v} A1/A2-valid frames ({100.0 * a3rem / max(a2v, 1):.2f} %; {sum(m['a3_removed_valid_stance'] for m in mr_)} right "
      f"stance; {sum(r['mask_rebuild']['a3_removed_valid'] for r in tst)} in test-condition trials, ramp 18 deg / stair 7 in, "
      f"{len(tst)} trials); part (ii) makes {sum(m['a4_runs'] for m in mr_)} right-contact runs unknown "
      f"({sum(m['a4_frames'] for m in mr_)} frames, {sum(m['a4_new_frames'] for m in mr_)} of them not already unknown) and "
      f"removes {a4rem} further valid frames ({json.dumps(dict(sorted(_sumdict([m['a4_removed_labels'] for m in mr_]).items(), key=lambda q: -q[1])))}; "
      f"{sum(r['mask_rebuild']['a4_removed_valid'] for r in tst)} in test-condition trials); npz valid frames that A1/A2 "
      f"alone would not make valid: {sum(m['npz_valid_not_A2'] for m in mr_)}.")
    sube = [e for r in res for e in r["sub_episodes"]]
    ss10 = [e for r in res for e in r["ss_episodes_010"]]
    sp = _sumdict([r["spike"] for r in res])
    P(f"- Imbalance left in valid frames (criteria other than A4's): >= 20-frame runs with abs(r3) > 0.15 BW: {len(sube)} "
      f"({sum(e[2] for e in sube)} frames); right single support (left foot airborne by marker height) with res > 0.10 BW "
      f"for >= 20 frames: {len(ss10)} ({sum(e[6] for e in ss10)} frames, all listed in D); short spikes abs(r3) > 0.25 BW: "
      f"{sp.get('frames', 0)} frames in {sp.get('runs', 0)} runs ({sp.get('negative', 0)} negative), "
      f"{sp.get('near_segment_edge', 0)} within 10 frames of a both-feet-known segment edge (a left-foot marker-rule "
      f"transition), {sp.get('pre_right_onset', 0)} in the 10 frames before a right plate onset, {sp.get('other', 0)} elsewhere.")
    for thr in ("0.20", "0.15", "0.10", "0.05", "0.03"):
        pa = [r["partial"][thr] for r in res]
        lostm = {m: (sum(r["partial"][thr]["lost"] for r in grp(m=m)), sum(r["mask_rebuild"]["a2_valid"] for r in grp(m=m))) for m in modes}
        P(f"- A4 (ii) at D > {thr} BW: {sum(q['contacts'] for q in pa)} right-contact runs "
          f"({', '.join(f'{k} {v}' for k, v in sorted(_sumdict([{l_: 1} for q in pa for l_ in q['labels']]).items(), key=lambda q: -q[1]))}); "
          f"npz-valid frames inside them {sum(q['valid_in'] for q in pa)}; cost relative to A1/A2 + A4 (i): "
          + (", ".join(f"{m} {lo} ({100.0 * lo / max(nv, 1):.2f} %)" for m, (lo, nv) in lostm.items() if lo) or "0")
          + f" valid frames ({sum(r['partial'][thr]['lost'] for r in tst)} in test-condition trials); vs the npz mask: "
          f"{sum(q['vs_npz_lost'] for q in pa)} more frames lost, {sum(q['vs_npz_gained'] for q in pa)} regained.")
    dsum = _d_summary(res)
    if dsum:
        P(dsum)
    bug = [r for r in res if r["bug"]]
    if bug:
        P(f"- Known-bug trials: {len(bug)} ({', '.join(f'{ab} {m}: {len(grp(ab, m, bug=True))}' for ab in subs for m in modes if grp(ab, m, bug=True))}); "
          f"released right ankle up to {max(r['max_ankle_id_swing_perkg'] for r in bug):.2f} N m/kg in our valid swing frames, "
          f"tau_target at most {max(r['max_ankle_target_swing_perkg'] for r in bug):.2f} N m/kg there and "
          f"{max(max(r['max_abs_target_valid_perkg']) for r in bug):.2f} N m/kg on any target joint in valid frames.")
    P(f"- Garbage check: frames with abs(released id) > 4 N m/kg on a target joint: {sum(r['n_id_gt4'] for r in res)} "
      f"({sum(r['n_id_gt4_valid'] for r in res)} valid, {sum(r['n_id_gt4_known'] for r in res)} known); valid frames with "
      f"abs(tau_target) > 4 N m/kg: {sum(r['n_target_valid_gt4'] for r in res)}; > 2.5 N m/kg (h/k/a): "
      f"{' / '.join(str(sum(r['n_target_valid_gt25'][j] for r in res)) for j in range(3))}.")
    nin = sum(len(r["insp_vs"]) + len(r["insp_inv"]) for r in res)
    P(f"- Random frames inspected in the raw data: {nin}, not confirmed: "
      f"{sum(x['verdict'] != 'OK' for r in res for x in r['insp_vs'] + r['insp_inv'])}.")
    P(f"- Metadata mismatches vs raw conditions: {sum(1 for r in res if not _meta_ok(r))} of {nt} trials.\n")
    P(_verdict(res, dec_rows, modes))

    # ---------------- (A)/(B)
    P("## A. K1 closure and B. tau_target vs released id\n")
    for g in ("clean", "bug"):
        P(f"### {'trials without the assignment bug' if g == 'clean' else 'known-bug trials (reported separately)'}\n")
        P("| subject | mode | trials | frames | A2 whole RMSE (h/k/a) | A2 whole % | A2 max abs | A2 seg % | A1 whole % | A1 seg % | A1 max abs | A2thr % | B RMSE | B % | B max abs |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ab in subs:
            for m in modes:
                rr = grp(ab, m, bug=(g == "bug"))
                if not rr:
                    continue
                A = {v: _rmse_pct(_merge([r["acc"][v] for r in rr])) for v in VARIANTS}
                P(f"| {ab} | {m} | {len(rr)} | {A['A2_whole'][3]} | {_fmt3(A['A2_whole'][0], 3)} | {_fmt3(A['A2_whole'][1])} | "
                  f"{_fmt3(A['A2_whole'][2])} | {_fmt3(A['A2_seg'][1])} | {_fmt3(A['A1_whole'][1])} | {_fmt3(A['A1_seg'][1])} | "
                  f"{_fmt3(A['A1_whole'][2], 1)} | {_fmt3(A['A2_thr20'][1])} | {_fmt3(A['B_target'][0])} | {_fmt3(A['B_target'][1])} | "
                  f"{_fmt3(A['B_target'][2], 1)} |")
        P("")
    P("### K1 decision (A2.3 definition, A2.4 subject-modes, known-bug trials excluded)\n")
    P("| subject | mode | deciding | A2 whole % (h/k/a) | pass (<= 5 % each) | worst single trial A2 % (h/k/a) | A1 whole % (h/k/a) | A1 would pass |")
    P("|---|---|---|---|---|---|---|---|")
    gate_ok, a1_ok = True, True
    for ab in subs:
        for m in modes:
            rr = grp(ab, m, bug=False)
            if not rr:
                continue
            A2 = _rmse_pct(_merge([r["acc"]["A2_whole"] for r in rr]))[1]
            A1 = _rmse_pct(_merge([r["acc"]["A1_whole"] for r in rr]))[1]
            dec = m in K1_DECIDING.get(ab, ())
            ok, ok1 = bool(np.all(A2 <= 5.0)), bool(np.all(A1 <= 5.0))
            if dec:
                gate_ok &= ok
                a1_ok &= ok1
            pt = np.array([_rmse_pct(r["acc"]["A2_whole"])[1] for r in rr if r["acc"]["A2_whole"]["n"]])
            wt = np.nanmax(pt, axis=0) if pt.size else np.full(3, np.nan)
            P(f"| {ab} | {m} | {'yes' if dec else 'no (A2.4)'} | {_fmt3(A2)} | {'PASS' if ok else 'FAIL'} | {_fmt3(wt)} | {_fmt3(A1)} | {'yes' if ok1 else 'NO'} |")
    P(f"\n**K1 (A2.3/A2.4): {'PASS' if gate_ok else 'FAIL'}.** A1.6 as first written (npz w_raw, deciding subject-modes): "
      f"{'would pass' if a1_ok else 'would FAIL'}.\n")
    P("### Where A1.6-as-written differs (clean trials): compared frames within 0.2 s of a frame where the authors' right-side "
      "vertical load differs from w_raw by > 10 N ('art') vs all other compared frames\n")
    P("| subject | mode | art frames | A1 % on art frames | A1 % on the other frames | B % on the other frames | authors' right-side Fy on compared frames outside right contacts, min / max N |")
    P("|---|---|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = grp(ab, m, bug=False)
            if not rr:
                continue
            A_art = _rmse_pct(_merge([r["acc"]["A1_whole|art"] for r in rr]))
            A_no = _rmse_pct(_merge([r["acc"]["A1_whole|noart"] for r in rr]))
            mn = min(r["auth_swing_Fy_minmax"][0] for r in rr)
            mx = max(r["auth_swing_Fy_minmax"][1] for r in rr)
            B_no = _rmse_pct(_merge([r["acc"]["B_target|noart"] for r in rr]))
            P(f"| {ab} | {m} | {A_art[3]} | {_fmt3(A_art[1]) if A_art[3] else '-'} | {_fmt3(A_no[1])} | {_fmt3(B_no[1])} | {mn:.1f} / {mx:.1f} |")
    P("")
    P("### Filtering: whole trial vs per known segment\n")
    P("| mode | max abs(whole - seg) over compared frames, A1 [N m] | same, A2 [N m] |")
    P("|---|---|---|")
    for m in modes:
        rr = grp(m=m)
        P(f"| {m} | {max(r['whole_vs_seg_A1_max'] for r in rr):.3f} | {max(r['whole_vs_seg_A2_max'] for r in rr):.3f} |")
    P("")
    P("### Stance / swing split (clean trials, all subjects pooled), % of RMS(released id) over that subset\n")
    P("| mode | A2 stance % | A2 swing % | A1 stance % | A1 swing % | B stance % | B swing % | B stance RMSE N m | B swing RMSE N m |")
    P("|---|---|---|---|---|---|---|---|---|")
    for m in modes:
        rr = grp(m=m, bug=False)
        if not rr:
            continue
        g_ = {k: _rmse_pct(_merge([r["acc"][k] for r in rr])) for k in
              ("A2_whole|stance", "A2_whole|swing", "A1_whole|stance", "A1_whole|swing", "B_target|stance", "B_target|swing")}
        P(f"| {m} | {_fmt3(g_['A2_whole|stance'][1])} | {_fmt3(g_['A2_whole|swing'][1])} | {_fmt3(g_['A1_whole|stance'][1])} | "
          f"{_fmt3(g_['A1_whole|swing'][1])} | {_fmt3(g_['B_target|stance'][1])} | {_fmt3(g_['B_target|swing'][1])} | "
          f"{_fmt3(g_['B_target|stance'][0])} | {_fmt3(g_['B_target|swing'][0])} |")
    P("")
    P("### Physics layer on every released-finite frame (A2 whole, >= 0.5 s from the ends, all trials incl. bug trials)\n")
    P("| subject | mode | frames | RMSE N m (h/k/a) | max abs N m |")
    P("|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = grp(ab, m)
            if rr:
                A = _rmse_pct(_merge([r["acc_A2_allfinite"] for r in rr]))
                P(f"| {ab} | {m} | {A[3]} | {_fmt3(A[0], 3)} | {_fmt3(A[2])} |")
    P("")

    # ---------------- (C)
    P("## C. Known-bug and garbage trials\n")
    idx_rows = {ab: _read_index(ab) for ab in subs}
    agree = sum(str(idx_rows[r["ab"]].get((r["mode"], r["stem"]), {}).get("assign_bug", "")) == str(int(r["bug"])) for r in res)
    P(f"Known-bug trials by my per-contact vs per-trial comparison: {len(bug)}; agreement with convert_subject's "
      f"`assign_bug` column: {agree}/{nt} trials. Listed: every known-bug trial, every trial whose released id exceeds "
      f"4 N m/kg on a target joint in any finite frame, and every trial whose released right ankle exceeds 0.5 N m/kg in "
      f"our valid swing frames.\n")
    P("| subject | mode | trial | bug contacts (plate@t: foot (authors' side)) | max abs id N m/kg (h/k/a) | where (t s, joint, label, our mask) | frames id > 4 N m/kg: all / valid | valid&NaN | swing ankle id max | tau_target valid max (h/k/a) | swing ankle target max | diagnosis |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        g4 = bool(np.nanmax(r["max_abs_id_perkg"]) > 4.0) if np.any(np.isfinite(r["max_abs_id_perkg"])) else False
        sw = r["max_ankle_id_swing_perkg"] if np.isfinite(r["max_ankle_id_swing_perkg"]) else 0.0
        if not (r["bug"] or g4 or sw > 0.5):
            continue
        diag = []
        for part in r["bug_desc"].split(";"):
            if ":r(side l)" in part:
                diag.append("right-foot contact on a plate given to the left: released right id NaN there, its load put on the left leg")
            elif ":l(side r)" in part:
                diag.append("left-foot contact on a plate given to the right: its load applied to the right foot in the released id (unmasked garbage while the right foot is airborne)")
        w = r["id_max_at"]
        if g4 and not r["bug"]:
            diag.append(f"released {w['joint']} {w['perkg']:+.2f} N m/kg at {w['t']:.2f} s in a frame our mask calls "
                        f"{'valid' if w['valid'] else ('known' if w['known'] else 'unknown')} (tau0_ty {w['tau0_ty_bw']:.2f} BW)")
        if sw > 0.5 and not r["bug"]:
            diag.append(f"released right ankle {sw:.2f} N m/kg in our valid swing (sub-20 N / negative belt readings applied by the authors' ID)")
        diag = sorted(set(diag))
        where = f"{w['t']:.2f}, {w['joint']}, {w['label']}, {'valid' if w['valid'] else ('known' if w['known'] else 'unknown')}"
        P(f"| {r['ab']} | {r['mode']} | {r['stem']} | {r['bug_desc'] or '-'} | {_fmt3(r['max_abs_id_perkg'])} | {where} | "
          f"{r['n_id_gt4']} / {r['n_id_gt4_valid']} | {r['n_valid_nan']} | "
          f"{r['max_ankle_id_swing_perkg']:.2f} | {_fmt3(r['max_abs_target_valid_perkg'])} | {r['max_ankle_target_swing_perkg']:.2f} | {'; '.join(diag)} |")
    P("")
    vn_clean = [r for r in res if not r["bug"] and r["n_valid_nan"] > 0]
    if vn_clean:
        def _dom(r):
            c = r.get("valid_nan_class", {})
            return max(c, key=c.get) if c else "?"
        P(f"Trials without the assignment bug that have valid frames with a NaN released id ({len(vn_clean)} trials, "
          f"{sum(r['n_valid_nan'] for r in vn_clean)} frames; dominant cause from the rebuilt authors' NaN mask): "
          + "; ".join(f"{r['ab']} {r['stem']} {r['n_valid_nan']} ({_dom(r)})" for r in sorted(vn_clean, key=lambda q: -q['n_valid_nan']))
          + f". Of these, {sum(1 for r in vn_clean if np.nanmax(r['max_abs_id_perkg']) > 4.0)} have a released moment above 4 N m/kg; "
          "the NaN frames only drop out of the K1 comparison.\n")
    P("### Why valid frames are NaN in the released id (rebuilt authors' NaN mask), per subject-mode\n")
    P("| subject | mode | valid&NaN | right foot on a right plate the authors gave to 'l' | right plate, authors' filtered vy <= 200 N | tolerated gap (A2.1) | other / swing |")
    P("|---|---|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = [r for r in grp(ab, m) if "valid_nan_class" in r]
            if not rr:
                continue
            c = _sumdict([r["valid_nan_class"] for r in rr])
            P(f"| {ab} | {m} | {sum(r['n_valid_nan'] for r in rr)} | {c['on_right_plate_authors_side_l']} | {c['on_right_plate_vyf_le_200N']} | "
              f"{c['gap_tolerated_A2.1']} | {c['other'] + c['swing_or_air_by_markers']} |")
    P("")

    # ---------------- (D)
    P("## D. Mask audit\n")
    for title, ss_ in ((f"{' + '.join(TASK_SUBJECTS)} pooled", TASK_SUBJECTS), (" + ".join(subs) + " pooled", None)):
        P(f"### Per mode, {title} (fractions of all frames)\n")
        P("| mode | trials | frames | valid | stance within valid | valid&finite | valid&NaN | invalid&finite | invalid&NaN | invalid&finite by reason: unknown / margin / edge / idle |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        for m in modes:
            rr = grp(m=m, subjects=ss_)
            if not rr:
                continue
            N = sum(r["n"] for r in rr)
            v = sum(r["n_valid"] for r in rr)
            vn = sum(r["n_valid_nan"] for r in rr)
            rs = _sumdict([r["inval_fin_reason"] for r in rr])
            P(f"| {m} | {len(rr)} | {N} | {v / N:.3f} | {sum(r['n_valid_stance'] for r in rr) / max(v, 1):.3f} | {(v - vn) / N:.3f} | "
              f"{vn / N:.4f} | {sum(r['n_inval_fin'] for r in rr) / N:.3f} | {sum(r['n_inval_nan'] for r in rr) / N:.3f} | "
              f"{rs['unknown']} / {rs['margin']} / {rs['edge']} / {rs['idle']} |")
        P("")
    P("### Per subject and mode\n")
    P("| subject | mode | valid | stance within valid | valid&NaN frames | invalid&finite frames | A4 (i) frames unknown | A1/A2-valid frames removed by A4 (i) (labels) | A4 (ii) runs | further valid frames removed by A4 (ii) |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = grp(ab, m)
            if rr:
                N = sum(r["n"] for r in rr)
                v = sum(r["n_valid"] for r in rr)
                rm = sum(r["mask_rebuild"]["a3_removed_valid"] for r in rr)
                lab = _sumdict([r["mask_rebuild"]["a3_removed_labels"] for r in rr])
                a2v_ = sum(r["mask_rebuild"]["a2_valid"] for r in rr)
                rm4 = sum(r["mask_rebuild"]["a4_removed_valid"] for r in rr)
                P(f"| {ab} | {m} | {v / N:.3f} | {sum(r['n_valid_stance'] for r in rr) / max(v, 1):.3f} | "
                  f"{sum(r['n_valid_nan'] for r in rr)} | {sum(r['n_inval_fin'] for r in rr)} | "
                  f"{sum(r['mask_rebuild']['a3_unbalanced'] for r in rr)} | {rm} ({100.0 * rm / max(a2v_, 1):.2f} %) "
                  f"{json.dumps(dict(sorted(lab.items(), key=lambda q: -q[1])))} | {sum(r['mask_rebuild']['a4_runs'] for r in rr)} | "
                  f"{rm4} ({100.0 * rm4 / max(a2v_, 1):.2f} %) |")
    P("")
    P("### Independent rebuilds and array checks\n")

    def cnt(f):
        return sum(1 for r in res if f(r))
    P(f"- npz `known` equals my rebuild (A1 4(a) + A2.1 as worded + A4 (i), (ii) + A2.2): {cnt(lambda r: r['mask_rebuild']['known_eq'])}/{nt} trials "
      f"({sum(r['mask_rebuild']['known_ndiff'] for r in res)} differing frames); `valid` (+ 25-frame margin, 0.5 s edges, not idle): "
      f"{cnt(lambda r: r['mask_rebuild']['valid_eq'])}/{nt} ({sum(r['mask_rebuild']['valid_ndiff'] for r in res)} frames); `stance_r` "
      f"(right plate contact or marker stance; treadmill: right belt contact): {cnt(lambda r: r['mask_rebuild']['stance_eq'])}/{nt}; "
      f"`valid` equals known & margin & edges & not idle from the npz fields alone: {cnt(lambda r: r['valid_rebuild_equal'])}/{nt}; "
      f"invalid frames without a reason: {sum(r['n_invalid_without_reason'] for r in res)}.")
    P(f"- A2.1 tolerated gap frames (right foot): {sum(r['mask_rebuild']['tol_frames'] for r in res)}, of them valid "
      f"{sum(r['mask_rebuild']['tol_valid'] for r in res)}.")
    og = [r for r in res if r["mode"] != "treadmill"]
    P(f"- Authors' released-id NaN mask rebuilt (RemoveInvalidRegions.m with grf_wrench.foot_on_ground_markers, Vicon-filtered vy > 200 N, "
      f"per-trial sides, gaps < 25 kept): identical in {cnt(lambda r: r['mode'] != 'treadmill' and r.get('authors_nanmask_ndiff', 1) == 0)}/{len(og)} "
      f"overground trials, {sum(r.get('authors_nanmask_ndiff', 0) for r in og)} differing frames of {sum(r['n'] for r in og)} "
      f"(this validates the marker-rule port used by both the module and this rebuild).")
    P(f"- npz arrays vs raw: released id max abs diff {max(r['chk'].get('id_maxdiff', np.nan) for r in res):.2e} N m, NaN pattern equal in "
      f"{cnt(lambda r: r['chk'].get('id_nan_pattern_equal', False))}/{nt}; w_raw vs my per-contact wrench max abs diff "
      f"{max(r['chk']['w_raw_maxdiff_N_or_Nm'] for r in res):.2e} (N, N m); on_plate_r equal {cnt(lambda r: r['chk']['on_plate_r_equal'])}/{nt}; "
      f"mixed equal {cnt(lambda r: r['chk']['mixed_equal'])}/{nt}; ik times on the fp sample grid (max {max(r['chk']['ik_to_fp_grid_max_s'] for r in res):.1e} s); "
      f"marker clock = ik clock in {cnt(lambda r: r['chk']['markers_clock_equal'])}/{nt}; id clock = ik clock in {cnt(lambda r: r['chk']['id_clock_equal'])}/{nt}; "
      f"w_filt vs my OpenSim pad+LowpassIIR per known segment max abs diff {max(r['chk']['w_filt_maxdiff'] for r in res):.2e}, "
      f"NaN outside known in {cnt(lambda r: r['chk']['w_filt_nan_outside_known'])}/{nt}, finite inside known in "
      f"{cnt(lambda r: r['chk']['w_filt_finite_inside_known'])}/{nt}; tau_target = tau0 + B w_filt max abs diff "
      f"{max(r['chk']['tau_target_identity_maxdiff'] for r in res):.2e} N m, NaN outside known in "
      f"{cnt(lambda r: r['chk']['tau_target_nan_outside_known'])}/{nt}, finite on every valid frame in {cnt(lambda r: r['chk']['tau_target_finite_on_valid'])}/{nt}.")
    ru = _sumdict([{k: v for k, v in r["raw_unknown_vs_npz_unknown"].items() if not isinstance(v, list)} for r in res])
    P(f"- Crude raw evidence of an unknown right-foot load (marker stance and no loaded plate whose COP is within 0.3 m of the right "
      f"heel-toe midpoint and either nearer to it or not at the left foot's height, or a mixed contact; A2.1 gaps excepted; A4 (i) "
      f"runs and A4 (ii) contacts added) vs npz unknown: both {ru.get('both', 0)}, raw only {ru.get('raw_only', 0)} (of them valid: **{ru.get('raw_only_valid', 0)}**), "
      f"npz only {ru.get('npz_only', 0)} frames.")
    P(f"- Shared-plate leak: valid right-contact frames with the COP nearer the left foot: {sum(r['leak_valid'] for r in res)} "
      f"(max vy {max(r['leak_valid_maxFy'] for r in res):.0f} N); of them with the left foot on the ground (overground: marker rule; treadmill: "
      f"heel or toe within 3 cm of its local minimum and midpoint over the right belt) and on no left contact: "
      f"{sum(r['shared0_valid'] for r in res)} (max vy {max(r['shared0_valid_maxFy'] for r in res):.0f} N); of these with the lowest left "
      f"marker within -0.04..+0.07 m of the right contact's COP height (the band in which a foot standing on that plate lies): "
      f"**{sum(r['shared_valid'] for r in res)}** (max vy {max(r['shared_valid_maxFy'] for r in res):.0f} N). COP > 0.3 m from the right "
      f"heel-toe midpoint in valid right-contact frames: {sum(r['far_valid'] for r in res)} (max vy {max(r['far_valid_maxFy'] for r in res):.0f} N).\n")
    P("| mode | valid right-contact frames, COP nearer the left foot | + left foot on the ground, no left contact | + left foot at the plate's height | left-foot height rel. to COP over the middle column, min / max m | COP > 0.3 m from right foot (max vy N) | raw-unknown but valid |")
    P("|---|---|---|---|---|---|---|")
    for m in modes:
        rr = grp(m=m)
        dys = [r["shared0_dy"] for r in rr if r["shared0_dy"]]
        P(f"| {m} | {sum(r['leak_valid'] for r in rr)} | {sum(r['shared0_valid'] for r in rr)} | {sum(r['shared_valid'] for r in rr)} | "
          f"{(f'{min(d[0] for d in dys):+.3f} / {max(d[1] for d in dys):+.3f}') if dys else '-'} | {sum(r['far_valid'] for r in rr)} "
          f"({max(r['far_valid_maxFy'] for r in rr):.0f}) | {sum(r['raw_unknown_vs_npz_unknown']['raw_only_valid'] for r in rr)} |")
    P("")
    P("### Vertical force balance in valid frames (A4 (i) residual r3; both feet's loads known)\n")
    P("| mode | frames checked | abs(r3) median | p95 | p99 | max | horizontal abs p99 | frames abs(r3) > 0.25 | >= 20-frame runs abs(r3) > 0.15 (frames) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for m in modes:
        rr = [r for r in grp(m=m) if r["res_sel"]]
        if not rr:
            continue
        ry = np.abs(np.concatenate([r["res_y"] for r in rr]))
        rxz = np.concatenate([r["res_xz"] for r in rr])
        rxz = rxz[np.isfinite(rxz)]
        se = [e for r in rr for e in r["sub_episodes"]]
        P(f"| {m} | {ry.size} | {np.median(ry):.3f} | {np.percentile(ry, 95):.3f} | {np.percentile(ry, 99):.3f} | {ry.max():.3f} | "
          f"{np.percentile(rxz, 99) if rxz.size else np.nan:.3f} | {int((ry > 0.25).sum())} | {len(se)} ({sum(e[2] for e in se)}) |")
    if sube:
        from collections import Counter
        P("\nSub-threshold episodes (>= 20 valid frames with abs(r3) > 0.15 BW) by label / right-foot / left-foot state: "
          + json.dumps(dict(Counter(f"{e[5]} {e[6]} {e[7]}" for e in sube))) + ". Largest: "
          + "; ".join(f"{ab} {stem} {e[0]:.2f}-{e[1]:.2f} s ({e[2]} fr, max {e[3]:.2f}, mean {e[4]:+.2f} BW, {e[5]}, {e[6]}, {e[7]})"
                      for ab, stem, e in sorted([(r["ab"], r["stem"], e) for r in res for e in r["sub_episodes"]], key=lambda q: -q[2][2])[:10]))
    P(f"\nShort spikes (valid frames with abs(r3) > 0.25 BW; A4 (i) needs >= 10 frames): {sp.get('frames', 0)} frames in {sp.get('runs', 0)} runs, "
      f"max {max(r['spike']['max'] for r in res):.2f} BW, {sp.get('negative', 0)} frames negative; within 10 frames of a both-feet-known "
      f"segment edge {sp.get('near_segment_edge', 0)}, in the 10 frames before a right plate onset {sp.get('pre_right_onset', 0)}, "
      f"elsewhere {sp.get('other', 0)}. Within 25 frames of a left-foot state change only {sp.get('near_left_only', 0)}, "
      f"right-foot only {sp.get('near_right_only', 0)}, both {sp.get('near_both', 0)}, neither {sp.get('near_none', 0)}.")
    tl = _sumdict([{k: v for k, v in r["tol_r3"].items() if k in ("frames", "gt025")} for r in res])
    P(f"\nA2.1-tolerated valid frames with r3 defined: {tl.get('frames', 0)}; abs(r3) > 0.25 BW in {tl.get('gt025', 0)}; max "
      f"{np.nanmax([r['tol_r3']['max'] for r in res if r['tol_r3']['frames']] or [np.nan]):.2f} BW. Frames with a NaN heel or toe "
      f"marker: {sum(r['nan_marker']['frames'] for r in res)}, of them valid {sum(r['nan_marker']['valid'] for r in res)}.")
    a3c = [(r["ab"], r["stem"], c) for r in res for c in r["a3_contacts"]]
    if a3c:
        vals = np.array([c[4] for _, _, c in a3c if np.isfinite(c[4])])
        P(f"\nRight contacts that lost frames to A4 (i): {len(a3c)}; with valid frames left: {len(vals)}; abs(r3) over their remaining valid "
          f"frames: median of maxima {np.median(vals) if vals.size else np.nan:.3f}, max {vals.max() if vals.size else np.nan:.3f} BW.")
    P("\n**Right single support** (valid, right foot on its plate contact(s), left foot airborne by the marker rule, on no plate "
      "and > 3 cm above its local ground level, >= 10 frames from left ground contact): res = (tau0[pelvis_ty] - filt6(Fy_right)) / BW. "
      "All body weight must pass through the right plate(s); a sustained positive residual means right-foot load no plate measured.\n")
    P("| subject | mode | frames | res median | p5 | p95 | p99 | >= 20-frame runs res > 0.20 | runs res > 0.10 (valid frames) |")
    P("|---|---|---|---|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = [r for r in grp(ab, m) if r["ss_n"]]
            if not rr:
                continue
            x = np.concatenate([r["ss_res"] for r in rr])
            P(f"| {ab} | {m} | {x.size} | {np.median(x):+.3f} | {np.percentile(x, 5):+.3f} | {np.percentile(x, 95):+.3f} | "
              f"{np.percentile(x, 99):+.3f} | {sum(len(r['ss_episodes']) for r in rr)} | {sum(len(r['ss_episodes_010']) for r in rr)} "
              f"({sum(r['ss_bad_frames_010'] for r in rr)}) |")
    if ss10:
        dmax = np.max(np.array([r["ss_dtau_max"] for r in res if r["ss_episodes_010"]]), axis=0)
        P("\nSingle-support runs with res > 0.10 BW for >= 20 frames: "
          + "; ".join(f"{ab} {stem} {e[0]:.2f}-{e[1]:.2f} s ({e[2]} fr, max {e[3]:.2f} BW, {e[4]}, {e[5]})"
                      for ab, stem, e in sorted([(r["ab"], r["stem"], e) for r in res for e in r["ss_episodes_010"]], key=lambda q: -q[2][2])[:12])
          + f". Target error if that missing load acted under the right heel or toe marker (max over runs): {_fmt3(dmax)} N m/kg.")
    P("\n**Right swing with the left foot alone on a left plate** (valid, not stance_r, >= 10 frames from right stance): "
      "res = (tau0[pelvis_ty] - filt6(Fy_left)) / BW; a sustained residual means load on an unseen support. Episode = >= 20 frames with abs(res) > 0.15 BW.\n")
    P("| subject | mode | frames | res median | p5 | p95 | p99 | episodes |")
    P("|---|---|---|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = [r for r in grp(ab, m) if r["sw_n"]]
            if not rr:
                continue
            x = np.concatenate([r["sw_res"] for r in rr])
            P(f"| {ab} | {m} | {x.size} | {np.median(x):+.3f} | {np.percentile(x, 5):+.3f} | {np.percentile(x, 95):+.3f} | "
              f"{np.percentile(x, 99):+.3f} | {sum(len(r['sw_episodes']) for r in rr)} |")
    swe = [(r["ab"], r["stem"], e) for r in res for e in r["sw_episodes"]]
    if swe:
        P("\nSwing episodes: " + "; ".join(f"{ab} {stem} {e[0]:.2f}-{e[1]:.2f} s ({e[2]} fr, {e[3]:+.2f} BW, {e[4]})" for ab, stem, e in swe[:20]))
    P("")
    P("### A4 (ii): deficit statistic D per contact\n")
    P("D per run of right-contact frames as defined above (R); the same statistic for left contacts with the feet swapped "
      "(L, right foot provably airborne) is the noise reference of the same manoeuvres. checkable = at least 20 consecutive "
      "provably-airborne frames. Valid frames = npz `valid` inside the contact.\n")
    for line in _d_table(res):
        P(line)
    crs_, _ = _d_groups(res)
    bl = sorted([c for c in crs_ if 0.05 < c["D"] <= 0.15 and c["n_valid"]], key=lambda c: -c["D"])
    if bl:
        P("\nRight contacts with 0.05 < D <= 0.15 that keep valid frames: " + "; ".join(
            f"{c['ab']} {c['stem']} {c['t0']:.2f}-{c['t1']:.2f} s ({c['plates']}, {c['label']}, D {c['D']:.3f}, valid {c['n_valid']}, "
            f"of them single support {c['n_valid_ss']}, s there mean {c['s_valid_mean']:+.2f} max {c['s_valid_max']:+.2f} BW, "
            f"target error implied by D, h/k/a median {_fmt3(np.array(c['err_med']))}, max {_fmt3(np.array(c['err_ub']))} N m/kg)"
            for c in bl) + ".")
    P("")
    P("### Kinematic glitches in valid frames (independent of loads)\n")
    P("Whole-body vertical force demand tau0[pelvis_ty]/BW outside [-0.05, 2.5] (vertical COM acceleration below -1.05 g or above 1.5 g).\n")
    P("| subject | mode | valid frames flagged | runs | tau0_ty/BW min / max over valid frames |")
    P("|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = grp(ab, m)
            if rr:
                P(f"| {ab} | {m} | {sum(r['glitch_valid'] for r in rr)} | {sum(r['glitch_runs'] for r in rr)} | "
                  f"{min(r['glitch_minmax'][0] for r in rr):.2f} / {max(r['glitch_minmax'][1] for r in rr):.2f} |")
    P("")
    P("### Largest valid&NaN and invalid&finite trials, run-level raw evidence and verdict\n")
    for title, ss_ in ((" + ".join(TASK_SUBJECTS), TASK_SUBJECTS), ("AB10 (K1 subject added by A2.4)", ("AB10",))):
        rr = grp(subjects=ss_)
        if not rr:
            continue
        P(f"**{title}**\n")
        for kind, key, evk, fver in (("valid&NaN", "n_valid_nan", "ev_valid_nan", _verdict_valid_nan),
                                     ("invalid&finite (edges and idle excluded)", "n_inval_fin", "ev_invalid_fin", _verdict_invalid_fin)):
            top = sorted(rr, key=lambda r: -r[key])[:3 if len(ss_) > 1 else 1]
            for r in top:
                P(f"- {kind} {r[key]} frames: {r['ab']} {r['mode']} {r['stem']} (bug: {r['bug_desc'] or 'none'}).")
                for ev in r[evk][:3]:
                    pl = "; ".join(f"{p['plate']} vy {p['vy']:.0f} N dR {p['dR']:.2f} dL {p['dL']:.2f} m contact {p['contact']} authors' side {p['side_authors']}"
                                   for p in ev["plates"]) or "no plate > 20 N"
                    P(f"  - {ev['t0']:.2f}-{ev['t1']:.2f} s ({ev['n']} fr, {ev['label']}, right stance {ev['stance']}, marker stance {ev['fsr_r']}, "
                      f"known {ev['known']}{', A4 (i) max abs(r3) %.2f BW' % ev['r3'] if ev['unb'] and ev['r3'] is not None else ''}"
                      f"{', A4 (ii) contact D %.3f BW' % ev['D'] if ev.get('part4') else ''}): {pl}. "
                      f"**Verdict:** {fver(ev)}.")
        P("")
    if any("unknown_finite_class" in r for r in res):
        P("Unknown-but-released-finite frames by cause, clean trials: " + json.dumps(_sumdict([r["unknown_finite_class"] for r in res if not r["bug"]]))
          + "; known-bug trials: " + json.dumps(_sumdict([r["unknown_finite_class"] for r in res if r["bug"]]))
          + ". 'authors_right_plate_pressed' = a left-foot contact on a plate the authors gave to the right (their right id then "
          "carries the left foot's load); 'authors_short_gap_lt25' = marker stance without a loaded right plate in a run shorter "
          "than 25 frames, which RemoveInvalidRegions.m keeps finite whether or not a plate is near (A2.1 tolerates only runs next "
          "to a right contact).\n")
    P("### Random frames inspected in the raw data\n")
    P("| subject | mode | trial | frame | t s | kind | verdict | label | evidence |")
    P("|---|---|---|---|---|---|---|---|---|")
    nbad = 0
    for r in res:
        for x in r["insp_vs"]:
            ev = "; ".join(f"{p['plate']} vy {p['vy']} N dR {p['dR']} dL {p['dL']} left-foot height rel. COP {p['dyL']} contact {p['contact']}" for p in x["plates"])
            ev += (f"; heel/toe speed {x['heel_speed_rel']}/{x['toe_speed_rel']} of max; w_raw F = plate F: {x['w_raw_F_match']}"
                   + (f"; r3 {x['r3']:+.3f} BW" if x["r3"] is not None else ""))
            nbad += x["verdict"] != "OK"
            P(f"| {r['ab']} | {r['mode']} | {r['stem']} | {x['k']} | {x['t']} | valid stance | {x['verdict']} | {x['label']} | {ev} |")
        for x in r["insp_inv"]:
            ev = "; ".join(x["why"]) + (" ; plates: " + "; ".join(f"{p['plate']} vy {p['vy']} dR {p['dR']} dL {p['dL']} {p['contact']}" for p in x["plates"]) if x["plates"] else "")
            nbad += x["verdict"] != "OK"
            P(f"| {r['ab']} | {r['mode']} | {r['stem']} | {x['k']} | {x['t']} | invalid | {x['verdict']} | {x['label']} | {ev} |")
    P(f"\nInspected frames not confirmed: {nbad}.\n")
    from collections import Counter
    cv = Counter((r["mode"], "valid stance") for r in res for x in r["insp_vs"])
    ci = Counter((r["mode"], "invalid") for r in res for x in r["insp_inv"])
    P("Frames inspected per mode: " + ", ".join(f"{m}: {cv.get((m, 'valid stance'), 0)} valid stance + {ci.get((m, 'invalid'), 0)} invalid" for m in modes) + ".\n")

    # ---------------- (E)
    P("## E. Physical sanity (valid frames)\n")
    P("### Right vertical force peak per right plate contact (peak over its valid frames)\n")
    P("| subject | mode | contacts fully valid | min / median / max BW (model mass) | min / median / max BW (SubjectInfo mass) | all contacts with a valid frame: n, min / median / max |")
    P("|---|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            pk = [p for r in grp(ab, m) for p in r["peaks"]]
            if not pk:
                continue
            fv = np.array([p[0] for p in pk if p[1]])
            fi = np.array([p[2] for p in pk if p[1]])
            al = np.array([p[0] for p in pk])
            P(f"| {ab} | {m} | {fv.size} | {_q3(fv)} | {_q3(fi)} | {al.size}, {_q3(al)} |")
    P("")
    P("### Treadmill right ankle moment (fully valid right stances)\n")
    P("| subject | stances | at 50 % of stance, target / released id [N m/kg] mean (sd) | at 30 % / 70 % (target) | stance minimum, target / released id mean (sd) | stance minimum, 5th-95th pct (target) | 50 % value by belt speed < 1 / 1-1.5 / >= 1.5 m/s |")
    P("|---|---|---|---|---|---|---|")
    for ab in subs:
        mid = np.array([x for r in grp(ab, "treadmill") for x in r["mid"]])
        if mid.size:
            spd = mid[:, 5]
            bys = " / ".join(f"{mid[(spd >= lo) & (spd < hi), 0].mean():.2f}" if ((spd >= lo) & (spd < hi)).any() else "-"
                             for lo, hi in ((0, 1.0), (1.0, 1.5), (1.5, 9)))
            P(f"| {ab} | {mid.shape[0]} | {mid[:, 0].mean():.3f} ({mid[:, 0].std():.3f}) / {mid[:, 1].mean():.3f} ({mid[:, 1].std():.3f}) | "
              f"{mid[:, 6].mean():.2f} / {mid[:, 7].mean():.2f} | "
              f"{mid[:, 2].mean():.3f} ({mid[:, 2].std():.3f}) / {mid[:, 3].mean():.3f} ({mid[:, 3].std():.3f}) | "
              f"{np.percentile(mid[:, 2], 5):.2f} .. {np.percentile(mid[:, 2], 95):.2f} | {bys} |")
    P("")
    P("### Moment ranges over valid frames [N m/kg] (tau_target; released id over valid & finite in brackets)\n")
    P("| subject | mode | hip min / max | knee min / max | ankle min / max | frames abs > 2.5 (target h/k/a) | 0.1-99.9 pct hip / knee / ankle (target) | labels of abs > 2.5 frames |")
    P("|---|---|---|---|---|---|---|---|")
    for ab in subs:
        for m in modes:
            rr = grp(ab, m, bug=False)
            if not rr:
                continue
            T = np.concatenate([r["tgt_valid_perkg"] for r in rr])
            LB = np.concatenate([r["tgt_valid_label"] for r in rr])
            I = np.concatenate([r["id_valid_perkg"] for r in rr]) if any(r["id_valid_perkg"].size for r in rr) else np.zeros((0, 3))
            cells = [(f"{T[:, j].min():.2f} / {T[:, j].max():.2f} [{I[:, j].min():.2f} / {I[:, j].max():.2f}]" if I.size else
                      f"{T[:, j].min():.2f} / {T[:, j].max():.2f}") for j in range(3)]
            over = [int((np.abs(T[:, j]) > 2.5).sum()) for j in range(3)]
            ol = (np.abs(T) > 2.5).any(axis=1)
            olab = dict(Counter(LB[ol].tolist())) if ol.any() else {}
            pc = " / ".join(f"{np.percentile(T[:, j], 0.1):.2f}..{np.percentile(T[:, j], 99.9):.2f}" for j in range(3))
            P(f"| {ab} | {m} | {cells[0]} | {cells[1]} | {cells[2]} | {over[0]} / {over[1]} / {over[2]} | {pc} | {json.dumps(olab) if olab else '-'} |")
    P("\n(known-bug trials excluded from this table; their tau_target maxima are in section C.)\n")

    # ---------------- (F)
    P("## F. Metadata vs raw conditions files\n")
    rng = np.random.default_rng(a.seed + 1)
    pick = []
    for m, k_ in zip(C.MODES, (2, 3, 3, 2)):     # 10 random trials, stratified by mode
        ii = [i for i, r in enumerate(res) if r["mode"] == m]
        if ii:
            pick += [int(i) for i in rng.choice(ii, size=min(k_, len(ii)), replace=False)]
    pick = sorted(pick)
    P("| subject | mode | trial | npz incline / stair / lead | raw | labels mismatching (frames) | treadmill speed: npz vs raw max abs diff; heel-speed check RMS m/s | ok |")
    P("|---|---|---|---|---|---|---|---|")
    for j in pick:
        r = res[j]
        mt, nm = r["meta"], r["npz_meta"]
        raw_s = (f"rampIncline {mt['incline_raw']}" if r["mode"] == "ramp" else f"stairHeight {mt['stair_raw']}" if r["mode"] == "stair"
                 else mt.get("lead_raw", "") if r["mode"] == "levelground" else "speed table")
        if r["mode"] in ("ramp", "stair"):
            raw_s += f"; {mt.get('lead_raw', '')}"
        sp_ = (f"{mt.get('speed_maxdiff', np.nan):.1e}; {mt.get('belt_from_heel_rms', np.nan):.3f} (n {mt.get('belt_n', 0)})"
               if r["mode"] == "treadmill" else "-")
        P(f"| {r['ab']} | {r['mode']} | {r['stem']} | {nm['incline']} / {nm['stair']} / '{nm['lead']}' | {raw_s} | "
          f"{mt.get('label_mismatch', 0) if r['mode'] != 'treadmill' else ('all treadmill' if mt.get('label_ok') else 'BAD')} | {sp_} | "
          f"{'OK' if _meta_ok(r) else 'MISMATCH'} |")
    nmeta_bad = [r for r in res if not _meta_ok(r)]
    P(f"\nAll {nt} trials: metadata mismatches {len(nmeta_bad)}"
      + ("" if not nmeta_bad else " (" + ", ".join(f"{r['ab']} {r['stem']}" for r in nmeta_bad[:20]) + ")") + "; "
      f"incline/stair height also consistent with the file-stem condition number in "
      f"{sum(1 for r in res if r['meta'].get('incline_vs_stem_ok', r['meta'].get('stair_vs_stem_ok', True)))}/{nt}; scalar dtype float64 in "
      f"{sum(1 for r in res if r['meta'].get('dtype_ok'))}/{nt}.")
    tm_ = grp(m="treadmill")
    if tm_:
        bo = [r["meta"].get("speed_best_offset_s") for r in tm_ if "speed_best_offset_s" in r["meta"]]
        P(f"Speed-table clock: the time shift (-5..+5 s, 0.25 s steps) that best matches the heel-marker belt speed is "
          f"{sorted(set(bo))} s over {len(bo)} treadmill trials (RMS at 0 s: max {max(r['meta'].get('speed_rms_at_0', 0) for r in tm_):.3f} m/s).")
        P(f"Treadmill: npz speed vs raw speed table max abs diff {max(r['meta'].get('speed_maxdiff', 0) for r in tm_):.1e} m/s "
          f"(speed table Header starts at {min(r['meta'].get('speed_header_start', np.nan) for r in tm_):.3f} s); belt speed from the "
          f"right heel marker (mean dz/dt over 30-70 % of stance) vs npz speed RMS "
          f"{np.sqrt(np.mean([r['meta']['belt_from_heel_rms'] ** 2 for r in tm_ if 'belt_from_heel_rms' in r['meta']])):.3f} m/s "
          f"over {sum(r['meta'].get('belt_n', 0) for r in tm_)} stances.")
    lines = []
    si = C.subject_info()
    for ab in subs:
        rr = grp(ab)
        mm = {round(r["npz_meta"]["mass_model"], 6) for r in rr}
        mi = {r["npz_meta"]["mass_info"] for r in rr}
        hh = {r["npz_meta"]["height"] for r in rr}
        om = osim_mass(C.model_path(ab))
        lines.append(f"{ab}: npz mass_model {sorted(mm)} vs sum of .osim body masses {om:.6f}; mass_info {sorted(mi)} vs SubjectInfo "
                     f"{float(si.loc[ab, 'mass_kg'])}; height {sorted(hh)} vs {float(si.loc[ab, 'height_m'])}")
    P("Masses and heights: " + "; ".join(lines) + ".\n")
    P(G_NOTES)
    if errs:
        P("## Errors\n")
        for r, tb in errs:
            P(f"- {r['ab']} {r['mode']} {r['stem']}: `{tb.strip().splitlines()[-1]}`")
    return "\n".join(L) + "\n"


G_NOTES = """## G. Diagnoses from targeted inspection (round 3, verified 2026-10-20 on the npz files converted at 20:27; reproduce with the subcommands or scratch scripts named)

1. **K1 recomputed outside this script.** `scratchpad/k1v3/explore/k1_mini.py` (own port of correlateForcePlates.m, own
   MATLAB-style filtfilt from lfilter with 6 odd-reflection padding samples): AB06 treadmill_04_01, AB06
   levelground_cw_normal_01_01, AB09 stair_4_r_01_01, AB10 ramp_6_r_01_01 and AB10 levelground_ccw_fast_02_02 give A2.3
   RMSE <= 0.0013 N m (<= 0.005 %) on all three joints, as the table in A.
2. **A1.6 as first written fails only through garbage in the released reference** (re-verified). AB06
   levelground_ccw_fast_05_01: after the right toe-off from Treadmill_R the plate reads -121.3 N (16.345 s) and +74.6 N
   (16.375 s) at a COP pinned at (x 1.12, z 0.00) m; the authors' ID applied this to the airborne foot: released hip -5.3 N m
   against filt6(tau0 + B w_raw) 62.0 N m and tau_target 59.7 N m (`a1diff AB06 levelground levelground_ccw_fast_05_01
   --joint 0`). Without the compared frames within 0.2 s of a > 10 N difference between the authors' right-side load and
   w_raw, AB06 level ground A1 is 0.01 / 0.01 / 0.00 % (table in A).
3. **A4 (ii) is implemented as drafted.** My rebuild from the A4 draft text equals the npz `known` and `valid` in 432/432
   trials. Example 2 of the fix round, AB09 levelground_ccw_slow_01_02 (FP5, turn2, D 0.315 BW): the whole contact
   49.50-50.63 s is unknown now, 0 valid frames inside (`window AB09 levelground levelground_ccw_slow_01_02 49.4 50.8`).
4. **Partial right contacts with D <= 0.15 BW stay valid.** Example 1, AB10 levelground_cw_fast_01_03, FP5 52.60-53.17 s
   (D 0.146): 45 valid frames (52.61-52.82 s). In right single support from 52.685 s r3 = +0.40 -> +0.14 BW, mid-stance
   +0.09..+0.13, and in push-off (right heel rising 0.07 -> 0.12 m) the deficit grows to +0.50 BW (52.955-53.095 s, unknown by
   A4 (i)) while the FP5 COP stays at 1/3 of the heel-toe distance and 6 cm lateral of the foot axis: FP5 carries only part
   of the push-off (`window AB10 levelground levelground_cw_fast_01_03 52.4 53.25`). AB09 levelground_cw_fast_01_02 (D 0.088):
   valid 35.40-35.625 s with r3 +0.15..+0.29 BW while the left toe is 11-14 cm up and the right heel rises. Why D of 0.05-0.15
   means a foot partly off FP5 and not noise: (a) noise floor of D in the same subjects: right level-ground contacts on all
   other plates <= 0.028 BW (302), the left foot on FP6 in the same turn2 steps <= 0.030 BW (92); in AB07, AB13, AB19, AB27
   (fix-round file dstat_4subj.json) every level-ground right contact type other than turn2 on FP5 <= 0.038 BW; (b) within
   each subject D rises with the foot's position toward the +x side of FP5, beyond which no COP is ever measured (x > -0.13 m):
   cw trials, toe-tip x: Spearman +0.81 / +0.86 / +0.76 (AB06 / AB09 / AB10, n 15-17, p <= 4e-4); ccw trials, heel x:
   +0.76 / +0.70 / +0.84 (p <= 2.4e-3); (c) D is continuous over the turn2 contacts (AB09 median 0.19, AB10 0.13 of 32 each)
   with no gap at 0.15. Scratch scripts: scratchpad/k1v3/explore/contacts_D.py, left_D.py, fp5_geom.py, fp5_geom2.py.
5. **Impact transients are not partial contacts.** AB06 levelground_ccw_fast_04_01 15.45-15.63 s: r3 +0.15..+0.25 BW across
   the right heel strike on FP5 (247 -> 810 N) and back to 0 by 15.65 s; D of that contact -0.025 (`window AB06 levelground
   levelground_ccw_fast_04_01 15.05 15.75`). Such transients and left-foot marker-rule edges make up the short spikes listed
   in D.
6. **Mixed contacts are real.** AB09 levelground_cw_slow_01_01 34.69-40.97 s: both feet on Treadmill_L (COP nearer the right
   foot in 24 % of the contact, the left in 76 %); the authors gave Treadmill_L to the right foot, so the released right id
   carries both feet's load there.
7. **'COP nearer the left foot' inside right contacts is geometric** (re-verified). AB06 stair_1_r_01_04 92.055 s: FP2 305 N
   at COP height 0.592 m while the left heel marker is at 0.502 m on the lower step (`leak AB06 stair stair_1_r_01_04`).
   With the height band only 7 level-ground frames remain (<= 32 N).
8. **COP > 0.3 m from the right heel-toe midpoint** (952 valid frames, max vy 105 N) occurs at contact ends at low load;
   moving those COPs to the midpoint changes tau_target by at most 0.16 N m/kg (round-2 script
   scratchpad/k1v2/explore/far_cop.py; the frames are unchanged in this round).
9. **Treadmill ankle.** At 50 % of stance AB06 -1.26 N m/kg (the -1.25 reference), AB09 -0.84, AB10 -0.51 N m/kg, equal to the
   released id within 0.01 N m/kg; plantarflexor-negative as documented.
10. **Knee above 2.5 N m/kg** only in AB10: ramp descent 64 valid frames (max 2.79; released 2.64) and level-ground turn2 5
    frames (2.54; released 2.49): a property of the 85.7 kg subject's data, not of the pipeline.
11. **Known-bug trial AB10 ramp_5_r_01_04**: the authors' per-trial sides are inverted for all five plates. The released right
    ankle reaches 6.12 N m/kg at 74.55 s in a frame our mask calls valid (85 such frames > 4 N m/kg); tau_target stays <= 2.16
    N m/kg.
12. **Missing markers.** AB10 stair_4_l_02_03: R_Toe_Tip is NaN in 616 frames; contacts there become mixed (unknown). No valid
    frame in the 432 trials has a NaN heel or toe marker.
13. **Horizontal balance** (re-run `shear`/`mlcheck` AB06 treadmill_04_01): vertical residual RMS 0.044 BW (corr 0.97),
    anterior-posterior 0.040 BW (corr 0.90); medio-lateral tau0[pelvis_tx] peaks at 3.4 Hz against 1.1 Hz in the measured GRF.
14. **AB06 ramp and stair plates read about 4 % BW below the kinematic demand for both feet** (median D right 0.041 / 0.050,
    left 0.034 / 0.044; AB06 level ground <= 0.021; AB09 and AB10 ramp/stair 0.001-0.016): consistent with A2.4 (re-saved AB06
    ramp/stair fp files, released id not reproducible). It stays below every A4 threshold and changes no mask; if the plates
    are the cause, AB06's ramp/stair stance loads in tau_target are about 4 % low.
15. **Reproducibility of the npz files.** The current convert_trial.py, re-run into scratch on AB09 levelground_ccw_slow_01_02,
    AB06 treadmill_01_01, AB10 levelground_ccw_slow_01_01, AB06 levelground_cw_slow_03_01, AB09 ramp_6_l_01_02, AB09
    stair_4_r_01_01, AB09 ramp_6_r_01_04, AB10 levelground_cw_fast_01_03, AB06 stair_4_r_01_01 and AB10 stair_4_l_02_03 (five
    of them with A4 (ii) contacts), gives all 31 arrays bit-identical to the files on disk
    (scratchpad/k1v3/explore/reconvert_check.py).
16. **All 22 subjects, level ground** (npz files converted 20:41-20:49; scratchpad/k1v3/explore/contacts_D_all.py and
    summ_all.py, 680 trials). The npz masks equal my A1 + A2 + A4 rebuild in 680/680 trials (0 differing frames). Right
    contacts with 0.05 < D <= 0.15 keep 6797 valid frames (0.54 % of the 1 254 320 level-ground valid frames, 0.08 % of all
    8 540 586): 57 turn2 contacts on FP5 (6604 frames: AB06 1525, AB08 1046, AB09 834, AB10 373, AB11 143, AB12 796, AB15 161,
    AB19 351, AB21 115, AB23 1127, AB24 133) and AB17 levelground_ccw_slow_01_02 FP1 walk-stand (D 0.130, 193 frames; right
    single support at 102.8-103.0 s with s +0.13..+0.18 BW, then standing with the left foot on the floor). Their mean s over
    the valid single-support frames is +0.077 BW (median; p10 +0.031, n 54), against -0.017 (turn2-FP5 contacts with D <= 0.03,
    n 523) and -0.021 (all other right level-ground contacts, n 1972; p90 <= +0.008): a sustained deficit, not a 20-frame
    excursion. Every other right level-ground contact type: D p99 0.027 over 2107 contacts. A level-ground threshold of 0.05
    BW would remove 9310 more valid frames over the 22 subjects.
17. **All 22 subjects, ramp, stair, treadmill** (2467 trials). Masks equal my rebuild in 157/157 treadmill, 1394/1394 ramp and
    916/916 stair trials. Ramp: 33 right contacts with 0.10 < D <= 0.15 (15 in test-condition trials, 1939 valid frames), but
    their mean single-support s is +0.004 BW (median; p10 -0.036, p90 +0.027), as for ramp contacts with D <= 0.05 (-0.003): D
    there comes from ~3 Hz oscillations of the kinematic demand, e.g. AB25 Ramp_6_R_01_03 FP2 62.2-62.7 s, s -0.22..+0.22 BW
    while FP2 reads a smooth 430-530 N (mean s -0.018, D 0.143; `window AB25 ramp Ramp_6_R_01_03 61.9 62.75`); this supports
    0.15 for ramp and stair. Stair: one contact in 0.10-0.15 (AB10 stair_4_l_02_02 FP1 idle, 6 valid frames). Treadmill: D <=
    0.019 over 1124 checkable right contacts. Per-subject median D on ramps 0.000-0.057 (AB12 0.057, AB20 0.046, AB06 0.041).
"""


def _q3(x):
    x = np.asarray(x)
    if not x.size:
        return "-"
    return f"{x.min():.2f} / {np.median(x):.2f} / {x.max():.2f}"


def _sumdict(ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = out.get(k, 0) + v
    return out


def _meta_ok(r):
    mt = r["meta"]
    ok = (mt["incline_ok"] and mt["stair_ok"] and mt["strings_ok"] and mt.get("lead_ok", False) and mt.get("dtype_ok", False)
          and mt.get("incline_vs_stem_ok", True) and mt.get("stair_vs_stem_ok", True))
    if r["mode"] == "treadmill":
        ok = ok and mt.get("label_ok", False) and mt.get("speed_maxdiff", 1.0) < 1e-4
    else:
        ok = ok and mt.get("label_mismatch", 1) == 0
    return bool(ok)


def cmd_shear(a):
    """Horizontal force balance: tau0[pelvis_tx/tz] (= sum m a, ground x/z) vs filt6(sum of plate forces), sign hypotheses."""
    z = load_npz(a.subject, a.mode, a.trial)
    raw = load_raw(a.subject, a.mode, a.trial, sensors=("fp",))
    fp = table(raw["fp"])
    t = z["t"]
    dt = float(np.median(np.diff(t)))
    names = [str(x) for x in z["coord_names"]]
    fpd = fp_at(fp, t)
    Ftot = sum(F for F, P in fpd.values())
    Ff = vicon_filter(Ftot, dt)
    BW = float(z["mass_model"]) * G0
    sel = z["valid"]
    for j, ax in enumerate("xyz"):
        tp = z["tau0"][:, names.index(f"pelvis_t{ax}")].astype(float)
        for sgn in (+1, -1):
            r = (tp - sgn * Ff[:, j])[sel] / BW
            print(f"  {ax}: sign {sgn:+d}: residual RMS {np.sqrt(np.mean(r ** 2)):.3f} BW, p99 {np.percentile(np.abs(r), 99):.3f}; "
                  f"corr(tau0, F) {np.corrcoef(tp[sel], Ff[sel, j])[0, 1]:+.3f}; RMS tau0 {np.sqrt(np.mean(tp[sel] ** 2)) / BW:.3f} RMS F {np.sqrt(np.mean(Ff[sel, j] ** 2)) / BW:.3f} BW")
    for p, (F, P) in fpd.items():
        print(f"  plate {p}: mean F [{', '.join(f'{v:.1f}' for v in F.mean(0))}] N, RMS [{', '.join(f'{v:.1f}' for v in np.sqrt((F ** 2).mean(0)))}] N")


def cmd_mlcheck(a):
    z = load_npz(a.subject, a.mode, a.trial)
    raw = load_raw(a.subject, a.mode, a.trial, sensors=("fp",))
    fp = table(raw["fp"])
    t = z["t"]
    dt = float(np.median(np.diff(t)))
    names = [str(x) for x in z["coord_names"]]
    fpd = fp_at(fp, t)
    F = vicon_filter(sum(Fp for Fp, P in fpd.values()), dt)
    BW = float(z["mass_model"]) * G0
    for j, ax in enumerate("xz"):
        jj = "xyz".index(ax)
        tp = z["tau0"][:, names.index(f"pelvis_t{ax}")].astype(float) / BW
        f = F[:, jj] / BW
        sl = slice(t.size // 2, t.size // 2 + 2000)
        x, y = tp[sl] - tp[sl].mean(), f[sl] - f[sl].mean()
        lags = range(-100, 101, 5)
        cc = [np.corrcoef(np.roll(x, L), y)[0, 1] for L in lags]
        best = int(np.argmax(np.abs(cc)))
        X = np.abs(np.fft.rfft(x * np.hanning(x.size)))
        Y = np.abs(np.fft.rfft(y * np.hanning(y.size)))
        fr = np.fft.rfftfreq(x.size, dt)
        top = lambda S: ", ".join(f"{fr[i]:.2f} Hz" for i in np.argsort(-S)[:3])
        print(f"{ax}: tau0/BW mean {tp.mean():+.3f} sd {tp.std():.3f}; F/BW mean {f.mean():+.3f} sd {f.std():.3f}; corr at lag 0 {cc[20]:+.3f}, "
              f"best lag {list(lags)[best] * dt * 1000:+.0f} ms corr {cc[best]:+.3f}; spectral peaks tau0 [{top(X)}] F [{top(Y)}]")
    q = z["q"][:, names.index("pelvis_tx")].astype(float)
    print(f"pelvis_tx sd {q.std():.3f} m, range {q.min():.3f}..{q.max():.3f}; pelvis_list sd {np.degrees(z['q'][:, names.index('pelvis_list')].std()):.2f} deg")


def cmd_window(a):
    """Frame-by-frame state in a time window: labels, masks, plates, feet, vertical balance."""
    r = analyse(a.subject, a.mode, a.trial, keep_series=True)
    S = r["series"]
    t = S["t"]
    raw = load_raw(a.subject, a.mode, a.trial, sensors=("markers",))
    mk = table(raw["markers"])
    fsr_l = S["fsr_l"]
    ys = {nm: marker_xyz(mk, t, nm)[:, 1] for nm in ("R_Heel", "R_Toe_Tip", "L_Heel", "L_Toe_Tip")}
    k0, k1 = np.searchsorted(t, a.t0), np.searchsorted(t, a.t1)
    con_at = {}
    for c in S["cons"]:
        for k in range(max(c["i0"], k0), min(c["i1"], k1)):
            con_at.setdefault(k, []).append(f"{c['plate']}:{c['foot']}")
    BW = r["mass"] * G0
    for k in range(k0, k1, a.step):
        pl = " ".join(f"{p}={F[k, 1]:.0f}" for p, (F, P) in S["fpd"].items() if F[k, 1] > 20)
        print(f"t {t[k]:.3f} {S['label'][k]:12s} valid {int(S['valid'][k])} known {int(S['known'][k])} stance {int(S['stance'][k])} "
              f"fsr_r {int(S['fsr_r'][k]) if S['fsr_r'] is not None else '-'} fsr_l {int(fsr_l[k]) if fsr_l is not None else '-'} | "
              f"kR {int(S['kR'][k])} kL {int(S['kL'][k])} unb {int(S['unb'][k])} r3 {S['r3'][k]:+.2f} res1 {S['res1'][k]:+.2f} BW "
              f"tau0_ty {S['tau0'][k, 4] / BW:.2f} | contacts {con_at.get(k, [])} | vy {pl} | "
              f"y RH {ys['R_Heel'][k]:.3f} RT {ys['R_Toe_Tip'][k]:.3f} LH {ys['L_Heel'][k]:.3f} LT {ys['L_Toe_Tip'][k]:.3f}")


def cmd_plate_extent(a):
    """COP envelope of each plate (vy > 200 N) over the given trials, and where the right heel/toe markers are
    during the requested windows relative to that envelope."""
    env = {}
    for stem in a.trials:
        raw = load_raw(a.subject, a.mode, stem, sensors=("fp",))
        fp = table(raw["fp"])
        for p in plate_list(fp):
            vy = fp[f"{p}_vy"].to_numpy(dtype=float)
            sel = vy > 200.0
            if sel.sum() < 50:
                continue
            P = np.column_stack([fp[f"{p}_p{c}"].to_numpy(dtype=float)[sel] for c in "xz"])
            e = env.setdefault(p, [np.inf, -np.inf, np.inf, -np.inf])
            lo, hi = np.percentile(P, 0.5, axis=0), np.percentile(P, 99.5, axis=0)
            e[0], e[1] = min(e[0], lo[0]), max(e[1], hi[0])
            e[2], e[3] = min(e[2], lo[1]), max(e[3], hi[1])
    for p, e in env.items():
        print(f"{p}: COP x {e[0]:.3f}..{e[1]:.3f}  z {e[2]:.3f}..{e[3]:.3f} m (0.5-99.5 pct, vy > 200 N)")
    for w in a.windows:
        stem, t0, t1 = w.split(":")
        t0, t1 = float(t0), float(t1)
        raw = load_raw(a.subject, a.mode, stem, sensors=("fp", "markers"))
        fp, mk = table(raw["fp"]), table(raw["markers"])
        t = mk["Header"].to_numpy(dtype=float)
        k = np.flatnonzero((t >= t0) & (t <= t1))
        fpd = fp_at(fp, t[k])
        print(f"-- {stem} {t0}-{t1}")
        for kk in k[:: max(1, k.size // 6)]:
            i = int(np.searchsorted(t[k], t[kk]))
            rh = marker_xyz(mk, t, "R_Heel")[kk]
            rt = marker_xyz(mk, t, "R_Toe_Tip")[kk]
            pl = [(p, F[i, 1], P[i]) for p, (F, P) in fpd.items() if F[i, 1] > 20]
            print(f"  t {t[kk]:.3f} R_Heel x {rh[0]:.3f} z {rh[2]:.3f} | R_Toe x {rt[0]:.3f} z {rt[2]:.3f} | "
                  + " ".join(f"{p} vy {f:.0f} COP x {c[0]:.3f} z {c[2]:.3f}" for p, f, c in pl))


def cmd_episodes(a):
    """A4 (i)-unbalanced runs and sub-threshold (>= 20 frames, |r3| > 0.15 BW) valid episodes of one subject-mode."""
    for ab, mode, stem in list_npz_trials(a.subject):
        if mode != a.mode:
            continue
        r = analyse(ab, mode, stem)
        for e in r["a3_runs_desc"]:
            if a.label is None or e[4] == a.label:
                print(f"{ab} {mode} {stem} A4i {e[0]:.2f}-{e[1]:.2f} s ({e[2]} fr, max {e[3]:.2f} BW, {e[4]}, {e[5]}, {e[6]})")
        for e in r["sub_episodes"]:
            if a.label is None or e[5] == a.label:
                print(f"{ab} {mode} {stem} sub {e[0]:.2f}-{e[1]:.2f} s ({e[2]} fr, max {e[3]:.2f} mean {e[4]:+.2f} BW, {e[5]}, {e[6]}, {e[7]})")


def cmd_a1diff(a):
    """Where does filt6(tau0 + B w_raw) differ most from the released id?  Plate readings around those frames."""
    r = analyse(a.subject, a.mode, a.trial, keep_series=True)
    S = r["series"]
    t, est, tid, valid = S["t"], S["est"], S["tau_id"], S["valid"]
    cmp_ = valid & np.isfinite(tid).all(axis=1)
    e = np.abs(est["A1_whole"] - tid)[:, a.joint]
    e[~cmp_] = 0
    order = np.argsort(-e)
    shown = []
    for k in order:
        if len(shown) >= a.n or e[k] == 0:
            break
        if any(abs(k - s) < 40 for s in shown):
            continue
        shown.append(k)
        print(f"t {t[k]:.3f} |A1-id| {e[k]:.1f} N m (A1 {est['A1_whole'][k, a.joint]:.1f}, id {tid[k, a.joint]:.1f}, target {est['B_target'][k, a.joint]:.1f}); "
              f"stance {int(S['stance'][k])}, label {S['label'][k]}")
        for kk in range(k - 30, k + 31, 6):
            if 0 <= kk < t.size:
                pl = " ".join(f"{p}[{S['sides'][p]}] vy {F[kk, 1]:7.1f} COP ({P[kk, 0]:.2f},{P[kk, 2]:.2f})"
                              for p, (F, P) in S["fpd"].items() if abs(F[kk, 1]) > 5 and S["sides"][p] == "r")
                print(f"     t {t[kk]:.3f} stance {int(S['stance'][kk])} w_raw Fy {S['w_raw'][kk, 1]:6.1f} | right-side plates: {pl}")

def cmd_render(a):
    """Rebuild the markdown from the pickled results of a previous `run` (no recomputation)."""
    import pickle
    with open(os.path.join(a.out, "k1_results.pkl"), "rb") as fh:
        d = pickle.load(fh)
    a.seed = d["seed"]
    changed = [k for k, v in d["npz_mtimes"].items() if abs(os.path.getmtime(os.path.join(NPZ_ROOT, k + ".npz")) - v) > 1e-6]
    if changed:
        print(f"WARNING: {len(changed)} npz files changed since the run, e.g. {changed[:3]}")
    md = build_markdown(d["res"], d["errs"], a, d["secs"])
    with open(a.md, "w") as fh:
        fh.write(md)
    print(f"wrote {a.md} from {len(d['res'])} pickled trial results")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render")
    p.add_argument("--md", default=MD_DEFAULT)
    p.add_argument("--out", default="/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/bd10f5e8-12ec-461b-bca9-3690b9a0c708/scratchpad/k1v3")
    p = sub.add_parser("probe")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trial")
    p = sub.add_parser("leak")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trial")
    p.add_argument("--max", type=int, default=8)
    p.add_argument("--fmin", type=float, default=0.0)
    p = sub.add_parser("cop")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trials", nargs="+")
    p = sub.add_parser("lag")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trials", nargs="+")
    p = sub.add_parser("run")
    p.add_argument("--subjects", nargs="+", default=["AB06", "AB09", "AB10"])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--nsample", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261020)
    p.add_argument("--md", default=MD_DEFAULT)
    p.add_argument("--out", default="/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/bd10f5e8-12ec-461b-bca9-3690b9a0c708/scratchpad/k1v3")
    p = sub.add_parser("shear")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trial")
    p = sub.add_parser("mlcheck")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trial")
    p = sub.add_parser("window")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trial")
    p.add_argument("t0", type=float)
    p.add_argument("t1", type=float)
    p.add_argument("--step", type=int, default=5)
    p = sub.add_parser("extent")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("--trials", nargs="+", required=True)
    p.add_argument("--windows", nargs="*", default=[])
    p = sub.add_parser("episodes")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("--label", default=None)
    p = sub.add_parser("a1diff")
    p.add_argument("subject")
    p.add_argument("mode")
    p.add_argument("trial")
    p.add_argument("--joint", type=int, default=1)
    p.add_argument("--n", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "render":
        return cmd_render(a)
    if a.cmd == "a1diff":
        return cmd_a1diff(a)
    if a.cmd == "episodes":
        return cmd_episodes(a)
    if a.cmd == "extent":
        return cmd_plate_extent(a)
    if a.cmd == "window":
        return cmd_window(a)
    if a.cmd == "mlcheck":
        return cmd_mlcheck(a)
    if a.cmd == "shear":
        return cmd_shear(a)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "lag":
        return cmd_lag(a)
    if a.cmd == "cop":
        return cmd_cop(a)
    if a.cmd == "probe":
        return cmd_probe(a)
    if a.cmd == "leak":
        return cmd_leak(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
