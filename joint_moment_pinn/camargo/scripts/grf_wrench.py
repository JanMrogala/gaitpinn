#!/usr/bin/env python3
"""Right-foot ground-reaction wrench, plate contacts and the valid-frame mask.

Implements PRE_SPEC.md Amendment A1 items 3 (measured wrench) and 4 (valid-frame mask) with
Amendment A2 items 1 (gap tolerance, as worded) and 2 (w filter) for the Camargo et al. 2021 data
(fp at 1000 Hz, everything else at 200 Hz on one Header clock), plus the whole-body vertical
force-balance check proposed on 2026-10-20 as a further amendment (drafted as 'A3' in the fix
rounds; PRE_SPEC.md's A3, appended 20:25, covers the LUMI run plan, so this one is A4 when
appended; not yet in PRE_SPEC.md) (right_wrench(demand_y=...)): a right
foot partly off its plate (level-ground turn2 on FP5 in AB06/AB09/AB10; the FP1 landing after the
18 deg ramp in AB13) passes A1 4(a) as written, because the plate contact is then taken as the
foot's whole ground contact.  A4 has two parts: (i) force_balance makes frames unknown where the
plates cannot carry the body (round 1); (ii) partial_contacts makes a whole right plate contact
unknown when it shows a sustained deficit in provable right single support (round 2: the foot
stays planted partly off the plate for the whole contact, not only where (i) fires).

Clock.  The plate signals are first sampled at the 200 Hz ik times (np.interp; the ik times lie
on fp samples, so this picks samples) and contacts are detected on that grid.  Reasons: (1) the
wrench is consumed at the ik frames, and OpenSim's ID evaluates each ExternalForce at the
coordinate times through an interpolating spline of the fp samples (ExternalForce.cpp:284,
GCVSpline(3, ...) with zero error variance), i.e. at exactly these samples; (2) the marker foot
positions are 200 Hz and correlateForcePlates.m:31 also interpolates fp onto the marker clock;
(3) the frames of a contact are then exactly the frames with a non-zero wrench.
A contact therefore spans >= 10 consecutive frames with vy > 20 N (10 x 5 ms = 50 ms).

Conventions.  Lab/ground frame, y up; fp forces in N (+y = upward force on the foot), COP in m;
markers in mm (converted to m).  w = [Fx, Fy, Fz, Mx, My, Mz] in ground, F acting at p_ref
(calcn_r origin), M = (cop - p_ref) x F summed over the right-assigned contacts (no free
moment; fp moment columns unused), via physics_layer.wrench_at_ref.  Below 20 N (outside a
contact) the plate force is set to 0: the COP is undefined there.  The wrench therefore steps
from 0 to the first sample above 20 N at contact onset (AB06+AB09 right contacts: median 43 N,
95th percentile 178 N) and from the last one to 0 at the end (median 29 N, 95th pct 62 N).  This
also drops sub-20 N and negative belt-plate readings that the authors' ID applied to the foot
(treadmill swing RMS ~4 N; down to -154 N just after toe-off in AB06 fast level-ground trials).

Public API: plate_names, plate_contacts, authors_plate_sides, foot_on_ground_markers,
right_wrench, filter_known_segments, force_balance, left_airborne, partial_contacts, valid_mask.
"""
from __future__ import annotations

import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:  # the physics layer's own wrench transfer and coordinate filter (OpenSim's Signal.cpp)
    from physics_layer import wrench_at_ref, opensim_pad, opensim_lowpass_iir  # noqa: E402
    PHYSICS_LAYER_IMPORTED = True
except Exception:  # pragma: no cover - fallback with the same definitions
    PHYSICS_LAYER_IMPORTED = False

    def wrench_at_ref(F, cop, m_free, p_ref):
        F, cop, m_free, p_ref = np.broadcast_arrays(*(np.asarray(v, dtype=float)
                                                      for v in (F, cop, m_free, p_ref)))
        return np.concatenate([F, m_free + np.cross(cop - p_ref, F)], axis=-1)

    def opensim_pad(x, npad):
        x = np.asarray(x, dtype=float)
        if npad <= 0:
            return x.copy()
        return np.concatenate([2.0 * x[0] - x[npad:0:-1], x, 2.0 * x[-1] - x[-2:-npad - 2:-1]], 0)

    def opensim_lowpass_iir(x, dt, fc):
        from scipy.signal import butter, lfilter
        b, a = butter(3, 2.0 * fc * dt)

        def one(v):
            y = np.empty_like(v)
            y[:3] = v[:3]
            x0, x1, x2 = v[0], v[1], v[2]
            zi = np.stack([b[1] * x2 - a[1] * x2 + b[2] * x1 - a[2] * x1 + b[3] * x0 - a[3] * x0,
                           b[2] * x2 - a[2] * x2 + b[3] * x1 - a[3] * x1, b[3] * x2 - a[3] * x2])
            y[3:], _ = lfilter(b, a, v[3:], axis=0, zi=zi)
            return y
        x = np.asarray(x, dtype=float)
        return one(one(x)[::-1])[::-1].copy()

__all__ = ["plate_names", "plate_contacts", "authors_plate_sides", "foot_on_ground_markers",
           "right_wrench", "filter_known_segments", "force_balance", "left_airborne",
           "partial_contacts", "valid_mask", "foot_midpoints", "plates_at"]

VY_CONTACT_N = 20.0      # A1 item 3: contact = vy > 20 N ...
MIN_CONTACT_S = 0.050    # ... lasting >= 50 ms
FOOT_FRACTION = 0.90     # A1 item 3: nearer foot in >= 90 % of the contact's samples
AUTHORS_VY_N = 100.0     # correlateForcePlates.m:60 threshold = 100
TREADMILL_PLATES = {"Treadmill_R", "Treadmill_L"}
# proposed A4 (vertical force balance), thresholds in body weights (model mass x |g|)
BALANCE_ABS_BW = 0.25    # |residual| > 0.25 BW ...
BALANCE_ABS_MIN = 10     # ... for >= 10 frames (both feet's loads known)
BALANCE_SS_BW = 0.20     # residual > 0.20 BW ...
BALANCE_SS_MIN = 20      # ... for >= 20 frames in right single support
BALANCE_MIN_SEG = 21     # shortest both-feet-known segment that is filtered and checked
# proposed A4 part (ii), whole-contact rule (round 2)
PARTIAL_BW = 0.15        # right single-support deficit > 0.15 BW (ramp, stair, treadmill) ...
PARTIAL_BW_LEVELGROUND = 0.05   # ... > 0.05 BW on level ground (PRE_SPEC A5; convert_trial passes it) ...
PARTIAL_MIN = 20         # ... for >= 20 consecutive frames -> the whole right plate contact is unknown
AIR_L_HEIGHT_M = 0.03    # left foot provably airborne: heel (treadmill: heel and toe) > 3 cm above
AIR_L_WINDOW_S = 1.0     #   its lowest height within +-1 s ...
AIR_L_MARGIN = 10        #   ... and >= 10 frames from every frame where that does not hold


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------
def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and (right-open) end indices of the True runs of a 1-D bool array."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _long_runs(mask: np.ndarray, nmin: int) -> np.ndarray:
    """True on the True runs of mask that last >= nmin frames."""
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(mask.size, dtype=bool)
    for a, b in zip(*_runs(mask)):
        if b - a >= nmin:
            out[a:b] = True
    return out


def _tolerated_gaps(gap: np.ndarray, on_plate: np.ndarray, gap_tol: int) -> np.ndarray:
    """A2.1 as worded: True on every run of gap frames that lasts at most gap_tol frames and lies
    next to a plate contact of that foot (the frame just before or just after the run is in
    on_plate).  gap_tol <= 0: nothing is tolerated (A1 as first written)."""
    gap = np.asarray(gap, dtype=bool)
    on_plate = np.asarray(on_plate, dtype=bool)
    n = gap.size
    out = np.zeros(n, dtype=bool)
    if gap_tol <= 0:
        return out
    for a, b in zip(*_runs(gap)):
        if b - a <= gap_tol and ((a > 0 and on_plate[a - 1]) or (b < n and on_plate[b])):
            out[a:b] = True
    return out


def _frame_dt(t: np.ndarray) -> float:
    return float(np.median(np.diff(t)))


def _near(mask: np.ndarray, m: int) -> np.ndarray:
    """True where a True frame of mask lies within |i - j| < m frames (m <= 1: mask itself)."""
    mask = np.asarray(mask, dtype=bool)
    if m <= 1:
        return mask.copy()
    n = mask.size
    c = np.concatenate([[0], np.cumsum(mask)])
    lo = np.clip(np.arange(n) - (m - 1), 0, n)
    hi = np.clip(np.arange(n) + m, 0, n)
    return (c[hi] - c[lo]) > 0


def plate_names(fp: pd.DataFrame) -> list[str]:
    """Devices in an fp table, in column order (<plate>_vx ...)."""
    return [c[:-3] for c in fp.columns if c.endswith("_vx")]


def plates_at(fp: pd.DataFrame, t200: np.ndarray, plates=None) -> dict:
    """{plate: (F (n,3) [N], COP (n,3) [m])} sampled at the 200 Hz times (np.interp)."""
    tf = fp["Header"].to_numpy(dtype=float)
    t200 = np.asarray(t200, dtype=float)
    out = {}
    for p in (plates or plate_names(fp)):
        F = np.column_stack([np.interp(t200, tf, fp[f"{p}_v{a}"].to_numpy(dtype=float)) for a in "xyz"])
        P = np.column_stack([np.interp(t200, tf, fp[f"{p}_p{a}"].to_numpy(dtype=float)) for a in "xyz"])
        out[p] = (F, P)
    return out


def _markers_on(markers: pd.DataFrame, t200: np.ndarray, cols: list[str]) -> np.ndarray:
    """Marker columns at the 200 Hz frames (direct when the clocks agree, else np.interp)."""
    tm = markers["Header"].to_numpy(dtype=float)
    X = markers[cols].to_numpy(dtype=float)
    t200 = np.asarray(t200, dtype=float)
    if tm.shape == t200.shape and np.max(np.abs(tm - t200)) < 1e-6:
        return X
    return np.column_stack([np.interp(t200, tm, X[:, j]) for j in range(X.shape[1])])


def foot_midpoints(markers: pd.DataFrame, t200: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Heel-toe midpoints (R, L) in m: mean(<S>_Heel, <S>_Toe_Tip) / 1000, as
    correlateForcePlates.m:45-55."""
    out = []
    for s in "RL":
        X = _markers_on(markers, t200, [f"{s}_Heel_{a}" for a in "xyz"] + [f"{s}_Toe_Tip_{a}" for a in "xyz"])
        out.append((X[:, 0:3] + X[:, 3:6]) / 2000.0)
    return out[0], out[1]


# --------------------------------------------------------------------------------------------
# A1 item 3: plate contacts and their foot
# --------------------------------------------------------------------------------------------
def plate_contacts(fp: pd.DataFrame, markers: pd.DataFrame, t200: np.ndarray,
                   vy_min: float = VY_CONTACT_N, min_dur: float = MIN_CONTACT_S,
                   fraction: float = FOOT_FRACTION, fpd: dict | None = None) -> list[dict]:
    """Plate contacts on the 200 Hz grid, sorted by onset.

    Contact = run of >= ceil(min_dur/dt) frames with vy > vy_min.  foot = 'r' ('l') if the right
    (left) heel-toe midpoint is strictly nearer (3-D distance) to the COP in >= fraction of the
    contact's frames, else 'mixed'.  Frames with a NaN foot marker count for neither foot.
    Each contact: plate, i0, i1 (right-open frame indices), t0, t1 (first/last frame time),
    foot, frac_right, frac_left, peak_vy [N], n_marker_nan (frames without both midpoints).
    """
    t200 = np.asarray(t200, dtype=float)
    nmin = int(np.ceil(min_dur / _frame_dt(t200) - 1e-6))
    mid_r, mid_l = foot_midpoints(markers, t200)
    fpd = fpd if fpd is not None else plates_at(fp, t200)
    out = []
    for p, (F, P) in fpd.items():
        s, e = _runs(F[:, 1] > vy_min)
        keep = (e - s) >= nmin
        s, e = s[keep], e[keep]
        if s.size == 0:
            continue
        dR = np.linalg.norm(P - mid_r, axis=1)
        dL = np.linalg.norm(P - mid_l, axis=1)
        with np.errstate(invalid="ignore"):
            nearR = dR < dL
            nearL = dL < dR
        bad = ~(np.isfinite(dR) & np.isfinite(dL))
        cR = np.concatenate([[0], np.cumsum(nearR)])
        cL = np.concatenate([[0], np.cumsum(nearL)])
        cB = np.concatenate([[0], np.cumsum(bad)])
        n = e - s
        fr = (cR[e] - cR[s]) / n
        fl = (cL[e] - cL[s]) / n
        nb = cB[e] - cB[s]
        pk = np.array([F[a:b, 1].max() for a, b in zip(s, e)])
        for a, b, r_, l_, nb_, pv in zip(s, e, fr, fl, nb, pk):
            foot = "r" if r_ >= fraction else ("l" if l_ >= fraction else "mixed")
            out.append(dict(plate=p, i0=int(a), i1=int(b), t0=float(t200[a]), t1=float(t200[b - 1]),
                            foot=foot, frac_right=float(r_), frac_left=float(l_),
                            peak_vy=float(pv), n_marker_nan=int(nb_)))
    out.sort(key=lambda c: (c["i0"], c["plate"]))
    return out


def authors_plate_sides(fp: pd.DataFrame, markers: pd.DataFrame, t200: np.ndarray,
                        threshold: float = AUTHORS_VY_N, fpd: dict | None = None) -> dict:
    """Once-per-trial plate->foot rule of correlateForcePlates.m (for comparison only).

    fp on the marker clock (:31); foot point mean(Heel, Toe_Tip)/1000 (:45-55); pressed = _vy >
    100 N (:60-62); leftAmount = mean(dist_left < dist_right) over pressed samples (:76-83, a
    NaN distance counts as 'not left'); 'l' if leftAmount > 0.5 (:88-90), else the default 'r'
    (:73), also for a plate that is never pressed.  Returns {plate: 'r'|'l'}.
    """
    mid_r, mid_l = foot_midpoints(markers, t200)
    fpd = fpd if fpd is not None else plates_at(fp, t200)
    sides = {}
    for p, (F, P) in fpd.items():
        pressed = F[:, 1] > threshold
        with np.errstate(invalid="ignore"):
            left = np.linalg.norm(P - mid_l, axis=1) < np.linalg.norm(P - mid_r, axis=1)
        sides[p] = "l" if (pressed.any() and left[pressed].mean() > 0.5) else "r"
    return sides


# --------------------------------------------------------------------------------------------
# simulatedFSRFromTRC.m / getStrikes.m (marker rule for "foot on the ground")
# --------------------------------------------------------------------------------------------
def _movmedian(x: np.ndarray, k: int) -> np.ndarray:
    """MATLAB smoothdata(x, 'movmedian', k): window [i - floor(k/2), i + k - 1 - floor(k/2)]
    (for even k centred on the current and previous element), shrunk at the ends, NaN omitted
    (smoothdata's default 'omitnan'); the median of an even count is the mean of the middle two."""
    x = np.asarray(x, dtype=float)
    after = k - 1 - k // 2
    xe = np.concatenate([x, np.full(after, np.nan)])
    m = pd.Series(xe).rolling(window=k, min_periods=1).median().to_numpy()
    return m[after:]


def _matlab_local_maxima(y: np.ndarray) -> np.ndarray:
    """findpeaks.m findLocalMaxima: NaN-bookended, first sample of a plateau, no end points."""
    yt = np.concatenate([[np.nan], y, [np.nan]])
    it = np.arange(yt.size)
    fin = ~np.isnan(yt)
    neq = (yt[:-1] != yt[1:]) & (fin[:-1] | fin[1:])
    it = it[np.concatenate([[0], 1 + np.flatnonzero(neq)])]
    with np.errstate(invalid="ignore"):
        s = np.sign(np.diff(yt[it]))
        imax = 1 + np.flatnonzero(np.diff(s) < 0)
    return it[imax] - 1


def _matlab_findpeaks(y: np.ndarray, min_prominence: float, min_distance: int) -> np.ndarray:
    """MATLAB findpeaks(y, 'MinPeakProminence', p, 'MinPeakDistance', d) peak indices (0-based):
    local maxima -> prominence >= p (prominence as scipy.signal.peak_prominences, NaN acting as
    a border) -> MATLAB's distance rule (largest first, delete peaks with |dloc| <= d)."""
    pk = _matlab_local_maxima(y)
    if pk.size == 0:
        return pk
    prom = _prominences(y, pk)
    pk = pk[prom >= min_prominence]
    if pk.size == 0 or min_distance <= 0:
        return pk
    order = np.argsort(-y[pk], kind="stable")
    locs = pk[order]
    delete = np.zeros(pk.size, dtype=bool)
    for i in range(pk.size):
        if not delete[i]:
            delete |= (locs >= locs[i] - min_distance) & (locs <= locs[i] + min_distance)
            delete[i] = False
    return pk[np.sort(order[~delete])]


def _prominences(y: np.ndarray, pk: np.ndarray) -> np.ndarray:
    """Peak prominence with NaN treated as a signal border (MATLAB getPeakBase 'border seen')."""
    from scipy.signal import peak_prominences
    y = np.asarray(y, dtype=float)
    if not np.isnan(y).any():
        return peak_prominences(y, pk)[0]
    prom = np.empty(pk.size)
    s, e = _runs(~np.isnan(y))
    for a, b in zip(s, e):
        sel = (pk >= a) & (pk < b)
        if sel.any():
            prom[sel] = peak_prominences(y[a:b], pk[sel] - a)[0]
    return prom


def _get_strikes(xyz: np.ndarray, v_thresh_swing: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """getStrikes.m (0-based indices).  :29-31 gradient(smoothdata(., 'movmedian', 50)) per axis;
    :33-35 |v|, smoothdata movmedian 100, divided by its maximum; :37-38 findpeaks(v,
    'MinPeakProminence', 0.1, 'MinPeakDistance', min(25, n-2)) = mid-swing peaks; :45-73 for
    each interval between consecutive peaks (first: trial start..first peak, last: last
    peak..trial end): off = last sample below min + 0.1 (peak_after - min), strike = first
    sample below min + 0.1 (peak_before - min), min over the interval."""
    v = np.column_stack([np.gradient(_movmedian(xyz[:, j], 50)) for j in range(3)])
    vt = _movmedian(np.sqrt(np.sum(v * v, axis=1)), 100)
    mx = np.nanmax(np.abs(vt)) if np.isfinite(vt).any() else np.nan
    vt = vt / mx
    n = vt.size
    mid = _matlab_findpeaks(vt, v_thresh_swing, min(25, n - 2))
    strikes, offs = [], []
    L = mid.size
    for s in range(L + 1):
        beg = 0 if s == 0 else int(mid[s - 1])
        fin = n - 1 if s == L else int(mid[s])
        vtemp = vt[beg:fin + 1]
        if not np.isfinite(vtemp).any():       # MATLAB would error (temp(end) of empty)
            continue
        mn = np.nanmin(vtemp)
        if s < L:                              # getOff: high = midPk(swingInd)
            high = vt[mid[s]]
            idx = np.flatnonzero(vtemp < 0.1 * (high - mn) + mn)
            offs.append(beg + int(idx[-1]))
        if s > 0:                              # getStrike: high = midPk(swingInd - 1)
            high = vt[mid[s - 1]]
            idx = np.flatnonzero(vtemp < 0.1 * (high - mn) + mn)
            strikes.append(beg + int(idx[0]))
    return np.array(strikes, dtype=int), np.array(offs, dtype=int)


def _decide_heel_toe(hs, ho, ts, to):
    """simulatedFSRFromTRC.m:49-92 decideHeelToe."""
    all_strikes = np.sort(np.concatenate([hs, ts]))
    all_offs = np.sort(np.concatenate([ho, to]))
    if all_strikes.size == 0 or all_offs.size == 0:   # MATLAB would error here (:77, :90)
        return all_strikes, all_offs
    offs = [all_offs[all_offs < st][-1] for st in all_strikes if np.any(all_offs < st)]
    offs = np.unique(np.array(offs + [all_offs[-1]], dtype=int))
    strikes = [all_strikes[all_strikes > of][0] for of in offs if np.any(all_strikes > of)]
    strikes = np.unique(np.array([all_strikes[0]] + strikes, dtype=int))
    return strikes, offs


def _fsr_vector(hs, ho, n):
    """simulatedFSRFromTRC.m:94-108 generateFSRvector, 0-based inclusive index ranges."""
    fsr = np.zeros(n, dtype=bool)
    if hs.size == 0 and ho.size == 0:
        return None
    if ho.size and (hs.size == 0 or ho[0] < hs[0]):    # starts standing (:96-98)
        fsr[:ho[0] + 1] = True
    for o in ho:                                        # (:99-104)
        prev = hs[hs < o]
        if prev.size:
            fsr[prev[-1]:o + 1] = True
    if hs.size and (ho.size == 0 or hs[-1] > ho[-1]):   # ends standing (:105-107)
        fsr[hs[-1]:] = True
    return fsr


def foot_on_ground_markers(markers: pd.DataFrame, t200: np.ndarray, side: str,
                           threshold: float = 0.1) -> np.ndarray:
    """simulatedFSRFromTRC.m: True where the heel or toe marker says the foot is on the ground.

    Heel and toe (R_/L_Heel, R_/L_Toe_Tip, :16-17) each give strikes/offs by getStrikes.m;
    decideHeelToe merges them (stance from the first strike to the last off of either marker,
    :65-91); generateFSRvector fills strike..off (:94-108).  Returns bool (n,) on t200.
    A marker with no detectable swing (MATLAB would error) makes the whole trial 'on the ground'.
    """
    S = {"r": "R", "l": "L"}[side.lower()]
    t200 = np.asarray(t200, dtype=float)
    heel = _markers_on(markers, t200, [f"{S}_Heel_{a}" for a in "xyz"])
    toe = _markers_on(markers, t200, [f"{S}_Toe_Tip_{a}" for a in "xyz"])
    hs, ho = _get_strikes(heel, threshold)
    ts, to = _get_strikes(toe, threshold)
    strikes, offs = _decide_heel_toe(hs, ho, ts, to)
    fsr = _fsr_vector(strikes, offs, t200.size)
    if fsr is None:
        return np.ones(t200.size, dtype=bool)
    return fsr


# --------------------------------------------------------------------------------------------
# A1 item 5 helper: 6 Hz filter of the wrench per known segment
# --------------------------------------------------------------------------------------------
def filter_known_segments(w: np.ndarray, known: np.ndarray, dt: float, fc: float = 6.0,
                          design: str = "opensim", min_len: int = 51):
    """Low-pass each contiguous known segment of w separately.

    design='opensim' (default; A1 item 5 "the same zero-lag Butterworth as the coordinates"):
      exactly the InverseDynamicsTool coordinate chain applied to the segment: Signal::Pad by
      len//2 point-reflected samples (Storage::pad(getSize()/2)), Signal::LowpassIIR = 3rd-order
      Butterworth (bilinear, prewarped, no corner correction) forward then backward (zero lag,
      order 6, -6 dB at fc), via physics_layer.opensim_pad / opensim_lowpass_iir.
    design='vicon': Vicon.Filter (Filter.m:31-32,52, used for the authors' id post-filter):
      butter(2, k*2*fc*dt), k = (sqrt(2)-1)^-0.25, filtfilt (4th order, -3 dB at fc).
    Segments shorter than min_len frames are not filtered (NaN; default 51 = 2*25+1, the
    shortest segment that can hold a frame valid under A1 item 4(b)).
    Returns w_filt (n, k) with NaN outside filtered segments and the bool mask of filtered frames.
    """
    w = np.asarray(w, dtype=float)
    known = np.asarray(known, dtype=bool)
    out = np.full(w.shape, np.nan)
    done = np.zeros(known.size, dtype=bool)
    if design == "vicon":
        from scipy.signal import butter, filtfilt
        kc = (np.sqrt(2.0) - 1.0) ** -0.25
        bv, av = butter(2, kc * 2.0 * fc * dt)
    elif design != "opensim":
        raise ValueError("design must be 'opensim' or 'vicon'")
    s, e = _runs(known)
    for a, b in zip(s, e):
        L = b - a
        if L < max(min_len, 8):
            continue
        seg = w[a:b]
        if design == "opensim":
            npad = L // 2
            y = opensim_lowpass_iir(opensim_pad(seg, npad), dt, fc)[npad:npad + L]
        else:
            y = filtfilt(bv, av, seg, axis=0, padlen=6)
        out[a:b] = y
        done[a:b] = True
    return out, done


# --------------------------------------------------------------------------------------------
# proposed A4: whole-body vertical force balance
# --------------------------------------------------------------------------------------------
def force_balance(demand_y: np.ndarray, fy_total: np.ndarray, both: np.ndarray,
                  single_r: np.ndarray, dt: float, body_weight: float, fc: float = 6.0,
                  design: str = "vicon", abs_bw: float = BALANCE_ABS_BW,
                  abs_min: int = BALANCE_ABS_MIN, ss_bw: float = BALANCE_SS_BW,
                  ss_min: int = BALANCE_SS_MIN, min_seg: int = BALANCE_MIN_SEG):
    """Frames whose measured vertical ground force cannot carry the body (proposed A4).

    demand_y (n,) [N]: tau0[:, pelvis_ty] of the physics layer = the vertical force the whole body
      needs (gravity + vertical momentum change), computed without external load.
    fy_total (n,) [N]: vertical force of all plate contacts assigned to either foot.
    both (n,): frames whose loads are known for both feet; single_r (n,): right single support
      (right foot on a right-assigned contact, left foot airborne and on no plate).
    resid = (demand_y - filt(fy_total)) / body_weight, filt = filter_known_segments(design, fc)
      per contiguous 'both' segment of >= min_seg frames (NaN elsewhere).
    unbalanced = runs of >= abs_min frames with |resid| > abs_bw, plus runs of >= ss_min frames
      with resid > ss_bw within single_r.  With design 'vicon' (default) filt is filt6 of A1.6.
    Returns (unbalanced bool (n,), resid float (n,) in body weights).
    """
    demand_y = np.asarray(demand_y, dtype=float)
    both = np.asarray(both, dtype=bool)
    single_r = np.asarray(single_r, dtype=bool) & both
    ff, _ = filter_known_segments(np.asarray(fy_total, dtype=float)[:, None], both, dt, fc, design,
                                  min_len=min_seg)
    resid = (demand_y - ff[:, 0]) / float(body_weight)
    fin = np.isfinite(resid)
    with np.errstate(invalid="ignore"):
        cand_abs = fin & (np.abs(resid) > abs_bw)
        cand_ss = fin & single_r & (resid > ss_bw)
    return _long_runs(cand_abs, abs_min) | _long_runs(cand_ss, ss_min), resid


def left_airborne(markers: pd.DataFrame, t200: np.ndarray, fsr_l: np.ndarray | None,
                  on_plate_l: np.ndarray, mixed: np.ndarray, treadmill: bool = False,
                  height_m: float = AIR_L_HEIGHT_M, window_s: float = AIR_L_WINDOW_S,
                  margin: int = AIR_L_MARGIN) -> np.ndarray:
    """Left foot provably airborne (proposed A4 part (ii), right single support).

    Overground: the marker rule puts the left foot in the air (~fsr_l), it is inside no left-assigned
    and no mixed plate contact, and the left heel marker (L_Heel, y) is more than height_m above
    its lowest height within +-window_s (a centred running minimum, NaN samples ignored).
    Treadmill (fsr_l None): inside no left-assigned and no mixed contact, and both the left heel and
    the left toe marker (L_Toe_Tip) more than height_m above their running minima.
    Frames within margin - 1 frames of a frame that fails this are excluded too (>= margin frames
    from any left ground contact).  A NaN marker height does not count as 'low'.  Returns bool (n,).
    """
    from scipy.ndimage import minimum_filter1d
    t = np.asarray(t200, dtype=float)
    win = 2 * int(round(window_s / _frame_dt(t))) + 1

    def low(name):
        y = _markers_on(markers, t, [f"{name}_y"])[:, 0] / 1000.0
        mn = minimum_filter1d(np.where(np.isfinite(y), y, np.inf), size=win, mode="nearest")
        with np.errstate(invalid="ignore"):
            return (y - mn) < height_m

    on_plate_l = np.asarray(on_plate_l, dtype=bool)
    mixed = np.asarray(mixed, dtype=bool)
    if treadmill or fsr_l is None:
        air = ~on_plate_l & ~mixed & ~(low("L_Heel") | low("L_Toe_Tip"))
    else:
        air = ~np.asarray(fsr_l, dtype=bool) & ~on_plate_l & ~mixed & ~low("L_Heel")
    return air & ~_near(~air, margin)


def partial_contacts(demand_y: np.ndarray, fy_right: np.ndarray, known_r: np.ndarray,
                     on_plate_r: np.ndarray, air_l: np.ndarray, dt: float, body_weight: float,
                     fc: float = 6.0, thr_bw: float = PARTIAL_BW, nmin: int = PARTIAL_MIN,
                     design: str = "vicon"):
    """Right plate contacts with a sustained deficit in right single support (proposed A4 (ii)).

    demand_y (n,) [N]: tau0[:, pelvis_ty] (whole-body vertical force demand, no external load).
    fy_right (n,) [N]: vertical force of the right-assigned contacts (w_raw[:, 1]).
    known_r (n,): right-foot wrench known by A1 4(a) + A2.1 (before the balance check and A2.2).
    on_plate_r (n,): frames inside a right-assigned contact; air_l (n,): left_airborne().
    resid = (demand_y - filt(fy_right)) / body_weight, filt = filter_known_segments(design, fc)
      per contiguous known_r segment of >= nmin frames (NaN elsewhere); design 'vicon' = filt6.
    sustained = runs of >= nmin consecutive frames with resid > thr_bw inside on_plate_r & air_l
      (all body weight must then pass through the right plate(s); a sustained positive residual
      is right-foot load that no plate measured).
    partial = every run of on_plate_r (one right plate contact, or right contacts on several plates
      that touch or overlap) containing a sustained frame, as a whole.
    Returns (partial bool (n,), resid float (n,) in body weights, sustained bool (n,)).
    """
    on_plate_r = np.asarray(on_plate_r, dtype=bool)
    air_l = np.asarray(air_l, dtype=bool)
    ff, _ = filter_known_segments(np.asarray(fy_right, dtype=float)[:, None],
                                  np.asarray(known_r, dtype=bool), dt, fc, design, min_len=nmin)
    resid = (np.asarray(demand_y, dtype=float) - ff[:, 0]) / float(body_weight)
    with np.errstate(invalid="ignore"):
        cand = on_plate_r & air_l & np.isfinite(resid) & (resid > thr_bw)
    sustained = _long_runs(cand, nmin)
    partial = np.zeros(on_plate_r.size, dtype=bool)
    for a, b in zip(*_runs(on_plate_r)):
        if sustained[a:b].any():
            partial[a:b] = True
    return partial, resid, sustained


# --------------------------------------------------------------------------------------------
# A1 items 3 + 4(a), A2.1, proposed A4: right-foot wrench and its known mask
# --------------------------------------------------------------------------------------------
def right_wrench(fp: pd.DataFrame, markers: pd.DataFrame, ik_t200: np.ndarray, p_ref: np.ndarray,
                 mode: str | None = None, fc: float = 6.0, filter_design: str = "opensim",
                 margin: int = 25, gap_tol: int = 25, contacts: list | None = None,
                 demand_y: np.ndarray | None = None, body_weight: float | None = None,
                 balance_design: str = "vicon", partial_bw: float | None = PARTIAL_BW) -> dict:
    """Right-foot external wrench at p_ref and the 'known' mask (A1 4(a), A2.1, proposed A4).

    ik_t200 (n,) ik times; p_ref (n, 3) calcn_r origin in ground [m] (physics_layer p_ref).
    mode: 'treadmill' or an overground mode; None infers treadmill from the plate set.
    gap_tol (frames; default 25 = A2.1, 0 = A1 as first written): A2.1 as worded -- a run of at
      most gap_tol frames in which the marker rule puts the right foot on the ground, no
      right-assigned contact is loaded and no mixed contact is present, lying next to a
      right-assigned contact (the frame just before or just after the run is inside one, e.g.
      marker stance starting before the plate reaches 20 N, or a short unloading between two
      contacts on one plate), counts as known with zero wrench.  Mirrors the authors'
      shortGapThresh (RemoveInvalidRegions.m:7,37-40).
    demand_y (n,) [N] and body_weight [N] (optional; proposed A4): demand_y = tau0[:, pelvis_ty]
      of the physics layer, body_weight = model mass x |g|.  With them, frames where the plates
      cannot carry the body become unknown (force_balance):
        left foot known = ~mixed & (~fsr_l | on_plate_l | tolerated left gap) (A1 4(a) with A2.1
                          applied to the left foot; treadmill: ~mixed);
        both            = known_a2 & left foot known;
        single support  = on_plate_r & left foot airborne by the marker rule and on no plate
                          (treadmill: on no plate);
        resid           = (demand_y - filt6(Fy_R + Fy_L)) / body_weight per 'both' segment
                          (balance_design 'vicon' = the authors' 6 Hz output filter of A1.6);
        unbalanced      = >= 10 frames with |resid| > 0.25, or >= 20 frames of single support
                          with resid > 0.20;
        partial         = (A4 part (ii); partial_bw > 0, default 0.15 = PARTIAL_BW; convert_trial.py
                          passes PARTIAL_BW_LEVELGROUND = 0.05 for level ground, A5) whole right plate contacts
                          (runs of on_plate_r) with >= 20 consecutive frames of
                          (demand_y - filt6(Fy_R per known_a2 segment)) / body_weight > partial_bw
                          while the left foot is provably airborne (left_airborne: marker rule,
                          on no plate, heel > 3 cm above its local minimum, >= 10 frames from
                          any left ground contact; treadmill: heel and toe heights);
        known           = known_a2 & ~unbalanced & ~partial (valid_mask's 25-frame margin then
                          applies).
      resid > 0: vertical load that no plate measured (a foot partly off its plate or on the
      floor); resid < 0: plates measure more than the body needs (kinematic glitch, a load of
      the other foot).  Without demand_y nothing is checked (unbalanced and partial all False);
      partial_bw None or <= 0 switches part (ii) off.
    Returns dict:
      w_raw (n,6)   sum over right-assigned contacts of wrench_at_ref(F, COP, 0, p_ref);
                    0 where no right-assigned contact is loaded (finite everywhere; trust only
                    where known).
      on_plate_r    frame inside a right-assigned contact.
      on_plate_l    frame inside a left-assigned contact; F_L (n,3) their summed plate force.
      mixed         frame inside a 'mixed' contact (wrench unknown for both legs).
      fsr_r         marker rule (foot_on_ground_markers) or None on the treadmill; fsr_l likewise
                    for the left foot (None also without the balance check).
      stance_r      right foot on the ground: on_plate_r | fsr_r (the plate decides where a
                    right-assigned plate is loaded, the marker rule elsewhere); treadmill:
                    on_plate_r (the belts cover the whole ground).
      gap           frames with fsr_r & ~on_plate_r & ~mixed (marker says ground, no right plate).
      tolerated     gap frames made known by A2.1 (gap_tol).
      known_a2      A1 4(a) with A2.1: ~mixed & (~fsr_r | on_plate_r | tolerated); treadmill:
                    ~mixed (every frame, unless both feet share a belt).
      known_l       left-foot load known (None without the balance check).
      balance_resid (n,) resid in body weights (NaN where not evaluated); unbalanced (n,) bool.
      partial (n,)  frames of whole right contacts made unknown by A4 part (ii); partial_resid (n,)
                    its single-support residual in body weights (NaN outside known_a2 segments
                    of >= 20 frames); air_l_ss (n,) left_airborne() (None without the check);
                    partial_bw (threshold used, None when off).
      known         known_a2 & ~unbalanced & ~partial.
      w_filt (n,6)  6 Hz zero-lag filter per contiguous known segment (filter_known_segments,
                    design filter_design), NaN on unknown frames and in known segments shorter
                    than 2*margin+1 frames (these can hold no valid frame).
      known_filt    frames where w_filt is defined.
      contacts      plate_contacts() output; treadmill (bool); balance_checked (bool).
    """
    t = np.asarray(ik_t200, dtype=float)
    n = t.size
    p_ref = np.asarray(p_ref, dtype=float)
    if p_ref.shape != (n, 3):
        raise ValueError(f"p_ref must be ({n}, 3), got {p_ref.shape}")
    plates = plate_names(fp)
    treadmill = (mode == "treadmill") if mode is not None else set(plates) == TREADMILL_PLATES
    fpd = plates_at(fp, t, plates)
    if contacts is None:
        contacts = plate_contacts(fp, markers, t, fpd=fpd)
    w_raw = np.zeros((n, 6))
    F_L = np.zeros((n, 3))
    on_plate_r = np.zeros(n, dtype=bool)
    on_plate_l = np.zeros(n, dtype=bool)
    mixed = np.zeros(n, dtype=bool)
    zero3 = np.zeros(3)
    for c in contacts:
        a, b = c["i0"], c["i1"]
        if c["foot"] == "r":
            F, P = fpd[c["plate"]]
            w_raw[a:b] += wrench_at_ref(F[a:b], P[a:b], zero3, p_ref[a:b])
            on_plate_r[a:b] = True
        elif c["foot"] == "l":
            F_L[a:b] += fpd[c["plate"]][0][a:b]
            on_plate_l[a:b] = True
        elif c["foot"] == "mixed":
            mixed[a:b] = True
    tolerated = np.zeros(n, dtype=bool)
    if treadmill:
        fsr_r = None
        stance_r = on_plate_r.copy()
        gap = np.zeros(n, dtype=bool)
        known_a2 = ~mixed
    else:
        fsr_r = foot_on_ground_markers(markers, t, "r")
        stance_r = on_plate_r | fsr_r
        gap = fsr_r & ~on_plate_r & ~mixed
        tolerated = _tolerated_gaps(gap, on_plate_r, gap_tol)
        known_a2 = ~mixed & (~stance_r | on_plate_r | tolerated)
    unbalanced = np.zeros(n, dtype=bool)
    resid = np.full(n, np.nan)
    partial = np.zeros(n, dtype=bool)
    p_resid = np.full(n, np.nan)
    fsr_l = known_l = air_l_ss = None
    if demand_y is not None:
        demand_y = np.asarray(demand_y, dtype=float)
        if demand_y.shape != (n,):
            raise ValueError(f"demand_y must be ({n},), got {demand_y.shape}")
        if body_weight is None or not np.isfinite(body_weight) or body_weight <= 0:
            raise ValueError("body_weight [N] > 0 is required with demand_y")
        if treadmill:
            known_l = ~mixed
            air_l = ~on_plate_l & ~mixed
        else:
            fsr_l = foot_on_ground_markers(markers, t, "l")
            air_l = ~fsr_l & ~on_plate_l & ~mixed
            known_l = ~mixed & (~fsr_l | on_plate_l
                                | _tolerated_gaps(fsr_l & ~on_plate_l & ~mixed, on_plate_l, gap_tol))
        unbalanced, resid = force_balance(demand_y, w_raw[:, 1] + F_L[:, 1], known_a2 & known_l,
                                          on_plate_r & air_l, _frame_dt(t), float(body_weight), fc,
                                          balance_design)
        if partial_bw is not None and partial_bw > 0:
            air_l_ss = left_airborne(markers, t, fsr_l, on_plate_l, mixed, treadmill)
            partial, p_resid, _ = partial_contacts(demand_y, w_raw[:, 1], known_a2, on_plate_r,
                                                   air_l_ss, _frame_dt(t), float(body_weight), fc,
                                                   float(partial_bw), PARTIAL_MIN, balance_design)
        else:
            partial_bw = None
    else:
        partial_bw = None
    known = known_a2 & ~unbalanced & ~partial
    w_filt, known_filt = filter_known_segments(w_raw, known, _frame_dt(t), fc, filter_design,
                                               min_len=2 * margin + 1)
    return dict(w_raw=w_raw, w_filt=w_filt, known=known, known_filt=known_filt, known_a2=known_a2,
                unbalanced=unbalanced, balance_resid=resid, balance_checked=demand_y is not None,
                partial=partial, partial_resid=p_resid, air_l_ss=air_l_ss, partial_bw=partial_bw,
                on_plate_r=on_plate_r, on_plate_l=on_plate_l, F_L=F_L, stance_r=stance_r,
                mixed=mixed, fsr_r=fsr_r, fsr_l=fsr_l, known_l=known_l, gap=gap,
                tolerated=tolerated, contacts=contacts, treadmill=treadmill)


# --------------------------------------------------------------------------------------------
# A1 item 4: valid-frame mask
# --------------------------------------------------------------------------------------------
def valid_mask(known: np.ndarray, labels, t200: np.ndarray, margin: int = 25,
               edge_s: float = 0.5) -> np.ndarray:
    """A1 item 4: (a) known; (b) >= margin frames from every unknown frame (|i - j| >= margin)
    and >= edge_s from the first and last ik time; (c) label != 'idle' (labels None or
    'treadmill' labels: every frame counts)."""
    known = np.asarray(known, dtype=bool)
    t = np.asarray(t200, dtype=float)
    n = known.size
    unknown = ~known
    if margin > 1 and unknown.any():
        c = np.concatenate([[0], np.cumsum(unknown)])
        lo = np.clip(np.arange(n) - (margin - 1), 0, n)
        hi = np.clip(np.arange(n) + margin, 0, n)
        near = (c[hi] - c[lo]) > 0
    else:
        near = unknown
    valid = known & ~near
    valid &= (t - t[0] >= edge_s - 1e-6) & (t[-1] - t >= edge_s - 1e-6)
    if labels is not None:
        lab = np.asarray(labels, dtype=object)
        valid &= lab != "idle"
    return valid
