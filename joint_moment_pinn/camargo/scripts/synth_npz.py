#!/usr/bin/env python3
"""Synthetic trials in NPZ schema v1 (test input for build_dataset.py and evaluate.py).

    python -I synth_npz.py --out DIR [--subjects 4] [--trials-per-mode 3] [--seed 0] [--frames 600]
                           [--treadmill-label treadmill|empty|alternate]

Writes DIR/<ABxx>/<mode>/<trial>.npz with exactly the keys, dtypes and shapes of convert_trial.py
(schema_version '1') and DIR/index.csv (subject, mode, trial, path relative to DIR, n_frames,
n_valid).  Subjects, in this order: AB06, AB09, AB10, AB15, AB20, AB27, AB07, AB08 (so --subjects 4
gives two training and two validation subjects).  Per subject:
  treadmill   trials_per_mode trials; speed_mps piecewise constant (two plateaus); every frame known;
              label 'treadmill' as convert_trial.py writes it (--treadmill-label empty: '' as in the
              first schema description; alternate: 'treadmill' and '' alternating by trial)
  levelground trials_per_mode trials; labels idle, stand, stand-walk, walk, turn1|turn2, walk,
              walk-stand, stand
  ramp        trials_per_mode trials for EACH of the six inclines (5.2 ... 18.0 deg): trial k % 3 ==
              0 ascent (idle, walk, walk-rampascent, rampascent, rampascent-walk, walk), 1 descent
              (the same with rampdescent), 2 a round trip of twice the length (ascent, idle, descent)
  stair       the same for each of the four heights (4 ... 7 in) with the stair labels
Signals are smooth harmonics at a gait period of about 1 s (stance about 0.6 s, swing 0.4 s); B is
random and smooth; the right-foot wrench is a stance-only GRF profile; w_filt is a moving average of
w_raw per known segment and NaN where unknown (overground: about a third of the stances unknown, some
of them 'mixed'); tau_target = tau0[targets] + B @ w_filt (float64, stored as float32, NaN where
unknown); valid = known, >= 25 frames from any unknown frame, >= 0.5 s from both trial ends and
label != 'idle' (the rule of grf_wrench.valid_mask).  Trial lengths vary by +-10 % around --frames.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse  # noqa: E402
import csv  # noqa: E402

import numpy as np  # noqa: E402

import splits as S  # noqa: E402

SUBJECT_ORDER = ("AB06", "AB09", "AB10", "AB15", "AB20", "AB27", "AB07", "AB08")
COORD_NAMES = ("pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz",
               "hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r",
               "subtalar_angle_r", "mtp_angle_r", "hip_flexion_l", "hip_adduction_l",
               "hip_rotation_l", "knee_angle_l", "ankle_angle_l", "subtalar_angle_l", "mtp_angle_l",
               "lumbar_extension", "lumbar_bending", "lumbar_rotation")
TARGET_NAMES = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
ZERO_COORDS = ("mtp_angle_r", "mtp_angle_l", "lumbar_extension", "lumbar_bending", "lumbar_rotation")
SCHEMA_VERSION = "1"
G = 9.80665
FS = 200.0
STANCE_FRAC = 0.6
MARGIN = 25
EDGE_S = 0.5
F32_KEYS = ("q", "qd", "qdd", "tau0", "B", "p_ref", "w_raw", "w_filt", "tau_target", "tau_id",
            "speed_mps", "gc_right")
BOOL_KEYS = ("valid", "stance_r", "on_plate_r", "known", "mixed")

# coordinate amplitudes (rad or m) and offsets; left leg = right leg shifted by half a cycle
_AMP = {"pelvis_tilt": 0.04, "pelvis_list": 0.05, "pelvis_rotation": 0.08, "pelvis_tx": 0.02,
        "pelvis_ty": 0.02, "pelvis_tz": 0.03, "hip_flexion": 0.45, "hip_adduction": 0.08,
        "hip_rotation": 0.10, "knee_angle": 0.55, "ankle_angle": 0.25, "subtalar_angle": 0.08}
_OFF = {"pelvis_tilt": -0.05, "pelvis_list": 0.0, "pelvis_rotation": 0.0, "pelvis_tx": 0.0,
        "pelvis_ty": 0.93, "pelvis_tz": 0.0, "hip_flexion": 0.15, "hip_adduction": 0.0,
        "hip_rotation": 0.0, "knee_angle": -0.6, "ankle_angle": 0.0, "subtalar_angle": 0.0}


def _harmonics(rng, t, w, amp, offset, n_harm=3):
    """x, dx/dt, d2x/dt2 of offset + sum_k a_k sin(k w t + phi_k)."""
    x = np.full_like(t, offset)
    xd = np.zeros_like(t)
    xdd = np.zeros_like(t)
    for k in range(1, n_harm + 1):
        a = amp * rng.uniform(0.5, 1.0) / k
        ph = rng.uniform(0, 2 * np.pi)
        arg = k * w * t + ph
        x += a * np.sin(arg)
        xd += a * k * w * np.cos(arg)
        xdd += -a * (k * w) ** 2 * np.sin(arg)
    return x, xd, xdd


def _runs(mask):
    """(start, stop) of the True runs of a 1-D bool array."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(d[0::2], d[1::2]))


def _moving_average(x, k=9):
    """Centred moving average of each column with edge replication (k odd)."""
    if x.shape[0] == 0:
        return x.copy()
    h = k // 2
    xp = np.concatenate([np.repeat(x[:1], h, 0), x, np.repeat(x[-1:], h, 0)], axis=0)
    c = np.cumsum(np.concatenate([np.zeros((1, x.shape[1])), xp], axis=0), axis=0)
    return (c[k:] - c[:-k]) / k


def valid_rule(known, label, t, margin=MARGIN, edge_s=EDGE_S):
    """A1 item 4 as in grf_wrench.valid_mask: known, >= margin frames from every unknown frame,
    >= edge_s from both ends, label != 'idle'."""
    known = np.asarray(known, bool)
    n = known.size
    unknown = ~known
    c = np.concatenate([[0], np.cumsum(unknown)])
    lo = np.clip(np.arange(n) - (margin - 1), 0, n)
    hi = np.clip(np.arange(n) + margin, 0, n)
    near = (c[hi] - c[lo]) > 0
    v = known & ~near
    v &= (t - t[0] >= edge_s - 1e-6) & (t[-1] - t >= edge_s - 1e-6)
    v &= np.asarray(label).astype(str) != "idle"
    return v


def _label_array(n, segments, rng):
    """Labels over n frames from [(label, weight), ...] with +-15 % jitter of the weights."""
    w = np.array([s[1] for s in segments], float) * rng.uniform(0.85, 1.15, len(segments))
    edges = np.round(np.concatenate([[0], np.cumsum(w) / w.sum()]) * n).astype(int)
    edges[-1] = n
    out = np.empty(n, dtype="<U17")
    for (lab, _), a, b in zip(segments, edges[:-1], edges[1:]):
        out[a:b] = lab
    return out


def _sequence(mode, k):
    """Label segments of trial k of a mode (ramp/stair: by k % 3)."""
    if mode == "levelground":
        turn = "turn1" if k % 2 == 0 else "turn2"
        return [("idle", 0.5), ("stand", 0.8), ("stand-walk", 0.8), ("walk", 1.5), (turn, 1.0),
                ("walk", 1.2), ("walk-stand", 0.8), ("stand", 0.8)]
    x = "ramp" if mode == "ramp" else "stair"
    asc = [("walk", 1.0), (f"walk-{x}ascent", 1.0), (f"{x}ascent", 2.0), (f"{x}ascent-walk", 1.0),
           ("walk", 1.0)]
    desc = [("walk", 1.0), (f"walk-{x}descent", 1.0), (f"{x}descent", 2.0),
            (f"{x}descent-walk", 1.0), ("walk", 1.0)]
    if k % 3 == 0:
        return [("idle", 0.5)] + asc
    if k % 3 == 1:
        return [("idle", 0.5)] + desc
    return [("idle", 0.5)] + asc + [("idle", 1.0)] + desc + [("idle", 0.3)]


def make_trial(rng, subject, subj_par, mode, k, n, cond_value, treadmill_label):
    """Arrays of one synthetic trial (dict in NPZ schema v1)."""
    mass_model, mass_info, height_m = subj_par
    t0 = round(float(rng.uniform(2.0, 30.0)), 3)
    t = t0 + np.arange(n) / FS
    tt = t - t0
    period = rng.uniform(0.95, 1.1)
    w = 2 * np.pi / period
    ph0 = rng.uniform(0, 1)
    phase = (tt / period + ph0) % 1.0
    stance = phase < STANCE_FRAC
    gc = (phase * 100.0)

    # condition-dependent gain so that the conditions differ in their kinematics
    if mode == "ramp":
        gain = 1.0 + cond_value / 30.0
    elif mode == "stair":
        gain = 1.0 + (cond_value - 3.0) / 6.0
    elif mode == "treadmill":
        gain = 0.9
    else:
        gain = 1.0

    q = np.zeros((n, 23))
    qd = np.zeros((n, 23))
    qdd = np.zeros((n, 23))
    for j, c in enumerate(COORD_NAMES):
        if c in ZERO_COORDS:
            continue
        base = c[:-2] if c.endswith(("_r", "_l")) else c
        shift = np.pi / w if c.endswith("_l") else 0.0     # half a cycle for the left leg
        amp = _AMP[base] * (gain if base in ("hip_flexion", "knee_angle", "ankle_angle") else 1.0)
        x, xd, xdd = _harmonics(rng, tt + shift, w, amp, _OFF[base])
        q[:, j], qd[:, j], qdd[:, j] = x, xd, xdd
    j_tx = COORD_NAMES.index("pelvis_tx")
    if mode != "treadmill":                                # overground progression
        v = 1.2 * (1 if k % 2 == 0 else -1)
        q[:, j_tx] += v * tt
        qd[:, j_tx] += v

    # tau0: gravity- and inertia-like terms (N m); the target columns depend on q and qdd
    tau0 = np.zeros((n, 23))
    for j, c in enumerate(COORD_NAMES):
        if c in ZERO_COORDS:
            tau0[:, j] = mass_model * 0.02 * np.sin(q[:, COORD_NAMES.index("pelvis_tilt")])
            continue
        tau0[:, j] = mass_model * (0.02 * qdd[:, j] + 0.3 * np.sin(q[:, j]))

    # B: smooth random 3 x 6 map (moment arms in m for the forces, direction cosines for moments)
    Bm = np.empty((n, 3, 6))
    for i in range(3):
        for c in range(6):
            base = rng.uniform(-0.5, 0.5) if c < 3 else rng.uniform(-1.0, 1.0)
            Bm[:, i, c] = base + 0.05 * np.sin(w * tt + rng.uniform(0, 2 * np.pi))

    # right-foot wrench about p_ref (ground frame): stance-only GRF profile, noise 5 N
    p = np.where(stance, phase / STANCE_FRAC, 0.0)
    fy = mass_model * G * (1.1 * np.sin(np.pi * p) + 0.15 * np.sin(3 * np.pi * p))
    fx = mass_model * G * 0.2 * np.sin(2 * np.pi * p)
    fz = mass_model * G * 0.05 * np.sin(np.pi * p)
    F = np.stack([fx, fy, fz], axis=1) + rng.normal(0, 5.0, (n, 3))
    F[~stance] = 0.0
    r = np.stack([0.15 * (p - 0.3), np.full(n, -0.05), np.full(n, 0.02)], axis=1)
    M = np.cross(r, F)
    w_raw = np.concatenate([F, M], axis=1)

    # known / mixed: treadmill all known; overground about a third of the stances unknown
    known = np.ones(n, bool)
    mixed = np.zeros(n, bool)
    if mode != "treadmill":
        for a, b in _runs(stance):
            u = rng.uniform()
            if u < 0.35:
                lo, hi = max(0, a - 3), min(n, b + 3)
                known[lo:hi] = False
                if u < 0.08:
                    mixed[lo:hi] = True
    w_filt = np.full((n, 6), np.nan)
    for a, b in _runs(known):
        w_filt[a:b] = _moving_average(w_raw[a:b])
    on_plate = stance & known

    tidx = [COORD_NAMES.index(c) for c in TARGET_NAMES]
    tau_target = tau0[:, tidx] + np.einsum("nij,nj->ni", Bm, w_filt)
    tau_target[~known] = np.nan

    # released id: target columns = tau_target + noise, NaN where the wrench is unknown (overground)
    tau_id = tau0 + rng.normal(0, 0.5, (n, 23))
    tau_id[:, tidx] = tau_target + rng.normal(0, 0.5, (n, 3))
    if mode != "treadmill":
        tau_id[~known] = np.nan

    p_ref = np.stack([q[:, j_tx] + 0.1 * np.sin(w * tt), 0.05 + 0.03 * np.cos(w * tt),
                      np.full(n, 0.09)], axis=1)

    if mode == "treadmill":
        if treadmill_label == "empty" or (treadmill_label == "alternate" and k % 2 == 1):
            label = np.full(n, "", dtype="<U9")
        else:
            label = np.full(n, "treadmill", dtype="<U9")
        speeds = rng.choice([0.5, 0.8, 1.1, 1.4, 1.7, 2.0], size=2, replace=False)
        sp = np.full(n, speeds[0])
        m1, m2 = int(0.45 * n), int(0.55 * n)
        sp[m1:m2] = np.linspace(speeds[0], speeds[1], m2 - m1)
        sp[m2:] = speeds[1]
        speed = sp
        lead = ""
    else:
        label = _label_array(n, _sequence(mode, k), rng)
        speed = np.full(n, np.nan)
        lead = "r" if k % 2 == 0 else "l"
    valid = valid_rule(known, label, t)

    incline = cond_value if mode == "ramp" else np.nan
    stair_in = cond_value if mode == "stair" else np.nan
    arrays = dict(
        t=t.astype(np.float64), q=q, qd=qd, qdd=qdd, tau0=tau0, B=Bm, p_ref=p_ref, w_raw=w_raw,
        w_filt=w_filt, tau_target=tau_target, tau_id=tau_id, speed_mps=speed, gc_right=gc,
        valid=valid, stance_r=stance, on_plate_r=on_plate, known=known, mixed=mixed, label=label,
        subject=np.array(subject), mode=np.array(mode), trial=np.array(""),
        incline_deg=np.float64(incline), stair_in=np.float64(stair_in),
        leading_leg=np.array(lead), mass_model=np.float64(mass_model),
        mass_info=np.float64(mass_info), height_m=np.float64(height_m),
        coord_names=np.array(COORD_NAMES, dtype=str), target_names=np.array(TARGET_NAMES, dtype=str),
        schema_version=np.array(SCHEMA_VERSION))
    for key in F32_KEYS:
        arrays[key] = np.ascontiguousarray(arrays[key], dtype=np.float32)
    for key in BOOL_KEYS:
        arrays[key] = np.ascontiguousarray(arrays[key], dtype=bool)
    return arrays


def trial_plan(trials_per_mode):
    """[(mode, k, cond_value, stem, length factor), ...] for one subject."""
    plan = []
    for k in range(trials_per_mode):
        plan.append(("treadmill", k, np.nan, f"treadmill_{k + 1:02d}_01", 1))
    speeds = ("slow", "normal", "fast")
    for k in range(trials_per_mode):
        turn = "cw" if k % 2 == 0 else "ccw"
        plan.append(("levelground", k, np.nan,
                     f"levelground_{turn}_{speeds[k % 3]}_{k // 3 + 1:02d}_{k % 3 + 1:02d}", 1))
    for ci, inc in enumerate(S.ALL_RAMP_INCLINES):
        for k in range(trials_per_mode):
            lead = "r" if k % 2 == 0 else "l"
            plan.append(("ramp", k, float(inc), f"ramp_{ci + 1}_{lead}_01_{k + 1:02d}",
                         2 if k % 3 == 2 else 1))
    for ci, h in enumerate(S.ALL_STAIR_IN):
        for k in range(trials_per_mode):
            lead = "r" if k % 2 == 0 else "l"
            plan.append(("stair", k, float(h), f"stair_{ci + 1}_{lead}_01_{k + 1:02d}",
                         2 if k % 3 == 2 else 1))
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write synthetic NPZ schema v1 trials")
    ap.add_argument("--out", required=True, help="output root (gets <ABxx>/<mode>/<trial>.npz)")
    ap.add_argument("--subjects", type=int, default=4, help=f"1..{len(SUBJECT_ORDER)}")
    ap.add_argument("--trials-per-mode", type=int, default=3,
                    help="treadmill/levelground trials; ramp and stair: trials per condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=600, help="frames per trial (+-10 %%)")
    ap.add_argument("--treadmill-label", choices=("treadmill", "empty", "alternate"),
                    default="treadmill")
    a = ap.parse_args(argv)
    if not 1 <= a.subjects <= len(SUBJECT_ORDER):
        ap.error(f"--subjects must be 1..{len(SUBJECT_ORDER)}")
    if a.trials_per_mode < 1 or a.frames < 300:
        ap.error("--trials-per-mode >= 1 and --frames >= 300 required")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    rows = []
    n_tot = v_tot = 0
    for si, subject in enumerate(SUBJECT_ORDER[:a.subjects]):
        rs = np.random.default_rng([a.seed, si, 1000])
        mass_model = float(rs.uniform(55.0, 90.0))
        par = (mass_model, mass_model * float(rs.uniform(0.95, 1.0)), float(rs.uniform(1.55, 1.92)))
        for ti, (mode, k, cond, stem, fac) in enumerate(trial_plan(a.trials_per_mode)):
            rng = np.random.default_rng([a.seed, si, ti])
            n = int(a.frames * fac + rng.integers(-(a.frames // 10), a.frames // 10 + 1))
            arr = make_trial(rng, subject, par, mode, k, n, cond, a.treadmill_label)
            arr["trial"] = np.array(stem)
            rel = os.path.join(subject, mode, stem + ".npz")
            path = os.path.join(out, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez_compressed(path, **arr)
            nv = int(arr["valid"].sum())
            rows.append(dict(subject=subject, mode=mode, trial=stem, path=rel, n_frames=n, n_valid=nv))
            n_tot += n
            v_tot += nv
    with open(os.path.join(out, "index.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["subject", "mode", "trial", "path", "n_frames", "n_valid"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {len(rows)} trials of {a.subjects} subjects to {out}: {n_tot} frames, {v_tot} valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
