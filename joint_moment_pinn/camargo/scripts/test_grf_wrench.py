#!/usr/bin/env python3
"""Tests of grf_wrench.py (PRE_SPEC A1 items 3-4) on Camargo subjects, all modes.

    python -I test_grf_wrench.py [--subjects AB06 AB09] [--jobs 12] [--out DIR] [--closure]

(1) contacts per plate and foot in every trial; mixed contacts; contacts whose foot differs from
    the authors' once-per-trial plate side (correlateForcePlates.m rule: vy > 100 N, majority);
    where the double strikes are.
(2) treadmill: Treadmill_R contacts all right (exceptions listed); stance_r onsets vs gcRight
    HeelStrike resets (and offsets vs ToeOff resets).
(3) mask statistics per mode, for gap_tol = 0 (A1 as written) and 25 (A2.1 as worded: gap runs of
    <= 25 frames next to a right contact), without the force-balance check (no physics here):
    fraction valid, stance fraction within valid, cross-tab against the released id NaN mask of
    the three target joints, three worst trials.
(4) right vertical force peak per right contact in valid stance frames, in body weights.
(5) extras: marker NaN during contacts, the 20 N step, treadmill sub-threshold load, Combined
    overlaps, w_filt defined on all valid frames, timing; with --closure a K1-style preview
    filt6(tau0 + B w_raw) vs released id (physics_layer; not the K1 gate itself) and
(7) with --closure: the vertical force-balance check (proposed A4, right_wrench(demand_y=
    tau0[pelvis_ty])) as convert_trial.py runs it: frames made unknown by part (i) (force_balance)
    and by part (ii) (partial_contacts, whole right contacts), valid frames lost, the residual left
    in valid frames, the AB09 turn2 partial-contact episode (levelground_ccw_slow_01_02,
    49.73-50.03 s) that A1 4(a) alone passed, and the end of the same contact (50.56-50.60 s) that
    part (i) alone left valid.
Per-trial tables go to --out.  Exit status 1 if a hard check fails.
"""
from __future__ import annotations

import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir

import argparse  # noqa: E402
import collections  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import camargo_io as C  # noqa: E402
import grf_wrench as G  # noqa: E402

TARGETS = ["hip_flexion_r", "knee_angle_r", "ankle_angle_r"]
ID_COLS = [c + "_moment" for c in TARGETS]
TOLS = (0, 25)
SCRATCH = ("/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/"
           "bd10f5e8-12ec-461b-bca9-3690b9a0c708/scratchpad/grfw/out")
G9 = 9.80665
FAILURES: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"    [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILURES.append(what)


def _gc_resets(x: np.ndarray) -> np.ndarray:
    """Frames where a 0..100 gait-cycle sawtooth restarts (the event frames)."""
    return np.flatnonzero(np.diff(x) < -50) + 1


def authors_nan_mask(tr, sides):
    """RemoveInvalidRegions.m right-side NaN mask rebuilt with grf_wrench's simulatedFSR port:
    pressed = Vicon.Filter(_vy, 6 Hz) > 200 N at 1000 Hz, every 5th sample (:5-6,21-22,31-33);
    NaN where the marker FSR says ground and no plate of the authors' right side is pressed
    (:35); NaN runs shorter than 25 frames are kept (:7,36-40)."""
    from scipy.signal import butter, filtfilt
    fp, t = tr["fp"], tr["t"]
    n = t.size
    devs = G.plate_names(fp)
    kc = (np.sqrt(2.0) - 1.0) ** -0.25
    b, a = butter(2, kc * np.mean(np.diff(fp["Header"].to_numpy())) * 2 * 6.0)
    vy = fp[[d + "_vy" for d in devs]].to_numpy(dtype=float)
    pressed = (filtfilt(b, a, vy, axis=0, padlen=6) > 200.0)[0::5]
    if pressed.shape[0] < n:
        pressed = np.vstack([pressed, np.repeat(pressed[-1:], n - pressed.shape[0], 0)])
    pressed = pressed[:n]
    rcols = [i for i, d in enumerate(devs) if sides[d] == "r"]
    fsr = G.foot_on_ground_markers(tr["markers"], t, "r")
    nanm = fsr & ~(pressed[:, rcols].any(axis=1) if rcols else np.zeros(n, bool))
    for s0, e0 in zip(*G._runs(nanm)):
        if e0 - s0 < 25:
            nanm[s0:e0] = False
    return nanm


def unit_checks() -> None:
    print("(0) unit checks")
    n, dt = 2000, 0.005
    t = np.arange(n) * dt
    known = np.ones(n, bool)
    known[1000] = False
    v = G.valid_mask(known, None, t)
    exp = np.ones(n, bool)
    exp[976:1025] = False
    exp[:100] = False
    exp[-100:] = False
    check(np.array_equal(v, exp), "valid_mask: frames 976..1024 around one unknown frame (1000) and 0.5 s edges invalid")
    lab = np.array(["walk"] * n, dtype=object)
    lab[1500:1600] = "idle"
    check(not G.valid_mask(np.ones(n, bool), lab, t)[1500:1600].any(), "valid_mask: idle frames invalid")
    x = np.column_stack([np.full(n, 3.0), 0.1 * t, np.sin(2 * np.pi * 6.0 * t)])
    for design, gain in (("opensim", 0.5), ("vicon", 2 ** -0.5)):
        y, ok = G.filter_known_segments(x, np.ones(n, bool), dt, 6.0, design)
        mid = slice(400, 1600)
        g = np.std(y[mid, 2]) / np.std(x[mid, 2])
        check(abs(y[:, 0] - 3.0).max() < 1e-9 and abs(y[mid, 1] - x[mid, 1]).max() < 1e-9 and abs(g - gain) < 0.01,
              f"filter_known_segments({design}): constant/ramp kept, gain at 6 Hz {g:.3f} (expected {gain:.3f})")
    k2 = np.ones(n, bool)
    k2[700:705] = False
    k2[730:760] = False
    y, ok = G.filter_known_segments(x, k2, dt, 6.0)
    check(np.isnan(y[705:730]).all() and np.isfinite(y[:700]).all() and np.isfinite(y[760:]).all()
          and np.isnan(y[700:705]).all(), "filter_known_segments: segments < 51 frames and unknown frames are NaN")
    # A2.1 as worded: gap runs of <= 25 frames next to a right contact (either side) are known
    m = 400
    on = np.zeros(m, bool)
    gap = np.zeros(m, bool)
    on[50:100] = True
    gap[100:125] = True    # 25 frames after a contact, airborne after it      -> tolerated
    gap[30:50] = True      # 20 frames before a contact                         -> tolerated
    on[150:200] = True
    gap[200:226] = True    # 26 frames after a contact                          -> not tolerated
    on[226:250] = True
    on[260:300] = True
    gap[300:310] = True    # plate-gap-plate (10 frames between two contacts)   -> tolerated
    on[310:340] = True
    gap[350:360] = True    # 10 frames with no contact on either side           -> not tolerated
    tol = G._tolerated_gaps(gap, on, 25)
    exp = np.zeros(m, bool)
    exp[100:125] = exp[30:50] = exp[300:310] = True
    check(np.array_equal(tol, exp), "A2.1 gap rule: <= 25 frames next to a right contact on either side "
          "(incl. plate-gap-plate) tolerated; 26 frames or no adjacent contact not tolerated")
    check(not G._tolerated_gaps(gap, on, 0).any(), "A2.1 gap rule: gap_tol=0 tolerates nothing (A1 as written)")
    # proposed A4 force balance: demand 1 BW, plates 1 BW except deficits
    bw = 700.0
    t3 = np.arange(1200) * dt
    dem = np.full(t3.size, bw)
    fy = np.full(t3.size, bw)
    fy[200:240] -= 0.35 * bw     # 40 frames, 0.35 BW missing                -> (b) flagged
    fy[400:440] -= 0.22 * bw     # 40 frames, 0.22 BW missing, single support  -> (a) flagged
    fy[600:640] -= 0.22 * bw     # same, not single support                   -> not flagged
    fy[800:806] -= 0.40 * bw     # 6 frames, 0.4 BW                            -> filtered below, not flagged
    both = np.ones(t3.size, bool)
    single = np.zeros(t3.size, bool)
    single[350:500] = True
    unb, res = G.force_balance(dem, fy, both, single, dt, bw)
    rs = [(int(a), int(b)) for a, b in zip(*G._runs(unb))]
    hit = [any(a <= i < b for a, b in rs) for i in (220, 420, 620, 803)]
    check(hit == [True, True, False, False] and abs(np.nanmedian(res)) < 1e-9,
          f"force_balance: flags the 0.35 BW deficit and the 0.22 BW single-support deficit, not the "
          f"double-support 0.22 BW or the 6-frame dip (runs {[(t3[a], t3[b - 1]) for a, b in rs]})")
    both2 = both.copy()
    both2[205:215] = False
    unb2, res2 = G.force_balance(dem, fy, both2, single, dt, bw)
    check(np.isnan(res2[205:215]).all() and not unb2[205:215].any(),
          "force_balance: frames without both feet's loads are not evaluated (NaN residual)")
    # proposed A4 part (ii): a sustained single-support deficit makes the whole right contact unknown
    m = 1300
    dem = np.full(m, bw)
    fyr = np.full(m, bw)
    onr = np.zeros(m, bool)
    air = np.zeros(m, bool)
    kr = np.ones(m, bool)
    onr[100:300] = True                    # A: deficit 0.25 BW for 40 frames in single support -> whole A
    air[150:250] = True
    fyr[160:200] -= 0.25 * bw
    onr[400:600] = True                    # B: same deficit for 15 frames only                  -> not
    air[450:550] = True
    fyr[460:475] -= 0.25 * bw
    onr[650:850] = True                    # C: 60 frames, but the left foot is not airborne     -> not
    fyr[660:720] -= 0.25 * bw
    onr[870:990] = True                    # D: 0.12 BW for 100 frames (below 0.15)              -> not
    air[870:990] = True
    fyr[880:980] -= 0.12 * bw
    onr[1050:1120] = True                  # E: two touching contacts (one run) with the deficit -> whole E
    onr[1120:1250] = True
    air[1100:1250] = True
    fyr[1180:1230] -= 0.30 * bw
    part, pres, sus = G.partial_contacts(dem, fyr, kr, onr, air, dt, bw)
    exp = np.zeros(m, bool)
    exp[100:300] = exp[1050:1250] = True
    check(np.array_equal(part, exp) and sus[170:190].all() and not sus[:100].any(),
          f"partial_contacts: whole contacts A (40-frame 0.25 BW deficit) and E (two touching contacts) unknown; "
          f"15-frame deficit, deficit with the left foot not airborne, 0.12 BW deficit not "
          f"(runs {[(int(a), int(b)) for a, b in zip(*G._runs(part))]})")
    kr2 = kr.copy()
    kr2[150:250] = False                   # deficit frames not known for the right foot: not evaluated
    part2, pres2, _ = G.partial_contacts(dem, fyr, kr2, onr, air, dt, bw)
    check(not part2[100:300].any() and np.isnan(pres2[150:250]).all(),
          "partial_contacts: residual only on known_r segments (NaN elsewhere, no flag)")
    import pandas as pd
    nm = 1200
    tm = np.arange(nm) * dt
    heel = np.full(nm, 20.0)
    heel[400:800] = 100.0                  # mm
    toe = np.full(nm, 20.0)
    toe[450:750] = 100.0
    mk = pd.DataFrame({"Header": tm, "L_Heel_y": heel, "L_Toe_Tip_y": toe})
    fsr_l = np.ones(nm, bool)
    fsr_l[400:800] = False
    z0 = np.zeros(nm, bool)
    a_og = G.left_airborne(mk, tm, fsr_l, z0, z0, treadmill=False)
    a_tm = G.left_airborne(mk, tm, None, z0, z0, treadmill=True)
    e_og = np.zeros(nm, bool)
    e_og[409:791] = True
    e_tm = np.zeros(nm, bool)
    e_tm[459:741] = True
    onl = z0.copy()
    onl[600:610] = True
    a_pl = G.left_airborne(mk, tm, fsr_l, onl, z0, treadmill=False)
    check(np.array_equal(a_og, e_og) and np.array_equal(a_tm, e_tm) and not a_pl[591:619].any()
          and a_pl[409:591].all(),
          "left_airborne: marker rule + heel > 3 cm above its local minimum, >= 10 frames from ground "
          "(overground), heel and toe on the treadmill, a left plate contact interrupts it")


def process(job):
    ab, mode, stem = job
    tr = C.load_trial(ab, mode, stem)
    t, fp, mk = tr["t"], tr["fp"], tr["markers"]
    n = t.size
    tic = time.perf_counter()
    fpd = G.plates_at(fp, t)
    con = G.plate_contacts(fp, mk, t, fpd=fpd)
    t_contacts = time.perf_counter() - tic
    sides = G.authors_plate_sides(fp, mk, t, fpd=fpd)
    p_ref = np.zeros((n, 3))  # force-only tests; moments are checked in --closure
    ref = tr["id"][ID_COLS].to_numpy(dtype=float)
    ref_nan = ~np.isfinite(ref).all(axis=1)
    out = dict(ab=ab, mode=mode, stem=stem, n=n, cond=tr["meta"]["condition"], contacts=con,
               sides=sides, t_contacts=t_contacts, plates=list(fpd))
    lab = tr["labels"]
    out["label_clock"] = (float(np.max(np.abs(lab["Header"].to_numpy() - t))) if lab is not None and len(lab) == n
                          else (np.inf if lab is not None else 0.0))
    for tol in TOLS:
        tic = time.perf_counter()
        rw = G.right_wrench(fp, mk, t, p_ref, mode=mode, gap_tol=tol, contacts=con)
        valid = G.valid_mask(rw["known"], tr["label"], t)
        dt_proc = time.perf_counter() - tic
        st = rw["stance_r"]
        r = dict(t_proc=dt_proc + t_contacts, valid=int(valid.sum()), known=int(rw["known"].sum()),
                 stance_valid=int((valid & st).sum()), mixed=int(rw["mixed"].sum()),
                 gap=int(rw["gap"].sum()), tolerated=int(rw["tolerated"].sum()),
                 vf=int((valid & ~ref_nan).sum()), vn=int((valid & ref_nan).sum()),
                 if_=int((~valid & ~ref_nan).sum()), in_=int((~valid & ref_nan).sum()),
                 wfilt_ok=bool(np.isfinite(rw["w_filt"][valid]).all()),
                 idle=int((tr["label"] == "idle").sum()))
        # (4) vertical force peaks of right contacts over valid stance frames
        peaks = []
        for c in con:
            if c["foot"] != "r":
                continue
            sl = slice(c["i0"], c["i1"])
            vs = valid[sl] & st[sl]
            if vs.any():
                peaks.append((float(rw["w_raw"][sl, 1][vs].max()), bool(vs.all()), c["plate"], c["t0"]))
        r["peaks"] = peaks
        out[tol] = r
        if tol == 0:
            out["fsr_none"] = rw["fsr_r"] is None
            on = np.flatnonzero(np.diff(st.astype(int)) == 1) + 1
            off = np.flatnonzero(np.diff(st.astype(int)) == -1) + 1
            out["onsets"], out["offsets"] = t[on], t[off]
            # step at contact edges and sub-threshold load (treadmill)
            edges, cut = [], 0
            for c in con:
                if c["foot"] == "r":
                    if c["i0"] == 0 or c["i1"] == n:   # cut by the trial start/end
                        cut += 1
                        continue
                    F = fpd[c["plate"]][0]
                    edges.append((F[c["i0"], 1], F[c["i1"] - 1, 1]))
            out["edges"], out["cut"] = edges, cut
            if mode == "treadmill":
                F = fpd["Treadmill_R"][0][:, 1]
                inc = np.zeros(n, bool)
                for c in con:
                    if c["plate"] == "Treadmill_R":
                        inc[c["i0"]:c["i1"]] = True
                out["sub_rms"] = float(np.sqrt(np.mean(F[~inc] ** 2))) if (~inc).any() else 0.0
                out["sub_max"] = float(np.max(np.abs(F[~inc]))) if (~inc).any() else 0.0
    if mode != "treadmill":
        out["authors_mask_match"] = authors_nan_mask(tr, sides) == ref_nan
    gr = tr["gcRight"]
    out["gc_hs"] = t[_gc_resets(gr["HeelStrike"].to_numpy())] if gr is not None else np.array([])
    out["gc_to"] = t[_gc_resets(gr["ToeOff"].to_numpy())] if gr is not None else np.array([])
    return out


_PM = {}


BALANCE_EPISODE = ("AB09", "levelground", "levelground_ccw_slow_01_02", 49.73, 50.03)
PARTIAL_EPISODE = ("AB09", "levelground", "levelground_ccw_slow_01_02", 50.56, 50.60)


def closure(job):
    """K1-style preview: filt6(tau0 + B w_raw) and tau0 + B w_filt vs the released id, on the
    valid mask of convert_trial.py (A2.1 + proposed A4 balance check); balance statistics."""
    from scipy.signal import butter, filtfilt
    from physics_layer import PhysicsModel, tau_from_wrench
    ab, mode, stem = job
    if ab not in _PM:
        _PM[ab] = PhysicsModel(C.model_path(ab))
    pm = _PM[ab]
    tr = C.load_trial(ab, mode, stem)
    r = pm.run_ik_table(tr["ik"], 6.0)
    idx = [pm.coord_names.index(c) for c in TARGETS]
    t = tr["t"]
    fpd = G.plates_at(tr["fp"], t)
    con = G.plate_contacts(tr["fp"], tr["markers"], t, fpd=fpd)
    sides = G.authors_plate_sides(tr["fp"], tr["markers"], t, fpd=fpd)
    bug = any(c["foot"] in "rl" and c["foot"] != sides[c["plate"]] for c in con)
    rw0 = G.right_wrench(tr["fp"], tr["markers"], t, r["p_ref"], mode=mode, contacts=con)
    valid0 = G.valid_mask(rw0["known_filt"], tr["label"], t)
    dem = r["tau0"][:, pm.coord_names.index("pelvis_ty")]
    bwt = pm.mass * float(np.linalg.norm(pm.g))
    rwi = G.right_wrench(tr["fp"], tr["markers"], t, r["p_ref"], mode=mode, contacts=con,
                         demand_y=dem, body_weight=bwt, partial_bw=None)       # A4 part (i) only
    valid_i = G.valid_mask(rwi["known_filt"], tr["label"], t)
    rw = G.right_wrench(tr["fp"], tr["markers"], t, r["p_ref"], mode=mode, contacts=con,
                        demand_y=dem, body_weight=bwt)                         # as convert_trial.py
    valid = G.valid_mask(rw["known_filt"], tr["label"], t)
    res = rw["balance_resid"]
    lab_ = np.asarray(tr["label"])
    bal = dict(n_unb=int(rw["unbalanced"].sum()), runs=len(G._runs(rw["unbalanced"])[0]),
               valid0=int(valid0.sum()), valid_i=int(valid_i.sum()), valid=int(valid.sum()),
               n_part=int(rw["partial"].sum()), part_runs=len(G._runs(rw["partial"])[0]),
               part_labels=collections.Counter(str(lab_[a]) for a, b in zip(*G._runs(rw["partial"]))),
               lost_labels=collections.Counter(str(x) for x in lab_[valid0 & ~valid]),
               lost_ii_labels=collections.Counter(str(x) for x in lab_[valid_i & ~valid]),
               res_valid=res[valid & np.isfinite(res)].astype(np.float32),
               same_w_raw=bool(np.array_equal(rw0["w_raw"], rw["w_raw"])),
               a2_unchanged=bool(np.array_equal(rw0["known"], rw["known_a2"])),
               i_unchanged=bool(np.array_equal(rwi["unbalanced"], rw["unbalanced"])),
               only_removes=bool(not (valid & ~valid0).any() and not (valid & ~valid_i).any()))
    if (ab, mode, stem) == BALANCE_EPISODE[:3]:
        sel = (t >= BALANCE_EPISODE[3]) & (t <= BALANCE_EPISODE[4])
        bal["episode"] = (bool(valid0[sel].all()), bool((~rw["known"][sel]).all()), bool((~valid[sel]).all()))
        sel = (t >= PARTIAL_EPISODE[3] - 1e-9) & (t <= PARTIAL_EPISODE[4] + 1e-9)
        bal["episode2"] = (bool(valid_i[sel].all()), bool(rw["partial"][sel].all()), bool((~valid[sel]).all()))
    tau0, B = r["tau0"][:, idx], r["B"][:, idx, :]
    k = (np.sqrt(2.0) - 1.0) ** -0.25
    b, a = butter(2, k * 6.0 * 2.0 * np.mean(np.diff(t)))
    raw = filtfilt(b, a, tau_from_wrench(tau0, B, rw["w_raw"]), axis=0, padlen=6)
    tgt = tau_from_wrench(tau0, B, np.nan_to_num(rw["w_filt"]))
    wv, _ = G.filter_known_segments(rw["w_raw"], rw["known"], float(np.median(np.diff(t))), 6.0, "vicon")
    tgv = tau_from_wrench(tau0, B, np.nan_to_num(wv))
    # authors' loads (RUN_OSIM.m:27-33): per-trial sides, every sample, no threshold
    w_auth = np.zeros_like(rw["w_raw"])
    for p_, (F, P) in fpd.items():
        if sides[p_] == "r":
            w_auth += G.wrench_at_ref(F, P, np.zeros(3), r["p_ref"])
    aut = filtfilt(b, a, tau_from_wrench(tau0, B, w_auth), axis=0, padlen=6)
    ref = tr["id"][ID_COLS].to_numpy(dtype=float)
    ok = valid & np.isfinite(ref).all(axis=1)
    return dict(ab=ab, mode=mode, stem=stem, n=int(ok.sum()), bug=bug, e_raw=(raw[ok] - ref[ok]),
                e_tgt=(tgt[ok] - ref[ok]), e_tgv=(tgv[ok] - ref[ok]), e_aut=(aut[ok] - ref[ok]),
                ref=ref[ok], mass=pm.mass, bal=bal)


def pct(x, q):
    return np.percentile(np.asarray(x, dtype=float), q) if len(x) else np.nan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=["AB06", "AB09"])
    ap.add_argument("--modes", nargs="+", default=list(C.MODES))
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default=SCRATCH)
    ap.add_argument("--closure", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    unit_checks()
    info = C.subject_info()
    jobs = [(ab, m, s) for ab in a.subjects for m in a.modes for s in C.list_trials(ab, m)]
    tic = time.time()
    with Pool(a.jobs) as pool:
        R = pool.map(process, jobs, chunksize=1)
    print(f"processed {len(R)} trials of {a.subjects} in {time.time() - tic:.1f} s "
          f"(physics_layer imported: {G.PHYSICS_LAYER_IMPORTED})")

    # ---------------------------------------------------------------- (1) contacts
    print("\n(1) plate contacts (vy > 20 N for >= 50 ms) and foot (>= 90 % of frames nearer)")
    lines = []
    tot = collections.Counter()
    mixed_where = collections.Counter()
    opp_where = collections.Counter()
    plate_foot = collections.defaultdict(collections.Counter)
    nan_frames = nan_contacts = contact_frames = 0
    for r in R:
        per = collections.defaultdict(collections.Counter)
        for c in r["contacts"]:
            per[c["plate"]][c["foot"]] += 1
            plate_foot[(r["ab"], r["mode"], c["plate"])][c["foot"]] += 1
            tot[c["foot"]] += 1
            contact_frames += c["i1"] - c["i0"]
            nan_frames += c["n_marker_nan"]
            nan_contacts += c["n_marker_nan"] > 0
            key = (r["ab"], r["cond"], c["plate"])
            if c["foot"] == "mixed":
                mixed_where[key] += 1
            elif c["foot"] != r["sides"][c["plate"]]:
                opp_where[key] += 1
                tot["opposite"] += 1
        desc = " | ".join(f"{p} " + " ".join(f"{f}{k}" for f, k in sorted(per[p].items()))
                          for p in r["plates"] if per[p])
        sides = "".join(r["sides"][p] for p in r["plates"])
        lines.append(f"{r['ab']}\t{r['mode']}\t{r['stem']}\tauthors_sides={sides}\t{desc}")
    with open(os.path.join(a.out, "contacts_per_trial.tsv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  {sum(tot[f] for f in ('r', 'l', 'mixed'))} contacts: right {tot['r']}, left {tot['l']}, "
          f"mixed {tot['mixed']}; assigned to the other foot than the authors' trial side: "
          f"{tot['opposite']} (per-trial table: {a.out}/contacts_per_trial.tsv)")
    print("  plate x foot per subject/mode:")
    for (ab, m, p), c in sorted(plate_foot.items()):
        print(f"    {ab} {m:11s} {p:12s} " + ", ".join(f"{f}:{k}" for f, k in sorted(c.items())))
    print("  mixed contacts by subject/condition/plate:", dict(sorted(mixed_where.items())))
    print("  other-foot-than-authors contacts by subject/condition/plate:", dict(sorted(opp_where.items())))
    bad_trials = collections.defaultdict(set)
    for r in R:
        for c in r["contacts"]:
            if c["foot"] == "mixed" or (c["foot"] != r["sides"][c["plate"]]):
                bad_trials[(r["ab"], r["cond"], c["plate"])].add(r["stem"])
    n_by_cond = collections.Counter((r["ab"], r["cond"]) for r in R)
    for (ab, cond, p), s in sorted(bad_trials.items()):
        print(f"    {ab} {cond} {p}: {len(s)} of {n_by_cond[(ab, cond)]} trials")
    ab06_r5 = {(ab, cond, p) for (ab, cond, p) in bad_trials if ab == "AB06" and cond == "ramp_5" and p == "FP3"}
    ab09_r = sum(len(s) for (ab, cond, p), s in bad_trials.items() if ab == "AB09" and cond.startswith("ramp") and p == "FP3")
    n09r = sum(1 for r in R if r["ab"] == "AB09" and r["mode"] == "ramp")
    if "AB06" in a.subjects and "ramp" in a.modes:
        check(bool(ab06_r5), "AB06 ramp_5 FP3 has double-strike (mixed/other-foot) contacts")
    if "AB09" in a.subjects and "ramp" in a.modes:
        print(f"    AB09 ramp trials with an FP3 double strike: {ab09_r} of {n09r}")
    other = {k: v for k, v in bad_trials.items()
             if not ((k[0] == "AB06" and k[1] == "ramp_5" and k[2] == "FP3") or (k[0] == "AB09" and k[1].startswith("ramp") and k[2] == "FP3"))}
    print(f"  double strikes outside AB06 ramp_5 FP3 / AB09 ramp FP3: "
          f"{ {k: len(v) for k, v in sorted(other.items())} }")
    print(f"  marker NaN during contacts: {nan_frames} of {contact_frames} contact frames, "
          f"{nan_contacts} contacts affected")
    mfr = np.array([max(c["frac_right"], c["frac_left"]) for r in R for c in r["contacts"] if c["foot"] != "mixed"])
    mmx = np.array([max(c["frac_right"], c["frac_left"]) for r in R for c in r["contacts"] if c["foot"] == "mixed"])
    print(f"  assignment margin, r/l contacts: nearer-foot fraction 1.00 in {np.mean(mfr == 1):.3f}, "
          f">= 0.99 in {np.mean(mfr >= 0.99):.3f}, 0.90-0.95 in {np.sum(mfr < 0.95)} contacts; mixed contacts' "
          f"larger fraction: {np.round(np.sort(mmx), 2).tolist()}")
    lc = [r["label_clock"] for r in R if r["mode"] != "treadmill"]
    check(max(lc) < 1e-9 if lc else True, f"labels Header equals the ik Header in every overground trial (max |dt| {max(lc) if lc else 0:.1e} s)")

    # ---------------------------------------------------------------- (2) treadmill
    TM = [r for r in R if r["mode"] == "treadmill"]
    if TM:
        print("\n(2) treadmill")
        exc = [(r["ab"], r["stem"], c["plate"], round(c["t0"], 3), c["foot"], round(c["frac_right"], 2),
                round(c["peak_vy"])) for r in TM for c in r["contacts"]
               if (c["plate"] == "Treadmill_R" and c["foot"] != "r") or (c["plate"] == "Treadmill_L" and c["foot"] != "l")]
        nR = sum(1 for r in TM for c in r["contacts"] if c["plate"] == "Treadmill_R")
        nL = sum(1 for r in TM for c in r["contacts"] if c["plate"] == "Treadmill_L")
        print(f"  Treadmill_R contacts {nR}, Treadmill_L contacts {nL}; exceptions (R not right / L not left): {len(exc)}")
        for e in exc[:20]:
            print("    ", e)
        check(sum(r[0]["mixed"] for r in TM) == 0, "no mixed treadmill frames (known = every frame)")
        for ab in a.subjects:
            dts, dto, unm = [], [], 0
            nstr = 0
            for r in TM:
                if r["ab"] != ab:
                    continue
                on, of = r["onsets"], r["offsets"]
                for th in r["gc_hs"]:
                    nstr += 1
                    if on.size == 0:
                        unm += 1
                        continue
                    j = np.argmin(np.abs(on - th))
                    if abs(on[j] - th) <= 0.2:
                        dts.append((th - on[j]) * 1e3)
                    else:
                        unm += 1
                for th in r["gc_to"]:
                    if of.size:
                        j = np.argmin(np.abs(of - th))
                        if abs(of[j] - th) <= 0.2:
                            dto.append((th - of[j]) * 1e3)
            dts, dto = np.array(dts), np.array(dto)
            if dts.size:
                print(f"  {ab}: {nstr} gcRight HeelStrike resets, matched {dts.size} (unmatched {unm}); "
                      f"dt = HS - stance_r onset: median {np.median(dts):+.1f} ms, max |dt| {np.max(np.abs(dts)):.1f} ms, "
                      f"pct5/95 {pct(dts, 5):+.1f}/{pct(dts, 95):+.1f} ms; ToeOff - stance_r end: median "
                      f"{np.median(dto):+.1f} ms, max |dt| {np.max(np.abs(dto)):.1f} ms")
        sub = [r["sub_rms"] for r in TM]
        print(f"  Treadmill_R vy outside its contacts (zeroed here, kept by the authors' ID): RMS median "
              f"{np.median(sub):.1f} N, max |vy| {max(r['sub_max'] for r in TM):.1f} N")

    # ---------------------------------------------------------------- (3) masks
    print("\n(3) valid-frame mask vs released id NaN (any of the 3 target moments)")
    rows = []
    for tol in TOLS:
        print(f"  gap_tol = {tol} {'(A1 as written)' if tol == 0 else '(A2.1 as worded)'}")
        for m in a.modes:
            for ab in a.subjects + ["all"]:
                rr = [r for r in R if r["mode"] == m and (ab == "all" or r["ab"] == ab)]
                if not rr:
                    continue
                n = sum(r["n"] for r in rr)
                v = sum(r[tol]["valid"] for r in rr)
                sv = sum(r[tol]["stance_valid"] for r in rr)
                ct = [sum(r[tol][k] for r in rr) for k in ("vf", "vn", "if_", "in_")]
                print(f"    {m:11s} {ab:4s} trials {len(rr):3d} frames {n:7d}: valid {v / n:.3f}, stance within valid "
                      f"{sv / max(v, 1):.3f}; valid&finite {ct[0] / n:.3f} valid&NaN {ct[1] / n:.4f} "
                      f"invalid&finite {ct[2] / n:.3f} invalid&NaN {ct[3] / n:.3f}  (counts {ct})")
            rr = [r for r in R if r["mode"] == m]
            worst = sorted(rr, key=lambda r: -r[tol]["vn"])[:3]
            print(f"      worst valid&NaN: " + "; ".join(f"{r['ab']} {r['stem']} {r[tol]['vn']} fr" for r in worst))
            worst2 = sorted(rr, key=lambda r: -r[tol]["if_"] / r["n"])[:3]
            print(f"      most invalid&finite: " + "; ".join(f"{r['ab']} {r['stem']} {r[tol]['if_'] / r['n']:.2f}" for r in worst2))
        for r in R:
            rows.append("\t".join(str(x) for x in (tol, r["ab"], r["mode"], r["stem"], r["n"], r[tol]["valid"],
                                                  r[tol]["stance_valid"], r[tol]["vf"], r[tol]["vn"], r[tol]["if_"],
                                                  r[tol]["in_"], r[tol]["mixed"], r[tol]["gap"], r[tol]["tolerated"])))
    with open(os.path.join(a.out, "mask_per_trial.tsv"), "w") as fh:
        fh.write("gap_tol\tsubject\tmode\tstem\tn\tvalid\tstance_valid\tvalid_finite\tvalid_nan\tinvalid_finite"
                 "\tinvalid_nan\tmixed\tgap\ttolerated\n" + "\n".join(rows) + "\n")
    check(all(r[t]["wfilt_ok"] for r in R for t in TOLS), "w_filt finite on every valid frame")
    nonTM = [r for r in R if r["mode"] != "treadmill"]
    if nonTM:
        gfr = sum(r[0]["gap"] for r in nonTM)
        tfr = sum(r[25]["tolerated"] for r in nonTM)
        print(f"  overground gap frames (marker on ground, no right plate, not mixed): {gfr}; "
              f"of them tolerated with gap_tol=25: {tfr}")
        for tol in TOLS:
            full = sum(1 for r in nonTM for p in r[tol]["peaks"] if p[1])
            anyv = sum(len(r[tol]["peaks"]) for r in nonTM)
            nrc = sum(1 for r in nonTM for c in r["contacts"] if c["foot"] == "r")
            print(f"  gap_tol={tol}: right plate contacts {nrc}; with >= 1 valid stance frame {anyv}; "
                  f"entirely valid {full}")

    # ---------------------------------------------------------------- (4) force peaks
    print("\n(4) right vertical force peak per right contact over its valid stance frames [body weights]")
    try:
        import opensim as osim
        osim.Logger.setLevelString("Error")
        mm = {}
        for ab in a.subjects:
            mdl = osim.Model(C.model_path(ab))
            mm[ab] = mdl.getTotalMass(mdl.initSystem())
        print("  BW from SubjectInfo mass; OpenSim model mass / SubjectInfo mass: "
              + ", ".join(f"{ab} {mm[ab]:.2f}/{info.loc[ab, 'mass_kg']:.2f} kg" for ab in a.subjects)
              + " (model-mass BW = SubjectInfo BW x SubjectInfo/model mass)")
    except Exception as exc:  # opensim missing
        print("  (model mass unavailable:", exc, ")")
    for tol in TOLS:
        print(f"  gap_tol = {tol}")
        for m in a.modes:
            for ab in a.subjects:
                rr = [r for r in R if r["mode"] == m and r["ab"] == ab]
                if not rr:
                    continue
                mi = float(info.loc[ab, "mass_kg"])
                pk = np.array([p[0] for r in rr for p in r[tol]["peaks"]]) / (mi * G9)
                pkf = np.array([p[0] for r in rr for p in r[tol]["peaks"] if p[1]]) / (mi * G9)
                if pk.size:
                    lo = [(r["stem"], p[2], round(p[3], 2), round(p[0] / (mi * G9), 2)) for r in rr for p in r[tol]["peaks"]
                          if p[1] and not (0.8 <= p[0] / (mi * G9) <= 1.6)]
                    print(f"    {m:11s} {ab} SubjectInfo {mi:.1f} kg: contacts {pk.size}: min {pk.min():.2f} "
                          f"median {np.median(pk):.2f} max {pk.max():.2f}; entirely valid {pkf.size}: "
                          f"min {pkf.min() if pkf.size else np.nan:.2f} median {np.median(pkf) if pkf.size else np.nan:.2f} "
                          f"max {pkf.max() if pkf.size else np.nan:.2f}; entirely-valid outside 0.8-1.6 BW: {len(lo)} {lo[:4]}")

    # ---------------------------------------------------------------- (5) extras
    print("\n(5) extras")
    ed = np.array([e for r in R for e in r["edges"]])
    if ed.size:
        print(f"  right contacts cut by the trial start/end (excluded here): {sum(r['cut'] for r in R)}")
        print(f"  20 N step: vy at the first/last frame of right contacts median {np.median(ed[:, 0]):.1f}/"
              f"{np.median(ed[:, 1]):.1f} N, 95th pct {pct(ed[:, 0], 95):.1f}/{pct(ed[:, 1], 95):.1f} N, "
              f"max {ed[:, 0].max():.1f}/{ed[:, 1].max():.1f} N")
    comb = 0
    for r in R:
        cc = [c for c in r["contacts"] if c["plate"] == "Combined"]
        for c in cc:
            for d in r["contacts"]:
                if d["plate"] != "Combined" and d["i0"] < c["i1"] and d["i1"] > c["i0"] and d["foot"] == c["foot"]:
                    comb += 1
    print(f"  Combined contacts overlapping a same-foot contact on another plate: {comb}")
    same = 0
    for r in R:
        rc = [c for c in r["contacts"] if c["foot"] == "r"]
        for i, c in enumerate(rc):
            for d in rc[i + 1:]:
                if d["plate"] != c["plate"] and d["i0"] < c["i1"] and d["i1"] > c["i0"]:
                    same += 1
    print(f"  overlapping right contacts on two plates (summed in w_raw): {same}")
    for tm in (True, False):
        tt = [r[0]["t_proc"] for r in R if (r["mode"] == "treadmill") == tm]
        nn = [r["n"] for r in R if (r["mode"] == "treadmill") == tm]
        if tt:
            print(f"  processing time per trial ({'treadmill' if tm else 'overground'}, contacts + right_wrench + "
                  f"valid_mask, excluding loading): median {np.median(tt) * 1e3:.0f} ms, max {np.max(tt) * 1e3:.0f} ms "
                  f"(median {int(np.median(nn))} frames)")
    check(max(r[0]["t_proc"] for r in R) < 1.0, "every trial processes in < 1 s")
    am = [r["authors_mask_match"] for r in R if "authors_mask_match" in r]
    if am:
        same = sum(1 for x in am if x.all())
        fr = sum(int(x.sum()) for x in am) / sum(x.size for x in am)
        check(same == len(am), f"authors' NaN mask rebuilt from foot_on_ground_markers (RemoveInvalidRegions.m) "
                               f"equals the released id NaN mask: {same}/{len(am)} overground trials, "
                               f"{100 * fr:.4f} % of frames")
    fsr_all_on = sum(1 for r in R if r["mode"] != "treadmill" and r[0]["gap"] == r["n"])
    check(fsr_all_on == 0, "marker rule found swings in every overground trial")

    if a.closure:
        print("\n(6) K1-style preview with physics_layer (valid & released-finite frames; not the K1 gate)")
        with Pool(min(a.jobs, 10)) as pool:
            K = pool.map(closure, jobs, chunksize=4)
        print("    RMSE in N m and % of the released-moment RMS over the same frames (hip, knee, ankle).")
        print("    ours = filt6(tau0 + B w_raw); target = tau0 + B w_filt (OpenSim coordinate filter);")
        print("    target_vicon = same with the Vicon.Filter design; authors = filt6(tau0 + B w) with the")
        print("    authors' per-trial plate sides and unthresholded plate data (RUN_OSIM.m:27-33).")
        for bugset in (False, True):
            print(f"  trials {'WITH' if bugset else 'without'} a contact on a plate the authors gave to the other foot:")
            for m in a.modes:
                for ab in a.subjects:
                    kk = [k for k in K if k["mode"] == m and k["ab"] == ab and k["n"] and k["bug"] == bugset]
                    if not kk:
                        continue
                    rf = np.vstack([k["ref"] for k in kk])
                    den = np.sqrt(np.mean(rf ** 2, 0))
                    txt = []
                    for nm, key in (("ours", "e_raw"), ("target", "e_tgt"), ("target_vicon", "e_tgv"),
                                    ("authors", "e_aut")):
                        e = np.vstack([k[key] for k in kk])
                        r_ = np.sqrt(np.mean(e ** 2, 0))
                        txt.append(f"{nm} {np.round(r_, 2)} = {np.round(100 * r_ / den, 1)} %")
                    print(f"    {m:11s} {ab} trials {len(kk):3d} frames {rf.shape[0]:7d}: " + "; ".join(txt))
        print("\n(7) vertical force-balance check (proposed A4) as convert_trial.py runs it: part (i) "
              "force_balance frames, part (ii) whole right contacts (partial_contacts, "
              f"{G.PARTIAL_BW} BW for >= {G.PARTIAL_MIN} frames)")
        for m in a.modes:
            for ab in a.subjects:
                kk = [k for k in K if k["mode"] == m and k["ab"] == ab]
                if not kk:
                    continue
                v0 = sum(k["bal"]["valid0"] for k in kk)
                vi = sum(k["bal"]["valid_i"] for k in kk)
                v1 = sum(k["bal"]["valid"] for k in kk)
                lost = collections.Counter()
                lost2 = collections.Counter()
                plab = collections.Counter()
                for k in kk:
                    lost.update(k["bal"]["lost_labels"])
                    lost2.update(k["bal"]["lost_ii_labels"])
                    plab.update(k["bal"]["part_labels"])
                rv = np.concatenate([k["bal"]["res_valid"] for k in kk])
                print(f"    {m:11s} {ab}: (i) unbalanced {sum(k['bal']['n_unb'] for k in kk)} frames in "
                      f"{sum(k['bal']['runs'] for k in kk)} runs ({sum(1 for k in kk if k['bal']['runs'])} trials); "
                      f"(ii) partial contacts {sum(k['bal']['part_runs'] for k in kk)} ({sum(k['bal']['n_part'] for k in kk)} "
                      f"frames, {dict(plab)}); valid A1/A2 {v0} -> (i) {vi} -> (i)+(ii) {v1} (-{v0 - v1}, "
                      f"{100 * (v0 - v1) / max(v0, 1):.2f} %; (ii) alone -{vi - v1}), lost by label "
                      f"{dict(lost.most_common(4))}, by (ii) {dict(lost2.most_common(3))}; |resid| over remaining "
                      f"checked valid frames: p99 {pct(np.abs(rv), 99):.3f}, max "
                      f"{np.max(np.abs(rv)) if rv.size else np.nan:.3f} BW")
        check(all(k["bal"]["same_w_raw"] and k["bal"]["a2_unchanged"] and k["bal"]["i_unchanged"]
                  and k["bal"]["only_removes"] for k in K),
              "balance check changes only the mask: w_raw and known_a2 equal the no-check call, part (i) is "
              "unchanged by part (ii), valid only shrinks (A1/A2 -> (i) -> (i)+(ii))")
        ep = [k["bal"]["episode"] for k in K if "episode" in k["bal"]]
        if ep:
            check(ep[0] == (True, True, True), f"AB09 levelground_ccw_slow_01_02 {BALANCE_EPISODE[3]}-"
                  f"{BALANCE_EPISODE[4]} s (right foot partly off FP5): valid under A1/A2 {ep[0][0]}, unknown "
                  f"with the balance check {ep[0][1]}, invalid {ep[0][2]}")
        ep2 = [k["bal"]["episode2"] for k in K if "episode2" in k["bal"]]
        if ep2:
            check(ep2[0] == (True, True, True), f"AB09 levelground_ccw_slow_01_02 {PARTIAL_EPISODE[3]}-"
                  f"{PARTIAL_EPISODE[4]} s (end of the same FP5 contact): valid with part (i) only {ep2[0][0]}, "
                  f"in a whole contact made unknown by part (ii) {ep2[0][1]}, invalid {ep2[0][2]}")
    print("\nFAILURES:", FAILURES if FAILURES else "none")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
