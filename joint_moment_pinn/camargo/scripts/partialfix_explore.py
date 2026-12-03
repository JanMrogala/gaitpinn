#!/usr/bin/env python3
"""Exploration for the 2026-10-20 round-2 mask fix (whole-contact rule for partial right plate contacts).

    python -I partialfix_explore.py [--subjects AB06 AB09 AB10] [--workers 10] [--out DIR]

Scratch output only.  Uses the converted npz (tau0[pelvis_ty], p_ref, label, known, valid) and the raw
fp/markers (camargo_io).  For each trial it
  (1) recomputes the current mask with grf_wrench.right_wrench(demand_y=...) and checks it against the npz;
  (2) applies the candidate whole-contact rule (implemented here exactly as it will go into grf_wrench) at
      0.10 / 0.15 / 0.20 BW;
  (3) replicates the K1 verifier's 'provably partial right contacts' computation (k1_closure.analyse) line by
      line with the verifier's own helpers and compares the two per trial (masks and counts).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
from scipy.ndimage import minimum_filter1d  # noqa: E402

import camargo_io as C  # noqa: E402
import grf_wrench as G  # noqa: E402
import k1_closure as K  # noqa: E402  (verifier helpers, read-only use)

G0 = 9.80665
OUT = ("/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/bd10f5e8-12ec-461b-bca9-3690b9a0c708/"
       "scratchpad/partialfix")
THRS = (0.10, 0.15, 0.20)


# ----------------------------------------------------------------------------- candidate (module) code
def near(mask, m):
    """True where a True frame of mask lies within |i - j| < m (k1_closure._near_any)."""
    mask = np.asarray(mask, bool)
    n = mask.size
    c = np.concatenate([[0], np.cumsum(mask)])
    lo = np.clip(np.arange(n) - (m - 1), 0, n)
    hi = np.clip(np.arange(n) + m, 0, n)
    return (c[hi] - c[lo]) > 0


def low_marker(markers, t, name, h=0.03, win=401):
    y = G._markers_on(markers, t, [f"{name}_y"])[:, 0] / 1000.0
    yy = np.where(np.isfinite(y), y, np.inf)
    with np.errstate(invalid="ignore"):
        return (y - minimum_filter1d(yy, size=win, mode="nearest")) < h


def left_airborne(markers, t, fsr_l, on_plate_l, mixed, treadmill, margin=10):
    lh = low_marker(markers, t, "L_Heel")
    if treadmill:
        air = ~on_plate_l & ~mixed & ~(lh | low_marker(markers, t, "L_Toe_Tip"))
    else:
        air = ~fsr_l & ~on_plate_l & ~mixed & ~lh
    return air & ~near(~air, margin)


def partial_contacts(demand_y, fy_r, known_r, on_plate_r, l_air, dt, bw, thr, nmin=20):
    ff, _ = G.filter_known_segments(np.asarray(fy_r, float)[:, None], known_r, dt, 6.0, "vicon", min_len=nmin)
    res = (np.asarray(demand_y, float) - ff[:, 0]) / bw
    fin = np.isfinite(res)
    with np.errstate(invalid="ignore"):
        sus = G._long_runs(on_plate_r & l_air & fin & (res > thr), nmin)
    part = np.zeros(on_plate_r.size, bool)
    for a, b in zip(*G._runs(on_plate_r)):
        if sus[a:b].any():
            part[a:b] = True
    return part, res, sus


# ----------------------------------------------------------------------------- per trial
def job(args):
    ab, mode, stem = args
    try:
        tic = time.perf_counter()
        z = K.load_npz(ab, mode, stem)
        tr = C.load_trial(ab, mode, stem)
        t = tr["t"]
        n = t.size
        dt = float(np.median(np.diff(t)))
        names = [str(x) for x in z["coord_names"]]
        tp_y = z["tau0"][:, names.index("pelvis_ty")].astype(float)
        mass = float(z["mass_model"])
        BW = mass * G0
        p_ref = z["p_ref"].astype(float)
        label = z["label"].astype(str)
        fp, mk = tr["fp"], tr["markers"]
        treadmill = mode == "treadmill"
        test_cond = bool((mode == "ramp" and abs(float(z["incline_deg"]) - 18.0) < 1e-9)
                         or (mode == "stair" and abs(float(z["stair_in"]) - 7.0) < 1e-9))
        fpd = G.plates_at(fp, t)
        cons = G.plate_contacts(fp, mk, t, fpd=fpd)
        rw = G.right_wrench(fp, mk, t, p_ref, mode=mode, contacts=cons, demand_y=tp_y, body_weight=BW)
        out = dict(ab=ab, mode=mode, stem=stem, n=n, test_cond=test_cond,
                   chk_known=bool(np.array_equal(rw["known_filt"], z["known"])),
                   chk_valid=bool(np.array_equal(G.valid_mask(rw["known_filt"], tr["label"], t), z["valid"])),
                   n_valid=int(z["valid"].sum()))
        on_r, on_l, mixed = rw["on_plate_r"], rw["on_plate_l"], rw["mixed"]
        ka2, unb = rw["known_a2"], rw["unbalanced"]
        fsr_l = rw["fsr_l"]
        l_air = left_airborne(mk, t, fsr_l, on_l, mixed, treadmill)
        # ---- verifier replica (k1_closure.analyse lines 438-449, 765-825)
        lgr = np.zeros(n, bool)
        lgr_heel = np.zeros(n, bool)
        for nm in ("L_Heel", "L_Toe_Tip"):
            y = K.marker_xyz(mk, t, nm)[:, 1]
            yy = np.where(np.isfinite(y), y, np.inf)
            low = (y - minimum_filter1d(yy, size=401, mode="nearest")) < 0.03
            lgr |= low
            if nm == "L_Heel":
                lgr_heel = low
        mr, ml = K.foot_mid(mk, t, "r"), K.foot_mid(mk, t, "l")
        kcons = K.contacts_of(fpd, mr, ml)
        my_on_r = np.zeros(n, bool)
        my_on_l = np.zeros(n, bool)
        my_mixed = np.zeros(n, bool)
        FR = np.zeros((n, 3))
        for c in kcons:
            a, b = c["i0"], c["i1"]
            if c["foot"] == "r":
                my_on_r[a:b] = True
                FR[a:b] += fpd[c["plate"]][0][a:b]
            elif c["foot"] == "l":
                my_on_l[a:b] = True
            else:
                my_mixed[a:b] = True
        if treadmill:
            l_air_v = ~my_on_l & ~lgr
        else:
            l_air_v = ~fsr_l & ~my_on_l & ~lgr_heel
        l_air_m = l_air_v & ~K._near_any(~l_air_v, 10)
        res1_pre = (tp_y - K.vicon_filter(np.where(ka2, FR[:, 1], np.nan), dt)) / BW
        ssp = my_on_r & l_air_m & np.isfinite(res1_pre)
        edge = (t - t[0] < K.EDGE_S - 1e-6) | (t[-1] - t < K.EDGE_S - 1e-6)
        idle = label == "idle"
        out["l_air_eq"] = bool(np.array_equal(l_air, l_air_m))
        out["l_air_ndiff"] = int((l_air != l_air_m).sum())
        out["on_eq"] = bool(np.array_equal(my_on_r, on_r) and np.array_equal(my_mixed, mixed))
        per = {}
        for thr in THRS:
            sus_v = K._long_runs(ssp & (np.where(np.isfinite(res1_pre), res1_pre, 0.0) > thr), 20)
            drop_v = np.zeros(n, bool)
            for a_, b_ in zip(*K.runs(my_on_r)):
                if sus_v[a_:b_].any():
                    drop_v[a_:b_] = True
            kX = K._drop_short(ka2 & ~unb & ~drop_v, 2 * K.MARGIN + 1)
            vX = kX & ~K._near_any(~kX, K.MARGIN) & ~edge & ~idle
            # candidate module rule
            part, res, sus = partial_contacts(tp_y, rw["w_raw"][:, 1], ka2, on_r, l_air, dt, BW, thr)
            kn = ka2 & ~unb & ~part
            _, kf = G.filter_known_segments(np.zeros((n, 1)), kn, dt, 6.0, "opensim", min_len=51)
            vnew = G.valid_mask(kf, tr["label"], t)
            cl = []
            for a_, b_ in zip(*G._runs(on_r)):
                if part[a_:b_].any():
                    s_ = sus[a_:b_]
                    pls = sorted({c["plate"] for c in cons if c["foot"] == "r" and c["i0"] < b_ and c["i1"] > a_})
                    cl.append(dict(t0=float(t[a_]), t1=float(t[b_ - 1]), nfr=int(b_ - a_), plates=",".join(pls),
                                   label=K._majority(label[a_:b_]), valid_in=int(z["valid"][a_:b_].sum()),
                                   sus_fr=int(s_.sum()), ss_fr=int((on_r & l_air)[a_:b_].sum()),
                                   res_max=float(np.nanmax(res[a_:b_][(on_r & l_air)[a_:b_]])),
                                   unb_fr=int(unb[a_:b_].sum())))
            per[f"{thr:.2f}"] = dict(
                eq_drop=bool(np.array_equal(part, drop_v)), eq_valid=bool(np.array_equal(vnew, vX)),
                ndiff_valid=int((vnew != vX).sum()),
                n_contacts=len(cl), n_contacts_v=int(len(set(K.runs(drop_v)[0]))),
                valid_in=int(sum(c["valid_in"] for c in cl)),
                lost=int((z["valid"] & ~vnew).sum()), lost_v=int((z["valid"] & ~vX).sum()),
                gained=int((vnew & ~z["valid"]).sum()),
                lost_stance=int((z["valid"] & ~vnew & rw["stance_r"]).sum()),
                lost_labels={str(k): int(v) for k, v in zip(*np.unique(label[z["valid"] & ~vnew], return_counts=True))},
                contacts=cl, n_valid_new=int(vnew.sum()))
        out["per"] = per
        # remaining single-support deficits (0.15 rule) in the new valid frames, verifier's res definition (A3 mask)
        part15, res15, _ = partial_contacts(tp_y, rw["w_raw"][:, 1], ka2, on_r, l_air, dt, BW, 0.15)
        kn = ka2 & ~unb & ~part15
        _, kf = G.filter_known_segments(np.zeros((n, 1)), kn, dt, 6.0, "opensim", min_len=51)
        vnew = G.valid_mask(kf, tr["label"], t)
        out["mod_eq_cand"] = bool(np.array_equal(rw["known_filt"], kf) and np.array_equal(rw["partial"], part15))
        Fy_r = K.vicon_filter(np.where(kf, FR[:, 1], np.nan), dt)
        ss = vnew & my_on_r & l_air_m & np.isfinite(Fy_r)
        res1 = (tp_y - Fy_r) / BW
        rem = []
        for thr in (0.20, 0.15, 0.10):
            for a_, b_ in zip(*K.runs(ss & (res1 > thr))):
                if b_ - a_ >= 20:
                    rem.append((thr, float(t[a_]), float(t[b_ - 1]), int(b_ - a_), float(np.max(res1[a_:b_])),
                                K._majority(label[a_:b_])))
        out["rem"] = rem
        out["ss_n"] = int(ss.sum())
        out["ss_res"] = res1[ss].astype(float).round(4).tolist()
        # regression windows
        for key, (ab_, m_, s_, t0, t1) in {"ab10_cwfast": ("AB10", "levelground", "levelground_cw_fast_01_03", 52.725, 52.80),
                                           "ab09_ccwslow": ("AB09", "levelground", "levelground_ccw_slow_01_02", 50.56, 50.60)}.items():
            if (ab, mode, stem) == (ab_, m_, s_):
                sel = (t >= t0 - 1e-9) & (t <= t1 + 1e-9)
                out[key] = dict(valid_now=int(z["valid"][sel].sum()), valid_new=int(vnew[sel].sum()), n=int(sel.sum()))
        out["sec"] = time.perf_counter() - tic
        return out, ""
    except Exception as exc:  # noqa: BLE001
        return dict(ab=ab, mode=mode, stem=stem, error=repr(exc)), traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=["AB06", "AB09", "AB10"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    jobs = [(ab, m, s) for ab in a.subjects for m in C.MODES for s in C.list_trials(ab, m)]
    jobs.sort(key=lambda j: j[1] != "treadmill")
    tic = time.time()
    from multiprocessing import get_context
    R, errs = [], []
    with get_context("fork").Pool(a.workers) as pool:
        for r, tb in pool.imap_unordered(job, jobs, chunksize=1):
            if tb:
                errs.append((r, tb))
                print("ERROR", r, tb, flush=True)
            else:
                R.append(r)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "explore.json"), "w") as fh:
        json.dump(R, fh, default=float)
    print(f"{len(R)} trials, {len(errs)} errors, {time.time() - tic:.0f} s")
    print(f"module (A3 i+ii, default partial_bw) == candidate at 0.15: {sum(r.get('mod_eq_cand', False) for r in R)}/{len(R)}")
    print(f"current module mask == npz: known {sum(r['chk_known'] for r in R)}/{len(R)}, "
          f"valid {sum(r['chk_valid'] for r in R)}/{len(R)}; contacts == verifier's {sum(r['on_eq'] for r in R)}/{len(R)}; "
          f"left-airborne == verifier's {sum(r['l_air_eq'] for r in R)}/{len(R)} "
          f"(differing frames {sum(r['l_air_ndiff'] for r in R)})")
    nval = {m: sum(r["n_valid"] for r in R if r["mode"] == m) for m in C.MODES}
    for thr in THRS:
        k = f"{thr:.2f}"
        P = [r["per"][k] for r in R]
        print(f"\nthreshold {k} BW: candidate == verifier replica: drop {sum(p['eq_drop'] for p in P)}/{len(P)}, "
              f"valid {sum(p['eq_valid'] for p in P)}/{len(P)} (differing frames {sum(p['ndiff_valid'] for p in P)})")
        labs = {}
        for r in R:
            for c in r["per"][k]["contacts"]:
                labs[c["label"]] = labs.get(c["label"], 0) + 1
        print(f"  contacts {sum(p['n_contacts'] for p in P)} {labs}, valid frames inside {sum(p['valid_in'] for p in P)}; "
              f"lost {sum(p['lost'] for p in P)} (verifier replica {sum(p['lost_v'] for p in P)}), "
              f"gained {sum(p['gained'] for p in P)}, lost in right stance {sum(p['lost_stance'] for p in P)}")
        for m in C.MODES:
            lm = sum(r["per"][k]["lost"] for r in R if r["mode"] == m)
            lt = sum(r["per"][k]["lost"] for r in R if r["mode"] == m and r["test_cond"])
            print(f"    {m:11s} lost {lm} of {nval[m]} valid ({100 * lm / max(nval[m], 1):.2f} %), test-condition {lt}")
        for ab in a.subjects:
            print(f"    {ab}: lost " + ", ".join(f"{m} {sum(r['per'][k]['lost'] for r in R if r['ab'] == ab and r['mode'] == m)}"
                                         for m in C.MODES))
    print("\ncontacts flagged at 0.15 BW:")
    for r in sorted(R, key=lambda r: (r["ab"], r["mode"], r["stem"])):
        for c in r["per"]["0.15"]["contacts"]:
            print(f"  {r['ab']} {r['stem']:30s} {c['t0']:8.3f}-{c['t1']:8.3f} s {c['nfr']:4d} fr {c['plates']:8s} "
                  f"{c['label']:12s} valid_in {c['valid_in']:4d} sus {c['sus_fr']:3d} ss {c['ss_fr']:3d} "
                  f"res_max {c['res_max']:+.3f} A3 {c['unb_fr']}")
    rem = [(r["ab"], r["stem"]) + tuple(x) for r in R for x in r["rem"]]
    print(f"\nremaining single-support runs (verifier res1 on the new mask) >= 20 frames: "
          f"> 0.20: {sum(1 for x in rem if x[2] == 0.20)}, > 0.15: {sum(1 for x in rem if x[2] == 0.15)}, "
          f"> 0.10: {sum(1 for x in rem if x[2] == 0.10)}")
    for x in rem:
        print("   ", x)
    ss = np.concatenate([np.asarray(r["ss_res"]) for r in R if r["ss_res"]])
    print(f"single-support residual on the new valid frames: n {ss.size}, median {np.median(ss):+.3f}, "
          f"p95 {np.percentile(ss, 95):+.3f}, p99 {np.percentile(ss, 99):+.3f}, max {ss.max():+.3f}")
    for key in ("ab10_cwfast", "ab09_ccwslow"):
        for r in R:
            if key in r:
                print(f"regression {key}: {r[key]}")
    return 0


def probe(ab, mode, stem, t0, t1, step=1):
    """Per-frame table around a window: plates, left-foot state, residuals, masks."""
    z = K.load_npz(ab, mode, stem)
    tr = C.load_trial(ab, mode, stem)
    t = tr["t"]
    n = t.size
    dt = float(np.median(np.diff(t)))
    names = [str(x) for x in z["coord_names"]]
    tp_y = z["tau0"][:, names.index("pelvis_ty")].astype(float)
    BW = float(z["mass_model"]) * G0
    fp, mk = tr["fp"], tr["markers"]
    treadmill = mode == "treadmill"
    fpd = G.plates_at(fp, t)
    cons = G.plate_contacts(fp, mk, t, fpd=fpd)
    rw = G.right_wrench(fp, mk, t, z["p_ref"].astype(float), mode=mode, contacts=cons, demand_y=tp_y, body_weight=BW)
    on_r, on_l, mixed = rw["on_plate_r"], rw["on_plate_l"], rw["mixed"]
    l_air = left_airborne(mk, t, rw["fsr_l"], on_l, mixed, treadmill)
    part, res, sus = partial_contacts(tp_y, rw["w_raw"][:, 1], rw["known_a2"], on_r, l_air, dt, BW, 0.15)
    yh = G._markers_on(mk, t, ["L_Heel_y"])[:, 0] / 1000.0
    yt = G._markers_on(mk, t, ["L_Toe_Tip_y"])[:, 0] / 1000.0
    yhr = G._markers_on(mk, t, ["R_Heel_y"])[:, 0] / 1000.0
    ytr = G._markers_on(mk, t, ["R_Toe_Tip_y"])[:, 0] / 1000.0
    mh = minimum_filter1d(np.where(np.isfinite(yh), yh, np.inf), size=401, mode="nearest")
    mt = minimum_filter1d(np.where(np.isfinite(yt), yt, np.inf), size=401, mode="nearest")
    lab = z["label"].astype(str)
    print("contacts in window:", [(c["plate"], c["foot"], round(c["t0"], 3), round(c["t1"], 3)) for c in cons
                                  if c["t1"] >= t0 and c["t0"] <= t1])
    print("   t      label   onR onL fsrL lair  FyR   FyL  dem/BW  r_A3   res_ss  hL-min tL-min  hR   tR  kA2 unb part kn valid")
    for k in range(n):
        if t0 - 1e-9 <= t[k] <= t1 + 1e-9 and (k % step == 0):
            fyl = sum(fpd[c["plate"]][0][k, 1] for c in cons if c["foot"] == "l" and c["i0"] <= k < c["i1"])
            print(f"{t[k]:8.3f} {lab[k][:8]:8s} {int(on_r[k])}   {int(on_l[k])}   {int(rw['fsr_l'][k]) if rw['fsr_l'] is not None else -1}    "
                  f"{int(l_air[k])}  {rw['w_raw'][k, 1]:5.0f} {fyl:5.0f}  {tp_y[k] / BW:5.2f}  {rw['balance_resid'][k]:+.3f}  "
                  f"{res[k]:+.3f}  {yh[k] - mh[k]:.3f}  {yt[k] - mt[k]:.3f}  {yhr[k]:.3f} {ytr[k]:.3f}  {int(rw['known_a2'][k])}   "
                  f"{int(rw['unbalanced'][k])}   {int(part[k])}   {int(z['known'][k])}  {int(z['valid'][k])}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "probe":
    a_ = sys.argv[2:]
    probe(a_[0], a_[1], a_[2], float(a_[3]), float(a_[4]), int(a_[5]) if len(a_) > 5 else 1)
    sys.exit(0)


def dstat_job(args):
    """Per right-contact statistic D = max over 20-frame windows of strict single support of min(res_ss)."""
    ab, mode, stem = args
    try:
        z = K.load_npz(ab, mode, stem)
        tr = C.load_trial(ab, mode, stem)
        t = tr["t"]
        n = t.size
        dt = float(np.median(np.diff(t)))
        names = [str(x) for x in z["coord_names"]]
        tp_y = z["tau0"][:, names.index("pelvis_ty")].astype(float)
        BW = float(z["mass_model"]) * G0
        fp, mk = tr["fp"], tr["markers"]
        treadmill = mode == "treadmill"
        fpd = G.plates_at(fp, t)
        cons = G.plate_contacts(fp, mk, t, fpd=fpd)
        rw = G.right_wrench(fp, mk, t, z["p_ref"].astype(float), mode=mode, contacts=cons, demand_y=tp_y, body_weight=BW)
        on_r, on_l, mixed = rw["on_plate_r"], rw["on_plate_l"], rw["mixed"]
        lab = z["label"].astype(str)
        test_cond = bool((mode == "ramp" and abs(float(z["incline_deg"]) - 18.0) < 1e-9)
                         or (mode == "stair" and abs(float(z["stair_in"]) - 7.0) < 1e-9))
        out = []
        for marg in (10, 25):
            l_air = left_airborne(mk, t, rw["fsr_l"], on_l, mixed, treadmill, margin=marg)
            _, res, _ = partial_contacts(tp_y, rw["w_raw"][:, 1], rw["known_a2"], on_r, l_air, dt, BW, 9.0)
            ss = on_r & l_air & np.isfinite(res)
            for a, b in zip(*G._runs(on_r)):
                D = -np.inf
                for s0, e0 in zip(*G._runs(ss[a:b])):
                    if e0 - s0 >= 20:
                        r_ = res[a + s0:a + e0]
                        # max over windows of min over window
                        from numpy.lib.stride_tricks import sliding_window_view
                        D = max(D, float(np.max(np.min(sliding_window_view(r_, 20), axis=1))))
                if not np.isfinite(D):
                    continue
                pls = sorted({c["plate"] for c in cons if c["foot"] == "r" and c["i0"] < b and c["i1"] > a})
                out.append(dict(ab=ab, mode=mode, stem=stem, marg=marg, t0=float(t[a]), nfr=int(b - a), D=D,
                                label=K._majority(lab[a:b]), plates=",".join(pls), test=test_cond,
                                valid_in=int(z["valid"][a:b].sum()), unb=int(rw["unbalanced"][a:b].sum()),
                                nss=int(ss[a:b].sum())))
        return out, ""
    except Exception as exc:  # noqa: BLE001
        return [], traceback.format_exc()


def dstat_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=["AB06", "AB09", "AB10"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    jobs = [(ab, m, s) for ab in a.subjects for m in C.MODES for s in C.list_trials(ab, m)]
    jobs.sort(key=lambda j: j[1] != "treadmill")
    from multiprocessing import get_context
    R = []
    with get_context("fork").Pool(a.workers) as pool:
        for r, tb in pool.imap_unordered(dstat_job, jobs, chunksize=1):
            if tb:
                print("ERROR", tb, flush=True)
            R += r
    with open(os.path.join(a.out, "dstat.json"), "w") as fh:
        json.dump(R, fh, default=float)
    print(f"{len(R)} contact rows")
    return 0


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "dstat":
    sys.exit(dstat_main(sys.argv[2:]))


_PMS = {}


def dstat_raw_job(args):
    """dstat_job without an npz: tau0[pelvis_ty] from physics_layer on the raw ik (subjects not converted)."""
    ab, mode, stem = args
    try:
        from physics_layer import PhysicsModel
        if ab not in _PMS:
            _PMS.clear()
            _PMS[ab] = PhysicsModel(C.model_path(ab))
        pm = _PMS[ab]
        tr = C.load_trial(ab, mode, stem)
        t = tr["t"]
        dt = float(np.median(np.diff(t)))
        r = pm.run_ik_table(tr["ik"], 6.0)
        tp_y = r["tau0"][:, pm.coord_names.index("pelvis_ty")]
        BW = pm.mass * float(np.linalg.norm(pm.g))
        fp, mk = tr["fp"], tr["markers"]
        treadmill = mode == "treadmill"
        fpd = G.plates_at(fp, t)
        cons = G.plate_contacts(fp, mk, t, fpd=fpd)
        rw = G.right_wrench(fp, mk, t, r["p_ref"], mode=mode, contacts=cons, demand_y=tp_y, body_weight=BW)
        on_r, on_l, mixed = rw["on_plate_r"], rw["on_plate_l"], rw["mixed"]
        lab = np.asarray([str(x) for x in tr["label"]])
        test_cond = bool((mode == "ramp" and abs(float(tr["meta"]["rampIncline"]) - 18.0) < 1e-9)
                         or (mode == "stair" and abs(float(tr["meta"]["stairHeight"]) - 7.0) < 1e-9))
        valid = G.valid_mask(rw["known_filt"], tr["label"], t)
        l_air = left_airborne(mk, t, rw["fsr_l"], on_l, mixed, treadmill, margin=10)
        _, res, _ = partial_contacts(tp_y, rw["w_raw"][:, 1], rw["known_a2"], on_r, l_air, dt, BW, 9.0)
        ss = on_r & l_air & np.isfinite(res)
        out = []
        from numpy.lib.stride_tricks import sliding_window_view
        for a, b in zip(*G._runs(on_r)):
            D = -np.inf
            for s0, e0 in zip(*G._runs(ss[a:b])):
                if e0 - s0 >= 20:
                    D = max(D, float(np.max(np.min(sliding_window_view(res[a + s0:a + e0], 20), axis=1))))
            if not np.isfinite(D):
                continue
            pls = sorted({c["plate"] for c in cons if c["foot"] == "r" and c["i0"] < b and c["i1"] > a})
            out.append(dict(ab=ab, mode=mode, stem=stem, marg=10, t0=float(t[a]), nfr=int(b - a), D=D,
                            label=K._majority(lab[a:b]), plates=",".join(pls), test=test_cond,
                            valid_in=int(valid[a:b].sum()), unb=int(rw["unbalanced"][a:b].sum()),
                            nss=int(ss[a:b].sum())))
        med = float(np.median(res[ss & valid])) if (ss & valid).any() else np.nan
        return dict(rows=out, med=med, nss=int((ss & valid).sum()), ab=ab, mode=mode, n_valid=int(valid.sum()),
                    n_valid_test=int(valid.sum()) if test_cond else 0), ""
    except Exception as exc:  # noqa: BLE001
        return dict(rows=[], ab=ab, mode=mode, err=repr(exc)), traceback.format_exc()


def dstat_raw_main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--tag", default="raw")
    a = ap.parse_args(argv)
    jobs = [(ab, m, s) for ab in a.subjects for m in C.MODES for s in C.list_trials(ab, m)]
    from multiprocessing import get_context
    R = []
    with get_context("fork").Pool(a.workers) as pool:
        for r, tb in pool.imap(dstat_raw_job, jobs, chunksize=4):
            if tb:
                print("ERROR", r.get("ab"), r.get("mode"), tb[-600:], flush=True)
            R.append(r)
    with open(os.path.join(a.out, f"dstat_{a.tag}.json"), "w") as fh:
        json.dump(R, fh, default=float)
    print(f"{sum(len(r['rows']) for r in R)} contact rows from {len(R)} trials")
    return 0


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "dstat_raw":
    sys.exit(dstat_raw_main(sys.argv[2:]))


if __name__ == "__main__":
    sys.exit(main())
