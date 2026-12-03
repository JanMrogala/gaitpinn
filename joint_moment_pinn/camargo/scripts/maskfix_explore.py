#!/usr/bin/env python3
"""Exploration for the 2026-10-20 mask fixes (balance check, literal A2.1 gap rule); scratch output only.

    python -I maskfix_explore.py [--subjects AB06 AB09 AB10] [--workers 10] [--out DIR]

Uses the converted npz (tau0, p_ref, label) and the raw fp/markers (camargo_io).  Prototype of the
force-balance rule and its extension variants; scores each variant with the K1 verifier's own
single-support and both-feet residual definitions (k1_closure.py helpers) on the new valid mask.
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

import camargo_io as C  # noqa: E402
import grf_wrench as G  # noqa: E402
import k1_closure as K  # noqa: E402  (verifier helpers, read-only use)

G0 = 9.80665
OUT = ("/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/bd10f5e8-12ec-461b-bca9-3690b9a0c708/"
       "scratchpad/maskfix")


def tolerate(gap, on_plate, air, n, tol, literal=True):
    out = np.zeros(n, bool)
    for a, b in zip(*G._runs(gap)):
        before = a > 0 and on_plate[a - 1]
        after = b < n and on_plate[b]
        if literal:
            ok = (b - a) <= tol and (before or after)
        else:
            ok = (b - a) < tol and ((after and a > 0 and air[a - 1]) or (before and b < n and air[b]))
        if ok:
            out[a:b] = True
    return out


def flag_runs(sel, nmin):
    out = np.zeros(sel.size, bool)
    for a, b in zip(*G._runs(sel)):
        if b - a >= nmin:
            out[a:b] = True
    return out


def extend(flag, resid, both, on_plate_r, contacts_r, mode, h=0.1):
    """Extension variants of the flagged frames."""
    n = flag.size
    if mode == "E":
        return flag.copy()
    if mode == "H":
        out = flag.copy()
        cand = both & np.isfinite(resid) & (np.abs(resid) > h)
        for a, b in zip(*G._runs(cand)):
            if flag[a:b].any():
                out[a:b] = True
        return out
    if mode == "C":
        out = flag.copy()
        for (a, b) in contacts_r:
            if flag[a:b].any():
                out[a:b] = True
        return out
    if mode == "HC":
        return extend(flag, resid, both, on_plate_r, contacts_r, "H", h) | extend(flag, resid, both, on_plate_r, contacts_r, "C", h)
    raise ValueError(mode)


VARIANTS = ("A2mod", "A2lit", "E", "H", "C", "HC")


def verifier_metrics(valid, known, FR, FL, my_on_r, my_on_l, my_mixed, fsr_l, lgr_heel, tp_y, mass, dt, treadmill, label, cons, t):
    """k1_closure.analyse() single-support and both-feet residual episodes on a given mask."""
    n = valid.size
    if treadmill:
        lk = ~my_mixed
        l_air = ~my_on_l & ~lgr_heel  # verifier uses lgr (heel or toe) on the treadmill; approximated
    else:
        lk = ~my_mixed & (~fsr_l | my_on_l)
        l_air = ~fsr_l & ~my_on_l & ~lgr_heel
    lk_m = lk & ~K._near_any(~lk, K.MARGIN)
    both = known & lk
    Ff = K.vicon_filter(np.where(both, FR[:, 1] + FL[:, 1], np.nan), dt)
    res = (tp_y - Ff) / (mass * G0)
    sel = valid & lk_m & np.isfinite(res)
    bad = np.zeros(n, bool)
    bad[sel] = np.abs(res[sel]) > 0.25
    eps_b = [(a, b) for a, b in zip(*K.runs(bad)) if b - a >= 10]
    l_air_m = l_air & ~K._near_any(~l_air, 10)
    Fy_r = K.vicon_filter(np.where(known, FR[:, 1], np.nan), dt)
    ss = valid & my_on_r & l_air_m & np.isfinite(Fy_r)
    res1 = (tp_y - Fy_r) / (mass * G0)
    eps_a = [(a, b) for a, b in zip(*K.runs(ss & (res1 > 0.2))) if b - a >= 20]
    return dict(n_valid=int(valid.sum()),
                b_eps=len(eps_b), b_frames=int(sum(b - a for a, b in eps_b)),
                a_eps=len(eps_a), a_frames=int(sum(int(valid[a:b].sum()) for a, b in eps_a)),
                ss_n=int(ss.sum()), ss_p99=float(np.percentile(res1[ss], 99)) if ss.any() else np.nan,
                ss_max=float(np.max(res1[ss])) if ss.any() else np.nan,
                both_n=int(sel.sum()), both_p99=float(np.percentile(np.abs(res[sel]), 99)) if sel.any() else np.nan,
                both_max=float(np.max(np.abs(res[sel]))) if sel.any() else np.nan,
                a_list=[(float(t[a]), float(t[b - 1]), b - a, float(np.max(res1[a:b])), str(label[a])) for a, b in eps_a],
                b_list=[(float(t[a]), float(t[b - 1]), b - a, float(np.max(np.abs(res[a:b]))), str(label[a])) for a, b in eps_b])


def job(args):
    ab, mode, stem, minlen = args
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
        fpd = G.plates_at(fp, t)
        cons = G.plate_contacts(fp, mk, t, fpd=fpd)
        rw = G.right_wrench(fp, mk, t, p_ref, mode=mode, contacts=cons)
        chk_known = bool(np.array_equal(rw["known_filt"], z["known"]))
        on_r, mixed = rw["on_plate_r"], rw["mixed"]
        FR = rw["w_raw"][:, :3]
        on_l = np.zeros(n, bool)
        FL = np.zeros((n, 3))
        contacts_r = []
        for c in cons:
            if c["foot"] == "l":
                on_l[c["i0"]:c["i1"]] = True
                FL[c["i0"]:c["i1"]] += fpd[c["plate"]][0][c["i0"]:c["i1"]]
            elif c["foot"] == "r":
                contacts_r.append((c["i0"], c["i1"]))
        # literal A2.1 (right) and its left mirror
        if treadmill:
            fsr_r = None
            known_mod = ~mixed
            known_lit = ~mixed
            fsr_l = np.zeros(n, bool)
            known_l = ~mixed
            air_l = ~on_l & ~mixed
            lgr_heel = np.zeros(n, bool)
            from scipy.ndimage import minimum_filter1d
            y = K.marker_xyz(mk, t, "L_Heel")[:, 1]
            yy = np.where(np.isfinite(y), y, np.inf)
            lgr_heel = (y - minimum_filter1d(yy, size=401, mode="nearest")) < 0.03
            y2 = K.marker_xyz(mk, t, "L_Toe_Tip")[:, 1]
            yy2 = np.where(np.isfinite(y2), y2, np.inf)
            lgr_heel |= (y2 - minimum_filter1d(yy2, size=401, mode="nearest")) < 0.03
        else:
            fsr_r = rw["fsr_r"]
            air_r = ~fsr_r & ~on_r & ~mixed
            gap_r = fsr_r & ~on_r & ~mixed
            known_mod = ~mixed & (~fsr_r | on_r | tolerate(gap_r, on_r, air_r, n, 25, literal=False))
            known_lit = ~mixed & (~fsr_r | on_r | tolerate(gap_r, on_r, air_r, n, 25, literal=True))
            fsr_l = G.foot_on_ground_markers(mk, t, "l")
            air_l = ~fsr_l & ~on_l & ~mixed
            gap_l = fsr_l & ~on_l & ~mixed
            known_l = ~mixed & (~fsr_l | on_l | tolerate(gap_l, on_l, air_l, n, 25, literal=True))
            from scipy.ndimage import minimum_filter1d
            y = K.marker_xyz(mk, t, "L_Heel")[:, 1]
            yy = np.where(np.isfinite(y), y, np.inf)
            lgr_heel = (y - minimum_filter1d(yy, size=401, mode="nearest")) < 0.03
        # balance residual (OpenSim filter per segment where both feet's loads are known)
        both = known_lit & known_l
        Fy = FR[:, 1] + FL[:, 1]
        Ff, okf = G.filter_known_segments(Fy[:, None], both, dt, 6.0, "opensim", min_len=minlen)
        r = (tp_y - Ff[:, 0]) / BW
        fin = np.isfinite(r)
        fa = flag_runs(both & fin & on_r & air_l & (r > 0.2), 20)
        fb = flag_runs(both & fin & (np.abs(r) > 0.25), 10)
        flag = fa | fb
        out = dict(ab=ab, mode=mode, stem=stem, n=n, chk_known=chk_known, sec=0.0,
                   flag_a=int(fa.sum()), flag_b=int(fb.sum()), flag=int(flag.sum()),
                   flag_a_runs=len(G._runs(fa)[0]), flag_b_runs=len(G._runs(fb)[0]),
                   both_n=int((both & fin).sum()),
                   r_absmax=float(np.max(np.abs(r[fin]))) if fin.any() else np.nan,
                   flag_runs_desc=[(float(t[a]), float(t[b - 1]), int(b - a), str(label[a]),
                                    float(r[a:b][np.argmax(np.abs(r[a:b]))]),
                                    bool(on_r[a:b].mean() > 0.5), "a" if fa[a:b].any() else "b")
                                   for a, b in zip(*G._runs(flag))])
        res = {}
        for v in VARIANTS:
            if v == "A2mod":
                kn = known_mod
            elif v == "A2lit":
                kn = known_lit
            else:
                kn = known_lit & ~extend(flag, r, both, on_r, contacts_r, v)
            _, kf = G.filter_known_segments(np.zeros((n, 1)), kn, dt, 6.0, "opensim", min_len=51)
            valid = G.valid_mask(kf, tr["label"], t)
            m = verifier_metrics(valid, kf, FR, FL, on_r, on_l, mixed, fsr_l if not treadmill else None,
                                 lgr_heel, tp_y, mass, dt, treadmill, label, cons, t)
            m["n_valid_stance"] = int((valid & rw["stance_r"]).sum())
            m["valid_eq_npz"] = bool(np.array_equal(valid, z["valid"])) if v == "A2mod" else None
            # residual of the remaining valid frames inside contacts that had a flagged run
            if v in ("E", "H", "C", "HC"):
                rem = np.zeros(n, bool)
                for (a, b) in contacts_r:
                    if flag[a:b].any():
                        rem[a:b] = True
                rem &= valid & fin
                m["rem_n"] = int(rem.sum())
                m["rem_absmax"] = float(np.max(np.abs(r[rem]))) if rem.any() else 0.0
                m["rem_p95"] = float(np.percentile(np.abs(r[rem]), 95)) if rem.any() else 0.0
            res[v] = m
        out["var"] = res
        out["sec"] = time.perf_counter() - tic
        return out, ""
    except Exception as exc:  # noqa: BLE001
        return dict(ab=ab, mode=mode, stem=stem, error=repr(exc)), traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=["AB06", "AB09", "AB10"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--minlen", type=int, default=21)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    jobs = [(ab, m, s, a.minlen) for ab in a.subjects for m in C.MODES for s in C.list_trials(ab, m)]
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
    print(f"{len(R)} trials, {len(errs)} errors, {time.time() - tic:.0f} s; known_filt == npz known in "
          f"{sum(r['chk_known'] for r in R)}/{len(R)}")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"explore_minlen{a.minlen}.json"), "w") as fh:
        json.dump(R, fh, default=float)
    for ab in a.subjects:
        for m in C.MODES:
            rr = [r for r in R if r["ab"] == ab and r["mode"] == m]
            if not rr:
                continue
            line = f"{ab} {m:11s} flag a/b frames {sum(r['flag_a'] for r in rr)}/{sum(r['flag_b'] for r in rr)} runs " \
                   f"{sum(r['flag_a_runs'] for r in rr)}/{sum(r['flag_b_runs'] for r in rr)} |"
            for v in VARIANTS:
                nv = sum(r["var"][v]["n_valid"] for r in rr)
                ae = sum(r["var"][v]["a_eps"] for r in rr)
                af = sum(r["var"][v]["a_frames"] for r in rr)
                be = sum(r["var"][v]["b_eps"] for r in rr)
                line += f" {v}: valid {nv} ssEp {ae}/{af}fr bothEp {be} |"
            print(line)
    for v in ("E", "H", "C", "HC"):
        rm = [r["var"][v] for r in R if r["var"][v].get("rem_n")]
        if rm:
            print(f"{v}: remaining valid frames in flagged contacts {sum(x['rem_n'] for x in rm)}, |r| max "
                  f"{max(x['rem_absmax'] for x in rm):.3f}, worst p95 {max(x['rem_p95'] for x in rm):.3f}")
    print("A2mod valid == npz valid:", sum(1 for r in R if r["var"]["A2mod"]["valid_eq_npz"]), "/", len(R))
    lab = {}
    for r in R:
        for d in r["flag_runs_desc"]:
            key = (r["ab"], r["mode"], d[3], "Rst" if d[5] else "Rsw", d[6])
            lab[key] = lab.get(key, 0) + 1
    for k, v in sorted(lab.items()):
        print("  flagged runs", k, v)
    return 0


if __name__ == "__main__" and not (len(sys.argv) > 1 and sys.argv[1] in ("probe", "cache", "scan", "breakdown", "validate", "spikes")):
    sys.exit(main())


def probe(ab, mode, stem, minlen=21, step=2):
    """Print the balance residual around flagged right contacts (variant E)."""
    z = K.load_npz(ab, mode, stem)
    tr = C.load_trial(ab, mode, stem)
    t = tr["t"]
    n = t.size
    dt = float(np.median(np.diff(t)))
    names = [str(x) for x in z["coord_names"]]
    tp_y = z["tau0"][:, names.index("pelvis_ty")].astype(float)
    BW = float(z["mass_model"]) * G0
    fp, mk = tr["fp"], tr["markers"]
    fpd = G.plates_at(fp, t)
    cons = G.plate_contacts(fp, mk, t, fpd=fpd)
    rw = G.right_wrench(fp, mk, t, z["p_ref"].astype(float), mode=mode, contacts=cons)
    on_r, mixed, fsr_r = rw["on_plate_r"], rw["mixed"], rw["fsr_r"]
    on_l = np.zeros(n, bool)
    FL = np.zeros((n, 3))
    for c in cons:
        if c["foot"] == "l":
            on_l[c["i0"]:c["i1"]] = True
            FL[c["i0"]:c["i1"]] += fpd[c["plate"]][0][c["i0"]:c["i1"]]
    air_r = ~fsr_r & ~on_r & ~mixed
    gap_r = fsr_r & ~on_r & ~mixed
    known_lit = ~mixed & (~fsr_r | on_r | tolerate(gap_r, on_r, air_r, n, 25, True))
    fsr_l = G.foot_on_ground_markers(mk, t, "l")
    air_l = ~fsr_l & ~on_l & ~mixed
    gap_l = fsr_l & ~on_l & ~mixed
    known_l = ~mixed & (~fsr_l | on_l | tolerate(gap_l, on_l, air_l, n, 25, True))
    both = known_lit & known_l
    Fy = rw["w_raw"][:, 1] + FL[:, 1]
    Ff, _ = G.filter_known_segments(Fy[:, None], both, dt, 6.0, "opensim", min_len=minlen)
    r = (tp_y - Ff[:, 0]) / BW
    fin = np.isfinite(r)
    fa = flag_runs(both & fin & on_r & air_l & (r > 0.2), 20)
    fb = flag_runs(both & fin & (np.abs(r) > 0.25), 10)
    flag = fa | fb
    _, kf = G.filter_known_segments(np.zeros((n, 1)), known_lit & ~flag, dt, 6.0, "opensim", min_len=51)
    valid = G.valid_mask(kf, tr["label"], t)
    wins = [(c["i0"], c["i1"], f"right contact {c['plate']}") for c in cons
            if c["foot"] == "r" and flag[c["i0"]:c["i1"]].any()]
    for a0, b0 in zip(*G._runs(flag)):
        if not on_r[a0:b0].any():
            wins.append((a0, b0, "flagged run in right swing"))
    fsr_r_ = fsr_r
    for (i0, i1, what) in wins:
        a, b = max(0, i0 - 30), min(n, i1 + 30)
        print(f"== {what} {t[i0]:.3f}-{t[i1 - 1]:.3f} s; left contacts: "
              + ", ".join(f"{c['plate']} {t[c['i0']]:.3f}-{t[c['i1'] - 1]:.3f}" for c in cons
                          if c['foot'] == 'l' and c['i0'] < b and c['i1'] > a))
        print("   t      lab     onR fsrR onL fsrL bothK flag valid  FyR    FyL   demand/BW  r")
        for k in range(a, b, step):
            print(f"  {t[k]:8.3f} {str(z['label'][k])[:7]:7s} {int(on_r[k])}   {int(fsr_r_[k])}    {int(on_l[k])}   {int(fsr_l[k])}    "
                  f"{int(both[k])}     {int(flag[k])}    {int(valid[k])}   {rw['w_raw'][k, 1]:6.0f} {FL[k, 1]:6.0f}  "
                  f"{tp_y[k] / BW:6.3f}  {r[k]:+.3f}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "probe":
    probe(sys.argv[2], sys.argv[3], sys.argv[4], step=int(sys.argv[5]) if len(sys.argv) > 5 else 2)


# ---------------------------------------------------------------------------------------------
# cache of per-trial arrays (raw-derived) for fast variant scans
def cache_job(args):
    ab, mode, stem, cdir = args
    try:
        z = K.load_npz(ab, mode, stem)
        tr = C.load_trial(ab, mode, stem)
        t = tr["t"]
        n = t.size
        names = [str(x) for x in z["coord_names"]]
        fp, mk = tr["fp"], tr["markers"]
        fpd = G.plates_at(fp, t)
        cons = G.plate_contacts(fp, mk, t, fpd=fpd)
        rw = G.right_wrench(fp, mk, t, z["p_ref"].astype(float), mode=mode, contacts=cons)
        on_l = np.zeros(n, bool)
        FL = np.zeros((n, 3))
        cr = []
        for c in cons:
            if c["foot"] == "l":
                on_l[c["i0"]:c["i1"]] = True
                FL[c["i0"]:c["i1"]] += fpd[c["plate"]][0][c["i0"]:c["i1"]]
            elif c["foot"] == "r":
                cr.append((c["i0"], c["i1"]))
        from scipy.ndimage import minimum_filter1d
        low = {}
        for nm in ("L_Heel", "L_Toe_Tip"):
            y = K.marker_xyz(mk, t, nm)[:, 1]
            yy = np.where(np.isfinite(y), y, np.inf)
            low[nm] = (y - minimum_filter1d(yy, size=401, mode="nearest")) < 0.03
        treadmill = mode == "treadmill"
        fsr_l = np.zeros(n, bool) if treadmill else G.foot_on_ground_markers(mk, t, "l")
        fsr_r = np.zeros(n, bool) if treadmill else rw["fsr_r"]
        out = os.path.join(cdir, f"{ab}__{mode}__{stem}.npz")
        np.savez(out, t=t, tp_y=z["tau0"][:, names.index("pelvis_ty")].astype(float), mass=float(z["mass_model"]),
                 on_r=rw["on_plate_r"], mixed=rw["mixed"], fsr_r=fsr_r, FR=rw["w_raw"][:, :3], FL=FL, on_l=on_l,
                 fsr_l=fsr_l, low_heel=low["L_Heel"], low_toe=low["L_Toe_Tip"], label=np.asarray(tr["label"]).astype(str),
                 cr=np.array(cr, dtype=int).reshape(-1, 2), stance=rw["stance_r"], valid_npz=z["valid"],
                 known_npz=z["known"], treadmill=treadmill)
        return out, ""
    except Exception as exc:  # noqa: BLE001
        return repr(exc), traceback.format_exc()


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "cache":
    cdir = os.path.join(OUT, "cache")
    os.makedirs(cdir, exist_ok=True)
    jobs = [(ab, m, s, cdir) for ab in ("AB06", "AB09", "AB10") for m in C.MODES for s in C.list_trials(ab, m)]
    from multiprocessing import get_context
    with get_context("fork").Pool(12) as pool:
        res = pool.map(cache_job, jobs, chunksize=1)
    print(sum(1 for r, tb in res if not tb), "cached;", [r for r, tb in res if tb][:5])


def scan_one(args):
    path, cfgs = args
    d = dict(np.load(path, allow_pickle=False))
    ab, mode, stem = os.path.basename(path)[:-4].split("__")
    t = d["t"]
    n = t.size
    dt = float(np.median(np.diff(t)))
    BW = float(d["mass"]) * G0
    tp_y = d["tp_y"]
    on_r, mixed, fsr_r, on_l, fsr_l = d["on_r"], d["mixed"], d["fsr_r"], d["on_l"], d["fsr_l"]
    FR, FL = d["FR"], d["FL"]
    treadmill = bool(d["treadmill"])
    label = d["label"]
    cr = [tuple(x) for x in d["cr"]]
    if treadmill:
        known_lit = ~mixed
        kl_tol = kl_no = ~mixed
        air_l = ~on_l & ~mixed
        lgr = d["low_heel"] | d["low_toe"]
    else:
        air_r = ~fsr_r & ~on_r & ~mixed
        known_lit = ~mixed & (~fsr_r | on_r | tolerate(fsr_r & ~on_r & ~mixed, on_r, air_r, n, 25, True))
        air_l = ~fsr_l & ~on_l & ~mixed
        kl_tol = ~mixed & (~fsr_l | on_l | tolerate(fsr_l & ~on_l & ~mixed, on_l, air_l, n, 25, True))
        kl_no = ~mixed & (~fsr_l | on_l)
        lgr = d["low_heel"]
    out = dict(ab=ab, mode=mode, stem=stem, res={})
    lab = np.asarray(label, dtype=object)
    for name, cfg in cfgs.items():
        if cfg is None:
            kn = known_lit
        else:
            design, ltol, ext, h, lmarg = cfg[:5]
            rmarg = cfg[5] if len(cfg) > 5 else 0
            kl = kl_tol if ltol else kl_no
            both = known_lit & kl
            Ff, _ = G.filter_known_segments((FR[:, 1] + FL[:, 1])[:, None], both, dt, 6.0, design, min_len=21)
            r = (tp_y - Ff[:, 0]) / BW
            fin = np.isfinite(r)
            if lmarg:
                fin = fin & ~K._near_any(~kl, lmarg)
            if rmarg:
                fin = fin & ~K._near_any(~known_lit, rmarg)
            fa = flag_runs(both & fin & on_r & air_l & (r > 0.2), 20)
            fb = flag_runs(both & fin & (np.abs(r) > 0.25), 10)
            flag = fa | fb
            if ext == "H":
                cand = both & fin & (np.abs(r) > h)
                f2 = flag.copy()
                for a, b in zip(*G._runs(cand)):
                    if flag[a:b].any():
                        f2[a:b] = True
                flag = f2
            kn = known_lit & ~flag
        _, kf = G.filter_known_segments(np.zeros((n, 1)), kn, dt, 6.0, "opensim", min_len=51)
        valid = G.valid_mask(kf, lab, t)
        m = verifier_metrics(valid, kf, FR, FL, on_r, on_l, mixed, None if treadmill else fsr_l, lgr, tp_y,
                             float(d["mass"]), dt, treadmill, label, None, t)
        # verifier-style residual magnitude counts in valid frames (lk_m, Vicon filter over known & lk)
        lk = ~mixed if treadmill else (~mixed & (~fsr_l | on_l))
        lk_m = lk & ~K._near_any(~lk, K.MARGIN)
        Fv = K.vicon_filter(np.where(kf & lk, FR[:, 1] + FL[:, 1], np.nan), dt)
        rv = (tp_y - Fv) / BW
        sel = valid & lk_m & np.isfinite(rv)
        m["cnt15"] = int((sel & (np.abs(rv) > 0.15)).sum())
        m["cnt20"] = int((sel & (np.abs(rv) > 0.20)).sum())
        m["cnt25"] = int((sel & (np.abs(rv) > 0.25)).sum())
        m["cnt20_st"] = int((sel & on_r & (np.abs(rv) > 0.20)).sum())
        m["sel"] = int(sel.sum())
        m["n_valid_stance"] = int((valid & d["stance"]).sum())
        m.pop("a_list")
        m.pop("b_list")
        out["res"][name] = m
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "scan":
    import glob
    cdir = os.path.join(OUT, "cache")
    files = sorted(glob.glob(os.path.join(cdir, "*.npz")))
    cfgs = {"A2lit": None,
            "E_os_tol": ("opensim", True, "E", 0, 0),
            "E_vi_tol": ("vicon", True, "E", 0, 0),
            "E_vi_no": ("vicon", False, "E", 0, 0),
            "H10_vi_tol": ("vicon", True, "H", 0.10, 0),
            "H15_vi_tol": ("vicon", True, "H", 0.15, 0),
            "E_vi_tol_lm10": ("vicon", True, "E", 0, 10),
            "H10_os_tol": ("opensim", True, "H", 0.10, 0),
            "E_vi_lm25": ("vicon", True, "E", 0, 25),
            "E_vi_lm25_rm25": ("vicon", True, "E", 0, 25, 25),
            "E_os_lm25_rm25": ("opensim", True, "E", 0, 25, 25),
            "E_vi_lm10_rm10": ("vicon", True, "E", 0, 10, 10)}
    from multiprocessing import get_context
    with get_context("fork").Pool(12) as pool:
        R = pool.map(scan_one, [(f, cfgs) for f in files], chunksize=4)
    with open(os.path.join(OUT, "scan.json"), "w") as fh:
        json.dump(R, fh, default=float)
    print("config        | " + " | ".join(f"{ab} {m[:5]}" for ab in ("AB06", "AB09", "AB10") for m in C.MODES))
    for name in cfgs:
        cells = []
        for ab in ("AB06", "AB09", "AB10"):
            for m in C.MODES:
                rr = [r["res"][name] for r in R if r["ab"] == ab and r["mode"] == m]
                nv = sum(x["n_valid"] for x in rr)
                cells.append(f"{nv}")
        print(f"{name:13s} | valid " + " ".join(cells))
    print()
    for name in cfgs:
        tot = {k: sum(r["res"][name][k] for r in R) for k in ("n_valid", "a_eps", "a_frames", "b_eps", "b_frames",
                                                          "cnt15", "cnt20", "cnt25", "cnt20_st", "sel")}
        lost = sum(r["res"]["A2lit"]["n_valid"] for r in R) - tot["n_valid"]
        print(f"{name:13s} valid {tot['n_valid']} (lost {lost}); verifier ss episodes {tot['a_eps']} ({tot['a_frames']} fr), "
              f"both-feet episodes {tot['b_eps']} ({tot['b_frames']} fr); valid lk_m frames {tot['sel']}: |r|>0.15 "
              f"{tot['cnt15']}, >0.20 {tot['cnt20']} (stance {tot['cnt20_st']}), >0.25 {tot['cnt25']}")


def breakdown_one(path):
    d = dict(np.load(path, allow_pickle=False))
    ab, mode, stem = os.path.basename(path)[:-4].split("__")
    t = d["t"]
    n = t.size
    dt = float(np.median(np.diff(t)))
    BW = float(d["mass"]) * G0
    tp_y = d["tp_y"]
    on_r, mixed, fsr_r, on_l, fsr_l = d["on_r"], d["mixed"], d["fsr_r"], d["on_l"], d["fsr_l"]
    FR, FL = d["FR"], d["FL"]
    treadmill = bool(d["treadmill"])
    lab = np.asarray(d["label"], dtype=object)
    if treadmill:
        known_lit = ~mixed
        kl = ~mixed
        air_l = ~on_l & ~mixed
    else:
        air_r = ~fsr_r & ~on_r & ~mixed
        known_lit = ~mixed & (~fsr_r | on_r | tolerate(fsr_r & ~on_r & ~mixed, on_r, air_r, n, 25, True))
        air_l = ~fsr_l & ~on_l & ~mixed
        kl = ~mixed & (~fsr_l | on_l | tolerate(fsr_l & ~on_l & ~mixed, on_l, air_l, n, 25, True))
    both = known_lit & kl
    Ff, _ = G.filter_known_segments((FR[:, 1] + FL[:, 1])[:, None], both, dt, 6.0, "vicon", min_len=21)
    r = (tp_y - Ff[:, 0]) / BW
    fin = np.isfinite(r)
    flag = flag_runs(both & fin & on_r & air_l & (r > 0.2), 20) | flag_runs(both & fin & (np.abs(r) > 0.25), 10)
    _, kf = G.filter_known_segments(np.zeros((n, 1)), known_lit & ~flag, dt, 6.0, "opensim", min_len=51)
    valid = G.valid_mask(kf, lab, t)
    lk = ~mixed if treadmill else (~mixed & (~fsr_l | on_l))
    lk_m = lk & ~K._near_any(~lk, K.MARGIN)
    Fv = K.vicon_filter(np.where(kf & lk, FR[:, 1] + FL[:, 1], np.nan), dt)
    rv = (tp_y - Fv) / BW
    sel = valid & lk_m & np.isfinite(rv)
    big = sel & on_r & (np.abs(rv) > 0.2)
    out = {}
    for L in np.unique(lab[big]):
        out[str(L)] = int((big & (lab == L)).sum())
    # run lengths of big
    rl = [int(b - a) for a, b in zip(*G._runs(big))]
    lost = valid ^ G.valid_mask(G.filter_known_segments(np.zeros((n, 1)), known_lit, dt, 6.0, "opensim", min_len=51)[1], lab, t)
    lost_lab = {str(L): int((lost & (lab == L)).sum()) for L in np.unique(lab[lost])}
    return ab, mode, stem, out, rl, lost_lab, int((valid & on_r).sum())


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "breakdown":
    import glob
    import collections
    files = sorted(glob.glob(os.path.join(OUT, "cache", "*.npz")))
    from multiprocessing import get_context
    with get_context("fork").Pool(12) as pool:
        R = pool.map(breakdown_one, files, chunksize=4)
    agg = collections.Counter()
    lost = collections.Counter()
    vst = collections.Counter()
    rls = []
    for ab, mode, stem, o, rl, ll, nvs in R:
        for k, v in o.items():
            agg[(ab, mode, k)] += v
        for k, v in ll.items():
            lost[(ab, mode, k)] += v
        vst[(ab, mode)] += nvs
        rls += rl
    print("valid right-stance lk_m frames with |r_vicon| > 0.2 after E_vi_tol, by subject/mode/label:")
    for k, v in sorted(agg.items()):
        print("  ", k, v)
    print("run lengths: n", len(rls), "max", max(rls) if rls else 0, "pct of runs >= 5 fr", np.mean(np.array(rls) >= 5) if rls else 0)
    print("valid frames lost vs A2lit by subject/mode/label:")
    for k, v in sorted(lost.items()):
        print("  ", k, v)
    print("valid on_plate_r frames:", dict(vst))


def validate_one(args):
    path = args
    ab, mode, stem = os.path.basename(path)[:-4].split("__")
    try:
        d = dict(np.load(path, allow_pickle=False))
        z = K.load_npz(ab, mode, stem)
        tr = C.load_trial(ab, mode, stem)
        t = tr["t"]
        n = t.size
        dt = float(np.median(np.diff(t)))
        names = [str(x) for x in z["coord_names"]]
        tp_y = z["tau0"][:, names.index("pelvis_ty")].astype(float)
        BW = float(z["mass_model"]) * G0
        fp, mk = tr["fp"], tr["markers"]
        p_ref = z["p_ref"].astype(float)
        rw0 = G.right_wrench(fp, mk, t, p_ref, mode=mode)
        rw1 = G.right_wrench(fp, mk, t, p_ref, mode=mode, demand_y=tp_y, body_weight=BW)
        # prototype from the cache (old module outputs + prototype rules)
        on_r, mixed, fsr_r, on_l, fsr_l = d["on_r"], d["mixed"], d["fsr_r"], d["on_l"], d["fsr_l"]
        FR, FL = d["FR"], d["FL"]
        treadmill = bool(d["treadmill"])
        if treadmill:
            known_lit = ~mixed
            kl = ~mixed
            air_l = ~on_l & ~mixed
        else:
            air_r = ~fsr_r & ~on_r & ~mixed
            known_lit = ~mixed & (~fsr_r | on_r | tolerate(fsr_r & ~on_r & ~mixed, on_r, air_r, n, 25, True))
            air_l = ~fsr_l & ~on_l & ~mixed
            kl = ~mixed & (~fsr_l | on_l | tolerate(fsr_l & ~on_l & ~mixed, on_l, air_l, n, 25, True))
        both = known_lit & kl
        Ff, _ = G.filter_known_segments((FR[:, 1] + FL[:, 1])[:, None], both, dt, 6.0, "vicon", min_len=21)
        r = (tp_y - Ff[:, 0]) / BW
        fin = np.isfinite(r)
        flag = flag_runs(both & fin & on_r & air_l & (r > 0.2), 20) | flag_runs(both & fin & (np.abs(r) > 0.25), 10)
        _, kf_lit = G.filter_known_segments(np.zeros((n, 1)), known_lit, dt, 6.0, "opensim", min_len=51)
        _, kf_e = G.filter_known_segments(np.zeros((n, 1)), known_lit & ~flag, dt, 6.0, "opensim", min_len=51)
        res = dict(ab=ab, mode=mode, stem=stem,
                   nodemand_eq_lit=bool(np.array_equal(rw0["known_filt"], kf_lit)),
                   demand_eq_E=bool(np.array_equal(rw1["known_filt"], kf_e)),
                   unb_eq=bool(np.array_equal(rw1["unbalanced"], flag)),
                   resid_maxdiff=float(np.nanmax(np.abs(np.where(np.isfinite(r), r, 0) - np.nan_to_num(rw1["balance_resid"])))),
                   w_raw_eq=bool(np.array_equal(rw0["w_raw"], rw1["w_raw"])),
                   n_unb=int(rw1["unbalanced"].sum()), n_tol=int(rw1["tolerated"].sum()),
                   wfilt_ok=bool(np.array_equal(np.isfinite(rw1["w_filt"]).all(1), rw1["known_filt"])))
        return res, ""
    except Exception as exc:  # noqa: BLE001
        return dict(ab=ab, mode=mode, stem=stem, err=repr(exc)), traceback.format_exc()


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "validate":
    import glob
    files = sorted(glob.glob(os.path.join(OUT, "cache", "*.npz")))
    from multiprocessing import get_context
    with get_context("fork").Pool(12) as pool:
        R = pool.map(validate_one, files, chunksize=2)
    errs = [r for r, tb in R if tb]
    ok = [r for r, tb in R if not tb]
    print(f"{len(ok)} ok, {len(errs)} errors {errs[:2]}")
    for k in ("nodemand_eq_lit", "demand_eq_E", "unb_eq", "w_raw_eq", "wfilt_ok"):
        bad = [(r["ab"], r["stem"]) for r in ok if not r[k]]
        print(f"{k}: {len(ok) - len(bad)}/{len(ok)}", bad[:5])
    print("resid max diff", max(r["resid_maxdiff"] for r in ok), "unbalanced frames", sum(r["n_unb"] for r in ok),
          "tolerated frames", sum(r["n_tol"] for r in ok))


def spikes_one(args):
    path, thr = args
    d = dict(np.load(path, allow_pickle=False))
    ab, mode, stem = os.path.basename(path)[:-4].split("__")
    t = d["t"]
    n = t.size
    dt = float(np.median(np.diff(t)))
    BW = float(d["mass"]) * G0
    tp_y = d["tp_y"]
    on_r, mixed, fsr_r, on_l, fsr_l = d["on_r"], d["mixed"], d["fsr_r"], d["on_l"], d["fsr_l"]
    FR, FL = d["FR"], d["FL"]
    treadmill = bool(d["treadmill"])
    lab = np.asarray(d["label"], dtype=object)
    if treadmill:
        known_lit = ~mixed
        kl = ~mixed
        air_l = ~on_l & ~mixed
    else:
        air_r = ~fsr_r & ~on_r & ~mixed
        known_lit = ~mixed & (~fsr_r | on_r | tolerate(fsr_r & ~on_r & ~mixed, on_r, air_r, n, 25, True))
        air_l = ~fsr_l & ~on_l & ~mixed
        kl = ~mixed & (~fsr_l | on_l | tolerate(fsr_l & ~on_l & ~mixed, on_l, air_l, n, 25, True))
    both = known_lit & kl
    out = []
    for design in ("vicon", "opensim"):
        Ff, _ = G.filter_known_segments((FR[:, 1] + FL[:, 1])[:, None], both, dt, 6.0, design, min_len=21)
        r = (tp_y - Ff[:, 0]) / BW
        fin = np.isfinite(r)
        flag = flag_runs(both & fin & on_r & air_l & (r > 0.2), 20) | flag_runs(both & fin & (np.abs(r) > 0.25), 10)
        _, kf = G.filter_known_segments(np.zeros((n, 1)), known_lit & ~flag, dt, 6.0, "opensim", min_len=51)
        valid = G.valid_mask(kf, lab, t)
        big = valid & fin & (np.abs(r) > thr)
        for a, b in zip(*G._runs(big)):
            k = a + int(np.argmax(np.abs(r[a:b])))
            # distance to the nearest both-segment edge and to the nearest right/left contact onset
            ons = [i for i in range(1, n) if (on_r[i] and not on_r[i - 1]) or (on_l[i] and not on_l[i - 1])]
            dmin = min([abs(k - i) for i in ons]) if ons else -1
            sa, se = G._runs(both)
            j = np.searchsorted(se, k, side="right")
            dedge = min(k - sa[j], se[j] - 1 - k) if j < len(sa) else -1
            out.append((design, ab, mode, stem, round(float(t[k]), 3), int(b - a), round(float(r[k]), 3), str(lab[k]),
                        int(on_r[k]), int(on_l[k]), dmin, int(dedge),
                        round(float(tp_y[k] / BW), 2), round(float((FR[k, 1] + FL[k, 1]) / BW), 2)))
    return out


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "spikes":
    import glob
    thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
    files = sorted(glob.glob(os.path.join(OUT, "cache", "*.npz")))
    from multiprocessing import get_context
    with get_context("fork").Pool(12) as pool:
        R = pool.map(spikes_one, [(f, thr) for f in files], chunksize=4)
    rows = [x for r in R for x in r]
    for design in ("vicon", "opensim"):
        rr = [x for x in rows if x[0] == design]
        print(f"== {design}: {len(rr)} runs of valid frames with |resid| > {thr} BW, {sum(x[5] for x in rr)} frames")
        print("   design ab mode stem t_peak run_len r_peak label onR onL frames_to_contact_onset frames_to_both_edge demand_BW plates_BW")
        for x in sorted(rr, key=lambda x: -abs(x[6]))[:25]:
            print("  ", x)
