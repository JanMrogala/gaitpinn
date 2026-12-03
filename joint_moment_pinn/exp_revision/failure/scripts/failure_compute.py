#!/usr/bin/env python3
"""Amendment A13 (camargo/PRE_SPEC.md): descriptive failure analysis of the A7 hard-ID PINN (B) on
the stairs, from stored files only (no training, no forward pass).

    python3 -I -B failure_compute.py

Reads (never writes) camargo_data/dataset_a7, camargo_data/infer_a10 (B's implied wrench w_hat) and
camargo_data/lumi_results_a7 (stored predictions of B, G, A, A@B, seeds 0-2).  Files from LUMI are
data: np.load(allow_pickle=False), json.load.

Writes into exp_revision/failure/results/:
  cell_sums.npz   seed-averaged sums per fine cell (subject x condition group x phase class); every
                  table of the report is a sum of fine cells (failure_summarise.py)
  checks.json     identity/reproduction/row checks, contact counts, swing wrench
  shift.json      (d) distribution of the measured wrench (percentiles, out-of-range fractions,
                  per-contact peaks, lever arms, contact durations)

Conventions (A13 items 2-6).  Wrench order [Fx, Fy, Fz, Mx, My, Mz] in the pelvis-heading frame of A9
(x forward, y vertical, z right), forces in body weights, moments in BW m about the calcn_r origin.
Usable rows = valid & finite Y (evaluate.py).  Contacts = maximal runs of stance rows within a trial
(all rows); phase (k + 0.5) / L; contacts touching a trial edge are 'truncated'.  Phase classes of
the cells: 0-29 = 1/30 stance bins of complete contacts (bins 0-9 / 10-19 / 20-29 = early / mid /
late third; three bins = one 10 % bin), 30 = swing, 31 = stance of truncated contacts.  The
distribution part uses the 10 % classes (0-9, 10 = swing, 11 = truncated stance).
"""
import sys, os  # noqa: E401
import csv
import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
PROJECT = os.path.dirname(os.path.dirname(FOLDER))
DS = os.path.join(PROJECT, "camargo_data", "dataset_a7")
INFER = os.path.join(PROJECT, "camargo_data", "infer_a10")
RES = os.path.join(PROJECT, "camargo_data", "lumi_results_a7")
SEL = os.path.join(PROJECT, "camargo_data", "eval_a7", "stage1", "selection.json")
OUT = os.path.join(FOLDER, "results")

SEEDS = (0, 1, 2)
SPLITS = {"train": 0, "val": 1, "test_primary": 2, "test_secondary": 3}
EVAL_SPLITS = ("val", "test_primary", "test_secondary")
COMP = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
JOINTS = ["hip", "knee", "ankle"]
VAL_SUBJ = (10, 15, 20, 27)
COND_TOL = 1e-3
INCLINES = (5.2, 7.795, 9.207, 10.989, 12.416, 18.0)
HEIGHTS = (4.0, 5.0, 6.0, 7.0)
NP = 32  # phase classes of the cells (30 bins, swing, truncated stance)
PCTS = [0.5, 1, 5, 25, 50, 75, 95, 99, 99.5]
FY_MIN = 0.2  # BW, rows used for lever arms


def log(*a):
    print(*a, flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def groups():
    """Fine condition groups: (name, split, mode code or None, label set or None, cond value or None)."""
    g = [("val_treadmill", "val"), ("val_level_walk", "val"), ("val_level_other", "val")]
    for d in ("ascent", "descent"):
        for c in INCLINES:
            g.append((f"ramp_{d}_{c:g}", "test_primary"))
    for d in ("ascent", "descent"):
        for c in HEIGHTS:
            g.append((f"stair_{d}_{c:g}", "test_secondary"))
    return g


GROUPS = groups()
GNAME = [x[0] for x in GROUPS]
NG = len(GROUPS)


def assign_groups(sp, mode, lab, cond):
    g = np.full(mode.size, -1, dtype=np.int64)
    if sp == "val":
        g[mode == 0] = GNAME.index("val_treadmill")
        lw = (mode == 1) & (lab == "walk")
        g[lw] = GNAME.index("val_level_walk")
        g[(mode == 1) & ~lw] = GNAME.index("val_level_other")
    else:
        kind, labs, vals = (("ramp", ("rampascent", "rampdescent"), INCLINES) if sp == "test_primary"
                            else ("stair", ("stairascent", "stairdescent"), HEIGHTS))
        for d, L in zip(("ascent", "descent"), labs):
            for c in vals:
                m = (lab == L) & (np.abs(cond - c) <= COND_TOL)
                g[m] = GNAME.index(f"{kind}_{d}_{c:g}")
    if (g < 0).any():
        raise SystemExit(f"{sp}: {(g < 0).sum()} usable rows without a condition group")
    return g


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(DS, "meta.json")) as fh:
        meta = json.load(fh)
    if meta.get("created") != "2026-10-22T17:41:00Z":
        raise SystemExit("unexpected dataset_a7 build")
    with open(SEL) as fh:
        sel = json.load(fh)
    runs = {"B": f"B_{sel['B']}", "G": f"G_{sel['G']}", "A": f"A_{sel['A']}", "AatB": f"A_{sel['B']}"}
    log("runs", runs)
    labels = np.array(list(meta["labels"]) + [""])
    subjects = list(meta["subjects"])
    snum = [int(s[2:]) for s in subjects]
    lut = np.full(max(snum) + 1, -1, dtype=np.int64)
    for i, k in enumerate(snum):
        lut[k] = i
    NS = len(snum)
    unseen = np.array([k in VAL_SUBJ for k in snum])

    with np.load(os.path.join(DS, "frames.npz"), allow_pickle=False) as fr:
        F = {k: fr[k] for k in fr.files}
    n = F["valid"].size
    Y = np.load(os.path.join(DS, "Y.npy"), mmap_mode="r")
    T0 = np.load(os.path.join(DS, "tau0n.npy"), mmap_mode="r")
    BG = np.load(os.path.join(DS, "Bg.npy"), mmap_mode="r")
    W = np.load(os.path.join(DS, "w_bw.npy"), mmap_mode="r")
    assert Y.shape == (n, 3) and T0.shape == (n, 3) and BG.shape == (n, 3, 6) and W.shape == (n, 6)

    checks = dict(created=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  dataset_created=meta["created"], runs=runs, n_rows=int(n))

    # ---------------- usable rows
    finite = np.zeros(n, dtype=bool)
    step = 1 << 21
    for a in range(0, n, step):
        finite[a:a + step] = np.isfinite(Y[a:a + step]).all(axis=1)
    usable = F["valid"].astype(bool) & finite
    stance = F["stance"].astype(bool)
    trial = F["trial_id"].astype(np.int64)

    # ---------------- contacts (A13 item 2)
    if np.any(np.diff(trial) < 0):
        raise SystemExit("trial_id not non-decreasing: rows of a trial are not contiguous")
    with open(os.path.join(DS, "trials.csv")) as fh:
        tr = list(csv.DictReader(fh))
    for r in tr:
        a, m = int(r["start_row"]), int(r["n_frames"])
        if not (trial[a] == int(r["trial_id"]) and trial[a + m - 1] == int(r["trial_id"])
                and (a + m == n or trial[a + m] != int(r["trial_id"]))):
            raise SystemExit(f"trial {r['trial_id']}: rows not as in trials.csv")
    newtrial = np.r_[True, trial[1:] != trial[:-1]]
    endtrial = np.r_[trial[1:] != trial[:-1], True]
    start = stance & (newtrial | ~np.r_[False, stance[:-1]])
    end = stance & (endtrial | ~np.r_[stance[1:], False])
    s_idx = np.flatnonzero(start)
    e_idx = np.flatnonzero(end)
    assert s_idx.size == e_idx.size and np.all(e_idx >= s_idx)
    L = e_idx - s_idx + 1
    trunc_c = newtrial[s_idx] | endtrial[e_idx]
    run_id = np.full(n, -1, dtype=np.int64)
    cid = np.cumsum(start) - 1
    run_id[stance] = cid[stance]
    pos = np.zeros(n, dtype=np.float64)
    rs = np.flatnonzero(stance)
    pos[rs] = (rs - s_idx[run_id[rs]] + 0.5) / L[run_id[rs]]
    phase = np.full(n, 10, dtype=np.int64)  # swing
    st_full = stance & ~trunc_c[np.maximum(run_id, 0)]
    phase[st_full] = np.minimum((pos[st_full] * 10).astype(np.int64), 9)
    phase[stance & trunc_c[np.maximum(run_id, 0)]] = 11
    phase30 = np.full(n, 30, dtype=np.int64)
    phase30[st_full] = np.minimum((pos[st_full] * 30).astype(np.int64), 29)
    phase30[stance & trunc_c[np.maximum(run_id, 0)]] = 31
    chk = st_full & (phase != phase30 // 3)
    if chk.any():
        raise SystemExit(f"{chk.sum()} rows: 10 % bin != 30-bin // 3")
    checks["contacts"] = dict(n_contacts=int(s_idx.size), n_truncated=int(trunc_c.sum()),
                              definition="maximal runs of stance rows within a trial; truncated = "
                                         "touching the first or last row of the trial")

    # ---------------- training reference: phase-mean measured wrench (A13 item 4)
    trn = np.flatnonzero(usable & (F["split"] == SPLITS["train"]))
    w_tr = np.asarray(W[trn], dtype=np.float64)
    if not np.isfinite(w_tr).all():
        raise SystemExit("non-finite w_bw on usable training rows")
    ph_tr = phase[trn]
    ref = np.zeros((12, 6))   # by 10 % class
    for p in range(10):
        ref[p] = w_tr[ph_tr == p].mean(axis=0)
    ref[11] = w_tr[stance[trn]].mean(axis=0)  # truncated stance: overall training stance mean
    ref[10] = 0.0
    checks["train_reference"] = dict(
        n_train_usable=int(trn.size), n_train_stance=int(stance[trn].sum()),
        n_train_stance_complete=int((ph_tr <= 9).sum()),
        phase_mean_wrench={str(p): ref[p].tolist() for p in range(12)},
        swing_rms_w_bw=np.sqrt((w_tr[ph_tr == 10] ** 2).mean(axis=0)).tolist(),
        swing_max_abs_w_bw=np.abs(w_tr[ph_tr == 10]).max(axis=0).tolist())

    # ---------------- fine-cell sums
    NC = NS * NG * NP
    S = {}

    def acc(key, cell, vals):
        """Add per-row values (n, ...) to S[key] (NC, ...) by cell."""
        v = vals.reshape(vals.shape[0], -1)
        out = np.stack([np.bincount(cell, weights=v[:, k], minlength=NC) for k in range(v.shape[1])], 1)
        out = out.reshape((NC,) + vals.shape[1:])
        S[key] = S.get(key, 0) + out

    raw = {}  # rows kept for the distribution analysis
    split_checks = {}
    for sp in EVAL_SPLITS:
        ts = time.time()
        idx = np.flatnonzero(usable & (F["split"] == SPLITS[sp]))
        y = np.asarray(Y[idx], dtype=np.float64)
        t0n = np.asarray(T0[idx], dtype=np.float64)
        bg = np.asarray(BG[idx], dtype=np.float64)
        w = np.asarray(W[idx], dtype=np.float64)
        if not (np.isfinite(w).all() and np.isfinite(bg).all() and np.isfinite(t0n).all()):
            raise SystemExit(f"{sp}: non-finite w_bw, Bg or tau0n on usable rows")
        si = lut[F["subj"][idx].astype(np.int64)]
        lab = labels[F["label_id"][idx].astype(np.int64)]
        g = assign_groups(sp, F["mode"][idx].astype(np.int64), lab, F["cond"][idx].astype(np.float64))
        ph = phase[idx]
        cell = (si * NG + g) * NP + phase30[idx]
        r = y - t0n - np.einsum("nij,nj->ni", bg, w)           # oracle residual
        sc = dict(n=int(idx.size), oracle_residual_max_abs=float(np.abs(r).max()),
                  oracle_residual_rms=float(np.sqrt((r ** 2).mean())),
                  Bg_Mz_column=dict(fraction_negative=(bg[:, :, 5] < 0).mean(axis=0).tolist(),
                                    mean=bg[:, :, 5].mean(axis=0).tolist(),
                                    p1=np.percentile(bg[:, :, 5], 1, axis=0).tolist(),
                                    p99=np.percentile(bg[:, :, 5], 99, axis=0).tolist()))
        acc("N", cell, np.ones(idx.size))
        acc("w_bw", cell, w)
        acc("w_bw2", cell, w ** 2)
        acc("Bg2", cell, bg ** 2)
        acc("y2", cell, y ** 2)
        dref = ref[ph] - w
        acc("ref_dw2", cell, dref ** 2)
        acc("ref_dw", cell, dref)
        eref = np.einsum("nij,nj->ni", bg, dref) - r
        acc("ref_e2", cell, eref ** 2)
        # B: decomposition per seed, sums averaged over seeds
        rep = []
        for s in SEEDS:
            run = f"{runs['B']}_s{s}"
            ii = np.load(os.path.join(INFER, run, f"idx_{sp}.npy"), allow_pickle=False)
            ip = np.load(os.path.join(RES, run, f"idx_{sp}.npy"), allow_pickle=False)
            if not (np.array_equal(ii, idx) and np.array_equal(ip, idx)):
                raise SystemExit(f"{run} {sp}: idx differs from the usable rows")
            wh = np.load(os.path.join(INFER, run, f"wrench_{sp}.npy"), allow_pickle=False).astype(np.float64)
            pb = np.load(os.path.join(RES, run, f"pred_{sp}.npy"), allow_pickle=False).astype(np.float64)
            dw = wh - w
            c = bg * dw[:, None, :]                             # (n, 3, 6)
            pred = t0n + np.einsum("nij,nj->ni", bg, wh)
            e = pred - y                                        # = c.sum(2) - r
            rep.append(dict(seed=s, max_abs_pred_recomputed_minus_stored=float(np.abs(pred - pb).max()),
                            max_abs_e_minus_sum_c_plus_r=float(np.abs(e - (c.sum(2) - r)).max())))
            f = 1.0 / len(SEEDS)
            acc("B_e2", cell, f * e ** 2)
            acc("B_e2_stored", cell, f * (pb - y) ** 2)
            acc("B_ce", cell, f * c * e[:, :, None])
            acc("B_c2", cell, f * c ** 2)
            acc("B_re", cell, f * (-r) * e)
            acc("B_dw", cell, f * dw)
            acc("B_dw2", cell, f * dw ** 2)
            acc("B_wh", cell, f * wh)
            acc("B_e", cell, f * e)
            if s == 0:
                rawB0 = wh
            del c
        sc["B_checks"] = rep
        for m in ("G", "A", "AatB"):
            for s in SEEDS:
                run = f"{runs[m]}_s{s}"
                ip = np.load(os.path.join(RES, run, f"idx_{sp}.npy"), allow_pickle=False)
                if not np.array_equal(ip, idx):
                    raise SystemExit(f"{run} {sp}: idx differs from the usable rows")
                p = np.load(os.path.join(RES, run, f"pred_{sp}.npy"), allow_pickle=False).astype(np.float64)
                acc(f"{m}_e2", cell, (p - y) ** 2 / len(SEEDS))
                acc(f"{m}_e", cell, (p - y) / len(SEEDS))
        split_checks[sp] = sc
        raw[sp] = dict(w=w, g=g, ph=ph, si=si, run=run_id[idx], idx=idx, wh0=rawB0)
        del bg, y, t0n
        log(f"{sp}: {idx.size} rows, {time.time() - ts:.1f} s")
    checks["splits"] = split_checks

    # sanity: stored-vs-recomputed B SSE
    checks["B_sse_recomputed_vs_stored_rel_diff"] = float(
        abs(S["B_e2"].sum() - S["B_e2_stored"].sum()) / S["B_e2_stored"].sum())

    np.savez_compressed(os.path.join(OUT, "cell_sums.npz"),
                        **{k: v for k, v in S.items()},
                        shape=np.array([NS, NG, NP]), groups=np.array(GNAME), subjects=np.array(subjects),
                        unseen=unseen, ref=ref)

    # ---------------- (d) distribution of the measured wrench
    sh = dict(percentiles=PCTS, components=COMP, sets={}, out_of_range={}, peaks={}, lever_arms={},
              durations={}, fy_min=FY_MIN)
    trph = ph_tr
    tr_st = stance[trn]
    sets = {"train": (w_tr, trph, np.ones(trn.size, bool))}
    vw, vg, vp = raw["val"]["w"], raw["val"]["g"], raw["val"]["ph"]
    sets["val"] = (vw, vp, np.ones(vw.shape[0], bool))
    sets["val_level_walk"] = (vw, vp, vg == GNAME.index("val_level_walk"))
    for sp, kind in (("test_primary", "ramp"), ("test_secondary", "stair")):
        rw, rg, rp = raw[sp]["w"], raw[sp]["g"], raw[sp]["ph"]
        for d in ("ascent", "descent"):
            gi = [GNAME.index(x) for x in GNAME if x.startswith(f"{kind}_{d}_")]
            sets[f"{kind}_{d}"] = (rw, rp, np.isin(rg, gi))
    lo = np.percentile(w_tr[tr_st], 0.5, axis=0)
    hi = np.percentile(w_tr[tr_st], 99.5, axis=0)
    thirds = {"early": (0, 1, 2), "mid": (3, 4, 5), "late": (6, 7, 8, 9)}
    # thirds by phase value: bins 0-9 are 10 % bins; thirds use the exact phase (below)
    for name, (ww, pp, mm) in sets.items():
        st = mm & (pp != 10)
        d = dict(n_stance=int(st.sum()), stance=np.percentile(ww[st], PCTS, axis=0).T.tolist(),
                 mean=ww[st].mean(axis=0).tolist(), rms=np.sqrt((ww[st] ** 2).mean(axis=0)).tolist())
        sh["sets"][name] = d
    # exact thirds need the row phase value
    pos_tr = pos[trn]
    full_tr = (ph_tr <= 9)

    def third_of(posv, fullv):
        t = np.full(posv.size, -1, dtype=np.int64)
        t[fullv & (posv < 1 / 3)] = 0
        t[fullv & (posv >= 1 / 3) & (posv < 2 / 3)] = 1
        t[fullv & (posv >= 2 / 3)] = 2
        return t

    th_tr = third_of(pos_tr, full_tr)
    lo3 = [np.percentile(w_tr[th_tr == k], 0.5, axis=0) for k in range(3)]
    hi3 = [np.percentile(w_tr[th_tr == k], 99.5, axis=0) for k in range(3)]
    sh["train_range_stance"] = dict(p0_5=lo.tolist(), p99_5=hi.tolist())
    sh["train_range_by_third"] = {nm: dict(p0_5=lo3[k].tolist(), p99_5=hi3[k].tolist())
                                  for k, nm in enumerate(("early", "mid", "late"))}
    allpos = {"train": (pos_tr, full_tr)}
    for sp in EVAL_SPLITS:
        ii = raw[sp]["idx"]
        allpos[sp] = (pos[ii], raw[sp]["ph"] <= 9)
    setsrc = {"train": "train", "val": "val", "val_level_walk": "val", "ramp_ascent": "test_primary",
              "ramp_descent": "test_primary", "stair_ascent": "test_secondary",
              "stair_descent": "test_secondary"}
    for name, (ww, pp, mm) in sets.items():
        posv, fullv = allpos[setsrc[name]]
        th = third_of(posv, fullv)
        st = mm & (pp != 10)
        o = dict(all_stance=dict(n=int(st.sum()),
                                 below=((ww[st] < lo).mean(axis=0)).tolist(),
                                 above=((ww[st] > hi).mean(axis=0)).tolist()))
        pct3 = {}
        for k, nm in enumerate(("early", "mid", "late")):
            m3 = mm & (th == k)
            o[nm] = dict(n=int(m3.sum()), below=((ww[m3] < lo3[k]).mean(axis=0)).tolist(),
                         above=((ww[m3] > hi3[k]).mean(axis=0)).tolist())
            pct3[nm] = dict(pcts=np.percentile(ww[m3], PCTS, axis=0).T.tolist(),
                            mean=ww[m3].mean(axis=0).tolist())
        sh["out_of_range"][name] = o
        sh["sets"][name]["by_third"] = pct3
        # lever arms (approximate CoP offsets from calcn_r origin, m): Mz/Fy forward, -Mx/Fy lateral
        fy = ww[:, 1]
        lm = st & (fy > FY_MIN)
        dx = ww[lm, 5] / fy[lm]
        dz = -ww[lm, 3] / fy[lm]
        la = dict(n=int(lm.sum()), forward=np.percentile(dx, PCTS).tolist(),
                  lateral=np.percentile(dz, PCTS).tolist(), by_third={}, by_bin={})
        for k, nm in enumerate(("early", "mid", "late")):
            m3 = lm & (th == k)
            la["by_third"][nm] = dict(n=int(m3.sum()),
                                      forward=np.percentile(ww[m3, 5] / fy[m3], PCTS).tolist())
        for b in range(10):
            mb = lm & (pp == b)
            if mb.sum():
                la["by_bin"][str(b)] = dict(n=int(mb.sum()),
                                            forward_median=float(np.median(ww[mb, 5] / fy[mb])),
                                            forward_p25=float(np.percentile(ww[mb, 5] / fy[mb], 25)),
                                            forward_p75=float(np.percentile(ww[mb, 5] / fy[mb], 75)))
        sh["lever_arms"][name] = la
        # per-contact peaks of Fy (complete contacts whose every row is usable and in the set)
        if name == "train":
            rid = run_id[trn]
        else:
            rid = run_id[raw[setsrc[name]]["idx"]]
        ok = mm & fullv & (rid >= 0)
        rid_ok = rid[ok]
        cnt = np.bincount(rid_ok, minlength=L.size)
        whole = (cnt == L) & ~trunc_c
        keep = ok.copy()
        keep[ok] = whole[rid_ok]
        rk = rid[keep]
        early_half = posv[keep] < 0.5
        fyk = ww[keep, 1]
        pk1 = np.full(L.size, -np.inf)
        pk2 = np.full(L.size, -np.inf)
        np.maximum.at(pk1, rk[early_half], fyk[early_half])
        np.maximum.at(pk2, rk[~early_half], fyk[~early_half])
        cs = np.flatnonzero(whole)
        pk1, pk2 = pk1[cs], pk2[cs]
        sh["peaks"][name] = dict(n_contacts=int(cs.size),
                                 fy_peak_first_half=np.percentile(pk1, PCTS).tolist() if cs.size else None,
                                 fy_peak_second_half=np.percentile(pk2, PCTS).tolist() if cs.size else None,
                                 fy_peak_any=np.percentile(np.maximum(pk1, pk2), PCTS).tolist() if cs.size else None)
        dur = L[cs] / 200.0
        sh["durations"][name] = dict(n_contacts=int(cs.size),
                                     seconds=np.percentile(dur, PCTS).tolist() if cs.size else None)
    checks["seconds"] = round(time.time() - t0, 1)
    checks["inputs_md5"] = {f: md5(os.path.join(DS, f)) for f in ("frames.npz", "trials.csv", "meta.json")}
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(checks, fh, indent=1)
    with open(os.path.join(OUT, "shift.json"), "w") as fh:
        json.dump(sh, fh, indent=1)
    log(json.dumps(checks["splits"], indent=1))
    log(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
