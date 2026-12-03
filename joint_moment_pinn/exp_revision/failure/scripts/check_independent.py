#!/usr/bin/env python3
"""Independent check of the A13 failure analysis (written by the checker, not by the author).

    python3 -I -B check_independent.py

Re-derives from the raw inputs, with its own code (per-trial loops from trials.csv, no reuse of
failure_compute.py / failure_summarise.py): the decomposition identity, the per-phase stair RMSE
table (B, G, A@B, A; pooled and per joint), the headline numbers of section 1 (early-stance B / G on
stair ascent with the subject bootstrap, the early third's share of B's stair excess over G, the Mz
attribution shares, the Mz / Fy offsets in the first 10 % of stance, the stairs-to-ramps stance
ratios), plus adversarial checks (stance flag against the right-foot plate force, swing frames with
load, contact runs that cross labels, long contacts, subjects per cell, seed averaging).
Writes results/check_independent.json.  Inputs are read only; LUMI files are loaded as data.
"""
import sys, os  # noqa: E401
import csv
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
PROJECT = os.path.dirname(os.path.dirname(FOLDER))
DS = os.path.join(PROJECT, "camargo_data", "dataset_a7")
INFER = os.path.join(PROJECT, "camargo_data", "infer_a10")
RES = os.path.join(PROJECT, "camargo_data", "lumi_results_a7")
OUT = os.path.join(FOLDER, "results")
RUNS = {"B": "B_h512_d3_lr1e-3", "G": "G_c128_L4_lr1e-3", "A": "A_h256_d4_lr1e-3", "AatB": "A_h512_d3_lr1e-3"}
SPLIT = {"val": 1, "test_primary": 2, "test_secondary": 3}


def main():
    meta = json.load(open(os.path.join(DS, "meta.json")))
    labels = list(meta["labels"])
    subjects = list(meta["subjects"])
    fr = np.load(os.path.join(DS, "frames.npz"), allow_pickle=False)
    valid = fr["valid"].astype(bool)
    stance = fr["stance"].astype(bool)
    subj = fr["subj"].astype(int)
    lab = fr["label_id"].astype(int)
    split = fr["split"].astype(int)
    n = valid.size
    Y = np.load(os.path.join(DS, "Y.npy"), mmap_mode="r")
    T0 = np.load(os.path.join(DS, "tau0n.npy"), mmap_mode="r")
    BG = np.load(os.path.join(DS, "Bg.npy"), mmap_mode="r")
    W = np.load(os.path.join(DS, "w_bw.npy"), mmap_mode="r")
    out = {}

    # ---- contacts: per-trial loop over trials.csv (independent of trial_id diffs)
    pos = np.full(n, np.nan)
    third = np.full(n, -1, dtype=np.int8)       # 0/1/2 complete contacts, 3 truncated stance, -1 swing
    clen = np.zeros(n, dtype=np.int64)
    cid = np.full(n, -1, dtype=np.int64)
    ncont = ntr = 0
    long_runs = []
    with open(os.path.join(DS, "trials.csv")) as fh:
        trials = list(csv.DictReader(fh))
    lab_cross = 0
    for t in trials:
        a, m = int(t["start_row"]), int(t["n_frames"])
        st = stance[a:a + m].astype(np.int8)
        d = np.diff(np.r_[0, st, 0])
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)          # exclusive
        for s0, e0 in zip(starts, ends):
            L = e0 - s0
            rows = np.arange(a + s0, a + e0)
            cid[rows] = ncont
            clen[rows] = L
            trunc = (s0 == 0) or (e0 == m)
            if trunc:
                third[rows] = 3
                ntr += 1
            else:
                p = (np.arange(L) + 0.5) / L
                pos[rows] = p
                third[rows] = np.where(p < 1 / 3, 0, np.where(p < 2 / 3, 1, 2))
                if len(np.unique(lab[rows])) > 1:
                    lab_cross += 1
            if L > 400:
                long_runs.append((t["trial"], t["subject"], int(L), bool(trunc),
                                  int(valid[rows].sum())))
            ncont += 1
    out["contacts"] = dict(n=ncont, truncated=ntr, complete_crossing_label_change=lab_cross)

    usable_all = valid.copy()
    for a0 in range(0, n, 1 << 21):
        usable_all[a0:a0 + (1 << 21)] &= np.isfinite(Y[a0:a0 + (1 << 21)]).all(1)

    # long contacts (> 2 s) holding usable test rows
    lr_use = [r for r in long_runs if r[4] > 0]
    out["long_contacts_over_2s_with_valid_rows"] = dict(n=len(lr_use), examples=lr_use[:10])

    # ---- stance flag vs right-foot plate force (all usable rows of every split)
    fy = np.empty(n, dtype=np.float32)
    for a0 in range(0, n, 1 << 21):
        fy[a0:a0 + (1 << 21)] = W[a0:a0 + (1 << 21), 1]
    u = usable_all
    out["stance_vs_Fy"] = dict(
        stance_rows_Fy_below_0p05BW=float((fy[u & stance] < 0.05).mean()),
        stance_rows_complete_mid_third_Fy_below_0p05BW=float((fy[u & (third == 1)] < 0.05).mean()),
        swing_rows_Fy_above_0p2BW=float((fy[u & ~stance] > 0.2).mean()),
        swing_rows_Fy_above_0p2BW_n=int((u & ~stance & (fy > 0.2)).sum()))
    # distance of loaded swing rows to the nearest stance row of the same trial
    ls = np.flatnonzero(u & ~stance & (fy > 0.2))
    st_idx = np.flatnonzero(stance)
    j = np.searchsorted(st_idx, ls)
    dprev = np.where(j > 0, ls - st_idx[np.maximum(j - 1, 0)], 10 ** 9)
    dnext = np.where(j < st_idx.size, st_idx[np.minimum(j, st_idx.size - 1)] - ls, 10 ** 9)
    dist = np.minimum(dprev, dnext)
    out["stance_vs_Fy"]["loaded_swing_rows_distance_to_stance_frames_pcts_50_95_100"] = \
        np.percentile(dist, [50, 95, 100]).tolist() if dist.size else None

    # ---- per split: predictions, identity, cells
    per = {}
    for sp in ("val", "test_primary", "test_secondary"):
        idx = np.flatnonzero(u & (split == SPLIT[sp]))
        y = np.asarray(Y[idx], np.float64)
        t0 = np.asarray(T0[idx], np.float64)
        bg = np.asarray(BG[idx], np.float64)
        w = np.asarray(W[idx], np.float64)
        rec = dict(idx=idx, y=y, w=w, bg=bg, subj=subj[idx], lab=np.array(labels + [""])[lab[idx]],
                   third=third[idx], pos=pos[idx], stance=stance[idx])
        r = y - t0 - np.einsum("nij,nj->ni", bg, w)
        rec["oracle_max"] = float(np.abs(r).max())
        se = {}
        for mname, run in RUNS.items():
            acc = np.zeros_like(y)
            for s in (0, 1, 2):
                ip = np.load(os.path.join(RES, f"{run}_s{s}", f"idx_{sp}.npy"), allow_pickle=False)
                assert np.array_equal(ip, idx), (run, s, sp)
                p = np.load(os.path.join(RES, f"{run}_s{s}", f"pred_{sp}.npy"), allow_pickle=False).astype(np.float64)
                acc += (p - y) ** 2 / 3
            se[mname] = acc
        # B decomposition per seed
        ce = np.zeros((idx.size, 3, 6))
        c2 = np.zeros((idx.size, 3, 6))
        e2 = np.zeros((idx.size, 3))
        ident = []
        for s in (0, 1, 2):
            wh = np.load(os.path.join(INFER, f"{RUNS['B']}_s{s}", f"wrench_{sp}.npy"), allow_pickle=False).astype(np.float64)
            pb = np.load(os.path.join(RES, f"{RUNS['B']}_s{s}", f"pred_{sp}.npy"), allow_pickle=False).astype(np.float64)
            c = bg * (wh - w)[:, None, :]
            e = pb - y                                         # stored prediction this time
            ident.append(float(np.abs(e - (c.sum(2) - r)).max()))
            ce += c * e[:, :, None] / 3
            c2 += c ** 2 / 3
            e2 += e ** 2 / 3
            if s == 0:
                rec["wh0"] = wh
        rec["identity_stored_pred_max"] = ident
        rec["se"], rec["ce"], rec["e2"], rec["c2"] = se, ce, e2, c2
        per[sp] = rec
        print(sp, idx.size, flush=True)

    def mask(rec, kind):
        L = rec["lab"]
        return {"stair_ascent": L == "stairascent", "stair_descent": L == "stairdescent",
                "stairs": np.isin(L, ["stairascent", "stairdescent"]),
                "ramps": np.isin(L, ["rampascent", "rampdescent"]),
                "ramp_ascent": L == "rampascent"}[kind]

    def phm(rec, ph):
        t = rec["third"]
        return {"all": np.ones(t.size, bool), "swing": t == -1, "early": t == 0, "mid": t == 1, "late": t == 2,
                "stance": t >= 0}[ph]

    out["identity"] = {sp: dict(oracle_residual_max=per[sp]["oracle_max"],
                                max_abs_e_stored_minus_sum_c_plus_r=per[sp]["identity_stored_pred_max"])
                       for sp in per}

    # ---- per-phase table, stairs, and comparison with moment_rmse.json
    mr = json.load(open(os.path.join(OUT, "moment_rmse.json")))["tables"]
    tab = {}
    maxdiff = 0.0
    for cond in ("stair_ascent", "stair_descent"):
        rec = per["test_secondary"]
        for ph in ("all", "swing", "early", "mid", "late"):
            mm = mask(rec, cond) & phm(rec, ph)
            row = {}
            for mname in RUNS:
                s = rec["se"][mname][mm]
                pj = np.sqrt(s.mean(0))
                pooled = float(np.sqrt(s.mean()))
                row[mname] = dict(pooled=pooled, per_joint=pj.tolist())
                ref = mr[cond][ph]["all22"][mname]
                maxdiff = max(maxdiff, abs(ref["pooled"] - pooled), *np.abs(np.array(ref["per_joint"]) - pj))
            row["n"] = int(mm.sum())
            assert row["n"] == mr[cond][ph]["all22"]["n"], (cond, ph)
            tab[f"{cond}/{ph}"] = row
    out["stair_phase_table"] = tab
    out["stair_phase_table_max_abs_diff_vs_moment_rmse_json"] = maxdiff

    # ---- bootstrap (own implementation of the evaluate.bootstrap_ratio draws)
    def boot(rec, mm, m1, m2, nb=10000, seed=0):
        ss = rec["subj"][mm]
        su = np.unique(ss)
        e1 = np.array([rec["se"][m1][mm][ss == k].sum() for k in su])
        e2 = np.array([rec["se"][m2][mm][ss == k].sum() for k in su])
        k = su.size
        dr = np.random.default_rng(seed).integers(0, k, size=(nb, k))
        b = np.sqrt(e1[dr].sum(1) / e2[dr].sum(1))
        return dict(ratio=float(np.sqrt(e1.sum() / e2.sum())), ci=np.percentile(b, [2.5, 97.5]).tolist(), k=int(k))

    rec = per["test_secondary"]
    h = {}
    h["B/G_stair_ascent_early"] = boot(rec, mask(rec, "stair_ascent") & phm(rec, "early"), "B", "G")
    h["B/G_stairs_early"] = boot(rec, mask(rec, "stairs") & phm(rec, "early"), "B", "G")
    h["B/G_stairs_all"] = boot(rec, mask(rec, "stairs"), "B", "G")
    # subjects per stair cell
    h["subjects_per_stair_cell"] = {f"{c}/{p}": int(np.unique(rec["subj"][mask(rec, c) & phm(rec, p)]).size)
                                    for c in ("stair_ascent", "stair_descent") for p in ("swing", "early", "mid", "late")}
    # early share of B-G excess over all stair frames (incl. truncated stance as its own phase)
    ms = mask(rec, "stairs")
    d = (rec["se"]["B"] - rec["se"]["G"]).sum(1)
    tot = d[ms].sum()
    h["excess_share_stairs_B_minus_G"] = {p: float(d[ms & m].sum() / tot) for p, m in
                                          (("swing", rec["third"] == -1), ("early", rec["third"] == 0),
                                           ("mid", rec["third"] == 1), ("late", rec["third"] == 2),
                                           ("truncated", rec["third"] == 3))}
    h["excess_per_frame_stairs_B_minus_G"] = float(tot / (3 * ms.sum()))
    # truncated-stance share in validation (the excess table omits it)
    rv = per["val"]
    dv = (rv["se"]["B"] - rv["se"]["G"]).sum(1)
    dva = (rv["se"]["B"] - rv["se"]["AatB"]).sum(1)
    h["val_truncated_share_of_excess"] = dict(G=float(dv[rv["third"] == 3].sum() / dv.sum()),
                                              AatB=float(dva[rv["third"] == 3].sum() / dva.sum()),
                                              truncated_rows=int((rv["third"] == 3).sum()), rows=int(rv["third"].size))
    # Mz attribution shares (joints pooled) early stance
    for c in ("stair_ascent", "stair_descent"):
        mm = mask(rec, c) & phm(rec, "early")
        h[f"share_pooled_{c}_early"] = (rec["ce"][mm].sum((0, 1)) / rec["e2"][mm].sum()).tolist()
    # forward offset Mz / Fy, first 10 % of complete-contact stance, Fy > 0.2 BW
    def off(w, p, extra):
        mm = extra & (p < 0.1) & (w[:, 1] > 0.2)
        return float(np.median(w[mm, 5] / w[mm, 1])), int(mm.sum())
    h["offset_first10_stair_ascent"] = off(rec["w"], rec["pos"], mask(rec, "stair_ascent"))
    h["offset_first10_stair_descent"] = off(rec["w"], rec["pos"], mask(rec, "stair_descent"))
    trn = np.flatnonzero(u & (split == 0))
    wtr = np.asarray(W[trn], np.float64)
    h["offset_first10_train"] = off(wtr, pos[trn], np.ones(trn.size, bool))
    # stairs / ramps stance RMSE ratio
    rp = per["test_primary"]
    for mname in RUNS:
        a1 = np.sqrt(rec["se"][mname][ms & (rec["third"] >= 0)].mean())
        a2 = np.sqrt(rp["se"][mname][mask(rp, "ramps") & (rp["third"] >= 0)].mean())
        h[f"stance_stairs_over_ramps_{mname}"] = float(a1 / a2)
    # alternative seed handling: RMSE of the seed-mean prediction (not used by A7) for comparison
    out["headline"] = h

    # swap-in RMSE (B with plate component j), joints pooled, from per-row seed-averaged sums
    dec = json.load(open(os.path.join(OUT, "decomposition.json")))["tables"]
    sw, swd = {}, 0.0
    for c in ("stair_ascent", "stair_descent"):
        for ph in ("early", "mid", "late"):
            mm = mask(rec, c) & phm(rec, ph)
            v = np.sqrt((rec["e2"][mm].sum() - 2 * rec["ce"][mm].sum((0, 1)) + rec["c2"][mm].sum((0, 1)))
                        / (3 * mm.sum()))
            sw[f"{c}/{ph}"] = dict(swap_in=v.tolist(), B=float(np.sqrt(rec["e2"][mm].mean())),
                                   largest=["Fx", "Fy", "Fz", "Mx", "My", "Mz"][int(np.argmax(v))])
            swd = max(swd, float(np.abs(v - np.array(dec[c][ph]["all22"]["swap_in_rmse_pooled"])).max()))
    out["swap_in_stairs"] = sw
    out["swap_in_max_abs_diff_vs_decomposition_json"] = swd
    # lateral offset -Mx / Fy in the early third (Fy > 0.2 BW): Mx shift with or without a CoP shift
    def lat(w, p, extra):
        mm = extra & (p < 1 / 3) & (w[:, 1] > 0.2)
        return dict(median=float(np.median(-w[mm, 3] / w[mm, 1])), Fy_mean=float(w[mm, 1].mean()), n=int(mm.sum()))
    out["lateral_offset_early"] = dict(train=lat(wtr, pos[trn], np.ones(trn.size, bool)),
                                       stair_ascent=lat(rec["w"], rec["pos"], mask(rec, "stair_ascent")),
                                       stair_descent=lat(rec["w"], rec["pos"], mask(rec, "stair_descent")))
    # training references without long (> 1.5 s, standing) contacts
    ltr = clen[trn] <= 300
    out["train_refs_without_contacts_over_1p5s"] = dict(
        share_of_complete_stance_rows_in_long_contacts=float((clen[trn][np.isfinite(pos[trn])] > 300).mean()),
        offset_first10=off(wtr, pos[trn], ltr), offset_first10_all=h["offset_first10_train"],
        offset_early_third_median=float(np.median((wtr[:, 5] / wtr[:, 1])[ltr & (pos[trn] < 1 / 3) & (wtr[:, 1] > 0.2)])),
        offset_early_third_median_all=float(np.median((wtr[:, 5] / wtr[:, 1])[(pos[trn] < 1 / 3) & (wtr[:, 1] > 0.2)])))
    for sp, nm in (("test_primary", "ramps"), ("test_secondary", "stairs")):
        rr = per[sp]
        st = rr["third"] >= 0
        out[f"max_contact_s_{nm}"] = float(clen[rr["idx"]][st].max() / 200.0)
    with open(os.path.join(OUT, "check_independent.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != "stair_phase_table"}, indent=1, default=str))


if __name__ == "__main__":
    main()
