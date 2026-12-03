#!/usr/bin/env python3
"""Amendment A13: tables (a)-(c) from results/cell_sums.npz (written by failure_compute.py).

    python3 -I -B failure_summarise.py [--n-boot 10000] [--seed 0]

Writes results/decomposition.json (a), results/wrench_error.json (b), results/moment_rmse.json (c)
and results/curves.json (per 10 % stance bin, for the figures).  Seeds are already combined in the
cell sums (sums averaged over seeds 0-2, as A7 averages squared errors over seeds before pooling).
Bootstrap: paired over subjects, frame-weighted ratio sqrt(sum_s SSE1_s / sum_s SSE2_s), draws as in
camargo/scripts/evaluate.bootstrap_ratio (rng = default_rng(seed); integers(0, k, (n_boot, k))).
"""
import sys, os  # noqa: E401
import argparse
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results")
COMP = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
JOINTS = ["hip", "knee", "ankle"]
MODELS = ["B", "G", "A", "AatB"]

CONDS = {
    "val": lambda g: g.startswith("val_"),
    "val_level_walk": lambda g: g == "val_level_walk",
    "ramps": lambda g: g.startswith("ramp_"),
    "ramp_ascent": lambda g: g.startswith("ramp_ascent_"),
    "ramp_descent": lambda g: g.startswith("ramp_descent_"),
    "stairs": lambda g: g.startswith("stair_"),
    "stair_ascent": lambda g: g.startswith("stair_ascent_"),
    "stair_descent": lambda g: g.startswith("stair_descent_"),
}
for h in (4, 5, 6, 7):
    for d in ("ascent", "descent"):
        CONDS[f"stair_{d}_{h}in"] = (lambda nm: (lambda g: g == nm))(f"stair_{d}_{h}")
PHASES = {
    "all": list(range(32)),
    "swing": [30],
    "stance": list(range(30)) + [31],
    "early": list(range(0, 10)),
    "mid": list(range(10, 20)),
    "late": list(range(20, 30)),
    "stance_truncated": [31],
}
SUBSETS = ("all22", "seen18", "unseen4")


def r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def rl(a, nd=4):
    return [r(v, nd) for v in np.ravel(a)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    with np.load(os.path.join(OUT, "cell_sums.npz"), allow_pickle=False) as z:
        Z = {k: z[k] for k in z.files}
    NS, NG, NP = (int(x) for x in Z["shape"])
    groups = [str(g) for g in Z["groups"]]
    unseen = Z["unseen"].astype(bool)
    subjects = [str(s) for s in Z["subjects"]]

    def cube(key):
        v = Z[key]
        return v.reshape((NS, NG, NP) + v.shape[1:])

    C = {k: cube(k) for k in Z if k not in ("shape", "groups", "subjects", "unseen", "ref")}

    def gmask(cond):
        return np.array([CONDS[cond](g) for g in groups])

    def smask(sub):
        return {"all22": np.ones(NS, bool), "seen18": ~unseen, "unseen4": unseen}[sub]

    def tot(key, cond, phase, sub, per_subject=False):
        v = C[key][smask(sub)][:, gmask(cond)][:, :, PHASES[phase]]
        v = v.sum(axis=(1, 2))
        return v if per_subject else v.sum(axis=0)

    def block(cond, phase, sub):
        N = tot("N", cond, phase, sub)
        if N == 0:
            return None
        out = dict(n=int(N))
        # (c) moment RMSE
        mr = {}
        for m in MODELS + ["ref"]:
            key = "ref_e2" if m == "ref" else f"{m}_e2"
            s = tot(key, cond, phase, sub)
            mr[m] = dict(per_joint=rl(np.sqrt(s / N)), pooled=r(np.sqrt(s.sum() / (3 * N))))
            if m in ("B", "G", "AatB", "A"):
                mr[m]["mean_error"] = rl(tot(f"{m}_e", cond, phase, sub) / N)
        out["moment_rmse"] = mr
        # (a) decomposition of B's error
        e2 = tot("B_e2", cond, phase, sub)              # (3,)
        ce = tot("B_ce", cond, phase, sub)              # (3, 6)
        c2 = tot("B_c2", cond, phase, sub)              # (3, 6)
        re = tot("B_re", cond, phase, sub)              # (3,)
        out["decomp"] = dict(
            share_per_joint=[rl(ce[j] / e2[j]) for j in range(3)],
            residual_share_per_joint=rl(re / e2, 8),
            share_pooled=rl(ce.sum(0) / e2.sum()),
            standalone_rms_per_joint=[rl(np.sqrt(c2[j] / N)) for j in range(3)],
            standalone_rms_pooled=rl(np.sqrt(c2.sum(0) / (3 * N))),
            msq_contribution_per_joint=[rl(ce[j] / N, 5) for j in range(3)],
            # added after A13 was written (same sums): RMSE of B if only component j were replaced by
            # the plate value, sum (e - c_j)^2 = sum e^2 - 2 sum c_j e + sum c_j^2
            swap_in_rmse_per_joint=[rl(np.sqrt(np.maximum(e2[j] - 2 * ce[j] + c2[j], 0) / N))
                                    for j in range(3)],
            swap_in_rmse_pooled=rl(np.sqrt(np.maximum(e2.sum() - 2 * ce.sum(0) + c2.sum(0), 0) / (3 * N))),
        )
        # (b) wrench
        w = tot("w_bw", cond, phase, sub) / N
        w2 = tot("w_bw2", cond, phase, sub) / N
        dw = tot("B_dw", cond, phase, sub) / N
        dw2 = tot("B_dw2", cond, phase, sub) / N
        wh = tot("B_wh", cond, phase, sub) / N
        rd2 = tot("ref_dw2", cond, phase, sub) / N
        rd = tot("ref_dw", cond, phase, sub) / N
        bg2 = tot("Bg2", cond, phase, sub) / N
        out["wrench"] = dict(mean_w_bw=rl(w), mean_w_hat=rl(wh), rms_w_bw=rl(np.sqrt(w2)),
                             B_bias=rl(dw), B_rmse=rl(np.sqrt(dw2)),
                             ref_bias=rl(rd), ref_rmse=rl(np.sqrt(rd2)),
                             Bg_column_rms=[rl(np.sqrt(bg2[j])) for j in range(3)])
        return out

    tables = {}
    for cond in CONDS:
        tables[cond] = {}
        for ph in PHASES:
            tables[cond][ph] = {}
            for sub in SUBSETS:
                b = block(cond, ph, sub)
                if b is not None:
                    tables[cond][ph][sub] = b

    # where B's stair/ramp excess over G and A@B sits (share of the SSE difference by phase)
    excess = {}
    for cond in ("val", "ramps", "ramp_ascent", "ramp_descent", "stairs", "stair_ascent", "stair_descent"):
        excess[cond] = {}
        for sub in SUBSETS:
            N_all = tot("N", cond, "all", sub)
            if N_all == 0:
                continue
            d = {}
            for ref in ("G", "AatB"):
                tot_diff = (tot("B_e2", cond, "all", sub) - tot(f"{ref}_e2", cond, "all", sub)).sum()
                rows = {}
                for ph in ("swing", "early", "mid", "late", "stance_truncated"):
                    diff = (tot("B_e2", cond, ph, sub) - tot(f"{ref}_e2", cond, ph, sub))
                    rows[ph] = dict(sse_diff_per_frame_of_cell=r(diff.sum() / (3 * N_all), 6),
                                    share_of_total_diff=r(diff.sum() / tot_diff) if tot_diff != 0 else None,
                                    per_joint_sse_diff_per_frame_of_cell=rl(diff / N_all, 6),
                                    frames=int(tot("N", cond, ph, sub)))
                d[f"B_minus_{ref}"] = dict(total_sse_diff_per_frame=r(tot_diff / (3 * N_all), 6), by_phase=rows)
            excess[cond][sub] = d

    # bootstrap ratios per direction x phase
    rng_draws = {}

    def boot(cond, ph, sub, m1, m2):
        e1 = tot(f"{m1}_e2", cond, ph, sub, per_subject=True).sum(axis=1)
        e2 = tot(f"{m2}_e2", cond, ph, sub, per_subject=True).sum(axis=1)
        n_s = tot("N", cond, ph, sub, per_subject=True)
        pres = n_s > 0
        e1, e2 = e1[pres], e2[pres]
        k = int(pres.sum())
        if k not in rng_draws:
            rng = np.random.default_rng(a.seed)
            draws = rng.integers(0, k, size=(a.n_boot, k))
            Cm = np.zeros((a.n_boot, k))
            np.add.at(Cm, (np.arange(a.n_boot)[:, None], draws), 1.0)
            rng_draws[k] = Cm
        Cm = rng_draws[k]
        obs = np.sqrt(e1.sum() / e2.sum())
        bw = np.sqrt((Cm @ e1) / (Cm @ e2))
        lo, hi = np.percentile(bw, [2.5, 97.5])
        return dict(ratio=r(obs), ci95=[r(lo), r(hi)], n_subjects=k, n_boot=a.n_boot, seed=a.seed,
                    excludes_1=bool(lo > 1 or hi < 1))

    boots = {}
    for cond in ("val", "val_level_walk", "ramps", "ramp_ascent", "ramp_descent", "stairs", "stair_ascent",
                 "stair_descent"):
        boots[cond] = {}
        for ph in ("all", "swing", "stance", "early", "mid", "late"):
            boots[cond][ph] = {}
            for sub in SUBSETS:
                if tot("N", cond, ph, sub) == 0:
                    continue
                boots[cond][ph][sub] = {f"B/{m2}": boot(cond, ph, sub, "B", m2) for m2 in ("G", "AatB")}
                boots[cond][ph][sub]["ref/B"] = boot(cond, ph, sub, "ref", "B")

    # per 10 % stance bin curves (all 22 subjects; val = 4 subjects)
    curves = {}
    for cond in ("val", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        cv = dict(bins=[f"{10 * b}-{10 * b + 10} %" for b in range(10)], models={m: [] for m in MODELS},
                  share_pooled=[], standalone_rms_pooled=[], mean_w_bw=[], mean_w_hat=[], n=[],
                  B_rmse_wrench=[], ref_rmse_wrench=[], Bg_column_rms=[])
        for b in range(10):
            PHASES["_b"] = [3 * b, 3 * b + 1, 3 * b + 2]
            blk = block(cond, "_b", "all22")
            cv["n"].append(blk["n"])
            for m in MODELS:
                cv["models"][m].append(blk["moment_rmse"][m]["per_joint"] + [blk["moment_rmse"][m]["pooled"]])
            cv["share_pooled"].append(blk["decomp"]["share_pooled"])
            cv["standalone_rms_pooled"].append(blk["decomp"]["standalone_rms_pooled"])
            cv["mean_w_bw"].append(blk["wrench"]["mean_w_bw"])
            cv["mean_w_hat"].append(blk["wrench"]["mean_w_hat"])
            cv["B_rmse_wrench"].append(blk["wrench"]["B_rmse"])
            cv["ref_rmse_wrench"].append(blk["wrench"]["ref_rmse"])
            cv["Bg_column_rms"].append(blk["wrench"]["Bg_column_rms"])
        curves[cond] = cv
    PHASES.pop("_b", None)

    meta = dict(components=COMP, joints=JOINTS, models=MODELS, subjects=subjects,
                unseen_subjects=[s for s, u in zip(subjects, unseen) if u],
                phases={k: v for k, v in PHASES.items()},
                notes=["moment RMSE in N m/kg; wrench in BW (forces) and BW m (moments, about calcn_r origin)",
                       "per-frame squared errors averaged over seeds 0-2 before pooling",
                       "ref = training-split phase-mean measured wrench through B's physics layer "
                       "(uses measured contact phase; a yardstick, not a model)",
                       "share = sum(c_j e)/sum(e^2) per joint; shares + residual share = 1"])
    for name, obj in (("decomposition.json", dict(meta=meta, tables={c: {p: {s: dict(n=b["n"], **b["decomp"])
                                                                              for s, b in v2.items()}
                                                                          for p, v2 in v.items()}
                                                                      for c, v in tables.items()})),
                      ("wrench_error.json", dict(meta=meta, tables={c: {p: {s: dict(n=b["n"], **b["wrench"])
                                                                            for s, b in v2.items()}
                                                                        for p, v2 in v.items()}
                                                                    for c, v in tables.items()})),
                      ("moment_rmse.json", dict(meta=meta, tables={c: {p: {s: dict(n=b["n"], **b["moment_rmse"])
                                                                           for s, b in v2.items()}
                                                                       for p, v2 in v.items()}
                                                                   for c, v in tables.items()},
                                                bootstrap=boots, excess=excess)),
                      ("curves.json", dict(meta=meta, curves=curves))):
        with open(os.path.join(OUT, name), "w") as fh:
            json.dump(obj, fh, indent=1)
    print("written")


if __name__ == "__main__":
    main()
