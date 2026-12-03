#!/usr/bin/env python3
"""Amendment A13: build results/FAILURE_ANALYSIS.md from results/*.json (never hand-edit the md).

    python3 -I -B build_failure_report.py

Derived numbers that are not stored elsewhere (bias share of the MSE, ratios of RMSEs between
conditions) are computed here and written to results/report_numbers.json.
"""
import sys, os  # noqa: E401
import json
import re
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
RES = os.path.join(FOLDER, "results")
COMP = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
JOINTS = ["hip", "knee", "ankle"]
ML = {"B": "B", "G": "G", "AatB": "A@B", "A": "A"}
CL = {"val": "validation (4 never-seen subjects, treadmill + level)", "val_level_walk": "level walking, 0 deg reference (4 never-seen subjects)",
      "ramps": "ramps", "ramp_ascent": "ramp ascent", "ramp_descent": "ramp descent", "stairs": "stairs",
      "stair_ascent": "stair ascent", "stair_descent": "stair descent", "train": "training split (18 subjects)"}
PL = {"all": "all frames", "swing": "swing", "stance": "stance", "early": "stance, early third",
      "mid": "stance, mid third", "late": "stance, late third"}
SL = {"all22": "all 22", "seen18": "18 seen", "unseen4": "4 never seen"}


def load(n):
    with open(os.path.join(RES, n)) as fh:
        return json.load(fh)


def f(x, nd=3):
    if x is None:
        return "n/a"
    return f"{x:.{nd}f}"


def pct(x, nd=1):
    v = round(100 * x, nd) + 0.0  # no '-0 %'
    return f"{v:.{nd}f} %"


def ci(b, nd=3):
    lo, hi = b["ci95"]
    return f"{f(b['ratio'], nd)} [{f(lo, nd)}, {f(hi, nd)}]"


def reading(b):
    lo, hi = b["ci95"]
    if lo <= 1 <= hi:
        return f"no detectable difference (MDR {f((hi - lo) / 2, 3)})"
    return "B higher" if b["ratio"] > 1 else "B lower"


def reading_ref(b):
    lo, hi = b["ci95"]
    if lo <= 1 <= hi:
        return f"no detectable difference (MDR {f((hi - lo) / 2, 3)})"
    return "B's moments lower" if b["ratio"] > 1 else "B's moments higher"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    chk = load("checks.json")
    mr = load("moment_rmse.json")
    T = mr["tables"]
    BT = mr["bootstrap"]
    EX = mr["excess"]
    D = load("decomposition.json")["tables"]
    W = load("wrench_error.json")["tables"]
    S = load("shift.json")
    cv = load("curves.json")["curves"]
    with open(os.path.join(os.path.dirname(os.path.dirname(FOLDER)), "camargo", "PRE_SPEC.md")) as fh:
        a13 = next(l.strip() for l in fh if l.startswith("## Amendment A13"))

    num = {}
    CK = load("check_independent.json")
    tw = CK["train_refs_without_contacts_over_1p5s"]
    off_shift = max(abs(tw["offset_first10"][0] - tw["offset_first10_all"][0]),
                    abs(tw["offset_early_third_median"] - tw["offset_early_third_median_all"]))

    def add_check_section(w):
        _check_section(w, CK, T, D, BT, EX, S, la, chk)

    def m(cond, ph, model, sub="all22", joint=None):
        b = T[cond][ph][sub][model]
        return b["pooled"] if joint is None else b["per_joint"][joint]

    # derived: share of the squared error explained by the mean error (bias^2 / MSE), per model, cell
    def bias_share(cond, ph, model, sub="all22"):
        b = T[cond][ph][sub][model]
        bias = np.array(b["mean_error"])
        rm = np.array(b["per_joint"])
        return float((bias ** 2).sum() / (rm ** 2).sum())

    for cond in ("val", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        for ph in ("early", "mid", "late"):
            for model in ("B", "G", "AatB"):
                num[f"bias_share_{cond}_{ph}_{model}"] = bias_share(cond, ph, model)
    for model in ("B", "G", "AatB", "A"):
        num[f"stance_rmse_stairs_over_ramps_{model}"] = m("stairs", "stance", model) / m("ramps", "stance", model)
        num[f"early_rmse_stairs_over_ramps_{model}"] = m("stairs", "early", model) / m("ramps", "early", model)
    ex_st = EX["stairs"]["all22"]["B_minus_G"]
    ex_sa = EX["stairs"]["all22"]["B_minus_AatB"]

    L = []
    w = L.append
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    w("# Where and why the physics-layer MLP (B) loses on the stairs: descriptive failure analysis")
    w("")
    w(f"Generated {now} by `exp_revision/failure/scripts/build_failure_report.py` from `results/*.json`; do not edit by hand. "
      f"Plan: `camargo/PRE_SPEC.md`, {a13.lstrip('# ')}, written before any number of this analysis was computed. "
      "Everything here is **exploratory and descriptive** (post-unblinding, no gate, no verdict); it changes no earlier "
      "result. Nothing was trained and no forward pass was run: B's implied wrench is the stored A10 inference output "
      "(`camargo_data/infer_a10`), the predictions are the stored A7 runs. Data: Camargo et al. 2021, 22 healthy adults; "
      "models trained on treadmill and level walking only (A7). Pre-specified in A13: items (a)-(d) below (sections 3-6: the decomposition shares and stand-alone RMS, the "
      "wrench bias and RMSE against the zero and phase-mean references, the moment RMSE per phase with the B / G and "
      "B / A@B bootstrap ratios, the distribution of the measured wrench). Added after A13 was written, from the same "
      "sums, and exploratory in a second sense: the 'swap-in' RMSE and the Bg gain table in section 4, the bias share of "
      "the MSE (section 1 item 2), the B-minus-G / B-minus-A@B squared-error split by phase and the per-height table in "
      "section 3, the stairs-to-ramps RMSE ratios (section 1 item 5), and the phase-mean wrench put through the physics "
      "layer with its bootstrap ratio (section 5).")
    w("")
    w("Models: B = MLP + physics layer (tau = tau0n + Bg w_hat, hard inverse dynamics; B_h512_d3_lr1e-3), "
      "G = temporal convolutional net (G_c128_L4_lr1e-3), A = MLP (A_h256_d4_lr1e-3), A@B = MLP at B's size "
      "(A_h512_d3_lr1e-3); seeds 0-2 each. RMSE in N m/kg with per-frame squared errors averaged over the three "
      "seeds before pooling (as in A7). Wrench w = [Fx, Fy, Fz, Mx, My, Mz] of the right foot in the pelvis-heading "
      "frame (A9): x forward, y vertical, z right; forces in body weights (BW), moments in BW m about the calcn_r "
      "origin (heel bone). Mz is therefore the sagittal-plane moment of the plate force about the heel, roughly "
      "Fy times the forward distance of the centre of pressure from the heel.")
    w("")
    w("Phases: swing = right foot off the ground; stance split into thirds of each contact (early = loading, mid, "
      "late = push-off), from the contact runs of `frames.npz` (contacts cut by a trial edge are kept out of the thirds; "
      f"{chk['contacts']['n_truncated']:,} of {chk['contacts']['n_contacts']:,} contacts). Subject sets: all 22 "
      "(18 seen in training on level walking, 4 never seen); the validation split has the 4 never-seen subjects only. "
      "CIs: 95 % paired subject bootstrap, 10 000 resamples, seed 0, frame-weighted (the draws of "
      "`evaluate.bootstrap_ratio`); descriptive, no multiplicity adjustment. A CI that covers 1 is reported as "
      "no detectable difference, with MDR = half the CI width.")
    w("")

    # ------------------------------------------------------------------ 1 main finding
    sa, sd = "stair_ascent", "stair_descent"
    b_sa_e, b_sd_e = BT[sa]["early"]["all22"]["B/G"], BT[sd]["early"]["all22"]["B/G"]
    w("## 1. Main finding")
    w("")
    w(f"1. **Where.** B's stair loss is a stance loss concentrated in the first third of each contact (loading). "
      f"Over all stair frames B's squared error exceeds G's by {f(ex_st['total_sse_diff_per_frame'], 4)} (N m/kg)^2 per "
      f"frame (joints pooled); the early stance third contributes {pct(ex_st['by_phase']['early']['share_of_total_diff'], 0)} "
      f"of that difference, the mid third {pct(ex_st['by_phase']['mid']['share_of_total_diff'], 0)}, the late third "
      f"{pct(ex_st['by_phase']['late']['share_of_total_diff'], 0)} and swing "
      f"{pct(ex_st['by_phase']['swing']['share_of_total_diff'], 0)} (B is lower than G in swing, both directions pooled). Against A@B the early "
      f"third carries {pct(ex_sa['by_phase']['early']['share_of_total_diff'], 0)} and the mid third "
      f"{pct(ex_sa['by_phase']['mid']['share_of_total_diff'], 0)}. "
      f"Early-stance RMSE, 22 subjects: stair ascent B {f(m(sa, 'early', 'B'))} against G {f(m(sa, 'early', 'G'))} "
      f"(B / G {ci(b_sa_e)}), stair descent B {f(m(sd, 'early', 'B'))} against G {f(m(sd, 'early', 'G'))} "
      f"(B / G {ci(b_sd_e)}). The concentration is a property of the two directions pooled: on stair ascent B is above "
      f"G in all three stance thirds (the early third holds {pct(EX[sa]['all22']['B_minus_G']['by_phase']['early']['share_of_total_diff'], 0)} "
      f"of the ascent excess), on stair descent only in the early third. By third, B / G on stair ascent: "
      f"{'; '.join(p + ' ' + ci(BT[sa][p]['all22']['B/G']) for p in ('early', 'mid', 'late'))}; on stair descent: "
      f"{'; '.join(p + ' ' + ci(BT[sd][p]['all22']['B/G']) for p in ('early', 'mid', 'late'))}; swing, both "
      f"directions: {ci(BT['stairs']['swing']['all22']['B/G'])} (section 3).")
    w("")
    w(f"2. **Which joints.** On stair ascent, early stance: hip B {f(m(sa, 'early', 'B', joint=0))} against G "
      f"{f(m(sa, 'early', 'G', joint=0))}, knee {f(m(sa, 'early', 'B', joint=1))} against {f(m(sa, 'early', 'G', joint=1))}, "
      f"ankle {f(m(sa, 'early', 'B', joint=2))} against {f(m(sa, 'early', 'G', joint=2))}. On stair descent, early "
      f"stance: hip {f(m(sd, 'early', 'B', joint=0))} against {f(m(sd, 'early', 'G', joint=0))}, knee "
      f"{f(m(sd, 'early', 'B', joint=1))} against {f(m(sd, 'early', 'G', joint=1))}, ankle "
      f"{f(m(sd, 'early', 'B', joint=2))} against {f(m(sd, 'early', 'G', joint=2))}. B's early-stance error on the stairs "
      f"has a positive mean at all three joints (ascent {', '.join(f(x) for x in T[sa]['early']['all22']['B']['mean_error'])}; "
      f"descent {', '.join(f(x) for x in T[sd]['early']['all22']['B']['mean_error'])} N m/kg, hip/knee/ankle, target sign "
      f"convention); the mean error accounts for {pct(num[f'bias_share_{sa}_early_B'], 0)} (ascent) and "
      f"{pct(num[f'bias_share_{sd}_early_B'], 0)} (descent) of B's early-stance mean square error, against "
      f"{pct(num[f'bias_share_{sa}_early_G'], 0)} and {pct(num[f'bias_share_{sd}_early_G'], 0)} for G.")
    w("")
    dsa, dsd = D[sa]["early"]["all22"], D[sd]["early"]["all22"]
    wsa, wsd = W[sa]["early"]["all22"], W[sd]["early"]["all22"]
    wvl, wv = W["val_level_walk"]["early"]["all22"], W["val"]["early"]["all22"]
    mzc = chk["splits"]["test_secondary"]["Bg_Mz_column"]
    w(f"3. **Which wrench component (exact decomposition).** B's moment error is exactly Bg (w_hat - w_bw) (oracle "
      f"residual below {f(max(chk['splits'][s]['oracle_residual_max_abs'] for s in chk['splits']) * 1e6, 1)}e-6 N m/kg). "
      f"In early stance on the stairs the error lines up with the Mz component: its attribution share of B's mean "
      f"square error (joints pooled) is {f(dsa['share_pooled'][5], 2)} on ascent and {f(dsd['share_pooled'][5], 2)} on "
      f"descent, i.e. more than the whole error, with Fx, Fy and Mx partly cancelling it (shares "
      f"{', '.join(f(dsd['share_pooled'][k], 2) for k in (0, 1, 3))} on descent). The Bg entry of Mz is negative on "
      f"every usable row at all three joints (stair means {', '.join(f(x, 2) for x in mzc['mean'])} N m/kg per BW m, "
      f"hip/knee/ankle; 1st-99th percentile over all stair rows {f(min(mzc['p1']), 2)} to {f(max(mzc['p99']), 2)}), so an "
      f"Mz error shifts the hip, knee and ankle moments together, by similar amounts and with the same sign. Mean Mz in early stance, plates against B: stair ascent {f(wsa['mean_w_bw'][5])} against "
      f"{f(wsa['mean_w_hat'][5])} BW m (bias {f(wsa['B_bias'][5])}), stair descent {f(wsd['mean_w_bw'][5])} against "
      f"{f(wsd['mean_w_hat'][5])} (bias {f(wsd['B_bias'][5])}); level walking (4 never-seen subjects) {f(wvl['mean_w_bw'][5])} against "
      f"{f(wvl['mean_w_hat'][5])} (bias {f(wvl['B_bias'][5])}). B's early-stance Mz changes little from level walking to "
      f"the stairs while the plates' Mz rises (figure f4).")
    w("")
    la = S["lever_arms"]
    oor_max = max(b + a for c in ('stair_ascent', 'stair_descent')
                  for b, a in zip(S['out_of_range'][c]['all_stance']['below'], S['out_of_range'][c]['all_stance']['above']))
    w(f"4. **What changed in the target.** Component by component the stair wrench lies mostly inside the training "
      f"range (at most {pct(oor_max, 1)} "
      f"of stair stance frames outside the training 0.5-99.5 percentile range of any one component). What differs is "
      f"the shape over the contact: the plate force starts further forward of the heel. The median forward offset "
      f"Mz / Fy in the first 10 % of stance is {f(la['stair_ascent']['by_bin']['0']['forward_median'])} m (ascent) and "
      f"{f(la['stair_descent']['by_bin']['0']['forward_median'])} m (descent), against "
      f"{f(la['train']['by_bin']['0']['forward_median'])} m in training and {f(la['val_level_walk']['by_bin']['0']['forward_median'])} m "
      f"on level walking (approximate: ignores the height term of r x F; figure f5); over the early third the "
      f"median is {f(la['stair_ascent']['by_third']['early']['forward'][4])} / "
      f"{f(la['stair_descent']['by_third']['early']['forward'][4])} m against "
      f"{f(la['train']['by_third']['early']['forward'][4])} m in training. In plain words: the stair contacts look like "
      f"forefoot or midfoot loading rather than heel strike, and B's early-stance Mz stays close to its level-walking "
      f"value.")
    w("")
    w(f"5. **Absolute size.** From ramp ascent to stair ascent B's early-stance RMSE rises "
      f"{f(m(sa, 'early', 'B') / m('ramp_ascent', 'early', 'B'), 2)} times ({f(m('ramp_ascent', 'early', 'B'))} -> "
      f"{f(m(sa, 'early', 'B'))}), while the data-only models are "
      f"lower on the stairs than on the ramps (G {f(m('ramp_ascent', 'early', 'G'))} -> {f(m(sa, 'early', 'G'))}). Over "
      f"all stance frames the stairs-to-ramps RMSE ratio is {f(num['stance_rmse_stairs_over_ramps_B'], 2)} for B, "
      f"{f(num['stance_rmse_stairs_over_ramps_G'], 2)} for G, {f(num['stance_rmse_stairs_over_ramps_AatB'], 2)} for A@B "
      f"and {f(num['stance_rmse_stairs_over_ramps_A'], 2)} for A. B's stair loss is therefore partly B getting worse "
      f"and partly the comparators getting better from ramps to stairs (different frames and conditions; a description, "
      f"not a within-frame change).")
    w("")
    w(f"6. **Subject sets.** The early-stance stair loss is clearer on the 18 subjects seen in training on level walking "
      f"(B / G {ci(BT['stairs']['early']['seen18']['B/G'])}) than on the 4 never-seen subjects "
      f"({ci(BT['stairs']['early']['unseen4']['B/G'])}; 4 subjects, descriptive). Over all stair frames the 4 never-seen "
      f"subjects show no detectable difference between B and G ({ci(BT['stairs']['all']['unseen4']['B/G'])}).")
    w("")

    # ------------------------------------------------------------------ 2 checks
    w("## 2. Checks")
    w("")
    rows = []
    for sp in ("val", "test_primary", "test_secondary"):
        c = chk["splits"][sp]
        rows.append([sp, f"{c['n']:,}", f"{c['oracle_residual_max_abs']:.2e}",
                     f"{max(x['max_abs_pred_recomputed_minus_stored'] for x in c['B_checks']):.2e}",
                     f"{max(x['max_abs_e_minus_sum_c_plus_r'] for x in c['B_checks']):.1e}"])
    w(table(["split", "usable rows", "max abs(Y - tau0n - Bg w_bw)", "max abs(tau0n + Bg w_hat - stored pred_B), 3 seeds",
             "max abs(e - (sum_j c_j - r))"], rows))
    w("")
    tr = chk["train_reference"]
    w(f"Every run's idx file equals the usable rows of the split; the recomputed and stored B squared-error sums differ by "
      f"a relative {chk['B_sse_recomputed_vs_stored_rel_diff']:.1e}. The pooled RMSEs of section 3 reproduce the A7 report "
      f"(stairs B {f(m('stairs', 'all', 'B'), 4)}, G {f(m('stairs', 'all', 'G'), 4)}, A@B {f(m('stairs', 'all', 'AatB'), 4)}, "
      f"A {f(m('stairs', 'all', 'A'), 4)}; ramps B {f(m('ramps', 'all', 'B'), 4)}; validation B {f(m('val', 'all', 'B'), 4)}). "
      f"The bootstrap here uses 10 000 resamples (A7 used 1 000), so CIs can differ slightly from the A7 report. "
      f"Swing wrench (checked, not assumed): the measured w_bw is not exactly zero in swing (consistent with the 6 Hz "
      f"filtering of the plate signal across contact edges, A10 report section 7.8); training swing RMS "
      f"[{', '.join(f(x, 4) for x in tr['swing_rms_w_bw'])}], maximum |Fy| {f(tr['swing_max_abs_w_bw'][1], 2)} BW. "
      f"In swing B's error is therefore Bg (w_hat - w_bw), which is close to Bg w_hat.")
    w("")

    # ------------------------------------------------------------------ 3 moment RMSE
    w("## 3. (c) Moment RMSE per phase, direction and joint (N m/kg)")
    w("")
    w("Pooled over hip, knee and ankle; 22 subjects for ramps and stairs, the 4 never-seen subjects for validation. "
      "Frames per cell in the last column. Figure f1 shows the same per 10 % of stance.")
    w("")
    rows = []
    for cond in ("val", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        for ph in ("all", "swing", "early", "mid", "late"):
            b = T[cond][ph]["all22"]
            rows.append([CL[cond], PL[ph]] + [f(b[mm]["pooled"]) for mm in ("B", "G", "AatB", "A")] + [f"{b['n']:,}"])
    w(table(["condition", "phase", "B", "G", "A@B", "A", "frames"], rows))
    w("")
    w("Per joint (hip / knee / ankle), stairs:")
    w("")
    rows = []
    for cond in ("stair_ascent", "stair_descent"):
        for ph in ("swing", "early", "mid", "late"):
            b = T[cond][ph]["all22"]
            rows.append([CL[cond], PL[ph]] + [" / ".join(f(x) for x in b[mm]["per_joint"]) for mm in ("B", "G", "AatB", "A")])
    w(table(["condition", "phase", "B", "G", "A@B", "A"], rows))
    w("")
    w("Per joint, reference conditions (hip / knee / ankle):")
    w("")
    rows = []
    for cond in ("val", "ramp_ascent", "ramp_descent"):
        for ph in ("early", "mid", "late"):
            b = T[cond][ph]["all22"]
            rows.append([CL[cond], PL[ph]] + [" / ".join(f(x) for x in b[mm]["per_joint"]) for mm in ("B", "G", "AatB", "A")])
    w(table(["condition", "phase", "B", "G", "A@B", "A"], rows))
    w("")
    w("Ratios of pooled RMSE with the subject bootstrap (B / G, B / A@B):")
    w("")
    rows = []
    for cond in ("ramps", "ramp_ascent", "ramp_descent", "stairs", "stair_ascent", "stair_descent"):
        for ph in ("all", "swing", "early", "mid", "late"):
            for sub in ("all22", "seen18", "unseen4"):
                b = BT[cond][ph].get(sub)
                if not b:
                    continue
                rows.append([CL[cond], PL[ph], SL[sub], ci(b["B/G"]), reading(b["B/G"]), ci(b["B/AatB"]), reading(b["B/AatB"])])
    w(table(["condition", "phase", "subjects", "B / G", "reading", "B / A@B", "reading"], rows))
    w("")
    w("Stairs by subject set (pooled RMSE; 18 seen in training on level walking, 4 never seen):")
    w("")
    rows = []
    for cond in ("stair_ascent", "stair_descent"):
        for sub in ("seen18", "unseen4"):
            rows.append([CL[cond], SL[sub]] + [f"{f(T[cond][ph][sub]['B']['pooled'])} / {f(T[cond][ph][sub]['G']['pooled'])} / "
                                               f"{f(T[cond][ph][sub]['AatB']['pooled'])}" for ph in ("swing", "early", "mid", "late")])
    w(table(["condition", "subjects", "swing B / G / A@B", "early", "mid", "late"], rows))
    w("")
    w("Early stance third by stair height (pooled RMSE, 22 subjects):")
    w("")
    rows = []
    for d in ("ascent", "descent"):
        for h in (4, 5, 6, 7):
            cond = f"stair_{d}_{h}in"
            b = T[cond]["early"]["all22"]
            bm = T[cond]["mid"]["all22"]
            bl = T[cond]["late"]["all22"]
            rows.append([f"{d} {h} in", f(b["B"]["pooled"]), f(b["G"]["pooled"]), f(b["AatB"]["pooled"]),
                         f(bm["B"]["pooled"]), f(bm["G"]["pooled"]), f(bl["B"]["pooled"]), f(bl["G"]["pooled"]), f"{b['n']:,}"])
    w(table(["cell", "early B", "early G", "early A@B", "mid B", "mid G", "late B", "late G", "early frames"], rows))
    w("")
    w("Where B's squared error differs from G's and A@B's (difference of squared-error sums per phase, divided by all "
      "frames of the condition and the 3 joints; swing, the three thirds and the stance rows of contacts cut by a "
      "trial edge add up to the total; figure f2):")
    w("")
    rows = []
    for cond in ("val", "ramps", "stairs", "stair_ascent", "stair_descent"):
        for ref in ("G", "AatB"):
            e = EX[cond]["all22"][f"B_minus_{ref}"]
            rows.append([CL[cond], ML[ref], f(e["total_sse_diff_per_frame"], 4)] +
                        [f"{f(e['by_phase'][p]['sse_diff_per_frame_of_cell'], 4)} ({pct(e['by_phase'][p]['share_of_total_diff'], 0)})"
                         for p in ("swing", "early", "mid", "late", "stance_truncated")])
    w(table(["condition", "B minus", "total", "swing (share)", "early", "mid", "late", "cut contacts"], rows))
    w("")
    w("Shares above 100 % or below 0 mean that other phases go the other way (for example B better than G in swing).")
    w("")

    # ------------------------------------------------------------------ 4 decomposition
    w("## 4. (a) Exact decomposition of B's moment error into wrench components")
    w("")
    w("With e = pred_B - Y = sum_j c_j - r, c_j = Bg[:, :, j] (w_hat_j - w_bw_j) and r the oracle residual (about "
      "1e-7), the share of component j is sum(c_j e) / sum(e^2). The six shares and the residual share add to 1 per "
      "joint; a share can exceed 1 or be negative when components cancel. 'Alone' is the RMS of c_j (the error if only "
      "component j were wrong). 'Swap-in' (added after A13) is B's RMSE if only component j were replaced by the plate "
      "value; it uses measured data that no model has at inference and is a diagnostic, not a correction.")
    w("")
    w("**Caveat that governs the reading.** B is trained on three moment rows with six wrench outputs, so its wrench is "
      "not identified: many wrenches give the same three moments. B's components are individually far from the plates "
      "even in distribution (section 5) and their errors cancel. The shares describe how the remaining moment error "
      "lines up with each component's direction; they do not say which force B 'believes' wrongly.")
    w("")
    rows = []
    for cond in ("val", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        for ph in ("swing", "early", "mid", "late"):
            d = D[cond][ph]["all22"]
            rows.append([CL[cond], PL[ph]] + [f(x, 2) for x in d["share_pooled"]])
    w("Attribution shares, joints pooled (figure f3):")
    w("")
    w(table(["condition", "phase"] + COMP, rows))
    w("")
    w("Per joint, stairs, early third (share / alone RMS in N m/kg / swap-in RMSE):")
    w("")
    rows = []
    for cond in ("stair_ascent", "stair_descent", "val", "ramp_ascent"):
        d = D[cond]["early"]["all22"]
        for j, J in enumerate(JOINTS):
            rows.append([CL[cond], J] + [f"{f(d['share_per_joint'][j][k], 2)} / {f(d['standalone_rms_per_joint'][j][k], 2)} / "
                                         f"{f(d['swap_in_rmse_per_joint'][j][k], 2)}" for k in range(6)]
                        + [f(T[cond]['early']['all22']['B']['per_joint'][j])])
    w(table(["condition", "joint"] + COMP + ["B RMSE"], rows))
    w("")
    w("Swap-in RMSE, joints pooled, stance thirds (B's own RMSE in the last column):")
    w("")
    rows = []
    for cond in ("val", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        for ph in ("early", "mid", "late"):
            d = D[cond][ph]["all22"]
            rows.append([CL[cond], PL[ph]] + [f(x) for x in d["swap_in_rmse_pooled"]] + [f(T[cond][ph]['all22']['B']['pooled'])])
    w(table(["condition", "phase"] + COMP + ["B"], rows))
    w("")
    lower = []
    for cond in ("val", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        for ph in ("early", "mid", "late"):
            own = T[cond][ph]["all22"]["B"]["pooled"]
            for k, cc in enumerate(COMP):
                sv = D[cond][ph]["all22"]["swap_in_rmse_pooled"][k]
                if sv < own:
                    lower.append((cc, cond, ph, sv / own))
    lower_comps = sorted({x[0] for x in lower})
    num["swap_in_lower_cells"] = len(lower)
    w(f"Of the 6 x 15 swap-ins in this table, {len(lower)} lower B's RMSE, all of them for "
      f"{', '.join(lower_comps) if lower_comps else 'no component'}"
      + (f" and by at most {pct(1 - min(x[3] for x in lower))}" if lower else "")
      + "; every other single replacement raises it. The largest rise per stair cell: "
      + "; ".join(f"{CL[c]} {PL[p].replace('stance, ', '')} {COMP[int(np.argmax(D[c][p]['all22']['swap_in_rmse_pooled']))]}"
                  for c in ("stair_ascent", "stair_descent") for p in ("early", "mid", "late"))
      + ". B's components work only as a set. The Mz share above 1 in early stance on the stairs therefore does not mean that 'Mz alone is "
      "wrong'; it means the leftover moment error points along the Mz direction, a same-sign shift of all three joint "
      "moments.")
    w("")
    bgc = W["stair_ascent"]["early"]["all22"]["Bg_column_rms"]
    bgv = W["val"]["early"]["all22"]["Bg_column_rms"]
    w("Gains (column RMS of Bg, N m/kg per BW or per BW m), early stance, hip / knee / ankle:")
    w("")
    rows = [[CL["val"]] + [" / ".join(f(bgv[j][k], 2) for j in range(3)) for k in range(6)],
            [CL["stair_ascent"]] + [" / ".join(f(bgc[j][k], 2) for j in range(3)) for k in range(6)],
            [CL["stair_descent"]] + [" / ".join(f(W['stair_descent']['early']['all22']['Bg_column_rms'][j][k], 2)
                                                for j in range(3)) for k in range(6)]]
    w(table(["condition"] + COMP, rows))
    w("")
    mz_all = [W[c]["early"]["all22"]["Bg_column_rms"][j][5] for c in ("val", "stair_ascent", "stair_descent") for j in range(3)]
    w(f"The Mz gain is between {f(min(mz_all), 2)} and {f(max(mz_all), 2)} at every joint in these three conditions; "
      "the large Mz contribution on the stairs therefore comes from a larger Mz error, not from a larger Mz gain. "
      "Other gains do change (for example the ankle Mx gain and the hip Fx gain), which the shares already include.")
    w("")

    # ------------------------------------------------------------------ 5 wrench error
    w("## 5. (b) B's implied wrench against the plates")
    w("")
    w("Bias = mean(w_hat - w_bw), RMSE; forces in BW, moments in BW m; seed-averaged mean squares. References on the "
      "same frames: 'zero' = RMS of w_bw (predicting 0); 'phase mean' = the mean training-split stance wrench in the same "
      "10 % stance bin (0 in swing). The phase-mean reference uses the measured contact phase, which B does not have.")
    w("")
    rows = []
    for cond in ("val", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        for ph in ("swing", "early", "mid", "late"):
            x = W[cond][ph]["all22"]
            rows.append([CL[cond], PL[ph], " ".join(f(v) for v in x["mean_w_bw"]), " ".join(f(v) for v in x["mean_w_hat"]),
                         " ".join(f(v) for v in x["B_bias"]), " ".join(f(v) for v in x["B_rmse"]),
                         " ".join(f(v) for v in x["ref_rmse"]), " ".join(f(v) for v in x["rms_w_bw"])])
    w(table(["condition", "phase", "plates mean", "B mean", "B bias", "B RMSE", "phase-mean RMSE", "zero RMSE"], rows))
    w("")
    w("(order of each cell: Fx Fy Fz Mx My Mz)")
    w("")
    worse_all = [cc for k, cc in enumerate(COMP)
                 if all(W[c][p]["all22"]["B_rmse"][k] > W[c][p]["all22"]["ref_rmse"][k]
                        for c in ("val", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent")
                        for p in ("early", "mid", "late"))]
    vb = W["val"]["stance"]["all22"]
    sb = W["stairs"]["stance"]["all22"]
    w(f"B's wrench is not a plate-force estimate in any condition: over validation stance it under-predicts the vertical "
      f"force by {f(-vb['B_bias'][1])} BW and is biased in the lateral force by {f(vb['B_bias'][2])} BW (stairs "
      f"{f(-sb['B_bias'][1])} and {f(sb['B_bias'][2])}); its RMSE is above that of the phase-mean reference in "
      f"{', '.join(worse_all)} in every stance third of the table. Its moments, which depend only on the combination "
      f"Bg w, are nevertheless compared here with the phase-mean wrench put through the same physics layer "
      f"(ratio phase-mean / B): all stair frames {ci(BT['stairs']['all']['all22']['ref/B'])}, "
      f"{reading_ref(BT['stairs']['all']['all22']['ref/B'])}; ramps {ci(BT['ramps']['all']['all22']['ref/B'])}, "
      f"{reading_ref(BT['ramps']['all']['all22']['ref/B'])}; validation (4 subjects) {ci(BT['val']['all']['all22']['ref/B'])}, "
      f"{reading_ref(BT['val']['all']['all22']['ref/B'])}. On the ramps a fixed training-split (treadmill and level-ground) "
      f"wrench shape, timed with the measured contact phase, shows no detectable difference from B; on the stairs its "
      f"moments are higher than B's. On the stairs the phase-mean / B ratio is largest in early stance "
      f"({ci(BT['stairs']['early']['all22']['ref/B'])}).")
    w("")

    # ------------------------------------------------------------------ 6 shift
    w("## 6. (d) Is the measured stair wrench outside the training range?")
    w("")
    w("Fraction of stance frames below the training 0.5th / above the 99.5th percentile, per component (training stance "
      "frames give 0.5 % / 0.5 % by construction); overall and within the same stance third:")
    w("")
    rows = []
    for cond in ("val", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        o = S["out_of_range"][cond]
        for key in ("all_stance", "early", "mid", "late"):
            rows.append([CL.get(cond, cond), key.replace("_", " ")] +
                        [f"{pct(o[key]['below'][k])} / {pct(o[key]['above'][k])}" for k in range(6)])
    w(table(["set", "frames"] + COMP, rows))
    w("")
    w("Mean measured wrench per stance third (Fx Fy Fz Mx My Mz):")
    w("")
    rows = []
    for cond in ("train", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        bt = S["sets"][cond]["by_third"]
        rows.append([CL[cond]] + [" ".join(f(v) for v in bt[t]["mean"]) for t in ("early", "mid", "late")])
    w(table(["set", "early", "mid", "late"], rows))
    w("")
    w("Approximate forward offset of the plate force from the heel origin, Mz / Fy (m), on stance frames with "
      f"Fy > {S['fy_min']} BW: median and 5th-95th percentile per third (figure f5):")
    w("")
    rows = []
    for cond in ("train", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        bt = S["lever_arms"][cond]["by_third"]
        rows.append([CL[cond]] + [f"{f(bt[t]['forward'][4])} ({f(bt[t]['forward'][2])}-{f(bt[t]['forward'][6])})"
                                  for t in ("early", "mid", "late")])
    w(table(["set", "early", "mid", "late"], rows))
    w("")
    w("Per-contact peak vertical force (BW; complete contacts with every frame usable), median (5th-95th percentile), "
      "and contact duration (s):")
    w("")
    rows = []
    for cond in ("train", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent"):
        p = S["peaks"][cond]
        d = S["durations"][cond]
        rows.append([CL[cond], f"{p['n_contacts']:,}",
                     f"{f(p['fy_peak_first_half'][4], 2)} ({f(p['fy_peak_first_half'][2], 2)}-{f(p['fy_peak_first_half'][6], 2)})",
                     f"{f(p['fy_peak_second_half'][4], 2)} ({f(p['fy_peak_second_half'][2], 2)}-{f(p['fy_peak_second_half'][6], 2)})",
                     f"{f(d['seconds'][4], 2)} ({f(d['seconds'][2], 2)}-{f(d['seconds'][6], 2)})"])
    w(table(["set", "contacts", "Fy peak, first half", "Fy peak, second half", "duration"], rows))
    w("")
    o_sd = S["out_of_range"]["stair_descent"]["early"]
    tr_off = S["lever_arms"]["train"]["by_third"]["early"]["forward"][4]
    off_r = [S["lever_arms"][c]["by_third"]["early"]["forward"][4] / tr_off for c in ("stair_ascent", "stair_descent")]
    tr_fx = S["sets"]["train"]["by_third"]["early"]["mean"][0]
    fx_r = [S["sets"][c]["by_third"]["early"]["mean"][0] / tr_fx for c in ("stair_ascent", "stair_descent")]
    num.update(offset_ratio_early=off_r, fx_ratio_early=fx_r)
    w(f"Reading: no component of the stair wrench is far outside the training range on its own. The largest marginal "
      f"departures are Mx below the training range in early stair descent ({pct(o_sd['below'][3])} of frames; with "
      f"-Mx / Fy as an approximate lateral offset, a more lateral centre of pressure in the pelvis-heading frame, which "
      f"with a toed-out foot also follows from a more forward one) and Fy above it ({pct(o_sd['above'][1])}; a higher loading peak, first-half peak "
      f"median {f(S['peaks']['stair_descent']['fy_peak_first_half'][4], 2)} BW against "
      f"{f(S['peaks']['train']['fy_peak_first_half'][4], 2)} in training). The clearer shift is in the timing: the "
      f"median forward offset of the force in the early third is {f(off_r[0], 2)} (ascent) and {f(off_r[1], 2)} "
      f"(descent) times the training median and changes little through mid stance, where in training it rises from "
      f"heel to toe (figure f5); the mean braking force Fx in the early third is {f(fx_r[0], 2)} and {f(fx_r[1], 2)} "
      f"times the training mean. Interpretation (hypothesis, not tested): what is new on the stairs is the relation "
      f"between early-stance kinematics and where the force acts, more than the size of any one component.")
    w("")

    # ------------------------------------------------------------------ 7 hypotheses
    w("## 7. Hypotheses (not tested here)")
    w("")
    w("1. (Hypothesis) Training on level walking teaches B's network a heel-strike loading pattern: in early stance the "
      "force acts near the heel, so the sagittal moment about the heel (Mz) is small. On the stairs the foot is loaded "
      "from the forefoot or midfoot, Mz is large from the first frames, and B keeps the level-walking value (figure f4). "
      "Because the Mz entry of Bg is negative and of similar size at all three joints (section 1 item 3), this shows up "
      "as a same-sign error at the hip, knee and ankle. A test would need inputs or labels that separate foot placement (for example forefoot "
      "contact in the training data, or a centre-of-pressure label).")
    w("2. (Hypothesis) The data-only models do not route their error through one shared direction, so the same "
      "unfamiliar loading pattern costs them less at the hip and knee; this would explain why they gain from ramps to "
      "stairs while B does not (section 1 item 5). Not tested.")
    w("3. (Hypothesis) B's wrench is non-identified (six outputs, three moment rows): its component errors cancel in "
      "distribution, and the cancellation is tuned to level-walking kinematics. Off that distribution the cancellation "
      f"is incomplete. This agrees with the swap-in result (no single plate component lowers B's error except My, by at "
      f"most {pct(1 - min(x[3] for x in lower)) if lower else '0 %'}) and with A10 (enforcing whole-body balance on the "
      "wrench made B worse), but it was not tested as such.")
    w(f"4. (Hypothesis) On the ramps the forward offset of the force follows the training curve across stance (figure "
      f"f5) and, both directions pooled, B is lower than G in every stance third (early {ci(BT['ramps']['early']['all22']['B/G'])}, mid "
      f"{ci(BT['ramps']['mid']['all22']['B/G'])}, late {ci(BT['ramps']['late']['all22']['B/G'])}; ramp ascent late alone "
      f"{ci(BT['ramp_ascent']['late']['all22']['B/G'])}); on the stairs the "
      f"offset departs from it in early stance, where B's loss to G is largest (on stair ascent B is also above G in "
      f"mid and late stance). This fits hypothesis 1 but is descriptive only; B's "
      f"stair-descent mid and late thirds, where B is below G although the offset curve also differs, do not fit it "
      f"as simply.")
    w("")
    w("## 8. Limitations")
    w("")
    w("- One dataset (22 healthy adults), one PINN formulation (right leg, three moment rows), stored A7 runs only; "
      "the analysis is post hoc on unblinded splits and exploratory throughout.")
    w("- Thirds of stance are thirds of time within each contact; contacts are runs of the dataset's stance flag "
      "(plate or marker rule, A2), not hand-checked events. Contacts cut by a trial edge are left out of the thirds.")
    w("- Mz / Fy is an approximate forward offset (the height of the heel origin above the ground times Fx is ignored), "
      "and both offsets are in the pelvis-heading frame, not along the foot.")
    w("- The training and validation splits contain standing and turning contacts (labels stand, stand-walk, walk-stand): "
      f"complete contacts longer than 1.5 s hold {pct(CK['train_refs_without_contacts_over_1p5s']['share_of_complete_stance_rows_in_long_contacts'])} "
      "of the complete-contact training stance rows; their thirds are "
      "thirds of standing time, and they enter the training references (phase-mean wrench, percentile ranges, offsets). "
      f"Without them the training median offsets change by at most {f(off_shift, 4)} m (Check section); the stair and "
      f"ramp contacts with usable stance rows last at most {f(CK['max_contact_s_stairs'], 2)} s and "
      f"{f(CK['max_contact_s_ramps'], 2)} s.")
    w("- The attribution shares are exact for this decomposition but depend on the non-identified wrench (section 4).")
    w("- The 4 never-seen subjects give wide intervals; their numbers are descriptive.")
    w("")
    w("## 9. Files")
    w("")
    w("- Scripts (`exp_revision/failure/scripts/`): `failure_compute.py` (cell sums, checks, distribution), "
      "`failure_summarise.py` (tables, bootstrap), `failure_figures.py`, `build_failure_report.py`. Run with "
      "`python3 -I -B` in that order.")
    w("- Results (`exp_revision/failure/results/`): `cell_sums.npz`, `checks.json`, `shift.json`, `decomposition.json`, "
      "`wrench_error.json`, `moment_rmse.json` (with `bootstrap` and `excess`), `curves.json`, `report_numbers.json`.")
    w("- Figures (`exp_revision/failure/figures/`): f1 moment RMSE across stance, f2 B minus G by phase, f3 attribution "
      "shares, f4 measured against B's wrench across stance, f5 forward offset of the force, f6 per-joint early-stance RMSE.")
    w("")
    w(f"Input digests: frames.npz {chk['inputs_md5']['frames.npz']}, trials.csv {chk['inputs_md5']['trials.csv']}, "
      f"meta.json {chk['inputs_md5']['meta.json']} (dataset_a7 built {chk['dataset_created']}).")
    add_check_section(w)
    text = "\n".join(L) + "\n"
    for bad in (r"\bequivalent\b", r"\bsame as G\b", r"\bcaused?\b", r"\bbecause of\b"):
        hit = re.search(bad, text, flags=re.I)
        if hit:
            print(f"wording check: '{hit.group(0)}' found; review", file=sys.stderr)
    with open(os.path.join(RES, "report_numbers.json"), "w") as fh:
        json.dump(num, fh, indent=1)
    with open(os.path.join(RES, "FAILURE_ANALYSIS.md"), "w") as fh:
        fh.write(text)
    print("report written")


def _check_section(w, CK, T, D, BT, EX, S, la, chk):
    """Independent check (2026-11-06): numbers from results/check_independent.json (check_independent.py)."""
    h = CK["headline"]
    w("")
    w("## Check")
    w("")
    w("Independent adversarial check of this analysis (2026-11-06; `scripts/check_independent.py` -> "
      "`results/check_independent.json`, written by the checker with its own code: per-trial contact loops over "
      "`trials.csv`, its own phase thirds, seed averaging, bootstrap and decomposition; no code shared with "
      "`failure_compute.py` / `failure_summarise.py`). The version before the check is kept as "
      "`results/FAILURE_ANALYSIS.v1_before_check.md`.")
    w("")
    w("Verified (re-derived independently):")
    w("")
    idt = CK["identity"]
    w(f"- Decomposition identity with the stored predictions (not the recomputed ones): max |(pred_B - Y) - (sum_j c_j - r)| "
      f"per seed {', '.join(f'{x:.1e}' for sp in idt for x in idt[sp]['max_abs_e_stored_minus_sum_c_plus_r'])} "
      f"(val, ramps, stairs; float32 storage), oracle residual max "
      f"{max(idt[sp]['oracle_residual_max'] for sp in idt):.2e} N m/kg.")
    w(f"- The per-phase stair table of section 3 (stair ascent and descent x all / swing / early / mid / late x B, G, "
      f"A@B, A, pooled and per joint; 40 cells x 4 values, frame counts equal): max abs difference "
      f"{CK['stair_phase_table_max_abs_diff_vs_moment_rmse_json']:.1e} N m/kg (rounding of the json to 4 decimals).")
    b = h["B/G_stair_ascent_early"]
    w(f"- Headline numbers: early-stance B / G on stair ascent {b['ratio']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}] "
      f"({b['k']} subjects; own implementation of the evaluate.bootstrap_ratio draws); stairs early "
      f"{h['B/G_stairs_early']['ratio']:.3f} [{h['B/G_stairs_early']['ci'][0]:.3f}, {h['B/G_stairs_early']['ci'][1]:.3f}], "
      f"stairs all frames {h['B/G_stairs_all']['ratio']:.3f} [{h['B/G_stairs_all']['ci'][0]:.3f}, {h['B/G_stairs_all']['ci'][1]:.3f}]; "
      f"B minus G squared error over all stair frames {h['excess_per_frame_stairs_B_minus_G']:.4f} per frame with "
      f"shares swing {100 * h['excess_share_stairs_B_minus_G']['swing']:.0f} %, early "
      f"{100 * h['excess_share_stairs_B_minus_G']['early']:.0f} %, mid {100 * h['excess_share_stairs_B_minus_G']['mid']:.0f} %, "
      f"late {100 * h['excess_share_stairs_B_minus_G']['late']:.0f} % (cut contacts "
      f"{100 * h['excess_share_stairs_B_minus_G']['truncated']:.0f} %); Mz attribution share in early stance "
      f"{h['share_pooled_stair_ascent_early'][5]:.2f} (ascent) and {h['share_pooled_stair_descent_early'][5]:.2f} (descent); "
      f"median Mz / Fy in the first 10 % of stance {h['offset_first10_stair_ascent'][0]:.3f} / "
      f"{h['offset_first10_stair_descent'][0]:.3f} m against {h['offset_first10_train'][0]:.3f} m in training; "
      f"stairs-to-ramps stance RMSE ratio B {h['stance_stairs_over_ramps_B']:.2f}, G {h['stance_stairs_over_ramps_G']:.2f}, "
      f"A@B {h['stance_stairs_over_ramps_AatB']:.2f}, A {h['stance_stairs_over_ramps_A']:.2f}. All agree with the "
      f"report (the report's stairs-to-ramps ratios are formed from 4-decimal RMSEs and differ in the fourth decimal only).")
    w(f"- Swap-in RMSE of the stair thirds recomputed from per-row sums: max difference "
      f"{CK['swap_in_max_abs_diff_vs_decomposition_json']:.1e}.")
    sv = CK["stance_vs_Fy"]
    w(f"- Stance flag is the right foot's: of the usable stance rows {100 * sv['stance_rows_Fy_below_0p05BW']:.2f} % have a "
      f"right-foot Fy below 0.05 BW ({100 * sv['stance_rows_complete_mid_third_Fy_below_0p05BW']:.3f} % in mid stance); "
      f"{100 * sv['swing_rows_Fy_above_0p2BW']:.2f} % of the usable swing rows carry Fy above 0.2 BW, all within "
      f"{sv['loaded_swing_rows_distance_to_stance_frames_pcts_50_95_100'][2]:.0f} frames of a stance frame (consistent "
      "with the 6 Hz filter at contact edges rather than mislabelled swing). Frame and sign conventions: in training the median Mz / Fy rises from heel to toe across "
      "stance and the mean Fx is negative early and positive late (figure f5, section 6 table), as expected for x forward "
      "and Mz = (forward offset) x Fy.")
    w(f"- Contacts: {CK['contacts']['n']:,} runs, {CK['contacts']['truncated']:,} cut by a trial edge, as reported; runs "
      "never cross a trial boundary (per-trial loop). Cut contacts hold no usable ramp or stair row "
      f"(share {100 * h['excess_share_stairs_B_minus_G']['truncated']:.0f} % above) but "
      f"{h['val_truncated_share_of_excess']['truncated_rows']:,} of {h['val_truncated_share_of_excess']['rows']:,} "
      f"validation rows ({100 * h['val_truncated_share_of_excess']['G']:.1f} % of B's validation excess over G). All "
      "22 subjects are present in every stair direction x phase cell; the 4 never-seen subjects are AB10, AB15, AB20, "
      "AB27 (splits.VAL_SUBJECTS).")
    lo = CK["lateral_offset_early"]
    tw = CK["train_refs_without_contacts_over_1p5s"]
    w(f"- Training references without contacts longer than 1.5 s (standing): first-10 % offset "
      f"{tw['offset_first10'][0]:.4f} m (all: {tw['offset_first10_all'][0]:.4f}), early-third median "
      f"{tw['offset_early_third_median']:.4f} m (all: {tw['offset_early_third_median_all']:.4f}). Early-stance median "
      f"-Mx / Fy (approximate lateral offset): training {lo['train']['median']:.3f} m, stair ascent "
      f"{lo['stair_ascent']['median']:.3f}, stair descent {lo['stair_descent']['median']:.3f} m, so the Mx departure on "
      "stair descent is not only a larger Fy.")
    w("- Seed averaging: per-frame squared errors and decomposition sums are averaged over seeds 0-2 before pooling, as "
      "A7 and A13 state; the bootstrap uses the per-subject seed-averaged sums.")
    w("")
    w("Changed (in `build_failure_report.py`, report regenerated; no previously reported number changed; new numbers: "
      "the 'cut contacts' column, the B ramp-to-stair ratio of section 1 item 5, the ramp ascent late ratio in "
      "hypothesis 4 and the values of this section):")
    w("")
    w("1. Section 4: 'every other single replacement raises it, Mz most of all in early stance on the stairs' was wrong "
      "(on stair ascent, early stance, the Fx swap-in raises B's RMSE more than Mz); replaced by the component with the "
      "largest rise per stair cell, computed from decomposition.json.")
    w("2. Section 3, B-minus-G / A@B table: 'the phase rows add up to the total' did not hold for validation, where "
      "the stance rows of contacts cut by a trial edge carry part of the difference; a 'cut contacts' column was added.")
    w("3. Section 1 item 4: 'at most x % outside the training range' took the larger of the below and above fractions; "
      "it now sums them (the printed value is unchanged at one decimal).")
    w("4. Section 1 item 5: 'B's own early-stance error is of similar size on ramps and stairs' replaced by the ratio "
      "(B rises from ramp ascent to stair ascent; G falls); the stairs-to-ramps sentence is marked as a description "
      "across different frames.")
    w("5. Section 1 item 1: the 'concentrated in the first third' reading is qualified as a property of the pooled "
      "directions (on stair ascent B is above G in all three thirds). Hypothesis 4 now says 'both directions pooled' for "
      "the ramp thirds and gives the ramp ascent late-stance ratio.")
    w("6. Section 5: 'does about as well as B (no detectable difference)' replaced by 'shows no detectable difference "
      "from B' (wording rule); 'level-walking wrench shape' replaced by the training-split (treadmill and level-ground) "
      "shape, which is what the reference uses.")
    w("7. Section 6: the sentence 'The network has to extrapolate a relation ... not a magnitude' was stated as fact; it "
      "is now marked as an untested interpretation. The 'more lateral centre of pressure' reading carries the frame "
      "caveat (pelvis-heading frame; a toed-out foot turns a forward offset partly into a lateral one).")
    w("8. Header: the list of what A13 pre-specified and what was added afterwards is complete (the phase-mean wrench "
      "through the physics layer with its bootstrap, the excess-by-phase and per-height tables, the gain table and the "
      "stairs-to-ramps ratios were not in A13). Limitations: standing contacts in the training references; offsets in "
      "the pelvis-heading frame. Section 1 item 3: the level-walking reference is labelled as the 4 never-seen subjects.")
    w("")
    w("Not changed: the A13 text in `camargo/PRE_SPEC.md` (frozen; the additions are declared in this report's header), "
      "every json, figure and computed value.")


if __name__ == "__main__":
    main()
