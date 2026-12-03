#!/usr/bin/env python3
"""Amendment A13: simple line and bar figures from results/*.json into figures/.

    python3 -I -B failure_figures.py
"""
import sys, os  # noqa: E401
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.dirname(HERE)
RES = os.path.join(FOLDER, "results")
FIG = os.path.join(FOLDER, "figures")
# reference categorical palette (dataviz skill), fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#8a8985"
MODEL_LABEL = {"B": "MLP + physics layer (B)", "G": "temporal convolutional net (G)",
               "AatB": "MLP, B's size (A@B)", "A": "MLP (A)"}
MODEL_STYLE = {"B": (C[0], "-", "o"), "G": (C[1], "--", "s"), "AatB": (C[2], "-.", "^"), "A": (C[3], ":", "D")}
COND_LABEL = {"val": "validation (treadmill + level)", "val_level_walk": "level walking (0 deg ref.)",
              "train": "training (treadmill + level)", "ramp_ascent": "ramp ascent", "ramp_descent": "ramp descent",
              "stair_ascent": "stair ascent", "stair_descent": "stair descent"}
X = np.arange(10) * 10 + 5

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "lines.linewidth": 2,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})


def load(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=170)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    cv = load("curves.json")["curves"]
    mr = load("moment_rmse.json")
    dec = load("decomposition.json")["tables"]
    sh = load("shift.json")

    # F1 moment RMSE across stance
    fig, axs = plt.subplots(2, 2, figsize=(8, 5.6), sharey=True)
    for ax, cond in zip(axs.ravel(), ("ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent")):
        for m in ("B", "G", "AatB", "A"):
            col, ls, mk = MODEL_STYLE[m]
            ax.plot(X, [v[3] for v in cv[cond]["models"][m]], color=col, ls=ls, marker=mk, ms=4, label=MODEL_LABEL[m])
        ax.plot(X, [v[3] for v in cv["val_level_walk"]["models"]["B"]], color=GREY, lw=1.2, ls="-",
                label="B on level walking (reference)")
        ax.set_title(COND_LABEL[cond] + ", 22 subjects")
        ax.set_xlabel("stance (% of contact)")
        ax.set_xticks([0, 33.3, 66.7, 100], ["0", "33", "67", "100"])
    for ax in axs[:, 0]:
        ax.set_ylabel("moment RMSE (N m/kg)")
    axs[0, 0].legend(fontsize=7, frameon=False)
    save(fig, "f1_moment_rmse_by_stance.png")

    # F2 where B's excess over G sits
    ex = mr["excess"]
    conds = ("ramp_ascent", "ramp_descent", "stair_ascent", "stair_descent")
    phases = ("swing", "early", "mid", "late")
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.2
    for k, ph in enumerate(phases):
        vals = [ex[c]["all22"]["B_minus_G"]["by_phase"][ph]["sse_diff_per_frame_of_cell"] for c in conds]
        ax.bar(np.arange(4) + (k - 1.5) * w, vals, w * 0.92, color=C[k], label=ph if ph == "swing" else f"stance, {ph} third")
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xticks(np.arange(4), [COND_LABEL[c] for c in conds])
    ax.set_ylabel("B minus G: squared error\nper frame of the condition ((N m/kg)^2)")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.set_title("Where B's squared error differs from G's (above 0: B worse), 22 subjects")
    save(fig, "f2_excess_over_G_by_phase.png")

    # F3 attribution shares
    comps = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, cond in zip(axs, ("val", "stair_ascent", "stair_descent")):
        for k, ph in enumerate(("early", "mid", "late")):
            s = dec[cond][ph]["all22"]["share_pooled"]
            ax.bar(np.arange(6) + (k - 1) * 0.27, s, 0.25, color=C[k], label=f"{ph} third")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(np.arange(6), comps)
        ax.set_title(COND_LABEL[cond])
    axs[0].set_ylabel("share of B's moment MSE\n(sum c_j e / sum e^2, joints pooled)")
    axs[0].legend(fontsize=7, frameon=False)
    save(fig, "f3_attribution_shares.png")

    # F4 measured vs B wrench across stance
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (ci, name, unit) in zip(axs, ((5, "Mz (moment about the lateral axis)", "BW m"),
                                           (1, "Fy (vertical force)", "BW"), (0, "Fx (forward force)", "BW"))):
        for k, cond in enumerate(("val_level_walk", "stair_ascent", "stair_descent")):
            col = [GREY, C[0], C[1]][k]
            ax.plot(X, [v[ci] for v in cv[cond]["mean_w_bw"]], color=col, ls="-", label=f"{COND_LABEL[cond]}: plates")
            ax.plot(X, [v[ci] for v in cv[cond]["mean_w_hat"]], color=col, ls="--", label=f"{COND_LABEL[cond]}: B")
        ax.set_title(name)
        ax.set_xlabel("stance (% of contact)")
        ax.set_ylabel(f"mean ({unit})")
    axs[0].legend(fontsize=6.5, frameon=False)
    save(fig, "f4_wrench_measured_vs_B.png")

    # F5 forward lever arm
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for k, cond in enumerate(("train", "val_level_walk", "ramp_ascent", "ramp_descent", "stair_ascent",
                              "stair_descent")):
        bb = sh["lever_arms"][cond]["by_bin"]
        col = [GREY, "#52514e", C[2], C[3], C[0], C[1]][k]
        ls = ["-", ":", "-.", "-.", "-", "--"][k]
        ax.plot(X, [bb[str(b)]["forward_median"] for b in range(10)], color=col, ls=ls, marker="o", ms=3,
                label=COND_LABEL[cond])
    ax.set_xlabel("stance (% of contact)")
    ax.set_ylabel("median Mz / Fy (m)")
    ax.set_title("Forward offset of the plate force from the calcn_r origin (approx.)")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "f5_forward_lever_arm.png")

    # F6 per joint early stance
    tb = mr["tables"]
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, cond in zip(axs, ("val", "stair_ascent", "stair_descent")):
        for k, m in enumerate(("B", "G", "AatB", "A")):
            ax.bar(np.arange(3) + (k - 1.5) * 0.2, tb[cond]["early"]["all22"][m]["per_joint"], 0.18,
                   color=MODEL_STYLE[m][0], label=MODEL_LABEL[m])
        ax.set_xticks(np.arange(3), ["hip", "knee", "ankle"])
        ax.set_title(COND_LABEL[cond] + ", early stance third")
    axs[0].set_ylabel("RMSE (N m/kg)")
    axs[0].legend(fontsize=7, frameon=False)
    save(fig, "f6_per_joint_early_stance.png")
    print("figures written")


if __name__ == "__main__":
    main()
