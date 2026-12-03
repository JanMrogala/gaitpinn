#!/usr/bin/env python3
"""Figures for the short PINN_experiments chapter (revision of 2026-11-06).

Reads paper/figures/figure_numbers.json (written by simple_figures.py from the raw result files; json.load only)
and draws the same points as fig_bg_ratio + fig_lowdata (left/right) and fig_physin + fig_transfer (left/right)
at a width that fills a text line, so the two panels stay readable side by side.
Third figure: the moment RMSE across stance of exp_revision/failure (Amendment A13), redrawn from
exp_revision/failure/results/curves.json with the plain model names (the same data as
exp_revision/failure/figures/f1_moment_rmse_by_stance.png, which is copied next to it for provenance).
The training-curve figure is copied from paper/figures (written by line_figures.py).
Fourth figure (v3, 2026-11-09): the matched experiment's register P1, P2, S1-S10 as whole-percent changes with the
interval at each contrast's own Holm level, read from exp_revision/matched/results/eval_files/eval_matched.json.
Outputs: paper/pinn_chapter/figures/fig_pinn_ratio_pair.pdf/.png, fig_pinn_inputs_transfer.pdf/.png,
         fig_pinn_stance_stairs.pdf/.png, fig_pinn_matched.pdf/.png (+ fig_pinn_matched.json, the plotted values), f1_moment_rmse_by_stance.png (copy), fig_train_curves.pdf (copy)
Usage:   python3 -I -B paper/scripts/pinn_chapter_figures.py
"""
import json
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(P, 'paper', 'pinn_chapter', 'figures')
os.makedirs(OUT, exist_ok=True)
COL = {'camargo': '#2a78d6', 'dimitrov': '#eb6834', 'tau0': '#2a78d6', 'all': '#eb6834'}
INK, MUTED, GRID, SURF = '#0b0b0b', '#5f5e59', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})

with open(os.path.join(P, 'paper', 'figures', 'figure_numbers.json')) as f:
    NUM = json.load(f)


def ratio_points(ax, xs, rows, color, label, offset=0.0, marker='o'):
    for x, (r, lo, hi) in zip(xs, rows):
        ax.plot([x + offset, x + offset], [lo, hi], color=color, linewidth=1.3, solid_capstyle='butt')
    ax.plot([x + offset for x in xs], [r for r, _, _ in rows], marker, color=color, markersize=5.5, linestyle='none', label=label,
            markeredgecolor=SURF, markeredgewidth=0.8)


def rows_of(d):
    return (d['ratio'], d['ci95'][0], d['ci95'][1])


def save(fig, name):
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- pair 1: B/G on ramps and stairs; B/G against training participants
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.8))
bg = NUM['fig_bg_ratio']
cases = [('camargo', 'ramps'), ('camargo', 'stairs'), ('dimitrov', 'ramps'), ('dimitrov', 'stairs')]
ax.axhline(1.0, color=MUTED, linewidth=0.9, linestyle='--')
for ds, lab in (('camargo', 'Camargo 2021 (22 participants)'), ('dimitrov', 'Dimitrov 2023 (10; kill criterion fired)')):
    sel = [(i, c) for i, c in enumerate(cases) if c[0] == ds]
    ratio_points(ax, [i for i, _ in sel], [rows_of(bg[f'{c[0]}_{c[1]}']) for _, c in sel], COL[ds], lab)
ax.set_xticks(range(4)); ax.set_xticklabels([c[1] for c in cases])
ax.set_ylabel('RMSE ratio (95 % CI)'); ax.set_xlabel('test condition, trained on level-ground trials')
ax.set_title('MLP + physics layer / TCN', fontsize=8.5)
ax.legend(loc='lower right', fontsize=7)

ld = NUM['fig_lowdata']
bx.axhline(1.0, color=MUTED, linewidth=0.9, linestyle='--')
for ds, lab in (('camargo', 'Camargo 2021 (exploratory)'), ('dimitrov', 'Dimitrov 2023 (Dimitrov S4; kill criterion fired)')):
    sizes = sorted(ld[ds], key=int)
    xs = [int(s) for s in sizes]
    rr = [rows_of(ld[ds][s]) for s in sizes]
    bx.plot(xs, [r for r, _, _ in rr], color=COL[ds], linewidth=1.4)
    ratio_points(bx, xs, rr, COL[ds], lab)
bx.set_xscale('log'); bx.set_xticks([1, 2, 4, 8, 9, 18]); bx.set_xticklabels(['1', '2', '4', '8', '9', '18']); bx.minorticks_off()
_tl = bx.get_xticklabels()   # 8 and 9 lie about 0.05 decades apart: push the two labels away from each other
_tl[3].set_horizontalalignment('right'); _tl[4].set_horizontalalignment('left')
bx.set_xlabel('training participants (level-ground trials only)'); bx.set_ylabel('RMSE ratio on ramps (95 % CI)')
bx.set_title('training-size sweep (descriptive)', fontsize=8.5)
bx.set_ylim(0.72, bx.get_ylim()[1])   # room for the legend below the 18-participant interval
bx.legend(loc='lower left', fontsize=7)
save(fig, 'fig_pinn_ratio_pair')

# ---------------------------------------------------------------- pair 2: physics inputs to the net; cross-laboratory transfer
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.6, 2.8))
ph = NUM['fig_physin']
ax.axhline(1.0, color=MUTED, linewidth=0.9, linestyle='--')
labels = []
for k, (ds, dlab) in enumerate((('camargo', 'Camargo'), ('dimitrov', 'Dimitrov'))):
    for j, slab in enumerate(('ramps', 'stairs')):
        x = 2 * k + j
        for pair, off, key, lab in (('G+tau0/G', -0.12, 'tau0', 'with rigid-body moment $\\tau_0$ as extra input'),
                                    ('G+all/G', 0.12, 'all', 'with $\\tau_0$ and $B(q)$ as extra inputs')):
            ratio_points(ax, [x], [rows_of(ph[f'{ds}_{slab}_{pair}'])], COL[key], lab if x == 0 else None, offset=off)
        labels.append(f'{dlab}\n{slab}')
ax.set_xticks(range(4)); ax.set_xticklabels(labels)
ax.set_ylabel('RMSE ratio to the plain TCN (95 % CI)')
ax.set_title('TCN with physics inputs (exploratory)', fontsize=8.5)
ax.set_ylim(top=1.25)  # legend above the points
ax.legend(loc='upper right', fontsize=7)

tr = NUM['fig_transfer']
arms = ['A', 'B', 'D', 'G']
bx.axhline(1.0, color=MUTED, linewidth=0.9, linestyle='--')
for dr, lab, off, mk in (('C2D', 'Camargo model tested on Dimitrov', -0.12, 'o'), ('D2C', 'Dimitrov model tested on Camargo', 0.12, 's')):
    ratio_points(bx, list(range(4)), [rows_of(tr[dr][a]) for a in arms], COL['camargo'] if dr == 'C2D' else COL['dimitrov'], lab, offset=off, marker=mk)
bx.set_xticks(range(4)); bx.set_xticklabels(['MLP', 'MLP +\nphysics\nlayer', 'MLP +\nphysics\ninputs', 'TCN'])
bx.set_ylabel('RMSE transferred / on target (95 % CI)')
bx.set_title('cross-laboratory transfer, ramps (exploratory)', fontsize=8.5)
bx.set_ylim(0.74, bx.get_ylim()[1])
bx.legend(loc='lower left', fontsize=7)
save(fig, 'fig_pinn_inputs_transfer')

# ---------------------------------------------------------------- moment RMSE across stance (A13 failure analysis, exploratory)
FAIL = os.path.join(P, 'exp_revision', 'failure')
with open(os.path.join(FAIL, 'results', 'curves.json')) as f:
    CV = json.load(f)['curves']
assert CV['stair_ascent']['bins'][0] == '0-10 %' and len(CV['stair_ascent']['bins']) == 10
STY = {'B': ('#2a78d6', '-', 'o', 'MLP + physics layer'), 'G': ('#eb6834', '--', 's', 'TCN'),
       'AatB': ('#1baf7a', '-.', '^', 'MLP, matched size'), 'A': ('#eda100', ':', 'D', 'MLP')}
XS = [10 * i + 5 for i in range(10)]
fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.4), sharey=True)
for a_, cond, ttl in zip(axs.ravel(), ('ramp_ascent', 'ramp_descent', 'stair_ascent', 'stair_descent'),
                         ('ramp ascent', 'ramp descent', 'stair ascent', 'stair descent')):
    for m, (col, ls, mk, lab) in STY.items():
        a_.plot(XS, [v[3] for v in CV[cond]['models'][m]], color=col, linestyle=ls, marker=mk, markersize=3.5,
                linewidth=1.4, label=lab)
    a_.plot(XS, [v[3] for v in CV['val_level_walk']['models']['B']], color=MUTED, linewidth=1.0,
            label='MLP + physics layer, level walking (4 never-seen participants)')
    a_.axvspan(0, 100 / 3, color=GRID, alpha=0.35, linewidth=0)
    a_.set_title(f'{ttl}, 22 participants', fontsize=8.5)
    a_.set_xticks([0, 100 / 3, 200 / 3, 100]); a_.set_xticklabels(['0', '33', '67', '100']); a_.set_xlim(0, 100)
for a_ in axs[1, :]:
    a_.set_xlabel('stance (% of contact; shaded: loading third)')
for a_ in axs[:, 0]:
    a_.set_ylabel('moment RMSE (N m/kg)')
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
fig.savefig(os.path.join(OUT, 'fig_pinn_stance_stairs.pdf'))
fig.savefig(os.path.join(OUT, 'fig_pinn_stance_stairs.png'), dpi=160)
plt.close(fig)
# ---------------------------------------------------------------- matched experiment (v3): register P1, P2, S1-S10
# Read from exp_revision/matched/results/eval_files/eval_matched.json (json.load only). Each contrast is drawn as the
# whole-percent change of RMSE with the interval at the contrast's own Holm level (seed-and-subject bootstrap), grouped by
# question. The plotted values are written to figures/fig_pinn_matched.json; build_pinn_chapter.py asserts them.
MATCHED = os.path.join(P, 'exp_revision', 'matched', 'results', 'eval_files', 'eval_matched.json')
with open(MATCHED) as f:
    REG = json.load(f)['register']
GROUPS = [('physics layer vs direct model', [('P1', 'ramps'), ('P2', 'ramps'), ('S1', 'stairs'), ('S2', 'stairs'),
                                             ('S9', 'level ground'), ('S10', 'level ground')]),
          ('physics layer vs direct model with $\\tau_0$, $B(q)$ inputs', [('S3', 'ramps'), ('S4', 'ramps')]),
          ('segment properties as inputs vs direct model', [('S5', 'ramps'), ('S6', 'ramps')]),
          ('degradation from level ground to ramps, physics layer vs direct', [('S7', 'ramps'), ('S8', 'ramps')])]
ARCH = {('GB', 'G'): 'TCN', ('B', 'A'): 'MLP', ('GB', 'GD'): 'TCN', ('B', 'D'): 'MLP', ('GS', 'G'): 'TCN', ('AS', 'A'): 'MLP'}
ACOL = {'TCN': COL['camargo'], 'MLP': COL['dimitrov']}
AMRK = {'TCN': 'o', 'MLP': 's'}
plotted = {}
fig, ax = plt.subplots(figsize=(6.6, 3.5))
y = 0
yt, ylab = [], []
for gname, members in GROUPS:
    ax.text(-0.55, y, gname, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7.6, fontweight='bold',
            bbox=dict(facecolor=SURF, edgecolor='none', pad=1.0))
    y -= 1
    for cid, frames in members:
        e = REG[cid]
        assert e['id'] == cid and e['estimable'] and e['n_subjects'] == 22
        arch = ARCH[tuple(e['arms'])]
        blind = e['label'].endswith(', blind')
        assert blind or e['label'].endswith('analogue seen in A7'), e['label']
        r, (lo, hi), lvl = e['ratio'], e['ci_holm'], e['holm_level']
        assert lo <= r <= hi
        pc, plo, phi = (100 * (v - 1) for v in (r, lo, hi))
        col = ACOL[arch]
        ax.plot([plo, phi], [y, y], color=col, linewidth=1.5, solid_capstyle='butt')
        ax.plot([pc], [y], AMRK[arch], color=col, markersize=6, markeredgecolor=col if blind else col,
                markerfacecolor=col if blind else SURF, markeredgewidth=1.3)
        lv = f'{lvl:.2f}'.rstrip('0').rstrip('.')
        txt = f'{int(round(pc)):+d} % [{int(round(plo)):+d}, {int(round(phi)):+d}] ({lv} %)'.replace('-', '\u2212')
        ax.text(1.01, y, txt, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=7)
        yt.append(y)
        ylab.append(f'{cid}: {arch}, {frames}')
        plotted[cid] = {'ratio': r, 'ci_holm': [lo, hi], 'holm_level': lvl, 'pct': int(round(pc)), 'blind': blind,
                        'arch': arch, 'frames': frames}
        y -= 1
    y -= 0.35
ax.axvline(0, color=MUTED, linewidth=0.9, linestyle='--')
ax.set_yticks(yt); ax.set_yticklabels(ylab, fontsize=7.2)
ax.tick_params(axis='y', length=0)
ax.set_ylim(y + 0.6, 0.6)
ax.grid(axis='y', visible=False)
ax.set_xlabel('change in the contrast\'s ratio (%), first model vs second; interval at the contrast\'s Holm level')
from matplotlib.lines import Line2D  # noqa: E402
hand = [Line2D([], [], marker='o', color=ACOL['TCN'], linestyle='none', label='TCN'),
        Line2D([], [], marker='s', color=ACOL['MLP'], linestyle='none', label='MLP'),
        Line2D([], [], marker='o', color=MUTED, linestyle='none', label='blind'),
        Line2D([], [], marker='o', color=MUTED, markerfacecolor=SURF, linestyle='none',
               label='re-test of an earlier analysed contrast')]
ax.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4, fontsize=6.8, handletextpad=0.3,
          columnspacing=1.0)
fig.subplots_adjust(left=0.36, right=0.74, top=0.98, bottom=0.21)
fig.savefig(os.path.join(OUT, 'fig_pinn_matched.pdf'))
fig.savefig(os.path.join(OUT, 'fig_pinn_matched.png'), dpi=160)
plt.close(fig)
with open(os.path.join(OUT, 'fig_pinn_matched.json'), 'w') as f:
    json.dump({'source': 'exp_revision/matched/results/eval_files/eval_matched.json', 'contrasts': plotted}, f, indent=1)

shutil.copyfile(os.path.join(FAIL, 'figures', 'f1_moment_rmse_by_stance.png'), os.path.join(OUT, 'f1_moment_rmse_by_stance.png'))
shutil.copyfile(os.path.join(P, 'paper', 'figures', 'fig_train_curves.pdf'), os.path.join(OUT, 'fig_train_curves.pdf'))
print('pinn chapter figures written')
