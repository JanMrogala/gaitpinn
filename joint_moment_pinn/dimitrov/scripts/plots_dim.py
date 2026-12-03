#!/usr/bin/env python3
"""Figures of the Dimitrov 2023 experiment (dimitrov/results/figures).

Reads only the evaluation outputs (gates.json, runs.csv of evaluate_dim.py; secondary.json of secondary_dim.py)
and writes PNG files plus figures.json (file -> caption).  Every section is optional: a missing or blind input
skips the figures that need it and says so.  When gates.json is a blind stage-1 file (mode contains "blind" or
blinded is true) only the validation split is drawn whatever the other inputs hold.

Usage
  python3 -I -B plots_dim.py --gates <eval>/gates.json [--runs <eval>/runs.csv] [--secondary <sec>/secondary.json]
                             --out dimitrov/results/figures

Style: dataviz skill reference palette (categorical slots in fixed order A..H, one hue per arm in every figure),
thin marks, hairline grid, one axis per panel, legend whenever a panel has two or more series.
"""
import argparse
import csv
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402

ARMS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
ARM_COLOR = {'A': '#2a78d6', 'B': '#eb6834', 'C': '#1baf7a', 'D': '#eda100', 'E': '#e87ba4', 'F': '#008300',
             'G': '#6250d6', 'H': '#e34948', 'A@B': '#2a78d6', 'oracle': '#898781'}
ARM_NAME = {'A': 'A physics-off MLP', 'B': 'B hard-ID PINN', 'C': 'C soft PINN', 'D': 'D physics-features MLP',
            'E': 'E kernel ridge', 'F': 'F gradient boosting', 'G': 'G TCN', 'H': 'H kernel ridge + physics layer',
            'A@B': "A at B's config", 'oracle': 'oracle'}
SPLIT_NAME = {'val': 'validation (level ground, P03 + P08)', 'test_primary': 'ramps (primary test)',
              'test_secondary': 'stairs (secondary test)'}
SPLIT_SHORT = {'val': 'validation', 'test_primary': 'ramps', 'test_secondary': 'stairs'}
SURFACE, INK, INK2, INK3, GRID, BASELINE = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
NETWORKS = ('A', 'B', 'C', 'D', 'G')

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 8,
    'ytick.labelsize': 8, 'axes.edgecolor': BASELINE, 'axes.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2,
    'text.color': INK, 'axes.titlecolor': INK, 'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.frameon': False,
    'axes.axisbelow': True,
})


def fin(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def style(ax, ygrid=True, xgrid=False):
    ax.grid(axis='y', visible=ygrid)
    ax.grid(axis='x', visible=xgrid)
    ax.set_axisbelow(True)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(BASELINE)


def save(fig, out, name, captions, caption):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    captions[name] = caption
    print('wrote', path)


def arm_legend(ax, arms, loc='best', ncol=1):
    handles = [Line2D([], [], marker='o', color=ARM_COLOR[a], linestyle='-', linewidth=2, markersize=6,
                      label=ARM_NAME.get(a, a)) for a in arms]
    ax.legend(handles=handles, loc=loc, ncol=ncol)


# ----------------------------------------------------------------------------------------------- figure 1
def fig_stage1(runs, gates, out, captions):
    """Stage-1 grid on validation: every config per arm, the selected one marked; best epoch of the network runs;
    kernel-ridge validation R2 per joint against the 0.8 kill threshold."""
    if not runs:
        print('skip fig1_stage1_grid.png: no runs.csv')
        return
    rows = [r for r in runs if r.get('status', 'ok') in ('ok', '', 'finished') and fin(r.get('val_all_pooled'))
            and str(r.get('seed', '0')).strip() in ('0', '')]          # stage 1 = seed 0; stage-2 seeds are not grid points
    n_net = sum(1 for r in rows if r['model'] in NETWORKS and fin(r.get('best_epoch')))
    k = g(gates, 'kill_criteria', 'krr_r2')
    ncol = 3 if isinstance(k, dict) and isinstance(k.get('r2'), dict) else 2
    fig, axes = plt.subplots(1, ncol, figsize=(3.6 * ncol + 1, 3.6))
    ax = axes[0]
    for i, a in enumerate(ARMS):
        rs = [r for r in rows if r['model'] == a]
        if not rs:
            continue
        y = np.array([float(r['val_all_pooled']) for r in rs])
        jit = np.linspace(-0.18, 0.18, len(y)) if len(y) > 1 else np.zeros(1)
        sel = np.array([str(r.get('selected', '')).lower() in ('1', 'true', 'yes') for r in rs])
        ax.scatter(i + jit[~sel], y[~sel], s=26, facecolors='none', edgecolors=ARM_COLOR[a], linewidths=1.2)
        if sel.any():
            ax.scatter(i + jit[sel], y[sel], s=60, color=ARM_COLOR[a], edgecolors=SURFACE, linewidths=1.0, zorder=3)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels(ARMS)
    ax.set_ylabel('validation pooled RMSE (N m/kg)')
    ax.set_title('Stage-1 grid, seed 0 (filled = selected)')
    style(ax)
    ax = axes[1]
    for i, a in enumerate(NETWORKS):
        rs = [r for r in rows if r['model'] == a and fin(r.get('best_epoch'))]
        if not rs:
            continue
        y = np.array([float(r['best_epoch']) for r in rs])
        jit = np.linspace(-0.18, 0.18, len(y)) if len(y) > 1 else np.zeros(1)
        ax.scatter(i + jit, y, s=26, facecolors='none', edgecolors=ARM_COLOR[a], linewidths=1.2)
    ax.set_xticks(range(len(NETWORKS)))
    ax.set_xticklabels(NETWORKS)
    ax.set_ylabel('best epoch')
    ax.set_title('Early stopping of the network runs (seed 0)')
    ax.set_ylim(bottom=0)
    style(ax)
    if ncol == 3:
        ax = axes[2]
        joints = list(k['r2'].keys())
        vals = [k['r2'][j] for j in joints]
        ax.axhline(float(k.get('threshold', 0.8)), color=INK3, linestyle='--', linewidth=1)
        ax.text(len(joints) - 0.5, float(k.get('threshold', 0.8)) + 0.015, 'kill threshold 0.8', ha='right',
                color=INK3, fontsize=8)
        ax.scatter(range(len(joints)), vals, s=60, color=ARM_COLOR['E'], zorder=3)
        for i, v in enumerate(vals):
            ax.text(i, v - 0.06, '%.2f' % v, ha='center', color=INK2, fontsize=8)
        ax.set_xticks(range(len(joints)))
        ax.set_xticklabels([j.replace('_r', '').replace('_', ' ') for j in joints])
        ax.set_ylim(0, 1.0)
        ax.set_ylabel('validation R$^2$ (centred)')
        ax.set_title('Kernel ridge (E, %s)\nunderpowered: %s' % (k.get('config_id', ''), k.get('underpowered')))
        style(ax)
    fig.tight_layout()
    save(fig, out, 'fig1_stage1_grid.png', captions,
         'Stage-1 selection on validation data only (seed 0 only; the stage-2 seeds are not grid points). Left: validation '
         'pooled RMSE of every grid configuration per arm, filled marker = selected configuration. Middle: best epoch of the '
         '%d stage-1 network runs (early stopping with patience 30, so epochs run = best epoch + 30; an epoch is 32 '
         'optimiser steps for the MLP arms A-D and one pass over the tiles for G). Right: centred validation R2 of the '
         'selected kernel-ridge configuration per joint against the pre-specified 0.8 kill threshold.' % n_net)


# ----------------------------------------------------------------------------------------------- figure 2
def fig_rmse_arms(gates, splits, out, captions):
    models = g(gates, 'models', default={})
    comp = g(gates, 'best_data_only', 'model')
    arms = [a for a in ARMS + ['A@B'] if a in models]
    sps = [s for s in splits if any(fin(g(models[a], 'rmse', s, 'all')) for a in arms)]
    if not arms or not sps:
        print('skip fig2_rmse_arms.png: no model RMSE')
        return
    fig, axes = plt.subplots(1, len(sps), figsize=(3.4 * len(sps) + 1.2, 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sp in zip(axes, sps):
        for i, a in enumerate(arms):
            v = g(models[a], 'rmse', sp, 'all')
            if not fin(v):
                continue
            col = ARM_COLOR['B'] if a == 'B' else (ARM_COLOR['A'] if a == comp else BASELINE)
            ax.barh(i, float(v), height=0.62, color=col, edgecolor=SURFACE, linewidth=1)
            ps = g(models[a], 'rmse_per_seed', sp) or []
            ps = [float(p) for p in ps if fin(p)]
            if len(ps) > 1:
                ax.scatter(ps, [i] * len(ps), s=14, color=INK2, zorder=3)
            ax.text(max([float(v)] + ps) + 0.006, i, '%.3f' % float(v), va='center', color=INK2, fontsize=7.5)
        ax.set_yticks(range(len(arms)))
        ax.set_yticklabels(arms)
        ax.invert_yaxis()
        ax.set_title(SPLIT_SHORT[sp] + ' (n = %s frames)' % format(int(g(gates, 'runs', default=0) or 0), ',')
                     if False else SPLIT_SHORT[sp])
        ax.set_xlabel('pooled RMSE (N m/kg)')
        style(ax, ygrid=False, xgrid=True)
        ax.set_xlim(left=0)
    handles = [Patch(color=ARM_COLOR['B'], label='B hard-ID PINN'),
               Patch(color=ARM_COLOR['A'], label='best data-only arm on validation (%s)' % comp),
               Patch(color=BASELINE, label='other arms')]
    if any(len(g(models[a], 'rmse_per_seed', sp) or []) > 1 for a in arms for sp in sps):
        handles.append(Line2D([], [], marker='o', color=INK2, linestyle='none', markersize=4, label='single seeds'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=7.5)
    fig.tight_layout()
    save(fig, out, 'fig2_rmse_arms.png', captions,
         'Pooled RMSE of the right-leg sagittal joint moments per arm (seed-averaged MSE of the selected '
         'configuration; dots = single seeds) on each split. B is the arm under test, the blue bar the comparator '
         'chosen on validation data.')


# ----------------------------------------------------------------------------------------------- figure 3
def collect_ratios(gates):
    """Explicit labels per key.  K4_tuned_A* duplicate K3_per_frame_comparator* (B against A at A's own selected
    configuration, in gates.json under two names) and are drawn once, after an equality check."""
    best = g(gates, 'best_data_only', 'model') or 'best data-only'
    items = []
    for key, label in (('K3', 'K3 (gate)  B / %s, ramps' % best), ('K4', "K4 (gate)  B / A@B, ramps")):
        d = g(gates, key)
        if isinstance(d, dict) and fin(d.get('ratio')):
            items.append((label, d))
    sec = g(gates, 'secondary', default={}) or {}
    SEC_LABEL = {'K3_test_secondary': 'B / %s, stairs' % best,
                 'K4_test_secondary': 'B / A@B, stairs',
                 'K3_per_frame_comparator': "B / A (A's config), ramps",
                 'K3_per_frame_comparator_test_secondary': "B / A (A's config), stairs"}
    DUP = {'K4_tuned_A': 'K3_per_frame_comparator', 'K4_tuned_A_test_secondary': 'K3_per_frame_comparator_test_secondary'}
    for name, d in sec.items():
        if not (isinstance(d, dict) and fin(d.get('ratio'))):
            continue
        if name in DUP:
            twin = sec.get(DUP[name]) or {}
            assert abs(float(d['ratio']) - float(twin.get('ratio', float('nan')))) < 1e-9, (name, d.get('ratio'), twin.get('ratio'))
            continue
        items.append((SEC_LABEL.get(name, name.replace('_', ' ')), d))
    oth = g(gates, 'others', default={}) or {}
    for name, d in oth.items():
        if isinstance(d, dict) and fin(d.get('ratio')):
            lab = name
            for a, b in (('_vs_', ' / '), ('_test_primary', ', ramps'), ('_test_secondary', ', stairs')):
                lab = lab.replace(a, b)
            items.append((lab, d))
    return items


def fig_gates(gates, out, captions):
    items = collect_ratios(gates)
    if not items:
        print('skip fig3_gates.png: no ratios (blind run)')
        return
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(items) + 1.6))
    ax.axvline(1.0, color=INK3, linewidth=1)
    ax.axvline(0.90, color=INK3, linewidth=1, linestyle='--')
    for i, (lab, d) in enumerate(items):
        lo, hi = (d.get('ci95') or [None, None])[:2]
        col = ARM_COLOR['B'] if lab.startswith('K') else INK2
        if fin(lo) and fin(hi):
            ax.plot([float(lo), float(hi)], [i, i], color=col, linewidth=2, solid_capstyle='butt')
        ax.scatter([float(d['ratio'])], [i], s=60, color=col, zorder=3, edgecolors=SURFACE, linewidths=1)
        txt = '%.3f [%.3f, %.3f]' % (float(d['ratio']), float(lo), float(hi)) if fin(lo) and fin(hi) else '%.3f' % float(d['ratio'])
        v = d.get('verdict')
        ax.text(1.005 * ax.get_xlim()[1] if False else 0, 0, '', alpha=0)
        ax.annotate(txt + ('   ' + str(v) if v else ''), xy=(1.0, i), xycoords=('axes fraction', 'data'),
                    xytext=(6, 0), textcoords='offset points', va='center', fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([l for l, _ in items])
    ax.invert_yaxis()
    ax.set_xlabel('RMSE ratio (paired subject bootstrap, 95 % CI); 1.0 = no difference, 0.90 = pass threshold')
    style(ax, ygrid=False, xgrid=True)
    fig.tight_layout()
    k = g(gates, 'kill_criteria', 'krr_r2') or {}
    r2 = k.get('r2') or {}
    kill = ''
    if r2:
        kill = (' The kill criterion fired (kernel-ridge validation R2 %s against the 0.8 threshold), so the gate '
                'verdicts are read with the pre-specified "underpowered" qualifier.'
                % ', '.join('%s %.2f' % (j.replace('_r', '').replace('_', ' '), float(v)) for j, v in r2.items()))
    save(fig, out, 'fig3_gates.png', captions,
         'RMSE ratios with 95 % percentile CIs over 1000 paired subject-bootstrap resamples: the two gates K3 and K4 '
         '(ramps, coloured) and the other reported ratios (not gates). Solid line: ratio 1.0 (no difference); dashed '
         'line: 0.90 pass threshold. Text gives the ratio, CI and, for the gates, the pre-specified verdict. K2 (a '
         'shift-size check, not a ratio between arms) is not shown.' + kill)


# ----------------------------------------------------------------------------------------------- figure 4
def fig_learning_curve(sec, splits, comparator, out, captions):
    S4 = g(sec, 'S4')
    sizes = g(S4, 'sizes') or {}
    sps = [s for s in splits if s in sizes]
    if not sps:
        print('skip fig4_learning_curve.png: no S4 results')
        return
    fig, axes = plt.subplots(2, len(sps), figsize=(3.6 * len(sps) + 1.4, 6.4), squeeze=False)
    used = []
    for j, sp in enumerate(sps):
        ax = axes[0, j]
        pm = sizes[sp].get('per_model', {}) or {}
        for a in ARMS:
            d = pm.get(a)
            if not d:
                continue
            xs = sorted(int(s) for s in d.keys())
            ys = [d[str(s)].get('rmse') for s in xs]
            ok = [i for i, y in enumerate(ys) if fin(y)]
            if not ok:
                continue
            used.append(a)
            lw = 2.4 if a in ('B', comparator) else 1.4
            ax.plot([xs[i] for i in ok], [float(ys[i]) for i in ok], color=ARM_COLOR[a], linewidth=lw, marker='o',
                    markersize=5.5 if a in ('B', comparator) else 4, markeredgecolor=SURFACE, markeredgewidth=0.8)
            for s in xs:
                pdr = d[str(s)].get('per_draw_rmse') or []
                pdr = [float(p) for p in pdr if fin(p)]
                if len(pdr) > 1:
                    ax.scatter([s] * len(pdr), pdr, s=9, color=ARM_COLOR[a], alpha=0.55, zorder=2)
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(['1', '2', '4', '8 (full)'])
        ax.set_xlabel('training subjects')
        ax.set_ylabel('pooled RMSE (N m/kg)' if j == 0 else '')
        ax.set_title(SPLIT_SHORT[sp])
        style(ax)
        ax = axes[1, j]
        rr = sizes[sp].get('B_vs_comparator', {}) or {}
        xs = sorted(int(s) for s in rr.keys() if fin(g(rr, s, 'ratio')))
        ax.axhline(1.0, color=INK3, linewidth=1)
        if xs:
            r = [float(rr[str(s)]['ratio']) for s in xs]
            lo = [float(rr[str(s)]['ci95'][0]) for s in xs]
            hi = [float(rr[str(s)]['ci95'][1]) for s in xs]
            ax.fill_between(xs, lo, hi, color=ARM_COLOR['B'], alpha=0.18, linewidth=0)
            ax.plot(xs, r, color=ARM_COLOR['B'], linewidth=2, marker='o', markersize=5.5, markeredgecolor=SURFACE)
        ax.set_xscale('log', base=2)
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xticklabels(['1', '2', '4', '8 (full)'])
        ax.set_xlabel('training subjects')
        ax.set_ylabel('RMSE ratio B / %s (95 %% CI)' % comparator if j == 0 else '')
        style(ax)
    handles = [Line2D([], [], marker='o', color=ARM_COLOR[a], linestyle='-', linewidth=2, markersize=6,
                      label=ARM_NAME.get(a, a)) for a in sorted(set(used), key=ARMS.index)]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=8)
    fig.tight_layout()
    save(fig, out, 'fig4_learning_curve.png', captions,
         'S4 learning curve. Top: pooled RMSE of each arm retrained on 1, 2 and 4 training subjects (3 seeded draws '
         'each; small dots = single draws, line = seed-averaged MSE) and the full 8-subject run set. Bottom: B / %s '
         'RMSE ratio at equal size with its 95 %% paired-bootstrap CI.' % comparator)


# ----------------------------------------------------------------------------------------------- figure 5
def fig_wrench(sec, splits, out, captions):
    S9 = g(sec, 'S9') or {}
    sps = [s for s in splits if isinstance(S9.get(s), dict) and S9[s].get('rmse_bw')]
    if not sps:
        print('skip fig5_wrench_s9.png: no S9 results')
        return
    fig, axes = plt.subplots(1, len(sps), figsize=(3.4 * len(sps) + 1, 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sp in zip(axes, sps):
        comp = S9[sp].get('components') or ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        b = [float(v) for v in S9[sp]['rmse_bw']]
        ref = S9[sp].get('rmse_bw_constant_reference')
        x = np.arange(len(comp))
        if ref:
            ref = [float(v) for v in ref]
            for i in range(len(comp)):
                ax.plot([i, i], [ref[i], b[i]], color=BASELINE, linewidth=1.2, zorder=1)
            ax.scatter(x, ref, s=46, facecolors=SURFACE, edgecolors=INK3, linewidths=1.4, zorder=2, label='constant training-mean wrench')
        ax.scatter(x, b, s=56, color=ARM_COLOR['B'], edgecolors=SURFACE, linewidths=0.8, zorder=3, label='B predicted wrench')
        ax.set_yscale('log')
        ax.set_xticks(x)
        ax.set_xticklabels(comp)
        ax.set_title('%s (%s usable frames)' % (SPLIT_SHORT[sp], format(int(S9[sp].get('n_frames', 0)), ',')))
        style(ax)
        ax.grid(axis='y', which='both')
    axes[0].set_ylabel('wrench RMSE (body weights; moments BW m), log scale')
    h, l = axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=7.5)
    fig.tight_layout()
    save(fig, out, 'fig5_wrench_s9.png', captions,
         'S9: RMSE of the right-foot wrench predicted by B against the measured plate wrench, per component, in body-'
         'weight units (forces in BW, moments in BW m; pelvis-heading frame; log scale), with the constant training-'
         'mean wrench as reference.')


# ----------------------------------------------------------------------------------------------- figure 6
def fig_timing(sec, splits, out, captions):
    S12 = g(sec, 'S12') or {}
    sps = [s for s in splits if isinstance(S12.get(s), dict) and isinstance(S12[s].get('heel_strike'), dict)]
    if not sps:
        print('skip fig6_timing_s12.png: no S12 results')
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4))
    w = 0.36
    cols = {'heel_strike': ARM_COLOR['A'], 'toe_off': ARM_COLOR['C']}
    labs = {'heel_strike': 'heel-strike', 'toe_off': 'toe-off'}
    x = np.arange(len(sps))
    for k, ev in enumerate(('heel_strike', 'toe_off')):
        med = [float(S12[s][ev].get('median_abs_ms') or np.nan) for s in sps]
        p90 = [float(S12[s][ev].get('p90_abs_ms') or np.nan) for s in sps]
        det = [100 * float(S12[s][ev].get('detection_rate') or np.nan) for s in sps]
        axes[0].bar(x + (k - 0.5) * w, med, width=w - 0.04, color=cols[ev], edgecolor=SURFACE, label=labs[ev] + ' median |error|')
        axes[0].scatter(x + (k - 0.5) * w, p90, s=22, color=INK2, zorder=3, marker='_', linewidths=2)
        axes[1].bar(x + (k - 0.5) * w, det, width=w - 0.04, color=cols[ev], edgecolor=SURFACE, label=labs[ev])
        for xi, v in zip(x + (k - 0.5) * w, det):
            if fin(v):
                axes[1].text(xi, v + 1.5, '%.0f' % v, ha='center', fontsize=7.5, color=INK2)
    axes[0].set_ylabel('timing error of paired events (ms)')
    axes[0].set_title('Median |error| (bars) and 90th percentile (ticks)')
    axes[1].set_ylabel('measured events paired within 500 ms (%)')
    axes[1].set_ylim(0, 105)
    axes[1].set_title('Detection rate')
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([SPLIT_SHORT[s] for s in sps])
        style(ax)
    axes[0].legend(handles=[Patch(color=cols['heel_strike'], label='heel-strike'), Patch(color=cols['toe_off'], label='toe-off'),
                            Line2D([], [], marker='_', color=INK2, linestyle='none', markersize=8, markeredgewidth=2, label='90th percentile |error|')],
                   loc='upper left', fontsize=7.5)
    fig.tight_layout()
    save(fig, out, 'fig6_timing_s12.png', captions,
         'S12: heel-strike and toe-off timing from B\'s predicted vertical force (contact = Fy above 20 N for at least '
         '0.25 s with a peak above 50 N) against the measured plate events, every frame of every trial, events paired '
         'one to one within 500 ms. Left: median and 90th percentile of |predicted minus measured|. Right: share of '
         'measured events that were paired.')


# ----------------------------------------------------------------------------------------------- figure 7
def fig_cost(sec, gates, splits, out, captions):
    S12 = g(sec, 'S1_S2') or {}
    S3 = g(sec, 'S3', 'models') or {}
    rm = g(sec, 'rmse') or {}
    if not rm:
        rm = {a: {sp: g(gates, 'models', a, 'rmse', sp, 'all') for sp in splits} for a in g(gates, 'models', default={}) or {}}
    sp = 'test_primary' if 'test_primary' in splits else 'val'
    pts_t = [(a, g(S12, a, 'train_seconds_median'), g(rm, a, sp)) for a in ARMS]
    pts_t = [(a, float(t), float(r)) for a, t, r in pts_t if fin(t) and fin(r) and float(t) > 0]
    pts_l = [(a, g(S3, a, 'batch1_median_us'), g(rm, a, sp)) for a in ARMS]
    pts_l = [(a, float(t), float(r)) for a, t, r in pts_l if fin(t) and fin(r) and float(t) > 0]
    if not pts_t and not pts_l:
        print('skip fig7_cost_vs_error.png: no S1/S3 data')
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.6), sharey=True)
    for ax, pts, xl, title in ((axes[0], pts_t, 'training time, median over seeds (s, log)', 'S1 training cost'),
                               (axes[1], pts_l, 'inference latency, batch 1, one CPU thread (us, log)', 'S3 inference latency')):
        for a, t, r in pts:
            ax.scatter([t], [r], s=70, color=ARM_COLOR[a], edgecolors=SURFACE, linewidths=0.8, zorder=3)
            ax.annotate(a, (t, r), xytext=(5, 4), textcoords='offset points', fontsize=8, color=INK2)
        if pts:
            ax.set_xscale('log')
        ax.set_xlabel(xl)
        ax.set_title(title)
        style(ax)
    axes[0].set_ylabel('pooled RMSE, %s (N m/kg)' % SPLIT_SHORT[sp])
    fig.tight_layout()
    save(fig, out, 'fig7_cost_vs_error.png', captions,
         'Cost against error on the %s split: training time of the selected configuration (S1, median over seeds; GPU '
         'for the networks and for the kernel ridges E and H, CPU for the gradient boosting F) and batch-1 inference '
         'latency measured locally on one CPU thread (S3).' % SPLIT_SHORT[sp])


# ----------------------------------------------------------------------------------------------- figure 8
def fig_conditions(sec, splits, comparator, out, captions):
    S15 = g(sec, 'S15') or {}
    sps = [s for s in splits if s != 'val' and isinstance(S15.get(s), dict)]
    items = []
    for sp in sps:
        for name, d in S15[sp].items():
            if not (isinstance(d, dict) and fin(d.get('ratio'))):
                continue
            twin = S15[sp].get('stair ' + name)
            if isinstance(twin, dict) and twin.get('ratio') == d.get('ratio') and twin.get('n_frames') == d.get('n_frames'):
                continue          # 'ascent'/'descent' on the stairs are the same frames as 'stair ascent'/'stair descent'
            items.append(('%s: %s' % (SPLIT_SHORT[sp], name), d))
    if not items:
        print('skip fig8_per_condition.png: no S15 cells')
        return
    fig, ax = plt.subplots(figsize=(7.4, 0.32 * len(items) + 1.6))
    ax.axvline(1.0, color=INK3, linewidth=1)
    for i, (lab, d) in enumerate(items):
        lo, hi = (d.get('ci95') or [None, None])[:2]
        if fin(lo) and fin(hi):
            ax.plot([float(lo), float(hi)], [i, i], color=ARM_COLOR['B'], linewidth=2)
        ax.scatter([float(d['ratio'])], [i], s=36, color=ARM_COLOR['B'], zorder=3, edgecolors=SURFACE)
        ax.annotate('n = %s' % format(int(d.get('n_frames') or 0), ','), xy=(1.0, i), xycoords=('axes fraction', 'data'),
                    xytext=(6, 0), textcoords='offset points', va='center', fontsize=7, color=INK3)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([l for l, _ in items], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel('RMSE ratio B / %s per condition cell (95 %% CI), exploratory' % comparator)
    style(ax, ygrid=False, xgrid=True)
    fig.tight_layout()
    save(fig, out, 'fig8_per_condition.png', captions,
         'S15 (exploratory): B / %s RMSE ratio per condition cell (incline, direction, speed, stance/swing) with 95 %% '
         'paired subject-bootstrap CIs; n = usable frames in the cell. On the stairs the direction cells are the same '
         'frames as the stair ascent/descent cells and are drawn once.' % comparator)


# ----------------------------------------------------------------------------------------------- figure 9
def fig_power(sec, splits, out, captions):
    S13 = g(sec, 'S13') or {}
    sps = [s for s in splits if isinstance(S13.get(s), dict)]
    arms = [a for a in ARMS if any(fin(g(S13, s, a, 'rmse_W_per_kg')) for s in sps)]
    if not sps or not arms:
        print('skip fig9_power_s13.png: no S13 results')
        return
    fig, axes = plt.subplots(1, len(sps), figsize=(3.2 * len(sps) + 1, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    top = 0.0
    for ax, sp in zip(axes, sps):
        for i, a in enumerate(arms):
            d = S13[sp].get(a) or {}
            v = d.get('rmse_W_per_kg')
            top = max([top] + [float(x) for x in [v] + list(d.get('ci95') or []) if fin(x)])
            if not fin(v):
                continue
            ci = d.get('ci95') or [None, None]
            if fin(ci[0]) and fin(ci[1]):
                ax.plot([i, i], [float(ci[0]), float(ci[1])], color=ARM_COLOR[a], linewidth=2)
            ax.scatter([i], [float(v)], s=56, color=ARM_COLOR[a], edgecolors=SURFACE, zorder=3)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels(arms)
        ax.set_title(SPLIT_SHORT[sp])
        style(ax)
    axes[0].set_ylim(0, top * 1.06 if top > 0 else 1.0)
    axes[0].set_ylabel('joint power RMSE (W/kg)')
    fig.tight_layout()
    save(fig, out, 'fig9_power_s13.png', captions,
         'S13: RMSE of the joint power (predicted moment times the inverse-kinematics angular velocity) per arm and '
         'split, pooled over the three joints, with 95 % subject-bootstrap CIs (1000 resamples, unpaired: each arm '
         'resampled on its own).')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--gates', required=True)
    ap.add_argument('--runs', default=None)
    ap.add_argument('--secondary', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    with open(a.gates) as f:
        gates = json.load(f)
    blind = bool(gates.get('blinded')) or 'blind' in str(gates.get('mode', '')).lower()
    splits = ['val'] if blind else ['val', 'test_primary', 'test_secondary']
    runs = None
    if a.runs and os.path.exists(a.runs):
        with open(a.runs, newline='') as f:
            runs = list(csv.DictReader(f))
    sec = None
    if a.secondary and os.path.exists(a.secondary):
        with open(a.secondary) as f:
            sec = json.load(f)
    comparator = g(sec, 'comparator') or g(gates, 'best_data_only', 'model') or 'comparator'
    os.makedirs(a.out, exist_ok=True)
    captions = {}
    print('blind mode: %s; splits drawn: %s' % (blind, splits))
    fig_stage1(runs, gates, a.out, captions)
    fig_rmse_arms(gates, splits, a.out, captions)
    if not blind:
        fig_gates(gates, a.out, captions)
    if sec is not None:
        fig_learning_curve(sec, splits, comparator, a.out, captions)
        fig_wrench(sec, splits, a.out, captions)
        fig_timing(sec, splits, a.out, captions)
        fig_cost(sec, gates, splits, a.out, captions)
        if not blind:
            fig_conditions(sec, splits, comparator, a.out, captions)
        fig_power(sec, splits, a.out, captions)
    else:
        fig_cost(None, gates, splits, a.out, captions)
    with open(os.path.join(a.out, 'figures.json'), 'w') as f:
        json.dump(dict(gates=os.path.abspath(a.gates), secondary=os.path.abspath(a.secondary) if a.secondary else None,
                       blind=blind, figures=captions), f, indent=1)
    print('%d figures, captions in %s' % (len(captions), os.path.join(a.out, 'figures.json')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
