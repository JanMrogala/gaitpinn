#!/usr/bin/env python3
"""plots_matched.py - figures F1-F10 of the matched physics-layer experiment (PRE_SPEC.md section 15, 16.12).

Reads only eval_matched.json (written by evaluate_matched.py); every number comes from that file, nothing is typed.
Style: exp_common/plotcommon (surface, ink, grid).  Plain arm names of section 15; one fixed colour per arm (the
validated 8-slot categorical palette, the plotcommon colours for A, B, D and G), MLP arms as circles, TCN arms as squares
(secondary encoding), A@B / G@GB as open markers.  Every caption carries the labels of its contrasts.  figures.json holds
the captions.  A figure whose data are absent (e.g. a --val-only evaluation) is drawn with a "not available" note.

  python3 -I -B scripts/plots_matched.py --eval results/eval_files/eval_matched.json --out results/figures [--overwrite]
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import plotcommon as PC  # noqa: E402  (exp_common, imported unchanged; sets the Agg backend and rcParams)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ARMS = ('A', 'B', 'D', 'AS', 'G', 'GB', 'GD', 'GS')
COLOR = {'A': '#2a78d6', 'B': '#eb6834', 'AS': '#1baf7a', 'D': '#eda100', 'GS': '#e87ba4', 'GD': '#008300',
         'G': '#6250d6', 'GB': '#e34948', 'ASP': '#1baf7a', 'A@B': '#2a78d6', 'G@GB': '#6250d6'}
MARKER = {a: ('o' if MC.ARM_KIND.get(a, 'MLP') == 'MLP' else 's') for a in ARMS + ('ASP',)}
MARKER.update({'A@B': 'o', 'G@GB': 's'})
NAME = dict(MC.PLAIN_NAMES)
NAME.update({'A@B': "MLP at the physics-layer MLP's settings", 'G@GB': "TCN at the physics-layer TCN's settings"})
FAMILY_PANELS = ('P', 'S-stairs', 'S-info', 'S-shift')
CI_NOTE = 'error bars: 95 % CI, seed-and-subject bootstrap (exploratory)'
MODE = {'mode': 'final'}           # set by main() from eval_matched.json meta.mode


def _inside(path, root):
    """True if path is root or lies below it (real paths), as evaluate_matched._inside."""
    p, r = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([p, r]) == r


def save(fig, out, fname, captions, cap):
    """plotcommon.save; a figure of a non-final evaluation carries a mark on the image and in its caption."""
    if MODE['mode'] != 'final':
        mark = 'PSEUDO / SYNTHETIC (mode %s): not the final evaluation' % MODE['mode']
        fig.text(0.005, 0.995, mark, ha='left', va='top', fontsize=8, color='#c0392b', fontweight='bold')
        cap = '[%s] %s' % (mark, cap)
    PC.save(fig, out, fname, captions, cap)


def seed0_note(rows):
    """CI note naming the arms whose CIs are seed 0 only (subject bootstrap, no seed draw; 9.1)."""
    s0 = sorted({k.split('|', 1)[0] for k, v in rows.items() if isinstance(v, dict) and 'seed 0 only' in str(v.get('label'))})
    return CI_NOTE + ('; %s: seed 0 only (subject bootstrap without a seed draw)' % ', '.join(s0) if s0 else '')



def fin(x):
    return PC.fin(x)


def lvl(x):
    s = '%.2f' % x
    return s.rstrip('0').rstrip('.')


def na(ax, text):
    ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, color=PC.INK3, fontsize=8, wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def legend_arms(fig, arms, ncol=4):
    hs = [Line2D([], [], color=COLOR[a], marker=MARKER[a], linewidth=2, markersize=6,
                 markerfacecolor='white' if a in ('A@B', 'G@GB', 'ASP') else COLOR[a], label=NAME[a]) for a in arms]
    if hs:
        PC.bottom_legend(fig, hs, ncol=ncol)


def errbar(ax, x, r, arm, offset=0.0, ci_key='ci95', val_key='rmse'):
    if not r or not fin(r.get(val_key)):
        return
    v = r[val_key]
    ci = r.get(ci_key) or [None, None]
    yerr = [[v - ci[0]], [ci[1] - v]] if fin(ci[0]) and fin(ci[1]) else None
    ax.errorbar([x + offset], [v], yerr=yerr, color=COLOR[arm], marker=MARKER[arm], markersize=5, linewidth=1.2, capsize=0,
                markerfacecolor='white' if arm in ('A@B', 'G@GB', 'ASP') else COLOR[arm])


# ---------------------------------------------------------------------------------------------- figures
def f_condition(ev, split_word, unit, fname, num, captions, out):
    """F1 (ramps) and F2 (stairs): pooled RMSE vs incline / height, ascent and descent panels."""
    cells = (ev.get('tables') or {}).get('T3_cells') or {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    arms = [a for a in ARMS if any(k.startswith(a + '|' + split_word) for k in cells)]
    for ax, direction in zip(axes, ('ascent', 'descent')):
        PC.style(ax)
        keys = sorted({k.split('|', 1)[1] for k in cells if k.split('|', 1)[1].startswith(split_word)
                       and k.endswith(direction)}, key=lambda g: float(g.split()[1]))
        if not keys:
            na(ax, 'not available in this evaluation')
            continue
        xs = [float(g.split()[1]) for g in keys]
        span = (max(xs) - min(xs)) or 1.0
        for i, a in enumerate(arms):
            off = (i - (len(arms) - 1) / 2) * span * 0.008
            pts = [cells.get('%s|%s' % (a, g)) for g in keys]
            ys = [p['rmse'] if p and fin(p.get('rmse')) else np.nan for p in pts]
            ax.plot(np.array(xs) + off, ys, color=COLOR[a], linewidth=1.0, alpha=0.6)
            for x, p in zip(xs, pts):
                errbar(ax, x, p, a, off)
        ax.set_xticks(xs)
        ax.set_xticklabels([('%g' % x) for x in xs], rotation=45, fontsize=7)
        ax.set_xlabel('%s (%s), %s' % ('incline' if split_word == 'ramp' else 'step height', unit, direction))
    axes[0].set_ylabel('pooled RMSE (N m/kg)')
    legend_arms(fig, arms)
    nsub = {}
    for k, v in cells.items():
        if k.split('|', 1)[1].startswith(split_word) and isinstance(v, dict) and v.get('n_subjects'):
            nsub.setdefault(k.split('|', 1)[0], set()).add(int(v['n_subjects']))
    counts = {a: max(v) for a, v in nsub.items() if a in arms}
    if not counts or set(counts.values()) == {22}:
        who = '22 unseen subjects'
    else:
        who = 'unseen subjects (%s)' % ', '.join('%s %d' % (a, counts[a]) for a in arms if a in counts)
    fig.suptitle('Pooled RMSE vs %s, %s (out-of-fold)' % ('incline' if split_word == 'ramp' else 'stair height', who),
                 fontsize=10, y=1.02)
    cap = ('F%d. Pooled RMSE (seed-averaged squared errors, out-of-fold) per %s and direction, all tuned arms, %s; %s. '
           'Label: exploratory (per-cell outcomes, section 8 item 6).' % (
               num, 'incline' if split_word == 'ramp' else 'step height', who,
               seed0_note({k: v for k, v in cells.items() if k.split('|', 1)[0] in arms})))
    save(fig, out, fname, captions, cap)


def _f3_xlabel(fam):
    """x-axis label of an F3 family panel; the X / Y pairs are read from MC.PAIRS_P / MC.PAIRS_S (layout only)."""
    pairs = {**MC.PAIRS_P, **MC.PAIRS_S}

    def pair(c):
        x, y, what = pairs[c]
        pre = 'D_' if what == 'degradation' else ''
        return '%s %s%s / %s%s' % (c, pre, x, pre, y)
    rows = ', '.join(pair(c) for c in MC.FAMILIES[fam])
    if fam in ('P', 'S-stairs'):
        return 'ratio (physics / direct)\n%s' % rows
    if fam == 'S-shift':
        deg = [c for c in MC.FAMILIES[fam] if pairs[c][2] == 'degradation']
        oth = [c for c in MC.FAMILIES[fam] if pairs[c][2] != 'degradation']
        return 'ratio: degradation ratio D_X / D_Y (%s), X / Y (%s)\n%s' % (', '.join(deg), ', '.join(oth), rows)
    return 'ratio X / Y\n%s' % rows


def f3_forest(ev, captions, out):
    reg = ev.get('register') or {}
    fams = ev.get('families') or {}
    V = ev.get('V') or {}
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2), gridspec_kw=dict(width_ratios=[2, 2, 4, 4, 4]))
    for ax, fam in zip(axes[:4], FAMILY_PANELS):
        PC.style(ax, ygrid=False, xgrid=True)
        members = MC.FAMILIES[fam]
        f = fams.get(fam) or {}
        rows = [c for c in members]
        for i, c in enumerate(rows):
            e = reg.get(c) or {}
            y = len(rows) - 1 - i
            label = e.get('label', MC.LABELS[c])
            tag = ('blind' if 'blind' in label else 'analogue seen in A7') + (', seed 0 only' if 'seed 0 only' in label
                                                                              else '')
            if not e.get('estimable'):
                ax.text(0.5, y, 'not estimable', transform=ax.get_yaxis_transform(), ha='center', va='center', fontsize=7,
                        color=PC.INK3)
            else:
                v, ci = e['ratio'], e.get('ci_holm') or [None, None]
                col = PC.INK if e.get('decision') in ('lower', 'higher') else PC.INK2
                ax.errorbar([v], [y], xerr=[[v - ci[0]], [ci[1] - v]], fmt='o', color=col, markersize=5, capsize=0,
                            linewidth=1.4)
                ax.text(1.02, y, 'hw %.3f\n(%s %%)' % (e.get('half_width') or float('nan'), lvl(e['holm_level'])),
                        transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6, color=PC.INK2)
            ax.text(-0.02, y, '%s (%s)' % (c, tag), transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=7)
        for xv in (0.95, 1.0, 1.0 / 0.95):
            ax.axvline(xv, color=PC.BASELINE if xv != 1.0 else PC.INK3, linewidth=0.8, linestyle='--' if xv != 1.0 else '-')
        ax.set_yticks([])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        m = f.get('m', 0)
        ax.set_title('%s: m = %d, step 1 at %s %%' % (fam, m, lvl(f['levels'][0])) if m else '%s: not estimable' % fam,
                     fontsize=9)
        ax.set_xlabel(_f3_xlabel(fam), fontsize=8)
    ax = axes[4]
    PC.style(ax, ygrid=False, xgrid=True)
    vids = list(MC.V)
    for i, vid in enumerate(vids):
        e = V.get(vid) or {}
        y = len(vids) - 1 - i
        if not e.get('estimable'):
            ax.text(0.5, y, 'not estimated', transform=ax.get_yaxis_transform(), ha='center', va='center', fontsize=7,
                    color=PC.INK3)
        else:
            v, ci = e['ratio'], e['ci95_fold']
            ax.errorbar([v], [y], xerr=[[v - ci[0]], [ci[1] - v]], fmt='D', color=PC.INK2, markersize=5, capsize=0)
            ax.text(1.02, y, 'hw %.3f\n(95 %%, folds)' % (e.get('half_width_fold') or float('nan')),
                    transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6, color=PC.INK2)
        ax.text(-0.02, y, '%s %s' % (vid, MC.V[vid][2]), transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontsize=7)
    for xv in (0.95, 1.0, 1.0 / 0.95):
        ax.axvline(xv, color=PC.BASELINE if xv != 1.0 else PC.INK3, linewidth=0.8, linestyle='--' if xv != 1.0 else '-')
    ax.set_yticks([])
    ax.set_ylim(-0.7, len(vids) - 0.3)
    ax.set_title('V: descriptive', fontsize=9)
    ax.set_xlabel('ratio of ratios')
    fig.tight_layout(w_pad=7.0)
    cap = ('F3. Forest plot of the contrast register. Panels P, S-stairs, S-info and S-shift: ratio with the CI at the '
           'contrast\'s Holm level (seed-and-subject bootstrap; "seed 0 only" rows: both arms seed 0, no seed draw); '
           'labels per row: "blind" or "analogue seen in A7"; P labels "pre-spec (primary)", S labels "pre-spec '
           '(secondary)". Panel V: "pre-spec estimand '
           '(descriptive)", 95 % fold-cluster CIs, seed 1. Dashed lines at 0.95 and 1/0.95; the CI half-width is printed '
           'beside each row. Error control is per panel (each family at 0.05); no error rate covers the figure as a whole.')
    save(fig, out, 'F3.png', captions, cap)


def f4_subjects(ev, captions, out):
    reg = ev.get('register') or {}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    cmap = plt.get_cmap('tab20', 11)
    npts = {}
    for ax, cid in zip(axes, ('P1', 'P2')):
        PC.style(ax)
        e = reg.get(cid) or {}
        ps = e.get('per_subject')
        if not e.get('estimable') or not ps:
            na(ax, '%s not estimable' % cid)
            continue
        vals = [(v, s, f) for v, s, f in zip(ps['value'], ps['subjects'], ps['folds']) if fin(v)]
        vals.sort()
        npts[cid] = len(vals)
        for i, (v, s, f) in enumerate(vals):
            ax.plot([i], [v], 'o', color=cmap(f), markersize=6)
        ax.axhline(1.0, color=PC.INK3, linewidth=0.8)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([s for _, s, _ in vals], rotation=90, fontsize=6)
        x, y, _ = MC.PAIRS_P[cid]
        ax.set_title('%s: %s / %s, ramps\n%s' % (cid, NAME[x], NAME[y], MC.LABELS[cid]), fontsize=8)
    axes[0].set_ylabel('per-subject RMSE ratio')
    hs = [Line2D([], [], marker='o', color=cmap(f), linestyle='', label='fold %d' % f) for f in range(11)]
    PC.bottom_legend(fig, hs, ncol=11, fontsize=6)
    cap = ('F4. Per-subject paired ratios (seeds averaged) of P1 (label "%s") and P2 (label "%s") on ramps, %s points '
           'ordered by value, coloured by fold.' % (
               MC.LABELS['P1'], MC.LABELS['P2'],
               ('%d' % npts['P1']) if len(set(npts.values())) == 1 and 'P1' in npts and 'P2' in npts else
               ' and '.join('%s %d' % kv for kv in sorted(npts.items())) or 'no'))
    save(fig, out, 'F4.png', captions, cap)


def f5_joints(ev, captions, out):
    t3 = (ev.get('tables') or {}).get('T3') or {}
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    arms = [a for a in ARMS + ('ASP', 'A@B', 'G@GB') if any(k.startswith(a + '|') for k in t3)]
    for ax, fs in zip(axes, ('ID', 'ramps all', 'stairs all')):
        PC.style(ax)
        if not any(k.endswith('|' + fs) for k in t3):
            na(ax, 'not available in this evaluation')
            continue
        w = 0.8 / max(len(arms), 1)
        for i, a in enumerate(arms):
            row = t3.get('%s|%s' % (a, fs))
            if not row:
                continue
            for j, jn in enumerate(('hip', 'knee', 'ankle')):
                r = row.get(jn) or {}
                if not fin(r.get('rmse')):
                    continue
                x = j + (i - (len(arms) - 1) / 2) * w
                ax.bar([x], [r['rmse']], width=w * 0.85, color=COLOR[a], edgecolor=PC.SURFACE, linewidth=1,
                       hatch='//' if a in ('A@B', 'G@GB', 'ASP') else None)
                ci = r.get('ci95') or [None, None]
                if fin(ci[0]):
                    ax.plot([x, x], ci, color=PC.INK, linewidth=0.8)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['hip', 'knee', 'ankle'])
        ax.set_title({'ID': 'ID of the unseen subjects', 'ramps all': 'ramps', 'stairs all': 'stairs'}[fs], fontsize=9)
    axes[0].set_ylabel('RMSE (N m/kg)')
    legend_arms(fig, arms, ncol=4)
    cap = ('F5. Per-joint RMSE per arm on the ID frames of the unseen subjects, ramps and stairs (out-of-fold, seeds '
           'averaged); %s. Label: exploratory (absolute RMSE beside the register ratios, T2/T3).' % seed0_note(t3))
    save(fig, out, 'F5.png', captions, cap)


def f6_wrench(ev, captions, out):
    prof = (ev.get('wrench') or {}).get('stance_profile') or {}
    conds = ('ramp ascent', 'ramp descent', 'stair ascent', 'stair descent')
    comps = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')
    fig, axes = plt.subplots(6, 4, figsize=(12, 11), sharex=True)
    any_data = False
    for ci_, cond in enumerate(conds):
        for k, comp in enumerate(comps):
            ax = axes[k, ci_]
            PC.style(ax)
            for key, ls in (('B', '-'), ('GB', '-')):
                p = prof.get('%s|%s' % (key, cond))
                if not p:
                    continue
                xs = [10 + 20 * i for i in range(len(p))]
                wh = [b['w_hat'][k] if b.get('w_hat') else np.nan for b in p]
                ax.plot(xs, wh, color=COLOR[key], marker=MARKER[key], markersize=4, linewidth=1.4, label='%s implied' % NAME[key])
                if key == 'B':
                    wb = [b['w_bw'][k] if b.get('w_bw') else np.nan for b in p]
                    ax.plot(xs, wb, color=PC.INK, linestyle='--', linewidth=1.2, label='measured w_bw')
                any_data = True
            if k == 0:
                ax.set_title(cond, fontsize=9)
            if ci_ == 0:
                ax.set_ylabel('%s (%s)' % (comp, 'BW' if k < 3 else 'BW m'), fontsize=8)
            if k == 5:
                ax.set_xlabel('stance (%)')
    if not any_data:
        na(axes[0, 0], 'wrench files not available')
    hs = [Line2D([], [], color=COLOR['B'], marker='o', label='MLP + physics layer, implied w_hat'),
          Line2D([], [], color=COLOR['GB'], marker='s', label='TCN + physics layer, implied w_hat'),
          Line2D([], [], color=PC.INK, linestyle='--', label='measured w_bw')]
    PC.bottom_legend(fig, hs, ncol=3)
    cap = ('F6. Mean implied wrench w_hat (B, GB) and measured w_bw over normalised right-leg stance (five 20 % bins), '
           'ramps and stairs, ascent and descent; heading frame (forward, vertical, right). Label: exploratory (section '
           '10). Bg has a 3-dimensional null space, so w_hat vs w_bw agreement is not read as the network learning the '
           'ground-reaction wrench (X11).')
    save(fig, out, 'F6.png', captions, cap)


PHASE_ORDER = ('SW', 'DS1', 'SS1', 'SS2', 'DS2', 'NSS', 'MULTI', 'INC', 'stance', 'swing')


def _phase_names(names):
    """Phase names in the section 10 order (fallback bins and anything else after them, in given order)."""
    known = [p for p in PHASE_ORDER if p in names]
    return known + [n for n in names if n not in known]


def f7_excess(ev, captions, out):
    W = ev.get('wrench') or {}
    ex = W.get('excess') or {}
    cells = W.get('cells') or {}
    conds = ('stair ascent', 'stair descent', 'ramp ascent', 'ramp descent')
    pairs = (('GB', 'G'), ('B', 'A'))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    for i, cond in enumerate(conds):
        ax = axes[0, i]
        PC.style(ax)
        names, shares = None, {}
        for j, (x, y) in enumerate(pairs):
            e = ex.get('%s-%s|%s' % (x, y, cond))
            if not e:
                continue
            if names is None:
                names = _phase_names([n for n in e['phases'] if not n.startswith('third') and n not in ('stance', 'swing')])
            xs = np.arange(len(names)) + (j - 0.5) * 0.38
            ax.bar(xs, [e['phases'][n]['excess_mse_per_row'] if n in e['phases'] else np.nan for n in names], width=0.36,
                   color=COLOR[x], edgecolor=PC.SURFACE)
            shares.update({n: e['phases'][n]['row_share'] for n in names if n in e['phases']})
        if names:
            ax.set_xticks(np.arange(len(names)))
            ax.set_xticklabels(['%s\n%.0f %%' % (n, 100 * (shares.get(n) or 0)) for n in names], fontsize=6.5)
        else:
            na(ax, 'not available')
        ax.axhline(0, color=PC.INK3, linewidth=0.8)
        ax.set_title(cond, fontsize=9)
        if i == 0:
            ax.set_ylabel('excess MSE per row, dSSE / n (N m/kg)^2')
        ax2 = axes[1, i]
        PC.style(ax2)
        names2 = None
        for j, (key, _) in enumerate(pairs):
            got = [k.split('|', 2)[2] for k in cells if k.startswith('%s|%s|' % (key, cond)) and '|third' not in k]
            if not got:
                continue
            names2 = names2 or _phase_names(got)
            xs = np.arange(len(names2)) + (j - 0.5) * 0.38
            c = [cells.get('%s|%s|%s' % (key, cond, n)) for n in names2]
            eF = [sum(v['sse_eF']) if v else np.nan for v in c]
            eM = [sum(v['sse_eM']) if v else np.nan for v in c]
            cr = [sum(v['cross2']) if v else np.nan for v in c]
            ax2.bar(xs, eF, width=0.36, color=COLOR[key], edgecolor=PC.SURFACE)
            ax2.bar(xs, eM, width=0.36, bottom=eF, color=COLOR[key], alpha=0.45, edgecolor=PC.SURFACE, hatch='//')
            ax2.plot(xs, cr, linestyle='', marker='_', color=PC.INK, markersize=8)
        if names2:
            ax2.set_xticks(np.arange(len(names2)))
            ax2.set_xticklabels(names2, fontsize=6.5)
        else:
            na(ax2, 'not available')
        ax2.axhline(0, color=PC.INK3, linewidth=0.8)
        if i == 0:
            ax2.set_ylabel('SSE (N m/kg)^2: e_F solid, e_M hatched')
    hs = [Line2D([], [], color=COLOR['GB'], linewidth=6, label='TCN + physics layer (top: vs TCN)'),
          Line2D([], [], color=COLOR['B'], linewidth=6, label='MLP + physics layer (top: vs MLP)'),
          Line2D([], [], color=PC.INK, marker='_', linestyle='', markersize=8, label='2 sum(e_F . e_M)')]
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    PC.bottom_legend(fig, hs, ncol=3)
    cap = ('F7. Top: excess MSE per row (dSSE_phase / n_phase, squared errors summed over hip, knee and ankle; section '
           '10 item 4) of the physics arm over its direct partner by phase (tick labels: phase and its share of the '
           'condition\'s rows); dSSE CIs are in T7. Bottom: the exact decomposition of the physics arms\' '
           'squared error into the force part e_F, the moment part e_M and the cross term (an arithmetic identity, not a '
           'mechanism). Label: exploratory (section 10; not blind, X12).')
    save(fig, out, 'F7.png', captions, cap)


def f8_diversity(ev, captions, out):
    D = (ev.get('diversity') or {}).get('rmse') or {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    arms = [a for a in MC.DIV_ARMS if any(k.startswith(a + '|') for k in D)]
    ax = axes[0]
    PC.style(ax)
    for a in arms:
        xs, pts = [], []
        for k, cell in ((2, 'k2V'), (4, 'k4V'), (8, 'k8V'), (16, 'k16V')):
            r = D.get('%s|%s|test_primary' % (a, cell))
            if r:
                xs.append(k)
                pts.append(r)
        if pts:
            ax.plot(xs, [p['rmse'] for p in pts], color=COLOR[a], marker=MARKER[a], linewidth=1.4)
            for x, p in zip(xs, pts):
                errbar(ax, x, p, a, ci_key='ci95')
    ax.set_xscale('log', base=2)
    ax.set_xticks([2, 4, 8, 16])
    ax.set_xticklabels(['2', '4', '8', '16'])
    ax.set_xlabel('training subjects k (V = 450,000 rows)')
    ax.set_ylabel('ramp RMSE (N m/kg)')
    if not arms:
        na(ax, 'diversity cells not available')
    ax = axes[1]
    PC.style(ax)
    rows_all = (ev.get('diversity') or {}).get('rows_all_mean') or {}
    xall = {k: rows_all.get(str(k)) or MC.V_ROWS * k / 2.0 for k in (4, 8, 16)}   # folds.json means, else by k
    for a in arms:
        for k, cells in ((4, ('k4V', 'k4all')), (8, ('k8V', 'k8all')), (16, ('k16V', 'k16all'))):
            pts = [D.get('%s|%s|test_primary' % (a, c)) for c in cells]
            if all(pts):
                ax.plot([MC.V_ROWS, xall[k]], [pts[0]['rmse'], pts[1]['rmse']], color=COLOR[a],
                        marker=MARKER[a], linewidth=1.2, alpha={4: 0.4, 8: 0.7, 16: 1.0}[k])
    ax.set_xscale('log')
    ax.set_xlabel('training rows (fixed k = 4, 8, 16; lighter = smaller k)')
    ax.set_ylabel('ramp RMSE (N m/kg), point estimates')
    if not arms:
        na(ax, 'diversity cells not available')
    legend_arms(fig, arms)
    cap = ('F8. Diversity vs volume (seed 1, selected configs): ramp RMSE vs the number of training subjects at fixed '
           'volume V = 450,000 rows (left) and vs training rows at fixed k (right; all-row cells at the fold-mean row '
           'counts of folds.json). Error bars: 95 % CIs of the subject bootstrap (seed 1 only, no seed draw; the '
           'fold-cluster CIs are in T6 as the sensitivity). Labels: V1-V4 are "pre-spec estimand (descriptive)"; the '
           'curves and R_div / R_vol are exploratory (seed 1 only).')
    save(fig, out, 'F8.png', captions, cap)


def f9_curves(ev, captions, out):
    C = ev.get('curves') or {}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    PC.style(ax)
    drew = []
    for a in ARMS:
        per = [v for k, v in C.items() if k.split('|')[0] == a and v.get('check')]
        if not per:
            continue
        mx = max(max(v['check']) for v in per)
        med = []
        for c in range(1, mx + 1):
            vals = [v['val_rmse'][v['check'].index(c)] for v in per if c in v['check']
                    and v['val_rmse'][v['check'].index(c)] is not None]
            med.append(np.median(vals) if vals else np.nan)
        x = np.arange(1, mx + 1) * MC.CADENCE['val_every_rows']
        ax.plot(x, med, color=COLOR[a], linewidth=1.4, linestyle='-' if MARKER[a] == 'o' else '--')
        drew.append(a)
    if not drew:
        na(ax, 'curves not available')
    ax.set_xlabel('training rows (validation every 2^20 rows)')
    ax.set_ylabel('validation RMSE (N m/kg), fold median')
    legend_arms(fig, drew)
    cap = ('F9. Validation RMSE per check (x: training rows, one check every 2^20 rows), median over the 11 folds of the '
           'selected seed-0 run per arm (folds that stopped earlier drop out). Validation data only; label: exploratory.')
    save(fig, out, 'F9.png', captions, cap)


def f10_cost(ev, captions, out):
    cost = ((ev.get('costs') or {}).get('per_arm')) or {}
    t3 = (ev.get('tables') or {}).get('T3') or {}
    fig, ax = plt.subplots(figsize=(6, 3.8))
    PC.style(ax)
    drew = []
    for a in ARMS:
        c = cost.get(a) or {}
        r = (t3.get('%s|ramps all' % a) or {}).get('pooled')
        ts = c.get('train_seconds')
        if not ts or not r or not fin(r.get('rmse')):
            continue
        ax.errorbar([ts['median']], [r['rmse']], xerr=[[ts['median'] - ts['min']], [ts['max'] - ts['median']]],
                    yerr=[[r['rmse'] - r['ci95'][0]], [r['ci95'][1] - r['rmse']]], color=COLOR[a], marker=MARKER[a],
                    markersize=6, capsize=0, linewidth=1)
        ax.annotate(a, (ts['median'], r['rmse']), textcoords='offset points', xytext=(5, 4), fontsize=7, color=PC.INK2)
        drew.append(a)
    if not drew:
        na(ax, 'costs or ramp RMSE not available')
    ax.set_xscale('log')
    ax.set_xlabel('train seconds per run (median, range over runs)')
    ax.set_ylabel('ramp RMSE (N m/kg)')
    legend_arms(fig, drew)
    cap = ('F10. Training cost vs ramp RMSE per arm: median train seconds over the arm\'s runs (bar: range) against the '
           'pooled ramp RMSE with its 95 %% seed-and-subject CI%s. Label: exploratory (costs).' % (
               seed0_note({k: v for k, v in t3.items() if k.split('|', 1)[0] in drew})[len(CI_NOTE):]))
    save(fig, out, 'F10.png', captions, cap)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--eval', default=os.path.join(MC.BASE, 'results', 'eval_files', 'eval_matched.json'))
    ap.add_argument('--out', default=os.path.join(MC.BASE, 'results', 'figures'))
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    with open(a.eval) as fh:
        ev = json.load(fh)
    MODE['mode'] = (ev.get('meta') or {}).get('mode') or 'unknown'
    if MODE['mode'] != 'final' and _inside(a.out, os.path.join(MC.MATCHED, 'results')):
        print('REFUSED: a %s evaluation is never plotted into exp_revision/matched/results (got --out %s)'
              % (MODE['mode'], a.out), file=sys.stderr)
        return 2
    if os.path.exists(os.path.join(a.out, 'figures.json')) and not a.overwrite:
        print('REFUSED: %s exists (use --overwrite)' % os.path.join(a.out, 'figures.json'), file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    captions = {}
    f_condition(ev, 'ramp', 'deg', 'F1.png', 1, captions, a.out)
    f_condition(ev, 'stair', 'in', 'F2.png', 2, captions, a.out)
    f3_forest(ev, captions, a.out)
    f4_subjects(ev, captions, a.out)
    f5_joints(ev, captions, a.out)
    f6_wrench(ev, captions, a.out)
    f7_excess(ev, captions, a.out)
    f8_diversity(ev, captions, a.out)
    f9_curves(ev, captions, a.out)
    f10_cost(ev, captions, a.out)
    PC.write_figures_json(a.out, captions, extra=dict(source=os.path.abspath(a.eval),
                                                      mode=(ev.get('meta') or {}).get('mode')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
