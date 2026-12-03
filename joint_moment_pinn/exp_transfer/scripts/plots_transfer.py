#!/usr/bin/env python3
"""plots_transfer.py - figures of exp_transfer from transfer.json and alignment.json (exp_transfer/PRE_SPEC.md "Figures").
1 transferred against same-lab RMSE per arm and split, both directions (T2 filled, T1 hollow; tau0n and trivial as lines);
2 ratio forest (B/G, B/A@B, D/G, B/A, A/G, the penalty ratios P_BG and P_BA and the per-arm transfer penalties) for T1 and T2;
3 alignment of the 48 inputs; 4 the same on the never-seen validation subjects' test frames; 5 the validation gate (R2 against the
trivial reference).  Two-subject rule (Dimitrov validation P03 + P08; C2D never-seen subset): per-subject values as dots, no CI.
Writes figures.json with the plotted values.
Usage: python3 -I -B plots_transfer.py --json exp_transfer/results/eval_files/transfer.json
       --alignment exp_transfer/results/eval_files/alignment.json --out exp_transfer/results/figures
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import argparse, json  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import plotcommon as PC  # noqa: E402
NB, SB = 'n/a', 'n/a'  # bootstrap resamples and seed, set from the evaluation JSON in main()

ARMS = ['A', 'A@B', 'B', 'D', 'G']
SPLITS = ['val', 'test_primary', 'test_secondary']
PAIRS = ['B/G', 'B/A@B', 'D/G', 'B/A', 'A/G']
PPAIRS = ['P_B/G', 'P_B/A@B']
DIR_TITLE = {'C2D': 'Camargo models on Dimitrov data (C2D)', 'D2C': 'Dimitrov models on Camargo data (D2C)'}
# target splits named by their lab-specific activity mix and subjects (PRE_SPEC note 2(c)); never 'level ground' alone for Dimitrov
TGT_SPLIT = {k: dict(v) for k, v in PC.SPLIT_NAME.items()}
TGT_SPLIT['camargo']['val'] = 'validation (treadmill 79 % + level ground; AB10, AB15, AB20, AB27)'
TGT_SPLIT['dimitrov']['val'] = 'validation (walk, sidestep, sit-stand-walk, stand-to-walk; P03 + P08)'
LOG_TICKS = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]   # plain tick labels of the log ratio axes (fig2, fig4)
GATE_NOTE = ''   # set in main() from the gate rows of transfer.json: ' (none in this run: all gate rows passed)' or the failed count
TDIM = ('(dim) every C2D panel and the D2C source models rest on Dimitrov 2023; caveat as stated in the report: Step-24 kill criterion '
        '(underpowered), hip-to-ankle height proxy, level versus ramp/stair session confound.')


def gate_note(R):
    """Clause after every 'crosses = gate failed' phrase, computed from directions[d].gate[T][arm].passed (never typed)."""
    rows = [bool(v.get('passed')) for Dd in R['directions'].values() for arms in (Dd.get('gate') or {}).values()
            for v in arms.values() if isinstance(v, dict)]
    if rows and all(rows):
        return ' (none in this run: all gate rows passed)'
    return f' ({sum(1 for p in rows if not p)} of {len(rows)} gate rows failed in this run)' 


def fig_rmse(R, out, captions):
    dirs = [d for d in ('C2D', 'D2C') if d in R['directions']]
    fig, axes = plt.subplots(len(dirs), 3, figsize=(12.5, 3.7 * len(dirs)), squeeze=False)
    vals, two = {}, False
    for i, d in enumerate(dirs):
        Dd = R['directions'][d]
        tgt = Dd['target']
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(Dd, 'per_split', sp, default={})
            refs = blk.get('references', {})
            same = blk.get('same_lab', {})
            for x, arm in enumerate(ARMS):
                c = PC.ARM_COLOR[arm]
                s = same.get(arm)
                if s:
                    ax.plot([x - 0.3, x + 0.3], [s['rmse']] * 2, color=c, lw=2.2, alpha=0.9, solid_capstyle='butt')
                    vals[f'{d}/{sp}/same-lab/{arm}'] = dict(rmse=s['rmse'], ci95=s['ci95'])
                for t, dx, mfc in (('T2', -0.12, c), ('T1', 0.12, 'white')):
                    r = PC.g(blk, 'treatments', t, 'rmse', arm)
                    if not r:
                        continue
                    gate = PC.g(Dd, 'gate', t, arm, 'passed', default=False)
                    if r.get('ci_read', True):
                        ax.errorbar([x + dx], [r['rmse']], yerr=[[r['rmse'] - r['ci95'][0]], [r['ci95'][1] - r['rmse']]], fmt='o' if gate else 'x',
                                    ms=6.5 if gate else 7, capsize=3, color=c, mfc=mfc, mec=c, mew=1.6, lw=1.3, alpha=1.0 if gate else 0.55)
                    else:
                        two = True
                        ps = [v for v in (r.get('per_subject_rmse') or []) if PC.fin(v)]
                        if t == 'T2':
                            ax.scatter([x + dx] * len(ps), ps, s=14, color=c, alpha=0.75 if gate else 0.4, zorder=3, edgecolors='none')
                        else:
                            ax.scatter([x + dx] * len(ps), ps, s=16, facecolors='none', edgecolors=c, linewidths=0.9, alpha=0.85 if gate else 0.4, zorder=3)
                        # pooled value as a diamond (filled T2, hollow T1), no CI; a cross if the gate failed
                        ax.plot([x + dx], [r['rmse']], marker='D' if gate else 'x', ms=7, mew=1.6, color=c, mec=c, ls='none', zorder=4,
                                alpha=1.0 if gate else 0.5, mfc=mfc)
                    vals[f'{d}/{sp}/{t}/{arm}'] = dict(rmse=r['rmse'], ci95=r['ci95'], gate_passed=gate, ci_read=r.get('ci_read', True),
                                                       per_subject_rmse=r.get('per_subject_rmse'))
            for ref, ls in (('tau0n', '--'), ('trivial', ':')):
                rr = refs.get(ref)
                if rr:
                    ax.axhline(rr['rmse'], color=PC.ARM_COLOR[ref], lw=1.1, ls=ls)
                    vals[f'{d}/{sp}/{ref}'] = dict(rmse=rr['rmse'], ci95=rr['ci95'])
            ax.set_xticks(range(len(ARMS)))
            ax.set_xticklabels(ARMS)
            PC.title2(ax, DIR_TITLE[d], TGT_SPLIT[tgt][sp], fontsize=9.5)
            if j == 0:
                ax.set_ylabel('pooled RMSE on the target (N m/kg)')
            PC.style(ax)
    h = [Line2D([], [], marker='o', color=PC.INK2, ls='none', ms=6.5, label='transferred, T2 target standardisation'),
         Line2D([], [], marker='o', color=PC.INK2, mfc='white', mew=1.6, ls='none', ms=6.5, label='transferred, T1 source standardisation'),
         Line2D([], [], marker='x', color=PC.INK2, ls='none', ms=7, alpha=0.55, label='gate failed (val R2 <= 0), not read'),
         Line2D([], [], color=PC.INK2, lw=2.2, label='same-lab run of the arm (target\'s own, seeds 0-2)'),
         Line2D([], [], color=PC.ARM_COLOR['tau0n'], lw=1.1, ls='--', label='tau0n (physics only, no learning)'),
         Line2D([], [], color=PC.ARM_COLOR['trivial'], lw=1.1, ls=':', label='trivial (training-split mean)')]
    if two:
        h += PC.two_subject_handles(pooled='D', label='two subjects (C2D validation, P03 + P08): per-subject RMSE (small dots),\n'
                                                      'pooled RMSE (diamond, filled T2 / hollow T1), no CI')
    PC.bottom_legend(fig, h, ncol=3)
    PC.save(fig, out, 'fig1_transferred_vs_samelab.png', captions,
            f'Pooled RMSE (N m/kg) on the target dataset of the transferred arms (dots with 95 % subject-bootstrap CIs, {NB} resamples, '
            f'seed {SB}; filled = T2 target standardisation, hollow = T1 source standardisation; crosses = interpretability gate failed, '
            f'validation R2 against the trivial constant at or below 0{GATE_NOTE}) against the same-lab runs of the same arm (thick bars), tau0n '
            '(dashed) and the trivial constant (dotted). Rows: directions; columns: target splits. Dimitrov validation has two subjects (P03, '
            'P08): per-subject values as small dots and the pooled value as a diamond (filled T2, hollow T1), no CI. Confounds (letters of the '
            'pre-spec note): (a) no '
            'resampling or refiltering (200 Hz / 6 Hz against 100 Hz / 20 Hz) and B\'s output layer holds the target\'s own tau0n term; '
            '(e) the transferred TCN\'s receptive field changes duration (Camargo G c128_L4: 121 frames = 0.6 s at home, 1.2 s on Dimitrov; '
            'Dimitrov G c64_L3: 57 frames = 0.57 s at home, 0.285 s on Camargo); (f) C2D edge halo; (b), (c), (d) in the report; (dim) every '
            'C2D statistic and the D2C source models rest on Dimitrov 2023 (underpowered, Step-24 kill criterion; height proxy; session confound).', vals)


def fig_forest(R, out, captions):
    dirs = [d for d in ('C2D', 'D2C') if d in R['directions']]
    rows = [(t, k, 'ratios') for t in ('T2', 'T1') for k in PAIRS] + [(t, k, 'loses_less') for t in ('T2', 'T1') for k in PPAIRS] + \
           [(t, a, 'penalty') for t in ('T2', 'T1') for a in ARMS]
    fig, axes = plt.subplots(len(dirs), 3, figsize=(12.5, 0.27 * len(rows) * len(dirs) + 1.4 * len(dirs)), squeeze=False)
    vals, two = {}, False
    for i, d in enumerate(dirs):
        Dd = R['directions'][d]
        tgt = Dd['target']
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(Dd, 'per_split', sp, 'treatments', default={})
            labels = []
            for y, (t, key, kind) in enumerate(rows):
                lab = {'ratios': f'{t} {key}', 'loses_less': f'{t} {key} penalty ratio', 'penalty': f'{t} {key} transferred / same-lab'}[kind]
                labels.append(lab)
                r = PC.g(blk, t, kind, key)
                if not r or 'ratio' not in r:
                    ax.text(1.0, y, 'n/a', va='center', ha='center', color=PC.INK3, fontsize=7)
                    continue
                arm = key.replace('P_', '').split('/')[0]
                c = PC.ARM_COLOR[arm]
                ok = str(r.get('gate', 'read')) == 'read'
                two |= not r.get('ci_read', True)
                PC.point_ci(ax, r, y, c, horizontal=True, ok=ok, key='ratio')
                vals[f'{d}/{sp}/{lab}'] = dict(ratio=r['ratio'], ci95=r['ci95'], gate=r.get('gate'), reading=r.get('reading'),
                                               ci_read=r.get('ci_read', True), per_subject_ratio=r.get('per_subject_ratio'),
                                               confound_ids=r.get('confound_ids'))
            ax.axvline(1.0, color=PC.INK3, lw=1)
            ax.axhline(len(PAIRS) * 2 - 0.5, color=PC.GRID, lw=0.8)
            ax.axhline(len(PAIRS) * 2 + len(PPAIRS) * 2 - 0.5, color=PC.GRID, lw=0.8)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(labels if j == 0 else [''] * len(rows), fontsize=7)
            ax.invert_yaxis()
            ax.set_xscale('log')
            PC.plain_log_ticks(ax, ticks=LOG_TICKS)
            PC.title2(ax, DIR_TITLE[d], TGT_SPLIT[tgt][sp], fontsize=9.5)
            ax.set_xlabel('RMSE ratio (log scale)')
            PC.style(ax, ygrid=False, xgrid=True)
    h = [Line2D([], [], marker='x', color=PC.INK2, ls='none', ms=6.5, alpha=0.5, label='cross: at least one arm failed the validation gate, listed not read' + GATE_NOTE)]
    if two:
        h += PC.two_subject_handles(horizontal=True, pooled='|', label='two subjects (C2D validation, P03 + P08): per-subject values (dots), pooled value (bar), no CI')
    PC.bottom_legend(fig, h, ncol=1)
    PC.save(fig, out, 'fig2_ratio_forest.png', captions,
            'RMSE ratios among the transferred arms (B/G, B/A@B, D/G, B/A, A/G), the penalty ratios P_BG = (B transferred / B same-lab) / '
            '(G transferred / G same-lab) and P_BA (same with A@B; one shared paired resample; a CI below 1 = "B loses less in transfer"), '
            'and the transfer penalty of each arm (transferred / same-lab run of the same arm) under T2 (target standardisation, primary) '
            f'and T1 (source standardisation), 95 % paired subject-bootstrap CIs ({NB} resamples, seed {SB}), log scale with plain tick labels, '
            f'line at 1. Crosses: at least one arm failed the validation gate; those rows are listed, not read{GATE_NOTE}. Dimitrov validation '
            '(two subjects): per-subject values as dots and the pooled value as a bar, no CI. Rows: directions; columns: target splits. ' + TDIM, vals)


def fig_never_seen(R, out, captions):
    dirs = [d for d in ('C2D', 'D2C') if d in R['directions']]
    rows = [(t, k, 'loses_less_val_subjects') for t in ('T2', 'T1') for k in PPAIRS] + [(t, a, 'penalty_val_subjects') for t in ('T2', 'T1') for a in ARMS]
    fig, axes = plt.subplots(len(dirs), 2, figsize=(9.5, 0.27 * len(rows) * len(dirs) + 1.4 * len(dirs)), squeeze=False)
    vals, two = {}, False
    for i, d in enumerate(dirs):
        Dd = R['directions'][d]
        tgt = Dd['target']
        for j, sp in enumerate(['test_primary', 'test_secondary']):
            ax = axes[i][j]
            blk = PC.g(Dd, 'per_split', sp, 'treatments', default={})
            subj = PC.g(Dd, 'per_split', sp, 'val_subjects_in_split', 'subjects', default=[]) or []
            labels = []
            for y, (t, key, kind) in enumerate(rows):
                lab = f'{t} {key} penalty ratio' if kind.startswith('loses') else f'{t} {key} transferred / same-lab'
                labels.append(lab)
                r = PC.g(blk, t, kind, key)
                if not r or 'ratio' not in r:
                    ax.text(1.0, y, 'n/a', va='center', ha='center', color=PC.INK3, fontsize=7)
                    continue
                arm = key.replace('P_', '').split('/')[0]
                ok = str(r.get('gate', 'read')) == 'read'
                two |= not r.get('ci_read', True)
                PC.point_ci(ax, r, y, PC.ARM_COLOR[arm], horizontal=True, ok=ok, key='ratio')
                vals[f'{d}/{sp}/{lab}'] = dict(ratio=r['ratio'], ci95=r['ci95'], gate=r.get('gate'), reading=r.get('reading'),
                                               ci_read=r.get('ci_read', True), per_subject_ratio=r.get('per_subject_ratio'))
            ax.axvline(1.0, color=PC.INK3, lw=1)
            ax.axhline(len(PPAIRS) * 2 - 0.5, color=PC.GRID, lw=0.8)
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels(labels if j == 0 else [''] * len(rows), fontsize=7)
            ax.invert_yaxis()
            ax.set_xscale('log')
            PC.plain_log_ticks(ax, ticks=LOG_TICKS)
            PC.title2(ax, DIR_TITLE[d], TGT_SPLIT[tgt][sp], extra=f"validation subjects {', '.join(subj)} (not in any training set)")
            ax.set_xlabel('ratio (log scale)')
            PC.style(ax, ygrid=False, xgrid=True)
    h = [Line2D([], [], marker='x', color=PC.INK2, ls='none', ms=6.5, alpha=0.5, label='cross: gate failed, not read' + GATE_NOTE)]
    if two:
        h += PC.two_subject_handles(horizontal=True, pooled='|', label='two subjects (C2D rows, P03 + P08): per-subject values (dots), pooled value (bar), no CI')
    PC.bottom_legend(fig, h, ncol=1)
    PC.save(fig, out, 'fig4_never_seen_subjects.png', captions,
            'Transfer penalties (transferred / same-lab, per arm) and penalty ratios P_BG, P_BA restricted to the test frames of the '
            'target\'s validation subjects (not in any training set), which no same-lab run saw in training (Camargo AB10, AB15, AB20, AB27: '
            f'paired subject bootstrap, 95 % CI, {NB} resamples, seed {SB}; Dimitrov P03, P08: two-subject rule, per-subject values as dots, '
            'pooled value as the bar, no CI). This removes the training-subject overlap of confound (d), but not the use of these subjects\' '
            'validation frames for early stopping and configuration selection by the same-lab runs; the tables still list (d) on these rows '
            f'because the attachment rule puts it on every test-split penalty; descriptive. Log scale with plain tick labels. Crosses: gate '
            f'failed, not read{GATE_NOTE}. ' + TDIM, vals)


def fig_gate(R, out, captions):
    dirs = [d for d in ('C2D', 'D2C') if d in R['directions']]
    fig, axes = plt.subplots(1, len(dirs), figsize=(5.2 * len(dirs), 3.6), squeeze=False)
    vals, two = {}, False
    for i, d in enumerate(dirs):
        ax = axes[0][i]
        Dd = R['directions'][d]
        val = PC.g(Dd, 'per_split', 'val', default={})
        for x, arm in enumerate(ARMS):
            c = PC.ARM_COLOR[arm]
            s = PC.g(val, 'same_lab_r2_vs_trivial', arm)
            if s and PC.fin(s.get('r2')):
                ax.plot([x - 0.3, x + 0.3], [s['r2']] * 2, color=c, lw=2.2, alpha=0.9, solid_capstyle='butt')
                vals[f'{d}/same-lab/{arm}'] = dict(r2=s['r2'], ci95=s.get('ci95'))
            for t, dx, mfc in (('T2', -0.12, c), ('T1', 0.12, 'white')):
                r = PC.g(val, 'treatments', t, 'r2_vs_trivial', arm)
                if not r or not PC.fin(r.get('r2')):
                    continue
                passed = PC.g(Dd, 'gate', t, arm, 'passed', default=False)
                ci = r.get('ci95') or [None, None]
                ci_read = r.get('ci_read', True)
                if ci_read and PC.fin(ci[0]) and PC.fin(ci[1]):
                    ax.errorbar([x + dx], [r['r2']], yerr=[[r['r2'] - ci[0]], [ci[1] - r['r2']]], fmt='o' if passed else 'x', ms=6.5, capsize=3,
                                color=c, mfc=mfc, mec=c, mew=1.6, lw=1.3, alpha=1.0 if passed else 0.55)
                else:
                    # two-subject rule (Dimitrov validation): pooled value as the large marker, per-subject R2 as small dots, no CI bar
                    two = True
                    psr = [v for v in (r.get('per_subject_r2') or []) if PC.fin(v)]
                    if psr:
                        ax.scatter([x + dx] * len(psr), psr, s=14, color=c, alpha=0.75 if passed else 0.4, zorder=3, edgecolors='none')
                    ax.plot([x + dx], [r['r2']], marker='o' if passed else 'x', ms=8, color=c, mfc=mfc, mec=c, mew=1.6, ls='none', zorder=4)
                vals[f'{d}/{t}/{arm}'] = dict(r2=r['r2'], ci95=ci if ci_read else None, ci_read=ci_read, per_subject_r2=r.get('per_subject_r2'),
                                              gate_passed=passed)
        tr = PC.g(val, 'tau0n_r2_vs_trivial')
        if tr and PC.fin(tr.get('r2')):
            ax.axhline(tr['r2'], color=PC.ARM_COLOR['tau0n'], lw=1.1, ls='--')
            vals[f'{d}/tau0n'] = dict(r2=tr['r2'], ci95=tr.get('ci95'))
        ax.axhline(0.0, color=PC.FLAG, lw=1.0)
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels(ARMS)
        tgt = Dd['target']
        PC.title2(ax, DIR_TITLE[d], f"gate on {TGT_SPLIT[tgt]['val']}", fontsize=9.5)
        ax.set_ylabel('pooled R2 against the trivial constant')
        PC.style(ax)
    h = [Line2D([], [], marker='o', color=PC.INK2, ls='none', ms=6.5, label='transferred, T2'),
         Line2D([], [], marker='o', color=PC.INK2, mfc='white', mew=1.6, ls='none', ms=6.5, label='transferred, T1'),
         Line2D([], [], marker='x', color=PC.INK2, ls='none', ms=7, alpha=0.55, label='gate failed (R2 <= 0)'),
         Line2D([], [], color=PC.INK2, lw=2.2, label='same-lab run of the arm'),
         Line2D([], [], color=PC.ARM_COLOR['tau0n'], lw=1.1, ls='--', label='tau0n (physics only)'),
         Line2D([], [], color=PC.FLAG, lw=1.0, label='gate threshold R2 = 0')]
    if two:
        h += PC.two_subject_handles(pooled='o', label='two subjects (C2D): per-subject R2 (small dots), pooled R2 (large marker), no CI')
    PC.bottom_legend(fig, h, ncol=3)
    PC.save(fig, out, 'fig5_gate.png', captions,
            'Interpretability gate: pooled R2 = 1 - MSE_model / MSE_trivial on the target\'s validation split (trivial = mean target of the '
            'target\'s training split), transferred arms under T2 (filled) and T1 (hollow) with the CI from the paired bootstrap of the RMSE '
            'ratio (Dimitrov validation P03, P08, two subjects: the large filled/hollow marker is the pooled R2 and the two small dots are the '
            'per-subject R2 values, no CI), against the same-lab runs (bars) and tau0n (dashed). An arm is read when its pooled R2 point '
            'estimate is above the red line (R2 > 0); the CIs are descriptive and not part of the gate; crosses = gate failed'
            f'{GATE_NOTE}. A Dimitrov-validation R2 rests on two subjects and a lab-specific activity mix (confound (c)). Five cross-lab '
            'smoke passes exposed validation values before the LUMI job (report). ' + TDIM, vals)


def fig_alignment(AL, out, captions):
    rows = AL.get('walk', [])
    if not rows:
        print('skip fig3_alignment.png: no alignment rows')
        return
    names = [r['feature'] for r in rows]
    shift = np.array([r['shift'] if r['shift'] is not None else np.nan for r in rows])
    ratio = np.array([r['sd_ratio'] if r['sd_ratio'] is not None else np.nan for r in rows])
    flagged = np.array([bool(r['flags']) for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.2 * len(names) + 1.2), sharey=True)
    y = np.arange(len(names))
    cols = [PC.FLAG if f else PC.INK3 for f in flagged]
    axes[0].barh(y, shift, color=cols, height=0.7)
    axes[0].axvline(0, color=PC.INK2, lw=0.8)
    for v in (-1, 1):
        axes[0].axvline(v, color=PC.BASELINE, lw=0.8, ls='--')
    axes[0].set_xlabel('standardised mean shift (mu_D - mu_C) / sd_C')
    axes[1].scatter(ratio, y, color=cols, s=18, zorder=3)
    axes[1].set_xscale('log')
    axes[1].axvline(1, color=PC.INK2, lw=0.8)
    for v in (0.5, 2.0):
        axes[1].axvline(v, color=PC.BASELINE, lw=0.8, ls='--')
    axes[1].set_xlabel('sd ratio sd_D / sd_C (log)')
    PC.plain_log_ticks(axes[1], ticks=[0.1, 0.2, 0.5, 1.0, 2.0])
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=7)
    axes[0].invert_yaxis()
    for ax in axes:
        PC.style(ax, ygrid=False, xgrid=True)
    fig.suptitle(f"Input alignment on level-ground walking frames of the training splits: Camargo {AL['camargo']['n_walk_frames']} frames "
                 f"({AL['camargo']['n_walk_subjects']} subjects), Dimitrov {AL['dimitrov']['n_walk_frames']} frames ({AL['dimitrov']['n_walk_subjects']} subjects); "
                 f"red = flagged (|shift| > 1 or ratio outside [0.5, 2])", fontsize=9)
    fig.tight_layout()
    PC.save(fig, out, 'fig3_alignment.png', captions,
            'Alignment of the 48 raw input features between the datasets, computed on the level-ground "walk" frames of each training '
            'split (inputs only, no label): left, standardised mean shift (mu_D - mu_C) / sd_C with the +-1 flag limits dashed; right, '
            'ratio of standard deviations sd_D / sd_C (log scale) with the [0.5, 2] flag limits dashed. Red marks a feature flagged by '
            'either criterion and is used in both panels (e.g. a feature flagged by its sd ratio only). height_m is the measured height on '
            'Camargo and a hip-to-ankle proxy (/0.491) on Dimitrov, and mass_info is defined differently (confound (b)); Dimitrov 2023 is '
            'underpowered (Step-24 kill criterion) and has the level versus ramp/stair session confound.',
            dict(features=names, shift=[None if not np.isfinite(v) else float(v) for v in shift],
                 sd_ratio=[None if not np.isfinite(v) else float(v) for v in ratio], flagged=flagged.tolist()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True)
    ap.add_argument('--alignment', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    with open(a.json) as fh:
        R = json.load(fh)
    global NB, SB, GATE_NOTE
    NB, SB = f"{int(R['n_boot']):,}".replace(',', ' '), R['seed']
    GATE_NOTE = gate_note(R)
    with open(a.alignment) as fh:
        AL = json.load(fh)
    os.makedirs(a.out, exist_ok=True)
    captions = {}
    fig_rmse(R, a.out, captions)
    fig_forest(R, a.out, captions)
    fig_alignment(AL, a.out, captions)
    fig_never_seen(R, a.out, captions)
    fig_gate(R, a.out, captions)
    PC.write_figures_json(a.out, captions, dict(source=os.path.abspath(a.json), source_created=R.get('created'), alignment=os.path.abspath(a.alignment)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
