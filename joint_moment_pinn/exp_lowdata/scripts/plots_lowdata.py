#!/usr/bin/env python3
"""plots_lowdata.py - figures of exp_lowdata from lowdata.json (exp_lowdata/PRE_SPEC.md "Figures").
1 learning curves (RMSE against training subjects, log x, CI band), rows = datasets, columns = splits;
2 ratio curves B/G, D/G, B/A@B with CIs; 3 per-draw scatter; 4 RMSE on the never-trained subjects; 5 ratios on the
never-trained subjects; 6 interaction I_k = (ratio at k) / (ratio at full); 7 per-draw ratios with per-draw CIs.
Two-subject rule (Dimitrov never-trained subjects P03, P08): per-subject values as dots, no CI.  Writes figures.json.
Usage: python3 -I -B plots_lowdata.py --json exp_lowdata/results/eval_files/lowdata.json --out exp_lowdata/results/figures
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import argparse, json  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import plotcommon as PC  # noqa: E402
NB, SB = 'n/a', 'n/a'  # bootstrap resamples and seed, set from the evaluation JSON in main()

ARMS = ['A', 'A@B', 'B', 'D', 'E', 'G']
SPLITS = ['val', 'test_primary', 'test_secondary']
RATIOS = ['B/G', 'D/G', 'B/A@B']
RATIO_COLOR = {'B/G': PC.ARM_COLOR['B'], 'D/G': PC.ARM_COLOR['D'], 'B/A@B': PC.ARM_COLOR['A']}


def sizes_of(block):
    return sorted(int(k) for k in block)


def seen_label(D, sp, k):
    """'k\n(seen/split)' from per_split.seen_in_training[k][draw] (n_seen of n_split_subjects; the maximum over the draws)."""
    si = PC.g(D, 'per_split', sp, 'seen_in_training', str(k), default={}) or {}
    ns = [v.get('n_seen') for v in si.values() if isinstance(v, dict) and v.get('n_seen') is not None]
    tot = [v.get('n_split_subjects') for v in si.values() if isinstance(v, dict) and v.get('n_split_subjects') is not None]
    if not ns or not tot:
        return str(k)
    return f"{k}\n({max(ns)}/{tot[0]})"


def nt_stat(D, sp, arm, k):
    """never-trained RMSE statistic of an arm at size k (dict with rmse, ci95, ci_read, per_subject_rmse) or None."""
    return PC.g(D, 'per_split', sp, 'rmse', arm, str(k), 'never_trained')


def fig_curves(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 3.6 * len(names)), squeeze=False)
    vals, two = {}, False
    for i, name in enumerate(names):
        D = R['datasets'][name]
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'rmse', default={})
            two_here = False
            for arm in ARMS:
                if arm not in blk:
                    continue
                ks = sizes_of(blk[arm])
                y = [blk[arm][str(k)]['rmse'] for k in ks]
                lo = [blk[arm][str(k)]['ci95'][0] for k in ks]
                hi = [blk[arm][str(k)]['ci95'][1] for k in ks]
                read = [bool(blk[arm][str(k)].get('ci_read', True)) for k in ks]
                psub = [[float(p) for p in (blk[arm][str(k)].get('per_subject_rmse') or []) if PC.fin(p)] for k in ks]
                c = PC.ARM_COLOR[arm]
                ax.plot(ks, y, marker='o', ms=4.5, lw=1.8, color=c, ls=PC.ARM_LS.get(arm, '-'), label=PC.ARM_NAME[arm],
                        mfc='white' if arm == 'A@B' else c, mew=1.3)
                if all(read):
                    if arm != 'A@B':  # A@B (A's hue, dashed, open marker) is drawn without a band; its CI is in figures.json
                        ax.fill_between(ks, lo, hi, color=c, alpha=0.12, lw=0)
                else:
                    # two-subject rule: no CI band; the per-subject values are drawn as small dots
                    two = two_here = True
                    for k, p in zip(ks, psub):
                        ax.scatter([k] * len(p), p, s=13, color=c, alpha=0.75, edgecolors='none', zorder=3)
                vals[f'{name}/{sp}/{arm}'] = dict(sizes=ks, rmse=y, ci_lo=lo, ci_hi=hi, ci_read=read, per_subject_rmse=psub)
            ax.set_xscale('log')
            ks_all = sorted({int(k) for arm in blk for k in blk[arm]})
            ax.set_xticks(ks_all)
            ax.set_xticklabels([seen_label(D, sp, k) for k in ks_all], fontsize=7)
            ax.minorticks_off()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp])
            if two_here:
                PC.pad_top(ax, 0.25)
                PC.panel_legend(ax, PC.two_subject_handles(pooled='o', label='two subjects (P03, P08): per-subject values (small dots),\n'
                                                                             'pooled value (line marker), no band'))
            ax.set_xlabel('training subjects\n(seen in training / subjects of the split)')
            if j == 0:
                ax.set_ylabel('pooled RMSE (N m/kg)')
            PC.style(ax)
    PC.bottom_legend(fig, PC.arm_handles(ARMS), ncol=6)
    PC.save(fig, out, 'fig1_learning_curves.png', captions,
            'Learning curves: pooled RMSE (hip, knee, ankle moments, N m/kg) against the number of training subjects (log scale, plain '
            'integer ticks), one panel per split, one row per dataset; squared errors averaged over the three draws (draw and seed vary '
            f'together, seed = draw; the three seeds at the full-data point) frame by frame, band = 95 % subject-bootstrap CI ({NB} resamples, '
            f'seed {SB}). The second tick line gives how many of the split\'s subjects were in the training set at that size (the training '
            'subjects also walk the ramps and stairs; the validation subjects were never trained on). A@B is dashed in A\'s hue with an open '
            'marker and is drawn without a band (its CI is in figures.json); on Dimitrov A@B exists only at the full point (single marker). '
            'Full-data point: Camargo 18 subjects (A7 seeds 0-2), Dimitrov 8 subjects (Step-24 seeds 0-2). On the Dimitrov validation split '
            '(two subjects, P03 and P08) the per-subject values are the small dots, the line marker is the pooled value and no band is drawn '
            '(two-subject rule; legend in that panel).', vals)


def fig_ratios(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 3.4 * len(names)), squeeze=False)
    vals, two = {}, False
    for i, name in enumerate(names):
        D = R['datasets'][name]
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'ratios', default={})
            ks_all = set()
            two_here = False
            for r_i, key in enumerate(RATIOS):
                if key not in blk:
                    continue
                ks = sorted(int(k) for k, v in blk[key].items() if 'ratio' in v)
                if not ks:
                    continue
                ks_all |= set(ks)
                y = np.array([blk[key][str(k)]['ratio'] for k in ks])
                lo = np.array([blk[key][str(k)]['ci95'][0] for k in ks])
                hi = np.array([blk[key][str(k)]['ci95'][1] for k in ks])
                read = [bool(blk[key][str(k)].get('ci_read', True)) for k in ks]
                x = np.array(ks, dtype=float) * (1.0 + 0.06 * (r_i - 1))
                ax.plot(x, y, '-', lw=1.6, color=RATIO_COLOR[key], label=key)
                for xk, k in zip(x, ks):
                    # CI bar when the CI is read; with two subjects (ci_read False) the per-subject ratios as dots and the pooled value as a bar
                    PC.point_ci(ax, blk[key][str(k)], float(xk), RATIO_COLOR[key], horizontal=False, ms=4.5, key='ratio')
                if not all(read):
                    two = two_here = True
                vals[f'{name}/{sp}/{key}'] = dict(sizes=ks, ratio=y.tolist(), ci_lo=lo.tolist(), ci_hi=hi.tolist(), ci_read=read,
                                                  per_subject_ratio=[blk[key][str(k)].get('per_subject_ratio') for k in ks])
            ax.axhline(1.0, color=PC.INK3, lw=1, ls='-')
            ax.set_xscale('log')
            ks_all = sorted(ks_all)
            if ks_all:
                ax.set_xticks(ks_all)
                ax.set_xticklabels([str(k) for k in ks_all])
            ax.minorticks_off()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp])
            if two_here:
                PC.pad_top(ax, 0.3)
                PC.panel_legend(ax, PC.two_subject_handles(label='two subjects (P03, P08): per-subject ratios (dots),\npooled ratio (bar), no CI'))
            ax.set_xlabel('training subjects')
            if j == 0:
                ax.set_ylabel('RMSE ratio')
            PC.style(ax)
    h = [plt.Line2D([], [], color=RATIO_COLOR[k], lw=2, label=k) for k in RATIOS]
    PC.bottom_legend(fig, h, ncol=3)
    PC.save(fig, out, 'fig2_ratio_curves.png', captions,
            f'RMSE ratios at equal training-set size, B/G, D/G and B/A@B, with 95 % paired subject-bootstrap CIs ({NB} resamples, '
            f'seed {SB}), one panel per split, one row per dataset; points at the same size are offset slightly for legibility. '
            'Line at 1 = no difference; a CI that includes 1 is read as "no detectable difference". On the Dimitrov validation split '
            '(two subjects, P03 and P08) the per-subject ratios are the dots and the pooled ratio the bar marker, with no CI and no '
            'reading (two-subject rule; legend in that panel). B/A@B on Dimitrov exists only at k = 8 (A@B has no children), a single '
            'marker. A pooled reading here is qualified (* in the report tables) when the per-draw CIs of fig7 do not all point the same '
            'way (draw-consistency rule).', vals)


def fig_draws(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 3.4 * len(names)), squeeze=False)
    vals = {}
    for i, name in enumerate(names):
        D = R['datasets'][name]
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'rmse', default={})
            ks_all = set()
            for a_i, arm in enumerate(ARMS):
                if arm not in blk:
                    continue
                for k in sizes_of(blk[arm]):
                    pd = blk[arm][str(k)]['per_draw_rmse']
                    x = k * (1.0 + 0.045 * (a_i - 2.5))
                    if arm == 'A@B':  # open dots in A's hue
                        ax.scatter([x] * len(pd), pd, s=16, facecolors='none', edgecolors=PC.ARM_COLOR[arm], linewidths=1.0, zorder=3)
                    else:
                        ax.scatter([x] * len(pd), pd, s=14, color=PC.ARM_COLOR[arm], alpha=0.85, edgecolors='none', zorder=3)
                    ax.plot([x], [blk[arm][str(k)]['rmse']], marker='_', ms=9, mew=1.6, color=PC.ARM_COLOR[arm], ls='none', zorder=4)
                    ks_all.add(k)
                    vals[f'{name}/{sp}/{arm}/{k}'] = dict(per_draw_rmse=pd, draws=blk[arm][str(k)]['draws'], pooled_rmse=blk[arm][str(k)]['rmse'])
            ax.set_xscale('log')
            ks_all = sorted(ks_all)
            if ks_all:
                ax.set_xticks(ks_all)
                ax.set_xticklabels([str(k) for k in ks_all])
            ax.minorticks_off()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp])
            ax.set_xlabel('training subjects')
            if j == 0:
                ax.set_ylabel('RMSE per draw (N m/kg)')
            PC.style(ax)
    PC.bottom_legend(fig, PC.arm_handles(ARMS), ncol=6)
    PC.save(fig, out, 'fig3_per_draw.png', captions,
            'Per-draw RMSE (dots: each of the three subject draws, with seed = draw, so draw and seed vary together; at the full-data '
            'point the three seeds on the full training set) at every training-set size, with the pooled draw-averaged RMSE as a dash; '
            'arms offset horizontally for legibility (A@B as open dots in A\'s hue; on Dimitrov A@B exists only at the full point). Shows '
            'the spread over the choice of training subjects (and the seed) at each size; the two cannot be separated with one seed per draw.', vals)


TEST_SPLITS = ['test_primary', 'test_secondary']


def fig_never_trained(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 3.6 * len(names)), squeeze=False)
    vals, two = {}, False
    for i, name in enumerate(names):
        D = R['datasets'][name]
        nts = PC.g(D, 'never_trained_subjects', default=[]) or []
        for j, sp in enumerate(TEST_SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'rmse', default={})
            ks_all = set()
            two_here = False
            for a_i, arm in enumerate(ARMS):
                if arm not in blk:
                    continue
                ks = [k for k in sizes_of(blk[arm]) if nt_stat(D, sp, arm, k)]
                if not ks:
                    continue
                c = PC.ARM_COLOR[arm]
                y = [nt_stat(D, sp, arm, k)['rmse'] for k in ks]
                xs = [k * (1.0 + 0.03 * (a_i - 2.5)) for k in ks]  # arms offset horizontally; the line runs through its own points
                ax.plot(xs, y, lw=1.6, color=c, ls=PC.ARM_LS.get(arm, '-'), marker='none', alpha=0.9)
                for k, x in zip(ks, xs):
                    st = nt_stat(D, sp, arm, k)
                    two_here |= not st.get('ci_read', True)
                    PC.point_ci(ax, st, x, c, horizontal=False, ms=4.5, key='rmse', mfc='white' if arm == 'A@B' else None)
                ks_all |= set(ks)
                vals[f'{name}/{sp}/{arm}'] = dict(sizes=ks, rmse=y, ci95=[nt_stat(D, sp, arm, k).get('ci95') for k in ks],
                                                 ci_read=[nt_stat(D, sp, arm, k).get('ci_read') for k in ks],
                                                 per_subject_rmse=[nt_stat(D, sp, arm, k).get('per_subject_rmse') for k in ks])
            ax.set_xscale('log')
            ks_all = sorted(ks_all)
            if ks_all:
                ax.set_xticks(ks_all)
                ax.set_xticklabels([str(k) for k in ks_all])
            ax.minorticks_off()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp], extra=f"never-trained subjects {', '.join(nts)}", width=52)
            if two_here:
                PC.pad_top(ax, 0.3)
                PC.panel_legend(ax, PC.two_subject_handles(label='two subjects (P03, P08): per-subject values (dots),\npooled value (bar), no CI'))
            ax.set_xlabel('training subjects')
            if j == 0:
                ax.set_ylabel('pooled RMSE, never-trained subjects (N m/kg)')
            PC.style(ax)
    PC.bottom_legend(fig, PC.arm_handles(ARMS), ncol=3)
    PC.save(fig, out, 'fig4_never_trained_curves.png', captions,
            'Learning curves restricted to the subjects no run of any size saw in training (the dataset\'s validation subjects: Camargo '
            'AB10, AB15, AB20, AB27; Dimitrov P03, P08) on the two test splits; draw-averaged squared errors, 95 % subject-bootstrap CI '
            f'({NB} resamples, seed {SB}) where the subset has more than two subjects; with two subjects (Dimitrov) the per-subject values '
            'are the dots and the pooled value the bar, no CI (two-subject rule; legend in those panels). Arms are offset horizontally and '
            'each line runs through its own (offset) points; A@B dashed in A\'s hue with an open marker. Shown alongside the full test-split '
            'curves (fig1), whose test subjects include some seen in training.', vals)


def fig_never_trained_ratios(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 3.4 * len(names)), squeeze=False)
    vals, two = {}, False
    for i, name in enumerate(names):
        D = R['datasets'][name]
        nts = PC.g(D, 'never_trained_subjects', default=[]) or []
        for j, sp in enumerate(TEST_SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'ratios', default={})
            ks_all = set()
            two_here = False
            for r_i, key in enumerate(RATIOS):
                if key not in blk:
                    continue
                ks = [int(k) for k, v in blk[key].items() if isinstance(v.get('never_trained'), dict) and 'ratio' in v['never_trained']]
                ks = sorted(ks)
                if not ks:
                    continue
                c = RATIO_COLOR[key]
                y = [blk[key][str(k)]['never_trained']['ratio'] for k in ks]
                ax.plot([k * (1.0 + 0.06 * (r_i - 1)) for k in ks], y, lw=1.4, color=c, alpha=0.9, label=key)
                for k in ks:
                    st = blk[key][str(k)]['never_trained']
                    two_here |= not st.get('ci_read', True)
                    PC.point_ci(ax, st, k * (1.0 + 0.06 * (r_i - 1)), c, horizontal=False, ms=4.5, key='ratio')
                ks_all |= set(ks)
                vals[f'{name}/{sp}/{key}'] = dict(sizes=ks, ratio=y, ci95=[blk[key][str(k)]['never_trained'].get('ci95') for k in ks],
                                                 ci_read=[blk[key][str(k)]['never_trained'].get('ci_read') for k in ks],
                                                 per_subject_ratio=[blk[key][str(k)]['never_trained'].get('per_subject_ratio') for k in ks])
            ax.axhline(1.0, color=PC.INK3, lw=1)
            ax.set_xscale('log')
            ks_all = sorted(ks_all)
            if ks_all:
                ax.set_xticks(ks_all)
                ax.set_xticklabels([str(k) for k in ks_all])
            ax.minorticks_off()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp], extra=f"never-trained subjects {', '.join(nts)}", width=52)
            if two_here:
                PC.pad_top(ax, 0.3)
                PC.panel_legend(ax, PC.two_subject_handles(label='two subjects (P03, P08): per-subject ratios (dots),\npooled ratio (bar), no CI'))
            ax.set_xlabel('training subjects')
            if j == 0:
                ax.set_ylabel('RMSE ratio')
            PC.style(ax)
    h = [plt.Line2D([], [], color=RATIO_COLOR[k], lw=2, label=k) for k in RATIOS]
    PC.bottom_legend(fig, h, ncol=3)
    PC.save(fig, out, 'fig5_never_trained_ratios.png', captions,
            'RMSE ratios B/G, D/G and B/A@B at equal training-set size on the never-trained subjects only (Camargo AB10, AB15, AB20, AB27: '
            f'paired subject bootstrap, 95 % CI, {NB} resamples, seed {SB}; Dimitrov P03, P08: two-subject rule, per-subject ratios as dots '
            'and the pooled ratio as the bar, no CI; legend in those panels). Line at 1 = no difference. B/A@B on Dimitrov exists only at '
            'k = 8 (A@B has no children). Descriptive companion of fig2.', vals)


def fig_interaction(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 3, figsize=(12, 3.4 * len(names)), squeeze=False)
    vals = {}
    for i, name in enumerate(names):
        D = R['datasets'][name]
        full = D.get('full_size')
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'interaction', default={}) or {}
            ks_all = set()
            two_here = False
            for r_i, key in enumerate(RATIOS):
                if key not in blk or not blk[key]:
                    continue
                ks = sorted(int(k) for k, v in blk[key].items() if isinstance(v, dict) and 'ratio' in v)
                if not ks:
                    continue
                c = RATIO_COLOR[key]
                y = [blk[key][str(k)]['ratio'] for k in ks]
                xs = [k * (1.0 + 0.06 * (r_i - 1)) for k in ks]
                ax.plot(xs, y, lw=1.4, color=c, alpha=0.9, label=f'I_k of {key}')
                for k, x in zip(ks, xs):
                    two_here |= not blk[key][str(k)].get('ci_read', True)
                    PC.point_ci(ax, blk[key][str(k)], x, c, horizontal=False, ms=4.5, key='ratio')
                ks_all |= set(ks)
                vals[f'{name}/{sp}/{key}'] = dict(sizes=ks, ratio=y, ci95=[blk[key][str(k)].get('ci95') for k in ks],
                                                 reading=[blk[key][str(k)].get('reading') for k in ks], full_size=full)
            ax.axhline(1.0, color=PC.INK3, lw=1)
            ax.set_xscale('log')
            ks_all = sorted(ks_all)
            if ks_all:
                ax.set_xticks(ks_all)
                ax.set_xticklabels([str(k) for k in ks_all])
            ax.minorticks_off()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp])
            if two_here:
                PC.pad_top(ax, 0.3)
                PC.panel_legend(ax, PC.two_subject_handles(label='two subjects (P03, P08): per-subject I_k (dots),\npooled I_k (bar), no CI'))
            ax.set_xlabel(f'training subjects k (full = {full})')
            if j == 0:
                ax.set_ylabel('I_k = (ratio at k) / (ratio at full)')
            PC.style(ax)
    h, l = axes[0][0].get_legend_handles_labels()
    PC.bottom_legend(fig, h, ncol=4)
    PC.save(fig, out, 'fig6_interaction.png', captions,
            'Interaction I_k = (ratio at k training subjects) / (ratio at the full training set) for B/G, D/G and B/A@B, with one shared '
            f'paired subject resample of the four squared-error sums (95 % CI, {NB} resamples, seed {SB}); a CI below 1 means the ratio is '
            'lower at k than at the full training set. Line at 1 = no difference between k and full. Camargo full = 18 '
            '(A7 seeds 0-2), Dimitrov full = 8 (Step-24 seeds 0-2); B/A@B on Dimitrov has no children and is absent. On the Dimitrov '
            'validation panel (two subjects, P03 and P08) the per-subject I_k are the dots and the pooled I_k the bar, no CI (two-subject '
            'rule; legend in that panel); the pooled I_k is a ratio of pooled ratios and can lie outside the two per-subject values.', vals)


def fig_per_draw_ratios(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 3, figsize=(12.5, 3.4 * len(names)), squeeze=False)
    vals = {}
    draw_marker = {'0': 'o', '1': 's', '2': '^'}
    for i, name in enumerate(names):
        D = R['datasets'][name]
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'ratios', default={})
            ks_all = set()
            two_here = False
            for r_i, key in enumerate(RATIOS):
                if key not in blk:
                    continue
                c = RATIO_COLOR[key]
                for k_s, v in sorted(blk[key].items(), key=lambda kv: int(kv[0])):
                    pd = v.get('per_draw') or {}
                    k = int(k_s)
                    for d, st in sorted(pd.items()):
                        if not isinstance(st, dict) or 'ratio' not in st:
                            continue
                        x = k * (1.0 + 0.09 * (r_i - 1) + 0.025 * (int(d) - 1))
                        ci = st.get('ci95') or [None, None]
                        if PC.fin(ci[0]) and PC.fin(ci[1]) and st.get('ci_read', True):
                            ax.errorbar([x], [st['ratio']], yerr=[[st['ratio'] - ci[0]], [ci[1] - st['ratio']]], fmt=draw_marker.get(d, 'o'), ms=3.8,
                                        capsize=1.5, color=c, lw=0.9, alpha=0.85)
                        else:
                            two_here = True
                            ax.plot([x], [st['ratio']], marker=draw_marker.get(d, 'o'), ms=3.8, color=c, ls='none', alpha=0.85)
                        vals[f'{name}/{sp}/{key}/{k}/draw{d}'] = dict(ratio=st['ratio'], ci95=ci, position=st.get('position'), ci_read=st.get('ci_read'))
                    ks_all.add(k)
            ax.axhline(1.0, color=PC.INK3, lw=1)
            ax.set_xscale('log')
            ks_all = sorted(ks_all)
            if ks_all:
                ax.set_xticks(ks_all)
                ax.set_xticklabels([str(k) for k in ks_all])
            ax.minorticks_off()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp])
            if two_here:
                PC.pad_top(ax, 0.3)
                PC.panel_legend(ax, [plt.Line2D([], [], color=PC.INK2, marker='o', ls='none', ms=3.8, alpha=0.85,
                                                label='two subjects (P03, P08): per-draw pooled ratio as marker, no CI')])
            ax.set_xlabel('training subjects')
            if j == 0:
                ax.set_ylabel('RMSE ratio per draw')
            PC.style(ax)
    h = [plt.Line2D([], [], color=RATIO_COLOR[k], lw=2, label=k) for k in RATIOS] + \
        [plt.Line2D([], [], color=PC.INK2, marker=m, ls='none', ms=4, label=f'draw {d} (seed {d})') for d, m in draw_marker.items()]
    PC.bottom_legend(fig, h, ncol=3)
    PC.save(fig, out, 'fig7_per_draw_ratios.png', captions,
            'RMSE ratios B/G, D/G and B/A@B of each single draw (marker = draw; seed = draw) at every training-set size with that draw\'s '
            f'own paired subject-bootstrap 95 % CI ({NB} resamples, seed {SB}); at the full-data point the three seeds. Ratios and draws '
            'offset horizontally for legibility; line at 1. Draw-consistency rule: the pooled fig2 reading (and the report table cell) gets '
            '* when the three per-draw CIs do not all point the same way as the pooled reading. B/A@B on Dimitrov exists only at k = 8 '
            '(A@B has no children). The Dimitrov validation split has two subjects (P03, P08): its per-draw ratios are drawn as markers '
            'without a CI and no CI reading is made (two-subject rule; legend in that panel). The never-trained subsets are not drawn here.', vals)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    with open(a.json) as fh:
        R = json.load(fh)
    global NB, SB
    NB, SB = f"{int(R['n_boot']):,}".replace(',', ' '), R['seed']
    os.makedirs(a.out, exist_ok=True)
    captions = {}
    fig_curves(R, a.out, captions)
    fig_ratios(R, a.out, captions)
    fig_draws(R, a.out, captions)
    fig_never_trained(R, a.out, captions)
    fig_never_trained_ratios(R, a.out, captions)
    fig_interaction(R, a.out, captions)
    fig_per_draw_ratios(R, a.out, captions)
    for v in captions.values():  # every figure has a Dimitrov 2023 row
        v['caption'] = v['caption'].rstrip() + ' ' + PC.DIM_CAVEAT
    PC.write_figures_json(a.out, captions, dict(source=os.path.abspath(a.json), source_created=R.get('created')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
