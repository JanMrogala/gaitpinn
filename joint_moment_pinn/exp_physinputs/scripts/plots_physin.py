#!/usr/bin/env python3
"""plots_physin.py - figures of exp_physinputs from physin.json (exp_physinputs/PRE_SPEC.md "Figures").
1 variant RMSE against base per split and dataset (dot + CI, each base's RMSE as a short reference segment over its variants); 2 ratio forest plot;
3 training curves (curve.csv) of the variants against their base runs; 4 training cost (train seconds, parameters) of the variants
against their bases.  Two-subject rule (Dimitrov validation P03 + P08): per-subject values as dots, no CI.  Writes figures.json.
Usage: python3 -I -B plots_physin.py --json exp_physinputs/results/eval_files/physin.json --out exp_physinputs/results/figures
       --runs exp_physinputs/runs [--a7 camargo_data/lumi_results_a7] [--dim-full dimitrov_data/lumi_results]
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import argparse, csv, json  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator, FixedLocator, FuncFormatter, NullLocator, NullFormatter  # noqa: E402
import plotcommon as PC  # noqa: E402
NB, SB = 'n/a', 'n/a'  # bootstrap resamples and seed, set from the evaluation JSON in main()
import evalcommon as EC  # noqa: E402

ORDER = ['A', 'A@B', 'D', 'D-tau0', 'D-Bg', 'B', 'B+all', 'G', 'G+all', 'G+tau0']
VARIANTS = ['D-tau0', 'D-Bg', 'G+all', 'G+tau0', 'B+all']
BASE_OF = {'D-tau0': 'D', 'D-Bg': 'D', 'G+all': 'G', 'G+tau0': 'G', 'B+all': 'B'}
SPLITS = ['val', 'test_primary', 'test_secondary']
VAR_LS = {'D-tau0': '--', 'D-Bg': ':', 'G+all': '--', 'G+tau0': ':', 'B+all': '--'}


def base_arm(gname):
    return BASE_OF.get(gname, gname)


def fig_rmse(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 3, figsize=(12.5, 3.6 * len(names)), squeeze=False)
    vals, two = {}, False
    for i, name in enumerate(names):
        D = R['datasets'][name]
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'rmse', default={})
            present = [gname for gname in ORDER if blk.get(gname)]
            two_here = False
            for x, gname in enumerate(present):
                r = blk[gname]
                c = PC.ARM_COLOR[base_arm(gname)]
                variant = gname in VARIANTS
                if r.get('ci_read', True):
                    ax.errorbar([x], [r['rmse']], yerr=[[r['rmse'] - r['ci95'][0]], [r['ci95'][1] - r['rmse']]], fmt='o', ms=6.5, capsize=3,
                                color=c, mfc=('white' if variant else c), mec=c, mew=1.6, lw=1.4)
                else:
                    two = two_here = True
                    ps = [v for v in (r.get('per_subject_rmse') or []) if PC.fin(v)]
                    if variant:  # variants: open per-subject dots and a white diamond on the pooled bar
                        ax.scatter([x] * len(ps), ps, s=16, facecolors='none', edgecolors=c, linewidths=1.0, alpha=0.85, zorder=3)
                    else:
                        ax.scatter([x] * len(ps), ps, s=14, color=c, alpha=0.75, zorder=3, edgecolors='none')
                    ax.plot([x], [r['rmse']], marker='_', ms=11, mew=1.8, color=c, ls='none', zorder=4)
                    if variant:
                        ax.plot([x], [r['rmse']], marker='D', ms=3.6, mfc='white', mec=c, mew=1.0, ls='none', zorder=5)
                vals[f'{name}/{sp}/{gname}'] = dict(rmse=r['rmse'], ci95=r['ci95'], n_seeds=r['n_seeds'], ci_read=r.get('ci_read', True),
                                                    per_subject_rmse=r.get('per_subject_rmse'))
            for b in ('D', 'B', 'G'):
                # each base's RMSE as a short reference segment spanning its own column and its variants' columns
                if blk.get(b) and b in present:
                    xs = [present.index(n) for n in present if base_arm(n) == b]
                    ax.hlines(blk[b]['rmse'], min(xs) - 0.35, max(xs) + 0.35, color=PC.ARM_COLOR[b], lw=0.9, ls='-', alpha=0.6, zorder=1)
            ax.set_xticks(range(len(present)))
            ax.set_xticklabels(present, rotation=35, ha='right')
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp])
            if two_here:
                PC.pad_top(ax, 0.35)
                PC.panel_legend(ax, PC.two_subject_handles(label='control: per-subject RMSE (dots),\npooled RMSE (bar), no CI')
                                + PC.two_subject_handles(hollow=True, diamond=True,
                                                         label='variant: per-subject RMSE (open dots),\npooled RMSE (bar + white diamond), no CI'))
            if j == 0:
                ax.set_ylabel('pooled RMSE (N m/kg)')
            PC.style(ax)
    h = [Line2D([], [], marker='o', color=PC.INK2, ls='none', ms=6.5, label='control (selected configuration, seeds 0-2)'),
         Line2D([], [], marker='o', color=PC.INK2, mfc='white', mew=1.6, ls='none', ms=6.5, label='variant with physics inputs (seeds 0-2)'),
         Line2D([], [], color=PC.INK2, lw=0.9, alpha=0.6, label='control RMSE of D, B, G (reference segment over its variants)')]
    PC.bottom_legend(fig, h, ncol=3)
    PC.save(fig, out, 'fig1_variant_vs_base.png', captions,
            'Pooled RMSE (N m/kg) of the controls (filled: A, A@B, D, B, G; selected configurations, seeds 0-2) and the physics-input '
            'variants (hollow, same hyperparameters as their base, seeds 0-2): D-tau0 and D-Bg = D restricted to tau0n (3 columns) or '
            'B(q) g (18 columns) of its 21 physics columns, so they have fewer inputs than D; B+all, G+all and G+tau0 = B or G with the '
            f'extra columns appended; seed-averaged squared errors, 95 % subject-bootstrap CI ({NB} resamples, seed {SB}); short horizontal '
            'segments = each control\'s (D, B, G) RMSE across its variants. Dimitrov validation has two subjects (P03, P08): per-subject '
            'values as dots (open dots for the variants) and the pooled value as a bar (with a white diamond for the variants), no CI; '
            'legend in that panel. Columns: splits; rows: datasets.', vals)


def fig_forest(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    keys = []
    for v in VARIANTS:
        keys.append(f'{v}/{BASE_OF[v]}')
        for ref in ('G', 'A@B'):
            if ref != BASE_OF[v]:
                keys.append(f'{v}/{ref}')
    fig, axes = plt.subplots(len(names), 3, figsize=(12.5, 0.32 * len(keys) * len(names) + 1.6 * len(names)), squeeze=False)
    two_any = False
    vals, two = {}, False
    for i, name in enumerate(names):
        D = R['datasets'][name]
        for j, sp in enumerate(SPLITS):
            ax = axes[i][j]
            blk = PC.g(D, 'per_split', sp, 'ratios', default={})
            ys, labels = [], []
            two_here = False
            for y, key in enumerate(keys):
                r = blk.get(key)
                labels.append(key)
                ys.append(y)
                if not r or 'ratio' not in r:
                    ax.text(1.0, y, 'n/a', va='center', ha='center', color=PC.INK3, fontsize=7)
                    continue
                c = PC.ARM_COLOR[base_arm(key.split('/')[0])]
                two_here |= not r.get('ci_read', True)
                PC.point_ci(ax, r, y, c, horizontal=True, key='ratio')
                vals[f'{name}/{sp}/{key}'] = dict(ratio=r['ratio'], ci95=r['ci95'], reading=r.get('reading'), ci_read=r.get('ci_read', True),
                                                 per_subject_ratio=r.get('per_subject_ratio'))
            ax.axvline(1.0, color=PC.INK3, lw=1)
            ax.set_yticks(ys)
            ax.set_yticklabels(labels if j == 0 else [''] * len(labels), fontsize=7.5)
            ax.invert_yaxis()
            PC.title2(ax, PC.DATASET_SHORT[name], PC.SPLIT_NAME[name][sp])
            ax.set_xlabel('RMSE ratio (variant / reference)')
            PC.style(ax, ygrid=False, xgrid=True)
            if two_here:
                two_any = True
    if two_any:  # the two-subject rule applies to the Dimitrov validation panel only; one legend below the figure
        PC.bottom_legend(fig, PC.two_subject_handles(horizontal=True, pooled='|',
                         label='two subjects (P03, P08; Dimitrov validation panel): per-subject ratios (dots), pooled ratio (bar), no CI'), ncol=1)
    else:
        fig.tight_layout()
    PC.save(fig, out, 'fig2_ratio_forest.png', captions,
            'RMSE ratios of every physics-input variant against its own base, against G and against A@B, with 95 % paired '
            f'subject-bootstrap CIs ({NB} resamples, seed {SB}); line at 1 = no difference. Dimitrov validation (two subjects): per-subject '
            'ratios as dots and the pooled ratio as a bar, no CI (legend under that panel). Columns: splits; rows: datasets. H1 = G+all/G, '
            'H2 = D-tau0/D and D-Bg/D on the two test splits (the validation column is descriptive).', vals)


def read_curve(run_dir):
    p = os.path.join(run_dir, 'curve.csv')
    if not os.path.exists(p):
        return None
    ep, val = [], []
    with open(p, newline='') as fh:
        for row in csv.DictReader(fh):
            try:
                ep.append(int(float(row['epoch'])))
                val.append(float(row['val_rmse']))
            except (KeyError, ValueError):
                return None
    return ep, val


def fig_curves(R, runs_root, controls, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    bases = ['D', 'B', 'G']
    fig, axes = plt.subplots(len(names), 3, figsize=(12.5, 3.5 * len(names)), squeeze=False)
    vals, handles = {}, []
    for i, name in enumerate(names):
        D = R['datasets'][name]
        for j, b in enumerate(bases):
            ax = axes[i][j]
            groups = [b] + [v for v in VARIANTS if BASE_OF[v] == b]
            for gname in groups:
                cost = PC.g(D, 'cost', gname, 'runs', default=[])
                for r in cost:
                    rd = os.path.join(controls[name] if gname == b else os.path.join(runs_root, name), r['run'])
                    cv = read_curve(rd)
                    if cv is None:
                        continue
                    c = PC.ARM_COLOR[b]
                    ax.plot(cv[0], cv[1], color=c, lw=1.2 if gname == b else 1.0, ls=VAR_LS.get(gname, '-'), alpha=0.9 if gname == b else 0.8)
                    vals[f'{name}/{gname}/{r["run"]}'] = dict(epoch=cv[0], val_rmse=cv[1])
            if i == 0:  # one legend for the whole figure (outside the axes): base + variants, colour by base, line style by variant
                handles += [Line2D([], [], color=PC.ARM_COLOR[b], ls=VAR_LS.get(gname, '-'), lw=1.4, label=gname) for gname in groups]
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"{PC.DATASET_SHORT[name]}: {b} and its variants")
            ax.set_xlabel('epoch')
            if j == 0:
                ax.set_ylabel('validation pooled RMSE (N m/kg)')
            PC.style(ax)
    PC.bottom_legend(fig, handles, ncol=len(handles))
    PC.save(fig, out, 'fig3_training_curves.png', captions,
            'Validation pooled RMSE per epoch (curve.csv) of the base runs (solid) and their physics-input variants (dashed, dotted), '
            'three seeds each; early stopping on the validation split (Camargo: patience 10, at most 60 epochs, batch 4096 for D and B, 1024 for G; '
            'Dimitrov: patience 30, at most 600 epochs, batch 512 for D and B, 1024 for G). Columns: base arm D, B, G; rows: datasets. The Camargo '
            'bases are the A7 runs, the Dimitrov bases the Step-24 runs; the variants were trained by the current code (bitwise identical '
            'to the previous code when the extra key is absent, i.e. extra = all for D and none for A, B and G; regression test). The '
            'Dimitrov validation curves are over two subjects (P03, P08). Integer epoch ticks.',
            vals)


def fig_cost(R, out, captions):
    names = [n for n in ('camargo', 'dimitrov') if n in R['datasets']]
    fig, axes = plt.subplots(len(names), 2, figsize=(10, 3.4 * len(names)), squeeze=False)
    vals = {}
    for i, name in enumerate(names):
        D = R['datasets'][name]
        cost = D.get('cost') or {}
        present = [g for g in ORDER if cost.get(g) and cost[g].get('runs')]
        for j, (field, ylabel) in enumerate((('train_seconds', 'training wall seconds per run'), ('n_params', 'parameters'))):
            ax = axes[i][j]
            for x, g in enumerate(present):
                c = PC.ARM_COLOR[base_arm(g)]
                runs = cost[g]['runs']
                ys = [r.get(field) for r in runs if PC.fin(r.get(field))]
                npars = sorted({str(r.get('npar')) for r in runs})
                ax.scatter([x] * len(ys), ys, s=22, color=c, alpha=0.85, zorder=3, edgecolors='none',
                           marker='o' if g not in VARIANTS else 'D')
                if field == 'train_seconds':
                    ax.annotate(f"NPAR {'/'.join(npars)}", (x, max(ys) if ys else 0), textcoords='offset points', xytext=(0, 5), ha='center',
                                fontsize=6, color=PC.INK3)
                vals[f'{name}/{g}/{field}'] = dict(values=ys, npar=npars, runs=[r.get('run') for r in runs])
            ax.set_xticks(range(len(present)))
            ax.set_xticklabels(present, rotation=35, ha='right')
            ax.set_title(f"{PC.DATASET_SHORT[name]}: {ylabel}")
            ax.set_ylabel(ylabel)
            if field == 'n_params':
                ax.set_yscale('log')
                lo, hi = ax.get_ylim()
                if lo < 1.25e5:
                    lo = 0.95e5  # show the 100k tick when the smallest model is near it
                    ax.set_ylim(lo, hi)
                ticks = [t for t in (1e5, 1.25e5, 2e5, 4e5, 6e5, 8e5, 1e6, 1.5e6, 2e6) if lo <= t <= hi]
                ax.yaxis.set_major_locator(FixedLocator(ticks))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f'{v / 1000:g}k'))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_minor_formatter(NullFormatter())
            PC.style(ax)
    h = [Line2D([], [], marker='o', color=PC.INK2, ls='none', ms=5, label='control run (selected configuration)'),
         Line2D([], [], marker='D', color=PC.INK2, ls='none', ms=5, label='variant with physics inputs')]
    PC.bottom_legend(fig, h, ncol=2)
    PC.save(fig, out, 'fig4_cost.png', captions,
            'Training cost per run (one dot per seed): wall seconds of the training loop (left; NPAR = runs sharing one GCD (the single '
            'Slurm-allocated GPU), printed above each group; wall seconds are comparable only between groups with the same NPAR; the Camargo '
            'bases carry no resource record, so their NPAR is taken from the A7 execution record, MLP chunks 3 and G chunks 1, and the NPAR-3 '
            'comparisons are approximate because those chunks shared the GCD with other model types) and parameter count (right, log scale, '
            'plain tick labels in thousands). Descriptive; no CI.', vals)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', required=True, help='fetched results_physin root (contains camargo/, dimitrov/)')
    ap.add_argument('--a7', default=os.path.join(EC.PROJECT, 'camargo_data', 'lumi_results_a7'))
    ap.add_argument('--dim-full', default=os.path.join(EC.PROJECT, 'dimitrov_data', 'lumi_results'))
    a = ap.parse_args(argv)
    with open(a.json) as fh:
        R = json.load(fh)
    global NB, SB
    NB, SB = f"{int(R['n_boot']):,}".replace(',', ' '), R['seed']
    os.makedirs(a.out, exist_ok=True)
    captions = {}
    fig_rmse(R, a.out, captions)
    fig_forest(R, a.out, captions)
    fig_curves(R, a.runs, {'camargo': a.a7, 'dimitrov': a.dim_full}, a.out, captions)
    fig_cost(R, a.out, captions)
    for v in captions.values():  # every figure has a Dimitrov 2023 row
        v['caption'] = v['caption'].rstrip() + ' ' + PC.DIM_CAVEAT
    PC.write_figures_json(a.out, captions, dict(source=os.path.abspath(a.json), source_created=R.get('created')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
