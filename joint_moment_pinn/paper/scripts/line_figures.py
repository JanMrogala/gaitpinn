#!/usr/bin/env python3
"""Line figures with dense x axes for the ramps and stairs results (plan: paper/notes/line_figures_plan.md, written before
this script ran). Descriptive and post hoc: nothing here changes a gate verdict, a ratio or a selection.

Inputs (read only; npy/npz with allow_pickle=False, json.load only):
  camargo_data/lumi_results_a7/<run>/{curve.csv,config.json,metrics.json,idx_test_*.npy,pred_test_*.npy}
  dimitrov_data/lumi_results/<run>/...            (selected configurations from the final gates files, seeds 0-2)
  camargo_data/dataset_a7/{Y.npy,frames.npz,trials.csv,meta.json}, dimitrov_data/dataset_final/...
Outputs: paper/figures/fig_train_curves, fig_boost_iters, fig_phase_pooled, fig_phase_joints, fig_err_cdf (.pdf, .png),
         paper/figures/line_numbers.json (every plotted value), paper/line_macros.tex (numbers used in captions).
Usage:   python3 -I -B paper/scripts/line_figures.py
"""
import csv
import json
import os
import sys

import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(P, 'paper', 'figures')
os.makedirs(OUT, exist_ok=True)
COL = {'A': '#2a78d6', 'B': '#eb6834', 'D': '#eda100', 'G': '#6250d6'}   # hues fixed per arm, as in simple_figures.py
NAME = {'A': 'MLP', 'B': 'MLP + physics layer', 'D': 'MLP + physics inputs', 'G': 'temporal convolutional net'}
INK, MUTED, GRID, SURF, REF = '#0b0b0b', '#5f5e59', '#e1e0d9', '#fcfcfb', '#9a9890'
JCOL = {'hip': '#1f9e89', 'knee': '#c0392b', 'ankle': '#8c6d1f'}   # joint hues, used only where joints are the series
JKEY = {'hip': 'hip_flexion_r', 'knee': 'knee_angle_r', 'ankle': 'ankle_angle_r'}
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})
ARMS = ('A', 'B', 'D', 'G')
SEEDS = (0, 1, 2)
NBIN = 50
MIN_FRAMES = 100   # a bin is drawn only when it holds at least this many usable frames (per seed)
JOINTS = ('hip', 'knee', 'ankle')
DS = {'camargo': dict(label='Camargo 2021', results='camargo_data/lumi_results_a7', dataset='camargo_data/dataset_a7',
                      gates='camargo_data/eval_a7/final/gates.json'),
      'dimitrov': dict(label='Dimitrov 2023', results='dimitrov_data/lumi_results', dataset='dimitrov_data/dataset_final',
                       gates='dimitrov/results/eval_files/gates_final.json')}
CELLS = (('ramps', 'test_primary', None), ('stair ascent', 'test_secondary', 'stairascent'),
         ('stair descent', 'test_secondary', 'stairdescent'))
NUM = {'n_bins': NBIN, 'min_frames_per_bin': MIN_FRAMES, 'arms': list(ARMS), 'seeds': list(SEEDS), 'datasets': {}}
TOL = 2e-6


def jload(rel):
    with open(os.path.join(P, rel)) as f:
        return json.load(f)


def read_curve(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] != '' else np.nan for r in rows]) for k in rows[0]}


def run_dir(ds, arm, cid, seed):
    d = os.path.join(P, DS[ds]['results'], f'{arm}_{cid}_s{seed}')
    if not os.path.isfile(os.path.join(d, 'done.txt')):
        sys.exit(f'missing run {d}')
    return d


def save(fig, name, legend_from=None, ncol=4):
    if legend_from is not None:            # one legend below the panels, so that it never covers a curve
        h, l = legend_from.get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=ncol, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- per dataset: selection, data, stance-phase bins
def load_dataset(ds):
    g = jload(DS[ds]['gates'])
    sel = {arm: g['selection'][arm]['config_id'] for arm in ARMS + ('F',)}
    droot = os.path.join(P, DS[ds]['dataset'])
    Y = np.load(os.path.join(droot, 'Y.npy'), allow_pickle=False, mmap_mode='r')
    fr = np.load(os.path.join(droot, 'frames.npz'), allow_pickle=False)
    meta = jload(os.path.join(DS[ds]['dataset'], 'meta.json'))
    with open(os.path.join(droot, 'trials.csv')) as f:
        trials = list(csv.DictReader(f))
    stance, label_id = fr['stance'], fr['label_id']
    n = stance.shape[0]
    phase_bin = np.full(n, -1, dtype=np.int8)
    stance_id = np.full(n, -1, dtype=np.int64)     # id of the complete stance run a frame belongs to
    n_runs = {'complete': 0, 'edge': 0}
    k = 0
    for t in trials:
        if t['mode'] not in ('ramp', 'stair'):
            continue
        a, m = int(t['start_row']), int(t['n_frames'])
        s = stance[a:a + m]
        if not s.any():
            continue
        d = np.diff(np.concatenate(([0], s.astype(np.int8), [0])))
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1       # inclusive ends
        for st, en in zip(starts, ends):
            if st == 0 or en == m - 1 or en == st:
                n_runs['edge'] += 1
                continue
            n_runs['complete'] += 1
            i = np.arange(st, en + 1)
            ph = (i - st) / (en - st) * 100.0
            phase_bin[a + i] = np.minimum((ph / (100.0 / NBIN)).astype(np.int8), NBIN - 1)
            stance_id[a + i] = k
            k += 1
    labels = meta['labels']
    return dict(sel=sel, Y=Y, fr=fr, labels=labels, phase_bin=phase_bin, stance_id=stance_id, n_runs=n_runs,
                label_id=label_id)


def check_run(rd, Y, metrics):
    """The recomputed pooled RMSE of the run on both test splits must equal metrics.json."""
    out = {}
    for sp in ('test_primary', 'test_secondary'):
        idx = np.load(os.path.join(rd, f'idx_{sp}.npy'), allow_pickle=False)
        pred = np.load(os.path.join(rd, f'pred_{sp}.npy'), allow_pickle=False).astype(np.float64)
        e2 = (pred - np.asarray(Y[idx], dtype=np.float64)) ** 2
        pooled = float(np.sqrt(e2.mean()))
        rec = metrics[sp]['all']['pooled']
        if abs(pooled - rec) > TOL:
            sys.exit(f'{rd} {sp}: recomputed pooled RMSE {pooled} differs from metrics.json {rec}')
        out[sp] = (idx, e2)
    return out


# ---------------------------------------------------------------- main computation
curves = {}      # (ds, arm) -> list of curve dicts per seed
fcurves = {}
phase = {}       # (ds, cell, arm) -> dict(sse (NBIN,3) seed-avg, n (NBIN,), tss (NBIN,3))
cdf = {}         # (ds, split, arm) -> sorted |e| (all joints, all seeds)
hp = {}
IDX_REF = {}
for ds in DS:
    D = load_dataset(ds)
    Y, fr = D['Y'], D['fr']
    NUM['datasets'][ds] = dict(label=DS[ds]['label'], selection=D['sel'], stance_runs_ramp_stair_trials=D['n_runs'], runs={})
    for arm in ARMS:
        cid = D['sel'][arm]
        for seed in SEEDS:
            rd = run_dir(ds, arm, cid, seed)
            cfg = jload(os.path.relpath(os.path.join(rd, 'config.json'), P))
            met = jload(os.path.relpath(os.path.join(rd, 'metrics.json'), P))
            hp.setdefault(ds, set()).add((cfg['hparams']['patience'], cfg['hparams']['max_epochs']))
            cv = read_curve(os.path.join(rd, 'curve.csv'))
            curves.setdefault((ds, arm), []).append(cv)
            NUM['datasets'][ds]['runs'][f'{arm}_{cid}_s{seed}'] = dict(
                epochs_run=int(met['epochs_run']), best_epoch=int(met['best_epoch']), stop_reason=met['stop_reason'],
                curve_epochs=int(cv['epoch'].size), train_rmse=np.sqrt(cv['train_loss']).round(6).tolist(),
                val_rmse=cv['val_rmse'].round(6).tolist())
            splits = check_run(rd, Y, met)
            for sp, (idx, e2) in splits.items():
                ref_idx = IDX_REF.setdefault((ds, sp), idx)
                if not np.array_equal(ref_idx, idx):               # one frame set per split, shared by all seeds and arms
                    sys.exit(f'{ds} {arm} seed {seed} {sp}: frame indices differ from the reference run')
                cdf.setdefault((ds, sp, arm), []).append(np.sqrt(e2).ravel())
            for cell, sp, lab in CELLS:
                idx, e2 = splits[sp]
                b = D['phase_bin'][idx]
                m = b >= 0
                if lab is not None:
                    m &= D['label_id'][idx] == D['labels'].index(lab)
                bb, ee = b[m], e2[m]
                acc = phase.setdefault((ds, cell, arm), dict(sse=np.zeros((NBIN, 3)), n=None, tss=None, stances=None))
                for j in range(3):
                    acc['sse'][:, j] += np.bincount(bb, weights=ee[:, j], minlength=NBIN) / len(SEEDS)
                if acc['n'] is None:
                    acc['n'] = np.bincount(bb, minlength=NBIN).astype(np.int64)
                    y = np.asarray(Y[idx[m]], dtype=np.float64)
                    acc['tss'] = np.stack([np.bincount(bb, weights=y[:, j] ** 2, minlength=NBIN) for j in range(3)], axis=1)
                    acc['stances'] = int(np.unique(D['stance_id'][idx[m]]).size)
                    acc['n_frames_split'] = int(idx.size)
                    acc['n_frames_cell'] = int(m.sum())
    # gradient boosting F: per-iteration curve (per-joint cells are empty after that joint's last fitted iteration)
    cid = D['sel']['F']
    for seed in SEEDS:
        rd = run_dir(ds, 'F', cid, seed)
        cv = read_curve(os.path.join(rd, 'curve.csv'))
        met = jload(os.path.relpath(os.path.join(rd, 'metrics.json'), P))
        fcurves.setdefault(ds, []).append(cv)
        NUM['datasets'][ds]['runs'][f'F_{cid}_s{seed}'] = dict(
            iterations=int(cv['epoch'].size), n_iter=met['hgb']['n_iter'], best_iter=met['hgb']['best_iter'],
            stop_reason=met['hgb']['stop_reason'], val_rmse_pooled=cv['val_rmse'].round(6).tolist(),
            **{f'val_rmse_{j}': np.sqrt(cv['val_mse_' + JKEY[j]]).round(6).tolist() for j in JOINTS})
    NUM['datasets'][ds]['patience_max_epochs'] = sorted(hp[ds])
    fc = fcurves[ds]
    same = all(cv['epoch'].size == fc[0]['epoch'].size and
               np.array_equal(cv['val_rmse'], fc[0]['val_rmse']) and
               all(np.array_equal(cv['val_mse_' + JKEY[j]], fc[0]['val_mse_' + JKEY[j]], equal_nan=True) for j in JOINTS)
               for cv in fc[1:])
    NUM['datasets'][ds]['F_seeds_identical_curves'] = bool(same)
for key in cdf:
    cdf[key] = np.sort(np.concatenate(cdf[key]))

# ---------------------------------------------------------------- macros
M = {'nBins': str(NBIN), 'binWidth': f'{100 / NBIN:g}', 'minFrames': str(MIN_FRAMES)}
for ds, tag in (('camargo', 'Cam'), ('dimitrov', 'Dim')):
    pm = NUM['datasets'][ds]['patience_max_epochs']
    assert len(pm) == 1, (ds, pm)
    M['pat' + tag], M['maxEp' + tag] = str(pm[0][0]), str(pm[0][1])
    M['fSeedsIdentical' + tag] = 'yes' if NUM['datasets'][ds]['F_seeds_identical_curves'] else 'no'
    nn = [v for k, v in NUM['datasets'][ds]['runs'].items() if not k.startswith('F_')]
    ep, be = [v['epochs_run'] for v in nn], [v['best_epoch'] for v in nn]
    M['epMin' + tag], M['epMax' + tag] = str(min(ep)), str(max(ep))
    M['bestEpMin' + tag], M['bestEpMax' + tag] = str(min(be)), str(max(be))
    assert all(v['stop_reason'] == 'early_stopping' for v in nn), ds
    fr_ = [v for k, v in NUM['datasets'][ds]['runs'].items() if k.startswith('F_')]
    it = [v['n_iter'][JKEY[j]] for v in fr_ for j in JOINTS]
    bi = [v['best_iter'][JKEY[j]] for v in fr_ for j in JOINTS]
    M['itMin' + tag], M['itMax' + tag] = str(min(it)), str(max(it))
    M['bestItMin' + tag], M['bestItMax' + tag] = str(min(bi)), str(max(bi))
    assert all(r == 'early_stopping' for v in fr_ for r in v['stop_reason'].values()), ds
    for cell, ctag in (('ramps', 'Ramps'), ('stair ascent', 'StairAsc'), ('stair descent', 'StairDesc')):
        acc = phase[(ds, cell, 'B')]
        M[f'nStances{tag}{ctag}'] = f'{acc["stances"]:,}'.replace(',', '\\,')
        M[f'nFrames{tag}{ctag}'] = f'{acc["n_frames_cell"]:,}'.replace(',', '\\,')
        ok = np.flatnonzero(acc['n'] >= MIN_FRAMES)
        assert np.array_equal(ok, np.arange(ok[0], ok[-1] + 1)), (ds, cell)     # drawn bins are contiguous
        M[f'phaseLo{tag}{ctag}'] = f'{ok[0] * 100 / NBIN:g}'
        M[f'phaseHi{tag}{ctag}'] = f'{(ok[-1] + 1) * 100 / NBIN:g}'
    M[f'nStances{tag}Stairs'] = f'{phase[(ds, "stair ascent", "B")]["stances"] + phase[(ds, "stair descent", "B")]["stances"]:,}'.replace(',', '\\,')
    M[f'stanceEdgeRampStair{tag}'] = str(NUM['datasets'][ds]['stance_runs_ramp_stair_trials']['edge'])
    M[f'stanceCompleteRampStair{tag}'] = f'{NUM["datasets"][ds]["stance_runs_ramp_stair_trials"]["complete"]:,}'.replace(',', '\\,')

for ds, tag in (('camargo', 'Cam'), ('dimitrov', 'Dim')):
    for sp, ctag in (('test_primary', 'Ramps'), ('test_secondary', 'Stairs')):
        for arm in ARMS:
            e = cdf[(ds, sp, arm)]
            M[f'med{tag}{ctag}{arm}'] = f'{np.median(e):.3f}'
            M[f'qNinety{tag}{ctag}{arm}'] = f'{np.quantile(e, 0.9):.3f}'

# ---------------------------------------------------------------- Fig 1: training and validation RMSE per epoch
fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.2), sharex='col')
NUM['fig_train_curves'] = {}
for c, ds in enumerate(DS):
    for r, (col, ylab) in enumerate((('train_loss', 'training RMSE (N m/kg)'), ('val_rmse', 'validation RMSE (N m/kg)'))):
        ax = axes[r, c]
        for arm in ARMS:
            cvs = curves[(ds, arm)]
            L = max(cv['epoch'].size for cv in cvs)
            vals = np.full((len(cvs), L), np.nan)
            for i, cv in enumerate(cvs):
                v = cv[col]
                vals[i, :v.size] = np.sqrt(v) if col == 'train_loss' else v
            mean, lo, hi = np.nanmean(vals, 0), np.nanmin(vals, 0), np.nanmax(vals, 0)
            x = np.arange(1, L + 1)
            ax.fill_between(x, lo, hi, color=COL[arm], alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=COL[arm], linewidth=1.6, label=NAME[arm])
            NUM['fig_train_curves'][f'{ds}_{col}_{arm}'] = dict(epoch=x.tolist(), mean=np.round(mean, 6).tolist(),
                                                               min=np.round(lo, 6).tolist(), max=np.round(hi, 6).tolist())
        ax.set_ylabel(ylab)
        if r == 0:
            ax.set_title(DS[ds]['label'], fontsize=9.5)
            ax.set_yscale('log')
            lo, hi = ax.get_ylim()
            cand = [0.01, 0.015, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0]
            ticks = [t for t in cand if lo <= t <= hi]
            if len(ticks) > 7:
                ticks = [t for t in ticks if t not in (0.015, 0.07, 0.15, 0.7)]
            ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        if r == 1:
            ax.set_xlabel('epoch')
        ax.set_xlim(left=1)
axes[0, 0].legend(fontsize=7.5, loc='upper right')
save(fig, 'fig_train_curves')

# ---------------------------------------------------------------- Fig 2: F per boosting iteration
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
NUM['fig_boost_iters'] = {}
for c, ds in enumerate(DS):
    ax = axes[c]
    for i, cv in enumerate(fcurves[ds]):
        x = cv['epoch']
        for j in JOINTS:
            v = np.sqrt(cv['val_mse_' + JKEY[j]])
            ax.plot(x, v, color=JCOL[j], linewidth=1.0, alpha=0.9, label=f'{j}, one line per seed' if i == 0 else None)
        ax.plot(x, cv['val_rmse'], color=INK, linewidth=1.0, alpha=0.8, linestyle='--',
                label='pooled, one line per seed' if i == 0 else None)
        NUM['fig_boost_iters'][f'{ds}_seed{SEEDS[i]}'] = dict(iteration=x.astype(int).tolist(),
                                                              **{j: np.round(np.sqrt(cv['val_mse_' + JKEY[j]]), 6).tolist() for j in JOINTS},
                                                              pooled=np.round(cv['val_rmse'], 6).tolist())
    ax.set_title(f'{DS[ds]["label"]}: gradient boosting', fontsize=9.5)
    ax.set_xlabel('boosting iteration'); ax.set_ylabel('validation RMSE (N m/kg)'); ax.set_xlim(left=0)
axes[0].legend(fontsize=7)
save(fig, 'fig_boost_iters')

# ---------------------------------------------------------------- Fig 3: pooled RMSE against the stance phase
xb = (np.arange(NBIN) + 0.5) * (100.0 / NBIN)
fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.6), sharex=True)
NUM['fig_phase_pooled'] = {'x_percent_stance': xb.tolist()}
for r, ds in enumerate(DS):
    for c, (cell, sp, lab) in enumerate(CELLS):
        ax = axes[r, c]
        for arm in ARMS:
            acc = phase[(ds, cell, arm)]
            ok = acc['n'] >= MIN_FRAMES
            rm = np.full(NBIN, np.nan)
            rm[ok] = np.sqrt(acc['sse'][ok].sum(1) / (3 * acc['n'][ok]))
            ax.plot(xb, rm, color=COL[arm], linewidth=1.5, label=NAME[arm])
            NUM['fig_phase_pooled'][f'{ds}_{cell}_{arm}'] = dict(rmse=np.round(rm, 6).tolist(), n_per_bin=acc['n'].tolist(),
                                                               stances=acc['stances'], n_frames_cell=acc['n_frames_cell'])
        ax.set_title(f'{DS[ds]["label"]}, {cell}', fontsize=9)
        if r == 1:
            ax.set_xlabel('stance phase (%)')
        if c == 0:
            ax.set_ylabel('pooled RMSE (N m/kg)')
        ax.set_xlim(0, 100); ax.set_ylim(0, None)
save(fig, 'fig_phase_pooled', legend_from=axes[0, 0])

# ---------------------------------------------------------------- Fig 4: per-joint RMSE, Camargo ramps and stairs, B and G
fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.4), sharex=True)
NUM['fig_phase_joints'] = {'x_percent_stance': xb.tolist()}
for r, (row, cells) in enumerate((('ramps', ('ramps',)), ('stairs', ('stair ascent', 'stair descent')))):
    for j, joint in enumerate(JOINTS):
        ax = axes[r, j]
        n = sum(phase[('camargo', c, 'B')]['n'] for c in cells)
        assert (n >= MIN_FRAMES).all()
        tss = sum(phase[('camargo', c, 'B')]['tss'][:, j] for c in cells)
        ref = np.sqrt(tss / n)
        ax.plot(xb, ref, color=REF, linewidth=1.2, linestyle='--', label='RMS of the target')
        NUM['fig_phase_joints'][f'camargo_{row}_{joint}_target_rms'] = np.round(ref, 6).tolist()
        for arm in ('B', 'G'):
            sse = sum(phase[('camargo', c, arm)]['sse'][:, j] for c in cells)
            rm = np.sqrt(sse / n)
            ax.plot(xb, rm, color=COL[arm], linewidth=1.5, label=NAME[arm])
            NUM['fig_phase_joints'][f'camargo_{row}_{joint}_{arm}'] = np.round(rm, 6).tolist()
        ax.set_title(f'Camargo {row}, {joint}', fontsize=9)
        if r == 1:
            ax.set_xlabel('stance phase (%)')
        if j == 0:
            ax.set_ylabel('RMSE (N m/kg)')
        ax.set_xlim(0, 100); ax.set_ylim(0, None)
save(fig, 'fig_phase_joints', legend_from=axes[0, 0], ncol=3)

# ---------------------------------------------------------------- Fig 5: cumulative distribution of the absolute error
fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.0))
NUM['fig_err_cdf'] = {}
for r, ds in enumerate(DS):
    for c, (sp, cell) in enumerate((('test_primary', 'ramps'), ('test_secondary', 'stairs'))):
        ax = axes[r, c]
        xmax = float(np.ceil(np.quantile(cdf[(ds, sp, 'G')], 0.99) * 10) / 10)
        xs = np.linspace(0, xmax, 301)
        for arm in ARMS:
            e = cdf[(ds, sp, arm)]
            F = np.searchsorted(e, xs, side='right') / e.size
            ax.plot(xs, F, color=COL[arm], linewidth=1.5, label=NAME[arm])
            NUM['fig_err_cdf'][f'{ds}_{cell}_{arm}'] = dict(x=np.round(xs, 6).tolist(), cdf=np.round(F, 6).tolist(),
                                                          n_values=int(e.size), median=float(np.median(e)),
                                                          q90=float(np.quantile(e, 0.9)))
        ax.set_title(f'{DS[ds]["label"]}, {cell}', fontsize=9)
        ax.set_xlim(0, xmax); ax.set_ylim(0, 1)
        if r == 1:
            ax.set_xlabel('absolute error (N m/kg)')
        if c == 0:
            ax.set_ylabel('fraction of joint-frames below')
save(fig, 'fig_err_cdf', legend_from=axes[0, 0])


# ---------------------------------------------------------------- macros for the claims in the text (computed, not read off)
CT = {'ramps': 'Ramps', 'stair ascent': 'StairAsc', 'stair descent': 'StairDesc'}
for ds, tag in (('camargo', 'Cam'), ('dimitrov', 'Dim')):
    # seed-mean validation curves; 'common' epochs are those reached by every seed of every arm
    nn = {k: v for k, v in NUM['datasets'][ds]['runs'].items() if not k.startswith('F_')}
    Lc = min(v['epochs_run'] for v in nn.values())
    means, bands = {}, {}
    for arm in ARMS:
        cvs = curves[(ds, arm)]
        La = min(cv['epoch'].size for cv in cvs)
        vals = np.stack([cv['val_rmse'][:La] for cv in cvs])
        means[arm], bands[arm] = vals.mean(0), vals.max(0) - vals.min(0)
        M[f'valMeanFirst{tag}{arm}'] = f'{means[arm][0]:.3f}'
        M[f'valMeanCommon{tag}{arm}'] = f'{means[arm][La - 1]:.3f}'     # at the last epoch reached by all three seeds of the arm
        M[f'lastCommonEp{tag}{arm}'] = str(La)
    below = all((means['G'][:Lc] < means[a][:Lc]).all() for a in ('A', 'B', 'D'))
    M[f'gBelowAll{tag}'] = 'yes' if below else 'no'
    M[f'nCommonEp{tag}'] = str(Lc)
    stack = np.stack([means[a][:Lc] for a in ARMS])
    spread = stack.max(0) - stack.min(0)
    M[f'gBandWider{tag}'] = str(int((bands['G'][:Lc] > spread).sum()))
    M[f'lowestArmChanges{tag}'] = str(int((np.diff(stack.argmin(0)) != 0).sum()))
    M[f'nEpochSteps{tag}'] = str(Lc - 1)
    PEAKDEV = []
    for cell in CT:
        ok = phase[(ds, cell, 'B')]['n'] >= MIN_FRAMES
        R = {arm: np.sqrt(phase[(ds, cell, arm)]['sse'][ok].sum(1) / (3 * phase[(ds, cell, arm)]['n'][ok])) for arm in ARMS}
        stack = np.stack([R[a] for a in ARMS])
        lowest, highest = stack.argmin(0), stack.argmax(0)
        M[f'nDrawn{tag}{CT[cell]}'] = str(int(ok.sum()))
        for i, arm in enumerate(ARMS):
            M[f'lowestBins{tag}{CT[cell]}{arm}'] = str(int((lowest == i).sum()))
            M[f'highestBins{tag}{CT[cell]}{arm}'] = str(int((highest == i).sum()))
        xs = xb[ok]
        mean_r = stack.mean(0)
        early, late = xs < 50, xs >= 50
        me, ml = mean_r[early].argmax(), mean_r[late].argmax()
        assert 0 < me < early.sum() - 1, (ds, cell, 'mean early peak at the edge')   # caption calls it a peak
        M[f'peakEarly{tag}{CT[cell]}'] = f'{xs[early][me]:g}'
        M[f'peakLate{tag}{CT[cell]}'] = f'{xs[late][ml]:g}'
        for arm in ARMS:
            ie, il = R[arm][early].argmax(), R[arm][late].argmax()
            if ds == 'camargo' and not (cell == 'ramps' and arm == 'D'):
                PEAKDEV.append(max(abs(int(ie) - int(me)), abs(int(il) - int(ml))))
            M[f'peakEarly{tag}{CT[cell]}{arm}'] = f'{xs[early][ie]:g}'
            M[f'peakLate{tag}{CT[cell]}{arm}'] = f'{xs[late][il]:g}'
            interior_e = 0 < ie < early.sum() - 1
            interior_l = 0 < il < late.sum() - 1
            if ds == 'camargo' or cell == 'ramps':      # caption: two interior peaks on every Camargo panel and on Dimitrov ramps
                assert interior_e and interior_l, (ds, cell, arm, ie, il)
            if ds == 'dimitrov' and cell == 'stair descent' and arm != 'G':   # caption: A, B, D highest in the last two drawn bins
                assert R[arm].argmax() >= R[arm].size - 2, (arm, R[arm].argmax())
            if ds == 'dimitrov' and cell == 'stair ascent':                   # caption: after the early peak the error stays below it
                assert R[arm][late].max() < R[arm][early].max(), arm
        NUM.setdefault('claims', {})[f'{ds}_{cell}'] = dict(lowest_arm_per_bin=[ARMS[i] for i in lowest], x=xs.tolist())
    if ds == 'camargo':
        M['armPeakDevMaxCam'] = str(max(PEAKDEV))      # bins; over all Camargo cells and arms except D on ramps
for row, cells, rtag in (('ramps', ('ramps',), 'Ramps'), ('stairs', ('stair ascent', 'stair descent'), 'Stairs')):
    n = sum(phase[('camargo', c, 'B')]['n'] for c in cells)
    for j, joint in enumerate(JOINTS):
        tss = sum(phase[('camargo', c, 'B')]['tss'][:, j] for c in cells)
        ref = np.sqrt(tss / n)
        k = int(ref.argmax())
        M[f'tgtPeak{rtag}{joint}'] = f'{ref[k]:.2f}'
        M[f'tgtPeakAt{rtag}{joint}'] = f'{xb[k]:g}'
        rj = {}
        for arm in ('B', 'G'):
            sse = sum(phase[('camargo', c, arm)]['sse'][:, j] for c in cells)
            rj[arm] = np.sqrt(sse / n)
            M[f'rmseAtPeak{rtag}{joint}{arm}'] = f'{rj[arm][k]:.2f}'
        M[f'bBelowG{rtag}{joint}'] = str(int((rj['B'] < rj['G']).sum()))
for ds, tag in (('camargo', 'Cam'), ('dimitrov', 'Dim')):
    for arm in ARMS:
        cid = NUM['datasets'][ds]['selection'][arm]
        M[f'bestEps{tag}{arm}'] = ', '.join(str(NUM['datasets'][ds]['runs'][f'{arm}_{cid}_s{sd}']['best_epoch']) for sd in SEEDS)

# ---------------------------------------------------------------- outputs
with open(os.path.join(OUT, 'line_numbers.json'), 'w') as f:
    json.dump(NUM, f, indent=1)
with open(os.path.join(P, 'paper', 'line_macros.tex'), 'w') as f:
    f.write('% generated by paper/scripts/line_figures.py; do not edit\n')
    for k, v in M.items():
        f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print('runs checked:', sum(len(v['runs']) for v in NUM['datasets'].values()))
for ds in DS:
    print(ds, 'stance runs (ramp+stair trials)', NUM['datasets'][ds]['stance_runs_ramp_stair_trials'], 'patience/max_epochs', NUM['datasets'][ds]['patience_max_epochs'])
    for cell, _, _ in CELLS:
        a = phase[(ds, cell, 'B')]
        print(f'  {cell}: frames {a["n_frames_cell"]} of {a["n_frames_split"]}, stances {a["stances"]}, min/max per bin {a["n"].min()}/{a["n"].max()}')
print('macros', M)
