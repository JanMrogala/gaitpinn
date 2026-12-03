#!/usr/bin/env python3
"""Simple figures (one panel, at most four variables each) for the datasets chapter and the experiment summary.

Every number is read from the raw result files (json.load only); nothing is typed in.
Inputs:  reports/dataset_tables_basic/compact_used.json          (dataset landscape, modality counts)
         camargo_data/eval_a7/final/gates.json                    (Camargo B/G on ramps and stairs)
         dimitrov/results/eval_files/gates_final.json             (Dimitrov B/G on ramps and stairs)
         exp_lowdata/results/eval_files/lowdata.json              (B/G against the number of training subjects)
         exp_physinputs/results/eval_files/physin.json            (G+tau0/G and G+all/G)
         exp_transfer/results/eval_files/transfer.json            (transfer penalty per arm and direction)
Outputs: paper/figures/fig_*.pdf and .png, paper/figures/figure_numbers.json (the plotted values).
Usage:   python3 -I -B paper/scripts/simple_figures.py
"""
import json
import re
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(P, 'paper', 'figures')
os.makedirs(OUT, exist_ok=True)
# palette of the project figures (plots_dim.py); hues fixed per entity, never cycled
COL = {'camargo': '#2a78d6', 'dimitrov': '#eb6834', 'analysed': '#2a78d6', 'reserve': '#1baf7a', 'set aside': '#898781',
       'A': '#2a78d6', 'B': '#eb6834', 'D': '#eda100', 'G': '#6250d6', 'tau0': '#2a78d6', 'all': '#eb6834'}
INK, MUTED, GRID, SURF = '#0b0b0b', '#5f5e59', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True, 'legend.frameon': False})
NUM = {}


def load(rel):
    with open(os.path.join(P, rel)) as f:
        return json.load(f)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.pdf'))
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=160)
    plt.close(fig)


def ratio_points(ax, xs, rows, color, label, offset=0.0, marker='o'):
    """rows: list of (ratio, lo, hi); dot with a 95 % CI bar."""
    for x, (r, lo, hi) in zip(xs, rows):
        ax.plot([x + offset, x + offset], [lo, hi], color=color, linewidth=1.4, solid_capstyle='butt')
    ax.plot([x + offset for x in xs], [r for r, _, _ in rows], marker, color=color, markersize=6, linestyle='none', label=label,
            markeredgecolor=SURF, markeredgewidth=0.8)


# ---------------------------------------------------------------- Fig 1: dataset landscape (year, participants, use)
recs = load('reports/dataset_tables_basic/compact_used.json')['records']
fig, ax = plt.subplots(figsize=(6.0, 3.4))
for grp, lab in (('set aside', 'set aside'), ('reserve', 'kept in reserve'), ('analysed', 'analysed')):
    rr = [r for r in recs if r['_group'] == grp]
    ax.plot([r['year'] for r in rr], [r['n_participants'] for r in rr], 'o', color=COL[grp], markersize=6.5, linestyle='none',
            label=lab, markeredgecolor=SURF, markeredgewidth=0.8)
OFFS = {'camargo2021': (6, 4), 'dimitrov2023': (6, -11), 'cmx7': (-62, 8)}
for r in recs:
    if r['_group'] == 'analysed':
        ax.annotate(r['short_name'].split(' (')[0], (r['year'], r['n_participants']), xytext=OFFS.get(r['slug'], (6, 4)),
                    textcoords='offset points', fontsize=8, color=INK)
ax.set_yscale('log')
ax.set_yticks([5, 10, 20, 50, 100, 200]); ax.set_yticklabels(['5', '10', '20', '50', '100', '200'])
ax.set_xlabel('publication year'); ax.set_ylabel('participants (log scale)')
ax.legend(loc='upper left', fontsize=8)
save(fig, 'fig_landscape')
NUM['fig_landscape'] = {r['slug']: {'year': r['year'], 'n_participants': r['n_participants'], 'group': r['_group']} for r in recs}

# ---------------------------------------------------------------- Fig 2: modality counts
counts = {}
for r in recs:
    for m in r['modalities']:
        counts[m] = counts.get(m, 0) + 1
order = sorted(counts, key=lambda m: -counts[m])
names = {'mocap': 'motion capture', 'GRF': 'ground reaction force', 'EMG': 'EMG', 'IMU': 'IMU', 'EEG': 'EEG', 'fNIRS': 'fNIRS',
         'ECG': 'ECG', 'dynamometer': 'dynamometer', 'video': 'video', 'goniometer': 'goniometer', 'other': 'other', 'insoles': 'insoles'}
fig, ax = plt.subplots(figsize=(6.0, 3.0))
ax.barh([names.get(m, m) for m in order][::-1], [counts[m] for m in order][::-1], color=COL['set aside'], height=0.62)
for i, m in enumerate(order[::-1]):
    ax.text(counts[m] + 0.3, i, str(counts[m]), va='center', fontsize=8, color=INK)
ax.set_xlabel(f'number of datasets (of {len(recs)}) recording the modality')
ax.grid(axis='y', visible=False)
save(fig, 'fig_modalities')
NUM['fig_modalities'] = counts

# ---------------------------------------------------------------- Fig 3: B/G on ramps and stairs, both gait datasets
gc = load('camargo_data/eval_a7/final/gates.json'); gd = load('dimitrov/results/eval_files/gates_final.json')
cases = [('camargo', 'ramps', gc['K3']), ('camargo', 'stairs', gc['secondary']['K3_test_secondary']),
         ('dimitrov', 'ramps', gd['K3']), ('dimitrov', 'stairs', gd['secondary']['K3_test_secondary'])]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle='--')
xs = list(range(len(cases)))
for ds, lab in (('camargo', 'Camargo 2021 (22 participants)'), ('dimitrov', 'Dimitrov 2023 (10 participants, underpowered)')):
    sel = [(i, c) for i, c in enumerate(cases) if c[0] == ds]
    ratio_points(ax, [i for i, _ in sel], [(c[2]['ratio'], c[2]['ci95'][0], c[2]['ci95'][1]) for _, c in sel], COL[ds], lab)
ax.set_xticks(xs); ax.set_xticklabels([f'{c[1]}' for c in cases])
ax.set_ylabel('RMSE ratio (95 % CI)'); ax.set_title('MLP + physics layer / temporal convolutional net', fontsize=9.5)
ax.set_xlabel('test condition (models trained on level-ground trials of the same dataset)')
ax.legend(loc='lower right', fontsize=8)
save(fig, 'fig_bg_ratio')
NUM['fig_bg_ratio'] = {f'{c[0]}_{c[1]}': {'ratio': c[2]['ratio'], 'ci95': c[2]['ci95'], 'n_subjects': c[2]['n_subjects']} for c in cases}

# ---------------------------------------------------------------- Fig 4: B/G against the number of training subjects (ramps)
ld = load('exp_lowdata/results/eval_files/lowdata.json')
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle='--')
NUM['fig_lowdata'] = {}
for ds, lab in (('camargo', 'Camargo 2021'), ('dimitrov', 'Dimitrov 2023 (underpowered)')):
    rat = ld['datasets'][ds]['per_split']['test_primary']['ratios']['B/G']
    sizes = sorted(rat, key=lambda s: int(s))
    rows = [(rat[s]['ratio'], rat[s]['ci95'][0], rat[s]['ci95'][1]) for s in sizes]
    xs = [int(s) for s in sizes]
    ax.plot(xs, [r for r, _, _ in rows], color=COL[ds], linewidth=1.6)
    ratio_points(ax, xs, rows, COL[ds], lab)
    NUM['fig_lowdata'][ds] = {s: {'ratio': rat[s]['ratio'], 'ci95': rat[s]['ci95']} for s in sizes}
ax.set_xscale('log'); ax.set_xticks([1, 2, 4, 8, 9, 18]); ax.set_xticklabels(['1', '2', '4', '8', '9', '18']); ax.minorticks_off()
ax.set_xlabel('training participants (level-ground trials only)'); ax.set_ylabel('RMSE ratio on ramps (95 % CI)'); ax.set_title('MLP + physics layer / temporal convolutional net', fontsize=9.5)
ax.legend(loc='lower left', fontsize=8)
save(fig, 'fig_lowdata')

# ---------------------------------------------------------------- Fig 5: physics quantities as extra inputs of G
ph = load('exp_physinputs/results/eval_files/physin.json')


def find_pair(block, pair):
    for hyp in block.values():
        if isinstance(hyp, dict) and pair in hyp:
            return hyp[pair]
    raise KeyError(pair)


fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle='--')
labels = []; NUM['fig_physin'] = {}
k = 0
for ds, dlab in (('camargo', 'Camargo'), ('dimitrov', 'Dimitrov')):
    for split, slab in (('test_primary', 'ramps'), ('test_secondary', 'stairs')):
        hyp = ph['datasets'][ds]['per_split'][split]['hypotheses']
        for pair, off, key in (('G+tau0/G', -0.12, 'tau0'), ('G+all/G', 0.12, 'all')):
            v = find_pair(hyp, pair)
            ratio_points(ax, [k], [(v['ratio'], v['ci95'][0], v['ci95'][1])], COL[key],
                         {'tau0': 'with rigid-body moment $\\tau_0$ as extra input', 'all': 'with $\\tau_0$ and $B(q)$ as extra inputs'}[key] if k == 0 else None, offset=off)
            NUM['fig_physin'][f'{ds}_{slab}_{pair}'] = {'ratio': v['ratio'], 'ci95': v['ci95'], 'n_subjects': v['n_subjects']}
        labels.append(f'{dlab}\n{slab}'); k += 1
ax.set_xticks(range(k)); ax.set_xticklabels(labels)
ax.set_ylabel('RMSE ratio to the plain\ntemporal convolutional net (95 % CI)')
ax.legend(loc='upper right', fontsize=8)
save(fig, 'fig_physin')

# ---------------------------------------------------------------- Fig 6: cross-laboratory transfer penalty per arm
tr = load('exp_transfer/results/eval_files/transfer.json')
arms = ['A', 'B', 'D', 'G']
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.axhline(1.0, color=MUTED, linewidth=1.0, linestyle='--')
NUM['fig_transfer'] = {}
for dr, lab, off, mk in (('C2D', 'Camargo model tested on Dimitrov', -0.12, 'o'), ('D2C', 'Dimitrov model tested on Camargo', 0.12, 's')):
    pen = tr['directions'][dr]['per_split']['test_primary']['treatments']['T2']['penalty']
    rows = [(pen[a]['ratio'], pen[a]['ci95'][0], pen[a]['ci95'][1]) for a in arms]
    ratio_points(ax, list(range(len(arms))), rows, COL['camargo'] if dr == 'C2D' else COL['dimitrov'], lab, offset=off, marker=mk)
    NUM['fig_transfer'][dr] = {a: {'ratio': pen[a]['ratio'], 'ci95': pen[a]['ci95'], 'n_subjects': pen[a]['n_subjects']} for a in arms}
ax.set_xticks(range(len(arms))); ax.set_xticklabels(['MLP', 'MLP +\nphysics layer', 'MLP +\nphysics inputs', 'temporal\nconvolutional net'])
ax.set_ylabel('RMSE transferred / same-lab (95 % CI)')
ax.set_xlabel('model, ramps of the target dataset')
ax.set_ylim(0.74, ax.get_ylim()[1])  # room for the legend below the reference line
ax.legend(loc='lower left', fontsize=8)
save(fig, 'fig_transfer')

with open(os.path.join(OUT, 'figure_numbers.json'), 'w') as f:
    json.dump(NUM, f, indent=1)


def fmt(v):
    return f"{v['ratio']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"


M = {'bgCamRamps': fmt(NUM['fig_bg_ratio']['camargo_ramps']), 'bgCamStairs': fmt(NUM['fig_bg_ratio']['camargo_stairs']),
     'bgDimRamps': fmt(NUM['fig_bg_ratio']['dimitrov_ramps']), 'bgDimStairs': fmt(NUM['fig_bg_ratio']['dimitrov_stairs']),
     'lowCamOne': fmt(NUM['fig_lowdata']['camargo']['1']), 'lowCamFull': fmt(NUM['fig_lowdata']['camargo'][max(NUM['fig_lowdata']['camargo'], key=int)]),
     'physCamRampsTau': fmt(NUM['fig_physin']['camargo_ramps_G+tau0/G']), 'physCamRampsAll': fmt(NUM['fig_physin']['camargo_ramps_G+all/G']),
     'physCamStairsTau': fmt(NUM['fig_physin']['camargo_stairs_G+tau0/G']),
     'pbgCtoD': fmt(tr['primary']['per_direction']['C2D']['P_B/G']), 'pbgDtoC': fmt(tr['primary']['per_direction']['D2C']['P_B/G']),
     'nSubjCam': str(NUM['fig_bg_ratio']['camargo_ramps']['n_subjects']), 'nSubjDim': str(NUM['fig_bg_ratio']['dimitrov_ramps']['n_subjects']),
     'penDtoCD': fmt(tr['directions']['D2C']['per_split']['test_primary']['treatments']['T2']['penalty']['D']),
     'nBootGates': str(gc['n_boot'])}
# the follow-up experiments share one bootstrap size; the same-lab subject overlap comes from the transfer confound record
_ld = load('exp_lowdata/results/eval_files/lowdata.json')
_nb = {_ld['n_boot'], ph['n_boot'], tr['n_boot']}
assert len(_nb) == 1, _nb
M['nBootFollowup'] = f'{_ld["n_boot"]:,}'.replace(',', '\\,')
_m = re.search(r'(\d+) of (\d+) Camargo and (\d+) of (\d+) Dimitrov test subjects in training', tr['confounds']['d']['text'])
assert _m, tr['confounds']['d']['text']
M.update({'seenCam': f'{_m.group(1)} of {_m.group(2)}', 'seenDim': f'{_m.group(3)} of {_m.group(4)}'})
with open(os.path.join(P, 'paper', 'figure_macros.tex'), 'w') as f:
    f.write('% Generated by paper/scripts/simple_figures.py from the raw result files; used in the figure captions.\n')
    for k, v in M.items():
        f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
print(M)
print('wrote', sorted(os.listdir(OUT)))
