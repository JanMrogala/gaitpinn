#!/usr/bin/env python3
"""make_tables.py - absolute and per-joint RMSE tables for the PINN chapter (revision request of the professor).

Reads ONLY the frozen evaluation files listed in SRC (no prediction file is opened, nothing is re-evaluated) and writes
tables.json, TABLES.md and tables_abs_rmse.tex next to this script. Run from anywhere as
    python3 -I -B exp_revision/tables/make_tables.py

Derived numbers (each marked "derived" in the outputs) are arithmetic on numbers stored in those files:
  * three-seed per-joint RMSE of the first Camargo experiment and of Dimitrov = sqrt(mean over seeds of the per-seed
    joint MSE) from runs.csv / runs_final.csv; valid because every seed is scored on the same frames (the evaluator
    pools seeds the same way; the pooled value is asserted equal to gates.json to 1e-9 and every joint value is
    asserted equal to the 4-decimal tables of summary.md);
  * point estimates on subject subsets (seen in training / never seen) = sqrt(sum_s n_s MSE_s / sum_s n_s) from the
    per-subject MSE lists stored with the ratios; no confidence interval is computed for them.
Every printed number is formatted from the files at print time; no number is typed by hand. Status labels follow the
PRE_SPEC files (camargo/PRE_SPEC.md A1-A3, A7, A10, A11, A12; dimitrov/PRE_SPEC.md); they are text, not numbers.
"""
import csv
import json
import math
import os
import re
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT_JSON = os.path.join(HERE, 'tables.json')
OUT_MD = os.path.join(HERE, 'TABLES.md')
OUT_TEX = os.path.join(HERE, 'tables_abs_rmse.tex')


def P(*parts):
    return os.path.join(ROOT, *parts)


SRC = {
    'exp1_gates': P('camargo_data', 'eval', 'final', 'gates.json'),
    'exp1_runs': P('camargo_data', 'eval', 'final', 'runs.csv'),
    'exp1_summary': P('camargo_data', 'eval', 'final', 'summary.md'),
    'a7_gates': P('camargo_data', 'eval_a7', 'final', 'gates.json'),
    'a7_joint': P('camargo_data', 'eval_a7', 'final', 'a7', 'appendix_per_joint.csv'),
    'a7_ratios': P('camargo_data', 'eval_a7', 'final', 'a7', 'ratios.csv'),
    'a10_rmse': P('camargo_data', 'eval_a10', 'final', 'rmse.csv'),
    'a10_ratios': P('camargo_data', 'eval_a10', 'final', 'ratios.json'),
    'dim_gates': P('dimitrov', 'results', 'eval_files', 'gates_final.json'),
    'dim_runs': P('dimitrov', 'results', 'eval_files', 'runs_final.csv'),
    'dim_summary': P('dimitrov', 'results', 'eval_files', 'summary_final.md'),
    'lowdata': P('exp_lowdata', 'results', 'eval_files', 'lowdata.json'),
    'physin': P('exp_physinputs', 'results', 'eval_files', 'physin.json'),
    'transfer': P('exp_transfer', 'results', 'eval_files', 'transfer.json'),
    'pde': P('exp_pde_pinn', 'results', 'eval_files', 'results_pde.json'),
    'chapter': P('paper', 'pinn_chapter', 'PINN_experiments.tex'),
}

JOINTS = ('hip', 'knee', 'ankle')
JCOL = {'hip': 'hip_flexion_r', 'knee': 'knee_angle_r', 'ankle': 'ankle_angle_r'}
CAM_NEVER = ('AB10', 'AB15', 'AB20', 'AB27')   # Camargo validation subjects (never in any training set)
DIM_NEVER = ('P03', 'P08')                     # Dimitrov validation subjects

NAME = {  # plain model names (chapter wording)
    'A': 'MLP',
    'A@B': 'MLP, matched size',
    'B': 'MLP + physics layer',
    'C': 'MLP + soft physics loss',
    'D': 'MLP + physics inputs',
    'E': 'kernel ridge',
    'F': 'gradient boosting',
    'G': 'temporal convolutional net',
    'H': 'kernel ridge + physics layer',
    'G+tau0': 'temporal convolutional net + tau0 input',
    'G+all': 'temporal convolutional net + tau0, B(q) inputs',
    'W6': 'MLP + physics layer, force balance enforced',
    'K': 'MLP + physics layer, fitted partial balance',
    'K (LOSO)': 'MLP + physics layer, fitted partial balance (leave-one-subject-out fit)',
    'Q': 'temporal convolutional net + PDE residual loss',
}
NAME_NOTE = {
    'A@B': "the MLP trained at the hidden width, depth and learning rate selected for MLP + physics layer (K4 reference)",
    'C': 'not in the chapter',
    'H': 'not in the chapter',
    'K': 'diagonal blend of the predicted and the balance wrench, fitted on the validation subjects (A10)',
    'W6': 'whole-body force balance enforced on the predicted wrench at inference, single-support frames (A10)',
    'Q': 'not in the chapter (Step 33, exp_pde_pinn)',
}

STATUS_PRE = 'pre-specified'
STATUS_EXP = 'exploratory'

CHECKS = []      # (description, max abs difference or True)
MISSING = []     # numbers that could not be found in the frozen files


def check(desc, ok, detail=''):
    CHECKS.append({'check': desc, 'ok': bool(ok), 'detail': detail})
    if not ok:
        raise SystemExit(f'CHECK FAILED: {desc} {detail}')


def rd_json(p):
    with open(p) as f:
        return json.load(f)


def rd_csv(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def rec(pooled, hip, knee, ankle, n_frames=None, n_subjects=None, source='', derived=False, note=None):
    return {'pooled': pooled, 'hip': hip, 'knee': knee, 'ankle': ankle, 'n_frames': n_frames,
            'n_subjects': n_subjects, 'source': source, 'derived': derived, 'note': note}


def reading(lo, hi):
    if hi < 1:
        return 'lower (95 % CI below 1)'
    if lo > 1:
        return 'higher (95 % CI above 1)'
    return 'no detectable difference (95 % CI includes 1)'


def rel(path):
    return os.path.relpath(path, ROOT)


# ----------------------------------------------------------------------------------------------------------------
# 1. First Camargo experiment (A1-A6, in distribution) and Dimitrov: same evaluator (gates.json + runs.csv)
# ----------------------------------------------------------------------------------------------------------------
def summary_joint_tables(path):
    """4-decimal per-joint tables of summary.md: {(split, model): (hip, knee, ankle, pooled)} for subset 'all'."""
    out, split = {}, None
    with open(path) as f:
        for line in f:
            m = re.match(r'## (val|test_primary|test_secondary): RMSE per joint', line)
            if m:
                split = m.group(1)
                continue
            if line.startswith('## '):
                split = None
            if split and line.startswith('| ') and '| all |' in line:
                cells = [c.strip() for c in line.strip().strip('|').split('|')]
                out[(split, cells[0])] = tuple(float(c) for c in cells[3:7])
    return out


def gates_models(gates_path, runs_path, summary_path, tag):
    g = rd_json(gates_path)
    runs = {r['run_name']: r for r in rd_csv(runs_path)}
    summ = summary_joint_tables(summary_path)
    subjects = g['dataset']['subjects']
    nval = len(g['K2']['val_subjects_present'])
    out = {}
    for mk, mv in g['models'].items():
        if mk == 'oracle':
            continue
        rows = [runs[r] for r in mv['runs']]
        for r in rows:
            check(f'{tag}: run {r["run_name"]} status ok', r['status'] == 'ok', r['status'])
        out[mk] = {}
        for split in ('val', 'test_primary', 'test_secondary'):
            v = {}
            for j, col in (('pooled', 'all_pooled'), ('hip', 'all_hip'), ('knee', 'all_knee'), ('ankle', 'all_ankle')):
                xs = [float(r[f'{split}_{col}']) for r in rows]
                v[j] = math.sqrt(sum(x * x for x in xs) / len(xs))
            ref = mv['rmse'][split]['all']
            check(f'{tag} {mk} {split}: seed-pooled RMSE from runs.csv equals gates.json', close(v['pooled'], ref),
                  f'{v["pooled"]!r} vs {ref!r}')
            key = (split, f"A@{mv['config_id']}" if mk == 'A@B' else mk)
            if key in summ:
                h, k, a, p = summ[key]
                d = max(abs(round(v['hip'], 4) - h), abs(round(v['knee'], 4) - k), abs(round(v['ankle'], 4) - a),
                        abs(round(v['pooled'], 4) - p))
                check(f'{tag} {mk} {split}: per-joint values agree with summary.md (4 decimals)', d < 1.5e-4,
                      f'max abs diff of the 4-decimal roundings {d:.1e}')
            else:
                check(f'{tag} {mk} {split}: model present in summary.md per-joint table', False, str(key))
            out[mk][split] = rec(v['pooled'], v['hip'], v['knee'], v['ankle'],
                                 n_frames=g['dataset']['usable_frames'][split],
                                 n_subjects=nval if split == 'val' else len(subjects),
                                 source=f'{rel(gates_path)} (pooled); {rel(runs_path)} (per joint, derived: '
                                        f'sqrt of the seed-mean joint MSE)', derived=True)
    return g, out


# ----------------------------------------------------------------------------------------------------------------
# 2. A7 (level walking -> ramps, stairs): appendix_per_joint.csv + gates.json + ratios.csv
# ----------------------------------------------------------------------------------------------------------------
def a7_models():
    g = rd_json(SRC['a7_gates'])
    ab_label = f"A@{g['models']['A@B']['config_id']}"
    rows = rd_csv(SRC['a7_joint'])
    out = {'all': {}, 'val': {}}
    series_split = {'ramp': 'test_primary', 'stair': 'test_secondary', 'validation': 'val'}
    for r in rows:
        if r['series'] not in series_split:
            continue
        if r['series'] != 'validation' and not (r['condition'] == 'all' and r['direction'] == 'both'):
            continue
        mk = 'A@B' if r['model_label'] == ab_label else r['model_label']
        if mk == 'oracle':
            continue
        split = series_split[r['series']]
        grp = r['subject_group']
        key = (mk, split)
        assert key not in out[grp], (grp, key)
        out[grp][key] = rec(float(r['rmse_pooled']), float(r['rmse_hip']), float(r['rmse_knee']),
                            float(r['rmse_ankle']), n_frames=int(r['n_frames']), n_subjects=int(r['n_subjects']),
                            source=rel(SRC['a7_joint']))
    for (mk, split), v in out['all'].items():
        ref = g['models'][mk]['rmse'][split]['all']
        check(f'A7 {mk} {split}: appendix_per_joint pooled equals gates.json', close(v['pooled'], ref),
              f'{v["pooled"]!r} vs {ref!r}')
    ratios = {}
    for r in rd_csv(SRC['a7_ratios']):
        if r['condition'] != 'all' or r['direction'] != 'both':
            continue
        comp = r['comparison'].replace(f' / {ab_label}', ' / A@B')
        ratios[(comp, r['subject_group'], r['series'])] = r
    return g, out, ratios


# ----------------------------------------------------------------------------------------------------------------
# 3. A10 (force balance at inference): rmse.csv + ratios.json
# ----------------------------------------------------------------------------------------------------------------
def a10_load():
    rows = rd_csv(SRC['a10_rmse'])
    tab = {}
    for r in rows:
        if r['subset'] != 'all':
            continue
        tab[(r['variant'], r['split'], r['group'], r['joint'])] = r
    rj = rd_json(SRC['a10_ratios'])
    ent = {e['id']: e for e in rj['entries']}
    return tab, ent, rj


A10_GROUP = {('test_primary', 'all'): 'all:ramp|all|both', ('test_secondary', 'all'): 'all:stair|all|both',
             ('val', 'val'): 'val:validation|all|none', ('test_primary', 'val'): 'val:ramp|all|both',
             ('test_secondary', 'val'): 'val:stair|all|both'}


def a10_rec(tab, variant, split, grp='all'):
    group = A10_GROUP[(split, 'val' if split == 'val' else grp)]
    vals = {}
    n = ns = None
    for j in ('pooled', 'hip', 'knee', 'ankle'):
        r = tab[(variant, split, group, j)]
        vals[j] = float(r['rmse'])
        n, ns = int(r['n_frames']), int(r['n_subjects'])
    return rec(vals['pooled'], vals['hip'], vals['knee'], vals['ankle'], n_frames=n, n_subjects=ns,
               source=rel(SRC['a10_rmse']),
               note=('in-sample: K is fitted on these validation frames' if (variant == 'K' and split == 'val') else None))


# ----------------------------------------------------------------------------------------------------------------
# helpers for json experiments (lowdata, physin, transfer, pde)
# ----------------------------------------------------------------------------------------------------------------
def jrec(d, source, note=None):
    pj = d['per_joint_rmse']
    return rec(d['rmse'], pj[0], pj[1], pj[2], n_frames=d.get('n_frames'), n_subjects=d.get('n_subjects'),
               source=source, note=note)


def subset_point(r, subjects, chosen):
    """Point estimate of the ratio and the two pooled RMSEs over a subject subset, from per-subject MSE lists."""
    idx = [i for i, s in enumerate(subjects) if s in chosen]
    n = r['per_subject_n']
    s1 = sum(n[i] * r['per_subject_mse1'][i] for i in idx)
    s2 = sum(n[i] * r['per_subject_mse2'][i] for i in idx)
    nn = sum(n[i] for i in idx)
    return {'n_subjects': len(idx), 'n_frames': nn, 'rmse1': math.sqrt(s1 / nn), 'rmse2': math.sqrt(s2 / nn),
            'ratio': math.sqrt(s1 / s2)}


# ----------------------------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------------------------
def main():
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    for k, p in SRC.items():
        check(f'source file exists: {rel(p)}', os.path.isfile(p))

    g1, exp1 = gates_models(SRC['exp1_gates'], SRC['exp1_runs'], SRC['exp1_summary'], 'exp1')
    gd, dim = gates_models(SRC['dim_gates'], SRC['dim_runs'], SRC['dim_summary'], 'Dimitrov')
    g7, a7, a7r = a7_models()
    a10tab, a10ent, a10json = a10_load()
    low = rd_json(SRC['lowdata'])
    phy = rd_json(SRC['physin'])
    tra = rd_json(SRC['transfer'])
    pde = rd_json(SRC['pde'])

    cam_subj = g7['dataset']['subjects']
    check('A7 and exp1 share the 22 Camargo subjects', cam_subj == g1['dataset']['subjects'])
    check('Camargo never-seen subjects = A7 validation subjects', sorted(g7['K2']['val_subjects_present']) == list(CAM_NEVER))
    check('Dimitrov never-seen subjects = validation subjects', sorted(gd['K2']['val_subjects_present']) == list(DIM_NEVER))

    # ---- physin: Camargo variants; check that its bases reproduce A7
    php = phy['datasets']['camargo']['per_split']
    for arm in ('A', 'A@B', 'B', 'D', 'G'):
        for split in ('val', 'test_primary', 'test_secondary'):
            check(f'physin base {arm} {split} equals A7', close(php[split]['rmse'][arm]['rmse'], a7['all'][(arm, split)]['pooled']),
                  f"{php[split]['rmse'][arm]['rmse']!r}")
    # ---- A10: B, G, A@B recomputed by evaluate_a10 against A7
    for arm in ('B', 'G', 'A@B'):
        for split in ('val', 'test_primary', 'test_secondary'):
            v = a10_rec(a10tab, arm, split)
            d = abs(v['pooled'] - a7['all'][(arm, split)]['pooled'])
            check(f'A10 {arm} {split} equals A7 (rmse.csv printed to 1e-10)', d < 1e-8, f'abs diff {d:.1e}')

    # ---------------------------------------------------------------------------------------------- Table 1
    t1 = []

    def t1_block(key, title, models, getrec, splits, subject_note, status_note):
        rows = []
        for mk in models:
            r = {'model': mk, 'name': NAME[mk]}
            for s in splits:
                r[s] = getrec(mk, s)
            rows.append(r)
        t1.append({'key': key, 'title': title, 'splits': list(splits), 'subjects': subject_note,
                   'note': status_note, 'rows': rows})

    a7models = ['A', 'A@B', 'B', 'D', 'G', 'F', 'E', 'C', 'H']

    def a7get(mk, s):
        if mk in ('G+tau0', 'G+all'):
            return jrec(php[s]['rmse'][mk], rel(SRC['physin']))
        if mk in ('W6', 'K'):
            v = 'K (LOSO)' if (mk == 'K' and s == 'val') else mk
            r = a10_rec(a10tab, v, s)
            if mk == 'K' and s == 'val':
                r['note'] = 'validation value of the leave-one-subject-out fit (K itself is fitted on these frames)'
            return r
        return a7['all'][(mk, s)]

    t1_block('camargo_a7', 'Camargo 2021, trained on level walking (treadmill and level ground), tested on ramps '
             '(5.2-18 deg) and stairs (4-7 in)', a7models + ['G+tau0', 'G+all', 'W6', 'K'], a7get,
             ('val', 'test_primary', 'test_secondary'),
             {'val': '4 never seen (AB10, AB15, AB20, AB27), level walking', 'test_primary': '22 (18 seen in training on level walking, 4 never seen)',
              'test_secondary': '22 (18 seen in training on level walking, 4 never seen)'},
             'A7 (models A-H, blind), A11 physics inputs (exploratory), A10 balance variants (post-processing of the B runs)')

    def a7val4(mk, s):
        return a7['val'][(mk, s)]

    t1_block('camargo_a7_never_seen', 'Camargo 2021, level walking -> ramps and stairs, the 4 never-seen participants only',
             a7models, a7val4, ('test_primary', 'test_secondary'),
             {'test_primary': '4 never seen', 'test_secondary': '4 never seen'},
             'A7 item 5(a) curves for the validation subjects (fixed before any run)')

    t1_block('dimitrov', 'Dimitrov 2023, trained on level walking, tested on ramps (5, 15 deg) and stairs; underpowered',
             ['A', 'A@B', 'B', 'D', 'G', 'F', 'E', 'C', 'H'], lambda mk, s: dim[mk][s],
             ('val', 'test_primary', 'test_secondary'),
             {'val': '2 never seen (P03, P08), level walking', 'test_primary': '10 (8 seen in training on level walking, 2 never seen)',
              'test_secondary': '10 (8 seen in training on level walking, 2 never seen)'},
             'kill criterion fired: kernel ridge validation R2 knee below 0.8 (dataset underpowered)')

    t1_block('camargo_exp1', 'Camargo 2021, first experiment: trained on all conditions incl. ramps to 12.4 deg and stairs to 6 in; '
             'test = 18 deg ramp and 7 in stair trials pooled (test_primary), transitions (test_secondary)',
             ['A', 'A@B', 'B', 'D', 'G', 'F', 'E', 'C', 'H'], lambda mk, s: exp1[mk][s],
             ('val', 'test_primary', 'test_secondary'),
             {'val': '4 never seen, all training conditions', 'test_primary': '22 (18 seen in training incl. lower ramps and stairs, 4 never seen)',
              'test_secondary': '22 (18 seen, 4 never seen)'},
             'A1-A6 (blind, gates fixed before stage 1)')

    # ---------------------------------------------------------------------------------------------- Table 2
    t2 = []
    S22 = '22 (18 seen in training on level walking, 4 never seen)'
    S4 = '4 never seen'
    S10 = '10 (8 seen in training on level walking, 2 never seen)'

    def add(rid, group, comparison, test, subjects, m1, m2, r1, r2, ratio, ci, n_boot, status, status_note, source,
            tex=False, chapter=None, v1=None, v2=None, extra=None, ratio_check=True, n_subjects=None, n_frames=None):
        lo, hi = ci
        check(f'{rid}: CI contains the ratio', lo <= ratio <= hi)
        if ratio_check:
            check(f'{rid}: ratio equals RMSE1 / RMSE2', close(r1['pooled'] / r2['pooled'], ratio, 1e-7),
                  f"{r1['pooled'] / r2['pooled']!r} vs {ratio!r}")
        t2.append({'id': rid, 'group': group, 'comparison': comparison, 'model1': m1, 'model2': m2,
                   'name1': NAME.get(m1, m1), 'name2': NAME.get(m2, m2), 'test': test, 'subjects': subjects,
                   'n_subjects': n_subjects if n_subjects is not None else r1.get('n_subjects'),
                   'n_frames': n_frames if n_frames is not None else r1.get('n_frames'),
                   'rmse1': r1, 'rmse2': r2, 'val1': v1, 'val2': v2, 'ratio': ratio, 'ci95': [lo, hi],
                   'reading': reading(lo, hi), 'pct': int(round((ratio - 1) * 100)),
                   'ci_excludes_1': bool(lo > 1 or hi < 1), 'n_boot': n_boot, 'status': status,
                   'status_note': status_note, 'source': source, 'tex': tex, 'chapter_row': chapter,
                   'extra': extra or {}})

    # -- A7
    k3, k4 = g7['K3'], g7['K4']
    check('A7 K3 is B/G on test_primary', (k3['model'], k3['comparator'], k3['split']) == ('B', 'G', 'test_primary'))
    check('A7 K4 is B/A@B', k4['model'] == 'B' and k4['comparator'].startswith('A@'))
    a7v = lambda mk: a7['all'][(mk, 'val')]
    A7_NOTE_ALONG = ('fixed before any run as "reported alongside" (A7 item 5), read blind, no gate')
    for rid, comp, m2, split, grp, src_ratio, status, note, tex, chap in (
            ('a7_bg_ramps', 'B / G', 'G', 'test_primary', 'all', k3, STATUS_PRE, 'K3-A7 gate (A7 item 5), fixed before any run', True,
             'physics layer vs conv. net, Camargo ramps'),
            ('a7_bg_stairs', 'B / G', 'G', 'test_secondary', 'all', None, STATUS_EXP, A7_NOTE_ALONG, True,
             'physics layer vs conv. net, Camargo stairs'),
            ('a7_bg_ramps_never', 'B / G', 'G', 'test_primary', 'val', None, STATUS_EXP,
             'subject-group analysis fixed before any run (A7 items 2(d), 5(a)-(b)), read blind, no gate', True, None),
            ('a7_bg_stairs_never', 'B / G', 'G', 'test_secondary', 'val', None, STATUS_EXP,
             'subject-group analysis fixed before any run (A7 items 2(d), 5(b)), read blind, no gate', True, None),
            ('a7_bab_ramps', 'B / A@B', 'A@B', 'test_primary', 'all', k4, STATUS_PRE, 'K4-A7 gate (A7 item 5), fixed before any run', True,
             'physics layer vs MLP, Camargo ramps'),
            ('a7_bab_stairs', 'B / A@B', 'A@B', 'test_secondary', 'all', None, STATUS_EXP, A7_NOTE_ALONG, True, None),
            ('a7_bab_ramps_never', 'B / A@B', 'A@B', 'test_primary', 'val', None, STATUS_EXP,
             'subject-group analysis fixed before any run (A7 items 2(d), 5(b)), read blind, no gate', False, None),
            ('a7_bab_stairs_never', 'B / A@B', 'A@B', 'test_secondary', 'val', None, STATUS_EXP,
             'subject-group analysis fixed before any run (A7 items 2(d), 5(b)), read blind, no gate', False, None)):
        series = 'ramp' if split == 'test_primary' else 'stair'
        rr = a7r[(comp, grp, series)]
        ratio, ci, nb = float(rr['ratio']), (float(rr['ci_lo']), float(rr['ci_hi'])), int(rr['n_boot'])
        if src_ratio is not None:
            check(f'{rid}: ratios.csv equals gates.json', close(ratio, src_ratio['ratio']) and close(ci[0], src_ratio['ci95'][0])
                  and close(ci[1], src_ratio['ci95'][1]))
        r1, r2 = a7[grp][('B', split)], a7[grp][(m2, split)]
        add(rid, 'Camargo 2021: level walking -> ramps and stairs (A7)', f'{NAME["B"]} vs {NAME[m2]}',
            'ramps' if split == 'test_primary' else 'stairs', S22 if grp == 'all' else S4 + ' (AB10, AB15, AB20, AB27)',
            'B', m2, r1, r2, ratio, ci, nb, status, note, f'{rel(SRC["a7_ratios"])}; {rel(SRC["a7_joint"])}',
            tex=tex, chapter=chap, v1=a7v('B'), v2=a7v(m2), n_frames=int(rr['n_frames']), n_subjects=int(rr['n_subjects']))

    # -- low data (Camargo k = 1 primary; all sizes)
    lowc = low['datasets']['camargo']['per_split']
    lowd = low['datasets']['dimitrov']['per_split']
    for ds, lp, label, full in (('camargo', lowc, 'Camargo 2021', low['datasets']['camargo']['full_size']),
                                ('dimitrov', lowd, 'Dimitrov 2023 (underpowered)', low['datasets']['dimitrov']['full_size'])):
        for k in sorted(lp['test_primary']['ratios']['B/G'], key=int):
            rr = lp['test_primary']['ratios']['B/G'][k]
            r1 = jrec(lp['test_primary']['rmse']['B'][k], rel(SRC['lowdata']))
            r2 = jrec(lp['test_primary']['rmse']['G'][k], rel(SRC['lowdata']))
            v1 = jrec(lp['val']['rmse']['B'][k], rel(SRC['lowdata']))
            v2 = jrec(lp['val']['rmse']['G'][k], rel(SRC['lowdata']))
            primary = (ds == 'camargo' and k == '1')
            seen = low['datasets'][ds]['per_split']['test_primary']['seen_in_training'].get(k, {})
            seen_txt = '; '.join(f'draw {d}: {",".join(x["seen"])}' for d, x in sorted(seen.items())) if int(k) <= 2 else ''
            nsub = rr['n_subjects']
            if int(k) == int(full):
                subj = S22 if ds == 'camargo' else S10
            else:
                subj = (f'{nsub} ({k} seen in training per draw, {nsub - int(k)} not; 3 draws pooled'
                        + (f'; {seen_txt}' if seen_txt else '') + ')')
            nt = rr.get('never_trained')
            extra = {}
            if nt:
                extra['never_trained'] = {'n_subjects': nt['n_subjects'], 'ratio': nt['ratio'], 'ci95': nt['ci95'],
                                          'ci_read': nt.get('ci_read', True)}
            extra['per_draw'] = {d: {'ratio': x['ratio'], 'ci95': x['ci95']} for d, x in rr.get('per_draw', {}).items()}
            add(f'low_{ds}_k{k}', f'{label}: B / G by number of training participants (A11, exploratory)',
                f'{NAME["B"]} vs {NAME["G"]}, {k} training participant{"s" if k != "1" else ""}',
                'ramps', subj, 'B', 'G', r1, r2, rr['ratio'], rr['ci95'], rr['n_boot'], STATUS_EXP,
                ('post-unblinding (A11); the experiment\'s one primary cell, written before its runs on an unblinded split'
                 if primary else 'post-unblinding (A11), descriptive'), rel(SRC['lowdata']),
                tex=primary, chapter=('physics layer vs conv. net, 1 training participant' if primary else None),
                v1=v1, v2=v2, extra=extra)

    # -- first experiment (in distribution)
    for rid, gate, m2, chap, tex in (('exp1_bg', g1['K3'], 'G', 'physics layer vs conv. net, ramps and stairs also in training', True),
                                     ('exp1_bab', g1['K4'], 'A@B', None, True)):
        check(f'{rid}: split test_primary, model B', gate['split'] == 'test_primary' and gate['model'] == 'B')
        add(rid, 'Camargo 2021: ramps and stairs also in training (A1-A6)', f'{NAME["B"]} vs {NAME[m2]}',
            'ramps + stairs (18 deg, 7 in, pooled)', '22 (18 seen in training incl. lower ramps and stairs, 4 never seen)',
            'B', m2, exp1['B']['test_primary'], exp1[m2]['test_primary'], gate['ratio'], gate['ci95'], gate['n_boot'],
            STATUS_PRE, f'{"K3" if m2 == "G" else "K4"} gate (PRE_SPEC base text and A3), fixed before stage 1',
            rel(SRC['exp1_gates']), tex=tex, chapter=chap, v1=exp1['B']['val'], v2=exp1[m2]['val'],
            n_frames=gate['n_frames'], n_subjects=gate['n_subjects'])

    # -- physics inputs (Camargo)
    for rid, pair, split, tex, chap in (('phys_gtau0_ramps', 'G+tau0/G', 'test_primary', True, 'conv. net + tau0 input vs conv. net, ramps'),
                                        ('phys_gtau0_stairs', 'G+tau0/G', 'test_secondary', True, 'conv. net + tau0 input vs conv. net, stairs'),
                                        ('phys_gall_ramps', 'G+all/G', 'test_primary', True, 'conv. net + tau0, B(q) inputs vs conv. net, ramps'),
                                        ('phys_gall_stairs', 'G+all/G', 'test_secondary', False, None)):
        m1 = pair.split('/')[0]
        rr = php[split]['ratios'][pair]
        add(rid, 'Camargo 2021: physics quantities as extra inputs (A11, exploratory)', f'{NAME[m1]} vs {NAME["G"]}',
            'ramps' if split == 'test_primary' else 'stairs', S22, m1, 'G',
            jrec(php[split]['rmse'][m1], rel(SRC['physin'])), jrec(php[split]['rmse']['G'], rel(SRC['physin'])),
            rr['ratio'], rr['ci95'], rr['n_boot'], STATUS_EXP,
            'post-unblinding (A11); ' + ('H1 of the experiment (primary cell: Dimitrov stairs), written before its runs'
                                         if m1 == 'G+all' else 'secondary cell of the experiment'),
            rel(SRC['physin']), tex=tex, chapter=chap,
            v1=jrec(php['val']['rmse'][m1], rel(SRC['physin'])), v2=jrec(php['val']['rmse']['G'], rel(SRC['physin'])),
            n_frames=rr['n_frames'], n_subjects=rr['n_subjects'])

    # -- A10
    for rid, num, split, prim, tex, chap in (('a10_w6_stairs', 'W6', 'test_secondary', 'P1', True, 'force balance enforced vs physics layer, stairs'),
                                             ('a10_k_stairs', 'K', 'test_secondary', 'P2', True, 'fitted partial balance vs physics layer, stairs'),
                                             ('a10_w6_ramps', 'W6', 'test_primary', None, False, None),
                                             ('a10_k_ramps', 'K', 'test_primary', None, False, None),
                                             ('a10_w6_val', 'W6', 'val', None, False, None)):
        sg = 'val' if split == 'val' else 'all'
        cell = {'val': 'validation|all|none', 'test_primary': 'ramp|all|both', 'test_secondary': 'stair|all|both'}[split]
        eid = f'{split}|{sg}|{cell}|{num}/B|all|S1'
        e = a10ent[eid]
        if prim:
            check(f'{rid}: entry is A10 primary {prim}', e['primary'] == prim and eid in a10json['primary'])
        r1, r2 = a10_rec(a10tab, num, split), a10_rec(a10tab, 'B', split)
        check(f'{rid}: rmse.csv agrees with the ratio entry', abs(r1['pooled'] - e['rmse_model']) < 1e-8
              and abs(r2['pooled'] - e['rmse_comparator']) < 1e-8)
        add(rid, 'Camargo 2021: force balance at inference on the physics-layer predictions (A10)',
            f'{NAME[num]} vs {NAME["B"]}', {'val': 'validation', 'test_primary': 'ramps', 'test_secondary': 'stairs'}[split],
            S22 if split != 'val' else S4 + ' (validation, level walking)', num, 'B', r1, r2, e['ratio'], e['ci95'],
            a10json['bootstrap']['n_boot'], STATUS_PRE if prim else STATUS_EXP,
            (f'A10 primary {prim}, fixed before any A10 number was computed; designed after the A7 stair result was known; '
             'variant uses measured contact states') if prim else
            'reported alongside P1/P2 in A10 (fixed before the evaluation), no decision rule; variant uses measured contact states',
            rel(SRC['a10_ratios']), tex=tex, chapter=chap, ratio_check=False,
            v1=a10_rec(a10tab, 'K (LOSO)' if num == 'K' else num, 'val'), v2=a10_rec(a10tab, 'B', 'val'),
            n_frames=e['n_frames'], n_subjects=e['n_subjects'],
            extra={'ci975': e.get('ci975'), 'mdr': e.get('mdr')})
        check(f'{rid}: ratio equals rmse_model / rmse_comparator of the entry',
              close(e['rmse_model'] / e['rmse_comparator'], e['ratio'], 1e-7))

    # -- Dimitrov
    kc = gd['kill_criteria']['krr_r2']
    check('Dimitrov kill criterion fired (underpowered)', kc['underpowered'] is True)
    DIM_NOTE = (f"dataset underpowered by the kill criterion (kernel ridge validation R2 knee "
                f"{kc['r2']['knee_angle_r']:.3f}, ankle {kc['r2']['ankle_angle_r']:.3f}, threshold {kc['threshold']:g})")
    for rid, gate, m2, split, status, note, chap in (
            ('dim_bg_ramps', gd['K3'], 'G', 'test_primary', STATUS_PRE, 'K3 gate (dimitrov/PRE_SPEC.md), fixed before any run; ' + DIM_NOTE,
             'physics layer vs conv. net, Dimitrov ramps'),
            ('dim_bg_stairs', gd['secondary']['K3_test_secondary'], 'G', 'test_secondary', STATUS_EXP,
             'stairs = secondary test condition, reported alongside, fixed before any run, no gate; ' + DIM_NOTE,
             'physics layer vs conv. net, Dimitrov stairs'),
            ('dim_bab_ramps', gd['K4'], 'A@B', 'test_primary', STATUS_PRE, 'K4 gate, fixed before any run; ' + DIM_NOTE, None),
            ('dim_bab_stairs', gd['secondary']['K4_test_secondary'], 'A@B', 'test_secondary', STATUS_EXP,
             'reported alongside, fixed before any run, no gate; ' + DIM_NOTE, None)):
        check(f'{rid}: split and models', gate['split'] == split and gate['model'] == 'B')
        add(rid, 'Dimitrov 2023: level walking -> ramps and stairs (underpowered)', f'{NAME["B"]} vs {NAME[m2]}',
            'ramps' if split == 'test_primary' else 'stairs', S10, 'B', m2, dim['B'][split], dim[m2][split],
            gate['ratio'], gate['ci95'], gate['n_boot'], status, note, rel(SRC['dim_gates']), tex=True, chapter=chap,
            v1=dim['B']['val'], v2=dim[m2]['val'], n_frames=gate['n_frames'], n_subjects=gate['n_subjects'])

    # -- transfer (T2, target ramps)
    for dr, lab, tgt_subj, chap in (('C2D', 'Camargo to Dimitrov', '10 Dimitrov participants, none seen by the transferred models '
                                     '(models trained on the target: 8 seen, 2 never seen)', 'transfer Camargo to Dimitrov'),
                                    ('D2C', 'Dimitrov to Camargo', '22 Camargo participants, none seen by the transferred models '
                                     '(models trained on the target: 18 seen, 4 never seen)', 'transfer Dimitrov to Camargo')):
        ps = tra['directions'][dr]['per_split']['test_primary']
        T = ps['treatments']['T2']
        LL = T['loses_less']['P_B/G']
        tv = tra['directions'][dr]['per_split']['val']['treatments']['T2']['rmse']  # target validation split
        rB, rG = jrec(T['rmse']['B'], rel(SRC['transfer'])), jrec(T['rmse']['G'], rel(SRC['transfer']))
        sB, sG = jrec(ps['same_lab']['B'], rel(SRC['transfer'])), jrec(ps['same_lab']['G'], rel(SRC['transfer']))
        pen = (rB['pooled'] / sB['pooled']) / (rG['pooled'] / sG['pooled'])
        check(f'tr_{dr}: penalty ratio equals (B_T/B_S)/(G_T/G_S)', close(pen, LL['ratio'], 1e-7), f'{pen!r} vs {LL["ratio"]!r}')
        check(f'tr_{dr}: components equal the stored penalties', close(LL['component_ratios']['first'], rB['pooled'] / sB['pooled'], 1e-7)
              and close(LL['component_ratios']['second'], rG['pooled'] / sG['pooled'], 1e-7))
        add(f'tr_{dr}_pbg', 'Transfer between laboratories, target ramps (A11, exploratory)',
            f'loss after transfer {lab}: {NAME["B"]} vs {NAME["G"]} (penalty ratio)', 'ramps', tgt_subj,
            'B', 'G', rB, rG, LL['ratio'], LL['ci95'], LL['n_boot'], STATUS_EXP,
            'post-unblinding (A11); penalty ratio (B transferred / B trained on the target) / (G transferred / G trained on the target); rmse1/rmse2 = transferred models',
            rel(SRC['transfer']), tex=True, chapter=chap, ratio_check=False,
            v1=jrec(tv['B'], rel(SRC['transfer'])), v2=jrec(tv['G'], rel(SRC['transfer'])),
            extra={'same_lab_B': sB, 'same_lab_G': sG, 'penalty_B': LL['component_ratios']['first'],
                   'penalty_G': LL['component_ratios']['second']})
        for arm in ('A', 'A@B', 'B', 'D', 'G'):
            pp = T['penalty'][arm]
            r1, r2 = jrec(T['rmse'][arm], rel(SRC['transfer'])), jrec(ps['same_lab'][arm], rel(SRC['transfer']))
            add(f'tr_{dr}_pen_{arm}', 'Transfer between laboratories, target ramps (A11, exploratory)',
                f'{NAME[arm]} transferred {lab} vs that model trained on the target dataset', 'ramps', tgt_subj, arm, arm,
                r1, r2, pp['ratio'], pp['ci95'], pp['n_boot'], STATUS_EXP, 'post-unblinding (A11); penalty of one model',
                rel(SRC['transfer']), tex=False, chapter=None,
                v1=jrec(tv[arm], rel(SRC['transfer'])),
                v2=jrec(tra['directions'][dr]['per_split']['val']['same_lab'][arm], rel(SRC['transfer'])))

    # -- PDE PINN (not in the chapter)
    for rid, split in (('pde_qg_ramps', 'test_primary'), ('pde_qg_stairs', 'test_secondary')):
        rr = pde['ratios'][split]['all']['Q/G']
        add(rid, 'Camargo 2021: PDE residual in the loss (A12 / Step 33, exploratory; not in the chapter)',
            f'{NAME["Q"]} vs {NAME["G"]}', 'ramps' if split == 'test_primary' else 'stairs', S22, 'Q', 'G',
            jrec(pde['rmse'][split]['all']['Q'], rel(SRC['pde'])), jrec(pde['rmse'][split]['all']['G'], rel(SRC['pde'])),
            rr['ratio'], rr['ci95'], pde['n_boot'], STATUS_EXP,
            f"post-unblinding (A12); validation rho {pde['diag']['selected']['Q']['rho_mean']:.3f} > {pde['diag']['rho_threshold']:g}: "
            f"PDE not enforced at the selected weight (lambda {pde['selection']['lam_Q']:g})",
            rel(SRC['pde']), v1=jrec(pde['rmse']['val']['all']['Q'], rel(SRC['pde'])),
            v2=jrec(pde['rmse']['val']['all']['G'], rel(SRC['pde'])))

    # ---------------------------------------------------------------------------------------------- derived subsets
    derived = []

    def dsub(rid, label, r, subjects, never, check_against=None):
        seen = [s for s in subjects if s not in never]
        a = subset_point(r, subjects, seen)
        b = subset_point(r, subjects, never)
        full = subset_point(r, subjects, subjects)
        check(f'derived {rid}: full-set point estimate reproduces the stored ratio', close(full['ratio'], r['ratio'], 1e-9))
        if check_against is not None:
            what, val = check_against
            check(f'derived {rid}: subject order verified ({what})', close(b[what], val, 1e-9), f'{b[what]!r} vs {val!r}')
        derived.append({'id': rid, 'comparison': label, 'seen': a, 'never_seen': b,
                        'order_verified_against': check_against[0] + ' of the never-seen subset stored in the same file'
                        if check_against else 'not separately verifiable (same evaluator and list order as a verified entry)',
                        'note': 'point estimates from the per-subject MSE stored with the ratio; no CI computed'
                                + ('; two never-seen participants: descriptive only' if b['n_subjects'] <= 2 else '')})

    rb = a7r[('B / G', 'val', 'ramp')]
    dsub('a7_bg_ramps', 'Camargo A7 ramps, B / G', g7['K3'], cam_subj, CAM_NEVER, ('ratio', float(rb['ratio'])))
    dsub('a7_bab_ramps', 'Camargo A7 ramps, B / A@B', g7['K4'], cam_subj, CAM_NEVER, ('ratio', float(a7r[('B / A@B', 'val', 'ramp')]['ratio'])))
    dsub('a7_bg_stairs', 'Camargo A7 stairs, B / G', g7['secondary']['K3_test_secondary'], cam_subj, CAM_NEVER,
         ('ratio', float(a7r[('B / G', 'val', 'stair')]['ratio'])))
    dsub('a7_bab_stairs', 'Camargo A7 stairs, B / A@B', g7['secondary']['K4_test_secondary'], cam_subj, CAM_NEVER,
         ('ratio', float(a7r[('B / A@B', 'val', 'stair')]['ratio'])))
    dsub('exp1_bg', 'Camargo first experiment, 18 deg ramp + 7 in stairs, B / G', g1['K3'], cam_subj, CAM_NEVER,
         ('rmse2', g1['K2']['per_data_only_model']['G']['rmse_test_primary_val_subjects']))
    dsub('exp1_bab', 'Camargo first experiment, 18 deg ramp + 7 in stairs, B / A@B', g1['K4'], cam_subj, CAM_NEVER)
    dsub('dim_bg_ramps', 'Dimitrov ramps, B / G', gd['K3'], gd['dataset']['subjects'], DIM_NEVER,
         ('rmse2', gd['K2']['per_data_only_model']['G']['rmse_test_primary_val_subjects']))
    dsub('dim_bab_ramps', 'Dimitrov ramps, B / A@B', gd['K4'], gd['dataset']['subjects'], DIM_NEVER)
    dsub('dim_bg_stairs', 'Dimitrov stairs, B / G', gd['secondary']['K3_test_secondary'], gd['dataset']['subjects'], DIM_NEVER)
    for pair, split in (('G+tau0/G', 'test_primary'), ('G+tau0/G', 'test_secondary'), ('G+all/G', 'test_primary')):
        dsub(f'phys_{pair}_{split}', f'Camargo physics inputs {pair} {"ramps" if split == "test_primary" else "stairs"}',
             php[split]['ratios'][pair], php[split]['subjects'], CAM_NEVER,
             ('rmse2', a7['val'][('G', split)]['pooled']))
    MISSING.append('Confidence intervals for the seen / never-seen subsets of the gated rows exist in the frozen files only for '
                   'the A7 never-seen subset (ratios.csv, subject_group val), the A10 and low-data never-trained subsets; the '
                   'seen-subject subsets (18 Camargo, 8 Dimitrov) and the never-seen subsets of the first experiment, Dimitrov and '
                   'the physics-input rows are point estimates only (derived table).')
    MISSING.append('First experiment (ramps and stairs also in training): RMSE and ratios for the 18 deg ramp and the 7 in stairs '
                   'separately are not in the frozen files at full precision (only per direction, 4 decimals, in summary.md); the '
                   'gated K3/K4 contrast pools ramps and stairs, so the pooled values are reported. Separating them needs the '
                   'stage-2 prediction files, which are on LUMI only (local copies exist for 61 stage-1 runs).')
    MISSING.append('Dimitrov never-seen subset (P03, P08): two participants, so no CI is read (two-subject rule); point estimates '
                   'in the derived table.')
    MISSING.append('Per-joint confidence intervals of the ratios are not in the frozen files (except the PDE experiment); the '
                   'tables give per-joint RMSE of both models only.')
    MISSING.append('Transfer rows: per-joint values are given for the transferred models and the models trained on the target separately; '
                   'no per-joint penalty ratio is stored.')

    # ---------------------------------------------------------------------------------------------- chapter cells
    chapter_check = check_chapter_cells(t2)

    out = {'generated': stamp, 'script': rel(os.path.abspath(__file__)), 'sources': {k: rel(v) for k, v in SRC.items()},
           'units': 'N m/kg (joint moment divided by body mass); pooled RMSE over hip, knee and ankle',
           'pooling': 'per-subject MSE averaged over the three seeds (draws for the training-size sweep) before pooling; '
                      'ratio = sqrt(sum_s n_s MSE1_s / sum_s n_s MSE2_s); 95 % percentile CI of the paired subject bootstrap '
                      '(seed 0; n_boot per row: 1000 for the experiments of A1-A10 and Dimitrov, 10000 for A11/A12)',
           'status_definition': {STATUS_PRE: 'a gate or primary outcome with its decision rule fixed in a PRE_SPEC before any run '
                                             '(or, for A10, before any of its numbers was computed)',
                                 STATUS_EXP: 'post-unblinding, or fixed before the runs but without a gate (status_note says which)'},
           'model_names': NAME, 'model_notes': NAME_NOTE,
           'table1_absolute': t1, 'table2_ratios': t2, 'derived_subsets': derived,
           'chapter_cells_check': chapter_check, 'not_found': MISSING, 'checks': CHECKS}
    md, tex = build_md(out), build_tex(out)
    scan_wording({OUT_MD: md, OUT_TEX: tex})
    check('every ratio row has a status label', all(r['status'] in (STATUS_PRE, STATUS_EXP) for r in t2))
    out['n_checks'] = len(CHECKS)
    md = md.replace('@@NCHECKS@@', str(len(CHECKS)))
    for path, text in ((OUT_MD, md), (OUT_TEX, tex)):
        with open(path, 'w') as f:
            f.write(text)
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'wrote {rel(OUT_JSON)}, {rel(OUT_MD)}, {rel(OUT_TEX)}; {len(CHECKS)} checks passed; '
          f'{len(t2)} ratio rows ({sum(r["tex"] for r in t2)} in LaTeX)')


# ----------------------------------------------------------------------------------------------------------------
def check_chapter_cells(t2):
    """Compare every cell of tab:pinn_results with the percent change computed here from the frozen files."""
    by = {r['id']: r for r in t2}
    text = open(SRC['chapter']).read()
    i = text.index('\\label{tab:pinn_results}')
    body = text[text.index('\\midrule', i):text.index('\\bottomrule', i)]
    order = [  # (row label in the chapter, ids of the Ramps and Stairs cells; a single id = cell spanning both)
        ('physics layer vs conv.\\ net', ['a7_bg_ramps', 'a7_bg_stairs']),
        ('physics layer vs MLP', ['a7_bab_ramps', None]),
        ('physics layer vs conv.\\ net, 1 training participant', ['low_camargo_k1', None]),
        ('physics layer vs conv.\\ net, ramps and stairs also in training', ['exp1_bg']),
        ('conv.\\ net + $\\tau_0$ input vs conv.\\ net', ['phys_gtau0_ramps', 'phys_gtau0_stairs']),
        ('conv.\\ net + $\\tau_0$, $B(q)$ inputs vs conv.\\ net', ['phys_gall_ramps', None]),
        ('force balance enforced vs physics layer', [None, 'a10_w6_stairs']),
        ('fitted partial balance vs physics layer', [None, 'a10_k_stairs']),
        ('physics layer vs conv.\\ net', ['dim_bg_ramps', 'dim_bg_stairs']),
        ('Camargo to Dimitrov', ['tr_C2D_pbg', None]),
        ('Dimitrov to Camargo', ['tr_D2C_pbg', None]),
    ]
    lines = [ln.strip() for ln in body.splitlines() if '&' in ln and not ln.strip().startswith('&')]
    check('chapter table has the expected number of result rows', len(lines) == len(order), f'{len(lines)} rows')
    res = []
    for ln, (label, ids) in zip(lines, order):
        cells = [c.strip() for c in ln.rstrip('\\').rstrip().rstrip('\\').split('&')]
        check(f'chapter row label "{label}"', cells[0] == label, cells[0])
        vals = cells[1:]
        if len(ids) == 1:
            vals = [re.sub(r'\\multicolumn\{2\}\{c\}\{(.*)\}$', r'\1', vals[0])]
        for cid, cell in zip(ids, vals):
            if cid is None:
                check(f'chapter row "{label}": empty cell', cell.strip() in ('--', '--\\\\'), cell)
                continue
            r = by[cid]
            p = r['pct']
            exp = f"${'+' if p > 0 else ('-' if p < 0 else '')}{abs(p)}\\,\\%{'^{*}' if r['ci_excludes_1'] else ''}$"
            ok = cell.replace('\\\\', '').strip() == exp
            check(f'chapter cell {cid}', ok, f'chapter {cell!r} vs computed {exp!r}')
            res.append({'id': cid, 'chapter_cell': cell, 'computed': exp, 'ok': ok})
    return res


# ----------------------------------------------------------------------------------------------------------------
def f3(x):
    return '--' if x is None else f'{x:.3f}'


def ci_txt(r):
    return f"{r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"


SPLIT_LABEL = {'val': 'Validation', 'test_primary': 'Ramps', 'test_secondary': 'Stairs'}


def build_md(o):
    L = []
    L.append('# Absolute and per-joint RMSE for the PINN chapter')
    L.append('')
    L.append(f"Generated {o['generated']} by `{o['script']}` from the frozen evaluation files only (listed at the end); "
             'nothing was re-evaluated and no number was typed by hand. Units: ' + o['units'] + '. ' + o['pooling'] + '.')
    L.append('')
    L.append('Status: **pre-specified** = ' + o['status_definition'][STATUS_PRE] + '; **exploratory** = '
             + o['status_definition'][STATUS_EXP] + '. "Never seen" = the validation participants of the dataset, '
               'who were in no training set; "seen" participants contributed level-walking (or, in the first experiment, '
               'all-condition) frames to training, never ramp or stair frames of the tested kind.')
    L.append('')
    L.append('Model names: ' + '; '.join(f'{k} = {v}' for k, v in o['model_names'].items()) + '.')
    L.append('Notes: ' + '; '.join(f'{k}: {v}' for k, v in o['model_notes'].items()) + '.')
    L.append('')
    L.append('## Table 1. RMSE of every model (N m/kg), pooled and per joint')
    for b in o['table1_absolute']:
        L.append('')
        L.append(f"### {b['title']}")
        L.append('')
        L.append('Participants: ' + '; '.join(f"{SPLIT_LABEL[s] if b['key'] != 'camargo_exp1' else {'val': 'Validation', 'test_primary': '18 deg ramp + 7 in stairs', 'test_secondary': 'transitions'}[s]}: {b['subjects'][s]}"
                                            for s in b['splits']) + f". Source note: {b['note']}.")
        L.append('')
        hdr = ['model', 'name']
        for s in b['splits']:
            lab = SPLIT_LABEL[s] if b['key'] != 'camargo_exp1' else {'val': 'Val', 'test_primary': 'Ramp+stair', 'test_secondary': 'Transitions'}[s]
            hdr += [f'{lab} pooled', 'hip', 'knee', 'ankle']
        L.append('| ' + ' | '.join(hdr) + ' |')
        L.append('|' + '---|' * len(hdr))
        for r in b['rows']:
            cells = [r['model'], r['name']]
            for s in b['splits']:
                v = r[s]
                cells += [f3(v['pooled']) + (' (a)' if v.get('note') else ''), f3(v['hip']), f3(v['knee']), f3(v['ankle'])]
            L.append('| ' + ' | '.join(cells) + ' |')
        notes = {r['model'] + ' ' + s: r[s]['note'] for r in b['rows'] for s in b['splits'] if r[s].get('note')}
        if notes:
            L.append('')
            L.append('(a) ' + '; '.join(f'{k}: {v}' for k, v in notes.items()) + '.')
        frames = {s: b['rows'][0][s]['n_frames'] for s in b['splits']}
        L.append('')
        L.append('Frames: ' + ', '.join(f'{s} {n}' for s, n in frames.items()) + '.')
    L.append('')
    L.append('## Table 2. Ratios with the absolute RMSE of both models (N m/kg)')
    L.append('')
    L.append('RMSE columns: pooled (hip / knee / ankle). val = the validation frames of the never-seen participants '
             '(in distribution: level walking, or all training conditions in the first experiment; for the transfer rows the '
             "target dataset's validation frames, two participants for Dimitrov). Pct = whole-percent change as in the chapter table.")
    L.append('')
    grp = None
    hdr = ['id', 'comparison', 'test', 'participants', 'RMSE 1st', 'RMSE 2nd', 'val 1st', 'val 2nd', 'ratio [95 % CI]',
           'reading', 'pct', 'n_boot', 'status', 'status note', 'chapter row']
    for r in o['table2_ratios']:
        if r['group'] != grp:
            grp = r['group']
            L.append('')
            L.append(f'### {grp}')
            L.append('')
            L.append('| ' + ' | '.join(hdr) + ' |')
            L.append('|' + '---|' * len(hdr))

        def rj(v):
            return '--' if v is None else f"{f3(v['pooled'])} ({f3(v['hip'])} / {f3(v['knee'])} / {f3(v['ankle'])})"
        cells = [r['id'], r['comparison'], r['test'], r['subjects'], rj(r['rmse1']), rj(r['rmse2']), rj(r['val1']),
                 rj(r['val2']), ci_txt(r), r['reading'], f"{r['pct']:+d} %", str(r['n_boot']), r['status'],
                 r['status_note'], r['chapter_row'] or '']
        L.append('| ' + ' | '.join(cells) + ' |')
        ex = r['extra']
        if 'same_lab_B' in ex:
            L.append(f"| | models trained on the target: B {rj(ex['same_lab_B'])}, G {rj(ex['same_lab_G'])}; penalty B {ex['penalty_B']:.3f}, "
                     f"G {ex['penalty_G']:.3f} |" + ' |' * (len(hdr) - 2))
        if 'never_trained' in ex and ex['never_trained']:
            nt = ex['never_trained']
            L.append(f"| | never-trained subset ({nt['n_subjects']} participants): {nt['ratio']:.3f} "
                     f"[{nt['ci95'][0]:.3f}, {nt['ci95'][1]:.3f}]{'' if nt.get('ci_read', True) else ' (CI not read, two-subject rule)'} |"
                     + ' |' * (len(hdr) - 2))
        if ex.get('per_draw') and r['id'].startswith('low_') and r['id'].endswith(('k1', 'k2')):
            L.append('| | per draw: ' + '; '.join(f"draw {d} {x['ratio']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
                                                  for d, x in sorted(ex['per_draw'].items())) + ' |' + ' |' * (len(hdr) - 2))
    L.append('')
    L.append('## Table 3. Seen and never-seen participants (derived point estimates, no CI)')
    L.append('')
    L.append('From the per-subject MSE lists stored with each ratio: pooled RMSE of both models and their ratio over the '
             'participants seen in training and over those never seen. The subject order of every list was verified '
             'against a subset value stored in the frozen files where one exists.')
    L.append('')
    L.append('| id | comparison | seen: n | RMSE 1st | RMSE 2nd | ratio | never seen: n | RMSE 1st | RMSE 2nd | ratio | list order checked |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|')
    for d in o['derived_subsets']:
        a, b = d['seen'], d['never_seen']
        L.append(f"| {d['id']} | {d['comparison']} | {a['n_subjects']} | {f3(a['rmse1'])} | {f3(a['rmse2'])} | {a['ratio']:.3f} | "
                 f"{b['n_subjects']} | {f3(b['rmse1'])} | {f3(b['rmse2'])} | {b['ratio']:.3f} | "
                 f"{'yes' if d['order_verified_against'].startswith(('ratio', 'rmse')) else 'indirectly'} |")
    L.append('')
    L.append('## Chapter table cells re-derived')
    L.append('')
    L.append(f"All {len(o['chapter_cells_check'])} percent cells of tab:pinn_results were recomputed from the frozen files and agree: "
             + ', '.join(f"{c['id']} {c['computed']}" for c in o['chapter_cells_check']) + '.')
    L.append('')
    L.append('## Numbers not found in the frozen files')
    L.append('')
    for m in o['not_found']:
        L.append(f'- {m}')
    L.append('')
    L.append('## Sources')
    L.append('')
    for k, v in o['sources'].items():
        L.append(f'- {k}: `{v}`')
    L.append('')
    L.append('@@NCHECKS@@ consistency checks passed (see tables.json `checks`): seed pooling against gates.json, per-joint '
             'values against the 4-decimal summary tables, cross-source agreement of the shared runs, ratio = RMSE1 / RMSE2, '
             'subject order of the per-subject lists, every chapter cell, wording scan.')
    return '\n'.join(L) + '\n'


# ----------------------------------------------------------------------------------------------------------------
def tex_name(s):
    return (s.replace('tau0, B(q)', '$\\tau_0$, $B(q)$').replace('tau0', '$\\tau_0$').replace('->', '$\\rightarrow$')
            .replace('%', '\\%'))


def build_tex(o):
    T = []
    T.append(f"% tables_abs_rmse.tex: generated by exp_revision/tables/make_tables.py on {o['generated']}. Do not edit by hand.")
    T.append('% Every number is read from the frozen evaluation files (see TABLES.md, Sources). Needs graphicx (\\resizebox).')
    T.append('% No booktabs: plain \\hline rules.')
    T.append('')

    def r3(v):
        return '--' if v is None else f'{v:.3f}'

    # ---------------- Table 1
    blocks = {b['key']: b for b in o['table1_absolute']}
    T.append('\\begin{table}[htbp]')
    T.append('\\centering')
    T.append('\\scriptsize')
    T.append('\\setlength{\\tabcolsep}{3pt}')
    T.append('\\caption{Test and validation RMSE (N\\,m/kg) of every model: pooled over the three joints and per joint. '
             'Three seeds pooled. Validation: the participants never seen in training (Camargo 4, '
             'Dimitrov 2), level walking (first experiment: all training conditions). Ramps and stairs: all participants (Camargo 22 = 18 seen in training on level walking + 4 never '
             'seen; Dimitrov 10 = 8 + 2). MLP, matched size: the MLP at the width, depth and learning rate selected for '
             'MLP + physics layer. The $\\tau_0$ input rows are exploratory (post-unblinding); the two balance rows are '
             'post-processing of the MLP + physics layer predictions with measured contact states. Dimitrov 2023 is '
             'underpowered (kill criterion). In the first Camargo experiment ramps and stairs at lower inclines and '
             'heights were also in training, and the test set pools the 18$^{\\circ}$ ramp and the 7\\,in stairs.}')
    T.append('\\label{tab:pinn_abs_rmse}')
    T.append('\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%')
    T.append('\\begin{tabular}{l r rrrr rrrr}')
    T.append('\\hline')
    T.append(' & Valid. & \\multicolumn{4}{c}{Ramps} & \\multicolumn{4}{c}{Stairs} \\\\')
    T.append('Model & pooled & pooled & hip & knee & ankle & pooled & hip & knee & ankle \\\\')
    T.append('\\hline')

    def t1rows(b, models, footmark=None):
        idx = {r['model']: r for r in b['rows']}
        for mk in models:
            r = idx[mk]
            v, a, s = r['val'], r['test_primary'], r['test_secondary']
            mark = ''
            if footmark and mk in footmark:
                mark = footmark[mk]
            T.append(f"{tex_name(r['name'])}{mark} & {r3(v['pooled'])} & {r3(a['pooled'])} & {r3(a['hip'])} & {r3(a['knee'])} & "
                     f"{r3(a['ankle'])} & {r3(s['pooled'])} & {r3(s['hip'])} & {r3(s['knee'])} & {r3(s['ankle'])} \\\\")

    T.append('\\multicolumn{10}{l}{\\textbf{Camargo 2021, trained on level walking}} \\\\')
    t1rows(blocks['camargo_a7'], ['A', 'A@B', 'B', 'D', 'G', 'F', 'E', 'G+tau0', 'G+all', 'W6', 'K'], {'K': '$^{a}$'})
    T.append('\\hline')
    T.append('\\multicolumn{10}{l}{\\textbf{Dimitrov 2023, trained on level walking, underpowered}} \\\\')
    t1rows(blocks['dimitrov'], ['A', 'A@B', 'B', 'D', 'G', 'F', 'E'])
    T.append('\\hline')
    T.append('\\multicolumn{10}{l}{\\textbf{Camargo 2021, ramps and stairs also in training (first experiment)}} \\\\')
    T.append(' & Valid. & \\multicolumn{4}{c}{18$^{\\circ}$ ramp + 7\\,in stairs} & \\multicolumn{4}{c}{Transitions} \\\\')
    t1rows(blocks['camargo_exp1'], ['A', 'A@B', 'B', 'D', 'G', 'F', 'E'])
    T.append('\\hline')
    T.append('\\multicolumn{10}{l}{$^{a}$ Validation value of the leave-one-participant-out fit; the blend itself is fitted on the validation frames.} \\\\')
    T.append('\\end{tabular}}')
    T.append('\\end{table}')
    T.append('')

    # ---------------- Table 2
    rows = [r for r in o['table2_ratios'] if r['tex']]
    T.append('\\begin{table}[htbp]')
    T.append('\\centering')
    T.append('\\scriptsize')
    T.append('\\setlength{\\tabcolsep}{2.2pt}')
    T.append('\\caption{Ratios of pooled test RMSE (first model / second model) with the RMSE behind them (N\\,m/kg; pooled, '
             'and hip / knee / ankle) and the 95\\,\\% subject bootstrap interval (1000 resamples for the Camargo and Dimitrov '
             'main experiments and the force-balance rows, 10\\,000 for the follow-up experiments). Participants ($n$): Camargo '
             '22 = 18 seen in training + 4 never seen; Dimitrov 10 = 8 + 2; $^{c}$ one participant seen in training per draw, '
             'three draws pooled; transfer rows: no test participant was seen by the transferred models. conv.\\ net = temporal convolutional net; matched MLP = the MLP at the width, depth and learning rate selected for MLP + physics layer; balance enforced / partial balance = MLP + physics layer with the whole-body force balance enforced / with the fitted partial balance. Status: pre-spec.\\ = gate or primary outcome '
             'fixed before any run; expl.\\ = exploratory (after the test data had been read, or no gate; $^{b}$ fixed '
             'before any run as a reported-alongside comparison and read blind, but without a gate). Transfer rows: the '
             'ratio is (physics layer transferred / trained on the target) / (conv.\\ net transferred / trained on the target), the RMSE columns '
             'are the transferred models. Dimitrov 2023 is underpowered (kill criterion).}')
    T.append('\\label{tab:pinn_ratio_abs}')
    T.append('\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%')
    T.append('\\begin{tabular}{l l c rr rr rr rr c l}')
    T.append('\\hline')
    T.append(' & & & \\multicolumn{2}{c}{Pooled} & \\multicolumn{2}{c}{Hip} & \\multicolumn{2}{c}{Knee} & '
             '\\multicolumn{2}{c}{Ankle} & & \\\\')
    T.append('First vs second model & Test & $n$ & 1st & 2nd & 1st & 2nd & 1st & 2nd & 1st & 2nd & Ratio [95\\,\\% CI] & Status \\\\')
    T.append('\\hline')
    TEXLABEL = {
        'a7_bg_ramps': 'MLP + physics layer vs conv.\\ net',
        'a7_bg_stairs': 'MLP + physics layer vs conv.\\ net',
        'a7_bg_ramps_never': '\\quad 4 never-seen participants',
        'a7_bg_stairs_never': '\\quad 4 never-seen participants',
        'low_camargo_k1': '\\quad 1 training participant$^{c}$',
        'a7_bab_ramps': 'MLP + physics layer vs matched MLP',
        'a7_bab_stairs': 'MLP + physics layer vs matched MLP',
        'exp1_bg': 'MLP + physics layer vs conv.\\ net',
        'exp1_bab': 'MLP + physics layer vs matched MLP',
        'phys_gtau0_ramps': 'conv.\\ net + $\\tau_0$ input vs conv.\\ net',
        'phys_gtau0_stairs': 'conv.\\ net + $\\tau_0$ input vs conv.\\ net',
        'phys_gall_ramps': 'conv.\\ net + $\\tau_0$, $B(q)$ vs conv.\\ net',
        'a10_w6_stairs': 'balance enforced vs physics layer',
        'a10_k_stairs': 'partial balance vs physics layer',
        'dim_bg_ramps': 'MLP + physics layer vs conv.\\ net',
        'dim_bg_stairs': 'MLP + physics layer vs conv.\\ net',
        'dim_bab_ramps': 'MLP + physics layer vs matched MLP',
        'dim_bab_stairs': 'MLP + physics layer vs matched MLP',
        'tr_C2D_pbg': 'Camargo $\\rightarrow$ Dimitrov',
        'tr_D2C_pbg': 'Dimitrov $\\rightarrow$ Camargo',
    }
    order = list(TEXLABEL)
    byid = {r['id']: r for r in rows}
    check('LaTeX table 2 rows = rows flagged tex', sorted(order) == sorted(byid))
    rows = [byid[k] for k in order]
    GROUPTEX = [
        ('a7_', 'Camargo 2021, trained on level walking'),
        ('low_camargo', 'Camargo 2021, trained on level walking'),
        ('exp1_', 'Camargo 2021, ramps and stairs also in training'),
        ('phys_', 'Camargo 2021, physics quantities as extra inputs'),
        ('a10_', 'Camargo 2021, force balance at inference on the MLP + physics layer predictions'),
        ('dim_', 'Dimitrov 2023, trained on level walking, underpowered'),
        ('tr_', 'Transfer between laboratories, MLP + physics layer vs conv.\\ net (loss after transfer)'),
    ]
    cur = None
    TESTTEX = {'ramps': 'ramps', 'stairs': 'stairs', 'ramps + stairs (18 deg, 7 in, pooled)': 'ramps + stairs'}
    for r in rows:
        g = next(gl for p, gl in GROUPTEX if r['id'].startswith(p))
        if g is not None and g != cur:
            if cur is not None:
                T.append('\\hline')
            T.append(f'\\multicolumn{{13}}{{l}}{{\\textbf{{{g}}}}} \\\\')
            cur = g
        a, b = r['rmse1'], r['rmse2']
        st = 'pre-spec.' if r['status'] == STATUS_PRE else ('expl.$^{b}$' if 'fixed before any run' in r['status_note'] else 'expl.')
        T.append(f"{TEXLABEL[r['id']]} & {TESTTEX[r['test']]} & {r['n_subjects']} & {r3(a['pooled'])} & {r3(b['pooled'])} & "
                 f"{r3(a['hip'])} & {r3(b['hip'])} & {r3(a['knee'])} & {r3(b['knee'])} & {r3(a['ankle'])} & {r3(b['ankle'])} & "
                 f"{r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] & {st} \\\\")
    T.append('\\hline')
    T.append('\\end{tabular}}')
    T.append('\\end{table}')
    return '\n'.join(T) + '\n'


def scan_wording(texts):
    pats = (r'equivalen', r'\bprespecified\b', r'\bpre specified\b', r'pre-?registered', r'\bable-bodied\b',
            r'\bpatients?\b', r'\bsame\b', r'\bproves?\b', r'\bcaus(e|es|ed|al)\b')
    for p, text in texts.items():
        hits = [(pat, m.group(0)) for pat in pats for m in re.finditer(pat, text, flags=re.IGNORECASE)]
        check(f'wording scan {rel(p)}', not hits, str(hits[:10]))


if __name__ == '__main__':
    sys.exit(main())
