#!/usr/bin/env python3
"""Seed-and-subject bootstrap CIs for the rows of the chapter's overview table that exp_revision/audit/methods_review
(a7_stats.json, dim_stats.json) does not cover. Same method as methods_review/a7_stats.py: per-seed (or per-draw)
per-subject squared-error sums E (3, S); subject resample counts C = default_rng(0) integers (10 000 x S);
seed indices from default_rng(1), (10 000, 3) per arm; ratio sqrt(sum_s C E1 / sum_s C E2) with E averaged over the
resampled seeds. Arms whose seeds are paired by construction resample ONE seed index set for both arms:
  - training-size sweep at 1 participant (B and G of draw d were trained on the same participant, seed = draw);
  - force balance enforced (W6 of seed s is B of seed s with the single-support rows replaced).
Other pairs (separately trained networks) resample the seeds of each arm independently, as a7_stats.py does.
Predictions are LUMI-fetched data: np.load(allow_pickle=False) only; nothing from the run folders is executed.
A self-check recomputes the Camargo A7 B/G ramps row and asserts it equals a7_stats.json.
Usage: python3 -I -B exp_revision/seed_ci/seed_subject_ci.py      -> exp_revision/seed_ci/seed_subject_ci.json
"""
import json
import math
import os
import sys

import numpy as np

P = '/path/to/pinn_feasibility'
sys.path.insert(0, os.path.join(P, 'exp_common'))
import evalcommon as EC  # noqa: E402

NB = 10000
OUT = os.path.join(P, 'exp_revision', 'seed_ci', 'seed_subject_ci.json')
A7 = os.path.join(P, 'camargo_data', 'lumi_results_a7')


def counts(k, nb, seed):
    rng = np.random.default_rng(seed)
    d = rng.integers(0, k, size=(nb, k))
    C = np.zeros((nb, k))
    np.add.at(C, (np.arange(nb)[:, None], d), 1.0)
    return C


def pct(b):
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def per_seed_sums(data, sp, e2_list):
    """(n_seeds, S) per-subject squared-error sums / 3 (the joints pooled) and N (S,)."""
    E = []
    for e2 in e2_list:
        sse, N = EC.subject_sse(e2, data.sp[sp]['si'], data.n_subj)
        E.append(sse.sum(axis=1) / 3.0)
    return np.stack(E), N


def hier(E1, E2, paired):
    k = E1.shape[1]
    present = (E1.sum(axis=0) > 0) | (E2.sum(axis=0) > 0)
    E1, E2 = E1[:, present], E2[:, present]
    k = E1.shape[1]
    e1, e2 = E1.mean(axis=0), E2.mean(axis=0)
    obs = math.sqrt(e1.sum() / e2.sum())
    C = counts(k, NB, 0)
    so = np.sqrt((C @ e1) / (C @ e2))
    rng = np.random.default_rng(1)
    ns1, ns2 = E1.shape[0], E2.shape[0]
    sb = rng.integers(0, ns1, size=(NB, ns1))
    sr = sb if paired else rng.integers(0, ns2, size=(NB, ns2))
    hb = np.sqrt((C * E1[sb].mean(axis=1)).sum(axis=1) / (C * E2[sr].mean(axis=1)).sum(axis=1))
    pairs = [math.sqrt(E1[i].sum() / E2[j].sum()) for i in range(ns1) for j in range(ns2)
             if (not paired or i == j)]
    return dict(ratio=obs, ci_subject_only_10k=pct(so), ci_subject_and_seed_10k=pct(hb), n_subjects=int(k),
                n_seeds=[int(ns1), int(ns2)], paired_seeds=bool(paired), seed_pair_min_max=[min(pairs), max(pairs)])


def preds(data, sp, dirs):
    return [data.e2_of(sp, EC.load_pred(d, sp, data)) for d in dirs]


res = {'method': __doc__.strip().splitlines()[0], 'n_boot': NB, 'rows': {}}
cam = EC.Data(EC.DATASETS['camargo']['dir'], prefix='AB')

# self-check against methods_review/a7_stats.json (B/G ramps, independent seeds)
B7 = [os.path.join(A7, f'B_h512_d3_lr1e-3_s{s}') for s in range(3)]
G7 = [os.path.join(A7, f'G_c128_L4_lr1e-3_s{s}') for s in range(3)]
E1, N = per_seed_sums(cam, 'test_primary', preds(cam, 'test_primary', B7))
E2, _ = per_seed_sums(cam, 'test_primary', preds(cam, 'test_primary', G7))
chk = hier(E1, E2, paired=False)
with open(os.path.join(P, 'exp_revision', 'audit', 'methods_review', 'a7_stats.json')) as f:
    ref = json.load(f)['test_primary']['B_vs_G']
assert abs(chk['ratio'] - ref['ratio_seed_avg']) < 1e-12
assert np.allclose(chk['ci_subject_only_10k'], ref['ci_subject_only_10k'], atol=1e-12)
assert np.allclose(chk['ci_subject_and_seed_10k'], ref['ci_subject_and_seed_10k'], atol=1e-12), chk
res['self_check_a7_bg_ramps'] = 'reproduces methods_review/a7_stats.json exactly'

# physics inputs to the TCN (exp_physinputs, independent seeds)
PH = os.path.join(P, 'exp_physinputs', 'runs', 'camargo')
for tag, extra in (('gtau0', 'xtau0'), ('gall', 'xall')):
    V = [os.path.join(PH, f'G_c128_L4_lr1e-3_{extra}_s{s}') for s in range(3)]
    for sp, cond in (('test_primary', 'ramps'), ('test_secondary', 'stairs')):
        E1, _ = per_seed_sums(cam, sp, preds(cam, sp, V))
        E2, _ = per_seed_sums(cam, sp, preds(cam, sp, G7))
        res['rows'][f'phys_{tag}_{cond}'] = hier(E1, E2, paired=False)

# training-size sweep, 1 participant, ramps (seed = draw; paired draws)
LD = os.path.join(P, 'exp_lowdata', 'runs')
Bd = [os.path.join(LD, f's4_n1_d{d}_B_h512_d3_lr1e-3_s{d}') for d in range(3)]
Gd = [os.path.join(LD, f's4_n1_d{d}_G_c128_L4_lr1e-3_s{d}') for d in range(3)]
E1, _ = per_seed_sums(cam, 'test_primary', preds(cam, 'test_primary', Bd))
E2, _ = per_seed_sums(cam, 'test_primary', preds(cam, 'test_primary', Gd))
res['rows']['low_camargo_k1'] = hier(E1, E2, paired=True)

# force balance enforced (A10 W6) vs B on stairs: y = tau0n + Bg w, w = w* on the S1 rows, w_hat elsewhere (paired)
ds = EC.DATASETS['camargo']['dir']
sp = 'test_secondary'
rows = cam.sp[sp]['idx']
tau0n = np.asarray(np.load(os.path.join(ds, 'tau0n.npy'), mmap_mode='r', allow_pickle=False)[rows], dtype=np.float64)
Bg = np.asarray(np.load(os.path.join(ds, 'Bg.npy'), mmap_mode='r', allow_pickle=False)[rows], dtype=np.float64)
wst = np.asarray(np.load(os.path.join(P, 'camargo_data', 'balance_a10', 'w_star.npy'), mmap_mode='r',
                         allow_pickle=False)[rows], dtype=np.float64)
with np.load(os.path.join(P, 'camargo_data', 'balance_a10', 'flags.npz'), allow_pickle=False) as fl:
    s1 = fl['S1'].astype(bool)[rows]
assert np.isfinite(wst[s1]).all()
yS1 = tau0n[s1] + np.einsum('nij,nj->ni', Bg[s1], wst[s1])
eB, eW = [], []
for s in range(3):
    d = os.path.join(P, 'camargo_data', 'infer_a10', f'B_h512_d3_lr1e-3_s{s}')
    idx = np.load(os.path.join(d, f'idx_{sp}.npy'), allow_pickle=False).astype(np.int64)
    assert np.array_equal(idx, rows)
    wh = np.load(os.path.join(d, f'wrench_{sp}.npy'), allow_pickle=False).astype(np.float64)
    yB = tau0n + np.einsum('nij,nj->ni', Bg, wh)
    yW = yB.copy()
    yW[s1] = yS1
    eB.append(cam.e2_of(sp, yB))
    eW.append(cam.e2_of(sp, yW))
E1, _ = per_seed_sums(cam, sp, eW)
E2, _ = per_seed_sums(cam, sp, eB)
res['rows']['a10_w6_stairs'] = hier(E1, E2, paired=True)

# transfer Dimitrov -> Camargo, T2, ramps: transferred B vs transferred G (independent seeds)
TR = os.path.join(P, 'exp_transfer', 'runs', 'D2C', 'T2')
Bt = [os.path.join(TR, f'B_h512_d4_lr1e-3_s{s}') for s in range(3)]
Gt = [os.path.join(TR, f'G_c64_L3_lr3e-4_s{s}') for s in range(3)]
E1, _ = per_seed_sums(cam, 'test_primary', preds(cam, 'test_primary', Bt))
E2, _ = per_seed_sums(cam, 'test_primary', preds(cam, 'test_primary', Gt))
res['rows']['tr_D2C_bg'] = hier(E1, E2, paired=False)

# point estimates must equal the frozen evaluation files
with open(os.path.join(P, 'exp_revision', 'tables', 'tables.json')) as f:
    t2 = {r['id']: r for r in json.load(f)['table2_ratios']}
for rid, tid in (('phys_gtau0_ramps', 'phys_gtau0_ramps'), ('phys_gtau0_stairs', 'phys_gtau0_stairs'),
                 ('phys_gall_ramps', 'phys_gall_ramps'), ('phys_gall_stairs', 'phys_gall_stairs'),
                 ('low_camargo_k1', 'low_camargo_k1'), ('a10_w6_stairs', 'a10_w6_stairs')):
    assert abs(res['rows'][rid]['ratio'] - t2[tid]['ratio']) < 2e-6, (rid, res['rows'][rid]['ratio'], t2[tid]['ratio'])
    res['rows'][rid]['frozen_ratio'] = t2[tid]['ratio']
    res['rows'][rid]['frozen_ci95'] = t2[tid]['ci95']
with open(os.path.join(P, 'exp_transfer', 'results', 'eval_files', 'transfer.json')) as f:
    trj = json.load(f)
fz = trj['primary']['per_direction']['D2C']['B/G']
assert abs(res['rows']['tr_D2C_bg']['ratio'] - fz['ratio']) < 1e-9, (res['rows']['tr_D2C_bg']['ratio'], fz['ratio'])
assert np.allclose(res['rows']['tr_D2C_bg']['ci_subject_only_10k'], fz['ci95'], atol=1e-12)
res['rows']['tr_D2C_bg']['frozen_ratio'] = fz['ratio']
res['rows']['tr_D2C_bg']['frozen_ci95'] = fz['ci95']
for rid in ('phys_gtau0_ramps', 'phys_gtau0_stairs', 'phys_gall_ramps', 'phys_gall_stairs', 'low_camargo_k1'):
    assert np.allclose(res['rows'][rid]['ci_subject_only_10k'], res['rows'][rid]['frozen_ci95'], atol=1e-9), rid
for r in res['rows'].values():
    lo, hi = r['ci_subject_and_seed_10k']
    r['seed_ci_covers_1'] = bool(lo <= 1 <= hi)
with open(OUT, 'w') as f:
    json.dump(res, f, indent=1)
for k, r in res['rows'].items():
    print(k, round(r['ratio'], 4), [round(x, 4) for x in r['ci_subject_only_10k']], [round(x, 4) for x in r['ci_subject_and_seed_10k']], r['seed_ci_covers_1'])
