#!/usr/bin/env python3
"""Cross-check evalcommon.boot_rmse / boot_ratio against the Step-21/24 originals on random data."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalcommon as EC                         # noqa: E402  (adds camargo/dimitrov scripts to sys.path)
import evaluate as EV                           # noqa: E402
import secondary_dim as SDM                     # noqa: E402

rng = np.random.default_rng(123)
worst = 0.0
for trial in range(20):
    S, G = int(rng.integers(2, 12)), int(rng.integers(1, 4))
    N = rng.integers(0, 500, size=(S, 2, G)).astype(np.float64)
    N[rng.integers(0, S)] = 0.0                       # an absent subject
    sse1 = rng.random((S, 2, G, 3)) * N[..., None] * 0.1
    sse2 = rng.random((S, 2, G, 3)) * N[..., None] * 0.1
    a = EV.bootstrap_ratio(sse1, sse2, N, 2000, 7)
    b = EC.boot_ratio(sse1.sum(axis=(1, 2)), sse2.sum(axis=(1, 2)), N.sum(axis=(1, 2)), 2000, 7)
    for k in ('ratio', 'ratio_unweighted', 'half_width', 'half_width_unweighted'):
        worst = max(worst, abs(a[k] - b[k]))
    for k in ('ci95', 'ci95_unweighted', 'per_subject_mse1', 'per_subject_mse2'):
        worst = max(worst, float(np.max(np.abs(np.array(a[k]) - np.array(b[k])))))
    assert a['per_subject_n'] == b['per_subject_n'] and a['n_subjects'] == b['n_subjects'] and a['n_frames'] == b['n_frames']
    c = SDM.bootstrap_rmse(sse1.sum(axis=(1, 2)).reshape(S, 1, 1, 3), N.sum(axis=(1, 2)).reshape(S, 1, 1), 2000, 3)
    d = EC.boot_rmse(sse1.sum(axis=(1, 2)), N.sum(axis=(1, 2)), 2000, 3)
    worst = max(worst, abs(c['rmse'] - d['rmse']), abs(c['ci95'][0] - d['ci95'][0]), abs(c['ci95'][1] - d['ci95'][1]))
    assert c['n_subjects'] == d['n_subjects'] and c['n_frames'] == d['n_frames']
    # subject_sse against secondary_dim.subj_sse
    n = int(rng.integers(10, 300))
    e2 = rng.random((n, 3))
    si = rng.integers(0, S, size=n)
    s1, n1 = SDM.subj_sse(e2, si, S)
    s2, n2 = EC.subject_sse(e2, si, S)
    worst = max(worst, float(np.max(np.abs(s1.reshape(S, 3) - s2))), float(np.max(np.abs(n1.reshape(S) - n2))))
print(f'boot_ratio / boot_rmse / subject_sse vs originals: max abs difference {worst:.3e} over 20 random trials')
assert worst < 1e-12, worst   # summation order only: the originals sum (S,2,G,3) in one call
print('OK (identical up to float summation order)')

# boot_double_ratio: with identical denominators it must equal boot_ratio at the same seed; with num == den it is 1
worst2 = 0.0
for trial in range(20):
    S = int(rng.integers(3, 12))
    N = rng.integers(1, 500, size=S).astype(np.float64)
    e = [rng.random((S, 3)) * N[:, None] * 0.1 for _ in range(3)]
    a = EC.boot_ratio(e[0], e[1], N, 2000, 11)
    b = EC.boot_double_ratio(e[0], e[2], e[1], e[2], N, 2000, 11)
    worst2 = max(worst2, abs(a['ratio'] - b['ratio']), abs(a['ci95'][0] - b['ci95'][0]), abs(a['ci95'][1] - b['ci95'][1]))
    c = EC.boot_double_ratio(e[0], e[1], e[0], e[1], N, 500, 5)
    worst2 = max(worst2, abs(c['ratio'] - 1.0), abs(c['ci95'][0] - 1.0), abs(c['ci95'][1] - 1.0))
    assert b['n_subjects'] == a['n_subjects'] and b['n_frames'] == a['n_frames']
print(f'boot_double_ratio vs boot_ratio (shared denominator) and identity: max abs difference {worst2:.3e}')
assert worst2 < 1e-12, worst2
# two-subject rule
r = EC.boot_ratio(e[0][:2], e[1][:2], N[:2], 200, 1)
r['reading'] = 'x'
EC.two_subject_rule(r)
assert r['ci_read'] is False and len(r['per_subject_ratio']) == 2 and r['reading'].startswith('not read')
r3 = EC.boot_ratio(e[0], e[1], N, 200, 1)
EC.two_subject_rule(r3)
assert r3['ci_read'] is True
assert EC.ci_position([0.9, 0.99]) == 'below' and EC.ci_position([0.9, 1.1]) == 'covers' and EC.ci_position([1.01, 1.2]) == 'above'
print('OK two-subject rule and ci_position')
