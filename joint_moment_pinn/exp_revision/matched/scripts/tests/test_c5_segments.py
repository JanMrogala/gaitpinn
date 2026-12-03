#!/usr/bin/env python3
"""test_c5_segments.py - gate C5 "segment inputs" (PRE_SPEC.md section 12 C5; sections 5.2, 5.3, 16.3, 16.4).

Parts (one PASS/FAIL line per check; exit status 1 if any check fails):
  real       on the built children in data/folds:
             - the 29 columns of seg_table.npz match section 5.2 (names and order parsed from PRE_SPEC.md, the 9 dropped
               names, the SD > 1e-9 rule) and their values equal an independent recomputation from
               exp_pde_pinn/data/pde_aux/segment_params.npz (fixed body/joint indices as scripts_synthesis/check_segment.py);
             - seg identical in all 77 children, seg_table identical within a fold; dtypes and shapes of 16.3;
             - 'segperm' is a derangement over the fold's 16 training subjects only (no fixed point, a bijection onto the
               training subjects, reproduced by an independent draw of the 5.3 rule), validation, test and every other
               row unchanged, and every segperm row is the seg row of its perm_source;
             - through data_loading_matched.MatchedDataset (the trainer's loader): the gathered 'seg' columns are
               constant within each subject and equal the subject's table row on every usable code-0 row; the 'seg'
               (and 'segperm') statistics equal the frame-weighted mean and ddof-0 std over the usable code-0 rows of a
               per-row float64 reference (11 base children and one diversity child).
             If data_loading_matched.py is missing, a minimal stand-in gather (frames.subj -> table row) is used and
             the line says so.
  synthetic  an AS run equals an A run on a materialised X with the 29 standardised columns appended, bitwise
             (predictions, curve.csv, model.pt), and likewise ASP (segperm) - on the synthetic tree of test_c4_builder
             (needs train_matched.py and data_loading_matched.py; SKIP lines otherwise).

No Y error or test metric of real data is computed.  Usage:
  python3 -I -B scripts/tests/test_c5_segments.py [--part real|synthetic|all]
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
for _p in (SCRIPTS, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()

SPEC = os.path.join(MC.BASE, 'PRE_SPEC.md')
SEG_NPZ = os.path.join(MC.PROJECT, 'exp_pde_pinn', 'data', 'pde_aux', 'segment_params.npz')
PY = [sys.executable, '-I', '-B']
RESULTS = []


def check(cond, what):
    RESULTS.append(bool(cond))
    print('%s %s' % ('PASS' if cond else 'FAIL', what), flush=True)
    return bool(cond)


def skip(what):
    print('SKIP %s' % what, flush=True)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


# ------------------------------------------------------------------------------------------------ references
def spec_columns():
    """(kept, dropped) name lists parsed from PRE_SPEC.md section 5.2."""
    txt = open(SPEC).read()
    s = txt[txt.index('### 5.2 Segment-property vector'):txt.index('### 5.3 Permuted-segment control')]
    drop = s[s.index('Dropped as constant:') + len('Dropped as constant:'):s.index('- Kept, in this order')]
    drop = [w.strip().rstrip('.') for w in re.split(r',|\band\b', ' '.join(drop.split())) if w.strip()]
    kept = s[s.index('principal inertias):') + len('principal inertias):'):s.index('**Measured facts**')]
    kept = [w.strip().rstrip('.') for w in ' '.join(kept.split()).split(',') if w.strip()]
    return kept, drop


def ref_segment_values():
    """Independent recomputation (check_segment.py indices): names (38,), values (22, 38) float64, subjects."""
    z = load(SEG_NPZ)
    bodies = {'pelvis': 0, 'femur_r': 1, 'tibia_r': 2, 'calcn_r': 4}
    cols, names = [], []
    for n, b in bodies.items():
        cols.append(z['body_mass'][:, b]); names.append(n + '_mass')  # noqa: E702
        for k in range(3):
            cols.append(z['body_com'][:, b, k]); names.append('%s_com%s' % (n, 'xyz'[k]))  # noqa: E702
        for k in range(3):
            cols.append(z['body_inertia'][:, b, k]); names.append('%s_I%s' % (n, 'xyz'[k]))  # noqa: E702
    for j, n in ((1, 'hip_r'), (3, 'ankle_r'), (5, 'mtp_r')):
        for k in range(3):
            cols.append(z['joint_parent_offset'][:, j, k]); names.append('off_%s_%s' % (n, 'xyz'[k]))  # noqa: E702
    cols.append(z['spline_scale'][:, 0]); names.append('knee_spline_scale')  # noqa: E702
    return names, np.stack(cols, 1), [str(s) for s in z['subjects']]


def ref_derangement(f, n=16):
    rng = np.random.default_rng([20261106, 99, f])
    while True:
        p = rng.permutation(n)
        if (p != np.arange(n)).all():
            return p


def ref_stats(table, subj_of_rows, subjects_num):
    """Per-row float64 reference: mean and ddof-0 std over the rows (row r carries table[subject of r])."""
    pos = np.searchsorted(subjects_num, subj_of_rows)
    s1 = np.zeros(table.shape[1])
    for a in range(0, pos.size, 1 << 20):
        s1 += table[pos[a:a + (1 << 20)]].astype(np.float64).sum(axis=0)
    mean = s1 / pos.size
    s2 = np.zeros(table.shape[1])
    for a in range(0, pos.size, 1 << 20):
        d = table[pos[a:a + (1 << 20)]].astype(np.float64) - mean
        s2 += (d * d).sum(axis=0)
    return mean, np.maximum(np.sqrt(s2 / pos.size), 1e-6)


# ------------------------------------------------------------------------------------------------ real part
def part_real():
    data = os.path.join(MC.MATCHED, 'data')
    out = os.path.join(data, 'folds')
    folds = json.load(open(os.path.join(data, 'folds.json')))
    meta_subjects = folds['subjects']
    nums = np.array([int(s[2:]) for s in meta_subjects], dtype=np.int16)
    kept_spec, drop_spec = spec_columns()
    names, vals, subs = ref_segment_values()
    keep = vals.std(axis=0) > 1e-9
    check(len(kept_spec) == 29 and len(drop_spec) == 9, 'spec 5.2 parsed: 29 kept, 9 dropped names')
    check([n for n, k in zip(names, keep) if k] == kept_spec and [n for n, k in zip(names, keep) if not k] == drop_spec,
          'SD > 1e-9 rule on segment_params.npz keeps exactly the 5.2 columns in order and drops the 9 named')
    check(subs == meta_subjects, 'segment_params subject order = meta.subjects')
    ref = vals[:, keep].astype(np.float32)
    children = [MC.child_name(f) for f in range(11)] + [MC.child_name(f, c) for f in range(11) for c in MC.DIV_CELLS]
    tabs = {c: load(os.path.join(out, c, 'seg_table.npz')) for c in children}
    t0 = tabs['f00']
    check(sorted(t0) == sorted(['subjects', 'columns', 'seg', 'segperm', 'perm_source'])
          and t0['subjects'].dtype == np.int16
          and t0['subjects'].shape == (22,) and t0['columns'].dtype.kind == 'U' and t0['columns'].shape == (29,)
          and t0['seg'].dtype == np.float32 and t0['seg'].shape == (22, 29) and t0['segperm'].dtype == np.float32
          and t0['segperm'].shape == (22, 29) and t0['perm_source'].dtype == np.int16 and t0['perm_source'].shape == (22,),
          'seg_table.npz keys, dtypes and shapes as 16.3')
    check(all(list(t['columns']) == kept_spec and np.array_equal(t['subjects'], nums) for t in tabs.values()),
          'columns = 5.2 order and subjects = ascending subject numbers in all 77 children')
    check(all(np.array_equal(t['seg'], ref) for t in tabs.values()), 'seg values = segment_params.npz (float32) in all 77')
    same_fold = all(all(np.array_equal(tabs[MC.child_name(f, c)][k], tabs[MC.child_name(f)][k])
                        for k in ('segperm', 'perm_source') for c in MC.DIV_CELLS) for f in range(11))
    check(same_fold, 'segperm and perm_source identical within each fold')
    ok_der, ok_other, ok_rows, ok_draw = True, True, True, True
    for F in folds['folds']:
        t = tabs[MC.child_name(F['fold'])]
        tr = [int(s[2:]) for s in F['train']]
        pos = {int(n): i for i, n in enumerate(nums)}
        src = {int(nums[i]): int(t['perm_source'][i]) for i in range(22)}
        ok_der &= sorted(src[s] for s in tr) == sorted(tr) and all(src[s] != s for s in tr)
        ok_other &= all(src[int(n)] == int(n) and np.array_equal(t['segperm'][pos[int(n)]], t['seg'][pos[int(n)]])
                        for n in nums if int(n) not in tr)
        ok_rows &= all(np.array_equal(t['segperm'][pos[int(n)]], t['seg'][pos[src[int(n)]]]) for n in nums)
        p = ref_derangement(F['fold'])
        ok_draw &= all(src[tr[i]] == tr[p[i]] for i in range(16))
    check(ok_der, 'segperm: a derangement over the 16 training subjects (bijection, no fixed point) in every fold')
    check(ok_other, 'segperm: validation, test (and any other) subjects keep their true vectors')
    check(ok_rows, 'segperm: every row is the seg row of its perm_source')
    check(ok_draw, 'segperm: reproduced by an independent draw of default_rng([20261106, 99, f]) without fixed point')
    # loader statistics and per-subject constancy
    try:
        import data_loading_matched as DLM
        have = True
    except ImportError:
        have = False
    if not have:
        skip('data_loading_matched.py not present: loader checks use a stand-in gather')
    for name in [MC.child_name(f) for f in range(11)] + ['f03_k2V']:
        d = os.path.join(out, name)
        if have:
            ds = DLM.load_dataset(d)
            rows = ds.indices('train').astype(np.int64)
            subj_rows = ds.frames['subj'][rows]
        else:
            fr = load(os.path.join(d, 'frames.npz'))
            Y = np.load(os.path.join(d, 'Y.npy'), mmap_mode='r')
            fin = np.isfinite(np.asarray(Y)).all(axis=1)
            rows = np.flatnonzero((fr['split'] == 0) & fr['valid'] & fin)
            subj_rows = fr['subj'][rows]
        t = tabs[name]
        const = True
        for a in range(0, rows.size, 1 << 20):
            r = rows[a:a + (1 << 20)]
            if have:
                g = ds.extra_raw(r, 'seg')
            else:
                g = t['seg'][np.searchsorted(t['subjects'], subj_rows[a:a + (1 << 20)])]
            const &= bool(np.array_equal(g, t['seg'][np.searchsorted(t['subjects'], subj_rows[a:a + (1 << 20)])]))
        for xs in ('seg', 'segperm'):
            mean_ref, std_ref = ref_stats(t[xs], subj_rows, t['subjects'])
            if have:
                mean, std = ds.extra_stats(xs)
            else:
                mean, std = mean_ref.astype(np.float32), std_ref.astype(np.float32)
            # float32 statistics within one float32 ulp of the float64 per-row reference (summation order differs)
            m32, s32 = mean_ref.astype(np.float32), std_ref.astype(np.float32)
            ok = (mean.dtype == np.float32 and std.dtype == np.float32 and mean.shape == (29,) and std.shape == (29,)
                  and bool(np.all(np.abs(mean - m32) <= np.spacing(np.abs(m32))))
                  and bool(np.all(np.abs(std - s32) <= np.spacing(np.abs(s32)))))
            check(ok and (xs != 'seg' or const), '%s: %s%s statistics = frame-weighted mean and ddof-0 std over %d '
                  'usable code-0 rows%s' % (name, xs, ' constant within subject and' if xs == 'seg' else '', rows.size,
                                            '' if have else ' (stand-in loader)'))


# ------------------------------------------------------------------------------------------------ synthetic part
def materialise(child, out, xs, stats):
    """A dataset whose X holds the child's raw X with the raw seg/segperm columns appended and whose meta.norm holds the
    child's norm followed by the loader's (float32) segment statistics; other arrays linked."""
    os.makedirs(out)
    fr = load(os.path.join(child, 'frames.npz'))
    t = load(os.path.join(child, 'seg_table.npz'))
    X = np.load(os.path.join(child, 'X.npy'))
    seg = t[xs][np.searchsorted(t['subjects'], fr['subj'])]
    np.save(os.path.join(out, 'X.npy'), np.concatenate([X, seg], axis=1).astype(np.float32))
    for n in ('Y.npy', 'tau0n.npy', 'Bg.npy', 'w_bw.npy'):
        os.symlink(os.path.realpath(os.path.join(child, n)), os.path.join(out, n))
    shutil.copy(os.path.join(child, 'frames.npz'), out)
    shutil.copy(os.path.join(child, 'trials.csv'), out)
    m = json.load(open(os.path.join(child, 'meta.json')))
    mean, std = stats
    m['norm'] = dict(m['norm'], mean=m['norm']['mean'] + [float(v) for v in mean],
                     std=m['norm']['std'] + [float(v) for v in std])
    m['feature_names'] = m['feature_names'] + ['seg_%s' % c for c in t['columns']]
    json.dump(m, open(os.path.join(out, 'meta.json'), 'w'), indent=1)


def run_train(cfg, path, out):
    json.dump(cfg, open(path, 'w'), indent=1)
    env = dict(os.environ, CAMARGO_TCN_CONV='gemm')
    r = subprocess.run(PY + [os.path.join(SCRIPTS, 'train_matched.py'), '--config', path, '--device', 'cpu',
                             '--threads', '2'], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
    return r.returncode == 0


def same_run(a, b):
    ok = True
    for s in ('val', 'test_primary', 'test_secondary', 'test_level'):
        ok &= np.array_equal(np.load(os.path.join(a, 'pred_%s.npy' % s)), np.load(os.path.join(b, 'pred_%s.npy' % s)))
        ok &= np.array_equal(np.load(os.path.join(a, 'idx_%s.npy' % s)), np.load(os.path.join(b, 'idx_%s.npy' % s)))
    ca = [ln.split(',') for ln in open(os.path.join(a, 'curve.csv')).read().splitlines()]
    cb = [ln.split(',') for ln in open(os.path.join(b, 'curve.csv')).read().splitlines()]
    h = ca[0]
    cols = [h.index(c) for c in ('rows_seen', 'steps', 'train_loss', 'val_rmse') if c in h]
    ok &= len(ca) == len(cb) and all([r[i] for i in cols] == [q[i] for i in cols] for r, q in zip(ca, cb))
    import torch
    ma = torch.load(os.path.join(a, 'model.pt'), weights_only=True)
    mb = torch.load(os.path.join(b, 'model.pt'), weights_only=True)
    sa = ma.get('state_dict', ma) if isinstance(ma, dict) else ma
    sb = mb.get('state_dict', mb) if isinstance(mb, dict) else mb
    tens_a = {k: v for k, v in sa.items() if hasattr(v, 'shape')}
    tens_b = {k: v for k, v in sb.items() if hasattr(v, 'shape')}
    ok &= sorted(tens_a) == sorted(tens_b) and all(torch.equal(tens_a[k], tens_b[k]) for k in tens_a)
    return ok, len(ca) - 1


def part_synthetic():
    if not (os.path.exists(os.path.join(SCRIPTS, 'train_matched.py'))
            and os.path.exists(os.path.join(SCRIPTS, 'data_loading_matched.py'))):
        skip('synthetic AS/ASP vs materialised-X A runs: train_matched.py or data_loading_matched.py not present')
        return
    import test_c4_builder as C4
    import data_loading_matched as DLM
    td = tempfile.mkdtemp(prefix='c5synth_')
    try:
        root = os.path.join(td, 'data')
        os.makedirs(root)
        ds = C4.make_synth(root)
        fpath = os.path.join(root, 'folds.json')
        r1 = subprocess.run(PY + [os.path.join(SCRIPTS, 'make_folds.py'), '--dataset', ds, '--out', fpath],
                            capture_output=True, text=True)
        r2 = subprocess.run(PY + [os.path.join(SCRIPTS, 'build_children.py'), '--folds', fpath, '--dataset', ds,
                                  '--segments', SEG_NPZ, '--out-dir', os.path.join(root, 'folds'), '--created',
                                  '2026-01-02T03:04:05Z', '--only', 'f00', '--workers', '1'],
                            capture_output=True, text=True)
        check(r1.returncode == 0 and r2.returncode == 0, 'synthetic: folds and child f00 built')
        child = os.path.join(root, 'folds', 'f00')
        dsm = DLM.load_dataset(child)
        hp = {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 512, 'wd': 1e-5, 'val_every_rows': 5000,
              'patience_checks': 3, 'max_checks': 5}
        for arm, xs in (('AS', 'seg'), ('ASP', 'segperm')):
            mat = os.path.join(root, 'mat_' + xs)
            materialise(child, mat, xs, dsm.extra_stats(xs))
            exp = {'name': 'matched-1', 'stage': 'c5', 'fold': 0, 'cell': None, 'seed': 0, 'write_wrench': False}
            ca = {'run_name': 'c5_%s' % arm, 'arm': arm, 'model': 'A', 'seed': 0, 'config_id': 'h32_d2',
                  'hparams': dict(hp, extra=xs), 'dataset': child, 'out': os.path.join(td, 'runs', arm),
                  'experiment': dict(exp, arm=arm)}
            cb = {'run_name': 'c5_A_on_%s' % xs, 'arm': 'A', 'model': 'A', 'seed': 0, 'config_id': 'h32_d2',
                  'hparams': dict(hp), 'dataset': mat, 'out': os.path.join(td, 'runs', 'A_' + xs),
                  'experiment': dict(exp, arm='A')}
            ok_a = run_train(ca, os.path.join(td, 'cfg_%s.json' % arm), ca['out'])
            ok_b = run_train(cb, os.path.join(td, 'cfg_A_%s.json' % xs), cb['out'])
            if not (ok_a and ok_b):
                check(False, 'synthetic: %s and materialised-X A runs complete' % arm)
                continue
            same, n_checks = same_run(ca['out'], cb['out'])
            check(same, 'synthetic: %s run = A run on X with the 29 standardised %s columns appended, bitwise '
                        '(predictions of 4 splits, curve.csv over %d checks, model.pt)' % (arm, xs, n_checks))
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', choices=('real', 'synthetic', 'all'), default='all')
    a = ap.parse_args(argv)
    if a.part in ('synthetic', 'all'):
        part_synthetic()
    if a.part in ('real', 'all'):
        part_real()
    n_fail = RESULTS.count(False)
    print('C5 %s: %d checks, %d failed' % ('PASS' if n_fail == 0 else 'FAIL', len(RESULTS), n_fail))
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
