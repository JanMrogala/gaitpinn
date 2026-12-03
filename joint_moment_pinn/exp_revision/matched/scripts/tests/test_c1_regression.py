#!/usr/bin/env python3
"""test_c1_regression.py - gate C1, trainer regression on the old (epoch) path (PRE_SPEC.md sections 6.1, 12 C1, 16.14).

With the row hparam absent, train_matched.py must reproduce camargo/scripts/train.py BITWISE for models A, B, D, G and
G with extra 'all' (plus an early-stopping case of A), on
  (1) synthetic data: synth_npz.py --subjects 8 -> build_dataset.py -> a child with 4 training (AB06 AB09 AB10 AB15),
      2 validation (AB20 AB27) and 2 test subjects (AB07 AB08: ramps code 2, stairs code 3, level/treadmill code 4);
  (2) a real child of dataset_a7 (fold 0 of section 3): code 0 = the first 20,000 usable rows of the first training
      subject's treadmill trials, code 1 = the first 5,000 usable ID rows of the first validation subject, every other
      row -1 (NO test code, so no test number of this experiment can arise), norm from those 20,000 rows
      (make_dataset_a7.norm_stats; the 1e-6 floor of the constant mass/height columns makes the build fit for code
      tests only, as data_loading warns).
Compared (implementation m2): pred_*.npy and idx_*.npy of val, test_primary, test_secondary (bytes, shape, dtype);
the epoch, train_loss and val_rmse columns of curve.csv; best_epoch, epochs_run, stop_reason; every model.pt tensor.
Both trainers run with CAMARGO_TCN_CONV=gemm on the CPU.  Also checked: train_matched.py's metrics.json holds no test
block (they are in test_metrics.json) and its log (stdout + stderr) has no float on any line naming test_level,
test_primary or test_secondary (inference m10).

This module also provides the child builders used by the other gate tests (test_c1b_cadence, test_c2_gb,
test_c3_seeds_resume): synth_child(work), real_child(work), write_config(...), run_trainer(...).

Usage: python3 -I -B scripts/tests/test_c1_regression.py --work DIR [--skip-real] [--jobs N] [--report FILE]
Prints one PASS/FAIL line per comparison and 'C1 PASS' / 'C1 FAIL' last; exit code 0 on PASS.
"""
import sys, os  # noqa: E401
TESTS = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(TESTS)
sys.path.insert(0, TESTS)
sys.path.insert(0, SCRIPTS)  # python -I drops the script dir

import matched_common as MC  # noqa: E402
MC.add_import_paths()

import argparse  # noqa: E402
import concurrent.futures as CF  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402

import numpy as np  # noqa: E402

PY = sys.executable
CAMARGO = MC.CAMARGO_SCRIPTS
TRAIN_PY = os.path.join(CAMARGO, 'train.py')
TRAIN_MATCHED = os.path.join(SCRIPTS, 'train_matched.py')
DATASET_A7 = os.path.join(MC.PROJECT, 'camargo_data', 'dataset_a7')
ARRAYS = ('X.npy', 'Y.npy', 'tau0n.npy', 'Bg.npy', 'w_bw.npy')
TEST_NAMES = ('test_level', 'test_primary', 'test_secondary')
COMPARE_SPLITS = ('val', 'test_primary', 'test_secondary')
FLOAT_RE = re.compile(r'\d+\.\d*|\.\d+|\d[eE][-+]?\d+|(?<![A-Za-z_])(?:nan|inf)(?![A-Za-z_])', re.I)
SYNTH_TRAIN = ('AB06', 'AB09', 'AB10', 'AB15')
SYNTH_VAL = ('AB20', 'AB27')
SYNTH_TEST = ('AB07', 'AB08')
CREATED = '2026-11-06T00:00:00Z'

# tiny configurations of the old path (no val_every_rows): A, B, D, G, G extra all, and A with early stopping
MLP_HP = {'hidden': 32, 'depth': 2, 'lr': 1e-3, 'batch': 512, 'patience': 30, 'max_epochs': 3}
TCN_HP = {'channels': 8, 'levels': 4, 'lr': 1e-3, 'batch': 256, 'patience': 30, 'max_epochs': 3, 'tile_len': 64}
C1_CASES = {
    'A': ('A', MLP_HP),
    'B': ('B', MLP_HP),
    'D': ('D', MLP_HP),
    'G': ('G', TCN_HP),
    'Gall': ('G', dict(TCN_HP, extra='all')),
    'A_es': ('A', dict(MLP_HP, lr=3e-2, patience=1, max_epochs=8)),
}


def say(lines, s):
    print(s, flush=True)
    lines.append(s)


# ---------------------------------------------------------------------------------- child builders
def _fold_split(subjects):
    """Section 3 rule: (test, val, train) names of every fold."""
    perm = np.random.default_rng(MC.FOLD_SEED).permutation(len(subjects))
    names = [subjects[i] for i in perm]
    groups = [sorted(names[2 * g:2 * g + 2]) for g in range(len(names) // 2)]
    out = []
    for f in range(len(groups)):
        test = groups[f]
        val = sorted(groups[(f + 1) % 11] + groups[(f + 2) % 11])
        train = sorted(set(subjects) - set(test) - set(val))
        out.append((test, val, train))
    return out


def _trials(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
        return rows, list(rows[0].keys())


def _write_trials(path, rows, fields, split):
    out = []
    for r in rows:
        r = dict(r)
        a, n = int(r['start_row']), int(r['n_frames'])
        s = split[a:a + n]
        if (s == 0).any():
            r['trial_split'] = 'train'
        elif (s == 4).any():
            r['trial_split'] = 'test_level'
        else:
            codes = {1: 'val', 2: 'test_primary', 3: 'test_secondary'}
            present = [c for c in (1, 2, 3) if (s == c).any()]
            r['trial_split'] = codes[present[0]] if present else 'excluded'
        out.append(r)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)


def _finite_y(parent, n):
    Y = np.load(os.path.join(parent, 'Y.npy'), mmap_mode='r', allow_pickle=False)
    fin = np.zeros(n, dtype=bool)
    for a in range(0, n, 1 << 21):
        fin[a:a + (1 << 21)] = np.isfinite(np.asarray(Y[a:a + (1 << 21)])).all(axis=1)
    return fin


def _norm(parent, rows):
    import make_dataset_a7 as MDA  # camargo, unchanged (norm_stats)
    X = np.load(os.path.join(parent, 'X.npy'), mmap_mode='r', allow_pickle=False)
    sub = np.asarray(X[np.asarray(rows, dtype=np.int64)], dtype=np.float32)
    n, mean, std = MDA.norm_stats(sub, np.ones(sub.shape[0], dtype=bool))
    return {'mean': mean.tolist(), 'std': std.tolist(), 'n_frames': int(n),
            'definition': 'test child: mean and ddof-0 std of the code-0 usable rows (make_dataset_a7.norm_stats)'}


def write_child(parent, child, frames, split, norm, note, link_abs=True):
    """A child directory: links to the parent's arrays, frames.npz with `split`, trials.csv, meta.json."""
    if os.path.exists(child):
        shutil.rmtree(child)
    tmp = child + '.partial'
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    fr = dict(frames)
    fr['split'] = split.astype(np.int8)
    np.savez(os.path.join(tmp, 'frames.npz'), **fr)
    rows, fields = _trials(os.path.join(parent, 'trials.csv'))
    _write_trials(os.path.join(tmp, 'trials.csv'), rows, fields, split)
    for name in ARRAYS:
        os.symlink(os.path.realpath(os.path.join(parent, name)), os.path.join(tmp, name))
    with open(os.path.join(parent, 'meta.json')) as f:
        meta = json.load(f)
    meta['norm'] = norm
    meta['created'] = CREATED + '+' + os.path.basename(child)
    meta['child_digest'] = 'test-child-' + os.path.basename(child)
    meta['test_child'] = note
    with open(os.path.join(tmp, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    os.rename(tmp, child)
    return child


def synth_child(work, name='synth_child', train=SYNTH_TRAIN, val=SYNTH_VAL, test=SYNTH_TEST, train_rows=None):
    """Synthetic dataset (synth_npz --subjects 8 -> build_dataset) and a child of it (built once per name).

    Codes: rows that the build excluded stay -1; otherwise ID rows (treadmill, level ground) of training subjects 0,
    of validation subjects 1, of test subjects 4; ramp rows of test subjects 2, stair rows 3; all else -1.
    train_rows: optional callable(usable code-0 rows) -> the rows kept as code 0 (others -1), for C1b."""
    base = os.path.join(work, 'synth')
    ds = os.path.join(base, 'ds')
    if not os.path.exists(os.path.join(ds, 'meta.json')):
        os.makedirs(base, exist_ok=True)
        npz = os.path.join(base, 'npz')
        if os.path.exists(npz):
            shutil.rmtree(npz)
        subprocess.run([PY, '-I', '-B', os.path.join(CAMARGO, 'synth_npz.py'), '--out', npz, '--subjects', '8'],
                       check=True, capture_output=True, cwd=base)
        subprocess.run([PY, '-I', '-B', os.path.join(CAMARGO, 'build_dataset.py'), '--npz-root', npz, '--out', ds,
                        '--created', CREATED, '--workers', '2'], check=True, capture_output=True, cwd=base)
    child = os.path.join(base, name)
    if os.path.exists(os.path.join(child, 'meta.json')):
        return child
    with np.load(os.path.join(ds, 'frames.npz'), allow_pickle=False) as z:
        frames = {k: np.array(z[k]) for k in z.files}
    n = frames['split'].size
    subj = np.array(['AB%02d' % s for s in frames['subj']])
    mode = frames['mode']
    keep = frames['split'] != -1
    idm = (mode == 0) | (mode == 1)
    split = np.full(n, -1, dtype=np.int8)
    split[keep & idm & np.isin(subj, train)] = 0
    split[keep & idm & np.isin(subj, val)] = 1
    split[keep & idm & np.isin(subj, test)] = 4
    split[keep & (mode == 2) & np.isin(subj, test)] = 2
    split[keep & (mode == 3) & np.isin(subj, test)] = 3
    usable = frames['valid'].astype(bool) & _finite_y(ds, n)
    if train_rows is not None:
        tr = np.flatnonzero(usable & (split == 0))
        kept = np.asarray(train_rows(tr), dtype=np.int64)
        drop = np.setdiff1d(np.flatnonzero(split == 0), kept)
        split[drop] = -1
    norm = _norm(ds, np.flatnonzero(usable & (split == 0)))
    return write_child(ds, child, frames, split, norm,
                       'synthetic child: train %s, val %s, test %s' % (list(train), list(val), list(test)))


def real_child(work, n_train=20000, n_val=5000):
    """Section 12 C1 real child of dataset_a7 (fold 0; codes 0, 1, -1 only; built once)."""
    child = os.path.join(work, 'real_child_f00')
    if os.path.exists(os.path.join(child, 'meta.json')):
        return child
    with open(os.path.join(DATASET_A7, 'meta.json')) as f:
        meta = json.load(f)
    subjects = sorted(meta['subjects'])
    test, val, train = _fold_split(subjects)[0]
    if test != ['AB07', 'AB15'] or val != ['AB14', 'AB16', 'AB18', 'AB28']:
        raise AssertionError('fold 0 differs from PRE_SPEC section 3: test %s val %s' % (test, val))
    with np.load(os.path.join(DATASET_A7, 'frames.npz'), allow_pickle=False) as z:
        frames = {k: np.array(z[k]) for k in z.files}
    n = frames['split'].size
    usable = frames['valid'].astype(bool) & _finite_y(DATASET_A7, n)
    a7 = frames['split']
    idrows = usable & ((a7 == 0) | (a7 == 1))
    t_subj = int(train[0][2:])
    v_subj = int(val[0][2:])
    tr = np.flatnonzero(idrows & (frames['subj'] == t_subj) & (frames['mode'] == 0))[:n_train]
    va = np.flatnonzero(idrows & (frames['subj'] == v_subj))[:n_val]
    if tr.size != n_train or va.size != n_val:
        raise AssertionError('real child: %d training / %d validation rows available' % (tr.size, va.size))
    split = np.full(n, -1, dtype=np.int8)
    split[tr] = 0
    split[va] = 1
    norm = _norm(DATASET_A7, tr)
    return write_child(DATASET_A7, child, frames, split, norm,
                       'C1 real child: fold 0, code 0 = first %d usable treadmill rows of %s, code 1 = first %d '
                       'usable ID rows of %s, no test code' % (n_train, train[0], n_val, val[0]))


# ---------------------------------------------------------------------------------- running
def write_config(path, model, hp, dataset, out, seed=0, run_name=None, extra_keys=None):
    cfg = {'run_name': run_name or os.path.basename(out), 'model': model, 'seed': seed, 'config_id': 'test',
           'hparams': hp, 'dataset': dataset, 'out': out}
    cfg.update(extra_keys or {})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(cfg, f, indent=1)
    return path


def run_trainer(script, cfg, out, device='cpu', env_extra=None, threads=2, extra_args=()):
    """Run a trainer as a subprocess (python -I -B -u); stdout+stderr to OUT/stdout.txt; returns the exit code."""
    env = dict(os.environ, CAMARGO_TCN_CONV='gemm', PYTHONHASHSEED='0')
    for k in ('CAMARGO_TRAIN_STOP_AFTER_EPOCH', 'CAMARGO_TRAIN_STOP_AFTER_CHECK', 'CAMARGO_TEST_VAL_SEQUENCE',
              'CAMARGO_TEST_TRACE_DIR'):
        env.pop(k, None)
    env.update(env_extra or {})
    os.makedirs(out, exist_ok=True)
    cmd = [PY, '-I', '-B', '-u', script, '--config', cfg, '--out', out, '--device', device,
           '--threads', str(threads)] + list(extra_args)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=os.path.dirname(script))
    with open(os.path.join(out, 'stdout.txt'), 'a') as f:
        f.write('$ %s\n%s\n--- stderr ---\n%s\n--- rc %d ---\n' % (' '.join(cmd), r.stdout, r.stderr, r.returncode))
    return r.returncode


def log_float_violations(path):
    """Lines of a log that name a test split and carry a float."""
    bad = []
    with open(path) as f:
        for line in f:
            if any(t in line for t in TEST_NAMES) and FLOAT_RE.search(line):
                bad.append(line.rstrip())
    return bad


def npy(path):
    return np.load(path, allow_pickle=False)


def same_array(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def same_state(pa, pb):
    import torch
    a = torch.load(pa, map_location='cpu', weights_only=True)
    b = torch.load(pb, map_location='cpu', weights_only=True)
    if list(a) != list(b):
        return False
    return all(a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a)


def curve_cols(path, cols):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [tuple(r[c] for c in cols) for r in rows]


def compare_c1(ref, new, label, lines):
    ok = True
    for s in COMPARE_SPLITS:
        for kind in ('idx', 'pred'):
            same = same_array(npy(os.path.join(ref, '%s_%s.npy' % (kind, s))),
                              npy(os.path.join(new, '%s_%s.npy' % (kind, s))))
            ok &= same
            if not same:
                say(lines, 'FAIL C1 %s %s_%s differs' % (label, kind, s))
    cr = curve_cols(os.path.join(ref, 'curve.csv'), ('epoch', 'train_loss', 'val_rmse'))
    cn = curve_cols(os.path.join(new, 'curve.csv'), ('epoch', 'train_loss', 'val_rmse'))
    ok &= cr == cn
    if cr != cn:
        say(lines, 'FAIL C1 %s curve.csv epoch/train_loss/val_rmse differ' % label)
    with open(os.path.join(ref, 'metrics.json')) as f:
        mr = json.load(f)
    with open(os.path.join(new, 'metrics.json')) as f:
        mn = json.load(f)
    for k in ('best_epoch', 'epochs_run', 'stop_reason'):
        if mr.get(k) != mn.get(k):
            ok = False
            say(lines, 'FAIL C1 %s metrics %s %r != %r' % (label, k, mr.get(k), mn.get(k)))
    st = same_state(os.path.join(ref, 'model.pt'), os.path.join(new, 'model.pt'))
    ok &= st
    if not st:
        say(lines, 'FAIL C1 %s model.pt tensors differ' % label)
    # blinding: no test block in metrics.json; test blocks in test_metrics.json; no float on a test-split log line
    with open(os.path.join(new, 'test_metrics.json')) as f:
        tm = json.load(f)
    blind = (not any(s in mn for s in TEST_NAMES)) and all(s in tm for s in TEST_NAMES) \
        and mn.get('cadence') == 'epoch'
    viol = log_float_violations(os.path.join(new, 'stdout.txt'))
    ok &= blind and not viol
    if not blind:
        say(lines, 'FAIL C1 %s test blocks not confined to test_metrics.json' % label)
    for v in viol[:5]:
        say(lines, 'FAIL C1 %s log line with a test-split name and a float: %s' % (label, v))
    say(lines, '%s C1 %s: pred/idx (%s), curve epoch/train_loss/val_rmse (%d epochs), best_epoch %s, epochs_run %s, '
               'stop_reason %s, model.pt, test blocks only in test_metrics.json, log without test floats'
        % ('PASS' if ok else 'FAIL', label, ', '.join(COMPARE_SPLITS), len(cn), mn.get('best_epoch'),
           mn.get('epochs_run'), mn.get('stop_reason')))
    return ok


def run_pair(work, data_tag, dataset, case, threads):
    model, hp = C1_CASES[case]
    outs = {}
    rcs = {}
    for tag, script in (('train_py', TRAIN_PY), ('matched', TRAIN_MATCHED)):
        out = os.path.join(work, 'c1', data_tag, '%s_%s' % (case, tag))
        if os.path.exists(out):
            shutil.rmtree(out)
        cfg = write_config(os.path.join(work, 'c1', data_tag, 'cfg', '%s.json' % case), model, hp, dataset, out,
                           run_name='c1_%s_%s' % (data_tag, case))
        rcs[tag] = run_trainer(script, cfg, out, threads=threads)
        outs[tag] = out
    return case, outs, rcs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--work', required=True, help='scratch directory (children, runs)')
    ap.add_argument('--skip-real', action='store_true', help='synthetic data only')
    ap.add_argument('--jobs', type=int, default=3, help='parallel trainer pairs (real data: about 4 GB each)')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--report', help='also write the PASS/FAIL lines here')
    a = ap.parse_args(argv)
    work = os.path.abspath(a.work)
    os.makedirs(work, exist_ok=True)
    lines = []
    all_ok = True
    data = [('synth', synth_child(work))]
    if not a.skip_real:
        data.append(('real', real_child(work)))
    for tag, ds in data:
        say(lines, 'C1 data %s: %s' % (tag, ds))
        with CF.ThreadPoolExecutor(max_workers=a.jobs if tag == 'real' else max(a.jobs, 6)) as ex:
            futs = [ex.submit(run_pair, work, tag, ds, case, a.threads) for case in C1_CASES]
            for fu in futs:
                case, outs, rcs = fu.result()
                if any(rc != 0 for rc in rcs.values()):
                    say(lines, 'FAIL C1 %s %s: exit codes %s (see %s)' % (tag, case, rcs, outs))
                    all_ok = False
                    continue
                all_ok &= compare_c1(outs['train_py'], outs['matched'], '%s %s' % (tag, case), lines)
    say(lines, 'C1 %s' % ('PASS' if all_ok else 'FAIL'))
    if a.report:
        MC.write_text_atomic(a.report, '\n'.join(lines) + '\n', overwrite=True)
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
