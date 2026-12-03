#!/usr/bin/env python3
"""make_folds.py - subject-disjoint fold assignment of the matched experiment (PRE_SPEC.md sections 3, 7, 16.2;
Appendix A).

Rule (section 3):
  1. numpy.random.default_rng(20261106).permutation(22) over the sorted subject names;
  2. consecutive pairs of the permutation form groups g0..g10, each sorted by name;
  3. fold f (f = 0..10): test = g_f; validation = g_(f+1 mod 11) U g_(f+2 mod 11) (4 subjects, sorted); training = the
     other 16 (sorted).
Nested training order (section 7, Appendix A): default_rng([20261106, f]).permutation(16) of the fold's sorted training
names; the first k names form the k-subset (k = 2, 4, 8, 16).

Row counts (section 3 table) are usable rows (frames.valid and all three Y finite) of dataset_a7 by the A7 split codes:
ID = A7 codes 0 and 1 (treadmill and level-ground frames that A7 used for training or validation), ramp = A7 code 2,
stair = A7 code 3.  Only frames.npz, meta.json and Y.npy (for the finiteness mask, memory-mapped) are read; no
prediction and no error is computed.

Writes (atomically; refuses to overwrite without --overwrite):
  data/folds.json         keys version ("matched-1"), seed, dataset_created, subjects, permutation, groups, folds
                          [{fold, test, val, train, nested_order, counts {train_id, val_id, test_id, test_ramp,
                          test_stair, nested_id {"2", "4", "8"}}}], rule, created_utc (sort_keys, indent 1)
  data/folds.json.sha256  "<sha256>  folds.json"

Usage (relative paths are relative to exp_revision/matched/, the parent of this script's directory):
  python3 -I -B scripts/make_folds.py [--dataset data/dataset_a7] --out data/folds.json [--overwrite]
Gate C4 (scripts/tests/test_c4_builder.py) compares the output with section 3 and Appendix A of PRE_SPEC.md.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

VERSION = 'matched-1'
N_SUBJECTS = 22
N_TRAIN = 16
NESTED_K = (2, 4, 8)
RULE = ('numpy.random.default_rng(20261106).permutation(22) over the sorted subject names; consecutive pairs of the '
        'permutation form groups g0..g10, each sorted by name; fold f (f = 0..10): test = g_f; validation = '
        'g_(f+1 mod 11) U g_(f+2 mod 11) (4 subjects); training = the other 16. Nested training order: '
        'default_rng([20261106, f]).permutation(16) of the fold\'s sorted training names; the first k form the '
        'k-subset. Row counts: usable rows (valid and finite Y) of dataset_a7; ID = A7 codes 0 and 1, ramp = A7 '
        'code 2, stair = A7 code 3 (PRE_SPEC.md section 3, section 7, Appendix A)')
CHUNK = 1 << 21


def resolve(path):
    """Relative paths are relative to exp_revision/matched/ (MC.BASE)."""
    return path if os.path.isabs(path) else os.path.join(MC.BASE, path)


def usable_mask(dataset, frames):
    """frames.valid & all three Y finite (Y memory-mapped, read in chunks)."""
    Y = np.load(os.path.join(dataset, 'Y.npy'), mmap_mode='r', allow_pickle=False)
    n = Y.shape[0]
    if frames['valid'].shape != (n,):
        raise SystemExit('frames.npz valid has %s rows, Y.npy %d' % (frames['valid'].shape, n))
    fin = np.empty(n, dtype=bool)
    for a in range(0, n, CHUNK):
        fin[a:a + CHUNK] = np.isfinite(np.asarray(Y[a:a + CHUNK])).all(axis=1)
    return frames['valid'].astype(bool) & fin


def assign(subjects, seed=MC.FOLD_SEED, n_folds=MC.N_FOLDS):
    """The fold assignment from the sorted subject names (no data needed).

    Returns (permutation names, groups, list of {fold, test, val, train, nested_order})."""
    subjects = sorted(subjects)
    if len(subjects) != N_SUBJECTS or n_folds * 2 != N_SUBJECTS:
        raise SystemExit('the rule needs 22 subjects and 11 folds, got %d and %d' % (len(subjects), n_folds))
    perm_idx = np.random.default_rng(seed).permutation(N_SUBJECTS)
    perm = [subjects[int(i)] for i in perm_idx]
    groups = [sorted(perm[2 * g:2 * g + 2]) for g in range(n_folds)]
    folds = []
    for f in range(n_folds):
        test = list(groups[f])
        val = sorted(groups[(f + 1) % n_folds] + groups[(f + 2) % n_folds])
        train = sorted(s for s in subjects if s not in test and s not in val)
        if len(train) != N_TRAIN:
            raise SystemExit('fold %d: %d training subjects' % (f, len(train)))
        order = [train[int(i)] for i in np.random.default_rng([seed, f]).permutation(N_TRAIN)]
        folds.append({'fold': f, 'test': test, 'val': val, 'train': train, 'nested_order': order})
    return perm, groups, folds


def subject_counts(frames, usable, subjects):
    """Usable rows per subject name: {'id', 'ramp', 'stair'} (A7 codes {0, 1}, 2, 3)."""
    subj = frames['subj']
    a7 = frames['split']
    num = {s: int(s[2:]) for s in subjects}
    out = {}
    for code_name, codes in (('id', (0, 1)), ('ramp', (2,)), ('stair', (3,))):
        m = usable & np.isin(a7, codes)
        cnt = np.bincount(subj[m].astype(np.int64), minlength=max(num.values()) + 1)
        for s in subjects:
            out.setdefault(s, {})[code_name] = int(cnt[num[s]])
    return out


def build(dataset):
    """folds.json content from the dataset directory (created_utc filled by the caller)."""
    with open(os.path.join(dataset, 'meta.json')) as f:
        meta = json.load(f)
    with np.load(os.path.join(dataset, 'frames.npz'), allow_pickle=False) as z:
        frames = {k: np.asarray(z[k]) for k in ('valid', 'subj', 'split')}
    subjects = sorted(meta['subjects'])
    if subjects != list(meta['subjects']):
        raise SystemExit('meta.subjects is not sorted')
    present = sorted(MC_name(int(s)) for s in np.unique(frames['subj']))
    if present != subjects:
        raise SystemExit('frames.subj subjects %s != meta.subjects %s' % (present, subjects))
    usable = usable_mask(dataset, frames)
    cnt = subject_counts(frames, usable, subjects)
    perm, groups, folds = assign(subjects)

    def tot(names, key):
        return int(sum(cnt[s][key] for s in names))
    for fd in folds:
        fd['counts'] = {'train_id': tot(fd['train'], 'id'), 'val_id': tot(fd['val'], 'id'),
                        'test_id': tot(fd['test'], 'id'), 'test_ramp': tot(fd['test'], 'ramp'),
                        'test_stair': tot(fd['test'], 'stair'),
                        'nested_id': {str(k): tot(fd['nested_order'][:k], 'id') for k in NESTED_K}}
    # every subject: test once, validation twice, training 8 times; one role per fold
    for s in subjects:
        roles = [('test' if s in fd['test'] else 'val' if s in fd['val'] else 'train') for fd in folds]
        if (roles.count('test'), roles.count('val'), roles.count('train')) != (1, 2, 8):
            raise SystemExit('subject %s roles %s' % (s, roles))
    for fd in folds:
        if len(set(fd['test']) | set(fd['val']) | set(fd['train'])) != N_SUBJECTS:
            raise SystemExit('fold %d roles overlap' % fd['fold'])
    sums = {k: sum(fd['counts'][k] for fd in folds) for k in ('test_id', 'test_ramp', 'test_stair')}
    want = {'test_id': int(np.sum(usable & np.isin(frames['split'], (0, 1)))),
            'test_ramp': int(np.sum(usable & (frames['split'] == 2))),
            'test_stair': int(np.sum(usable & (frames['split'] == 3)))}
    if sums != want:
        raise SystemExit('fold sums %s != dataset totals %s' % (sums, want))
    return {'version': VERSION, 'seed': MC.FOLD_SEED, 'dataset_created': meta.get('created'),
            'subjects': subjects, 'permutation': perm, 'groups': groups, 'folds': folds, 'rule': RULE,
            'totals': sums}


def MC_name(num):
    return 'AB%02d' % int(num)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='data/dataset_a7', help='dataset_a7 directory (default data/dataset_a7)')
    ap.add_argument('--out', required=True, help='output folds.json (also writes <out>.sha256)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    dataset, out = resolve(a.dataset), resolve(a.out)
    for p in (out, out + '.sha256'):
        if os.path.exists(p) and not a.overwrite:
            raise SystemExit('%s exists (use --overwrite)' % p)
    obj = build(dataset)
    obj['created_utc'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    MC.write_json_atomic(out, obj, overwrite=a.overwrite)
    MC.write_text_atomic(out + '.sha256', '%s  %s\n' % (MC.sha256_file(out), os.path.basename(out)),
                         overwrite=a.overwrite)
    print('permutation: ' + ' '.join(obj['permutation']))
    print('| fold | test | validation | train ID rows | val ID rows | test ID / ramp / stair rows | nested k = 2 / 4 / 8 |')
    for fd in obj['folds']:
        c = fd['counts']
        print('| %d | %s | %s | %s | %s | %s / %s / %s | %s / %s / %s |' % (
            fd['fold'], ' '.join(fd['test']), ' '.join(fd['val']), format(c['train_id'], ','), format(c['val_id'], ','),
            format(c['test_id'], ','), format(c['test_ramp'], ','), format(c['test_stair'], ','),
            *(format(c['nested_id'][str(k)], ',') for k in NESTED_K)))
    print('sums: test ID %s, ramps %s, stairs %s' % tuple(format(obj['totals'][k], ',')
                                                         for k in ('test_id', 'test_ramp', 'test_stair')))
    print('wrote %s (sha256 %s)' % (out, MC.sha256_file(out)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
