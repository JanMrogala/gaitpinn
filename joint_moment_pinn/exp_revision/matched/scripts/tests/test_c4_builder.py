#!/usr/bin/env python3
"""test_c4_builder.py - gate C4 "builder and folds" (PRE_SPEC.md section 12 C4; sections 3, 4, 7, 16.2, 16.3, App. A).

Parts (each prints one PASS/FAIL line per check; exit status 1 if any check fails):
  synthetic  a synthetic 22-subject dataset in the dataset_a7 layout (built here, small V and block length) runs through
             make_folds.py and build_children.py (all 77 children, the A7-split check child and the smoke child); the
             generic child checks below run on it, plus unit checks of the block rule.
  real       data/folds.json against section 3 and Appendix A of PRE_SPEC.md (parsed from the document), the built
             children in data/folds (generic checks, V = 450,000, block 1,000, sums 912,211 / 472,312 / 5,725,988),
             a child with the A7 split unchanged (built into a temporary directory) reproducing dataset_a7 meta.norm
             bitwise and its split counts, the G context test, and the smoke child data/smoke/f00_notest.

Generic child checks (every child): the 5 relative links; SHA256SUMS; child_digest recomputed by an independent
implementation; frames arrays other than split equal the dataset's; codes in {0..4, -1}, -1 on every unusable row;
each subject one role (code 0 only training subjects, code 1 exactly the validation subjects, codes 2-4 only test
subjects); base codes equal an independent recomputation; counts in meta; trial_split by an independent per-trial loop;
diversity cells: exactly V usable code-0 rows (indices('train')), q per subject, q_tm and q_lg per subject and mode,
the first k nested subjects (S2 in S4 in S8 in S16), selected rows equal an independent list-based implementation of
the block rule, the base fold's norm, codes 1-4 as in the base child; kNall cells hold every usable ID row of the k
subjects; children unique by created and child_digest; MANIFEST consistent; the compressed frames.npz loads identically
to an uncompressed copy; base norm reproduces make_dataset_a7.norm_stats.

No prediction, Y error or test metric is computed: Y is read only for its finiteness mask (usable rows); the G context
test compares predictions of a randomly initialised network for training rows only.

Usage:  python3 -I -B scripts/tests/test_c4_builder.py [--part synthetic|real|all] [--keep DIR]
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
for _p in (SCRIPTS, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import build_children as BC  # noqa: E402
import make_dataset_a7 as MD  # noqa: E402

PY = [sys.executable, '-I', '-B']
SPEC = os.path.join(MC.BASE, 'PRE_SPEC.md')
CELLS = {'k2V': (2, 'V'), 'k4V': (4, 'V'), 'k8V': (8, 'V'), 'k16V': (16, 'V'), 'k4all': (4, 'all'),
         'k8all': (8, 'all')}
ARRAYS = ('X.npy', 'Y.npy', 'tau0n.npy', 'Bg.npy', 'w_bw.npy')
FILES4 = ('frames.npz', 'trials.csv', 'meta.json', 'seg_table.npz')
NAMES = {0: 'train', 1: 'val', 2: 'test_primary', 3: 'test_secondary', 4: 'test_level', -1: 'excluded'}
REAL_SEG = os.path.join(MC.PROJECT, 'exp_pde_pinn', 'data', 'pde_aux', 'segment_params.npz')

RESULTS = []


def check(cond, what):
    RESULTS.append(bool(cond))
    print('%s %s' % ('PASS' if cond else 'FAIL', what), flush=True)
    return bool(cond)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
    return r


# ================================================================================================ synthetic dataset
def make_synth(root, seed=7):
    """A synthetic dataset_a7-layout directory root/dataset_a7 with the 22 real subject names, every mode, invalid rows
    at trial ends and inside trials, some valid rows with non-finite Y, A7-style codes (idle -> -1, transitions -> -1),
    stance runs.  Returns its path."""
    rng = np.random.default_rng(seed)
    real_meta = json.load(open(os.path.join(MC.MATCHED, 'data', 'dataset_a7', 'meta.json')))
    subjects = list(real_meta['subjects'])
    labels = list(real_meta['labels'])
    lab = {n: i for i, n in enumerate(labels)}
    val_subj = ('AB10', 'AB15', 'AB20', 'AB27')
    trials, frames = [], {k: [] for k in ('valid', 'stance', 'subj', 'mode', 'cond', 'label_id', 'trial_id', 'split')}
    start = 0
    for s in subjects:
        snum = int(s[2:])
        plan = ([('treadmill', 0, 1100 + int(rng.integers(0, 300)))] * 2 + [('levelground', 1, 500 + int(rng.integers(0, 200)))] * 3
                + [('ramp', 2, 420)] * 2 + [('stair', 3, 380)] * 2)
        for j, (mname, mcode, n) in enumerate(plan):
            t = len(trials)
            valid = np.ones(n, bool)
            valid[:20] = False
            valid[-20:] = False
            g = int(rng.integers(100, n - 140))
            valid[g:g + 15] = False
            lab_ids = np.full(n, -1, np.int16)
            split = np.full(n, -1, np.int8)
            if mcode in (0, 1):
                if mcode == 1:
                    lab_ids[:] = lab['walk']
                    lab_ids[30:60] = lab['stand']
                    lab_ids[-60:-40] = lab['idle']
                code = 1 if s in val_subj else 0
                split[:] = code
                split[lab_ids == lab['idle']] = -1
            else:
                kind = 'ramp' if mcode == 2 else 'stair'
                lab_ids[:] = lab['walk']
                asc = j % 2 == 0
                lab_ids[60:-60] = lab[kind + ('ascent' if asc else 'descent')]
                split[60:-60] = 2 if mcode == 2 else 3
            off = int(rng.integers(0, 100))
            st = ((np.arange(n) + off) % 100) < 60
            frames['valid'].append(valid)
            frames['stance'].append(st)
            frames['subj'].append(np.full(n, snum, np.int16))
            frames['mode'].append(np.full(n, mcode, np.int8))
            frames['cond'].append(np.full(n, 0.0 if mcode < 2 else (10.989 if mcode == 2 else 5.0), np.float32))
            frames['label_id'].append(lab_ids)
            frames['trial_id'].append(np.full(n, t, np.int32))
            frames['split'].append(split)
            trials.append({'trial_id': t, 'subject': s, 'mode': mname, 'trial': '%s_%02d' % (mname, j),
                           'incline_deg': 'nan', 'stair_in': 'nan', 'leading_leg': '', 'mass_model': '70.0',
                           'mass_info': '70.0', 'height_m': '1.75', 'n_frames': n, 'n_valid': int(valid.sum()),
                           'start_row': start, 'trial_split': 'train_cond' if mcode < 2 else 'test_cond'})
            start += n
    fr = {k: np.concatenate(v) for k, v in frames.items()}
    N = fr['valid'].size
    d = os.path.join(root, 'dataset_a7')
    os.makedirs(d)
    X = rng.normal(size=(N, 48)).astype(np.float32) * np.linspace(0.5, 3, 48, dtype=np.float32) + 1.0
    Y = rng.normal(size=(N, 3)).astype(np.float32)
    Y[~fr['valid'] & (np.arange(N) % 2 == 0)] = np.nan
    # a few valid rows with non-finite Y (unusable although valid)
    vrows = np.flatnonzero(fr['valid'] & (fr['split'] == 0))
    Y[vrows[::997]] = np.nan
    np.save(os.path.join(d, 'X.npy'), X)
    np.save(os.path.join(d, 'Y.npy'), Y)
    np.save(os.path.join(d, 'tau0n.npy'), rng.normal(size=(N, 3)).astype(np.float32))
    np.save(os.path.join(d, 'Bg.npy'), rng.normal(size=(N, 3, 6)).astype(np.float32))
    np.save(os.path.join(d, 'w_bw.npy'), rng.normal(size=(N, 6)).astype(np.float32))
    np.savez(os.path.join(d, 'frames.npz'), **fr)
    with open(os.path.join(d, 'trials.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(trials[0].keys()), lineterminator='\n')
        w.writeheader()
        w.writerows(trials)
    usable = fr['valid'] & np.isfinite(Y).all(axis=1)
    n_norm, mean, raw_std = MD.norm_stats(X, (fr['split'] == 0) & usable)
    meta = {k: real_meta[k] for k in ('schema_version', 'feature_names', 'target_names', 'subjects', 'modes',
                                      'mode_codes', 'labels', 'label_id_none', 'split_definition', 'g', 'units')}
    meta['created'] = '2026-01-01T00:00:00Z'
    meta['norm'] = dict(mean=[float(x) for x in mean], std=[float(x) for x in np.maximum(raw_std, 1e-6)],
                        n_frames=int(n_norm), definition='synthetic', std_floored=[])
    meta['counts'] = {'n_trials': len(trials), 'n_frames': int(N), 'n_valid': int(fr['valid'].sum()),
                      'n_finite_Y': int(np.isfinite(Y).all(axis=1).sum()),
                      'usable_by_split': {NAMES[c]: int((usable & (fr['split'] == c)).sum()) for c in (0, 1, 2, 3, -1)}}
    meta['source'] = {'synthetic': True}
    with open(os.path.join(d, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    return d


# ================================================================================================ independent helpers
def load_frames(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def usable_of(dataset, frames):
    Y = np.load(os.path.join(dataset, 'Y.npy'), mmap_mode='r')
    fin = np.empty(Y.shape[0], bool)
    for a in range(0, Y.shape[0], 1 << 21):
        fin[a:a + (1 << 21)] = np.isfinite(np.asarray(Y[a:a + (1 << 21)])).all(axis=1)
    return frames['valid'].astype(bool) & fin


def ref_digest(child):
    """Independent re-implementation of the section 4 child_digest."""
    h = hashlib.sha256()

    def arrays(path):
        with np.load(path, allow_pickle=False) as z:
            for k in sorted(z.files):
                a = np.ascontiguousarray(z[k])
                h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())  # noqa: E702
                h.update(a.tobytes())
    arrays(os.path.join(child, 'frames.npz'))
    h.update(open(os.path.join(child, 'trials.csv'), 'rb').read())
    m = json.load(open(os.path.join(child, 'meta.json')))
    for k in ('created', 'source', 'child_digest'):
        m.pop(k, None)
    h.update(json.dumps(m, sort_keys=True).encode())
    h.update(json.dumps({n: os.readlink(os.path.join(child, n)) for n in ARRAYS}, sort_keys=True).encode())
    arrays(os.path.join(child, 'seg_table.npz'))
    return h.hexdigest()


def ref_select(rows, trial_of_rows, quota, block, seed):
    """List-based block rule (section 7): blocks per trial by slicing, permutation order, last block cut."""
    blocks = []
    for t in np.unique(trial_of_rows):                       # trials ascending = row order
        r = rows[trial_of_rows == t]
        blocks += [r[i:i + block] for i in range(0, r.size, block)]
    order = np.random.default_rng(seed).permutation(len(blocks))
    out, total = [], 0
    for b in order:
        if total >= quota:
            break
        take = blocks[b][:quota - total]
        out.append(take)
        total += take.size
    return np.sort(np.concatenate(out)) if out else np.zeros(0, np.int64)


def ref_trial_split(split, usable, trial_rows):
    out = []
    for r in trial_rows:
        a, n = int(r['start_row']), int(r['n_frames'])
        s, u = split[a:a + n], usable[a:a + n]
        if (s == 0).any():
            out.append('train')
        elif (s == 4).any():
            out.append('test_level')
        else:
            codes = sorted(set(s[u].tolist()) - {-1})
            assert len(codes) <= 1, codes
            out.append(NAMES[codes[0]] if codes else 'excluded')
    return out


# ================================================================================================ generic tree checks
def check_tree(dataset, folds_path, out_dir, created, v_rows, block_rows, tag):
    """Generic C4 checks on all 77 children of out_dir; returns {name: split} of the base children."""
    folds = json.load(open(folds_path))
    fd = {f['fold']: f for f in folds['folds']}
    src_frames = load_frames(os.path.join(dataset, 'frames.npz'))
    usable = usable_of(dataset, src_frames)
    a7 = src_frames['split']
    subj = src_frames['subj']
    mode = src_frames['mode']
    tid = src_frames['trial_id']
    idm, rpm, stm = usable & np.isin(a7, (0, 1)), usable & (a7 == 2), usable & (a7 == 3)
    trial_rows = list(csv.DictReader(open(os.path.join(dataset, 'trials.csv'), newline='')))
    src_meta = json.load(open(os.path.join(dataset, 'meta.json')))
    names = [MC.child_name(f) for f in range(11)] + [MC.child_name(f, c) for f in range(11) for c in MC.DIV_CELLS]
    present = sorted(n for n in os.listdir(out_dir) if os.path.isdir(os.path.join(out_dir, n)))
    check(present == sorted(names), '%s: out-dir holds exactly the 77 children (%d)' % (tag, len(present)))
    manifest = json.load(open(os.path.join(out_dir, 'MANIFEST.json')))
    check(sorted(manifest['children']) == sorted(names) and manifest['created'] == created,
          '%s: MANIFEST lists the 77 children and the build stamp' % tag)
    X = np.load(os.path.join(dataset, 'X.npy'), mmap_mode='r')
    id_rows = {}
    for sn in np.unique(subj):
        for mc in (0, 1):
            id_rows[(int(sn), mc)] = np.flatnonzero(idm & (subj == sn) & (mode == mc))

    def subj_mask(lst):
        return np.isin(subj, [int(s[2:]) for s in lst])
    bases, digests, stamps = {}, [], []
    cover = {2: np.zeros(subj.size, np.int16), 3: np.zeros(subj.size, np.int16), 4: np.zeros(subj.size, np.int16)}
    fails = {k: [] for k in ('links', 'sums', 'digest', 'frames', 'codes', 'roles', 'expected', 'counts', 'trials',
                             'meta', 'norm', 'div_V', 'div_q', 'div_mode', 'div_rule', 'div_norm', 'div_other',
                             'div_all', 'div_nested', 'manifest')}
    for name in names:
        d = os.path.join(out_dir, name)
        pc = MC.parse_child(name)
        f, cell = pc['fold'], pc['cell']
        F = fd[f]
        # links
        ok = True
        for n in ARRAYS:
            p = os.path.join(d, n)
            ok &= os.path.islink(p) and os.readlink(p) == os.path.join('..', '..', 'dataset_a7', n) \
                and os.path.samefile(p, os.path.join(dataset, n))
        if not ok:
            fails['links'].append(name)
        # sums
        listed = dict(ln.split()[::-1] for ln in open(os.path.join(d, 'SHA256SUMS')).read().splitlines())
        if listed != {fn: MC.sha256_file(os.path.join(d, fn)) for fn in FILES4} or \
                list(listed) != list(FILES4):
            fails['sums'].append(name)
        meta = json.load(open(os.path.join(d, 'meta.json')))
        dig = ref_digest(d)
        if dig != meta['child_digest'] or manifest['children'][name]['child_digest'] != dig or \
                manifest['children'][name]['sha256'] != listed:
            fails['digest'].append(name)
        digests.append(meta['child_digest'])
        stamps.append(meta['created'])
        fr = load_frames(os.path.join(d, 'frames.npz'))
        if sorted(fr) != sorted(src_frames) or any(
                k != 'split' and (fr[k].dtype != src_frames[k].dtype or not np.array_equal(fr[k], src_frames[k]))
                for k in fr) or fr['split'].dtype != np.int8:
            fails['frames'].append(name)
        sp = fr['split']
        if not set(np.unique(sp).tolist()) <= {0, 1, 2, 3, 4, -1} or (sp[~usable] != -1).any():
            fails['codes'].append(name)
        # roles
        tr, va, te = subj_mask(F['train']), subj_mask(F['val']), subj_mask(F['test'])
        s0 = set(np.unique(subj[sp == 0]).tolist())
        s1 = set(np.unique(subj[sp == 1]).tolist())
        s234 = set(np.unique(subj[np.isin(sp, (2, 3, 4))]).tolist())
        if not (s0 <= {int(s[2:]) for s in F['train']} and s1 == {int(s[2:]) for s in F['val']}
                and s234 == {int(s[2:]) for s in F['test']} and not (sp[va | te] == 0).any()
                and not (sp[tr] == 1).any() and not np.isin(sp[tr | va], (2, 3, 4)).any()
                and len(set(F['train']) | set(F['val']) | set(F['test'])) == 22):
            fails['roles'].append(name)
        # expected base codes (independent)
        exp = np.full(subj.size, -1, np.int8)
        exp[idm & tr] = 0
        exp[idm & va] = 1
        exp[rpm & te] = 2
        exp[stm & te] = 3
        exp[idm & te] = 4
        if cell is None:
            if not np.array_equal(sp, exp):
                fails['expected'].append(name)
            bases[f] = (sp, meta)
            for c in (2, 3, 4):
                cover[c] += (sp == c)
        else:
            if not np.array_equal(sp[exp != 0], exp[exp != 0]) or not (exp[sp == 0] == 0).all():
                fails['div_other'].append(name)
        # counts in meta
        cnt = meta['counts']['usable_by_split']
        by_subj = {c: np.bincount(subj[usable & (sp == c)].astype(np.int64), minlength=64) for c in NAMES}
        if cnt != {NAMES[c]: int(by_subj[c].sum()) for c in NAMES} or \
                manifest['children'][name]['counts']['usable_by_split'] != cnt or \
                any(meta['counts']['usable_by_subject'][s][NAMES[c]] != int(by_subj[c][int(s[2:])])
                    for s in folds['subjects'] for c in NAMES):
            fails['counts'].append(name)
        # trials.csv
        rows = list(csv.DictReader(open(os.path.join(d, 'trials.csv'), newline='')))
        ts = [r['trial_split'] for r in rows]
        same_cols = all({k: v for k, v in r.items() if k != 'trial_split'} == {k: v for k, v in q.items() if k != 'trial_split'}
                        for r, q in zip(rows, trial_rows))
        if ts != ref_trial_split(sp, usable, trial_rows) or len(rows) != len(trial_rows) or not same_cols:
            fails['trials'].append(name)
        # meta
        sd = meta['split_definition']
        if not (meta['child'] == name and meta['fold'] == f and meta['cell'] == cell
                and meta['created'] == '%s+%s' % (created, name) and sd['version'] == 'matched-1'
                and sd['fold'] == f and sd['test_subjects'] == F['test'] and sd['val_subjects'] == F['val']
                and sd['train_subjects'] == F['train'] and sd['assignment_seed'] == 20261106
                and meta['feature_names'] == src_meta['feature_names']):
            fails['meta'].append(name)
        if cell is None:
            n_norm, mean, raw_std = MD.norm_stats(X, (sp == 0) & usable)
            if not (meta['norm']['mean'] == [float(x) for x in mean]
                    and meta['norm']['std'] == [float(x) for x in np.maximum(raw_std, 1e-6)]
                    and meta['norm']['n_frames'] == int(((sp == 0) & usable).sum())):
                fails['norm'].append(name)
            continue
        # ---- diversity cells
        k, kind = CELLS[cell]
        bsp, bmeta = bases[f]
        subs = F['nested_order'][:k]
        div = meta['diversity']
        if div['subjects'] != subs or set(np.unique(subj[sp == 0]).tolist()) != {int(s[2:]) for s in subs} \
                or F['nested_order'][:16] != div['nested_order'] or sorted(F['nested_order']) != F['train']:
            fails['div_nested'].append(name)
        if meta['norm']['mean'] != bmeta['norm']['mean'] or meta['norm']['std'] != bmeta['norm']['std']:
            fails['div_norm'].append(name)
        if not np.array_equal(sp[bsp != 0], bsp[bsp != 0]):
            fails['div_other'].append(name)
        tr_usable0 = usable & (sp == 0)          # indices('train'): usable code-0 rows
        if kind == 'all':
            if not np.array_equal(tr_usable0, idm & subj_mask(subs)):
                fails['div_all'].append(name)
            if k in (4, 8) and int(tr_usable0.sum()) != F['counts']['nested_id'][str(k)]:
                fails['div_all'].append(name)
            continue
        if int(tr_usable0.sum()) != v_rows or int((sp == 0).sum()) != v_rows:
            fails['div_V'].append(name)
        q = v_rows // k
        sel_subj = np.bincount(subj[tr_usable0].astype(np.int64), minlength=64)
        for s in subs:
            sn = int(s[2:])
            n_tm, n_lg = id_rows[(sn, 0)].size, id_rows[(sn, 1)].size
            q_tm = block_rows * int(np.floor(q * n_tm / (n_tm + n_lg) / block_rows + 0.5))
            q_lg = q - q_tm
            qq = div['quota'][s]
            if int(sel_subj[sn]) != q or (qq['q'], qq['q_tm'], qq['q_lg']) != (q, q_tm, q_lg):
                fails['div_q'].append((name, s))
            for mc, quota in ((0, q_tm), (1, q_lg)):
                rows_sm = id_rows[(sn, mc)]
                got = rows_sm[sp[rows_sm] == 0]
                if got.size != quota:
                    fails['div_mode'].append((name, s, mc))
                ref = ref_select(rows_sm, tid[rows_sm], quota, block_rows, [20261106, f, k, sn, mc])
                if not np.array_equal(ref, got):
                    fails['div_rule'].append((name, s, mc))
    for key, lst in fails.items():
        check(not lst, '%s: %s%s' % (tag, key, '' if not lst else ' failed for %s' % lst[:6]))
    check(len(set(digests)) == len(digests) == 77 and len(set(stamps)) == 77,
          '%s: children unique by child_digest and by created' % tag)
    for c in (2, 3, 4):
        want = {2: rpm, 3: stm, 4: idm}[c]
        check(np.array_equal(cover[c] == 1, want) and cover[c].max() == 1,
              '%s: every usable %s row is code %d in exactly one base child (%d rows)'
              % (tag, {2: 'ramp', 3: 'stair', 4: 'ID'}[c], c, int(want.sum())))
    # nested subsets
    ok = all(set(fd[f]['nested_order'][:2]) <= set(fd[f]['nested_order'][:4]) <= set(fd[f]['nested_order'][:8])
             <= set(fd[f]['nested_order'][:16]) == set(fd[f]['train']) for f in range(11))
    check(ok, '%s: nested subjects S2 in S4 in S8 in S16 = training subjects' % tag)
    # compressed vs uncompressed frames.npz
    fz = os.path.join(out_dir, 'f00_k2V', 'frames.npz')
    with tempfile.TemporaryDirectory() as td:
        a = load_frames(fz)
        np.savez(os.path.join(td, 'u.npz'), **a)
        b = load_frames(os.path.join(td, 'u.npz'))
        with np.load(fz, allow_pickle=False) as z:
            compressed = all(i.compress_type == 8 for i in z.zip.infolist())
    check(compressed and sorted(a) == sorted(b) and all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k])
                                                        for k in a),
          '%s: compressed frames.npz loads identically to an uncompressed copy' % tag)
    return {f: bases[f][0] for f in bases}


def check_smoke(out_dir, smoke_dir, dataset, created, tag):
    d = os.path.join(smoke_dir, 'f00_notest')
    base = load_frames(os.path.join(out_dir, 'f00', 'frames.npz'))['split']
    sp = load_frames(os.path.join(d, 'frames.npz'))['split']
    m = json.load(open(os.path.join(d, 'meta.json')))
    bm = json.load(open(os.path.join(out_dir, 'f00', 'meta.json')))
    exp = base.copy()
    exp[np.isin(exp, (2, 3, 4))] = -1
    links_ok = all(os.readlink(os.path.join(d, n)) == os.path.join('..', '..', 'dataset_a7', n)
                   and os.path.samefile(os.path.join(d, n), os.path.join(dataset, n)) for n in ARRAYS)
    listed = dict(ln.split()[::-1] for ln in open(os.path.join(d, 'SHA256SUMS')).read().splitlines())
    check(np.array_equal(sp, exp) and not np.isin(sp, (2, 3, 4)).any(), '%s: smoke child = f00 without codes 2-4' % tag)
    check(m['norm']['mean'] == bm['norm']['mean'] and m['norm']['std'] == bm['norm']['std']
          and m['child_digest'] == ref_digest(d) and m['child_digest'] != bm['child_digest']
          and m['created'] == created + '+f00_notest' and links_ok
          and listed == {fn: MC.sha256_file(os.path.join(d, fn)) for fn in FILES4}
          and m['counts']['usable_by_split']['test_primary'] == 0 and m['counts']['usable_by_split']['test_level'] == 0,
          '%s: smoke child norm, own digest, stamp, links, SHA256SUMS' % tag)


def check_a7_split(dataset, a7dir, tag):
    """The child with the A7 split unchanged reproduces dataset_a7 meta.norm bitwise and its split counts."""
    m = json.load(open(os.path.join(a7dir, 'meta.json')))
    src = json.load(open(os.path.join(dataset, 'meta.json')))
    check(m['norm']['mean'] == src['norm']['mean'] and m['norm']['std'] == src['norm']['std']
          and m['norm']['n_frames'] == src['norm']['n_frames'],
          '%s: A7 split unchanged reproduces dataset_a7 meta.norm bitwise (%d rows)' % (tag, m['norm']['n_frames']))
    want = dict(src['counts']['usable_by_split'])
    got = {k: v for k, v in m['counts']['usable_by_split'].items() if k != 'test_level'}
    check(got == want and m['counts']['usable_by_split']['test_level'] == 0,
          '%s: A7 split unchanged reproduces the usable split counts %s' % (tag, want))
    if 'usable_by_split_mode' in src['counts']:
        got_m = {k: v for k, v in m['counts']['usable_by_split_mode'].items() if k != 'test_level'}
        check(got_m == src['counts']['usable_by_split_mode'], '%s: ... and the counts per split and mode' % tag)
    if 'usable_by_subject' in src['counts']:
        got_s = {s: {k: v for k, v in d.items() if k != 'test_level'} for s, d in m['counts']['usable_by_subject'].items()}
        check(got_s == src['counts']['usable_by_subject'], '%s: ... and the counts per subject' % tag)
    fr = load_frames(os.path.join(a7dir, 'frames.npz'))
    sf = load_frames(os.path.join(dataset, 'frames.npz'))
    check(all(np.array_equal(fr[k], sf[k]) and fr[k].dtype == sf[k].dtype for k in sf) and sorted(fr) == sorted(sf),
          '%s: A7 split check child frames equal the dataset frames' % tag)


# ================================================================================================ G context test
def context_test(base_dir, div_dir, tag, max_trials=3):
    """G prediction for a code-0 row is identical whether its neighbours are coded 0 (base) or -1 (diversity)."""
    import torch
    import data_loading as DL
    import models as M
    import train as T
    torch.manual_seed(0)
    model = M.build_model('G', {'channels': 64, 'levels': 4, 'lr': 1e-3}, 48)
    model.eval()
    dsb = DL.load_dataset(base_dir)
    dsd = DL.load_dataset(div_dir)
    rb, rd = dsb.indices('train'), dsd.indices('train')
    in_div = np.zeros(dsb.n_frames, bool)
    in_div[rd] = True
    in_base = np.zeros(dsb.n_frames, bool)
    in_base[rb] = True
    # trials where a selected row has, within its window, base code-0 rows that are -1 in the diversity child
    half = DL.HALF_WINDOW
    differ = in_base & ~in_div
    cand = []
    for t in np.unique(dsd.frames['trial_id'][rd]):
        a, n = int(dsb.trial_start[t]), int(dsb.trial_n[t])
        sel = np.flatnonzero(in_div[a:a + n])
        dif = np.flatnonzero(differ[a:a + n])
        if sel.size and dif.size:
            near = np.abs(dif[np.searchsorted(dif, sel).clip(0, dif.size - 1)] - sel) <= half
            if near.any():
                cand.append((t, int(near.sum())))
        if len(cand) >= max_trials:
            break
    n_rows, n_ctx, same = 0, 0, True
    for t, nn in cand:
        a, n = int(dsb.trial_start[t]), int(dsb.trial_n[t])
        preds = []
        for ds, rows_all in ((dsb, rb), (dsd, rd)):
            loc = np.arange(a, a + n)
            dd = DL.DeviceData(torch.device('cpu'))
            x = ds.features(loc)
            dd.X = torch.from_numpy(np.where(np.isfinite(x), x, np.float32(0)))
            dd.trial_id = torch.zeros(n, dtype=torch.int64)
            dd.trial_start = torch.tensor([0], dtype=torch.int64)
            dd.trial_end = torch.tensor([n], dtype=torch.int64)
            dd.host_trial_id = np.zeros(n, np.int32)
            dd.host_trial_start = np.array([0], np.int64)
            dd.host_trial_end = np.array([n], np.int64)
            sel = rows_all[(rows_all >= a) & (rows_all < a + n)] - a
            # one tile per forward pass: the computation of a tile then cannot depend on which other tiles share
            # its batch (batch composition changes float rounding by ~1e-7, unrelated to the codes of the context)
            plan = T.TilePlan(dd, sel, model.tile_len, 1)
            with torch.no_grad():
                p = T.predict_tiles(model, dd, plan).numpy()
            preds.append((sel, p))
        (sb, pb), (sdv, pdv) = preds
        pos = np.searchsorted(sb, sdv)
        same &= bool(np.array_equal(sb[pos], sdv)) and bool(np.array_equal(pb[pos], pdv))
        n_rows += sdv.size
        n_ctx += nn
    check(bool(cand) and same and n_ctx > 0,
          '%s: G context test, %d trials, %d code-0 rows (%d with base-0/div-(-1) neighbours) predict bitwise equal'
          % (tag, len(cand), n_rows, n_ctx))


# ================================================================================================ unit checks
def unit_checks():
    rng = np.random.default_rng(3)
    ok = True
    for trial in range(40):
        n = int(rng.integers(1, 3000))
        tids = np.sort(rng.integers(0, 6, n))
        rows = np.sort(rng.choice(20000, n, replace=False))
        block = int(rng.integers(1, 300))
        quota = int(rng.integers(0, n + 1))
        sel, info = BC.select_blocks(rows, tids, quota, block, [1, 2, trial])
        ref = ref_select(rows, tids, quota, block, [1, 2, trial])
        ok &= np.array_equal(sel, ref) and sel.size == quota
    check(ok, 'unit: block rule equals the list-based reference on 40 random cases (incl. quota 0 and full)')
    check(BC.quotas(225000, 199347, 74414, 1000) == (164000, 61000) and BC.quotas(28125, 199347, 74414, 1000)
          == (20000, 8125), 'unit: quotas reproduce plan_final fold-0 AB08 examples (k 2 and 16)')
    try:
        BC.select_blocks(np.arange(10), np.zeros(10, np.int64), 11, 3, [0])
        check(False, 'unit: an infeasible quota is refused')
    except SystemExit:
        check(True, 'unit: an infeasible quota is refused')


# ================================================================================================ spec parsing
def parse_spec():
    txt = open(SPEC).read()
    s3 = txt[txt.index('## 3. Folds'):txt.index('## 4. Child datasets')]
    rows = {}
    for m in re.finditer(r'^\| (\d+) \| (AB\d\d AB\d\d) \| ((?:AB\d\d ?){4}) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) / ([\d,]+) / ([\d,]+) '
                         r'\| ([\d,]+) / ([\d,]+) / ([\d,]+) \|$', s3, re.M):
        num = [int(x.replace(',', '')) for x in m.groups()[3:]]
        rows[int(m.group(1))] = {'test': m.group(2).split(), 'val': m.group(3).split(), 'train_id': num[0],
                                 'val_id': num[1], 'test_id': num[2], 'test_ramp': num[3], 'test_stair': num[4],
                                 'nested_id': {'2': num[5], '4': num[6], '8': num[7]}}
    sums = re.search(r'Column sums over the folds: test ID ([\d,]+), ramps ([\d,]+), stairs ([\d,]+)', s3)
    sums = [int(x.replace(',', '')) for x in sums.groups()]
    aa = txt[txt.index('## Appendix A.'):txt.index('## Appendix B.')]
    perm_txt = aa[aa.index('**Permutation**'):aa.index('**Groups:**')]
    perm = re.findall(r'AB\d\d', perm_txt.split('):', 1)[1])
    grp_txt = aa[aa.index('**Groups:**'):aa.index('**Nested training order')]
    groups = {int(g): [a, b] for g, a, b in re.findall(r'g(\d+)\s+(AB\d\d),\s+(AB\d\d)', grp_txt)}
    nested = {int(m.group(1)): m.group(2).split()
              for m in re.finditer(r'^\| (\d+) \| ((?:AB\d\d ?){16}) \|$', aa, re.M)}
    return rows, sums, perm, groups, nested


def check_folds_vs_spec(folds_path):
    folds = json.load(open(folds_path))
    rows, sums, perm, groups, nested = parse_spec()
    check(len(rows) == 11 and len(groups) == 11 and len(nested) == 11 and len(perm) == 22,
          'spec parsed: 11 table rows, 22-name permutation, 11 groups, 11 nested orders')
    check(folds['permutation'] == perm, 'folds.json permutation = Appendix A')
    check(folds['groups'] == [groups[g] for g in range(11)], 'folds.json groups = Appendix A')
    check(all(folds['folds'][f]['nested_order'] == nested[f] for f in range(11)), 'folds.json nested orders = Appendix A')
    ok = True
    for f in range(11):
        F, R = folds['folds'][f], rows[f]
        ok &= F['fold'] == f and F['test'] == R['test'] and F['val'] == R['val']
        ok &= all(F['counts'][k] == R[k] for k in ('train_id', 'val_id', 'test_id', 'test_ramp', 'test_stair', 'nested_id'))
        ok &= F['train'] == sorted(set(folds['subjects']) - set(F['test']) - set(F['val']))
    check(ok, 'folds.json test/val/train and every row count = section 3 table (11 folds)')
    tot = [sum(F['counts'][k] for F in folds['folds']) for k in ('test_id', 'test_ramp', 'test_stair')]
    check(tot == sums == [5725988, 912211, 472312], 'column sums test ID / ramps / stairs = %s' % tot)
    check(folds['version'] == 'matched-1' and folds['seed'] == 20261106 and folds['subjects'] == sorted(folds['subjects'])
          and len(folds['subjects']) == 22, 'folds.json version, seed, 22 sorted subjects')
    sha = open(folds_path + '.sha256').read().split()
    check(sha == [MC.sha256_file(folds_path), 'folds.json'], 'folds.json.sha256 matches')
    # every subject: test once, validation twice, training 8 times
    roles = {s: [0, 0, 0] for s in folds['subjects']}
    for F in folds['folds']:
        for i, key in enumerate(('test', 'val', 'train')):
            for s in F[key]:
                roles[s][i] += 1
    check(all(v == [1, 2, 8] for v in roles.values()), 'every subject test once, validation twice, training 8 times')
    # recomputed from scratch by make_folds.build (independent of the stored counts)
    import make_folds as MF
    re_obj = MF.build(os.path.join(MC.MATCHED, 'data', 'dataset_a7'))
    check(all(re_obj['folds'][f] == {k: v for k, v in folds['folds'][f].items()} for f in range(11))
          and re_obj['dataset_created'] == folds['dataset_created'], 'make_folds rerun reproduces folds.json')


# ================================================================================================ parts
def part_synthetic(keep=None):
    td = keep or tempfile.mkdtemp(prefix='c4synth_')
    try:
        root = os.path.join(td, 'data')
        os.makedirs(root, exist_ok=True)
        ds = make_synth(root)
        fpath = os.path.join(root, 'folds.json')
        r = run(PY + [os.path.join(SCRIPTS, 'make_folds.py'), '--dataset', ds, '--out', fpath])
        check(r.returncode == 0, 'synthetic: make_folds.py runs')
        r = run(PY + [os.path.join(SCRIPTS, 'make_folds.py'), '--dataset', ds, '--out', fpath])
        check(r.returncode != 0 and 'exists' in (r.stdout + r.stderr), 'synthetic: make_folds.py refuses to overwrite')
        created = '2026-01-02T03:04:05Z'
        common = ['--folds', fpath, '--dataset', ds, '--segments', REAL_SEG, '--created', created, '--v-rows', '3200',
                  '--block-rows', '50']
        r = run(PY + [os.path.join(SCRIPTS, 'build_children.py')] + common + ['--out-dir', os.path.join(root, 'folds'),
                                                                             '--workers', '4'])
        check(r.returncode == 0, 'synthetic: build_children.py builds 77 children')
        r2 = run(PY + [os.path.join(SCRIPTS, 'build_children.py')] + common + ['--out-dir', os.path.join(root, 'folds'),
                                                                              '--only', 'f03'])
        check(r2.returncode != 0 and 'exists' in (r2.stdout + r2.stderr), 'synthetic: build_children.py refuses to overwrite')
        r = run(PY + [os.path.join(SCRIPTS, 'build_children.py')] + common + [
            '--out-dir', os.path.join(root, 'folds'), '--a7-split-check', os.path.join(root, 'c4', 'a7split')])
        check(r.returncode == 0, 'synthetic: --a7-split-check builds')
        r = run(PY + [os.path.join(SCRIPTS, 'build_children.py')] + common + [
            '--out-dir', os.path.join(root, 'folds'), '--smoke', os.path.join(root, 'smoke')])
        check(r.returncode == 0, 'synthetic: --smoke builds f00_notest')
        if not all(RESULTS):
            return
        check_tree(ds, fpath, os.path.join(root, 'folds'), created, 3200, 50, 'synthetic')
        check_a7_split(ds, os.path.join(root, 'c4', 'a7split'), 'synthetic')
        check_smoke(os.path.join(root, 'folds'), os.path.join(root, 'smoke'), ds, created, 'synthetic')
        context_test(os.path.join(root, 'folds', 'f00'), os.path.join(root, 'folds', 'f00_k16V'), 'synthetic')
        # rebuilding one child gives the same digest (reproducible) and a different file hash is allowed
        before = json.load(open(os.path.join(root, 'folds', 'f02_k4V', 'meta.json')))['child_digest']
        r = run(PY + [os.path.join(SCRIPTS, 'build_children.py')] + common + [
            '--out-dir', os.path.join(root, 'folds'), '--only', 'f02_k4V', '--overwrite', '--workers', '1'])
        after = json.load(open(os.path.join(root, 'folds', 'f02_k4V', 'meta.json')))['child_digest']
        check(r.returncode == 0 and before == after, 'synthetic: a rebuild reproduces the child_digest')
    finally:
        if keep is None:
            shutil.rmtree(td, ignore_errors=True)


def part_real():
    data = os.path.join(MC.MATCHED, 'data')
    ds = os.path.join(data, 'dataset_a7')
    check(os.path.islink(ds) and os.readlink(ds) == '../../../camargo_data/dataset_a7'
          and os.path.samefile(ds, os.path.join(MC.PROJECT, 'camargo_data', 'dataset_a7')),
          'real: data/dataset_a7 -> ../../../camargo_data/dataset_a7')
    fpath = os.path.join(data, 'folds.json')
    check_folds_vs_spec(fpath)
    out = os.path.join(data, 'folds')
    created = json.load(open(os.path.join(out, 'MANIFEST.json')))['created']
    check_tree(ds, fpath, out, created, 450000, 1000, 'real')
    check_smoke(out, os.path.join(data, 'smoke'), ds, created, 'real')
    context_test(os.path.join(out, 'f00'), os.path.join(out, 'f00_k16V'), 'real k16V')
    context_test(os.path.join(out, 'f05'), os.path.join(out, 'f05_k2V'), 'real k2V')
    td = tempfile.mkdtemp(prefix='c4a7_')
    try:
        os.symlink(os.path.realpath(ds), os.path.join(td, 'dataset_a7'))
        a7dir = os.path.join(td, 'c4', 'a7split')
        r = run(PY + [os.path.join(SCRIPTS, 'build_children.py'), '--folds', fpath, '--dataset', os.path.join(td, 'dataset_a7'),
                      '--segments', REAL_SEG, '--out-dir', os.path.join(td, 'unused'), '--created', created,
                      '--a7-split-check', a7dir])
        check(r.returncode == 0, 'real: --a7-split-check builds')
        if r.returncode == 0:
            check_a7_split(ds, a7dir, 'real')
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', choices=('synthetic', 'real', 'all'), default='all')
    ap.add_argument('--keep', help='keep the synthetic tree in this directory')
    a = ap.parse_args(argv)
    if a.part in ('synthetic', 'all'):
        unit_checks()
        part_synthetic(a.keep)
    if a.part in ('real', 'all'):
        part_real()
    n_fail = RESULTS.count(False)
    print('C4 %s: %d checks, %d failed' % ('PASS' if n_fail == 0 else 'FAIL', len(RESULTS), n_fail))
    return 0 if n_fail == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
