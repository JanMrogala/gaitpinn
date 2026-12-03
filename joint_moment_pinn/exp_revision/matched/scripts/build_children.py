#!/usr/bin/env python3
"""build_children.py - child datasets of the matched experiment (PRE_SPEC.md sections 4, 5.2, 5.3, 7 and 16.3).

Forked from exp_lowdata/scripts/make_subsets_cam.py (which stays untouched): the `child_digest` logic is copied and
extended with seg_table.npz, the "partly dropped" guard is removed (gate C4 checks the codes per row instead), and the
split codes, trial_split rule, normalisation and meta follow section 4 of PRE_SPEC.md.

Children (section 4): 11 base children f{ff} and 66 diversity children f{ff}_{cell}, cell in k2V k4V k8V k16V k4all
k8all, in <out-dir>/<child>/, each holding
  X.npy Y.npy tau0n.npy Bg.npy w_bw.npy   relative symlinks ../../dataset_a7/<name> (the child sits two levels below the
                                          directory that holds the dataset_a7 entry, locally and on LUMI)
  frames.npz      np.savez_compressed; every dataset_a7 array copied, only `split` changed
  trials.csv      dataset_a7 rows; trial_split recomputed: 'train' if any row of the trial has code 0, 'test_level' if any
                  row has code 4, otherwise the name of the non-excluded code of its usable rows ('excluded' if none)
  seg_table.npz   subjects (22,) int16, columns (29,) unicode, seg (22, 29) float32, segperm (22, 29) float32,
                  perm_source (22,) int16 (sections 5.2, 5.3, 16.3)
  meta.json       dataset_a7 meta with norm (recomputed for base children with make_dataset_a7.norm_stats over the usable
                  code-0 rows; copied from the base child for diversity children), counts (usable rows per code, per
                  subject, per mode), split_definition (version "matched-1"), child, fold, cell, diversity, created
                  (= <--created>+<child>), child_digest
  SHA256SUMS      sha256 of frames.npz, trials.csv, meta.json, seg_table.npz (sha256sum -c --strict format)
and <out-dir>/MANIFEST.json {created, children: {name: {child_digest, sha256: {file: hex}, counts, cell, fold}}}.

Split codes (section 4).  "Usable" = frames.valid and all three Y finite; ID rows = usable rows with A7 code 0 or 1,
ramp rows = usable rows with A7 code 2, stair rows = usable rows with A7 code 3.
   0 train           ID rows of the 16 training subjects (diversity cells: only the selected usable rows, section 7)
   1 val             ID rows of the 4 validation subjects
   2 test_primary    ramp rows of the 2 test subjects
   3 test_secondary  stair rows of the 2 test subjects
   4 test_level      ID rows of the 2 test subjects
  -1 excluded        everything else, including every unusable row and all ramp and stair rows of training and
                     validation subjects

Diversity cells (section 7): the first k names of the fold's nested_order (folds.json).  kNall: every usable ID row of
those subjects.  kNV: exactly V = 450,000 usable rows, q = V/k per subject, stratified by mode: q_tm = 1000 floor(q n_tm /
(n_tm + n_lg) / 1000 + 0.5), q_lg = q - q_tm.  A block is a run of at most 1,000 consecutive usable ID rows of one trial
(the trial's usable rows numbered 0, 1, ... in row order; block b = usable rows 1000 b .. 1000 b + 999).  The blocks of a
subject and mode are listed in row order (trial by trial, block by block) and taken in the order of
default_rng([20261106, fold, k, subject_number, mode_code]).permutation(n_blocks) (mode_code: treadmill 0, level ground 1)
until the count reaches the quota; the last block taken is cut to its first rows in row order.  Every other row of the
training subjects gets -1.  Codes 1-4 are those of the base child.

Segment vector (5.2): 38 candidate columns from exp_pde_pinn/data/pde_aux/segment_params.npz (body and joint indices
looked up by name in segment_params.json), kept if the SD over the 22 models is above 1e-9; the 29 kept names and the 9
dropped names are asserted against section 5.2.  segperm (5.3): the 16 training subjects' vectors permuted by the first
permutation of default_rng([20261106, 99, fold]) without a fixed point; other subjects keep their true vectors.

Other modes:
  --a7-split-check DIR  one child with the A7 split unchanged (no fold; segperm = seg) for gate C4 (norm and counts of
                        dataset_a7 reproduced)
  --smoke DIR           DIR/f00_notest: child f00 with codes 2, 3 and 4 set to -1 (integration smoke runs; own digest)
  --listing             also writes <out-dir>/NPZ_LISTING.txt (camargo/scripts/npz_digest.py run as a subprocess)
  --v-rows, --block-rows  test-only overrides of V and the block length (synthetic gate tests); recorded in meta

Usage (relative paths are relative to exp_revision/matched/, the parent of this script's directory):
  python3 -I -B scripts/build_children.py --folds data/folds.json --dataset data/dataset_a7
      --segments ../../exp_pde_pinn/data/pde_aux/segment_params.npz --out-dir data/folds
      --created 2026-11-06T22:00:00Z [--only NAME,...] [--a7-split-check DIR] [--smoke DIR] [--workers N]
      [--listing] [--overwrite]
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import make_dataset_a7 as MD  # noqa: E402  (norm_stats, imported unchanged)

VERSION = 'matched-1'
ARRAYS = ('X.npy', 'Y.npy', 'tau0n.npy', 'Bg.npy', 'w_bw.npy')
CHILD_FILES = ('frames.npz', 'trials.csv', 'meta.json', 'seg_table.npz')
SPLIT_NAMES = {0: 'train', 1: 'val', 2: 'test_primary', 3: 'test_secondary', 4: 'test_level', -1: 'excluded'}
SPLIT_CODES = {v: k for k, v in SPLIT_NAMES.items()}
CODES = (0, 1, 2, 3, 4, -1)
MODES_ID = {'treadmill': 0, 'levelground': 1}
STD_FLOOR = 1e-6
DIGEST_SKIP_META = ('created', 'source', 'child_digest')
CELL_DEF = {'k2V': (2, 'V'), 'k4V': (4, 'V'), 'k8V': (8, 'V'), 'k16V': (16, 'V'), 'k4all': (4, 'all'),
            'k8all': (8, 'all')}
BLOCK_ROWS = 1000
SEG_BODIES = ('pelvis', 'femur_r', 'tibia_r', 'calcn_r')
SEG_JOINTS = ('hip_r', 'ankle_r', 'mtp_r')
SEG_KEPT = ('pelvis_mass', 'pelvis_comx', 'pelvis_Ix', 'pelvis_Iy', 'pelvis_Iz', 'femur_r_mass', 'femur_r_comy',
            'femur_r_Ix', 'femur_r_Iy', 'femur_r_Iz', 'tibia_r_mass', 'tibia_r_comy', 'tibia_r_Ix', 'tibia_r_Iy',
            'tibia_r_Iz', 'calcn_r_mass', 'calcn_r_comx', 'calcn_r_comy', 'calcn_r_Ix', 'calcn_r_Iy', 'calcn_r_Iz',
            'off_hip_r_x', 'off_hip_r_y', 'off_hip_r_z', 'off_ankle_r_y', 'off_mtp_r_x', 'off_mtp_r_y', 'off_mtp_r_z',
            'knee_spline_scale')
SEG_DROPPED = ('pelvis_comy', 'pelvis_comz', 'femur_r_comx', 'femur_r_comz', 'tibia_r_comx', 'tibia_r_comz',
               'calcn_r_comz', 'off_ankle_r_x', 'off_ankle_r_z')
SEG_SD_MIN = 1e-9
SPLIT_RULE = ('subject-disjoint fold (PRE_SPEC.md sections 3 and 4): code 0 = usable ID rows (A7 codes 0 and 1) of the '
              'training subjects (diversity cells: the selected usable rows, section 7), 1 = usable ID rows of the 4 '
              'validation subjects, 2 = usable ramp rows (A7 code 2) of the 2 test subjects, 3 = usable stair rows (A7 '
              'code 3) of the 2 test subjects, 4 = usable ID rows of the 2 test subjects, -1 = everything else '
              '(every unusable row; ramp and stair rows of training and validation subjects; A7 exclusions). '
              'usable = valid and finite Y')
BLOCK_RULE = ('a block is a run of at most {B} consecutive usable ID rows of one trial (the trial\'s usable rows numbered '
              '0, 1, ... in row order; block b = usable rows {B} b .. {B} b + {B1}); blocks of a subject and mode listed in '
              'row order and taken in the order of default_rng([20261106, fold, k, subject_number, mode_code])'
              '.permutation(n_blocks) (treadmill 0, level ground 1) until the count reaches the quota; the last block '
              'taken is cut to its first rows in row order; q = V/k, q_tm = {B} floor(q n_tm / (n_tm + n_lg) / {B} + '
              '0.5), q_lg = q - q_tm (PRE_SPEC.md section 7)')
TRIAL_SPLIT_RULE = ("'train' if any row of the trial has code 0, 'test_level' if any row has code 4, otherwise the name "
                    "of the non-excluded code of its usable rows ('excluded' if none) (PRE_SPEC.md section 4)")

SRC = None          # the loaded source (module global, shared with forked workers)


def resolve(path):
    """Relative paths are relative to exp_revision/matched/ (MC.BASE)."""
    return None if path is None else (path if os.path.isabs(path) else os.path.join(MC.BASE, path))


def subject_name(num):
    return 'AB%02d' % int(num)


# ------------------------------------------------------------------------------------------------ source
class Source:
    """dataset_a7 frames (in memory), trials.csv rows, meta, the usable mask and the A7 row classes."""

    def __init__(self, dataset):
        self.dataset = os.path.abspath(dataset)
        with open(os.path.join(self.dataset, 'meta.json')) as f:
            self.meta = json.load(f)
        with np.load(os.path.join(self.dataset, 'frames.npz'), allow_pickle=False) as z:
            self.frames = {k: np.asarray(z[k]) for k in z.files}
        raw = open(os.path.join(self.dataset, 'trials.csv'), newline='').read()
        self.lineterminator = '\r\n' if '\r\n' in raw else '\n'
        rd = csv.DictReader(io.StringIO(raw, newline=''))
        self.trial_rows = list(rd)
        self.trial_fields = list(rd.fieldnames)
        n = self.frames['split'].shape[0]
        self.n = n
        tid = self.frames['trial_id'].astype(np.int64)
        start = np.array([int(r['start_row']) for r in self.trial_rows], dtype=np.int64)
        nfr = np.array([int(r['n_frames']) for r in self.trial_rows], dtype=np.int64)
        if not np.array_equal(tid, np.repeat(np.arange(len(self.trial_rows)), nfr)) or \
                not np.array_equal(start, np.r_[0, np.cumsum(nfr)[:-1]]):
            raise SystemExit('frames.npz trial_id disagrees with trials.csv')
        self.trial_start, self.trial_n = start, nfr
        Y = np.load(os.path.join(self.dataset, 'Y.npy'), mmap_mode='r', allow_pickle=False)
        if Y.shape != (n, 3):
            raise SystemExit('Y.npy shape %s, frames %d' % (Y.shape, n))
        fin = np.empty(n, dtype=bool)
        for a in range(0, n, 1 << 21):
            fin[a:a + (1 << 21)] = np.isfinite(np.asarray(Y[a:a + (1 << 21)])).all(axis=1)
        self.n_finite_y = int(fin.sum())
        self.usable = self.frames['valid'].astype(bool) & fin
        a7 = self.frames['split']
        self.id_mask = self.usable & np.isin(a7, (0, 1))
        self.ramp_mask = self.usable & (a7 == 2)
        self.stair_mask = self.usable & (a7 == 3)
        self.subj = self.frames['subj']
        self.mode = self.frames['mode']
        self.subjects = list(self.meta['subjects'])
        if self.subjects != sorted(self.subjects):
            raise SystemExit('meta.subjects not sorted')
        bad = set(np.unique(self.mode[self.id_mask]).tolist()) - set(MODES_ID.values())
        if bad:
            raise SystemExit('ID rows with modes %s outside treadmill/level ground' % sorted(bad))

    def mask_of(self, names):
        return np.isin(self.subj, np.array([int(s[2:]) for s in names], dtype=self.subj.dtype))


# ------------------------------------------------------------------------------------------------ split codes
def base_split(src, fold):
    """int8 split of the base child of a fold (folds.json entry)."""
    split = np.full(src.n, -1, dtype=np.int8)
    tr, va, te = src.mask_of(fold['train']), src.mask_of(fold['val']), src.mask_of(fold['test'])
    split[src.id_mask & tr] = 0
    split[src.id_mask & va] = 1
    split[src.ramp_mask & te] = 2
    split[src.stair_mask & te] = 3
    split[src.id_mask & te] = 4
    return split


def blocks_of(rows, trial_of_rows, block_rows):
    """Block boundaries of sorted usable rows: (start, end) index arrays into `rows`; a block is a run of at most
    block_rows consecutive usable rows of one trial, counted from the trial's first usable row."""
    n = rows.size
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    idx = np.arange(n, dtype=np.int64)
    new_trial = np.r_[True, trial_of_rows[1:] != trial_of_rows[:-1]]
    first = np.maximum.accumulate(np.where(new_trial, idx, 0))
    bl = (idx - first) // block_rows
    new_block = new_trial | np.r_[True, bl[1:] != bl[:-1]]
    bstart = np.flatnonzero(new_block)
    bend = np.r_[bstart[1:], n]
    return bstart, bend


def select_blocks(rows, trial_of_rows, quota, block_rows, seed):
    """Rows (sorted) taken by the block rule of section 7 from the sorted usable rows of one subject and mode.

    Returns (selected rows, info {n_blocks, n_taken, last_cut})."""
    bstart, bend = blocks_of(rows, trial_of_rows, block_rows)
    nb = int(bstart.size)
    order = np.random.default_rng(seed).permutation(nb)
    if quota == 0:
        return np.zeros(0, dtype=np.int64), {'n_blocks': nb, 'n_taken': 0, 'last_cut': 0}
    sizes = (bend - bstart)[order]
    cum = np.cumsum(sizes)
    if cum.size == 0 or cum[-1] < quota:
        raise SystemExit('quota %d exceeds the %d usable rows' % (quota, int(cum[-1]) if cum.size else 0))
    m = int(np.searchsorted(cum, quota))          # first position with cum >= quota
    parts = [rows[bstart[b]:bend[b]] for b in order[:m]]
    cut = int(quota - (cum[m - 1] if m > 0 else 0))
    b = order[m]
    parts.append(rows[bstart[b]:bstart[b] + cut])
    sel = np.sort(np.concatenate(parts)).astype(np.int64)
    if sel.size != quota or np.unique(sel).size != quota:
        raise SystemExit('block selection: %d rows for quota %d' % (sel.size, quota))
    return sel, {'n_blocks': nb, 'n_taken': m + 1, 'last_cut': cut}


def quotas(q, n_tm, n_lg, block_rows):
    """(q_tm, q_lg) of section 7."""
    q_tm = block_rows * int(np.floor(q * n_tm / (n_tm + n_lg) / block_rows + 0.5))
    return q_tm, q - q_tm


def diversity_split(src, fold, base, cell, v_rows, block_rows):
    """Split of a diversity child and its 'diversity' meta block."""
    k, kind = CELL_DEF[cell]
    subs = list(fold['nested_order'][:k])
    split = base.copy()
    split[split == 0] = -1
    info = {'cell': cell, 'k': k, 'kind': kind, 'subjects': subs, 'V': v_rows if kind == 'V' else None,
            'block_rows': block_rows if kind == 'V' else None,
            'rule': (BLOCK_RULE.format(B=block_rows, B1=block_rows - 1) if kind == 'V'
                     else 'every usable ID row of the first k subjects of nested_order (PRE_SPEC.md section 7)'),
            'seeds': ('default_rng([20261106, %d, %d, subject_number, mode_code]).permutation(n_blocks)'
                      % (fold['fold'], k)) if kind == 'V' else None,
            'nested_order': list(fold['nested_order']), 'quota': {}, 'blocks': {}, 'selected': {}}
    tid = src.frames['trial_id']
    for s in subs:
        snum = int(s[2:])
        if kind == 'all':
            m = src.id_mask & (src.subj == snum)
            if not np.all(base[m] == 0):
                raise SystemExit('%s: subject %s has ID rows not coded 0 in the base child' % (cell, s))
            split[m] = 0
            info['selected'][s] = int(m.sum())
            continue
        if v_rows % k:
            raise SystemExit('V %d not divisible by k %d' % (v_rows, k))
        q = v_rows // k
        rows_m = {}
        for mname, mcode in MODES_ID.items():
            rows_m[mname] = np.flatnonzero(src.id_mask & (src.subj == snum) & (src.mode == mcode)).astype(np.int64)
        n_tm, n_lg = rows_m['treadmill'].size, rows_m['levelground'].size
        q_tm, q_lg = quotas(q, n_tm, n_lg, block_rows)
        if not (0 <= q_tm <= n_tm and 0 <= q_lg <= n_lg):
            raise SystemExit('%s %s: quota (%d, %d) infeasible for (%d, %d) rows' % (cell, s, q_tm, q_lg, n_tm, n_lg))
        info['quota'][s] = {'q': q, 'q_tm': q_tm, 'q_lg': q_lg, 'n_tm': n_tm, 'n_lg': n_lg}
        info['blocks'][s] = {}
        tot = 0
        for mname, mcode in MODES_ID.items():
            rows = rows_m[mname]
            quota = q_tm if mname == 'treadmill' else q_lg
            sel, binfo = select_blocks(rows, tid[rows], quota, block_rows,
                                       [MC.FOLD_SEED, int(fold['fold']), k, snum, mcode])
            if not np.all(base[sel] == 0):
                raise SystemExit('selected rows not coded 0 in the base child')
            split[sel] = 0
            info['blocks'][s][mname] = binfo
            tot += sel.size
        info['selected'][s] = tot
    return split, info


# ------------------------------------------------------------------------------------------------ trials, counts
def trial_splits(src, split):
    """trial_split name per trial (section 4 rule)."""
    nt = len(src.trial_rows)
    tid = src.frames['trial_id'].astype(np.int64)
    any0 = np.bincount(tid[split == 0], minlength=nt) > 0
    any4 = np.bincount(tid[split == 4], minlength=nt) > 0
    cnt = {c: np.bincount(tid[src.usable & (split == c)], minlength=nt) for c in (1, 2, 3)}
    out = []
    for t in range(nt):
        if any0[t]:
            out.append('train')
        elif any4[t]:
            out.append('test_level')
        else:
            codes = [c for c in (1, 2, 3) if cnt[c][t] > 0]
            if len(codes) > 1:
                raise SystemExit('trial %d: usable rows carry codes %s' % (t, codes))
            out.append(SPLIT_NAMES[codes[0]] if codes else 'excluded')
    return out


def trials_csv_text(src, names):
    buf = io.StringIO(newline='')
    w = csv.DictWriter(buf, fieldnames=src.trial_fields, lineterminator=src.lineterminator)
    w.writeheader()
    for r, nm in zip(src.trial_rows, names):
        r = dict(r)
        r['trial_split'] = nm
        w.writerow(r)
    return buf.getvalue()


def count_block(src, split):
    """Usable rows per code, per subject and code, per code and mode."""
    u = src.usable
    modes = list(src.meta.get('modes') or ['treadmill', 'levelground', 'ramp', 'stair'])
    out = {'n_usable': int(u.sum()),
           'usable_by_split': {SPLIT_NAMES[c]: int((u & (split == c)).sum()) for c in CODES},
           'usable_by_subject': {}, 'usable_by_split_mode': {}}
    nmax = int(src.subj.max()) + 1
    for c in CODES:
        cnt = np.bincount(src.subj[u & (split == c)].astype(np.int64), minlength=nmax)
        for s in src.subjects:
            out['usable_by_subject'].setdefault(s, {})[SPLIT_NAMES[c]] = int(cnt[int(s[2:])])
        mc = np.bincount(src.mode[u & (split == c)].astype(np.int64), minlength=len(modes))
        out['usable_by_split_mode'][SPLIT_NAMES[c]] = {m: int(mc[i]) for i, m in enumerate(modes)}
    return out


# ------------------------------------------------------------------------------------------------ segments
def seg_candidates(seg_path):
    """(names (38,), values (22, 38) float64, subjects) from segment_params.npz; indices by name from the json."""
    with np.load(seg_path, allow_pickle=False) as z:
        d = {k: np.asarray(z[k]) for k in z.files}
    jpath = os.path.splitext(seg_path)[0] + '.json'
    with open(jpath) as f:
        js = json.load(f)
    bodies, joints = list(js['bodies_order']), list(js['joints_order'])
    names, cols = [], []
    for b in SEG_BODIES:
        i = bodies.index(b)
        names.append(b + '_mass')
        cols.append(d['body_mass'][:, i])
        for k in range(3):
            names.append('%s_com%s' % (b, 'xyz'[k]))
            cols.append(d['body_com'][:, i, k])
        for k in range(3):
            names.append('%s_I%s' % (b, 'xyz'[k]))
            cols.append(d['body_inertia'][:, i, k])
    for j in SEG_JOINTS:
        i = joints.index(j)
        for k in range(3):
            names.append('off_%s_%s' % (j, 'xyz'[k]))
            cols.append(d['joint_parent_offset'][:, i, k])
    names.append('knee_spline_scale')
    cols.append(d['spline_scale'][:, 0])
    return names, np.stack(cols, axis=1).astype(np.float64), [str(s) for s in d['subjects']]


def seg_kept(seg_path, subjects):
    """(kept names, (22, 29) float64 values) after the SD rule; asserted against section 5.2."""
    names, vals, subs = seg_candidates(seg_path)
    if subs != list(subjects):
        raise SystemExit('segment_params subjects %s != dataset subjects %s' % (subs, subjects))
    keep = vals.std(axis=0) > SEG_SD_MIN
    kept = [n for n, k in zip(names, keep) if k]
    dropped = [n for n, k in zip(names, keep) if not k]
    if tuple(kept) != SEG_KEPT or tuple(dropped) != SEG_DROPPED:
        raise SystemExit('segment columns differ from PRE_SPEC.md 5.2: kept %s dropped %s' % (kept, dropped))
    return kept, vals[:, keep]


def derangement(fold_id, n=16):
    """First permutation of default_rng([20261106, 99, fold]) without a fixed point (section 5.3)."""
    rng = np.random.default_rng([MC.FOLD_SEED, 99, int(fold_id)])
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def seg_table(seg_vals, subjects, fold):
    """seg_table.npz arrays for a fold (fold None: segperm = seg)."""
    nums = np.array([int(s[2:]) for s in subjects], dtype=np.int16)
    if not np.all(np.diff(nums) > 0):
        raise SystemExit('subjects not ascending')
    seg = seg_vals.astype(np.float32)
    segperm = seg.copy()
    src = nums.copy()
    if fold is not None:
        tr = list(fold['train'])
        p = derangement(fold['fold'], len(tr))
        pos = {s: i for i, s in enumerate(subjects)}
        for i, s in enumerate(tr):
            segperm[pos[s]] = seg[pos[tr[p[i]]]]
            src[pos[s]] = nums[pos[tr[p[i]]]]
    return {'subjects': nums, 'columns': np.array(SEG_KEPT, dtype='<U%d' % max(len(c) for c in SEG_KEPT)),
            'seg': seg, 'segperm': segperm, 'perm_source': src}


# ------------------------------------------------------------------------------------------------ digest
def _hash_arrays(h, arrays):
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())


def digest_of(frames, trials_bytes, meta, links, seg):
    """make_subsets_cam.child_digest content digest (frames arrays, trials.csv bytes, meta without created, source and
    child_digest, link targets), extended with the seg_table.npz arrays (section 4)."""
    h = hashlib.sha256()
    _hash_arrays(h, frames)
    h.update(trials_bytes)
    m = {k: v for k, v in meta.items() if k not in DIGEST_SKIP_META}
    h.update(json.dumps(m, sort_keys=True).encode())
    h.update(json.dumps(links, sort_keys=True).encode())
    _hash_arrays(h, seg)
    return h.hexdigest()


def child_digest(child):
    """The content digest of a built child directory (recomputed from its files)."""
    with np.load(os.path.join(child, 'frames.npz'), allow_pickle=False) as z:
        frames = {k: np.asarray(z[k]) for k in z.files}
    with open(os.path.join(child, 'trials.csv'), 'rb') as f:
        tb = f.read()
    with open(os.path.join(child, 'meta.json')) as f:
        meta = json.load(f)
    links = {name: os.readlink(os.path.join(child, name)) for name in ARRAYS}
    with np.load(os.path.join(child, 'seg_table.npz'), allow_pickle=False) as z:
        seg = {k: np.asarray(z[k]) for k in z.files}
    return digest_of(frames, tb, meta, links, seg)


# ------------------------------------------------------------------------------------------------ norm
def norm_block(src, split):
    """make_dataset_a7 norm over the usable code-0 rows (mean and ddof-0 std, floor 1e-6)."""
    X = np.load(os.path.join(src.dataset, 'X.npy'), mmap_mode='r', allow_pickle=False)
    nm = (split == 0) & src.usable
    n_norm, mean, raw_std = MD.norm_stats(X, nm)
    std = np.maximum(raw_std, STD_FLOOR)
    fn = list(src.meta['feature_names'])
    floored = [fn[i] for i in np.flatnonzero(~(raw_std > STD_FLOOR))]
    return dict(mean=[float(x) for x in mean], std=[float(x) for x in std], n_frames=int(n_norm),
                definition='mean and population std (ddof 0) of X over frames with split == 0, valid and finite Y; '
                           'std floored at %g' % STD_FLOOR,
                std_floored=floored)


# ------------------------------------------------------------------------------------------------ writing
def child_links(child_dir, dataset):
    """Relative link targets ../../<dataset basename>/<name>; refuses any other depth."""
    out = {}
    pbase = os.path.basename(os.path.normpath(dataset))
    for name in ARRAYS:
        rel = os.path.relpath(os.path.join(os.path.abspath(dataset), name), os.path.abspath(child_dir))
        if rel != os.path.join('..', '..', pbase, name):
            raise SystemExit('relative path %r from %s to %s: the child must sit two levels below the directory '
                             'holding %s' % (rel, child_dir, dataset, pbase))
        out[name] = rel
    return out


def write_child(child_dir, src, split, norm, seg, meta_extra, created, overwrite):
    """Write one child atomically (<child>.partial, then rename).  Returns its MANIFEST entry."""
    name = os.path.basename(os.path.normpath(child_dir))
    if os.path.lexists(child_dir) and not overwrite:
        raise SystemExit('%s exists (use --overwrite)' % child_dir)
    links = child_links(child_dir, src.dataset)
    tmp = child_dir + '.partial'
    if os.path.lexists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    frames = dict(src.frames)
    frames['split'] = split.astype(np.int8)
    np.savez_compressed(os.path.join(tmp, 'frames.npz'), **frames)
    tnames = trial_splits(src, split)
    tb = trials_csv_text(src, tnames).encode()
    with open(os.path.join(tmp, 'trials.csv'), 'wb') as f:
        f.write(tb)
    np.savez_compressed(os.path.join(tmp, 'seg_table.npz'), **seg)
    for nm, rel in links.items():
        os.symlink(rel, os.path.join(tmp, nm))
    m = json.loads(json.dumps(src.meta))
    base_counts = src.meta.get('counts') or {}
    counts = {k: base_counts[k] for k in ('n_trials', 'n_frames', 'n_valid', 'n_finite_Y', 'trials_by_mode')
              if k in base_counts}
    counts.update(count_block(src, split))
    counts['n_norm_frames'] = norm['n_frames']
    counts['trials_by_split'] = {nm: tnames.count(nm) for nm in sorted(set(tnames))}
    counts['note'] = ('matched child: usable = valid and finite Y; usable_by_split, usable_by_subject and '
                      'usable_by_split_mode recomputed for this child\'s split; n_trials, n_frames, n_valid, '
                      'n_finite_Y and trials_by_mode are the dataset_a7 values')
    m['counts'] = counts
    m['norm'] = norm
    m['parent'] = {'name': os.path.basename(src.dataset), 'created': src.meta.get('created'),
                   'split_definition_version': (src.meta.get('split_definition') or {}).get('version')}
    m.update(meta_extra)
    m['child'] = name
    m['created'] = '%s+%s' % (created, name)
    m['source'] = dict(src.meta.get('source') or {}, matched_builder='exp_revision/matched/scripts/build_children.py',
                       matched_builder_sha256=MC.sha256_file(os.path.abspath(__file__)),
                       matched_parent=src.dataset)
    m.pop('child_digest', None)
    dig = digest_of(frames, tb, m, links, seg)
    m['child_digest'] = dig
    with open(os.path.join(tmp, 'meta.json'), 'w') as f:
        json.dump(m, f, indent=1, sort_keys=True)
        f.write('\n')
    sums = {fn: MC.sha256_file(os.path.join(tmp, fn)) for fn in CHILD_FILES}
    with open(os.path.join(tmp, 'SHA256SUMS'), 'w') as f:
        f.write(''.join('%s  %s\n' % (sums[fn], fn) for fn in CHILD_FILES))
    if os.path.lexists(child_dir):
        shutil.rmtree(child_dir)
    os.rename(tmp, child_dir)
    for nm in ARRAYS:
        if not os.path.exists(os.path.join(child_dir, nm)):
            raise SystemExit('%s/%s does not resolve' % (child_dir, nm))
    return {'child_digest': dig, 'sha256': sums, 'counts': {'usable_by_split': counts['usable_by_split']},
            'cell': m.get('cell'), 'fold': m.get('fold'), 'created': m['created']}


def split_definition(fold, cell, extra=None):
    d = {'version': VERSION, 'fold': int(fold['fold']), 'cell': cell, 'test_subjects': list(fold['test']),
         'val_subjects': list(fold['val']), 'train_subjects': list(fold['train']),
         'nested_order': list(fold['nested_order']), 'assignment_seed': MC.FOLD_SEED,
         'split_codes': dict(SPLIT_CODES), 'rule': SPLIT_RULE, 'trial_split_rule': TRIAL_SPLIT_RULE,
         'source': 'exp_revision/matched/PRE_SPEC.md sections 3, 4 and 7'}
    if extra:
        d.update(extra)
    return d


def npz_listing(child_dir):
    """camargo/scripts/npz_digest.py output (human-readable; subprocess, it reads sys.argv at import)."""
    script = os.path.join(MC.CAMARGO_SCRIPTS, 'npz_digest.py')
    out = []
    for fn in ('frames.npz', 'seg_table.npz'):
        r = subprocess.run([sys.executable, '-I', '-B', script, os.path.join(child_dir, fn)], capture_output=True,
                           text=True, check=True)
        out.append('== %s/%s\n%s' % (os.path.basename(child_dir), fn, r.stdout))
    return ''.join(out)


# ------------------------------------------------------------------------------------------------ jobs
_STATE = {}


def _job(job):
    """Build one child (runs in a forked worker; SRC and _STATE are inherited)."""
    t0 = time.time()
    src, st = SRC, _STATE
    kind, fold_id, cell = job
    fold = st['folds'][fold_id]
    name = MC.child_name(fold_id, cell)
    base = base_split(src, fold)
    seg = seg_table(st['seg_vals'], src.subjects, fold)
    if kind == 'base':
        norm = norm_block(src, base)
        extra = {'fold': fold_id, 'cell': None, 'diversity': None, 'split_definition': split_definition(fold, None)}
        split = base
    else:
        split, div = diversity_split(src, fold, base, cell, st['v_rows'], st['block_rows'])
        with open(os.path.join(st['out_dir'], MC.child_name(fold_id), 'meta.json')) as f:
            bmeta = json.load(f)
        norm = dict(bmeta['norm'])
        norm['copied_from'] = MC.child_name(fold_id)
        norm['note'] = 'diversity cell: the norm of the base fold child (its 16 training subjects), PRE_SPEC.md section 7'
        extra = {'fold': fold_id, 'cell': cell, 'diversity': div,
                 'split_definition': split_definition(fold, cell, {'train_subjects_selected': div['subjects']})}
    entry = write_child(os.path.join(st['out_dir'], name), src, split, norm, seg, extra, st['created'], st['overwrite'])
    listing = npz_listing(os.path.join(st['out_dir'], name)) if st['listing'] else ''
    c = entry['counts']['usable_by_split']
    return name, entry, listing, ('%s: usable rows %s; %.1f s' % (
        name, ', '.join('%s %d' % (k, c[k]) for k in ('train', 'val', 'excluded')), time.time() - t0))


def run_jobs(jobs, workers):
    if workers <= 1 or len(jobs) <= 1:
        return [_job(j) for j in jobs]
    ctx = mp.get_context('fork')
    with ctx.Pool(min(workers, len(jobs))) as pool:
        return pool.map(_job, jobs, chunksize=1)


def write_manifest(out_dir, created, overwrite):
    """MANIFEST.json over every child directory of out_dir (recomputing sha256 and child_digest)."""
    children = {}
    for name in sorted(os.listdir(out_dir)):
        d = os.path.join(out_dir, name)
        if not os.path.isdir(d) or not re.match(MC.CHILD_RE, name):
            continue
        with open(os.path.join(d, 'meta.json')) as f:
            m = json.load(f)
        sums = {fn: MC.sha256_file(os.path.join(d, fn)) for fn in CHILD_FILES}
        listed = dict(line.split()[::-1] for line in open(os.path.join(d, 'SHA256SUMS')).read().splitlines())
        if listed != sums:
            raise SystemExit('%s: SHA256SUMS disagrees with the files' % name)
        dig = child_digest(d)
        if dig != m['child_digest']:
            raise SystemExit('%s: child_digest %s != recomputed %s' % (name, m['child_digest'], dig))
        children[name] = {'child_digest': dig, 'sha256': sums,
                          'counts': {'usable_by_split': m['counts']['usable_by_split']},
                          'cell': m['cell'], 'fold': m['fold'], 'created': m['created']}
    obj = {'created': created, 'children': children,
           'note': 'built by exp_revision/matched/scripts/build_children.py (PRE_SPEC.md 16.3)'}
    MC.write_json_atomic(os.path.join(out_dir, 'MANIFEST.json'), obj, overwrite=overwrite)
    return children


def main(argv=None):
    global SRC
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--folds', default='data/folds.json')
    ap.add_argument('--dataset', default='data/dataset_a7')
    ap.add_argument('--segments', default='../../exp_pde_pinn/data/pde_aux/segment_params.npz')
    ap.add_argument('--out-dir', default='data/folds')
    ap.add_argument('--created', required=True, help='build stamp YYYY-MM-DDTHH:MM:SSZ (child stamp = <created>+<child>)')
    ap.add_argument('--only', help='comma-separated child names (default: all 77)')
    ap.add_argument('--a7-split-check', metavar='DIR', help='build one child with the A7 split unchanged into DIR (C4)')
    ap.add_argument('--smoke', metavar='DIR', help='build DIR/f00_notest from the built child f00 (codes 2-4 -> -1)')
    ap.add_argument('--listing', action='store_true', help='write <out-dir>/NPZ_LISTING.txt (npz_digest.py)')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--v-rows', type=int, default=MC.V_ROWS, help='V (tests only; default 450000)')
    ap.add_argument('--block-rows', type=int, default=BLOCK_ROWS, help='block length (tests only; default 1000)')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    if not re.match(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$', a.created):
        raise SystemExit('--created must be YYYY-MM-DDTHH:MM:SSZ')
    dataset, folds_path, seg_path, out_dir = (resolve(a.dataset), resolve(a.folds), resolve(a.segments),
                                              resolve(a.out_dir))
    t0 = time.time()
    with open(folds_path) as f:
        folds = json.load(f)
    if folds.get('version') != VERSION:
        raise SystemExit('folds.json version %r' % folds.get('version'))
    SRC = Source(dataset)
    if folds['subjects'] != SRC.subjects:
        raise SystemExit('folds.json subjects differ from the dataset')
    if folds.get('dataset_created') != SRC.meta.get('created'):
        raise SystemExit('folds.json dataset_created %r != dataset created %r'
                         % (folds.get('dataset_created'), SRC.meta.get('created')))
    _, seg_vals = seg_kept(seg_path, SRC.subjects)
    print('source %s: %d rows, %d usable, %d ID / %d ramp / %d stair usable rows (%.1f s)'
          % (dataset, SRC.n, int(SRC.usable.sum()), int(SRC.id_mask.sum()), int(SRC.ramp_mask.sum()),
             int(SRC.stair_mask.sum()), time.time() - t0))

    if a.a7_split_check:
        d = resolve(a.a7_split_check)
        split = SRC.frames['split'].astype(np.int8).copy()
        norm = norm_block(SRC, split)
        seg = seg_table(seg_vals, SRC.subjects, None)
        extra = {'fold': None, 'cell': None, 'diversity': None,
                 'split_definition': dict(SRC.meta.get('split_definition') or {},
                                          matched_note='A7 split unchanged (gate C4 check child)')}
        e = write_child(d, SRC, split, norm, seg, extra, a.created, a.overwrite)
        print('A7 split check child %s: digest %s, usable %s' % (d, e['child_digest'], e['counts']['usable_by_split']))
        return 0

    if a.smoke:
        sdir = os.path.join(resolve(a.smoke), 'f00_notest')
        base_dir = os.path.join(out_dir, 'f00')
        with open(os.path.join(base_dir, 'meta.json')) as f:
            bmeta = json.load(f)
        if child_digest(base_dir) != bmeta['child_digest']:
            raise SystemExit('f00 digest mismatch')
        with np.load(os.path.join(base_dir, 'frames.npz'), allow_pickle=False) as z:
            split = np.asarray(z['split']).copy()
        split[np.isin(split, (2, 3, 4))] = -1
        with np.load(os.path.join(base_dir, 'seg_table.npz'), allow_pickle=False) as z:
            seg = {k: np.asarray(z[k]) for k in z.files}
        norm = dict(bmeta['norm'])
        norm['copied_from'] = 'f00'
        sd = dict(bmeta['split_definition'])
        sd['smoke'] = 'codes 2, 3 and 4 of f00 set to -1 (integration smoke runs; no test rows)'
        extra = {'fold': 0, 'cell': None, 'diversity': None, 'split_definition': sd,
                 'smoke': {'from': 'f00', 'from_child_digest': bmeta['child_digest'],
                           'rule': 'codes 2, 3 and 4 set to -1; every other code and the norm as in f00'}}
        e = write_child(sdir, SRC, split, norm, seg, extra, a.created, a.overwrite)
        print('smoke child %s: digest %s, usable %s' % (sdir, e['child_digest'], e['counts']['usable_by_split']))
        return 0

    names = [MC.child_name(f) for f in range(MC.N_FOLDS)] + [MC.child_name(f, c) for f in range(MC.N_FOLDS)
                                                              for c in MC.DIV_CELLS]
    if a.only:
        want = [s for s in a.only.split(',') if s]
        bad = [s for s in want if s not in names]
        if bad:
            raise SystemExit('unknown child names %s' % bad)
        names = [n for n in names if n in want]
    for p in [os.path.join(out_dir, n) for n in names] + [os.path.join(out_dir, 'MANIFEST.json')]:
        if os.path.lexists(p) and not a.overwrite:
            raise SystemExit('%s exists (use --overwrite)' % p)
    os.makedirs(out_dir, exist_ok=True)
    _STATE.update(folds={fd['fold']: fd for fd in folds['folds']}, seg_vals=seg_vals, out_dir=out_dir,
                  created=a.created, overwrite=a.overwrite, v_rows=a.v_rows, block_rows=a.block_rows,
                  listing=a.listing)
    jobs = [(('base', MC.parse_child(n)['fold'], None) if MC.parse_child(n)['cell'] is None
             else ('div', MC.parse_child(n)['fold'], MC.parse_child(n)['cell'])) for n in names]
    listings = {}
    for phase in ('base', 'div'):           # diversity children copy the base child's norm
        res = run_jobs([j for j in jobs if j[0] == phase], a.workers)
        for name, entry, listing, line in res:
            listings[name] = listing
            print(line, flush=True)
    children = write_manifest(out_dir, a.created, overwrite=a.overwrite)
    if a.listing:
        lpath = os.path.join(out_dir, 'NPZ_LISTING.txt')
        MC.write_text_atomic(lpath, ''.join(listings[n] for n in sorted(listings)), overwrite=True)
    digests = [c['child_digest'] for c in children.values()]
    stamps = [c['created'] for c in children.values()]
    if len(set(digests)) != len(digests) or len(set(stamps)) != len(stamps):
        raise SystemExit('children are not unique by child_digest and created')
    print('built %d children in %s; MANIFEST lists %d (%.1f s)' % (len(names), out_dir, len(children),
                                                                   time.time() - t0))
    return 0


if __name__ == '__main__':
    sys.exit(main())
