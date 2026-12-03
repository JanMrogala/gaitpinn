#!/usr/bin/env python3
"""evaluate_matched.py - fold-aware evaluator of the matched physics-layer experiment.

Implements PRE_SPEC.md sections 8 (outcomes), 9 (statistics: pooled RMSE, seed-averaged squared errors, the shared subject
matrix over 22, the seed-and-subject bootstrap with m = 2 seed indices per fold, Holm within the families P, S-stairs,
S-info and S-shift, Holm-step CI levels, the reading words of 9.3, the "when" table, decision table and qualifiers of 9.4,
robustness (a)-(g), CI half-width), 10 (wrench analysis; phases.npz in the 16.11 format), 12 (C6 through --pseudo and
--a7-procedure), 13 (refusals: test splits only with --final and an unblind record, --final once), 15 (the data of T1-T9;
the CSV/Markdown tables are written by make_report_matched.py) and 16.12.

Modes (exactly one):
  --val-only   reads metrics.json, curve.csv, pred_val/idx_val only (T1, T8, F9, validation re-check). No test file is opened.
  --pseudo     runs tree written by make_pseudo_tree.py or a synthetic test tree (marker PSEUDO_TREE.json at the tree root and
               "pseudo": true in every run's config.json); test splits of these runs may be read.  Refused for the real
               fetch tree (exp_revision/matched/runs) and for an output in exp_revision/matched/results.
  --final      requires --unblind (the unblind record; its code_sha256 must list the current sha256 of this file and of
               matched_common.py, and of plots_matched.py / make_report_matched.py when listed) and writes
               first_test_read_utc.txt BEFORE the first test file is opened; refused if that stamp exists (one final run).
               On the real fetch tree (exp_revision/matched/runs) --out must be results/eval_files.  Refused while a
               planned run is incomplete or missing (resubmit; never a K3 event, section 6), and (preflight, before any
               test file is opened) while a needed main, stage-1 per-config or planned diversity run lacks done.txt or
               its idx_/pred_ test files, or a B/GB main run lacks its wrench_ test files.  In the other modes such runs
               are named in meta.notes.
  --prespec-record / --k1a  results/eval_files/prespec_sha256.txt and k1a_check.json (local records, no test number)
               are copied into meta for the X9 hash record and the X7 K1a comparison of the report.

Statistics (section 9.1).  Per run, squared errors are summed per cell (subject x condition group x stance x phase x third x
bin5) with bincount; seed averaging is the mean of the per-seed sums (= summing the seed-averaged per-frame squared errors).
For a statistic over kept subjects (K3 drops removed from both arms), draw b uses row b of default_rng(0).integers(0, k,
(n_boot, k)) and, per fold, the 2 seed indices of default_rng(1).integers(0, 3, (n_boot, 11, 2)); a subject's sum in draw
b is the mean of its per-seed sums over the 2 drawn indices; the point estimate is the 3-seed mean.  Seed-0-only contrasts
use seed 0 on both sides without a seed draw.  Fold-cluster: default_rng(0).integers(0, k_f, (n_boot, k_f)) over the kept
folds, seeds averaged.  The subject-only bootstrap (seeds averaged) is identical to evalcommon.boot_ratio where all
subjects are present (checked in tests/test_c6_evaluator.py).

Everything read from run directories is untrusted data: json.load, np.load(allow_pickle=False).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from statistics import NormalDist  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()
import splits_a7 as SA7  # noqa: E402  (camargo/scripts, imported unchanged)

# ------------------------------------------------------------------------------------------------ constants
SPLITS_EVAL = ('val', 'test_primary', 'test_secondary', 'test_level')
TEST_SPLITS = ('test_primary', 'test_secondary', 'test_level')
OOF_SPLITS = TEST_SPLITS
SPLIT_SHORT = {'val': 'validation', 'test_primary': 'ramps', 'test_secondary': 'stairs',
               'test_level': 'ID of the unseen subjects'}
A7_CODES = {'test_primary': (2,), 'test_secondary': (3,), 'test_level': (0, 1)}   # dataset_a7 codes of the OOF frame sets
EXPECTED_OOF_ROWS = {'test_primary': 912_211, 'test_secondary': 472_312, 'test_level': 5_725_988}
JOINTS = ('hip', 'knee', 'ankle')
N_PHASE, N_THIRD, N_BIN5 = 9, 4, 6          # codes -1..7, -1..2, -1..4 shifted by +1
PHASE_NAMES = ('not evaluated', 'SW', 'DS1', 'SS1', 'SS2', 'DS2', 'NSS', 'MULTI', 'INC')   # index = code + 1
THIRD_NAMES = ('n/a', 'early', 'mid', 'late')
BIN5_NAMES = ('n/a', '[0, 20) %', '[20, 40) %', '[40, 60) %', '[60, 80) %', '[80, 100] %')
CONDITIONS = ('ID', 'ramp ascent', 'ramp descent', 'stair ascent', 'stair descent')
WRENCH_COMP = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')      # forward, vertical, right; forces in BW, moments in BW m
N_WCOL = 54                                            # wrench accumulator columns (see _wrench_cols)
METRIC_KEYS = ('selection_metric', 'best_check', 'checks_run', 'steps_to_best', 'rows_seen_at_best', 'n_params',
               'train_seconds', 'stop_reason', 'n_attempts')
COST_KEYS = METRIC_KEYS + ('total_seconds', 'val_seconds_mean', 'rows_seen_total', 'steps_per_check_mean',
                           'n_tiles_train', 'resumed_from_check')
WORD_LOWER = {'default': 'lower RMSE with the physics layer', 'info': 'lower RMSE than the direct model given tau0n and Bg',
              'seg': 'lower RMSE with the segment properties', 'deg': 'smaller degradation with the physics layer'}
WORD_HIGHER = {'default': 'higher RMSE with the physics layer', 'info': 'higher RMSE than the direct model given tau0n and Bg',
               'seg': 'higher RMSE with the segment properties', 'deg': 'larger degradation with the physics layer'}
WORD_KIND = {'S3': 'info', 'S4': 'info', 'S5': 'seg', 'S6': 'seg', 'S7': 'deg', 'S8': 'deg'}
ND = 'no detectable difference'
S1_NOTE = '(S1 was not powered for a loss of the A7 size, section 9.5)'
S2_NOTE = ('(S2 had about 80 % planned power for a loss of the A7 size at its Holm step-1 level, with no margin, '
           'section 9.5)')
Q_FOLD = '(not robust to fold-level resampling)'
Q_SEED = '(not robust across seeds)'
Q_WEIGHT = '(not robust to subject weighting)'
Q_BCA = '(not robust to the interval method)'
UNADJ_NOTE = '(unadjusted 95 % CI excludes 1; not detectable after the multiplicity adjustment)'
FIVE_PCT = 'the CI excludes differences larger than 5 %'
MC_TIER_INDEX = {'T0': 0, 'T1': 1, 'T2': 2, 'T3': 3, 'T4': 4}


class Refused(Exception):
    """A blinding or protocol refusal (section 13)."""


def _nan():
    return float('nan')


def isfin(x):
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    return o


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def fmt_bound(v, n=3):
    """A CI bound; if it would print as 1.000 while differing from 1, add decimals (max 6) so its side of 1 shows."""
    if not isfin(v):
        return 'n/a'
    s, k = '%.*f' % (n, v), n
    while v != 1 and float(s) == 1.0 and k < 6:
        k += 1
        s = '%.*f' % (k, v)
    return s


def fmt_rci(ratio, ci, level=None, n=3):
    """'0.912 [0.851, 0.973]' (with ' (97.5 % CI)' when a level is given)."""
    if not isfin(ratio):
        return 'n/a'
    s = '%.*f' % (n, ratio)
    if ci is not None and len(ci) == 2 and isfin(ci[0]) and isfin(ci[1]):
        s += ' [%s, %s]' % (fmt_bound(ci[0], n), fmt_bound(ci[1], n))
    if level is not None:
        s += ' (%s %% CI)' % fmt_level(level)
    return s


def fmt_level(level):
    """97.5 -> '97.5', 98.333 -> '98.33', 95 -> '95'."""
    s = '%.2f' % level
    return s.rstrip('0').rstrip('.')


def utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def subj_num(name):
    return int(re.search(r'(\d+)', str(name)).group(1))


# ------------------------------------------------------------------------------------------------ design
class Design:
    """folds.json (section 16.2): sorted subject names, the 11 folds, the fold of each subject's test role."""

    def __init__(self, path):
        d = read_json(path)
        self.path = os.path.abspath(path)
        self.raw = d
        self.subjects = list(d['subjects'])
        if self.subjects != sorted(self.subjects) or len(self.subjects) != 22:
            raise ValueError('%s: subjects must be the 22 sorted names' % path)
        self.nums = [subj_num(s) for s in self.subjects]
        self.folds = sorted(d['folds'], key=lambda x: int(x['fold']))
        if [int(f['fold']) for f in self.folds] != list(range(MC.N_FOLDS)):
            raise ValueError('%s: folds must be 0..10' % path)
        pos = {s: i for i, s in enumerate(self.subjects)}
        self.fold_of_subject = np.full(22, -1, dtype=np.int64)
        for f in self.folds:
            for s in f['test']:
                if self.fold_of_subject[pos[s]] >= 0:
                    raise ValueError('%s: subject %s is a test subject twice' % (path, s))
                self.fold_of_subject[pos[s]] = int(f['fold'])
        if (self.fold_of_subject < 0).any():
            raise ValueError('%s: not every subject is a test subject once' % path)
        self.test = {int(f['fold']): [pos[s] for s in f['test']] for f in self.folds}
        self.val = {int(f['fold']): [pos[s] for s in f['val']] for f in self.folds}
        self.train = {int(f['fold']): [pos[s] for s in f['train']] for f in self.folds}
        self.lut = np.full(max(self.nums) + 1, -1, dtype=np.int64)
        for i, k in enumerate(self.nums):
            self.lut[k] = i


def folds_from_rule(subjects):
    """The section 3 rule (stand-in for make_folds.py in tests): returns a folds.json-like dict."""
    subjects = sorted(subjects)
    perm = np.random.default_rng(MC.FOLD_SEED).permutation(len(subjects))
    order = [subjects[i] for i in perm]
    groups = [sorted(order[2 * g:2 * g + 2]) for g in range(MC.N_FOLDS)]
    folds = []
    for f in range(MC.N_FOLDS):
        test = groups[f]
        val = sorted(groups[(f + 1) % 11] + groups[(f + 2) % 11])
        train = sorted(s for s in subjects if s not in test and s not in val)
        nested = [train[i] for i in np.random.default_rng([MC.FOLD_SEED, f]).permutation(16)]
        folds.append(dict(fold=f, test=test, val=val, train=train, nested_order=nested))
    return dict(version='matched-1', seed=MC.FOLD_SEED, subjects=subjects, permutation=[int(i) for i in perm],
                groups=groups, folds=folds, rule='section 3 (stand-in built by folds_from_rule)')


# ------------------------------------------------------------------------------------------------ frames
def _groups(split, mode, cond, lab):
    """Condition group of every row and the group names: test_primary incline x direction (12), test_secondary height x
    direction (8) (splits_a7.condition_groups), test_level treadmill / level-ground walk / level-ground other, val
    treadmill / level ground.  Rows matching no group get an appended 'other' group."""
    if split == 'test_level':
        g = np.where(mode == 0, 0, np.where(lab == 'walk', 1, 2)).astype(np.int64)
        return g, ['treadmill', 'level-ground walk', 'level-ground other']
    if split == 'val':
        g = np.where(mode == 0, 0, 1).astype(np.int64)
        return g, ['treadmill', 'level ground']
    spec = SA7.condition_groups()[split]
    g = np.full(mode.shape, -1, dtype=np.int64)
    names = []
    for gi, (name, mcode, cv, labs) in enumerate(spec):
        m = mode == mcode
        if cv is not None:
            m &= np.abs(cond - cv) <= SA7.COND_TOL
        if labs is not None:
            m &= np.isin(lab, labs)
        g[m & (g < 0)] = gi
        names.append(name)
    if (g < 0).any():
        g[g < 0] = len(names)
        names.append('other')
    return g, names


class OOF:
    """One out-of-fold frame set (test_primary, test_secondary or test_level): the usable dataset rows of the A7 codes of
    the split (every row is a test row of exactly one fold), with subject, fold, group, stance and phase codes and the cell
    index of every row.  Y is gathered lazily (only when predictions are read)."""

    def __init__(self, data, split):
        self.split = split
        fr = data.fr
        m = data.usable & np.isin(fr['split'], A7_CODES[split])
        self.rows = np.flatnonzero(m).astype(np.int64)
        n = self.rows.size
        self.subj = data.design.lut[fr['subj'][self.rows].astype(np.int64)]
        if (self.subj < 0).any():
            raise ValueError('%s: rows of a subject outside folds.json' % split)
        self.fold = data.design.fold_of_subject[self.subj]
        lab = data.lab_str[fr['label_id'][self.rows].astype(np.int64)]
        self.group, self.group_names = _groups(split, fr['mode'][self.rows].astype(np.int64),
                                               fr['cond'][self.rows].astype(np.float64), lab)
        self.G = len(self.group_names)
        self.stance = fr['stance'][self.rows].astype(np.int64)
        ph = data.phases
        if ph is not None:
            self.phase = ph['phase'][self.rows].astype(np.int64) + 1
            self.third = ph['third'][self.rows].astype(np.int64) + 1
            self.bin5 = ph['bin5'][self.rows].astype(np.int64) + 1
        else:
            self.phase = np.zeros(n, dtype=np.int64)
            self.third = np.zeros(n, dtype=np.int64)
            self.bin5 = np.zeros(n, dtype=np.int64)
        self.kc = self.G * 2 * N_PHASE * N_THIRD * N_BIN5          # full cells per subject
        self.wcell = ((((self.group * 2 + self.stance) * N_PHASE + self.phase) * N_THIRD + self.third) * N_BIN5
                      + self.bin5)
        self.cell = self.subj * self.kc + self.wcell
        self.n_cells = 22 * self.kc
        self.N = np.bincount(self.cell, minlength=self.n_cells).astype(np.float64)
        self.bcell = (self.subj * self.G + self.group) * 2 + self.stance    # basic cells
        self.n_bcells = 22 * self.G * 2
        self.NB = np.bincount(self.bcell, minlength=self.n_bcells).astype(np.float64)
        self._data = data
        self._y = None
        self.fold_rows = {f: self.rows[self.fold == f] for f in range(MC.N_FOLDS)}
        self.fold_pos = {f: np.flatnonzero(self.fold == f) for f in range(MC.N_FOLDS)}

    def y(self):
        if self._y is None:
            self._y = self._data.gather('Y', self.rows)
        return self._y


class Data:
    """dataset_a7 frames + folds.json (+ optional children and phases.npz).  Split codes per fold are derived from the
    dataset's A7 codes and the folds (section 4: 1 = ID rows of the 4 validation subjects, 2/3 = ramp/stair rows of the 2
    test subjects, 4 = their ID rows); where a child directory exists, its frames.npz split is read and must agree on
    every usable row."""

    FR_KEYS = ('valid', 'stance', 'subj', 'mode', 'cond', 'label_id', 'trial_id', 'split')

    def __init__(self, dataset, design, children=None, phases=None, require_children=False):
        self.dir = os.path.abspath(dataset)
        self.design = design
        self.meta = read_json(os.path.join(self.dir, 'meta.json'))
        with np.load(os.path.join(self.dir, 'frames.npz'), allow_pickle=False) as z:
            self.fr = {k: z[k] for k in self.FR_KEYS}
        self.Y = np.load(os.path.join(self.dir, 'Y.npy'), mmap_mode='r')
        n = self.Y.shape[0]
        self.n = n
        finite = np.zeros(n, dtype=bool)
        for a in range(0, n, 1 << 21):
            finite[a:a + (1 << 21)] = np.isfinite(self.Y[a:a + (1 << 21)]).all(axis=1)
        self.usable = self.fr['valid'].astype(bool) & finite
        self.lab_str = np.array(list(self.meta['labels']) + [''])
        self.phases = None
        self.phases_path = None
        if phases and os.path.exists(phases):
            with np.load(phases, allow_pickle=False) as z:
                self.phases = {k: z[k] for k in ('phase', 'third', 'bin5', 'contact_id')}
            for k, v in self.phases.items():
                if v.shape != (n,):
                    raise ValueError('%s: %s has shape %s, dataset has %d rows' % (phases, k, v.shape, n))
            self.phases_path = os.path.abspath(phases)
        self.children = os.path.abspath(children) if children else None
        self.child_checked = {}
        self._codes = {}
        for f in range(MC.N_FOLDS):
            name = MC.child_name(f)
            cdir = os.path.join(self.children, name) if self.children else None
            if cdir and os.path.exists(os.path.join(cdir, 'frames.npz')):
                with np.load(os.path.join(cdir, 'frames.npz'), allow_pickle=False) as z:
                    child = z['split'].astype(np.int64)
                der = self.derived_codes(f)
                if child.shape != der.shape or not np.array_equal(child[self.usable], der[self.usable]):
                    raise ValueError('child %s: split codes differ from the folds.json rule on usable rows' % name)
                self.child_checked[name] = True
            elif require_children:
                raise Refused('child %s not found under %s (required in --final)' % (name, self.children))
            else:
                self.child_checked[name] = False
        self.oof = {}

    def derived_codes(self, f):
        """Section 4 split codes of base child f on every row (usable rows only are meaningful)."""
        if f in self._codes:
            return self._codes[f]
        a7 = self.fr['split'].astype(np.int64)
        si = self.design.lut[self.fr['subj'].astype(np.int64)]
        idrow = (a7 == 0) | (a7 == 1)
        code = np.full(self.n, -1, dtype=np.int64)
        test = np.isin(si, self.design.test[f])
        val = np.isin(si, self.design.val[f])
        train = np.isin(si, self.design.train[f])
        code[train & idrow] = 0
        code[val & idrow] = 1
        code[test & (a7 == 2)] = 2
        code[test & (a7 == 3)] = 3
        code[test & idrow] = 4
        self._codes[f] = code
        return code

    def indices(self, f, split):
        """Usable rows of split in base child f (the child's indices(split))."""
        code = {'train': 0, 'val': 1, 'test_primary': 2, 'test_secondary': 3, 'test_level': 4}[split]
        return np.flatnonzero(self.usable & (self.derived_codes(f) == code)).astype(np.int64)

    def get_oof(self, split):
        if split not in self.oof:
            self.oof[split] = OOF(self, split)
        return self.oof[split]

    def gather(self, name, rows, dtype=np.float64, chunk=1 << 20):
        mm = self.Y if name == 'Y' else np.load(os.path.join(self.dir, name + '.npy'), mmap_mode='r')
        out = np.empty((rows.size,) + tuple(mm.shape[1:]), dtype=dtype)
        for a in range(0, rows.size, chunk):
            out[a:a + chunk] = mm[rows[a:a + chunk]]
        return out


# ------------------------------------------------------------------------------------------------ runs and blinding
def _inside(path, root):
    """True if path is root or lies below it (real paths; 'runs_pseudo_a7' is not inside 'runs')."""
    p, r = os.path.realpath(path), os.path.realpath(root)
    return os.path.commonpath([p, r]) == r


class Access:
    """Blinding guard (section 13): which prediction files may be opened."""

    def __init__(self, mode, runs_root, out_dir, unblind=None):
        self.mode = mode
        self.runs_root = os.path.abspath(runs_root)
        self.out_dir = os.path.abspath(out_dir)
        self.stamp_path = os.path.join(self.out_dir, 'first_test_read_utc.txt')
        self.stamped = False
        self.unblind = unblind
        self.test_files_opened = 0
        if mode == 'pseudo':
            marker = os.path.join(self.runs_root, 'PSEUDO_TREE.json')
            if not os.path.exists(marker):
                raise Refused('--pseudo: %s has no PSEUDO_TREE.json (not a pseudo or synthetic tree)' % self.runs_root)
            real = os.path.join(MC.MATCHED, 'runs')
            if _inside(self.runs_root, real):
                raise Refused('--pseudo refuses the real fetch tree %s' % real)
            if _inside(self.out_dir, os.path.join(MC.MATCHED, 'results')):
                raise Refused('--pseudo refuses to write into exp_revision/matched/results')
            self.pseudo_kind = read_json(marker).get('kind')
        if mode == 'final':
            if os.path.exists(self.stamp_path):
                raise Refused('--final runs once: %s exists' % self.stamp_path)

    def stamp(self):
        """Write first_test_read_utc.txt before the first test file of a --final run is opened."""
        if self.mode == 'final' and not self.stamped:
            MC.write_text_atomic(self.stamp_path, utc_now() + '\n', overwrite=False)
            self.stamped = True

    def check(self, run, split):
        if split == 'val':
            return
        if split not in TEST_SPLITS:
            raise ValueError('unknown split %r' % split)
        if self.mode == 'final':
            self.stamp()
        elif self.mode == 'pseudo':
            if not run.pseudo:
                raise Refused('%s: run without the pseudo marker in a --pseudo tree' % run.name)
        else:
            raise Refused('split %s (codes 2-4) refused without --final and an unblind record (run %s)'
                          % (split, run.name))
        self.test_files_opened += 1


class Run:
    """One run directory (name parsed by matched_common.parse_run_name)."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.p = MC.parse_run_name(self.name)
        self.done = os.path.exists(os.path.join(path, 'done.txt'))
        cfg_path = os.path.join(path, 'config.json')
        self.config = read_json(cfg_path) if os.path.exists(cfg_path) else {}
        self.pseudo = bool(self.config.get('pseudo', False))
        met_path = os.path.join(path, 'metrics.json')
        met = read_json(met_path) if os.path.exists(met_path) else {}
        self.metrics = {k: met.get(k) for k in COST_KEYS}
        self.status = 'usable'

    def has(self, split, what='pred'):
        return os.path.exists(os.path.join(self.path, '%s_%s.npy' % (what, split)))

    def load(self, split, access, what='pred'):
        access.check(self, split)
        idx = np.load(os.path.join(self.path, 'idx_%s.npy' % split), allow_pickle=False)
        arr = np.load(os.path.join(self.path, '%s_%s.npy' % (what, split)), allow_pickle=False)
        want = 6 if what == 'wrench' else 3
        if idx.ndim != 1 or arr.ndim != 2 or arr.shape != (idx.size, want):
            raise ValueError('%s: %s_%s.npy shape %s vs idx %s' % (self.name, what, split, arr.shape, idx.shape))
        return idx.astype(np.int64), arr.astype(np.float64)

    def curve(self):
        p = os.path.join(self.path, 'curve.csv')
        if not os.path.exists(p):
            return None
        with open(p) as fh:
            rows = list(csv.DictReader(fh))
        if not rows or 'check' not in rows[0]:
            return None
        out = dict(check=[], rows_seen=[], val_rmse=[])
        for r in rows:
            try:
                out['check'].append(int(r['check']))
                out['rows_seen'].append(int(float(r['rows_seen'])))
                v = float(r['val_rmse'])
                out['val_rmse'].append(v if math.isfinite(v) else None)
            except (KeyError, ValueError):
                continue
        return out


def find_runs(root):
    """Run directories at depth 1 or 2 under root (runs/<run> or runs/<stage>/<run>), keyed by run name; a duplicate
    name is refused.  Directories whose names do not parse as run names are not runs (e.g. logs/)."""
    runs = {}
    root = os.path.abspath(root)

    def add(path):
        name = os.path.basename(path)
        try:
            MC.parse_run_name(name)
        except ValueError:
            return False
        if name in runs:
            raise ValueError('duplicate run name %s (%s and %s)' % (name, runs[name].path, path))
        runs[name] = Run(path)
        return True
    if not os.path.isdir(root):
        raise ValueError('runs directory %s does not exist' % root)
    for entry in sorted(os.listdir(root)):
        p = os.path.join(root, entry)
        if not os.path.isdir(p) or add(p):
            continue
        for sub in sorted(os.listdir(p)):
            q = os.path.join(p, sub)
            if os.path.isdir(q):
                add(q)
    return runs


def run_status(run, const_rmse):
    """Section 6 run status: incomplete (no done.txt), failed (numerical), usable (flags: non-finite after a finite best)."""
    if run.pseudo:
        return 'usable', []
    if not run.done:
        return 'incomplete', []
    m = run.metrics
    sm, bc, sr = m.get('selection_metric'), m.get('best_check'), m.get('stop_reason')
    if sr == 'non_finite_training_loss' and (bc in (0, None)):
        return 'failed', ['non-finite, no finite check']
    if not isfin(sm):
        return 'failed', ['selection_metric not finite']
    if isfin(const_rmse) and float(sm) >= float(const_rmse):
        return 'failed', ['selection_metric >= constant predictor']
    flags = ['non-finite after a finite best check'] if sr == 'non_finite_training_loss' else []
    return 'usable', flags


# ------------------------------------------------------------------------------------------------ resampling
_DRAW_CACHE = {}


def count_matrix(k, n_boot, seed=0):
    """Counts (n_boot, k) of default_rng(seed).integers(0, k, (n_boot, k)), built exactly as evalcommon.boot_ratio does."""
    key = (k, n_boot, seed)
    if key not in _DRAW_CACHE:
        draws = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
        C = np.zeros((n_boot, k))
        np.add.at(C, (np.arange(n_boot)[:, None], draws), 1.0)
        _DRAW_CACHE[key] = C
    return _DRAW_CACHE[key]


def seed_draw_array(n_boot):
    """matched_common.seed_draws(n_boot) (cached; one array shared by every statistic)."""
    key = ('seed', n_boot)
    if key not in _DRAW_CACHE:
        _DRAW_CACHE[key] = MC.seed_draws(n_boot)
    return _DRAW_CACHE[key]


class Resampler:
    """Resample counts over a kept-subject set.

    cluster 'subject': row b of default_rng(0).integers(0, k, (n_boot, k)) (k = number of kept subjects);
    cluster 'fold': default_rng(0).integers(0, k_f, (n_boot, k_f)) over the kept folds, a subject gets its fold's count.
    seed_draw True: per fold the 2 seed indices of matched_common.seed_draws(n_boot) (shared by every statistic)."""

    def __init__(self, design, keep, n_boot, cluster='subject', seed_draw=True):
        self.keep = np.asarray(keep, dtype=bool)
        self.idx = np.flatnonzero(self.keep)
        self.k = int(self.idx.size)
        self.n_boot = int(n_boot)
        self.cluster = cluster
        self.fold = design.fold_of_subject[self.idx]
        if cluster == 'subject':
            self.C = count_matrix(self.k, self.n_boot, MC.SUBJECT_DRAW_SEED)
        elif cluster == 'fold':
            kept_folds = np.unique(self.fold)
            kf = kept_folds.size
            pos = {int(f): i for i, f in enumerate(kept_folds)}
            Cf = count_matrix(kf, self.n_boot, MC.FOLD_DRAW_SEED)
            self.C = Cf[:, [pos[int(f)] for f in self.fold]]
            self.kept_folds = kept_folds
        else:
            raise ValueError(cluster)
        self.sd = seed_draw_array(self.n_boot) if seed_draw else None

    def per_subject(self, sse, nj):
        """Seed-mean per-subject e (k,) = sum over joints / nj (evalcommon.boot_ratio order)."""
        s = np.asarray(sse, dtype=np.float64)[:, self.idx]
        return s.mean(axis=0).reshape(self.k, -1).sum(axis=1) / float(nj)

    def draw_e(self, sse, nj):
        """Per-draw per-subject e (n_boot, k) with the seed draw, or None without (seed-averaged then)."""
        s = np.asarray(sse, dtype=np.float64)[:, self.idx]
        if self.sd is None or s.shape[0] == 1:
            return None
        if s.shape[0] != 3:
            raise ValueError('seed draw needs 3 seeds, got %d' % s.shape[0])
        e = s.reshape(3, self.k, -1).sum(axis=2) / float(nj)                        # (3, k)
        ar = np.arange(self.k)
        i0 = self.sd[:, self.fold, 0]
        i1 = self.sd[:, self.fold, 1]
        return (e[i0, ar] + e[i1, ar]) / 2.0

    def sums(self, sse, nj):
        """(n_boot,) weighted sums of the term's e over the resampled subjects."""
        X = self.draw_e(sse, nj)
        if X is None:
            return self.C @ self.per_subject(sse, nj)
        return (self.C * X).sum(axis=1)

    def counts(self, n):
        return self.C @ np.asarray(n, dtype=np.float64)[self.idx]


class Term:
    """Per-seed per-subject squared-error sums (n_seeds, 22, nj) and frame counts (22,) of one arm on one frame subset."""

    def __init__(self, sse, n, seeds, power=1, name=''):
        self.sse = np.asarray(sse, dtype=np.float64)
        self.n = np.asarray(n, dtype=np.float64)
        self.seeds = list(seeds)
        self.power = int(power)
        self.name = name
        self.nj = self.sse.shape[-1]

    def seed_subset(self, seeds):
        pos = [self.seeds.index(s) for s in seeds]
        return Term(self.sse[pos], self.n, seeds, self.power, self.name)


def _n_cancels(terms):
    """True if the frame-count factors cancel (the powers of identical count vectors sum to zero)."""
    groups = []
    for t in terms:
        for g in groups:
            if np.array_equal(g[0], t.n):
                g[1] += t.power
                break
        else:
            groups.append([t.n, t.power])
    return all(p == 0 for _, p in groups)


def _combine(vals, ns, terms, cancel):
    """sqrt(prod (val_t / n_t)^power_t) as sqrt(num / den) (exactly sqrt(a / b) for a 2-term ratio)."""
    num, den = 1.0, 1.0
    for v, n, t in zip(vals, ns, terms):
        if t.power > 0:
            num = num * v
            if not cancel:
                den = den * n
        else:
            den = den * v
            if not cancel:
                num = num * n
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.sqrt(num / den)


def point_value(terms, keep):
    """Point estimate (3-seed mean) of sqrt(prod (sum_s e_t / sum_s n_t)^p) over kept subjects."""
    keep = np.asarray(keep, dtype=bool)
    cancel = _n_cancels(terms)
    vals, ns = [], []
    for t in terms:
        e = t.sse[:, keep].mean(axis=0).reshape(int(keep.sum()), -1).sum(axis=1) / float(t.nj)
        vals.append(e.sum())
        ns.append(t.n[keep].sum())
    return float(_combine(vals, ns, terms, cancel))


def boot_values(terms, rs, unweighted=False):
    """(n_boot,) bootstrap values of the term product with resampler rs (weighted, or the unweighted subject-mean form)."""
    cancel = _n_cancels(terms)
    if not unweighted:
        vals = [rs.sums(t.sse, t.nj) for t in terms]
        ns = [None if cancel else rs.counts(t.n) for t in terms]
        return _combine(vals, ns, terms, cancel)
    present = np.all([t.n[rs.idx] > 0 for t in terms], axis=0).astype(np.float64)
    vals = []
    for t in terms:
        X = rs.draw_e(t.sse, t.nj)
        with np.errstate(divide='ignore', invalid='ignore'):
            if X is None:
                m = np.where(present > 0, rs.per_subject(t.sse, t.nj) / t.n[rs.idx], 0.0)
                vals.append(rs.C @ m)
            else:
                m = np.where(present > 0, X / t.n[rs.idx], 0.0)
                vals.append((rs.C * m).sum(axis=1))
    out = _combine(vals, [None] * len(terms), terms, True) if _sum_powers_zero(terms) else \
        _combine(vals, [rs.C @ present] * len(terms), terms, False)
    out = np.where(rs.C @ present > 0, out, np.nan)
    return out


def _sum_powers_zero(terms):
    return sum(t.power for t in terms) == 0


def point_unweighted(terms, keep):
    keep = np.asarray(keep, dtype=bool)
    present = np.all([t.n[keep] > 0 for t in terms], axis=0)
    if not present.any():
        return _nan()
    vals = []
    for t in terms:
        e = t.sse[:, keep].mean(axis=0).reshape(int(keep.sum()), -1).sum(axis=1) / float(t.nj)
        vals.append((e[present] / t.n[keep][present]).mean())
    return float(_combine(vals, [None] * len(terms), terms, True)) if _sum_powers_zero(terms) else _nan()


def per_subject_values(terms, keep):
    """Per-subject value of the term product (seeds averaged); NaN where a subject has no frames in a term."""
    keep = np.asarray(keep, dtype=bool)
    k = int(keep.sum())
    vals = []
    for t in terms:
        e = t.sse[:, keep].mean(axis=0).reshape(k, -1).sum(axis=1) / float(t.nj)
        with np.errstate(divide='ignore', invalid='ignore'):
            vals.append(e / t.n[keep])
    return _combine(vals, [None] * len(terms), terms, True)


def pct_ci(draws, level):
    """Percentile CI at level (percent) of the finite draws (np.nanpercentile, linear interpolation)."""
    d = np.asarray(draws, dtype=np.float64)
    if not np.isfinite(d).any():
        return [_nan(), _nan()]
    a = (100.0 - level) / 2.0
    return [float(np.nanpercentile(d, a)), float(np.nanpercentile(d, 100.0 - a))]


def boot_p(draws, null=1.0):
    """Bootstrap p = min(1, 2 min(mean(b <= null), mean(b >= null))) over the finite draws."""
    d = np.asarray(draws, dtype=np.float64)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return _nan()
    return float(min(1.0, 2.0 * min(np.mean(d <= null), np.mean(d >= null))))


def p_text(p, n_boot):
    if not isfin(p):
        return 'n/a'
    if p == 0:
        return 'p < %g' % (2.0 / n_boot)
    return 'p = %.4f' % p


def sign_test(values):
    """Exact two-sided sign test (math.comb) of per-subject ratios against 1: n below, n above, p, direction
    ('lower', 'higher' or 'tie')."""
    v = np.asarray([x for x in values if isfin(x)], dtype=np.float64)
    nb, na = int((v < 1).sum()), int((v > 1).sum())
    n = nb + na
    if n == 0:
        return dict(n_below=0, n_above=0, n=0, p=_nan(), direction='tie')
    kmax = max(nb, na)
    tail = sum(math.comb(n, i) for i in range(kmax, n + 1)) / 2.0 ** n
    p = min(1.0, 2.0 * tail)
    direction = 'lower' if nb > na else 'higher' if na > nb else 'tie'
    return dict(n_below=nb, n_above=na, n=n, p=p, direction=direction)


def bca_ci(draws, theta_hat, jack, level):
    """BCa interval (inference m8): z0 from the draws, acceleration from the jackknife values."""
    d = np.asarray(draws, dtype=np.float64)
    d = d[np.isfinite(d)]
    jack = np.asarray(jack, dtype=np.float64)
    jack = jack[np.isfinite(jack)]
    if d.size == 0 or jack.size < 3 or not isfin(theta_hat):
        return [_nan(), _nan()], dict(z0=None, a=None)
    nd = NormalDist()
    prop = float(np.mean(d < theta_hat) + 0.5 * np.mean(d == theta_hat))
    prop = min(max(prop, 1.0 / (d.size + 1)), d.size / (d.size + 1.0))
    z0 = nd.inv_cdf(prop)
    dj = jack.mean() - jack
    den = 6.0 * (np.sum(dj ** 2) ** 1.5)
    a = float(np.sum(dj ** 3) / den) if den > 0 else 0.0
    alpha = (100.0 - level) / 100.0
    out = []
    for z in (nd.inv_cdf(alpha / 2.0), nd.inv_cdf(1.0 - alpha / 2.0)):
        q = nd.cdf(z0 + (z0 + z) / (1.0 - a * (z0 + z)))
        out.append(float(np.percentile(d, 100.0 * q)))
    return out, dict(z0=z0, a=a)


def ci_code(ci):
    """'lower' (CI below 1), 'higher' (above 1), 'nd' (covers 1) or None (not finite)."""
    if ci is None or not (isfin(ci[0]) and isfin(ci[1])):
        return None
    if ci[1] < 1.0:
        return 'lower'
    if ci[0] > 1.0:
        return 'higher'
    return 'nd'


# ------------------------------------------------------------------------------------------------ contrast statistics
def contrast_stats(terms, design, keep, n_boot, seed_mode, robustness=True, bca=False):
    """Every statistic of one ratio contrast (section 9.1).

    seed_mode 'draw' (3 seeds, seed-and-subject bootstrap) or 'seed0'/'seed1'/'mean' (no seed draw).  Returns a dict
    with the draws (key '_draws'; removed before JSON) and the summary numbers."""
    keep = np.asarray(keep, dtype=bool)
    k = int(keep.sum())
    res = dict(n_subjects=k, n_boot=int(n_boot), seed_mode=seed_mode,
               subjects_dropped=[design.subjects[i] for i in np.flatnonzero(~keep)])
    res['n_frames'] = [int(t.n[keep].sum()) for t in terms]
    if k == 0:
        res.update(ratio=_nan(), ci95=[_nan(), _nan()], p=_nan(), _draws={})
        return res
    draw = seed_mode == 'draw'
    rs = Resampler(design, keep, n_boot, 'subject', seed_draw=draw)
    res['ratio'] = point_value(terms, keep)
    bw = boot_values(terms, rs)
    res['n_draws_nan'] = int((~np.isfinite(bw)).sum())
    res['p'] = boot_p(bw)
    res['ci95'] = pct_ci(bw, 95.0)
    draws = dict(w=bw)
    ps = per_subject_values(terms, keep)
    res['per_subject'] = dict(subjects=[design.subjects[i] for i in np.flatnonzero(keep)],
                              folds=[int(design.fold_of_subject[i]) for i in np.flatnonzero(keep)],
                              value=[float(x) if isfin(x) else None for x in ps])
    res['sign'] = sign_test(ps)
    if robustness:
        res['ratio_unweighted'] = point_unweighted(terms, keep)
        bu = boot_values(terms, rs, unweighted=True)
        res['n_draws_unweighted_dropped'] = int((~np.isfinite(bu)).sum())
        draws['u'] = bu
        res['ci95_unweighted'] = pct_ci(bu, 95.0)
        rf = Resampler(design, keep, n_boot, 'fold', seed_draw=False)
        bf = boot_values(terms, rf)
        draws['fold'] = bf
        res['ci95_fold'] = pct_ci(bf, 95.0)
        rsub = Resampler(design, keep, n_boot, 'subject', seed_draw=False)
        bs = boot_values(terms, rsub)
        draws['subject_only'] = bs
        res['ci95_subject_only'] = pct_ci(bs, 95.0)
        lofo = {}
        for f in range(MC.N_FOLDS):
            kk = keep & (design.fold_of_subject != f)
            if kk.sum() and kk.sum() < k:
                lofo[f] = point_value(terms, kk)
        res['lofo'] = lofo
        if all(len(t.seeds) == 3 for t in terms):
            res['per_seed'] = {int(s): point_value([t.seed_subset([s]) for t in terms], keep) for s in terms[0].seeds}
        else:
            res['per_seed'] = {}
        if bca:
            jack = []
            for i in np.flatnonzero(keep):
                kk = keep.copy()
                kk[i] = False
                jack.append(point_value(terms, kk))
            res['_jack'] = jack
    res['_draws'] = draws
    return res


def rmse_stats(term, design, keep, n_boot, seed_mode, level=95.0):
    """Pooled (or per-joint, if term.nj == 1) RMSE with its seed-and-subject (or seed-averaged) bootstrap CI."""
    keep = np.asarray(keep, dtype=bool)
    if keep.sum() == 0 or term.n[keep].sum() == 0:
        return dict(rmse=None, ci95=[None, None], n_frames=0)
    rs = Resampler(design, keep, n_boot, 'subject', seed_draw=(seed_mode == 'draw'))
    t = Term(term.sse, term.n, term.seeds, 1)
    val = point_value([t], keep)
    b = boot_values([t], rs)
    return dict(rmse=val, ci95=pct_ci(b, level), n_frames=int(term.n[keep].sum()), n_subjects=int(keep.sum()))


def diff_stats(tx, ty, design, keep, n_boot, seed_mode, scale=1.0):
    """Difference of summed squared errors sum(e_X) - sum(e_Y) (x scale) with its bootstrap CI (section 10 dSSE)."""
    keep = np.asarray(keep, dtype=bool)
    rs = Resampler(design, keep, n_boot, 'subject', seed_draw=(seed_mode == 'draw'))
    ex = tx.sse[:, keep].mean(axis=0).reshape(int(keep.sum()), -1).sum(axis=1)
    ey = ty.sse[:, keep].mean(axis=0).reshape(int(keep.sum()), -1).sum(axis=1)
    val = float((ex.sum() - ey.sum()) * scale)
    b = (rs.sums(tx.sse, 1) - rs.sums(ty.sse, 1)) * scale
    return dict(value=val, ci95=pct_ci(b, 95.0), n_frames=int(tx.n[keep].sum())), b, rs


def strip(d):
    """Remove private keys (draws) before JSON."""
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if not str(k).startswith('_')}
    if isinstance(d, list):
        return [strip(v) for v in d]
    return d


# ------------------------------------------------------------------------------------------------ Holm and reading
def holm(p_by_id, alpha=MC.ALPHA):
    """Holm over the estimable contrasts of one family.  Returns {id: dict(step, level, p_holm, rejected_p)} and the
    order (ascending p, ties by register order).  p_holm is the Holm-adjusted p (running max of (m - r) p); within a
    tie block it equals (m - r0) p of the block's first position r0, the strictest level (Amendment M2 Q1)."""
    ids = list(p_by_id)
    m = len(ids)
    order = sorted(ids, key=lambda c: (p_by_id[c] if isfin(p_by_id[c]) else 2.0, ids.index(c)))
    levels = MC.holm_levels(m, alpha) if m else []
    out, run = {}, 0.0
    for r, c in enumerate(order):
        p = p_by_id[c]
        adj = min(1.0, (m - r) * p) if isfin(p) else _nan()
        run = max(run, adj) if isfin(adj) else _nan()
        out[c] = dict(step=r + 1, level=levels[r], p_holm=run)
    return out, order


def tie_blocks(order, p_by):
    """Consecutive runs of equal finite p-values in Holm order (Amendment M2 Q1): lists of 0-based positions."""
    blocks, i = [], 0
    while i < len(order):
        j = i + 1
        if isfin(p_by[order[i]]):
            while j < len(order) and isfin(p_by[order[j]]) and p_by[order[j]] == p_by[order[i]]:
                j += 1
        blocks.append(list(range(i, j)))
        i = j
    return blocks


def read_family(entries, alpha=MC.ALPHA):
    """Mechanical reading of one family (section 9.3) with the agreement rule and Amendment M2 (Q1, Q2).

    entries: {id: stats dict with '_draws'['w'], 'ratio', 'p'} of the estimable contrasts.  Sets on each entry: holm_step
    (the step of its tie block), holm_position, holm_level (the CI level reported), p_holm, ci_holm, decision
    ('lower'/'higher'/'nd'), rejected, flags (tie block, p/CI disagreement, direction disagreement, Holm stopped at a
    downgraded contrast), and returns the family summary.

    Q1: equal p-values form a tie block; every member is tested at the strictest (lowest-step) level of the block, and a
    non-rejection anywhere in the block stops the whole block (no member of the block and no later contrast rejects).
    Q2: if the Holm-adjusted p and the Holm-level CI both reject but the point ratio lies on the other side of 1 from the
    CI, the contrast reads "no detectable difference" with the flag "point estimate and CI disagree in direction", and
    Holm stops there."""
    p_by = {c: e['p'] for c, e in entries.items()}
    h, order = holm(p_by, alpha)
    m = len(order)
    levels = MC.holm_levels(m, alpha) if m else []
    blocks = tie_blocks(order, p_by)
    stopped_at = None
    stop_reason = None
    stopped_by = []
    tie_summary = []
    for blk in blocks:
        r0 = blk[0]
        members = [order[r] for r in blk]
        if len(members) > 1:
            tie_summary.append(dict(members=members, step=r0 + 1, level=levels[r0]))
        for r in blk:
            c = order[r]
            e = entries[c]
            e['holm_step'] = r0 + 1
            e['holm_position'] = r + 1
            e['p_holm'] = h[c]['p_holm']
            e['flags'] = list(e.get('flags', []))
            e.pop('direction_disagreement', None)
            if len(members) > 1:
                tied = [d for d in members if d != c]
                e['tied_p_with'] = tied
                e['flags'].append('tied p with %s: tie block tested at Holm step %d (%s %%, the strictest level of the '
                                  'block); a non-rejection in the block stops the whole block (Amendment M2 Q1)'
                                  % (', '.join(tied), r0 + 1, fmt_level(levels[r0])))
        if stopped_at is None:
            lvl = levels[r0]
            status = {}
            for c in members:
                e = entries[c]
                ci = pct_ci(e['_draws']['w'], lvl)
                p_rej = isfin(e['p_holm']) and e['p_holm'] < alpha
                ci_rej = ci_code(ci) in ('lower', 'higher')
                e['holm_level'] = lvl
                e['ci_holm'] = ci
                if p_rej and ci_rej:
                    status[c] = 'reject' if ci_code(ci) == ('lower' if e['ratio'] < 1 else 'higher') else 'direction'
                elif p_rej:
                    status[c] = 'ci covers 1'
                else:
                    status[c] = 'ci only' if ci_rej else 'not rejected'
            if all(s == 'reject' for s in status.values()):
                for c in members:
                    e = entries[c]
                    e['rejected'] = True
                    e['decision'] = 'lower' if e['ratio'] < 1 else 'higher'
                continue
            # the block stops Holm: no member of the block and no later contrast rejects
            downgraded = [c for c in members if status[c] in ('direction', 'ci covers 1')]
            stopped_at = r0
            stop_reason = 'downgrade' if downgraded else 'not rejected'
            stopped_by = downgraded if downgraded else [c for c in members if status[c] in ('ci only', 'not rejected')]
            for c in members:
                e = entries[c]
                e['rejected'] = False
                e['decision'] = 'nd'
                st = status[c]
                if st == 'direction':
                    e['direction_disagreement'] = True
                    e['flags'].append('point estimate and CI disagree in direction')
                    e['flags'].append('Holm stopped at this downgraded contrast')
                elif st == 'ci covers 1':
                    e['flags'].append('p/CI disagreement: Holm-adjusted p < %.2f but the %s %% CI covers 1; reported as %s'
                                      % (alpha, fmt_level(lvl), ND))
                    e['flags'].append('Holm stopped at this downgraded contrast')
                elif st == 'ci only':
                    e['flags'].append('p/CI disagreement: the %s %% CI excludes 1 but the Holm-adjusted p is not below '
                                      '%.2f; reported as %s' % (fmt_level(lvl), alpha, ND))
                elif st == 'reject':
                    e['flags'].append('not rejected: its tie block stopped at %s; reported as %s'
                                      % (', '.join(stopped_by), ND))
        else:
            lvl = levels[stopped_at]
            for c in members:
                e = entries[c]
                ci = pct_ci(e['_draws']['w'], lvl)
                e['holm_level'] = lvl
                e['ci_holm'] = ci
                e['rejected'] = False
                e['decision'] = 'nd'
                if ci_code(ci) in ('lower', 'higher'):
                    e['flags'].append('p/CI disagreement: the %s %% CI excludes 1 but Holm stopped earlier; reported as %s'
                                      % (fmt_level(lvl), ND))
                if stop_reason == 'downgrade':
                    e['flags'].append('not tested: Holm stopped at the downgraded contrast %s' % ', '.join(stopped_by))
                if isfin(e['p_holm']) and e['p_holm'] < alpha:
                    e['flags'].append('Holm-adjusted p below %.2f but Holm stopped earlier' % alpha)
    return dict(m=m, order=order, levels=levels,
                stopped_at_step=(stopped_at + 1) if stopped_at is not None else None, stop_reason=stop_reason,
                stopped_by=stopped_by, tie_blocks=tie_summary)


def reading_text(cid, e):
    """The 9.3 words of a family contrast, with the 5 % additions, unadjusted note, S1/S2 parentheses and the robustness
    qualifiers (robust flags computed by robustness_flags)."""
    kind = WORD_KIND.get(cid, 'default')
    lvl = e['holm_level']
    ci = e['ci_holm']
    parts = []
    if e['decision'] == 'lower':
        w = WORD_LOWER[kind]
        if isfin(ci[1]) and ci[1] < 0.95:
            w += ' by at least 5 %'
        parts.append(w)
    elif e['decision'] == 'higher':
        parts.append(WORD_HIGHER[kind])
    else:
        w = ND
        if isfin(ci[0]) and isfin(ci[1]) and ci[0] >= 0.95 and ci[1] <= 1.0 / 0.95:
            w += '; ' + FIVE_PCT
        # Amendment M2 Q2: a direction disagreement (point ratio and Holm-level CI on different sides of 1) is not a
        # multiplicity non-rejection, so the fixed unadjusted-95 % note is not used for it (the T2 flag states it)
        if ci_code(e.get('ci95')) in ('lower', 'higher') and not e.get('direction_disagreement'):
            w += ' ' + UNADJ_NOTE
        if cid == 'S1':
            w += ' ' + S1_NOTE
        if cid == 'S2':
            w += ' ' + S2_NOTE
        parts.append(w)
    quals = robustness_qualifiers(cid, e, lvl)
    e['qualifiers'] = quals
    return ' '.join(parts + quals)


def robustness_flags(cid, e, lvl):
    """(a)-(g) at the contrast's reported level (section 9.1/9.3)."""
    dec = e['decision']
    d = e['_draws']
    rob = {}
    ci_f = pct_ci(d['fold'], lvl) if 'fold' in d else [_nan(), _nan()]
    rob['a'] = dict(ci_fold=ci_f, level=lvl, code=ci_code(ci_f))
    rob['b'] = dict(e['sign'])
    rob['c'] = dict(lofo={str(k): v for k, v in e.get('lofo', {}).items()},
                    range=[min(e['lofo'].values()), max(e['lofo'].values())] if e.get('lofo') else None)
    ci_u = pct_ci(d['u'], lvl) if 'u' in d else [_nan(), _nan()]
    rob['d'] = dict(ratio_unweighted=e.get('ratio_unweighted'), ci_unweighted=ci_u, level=lvl, code=ci_code(ci_u))
    rob['e'] = dict(ci95_subject_only=e.get('ci95_subject_only'))
    rob['f'] = dict(per_seed={str(k): v for k, v in e.get('per_seed', {}).items()})
    if '_jack' in e:
        ci_b, info = bca_ci(d['w'], e['ratio'], e['_jack'], lvl)
        rob['g'] = dict(ci_bca=ci_b, level=lvl, code=ci_code(ci_b), **info)
    # qualifier triggers
    trig = {}
    if dec in ('lower', 'higher'):
        trig['fold'] = (rob['a']['code'] not in (dec,)) or (rob['b']['direction'] != dec)
        ps = list(e.get('per_seed', {}).values())
        trig['seed'] = bool(ps) and not all(isfin(v) and ((v < 1) if dec == 'lower' else (v > 1)) for v in ps)
    else:
        trig['fold'] = False
        trig['seed'] = False
    trig['weight'] = rob['d']['code'] is not None and rob['d']['code'] != dec
    trig['bca'] = ('g' in rob) and rob['g']['code'] is not None and rob['g']['code'] != dec
    rob['triggers'] = trig
    return rob


def robustness_qualifiers(cid, e, lvl):
    rob = robustness_flags(cid, e, lvl)
    e['robust'] = rob
    q = []
    if rob['triggers']['fold']:
        q.append(Q_FOLD)
    if rob['triggers']['seed']:
        q.append(Q_SEED)
    if rob['triggers']['weight']:
        q.append(Q_WEIGHT)
    if rob['triggers']['bca']:
        q.append(Q_BCA)
    return q


def short_reading(e):
    """Short code of a register reading for the 9.4 tables: 'lower', 'higher', 'no detectable difference', or a
    not-estimable text."""
    if e is None or not e.get('estimable'):
        return 'not estimable'
    return {'lower': 'lower', 'higher': 'higher', 'nd': ND}[e['decision']]


# ------------------------------------------------------------------------------------------------ the evaluator
class Evaluator:
    """Loads the runs, accumulates the squared errors and computes every section 8-10 outcome."""

    MAIN_KEYS = MC.ARMS_TUNED + MC.ARMS_EXPL + ('A@B', 'G@GB')

    def __init__(self, args):
        self.args = args
        self.mode = 'final' if args.final else 'pseudo' if args.pseudo else 'val-only'
        self.n_boot = int(args.n_boot)
        self.design = Design(args.folds)
        self.selection = read_json(args.selection) if args.selection and os.path.exists(args.selection) else None
        if self.mode == 'final' and self.selection is None:
            raise Refused('--final needs selection.json')
        self.unblind = None
        if self.mode == 'final':
            self.unblind = check_unblind(args.unblind)
        os.makedirs(args.out, exist_ok=True)
        self.access = Access(self.mode, args.runs, args.out, self.unblind)
        self.data = Data(args.dataset, self.design, args.children, args.phases,
                         require_children=(self.mode == 'final'))
        self.runs = find_runs(args.runs)
        self.notes = []
        self.tier = (self.unblind or {}).get('tier') or args.tier or 'T0'
        self.w0 = read_json(args.w0) if args.w0 and os.path.exists(args.w0) else None

    # -------------------------------------------------------------- selection and run roles
    def sel_cfg(self, fold, arm):
        if self.selection is None:
            return None
        f = (self.selection.get('folds') or {}).get('%02d' % fold) or (self.selection.get('folds') or {}).get(str(fold))
        if not f or arm not in f:
            return None
        s = f[arm]
        return s.get('config_id') if s.get('status', 'usable') == 'usable' else None

    def const_rmse(self, fold):
        c = (self.selection or {}).get('constant_predictor_val_rmse') or {}
        return c.get('%02d' % fold, c.get(str(fold)))

    def k3_listed(self):
        out = {}
        for arm, folds in ((self.selection or {}).get('k3') or {}).items():
            out[arm] = sorted({int(f) for f in folds})
        return out

    def killed_k1b(self):
        u = self.unblind or {}
        s = self.selection or {}
        return bool(u.get('k1b_gb_killed') or s.get('k1b_gb_killed') or s.get('k1b_kill') or
                    (u.get('k_events') or {}).get('k1b_gb_killed'))

    def seeds_of(self, key):
        if key in ('A@B', 'G@GB'):
            return [0]
        if key == 'GS' and self.tier == 'T4':
            return [0]
        return [0, 1, 2]

    def run_for(self, key, fold, seed):
        """Run name of a main key in a fold (None if the selection has no usable config)."""
        if key == 'A@B':
            cfg, arm = self.sel_cfg(fold, 'B'), 'A'
        elif key == 'G@GB':
            cfg, arm = self.sel_cfg(fold, 'GB'), 'G'
        elif key == 'ASP':
            cfg, arm = self.sel_cfg(fold, 'AS'), 'ASP'
        else:
            cfg, arm = self.sel_cfg(fold, key), key
        if cfg is None:
            return None
        return MC.run_name_main(fold, arm, cfg, seed)

    def sel_status(self, fold, arm):
        """selection.json status of (fold, arm): usable, failed, missing, not_run, or None (no entry)."""
        if self.selection is None:
            return None
        f = (self.selection.get('folds') or {}).get('%02d' % fold) or (self.selection.get('folds') or {}).get(str(fold))
        if not f or arm not in f:
            return None
        return f[arm].get('status', 'usable')

    def planned_keys(self):
        """Main keys whose runs the plan of the tier submits (section 11.4; K1b drops GB and G@GB)."""
        keys = []
        for key in self.MAIN_KEYS:
            if key == 'ASP' and MC_TIER_INDEX.get(self.tier, 0) >= 1:
                continue
            if self.killed_k1b() and key in ('GB', 'G@GB'):
                continue
            keys.append(key)
        return keys

    def fold_state(self, key, f, k3):
        """State of a main key in fold f (section 6 run status, 12 K3): 'usable'; 'failed' (K3: no usable selected
        config, a selected run numerically failed, or listed in selection.json k3); 'incomplete' (a needed run has no
        done.txt; never a K3 event); 'missing' (a needed run or selection entry is absent; never a K3 event);
        'not_run' (K1b kill)."""
        base = {'A@B': 'A', 'G@GB': 'G', 'ASP': 'AS'}.get(key, key)
        if f in k3.get(base, []) or f in k3.get(key, []):
            return 'failed'
        sel_arm = {'A@B': 'B', 'G@GB': 'GB', 'ASP': 'AS'}.get(key, key)
        ss = self.sel_status(f, sel_arm)
        if ss == 'failed':
            return 'failed'
        if ss == 'not_run':
            return 'not_run'
        if ss != 'usable':
            return 'missing'
        names = [self.run_for(key, f, s) for s in self.seeds_of(key)]
        sts = [self.runs[n].status if (n is not None and n in self.runs) else 'missing' for n in names]
        for st in ('failed', 'missing', 'incomplete'):
            if st in sts:
                return st
        return 'usable'

    def plan(self):
        """For every main key and fold: the runs needed and their state (K3 availability; decided from run files,
        metrics.json and selection.json only - no test number).  Only 'failed' folds are K3 events (drops; an arm with
        >= 3 is killed); an incomplete or missing run never is (section 6): --final refuses while a planned key has one,
        the other modes report it and leave the fold out without counting it."""
        k3 = self.k3_listed()
        self.avail = {}
        self.run_status = {}
        for r in self.runs.values():
            st, fl = run_status(r, self.const_rmse(r.p['fold']))
            r.status, r.flags = st, fl
            self.run_status[r.name] = dict(status=st, flags=fl)
        for key in self.MAIN_KEYS:
            ok = np.zeros(MC.N_FOLDS, dtype=bool)
            names, states = {}, []
            for f in range(MC.N_FOLDS):
                names[f] = [self.run_for(key, f, s) for s in self.seeds_of(key)]
                st = self.fold_state(key, f, k3)
                states.append(st)
                ok[f] = st == 'usable'
            self.avail[key] = dict(ok=ok, names=names, state=states)
        planned = self.planned_keys()
        open_folds = {k: [f for f, st in enumerate(self.avail[k]['state']) if st in ('incomplete', 'missing')]
                      for k in planned}
        open_folds = {k: v for k, v in open_folds.items() if v}
        if open_folds and self.mode == 'final':
            raise Refused('--final: planned runs are incomplete or missing (resubmit until complete; never a K3 '
                          'event, section 6): %s' % '; '.join(
                              '%s folds %s (%s)' % (k, v, ', '.join(sorted({self.avail[k]['state'][f] for f in v})))
                              for k, v in sorted(open_folds.items())))
        for k, v in sorted(open_folds.items()):
            self.notes.append('%s: folds %s incomplete or missing (not a K3 event; left out of this %s evaluation)'
                              % (k, v, self.mode))
        killed = set()
        self.k3_failed = {}
        for key, a in self.avail.items():
            n_bad = sum(1 for st in a['state'] if st == 'failed')
            self.k3_failed[key] = [f for f, st in enumerate(a['state']) if st == 'failed']
            if key in MC.ARMS_TUNED and n_bad >= 3:
                killed.add(key)
        if self.killed_k1b():
            killed.add('GB')
        self.killed = killed
        self.k1b = self.killed_k1b()
        self.preflight()

    def planned_div_cells(self, arm):
        """Diversity cells the tier submits for arm (section 11.4: the MLP cells are never cut; TCN cells all at T0/T1,
        k2V and k16V at T2, none at T3/T4 or after a K1b kill, 12 K1b).  k16all is the stage-2 seed-1 run (a main run)."""
        if MC.ARM_KIND[arm] == 'MLP':
            return MC.DIV_CELLS
        if self.killed_k1b():
            return ()
        t = MC_TIER_INDEX.get(self.tier, 0)
        if t <= 1:
            return MC.DIV_CELLS
        if t == 2:
            return ('k2V', 'k16V')
        return ()

    def preflight(self):
        """Every run that load_all reads, checked from file names, done.txt, metrics.json and selection.json only (no file
        is opened): the main runs of usable folds (idx_/pred_ of every test split, and wrench_ for B and GB, section 10),
        the stage-1 seed-0 run of every grid config of the non-killed tuned arms, and the planned diversity cells.  In
        --final an absent, incomplete or test-file-less run refuses before any test file is read (implementation note 11:
        one --final run); in the other modes the runs left out are named in the notes."""
        problems = []                                   # (kind, run, what)
        need_test = self.mode != 'val-only'

        def chk(kind, name, splits, wrench=False):
            r = self.runs.get(name)
            if r is None:
                problems.append((kind, name, 'missing'))
                return
            if r.status == 'incomplete':
                problems.append((kind, name, 'incomplete (no done.txt)'))
                return
            if r.status != 'usable' or not need_test:
                return                                  # a failed run is a K3 event or left out by rule (section 6)
            for sp in splits:
                for what in ('idx', 'pred') + (('wrench',) if wrench and self.mode == 'final' else ()):
                    if not r.has(sp, what):
                        problems.append((kind, name, '%s_%s.npy absent' % (what, sp)))
        for key in self.MAIN_KEYS:
            a = self.avail[key]
            if not a['ok'].any() or key in self.killed:
                continue
            for f in range(MC.N_FOLDS):
                if a['ok'][f]:
                    for name in a['names'][f]:
                        chk('main', name, TEST_SPLITS, wrench=key in ('B', 'GB'))
        bsplits = ('test_primary', 'test_secondary')
        for arm in MC.ARMS_TUNED:
            if arm in self.killed:
                continue
            for cid, _ in MC.grid_of(arm):
                for f in range(MC.N_FOLDS):
                    chk('per-config', MC.run_name_main(f, arm, cid, 0), bsplits)
        for arm in MC.DIV_ARMS:
            if arm in self.killed:
                continue
            for cell in self.planned_div_cells(arm):
                for f in range(MC.N_FOLDS):
                    cfg = self.sel_cfg(f, arm)
                    if cfg is not None:
                        chk('diversity', MC.run_name_div(f, arm, cfg, cell), bsplits)
        self.preflight_problems = problems
        if problems and self.mode == 'final':
            raise Refused('--final: %d needed run(s) absent, incomplete or without their test files (fetch with '
                          '--with-test or resubmit; nothing was read): %s%s' % (
                              len(problems), '; '.join('%s %s: %s' % p for p in problems[:12]),
                              ' ...' if len(problems) > 12 else ''))
        by = {}
        for kind, name, what in problems:
            by.setdefault((kind, what), []).append(name)
        for (kind, what), names in sorted(by.items()):
            self.notes.append('%s runs incomplete for this %s evaluation (%s; only the files present are read): %d, '
                              'e.g. %s' % (kind, self.mode, what, len(names), ', '.join(names[:4])))

    def keep_for(self, keys):
        """Kept subjects of a contrast over the main keys: subjects whose test fold is usable for every key."""
        keep = np.ones(22, dtype=bool)
        for k in keys:
            ok = self.avail[k]['ok']
            keep &= ok[self.design.fold_of_subject]
        return keep

    # -------------------------------------------------------------- accumulation
    def _alloc(self, n_seeds, splits, basic=False):
        acc = {}
        for sp in splits:
            o = self.data.get_oof(sp)
            acc[sp] = np.zeros((n_seeds, o.n_bcells if basic else o.n_cells, 3))
        return acc

    def _add_run(self, run, split, acc_arr, si, basic, wacc=None):
        o = self.data.get_oof(split)
        idx, pred = run.load(split, self.access)
        f = run.p['fold']
        expect = o.fold_rows[f]
        if not np.array_equal(idx, expect):
            raise ValueError('%s: idx_%s.npy differs from the fold-%d rows of %s (C9(e))' % (run.name, split, f, split))
        pos = o.fold_pos[f]
        y = o.y()[pos]
        e2 = (pred - y) ** 2
        cell = o.bcell[pos] if basic else o.cell[pos]
        ncell = o.n_bcells if basic else o.n_cells
        for j in range(3):
            acc_arr[si, :, j] += np.bincount(cell, weights=e2[:, j], minlength=ncell)
        if wacc is not None and run.has(split, 'wrench'):
            self._add_wrench(run, split, pos, wacc, si)
            return True
        return False

    def _add_wrench(self, run, split, pos, wacc, si, chunk=200_000):
        o = self.data.get_oof(split)
        idx, wh = run.load(split, self.access, what='wrench')
        rows = o.rows[pos]
        if not np.array_equal(idx, rows):
            raise ValueError('%s: idx/wrench rows mismatch' % run.name)
        nw = o.G * 2 * N_PHASE * N_THIRD * N_BIN5
        for a in range(0, pos.size, chunk):
            p = pos[a:a + chunk]
            r = rows[a:a + chunk]
            wbw = self.data.gather('w_bw', r)
            Bg = self.data.gather('Bg', r)
            cols = _wrench_cols(wh[a:a + chunk], wbw, Bg)
            wc = o.wcell[p]
            for c in range(N_WCOL):
                wacc[split][si, :, c] += np.bincount(wc, weights=cols[:, c], minlength=nw)

    def load_all(self):
        """Read every needed prediction (test splits only in --pseudo/--final) and fill the accumulators."""
        self.acc = {}
        self.wacc = {}
        self.acc_basic = {}
        self.cfg_keys = []
        splits_avail = [sp for sp in OOF_SPLITS if any(r.has(sp) for r in self.runs.values())]
        if self.mode == 'final' and splits_avail != list(TEST_SPLITS):
            # backstop of preflight(): a --final run without every test split would use up the one final run
            raise Refused('--final: test predictions missing for %s (fetch with --with-test); nothing was read'
                          % ', '.join(sp for sp in TEST_SPLITS if sp not in splits_avail))
        self.splits_avail = splits_avail
        for key in self.MAIN_KEYS:
            seeds = self.seeds_of(key)
            if not self.avail[key]['ok'].any() or key in self.killed:
                continue
            acc = self._alloc(len(seeds), splits_avail)
            wacc = None
            if key in ('B', 'GB'):
                wacc = {}
                for sp in splits_avail:
                    o = self.data.get_oof(sp)
                    wacc[sp] = np.zeros((len(seeds), o.G * 2 * N_PHASE * N_THIRD * N_BIN5, N_WCOL))
                wok = {sp: np.zeros((len(seeds), MC.N_FOLDS), dtype=bool) for sp in splits_avail}
                wmiss = {sp: [] for sp in splits_avail}
            for f in range(MC.N_FOLDS):
                if not self.avail[key]['ok'][f]:
                    continue
                for si, name in enumerate(self.avail[key]['names'][f]):
                    run = self.runs[name]
                    for sp in splits_avail:
                        if not run.has(sp):
                            raise ValueError('%s: pred_%s.npy missing' % (name, sp))
                        got = self._add_run(run, sp, acc[sp], si, False, wacc)
                        if wacc is not None:
                            wok[sp][si, f] = got
                            if not got:
                                wmiss[sp].append(name)
            self.acc[key] = dict(seeds=seeds, acc=acc)
            if wacc is not None:
                complete = {sp: bool(wok[sp][:, self.avail[key]['ok']].all()) for sp in splits_avail}
                self.wacc[key] = dict(seeds=seeds, acc=wacc, complete=complete, missing=wmiss)
        # per-config (stage-1 seed 0 of every grid point) and diversity cells (seed 1): basic cells, ramps and stairs
        bsplits = [sp for sp in ('test_primary', 'test_secondary') if sp in splits_avail]
        for arm in MC.ARMS_TUNED:
            if arm in self.killed:
                continue
            for cid, _ in MC.grid_of(arm):
                acc = self._alloc(1, bsplits, basic=True)
                ok = np.zeros(MC.N_FOLDS, dtype=bool)
                for f in range(MC.N_FOLDS):
                    name = MC.run_name_main(f, arm, cid, 0)
                    r = self.runs.get(name)
                    if r is None or r.status != 'usable' or not all(r.has(sp) for sp in bsplits):
                        continue
                    for sp in bsplits:
                        self._add_run(r, sp, acc[sp], 0, True)
                    ok[f] = True
                if ok.any():
                    self.acc_basic[('cfg', arm, cid)] = dict(seeds=[0], acc=acc, ok=ok)
        for arm in MC.DIV_ARMS:
            if arm in self.killed or (self.k1b and MC.ARM_KIND[arm] == 'TCN'):
                continue
            for cell in MC.DIV_CELLS + ('k16all',):
                acc = self._alloc(1, bsplits, basic=True)
                ok = np.zeros(MC.N_FOLDS, dtype=bool)
                steps = []
                for f in range(MC.N_FOLDS):
                    cfg = self.sel_cfg(f, arm)
                    if cfg is None:
                        continue
                    name = MC.run_name_main(f, arm, cfg, 1) if cell == 'k16all' else MC.run_name_div(f, arm, cfg, cell)
                    r = self.runs.get(name)
                    if r is None or r.status != 'usable' or not all(r.has(sp) for sp in bsplits):
                        continue
                    for sp in bsplits:
                        self._add_run(r, sp, acc[sp], 0, True)
                    ok[f] = True
                    if isfin(r.metrics.get('steps_per_check_mean')):
                        steps.append(float(r.metrics['steps_per_check_mean']))
                if ok.any():
                    self.acc_basic[('div', arm, cell)] = dict(seeds=[1], acc=acc, ok=ok, steps_per_check=steps)

    # -------------------------------------------------------------- terms
    def term(self, key, split, power=1, joint=None, groups=None, stance=None, phase=None, third=None, bin5=None,
             seeds=None):
        """Term of a main key (full cells) or a basic key (tuple) on a frame subset."""
        o = self.data.get_oof(split)
        basic = isinstance(key, tuple)
        src = (self.acc_basic if basic else self.acc)[key]
        arr = src['acc'][split]
        if basic:
            mask = np.ones((o.G, 2), dtype=bool)
            if groups is not None:
                gm = np.zeros(o.G, dtype=bool)
                gm[list(groups)] = True
                mask &= gm[:, None]
            if stance is not None:
                sm = np.zeros(2, dtype=bool)
                sm[stance] = True
                mask &= sm[None, :]
            mask = mask.ravel()
            a = arr.reshape(arr.shape[0], 22, -1, 3)[:, :, mask, :].sum(axis=2)
            n = o.NB.reshape(22, -1)[:, mask].sum(axis=1)
        else:
            mask = cell_mask(o.G, groups, stance, phase, third, bin5)
            a = arr.reshape(arr.shape[0], 22, -1, 3)[:, :, mask, :].sum(axis=2)
            n = o.N.reshape(22, -1)[:, mask].sum(axis=1)
        if joint is not None:
            a = a[..., [joint]]
        t = Term(a, n, src['seeds'], power, name='%s/%s' % (key, split))
        if seeds is not None:
            t = t.seed_subset(seeds)
        return t

    def groups_dir(self, split, direction):
        o = self.data.get_oof(split)
        return [i for i, g in enumerate(o.group_names) if g.endswith(direction)]

    def has_key(self, key):
        return (key in self.acc) if not isinstance(key, tuple) else (key in self.acc_basic)

    # -------------------------------------------------------------- contrasts
    def contrast_terms(self, spec, **sel):
        """spec: list of (key, split, power)."""
        return [self.term(k, sp, p, **sel) for k, sp, p in spec]

    def seed_mode_of(self, keys):
        seeds = [self.seeds_of(k) for k in keys]
        if all(s == [0, 1, 2] for s in seeds):
            return 'draw', None
        return 'seed0', [0]

    def compute_contrast(self, spec, keys, robustness=True, bca=False, **sel):
        mode, seeds = self.seed_mode_of(keys)
        terms = self.contrast_terms(spec, seeds=seeds, **sel)
        keep = self.keep_for(keys)
        return contrast_stats(terms, self.design, keep, self.n_boot, mode, robustness=robustness, bca=bca)

    def estimable(self, keys, splits):
        for k in keys:
            if k in self.killed:
                return False, '%s killed (%s)' % (k, 'K1b' if (k == 'GB' and self.k1b) else 'K3, >= 3 folds')
            if not self.has_key(k):
                return False, '%s has no usable runs' % k
        for sp in splits:
            if sp not in self.splits_avail:
                return False, 'no %s predictions' % sp
        keep = self.keep_for(keys)
        if keep.sum() < 18:
            return False, 'fewer than 18 subjects after K3 drops (%d)' % keep.sum()
        return True, None

    def register(self):
        """Families P, S-stairs, S-info, S-shift (Holm within each) and V (descriptive)."""
        reg = {}
        defs = {}
        for cid, (x, y, what) in list(MC.PAIRS_P.items()) + list(MC.PAIRS_S.items()):
            if what == 'degradation':
                spec = [(x, 'test_primary', 1), (y, 'test_primary', -1), (x, 'test_level', -1), (y, 'test_level', 1)]
                splits = ('test_primary', 'test_level')
                frames = 'ramps vs ID of the unseen subjects (code 4)'
            else:
                spec = [(x, what, 1), (y, what, -1)]
                splits = (what,)
                frames = {'test_primary': 'ramps, 22 unseen subjects', 'test_secondary': 'stairs',
                          'test_level': 'ID of the unseen subjects (code 4)'}[what]
            defs[cid] = (spec, (x, y), splits, frames)
        removed = {}
        for cid, (spec, keys, splits, frames) in defs.items():
            if splits == ('test_primary',):
                # the subject count of the label is the kept subjects of the pair (K3 drops removed from both arms)
                frames = 'ramps, %d unseen subjects' % int(self.keep_for(keys).sum())
                defs[cid] = (spec, keys, splits, frames)
            ok, why = self.estimable(keys, splits)
            if self.k1b and cid in MC.K1B_REMOVED:
                ok, why = False, 'K1b: GB not trainable under this protocol'
            if not ok:
                removed[cid] = why
                reg[cid] = dict(id=cid, family=MC.FAMILY_OF[cid], label=MC.LABELS[cid], arms=list(keys),
                                frames=frames, estimable=False, removed_reason=why, reading='not estimable (%s)' % why)
                continue
            st = self.compute_contrast(spec, keys, robustness=True, bca=MC.FAMILY_OF[cid] == 'P')
            st.update(id=cid, family=MC.FAMILY_OF[cid], label=MC.LABELS[cid], arms=list(keys), frames=frames,
                      estimable=True, spec=[list(s) for s in spec])
            if st['seed_mode'] != 'draw':
                st['label'] += ' (seed 0 only)'
            reg[cid] = st
        fams = {}
        for fam, members in MC.FAMILIES.items():
            est = {c: reg[c] for c in members if reg[c].get('estimable')}
            if not est:
                fams[fam] = dict(m=0, estimable=[], removed={c: removed.get(c) for c in members},
                                 reading='not estimable')
                continue
            summ = read_family(est)
            for c, e in est.items():
                e['reading'] = reading_text(c, e)
                e['half_width'] = (e['ci_holm'][1] - e['ci_holm'][0]) / 2.0
                e['half_width_95'] = (e['ci95'][1] - e['ci95'][0]) / 2.0
                e['p_text'] = p_text(e['p'], self.n_boot)
            summ.update(estimable=list(est), removed={c: removed[c] for c in members if c in removed},
                        m_full=len(members), step1_level=summ['levels'][0] if summ['levels'] else None)
            fams[fam] = summ
        # absolute RMSE beside each ratio (seed-and-subject CI) and per-joint RMSE
        for cid, e in reg.items():
            if not e.get('estimable'):
                continue
            spec, keys = defs[cid][0], defs[cid][1]
            mode, seeds = self.seed_mode_of(keys)
            keep = self.keep_for(keys)
            for side, k in (('x', keys[0]), ('y', keys[1])):
                e['rmse_' + side] = {}
                e['joint_rmse_' + side] = {}
                for sp in defs[cid][2]:
                    t = self.term(k, sp, seeds=seeds)
                    e['rmse_' + side][sp] = rmse_stats(t, self.design, keep, self.n_boot, mode)
                    e['joint_rmse_' + side][sp] = [point_value([self.term(k, sp, joint=j, seeds=seeds)], keep)
                                                   for j in range(3)]
            e['k3_drop'] = e['subjects_dropped']
        self.reg = reg
        self.fams = fams
        self.defs = defs
        self.v_register()

    # -------------------------------------------------------------- family V and diversity
    def div_ok(self, arm, cells):
        for c in cells:
            k = ('div', arm, c)
            if k not in self.acc_basic or not self.acc_basic[k]['ok'].all():
                return False
        return True

    def v_register(self):
        out = {}
        for vid, (x, y, what) in MC.V.items():
            for split in ('test_primary', 'test_secondary'):
                key = vid if split == 'test_primary' else vid + '_stairs'
                cells = ('k16V', 'k2V') if what == 'I_div' else ('k16all', 'k16V')
                ent = dict(id=key, family='V' if split == 'test_primary' else 'exploratory',
                           label=MC.LABELS[vid] if split == 'test_primary' else 'exploratory (seed 1 only)',
                           arms=[x, y], frames=SPLIT_SHORT[split], cells=list(cells), estimand=what)
                if split not in self.splits_avail:
                    ent.update(estimable=False, reading='not estimated (no %s predictions)' % split)
                    out[key] = ent
                    continue
                if (self.k1b and MC.ARM_KIND[x] == 'TCN') or not (self.div_ok(x, cells) and self.div_ok(y, cells)):
                    why = ('not estimated (K1b: all TCN diversity cells dropped)' if (self.k1b and MC.ARM_KIND[x] == 'TCN')
                           else 'not estimated: a member lacks finite runs on all 11 folds in cells %s' % ', '.join(cells))
                    ent.update(estimable=False, reading=why)
                    out[key] = ent
                    continue
                spec = [(('div', x, cells[0]), split, 1), (('div', y, cells[0]), split, -1),
                        (('div', x, cells[1]), split, -1), (('div', y, cells[1]), split, 1)]
                terms = [self.term(k, sp, p) for k, sp, p in spec]
                ent.update(self.descriptive(terms))
                ent['estimable'] = True
                if split == 'test_primary':
                    # family V (9.2): 95 % fold-cluster CI; the subject bootstrap is the sensitivity
                    word = {'lower': 'lower', 'higher': 'higher', 'nd': ND}[ent['code_fold']]
                    ent['reading'] = word + ' (descriptive)'
                else:
                    # exploratory stairs version (9.2 "Exploratory"): the seed-and-subject bootstrap, which for these
                    # seed-1-only cells is the subject bootstrap without a seed draw; the fold-cluster CI is the sensitivity
                    ent['ci95'] = ent['ci95_subject']
                    ent['half_width'] = ((ent['ci95'][1] - ent['ci95'][0]) / 2.0) if isfin(ent['ci95'][0]) else None
                    ent['code'] = ci_code(ent['ci95']) or 'nd'
                    word = {'lower': 'lower', 'higher': 'higher', 'nd': ND}[ent['code']]
                    ent['reading'] = word + ' (exploratory)'
                out[key] = ent
        self.vreg = out

    def descriptive(self, terms, keep=None):
        """Seed-1 (single-seed) ratio with the 95 % fold-cluster CI and the subject-bootstrap sensitivity."""
        keep = np.ones(22, dtype=bool) if keep is None else keep
        val = point_value(terms, keep)
        bf = boot_values(terms, Resampler(self.design, keep, self.n_boot, 'fold', seed_draw=False))
        bs = boot_values(terms, Resampler(self.design, keep, self.n_boot, 'subject', seed_draw=False))
        cf, cs = pct_ci(bf, 95.0), pct_ci(bs, 95.0)
        return dict(ratio=val, ci95_fold=cf, ci95_subject=cs, code_fold=ci_code(cf) or 'nd',
                    half_width_fold=(cf[1] - cf[0]) / 2.0 if isfin(cf[0]) else None)

    def diversity(self):
        out = dict(rmse={}, R_div={}, R_vol={}, steps_per_check={}, rows_all_mean={})
        cnt = [f.get('counts') or {} for f in self.design.folds]
        for k, key in ((4, '4'), (8, '8')):
            v = [c.get('nested_id', {}).get(key) for c in cnt]
            out['rows_all_mean'][str(k)] = float(np.mean(v)) if v and all(isfin(x) for x in v) else None
        v = [c.get('train_id') for c in cnt]
        out['rows_all_mean']['16'] = float(np.mean(v)) if v and all(isfin(x) for x in v) else None
        for arm in MC.DIV_ARMS:
            for split in ('test_primary', 'test_secondary'):
                if split not in self.splits_avail:
                    continue
                for cell in MC.DIV_CELLS + ('k16all',):
                    k = ('div', arm, cell)
                    if k not in self.acc_basic:
                        continue
                    ok = self.acc_basic[k]['ok']
                    keep = ok[self.design.fold_of_subject]
                    t = self.term(k, split)
                    val = point_value([t], keep)
                    bf = boot_values([t], Resampler(self.design, keep, self.n_boot, 'fold', seed_draw=False))
                    bs = boot_values([t], Resampler(self.design, keep, self.n_boot, 'subject', seed_draw=False))
                    # diversity curves are exploratory (9.2): 95 % CI of the seed-and-subject bootstrap = the subject
                    # bootstrap without a seed draw (seed 1 only); the fold-cluster CI is kept as the sensitivity
                    out['rmse']['%s|%s|%s' % (arm, cell, split)] = dict(rmse=val, ci95=pct_ci(bs, 95.0),
                                                                        ci95_fold=pct_ci(bf, 95.0),
                                                                        folds=int(ok.sum()),
                                                                        label='exploratory (seed 1 only)')
                    out['steps_per_check']['%s|%s' % (arm, cell)] = (float(np.mean(self.acc_basic[k]['steps_per_check']))
                                                                     if self.acc_basic[k]['steps_per_check'] else None)
                for name, cells in (('R_div', ('k16V', 'k2V')), ('R_vol', ('k16all', 'k16V'))):
                    if self.div_ok(arm, cells):
                        terms = [self.term(('div', arm, cells[0]), split, 1), self.term(('div', arm, cells[1]), split, -1)]
                        d = self.descriptive(terms)
                        # exploratory (9.2): read from the subject bootstrap (seed 1 only, no seed draw); fold-cluster
                        # CI kept as the sensitivity
                        d['ci95'] = d['ci95_subject']
                        d['code'] = ci_code(d['ci95']) or 'nd'
                        d['label'] = 'exploratory (seed 1 only)'
                        out[name]['%s|%s' % (arm, split)] = d
        self.div = out

    # -------------------------------------------------------------- exploratory
    def exploratory(self):
        ex = {}

        def add(eid, spec, keys, frames, sel=None, note=None):
            splits = sorted({s for _, s, _ in spec})
            ok, why = self.estimable(keys, splits)
            if not ok:
                ex[eid] = dict(id=eid, label='exploratory', estimable=False, reading='not estimable (%s)' % why,
                               frames=frames)
                return
            st = self.compute_contrast(spec, keys, robustness=False, **(sel or {}))
            st.update(id=eid, label='exploratory' + (' (seed 0 only)' if st['seed_mode'] != 'draw' else ''),
                      estimable=True, frames=frames, arms=list(keys), half_width=(st['ci95'][1] - st['ci95'][0]) / 2.0
                      if isfin(st['ci95'][0]) else None)
            if note:
                st['note'] = note
            st['reading'] = {'lower': 'lower', 'higher': 'higher', 'nd': ND, None: 'n/a'}[ci_code(st['ci95'])] + \
                ' (exploratory, unadjusted 95 % CI)'
            ex[eid] = st

        tp, ts, tl = 'test_primary', 'test_secondary', 'test_level'
        for cid in ('S3', 'S4', 'S5', 'S6'):
            x, y, _ = MC.PAIRS_S[cid]
            add(cid + '_stairs', [(x, ts, 1), (y, ts, -1)], (x, y), 'stairs')
        for cid in ('S7', 'S8'):
            x, y, _ = MC.PAIRS_S[cid]
            add(cid + '_stairs', [(x, ts, 1), (y, ts, -1), (x, tl, -1), (y, tl, 1)], (x, y), 'stairs vs ID')
        for x, y in (('GB', 'GS'), ('B', 'AS'), ('ASP', 'AS'), ('GD', 'G'), ('D', 'A'), ('GB', 'B'), ('G', 'A')):
            for sp in (tp, ts):
                note = 'untuned ASP at AS\'s selected config; ASP/AS favours the tuned AS' if x == 'ASP' else None
                add('%s/%s|%s' % (x, y, sp), [(x, sp, 1), (y, sp, -1)], (x, y), SPLIT_SHORT[sp], note=note)
        for x, y in (('B', 'A@B'), ('GB', 'G@GB')):
            for sp in (tp, ts):
                add('%s/%s|%s' % (x, y, sp), [(x, sp, 1), (y, sp, -1)], (y, x), SPLIT_SHORT[sp])
        for sp in (tp, ts):
            add('(GB/G)/(B/A)|%s' % sp, [('GB', sp, 1), ('G', sp, -1), ('B', sp, -1), ('A', sp, 1)],
                ('GB', 'G', 'B', 'A'), SPLIT_SHORT[sp] + ' (interaction)')
        # S7/S8 with ID restricted to the level-ground walk rows (group 1 of test_level) - fix the walk sensitivity
        for cid in ('S7', 'S8'):
            x, y, _ = MC.PAIRS_S[cid]
            ok, why = self.estimable((x, y), (tp, tl))
            if ok:
                mode, seeds = self.seed_mode_of((x, y))
                terms = [self.term(x, tp, 1, seeds=seeds), self.term(y, tp, -1, seeds=seeds),
                         self.term(x, tl, -1, groups=[1], seeds=seeds), self.term(y, tl, 1, groups=[1], seeds=seeds)]
                st = contrast_stats(terms, self.design, self.keep_for((x, y)), self.n_boot, mode, robustness=False)
                st.update(id=cid + '_walk', label='exploratory', estimable=True, arms=[x, y],
                          frames='ramps vs level-ground walk of the unseen subjects (sensitivity)',
                          reading={'lower': 'lower', 'higher': 'higher', 'nd': ND, None: 'n/a'}[ci_code(st['ci95'])]
                          + ' (exploratory, unadjusted 95 % CI)')
                ex[cid + '_walk'] = st
        # ID-walk sensitivity of S9/S10
        for cid in ('S9', 'S10'):
            x, y, _ = MC.PAIRS_S[cid]
            add(cid + '_walk', [(x, tl, 1), (y, tl, -1)], (x, y), 'ID restricted to level-ground walk (sensitivity)',
                sel=dict(groups=[1]))
        # per-cell ratios of the main pairs
        cell_pairs = (('GB', 'G'), ('B', 'A'), ('GB', 'GD'), ('B', 'D'), ('GS', 'G'), ('AS', 'A'))
        for x, y in cell_pairs:
            for sp in (tp, ts):
                if sp not in self.splits_avail:
                    continue
                o = self.data.get_oof(sp)
                for g, gname in enumerate(o.group_names):
                    add('%s/%s|%s|%s' % (x, y, sp, gname), [(x, sp, 1), (y, sp, -1)], (x, y), gname,
                        sel=dict(groups=[g]))
                for st_i, stn in ((1, 'stance'), (0, 'swing')):
                    add('%s/%s|%s|%s' % (x, y, sp, stn), [(x, sp, 1), (y, sp, -1)], (x, y), '%s %s' % (SPLIT_SHORT[sp], stn),
                        sel=dict(stance=st_i))
            for sp in (tp, ts, tl):
                for j, jn in enumerate(JOINTS):
                    add('%s/%s|%s|%s' % (x, y, sp, jn), [(x, sp, 1), (y, sp, -1)], (x, y), '%s %s' % (SPLIT_SHORT[sp], jn),
                        sel=dict(joint=j))
        # per-config ratios (stage-1 seed 0, the same config_id on both sides)
        for x, y in (('B', 'A'), ('D', 'A'), ('AS', 'A'), ('GB', 'G'), ('GD', 'G'), ('GS', 'G')):
            for cid, _ in MC.grid_of(x):
                kx, ky = ('cfg', x, cid), ('cfg', y, cid)
                if kx not in self.acc_basic or ky not in self.acc_basic:
                    continue
                okf = self.acc_basic[kx]['ok'] & self.acc_basic[ky]['ok']
                keep = okf[self.design.fold_of_subject]
                for sp in [s for s in (tp, ts) if s in self.splits_avail]:
                    terms = [self.term(kx, sp, 1), self.term(ky, sp, -1)]
                    st = contrast_stats(terms, self.design, keep, self.n_boot, 'seed0', robustness=False)
                    eid = '%s/%s@%s|%s' % (x, y, cid, sp)
                    st.update(id=eid, label='exploratory (seed 0 only)', estimable=True, arms=[x, y], config_id=cid,
                              frames=SPLIT_SHORT[sp],
                              reading={'lower': 'lower', 'higher': 'higher', 'nd': ND, None: 'n/a'}[ci_code(st['ci95'])]
                              + ' (exploratory, unadjusted 95 % CI)')
                    ex[eid] = st
        # per-fold spread of P1 and P2
        spread = {}
        for cid in ('P1', 'P2'):
            e = self.reg.get(cid)
            if not e or not e.get('estimable'):
                continue
            spec, keys = self.defs[cid][0], self.defs[cid][1]
            mode, seeds = self.seed_mode_of(keys)
            terms = self.contrast_terms(spec, seeds=seeds)
            keep = self.keep_for(keys)
            spread[cid] = {str(f): point_value(terms, keep & (self.design.fold_of_subject == f))
                           for f in range(MC.N_FOLDS) if (keep & (self.design.fold_of_subject == f)).any()}
        self.expl = ex
        self.per_fold_spread = spread

    # -------------------------------------------------------------- absolute RMSE, degradation, slopes
    def absolute(self):
        """T3 (pooled and per-joint RMSE with CIs), F1/F2 cells, T4 degradation, T5 slopes."""
        t3, cells, deg, slopes = {}, {}, {}, {}
        tp, ts, tl = 'test_primary', 'test_secondary', 'test_level'
        for key in self.MAIN_KEYS:
            if key not in self.acc:
                continue
            mode, seeds = self.seed_mode_of((key,))
            keep = self.keep_for((key,))
            lab = 'exploratory' + (' (seed 0 only)' if mode != 'draw' else '')
            sets = []
            if tl in self.splits_avail:
                sets += [('ID', tl, None)]
            if tp in self.splits_avail:
                sets += [('ramps all', tp, None), ('ramps ascent', tp, self.groups_dir(tp, 'ascent')),
                         ('ramps descent', tp, self.groups_dir(tp, 'descent'))]
            if ts in self.splits_avail:
                sets += [('stairs all', ts, None), ('stairs ascent', ts, self.groups_dir(ts, 'ascent')),
                         ('stairs descent', ts, self.groups_dir(ts, 'descent'))]
            for name, sp, gr in sets:
                row = {'pooled': rmse_stats(self.term(key, sp, groups=gr, seeds=seeds), self.design, keep, self.n_boot,
                                            mode)}
                for j, jn in enumerate(JOINTS):
                    row[jn] = rmse_stats(self.term(key, sp, groups=gr, joint=j, seeds=seeds), self.design, keep,
                                         self.n_boot, mode)
                row['label'] = lab
                row['seed_mode'] = mode
                t3['%s|%s' % (key, name)] = row
            for sp in (tp, ts):
                if sp not in self.splits_avail:
                    continue
                o = self.data.get_oof(sp)
                for g, gname in enumerate(o.group_names):
                    cells['%s|%s' % (key, gname)] = dict(rmse_stats(self.term(key, sp, groups=[g], seeds=seeds),
                                                                    self.design, keep, self.n_boot, mode),
                                                         label=lab, seed_mode=mode)
            if tl in self.splits_avail:
                for sp in (tp, ts):
                    if sp not in self.splits_avail:
                        continue
                    for idname, gr in (('ID', None), ('ID walk only', [1])):
                        terms = [self.term(key, sp, 1, seeds=seeds), self.term(key, tl, -1, groups=gr, seeds=seeds)]
                        st = contrast_stats(terms, self.design, keep, self.n_boot, mode, robustness=False)
                        deg['%s|%s/%s' % (key, SPLIT_SHORT[sp], idname)] = strip(dict(
                            ratio=st['ratio'], ci95=st['ci95'], n_subjects=st['n_subjects'], label=lab, seed_mode=mode))
        self.t3, self.cells, self.deg = t3, cells, deg
        # slopes (OLS of ln pooled RMSE on incline / height), slope differences with a shared resample
        for sp, unit in (('test_primary', 'deg'), ('test_secondary', 'in')):
            if sp not in self.splits_avail:
                continue
            o = self.data.get_oof(sp)
            xs = sorted({float(re.search(r'(\d+(?:\.\d+)?)', g).group(1)) for g in o.group_names if g != 'other'})
            for direction in ('both', 'ascent', 'descent'):
                for c0 in (False, True):
                    if c0 and tl not in self.splits_avail:
                        continue
                    for key in self.MAIN_KEYS:
                        if key not in self.acc:
                            continue
                        val, b, k3 = self._slope(key, sp, xs, direction, c0)
                        smode = self.seed_mode_of((key,))[0]
                        slopes['%s|%s|%s|%s' % (key, SPLIT_SHORT[sp], direction, 'c0' if c0 else 'no c0')] = dict(
                            slope=val, ci95=pct_ci(b, 95.0), unit='1/%s' % unit, x=([0.0] if c0 else []) + xs,
                            label='exploratory' + (' (seed 0 only)' if smode != 'draw' else ''), seed_mode=smode)
                    for x, y in (('GB', 'G'), ('B', 'A'), ('GB', 'GD'), ('B', 'D'), ('GS', 'G'), ('AS', 'A')):
                        if x not in self.acc or y not in self.acc:
                            continue
                        vx, bx, _ = self._slope(x, sp, xs, direction, c0, keys=(x, y))
                        vy, by, _ = self._slope(y, sp, xs, direction, c0, keys=(x, y))
                        d = bx - by
                        smode = self.seed_mode_of((x, y))[0]
                        slopes['%s-%s|%s|%s|%s' % (x, y, SPLIT_SHORT[sp], direction, 'c0' if c0 else 'no c0')] = dict(
                            difference=vx - vy, ci95=pct_ci(d, 95.0), unit='1/%s' % unit, seed_mode=smode,
                            label='exploratory' + (' (seed 0 only)' if smode != 'draw' else ''))
        self.slopes = slopes

    def _slope(self, key, sp, xs, direction, c0, keys=None):
        keys = keys or (key,)
        mode, seeds = self.seed_mode_of(keys)
        keep = self.keep_for(keys)
        o = self.data.get_oof(sp)
        rs = Resampler(self.design, keep, self.n_boot, 'subject', seed_draw=(mode == 'draw'))
        pts, bpts = [], []
        if c0:
            t = self.term(key, 'test_level', groups=[1], seeds=seeds)
            pts.append(point_value([t], keep))
            bpts.append(boot_values([t], rs))
        for xv in xs:
            gr = [i for i, g in enumerate(o.group_names) if g != 'other' and
                  abs(float(re.search(r'(\d+(?:\.\d+)?)', g).group(1)) - xv) < 1e-9 and
                  (direction == 'both' or g.endswith(direction))]
            t = self.term(key, sp, groups=gr, seeds=seeds)
            pts.append(point_value([t], keep))
            bpts.append(boot_values([t], rs))
        x = np.array(([0.0] if c0 else []) + list(xs))
        xc = x - x.mean()
        ly = np.log(np.array(pts))
        val = float(((ly - ly.mean()) @ xc) / (xc @ xc))
        lb = np.log(np.stack(bpts, axis=1))
        with np.errstate(invalid='ignore'):
            b = ((lb - lb.mean(axis=1, keepdims=True)) @ xc) / (xc @ xc)
        return val, b, None

    # -------------------------------------------------------------- wrench analysis (section 10)
    def wrench(self):
        out = dict(available={}, cells={}, excess={}, hypotheses={}, stance_profile={}, phase_ratios={})
        tp, ts, tl = 'test_primary', 'test_secondary', 'test_level'
        if self.data.phases is None:
            out['note'] = 'phases.npz not available; phase cells use stance/swing only'
        fallback = self.w0_fallback()
        out['w0_fallback'] = fallback
        cond_split = {'ID': (tl, None), 'ramp ascent': (tp, 'ascent'), 'ramp descent': (tp, 'descent'),
                      'stair ascent': (ts, 'ascent'), 'stair descent': (ts, 'descent')}
        for key in ('B', 'GB'):
            w = self.wacc.get(key)
            out['available'][key] = bool(w) and all(w['complete'].values())
            if not w:
                continue
            for sp in self.splits_avail:
                if not w['complete'].get(sp):
                    self.notes.append('%s: wrench_%s.npy missing for %s; section 10 wrench cells, stance profile, HW3 and '
                                      'DC5 Mz of %s on %s not computed' % (key, sp, ', '.join(w['missing'].get(sp, [])[:6])
                                                                           + (' ...' if len(w['missing'].get(sp, [])) > 6
                                                                              else ''), key, SPLIT_SHORT[sp]))
            for cond, (sp, direction) in cond_split.items():
                if sp not in self.splits_avail or not w['complete'].get(sp):
                    continue
                o = self.data.get_oof(sp)
                gsel = None if direction is None else self.groups_dir(sp, direction)
                A = w['acc'][sp].mean(axis=0).reshape(o.G, 2, N_PHASE, N_THIRD, N_BIN5, N_WCOL)
                # rows only of the subjects whose fold entered the accumulator (a K3-dropped fold is not accumulated)
                wkeep = self.avail[key]['ok'][self.design.fold_of_subject]
                Nn = o.N.reshape(22, o.G, 2, N_PHASE, N_THIRD, N_BIN5)[wkeep].sum(axis=0)
                if gsel is not None:
                    A, Nn = A[gsel], Nn[gsel]
                A, Nn = A.sum(axis=0), Nn.sum(axis=0)          # (2, 9, 4, 6, cols), (2, 9, 4, 6)
                for pname, sl in self.phase_slices(cond, fallback):
                    a = A[sl].reshape(-1, N_WCOL).sum(axis=0)
                    n = float(Nn[sl].sum())
                    if n == 0:
                        continue
                    out['cells']['%s|%s|%s' % (key, cond, pname)] = wrench_cell_summary(a, n)
                # mean implied and measured wrench over normalised stance (bin5 of stance rows)
                prof = []
                for b5 in range(1, N_BIN5):
                    a = A[1, :, :, b5].reshape(-1, N_WCOL).sum(axis=0)
                    n = float(Nn[1, :, :, b5].sum())
                    prof.append(dict(bin=BIN5_NAMES[b5], n=n,
                                     w_hat=(a[18:24] / n).tolist() if n else None,
                                     w_bw=(a[12:18] / n).tolist() if n else None))
                out['stance_profile']['%s|%s' % (key, cond)] = prof
        # excess MSE per row by phase (pairs (GB, G) and (B, A)) with dSSE CIs
        for x, y in (('GB', 'G'), ('B', 'A')):
            if x not in self.acc or y not in self.acc:
                continue
            mode, seeds = self.seed_mode_of((x, y))
            keep = self.keep_for((x, y))
            for cond, (sp, direction) in cond_split.items():
                if sp not in self.splits_avail:
                    continue
                gsel = None if direction is None else self.groups_dir(sp, direction)
                ntot = self.term(y, sp, groups=gsel, seeds=seeds).n[keep].sum()
                tot, btot, _ = diff_stats(self.term(x, sp, groups=gsel, seeds=seeds),
                                          self.term(y, sp, groups=gsel, seeds=seeds), self.design, keep, self.n_boot, mode)
                rows = {}
                phase_names = set(self.phase_names(cond, fallback))
                for pname, sel in self.phase_selectors(cond, fallback):
                    tx = self.term(x, sp, groups=gsel, seeds=seeds, **sel)
                    ty = self.term(y, sp, groups=gsel, seeds=seeds, **sel)
                    n = tx.n[keep].sum()
                    if n == 0:
                        continue
                    d, b, _ = diff_stats(tx, ty, self.design, keep, self.n_boot, mode)
                    sx, sy = point_value([tx], keep), point_value([ty], keep)
                    rows[pname] = dict(n=float(n), row_share=float(n / ntot) if ntot else None, is_phase=pname in phase_names,
                                       excess_mse_per_row=d['value'] / n, dSSE=d['value'], dSSE_ci95=d['ci95'],
                                       ratio=sx / sy if sy else None,
                                       joint_ratio=[point_value([self.term(x, sp, groups=gsel, seeds=seeds, joint=j, **sel)],
                                                                keep) /
                                                    point_value([self.term(y, sp, groups=gsel, seeds=seeds, joint=j, **sel)],
                                                                keep) for j in range(3)])
                # share of the total dSSE (section 10 item 4): defined only when the total dSSE CI excludes 0 and no
                # PHASE (SW and the stance phases, or the five stance bins under the W0 fallback) has a dSSE of the
                # opposite sign; contact thirds and the stance/swing aggregates are not phases and get no share
                signs = {np.sign(r['dSSE']) for r in rows.values() if r['is_phase'] and r['dSSE'] != 0}
                defined = ci_code_zero(tot['ci95']) != 'covers' and len(signs) <= 1
                for r in rows.values():
                    r['share_of_total_dSSE'] = ((r['dSSE'] / tot['value']) if (defined and r['is_phase'] and tot['value'])
                                                else None)
                out['excess']['%s-%s|%s' % (x, y, cond)] = dict(total=tot, phases=rows,
                                                               share_defined=bool(defined),
                                                               share_note=None if defined else 'share not defined')
        out['hypotheses'] = self.hypotheses(out, cond_split, fallback)
        self.wr = out

    def w0_fallback(self):
        fb = {c: False for c in CONDITIONS}
        if not self.w0:
            return fb
        norm = {re.sub(r'[^a-z0-9]', '', k.lower()): v for k, v in self.w0.items() if isinstance(v, dict)}
        for c in CONDITIONS:
            v = norm.get(re.sub(r'[^a-z0-9]', '', c.lower()))
            if v is not None:
                fb[c] = bool(v.get('fallback', not v.get('pass', True)))
        return fb

    def phase_slices(self, cond, fallback):
        """(name, index) over the (stance, phase, third, bin5) cube of a condition."""
        if self.data.phases is None:
            return [('stance', (1,)), ('swing', (0,))]
        out = [('SW', (slice(None), 1))]
        if fallback.get(cond):
            for b in range(1, N_BIN5):
                out.append(('stance %s' % BIN5_NAMES[b], (1, slice(None), slice(None), b)))
        else:
            for code in range(2, N_PHASE):
                out.append((PHASE_NAMES[code], (slice(None), code)))
        for t in range(1, N_THIRD):
            out.append(('third %s' % THIRD_NAMES[t], (1, slice(None), t)))
        return out

    def phase_names(self, cond, fallback):
        """Names of the rows of phase_selectors that are phases (SW and DS1..INC, or SW and the five stance bins under
        the W0 fallback; stance and swing when phases.npz is absent) - not the contact thirds or the aggregates."""
        if self.data.phases is None:
            return ['stance', 'swing']
        if fallback.get(cond):
            return ['SW'] + ['stance %s' % BIN5_NAMES[b] for b in range(1, N_BIN5)]
        return ['SW'] + [PHASE_NAMES[c] for c in range(2, N_PHASE)]

    def phase_selectors(self, cond, fallback):
        """(name, term selector kwargs) per phase, for the excess-error location."""
        if self.data.phases is None:
            return [('stance', dict(stance=1)), ('swing', dict(stance=0))]
        out = [('SW', dict(phase=[1]))]
        if fallback.get(cond):
            for b in range(1, N_BIN5):
                out.append(('stance %s' % BIN5_NAMES[b], dict(stance=1, bin5=[b])))
        else:
            for code in range(2, N_PHASE):
                out.append((PHASE_NAMES[code], dict(phase=[code])))
        for t in range(1, N_THIRD):
            out.append(('third %s' % THIRD_NAMES[t], dict(stance=1, third=[t])))
        out.append(('stance', dict(stance=1)))
        out.append(('swing', dict(stance=0)))
        return out

    def hypotheses(self, w, cond_split, fallback):
        """DC1, HW2, HW3, DC4, HW5, DC5 (section 10), read 'supported descriptively' / 'not supported descriptively'."""
        H = {}
        sup = {True: 'supported descriptively', False: 'not supported descriptively', None: 'not available'}
        # DC1: on stairs, excess MSE per row higher in stance than in swing
        for x, y in (('GB', 'G'), ('B', 'A')):
            vals = {}
            for cond in ('stair ascent', 'stair descent'):
                ex = w['excess'].get('%s-%s|%s' % (x, y, cond), {}).get('phases', {})
                vals[cond] = (ex.get('stance', {}).get('excess_mse_per_row'), ex.get('swing', {}).get('excess_mse_per_row'))
            ok = None
            st_tot = self._excess_pooled(x, y, 'test_secondary', dict(stance=1))
            sw_tot = self._excess_pooled(x, y, 'test_secondary', dict(stance=0))
            if st_tot is not None and sw_tot is not None:
                ok = st_tot['excess_mse_per_row'] > sw_tot['excess_mse_per_row']
            H['DC1|%s-%s' % (x, y)] = dict(text='on stairs, the excess MSE per row of %s over %s is higher in stance than '
                                                'in swing' % (x, y), stance=st_tot, swing=sw_tot, by_condition=vals,
                                           reading=sup[ok], label='descriptive check (not blind)')
        # HW2: stair ascent stance, excess per row SS (SS1+SS2) > DS (DS1+DS2), CI of the difference excludes 0
        for x, y in (('GB', 'G'), ('B', 'A')):
            r = None
            if (x in self.acc and y in self.acc and 'test_secondary' in self.splits_avail and self.data.phases is not None
                    and not fallback.get('stair ascent')):
                mode, seeds = self.seed_mode_of((x, y))
                keep = self.keep_for((x, y))
                g = self.groups_dir('test_secondary', 'ascent')
                rs = Resampler(self.design, keep, self.n_boot, 'subject', seed_draw=(mode == 'draw'))

                def ex_per_row(phases):
                    tx = self.term(x, 'test_secondary', groups=g, phase=phases, seeds=seeds)
                    ty = self.term(y, 'test_secondary', groups=g, phase=phases, seeds=seeds)
                    n = tx.n[keep].sum()
                    pt = (point_value_sum(tx, keep) - point_value_sum(ty, keep)) / n if n else _nan()
                    b = (rs.sums(tx.sse, 1) - rs.sums(ty.sse, 1)) / rs.counts(tx.n)
                    return pt, b
                pss, bss = ex_per_row([3, 4])
                pds, bds = ex_per_row([2, 5])
                ci = pct_ci(bss - bds, 95.0)
                ok = bool(isfin(ci[0]) and ci[0] > 0)
                r = dict(ss=pss, ds=pds, difference=pss - pds, ci95=ci, reading=sup[ok])
            H['HW2|%s-%s' % (x, y)] = r or dict(reading=sup[None])
            H['HW2|%s-%s' % (x, y)]['label'] = 'hypothesis (not blind)'
        # HW3: stair ascent stance SSE(e_F) > SSE(e_M) for knee and hip of B and GB
        for key in ('B', 'GB'):
            a = self._wrench_stance_sum(key, 'test_secondary', 'ascent')
            if a is None:
                H['HW3|%s' % key] = dict(reading=sup[None], label='hypothesis (not blind)')
                continue
            sf, sm = a[24:27], a[27:30]
            ok = bool(sf[0] > sm[0] and sf[1] > sm[1])
            H['HW3|%s' % key] = dict(sse_eF=sf.tolist(), sse_eM=sm.tolist(), reading=sup[ok],
                                     label='hypothesis (not blind)')
        # DC4: swing share of the physics arms' stair SSE < 10 %
        for key in ('B', 'GB'):
            if key not in self.acc or 'test_secondary' not in self.splits_avail:
                H['DC4|%s' % key] = dict(reading=sup[None])
                continue
            mode, seeds = self.seed_mode_of((key,))
            keep = self.keep_for((key,))
            sw = point_value_sum(self.term(key, 'test_secondary', stance=0, seeds=seeds), keep)
            al = point_value_sum(self.term(key, 'test_secondary', seeds=seeds), keep)
            share = sw / al if al else None
            H['DC4|%s' % key] = dict(swing_share=share, reading=sup[share is not None and share < 0.10],
                                     label='descriptive check (not blind)')
        # HW5: mean vertical-force error per phase on stairs (descriptive only)
        for key in ('B', 'GB'):
            rows = {}
            for cond in ('stair ascent', 'stair descent'):
                for k, v in w['cells'].items():
                    if k.startswith('%s|%s|' % (key, cond)):
                        rows[k.split('|', 2)[2] + ' ' + cond] = v['mean_dw'][1]
            H['HW5|%s' % key] = dict(mean_dFy_by_phase=rows, reading='descriptive only (no directional prediction)',
                                     label='descriptive')
        # DC5: excess per row by contact third; Mz single-component share in early stance on stairs
        for x, y in (('B', 'A'), ('GB', 'G')):
            thirds = {}
            for cond in ('stair ascent', 'stair descent'):
                ex = w['excess'].get('%s-%s|%s' % (x, y, cond), {}).get('phases', {})
                thirds[cond] = {t: ex.get('third %s' % t, {}).get('excess_mse_per_row') for t in ('early', 'mid', 'late')}
            H['DC5|%s-%s' % (x, y)] = dict(excess_by_third=thirds, label='descriptive (A13 comparison)')
        for key in ('B', 'GB'):
            vals = {}
            for cond in ('stair ascent', 'stair descent'):
                c = w['cells'].get('%s|%s|third early' % (key, cond))
                vals[cond] = [c['R'][i][5] for i in range(3)] if c else None
            H['DC5_Mz|%s' % key] = dict(R_Mz_early_stance=vals, label='descriptive (A13 comparison)')
        return H

    def _excess_pooled(self, x, y, sp, sel):
        if x not in self.acc or y not in self.acc or sp not in self.splits_avail:
            return None
        mode, seeds = self.seed_mode_of((x, y))
        keep = self.keep_for((x, y))
        tx = self.term(x, sp, seeds=seeds, **sel)
        ty = self.term(y, sp, seeds=seeds, **sel)
        n = tx.n[keep].sum()
        if n == 0:
            return None
        d = (point_value_sum(tx, keep) - point_value_sum(ty, keep)) / n
        tot_x = self.term(x, sp, seeds=seeds)
        tot = (point_value_sum(tot_x, keep) - point_value_sum(self.term(y, sp, seeds=seeds), keep))
        share = (point_value_sum(tx, keep) - point_value_sum(ty, keep)) / tot if tot else None
        return dict(excess_mse_per_row=float(d), row_share=float(n / tot_x.n[keep].sum()),
                    share_of_dSSE=float(share) if share is not None else None)

    def _wrench_stance_sum(self, key, sp, direction):
        w = self.wacc.get(key)
        if not w or sp not in self.splits_avail or not w['complete'].get(sp):
            return None
        o = self.data.get_oof(sp)
        A = w['acc'][sp].mean(axis=0).reshape(o.G, 2, N_PHASE, N_THIRD, N_BIN5, N_WCOL)
        A = A[self.groups_dir(sp, direction)]
        return A[:, 1].reshape(-1, N_WCOL).sum(axis=0)

    # -------------------------------------------------------------- validation side, costs, curves
    def validation_side(self):
        """T1 (folds, selected config and validation RMSE per arm and fold), K5/K5b counts, F9 curves, and the
        validation re-check (pooled RMSE from pred_val against selection_metric)."""
        t1 = dict(folds=[], selected={})
        for f in self.design.folds:
            t1['folds'].append(dict(fold=int(f['fold']), test=f['test'], val=f['val'], counts=f.get('counts')))
        k5, k5b, curves, recheck = {}, {}, {}, {}
        for arm in MC.ARMS_TUNED + MC.ARMS_EXPL:
            k5[arm] = dict(max_checks=0, n=0)
            k5b[arm] = dict(first_check=0, n=0)
            for f in range(MC.N_FOLDS):
                cfg = self.sel_cfg(f, 'AS' if arm == 'ASP' else arm)
                sel = ((self.selection or {}).get('folds') or {}).get('%02d' % f, {}).get(arm, {})
                t1['selected']['%s|%02d' % (arm, f)] = dict(config_id=cfg, selection_metric=sel.get('selection_metric'),
                                                           status=sel.get('status'), grid=sel.get('grid'))
                if cfg is None or arm not in self.avail:
                    continue
                for name in self.avail[arm]['names'][f]:
                    r = self.runs.get(name) if name else None
                    if r is None or r.status != 'usable':
                        continue
                    k5[arm]['n'] += 1
                    k5b[arm]['n'] += 1
                    k5[arm]['max_checks'] += int(r.metrics.get('stop_reason') == 'max_checks')
                    k5b[arm]['first_check'] += int(r.metrics.get('best_check') == 1)
                    if r.p['seed'] == 0:
                        c = r.curve()
                        if c:
                            curves['%s|%02d' % (arm, f)] = c
                    if self.mode == 'val-only' and r.has('val'):
                        idx, pred = r.load('val', self.access)
                        exp = self.data.indices(f, 'val')
                        if not np.array_equal(idx, exp):
                            recheck[name] = dict(ok=False, note='idx_val differs from the fold validation rows')
                            continue
                        y = self.data.gather('Y', exp)
                        v = math.sqrt(float(((pred - y) ** 2).sum()) / (3.0 * y.shape[0]))
                        sm = r.metrics.get('selection_metric')
                        recheck[name] = dict(val_rmse=v, selection_metric=sm,
                                             ok=bool(isfin(sm) and abs(v - float(sm)) <= 1e-5 * max(1.0, abs(v))))
            for d in (k5[arm], k5b[arm]):
                d['share'] = (d.get('max_checks', d.get('first_check')) / d['n']) if d['n'] else None
        self.t1, self.k5, self.k5b, self.curves, self.val_recheck = t1, k5, k5b, curves, recheck

    def costs(self):
        per_arm = {}
        groups = {}
        for r in self.runs.values():
            if r.pseudo:
                continue
            kind = r.p['kind']
            key = r.p['arm'] if kind != 'div' else '%s|div' % r.p['arm']
            groups.setdefault(key, []).append(r)
        for key, rs in groups.items():
            d = dict(n_runs=len(rs))
            for k in ('n_params', 'train_seconds', 'checks_run', 'best_check', 'rows_seen_at_best', 'steps_to_best',
                      'val_seconds_mean', 'n_attempts', 'steps_per_check_mean'):
                v = [float(r.metrics[k]) for r in rs if isfin(r.metrics.get(k))]
                d[k] = dict(median=float(np.median(v)), min=min(v), max=max(v), n=len(v)) if v else None
            tot = [float(r.metrics['total_seconds']) for r in rs
                   if isfin(r.metrics.get('total_seconds')) and r.metrics.get('n_attempts') in (1, None)]
            d['total_seconds_single_attempt'] = dict(median=float(np.median(tot)), min=min(tot), max=max(tot)) if tot else None
            d['stop_reasons'] = {}
            for r in rs:
                s = str(r.metrics.get('stop_reason'))
                d['stop_reasons'][s] = d['stop_reasons'].get(s, 0) + 1
            d['resumed'] = sum(1 for r in rs if (r.metrics.get('n_attempts') or 1) > 1)
            per_arm[key] = d
        ledger = read_json(self.args.ledger) if self.args.ledger and os.path.exists(self.args.ledger) else None
        self.cost = dict(per_arm=per_arm, ledger=ledger, tier=self.tier,
                         waves=(self.unblind or {}).get('waves'), k_events=(self.unblind or {}).get('k_events'),
                         amendments=(self.unblind or {}).get('amendments'),
                         k4_flags=(self.selection or {}).get('k4_flags'),
                         k3_listed=(self.selection or {}).get('k3'))

    # -------------------------------------------------------------- 9.4
    def question(self):
        R = self.reg
        q = {}
        cell = {}
        for pair, ids in (('MLP', ('S10', 'P2', 'S2')), ('TCN', ('S9', 'P1', 'S1'))):
            for cond, cid in zip(('ID of the unseen subjects', 'ramps', 'stairs'), ids):
                e = R.get(cid)
                cell['%s|%s' % (pair, cond)] = dict(id=cid, family=MC.FAMILY_OF[cid], reading=short_reading(e),
                                                    ratio=e.get('ratio') if e and e.get('estimable') else None,
                                                    ci=e.get('ci_holm') if e and e.get('estimable') else None,
                                                    level=e.get('holm_level') if e and e.get('estimable') else None)
        q['when_table'] = dict(cells=cell, caption='each cell is read at its own family\'s level (P, S-stairs or '
                                                   'S-shift); no error rate covers the table as a whole')
        q['ramp_statement'] = self.ramp_statement()
        q['qualifiers'] = {cid: self.qualifiers(cid) for cid in ('P1', 'P2')}
        self.q = q

    def _rc(self, cid):
        e = self.reg.get(cid)
        if not e or not e.get('estimable'):
            return 'not estimable'
        return fmt_rci(e['ratio'], e['ci_holm'], e['holm_level'])

    def _interaction_text(self):
        e = self.expl.get('(GB/G)/(B/A)|test_primary') if hasattr(self, 'expl') else None
        if not e or not e.get('estimable'):
            return 'not estimable'
        return fmt_rci(e['ratio'], e['ci95'], 95.0) + ', exploratory'

    def ramp_statement(self):
        p1, p2 = self.reg.get('P1'), self.reg.get('P2')
        r1, r2 = short_reading(p1), short_reading(p2)
        inter = ('Whether the two architectures differ is not tested at a pre-spec level; the exploratory interaction '
                 '(GB/G)/(B/A) is %s' % self._interaction_text())
        if r1 == 'not estimable' and r2 == 'not estimable':
            return dict(row='none', text='P1 and P2 not estimable')
        if r1 == 'not estimable':
            return dict(row='P1 not estimable',
                        text='MLP (P2): %s, %s; TCN (P1): not estimable (%s)' % (
                            p2['reading'], self._rc('P2'), p1.get('removed_reason')))
        if r2 == 'not estimable':
            return dict(row='P2 not estimable',
                        text='TCN (P1): %s, %s; MLP (P2): not estimable (%s)' % (
                            p1['reading'], self._rc('P1'), p2.get('removed_reason')))
        if r2 == 'lower' and r1 == 'lower':
            return dict(row='lower|lower', text='lower ramp error with the physics layer for both architectures')
        if r2 == 'lower' and r1 == ND:
            return dict(row='lower|nd', text='lower RMSE with the physics layer for the MLP (P2); not detected for the '
                                             'TCN (P1: %s). %s' % (self._rc('P1'), inter))
        if r2 == ND and r1 == 'lower':
            return dict(row='nd|lower', text='lower RMSE with the physics layer for the TCN (P1); not detected for the '
                                             'MLP (P2: %s). %s' % (self._rc('P2'), inter))
        if r2 == ND and r1 == ND:
            return dict(row='nd|nd', text='no detectable difference with the physics layer on ramps for either '
                                          'architecture (P2: %s; P1: %s)' % (self._rc('P2'), self._rc('P1')))
        if r2 == 'higher' and r1 == 'higher':
            return dict(row='higher|higher', text='higher ramp error with the physics layer for both architectures')
        return dict(row='other', text='MLP (P2): %s, %s. TCN (P1): %s, %s. %s' % (
            p2['reading'], self._rc('P2'), p1['reading'], self._rc('P1'), inter))

    def qualifiers(self, cid):
        """Qualifiers 1-5 of 9.4 attached to a 'lower' reading of P1 (P2)."""
        e = self.reg.get(cid)
        if not e or not e.get('estimable') or e['decision'] != 'lower':
            return []
        info, shift, idc, seg = ('S3', 'S7', 'S9', 'S5') if cid == 'P1' else ('S4', 'S8', 'S10', 'S6')
        out = []
        si = self.reg.get(info)
        if short_reading(si) == 'lower':
            out.append('the gain is attributed to the physics output layer (%s: lower)' % info)
        else:
            out.append('lower RMSE with the physics layer; not separable from supplying tau0n and Bg (%s: %s)'
                       % (info, si.get('reading') if si.get('estimable') else 'not estimable'))
        ss, sid = self.reg.get(shift), self.reg.get(idc)
        rs = short_reading(ss)
        if rs == 'lower':
            out.append('a gain specific to the shift')
        elif rs == ND:
            t = ('lower ramp error with the physics layer; the ratio on the unseen subjects\' in-distribution frames '
                 '(treadmill and level-ground walking; %s) is %s, so the gain is not shown to be specific to the shift'
                 % (idc, sid.get('reading') if sid.get('estimable') else 'not estimable'))
            if short_reading(sid) == 'lower':
                t += '; lower error in and out of distribution'
            out.append(t)
        elif rs == 'higher':
            out.append('lower ramp error with the physics layer, but a larger degradation from in-distribution frames to '
                       'ramps than the direct model (%s %s)' % (shift, self._rc(shift)))
        else:
            out.append('shift qualifier not available (%s not estimable)' % shift)
        sg = self.reg.get(seg)
        rg = short_reading(sg)
        ex = self.expl.get(('GB/GS|test_primary' if cid == 'P1' else 'B/AS|test_primary'), {})
        exn = 'GB/GS' if cid == 'P1' else 'B/AS'
        exr = fmt_rci(ex.get('ratio'), ex.get('ci95'), 95.0) if ex.get('estimable') else 'not estimable'
        if rg == 'lower':
            t = ('part of the gain is attainable by giving the direct model the segment properties (exploratory %s %s)'
                 % (exn, exr))
            if ex.get('estimable') and isfin(ex['ci95'][1]) and ex['ci95'][1] < 1.0:
                t += '; the physics-layer model stays lower than the segment-input model (exploratory)'
            out.append(t)
        # 9.4 qualifier 3: "Report S5 (S6) and the exploratory GB/GS (B/AS) together" (every branch)
        elif rg == ND:
            out.append('the segment-property control is inconclusive (%s %s); exploratory %s %s' % (
                'GS/G' if cid == 'P1' else 'AS/A', self._rc(seg), exn, exr))
        elif rg == 'higher':
            out.append('the segment properties raised the direct model\'s error (%s %s); the control is not informative '
                       'about anatomy as the source of the gain, because the vector also identifies subjects; '
                       'exploratory %s %s' % ('GS/G' if cid == 'P1' else 'AS/A', self._rc(seg), exn, exr))
        else:
            out.append('segment qualifier not available (%s not estimable)' % seg)
        direct = 'G' if cid == 'P1' else 'A'
        k = self.k5b.get(direct, {})
        if k.get('n') and k['first_check'] / k['n'] > 0.25:
            out.append('the direct arm\'s selected models stopped at the first validation check')
        out.extend(e.get('qualifiers', []))
        return out

    # -------------------------------------------------------------- outputs
    def per_subject_npz(self, path):
        keys = [k for k in self.MAIN_KEYS if k in self.acc]
        splits = list(self.splits_avail)
        sse = np.full((len(keys), 3, len(splits), 22, 3), np.nan)
        n = np.zeros((len(splits), 22))
        for i, k in enumerate(keys):
            for si, s in enumerate(self.acc[k]['seeds']):
                for j, sp in enumerate(splits):
                    t = self.term(k, sp)
                    sse[i, s, j] = t.sse[si]
        for j, sp in enumerate(splits):
            n[j] = self.data.get_oof(sp).N.reshape(22, -1).sum(axis=1)
        buf = io.BytesIO()
        np.savez(buf, sse=sse, n=n, arms=np.array(keys), splits=np.array(splits),
                 subjects=np.array(self.design.subjects), seeds=np.array([0, 1, 2]))
        tmp = path + '.tmp'
        with open(tmp, 'wb') as fh:
            fh.write(buf.getvalue())
        os.replace(tmp, path)

    def register_csv(self, path):
        cols = ['id', 'family', 'label', 'estimable', 'frames', 'ratio', 'ci95_lo', 'ci95_hi', 'holm_level', 'ci_holm_lo',
                'ci_holm_hi', 'p', 'p_holm', 'half_width', 'reading', 'n_subjects']
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(cols)
        for cid in MC.CONTRAST_ORDER:
            e = self.reg[cid]
            w.writerow([cid, e['family'], e['label'], e.get('estimable'), e.get('frames'), e.get('ratio'),
                        (e.get('ci95') or [None, None])[0], (e.get('ci95') or [None, None])[1], e.get('holm_level'),
                        (e.get('ci_holm') or [None, None])[0], (e.get('ci_holm') or [None, None])[1], e.get('p'),
                        e.get('p_holm'), e.get('half_width'), e.get('reading'), e.get('n_subjects')])
        for vid, e in self.vreg.items():
            # family V: the fold-cluster CI; the exploratory stairs versions: the subject-bootstrap CI (9.2)
            vc = (e.get('ci95_fold') if e['family'] == 'V' else e.get('ci95')) or [None, None]
            vh = e.get('half_width_fold') if e['family'] == 'V' else e.get('half_width')
            w.writerow([vid, e['family'], e['label'], e.get('estimable'), e.get('frames'), e.get('ratio'),
                        vc[0], vc[1], 95.0 if e.get('estimable') else None,
                        None, None, None, None, vh, e.get('reading'), None])
        MC.write_text_atomic(path, buf.getvalue(), overwrite=True)

    def t9(self):
        rows = []
        for cid in MC.CONTRAST_ORDER:
            e = self.reg[cid]
            rows.append(dict(id=cid, family=e['family'], label=e['label'], estimable=e.get('estimable')))
        for vid, e in self.vreg.items():
            rows.append(dict(id=vid, family=e['family'], label=e['label'], estimable=e.get('estimable')))
        n_expl = 0
        for eid, e in self.expl.items():
            rows.append(dict(id=eid, family='exploratory', label=e['label'], estimable=e.get('estimable')))
            n_expl += int(bool(e.get('estimable')))
        for name in ('R_div', 'R_vol'):
            for k, d in self.div.get(name, {}).items():
                rows.append(dict(id='%s %s' % (name, k), family='exploratory', label=d.get('label', 'exploratory'),
                                 estimable=True))
                n_expl += 1
        for k, v in self.slopes.items():
            rows.append(dict(id='slope ' + k, family='exploratory', label=v.get('label', 'exploratory'), estimable=True))
            n_expl += 1
        for k, v in self.deg.items():
            rows.append(dict(id='degradation ' + k, family='exploratory', label=v.get('label', 'exploratory'),
                             estimable=True))
            n_expl += 1
        # the stairs versions of V1-V4 are exploratory CIs (9.2) and count in N
        n_expl += sum(1 for e in self.vreg.values() if e.get('estimable') and e['family'] == 'exploratory')
        # section 10 is exploratory (9.2): every dSSE CI (per phase and total) and the HW2 difference CI count in N
        n_sec10 = 0
        for k, e in sorted((self.wr.get('excess') or {}).items()):
            for ph, r in e['phases'].items():
                if isfin((r.get('dSSE_ci95') or [None])[0]):
                    rows.append(dict(id='dSSE %s|%s' % (k, ph), family='exploratory', label='exploratory', estimable=True))
                    n_sec10 += 1
            if isfin(((e.get('total') or {}).get('ci95') or [None])[0]):
                rows.append(dict(id='dSSE total %s' % k, family='exploratory', label='exploratory', estimable=True))
                n_sec10 += 1
        for k, h in sorted((self.wr.get('hypotheses') or {}).items()):
            if k.startswith('HW2|') and isfin((h.get('ci95') or [None])[0]):
                rows.append(dict(id=k + ' SS - DS', family='exploratory', label='exploratory', estimable=True))
                n_sec10 += 1
        n_expl += n_sec10
        # Amendment M2 Q3: the absolute-RMSE CIs (T3, T6, F1, F2, F5, F8) count in N, each distinct CI once (F5 and F10
        # plot T3 CIs, F8 plots the T6 cells' CIs, and a T2 beside-ratio CI equal to its T3 CI is the same interval)
        n_abs, seen = {}, set()

        def add_abs(kind, rid, arm, frames, part, d, label):
            ci = (d or {}).get('ci95') or [None, None]
            if not (isfin(ci[0]) and isfin(ci[1])):
                return
            sig = (arm, frames, part, d.get('rmse'), ci[0], ci[1])
            if sig in seen:
                return
            seen.add(sig)
            rows.append(dict(id=rid, family='exploratory', label=label, estimable=True))
            n_abs[kind] = n_abs.get(kind, 0) + 1

        for k, row in sorted(self.t3.items()):
            arm, fs = k.split('|', 1)
            for part in ('pooled',) + tuple(JOINTS):
                add_abs('T3 pooled and per-joint RMSE (also F5, F10)', 'RMSE %s|%s' % (k, part), arm, fs, part,
                        row.get(part), row.get('label', 'exploratory'))
        for k, d in sorted(self.cells.items()):
            arm, g = k.split('|', 1)
            add_abs('RMSE per incline and step height (F1, F2)', 'RMSE %s' % k, arm, g, 'pooled', d,
                    d.get('label', 'exploratory'))
        for k, d in sorted((self.div.get('rmse') or {}).items()):
            arm, rest = k.split('|', 1)
            add_abs('T6 diversity-cell RMSE (also F8)', 'RMSE diversity %s' % k, ('div', arm), rest, 'pooled', d,
                    d.get('label', 'exploratory (seed 1 only)'))
        t3_name = {'test_level': 'ID', 'test_primary': 'ramps all', 'test_secondary': 'stairs all'}
        for cid in MC.CONTRAST_ORDER:
            e = self.reg[cid]
            if not e.get('estimable'):
                continue
            keys = self.defs[cid][1]
            lab = 'exploratory' + (' (seed 0 only)' if self.seed_mode_of(keys)[0] != 'draw' else '')
            for side, arm in (('x', keys[0]), ('y', keys[1])):
                for sp, d in (e.get('rmse_' + side) or {}).items():
                    add_abs('T2 pooled RMSE beside the ratios (only where it differs from the T3 CI)',
                            'RMSE %s %s|%s' % (cid, arm, t3_name.get(sp, sp)), arm, t3_name.get(sp, sp), 'pooled', d,
                            lab)
        n_abs_total = sum(n_abs.values())
        n_expl += n_abs_total
        n_v = sum(1 for e in self.vreg.values() if e.get('estimable') and e['family'] == 'V')
        return dict(rows=rows, n_exploratory_ci=n_expl, n_v_ci=n_v, n_section10_ci=n_sec10,
                    n_absolute_rmse_ci=n_abs_total, n_absolute_rmse_ci_by_kind=n_abs,
                    n_uncontrolled_95_ci=n_expl + n_v,
                    note='V\'s descriptive 95 %% CIs and the exploratory 95 %% CIs carry no error control; about 5 %% of '
                         'the comparison CIs are expected to exclude 1 (dSSE, slopes: 0) by chance, and about 5 %% of '
                         'the absolute-RMSE CIs are expected to miss their true value. N counts the exploratory ratio, '
                         'slope, slope-difference, degradation, R_div/R_vol, V-stairs and section 10 (dSSE per phase and '
                         'total, HW2) CIs and, by Amendment M2 Q3, the absolute-RMSE CIs (T3, T6, F1, F2, F5, F8), each '
                         'distinct CI once: %s (%d in all); fold-cluster sensitivity CIs and the robustness intervals '
                         '(a)-(g) are not counted separately' % (
                             '; '.join('%s %d' % kv for kv in n_abs.items()) or 'none', n_abs_total))


def point_value_sum(term, keep):
    return float(term.sse[:, keep].mean(axis=0).sum())


def ci_code_zero(ci):
    if ci is None or not (isfin(ci[0]) and isfin(ci[1])):
        return 'covers'
    if ci[1] < 0:
        return 'below'
    if ci[0] > 0:
        return 'above'
    return 'covers'


def cell_mask(G, groups=None, stance=None, phase=None, third=None, bin5=None):
    """Boolean mask over the (G, 2, 9, 4, 6) cell cube of one subject, flattened."""
    m = np.ones((G, 2, N_PHASE, N_THIRD, N_BIN5), dtype=bool)

    def axis_mask(n, sel):
        a = np.zeros(n, dtype=bool)
        a[list(sel) if isinstance(sel, (list, tuple)) else [sel]] = True
        return a
    if groups is not None:
        m &= axis_mask(G, groups)[:, None, None, None, None]
    if stance is not None:
        m &= axis_mask(2, stance)[None, :, None, None, None]
    if phase is not None:
        m &= axis_mask(N_PHASE, phase)[None, None, :, None, None]
    if third is not None:
        m &= axis_mask(N_THIRD, third)[None, None, None, :, None]
    if bin5 is not None:
        m &= axis_mask(N_BIN5, bin5)[None, None, None, None, :]
    return m.ravel()


def _wrench_cols(wh, wbw, Bg):
    """Per-row columns of the wrench accumulator (section 10):
    0-5 dw^2, 6-11 dw, 12-17 w_bw, 18-23 w_hat, 24-26 e_F^2, 27-29 e_M^2, 30-32 e_F e_M, 33-50 (e_i - Bg_ij dw_j)^2
    (i * 6 + j), 51-53 e^2 with e = Bg dw = e_F + e_M."""
    dw = wh - wbw
    eF = np.einsum('nij,nj->ni', Bg[:, :, :3], dw[:, :3])
    eM = np.einsum('nij,nj->ni', Bg[:, :, 3:], dw[:, 3:])
    e = eF + eM
    single = (e[:, :, None] - Bg * dw[:, None, :]) ** 2                 # (n, 3, 6)
    return np.concatenate([dw ** 2, dw, wbw, wh, eF ** 2, eM ** 2, eF * eM, single.reshape(-1, 18), e ** 2], axis=1)


def wrench_cell_summary(a, n):
    """Summary of one wrench cell from its column sums a (N_WCOL,) and row count n."""
    sse_e = a[51:54]
    with np.errstate(divide='ignore', invalid='ignore'):
        R = [[float(1.0 - a[33 + i * 6 + j] / sse_e[i]) if sse_e[i] > 0 else None for j in range(6)] for i in range(3)]
        Rf = [float(1.0 - a[27 + i] / sse_e[i]) if sse_e[i] > 0 else None for i in range(3)]
        Rm = [float(1.0 - a[24 + i] / sse_e[i]) if sse_e[i] > 0 else None for i in range(3)]
    return dict(n=n, rmse_dw=np.sqrt(a[0:6] / n).tolist(), mean_dw=(a[6:12] / n).tolist(),
                mean_w_bw=(a[12:18] / n).tolist(), mean_w_hat=(a[18:24] / n).tolist(),
                sse_eF=a[24:27].tolist(), sse_eM=a[27:30].tolist(), cross2=(2.0 * a[30:33]).tolist(),
                sse_e=sse_e.tolist(), R=R, R_force=Rf, R_moment=Rm)


UNBLIND_REQUIRED = ('evaluate_matched.py', 'matched_common.py')
UNBLIND_VERIFIED_IF_LISTED = ('plots_matched.py', 'make_report_matched.py')


def check_unblind(path):
    """The unblind record (section 13 step 6): JSON with 'utc' and 'code_sha256' {file name: sha256} of the code-freeze-2
    files.  evaluate_matched.py and matched_common.py (FAMILIES, holm_levels, ALPHA, the draw seeds, LABELS) must be
    listed with their current sha256; plots_matched.py and make_report_matched.py are verified when listed."""
    if not path or not os.path.exists(path):
        raise Refused('--final needs --unblind with an existing unblind record')
    rec = read_json(path)
    if not isinstance(rec, dict) or 'utc' not in rec or 'code_sha256' not in rec:
        raise Refused('unblind record %s lacks utc or code_sha256' % path)
    listed = {os.path.basename(k): v for k, v in (rec['code_sha256'] or {}).items()}
    for name in UNBLIND_REQUIRED + UNBLIND_VERIFIED_IF_LISTED:
        if name not in listed:
            if name in UNBLIND_REQUIRED:
                raise Refused('unblind record does not list %s (code freeze 2)' % name)
            continue
        cur = os.path.join(MC.HERE, name)
        if not os.path.exists(cur) or MC.sha256_file(cur) != listed[name]:
            raise Refused('unblind record: %s sha256 differs from the code-freeze-2 hash' % name)
    return rec


def check_final_out(runs, out):
    """--final on the real fetch tree (exp_revision/matched/runs) writes only into results/eval_files, so the one
    first_test_read_utc.txt there is the stamp that '--final runs once' tests (13 step 6, 16.12)."""
    real_runs = os.path.join(MC.MATCHED, 'runs')
    canon = os.path.join(MC.MATCHED, 'results', 'eval_files')
    if _inside(runs, real_runs) and os.path.realpath(out) != os.path.realpath(canon):
        raise Refused('--final on the real runs writes only to %s (got --out %s)' % (canon, out))
    if _inside(runs, real_runs) and os.path.exists(os.path.join(canon, 'first_test_read_utc.txt')):
        raise Refused('--final runs once: %s exists' % os.path.join(canon, 'first_test_read_utc.txt'))


# ------------------------------------------------------------------------------------------------ A7 procedure (C6)
def a7_procedure(ev):
    """K3 and K4 recomputed with the resample procedure of camargo/scripts/evaluate.py: subject-only bootstrap, seeds
    averaged, --n-boot resamples, 95 % nanpercentile CI (C6).  In the pseudo tree A stands for A@B (A at h512_d3)."""
    out = {}
    for name, (x, y) in (('K3', ('B', 'G')), ('K4', ('B', 'A'))):
        for sp in ('test_primary', 'test_secondary'):
            if sp not in ev.splits_avail or x not in ev.acc or y not in ev.acc:
                continue
            keep = ev.keep_for((x, y))
            tx, ty = ev.term(x, sp), ev.term(y, sp, power=-1)
            rs = Resampler(ev.design, keep, ev.n_boot, 'subject', seed_draw=False)
            b = boot_values([tx, ty], rs)
            ci = pct_ci(b, 95.0)
            key = name if sp == 'test_primary' else name + '_stairs'
            out[key] = dict(ratio=point_value([tx, ty], keep), ci95=ci, half_width=(ci[1] - ci[0]) / 2.0,
                            n_subjects=int(keep.sum()), n_frames=int(tx.n[keep].sum()), n_boot=ev.n_boot,
                            model=x, comparator=y)
    return out


def read_prespec_record(path):
    """results/eval_files/prespec_sha256.txt (13 step 1; repeated by every amendment): its lines as text (comment lines
    carry the UTC times; the others are sha256 lines).  A local file (X9)."""
    if not path or not os.path.exists(path):
        return None
    with open(path) as fh:
        lines = [ln.rstrip('\n') for ln in fh if ln.strip()]
    return dict(path=os.path.abspath(path), lines=lines)


def read_k1a(path):
    """The K1a result of k1a_check.py (validation only; X7): pass flag, tolerance and the duplicate-GB comparison."""
    if not path or not os.path.exists(path):
        return None
    d = read_json(path)
    g = d.get('gb_duplicate') or {}
    return dict(path=os.path.abspath(path), passed=d.get('pass'), tolerance=d.get('tolerance'), rows=d.get('rows'),
                gb_duplicate=dict(bitwise_equal=g.get('bitwise_equal'), max_abs_dev=g.get('max_abs_dev'),
                                  runs=g.get('runs')))


# ------------------------------------------------------------------------------------------------ main
def build_output(ev):
    reg = {cid: strip(e) for cid, e in ev.reg.items()}
    tables = dict(T1=ev.t1, T2=dict(register=reg, families=ev.fams, V=strip(ev.vreg)),
                  T3=ev.t3, T3_cells=ev.cells, T4=ev.deg, T5=ev.slopes,
                  T6=ev.div, T7=dict(wrench=ev.wr, w0=ev.w0), T8=ev.cost, T9=ev.t9())
    meta = dict(mode=ev.mode, n_boot=ev.n_boot, seeds=[0, 1, 2], tier=ev.tier, k1b_gb_killed=ev.k1b,
                killed=sorted(ev.killed), created_utc=utc_now(),
                hashes={os.path.basename(p): MC.sha256_file(p) for p in
                        (os.path.abspath(__file__), os.path.join(MC.HERE, 'matched_common.py'),
                         ev.design.path, ev.args.selection, ev.data.phases_path) if p and os.path.exists(p)},
                children_checked=ev.data.child_checked, phases=bool(ev.data.phases is not None),
                splits_read=list(ev.splits_avail), test_files_opened=ev.access.test_files_opened,
                seed_draw=dict(MC.SEED_DRAW), subject_draw_seed=MC.SUBJECT_DRAW_SEED, fold_draw_seed=MC.FOLD_DRAW_SEED,
                notes=ev.notes, run_status=ev.run_status,
                availability={k: [bool(x) for x in v['ok']] for k, v in ev.avail.items()},
                fold_state={k: list(v['state']) for k, v in ev.avail.items()}, k3_failed_folds=ev.k3_failed,
                prespec_record=read_prespec_record(getattr(ev.args, 'prespec_record', None)),
                k1a=read_k1a(getattr(ev.args, 'k1a', None)))
    return dict(register=reg, families=ev.fams, V=strip(ev.vreg), question=ev.q, exploratory=strip(ev.expl),
                per_fold_spread=ev.per_fold_spread, tables=tables, wrench=ev.wr, diversity=ev.div, costs=ev.cost,
                curves=ev.curves, k5=ev.k5, k5b=ev.k5b, val_recheck=ev.val_recheck, meta=meta)


def run(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    base = MC.BASE
    ap.add_argument('--runs', default=os.path.join(base, 'runs'))
    ap.add_argument('--folds', default=os.path.join(base, 'data', 'folds.json'))
    ap.add_argument('--children', default=os.path.join(base, 'data', 'folds'))
    ap.add_argument('--dataset', default=None, help='dataset_a7 (default data/dataset_a7, else camargo_data/dataset_a7)')
    ap.add_argument('--selection', default=os.path.join(base, 'results', 'eval_files', 'selection.json'))
    ap.add_argument('--phases', default=os.path.join(base, 'data', 'phases.npz'))
    ap.add_argument('--w0', default=os.path.join(base, 'results', 'eval_files', 'w0.json'))
    ap.add_argument('--ledger', default=os.path.join(base, 'results', 'eval_files', 'ledger.json'))
    ap.add_argument('--prespec-record', default=os.path.join(base, 'results', 'eval_files', 'prespec_sha256.txt'))
    ap.add_argument('--k1a', default=os.path.join(base, 'results', 'eval_files', 'k1a_check.json'))
    ap.add_argument('--tier', default=None, choices=['T0', 'T1', 'T2', 'T3', 'T4'])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--val-only', action='store_true')
    g.add_argument('--pseudo', action='store_true')
    g.add_argument('--final', action='store_true')
    ap.add_argument('--unblind', default=None)
    ap.add_argument('--n-boot', type=int, default=MC.N_BOOT)
    ap.add_argument('--a7-procedure', action='store_true', help='also compute K3/K4 with the camargo evaluate.py procedure')
    ap.add_argument('--out', default=os.path.join(base, 'results', 'eval_files'))
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)
    if args.dataset is None:
        cand = os.path.join(base, 'data', 'dataset_a7')
        args.dataset = cand if os.path.exists(cand) else os.path.join(MC.PROJECT, 'camargo_data', 'dataset_a7')
    out_json = os.path.join(args.out, 'eval_matched_valonly.json' if args.val_only else 'eval_matched.json')
    if args.final:
        check_final_out(args.runs, args.out)
    if args.final and os.path.exists(os.path.join(args.out, 'first_test_read_utc.txt')):
        raise Refused('--final runs once: %s exists' % os.path.join(args.out, 'first_test_read_utc.txt'))
    if os.path.exists(out_json) and not args.overwrite:
        raise Refused('%s exists (use --overwrite)' % out_json)
    if args.final and args.overwrite:
        raise Refused('--final never overwrites')
    ev = Evaluator(args)
    ev.plan()
    ev.validation_side()
    ev.costs()
    if ev.mode == 'val-only':
        ev.splits_avail = []
        ev.acc, ev.acc_basic, ev.wacc = {}, {}, {}
        doc = dict(meta=dict(mode='val-only', created_utc=utc_now(), n_boot=ev.n_boot,
                             availability={k: [bool(x) for x in v['ok']] for k, v in ev.avail.items()},
                             fold_state={k: list(v['state']) for k, v in ev.avail.items()}, notes=ev.notes,
                             run_status=ev.run_status, test_files_opened=ev.access.test_files_opened),
                   tables=dict(T1=ev.t1, T8=ev.cost), curves=ev.curves, k5=ev.k5, k5b=ev.k5b, val_recheck=ev.val_recheck,
                   costs=ev.cost)
        MC.write_json_atomic(out_json, jsonable(doc), overwrite=args.overwrite)
        print('wrote %s (validation side only; %d test files opened)' % (out_json, ev.access.test_files_opened))
        return 0
    ev.load_all()
    ev.register()
    ev.exploratory()
    ev.diversity()
    ev.absolute()
    ev.wrench()
    ev.question()
    if ev.mode == 'final' and ev.access.test_files_opened == 0:
        raise Refused('--final read no test file; nothing is written')
    doc = build_output(ev)
    if args.a7_procedure:
        doc['a7_procedure'] = a7_procedure(ev)
    MC.write_json_atomic(out_json, jsonable(doc), overwrite=args.overwrite)
    ev.per_subject_npz(os.path.join(args.out, 'per_subject_sse.npz'))
    ev.register_csv(os.path.join(args.out, 'register.csv'))
    # counts only on the terminal (no test-split number is printed)
    print('wrote %s, per_subject_sse.npz, register.csv (mode %s, %d test files read, %d contrasts estimable)'
          % (out_json, ev.mode, ev.access.test_files_opened, sum(1 for e in ev.reg.values() if e.get('estimable'))))
    return 0


def main(argv=None):
    try:
        return run(argv)
    except Refused as e:
        print('REFUSED: %s' % e, file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
