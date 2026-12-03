#!/usr/bin/env python3
"""matched_common.py - shared names of the matched physics-layer experiment (PRE_SPEC.md section 16.1).

Every script of exp_revision/matched/scripts/ (local) and WORK/scripts_matched/ (LUMI) imports this module.  It holds
only names, regexes and small helpers; it reads no data and no run output.

Contents
  arms        ARMS_MLP, ARMS_TCN, ARMS_TUNED, ARMS_EXPL, DIV_ARMS, DIV_CELLS, ARM_TRAINER, ARM_KIND, PLAIN_NAMES
  grids       MLP_GRID, TCN_GRID (lists of (config_id, hparams) in grid order), grid_of(arm), CADENCE, CADENCE_K1A
  contrasts   PAIRS_P, PAIRS_S, V, FAMILIES (P, S-stairs, S-info, S-shift; 2026-11-06 decisions note (a)), FAMILY_OF,
              ALPHA, holm_levels(m), K1B_REMOVED, families_after_removal(removed), LABELS
  bootstrap   SEED_DRAW, seed_draws() (m = n_seeds - 1 = 2 seed indices per fold; decisions note (b)),
              subject_draws(k), fold_draws()
  run names   RUN_RE_MAIN, RUN_RE_DIV, RUN_RE_K1A, CHILD_RE, parse_run_name(name), run_name_main/div/k1a(),
              child_name(fold, cell)
  paths       PROJECT, MATCHED, WORK, HERE, BASE, add_import_paths()
  files       sha256_file(path), write_json_atomic(path, obj, overwrite), write_text_atomic(path, text, overwrite)

Self-test (regexes, families, levels, seed draw):  python3 -I -B scripts/matched_common.py --selftest
Uses only the standard library and numpy (numpy 1.26 API).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

# ---------------------------------------------------------------- paths
PROJECT = '/path/to/pinn_feasibility'
MATCHED = os.path.join(PROJECT, 'exp_revision', 'matched')
WORK = '/scratch/PROJECT_ID/USERNAME/exp_matched'
HERE = os.path.dirname(os.path.abspath(__file__))
# relative paths of the spec are relative to exp_revision/matched/ locally and to WORK on LUMI; both are the parent
# of the script directory (scripts/ locally, scripts_matched/ on LUMI)
BASE = os.path.dirname(HERE)
CAMARGO_SCRIPTS = os.path.join(PROJECT, 'camargo', 'scripts')
EXP_COMMON = os.path.join(PROJECT, 'exp_common')
EXP_PDE_SCRIPTS = os.path.join(PROJECT, 'exp_pde_pinn', 'scripts')
JOB_NAME = 'exp_matched'


def add_import_paths():
    """Put the script dir first, then the local camargo/exp_common/exp_pde_pinn script dirs that exist (on LUMI the
    imported copies live next to this file, so only HERE is needed).  Returns the list of dirs added."""
    added = []
    for d in (HERE, CAMARGO_SCRIPTS, EXP_COMMON, EXP_PDE_SCRIPTS):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
            added.append(d)
    return added


# ---------------------------------------------------------------- design constants
FOLD_SEED = 20261106
N_FOLDS = 11
SEEDS = (0, 1, 2)
N_BOOT = 10_000
CAP_GCDH = 120.0
V_ROWS = 450_000

# ---------------------------------------------------------------- arms (section 5.1)
ARMS_MLP = ('A', 'B', 'D', 'AS')
ARMS_TCN = ('G', 'GB', 'GD', 'GS')
ARMS_TUNED = ARMS_MLP + ARMS_TCN
ARMS_EXPL = ('ASP',)
DIV_ARMS = ('A', 'B', 'G', 'GB')
DIV_CELLS = ('k2V', 'k4V', 'k8V', 'k16V', 'k4all', 'k8all')
# (trainer model code, extra).  D's config writes no 'extra' key (train.py implies 'all' for D; keeps C1 bitwise);
# every other non-'none' extra is written.
ARM_TRAINER = {'A': ('A', 'none'), 'B': ('B', 'none'), 'D': ('D', 'all'), 'AS': ('A', 'seg'), 'ASP': ('A', 'segperm'),
               'G': ('G', 'none'), 'GB': ('GB', 'none'), 'GD': ('G', 'all'), 'GS': ('G', 'seg')}
ARM_KIND = {**{a: 'MLP' for a in ARMS_MLP + ARMS_EXPL}, **{a: 'TCN' for a in ARMS_TCN}, 'GBdup': 'TCN'}
PLAIN_NAMES = {'A': 'MLP', 'B': 'MLP + physics layer', 'D': 'MLP + physics inputs', 'AS': 'MLP + segment properties',
               'ASP': 'MLP + permuted segment properties', 'G': 'temporal convolutional net (TCN)',
               'GB': 'TCN + physics layer', 'GD': 'TCN + physics inputs', 'GS': 'TCN + segment properties'}


def writes_extra_key(arm):
    """True if the arm's config carries hparams['extra'] (every non-'none' extra except D's implied 'all')."""
    return arm != 'D' and ARM_TRAINER[arm][1] != 'none'


# ---------------------------------------------------------------- grids (section 6), grid order
def _sci(x):
    return {1e-3: '1e-3', 3e-4: '3e-4'}[x]


MLP_FIXED = {'wd': 1e-5, 'batch': 4096}
TCN_FIXED = {'levels': 4, 'kernel': 5, 'window': 201, 'tile_len': 64, 'wd': 1e-5, 'batch': 1024}
MLP_GRID = [('h%d_d%d_lr%s' % (h, d, _sci(1e-3)), dict(hidden=h, depth=d, lr=1e-3, **MLP_FIXED))
            for h in (256, 512) for d in (3, 4)]
TCN_GRID = [('c%d_L4_lr%s' % (c, _sci(lr)), dict(channels=c, lr=lr, **TCN_FIXED))
            for c in (64, 128) for lr in (1e-3, 3e-4)]
CADENCE = {'val_every_rows': 1048576, 'patience_checks': 40, 'max_checks': 120}
CADENCE_K1A = dict(CADENCE, max_checks=8)
K1A_ARMS = ('A', 'B', 'D', 'AS', 'G', 'GB', 'GBdup', 'GD', 'GS')
K1A_CFG = {'MLP': MLP_GRID[0][0], 'TCN': TCN_GRID[0][0]}


def grid_of(arm):
    """The (config_id, hparams) grid of an arm (copies; ASP and GBdup map to their family's grid)."""
    g = MLP_GRID if ARM_KIND[arm] == 'MLP' else TCN_GRID
    return [(cid, dict(hp)) for cid, hp in g]


# ---------------------------------------------------------------- contrasts and families (section 9.2)
PAIRS_P = {'P1': ('GB', 'G', 'test_primary'), 'P2': ('B', 'A', 'test_primary')}
PAIRS_S = {'S1': ('GB', 'G', 'test_secondary'), 'S2': ('B', 'A', 'test_secondary'),
           'S3': ('GB', 'GD', 'test_primary'), 'S4': ('B', 'D', 'test_primary'),
           'S5': ('GS', 'G', 'test_primary'), 'S6': ('AS', 'A', 'test_primary'),
           'S7': ('GB', 'G', 'degradation'), 'S8': ('B', 'A', 'degradation'),
           'S9': ('GB', 'G', 'test_level'), 'S10': ('B', 'A', 'test_level')}
V = {'V1': ('GB', 'G', 'I_div'), 'V2': ('B', 'A', 'I_div'), 'V3': ('GB', 'G', 'I_vol'), 'V4': ('B', 'A', 'I_vol')}
ALPHA = 0.05
# Holm within each family, familywise ALPHA each (2026-11-06 decisions note (a)); V is descriptive (no Holm)
FAMILIES = {'P': ('P1', 'P2'), 'S-stairs': ('S1', 'S2'), 'S-info': ('S3', 'S4', 'S5', 'S6'),
            'S-shift': ('S7', 'S8', 'S9', 'S10')}
FAMILY_OF = {**{c: f for f, cs in FAMILIES.items() for c in cs}, **{v: 'V' for v in V}}
K1B_REMOVED = ('P1', 'S1', 'S3', 'S7', 'S9')
_SEEN = ('P2', 'S2', 'S4', 'S8', 'S10')
LABELS = {**{c: 'pre-spec (%s), %s' % ('primary' if c in PAIRS_P else 'secondary',
                                        'analogue seen in A7' if c in _SEEN else 'blind')
             for c in list(PAIRS_P) + list(PAIRS_S)},
          **{v: 'pre-spec estimand (descriptive)' for v in V}}
CONTRAST_ORDER = tuple(PAIRS_P) + tuple(PAIRS_S)


def holm_levels(m, alpha=ALPHA):
    """CI levels (percent) of the Holm steps of a family of m contrasts: 100 (1 - alpha/(m - r)), r = 0..m-1."""
    if m < 1:
        raise ValueError('family size must be >= 1, got %r' % (m,))
    return [100.0 * (1.0 - alpha / (m - r)) for r in range(m)]


def families_after_removal(removed):
    """{family: tuple of remaining contrasts} after removing the non-estimable ids (decided before --final)."""
    bad = set(removed) - set(FAMILY_OF)
    if bad:
        raise ValueError('unknown contrast ids %s' % sorted(bad))
    return {f: tuple(c for c in cs if c not in set(removed)) for f, cs in FAMILIES.items()}


# ---------------------------------------------------------------- bootstrap draws (section 9.1)
SUBJECT_DRAW_SEED = 0
FOLD_DRAW_SEED = 0
SEED_DRAW = dict(seed=1, n_seeds=3, m=2)


def seed_draws(n_boot=N_BOOT, n_folds=N_FOLDS):
    """Seed indices of the seed-and-subject bootstrap: per draw and fold m = n_seeds - 1 = 2 indices with replacement
    from {0, 1, 2}; the shared array default_rng(1).integers(0, 3, size=(n_boot, n_folds, 2))."""
    return np.random.default_rng(SEED_DRAW['seed']).integers(0, SEED_DRAW['n_seeds'],
                                                             size=(n_boot, n_folds, SEED_DRAW['m']))


def subject_draws(k=22, n_boot=N_BOOT):
    """Subject resample matrix default_rng(0).integers(0, k, (n_boot, k)) (k < 22 after a K3 drop)."""
    return np.random.default_rng(SUBJECT_DRAW_SEED).integers(0, k, (n_boot, k))


def fold_draws(n_boot=N_BOOT, n_folds=N_FOLDS):
    """Fold-cluster resample matrix default_rng(0).integers(0, 11, (n_boot, 11))."""
    return np.random.default_rng(FOLD_DRAW_SEED).integers(0, n_folds, (n_boot, n_folds))


# ---------------------------------------------------------------- run names (section 16.1) and children (section 4)
_CFG = r'h(?:256|512)_d[34]_lr1e-3|c(?:64|128)_L4_lr(?:1e-3|3e-4)'
RUN_RE_MAIN = (r'^f(?P<fold>\d{2})_(?P<arm>A|B|D|AS|ASP|G|GB|GD|GS)_(?P<cfg>' + _CFG + r')_s(?P<seed>[0-2])$')
RUN_RE_DIV = (r'^f(?P<fold>\d{2})_(?P<arm>A|B|G|GB)_(?P<cfg>' + _CFG + r')_(?P<cell>k(?:2|4|8|16)V|k(?:4|8)all)_s1$')
RUN_RE_K1A = r'^k1a_(?P<arm>A|B|D|AS|G|GB|GBdup|GD|GS)_(?P<cfg>h256_d3_lr1e-3|c64_L4_lr1e-3)_s0$'
CHILD_RE = r'^f(\d\d)(?:_(k2V|k4V|k8V|k16V|k4all|k8all))?$'
_RES = (('main', re.compile(RUN_RE_MAIN)), ('div', re.compile(RUN_RE_DIV)), ('k1a', re.compile(RUN_RE_K1A)))
_CHILD = re.compile(CHILD_RE)


def child_name(fold, cell=None):
    """'f{ff}' (base) or 'f{ff}_{cell}' (diversity)."""
    fold = int(fold)
    if not 0 <= fold < N_FOLDS:
        raise ValueError('fold out of range: %r' % (fold,))
    if cell is not None and cell not in DIV_CELLS:
        raise ValueError('unknown cell %r' % (cell,))
    return 'f%02d' % fold if cell is None else 'f%02d_%s' % (fold, cell)


def parse_child(name):
    """{'fold': int, 'cell': str|None} of a child directory name; ValueError if it does not match CHILD_RE."""
    m = _CHILD.match(name)
    if not m or int(m.group(1)) >= N_FOLDS:
        raise ValueError('not a child name: %r' % (name,))
    return {'fold': int(m.group(1)), 'cell': m.group(2)}


def parse_run_name(name):
    """Parse a run name with exactly one of RUN_RE_MAIN / RUN_RE_DIV / RUN_RE_K1A.

    Returns {'kind': 'main'|'div'|'k1a', 'fold', 'arm', 'cfg', 'seed', 'cell', 'child', 'arm_kind'}.
    Raises ValueError if no regex or more than one matches, if the fold is >= 11, or if an MLP arm carries a 'c'
    config or a TCN arm an 'h' config."""
    hits = [(kind, m) for kind, m in ((k, r.match(name)) for k, r in _RES) if m]
    if len(hits) != 1:
        raise ValueError('run name %r matches %d run-name regexes' % (name, len(hits)))
    kind, m = hits[0]
    d = m.groupdict()
    arm, cfg = d['arm'], d['cfg']
    want = 'h' if ARM_KIND[arm] == 'MLP' else 'c'
    if cfg[0] != want:
        raise ValueError('run name %r: %s arm %s needs a %r config' % (name, ARM_KIND[arm], arm, want))
    fold = 0 if kind == 'k1a' else int(d['fold'])
    if fold >= N_FOLDS:
        raise ValueError('run name %r: fold %d >= %d' % (name, fold, N_FOLDS))
    seed = 1 if kind == 'div' else int(d.get('seed') or 0)
    cell = d.get('cell')
    return {'kind': kind, 'fold': fold, 'arm': arm, 'cfg': cfg, 'seed': seed, 'cell': cell,
            'child': child_name(fold, cell), 'arm_kind': ARM_KIND[arm]}


def run_name_main(fold, arm, cfg, seed):
    n = 'f%02d_%s_%s_s%d' % (int(fold), arm, cfg, int(seed))
    parse_run_name(n)
    return n


def run_name_div(fold, arm, cfg, cell):
    n = 'f%02d_%s_%s_%s_s1' % (int(fold), arm, cfg, cell)
    parse_run_name(n)
    return n


def run_name_k1a(arm):
    n = 'k1a_%s_%s_s0' % (arm, K1A_CFG[ARM_KIND[arm]])
    parse_run_name(n)
    return n


# ---------------------------------------------------------------- files
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def write_text_atomic(path, text, overwrite=False):
    """Write text to path via a temporary file in the same directory and os.replace; refuses an existing path
    unless overwrite (FileExistsError)."""
    path = os.path.abspath(path)
    if os.path.exists(path) and not overwrite:
        raise FileExistsError('%s exists (use --overwrite)' % path)
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + os.path.basename(path) + '.', suffix='.tmp', dir=d)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def write_json_atomic(path, obj, overwrite=False):
    """json.dumps(obj, sort_keys=True, indent=1) + newline, written atomically (write_text_atomic)."""
    return write_text_atomic(path, json.dumps(obj, sort_keys=True, indent=1) + '\n', overwrite=overwrite)


# ---------------------------------------------------------------- self-test
def selftest():
    out = []

    def ok(cond, what):
        if not cond:
            raise AssertionError('selftest FAIL: ' + what)
        out.append('PASS ' + what)

    good = {
        'f00_A_h256_d3_lr1e-3_s0': ('main', 0, 'A', 0, None, 'f00'),
        'f10_GB_c128_L4_lr3e-4_s2': ('main', 10, 'GB', 2, None, 'f10'),
        'f05_ASP_h512_d4_lr1e-3_s1': ('main', 5, 'ASP', 1, None, 'f05'),
        'f03_AS_h512_d3_lr1e-3_s0': ('main', 3, 'AS', 0, None, 'f03'),
        'f07_GS_c64_L4_lr1e-3_s0': ('main', 7, 'GS', 0, None, 'f07'),
        'f01_D_h256_d4_lr1e-3_s2': ('main', 1, 'D', 2, None, 'f01'),
        'f02_B_h512_d3_lr1e-3_k16V_s1': ('div', 2, 'B', 1, 'k16V', 'f02_k16V'),
        'f09_GB_c64_L4_lr3e-4_k8all_s1': ('div', 9, 'GB', 1, 'k8all', 'f09_k8all'),
        'f00_G_c128_L4_lr1e-3_k2V_s1': ('div', 0, 'G', 1, 'k2V', 'f00_k2V'),
        'k1a_GBdup_c64_L4_lr1e-3_s0': ('k1a', 0, 'GBdup', 0, None, 'f00'),
        'k1a_AS_h256_d3_lr1e-3_s0': ('k1a', 0, 'AS', 0, None, 'f00'),
    }
    for n, (kind, fold, arm, seed, cell, child) in good.items():
        p = parse_run_name(n)
        ok((p['kind'], p['fold'], p['arm'], p['seed'], p['cell'], p['child']) == (kind, fold, arm, seed, cell, child),
           'parse %s' % n)
    bad = [
        'f00_A_c64_L4_lr1e-3_s0',          # MLP arm with a TCN config
        'f00_G_h256_d3_lr1e-3_s0',         # TCN arm with an MLP config
        'f00_ASP_c64_L4_lr1e-3_s0',        # ASP is an MLP arm
        'f00_A_h256_d3_lr3e-4_s0',         # MLP lr 3e-4 not in the grid
        'f00_G_c64_L3_lr1e-3_s0',          # levels 3 not in the grid
        'f00_A_h128_d3_lr1e-3_s0',         # hidden 128 not in the grid
        'f00_A_h256_d3_lr1e-3_s3',         # seed 3
        'f11_A_h256_d3_lr1e-3_s0',         # fold 11
        'f0_A_h256_d3_lr1e-3_s0',          # one-digit fold
        'f00_GBdup_c64_L4_lr1e-3_s0',      # GBdup only in K1a
        'f00_D_h256_d3_lr1e-3_k2V_s1',     # D has no diversity cells
        'f00_A_h256_d3_lr1e-3_k2V_s0',     # diversity seed is 1
        'f00_A_h256_d3_lr1e-3_k16all_s1',  # k16all is the stage-2 run, not a cell
        'f00_A_h256_d3_lr1e-3_k2all_s1',   # no k2all cell
        'k1a_A_h512_d3_lr1e-3_s0',         # K1a uses the first grid config
        'k1a_G_c64_L4_lr1e-3_s1',          # K1a seed 0
        'k1a_ASP_h256_d3_lr1e-3_s0',       # ASP not in K1a
        'f00_A_h256_d3_lr1e-3_s0.json',    # trailing text
        ' f00_A_h256_d3_lr1e-3_s0',        # leading text
    ]
    for n in bad:
        try:
            parse_run_name(n)
        except ValueError:
            ok(True, 'reject %r' % n)
        else:
            ok(False, 'reject %r' % n)
    # every generated name parses back; names are unique across the three regexes
    names = set()
    for f in range(N_FOLDS):
        for arm in ARMS_TUNED + ARMS_EXPL:
            for cid, _ in grid_of(arm):
                for s in SEEDS:
                    names.add(run_name_main(f, arm, cid, s))
        for arm in DIV_ARMS:
            for cid, _ in grid_of(arm):
                for c in DIV_CELLS:
                    names.add(run_name_div(f, arm, cid, c))
    for arm in K1A_ARMS:
        names.add(run_name_k1a(arm))
    ok(len(names) == N_FOLDS * (9 * 4 * 3 + 4 * 4 * 6) + 9, 'generated names unique and parse (%d)' % len(names))
    ok(all(sum(bool(r.match(n)) for _, r in _RES) == 1 for n in names), 'each generated name matches one regex')
    # children
    for n, exp in (('f00', (0, None)), ('f10_k4all', (10, 'k4all')), ('f03_k16V', (3, 'k16V'))):
        ok((parse_child(n)['fold'], parse_child(n)['cell']) == exp and child_name(*exp) == n, 'child %s' % n)
    for n in ('f11', 'f00_k16all', 'f1', 'f00_k2v', 'f00_'):
        try:
            parse_child(n)
        except ValueError:
            ok(True, 'reject child %r' % n)
        else:
            ok(False, 'reject child %r' % n)
    # grids
    ok([c for c, _ in MLP_GRID] == ['h256_d3_lr1e-3', 'h256_d4_lr1e-3', 'h512_d3_lr1e-3', 'h512_d4_lr1e-3'],
       'MLP grid order')
    ok([c for c, _ in TCN_GRID] == ['c64_L4_lr1e-3', 'c64_L4_lr3e-4', 'c128_L4_lr1e-3', 'c128_L4_lr3e-4'],
       'TCN grid order')
    ok(set(ARM_TRAINER) == set(ARMS_TUNED + ARMS_EXPL) and not writes_extra_key('D') and writes_extra_key('GD')
       and not writes_extra_key('A'), 'ARM_TRAINER and extra keys')
    # families (decisions note (a))
    allc = [c for cs in FAMILIES.values() for c in cs]
    ok(sorted(allc) == sorted(CONTRAST_ORDER) and len(allc) == len(set(allc)), 'families partition P1-P2, S1-S10')
    ok({f: len(cs) for f, cs in FAMILIES.items()} == {'P': 2, 'S-stairs': 2, 'S-info': 4, 'S-shift': 4},
       'family sizes 2/2/4/4')
    ok(np.allclose(holm_levels(2), [97.5, 95.0]) and np.allclose(holm_levels(4), [98.75, 98.0 + 1 / 3, 97.5, 95.0])
       and np.allclose(holm_levels(1), [95.0]), 'Holm step levels')
    after = families_after_removal(K1B_REMOVED)
    ok(after == {'P': ('P2',), 'S-stairs': ('S2',), 'S-info': ('S4', 'S5', 'S6'), 'S-shift': ('S8', 'S10')},
       'families after a K1b kill')
    ok(np.allclose([holm_levels(len(v))[0] for v in after.values()], [95.0, 95.0, 98.0 + 1 / 3, 97.5]),
       'step-1 levels after a K1b kill')
    ok(set(LABELS) == set(CONTRAST_ORDER) | set(V) and LABELS['P1'] == 'pre-spec (primary), blind'
       and LABELS['P2'] == 'pre-spec (primary), analogue seen in A7'
       and LABELS['S1'] == 'pre-spec (secondary), blind' and LABELS['S10'] == 'pre-spec (secondary), analogue seen in A7'
       and LABELS['V3'] == 'pre-spec estimand (descriptive)', 'labels')
    ok(all(FAMILY_OF[v] == 'V' for v in V) and FAMILY_OF['S5'] == 'S-info' and FAMILY_OF['S9'] == 'S-shift',
       'FAMILY_OF')
    # seed draw (decisions note (b)): shape, range, and the variance identity on fixed values
    sd = seed_draws()
    ok(sd.shape == (N_BOOT, N_FOLDS, 2) and sd.min() == 0 and sd.max() == 2
       and np.array_equal(sd, np.random.default_rng(1).integers(0, 3, size=(10000, 11, 2))), 'seed draw array')
    v = np.array([0.3, 1.1, 2.9])
    means = np.array([(v[i] + v[j]) / 2 for i in range(3) for j in range(3)])
    ok(abs(means.var() - v.var(ddof=1) / 3) < 1e-12, 'variance of the mean of 2 draws = s^2/3')
    ok(subject_draws().shape == (N_BOOT, 22) and fold_draws().shape == (N_BOOT, N_FOLDS), 'subject and fold draws')
    # atomic writer refuses overwrite
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'x.json')
        write_json_atomic(p, {'b': 1, 'a': 2})
        ok(open(p).read() == '{\n "a": 2,\n "b": 1\n}\n', 'write_json_atomic format')
        try:
            write_json_atomic(p, {})
        except FileExistsError:
            ok(True, 'write_json_atomic refuses overwrite')
        else:
            ok(False, 'write_json_atomic refuses overwrite')
        write_json_atomic(p, {}, overwrite=True)
        ok(json.load(open(p)) == {} and len(sha256_file(p)) == 64, 'overwrite and sha256_file')
    return out


def main():
    ap = argparse.ArgumentParser(description='Shared names of the matched experiment (PRE_SPEC.md 16.1).')
    ap.add_argument('--selftest', action='store_true', help='check regexes, families, levels and the seed draw')
    a = ap.parse_args()
    if not a.selftest:
        ap.print_help()
        return 0
    lines = selftest()
    print('\n'.join(lines))
    print('selftest PASS (%d checks)' % len(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
