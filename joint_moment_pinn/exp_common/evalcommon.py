#!/usr/bin/env python3
"""Shared evaluation helpers of the three follow-up experiments (exp_lowdata, exp_physinputs,
exp_transfer; camargo/PRE_SPEC.md A11, dimitrov/PRE_SPEC.md D5).

The statistics reproduce the Step-21/24 formulas exactly:
  boot_rmse  = dimitrov/scripts/secondary_dim.bootstrap_rmse  (pooled RMSE, subject bootstrap)
  boot_ratio = camargo/scripts/evaluate.bootstrap_ratio       (paired RMSE ratio, subject bootstrap)
exp_common/test_evalcommon.py checks both against the originals on random data.

Everything read from run directories is treated as untrusted: json.load, np.load(allow_pickle=False).
"""
import json, math, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.normpath(os.path.join(HERE, '..'))
CAMARGO_SCRIPTS = os.path.join(PROJECT, 'camargo', 'scripts')
DIMITROV_SCRIPTS = os.path.join(PROJECT, 'dimitrov', 'scripts')
for p in (CAMARGO_SCRIPTS, DIMITROV_SCRIPTS):
    if p not in sys.path:
        sys.path.insert(0, p)

N_BOOT = 10000
SEED = 0
SPLITS = ('val', 'test_primary', 'test_secondary')
SPLIT_CODE = {'train': 0, 'val': 1, 'test_primary': 2, 'test_secondary': 3}
SPLIT_LABEL = {'val': 'validation', 'test_primary': 'ramps (test_primary)',
               'test_secondary': 'stairs (test_secondary)'}
SPLIT_SHORT = {'val': 'val', 'test_primary': 'ramps', 'test_secondary': 'stairs'}
DATASETS = {'camargo': {'dir': os.path.join(PROJECT, 'camargo_data', 'dataset_a7'), 'rate_hz': 200.0,
                        'name': 'Camargo 2021 (dataset_a7)', 'subject_prefix': 'AB'},
            'dimitrov': {'dir': os.path.join(PROJECT, 'dimitrov_data', 'dataset_final'), 'rate_hz': 100.0,
                         'name': 'Dimitrov 2023 (dataset_final)', 'subject_prefix': 'P'}}
RUN_RE = re.compile(r'^([A-Za-z]+)_(.+)_s(\d+)$')
FORBIDDEN = (r"equivalen", r"\bprespecified\b", r"\bpre specified\b", r"pre-?registered",
             r"\bable-bodied\b", r"\bpatients?\b")
ARM_NAME = {'A': 'A (MLP, no physics)', 'B': 'B (hard physics, wrench head)', 'D': 'D (MLP + physics inputs)',
            'E': 'E (kernel ridge)', 'G': 'G (TCN)', 'A@B': 'A@B (A with B\'s hparams)'}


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
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(jsonable(obj), fh, indent=1, sort_keys=False)
        fh.write('\n')
    os.replace(tmp, path)


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def subject_num(s):
    """'AB06' -> 6, 'P03' -> 3, int unchanged."""
    if isinstance(s, (int, np.integer)):
        return int(s)
    m = re.search(r'(\d+)', str(s))
    if not m:
        raise ValueError(f'no subject number in {s!r}')
    return int(m.group(1))


# ------------------------------------------------------------------------------------------ data
class Data:
    """Usable frames (valid, finite Y) of every split of a dataset directory, with the subject index of
    each frame.  `prefix` names subjects ('AB' -> AB06, 'P' -> P03)."""

    def __init__(self, ds_dir, prefix=None):
        self.dir = os.path.abspath(ds_dir)
        self.meta = read_json(os.path.join(self.dir, 'meta.json'))
        if self.meta.get('schema_version') != 'dataset_v1':
            raise ValueError(f'{self.dir}: schema_version {self.meta.get("schema_version")!r}')
        self.targets = list(self.meta['target_names'])
        self.labels = list(self.meta['labels'])
        self.feature_names = list(self.meta['feature_names'])
        Y = np.load(os.path.join(self.dir, 'Y.npy'), mmap_mode='r')
        with np.load(os.path.join(self.dir, 'frames.npz'), allow_pickle=False) as fr:
            valid = fr['valid'].astype(bool)
            self.stance_all = fr['stance'].astype(bool)
            subj = fr['subj'].astype(np.int64)
            split = fr['split'].astype(np.int64)
            label_id = fr['label_id'].astype(np.int64)
            self.trial_id_all = fr['trial_id'].astype(np.int64)
        n = Y.shape[0]
        if valid.shape != (n,) or Y.shape[1:] != (3,):
            raise ValueError(f'{self.dir}: frames.npz and Y.npy disagree ({valid.shape} vs {Y.shape})')
        self.n_frames = n
        finite = np.zeros(n, dtype=bool)
        step = 1 << 21
        for a in range(0, n, step):
            finite[a:a + step] = np.isfinite(Y[a:a + step]).all(axis=1)
        self.usable = valid & finite
        self.split_all = split
        self.subj_all = subj
        nums = sorted({subject_num(s) for s in self.meta['subjects']} | set(np.unique(subj[self.usable]).tolist()))
        if prefix is None:
            prefix = re.match(r'\D*', str(self.meta['subjects'][0])).group(0) or 'S'
        self.prefix = prefix
        self.subject_nums = nums
        self.subject_names = [f'{prefix}{k:02d}' for k in nums]
        self.n_subj = len(nums)
        lut = np.full(max(nums) + 1, -1, dtype=np.int64)
        for i, k in enumerate(nums):
            lut[k] = i
        self.lut = lut
        self.sp = {}
        lab_str = np.array(self.labels + [''])
        for sp, code in SPLIT_CODE.items():
            idx = np.flatnonzero(self.usable & (split == code))
            self.sp[sp] = dict(idx=idx, y=np.asarray(Y[idx], dtype=np.float64), si=lut[subj[idx]],
                               stance=self.stance_all[idx], label=lab_str[label_id[idx]], n=int(idx.size),
                               subjects=sorted({self.subject_names[i] for i in np.unique(lut[subj[idx]])}))
        self.train_subjects = self.sp['train']['subjects']

    def sse_of(self, sp, pred):
        """Per-subject squared-error sums (S, 3) and counts (S,) of a prediction of split sp."""
        y = self.sp[sp]['y']
        pred = np.asarray(pred, dtype=np.float64)
        if pred.shape != y.shape:
            raise ValueError(f'prediction shape {pred.shape} != {y.shape}')
        return subject_sse((pred - y) ** 2, self.sp[sp]['si'], self.n_subj)

    def e2_of(self, sp, pred):
        y = self.sp[sp]['y']
        pred = np.asarray(pred, dtype=np.float64)
        if pred.shape != y.shape:
            raise ValueError(f'prediction shape {pred.shape} != {y.shape}')
        return (pred - y) ** 2


def subject_sse(e2, si, n_subj):
    """Per-subject squared-error sums (S, 3) and counts (S,) from per-row squared errors (n, 3)."""
    e2 = np.asarray(e2, dtype=np.float64)
    sse = np.stack([np.bincount(si, weights=e2[:, j], minlength=n_subj) for j in range(e2.shape[1])], axis=1)
    N = np.bincount(si, minlength=n_subj).astype(np.float64)
    return sse, N


# ------------------------------------------------------------------------------------------ statistics
def pooled_rmse(sse, N):
    """sqrt(sum SSE / (3 sum n)) over all subjects and joints."""
    sse = np.asarray(sse, dtype=np.float64)
    n = float(np.asarray(N, dtype=np.float64).sum())
    return math.sqrt(sse.sum() / (sse.shape[-1] * n)) if n > 0 else _nan()


def per_joint_rmse(sse, N):
    sse = np.asarray(sse, dtype=np.float64).reshape(-1, np.asarray(sse).shape[-1])
    n = float(np.asarray(N, dtype=np.float64).sum())
    return [math.sqrt(sse[:, j].sum() / n) if n > 0 else _nan() for j in range(sse.shape[1])]


def boot_rmse(sse, N, n_boot=N_BOOT, seed=SEED):
    """Subject bootstrap of the pooled RMSE sqrt(sum_s SSE_s / (3 sum_s n_s)); sse (S, ..., 3), N (S, ...).
    Identical to dimitrov/scripts/secondary_dim.bootstrap_rmse."""
    sse = np.asarray(sse, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    e = sse.reshape(sse.shape[0], -1).sum(axis=1)
    n = N.reshape(N.shape[0], -1).sum(axis=1)
    present = n > 0
    e, n = e[present], n[present]
    k = int(present.sum())
    nj = sse.shape[-1]
    if k == 0:
        return dict(rmse=None, ci95=[None, None], n_subjects=0, n_frames=0)
    obs = math.sqrt(e.sum() / (nj * n.sum()))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    C = np.zeros((n_boot, k))
    np.add.at(C, (np.arange(n_boot)[:, None], draws), 1.0)
    b = np.sqrt((C @ e) / (nj * (C @ n)))
    return dict(rmse=obs, ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n_subjects=k,
                n_frames=int(n.sum()), per_subject_rmse=[float(math.sqrt(ei / (nj * ni))) for ei, ni in zip(e, n)])


def boot_ratio(sse1, sse2, N, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over subjects of sqrt(sum n_s MSE1_s / sum n_s MSE2_s) (and the unweighted
    subject-mean variant).  sse*: (S, ..., 3) per-subject squared-error sums of the two arms on the same
    frames; N: (S, ...) counts.  Identical to camargo/scripts/evaluate.bootstrap_ratio (which takes
    (S, 2, G, 3) and (S, 2, G); summing those over stance and group gives this)."""
    sse1 = np.asarray(sse1, dtype=np.float64)
    sse2 = np.asarray(sse2, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    nj = sse1.shape[-1]
    n_s = N.reshape(N.shape[0], -1).sum(axis=1)
    present = n_s > 0
    k = int(present.sum())
    res = dict(n_subjects=k, n_frames=int(n_s.sum()), n_boot=int(n_boot), seed=int(seed))
    if k == 0:
        return dict(res, ratio=_nan(), ci95=[_nan(), _nan()], ratio_unweighted=_nan(),
                    ci95_unweighted=[_nan(), _nan()], half_width=_nan(), half_width_unweighted=_nan())
    e1 = sse1.reshape(sse1.shape[0], -1).sum(axis=1)[present] / float(nj)
    e2 = sse2.reshape(sse2.shape[0], -1).sum(axis=1)[present] / float(nj)
    ns = n_s[present]
    m1, m2 = e1 / ns, e2 / ns
    with np.errstate(divide='ignore', invalid='ignore'):
        obs = math.sqrt(e1.sum() / e2.sum()) if e2.sum() > 0 else _nan()
        obs_u = math.sqrt(m1.mean() / m2.mean()) if m2.mean() > 0 else _nan()
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, k, size=(n_boot, k))
        C = np.zeros((n_boot, k))
        np.add.at(C, (np.arange(n_boot)[:, None], draws), 1.0)
        bw = np.sqrt((C @ e1) / (C @ e2))
        bu = np.sqrt((C @ m1) / (C @ m2))
    ci = [float(np.nanpercentile(bw, 2.5)), float(np.nanpercentile(bw, 97.5))] if np.isfinite(bw).any() \
        else [_nan(), _nan()]
    ciu = [float(np.nanpercentile(bu, 2.5)), float(np.nanpercentile(bu, 97.5))] if np.isfinite(bu).any() \
        else [_nan(), _nan()]
    return dict(res, ratio=obs, ci95=ci, ratio_unweighted=obs_u, ci95_unweighted=ciu,
                half_width=(ci[1] - ci[0]) / 2, half_width_unweighted=(ciu[1] - ciu[0]) / 2,
                per_subject_mse1=[float(x) for x in m1], per_subject_mse2=[float(x) for x in m2],
                per_subject_n=[int(x) for x in ns])


def boot_double_ratio(num1, den1, num2, den2, N, n_boot=N_BOOT, seed=SEED):
    """Ratio of two paired RMSE ratios with ONE shared paired subject resample:
        sqrt( (C num1 / C den1) / (C num2 / C den2) ),
    where C is the resample count matrix and num1, den1, num2, den2 are per-subject squared-error sums (S, ..., 3) of four
    predictions on the same frames (N (S, ...) counts, identical for the four).  Used for the low-data interaction
    I_k = (B/G at k) / (B/G at full) (exp_lowdata note 2026-11-01T23:56:42Z item 5) and for the transfer penalty ratio
    P_BG = (B_tr / B_same) / (G_tr / G_same) (exp_transfer note 2026-11-01T23:56:42Z item 2).  With den1 == den2 it equals
    boot_ratio(num1, num2) at the same seed (checked in test_evalcommon.py)."""
    arrs = [np.asarray(x, dtype=np.float64) for x in (num1, den1, num2, den2)]
    N = np.asarray(N, dtype=np.float64)
    nj = arrs[0].shape[-1]
    n_s = N.reshape(N.shape[0], -1).sum(axis=1)
    present = n_s > 0
    k = int(present.sum())
    res = dict(n_subjects=k, n_frames=int(n_s.sum()), n_boot=int(n_boot), seed=int(seed))
    if k == 0:
        return dict(res, ratio=_nan(), ci95=[_nan(), _nan()], half_width=_nan())
    e = [a.reshape(a.shape[0], -1).sum(axis=1)[present] / float(nj) for a in arrs]
    ns = n_s[present]
    with np.errstate(divide='ignore', invalid='ignore'):
        obs = math.sqrt((e[0].sum() / e[1].sum()) / (e[2].sum() / e[3].sum()))
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, k, size=(n_boot, k))
        C = np.zeros((n_boot, k))
        np.add.at(C, (np.arange(n_boot)[:, None], draws), 1.0)
        b = np.sqrt(((C @ e[0]) / (C @ e[1])) / ((C @ e[2]) / (C @ e[3])))
    ci = [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))] if np.isfinite(b).any() else [_nan(), _nan()]
    per_subject = [float(math.sqrt((e[0][i] / e[1][i]) / (e[2][i] / e[3][i]))) if e[1][i] > 0 and e[2][i] > 0 and e[3][i] > 0 else None
                   for i in range(k)]
    return dict(res, ratio=obs if math.isfinite(obs) else _nan(), ci95=ci, half_width=(ci[1] - ci[0]) / 2,
                per_subject_ratio=per_subject, per_subject_n=[int(x) for x in ns],
                component_ratios=dict(first=math.sqrt(e[0].sum() / e[1].sum()) if e[1].sum() > 0 else None,
                                      second=math.sqrt(e[2].sum() / e[3].sum()) if e[3].sum() > 0 else None))


TWO_SUBJECT_NOTE = ('two subjects: the percentile interval is the range of the two subjects; per-subject values are printed '
                    'and no CI reading is made')


def two_subject_rule(r, max_subjects=2):
    """Apply the two-subject rule (exp_lowdata note item 4, exp_transfer note item 5) to a boot_rmse / boot_ratio /
    boot_double_ratio result in place: with at most `max_subjects` subjects the CI is not read, per-subject values are
    provided and the reading is replaced.  Returns r.  Every statistic of the three experiments passes through here."""
    if not isinstance(r, dict) or 'n_subjects' not in r or 'ci95' not in r:
        return r
    k = r.get('n_subjects') or 0
    if k > max_subjects:
        r.setdefault('ci_read', True)
        return r
    r['ci_read'] = False
    r['two_subject_note'] = TWO_SUBJECT_NOTE
    if 'per_subject_mse1' in r and 'per_subject_mse2' in r and 'per_subject_ratio' not in r:
        r['per_subject_ratio'] = [float(math.sqrt(a / b)) if b > 0 else None for a, b in zip(r['per_subject_mse1'], r['per_subject_mse2'])]
    if 'reading' in r:
        r['reading'] = f'not read ({k} subjects; per-subject values printed, no CI reading)'
        if 'reading_qualified' in r:
            r['reading_qualified'] = r['reading']
    return r


def annotate_two_subject(obj, max_subjects=2):
    """Recursively apply two_subject_rule to every statistic dict inside obj (lists and dicts)."""
    if isinstance(obj, dict):
        if 'n_subjects' in obj and 'ci95' in obj:
            two_subject_rule(obj, max_subjects)
        for v in obj.values():
            annotate_two_subject(v, max_subjects)
    elif isinstance(obj, list):
        for v in obj:
            annotate_two_subject(v, max_subjects)
    return obj


def ci_position(ci):
    """'below', 'covers' or 'above' 1, or None when the CI is not finite."""
    if ci is None or not (isfin(ci[0]) and isfin(ci[1])):
        return None
    lo, hi = float(ci[0]), float(ci[1])
    if hi < 1.0:
        return 'below'
    if lo > 1.0:
        return 'above'
    return 'covers'


def reading(ratio, ci, who, ref):
    """Neutral wording of a ratio who/ref by its 95 % CI against 1 (no margin; A11/D5 reading rule)."""
    if not (isfin(ratio) and ci is not None and isfin(ci[0]) and isfin(ci[1])):
        return 'not available'
    lo, hi = float(ci[0]), float(ci[1])
    if lo <= 1.0 <= hi:
        return f'no detectable difference between {who} and {ref} (95 % CI includes 1)'
    if lo > 1.0:
        return f'{who} higher RMSE than {ref} (95 % CI above 1)'
    return f'{who} lower RMSE than {ref} (95 % CI below 1)'


def reading_penalty_ratio(ratio, ci, who='B', ref='G'):
    """Wording of a transfer penalty ratio P = (who_tr / who_same) / (ref_tr / ref_same) by its CI against 1."""
    if not (isfin(ratio) and ci is not None and isfin(ci[0]) and isfin(ci[1])):
        return 'not available'
    lo, hi = float(ci[0]), float(ci[1])
    if lo <= 1.0 <= hi:
        return f'no detectable difference between the transfer penalties of {who} and {ref} (95 % CI includes 1)'
    if hi < 1.0:
        return f'{who} loses less than {ref} in transfer (penalty ratio 95 % CI below 1)'
    return f'{who} loses more than {ref} in transfer (penalty ratio 95 % CI above 1)'


def reading_interaction(ratio, ci, pair='B/G', k=None, full=None):
    """Wording of I_k = (pair at k) / (pair at full) by its CI against 1."""
    if not (isfin(ratio) and ci is not None and isfin(ci[0]) and isfin(ci[1])):
        return 'not available'
    lo, hi = float(ci[0]), float(ci[1])
    where = f'at {k} than at {full} training subjects' if k is not None else 'at the smaller size'
    if lo <= 1.0 <= hi:
        return f'no detectable change of {pair} {where} (95 % CI includes 1)'
    if hi < 1.0:
        return f'{pair} lower {where} (95 % CI below 1)'
    return f'{pair} higher {where} (95 % CI above 1)'


def fmt_ratio(r):
    if r is None or not isfin(r.get('ratio')):
        return 'n/a'
    return f"{r['ratio']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"


def fmt_rmse(r):
    if r is None or not isfin(r.get('rmse')):
        return 'n/a'
    return f"{r['rmse']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"


# ------------------------------------------------------------------------------------------ runs
def parse_run_name(name):
    m = RUN_RE.match(name)
    if not m:
        raise ValueError(f'run name {name!r} does not match <model>_<config_id>_s<seed>')
    return m.group(1), m.group(2), int(m.group(3))


def run_done(run_dir):
    """A run counts as finished only when done.txt, metrics.json and the six idx/pred files of all splits are present
    (a partly fetched run must not pass the plan guards and then be dropped silently by the loaders)."""
    need = ['done.txt', 'metrics.json'] + [f'{k}_{sp}.npy' for sp in SPLITS for k in ('idx', 'pred')]
    return all(os.path.exists(os.path.join(run_dir, f)) for f in need)


def load_pred(run_dir, sp, data=None):
    """pred_<sp>.npy as float64 (n, 3); with `data`, idx_<sp>.npy must equal the usable rows of sp."""
    pred = np.load(os.path.join(run_dir, f'pred_{sp}.npy'), allow_pickle=False)
    if pred.ndim != 2 or pred.shape[1] != 3:
        raise ValueError(f'{run_dir}: pred_{sp}.npy has shape {pred.shape}')
    if data is not None:
        idx = np.load(os.path.join(run_dir, f'idx_{sp}.npy'), allow_pickle=False)
        if idx.shape != data.sp[sp]['idx'].shape or not np.array_equal(idx.astype(np.int64), data.sp[sp]['idx']):
            raise ValueError(f'{run_dir}: idx_{sp}.npy differs from the usable rows of {sp} of {data.dir}')
        if pred.shape[0] != idx.size:
            raise ValueError(f'{run_dir}: pred_{sp}.npy has {pred.shape[0]} rows, idx {idx.size}')
    return pred.astype(np.float64)


def run_info(run_dir):
    """config.json + metrics.json fields used in the reports (treated as untrusted data)."""
    cfg = read_json(os.path.join(run_dir, 'config.json'))
    met = read_json(os.path.join(run_dir, 'metrics.json'))
    keep = {k: met.get(k) for k in ('best_epoch', 'train_seconds', 'total_seconds', 'n_params', 'n_train_frames',
                                    'stop_reason', 'epochs_run', 'fingerprint', 'extra_inputs', 'n_extra_cols',
                                    'device', 'selection_metric')}
    keep['hparams'] = cfg.get('hparams')
    keep['model'] = cfg.get('model')
    keep['config_id'] = cfg.get('config_id')
    keep['seed'] = cfg.get('seed')
    keep['dataset'] = cfg.get('dataset')
    return keep


def seed_average_e2(run_dirs, sp, data):
    """Seed-averaged per-row squared errors (n, 3) of the runs (the A7/Step-24 aggregation: the squared
    errors of the seeds are averaged, then summed per subject)."""
    acc = None
    for rd in run_dirs:
        e2 = data.e2_of(sp, load_pred(rd, sp, data))
        acc = e2 if acc is None else acc + e2
    return acc / float(len(run_dirs))


def label_mask(data, sp, labels):
    return np.isin(data.sp[sp]['label'], list(labels))


# ------------------------------------------------------------------------------------------ wording
def forbidden_hits(text):
    hits = []
    for pat in FORBIDDEN:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            line = text.count('\n', 0, m.start()) + 1
            hits.append((pat, line, text[max(0, m.start() - 30):m.end() + 30].replace('\n', ' ')))
    return hits


def check_wording(path):
    with open(path) as fh:
        hits = forbidden_hits(fh.read())
    if hits:
        raise SystemExit('forbidden wording in ' + path + ':\n' + '\n'.join(f'  line {l}: {p!r}: ...{c}...' for p, l, c in hits))
    return True
