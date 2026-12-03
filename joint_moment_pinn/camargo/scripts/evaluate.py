#!/usr/bin/env python3
"""Evaluation of all runs (PRE_SPEC.md gates K2-K4, Amendment A1 items 8-9).

    python -I evaluate.py --results RESULTS_DIR --dataset DS --out OUT
                          [--select-stage1 [--allow-partial] | --selection FILE]
                          [--n-boot 1000] [--seed 0] [--configs DIR_OR_JSON ...]

RESULTS_DIR/<run_name>/ in the run output format (config.json, metrics.json, pred_<split>.npy,
idx_<split>.npy for val, test_primary, test_secondary, done.txt).  Every RMSE is recomputed from
pred_*.npy and idx_*.npy against DS/Y.npy over valid frames with finite Y; metrics.json is used only
for selection (selection_metric) and is compared with the recomputed values (differences above
1e-4 N m/kg are warnings).  A run counts only when done.txt exists and its idx files list exactly the
usable frames of each split (valid, finite Y, split code) and its predictions are finite; all other
run directories are listed with the reason, and --configs lists configured runs without a result.

Selection (validation only; PRE_SPEC.md Amendment A3 item 1): per model the stage-1 grid config
(make_configs.model_grid) whose seed-0 run has the lowest selection_metric (val pooled RMSE over all
frames; recomputed value when metrics.json lacks it; ties by config_id); all finished seeds of that
config are used, with per-cell (subject x stance x condition) squared errors averaged over seeds
before any RMSE or ratio.  Amendment A3 replaced the base text's 3 seeds per configuration by seed 0
for the whole grid and seeds 1 and 2 for the selected configurations only (stage 2).  The secondary
subject split of the base text (5-fold leave-subjects-out) is deferred by A3 item 2: not evaluated.
--select-stage1 is the blind stage-1 mode: it refuses to run unless every model has a finished seed-0
run for every config of its stage-1 grid (--allow-partial overrides, and the summary says so), writes
OUT/selection.json, and writes validation results only: no test-condition RMSE, ratio or gate verdict
is printed or written (summary.md, runs.csv and gates.json hold validation numbers only).
--selection FILE ({model: config_id}, as written by --select-stage1) is checked against the
validation rule: any disagreement, or a stored model the rule cannot select, stops with exit 2.

Gates (PRE_SPEC lines 30-41, Amendment A3 items 3-5).  K2: best data-only model of DATA_ONLY_POOL
(A, E, F, G; lowest val pooled RMSE): RMSE on the validation subjects' (AB10, AB15, AB20, AB27)
test_primary frames / RMSE on their val frames (pass if >= 1.15); also with all subjects'
test_primary frames in the numerator.
K3: B versus that model on test_primary.  K4: B versus model A at B's selected config_id (the
physics-off network with identical architecture and inputs; aggregate 'A@B'); B versus A at A's own
selected config is reported alongside.  Statistic: ratio of pooled RMSE, sqrt(sum_s n_s MSE1_s /
sum_s n_s MSE2_s) (frame-weighted), with a paired bootstrap over the subjects present in the test
set (n-boot resamples with replacement, seed --seed, the same subject sample for both models), 95 %
percentile CI; also the unweighted subject-mean variant sqrt(mean_s MSE1_s / mean_s MSE2_s).
Pass (PRE_SPEC K3 line 36; K4 'by the same margin'): ratio <= 0.90 and the 95 % CI excludes 1.0
(CI upper bound < 1.0).  Otherwise: 'no detectable advantage' if the CI includes 1.0; 'improvement
smaller than the pre-specified margin' if the CI lies below 1.0 but the ratio is above 0.90; 'B
worse than ...' if the CI lies above 1.0.  The stricter reading 'CI upper bound < 0.90' is reported
alongside (pass_strict), and so is B versus the best per-frame data-only model (A, E, F; G is the
only windowed model, A1 item 1).  Minimum detectable ratio = half-width of the CI, (U - L) / 2.

Outputs: OUT/summary.md, OUT/runs.csv, OUT/gates.json (and OUT/selection.json with --select-stage1).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

import make_configs as MC  # noqa: E402
import splits as S  # noqa: E402

MODELS = ("A", "B", "C", "D", "E", "F", "G", "H", "oracle")
DATA_ONLY = ("A", "E", "F", "G")
# Comparator pool of K2 and K3 ("the best data-only model"): A, E, F and G (PRE_SPEC.md Amendment A3
# item 3).  G is the only windowed model (A1 item 1); B versus the best per-frame data-only model
# (A, E, F) is reported alongside (not a gate).
DATA_ONLY_POOL = DATA_ONLY
PER_FRAME_POOL = ("A", "E", "F")
K4_REF = "A@B"   # aggregate of model A at B's selected config_id (K4: identical architecture, inputs)
MODEL_DESC = {"A": "physics-off MLP", "B": "hard-ID PINN", "C": "soft PINN",
              "D": "physics-features MLP", "E": "kernel ridge", "F": "gradient boosting",
              "G": "TCN (centred 201-frame window)", "H": "kernel ridge -> wrench -> physics layer",
              "oracle": "physics layer with the measured wrench",
              K4_REF: "physics-off MLP at B's selected configuration (K4 reference)"}
STAGE1_IDS = {m: [cid for cid, _ in MC.model_grid(m)] for m in MODELS}
STAGE1_GRID = {m: len(v) for m, v in STAGE1_IDS.items()}
SPLITS = ("val", "test_primary", "test_secondary")
SPLIT_CODE = {"val": S.SPLIT_VAL, "test_primary": S.SPLIT_TEST_PRIMARY,
              "test_secondary": S.SPLIT_TEST_SECONDARY}
SUBSETS = ("all", "stance", "swing")
SUBSET_ST = {"all": [0, 1], "stance": [1], "swing": [0]}   # stance index 0 = swing, 1 = stance
JOINT_SHORT = {"hip_flexion_r": "hip", "knee_angle_r": "knee", "ankle_angle_r": "ankle"}
K2_THRESHOLD = 1.15
MARGIN = 0.90
PASS_RULE = "ratio <= 0.90 and the 95 % CI excludes 1.0 (upper bound < 1.0)"
STRICT_RULE = "95 % CI upper bound < 0.90"
METRIC_TOL = 1e-4
# Every G run of stages 1 and 2 uses the 'gemm' convolution implementation (PRE_SPEC.md Amendment A6
# item 5): a G run whose metrics.json records another tcn_conv_impl is unusable.  --tcn-impl any lifts
# this (synthetic-data tests only).
TCN_IMPL_REQUIRED = "gemm"
ORACLE_TOL = 1e-5
RUN_RE = re.compile(r"^(A|B|C|D|E|F|G|H|oracle)_(.+)_s(\d+)$")
FORBIDDEN = (r"equivalen", r"\bprespecified\b", r"\bpre specified\b", r"pre-?registered",
             r"\bable-bodied\b", r"\bpatients?\b")
# condition cells of the per-split tables: (name, mode code, condition value or None, labels or None);
# split version 1 (A1 item 8) below; split version 2 (Amendment A7 item 2) comes from splits_a7
_GROUPS_V1 = {
    "val": (("treadmill", 0, None, None), ("level ground", 1, None, None),
            ("ramp 5.2-12.4 deg", 2, None, None), ("stair 4-6 in", 3, None, None)),
    "test_primary": (("ramp 18 deg ascent", 2, None, ("rampascent",)),
                     ("ramp 18 deg descent", 2, None, ("rampdescent",)),
                     ("stair 7 in ascent", 3, None, ("stairascent",)),
                     ("stair 7 in descent", 3, None, ("stairdescent",))),
    "test_secondary": (("ramp 18 deg ascent transitions", 2, None,
                        ("walk-rampascent", "rampascent-walk")),
                       ("ramp 18 deg descent transitions", 2, None,
                        ("walk-rampdescent", "rampdescent-walk")),
                       ("stair 7 in ascent transitions", 3, None,
                        ("walk-stairascent", "stairascent-walk")),
                       ("stair 7 in descent transitions", 3, None,
                        ("walk-stairdescent", "stairdescent-walk"))),
}


def split_version(meta):
    """The split_definition version of a dataset build: '1' (A1 item 8) or '2' (Amendment A7)."""
    v = str((meta.get("split_definition") or {}).get("version", "1"))
    if v not in ("1", "2"):
        raise ValueError(f"unknown split_definition version {v!r}")
    return v


def groups_for(meta):
    """The condition cells of the tables per split for the dataset's split version."""
    if split_version(meta) == "1":
        return _GROUPS_V1
    import splits_a7
    return {sp: tuple((n, m, c, None if labs is None else tuple(labs)) for n, m, c, labs in cells)
            for sp, cells in splits_a7.condition_groups().items()}


def _nan():
    return float("nan")


def _isfin(x):
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def _f(x, nd=4):
    return f"{float(x):.{nd}f}" if _isfin(x) else "n/a"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_jsonable(v) for v in o.tolist()]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    return o


# --------------------------------------------------------------------------------------------
# dataset
class Data:
    """Usable frames (valid, finite Y) of each split, grouped into cells subject x stance x group."""

    def __init__(self, ds):
        self.ds = os.path.abspath(ds)
        with open(os.path.join(self.ds, "meta.json")) as fh:
            self.meta = json.load(fh)
        if self.meta.get("schema_version") != "dataset_v1":
            raise ValueError(f"{self.ds}: schema_version {self.meta.get('schema_version')!r}")
        self.targets = list(self.meta["target_names"])
        self.labels = list(self.meta["labels"])
        Y = np.load(os.path.join(self.ds, "Y.npy"), mmap_mode="r")
        with np.load(os.path.join(self.ds, "frames.npz"), allow_pickle=False) as fr:
            valid = fr["valid"].astype(bool)
            stance = fr["stance"].astype(bool)
            subj = fr["subj"].astype(np.int64)
            mode = fr["mode"].astype(np.int64)
            label_id = fr["label_id"].astype(np.int64)
            split = fr["split"].astype(np.int64)
            cond = fr["cond"].astype(np.float64)
        n = Y.shape[0]
        if valid.shape != (n,) or Y.shape[1:] != (3,):
            raise ValueError(f"{self.ds}: frames.npz and Y.npy disagree ({valid.shape} vs {Y.shape})")
        self.n_frames = n
        finite = np.zeros(n, dtype=bool)
        step = 1 << 21
        for a in range(0, n, step):
            finite[a:a + step] = np.isfinite(Y[a:a + step]).all(axis=1)
        usable = valid & finite
        self.subject_nums = sorted({S.subject_num(s) for s in self.meta["subjects"]} |
                                   set(np.unique(subj[usable]).tolist()))
        self.subject_names = [f"AB{k:02d}" for k in self.subject_nums]
        self.n_subj = len(self.subject_nums)
        lut = np.full(max(self.subject_nums) + 1, -1, dtype=np.int64)
        for i, k in enumerate(self.subject_nums):
            lut[k] = i
        lab_str = np.array(self.labels + [""])           # label_id -1 -> ''
        self.split_version = split_version(self.meta)
        groups = groups_for(self.meta)
        self.sp = {}
        for sp, code in SPLIT_CODE.items():
            idx = np.flatnonzero(usable & (split == code))
            y = np.asarray(Y[idx], dtype=np.float64)
            si = lut[subj[idx]]
            st = stance[idx].astype(np.int64)
            md = mode[idx]
            cd = cond[idx]
            lab = lab_str[label_id[idx]]
            gnames = []
            g = np.full(idx.size, -1, dtype=np.int64)
            for gi, (name, mcode, cv, labs) in enumerate(groups[sp]):
                m = md == mcode
                if cv is not None:
                    m &= np.abs(cd - cv) <= S.COND_TOL
                if labs is not None:
                    m &= np.isin(lab, labs)
                g[m & (g < 0)] = gi
                gnames.append(name)
            if (g < 0).any():
                g[g < 0] = len(gnames)
                gnames.append("other")
            ng = len(gnames)
            cell = (si * 2 + st) * ng + g
            nc = self.n_subj * 2 * ng
            N = np.bincount(cell, minlength=nc).reshape(self.n_subj, 2, ng).astype(np.float64)
            SY2 = np.stack([np.bincount(cell, weights=y[:, j] ** 2, minlength=nc)
                            for j in range(3)], axis=1).reshape(self.n_subj, 2, ng, 3)
            self.sp[sp] = dict(idx=idx, y=y, cell=cell, N=N, SY2=SY2, groups=gnames, n=idx.size)
        self.val_subj_mask = np.array([k in S.VAL_SUBJECTS for k in self.subject_nums])

    def sse(self, sp, pred):
        d = self.sp[sp]
        e2 = (np.asarray(pred, dtype=np.float64) - d["y"]) ** 2
        nc = d["N"].size
        out = np.stack([np.bincount(d["cell"], weights=e2[:, j], minlength=nc) for j in range(3)],
                       axis=1)
        return out.reshape(d["N"].shape + (3,))


def _reduce(arr, subset="all", subj=None, groups=None):
    a = arr[:, SUBSET_ST[subset]]
    if subj is not None:
        a = a[np.asarray(subj, dtype=bool)]
    if groups is not None:
        a = a[:, :, np.asarray(groups)]
    return a.sum(axis=(0, 1, 2))


def rmse(sse, N, subset="all", subj=None, groups=None, joint=None):
    n = float(_reduce(N, subset, subj, groups))
    if n <= 0:
        return _nan()
    s = _reduce(sse, subset, subj, groups)
    return math.sqrt(float(s.sum()) / (3 * n)) if joint is None else math.sqrt(float(s[joint]) / n)


def nrmse(sse, SY2, subset="all", subj=None, groups=None, joint=None):
    s = _reduce(sse, subset, subj, groups)
    y = _reduce(SY2, subset, subj, groups)
    num, den = (float(s.sum()), float(y.sum())) if joint is None else (float(s[joint]), float(y[joint]))
    return math.sqrt(num / den) if den > 0 else _nan()


def bootstrap_ratio(sse1, sse2, N, n_boot, seed):
    """Paired bootstrap over subjects of sqrt(sum n_s MSE1_s / sum n_s MSE2_s) (and the unweighted
    subject-mean variant).  sse*: (S, 2, G, 3) seed-averaged squared-error sums; N: (S, 2, G)."""
    n_s = N.sum(axis=(1, 2))
    present = n_s > 0
    k = int(present.sum())
    res = dict(n_subjects=k, n_frames=int(n_s.sum()), n_boot=int(n_boot), seed=int(seed))
    if k == 0:
        return dict(res, ratio=_nan(), ci95=[_nan(), _nan()], ratio_unweighted=_nan(),
                    ci95_unweighted=[_nan(), _nan()], half_width=_nan(), half_width_unweighted=_nan())
    e1 = sse1.sum(axis=(1, 2, 3))[present] / 3.0           # = n_s * MSE1_s
    e2 = sse2.sum(axis=(1, 2, 3))[present] / 3.0
    ns = n_s[present]
    m1, m2 = e1 / ns, e2 / ns
    with np.errstate(divide="ignore", invalid="ignore"):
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


def verdict(ratio, ci, who="B", ref="the comparator"):
    """(pass?, text) for a ratio of RMSE (who / ref), PRE_SPEC K3 (line 36; K4 line 38 'by the same
    margin'): pass iff ratio <= 0.90 and the 95 % CI excludes 1.0 (its upper bound is below 1.0)."""
    lo, hi = ci
    if not (_isfin(ratio) and _isfin(lo) and _isfin(hi)):
        return None, "not available"
    span = f"{who}/{ref} ratio {ratio:.3f}, 95 % CI [{lo:.3f}, {hi:.3f}]"
    if lo <= 1.0 <= hi:
        return False, f"no detectable advantage ({span} includes 1.0)"
    if lo > 1.0:
        return False, f"fail: {who} worse than {ref} ({span} lies above 1.0)"
    if ratio >= 1.0:
        return False, (f"fail: the CI lies below 1.0 but the observed ratio does not ({span}); "
                       "inconsistent bootstrap")
    if ratio <= MARGIN:
        tail = (f"the CI upper bound is also below {MARGIN:.2f} (stricter reading met)" if hi < MARGIN
                else f"the CI upper bound {hi:.3f} is not below {MARGIN:.2f} (stricter reading not met)")
        return True, f"pass: ratio <= {MARGIN:.2f} and the CI excludes 1.0 ({span}); {tail}"
    return False, (f"improvement smaller than the pre-specified margin ({span} excludes 1.0, but the "
                   f"ratio is above {MARGIN:.2f})")


def strict_reading(ratio, ci):
    """Stricter secondary reading of a gate: the whole 95 % CI below the margin (U < 0.90)."""
    lo, hi = ci
    if not (_isfin(ratio) and _isfin(lo) and _isfin(hi)):
        return None
    return bool(hi < MARGIN)


def reading(ratio, ci, who, ref):
    """Neutral description of a ratio that is not a gate (no pass/fail)."""
    lo, hi = ci
    if not (_isfin(ratio) and _isfin(lo) and _isfin(hi)):
        return "not available"
    if lo <= 1.0 <= hi:
        return f"no detectable advantage of {who} over {ref} (95 % CI includes 1.0)"
    if lo > 1.0:
        return f"{who} higher than {ref} (95 % CI above 1.0)"
    if hi < MARGIN:
        return f"{who} lower than {ref}; 95 % CI upper bound below {MARGIN:.2f}"
    return f"{who} lower than {ref}; 95 % CI below 1.0 but not below {MARGIN:.2f}"


# --------------------------------------------------------------------------------------------
# runs
def _flatten(d, prefix=()):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, prefix + (str(k).lower(),)))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix] = float(d)
    return out


_EXCLUDE_TOKENS = {"nrmse", "normalised", "normalized", "n", "count", "counts", "frames", "n_frames",
                   "mse", "mae", "r2", "bias", "std"}


def reported_value(flat, sp, subset, joint):
    """The single metrics.json number for (split, subset, joint or 'pooled'), or None."""
    aliases = ("pooled",) if joint == "pooled" else (joint, JOINT_SHORT.get(joint, joint))
    hits = []
    for path, v in flat.items():
        if not any(c == sp or c.startswith(sp + "_") for c in path):
            continue
        toks = set(path)
        for c in path:
            toks.update(c.split("_"))
        if subset not in toks or not any(a in toks for a in aliases):
            continue
        if toks & _EXCLUDE_TOKENS:
            continue
        hits.append(v)
    return hits[0] if len(hits) == 1 else None


class Run:
    def __init__(self, path):
        self.dir = path
        self.name = os.path.basename(path.rstrip("/"))
        self.status = "ok"
        self.problems = []
        self.warnings = []
        self.config = None
        self.metrics = None
        self.sse = {}
        self.val_pooled = _nan()
        self.reported_sel = None
        self.n_compared = 0
        self.max_diff = 0.0
        m = RUN_RE.match(self.name)
        self.model, self.config_id, self.seed = (m.group(1), m.group(2), int(m.group(3))) if m else \
            (None, None, None)

    @property
    def ok(self):
        return self.status == "ok"

    def row(self, data):
        r = dict(run_name=self.name, model=self.model, config_id=self.config_id, seed=self.seed,
                 status=self.status, problems="; ".join(self.problems))
        met = self.metrics or {}
        r["reported_selection_metric"] = self.reported_sel
        for sp in SPLITS:
            for sub in SUBSETS:
                r[f"{sp}_{sub}_pooled"] = rmse(self.sse[sp], data.sp[sp]["N"], sub) if self.ok else None
            for j, t in enumerate(data.targets):
                r[f"{sp}_all_{JOINT_SHORT[t]}"] = (rmse(self.sse[sp], data.sp[sp]["N"], "all", joint=j)
                                                   if self.ok else None)
        r["metrics_compared"] = self.n_compared
        r["metrics_max_abs_diff"] = self.max_diff if self.n_compared else None
        for k in ("best_epoch", "train_seconds", "n_params", "device", "n_train_frames"):
            r[k] = met.get(k)
        r["warnings"] = "; ".join(self.warnings)
        return r


def load_run(path, data, blind=False):
    """blind: metrics.json differences on the test splits are reported without numbers."""
    r = Run(path)
    cfg_path = os.path.join(path, "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path) as fh:
                r.config = json.load(fh)
        except (OSError, ValueError) as e:
            r.warnings.append(f"config.json unreadable ({e})")
    if r.config:
        for key, attr in (("model", "model"), ("config_id", "config_id"), ("seed", "seed")):
            v = r.config.get(key)
            if v is None:
                continue
            v = int(v) if key == "seed" else str(v)
            if getattr(r, attr) is not None and getattr(r, attr) != v:
                r.warnings.append(f"config.json {key} {v!r} differs from the directory name "
                                  f"({getattr(r, attr)!r}); config.json used")
            setattr(r, attr, v)
    if r.model not in MODELS or r.config_id is None or r.seed is None:
        r.status = "unrecognised"
        r.problems.append("model/config_id/seed not recognised from config.json or the directory name")
        return r
    met_path = os.path.join(path, "metrics.json")
    if os.path.exists(met_path):
        try:
            with open(met_path) as fh:
                r.metrics = json.load(fh)
        except (OSError, ValueError) as e:
            r.warnings.append(f"metrics.json unreadable ({e})")
    if isinstance(r.metrics, dict) and _isfin(r.metrics.get("selection_metric")):
        r.reported_sel = float(r.metrics["selection_metric"])
    if not os.path.exists(os.path.join(path, "done.txt")):
        r.status = "unfinished"
        r.problems.append("no done.txt")
        return r
    # the run must have been trained on this dataset build (PRE_SPEC.md Amendment A9 item 6)
    stamp = data.meta.get("created")
    rec = r.config.get("dataset_created") if isinstance(r.config, dict) else None
    if rec is not None and stamp is not None and str(rec) != str(stamp):
        r.status = "wrong_dataset"
        r.problems.append(f"config.json records dataset_created {rec!r}; this evaluation's dataset was "
                          f"created {stamp!r}")
        return r
    if rec is None and data.split_version == "2":
        r.status = "wrong_dataset"
        r.problems.append("config.json records no dataset_created; every run of the second experiment "
                          "must record the build stamp of its dataset (PRE_SPEC.md Amendment A9 item 6)")
        return r
    if r.model == "G" and TCN_IMPL_REQUIRED is not None:
        impl = r.metrics.get("tcn_conv_impl") if isinstance(r.metrics, dict) else None
        if impl is None and isinstance(r.config, dict):
            impl = r.config.get("tcn_conv_impl")
        if impl != TCN_IMPL_REQUIRED:
            r.status = "wrong_impl"
            r.problems.append(f"G run recorded with tcn_conv_impl {impl!r}; every G run of stages 1 and 2 "
                              f"uses {TCN_IMPL_REQUIRED!r} (PRE_SPEC.md Amendment A6 item 5)")
            return r
    if r.metrics is None and not os.path.exists(met_path):
        r.warnings.append("no metrics.json")
    for sp in SPLITS:
        pf, xf = os.path.join(path, f"pred_{sp}.npy"), os.path.join(path, f"idx_{sp}.npy")
        if not (os.path.exists(pf) and os.path.exists(xf)):
            r.status = "broken"
            r.problems.append(f"missing pred_{sp}.npy or idx_{sp}.npy")
            continue
        try:
            pred = np.load(pf, allow_pickle=False)
            idx = np.load(xf, allow_pickle=False)
        except Exception as e:  # noqa: BLE001
            r.status = "broken"
            r.problems.append(f"cannot load {sp} files ({e!r})")
            continue
        want = data.sp[sp]["idx"]
        if idx.ndim != 1 or idx.dtype.kind not in "iu":
            r.status = "broken"
            r.problems.append(f"idx_{sp} has shape {idx.shape} dtype {idx.dtype}")
            continue
        if pred.shape != (idx.size, 3):
            r.status = "broken"
            r.problems.append(f"pred_{sp} shape {pred.shape} does not match idx ({idx.size}, 3)")
            continue
        if not np.array_equal(idx, want):
            r.status = "misaligned"
            r.problems.append(f"idx_{sp} ({idx.size} rows) differs from the {want.size} usable "
                              f"{sp} frames of the dataset")
            continue
        if not np.isfinite(pred).all():
            r.status = "nonfinite"
            r.problems.append(f"pred_{sp} has {int((~np.isfinite(pred)).sum())} non-finite values")
            continue
        r.sse[sp] = data.sse(sp, pred)
    if not r.ok:
        r.sse = {}
        return r
    r.val_pooled = rmse(r.sse["val"], data.sp["val"]["N"])
    if isinstance(r.metrics, dict):
        if _isfin(r.reported_sel):
            if _isfin(r.val_pooled) and abs(r.reported_sel - r.val_pooled) > METRIC_TOL:
                r.warnings.append(f"selection_metric {r.reported_sel:.6f} differs from the recomputed val "
                                  f"pooled RMSE {r.val_pooled:.6f}")
        else:
            r.warnings.append("metrics.json has no finite selection_metric (recomputed value used)")
        flat = _flatten(r.metrics)
        for sp in SPLITS:
            for sub in SUBSETS:
                for j, t in enumerate(data.targets + ["pooled"]):
                    rep = reported_value(flat, sp, sub, t)
                    if rep is None:
                        continue
                    mine = rmse(r.sse[sp], data.sp[sp]["N"], sub, joint=None if t == "pooled" else j)
                    if not _isfin(mine):
                        continue
                    r.n_compared += 1
                    d = abs(rep - mine)
                    r.max_diff = max(r.max_diff, d)
                    if d > METRIC_TOL:
                        if blind and sp != "val":
                            r.warnings.append(f"metrics.json {sp}/{sub}/{t} differs from the "
                                              f"recomputed value by more than {METRIC_TOL:g} "
                                              "(values not shown: blind stage-1 mode)")
                        else:
                            r.warnings.append(f"metrics.json {sp}/{sub}/{t} = {rep:.6f} vs "
                                              f"recomputed {mine:.6f}")
        if r.n_compared == 0:
            r.warnings.append("no metrics.json RMSE could be matched for comparison")
    return r


def find_run_dirs(results):
    out = []
    for p in sorted(glob.glob(os.path.join(results, "*"))):
        if not os.path.isdir(p):
            continue
        if any(os.path.exists(os.path.join(p, f)) for f in ("config.json", "done.txt", "metrics.json")) \
                or glob.glob(os.path.join(p, "pred_*.npy")):
            out.append(p)
    return out


def configured_runs(paths):
    names = {}
    for p in paths:
        files = [p] if os.path.isfile(p) else sorted(glob.glob(os.path.join(p, "**", "*.json"),
                                                               recursive=True))
        for f in files:
            try:
                with open(f) as fh:
                    c = json.load(fh)
            except (OSError, ValueError):
                continue
            if isinstance(c, dict) and "run_name" in c and "model" in c:
                names[str(c["run_name"])] = f
    return names


# --------------------------------------------------------------------------------------------
def select_configs(runs, override=None):
    """Seed-0 validation rule per model over its stage-1 grid.  Returns (sel, notes, errors);
    errors lists every disagreement between a stored selection (override) and the rule."""
    sel, notes, errors = {}, [], []
    for m in MODELS:
        grid = set(STAGE1_IDS[m])
        off = sorted({str(r.config_id) for r in runs if r.ok and r.model == m and r.seed == 0
                      and r.config_id not in grid})
        if off:
            notes.append(f"{m}: seed-0 runs of configs outside the stage-1 grid are not selection "
                         f"candidates: {', '.join(off)}")
        cands = [r for r in runs if r.ok and r.model == m and r.seed == 0 and r.config_id in grid]
        if not cands:
            if any(r.model == m for r in runs):
                notes.append(f"{m}: no finished seed-0 run with valid outputs; not selected")
            continue

        def k_rep(r):
            v = r.reported_sel if _isfin(r.reported_sel) else r.val_pooled
            return (v if _isfin(v) else math.inf, r.config_id)

        def k_rec(r):
            return (r.val_pooled if _isfin(r.val_pooled) else math.inf, r.config_id)

        best, best_rec = min(cands, key=k_rep), min(cands, key=k_rec)
        if best.config_id != best_rec.config_id:
            notes.append(f"{m}: metrics.json selects {best.config_id}, the recomputed val RMSE would "
                         f"select {best_rec.config_id}")
        if not _isfin(k_rep(best)[0]):
            notes.append(f"{m}: no finite validation metric; {best.config_id} chosen by config_id order")
        src = "metrics.json" if _isfin(best.reported_sel) else "recomputed"
        for r in runs:
            if (r.model == m and r.seed == 0 and not r.ok and r.config_id in grid
                    and _isfin(r.reported_sel) and r.reported_sel < k_rep(best)[0]):
                notes.append(f"{m}: {r.name} reports a lower selection_metric ({r.reported_sel:.4f}) "
                             f"than the selected {best.config_id} but is not usable ({r.status})")
        sel[m] = dict(config_id=best.config_id, selection_metric=k_rep(best)[0], source=src,
                      n_candidates=len(cands), stage1_grid=STAGE1_GRID[m])
    if override:
        for m, cid in override.items():
            if m not in MODELS:
                notes.append(f"--selection: unknown model {m!r} ignored")
                continue
            cid = str(cid.get("config_id") if isinstance(cid, dict) else cid)
            if m not in sel:
                errors.append(f"{m}: the --selection file gives {cid}, but the seed-0 validation rule "
                              "cannot select any configuration (no usable seed-0 run of the grid)")
            elif sel[m]["config_id"] != cid:
                errors.append(f"{m}: the --selection file gives {cid}, the seed-0 validation rule gives "
                              f"{sel[m]['config_id']}")
            else:
                sel[m]["source"] = f"{sel[m]['source']}; agrees with the --selection file"
        for m in sel:
            if m not in override:
                notes.append(f"{m}: not in the --selection file; the validation rule selects "
                             f"{sel[m]['config_id']}")
    return sel, notes, errors


def grid_status(runs):
    """Per model: the stage-1 grid size, the configs with a finished seed-0 run, the missing ones."""
    out = {}
    for m in MODELS:
        exp = STAGE1_IDS[m]
        have = {r.config_id for r in runs if r.ok and r.model == m and r.seed == 0}
        out[m] = dict(expected=len(exp), finished=sum(c in have for c in exp),
                      missing=[c for c in exp if c not in have])
    return out


def _tcn_span(rs):
    """Receptive field and input span (frames) of a TCN config from metrics.json (train.py stores
    receptive_field, input_offsets, window), else from the hparams of config.json."""
    for r in rs:
        met = r.metrics if isinstance(r.metrics, dict) else {}
        rf, offs, win = met.get("receptive_field"), met.get("input_offsets"), met.get("window")
        if rf is None:
            hp = (r.config or {}).get("hparams") or {}
            try:
                k, lv = int(hp.get("kernel", 5)), int(hp["levels"])
                rf = 1 + 2 * (k - 1) * (2 ** lv - 1)
                win = int(hp.get("window", 201))
            except (KeyError, TypeError, ValueError):
                continue
        try:
            rf = int(rf)
            win = int(win) if win is not None else 201
            span = (int(offs[1]) - int(offs[0]) + 1) if offs else min(rf, win)
        except (TypeError, ValueError, IndexError):
            continue
        return dict(receptive_field=rf, input_span=span, window=win, source=r.name)
    return None


def _aggregate(runs, model, config_id, data, notes, name=None):
    rs = [r for r in runs if r.ok and r.model == model and r.config_id == config_id]
    seen, uniq = set(), []
    for r in sorted(rs, key=lambda r: (r.seed, r.name)):
        if r.seed in seen:
            notes.append(f"{name or model}: duplicate seed {r.seed} ({r.name}) ignored")
            continue
        seen.add(r.seed)
        uniq.append(r)
    if not uniq:
        return None
    a = dict(model=model, config_id=config_id, seeds=[r.seed for r in uniq], runs=[r.name for r in uniq],
             sse={sp: np.mean([r.sse[sp] for r in uniq], axis=0) for sp in SPLITS},
             per_seed={sp: [rmse(r.sse[sp], data.sp[sp]["N"]) for r in uniq] for sp in SPLITS})
    if model == "G":
        a["tcn"] = _tcn_span(uniq)
    return a


def model_aggregates(runs, sel, data):
    """Seed-averaged squared errors of the selected config of every model, plus K4_REF = model A at
    B's selected config_id (K4: the physics-off network with identical architecture)."""
    agg, notes = {}, []
    for m, s in sel.items():
        a = _aggregate(runs, m, s["config_id"], data, notes)
        if a is None:
            notes.append(f"{m}: selected config {s['config_id']} has no finished run")
            continue
        agg[m] = a
    if "B" in sel:
        cid = sel["B"]["config_id"]
        a = _aggregate(runs, "A", cid, data, [], name=K4_REF)
        if a is None:
            notes.append(f"{K4_REF}: model A has no finished run at B's selected config {cid}; K4 is not "
                         "available (make_configs.py --stage 2 adds seeds 1 and 2 of it)")
        else:
            agg[K4_REF] = a
            if "B" in agg and a["seeds"] != agg["B"]["seeds"]:
                notes.append(f"{K4_REF}: A at {cid} has seeds {a['seeds']}, B has {agg['B']['seeds']}")
    return agg, notes


def label(m, agg):
    """Display name: K4_REF -> 'A@<config_id>'."""
    if m == K4_REF:
        return f"A@{agg[m]['config_id']}" if m in agg else "A@(B's config)"
    return str(m)


def _best(pool, vp):
    cands = [m for m in pool if m in vp and _isfin(vp[m])]
    return min(cands, key=lambda m: (vp[m], pool.index(m))) if cands else None


def gates(agg, data, n_boot, seed):
    out = dict(n_boot=n_boot, seed=seed, margin=MARGIN, k2_threshold=K2_THRESHOLD, pass_rule=PASS_RULE,
               strict_rule=STRICT_RULE)
    vp = {m: rmse(agg[m]["sse"]["val"], data.sp["val"]["N"]) for m in agg if m in MODELS}
    best = _best(DATA_ONLY_POOL, vp)
    best_pf = _best(PER_FRAME_POOL, vp)
    out["best_data_only"] = dict(model=best, pool=list(DATA_ONLY_POOL),
                                 val_pooled_rmse={m: vp.get(m) for m in DATA_ONLY if m in agg},
                                 rule="lowest val pooled RMSE (seed-averaged MSE) among "
                                      + ", ".join(DATA_ONLY_POOL))
    out["best_per_frame_data_only"] = dict(model=best_pf, pool=list(PER_FRAME_POOL),
                                           rule="lowest val pooled RMSE among "
                                                + ", ".join(PER_FRAME_POOL) + " (reported, not a gate)")
    tp, va = data.sp["test_primary"], data.sp["val"]
    # K2
    k2 = dict(threshold=K2_THRESHOLD, model=best)
    k2_all = {}
    for m in DATA_ONLY:
        if m not in agg:
            continue
        r_val = rmse(agg[m]["sse"]["val"], va["N"], subj=data.val_subj_mask)
        r_tpv = rmse(agg[m]["sse"]["test_primary"], tp["N"], subj=data.val_subj_mask)
        r_tpa = rmse(agg[m]["sse"]["test_primary"], tp["N"])
        r_tsv = rmse(agg[m]["sse"]["test_secondary"], data.sp["test_secondary"]["N"],
                     subj=data.val_subj_mask)
        k2_all[m] = dict(rmse_val=r_val, rmse_test_primary_val_subjects=r_tpv,
                         rmse_test_primary_all_subjects=r_tpa,
                         ratio_val_subjects=r_tpv / r_val if _isfin(r_val) and r_val > 0 else _nan(),
                         ratio_all_subjects=r_tpa / r_val if _isfin(r_val) and r_val > 0 else _nan(),
                         ratio_test_secondary_val_subjects=(r_tsv / r_val if _isfin(r_val) and r_val > 0
                                                            else _nan()))
    if best is not None:
        k2.update(k2_all[best])
        rv = k2["ratio_val_subjects"]
        k2["pass"] = bool(rv >= K2_THRESHOLD) if _isfin(rv) else None
        k2["verdict"] = ("not available" if k2["pass"] is None else
                         f"{'pass' if k2['pass'] else 'fail'}: RMSE ratio {rv:.3f} "
                         f"{'>=' if k2['pass'] else '<'} {K2_THRESHOLD}")
    else:
        k2["pass"] = None
        k2["verdict"] = "not available (no data-only model with a finite validation RMSE)"
    k2["per_data_only_model"] = k2_all
    k2["per_frame_model"] = best_pf
    k2["per_frame_ratio_val_subjects"] = k2_all[best_pf]["ratio_val_subjects"] if best_pf else None
    k2["val_subjects_present"] = [s for s, v in zip(data.subject_names, data.val_subj_mask) if v]
    out["K2"] = k2

    def compare(m1, m2, sp, gate=None):
        if m1 not in agg or m2 not in agg:
            miss = m1 if m1 not in agg else m2
            return dict(model=m1, comparator=m2, split=sp, ratio=None, pass_=None,
                        verdict=f"not available ({label(miss, agg)} has no selected run)")
        l1, l2 = label(m1, agg), label(m2, agg)
        b = bootstrap_ratio(agg[m1]["sse"][sp], agg[m2]["sse"][sp], data.sp[sp]["N"], n_boot, seed)
        if gate:
            ok, text = verdict(b["ratio"], b["ci95"], l1, l2)
            b["pass_strict"] = strict_reading(b["ratio"], b["ci95"])
            b["criterion"] = PASS_RULE
            b["strict_criterion"] = STRICT_RULE
        else:
            ok, text = None, reading(b["ratio"], b["ci95"], l1, l2)
        b.update(model=m1, comparator=m2, model_label=l1, comparator_label=l2, split=sp, pass_=ok,
                 verdict=text, model_config_id=agg[m1]["config_id"],
                 comparator_config_id=agg[m2]["config_id"], model_seeds=agg[m1]["seeds"],
                 comparator_seeds=agg[m2]["seeds"],
                 rmse_model=rmse(agg[m1]["sse"][sp], data.sp[sp]["N"]),
                 rmse_comparator=rmse(agg[m2]["sse"][sp], data.sp[sp]["N"]),
                 min_detectable_ratio=b["half_width"],
                 min_detectable_ratio_formula="(U - L) / 2 of the 95 % percentile CI")
        if gate:
            b["gate"] = gate
        return b

    if best is None:
        out["K3"] = dict(model="B", comparator=None, pass_=None,
                         verdict="not available (no data-only model with a finite validation RMSE)")
    else:
        out["K3"] = compare("B", best, "test_primary", "K3")
    out["K4"] = compare("B", K4_REF, "test_primary", "K4")
    out["K4"]["definition"] = ("B versus model A at B's selected config_id (identical architecture and "
                               "inputs, PRE_SPEC line 38)")
    out["secondary"] = {}
    if best is not None:
        out["secondary"]["K3_test_secondary"] = compare("B", best, "test_secondary")
    if best_pf is not None and best_pf != best:
        out["secondary"]["K3_per_frame_comparator"] = compare("B", best_pf, "test_primary")
        out["secondary"]["K3_per_frame_comparator_test_secondary"] = compare("B", best_pf,
                                                                             "test_secondary")
    out["secondary"]["K4_test_secondary"] = compare("B", K4_REF, "test_secondary")
    if "A" in agg and K4_REF in agg and agg["A"]["config_id"] != agg[K4_REF]["config_id"]:
        out["secondary"]["K4_tuned_A"] = compare("B", "A", "test_primary")
        out["secondary"]["K4_tuned_A_test_secondary"] = compare("B", "A", "test_secondary")
    out["others"] = {}
    if best is not None:
        for m in ("C", "D", "H", "oracle", "A", "E", "F", "G"):
            if m == best or m not in agg:
                continue
            out["others"][f"{m}_vs_{best}_test_primary"] = compare(m, best, "test_primary")
            out["others"][f"{m}_vs_{best}_test_secondary"] = compare(m, best, "test_secondary")
    for k in ("K3", "K4"):
        out[k]["pass"] = out[k].pop("pass_", None)
    for d in list(out["secondary"].values()) + list(out["others"].values()):
        d["pass"] = d.pop("pass_", None)
    return out


# --------------------------------------------------------------------------------------------
def md_table(header, rows):
    s = "| " + " | ".join(str(h) for h in header) + " |\n"
    s += "|" + "|".join("---" for _ in header) + "|\n"
    for r in rows:
        s += "| " + " | ".join(str(x) for x in r) + " |\n"
    return s


def check_wording(text):
    bad = [p for p in FORBIDDEN if re.search(p, text, flags=re.IGNORECASE)]
    if bad:
        raise RuntimeError(f"generated text violates the wording rules: {bad}")


def _splits_text(data):
    """Methods sentence on the splits, by the dataset's split version."""
    if data.split_version == "1":
        return ("The splits are pre-specified (A1 item 8): the test conditions are the 18 deg ramp and the "
                "7 in stair for all subjects (primary: steady ascent and descent labels; secondary: "
                "transition labels); validation is the training-condition data of AB10, AB15, AB20 and "
                "AB27. ")
    return ("The splits are pre-specified (Amendment A7 item 2, split version 2): training and validation "
            "use the treadmill and level-ground trials only; the test conditions are every ramp incline "
            "(5.2, 7.795, 9.207, 10.989, 12.416 and 18 deg) and every stair height (4, 5, 6 and 7 in) for "
            "all subjects (primary: the steady ramp ascent and descent labels at all six inclines; "
            "secondary: the steady stair ascent and descent labels at all four heights; the walk, "
            "transition and idle frames of those trials are excluded); validation is the "
            "training-condition data of AB10, AB15, AB20 and AB27. ")


SELECTION_RULE_TEXT = (
    "Selection rule (PRE_SPEC.md Amendment A3 item 1; tuning on in-distribution validation only): among "
    "the configs of the model's stage-1 grid, the one whose seed-0 run has the lowest validation pooled "
    "RMSE (validation subjects AB10, AB15, AB20, AB27 in the training conditions only). Seeds 1 and 2 are "
    "run for the selected configurations only (stage 2), and all seeds of the selected configuration are "
    "used, averaging per-subject MSE over seeds. Amendment A3, written before stage 1, replaced the base "
    "text's 3 seeds per configuration by this plan (compute budget).\n")


def _tcn_text(agg):
    g = agg["G"].get("tcn") if "G" in agg else None
    if not g:
        return ("its receptive field is 57 frames (0.28 s) with 3 levels and 121 frames (0.60 s) with 4 "
                "levels")
    rf, span, win = g["receptive_field"], g["input_span"], g["window"]
    clip = f"; its receptive field of {rf} frames is limited by the window" if rf > win else ""
    return (f"the selected configuration {agg['G']['config_id']} uses {span} of the {win} window frames, "
            f"{(span - 1) / 200.0:.2f} s from first to last frame{clip}")


def _inputs_text(agg, data):
    """The inputs paragraph of the methods section, read from the dataset's meta.json: the number of
    features (feature_names), the dropped features (input_set, Amendment A8) and the frame of the
    wrench and of Bg (wrench_frame, Amendment A9)."""
    meta = data.meta
    n_feat = len(meta.get("feature_names") or [])
    iset = meta.get("input_set") or {}
    dropped = list(iset.get("dropped") or [])
    if dropped:
        feat = (f"the same {n_feat} per-frame features: the {n_feat + len(dropped)} features of the first "
                "experiment (q, qd, qdd of the 18 non-constant coordinates plus SubjectInfo mass and height) "
                f"without the {len(dropped)} laboratory-frame pelvis features {', '.join(dropped)} "
                f"({iset.get('source', 'PRE_SPEC.md Amendment A8 item 2')})")
    else:
        feat = (f"the same {n_feat} per-frame features (q, qd, qdd of the 18 non-constant coordinates plus "
                "SubjectInfo mass and height)")
    wfm = meta.get("wrench_frame") or {}
    if wfm:
        frame = (f"; the wrench w and the map Bg are expressed in the {wfm.get('frame', 'pelvis heading')} "
                 f"frame ({wfm.get('source', 'PRE_SPEC.md Amendment A9 item 2')}), which rotates with the "
                 "pelvis yaw, so the same ground reaction is the same wrench whichever way the walkway is faced")
    else:
        frame = "; the wrench w and the map Bg are expressed in the laboratory (OpenSim ground) frame"
    return (f"Inputs: every model receives {feat}, standardised with training statistics; no condition "
            "label is given to any model. In addition, D receives tau0n and Bg (21 values, standardised "
            "with training statistics) as inputs; B and H map a predicted right-foot wrench through the "
            f"physics layer tau = tau0n + Bg w, and C uses tau0n and Bg in its penalty{frame}; the TCN (G) "
            "receives the same features over a centred 201-frame window of the same trial "
            f"({_tcn_text(agg)}). ")


def write_summary(path, data, runs, sel, sel_notes, agg, agg_notes, G, args, missing, warn_runs,
                  blind=False, grid=None):
    L = []
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    L.append("# Camargo joint-moment experiment: evaluation summary\n")
    if blind:
        L.append("**Blind stage-1 selection run (--select-stage1).** Only validation results are shown; "
                 "no test-condition RMSE, ratio or gate verdict is printed or written in this mode. The "
                 "gates are evaluated after stage 2 (evaluate.py with --selection).\n")
    L.append(f"Generated {now} by evaluate.py. Dataset `{data.ds}` (created "
             f"{data.meta.get('created')}, {data.n_frames} frames, subjects "
             f"{', '.join(data.subject_names)}). Results `{os.path.abspath(args.results)}`. "
             f"All RMSE values are recomputed from pred/idx files, in N m/kg (model mass).\n")
    L.append("Usable frames (valid, finite target) per split: " + ", ".join(
        f"{sp} {data.sp[sp]['n']}" for sp in SPLITS) + ".\n")
    show_splits = ("val",) if blind else SPLITS

    # ---- run status
    n_ok = sum(r.ok for r in runs)
    L.append("## Runs\n")
    L.append(f"{len(runs)} run directories, {n_ok} finished with valid outputs.\n")
    bad_impl = [r.name for r in runs if r.status == "wrong_impl"]
    if bad_impl:
        L.append(f"{len(bad_impl)} G run(s) unusable: metrics.json records another tcn_conv_impl than "
                 f"{TCN_IMPL_REQUIRED!r} (PRE_SPEC.md Amendment A6 item 5): {', '.join(bad_impl)}.\n")
    bad_ds = [r.name for r in runs if r.status == "wrong_dataset"]
    if bad_ds:
        L.append(f"{len(bad_ds)} run(s) unusable: config.json records another dataset build than this "
                 f"evaluation's ({data.meta.get('created')!r}) or none (PRE_SPEC.md Amendment A9 item 6): "
                 f"{', '.join(bad_ds)}.\n")
    counts = []
    for m in MODELS:
        rm = [r for r in runs if r.model == m]
        if not rm and m not in sel:
            continue
        c0 = grid[m]["finished"] if grid else len({r.config_id for r in rm if r.ok and r.seed == 0})
        counts.append([m, MODEL_DESC[m], len(rm), sum(r.ok for r in rm), f"{c0}/{STAGE1_GRID[m]}"])
    if counts:
        L.append(md_table(["model", "description", "run dirs", "finished", "seed-0 configs / stage-1 grid"],
                          counts))
    if grid:
        inc = {m: g for m, g in grid.items() if g["missing"] and any(r.model == m for r in runs)}
        if inc:
            L.append("\nIncomplete stage-1 seed-0 grids (configs without a finished seed-0 run):\n")
            for m, g in inc.items():
                L.append(f"- {m}: {g['finished']}/{g['expected']}; missing {', '.join(g['missing'])}")
            if blind:
                L.append("\nThis selection was made over an incomplete grid (--allow-partial).")
            L.append("")
        elif runs:
            L.append("\nEvery model with runs has a finished seed-0 run for every config of its stage-1 "
                     "grid.\n")
    bad = [r for r in runs if not r.ok]
    if bad:
        L.append("\nNot used (listed, excluded from every table):\n")
        for r in bad:
            L.append(f"- `{r.name}`: {r.status} ({'; '.join(r.problems)})")
        L.append("")
    if missing:
        L.append(f"\nConfigured runs without a finished, usable result ({len(missing)}): "
                 + ", ".join(f"`{x}`" for x in missing[:60]) + (" ..." if len(missing) > 60 else "") + "\n")
    rows = []
    for r in sorted(runs, key=lambda r: (MODELS.index(r.model) if r.model in MODELS else 99,
                                         str(r.config_id), r.seed if r.seed is not None else -1)):
        if not r.ok:
            continue
        mark = " (selected)" if r.model in sel and sel[r.model]["config_id"] == r.config_id else ""
        row = [r.model, f"{r.config_id}{mark}", r.seed, _f(r.val_pooled)]
        if not blind:
            row += [_f(rmse(r.sse["test_primary"], data.sp["test_primary"]["N"])),
                    _f(rmse(r.sse["test_secondary"], data.sp["test_secondary"]["N"]))]
        rows.append(row)
    L.append("\n### Per-run pooled RMSE (N m/kg, all valid frames)\n")
    L.append(md_table(["model", "config_id", "seed", "val"] + ([] if blind else ["test_primary",
                                                                                "test_secondary"]), rows)
             if rows else "No finished runs.\n")

    # ---- selection
    L.append("\n## Selected configuration per model\n")
    L.append(SELECTION_RULE_TEXT)
    k4_extra = K4_REF in agg and ("A" not in agg or agg["A"]["config_id"] != agg[K4_REF]["config_id"])
    rows = []
    for m in list(MODELS) + ([K4_REF] if k4_extra else []):
        if m not in sel and m != K4_REF:
            continue
        a = agg.get(m)
        pv = a["per_seed"]["val"] if a else []
        if m == K4_REF:
            row = [label(m, agg), MODEL_DESC[m], a["config_id"], "", "B's selection"]
        else:
            row = [m, MODEL_DESC[m], sel[m]["config_id"], _f(sel[m].get("selection_metric")),
                   sel[m].get("source", "")]
        row += [",".join(str(s) for s in a["seeds"]) if a else "none",
                _f(rmse(a["sse"]["val"], data.sp["val"]["N"])) if a else "n/a",
                (f"{np.std(pv):.4f}" if len(pv) > 1 else "n/a")]
        if not blind:
            ps = a["per_seed"]["test_primary"] if a else []
            row += [_f(rmse(a["sse"]["test_primary"], data.sp["test_primary"]["N"])) if a else "n/a",
                    (f"{np.std(ps):.4f}" if len(ps) > 1 else "n/a"),
                    _f(rmse(a["sse"]["test_secondary"], data.sp["test_secondary"]["N"])) if a else "n/a"]
        rows.append(row)
    L.append(md_table(["model", "description", "config_id", "selection metric (seed 0)", "source",
                       "seeds", "val", "val sd over seeds"]
                      + ([] if blind else ["test_primary", "test_primary sd over seeds", "test_secondary"]),
                      rows) if rows else "No model could be selected.\n")
    if "G" in agg and agg["G"].get("tcn"):
        g = agg["G"]["tcn"]
        L.append(f"- G {agg['G']['config_id']}: receptive field {g['receptive_field']} frames; the output "
                 f"depends on {g['input_span']} of the {g['window']} window frames "
                 f"({(g['input_span'] - 1) / 200.0:.2f} s from first to last frame).")
    for n in sel_notes + agg_notes:
        L.append(f"- {n}")

    table_models = [m for m in MODELS if m in agg] + ([K4_REF] if k4_extra else [])
    if not blind:
        # ---- gates
        L.append("\n## Pre-specified gates\n")
        k2, k3, k4 = G["K2"], G["K3"], G["K4"]
        best = G["best_data_only"]["model"]
        best_pf = G["best_per_frame_data_only"]["model"]
        L.append(f"Best data-only model (lowest val pooled RMSE among {', '.join(DATA_ONLY_POOL)}): "
                 f"**{best or 'n/a'}**; best per-frame data-only model ({', '.join(PER_FRAME_POOL)}): "
                 f"{best_pf or 'n/a'}.\n")
        rows = [["K2 headroom", f"{best or 'n/a'}: test_primary / val, validation subjects",
                 _f(k2.get("ratio_val_subjects"), 3), "", f">= {K2_THRESHOLD}", k2.get("verdict", "n/a"), ""],
                ["K2 (reported)", f"{best or 'n/a'}: test_primary all subjects / val",
                 _f(k2.get("ratio_all_subjects"), 3), "", "", "not a gate", ""]]
        if best_pf and best_pf != best:
            rows.append(["K2 per-frame model (reported)",
                         f"{best_pf}: test_primary / val, validation subjects",
                         _f(k2.get("per_frame_ratio_val_subjects"), 3), "", "", "not a gate", ""])
        for name, g in (("K3 success", k3), ("K4 ablation", k4)):
            short = name.split()[0]
            comp = g.get("comparator_label") or (label(g["comparator"], agg) if g.get("comparator")
                                                 else "n/a")
            if g.get("ratio") is None:
                rows.append([name, f"B / {comp} (test_primary)", "n/a", "", PASS_RULE, g.get("verdict"), ""])
                continue
            rows.append([name, f"B / {comp} pooled RMSE, test_primary (frame-weighted)",
                         _f(g["ratio"], 3), f"[{_f(g['ci95'][0], 3)}, {_f(g['ci95'][1], 3)}]",
                         PASS_RULE, g["verdict"], _f(g["half_width"], 3)])
            ps = g.get("pass_strict")
            rows.append([f"{short} stricter reading", "the same ratio and CI", "", "", STRICT_RULE,
                         "n/a" if ps is None else ("met" if ps else "not met"), ""])
            rows.append([f"{short} (unweighted)", f"B / {comp} subject-mean MSE",
                         _f(g["ratio_unweighted"], 3),
                         f"[{_f(g['ci95_unweighted'][0], 3)}, {_f(g['ci95_unweighted'][1], 3)}]", "",
                         "reported", _f(g["half_width_unweighted"], 3)])
        for key, title in (("K3_per_frame_comparator", "K3 per-frame comparator (reported)"),
                           ("K4_tuned_A", "K4 versus tuned A (reported)")):
            g = G["secondary"].get(key)
            if g and g.get("ratio") is not None:
                rows.append([title, f"B / {g['comparator_label']} pooled RMSE, test_primary",
                             _f(g["ratio"], 3), f"[{_f(g['ci95'][0], 3)}, {_f(g['ci95'][1], 3)}]", "",
                             g["verdict"], _f(g["half_width"], 3)])
        L.append(md_table(["gate", "comparison", "ratio", "95 % CI", "criterion", "result",
                           "min. detectable ratio (CI half-width)"], rows))
        L.append(f"\nPass rule of K3 (PRE_SPEC line 36) and K4 (line 38, 'by the same margin'): {PASS_RULE}. "
                 f"The stricter reading ({STRICT_RULE}) is reported alongside and is not the gate. K4 "
                 "compares B with model A at B's selected configuration"
                 + (f" ({agg[K4_REF]['config_id']})" if K4_REF in agg else "")
                 + ", the physics-off network with identical architecture and inputs; B versus A at A's "
                 "own selected configuration is reported alongside when the two differ.\n")
        L.append(f"\nBootstrap: {args.n_boot} resamples of the subjects present in the test set "
                 f"(with replacement, seed {args.seed}; {k3.get('n_subjects', 'n/a')} subjects, "
                 f"{k3.get('n_frames', 'n/a')} test_primary frames), the same subject sample for both "
                 "models; statistic sqrt(sum_s n_s MSE1_s / sum_s n_s MSE2_s); 95 % percentile CI. "
                 "Minimum detectable ratio MDR = (U - L) / 2, the half-width of the 95 % CI around the "
                 "observed ratio: a true ratio r is distinguishable from 1.0 only if |1 - r| > MDR "
                 "(approximately), i.e. ratios between 1 - MDR and 1 + MDR are not detectable with this "
                 "number of subjects.\n")
        if k2.get("per_data_only_model"):
            rows = [[m, _f(v["rmse_val"]), _f(v["rmse_test_primary_val_subjects"]),
                     _f(v["ratio_val_subjects"], 3), _f(v["rmse_test_primary_all_subjects"]),
                     _f(v["ratio_all_subjects"], 3), _f(v["ratio_test_secondary_val_subjects"], 3)]
                    for m, v in k2["per_data_only_model"].items()]
            L.append("K2 ratios of every data-only model (the gate uses the best one):\n")
            L.append(md_table(["model", "val RMSE (val subjects)", "test_primary RMSE (val subjects)",
                               "ratio", "test_primary RMSE (all)", "ratio (all)",
                               "test_secondary ratio (val subjects)"], rows))

        # other comparisons
        rows = []
        for key, g in list(G["secondary"].items()) + list(G["others"].items()):
            if g.get("ratio") is None:
                continue
            rows.append([f"{g['model_label']} / {g['comparator_label']}", g["split"], _f(g["ratio"], 3),
                         f"[{_f(g['ci95'][0], 3)}, {_f(g['ci95'][1], 3)}]", _f(g["ratio_unweighted"], 3),
                         _f(g["half_width"], 3), g["verdict"]])
        if rows:
            L.append("\n### Other ratios (reported alongside; not gates)\n")
            L.append(md_table(["ratio", "split", "value", "95 % CI", "unweighted", "MDR", "reading"], rows))

    # ---- per joint and stance/swing
    for sp in show_splits:
        d = data.sp[sp]
        rows = []
        for m in table_models:
            sse = agg[m]["sse"][sp]
            for sub in SUBSETS:
                rows.append([label(m, agg), sub, int(_reduce(d["N"], sub))]
                            + [_f(rmse(sse, d["N"], sub, joint=j)) for j in range(3)]
                            + [_f(rmse(sse, d["N"], sub))]
                            + [_f(nrmse(sse, d["SY2"], sub, joint=j), 3) for j in range(3)]
                            + [_f(nrmse(sse, d["SY2"], sub), 3)])
        L.append(f"\n## {sp}: RMSE per joint, stance and swing (selected models)\n")
        L.append("nRMSE = RMSE / RMS of the target over the same frames.\n")
        if rows:
            L.append(md_table(["model", "subset", "frames"] + [f"RMSE {JOINT_SHORT[t]}" for t in data.targets]
                              + ["RMSE pooled"] + [f"nRMSE {JOINT_SHORT[t]}" for t in data.targets]
                              + ["nRMSE pooled"], rows))
        else:
            L.append("No selected model.\n")

    # ---- per condition
    for sp in show_splits:
        d = data.sp[sp]
        ng = len(d["groups"])
        rows = [["frames", ""] + [int(_reduce(d["N"], "all", groups=[g])) for g in range(ng)]]
        for m in table_models:
            sse = agg[m]["sse"][sp]
            rows.append([label(m, agg), MODEL_DESC[m]] + [
                f"{_f(rmse(sse, d['N'], groups=[g]))} ({_f(nrmse(sse, d['SY2'], groups=[g]), 2)})"
                for g in range(ng)])
        L.append(f"\n## {sp}: pooled RMSE per condition (nRMSE in parentheses)\n")
        L.append(md_table(["model", ""] + d["groups"], rows))

    # ---- per subject (gate models)
    if not blind:
        best = G["best_data_only"]["model"]
        gm = [m for m in dict.fromkeys(["B", best] + ([K4_REF] if k4_extra else []) + ["A"])
              if m and m in agg]
        if gm:
            d = data.sp["test_primary"]
            n_s = d["N"].sum(axis=(1, 2))
            rows = []
            for i, s in enumerate(data.subject_names):
                if n_s[i] <= 0:
                    continue
                mask = np.zeros(data.n_subj, bool)
                mask[i] = True
                vals = [rmse(agg[m]["sse"]["test_primary"], d["N"], subj=mask) for m in gm]
                rows.append([s, int(n_s[i])] + [_f(v) for v in vals])
            L.append("\n## test_primary RMSE per subject (gate models)\n")
            L.append(md_table(["subject", "frames"] + [label(m, agg) for m in gm], rows)
                     if rows else "No test_primary frames.\n")

    # ---- methods
    nsub = len(data.subject_names)
    L.append("\n## Methods\n")
    common = (
        f"Data: Camargo et al. 2021, 22 healthy adults; this dataset build holds {nsub} of them. "
        "Targets are the right-leg sagittal joint moments (hip flexion, knee, ankle) given by the "
        "physics layer with the measured, 6 Hz filtered right-foot wrench (PRE_SPEC A1 item 5), "
        "divided by the OpenSim model mass. " + _inputs_text(agg, data)
        + _splits_text(data)
        + "Only valid "
        "frames with finite targets enter any metric. The MLPs and the TCN stop early on the validation "
        "pooled RMSE (patience 10, best epoch restored) and gradient boosting stops early on the "
        "validation subjects' MSE of each joint (patience 20 iterations, best iteration used). For every "
        "model the configuration with the lowest validation pooled RMSE of seed 0 was selected (PRE_SPEC.md "
        "Amendment A3 item 1, which replaced the base text's 3 seeds per configuration by seed 0 for the "
        "grid plus seeds 1 and 2 for the selected configurations), using validation frames only; no "
        "test-condition result entered any selection. The pre-specified secondary subject split (5-fold "
        "leave-subjects-out within all conditions) was deferred by Amendment A3 item 2 before stage 1 and "
        "is not part of these results. ")
    if blind:
        L.append(common + "This is the blind stage-1 selection report: test-condition results are not "
                 "shown.\n")
    else:
        L.append(
            common + "All seeds of the selected configuration were used, and per-subject MSE was averaged "
            "over seeds before any ratio. RMSE pools the three joints and all frames; normalised RMSE "
            "divides by the RMS of the target over the same frames. "
            f"K2 (pre-specified threshold {K2_THRESHOLD}) divides the best data-only model's RMSE on the "
            "validation subjects' test_primary frames by its RMSE on their validation frames. K3 (hard-ID "
            f"PINN versus the best data-only model among {', '.join(DATA_ONLY_POOL)}, Amendment A3 item 3; "
            f"B versus the best per-frame model among {', '.join(PER_FRAME_POOL)} is reported alongside, not "
            "as a gate) and K4 (hard-ID PINN versus the physics-off MLP at the PINN's selected "
            "configuration, i.e. identical architecture and inputs, A3 item 4) use the ratio of pooled "
            "RMSE on test_primary with a paired bootstrap over "
            f"subjects ({args.n_boot} resamples, seed {args.seed}, frame-weighted statistic, 95 % "
            f"percentile CI); a comparison passes when the ratio is at most {MARGIN:.2f} and the 95 % CI "
            "excludes 1.0 (PRE_SPEC K3; K4 uses the same margin; A3 item 5); the stricter reading, CI "
            f"upper bound below {MARGIN:.2f}, is reported alongside. When the CI includes 1.0 the result is "
            "reported as no detectable advantage, together with the minimum detectable ratio (CI "
            "half-width).\n")

    # ---- warnings
    W = [f"`{r.name}`: {w}" for r in runs for w in r.warnings]
    if warn_runs:
        W += warn_runs
    if W:
        L.append("\n## Warnings\n")
        for w in W[:300]:
            L.append(f"- {w}")
        if len(W) > 300:
            L.append(f"- ... {len(W) - 300} more")
    text = "\n".join(L) + "\n"
    check_wording(text)
    with open(path, "w") as fh:
        fh.write(text)


def write_runs_csv(path, runs, data, sel, blind=False):
    rows = [r.row(data) for r in runs]
    for r, run in zip(rows, runs):
        r["selected"] = bool(run.ok and run.model in sel and sel[run.model]["config_id"] == run.config_id)
    if blind:
        rows = [{k: v for k, v in r.items() if not k.startswith("test_")} for r in rows]
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols or ["run_name"])
        wr.writeheader()
        for r in rows:
            wr.writerow({k: ("" if v is None else (repr(v) if isinstance(v, float) else v))
                         for k, v in r.items()})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate runs: recomputed RMSE, selection, gates")
    ap.add_argument("--results", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--select-stage1", action="store_true",
                    help="blind stage-1 mode: write OUT/selection.json and validation results only")
    ap.add_argument("--allow-partial", action="store_true",
                    help="with --select-stage1: select although a stage-1 seed-0 grid is incomplete")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--configs", nargs="*", default=[],
                    help="config JSON files or dirs: configured runs without results are listed")
    ap.add_argument("--selection", default=None,
                    help="stored selection.json; it must agree with the validation rule (else exit 2)")
    ap.add_argument("--tcn-impl", default="gemm",
                    help="tcn_conv_impl every G run must record ('gemm', PRE_SPEC.md A6 item 5); 'any' "
                         "accepts every implementation (synthetic-data tests only)")
    a = ap.parse_args(argv)
    global TCN_IMPL_REQUIRED
    TCN_IMPL_REQUIRED = None if a.tcn_impl == "any" else a.tcn_impl
    if a.select_stage1 and a.selection:
        print("ERROR: --select-stage1 writes a new selection; it can not be combined with --selection")
        return 2
    if a.allow_partial and not a.select_stage1:
        print("ERROR: --allow-partial only applies to --select-stage1")
        return 2
    if not os.path.isdir(a.results):
        print(f"ERROR: results directory {a.results} does not exist")
        return 2
    try:
        data = Data(a.dataset)
    except (OSError, ValueError, KeyError) as e:
        print(f"ERROR: cannot load dataset {a.dataset}: {e}")
        return 2
    blind = bool(a.select_stage1)
    runs = [load_run(p, data, blind=blind) for p in find_run_dirs(a.results)]
    override = None
    if a.selection:
        with open(a.selection) as fh:
            override = json.load(fh)
        if isinstance(override, dict) and isinstance(override.get("selection"), dict):
            override = override["selection"]
        if not isinstance(override, dict):
            print(f"ERROR: {a.selection} is not a {{model: config_id}} object")
            return 2
    sel, sel_notes, sel_errors = select_configs(runs, override)
    if sel_errors:
        for e in sel_errors:
            print(f"ERROR: --selection disagrees with the seed-0 validation rule: {e}")
        print("(the stored selection is never imposed; check that every stage-1 seed-0 run is present "
              "and unchanged)")
        return 2
    grid = grid_status(runs)
    incomplete = {m: g for m, g in grid.items() if g["missing"]}
    if blind and incomplete:
        msg = "; ".join(f"{m} {g['finished']}/{g['expected']} (missing {', '.join(g['missing'][:6])}"
                        + (" ..." if len(g["missing"]) > 6 else "") + ")" for m, g in incomplete.items())
        if not a.allow_partial:
            print("ERROR: --select-stage1 needs a finished seed-0 run for every config of every model's "
                  f"stage-1 grid; incomplete: {msg}")
            print("       finish (resubmit) the missing runs, or pass --allow-partial to select over the "
                  "finished runs (recorded in summary.md and gates.json)")
            return 2
        sel_notes.append(f"--allow-partial: selection over incomplete stage-1 grids: {msg}")
    os.makedirs(a.out, exist_ok=True)
    agg, agg_notes = model_aggregates(runs, sel, data)
    if blind:
        G = dict(blinded=True, mode="stage-1 selection (--select-stage1)",
                 note="test-condition results are not written in this mode; run evaluate.py with "
                      "--selection after stage 2")
        for k in ("K2", "K3", "K4"):
            G[k] = dict(verdict="blinded (stage-1 selection run)", pass_=None)
    else:
        G = gates(agg, data, a.n_boot, a.seed)
    found = {r.name for r in runs if r.ok}
    conf = configured_runs(a.configs) if a.configs else {}
    missing = sorted(n for n in conf if n not in found)
    warn_runs = []
    if "oracle" in agg:
        for sp in SPLITS:
            v = rmse(agg["oracle"]["sse"][sp], data.sp[sp]["N"])
            if _isfin(v) and v > ORACLE_TOL:
                warn_runs.append(f"oracle {sp} pooled RMSE {v:.3g} > {ORACLE_TOL:g} (should reproduce Y)")
    for k in ("K2", "K3", "K4"):
        if "pass_" in G.get(k, {}):
            G[k]["pass"] = G[k].pop("pass_")
    G["selection"] = sel
    G["selection_notes"] = sel_notes + agg_notes
    G["grid"] = grid
    show = ("val",) if blind else SPLITS
    G["models"] = {m: dict(config_id=v["config_id"], seeds=v["seeds"], runs=v["runs"],
                           rmse={sp: {sub: rmse(v["sse"][sp], data.sp[sp]["N"], sub) for sub in SUBSETS}
                                 for sp in show},
                           rmse_per_seed={sp: v["per_seed"][sp] for sp in show},
                           **({"tcn": v["tcn"]} if v.get("tcn") else {})) for m, v in agg.items()}
    G["runs"] = dict(found=len(runs), finished=len(found),
                     not_used={r.name: f"{r.status}: {'; '.join(r.problems)}" for r in runs if not r.ok},
                     configured_missing=missing)
    G["dataset"] = dict(path=data.ds, created=data.meta.get("created"),
                        usable_frames={sp: data.sp[sp]["n"] for sp in SPLITS},
                        subjects=data.subject_names)
    G["warnings"] = warn_runs + [f"{r.name}: {w}" for r in runs for w in r.warnings]
    write_summary(os.path.join(a.out, "summary.md"), data, runs, sel, sel_notes, agg, agg_notes, G, a,
                  missing, warn_runs, blind=blind, grid=grid)
    write_runs_csv(os.path.join(a.out, "runs.csv"), runs, data, sel, blind=blind)
    with open(os.path.join(a.out, "gates.json"), "w") as fh:
        json.dump(_jsonable(G), fh, indent=1)
    if a.select_stage1:
        with open(os.path.join(a.out, "selection.json"), "w") as fh:
            json.dump({m: v["config_id"] for m, v in sel.items()}, fh, indent=1)
    # console digest
    print(f"{len(runs)} run dirs, {len(found)} usable; selected: "
          + ", ".join(f"{m}={v['config_id']}" for m, v in sel.items()))
    for r in runs:
        if not r.ok:
            print(f"  not used: {r.name}: {r.status} ({'; '.join(r.problems)})")
    if missing:
        print(f"  configured runs without results: {len(missing)}")
    if incomplete and any(r.model in incomplete for r in runs):
        print("  incomplete stage-1 seed-0 grids: " + ", ".join(
            f"{m} {g['finished']}/{g['expected']}" for m, g in incomplete.items()
            if any(r.model == m for r in runs)))
    if blind:
        print("blind stage-1 mode: validation results only (no test-condition numbers written)")
    else:
        k2 = G["K2"]
        print(f"K2 [{k2.get('model')}]: ratio {_f(k2.get('ratio_val_subjects'), 3)} (all subjects "
              f"{_f(k2.get('ratio_all_subjects'), 3)}) -> {k2.get('verdict')}")
        for k in ("K3", "K4"):
            g = G[k]
            if g.get("ratio") is None:
                print(f"{k}: {g.get('verdict')}")
            else:
                print(f"{k} [B/{g['comparator_label']}]: {g['ratio']:.3f} CI [{_f(g['ci95'][0], 3)}, "
                      f"{_f(g['ci95'][1], 3)}] MDR {_f(g['half_width'], 3)} strict "
                      f"{'met' if g.get('pass_strict') else 'not met'} -> {g['verdict']}")
    n_w = len(G["warnings"])
    if n_w:
        print(f"{n_w} warnings (see summary.md)")
    print(f"wrote {a.out}/summary.md, runs.csv, gates.json" + (", selection.json" if a.select_stage1 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
