#!/usr/bin/env python3
"""Error against incline and stair height (PRE_SPEC.md Amendment A7 item 5(a)-(d); item 7; A8 item 5(a)).

    python -I -B evaluate_a7.py --dataset DS --results ROOT [ROOT ...] --selection SELECTION
                                --gates FINAL --out OUT [--configs DIR_OR_JSON ...]
                                [--n-boot 1000] [--seed 0] [--tcn-impl gemm] [--no-plots]
                                [--allow-missing-seeds] [--allow-partial-grid] [--allow-other-build]

DS: a split-version-2 dataset (dataset_a7); any other split_definition version is refused.
ROOT: run roots in the run format of evaluate.py (config.json, metrics.json, pred_<split>.npy and
idx_<split>.npy for val, test_primary, test_secondary, done.txt), e.g. camargo_data/lumi_results_a7; a
run name found in two roots is refused.  SELECTION (required): the stored stage-1 selection
(eval_a7/stage1/selection.json), checked against the seed-0 validation rule by evaluate.select_configs
(exit 2 on any disagreement).  FINAL (required): gates.json of the final evaluate.py run on the same
dataset and runs (eval_a7/final/gates.json, or that directory).  It names the best data-only model (A3
item 3: lowest validation pooled RMSE among A, E, F, G), the best per-frame data-only model (A, E, F)
and the K4 reference A@B (model A at B's selected configuration) with their seeds and runs; these
identities and the gate verdicts used by item 5(d) are taken from it.

Checks, in this order, before anything is written:
 1. Identity and completeness, before evaluate.gates or any analysis of a test split runs (nothing
    printed in a refusal comes from a test split): FINAL is not a blind stage-1 output and belongs to
    this dataset build (created time, usable frames per split), --n-boot / --seed, the stored selection,
    and the config_id, seeds and run names of every aggregate (A-H, oracle, A@B); the best data-only and
    best per-frame models from the validation RMSE.  Stage 2 finished (A3 item 1, A7 item 4): every
    aggregate has exactly seeds 0, 1 and 2 (--allow-missing-seeds overrides, for a stage-2 run that
    failed for good; recorded in the outputs).  FINAL's stage-1 grid complete for every model
    (--allow-partial-grid overrides; recorded); the grid found here is compared with it (a difference
    is a warning).  Every usable run records this dataset build: config.json dataset_created, written by
    train.py and, since A9 item 6(a), by train_sklearn.py; evaluate.load_run excludes a run whose
    config.json records another build or none as 'wrong_dataset' (A9 item 6(b)), with no override.  No
    trainer writes dataset_created into metrics.json (A9 correction item 4), so the stamp comparison of
    build_check, which reads metrics.json as well, cannot find a run that load_run has not excluded; the
    check this script adds is the input width krr.n_features of every kernel-ridge run against this
    dataset's feature count (--allow-other-build overrides that check alone; recorded).  A refusal lists the problems and the
    unusable run directories (status and reason; these hold no test number); it writes nothing, so files
    already in --out are from an earlier run.
 2. Numbers: K2-K4 and every comparison of FINAL, and the pooled RMSE per split, subset and seed of every
    aggregate, recomputed with evaluate.py's own functions (gates, rmse) from the same files, must agree
    with FINAL; a refusal names the fields that differ, never a value.

Everything is recomputed from pred_*.npy and idx_*.npy with evaluate.py's machinery (Data, load_run,
select_configs, model_aggregates, gates, rmse, nrmse, bootstrap_ratio): usable frames (valid, finite
target) in cells subject x stance x condition; per-cell squared-error sums averaged over the seeds of
the selected configuration before any RMSE, ratio or slope (A3 items 1 and 5; A7 item 5).  The val cells
of evaluate.Data are refined so that the validation subjects' level-ground 'walk' frames (frames.npz
label_id, mode, split, subj on Data's val idx; count checked against meta.json) are a cell of their own:
the 0 deg reference of A7 item 5(a); pooled validation numbers (selection, K2) are unchanged by this.

(a) Curves: pooled RMSE, normalised RMSE (RMSE / RMS of the target over the same frames) and per-joint
RMSE of every selected model (A-H, oracle) and of A@B per incline x direction, per incline (both
directions) and over all inclines (test_primary), per height x direction, per height and over all
heights (test_secondary), for all subjects and for the validation subjects AB10, AB15, AB20, AB27, with
the 0 deg reference (the same frames in both subject groups: the training subjects' level-ground frames
are training data).  curves.csv (long format: every cell, subset all/stance/swing, joint, RMSE and
nRMSE); appendix_per_joint.csv and appendix_stance_swing.csv (the appendix tables); curves_ramp.png and
curves_stair.png if matplotlib imports (Agg; the oracle is not drawn); k2_alongside.csv: the K2-A7
ratio per incline and on the stairs that item 5 reports alongside K2-A7 (A8 item 5(a)).
(b) Ratios of pooled RMSE per incline x direction, per incline, per height x direction, per height and
over all inclines and all heights (the last ones equal K3-A7, K4-A7 and their stair counterparts in
FINAL: checked) with evaluate.bootstrap_ratio (paired bootstrap over the subjects present in the cell,
--n-boot resamples, seed --seed, frame-weighted, 95 % percentile CI; MDR = CI half-width), for all
subjects and for the validation subjects: B / best data-only and B / A@B (item 5(b)); the comparisons
that item 5 lists as reported alongside K3-A7 and K4-A7 (B / best per-frame data-only model, B / A at
A's own configuration, every other model / best data-only) are given per cell too, marked 'alongside'.
ratios.csv.
(c) OLS slope of ln(pooled RMSE) against the incline in degrees over the six inclines (both directions
pooled, ascent, descent) for every model; the differences B minus best data-only and B minus A@B with
a paired subject bootstrap (per resample the subjects' summed squared errors and frame counts give the
six pooled RMSEs of both models, both slopes are refitted and differenced; the subject draws are those
of bootstrap_ratio: numpy default_rng(seed).integers, --n-boot resamples, 95 % percentile CI; the
number of resamples with a finite difference is reported).  All subjects as item 5(c) specifies; the
validation subjects in addition (not specified by item 5(c), marked so); the same over stair height in
inches (item 5(c): reported too).  slopes.csv.
(d) The rules of items 5(c) and 5(d) applied mechanically to FINAL's verdicts and the slope
differences: K2-A7 failing -> "the shift is too small to test, report and stop": every number is still
reported, and no other outcome of item 5(d) and no reading of item 5(c) is applied (marked 'not
applied'); K3-A7 failing -> a slope difference that meets item 5(c) is reported with the wording of item
5(d) instead of that of item 5(c).  Combinations the text does not name are listed, not resolved.
curves.md: the tables of item 5 and the rules; results_a7.json: every number, the checks, the overrides
in effect and the provenance (modification time and sha256 of evaluate_a7.py and of the modules it
uses).  Every text written (files, figure text, console digest) passes evaluate.check_wording before
anything is written (a violation is a refusal, exit 2, nothing written); the figures are rendered in
memory; all files are written to temporary names and then renamed into OUT, and earlier outputs of this
script that this run does not produce (e.g. the figures with --no-plots) are removed from OUT.
Exit codes: 0 success; 2 refusal (message printed, nothing written); 1 internal consistency error.

Example (paths of A7 item 7):
    python -I -B evaluate_a7.py --dataset camargo_data/dataset_a7 --results camargo_data/lumi_results_a7 \
        --selection camargo_data/eval_a7/stage1/selection.json --gates camargo_data/eval_a7/final \
        --out camargo_data/eval_a7/final/a7 --configs camargo_data/configs_a7/stage1 camargo_data/configs_a7/stage2
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402

import evaluate as E  # noqa: E402
import splits_a7 as S2  # noqa: E402

K4_REF = E.K4_REF
EXPECTED_SEEDS = (0, 1, 2)    # A3 item 1: seed 0 (stage 1) and seeds 1, 2 (stage 2) of each selected config
REF_LABEL = "walk"            # A7 item 5(a): the validation subjects' level-ground 'walk' frames
LG_OTHER_NAME = "level ground, labels other than walk"
REF_GROUP_NAME = "level-ground walk (0 deg reference)"
REF_KEY = "reference|0|none"
VAL_KEY = "validation|all|none"
REF_NAME = "0 deg reference: level-ground 'walk' frames of the validation subjects (val split)"
VAL_NAME = "validation frames, all (treadmill and level ground; K2-A7 denominator)"
DIRECTIONS = ("both", "ascent", "descent")
GROUPS = ("all", "val")
SERIES = {"ramp": dict(split="test_primary", mode="ramp", unit="deg", what="incline", every="all inclines",
                       axis="incline (deg)",
                       values=tuple(float(v) for v in S2.ALL_RAMP_INCLINES)),
          "stair": dict(split="test_secondary", mode="stair", unit="in", what="height", every="all heights",
                        axis="stair height (in)",
                        values=tuple(float(v) for v in S2.ALL_STAIR_IN))}
NUM_TOL = 1e-7
RULE_5C = "B's error grows more slowly with the incline"
RULE_5D_SLOPE = "B degrades more slowly but is not better at any incline tested"
RULE_5D_STOP = "K2-A7 fails -> the shift is too small to test, report and stop."
WORD_5D_STOP = "the shift is too small to test; report and stop"
WORD_5D_HELPS = "the physics layer helps under this shift (in contrast to the first experiment)"
WORD_5D_HURTS = "the physics layer hurts under this shift"
HYPOTHESIS = "a hypothesis for a further experiment, not a result"
# why the outcome rules after K2-A7 are not applied (item 5(d): 'K2-A7 fails -> ... report and stop')
HOLD = {"k2_fail": ("not applied: K2-A7 fails (item 5(d): \"" + RULE_5D_STOP + "\")",
                    "Not applied (K2-A7 fails: report and stop)"),
        "k2_na": ("not applied: K2-A7 is not available, so the first outcome of item 5(d) (\"" + RULE_5D_STOP
                  + "\") cannot be checked", "Not applied (K2-A7 not available)")}
# every file this script writes into --out (earlier ones that a run does not produce are removed)
OUTPUT_FILES = ("curves.md", "results_a7.json", "curves.csv", "appendix_per_joint.csv",
                "appendix_stance_swing.csv", "ratios.csv", "slopes.csv", "k2_alongside.csv", "curves_ramp.png",
                "curves_stair.png")
SEED_FLAG, GRID_FLAG, BUILD_FLAG = "--allow-missing-seeds", "--allow-partial-grid", "--allow-other-build"
# figure tokens (dataviz reference palette, light surface): categorical slots 1-3 and the chrome
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
HL_STYLE = (("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"))


class Refuse(Exception):
    """A condition under which the analysis is not run (exit 2, message printed)."""


def _isfin(x):
    return E._isfin(x)


def _fs(x, nd=4):
    return f"{float(x):+.{nd}f}" if _isfin(x) else "n/a"


def _fx(x, nd=4):
    """E._f, but values too small for nd decimals in scientific notation (the oracle's RMSE)."""
    if _isfin(x) and x != 0 and abs(float(x)) < 0.5 * 10.0 ** -nd:
        return f"{float(x):.1e}"
    return E._f(x, nd)


def _vhead(v):
    """The head of an evaluate.py verdict (before its parenthesised numbers)."""
    v = "n/a" if v is None else str(v)
    i = v.find(" (")
    return v[:i] if i > 0 else v


def _seeds_txt(miss):
    return ("seed " if len(miss) == 1 else "seeds ") + ", ".join(str(x) for x in miss)


def _ci(ci, nd=3, signed=False):
    if not ci or not (_isfin(ci[0]) and _isfin(ci[1])):
        return "n/a"
    f = _fs if signed else _fx
    return f"[{f(ci[0], nd)}, {f(ci[1], nd)}]"


def _num_eq(a, b, tol=NUM_TOL):
    fa, fb = _isfin(a), _isfin(b)
    if not fa or not fb:
        return fa == fb
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def _utc(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def provenance():
    """Modification time (UTC) and sha256 of this script and of the modules it uses (A8 item 5(a): the time
    of evaluate_a7.py's last change is recorded in the report)."""
    mods = (("evaluate_a7.py", os.path.abspath(__file__)), ("evaluate.py", E.__file__),
            ("splits_a7.py", S2.__file__), ("splits.py", E.S.__file__), ("make_configs.py", E.MC.__file__))
    out = {}
    for name, p in mods:
        p = os.path.abspath(p)
        try:
            with open(p, "rb") as fh:
                h = hashlib.sha256(fh.read()).hexdigest()
            out[name] = dict(path=p, modified_utc=_utc(os.stat(p).st_mtime), sha256=h)
        except OSError as e:
            out[name] = dict(path=p, error=str(e))
    return out


def _unusable(runs):
    """Unusable run directories with status and reason (evaluate.load_run problems: counts and shapes, no
    RMSE value)."""
    return [f"{r.name}: {r.status} ({'; '.join(r.problems)})" for r in runs if not r.ok]


# --------------------------------------------------------------------------------------------
# dataset
class DataA7(E.Data):
    """evaluate.Data on a split-version-2 dataset, with the 0 deg reference of A7 item 5(a) as a cell of
    its own in the val split: its level ground cell is split into 'walk' frames of the validation
    subjects (REF_GROUP_NAME, group index self.ref_group) and the other level-ground labels.  Sums over
    all val cells (selection metric, K2 denominators) are those of evaluate.Data."""

    def __init__(self, ds):
        with open(os.path.join(os.path.abspath(ds), "meta.json")) as fh:
            meta = json.load(fh)
        v = E.split_version(meta)
        if v != "2":
            raise Refuse(f"{ds}: split_definition version {v!r}; evaluate_a7.py analyses the split version "
                         "'2' of PRE_SPEC.md Amendment A7 item 2 (dataset_a7) and refuses any other version")
        super().__init__(ds)
        self._refine_val()

    def _refine_val(self):
        d = self.sp["val"]
        idx = d["idx"]
        with np.load(os.path.join(self.ds, "frames.npz"), allow_pickle=False) as fr:
            mode = fr["mode"][idx].astype(np.int64)
            lab = fr["label_id"][idx].astype(np.int64)
            split = fr["split"][idx].astype(np.int64)
            subj = fr["subj"][idx].astype(np.int64)
        if REF_LABEL not in self.labels:
            raise Refuse(f"label {REF_LABEL!r} is not in meta.json labels")
        if not (split == S2.SPLIT_VAL).all():
            raise Refuse("the val rows of evaluate.Data include frames of another split code")
        if not np.isin(subj, S2.VAL_SUBJECTS).all():
            raise Refuse("the val split holds frames of subjects outside AB10, AB15, AB20, AB27 "
                         "(A7 item 2(a))")
        ref = (mode == S2.MODE_CODES["levelground"]) & (lab == self.labels.index(REF_LABEL))
        names = list(d["groups"])
        if "level ground" not in names:
            raise Refuse(f"val cells {names} have no 'level ground' cell")
        lg = names.index("level ground")
        ng0 = len(names)
        g0 = d["cell"] % ng0
        base = d["cell"] // ng0                       # subject index * 2 + stance index
        if (g0[ref] != lg).any():
            raise Refuse("level-ground 'walk' frames outside evaluate.Data's level ground cell")
        ng = ng0 + 1
        g = g0.copy()
        g[ref] = ng0
        cell = base * ng + g
        nc = self.n_subj * 2 * ng
        N = np.bincount(cell, minlength=nc).reshape(self.n_subj, 2, ng).astype(np.float64)
        SY2 = np.stack([np.bincount(cell, weights=d["y"][:, j] ** 2, minlength=nc) for j in range(3)],
                       axis=1).reshape(self.n_subj, 2, ng, 3)
        keep = [i for i in range(ng0) if i != lg]
        if not (np.array_equal(N[:, :, keep], d["N"][:, :, keep])
                and np.array_equal(N[:, :, lg] + N[:, :, ng0], d["N"][:, :, lg])
                and np.allclose(SY2[:, :, lg] + SY2[:, :, ng0], d["SY2"][:, :, lg], rtol=1e-10, atol=0)):
            raise RuntimeError("refined val cells do not add up to evaluate.Data's cells")
        n_ref = int(ref.sum())
        want = (self.meta.get("counts") or {}).get("val_subjects_levelground_walk_usable")
        if want is not None and int(want) != n_ref:
            raise Refuse(f"{n_ref} usable level-ground 'walk' frames of the validation subjects in the val "
                         f"split, meta.json counts {want}")
        names = names + [REF_GROUP_NAME]
        names[lg] = LG_OTHER_NAME
        d.update(cell=cell, N=N, SY2=SY2, groups=names)
        self.ref_group = ng0
        self.ref_n = n_ref
        self.ref_n_meta = want
        nb = N[:, :, ng0].sum(axis=1)
        self.ref_subjects = {s: int(n) for s, n in zip(self.subject_names, nb) if n > 0}


# --------------------------------------------------------------------------------------------
# cells
def cell_key(series, v, direction):
    return f"{series}|{'all' if v is None else format(float(v), 'g')}|{direction}"


def _cell_name(series, v, direction):
    spec = SERIES[series]
    where = spec["every"] if v is None else f"{float(v):g} {spec['unit']}"
    return f"{series} {where}, " + ("both directions" if direction == "both" else direction)


def build_cells(data):
    """The cells of item 5: per series (ramp = test_primary, stair = test_secondary), condition value
    (or all of them) and direction (both, ascent, descent), as lists of evaluate.Data group indices
    (splits_a7.condition_groups order); plus the 0 deg reference and all validation frames."""
    cg = S2.condition_groups()
    cells = []
    for series, spec in SERIES.items():
        sp = spec["split"]
        names = list(data.sp[sp]["groups"])
        defs = list(cg[sp])
        if names[:len(defs)] != [x[0] for x in defs]:
            raise Refuse(f"{sp}: the dataset's cells {names} are not those of splits_a7.condition_groups()")
        n_other = float(data.sp[sp]["N"][:, :, len(defs):].sum())
        if n_other > 0:
            raise Refuse(f"{sp}: {int(n_other)} usable frames lie outside the cells of A7 item 2(c)")
        where = {}
        for gi, (name, mcode, cv, labs) in enumerate(defs):
            if (mcode != S2.MODE_CODES[spec["mode"]] or cv is None or labs is None or len(labs) != 1
                    or not str(labs[0]).startswith(spec["mode"])):
                raise Refuse(f"{sp}: unexpected condition cell {name!r}")
            where[(round(float(cv), 6), str(labs[0])[len(spec["mode"]):])] = gi
        for v in list(spec["values"]) + [None]:
            for dirn in DIRECTIONS:
                dsel = ("ascent", "descent") if dirn == "both" else (dirn,)
                gl = sorted(gi for (cv, dd), gi in where.items()
                            if dd in dsel and (v is None or cv == round(v, 6)))
                if (v is None and not gl) or (v is not None and len(gl) != len(dsel)):
                    raise Refuse(f"{sp}: no cell for {_cell_name(series, v, dirn)}")
                cells.append(dict(key=cell_key(series, v, dirn), name=_cell_name(series, v, dirn),
                                  series=series, split=sp, cond=v, direction=dirn, groups=gl))
    cells.append(dict(key=REF_KEY, name=REF_NAME, series="reference", split="val", cond=0.0,
                      direction="none", groups=[data.ref_group]))
    cells.append(dict(key=VAL_KEY, name=VAL_NAME, series="validation", split="val", cond=None,
                      direction="none", groups=None))
    return cells


def _subj(data, group):
    return None if group == "all" else data.val_subj_mask


def _cut(arr, subj, groups):
    a = arr if subj is None else arr[np.asarray(subj, dtype=bool)]
    return a if groups is None else a[:, :, list(groups)]


def group_label(data, group):
    if group == "all":
        return f"all {data.n_subj} subjects"
    return "validation subjects (" + ", ".join(
        s for s, v in zip(data.subject_names, data.val_subj_mask) if v) + ")"


def cell_subjects(data, cell, group):
    """{subject: usable frames} of the subjects with frames in the cell (subset all)."""
    N = data.sp[cell["split"]]["N"]
    names = np.array(data.subject_names)
    subj = _subj(data, group)
    if subj is not None:
        names = names[subj]
    n_s = _cut(N, subj, cell["groups"]).sum(axis=(1, 2))
    return {str(s): int(n) for s, n in zip(names, n_s) if n > 0}


# --------------------------------------------------------------------------------------------
# (a) curves
def _cell_numbers(sse, d, groups, subj, joints):
    res = {}
    for sub in E.SUBSETS:
        a = d["N"][:, E.SUBSET_ST[sub]]
        a = a if subj is None else a[subj]
        a = a if groups is None else a[:, :, groups]
        r = dict(n_frames=int(a.sum()), n_subjects=int((a.sum(axis=(1, 2)) > 0).sum()),
                 rmse=dict(pooled=E.rmse(sse, d["N"], sub, subj, groups)),
                 nrmse=dict(pooled=E.nrmse(sse, d["SY2"], sub, subj, groups)))
        for j, jn in enumerate(joints):
            r["rmse"][jn] = E.rmse(sse, d["N"], sub, subj, groups, joint=j)
            r["nrmse"][jn] = E.nrmse(sse, d["SY2"], sub, subj, groups, joint=j)
        res[sub] = r
    return res


def compute_curves(data, agg, models, cells, joints):
    out = {}
    for g in GROUPS:
        subj = _subj(data, g)
        out[g] = {m: {c["key"]: _cell_numbers(agg[m]["sse"][c["split"]], data.sp[c["split"]], c["groups"],
                                              subj, joints) for c in cells} for m in models}
    return out


def k2_alongside(data, agg, cells, best):
    """A7 item 5 K2-A7: 'The ratio per incline and on the stairs is reported alongside': RMSE in a test
    cell / RMSE on the validation subjects' validation frames (the K2-A7 denominator), per data-only
    model; subject group 'val' is K2-A7's like-for-like reading, 'all' the all-subjects variant."""
    rows = []
    for m in E.DATA_ONLY:
        if m not in agg:
            continue
        den = E.rmse(agg[m]["sse"]["val"], data.sp["val"]["N"], subj=data.val_subj_mask)
        for g in GROUPS:
            subj = _subj(data, g)
            for c in cells:
                if c["series"] not in SERIES:
                    continue
                d = data.sp[c["split"]]
                num = E.rmse(agg[m]["sse"][c["split"]], d["N"], subj=subj, groups=c["groups"])
                rows.append(dict(model=m, best_data_only=(m == best), subject_group=g, cell=c["key"],
                                 cell_name=c["name"], series=c["series"], condition=c["cond"],
                                 direction=c["direction"],
                                 n_frames=int(_cut(d["N"], subj, c["groups"]).sum()), rmse=num, rmse_val=den,
                                 ratio=(num / den) if _isfin(den) and den > 0 and _isfin(num) else math.nan))
    return rows


# --------------------------------------------------------------------------------------------
# (b) ratios
def comparisons(agg, best, best_pf):
    """(role, model, comparator, basis): item 5(b), then the comparisons item 5 reports alongside K3-A7
    and K4-A7 (evaluate.gates 'secondary' and 'others'), here per cell; a pair named twice (e.g. B / A
    when A is both the best per-frame model and tuned A) is listed once with both bases."""
    out = []

    def add(role, m1, m2, why):
        for i, (r0, a0, b0, w0) in enumerate(out):
            if (a0, b0) == (m1, m2):
                out[i] = (r0, a0, b0, f"{w0}; {why}")
                return
        out.append((role, m1, m2, why))

    if "B" in agg:
        if best in agg:
            add("5(b)", "B", best, "item 5(b): B / best data-only model")
        if K4_REF in agg:
            add("5(b)", "B", K4_REF, "item 5(b): B / A at B's configuration")
        if best_pf and best_pf != best and best_pf in agg:
            add("alongside", "B", best_pf, "B / best per-frame data-only model (A3 item 3)")
        if "A" in agg and K4_REF in agg and agg["A"]["config_id"] != agg[K4_REF]["config_id"]:
            add("alongside", "B", "A", "B / A at its own selected configuration (tuned A)")
    if best in agg:
        for m in ("C", "D", "H", "oracle", "A", "E", "F", "G"):
            if m != best and m in agg:
                add("alongside", m, best, "every other model / best data-only model")
    return out


def ratio_entry(agg, data, role, m1, m2, why, cell, group, n_boot, seed):
    sp = cell["split"]
    d = data.sp[sp]
    subj = _subj(data, group)
    gl = cell["groups"]
    b = E.bootstrap_ratio(_cut(agg[m1]["sse"][sp], subj, gl), _cut(agg[m2]["sse"][sp], subj, gl),
                          _cut(d["N"], subj, gl), n_boot, seed)
    l1, l2 = E.label(m1, agg), E.label(m2, agg)
    b.update(role=role, basis=why, model=m1, comparator=m2, model_label=l1, comparator_label=l2,
             model_config_id=agg[m1]["config_id"], comparator_config_id=agg[m2]["config_id"],
             subject_group=group, cell=cell["key"], cell_name=cell["name"], series=cell["series"],
             condition=cell["cond"], direction=cell["direction"],
             rmse_model=E.rmse(agg[m1]["sse"][sp], d["N"], subj=subj, groups=gl),
             rmse_comparator=E.rmse(agg[m2]["sse"][sp], d["N"], subj=subj, groups=gl),
             min_detectable_ratio=b["half_width"], reading=E.reading(b["ratio"], b["ci95"], l1, l2))
    return b


def compute_ratios(data, agg, cells, comps, n_boot, seed):
    return [ratio_entry(agg, data, role, m1, m2, why, c, g, n_boot, seed)
            for role, m1, m2, why in comps for g in GROUPS for c in cells if c["series"] in SERIES]


# --------------------------------------------------------------------------------------------
# (c) slopes
def _ols(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not np.isfinite(y).all():
        return math.nan, math.nan
    xc = x - x.mean()
    s = float(xc @ (y - y.mean()) / (xc @ xc))
    return s, float(y.mean() - s * x.mean())


def draw_counts(k, n_boot, seed):
    """Resample counts (n_boot, k): the subject draws of evaluate.bootstrap_ratio (same construction)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(n_boot, k))
    C = np.zeros((n_boot, k))
    np.add.at(C, (np.arange(n_boot)[:, None], draws), 1.0)
    return C


def _ln_rmse(e, n):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * np.log(e / (3.0 * n))


def _slopes_rows(ln_r, x):
    """OLS slopes of each row of ln_r (..., C) against x (C,); NaN where a row is not finite."""
    xc = x - x.mean()
    with np.errstate(invalid="ignore"):
        s = ((ln_r - ln_r.mean(axis=-1, keepdims=True)) @ xc) / (xc @ xc)
    return np.where(np.isfinite(ln_r).all(axis=-1), s, np.nan)


def slope_difference(agg, data, cells_by_key, m1, m2, series, direction, group, n_boot, seed):
    """Slope of ln(pooled RMSE) of m1 minus that of m2 over the condition values of the series, with the
    paired subject bootstrap of item 5(c): every resample of the subjects present gives both models'
    pooled RMSE per condition from the resampled subjects' summed squared errors and frames."""
    spec = SERIES[series]
    sp = spec["split"]
    x = np.asarray(spec["values"], dtype=np.float64)
    subj = _subj(data, group)
    gls = [cells_by_key[cell_key(series, v, direction)]["groups"] for v in spec["values"]]
    s1, s2, N = (_cut(a, subj, None) for a in (agg[m1]["sse"][sp], agg[m2]["sse"][sp], data.sp[sp]["N"]))
    e1 = np.stack([s1[:, :, gl].sum(axis=(1, 2, 3)) for gl in gls], axis=1)      # (S, C) SSE
    e2 = np.stack([s2[:, :, gl].sum(axis=(1, 2, 3)) for gl in gls], axis=1)
    n = np.stack([N[:, :, gl].sum(axis=(1, 2)) for gl in gls], axis=1)          # (S, C) frames
    present = n.sum(axis=1) > 0
    e1, e2, n = e1[present], e2[present], n[present]
    k = int(present.sum())
    names = [s for s, p in zip(np.array(data.subject_names)[subj] if subj is not None else data.subject_names,
                               present) if p]
    res = dict(series=series, direction=direction, subject_group=group, model=m1, comparator=m2,
               model_label=E.label(m1, agg), comparator_label=E.label(m2, agg), x=x.tolist(),
               x_unit=spec["unit"], n_subjects=k, subjects=names, n_boot=int(n_boot), seed=int(seed))
    if k == 0:
        return dict(res, slope_model=math.nan, slope_comparator=math.nan, difference=math.nan,
                    ci95=[math.nan, math.nan], n_boot_finite=0)
    sl1 = float(_slopes_rows(_ln_rmse(e1.sum(axis=0), n.sum(axis=0)), x))
    sl2 = float(_slopes_rows(_ln_rmse(e2.sum(axis=0), n.sum(axis=0)), x))
    C = draw_counts(k, n_boot, seed)
    cn = C @ n
    b1 = _slopes_rows(_ln_rmse(C @ e1, cn), x)
    b2 = _slopes_rows(_ln_rmse(C @ e2, cn), x)
    diff = b1 - b2
    fin = np.isfinite(diff)
    ci = [float(np.percentile(diff[fin], 2.5)), float(np.percentile(diff[fin], 97.5))] if fin.any() \
        else [math.nan, math.nan]
    return dict(res, slope_model=sl1, slope_comparator=sl2, difference=sl1 - sl2, ci95=ci,
                half_width=(ci[1] - ci[0]) / 2 if _isfin(ci[0]) else math.nan, n_boot_finite=int(fin.sum()))


def _hold_key(k2):
    """None when the outcome rules of item 5(d) after K2-A7 (and the reading of item 5(c)) apply; else the
    key of HOLD: 'k2_fail' (K2-A7 fails: 'report and stop') or 'k2_na' (K2-A7 not available)."""
    p2 = (k2 or {}).get("pass")
    if p2 is False:
        return "k2_fail"
    if p2 is None:
        return "k2_na"
    return None


def slope_reading(d, Gf):
    """(item 5(c) condition met, or None where no rule is applied; text): the reading of one slope difference
    under items 5(c) and 5(d), given the gate verdicts of the final evaluation Gf.  Item 5(c) reads only the
    ramp differences of all 22 subjects; K2-A7 failing (or not available) stops every reading (item 5(d));
    with K3-A7 failing, a difference that meets item 5(c) is reported with the wording of item 5(d)."""
    met, state = _diff_state(d["difference"], d["ci95"])
    if d["subject_group"] != "all":
        return None, f"{state} (validation subjects: not specified by item 5(c))"
    if d["series"] != "ramp":
        return None, (f"{state}; item 5(c) gives no reading rule for the height slope (reported too)"
                      if met is not None else "not available")
    if met is None:
        return None, "not available"
    hk = _hold_key(Gf.get("K2"))
    if hk:
        return None, f"{state}; {HOLD[hk][0]}"
    if not met:
        return False, f"{state}: item 5(c) not met"
    if (Gf.get("K3") or {}).get("pass") is False:
        return True, (f"{state}: item 5(c) met; K3-A7 fails, so item 5(d) applies: reported as \"{RULE_5D_SLOPE}\" "
                      f"({HYPOTHESIS})")
    return True, f"{state}: item 5(c) met, reported as \"{RULE_5C}\""


def _diff_state(diff, ci):
    """(negative with the CI below 0?, factual description of the CI relative to 0)."""
    lo, hi = ci if ci else (math.nan, math.nan)
    if not (_isfin(diff) and _isfin(lo) and _isfin(hi)):
        return None, "not available"
    if lo <= 0.0 <= hi:
        state = "the 95 % CI includes 0"
        met = False
    elif hi < 0.0 and diff < 0.0:
        state = "negative, 95 % CI below 0"
        met = True
    elif lo > 0.0:
        state = "positive, 95 % CI above 0"
        met = False
    else:
        state = "the CI excludes 0 on the other side of the observed difference (inconsistent bootstrap)"
        met = False
    return met, state


def compute_slopes(curves, agg, models, groups=GROUPS):
    out = []
    for g in groups:
        for series, spec in SERIES.items():
            x = np.asarray(spec["values"], dtype=np.float64)
            for dirn in DIRECTIONS:
                for m in models:
                    y = np.array([curves[g][m][cell_key(series, v, dirn)]["all"]["rmse"]["pooled"]
                                  for v in spec["values"]], dtype=np.float64)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        ly = np.where(y > 0, np.log(np.where(y > 0, y, 1.0)), np.nan)
                    s, icpt = _ols(x, ly)
                    out.append(dict(subject_group=g, series=series, direction=dirn, model=m,
                                    model_label=E.label(m, agg), x=x.tolist(), x_unit=spec["unit"],
                                    rmse=y.tolist(), ln_rmse=ly.tolist(), slope=s, intercept=icpt,
                                    basis=_slope_basis(g, series)))
    return out


def _slope_basis(group, series):
    if group != "all":
        return "validation subjects: not specified by item 5(c) (descriptive)"
    return "item 5(c)" if series == "ramp" else "item 5(c), stairs: the slope over height is reported too"


# --------------------------------------------------------------------------------------------
# agreement with the final evaluate.py output and completeness of the runs
def build_check(runs, data):
    """Per usable run, the dataset build it records (config.json 'dataset_created', written by train.py and,
    since A9 item 6(a), by train_sklearn.py; metrics.json is read too, but no trainer writes the stamp there,
    A9 correction item 4) against this dataset's meta.json created time; for kernel-ridge runs the input
    width metrics.json records (krr.n_features) against this dataset's feature count.  evaluate.load_run has
    already excluded runs whose config.json records another build or none ('wrong_dataset', A9 item 6(b)),
    so with the current trainers 'other' can only come from the input width, and 'unstamped' stays empty.
    Returns (runs of another build, [(run, text)]; runs that record no build, [text])."""
    created = data.meta.get("created")
    nfeat = len(data.meta.get("feature_names") or []) or None
    other, unstamped = [], []
    for r in runs:
        if not r.ok:
            continue
        stamps = sorted({str(src["dataset_created"]) for src in (r.config, r.metrics)
                         if isinstance(src, dict) and src.get("dataset_created")})
        width = None
        krr = r.metrics.get("krr") if isinstance(r.metrics, dict) else None
        if isinstance(krr, dict) and krr.get("n_features") is not None:
            try:
                width = int(krr["n_features"])
            except (TypeError, ValueError):
                width = None
        why = []
        if any(s != created for s in stamps):
            why.append(f"records dataset_created {', '.join(stamps)}")
        if width is not None and nfeat and width != nfeat:
            why.append(f"kernel ridge fitted on {width} input features, this dataset has {nfeat}")
        if why:
            other.append((r.name, "; ".join(why)))
        elif not stamps:
            unstamped.append(r.name + (f" (krr.n_features {width} = this dataset's input width)"
                                       if width is not None else ""))
    return other, unstamped


def _grid_text(g):
    return ", ".join(f"{m} {v.get('finished')}/{v.get('expected')}" for m, v in g.items())


def check_identity(Gf, agg, sel, runs, data, args):
    """Step 1, before evaluate.gates or any analysis of a test split runs: refuse unless the final evaluate.py
    output (Gf) belongs to this dataset build and these runs, stage 2 is complete (every aggregate has seeds 0, 1, 2),
    FINAL's stage-1 grid is complete and every usable run records this dataset build (each of the last three
    has an override flag).  Nothing in a refusal comes from a test split.  Returns (checked, info)."""
    if Gf.get("blinded"):
        raise Refuse(f"{args.gates} is a blind stage-1 output (evaluate.py --select-stage1); evaluate_a7.py needs "
                     "the final evaluation after stage 2")
    for k in ("best_data_only", "K2", "K3", "K4", "models", "selection", "dataset", "grid"):
        if k not in Gf:
            raise Refuse(f"{args.gates}: key {k!r} missing; not a final evaluate.py gates.json")
    probs, checked, info = [], [], {}
    ds = Gf.get("dataset") or {}
    if ds.get("created") != data.meta.get("created"):
        probs.append(f"dataset created {ds.get('created')!r} in the final evaluation, {data.meta.get('created')!r} "
                     "here")
    uf = ds.get("usable_frames") or {}
    for sp in E.SPLITS:
        if uf.get(sp) != data.sp[sp]["n"]:
            probs.append(f"usable {sp} frames: {uf.get(sp)} in the final evaluation, {data.sp[sp]['n']} here")
    checked.append("dataset created time and usable frames per split")
    if Gf.get("n_boot") != args.n_boot or Gf.get("seed") != args.seed:
        probs.append(f"the final evaluation used n_boot {Gf.get('n_boot')} seed {Gf.get('seed')}, this run --n-boot "
                     f"{args.n_boot} --seed {args.seed}")
    checked.append("--n-boot and --seed")
    fsel = {m: str(v.get("config_id") if isinstance(v, dict) else v) for m, v in (Gf.get("selection") or {}).items()}
    osel = {m: str(v["config_id"]) for m, v in sel.items()}
    if fsel != osel:
        probs.append(f"selection {fsel} in the final evaluation, {osel} here")
    checked.append("selected config_id per model")
    fm = Gf.get("models") or {}
    for m in sorted(set(fm) | set(agg), key=str):
        if m not in fm or m not in agg:
            probs.append(f"{m}: aggregate only {'in the final evaluation' if m in fm else 'here'}")
            continue
        for k in ("config_id", "seeds", "runs"):
            if fm[m].get(k) != agg[m][k]:
                probs.append(f"{m}: {k} {fm[m].get(k)} in the final evaluation, {agg[m][k]} here")
    checked.append("config_id, seeds and run names of every aggregate (A-H, oracle, A@B)")
    if K4_REF in agg and "B" in agg and agg[K4_REF]["config_id"] != agg["B"]["config_id"]:
        probs.append(f"A@B config {agg[K4_REF]['config_id']} is not B's {agg['B']['config_id']}")
    # comparators (A3 item 3) from the validation pooled RMSE only, as evaluate.gates chooses them
    vp = {m: E.rmse(agg[m]["sse"]["val"], data.sp["val"]["N"]) for m in agg if m in E.MODELS}
    for k, here in (("best_data_only", E._best(E.DATA_ONLY_POOL, vp)),
                    ("best_per_frame_data_only", E._best(E.PER_FRAME_POOL, vp))):
        fin = (Gf.get(k) or {}).get("model")
        if fin != here:
            probs.append(f"{k}: {fin} in the final evaluation, {here} from the validation RMSE here")
    checked.append("best data-only and best per-frame data-only model (validation pooled RMSE)")
    # completeness: stage 2 (A3 item 1; A7 item 4)
    expect = [m for m in E.MODELS if m in sel] + ([K4_REF] if "B" in sel else [])
    seed_dev = []
    for m in expect:
        if m not in agg:
            seed_dev.append(f"{E.label(m, agg)}: no usable run of the selected configuration")
            continue
        have = list(agg[m]["seeds"])
        if sorted(have) != list(EXPECTED_SEEDS):
            miss = [s for s in EXPECTED_SEEDS if s not in have]
            extra = [s for s in have if s not in EXPECTED_SEEDS]
            seed_dev.append(f"{E.label(m, agg)} ({agg[m]['config_id']}): seeds {', '.join(map(str, have))}"
                            + (f"; missing {_seeds_txt(miss)}" if miss else "")
                            + (f"; unexpected {_seeds_txt(extra)}" if extra else ""))
    checked.append("seeds 0, 1 and 2 of every selected configuration and of A at B's configuration (stage 2)")
    # completeness: the stage-1 grid of the final evaluation (and the one found here)
    fgrid = Gf.get("grid") or {}
    grid_inc = {m: g for m, g in fgrid.items() if isinstance(g, dict) and g.get("missing")}
    here = E.grid_status(runs)
    diff = sorted(m for m in set(fgrid) | set(here)
                  if not isinstance(fgrid.get(m), dict) or not isinstance(here.get(m), dict)
                  or (fgrid[m].get("finished"), list(fgrid[m].get("missing") or []))
                  != (here[m]["finished"], list(here[m]["missing"])))
    info["grid_final"], info["grid_here"], info["grid_differs"] = fgrid, here, diff
    checked.append("the final evaluation's stage-1 seed-0 grid (A7 item 4: 83 configurations)")
    # completeness: dataset build of every usable run (A8: the 15:41 UTC build was never trained on)
    other, unstamped = build_check(runs, data)
    info["build_other"], info["build_unstamped"] = other, unstamped
    checked.append("the dataset build recorded by every usable run")
    blocks = []
    if probs:
        blocks.append(("the final evaluation does not belong to these runs or this dataset build (rerun evaluate.py "
                       "--selection on the same results and dataset, or pass its gates.json)", probs))
    if seed_dev and not args.allow_missing_seeds:
        blocks.append(("stage 2 is not complete: A3 item 1 and A7 item 4 run seeds 0, 1 and 2 of every selected "
                       "configuration and of A at B's configuration, and no test-condition number is read before "
                       f"stage 2 is finished ({SEED_FLAG} overrides, for a stage-2 run that failed for good)",
                       seed_dev))
    if grid_inc and not args.allow_partial_grid:
        blocks.append(("the final evaluation's stage-1 seed-0 grid is incomplete (A7 item 4: the 83-configuration "
                       f"grid; {GRID_FLAG} overrides)",
                       [f"{m}: {g.get('finished')}/{g.get('expected')}; missing {', '.join(g.get('missing')[:8])}"
                        + (" ..." if len(g.get("missing")) > 8 else "") for m, g in grid_inc.items()]))
    if other and not args.allow_other_build:
        blocks.append((f"runs record another dataset build than this dataset (created {data.meta.get('created')}; "
                       f"{BUILD_FLAG} overrides)", [f"{n}: {w}" for n, w in other[:20]]
                       + ([f"... {len(other) - 20} more"] if len(other) > 20 else [])))
    if blocks:
        msg = ["evaluate_a7.py does not run (refused before evaluate.gates or any analysis of a test split; nothing "
               "here comes from a test split):"]
        for head, items in blocks:
            msg.append(f"  {head}:")
            msg += [f"    - {x}" for x in items]
        bad = _unusable(runs)
        if bad:
            msg.append("  unusable run directories (excluded by evaluate.load_run):")
            msg += [f"    - {x}" for x in bad[:40]] + ([f"    - ... {len(bad) - 40} more"] if len(bad) > 40 else [])
        raise Refuse("\n".join(msg))
    info["seed_deviations"] = seed_dev
    info["grid_incomplete"] = {m: dict(finished=g.get("finished"), expected=g.get("expected"),
                                       missing=list(g.get("missing") or [])) for m, g in grid_inc.items()}
    return checked, info


def _same(va, vb):
    if isinstance(va, list) or isinstance(vb, list):
        return (isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb)
                and all(_same(x, y) for x, y in zip(va, vb)))
    if isinstance(va, dict) or isinstance(vb, dict):
        return (isinstance(va, dict) and isinstance(vb, dict) and set(va) == set(vb)
                and all(_same(va[k], vb[k]) for k in va))
    if isinstance(va, (bool, str)) or isinstance(vb, (bool, str)) or (va is None and vb is None):
        return va == vb
    return _num_eq(va, vb)


def check_numbers(Gf, Gr, agg, data):
    """Step 2, after check_identity: the gate numbers and verdicts of the final evaluation (Gf) against those
    recomputed by evaluate.gates (Gr) from the same files, and the pooled RMSE per split, subset and seed of
    every aggregate against Gf['models'].  A refusal names the fields that differ, never a value."""
    bad, checked = [], []
    fields = {"K2": ("model", "ratio_val_subjects", "ratio_all_subjects", "ratio_test_secondary_val_subjects",
                     "rmse_val", "rmse_test_primary_val_subjects", "rmse_test_primary_all_subjects", "pass", "verdict",
                     "per_frame_model", "per_frame_ratio_val_subjects", "per_data_only_model"),
              "K3": ("comparator", "comparator_config_id", "ratio", "ci95", "ratio_unweighted", "ci95_unweighted",
                     "half_width", "pass", "pass_strict", "verdict", "n_subjects", "n_frames", "model_seeds",
                     "comparator_seeds"),
              "K4": ("comparator", "comparator_config_id", "ratio", "ci95", "ratio_unweighted", "ci95_unweighted",
                     "half_width", "pass", "pass_strict", "verdict", "n_subjects", "n_frames", "model_seeds",
                     "comparator_seeds")}
    for gate, fl in fields.items():
        a, b = Gf.get(gate) or {}, E._jsonable(Gr.get(gate) or {})
        for f in fl:
            if not _same(a.get(f), b.get(f)):
                bad.append(f"{gate}.{f}")
        checked.append(f"{gate}: " + ", ".join(fl))
    for part in ("secondary", "others"):
        fa, fb = Gf.get(part) or {}, E._jsonable(Gr.get(part) or {})
        for k in sorted(set(fa) | set(fb)):
            a, b = fa.get(k), fb.get(k)
            if (a is None) != (b is None):
                bad.append(f"{part}.{k} (present in only one)")
            elif a is not None and not all(_same(a.get(f), b.get(f)) for f in ("model", "comparator", "ratio", "ci95",
                                                                            "ratio_unweighted", "verdict")):
                bad.append(f"{part}.{k}")
        checked.append(f"{part}: every comparison (ratio, CI, unweighted ratio, reading)")
    fm = Gf.get("models") or {}
    for m in agg:
        f = fm.get(m) or {}
        diffs = []
        for sp in E.SPLITS:
            mine = {sub: E.rmse(agg[m]["sse"][sp], data.sp[sp]["N"], sub) for sub in E.SUBSETS}
            if not (_same((f.get("rmse") or {}).get(sp), E._jsonable(mine))
                    and _same((f.get("rmse_per_seed") or {}).get(sp), E._jsonable(agg[m]["per_seed"][sp]))):
                diffs.append(sp)
        if diffs:
            bad.append(f"models.{m} pooled RMSE ({', '.join(diffs)})")
    checked.append("pooled RMSE per split (all, stance, swing) and per seed of every aggregate")
    if bad:
        raise Refuse("the numbers of the final evaluation differ from those recomputed here from the same run "
                     "names (a pred or idx file changed after the final evaluation, or another evaluate.py "
                     "version); fields that differ (values not shown):\n  - " + "\n  - ".join(bad))
    return checked


def self_check(ratios, slope_diffs, Gf, curves, slopes, best, k2):
    """Internal consistency: the all-inclines / all-heights ratios equal K3-A7, K4-A7 and their stair
    counterparts in the final evaluation, and the K2 rows equal K2-A7 and its stair ratio there; the
    bootstrap slopes equal the curve slopes."""
    idx = {(r["model"], r["comparator"], r["subject_group"], r["cell"]): r for r in ratios}
    pairs = [("B", best, cell_key("ramp", None, "both"), Gf.get("K3")),
             ("B", K4_REF, cell_key("ramp", None, "both"), Gf.get("K4")),
             ("B", best, cell_key("stair", None, "both"), (Gf.get("secondary") or {}).get("K3_test_secondary")),
             ("B", K4_REF, cell_key("stair", None, "both"), (Gf.get("secondary") or {}).get("K4_test_secondary"))]
    done = []
    for m1, m2, k, g in pairs:
        r = idx.get((m1, m2, "all", k))
        if r is None or not g or g.get("ratio") is None:
            continue
        if not (_num_eq(r["ratio"], g["ratio"]) and all(_num_eq(x, y) for x, y in zip(r["ci95"], g["ci95"]))):
            raise RuntimeError(f"{m1}/{m2} {k}: {r['ratio']} {r['ci95']} differs from the final evaluation "
                               f"{g['ratio']} {g['ci95']}")
        done.append(f"{r['model_label']}/{r['comparator_label']} {k}")
    k2f = Gf.get("K2") or {}
    for r in k2:
        if r["model"] != best or r["subject_group"] != "val" or r["condition"] is not None or r["direction"] != "both":
            continue
        want = k2f.get("ratio_val_subjects") if r["series"] == "ramp" else k2f.get("ratio_test_secondary_val_subjects")
        if want is not None:
            if not _num_eq(r["ratio"], want):
                raise RuntimeError(f"K2 {r['series']} ratio {r['ratio']} differs from the final evaluation {want}")
            done.append(f"K2-A7 {r['series']} ratio of {best}")
    sl = {(s["subject_group"], s["series"], s["direction"], s["model"]): s["slope"] for s in slopes}
    for d in slope_diffs:
        for m, key in ((d["model"], "slope_model"), (d["comparator"], "slope_comparator")):
            ref = sl.get((d["subject_group"], d["series"], d["direction"], m))
            if not _num_eq(ref, d[key], 1e-9):
                raise RuntimeError(f"slope of {m} ({d['series']}, {d['direction']}, {d['subject_group']}): "
                                   f"{ref} from the curves, {d[key]} from the bootstrap code")
    return done


# --------------------------------------------------------------------------------------------
# (d) interpretation
def _gate_state(g):
    r, ci = g.get("ratio"), g.get("ci95") or [None, None]
    if not (_isfin(r) and _isfin(ci[0]) and _isfin(ci[1])):
        return "n/a"
    lo, hi = ci
    if lo <= 1.0 <= hi:
        return "ci_includes_1"
    if lo > 1.0:
        return "above" if r > 1.0 else "inconsistent"
    if r <= E.MARGIN:
        return "pass"
    return "below_margin" if r < 1.0 else "inconsistent"


def interpretation(Gf, slope_diffs, ratios, best, agg):
    """The rules of items 5(c) and 5(d) applied to the numbers: per rule the quoted text and, per gate or
    slope difference, the numbers, whether the rule's condition is met and the wording it prescribes.
    Item 5(d) 'K2-A7 fails -> ... report and stop': when K2-A7 fails (or is not available) every later rule
    is marked not applied (numbers kept, no condition evaluated, no wording).  Item 5(d) 'a slope difference
    with K3-A7 failing is reported as ...': with K3-A7 failing, a difference that meets item 5(c) gets that
    wording instead of the wording of item 5(c)."""
    k2, k3, k4 = Gf.get("K2") or {}, Gf.get("K3") or {}, Gf.get("K4") or {}
    gate = {"K3-A7": k3, "K4-A7": k4}
    hk = _hold_key(k2)
    p2, p3, p4 = k2.get("pass"), k3.get("pass"), k4.get("pass")

    def gtxt(g):
        if g.get("ratio") is None:
            return f"not available ({_vhead(g.get('verdict'))})"
        return (f"B/{g.get('comparator_label')} {E._f(g.get('ratio'), 3)}, 95 % CI {_ci(g.get('ci95'))}, MDR "
                f"{E._f(g.get('half_width'), 3)} (evaluate.py: {_vhead(g.get('verdict'))})")

    def chk(target, numbers, met, wording, note=None, wording_source=None):
        if hk:
            return dict(target=target, numbers=numbers, met=None, applied=False, status=HOLD[hk][1], note=None,
                        wording=None, wording_source=None)
        return dict(target=target, numbers=numbers, met=met, applied=True,
                    status="Not available" if met is None else ("**Met**" if met else "Not met"),
                    note=note if met else None, wording=wording if met else None,
                    wording_source=wording_source if met else None)

    rules = []
    rules.append(dict(id="K2", source="item 5(d)", rule=RULE_5D_STOP, checks=[dict(
        target=f"K2-A7 ({k2.get('model')})",
        numbers=(f"RMSE ratio {E._f(k2.get('ratio_val_subjects'), 3)}, threshold {E.K2_THRESHOLD} (evaluate.py: "
                 f"{_vhead(k2.get('verdict'))})"),
        met=None if p2 is None else (p2 is False), applied=True,
        status="Not available" if p2 is None else ("**Met**" if p2 is False else "Not met"), note=None,
        wording=WORD_5D_STOP if p2 is False else None)]))
    both = None if (p3 is None or p4 is None) else bool(p3 and p4)
    rules.append(dict(id="K3+K4", source="item 5(d)",
                      rule="K3-A7 and K4-A7 pass -> " + WORD_5D_HELPS + ".",
                      checks=[chk("K3-A7 and K4-A7", f"K3-A7 pass: {p3}; K4-A7 pass: {p4}", both, WORD_5D_HELPS)]))
    states = {n: _gate_state(g) for n, g in gate.items()}
    rules.append(dict(id="CI", source="item 5(d)", rule="a CI including 1.0 -> no detectable advantage, with the MDR.",
                      checks=[chk(n, gtxt(gate[n]), None if st == "n/a" else st == "ci_includes_1",
                                  f"no detectable advantage (MDR {E._f(gate[n].get('half_width'), 3)})")
                              for n, st in states.items()]))
    rules.append(dict(id="above", source="item 5(d)",
                      rule="a ratio above 1.0 with the CI excluding 1.0 -> " + WORD_5D_HURTS + ".",
                      checks=[chk(n, gtxt(gate[n]), None if st == "n/a" else st == "above", WORD_5D_HURTS)
                              for n, st in states.items()]))
    gaps = []
    if hk == "k2_na":
        gaps.append("K2-A7 is not available, so the first outcome of item 5(d) cannot be checked; no other outcome of "
                    "item 5(d) and no reading of item 5(c) is applied")
    if not hk:
        for n, st in states.items():
            if st == "below_margin":
                gaps.append(f"{n}: the CI lies below 1.0 but the ratio is above {E.MARGIN:.2f}; item 5(d) names no "
                            "outcome for this case (evaluate.py's verdict stands as written)")
            if st == "inconsistent":
                gaps.append(f"{n}: the CI and the observed ratio lie on different sides of 1.0; item 5(d) names no "
                            "outcome for this case")
        case = {"pass": "pass", "ci_includes_1": "CI including 1.0",
                "above": "ratio above 1.0 with the CI excluding 1.0",
                "below_margin": "CI below 1.0 with the ratio above 0.90",
                "inconsistent": "CI and ratio on different sides of 1.0", "n/a": "not available"}
        if states["K3-A7"] != states["K4-A7"]:
            gaps.append(f"K3-A7 and K4-A7 fall under different cases (K3-A7: {case[states['K3-A7']]}; K4-A7: "
                        f"{case[states['K4-A7']]}); item 5(d) takes K3-A7 together with K4-A7 as the answer and names "
                        "the outcome for both passing, not for this combination")
    checks, met_any = [], []
    for d in slope_diffs:
        if d["subject_group"] != "all" or d["series"] != "ramp":
            continue
        met, state = _diff_state(d["difference"], d["ci95"])
        dn = "both directions pooled" if d["direction"] == "both" else d["direction"]
        used = (f"; {d['n_boot_finite']} of {d['n_boot']} resamples" if d.get("n_boot_finite") is not None
                and d.get("n_boot") is not None else "")
        numbers = (f"slope B {_fs(d['slope_model'])}, {d['comparator_label']} {_fs(d['slope_comparator'])} 1/deg; "
                   f"difference {_fs(d['difference'])}, 95 % CI {_ci(d['ci95'], 4, signed=True)} ({state}{used})")
        if met and p3 is False:
            checks.append(chk(f"B minus {d['comparator_label']}, {dn}", numbers, met,
                              f"{RULE_5D_SLOPE} ({HYPOTHESIS})",
                              note="K3-A7 fails, so the wording of item 5(d) (rule 6) replaces that of item 5(c)",
                              wording_source="item 5(d), replacing item 5(c)"))
        else:
            checks.append(chk(f"B minus {d['comparator_label']}, {dn}", numbers, met, RULE_5C))
        if met:
            met_any.append(d)
    rules.append(dict(id="5(c)", source="item 5(c)",
                      rule=("A negative difference whose CI excludes 0 is reported as \"" + RULE_5C + "\"; the slope "
                            "describes the curve and is not a gate."), checks=checks))
    applies = bool(met_any) and p3 is False
    num = (f"slope differences meeting item 5(c): {len(met_any)}"
           + (" (" + "; ".join(f"versus {d['comparator_label']}, {d['direction']}" for d in met_any) + ")"
              if met_any else "") + f"; K3-A7: {_vhead(k3.get('verdict'))}")
    below = []
    if applies and not hk:
        comps = {d["comparator"] for d in met_any}
        for r in ratios:
            if (r["role"] == "5(b)" and r["comparator"] in comps and r["subject_group"] == "all"
                    and r["series"] == "ramp" and r["condition"] is not None and _isfin(r["ci95"][1])
                    and r["ci95"][1] < 1.0):
                below.append(f"{r['model_label']}/{r['comparator_label']} {r['cell_name']} {E._f(r['ratio'], 3)} "
                             f"{_ci(r['ci95'])}")
        num += ("; item 5(b) ratios (all subjects, per incline and per incline x direction) of B against the same "
                "comparators with the 95 % CI below 1.0: " + ("; ".join(below) if below else "none"))
    rules.append(dict(id="slope+K3", source="item 5(d)",
                      rule=("a slope difference with K3-A7 failing is reported as \"" + RULE_5D_SLOPE + "\", "
                            + HYPOTHESIS + "."),
                      checks=[chk("slope differences with K3-A7", num, None if p3 is None else applies,
                                  f"{RULE_5D_SLOPE} ({HYPOTHESIS})")]))
    if applies and below and not hk:
        gaps.append("the wording of item 5(d) for a slope difference with K3-A7 failing says 'not better at any "
                    "incline tested', but item 5(b) ratios with the 95 % CI below 1.0 exist (listed in rule 6); the "
                    "wording is applied as written and those ratios are reported next to it")
    if hk == "k2_fail":
        answer = (f"K2-A7 fails ({_vhead(k2.get('verdict'))}): under item 5(d) the shift is too small to test; report "
                  "and stop. The numbers of items 5(a)-(c) are reported as computed; no other outcome of item 5(d) "
                  "and no reading of item 5(c) is applied (rules 2-6: not applied).")
    elif hk == "k2_na":
        answer = ("K2-A7 is not available, so item 5(d) cannot be applied: the numbers of items 5(a)-(c) are reported "
                  "without any outcome of item 5(d) or reading of item 5(c).")
    else:
        answer = ("The experiment's answer to \"does the physics layer help under a condition shift\" is K3-A7 "
                  "together with K4-A7 (pooled over the inclines), item 5(d); the curves and slopes say how the "
                  "error grows.")
    outcomes = [f"{ch.get('wording_source') or rl['source']} [{ch['target']}]: \"{ch['wording']}\""
                for rl in rules for ch in rl["checks"] if ch.get("applied") and ch.get("met") and ch.get("wording")]
    return dict(rules=rules, gaps=gaps, answer=answer, hold=HOLD[hk][0] if hk else None, outcomes=outcomes)


# --------------------------------------------------------------------------------------------
# writers
def _csv_text(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else ((repr(float(v)) if math.isfinite(float(v)) else "")
                                          if isinstance(v, (float, np.floating)) else
                                          (("true" if v else "false") if isinstance(v, (bool, np.bool_)) else v))
                    for v in r])
    return buf.getvalue()


def _cond(c):
    return "all" if c["cond"] is None else format(float(c["cond"]), "g")


def curves_rows(data, agg, models, cells, curves, joints, cinfo):
    head = ["subject_group", "model", "model_label", "config_id", "seeds", "series", "split", "condition",
            "unit", "direction", "cell", "subset", "measure", "joint", "value", "n_frames", "n_subjects"]
    rows = []
    for g in GROUPS:
        for m in models:
            for c in cells:
                unit = SERIES[c["series"]]["unit"] if c["series"] in SERIES else \
                    ("deg" if c["series"] == "reference" else "")
                for sub in E.SUBSETS:
                    v = curves[g][m][c["key"]][sub]
                    for meas in ("rmse", "nrmse"):
                        for jn in ("pooled",) + tuple(joints):
                            rows.append([g, m, E.label(m, agg), agg[m]["config_id"],
                                         " ".join(str(s) for s in agg[m]["seeds"]), c["series"], c["split"],
                                         _cond(c), unit, c["direction"], c["name"], sub, meas, jn, v[meas][jn],
                                         v["n_frames"], v["n_subjects"]])
    return head, rows


def appendix_rows(agg, models, cells, curves, joints):
    hj = ["subject_group", "model_label", "series", "condition", "direction", "cell", "n_frames", "n_subjects"] + \
        [f"rmse_{j}" for j in joints] + ["rmse_pooled"] + [f"nrmse_{j}" for j in joints] + ["nrmse_pooled"]
    hs = ["subject_group", "model_label", "series", "condition", "direction", "cell", "n_stance", "n_swing"]
    for sub in ("stance", "swing"):
        hs += [f"rmse_{sub}_{j}" for j in ("pooled",) + tuple(joints)]
    hs += ["nrmse_stance_pooled", "nrmse_swing_pooled"]
    rj, rs = [], []
    for g in GROUPS:
        for m in models:
            for c in cells:
                v = curves[g][m][c["key"]]
                a = v["all"]
                base = [g, E.label(m, agg), c["series"], _cond(c), c["direction"], c["name"]]
                rj.append(base + [a["n_frames"], a["n_subjects"]] + [a["rmse"][j] for j in joints]
                          + [a["rmse"]["pooled"]] + [a["nrmse"][j] for j in joints] + [a["nrmse"]["pooled"]])
                rs.append(base + [v["stance"]["n_frames"], v["swing"]["n_frames"]]
                          + [v["stance"]["rmse"][j] for j in ("pooled",) + tuple(joints)]
                          + [v["swing"]["rmse"][j] for j in ("pooled",) + tuple(joints)]
                          + [v["stance"]["nrmse"]["pooled"], v["swing"]["nrmse"]["pooled"]])
    return (hj, rj), (hs, rs)


def ratio_rows(ratios):
    head = ["role", "basis", "comparison", "model", "comparator", "model_config_id", "comparator_config_id",
            "subject_group",
            "series", "condition", "direction", "cell", "n_subjects", "n_frames", "rmse_model", "rmse_comparator",
            "ratio", "ci_lo", "ci_hi", "mdr", "ratio_unweighted", "ci_lo_unweighted", "ci_hi_unweighted",
            "reading", "n_boot", "seed"]
    rows = []
    for r in ratios:
        rows.append([r["role"], r["basis"], f"{r['model_label']} / {r['comparator_label']}", r["model"],
                     r["comparator"],
                     r["model_config_id"], r["comparator_config_id"], r["subject_group"], r["series"],
                     "all" if r["condition"] is None else format(float(r["condition"]), "g"), r["direction"],
                     r["cell_name"], r["n_subjects"], r["n_frames"], r["rmse_model"], r["rmse_comparator"],
                     r["ratio"], r["ci95"][0], r["ci95"][1], r["half_width"], r["ratio_unweighted"],
                     r["ci95_unweighted"][0], r["ci95_unweighted"][1], r["reading"], r["n_boot"], r["seed"]])
    return head, rows


def slope_rows(slopes, diffs):
    head = ["kind", "basis", "subject_group", "series", "x_unit", "direction", "model", "comparator", "slope",
            "intercept", "comparator_slope", "difference", "ci_lo", "ci_hi", "n_subjects", "n_boot", "seed",
            "n_boot_finite", "item_5c_met", "reading_items_5c_5d", "x", "rmse", "ln_rmse"]
    rows = []
    for s in slopes:
        rows.append(["slope", s["basis"], s["subject_group"], s["series"], s["x_unit"], s["direction"],
                     s["model_label"], "", s["slope"], s["intercept"], None, None, None, None, None, None, None,
                     None, None, "", " ".join(format(v, "g") for v in s["x"]),
                     " ".join(repr(float(v)) for v in s["rmse"]), " ".join(repr(float(v)) for v in s["ln_rmse"])])
    for d in diffs:
        rows.append(["difference (model minus comparator)", d["basis"], d["subject_group"], d["series"], d["x_unit"],
                     d["direction"], d["model_label"], d["comparator_label"], d["slope_model"], None,
                     d["slope_comparator"], d["difference"], d["ci95"][0], d["ci95"][1], d["n_subjects"],
                     d["n_boot"], d["seed"], d["n_boot_finite"], d["rule_met"], d["rule_text"],
                     " ".join(format(v, "g") for v in d["x"]), "", ""])
    return head, rows


def k2_rows(k2):
    head = ["model", "best_data_only", "subject_group", "series", "condition", "direction", "cell", "n_frames",
            "rmse_cell", "rmse_val_subjects_val_frames", "ratio"]
    return head, [[r["model"], r["best_data_only"], r["subject_group"], r["series"],
                   "all" if r["condition"] is None else format(float(r["condition"]), "g"), r["direction"],
                   r["cell_name"], r["n_frames"], r["rmse"], r["rmse_val"], r["ratio"]] for r in k2]


# --------------------------------------------------------------------------------------------
# figures
def make_figures(data, agg, models, curves, best):
    """curves_ramp.png and curves_stair.png (Agg).  Emphasis: B, the best data-only model and A@B in the
    first three categorical slots with distinct markers; the other selected models in gray; the oracle
    (RMSE about 0) is not drawn.  Rendered in memory: returns (status text, {file name: PNG bytes},
    [texts drawn]); nothing is written here, and the texts are checked with every other output."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
    except Exception as e:  # noqa: BLE001
        return f"matplotlib could not be imported ({type(e).__name__}: {e}); no figures written", {}, []
    hl = []
    if "B" in agg:
        hl.append(("B", "B, hard-ID PINN"))
    if best in agg:
        hl.append((best, f"{best}, best data-only model"))
    if K4_REF in agg and not (best in agg and agg[best]["runs"] == agg[K4_REF]["runs"]):
        same_a = "A" in agg and agg["A"]["runs"] == agg[K4_REF]["runs"]
        hl.append((K4_REF, f"{E.label(K4_REF, agg)} (A at B's configuration; K4 reference"
                           + ("; also A's own selection)" if same_a else ")")))
    hl_models = [m for m, _ in hl]
    gray = [m for m in models if m not in hl_models and m != "oracle"
            and not any(agg[m]["runs"] == agg[h]["runs"] for h in hl_models)]
    pngs, texts = {}, []
    for series, spec in SERIES.items():
        xs = list(spec["values"])
        fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.9), sharex=True, sharey=True)
        fig.patch.set_facecolor(SURFACE)
        ys_all = []
        for gi, g in enumerate(GROUPS):
            for di, dirn in enumerate(DIRECTIONS):
                ax = axes[gi][di]
                ax.set_facecolor(SURFACE)
                for m in gray + hl_models:
                    ys = [curves[g][m][cell_key(series, v, dirn)]["all"]["rmse"]["pooled"] for v in xs]
                    y0 = curves[g][m][REF_KEY]["all"]["rmse"]["pooled"]
                    if not all(_isfin(y) and y > 0 for y in ys + [y0]):
                        continue
                    ys_all += ys + [y0]
                    if m in hl_models:
                        col, mk = HL_STYLE[hl_models.index(m)]
                        ax.plot(xs, ys, color=col, lw=2.0, marker=mk, ms=6.5, mec=SURFACE, mew=1.2, zorder=4,
                                solid_joinstyle="round", solid_capstyle="round")
                        ax.plot([0.0], [y0], ls="none", marker=mk, ms=7, mfc=SURFACE, mec=col, mew=1.8, zorder=4)
                    else:
                        ax.plot(xs, ys, color=MUTED, lw=1.0, alpha=0.7, zorder=2, solid_joinstyle="round")
                        ax.plot([0.0], [y0], ls="none", marker="o", ms=3.5, color=MUTED, alpha=0.7, zorder=2)
                ax.set_yscale("log")
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                for side in ("left", "bottom"):
                    ax.spines[side].set_color(AXIS)
                    ax.spines[side].set_linewidth(0.8)
                ax.tick_params(colors=INK2, labelsize=8, length=0)
                ax.grid(True, which="major", color=GRID, lw=0.8, ls="-")
                ax.set_axisbelow(True)
                if gi == 0:
                    t = {"both": "both directions pooled", "ascent": "ascent", "descent": "descent"}[dirn]
                    ax.set_title(t, loc="left", fontsize=10, color=INK)
                    texts.append(t)
                if di == 0:
                    t = (f"all {data.n_subj} subjects" if g == "all" else "validation subjects (4)") + \
                        "\npooled RMSE (N m/kg, log scale)"
                    ax.set_ylabel(t, fontsize=9, color=INK2)
                    texts.append(t)
                if gi == 1:
                    t = f"{spec['axis']}; 0 = level-ground walk reference"
                    ax.set_xlabel(t, fontsize=9, color=INK2)
                    texts.append(t)
        if ys_all:
            lo, hi = min(ys_all), max(ys_all)
            cand = [0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08,
                    0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]
            ticks = [t for t in cand if lo / 1.08 <= t <= hi * 1.08]
            if len(ticks) > 7:
                ticks = ticks[::2]
            if len(ticks) < 2:
                ticks = [lo, hi]
            ax0 = axes[0][0]
            ax0.set_ylim(lo / 1.12, hi * 1.12)
            ax0.yaxis.set_major_locator(FixedLocator(ticks))
            ax0.yaxis.set_minor_locator(NullLocator())
            ax0.yaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        xt = [0.0] + xs
        xl = ["0\nref."] + [f"{v:.1f}".rstrip("0").rstrip(".") for v in xs]
        ax0 = axes[0][0]
        ax0.xaxis.set_major_locator(FixedLocator(xt))
        ax0.xaxis.set_major_formatter(FixedFormatter(xl))
        ax0.set_xlim(-0.06 * xs[-1], xs[-1] * 1.04)
        handles = [Line2D([], [], color=HL_STYLE[i][0], marker=HL_STYLE[i][1], lw=2, ms=6.5, mec=SURFACE)
                   for i in range(len(hl))]
        labels = [lab for _, lab in hl]
        if gray:
            handles.append(Line2D([], [], color=MUTED, lw=1, alpha=0.7))
            labels.append("other selected models: " + ", ".join(E.label(m, agg) for m in gray))
        handles.append(Line2D([], [], ls="none", marker="o", ms=7, mfc=SURFACE, mec=INK2, mew=1.6))
        labels.append("0: level-ground 'walk', validation subjects (hollow)")
        leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.062, 0.932), ncol=3, frameon=False,
                         fontsize=9, handlelength=2.4, columnspacing=2.2)
        for t in leg.get_texts():
            t.set_color(INK)
        title = (f"Pooled RMSE against {spec['what']}: {'ramps (test_primary)' if series == 'ramp' else 'stairs (test_secondary)'}"
                 ", selected models, MSE averaged over seeds")
        sub = (f"Validation subjects: {', '.join(s for s, v in zip(data.subject_names, data.val_subj_mask) if v)}. "
               "Oracle not drawn (RMSE about 0). Values: curves.csv and curves.md (PRE_SPEC.md Amendment A7 item 5(a)).")
        fig.text(0.062, 0.975, title, fontsize=12.5, color=INK, weight="semibold", va="top")
        fig.text(0.062, 0.948, sub, fontsize=9, color=INK2, va="top")
        texts += [title, sub] + labels + xl
        fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.085, wspace=0.06, hspace=0.12)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, facecolor=SURFACE)
        plt.close(fig)
        pngs[f"curves_{series}.png"] = buf.getvalue()
    return f"matplotlib {matplotlib.__version__} (Agg)", pngs, texts


# --------------------------------------------------------------------------------------------
# markdown
def _roles(agg, best, best_pf):
    out = {}
    for m in agg:
        r = []
        if m == "B":
            r.append("hard-ID PINN")
        if m == best:
            r.append("best data-only")
        if m == best_pf and best_pf != best:
            r.append("best per-frame data-only")
        if m == K4_REF:
            r.append("K4 reference (A at B's configuration)")
        if m == "A" and K4_REF in agg and agg["A"]["config_id"] == agg[K4_REF]["config_id"]:
            r.append("its configuration is B's (= A@B)")
        out[m] = "; ".join(r)
    return out


def _curve_table(agg, models, roles, curves, cinfo, series, group, direction):
    spec = SERIES[series]
    keys = [REF_KEY] + [cell_key(series, v, direction) for v in spec["values"]] + [cell_key(series, None, direction)]
    head = ["model", "role", "0 (ref.)"] + [f"{v:g} {spec['unit']}" for v in spec["values"]] + [spec["every"]]
    rows = [["frames (subjects)", ""] + [f"{cinfo[group][k]['n_frames']} ({len(cinfo[group][k]['subjects'])})"
                                         for k in keys]]
    for m in models:
        rows.append([E.label(m, agg), roles.get(m, "")] + [
            f"{_fx(curves[group][m][k]['all']['rmse']['pooled'])} "
            f"({_fx(curves[group][m][k]['all']['nrmse']['pooled'], 2)})" for k in keys])
    return E.md_table(head, rows)


def _ratio_table(ridx, cells_by_key, m1, m2, series):
    spec = SERIES[series]
    head = ["cell", "subjects (all)", "frames (all subjects)", "ratio (all subjects)", "95 % CI", "MDR",
            "reading (all subjects)", "subjects (validation)", "frames (validation subjects)",
            "ratio (validation subjects)", "95 % CI", "MDR"]
    rows = []
    for v in list(spec["values"]) + [None]:
        for dirn in DIRECTIONS:
            k = cell_key(series, v, dirn)
            ra, rv = ridx.get((m1, m2, "all", k)), ridx.get((m1, m2, "val", k))
            if ra is None:
                continue
            rows.append([cells_by_key[k]["name"], ra["n_subjects"], ra["n_frames"], _fx(ra["ratio"], 3),
                         _ci(ra["ci95"]), E._f(ra["half_width"], 3), ra["reading"],
                         rv["n_subjects"] if rv else "n/a", rv["n_frames"] if rv else "n/a",
                         _fx(rv["ratio"], 3) if rv else "n/a", _ci(rv["ci95"]) if rv else "n/a",
                         E._f(rv["half_width"], 3) if rv else "n/a"])
    return E.md_table(head, rows)


def _overrides_lines(c):
    """The override flags in effect and what they let through (top of curves.md)."""
    a, info = c["args"], c["identity"]
    out = []
    if a.allow_missing_seeds:
        out.append(f"{SEED_FLAG}: " + ("; ".join(info["seed_deviations"]) if info["seed_deviations"]
                                       else "given, not needed (every aggregate has seeds 0, 1 and 2)"))
    if a.allow_partial_grid:
        inc = info["grid_incomplete"]
        out.append(f"{GRID_FLAG}: " + ("the final evaluation's stage-1 seed-0 grid is incomplete: "
                                       + "; ".join(f"{m} {g['finished']}/{g['expected']}" for m, g in inc.items())
                                       if inc else "given, not needed (complete stage-1 grid)"))
    if a.allow_other_build:
        oth = info["build_other"]
        out.append(f"{BUILD_FLAG}: " + (f"{len(oth)} run(s) record another dataset build: "
                                        + "; ".join(f"{n} ({w})" for n, w in oth[:10])
                                        + (" ..." if len(oth) > 10 else "")
                                        if oth else "given, not needed (no run records another build)"))
    return out


def build_md(ctx):
    c = ctx
    data, agg, models, roles = c["data"], c["agg"], c["models"], c["roles"]
    best, best_pf = c["best"], c["best_pf"]
    info = c["identity"]
    L = []
    L.append("# Amendment A7: error against incline and stair height (item 5(a)-(d))\n")
    L.append(f"Generated {c['now']} by evaluate_a7.py. Dataset `{data.ds}` (created {data.meta.get('created')}, "
             f"split definition version {data.split_version}; usable frames: "
             + ", ".join(f"{sp} {data.sp[sp]['n']}" for sp in E.SPLITS) + "). Results: "
             + ", ".join(f"`{os.path.abspath(r)}`" for r in c["args"].results)
             + f". Stored selection `{os.path.abspath(c['args'].selection)}`; final evaluation "
             f"`{c['gates_path']}` (evaluate.py).\n")
    pv = c["provenance"]
    L.append("Code (A8 item 5(a): the time of evaluate_a7.py's last change): "
             + "; ".join(f"{n} modified {v['modified_utc']}, sha256 {v['sha256'][:16]}" if "sha256" in v
                         else f"{n}: {v.get('error')}" for n, v in pv.items())
             + " (full hashes in results_a7.json).\n")
    ov = _overrides_lines(c)
    if ov:
        L.append("**Overrides in effect** (outside the plan of A3 item 1 and A7 items 4 and 8; the results below "
                 "include what they let through):\n")
        for x in ov:
            L.append(f"- {x}")
        L.append("")
    L.append("Secondary analyses of PRE_SPEC.md Amendment A7 item 5(a)-(c), fixed before any A7 run: descriptive, "
             "without multiplicity adjustment; the slopes describe the curves and are not a gate. Every number "
             "is recomputed from pred_*.npy and idx_*.npy against Y.npy over usable frames (valid, finite "
             "target), in N m/kg (model mass), from the per-subject squared errors per cell averaged over the "
             "seeds of each selected configuration (A3 items 1 and 5). nRMSE = RMSE / RMS of the target over "
             "the same frames.\n")
    # ---- models
    L.append("## Models, seeds and runs\n")
    rows = []
    for m in models:
        a = agg[m]
        miss = [s for s in EXPECTED_SEEDS if s not in a["seeds"]]
        rows.append([E.label(m, agg), E.MODEL_DESC.get(m, ""), roles.get(m, ""), a["config_id"],
                     ", ".join(str(s) for s in a["seeds"]), ", ".join(str(s) for s in miss) or "none"])
    L.append(E.md_table(["model", "description", "role", "config_id", "seeds used",
                         "missing seeds (expected 0, 1, 2)"], rows))
    nm = [m for m in E.MODELS if m not in agg]
    if nm:
        L.append(f"\nNo usable selected run (not in any table): {', '.join(nm)}.")
    L.append(f"\nComparators, from the final evaluation and recomputed here from the same runs (they agree): "
             f"best data-only model (lowest validation pooled RMSE among {', '.join(E.DATA_ONLY_POOL)}, A3 item 3) "
             f"**{best or 'n/a'}**; best per-frame data-only model ({', '.join(E.PER_FRAME_POOL)}) "
             f"{best_pf or 'n/a'}; K4 reference A@B = model A at B's selected configuration "
             + (f"{agg[K4_REF]['config_id']} (seeds {', '.join(str(s) for s in agg[K4_REF]['seeds'])})."
                if K4_REF in agg else "not available.") + "\n")
    gf = info["grid_final"]
    inc = info["grid_incomplete"]
    inc_txt = "; ".join(f"{m} missing {', '.join(g['missing'][:8])}" + (" and more" if len(g["missing"]) > 8 else "")
                        for m, g in inc.items())
    L.append("Stage-1 seed-0 grid of the final evaluation (finished / configurations): " + _grid_text(gf) + "."
             + (" **Incomplete**: " + inc_txt + "." if inc else " Complete.")
             + (" The run directories found here give a different grid ("
                + _grid_text({m: info["grid_here"][m] for m in info["grid_differs"] if m in info["grid_here"]})
                + "); the selection and every aggregate agree with the final evaluation." if info["grid_differs"]
                else "") + "\n")
    unst, oth = info["build_unstamped"], info["build_other"]
    L.append(f"Dataset build (created {data.meta.get('created')}): "
             + ("every usable run records this build" if not unst and not oth else
                "every usable run that records a build records this one"
                + (f", except the {len(oth)} listed under the overrides" if oth else "")
                + (f"; {len(unst)} usable run(s) record no build (not expected since A9 item 6(a); for kernel ridge "
                   "the input width krr.n_features is compared instead): " + ", ".join(f"`{x}`" for x in unst[:60])
                   + (" ..." if len(unst) > 60 else "") if unst else "")) + ".\n")
    L.append("Checked against the final evaluation and for completeness before evaluate.gates or any analysis of a "
             "test split ran: " + "; ".join(c["checked_identity"]) + ". Then the numbers: "
             + "; ".join(c["checked_numbers"]) + ".\n")
    # ---- gates
    Gf = c["Gf"]
    k2, k3, k4 = Gf["K2"], Gf["K3"], Gf["K4"]
    L.append("## Gates K2-A7, K3-A7, K4-A7 (evaluate.py on dataset_a7, final evaluation)\n")
    rows = [["K2-A7 headroom", f"{k2.get('model')}: test_primary / val, validation subjects",
             E._f(k2.get("ratio_val_subjects"), 3), "", "", k2.get("verdict", "n/a")]]
    for name, g in (("K3-A7", k3), ("K4-A7", k4)):
        rows.append([name, f"B / {g.get('comparator_label', 'n/a')}, test_primary (all inclines, both directions, "
                     "all subjects)", E._f(g.get("ratio"), 3), _ci(g.get("ci95")), E._f(g.get("half_width"), 3),
                     g.get("verdict", "n/a")])
    L.append(E.md_table(["gate", "comparison", "ratio", "95 % CI", "MDR", "result (evaluate.py)"], rows))
    L.append(f"\nPass rule (A3 item 5, A7 item 5): {E.PASS_RULE}; MDR = (U - L) / 2, the half-width of the 95 % CI. "
             "The per-cell and per-incline numbers below do not change these verdicts.\n")
    if c["interp"]["hold"]:
        L.append(f"**{c['interp']['answer']}**\n")
    if best and c["k2"]:
        L.append("### K2-A7: ratio per incline and on the stairs (reported alongside K2-A7, item 5)\n")
        den = next((r["rmse_val"] for r in c["k2"] if r["model"] == best), None)
        L.append(f"Best data-only model {best}, validation subjects: RMSE in the cell divided by its RMSE on their "
                 f"validation frames ({E._f(den)} N m/kg). The gate is the all-inclines row.\n")
        idx = {(r["model"], r["subject_group"], r["cell"]): r for r in c["k2"]}
        rows = []
        for series, spec in SERIES.items():
            for v in list(spec["values"]) + [None]:
                r = idx.get((best, "val", cell_key(series, v, "both")))
                if r:
                    rows.append([r["cell_name"], r["n_frames"], E._f(r["rmse"]), E._f(r["ratio"], 3)])
        L.append(E.md_table(["cell", "frames (validation subjects)", "RMSE", "ratio to the validation RMSE"], rows))
        L.append("\nEvery data-only model and both subject groups: k2_alongside.csv.\n")
    # ---- (a)
    ref_subj = ", ".join(f"{s} {n}" for s, n in data.ref_subjects.items())
    for series, spec in SERIES.items():
        L.append(f"## (a) Pooled RMSE against {spec['what']}: {'ramps (test_primary)' if series == 'ramp' else 'stairs (test_secondary)'}\n")
        L.append(f"RMSE in N m/kg with nRMSE in parentheses; the frames row gives frames (subjects). Column 0 deg: "
                 f"the reference of item 5(a), the validation subjects' level-ground 'walk' frames of the val split "
                 f"({data.ref_n} frames: {ref_subj}), the same frames in both subject groups (the training "
                 f"subjects' level-ground frames are training data and are no reference).\n")
        for g in GROUPS:
            for dirn in DIRECTIONS:
                L.append(f"### {group_label(data, g)}: {'both directions pooled' if dirn == 'both' else dirn}\n")
                L.append(_curve_table(agg, models, roles, c["curves"], c["cinfo"], series, g, dirn))
                L.append("")
    L.append("Per joint and stance/swing (appendix tables): appendix_per_joint.csv, appendix_stance_swing.csv; every "
             "cell, subset and joint in long format: curves.csv." + (" Figures: " + ", ".join(c["fig_names"]) + "."
                                                                     if c["fig_names"] else "") + "\n")
    # ---- (b)
    ridx = {(r["model"], r["comparator"], r["subject_group"], r["cell"]): r for r in c["ratios"]}
    L.append("## (b) Per-cell ratios of pooled RMSE with the paired subject bootstrap\n")
    L.append(f"Statistic and bootstrap as K3-A7/K4-A7 (evaluate.bootstrap_ratio): sqrt(sum_s n_s MSE1_s / sum_s n_s "
             f"MSE2_s) over the subjects with frames in the cell, {c['args'].n_boot} resamples of those subjects "
             f"with replacement (seed {c['args'].seed}, the same sample for both models), 95 % percentile CI; "
             "MDR = CI half-width. Reading as evaluate.py words a ratio that is not a gate. The all-inclines rows "
             "equal K3-A7 and K4-A7 (checked). The validation subjects are 4, so their resampling has at most 35 "
             "distinct subject multisets; the subjects columns give the subjects with frames in the cell.\n")
    for role, m1, m2, _ in c["comps"]:
        if role != "5(b)":
            continue
        for series, spec in SERIES.items():
            L.append(f"### {E.label(m1, agg)} / {E.label(m2, agg)}: {'ramps' if series == 'ramp' else 'stairs'}\n")
            L.append(_ratio_table(ridx, c["cells_by_key"], m1, m2, series))
            L.append("")
    alg = [x for x in c["comps"] if x[0] == "alongside"]
    if alg:
        L.append("### Reported alongside (item 5 lists them next to K3-A7 and K4-A7; not named in item 5(b))\n")
        L.append("All subjects, both directions pooled: ratio [95 % CI]. Per direction and for the validation "
                 "subjects: ratios.csv.\n")
        for series, spec in SERIES.items():
            head = ["ratio", "basis"] + [f"{v:g} {spec['unit']}" for v in spec["values"]] + [spec["every"]]
            rows = []
            for _, m1, m2, why in alg:
                row = [f"{E.label(m1, agg)} / {E.label(m2, agg)}", why]
                for v in list(spec["values"]) + [None]:
                    r = ridx.get((m1, m2, "all", cell_key(series, v, "both")))
                    row.append(f"{_fx(r['ratio'], 3)} {_ci(r['ci95'])}" if r else "n/a")
                rows.append(row)
            L.append(f"{'Ramps' if series == 'ramp' else 'Stairs'}:\n")
            L.append(E.md_table(head, rows))
            L.append("")
    # ---- (c)
    L.append("## (c) Degradation slope\n")
    L.append("OLS slope of ln(pooled RMSE) against the incline in degrees over the six inclines (1/deg; both "
             "directions pooled, ascent and descent separately), for stairs against the height in inches over the "
             "four heights (1/in); the 0 deg reference is not part of the fit. Differences B minus comparator with "
             f"the paired subject bootstrap: {c['args'].n_boot} resamples of the subjects (seed {c['args'].seed}, the "
             "subject draws of the ratio bootstrap); on every resample the pooled RMSE of both models per "
             "condition comes from the resampled subjects' summed squared errors and frames, both slopes are "
             "refitted and differenced; 95 % percentile CI over the resamples with a finite difference (a "
             "resample without frames at some condition has none; the column 'resamples used' counts them). The "
             "last column applies items 5(c) and 5(d) (section (d)).\n")
    sl = {(s["subject_group"], s["series"], s["direction"], s["model"]): s for s in c["slopes"]}
    for g in GROUPS:
        tag = "" if g == "all" else " (not specified by item 5(c); descriptive)"
        L.append(f"### Slopes per model, {group_label(data, g)}{tag}\n")
        head = ["model", "role"] + [f"ramp {d} (1/deg)" for d in DIRECTIONS] + [f"stair {d} (1/in)" for d in DIRECTIONS]
        rows = []
        for m in models:
            rows.append([E.label(m, agg), roles.get(m, "")]
                        + [_fs(sl[(g, s, d, m)]["slope"]) for s in SERIES for d in DIRECTIONS])
        L.append(E.md_table(head, rows))
        L.append(f"\n### Slope differences, {group_label(data, g)}{tag}\n")
        rows = []
        for d in c["slope_diffs"]:
            if d["subject_group"] != g:
                continue
            rows.append([d["series"], f"B minus {d['comparator_label']}", d["direction"], _fs(d["slope_model"]),
                         _fs(d["slope_comparator"]), _fs(d["difference"]), _ci(d["ci95"], 4, signed=True),
                         d["n_subjects"], f"{d['n_boot_finite']} of {d['n_boot']}", d["rule_text"]])
        L.append(E.md_table(["series", "comparison", "direction", "slope B", "slope comparator",
                             "difference", "95 % CI", "subjects", "resamples used", "items 5(c), 5(d)"], rows))
        L.append("")
    # ---- (d)
    it = c["interp"]
    L.append("## (d) Interpretation rules of items 5(c) and 5(d), applied mechanically\n")
    L.append(it["answer"] + " Each rule is quoted; per gate or slope difference: the numbers, whether its "
             "condition is met, and the wording it prescribes.\n")
    for i, rl in enumerate(it["rules"], 1):
        L.append(f"{i}. {rl['source'].capitalize()}: \"{rl['rule']}\"")
        for ch in rl["checks"]:
            line = f"   - {ch['target']}: {ch['numbers']}. {ch['status']}"
            if ch.get("note"):
                line += f"; {ch['note']}"
            if ch.get("wording"):
                line += f"; reported as \"{ch['wording']}\""
            L.append(line + ".")
    if it["hold"]:
        L.append(f"\nRules 2-6: {it['hold']}; their numbers are listed for completeness.")
    if it["gaps"]:
        L.append("\nCases the rules do not name:\n")
        for gtxt in it["gaps"]:
            L.append(f"- {gtxt}")
    L.append("")
    # ---- missing / not used
    L.append("## Missing seeds or runs\n")
    lines = []
    for m in models:
        miss = [s for s in EXPECTED_SEEDS if s not in agg[m]["seeds"]]
        if miss:
            lines.append(f"- {E.label(m, agg)} ({agg[m]['config_id']}): {_seeds_txt(miss)} missing; the curves, ratios "
                         f"and slopes use {_seeds_txt(agg[m]['seeds'])} ({SEED_FLAG})")
    for m in E.MODELS:
        if m not in agg:
            lines.append(f"- {m}: no usable selected run; not in the tables")
    for r in c["runs"]:
        if not r.ok:
            lines.append(f"- not used: `{r.name}`: {r.status} ({'; '.join(r.problems)})")
    if c["missing_cfg"]:
        lines.append(f"- configured runs without a finished, usable result ({len(c['missing_cfg'])}): "
                     + ", ".join(f"`{x}`" for x in c["missing_cfg"][:80]) + (" ..." if len(c["missing_cfg"]) > 80 else ""))
    L.append("\n".join(lines) if lines else "None: every aggregate has seeds 0, 1 and 2 and every run directory is usable.")
    L.append("")
    notes = c["notes"]
    if notes:
        L.append("## Notes\n")
        for n in notes:
            L.append(f"- {n}")
        L.append("")
    W = [f"`{r.name}`: {w}" for r in c["runs"] for w in r.warnings]
    if W:
        L.append("## Warnings (run directories)\n")
        for w in W[:200]:
            L.append(f"- {w}")
        if len(W) > 200:
            L.append(f"- ... {len(W) - 200} more")
        L.append("")
    L.append("## Files\n")
    L.append(", ".join(c["files"]) + ". Figure status: " + c["fig_status"] + "."
             + (" Removed from the output directory (written by an earlier run, not by this one): "
                + ", ".join(c["stale"]) + "." if c["stale"] else "") + "\n")
    text = "\n".join(L) + "\n"
    return text


# --------------------------------------------------------------------------------------------
def check_texts(texts):
    """evaluate.check_wording (the FORBIDDEN patterns of evaluate.py) on every text before anything is written;
    a violation is a refusal naming the outputs and patterns (nothing is written)."""
    bad = []
    for name, t in texts.items():
        try:
            E.check_wording(t)
        except RuntimeError:
            pats = [p for p in E.FORBIDDEN if re.search(p, t, flags=re.IGNORECASE)]
            bad.append(f"{name}: {pats}")
    if bad:
        raise Refuse("generated text violates the wording rules of evaluate.py (FORBIDDEN); nothing was written. A "
                     "match inside a path (results, selection, final evaluation, output) needs another path:\n  - "
                     + "\n  - ".join(bad))


def write_outputs(out_dir, blobs):
    """Write every file to a temporary name in out_dir first, then rename them all into place; remove the
    earlier outputs of this script (OUTPUT_FILES) that this run does not write.  Returns the removed names."""
    os.makedirs(out_dir, exist_ok=True)
    tmp = {}
    try:
        for name, b in blobs.items():
            p = os.path.join(out_dir, f".{name}.tmp-{os.getpid()}")
            with open(p, "wb") as fh:
                fh.write(b)
            tmp[name] = p
    except BaseException:
        for p in tmp.values():
            try:
                os.remove(p)
            except OSError:
                pass
        raise
    for name, p in tmp.items():
        os.replace(p, os.path.join(out_dir, name))
    stale = [n for n in OUTPUT_FILES if n not in blobs and os.path.isfile(os.path.join(out_dir, n))]
    for n in stale:
        os.remove(os.path.join(out_dir, n))
    return stale


def main(argv=None):
    ap = argparse.ArgumentParser(description="PRE_SPEC.md Amendment A7 item 5(a)-(d): curves, per-cell ratios and "
                                             "slopes over incline and stair height")
    ap.add_argument("--dataset", required=True, help="split-version-2 dataset (dataset_a7)")
    ap.add_argument("--results", nargs="+", required=True, help="one or more run roots (lumi_results_a7)")
    ap.add_argument("--selection", default=None,
                    help="stored stage-1 selection.json (required; checked against the seed-0 validation rule)")
    ap.add_argument("--gates", default=None,
                    help="gates.json of the final evaluate.py run on the same dataset and runs, or its directory "
                         "(required; names the best data-only model and the A@B reference)")
    ap.add_argument("--out", required=True, help="output directory (eval_a7/final/a7)")
    ap.add_argument("--configs", nargs="*", default=[],
                    help="config JSON files or dirs: configured runs without results are listed (as evaluate.py)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tcn-impl", default="gemm",
                    help="tcn_conv_impl every G run must record ('gemm', A6 item 5; 'any': synthetic tests only)")
    ap.add_argument("--no-plots", action="store_true", help="do not write the figures")
    ap.add_argument(SEED_FLAG, action="store_true",
                    help="run although an aggregate lacks one of the seeds 0, 1, 2 (a stage-2 run that failed for "
                         "good); recorded in curves.md and results_a7.json")
    ap.add_argument(GRID_FLAG, action="store_true",
                    help="run although the final evaluation's stage-1 seed-0 grid is incomplete; recorded")
    ap.add_argument(BUILD_FLAG, action="store_true",
                    help="run although a kernel-ridge run records another input width than --dataset has (or a "
                         "usable run's metrics.json records another dataset build, which no trainer writes, A9 "
                         "correction item 4); recorded (a config.json that records another build or none is "
                         "excluded by evaluate.load_run before this script sees it, A9 item 6(b))")
    a = ap.parse_args(argv)
    try:
        return run(a)
    except Refuse as e:
        print(f"ERROR: {e}")
        print(f"nothing was written; any file already in {a.out} is from an earlier run")
        return 2


def run(a):
    if not a.selection:
        raise Refuse("--selection is required (the stored stage-1 selection, eval_a7/stage1/selection.json); "
                     "evaluate_a7.py never selects by itself")
    if not os.path.isfile(a.selection):
        raise Refuse(f"selection file {a.selection} does not exist")
    if not a.gates:
        raise Refuse("--gates is required: the gates.json of the final evaluate.py run (eval_a7/final), which names "
                     "the best data-only model and the A@B reference")
    gates_path = os.path.join(a.gates, "gates.json") if os.path.isdir(a.gates) else a.gates
    if not os.path.isfile(gates_path):
        raise Refuse(f"final evaluation file {gates_path} does not exist")
    for r in a.results:
        if not os.path.isdir(r):
            raise Refuse(f"results directory {r} does not exist")
    if a.n_boot < 1:
        raise Refuse("--n-boot must be positive")
    if a.seed < 0:
        raise Refuse("--seed must be a non-negative integer (numpy default_rng)")
    if os.path.exists(a.out) and not os.path.isdir(a.out):
        raise Refuse(f"--out {a.out} exists and is not a directory")
    E.TCN_IMPL_REQUIRED = None if a.tcn_impl == "any" else a.tcn_impl
    try:
        data = DataA7(a.dataset)
    except (OSError, ValueError, KeyError) as e:
        raise Refuse(f"cannot load dataset {a.dataset}: {e}")
    joints = [E.JOINT_SHORT[t] for t in data.targets]
    # runs (several roots; a run name may appear only once)
    seen, dups, dirs = {}, [], []
    for root in a.results:
        for p in E.find_run_dirs(root):
            nm = os.path.basename(p.rstrip("/"))
            if nm in seen:
                dups.append(f"{nm} ({seen[nm]} and {p})")
                continue
            seen[nm] = p
            dirs.append(p)
    if dups:
        raise Refuse(f"{len(dups)} run name(s) found in more than one results root: " + "; ".join(dups[:5])
                     + (" ..." if len(dups) > 5 else ""))
    runs = [E.load_run(p, data) for p in dirs]
    try:
        with open(a.selection) as fh:
            override = json.load(fh)
    except (OSError, ValueError) as e:
        raise Refuse(f"cannot read the selection file {a.selection}: {e}")
    if isinstance(override, dict) and isinstance(override.get("selection"), dict):
        override = override["selection"]
    if not isinstance(override, dict) or not override:
        raise Refuse(f"{a.selection} is not a non-empty {{model: config_id}} object")
    sel, sel_notes, sel_errors = E.select_configs(runs, override)
    if sel_errors:
        bad = _unusable(runs)
        raise Refuse("--selection disagrees with the seed-0 validation rule:\n  - " + "\n  - ".join(sel_errors)
                     + ("\n  unusable run directories (excluded by evaluate.load_run):\n    - "
                        + "\n    - ".join(bad[:40]) if bad else ""))
    try:
        with open(gates_path) as fh:
            Gf = json.load(fh)
    except (OSError, ValueError) as e:
        raise Refuse(f"cannot read the final evaluation {gates_path}: {e}")
    if not isinstance(Gf, dict):
        raise Refuse(f"{gates_path} is not a JSON object")
    a.gates = gates_path
    agg, agg_notes = E.model_aggregates(runs, sel, data)
    # step 1: identity and completeness (before evaluate.gates or any analysis of a test split; a refusal shows
    # nothing from a test split)
    checked_identity, identity = check_identity(Gf, agg, sel, runs, data, a)
    # step 2: the numbers of the final evaluation, recomputed with evaluate.py's own functions
    Gr = E.gates(agg, data, a.n_boot, a.seed)
    checked_numbers = check_numbers(Gf, Gr, agg, data)
    best = (Gf.get("best_data_only") or {}).get("model")
    best_pf = (Gf.get("best_per_frame_data_only") or {}).get("model")
    models = [m for m in E.MODELS if m in agg] + ([K4_REF] if K4_REF in agg else [])
    if not models:
        raise Refuse("no selected model has a usable run")
    cells = build_cells(data)
    cells_by_key = {c["key"]: c for c in cells}
    notes = list(sel_notes) + list(agg_notes)
    found = {r.name for r in runs if r.ok}
    conf = E.configured_runs(a.configs) if a.configs else {}
    missing_cfg = sorted(n for n in conf if n not in found)
    if "oracle" in agg:
        for sp in E.SPLITS:
            v = E.rmse(agg["oracle"]["sse"][sp], data.sp[sp]["N"])
            if _isfin(v) and v > E.ORACLE_TOL:
                notes.append(f"oracle {sp} pooled RMSE {v:.3g} > {E.ORACLE_TOL:g} (should reproduce Y)")
    for m in ("B", best, K4_REF):
        if m and m not in agg:
            notes.append(f"{E.label(m, agg)}: no aggregate; the comparisons with it are not available")
    # (a)
    curves = compute_curves(data, agg, models, cells, joints)
    cinfo = {g: {c["key"]: dict(subjects=cell_subjects(data, c, g),
                                n_frames=int(_cut(data.sp[c["split"]]["N"], _subj(data, g), c["groups"]).sum()))
                 for c in cells} for g in GROUPS}
    k2 = k2_alongside(data, agg, cells, best)
    # (b)
    comps = comparisons(agg, best, best_pf)
    ratios = compute_ratios(data, agg, cells, comps, a.n_boot, a.seed)
    # (c)
    slopes = compute_slopes(curves, agg, models)
    slope_diffs = []
    if "B" in agg:
        for m2 in (best, K4_REF):
            if m2 not in agg:
                continue
            for g in GROUPS:
                for series in SERIES:
                    for dirn in DIRECTIONS:
                        d = slope_difference(agg, data, cells_by_key, "B", m2, series, dirn, g, a.n_boot, a.seed)
                        met, txt = slope_reading(d, Gf)
                        d.update(basis=_slope_basis(g, series), rule_met=met, rule_text=txt)
                        slope_diffs.append(d)
    consistency = self_check(ratios, slope_diffs, Gf, curves, slopes, best, k2)
    # the slope bootstrap uses the subject draws of evaluate.bootstrap_ratio: verify on the K3 pair
    if "B" in agg and best in agg:
        tp = data.sp["test_primary"]
        e1 = agg["B"]["sse"]["test_primary"].sum(axis=(1, 2, 3)) / 3.0
        e2 = agg[best]["sse"]["test_primary"].sum(axis=(1, 2, 3)) / 3.0
        pres = tp["N"].sum(axis=(1, 2)) > 0
        Cm = draw_counts(int(pres.sum()), a.n_boot, a.seed)
        bw = np.sqrt((Cm @ e1[pres]) / (Cm @ e2[pres]))
        ci = [float(np.nanpercentile(bw, 2.5)), float(np.nanpercentile(bw, 97.5))]
        if not all(_num_eq(x, y, 1e-12) for x, y in zip(ci, Gr["K3"]["ci95"])):
            raise RuntimeError(f"draw_counts does not reproduce evaluate.bootstrap_ratio ({ci} vs {Gr['K3']['ci95']})")
        consistency.append("draw_counts reproduces the K3-A7 CI of evaluate.bootstrap_ratio")
    interp = interpretation(Gf, slope_diffs, ratios, best, agg)
    # ---- outputs: build every text and figure in memory, check the wording, then write
    roles = _roles(agg, best, best_pf)
    texts = {}
    h, rws = curves_rows(data, agg, models, cells, curves, joints, cinfo)
    texts["curves.csv"] = _csv_text(h, rws)
    (hj, rj), (hs, rs) = appendix_rows(agg, models, cells, curves, joints)
    texts["appendix_per_joint.csv"] = _csv_text(hj, rj)
    texts["appendix_stance_swing.csv"] = _csv_text(hs, rs)
    texts["ratios.csv"] = _csv_text(*ratio_rows(ratios))
    texts["slopes.csv"] = _csv_text(*slope_rows(slopes, slope_diffs))
    texts["k2_alongside.csv"] = _csv_text(*k2_rows(k2))
    fig_status, pngs, fig_texts = ("not requested (--no-plots)", {}, []) if a.no_plots else \
        make_figures(data, agg, models, curves, best)
    files = ["curves.md", "results_a7.json"] + list(texts) + list(pngs)
    stale = [n for n in OUTPUT_FILES if n not in files and os.path.isfile(os.path.join(a.out, n))]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    prov = provenance()
    overrides = dict(allow_missing_seeds=bool(a.allow_missing_seeds), allow_partial_grid=bool(a.allow_partial_grid),
                     allow_other_build=bool(a.allow_other_build),
                     let_through=_overrides_lines(dict(args=a, identity=identity)))
    ctx = dict(now=now, data=data, agg=agg, models=models, roles=roles, best=best, best_pf=best_pf, args=a,
               gates_path=os.path.abspath(gates_path), checked_identity=checked_identity,
               checked_numbers=checked_numbers, identity=identity, provenance=prov, Gf=Gf, k2=k2, curves=curves,
               cinfo=cinfo, ratios=ratios, comps=comps, cells_by_key=cells_by_key, slopes=slopes,
               slope_diffs=slope_diffs, interp=interp, runs=runs, missing_cfg=missing_cfg, notes=notes, files=files,
               fig_names=list(pngs), fig_status=fig_status, stale=stale)
    md = build_md(ctx)
    res = dict(
        generated=now, script="evaluate_a7.py", basis="PRE_SPEC.md Amendment A7 item 5(a)-(d), item 7; A8 item 5(a)",
        provenance=prov, overrides=overrides,
        inputs=dict(dataset=dict(path=data.ds, created=data.meta.get("created"), split_version=data.split_version,
                                 usable_frames={sp: data.sp[sp]["n"] for sp in E.SPLITS},
                                 subjects=data.subject_names),
                    results=[os.path.abspath(r) for r in a.results], selection=os.path.abspath(a.selection),
                    final_evaluation=os.path.abspath(gates_path), configs=list(a.configs), n_boot=a.n_boot,
                    seed=a.seed, tcn_impl=a.tcn_impl, no_plots=bool(a.no_plots)),
        reference_0deg=dict(definition=REF_NAME, split="val", mode="levelground", label=REF_LABEL,
                            n_frames=data.ref_n, n_frames_meta=data.ref_n_meta, subjects=data.ref_subjects),
        subject_groups={g: group_label(data, g) for g in GROUPS},
        models={m: dict(label=E.label(m, agg), description=E.MODEL_DESC.get(m, ""), role=roles.get(m, ""),
                        config_id=agg[m]["config_id"], seeds=agg[m]["seeds"], runs=agg[m]["runs"],
                        missing_seeds=[s for s in EXPECTED_SEEDS if s not in agg[m]["seeds"]]) for m in models},
        comparators=dict(best_data_only=best, best_per_frame_data_only=best_pf,
                         k4_reference=dict(config_id=agg[K4_REF]["config_id"], seeds=agg[K4_REF]["seeds"],
                                           runs=agg[K4_REF]["runs"]) if K4_REF in agg else None,
                         source=os.path.abspath(gates_path)),
        checked_against_final=dict(identity_and_completeness=checked_identity, numbers=checked_numbers),
        stage1_grid=dict(final_evaluation=identity["grid_final"], found_here=identity["grid_here"],
                         differs_for=identity["grid_differs"], incomplete=identity["grid_incomplete"]),
        dataset_builds=dict(other=[dict(run=n, why=w) for n, w in identity["build_other"]],
                            no_build_recorded=identity["build_unstamped"]),
        stage2_seed_deviations=identity["seed_deviations"],
        consistency_checks=consistency,
        gates_final={k: {f: Gf[k].get(f) for f in ("model", "comparator", "comparator_label", "ratio",
                                                   "ratio_val_subjects", "ratio_all_subjects", "ci95",
                                                   "half_width", "pass", "pass_strict", "verdict") if f in Gf[k]}
                     for k in ("K2", "K3", "K4")},
        cells=[dict(key=c["key"], name=c["name"], series=c["series"], split=c["split"], condition=c["cond"],
                    direction=c["direction"], data_groups=[data.sp[c["split"]]["groups"][i] for i in c["groups"]]
                    if c["groups"] is not None else data.sp[c["split"]]["groups"],
                    subjects={g: cinfo[g][c["key"]]["subjects"] for g in GROUPS}) for c in cells],
        curves=curves, k2_alongside=k2, ratios=ratios, slopes=slopes, slope_differences=slope_diffs,
        interpretation=interp,
        runs=dict(found=len(runs), usable=len(found),
                  not_used={r.name: f"{r.status}: {'; '.join(r.problems)}" for r in runs if not r.ok},
                  configured_missing=missing_cfg),
        notes=notes, warnings=[f"{r.name}: {w}" for r in runs for w in r.warnings],
        figures=dict(status=fig_status, files=list(pngs)), files=files, removed_stale_outputs=stale)
    js = json.dumps(E._jsonable(res), indent=1)
    # ---- console digest (checked with the files, printed after writing)
    P = [f"{len(runs)} run dirs, {len(found)} usable; aggregates: "
         + ", ".join(f"{E.label(m, agg)}[{','.join(map(str, agg[m]['seeds']))}]" for m in models)]
    P += [f"  not used: {x}" for x in _unusable(runs)]
    P += [f"  OVERRIDE {x}" for x in overrides["let_through"]]
    if identity["grid_differs"]:
        P.append("  WARNING: the stage-1 grid found here differs from the final evaluation's for "
                 + ", ".join(identity["grid_differs"]) + " (see curves.md)")
    if identity["build_unstamped"]:
        P.append(f"  {len(identity['build_unstamped'])} usable run(s) record no dataset build (listed in curves.md)")
    if missing_cfg:
        P.append(f"  configured runs without results: {len(missing_cfg)}")
    P.append(f"best data-only {best}; A@B {agg[K4_REF]['config_id'] if K4_REF in agg else 'n/a'}; "
             f"0 deg reference {data.ref_n} frames of {', '.join(data.ref_subjects)}")
    P.append(f"K2-A7 (final evaluation): {Gf['K2'].get('verdict')}")
    for k in ("K3", "K4"):
        P.append(f"{k}-A7 (final evaluation): {Gf[k].get('verdict')}")
    if interp["hold"]:
        P.append(f"item 5(d): {interp['answer']}")
    for o in dict.fromkeys(interp["outcomes"]):
        P.append(f"outcome {o}")
    for gtxt in interp["gaps"]:
        P.append(f"not named by item 5(d): {gtxt}")
    for d in slope_diffs:
        if d["subject_group"] == "all" and d["series"] == "ramp":
            P.append(f"slope difference B - {d['comparator_label']} ramps {d['direction']}: {_fs(d['difference'])} "
                     f"CI {_ci(d['ci95'], 4, signed=True)} ({d['n_boot_finite']}/{d['n_boot']} resamples) -> "
                     f"{d['rule_text']}")
    P.append(f"figures: {fig_status}")
    P.append(f"wrote {a.out}/: " + ", ".join(files)
             + (f"; removed earlier outputs {', '.join(stale)}" if stale else ""))
    digest = "\n".join(P)
    check_texts(dict(texts, **{"curves.md": md, "results_a7.json": js, "figure text": "\n".join(fig_texts),
                               "console digest": digest}))
    blobs = {"curves.md": md.encode(), "results_a7.json": js.encode()}
    blobs.update({n: t.encode() for n, t in texts.items()})
    blobs.update(pngs)
    write_outputs(a.out, blobs)
    print(digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
