#!/usr/bin/env python3
"""Evaluation of PRE_SPEC.md Amendment A10 (items 5, 6, 7(c)-(d), 8 and 10, as restated by correction items
C4-C9): the whole-body (pelvis) force balance enforced on the right-foot wrench predicted by the hard-ID PINN B
(B_h512_d3_lr1e-3, seeds 0-2) at inference, post-processing only (no training).

    python -I -B evaluate_a10.py [--val-only | --final] [--dataset DIR] [--balance DIR] [--infer DIR]
                                 [--results DIR] [--a7-final DIR] [--out DIR] [--n-boot 1000] [--seed 0]
                                 [--overwrite]

Modes (one code path; only the split list differs).  --val-only (the default): splits ['val'], --out default
camargo_data/eval_a10/val/.  --final: splits ['val', 'test_primary', 'test_secondary'], --out default
camargo_data/eval_a10/final/; on the real inputs only the author runs it, once (correction C8; item 7(d)).
Every file is opened through the Audit object (one audited function per file kind); in --val-only it refuses
to open a path whose basename, or the basename of the file it resolves to, contains 'test_primary' or
'test_secondary', and every opened path is recorded in the provenance.  In --val-only no row of split 2 or 3
of Y, tau0n, Bg, w_bw or w_star is read: Y is read on the valid rows of the validation and training splits
(finiteness), Y, tau0n, Bg, w_bw and w_star on the usable validation rows, w_star and w_bw on the training S2
rows (the C11 / C2(e)(i) diagnostics); frames.npz and flags.npz (split codes and contact flags) are read on
every row for the contact runs (S3, run positions) and the swing distances, and the only numbers about test
rows are frame counts of the sets.  --val-only refuses an --out inside camargo_data/eval_a10/final.  --final on
the real dataset (DEFAULT_DATASET, or any tree whose frames.npz resolves to its frames.npz) writes only to
camargo_data/eval_a10/final itself and never with --overwrite (item 7(d): one final run); --final on any other
dataset (a pseudo-test tree, C8) never writes under camargo_data/eval_a10/final.

Inputs (defaults in the project of this script): --dataset camargo_data/dataset_a7 (meta.json created
2026-10-22T17:41:00Z required; Y, tau0n, Bg = Bg_h, w_bw, frames.npz, trials.csv); --balance
camargo_data/balance_a10 (w_star.npy = w*_h, flags.npz S1, S2, air_l, meta.json naming the dataset stamp,
lumbar.json); --infer camargo_data/infer_a10 (B_h512_d3_lr1e-3_s{0,1,2}/wrench_<split>.npy, idx_<split>.npy,
repro.json); --results camargo_data/lumi_results_a7 (config.json, done.txt, idx_<split>.npy, pred_<split>.npy of
B_h512_d3_lr1e-3, G_c128_L4_lr1e-3 and A_h512_d3_lr1e-3 = A@B, seeds 0-2); --a7-final camargo_data/eval_a7/final
(gates.json and a7/curves.csv: the A7 validation numbers that B / G and B / A@B must reproduce; a check).
Rows of a split: idx_<split>.npy of the B runs, equal across the seeds, equal to the infer copies and to the
usable rows of frames.npz (valid & all three Y finite & split code); G and A@B must list the same rows.  Every
wrench_<split>.npy, idx copy and the B run's idx_<split>.npy and pred_<split>.npy must have the md5 that
repro.json recorded (files.wrench, idx_copy, idx_source, pred_source), so that the wrench is the one infer_a10
reproduced (a change of w_hat in the null space of a frame's Bg_h would pass the rebuild check); every input file
of every split (and, in --final, eval_a7/final/a7/ratios.csv) is checked to exist before any prediction is read.

Sets (A10 item 4, C5): S1 and S2 from flags.npz (S1 = A4 single-support rule, S2 = left foot airborne by the
marker rule and off every plate; plates only on the treadmill).  S3 (C5(b)): within each trial's rows
(trials.csv start_row, n_frames) the runs of consecutive frames with stance (frames.npz) and air_l (flags.npz);
S3 = the S2 frames of such a run at least 20 frames after its first and at least 10 frames before its last
frame (S2 is usable & stance & air_l & finite w*, so S3 is the usable frames of the run interiors).  Run
position (C5(c)): frames since the run's first frame, bins 0-9, 10-19, 20-39, 40 and more.  Swing distance
(C4): frames from a usable swing frame to the nearest stance frame of the same trial, bins 1-5, 6-10, 11-20,
over 20 (a trial without a stance frame counts as over 20).

Variants per seed (C6): y = tau0n + Bg_h w' on every usable frame, in float64.  B: w' = w_hat (the infer_a10
wrench; rebuilt y against the stored pred_*.npy at most 1e-4 N m/kg, else refusal).  Z: w' = 0 where stance
is False.  W6: w' = w*_h on S1.  F3: w'[0:3] = w*_h[0:3] on S1.  K: w' = w_hat + K (w*_h - w_hat) on S1,
K = diag(k), k in [0, 1]^6 from scipy.optimize.lsq_linear(A, b, bounds=(0, 1)) on the validation S1 frames,
with r_n(k) = Bg_n (w_hat_n - w_bw_n) + Bg_n diag(d_n) k, d_n = w*_n - w_hat_n (A = stacked Bg_n diag(d_n),
b = stacked Bg_n (w_bw_n - w_hat_n)); unconstrained np.linalg.lstsq, singular values and naive OLS standard
errors (sigma^2 (A^T A)^-1, sigma^2 = RSS / (3n - 6); the rows are assumed independent, so they understate the
uncertainty and are not interpreted) as diagnostics, with the per-component range of the four LOSO K values as
the identification diagnostic.  W6-S2, F3-S2, K-S2, W6-S3, F3-S3, K-S3: the
same on S2 or S3 (K fitted on that set).  Z+W6, Z+K: Z and, on S1, W6 or K.  Leave-one-validation-subject-out
K, K-S2, K-S3 (4 folds; each held-out subject gets the K of the other three) on validation only.  The K applied
to the test splits is the one fitted on all four validation subjects.  ORACLE: w' = w_bw on every usable frame,
max |y - Y| at most 1e-4 N m/kg (a check; no ratio).  G and A@B: the stored predictions.

Statistics (A10 item 6, C7, A7 item 5): cells subject x phase x group, built once per set (S1, S2, S3); the
phases are the four swing-distance bins, stance outside the set and the set by the four run-position bins, so
that every subset (all, stance, swing, set, run-position bin, swing-distance bin) is a sum of cells and every
set-restricted ratio is exact; the groups are those of evaluate_a7 (DataA7: the 0 deg reference = level-ground
'walk' frames of the validation subjects in the val split; build_cells: per incline / height and direction).
Per-cell squared-error sums averaged over seeds 0-2 before any ratio.  Ratios through a copy of
evaluate.bootstrap_ratio (same draws and arithmetic, asserted against it; paired subject bootstrap, n-boot
resamples, seed --seed, frame-weighted, 95 % percentile CI) that also returns the 97.5 % percentile interval and
the MDR (half-width of the 95 % interval).  Subject groups: all subjects and the 4 validation subjects (test
splits); the 4 validation subjects (val split).  A subject without frames in a cell is dropped and counted;
verdict wording only when every subject of the group has frames in the cell; validation ratios of the
in-sample K variants (K, K-S2, K-S3, Z+K) carry no verdict wording; a variant / B ratio whose squared-error sums
equal B's in every cell of its subset (the balance variants on swing frames, Z on stance frames) is 1 by
construction and gets no reading.  Every reading of a variant states that it uses measured contact states; every
K entry carries the K note of C5(d).  Primary outcomes (--final only): P1 = W6 / B and P2 = K / B on
test_secondary, all heights, all usable frames, all subjects; 95 % and 97.5 % readings.  --final also checks
B / G and B / A@B of every test cell against eval_a7/final/a7/ratios.csv (a recorded check).

Outputs in --out, written only after the wording check (evaluate.FORBIDDEN plus pre-?specif and pre-?regist) has
passed on every text, to temporary names first and then renamed: summary.md, ratios.json, diagnostics.json,
rmse.csv (variant, split, group, subset, joint, n_frames, rmse, n_subjects, n_subjects_group, in_sample),
k_fit.json.  summary.md states the assumptions and limitations first; they apply to every result in it.
Exit codes: 0 written; 2 refusal (message printed, nothing written); 1 internal error.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import resource  # noqa: E402
import time  # noqa: E402
import types  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.optimize import lsq_linear  # noqa: E402

import evaluate as E  # noqa: E402
import evaluate_a7 as E7  # noqa: E402
import splits_a7 as S2  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
DATA_ROOT = os.path.join(PROJECT, "camargo_data")
DEFAULT_DATASET = os.path.join(DATA_ROOT, "dataset_a7")
DEFAULT_BALANCE = os.path.join(DATA_ROOT, "balance_a10")
DEFAULT_INFER = os.path.join(DATA_ROOT, "infer_a10")
DEFAULT_RESULTS = os.path.join(DATA_ROOT, "lumi_results_a7")
DEFAULT_A7_FINAL = os.path.join(DATA_ROOT, "eval_a7", "final")
OUT_VAL = os.path.join(DATA_ROOT, "eval_a10", "val")
OUT_FINAL = os.path.join(DATA_ROOT, "eval_a10", "final")
SPEC = "PRE_SPEC.md Amendment A10 items 5, 6, 7(c)-(d), 8, 10 with correction items C4-C9"

EXPECTED_CREATED = "2026-10-22T17:41:00Z"
SEEDS = (0, 1, 2)
B_RUN = "B_h512_d3_lr1e-3_s{}"
COMP_RUNS = {"G": "G_c128_L4_lr1e-3_s{}", "A@B": "A_h512_d3_lr1e-3_s{}"}
SPLITS_VAL_ONLY = ("val",)
SPLITS_FINAL = ("val", "test_primary", "test_secondary")
TEST_SPLITS = ("test_primary", "test_secondary")
TOL_REPRO = 1e-4          # N m/kg, A10 item 5 / C6
TOL_ORACLE = 1e-4         # N m/kg, C6
TOL_F3 = 1e-9             # N m/kg, F3 - B against the force part alone (float64 rounding)
TOL_K1 = 1e-10            # N m/kg, K with k = 1 against W6 (w_hat + (w* - w_hat) rounds)
CHUNK = 1 << 19
COMP = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
JOINTS = ("hip", "knee", "ankle")
SETS = ("S1", "S2", "S3")
SET_DESC = {"S1": "A4 single-support",
            "S2": "marker-rule airborne-left (S2; plates only on the treadmill)",
            "S3": "run-interior single-support (S3)"}
S3_HEAD, S3_TAIL = 20, 10
POS_LABELS = ("0-9", "10-19", "20-39", "40+")          # frames since the run's first frame
DIST_LABELS = ("1-5", "6-10", "11-20", "over 20")      # frames to the nearest stance frame of the trial
C4_LABELS = ("1-5", "6-10", "11-20", "21-40", "over 40")
# phases of a cell: 0-3 swing by distance bin, 4 stance outside the set, 5-8 the set by run-position bin
NP = 9
PH_OUT = 4
PHASES = {"all": tuple(range(NP)), "stance": (4, 5, 6, 7, 8), "swing": (0, 1, 2, 3), "set": (5, 6, 7, 8)}
POS_SUBSETS = tuple(f"set_pos{lab}" for lab in POS_LABELS)
DIST_SUBSETS = tuple(f"swing_d{lab.replace(' ', '')}" for lab in DIST_LABELS) + ("swing_d>=11",)
for _i, _s in enumerate(POS_SUBSETS):
    PHASES[_s] = (5 + _i,)
for _i, _s in enumerate(DIST_SUBSETS[:4]):
    PHASES[_s] = (_i,)
PHASES["swing_d>=11"] = (2, 3)
SUBSET_TEXT = {"all": "all usable frames", "stance": "stance frames", "swing": "swing frames",
               "set": "the set's frames", "swing_d>=11": "swing frames at least 11 frames from stance"}
SUBSET_TEXT.update({s: f"the set's frames at run position {lab}" for s, lab in zip(POS_SUBSETS, POS_LABELS)})
SUBSET_TEXT.update({s: f"swing frames {lab} frames from stance" for s, lab in zip(DIST_SUBSETS, DIST_LABELS)})
# variants: name -> (kind, set)
VARIANTS = {"B": ("B", None), "Z": ("Z", None),
            "W6": ("W6", "S1"), "F3": ("F3", "S1"), "K": ("K", "S1"),
            "W6-S2": ("W6", "S2"), "F3-S2": ("F3", "S2"), "K-S2": ("K", "S2"),
            "W6-S3": ("W6", "S3"), "F3-S3": ("F3", "S3"), "K-S3": ("K", "S3"),
            "Z+W6": ("Z+W6", "S1"), "Z+K": ("Z+K", "S1")}
VARIANT_NAMES = tuple(v for v in VARIANTS if v != "B")          # the 12 variants
LOSO = {"K-loso": "S1", "K-S2-loso": "S2", "K-S3-loso": "S3"}  # validation only
IN_SAMPLE = ("K", "K-S2", "K-S3", "Z+K")                        # K fitted on the validation frames
COMPARATORS = ("G", "A@B")
DISPLAY = {"K-loso": "K (LOSO)", "K-S2-loso": "K-S2 (LOSO)", "K-S3-loso": "K-S3 (LOSO)",
           "B-stored": "B (stored pred)"}
FLAG_PRIMARY = "PRIMARY"
FLAG_SECONDARY = "secondary, descriptive, no multiplicity adjustment"
FLAG_IN_SAMPLE = "in-sample (K fitted on these validation frames)"
WORDING_PATTERNS = tuple(E.FORBIDDEN) + (r"pre-?specif", r"pre-?regist")
OUTPUT_FILES = ("summary.md", "ratios.json", "diagnostics.json", "rmse.csv", "k_fit.json")
MAIN_CELL = {"val": E7.VAL_KEY, "test_primary": E7.cell_key("ramp", None, "both"),
             "test_secondary": E7.cell_key("stair", None, "both")}
PRIMARY = {"P1": ("W6", "B"), "P2": ("K", "B")}
K_NOTE = ("K is fitted mostly on treadmill early single support and extrapolated in gait phase and in ground level "
          "to the test conditions (C5(d)); k3, k4 and k5 (heading Fz, Mx, My) are weakly identified and are not "
          "interpreted (C7(d))")
CAVEAT = "the variant uses measured contact states that {ref} does not have"
ASSUMPTIONS = (
    "Contact states are measured, not detected by any model: the right foot's stance flag of frames.npz (force "
    "plates and the authors' foot-marker contact rule overground, plates only on the treadmill) and the left "
    "foot's state from the force plates and the authors' foot-marker contact rule (a detector on foot-marker "
    "kinematics, not on the model inputs; S2: the marker rule and the plates, on the treadmill the plates only; "
    "S3 lies within S2 and uses its rule; S1, the A4 single-support rule (grf_wrench.left_airborne), also "
    "requires the left heel more than 3 cm above its running minimum within +-1 s and at least 10 frames from "
    "any frame that fails the rule, and on the treadmill uses the plates with the left heel and toe heights and "
    "no marker rule) (A10 item 2; C2(d), with the S1 rule of A4 stated in full). Every variant uses them; B, G "
    "and A@B do not.",
    "The authors' model has no arm segments and its three lumbar coordinates are identically 0 in the authors' IK "
    "in all 3,147 trials (lumbar.json): the torso, which carries the arms' mass, moves rigidly with the pelvis, so "
    "the balance ignores every trunk and arm motion relative to the pelvis (C2(c)). Hypothesis, marked as such: "
    "the missing trunk motion may matter more on the stairs than on level ground.",
    "w* carries the acceleration noise of twice-differentiated 6 Hz kinematics and the soft-tissue motion the "
    "markers see (A10 item 2).",
    "(i) Mass and inertias of the scaled generic model: w*'s Fy is mass_model (g + a_y) by construction while the "
    "plates measure the real weight; mass_model differs from the SubjectInfo weight by -3.8 % (AB19) to +6.8 % "
    "(AB27) (C2(e)(i); the per-subject Fy bias is in diagnostics.json).",
    "(ii) The measured wrench carries no free moment (grf_wrench m_free = 0), while w* carries the whole moment "
    "about p_ref, so the two disagree systematically in the vertical-axis moment (heading My) (C2(e)(ii)).",
    "(iii) Selection effect: A4 part (ii) and A5 removed every right contact with at least 20 consecutive A4 "
    "single-support frames whose vertical balance residual exceeded 0.05 BW (level ground) or 0.15 BW (other "
    "modes), and A4 part (i) removed runs with |r| above 0.25 BW; tau0[pelvis_ty] is exactly w*'s Fy, so the usable "
    "S1 frames were selected beforehand for one-sided agreement of the vertical balance, more strictly on level "
    "ground (C2(e)(iii)).",
    "(iv) Conditioning: det(B_p) = +-cos(pelvis_list); over all 3,147 trials the builder found no singular frame, "
    "a maximum cond(B_p) of 24.08 and a largest per-trial median of 3.47 (C2(e)(iv)).",
    K_NOTE + ".",
    "Healthy adults only; every statement over all subjects carries the qualifier that 18 of the 22 were seen in "
    "training on level walking and the 4 validation subjects were never seen.",
)
NOT_TESTED = ("Not tested (A10 item 9): a balance term in the training loss, a model with the balance as a layer, a "
              "contact-state detector from kinematics, arms or a moving trunk in the model, and the balance in "
              "double support; no claim about any of them follows from these results, which are specific to this "
              "model (no arms), this marker set and these 22 healthy adults.")

ROWS_READ_VAL_ONLY = ("Rows read in --val-only: Y on the valid rows of the validation and training splits "
                      "(finiteness); Y, tau0n, Bg, w_bw and w_star on the usable validation rows; w_star and w_bw "
                      "on the training S2 rows (the C11 / C2(e)(i) diagnostics); frames.npz and flags.npz (split "
                      "codes and contact flags) on every row; no row of split 2 or 3 of Y, tau0n, Bg, w_bw or "
                      "w_star.")
SE_NOTE = ("naive OLS SE (rows assumed independent; frames are serially correlated, so these understate the "
           "uncertainty; not interpreted)")
TOL_A7_TEST = 1e-5        # --final: B / G and B / A@B per test cell against eval_a7/final/a7/ratios.csv
# files whose md5 repro.json records per split: (key in repro.json files, directory, file name pattern)
REPRO_FILES = (("wrench", "infer", "wrench_{}.npy"), ("idx_copy", "infer", "idx_{}.npy"),
               ("idx_source", "results", "idx_{}.npy"), ("pred_source", "results", "pred_{}.npy"))


Refuse = E7.Refuse


class Blinding(Refuse):
    """--val-only: a file named after a test split was about to be opened (nothing is written)."""


def _utc(t=None):
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fin(x):
    return E._isfin(x)


def _f(x, nd=4):
    return E._f(x, nd)


def _ci(ci, nd=4):
    if not ci or not (_fin(ci[0]) and _fin(ci[1])):
        return "n/a"
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def _e(x, nd=2):
    return f"{float(x):.{nd}e}" if _fin(x) else "n/a"


def disp(m):
    return DISPLAY.get(m, m)


def _set_of(m):
    if m in VARIANTS:
        return VARIANTS[m][1]
    return LOSO.get(m)


def _kind(m):
    if m in VARIANTS:
        return VARIANTS[m][0]
    return "K" if m in LOSO else m


# --------------------------------------------------------------------------------------------
# audited file access
class Audit:
    """The one place that opens files.  --val-only: refuses (Blinding) any path whose basename, or the basename of
    the file it resolves to, contains 'test_primary' or 'test_secondary'.  Records every path opened."""

    def __init__(self, val_only):
        self.val_only = bool(val_only)
        self.opened = []

    def path(self, path, what, must_exist=True):
        p = os.path.abspath(path)
        if self.val_only:
            for b in (os.path.basename(p), os.path.basename(os.path.realpath(p))):
                if "test_primary" in b or "test_secondary" in b:
                    raise Blinding(f"--val-only never opens a file named after a test split: refused {p} ({what})")
        if must_exist and not os.path.isfile(p):
            raise Refuse(f"expected file missing: {p} ({what})")
        if p not in self.opened:
            self.opened.append(p)
        return p

    def npy(self, path, what, mmap=False):
        p = self.path(path, what)
        try:
            return np.load(p, mmap_mode="r" if mmap else None, allow_pickle=False)
        except Exception as e:  # noqa: BLE001
            raise Refuse(f"cannot load {p} ({what}): {e!r}")

    def npz(self, path, what, keys):
        p = self.path(path, what)
        try:
            with np.load(p, allow_pickle=False) as f:
                miss = [k for k in keys if k not in f.files]
                if miss:
                    raise Refuse(f"{p} ({what}) lacks the arrays {miss}")
                return {k: f[k] for k in keys}
        except Refuse:
            raise
        except Exception as e:  # noqa: BLE001
            raise Refuse(f"cannot load {p} ({what}): {e!r}")

    def json(self, path, what):
        p = self.path(path, what)
        try:
            with open(p) as fh:
                return json.load(fh)
        except (OSError, ValueError) as e:
            raise Refuse(f"cannot read {p} ({what}): {e!r}")

    def csv_rows(self, path, what):
        p = self.path(path, what)
        with open(p, newline="") as fh:
            return list(csv.DictReader(fh))

    def file_info(self, path, what):
        p = self.path(path, what)
        with open(p, "rb") as fh:
            h = hashlib.sha256(fh.read()).hexdigest()
        return dict(path=p, modified_utc=_utc(os.stat(p).st_mtime), sha256=h, bytes=os.stat(p).st_size)


def check_wording(texts):
    """evaluate.FORBIDDEN plus pre-?specif and pre-?regist on every text (C7(e)); a hit is a refusal."""
    bad = []
    for name, t in texts.items():
        hits = [p for p in WORDING_PATTERNS if re.search(p, t, flags=re.IGNORECASE)]
        if hits:
            bad.append(f"{name}: {hits}")
    if bad:
        raise Refuse("generated text violates the wording rules (evaluate.FORBIDDEN plus pre-?specif, "
                     "pre-?regist); nothing was written:\n  - " + "\n  - ".join(bad))


def gather(mm, rows, dtype=np.float64):
    """Rows of a (memory-mapped) array in chunks, as dtype."""
    out = np.empty((rows.size,) + tuple(mm.shape[1:]), dtype=dtype)
    for a in range(0, rows.size, CHUNK):
        out[a:a + CHUNK] = mm[rows[a:a + CHUNK]]
    return out


# --------------------------------------------------------------------------------------------
# bootstrap: evaluate.bootstrap_ratio with the same draws and arithmetic, plus the 97.5 % interval and the MDR
_DRAWS = {}


def _count_matrix(k, n_boot, seed):
    """C[b, s] = how often subject s is drawn in resample b: evaluate.bootstrap_ratio's draws
    (numpy default_rng(seed).integers(0, k, size=(n_boot, k)), fresh for every call there), cached by (k, n_boot,
    seed), which reproduces them exactly."""
    key = (int(k), int(n_boot), int(seed))
    C = _DRAWS.get(key)
    if C is None:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, k, size=(n_boot, k))
        C = np.zeros((n_boot, k))
        np.add.at(C, (np.arange(n_boot)[:, None], draws), 1.0)
        C.setflags(write=False)
        _DRAWS[key] = C
    return C


def bootstrap_ratio(sse1, sse2, N, n_boot, seed):
    """evaluate.bootstrap_ratio (argument contract: sse* (S, P, G, 3) seed-averaged squared-error sums, N (S, P, G)
    frame counts; a subject is present when it has frames; frame-weighted ratio sqrt(sum n_s MSE1_s / sum n_s
    MSE2_s); paired resampling of the present subjects; 95 % percentile interval), plus ci975 = the 1.25th and
    98.75th percentiles of the same resamples and mdr = the half-width of the 95 % interval."""
    nan = float("nan")
    n_s = N.sum(axis=(1, 2))
    present = n_s > 0
    k = int(present.sum())
    res = dict(n_subjects=k, n_frames=int(n_s.sum()), n_boot=int(n_boot), seed=int(seed), present=present)
    if k == 0:
        return dict(res, ratio=nan, ci95=[nan, nan], ci975=[nan, nan], ratio_unweighted=nan,
                    ci95_unweighted=[nan, nan], half_width=nan, half_width_975=nan, mdr=nan,
                    half_width_unweighted=nan, per_subject_mse1=[], per_subject_mse2=[], per_subject_n=[])
    e1 = sse1.sum(axis=(1, 2, 3))[present] / 3.0
    e2 = sse2.sum(axis=(1, 2, 3))[present] / 3.0
    ns = n_s[present]
    m1, m2 = e1 / ns, e2 / ns
    with np.errstate(divide="ignore", invalid="ignore"):
        obs = math.sqrt(e1.sum() / e2.sum()) if e2.sum() > 0 else nan
        obs_u = math.sqrt(m1.mean() / m2.mean()) if m2.mean() > 0 else nan
        C = _count_matrix(k, n_boot, seed)
        bw = np.sqrt((C @ e1) / (C @ e2))
        bu = np.sqrt((C @ m1) / (C @ m2))
    okw, oku = np.isfinite(bw).any(), np.isfinite(bu).any()
    ci = [float(np.nanpercentile(bw, 2.5)), float(np.nanpercentile(bw, 97.5))] if okw else [nan, nan]
    ci975 = [float(np.nanpercentile(bw, 1.25)), float(np.nanpercentile(bw, 98.75))] if okw else [nan, nan]
    ciu = [float(np.nanpercentile(bu, 2.5)), float(np.nanpercentile(bu, 97.5))] if oku else [nan, nan]
    return dict(res, ratio=obs, ci95=ci, ci975=ci975, ratio_unweighted=obs_u, ci95_unweighted=ciu,
                half_width=(ci[1] - ci[0]) / 2, half_width_975=(ci975[1] - ci975[0]) / 2, mdr=(ci[1] - ci[0]) / 2,
                half_width_unweighted=(ciu[1] - ciu[0]) / 2,
                per_subject_mse1=[float(x) for x in m1], per_subject_mse2=[float(x) for x in m2],
                per_subject_n=[int(x) for x in ns])


def bootstrap_matches_evaluate(sse1, sse2, N, n_boot, seed):
    """The check of the local copy against evaluate.bootstrap_ratio on one input: (identical?, details)."""
    a = bootstrap_ratio(sse1, sse2, N, n_boot, seed)
    b = E.bootstrap_ratio(sse1, sse2, N, n_boot, seed)
    same = (a["n_subjects"] == b["n_subjects"] and a["n_frames"] == b["n_frames"]
            and _same_float(a["ratio"], b["ratio"]) and all(_same_float(x, y) for x, y in zip(a["ci95"], b["ci95"]))
            and _same_float(a["ratio_unweighted"], b["ratio_unweighted"])
            and all(_same_float(x, y) for x, y in zip(a["ci95_unweighted"], b["ci95_unweighted"])))
    return bool(same), dict(local=dict(ratio=a["ratio"], ci95=a["ci95"]), evaluate=dict(ratio=b["ratio"], ci95=b["ci95"]))


def _same_float(x, y):
    if _fin(x) and _fin(y):
        return float(x) == float(y)
    return (not _fin(x)) and (not _fin(y))


# --------------------------------------------------------------------------------------------
# trials, contact runs (S3, run positions) and swing distances: contact flags only, every row
def trial_rows(trials, trial_id):
    """Per row the first and last row of its trial (trials.csv start_row, n_frames); checks that the trials tile
    rows 0..N-1 and that frames.npz trial_id of every row is its trial's id."""
    N = trial_id.size
    tid = np.array([int(r["trial_id"]) for r in trials], dtype=np.int64)
    st = np.array([int(r["start_row"]) for r in trials], dtype=np.int64)
    nf = np.array([int(r["n_frames"]) for r in trials], dtype=np.int64)
    o = np.argsort(st, kind="stable")
    tid, st, nf = tid[o], st[o], nf[o]
    if st.size == 0 or st[0] != 0 or (nf <= 0).any() or not (st[1:] == st[:-1] + nf[:-1]).all() \
            or int(st[-1] + nf[-1]) != N:
        raise Refuse("trials.csv start_row / n_frames do not tile the dataset rows 0..N-1")
    tstart = np.repeat(st, nf)
    tend = tstart + np.repeat(nf - 1, nf)
    bad = int((np.repeat(tid, nf) != trial_id).sum())
    if bad:
        raise Refuse(f"frames.npz trial_id differs from the trials.csv row mapping on {bad} rows")
    return tstart, tend, dict(n_trials=int(tid.size), n_rows=int(N), trial_id_mismatch_rows=bad)


def contact_structure(stance, air_l, S2mask, tstart, tend):
    """Runs of consecutive frames with stance and air_l within a trial; per row the run-position bin (-1 outside a
    run), S3 = S2 & run interior (at least S3_HEAD frames after the run's first, at least S3_TAIL before its last
    frame); per swing row the distance bin to the nearest stance frame of the same trial (A10 bins and the C4
    bins; -1 on stance rows; a trial without stance -> the last bin)."""
    N = stance.size
    ar = np.arange(N, dtype=np.int64)
    m = stance & air_l
    prev_m = np.zeros(N, dtype=bool)
    prev_m[1:] = m[:-1]
    next_m = np.zeros(N, dtype=bool)
    next_m[:-1] = m[1:]
    run_start = m & (~prev_m | (ar == tstart))
    run_end = m & (~next_m | (ar == tend))
    s_idx, e_idx = np.flatnonzero(run_start), np.flatnonzero(run_end)
    if s_idx.size != e_idx.size or (s_idx > e_idx).any() or (tstart[s_idx] != tstart[e_idx]).any():
        raise RuntimeError("contact runs: starts and ends do not pair within trials")
    mrows = np.flatnonzero(m)
    rid = np.cumsum(run_start)[mrows] - 1
    pos = mrows - s_idx[rid]
    to_end = e_idx[rid] - mrows
    if (pos < 0).any() or (to_end < 0).any():
        raise RuntimeError("contact runs: negative position")
    pos_bin = np.full(N, -1, dtype=np.int8)
    pos_bin[mrows] = (pos >= 10).astype(np.int8) + (pos >= 20) + (pos >= 40)
    interior = np.zeros(N, dtype=bool)
    interior[mrows] = (pos >= S3_HEAD) & (to_end >= S3_TAIL)
    S3 = S2mask & interior
    run_len = e_idx - s_idx + 1
    del prev_m, next_m, run_start, run_end, rid, pos, to_end
    big = np.iinfo(np.int64).max
    prev = np.where(stance, ar, -1)
    np.maximum.accumulate(prev, out=prev)
    okp = prev >= tstart
    nxt = np.where(stance, ar, big)
    nxt = np.minimum.accumulate(nxt[::-1])[::-1]
    okn = nxt <= tend
    sw = ~stance
    swr = np.flatnonzero(sw)
    d = np.full(swr.size, big, dtype=np.int64)
    p_ok, n_ok = okp[swr], okn[swr]
    d[p_ok] = (swr - prev[swr])[p_ok]
    dn = nxt[swr] - swr
    d = np.where(n_ok, np.minimum(d, dn), d)
    nost = ~p_ok & ~n_ok
    del prev, nxt, okp, okn, dn
    if (d[~nost] < 1).any():
        raise RuntimeError("swing distance below 1 frame")
    dist_bin = np.full(N, -1, dtype=np.int8)
    db = (d >= 6).astype(np.int8) + (d >= 11) + (d >= 21)
    db[nost] = 3
    dist_bin[swr] = db
    c4_bin = np.full(N, -1, dtype=np.int8)
    cb = (d >= 6).astype(np.int8) + (d >= 11) + (d >= 21) + (d >= 41)
    cb[nost] = 4
    c4_bin[swr] = cb
    no_stance_trial = np.zeros(N, dtype=bool)
    no_stance_trial[swr[nost]] = True
    return dict(in_run=m, pos_bin=pos_bin, interior=interior, S3=S3, dist_bin=dist_bin, c4_bin=c4_bin,
                no_stance_trial=no_stance_trial,
                summary=dict(n_runs=int(s_idx.size), run_frames=int(mrows.size),
                             run_length_median=float(np.median(run_len)) if run_len.size else None,
                             run_length_max=int(run_len.max()) if run_len.size else None,
                             swing_rows_without_stance_in_trial=int(nost.sum())))


# --------------------------------------------------------------------------------------------
# inputs
class Ctx(types.SimpleNamespace):
    pass


def load_inputs(a, audit, splits):
    """Dataset, balance and run inputs with every refusal check that needs no prediction; usable rows per split."""
    c = Ctx(splits=tuple(splits), mode=a.mode, n_boot=int(a.n_boot), seed=int(a.seed), checks=[], notes=[])
    ds, bal = os.path.abspath(a.dataset), os.path.abspath(a.balance)
    c.meta = audit.json(os.path.join(ds, "meta.json"), "dataset meta.json")
    if c.meta.get("created") != EXPECTED_CREATED:
        raise Refuse(f"dataset meta.json created {c.meta.get('created')!r}; A10 uses the dataset_a7 build "
                     f"{EXPECTED_CREATED}")
    if E.split_version(c.meta) != "2":
        raise Refuse("the dataset is not split version 2 (Amendment A7 item 2)")
    c.bmeta = audit.json(os.path.join(bal, "meta.json"), "balance meta.json")
    if c.bmeta.get("schema") != "balance_a10":
        raise Refuse(f"balance meta.json schema {c.bmeta.get('schema')!r}, expected 'balance_a10'")
    if (c.bmeta.get("dataset") or {}).get("created") != EXPECTED_CREATED:
        raise Refuse(f"balance meta.json names the dataset stamp {(c.bmeta.get('dataset') or {}).get('created')!r}, "
                     f"not {EXPECTED_CREATED}")
    failed = (c.bmeta.get("checks") or {}).get("failed")
    if failed:
        raise Refuse(f"balance meta.json lists failed builder checks: {failed}")
    c.lumbar = audit.json(os.path.join(bal, "lumbar.json"), "balance lumbar.json")
    c.labels = list(c.meta["labels"])
    c.targets = list(c.meta["target_names"])
    fr = audit.npz(os.path.join(ds, "frames.npz"), "frames.npz",
                   ("valid", "stance", "subj", "mode", "cond", "label_id", "trial_id", "split"))
    c.valid = fr["valid"].astype(bool)
    c.stance = fr["stance"].astype(bool)
    c.subj = fr["subj"].astype(np.int64)
    c.fmode = fr["mode"].astype(np.int64)
    c.cond = fr["cond"].astype(np.float64)
    c.label_id = fr["label_id"].astype(np.int64)
    c.split = fr["split"].astype(np.int64)
    trial_id = fr["trial_id"].astype(np.int64)
    del fr
    N = c.valid.size
    c.N_rows = N
    if int(c.meta["counts"]["n_frames"]) != N:
        raise Refuse(f"frames.npz has {N} rows, meta.json counts n_frames {c.meta['counts']['n_frames']}")
    fl = audit.npz(os.path.join(bal, "flags.npz"), "flags.npz", ("S1", "S2", "finite_wstar", "air_l_ss", "air_l"))
    c.flags = {k: v.astype(bool) for k, v in fl.items()}
    for k, v in c.flags.items():
        if v.shape != (N,):
            raise Refuse(f"flags.npz {k} has shape {v.shape}, expected ({N},)")
    if (c.flags["S1"] & ~c.flags["S2"]).any():
        raise Refuse("flags.npz: S1 is not within S2")
    for k in ("S1", "S2"):
        if (c.flags[k] & ~(c.valid & c.stance)).any():
            raise Refuse(f"flags.npz: {k} holds frames that are not valid stance frames")
    trials = audit.csv_rows(os.path.join(ds, "trials.csv"), "trials.csv")
    if len(trials) != int(c.meta["counts"]["n_trials"]):
        raise Refuse(f"trials.csv has {len(trials)} rows, meta.json counts n_trials {c.meta['counts']['n_trials']}")
    tstart, tend, c.row_mapping = trial_rows(trials, trial_id)
    del trial_id
    c.cs = contact_structure(c.stance, c.flags["air_l"], c.flags["S2"], tstart, tend)
    del tstart, tend
    if (c.cs["S3"] & ~c.flags["S2"]).any():
        raise RuntimeError("S3 is not within S2")
    if (c.flags["S1"] & ~c.cs["in_run"]).any() or (c.flags["S2"] & ~c.cs["in_run"]).any():
        raise RuntimeError("an S1 or S2 frame lies outside the stance & air_l runs")
    # big arrays (memory-mapped; only the rows of the split list and of the training split are gathered)
    c.Y = audit.npy(os.path.join(ds, "Y.npy"), "Y.npy", mmap=True)
    c.tau0n = audit.npy(os.path.join(ds, "tau0n.npy"), "tau0n.npy", mmap=True)
    c.Bg = audit.npy(os.path.join(ds, "Bg.npy"), "Bg.npy (Bg_h)", mmap=True)
    c.w_bw = audit.npy(os.path.join(ds, "w_bw.npy"), "w_bw.npy", mmap=True)
    c.w_star = audit.npy(os.path.join(bal, "w_star.npy"), "w_star.npy (w*_h)", mmap=True)
    for name, arr, shp in (("Y", c.Y, (N, 3)), ("tau0n", c.tau0n, (N, 3)), ("Bg", c.Bg, (N, 3, 6)),
                           ("w_bw", c.w_bw, (N, 6)), ("w_star", c.w_star, (N, 6))):
        if tuple(arr.shape) != shp:
            raise Refuse(f"{name} has shape {arr.shape}, expected {shp}")
    # subjects, groups
    c.subject_nums = sorted({E.S.subject_num(s) for s in c.meta["subjects"]})
    c.subject_names = [f"AB{k:02d}" for k in c.subject_nums]
    c.n_subj = len(c.subject_nums)
    lut = np.full(max(max(c.subject_nums), int(c.subj.max())) + 1, -1, dtype=np.int64)
    for i, k in enumerate(c.subject_nums):
        lut[k] = i
    c.lut = lut
    c.val_mask = np.array([k in S2.VAL_SUBJECTS for k in c.subject_nums])
    c.val_names = [s for s, v in zip(c.subject_names, c.val_mask) if v]
    c.groups_def = E.groups_for(c.meta)
    c.lab_str = np.array(c.labels + [""])
    # usable rows per split (Y finiteness on the rows of that split only)
    c.usable = {}
    for sp in splits:
        c.usable[sp] = usable_rows(E.SPLIT_CODE[sp], c.valid, c.split, c.Y)
    c.train_rows = usable_rows(S2.SPLIT_TRAIN, c.valid, c.split, c.Y)
    check_runs(a, audit, c)
    return c


def usable_rows(code, valid, split, Ymm):
    rows = np.flatnonzero(valid & (split == code))
    fin = np.ones(rows.size, dtype=bool)
    for a in range(0, rows.size, CHUNK):
        fin[a:a + CHUNK] = np.isfinite(np.asarray(Ymm[rows[a:a + CHUNK]])).all(axis=1)
    return rows[fin].astype(np.int64)


def _config_check(audit, run_dir, model, seed):
    cfg = audit.json(os.path.join(run_dir, "config.json"), f"{os.path.basename(run_dir)} config.json")
    audit.path(os.path.join(run_dir, "done.txt"), f"{os.path.basename(run_dir)} done.txt")
    if str(cfg.get("dataset_created")) != EXPECTED_CREATED:
        raise Refuse(f"{run_dir}/config.json records dataset_created {cfg.get('dataset_created')!r}, not "
                     f"{EXPECTED_CREATED}")
    if cfg.get("model") != model or int(cfg.get("seed", -1)) != int(seed):
        raise Refuse(f"{run_dir}/config.json names model {cfg.get('model')!r} seed {cfg.get('seed')!r}, expected "
                     f"{model!r} seed {seed}")
    return dict(run=os.path.basename(run_dir), config_id=cfg.get("config_id"), dataset_created=cfg.get("dataset_created"))


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def check_runs(a, audit, c):
    """config.json stamps, done.txt, repro.json (reproduced, maxima, n, and the md5 of every file it recorded:
    wrench_<split>.npy, the idx copy, the run's idx_<split>.npy and pred_<split>.npy), the presence of the G and
    A@B predictions of every split and of the A7 reference files, and every idx file against the usable rows
    (refusals; all before any prediction is read)."""
    res, inf = os.path.abspath(a.results), os.path.abspath(a.infer)
    c.runs = {"B": {}, "G": {}, "A@B": {}}
    c.repro, c.repro_meta = {}, {}
    for s in SEEDS:
        rb = B_RUN.format(s)
        c.runs["B"][s] = _config_check(audit, os.path.join(res, rb), "B", s)
        rep = audit.json(os.path.join(inf, rb, "repro.json"), f"{rb} repro.json")
        if rep.get("reproduced") is not True:
            raise Refuse(f"{rb} repro.json: reproduced is {rep.get('reproduced')!r} (infer_a10 did not reproduce the "
                         "stored predictions)")
        if rep.get("dataset_created") != EXPECTED_CREATED:
            raise Refuse(f"{rb} repro.json: dataset_created {rep.get('dataset_created')!r}")
        c.repro_meta[rb] = dict(started_utc=rep.get("started_utc"), finished_utc=rep.get("finished_utc"))
        c.repro[s] = {}
        for sp in c.splits:
            e = (rep.get("splits") or {}).get(sp)
            if not isinstance(e, dict):
                raise Refuse(f"{rb} repro.json has no entry for split {sp}")
            for key in ("max_abs_diff", "max_abs_diff_f64_from_saved_wrench"):
                v = e.get(key)
                if not _fin(v) or float(v) > TOL_REPRO:
                    raise Refuse(f"{rb} repro.json split {sp}: {key} is missing or above {TOL_REPRO:g} N m/kg")
            if e.get("reproduced") is not True:
                raise Refuse(f"{rb} repro.json split {sp}: reproduced is not true")
            if int(e.get("n", -1)) != c.usable[sp].size:
                raise Refuse(f"{rb} repro.json split {sp}: n {e.get('n')} differs from the {c.usable[sp].size} usable "
                             "rows")
            # the files must be the ones infer_a10 reproduced: a change of w_hat in the null space of a frame's
            # 3 x 6 Bg_h passes the rebuild check but changes F3, K and P2
            files = e.get("files") if isinstance(e.get("files"), dict) else {}
            for key, where, pat in REPRO_FILES:
                fn = pat.format(sp)
                p = audit.path(os.path.join(inf if where == "infer" else res, rb, fn), f"{rb} {fn} ({where})")
                rec = files.get(key) if isinstance(files.get(key), dict) else {}
                if not rec.get("md5"):
                    raise Refuse(f"{rb} repro.json split {sp}: no md5 recorded for {key}")
                if _md5(p) != rec["md5"]:
                    raise Refuse(f"{rb} {fn} ({where}) differs from the file that repro.json recorded as {key} (md5): "
                                 "it is not the file infer_a10 reproduced")
            c.repro[s][sp] = dict(n=int(e["n"]), max_abs_diff=float(e["max_abs_diff"]),
                                  mean_abs_diff=e.get("mean_abs_diff"),
                                  max_abs_diff_f64=float(e["max_abs_diff_f64_from_saved_wrench"]),
                                  md5_verified=[k for k, _, _ in REPRO_FILES])
        for m, pat in COMP_RUNS.items():
            rn = pat.format(s)
            c.runs[m][s] = _config_check(audit, os.path.join(res, rn), "A" if m == "A@B" else m, s)
            for sp in c.splits:
                audit.path(os.path.join(res, rn, f"pred_{sp}.npy"), f"{rn} pred_{sp}.npy")
    a7 = os.path.abspath(a.a7_final)
    audit.path(os.path.join(a7, "gates.json"), "eval_a7/final gates.json")
    audit.path(os.path.join(a7, "a7", "curves.csv"), "eval_a7/final/a7 curves.csv")
    if c.mode == "final":
        audit.path(os.path.join(a7, "a7", "ratios.csv"), "eval_a7/final/a7 ratios.csv")
    for sp in c.splits:
        want = c.usable[sp]
        for s in SEEDS:
            rb = B_RUN.format(s)
            i_run = audit.npy(os.path.join(res, rb, f"idx_{sp}.npy"), f"{rb} idx_{sp}.npy")
            i_cpy = audit.npy(os.path.join(inf, rb, f"idx_{sp}.npy"), f"{rb} infer idx_{sp}.npy")
            if i_run.ndim != 1 or i_run.dtype.kind not in "iu" or not np.array_equal(i_run, want):
                raise Refuse(f"{rb} idx_{sp}.npy ({i_run.size} rows) differs from the {want.size} usable {sp} rows")
            if not np.array_equal(i_cpy, i_run):
                raise Refuse(f"{inf}/{rb}/idx_{sp}.npy differs from the run's idx_{sp}.npy")
            for m, pat in COMP_RUNS.items():
                rn = pat.format(s)
                i_c = audit.npy(os.path.join(res, rn, f"idx_{sp}.npy"), f"{rn} idx_{sp}.npy")
                if i_c.ndim != 1 or not np.array_equal(i_c, want):
                    raise Refuse(f"{rn} idx_{sp}.npy ({i_c.size} rows) differs from the {want.size} usable {sp} rows")


# --------------------------------------------------------------------------------------------
# groups and cells (evaluate.Data, evaluate_a7.DataA7 and evaluate_a7.build_cells, restricted to one split)
def split_groups(c, sp, rows):
    """Group index per row by splits_a7.condition_groups() (first match, as evaluate.Data); in the val split the
    validation subjects' level-ground 'walk' frames form a group of their own, the 0 deg reference of
    evaluate_a7.DataA7 (count checked against meta.json)."""
    defs = list(c.groups_def[sp])
    md, cd = c.fmode[rows], c.cond[rows]
    lab = c.lab_str[c.label_id[rows]]
    g = np.full(rows.size, -1, dtype=np.int64)
    for gi, (name, mcode, cv, labs) in enumerate(defs):
        m = md == mcode
        if cv is not None:
            m &= np.abs(cd - cv) <= E.S.COND_TOL
        if labs is not None:
            m &= np.isin(lab, labs)
        g[m & (g < 0)] = gi
    names = [x[0] for x in defs]
    if (g < 0).any():
        raise Refuse(f"{sp}: {int((g < 0).sum())} usable frames lie outside the condition cells of "
                     "splits_a7.condition_groups()")
    ref_group, n_ref = None, None
    if sp == "val":
        if not np.isin(c.subj[rows], S2.VAL_SUBJECTS).all():
            raise Refuse("the val split holds frames of subjects outside AB10, AB15, AB20, AB27 (A7 item 2(a))")
        if E7.REF_LABEL not in c.labels:
            raise Refuse(f"label {E7.REF_LABEL!r} is not in meta.json labels")
        ref = (md == S2.MODE_CODES["levelground"]) & (lab == E7.REF_LABEL)
        if "level ground" not in names:
            raise Refuse(f"val cells {names} have no 'level ground' cell")
        lg = names.index("level ground")
        if (g[ref] != lg).any():
            raise Refuse("level-ground 'walk' frames outside the level ground cell")
        ref_group = len(names)
        g[ref] = ref_group
        names = names + [E7.REF_GROUP_NAME]
        names[lg] = E7.LG_OTHER_NAME
        n_ref = int(ref.sum())
        want = (c.meta.get("counts") or {}).get("val_subjects_levelground_walk_usable")
        if want is not None and int(want) != n_ref:
            raise Refuse(f"{n_ref} usable level-ground 'walk' frames of the validation subjects in the val split, "
                         f"meta.json counts {want}")
    return g, names, ref_group, n_ref


def series_cells(sp, names):
    """evaluate_a7.build_cells for the series of one test split: per condition value (or all of them) and
    direction (both, ascent, descent), as lists of group indices."""
    series = "ramp" if sp == "test_primary" else "stair"
    spec = E7.SERIES[series]
    defs = list(S2.condition_groups()[sp])
    if names[:len(defs)] != [x[0] for x in defs] or len(names) != len(defs):
        raise Refuse(f"{sp}: the cells {names} are not those of splits_a7.condition_groups()")
    where = {}
    for gi, (name, mcode, cv, labs) in enumerate(defs):
        if (mcode != S2.MODE_CODES[spec["mode"]] or cv is None or labs is None or len(labs) != 1
                or not str(labs[0]).startswith(spec["mode"])):
            raise Refuse(f"{sp}: unexpected condition cell {name!r}")
        where[(round(float(cv), 6), str(labs[0])[len(spec["mode"]):])] = gi
    cells = []
    for v in list(spec["values"]) + [None]:
        for dirn in E7.DIRECTIONS:
            dsel = ("ascent", "descent") if dirn == "both" else (dirn,)
            gl = sorted(gi for (cv, dd), gi in where.items() if dd in dsel and (v is None or cv == round(v, 6)))
            if (v is None and not gl) or (v is not None and len(gl) != len(dsel)):
                raise Refuse(f"{sp}: no cell for {E7._cell_name(series, v, dirn)}")
            cells.append(dict(key=E7.cell_key(series, v, dirn), name=E7._cell_name(series, v, dirn), series=series,
                              split=sp, cond=v, direction=dirn, groups=gl))
    return cells


def split_cells(sp, names, ref_group):
    """(ratio cells, diagnostic cells) of a split."""
    if sp == "val":
        ratio = [dict(key=E7.VAL_KEY, name=E7.VAL_NAME, series="validation", split="val", cond=None,
                      direction="none", groups=None),
                 dict(key=E7.REF_KEY, name=E7.REF_NAME, series="reference", split="val", cond=0.0,
                      direction="none", groups=[ref_group])]
        diag = ratio + [dict(key="validation|treadmill|none", name="validation frames, treadmill", series="validation",
                             split="val", cond=None, direction="none", groups=[names.index("treadmill")]),
                        dict(key="validation|levelground|none", name="validation frames, level ground (all labels)",
                             series="validation", split="val", cond=None, direction="none",
                             groups=sorted([names.index(E7.LG_OTHER_NAME), ref_group]))]
        return ratio, diag
    cells = series_cells(sp, names)
    return cells, cells


def load_split(c, sp):
    """The usable rows of one split with every per-row array the variants, cells and diagnostics need (float64)."""
    rows = c.usable[sp]
    d = Ctx(name=sp, rows=rows, n=int(rows.size))
    d.Y = gather(c.Y, rows)
    d.tau0n = gather(c.tau0n, rows)
    d.Bg = gather(c.Bg, rows)
    d.w_bw = gather(c.w_bw, rows)
    d.w_star = gather(c.w_star, rows)
    d.stance = c.stance[rows]
    d.sets = {"S1": c.flags["S1"][rows], "S2": c.flags["S2"][rows], "S3": c.cs["S3"][rows]}
    if not np.isfinite(d.Y).all():
        raise RuntimeError(f"{sp}: non-finite Y on usable rows")
    if not (np.isfinite(d.tau0n).all() and np.isfinite(d.Bg).all()):
        raise Refuse(f"{sp}: tau0n or Bg is not finite on every usable row")
    if not np.isfinite(d.w_bw).all():
        raise Refuse(f"{sp}: w_bw is not finite on every usable row (ORACLE and the K fit need it)")
    if not np.array_equal(np.isfinite(d.w_star).all(axis=1), d.stance):
        raise Refuse(f"{sp}: w_star is not finite exactly on the stance rows")
    for X in SETS:
        if (d.sets[X] & ~d.stance).any():
            raise RuntimeError(f"{sp}: {X} holds swing rows")
    d.si = c.lut[c.subj[rows]]
    if (d.si < 0).any():
        raise Refuse(f"{sp}: frames of a subject that meta.json does not list")
    d.g, d.groups, d.ref_group, d.n_ref = split_groups(c, sp, rows)
    d.G = len(d.groups)
    d.dist_bin = c.cs["dist_bin"][rows].astype(np.int64)
    d.c4_bin = c.cs["c4_bin"][rows].astype(np.int64)
    d.pos_bin = c.cs["pos_bin"][rows].astype(np.int64)
    d.no_stance_trial = c.cs["no_stance_trial"][rows]
    if not np.array_equal(d.dist_bin >= 0, ~d.stance):
        raise RuntimeError(f"{sp}: the swing-distance bins do not cover exactly the swing rows")
    d.nc = c.n_subj * NP * d.G
    d.cell, d.N = {}, {}
    for X in SETS:
        if (d.sets[X] & (d.pos_bin < 0)).any():
            raise RuntimeError(f"{sp}: a {X} frame without a run position")
        phase = np.where(~d.stance, d.dist_bin, np.where(d.sets[X], 5 + d.pos_bin, PH_OUT))
        d.cell[X] = (d.si * NP + phase) * d.G + d.g
        d.N[X] = np.bincount(d.cell[X], minlength=d.nc).reshape(c.n_subj, NP, d.G).astype(np.float64)
    d.set_rows = {X: np.flatnonzero(d.sets[X]) for X in SETS}
    d.swing_rows = np.flatnonzero(~d.stance)
    d.ratio_cells, d.diag_cells = split_cells(sp, d.groups, d.ref_group)
    return d


# --------------------------------------------------------------------------------------------
# variants (C6)
def _replace(y_base, tau0n, Bg, r, w):
    """y_base with the rows r replaced by tau0n + Bg_h w' (w: (len(r), 6))."""
    y = y_base.copy()
    if r.size:
        y[r] = tau0n[r] + np.einsum("nij,nj->ni", Bg[r], w)
    return y


def k_wrench(wh, wst, k):
    """w_hat + K (w*_h - w_hat), K = diag(k); k (6,) or per row (n, 6)."""
    k = np.asarray(k, dtype=np.float64)
    return wh + (k[None, :] if k.ndim == 1 else k) * (wst - wh)


def build_variants(d, w_hat, kfull, kloso=None):
    """y (n, 3) of B and the 12 variants of C6 (and the LOSO K variants when kloso is given) on a split's rows."""
    tau0n, Bg, ws = d.tau0n, d.Bg, d.w_star
    yB = tau0n + np.einsum("nij,nj->ni", Bg, w_hat)
    out = {"B": yB}
    sw = d.swing_rows
    yZ = _replace(yB, tau0n, Bg, sw, np.zeros((sw.size, 6)))
    out["Z"] = yZ
    for X in SETS:
        r = d.set_rows[X]
        wh, wst = w_hat[r], ws[r]
        sfx = "" if X == "S1" else f"-{X}"
        out["W6" + sfx] = _replace(yB, tau0n, Bg, r, wst)
        out["F3" + sfx] = _replace(yB, tau0n, Bg, r, np.concatenate([wst[:, :3], wh[:, 3:]], axis=1))
        out["K" + sfx] = _replace(yB, tau0n, Bg, r, k_wrench(wh, wst, kfull[X]))
    r = d.set_rows["S1"]
    out["Z+W6"] = _replace(yZ, tau0n, Bg, r, ws[r])
    out["Z+K"] = _replace(yZ, tau0n, Bg, r, k_wrench(w_hat[r], ws[r], kfull["S1"]))
    if kloso is not None:
        for name, X in LOSO.items():
            r = d.set_rows[X]
            out[name] = _replace(yB, tau0n, Bg, r, k_wrench(w_hat[r], ws[r], kloso[X][d.si[r]]))
    return out


def _maxabs(a, b, rows=None):
    if rows is not None:
        if rows.size == 0:
            return 0.0
        a, b = a[rows], b[rows]
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def structure_checks(d, ys, w_hat, kfull, kloso):
    """Each variant differs from B only where C6 says (exact copies elsewhere); F3 only through the force
    components; K with k = 0 equals B and with k = 1 equals W6; Z+W6 and Z+K are their parts."""
    yB = ys["B"]
    st_rows = np.flatnonzero(d.stance)
    out = {}
    out["Z_vs_B_off_swing_max"] = _maxabs(ys["Z"], yB, st_rows)
    out["Z_rows_changed_on_swing"] = int((ys["Z"][d.swing_rows] != yB[d.swing_rows]).any(axis=1).sum())
    for X in SETS:
        sfx = "" if X == "S1" else f"-{X}"
        off = np.flatnonzero(~d.sets[X])
        r = d.set_rows[X]
        for kind in ("W6", "F3", "K"):
            out[f"{kind}{sfx}_vs_B_off_set_max"] = _maxabs(ys[kind + sfx], yB, off)
        wh, wst = w_hat[r], d.w_star[r]
        force_only = np.einsum("nij,nj->ni", d.Bg[r][:, :, :3], wst[:, :3] - wh[:, :3])
        out[f"F3{sfx}_minus_B_vs_force_part_max"] = (float(np.max(np.abs((ys["F3" + sfx][r] - yB[r]) - force_only)))
                                                    if r.size else 0.0)
        y0 = _replace(yB, d.tau0n, d.Bg, r, k_wrench(wh, wst, np.zeros(6)))
        y1 = _replace(yB, d.tau0n, d.Bg, r, k_wrench(wh, wst, np.ones(6)))
        out[f"K{sfx}_k0_vs_B_max"] = _maxabs(y0, yB)
        out[f"K{sfx}_k1_vs_W6{sfx}_max"] = _maxabs(y1, ys["W6" + sfx])
        if kloso is not None:
            nm = [n for n, s in LOSO.items() if s == X][0]
            out[f"{nm}_vs_B_off_set_max"] = _maxabs(ys[nm], yB, off)
    s1 = d.set_rows["S1"]
    other = np.flatnonzero(d.stance & ~d.sets["S1"])
    for zk, k in (("Z+W6", "W6"), ("Z+K", "K")):
        out[f"{zk}_vs_{k}_on_S1_max"] = _maxabs(ys[zk], ys[k], s1)
        out[f"{zk}_vs_Z_on_swing_max"] = _maxabs(ys[zk], ys["Z"], d.swing_rows)
        out[f"{zk}_vs_B_elsewhere_max"] = _maxabs(ys[zk], yB, other)
    ok = True
    for key, v in out.items():
        if key == "Z_rows_changed_on_swing":
            continue
        if not (v <= structure_tol(key)):
            ok = False
    return ok, out


def structure_tol(key):
    """Exact copies must agree exactly; recomputations agree to the rounding of float64."""
    if "force_part" in key:
        return TOL_F3
    if "_k1_" in key:
        return TOL_K1
    if "_k0_" in key:
        return 1e-12
    return 0.0


# --------------------------------------------------------------------------------------------
# K (C6, C7(c)-(d))
def k_design(Bg, w_hat, w_star, w_bw):
    """Per frame the 3 x 6 block A_n = Bg_n diag(d_n), d_n = w*_n - w_hat_n, and b_n = Bg_n (w_bw_n - w_hat_n):
    the joint-moment residual against Bg_h w_bw is r_n(k) = Bg_n (w_hat_n - w_bw_n) + Bg_n diag(d_n) k = A_n k - b_n."""
    A3 = Bg * (w_star - w_hat)[:, None, :]
    b3 = np.einsum("nij,nj->ni", Bg, w_bw - w_hat)
    return A3, b3


def fit_k(A, b):
    """The K that is used (C6): scipy.optimize.lsq_linear(A, b, bounds=(0, 1))."""
    r = lsq_linear(A, b, bounds=(0.0, 1.0))
    return np.asarray(r.x, dtype=np.float64), dict(method="lsq_linear default (trf)", status=int(r.status),
                                                    message=str(r.message), nit=int(r.nit), cost=float(r.cost),
                                                    active_mask=[int(x) for x in r.active_mask])


def k_fit_report(A3, b3):
    n = int(A3.shape[0])
    A, b = A3.reshape(-1, 6), b3.reshape(-1)
    if n < 3:
        raise Refuse(f"K fit on {n} frames")
    k, info = fit_k(A, b)
    ku, _, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    ru = A @ ku - b
    rss_u = float(ru @ ru)
    dof = A.shape[0] - 6
    try:
        se = np.sqrt(np.clip(np.diag((rss_u / dof) * np.linalg.inv(A.T @ A)), 0.0, None))
    except np.linalg.LinAlgError:
        se = np.full(6, np.nan)
    rk = A @ k - b
    obj_k, obj0 = float(rk @ rk), float(b @ b)
    try:
        kb = lsq_linear(A, b, bounds=(0.0, 1.0), method="bvls").x
        bvls = float(np.max(np.abs(kb - k)))
    except Exception as e:  # noqa: BLE001
        bvls = f"bvls failed: {e!r}"
    return dict(n_frames=n, n_rows=3 * n, k=[float(x) for x in k], k_unconstrained=[float(x) for x in ku],
                se_unconstrained=[float(x) for x in se], singular_values=[float(x) for x in sv], rank=int(rank),
                condition_number=float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else None,
                objective_k0=obj0, objective_fitted=obj_k, objective_unconstrained=rss_u,
                rmse_k0=math.sqrt(obj0 / (3 * n)), rmse_fitted=math.sqrt(obj_k / (3 * n)),
                rmse_unconstrained=math.sqrt(rss_u / (3 * n)), lsq=info, bvls_max_abs_diff_to_used=bvls)


def k_loso(c, A3, b3, si_rows):
    """Leave one validation subject out: the K of the other three validation subjects' frames per subject."""
    kmat = np.full((c.n_subj, 6), np.nan)
    folds = {}
    for i in np.flatnonzero(c.val_mask):
        tr, te = si_rows != i, si_rows == i
        if not te.any():
            folds[c.subject_names[i]] = dict(n_frames_held_out=0, note="no frames of this subject in the set")
            continue
        if tr.sum() < 3:
            raise Refuse(f"LOSO K: too few frames without {c.subject_names[i]}")
        k, info = fit_k(A3[tr].reshape(-1, 6), b3[tr].reshape(-1))
        kmat[i] = k
        folds[c.subject_names[i]] = dict(k=[float(x) for x in k], n_frames_fit=int(tr.sum()),
                                         n_frames_held_out=int(te.sum()), lsq=info)
    return kmat, folds


def fit_seed(c, d, w_hat):
    """Full and LOSO K per set on the validation split for one seed."""
    kfull, kl, rep = {}, {}, {}
    for X in SETS:
        r = d.set_rows[X]
        A3, b3 = k_design(d.Bg[r], w_hat[r], d.w_star[r], d.w_bw[r])
        rep[X] = k_fit_report(A3, b3)
        kfull[X] = np.array(rep[X]["k"], dtype=np.float64)
        kl[X], rep[X]["loso"] = k_loso(c, A3, b3, d.si[r])
        del A3, b3
    return kfull, kl, rep


# --------------------------------------------------------------------------------------------
# per-split processing
def sse_add(acc, name, e2, d):
    """Add the per-cell squared-error sums of one seed (every set's cell structure)."""
    if name not in acc:
        acc[name] = {X: np.zeros((d.nc, 3)) for X in SETS}
    for X in SETS:
        cell = d.cell[X]
        for j in range(3):
            acc[name][X][:, j] += np.bincount(cell, weights=e2[:, j], minlength=d.nc)


def pooled_numbers(d, e2):
    """Pooled RMSE of one seed over all, stance, swing and each set's frames."""
    def r(rows):
        return math.sqrt(float(e2[rows].sum()) / (3 * rows.size)) if rows.size else None
    out = dict(all=math.sqrt(float(e2.sum()) / (3 * d.n)) if d.n else None, stance=r(np.flatnonzero(d.stance)),
               swing=r(d.swing_rows))
    for X in SETS:
        out[f"set_{X}"] = r(d.set_rows[X])
    return out


def load_pred(audit, path, n, what):
    p = audit.npy(path, what)
    if p.shape != (n, 3):
        raise Refuse(f"{what} has shape {p.shape}, expected ({n}, 3)")
    p = p.astype(np.float64)
    if not np.isfinite(p).all():
        raise Refuse(f"{what} has non-finite values")
    return p


def _cell_mask(d, cell):
    return np.ones(d.n, dtype=bool) if cell["groups"] is None else np.isin(d.g, cell["groups"])


def set_shares(d):
    out = {}
    for cell in d.diag_cells:
        m = _cell_mask(d, cell)
        n_us, n_st = int(m.sum()), int((m & d.stance).sum())
        row = dict(name=cell["name"], usable=n_us, usable_stance=n_st, usable_swing=n_us - n_st)
        for X in SETS:
            k = int((m & d.sets[X]).sum())
            row[X] = k
            row[f"{X}_share"] = k / n_st if n_st else None
        out[cell["key"]] = row
    return out


def wrench_cmp(d, w, X):
    """Per diagnostic cell and component: n, bias = mean(w - w_bw), RMSE of w - w_bw and RMS of w_bw on the set X
    frames (BW and BW m)."""
    r = d.set_rows[X]
    gg = d.g[r]
    diff = w[r] - d.w_bw[r]
    n_g = np.bincount(gg, minlength=d.G).astype(np.float64)
    s1 = np.stack([np.bincount(gg, weights=diff[:, j], minlength=d.G) for j in range(6)], axis=1)
    s2 = np.stack([np.bincount(gg, weights=diff[:, j] ** 2, minlength=d.G) for j in range(6)], axis=1)
    s3 = np.stack([np.bincount(gg, weights=d.w_bw[r][:, j] ** 2, minlength=d.G) for j in range(6)], axis=1)
    out = {}
    for cell in d.diag_cells:
        sel = slice(None) if cell["groups"] is None else list(cell["groups"])
        n = float(n_g[sel].sum())
        if n == 0:
            out[cell["key"]] = dict(n=0)
            continue
        out[cell["key"]] = dict(n=int(n), bias=dict(zip(COMP, (s1[sel].sum(axis=0) / n).tolist())),
                                rmse=dict(zip(COMP, np.sqrt(s2[sel].sum(axis=0) / n).tolist())),
                                rms_w_bw=dict(zip(COMP, np.sqrt(s3[sel].sum(axis=0) / n).tolist())))
    return out


def bin_counts(d):
    """Swing-distance bins (A10 and C4) of the usable swing frames and run-position bins of the usable
    stance & air_l run frames and of each set, per diagnostic cell."""
    out = {}
    run = d.pos_bin >= 0
    for cell in d.diag_cells:
        m = _cell_mask(d, cell)
        sw = m & ~d.stance
        row = dict(usable_swing=int(sw.sum()),
                   swing_distance={lab: int((sw & (d.dist_bin == i)).sum()) for i, lab in enumerate(DIST_LABELS)},
                   swing_distance_c4={lab: int((sw & (d.c4_bin == i)).sum()) for i, lab in enumerate(C4_LABELS)},
                   swing_in_trial_without_stance=int((sw & d.no_stance_trial).sum()),
                   run_frames=int((m & run).sum()),
                   run_position={lab: int((m & (d.pos_bin == i)).sum()) for i, lab in enumerate(POS_LABELS)})
        for X in SETS:
            row[f"run_position_{X}"] = {lab: int((m & d.sets[X] & (d.pos_bin == i)).sum())
                                        for i, lab in enumerate(POS_LABELS)}
        row["swing_bins_partition"] = (sum(row["swing_distance"].values()) == row["usable_swing"]
                                       and sum(row["swing_distance_c4"].values()) == row["usable_swing"])
        row["run_bins_partition"] = sum(row["run_position"].values()) == row["run_frames"]
        out[cell["key"]] = row
    return out


def fy_bias_per_subject(c, si, w_star_fy, w_bw_fy):
    out = {}
    for i in np.unique(si):
        m = si == i
        out[c.subject_names[i]] = dict(n=int(m.sum()), mean_w_star_minus_w_bw_Fy=float((w_star_fy[m] - w_bw_fy[m]).mean()))
    return out


def process_split(c, a, audit, sp):
    """B and the variants per seed, the checks, the seed-averaged per-cell squared-error sums and the
    diagnostics of one split; returns what the ratios and outputs need (the row arrays are dropped)."""
    t0 = time.time()
    d = load_split(c, sp)
    res, inf = os.path.abspath(a.results), os.path.abspath(a.infer)
    acc, per_seed, rebuild, struct, what = {}, {}, {}, {}, {}
    c4_rows = [np.flatnonzero(d.c4_bin == b) for b in range(len(C4_LABELS))]
    c4acc = {"B": np.zeros(len(C4_LABELS)), "Z": np.zeros(len(C4_LABELS))}
    for s in SEEDS:
        rb = B_RUN.format(s)
        w_hat = audit.npy(os.path.join(inf, rb, f"wrench_{sp}.npy"), f"{rb} wrench_{sp}.npy")
        if w_hat.shape != (d.n, 6):
            raise Refuse(f"{rb} wrench_{sp}.npy has shape {w_hat.shape}, expected ({d.n}, 6)")
        w_hat = w_hat.astype(np.float64)
        if not np.isfinite(w_hat).all():
            raise Refuse(f"{rb} wrench_{sp}.npy has non-finite values")
        pB = load_pred(audit, os.path.join(res, rb, f"pred_{sp}.npy"), d.n, f"{rb} pred_{sp}.npy")
        if sp == "val":
            kfull, kl, rep = fit_seed(c, d, w_hat)
            c.kfit[s] = dict(full=kfull, loso=kl, report=rep)
        if s not in c.kfit:
            raise RuntimeError("K must be fitted on the validation split before any other split")
        kfull = c.kfit[s]["full"]
        kloso = c.kfit[s]["loso"] if sp == "val" else None
        ys = build_variants(d, w_hat, kfull, kloso)
        diff = np.abs(ys["B"] - pB)
        rebuild[s] = dict(max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()), n=d.n)
        del diff
        if not rebuild[s]["max_abs_diff"] <= TOL_REPRO:
            raise Refuse(f"{rb} {sp}: tau0n + Bg_h w_hat differs from the stored pred_{sp}.npy by more than "
                         f"{TOL_REPRO:g} N m/kg (A10 item 5: stop and record)")
        ok, sc = structure_checks(d, ys, w_hat, kfull, kloso)
        struct[s] = dict(ok=ok, values=sc)
        if not ok:
            bad = [k for k, v in sc.items() if k != "Z_rows_changed_on_swing" and not v <= structure_tol(k)]
            raise RuntimeError(f"{sp} seed {s}: variant structure checks failed: {bad}")
        per_seed[s] = {}
        for name, y in ys.items():
            e2 = (y - d.Y) ** 2
            sse_add(acc, name, e2, d)
            per_seed[s][name] = pooled_numbers(d, e2)
            if name in c4acc:
                for b, rr in enumerate(c4_rows):
                    c4acc[name][b] += float(e2[rr].sum())
        e2 = (pB - d.Y) ** 2
        sse_add(acc, "B-stored", e2, d)
        per_seed[s]["B-stored"] = pooled_numbers(d, e2)
        for m, pat in COMP_RUNS.items():
            rn = pat.format(s)
            p = load_pred(audit, os.path.join(res, rn, f"pred_{sp}.npy"), d.n, f"{rn} pred_{sp}.npy")
            e2 = (p - d.Y) ** 2
            sse_add(acc, m, e2, d)
            per_seed[s][m] = pooled_numbers(d, e2)
            del p
        what[s] = {X: wrench_cmp(d, w_hat, X) for X in SETS}
        del ys, w_hat, pB, e2
    y_or = d.tau0n + np.einsum("nij,nj->ni", d.Bg, d.w_bw)
    omax = float(np.max(np.abs(y_or - d.Y)))
    del y_or
    if not omax <= TOL_ORACLE:
        raise Refuse(f"ORACLE check failed on {sp}: max |tau0n + Bg_h w_bw - Y| above {TOL_ORACLE:g} N m/kg"
                     + (f" ({omax:.3e})" if sp == "val" else ""))
    ns = float(len(SEEDS))
    sse = {name: {X: (acc[name][X] / ns).reshape(c.n_subj, NP, d.G, 3) for X in SETS} for name in acc}
    info = Ctx(name=sp, n=d.n, groups=d.groups, G=d.G, ref_group=d.ref_group, n_ref=d.n_ref, N=d.N, sse=sse,
               ratio_cells=d.ratio_cells, diag_cells=d.diag_cells, seconds=None)
    diag = dict(n_usable=d.n, n_stance=int(d.stance.sum()), n_swing=int((~d.stance).sum()),
                set_counts={X: int(d.sets[X].sum()) for X in SETS}, shares=set_shares(d),
                w_star_vs_w_bw={X: wrench_cmp(d, d.w_star, X) for X in SETS},
                w_hat_vs_w_bw=what, bins=bin_counts(d),
                oracle=dict(max_abs_diff=omax, tolerance=TOL_ORACLE, passed=bool(omax <= TOL_ORACLE)),
                b_rebuild_vs_stored=rebuild, structure_checks=struct, per_seed_rmse=per_seed)
    if sp == "val":
        nb = np.array([rr.size for rr in c4_rows], dtype=np.float64)
        diag["c4_bins"] = {lab: dict(n_frames=int(nb[i]),
                                     rmse_Z=math.sqrt(c4acc["Z"][i] / ns / (3 * nb[i])) if nb[i] else None,
                                     rmse_B=math.sqrt(c4acc["B"][i] / ns / (3 * nb[i])) if nb[i] else None,
                                     share_of_Z_swing_sse=float(c4acc["Z"][i] / c4acc["Z"].sum()))
                           for i, lab in enumerate(C4_LABELS)}
        s1 = d.set_rows["S1"]
        diag["fy_bias_per_subject_S1"] = fy_bias_per_subject(c, d.si[s1], d.w_star[s1, 1], d.w_bw[s1, 1])
        st = np.flatnonzero(d.stance)
        diag["bg_column_rms_stance"] = {jn: dict(zip(COMP, np.sqrt((d.Bg[st, j, :] ** 2).mean(axis=0)).tolist()))
                                        for j, jn in enumerate(JOINTS)}
    info.diag = diag
    info.seconds = time.time() - t0
    del d
    return info


def train_diagnostics(c):
    """Training split (code 0), data only: set shares per cell (all, treadmill, level ground), w*_h against w_bw
    per set and component, and the per-subject Fy bias on S1 (C2(e)(i)); no run is read."""
    rows = c.train_rows
    d = Ctx(name="train", rows=rows, n=int(rows.size))
    d.stance = c.stance[rows]
    d.sets = {"S1": c.flags["S1"][rows], "S2": c.flags["S2"][rows], "S3": c.cs["S3"][rows]}
    md = c.fmode[rows]
    d.g = np.where(md == S2.MODE_CODES["treadmill"], 0, np.where(md == S2.MODE_CODES["levelground"], 1, 2))
    if (d.g == 2).any():
        raise Refuse("training rows outside the treadmill and level-ground trials")
    d.G = 2
    d.diag_cells = [dict(key="train|all|none", name="training frames, all", groups=None),
                    dict(key="train|treadmill|none", name="training frames, treadmill", groups=[0]),
                    dict(key="train|levelground|none", name="training frames, level ground", groups=[1])]
    shares = set_shares(d)
    # the set rows only (S1 and S3 lie within S2)
    r2 = np.flatnonzero(d.sets["S2"])
    sub = Ctx(name="train", n=int(r2.size), g=d.g[r2], G=2, diag_cells=d.diag_cells,
              w_star=gather(c.w_star, rows[r2]), w_bw=gather(c.w_bw, rows[r2]))
    sub.set_rows = {X: np.flatnonzero(d.sets[X][r2]) for X in SETS}
    if not (np.isfinite(sub.w_star).all() and np.isfinite(sub.w_bw).all()):
        raise Refuse("training split: w_star or w_bw not finite on the S2 frames")
    cmp_ = {X: wrench_cmp(sub, sub.w_star, X) for X in SETS}
    si = c.lut[c.subj[rows[r2]]]
    s1 = sub.set_rows["S1"]
    fy = fy_bias_per_subject(c, si[s1], sub.w_star[s1, 1], sub.w_bw[s1, 1])
    return dict(n_usable=d.n, n_stance=int(d.stance.sum()), set_counts={X: int(d.sets[X].sum()) for X in SETS},
                shares=shares, w_star_vs_w_bw=cmp_, fy_bias_per_subject_S1=fy)


# --------------------------------------------------------------------------------------------
# ratios (A10 item 6, C7)
def comparisons(sp):
    """(model, comparator, role): every variant / B, / G, / A@B; B / G and B / A@B; on validation also the
    leave-one-validation-subject-out K variants."""
    out = []
    for v in VARIANT_NAMES:
        out.append((v, "B", "variant/B"))
        out += [(v, m, f"variant/{m}") for m in COMPARATORS]
    out += [("B", m, "reference") for m in COMPARATORS]
    if sp == "val":
        for v in LOSO:
            out.append((v, "B", "loso/B"))
            out += [(v, m, f"loso/{m}") for m in COMPARATORS]
    return out


def subsets_for(m1, m2):
    """(subset, set whose cell structure is used): all, stance, swing and the variant's own set (also by run
    position); Z: all, stance, swing (Z / B also by swing distance); B / G and B / A@B: all, stance, swing and every
    set (also by run position)."""
    X = _set_of(m1)
    if X is not None:
        return [("all", X), ("stance", X), ("swing", X), ("set", X)] + [(s, X) for s in POS_SUBSETS]
    base = [("all", "S1"), ("stance", "S1"), ("swing", "S1")]
    if m1 == "Z":
        return base + ([(s, "S1") for s in DIST_SUBSETS] if m2 == "B" else [])
    for Y in SETS:
        base += [("set", Y)] + [(s, Y) for s in POS_SUBSETS]
    return base


def subset_label(subset, X):
    if subset == "set":
        return f"{X} frames"
    if subset in POS_SUBSETS:
        return f"{X} frames at run position {POS_LABELS[POS_SUBSETS.index(subset)]}"
    return SUBSET_TEXT[subset]


def qualifier(c, sp, grp):
    nv, vn = len(c.val_names), ", ".join(c.val_names)
    if sp == "val":
        return (f"the {nv} validation subjects ({vn}; healthy adults), their validation frames of the training "
                "conditions (in distribution)")
    if grp == "all":
        return (f"{c.n_subj} healthy adults: {c.n_subj - nv} of them seen in training on level walking, the {nv} "
                "validation subjects never seen")
    return f"the {nv} validation subjects ({vn}; healthy adults never seen in training)"


def eid(sp, grp, cell_key, m1, m2, subset, X):
    return f"{sp}|{grp}|{cell_key}|{m1}/{m2}|{subset}|{X}"


def _tag(e):
    """'variant / comparator (subset)' of a ratio entry (needs e['subset_label'])."""
    m1, m2 = e["model"], e["comparator"]
    tag = f"{disp(m1)} / {disp(m2)}"
    if e["subset"] != "all":
        tag += f" ({e['subset_label']})"
    if m1 == "Z" and e["subset"] == "swing_d>=11":
        tag += " [the test of the swing identity, C4]"
    return tag


def _contact_text(m1, m2):
    """The contact-state statement of A10 item 2 for a ratio of a variant ('' for B); against G or A@B it is the
    caveat of item 6."""
    if m1 in ("B", "B-stored"):
        return ""
    return "the variant uses measured contact states" if m2 == "B" else CAVEAT.format(ref=disp(m2))


def _unchanged_subset(m1, subset):
    """True where C6 leaves the variant's prediction equal to B's by construction: the balance variants (W6, F3, K,
    their -S2 and -S3 forms and the LOSO K) on swing frames, Z on stance frames."""
    k = _kind(m1)
    if k in ("W6", "F3", "K"):
        return subset == "swing" or subset in DIST_SUBSETS
    if k == "Z":
        return subset in ("stance", "set") or subset in POS_SUBSETS
    return False


def by_construction_reading(e):
    """Reading of a variant / B entry whose seed-averaged squared-error sums equal B's in every cell of its subset
    (ratio 1, degenerate interval): no verdict (item 10: never sameness)."""
    if _unchanged_subset(e["model"], e["subset"]):
        return f"{_tag(e)}: 1 by construction (the variant leaves these frames as B's prediction); no reading"
    return f"{_tag(e)}: the variant's prediction equals B's on these frames (ratio 1); no reading"


def reading(e, final, level="95"):
    """The wording of C7(b), (c) and (e) for one ratio entry (level '95' or '97.5'); every reading of a variant
    states that the variant uses measured contact states (A10 item 2)."""
    m1, m2 = e["model"], e["comparator"]
    tag = _tag(e)
    r = e["ratio"]
    ci = e["ci95"] if level == "95" else e["ci975"]
    hw = e["mdr"] if level == "95" else e["half_width_975"]
    if not (_fin(r) and _fin(ci[0]) and _fin(ci[1])):
        return f"{tag}: not available (n_subjects = {e['n_subjects']}, n_frames = {e['n_frames']})"
    cs = _contact_text(m1, m2)
    cs_tail = f"; {cs}" if cs else ""
    lo, hi = ci
    span = f"ratio {r:.4f}, {level} % CI [{lo:.4f}, {hi:.4f}]"
    if e["in_sample"]:
        return f"{tag}: in-sample (K fitted on these validation frames; no verdict wording): {span}{cs_tail}"
    if not e["all_subjects_present"]:
        return (f"{tag}: descriptive (n_subjects = {e['n_subjects']} of {e['n_subjects_group']} with frames in this "
                f"cell; no verdict wording): {span}{cs_tail}")
    # the MDR is the half-width of the 95 % interval (C7(c), as in A7); the 97.5 % reading adds its own half-width
    mdr_txt = f"MDR = {e['mdr']:.3f}" if level == "95" else (f"MDR = {e['mdr']:.3f}; half-width of the 97.5 % "
                                                             f"interval {hw:.3f}")
    ref = disp(m2)
    if lo <= 1.0 <= hi:
        return f"{tag}: no detectable difference from {ref} ({level} % CI includes 1.0; {mdr_txt}){cs_tail}"
    below = hi < 1.0
    if (below and r >= 1.0) or ((not below) and r <= 1.0):
        return f"{tag}: inconsistent bootstrap (the ratio lies outside its {level} % interval): {span}{cs_tail}"
    X = 100.0 * (1.0 - r) if below else 100.0 * (r - 1.0)
    if m2 == "B":
        verb = "lowers" if below else "raises"
        err = "stair error" if e.get("primary") else "error"
        k = _kind(m1)
        if k in ("Z+W6", "Z+K"):     # Z acts on swing frames only, the balance on S1 frames only
            k = "Z" if e["subset"] == "swing" or e["subset"] in DIST_SUBSETS else (
                k if e["subset"] == "all" else "balance")
        if k == "Z":
            txt = f"setting the swing wrench to zero {verb} B's {err} by {X:.1f} % (using measured contact states)"
        elif k in ("Z+W6", "Z+K"):
            txt = (f"setting the swing wrench to zero and enforcing the balance on the {SET_DESC['S1']} frames "
                   f"{verb} B's {err} by {X:.1f} % (using measured contact states)")
        else:
            txt = (f"enforcing the balance on the {SET_DESC[e['variant_set']]} frames {verb} B's {err} by {X:.1f} % "
                   "(using measured contact states)")
        if m1 == "Z" and e["subset"] == "swing_d1-5" and not below:
            txt += ("; within 5 frames of a contact edge this reflects the 6 Hz filter of the target, not the "
                    "swing identity (C4)")
        if e.get("primary") and below and final and level == "95":
            txt += "; part of the stair loss is recovered (using measured contact states)"
        return f"{tag}: {txt}"
    if below:
        txt = f"lower than {ref} by {X:.1f} %"
        if m1 != "B":
            txt += f" (using measured contact states that {ref} does not have)"
    else:
        txt = f"higher than {ref} by {X:.1f} %"
        if m1 != "B":
            txt += "; " + CAVEAT.format(ref=ref)
    return f"{tag}: {txt}"


def make_entry(c, info, sp, cell, grp, m1, m2, role, subset, X):
    subj = None if grp == "all" else c.val_mask
    ph = list(PHASES[subset])
    gl = cell["groups"]
    a1 = E7._cut(info.sse[m1][X][:, ph], subj, gl)
    a2 = E7._cut(info.sse[m2][X][:, ph], subj, gl)
    Nn = E7._cut(info.N[X][:, ph], subj, gl)
    b = bootstrap_ratio(a1, a2, Nn, c.n_boot, c.seed)
    present = b.pop("present")
    names = c.subject_names if subj is None else c.val_names
    dropped = [nm for nm, p in zip(names, present) if not p]
    nf = float(Nn.sum())
    uses_set = subset == "set" or subset in POS_SUBSETS
    e = dict(id=eid(sp, grp, cell["key"], m1, m2, subset, X), split=sp, cell=cell["key"],
             subject_group=grp, qualifier=qualifier_key(sp, grp), model=m1, comparator=m2, role=role, subset=subset,
             set=X if uses_set else None, variant_set=_set_of(m1),
             n_subjects=b["n_subjects"], n_subjects_group=len(names), n_subjects_dropped=len(dropped),
             subjects_dropped=dropped, n_frames=b["n_frames"], ratio=b["ratio"], ci95=b["ci95"], ci975=b["ci975"],
             mdr=b["mdr"], half_width_975=b["half_width_975"], ratio_unweighted=b["ratio_unweighted"],
             rmse_model=math.sqrt(float(a1.sum()) / (3 * nf)) if nf > 0 else None,
             rmse_comparator=math.sqrt(float(a2.sum()) / (3 * nf)) if nf > 0 else None)
    e["in_sample"] = bool(sp == "val" and m1 in IN_SAMPLE)
    e["all_subjects_present"] = bool(len(dropped) == 0 and len(names) > 0)
    # a variant / B ratio whose squared-error sums equal B's in every cell of the subset is 1 by construction
    e["by_construction"] = bool(m2 == "B" and m1 != "B" and nf > 0 and np.array_equal(a1, a2))
    e["verdict_allowed"] = bool(e["all_subjects_present"] and not e["in_sample"] and not e["by_construction"]
                                and _fin(e["ratio"]) and _fin(e["ci95"][0]) and _fin(e["ci95"][1]))
    primary = None
    if c.final and sp == "test_secondary" and cell["key"] == MAIN_CELL[sp] and grp == "all" and subset == "all":
        primary = next((p for p, pair in PRIMARY.items() if pair == (m1, m2)), None)
    e["primary"] = primary
    e["flag"] = FLAG_PRIMARY if primary else FLAG_SECONDARY + ("; " + FLAG_IN_SAMPLE if e["in_sample"] else "")
    e["caveat"] = _contact_text(m1, m2) or None
    e["note"] = K_NOTE if _kind(m1) in ("K", "Z+K") else None      # C5(d): stated with every K result
    e["subset_label"] = subset_label(subset, X)
    e["reading"] = by_construction_reading(e) if e["by_construction"] else reading(e, c.final)
    if primary:
        e["reading_975"] = e["reading"] if e["by_construction"] else reading(e, c.final, level="97.5")
        # the subject-set qualifier only when every subject has frames (C7(a)); P2 carries the K note (C5(d))
        q = (f" [{qualifier(c, sp, grp)}]" if e["all_subjects_present"] else
             f" [n_subjects = {e['n_subjects']} of {e['n_subjects_group']} with frames in this cell]")
        e["statement"] = e["reading"] + q + ("; " + K_NOTE if primary == "P2" else "") + "."
        e.update(ci95_unweighted=b["ci95_unweighted"], per_subject_mse_model=b["per_subject_mse1"],
                 per_subject_mse_comparator=b["per_subject_mse2"], per_subject_n=b["per_subject_n"],
                 per_subject_names=[nm for nm, p in zip(names, present) if p])
    del e["subset_label"]
    return e


def qualifier_key(sp, grp):
    return "val" if sp == "val" else f"test_{grp}"


def compute_ratios(c):
    entries = []
    for sp in c.splits:
        info = c.split_info[sp]
        for cell in info.ratio_cells:
            for grp in (("val",) if sp == "val" else ("all", "val")):
                for m1, m2, role in comparisons(sp):
                    for subset, X in subsets_for(m1, m2):
                        entries.append(make_entry(c, info, sp, cell, grp, m1, m2, role, subset, X))
    return entries


def cell_rmse(c, info, m, X, subset, cell, grp, joint=None, with_subjects=False):
    """(RMSE, frames) of a model in a cell and subset (seed-averaged MSE); with_subjects: (RMSE, frames, subjects
    with frames)."""
    subj = None if grp == "all" else c.val_mask
    ph = list(PHASES[subset])
    a = E7._cut(info.sse[m][X][:, ph], subj, cell["groups"])
    Nc = E7._cut(info.N[X][:, ph], subj, cell["groups"])
    n = float(Nc.sum())
    if n <= 0:
        return (None, 0, 0) if with_subjects else (None, 0)
    s = a.sum(axis=(0, 1, 2))
    v = math.sqrt(float(s.sum()) / (3 * n)) if joint is None else math.sqrt(float(s[joint]) / n)
    if with_subjects:
        return v, int(n), int((Nc.sum(axis=(1, 2)) > 0).sum())
    return v, int(n)


def rmse_rows(c):
    """rmse.csv: variant, split, group, subset, joint, n_frames, rmse (seed-averaged MSE), n_subjects (with frames
    in the cell and subset), n_subjects_group, in_sample (validation K, K-S2, K-S3 and Z+K: K fitted on these
    frames, C7(c))."""
    rows = []
    for sp in c.splits:
        info = c.split_info[sp]
        models = list(info.sse.keys())
        for cell in info.ratio_cells:
            for grp in (("val",) if sp == "val" else ("all", "val")):
                gname = f"{grp}:{cell['key']}"
                n_group = c.n_subj if grp == "all" else int(c.val_mask.sum())
                for m in models:
                    ins = bool(sp == "val" and m in IN_SAMPLE)
                    plan = [(sub, "S1", sub, True) for sub in ("all", "stance", "swing")]
                    for X in SETS:
                        plan.append(("set", X, f"set_{X}", True))
                        plan += [(s, X, f"set_{X}_{s[4:]}", False) for s in POS_SUBSETS]
                    plan += [(s, "S1", s, False) for s in DIST_SUBSETS]
                    for sub, X, label, per_joint in plan:
                        v, n, k = cell_rmse(c, info, m, X, sub, cell, grp, with_subjects=True)
                        rows.append((disp(m), sp, gname, label, "pooled", n, v, k, n_group, ins))
                        if per_joint:
                            for j, jn in enumerate(JOINTS):
                                v, n, k = cell_rmse(c, info, m, X, sub, cell, grp, joint=j, with_subjects=True)
                                rows.append((disp(m), sp, gname, label, jn, n, v, k, n_group, ins))
    return rows


# --------------------------------------------------------------------------------------------
# checks
def _chk(checks, name, passed, value=None, tolerance=None, text="", split=None, refusal=False):
    checks.append(dict(name=name, split=split, passed=bool(passed), value=value, tolerance=tolerance, text=text,
                       kind="refusal condition (passed, or the run would have stopped)" if refusal else "recorded"))


def _round_eq(x, want, nd):
    return _fin(x) and abs(float(x) - float(want)) <= 0.5 * 10.0 ** -nd + 1e-12


def run_checks(c, entries, a, audit):
    """Every check of the task and of C8/C9 that is not already a refusal, with its numbers (validation and
    training numbers; on test splits pass/fail and reproduction or prediction-difference maxima only)."""
    ch = []
    by = {e["id"]: e for e in entries}
    v = c.split_info["val"]
    vcell = next(x for x in v.ratio_cells if x["key"] == E7.VAL_KEY)
    rcell = next(x for x in v.ratio_cells if x["key"] == E7.REF_KEY)
    # refusal conditions that passed (recorded)
    _chk(ch, "dataset meta created stamp", True, c.meta.get("created"), EXPECTED_CREATED, refusal=True)
    _chk(ch, "balance meta.json names the dataset stamp", True, (c.bmeta.get("dataset") or {}).get("created"),
         EXPECTED_CREATED, refusal=True)
    for sp in c.splits:
        _chk(ch, "idx files: B runs (3 seeds) = infer copies = usable rows; G and A@B the same rows", True,
             c.usable[sp].size, None, split=sp, refusal=True)
        mx = max(c.repro[s][sp]["max_abs_diff"] for s in SEEDS)
        _chk(ch, "repro.json reproduced and max abs diff <= 1e-4 N m/kg (3 seeds)", True, mx, TOL_REPRO, split=sp,
             refusal=True)
        _chk(ch, "md5 of wrench_<split>.npy, the idx copy and the B run's idx and pred files equal those repro.json "
             "recorded (3 seeds)", True, [k for k, _, _ in REPRO_FILES], "equal md5", split=sp, refusal=True)
        rb = c.split_info[sp].diag["b_rebuild_vs_stored"]
        _chk(ch, "B rebuilt tau0n + Bg_h w_hat against the stored pred, max abs diff per seed (N m/kg)",
             all(rb[s]["max_abs_diff"] <= TOL_REPRO for s in SEEDS), [rb[s]["max_abs_diff"] for s in SEEDS],
             TOL_REPRO, split=sp, refusal=True)
        o = c.split_info[sp].diag["oracle"]
        _chk(ch, "ORACLE max |tau0n + Bg_h w_bw - Y| (N m/kg)", o["passed"], o["max_abs_diff"], TOL_ORACLE, split=sp,
             refusal=True)
        st = c.split_info[sp].diag["structure_checks"]
        _chk(ch, "variant structure: Z differs from B only on swing rows; W6, F3, K (and -S2, -S3) only on their "
             "set rows; F3 only through the forces; K(k=0) = B, K(k=1) = W6; Z+W6 / Z+K = W6 / K on S1, Z on swing, "
             "B elsewhere; LOSO only on set rows", all(st[s]["ok"] for s in SEEDS),
             {k: max(st[s]["values"][k] for s in SEEDS) for k in st[SEEDS[0]]["values"]},
             "0 for copies; 1e-9 F3 force part; 1e-10 K(k=1); 1e-12 K(k=0)", split=sp)
        bins = c.split_info[sp].diag["bins"]
        _chk(ch, "swing-distance bins partition the usable swing frames (every cell)",
             all(r["swing_bins_partition"] for r in bins.values()), None, split=sp)
        _chk(ch, "run-position bins partition the usable stance & air_l run frames (every cell)",
             all(r["run_bins_partition"] for r in bins.values()), None, split=sp)
    _chk(ch, "S3 within S2 (every row)", not bool((c.cs["S3"] & ~c.flags["S2"]).any()),
         int((c.cs["S3"] & ~c.flags["S2"]).sum()), 0)
    run_ok = np.array_equal(c.cs["pos_bin"] >= 0, c.cs["in_run"])
    _chk(ch, "run-position bins partition the stance & air_l run frames (every row)", run_ok,
         int(c.cs["in_run"].sum()), None)
    _chk(ch, "trials.csv row mapping (start_row, n_frames; frames.npz trial_id of every row)",
         c.row_mapping["trial_id_mismatch_rows"] == 0, c.row_mapping, 0)
    # bootstrap
    yv = v.sse["B"]["S1"]
    same, det = bootstrap_matches_evaluate(E7._cut(v.sse["B"]["S1"], c.val_mask, None),
                                           E7._cut(v.sse["G"]["S1"], c.val_mask, None),
                                           E7._cut(v.N["S1"], c.val_mask, None), c.n_boot, c.seed)
    if not same:
        raise Refuse(f"the local copy of evaluate.bootstrap_ratio does not reproduce it on B / G, validation: {det}")
    _chk(ch, "local bootstrap copy = evaluate.bootstrap_ratio on B / G, validation, all frames (ratio and 95 % CI "
         "identical)", same, det, "identical floats", split="val", refusal=True)
    bb = bootstrap_ratio(E7._cut(yv, c.val_mask, None), E7._cut(yv, c.val_mask, None),
                         E7._cut(v.N["S1"], c.val_mask, None), c.n_boot, c.seed)
    _chk(ch, "B / B bootstrap: ratio 1.0, degenerate 95 % and 97.5 % intervals", bb["ratio"] == 1.0
         and bb["ci95"] == [1.0, 1.0] and bb["ci975"] == [1.0, 1.0], dict(ratio=bb["ratio"], ci95=bb["ci95"],
                                                                        ci975=bb["ci975"]), "exact", split="val")
    bad = [e["id"] for e in entries if _fin(e["ci95"][0]) and not (e["ci975"][0] <= e["ci95"][0]
                                                                   and e["ci975"][1] >= e["ci95"][1])]
    _chk(ch, "the 97.5 % interval contains the 95 % interval (every ratio entry)", not bad,
         dict(n_entries=len(entries), violations=len(bad), first=bad[:3]), None)
    if c.final:
        try:
            ns = types.SimpleNamespace(sp={sp: {"groups": c.split_info[sp].groups, "N": c.split_info[sp].N["S1"]}
                                           for sp in TEST_SPLITS}, ref_group=v.ref_group)
            e7 = {x["key"]: x["groups"] for x in E7.build_cells(ns) if x["series"] in E7.SERIES}
            mine = {x["key"]: x["groups"] for sp in TEST_SPLITS for x in c.split_info[sp].ratio_cells}
            _chk(ch, "test cells equal evaluate_a7.build_cells (keys and group lists)", e7 == mine,
                 dict(n_cells=len(mine)), "equal")
        except Refuse as e:
            _chk(ch, "test cells equal evaluate_a7.build_cells (keys and group lists)", False, str(e), "equal")
    # A7 validation numbers (eval_a7/final)
    ch += a7_reproduction(c, a, audit, v, vcell, rcell)
    ch += c4_reproduction(c, by, v, vcell)
    ch += builder_reproduction(c, v)
    if c.final:
        ch += a7_test_reproduction(c, a, audit, by)
    return ch


def a7_reproduction(c, a, audit, v, vcell, rcell):
    ch = []
    g = audit.json(os.path.join(os.path.abspath(a.a7_final), "gates.json"), "eval_a7/final gates.json")
    rows = audit.csv_rows(os.path.join(os.path.abspath(a.a7_final), "a7", "curves.csv"), "eval_a7/final/a7 curves.csv")
    ref = {}
    for r in rows:
        if (r.get("subject_group") == "val" and r.get("series") == "reference" and r.get("measure") == "rmse"
                and r.get("joint") == "pooled" and r.get("model") in ("B", "G", "A@B")):
            ref[(r["model"], r["subset"])] = float(r["value"])
    gm = g.get("models") or {}
    for m, mine in (("B", "B-stored"), ("B", "B"), ("G", "G"), ("A@B", "A@B")):
        tol = 1e-5 if mine == "B" else 1e-9
        for sub in ("all", "stance", "swing"):
            want = ((gm.get(m) or {}).get("rmse") or {}).get("val", {}).get(sub)
            got, _ = cell_rmse(c, v, mine, "S1", sub, vcell, "val")
            ok = _fin(want) and _fin(got) and abs(got - want) <= tol
            _chk(ch, f"A7 validation RMSE ({sub}) of {m} reproduced by {disp(mine)} (eval_a7/final gates.json)", ok,
                 dict(a7=want, here=got), tol, split="val")
            want = ref.get((m, sub))
            got, _ = cell_rmse(c, v, mine, "S1", sub, rcell, "val")
            ok = _fin(want) and _fin(got) and abs(got - want) <= tol
            _chk(ch, f"A7 0 deg reference RMSE ({sub}) of {m} reproduced by {disp(mine)} (eval_a7/final/a7 "
                 "curves.csv)", ok, dict(a7=want, here=got), tol, split="val")
    seeds = (gm.get("B") or {}).get("rmse_per_seed", {}).get("val")
    got = [c.split_info["val"].diag["per_seed_rmse"][s]["B-stored"]["all"] for s in SEEDS]
    ok = isinstance(seeds, list) and len(seeds) == 3 and all(abs(x - y) <= 1e-9 for x, y in zip(seeds, got))
    _chk(ch, "A7 per-seed validation RMSE of B (stored pred)", ok, dict(a7=seeds, here=got), 1e-9, split="val")
    for m in COMPARATORS:
        wb = ((gm.get("B") or {}).get("rmse") or {}).get("val", {}).get("all")
        wm = ((gm.get(m) or {}).get("rmse") or {}).get("val", {}).get("all")
        want = wb / wm if _fin(wb) and _fin(wm) and wm > 0 else None
        got_b, _ = cell_rmse(c, v, "B", "S1", "all", vcell, "val")
        got_m, _ = cell_rmse(c, v, m, "S1", "all", vcell, "val")
        got = got_b / got_m if got_b and got_m else None
        ok = _fin(want) and _fin(got) and abs(got - want) <= 1e-4
        _chk(ch, f"B / {m} on validation, all frames: ratio of the A7 validation RMSEs reproduced", ok,
             dict(a7=want, here=got), 1e-4, split="val")
    return ch


def _float_or_nan(y):
    try:
        return float(y)
    except (TypeError, ValueError):
        return math.nan


def _int_or_none(y):
    try:
        return int(float(y))
    except (TypeError, ValueError):
        return None


def a7_test_reproduction(c, a, audit, by):
    """--final only: B / G and B / A@B of every test cell (subset all; groups all and val) against
    eval_a7/final/a7/ratios.csv (role 5(b)): ratio and 95 % CI within TOL_A7_TEST, n_subjects and n_frames equal
    (B is rebuilt here from w_hat, A7 used the stored prediction; they differ by at most 1e-4 N m/kg per entry).
    A recorded check of the test rows and cells; its value holds counts and the maximum deviation only."""
    ch, err, want = [], None, {}
    try:
        rows = audit.csv_rows(os.path.join(os.path.abspath(a.a7_final), "a7", "ratios.csv"),
                              "eval_a7/final/a7 ratios.csv")
        for r in rows:
            if r.get("role") == "5(b)" and r.get("model") == "B" and r.get("comparator") in COMPARATORS:
                key = f"{r.get('series')}|{r.get('condition')}|{r.get('direction')}"
                want[(r.get("subject_group"), key, r.get("comparator"))] = r
    except (Refuse, OSError, csv.Error) as ex:
        err = str(ex)[:200]
    n_expect = 2 * sum(len(c.split_info[sp].ratio_cells) for sp in TEST_SPLITS)
    for m2 in COMPARATORS:
        n_cmp, n_missing, n_count, n_nonfinite, dev = 0, 0, 0, 0, 0.0
        for sp in TEST_SPLITS:
            for cell in c.split_info[sp].ratio_cells:
                for grp in ("all", "val"):
                    e = by.get(eid(sp, grp, cell["key"], "B", m2, "all", "S1"))
                    r = want.get((grp, cell["key"], m2))
                    if e is None or r is None:
                        n_missing += 1
                        continue
                    n_cmp += 1
                    for x, y in ((e["ratio"], r.get("ratio")), (e["ci95"][0], r.get("ci_lo")),
                                 (e["ci95"][1], r.get("ci_hi"))):
                        yv = _float_or_nan(y)
                        if _fin(x) and math.isfinite(yv):
                            dev = max(dev, abs(float(x) - yv))
                        else:
                            n_nonfinite += 1
                    if (_int_or_none(r.get("n_subjects")) != e["n_subjects"]
                            or _int_or_none(r.get("n_frames")) != e["n_frames"]):
                        n_count += 1
        ok = (err is None and n_missing == 0 and n_count == 0 and n_nonfinite == 0 and n_cmp == n_expect
              and dev <= TOL_A7_TEST)
        _chk(ch, f"--final: B / {disp(m2)} of every test cell (subset all; groups all and val) reproduces "
             "eval_a7/final/a7/ratios.csv (ratio and 95 % CI; n_subjects and n_frames equal)", ok,
             dict(n_compared=n_cmp, n_expected=n_expect, n_missing=n_missing, n_count_mismatch=n_count,
                  n_nonfinite=n_nonfinite, max_abs_deviation=dev, error=err), TOL_A7_TEST,
             split="test_primary+test_secondary")
    return ch


C4_EXPECT = dict(zb_swing=(1.217, (0.730, 2.206), 3), zb_all=(1.0063, (0.9886, 1.0301), 4),
                 b_all=(0.13605, 5), b_stance=(0.1706, 4), b_swing=(0.0357, 4), b_stance_seed0=(0.1690, 4),
                 b_swing_seeds=((0.0388, 0.0423, 0.0232), 4), z_swing=(0.0435, 4), n_swing=382623,
                 bins={"1-5": (41500, 0.1198, 0.0600), "6-10": (None, 0.0397, 0.0443), "11-20": (None, 0.0247, 0.0358),
                       "21-40": (None, 0.0078, 0.0266), "over 40": (None, 0.0012, 0.0256)}, share_1_5=(0.824, 3),
                 subjects={"AB10": (0.0499, 0.0224), "AB20": (0.0492, 0.0226), "AB27": (0.0401, 0.0275),
                           "AB15": (0.0329, 0.0581)})


def c4_reproduction(c, by, v, vcell):
    """Correction C4's validation numbers (rounded as quoted there)."""
    ch, X = [], C4_EXPECT
    for key, sub in (("zb_swing", "swing"), ("zb_all", "all")):
        e = by[eid("val", "val", E7.VAL_KEY, "Z", "B", sub, "S1")]
        r0, (l0, h0), nd = X[key]
        ok = _round_eq(e["ratio"], r0, nd) and _round_eq(e["ci95"][0], l0, nd) and _round_eq(e["ci95"][1], h0, nd)
        _chk(ch, f"C4: Z / B on validation, {sub} frames {r0} [{l0}, {h0}]", ok,
             dict(ratio=e["ratio"], ci95=e["ci95"]), f"{nd} decimals", split="val")
    for key, sub in (("b_all", "all"), ("b_stance", "stance"), ("b_swing", "swing")):
        got, _ = cell_rmse(c, v, "B", "S1", sub, vcell, "val")
        _chk(ch, f"C3/C4: B validation RMSE {sub} {X[key][0]}", _round_eq(got, X[key][0], X[key][1]), got,
             f"{X[key][1]} decimals", split="val")
    ps = v.diag["per_seed_rmse"]
    got = ps[0]["B"]["stance"]
    _chk(ch, "C3: B validation stance RMSE of seed 0 0.1690", _round_eq(got, *X["b_stance_seed0"]), got, "4 decimals",
         split="val")
    got = [ps[s]["B"]["swing"] for s in SEEDS]
    want, nd = X["b_swing_seeds"]
    _chk(ch, "C4: B validation swing RMSE per seed 0.0388 / 0.0423 / 0.0232",
         all(_round_eq(g_, w_, nd) for g_, w_ in zip(got, want)), got, "4 decimals", split="val")
    got = [ps[s]["Z"]["swing"] for s in SEEDS]
    _chk(ch, "C4: Z swing RMSE (w = 0, y = tau0n) the same for every seed and 0.0435",
         len(set(got)) == 1 and _round_eq(got[0], *X["z_swing"]), got, "identical; 4 decimals", split="val")
    _chk(ch, "C4: 382,623 usable validation swing frames", v.diag["n_swing"] == X["n_swing"], v.diag["n_swing"], "exact",
         split="val")
    cb = v.diag["c4_bins"]
    for lab, (n0, z0, b0) in X["bins"].items():
        r = cb[lab]
        ok = _round_eq(r["rmse_Z"], z0, 4) and _round_eq(r["rmse_B"], b0, 4) and (n0 is None or r["n_frames"] == n0)
        _chk(ch, f"C4: swing distance {lab} frames: Z {z0} vs B {b0}" + (f", {n0} frames" if n0 else ""), ok,
             dict(n_frames=r["n_frames"], rmse_Z=r["rmse_Z"], rmse_B=r["rmse_B"]), "4 decimals", split="val")
    _chk(ch, "C4: share of Z's swing squared error within 1-5 frames 82.4 %",
         _round_eq(cb["1-5"]["share_of_Z_swing_sse"], *X["share_1_5"]), cb["1-5"]["share_of_Z_swing_sse"], "3 decimals",
         split="val")
    # pooled over 10 frames: this evaluation's bins 11-20 + over 20 against C4's three bins pooled with their counts
    nn = [cb[lab]["n_frames"] for lab in ("11-20", "21-40", "over 40")]
    for m, k in (("Z", 1), ("B", 2)):
        want = (math.sqrt(sum(n * X["bins"][lab][k] ** 2 for n, lab in zip(nn, ("11-20", "21-40", "over 40")))
                          / sum(nn)) if sum(nn) else None)
        got, _ = cell_rmse(c, v, m, "S1", "swing_d>=11", vcell, "val")
        _chk(ch, f"C4: {m} swing RMSE at >= 11 frames from stance (bins 11-20 + over 20) against C4's rounded bins "
             "11-20, 21-40, over 40 pooled with these counts", _fin(got) and _fin(want) and abs(got - want) <= 2e-4,
             dict(here=got, c4_pooled=want), 2e-4, split="val")
    for sname, (z0, b0) in X["subjects"].items():
        if sname not in c.subject_names:
            _chk(ch, f"C4: {sname} swing RMSE Z {z0} vs B {b0}", False, "subject not in the dataset", "4 decimals",
                 split="val")
            continue
        i = c.subject_names.index(sname)
        sel = np.zeros(c.n_subj, dtype=bool)
        sel[i] = True
        nsw = float(v.N["S1"][sel][:, list(PHASES["swing"])].sum())
        zz = float(np.sqrt(v.sse["Z"]["S1"][sel][:, list(PHASES["swing"])].sum() / (3 * nsw))) if nsw else None
        bb = float(np.sqrt(v.sse["B"]["S1"][sel][:, list(PHASES["swing"])].sum() / (3 * nsw))) if nsw else None
        _chk(ch, f"C4: {sname} swing RMSE Z {z0} vs B {b0}", _round_eq(zz, z0, 4) and _round_eq(bb, b0, 4),
             dict(Z=zz, B=bb), "4 decimals", split="val")
    return ch


C11_EXPECT = {"val_S1": dict(rmse=(0.058, 0.070, 0.111, 0.154, 0.019, 0.096), bias=(0.010, -0.054, 0.022, 0.001, -0.010, -0.044)),
              "val_S2": dict(rmse=(0.068, 0.076, 0.166, 0.236, 0.027, 0.124), bias=(0.011, 0.001, 0.058, 0.071, -0.010, -0.074)),
              "train_S1": dict(rmse=(0.052, 0.056, 0.116, 0.162, 0.020, 0.095), bias=(0.019, -0.040, 0.027, 0.029, -0.007, -0.057))}
C7D_EXPECT = {"Fx": (8.09, 4.36, 0.39), "Fy": (2.19, 1.79, 0.48), "Mz": (9.79, 9.67, 9.30), "Fz": (0.12, 0.76, 0.06),
              "Mx": (0.02, 1.56, 2.76), "My": (0.58, 0.49, 1.46)}


def builder_reproduction(c, v):
    """The builder's validation and training diagnostics (C11), the counts of C5 and the Bg_h column RMS of C7(d),
    recomputed here; the S1 and S2 counts per split against the builder's meta.json."""
    ch = []
    for key, src, X in (("val_S1", v.diag["w_star_vs_w_bw"], "S1"), ("val_S2", v.diag["w_star_vs_w_bw"], "S2"),
                        ("train_S1", c.train["w_star_vs_w_bw"], "S1")):
        cell = E7.VAL_KEY if key.startswith("val") else "train|all|none"
        got = src[X].get(cell) or {}
        exp = C11_EXPECT[key]
        if not got.get("n"):
            _chk(ch, f"C11: w*_h against w_bw on {key.replace('_', ' ')} frames (RMSE and bias per component)", False,
                 "no frames", "3 decimals", split=key.split("_")[0])
            continue
        ok = all(_round_eq(got["rmse"][k], w, 3) for k, w in zip(COMP, exp["rmse"])) and \
            all(_round_eq(got["bias"][k], w, 3) for k, w in zip(COMP, exp["bias"]))
        _chk(ch, f"C11: w*_h against w_bw on {key.replace('_', ' ')} frames (RMSE and bias per component)", ok,
             dict(n=got["n"], rmse=[got["rmse"][k] for k in COMP], bias=[got["bias"][k] for k in COMP]),
             "3 decimals", split=key.split("_")[0])
    sh = v.diag["shares"]
    want = {E7.VAL_KEY: (53246, 622116), "validation|treadmill|none": (37864, 498749),
            "validation|levelground|none": (15382, 123367)}
    for key, (k1, n1) in want.items():
        r = sh[key]
        _chk(ch, f"C5: S1 {k1} of {n1} usable stance frames ({r['name']})", r["S1"] == k1 and r["usable_stance"] == n1,
             dict(S1=r["S1"], usable_stance=r["usable_stance"]), "exact", split="val")
    _chk(ch, "C5: S2 330,410 validation frames", sh[E7.VAL_KEY]["S2"] == 330410, sh[E7.VAL_KEY]["S2"], "exact",
         split="val")
    tr = c.train["shares"]["train|all|none"]
    _chk(ch, "C5: S1 share 7.9 % and S2 share 54.8 % of the usable training stance frames",
         _round_eq(tr["S1_share"], 0.079, 3) and _round_eq(tr["S2_share"], 0.548, 3),
         dict(S1_share=tr["S1_share"], S2_share=tr["S2_share"]), "3 decimals", split="train")
    bm = (c.bmeta.get("counts") or {}).get("by_split") or {}
    for sp in list(c.splits) + ["train"]:
        if sp == "train":
            got = dict(usable=c.train["n_usable"], usable_stance=c.train["n_stance"], S1=c.train["set_counts"]["S1"],
                       S2=c.train["set_counts"]["S2"])
        else:
            dd = c.split_info[sp].diag
            got = dict(usable=dd["n_usable"], usable_stance=dd["n_stance"], S1=dd["set_counts"]["S1"],
                       S2=dd["set_counts"]["S2"])
        want = {k: (bm.get(sp) or {}).get(k) for k in got}
        _chk(ch, "counts usable, usable stance, S1, S2 equal the builder's meta.json", got == want,
             dict(here=got, builder=want), "exact", split=sp)
    bg = v.diag["bg_column_rms_stance"]
    dev = {f"{jn} {comp}": abs(bg[jn][comp] - vals[j]) for comp, vals in C7D_EXPECT.items()
           for j, jn in enumerate(JOINTS)}
    off = [f"{k} {bg[k.split()[0]][k.split()[1]]:.4f} quoted {C7D_EXPECT[k.split()[1]][JOINTS.index(k.split()[0])]}"
           for k, d_ in dev.items() if d_ > 0.005 + 1e-12]
    _chk(ch, "C7(d): Bg_h column RMS on validation stance (hip / knee / ankle) within 0.01 of the quoted values; "
         f"{len(dev) - len(off)} of {len(dev)} agree at the quoted 2 decimals" + (f" (not: {'; '.join(off)})" if off else ""),
         max(dev.values()) <= 0.01, {comp: [bg[jn][comp] for jn in JOINTS] for comp in COMP}, 0.01, split="val")
    return ch


def s3_counts(c):
    """S1, S2 and S3 frames per split code (counts only, every split)."""
    out = {}
    for name, code in (("train", S2.SPLIT_TRAIN), ("val", S2.SPLIT_VAL), ("test_primary", S2.SPLIT_TEST_PRIMARY),
                       ("test_secondary", S2.SPLIT_TEST_SECONDARY), ("excluded", S2.SPLIT_EXCLUDED)):
        m = c.split == code
        out[name] = {X: int((m & (c.flags[X] if X != "S3" else c.cs["S3"])).sum()) for X in SETS}
    return out


# --------------------------------------------------------------------------------------------
# outputs
def _rc(e, nd=4):
    """'ratio [95 % CI]' of an entry, marked when the ratio is 1 by construction and, when a subject of the group
    has no frames in the cell, with n_subjects (C7(a): the ratio is then descriptive)."""
    if e is None or not _fin(e["ratio"]):
        return "n/a"
    s = f"{_f(e['ratio'], nd)} {_ci(e['ci95'], nd)}"
    if e.get("by_construction"):
        s += " (by construction)"
    if not e.get("all_subjects_present", True):
        s += f" (n = {e['n_subjects']} of {e['n_subjects_group']} subjects)"
    return s


def md_table(header, rows):
    """evaluate.md_table with '|' inside a cell escaped."""
    return E.md_table([str(h).replace("|", "\\|") for h in header],
                      [[str(x).replace("|", "\\|") for x in r] for r in rows])


def _models_of(info):
    order = ["B"] + list(VARIANT_NAMES) + [m for m in LOSO if m in info.sse] + list(COMPARATORS) + ["B-stored"]
    return [m for m in order if m in info.sse]


def _grp_of(sp):
    return "val" if sp == "val" else "all"


def _cell(info, key):
    return next(x for x in info.ratio_cells if x["key"] == key)


def _dm(m, sp):
    """Display name of a model; on validation the in-sample K variants are marked (C7(c))."""
    return disp(m) + (" (in-sample)" if sp == "val" and m in IN_SAMPLE else "")


def loso_k_range(folds):
    """Per component the min and max of the fold K values of the folds with frames, and the number of folds."""
    ks = np.array([f_["k"] for f_ in folds.values() if "k" in f_], dtype=np.float64)
    if ks.size == 0:
        return [math.nan] * 6, [math.nan] * 6, 0
    return ks.min(axis=0).tolist(), ks.max(axis=0).tolist(), int(ks.shape[0])


def _c5c_block(c, by, w):
    """C5(c), reported next to P1 and P2 (--final): the S1, S2 and S3 frames and shares of the usable stance frames
    of the stair cell, its Fy bias of w*_h against w_bw per set, and W6 / B and K / B by run position."""
    ts = c.split_info["test_secondary"]
    sk = MAIN_CELL["test_secondary"]
    sh = ts.diag["shares"].get(sk) or {}
    parts, fyb = [], []
    for X in SETS:
        parts.append(f"{X} {sh.get(X, 'n/a')} ({_f(sh.get(X + '_share'), 3)})")
        r = ts.diag["w_star_vs_w_bw"][X].get(sk) or {}
        fy = (r.get("bias") or {}).get("Fy")
        fyb.append(f"{X} {_f(fy, 3)} ({r.get('n', 0)} frames)")
    w(f"Reported next to P1 and P2 (C5(c); {sh.get('name', sk)}; descriptive): S1, S2 and S3 frames (share) of the "
      f"{sh.get('usable_stance', 'n/a')} usable stance frames: " + ", ".join(parts) + "; Fy bias of w*_h against "
      "w_bw (mean of w*_h - w_bw, BW; a left load that the contact rule missed shows as a negative bias): "
      + ", ".join(fyb) + ".\n")
    cell = _cell(ts, sk)
    rows = []
    for m in ("W6", "K"):
        rows.append([f"{m} / B", "S1"] + [_rc(by.get(eid("test_secondary", "all", sk, m, "B", s, "S1")))
                                          for s in POS_SUBSETS])
    npos = [cell_rmse(c, ts, "B", "S1", s, cell, "all")[1] for s in POS_SUBSETS]
    w("W6 / B and K / B on the S1 frames by position in the single-support run (frames since the first frame of the "
      f"stance & air_l run, a proxy for gait phase; S1 frames per bin {npos}; secondary, descriptive; K: the K note "
      "above):\n")
    w(md_table(["ratio", "set"] + list(POS_LABELS), rows))


def build_summary(c, by, checks, prov):
    L = []
    w = L.append
    code = prov["code"]
    w("# A10 evaluation: the whole-body balance enforced on B's predicted wrench (post-processing)\n")
    w(f"Mode `--{c.mode}`; splits {', '.join(c.splits)}; generated {prov['finished_utc']} by evaluate_a10.py "
      f"({SPEC}); runtime {prov['seconds']:.0f} s.\n")
    w("sha256: " + "; ".join(f"{k} `{code[k]['sha256']}` (modified {code[k]['modified_utc']})"
                             for k in ("evaluate_a10.py", "balance_a10.py", "infer_a10.py")) + ".\n")
    st = prov["inputs"]
    w(f"Inputs: dataset {st['dataset']['path']} (created {st['dataset']['created']}); balance {st['balance']['path']} "
      f"(created {st['balance']['created']}, names the dataset stamp {st['balance']['dataset_created']}); inference "
      f"{st['infer']['path']} (repro.json runs " + ", ".join(f"{k} {v['started_utc']}" for k, v in st['infer']['runs'].items())
      + f"); stored runs {st['results']} (config.json dataset_created {EXPECTED_CREATED} for all 9 runs).\n")
    w(f"Files opened ({len(prov['files_opened'])}, every one through the audited function; a symbolic link is "
      "followed by its target): " + _files_text(prov["files_opened"]) + "\n")
    if not c.final:
        w(ROWS_READ_VAL_ONLY + "\n")
    w(f"Statistics: pooled RMSE in N m/kg over usable frames (valid, finite target); per-cell squared-error sums "
      f"averaged over seeds 0-2 before any ratio; paired subject bootstrap ({c.n_boot} resamples, seed {c.seed}, "
      "frame-weighted, the draws of evaluate.bootstrap_ratio), 95 % and 97.5 % percentile intervals, MDR = half-width "
      "of the 95 % interval. Cells subject x phase x group, built once per set, so set-restricted ratios are exact.\n")
    # assumptions first: A10 item 2 and C2(e) state them with every result, the primary outcomes included
    w("## Assumptions and limitations (they apply to every result in this file, the primary outcomes included)\n")
    for t in ASSUMPTIONS:
        w(f"- {t}")
    w(f"- {NOT_TESTED}\n")
    # primary
    w("## Primary outcomes (P1 = W6 / B, P2 = K / B; test_secondary, all heights, all usable frames)\n")
    if not c.final:
        w("Not computed in --val-only: P1 and P2 are computed on test_secondary in the final run only (A10 item 7(d), "
          "correction C8).\n")
    else:
        rows = []
        for p, (m1, m2) in PRIMARY.items():
            e = by.get(eid("test_secondary", "all", MAIN_CELL["test_secondary"], m1, m2, "all", VARIANTS[m1][1]))
            if e is None:
                rows.append([p, f"{m1} / {m2}", "n/a", "", "", "", "", "", "", ""])
                continue
            rows.append([f"{p} ({e['flag']})", f"{m1} / {m2}", _f(e["ratio"]), _ci(e["ci95"]), _ci(e["ci975"]),
                         _f(e["mdr"], 3), f"{e['n_subjects']} of {e['n_subjects_group']}", e["n_frames"],
                         e["reading"], e["reading_975"]])
        w(md_table(["outcome", "ratio", "value", "95 % CI", "97.5 % CI", "MDR", "subjects", "frames",
                      "reading (95 %)", "reading (97.5 %, Bonferroni for two outcomes)"], rows))
        w(f"Subjects: {qualifier(c, 'test_secondary', 'all')}. Two outcomes, no correction at 95 % (stated as such); "
          "the 97.5 % reading is given alongside.\n")
        w("P2 and every K result: " + K_NOTE + ". Every variant uses measured contact states (assumptions above).\n")
        pe = [by.get(eid("test_secondary", "all", MAIN_CELL["test_secondary"], m1, m2, "all", VARIANTS[m1][1]))
              for m1, m2 in PRIMARY.values()]
        hit = [p for p, e in zip(PRIMARY, pe) if e is not None and e["verdict_allowed"] and e["ci95"][1] < 1.0]
        if hit:
            txt = ("part of the stair loss is recovered (using measured contact states; " + " and ".join(hit)
                   + f" with the 95 % CI entirely below 1.0; {qualifier(c, 'test_secondary', 'all')})")
            if "P2" in hit:
                txt += "; " + K_NOTE
        else:
            txt = (f"neither P1 nor P2 has its 95 % CI entirely below 1.0 with all {c.n_subj} subjects present, so "
                   "the recovery wording of C7(b) is not used")
        w(f"Answer to A10 item 1 on the stairs: {txt}.\n")
        _c5c_block(c, by, w)
        rows = []
        for m1 in ("W6", "K"):
            for m2 in COMPARATORS:
                e = by.get(eid("test_secondary", "all", MAIN_CELL["test_secondary"], m1, m2, "all", VARIANTS[m1][1]))
                rows.append([f"{m1} / {disp(m2)}", _rc(e), _f(e["mdr"], 3) if e else "n/a", e["reading"] if e else ""])
        w("Against the data-only models on the stairs (secondary, descriptive; the variants use measured contact "
          "states that G and A@B do not have):\n")
        w(md_table(["ratio", "value [95 % CI]", "MDR", "reading"], rows))
    # checks
    w("## Checks\n")
    rows = [[x["name"], x["split"] or "", "pass" if x["passed"] else "FAIL", _short(x["value"]), _short(x["tolerance"])]
            for x in checks]
    w(md_table(["check", "split", "result", "value", "tolerance"], rows))
    # sets
    w("## Contact sets: frames and shares of the usable stance frames\n")
    rows = []
    for sp in c.splits:
        for key, r in c.split_info[sp].diag["shares"].items():
            rows.append([sp, r["name"], r["usable"], r["usable_stance"]] +
                        [f"{r[X]} ({_f(r[f'{X}_share'], 3)})" for X in SETS])
    for key, r in c.train["shares"].items():
        rows.append(["train", r["name"], r["usable"], r["usable_stance"]] +
                    [f"{r[X]} ({_f(r[f'{X}_share'], 3)})" for X in SETS])
    w(md_table(["split", "cell", "usable", "usable stance", "S1 (share)", "S2 (share)", "S3 (share)"], rows))
    sc = s3_counts(c)
    w("Frames per split code (counts only; S1 and S2 from flags.npz, S3 = S2 frames at least 20 frames after the "
      "first and 10 before the last frame of their stance & air_l run): " +
      "; ".join(f"{k} S1 {v['S1']}, S2 {v['S2']}, S3 {v['S3']}" for k, v in sc.items()) + ".\n")
    w("Set descriptions: " + "; ".join(f"{k} = {v}" for k, v in SET_DESC.items()) + ".\n")
    # K
    w("## K fit on the validation frames (C6, C7(d))\n")
    w(K_NOTE + ". Components k1..k6 = heading Fx, Fy, Fz, Mx, My, Mz. Objective: sum over the set's frames of "
      "|Bg_h (w_hat + K (w*_h - w_hat)) - Bg_h w_bw|^2, shown as RMSE = sqrt(objective / (3 n)) in N m/kg. "
      f"SE column: {SE_NOTE}; it is sqrt(diag(RSS / (3n - 6) (A^T A)^-1)) of the unconstrained fit over the 3n "
      "stacked rows (three joints per frame, four subjects). The identification diagnostics are the singular values "
      "of A and the spread of the four leave-one-validation-subject-out K values (last table of this section).\n")
    rows = []
    for X in SETS:
        for s in SEEDS:
            r = c.kfit[s]["report"][X]
            rows.append([X, s, r["n_frames"], _vec(r["k"]), _vec(r["k_unconstrained"]), _vec(r["se_unconstrained"], 4),
                         _vec(r["singular_values"], 1), f"{_f(r['rmse_k0'])} -> {_f(r['rmse_fitted'])}",
                         r["lsq"].get("status", "")])
    w(md_table(["set", "seed", "frames", "k (lsq_linear, bounds 0-1; used)", "k unconstrained (diagnostic)",
                  "naive OLS SE (not interpreted)", "singular values of A", "RMSE at k = 0 -> fitted", "lsq status"],
               rows))
    rows = []
    for X in SETS:
        for s in SEEDS:
            for subj, f_ in c.kfit[s]["report"][X]["loso"].items():
                rows.append([X, s, subj, f_.get("n_frames_fit", 0), f_.get("n_frames_held_out", 0),
                             _vec(f_["k"]) if "k" in f_ else "n/a"])
    w("Leave-one-validation-subject-out K (each held-out subject gets the K fitted on the other three):\n")
    w(md_table(["set", "seed", "held-out subject", "frames fitted", "frames held out", "k"], rows))
    rows = []
    for X in SETS:
        for s in SEEDS:
            lo, hi, nfold = loso_k_range(c.kfit[s]["report"][X]["loso"])
            rows.append([X, s, nfold] + [f"{x:.3f} - {y:.3f}" if _fin(x) and _fin(y) else "n/a"
                                         for x, y in zip(lo, hi)])
    w("Identification diagnostic: per-component range (min - max) of the leave-one-validation-subject-out K values "
      "(k3, k4 and k5 are not interpreted, C7(d)):\n")
    w(md_table(["set", "seed", "folds"] + [f"k{j + 1} ({COMP[j]})" for j in range(6)], rows))
    w("The K applied to the test splits is the one fitted on all four validation subjects.\n")
    # per split
    for sp in c.splits:
        info = c.split_info[sp]
        grps = ("val",) if sp == "val" else ("all", "val")
        main = _cell(info, MAIN_CELL[sp])
        w(f"## {sp}: RMSE (N m/kg, seeds 0-2) in {main['name']}\n")
        for grp in grps[:1]:
            w(f"Subjects: {qualifier(c, sp, grp)}.\n")
            if sp == "val":
                w("Rows marked (in-sample): K fitted on these validation frames (C7(c)).\n")
            w("Every K row (K, K-S2, K-S3, Z+K" + (" and the LOSO K" if sp == "val" else "") + f"): {K_NOTE}. "
              "Every variant row uses measured contact states (assumptions at the top of this file).\n")
            rows = []
            for m in _models_of(info):
                vals = [cell_rmse(c, info, m, "S1", sub, main, grp)[0] for sub in ("all", "stance", "swing")]
                vals += [cell_rmse(c, info, m, X, "set", main, grp)[0] for X in SETS]
                rows.append([_dm(m, sp)] + [_f(x) for x in vals])
            n_all = cell_rmse(c, info, "B", "S1", "all", main, grp)[1]
            w(md_table(["model", f"all ({n_all} frames)", "stance", "swing", "S1 frames", "S2 frames", "S3 frames"],
                         rows))
        cells = [main] + ([_cell(info, E7.REF_KEY)] if sp == "val" else [])
        for cell in cells:
            for grp in grps:
                _ratio_tables(c, by, w, sp, cell, grp)
        if sp != "val":
            _condition_table(c, by, w, sp, info)
    # diagnostics
    _diag_tables(c, w)
    return "\n".join(L) + "\n"


def _files_text(paths):
    groups = {}
    for p in paths:
        r = os.path.realpath(p)
        groups.setdefault(os.path.dirname(p), []).append(os.path.basename(p) + (f" (-> {r})" if r != p else ""))
    return "; ".join(f"{d}/: " + ", ".join(v) for d, v in groups.items()) + "."


def _short(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_short(x) for x in v) + "]"
    if isinstance(v, dict):
        s = json.dumps(E._jsonable(v))
        return s if len(s) <= 220 else s[:217] + "..."
    return str(v)


def _vec(v, nd=3):
    return "[" + " ".join(f"{x:.{nd}f}" if _fin(x) else "n/a" for x in v) + "]"


def _ratio_tables(c, by, w, sp, cell, grp):
    info = c.split_info[sp]
    ck = cell["key"]
    w(f"### {sp}, {cell['name']}: ratios ({qualifier(c, sp, grp)})\n")
    if sp == "val":
        w("Validation ratios of K, K-S2, K-S3 and Z+K are in-sample (K fitted on these frames; no verdict wording); "
          "the leave-one-validation-subject-out K rows are the out-of-sample in-distribution numbers.\n")
    w("Every K row (K, K-S2, K-S3, Z+K" + (" and the LOSO K" if sp == "val" else "") + f"): {K_NOTE}. Every variant "
      "row uses measured contact states (assumptions at the top of this file). A ratio marked (by construction) is 1 "
      "because the variant leaves those frames as B's prediction; a ratio marked (n = k of K subjects) is descriptive "
      "(C7(a)).\n")
    rows = []
    names = list(VARIANT_NAMES) + ([m for m in LOSO] if sp == "val" else [])
    for m in names:
        X = _set_of(m) or "S1"
        ea = by.get(eid(sp, grp, ck, m, "B", "all", X))
        es = by.get(eid(sp, grp, ck, m, "B", "set", X)) if _set_of(m) else None
        rows.append([_dm(m, sp), _rc(ea), _rc(by.get(eid(sp, grp, ck, m, "B", "stance", X))),
                     _rc(by.get(eid(sp, grp, ck, m, "B", "swing", X))), (f"{X}: " + _rc(es)) if es else "n/a",
                     ea["reading"] if ea else "", es["reading"] if es else ""])
    w(f"Variant / B ({FLAG_SECONDARY}" + ("" if sp != "test_secondary" or grp != "all" or not c.final else
                                          "; the all-frames rows of W6 and K are P1 and P2") + "; the swing column of "
      "the balance variants and the stance column of Z are 1 by construction, those frames being left unchanged):\n")
    w(md_table(["variant", "all frames", "stance", "swing", "own set", "reading (all frames)", "reading (own set)"],
                 rows))
    rows = []
    for m in ["B"] + names:
        X = _set_of(m) or "S1"
        cols = []
        for m2 in COMPARATORS:
            cols.append(_rc(by.get(eid(sp, grp, ck, m, m2, "all", X))))
            cols.append(_rc(by.get(eid(sp, grp, ck, m, m2, "set", X))) if (_set_of(m) or m == "B") else "n/a")
        eg = by.get(eid(sp, grp, ck, m, "G", "all", X))
        rows.append([_dm(m, sp)] + cols + [eg["reading"] if eg else ""])
    w("Against G and A@B (every variant row uses measured contact states that G and A@B do not have; B's own-set "
      "columns are its S1 frames):\n")
    w(md_table(["model", "/ G all", "/ G own set", "/ A@B all", "/ A@B own set", "reading / G (all frames)"], rows))
    rows = []
    for m in [x for x in names if _set_of(x)]:
        X = _set_of(m)
        rows.append([f"{_dm(m, sp)} / B", X] + [_rc(by.get(eid(sp, grp, ck, m, "B", s, X))) for s in POS_SUBSETS])
    for m2 in COMPARATORS:
        for X in SETS:
            rows.append([f"B / {disp(m2)}", X] + [_rc(by.get(eid(sp, grp, ck, "B", m2, s, X))) for s in POS_SUBSETS])
    npos = [cell_rmse(c, info, "B", X, s, cell, grp)[1] for X in SETS for s in POS_SUBSETS]
    w("Set-restricted ratios by run position (frames since the first frame of the stance & air_l run; frames per bin "
      f"S1 {npos[0:4]}, S2 {npos[4:8]}, S3 {npos[8:12]}):\n")
    w(md_table(["ratio", "set"] + list(POS_LABELS), rows))
    rows = []
    for s in ("swing",) + DIST_SUBSETS:
        e = by.get(eid(sp, grp, ck, "Z", "B", s, "S1"))
        if e is None:
            continue
        rows.append([subset_label(s, "S1"), e["n_frames"], _f(e["rmse_model"]), _f(e["rmse_comparator"]), _rc(e),
                     e["reading"]])
    w("Z / B on swing frames by distance to the nearest stance frame of the trial (C4; the >= 11 row is the test of "
      "the swing identity; within 5 frames a ratio above 1 reflects the target's 6 Hz filter):\n")
    w(md_table(["subset", "frames", "RMSE Z", "RMSE B", "ratio [95 % CI]", "reading"], rows))


def _condition_table(c, by, w, sp, info):
    series = "ramp" if sp == "test_primary" else "stair"
    for grp in ("all", "val"):
        rows = []
        for cell in info.ratio_cells:
            if cell["direction"] != "both" and cell["cond"] is not None:
                continue
            ck = cell["key"]
            rows.append([cell["name"], cell_rmse(c, info, "B", "S1", "all", cell, grp)[1]] +
                        [_rc(by.get(eid(sp, grp, ck, m, "B", "all", _set_of(m) or "S1"))) for m in ("W6", "F3", "K", "Z")]
                        + [_rc(by.get(eid(sp, grp, ck, "B", m2, "all", "S1"))) for m2 in COMPARATORS])
        w(f"### {sp}: per {E7.SERIES[series]['what']}, all frames ({qualifier(c, sp, grp)})\n")
        w(md_table(["cell", "frames", "W6 / B", "F3 / B", "K / B", "Z / B", "B / G", "B / A@B"], rows))
        w(f"K / B: {K_NOTE}. The variant ratios use measured contact states (assumptions at the top of this file).\n")


def _diag_tables(c, w):
    w("## Diagnostics (no verdict)\n")
    w("w*_h against w_bw (bias = mean of w*_h - w_bw; heading frame, BW and BW m):\n")
    rows = []
    srcs = [(sp, c.split_info[sp].diag["w_star_vs_w_bw"], c.split_info[sp].diag_cells) for sp in c.splits]
    srcs.append(("train", c.train["w_star_vs_w_bw"], None))
    for sp, src, _ in srcs:
        for X in SETS:
            for key, r in src[X].items():
                if not r.get("n"):
                    continue
                rows.append([sp, key, X, r["n"], _vec([r["rmse"][k] for k in COMP]), _vec([r["bias"][k] for k in COMP]),
                             _vec([r["rms_w_bw"][k] for k in COMP])])
    w(md_table(["split", "cell", "set", "frames", "RMSE [Fx Fy Fz Mx My Mz]", "bias", "RMS of w_bw"], rows))
    for sp in c.splits:
        info = c.split_info[sp]
        key = MAIN_CELL[sp]
        rows = []
        for s in SEEDS:
            for X in SETS:
                r = info.diag["w_hat_vs_w_bw"][s][X].get(key) or {}
                if not r.get("n"):
                    continue
                rs = info.diag["w_star_vs_w_bw"][X][key]
                rows.append([s, X, r["n"], _vec([r["rmse"][k] for k in COMP]), _vec([r["bias"][k] for k in COMP]),
                             _vec([rs["rmse"][k] for k in COMP])])
        w(f"{sp}: w_hat of B against w_bw per seed ({key}), with w*_h's RMSE on the same frames:\n")
        w(md_table(["seed", "set", "frames", "w_hat RMSE", "w_hat bias", "w*_h RMSE"], rows))
    rows = []
    for name, src in (("train", c.train["fy_bias_per_subject_S1"]), ("val", c.split_info["val"].diag["fy_bias_per_subject_S1"])):
        for subj, r in src.items():
            rows.append([name, subj, r["n"], _f(r["mean_w_star_minus_w_bw_Fy"])])
    w("Per-subject mean of w*_h Fy minus w_bw Fy on the S1 frames (C2(e)(i); BW):\n")
    w(md_table(["split", "subject", "S1 frames", "mean Fy difference"], rows))
    rows = []
    for sp in c.splits:
        for key, r in c.split_info[sp].diag["bins"].items():
            rows.append([sp, key, r["usable_swing"], _short(list(r["swing_distance"].values())),
                         r["swing_in_trial_without_stance"], r["run_frames"], _short(list(r["run_position"].values())),
                         _short(list(r["run_position_S1"].values()))])
    w("Swing-distance bins (" + ", ".join(DIST_LABELS) + " frames) of the usable swing frames and run-position bins ("
      + ", ".join(POS_LABELS) + ") of the usable stance & air_l run frames and of S1:\n")
    w(md_table(["split", "cell", "swing frames", "per distance bin", "in trials without stance", "run frames",
                  "per position bin", "S1 per position bin"], rows))
    rows = []
    for sp in c.splits:
        dd = c.split_info[sp].diag
        for s in SEEDS:
            rows.append([sp, s, _e(c.repro[s][sp]["max_abs_diff"]), _e(c.repro[s][sp]["max_abs_diff_f64"]),
                         _e(dd["b_rebuild_vs_stored"][s]["max_abs_diff"]), _e(dd["b_rebuild_vs_stored"][s]["mean_abs_diff"]),
                         _e(dd["oracle"]["max_abs_diff"]) if s == SEEDS[0] else ""])
    w("B reproduction (repro.json of infer_a10 and this script's float64 rebuild against the stored pred) and the "
      "ORACLE maximum (N m/kg):\n")
    w(md_table(["split", "seed", "repro.json max", "repro.json f64 max", "rebuilt max", "rebuilt mean", "ORACLE max"],
                 rows))
    lb = c.lumbar
    w("Lumbar coordinates (lumbar.json): constant in every mode " + str(lb.get("constant_in_every_mode")) + "; ranges "
      + "; ".join(f"{m}: " + ", ".join(f"{k} {v[k]['range']:.3g} rad" for k in ("lumbar_extension", "lumbar_bending",
                                                                              "lumbar_rotation"))
                  for m, v in (lb.get("by_mode") or {}).items()) + ".\n")
    items = ((c.bmeta.get("checks") or {}).get("items") or {})
    w("Builder checks (balance meta.json): " + "; ".join(f"{k} {'pass' if v.get('pass') else 'FAIL'}"
                                                         for k, v in items.items()) + ".\n")


def build_jsons(c, entries, checks, prov):
    v = c.split_info["val"]
    lb = c.lumbar
    lumbar = dict(constant_in_every_mode=lb.get("constant_in_every_mode"), units=lb.get("units"),
                  by_mode={m: {k: dict(min=x[k]["min"], max=x[k]["max"], range=x[k]["range"])
                               for k in ("lumbar_extension", "lumbar_bending", "lumbar_rotation")}
                           for m, x in (lb.get("by_mode") or {}).items()})
    prim = ([e["id"] for e in entries if e.get("primary")] if c.final else
            "not computed in --val-only (P1 = W6 / B and P2 = K / B on test_secondary in the final run only)")
    ratios = dict(schema="eval_a10_ratios", mode=c.mode, splits=list(c.splits), created=prov["finished_utc"], spec=SPEC,
                  bootstrap=dict(n_boot=c.n_boot, seed=c.seed, statistic="sqrt(sum_s n_s MSE1_s / sum_s n_s MSE2_s), "
                                 "paired subject bootstrap, the draws of evaluate.bootstrap_ratio",
                                 ci95="2.5th-97.5th percentiles", ci975="1.25th-98.75th percentiles",
                                 mdr="half-width of the 95 % interval", half_width_975="half-width of the 97.5 % "
                                 "interval", ratio_unweighted="sqrt(mean_s MSE1_s / mean_s MSE2_s)"),
                  flags=dict(primary=FLAG_PRIMARY, secondary=FLAG_SECONDARY, in_sample=FLAG_IN_SAMPLE),
                  qualifiers={qualifier_key(sp, g): qualifier(c, sp, g) for sp, g in
                              (("val", "val"), ("test_primary", "all"), ("test_primary", "val"))},
                  qualifier_rule="every entry's reading is stated for the subject set named by its qualifier key",
                  set_descriptions=SET_DESC, subsets={s: SUBSET_TEXT.get(s, s) for s in PHASES},
                  cells={f"{sp}|{x['key']}": x["name"] for sp in c.splits for x in c.split_info[sp].ratio_cells},
                  assumptions=list(ASSUMPTIONS), not_tested=NOT_TESTED, notes=dict(k_note=K_NOTE),
                  reading_rules=("every reading of a variant states that it uses measured contact states (A10 item "
                                 "2), and its caveat field holds that statement; every K entry (K, K-S2, K-S3, Z+K "
                                 "and the LOSO K) holds the K note of C5(d) in its note field, and P2's statement "
                                 "carries it; by_construction marks a variant / B entry whose squared-error sums "
                                 "equal B's in every cell of its subset (ratio 1, no reading, no verdict); an entry "
                                 "with all_subjects_present false is descriptive and carries n_subjects in place of "
                                 "the subject-set qualifier (C7(a))"),
                  primary=prim, n_entries=len(entries), entries=entries)
    diag = dict(schema="eval_a10_diagnostics", mode=c.mode, splits=list(c.splits), created=prov["finished_utc"],
                provenance=prov, checks=checks, n_checks=len(checks), n_failed=sum(not x["passed"] for x in checks),
                row_mapping=c.row_mapping, contact_runs=c.cs["summary"], set_counts_per_split_code=s3_counts(c),
                per_split={sp: c.split_info[sp].diag for sp in c.splits}, train=c.train,
                repro_json={s: c.repro[s] for s in SEEDS}, lumbar=lumbar,
                balance_meta=dict(created=c.bmeta.get("created"), dataset=c.bmeta.get("dataset"),
                                  counts=c.bmeta.get("counts"), checks=c.bmeta.get("checks")),
                assumptions=list(ASSUMPTIONS))
    kf = dict(schema="eval_a10_k_fit", mode=c.mode, created=prov["finished_utc"], spec=SPEC,
              definition=("K = diag(k), k in [0, 1]^6, fitted per seed and set on the validation set frames by "
                          "scipy.optimize.lsq_linear(A, b, bounds=(0, 1)) with A_n = Bg_n diag(w*_n - w_hat_n), "
                          "b_n = Bg_n (w_bw_n - w_hat_n) stacked over frames (3 rows each); unconstrained "
                          "np.linalg.lstsq as a diagnostic; se_unconstrained is the " + SE_NOTE + ", "
                          "sqrt(diag(sigma^2 (A^T A)^-1)) with sigma^2 = RSS / (3n - 6); objective = sum |A k - b|^2; "
                          "LOSO: per held-out validation subject the K of the other three; loso_k_range: per "
                          "component the min and max of the fold K values (the identification diagnostic)"),
              components=list(COMP), note=K_NOTE, se_note=SE_NOTE,
              loso_k_range={s: {X: dict(zip(("min", "max", "n_folds"), loso_k_range(c.kfit[s]["report"][X]["loso"])))
                                for X in SETS} for s in SEEDS},
              applied_to_test_splits="the K fitted on all four validation subjects (per seed and set)",
              seeds={s: c.kfit[s]["report"] for s in SEEDS},
              bg_column_rms_validation_stance=v.diag["bg_column_rms_stance"], c7d_quoted=C7D_EXPECT)
    return ratios, diag, kf


def console_digest(c, by, checks, out, sizes, seconds):
    L = [f"evaluate_a10.py --{c.mode}: splits {', '.join(c.splits)}; wrote {out}: " +
         ", ".join(f"{k} ({v} bytes)" for k, v in sizes.items())]
    nf = [x for x in checks if not x["passed"]]
    L.append(f"checks: {len(checks) - len(nf)} of {len(checks)} pass" + (f"; {len(nf)} FAILED (all listed in "
                                                                         "diagnostics.json and summary.md), first: "
                                                                         + "; ".join(f"{x['name'][:90]} [{x['split']}]"
                                                                                     for x in nf[:5]) if nf else ""))
    v = c.split_info["val"]
    vc = _cell(v, E7.VAL_KEY)
    L.append("validation RMSE (N m/kg, seeds 0-2, all / stance / swing): " + "; ".join(
        f"{_dm(m, 'val')} " + " / ".join(_f(cell_rmse(c, v, m, 'S1', s, vc, 'val')[0]) for s in ('all', 'stance', 'swing'))
        for m in ("B", "Z", "W6", "F3", "K", "K-loso", "G", "A@B")))
    for m in list(VARIANT_NAMES) + list(LOSO):
        X = _set_of(m) or "S1"
        ea = by.get(eid("val", "val", E7.VAL_KEY, m, "B", "all", X))
        es = by.get(eid("val", "val", E7.VAL_KEY, m, "B", "set" if _set_of(m) else "swing", X))
        L.append(f"  val {_dm(m, 'val')} / B: all {_rc(ea)}; {'own set' if _set_of(m) else 'swing'} {_rc(es)}")
    for m2 in COMPARATORS:
        e = by.get(eid("val", "val", E7.VAL_KEY, "B", m2, "all", "S1"))
        L.append(f"  val B / {disp(m2)}: all {_rc(e)}")
    for X in SETS:
        L.append(f"K {X} (seeds 0-2): " + "; ".join(_vec(c.kfit[s]["report"][X]["k"]) for s in SEEDS))
    if c.final:
        for p, (m1, m2) in PRIMARY.items():
            e = by.get(eid("test_secondary", "all", MAIN_CELL["test_secondary"], m1, m2, "all", VARIANTS[m1][1]))
            if e:
                L.append(f"{p} {m1} / {m2}: {_rc(e)}, 97.5 % CI {_ci(e['ci975'])}; {e['reading']} || {e['reading_975']}")
        for sp in TEST_SPLITS:
            ck = MAIN_CELL[sp]
            for m in ("Z", "W6", "F3", "K"):
                e = by.get(eid(sp, "all", ck, m, "B", "all", _set_of(m) or "S1"))
                L.append(f"  {sp} {m} / B: {_rc(e)}")
            for m2 in COMPARATORS:
                e = by.get(eid(sp, "all", ck, "B", m2, "all", "S1"))
                L.append(f"  {sp} B / {disp(m2)}: {_rc(e)}")
    L.append(f"runtime {seconds:.0f} s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    return "\n".join(L) + "\n"


def dump_ratios(ratios):
    """ratios.json: the header indented, then one entry per line (valid JSON)."""
    head = json.dumps(E._jsonable({k: v for k, v in ratios.items() if k != "entries"}), indent=1)
    lines = [json.dumps(E._jsonable(e), separators=(",", ":")) for e in ratios["entries"]]
    return head[:-1].rstrip() + ',\n "entries": [\n' + ",\n".join(lines) + "\n ]\n}\n"


def write_outputs(out_dir, blobs):
    """Every file to a temporary name first, then all renamed into place."""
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


def _inside(path, root):
    p, r = os.path.realpath(path), os.path.realpath(root)
    return p == r or p.startswith(r + os.sep)


CODE_FILES = (("evaluate_a10.py", os.path.abspath(__file__)), ("balance_a10.py", os.path.join(HERE, "balance_a10.py")),
              ("infer_a10.py", os.path.join(HERE, "infer_a10.py")), ("evaluate.py", os.path.abspath(E.__file__)),
              ("evaluate_a7.py", os.path.abspath(E7.__file__)), ("splits_a7.py", os.path.abspath(S2.__file__)),
              ("splits.py", os.path.abspath(E.S.__file__)))


def _is_real_dataset(path):
    """The real dataset_a7, or a tree whose frames.npz resolves to its frames.npz (a symbolic-link copy with the real
    split codes); realpath only, nothing is opened."""
    if os.path.realpath(path) == os.path.realpath(DEFAULT_DATASET):
        return True
    return os.path.realpath(os.path.join(path, "frames.npz")) == os.path.realpath(
        os.path.join(DEFAULT_DATASET, "frames.npz"))


def run(a):
    t0 = time.time()
    started = _utc(t0)
    final = a.mode == "final"
    splits = SPLITS_FINAL if final else SPLITS_VAL_ONLY
    audit = Audit(val_only=not final)
    out = os.path.abspath(a.out)
    if not final and _inside(out, OUT_FINAL):
        raise Refuse(f"--val-only never writes under {OUT_FINAL}")
    if final and _is_real_dataset(a.dataset):
        if os.path.realpath(out) != os.path.realpath(OUT_FINAL):
            raise Refuse(f"--final on the real dataset writes only to {OUT_FINAL} (A10 item 7(d))")
        if a.overwrite:
            raise Refuse(f"--final never overwrites {OUT_FINAL} (A10 item 7(d): one final run)")
    elif final and _inside(out, OUT_FINAL):
        raise Refuse(f"--final on a dataset other than {DEFAULT_DATASET} (a pseudo-test tree, C8) never writes under "
                     f"{OUT_FINAL}")
    existing = [f for f in OUTPUT_FILES if os.path.exists(os.path.join(out, f))]
    if existing and not a.overwrite:
        raise Refuse(f"{out} already holds {existing}; pass --overwrite to replace them")
    if a.n_boot < 1:
        raise Refuse("--n-boot must be at least 1")
    code = {name: audit.file_info(p, name) for name, p in CODE_FILES}
    c = load_inputs(a, audit, splits)
    c.final, c.kfit, c.split_info = final, {}, {}
    for sp in splits:
        c.split_info[sp] = process_split(c, a, audit, sp)
    c.train = train_diagnostics(c)
    entries = compute_ratios(c)
    by = {e["id"]: e for e in entries}
    checks = run_checks(c, entries, a, audit)
    rep0 = {B_RUN.format(s): s for s in SEEDS}
    prov = dict(script="evaluate_a10.py", spec=SPEC, mode=c.mode, splits=list(splits), argv=sys.argv[:],
                python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                platform=platform.platform(), started_utc=started, code=code,
                inputs=dict(dataset=dict(path=os.path.abspath(a.dataset), created=c.meta.get("created")),
                            balance=dict(path=os.path.abspath(a.balance), created=c.bmeta.get("created"),
                                         started=c.bmeta.get("started"),
                                         dataset_created=(c.bmeta.get("dataset") or {}).get("created")),
                            infer=dict(path=os.path.abspath(a.infer),
                                       runs={r: dict(started_utc=c.repro_meta.get(r, {}).get("started_utc"),
                                                     finished_utc=c.repro_meta.get(r, {}).get("finished_utc"))
                                             for r in rep0}),
                            results=os.path.abspath(a.results), runs=c.runs, a7_final=os.path.abspath(a.a7_final)),
                n_boot=c.n_boot, seed=c.seed, files_opened=audit.opened,
                files_opened_resolved=[os.path.realpath(p) for p in audit.opened],
                split_seconds={sp: c.split_info[sp].seconds for sp in splits})
    prov["finished_utc"] = _utc()
    prov["seconds"] = time.time() - t0
    prov["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    summary = build_summary(c, by, checks, prov)
    ratios, diag, kf = build_jsons(c, entries, checks, prov)
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    wr.writerow(["variant", "split", "group", "subset", "joint", "n_frames", "rmse", "n_subjects", "n_subjects_group",
                 "in_sample"])
    for r in rmse_rows(c):
        wr.writerow(list(r[:6]) + ["" if r[6] is None else f"{r[6]:.10g}", r[7], r[8], "true" if r[9] else "false"])
    blobs = {"summary.md": summary.encode(),
             "ratios.json": dump_ratios(ratios).encode(),
             "diagnostics.json": json.dumps(E._jsonable(diag), indent=1).encode(),
             "rmse.csv": buf.getvalue().encode(),
             "k_fit.json": json.dumps(E._jsonable(kf), indent=1).encode()}
    sizes = {k: len(v) for k, v in blobs.items()}
    console = console_digest(c, by, checks, out, sizes, time.time() - t0)
    check_wording({**{k: v.decode() for k, v in blobs.items()}, "console": console})
    write_outputs(out, blobs)
    print(console, end="")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="PRE_SPEC.md Amendment A10 evaluation (balance enforced on B's wrench)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--val-only", dest="mode", action="store_const", const="val-only",
                   help="validation split only (the default); never opens a file named after a test split")
    g.add_argument("--final", dest="mode", action="store_const", const="final",
                   help="validation and both test splits (the final run of A10 item 7(d), by the author only)")
    ap.set_defaults(mode="val-only")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--balance", default=DEFAULT_BALANCE)
    ap.add_argument("--infer", default=DEFAULT_INFER)
    ap.add_argument("--results", default=DEFAULT_RESULTS)
    ap.add_argument("--a7-final", default=DEFAULT_A7_FINAL,
                    help="eval_a7/final (gates.json, a7/curves.csv): A7 validation numbers to reproduce (a check)")
    ap.add_argument("--out", default=None, help=f"output directory (default {OUT_VAL} or, with --final, {OUT_FINAL})")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="replace earlier outputs in --out")
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = OUT_FINAL if a.mode == "final" else OUT_VAL
    try:
        return run(a)
    except Refuse as e:
        print(f"REFUSED (exit 2): {e}")
        print(f"nothing was written; any file already in {a.out} is from an earlier run")
        return 2


if __name__ == "__main__":
    sys.exit(main())
