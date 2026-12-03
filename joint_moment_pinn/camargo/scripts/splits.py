#!/usr/bin/env python3
"""Pre-specified condition and subject splits (PRE_SPEC.md Amendment A1 item 8).

Test conditions (all subjects): ramp trials with incline_deg == 18.0 (ramp_6_*) and stair trials with
stair_in == 7 (stair_4_*).  Inside them, frames labelled rampascent / rampdescent / stairascent /
stairdescent are the primary test set (split 2), the transition labels (walk-rampascent,
rampascent-walk, ...) the secondary test set (split 3), every other frame of a test-condition trial
is excluded (-1).  Training conditions (treadmill, level ground, ramp inclines 5.2-12.416 deg, stair
heights 4-6 in): frames of AB10, AB15, AB20, AB27 (every fifth subject in sorted order) are the
validation set (1), the other subjects' frames the training set (0).  The label 'idle' is excluded
(-1) everywhere.  Frames with valid == False keep their split code; every loader and every metric
masks on valid and finite targets.  The secondary subject split of PRE_SPEC.md line 56 (5-fold
leave-subjects-out within all conditions) is deferred by Amendment A3 item 2 and not implemented.

Functions: subject_num('AB06') -> 6; check_condition(mode, incline_deg, stair_in) -> list of
problems; is_test_trial(mode, incline_deg, stair_in) -> bool (tolerance 1e-3; raises ValueError on an
unknown mode or condition value); unknown_labels(mode, labels) -> labels outside the mode's
vocabulary; assign_split(subject_num, mode, incline_deg, stair_in, labels) -> int8 array over frames;
split_definition() -> dict stored in dataset meta.json.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math  # noqa: E402
import re  # noqa: E402

import numpy as np  # noqa: E402

SPLIT_DEFINITION_VERSION = "1"

MODES = ("treadmill", "levelground", "ramp", "stair")
MODE_CODES = {m: i for i, m in enumerate(MODES)}          # frames.npz 'mode' (int8)

ALL_RAMP_INCLINES = (5.2, 7.795, 9.207, 10.989, 12.416, 18.0)   # ramp_1 .. ramp_6 [deg]
TRAIN_RAMP_INCLINES = (5.2, 7.795, 9.207, 10.989, 12.416)
TEST_RAMP_INCLINE = 18.0
ALL_STAIR_IN = (4, 5, 6, 7)                                      # stair_1 .. stair_4 [in]
TRAIN_STAIR_IN = (4, 5, 6)
TEST_STAIR_IN = 7
COND_TOL = 1e-3

VAL_SUBJECTS = (10, 15, 20, 27)

PRIMARY_TEST_LABELS = ("rampascent", "rampdescent", "stairascent", "stairdescent")
SECONDARY_TEST_LABELS = ("walk-rampascent", "rampascent-walk", "walk-rampdescent", "rampdescent-walk",
                         "walk-stairascent", "stairascent-walk", "walk-stairdescent",
                         "stairdescent-walk")
EXCLUDED_LABELS = ("idle",)
# What the npz 'label' array holds on the treadmill, where the conditions file has no labels:
# convert_trial.py writes 'treadmill' (camargo_io), NPZ schema v1 as first described used ''.
NO_LABEL_VALUES = ("", "treadmill")

SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST_PRIMARY = 2
SPLIT_TEST_SECONDARY = 3
SPLIT_EXCLUDED = -1
SPLIT_CODES = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "test_primary": SPLIT_TEST_PRIMARY,
               "test_secondary": SPLIT_TEST_SECONDARY, "excluded": SPLIT_EXCLUDED}
SPLIT_NAMES = {v: k for k, v in SPLIT_CODES.items()}

LABELS_BY_MODE = {
    "treadmill": (),
    "levelground": ("idle", "stand", "stand-walk", "walk", "turn1", "turn2", "walk-stand"),
    "ramp": ("idle", "walk", "walk-rampascent", "rampascent", "rampascent-walk",
             "walk-rampdescent", "rampdescent", "rampdescent-walk"),
    "stair": ("idle", "walk", "walk-stairascent", "stairascent", "stairascent-walk",
              "walk-stairdescent", "stairdescent", "stairdescent-walk"),
}
LABEL_VOCAB = tuple(sorted(set().union(*[set(v) for v in LABELS_BY_MODE.values()])))

# test labels that belong to each test mode (a stair label inside a ramp trial is never a test frame)
_PRIMARY_BY_MODE = {"ramp": ("rampascent", "rampdescent"), "stair": ("stairascent", "stairdescent")}
_SECONDARY_BY_MODE = {
    "ramp": ("walk-rampascent", "rampascent-walk", "walk-rampdescent", "rampdescent-walk"),
    "stair": ("walk-stairascent", "stairascent-walk", "walk-stairdescent", "stairdescent-walk"),
}

__all__ = ["MODES", "MODE_CODES", "ALL_RAMP_INCLINES", "TRAIN_RAMP_INCLINES", "TEST_RAMP_INCLINE",
           "ALL_STAIR_IN", "TRAIN_STAIR_IN", "TEST_STAIR_IN", "COND_TOL", "VAL_SUBJECTS",
           "PRIMARY_TEST_LABELS", "SECONDARY_TEST_LABELS", "EXCLUDED_LABELS", "NO_LABEL_VALUES",
           "SPLIT_TRAIN", "SPLIT_VAL", "SPLIT_TEST_PRIMARY", "SPLIT_TEST_SECONDARY", "SPLIT_EXCLUDED",
           "SPLIT_CODES", "SPLIT_NAMES", "LABELS_BY_MODE", "LABEL_VOCAB", "subject_num",
           "check_condition", "is_test_trial", "unknown_labels", "assign_split", "split_definition",
           "val_subject_names"]


def subject_num(subject):
    """'AB06' -> 6 (an int is returned unchanged)."""
    if isinstance(subject, (int, np.integer)) and not isinstance(subject, bool):
        return int(subject)
    m = re.fullmatch(r"AB(\d+)", str(subject).strip())
    if not m:
        raise ValueError(f"subject {subject!r} is not of the form ABnn")
    return int(m.group(1))


_subject_num = subject_num   # alias used where a parameter shadows the name


def val_subject_names():
    return [f"AB{n:02d}" for n in VAL_SUBJECTS]


def _as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def _nearest(x, values, tol=COND_TOL):
    """The entry of values within tol of x, or None (also for non-finite x)."""
    if not math.isfinite(x):
        return None
    for v in values:
        if abs(x - float(v)) <= tol:
            return v
    return None


def check_condition(mode, incline_deg, stair_in):
    """Problems (list of str) with a trial's mode and condition values; empty when consistent.
    ramp: incline_deg must be one of ALL_RAMP_INCLINES (within COND_TOL), stair_in NaN; stair:
    stair_in one of ALL_STAIR_IN, incline_deg NaN; treadmill and levelground: both NaN."""
    mode = str(mode)
    inc, st = _as_float(incline_deg), _as_float(stair_in)
    out = []
    if mode not in MODES:
        return [f"unknown mode {mode!r}"]
    if mode == "ramp":
        if _nearest(inc, ALL_RAMP_INCLINES) is None:
            out.append(f"unknown ramp incline {incline_deg!r} (expected one of {ALL_RAMP_INCLINES})")
    elif math.isfinite(inc):
        out.append(f"incline_deg {incline_deg!r} set for mode {mode}")
    if mode == "stair":
        if _nearest(st, ALL_STAIR_IN) is None:
            out.append(f"unknown stair height {stair_in!r} (expected one of {ALL_STAIR_IN})")
    elif math.isfinite(st):
        out.append(f"stair_in {stair_in!r} set for mode {mode}")
    return out


def is_test_trial(mode, incline_deg, stair_in):
    """True for the pre-specified test conditions (ramp 18.0 deg, stair 7 in), tolerance 1e-3.
    Raises ValueError for an unknown mode or a condition value outside the known sets, so that an
    unknown condition can never fall silently into the training set."""
    problems = check_condition(mode, incline_deg, stair_in)
    if problems:
        raise ValueError("; ".join(problems))
    if mode == "ramp":
        return abs(_as_float(incline_deg) - TEST_RAMP_INCLINE) <= COND_TOL
    if mode == "stair":
        return abs(_as_float(stair_in) - TEST_STAIR_IN) <= COND_TOL
    return False


def unknown_labels(mode, labels):
    """Sorted labels of a trial that are not in the vocabulary of its mode.  On the treadmill only
    the no-label values ('' or 'treadmill') are allowed; elsewhere they are unknown."""
    lab = np.unique(np.asarray(labels).astype(str))
    allowed = set(NO_LABEL_VALUES) if mode == "treadmill" else set(LABELS_BY_MODE.get(mode, ()))
    return sorted(str(x) for x in lab if str(x) not in allowed)


def assign_split(subject_num, mode, incline_deg, stair_in, labels):
    """Split code (int8) of every frame of one trial; see the module docstring for the rules.
    subject_num: the subject number (6 for AB06) or its name; labels: (n,) labels of the frames."""
    s_num = _subject_num(subject_num)
    lab = np.asarray(labels).astype(str)
    if lab.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {lab.shape}")
    n = lab.shape[0]
    if is_test_trial(mode, incline_deg, stair_in):
        split = np.full(n, SPLIT_EXCLUDED, dtype=np.int8)
        split[np.isin(lab, _PRIMARY_BY_MODE[mode])] = SPLIT_TEST_PRIMARY
        split[np.isin(lab, _SECONDARY_BY_MODE[mode])] = SPLIT_TEST_SECONDARY
    else:
        split = np.full(n, SPLIT_VAL if s_num in VAL_SUBJECTS else SPLIT_TRAIN, dtype=np.int8)
    split[np.isin(lab, EXCLUDED_LABELS)] = SPLIT_EXCLUDED
    return split


def split_definition():
    """The split constants and rules (stored as meta.json 'split_definition')."""
    return {
        "version": SPLIT_DEFINITION_VERSION,
        "source": "PRE_SPEC.md Amendment A1 item 8",
        "split_codes": dict(SPLIT_CODES),
        "modes": list(MODES),
        "mode_codes": dict(MODE_CODES),
        "train_ramp_inclines_deg": list(TRAIN_RAMP_INCLINES),
        "test_ramp_incline_deg": TEST_RAMP_INCLINE,
        "train_stair_in": list(TRAIN_STAIR_IN),
        "test_stair_in": TEST_STAIR_IN,
        "condition_tolerance": COND_TOL,
        "val_subjects": val_subject_names(),
        "val_subject_nums": list(VAL_SUBJECTS),
        "primary_test_labels": list(PRIMARY_TEST_LABELS),
        "secondary_test_labels": list(SECONDARY_TEST_LABELS),
        "excluded_labels": list(EXCLUDED_LABELS),
        "no_label_values": list(NO_LABEL_VALUES),
        "labels_by_mode": {k: list(v) for k, v in LABELS_BY_MODE.items()},
        "rules": [
            "test-condition trials: mode ramp with |incline_deg - 18.0| <= 1e-3 (ramp_6_*) and mode "
            "stair with |stair_in - 7| <= 1e-3 (stair_4_*), all subjects",
            "inside test-condition trials: labels rampascent, rampdescent, stairascent, stairdescent "
            "-> 2 (test_primary); walk-rampascent, rampascent-walk, walk-rampdescent, rampdescent-walk,"
            " walk-stairascent, stairascent-walk, walk-stairdescent, stairdescent-walk -> 3 "
            "(test_secondary); every other frame -> -1",
            "training-condition trials (treadmill, levelground, ramp 5.2-12.416 deg, stair 4-6 in): "
            "subjects AB10, AB15, AB20, AB27 -> 1 (val), other subjects -> 0 (train)",
            "label 'idle' -> -1 everywhere",
            "frames with valid == False keep their code; loaders and metrics mask on valid and "
            "finite Y",
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(split_definition(), indent=1))
