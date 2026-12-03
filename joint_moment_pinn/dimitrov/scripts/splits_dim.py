"""Split definition of the Dimitrov 2023 experiment (dimitrov/PRE_SPEC.md "Splits", version "3").

Same interface as camargo/scripts/splits.py so that build_dataset.py, evaluate.py and the trainers
work unchanged with `module.S = splits_dim`:
  MODES, MODE_CODES, ALL_RAMP_INCLINES, ALL_STAIR_IN, COND_TOL, VAL_SUBJECTS, PRIMARY_TEST_LABELS,
  SECONDARY_TEST_LABELS, EXCLUDED_LABELS, NO_LABEL_VALUES, SPLIT_* codes, SPLIT_CODES, SPLIT_NAMES,
  LABELS_BY_MODE, LABEL_VOCAB, subject_num, val_subject_names, check_condition, is_test_trial,
  unknown_labels, assign_split, split_definition, condition_groups (the evaluate.py table cells).

Rules (frozen 2026-11-01 before any conversion):
  train          levelground trials of every subject except the validation subjects
  val            levelground trials of P03 and P08
  test_primary   ramp trials (5 and 15 deg, both directions, all speeds), labels rampascent/rampdescent
  test_secondary stair trials (one height), labels stairascent/stairdescent
  excluded       everything else (there is nothing else in a correct build)
Mode codes keep the Camargo numbering (treadmill 0 is unused here) so that frames.npz is readable by the
Camargo tools.
"""
import re

import numpy as np

VERSION = "3"
SOURCE = "dimitrov/PRE_SPEC.md (Splits), 2026-11-01"

MODES = ("treadmill", "levelground", "ramp", "stair")      # treadmill unused: code compatibility
MODE_CODES = {m: i for i, m in enumerate(MODES)}
TRAIN_MODES = ("levelground",)
TEST_MODES = ("ramp", "stair")
ALL_RAMP_INCLINES = (5.0, 15.0)
ALL_STAIR_IN = (6.5,)          # 0.165 m rise; the label is nominal (inches), the value identifies the condition
COND_TOL = 1e-3
VAL_SUBJECTS = (3, 8)
PRIMARY_TEST_LABELS = ("rampascent", "rampdescent")
SECONDARY_TEST_LABELS = ("stairascent", "stairdescent")
EXCLUDED_LABELS = ("idle",)
NO_LABEL_VALUES = ("", "treadmill")

SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST_PRIMARY, SPLIT_TEST_SECONDARY, SPLIT_EXCLUDED = 0, 1, 2, 3, -1
SPLIT_CODES = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "test_primary": SPLIT_TEST_PRIMARY,
               "test_secondary": SPLIT_TEST_SECONDARY, "excluded": SPLIT_EXCLUDED}
SPLIT_NAMES = {v: k for k, v in SPLIT_CODES.items()}

LABELS_BY_MODE = {
    "treadmill": (),
    "levelground": ("walk", "sidestep", "sitstandwalk", "standtowalk"),
    "ramp": ("rampascent", "rampdescent"),
    "stair": ("stairascent", "stairdescent"),
}
LABEL_VOCAB = tuple(l for m in MODES for l in LABELS_BY_MODE[m])
SPEEDS = ("slow", "ss", "fast")
_SUBJ = re.compile(r"^P(\d+)$")


def subject_num(subject):
    """3 from 'P03'."""
    m = _SUBJ.match(str(subject))
    if not m:
        raise ValueError(f"subject {subject!r} is not Pxx")
    return int(m.group(1))


def val_subject_names():
    return [f"P{k:02d}" for k in VAL_SUBJECTS]


def _as_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _nearest(value, table):
    v = _as_float(value)
    if v != v:
        return None
    for c in table:
        if abs(v - c) <= COND_TOL:
            return c
    return None


def check_condition(mode, incline_deg, stair_in):
    """Problems (strings) with a trial's condition values for its mode; empty when consistent."""
    out = []
    inc, st = _as_float(incline_deg), _as_float(stair_in)
    if mode not in MODES:
        out.append(f"unknown mode {mode!r}")
        return out
    if mode == "treadmill":
        out.append("treadmill trials do not exist in this dataset")
    if mode == "ramp":
        if _nearest(inc, ALL_RAMP_INCLINES) is None:
            out.append(f"ramp incline {inc} is not one of {ALL_RAMP_INCLINES}")
    elif inc == inc:
        out.append(f"incline_deg {inc} set on a {mode} trial (must be NaN)")
    if mode == "stair":
        if _nearest(st, ALL_STAIR_IN) is None:
            out.append(f"stair_in {st} is not one of {ALL_STAIR_IN}")
    elif st == st:
        out.append(f"stair_in {st} set on a {mode} trial (must be NaN)")
    return out


def is_test_trial(mode, incline_deg=None, stair_in=None):
    return mode in TEST_MODES


def unknown_labels(mode, labels):
    """Sorted labels of the frames that are neither in the mode's vocabulary nor excluded/no-label."""
    allowed = set(LABELS_BY_MODE.get(mode, ())) | set(EXCLUDED_LABELS) | set(NO_LABEL_VALUES)
    return sorted({str(l) for l in set(str(x) for x in labels) if l not in allowed})


def assign_split(subject_num_, mode, incline_deg, stair_in, labels):
    """Per-frame split codes, an int8 array of len(labels), for one trial (as camargo/scripts/splits.py
    returns them; build_dataset.fill_trial compares the array element-wise).  subject_num_: int or 'Pxx'."""
    k = subject_num_ if isinstance(subject_num_, int) else subject_num(subject_num_)
    probs = check_condition(mode, incline_deg, stair_in)
    if probs:
        raise ValueError("; ".join(probs))
    labs = [str(x) for x in labels]
    out = []
    for l in labs:
        if l in EXCLUDED_LABELS:
            out.append(SPLIT_EXCLUDED)
        elif mode == "levelground":
            if l not in LABELS_BY_MODE["levelground"]:
                out.append(SPLIT_EXCLUDED)
            else:
                out.append(SPLIT_VAL if k in VAL_SUBJECTS else SPLIT_TRAIN)
        elif mode == "ramp":
            out.append(SPLIT_TEST_PRIMARY if l in PRIMARY_TEST_LABELS else SPLIT_EXCLUDED)
        elif mode == "stair":
            out.append(SPLIT_TEST_SECONDARY if l in SECONDARY_TEST_LABELS else SPLIT_EXCLUDED)
        else:
            out.append(SPLIT_EXCLUDED)
    return np.asarray(out, dtype=np.int8)


def condition_groups():
    """Table cells of evaluate.py per split: (name, mode_code, cond_value or None, labels or None)."""
    val = [(f"level {l}", MODE_CODES["levelground"], None, (l,)) for l in LABELS_BY_MODE["levelground"]]
    prim = [(f"ramp {inc:g} deg {d}", MODE_CODES["ramp"], inc, (l,))
            for inc in ALL_RAMP_INCLINES for d, l in (("ascent", "rampascent"), ("descent", "rampdescent"))]
    sec = [(f"stair {d}", MODE_CODES["stair"], ALL_STAIR_IN[0], (l,))
           for d, l in (("ascent", "stairascent"), ("descent", "stairdescent"))]
    return {"val": val, "test_primary": prim, "test_secondary": sec}


def split_definition():
    return {
        "version": VERSION,
        "source": SOURCE,
        "split_codes": dict(SPLIT_CODES),
        "modes": list(MODES),
        "mode_codes": dict(MODE_CODES),
        "train_modes": list(TRAIN_MODES),
        "test_modes": list(TEST_MODES),
        "train_ramp_inclines": [],
        "test_ramp_inclines": list(ALL_RAMP_INCLINES),
        "train_stair_in": [],
        "test_stair_in": list(ALL_STAIR_IN),
        "condition_tolerance": COND_TOL,
        "val_subjects": val_subject_names(),
        "val_subject_nums": list(VAL_SUBJECTS),
        "primary_test_labels": list(PRIMARY_TEST_LABELS),
        "secondary_test_labels": list(SECONDARY_TEST_LABELS),
        "excluded_labels": list(EXCLUDED_LABELS),
        "no_label_values": list(NO_LABEL_VALUES),
        "labels_by_mode": {m: list(v) for m, v in LABELS_BY_MODE.items()},
        "rules": [
            "train: level-ground trials of every subject except P03 and P08 (all four level labels)",
            "val: level-ground trials of P03 and P08",
            "test_primary: ramp trials of all subjects (5 and 15 deg, ascent and descent, three speeds)",
            "test_secondary: stair trials of all subjects (ascent and descent, three speeds)",
            "excluded: idle or unlabelled frames (none expected); trials excluded before conversion are listed in "
            "dimitrov/notes/G3_G5_gates.md and never enter the dataset",
        ],
    }
