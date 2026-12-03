#!/usr/bin/env python3
"""Split version 2 (PRE_SPEC.md Amendment A7 item 2): training on level walking only.

Training conditions: treadmill trials (all frames; they carry no labels) and level-ground trials
(labels stand, stand-walk, walk, turn1, turn2, walk-stand).  Within them the frames of AB10, AB15,
AB20 and AB27 are the validation set (1) and the other subjects' frames the training set (0): frame
for frame the version-1 codes of these trials (splits.py).  Test conditions: every ramp trial (6
inclines) and every stair trial (4 heights) of all subjects: ramp frames labelled rampascent or
rampdescent -> 2 (test_primary), stair frames labelled stairascent or stairdescent -> 3
(test_secondary), every other frame of a ramp or stair trial (walk, the transition labels, idle,
unlabelled) -> -1.  The label 'idle' is excluded (-1) everywhere.  Frames with valid == False keep
their code; every loader and every metric masks on valid and finite targets.

Same interface as splits.py: is_test_trial(mode, incline_deg, stair_in) -> bool (raises ValueError
on an unknown mode or condition value, so nothing unknown can fall into the training set);
assign_split(subject_num, mode, incline_deg, stair_in, labels) -> int8 array over frames;
split_definition() -> dict stored in dataset meta.json; condition_groups() -> the per-condition
cells of the evaluation tables.  Constants shared with version 1 are imported from splits.py (one
source of truth): modes, condition values, validation subjects, split codes, label vocabulary.
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

from splits import (MODES, MODE_CODES, ALL_RAMP_INCLINES, ALL_STAIR_IN, COND_TOL,  # noqa: E402,F401
                    VAL_SUBJECTS, EXCLUDED_LABELS, NO_LABEL_VALUES, SPLIT_TRAIN, SPLIT_VAL,
                    SPLIT_TEST_PRIMARY, SPLIT_TEST_SECONDARY, SPLIT_EXCLUDED, SPLIT_CODES,
                    SPLIT_NAMES, LABELS_BY_MODE, LABEL_VOCAB, subject_num, check_condition,
                    unknown_labels, val_subject_names)

SPLIT_DEFINITION_VERSION = "2"
SOURCE = "PRE_SPEC.md Amendment A7 item 2"

TRAIN_MODES = ("treadmill", "levelground")
TEST_MODES = ("ramp", "stair")
TEST_RAMP_INCLINES = tuple(ALL_RAMP_INCLINES)       # every incline is a test condition
TEST_STAIR_IN = tuple(ALL_STAIR_IN)                 # every height is a test condition
PRIMARY_TEST_LABELS = ("rampascent", "rampdescent")        # inside ramp trials -> 2
SECONDARY_TEST_LABELS = ("stairascent", "stairdescent")   # inside stair trials -> 3
_TEST_BY_MODE = {"ramp": (PRIMARY_TEST_LABELS, SPLIT_TEST_PRIMARY),
                 "stair": (SECONDARY_TEST_LABELS, SPLIT_TEST_SECONDARY)}
DIRECTIONS = (("ascent", "ascent"), ("descent", "descent"))

__all__ = ["SPLIT_DEFINITION_VERSION", "SOURCE", "TRAIN_MODES", "TEST_MODES", "TEST_RAMP_INCLINES",
           "TEST_STAIR_IN", "PRIMARY_TEST_LABELS", "SECONDARY_TEST_LABELS", "MODES", "MODE_CODES",
           "ALL_RAMP_INCLINES", "ALL_STAIR_IN", "COND_TOL", "VAL_SUBJECTS", "EXCLUDED_LABELS",
           "NO_LABEL_VALUES", "SPLIT_TRAIN", "SPLIT_VAL", "SPLIT_TEST_PRIMARY", "SPLIT_TEST_SECONDARY",
           "SPLIT_EXCLUDED", "SPLIT_CODES", "SPLIT_NAMES", "LABELS_BY_MODE", "LABEL_VOCAB",
           "subject_num", "check_condition", "unknown_labels", "val_subject_names", "is_test_trial",
           "assign_split", "split_definition", "condition_groups"]


def is_test_trial(mode, incline_deg, stair_in):
    """True for every ramp and every stair trial (all inclines and heights); raises ValueError for an
    unknown mode or a condition value outside the known sets (splits.check_condition)."""
    problems = check_condition(mode, incline_deg, stair_in)
    if problems:
        raise ValueError("; ".join(problems))
    return str(mode) in TEST_MODES


def assign_split(subject, mode, incline_deg, stair_in, labels):
    """Split code (int8) of every frame of one trial by the version-2 rules (module docstring).
    subject: the subject number (6 for AB06) or its name; labels: (n,) labels of the frames."""
    s_num = subject_num(subject)
    mode = str(mode)
    lab = np.asarray(labels).astype(str)
    if lab.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {lab.shape}")
    n = lab.shape[0]
    if is_test_trial(mode, incline_deg, stair_in):
        labs, code = _TEST_BY_MODE[mode]
        split = np.full(n, SPLIT_EXCLUDED, dtype=np.int8)
        split[np.isin(lab, labs)] = code
    else:
        split = np.full(n, SPLIT_VAL if s_num in VAL_SUBJECTS else SPLIT_TRAIN, dtype=np.int8)
    split[np.isin(lab, EXCLUDED_LABELS)] = SPLIT_EXCLUDED
    return split


def condition_groups():
    """The per-condition cells of the evaluation tables per split: list of (name, mode_code, cond,
    labels); cond is matched against frames.cond within COND_TOL (None: any), labels against the
    frame label (None: any).  val: treadmill, level ground; test_primary: incline x direction (12);
    test_secondary: height x direction (8)."""
    val = [("treadmill", MODE_CODES["treadmill"], None, None),
           ("level ground", MODE_CODES["levelground"], None, None)]
    tp = [(f"ramp {inc:g} deg {d}", MODE_CODES["ramp"], float(inc), (f"ramp{d}",))
          for inc in ALL_RAMP_INCLINES for d, _ in DIRECTIONS]
    ts = [(f"stair {h:d} in {d}", MODE_CODES["stair"], float(h), (f"stair{d}",))
          for h in ALL_STAIR_IN for d, _ in DIRECTIONS]
    return {"val": val, "test_primary": tp, "test_secondary": ts}


def split_definition():
    """The split constants and rules (stored as meta.json 'split_definition')."""
    return {
        "version": SPLIT_DEFINITION_VERSION,
        "source": SOURCE,
        "split_codes": dict(SPLIT_CODES),
        "modes": list(MODES),
        "mode_codes": dict(MODE_CODES),
        "train_modes": list(TRAIN_MODES),
        "test_modes": list(TEST_MODES),
        "train_ramp_inclines_deg": [],
        "test_ramp_inclines_deg": list(TEST_RAMP_INCLINES),
        "train_stair_in": [],
        "test_stair_in": list(TEST_STAIR_IN),
        "condition_tolerance": COND_TOL,
        "val_subjects": val_subject_names(),
        "val_subject_nums": list(VAL_SUBJECTS),
        "primary_test_labels": list(PRIMARY_TEST_LABELS),
        "secondary_test_labels": list(SECONDARY_TEST_LABELS),
        "excluded_labels": list(EXCLUDED_LABELS),
        "no_label_values": list(NO_LABEL_VALUES),
        "labels_by_mode": {k: list(v) for k, v in LABELS_BY_MODE.items()},
        "rules": [
            "test-condition trials: every ramp trial (inclines 5.2, 7.795, 9.207, 10.989, 12.416, 18.0 "
            "deg) and every stair trial (heights 4, 5, 6, 7 in), all subjects",
            "inside ramp trials: labels rampascent, rampdescent -> 2 (test_primary); every other frame "
            "-> -1",
            "inside stair trials: labels stairascent, stairdescent -> 3 (test_secondary); every other "
            "frame -> -1",
            "training-condition trials (treadmill, levelground): subjects AB10, AB15, AB20, AB27 -> 1 "
            "(val), other subjects -> 0 (train); frame for frame the version-1 codes of these trials",
            "label 'idle' -> -1 everywhere",
            "frames with valid == False keep their code; loaders and metrics mask on valid and "
            "finite Y",
        ],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(split_definition(), indent=1))
