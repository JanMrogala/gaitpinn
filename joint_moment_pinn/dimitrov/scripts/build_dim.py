#!/usr/bin/env python3
"""build_dim.py - dataset_v1 build of the Dimitrov 2023 npz trials (dimitrov/PRE_SPEC.md "Dataset").

Usage
  python3 -I -B build_dim.py --npz-root dimitrov_data/raw_npz --out dimitrov_data/dataset_v1 \
      --created 2026-11-01T18:00:00Z [--subjects P01 P02 ...] [--workers 4] [--overwrite]

camargo/scripts/build_dataset.py is run unchanged (same arrays, schema, checks, normalisation, meta.json)
with its split module replaced by splits_dim (version "3": train = level ground of 8 subjects, val = level
ground of P03 and P08, test_primary = ramps, test_secondary = stairs) and its trial discovery replaced by
one that globs Pxx/<mode>/*.npz instead of ABxx/<mode>/*.npz.

The patching happens at module level on purpose: build_dataset.py scans and fills the trials in 'spawn'
worker processes, which re-import this file as __mp_main__ and therefore apply the same patches before
they unpickle build_dataset.scan_trial / fill_trial.  Every worker checks that it sees the patched
module (a build with Camargo splits would fail on the first Pxx subject name anyway).

After a successful build the meta.json gets source.builder = "build_dim.py" and source.split_module =
"splits_dim.py"; nothing else is changed.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, "..", "..", "camargo", "scripts"))
for p in (CAMARGO, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import splits_dim as SD  # noqa: E402
import build_dataset as BD  # noqa: E402

BD.S = SD
BD.LABELS = SD.LABEL_VOCAB
BD.LABEL_INDEX = {lab: i for i, lab in enumerate(BD.LABELS)}
BD.SPLIT_ORDER = (SD.SPLIT_TRAIN, SD.SPLIT_VAL, SD.SPLIT_TEST_PRIMARY, SD.SPLIT_TEST_SECONDARY, SD.SPLIT_EXCLUDED)
SUBJECT_GLOB = "P[0-9][0-9]"


def discover(root, subjects=None):
    """build_dataset.discover with the Dimitrov subject directories Pxx."""
    problems = []
    files = glob.glob(os.path.join(root, SUBJECT_GLOB, "*", "*.npz"))
    entries = []
    for p in files:
        mode_dir = os.path.basename(os.path.dirname(p))
        subj_dir = os.path.basename(os.path.dirname(os.path.dirname(p)))
        stem = os.path.basename(p)[:-4]
        try:
            num = SD.subject_num(subj_dir)
        except ValueError as e:
            problems.append(f"{p}: {e}")
            continue
        if mode_dir not in SD.MODES:
            problems.append(f"{p}: unknown mode directory {mode_dir!r}")
            continue
        if subjects is not None and subj_dir not in subjects:
            continue
        entries.append((num, SD.MODES.index(mode_dir), stem, subj_dir, mode_dir, p))
    entries.sort(key=lambda e: (e[0], e[1], e[2]))
    if subjects is not None:
        found = {e[3] for e in entries}
        for s in subjects:
            if s not in found:
                problems.append(f"--subjects {s}: no npz files under {root}/{s}/")
    return [(e[3], e[4], e[2], e[5]) for e in entries], problems


BD.discover = discover

_orig_scan, _orig_fill = BD.scan_trial, BD.fill_trial


def _check_patched():
    if BD.S is not SD or BD.LABELS != SD.LABEL_VOCAB:
        raise RuntimeError("build_dataset is not patched with splits_dim in this process")


def scan_trial(task):
    _check_patched()
    return _orig_scan(task)


def fill_trial(task):
    _check_patched()
    return _orig_fill(task)


scan_trial.__module__ = fill_trial.__module__ = __name__
BD.scan_trial, BD.fill_trial = scan_trial, fill_trial


def _out_dir(argv):
    for i, a in enumerate(argv):
        if a == "--out" and i + 1 < len(argv):
            return os.path.abspath(argv[i + 1].rstrip("/"))
        if a.startswith("--out="):
            return os.path.abspath(a.split("=", 1)[1].rstrip("/"))
    return None


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    root = None
    for i, a in enumerate(argv):
        if a == "--npz-root" and i + 1 < len(argv):
            root = os.path.abspath(argv[i + 1])
    if root is not None and not glob.glob(os.path.join(root, SUBJECT_GLOB, "*", "*.npz")):
        print(f"ERROR: no npz files found under {root}/{SUBJECT_GLOB}/<mode>/")
        return 2
    rc = BD.main(argv)
    out = _out_dir(argv)
    if rc == 0 and out and os.path.exists(os.path.join(out, "meta.json")):
        with open(os.path.join(out, "meta.json")) as fh:
            meta = json.load(fh)
        if str((meta.get("split_definition") or {}).get("version")) != SD.VERSION:
            print(f"ERROR: meta.json split_definition version is not {SD.VERSION!r}")
            return 2
        src = dict(meta.get("source", {}))
        src["builder"] = "build_dim.py"
        src["builder_core"] = "camargo/scripts/build_dataset.py (unchanged code, split module splits_dim)"
        src["split_module"] = "splits_dim.py"
        meta["source"] = src
        with open(os.path.join(out, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        print("meta.json: source.builder = build_dim.py, split_definition version "
              f"{meta['split_definition']['version']}, subjects {meta['subjects']}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
