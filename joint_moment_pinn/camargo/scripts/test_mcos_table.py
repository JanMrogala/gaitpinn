#!/usr/bin/env python3
"""Validation and benchmark of mcos_table on the Camargo et al. 2021 dataset.

Run from this scripts directory, always in isolated mode, e.g.

    python3 -I test_mcos_table.py                          # SubjectInfo + AB06
    python3 -I test_mcos_table.py --subjects AB06 AB15 --json OUT.json
    <venv>/bin/python -I test_mcos_table.py --crosscheck   # also compare with mat-io

Checks:
  1. meta/SubjectInfo.mat: 22 subjects, expected IDs, columns, dtypes and units.
  2. Inventory per subject: number of files per mode and sensor.
  3. One sample trial per mode and sensor of the first subject (first file in
     sort order): columns, dtypes, rows, sample rate from Header, non-numeric
     columns, load time, and the scipy.io.loadmat time as a baseline.
  4. Every file of every subject: loads with no exception or warning, exactly
     one table with a Header column, column layouts per sensor, label
     vocabularies, metadata variables, timing.
  5. --crosscheck (needs mat-io, i.e. the venv interpreter): mat-io's
     load_from_mat must give the same tables and metadata values for every file.
The exit status is 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # -I drops the script directory from sys.path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402

import mcos_table  # noqa: E402

RAW = os.path.normpath(os.path.join(HERE, "..", "..", "camargo_raw"))
DEFAULT_INFO = os.path.join(RAW, "meta", "SubjectInfo.mat")
DEFAULT_EXTRACT = os.path.join(RAW, "extract")
MODES = ("treadmill", "levelground", "ramp", "stair")
SENSORS = ("conditions", "emg", "fp", "gcLeft", "gcRight", "gon", "id", "ik", "imu", "jp", "markers")
EXPECTED_SUBJECTS = ["AB%02d" % i for i in range(6, 22)] + ["AB23", "AB24", "AB25", "AB27", "AB28", "AB30"]
FULL_LIST = {"conditions", "fp", "ik", "id", "gcLeft", "gcRight", "jp", "imu", "gon"}

FAILURES: list[dict] = []


def fail(where: str, msg: str) -> None:
    FAILURES.append({"where": where, "error": msg})
    print(f"FAIL {where}: {msg}")


# --------------------------------------------------------------------------
def check_subject_info(path: str) -> dict:
    print(f"\n### 1. SubjectInfo: {path}")
    t0 = time.perf_counter()
    tables = mcos_table.load_mat_tables(path)
    dt = time.perf_counter() - t0
    if list(tables) != ["data"]:
        fail("SubjectInfo", f"expected one table 'data', got {list(tables)}")
        return {}
    df = tables["data"]
    print(mcos_table.describe(df, rows=len(df)))
    expect_cols = ["Subject", "Age", "Gender", "Height", "Weight"]
    if list(df.columns) != expect_cols:
        fail("SubjectInfo", f"columns {list(df.columns)} != {expect_cols}")
    if df.shape[0] != 22:
        fail("SubjectInfo", f"{df.shape[0]} rows, expected 22")
    if df["Subject"].tolist() != EXPECTED_SUBJECTS:
        fail("SubjectInfo", f"subjects {df['Subject'].tolist()}")
    want = {"Subject": "object", "Age": "float64", "Gender": "object", "Height": "float64", "Weight": "float64"}
    got = {c: str(df[c].dtype) for c in df.columns}
    if got != want:
        fail("SubjectInfo", f"dtypes {got}")
    if not all(type(x) is str for x in df["Subject"]) or set(df["Gender"]) != {"M", "F"}:
        fail("SubjectInfo", "string columns do not hold plain str / Gender not M/F")
    print(f"load time {dt * 1e3:.1f} ms")
    return {"columns": list(df.columns), "dtypes": got, "rows": int(df.shape[0]),
            "units": df.attrs.get("VariableUnits"), "head": df.head(5).to_dict("records")}


# --------------------------------------------------------------------------
def find_files(subject_dir: str) -> dict[tuple[str, str], list[str]]:
    """{(mode, sensor): [paths]} below <subject_dir>[/<subject>]/<date>/<mode>/<sensor>."""
    out: dict[tuple[str, str], list[str]] = defaultdict(list)
    for root, dirs, files in os.walk(subject_dir):
        dirs.sort()
        parts = os.path.relpath(root, subject_dir).split(os.sep)
        if len(parts) >= 2 and parts[-2] in MODES:
            for f in sorted(files):
                if f.endswith(".mat"):
                    out[(parts[-2], parts[-1])].append(os.path.join(root, f))
    return dict(out)


def header_rate(df: pd.DataFrame) -> dict:
    if "Header" not in df.columns or len(df) < 2:
        return {}
    h = df["Header"].to_numpy(dtype=float)
    d = np.diff(h)
    med = float(np.median(d))
    return {"fs_hz": round(1.0 / med, 3) if med > 0 else None,
            "dt_rel_dev_max": float(np.max(np.abs(d - med)) / med) if med > 0 else None,
            "monotonic": bool(np.all(d > 0)), "t0": float(h[0]), "t1": float(h[-1])}


def summarize_table(df: pd.DataFrame) -> dict:
    nonnum = {}
    for c in df.columns:
        if df[c].dtype.kind not in "biufc":
            vals = df[c].astype(object)
            nonnum[c] = {"dtype": str(df[c].dtype),
                         "types": sorted({type(x).__name__ for x in vals}),
                         "counts": {str(k): int(v) for k, v in vals.value_counts(dropna=False).items()}}
    num = df.select_dtypes(include=[np.number])
    nan = num.isna().sum()
    return {"rows": int(df.shape[0]), "columns": [str(c) for c in df.columns],
            "dtypes": [str(t) for t in df.dtypes], "nonnumeric": nonnum,
            "nan_columns": {str(k): int(v) for k, v in nan[nan > 0].items()},
            "units": {k: v for k, v in (df.attrs.get("VariableUnits") or {}).items() if v},
            **header_rate(df)}


def load_one(path: str) -> tuple[dict, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning counts as a failure
        t0 = time.perf_counter()
        d = mcos_table.load_mat(path)
        dt = time.perf_counter() - t0
    return d, dt


def as_jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [as_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist() if v.size <= 20 else f"ndarray{v.shape}"
    if isinstance(v, np.generic):
        return v.item()
    return repr(v)


# --------------------------------------------------------------------------
def sample_trials(files: dict[tuple[str, str], list[str]], subject: str) -> dict:
    print(f"\n### 3. {subject}: one sample trial per mode and sensor")
    out = {}
    for mode in MODES:
        for sensor in SENSORS:
            paths = files.get((mode, sensor), [])
            if not paths:
                fail(f"{subject}/{mode}/{sensor}", "no files")
                continue
            path = paths[0]
            scipy.io.loadmat(path)  # warm the page cache so both timings are warm
            t0 = time.perf_counter()
            scipy.io.loadmat(path)
            t_scipy = time.perf_counter() - t0
            try:
                d, dt = load_one(path)
            except Exception as exc:  # noqa: BLE001
                fail(path, f"{type(exc).__name__}: {exc}")
                continue
            tables = {k: v for k, v in d.items() if isinstance(v, pd.DataFrame)}
            for name, df in tables.items():
                s = summarize_table(df)
                cols = s["columns"]
                shown = cols if sensor in FULL_LIST else cols[:7] + ["..."] + cols[-3:]
                print(f"\n[{mode}/{sensor}] {os.path.basename(path)} table '{name}': {s['rows']} rows x "
                      f"{len(cols)} cols, fs={s.get('fs_hz')} Hz, dtypes={sorted(set(s['dtypes']))}, "
                      f"load {dt * 1e3:.0f} ms (scipy.loadmat {t_scipy * 1e3:.0f} ms)")
                print(f"  columns: {shown}")
                for c, info in s["nonnumeric"].items():
                    print(f"  non-numeric {c!r} ({info['dtype']}, {info['types']}): {info['counts']}")
                if s["units"]:
                    print(f"  units: {s['units']}")
                if s["nan_columns"]:
                    print(f"  NaN counts: {dict(list(s['nan_columns'].items())[:8])}")
                others = {k: as_jsonable(v) for k, v in d.items() if k not in tables}
                if others:
                    print(f"  other variables: {others}")
                out[f"{mode}/{sensor}"] = {"file": path, "table": name, "load_s": dt,
                                          "scipy_loadmat_s": t_scipy, **s, "other_vars": others}
    return out


def sweep(files: dict[tuple[str, str], list[str]], subject: str) -> dict:
    n = sum(map(len, files.values()))
    print(f"\n### 4. {subject}: full sweep over {n} files")
    per_file = []
    n_fail0 = len(FAILURES)
    t_all = time.perf_counter()
    for (mode, sensor), paths in sorted(files.items()):
        for path in paths:
            rec = {"mode": mode, "sensor": sensor, "file": os.path.basename(path),
                   "path": path, "size_mb": os.path.getsize(path) / 1e6}
            try:
                d, dt = load_one(path)
            except Exception as exc:  # noqa: BLE001 - recorded as a failure
                tb = " | ".join(traceback.format_exc().strip().splitlines()[-3:])
                fail(path, f"{type(exc).__name__}: {exc} [{tb}]")
                continue
            rec["load_s"] = dt
            tables = {k: v for k, v in d.items() if isinstance(v, pd.DataFrame)}
            rec["table_vars"] = list(tables)
            rec["other_vars"] = {k: as_jsonable(v) for k, v in d.items() if k not in tables}
            if len(tables) != 1:
                fail(path, f"expected exactly one table, got {list(tables)}")
            for name, df in tables.items():
                rec["table"] = summarize_table(df)
                if df.shape[0] == 0:
                    fail(path, f"table {name!r} is empty")
                if "Header" not in df.columns:
                    fail(path, f"table {name!r} has no Header column")
            per_file.append(rec)
    wall = time.perf_counter() - t_all
    loads = np.array([r["load_s"] for r in per_file]) if per_file else np.zeros(1)
    mb = sum(r["size_mb"] for r in per_file)
    timing = {"n_files": n, "n_loaded": len(per_file), "n_failed": len(FAILURES) - n_fail0,
              "mb_total": mb, "load_s_total": float(loads.sum()), "load_s_mean": float(loads.mean()),
              "load_s_median": float(np.median(loads)), "load_s_max": float(loads.max()),
              "sweep_wall_s": wall}
    print(f"{subject}: loaded {len(per_file)}/{n} files ({mb:.0f} MB), failures {timing['n_failed']}; "
          f"sum of load times {timing['load_s_total']:.1f} s, mean {timing['load_s_mean'] * 1e3:.1f} ms, "
          f"median {timing['load_s_median'] * 1e3:.1f} ms, max {timing['load_s_max'] * 1e3:.0f} ms per file; "
          f"sweep wall time incl. checks {wall:.1f} s")
    return {"files": per_file, "timing": timing}


def aggregate(per_file: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in per_file:
        groups[(r["mode"], r["sensor"])].append(r)
    agg = {}
    for (mode, sensor), recs in sorted(groups.items()):
        tabs = [r["table"] for r in recs if "table" in r]
        layouts = Counter(tuple(t["columns"]) for t in tabs)
        vocab_rows: Counter = Counter()
        vocab_files: Counter = Counter()
        for t in tabs:
            for col, info in t["nonnumeric"].items():
                for k, v in info["counts"].items():
                    vocab_rows[f"{col}={k}"] += v
                    vocab_files[f"{col}={k}"] += 1
        meta_vals: dict[str, Counter] = defaultdict(Counter)
        for r in recs:
            for k, v in r.get("other_vars", {}).items():
                if k not in ("file", "trialStarts", "trialEnds"):
                    meta_vals[k][json.dumps(v)] += 1
        loads = np.array([r["load_s"] for r in recs])
        rows = np.array([t["rows"] for t in tabs])
        agg[f"{mode}/{sensor}"] = {
            "n_files": len(recs),
            "table_vars": sorted({v for r in recs for v in r["table_vars"]}),
            "n_layouts": len(layouts),
            "layouts": [{"n": n, "ncols": len(cols), "columns": list(cols)} for cols, n in layouts.most_common()],
            "dtypes": sorted({d for t in tabs for d in t["dtypes"]}),
            "rows_min_med_max": [int(rows.min()), int(np.median(rows)), int(rows.max())] if len(rows) else None,
            "fs_hz": sorted({t.get("fs_hz") for t in tabs}, key=str),
            "dt_rel_dev_max": max((t.get("dt_rel_dev_max") or 0) for t in tabs) if tabs else None,
            "all_monotonic": all(t.get("monotonic", False) for t in tabs),
            "files_with_nan": sum(1 for t in tabs if t["nan_columns"]),
            "nan_columns": sorted({c for t in tabs for c in t["nan_columns"]}),
            "units": sorted({f"{k}={v}" for t in tabs for k, v in t["units"].items()}),
            "vocab_rows": dict(vocab_rows.most_common()),
            "vocab_files": dict(vocab_files.most_common()),
            "meta_values": {k: dict(c.most_common()) for k, c in meta_vals.items()},
            "load_s_mean": float(loads.mean()), "load_s_median": float(np.median(loads)),
            "load_s_max": float(loads.max()), "load_s_total": float(loads.sum()),
            "mb_total": float(sum(r["size_mb"] for r in recs)),
        }
    return agg


def print_aggregate(agg: dict, subject: str) -> None:
    print(f"\n### 4b. {subject}: per mode/sensor summary over all files")
    for key, a in agg.items():
        print(f"{key:<24} files={a['n_files']:<3} layouts={a['n_layouts']} rows(min/med/max)={a['rows_min_med_max']} "
              f"fs={a['fs_hz']} max|dt-dt_med|/dt_med={a['dt_rel_dev_max']:.2g} monotonic={a['all_monotonic']} "
              f"dtypes={a['dtypes']} files_with_NaN={a['files_with_nan']} "
              f"load mean/med/max={a['load_s_mean'] * 1e3:.0f}/{a['load_s_median'] * 1e3:.0f}/"
              f"{a['load_s_max'] * 1e3:.0f} ms")
        if a["n_layouts"] > 1:
            base = a["layouts"][0]
            for lay in a["layouts"][1:]:
                add = sorted(set(lay["columns"]) - set(base["columns"]))
                rem = sorted(set(base["columns"]) - set(lay["columns"]))
                if not add and not rem:
                    print(f"    variant n={lay['n']}: same {lay['ncols']} columns, different order")
                else:
                    print(f"    variant n={lay['n']} ({lay['ncols']} cols): +{add} -{rem}")
        if a["vocab_rows"]:
            print("    vocab (rows / files): " + ", ".join(
                f"{k.split('=', 1)[1]} {v}/{a['vocab_files'][k]}" for k, v in a["vocab_rows"].items()))
        for k, v in a["meta_values"].items():
            print(f"    meta {k}: {v}")
        if a["nan_columns"]:
            nc = a["nan_columns"]
            print(f"    NaN in {len(nc)} columns: {nc[:10]}{' ...' if len(nc) > 10 else ''}")


# --------------------------------------------------------------------------
def _norm_matio_value(v):
    """mat-io cell entries -> python str where they are char arrays."""
    if isinstance(v, np.ndarray) and v.dtype.kind in "US":
        return mcos_table._as_text(v)
    return v


def crosscheck(paths: list[str]) -> dict:
    try:
        import matio  # mat-io, only in the venv
    except ImportError:
        print("\n### 5. crosscheck skipped: mat-io not importable with this interpreter")
        return {"skipped": True}
    print(f"\n### 5. crosscheck of {len(paths)} files against mat-io ({os.path.dirname(matio.__file__)})")
    n_ok, t_ours, t_theirs, mismatches = 0, 0.0, 0.0, []
    for path in paths:
        try:
            t0 = time.perf_counter()
            ours = mcos_table.load_mat(path, simplify=False)
            t1 = time.perf_counter()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                theirs = matio.load_from_mat(path)
            t2 = time.perf_counter()
            t_ours += t1 - t0
            t_theirs += t2 - t1
            problems = [f"mat-io warning: {x.message}" for x in w]
            theirs = {k: v for k, v in theirs.items() if not k.startswith("__")}
            if sorted(ours) != sorted(theirs):
                problems.append(f"variables {sorted(ours)} vs {sorted(theirs)}")
            for k in ours:
                a, b = ours[k], theirs.get(k)
                if isinstance(a, pd.DataFrame):
                    if not isinstance(b, pd.DataFrame):
                        problems.append(f"{k}: mat-io gave {type(b).__name__}")
                        continue
                    if list(a.columns) != list(b.columns) or a.shape != b.shape:
                        problems.append(f"{k}: columns/shape differ {a.shape} vs {b.shape}")
                        continue
                    for c in a.columns:
                        x, y = a[c].to_numpy(), b[c].to_numpy()
                        if a[c].dtype.kind in "biufc":
                            if x.dtype != y.dtype or not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
                                problems.append(f"{k}.{c}: numeric values/dtype differ ({x.dtype} vs {y.dtype})")
                        elif [str(v) for v in x] != [str(_norm_matio_value(v)) for v in y]:
                            problems.append(f"{k}.{c}: string values differ")
                else:
                    sa, sb = mcos_table._simplify(a), mcos_table._simplify(b)
                    if json.dumps(as_jsonable(sa)) != json.dumps(as_jsonable(sb)):
                        problems.append(f"{k}: {sa!r:.60} vs {sb!r:.60}")
            if problems:
                mismatches.append({"path": path, "problems": problems})
                print(f"MISMATCH {path}: {problems[:3]}")
            else:
                n_ok += 1
        except Exception as exc:  # noqa: BLE001
            mismatches.append({"path": path, "problems": [f"{type(exc).__name__}: {exc}"]})
            print(f"MISMATCH {path}: {type(exc).__name__}: {exc}")
    for mm in mismatches:
        fail(mm["path"], "crosscheck: " + "; ".join(mm["problems"][:3]))
    print(f"identical results for {n_ok}/{len(paths)} files; summed load time ours {t_ours:.1f} s, "
          f"mat-io {t_theirs:.1f} s")
    return {"n_files": len(paths), "n_identical": n_ok, "ours_s": t_ours, "matio_s": t_theirs,
            "mismatches": mismatches}


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject-info", default=DEFAULT_INFO)
    ap.add_argument("--extract-dir", default=DEFAULT_EXTRACT, help="folder holding the <subject> folders")
    ap.add_argument("--subjects", nargs="+", default=["AB06"])
    ap.add_argument("--json", help="write a JSON summary here")
    ap.add_argument("--crosscheck", action="store_true", help="compare every file with mat-io")
    ap.add_argument("--no-sweep", action="store_true", help="skip the full sweeps")
    args = ap.parse_args()

    print(f"python {sys.version.split()[0]} numpy {np.__version__} scipy {scipy.__version__} "
          f"pandas {pd.__version__} ({sys.executable})")
    result: dict = {"subject_info": check_subject_info(args.subject_info), "subjects": {}}
    all_paths = [args.subject_info]
    for i, subj in enumerate(args.subjects):
        sdir = os.path.join(args.extract_dir, subj)
        files = find_files(sdir)
        all_paths += [p for k in sorted(files) for p in files[k]]
        print(f"\n### 2. {subj}: inventory of {sdir}")
        counts = {m: {s: len(files.get((m, s), [])) for s in SENSORS} for m in MODES}
        print(f"{'mode':<12}" + "".join(f"{s:>11}" for s in SENSORS) + f"{'total':>8}")
        for m in MODES:
            print(f"{m:<12}" + "".join(f"{counts[m][s]:>11}" for s in SENSORS) + f"{sum(counts[m].values()):>8}")
        extra = sorted(set(files) - {(m, s) for m in MODES for s in SENSORS})
        if extra:
            print(f"unexpected mode/sensor folders: {extra}")
        res = {"counts": counts, "n_files": sum(len(v) for v in files.values())}
        if not files:
            fail(subj, f"no .mat files below {sdir}")
        if i == 0 and files:
            res["samples"] = sample_trials(files, subj)
        if not args.no_sweep and files:
            sw = sweep(files, subj)
            res["timing"] = sw["timing"]
            res["aggregate"] = aggregate(sw["files"])
            print_aggregate(res["aggregate"], subj)
        result["subjects"][subj] = res
    if args.crosscheck:
        result["crosscheck"] = crosscheck(all_paths)

    result["failures"] = FAILURES
    print(f"\n### failures: {len(FAILURES)}")
    for f in FAILURES[:50]:
        print(f"  {f['where']}: {f['error']}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=1, default=as_jsonable)
        print(f"JSON summary written to {args.json}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
