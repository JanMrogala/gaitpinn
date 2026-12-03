#!/usr/bin/env python3
"""Convert all trials of one Camargo subject to npz (convert_trial.py) and write index.csv.

    python -I convert_subject.py ABxx [--workers N] [--modes MODE ...] [--overwrite] [--no-compress]

Output: camargo_data/npz/<ABxx>/<mode>/<trial>.npz, camargo_data/npz/<ABxx>/index.csv (one row
per trial seen in any sensor directory of the processed modes, plus the rows of other modes
kept from an earlier index) and camargo_data/npz/<ABxx>/convert.log (appended; per-trial lines
and tracebacks).

Trials are the union of the file stems in all sensor directories of a mode.  A trial without
any of ik, id, fp, markers, conditions gets status 'missing' (reason lists what is missing) and
is skipped.  An existing npz is kept (status 'exists'; its row is taken from the previous index
or recomputed from the file) unless --overwrite.  Per-trial exceptions are caught and logged
(status 'error', reason = exception) and the run continues.  Each worker process loads the
OpenSim model once.  Jobs run largest ik file first for load balance.

index.csv columns: subject, mode, trial, status (ok | exists | missing | error), reason, n,
n_valid, n_valid_stance, frac_valid, incline_deg, stair_in, leading_leg, labels (labels present,
';'-separated), n_known, n_mixed, n_on_plate_r, n_tolerated (A2.1 gap frames counted as known),
n_unbalanced (frames made unknown by the vertical force-balance check, proposed A4 part (i)),
n_partial (frames of whole right plate contacts made unknown by proposed A4 part (ii); both empty
for rows recomputed from an existing npz), n_valid_id_nan (valid frames whose released id
of a target joint is NaN), assign_bug (1: a contact lies on a plate that the authors'
per-trial rule gave to the other foot; PRE_SPEC A2.3 known-bug trial), warnings, file (relative
to camargo_data/npz), bytes, sec_load, sec_physics, sec_wrench, sec_save, seconds (worker time).
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import glob  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from multiprocessing import get_context  # noqa: E402

import numpy as np  # noqa: E402

import camargo_io as C  # noqa: E402
import convert_trial as CT  # noqa: E402

INDEX_COLS = ["subject", "mode", "trial", "status", "reason", "n", "n_valid", "n_valid_stance",
              "frac_valid", "incline_deg", "stair_in", "leading_leg", "labels", "n_known",
              "n_mixed", "n_on_plate_r", "n_tolerated", "n_unbalanced", "n_partial", "n_valid_id_nan",
              "assign_bug", "warnings", "file", "bytes", "sec_load", "sec_physics", "sec_wrench",
              "sec_save", "seconds"]
INT_COLS = ("n", "n_valid", "n_valid_stance", "n_known", "n_mixed", "n_on_plate_r",
            "n_tolerated", "n_unbalanced", "n_partial", "n_valid_id_nan", "bytes")


# --------------------------------------------------------------------------------------------
def discover(ab, mode):
    """[(stem, missing required sensors, ik file size)] over all sensor directories of a mode;
    None if the mode directory does not exist."""
    md = C.mode_dir(ab, mode)
    if not os.path.isdir(md):
        return None
    have = {}
    for s in sorted(os.listdir(md)):
        sd = os.path.join(md, s)
        if not os.path.isdir(sd):
            continue
        for f in os.listdir(sd):
            if f.endswith(".mat"):
                have.setdefault(f[:-4], set()).add(s)
    out = []
    for stem in sorted(have):
        missing = [s for s in C.REQUIRED_SENSORS if s not in have[stem]]
        ik = os.path.join(md, "ik", stem + ".mat")
        out.append((stem, missing, os.path.getsize(ik) if os.path.exists(ik) else 0))
    return out


def read_index(path):
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            rows[(r["mode"], r["trial"])] = dict(r)
    return rows


def write_index(path, rows):
    order = {m: i for i, m in enumerate(C.MODES)}
    keys = sorted(rows, key=lambda k: (order.get(k[0], 99), k[0], k[1]))
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLS, extrasaction="ignore")
        w.writeheader()
        for k in keys:
            w.writerow({c: rows[k].get(c, "") for c in INDEX_COLS})
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------------
_W = {}


def _init(ab, info, compress):
    _W.update(ab=ab, info=info, compress=compress, pm=None, err=None)
    try:
        from physics_layer import PhysicsModel
        _W["pm"] = PhysicsModel(C.model_path(ab))
    except Exception as exc:  # reported for every job of this worker
        _W["err"] = f"model load failed: {type(exc).__name__}: {exc}"


def _work(job):
    mode, stem = job
    ab = _W["ab"]
    tic = time.perf_counter()
    tb = ""
    try:
        if _W["pm"] is None:
            raise RuntimeError(_W["err"])
        row = CT.convert_trial(_W["pm"], ab, mode, stem, info=_W["info"], compress=_W["compress"])
    except Exception as exc:
        row = dict(subject=ab, mode=mode, trial=stem, status="error",
                   reason=f"{type(exc).__name__}: {exc}"[:500].replace("\n", " "))
        tb = traceback.format_exc()
    row["wall"] = time.perf_counter() - tic
    return row, tb


# --------------------------------------------------------------------------------------------
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def summarise(rows, modes, say):
    say("mode         trials ok/exists/missing/error   frames    valid  frac_valid(mean over trials)"
        "  pooled  stance|valid  assign_bug  MB  unbalanced_frames  partial_frames")
    for m in modes:
        rr = [r for r in rows.values() if r["mode"] == m]
        if not rr:
            continue
        st = {s: sum(1 for r in rr if r["status"] == s) for s in ("ok", "exists", "missing", "error")}
        good = [r for r in rr if r["status"] in ("ok", "exists")]
        n = sum(int(_num(r["n"])) for r in good)
        v = sum(int(_num(r["n_valid"])) for r in good)
        vs = sum(int(_num(r["n_valid_stance"])) for r in good)
        fm = np.mean([_num(r["n_valid"]) / _num(r["n"]) for r in good]) if good else np.nan
        nb = sum(1 for r in good if str(r.get("assign_bug")) == "1")
        mb = sum(_num(r.get("bytes")) for r in good if np.isfinite(_num(r.get("bytes")))) / 1e6
        ub = [_num(r.get("n_unbalanced")) for r in good]
        ubs = f"{int(np.nansum(ub))}" + ("" if np.isfinite(ub).all() else " (some rows unknown)")
        pa = [_num(r.get("n_partial")) for r in good]
        ubs += f"  {int(np.nansum(pa))}" + ("" if np.isfinite(pa).all() else " (some rows unknown)")
        say(f"{m:12s} {len(rr):4d}  {st['ok']:3d}/{st['exists']:3d}/{st['missing']:3d}/{st['error']:3d}"
            f"            {n:8d} {v:8d}  {fm:.3f}                         {v / max(n, 1):.3f}   "
            f"{vs / max(v, 1):.3f}         {nb:3d}      {mb:.1f}  {ubs}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert all trials of one Camargo subject to npz")
    ap.add_argument("subject", choices=C.SUBJECTS)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--modes", nargs="+", default=list(C.MODES), choices=C.MODES)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-compress", action="store_true")
    a = ap.parse_args(argv)
    ab = a.subject
    root = os.path.join(CT.OUT_ROOT, ab)
    os.makedirs(root, exist_ok=True)
    for f in glob.glob(os.path.join(root, "*", "*.npz.tmp*")):  # left by a killed run
        os.remove(f)
    logf = open(os.path.join(root, "convert.log"), "a")

    def say(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    say(f"=== {datetime.datetime.now().isoformat(timespec='seconds')} convert_subject {ab} "
        f"modes={a.modes} workers={a.workers} overwrite={a.overwrite} compress={not a.no_compress}")
    si = C.subject_info().loc[ab]
    info = (float(si["mass_kg"]), float(si["height_m"]))
    index_path = os.path.join(root, "index.csv")
    old = read_index(index_path)
    rows, jobs = {}, []
    for mode in a.modes:
        disc = discover(ab, mode)
        if disc is None:
            say(f"{mode}: no directory {C.mode_dir(ab, mode)}")
            continue
        for stem, missing, size in disc:
            key = (mode, stem)
            if missing:
                rows[key] = dict(subject=ab, mode=mode, trial=stem, status="missing",
                                 reason="missing " + ",".join(missing))
                continue
            p = CT.npz_path(ab, mode, stem)
            if os.path.exists(p) and not a.overwrite:
                o = old.get(key)
                if o and o.get("status") in ("ok", "exists"):
                    rows[key] = dict(o, status="exists")
                    continue
                try:
                    rows[key] = dict(CT.row_from_npz(p), file=os.path.relpath(p, CT.OUT_ROOT),
                                     warnings="row recomputed from the existing npz")
                    continue
                except Exception as exc:  # unreadable file: convert again
                    say(f"{mode} {stem}: existing npz unreadable ({exc!r}); converting again")
            jobs.append((size, mode, stem))
    jobs.sort(key=lambda j: -j[0])
    jobs = [(m, s) for _, m, s in jobs]
    n_ex = sum(1 for r in rows.values() if r["status"] == "exists")
    n_mi = sum(1 for r in rows.values() if r["status"] == "missing")
    say(f"{ab}: {len(jobs)} trials to convert, {n_ex} already converted, {n_mi} with missing files")
    for r in rows.values():
        if r["status"] == "missing":
            say(f"  missing: {r['mode']} {r['trial']}: {r['reason']}")
    t_pool = time.time()
    if jobs:
        ctx = get_context("fork")
        with ctx.Pool(max(1, min(a.workers, len(jobs))), initializer=_init,
                      initargs=(ab, info, not a.no_compress)) as pool:
            for k, (row, tb) in enumerate(pool.imap_unordered(_work, jobs, chunksize=1), 1):
                rows[(row["mode"], row["trial"])] = row
                if row["status"] == "ok":
                    say(f"[{k}/{len(jobs)}] {row['mode']} {row['trial']}: n {row['n']}, valid "
                        f"{row['frac_valid']:.3f}, {row['seconds']:.2f} s"
                        + (f"; warnings: {row['warnings']}" if row["warnings"] else ""))
                else:
                    say(f"[{k}/{len(jobs)}] {row['mode']} {row['trial']}: ERROR {row['reason']}")
                    logf.write(tb)
                    logf.flush()
    t_end = time.time()
    for key, r in old.items():  # keep rows of modes not processed in this run
        if key not in rows and key[0] not in a.modes:
            rows[key] = r
    write_index(index_path, rows)
    summarise(rows, list(C.MODES), say)
    conv = [r for r in rows.values() if r["status"] == "ok" and r["mode"] in a.modes]
    if conv:
        sec = {m: [float(r["seconds"]) for r in conv if r["mode"] == m] for m in a.modes}
        say("worker seconds per converted trial: " + ", ".join(
            f"{m} {np.mean(v):.2f} (n {len(v)})" for m, v in sec.items() if v))
    n_err = sum(1 for r in rows.values() if r["status"] == "error")
    say(f"{ab}: wall {t_end - t_start:.1f} s (pool {t_end - t_pool:.1f} s) for {len(jobs)} converted "
        f"trials ({(t_end - t_start) / max(len(jobs), 1):.2f} s per trial), {n_err} errors; "
        f"index {index_path}")
    logf.close()
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
