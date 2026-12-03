#!/usr/bin/env python3
"""Independent check of the kinematic pre-processing and of the full-trial closure against
OpenSim 4.5.2's own InverseDynamicsTool (rewritten 2026-10-20 by an independent verifier; the
previous version of this file is kept in the verifier's scratch directory).

    python -I verify_physics_idtool.py [--subject AB06] [--trials MODE:STEM | SUBJ:MODE:STEM ...]
                                       [--out DIR] [--jobs 3] [--speed-frames 3000]
                                       [--speed-repeats 5] [--osim-src DIR] [--no-models]
                                       [--no-cap-scan] [--speed-only]

Default trials (AB06): ramp_2_r_03_01, stair_1_r_01_01 (else the first stair trial), treadmill_01_01.
Raw .mat files are only read, decoded by SCR/mcos_table.py in an isolated (-I) subprocess of the
base anaconda Python (scipy < 1.17); everything this script writes goes to --out.  Exit status 0
when no blocker or major finding remains, 1 otherwise.

Per trial (one spawned worker per trial; nothing is taken from the npz files except in (5))
 (1) Unloaded ID.  The ik table is written as a .mot (%.17g, degrees, inDegrees=yes) and the
     InverseDynamicsTool is run programmatically (Python API, no setup XML): lowpass 6 Hz,
     forces_to_exclude Muscles, no external loads, time range = first/last ik time + dt/4
     (findIndex picks the last storage time <= the bound, so +dt/4 selects exactly one output
     frame per ik frame whatever the tool's resample does to the grid), IO precision 16.
     Module: PhysicsModel.kinematics_from_ik(ik, 6) + tau0_B.  Tool frames are matched to ik
     frames by time.  For hip_flexion_r, knee_angle_r, ankle_angle_r, pelvis_ty, pelvis_tx (and
     the worst of all 23): RMS(diff)/RMS(tool) and max|diff|, full trial and without 0.5 s at
     each end; RMS(diff) and normalised cross-correlation for integer lags -3..3 and a
     least-squares sub-sample delay.
 (1b) Kinematics.  OpenSim's compiled chain of InverseDynamicsTool::run (Storage.pad(size/2),
     Storage.lowpassIIR(6), SimbodyEngine.convertDegreesToRadians, GCVSplineSet(5)) evaluated at
     the ik times (vs module q, qd, qdd) and at the tool's own times (fed to tau0_B: isolates
     the dynamics from the kinematics).  Components: pad (module vs compiled), filter (module
     on the original grid vs compiled, which resamples), spline (scipy natural quintic
     interpolant vs compiled GCVSplineSet(5) on the same filtered samples).
 (2) Loaded ID with ONLY the contacts grf_wrench assigns to the right foot (plate_contacts and
     right_wrench called exactly as convert_trial.py calls them).  Per plate with a right
     contact one ExternalForce on calcn_r, force and point in ground, no torque (as
     createExternalLoads.m / id_repro.py); data = the raw fp force and COP at 1000 Hz inside the
     right contacts of that plate (fp samples from the first to the last ik frame of the
     contact), 0 elsewhere (L1000), and the same on the ik frames only (L200).  Tool vs
     tau0 + B @ w_raw (modules) for the three targets and pelvis_ty: all frames, inner frames,
     right plate-contact frames, plus (tool loaded - tool unloaded) vs B @ w_raw.  The load the
     tool applies (GCVSpline(3), error variance 0, of each data column = ExternalForce.cpp) at
     the tool times vs the samples.  w_raw vs an independent recomputation from the raw fp
     samples; the right contacts vs an independent re-detection (A1 item 3 rule).
 (2b) Tool with the module's filtered wrench w_filt (force at p_ref, torque, ground, 200 Hz) vs
     tau0 + B @ w_filt on known frames; w_filt vs OpenSim's compiled Storage.pad + lowpassIIR
     applied to each known segment (exactly uniform 1/256 s grid with the cutoff scaled to
     keep fc*T, so no resample).
 (2c) Tool with right contacts on calcn_r and left contacts on calcn_l: right-leg rows must
     equal the right-only run (PRE_SPEC: left-foot loads do not enter them).
 (5) The converted npz (camargo_data/npz/<subj>/<mode>/<stem>.npz), if present: t, q/qd/qdd,
     tau0, B, w_raw, tau_target, known, valid vs this run and vs the tool.
Main process
 (0) Inventory of all 22 scaled models (forces, constraints, controllers, contact geometry,
     locked/prescribed coordinates, coordinate list, gravity).
 (3) The opensim-core 4.5.2 / Simbody 3.8 source statements the module relies on, located by
     file:line in --osim-src (fetched from GitHub tags 4.5.2 and Simbody-3.8).
 (4) PhysicsModel.tau0_B speed (us/frame) on the first --speed-frames frames of the ramp trial
     and on the whole trial, after the workers have finished.
 (cap) Every ik table of the dataset (3147): frame count vs the tool's MAX_RESAMPLE_SIZE = 100000
     (the module does not reproduce that cap), and tables kinematics_from_ik would refuse
     (non-uniform Header, non-finite values).
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCR = os.path.dirname(os.path.abspath(__file__))
RAW = "/path/to/pinn_feasibility/camargo_raw/extract"
NPZ_ROOT = "/path/to/pinn_feasibility/camargo_data/npz"
MAT_PY = os.environ.get("CAMARGO_MAT_PYTHON", "python3")
SCRATCH = ("/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/"
           "bd10f5e8-12ec-461b-bca9-3690b9a0c708/scratchpad/vpi4")
OUT_DEFAULT = os.path.join(SCRATCH, "out")
SRC_DEFAULT = os.path.join(SCRATCH, "src")
CUTOFF = 6.0
EDGE_S = 0.5
TARGETS = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
REPORT = TARGETS + ("pelvis_ty", "pelvis_tx")
RIGHT_LEG = ("hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r",
             "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r")
REL_BLOCKER = 1e-2   # task: > 1 % of the signal RMS on a target joint
REL_MAJOR = 1e-3     # 0.1 - 1 %
F32_REL = 2e-6       # tolerance for float32 npz storage (relative to the signal RMS)


# ============================================================================================
# small helpers
# ============================================================================================
def rms(x):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x * x))) if x.size else float("nan")


def cmp(mine, ref, mask=None):
    """RMS(mine - ref) / RMS(ref), max|mine - ref| over finite (and masked) pairs."""
    mine = np.asarray(mine, dtype=float)
    ref = np.asarray(ref, dtype=float)
    ok = np.isfinite(mine) & np.isfinite(ref)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    d = mine[ok] - ref[ok]
    r = rms(ref[ok])
    return dict(n=int(ok.sum()), rms_ref=r, rms_diff=rms(d),
                rel=(rms(d) / r) if r > 0 else (0.0 if rms(d) == 0 else float("inf")),
                maxabs=float(np.max(np.abs(d))) if d.size else float("nan"))


def fmt(s):
    return (f"rel {s['rel']:.2e}  max|d| {s['maxabs']:.2e}  RMS(ref) {s['rms_ref']:10.4g}  "
            f"n {s['n']}")


def runs(mask):
    d = np.diff(np.concatenate([[0], np.asarray(mask, dtype=np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def match_times(t_ref, t_q, tol):
    """Index of the t_ref sample nearest to each t_q, and whether it lies within tol."""
    t_ref = np.asarray(t_ref, dtype=float)
    t_q = np.asarray(t_q, dtype=float)
    j = np.clip(np.searchsorted(t_ref, t_q), 1, t_ref.size - 1)
    j = np.where(np.abs(t_q - t_ref[j - 1]) <= np.abs(t_ref[j] - t_q), j - 1, j)
    return j, np.abs(t_ref[j] - t_q) <= tol


def lag_scan(mine, ref, kmax=3):
    """mine[i + k] vs ref[i] for k = -kmax..kmax (k > 0: mine is delayed by k frames).
    Returns best k by RMS(diff), best k by normalised cross-correlation, both curves, and the
    least-squares sub-sample delay of mine relative to ref (frames)."""
    mine = np.asarray(mine, dtype=float)
    ref = np.asarray(ref, dtype=float)
    n = ref.size
    rel, xc = {}, {}
    for k in range(-kmax, kmax + 1):
        a = mine[k:] if k >= 0 else mine[:n + k]
        b = ref[:n - k] if k >= 0 else ref[-k:]
        rel[k] = rms(a - b) / rms(b)
        am, bm = a - a.mean(), b - b.mean()
        den = np.sqrt(np.dot(am, am) * np.dot(bm, bm))
        xc[k] = float(np.dot(am, bm) / den) if den > 0 else float("nan")
    dref = np.gradient(ref)
    den = float(np.dot(dref, dref))
    delay = float(-np.dot(mine - ref, dref) / den) if den > 0 else float("nan")
    return dict(k_rms=min(rel, key=rel.get), k_xcorr=max(xc, key=xc.get), rel=rel, xcorr=xc,
                delay_frames=delay)


def subject_paths(ab):
    """(date directory, model path) of a subject; the date directory is found by listing."""
    sd = os.path.join(RAW, ab, ab)
    dates = sorted(d for d in os.listdir(sd)
                   if d != "osimxml" and os.path.isdir(os.path.join(sd, d)))
    if len(dates) != 1:
        raise RuntimeError(f"{sd}: expected one date directory, found {dates}")
    od = os.path.join(sd, "osimxml")
    models = sorted(f for f in os.listdir(od) if f.lower() == ab.lower() + ".osim")
    if len(models) != 1:
        raise RuntimeError(f"{od}: expected one {ab}.osim (any case), found {models}")
    return os.path.join(sd, dates[0]), os.path.join(od, models[0])


def default_trials(ab):
    date, _ = subject_paths(ab)
    stairs = sorted(f[:-4] for f in os.listdir(os.path.join(date, "stair", "ik"))
                    if f.endswith(".mat"))
    stair = "stair_1_r_01_01" if "stair_1_r_01_01" in stairs else stairs[0]
    return [(ab, "ramp", "ramp_2_r_03_01"), (ab, "stair", stair),
            (ab, "treadmill", "treadmill_01_01")]


# ============================================================================================
# decoding (mcos_table under the base anaconda Python, isolated) and OpenSim file IO
# ============================================================================================
_CHILD = r"""
import sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from mcos_table import load_mat_tables
out = {}
for arg in sys.argv[3:]:
    key, path = arg.split('=', 1)
    tabs = load_mat_tables(path)
    out[key + '||tables'] = np.array([str(k) for k in tabs], dtype=str)
    for name, df in tabs.items():
        cols = [str(c) for c in df.columns]
        out[key + '|' + name + '||columns'] = np.array(cols, dtype=str)
        for j, c in enumerate(cols):
            s = df[c]
            if s.dtype.kind in 'fiub':
                out[key + '|' + name + '|' + str(j)] = s.to_numpy(dtype=float)
            else:
                out[key + '|' + name + '|' + str(j)] = np.array(
                    ['' if x is None else str(x) for x in s.tolist()], dtype=str)
np.savez(sys.argv[2], **out)
"""


def decode(files, work):
    """{key: .mat path} -> {key: {table name: DataFrame}} (one subprocess for all files)."""
    tmp = os.path.join(work, f"decoded_{os.getpid()}.npz")
    cmd = [MAT_PY, "-I", "-c", _CHILD, SCR, tmp] + [f"{k}={v}" for k, v in files.items()]
    res = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"decoder failed: {res.stderr[-3000:]}")
    out = {}
    with np.load(tmp, allow_pickle=False) as z:
        for k in files:
            out[k] = {}
            for name in z[k + "||tables"]:
                name = str(name)
                cols = [str(c) for c in z[f"{k}|{name}||columns"]]
                out[k][name] = pd.DataFrame({c: z[f"{k}|{name}|{j}"] for j, c in enumerate(cols)},
                                            columns=cols)
    os.remove(tmp)
    return out


def only_table(d):
    if len(d) != 1:
        raise RuntimeError(f"expected one table, got {list(d)}")
    return next(iter(d.values()))


def write_mot(path, t, cols, data, in_degrees, name):
    data = np.asarray(data, dtype=float).reshape(len(t), -1)
    with open(path, "w") as f:
        f.write(f"{name}\nversion=1\nnRows={len(t)}\nnColumns={len(cols) + 1}\n"
                f"inDegrees={'yes' if in_degrees else 'no'}\nendheader\n")
        f.write("time\t" + "\t".join(cols) + "\n")
        np.savetxt(f, np.column_stack([np.asarray(t, dtype=float), data]), fmt="%.17g",
                   delimiter="\t")


def read_sto(path):
    with open(path) as f:
        lines = f.readlines()
    h = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "endheader")
    labels = lines[h + 1].strip().split("\t")
    A = np.loadtxt(lines[h + 2:], ndmin=2)
    return A[:, 0], labels[1:], A[:, 1:]


def write_extloads(xml_path, datafile, forces):
    """ExternalLoads XML as id_repro.py writes it.  forces: (name, body, force_id, point_id,
    torque_id or '')."""
    xf = []
    for name, body, fid, pid, tid in forces:
        xf.append(f"<ExternalForce name=\"{name}\"><applied_to_body>{body}</applied_to_body>"
                  f"<force_expressed_in_body>ground</force_expressed_in_body>"
                  f"<point_expressed_in_body>ground</point_expressed_in_body>"
                  f"<force_identifier>{fid}</force_identifier><point_identifier>{pid}"
                  f"</point_identifier><torque_identifier>{tid}</torque_identifier>"
                  f"<data_source_name>Unassigned</data_source_name></ExternalForce>")
    with open(xml_path, "w") as fh:
        fh.write("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<OpenSimDocument Version=\"40000\">"
                 "<ExternalLoads name=\"externalloads\"><objects>" + "\n".join(xf)
                 + f"</objects><groups/><datafile>{datafile}</datafile>"
                 "<external_loads_model_kinematics_file></external_loads_model_kinematics_file>"
                 "<lowpass_cutoff_frequency_for_load_kinematics>-1"
                 "</lowpass_cutoff_frequency_for_load_kinematics></ExternalLoads>"
                 "</OpenSimDocument>\n")


class FdToFile:
    """Send this process's C-level stdout/stderr to a file (OpenSim prints model info)."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.f = open(self.path, "a")
        self.s1, self.s2 = os.dup(1), os.dup(2)
        os.dup2(self.f.fileno(), 1)
        os.dup2(self.f.fileno(), 2)
        return self

    def __exit__(self, *exc):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.s1, 1)
        os.dup2(self.s2, 2)
        os.close(self.s1)
        os.close(self.s2)
        self.f.close()
        return False


def run_tool(work, tag, model_path, mot, t_first, t_last, dt, extloads=""):
    """InverseDynamicsTool through the Python API (no setup XML): Muscles excluded, 6 Hz."""
    import opensim as osim
    tool = osim.InverseDynamicsTool()
    tool.setName(tag)
    tool.setModelFileName(model_path)
    tool.setCoordinatesFileName(mot)
    tool.setLowpassCutoffFrequency(CUTOFF)
    ex = osim.ArrayStr()
    ex.append("Muscles")
    tool.setExcludedForces(ex)
    tool.setExternalLoadsFileName(extloads)
    tool.setStartTime(float(t_first + 0.25 * dt))
    tool.setEndTime(float(t_last + 0.25 * dt))
    tool.setResultsDir(work)
    tool.setOutputGenForceFileName(tag + "_id.sto")
    tic = time.perf_counter()
    with FdToFile(os.path.join(work, tag + "_tool.log")):
        ok = tool.run()
    sec = time.perf_counter() - tic
    if not ok:
        raise RuntimeError(f"InverseDynamicsTool {tag} returned False")
    tt, labels, A = read_sto(os.path.join(work, tag + "_id.sto"))
    return tt, labels, A, sec


def tool_matrix(labels, A, names):
    """Tool output (U / multibody-tree order, '<coord>_moment|_force') -> CoordinateSet order."""
    base = [re.sub(r"_(moment|force)$", "", lb) for lb in labels]
    if sorted(base) != sorted(names):
        raise RuntimeError(f"tool columns {base} do not match the model coordinates")
    return np.column_stack([A[:, base.index(nm)] for nm in names]), base


def osim_column(sto, label):
    """Whole data column by state index (the by-name overload starts at findIndex(0.0))."""
    import opensim as osim
    k = sto.getStateIndex(label)
    if k < 0:
        raise KeyError(label)
    a = osim.ArrayDouble()
    sto.getDataColumn(k, a)
    out = np.array([a.get(i) for i in range(a.getSize())])
    if out.size != sto.getSize():
        raise RuntimeError(f"column {label}: {out.size} values for {sto.getSize()} rows")
    return out


def osim_times(sto):
    import opensim as osim
    a = osim.ArrayDouble()
    sto.getTimeColumn(a)
    return np.array([a.get(i) for i in range(a.getSize())])


def opensim_chain(model_path, mot, names, t_evals):
    """The compiled chain of InverseDynamicsTool::run: Storage.pad(size/2), lowpassIIR(6),
    convertDegreesToRadians, GCVSplineSet(5); q, qd, qdd evaluated at each array in t_evals."""
    import opensim as osim
    model = osim.Model(model_path)
    model.initSystem()
    sto = osim.Storage(mot)
    n0 = sto.getSize()
    t_in = osim_times(sto)
    sto.pad(n0 // 2)
    t_pad = osim_times(sto)
    x_pad = np.column_stack([osim_column(sto, nm) for nm in names])
    sto.lowpassIIR(CUTOFF)
    t_filt = osim_times(sto)
    x_filt = np.column_stack([osim_column(sto, nm) for nm in names])
    model.getSimbodyEngine().convertDegreesToRadians(sto)
    x_rad = np.column_stack([osim_column(sto, nm) for nm in names])
    spl = osim.GCVSplineSet(5, sto)
    d1 = osim.StdVectorInt()
    d1.append(0)
    d2 = osim.StdVectorInt()
    d2.append(0)
    d2.append(0)
    x = osim.Vector(1, 0.0)
    outs = []
    for te in t_evals:
        te = np.asarray(te, dtype=float)
        q, qd, qdd = (np.empty((te.size, len(names))) for _ in range(3))
        for j, nm in enumerate(names):
            f = spl.get(nm)
            for i, tv in enumerate(te):
                x.set(0, float(tv))
                q[i, j] = f.calcValue(x)
                qd[i, j] = f.calcDerivative(d1, x)
                qdd[i, j] = f.calcDerivative(d2, x)
        outs.append((q, qd, qdd))
    info = dict(n_in=int(t_in.size), n_pad=int(t_pad.size), n_filt=int(t_filt.size),
                avg_minus_min_dt_pad=float((t_pad[-1] - t_pad[0]) / (t_pad.size - 1)
                                           - np.min(np.diff(t_pad))))
    if t_filt.size == t_pad.size:
        info["grid_shift_max_s"] = float(np.max(np.abs(t_filt - t_pad)))
    else:
        info["grid_shift_max_s"] = float("nan")
    return outs, info, dict(t_pad=t_pad, x_pad=x_pad, t_filt=t_filt, x_filt=x_filt, x_rad=x_rad)


def gcv3_at(datafile, t_eval, cols):
    """What ExternalForce applies: GCVSpline(3, error variance 0) of each data column,
    evaluated at t_eval (ExternalForce.cpp)."""
    import opensim as osim
    sto = osim.Storage(datafile)
    spl = osim.GCVSplineSet(3, sto)
    x = osim.Vector(1, 0.0)
    out = np.empty((len(t_eval), len(cols)))
    for j, c in enumerate(cols):
        f = spl.get(c)
        for i, tv in enumerate(t_eval):
            x.set(0, float(tv))
            out[i, j] = f.calcValue(x)
    return out


def compiled_segment_filter(seg, dt, fc, work, tag):
    """OpenSim's compiled Storage.pad(L/2) + Storage.lowpassIIR on one segment (L, k).  The time
    column is the exactly uniform grid k/256 s and the cutoff is fc * dt * 256, so fc*T (all the
    filter depends on) is kept and Storage does not resample."""
    import opensim as osim
    L, k = seg.shape
    tg = np.arange(L) / 256.0
    path = os.path.join(work, f"seg_{tag}.mot")
    cols = [f"c{i}" for i in range(k)]
    write_mot(path, tg, cols, seg, False, "seg")
    sto = osim.Storage(path)
    sto.pad(L // 2)
    sto.lowpassIIR(fc * dt * 256.0)
    tt = osim_times(sto)
    Y = np.column_stack([osim_column(sto, c) for c in cols])
    os.remove(path)
    npad = L // 2
    if tt.size != L + 2 * npad:
        raise RuntimeError("compiled filter resampled the segment")
    return Y[npad:npad + L]


# ============================================================================================
# one trial
# ============================================================================================
def trial_job(job):
    ab, mode, stem, out_root = job
    lines = []

    def say(s=""):
        lines.append(s)

    res = dict(subject=ab, mode=mode, trial=stem, ok=False, checks={})
    try:
        import opensim as osim
        osim.Logger.setLevelString("Error")
        osim.IO.SetPrecision(16)
        import grf_wrench as G
        from physics_layer import PhysicsModel

        date, model_path = subject_paths(ab)
        work = os.path.join(out_root, f"{ab}_{mode}_{stem}")
        os.makedirs(work, exist_ok=True)
        tabs = decode({s: os.path.join(date, mode, s, stem + ".mat")
                       for s in ("ik", "fp", "markers", "conditions")}, work)
        ik = only_table(tabs["ik"])
        fp = only_table(tabs["fp"])
        mk = only_table(tabs["markers"])
        lab_df = tabs["conditions"].get("labels")
        t = ik["Header"].to_numpy(dtype=float)
        n = t.size
        dts = np.diff(t)
        dt = float((t[-1] - t[0]) / (n - 1))
        say(f"=== {ab} {mode} {stem}: {n} ik frames, t = {t[0]:.3f} .. {t[-1]:.3f} s, dt "
            f"min/avg/max {dts.min():.16g}/{dt:.16g}/{dts.max():.16g} (avg - min "
            f"{dt - dts.min():.2e} s)")
        coords_in = [c for c in ik.columns if c != "Header"]

        # ------------------------------------------------------------ (1) unloaded ID
        mot = os.path.join(work, "ik.mot")
        write_mot(mot, t, coords_in, ik[coords_in].to_numpy(dtype=float), True, "Coordinates")
        tt, lab0, A0, sec0 = run_tool(work, "unloaded", model_path, mot, t[0], t[-1], dt)
        pm = PhysicsModel(model_path)
        names = list(pm.coord_names)
        if coords_in != names:
            say(f"    NOTE ik column order differs from the model CoordinateSet: {coords_in}")
        tic = time.perf_counter()
        tk, q, qd, qdd = pm.kinematics_from_ik(ik, CUTOFF)
        t_kin = time.perf_counter() - tic
        tic = time.perf_counter()
        tau0, B, p_ref = pm.tau0_B(q, qd, qdd)
        t_dyn = time.perf_counter() - tic
        T0, tool_order = tool_matrix(lab0, A0, names)
        j, okm = match_times(t, tt, 0.25 * dt)
        frames_ok = bool(okm.all() and tt.size == n and np.array_equal(j, np.arange(n)))
        res["checks"]["frames_identical"] = frames_ok
        res["checks"]["u_order_equal"] = tool_order == list(pm.u_order)
        say(f"(1) tool unloaded: {tt.size} frames in {sec0:.1f} s (cwd-free API run); module "
            f"kinematics {t_kin * 1e3:.0f} ms, tau0_B {t_dyn:.2f} s ({t_dyn / n * 1e6:.1f} us/frame)")
        say(f"    frames: tool {tt.size}, ik {n}, matched {int(okm.sum())}, one-to-one in order "
            f"{frames_ok}; t_tool - t_ik min/max {np.min(tt[okm] - t[j[okm]]):+.2e} / "
            f"{np.max(tt[okm] - t[j[okm]]):+.2e} s")
        say(f"    tool column order (multibody tree) == PhysicsModel.u_order: "
            f"{res['checks']['u_order_equal']}; model mass {pm.mass:.4f} kg; removed "
            f"{pm.removed_forces}, kept {pm.kept_forces or 'none'}")
        jj = j[okm]
        T0m = T0[okm]
        tau0m = tau0[jj]
        tm = t[jj]
        inner = (tm - t[0] >= EDGE_S - 1e-9) & (t[-1] - tm >= EDGE_S - 1e-9)
        res["unloaded"] = {}
        for nm in REPORT:
            i = names.index(nm)
            sf = cmp(tau0m[:, i], T0m[:, i])
            si = cmp(tau0m[:, i], T0m[:, i], inner)
            lg = lag_scan(tau0m[:, i], T0m[:, i])
            res["unloaded"][nm] = dict(full=sf, inner=si, lag=lg)
            say(f"    {nm:14s} full  {fmt(sf)}")
            say(f"    {'':14s} inner {fmt(si)}")
            say(f"    {'':14s} lags: best k by RMS {lg['k_rms']:+d}, by xcorr {lg['k_xcorr']:+d}; "
                f"rel(k=-1,0,+1) {lg['rel'][-1]:.2e} {lg['rel'][0]:.2e} {lg['rel'][1]:.2e}; "
                f"1-xcorr(k=-1,0,+1) {1 - lg['xcorr'][-1]:.2e} {1 - lg['xcorr'][0]:.2e} "
                f"{1 - lg['xcorr'][1]:.2e}; LS delay {lg['delay_frames']:+.1e} frames")
        allrel = {}
        for i, nm in enumerate(names):
            s = cmp(tau0m[:, i], T0m[:, i])
            allrel[nm] = s
        nz = {nm: s for nm, s in allrel.items() if s["rms_ref"] > 1e-9}
        worst = max(nz, key=lambda k: nz[k]["rel"])
        zero_cols = [nm for nm, s in allrel.items() if s["rms_ref"] <= 1e-9]
        say(f"    all 23: worst rel {nz[worst]['rel']:.2e} ({worst}); max|d| over all "
            f"{max(s['maxabs'] for s in allrel.values()):.2e}; identically ~0 in the tool: "
            f"{zero_cols} (module max|.| there "
            f"{max(float(np.abs(tau0m[:, names.index(c)]).max()) for c in zero_cols) if zero_cols else 0:.1e})")
        res["unloaded_worst"] = (worst, nz[worst]["rel"])

        # structural facts of B and the static check of the docstring
        off = [nm for nm in names if nm.endswith("_l") or nm.startswith("lumbar")] + ["mtp_angle_r"]
        b_off = max(float(np.abs(B[:, names.index(nm), :]).max()) for nm in off)
        b_tr = 0.0
        for k, ax in enumerate(("pelvis_tx", "pelvis_ty", "pelvis_tz")):
            e = np.zeros(6)
            e[k] = -1.0
            b_tr = max(b_tr, float(np.abs(B[:, names.index(ax), :] - e).max()))
        z = np.zeros((1, pm.nq))
        tau_st, _, _ = pm.tau0_B(pm.default_values[None, :], z, z)
        mg = pm.mass * float(np.linalg.norm(pm.g))
        res["checks"]["B_offpath_max"] = b_off
        res["checks"]["B_pelvis_trans_dev"] = b_tr
        res["checks"]["static_pelvis_ty_minus_mg"] = float(tau_st[0, names.index("pelvis_ty")] - mg)
        say(f"    B: max|B| on the {len(off)} off-path rows {b_off:.1e}; max|B[pelvis_t*] - "
            f"(-e_k)| {b_tr:.1e}; default pose at rest: tau0[pelvis_ty] = "
            f"{tau_st[0, names.index('pelvis_ty')]:.4f} N vs m|g| = {mg:.4f} N")

        # ------------------------------------------------------------ (1b) kinematics
        tic = time.perf_counter()
        (ko_t, ko_tt), kinfo, chain = opensim_chain(model_path, mot, names, [t, tt])
        qo, qdo, qddo = ko_t
        say(f"(1b) OpenSim compiled chain ({time.perf_counter() - tic:.1f} s): {kinfo['n_in']} -> "
            f"pad {kinfo['n_pad']} -> lowpassIIR {kinfo['n_filt']} samples; padded avg-min dt "
            f"{kinfo['avg_minus_min_dt_pad']:.2e} s (> SimTK::Eps 2.2e-16 -> Storage resamples); "
            f"resample grid shift max {kinfo['grid_shift_max_s']:.2e} s")
        rot = np.asarray(pm.rotational, dtype=bool)
        kin = {}
        for lbl, a, b in (("q", q, qo), ("qd", qd, qdo), ("qdd", qdd, qddo)):
            d = np.abs(a - b)
            kin[lbl] = dict(max_rot=float(d[:, rot].max()), max_trans=float(d[:, ~rot].max()),
                            worst=names[int(np.argmax(d.max(axis=0)))])
            relw = max(cmp(a[:, i], b[:, i])["rel"] for i in range(pm.nq) if rms(b[:, i]) > 1e-12)
            kin[lbl]["worst_rel"] = float(relw)
        say(f"    module - OpenSim at the ik times, max over all frames: q {kin['q']['max_rot']:.1e} "
            f"rad / {kin['q']['max_trans']:.1e} m; qd {kin['qd']['max_rot']:.1e} rad/s / "
            f"{kin['qd']['max_trans']:.1e} m/s; qdd {kin['qdd']['max_rot']:.1e} rad/s^2 / "
            f"{kin['qdd']['max_trans']:.1e} m/s^2 (worst relative RMS: q {kin['q']['worst_rel']:.1e}, "
            f"qd {kin['qd']['worst_rel']:.1e}, qdd {kin['qdd']['worst_rel']:.1e})")
        for nm in TARGETS:
            i = names.index(nm)
            lq = lag_scan(q[:, i], qo[:, i])
            say(f"    {nm:14s} q lags: best k {lq['k_rms']:+d}, rel(k=0) {lq['rel'][0]:.1e}, "
                f"rel(k=+-1) {lq['rel'][1]:.1e}/{lq['rel'][-1]:.1e}; qd rel "
                f"{cmp(qd[:, i], qdo[:, i])['rel']:.1e}, qdd rel {cmp(qdd[:, i], qddo[:, i])['rel']:.1e}")
        res["kinematics"] = kin
        res["kinematics_info"] = kinfo
        raw_dev = {nm: float(np.rad2deg(np.abs(q[:, names.index(nm)]
                                               - np.deg2rad(ik[nm].to_numpy(float))).max()))
                   for nm in TARGETS}
        res["filtered_minus_raw_ik_deg"] = raw_dev
        say("    (info) module q is the 6 Hz-filtered spline value, not the raw ik angle: max|q - ik| "
            + ", ".join(f"{nm} {v:.2f} deg" for nm, v in raw_dev.items()))
        # components: pad, filter, spline
        from physics_layer import opensim_pad, opensim_lowpass_iir
        from scipy.interpolate import make_interp_spline
        xin_deg = ik[names].to_numpy(dtype=float)
        npad = n // 2
        pad_mod = opensim_pad(xin_deg, npad)
        tpad_mod = opensim_pad(t, npad)
        d_pad = float(np.abs(pad_mod - chain["x_pad"]).max()) if pad_mod.shape == chain["x_pad"].shape else float("nan")
        d_tpad = float(np.abs(tpad_mod - chain["t_pad"]).max()) if tpad_mod.shape == chain["t_pad"].shape else float("nan")
        filt_mod = opensim_lowpass_iir(pad_mod, dt, CUTOFF)
        scale = np.maximum(np.abs(chain["x_filt"]).max(axis=0), 1e-12)
        d_filt = (float((np.abs(filt_mod - chain["x_filt"]).max(axis=0) / scale).max())
                  if filt_mod.shape == chain["x_filt"].shape else float("nan"))
        # spline model only: scipy natural quintic through the compiled filtered samples (rad)
        zz = np.zeros(pm.nq)
        sp = make_interp_spline(chain["t_filt"], chain["x_rad"], k=5,
                                bc_type=([(3, zz), (4, zz)], [(3, zz), (4, zz)]), axis=0)
        qs, qds, qdds = sp(t), sp(t, nu=1), sp(t, nu=2)
        d_spl = dict(q=float(np.abs(qs - qo).max()), qd=float(np.abs(qds - qdo).max()),
                     qdd=float(np.abs(qdds - qddo).max()))
        res["kin_components"] = dict(pad_maxabs_deg=d_pad, tpad_maxabs_s=d_tpad,
                                     filter_max_rel=d_filt, spline=d_spl)
        say(f"    components: pad module vs compiled max|d| {d_pad:.1e} (deg, m), time column "
            f"{d_tpad:.1e} s; filter module (original grid) vs compiled (resampled grid) max|d|/max|x| "
            f"{d_filt:.1e}; spline scipy natural quintic vs compiled GCVSplineSet(5) on the same "
            f"samples: q {d_spl['q']:.1e}, qd {d_spl['qd']:.1e}, qdd {d_spl['qdd']:.1e}")
        # dynamics alone: tau0_B fed with OpenSim's kinematics at the tool's own times
        qo2, qdo2, qddo2 = ko_tt
        tau0_os, _, _ = pm.tau0_B(qo2, qdo2, qddo2)
        res["dyn_only"] = {}
        for nm in TARGETS + ("pelvis_ty",):
            i = names.index(nm)
            s = cmp(tau0_os[okm, i], T0m[:, i])
            res["dyn_only"][nm] = s
            say(f"    tau0_B(OpenSim kinematics at tool times) vs tool, {nm:14s} {fmt(s)}")

        # ------------------------------------------------------------ (2) loads
        ity = names.index("pelvis_ty")
        fpd = G.plates_at(fp, t)
        contacts = G.plate_contacts(fp, mk, t, fpd=fpd)
        rw = G.right_wrench(fp, mk, t, p_ref, mode=mode, contacts=contacts,
                            demand_y=tau0[:, ity],
                            body_weight=pm.mass * float(np.linalg.norm(pm.g)))
        w_raw = np.asarray(rw["w_raw"], dtype=float)
        rc = [c for c in contacts if c["foot"] == "r"]
        lc = [c for c in contacts if c["foot"] == "l"]
        mc = [c for c in contacts if c["foot"] == "mixed"]
        rplates = sorted({c["plate"] for c in rc})
        lplates = sorted({c["plate"] for c in lc})
        on_r = np.asarray(rw["on_plate_r"], dtype=bool)
        say(f"(2) grf_wrench contacts: right {len(rc)} on {rplates}, left {len(lc)} on {lplates}, "
            f"mixed {len(mc)}; right plate-contact frames {int(on_r.sum())}/{n}; known "
            f"{int(np.asarray(rw['known_filt']).sum())}")
        tf = fp["Header"].to_numpy(dtype=float)
        jf, okf = match_times(tf, t, 1e-6)
        say(f"    ik frames on fp samples: {int(okf.sum())}/{n} within 1 us, max|t_ik - t_fp| "
            f"{np.max(np.abs(tf[jf] - t)):.1e} s; fp {tf.size} samples {tf[0]:.3f} .. {tf[-1]:.3f} s"
            f" (covers ik {tf[0] <= t[0] + 1e-9 and tf[-1] >= t[-1] - 1e-9})")
        res["checks"]["ik_on_fp_samples"] = bool(okf.all())
        # independent w_raw from raw fp samples (exact sample indices)
        w_ind = np.zeros((n, 6))
        for c in rc:
            a, b = c["i0"], c["i1"]
            F = fp[[f"{c['plate']}_v{x}" for x in "xyz"]].to_numpy(dtype=float)[jf[a:b]]
            P = fp[[f"{c['plate']}_p{x}" for x in "xyz"]].to_numpy(dtype=float)[jf[a:b]]
            w_ind[a:b, :3] += F
            w_ind[a:b, 3:] += np.cross(P - p_ref[a:b], F)
        dw = float(np.abs(w_ind - w_raw).max())
        res["checks"]["w_raw_recomputed_maxabs"] = dw
        say(f"    w_raw vs recomputation from the raw fp samples: max|d| {dw:.1e} (N, N m)")
        # independent re-detection of the contacts (A1 item 3)
        midR = np.column_stack([(mk[f"R_Heel_{x}"].to_numpy(float) + mk[f"R_Toe_Tip_{x}"].to_numpy(float))
                                / 2000.0 for x in "xyz"])
        midL = np.column_stack([(mk[f"L_Heel_{x}"].to_numpy(float) + mk[f"L_Toe_Tip_{x}"].to_numpy(float))
                                / 2000.0 for x in "xyz"])
        jm, okmk = match_times(mk["Header"].to_numpy(float), t, 0.25 * dt)
        midR, midL = midR[jm], midL[jm]
        mine_c = set()
        for p in G.plate_names(fp):
            F = fp[[f"{p}_v{x}" for x in "xyz"]].to_numpy(dtype=float)[jf]
            P = fp[[f"{p}_p{x}" for x in "xyz"]].to_numpy(dtype=float)[jf]
            s0, e0 = runs(F[:, 1] > 20.0)
            for a, b in zip(s0, e0):
                if b - a < 10:
                    continue
                dR = np.linalg.norm(P[a:b] - midR[a:b], axis=1)
                dL = np.linalg.norm(P[a:b] - midL[a:b], axis=1)
                with np.errstate(invalid="ignore"):
                    fr, fl = np.mean(dR < dL), np.mean(dL < dR)
                foot = "r" if fr >= 0.9 else ("l" if fl >= 0.9 else "mixed")
                mine_c.add((p, int(a), int(b), foot))
        theirs_c = {(c["plate"], c["i0"], c["i1"], c["foot"]) for c in contacts}
        n_cdiff = len(mine_c ^ theirs_c)
        res["checks"]["contacts_symdiff"] = n_cdiff
        say(f"    independent contact re-detection (vy > 20 N, >= 10 frames, nearer heel-toe midpoint "
            f">= 90 %): {len(mine_c)} contacts, symmetric difference with grf_wrench {n_cdiff}"
            + (f" {sorted(mine_c ^ theirs_c)[:6]}" if n_cdiff else ""))

        # simultaneous right contacts on different plates (a virtual 'Combined' plate loaded with
        # its members would be counted twice by grf_wrench AND by the tool, invisible to (2))
        cover = np.zeros((n, len(rplates)), dtype=bool)
        for c in rc:
            cover[c["i0"]:c["i1"], rplates.index(c["plate"])] = True
        multi = cover.sum(axis=1) > 1
        pairs = sorted({tuple(np.array(rplates)[cover[i]]) for i in np.flatnonzero(multi)})
        res["checks"]["right_overlap_frames"] = int(multi.sum())
        res["checks"]["right_overlap_pairs"] = [list(pp) for pp in pairs]
        say(f"    frames inside >= 2 simultaneous right contacts: {int(multi.sum())} "
            f"{pairs if pairs else ''}")

        def load_columns(clist, prefix, rate):
            cols = {}
            for p in sorted({c["plate"] for c in clist}):
                if rate == 1000:
                    inside = np.zeros(tf.size, dtype=bool)
                    for c in clist:
                        if c["plate"] == p:
                            inside |= (tf >= t[c["i0"]] - 1e-7) & (tf <= t[c["i1"] - 1] + 1e-7)
                    for x in "xyz":
                        cols[f"{prefix}{p}_v{x}"] = np.where(inside, fp[f"{p}_v{x}"].to_numpy(float), 0.0)
                    for x in "xyz":
                        cols[f"{prefix}{p}_p{x}"] = np.where(inside, fp[f"{p}_p{x}"].to_numpy(float), 0.0)
                else:
                    inside = np.zeros(n, dtype=bool)
                    for c in clist:
                        if c["plate"] == p:
                            inside[c["i0"]:c["i1"]] = True
                    for x in "xyz":
                        cols[f"{prefix}{p}_v{x}"] = np.where(inside, fp[f"{p}_v{x}"].to_numpy(float)[jf], 0.0)
                    for x in "xyz":
                        cols[f"{prefix}{p}_p{x}"] = np.where(inside, fp[f"{p}_p{x}"].to_numpy(float)[jf], 0.0)
            return cols

        def loaded_run(tag, specs, rate):
            allcols, forces = {}, []
            for clist, prefix, body in specs:
                cols = load_columns(clist, prefix, rate)
                allcols.update(cols)
                forces += [(f"{prefix}{p}", body, f"{prefix}{p}_v", f"{prefix}{p}_p", "")
                           for p in sorted({c["plate"] for c in clist})]
            tl = tf if rate == 1000 else t
            datafile = os.path.join(work, f"{tag}_loads.mot")
            write_mot(datafile, tl, list(allcols), np.column_stack(list(allcols.values())), False,
                      "ExternalLoads")
            xml = os.path.join(work, f"{tag}_extloads.xml")
            write_extloads(xml, datafile, forces)
            tt_, lab_, A_, sec_ = run_tool(work, tag, model_path, mot, t[0], t[-1], dt, xml)
            if tt_.size != tt.size or float(np.max(np.abs(tt_ - tt))) > 1e-12:
                raise RuntimeError(f"{tag}: tool frames differ from the unloaded run")
            TL_, _ = tool_matrix(lab_, A_, names)
            return TL_[okm], datafile, allcols, sec_

        Bw = np.einsum("nij,nj->ni", B, w_raw)
        tau_mod = tau0 + Bw
        st = on_r[jj]
        res["loaded"] = {}
        TL = {}
        if not rc:
            say("    no right contacts: (2) skipped")
        for tag, rate in (("L1000", 1000), ("L200", 200)):
            if not rc:
                break
            TL[tag], datafile, cols, secl = loaded_run(tag, [(rc, "R_", "calcn_r")], rate)
            say(f"    {tag}: tool {secl:.1f} s; data file {os.path.basename(datafile)}, {len(cols)} "
                f"columns, {'1000 Hz fp clock' if rate == 1000 else 'ik frames only'}")
            res["loaded"][tag] = {}
            for nm in TARGETS + ("pelvis_ty",):
                i = names.index(nm)
                sa = cmp(tau_mod[jj, i], TL[tag][:, i])
                si = cmp(tau_mod[jj, i], TL[tag][:, i], inner)
                ss = cmp(tau_mod[jj, i], TL[tag][:, i], st)
                sl = cmp(Bw[jj, i], TL[tag][:, i] - T0m[:, i], st)
                lg = lag_scan(tau_mod[jj, i], TL[tag][:, i])
                res["loaded"][tag][nm] = dict(full=sa, inner=si, stance=ss, load_part=sl, lag=lg)
                say(f"    {tag} {nm:14s} all    {fmt(sa)}")
                say(f"    {tag} {'':14s} inner  {fmt(si)}")
                say(f"    {tag} {'':14s} stance {fmt(ss)}")
                say(f"    {tag} {'':14s} (loaded - unloaded tool) vs B w_raw on stance: {fmt(sl)}; "
                    f"best lag {lg['k_rms']:+d}")
            if tag == "L1000":
                tic = time.perf_counter()
                cnames = list(cols)
                g3 = gcv3_at(datafile, tt[okm], cnames)
                jft, okft = match_times(tf, tt[okm], 1e-6)
                samp = np.column_stack([cols[c][jft] for c in cnames])
                dmax = np.abs(g3 - samp).max(axis=0)
                fcol = [k for k, c in enumerate(cnames) if c.rsplit("_", 1)[1].startswith("v")]
                pcol = [k for k in range(len(cnames)) if k not in fcol]
                res["loaded"]["applied_vs_samples"] = dict(force_N=float(dmax[fcol].max()),
                                                           cop_m=float(dmax[pcol].max()))
                say(f"    L1000 load applied by the tool (GCVSpline(3) of the data file at the tool "
                    f"times, {time.perf_counter() - tic:.1f} s) vs the fp samples at those frames: "
                    f"max|d| force {dmax[fcol].max():.1e} N, COP {dmax[pcol].max():.1e} m")
        if "L1000" in TL and "L200" in TL:
            res["loaded"]["L1000_vs_L200"] = {}
            for nm in TARGETS:
                i = names.index(nm)
                s = cmp(TL["L1000"][:, i], TL["L200"][:, i])
                res["loaded"]["L1000_vs_L200"][nm] = s
                say(f"    tool L1000 vs tool L200 {nm:14s} {fmt(s)}")

        # ------------------------------------------------------------ (2b) w_filt
        idx = [names.index(nm) for nm in TARGETS]
        known = np.asarray(rw["known_filt"], dtype=bool)
        w_filt = np.asarray(rw["w_filt"], dtype=float)
        tau_target = tau0[:, idx] + np.einsum("nij,nj->ni", B[:, idx], np.where(known[:, None], w_filt, 0.0))
        tau_target[~known] = np.nan
        # w_filt vs OpenSim's compiled filter per known segment
        dtm = float(np.median(np.diff(t)))
        wf_c = np.full_like(w_filt, np.nan)
        nseg = 0
        for a, b in zip(*runs(known)):
            wf_c[a:b] = compiled_segment_filter(w_raw[a:b], dtm, CUTOFF, work, f"{a}")
            nseg += 1
        sc = np.maximum(np.nanmax(np.abs(w_filt), axis=0), 1e-9) if known.any() else np.ones(6)
        d_wf = float(np.nanmax(np.abs(w_filt - wf_c) / sc)) if known.any() else 0.0
        res["checks"]["w_filt_vs_compiled_max_rel"] = d_wf
        say(f"(2b) w_filt vs OpenSim compiled Storage.pad+lowpassIIR per known segment ({nseg} segments, "
            f"{int(known.sum())} frames): max|d|/max|w| {d_wf:.1e}")
        res["wfilt"] = {}
        if known.any():
            wf0 = np.where(known[:, None], w_filt, 0.0)
            cols = {}
            for k, x in enumerate("xyz"):
                cols[f"WF_v{x}"] = wf0[:, k]
            for k, x in enumerate("xyz"):
                cols[f"WF_p{x}"] = p_ref[:, k]
            for k, x in enumerate("xyz"):
                cols[f"WF_t{x}"] = wf0[:, 3 + k]
            datafile = os.path.join(work, "WF_loads.mot")
            write_mot(datafile, t, list(cols), np.column_stack(list(cols.values())), False, "ExternalLoads")
            xml = os.path.join(work, "WF_extloads.xml")
            write_extloads(xml, datafile, [("WF", "calcn_r", "WF_v", "WF_p", "WF_t")])
            ttw, labw, Aw, secw = run_tool(work, "WF", model_path, mot, t[0], t[-1], dt, xml)
            TW, _ = tool_matrix(labw, Aw, names)
            TW = TW[okm]
            kn = known[jj]
            say(f"    tool with w_filt (force at p_ref + torque, ground, 200 Hz): {secw:.1f} s")
            for c, nm in enumerate(TARGETS):
                i = names.index(nm)
                s = cmp(tau_target[jj, c], TW[:, i], kn)
                res["wfilt"][nm] = s
                say(f"    tau0 + B w_filt vs tool {nm:14s} {fmt(s)}")

        # ------------------------------------------------------------ (2c) both feet
        res["both_feet"] = {}
        if rc and lc:
            TB, _, _, secb = loaded_run("LR1000", [(rc, "R_", "calcn_r"), (lc, "L_", "calcn_l")], 1000)
            say(f"(2c) right contacts on calcn_r + left contacts on calcn_l ({secb:.1f} s) vs right only:")
            for nm in RIGHT_LEG + ("pelvis_ty", "hip_flexion_l"):
                i = names.index(nm)
                d = float(np.abs(TB[:, i] - TL["L1000"][:, i]).max())
                res["both_feet"][nm] = d
                say(f"    {nm:16s} max|both - right only| {d:.2e}")
        else:
            say("(2c) skipped (needs right and left contacts)")

        # ------------------------------------------------------------ (5) npz
        p = os.path.join(NPZ_ROOT, ab, mode, stem + ".npz")
        res["npz"] = None
        if os.path.exists(p):
            with np.load(p, allow_pickle=False) as zf:
                Z = {k: zf[k] for k in zf.files}
            same_t = Z["t"].shape == t.shape and float(np.max(np.abs(Z["t"] - t))) == 0.0
            zc = [str(x) for x in Z["coord_names"]]
            say(f"(5) npz {p} (mtime {time.strftime('%H:%M:%S', time.localtime(os.path.getmtime(p)))}): "
                f"t identical {same_t}, coord_names == model {zc == names}")
            if same_t and zc == names:
                if lab_df is not None:
                    jl, _ = match_times(lab_df["Header"].to_numpy(float), t, 0.5 * dt)
                    labs = lab_df["Label"].to_numpy(dtype=object)[jl]
                else:
                    labs = None
                valid = G.valid_mask(known, labs, t)
                zt = {k: Z[k].astype(float) for k in ("q", "qd", "qdd", "tau0", "B", "w_raw",
                                                      "w_filt", "tau_target")}
                zB = zt["B"]
                ztl = zt["tau0"][:, idx] + np.einsum("nij,nj->ni", zB, zt["w_raw"])
                r = dict(known_mismatch=int((Z["known"] != known).sum()),
                         valid_mismatch=int((Z["valid"] != valid).sum()),
                         on_plate_mismatch=int((Z["on_plate_r"] != on_r).sum()),
                         n_valid=int(Z["valid"].sum()))
                for k, mine in (("q", q), ("qd", qd), ("qdd", qdd), ("tau0", tau0),
                                ("w_raw", w_raw)):
                    r[k + "_rel"] = max(cmp(zt[k][:, i], mine[:, i])["rel"]
                                        for i in range(mine.shape[1]) if rms(mine[:, i]) > 1e-9)
                r["B_maxabs"] = float(np.abs(zB - B[:, idx]).max())
                r["tau_target_rel"] = max(cmp(zt["tau_target"][:, c], tau_target[:, c], known)["rel"]
                                          for c in range(3))
                say(f"    known mismatches {r['known_mismatch']}, valid mismatches {r['valid_mismatch']}, "
                    f"on_plate_r mismatches {r['on_plate_mismatch']} (npz n_valid {r['n_valid']}); worst "
                    f"relative RMS npz vs this run: q {r['q_rel']:.1e}, qd {r['qd_rel']:.1e}, qdd "
                    f"{r['qdd_rel']:.1e}, tau0 {r['tau0_rel']:.1e}, w_raw {r['w_raw_rel']:.1e}, "
                    f"tau_target {r['tau_target_rel']:.1e}; max|B| diff {r['B_maxabs']:.1e} (float32)")
                vz = Z["valid"].astype(bool)[jj]
                for c, nm in enumerate(TARGETS):
                    i = names.index(nm)
                    s0 = cmp(zt["tau0"][jj, i], T0m[:, i])
                    s1 = cmp(ztl[jj, c], TL["L1000"][:, i]) if "L1000" in TL else None
                    s2 = (cmp(zt["tau_target"][jj, c], TW[:, i], vz)
                          if known.any() else None)
                    r[f"tool_{nm}"] = dict(tau0=s0, closure=s1, tau_target_valid=s2)
                    say(f"    npz tau0 vs tool unloaded         {nm:14s} {fmt(s0)}")
                    if s1:
                        say(f"    npz tau0 + B w_raw vs tool L1000  {nm:14s} {fmt(s1)}")
                    if s2:
                        say(f"    npz tau_target vs tool (2b), valid {nm:14s} {fmt(s2)}")
                res["npz"] = r
        else:
            say(f"(5) npz {p} not present")
        res["ok"] = True
    except Exception:
        res["error"] = traceback.format_exc()
        say(res["error"])
    res["lines"] = lines
    return res


# ============================================================================================
# main-process checks
# ============================================================================================
SRC_FACTS = [
    ("InverseDynamicsTool.cpp", "auto coords = _model->getCoordinatesInMultibodyTreeOrder();",
     "output columns are labelled in multibody-tree order"),
    ("InverseDynamicsTool.cpp", "_coordinateValues->pad(_coordinateValues->getSize()/2);",
     "pad by N/2 samples at each end (only when the cutoff >= 0)"),
    ("InverseDynamicsTool.cpp", "_coordinateValues->lowpassIIR(_lowpassCutoffFrequency);",
     "IIR low-pass of the padded record"),
    ("InverseDynamicsTool.cpp", "_model->getSimbodyEngine().convertDegreesToRadians(*_coordinateValues);",
     "degrees -> radians after filtering"),
    ("InverseDynamicsTool.cpp", "GCVSplineSet coordSplines(5, _coordinateValues);",
     "quintic GCV splines of the padded, filtered record (default error variance 0)"),
    ("InverseDynamicsTool.cpp", "disableModelForces(*_model, s, _excludedForces);", "forces_to_exclude"),
    ("InverseDynamicsTool.cpp", "int start_index = _coordinateValues->findIndex(start_time);",
     "output frames = storage frames between findIndex(start) and findIndex(end)"),
    ("InverseDynamicsTool.cpp", "times[i]=_coordinateValues->getStateVector(start_index+i)->getTime();",
     "output times = (possibly resampled) storage times"),
    ("Storage.cpp", "Signal::Pad(aPadSize,paddedTime);", "the time column is padded the same way"),
    ("Storage.cpp", "if ((avgDt - dtmin) > SimTK::Eps) {", "lowpassIIR resamples a non-uniform record"),
    ("Storage.cpp", "dtmin = resample(dtmin, 5);", "resample = GCVSplineSet(5) at the smallest step"),
    ("Storage.cpp", "Signal::LowpassIIR(dtmin,aCutoffFrequency,size,signal,&filt[0]);",
     "Signal::LowpassIIR per column"),
    ("Storage.cpp", "const int Storage::MAX_RESAMPLE_SIZE = 100000;", "resample cap"),
    ("Storage.cpp", "if(aT<getStateVector(i)->getTime()) break;", "findIndex: last time <= aT"),
    ("GCVSplineSet.cpp", "for(double x=getMinX(); x<=getMaxX(); x+=aDX) {",
     "resample grid built by accumulation"),
    ("GCVSplineSet.h", "GCVSplineSet(int aDegree,const Storage *aStore,double aErrorVariance=0.0);",
     "default error variance 0"),
    ("GCVSpline.cpp", "SimTK::SplineFitter<double>::fitFromErrorVariance(degree, x, y, _errorVariance)",
     "spline fitted from the error variance"),
    ("SplineFitter.h", "degree, 3, error, coeff, wk, ier);", "gcvspl mode 3 (given error variance)"),
    ("Signal.cpp", "wa = tan(wc*T/2.0);", "bilinear transform with prewarping"),
    ("Signal.cpp", "denom = (wa+1) * (wa*wa + wa + 1.0);", "3rd-order Butterworth denominator"),
    ("Signal.cpp", "for (i=0;i<=3;i++) sigf[i] = sig[i];",
     "start-up: outputs 0..3 copied, output 3 then recomputed by the recursion"),
    ("Signal.cpp", "for (i=0,j=N-1;i<N;i++,j--) sigr[i] = sigf[j];", "reverse for the backward pass"),
    ("Signal.cpp", "for(i=0;i<aPad;i++) s[i] = 2.0*rSignal[0] - s[i];",
     "Pad: point reflection about the first sample"),
    ("Signal.cpp", "for(i=aPad+size;i<aPad+aPad+size;i++) s[i] = 2.0*rSignal[size-1] - s[i];",
     "Pad: point reflection about the last sample"),
    ("InverseDynamicsSolver.cpp", "u[i] = Qs.evaluate(coordinatesToSpeedsIndexMap[i], 1, time);",
     "u = analytic 1st spline derivative"),
    ("InverseDynamicsSolver.cpp", "udot[i] = Qs.evaluate(coordinatesToSpeedsIndexMap[i], 2, time);",
     "udot = analytic 2nd spline derivative"),
    ("InverseDynamicsSolver.cpp", "calcResidualForceIgnoringConstraints",
     "tau = M udot + C - applied (gravity, external loads)"),
    ("ExternalForce.cpp", "_forceFunctions.append(new GCVSpline( 3, force[i].getSize(), &time[0], &(force[i][0])) );",
     "each load column -> cubic GCV spline (error variance 0) of the data file"),
    ("ExternalForce.cpp", "forceConsumer.consumePointForce(state, *_appliedToBody, point, force);",
     "force applied at the ground point (converted to a body station with the ID kinematics)"),
    ("DynamicsTool.cpp", "muscles[i].setAppliesForce(s, false);", "Muscles keyword"),
]


def source_facts(say, src):
    """Locate the statements the module relies on in the fetched sources (file:line)."""
    out, missing = [], []
    norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
    if not os.path.isdir(src):
        say(f"(3) source directory {src} not present: source statements not checked")
        return dict(found=[], missing=["<no source dir>"])
    for fn, snippet, what in SRC_FACTS:
        path = os.path.join(src, fn)
        hit = None
        if os.path.exists(path):
            with open(path, errors="replace") as f:
                for k, ln in enumerate(f, 1):
                    if norm(snippet) in norm(ln):
                        hit = k
                        break
        if hit is None:
            missing.append(f"{fn}: {snippet}")
            say(f"    NOT FOUND {fn}: {snippet}")
        else:
            out.append((fn, hit, what))
            say(f"    {fn}:{hit}  {what}")
    with open(os.path.join(src, "DynamicsTool.cpp"), errors="replace") as f:
        dyn = f.read()
    tr = "transformPointsExpressedInGroundToAppliedBodies" in dyn
    say(f"    DynamicsTool.cpp createExternalLoads calls transformPointsExpressedInGroundToAppliedBodies: "
        f"{tr} (False: points stay in ground, no load-kinematics re-expression)")
    if tr:
        missing.append("DynamicsTool.cpp transforms points (unexpected)")
    return dict(found=out, missing=missing)


def speed_check(say, trial, nframes, repeats):
    """(4) PhysicsModel.tau0_B (and kinematics_from_ik) speed."""
    from physics_layer import PhysicsModel
    ab, mode, stem, out_root = trial
    date, model_path = subject_paths(ab)
    work = os.path.join(out_root, "speed")
    os.makedirs(work, exist_ok=True)
    ik = only_table(decode({"ik": os.path.join(date, mode, "ik", stem + ".mat")}, work)["ik"])
    pm = PhysicsModel(model_path)
    out = {}
    for label, df in ((f"first {nframes}", ik.iloc[:nframes].reset_index(drop=True)),
                      (f"whole trial ({len(ik)})", ik)):
        tk = []
        for _ in range(3):
            tic = time.perf_counter()
            _, q, qd, qdd = pm.kinematics_from_ik(df, CUTOFF)
            tk.append(time.perf_counter() - tic)
        pm.tau0_B(q[:50], qd[:50], qdd[:50])
        td = []
        la0 = os.getloadavg()
        for _ in range(repeats):
            tic = time.perf_counter()
            pm.tau0_B(q, qd, qdd)
            td.append(time.perf_counter() - tic)
        la1 = os.getloadavg()
        nfr = q.shape[0]
        r = dict(frames=nfr, us_median=float(np.median(td) / nfr * 1e6),
                 us_min=float(np.min(td) / nfr * 1e6), us_max=float(np.max(td) / nfr * 1e6),
                 kin_us_median=float(np.median(tk) / nfr * 1e6), loadavg=(la0[0], la1[0]))
        out[label] = r
        say(f"(4) tau0_B, {label} frames of {ab} {stem}, {repeats} repeats: median "
            f"{r['us_median']:.1f} us/frame (min {r['us_min']:.1f}, max {r['us_max']:.1f}); "
            f"kinematics_from_ik median {r['kin_us_median']:.2f} us/frame; 1-min load average "
            f"{la0[0]:.1f} -> {la1[0]:.1f} (20 cores)")
    return out


_CHILD_SCAN = r"""
import sys, json
sys.path.insert(0, sys.argv[1])
import numpy as np
from mcos_table import load_mat_tables
for path in sys.argv[2:]:
    try:
        tabs = load_mat_tables(path)
        (name, df), = tabs.items()
        t = df['Header'].to_numpy(dtype=float)
        X = df[[c for c in df.columns if c != 'Header']].to_numpy(dtype=float)
        dt = np.diff(t)
        mdt = (t[-1] - t[0]) / (t.size - 1) if t.size > 1 else float('nan')
        rec = dict(path=path, n=int(t.size), t0=float(t[0]), t1=float(t[-1]),
                   dev=float(np.max(np.abs(dt - mdt)) / mdt) if t.size > 1 else float('nan'),
                   nonpos=int(np.sum(dt <= 0)), nan=int(np.sum(~np.isfinite(X))))
    except Exception as exc:
        rec = dict(path=path, error=repr(exc))
    print(json.dumps(rec), flush=True)
"""


def cap_scan(say, out_root, nproc=4):
    """Every ik table of the dataset: frame count vs MAX_RESAMPLE_SIZE = 100000 (the padded
    record spans N + 2 (N // 2) samples; the cap is reached when (t_last - t_first) / dt of the
    padded record exceeds 100000, i.e. N > ~50000 frames), and the two conditions under which
    PhysicsModel.kinematics_from_ik refuses a table (|dt - mean dt| > 1e-6 dt, non-finite values)."""
    files = []
    for ab in sorted(os.listdir(RAW)):
        sd = os.path.join(RAW, ab, ab)
        if not os.path.isdir(sd):
            continue
        for d in sorted(os.listdir(sd)):
            for m in ("treadmill", "levelground", "ramp", "stair"):
                ikd = os.path.join(sd, d, m, "ik")
                if os.path.isdir(ikd):
                    files += sorted(os.path.join(ikd, f) for f in os.listdir(ikd) if f.endswith(".mat"))
    work = os.path.join(out_root, "cap")
    os.makedirs(work, exist_ok=True)
    chunks = [files[k::nproc] for k in range(nproc)]
    procs = [subprocess.Popen([MAT_PY, "-I", "-c", _CHILD_SCAN, SCR] + ch, cwd=work,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for ch in chunks if ch]
    rows = []
    for pr in procs:
        out, err = pr.communicate()
        if pr.returncode != 0:
            raise RuntimeError(f"ik scan failed: {err[-2000:]}")
        rows += [json.loads(ln) for ln in out.splitlines() if ln.strip()]
    errs = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    for r in ok:
        r["padded"] = r["n"] + 2 * (r["n"] // 2)
        r["cap_hit"] = bool(r["padded"] - 1 > 100000)
    ok.sort(key=lambda r: -r["n"])
    nonuni = [r for r in ok if not (r["dev"] <= 1e-6) or r["nonpos"]]
    withnan = [r for r in ok if r["nan"]]
    rel = lambda p: p.split("/extract/")[1]  # noqa: E731
    say(f"(cap) {len(files)} ik tables decoded ({len(errs)} decode errors): longest "
        + "; ".join(f"{rel(r['path']).split('/')[0]} {os.path.basename(r['path'])} {r['n']} frames "
                    f"(padded {r['padded']})" for r in ok[:3])
        + f"; tables reaching the resample cap: {sum(r['cap_hit'] for r in ok)}; tables the module "
          f"refuses: non-uniform time {len(nonuni)}"
        + (f" {[rel(r['path']) for r in nonuni[:6]]}" if nonuni else "")
        + f", non-finite values {len(withnan)}"
        + (f" {[rel(r['path']) for r in withnan[:6]]}" if withnan else "")
        + (f"; decode errors {[rel(r['path']) for r in errs[:6]]}" if errs else ""))
    with open(os.path.join(work, "ik_scan.json"), "w") as f:
        json.dump(rows, f)
    return dict(n_files=len(files), n_errors=len(errs), longest=ok[:5],
                cap_hits=[r for r in ok if r["cap_hit"]], nonuniform=nonuni, with_nan=withnan,
                errors=errs, rows=None)


def model_inventory(say):
    """(0) All scaled models: what the ID tool would keep after excluding Muscles."""
    import opensim as osim
    from collections import Counter
    osim.Logger.setLevelString("Error")
    rows, ref = [], None
    for ab in sorted(os.listdir(RAW)):
        if not os.path.isdir(os.path.join(RAW, ab, ab)):
            continue
        _, mpath = subject_paths(ab)
        m = osim.Model(mpath)
        st = m.initSystem()
        fs = m.getForceSet()
        classes = dict(Counter(fs.get(i).getConcreteClassName() for i in range(fs.getSize())))
        nonmuscle = [fs.get(i).getName() for i in range(fs.getSize())
                     if osim.Muscle.safeDownCast(fs.get(i)) is None]
        cs = m.getCoordinateSet()
        names = [cs.get(i).getName() for i in range(cs.getSize())]
        ref = ref or names
        rows.append(dict(subject=ab, forces=classes, nonmuscle=nonmuscle,
                         constraints=m.getConstraintSet().getSize(),
                         controllers=m.getControllerSet().getSize(),
                         contact=m.getContactGeometrySet().getSize(),
                         locked=[nm for i, nm in enumerate(names) if cs.get(i).get_locked()],
                         prescribed=[nm for i, nm in enumerate(names) if cs.get(i).get_prescribed()],
                         same=names == ref, nq=st.getNQ(), nu=st.getNU(),
                         mass=float(m.getTotalMass(st)), g=list(m.getGravity().to_numpy())))
    bad = [r["subject"] for r in rows if r["nonmuscle"] or r["constraints"] or r["controllers"]
           or r["contact"] or r["locked"] or r["prescribed"] or not r["same"]
           or not (r["nq"] == r["nu"] == 23) or r["g"] != [0.0, -9.80665, 0.0]]
    say(f"(0) {len(rows)} models: force classes {sorted({json.dumps(r['forces']) for r in rows})}, "
        f"non-muscle forces {sorted({tuple(r['nonmuscle']) for r in rows})}, constraints "
        f"{sorted({r['constraints'] for r in rows})}, controllers {sorted({r['controllers'] for r in rows})}, "
        f"contact geometry {sorted({r['contact'] for r in rows})}, locked "
        f"{sorted({tuple(r['locked']) for r in rows})}, prescribed {sorted({tuple(r['prescribed']) for r in rows})}, "
        f"same 23 coordinates {all(r['same'] for r in rows)}, gravity {sorted({tuple(r['g']) for r in rows})}, "
        f"mass {min(r['mass'] for r in rows):.2f}..{max(r['mass'] for r in rows):.2f} kg; deviating: "
        f"{bad or 'none'}")
    return dict(rows=rows, deviating=bad)


# ============================================================================================
def verdict(results, extra):
    blockers, majors, minors = [], [], []
    for r in results:
        key = f"{r['subject']} {r['mode']} {r['trial']}"
        if not r.get("ok"):
            blockers.append(f"{key}: worker error")
            continue
        for nm, d in r["unloaded"].items():
            for part in ("full", "inner"):
                rel = d[part]["rel"]
                if nm in TARGETS and rel > REL_BLOCKER:
                    blockers.append(f"{key} (1) {nm} {part} rel {rel:.2e}")
                elif rel > REL_MAJOR:
                    majors.append(f"{key} (1) {nm} {part} rel {rel:.2e}")
            if d["lag"]["k_rms"] != 0 or d["lag"]["k_xcorr"] != 0:
                blockers.append(f"{key} (1) {nm} best lag {d['lag']['k_rms']}/{d['lag']['k_xcorr']}")
        for L in ("L1000", "L200"):
            for nm, dd in r.get("loaded", {}).get(L, {}).items():
                for part in ("full", "inner", "stance"):
                    rel = dd[part]["rel"]
                    if nm in TARGETS and rel > REL_BLOCKER:
                        blockers.append(f"{key} (2) {L} {nm} {part} rel {rel:.2e}")
                    elif rel > REL_MAJOR:
                        majors.append(f"{key} (2) {L} {nm} {part} rel {rel:.2e}")
                if dd["lag"]["k_rms"] != 0:
                    blockers.append(f"{key} (2) {L} {nm} best lag {dd['lag']['k_rms']}")
        for nm, s in r.get("wfilt", {}).items():
            if s["rel"] > REL_MAJOR:
                majors.append(f"{key} (2b) {nm} rel {s['rel']:.2e}")
        ck = r["checks"]
        if ck.get("w_filt_vs_compiled_max_rel", 0.0) > 1e-9:
            majors.append(f"{key} (2b) w_filt differs from OpenSim's filter: {ck['w_filt_vs_compiled_max_rel']:.1e}")
        for nm, d in r.get("both_feet", {}).items():
            if nm in RIGHT_LEG and d > 1e-9:
                majors.append(f"{key} (2c) {nm} changed by left-foot loads: {d:.1e}")
        if not ck.get("frames_identical"):
            majors.append(f"{key} tool frames are not one-to-one with the ik frames")
        if not ck.get("u_order_equal"):
            minors.append(f"{key} tool column order != PhysicsModel.u_order")
        if ck.get("B_offpath_max", 0.0) != 0.0 or ck.get("B_pelvis_trans_dev", 0.0) > 1e-12:
            majors.append(f"{key} B structure {ck.get('B_offpath_max')} / {ck.get('B_pelvis_trans_dev')}")
        if abs(ck.get("static_pelvis_ty_minus_mg", 0.0)) > 1e-6:
            majors.append(f"{key} static pelvis_ty - m g = {ck['static_pelvis_ty_minus_mg']:.2e} N")
        if ck.get("w_raw_recomputed_maxabs", 0.0) > 1e-6:
            majors.append(f"{key} w_raw differs from the raw fp samples by {ck['w_raw_recomputed_maxabs']:.1e}")
        if ck.get("contacts_symdiff", 0):
            minors.append(f"{key} independent contact re-detection differs in {ck['contacts_symdiff']} contacts")
        if any("Combined" in pp for pp in ck.get("right_overlap_pairs", [])):
            majors.append(f"{key} right contacts on 'Combined' overlap other plates: "
                          f"{ck['right_overlap_pairs']} (double counting)")
        if not ck.get("ik_on_fp_samples", True):
            minors.append(f"{key} some ik frames are not fp sample times")
        z = r.get("npz")
        if z:
            if z["known_mismatch"] or z["valid_mismatch"] or z["on_plate_mismatch"]:
                majors.append(f"{key} npz known/valid/on_plate mismatches {z['known_mismatch']}/"
                              f"{z['valid_mismatch']}/{z['on_plate_mismatch']}")
            for k in ("q_rel", "qd_rel", "qdd_rel", "tau0_rel", "w_raw_rel", "tau_target_rel"):
                if z[k] > F32_REL:
                    majors.append(f"{key} npz {k} {z[k]:.1e} beyond float32 rounding")
            for nm in TARGETS:
                for part in ("tau0", "closure", "tau_target_valid"):
                    s = z[f"tool_{nm}"][part]
                    if s and s["rel"] > REL_MAJOR:
                        majors.append(f"{key} npz {part} {nm} vs tool rel {s['rel']:.1e}")
        kc = r.get("kin_components", {})
        if kc.get("pad_maxabs_deg", 0.0) > 1e-9:
            majors.append(f"{key} pad differs from Storage.pad: {kc['pad_maxabs_deg']:.1e}")
    src = extra.get("source")
    if src and src["missing"]:
        minors.append(f"(3) source statements not found: {src['missing']}")
    inv = extra.get("models")
    if inv and inv["deviating"]:
        majors.append(f"(0) models deviating from the assumptions: {inv['deviating']}")
    cap = extra.get("cap")
    if cap and cap["cap_hits"]:
        majors.append(f"(cap) {len(cap['cap_hits'])} ik tables reach the tool's resample cap "
                      "(not reproduced by the module)")
    if cap and (cap["nonuniform"] or cap["with_nan"] or cap["errors"]):
        minors.append(f"(cap) ik tables the module refuses or that fail to decode: non-uniform "
                      f"{len(cap['nonuniform'])}, non-finite {len(cap['with_nan'])}, decode errors "
                      f"{len(cap['errors'])} (documented: kinematics_from_ik raises)")
    return blockers, majors, minors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--subject", default="AB06")
    ap.add_argument("--trials", nargs="*", help="MODE:STEM or SUBJ:MODE:STEM")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--speed-frames", type=int, default=3000)
    ap.add_argument("--speed-repeats", type=int, default=5)
    ap.add_argument("--osim-src", default=SRC_DEFAULT,
                    help="directory with the fetched opensim-core 4.5.2 / Simbody 3.8 sources")
    ap.add_argument("--no-models", action="store_true", help="skip the 22-model inventory (0)")
    ap.add_argument("--no-cap-scan", action="store_true", help="skip the resample-cap scan")
    ap.add_argument("--speed-only", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    log = []

    def say(s=""):
        print(s, flush=True)
        log.append(s)

    if a.speed_only:
        tr = next(x for x in default_trials(a.subject) if x[1] == "ramp")
        speed_check(say, tr + (a.out,), a.speed_frames, a.speed_repeats)
        return 0
    trials = default_trials(a.subject) if not a.trials else [
        tuple(s.split(":")) if s.count(":") == 2 else (a.subject,) + tuple(s.split(":"))
        for s in a.trials]
    jobs = [tuple(tr) + (a.out,) for tr in trials]
    say(f"verify_physics_idtool: {len(jobs)} trials {[j[:3] for j in jobs]}, out {a.out}")
    tic = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(max(1, min(a.jobs, len(jobs)))) as pool:
        results = pool.map(trial_job, jobs, chunksize=1)
    for r in results:
        for s in r["lines"]:
            say(s)
    say(f"trial workers done in {time.perf_counter() - tic:.0f} s")
    extra = {}
    say("(3) opensim-core 4.5.2 / Simbody 3.8 statements (installed: opensim 4.5.2 conda-forge)")
    extra["source"] = source_facts(say, a.osim_src)
    ramp = next((j for j in jobs if j[1] == "ramp"), jobs[0])
    extra["speed"] = speed_check(say, ramp, a.speed_frames, a.speed_repeats)
    if not a.no_cap_scan:
        extra["cap"] = cap_scan(say, a.out)
    if not a.no_models:
        extra["models"] = model_inventory(say)
    blockers, majors, minors = verdict(results, extra)
    say("VERDICT: " + ("PASS" if not blockers and not majors else "FAIL")
        + f" ({len(blockers)} blocker, {len(majors)} major, {len(minors)} minor)")
    for s in blockers:
        say("  BLOCKER " + s)
    for s in majors:
        say("  MAJOR   " + s)
    for s in minors:
        say("  MINOR   " + s)
    summary = dict(results=[{k: v for k, v in r.items() if k != "lines"} for r in results],
                   extra=extra, blockers=blockers, majors=majors, minors=minors)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(os.path.join(a.out, "report.txt"), "w") as f:
        f.write("\n".join(log) + "\n")
    return 0 if not blockers and not majors else 1


if __name__ == "__main__":
    sys.exit(main())
