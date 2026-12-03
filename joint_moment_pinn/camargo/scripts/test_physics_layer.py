#!/usr/bin/env python3
"""Tests of physics_layer.py.  Run from the scripts directory, isolated, in camargo_osim:

    python -I test_physics_layer.py [--only T0,T1,T2,T3,T4] [--out DIR] [--seed N]

T0 model survey: all 22 subject models load; ForceSet content (what is removed, what is kept),
   constraints, controllers, contact geometry, locked coordinates, coordinate and U order.
T1 exactness: random states (q uniform within the coordinate ranges; realistic and large qd,
   qdd).  A load on calcn_r is added to a fresh model whose muscles are disabled as
   forces_to_exclude=Muscles does (setAppliesForce false), and OpenSim's InverseDynamicsSolver
   is re-run.  Variants: (a) PrescribedForce, constant force + torque at the body origin;
   (b) PrescribedForce, force + torque at a constant ground point >= 2 m from the foot
   (w from wrench_at_ref); (c) ExternalForce with a Storage data source, force and point in
   ground, no torque, i.e. the dataset's createExternalLoads.m configuration.  Required:
   |tau_osim - (tau0 + B @ w)| <= 1e-8 N m (N) for all 23 coordinates.  States, accelerations
   and the output go through OpenSim's Coordinate API, not physics_layer's slot map.
T2 ID-tool fidelity: the raw ik table is written to a .mot (inDegrees=yes, %.17g) and run
   through opensim.InverseDynamicsTool (6 Hz, Muscles excluded, no external loads, time range =
   whole trial).  Its output is compared with tau0 frame by frame (whole trial and without the
   first/last 0.5 s); required RMS(diff)/RMS(signal) < 0.1 % for hip_flexion_r, knee_angle_r,
   ankle_angle_r, pelvis_ty, pelvis_tx.  The kinematics are compared with OpenSim's own
   Storage.pad / lowpassIIR / GCVSplineSet(5) chain, and the tool output with plausible
   alternative pipelines (one-frame shift, other filters/padding, other derivatives) to show
   that the comparison is sensitive to each choice.
T3 static sanity: default (upright) pose, qd = qdd = 0: pelvis_ty = +m |g|, small leg moments,
   B[pelvis_ty] = [0, -1, 0, 0, 0, 0] (and tx, tz alike), B rows of the left leg exactly 0.
T4 closure on measured data (treadmill, no plate assignment needed): tau0 + B @ w with w from
   the Treadmill_R plate (force at its COP, no free moment), followed by the authors' 6 Hz
   post-filter (RUN_OSIM.m:33, Filter.m), against the released id table.
The exit status is 1 if any check fails.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import opensim as osim  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402

from physics_layer import (PhysicsModel, TARGETS, load_table, opensim_lowpass_iir,  # noqa: E402
                           opensim_pad, tau_from_wrench, wrench_at_ref)

RAW = "/path/to/pinn_feasibility/camargo_raw/extract"
SCRATCH = ("/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/"
           "bd10f5e8-12ec-461b-bca9-3690b9a0c708/scratchpad/physics_layer_v2")
REF_SUBJECT = "AB06"
T2_TRIALS = [("ramp", "ramp_2_r_03_01"), ("treadmill", "treadmill_01_01")]
T2_REPORT = ["hip_flexion_r", "knee_angle_r", "ankle_angle_r", "pelvis_ty", "pelvis_tx"]
T4_TRIALS = [("AB06", "treadmill_01_01"), ("AB09", "treadmill_01_01")]
EDGE = 0.5  # s excluded at both trial ends where stated
FAILURES = []


def check(ok, what):
    print(f"    [{'PASS' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILURES.append(what)


def rms(x, axis=0):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def subject_paths(subj):
    """(date directory with the mode folders, .osim path); both discovered by listing."""
    base = os.path.join(RAW, subj, subj)
    dates = [d for d in sorted(os.listdir(base))
             if d != "osimxml" and os.path.isdir(os.path.join(base, d))]
    if len(dates) != 1:
        raise RuntimeError(f"{subj}: expected one date directory, found {dates}")
    xml = os.path.join(base, "osimxml")
    osims = [f for f in sorted(os.listdir(xml)) if f.lower().endswith(".osim")]
    pick = [f for f in osims if f.lower() == subj.lower() + ".osim"] or osims
    if len(pick) != 1:
        raise RuntimeError(f"{subj}: cannot choose the model among {osims}")
    return os.path.join(base, dates[0]), os.path.join(xml, pick[0])


# ------------------------------------------------------------------------------------------
# T0
# ------------------------------------------------------------------------------------------
def test_t0(ref):
    print("T0 model survey: all subject models")
    subjects = sorted(d for d in os.listdir(RAW) if d.startswith("AB"))
    bad = []
    masses = {}
    for subj in subjects:
        _, path = subject_paths(subj)
        pm = PhysicsModel(path)
        m = pm._model
        extra = dict(constraints=m.getConstraintSet().getSize(),
                     controllers=m.getControllerSet().getSize(),
                     contact=m.getContactGeometrySet().getSize(),
                     probes=m.getProbeSet().getSize())
        same = (pm.coord_names == ref.coord_names and pm.u_order == ref.u_order
                and np.array_equal(pm.rotational, ref.rotational))
        ok = (same and not pm.kept_forces and pm.removed_forces == {"Thelen2003Muscle": 92}
              and not pm.locked and not any(extra.values())
              and np.allclose(pm.g, [0.0, -9.80665, 0.0], rtol=0, atol=1e-12))
        masses[subj] = pm.mass
        if not ok:
            bad.append(subj)
        print(f"    {subj} {os.path.basename(path):10s} mass {pm.mass:8.4f} kg  removed "
              f"{pm.removed_forces}  kept {pm.kept_forces or 'none'}  locked "
              f"{pm.locked or 'none'}  {extra}  same order {same}")
    check(not bad, f"T0 {len(subjects)} models: only 92 Thelen2003Muscle in the ForceSet, no "
                   f"constraint/controller/contact/probe, no locked coordinate, same coordinate "
                   f"and U order, g = (0, -9.80665, 0) (bad: {bad or 'none'})")
    print(f"    U (multibody-tree) order: {ref.u_order}")
    return masses


# ------------------------------------------------------------------------------------------
# T1
# ------------------------------------------------------------------------------------------
def model_with_load(osim_path, variant, F, M, point):
    """Fresh model + one load on calcn_r; muscles disabled as DynamicsTool does."""
    m = osim.Model(osim_path)
    body = m.getBodySet().get("calcn_r")
    keep = []
    if variant in ("origin", "ground point"):
        pf = osim.PrescribedForce("ext_calcn_r", body)
        pf.set_forceIsGlobal(True)  # force and torque expressed in ground
        pf.setForceFunctions(*(osim.Constant(float(v)) for v in F))
        pf.setTorqueFunctions(*(osim.Constant(float(v)) for v in M))
        if variant == "ground point":  # point of application expressed in ground
            pf.set_pointIsGlobal(True)
            pf.setPointFunctions(*(osim.Constant(float(v)) for v in point))
        m.addForce(pf)
    elif variant == "ExternalForce":
        sto = osim.Storage()
        labels = osim.ArrayStr()
        for c in ("time", "ext_vx", "ext_vy", "ext_vz", "ext_px", "ext_py", "ext_pz"):
            labels.append(c)
        sto.setColumnLabels(labels)
        for tk in np.linspace(0.0, 1.0, 11):
            row = osim.Vector(6, 0.0)
            for j, v in enumerate(np.concatenate([F, point])):
                row.set(j, float(v))
            sto.append(float(tk), row)
        ef = osim.ExternalForce(sto, "ext_v", "ext_p", "", "calcn_r", "ground", "ground")
        ef.setName("ext_calcn_r")
        m.addForce(ef)
        keep.append(sto)  # ExternalForce keeps a reference to its data source
    else:
        raise ValueError(variant)
    s = m.initSystem()
    for mus in m.updMuscles():  # DynamicsTool::disableModelForces for "Muscles"
        mus.setAppliesForce(s, False)
    return m, s, keep


def solve_with_coordinate_api(m, s, q, qd, qdd, time_s=0.5):
    """InverseDynamicsSolver through OpenSim's coordinate <-> state mapping; tau in model order."""
    cs = m.getCoordinateSet()
    n = cs.getSize()
    s.setTime(time_s)
    for i in range(n):
        cs.get(i).setValue(s, float(q[i]), False)
        cs.get(i).setSpeedValue(s, float(qdd[i]))
    udot = osim.Vector(s.getU())  # qdd in State U order
    for i in range(n):
        cs.get(i).setSpeedValue(s, float(qd[i]))
    tau_u = osim.InverseDynamicsSolver(m).solve(s, udot)
    u_keep = osim.Vector(s.getU())
    s.setU(tau_u)  # read tau back per coordinate through the same mapping
    tau = np.array([cs.get(i).getSpeedValue(s) for i in range(n)])
    s.setU(u_keep)
    return tau


def random_states(pm, rng, n_real, n_large):
    lo, hi = pm.range[:, 0], pm.range[:, 1]
    rot = pm.rotational
    n = n_real + n_large
    q = rng.uniform(lo, hi, (n, pm.nq))
    sd_qd = np.where(rot, 3.0, 1.5)      # realistic: rad/s, m/s
    sd_qdd = np.where(rot, 30.0, 10.0)   # realistic: rad/s^2, m/s^2
    scale_qd = np.r_[np.ones(n_real), np.full(n_large, 7.0)][:, None]     # large: ~20 rad/s
    scale_qdd = np.r_[np.ones(n_real), np.full(n_large, 30.0)][:, None]   # large: ~900 rad/s^2
    qd = rng.normal(0.0, 1.0, (n, pm.nq)) * sd_qd * scale_qd
    qdd = rng.normal(0.0, 1.0, (n, pm.nq)) * sd_qdd * scale_qdd
    return q, qd, qdd


def test_t1(pm, rng, n_models=4, n_real=4, n_large=4):
    print("T1 exactness: OpenSim ID with a load on calcn_r == tau0 + B @ w")
    off = [n for n in pm.coord_names if n.endswith("_l") or n.startswith("lumbar")
           or n == "mtp_angle_r"]
    off_idx = [pm.coord_names.index(n) for n in off]
    results = {}
    zero_rows_ok = True
    for variant in ("origin", "ground point", "ExternalForce"):
        errs, wrong, ext, tot, dmin, qdmax, qddmax = [], [], [], [], [], [], []
        for _ in range(n_models):
            q, qd, qdd = random_states(pm, rng, n_real, n_large)
            tau0, B, p_ref = pm.tau0_B(q, qd, qdd)
            zero_rows_ok &= bool(np.all(B[:, off_idx, :] == 0.0))
            F = rng.normal(0.0, 500.0, 3)
            M = rng.normal(0.0, 50.0, 3) if variant != "ExternalForce" else np.zeros(3)
            point = None
            if variant != "origin":  # constant ground point >= 2 m from every foot position
                for _try in range(1000):
                    u = rng.normal(size=3)
                    point = p_ref.mean(0) + u / np.linalg.norm(u) * rng.uniform(3.0, 6.0)
                    if np.linalg.norm(p_ref - point, axis=1).min() >= 2.0:
                        break
                dmin.append(np.linalg.norm(p_ref - point, axis=1).min())
            m, s, keep = model_with_load(pm.osim_path, variant, F, M, point)
            tau_osim = np.array([solve_with_coordinate_api(m, s, q[k], qd[k], qdd[k])
                                 for k in range(q.shape[0])])
            if variant == "origin":
                w = np.tile(np.concatenate([F, M]), (q.shape[0], 1))
            else:
                w = wrench_at_ref(F, point, M, p_ref)
            pred = tau_from_wrench(tau0, B, w)
            pred_method = pm.tau_with_wrench(q, qd, qdd, w)
            errs.append(max(np.abs(tau_osim - pred).max(), np.abs(tau_osim - pred_method).max()))
            wrong.append(np.abs(tau_osim - (tau0 - (pred - tau0))).max())  # sign flipped
            ext.append(np.abs(pred - tau0).max())
            tot.append(np.abs(tau_osim).max())
            qdmax.append(np.abs(qd).max())
            qddmax.append(np.abs(qdd).max())
            del m, s, keep
        err = max(errs)
        results[variant] = err
        nst = n_models * (n_real + n_large)
        far = f", point >= {min(dmin):.2f} m from calcn_r" if dmin else ""
        print(f"  {variant:13s}: {n_models} loads x {n_real + n_large} states = {nst} states "
              f"(max |qd| {max(qdmax):.0f}, max |qdd| {max(qddmax):.0f}{far}): max |tau_osim - "
              f"(tau0 + B w)| = {err:.2e}; with B sign flipped {min(wrong):.0f}..{max(wrong):.0f}"
              f" (max |B w| = {max(ext):.0f}, max |tau| = {max(tot):.0f})")
        check(err <= 1e-8, f"T1 {variant}: error {err:.2e} <= 1e-8 N m, all 23 coordinates")
    check(zero_rows_ok, f"T1 B rows exactly 0 at all random states for the {len(off)} off-path "
                        f"coordinates ({', '.join(off)})")
    return results


# ------------------------------------------------------------------------------------------
# T2
# ------------------------------------------------------------------------------------------
def write_mot(df, path, names):
    t = df["Header"].to_numpy(float)
    cols = [c for c in names if c in df.columns]
    data = np.column_stack([t] + [df[c].to_numpy(float) for c in cols])
    with open(path, "w") as f:
        f.write(f"{os.path.basename(path)}\nversion=1\nnRows={len(t)}\n"
                f"nColumns={len(cols) + 1}\ninDegrees=yes\nendheader\n")
        f.write("time\t" + "\t".join(cols) + "\n")
        np.savetxt(f, data, fmt="%.17g", delimiter="\t")


def run_id_tool(osim_path, mot, out_dir, name, t0, t1, cutoff=6.0):
    tool = osim.InverseDynamicsTool()
    tool.setName(name)
    tool.setModelFileName(osim_path)
    tool.setCoordinatesFileName(mot)
    tool.setLowpassCutoffFrequency(cutoff)
    tool.setStartTime(t0)
    tool.setEndTime(t1)
    excl = osim.ArrayStr()
    excl.append("Muscles")
    tool.setExcludedForces(excl)
    tool.setExternalLoadsFileName("")
    tool.setResultsDir(out_dir)
    tool.setOutputGenForceFileName(f"{name}_id.sto")
    setup = os.path.join(out_dir, f"{name}_idsetup.xml")
    tool.printToXML(setup)
    tic = time.perf_counter()
    osim.InverseDynamicsTool(setup).run()  # the tool changes cwd to the setup's directory
    return os.path.join(out_dir, f"{name}_id.sto"), time.perf_counter() - tic


def read_sto(path):
    with open(path) as f:
        lines = f.readlines()
    k = next(i for i, line in enumerate(lines) if line.strip().lower() == "endheader")
    labels = lines[k + 1].split()
    return labels, np.loadtxt(lines[k + 2:], ndmin=2)


def native_kinematics(osim_path, mot, names, times, cutoff=6.0):
    """OpenSim's own chain: Storage.pad(N/2), lowpassIIR, deg->rad, GCVSplineSet(5)."""
    m = osim.Model(osim_path)
    m.initSystem()
    sto = osim.Storage(mot)
    sto.pad(sto.getSize() // 2)
    sto.lowpassIIR(cutoff)
    m.getSimbodyEngine().convertDegreesToRadians(sto)
    spl = osim.GCVSplineSet(5, sto)
    idx = [spl.getIndex(n) for n in names]
    out = np.empty((3, len(times), len(names)))
    for d in range(3):
        for j, ix in enumerate(idx):
            out[d, :, j] = [spl.evaluate(ix, d, float(t)) for t in times]
    return out


def alt_kinematics(pm, df, variant, fc=6.0):
    """Plausible but different pipelines, for the T2 sensitivity table."""
    t = df["Header"].to_numpy(float)
    n = t.size
    dt = (t[-1] - t[0]) / (n - 1)
    x = np.column_stack([np.deg2rad(df[c].to_numpy(float)) if pm.rotational[i]
                         else df[c].to_numpy(float) for i, c in enumerate(pm.coord_names)])
    npad = n // 2
    tp = opensim_pad(t, npad)
    z = np.zeros(pm.nq)
    natural = ([(3, z), (4, z)], [(3, z), (4, z)])
    b3, a3 = butter(3, 2 * fc * dt)
    if variant == "scipy filtfilt butter(3), no N/2 pad":
        tp, xp = t, filtfilt(b3, a3, x, axis=0)
    elif variant == "N/2 pad + scipy filtfilt butter(3) (other IIR start-up)":
        xp = filtfilt(b3, a3, opensim_pad(x, npad), axis=0)
    elif variant == "N/2 pad + filtfilt butter(2) (4th order)":
        b2, a2 = butter(2, 2 * fc * dt)
        xp = filtfilt(b2, a2, opensim_pad(x, npad), axis=0)
    elif variant in ("cubic spline derivatives", "finite differences", "quintic not-a-knot"):
        xp = opensim_lowpass_iir(opensim_pad(x, npad), dt, fc)
    else:
        raise ValueError(variant)
    if variant == "cubic spline derivatives":
        spl = make_interp_spline(tp, xp, k=3, bc_type="natural", axis=0)
        return spl(t), spl(t, nu=1), spl(t, nu=2)
    if variant == "finite differences":
        sl = slice(npad, npad + n)
        v = np.gradient(xp, dt, axis=0)
        acc = np.gradient(v, dt, axis=0)
        return xp[sl], v[sl], acc[sl]
    if variant == "quintic not-a-knot":
        spl = make_interp_spline(tp, xp, k=5, axis=0)
        return spl(t), spl(t, nu=1), spl(t, nu=2)
    spl = make_interp_spline(tp, xp, k=5, bc_type=natural, axis=0)
    return spl(t), spl(t, nu=1), spl(t, nu=2)


def test_t2(pm, root, out_dir):
    print("T2 ID-tool fidelity: opensim.InverseDynamicsTool (6 Hz, Muscles excluded, no loads) vs tau0")
    summary = {}
    for mode, trial in T2_TRIALS:
        df = load_table(f"{root}/{mode}/ik/{trial}.mat")
        mot = os.path.join(out_dir, f"{trial}.mot")
        write_mot(df, mot, pm.coord_names)
        t_raw = df["Header"].to_numpy(float)
        sto, t_tool = run_id_tool(pm.osim_path, mot, out_dir, trial, t_raw[0], t_raw[-1])
        labels, tab = read_sto(sto)
        r = pm.run_ik_table(df, 6.0)
        t, tau0 = r["t"], r["tau0"]
        dt = (t[-1] - t[0]) / (t.size - 1)
        ttool = tab[:, labels.index("time")]
        idx = np.rint((ttool - t[0]) / dt).astype(int)
        ok_t = (np.all((idx >= 0) & (idx < t.size)) and np.max(np.abs(ttool - t[idx])) < 1e-6
                and np.array_equal(idx, np.arange(t.size)))
        n_pipe = r["time_kinematics"] + r["time_dynamics"]
        print(f"  {trial}: time range {t[0]:.3f} .. {t[-1]:.3f} s (whole trial, {t.size} frames)"
              f"; tool {tab.shape[0]} frames in {t_tool:.2f} s; pipeline {n_pipe:.2f} s "
              f"(kinematics {r['time_kinematics'] / t.size * 1e6:.1f} + tau0_B "
              f"{r['time_dynamics'] / t.size * 1e6:.1f} us/frame); max |t_tool - t| = "
              f"{np.max(np.abs(ttool - t[idx])):.1e} s")
        check(ok_t and tab.shape[0] == t.size, f"T2 {trial}: same {t.size} frames and times")
        inner = (t[idx] >= t[0] + EDGE) & (t[idx] <= t[-1] - EDGE)
        rel, rel_in, maxabs, maxabs_in, refs = {}, {}, {}, {}, {}
        for i, name in enumerate(pm.coord_names):
            col = name + ("_moment" if pm.rotational[i] else "_force")
            ref = tab[:, labels.index(col)]
            d = tau0[idx, i] - ref
            refs[name] = ref
            maxabs[name], maxabs_in[name] = np.abs(d).max(), np.abs(d[inner]).max()
            rel[name] = rms(d) / max(rms(ref), 1e-12)
            rel_in[name] = rms(d[inner]) / max(rms(ref[inner]), 1e-12)
        print("    coordinate        RMS(diff)/RMS(signal)  max|diff|          RMS signal  "
              "| without first/last 0.5 s")
        for name in T2_REPORT:
            u = "N m" if pm.rotational[pm.coord_names.index(name)] else "N  "
            print(f"    {name:16s}  {rel[name]:.2e}               {maxabs[name]:.2e} {u}     "
                  f"{rms(refs[name]):8.2f}    | {rel_in[name]:.2e}, max {maxabs_in[name]:.2e}")
        worst = max(rel, key=rel.get)
        print(f"    all 23: max|diff| = {max(maxabs.values()):.2e} "
              f"({max(maxabs, key=maxabs.get)}); worst relative {rel[worst]:.2e} ({worst})")
        check(all(rel[n] < 1e-3 for n in T2_REPORT),
              f"T2 {trial}: RMS(diff)/RMS(signal) < 0.1 % for {', '.join(T2_REPORT)}")
        # kinematics against OpenSim's own pad/filter/spline chain
        step = 1 if t.size <= 5000 else 7
        sel = np.arange(0, t.size, step)
        nat = native_kinematics(pm.osim_path, mot, pm.coord_names, t[sel])
        kin = [r["q"][sel], r["qd"][sel], r["qdd"][sel]]
        dk = [np.abs(kin[d] - nat[d]).max() for d in range(3)]
        rk = [np.abs(kin[d] - nat[d]).max() / rms(nat[d].ravel()) for d in range(3)]
        print(f"    kinematics vs OpenSim Storage/GCVSplineSet ({sel.size} frames): max|diff| "
              f"q {dk[0]:.1e} rad, qd {dk[1]:.1e} rad/s, qdd {dk[2]:.1e} rad/s^2 "
              f"(relative to RMS: {rk[0]:.1e}, {rk[1]:.1e}, {rk[2]:.1e})")
        check(max(rk) < 1e-6, f"T2 {trial}: kinematics match OpenSim's chain to < 1e-6 relative")
        # sensitivity of the comparison to each processing choice (ramp trial only)
        if mode == "ramp":
            jt = [pm.coord_names.index(n) for n in TARGETS]
            tool_t = np.column_stack([refs[n] for n in TARGETS])

            def relrow(mine, sl=slice(None)):
                d = mine[sl] - tool_t[sl]
                return [rms(d[:, k]) / rms(tool_t[sl][:, k]) for k in range(3)]

            print("    sensitivity, RMS(diff)/RMS(tool) without first/last 0.5 s for hip / knee "
                  "/ ankle:")
            print("      this pipeline                                           "
                  + " / ".join(f"{v:.1e}" for v in relrow(tau0[:, jt], inner)))
            for sh in (1, -1):
                mine = np.roll(tau0[:, jt], sh, axis=0)
                print(f"      tau0 shifted by {sh:+d} frame                                 "
                      + " / ".join(f"{v:.1e}" for v in relrow(mine, inner)))
            for variant in ("scipy filtfilt butter(3), no N/2 pad",
                            "N/2 pad + scipy filtfilt butter(3) (other IIR start-up)",
                            "N/2 pad + filtfilt butter(2) (4th order)",
                            "quintic not-a-knot", "cubic spline derivatives",
                            "finite differences"):
                qa, qda, qdda = alt_kinematics(pm, df, variant)
                ta, _, _ = pm.tau0_B(qa, qda, qdda)
                print(f"      {variant:56s}  " + " / ".join(f"{v:.1e}"
                                                         for v in relrow(ta[:, jt], inner)))
        summary[trial] = dict(rel=rel, maxabs=maxabs, kin=dk)
    return summary


# ------------------------------------------------------------------------------------------
# T3
# ------------------------------------------------------------------------------------------
def test_t3(pm):
    print("T3 static sanity: default upright pose (all coordinates 0, pelvis_ty = 0.95 m), "
          "qd = qdd = 0")
    q = np.zeros(pm.nq)
    q[pm.coord_names.index("pelvis_ty")] = 0.95
    tau0, B, p_ref = pm.tau0_B(q, np.zeros(pm.nq), np.zeros(pm.nq))
    tau0, B = tau0[0], B[0]
    g = np.linalg.norm(pm.g)
    ci = pm.coord_names.index
    ty = tau0[ci("pelvis_ty")]
    print(f"    pelvis_ty_force = {ty:+.4f} N; m |g| = {pm.mass:.4f} kg x {g} = {pm.mass * g:.4f} N"
          f" (positive: tau = -G, the pelvis_ty actuator must push the body up against gravity)")
    print(f"    pelvis_tx_force = {tau0[ci('pelvis_tx')]:+.2e} N, pelvis_tz_force = "
          f"{tau0[ci('pelvis_tz')]:+.2e} N")
    for name in ("hip_flexion_r", "knee_angle_r", "ankle_angle_r", "hip_flexion_l",
                 "lumbar_extension", "pelvis_tilt"):
        print(f"    {name:16s} = {tau0[ci(name)]:+8.3f} N m")
    check(abs(ty - pm.mass * g) < 1e-9 * pm.mass * g, "T3 pelvis_ty_force = +m |g|")
    legs = [abs(tau0[ci(n)]) for n in TARGETS]
    check(max(legs) < 5.0, f"T3 right-leg sagittal moments small (max {max(legs):.2f} N m < 5)")
    for name, row in (("pelvis_tx", [-1, 0, 0, 0, 0, 0]), ("pelvis_ty", [0, -1, 0, 0, 0, 0]),
                      ("pelvis_tz", [0, 0, -1, 0, 0, 0])):
        dev = np.abs(B[ci(name)] - np.array(row, float)).max()
        print(f"    B[{name}] = {np.array2string(B[ci(name)], precision=3, suppress_small=True)}"
              f"  (max deviation from {row}: {dev:.1e})")
        check(dev <= 1e-12, f"T3 B[{name}] == {row} (an external force along the axis lowers "
                            f"the generalised force one for one)")
    left = [n for n in pm.coord_names if n.endswith("_l")]
    check(all(np.all(B[ci(n)] == 0.0) for n in left),
          f"T3 B rows exactly 0 for the {len(left)} left-leg coordinates")
    for name in TARGETS:
        print(f"    B[{name:13s}] = {np.array2string(B[ci(name)], precision=4, suppress_small=True)}"
              f"  (columns Fx Fy Fz Mx My Mz; force columns in m)")
    # moment rows are minus the joint axis in ground: |B[joint, M]| = 1 for hinge-like joints
    for name in TARGETS:
        check(abs(np.linalg.norm(B[ci(name), 3:6]) - 1.0) < 1e-12,
              f"T3 |B[{name}, M]| = 1 (minus the unit joint axis)")
    print(f"    p_ref (calcn_r origin) = {np.round(p_ref[0], 4)} m")


# ------------------------------------------------------------------------------------------
# T4
# ------------------------------------------------------------------------------------------
def vicon_filter(x, fc, dt):
    """Camargo Filter.m: butter(2, k fc 2 dt), k = (sqrt(2)-1)^-0.25, MATLAB-style filtfilt."""
    k = (np.sqrt(2.0) - 1.0) ** -0.25
    b, a = butter(2, k * fc * 2.0 * dt)
    return filtfilt(b, a, x, axis=0, padlen=6)


def test_t4(pm_ref):
    print("T4 closure on measured data: filt6(tau0 + B w_Treadmill_R) vs the released id")
    out = {}
    for subj, trial in T4_TRIALS:
        root, osim_path = subject_paths(subj)
        pm = pm_ref if os.path.abspath(osim_path) == pm_ref.osim_path else PhysicsModel(osim_path)
        ik = load_table(f"{root}/treadmill/ik/{trial}.mat")
        fp = load_table(f"{root}/treadmill/fp/{trial}.mat")
        idt = load_table(f"{root}/treadmill/id/{trial}.mat")
        r = pm.run_ik_table(ik, 6.0)
        t = r["t"]
        dt = (t[-1] - t[0]) / (t.size - 1)
        tf = fp["Header"].to_numpy(float)
        j = np.clip(np.searchsorted(tf, t), 1, tf.size - 1)
        jn = np.where(np.abs(tf[j - 1] - t) < np.abs(tf[j] - t), j - 1, j)
        F = np.column_stack([np.interp(t, tf, fp[f"Treadmill_R_v{a}"].to_numpy(float)) for a in "xyz"])
        cop = np.column_stack([np.interp(t, tf, fp[f"Treadmill_R_p{a}"].to_numpy(float)) for a in "xyz"])
        w = wrench_at_ref(F, cop, 0.0, r["p_ref"])
        tau = tau_from_wrench(r["tau0"], r["B"], w)
        tau_wrong = tau_from_wrench(r["tau0"], -r["B"], w)
        th = idt["Header"].to_numpy(float)
        k = np.rint((th - t[0]) / dt).astype(int)
        okk = (k >= 0) & (k < t.size)
        print(f"  {subj} {trial}: {t.size} ik frames {t[0]:.3f} .. {t[-1]:.3f} s; id {th.size} "
              f"frames, max |t_id - t_ik| {np.max(np.abs(th[okk] - t[k[okk]])):.1e} s; "
              f"max |t_fp - t_ik| (nearest fp sample) {np.max(np.abs(tf[jn] - t)):.1e} s; "
              f"model mass {pm.mass:.3f} kg")
        swing = F[:, 1] < 5.0
        for name in TARGETS:
            i = pm.coord_names.index(name)
            ref = np.full(t.size, np.nan)
            ref[k[okk]] = idt[name + "_moment"].to_numpy(float)[okk]
            sel = np.isfinite(ref) & (t >= t[0] + EDGE) & (t <= t[-1] - EDGE)
            rows = {"filt6(tau0 + B w)  [authors' pipeline]": vicon_filter(tau[:, i], 6.0, dt),
                    "tau0 + B w, no post-filter": tau[:, i],
                    "filt6(tau0 - B w)  [B sign flipped]": vicon_filter(tau_wrong[:, i], 6.0, dt)}
            print(f"    {name:14s} (RMS released {rms(ref[sel]):6.2f} N m, {sel.sum()} frames)")
            for label, x in rows.items():
                e = x[sel] - ref[sel]
                es = x[sel & swing] - ref[sel & swing]
                print(f"      {label:40s} RMSE {rms(e):9.4f}  max {np.abs(e).max():9.4f} N m"
                      f"  | right swing (Fy < 5 N) RMSE {rms(es):8.4f}")
            e = vicon_filter(tau[:, i], 6.0, dt)[sel] - ref[sel]
            out[(subj, name)] = rms(e)
            check(rms(e) <= 0.01 * rms(ref[sel]),
                  f"T4 {subj} {name}: filt6(tau0 + B w) RMSE {rms(e):.4f} N m <= 1 % of RMS "
                  f"released {rms(ref[sel]):.2f}")
    return out


# ------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="T0,T1,T2,T3,T4", help="comma-separated subset of tests")
    ap.add_argument("--out", default=SCRATCH, help="directory for the .mot/.sto/.xml files")
    ap.add_argument("--seed", type=int, default=20261020)
    a = ap.parse_args()
    tests = {s.strip().upper() for s in a.only.split(",")}
    os.makedirs(a.out, exist_ok=True)
    osim.Logger.setLevelString("Error")
    root, osim_path = subject_paths(REF_SUBJECT)
    tic = time.perf_counter()
    pm = PhysicsModel(osim_path)
    print(f"PhysicsModel({os.path.basename(osim_path)}): {pm.nq} coordinates, mass {pm.mass:.4f} "
          f"kg, g {pm.g.tolist()}, removed {pm.removed_forces}, kept {pm.kept_forces or 'none'}, "
          f"locked {pm.locked or 'none'} ({time.perf_counter() - tic:.2f} s)")
    print(f"target_idx {pm.target_idx}")
    rng = np.random.default_rng(a.seed)
    if "T0" in tests:
        test_t0(pm)
    if "T1" in tests:
        test_t1(pm, rng)
    if "T2" in tests:
        test_t2(pm, root, a.out)
    if "T3" in tests:
        test_t3(pm)
    if "T4" in tests:
        test_t4(pm)
    print(f"{'FAILED: ' + '; '.join(FAILURES) if FAILURES else 'ALL CHECKS PASSED'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
