#!/usr/bin/env python3
"""Independent verifier v5 (2026-10-20) of physics_layer.PhysicsModel:  tau = tau0 + B @ w.

    python -I verify_physics_exact.py [--only m,a,b,t,d,e,f,g,h,i,r,s] [--out DIR] [--jobs N] [--seed N]
                                       [--npz-subjects AB06[,AB09,...]] [--plates sample|all]
Full run (default sections, AB06 npz): ~90 s with 8 workers, 120 checks.

Written from scratch by the v5 verifier.  The v4 file it replaces is kept at
/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/bd10f5e8-12ec-461b-bca9-3690b9a0c708/scratchpad/
verify_exact_v5/verify_physics_exact.prev_v4_backup.py.

physics_layer is imported only as the code under test; no reference below uses its Q/U slot map,
its calcFrameJacobian call, wrench_at_ref, its filter or its .mat reader.
References
  FWD   forward dynamics by coordinate NAME (Simbody articulated-body forward dynamics, not the
        inverse-dynamics recursion): fresh model, muscles removed, one CoordinateActuator per
        coordinate (optimal force 1; controls := the module's tau), the external load as a
        PrescribedForce on calcn_r (force, point and torque in ground, PiecewiseLinear in time with
        one knot per test state); realizeAcceleration; every Coordinate.getAccelerationValue must
        equal the qdd the module was given.
  IDN   InverseDynamicsSolver.solve(state, udot) on a fresh model carrying the same PrescribedForce;
        q, u set by Coordinate name; udot and the output mapped through the state-variable paths
        <coordinate path>/speed (the ID tool's createSystemYIndexMap idea).
  FDJ   central differences (Richardson, h = 1e-4) of body poses with q set by name:
        B[i] = -[d p_calcn/d q_i ; vee(dR_calcn/dq_i R^T)];  at rest tau0 = -sum_b m_b g . dc_b/dq;
        mass matrix sum_b m_b Jc^T Jc + Jw^T I_G Jw (Kane).
  TOOL  opensim.InverseDynamicsTool on .mot files written here (%.17g): forces_to_exclude Muscles,
        6 Hz coordinate filter, ExternalForce on calcn_r from an ExternalLoads XML; output matched
        by column label and time.
  OSF   OpenSim's own Storage.pad / lowpassIIR / convertDegreesToRadians / GCVSplineSet(5).
  REL   the released id tables with the authors' loads (all plate samples at the COP, per-trial
        plate sides by the correlateForcePlates.m rule, no free moment) and their 6 Hz output
        post-filter (Filter.m: butter(2, k*2*fc*dt), k = (sqrt2-1)^-1/4, filtfilt).
  Data  .mat tables decoded by mcos_table in a base-python (scipy < 1.17) child of THIS script
        (--decode), cached as npz in OUT/decoded.
Sections
  m  all 22 models: coordinate order (XML, API), locks/clamps/prescribed, constraints, forces,
     controllers, contact geometry, mass, gravity, U (tree) order, target_idx
  a  random states with large qd/qdd (AB06, AB07, AB09): B vs FDJ, p_ref vs the calcn_r origin,
     tau0 + B w vs IDN and FWD (force 0-10 m from calcn_r, free torque, pure torque), gravity and
     mass matrix vs FDJ, exact-zero rows, batch/order independence, sensitivity of each test
  b  force at far ground points (fixed lab point ~10 m away; point moving with the foot) through an
     ExternalForce in the TOOL on a real AB09 stair trajectory; negative controls
  c  pure torque in the TOOL (torque_identifier only); unit joint axes in B's moment columns
  d  signs vs OpenSim: pelvis_ty under an upward force; a vertical force line anterior/posterior of
     hip, knee and ankle in four poses/headings (module vs IDN); AB06 treadmill stance pattern
  e  order: coord_names vs XML/API/ik columns, target_idx, u_order vs state-variable U order, the
     model's tree order, released id and TOOL label order; brute-force IDN by names on a real
     trajectory; negative control without the remap
  f  units: rad vs ik degrees, metres, OSF chain, qd/qdd vs differences of q, p_ref vs the R_Heel
     marker (mm -> m); N m through section r
  g  zero/locked coordinates: data are 0, off-path B rows exactly 0, tau0 rows vs TOOL, ik without
     those columns, a copy of the model with them locked
  h  the CLI on one ik file: keys, shapes, dtypes, finite, equal to the in-process run; --cutoff -1
  i  every AB06 npz: schema, tau_target == tau0[targets] + B @ w_filt within float32 rounding, NaN
     pattern, stored q/qd/qdd/tau0/B/p_ref == a fresh module run on the raw ik (float32), stored B ==
     the module's rows of the target coordinates by name, w_raw moment about the stored p_ref from
     the plate data, w_filt vs OpenSim's own Storage filter per known segment, valid-mask margins
  r  REL closure: filt6(tau0 + B w_authors) vs the released id (AB06 treadmill and level ground,
     AB09 treadmill), with sign-flip probes
  t  the whole AB06 treadmill_01_01 (28612 frames) with the real Treadmill_R plate (force at its COP) through
     the TOOL, no post-filter (tests the long record and the jitter-triggered resample of the tool)
  s  all 22 subjects: a 401-frame real ramp segment with a far force + free torque through the TOOL, 6 random
     states vs IDN/FWD/FDJ each, and the longest ik records vs OpenSim's 100000-sample resample cap
Every check prints PASS / FAIL[severity] / INFO with its numbers; OUT/verify_physics_exact_v5.json
holds them all.  Exit status 1 if a blocker or major check fails.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = "/path/to/pinn_feasibility/camargo_raw/extract"
NPZ_ROOT = "/path/to/pinn_feasibility/camargo_data/npz"
BASE_PY = "python3"   # scipy 1.16: mcos_table works there
DEF_OUT = ("/tmp/claude-1000/-home-jan-warp-Cyprus-mobility/bd10f5e8-12ec-461b-bca9-3690b9a0c708/"
           "scratchpad/verify_exact_v5")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def _decode_child(argv):
    """--decode OUTDIR PATH ...: run under BASE_PY.  One table per file -> OUTDIR/<sha1>.npz."""
    import hashlib
    import numpy as np
    from mcos_table import load_mat_tables
    outdir = argv[0]
    os.makedirs(outdir, exist_ok=True)
    for p in argv[1:]:
        dst = os.path.join(outdir, hashlib.sha1(os.path.abspath(p).encode()).hexdigest()[:24] + ".npz")
        if os.path.exists(dst):
            continue
        tabs = load_mat_tables(p)
        if len(tabs) != 1:
            raise SystemExit(f"{p}: expected one table, got {list(tabs)}")
        (name, df), = tabs.items()
        tmp = dst + f".tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            np.savez(fh, name=np.array(str(name)), columns=np.array([str(c) for c in df.columns]),
                     values=df.to_numpy(dtype=float), src=np.array(os.path.abspath(p)))
        os.replace(tmp, dst)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--decode":
    _decode_child(sys.argv[2:])
    sys.exit(0)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
import xml.etree.ElementTree as ET  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402
from scipy.spatial.transform import Rotation as SRot  # noqa: E402

import physics_layer as PL  # noqa: E402  (code under test)

EXPECTED = ["pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz",
            "hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r", "ankle_angle_r",
            "subtalar_angle_r", "mtp_angle_r", "hip_flexion_l", "hip_adduction_l", "hip_rotation_l",
            "knee_angle_l", "ankle_angle_l", "subtalar_angle_l", "mtp_angle_l", "lumbar_extension",
            "lumbar_bending", "lumbar_rotation"]
TARGETS = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
TARGET_IDX = (6, 9, 10)
ZERO_COORDS = ("mtp_angle_r", "mtp_angle_l", "lumbar_extension", "lumbar_bending", "lumbar_rotation")
OFF_PATH = tuple(n for n in EXPECTED if n.endswith("_l") or n.startswith("lumbar")) + ("mtp_angle_r",)
TRANS = ("pelvis_tx", "pelvis_ty", "pelvis_tz")
EPS32 = float(np.finfo(np.float32).eps)
DECODE_DIR = os.environ.get("VPE5_DECODE_DIR", os.path.join(DEF_OUT, "decoded"))


# ---------------------------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------------------------
def _js(x):
    if isinstance(x, dict):
        return {str(k): _js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, np.ndarray):
        return _js(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else str(x)
    return x


class Report:
    def __init__(self):
        self.items = []

    def check(self, sec, name, ok, detail, severity="blocker", **nums):
        ok = bool(ok)
        self.items.append(dict(section=sec, name=name, ok=ok, severity=None if ok else severity,
                               detail=str(detail), nums=_js(nums)))
        tag = "PASS" if ok else f"FAIL[{severity}]"
        print(f"  [{tag}] ({sec}) {name} -- {detail}", flush=True)
        return ok

    def info(self, sec, name, detail, **nums):
        self.items.append(dict(section=sec, name=name, ok=None, severity="info", detail=str(detail),
                               nums=_js(nums)))
        print(f"  [INFO] ({sec}) {name} -- {detail}", flush=True)


def g3(x):
    return f"{float(x):.3g}"


# ---------------------------------------------------------------------------------------------
# paths and .mat decoding (base-python child of this script)
# ---------------------------------------------------------------------------------------------
def subjects():
    return sorted(d for d in os.listdir(RAW) if d.startswith("AB"))


def subj_root(ab):
    return os.path.join(RAW, ab, ab)


def date_dir(ab):
    root = subj_root(ab)
    ds = [d for d in sorted(os.listdir(root)) if d != "osimxml" and os.path.isdir(os.path.join(root, d))]
    if len(ds) != 1:
        raise RuntimeError(f"{ab}: expected one date directory, got {ds}")
    return os.path.join(root, ds[0])


def model_path(ab):
    d = os.path.join(subj_root(ab), "osimxml")
    hits = [f for f in os.listdir(d) if f.lower() == ab.lower() + ".osim"]
    if len(hits) != 1:
        raise RuntimeError(f"{ab}: model file not found in {d}")
    return os.path.join(d, hits[0])


def mat_path(ab, mode, sensor, stem):
    return os.path.join(date_dir(ab), mode, sensor, stem + ".mat")


def stems(ab, mode):
    d = os.path.join(date_dir(ab), mode, "ik")
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith(".mat"))


def _cache(p):
    return os.path.join(DECODE_DIR, hashlib.sha1(os.path.abspath(p).encode()).hexdigest()[:24] + ".npz")


def decode(paths):
    need = sorted({os.path.abspath(p) for p in paths if not os.path.exists(_cache(p))})
    for k in range(0, len(need), 100):
        subprocess.run([BASE_PY, "-I", os.path.abspath(__file__), "--decode", DECODE_DIR] + need[k:k + 100],
                       cwd=HERE, check=True)


def table(p):
    decode([p])
    with np.load(_cache(p), allow_pickle=False) as z:
        return [str(c) for c in z["columns"]], np.array(z["values"], dtype=float)


def table_df(p):
    cols, vals = table(p)
    return pd.DataFrame(vals, columns=cols)


# ---------------------------------------------------------------------------------------------
# OpenSim reference machinery (by coordinate name)
# ---------------------------------------------------------------------------------------------
def osim_mod():
    import opensim as osim
    osim.Logger.setLevelString("Error")
    return osim


def v3(v):
    return np.array([v.get(0), v.get(1), v.get(2)], dtype=float)


def rotm(R):
    return np.array([[R.get(i, j) for j in range(3)] for i in range(3)], dtype=float)


class RefModel:
    """Fresh OpenSim model (muscles removed = forces_to_exclude Muscles) accessed by name only.

    loads=(knot_times, F (k,3), P (k,3), T (k,3)): PrescribedForce on ref_body, force, point and
    torque in ground, PiecewiseLinear in time.  actuators=True: one CoordinateActuator per
    coordinate (optimal force 1) for forward dynamics.
    """

    def __init__(self, path, loads=None, actuators=False, ref_body="calcn_r"):
        osim = osim_mod()
        self.osim = osim
        m = osim.Model(path)
        fs = m.updForceSet()
        self.n_muscles = 0
        for i in reversed(range(fs.getSize())):
            if osim.Muscle.safeDownCast(fs.get(i)) is not None:
                fs.remove(i)
                self.n_muscles += 1
        self.other_forces = [fs.get(i).getConcreteClassName() for i in range(fs.getSize())]
        self._keep = []
        cs = m.getCoordinateSet()
        self.names = [cs.get(i).getName() for i in range(cs.getSize())]
        if loads is not None:
            tk, F, P, T = loads
            pf = osim.PrescribedForce("verify_load", m.getBodySet().get(ref_body))
            pf.set_pointIsGlobal(True)
            pf.set_forceIsGlobal(True)
            fun = []
            for arr in (F, P, T):
                trip = []
                for j in range(3):
                    f = osim.PiecewiseLinearFunction()
                    for t, v in zip(tk, np.asarray(arr)[:, j]):
                        f.addPoint(float(t), float(v))
                    trip.append(f)
                fun.append(trip)
            pf.setForceFunctions(*fun[0])
            pf.setPointFunctions(*fun[1])
            pf.setTorqueFunctions(*fun[2])
            m.addForce(pf)
            self._keep += [pf] + fun[0] + fun[1] + fun[2]
            self.pf = pf
        self.act_names = []
        if actuators:
            for nme in self.names:
                ca = osim.CoordinateActuator(nme)
                ca.setName("verify_act_" + nme)
                ca.setOptimalForce(1.0)
                ca.setMinControl(-1e30)
                ca.setMaxControl(1e30)
                m.addForce(ca)
                self._keep.append(ca)
                self.act_names.append("verify_act_" + nme)
        self.state = m.initSystem()
        self.model = m
        cs = m.getCoordinateSet()
        self.coords = [cs.get(nme) for nme in self.names]
        self.rotational = np.array([c.getMotionType() == 1 for c in self.coords])
        bs = m.getBodySet()
        self.bodies = [bs.get(i) for i in range(bs.getSize())]
        self.body_names = [b.getName() for b in self.bodies]
        self.body = bs.get(ref_body)
        self.mass = sum(b.getMass() for b in self.bodies)
        self.g = v3(m.getGravity())
        self.uidx, self.qidx = self._yindex()
        self.solver = osim.InverseDynamicsSolver(m) if not actuators else None
        if actuators:
            self._ctrl_map()

    def _yindex(self):
        osim, m, s = self.osim, self.model, self.state
        svn = m.getStateVariableNames()
        alln = [svn.get(i) for i in range(svn.getSize())]
        zero = osim.Vector(len(alln), 0.0)
        qidx, uidx = [], []
        for c in self.coords:
            base = c.getAbsolutePathString()
            for suffix, lst, getter in (("/value", qidx, s.getQ), ("/speed", uidx, s.getU)):
                path = base + suffix
                if path not in alln:
                    raise RuntimeError(f"state variable {path} not found")
                m.setStateVariableValues(s, zero)
                m.setStateVariableValue(s, path, 1.0)
                vec = getter().to_numpy()
                nz = np.flatnonzero(vec)
                if len(nz) != 1 or vec[nz[0]] != 1.0:
                    raise RuntimeError(f"{path} does not map to exactly one slot: {nz}")
                lst.append(int(nz[0]))
        m.setStateVariableValues(s, zero)
        if sorted(uidx) != list(range(len(self.names))) or sorted(qidx) != list(range(len(self.names))):
            raise RuntimeError("state-variable map is not a permutation")
        return np.array(uidx), np.array(qidx)

    def _ctrl_map(self):
        osim, m, s = self.osim, self.model, self.state
        nc = m.getNumControls()
        if nc != len(self.act_names):
            raise RuntimeError(f"{nc} controls for {len(self.act_names)} actuators")
        fs = m.getForceSet()
        self.acts = [osim.ScalarActuator.safeDownCast(fs.get(n)) for n in self.act_names]
        m.realizeVelocity(s)
        v = osim.Vector(nc, 0.0)
        for k in range(nc):
            v.set(k, float(k + 1))
        m.setControls(s, v)
        got = [a.getControl(s) for a in self.acts]
        self.ctrl_idx = [int(round(x)) - 1 for x in got]
        if sorted(self.ctrl_idx) != list(range(nc)):
            raise RuntimeError(f"control map is not a permutation: {got}")

    def set_state(self, t, q, qd=None):
        s = self.state
        s.setTime(float(t))
        for i, c in enumerate(self.coords):
            c.setValue(s, float(q[i]), False)
            if qd is not None:
                c.setSpeedValue(s, float(qd[i]))

    def poses(self, q, bodies):
        self.set_state(0.0, q)
        self.model.realizePosition(self.state)
        out = []
        for b in bodies:
            X = b.getTransformInGround(self.state)
            out.append((v3(X.p()), rotm(X.R())))
        return out

    def origin(self, q, body=None):
        self.set_state(0.0, q)
        self.model.realizePosition(self.state)
        b = self.body if body is None else body
        return v3(b.findStationLocationInGround(self.state, self.osim.Vec3(0.0, 0.0, 0.0)))

    def fd_partials(self, q, bodies, stations, h=1e-4):
        """Partial linear velocities of body stations and partial angular velocities w.r.t. each
        q_i (= u_i here): Richardson-extrapolated central differences of the poses."""
        n = len(q)
        nb = len(bodies)
        Jv = np.zeros((nb, 3, n))
        Jw = np.zeros((nb, 3, n))
        q = np.asarray(q, dtype=float)
        for i in range(n):
            res = []
            for hh in (h, 2.0 * h):
                qp = q.copy()
                qp[i] += hh
                qm = q.copy()
                qm[i] -= hh
                fp_ = self.poses(qp, bodies)
                fm_ = self.poses(qm, bodies)
                dv = np.array([((pp + Rp @ c) - (pm + Rm @ c)) / (2 * hh)
                               for (pp, Rp), (pm, Rm), c in zip(fp_, fm_, stations)])
                dw = np.array([SRot.from_matrix(Rp @ Rm.T).as_rotvec() / (2 * hh)
                               for (pp, Rp), (pm, Rm) in zip(fp_, fm_)])
                res.append((dv, dw))
            (v1, w1), (v2, w2) = res
            Jv[:, :, i] = (4 * v1 - v2) / 3
            Jw[:, :, i] = (4 * w1 - w2) / 3
        return Jv, Jw

    def fd_B(self, q, h=1e-4):
        Jv, Jw = self.fd_partials(q, [self.body], [np.zeros(3)], h)
        return np.concatenate([-Jv[0].T, -Jw[0].T], axis=1)  # (n, 6)

    def kane_rest(self, q, h=1e-4):
        """At rest: tau0 = -sum m g . dc/dq; mass matrix sum m Jc^T Jc + Jw^T I_G Jw."""
        coms = [v3(b.getMassCenter()) for b in self.bodies]
        Jv, Jw = self.fd_partials(q, self.bodies, coms, h)
        pos = self.poses(q, self.bodies)
        n = len(q)
        G = np.zeros(n)
        M = np.zeros((n, n))
        for k, b in enumerate(self.bodies):
            m_ = b.getMass()
            I = b.getInertia()
            mo, pr = v3(I.getMoments()), v3(I.getProducts())
            Ib = np.array([[mo[0], pr[0], pr[1]], [pr[0], mo[1], pr[2]], [pr[1], pr[2], mo[2]]])
            Rg = pos[k][1]
            IG = Rg @ Ib @ Rg.T
            G += m_ * (self.g @ Jv[k])
            M += m_ * Jv[k].T @ Jv[k] + Jw[k].T @ IG @ Jw[k]
        return -G, M

    def idn(self, t, q, qd, qdd):
        osim = self.osim
        self.set_state(t, q, qd)
        udot = osim.Vector(len(q), 0.0)
        for i in range(len(q)):
            udot.set(int(self.uidx[i]), float(qdd[i]))
        out = self.solver.solve(self.state, udot).to_numpy()
        return out[self.uidx]

    def idn_identity_map(self, t, q, qd, qdd):
        """Negative control: pretend U order == CoordinateSet order (no remap)."""
        osim = self.osim
        self.set_state(t, q, qd)
        udot = osim.Vector.createFromMat(np.ascontiguousarray(qdd, dtype=float))
        return self.solver.solve(self.state, udot).to_numpy()

    def fwd(self, t, q, qd, tau):
        osim, m, s = self.osim, self.model, self.state
        self.set_state(t, q, qd)
        m.realizeVelocity(s)
        v = osim.Vector(len(self.act_names), 0.0)
        for i in range(len(self.act_names)):
            v.set(self.ctrl_idx[i], float(tau[i]))
        m.setControls(s, v)
        m.realizeAcceleration(s)
        return np.array([c.getAccelerationValue(s) for c in self.coords])


def module_call(pm, names, q, qd, qdd):
    """Call the module with inputs given in `names` order; results returned in `names` order."""
    to_mod = [names.index(n) for n in pm.coord_names]
    back = [pm.coord_names.index(n) for n in names]
    tau0, B, p = pm.tau0_B(np.asarray(q)[:, to_mod], np.asarray(qd)[:, to_mod], np.asarray(qdd)[:, to_mod])
    return tau0[:, back], B[:, back, :], p


# ---------------------------------------------------------------------------------------------
# files for the InverseDynamicsTool
# ---------------------------------------------------------------------------------------------
def write_mot(path, t, labels, data, in_degrees, name="data"):
    arr = np.column_stack([np.asarray(t, dtype=float), np.asarray(data, dtype=float)])
    with open(path, "w") as fh:
        fh.write(f"{name}\nversion=1\nnRows={arr.shape[0]}\nnColumns={arr.shape[1]}\n"
                 f"inDegrees={'yes' if in_degrees else 'no'}\nendheader\n")
        fh.write("\t".join(["time"] + list(labels)) + "\n")
        np.savetxt(fh, arr, delimiter="\t", fmt="%.17g")


def read_sto(path):
    with open(path) as fh:
        lines = fh.read().splitlines()
    h = next(i for i, ln in enumerate(lines) if ln.strip().lower() == "endheader")
    labels = lines[h + 1].split()
    data = np.array([[float(x) for x in ln.split()] for ln in lines[h + 2:] if ln.strip()])
    return labels, data


def ext_loads_xml(path, datafile, forces):
    objs = "".join(
        f'<ExternalForce name="{f["name"]}"><applied_to_body>{f["body"]}</applied_to_body>'
        f'<force_expressed_in_body>ground</force_expressed_in_body>'
        f'<point_expressed_in_body>ground</point_expressed_in_body>'
        f'<force_identifier>{f.get("fid", "")}</force_identifier>'
        f'<point_identifier>{f.get("pid", "")}</point_identifier>'
        f'<torque_identifier>{f.get("tid", "")}</torque_identifier>'
        f'<data_source_name>Unassigned</data_source_name></ExternalForce>' for f in forces)
    with open(path, "w") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n<OpenSimDocument Version="40000">'
                 '<ExternalLoads name="verify_loads"><objects>' + objs + '</objects><groups/>'
                 f'<datafile>{datafile}</datafile>'
                 '<external_loads_model_kinematics_file></external_loads_model_kinematics_file>'
                 '<lowpass_cutoff_frequency_for_load_kinematics>-1</lowpass_cutoff_frequency_for_load_kinematics>'
                 '</ExternalLoads></OpenSimDocument>\n')


def run_tool(model, coords_mot, work, tag, t0, t1, ext_xml="", cutoff=6.0):
    osim = osim_mod()
    osim.IO.SetPrecision(16)
    setup = os.path.join(work, tag + "_setup.xml")
    out = tag + "_id.sto"
    with open(setup, "w") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n<OpenSimDocument Version="40000">'
                 f'<InverseDynamicsTool name="{tag}"><results_directory>{work}</results_directory>'
                 f'<input_directory/><model_file>{model}</model_file>'
                 f'<time_range>{float(t0)!r} {float(t1)!r}</time_range>'
                 '<forces_to_exclude> Muscles</forces_to_exclude>'
                 f'<external_loads_file>{ext_xml}</external_loads_file>'
                 f'<coordinates_file>{coords_mot}</coordinates_file>'
                 f'<lowpass_cutoff_frequency_for_coordinates>{float(cutoff)!r}</lowpass_cutoff_frequency_for_coordinates>'
                 f'<output_gen_force_file>{out}</output_gen_force_file><joints_to_report_body_forces/>'
                 '<output_body_forces_file>Unassigned</output_body_forces_file>'
                 '</InverseDynamicsTool></OpenSimDocument>\n')
    tool = osim.InverseDynamicsTool(setup)
    sys.stdout.flush()
    fd = os.dup(1)
    try:
        with open(os.path.join(work, tag + "_tool_stdout.txt"), "w") as fh:
            os.dup2(fh.fileno(), 1)
            ok = tool.run()
    finally:
        os.dup2(fd, 1)
        os.close(fd)
    if not ok:
        raise RuntimeError(f"InverseDynamicsTool {tag} failed")
    return read_sto(os.path.join(work, out))


def tool_name(label):
    for suf in ("_moment", "_force"):
        if label.endswith(suf):
            return label[: -len(suf)]
    return label


def match_rows(t_ref, t_other, tol=1e-6):
    j = np.clip(np.searchsorted(t_other, t_ref), 1, len(t_other) - 1)
    j = np.where(np.abs(t_other[j - 1] - t_ref) <= np.abs(t_other[j] - t_ref), j - 1, j)
    ok = np.abs(t_other[j] - t_ref) <= tol
    return j, ok


def ik_to_mot(ik_df, path):
    names = [c for c in ik_df.columns if c != "Header"]
    write_mot(path, ik_df["Header"].to_numpy(), names, ik_df[names].to_numpy(), True, "Coordinates")
    return names


def compare_tool(R, sec, what, labels, data, t, names, tau_mod, rel_tol=2e-8, severity="blocker"):
    """TOOL output (labels, data) vs module tau (n, 23) in `names` order, by label and time."""
    tt = data[:, 0]
    j, ok = match_rows(t, tt)
    R.check(sec, f"{what}: TOOL rows matched to module frames", ok.all(),
            f"{int(ok.sum())}/{len(t)} matched, {len(tt)} tool rows, max|t_tool - t| "
            f"{np.max(np.abs(tt[j[ok]] - t[ok])):.1e} s", severity)
    worst, worst_name, tmax = 0.0, "", {}
    missing = []
    for k, lab in enumerate(labels[1:], start=1):
        nm = tool_name(lab)
        if nm not in names:
            missing.append(lab)
            continue
        i = names.index(nm)
        ref = data[j[ok], k]
        d = np.abs(tau_mod[ok, i] - ref)
        rel = float(d.max() / max(1.0, np.sqrt(np.mean(ref ** 2))))
        if rel > worst:
            worst, worst_name = rel, nm
        if nm in TARGETS:
            tmax[nm] = float(d.max())
    rr = []
    for k, lab in enumerate(labels[1:], start=1):
        if tool_name(lab) in names:
            ref = data[j[ok], k]
            dif = tau_mod[ok, names.index(tool_name(lab))] - ref
            rr.append(float(np.sqrt(np.mean(dif ** 2)) / max(1e-12, np.sqrt(np.mean(ref ** 2)))))
    R.check(sec, f"{what}: module vs TOOL, all 23 coordinates",
            worst <= rel_tol and not missing,
            f"max|diff|/max(1,RMS) {worst:.2e} (worst {worst_name}; tolerance {rel_tol:.0e}); max RMS(diff)/RMS "
            f"{max(rr):.1e}; targets max|diff| "
            + ", ".join(f"{k.split('_')[0]} {v:.2e}" for k, v in tmax.items()) + " N m"
            + (f"; tool labels not in model: {missing}" if missing else ""), severity,
            worst=worst, targets=tmax)
    return worst


# ---------------------------------------------------------------------------------------------
# section m: the 22 models
# ---------------------------------------------------------------------------------------------
def xml_model_info(path):
    root = ET.parse(path).getroot()
    model = root.find("Model")
    coords, flags = [], {}
    for c in model.iter("Coordinate"):
        nm = c.get("name")
        coords.append(nm)
        flags[nm] = {k: (c.findtext(k) or "").strip().lower() for k in ("locked", "clamped", "prescribed")}

    def objs(setname):
        s = model.find(setname)
        if s is None or s.find("objects") is None:
            return []
        return [ch.tag for ch in s.find("objects")]

    bodies = model.find("BodySet").find("objects")
    masses = {b.get("name"): float(b.findtext("mass")) for b in bodies if b.tag == "Body"}
    grav = [float(x) for x in model.findtext("gravity").split()]
    return dict(coords=coords, flags=flags, forces=objs("ForceSet"), constraints=objs("ConstraintSet"),
                controllers=objs("ControllerSet"), contact=objs("ContactGeometrySet"),
                components=objs("ComponentSet"), masses=masses, gravity=grav)


def section_m(R, a):
    rows = []
    for ab in subjects():
        path = model_path(ab)
        x = xml_model_info(path)
        pm = PL.PhysicsModel(path)
        ref = RefModel(path)
        tree = ref.model.getCoordinateNamesInMultibodyTreeOrder()
        tree = [tree.getElt(i) for i in range(tree.size())]
        u_mine = [ref.names[i] for i in np.argsort(ref.uidx)]
        forces = sorted(set(x["forces"]))
        locks = {k: v for k, v in x["flags"].items() if v["locked"] != "false" or v["prescribed"] != "false"}
        api_flags = [n for n, c in zip(ref.names, ref.coords) if c.getDefaultLocked() or c.getDefaultIsPrescribed()]
        clamped = [k for k, v in x["flags"].items() if v["clamped"] == "true"]
        clamped_api = [n for n, c in zip(ref.names, ref.coords) if c.getDefaultClamped()]
        xml_mass = sum(x["masses"].values())
        ok = (pm.coord_names == x["coords"] == ref.names == EXPECTED
              and tuple(pm.target_idx[n] for n in TARGETS) == TARGET_IDX
              and forces == ["Thelen2003Muscle"] and len(x["forces"]) == 92
              and pm.removed_forces == {"Thelen2003Muscle": 92} and not pm.kept_forces
              and not x["constraints"] and not x["controllers"] and not x["contact"] and not x["components"]
              and not locks and not api_flags and not pm.locked
              and abs(pm.mass - xml_mass) <= 1e-9 * xml_mass and abs(pm.mass - ref.mass) <= 1e-12 * xml_mass
              and np.allclose(pm.g, x["gravity"], atol=0, rtol=0) and np.allclose(pm.g, [0, -9.80665, 0], atol=1e-12)
              and pm.u_order == u_mine == tree)
        R.check("m", f"{ab} model structure and attributes", ok,
                f"coords==XML==API==expected {pm.coord_names == x['coords'] == ref.names == EXPECTED}; "
                f"target_idx {[pm.target_idx[n] for n in TARGETS]}; forces {len(x['forces'])} {forces}; "
                f"removed {pm.removed_forces} kept {pm.kept_forces}; constraints {len(x['constraints'])} "
                f"controllers {len(x['controllers'])} contact {len(x['contact'])} components "
                f"{len(x['components'])}; locked/prescribed XML {list(locks)} API {api_flags}; mass "
                f"{pm.mass:.6f} (XML sum {xml_mass:.6f}); g {pm.g.tolist()}; u_order == state-variable "
                f"order == tree order {pm.u_order == u_mine == tree}")
        rows.append(dict(subject=ab, mass=pm.mass, u_order_differs_from_coordset=pm.u_order != pm.coord_names,
                         clamped=clamped, clamped_api_equal=clamped == clamped_api))
    R.info("m", "coordinates with clamped=true (ignored by the ID tool and the module: q is written to the "
           "state directly; clamping acts only in Coordinate.setValue(enforce=True)/assembly)",
           "; ".join(f"{r['subject']}: {len(r['clamped'])}" for r in rows if r["clamped"])
           + f"; XML == API {all(r['clamped_api_equal'] for r in rows)}")
    R.info("m", "U (tree) order differs from CoordinateSet order in",
           f"{sum(r['u_order_differs_from_coordset'] for r in rows)}/{len(rows)} models",
           masses={r["subject"]: r["mass"] for r in rows})


# ---------------------------------------------------------------------------------------------
# section a: random states
# ---------------------------------------------------------------------------------------------
def random_states(rng, ref, n):
    nq = len(ref.names)
    lo = np.array([c.getRangeMin() for c in ref.coords])
    hi = np.array([c.getRangeMax() for c in ref.coords])
    span = hi - lo
    q = rng.uniform(lo - 0.15 * span, hi + 0.15 * span, size=(n, nq))
    for nm, (u0, u1) in {"pelvis_tx": (-5, 5), "pelvis_ty": (0.5, 1.5), "pelvis_tz": (-5, 5)}.items():
        q[:, ref.names.index(nm)] = rng.uniform(u0, u1, n)
    rot = ref.rotational
    qd = np.where(rot, rng.normal(0, 10, (n, nq)), rng.normal(0, 3, (n, nq)))
    qdd = np.where(rot, rng.normal(0, 500, (n, nq)), rng.normal(0, 50, (n, nq)))
    big = np.arange(n) % 3 == 2   # every third state: 6x larger (|qd| to ~200 rad/s, |qdd| to ~1e4)
    qd[big] *= 6
    qdd[big] *= 6
    q[0] = [c.getDefaultValue() for c in ref.coords]
    q[0, ref.names.index("pelvis_ty")] = 0.95
    qd[0] = 0
    qdd[0] = 0
    qd[1] = 0
    qdd[1] = 0
    return q, qd, qdd


LOAD_KINDS = [("force + free torque, point 10 m away", 10.0, True, True),
              ("force at the calcn_r origin", 0.0, True, False),
              ("pure torque", 0.0, False, True),
              ("force only, point 2 m away", 2.0, True, False),
              ("force + free torque, point 0.3 m away", 0.3, True, True)]


def section_a(R, a):
    rng = np.random.default_rng(a.seed)
    for ab in ("AB06", "AB07", "AB09"):
        t_sec = time.perf_counter()
        path = model_path(ab)
        pm = PL.PhysicsModel(path)
        ref = RefModel(path)
        names = ref.names
        n = 18
        q, qd, qdd = random_states(rng, ref, n)
        tau0, B, p_mod = module_call(pm, names, q, qd, qdd)
        p_mine = np.array([ref.origin(q[k]) for k in range(n)])
        F = np.zeros((n, 3))
        P = p_mine.copy()
        T = np.zeros((n, 3))
        kinds = []
        for k in range(n):
            kind = LOAD_KINDS[k % len(LOAD_KINDS)]
            kinds.append(kind[0])
            dirn = rng.normal(size=3)
            dirn /= np.linalg.norm(dirn)
            if kind[2]:
                F[k] = rng.normal(0, 500, 3) + np.array([0, 900.0, 0])
                P[k] = p_mine[k] + kind[1] * dirn
            if kind[3]:
                T[k] = rng.normal(0, 150, 3)
        w = np.concatenate([F, T + np.cross(P - p_mine, F)], axis=1)   # my own transfer to p_ref
        w_mod = PL.wrench_at_ref(F, P, T, p_mod)                         # the module's helper
        ew = float(np.max(np.abs(w_mod - w)))
        R.check("a", f"{ab}: physics_layer.wrench_at_ref(F, P, T, p_ref) == [F, T + (P - p_ref) x F]", ew <= 1e-9,
                f"max|diff| {ew:.1e} (points up to {np.max(np.linalg.norm(P - p_mine, axis=1)):.1f} m away)")
        tau_mod = tau0 + np.einsum("nij,nj->ni", B, w_mod)
        tk = np.arange(2 * n, dtype=float)
        Fk = np.zeros((2 * n, 3))
        Fk[1::2] = F
        Pk = np.repeat(P, 2, axis=0)
        Tk = np.zeros((2 * n, 3))
        Tk[1::2] = T
        idm = RefModel(path, loads=(tk, Fk, Pk, Tk))
        fwm = RefModel(path, loads=(tk, Fk, Pk, Tk), actuators=True)
        # readback of the prescribed load at the knots
        rb = max(float(np.max(np.abs(v3(idm.pf.getForceAtTime(float(2 * k + 1))) - F[k]))) for k in range(n))
        rb0 = max(float(np.max(np.abs(v3(idm.pf.getForceAtTime(float(2 * k)))))) for k in range(n))
        R.check("a", f"{ab}: PrescribedForce knots read back", rb == 0.0 and rb0 == 0.0,
                f"max |F(t_k) - F_k| {rb:.1e} N (loaded knots), {rb0:.1e} N (unloaded knots)", "major")
        e = dict(p=0.0, Bv=0.0, Bw=0.0, idn=0.0, idn0=0.0, fwd=0.0, fwd0=0.0, sens=np.inf, flip=np.inf,
                 sens_idn=np.inf)
        per_kind = {}
        for k in range(n):
            e["p"] = max(e["p"], float(np.max(np.abs(p_mod[k] - p_mine[k]))))
            Bfd = ref.fd_B(q[k])
            e["Bv"] = max(e["Bv"], float(np.max(np.abs(B[k][:, :3] - Bfd[:, :3]))))
            e["Bw"] = max(e["Bw"], float(np.max(np.abs(B[k][:, 3:] - Bfd[:, 3:]))))
            sc = max(1.0, float(np.max(np.abs(tau_mod[k]))))
            sc0 = max(1.0, float(np.max(np.abs(tau0[k]))))
            ti = idm.idn(2 * k + 1, q[k], qd[k], qdd[k])
            ti0 = idm.idn(2 * k, q[k], qd[k], qdd[k])
            ei = float(np.max(np.abs(ti - tau_mod[k])) / sc)
            e["idn"] = max(e["idn"], ei)
            e["idn0"] = max(e["idn0"], float(np.max(np.abs(ti0 - tau0[k])) / sc0))
            if np.any(w[k] != 0):
                e["sens_idn"] = min(e["sens_idn"], float(np.max(np.abs(ti - tau0[k])) / sc))
            sq = max(1.0, float(np.max(np.abs(qdd[k]))))
            ud = fwm.fwd(2 * k + 1, q[k], qd[k], tau_mod[k])
            ud0 = fwm.fwd(2 * k, q[k], qd[k], tau0[k])
            ef = float(np.max(np.abs(ud - qdd[k])) / sq)
            e["fwd"] = max(e["fwd"], ef)
            e["fwd0"] = max(e["fwd0"], float(np.max(np.abs(ud0 - qdd[k])) / sq))
            if np.any(w[k] != 0):
                udn = fwm.fwd(2 * k + 1, q[k], qd[k], tau0[k])                     # wrench ignored
                udf = fwm.fwd(2 * k + 1, q[k], qd[k], tau0[k] - B[k] @ w[k])       # sign of B flipped
                e["sens"] = min(e["sens"], float(np.max(np.abs(udn - qdd[k])) / sq))
                e["flip"] = min(e["flip"], float(np.max(np.abs(udf - qdd[k])) / sq))
            pk = per_kind.setdefault(kinds[k], dict(idn=0.0, fwd=0.0))
            pk["idn"] = max(pk["idn"], ei)
            pk["fwd"] = max(pk["fwd"], ef)
        R.check("a", f"{ab}: p_ref == calcn_r origin (findStationLocationInGround by name)", e["p"] <= 1e-12,
                f"max|diff| {e['p']:.1e} m over {n} states")
        R.check("a", f"{ab}: B == -[dp/dq ; dtheta/dq] of calcn_r (FDJ, all 23 rows)",
                e["Bv"] <= 1e-7 and e["Bw"] <= 1e-7,
                f"max|diff| force columns {e['Bv']:.1e} m, moment columns {e['Bw']:.1e}; "
                f"|qd| up to {np.max(np.abs(qd)):.0f}, |qdd| up to {np.max(np.abs(qdd)):.0f}")
        R.check("a", f"{ab}: tau0 + B w == IDN with PrescribedForce (point/force/torque in ground)",
                e["idn"] <= 1e-10 and e["idn0"] <= 1e-10,
                f"max|diff|/max(1,max|tau|) loaded {e['idn']:.1e}, unloaded {e['idn0']:.1e}; the load "
                f"changes tau by >= {e['sens_idn']:.2e} (relative) in every loaded state; by kind "
                + "; ".join(f"{k}: {v['idn']:.1e}" for k, v in per_kind.items()))
        R.check("a", f"{ab}: forward dynamics (FWD, by name) with tau0 + B w reproduces qdd",
                e["fwd"] <= 1e-8 and e["fwd0"] <= 1e-8,
                f"max|udot - qdd|/max(1,max|qdd|) loaded {e['fwd']:.1e}, unloaded {e['fwd0']:.1e}; "
                f"sensitivity: wrench omitted >= {e['sens']:.2e}, B sign flipped >= {e['flip']:.2e}; by kind "
                + "; ".join(f"{k}: {v['fwd']:.1e}" for k, v in per_kind.items()))
        # off-path rows exactly zero
        off = [names.index(x) for x in OFF_PATH]
        R.check("a", f"{ab}: B rows of the 11 off-path coordinates exactly 0",
                not np.any(B[:, off, :]), f"max|B| {np.max(np.abs(B[:, off, :])):.1e} ({', '.join(OFF_PATH)})")
        pel = {nm: B[:, names.index(nm), :] for nm in TRANS}
        expect = {"pelvis_tx": [-1, 0, 0, 0, 0, 0], "pelvis_ty": [0, -1, 0, 0, 0, 0], "pelvis_tz": [0, 0, -1, 0, 0, 0]}
        R.check("a", f"{ab}: B rows of pelvis_tx/ty/tz == -unit force rows in every state",
                all(np.array_equal(pel[nm], np.tile(expect[nm], (n, 1))) for nm in TRANS),
                "exact equality " + str({nm: float(np.max(np.abs(pel[nm] - np.array(expect[nm])))) for nm in TRANS}))
        # rest: gravity and mass matrix vs Kane (FDJ)
        eg, eM, nrest = 0.0, 0.0, 0
        for k in (0, 1, 3, 4):
            qk = q[k:k + 1]
            z = np.zeros_like(qk)
            t0r, _, _ = module_call(pm, names, qk, z, z)
            Mm = np.zeros((len(names), len(names)))
            for j in range(len(names)):
                ej = np.zeros_like(qk)
                ej[0, j] = 1.0
                tj, _, _ = module_call(pm, names, qk, z, ej)
                Mm[:, j] = tj[0] - t0r[0]
            Gk, Mk = ref.kane_rest(q[k])
            eg = max(eg, float(np.max(np.abs(t0r[0] - Gk)) / max(1.0, np.max(np.abs(Gk)))))
            eM = max(eM, float(np.max(np.abs(Mm - Mk)) / max(1e-9, np.max(np.abs(Mk)))))
            nrest += 1
        ity = names.index("pelvis_ty")
        R.check("a", f"{ab}: unloaded terms at rest: tau0(q,0,0) == -sum m g.dc/dq and M == Kane (FDJ)",
                eg <= 1e-8 and eM <= 1e-8,
                f"{nrest} poses: gravity rel {eg:.1e}, mass matrix rel {eM:.1e}; tau0[pelvis_ty] at the "
                f"default pose {tau0[0, ity]:.4f} N vs m|g| {pm.mass * 9.80665:.4f} N")
        # batch / order / single-call independence
        tr, Br, pr = module_call(pm, names, q[::-1], qd[::-1], qdd[::-1])
        ts = np.vstack([module_call(pm, names, q[k:k + 1], qd[k:k + 1], qdd[k:k + 1])[0] for k in range(n)])
        d_order = max(float(np.max(np.abs(tr[::-1] - tau0))), float(np.max(np.abs(Br[::-1] - B))),
                      float(np.max(np.abs(pr[::-1] - p_mod))))
        d_single = float(np.max(np.abs(ts - tau0)))
        R.check("a", f"{ab}: results independent of call batching and frame order",
                d_order == 0.0 and d_single == 0.0,
                f"reversed order max|diff| {d_order:.1e}, one-frame calls {d_single:.1e}", "major")
        tw = pm.tau_with_wrench(q[:, [names.index(x) for x in pm.coord_names]],
                                qd[:, [names.index(x) for x in pm.coord_names]],
                                qdd[:, [names.index(x) for x in pm.coord_names]], w)
        tw = tw[:, [pm.coord_names.index(x) for x in names]]
        R.check("a", f"{ab}: tau_with_wrench == tau0 + B w", float(np.max(np.abs(tw - tau_mod))) <= 1e-9,
                f"max|diff| {np.max(np.abs(tw - tau_mod)):.1e}", "major")
        qm_ = q[:, [names.index(x) for x in pm.coord_names]]
        qdm_ = qd[:, [names.index(x) for x in pm.coord_names]]
        qddm_ = qdd[:, [names.index(x) for x in pm.coord_names]]
        r32 = pm.tau0_B(qm_.astype(np.float32), qdm_.astype(np.float32), qddm_.astype(np.float32))
        r32b = pm.tau0_B(qm_.astype(np.float32).astype(float), qdm_.astype(np.float32).astype(float),
                         qddm_.astype(np.float32).astype(float))
        rF = pm.tau0_B(np.asfortranarray(qm_), np.asfortranarray(qdm_), np.asfortranarray(qddm_))
        rS = pm.tau0_B(np.repeat(qm_, 2, axis=0)[::2], np.repeat(qdm_, 2, axis=0)[::2], np.repeat(qddm_, 2, axis=0)[::2])
        r64 = pm.tau0_B(qm_, qdm_, qddm_)
        dl = max(max(float(np.max(np.abs(x - y))) for x, y in zip(r32, r32b)),
                 max(float(np.max(np.abs(x - y))) for x, y in zip(rF, r64)),
                 max(float(np.max(np.abs(x - y))) for x, y in zip(rS, r64)))
        R.check("a", f"{ab}: float32, Fortran-ordered and strided inputs give the same results", dl == 0.0,
                f"max|diff| {dl:.1e}", "minor")
        pml = PL.PhysicsModel(path, ref_body="calcn_l")
        _, Bl, pl_ = module_call(pml, names, q, qd, qdd)
        right = [names.index(x) for x in ("hip_flexion_r", "hip_adduction_r", "hip_rotation_r", "knee_angle_r",
                                          "ankle_angle_r", "subtalar_angle_r", "mtp_angle_r")]
        refl = RefModel(path, ref_body="calcn_l")
        el = max(float(np.max(np.abs(Bl[k] - refl.fd_B(q[k])))) for k in range(0, n, 3))
        R.check("a", f"{ab}: left-foot map (ref_body calcn_l): right-leg rows exactly 0, B == FDJ of calcn_l",
                not np.any(Bl[:, right, :]) and el <= 1e-7,
                f"max|B_l| right-leg rows {np.max(np.abs(Bl[:, right, :])):.1e}; max|B_l - FDJ| {el:.1e}", "major")
        print(f"  ({ab} section a {time.perf_counter() - t_sec:.1f} s)", flush=True)


# ---------------------------------------------------------------------------------------------
# section b + c: TOOL with far force, moving point, pure torque
# ---------------------------------------------------------------------------------------------
def smooth(t, rng, amp, base=None):
    tt = t - t[0]
    out = np.zeros((t.size, 3))
    for j in range(3):
        for _ in range(3):
            f = rng.uniform(0.3, 2.5)
            out[:, j] += amp / 3 * np.sin(2 * np.pi * f * tt + rng.uniform(0, 2 * np.pi))
    if base is not None:
        out += base
    return out


def section_bc(R, a):
    rng = np.random.default_rng(a.seed + 1)
    work = os.path.join(a.out, "tool_bc")
    os.makedirs(work, exist_ok=True)
    ab, mode = "AB09", "stair"
    stem = stems(ab, mode)[0]
    path = model_path(ab)
    pm = PL.PhysicsModel(path)
    ik = table_df(mat_path(ab, mode, "ik", stem))
    nfr = len(ik)
    i0 = max(0, nfr // 2 - 300)
    seg = ik.iloc[i0:i0 + 600].reset_index(drop=True)
    mot = os.path.join(work, f"{ab}_{stem}_seg.mot")
    ik_to_mot(seg, mot)
    r = pm.run_ik_table(seg, 6.0)
    t, p_ref = r["t"], r["p_ref"]
    names = pm.coord_names
    t0, t1 = t[0], t[-1]
    labels, data = run_tool(path, mot, work, "noload", t0, t1)
    compare_tool(R, "b", f"{ab} {stem} frames {i0}..{i0 + len(seg) - 1}, no load: tau0", labels, data, t,
                 names, r["tau0"])
    R.info("b", "TOOL label order (tree order) vs module u_order",
           f"equal: {[tool_name(x) for x in labels[1:]] == pm.u_order}")
    F = smooth(t, rng, 600.0, np.array([0.0, 750.0, 0.0]))
    Tq = smooth(t, rng, 120.0)
    P_fix = np.tile(p_ref[0] + np.array([6.0, 2.5, -7.0]), (t.size, 1))
    P_mov = p_ref + np.array([-3.0, 4.0, 2.0])
    dist_fix = np.linalg.norm(P_fix - p_ref, axis=1)
    cases = [("b", f"force at a fixed lab point {dist_fix.min():.1f}-{dist_fix.max():.1f} m from calcn_r",
              F, P_fix, None),
             ("b", "force at a point moving with the foot (p_ref + (-3, 4, 2) m) + free torque", F, P_mov, Tq),
             ("c", "pure torque (torque_identifier only)", None, None, Tq)]
    for sec, what, Fc, Pc, Tc in cases:
        cols, vals, ef = [], [], dict(name="verify_ext", body="calcn_r")
        if Fc is not None:
            cols += ["vF_x", "vF_y", "vF_z", "vP_x", "vP_y", "vP_z"]
            vals += [Fc, Pc]
            ef.update(fid="vF_", pid="vP_")
        if Tc is not None:
            cols += ["vT_x", "vT_y", "vT_z"]
            vals += [Tc]
            ef.update(tid="vT_")
        tag = "case_" + hashlib.sha1(what.encode()).hexdigest()[:8]
        lmot = os.path.join(work, tag + "_loads.mot")
        write_mot(lmot, t, cols, np.concatenate(vals, axis=1), False, "loads")
        xml = os.path.join(work, tag + "_extloads.xml")
        ext_loads_xml(xml, lmot, [ef])
        labels, data = run_tool(path, mot, work, tag, t0, t1, xml)
        Fz = np.zeros((t.size, 3)) if Fc is None else Fc
        Pz = p_ref if Pc is None else Pc
        Tz = np.zeros((t.size, 3)) if Tc is None else Tc
        w = np.concatenate([Fz, Tz + np.cross(Pz - p_ref, Fz)], axis=1)
        w_mod = PL.wrench_at_ref(Fz, Pz, Tz, p_ref)
        R.check(sec, f"{ab} {stem}: {what}: wrench_at_ref == own transfer", float(np.max(np.abs(w_mod - w))) <= 1e-9,
                f"max|diff| {np.max(np.abs(w_mod - w)):.1e}")
        tau = r["tau0"] + np.einsum("nij,nj->ni", r["B"], w_mod)
        compare_tool(R, sec, f"{ab} {stem}: {what}", labels, data, t, names, tau)
        # negative controls: they must be detected
        tt = data[:, 0]
        j, ok = match_rows(t, tt)
        cols_t = [labels.index(n + "_moment") for n in TARGETS]
        ref_t = data[j][:, cols_t]
        idx = [names.index(n) for n in TARGETS]
        probes = {"B sign flipped": r["tau0"] - np.einsum("nij,nj->ni", r["B"], w)}
        if Fc is not None:
            w0 = np.concatenate([Fz, Tz], axis=1)
            probes["moment transfer to p_ref omitted"] = r["tau0"] + np.einsum("nij,nj->ni", r["B"], w0)
        pr = {k: float(np.max(np.abs(v[:, idx] - ref_t))) for k, v in probes.items()}
        R.check(sec, f"{ab} {stem}: {what}: negative controls detected (targets max|diff| N m)",
                min(pr.values()) > 1.0, "; ".join(f"{k} {v:.1f}" for k, v in pr.items()), "major")
    # unit joint axes in the moment columns of B (pure torque about a joint axis)
    ax = {nm: np.linalg.norm(r["B"][:, names.index(nm), 3:], axis=1) for nm in TARGETS}
    R.check("c", "moment columns of B for hip_flexion_r, knee_angle_r, ankle_angle_r are unit joint axes",
            all(np.max(np.abs(v - 1.0)) <= 1e-12 for v in ax.values()),
            "max| |B[i,3:6]| - 1 | " + ", ".join(f"{k} {np.max(np.abs(v - 1)):.1e}" for k, v in ax.items()))
    ref = RefModel_cache(path)
    ehip, eknee = 0.0, 0.0
    for k in range(0, t.size, 60):
        qk = r["q"][k]
        qn = qk[[names.index(x) for x in ref.names]]
        (pp, Rp), (pf, Rf) = ref.poses(qn, [ref.model.getBodySet().get("pelvis"), ref.model.getBodySet().get("femur_r")])
        # hip_r rotation1 (flexion) axis = z of the hip's parent frame on the pelvis; knee axis = femur z
        jh = ref.model.getJointSet().get("hip_r")
        po = jh.getParentFrame()
        ref.set_state(0.0, qn)
        ref.model.realizePosition(ref.state)
        zp = rotm(po.getTransformInGround(ref.state).R())[:, 2]
        jk = ref.model.getJointSet().get("knee_r")
        zk = rotm(jk.getParentFrame().getTransformInGround(ref.state).R())[:, 2]
        ehip = max(ehip, float(np.max(np.abs(r["B"][k, names.index("hip_flexion_r"), 3:] + zp))))
        eknee = max(eknee, float(np.max(np.abs(r["B"][k, names.index("knee_angle_r"), 3:] + zk))))
    R.check("c", "B[hip_flexion_r,3:6] == -hip parent-frame z axis, B[knee_angle_r,3:6] == -knee parent-frame z axis",
            ehip <= 1e-12 and eknee <= 1e-12, f"max|diff| hip {ehip:.1e}, knee {eknee:.1e} (every 60th frame)")


def section_b_real(R, a):
    """Whole AB06 treadmill_01_01 (28612 frames) with the real Treadmill_R plate (force at its COP, no free moment,
    every sample as the authors' ExternalForce) on calcn_r through the TOOL, without the output post-filter."""
    work = os.path.join(a.out, "tool_b_real")
    os.makedirs(work, exist_ok=True)
    ab, mode, stem = "AB06", "treadmill", "treadmill_01_01"
    pm = _pm(ab)
    ik = table_df(mat_path(ab, mode, "ik", stem))
    fpc, fpv = table(mat_path(ab, mode, "fp", stem))
    cols = [f"Treadmill_R_{c}" for c in ("vx", "vy", "vz", "px", "py", "pz")]
    X = fpv[:, [fpc.index(c) for c in cols]]
    nan_rows = int((~np.isfinite(X)).any(1).sum())
    mot = os.path.join(work, f"{stem}_ik.mot")
    ik_to_mot(ik, mot)
    fmot = os.path.join(work, f"{stem}_fp.mot")
    write_mot(fmot, fpv[:, 0], cols, X, False, "fp")
    xml = os.path.join(work, f"{stem}_extloads.xml")
    ext_loads_xml(xml, fmot, [dict(name="Treadmill_R_ext", body="calcn_r", fid="Treadmill_R_v", pid="Treadmill_R_p")])
    r = pm.run_ik_table(ik, 6.0)
    t = r["t"]
    tic = time.perf_counter()
    labels, data = run_tool(model_path(ab), mot, work, "treadmill_real", t[0], t[-1], xml)
    el = time.perf_counter() - tic
    k = np.rint((t - fpv[0, 0]) * 1000.0).astype(int)
    clock = float(np.max(np.abs(fpv[k, 0] - t)))
    F, P = X[k, :3], X[k, 3:]
    w = np.concatenate([F, np.cross(P - r["p_ref"], F)], axis=1)
    tau = r["tau0"] + np.einsum("nij,nj->ni", r["B"], w)
    R.info("b", f"{ab} {stem}: real-load TOOL run", f"{len(t)} frames, {X.shape[0]} plate samples ({nan_rows} with "
           f"NaN), fp samples at the ik times within {clock:.1e} s, tool {el:.1f} s")
    # The tool resamples the 28612-frame record (Storage::lowpassIIR, avg - min dt = 4.6e-15 s > SimTK::Eps), which
    # shifts its grid by up to ~3e-10 s (documented, not reproduced by the module); with unfiltered plate forces
    # (|dF/dt| up to ~1e5 N/s at heel strike) that alone is ~1e-5 N of force, ~1e-6 N m.  Tolerance 2e-6 relative.
    dF = float(np.max(np.abs(np.diff(F, axis=0)))) / float(np.mean(np.diff(t)))
    R.info("b", f"{ab} {stem}: largest plate force rate at the ik frames", f"{dF:.2e} N/s")
    compare_tool(R, "b", f"{ab} {stem} (whole trial), real Treadmill_R load at its COP, no post-filter", labels, data, t,
                 pm.coord_names, tau, rel_tol=2e-6)


def section_s(R, a):
    """All 22 subjects: a real 401-frame segment of one ramp trial through the TOOL with a force at a ground point
    ~3-5 m from calcn_r plus a free torque, against the module; and 6 random states vs IDN, FWD and FDJ."""
    rng = np.random.default_rng(a.seed + 7)
    work = os.path.join(a.out, "sweep_s")
    os.makedirs(work, exist_ok=True)
    worst_tool, worst_state = {}, {}
    for ab in subjects():
        path = model_path(ab)
        pm = PL.PhysicsModel(path)
        st_ = stems(ab, "ramp")
        stem = st_[len(st_) // 2]
        ik = table_df(mat_path(ab, "ramp", "ik", stem))
        i0 = max(0, len(ik) // 2 - 200)
        seg = ik.iloc[i0:i0 + 401].reset_index(drop=True)
        mot = os.path.join(work, f"{ab}_{stem}.mot")
        ik_to_mot(seg, mot)
        r = pm.run_ik_table(seg, 6.0)
        t = r["t"]
        F = smooth(t, rng, 500.0, np.array([0.0, 700.0, 0.0]))
        Tq = smooth(t, rng, 100.0)
        P = r["p_ref"] + np.array([2.0, -0.5, 3.5])
        lmot = os.path.join(work, f"{ab}_loads.mot")
        write_mot(lmot, t, ["sF_x", "sF_y", "sF_z", "sP_x", "sP_y", "sP_z", "sT_x", "sT_y", "sT_z"],
                  np.concatenate([F, P, Tq], axis=1), False, "loads")
        xml = os.path.join(work, f"{ab}_extloads.xml")
        ext_loads_xml(xml, lmot, [dict(name="sweep_ext", body="calcn_r", fid="sF_", pid="sP_", tid="sT_")])
        labels, data = run_tool(path, mot, work, f"{ab}_sweep", t[0], t[-1], xml)
        w = np.concatenate([F, Tq + np.cross(P - r["p_ref"], F)], axis=1)
        tau = r["tau0"] + np.einsum("nij,nj->ni", r["B"], w)
        j, ok = match_rows(t, data[:, 0])
        wv = 0.0
        for k, lab in enumerate(labels[1:], start=1):
            ref = data[j[ok], k]
            i = pm.coord_names.index(tool_name(lab))
            wv = max(wv, float(np.max(np.abs(tau[ok, i] - ref)) / max(1.0, np.sqrt(np.mean(ref ** 2)))))
        worst_tool[ab] = (wv, int(ok.sum()), stem)
        # random states
        ref0 = RefModel(path)
        names = ref0.names
        n = 6
        q, qd, qdd = random_states(rng, ref0, n)
        tau0, B, p_mod = module_call(pm, names, q, qd, qdd)
        p_mine = np.array([ref0.origin(q[k]) for k in range(n)])
        Fr = rng.normal(0, 500, (n, 3)) + np.array([0, 900.0, 0])
        Pr = p_mine + rng.normal(0, 2.0, (n, 3))
        Tr = rng.normal(0, 150, (n, 3))
        wr = np.concatenate([Fr, Tr + np.cross(Pr - p_mine, Fr)], axis=1)
        taum = tau0 + np.einsum("nij,nj->ni", B, wr)
        tk = np.arange(n, dtype=float)
        idm = RefModel(path, loads=(tk, Fr, Pr, Tr))
        fwm = RefModel(path, loads=(tk, Fr, Pr, Tr), actuators=True)
        ei = max(float(np.max(np.abs(idm.idn(k, q[k], qd[k], qdd[k]) - taum[k])) / max(1.0, np.max(np.abs(taum[k]))))
                 for k in range(n))
        ef = max(float(np.max(np.abs(fwm.fwd(k, q[k], qd[k], taum[k]) - qdd[k])) / max(1.0, np.max(np.abs(qdd[k]))))
                 for k in range(n))
        eb = max(float(np.max(np.abs(B[k] - ref0.fd_B(q[k])))) for k in range(n))
        ep = float(np.max(np.abs(p_mod - p_mine)))
        worst_state[ab] = (ei, ef, eb, ep)
    # OpenSim's Storage::resample caps the padded record at 100000 samples (ik > ~50000 frames); longest ik files
    sizes = []
    for ab in subjects():
        for mode in ("treadmill", "levelground", "ramp", "stair"):
            d = os.path.join(date_dir(ab), mode, "ik")
            if os.path.isdir(d):
                sizes += [(os.path.getsize(os.path.join(d, f)), ab, mode, f[:-4]) for f in os.listdir(d) if f.endswith(".mat")]
    sizes.sort(reverse=True)
    top = sizes[:6]
    lens = {f"{ab}/{st}": table(mat_path(ab, mode, "ik", st))[1].shape[0] for _, ab, mode, st in top}
    R.check("s", "longest ik records (6 largest of all ik files): padded length 2n < 100000 (no resample cap)",
            max(lens.values()) * 2 < 100000, f"{len(sizes)} ik files; largest by size: {lens}", "major")
    bad_t = {k: v for k, v in worst_tool.items() if not (v[0] <= 2e-8 and v[1] == 401)}
    R.check("s", "22 subjects: module tau0 + B w == TOOL (ExternalForce: force at a point ~4 m away + free torque) on a "
            "401-frame real ramp segment, all 23 coordinates", not bad_t,
            f"max|diff|/max(1,RMS) over subjects {max(v[0] for v in worst_tool.values()):.1e} "
            f"(worst {max(worst_tool, key=lambda k: worst_tool[k][0])}); failing {bad_t}")
    bad_s = {k: v for k, v in worst_state.items() if not (v[0] <= 1e-10 and v[1] <= 1e-8 and v[2] <= 1e-7 and v[3] <= 1e-12)}
    R.check("s", "22 subjects x 6 random states: IDN, FWD, FDJ and p_ref", not bad_s,
            f"max over subjects: IDN {max(v[0] for v in worst_state.values()):.1e}, FWD "
            f"{max(v[1] for v in worst_state.values()):.1e}, B-FDJ {max(v[2] for v in worst_state.values()):.1e}, p_ref "
            f"{max(v[3] for v in worst_state.values()):.1e}; failing {bad_s}")


_REF_CACHE = {}


def RefModel_cache(path):
    if path not in _REF_CACHE:
        _REF_CACHE[path] = RefModel(path)
    return _REF_CACHE[path]


# ---------------------------------------------------------------------------------------------
# section d: signs
# ---------------------------------------------------------------------------------------------
def section_d(R, a):
    ab = "AB06"
    path = model_path(ab)
    pm = PL.PhysicsModel(path)
    ref = RefModel(path)
    names = ref.names
    deg = np.pi / 180
    base = np.zeros(len(names))
    base[names.index("pelvis_ty")] = 0.95
    poses = []
    for label, hip, knee, ank, rotd in (("default pose, heading +x", 0, 0, 0, 0),
                                        ("hip 20, knee -40, ankle 10 deg, heading +x", 20, -40, 10, 0),
                                        ("hip 20, knee -40, ankle 10 deg, heading -x", 20, -40, 10, 180),
                                        ("hip 10, knee -15, ankle 5 deg, heading -z (treadmill)", 10, -15, 5, 90)):
        qq = base.copy()
        qq[names.index("hip_flexion_r")] = hip * deg
        qq[names.index("knee_angle_r")] = knee * deg
        qq[names.index("ankle_angle_r")] = ank * deg
        qq[names.index("pelvis_rotation")] = rotd * deg
        poses.append((label, qq))
    bs = ref.model.getBodySet()
    joint_body = {"hip_flexion_r": "femur_r", "knee_angle_r": "tibia_r", "ankle_angle_r": "talus_r"}
    Fup = np.array([0.0, 700.0, 0.0])
    dd = 0.12
    loads, meta = [], []
    for label, qq in poses:
        ps = ref.poses(qq, [bs.get("pelvis")] + [bs.get(b) for b in joint_body.values()])
        xa = ps[0][1][:, 0].copy()
        xa[1] = 0.0
        ant = xa / np.linalg.norm(xa)
        for (jn, bn), (pj, _) in zip(joint_body.items(), ps[1:]):
            for side, sgn in (("anterior", 1.0), ("posterior", -1.0)):
                P = pj + sgn * dd * ant
                P[1] = 0.0
                loads.append((qq, P))
                meta.append((label, jn, side))
    n = len(loads)
    Q = np.array([x[0] for x in loads])
    Z = np.zeros_like(Q)
    tau0, B, p_mod = module_call(pm, names, Q, Z, Z)
    Pp = np.array([x[1] for x in loads])
    w = np.concatenate([np.tile(Fup, (n, 1)), np.cross(Pp - p_mod, Fup)], axis=1)
    dtau = np.einsum("nij,nj->ni", B, w)
    tk = np.arange(2 * n, dtype=float)
    Fk = np.zeros((2 * n, 3))
    Fk[1::2] = Fup
    idm = RefModel(path, loads=(tk, Fk, np.repeat(Pp, 2, axis=0), np.zeros((2 * n, 3))))
    ity = names.index("pelvis_ty")
    rows, ok_all, e_idn = [], True, 0.0
    for k, (label, jn, side) in enumerate(meta):
        ti = idm.idn(2 * k + 1, Q[k], Z[k], Z[k]) - idm.idn(2 * k, Q[k], Z[k], Z[k])
        e_idn = max(e_idn, float(np.max(np.abs(ti - dtau[k]))))
        j = names.index(jn)
        want = -1.0 if side == "anterior" else 1.0
        ok = np.sign(dtau[k, j]) == want and np.sign(ti[j]) == want and abs(dtau[k, ity] + Fup[1]) <= 1e-9
        ok_all &= bool(ok)
        rows.append(f"{label} | {jn} {side}: dtau {dtau[k, j]:+.1f} N m (OpenSim {ti[j]:+.1f}), "
                    f"external J^T f {-dtau[k, j]:+.1f}")
    R.check("d", "upward 700 N force: OpenSim (IDN) and module agree on every generalised force change",
            e_idn <= 1e-8, f"max|dtau_module - dtau_OpenSim| {e_idn:.1e} N m over {n} cases")
    R.check("d", "upward force under the foot lowers tau[pelvis_ty] by Fy (module and OpenSim)",
            all(abs(dtau[k, ity] + 700.0) <= 1e-9 for k in range(n)),
            f"dtau[pelvis_ty] in [{dtau[:, ity].min():.6f}, {dtau[:, ity].max():.6f}] N for Fy = +700 N")
    R.check("d", "vertical GRF line anterior of a joint: the ID generalised force decreases (internal flexor/"
            "extensor/plantarflexor demand), the external load's J^T f increases (+ = knee extension, hip "
            "flexion, ankle dorsiflexion); posterior: opposite", ok_all, " || ".join(rows))
    # physiological stance pattern on the AB06 treadmill npz
    zpath = os.path.join(NPZ_ROOT, ab, "treadmill", "treadmill_01_01.npz")
    with np.load(zpath, allow_pickle=False) as z:
        st, valid, tt_ = z["stance_r"].astype(bool), z["valid"].astype(bool), z["tau_target"].astype(float)
        tid = z["tau_id"].astype(float)
        cn = [str(x) for x in z["coord_names"]]
        mass = float(z["mass_model"])
    tid = tid[:, [cn.index(x) for x in TARGETS]]
    d = np.diff(np.r_[0, st.astype(int), 0])
    s0, s1 = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    phase = np.full(st.size, np.nan)
    for i0, i1 in zip(s0, s1):
        if i1 - i0 >= 60:
            phase[i0:i1] = (np.arange(i0, i1) - i0) / (i1 - i0)
    win = {"hip 0-20 %": (0, 0.0, 0.2, -1), "hip 85-100 %": (0, 0.85, 1.01, 1), "knee 50-80 %": (1, 0.5, 0.8, -1),
           "ankle 40-80 %": (2, 0.4, 0.8, -1), "knee 10-30 % (info)": (1, 0.1, 0.3, 0)}
    vals, ok = {}, True
    for k, (j, lo, hi, sgn) in win.items():
        m_ = valid & (phase >= lo) & (phase < hi)
        vals[k] = (float(np.nanmean(tt_[m_, j]) / mass), float(np.nanmean(tid[m_, j]) / mass), int(m_.sum()))
        if sgn:
            ok &= np.sign(vals[k][0]) == sgn and np.sign(vals[k][1]) == sgn
    ok &= vals["ankle 40-80 %"][0] < -0.8
    R.check("d", f"{ab} treadmill_01_01 stance pattern (N m/kg): hip extensor early / flexor late, knee flexor and "
            "ankle plantarflexor in mid-late stance, for tau_target and the released id", ok,
            "; ".join(f"{k}: target {v[0]:+.3f}, released id {v[1]:+.3f} (n {v[2]})" for k, v in vals.items()))
    m_ = valid & st & np.isfinite(tid).all(1)
    cc = [float(np.corrcoef(tt_[m_, j], tid[m_, j])[0, 1]) for j in range(3)]
    rr = [float(np.sqrt(np.mean((tt_[m_, j] - tid[m_, j]) ** 2)) / mass) for j in range(3)]
    R.check("d", f"{ab} treadmill_01_01: tau_target has the released id's sign convention (valid stance frames)",
            min(cc) > 0.99, f"corr hip/knee/ankle {np.round(cc, 4).tolist()}, RMS diff {np.round(rr, 4).tolist()} "
            f"N m/kg over {int(m_.sum())} frames")


# ---------------------------------------------------------------------------------------------
# section e: order
# ---------------------------------------------------------------------------------------------
def section_e(R, a):
    ab = "AB06"
    path = model_path(ab)
    pm = PL.PhysicsModel(path)
    ref = RefModel(path)
    x = xml_model_info(path)
    R.check("e", "coord_names == CoordinateSet API order == XML document order == expected list",
            pm.coord_names == ref.names == x["coords"] == EXPECTED, f"{pm.coord_names}")
    R.check("e", "target_idx", tuple(pm.target_idx[n] for n in TARGETS) == TARGET_IDX
            and all(pm.coord_names[pm.target_idx[n]] == n for n in TARGETS), f"{pm.target_idx}")
    u_mine = [ref.names[i] for i in np.argsort(ref.uidx)]
    tree = ref.model.getCoordinateNamesInMultibodyTreeOrder()
    tree = [tree.getElt(i) for i in range(tree.size())]
    R.check("e", "u_order == state-variable U order == Model.getCoordinateNamesInMultibodyTreeOrder",
            pm.u_order == u_mine == tree, f"{pm.u_order}")
    checked = []
    ok_ik, ok_id = True, True
    for mode in ("treadmill", "levelground", "ramp", "stair"):
        stem = stems(ab, mode)[0]
        ikc, _ = table(mat_path(ab, mode, "ik", stem))
        idc, _ = table(mat_path(ab, mode, "id", stem))
        ok_ik &= ikc[1:] == pm.coord_names and ikc[0] == "Header"
        idn = [tool_name(c) for c in idc[1:]]
        ok_id &= idn == pm.u_order
        checked.append(stem)
    R.check("e", "ik columns == coord_names; released id columns == u_order (tree order)", ok_ik and ok_id,
            f"ik {ok_ik}, id {ok_id} on {checked}")
    # brute-force IDN by names on a real trajectory
    stem = [s for s in stems(ab, "ramp")][0]
    ik = table_df(mat_path(ab, "ramp", "ik", stem))
    r = pm.run_ik_table(ik, 6.0)
    names = pm.coord_names
    fr = np.linspace(0, len(ik) - 1, 120).astype(int)
    perm = [names.index(nm) for nm in ref.names]
    e_n, e_id = 0.0, 0.0
    for k in fr:
        qk, qdk, qddk = r["q"][k, perm], r["qd"][k, perm], r["qdd"][k, perm]
        ti = ref.idn(0.0, qk, qdk, qddk)
        tm = r["tau0"][k, perm]
        sc = max(1.0, float(np.max(np.abs(tm))))
        e_n = max(e_n, float(np.max(np.abs(ti - tm)) / sc))
        tn = ref.idn_identity_map(0.0, qk, qdk, qddk)
        e_id = max(e_id, float(np.max(np.abs(tn - tm)) / sc))
    R.check("e", f"{ab} ramp {stem}: tau0 == InverseDynamicsSolver mapped by coordinate names (120 frames)",
            e_n <= 1e-10, f"max rel diff {e_n:.1e}; negative control without the U remap {e_id:.2e}")
    R.check("e", "negative control (U order taken as CoordinateSet order) is detected", e_id > 1e-3,
            f"{e_id:.2e}", "major")


# ---------------------------------------------------------------------------------------------
# section f: units
# ---------------------------------------------------------------------------------------------
def osf_kinematics(mot, t_eval, names, model_path_):
    """OpenSim's own chain: Storage.pad(n/2), lowpassIIR(6), convertDegreesToRadians, GCVSplineSet(5)."""
    osim = osim_mod()
    model = osim.Model(model_path_)
    model.initSystem()
    sto = osim.Storage(mot)
    sto.pad(sto.getSize() // 2)
    sto.lowpassIIR(6.0)
    model.getSimbodyEngine().convertDegreesToRadians(sto)
    spl = osim.GCVSplineSet(5, sto)
    d1 = osim.StdVectorInt()
    d1.append(0)
    d2 = osim.StdVectorInt()
    d2.append(0)
    d2.append(0)
    out = np.zeros((3, len(t_eval), len(names)))
    for j, nm in enumerate(names):
        f = spl.get(nm)
        for k, tk in enumerate(t_eval):
            x = osim.Vector(1, float(tk))
            out[0, k, j] = f.calcValue(x)
            out[1, k, j] = f.calcDerivative(d1, x)
            out[2, k, j] = f.calcDerivative(d2, x)
    return out


def section_f(R, a):
    ab = "AB06"
    path = model_path(ab)
    pm = PL.PhysicsModel(path)
    names = pm.coord_names
    work = os.path.join(a.out, "units_f")
    os.makedirs(work, exist_ok=True)
    stem = "levelground_cw_normal_01_01" if "levelground_cw_normal_01_01" in stems(ab, "levelground") \
        else stems(ab, "levelground")[0]
    ik = table_df(mat_path(ab, "levelground", "ik", stem))
    r = pm.run_ik_table(ik, 6.0)
    raw = ik[names].to_numpy()
    sl = {}
    for j, nm in enumerate(names):
        if nm in ZERO_COORDS:
            continue
        x = raw[:, j] - raw[:, j].mean()
        y = r["q"][:, j] - r["q"][:, j].mean()
        sl[nm] = float((x @ y) / (x @ x))
    rot_s = np.array([v for k, v in sl.items() if k not in TRANS])
    tr_s = np.array([sl[k] for k in TRANS])
    R.check("f", "q = deg2rad(ik) for rotations, metres unchanged for pelvis translations (slope fit)",
            np.all(np.abs(rot_s / (np.pi / 180) - 1) < 0.02) and np.all(np.abs(tr_s - 1) < 0.02),
            f"rotational slopes / (pi/180): {np.min(rot_s) / (np.pi / 180):.4f}..{np.max(rot_s) / (np.pi / 180):.4f}; "
            f"translation slopes {tr_s.round(4).tolist()}")
    # OpenSim's own kinematics chain on a segment
    seg = ik.iloc[400:1000].reset_index(drop=True)
    mot = os.path.join(work, f"{stem}_seg.mot")
    ik_to_mot(seg, mot)
    rs = pm.run_ik_table(seg, 6.0)
    osf = osf_kinematics(mot, rs["t"], names, path)
    eq = float(np.max(np.abs(osf[0] - rs["q"])))
    eqd = float(np.max(np.abs(osf[1] - rs["qd"])))
    eqdd = float(np.max(np.abs(osf[2] - rs["qdd"])))
    R.check("f", f"module kinematics == OpenSim Storage.pad/lowpassIIR/deg2rad/GCVSplineSet(5) ({len(seg)} frames)",
            eq <= 1e-9 and eqd <= 1e-7 and eqdd <= 1e-5,
            f"max|diff| q {eq:.1e} rad|m, qd {eqd:.1e} /s, qdd {eqdd:.1e} /s^2 (|qdd| up to "
            f"{np.max(np.abs(rs['qdd'])):.0f})")
    # qd, qdd are derivatives in seconds of q (central differences)
    dt = float(np.mean(np.diff(r["t"])))
    cq = (r["q"][2:] - r["q"][:-2]) / (2 * dt)
    cqd = (r["qd"][2:] - r["qd"][:-2]) / (2 * dt)
    e1 = float(np.max(np.abs(cq - r["qd"][1:-1])) / np.max(np.abs(r["qd"])))
    e2 = float(np.max(np.abs(cqd - r["qdd"][1:-1])) / np.max(np.abs(r["qdd"])))
    R.check("f", "qd and qdd are time derivatives (per second) of q and qd", e1 < 1e-2 and e2 < 1e-2,
            f"central-difference rel diff qd {e1:.1e}, qdd {e2:.1e} (dt {dt * 1e3:.3f} ms)")
    # p_ref vs heel marker (mm -> m)
    for mode, st_ in (("treadmill", "treadmill_01_01"), ("levelground", stem)):
        mk = table_df(mat_path(ab, mode, "markers", st_))
        ikm = table_df(mat_path(ab, mode, "ik", st_)) if st_ != stem else ik
        rm = r if st_ == stem else pm.run_ik_table(ikm, 6.0)
        tm = mk["Header"].to_numpy()
        j, ok = match_rows(rm["t"], tm, 1e-6)
        heel = mk[["R_Heel_x", "R_Heel_y", "R_Heel_z"]].to_numpy()[j] / 1000.0
        dd = np.linalg.norm(rm["p_ref"] - heel, axis=1)
        dd = dd[ok & np.isfinite(dd)]
        R.check("f", f"{ab} {mode} {st_}: p_ref (calcn_r origin) vs R_Heel marker/1000",
                np.median(dd) < 0.10 and np.percentile(dd, 99) < 0.15,
                f"distance median {np.median(dd) * 100:.1f} cm, p99 {np.percentile(dd, 99) * 100:.1f} cm, "
                f"max {dd.max() * 100:.1f} cm ({dd.size} frames)")


# ---------------------------------------------------------------------------------------------
# section g: zero / locked coordinates
# ---------------------------------------------------------------------------------------------
def section_g(R, a):
    ab = "AB06"
    path = model_path(ab)
    pm = PL.PhysicsModel(path)
    names = pm.coord_names
    work = os.path.join(a.out, "zero_g")
    os.makedirs(work, exist_ok=True)
    zmax, got = {}, []
    for mode in ("treadmill", "levelground", "ramp", "stair"):
        for stem in stems(ab, mode)[:3]:
            cols, vals = table(mat_path(ab, mode, "ik", stem))
            for zc in ZERO_COORDS:
                zmax[zc] = max(zmax.get(zc, 0.0), float(np.max(np.abs(vals[:, cols.index(zc)]))))
            got.append(stem)
    R.check("g", "mtp_angle_r/l and lumbar_* are identically 0 in the ik data", max(zmax.values()) == 0.0,
            f"max|value| {zmax} over {len(got)} AB06 trials", "major")
    stem = stems(ab, "stair")[1]
    ik = table_df(mat_path(ab, "stair", "ik", stem))
    seg = ik.iloc[200:901].reset_index(drop=True)          # 701 frames (odd length, pad 350)
    r = pm.run_ik_table(seg, 6.0)
    perm_cols = ["Header"] + list(np.random.default_rng(5).permutation([c for c in seg.columns if c != "Header"]))
    rp = pm.run_ik_table(seg[perm_cols], 6.0)
    dp = max(float(np.max(np.abs(rp[k] - r[k]))) for k in ("q", "qd", "qdd", "tau0", "B", "p_ref"))
    R.check("g", "ik columns are read by name (shuffled column order gives identical results)", dp == 0.0,
            f"max|diff| {dp:.1e}", "major")
    bad = seg.copy()
    bad.loc[10, "knee_angle_r"] = np.nan
    bad2 = seg.copy()
    bad2.loc[10, "Header"] = bad2.loc[10, "Header"] + 0.001
    raised = []
    for b_ in (bad, bad2):
        try:
            pm.kinematics_from_ik(b_, 6.0)
            raised.append(False)
        except ValueError:
            raised.append(True)
    R.check("g", "kinematics_from_ik raises on a NaN coordinate and on a non-uniform time column", all(raised),
            f"NaN raises {raised[0]}, non-uniform time raises {raised[1]}", "minor")
    off = [names.index(x) for x in OFF_PATH]
    R.check("g", f"{ab} {stem}: B rows of the 11 off-path coordinates exactly 0 on a real trajectory",
            not np.any(r["B"][:, off, :]), f"max|B| {np.max(np.abs(r['B'][:, off, :])):.1e}")
    mot = os.path.join(work, f"{stem}_seg.mot")
    ik_to_mot(seg, mot)
    labels, data = run_tool(path, mot, work, "zero_noload", r["t"][0], r["t"][-1])
    j, ok = match_rows(r["t"], data[:, 0])
    ez = {}
    for zc in ZERO_COORDS:
        k = labels.index(zc + "_moment")
        ez[zc] = (float(np.max(np.abs(r["tau0"][ok, names.index(zc)] - data[j[ok], k]))),
                  float(np.sqrt(np.mean(data[j[ok], k] ** 2))))
    R.check("g", "tau0 rows of the zero coordinates == TOOL", all(v[0] <= 1e-7 * max(1, v[1]) for v in ez.values()),
            "; ".join(f"{k}: max|diff| {v[0]:.1e} (RMS {v[1]:.3f} N m)" for k, v in ez.items()))
    # ik without the zero columns -> defaults (0) -> identical results
    seg2 = seg.drop(columns=list(ZERO_COORDS))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        r2 = pm.run_ik_table(seg2, 6.0)
    dz = max(float(np.max(np.abs(r2[k] - r[k]))) for k in ("q", "qd", "qdd", "tau0", "B", "p_ref"))
    R.check("g", "ik table without the 5 zero columns gives identical results (defaults = 0) and warns",
            dz == 0.0 and any("lacks" in str(w_.message) for w_ in caught),
            f"max|diff| {dz:.1e}; warnings {[str(w_.message)[:60] for w_ in caught]}", "minor")
    # locked copy of the model
    txt = open(path).read()
    import re
    lk = txt
    for zc in ZERO_COORDS:
        pat = re.compile(r'(<Coordinate name="' + zc + r'">.*?<locked>)false(</locked>)', re.S)
        lk, nsub = pat.subn(r"\1true\2", lk, count=1)
        if nsub != 1:
            raise RuntimeError(f"could not lock {zc}")
    lpath = os.path.join(work, f"{ab}_locked_zero_coords.osim")
    with open(lpath, "w") as fh:
        fh.write(lk)
    try:
        pml = PL.PhysicsModel(lpath)
        rl = pml.run_ik_table(seg, 6.0)
        dl = max(float(np.max(np.abs(rl[k] - r[k]))) for k in ("tau0", "B", "p_ref"))
        R.check("g", "model copy with the 5 zero coordinates locked: PhysicsModel loads and gives the same "
                "tau0/B/p_ref", dl <= 1e-9, f"max|diff| {dl:.1e} (locked {pml.locked})", "minor")
    except Exception as exc:
        R.check("g", "model copy with the 5 zero coordinates locked: PhysicsModel loads", False,
                f"{type(exc).__name__}: {exc} (none of the 22 Camargo models has a locked coordinate, section m)",
                "minor")
    lab2, dat2 = run_tool(lpath, mot, work, "locked_noload", r["t"][0], r["t"][-1])
    j2, ok2 = match_rows(r["t"], dat2[:, 0])
    el = max(float(np.max(np.abs(r["tau0"][ok2, names.index(tool_name(lb))] - dat2[j2[ok2], k])))
             for k, lb in enumerate(lab2[1:], start=1))
    R.info("g", "TOOL with the locked copy vs module (unlocked model)", f"max|diff| over 23 columns {el:.1e}")


# ---------------------------------------------------------------------------------------------
# section h: CLI
# ---------------------------------------------------------------------------------------------
def section_h(R, a):
    ab = "AB06"
    path = model_path(ab)
    stem = stems(ab, "stair")[0]
    ikp = mat_path(ab, "stair", "ik", stem)
    work = os.path.join(a.out, "cli_h")
    os.makedirs(work, exist_ok=True)
    pm = PL.PhysicsModel(path)
    ik = table_df(ikp)
    r = pm.run_ik_table(ik, 6.0)
    for tag, extra in (("default", []), ("nofilter", ["--cutoff", "-1"])):
        out = os.path.join(work, f"cli_{stem}_{tag}.npz")
        if os.path.exists(out):
            os.remove(out)
        tic = time.perf_counter()
        res = subprocess.run([sys.executable, "-I", os.path.join(HERE, "physics_layer.py"), path, ikp, "--out", out]
                             + extra, cwd=HERE, capture_output=True, text=True)
        el = time.perf_counter() - tic
        R.check("h", f"CLI {tag}: exit status 0 and output written", res.returncode == 0 and os.path.exists(out),
                f"rc {res.returncode}, {el:.1f} s; stderr tail {res.stderr[-300:]!r}")
        if res.returncode != 0:
            continue
        with np.load(out, allow_pickle=False) as z:
            keys = sorted(z.files)
            arr = {k: z[k] for k in z.files}
        n = len(ik)
        shapes = {"t": (n,), "q": (n, 23), "qd": (n, 23), "qdd": (n, 23), "tau0": (n, 23), "B": (n, 23, 6),
                  "p_ref": (n, 3), "coord_names": (23,), "mass": ()}
        ok_keys = keys == sorted(shapes)
        ok_shapes = all(arr[k].shape == s for k, s in shapes.items() if k in arr)
        ok_dtype = all(arr[k].dtype == np.float64 for k in ("t", "q", "qd", "qdd", "tau0", "B", "p_ref", "mass") if k in arr)
        ok_fin = all(np.all(np.isfinite(arr[k])) for k in ("t", "q", "qd", "qdd", "tau0", "B", "p_ref", "mass") if k in arr)
        R.check("h", f"CLI {tag}: keys, shapes, float64, finite", ok_keys and ok_shapes and ok_dtype and ok_fin,
                f"keys {keys}; shapes ok {ok_shapes}; float64 {ok_dtype}; finite {ok_fin}", "major")
        if tag == "default":
            d = max(float(np.max(np.abs(arr[k] - r[k]))) for k in ("t", "q", "qd", "qdd", "tau0", "B", "p_ref"))
            R.check("h", "CLI default == in-process run_ik_table(ik, 6), names and mass",
                    d == 0.0 and [str(x) for x in arr["coord_names"]] == pm.coord_names
                    and float(arr["mass"]) == pm.mass and np.array_equal(arr["t"], ik["Header"].to_numpy()),
                    f"max|diff| {d:.1e}; mass {float(arr['mass']):.6f}", "major")
        else:
            names = pm.coord_names
            raw = ik[names].to_numpy().copy()
            rot = np.array([nm not in TRANS for nm in names])
            raw[:, rot] = np.deg2rad(raw[:, rot])
            dq = float(np.max(np.abs(arr["q"] - raw)))
            R.check("h", "CLI --cutoff -1: q == deg2rad(ik) exactly at the frames (no filter, interpolating spline)",
                    dq <= 1e-10, f"max|diff| {dq:.1e}", "minor")
        R.info("h", f"CLI {tag} stdout", res.stdout.strip().replace("\n", " | ")[:700])


# ---------------------------------------------------------------------------------------------
# section i: converted npz files
# ---------------------------------------------------------------------------------------------
_PM = {}


def _pm(ab):
    if ab not in _PM:
        _PM[ab] = PL.PhysicsModel(model_path(ab))
    return _PM[ab]


def osim_filter_segments(w, known, t, work, tag):
    """OpenSim Storage.pad(L//2) + lowpassIIR(6) per known segment of w (n, 6)."""
    osim = osim_mod()
    out = np.full(w.shape, np.nan)
    d = np.diff(np.r_[0, known.astype(int), 0])
    s0, s1 = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    for k, (i0, i1) in enumerate(zip(s0, s1)):
        if i1 - i0 < 51:
            continue
        p = os.path.join(work, f"{tag}_seg{k}.sto")
        write_mot(p, t[i0:i1], [f"w{j}" for j in range(6)], w[i0:i1], False, "w")
        st = osim.Storage(p)
        st.pad(st.getSize() // 2)
        st.lowpassIIR(6.0)
        ta = osim.ArrayDouble()
        st.getTimeColumn(ta)
        tt = ta.getAsVector().to_numpy()
        M = np.zeros((tt.size, 6))
        for jj in range(6):
            col = osim.ArrayDouble()
            st.getDataColumn(f"w{jj}", col, -1e300)   # default startTime 0 would drop padded t < 0
            M[:, jj] = col.getAsVector().to_numpy()
        j, ok = match_rows(t[i0:i1], tt, 1e-6)
        if not ok.all():
            raise RuntimeError("filtered storage rows do not match the segment times")
        out[i0:i1] = M[j]
        os.remove(p)
    return out


def _i_worker(task):
    ab, mode, stem, do_plates, work = task
    res = dict(ab=ab, mode=mode, stem=stem)
    try:
        zp = os.path.join(NPZ_ROOT, ab, mode, stem + ".npz")
        with np.load(zp, allow_pickle=False) as z:
            Z = {k: z[k] for k in z.files}
        pm = _pm(ab)
        names = pm.coord_names
        n = Z["t"].shape[0]
        res["n"] = n
        res["keys"] = sorted(Z)
        res["dtypes_ok"] = all(Z[k].dtype == np.float32 for k in ("q", "qd", "qdd", "tau0", "B", "p_ref", "w_raw",
                                                                   "w_filt", "tau_target", "tau_id"))
        res["shapes_ok"] = (Z["q"].shape == (n, 23) and Z["tau0"].shape == (n, 23) and Z["B"].shape == (n, 3, 6)
                            and Z["p_ref"].shape == (n, 3) and Z["w_filt"].shape == (n, 6)
                            and Z["tau_target"].shape == (n, 3))
        res["names_ok"] = ([str(x) for x in Z["coord_names"]] == names
                           and [str(x) for x in Z["target_names"]] == list(TARGETS))
        res["mass_ok"] = float(Z["mass_model"]) == pm.mass
        known = Z["known"].astype(bool)
        tt = Z["tau_target"].astype(float)
        idx = [names.index(x) for x in TARGETS]
        tau0 = Z["tau0"].astype(float)
        B = Z["B"].astype(float)
        wf = Z["w_filt"].astype(float)
        rec = tau0[:, idx] + np.einsum("nij,nj->ni", B, wf)
        bound = EPS32 * (np.abs(tau0[:, idx]) + np.einsum("nij,nj->ni", np.abs(B), np.abs(wf)) + np.abs(rec)) + 1e-6
        kk = known & np.isfinite(rec).all(1)
        res["id_ratio"] = float(np.max(np.abs(tt[kk] - rec[kk]) / bound[kk])) if kk.any() else 0.0
        res["id_abs"] = float(np.max(np.abs(tt[kk] - rec[kk]))) if kk.any() else 0.0
        res["nan_ok"] = (np.array_equal(~np.isfinite(tt).any(1), ~known)
                         and np.array_equal(~np.isfinite(wf).any(1), ~known)
                         and np.isfinite(tt[known]).all() and np.isfinite(wf[known]).all())
        res["n_known"] = int(known.sum())
        valid = Z["valid"].astype(bool)
        res["valid_in_known"] = bool(np.all(known[valid]))
        # A1 4(b) margins and A2.2 minimum known segment length
        unk = np.flatnonzero(~known)
        vi = np.flatnonzero(valid)
        if unk.size and vi.size:
            pos = np.searchsorted(unk, vi)
            dl = np.where(pos > 0, vi - unk[np.clip(pos - 1, 0, unk.size - 1)], 10 ** 9)
            dr = np.where(pos < unk.size, unk[np.clip(pos, 0, unk.size - 1)] - vi, 10 ** 9)
            res["min_margin"] = int(np.min(np.minimum(dl, dr)))
        else:
            res["min_margin"] = 10 ** 9
        t = Z["t"].astype(float)
        res["edge_ok"] = bool(np.all((t[valid] - t[0] >= 0.5 - 1e-6) & (t[-1] - t[valid] >= 0.5 - 1e-6)))
        lab = Z["label"]
        res["idle_ok"] = not np.any(lab[valid] == "idle")
        d = np.diff(np.r_[0, known.astype(int), 0])
        lens = np.flatnonzero(d == -1) - np.flatnonzero(d == 1)
        res["min_known_seg"] = int(lens.min()) if lens.size else 0
        # fresh module run on the raw ik
        ik = table_df(mat_path(ab, mode, "ik", stem))
        r = pm.run_ik_table(ik, 6.0)
        res["t_equal"] = bool(np.array_equal(r["t"], Z["t"]))
        dd = {}
        for k in ("q", "qd", "qdd", "tau0", "p_ref"):
            x32 = r[k].astype(np.float32)
            dd[k] = (bool(np.array_equal(x32, Z[k])),
                     float(np.max(np.abs(r[k] - Z[k].astype(float)) / (np.abs(r[k]) + 1e-30))))
        Bt = r["B"][:, [pm.target_idx[nm] for nm in TARGETS], :]
        dd["B"] = (bool(np.array_equal(Bt.astype(np.float32), Z["B"])),
                   float(np.max(np.abs(Bt - Z["B"].astype(float)))))
        res["recompute"] = dd
        # the identity with the fresh float64 tau0/B and the stored w_filt
        rec64 = r["tau0"][:, idx] + np.einsum("nij,nj->ni", Bt, wf)
        b64 = EPS32 * (np.abs(rec64) + np.einsum("nij,nj->ni", np.abs(Bt), np.abs(wf))) + 1e-6
        res["id64_ratio"] = float(np.max(np.abs(tt[kk] - rec64[kk]) / b64[kk])) if kk.any() else 0.0
        # tau_id stored vs the released id by column name
        idt = table_df(mat_path(ab, mode, "id", stem))
        if np.array_equal(idt["Header"].to_numpy(), Z["t"]):
            ref_id = np.column_stack([idt[nm + ("_force" if nm in TRANS else "_moment")].to_numpy() for nm in names])
            same_nan = np.array_equal(np.isnan(ref_id), np.isnan(Z["tau_id"]))
            fin = np.isfinite(ref_id)
            res["tau_id_ok"] = bool(same_nan and np.array_equal(ref_id[fin].astype(np.float32), Z["tau_id"][fin]))
        else:
            res["tau_id_ok"] = None
        if do_plates:
            res.update(_plates_check(ab, mode, stem, Z, work, r["p_ref"]))
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"
    return res


def _plates_check(ab, mode, stem, Z, work, p_ref64):
    """w_raw == sum over a subset of plates of [F, (COP - p_ref) x F] at the ik frames; w_filt == OpenSim filter.
    p_ref64: the float64 calcn_r origin of a fresh module run (bitwise equal to the stored float32 p_ref after
    rounding, section i); the float32 copy itself would add |F| x 3e-7 m ~ 2e-4 N m of rounding."""
    out = {}
    fpc, fpv = table(mat_path(ab, mode, "fp", stem))
    tf = fpv[:, 0]
    t = Z["t"].astype(float)
    k = np.rint((t - tf[0]) * 1000.0).astype(int)
    okk = (k >= 0) & (k < tf.size)
    k = np.clip(k, 0, tf.size - 1)
    out["fp_on_ik_clock"] = float(np.max(np.abs(tf[k[okk]] - t[okk]))) if okk.any() else np.inf
    plates = [c[:-3] for c in fpc if c.endswith("_vx")]
    FP = {}
    for p in plates:
        F = np.column_stack([fpv[k, fpc.index(p + s)] for s in ("_vx", "_vy", "_vz")])
        C = np.column_stack([fpv[k, fpc.index(p + s)] for s in ("_px", "_py", "_pz")])
        FP[p] = (F, C)
    wr = Z["w_raw"].astype(float)
    pr = np.asarray(p_ref64, dtype=float)
    nz = np.flatnonzero(np.any(wr[:, :3] != 0, axis=1))
    expl, emom, emom_rel = 0, 0.0, 0.0
    import itertools
    for i in nz:
        loaded = [p for p in plates if FP[p][0][i, 1] > 20.0 and np.all(np.isfinite(FP[p][0][i]))]
        best = None
        for m_ in range(1, len(loaded) + 1):
            for sub in itertools.combinations(loaded, m_):
                Fs = sum(FP[p][0][i] for p in sub)
                if np.max(np.abs(Fs - wr[i, :3])) <= 2e-3 * max(1.0, np.max(np.abs(Fs))):
                    best = sub
                    break
            if best:
                break
        if best is None:
            continue
        expl += 1
        M = sum(np.cross(FP[p][1][i] - pr[i], FP[p][0][i]) for p in best)
        em = float(np.max(np.abs(M - wr[i, 3:])))
        emom = max(emom, em)
        emom_rel = max(emom_rel, em / (EPS32 * max(1.0, float(np.max(np.abs(M))))))   # in float32 ulps
    out["w_nonzero"] = int(nz.size)
    out["w_explained"] = expl
    out["w_mom_abs"] = emom
    out["w_mom_rel"] = emom_rel
    # w_filt vs OpenSim's own filter of the stored w_raw per known segment
    known = Z["known"].astype(bool)
    wo = osim_filter_segments(wr, known, t, work, f"{ab}_{mode}_{stem}")
    wf = Z["w_filt"].astype(float)
    m = known & np.isfinite(wo).all(1)
    sc = max(1.0, float(np.max(np.abs(wr))))
    out["wfilt_rel"] = float(np.max(np.abs(wo[m] - wf[m])) / sc) if m.any() else 0.0
    out["wfilt_frames"] = int(m.sum())
    return out


def section_i(R, a):
    import multiprocessing as mp
    work = os.path.join(a.out, "npz_i")
    os.makedirs(work, exist_ok=True)
    tasks = []
    for ab in a.npz_subjects.split(","):
        root = os.path.join(NPZ_ROOT, ab)
        for mode in ("treadmill", "levelground", "ramp", "stair"):
            d = os.path.join(root, mode)
            if not os.path.isdir(d):
                continue
            ss = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz"))
            for k, s in enumerate(ss):
                tasks.append((ab, mode, s, a.plates == "all" or k % 6 == 0, work))
    paths = []
    for ab, mode, s, dp, _ in tasks:
        paths += [mat_path(ab, mode, "ik", s), mat_path(ab, mode, "id", s)]
        if dp:
            paths.append(mat_path(ab, mode, "fp", s))
    tic = time.perf_counter()
    decode(paths)
    print(f"  (decoded {len(paths)} files in {time.perf_counter() - tic:.1f} s)", flush=True)
    tic = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.jobs) as pool:
        res = pool.map(_i_worker, tasks, chunksize=1)
    print(f"  ({len(res)} npz checked in {time.perf_counter() - tic:.1f} s with {a.jobs} workers)", flush=True)
    errs = [x for x in res if "error" in x]
    R.check("i", "every npz could be checked", not errs,
            f"{len(res) - len(errs)}/{len(res)} ok" + (f"; first error {errs[0]['stem']}: {errs[0]['error'][:400]}" if errs else ""))
    res = [x for x in res if "error" not in x]
    if not res:
        return
    keys = sorted(PLX for PLX in res[0]["keys"])
    exp_keys = sorted(["t", "q", "qd", "qdd", "tau0", "B", "p_ref", "w_raw", "w_filt", "tau_target", "tau_id",
                       "speed_mps", "gc_right", "valid", "stance_r", "on_plate_r", "known", "mixed", "label",
                       "subject", "mode", "trial", "incline_deg", "stair_in", "leading_leg", "mass_model",
                       "mass_info", "height_m", "coord_names", "target_names", "schema_version"])
    R.check("i", "schema: keys, float32 dtypes, shapes (B (n,3,6)), coord/target names, mass_model == model mass",
            all(x["keys"] == exp_keys and x["dtypes_ok"] and x["shapes_ok"] and x["names_ok"] and x["mass_ok"] for x in res),
            f"{len(res)} files; keys {keys == exp_keys}; bad dtypes {[x['stem'] for x in res if not x['dtypes_ok']][:5]}; "
            f"bad shapes {[x['stem'] for x in res if not x['shapes_ok']][:5]}; bad names "
            f"{[x['stem'] for x in res if not x['names_ok']][:5]}; bad mass {[x['stem'] for x in res if not x['mass_ok']][:5]}",
            "major")
    worst = max(res, key=lambda x: x["id_ratio"])
    R.check("i", "tau_target == tau0[targets] + B @ w_filt within float32 rounding (stored arrays)",
            worst["id_ratio"] <= 1.0,
            f"max |diff|/bound {worst['id_ratio']:.3f} ({worst['stem']}), max |diff| "
            f"{max(x['id_abs'] for x in res):.2e} N m; known frames {sum(x['n_known'] for x in res)}")
    worst = max(res, key=lambda x: x["id64_ratio"])
    R.check("i", "tau_target == float64 module tau0[targets] + B[targets] @ stored w_filt within float32 rounding",
            worst["id64_ratio"] <= 1.0, f"max |diff|/bound {worst['id64_ratio']:.3f} ({worst['stem']})")
    R.check("i", "NaN pattern: tau_target and w_filt NaN exactly where not known, finite where known",
            all(x["nan_ok"] for x in res), f"bad {[x['stem'] for x in res if not x['nan_ok']][:5]}", "major")
    rc = {k: (all(x["recompute"][k][0] for x in res), max(x["recompute"][k][1] for x in res))
          for k in ("q", "qd", "qdd", "tau0", "p_ref", "B")}
    R.check("i", "stored q, qd, qdd, tau0, p_ref, B == float32 of a fresh module run on the raw ik (bitwise); "
            "B == module B rows of hip_flexion_r, knee_angle_r, ankle_angle_r by name",
            all(v[0] for v in rc.values()) and all(x["t_equal"] for x in res),
            "; ".join(f"{k}: bitwise {v[0]}, max rel/abs diff {v[1]:.1e}" for k, v in rc.items())
            + f"; t equal {all(x['t_equal'] for x in res)}")
    tid = [x["tau_id_ok"] for x in res]
    R.check("i", "stored tau_id == released id mapped by coordinate name (float32, NaN preserved)",
            all(v is not False for v in tid),
            f"ok {sum(v is True for v in tid)}, clock differs {sum(v is None for v in tid)}, "
            f"bad {[x['stem'] for x in res if x['tau_id_ok'] is False][:5]}", "major")
    R.check("i", "mask: valid within known, >= 25 frames from unknown, >= 0.5 s from the ends, not idle; known "
            "segments >= 51 frames (A1 4(b-c), A2.2)",
            all(x["valid_in_known"] and x["min_margin"] >= 25 and x["edge_ok"] and x["idle_ok"]
                and (x["min_known_seg"] >= 51 or x["n_known"] == 0) for x in res),
            f"min margin {min(x['min_margin'] for x in res)}, shortest known segment "
            f"{min(x['min_known_seg'] for x in res if x['n_known'])}", "major")
    pl = [x for x in res if "w_nonzero" in x]
    if pl:
        R.check("i", "w_raw: every loaded frame equals a plate subset's [F, (COP - p_ref) x F] with the stored p_ref "
                "(fp sampled on the ik clock)",
                all(x["w_explained"] == x["w_nonzero"] for x in pl) and max(x["w_mom_rel"] for x in pl) <= 2.0
                and max(x["fp_on_ik_clock"] for x in pl) <= 1e-6,
                f"{len(pl)} trials; explained {sum(x['w_explained'] for x in pl)}/{sum(x['w_nonzero'] for x in pl)} "
                f"frames; moment max|diff| {max(x['w_mom_abs'] for x in pl):.2e} N m ("
                f"{max(x['w_mom_rel'] for x in pl):.2f} float32 ulps of max(1,|M|)); fp vs ik clock "
                f"{max(x['fp_on_ik_clock'] for x in pl):.1e} s",
                "major")
        R.check("i", "w_filt == OpenSim Storage.pad + lowpassIIR(6) of w_raw per known segment",
                max(x["wfilt_rel"] for x in pl) <= 1e-5,
                f"max|diff|/max(1,max|w_raw|) {max(x['wfilt_rel'] for x in pl):.1e} over "
                f"{sum(x['wfilt_frames'] for x in pl)} frames of {len(pl)} trials", "major")
    by_mode = {}
    for x in res:
        by_mode.setdefault(x["mode"], 0)
        by_mode[x["mode"]] += 1
    R.info("i", "npz files checked", f"{by_mode}")
    # tau_target == OpenSim ID (IDN) with the stored w_filt applied to calcn_r, at real frames
    ab = a.npz_subjects.split(",")[0]
    pm = _pm(ab)
    worst, nfr, sens = 0.0, 0, []
    for mode in ("treadmill", "levelground", "ramp", "stair"):
        d = os.path.join(NPZ_ROOT, ab, mode)
        if not os.path.isdir(d):
            continue
        stem = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz"))[0]
        with np.load(os.path.join(d, stem + ".npz"), allow_pickle=False) as z:
            Z = {k: z[k] for k in ("valid", "w_filt", "tau_target", "tau0")}
        vi = np.flatnonzero(Z["valid"] & np.isfinite(Z["tau_target"]).all(1)
                            & (np.nan_to_num(Z["w_filt"][:, 1].astype(float)) > 200.0))   # loaded (stance) frames
        if vi.size == 0:
            continue
        fr = vi[np.linspace(0, vi.size - 1, 20).astype(int)]
        r = pm.run_ik_table(table_df(mat_path(ab, mode, "ik", stem)), 6.0)
        wf = Z["w_filt"][fr].astype(float)
        tk = np.arange(fr.size, dtype=float)
        ref = RefModel(model_path(ab), loads=(tk, wf[:, :3], r["p_ref"][fr], wf[:, 3:]))
        perm = [pm.coord_names.index(nm) for nm in ref.names]
        tix = [ref.names.index(nm) for nm in TARGETS]
        for k, f_ in enumerate(fr):
            ti = ref.idn(float(k), r["q"][f_, perm], r["qd"][f_, perm], r["qdd"][f_, perm])[tix]
            tt = Z["tau_target"][f_].astype(float)
            worst = max(worst, float(np.max(np.abs(ti - tt) / (EPS32 * (np.abs(tt) + 4 * np.abs(wf[k]).sum()) + 1e-5))))
            sens.append(float(np.max(np.abs(r["tau0"][f_, [pm.coord_names.index(x) for x in TARGETS]] - tt))))
            nfr += 1
    R.check("i", f"{ab}: tau_target == OpenSim InverseDynamicsSolver with the stored w_filt as a PrescribedForce on "
            "calcn_r (one trial per mode, 20 valid loaded frames each)", worst <= 1.0 and nfr >= 60,
            f"{nfr} frames, max |diff| / float32 bound {worst:.3f}; the load term B w_filt changes the targets by "
            f"min {min(sens):.1f}, median {np.median(sens):.1f} N m (max over the 3 joints) at these frames")


# ---------------------------------------------------------------------------------------------
# section r: released id with the authors' loads
# ---------------------------------------------------------------------------------------------
def vicon_filter(x, dt, fc=6.0):
    k = (np.sqrt(2.0) - 1.0) ** -0.25
    b, a_ = butter(2, k * fc * 2.0 * dt)
    return filtfilt(b, a_, x, axis=0, padlen=6)


def authors_sides(fpc, fpv, mkc, mkv):
    """correlateForcePlates.m: loaded = vy > 100 N; plate -> foot nearer (Heel/Toe_Tip midpoint) in > 50 %."""
    tm = mkv[:, 0]
    foot = {}
    for s in ("L", "R"):
        h = np.column_stack([mkv[:, mkc.index(f"{s}_Heel_{c}")] for c in "xyz"])
        to = np.column_stack([mkv[:, mkc.index(f"{s}_Toe_Tip_{c}")] for c in "xyz"])
        foot[s] = (h + to) / 2000.0
    sides = {}
    for p in [c[:-3] for c in fpc if c.endswith("_vx")]:
        vy = np.interp(tm, fpv[:, 0], fpv[:, fpc.index(p + "_vy")])
        cop = np.column_stack([np.interp(tm, fpv[:, 0], fpv[:, fpc.index(p + s)]) for s in ("_px", "_py", "_pz")])
        pressed = vy > 100.0
        if not pressed.any():
            sides[p] = "r"
            continue
        la = np.mean((np.linalg.norm(cop - foot["L"], axis=1) < np.linalg.norm(cop - foot["R"], axis=1))[pressed])
        sides[p] = "l" if la > 0.5 else "r"
    return sides


def section_r(R, a):
    for ab, mode, stem in (("AB06", "treadmill", "treadmill_01_01"), ("AB06", "levelground", "levelground_cw_normal_01_01"),
                           ("AB09", "treadmill", "treadmill_02_01")):
        if stem not in stems(ab, mode):
            stem = stems(ab, mode)[0]
        pm = _pm(ab)
        names = pm.coord_names
        ik = table_df(mat_path(ab, mode, "ik", stem))
        r = pm.run_ik_table(ik, 6.0)
        t = r["t"]
        fpc, fpv = table(mat_path(ab, mode, "fp", stem))
        mkc, mkv = table(mat_path(ab, mode, "markers", stem))
        sides = authors_sides(fpc, fpv, mkc, mkv)
        w = np.zeros((t.size, 6))
        for p, s in sides.items():
            if s != "r":
                continue
            F = np.column_stack([np.interp(t, fpv[:, 0], fpv[:, fpc.index(p + c)]) for c in ("_vx", "_vy", "_vz")])
            C = np.column_stack([np.interp(t, fpv[:, 0], fpv[:, fpc.index(p + c)]) for c in ("_px", "_py", "_pz")])
            F = np.nan_to_num(F)
            C = np.nan_to_num(C)
            w += np.concatenate([F, np.cross(C - r["p_ref"], F)], axis=1)
        idx = [names.index(x) for x in TARGETS]
        dt = float(np.mean(np.diff(t)))
        tau = vicon_filter(r["tau0"] + np.einsum("nij,nj->ni", r["B"], w), dt)
        flip = vicon_filter(r["tau0"] - np.einsum("nij,nj->ni", r["B"], w), dt)
        idt = table_df(mat_path(ab, mode, "id", stem))
        j, ok = match_rows(t, idt["Header"].to_numpy(), 1e-6)
        ref = np.column_stack([idt[x + "_moment"].to_numpy()[j] for x in TARGETS])
        m = ok & np.isfinite(ref).all(1) & (t - t[0] > 0.5) & (t[-1] - t > 0.5)
        e = tau[m][:, idx] - ref[m]
        ef = flip[m][:, idx] - ref[m]
        rmse = np.sqrt(np.mean(e ** 2, axis=0))
        rms_ref = np.sqrt(np.mean(ref[m] ** 2, axis=0))
        R.check("r", f"{ab} {mode} {stem}: filt6(tau0 + B w_authors) vs released id (N m)",
                np.all(rmse <= 0.01), f"RMSE hip/knee/ankle {rmse.round(5).tolist()}, max "
                f"{np.max(np.abs(e), axis=0).round(4).tolist()} (released RMS {rms_ref.round(2).tolist()}); "
                f"{int(m.sum())} frames; right plates {[p for p, s in sides.items() if s == 'r']}; "
                f"probe B sign flipped RMSE {np.sqrt(np.mean(ef ** 2, axis=0)).round(1).tolist()}")


# ---------------------------------------------------------------------------------------------
SECTIONS = dict(m=section_m, a=section_a, b=section_bc, d=section_d, e=section_e, f=section_f, g=section_g,
                h=section_h, i=section_i, r=section_r, t=section_b_real, s=section_s)


def main(argv=None):
    ap = argparse.ArgumentParser(description="independent verifier v5 of physics_layer")
    ap.add_argument("--only", default="m,a,b,t,d,e,f,g,h,i,r,s", help="sections (c runs inside b)")
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--npz-subjects", default="AB06")
    ap.add_argument("--plates", default="sample", choices=["sample", "all"],
                    help="section i plate checks on every 6th trial per mode (sample) or all")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    global DECODE_DIR
    DECODE_DIR = os.path.join(a.out, "decoded")
    os.environ["VPE5_DECODE_DIR"] = DECODE_DIR
    os.makedirs(DECODE_DIR, exist_ok=True)
    R = Report()
    t_all = time.perf_counter()
    secs = [s.strip() for s in a.only.split(",") if s.strip()]
    for s in secs:
        key = "b" if s == "c" else s
        print(f"== section {s}", flush=True)
        tic = time.perf_counter()
        try:
            SECTIONS[key](R, a)
        except Exception as exc:
            traceback.print_exc()
            R.check(s, "section ran without exception", False, f"{type(exc).__name__}: {exc}", "major")
        print(f"  (section {s}: {time.perf_counter() - tic:.1f} s)", flush=True)
    fails = [x for x in R.items if x["ok"] is False]
    n_checks = sum(x["ok"] is not None for x in R.items)
    print(f"\n{n_checks} checks, {len(fails)} failed ({time.perf_counter() - t_all:.0f} s)")
    for x in fails:
        print(f"  FAIL[{x['severity']}] ({x['section']}) {x['name']} -- {x['detail']}")
    js = os.path.join(a.out, "verify_physics_exact_v5_" + "".join(secs) + ".json")
    with open(js, "w") as fh:
        json.dump(dict(items=R.items, argv=sys.argv, when=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=1)
    print(f"wrote {js}")
    return 1 if any(x["severity"] in ("blocker", "major") for x in fails) else 0


if __name__ == "__main__":
    sys.exit(main())
