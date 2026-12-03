#!/usr/bin/env python3
"""Rigid-body physics layer tau = tau0 + B w for the Camargo et al. 2021 OpenSim models.

For every frame of an ik table, the subject's scaled gait2392 model (muscles removed) gives
    tau0  (n, 23)     OpenSim inverse-dynamics generalised forces with NO external load:
                      gravity plus inertial (M qdd) and Coriolis/centrifugal terms,
    B     (n, 23, 6)  the map from one external wrench on the right foot (body calcn_r) to the
                      generalised forces,
    p_ref (n, 3)      the ground position of the calcn_r body origin, the wrench reference point,
so that OpenSim inverse dynamics with that wrench applied is exactly tau = tau0 + B @ w.

Conventions
-----------
Order      Coordinates are in CoordinateSet order, PhysicsModel.coord_names (pelvis_tilt ...
           lumbar_rotation), which is also the ik column order.  The released id tables use the
           multibody-tree order instead (PhysicsModel.u_order), so always match them by name.
Units      q in rad, and in m for pelvis_tx/ty/tz.  qd in rad/s (m/s), qdd in rad/s^2 (m/s^2).
           tau in N m for rotational coordinates and N for the pelvis translations.  w in N and
           N m.  Nothing is normalised by body mass (PhysicsModel.mass is the model's total mass).
Frame      OpenSim ground = Camargo lab frame: Y up, gravity PhysicsModel.g = (0, -9.80665, 0)
           m/s^2.  Plate forces (+y = upward force on the foot) and centres of pressure (m) are
           already expressed in this frame.
Sign       tau is the InverseDynamicsTool's generalised force,
               tau = M(q) qdd + C(q, qd) - G(q) - J^T f_ext,
           i.e. what an actuator on each coordinate must supply.  An external load on a body
           therefore reduces tau by J^T f.  Names, units and signs equal the Camargo id columns
           (<coord>_moment, pelvis_t*_force).  Standing still without external load,
           tau[pelvis_ty] = +m |g|: the residual actuator must hold the whole body up.  An upward
           ground force Fy on the right foot lowers it one for one, B[pelvis_ty, Fy] = -1
           (likewise B[pelvis_tx, Fx] = B[pelvis_tz, Fz] = -1).
Wrench     w = [Fx, Fy, Fz, Mx, My, Mz], expressed in ground.  F is the external force on body
           calcn_r with its line of action through the calcn_r origin p_ref; M is the total
           moment about p_ref.  A plate force F at centre of pressure cop with free moment m_free
           is w = wrench_at_ref(F, cop, m_free, p_ref), M = m_free + (cop - p_ref) x F.  The
           wrenches of several plates on the right foot simply add.  The dataset's
           createExternalLoads.m applies each plate force at its COP to calcn_r with no free
           moment, so m_free = 0 reproduces its inverse dynamics.  Applying the same wrench to
           toes_r instead would change only the mtp_angle_r row.
B          B = -J^T P.  J (6 x 23) is the Simbody frame Jacobian of calcn_r at its origin
           (SimbodyMatterSubsystem::calcFrameJacobian; rows [omega; v_origin] in ground; columns
           are mobilities, reordered here to CoordinateSet order).  P reorders w to [M; F].  The
           minus sign is the "external load reduces the generalised force" rule above.  Rows are
           exactly 0 for the coordinates off the ground-to-calcn_r path: the 7 left-leg
           coordinates, the 3 lumbar coordinates and mtp_angle_r.  Left-foot loads do not enter
           the right-leg rows at all; they do enter the pelvis rows
           (PhysicsModel(path, ref_body="calcn_l") gives the left-foot map).
Forces     The Camargo idsetup.xml has forces_to_exclude = Muscles.  The InverseDynamicsTool then
           calls setAppliesForce(false) on every Muscle (DynamicsTool::disableModelForces); here
           every Muscle is removed from the ForceSet, which gives the same generalised forces
           (muscles have no mass).  Any other Force would be kept, as the tool keeps it, and is
           listed in PhysicsModel.kept_forces with a warning.  The 22 Camargo models hold 92
           Thelen2003Muscle and no other force, constraint, controller or contact geometry, so
           gravity is the only load in tau0.  Constraints raise NotImplementedError.
Kinematics kinematics_from_ik() reproduces InverseDynamicsTool::run() of OpenSim 4.5.2
           (opensim-core OpenSim/Tools/InverseDynamicsTool.cpp, with
           lowpass_cutoff_frequency_for_coordinates = cutoff_hz):
           1. Storage::pad(getSize()/2) (OpenSim/Common/Storage.cpp) calls Signal::Pad
              (OpenSim/Common/Signal.cpp) on every column and on the time column: N//2 samples
              are prepended and appended by point reflection about the end samples,
              x[-k] = 2 x[0] - x[k] and x[N-1+k] = 2 x[N-1] - x[N-1-k], k = 1..N//2.  This keeps
              the end values and slopes.
           2. Storage::lowpassIIR(fc) calls Signal::LowpassIIR: a 3rd-order Butterworth low-pass
              from the bilinear transform with prewarping, wa = tan(pi fc T), identical to
              scipy.signal.butter(3, 2 fc T).  It runs forward, then backward over the padded
              record: zero phase, effective order 6, gain 0.5 (-6 dB) at fc.  OpenSim's start-up
              is kept: each pass copies its first 3 inputs to its outputs and runs the recursion
              from the 4th sample.  If fc >= fs/2, OpenSim uses 0.49 fs (warned here too).
              Storage::lowpassIIR first resamples (GCV splines at the smallest time step) when
              avg_dt - min_dt > SimTK::Eps.  The ~1e-14 s jitter of the Camargo Header triggers
              that (avg - min = 4.6e-15 s), but it moves the grid by at most 2.8e-11 s (3084
              frames) to 2.6e-10 s (28612 frames), so it is not reproduced; neither is the
              tool's 100000-sample cap on that resample (padded record, i.e. > ~50000 frames).
           3. Degrees to radians for the rotational coordinates
              (SimbodyEngine::convertDegreesToRadians).  It is linear, so its place in the chain
              does not matter.
           4. GCVSplineSet(5, storage) (OpenSim/Common/GCVSplineSet.cpp, GCVSpline.cpp) fits one
              degree-5 spline per column through the padded, filtered samples with error
              variance 0, i.e. SimTK::SplineFitter::fitFromErrorVariance (simbody gcvspl, mode 3).
              Its search stops at the smallest smoothing (p * el = 1e-15, simbody
              SimTKmath/Geometry/src/gcvspl.cpp), which is the natural interpolating quintic
              spline.  It is fitted here with scipy.interpolate.make_interp_spline(k=5) and
              natural end conditions (3rd and 4th derivatives 0 at both ends).
           5. q, qd, qdd are the spline value and its exact 1st and 2nd derivatives at the
              original frame times.  InverseDynamicsSolver::solve sets q, u = qdot and udot from
              the splines the same way (nq == nu, u = qdot for every coordinate here).
           With cutoff_hz=None or < 0 the tool neither pads nor filters, and neither does this.
           Checked against OpenSim's own Storage.pad/lowpassIIR/GCVSplineSet chain and against
           the InverseDynamicsTool on real trials (test_physics_layer.py, T2: tau0 within
           ~1e-9 relative).  With w from the Treadmill_R plate (force at its COP, no free
           moment) and the authors' 6 Hz output post-filter, filt6(tau0 + B w) reproduces the
           released id of AB06 and AB09 treadmill_01_01 to <= 0.005 N m (T4).

Reading .mat files
------------------
load_table() (alias load_ik) uses mcos_table.load_mat_tables.  That decoder reads the pre-1.17
scipy MatlabOpaque fields (s0/s1/s2/arr); scipy >= 1.17 (camargo_osim has 1.18.1) renamed
them and the decoder fails ("no field of name s2").  load_table() then decodes in a
subprocess under $CAMARGO_MAT_PYTHON (default: base anaconda python3, scipy 1.16.3), run
isolated (-I) with this directory on its path, and remembers that choice for the session.
Only all-numeric single-table files (ik, id, fp, markers, gcRight/gcLeft, ...) are supported.

CLI:  python -I physics_layer.py MODEL.osim IK.mat --out FILE.npz [--cutoff 6]
      The npz holds t, q, qd, qdd, tau0, B, p_ref (float64), coord_names (str) and mass.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702

import argparse  # noqa: E402
import io  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import Counter  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402
from scipy.signal import lfilter  # noqa: E402

__all__ = ["PhysicsModel", "wrench_at_ref", "tau_from_wrench", "opensim_pad",
           "opensim_lowpass_iir", "opensim_butter3", "load_table", "load_ik", "TARGETS",
           "REF_BODY"]

HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = ("hip_flexion_r", "knee_angle_r", "ankle_angle_r")
REF_BODY = "calcn_r"
SPLINE_DEGREE = 5  # InverseDynamicsTool: GCVSplineSet coordSplines(5, _coordinateValues)
MAT_PYTHON_DEFAULT = "python3"


# --------------------------------------------------------------------------------------------
# Signal processing identical to OpenSim's (Signal::Pad, Signal::LowpassIIR)
# --------------------------------------------------------------------------------------------
def opensim_pad(x, npad):
    """Signal::Pad along axis 0: prepend and append npad point-reflected samples.

    s[i] = 2 x[0] - x[npad - i] for the prefix, s[npad + N + k] = 2 x[N-1] - x[N-2-k] for the
    suffix.  This preserves the end values and slopes.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    if npad <= 0:
        return x.copy()
    if npad >= n:  # OpenSim then pads repeatedly; never needed for npad = N // 2
        raise ValueError(f"pad size {npad} must be smaller than the signal length {n}")
    pre = 2.0 * x[0] - x[npad:0:-1]
    post = 2.0 * x[-1] - x[-2:-npad - 2:-1]
    return np.concatenate([pre, x, post], axis=0)


def opensim_butter3(dt, fc):
    """Coefficients (b, a) of OpenSim's 3rd-order Butterworth (Signal::LowpassIIR).

    Equal to scipy.signal.butter(3, 2 * fc * dt) up to rounding.
    """
    fs = 1.0 / dt
    if fc >= 0.5 * fs:  # same clamp as OpenSim
        warnings.warn(f"cutoff {fc} Hz >= fs/2; OpenSim uses 0.49 fs = {0.49 * fs} Hz")
        fc = 0.49 * fs
    wa = np.tan(2.0 * np.pi * fc * dt / 2.0)
    wa2, wa3 = wa * wa, wa * wa * wa
    denom = (wa + 1.0) * (wa * wa + wa + 1.0)
    b = np.array([wa3, 3 * wa3, 3 * wa3, wa3]) / denom
    a = np.array([1.0,
                  (3 * wa3 + 2 * wa2 - 2 * wa - 3) / denom,
                  (3 * wa3 - 2 * wa2 - 2 * wa + 3) / denom,
                  (wa - 1) * (wa2 - wa + 1) / denom])
    return b, a


def _osim_iir_pass(b, a, x):
    """One causal pass as in Signal::LowpassIIR: y[0:3] = x[0:3], recursion from i = 3."""
    y = np.empty_like(x)
    y[:3] = x[:3]
    # lfilter (transposed direct form II) state after samples 0..2 with y[0:3] = x[0:3]
    x0, x1, x2 = x[0], x[1], x[2]
    zi = np.stack([(b[1] - a[1]) * x2 + (b[2] - a[2]) * x1 + (b[3] - a[3]) * x0,
                   (b[2] - a[2]) * x2 + (b[3] - a[3]) * x1,
                   (b[3] - a[3]) * x2])
    y[3:], _ = lfilter(b, a, x[3:], axis=0, zi=zi)
    return y


def opensim_lowpass_iir(x, dt, fc):
    """Signal::LowpassIIR along axis 0: OpenSim's 3rd-order Butterworth, forward then backward."""
    x = np.asarray(x, dtype=float)
    if x.shape[0] < 4:
        raise ValueError("too few samples to filter (OpenSim needs >= 4)")
    b, a = opensim_butter3(dt, fc)
    y = _osim_iir_pass(b, a, x)
    return _osim_iir_pass(b, a, y[::-1])[::-1].copy()


# --------------------------------------------------------------------------------------------
# Wrench helpers
# --------------------------------------------------------------------------------------------
def wrench_at_ref(F, cop, m_free, p_ref):
    """Move a force F acting at point cop, plus a free moment m_free, to the point p_ref.

    All inputs are ground-frame 3-vectors with shape (..., 3) (m_free may be 0) and broadcast
    against each other.  Returns w = [F, M] with shape (..., 6), M = m_free + (cop - p_ref) x F.
    """
    F, cop, m_free, p_ref = np.broadcast_arrays(*(np.asarray(v, dtype=float)
                                                  for v in (F, cop, m_free, p_ref)))
    M = m_free + np.cross(cop - p_ref, F)
    return np.concatenate([F, M], axis=-1)


def tau_from_wrench(tau0, B, w):
    """tau = tau0 + B @ w per frame: tau0 (n, k), B (n, k, 6), w (n, 6) or (6,)."""
    w = np.broadcast_to(np.asarray(w, dtype=float), (B.shape[0], 6))
    return tau0 + np.einsum("nij,nj->ni", B, w)


# --------------------------------------------------------------------------------------------
# Reading Camargo MATLAB-table files
# --------------------------------------------------------------------------------------------
_CHILD = r"""
import io, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from mcos_table import load_mat_tables
tabs = load_mat_tables(sys.argv[2])
if len(tabs) != 1:
    raise SystemExit("expected exactly one table, got %r" % list(tabs))
(name, df), = tabs.items()
buf = io.BytesIO()
np.savez(buf, name=np.array(name), columns=np.array([str(c) for c in df.columns]),
         values=df.to_numpy(dtype=float))
sys.stdout.buffer.write(buf.getvalue())
"""
_INPROCESS_OK = None  # None: not tried yet; False: this interpreter's scipy breaks mcos_table


def _load_table_subprocess(path, exc):
    py = os.environ.get("CAMARGO_MAT_PYTHON", MAT_PYTHON_DEFAULT)
    if not os.path.exists(py):
        raise RuntimeError(f"mcos_table failed in this interpreter ({exc!r}) and the fallback "
                           f"interpreter {py} does not exist (set $CAMARGO_MAT_PYTHON)")
    res = subprocess.run([py, "-I", "-c", _CHILD, HERE, os.path.abspath(path)],
                         cwd=HERE, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"mcos_table failed here ({exc!r}) and under {py}: "
                           f"{res.stderr.decode(errors='replace')[-2000:]}")
    z = np.load(io.BytesIO(res.stdout), allow_pickle=False)
    return pd.DataFrame(z["values"], columns=[str(c) for c in z["columns"]])


def load_table(path):
    """Read a Camargo .mat file holding one all-numeric MATLAB table (ik, id, fp, markers, ...)."""
    global _INPROCESS_OK
    if _INPROCESS_OK is not False:
        try:
            from mcos_table import load_mat_tables
            tabs = load_mat_tables(path)
        except Exception as exc:  # scipy >= 1.17 MatlabOpaque layout; see the module docstring
            if _INPROCESS_OK:  # worked before in this interpreter: a genuine file problem
                raise
            _INPROCESS_OK = False
            return _load_table_subprocess(path, exc)
        _INPROCESS_OK = True
        if len(tabs) != 1:
            raise ValueError(f"{path}: expected exactly one table, got {list(tabs)}")
        return next(iter(tabs.values()))
    return _load_table_subprocess(path, "in-process decoder disabled after an earlier failure")


load_ik = load_table  # backward-compatible name


# --------------------------------------------------------------------------------------------
# The physics model
# --------------------------------------------------------------------------------------------
class PhysicsModel:
    """Scaled OpenSim model with muscles removed: kinematics and tau = tau0 + B w per frame.

    Attributes
        coord_names   23 coordinate names, CoordinateSet order (= ik column order)
        nq            23
        target_idx    {name: index} for hip_flexion_r, knee_angle_r, ankle_angle_r
        mass          total model mass in kg (the mass the inverse dynamics uses)
        g             gravity vector in ground, m/s^2 (alias: gravity)
        rotational    bool mask (True: rad and N m; False: m and N)
        u_order       coordinate names in State U (multibody-tree) order = released id order
        range, default_values, locked, removed_forces, kept_forces, ref_body
    """

    def __init__(self, osim_path, ref_body=REF_BODY):
        import opensim as osim
        self._osim = osim
        osim.Logger.setLevelString("Error")
        self.osim_path = os.path.abspath(osim_path)
        model = osim.Model(osim_path)
        fs = model.updForceSet()
        removed, kept = Counter(), []
        for i in reversed(range(fs.getSize())):
            f = fs.get(i)
            if osim.Muscle.safeDownCast(f) is not None:  # forces_to_exclude = Muscles
                removed[f.getConcreteClassName()] += 1
                fs.remove(i)
            else:
                kept.append((f.getName(), f.getConcreteClassName()))
        self.removed_forces = dict(removed)
        self.kept_forces = kept[::-1]
        if kept:
            warnings.warn(f"non-muscle forces kept (as the ID tool would): {self.kept_forces}")
        if model.getConstraintSet().getSize():
            raise NotImplementedError("model constraints are not supported")
        state = model.initSystem()
        cs = model.getCoordinateSet()
        self.coord_names = [cs.get(i).getName() for i in range(cs.getSize())]
        self.nq = len(self.coord_names)
        if not (state.getNQ() == state.getNU() == self.nq):
            raise NotImplementedError("needs nq == nu == number of coordinates")
        self.rotational = np.array([cs.get(i).getMotionType() == 1 for i in range(self.nq)])
        self.default_values = np.array([cs.get(i).getDefaultValue() for i in range(self.nq)])
        self.range = np.array([[cs.get(i).getRangeMin(), cs.get(i).getRangeMax()]
                               for i in range(self.nq)])
        self.locked = [n for i, n in enumerate(self.coord_names) if cs.get(i).get_locked()]
        self.target_idx = {n: self.coord_names.index(n) for n in TARGETS}
        self.mass = float(model.getTotalMass(state))
        self.g = np.array(model.getGravity().to_numpy(), dtype=float)
        self.gravity = self.g
        # Where each model coordinate lives in the State's Q and U (multibody-tree order)
        self._qslot, self._uslot = self._probe_slots(model, state, cs)
        self._q_from_model = np.argsort(self._qslot)  # Q slot j holds coordinate _q_from_model[j]
        self._u_from_model = np.argsort(self._uslot)
        self.u_order = [self.coord_names[i] for i in self._u_from_model]
        self.ref_body = ref_body
        body = model.getBodySet().get(ref_body)
        self._model, self._state, self._body = model, state, body
        self._mbi = body.getMobilizedBodyIndex()
        self._matter = model.getMatterSubsystem()
        self._solver = osim.InverseDynamicsSolver(model)
        self._J = osim.Matrix(6, self.nq)
        self._origin = osim.Vec3(0.0, 0.0, 0.0)

    @staticmethod
    def _probe_slots(model, state, cs):
        """Q and U slot of every coordinate, found through the Coordinate API."""
        import opensim as osim
        n = cs.getSize()
        qslot, uslot = np.empty(n, int), np.empty(n, int)
        for i in range(n):
            state.setQ(osim.Vector(n, 0.0))
            state.setU(osim.Vector(n, 0.0))
            cs.get(i).setValue(state, 1.0, False)
            cs.get(i).setSpeedValue(state, 1.0)
            qv, uv = state.getQ().to_numpy(), state.getU().to_numpy()
            if np.count_nonzero(qv) != 1 or np.count_nonzero(uv) != 1:
                raise RuntimeError(f"cannot map coordinate {cs.get(i).getName()} to one q/u")
            qslot[i], uslot[i] = int(np.flatnonzero(qv)[0]), int(np.flatnonzero(uv)[0])
        state.setQ(osim.Vector(n, 0.0))
        state.setU(osim.Vector(n, 0.0))
        if sorted(qslot) != list(range(n)) or sorted(uslot) != list(range(n)):
            raise RuntimeError("coordinate to Q/U slot map is not a permutation")
        return qslot, uslot

    # ---------------------------------------------------------------------------------------
    def kinematics_from_ik(self, df, cutoff_hz=6.0):
        """InverseDynamicsTool kinematics from an ik table (see the module docstring).

        df: 'Header' (or 'time') in s, uniformly sampled, then coordinates in degrees (rotations)
        or m.  A missing coordinate takes its default value, as in the ID tool.
        cutoff_hz: low-pass cutoff (6 Hz in the Camargo setup); None or < 0: no padding and no
        filtering.
        Returns t (n,), q (n, 23) in rad/m, qd (n, 23), qdd (n, 23), CoordinateSet order.
        """
        tcol = "Header" if "Header" in df.columns else "time"
        t = np.asarray(df[tcol], dtype=float)
        n = t.size
        if n < 8:
            raise ValueError("need at least 8 frames")
        dt_all = np.diff(t)
        dt = (t[-1] - t[0]) / (n - 1)
        if np.any(dt_all <= 0) or np.max(np.abs(dt_all - dt)) > 1e-6 * dt:
            raise ValueError("time column must be uniformly sampled (the ID tool would resample "
                             "it; this module does not)")
        x = np.empty((n, self.nq))
        missing = []
        for i, name in enumerate(self.coord_names):
            if name in df.columns:
                v = np.asarray(df[name], dtype=float)
                x[:, i] = np.deg2rad(v) if self.rotational[i] else v
            else:
                missing.append(name)
                x[:, i] = self.default_values[i]
        if missing:
            warnings.warn(f"ik table lacks {missing}; using default values")
        if not np.all(np.isfinite(x)):
            raise ValueError("ik table contains non-finite values")
        if cutoff_hz is not None and cutoff_hz == 0:
            raise ValueError("cutoff_hz = 0 is not a filter; use None or a negative value")
        if cutoff_hz is not None and cutoff_hz > 0:
            npad = n // 2  # _coordinateValues->pad(_coordinateValues->getSize()/2)
            tp = opensim_pad(t, npad)
            xp = opensim_lowpass_iir(opensim_pad(x, npad), dt, cutoff_hz)
        else:
            tp, xp = t, x
        z = np.zeros(xp.shape[1:])
        natural = ([(3, z), (4, z)], [(3, z), (4, z)])  # natural quintic end conditions
        spl = make_interp_spline(tp, xp, k=SPLINE_DEGREE, bc_type=natural, axis=0)
        q, qd, qdd = spl(t), spl(t, nu=1), spl(t, nu=2)
        return t, np.ascontiguousarray(q), np.ascontiguousarray(qd), np.ascontiguousarray(qdd)

    # ---------------------------------------------------------------------------------------
    def tau0_B(self, q, qd, qdd):
        """Unloaded inverse dynamics and the right-foot wrench map, frame by frame.

        q, qd, qdd: (n, 23) or (23,), CoordinateSet order, rad / m.
        Returns tau0 (n, 23), B (n, 23, 6), p_ref (n, 3); see the module docstring.
        """
        osim = self._osim
        q, qd, qdd = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (q, qd, qdd))
        if not (q.shape == qd.shape == qdd.shape) or q.shape[1] != self.nq:
            raise ValueError(f"q, qd, qdd must all be (n, {self.nq})")
        n = q.shape[0]
        qm = np.ascontiguousarray(q[:, self._q_from_model])   # State Q order
        um = np.ascontiguousarray(qd[:, self._u_from_model])  # State U order (u = qdot here)
        am = np.ascontiguousarray(qdd[:, self._u_from_model])
        tau_u = np.empty((n, self.nq))
        jac = np.empty((n, 6, self.nq))
        p_ref = np.empty((n, 3))
        s, solver, matter = self._state, self._solver, self._matter
        body, mbi, J, origin = self._body, self._mbi, self._J, self._origin
        vec = osim.Vector.createFromMat
        for k in range(n):
            s.setQ(vec(qm[k]))
            s.setU(vec(um[k]))
            # InverseDynamicsSolver::solve(s, udot) realizes Dynamics (gravity, no other force)
            # and returns M udot + C - applied, in U order
            tau_u[k] = solver.solve(s, vec(am[k])).to_numpy()
            matter.calcFrameJacobian(s, mbi, origin, J)
            jac[k] = J.to_numpy()
            p_ref[k] = body.getPositionInGround(s).to_numpy()
        tau0 = tau_u[:, self._uslot]
        jm = jac[:, :, self._uslot]                       # (n, 6, 23), CoordinateSet columns
        B = np.empty((n, self.nq, 6))
        B[:, :, 0:3] = -np.transpose(jm[:, 3:6, :], (0, 2, 1))  # force  -> -Jv^T
        B[:, :, 3:6] = -np.transpose(jm[:, 0:3, :], (0, 2, 1))  # moment -> -Jw^T
        return np.ascontiguousarray(tau0), B, p_ref

    def tau_with_wrench(self, q, qd, qdd, w):
        """tau = tau0 + B @ w for a right-foot wrench w (n, 6) or (6,) about the calcn_r origin."""
        tau0, B, _ = self.tau0_B(q, qd, qdd)
        return tau_from_wrench(tau0, B, w)

    def run_ik_table(self, df, cutoff_hz=6.0):
        """kinematics_from_ik followed by tau0_B; returns a dict of arrays and timings."""
        t0 = time.perf_counter()
        t, q, qd, qdd = self.kinematics_from_ik(df, cutoff_hz)
        t1 = time.perf_counter()
        tau0, B, p_ref = self.tau0_B(q, qd, qdd)
        t2 = time.perf_counter()
        return dict(t=t, q=q, qd=qd, qdd=qdd, tau0=tau0, B=B, p_ref=p_ref,
                    time_kinematics=t1 - t0, time_dynamics=t2 - t1)


# --------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", help="scaled .osim model")
    ap.add_argument("ik", help="ik .mat (MATLAB table) file")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--cutoff", type=float, default=6.0,
                    help="low-pass cutoff in Hz (negative: no filtering), default 6")
    a = ap.parse_args(argv)

    tic = time.perf_counter()
    pm = PhysicsModel(a.model)
    t_model = time.perf_counter() - tic
    tic = time.perf_counter()
    df = load_table(a.ik)
    t_load = time.perf_counter() - tic
    r = pm.run_ik_table(df, a.cutoff)
    n = r["t"].size
    out = {k: np.asarray(r[k], dtype=np.float64)
           for k in ("t", "q", "qd", "qdd", "tau0", "B", "p_ref")}
    np.savez(a.out, **out, coord_names=np.array(pm.coord_names), mass=np.float64(pm.mass))

    tk, td = r["time_kinematics"], r["time_dynamics"]
    print(f"model {os.path.basename(a.model)}: {pm.nq} coordinates, mass {pm.mass:.4f} kg, "
          f"g {pm.g.tolist()}, removed {pm.removed_forces}, kept {pm.kept_forces or 'none'}")
    print(f"ik {os.path.basename(a.ik)}: {n} frames, t = {r['t'][0]:.3f} .. {r['t'][-1]:.3f} s")
    print(f"timing: model {t_model:.2f} s, read {t_load:.2f} s, kinematics {tk * 1e3:.1f} ms "
          f"({tk / n * 1e6:.1f} us/frame), tau0_B {td:.3f} s ({td / n * 1e6:.1f} us/frame); "
          f"{n / (tk + td):.0f} frames/s for kinematics + tau0_B")
    tau0, B = r["tau0"], r["B"]
    print("tau0 (no external load)        min        max        RMS  | |B row| force [m]  moment [-]")
    for name in list(TARGETS) + ["pelvis_ty"]:
        i = pm.coord_names.index(name)
        unit = "N m" if pm.rotational[i] else "N  "
        bf = np.linalg.norm(B[:, i, 0:3], axis=1)
        bm = np.linalg.norm(B[:, i, 3:6], axis=1)
        print(f"  {name:16s} {unit} {tau0[:, i].min():10.2f} {tau0[:, i].max():10.2f} "
              f"{np.sqrt(np.mean(tau0[:, i] ** 2)):10.2f}  | {bf.min():.3f}..{bf.max():.3f}  "
              f"{bm.min():.3f}..{bm.max():.3f}")
    ity = pm.coord_names.index("pelvis_ty")
    print(f"  pelvis_ty_force mean {tau0[:, ity].mean():.1f} N (m |g| = "
          f"{pm.mass * np.linalg.norm(pm.g):.1f} N)")
    p = r["p_ref"]
    print(f"p_ref ({pm.ref_body} origin, ground) min {np.round(p.min(0), 3)}, "
          f"max {np.round(p.max(0), 3)} m")
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
