"""Dimitrov 2023 physics helpers on top of camargo/scripts/physics_layer.py (same OpenSim chain).

tau0_B_bodies(pm, q, qd, qdd, bodies)  -> tau0 (n,23), {body: B (n,23,6)}, {body: p_ref (n,3)}
    the unloaded inverse dynamics of PhysicsModel.tau0_B plus the wrench map -J^T of every named body
    (calcn_r and calcn_l), so that tau = tau0 + sum_b B_b w_b with w_b the wrench about body b's origin.
plate_wrench(F, P, T, p_ref)            -> w (n,6) = [F, T + (P - p_ref) x F]  (physics_layer.wrench_at_ref)
interp_rows(t_src, X, t_new)            -> linear interpolation of the columns of X at t_new
ik_dataframe(sto)                       -> pandas DataFrame 'time' + coordinate columns (degrees) from dim_io.read_sto
"""
import os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
CAMARGO = os.path.normpath(os.path.join(HERE, '..', '..', 'camargo', 'scripts'))
if CAMARGO not in sys.path:
    sys.path.insert(0, CAMARGO)
import physics_layer as pl  # noqa: E402

COORD_NAMES = ['pelvis_tilt', 'pelvis_list', 'pelvis_rotation', 'pelvis_tx', 'pelvis_ty', 'pelvis_tz',
               'hip_flexion_r', 'hip_adduction_r', 'hip_rotation_r', 'knee_angle_r', 'ankle_angle_r',
               'subtalar_angle_r', 'mtp_angle_r', 'hip_flexion_l', 'hip_adduction_l', 'hip_rotation_l',
               'knee_angle_l', 'ankle_angle_l', 'subtalar_angle_l', 'mtp_angle_l',
               'lumbar_extension', 'lumbar_bending', 'lumbar_rotation']
JOINTS_R = ['hip_flexion_r', 'knee_angle_r', 'ankle_angle_r']
JOINTS_L = ['hip_flexion_l', 'knee_angle_l', 'ankle_angle_l']

def load_model(osim_path, ref_body='calcn_r'):
    pm = pl.PhysicsModel(osim_path, ref_body=ref_body)
    if pm.coord_names != COORD_NAMES:
        raise RuntimeError(f'unexpected coordinate order in {osim_path}: {pm.coord_names}')
    return pm

def tau0_B_bodies(pm, q, qd, qdd, bodies=('calcn_r', 'calcn_l')):
    osim = pm._osim
    q, qd, qdd = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (q, qd, qdd))
    n = q.shape[0]
    qm = np.ascontiguousarray(q[:, pm._q_from_model])
    um = np.ascontiguousarray(qd[:, pm._u_from_model])
    am = np.ascontiguousarray(qdd[:, pm._u_from_model])
    tau_u = np.empty((n, pm.nq))
    jac = {b: np.empty((n, 6, pm.nq)) for b in bodies}
    pref = {b: np.empty((n, 3)) for b in bodies}
    s, solver, matter = pm._state, pm._solver, pm._matter
    bset = pm._model.getBodySet()
    bobj = {b: bset.get(b) for b in bodies}
    mbi = {b: bobj[b].getMobilizedBodyIndex() for b in bodies}
    J, origin = pm._J, pm._origin
    vec = osim.Vector.createFromMat
    for k in range(n):
        s.setQ(vec(qm[k])); s.setU(vec(um[k]))
        tau_u[k] = solver.solve(s, vec(am[k])).to_numpy()
        for b in bodies:
            matter.calcFrameJacobian(s, mbi[b], origin, J)
            jac[b][k] = J.to_numpy()
            pref[b][k] = bobj[b].getPositionInGround(s).to_numpy()
    tau0 = tau_u[:, pm._uslot]
    B = {}
    for b in bodies:
        jm = jac[b][:, :, pm._uslot]
        Bb = np.empty((n, pm.nq, 6))
        Bb[:, :, 0:3] = -np.transpose(jm[:, 3:6, :], (0, 2, 1))
        Bb[:, :, 3:6] = -np.transpose(jm[:, 0:3, :], (0, 2, 1))
        B[b] = Bb
    return np.ascontiguousarray(tau0), B, pref

def plate_wrench(F, P, T, p_ref):
    return pl.wrench_at_ref(np.asarray(F, float), np.asarray(P, float), np.asarray(T, float), np.asarray(p_ref, float))

def interp_rows(t_src, X, t_new):
    X = np.asarray(X, float)
    out = np.empty((t_new.size, X.shape[1]))
    for j in range(X.shape[1]):
        out[:, j] = np.interp(t_new, t_src, X[:, j])
    return out

def ik_dataframe(sto):
    df = pd.DataFrame(sto['data'], columns=sto['cols'])
    df.insert(0, 'time', sto['t'])
    return df
