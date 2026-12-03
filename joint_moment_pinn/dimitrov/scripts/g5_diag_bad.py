#!/usr/bin/env python3
"""Diagnose the trials whose closure against the shipped ID fails: try the XML mapping, the swapped
mapping, the data mapping, no GRF, and report force magnitudes and ID magnitudes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np
import dim_io, dim_physics as dp
import g5_closure as g5

EXTRACT = sys.argv[1]; CLOS = sys.argv[2]; THR = float(sys.argv[3]); INV = sys.argv[4]
rows = json.load(open(CLOS))
inv = {(r['subject'], r['folder'], r['stem']): r for r in json.load(open(INV))['trials']}
J = g5.JOINTS
bad = [o for o in rows if o['results'].get('20.0') and max(o['results']['20.0'][j]['rms_diff'] for j in J) > THR]
models = {}
for o in sorted(bad, key=lambda z: -z['results']['20.0']['_mean_rms_joints']):
    folder = os.path.join(EXTRACT, o['subject'], o['folder'])
    stem = o['stem']
    fl = inv[(o['subject'], o['folder'], stem)]['files']
    ik = dim_io.read_sto(os.path.join(folder, fl['ik']))
    idsto = dim_io.read_sto(os.path.join(folder, fl['id']))
    mot = dim_io.read_sto(os.path.join(folder, fl['mot']))
    plates = dim_io.force_plates(mot)
    for k in plates: plates[k]['t'] = mot['t']
    mp = g5.find_models(EXTRACT, o['subject'], o['folder'])
    mname = o['results']['20.0'].get('model') or os.path.basename(mp[0])
    path = [m for m in mp if os.path.basename(m) == mname][0]
    if path not in models: models[path] = dp.load_model(path)
    pm = models[path]
    m_xml = o['mapping']
    m_swap = {'force1': m_xml.get('force2'), 'force2': m_xml.get('force1')}
    md = o.get('mapping_data') or {}
    m_data = {k: md.get(k) for k in ('force1', 'force2')}
    out = {}
    for name, mp_ in (('xml', m_xml), ('swap', m_swap), ('data', m_data), ('none', {})):
        r = g5.closure_one(pm, ik, idsto, plates, mp_, 20.0)
        out[name] = (max(r[j]['rms_diff'] for j in J), np.mean([r[j]['r'] for j in J]))
    fmax = {k: float(np.max(np.linalg.norm(p['F'], axis=1))) for k, p in plates.items()}
    idcols = idsto['cols']
    pty = idsto['data'][:, idcols.index('pelvis_ty_force')]
    kr = idsto['data'][:, idcols.index('knee_angle_r_moment')]
    print(f"{o['subject']} {o['stem']:28s} model={mname:34s} "
          + ' '.join(f"{n}={v[0]:7.2f}(r{v[1]:5.2f})" for n, v in out.items())
          + f" | Fmax p1={fmax.get(1,0):6.0f} p2={fmax.get(2,0):6.0f} | ID pelvis_ty_force rms={np.sqrt(np.mean(pty**2)):6.1f} max|knee_r|={np.max(np.abs(kr)):6.1f} mass={pm.mass:.1f}")
