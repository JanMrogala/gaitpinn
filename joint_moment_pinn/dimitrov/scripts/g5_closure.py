#!/usr/bin/env python3
"""G5 closure (PLAN_multi_dataset.md section 3.2): reproduce the authors' inverse dynamics from the shipped
model, the shipped IK and the shipped force MOT with the Camargo physics layer (tau = tau0 + B_r w_r + B_l w_l).

    conda run -n camargo_osim python -I -B g5_closure.py --extract DIR --inventory g1_inventory.json
        --stances g3_stances.json --out g5_closure.json [--cutoffs 20,6,none] [--per-group 1] [--subjects P01,P02]

For every selected trial and every cutoff: the shipped IK .mot (degrees, 100 Hz) goes through
PhysicsModel.kinematics_from_ik (OpenSim pad + 3rd-order Butterworth forward-backward at the cutoff + quintic
spline derivatives), the shipped force MOT (1 kHz) is linearly interpolated at the IK times, each plate's force,
COP and free torque are moved to the origin of the foot body given by the ExternalLoads XML (data-derived
mapping of G3 when the XML is missing or names 'ground'), and the joint moments are compared with the shipped
ID .sto (same times): RMS difference and Pearson r for hip_flexion/knee_angle/ankle_angle r and l, pelvis
residual forces, and the RMS of the shipped moments.  Every .osim in the trial's condition folder is tried;
the one with the smallest mean RMS over the six joints is kept (name recorded).  Text parsing only.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dim_io, dim_physics as dp  # noqa: E402

JOINTS = dp.JOINTS_R + dp.JOINTS_L

def find_models(extract, subject, folder):
    """all .osim files in the nearest ancestor folder (of the trial folder) that has one."""
    parts = folder.replace('\\', '/').split('/')
    for k in range(len(parts), 0, -1):
        d = os.path.join(extract, subject, *parts[:k])
        ms = sorted(f for f in os.listdir(d) if f.lower().endswith('.osim'))
        if ms:
            return [os.path.join(d, m) for m in ms]
    return []

def closure_one(pm, ik, idsto, grf, mapping, cutoff):
    df = dp.ik_dataframe(ik)
    t, q, qd, qdd = pm.kinematics_from_ik(df, cutoff)
    tau0, B, pref = dp.tau0_B_bodies(pm, q, qd, qdd, ('calcn_r', 'calcn_l'))
    tau = tau0.copy()
    wr = {}
    for k, pl_ in grf.items():
        body = mapping.get(f'force{k}')
        if body not in ('calcn_r', 'calcn_l'):
            continue
        F = dp.interp_rows(pl_['t'], pl_['F'], t); P = dp.interp_rows(pl_['t'], pl_['P'], t); T = dp.interp_rows(pl_['t'], pl_['T'], t)
        w = dp.plate_wrench(F, P, T, pref[body])
        wr[body] = wr.get(body, 0) + w
    for body, w in wr.items():
        tau += np.einsum('nij,nj->ni', B[body], w)
    # compare with the shipped ID at common times
    tid = idsto['t']
    if tid.size != t.size or np.max(np.abs(tid - t)) > 1e-6:
        # interpolate shipped id at t
        idd = dp.interp_rows(tid, idsto['data'], t)
    else:
        idd = idsto['data']
    res = {}
    for j in JOINTS + ['pelvis_tx', 'pelvis_ty', 'pelvis_tz']:
        cname = j + ('_force' if j.startswith('pelvis_t') else '_moment')
        a = idd[:, idsto['cols'].index(cname)]
        b = tau[:, pm.coord_names.index(j)]
        d = b - a
        r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float('nan')
        res[j] = dict(rms_diff=float(np.sqrt(np.mean(d ** 2))), rms_ship=float(np.sqrt(np.mean(a ** 2))),
                      max_abs_diff=float(np.max(np.abs(d))), r=r, bias=float(d.mean()))
    res['_n'] = int(t.size)
    res['_mean_rms_joints'] = float(np.mean([res[j]['rms_diff'] for j in JOINTS]))
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extract', required=True)
    ap.add_argument('--inventory', required=True)
    ap.add_argument('--stances', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cutoffs', default='20')
    ap.add_argument('--per-group', type=int, default=None, help='first N trials per subject x condition x task')
    ap.add_argument('--subjects', default=None)
    ap.add_argument('--conditions', default=None)
    a = ap.parse_args()
    cutoffs = [None if c.strip().lower() in ('none', 'raw') else float(c) for c in a.cutoffs.split(',')]
    inv = json.load(open(a.inventory))
    st = {(r['subject'], r['folder'], r['stem']): r for r in json.load(open(a.stances))}
    subjects = set(a.subjects.split(',')) if a.subjects else None
    conds = set(a.conditions.split(',')) if a.conditions else None
    groups = {}
    trials = []
    for r in inv['trials']:
        if not all(k in r['files'] for k in ('ik', 'id', 'mot')):
            continue
        if subjects and r['subject'] not in subjects: continue
        if conds and r['condition'] not in conds: continue
        g = (r['subject'], r['condition'], r['task'])
        groups[g] = groups.get(g, 0) + 1
        if a.per_group and groups[g] > a.per_group: continue
        trials.append(r)
    print(len(trials), 'trials;', cutoffs, flush=True)
    models = {}
    out = []
    t_start = time.time()
    for i, r in enumerate(trials):
        folder = os.path.join(a.extract, r['subject'], r['folder'])
        ik = dim_io.read_sto(os.path.join(folder, r['files']['ik']))
        idsto = dim_io.read_sto(os.path.join(folder, r['files']['id']))
        mot = dim_io.read_sto(os.path.join(folder, r['files']['mot']))
        plates = dim_io.force_plates(mot)
        for k in plates: plates[k]['t'] = mot['t']
        mapping = dict(r.get('mapping') or {})
        s = st.get((r['subject'], r['folder'], r['stem']), {})
        md = s.get('mapping_data') or {}
        src = 'xml'
        for k in ('force1', 'force2'):
            if mapping.get(k) not in ('calcn_r', 'calcn_l') and md.get(k) in ('calcn_r', 'calcn_l'):
                mapping[k] = md[k]; src = 'xml+data'
        rec = dict(subject=r['subject'], condition=r['condition'], task=r['task'], speed=r['speed'], stem=r['stem'],
                   folder=r['folder'], mapping=mapping, mapping_source=src, mapping_data=md, results={})
        mpaths = find_models(a.extract, r['subject'], r['folder'])
        rec['models_tried'] = [os.path.basename(m) for m in mpaths]
        for c in cutoffs:
            best = None
            for mp in mpaths:
                if mp not in models:
                    try:
                        models[mp] = dp.load_model(mp)
                    except Exception as e:  # noqa
                        models[mp] = e
                pm = models[mp]
                if isinstance(pm, Exception):
                    rec.setdefault('model_errors', {})[os.path.basename(mp)] = repr(pm); continue
                try:
                    res = closure_one(pm, ik, idsto, plates, mapping, c)
                except Exception as e:  # noqa
                    rec.setdefault('errors', []).append(f'{os.path.basename(mp)} cutoff={c}: {e!r}'); continue
                res['model'] = os.path.basename(mp); res['mass_model'] = pm.mass
                if best is None or res['_mean_rms_joints'] < best['_mean_rms_joints']:
                    best = res
            rec['results'][str(c)] = best
        out.append(rec)
        if (i + 1) % 10 == 0:
            print(f'{i + 1}/{len(trials)} trials, {time.time() - t_start:.0f} s', flush=True)
    with open(a.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    # summary: per condition and cutoff, median over trials of rms_diff / rms_ship and r per joint
    from collections import defaultdict
    print(f"\n{'cond':7s} {'cutoff':6s} {'n':>3s}  " + '  '.join(f'{j[:12]:>22s}' for j in JOINTS) + '   model (count)')
    for cond in ['level', 'ramp5', 'ramp15', 'stairs']:
        for c in cutoffs:
            rows = [o['results'].get(str(c)) for o in out if o['condition'] == cond]
            rows = [x for x in rows if x]
            if not rows: continue
            cells = []
            for j in JOINTS:
                rd = np.median([x[j]['rms_diff'] for x in rows]); rs = np.median([x[j]['rms_ship'] for x in rows])
                rr = np.median([x[j]['r'] for x in rows]); mx = np.max([x[j]['rms_diff'] for x in rows])
                cells.append(f'{rd:5.2f}/{rs:5.1f} r{rr:.3f} mx{mx:5.1f}')
            mc = defaultdict(int)
            for x in rows: mc[x['model']] += 1
            print(f'{cond:7s} {str(c):6s} {len(rows):3d}  ' + '  '.join(cells) + '   ' + ', '.join(f'{k} ({v})' for k, v in sorted(mc.items())))
    worst = sorted(((o['results'][str(cutoffs[0])]['_mean_rms_joints'], o['subject'], o['condition'], o['stem'], o['mapping_source']) for o in out if o['results'].get(str(cutoffs[0]))), reverse=True)[:12]
    print('worst trials (mean RMS over 6 joints, Nm) at cutoff', cutoffs[0], ':', worst)
    errs = [(o['subject'], o['stem'], o.get('errors'), o.get('model_errors')) for o in out if o.get('errors') or o.get('model_errors')]
    print('errors:', len(errs), errs[:10])
    return 0

if __name__ == '__main__':
    sys.exit(main())
