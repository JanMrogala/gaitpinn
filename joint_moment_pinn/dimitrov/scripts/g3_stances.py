#!/usr/bin/env python3
"""G3 + G4 (PLAN_multi_dataset.md section 3.2): stances, plate-to-foot mapping from the data, force/marker
synchrony and the support plane, for every trial of the G1 inventory that has a force MOT and a TRC.

    python3 -I -B g3_stances.py --extract DIR --inventory g1_inventory.json --out g3_stances.json [--limit N]

Per plate: loaded = vertical force (lab y) > 20 N; a run of loaded samples is a *contact*; a contact is a
*stance* if it lasts >= 0.25 s and is complete (starts and ends inside the record).  For every contact the
foot is the one whose foot-marker centroid (Heel, Toe.Tip, Midfoot.Lat, Ankle.Lat; horizontal x,z) is nearer
to the centre of pressure over the frames with Fy > 50 N; the margin is the distance difference.  Synchrony:
force onset minus the time of the heel marker's most negative vertical velocity within +-0.3 s; force end
minus the time of the toe-tip marker's most positive vertical velocity within +-0.3 s.  Plane: least-squares
plane y = a x + b z + c through the COP of the Fy > 50 N frames of the contact; incline = atan(sqrt(a^2+b^2)).
Nothing is executed; text files are parsed only (dim_io).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dim_io  # noqa: E402

FY_ON = 20.0
FY_MID = 50.0
MIN_STANCE_S = 0.25
FOOT_MARKERS = ('Heel', 'Toe.Tip', 'Midfoot.Lat', 'Ankle.Lat')

def foot_centroid(trc, side, t):
    pts = []
    for m in FOOT_MARKERS:
        name = f'{side}.{m}'
        if name in trc['markers']:
            pts.append(dim_io.interp_marker(trc, name, t))
    if not pts:
        return np.full((t.size, 3), np.nan)
    return np.nanmean(np.stack(pts, 0), 0)

def vel_extreme_time(trc, name, t0, window, sign):
    """time of the extreme (sign=-1: minimum, +1: maximum) vertical velocity of a marker within t0 +- window."""
    if name not in trc['markers']:
        return None
    y = trc['markers'][name][:, 1]
    t = trc['t']
    ok = np.isfinite(y)
    if ok.sum() < 5:
        return None
    v = np.gradient(y, t)
    sel = (t >= t0 - window) & (t <= t0 + window) & ok
    if sel.sum() < 3:
        return None
    idx = np.flatnonzero(sel)
    k = idx[np.argmin(v[idx])] if sign < 0 else idx[np.argmax(v[idx])]
    return float(t[k])

def height_event(trc, name, ta, tb, ref, direction, t_force):
    """direction +1: first time in [ta, tb] the marker height drops below ref + 5 mm (heel down);
    direction -1: last time in [ta, tb] the marker height is below ref + 5 mm (toe leaves). Returns t_force - t_event."""
    if name not in trc['markers'] or not np.isfinite(ref):
        return None
    y = trc['markers'][name][:, 1]; t = trc['t']
    sel = (t >= ta) & (t <= tb) & np.isfinite(y)
    idx = np.flatnonzero(sel & (y < ref + 0.005))
    if idx.size == 0:
        return None
    k = idx[0] if direction > 0 else idx[-1]
    return round(float(t_force - t[k]), 4)

def analyse_trial(mot_path, trc_path):
    sto = dim_io.read_sto(mot_path)
    trc = dim_io.read_trc(trc_path)
    plates = dim_io.force_plates(sto)
    t = sto['t']
    dt = float(np.median(np.diff(t)))
    out = dict(t0_mot=float(t[0]), t1_mot=float(t[-1]), dt_mot=dt, n_mot=int(t.size),
               t0_trc=float(trc['t'][0]), t1_trc=float(trc['t'][-1]), n_trc=int(trc['t'].size),
               trc_rate=trc['rate'], n_markers=len(trc['names']),
               trc_nan_frac={n: float(np.mean(~np.isfinite(trc['markers'][n][:, 0]))) for n in trc['names']},
               contacts=[])
    for k, pl in plates.items():
        F, P = pl['F'], pl['P']
        loaded = F[:, 1] > FY_ON
        s, e = dim_io.runs(loaded)
        for a, b in zip(s, e):
            dur = (b - a) * dt
            if dur < 0.05:
                continue
            c = dict(plate=k, i0=int(a), i1=int(b), t_on=float(t[a]), t_off=float(t[b - 1]), dur=round(dur, 4),
                     complete=bool(a > 0 and b < t.size), fy_max=float(F[a:b, 1].max()),
                     stance=bool(dur >= MIN_STANCE_S and a > 0 and b < t.size))
            mid = np.flatnonzero(F[a:b, 1] > FY_MID) + a
            if mid.size < 3:
                mid = np.arange(a, b)
            tm = t[mid]; cop = P[mid]
            c['cop_mean'] = [float(x) for x in cop.mean(0)]
            c['cop_range'] = [float(x) for x in (cop.max(0) - cop.min(0))]
            dist = {}
            for side in ('R', 'L'):
                fc = foot_centroid(trc, side, tm)
                d = np.hypot(cop[:, 0] - fc[:, 0], cop[:, 2] - fc[:, 2])
                dist[side] = float(np.nanmean(d)) if np.isfinite(d).any() else float('nan')
            c['dist_R'], c['dist_L'] = dist['R'], dist['L']
            if np.isfinite(dist['R']) and np.isfinite(dist['L']):
                c['foot'] = 'calcn_r' if dist['R'] < dist['L'] else 'calcn_l'
                c['foot_margin_m'] = float(abs(dist['R'] - dist['L']))
            else:
                c['foot'] = None; c['foot_margin_m'] = None
            side = 'R' if c['foot'] == 'calcn_r' else 'L'
            if c['foot']:
                ths = vel_extreme_time(trc, f'{side}.Heel', c['t_on'], 0.3, -1)
                tto = vel_extreme_time(trc, f'{side}.Toe.Tip', c['t_off'], 0.3, +1)
                c['lag_on_heelvel_s'] = None if ths is None else round(c['t_on'] - ths, 4)
                c['lag_off_toevel_s'] = None if tto is None else round(c['t_off'] - tto, 4)
                # heel height at force onset relative to its minimum in the contact
                hy = dim_io.interp_marker(trc, f'{side}.Heel', np.array([c['t_on']]))[0, 1]
                hmin = np.nanmin(dim_io.interp_marker(trc, f'{side}.Heel', t[a:b])[:, 1])
                c['heel_height_at_onset_m'] = None if not np.isfinite(hy) else round(float(hy - hmin), 4)
                # height-based synchrony: first time the heel is within 5 mm of its stance minimum (window
                # t_on - 0.3 .. t_on + 0.1) vs force onset; first time the toe tip rises 5 mm above its stance
                # minimum after mid-stance (window t_off - 0.1 .. t_off + 0.3) vs force end
                c['lag_on_heelheight_s'] = height_event(trc, f'{side}.Heel', c['t_on'] - 0.3, c['t_on'] + 0.1, hmin, +1, c['t_on'])
                tt = dim_io.interp_marker(trc, f'{side}.Toe.Tip', t[a:b])[:, 1]
                tmin = np.nanmin(tt) if np.isfinite(tt).any() else np.nan
                c['lag_off_toeheight_s'] = height_event(trc, f'{side}.Toe.Tip', c['t_off'] - 0.1, c['t_off'] + 0.3, tmin, -1, c['t_off'])
            # support plane
            if mid.size >= 10 and np.ptp(cop[:, 2]) + np.ptp(cop[:, 0]) > 0.02:
                A = np.c_[cop[:, 0], cop[:, 2], np.ones(mid.size)]
                coef, *_ = np.linalg.lstsq(A, cop[:, 1], rcond=None)
                c['plane_incline_deg'] = round(float(np.degrees(np.arctan(np.hypot(coef[0], coef[1])))), 2)
                c['plane_rms_m'] = round(float(np.sqrt(np.mean((A @ coef - cop[:, 1]) ** 2))), 4)
            out['contacts'].append(c)
    # data-derived plate mapping: majority foot over the stances of each plate
    mapping = {}
    for k in plates:
        feet = [c['foot'] for c in out['contacts'] if c['plate'] == k and c['stance'] and c['foot']]
        if feet:
            vals, cnt = np.unique(feet, return_counts=True)
            mapping[f'force{k}'] = str(vals[np.argmax(cnt)])
            mapping[f'force{k}_agree'] = float(cnt.max() / cnt.sum())
    out['mapping_data'] = mapping
    out['n_stances'] = sum(c['stance'] for c in out['contacts'])
    out['n_stances_r'] = sum(c['stance'] and c['foot'] == 'calcn_r' for c in out['contacts'])
    out['n_stances_l'] = sum(c['stance'] and c['foot'] == 'calcn_l' for c in out['contacts'])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extract', required=True)
    ap.add_argument('--inventory', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    inv = json.load(open(a.inventory))
    res = []
    n = 0
    for r in inv['trials']:
        if 'mot' not in r['files'] or 'trc' not in r['files']:
            continue
        folder = os.path.join(a.extract, r['subject'], r['folder'])
        try:
            o = analyse_trial(os.path.join(folder, r['files']['mot']), os.path.join(folder, r['files']['trc']))
        except Exception as e:  # noqa
            o = {'error': repr(e)}
        o.update(subject=r['subject'], condition=r['condition'], task=r['task'], speed=r['speed'], stem=r['stem'],
                 folder=r['folder'], mapping_xml=r.get('mapping'))
        res.append(o)
        n += 1
        if n % 50 == 0:
            print(n, 'trials', flush=True)
        if a.limit and n >= a.limit:
            break
    with open(a.out, 'w') as fh:
        json.dump(res, fh, indent=1)
    # summary
    from collections import Counter, defaultdict
    print('trials analysed', len(res), 'errors', sum('error' in r for r in res))
    for r in res:
        if 'error' in r: print('ERROR', r['subject'], r['stem'], r['error'])
    agg = defaultdict(lambda: dict(trials=0, stances=0, st_r=0, st_l=0, agree=0, disagree=0, noxml=0, lags=[], lags_off=[], incl=[], hh=[], margins=[]))
    for r in res:
        if 'error' in r: continue
        g = agg[(r['subject'], r['condition'], r['task'])]
        g['trials'] += 1; g['stances'] += r['n_stances']; g['st_r'] += r['n_stances_r']; g['st_l'] += r['n_stances_l']
        mx = r.get('mapping_xml') or {}
        md = r['mapping_data']
        for k in ('force1', 'force2'):
            if k in md:
                if k not in mx or mx[k] not in ('calcn_r', 'calcn_l'): g['noxml'] += 1
                elif mx[k] == md[k]: g['agree'] += 1
                else: g['disagree'] += 1
        for c in r['contacts']:
            if c['stance']:
                if c.get('lag_on_heelvel_s') is not None: g['lags'].append(c['lag_on_heelvel_s'])
                if c.get('lag_off_toevel_s') is not None: g['lags_off'].append(c['lag_off_toevel_s'])
                if c.get('lag_on_heelheight_s') is not None: g.setdefault('lagsh', []).append(c['lag_on_heelheight_s'])
                if c.get('lag_off_toeheight_s') is not None: g.setdefault('lagsh_off', []).append(c['lag_off_toeheight_s'])
                if c.get('plane_incline_deg') is not None: g['incl'].append(c['plane_incline_deg'])
                if c.get('heel_height_at_onset_m') is not None: g['hh'].append(c['heel_height_at_onset_m'])
                if c.get('foot_margin_m') is not None: g['margins'].append(c['foot_margin_m'])
    def q(v):
        return 'n/a' if not v else f'{np.median(v):.3f} [{np.percentile(v, 10):.3f},{np.percentile(v, 90):.3f}]'
    print(f"{'subj':5s} {'cond':7s} {'task':14s} {'tr':>3s} {'st':>3s} {'R':>3s} {'L':>3s} {'agr':>3s} {'dis':>3s} {'nox':>3s}  lag_on_heelh(s)           lag_off_toeh(s)           incline(deg)              heel_h(m)                 margin(m)")
    for key in sorted(agg):
        g = agg[key]
        print(f"{key[0]:5s} {key[1]:7s} {key[2]:14s} {g['trials']:3d} {g['stances']:3d} {g['st_r']:3d} {g['st_l']:3d} {g['agree']:3d} {g['disagree']:3d} {g['noxml']:3d}  {q(g.get('lagsh', [])):25s} {q(g.get('lagsh_off', [])):25s} {q(g['incl']):25s} {q(g['hh']):25s} {q(g['margins'])}")
    dis = [(r['subject'], r['condition'], r['stem'], r['mapping_xml'], r['mapping_data']) for r in res if 'error' not in r and r.get('mapping_xml') and any(k in r['mapping_data'] and r['mapping_xml'].get(k) in ('calcn_r', 'calcn_l') and r['mapping_xml'][k] != r['mapping_data'][k] for k in ('force1', 'force2'))]
    print('XML/data mapping disagreements:', len(dis))
    for d in dis: print('  ', d)
    low = [(r['subject'], r['condition'], r['stem'], c['plate'], c['foot_margin_m'], c['dist_R'], c['dist_L']) for r in res if 'error' not in r for c in r['contacts'] if c['stance'] and (c['foot_margin_m'] is None or c['foot_margin_m'] < 0.1)]
    print('stances with foot margin < 0.1 m:', len(low))
    for d in low[:30]: print('  ', d)
    return 0

if __name__ == '__main__':
    sys.exit(main())
