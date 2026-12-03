#!/usr/bin/env python3
"""G1 + G2 (PLAN_multi_dataset.md section 3.2): inventory of the extracted Dimitrov 2023 files and the
plate-to-foot mapping of every ExternalLoads XML.

    python3 -I -B g1_inventory.py --extract DIR --out inventory.json [--csv inventory.csv]

For every trial stem (a file name without its suffix _external_loads.xml / _filtered.mot / _filtered.trc
/ _id.sto / _ik.mot and their variants _ExternalLoads.xml, _external loads.xml, _external_loadsNew.xml,
_cleaned.mot, _filtered_IK.mot, _filtered_ID.sto, _inverse_dynamics.sto, case-insensitive) under RawData the record holds: subject, the relative folder,
condition (level / ramp5 / ramp15 / stairs), task (walk_slow, walk_ss, walk_fast, ascent, descent,
side_step, sit_stand_walk, stand_to_walk, static, other), speed, which files exist, the MOT header
(rows, columns, dt), TRC header (rate, frames, markers, units), IK/ID rows and dt, and the XML mapping
{force1: body, force2: body}.  Nothing is executed; only text headers are read (first 12 lines).
"""
import argparse, csv, json, os, re, sys
import xml.etree.ElementTree as ET

SUFFIXES = {
    # order matters: the first regex that matches a file name wins
    'xml': re.compile(r'_(external[ _]?loads(new)?|)\.xml$', re.I),   # _external_loads / _ExternalLoads / _external loads / _external_loadsNew / P09 "Stairs_SlowSpeed04_.xml"
    'ik': re.compile(r'_(filtered_)?ik\.mot$', re.I),                   # _IK.mot / _ik.mot / P06 _filtered_IK.mot
    'id': re.compile(r'_((filtered_)?id|inverse_dynamics)\.sto$', re.I),  # _ID.sto / _id.sto / _filtered_ID.sto / P02 _inverse_dynamics.sto
    'mot': re.compile(r'_(filtered|cleaned)\.mot$', re.I),              # _filtered.mot / P05 _cleaned.mot
    'trc': re.compile(r'_filtered\.trc$', re.I),
}
IK_SETTINGS = re.compile(r'ik_settings\.xml$', re.I)

def header_lines(path, n=12):
    out = []
    with open(path, 'r', errors='replace') as fh:
        for i, line in enumerate(fh):
            out.append(line.rstrip('\n'))
            if i >= n: break
    return out

def mot_info(path):
    """rows, columns, column names, first two times of an OpenSim .mot/.sto."""
    info = {'rows': None, 'cols': None, 'dt': None, 'columns': None, 'in_degrees': None}
    try:
        with open(path, 'r', errors='replace') as fh:
            lines = []
            for line in fh:
                lines.append(line.rstrip('\n'))
                if line.strip().lower() == 'endheader':
                    break
            for l in lines:
                m = re.match(r'nRows=(\d+)', l); 
                if m: info['rows'] = int(m.group(1))
                m = re.match(r'nColumns=(\d+)', l)
                if m: info['cols'] = int(m.group(1))
                m = re.match(r'inDegrees=(\w+)', l)
                if m: info['in_degrees'] = m.group(1)
            hdr = fh.readline().rstrip('\n').split('\t')
            info['columns'] = [h for h in hdr if h != '']
            r1 = fh.readline().split(); r2 = fh.readline().split()
            if r1 and r2:
                info['dt'] = round(float(r2[0]) - float(r1[0]), 6)
                info['t0'] = float(r1[0])
    except Exception as e:  # noqa
        info['error'] = repr(e)
    return info

def trc_info(path):
    info = {}
    try:
        h = header_lines(path, 5)
        keys = h[1].split('\t'); vals = h[2].split('\t')
        for k, v in zip(keys, vals):
            if k in ('DataRate', 'CameraRate', 'NumFrames', 'NumMarkers', 'Units', 'OrigDataRate', 'OrigDataStartFrame', 'OrigNumFrames'):
                info[k] = v
        names = [m for m in h[3].split('\t')[2:] if m]
        info['markers'] = names
        info['n_marker_names'] = len(names)
    except Exception as e:
        info['error'] = repr(e)
    return info

def xml_mapping(path):
    out = {'forces': [], 'datafile': None}
    try:
        tree = ET.parse(path)
        for ef in tree.getroot().iter('ExternalForce'):
            d = {'name': ef.get('name')}
            for tag in ('applied_to_body', 'force_expressed_in_body', 'point_expressed_in_body',
                        'force_identifier', 'point_identifier', 'torque_identifier', 'data_source_name'):
                el = ef.find(tag)
                d[tag] = el.text.strip() if el is not None and el.text else None
            out['forces'].append(d)
        df = tree.getroot().find('.//datafile')
        out['datafile'] = df.text.strip() if df is not None and df.text else None
        m = {}
        for d in out['forces']:
            fi = d['force_identifier'] or ''
            mm = re.search(r'force(\d)', fi)
            if mm: m['force' + mm.group(1)] = d['applied_to_body']
        out['mapping'] = m
    except Exception as e:
        out['error'] = repr(e)
    return out

def classify(rel_folder, stem):
    """condition from the folder tree, direction and speed from the folder level (Ascent/Descent,
    Slow_wSpeed/Self_Selected_wSpeed/Fast_wSpeed), level-ground task from the folder
    (LG_Walk_Slow/SelfSelected/Fast, LG_SideStep, LG_Sit_Stand_Walk, LG_Stand_to_Walk) with the
    stem as fallback."""
    f = rel_folder.replace('\\', '/').lower(); s = stem.lower()
    parts = [x for x in f.split('/') if x]
    fn = f.replace(' ', '')
    cond = 'other'
    if 'levelground' in fn: cond = 'level'
    elif '15degree' in fn: cond = 'ramp15'
    elif '5degree' in fn: cond = 'ramp5'
    elif 'stairs' in parts: cond = 'stairs'
    task = 'other'
    if 'static' in s:
        task = 'static'
    elif cond in ('ramp5', 'ramp15', 'stairs'):
        if 'ascent' in parts: task = 'ascent'
        elif 'descent' in parts: task = 'descent'
    elif cond == 'level':
        folder_task = {'lg_sidestep': 'side_step', 'lg_sit_stand_walk': 'sit_stand_walk',
                       'lg_stand_to_walk': 'stand_to_walk', 'lg_walk_fast': 'walk',
                       'lg_walk_selfselected': 'walk', 'lg_walk_slow': 'walk'}
        for ptn in parts:
            if ptn in folder_task: task = folder_task[ptn]; break
        if task == 'other':
            sn = s.replace('_', '').replace(' ', '').replace('-', '')
            if 'sit' in sn and 'stand' in sn: task = 'sit_stand_walk'
            elif 'standtowalk' in sn or 'standwalk' in sn: task = 'stand_to_walk'
            elif 'sidestep' in sn: task = 'side_step'
            elif 'walk' in sn: task = 'walk'
    speed = None
    for ptn in parts:
        if ptn == 'slow_wspeed': speed = 'slow'
        elif ptn == 'fast_wspeed': speed = 'fast'
        elif ptn == 'self_selected_wspeed': speed = 'ss'
        elif ptn == 'lg_walk_slow': speed = 'slow'
        elif ptn == 'lg_walk_fast': speed = 'fast'
        elif ptn == 'lg_walk_selfselected': speed = 'ss'
    if speed is None and task == 'walk':
        if 'slow' in s: speed = 'slow'
        elif 'fast' in s: speed = 'fast'
        elif 'norm' in s: speed = 'ss'
    if task == 'walk' and speed is not None:
        task = 'walk_' + speed
    return cond, task, speed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--extract', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--csv', default=None)
    a = ap.parse_args()
    records = {}
    models = []
    others = []
    for subj in sorted(os.listdir(a.extract)):
        sp = os.path.join(a.extract, subj)
        if not os.path.isdir(sp) or not re.match(r'^P\d\d$', subj): continue
        for root, dirs, files in os.walk(sp):
            rel = os.path.relpath(root, sp)
            for fn in files:
                p = os.path.join(root, fn)
                if fn.lower().endswith('.osim'):
                    models.append({'subject': subj, 'path': os.path.join(rel, fn)}); continue
                matched = None
                if IK_SETTINGS.search(fn):
                    others.append({'subject': subj, 'path': os.path.join(rel, fn), 'size': os.path.getsize(p)}); continue
                for kind, rx in SUFFIXES.items():
                    if rx.search(fn):
                        matched = kind; stem = rx.sub('', fn); break
                if matched is None:
                    if fn.lower().endswith(('.trc', '.mot', '.sto', '.xml', '.mat')):
                        others.append({'subject': subj, 'path': os.path.join(rel, fn), 'size': os.path.getsize(p)})
                    continue
                key = (subj, rel, stem.lower())   # P02 ramp5 fast: Ramp_7Inc_FastSpeed05_external_loads.xml vs Ramp_7inc_FastSpeed05_filtered.mot
                rec = records.setdefault(key, {'subject': subj, 'folder': rel, 'stem': stem, 'files': {}})
                if stem != rec['stem'] and 'stem_variants' not in rec: rec['stem_variants'] = sorted({stem, rec['stem']})
                rec['files'][matched] = fn
                if matched == 'mot': rec['mot'] = mot_info(p)
                elif matched == 'trc': rec['trc'] = trc_info(p)
                elif matched == 'ik': rec['ik'] = mot_info(p)
                elif matched == 'id': rec['id'] = mot_info(p)
                elif matched == 'xml': rec['xml'] = xml_mapping(p)
    out = []
    for key in sorted(records):
        rec = records[key]
        cond, task, speed = classify(rec['folder'], rec['stem'])
        rec.update(condition=cond, task=task, speed=speed)
        rec['has'] = ''.join(k[0] if k in rec['files'] else '-' for k in ('xml', 'mot', 'trc', 'ik', 'id'))
        rec['mapping'] = rec.get('xml', {}).get('mapping')
        df = (rec.get('xml') or {}).get('datafile')
        if df:
            base = re.split(r'[\\/]', df)[-1]
            rec['xml_datafile_base'] = base
            rec['xml_datafile_matches_stem'] = base.lower().startswith(rec['stem'].lower() + '_')
        out.append(rec)
    with open(a.out, 'w') as fh:
        json.dump({'trials': out, 'models': models, 'other_files': others}, fh, indent=1)
    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['subject', 'condition', 'task', 'speed', 'folder', 'stem', 'has', 'mot_rows', 'mot_dt', 'mot_cols', 'trc_frames', 'trc_rate', 'trc_markers', 'ik_rows', 'ik_dt', 'id_rows', 'id_dt', 'id_cols', 'map_force1', 'map_force2'])
            for r in out:
                mo = r.get('mot', {}); tr = r.get('trc', {}); ik = r.get('ik', {}); idd = r.get('id', {}); mp = r.get('mapping') or {}
                w.writerow([r['subject'], r['condition'], r['task'], r['speed'], r['folder'], r['stem'], r['has'],
                            mo.get('rows'), mo.get('dt'), mo.get('cols'), tr.get('NumFrames'), tr.get('DataRate'), tr.get('NumMarkers'),
                            ik.get('rows'), ik.get('dt'), idd.get('rows'), idd.get('dt'), idd.get('cols'), mp.get('force1'), mp.get('force2')])
    # summary
    from collections import Counter
    print('trials', len(out), 'models', len(models), 'other files', len(others))
    c = Counter((r['subject'], r['condition']) for r in out)
    subs = sorted(set(r['subject'] for r in out))
    conds = ['level', 'ramp5', 'ramp15', 'stairs', 'other']
    print('subject ' + ' '.join(f'{k:>7s}' for k in conds))
    for s in subs:
        print(f'{s:7s} ' + ' '.join(f'{c.get((s, k), 0):7d}' for k in conds))
    print('has-pattern counts:', Counter(r['has'] for r in out).most_common())
    print('task x cond:', sorted(Counter((r['condition'], r['task'], str(r['speed'])) for r in out).items()))
    print('mappings:', Counter(json.dumps(r['mapping'], sort_keys=True) for r in out).most_common())
    bad = [(r['subject'], r['folder'], r['stem'], r.get('xml_datafile_base')) for r in out if r.get('xml') and r.get('xml_datafile_matches_stem') is False]
    print('xml datafile basename does not start with stem:', len(bad), bad[:20])
    print('file name variants:', Counter((k, re.sub(r'^.*?(?=_[^_]*$)', '', v)) for r in out for k, v in r['files'].items() if k in ('ik','id','mot','xml')).most_common())
    print('mot dt:', Counter(r.get('mot', {}).get('dt') for r in out).most_common(), 'mot cols:', Counter(r.get('mot', {}).get('cols') for r in out).most_common())
    print('trc rate:', Counter(r.get('trc', {}).get('DataRate') for r in out).most_common(), 'markers:', Counter(r.get('trc', {}).get('NumMarkers') for r in out).most_common(), 'units:', Counter(r.get('trc', {}).get('Units') for r in out).most_common())
    print('ik dt:', Counter(r.get('ik', {}).get('dt') for r in out).most_common(), 'id dt:', Counter(r.get('id', {}).get('dt') for r in out).most_common(), 'id cols:', Counter(r.get('id', {}).get('cols') for r in out).most_common())
    print('other files:', [(o['subject'], o['path']) for o in others][:40])
    return 0

if __name__ == '__main__':
    sys.exit(main())
