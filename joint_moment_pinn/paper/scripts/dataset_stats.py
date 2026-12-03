"""Descriptive statistics of the three analysed datasets, computed from the project's data files.

Run:  python3 -I -B paper/scripts/dataset_stats.py
Writes paper/dataset_stats.json (every number) and paper/dataset_stats.tex (the table).
All arrays are loaded with allow_pickle=False; the large Camargo arrays are memory-mapped and read in chunks.
"""
import csv, json, glob, os, sys, datetime
import numpy as np

P = '/path/to/pinn_feasibility'
DS = '/path/to/ds007554'
OUT_JSON = f'{P}/paper/dataset_stats.json'
OUT_TEX = f'{P}/paper/dataset_stats.tex'
RAD = 180.0 / np.pi


def q(a, p):
    return [float(x) for x in np.atleast_1d(np.percentile(a, p))]


def gait_stats(root, rate_hz, X_path, q_idx, pelvis_idx=None, chunk=2_000_000):
    """root: dataset dir with trials.csv, meta.json, frames.npz, Y.npy. X_path: X.npy with the q columns q_idx
    (hip_flexion_r, knee_angle_r, ankle_angle_r) and, optionally, pelvis_idx (tx, ty, tz)."""
    meta = json.load(open(f'{root}/meta.json'))
    trials = list(csv.DictReader(open(f'{root}/trials.csv')))
    fr = np.load(f'{root}/frames.npz', allow_pickle=False)
    valid, stance, subj, mode, cond, split = (fr[k] for k in ['valid', 'stance', 'subj', 'mode', 'cond', 'split'])
    Y = np.load(f'{root}/Y.npy', mmap_mode='r', allow_pickle=False)
    N = valid.shape[0]
    assert Y.shape[0] == N and N == meta['counts']['n_frames'] == sum(int(t['n_frames']) for t in trials)
    mode_codes = meta['mode_codes']
    split_codes = meta['split_definition']['split_codes']
    out = {'n_trials': len(trials), 'n_frames': int(N), 'rate_hz': rate_hz, 'hours_recorded': N / rate_hz / 3600.0}
    out['n_usable'] = int(valid.sum())
    out['usable_fraction'] = out['n_usable'] / N
    assert out['n_usable'] == meta['counts']['n_valid']
    out['trials_by_mode'] = {m: sum(1 for t in trials if t['mode'] == m) for m in mode_codes}
    out['frames_by_mode'] = {m: int((mode == c).sum()) for m, c in mode_codes.items()}
    out['usable_by_mode'] = {m: int((valid & (mode == c)).sum()) for m, c in mode_codes.items()}
    out['usable_by_split'] = {s: int((valid & (split == c)).sum()) for s, c in split_codes.items()}
    out['stance_fraction_usable'] = float(stance[valid].mean())
    # subjects
    subjects = sorted(set(t['subject'] for t in trials))
    out['subjects'] = subjects
    out['n_subjects'] = len(subjects)
    per_sub = {s: {} for s in subjects}
    for t in trials:
        per_sub[t['subject']]['mass_info'] = float(t['mass_info'])
        per_sub[t['subject']]['mass_model'] = float(t['mass_model'])
        per_sub[t['subject']]['height_m'] = float(t['height_m'])
    masses = np.array([per_sub[s]['mass_info'] for s in subjects])
    mmodel = np.array([per_sub[s]['mass_model'] for s in subjects])
    heights = np.array([per_sub[s]['height_m'] for s in subjects])
    out['mass_kg'] = {'median': float(np.median(masses)), 'min': float(masses.min()), 'max': float(masses.max()), 'mean': float(masses.mean()), 'sd': float(masses.std(ddof=1))}
    out['mass_model_minus_info_pct'] = {'min': float(((mmodel - masses) / masses * 100).min()), 'max': float(((mmodel - masses) / masses * 100).max())}
    out['height_m'] = {'median': float(np.median(heights)), 'min': float(heights.min()), 'max': float(heights.max()), 'mean': float(heights.mean()), 'sd': float(heights.std(ddof=1))}
    # frames.npz 'subj' holds the numeric id of the subject code (P01 -> 1, AB06 -> 6); derive the map from trials.csv start_row
    subj_codes = {}
    for t in trials:
        code = int(subj[int(t['start_row'])])
        assert subj_codes.setdefault(t['subject'], code) == code
    assert len(set(subj_codes.values())) == len(subjects)
    us = np.array([int((valid & (subj == subj_codes[s])).sum()) for s in subjects])
    assert int(us.sum()) == out['n_usable']
    out['usable_per_subject'] = {'median': float(np.median(us)), 'min': int(us.min()), 'max': int(us.max())}
    out['usable_per_subject_values'] = {s: int(v) for s, v in zip(subjects, us)}
    # trial durations
    dur = np.array([int(t['n_frames']) for t in trials]) / rate_hz
    out['trial_duration_s'] = {'median': float(np.median(dur)), 'min': float(dur.min()), 'max': float(dur.max()), 'total_h': float(dur.sum() / 3600)}
    # conditions
    out['ramp_inclines_deg'] = sorted(set(round(float(t['incline_deg']), 3) for t in trials if t['mode'] == 'ramp'))
    out['stair_heights_in'] = sorted(set(round(float(t['stair_in']), 3) for t in trials if t['mode'] == 'stair'))
    # targets on usable frames, by split
    tr = valid & (split == split_codes['train'])
    for name, m in [('usable', valid), ('train', tr)]:
        Ym = np.asarray(Y[m])
        assert np.isfinite(Ym).all()
        out[f'target_{name}'] = {}
        for j, jn in enumerate(meta['target_names']):
            y = Ym[:, j]
            out[f'target_{name}'][jn] = {'n': int(y.size), 'rms': float(np.sqrt(np.mean(y ** 2))), 'mean': float(y.mean()), 'sd': float(y.std()),
                                         'p01': q(y, 1)[0], 'p50': q(y, 50)[0], 'p99': q(y, 99)[0], 'min': float(y.min()), 'max': float(y.max())}
    # coordinates (chunked, usable frames only)
    X = np.load(X_path, mmap_mode='r', allow_pickle=False)
    assert X.shape[0] == N
    cols = list(q_idx) + (list(pelvis_idx) if pelvis_idx else [])
    parts = []
    for a in range(0, N, chunk):
        b = min(N, a + chunk)
        v = valid[a:b]
        if v.any():
            parts.append(np.asarray(X[a:b][:, cols])[v])
    Xu = np.concatenate(parts)
    assert Xu.shape[0] == out['n_usable']
    out['angles_deg_usable'] = {}
    for k, jn in enumerate(['hip_flexion_r', 'knee_angle_r', 'ankle_angle_r']):
        a = Xu[:, k] * RAD
        out['angles_deg_usable'][jn] = {'p01': q(a, 1)[0], 'p50': q(a, 50)[0], 'p99': q(a, 99)[0], 'min': float(a.min()), 'max': float(a.max())}
    if pelvis_idx:
        mu = mode[valid]
        out['pelvis_m_by_mode_usable'] = {}
        for m, c in mode_codes.items():
            sel = mu == c
            if sel.any():
                out['pelvis_m_by_mode_usable'][m] = {ax: {'p01': q(Xu[sel, 3 + i], 1)[0], 'p99': q(Xu[sel, 3 + i], 99)[0], 'min': float(Xu[sel, 3 + i].min()), 'max': float(Xu[sel, 3 + i].max())}
                                                    for i, ax in enumerate(['tx', 'ty', 'tz'])}
        # training-range check for the paper's pelvis-frame sentence
        trm = split[valid] == split_codes['train']
        out['pelvis_train_range_m'] = {ax: {'min': float(Xu[trm, 3 + i].min()), 'max': float(Xu[trm, 3 + i].max())} for i, ax in enumerate(['tx', 'ty', 'tz'])}
    return out


def cmx7_stats():
    out = {}
    rows = list(csv.DictReader(open(f'{DS}/participants.tsv'), delimiter='\t'))
    out['n_participants'] = len(rows)
    out['sex'] = {s: sum(1 for r in rows if r['sex'] == s) for s in sorted(set(r['sex'] for r in rows))}
    out['hand'] = {s: sum(1 for r in rows if r['hand'] == s) for s in sorted(set(r['hand'] for r in rows))}
    ages = np.array([float(r['age']) for r in rows if r['age'] not in ('', 'n/a', 'NA')])
    out['age'] = {'n': int(ages.size), 'mean': float(ages.mean()), 'sd': float(ages.std(ddof=1)), 'min': float(ages.min()), 'max': float(ages.max())}
    # runs on disk
    out['runs_biodex_physio'] = len(glob.glob(f'{DS}/sub-*/ses-*/beh/*recording-biodex_physio.tsv.gz'))
    out['runs_eeg'] = len(glob.glob(f'{DS}/sub-*/ses-*/eeg/*_eeg.edf')) + len(glob.glob(f'{DS}/sub-*/ses-*/eeg/*_eeg.set')) + len(glob.glob(f'{DS}/sub-*/ses-*/eeg/*_eeg.bdf'))
    out['runs_nirs'] = len(glob.glob(f'{DS}/sub-*/ses-*/nirs/*_nirs.snirf'))
    out['sessions_dirs'] = len(glob.glob(f'{DS}/sub-*/ses-*'))
    # Biodex sidecar sampling rates
    fs = []
    for f in sorted(glob.glob(f'{DS}/sub-*/ses-*/beh/*recording-biodex_physio.json')):
        fs.append(float(json.load(open(f))['SamplingFrequency']))
    fs = np.array(fs)
    out['biodex_sidecar_rate_hz'] = {'n': int(fs.size), 'distinct': int(np.unique(fs).size), 'min': float(fs.min()), 'max': float(fs.max()), 'median': float(np.median(fs))}
    # strokes
    seg = list(csv.DictReader(open(f'{P}/reports/biodex_movements.csv')))
    out['segments_all'] = len(seg)
    out['runs_with_segments'] = len(set((r['sub'], r['ses'], r['task']) for r in seg))
    # the 516 strokes used in the stroke-completion experiments (LOG.md Step 5: |amp| > 0.8 raw units, 0.6-6 s);
    # the list is stored as a JSON string in data_proc/biodex_strokes_100hz.npz ('meta'; the 'segs' key is an object array and is not loaded)
    z = np.load(f'{P}/data_proc/biodex_strokes_100hz.npz', allow_pickle=False)
    st = json.loads(str(z['meta']))
    out['strokes'] = len(st)
    out['strokes_source'] = 'data_proc/biodex_strokes_100hz.npz meta: the strokes used in the stroke-completion experiments (|amp| > 0.8 raw units and 0.6 s <= duration <= 6 s, LOG.md Step 5)'
    out['stroke_participants'] = sorted(set(r['sub'] for r in st))
    out['strokes_by_session'] = {k: sum(1 for r in st if r['ses'] == k) for k in sorted(set(r['ses'] for r in st))}
    out['strokes_by_task'] = {k: sum(1 for r in st if r['task'] == k) for k in sorted(set(r['task'] for r in st))}
    per = {}
    for r in st:
        per.setdefault(r['sub'], 0); per[r['sub']] += 1
    v = np.array(list(per.values()))
    out['strokes_per_participant'] = {'median': float(np.median(v)), 'min': int(v.min()), 'max': int(v.max()), 'values': per}
    sets = {}
    for r in st:
        sets.setdefault((r['sub'], r['ses']), 0); sets[(r['sub'], r['ses'])] += 1
    out['participant_session_sets'] = len(sets)
    out['sets_ge10_strokes'] = sum(1 for k, n in sets.items() if n >= 10)
    out['strokes_per_set'] = {f'{k[0]}_{k[1]}': n for k, n in sorted(sets.items())}
    # durations are stored in nominal-clock seconds (sidecar 1882.45 Hz); the DAQ ran at about 1995 Hz (scripts/lumi/trackA_sweep.py RATE)
    CLOCK = 1882.453362622982 / 1995.0
    out['clock_factor_nominal_to_true'] = CLOCK
    a = np.abs(np.array([float(r['amp']) for r in st])); d = np.array([float(r['dur_nominal']) for r in st]) * CLOCK
    for name, x in [('duration_s', d), ('amplitude_raw', a)]:
        out['stroke_' + name] = {'median': float(np.median(x)), 'q1': q(x, 25)[0], 'q3': q(x, 75)[0], 'min': float(x.min()), 'max': float(x.max())}
    out['strokes_total_s'] = float(d.sum())
    out['amplitude_deg_approx'] = {'note': 'raw analogue units; about 29 mV per degree (LOG.md), so 1.75 raw units is about 60 deg', 'median_deg': float(np.median(a) / 0.029)}
    return out


def dimitrov_participant_info(extract_dir):
    """Age, Sex, Weight, Height from the Participant_Information struct of the per-participant MAT files (read-only;
    scipy.io.loadmat parses the binary MAT format and runs nothing). Values are stored as strings such as '79.4kg', '174cm';
    P02's height is stored as '198' without a unit (the paper gives the height range 154-198 cm)."""
    import scipy.io
    info = {}
    for i in range(1, 11):
        code = f'P{i:02d}'
        m = scipy.io.loadmat(f'{extract_dir}/{code}/{code}.mat', squeeze_me=True, struct_as_record=False)
        top = m[[k for k in m if not k.startswith('__')][0]]
        pi = top.Participant_Information
        d = {f: str(getattr(pi, f)) for f in pi._fieldnames}
        info[code] = {'age_y': float(d['Age']), 'sex': {'Male': 'M', 'Female': 'F'}[d['Sex']],
                      'mass_kg': float(d['Weight'].replace('kg', '')), 'height_m': float(d['Height'].replace('cm', '')) / 100.0}
    h = np.array([info[c]['height_m'] for c in sorted(info)])
    w = np.array([info[c]['mass_kg'] for c in sorted(info)])
    a = np.array([info[c]['age_y'] for c in sorted(info)])
    out = {'per_subject': info,
           'height_measured_m': {'median': float(np.median(h)), 'min': float(h.min()), 'max': float(h.max()), 'mean': float(h.mean()), 'sd': float(h.std(ddof=1))},
           'mass_info_kg': {'median': float(np.median(w)), 'min': float(w.min()), 'max': float(w.max()), 'mean': float(w.mean()), 'sd': float(w.std(ddof=1))},
           'age_y': {'median': float(np.median(a)), 'min': float(a.min()), 'max': float(a.max()), 'mean': float(a.mean()), 'sd': float(a.std(ddof=1))},
           'sex': {'F': sum(1 for c in info if info[c]['sex'] == 'F'), 'M': sum(1 for c in info if info[c]['sex'] == 'M')}}
    return out


def fmt_int(n):
    s = f'{int(round(n)):d}'
    if len(s) <= 4:
        return s
    g = []
    while s:
        g.insert(0, s[-3:]); s = s[:-3]
    return '\\,'.join(g)


def main():
    res = {'created_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), 'script': 'paper/scripts/dataset_stats.py'}
    res['cmx7'] = cmx7_stats()
    print('cmx7 done', file=sys.stderr)
    res['dimitrov'] = gait_stats(f'{P}/dimitrov_data/dataset_final', 100.0, f'{P}/dimitrov_data/dataset_final/X.npy', q_idx=[2, 5, 6])
    pi = dimitrov_participant_info(f'{P}/dimitrov_raw/extract')
    res['dimitrov']['height_proxy_m'] = res['dimitrov'].pop('height_m')   # the analysis input: hip-to-ankle distance of the ramp-5 model / 0.491
    res['dimitrov'].update(pi)
    # the model mass used in the analysis equals the MAT Participant_Information weight for every subject
    for code, v in pi['per_subject'].items():
        mass_used = [float(t['mass_info']) for t in csv.DictReader(open(f'{P}/dimitrov_data/dataset_final/trials.csv')) if t['subject'] == code]
        assert mass_used and all(abs(m - v['mass_kg']) < 0.05 for m in mass_used), (code, v['mass_kg'], set(mass_used))
    print('dimitrov done', file=sys.stderr)
    # Camargo: usable mask, splits and Y from dataset_a7 (condition-shift split); coordinates incl. pelvis translations from dataset_v1/X.npy (56 features, same rows)
    v1 = json.load(open(f'{P}/camargo_data/dataset_v1/meta.json'))
    fn = v1['feature_names']
    res['camargo'] = gait_stats(f'{P}/camargo_data/dataset_a7', 200.0, f'{P}/camargo_data/dataset_v1/X.npy',
                                q_idx=[fn.index('q_hip_flexion_r'), fn.index('q_knee_angle_r'), fn.index('q_ankle_angle_r')],
                                pelvis_idx=[fn.index('q_pelvis_tx'), fn.index('q_pelvis_ty'), fn.index('q_pelvis_tz')])
    res['camargo']['v1_split_usable'] = v1['counts']['valid_by_split']
    print('camargo done', file=sys.stderr)
    json.dump(res, open(OUT_JSON, 'w'), indent=1)
    write_tex(res)


def write_tex(res):
    c, g, d = res['cmx7'], res['camargo'], res['dimitrov']

    def rng(x, f='{:.1f}'):
        return f'{f.format(x["min"])}--{f.format(x["max"])}'

    def tgt(ds, j):
        t = ds['target_train'][j]
        return f'{t["rms"]:.3f} (${t["p01"]:.2f}$, ${t["p99"]:.2f}$)'

    def ang(ds, j):
        a = ds['angles_deg_usable'][j]
        return f'${a["p01"]:.0f}$ to ${a["p99"]:.0f}$'

    def pct(x):
        return f'{100 * x:.1f}\\,\\%'
    rows = []
    rows.append(('Participants', f'{c["n_participants"]} ({len(c["stroke_participants"])} with usable dynamometer traces)', str(g['n_subjects']), str(d['n_subjects'])))
    rows.append(('Sex (women / men)', f'{c["sex"]["F"]} / {c["sex"]["M"]}', 'not in the converted files (Table~\\ref{tab:alldatasets})', f'{d["sex"]["F"]} / {d["sex"]["M"]}'))
    rows.append(('Age (years)', f'{c["age"]["mean"]:.1f} $\\pm$ {c["age"]["sd"]:.1f}, {c["age"]["min"]:.0f}--{c["age"]["max"]:.0f} ($n = {c["age"]["n"]}$ recorded)', 'not in the converted files (Table~\\ref{tab:alldatasets})', f'{d["age_y"]["mean"]:.1f} $\\pm$ {d["age_y"]["sd"]:.1f}, {d["age_y"]["min"]:.0f}--{d["age_y"]["max"]:.0f}'))
    rows.append(('Body mass (kg), median and range', '--', f'{g["mass_kg"]["median"]:.1f}, {rng(g["mass_kg"])}', f'{d["mass_kg"]["median"]:.1f}, {rng(d["mass_kg"])}'))
    rows.append(('Height (m), median and range', '--', f'{g["height_m"]["median"]:.2f}, {rng(g["height_m"], "{:.2f}")}', f'{d["height_measured_m"]["median"]:.2f}, {rng(d["height_measured_m"], "{:.2f}")}'))
    rows.append(('Height input used in the analysis (m), median and range', '--', 'as above', f'{d["height_proxy_m"]["median"]:.2f}, {rng(d["height_proxy_m"], "{:.2f}")} (proxy)'))
    rows.append(('Recordings', f'{c["runs_biodex_physio"]} dynamometer runs ({c["runs_with_segments"]} with segmented movements); {c["runs_eeg"]} EEG runs', f'{fmt_int(g["n_trials"])} trials (treadmill {g["trials_by_mode"]["treadmill"]}, level {g["trials_by_mode"]["levelground"]}, ramp {fmt_int(g["trials_by_mode"]["ramp"])}, stair {g["trials_by_mode"]["stair"]})', f'{d["n_trials"]} trials (level {d["trials_by_mode"]["levelground"]}, ramp {d["trials_by_mode"]["ramp"]}, stair {d["trials_by_mode"]["stair"]})'))
    rows.append(('Trial duration (s), median and range', f'stroke {c["stroke_duration_s"]["median"]:.2f}, {c["stroke_duration_s"]["min"]:.2f}--{c["stroke_duration_s"]["max"]:.2f}', f'{g["trial_duration_s"]["median"]:.0f}, {g["trial_duration_s"]["min"]:.0f}--{g["trial_duration_s"]["max"]:.0f}', f'{d["trial_duration_s"]["median"]:.1f}, {d["trial_duration_s"]["min"]:.1f}--{d["trial_duration_s"]["max"]:.1f}'))
    rows.append(('Frames (rate), recorded time', f'{fmt_int(c["strokes"])} strokes (about 106\\,Hz after clock correction), {c["strokes_total_s"] / 60:.0f}\\,min of movement', f'{fmt_int(g["n_frames"])} (200\\,Hz), {g["hours_recorded"]:.1f}\\,h', f'{fmt_int(d["n_frames"])} (100\\,Hz), {d["hours_recorded"] * 60:.0f}\\,min'))
    rows.append(('Usable frames (share of recorded)', f'{fmt_int(c["strokes"])} of {c["segments_all"]} segmented movements', f'{fmt_int(g["n_usable"])} ({pct(g["usable_fraction"])})', f'{fmt_int(d["n_usable"])} ({pct(d["usable_fraction"])})'))
    rows.append(('Usable frames per participant, median (range)', f'strokes {c["strokes_per_participant"]["median"]:.0f} ({c["strokes_per_participant"]["min"]}--{c["strokes_per_participant"]["max"]})', f'{fmt_int(g["usable_per_subject"]["median"])} ({fmt_int(g["usable_per_subject"]["min"])}--{fmt_int(g["usable_per_subject"]["max"])})', f'{fmt_int(d["usable_per_subject"]["median"])} ({fmt_int(d["usable_per_subject"]["min"])}--{fmt_int(d["usable_per_subject"]["max"])})'))
    rows.append(('Usable frames by condition', f'repetition 1 / 2 / 3: {c["strokes_by_session"]["ses-01"]} / {c["strokes_by_session"]["ses-02"]} / {c["strokes_by_session"]["ses-03"]} strokes; motor task {c["strokes_by_task"].get("activemotor", 0)}, combined task {c["strokes_by_task"].get("full", 0)}',
                 f'treadmill {fmt_int(g["usable_by_mode"]["treadmill"])}, level {fmt_int(g["usable_by_mode"]["levelground"])}, ramp {fmt_int(g["usable_by_mode"]["ramp"])}, stair {fmt_int(g["usable_by_mode"]["stair"])}',
                 f'level {fmt_int(d["usable_by_mode"]["levelground"])}, ramp {fmt_int(d["usable_by_mode"]["ramp"])}, stair {fmt_int(d["usable_by_mode"]["stair"])}'))
    rows.append(('Stance share of usable frames', '--', pct(g['stance_fraction_usable']), pct(d['stance_fraction_usable'])))
    rows.append(('Hip flexion ($^{\\circ}$), 1st to 99th percentile', '--', ang(g, 'hip_flexion_r'), ang(d, 'hip_flexion_r')))
    rows.append(('Knee angle ($^{\\circ}$), 1st to 99th percentile', '--', ang(g, 'knee_angle_r'), ang(d, 'knee_angle_r')))
    rows.append(('Ankle angle ($^{\\circ}$), 1st to 99th percentile', '--', ang(g, 'ankle_angle_r'), ang(d, 'ankle_angle_r')))
    rows.append(('Hip moment (N\\,m/kg), RMS (1st, 99th pct.), training frames', '--', tgt(g, 'hip_flexion_r'), tgt(d, 'hip_flexion_r')))
    rows.append(('Knee moment (N\\,m/kg), RMS (1st, 99th pct.), training frames', '--', tgt(g, 'knee_angle_r'), tgt(d, 'knee_angle_r')))
    rows.append(('Ankle moment (N\\,m/kg), RMS (1st, 99th pct.), training frames', '--', tgt(g, 'ankle_angle_r'), tgt(d, 'ankle_angle_r')))
    rows.append(('Stroke amplitude (raw units), median (IQR)', f'{c["stroke_amplitude_raw"]["median"]:.2f} ({c["stroke_amplitude_raw"]["q1"]:.2f}--{c["stroke_amplitude_raw"]["q3"]:.2f}); about 29\\,mV per degree', '--', '--'))
    rows.append(('Stroke duration (s), median (IQR)', f'{c["stroke_duration_s"]["median"]:.2f} ({c["stroke_duration_s"]["q1"]:.2f}--{c["stroke_duration_s"]["q3"]:.2f}), clock-corrected', '--', '--'))
    lines = []
    lines.append('% Generated by paper/scripts/dataset_stats.py on ' + res['created_utc'] + ' from the project data files; numbers in paper/dataset_stats.json. Do not edit by hand.')
    lines.append('\\begin{table}[t]')
    lines.append('\\centering')
    lines.append('\\footnotesize')
    lines.append('\\caption{Descriptive statistics of the three datasets, computed from the converted files (CMx7-MM: participants.tsv and the 516 stroke segments used in the stroke-completion experiments, durations corrected from the nominal sidecar clock to the fitted acquisition rate; Camargo and Dimitrov: the converted frame arrays of the condition-shift split). Usable frames have a known right-foot wrench and finite targets. Moment statistics are over the training frames of the condition-shift split (Camargo: treadmill and level ground; Dimitrov: level ground), angle percentiles over all usable frames. Dimitrov sex, age, body mass and height are read from the Participant\\_Information field of the per-participant MAT files; the height input of the analysis was a proxy (hip-to-ankle distance of the ramp-5 scaled model divided by 0.491) fixed in the conversion before that field was located, so both are listed. The Dimitrov level-ground training session differs from the ramp and stair session, and the dataset is underpowered by the pre-specified kill criterion (kernel ridge validation $R^2$ 0.258 on the knee). Entries marked ``publication\'\' are taken from the data descriptor, not from the files.}')
    lines.append('\\label{tab:stats}')
    lines.append('\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{3.8cm}>{\\raggedright\\arraybackslash}p{4.0cm}>{\\raggedright\\arraybackslash}p{3.6cm}>{\\raggedright\\arraybackslash}p{3.2cm}@{}}')
    lines.append('\\toprule')
    lines.append(' & CMx7-MM & Camargo 2021 & Dimitrov 2023 \\\\')
    lines.append('\\midrule')
    for i, r in enumerate(rows):
        lines.append(' & '.join(r) + ' \\\\')
        if i in (4, 11, 17):
            lines.append('\\addlinespace')
    lines.append('\\bottomrule')
    lines.append('\\end{tabular}')
    lines.append('\\end{table}')
    open(OUT_TEX, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
