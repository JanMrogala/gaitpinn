#!/usr/bin/env python3
"""Compact dataset tables (rows = datasets, columns = basic statistics) for the datasets chapter.

Input: reports/dataset_tables_basic/compact_checked.json, the checker-corrected compact records of the Opus
workflow wf_c8c6d214-f40 (one condenser + one checker per dataset, both reading the verified row texts of
reports/dataset_stats_all/rows.json).  Every number in every cell is re-checked here against those row texts
(the files written to the scratchpad are regenerated below from rows.json, so the check needs nothing else).

Output: paper/dataset_tables_basic.tex (three tables), paper/dataset_macros.tex (counts for the text),
reports/dataset_tables_basic/compact_used.json (the records as rendered, with the fixes applied here).

Usage: python3 -I -B paper/scripts/dataset_tables_basic.py   (from the project directory)
"""
import json
import os
import re
import statistics
import sys

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROWS = os.path.join(P, 'reports', 'dataset_stats_all', 'rows.json')
COMPACT = os.path.join(P, 'reports', 'dataset_tables_basic', 'compact_checked.json')
OUT_TEX = os.path.join(P, 'paper', 'dataset_tables_basic.tex')
OUT_MAC = os.path.join(P, 'paper', 'dataset_macros.tex')
OUT_USED = os.path.join(P, 'reports', 'dataset_tables_basic', 'compact_used.json')

# Wording fixes applied after the checks (reason in the comment); recorded in compact_used.json.  The second check
# (Opus workflow wf_a853f2b0-2ae, 2026-11-03) read the rendered tables against rows.json; its findings are marked [A..], [B..], [C..].
FIXES = {
    # the wording rule of the project: "healthy adults" without an age qualifier; the age column carries the age
    ('vielemeyer2026', 'population'): ('healthy young adults', 'healthy adults'),
    # the checker shortened the required wording to fit a 32-character limit; the column wraps, so use the full form
    ('hood2020', 'population'): ('transfemoral amputation', 'people with unilateral transfemoral amputation'),
    ('vancriekinge2023', 'population'): ('healthy adults, stroke survivors', 'healthy adults and stroke survivors'),
    # "mixed (see note)" says nothing in a table; the note lists the groups [A12]
    ('addbiomechanics', 'population'): ('mixed (see note)', 'mixed: mostly healthy adults, children, people with knee arthroplasty'),
    # the UCI release holds 4 of the 12 recorded subjects (note); say so in the cell [A2]
    ('opportunity', 'population'): ('n.r.', 'n.r. (UCI release: 4 of 12 recorded)'),
    # "stroke" is a project term (one out-and-back movement); the 516 come from 11 participants [A1]
    ('cmx7', 'amount'): ('516 strokes', '516 out-and-back movements (11 participants)'),
    # the age is known for 19 of the 30 participants [A5]
    ('cmx7', 'age_y'): ('25.5 +- 5.4', '25.5 +- 5.4 (n = 19)'),
    # the files hold position only; the sidecar rate is nominal, the true rate comes from the re-synchronisation [B2]
    ('cmx7', 'kinematics'): ('Biodex 1 DOF, 1862.75 Hz', 'Biodex 1 DOF position; sidecar median 1862.75 Hz^* (true about 1997-1999 Hz^+)'),
    # 806 trials shipped, 776 kept after our exclusions [A3]
    ('dimitrov2023', 'amount'): ('776 trials', '806 trials (776 kept)'),
    # every Dimitrov result carries the session, kill-criterion and height-proxy caveats [C1]
    ('dimitrov2023', 'reason'): ('level->ramps/stairs joint moments; underpowered (knee R2 0.258)',
                                 'level->ramps/stairs joint moments, with a session shift (level trials in one session, ramps and stairs in another); '
                                 'pre-specified kill criterion fired: kernel ridge validation R2 hip 0.734, knee 0.258, ankle 0.788 < 0.8, so underpowered; '
                                 'height input is a proxy (hip-to-ankle distance of the ramp-5 model / 0.491)'),
    # the sex split covers the 19 participants described in the paper; the files hold 20 IDs [A4]
    ('cogbeacon', 'sex'): ('13 M / 6 F', '13 M / 6 F of 19'),
    ('cogbeacon', 'population'): ('healthy adults', 'healthy adults (20 IDs; paper: 19)'),
    # "healthy" comes only from a third-party re-use of the data [A7]
    ('emg_elbow', 'population'): ('healthy adults', 'healthy adults (third-party report)'),
    ('emg_elbow', 'amount'): ('1,199 angle peaks', '1,199 angle peaks (repetitions)'),       # [A13]
    ('emg_elbow', 'imu'): ('yes', 'angle only, no raw'),                                      # [B7]
    # the pooled age of a young and an older group hides the design; give both groups [A8]
    ('olst', 'age_y'): ('50.1 +- 22.9', '26.4 +- 3.7 / 70.9 +- 4.3'),
    ('wbds2018', 'age_y'): ('47.1 +- 19.5', '27.6 +- 4.4 / 64.5 +- 7.1'),
    # K2MUSE: treadmill protocol, two populations, two stated licences, GRF unconfirmed, never downloaded [A11, A12, B5, C3, C4]
    ('k2muse', 'activities'): ('level, ramps, fatigue, inter-day', 'treadmill level, ramps; fatigue, inter-day'),
    ('k2muse', 'population'): ('young and older adults', 'healthy young adults, older male workers'),
    ('k2muse', 'forces'): ('GRF 1000 Hz (treadmill)', 'GRF 1000 Hz (treadmill), C3D only, unconfirmed'),
    ('k2muse', 'reason'): ('fails forcing-term test; lower-body markers; never downloaded',
                           'fails forcing-term test; lower-body markers; never downloaded for analysis'),
    ('k2muse', 'licence'): ('CC BY-NC 4.0', 'CC BY-NC 4.0 / CC BY-NC-SA 4.0'),
    # AddBiomechanics: "none" rests on 13 sampled subjects; the reason names the leak [B12, C2]
    ('addbiomechanics', 'other_signals'): ('none', 'none in 13 sampled subjects'),
    ('addbiomechanics', 'reason'): ('only ramps/stairs are Camargo 2021 (analysed); GRF would partly leak',
                                    'only instrumented ramps/stairs are Camargo 2021 (analysed); kinematics tuned to GRF, so physics would partly leak the label'),
    # the 2-4 N signal is read against the 757 N load [C5]
    ('dossantos2017', 'reason'): ('inverted pendulum closes, but signal only 2-4 N; methods sandbox only',
                                  'inverted pendulum closes on one trial, but dynamic signal only 2-4 N on a 757 N load; methods sandbox only'),
    ('lencioni2019', 'emg'): ('8 ch, 960 Hz', '8 ch, 800/960/1000 Hz'),                        # [B3]
    ('reznick2021', 'forces'): ('GRF 1000 Hz (treadmill)', 'GRF 1000 Hz (text: 100 Hz), treadmill'),  # [B4]
    ('quesada2024', 'forces'): ('joint torque 100 Hz', 'joint torque (ID + FT), 100 Hz'),      # [B6]
    ('quesada2024', 'other_signals'): ('wrist FT sensor', 'wrist FT (raw not shared)'),
    ('quesada2024', 'reason'): ('only processed joint torque shared; arm equation cannot be closed',
                                'only processed joint torque shared; arm equation cannot be closed independently'),  # [C8]
    ('wang2020', 'other_signals'): ('none', 'EMG-sensor acc, treadmill acc'),                  # [B8]
    ('embry2018', 'emg'): ('4 muscles, rate n.r.', '4 muscles, rate not verified'),            # [B10]
    ('moore2015', 'other_signals'): ('none', 'treadmill acc, belt speed'),                     # [B13]
    # Bertec instrumented treadmill plus plates; the files run at 2000 Hz against 1000 Hz in the readme [B14, M1]
    ('scherpereel2023', 'forces'): ('GRF 1000 Hz', 'GRF 1000 Hz (treadmill + plates; files 2000 Hz^*)'),
}
# Provenance added or changed after the second check: 'file' = computed from the data files, 'record' = from our screening or
# experiment records, 'doc' = data descriptor / README / repository page, 'inline' = the cell carries its own marks (^* / ^+).
PROV = {
    ('dossantos2017', 'n_participants'): 'doc', ('dossantos2017', 'amount'): 'doc',           # listing-derived, like K2MUSE [A6]
    ('cogbeacon', 'population'): 'record', ('addbiomechanics', 'population'): 'file',          # [A7]
    ('addbiomechanics', 'kinematics'): 'file', ('addbiomechanics', 'forces'): 'file', ('addbiomechanics', 'other_signals'): 'file',  # [B1, B12]
    ('cmx7', 'kinematics'): 'inline', ('cmx7', 'emg'): 'file',                                  # [B1, B2]
    ('vielemeyer2026', 'kinematics'): 'file', ('k2muse', 'forces'): 'record',                   # [B1, B5]
    ('scherpereel2023', 'forces'): 'inline',                                                    # [B14]
}
# Numbers that a cell may use beyond the row texts: the Dimitrov kill-criterion values, read from the gate file (json.load only).
GATES_DIM = os.path.join(P, 'dimitrov', 'results', 'eval_files', 'gates_final.json')


def extra_text(slug):
    if slug == 'dimitrov2023':
        k = json.load(open(GATES_DIM))['kill_criteria']['krr_r2']
        r2 = k['r2']
        return (f"kill criterion: kernel ridge validation R2 hip {r2['hip_flexion_r']:.3f}, knee {r2['knee_angle_r']:.3f}, "
                f"ankle {r2['ankle_angle_r']:.3f}, threshold {k['threshold']} ({GATES_DIM})")
    return ''


GROUP = {'analysed': 'analysed', 'backup': 'reserve', 'fallback': 'reserve', 'reserve': 'reserve', 'later entry': 'reserve',
         'screened': 'set aside', 'not qualifying': 'set aside', 'not usable': 'set aside', 'rejected': 'set aside'}
GROUP_LABEL = {'analysed': 'analysed', 'reserve': 'kept in reserve', 'set aside': 'set aside'}
MODALITY_ORDER = ['mocap', 'GRF', 'EMG', 'IMU', 'dynamometer', 'EEG', 'fNIRS', 'ECG', 'video', 'other']


def row_text(rows, cells, slug):
    parts = []
    for k, v in rows[slug].items():
        parts.append(str(v))
    for k, v in cells[slug].items():
        if not k.startswith('_'):
            parts.append(str(v))
    return '\n'.join(parts)


def numbers(s):
    return re.findall(r'\d+(?:[.,]\d+)*', str(s))


def check_numbers(rec, hay):
    hay_n = set(numbers(hay))
    missing = []
    for k, v in rec.items():
        if k.startswith('_') or k in ('slug', 'provenance', 'modalities', 'n_modalities', 'has_doi', 'n_activities', 'year', 'note', 'short_name'):
            continue
        for tok in numbers(v):
            grouped = f'{int(tok):,}' if tok.isdigit() and len(tok) > 3 else tok
            plain = tok.replace(',', '')
            if tok in hay_n or grouped in hay or grouped.replace(',', ' ') in hay or plain in hay_n:
                continue
            missing.append(f'{k}: {tok}')
    # year must appear in the name or citation
    if str(rec['year']) not in rows_name_cit:
        missing.append(f"year: {rec['year']}")
    return missing


def tex(s):
    s = str(s)
    s = s.replace('\\', '')
    s = s.replace('^*', '$^{\\ast}$').replace('^+', '$^{\\dagger}$')   # inline provenance marks
    s = re.sub(r'(?<![\w$])<(?=\s?\d)', '$<$', s)
    s = s.replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('#', '\\#')
    s = s.replace('+-', '$\\pm$')
    s = s.replace('->', '$\\rightarrow$')
    s = re.sub(r'(?<=\d)-(?=\d)', '--', s)          # numeric ranges
    s = re.sub(r'(?<=\d) x (?=\d)', ' $\\times$ ', s)
    s = s.replace('~', '$\\sim$')
    s = re.sub(r'(?<![\w$])>(?=\d)', '$>$', s)
    s = re.sub(r'\bR2\b', 'R$^2$', s)
    s = re.sub(r'(\d) deg\b', r'\1$^{\\circ}$', s)
    s = s.replace(' Hz', '\\,Hz').replace(' kHz', '\\,kHz').replace(' GB', '\\,GB').replace(' min', '\\,min')
    s = re.sub(r'(\d) h\b', r'\1\\,h', s)
    s = re.sub(r'(\d) ch\b', r'\1 ch', s)
    return s


def mark(rec, field):
    p = rec['provenance'].get(field, '')
    return {'file': '$^{\\ast}$', 'record': '$^{\\dagger}$'}.get(p, '')


def main():
    global rows_name_cit
    R = json.load(open(ROWS))
    rows, cells = R['rows'], R['cells']
    C = json.load(open(COMPACT))['checks']
    recs = []
    problems = []
    for slug in sorted(C):
        rec = dict(C[slug]['corrected'])
        rec['_check_changes'] = C[slug]['changes']
        rec['_check_unresolved'] = C[slug]['unresolved']
        rec['_fixes'] = []
        for (s, f), (old, new) in FIXES.items():
            if s == slug:
                if rec[f] != old:
                    sys.exit(f'FIX does not apply: {slug}.{f} is {rec[f]!r}, expected {old!r}')
                rec[f] = new
                rec['_fixes'].append(f'{f}: {old!r} -> {new!r}')
        rec['provenance'] = dict(rec['provenance'])
        for (s, f), p in PROV.items():
            if s == slug:
                rec['_fixes'].append(f"provenance {f}: {rec['provenance'].get(f, 'doc')!r} -> {p!r}")
                rec['provenance'][f] = p
        rec['_extra_source'] = extra_text(slug)
        rows_name_cit = rows[slug]['name'] + ' ' + rows[slug]['citation']
        miss = check_numbers(rec, row_text(rows, cells, slug) + '\n' + rec['_extra_source'])
        if miss:
            problems.append((slug, miss))
        if rec['n_modalities'] != len(rec['modalities']):
            problems.append((slug, ['n_modalities != len(modalities)']))
        if rec['status'] not in GROUP:
            problems.append((slug, [f"status {rec['status']!r} not in GROUP"]))
        rec['_group'] = GROUP.get(rec['status'], '?')
        recs.append(rec)
    if problems:
        for s, m in problems:
            print('NUMBER NOT IN SOURCE:', s, m, file=sys.stderr)
        sys.exit(1)
    recs.sort(key=lambda r: (r['year'], r['short_name']))
    json.dump({'source': COMPACT, 'records': recs}, open(OUT_USED, 'w'), indent=1)
    n = len(recs)

    def name(r):
        n = tex(r['short_name'])
        return f'\\textbf{{{n}}}' if r['status'] == 'analysed' else n

    L = []
    L.append('% Generated by paper/scripts/dataset_tables_basic.py from reports/dataset_tables_basic/compact_checked.json.')
    L.append('% Do not edit by hand; edit the script or the records and regenerate.')
    # ---- Table A: who and how much
    L.append('\\begin{table}[p]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}')
    L.append("\\caption{The %d public datasets found, in order of publication year: participants and recordings. N: number of participants. "
             "Values marked $^{\\ast}$ were computed from the data files by our scripts, $^{\\dagger}$ rest on our screening records only, "
             "unmarked values come from the data descriptor, README or repository page. Bold: the three datasets analysed in this study. "
             "n.r.: not reported. Two ages separated by a slash are the young and the older group. ``Amount'' is one headline quantity per "
             "dataset, as reported by the source or, where marked $^{\\ast}$, counted by our scripts, so its unit differs between rows.}" % n)
    L.append('\\label{tab:basic_a}')
    L.append('\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.4cm}r r >{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{1.3cm}>{\\raggedright\\arraybackslash}p{1.6cm}>{\\raggedright\\arraybackslash}p{3.3cm}>{\\raggedright\\arraybackslash}p{1.9cm}@{}}')
    L.append('\\toprule')
    L.append('Dataset & Year & N & Population & Sex (M / F) & Age (y) & Activities & Amount \\\\')
    L.append('\\midrule')
    for r in recs:
        L.append(' & '.join([name(r), str(r['year']), str(r['n_participants']) + mark(r, 'n_participants'),
                             tex(r['population']) + mark(r, 'population'), tex(r['sex']) + mark(r, 'sex'), tex(r['age_y']) + mark(r, 'age_y'),
                             tex(r['activities']), tex(r['amount']) + mark(r, 'amount')]) + ' \\\\')
    L.append('\\bottomrule\\end{tabular}\\end{table}')
    # ---- Table B: signals
    L.append('')
    L.append('\\begin{table}[p]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}')
    L.append("\\caption{Recorded signals of the %d datasets. ``Mod.'' counts the distinct modalities (motion capture, ground reaction force, "
             "EMG, IMU, goniometer, dynamometer, EEG, fNIRS, ECG, video, other). Sampling rates are the main rate each source states; ``none'' "
             "means the modality was not recorded or not shared; n.r.: not reported. IMU: number of IMU units shared. Accelerometers built into "
             "EMG sensors or into the apparatus (treadmill) are listed under other signals but not counted as a modality. HD-EMG: high-density "
             "EMG; FT: force--torque sensor; ID: inverse dynamics. Marks as in Table~\\ref{tab:basic_a}.}" % n)
    L.append('\\label{tab:basic_b}')
    L.append('\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.4cm}r >{\\raggedright\\arraybackslash}p{2.7cm}>{\\raggedright\\arraybackslash}p{2.6cm}>{\\raggedright\\arraybackslash}p{2.4cm}>{\\raggedright\\arraybackslash}p{1.3cm}>{\\raggedright\\arraybackslash}p{2.7cm}@{}}')
    L.append('\\toprule')
    L.append('Dataset & Mod. & Kinematics & Forces & EMG & IMU & Other signals \\\\')
    L.append('\\midrule')
    for r in recs:
        L.append(' & '.join([name(r), str(r['n_modalities'])] + [tex(r[f]) + mark(r, f) for f in ('kinematics', 'forces', 'emg', 'imu', 'other_signals')]) + ' \\\\')
    L.append('\\bottomrule\\end{tabular}\\end{table}')
    # ---- Table C: access and use
    L.append('')
    L.append('\\begin{table}[p]\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}')
    L.append("\\caption{Access to the %d datasets and their place in this study. Licence: the licence of the data, not of the paper; "
             "``A / B'': the sources disagree. ``DOI'': whether the dataset itself (not only its paper) has a DOI. ``Use'': analysed, kept in "
             "reserve (backup, fallback, reserve, later entry) or set aside (screened, not qualifying, not usable, rejected), with the recorded "
             "status in parentheses. Reasons summarise our screening and experiment records; the numbers in this column rest on those records "
             "($^{\\dagger}$ in the sense of Table~\\ref{tab:basic_a}), not on the data descriptors.}" % n)
    L.append('\\label{tab:basic_c}')
    L.append('\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{2.4cm}>{\\raggedright\\arraybackslash}p{1.6cm}>{\\raggedright\\arraybackslash}p{1.9cm}c>{\\raggedright\\arraybackslash}p{2.2cm}>{\\raggedright\\arraybackslash}p{6.2cm}@{}}')
    L.append('\\toprule')
    L.append('Dataset & Licence & Repository & DOI & Use (status) & Reason \\\\')
    L.append('\\midrule')
    for r in recs:
        use = f"{GROUP_LABEL[r['_group']]} ({tex(r['status'])})" if r['_group'] != 'analysed' else 'analysed'
        L.append(' & '.join([name(r), tex(r['licence']), tex(r['repository']), 'yes' if r['has_doi'] else 'no', use,
                             tex(r['reason'])]) + ' \\\\')
    L.append('\\bottomrule\\end{tabular}\\end{table}')
    open(OUT_TEX, 'w').write('\n'.join(L) + '\n')

    # ---- macros for the text (counts computed here, never typed)
    parts = [r['n_participants'] for r in recs]
    years = [r['year'] for r in recs]
    mods = [r['n_modalities'] for r in recs]
    has = lambda m: sum(m in r['modalities'] for r in recs)
    grp = lambda g: sum(r['_group'] == g for r in recs)
    lic_cc = sum(r['licence'].startswith(('CC BY', 'CC0')) for r in recs)
    doi = sum(r['has_doi'] for r in recs)
    mocap_grf = sum('mocap' in r['modalities'] and 'GRF' in r['modalities'] for r in recs)
    healthy_only = sum(re.sub(r'\s*\(.*\)$', '', r['population']) == 'healthy adults' for r in recs)   # a parenthesised qualifier does not change the group
    M = {
        'nDatasets': n, 'yearMin': min(years), 'yearMax': max(years),
        'nSince': sum(y >= 2019 for y in years), 'sinceYear': 2019,
        'partMin': min(parts), 'partMax': max(parts), 'partMedian': int(statistics.median(parts)),
        'nUnderTwenty': sum(p < 20 for p in parts), 'nOverFifty': sum(p > 50 for p in parts),
        'modMedian': int(statistics.median(mods)), 'modMin': min(mods), 'modMax': max(mods),
        'nMocap': has('mocap'), 'nGRF': has('GRF'), 'nEMG': has('EMG'), 'nIMU': has('IMU'), 'nEEG': has('EEG'),
        'nMocapGRF': mocap_grf,
        'nAnalysed': grp('analysed'), 'nReserve': grp('reserve'), 'nSetAside': grp('set aside'),
        'nOpenLicence': lic_cc, 'nDOI': doi, 'nHealthyOnly': healthy_only,
        'nTreadmill': sum('treadmill' in (r['activities'] + ' ' + r['forces']).lower() for r in recs),
        'nRampOrStair': sum(any(w in r['activities'].lower() for w in ('ramp', 'stair', 'incline', 'slope', 'step up')) for r in recs),
    }
    with open(OUT_MAC, 'w') as f:
        f.write('% Generated by paper/scripts/dataset_tables_basic.py; counts over the records of the compact tables.\n')
        for k, v in M.items():
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    print('records', n, 'macros', M)
    print('wrote', OUT_TEX, OUT_MAC, OUT_USED)


if __name__ == '__main__':
    main()
