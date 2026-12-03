#!/usr/bin/env python3
"""Generate dimitrov/results/REPORT_dimitrov.md from the evaluation files copied into dimitrov/results/eval_files.

Every number in the report is formatted here from the raw JSON/CSV/sacct files (never typed from a rounded table).
Run:  python3 -I -B dimitrov/scripts/make_report_dim.py [--check TEXT] [--out PATH]
"""
import argparse, csv, json, math, os, re, sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path('/path/to/pinn_feasibility')
EV = ROOT / 'dimitrov/results/eval_files'
FIGJ = ROOT / 'dimitrov/results/figures/figures.json'
A7 = ROOT / 'camargo_data/eval_a7/final/gates.json'
LUMI_UTC_OFFSET_H = 2   # sacct prints LUMI local time (EET, UTC+2 on 2026-11-01); checked against the 19:28:19Z submission
JOB_ROLE = {'23402449': 'stage 1 (13 chunks, 83 configs, seed 0)', '23402897': 'stage 2 (seeds 1-2 of the selected configs + A at B\'s config)',
            '23402898': 'S4 learning curve, arms A-F and H', '23402899': 'S4 learning curve, arm G'}
BUDGET = {'stage 1': 12.0, 'stages 1+2': 20.0, 'S4': 10.0}
DESC = {'A': 'physics-off MLP', 'B': 'hard-ID PINN (wrench network through the physics layer)', 'C': 'soft-penalty PINN',
        'D': 'MLP with tau0 and B as extra inputs', 'E': 'kernel ridge', 'F': 'gradient boosting', 'G': 'TCN (201-frame window)',
        'H': 'kernel ridge wrench through the physics layer', 'oracle': 'physics layer with the measured wrench', 'A@B': 'physics-off MLP at B\'s configuration'}
ARMS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
SPL = {'val': 'validation (level, P03 + P08)', 'test_primary': 'ramps', 'test_secondary': 'stairs'}


def f(x, n=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 'n/a'
    return f'{x:.{n}f}'


def ci(c, n=3):
    return f'[{c[0]:.{n}f}, {c[1]:.{n}f}]'


def rci(d, n=3):
    return f'{f(d["ratio"], n)} {ci(d["ci95"], n)}'


def J(p):
    with open(p) as fh:
        return json.load(fh)


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out) + '\n'


def parse_md_table(text, heading):
    i = text.index(heading)
    lines = text[i:].split('\n')
    rows, started = [], False
    for ln in lines[1:]:
        if ln.startswith('|'):
            started = True
            cells = [c.strip() for c in ln.strip().strip('|').split('|')]
            if set(''.join(cells)) <= set('-'):
                continue
            rows.append(cells)
        elif started:
            break
    return rows[0], rows[1:]


def sacct(path):
    """Per job: the array-task rows give tasks, elapsed GPU-s, start/end and states; the .batch step rows repeat the elapsed
    time and carry the only ConsumedEnergyRaw values (the array-task rows leave that column empty)."""
    rows = [ln.rstrip('\n').split('|') for ln in open(path) if ln.strip()]
    head, body = rows[0], rows[1:]
    ix = {k: i for i, k in enumerate(head)}
    jobs = {}
    for r in body:
        jid = r[ix['JobID']]
        pre = jid.split('_')[0]
        j = jobs.setdefault(pre, dict(n=0, gpu_s=0, start=None, end=None, states=set(), gpus=set(),
                                      n_batch=0, batch_s=0, energy_J=0, power_W=[], array_energy_filled=0))
        if '.' in jid:
            assert jid.endswith('.batch'), jid
            el, en = int(r[ix['ElapsedRaw']]), int(r[ix['ConsumedEnergyRaw']] or 0)
            j['n_batch'] += 1
            j['batch_s'] += el
            j['energy_J'] += en
            if el > 0 and en > 0:
                j['power_W'].append(en / el)
            continue
        j['n'] += 1
        j['gpu_s'] += int(r[ix['ElapsedRaw']])
        j['array_energy_filled'] += bool(r[ix['ConsumedEnergyRaw']].strip())
        j['states'].add(r[ix['State']])
        j['gpus'].add(re.search(r'gres/gpu:\w+=(\d+)', r[ix['AllocTRES']]).group(1))
        s, e = r[ix['Start']], r[ix['End']]
        j['start'] = s if j['start'] is None or s < j['start'] else j['start']
        j['end'] = e if j['end'] is None or e > j['end'] else j['end']
    return jobs


def to_utc(local):
    return (datetime.fromisoformat(local) - timedelta(hours=LUMI_UTC_OFFSET_H)).strftime('%H:%M:%S')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'dimitrov/results/REPORT_dimitrov.md'))
    ap.add_argument('--check', default='not yet done at the time this file was generated')
    a = ap.parse_args()
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')

    g = J(EV / 'gates_final.json'); g1 = J(EV / 'gates_stage1_blind.json'); sel = J(EV / 'selection_stage1_blind.json')
    s = J(EV / 'secondary.json'); s3 = J(EV / 's3_latency.json'); meta = J(EV / 'dataset_meta.json'); figs = J(FIGJ)['figures']
    sum_final = open(EV / 'summary_final.md').read(); sum_blind = open(EV / 'summary_stage1_blind.md').read()
    t_blind = re.search(r'Generated (\S+Z) by', sum_blind).group(1)
    t_final = re.search(r'Generated (\S+Z) by', sum_final).group(1)
    t_unblind = re.search(r'(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)', open(EV / 'unblind_time.txt').read()).group(1)
    jobs = sacct(EV / 'sacct.txt')
    assert set(jobs) == set(JOB_ROLE), set(jobs)
    runs = list(csv.DictReader(open(EV / 'runs_final.csv')))
    a7 = J(A7) if A7.exists() else None

    K2, K3, K4 = g['K2'], g['K3'], g['K4']
    kc = g['kill_criteria']; r2 = kc['krr_r2']['r2']
    sec = g['secondary']; oth = g['others']
    uf = g['dataset']['usable_frames']
    ntrain = int(runs[0]['n_train_frames'])
    best = g['best_data_only']['model']
    sel_models = g['models']

    # per-joint seed-averaged RMSE of the selected runs from runs.csv
    def per_joint(m, split):
        rs = [r for r in runs if r['selected'] == 'True' and r['model'] == m] if m != 'A@B' else \
             [r for r in runs if r['model'] == 'A' and r['config_id'] == sel['B']]
        assert len(rs) == 3, (m, len(rs))
        out = []
        for j in ('hip', 'knee', 'ankle', 'pooled'):
            vals = [float(r[f'{split}_all_{j}']) for r in rs]
            out.append(math.sqrt(sum(v * v for v in vals) / len(vals)))
        return out

    # per-subject table from the final summary (recomputed there from pred/idx files)
    ps_head, ps_rows = parse_md_table(sum_final, '## test_primary RMSE per subject (gate models)')
    iB, iG = ps_head.index('B'), ps_head.index('G')
    b_higher = [r[0] for r in ps_rows if float(r[iB]) > float(r[iG])]
    b_lower = [f'{r[0]} ({r[iB]} vs {r[iG]})' for r in ps_rows if float(r[iB]) <= float(r[iG])]

    gh = {k: v['gpu_s'] / 3600 for k, v in jobs.items()}
    gh_stage1, gh_stage2 = gh['23402449'], gh['23402897']
    gh_s4 = gh['23402898'] + gh['23402899']
    gh_total = sum(gh.values())

    # S10 energy from the .batch step rows; the array rows are empty and the .batch rows repeat the elapsed times (checked)
    assert all(j['n_batch'] == j['n'] and j['batch_s'] == j['gpu_s'] and j['array_energy_filled'] == 0 for j in jobs.values()), jobs
    e_J = {k: v['energy_J'] for k, v in jobs.items()}
    e_total = sum(e_J.values()); n_array = sum(j['n'] for j in jobs.values()); n_rows = sum(j['n'] + j['n_batch'] for j in jobs.values())
    el_total = sum(j['gpu_s'] for j in jobs.values())
    pw = [p for j in jobs.values() for p in j['power_W']]
    assert s['S10']['n_rows'] == n_rows and abs(s['S10']['total_elapsed_s'] - el_total) < 0.5 and not s['S10']['energy_reported']
    t_stage1_start = to_utc(jobs['23402449']['start'])
    # best epochs: the 56 stage-1 seed-0 network runs, all network runs, and the selected runs (epochs run = best + 30 patience)
    S = s['S1_S2']
    NETS = ['A', 'B', 'C', 'D', 'G']
    be_stage1 = sorted(int(float(r['best_epoch'])) for r in runs if r['seed'] == '0' and r['model'] in NETS)
    be_all = sorted(int(float(r['best_epoch'])) for r in runs if r['model'] in NETS)
    assert len(be_stage1) == 56 and len(be_all) == g['early_stopping']['network_runs'] and g['early_stopping']['ended_at_max_epochs'] == 0
    med_be1 = (be_stage1[27] + be_stage1[28]) / 2
    sel_ps = [p for m in NETS + ['A@B'] for p in S[m]['per_seed']]
    assert all(p['stop_reason'] == 'early_stopping' and p['epochs_run'] == p['best_epoch'] + 30 for p in sel_ps), 'patience rule'
    be_sel = [p['best_epoch'] for p in sel_ps]; er_sel = [p['epochs_run'] for p in sel_ps]
    # the D4-preamble code-test R2 values are protocol text: read from PRE_SPEC and checked against the final values at two decimals
    pre = open(ROOT / 'dimitrov/PRE_SPEC.md').read()
    ct_r2 = re.search(r'centred R2 hip (0\.\d+), knee (0\.\d+), ankle (0\.\d+)\) and whose test-split', pre).groups()
    assert all(round(r2[j], 2) == float(v) for j, v in zip(('hip_flexion_r', 'knee_angle_r', 'ankle_angle_r'), ct_r2)), (r2, ct_r2)
    # session confound numbers from notes/G6_conversion.md (model masses; agreement with the shipped inverse dynamics)
    g6 = open(ROOT / 'dimitrov/notes/G6_conversion.md').read()
    g6_mass = g6.split('## Masses and height proxy')[1].split('\n## ')[0]
    mass_ratio = [float(x) for x in re.findall(r'^\| P\d\d \| [\d.]+ \| [\d.]+ \| ([\d.]+) \| [\d.]+ \|', g6_mass, flags=re.M)]
    assert len(mass_ratio) == 10 and max(mass_ratio) < 1.0, mass_ratio
    agree = re.findall(r'^\| (?:level|ramp5|ramp15|stairs) \| \d+ \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$', g6, flags=re.M)
    assert len(agree) == 4, agree
    agree_med = [float(r_[i]) for r_ in agree for i in (0, 2, 4)]; agree_max = [float(r_[i]) for r_ in agree for i in (1, 3, 5)]
    t_now = datetime.now(timezone.utc)
    h_since, m_since = divmod(int((t_now - datetime(2026, 11, 1, 17, 53, tzinfo=timezone.utc)).total_seconds() // 60), 60)
    mt_unblind = datetime.fromtimestamp(os.stat(EV / 'unblind_time.txt').st_mtime, tz=timezone.utc).strftime('%H:%M:%SZ')
    dev_arm = {m: sorted({r['device'] for r in runs if r['model'] == m}) for m in ('E', 'F', 'H')}
    SPS = {'val': 'validation', 'test_primary': 'ramps', 'test_secondary': 'stairs'}

    L = []
    w = L.append
    w(f'# Dimitrov 2023 joint-moment experiment (level ground -> ramps and stairs): report\n')
    w(f'Generated {now} by `dimitrov/scripts/make_report_dim.py` from the files in `dimitrov/results/eval_files/` (copies of '
      f'`dimitrov_data/eval/`, except `unblind_time.txt`, see section 10); every result number below is formatted from those files; '
      f'protocol numbers and times come from `dimitrov/PRE_SPEC.md`, `dimitrov/notes/` and LOG.md, the Camargo A7 contrast from '
      f'`camargo_data/eval_a7/final/gates.json`. Pre-specification `dimitrov/PRE_SPEC.md` '
      f'(written 2026-11-01T17:53Z, Amendments D1-D4 dated 18:44:26Z to 19:24:54Z, all before the first LUMI run). Blind stage-1 '
      f'selection {t_blind}; test splits unblinded {t_unblind}; final evaluation {t_final}; secondary outcomes {s["created"]}. '
      f'All training of the reported runs (stages 1 and 2, S4) ran on LUMI (project PROJECT_ID, small-g, one MI250X GCD per job). '
      f'Run locally, as PRE_SPEC states (the LUMI CPU allocation is exhausted): conversion, dataset build, evaluation, the figures, the S3 '
      f'latency measurement (with local refits of E, F and H, section 7) and, before submission, the CPU code tests of the Amendment D4 '
      f'preamble (validation numbers seen, test outputs never read). LOG.md Step 24 records the run. '
      f'Independent check of this report: {a.check}.\n')

    # 1 Question and answer
    w('## 1. Question and answer in brief\n')
    w(f'**Question** (PRE_SPEC): does the hard-identification physics-informed network B (a network that predicts the right-foot ground '
      f'wrench, mapped to the hip, knee and ankle moments through the rigid-body inverse dynamics of the subject\'s OpenSim model) predict '
      f'the right-leg sagittal joint moments of ramp walking better than the best data-only model when every model is trained on '
      f'level-ground trials only, on a second public dataset (Dimitrov, Bull and Farina 2023, 10 healthy adults)? Stairs are the '
      f'secondary condition. This is a replication of the Camargo experiment A7 on independent data, not a tuning of it.\n')
    w(f'**Answer.** No, with the pre-specified qualifier that this dataset is underpowered for the question (kill criterion, first bullet). '
      f'Within that label, B is detectably worse than the best data-only model and than its physics-off twin at the same configuration:\n')
    w(f'- Kill criterion fired first: the selected kernel ridge (E) reaches a centred validation R2 of {f(r2["hip_flexion_r"])} (hip), '
      f'{f(r2["knee_angle_r"])} (knee) and {f(r2["ankle_angle_r"])} (ankle) against the 0.8 threshold on knee or ankle, so by the '
      f'pre-specified rule the dataset is **underpowered for this question** (PRE_SPEC Gates; Amendment D4 item 5). The gates below are '
      f'reported in full, read with that qualifier.')
    w(f'- K2 shift check passes: {best}\'s ramp RMSE on the validation subjects is {f(K2["ratio_val_subjects"])} times its level-ground '
      f'validation RMSE (threshold {K2["threshold"]}), so the level-to-ramp shift is large enough to test. It is a shift of condition plus '
      f'session: the level and the ramp/stair trials come from different capture sessions with different model scaling and plate placement.')
    w(f'- K3 (primary) fails: B / {best} on the ramps {rci(K3)} (pooled RMSE {f(K3["rmse_model"], 4)} vs {f(K3["rmse_comparator"], 4)} N m/kg; '
      f'B is higher for {len(b_higher)} of 10 subjects). The 95 % CI lies above 1.0 and its half-width {f(K3["half_width"])} is below '
      f'the 0.15 inconclusive threshold, so this is a detected disadvantage, not an absence of evidence.')
    w(f'- K4 (ablation) fails: B / A at B\'s configuration {rci(K4)}. With the physics layer, the same hidden architecture ({sel["B"]}; '
      f'6 wrench outputs instead of 3 moments, {S["B"]["n_params"]:,} against {S["A@B"]["n_params"]:,} parameters) has a higher ramp RMSE '
      f'({f(K4["rmse_model"], 4)} vs {f(K4["rmse_comparator"], 4)} N m/kg).')
    w(f'- Stairs (secondary): B / {best} {rci(sec["K3_test_secondary"])}, B / A@B {rci(sec["K4_test_secondary"])}.')
    if a7:
        w(f'- Camargo A7 found the opposite sign on the ramps (B / G {rci(a7["K3"])}, B / A@B {rci(a7["K4"])}) and the same sign on the '
          f'stairs ({rci(a7["secondary"]["K3_test_secondary"])}). The ramp gain of A7 does not replicate here; the stair loss does.')
    dG = oth['D_vs_G_test_secondary']; dGp = oth['D_vs_G_test_primary']; aG = oth['A_vs_G_test_secondary']; cG = oth['C_vs_G_test_secondary']
    st = {m: sel_models[m]['rmse']['test_secondary']['all'] for m in ('D', 'A@B', best)}
    vsG = {sp: {m: (sec['K3_test_secondary'] if sp == 'test_secondary' else K3) if m == 'B' else oth[f'{m}_vs_{best}_{sp}']
                for m in ARMS if m != best} for sp in ('test_primary', 'test_secondary')}
    below_st = [m for m, d in vsG['test_secondary'].items() if d['ci95'][1] < 1.0]
    assert below_st == ['A', 'D'] and dG['ci95'][1] < 0.90 and aG['ci95'][1] < 1.0 and st['A@B'] < st[best] and st['D'] < st['A@B'], (below_st, st)
    beat_ramps = [m for m, d in vsG['test_primary'].items() if d['ci95'][1] < 1.0]
    assert beat_ramps == [] and oth[f'oracle_vs_{best}_test_primary']['ratio'] < 0.01, beat_ramps
    w(f'- Two arms are detectably below {best} on the stairs: D, the MLP that receives tau0 and B as extra inputs (not in the data-only '
      f'pool {", ".join(g["best_data_only"]["pool"])}), D / {best} {rci(dG)} (CI upper bound below 0.90; ramps {rci(dGp)}, no detectable '
      f'difference), and A, A / {best} {rci(aG)}. A@B is also lower ({f(st["A@B"], 4)} vs {f(st[best], 4)} N m/kg, not bootstrapped). '
      f'B ({rci(sec["K3_test_secondary"])}) and C ({rci(cG)}) are not below {best} there. Whether the extra inputs account for D\'s stair '
      f'result was not tested: there is no bootstrap of D against A@B, the same MLP configuration without them (seed-averaged stair RMSE '
      f'{f(st["D"], 4)} vs {f(st["A@B"], 4)}); that reading is a hypothesis. On the ramps no arm other than the oracle (measured wrench) '
      f'had a detectable advantage over {best}.\n')
    w(f'Figures: `figures/fig3_gates.png` (gates), `figures/fig2_rmse_arms.png` (RMSE per arm and split).\n')

    # 2 Data
    w('## 2. Data, physics layer, dataset and splits\n')
    w(f'Dimitrov, Bull and Farina 2023 (Scientific Data; figshare 22227337, CC BY 4.0): 10 healthy adults (P01-P10) walking overground on '
      f'level ground, on ramps of 5 and 15 deg and on a staircase with raised plates (0.165 m and 0.32 m), three speeds, two force plates '
      f'(1000 Hz), 35 markers (100 Hz), shipped OpenSim Gait2392 inverse kinematics and per-condition scaled models. 806 trials shipped, '
      f'776 kept after the pre-specified exclusions (static trials, missing files, 19 level trials failing the closure rule): level 242 (walking 79, '
      f'side-step 56, sit-stand-walk 60, stand-to-walk 47; every level task is used for training), ramp 5 deg 180, ramp 15 deg 180, '
      f'stairs 174 (PRE_SPEC Data, Amendment D1; counts per task in `dimitrov/notes/G6_conversion.md`). The level trials were captured in one session and the '
      f'ramp and stair trials in another, with different model scaling and plate placement: **the shift tested is condition plus session**. '
      f'Stature is not shipped; the height input is a **proxy** (hip-to-ankle distance of the ramp-5 model / 0.491, one value per subject). '
      f'The mass input is the subject\'s ramp/stair model mass for every trial, level trials included.\n')
    w(f'Physics layer: OpenSim 4.5.2, the shipped per-condition Gait2392 models, kinematics low-pass filtered at 20 Hz (the authors\' cutoff; '
      f'Camargo used 6 Hz). Targets: hip flexion, knee and ankle moments of the right leg from tau = tau0(q, qd, qdd) + B(q) w, with the '
      f'measured right-foot plate wrench w (filtered at 20 Hz), divided by model mass (N m/kg). Closure against the shipped inverse dynamics '
      f'passed for every kept trial (gate K1, `dimitrov/notes/G3_G5_gates.md`). Dataset `dimitrov_data/dataset_final` (created '
      f'{meta["created"]}): 48 input features per frame (angles, velocities and accelerations of 18 coordinates minus 8 pelvis items, mass, '
      f'height proxy), wrench and B in the pelvis-heading frame; identity residual Y - tau0 - B w = {meta["identity_max_abs_diff"]:.2e} N m/kg.\n')
    w(table(['split', 'content', 'usable frames'], [
        ['train', 'level-ground trials of P01, P02, P04, P05, P06, P07, P09, P10', f'{ntrain:,}'],
        ['validation (selection only)', 'level-ground trials of P03 and P08', f'{uf["val"]:,}'],
        ['test_primary', 'ramp trials of all 10 subjects (5 and 15 deg, ascent and descent, three speeds)', f'{uf["test_primary"]:,}'],
        ['test_secondary', 'stair trials of all 10 subjects (ascent and descent)', f'{uf["test_secondary"]:,}']]))
    w('Only `valid` frames enter training, selection or any metric (PRE_SPEC Physics layer): the wrench is trusted (right plate loaded by '
      'more than 20 N with the left foot not on it, or right plate unloaded and the right foot airborne by the markers), the trusted runs '
      'are eroded by 10 frames at each end, the first and last 0.5 s of each trial are removed, and the targets are finite. S12 is the one '
      'exception and uses every frame.\n')
    w('Prior work on this dataset: no PINN or moment-estimation work among the 13 records citing it when PLAN_multi_dataset.md was written '
      '(PLAN section 3.1). The best published moment-estimation accuracy on this dataset, the closed-form headroom against it and whether '
      'arXiv 2506.04577 trains on it were not checked before unblinding (PLAN section 1 items 1 and 7; listed in section 9).\n')

    # 3 Protocol and execution record
    w('## 3. Protocol and execution record\n')
    w(f'Nine arms with the Camargo code (`camargo/scripts/train.py`, `train_sklearn.py`), unchanged except for the `resources` reporting '
      f'entry of Amendment D3, which changes no prediction: ' +
      '; '.join(f'{m} {DESC[m]}' for m in ARMS + ['oracle']) + '. Stage 1: the 83-config Camargo grid at seed 0 (A 8, B 8, C 24, D 8, E 9, '
      'F 8, G 8, H 9, oracle 1), max_epochs 600, patience 30, MLP batch 512 (Amendment D4 item 3). Selection: lowest seed-0 validation '
      'pooled RMSE per arm, on the level-ground validation subjects only; the test splits were never read before the selection was frozen. '
      'Stage 2: seeds 1 and 2 of the selected configurations plus A at B\'s configuration. Gates: K3 = B / best data-only arm (A, E, F, G by '
      'validation RMSE) on the ramps, paired subject bootstrap (1000 resamples, seed 0, frame-weighted), pass if ratio <= 0.90 and the 95 % '
      'CI excludes 1.0; K4 the same for B / A at B\'s configuration; kill criteria of Amendment D4 item 5.\n')
    rows = []
    for jid in ['23402449', '23402897', '23402898', '23402899']:
        j = jobs[jid]
        rows.append([jid, JOB_ROLE[jid], j['n'], f'{to_utc(j["start"])}-{to_utc(j["end"])}', f'{j["gpu_s"]:,}', f(j['gpu_s'] / 3600), ', '.join(sorted(j['states']))])
    w('Timeline (UTC; sacct prints LUMI local time, EET = UTC+2, converted here):\n')
    w(table(['time', 'event'], [
        ['17:53', 'PRE_SPEC written (before conversion, training or any test-condition number)'],
        ['18:44:26 / 18:46:30 / 19:01:52 / 19:24:54', 'Amendments D1 (level count), D2 (arm H description), D3 (resource keys in metrics.json), D4 (review corrections, Opus workflow wf_d35fcb49-597)'],
        [meta['created'][11:19], 'dataset_final rewritten (arrays byte-identical to the 18:56:21Z build; meta text only)'],
        ['19:28:19', 'stage 1 submitted (job 23402449)'],
        [t_blind[11:19], 'blind stage-1 selection on validation data only (`--select-stage1`)'],
        [f'{to_utc(jobs["23402897"]["start"])} / {to_utc(jobs["23402898"]["start"])} / {to_utc(jobs["23402899"]["start"])}', 'stage 2 and the two S4 jobs start on LUMI'],
        [s3['created'][11:19], 'S3 inference latency measured locally (selected configs, one CPU thread)'],
        [t_unblind[11:19], 'unblinding: final evaluation started (`unblind_time.txt`); no selection, training, evaluation or secondary-outcome '
                           'code change after this (only `plots_dim.py` and `make_report_dim.py` were edited later)'],
        [t_final[11:19], 'gates.json / summary.md written (evaluate_dim.py with the frozen selection)'],
        [s['created'][11:19], 'secondary outcomes S1-S15 (secondary_dim.py)']]))
    w('LUMI jobs (from `eval_files/sacct.txt`, array rows; one GCD per task, so GPU-seconds = GCD-seconds):\n')
    w(table(['job', 'role', 'tasks', 'start-end (UTC)', 'GPU-s', 'GCD-h', 'state'], rows))
    w(f'Compute against the Amendment D4 limits: stage 1 {f(gh_stage1)} GCD-h (limit {BUDGET["stage 1"]:.0f}), stages 1+2 '
      f'{f(gh_stage1 + gh_stage2)} (limit {BUDGET["stages 1+2"]:.0f}), S4 {f(gh_s4)} (limit {BUDGET["S4"]:.0f}); total {f(gh_total)} GCD-h. '
      f'The pre-submission estimate of 8.4 GCD-h for stage 1 was about twelve times too high: early stopping ended the selected network '
      f'configurations after a median of {int(s["S1_S2"]["B"]["epochs_median"])} (B) to {int(s["S1_S2"]["G"]["epochs_median"])} (G) epochs '
      f'over the seeds, and over the {len(be_stage1)} stage-1 seed-0 network runs the best epoch had median {med_be1:g} (range '
      f'{be_stage1[0]}-{be_stage1[-1]}, i.e. {be_stage1[0] + 30}-{be_stage1[-1] + 30} epochs run with patience 30). Energy: ConsumedEnergyRaw '
      f'is empty on the array-task rows and filled on the .batch step rows, {e_total:,} J in total (S10).\n')
    w(f'Runs: {g["runs"]["found"]} run directories found, {g["runs"]["finished"]} finished with valid outputs, warnings {g["warnings"]}. '
      f'Early stopping: {g["early_stopping"]["ended_at_max_epochs"]} of {g["early_stopping"]["network_runs"]} network runs ended at the '
      f'600-epoch cap. E, F and H are seed-invariant on this dataset by construction (Amendment D4 item 4); their stage-2 seeds reproduced '
      f'seed 0 to within ' + ', '.join(f'{m} {max(v["max_minus_min_rmse_per_split"].values()):.1e}' for m, v in g['seed_invariance'].items()) + ' N m/kg.\n')

    # 4 Stage-1 selection
    w('## 4. Stage-1 selection (validation data only)\n')
    rows = []
    for m in ARMS + ['oracle']:
        cfg = sel[m]
        r0 = [r for r in runs if r['model'] == m and r['config_id'] == cfg and r['seed'] == '0'][0]
        rows.append([m, DESC[m], f'{g1["grid"][m]["finished"]}/{g1["grid"][m]["expected"]}', cfg, f(float(r0['val_all_pooled']), 4),
                     r0['best_epoch'] if r0['best_epoch'] not in ('', '0', '0.0') else '-',
                     f'{int(float(r0["n_params"])):,}' if r0['n_params'] and int(float(r0['n_params'])) else '-'])
    w(table(['arm', 'description', 'grid runs finished', 'selected config', 'seed-0 validation RMSE (N m/kg)', 'best epoch', 'parameters'], rows))
    w(f'Best data-only arm by validation RMSE: **{best}** (seed-averaged validation RMSE {f(g["best_data_only"]["val_pooled_rmse"][best], 4)}); '
      f'best per-frame data-only arm (A, E, F): {K2["per_frame_model"]}. Kernel-ridge kill criterion (centred validation R2 of E {sel["E"]}, '
      f'three seeds identical): hip {f(r2["hip_flexion_r"])}, knee {f(r2["knee_angle_r"])}, ankle {f(r2["ankle_angle_r"])}; threshold 0.8 on '
      f'knee or ankle; underpowered = {kc["krr_r2"]["underpowered"]}. The same three values were printed in the blind stage-1 summary '
      f'({t_blind}) before any test number was displayed (the stage-1 metrics.json and pred files on LUMI held test values from '
      f'{t_stage1_start}Z on; the blind run loads but does not print them), and the local CPU code test recorded in the Amendment D4 '
      f'preamble (run before the amendment of 19:24:54Z, time not recorded) had already shown them for this config at two decimals '
      f'({", ".join(ct_r2)}). Figure `figures/fig1_stage1_grid.png` (seed-0 grid).\n')

    # 5 Gates
    w('## 5. Pre-specified gates\n')
    w(table(['gate', 'comparison', 'ratio', '95 % CI', 'MDR', 'unweighted ratio', 'rule', 'verdict'], [
        ['K2', f'{best}: ramps / validation RMSE, validation subjects (all subjects {f(K2["ratio_all_subjects"])}, reported, not a gate)',
         f(K2['ratio_val_subjects']), '', '', '', f'>= {K2["threshold"]}', 'pass' if K2['pass'] else 'fail'],
        ['K3 (primary)', f'B / {best}, ramps', f(K3['ratio']), ci(K3['ci95']), f(K3['half_width']), f'{f(K3["ratio_unweighted"])} {ci(K3["ci95_unweighted"])}',
         'ratio <= 0.90 and CI excludes 1.0', K3['verdict']],
        ['K4 (ablation)', 'B / A@B, ramps', f(K4['ratio']), ci(K4['ci95']), f(K4['half_width']), f'{f(K4["ratio_unweighted"])} {ci(K4["ci95_unweighted"])}',
         'same', K4['verdict']],
        ['kill: CI half-width', 'K3, K4', '', '', '', '', '> 0.15 -> inconclusive', f'not fired (K3 {f(K3["half_width"])}, K4 {f(K4["half_width"])})'],
        ['kill: K2', '', '', '', '', '', 'fail -> not a shift test', 'not fired'],
        ['kill: kernel ridge R2', f'E {sel["E"]}, validation', '', '', '', '', 'knee or ankle < 0.8 -> underpowered',
         f'**fired** (knee {f(r2["knee_angle_r"])}, ankle {f(r2["ankle_angle_r"])})']]))
    w(f'MDR = minimum detectable ratio = half-width of the 95 % percentile CI. Unweighted ratio = sqrt(mean over subjects of B\'s MSE / '
      f'mean over subjects of the comparator\'s MSE), each subject weighted equally (the gate statistic weights subjects by frames), with '
      f'its own paired-bootstrap 95 % CI; reported, not a gate. K2 per data-only arm (ramps / validation, validation '
      f'subjects): ' + ', '.join(f'{m} {f(v["ratio_val_subjects"])}' for m, v in K2['per_data_only_model'].items()) + '. '
      f'Per subject on the ramps, B\'s RMSE exceeds {best}\'s for {", ".join(b_higher)} and is lower only for {" and ".join(b_lower)} '
      f'(`eval_files/summary_final.md`, per-subject table). Figure `figures/fig3_gates.png` (K3 and K4 on the ramps are the gates; the '
      f'other rows are the ratios of section 6; the verdicts are read with the underpowered qualifier).\n')

    # 6 RMSE per arm and split, other ratios
    w('## 6. RMSE per arm and split; other ratios\n')
    rows = []
    for m in ARMS + ['A@B', 'oracle']:
        key = m
        rm = sel_models[key]['rmse'] if key in sel_models else None
        if rm is None:
            rm = {sp: {'all': s['rmse'][m][sp]} for sp in SPL} if m in s['rmse'] else None
        per = sel_models[key]['rmse_per_seed'] if key in sel_models else s['S7'].get(m, {}).get('per_seed_rmse')
        rows.append([m, DESC[m]] + [f(rm[sp]['all'], 4) for sp in SPL] + [f(rm[sp]['stance'], 4) if 'stance' in rm[sp] else '-' for sp in ('test_primary', 'test_secondary')]
                    + [', '.join(f'{v:.4f}' for v in per['test_primary']) if per else '-'])
    assert 'A@B' in sel_models and 'stance' in sel_models['A@B']['rmse']['test_primary']
    w(f'Seed-averaged pooled RMSE in N m/kg (sqrt of the mean over the three seeds of the per-seed MSE; "validation", "ramps", "stairs" = all '
      f'usable frames of the split; "stance" columns = usable stance frames only, {s["S9"]["test_primary"]["n_stance_frames"]:,} ramp and '
      f'{s["S9"]["test_secondary"]["n_stance_frames"]:,} stair frames):\n')
    w(table(['arm', 'description', 'validation', 'ramps', 'stairs', 'ramps stance', 'stairs stance', 'ramps per seed'], rows))
    w(f'Ratios with the paired subject bootstrap (reported alongside the gates, not gates; the B / {best} and B / A@B ramp cells repeat K3 '
      f'and K4 of section 5):\n')
    rows = []
    for m in ['A', 'C', 'D', 'E', 'F', 'H']:
        p, q = oth[f'{m}_vs_G_test_primary'], oth[f'{m}_vs_G_test_secondary']
        rows.append([f'{m} / {best}', rci(p), p['verdict'], rci(q), q['verdict']])
    rows.append([f'B / {best}', rci(K3), K3['verdict'], rci(sec['K3_test_secondary']), sec['K3_test_secondary']['verdict']])
    rows.append(['B / A (A\'s own config)', rci(sec['K3_per_frame_comparator']), sec['K3_per_frame_comparator']['verdict'],
                 rci(sec['K3_per_frame_comparator_test_secondary']), sec['K3_per_frame_comparator_test_secondary']['verdict']])
    rows.append(['B / A@B', rci(K4), K4['verdict'], rci(sec['K4_test_secondary']), sec['K4_test_secondary']['verdict']])
    w(table(['ratio', 'ramps', 'reading', 'stairs', 'reading'], rows))
    w('Per joint (seed-averaged RMSE, N m/kg; hip / knee / ankle / pooled):\n')
    rows = []
    for sp in ('val', 'test_primary', 'test_secondary'):
        for m in ('B', 'G', 'D', 'A@B'):
            rows.append([SPL[sp], m] + [f(v, 4) for v in per_joint(m, sp)])
    w(table(['split', 'arm', 'hip', 'knee', 'ankle', 'pooled'], rows))
    JN = ('hip', 'knee', 'ankle')
    pj = {(m, sp): per_joint(m, sp) for m in ARMS + ['A@B'] for sp in SPL}

    def joint_text(sp):
        big = {m: JN[pj[(m, sp)][:3].index(max(pj[(m, sp)][:3]))] for m in ARMS + ['A@B']}
        mode = max(JN, key=lambda j: sum(v == j for v in big.values()))
        exc = [(m, j) for m, j in big.items() if j != mode]
        txt = f'on the {SPS[sp]} split the {mode} carries the largest error of every arm'
        if exc:
            txt += ' except ' + ' and '.join(f'{m} ({j} {f(pj[(m, sp)][JN.index(j)], 4)})' for m, j in exc)
        return txt
    b_excess = [JN[i] for i in range(3) if pj[('B', 'test_primary')][i] > pj[(best, 'test_primary')][i]]
    w(f'B\'s excess over {best} on the ramps is in {"every joint" if len(b_excess) == 3 else "the " + " and ".join(b_excess)}. Largest joint '
      f'error per arm (A-H and A@B, from `runs_final.csv`): {joint_text("test_primary")}; {joint_text("test_secondary")}; {joint_text("val")}. '
      f'Figure `figures/fig2_rmse_arms.png`.\n')

    # 7 Secondary outcomes
    w('## 7. Secondary outcomes (PLAN_multi_dataset.md S1-S15)\n')
    S = s['S1_S2']
    rows = []
    for m in ARMS + ['A@B']:
        d = S[m]
        be = [p['best_epoch'] for p in d['per_seed'] if p.get('best_epoch') is not None]
        dev = {p.get('device_name') for p in d['per_seed']}
        rows.append([m, d['config_id'], f'{d["train_seconds_median"]:.1f}', f'{d["train_seconds_range"][0]:.1f}-{d["train_seconds_range"][1]:.1f}',
                     f'{int(d["epochs_median"])}' if d['epochs_median'] is not None else '-', f'{min(be)}-{max(be)}' if be else '-',
                     f'{d["n_params"]:,}', f'{d["peak_device_memory_bytes_max"] / 2**20:.0f}' if d['peak_device_memory_bytes_max'] else 'CPU only',
                     f'{d["peak_rss_kb_max"] / 2**10:.0f}', ', '.join(sorted(x or 'CPU' for x in dev))])
    w(f'**S1, S2: training cost and size** (one run per GCD, `NPAR=1`; medians over the three seeds; MLP arms at batch 512, 32 optimiser '
      f'steps per epoch on {ntrain:,} training rows; {best} on steps of 16 tiles of 64 frames; E and H fit on the GCD (torch backend; '
      f'device {"/".join(dev_arm["E"]) if dev_arm["E"] == dev_arm["H"] else dev_arm}), F on the task\'s 7 CPU cores; memory in MiB):\n')
    w(table(['arm', 'config', 'train s (median)', 'range', 'epochs run (median)', 'best epoch (range)', 'parameters', 'peak device MiB', 'peak RSS MiB', 'device'], rows))
    tr = S['B']['train_ratio_vs_comparator']
    w(f'B trains in {f(tr["ratio"], 2)} of {best}\'s time (median ratio; over-seeds bootstrap {ci(tr["ci95_over_seeds"], 2)}). The network runs '
      f'stopped by patience after best epochs between {min(p["best_epoch"] for m in ["A","B","C","D","G","A@B"] for p in S[m]["per_seed"])} and '
      f'{max(p["best_epoch"] for m in ["A","B","C","D","G","A@B"] for p in S[m]["per_seed"])}, i.e. {min(er_sel)} to {max(er_sel)} epochs run: '
      f'for the MLP arms ({ntrain:,} training rows, batch 512, 32 optimiser steps per epoch) the validation RMSE stopped improving after '
      f'{32 * min(p["best_epoch"] for m in ["A","B","C","D","A@B"] for p in S[m]["per_seed"])} to '
      f'{32 * max(p["best_epoch"] for m in ["A","B","C","D","A@B"] for p in S[m]["per_seed"]):,} steps ({best}: steps of 16 tiles of 64 '
      f'frames, best epochs {", ".join(str(p["best_epoch"]) for p in S[best]["per_seed"])}). Parameters: network '
      f'weights for A, B, C, D, G and A@B; kernel coefficients (fitted training rows x outputs: 3 joint moments for E, 6 wrench components '
      f'for H) for E and H; number of leaves over the three per-joint estimators for F (`train_sklearn.py`). Figure `figures/fig7_cost_vs_error.png`.\n')
    rows = []
    for m in ARMS:
        d = s['S3']['models'][m]
        gL = s['S3']['models'][best]
        rows.append([m, d['method'], f'{d["n_params"]:,}' if d['n_params'] else '-', f'{d["batch1_median_us"]:.0f}', f'{d["batch1024_per_frame_us"]:.2f}', f'{d["batch1024_frames_per_s"]:,.0f}',
                     f'{d["ratio_batch1_vs_comparator"]:.2f}', f'{d["ratio_batch1024_vs_comparator"]:.2f}'])
        assert abs(d['ratio_batch1_vs_comparator'] - d['batch1_median_us'] / gL['batch1_median_us']) < 1e-6 and \
            abs(d['ratio_batch1024_vs_comparator'] - d['batch1024_per_frame_us'] / gL['batch1024_per_frame_us']) < 1e-6, m
    env = s3['environment']
    rf = s3['models'][best]['batches']['1']['input_shape'][2]
    w(f'**S3: inference latency** (local, {env["cpu"]}, torch {env["torch"]}, one thread, {s3["n_warm"]} warm-up + {s3["n_timed"]} timed calls, '
      f'validation rows; measured {s3["created"]}):\n')
    w(table(['arm', 'model loaded from', 'parameters', 'batch 1 median (us)', 'batch 1024 per frame (us)', 'batch 1024 frames/s',
             f'ratio to {best}, batch 1', f'ratio to {best}, batch 1024'], rows))
    dA = s3['models']['A']['hparams']['depth']; dB = s3['models']['B']['hparams']['depth']
    w(f'The network arms use the fetched weights. E, F and H were refitted locally for this measurement, as `s3_latency_dim.py` specifies: '
      f'kernel ridge with the selected hyper-parameters and seed on the training split (numpy backend, same subsample rule as on LUMI); '
      f'gradient boosting per joint with the selected hyper-parameters, seed and the fetched run\'s best iteration. '
      f'B\'s batch-1 latency is {s["S3"]["models"]["B"]["batch1_median_us"] / s["S3"]["models"]["A"]["batch1_median_us"]:.1f} times A\'s: '
      f'B\'s selected network is deeper ({dB} hidden layers against {dA}) and its call includes the physics-layer product tau0 + B w; the two '
      f'contributions were not separated (A@B was not timed). {best}\'s batch-1 latency is '
      f'{s["S3"]["models"]["G"]["batch1_median_us"] / s["S3"]["models"]["B"]["batch1_median_us"]:.1f} times B\'s; {best} was timed on its '
      f'{rf}-frame receptive field (input 1 x {s3["models"][best]["in_dim"]} x {rf}; the nominal window is 201 frames), and the sources of '
      f'the difference were not separated. GPU throughput (PLAN S3, second number) was not measured.\n')
    S4 = s['S4']['sizes']
    sizes = ['1', '2', '4', '8']
    rows = []
    for sp in ('val', 'test_primary', 'test_secondary'):
        for m in ('B', 'G', 'A', 'D'):
            pm = S4[sp]['per_model'][m]
            rows.append([SPL[sp], m] + [f'{f(pm[n]["rmse"], 3)} {ci(pm[n]["ci95"], 3)}' if n in pm else '-' for n in sizes])
    w('**S4: learning curve** (selected configs retrained on 1, 2 and 4 training subjects, 3 seeded draws each; 8 = the stage-1/2 run set; '
      'pooled RMSE of the draw-averaged MSE with a subject-bootstrap CI, N m/kg):\n')
    w(table(['split', 'arm', '1 subject', '2 subjects', '4 subjects', '8 subjects (full)'], rows))
    rows = []
    for sp in ('val', 'test_primary', 'test_secondary'):
        bc = S4[sp]['B_vs_comparator']
        rows.append([SPL[sp]] + [rci(bc[n]) for n in sizes])
    w(f'B / {best} at equal training-set size (paired subject bootstrap):\n')
    w(table(['split', '1 subject', '2 subjects', '4 subjects', '8 subjects'], rows))
    def s4_read(d):
        lo, hi = d['ci95']
        return 'B lower' if hi < 1 else 'B higher' if lo > 1 else 'no detectable difference'

    def s4_line(sp):
        bc = S4[sp]['B_vs_comparator']
        return '; '.join(f'{n} subject{"s" if n != "1" else ""} {rci(bc[n])} ({s4_read(bc[n])})' for n in sizes)

    def s4_small(sp):
        sm = S4[sp]['smallest_size_whose_ci_reaches_comparator_full_rmse']
        groups = {}
        for m, v in sm.items():
            groups.setdefault('never' if v is None else str(v), []).append(m)
        order = sorted(groups, key=lambda k: (k == 'never', int(k) if k != 'never' else 0))
        return f'{best} full-data RMSE {f(S4[sp]["comparator_full_data_rmse"], 4)}: ' + '; '.join(f'{", ".join(groups[k])} {k}' for k in order)
    w(f'B / {best} by training-set size (reading from the CI): validation {s4_line("val")}. Ramps {s4_line("test_primary")}. Stairs '
      f'{s4_line("test_secondary")}. Smallest training-set size (subjects) whose CI reaches {best}\'s full-data RMSE of the same split: '
      f'validation ({s4_small("val")}); ramps ({s4_small("test_primary")}); stairs ({s4_small("test_secondary")}); "never" = not within '
      f'the sizes run. The validation CIs rest on two subjects (P03, P08) and are read with that caveat. Figure `figures/fig4_learning_curve.png`.\n')
    w('**S5 (adaptation), S6 (physical-consistency residual), S11 (wall time)**: S5 deferred (no adaptation protocol pre-specified); S6 not '
      'measured on this dataset (the pelvis force-balance row needs both feet\'s wrenches, which the two plates give for a minority of '
      f'frames; PRE_SPEC Secondary outcomes); S11: brief 2026-11-01 (time of day not recorded), PRE_SPEC 17:53Z, unblinding '
      f'{t_unblind[11:19]}Z, this report {now} ({h_since} h {m_since:02d} min after PRE_SPEC); four amendments before the first run; '
      f'pre-run script review wf_d35fcb49-597 (54 agents, 18 findings confirmed, 28 refuted); independent-check findings on the report: '
      f'see the header line.\n')
    rows = []
    for m in ARMS + ['A@B']:
        d = s['S7'][m]
        cov = d['coverage90']
        rows.append([m] + [f(d['seed_sd'][sp], 4) if d['seed_sd'][sp] is not None and d['seed_sd'][sp] > 1e-9 else '0 (seed-invariant)' if d['seed_sd'][sp] is not None else '-' for sp in SPL]
                    + [f'{cov[sp]["pooled"]:.2f}' if cov and cov.get(sp) and m not in ('E', 'F', 'H') else '-' for sp in SPL])
    def pop_sd(v):
        mu = sum(v) / len(v)
        return math.sqrt(sum((x - mu) ** 2 for x in v) / len(v))
    psB = s['S7']['B']['per_seed_rmse']['test_primary']; psG = s['S7'][best]['per_seed_rmse']['test_primary']
    assert abs(math.sqrt(sum((x - sum(psB) / 3) ** 2 for x in psB) / 2) - s['S7']['B']['seed_sd']['test_primary']) < 1e-6, 'seed_sd is the n-1 SD'
    sd = {m: s['S7'][m]['seed_sd']['test_primary'] for m in NETS + ['A@B']}
    gap = K3['rmse_model'] - K3['rmse_comparator']
    covs = [s['S7'][m]['coverage90'][sp]['pooled'] for m in NETS + ['A@B'] for sp in SPL]
    n_b_above = sum(b > x for b, x in zip(psB, psG))
    w(f'**S7: seed sensitivity** (sample SD, n - 1, over the three seeds of the pooled RMSE, N m/kg; `summary_final.md` prints the population '
      f'SD of the same values, e.g. B ramps {f(pop_sd(psB), 4)}, {best} {f(pop_sd(psG), 4)}; "coverage" = share of frame-joint values (pooled '
      f'over the three joints) whose target lies within 1.645 seed-SDs of the three-seed mean prediction, so a 90 % band if the seed spread '
      f'were the only error):\n')
    w(table(['arm', 'SD validation', 'SD ramps', 'SD stairs', 'coverage validation', 'coverage ramps', 'coverage stairs'], rows))
    w(f'Seed SDs on the ramps (B {f(sd["B"], 4)}, {best} {f(sd[best], 4)}; smallest {min(sd, key=sd.get)} {f(min(sd.values()), 4)}, largest '
      f'{max(sd, key=sd.get)} {f(max(sd.values()), 4)} N m/kg) are {sd["B"] / gap:.2f} and {sd[best] / gap:.2f} of the B-{best} gap '
      f'({f(gap, 4)} N m/kg); B\'s ramp RMSE is above {best}\'s on {n_b_above} of the three seeds. Coverage is {min(covs):.2f} to '
      f'{max(covs):.2f} against the nominal 0.90: the three-seed band contains the target in only that share of the frame-joint values, so '
      f'seed-to-seed variation does not account for most of the frame errors.\n')
    rows = [[m, f(s['S8'][m]['ratio_test_primary_all_over_val'], 2), f(s['S8'][m]['ratio_test_primary_val_subjects'], 2),
             f(s['S8'][m]['ratio_test_secondary_all_over_val'], 2)] for m in ARMS + ['A@B']]
    def s8_ext(key):
        vals = {m: s['S8'][m][key] for m in NETS + ['A@B']}
        mx, mn = max(vals.values()), min(vals.values())
        hi = [m for m in vals if f'{vals[m]:.2f}' == f'{mx:.2f}']
        lo = [m for m in vals if f'{vals[m]:.2f}' == f'{mn:.2f}']
        return (f'{" and ".join(hi)} degrade{"s" if len(hi) == 1 else ""} most ({mx:.2f}) and '
                f'{" and ".join(lo)} least ({mn:.2f})')
    w('**S8: test / validation RMSE ratio per arm** (how much each arm degrades under the shift, which is condition plus session: the test '
      'trials come from a different capture session with different model scaling and plate placement; no CI, because the validation '
      'denominator has two subjects, `secondary.json` S8 note, while PLAN asks for a CI):\n')
    w(table(['arm', 'ramps / validation (all subjects)', 'ramps / validation (validation subjects)', 'stairs / validation (all)'], rows))
    w(f'Among the network arms ({", ".join(NETS + ["A@B"])}): on the ramps, all subjects, {s8_ext("ratio_test_primary_all_over_val")}; on the '
      f'validation subjects\' ramp frames {s8_ext("ratio_test_primary_val_subjects")}; on the stairs {s8_ext("ratio_test_secondary_all_over_val")}.\n')
    rows = []
    for sp in ('val', 'test_primary', 'test_secondary'):
        d = s['S9'][sp]
        for i, c in enumerate(d['components']):
            rows.append([SPL[sp] if i == 0 else '', c, f(d['rmse_bw'][i], 3), f(d['rmse_bw_stance'][i], 3), f(d['rmse_bw_constant_reference'][i], 3),
                         'B worse' if d['rmse_bw'][i] > d['rmse_bw_constant_reference'][i] else 'B better'])
    w(f'**S9: B\'s predicted right-foot wrench against the measured plate wrench** (RMSE in body-weight units: forces in BW, moments in BW m; '
      f'pelvis-heading frame; {s["S9"]["test_primary"]["n_frames"]:,} usable ramp frames, {s["S9"]["test_secondary"]["n_frames"]:,} stair frames; '
      f'reference = the constant training-mean wrench):\n')
    w(table(['split', 'component', 'B all frames', 'B stance', 'constant reference', 'reading'], rows))
    def s9_counts(sp):
        d = s['S9'][sp]
        better = [c for c, x, y in zip(d['components'], d['rmse_bw'], d['rmse_bw_constant_reference']) if x <= y]
        return f'{len(d["components"]) - len(better)} of {len(d["components"])} components on the {SPS[sp]}' + \
            (f' ({", ".join(better)} better)' if better else '')
    w(f'B\'s predicted wrench has a larger RMSE than the constant training-mean wrench for {s9_counts("test_primary")}, '
      f'{s9_counts("test_secondary")} and {s9_counts("val")}. Hypothesis, not tested here: the network fits a wrench whose image through '
      f'the physics layer matches the level-ground moments without matching the plate wrench. This table is in body-weight units; the SI '
      f'values (Amendment D4 item 6) are in `secondary.json` S9 per seed (`rmse_SI`). Figure `figures/fig5_wrench_s9.png`.\n')
    rows = []
    for sp in ('val', 'test_primary', 'test_secondary'):
        for ev in ('heel_strike', 'toe_off'):
            d = s['S12'][sp][ev]
            rows.append([SPL[sp], ev.replace('_', '-'), d['measured'], d['n'], f'{d["detection_rate"]:.2f}', f'{d["median_signed_ms"]:.0f}', f'{d["median_abs_ms"]:.0f}', f'{d["p90_abs_ms"]:.0f}', d['missed'], d['spurious']])
    w('**S12: contact timing from B\'s predicted vertical force** (every frame of every trial; predicted contact = Fy > 20 N for >= 0.25 s with a '
      'peak > 50 N; events paired one to one within 500 ms; counts summed over the three seeds, detection rate = paired / (3 x measured)):\n')
    w(table(['split', 'event', 'measured events', 'paired (3 seeds)', 'detection rate', 'median signed error (ms)', 'median |error| (ms)', 'p90 |error| (ms)', 'missed', 'spurious'], rows))
    dr = {sp: tuple(s['S12'][sp][ev]['detection_rate'] for ev in ('heel_strike', 'toe_off')) for sp in SPL}
    rmB = sel_models['B']['rmse']
    w(f'Timing degrades from level ground (detection {dr["val"][0]:.2f}/{dr["val"][1]:.2f}, heel-strike/toe-off) to the ramps '
      f'({dr["test_primary"][0]:.2f}/{dr["test_primary"][1]:.2f}) and further on the stairs ({dr["test_secondary"][0]:.2f}/{dr["test_secondary"][1]:.2f}), '
      f'whereas B\'s moment RMSE is higher on the ramps ({f(rmB["test_primary"]["all"], 4)}) than on the stairs ({f(rmB["test_secondary"]["all"], 4)} N m/kg); '
      f'on the stairs {100 - 100 * dr["test_secondary"][0]:.0f} % of the measured heel strikes and {100 - 100 * dr["test_secondary"][1]:.0f} % of the '
      f'toe-offs have no predicted counterpart. Figure `figures/fig6_timing_s12.png`.\n')
    rows = []
    for sp in ('val', 'test_primary', 'test_secondary'):
        d = s['S13'][sp]
        bc = d['B_vs_comparator']
        rows.append([SPL[sp]] + [f'{f(d[m]["rmse_W_per_kg"], 3)} {ci(d[m]["ci95"], 3)}' for m in ('B', 'G', 'A', 'D', 'A@B')] + [rci(bc)])
    w(f'**S13: joint power** (P = predicted moment x inverse-kinematics angular velocity; RMSE in W/kg pooled over the three joints; per-arm '
      f'CI = unpaired subject bootstrap, B / {best} = paired subject bootstrap; the measured power uses the physics-layer target moments, '
      f'i.e. the measured plate wrench through the shipped per-condition model, not the shipped inverse-dynamics curves named in PRE_SPEC '
      f'Data; on valid frames the two differ by a median of {min(agree_med):.4f}-{max(agree_med):.4f} N m/kg per joint and condition, at '
      f'most {max(agree_max):.3f}, `notes/G6_conversion.md`):\n')
    w(table(['split', 'B', 'G', 'A', 'D', 'A@B', f'B / {best}'], rows))
    w('C, E, F and H in `eval_files/secondary.md` S13. Figure `figures/fig9_power_s13.png`.\n')
    rows = []
    for sp in ('test_primary', 'test_secondary'):
        for m in ('B', 'G', 'D', 'A@B'):
            for pjr in s['S14'][sp][m]['per_joint']:
                rows.append([SPL[sp], m, pjr['joint'].replace('_r', '').replace('_', ' '), f(pjr['measured_peak_median'], 3), f(pjr['magnitude_median_signed'], 3),
                             f(pjr['magnitude_median_abs_Nm_per_kg'], 3), f(pjr['magnitude_p90_abs'], 3), f'{pjr["timing_median_abs_ms"]:.0f}', f'{pjr["timing_p90_abs_ms"]:.0f}'])
    w(f'**S14: peak sagittal moment per stance** ({s["S14"]["test_primary"]["n_stances"]} ramp and {s["S14"]["test_secondary"]["n_stances"]} stair '
      f'stance runs of >= {s["S14"]["val"]["min_frames"]} usable frames, a minimum set in `secondary_dim.py` (`MIN_STANCE_FRAMES`), not in '
      f'PRE_SPEC; "measured" = the physics-layer target moment (as in S13), measured peak = frame of max |tau|, predicted peak = extremum of the '
      f'predicted trace with the measured sign; magnitude error = |pred| - |meas| in N m/kg; timing error in ms; pooled over seeds; the other '
      f'arms and the validation split ({s["S14"]["val"]["n_stances"]} stances) are in `eval_files/secondary.md` S14):\n')
    w(table(['split', 'arm', 'joint', 'measured peak (median)', 'magnitude error (median signed)', 'median |magnitude error|', 'p90', 'median |timing error| (ms)', 'p90 (ms)'], rows))
    rows = []
    for sp in ('test_primary', 'test_secondary'):
        for cell, d in s['S15'][sp].items():
            if sp == 'test_secondary' and cell in ('ascent', 'descent'):
                twin = s['S15'][sp]['stair ' + cell]
                assert twin['ratio'] == d['ratio'] and twin['n_frames'] == d['n_frames'], cell
                continue
            rows.append([SPL[sp], cell, f'{d["n_frames"]:,}', d['n_subjects'], rci(d), 'B worse' if d['ci95'][0] > 1 else 'B better' if d['ci95'][1] < 1 else 'no detectable difference'])
    w(f'**S15 (exploratory): B / {best} per condition cell** (paired subject bootstrap; on the stairs the direction cells are the same frames '
      f'as the stair ascent/descent cells and are listed once):\n')
    w(table(['split', 'cell', 'frames', 'subjects', f'B / {best}', 'reading'], rows))

    def s15_ext(sp):
        cells = {c: d for c, d in s['S15'][sp].items() if not (sp == 'test_secondary' and c in ('ascent', 'descent'))}
        hi = max(cells, key=lambda c: cells[c]['ratio']); wide = max(cells, key=lambda c: cells[c]['ci95'][1] - cells[c]['ci95'][0])
        small = min(cells, key=lambda c: cells[c]['n_frames'])
        return (f'{SPS[sp]}: highest ratio in the "{hi}" cell ({rci(cells[hi])}); widest interval in the "{wide}" cell ({rci(cells[wide])}, '
                f'{cells[wide]["n_frames"]:,} frames); fewest frames in the "{small}" cell ({cells[small]["n_frames"]:,} frames, {rci(cells[small])})')
    w(f'{s15_ext("test_primary")}. {s15_ext("test_secondary")}. Figure `figures/fig8_per_condition.png`.\n')
    w(f'**S10: energy** (`eval_files/sacct.txt`): ConsumedEnergyRaw is empty on the {n_array} array-task rows and filled on the {n_array} .batch '
      f'step rows: ' + ', '.join(f'job {k} {v:,} J' for k, v in e_J.items()) + f'; total {e_total:,} J = {e_total / 3.6e6:.3f} kWh for '
      f'{el_total:,} s of elapsed GPU time over the array rows (the .batch rows repeat the same times; {n_rows} rows in all). The implied mean '
      f'power per task is {min(pw):,.0f}-{max(pw):,.0f} W, more than one MI250X package (two GCDs, about 500 W) draws, so the counters are '
      f'probably node-level (hypothesis; sacct does not state their scope). `secondary.json` S10 read the array rows only and reports no '
      f'energy; this paragraph supersedes it.\n')

    # 8 Limitations
    w('## 8. Limitations\n')
    w(f'- **Underpowered by the pre-specified criterion.** With {ntrain:,} usable level-ground training frames from 8 subjects, the kernel '
      f'ridge explains only {f(r2["knee_angle_r"], 2)} of the knee-moment variance in distribution. Every network arm reached its best '
      f'validation RMSE within {min(be_sel)} to {max(be_sel)} epochs for the selected runs ({be_all[0]} to {be_all[-1]} over all {len(be_all)} '
      f'network runs) and stopped by patience after {min(er_sel)} to {max(er_sel)} epochs. The negative result is a result about this data '
      f'volume and this shift, not about the method in general.')
    w('- **Two validation subjects** (P03, P08) for selection and K2; the selected configurations are the best of a small grid at one seed.')
    w(f'- **Session confound**: level-ground (training) and ramp/stair (test) trials come from different sessions with different model '
      f'scaling (the level-session model is lighter for every subject, mass ratio {min(mass_ratio):.3f}-{max(mass_ratio):.3f}) and plate '
      f'placement. All targets are divided by the ramp/stair model mass, so the level-ground training targets are the level model\'s '
      f'moments over the ramp/stair mass. The shift tested is condition plus session for every arm; for B, C, D and H the session also '
      f'changes tau0 and B, which come from that session\'s scaled model (level model in training, ramp/stair model at test), so the '
      f'confound may act differently on the physics arms than on the data-only arms.')
    w('- **Height proxy** from the model geometry, not measured stature; one model mass per subject for all trials.')
    w(f'- **The physics layer with a learned wrench is only as good as the wrench** (S9): B\'s predicted wrench has a larger RMSE than a '
      f'constant wrench for {s9_counts("test_primary")} and {s9_counts("test_secondary")}. The oracle (measured wrench) is exact by '
      f'construction, because the targets are defined through the same layer, so it does not test whether the layer makes learning harder.')
    w('- **Ten subjects** give bootstrap half-widths of 0.04-0.06 on the gate ratios; ratios within that band of 1.0 are not detectable.')
    ps = {m: sel_models[m]['rmse_per_seed'] for m in ['A', 'B', 'E', 'F', 'G', 'A@B']}
    n_bg = sum(b > x for b, x in zip(ps['B']['test_primary'], ps[best]['test_primary']))
    n_bab = sum(b > x for b, x in zip(ps['B']['test_primary'], ps['A@B']['test_primary']))
    n_gbest = sum(all(ps[best]['val'][i] < ps[m]['val'][i] for m in g['best_data_only']['pool'] if m != best) for i in range(3))
    w(f'- Stage-1 selection used seed 0 only. On {n_gbest} of the three seeds {best} remains the best data-only arm on validation, and B\'s '
      f'ramp RMSE is above {best}\'s on {n_bg} of 3 seeds and above A@B\'s on {n_bab} of 3 (section 6, per-seed column); the full arm '
      f'ranking changes across seeds. The selected B and {best} configurations have seed SDs of {f(sd["B"], 3)} and {f(sd[best], 3)} N m/kg '
      f'on the ramps.\n')

    # 9 Deviations
    w('## 9. Deviations from PRE_SPEC\n')
    w('- None in the protocol: splits, grid, selection rule, gates, bootstrap and kill criteria are those of PRE_SPEC and Amendments D1-D4, '
      'all dated before the first LUMI run; no selection, training, evaluation or secondary-outcome code change after unblinding (only the '
      'plotting and report scripts were edited after it).')
    w('- Pre-declared (PRE_SPEC Data): deviation from PLAN G5 (second half). The shipped per-condition scaled Gait2392 models and the '
      'shipped IK are used, with no single re-scaled model per subject; this is part of the session confound.')
    w('- Pre-declared and kept: conversion, dataset build, evaluation, S3 and figures ran locally (LUMI CPU allocation exhausted); all '
      'training of the reported runs ran on LUMI. Local training outside the reported runs: the pre-submission CPU code tests (Amendment D4 '
      'preamble) and the S3 refits of E, F and H for the latency measurement.')
    w(f'- Amendment D4 item 1 says F and the kernel ridges use the task\'s 7 CPU cores; in the runs E and H fitted on the GCD (device '
      f'{", ".join(sorted(set(dev_arm["E"] + dev_arm["H"])))} in `runs_final.csv`) and only F on the CPU ({", ".join(dev_arm["F"])}).')
    w(f'- The stage-1 compute estimate (8.4 GCD-h) was far above the actual {f(gh_stage1, 2)} GCD-h; no limit was approached.')
    w('- S10 energy is taken from the .batch step rows of sacct.txt (the array rows are empty, which is why `secondary.json` S10 reports '
      'none); whether the counters are per GCD or per node is not stated by sacct.')
    w('- S9 is reported here in body-weight units only; Amendment D4 item 6 asks for BW and SI, and the SI values are in `secondary.json` '
      'S9 per seed.')
    w('- S13 and S14 use the physics-layer target moments as the measured reference instead of the shipped inverse-dynamics curves named in '
      f'PRE_SPEC Data (median difference {min(agree_med):.4f}-{max(agree_med):.4f} N m/kg, maximum {max(agree_max):.3f}, G6); S14 keeps '
      f'stance runs of at least {s["S14"]["val"]["min_frames"]} usable frames, a threshold not in PRE_SPEC; S8 has no CI (PLAN asks for one) '
      'because the validation denominator has two subjects.')
    w('- Unmet PLAN protocol items (PLAN section 1, items 1 and 7): the best published result on this dataset and whether a PINN exists on it '
      'were not recorded before the test evaluation (PLAN section 3.1 notes no PINN or moment-estimation work among the 13 citing records); '
      'the closed-form headroom against a published result was not computed; whether arXiv 2506.04577 trains on this dataset was not checked.')
    w('- S5 deferred and S6 not measured, as PRE_SPEC states.\n')

    # 10 Files
    w('## 10. Files in this folder\n')
    w(table(['file', 'content'], [
        ['REPORT_dimitrov.md', 'this report (generated by `dimitrov/scripts/make_report_dim.py`)'],
        ['eval_files/gates_final.json, summary_final.md, runs_final.csv', f'final evaluation ({t_final}): gates, per-run RMSE, per-joint and per-subject tables'],
        ['eval_files/gates_stage1_blind.json, selection_stage1_blind.json, summary_stage1_blind.md', f'blind stage-1 selection ({t_blind}), validation numbers only'],
        ['eval_files/secondary.json, secondary.md', f'secondary outcomes S1-S15 ({s["created"]})'],
        ['eval_files/s3_latency.json', f'S3 latency measurement ({s3["created"]})'],
        ['eval_files/sacct.txt', 'LUMI accounting of the four jobs (local time EET)'],
        ['eval_files/unblind_time.txt', f'unblinding stamp {t_unblind} (the file was written at copy time, {mt_unblind}; there is no original '
                                        f'in dimitrov_data/eval; the stamp is consistent with dimitrov_data/eval/final/gates.json written {t_final})'],
        ['eval_files/dataset_meta.json', 'meta.json of dimitrov_data/dataset_final'],
        ['figures/*.png, figures/figures.json', 'nine figures (`dimitrov/scripts/plots_dim.py`) and their captions']]))
    w('Figures:\n')
    for k, v in figs.items():
        w(f'- `figures/{k}`: {v}')
    w('')
    Path(a.out).write_text('\n'.join(L))
    print('wrote', a.out, len('\n'.join(L).split()), 'words')


if __name__ == '__main__':
    main()
