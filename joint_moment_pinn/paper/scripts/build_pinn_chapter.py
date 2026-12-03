#!/usr/bin/env python3
"""Write paper/pinn_chapter/PINN_experiments.tex (a short chapter on the PINN experiments) and
paper/pinn_chapter/PINN_methodology.tex (a methodology section; training settings asserted against the stored run
configurations). Revision of 2026-11-06 after the professor's review and the statistics audit
(exp_revision/audit/AUDIT_REPORT.md); the version before it is in paper/scripts/v1_before_revision/.

Every number in the text is filled in from files written by our evaluation, audit and figure scripts from the raw
result files (json.load only; nothing is typed by hand; overlapping sources are asserted to agree):
  paper/figure_macros.tex, paper/line_macros.tex               (macro values of the full chapter)
  camargo_data/eval/final/gates.json                           (first Camargo experiment, all conditions in training)
  camargo_data/eval_a7/final/gates.json                        (Camargo level ground -> ramps/stairs, K3, K4, secondary)
  camargo_data/eval_a10/final/ratios.json                      (Camargo force balance at inference, P1 W6/B and P2 K/B)
  dimitrov/results/eval_files/gates_final.json                 (Dimitrov K3, K4, secondary, kill criterion)
  paper/figures/figure_numbers.json                            (the plotted ratio cells)
  exp_lowdata/results/eval_files/lowdata.json                  (training-size sweep, per-draw cells, never-trained subset)
  exp_transfer/results/eval_files/transfer.json                (cross-laboratory transfer)
  exp_revision/tables/tables.json                              (absolute and per-joint RMSE, Table tab:pinn_abs_rmse)
  exp_revision/audit/methods_review/{a7,dim}_stats.json        (seed-and-subject CIs of the main contrasts, per joint)
  exp_revision/seed_ci/seed_subject_ci.json                    (seed-and-subject CIs of the other table rows)
  exp_revision/failure/results/*.json                          (stair failure analysis, Amendment A13)
  run config.json / metrics.json and dataset meta.json         (design constants, receptive field, training frames)
Placeholders @name{} are replaced by the value of that name; the build fails if any placeholder is left.
Usage:   python3 -I -B paper/scripts/build_pinn_chapter.py      (run exp_revision/seed_ci/seed_subject_ci.py and
         paper/scripts/pinn_chapter_figures.py first)
Figures used: fig_pinn_matched.pdf (main file); fig_pinn_ratio_pair.pdf, fig_pinn_inputs_transfer.pdf,
fig_pinn_stance_stairs.pdf, fig_train_curves.pdf (appendix).
v3 (2026-11-09): the matched experiment (exp_revision/matched, unblinded 2026-11-09) is the chapter's central answer. Its
numbers are read from exp_revision/matched/results/eval_files/{eval_matched.json, register.csv, ledger.json,
unblind_record.json, prespec_sha256.txt, first_test_read_utc.txt}, exp_revision/matched/plan_final/plan_final.json and
the fold children's seg_table.npz, and asserted against each other and against figures/fig_pinn_matched.json.
The v2 scripts are kept in paper/pinn_chapter/v2_before_matched/scripts/.
v3 check fixes (2026-11-09): also reads eval_matched.json costs/robust/exploratory/wrench.hypotheses, unblind_record.json
K events, k4_note.md and PRE_SPEC.md (as text, asserted fragments of X1, X5, X6, X13, 9.2, 10.4); see REVISION_NOTES.md.
Split (2026-11-09): a third file, paper/pinn_chapter/PINN_appendix.tex ("Supplementary details of the PINN
experiments", labels app:pinn_*), takes the detail that the main argument does not need (matched RMSE table, robustness,
costs, the earlier experiments in full with their figures and the absolute-RMSE table, the stair analysis and stance
figure, the training curves, the matched records and compute). The main file refers to it only in plain text
("supplementary details") and compiles alone; test_appendix.tex inputs all three. The asserts are unchanged (they check
the values, whichever file prints them); the wording guard covers all three files, and every computed value must be
printed in at least one of them. The pre-split script and outputs are kept in the scratch backup named in
REVISION_NOTES.md.
"""
import datetime
import json
import math
import os
import re

P = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(P, 'paper', 'pinn_chapter')
os.makedirs(OUT, exist_ok=True)


def jl(rel):
    with open(os.path.join(P, rel)) as f:
        return json.load(f)


VAL = {}
for rel in ('paper/figure_macros.tex', 'paper/line_macros.tex'):
    with open(os.path.join(P, rel)) as f:
        for m in re.finditer(r'\\newcommand\{\\([a-zA-Z]+)\}\{(.*)\}\s*$', f.read(), re.M):
            assert m.group(1) not in VAL, m.group(1)
            VAL[m.group(1)] = m.group(2)


def f3(x):
    return f'{x:.3f}'


def fci(ci):
    return f'[{ci[0]:.3f}, {ci[1]:.3f}]'


def fmt(cell):
    return f"{cell['ratio']:.3f} {fci(cell['ci95'])}"


def excl(ci):
    return ci[0] > 1 or ci[1] < 1


PUT = set()   # every value computed by this script; the split check below requires each to be printed in some file


def put(name, value):
    assert name not in VAL or VAL[name] == value, (name, VAL[name], value)
    VAL[name] = value
    PUT.add(name)


# ------------------------------------------------------------------------------------------------ main contrasts
g1 = jl('camargo_data/eval/final/gates.json')
g7 = jl('camargo_data/eval_a7/final/gates.json')
gd = jl('dimitrov/results/eval_files/gates_final.json')
assert g1['K3']['model'] == 'B' and g1['K3']['comparator'] == 'G' and g1['K3']['split'] == 'test_primary'
assert g7['K3']['model'] == 'B' and g7['K3']['comparator'] == 'G'
assert g7['K4']['model'] == 'B' and g7['K4']['comparator'] == 'A@B' and g7['K3']['pass'] and not g7['K3']['pass_strict']
assert gd['K3']['model'] == 'B' and gd['K4']['comparator'] == 'A@B'
put('bgInDist', fmt(g1['K3']))
put('kFourCam', fmt(g7['K4']))
put('bgCamRamps', fmt(g7['K3']))
put('bgCamStairs', fmt(g7['secondary']['K3_test_secondary']))
put('babCamStairs', fmt(g7['secondary']['K4_test_secondary']))
put('bgDimRamps', fmt(gd['K3']))
put('bgDimStairs', fmt(gd['secondary']['K3_test_secondary']))
put('kFourDim', fmt(gd['K4']))
put('babDimStairs', fmt(gd['secondary']['K4_test_secondary']))
assert g7['n_boot'] == gd['n_boot'] == g1['n_boot'] == int(VAL['nBootGates'])
assert VAL['lastCommonEpCamA'] == VAL['lastCommonEpCamB'] == VAL['lastCommonEpCamD'], 'the training-curve sentence assumes one epoch for the three MLP models'
# kill criterion (Dimitrov)
kr = gd['kill_criteria']['krr_r2']
assert kr['underpowered'] and kr['threshold'] == 0.8
put('rTwoDimHip', f"{kr['r2']['hip_flexion_r']:.3f}")
put('rTwoDimKnee', f"{kr['r2']['knee_angle_r']:.3f}")
put('rTwoDimAnkle', f"{kr['r2']['ankle_angle_r']:.3f}")
put('rTwoThr', f"{kr['threshold']:.1f}")
assert kr['r2']['knee_angle_r'] < 0.8 and kr['r2']['ankle_angle_r'] < 0.8   # methodology names both joints

ra = jl('camargo_data/eval_a10/final/ratios.json')
assert ra['primary'] == ['test_secondary|all|stair|all|both|W6/B|all|S1', 'test_secondary|all|stair|all|both|K/B|all|S1']
ent = {e['id']: e for e in ra['entries']}
for pid, name, model in zip(ra['primary'], ('aTenFull', 'aTenFit'), ('W6', 'K')):
    e = ent[pid]
    assert e['model'] == model and e['comparator'] == 'B' and e['n_subjects'] == 22 and e['split'] == 'test_secondary'
    put(name, fmt(e))
assert ra['bootstrap']['n_boot'] == int(VAL['nBootGates'])
fn = jl('paper/figures/figure_numbers.json')
tr = jl('exp_transfer/results/eval_files/transfer.json')
ld = jl('exp_lowdata/results/eval_files/lowdata.json')
tj = jl('exp_revision/tables/tables.json')
t2 = {r['id']: r for r in tj['table2_ratios']}
a7s = jl('exp_revision/audit/methods_review/a7_stats.json')
dms = jl('exp_revision/audit/methods_review/dim_stats.json')
sci = jl('exp_revision/seed_ci/seed_subject_ci.json')['rows']

# the plotted cells and the tables file must agree with the gate files
for key, cell in (('camargo_ramps', g7['K3']), ('camargo_stairs', g7['secondary']['K3_test_secondary']),
                  ('dimitrov_ramps', gd['K3']), ('dimitrov_stairs', gd['secondary']['K3_test_secondary'])):
    assert fmt(fn['fig_bg_ratio'][key]) == fmt(cell), key
for tid, cell in (('a7_bg_ramps', g7['K3']), ('a7_bg_stairs', g7['secondary']['K3_test_secondary']),
                  ('a7_bab_ramps', g7['K4']), ('a7_bab_stairs', g7['secondary']['K4_test_secondary']),
                  ('dim_bg_ramps', gd['K3']), ('dim_bg_stairs', gd['secondary']['K3_test_secondary']),
                  ('dim_bab_ramps', gd['K4']), ('dim_bab_stairs', gd['secondary']['K4_test_secondary']),
                  ('exp1_bg', g1['K3']), ('a10_w6_stairs', ent[ra['primary'][0]]), ('a10_k_stairs', ent[ra['primary'][1]])):
    assert fmt(t2[tid]) == fmt(cell), tid
# the seed-averaged ratio of the methods review equals the gate ratio
for st, sp, ref, cell in ((a7s, 'test_primary', 'B_vs_G', g7['K3']), (a7s, 'test_secondary', 'B_vs_G', g7['secondary']['K3_test_secondary']),
                          (a7s, 'test_primary', 'B_vs_A@B', g7['K4']), (a7s, 'test_secondary', 'B_vs_A@B', g7['secondary']['K4_test_secondary']),
                          (dms, 'test_primary', 'B_vs_G', gd['K3']), (dms, 'test_secondary', 'B_vs_G', gd['secondary']['K3_test_secondary']),
                          (dms, 'test_primary', 'B_vs_A@B', gd['K4']), (dms, 'test_secondary', 'B_vs_A@B', gd['secondary']['K4_test_secondary'])):
    assert abs(st[sp][ref]['ratio_seed_avg'] - cell['ratio']) < 1e-9
put('seedCamRamps', fci(a7s['test_primary']['B_vs_G']['ci_subject_and_seed_10k']))
put('seedBabRamps', fci(a7s['test_primary']['B_vs_A@B']['ci_subject_and_seed_10k']))
put('seedBabDimRamps', fci(dms['test_primary']['B_vs_A@B']['ci_subject_and_seed_10k']))
put('seedAllS', fci(sci['phys_gall_stairs']['ci_subject_and_seed_10k']))
# check (2026-11-06): every daggered table cell gets its seed-and-subject interval in the text
assert a7s['test_primary']['B_vs_A@B']['ci_subject_and_seed_10k'][1] < 1
_c = dms['test_primary']['B_vs_A@B']['ci_subject_and_seed_10k']
assert _c[0] <= 1 <= _c[1]
_c = sci['phys_gall_stairs']['ci_subject_and_seed_10k']
assert _c[0] <= 1 <= _c[1]
put('seedCamStairs', fci(a7s['test_secondary']['B_vs_G']['ci_subject_and_seed_10k']))
put('seedBabStairs', fci(a7s['test_secondary']['B_vs_A@B']['ci_subject_and_seed_10k']))
put('seedTauR', fci(sci['phys_gtau0_ramps']['ci_subject_and_seed_10k']))
put('seedTrDC', fci(sci['tr_D2C_bg']['ci_subject_and_seed_10k']))
put('seedLowOne', fci(sci['low_camargo_k1']['ci_subject_and_seed_10k']))
# per joint, Camargo ramps, physics layer vs conv. net (10 000 resamples, methods review)
pj = a7s['test_primary']['B_vs_G']['per_joint']
for j, nm in (('hip', 'Hip'), ('knee', 'Knee'), ('ankle', 'Ankle')):
    put(f'pj{nm}', f"{pj[j]['ratio']:.3f} {fci(pj[j]['ci'])}")
    assert abs(pj[j]['rmse_B'] - t2['a7_bg_ramps']['rmse1'][j]) < 1e-9 and abs(pj[j]['rmse_ref'] - t2['a7_bg_ramps']['rmse2'][j]) < 1e-9
assert pj['hip']['ci'][1] < 1 and pj['knee']['ci'][1] < 1 and pj['ankle']['ci'][0] > 1
put('rmseBRamps', f3(t2['a7_bg_ramps']['rmse1']['pooled']))
put('rmseGRamps', f3(t2['a7_bg_ramps']['rmse2']['pooled']))
put('rmseBStairs', f3(t2['a7_bg_stairs']['rmse1']['pooled']))
put('rmseGStairs', f3(t2['a7_bg_stairs']['rmse2']['pooled']))
put('nSeenCam', str(sum(1 for s in a7s['subjects'] if s not in ('AB10', 'AB15', 'AB20', 'AB27'))))
put('nNeverCam', str(len(a7s['test_primary']['B_vs_G']['unseen_per_subject'])))
assert int(VAL['nSeenCam']) + int(VAL['nNeverCam']) == int(VAL['nSubjCam'])

# ------------------------------------------------------------------------------------------------ training-size sweep
lc = ld['datasets']['camargo']['per_split']['test_primary']['ratios']['B/G']
for k, nm in (('1', 'One'), ('2', 'Two'), ('4', 'Four'), ('9', 'Nine'), ('18', 'Full')):
    put(f'low{nm}', fmt(lc[k]))
    assert fmt(fn['fig_lowdata']['camargo'][k]) == fmt(lc[k])
put('lowCamOne', fmt(lc['1']))
put('lowCamFull', fmt(lc['18']))
below = [k for k in ('1', '2', '4', '9', '18') if lc[k]['ci95'][1] < 1]
notbelow = [k for k in ('1', '2', '4', '9', '18') if lc[k]['ratio'] >= 1]
assert below == ['9', '18'] and notbelow == ['1', '2', '4']
k1 = lc['1']
assert k1['draw_consistency']['consistent'] is False and k1['draw_consistency']['qualifier'] == 'not consistent across draws'
put('lowDraws', ', '.join(fmt(k1['per_draw'][d]) for d in ('0', '1', '2')))
put('lowNeverOne', fmt(k1['never_trained']))
assert not excl(k1['never_trained']['ci95'])
put('nNeverLow', str(k1['never_trained']['n_subjects']))
assert k1['never_trained']['n_subjects'] == 4
fr1 = []
for d in range(3):
    with open(os.path.join(P, f'exp_lowdata/runs/s4_n1_d{d}_B_h512_d3_lr1e-3_s{d}/metrics.json')) as f:
        fr1.append(json.load(f)['n_train_frames'])
with open(os.path.join(P, 'camargo_data/lumi_results_a7/B_h512_d3_lr1e-3_s0/metrics.json')) as f:
    fr18 = json.load(f)['n_train_frames']
put('framesOneLo', f'{min(fr1) / 1e6:.2f}')
put('framesOneHi', f'{max(fr1) / 1e6:.2f}')
put('framesFull', f'{fr18 / 1e6:.2f}')
seen = ld['datasets']['camargo']['per_split']['test_primary']['seen_in_training']
assert all(seen['1'][d]['n_seen'] == 1 for d in ('0', '1', '2')) and all(seen['18'][d]['n_seen'] == 18 for d in ('0', '1', '2'))
put('seenOne', '1')
assert all(not excl(fn['fig_lowdata']['dimitrov'][k]['ci95']) or fn['fig_lowdata']['dimitrov'][k]['ci95'][0] > 1
           for k in fn['fig_lowdata']['dimitrov'])  # 'On Dimitrov no training size shows a detectable advantage'
put('seenFull', str(seen['18']['0']['n_seen']))

# ------------------------------------------------------------------------------------------------ physics inputs, transfer
ph = fn['fig_physin']
put('physCamRampsTau', fmt(ph['camargo_ramps_G+tau0/G']))
put('physCamStairsTau', fmt(ph['camargo_stairs_G+tau0/G']))
put('physCamRampsAll', fmt(ph['camargo_ramps_G+all/G']))
put('physCamStairsAll', fmt(ph['camargo_stairs_G+all/G']))
for key, tid in (('camargo_ramps_G+tau0/G', 'phys_gtau0_ramps'), ('camargo_stairs_G+tau0/G', 'phys_gtau0_stairs'),
                 ('camargo_ramps_G+all/G', 'phys_gall_ramps'), ('camargo_stairs_G+all/G', 'phys_gall_stairs')):
    assert fmt(ph[key]) == fmt(t2[tid]), key
pdir = tr['primary']['per_direction']
assert tr['primary']['treatment'] == 'T2'
put('physDimStairsAll', fmt(ph['dimitrov_stairs_G+all/G']))
assert ph['dimitrov_stairs_G+all/G']['ci95'][1] < 1 and ph['camargo_stairs_G+all/G']['ci95'][1] < 1   # H1 'supported'
put('trCtoD', fmt(pdir['C2D']['B/G']))
put('trDtoC', fmt(pdir['D2C']['B/G']))
put('pbgCtoD', fmt(pdir['C2D']['P_B/G']))
put('pbgDtoC', fmt(pdir['D2C']['P_B/G']))
assert not excl(pdir['C2D']['B/G']['ci95']) and pdir['D2C']['B/G']['ci95'][0] > 1
# table caption: '--' = the other condition was the experiment's primary one (ramps for transfer and low data)
assert tr['primary']['split'] == 'test_primary' and 'test_secondary' in tr['splits']
assert 'test_secondary' in ld['datasets']['camargo']['per_split']

# ------------------------------------------------------------------------------------------------ overview table cells
FLAG_NOTE = {}


def pct(cell, seed_ci=None, draws=False):
    """Whole-percent change of RMSE, first model relative to the second. * = the subject-bootstrap 95 % interval
    excludes 0; dagger = it does, but the interval that also resamples the three seeds (or draws) covers 0;
    ddagger = not consistent across the three participant draws (exp_lowdata note item 4)."""
    r, (lo, hi) = cell['ratio'], cell['ci95']
    assert lo <= r <= hi
    p = int(round((r - 1) * 100))
    marks = ''
    if excl((lo, hi)):
        marks = '*'
        assert seed_ci is not None, 'a starred cell needs its seed-and-subject interval'
        if seed_ci[0] <= 1 <= seed_ci[1]:
            marks += r'\dagger'
    if draws:
        marks += r'\ddagger'
    sign = '+' if p > 0 else ('-' if p < 0 else '')
    return f"${sign}{abs(p)}\\,\\%" + (f"^{{{marks}}}" if marks else '') + '$'


def sc(st, sp, ref):
    return st[sp][ref]['ci_subject_and_seed_10k']


ROWS = {  # name: (cell, seed-and-subject CI or None, not-consistent-across-draws flag)
    'cBgCamR': (g7['K3'], sc(a7s, 'test_primary', 'B_vs_G'), False),
    'cBgCamS': (g7['secondary']['K3_test_secondary'], sc(a7s, 'test_secondary', 'B_vs_G'), False),
    'cBabCamR': (g7['K4'], sc(a7s, 'test_primary', 'B_vs_A@B'), False),
    'cBabCamS': (g7['secondary']['K4_test_secondary'], sc(a7s, 'test_secondary', 'B_vs_A@B'), False),
    'cLowOne': (lc['1'], sci['low_camargo_k1']['ci_subject_and_seed_10k'], True),
    'cInDist': (g1['K3'], None, False),
    'cTauR': (ph['camargo_ramps_G+tau0/G'], sci['phys_gtau0_ramps']['ci_subject_and_seed_10k'], False),
    'cTauS': (ph['camargo_stairs_G+tau0/G'], sci['phys_gtau0_stairs']['ci_subject_and_seed_10k'], False),
    'cAllR': (ph['camargo_ramps_G+all/G'], sci['phys_gall_ramps']['ci_subject_and_seed_10k'], False),
    'cAllS': (ph['camargo_stairs_G+all/G'], sci['phys_gall_stairs']['ci_subject_and_seed_10k'], False),
    'cTenFull': (ent[ra['primary'][0]], sci['a10_w6_stairs']['ci_subject_and_seed_10k'], False),
    'cTenFit': (ent[ra['primary'][1]], None, False),
    'cBgDimR': (gd['K3'], sc(dms, 'test_primary', 'B_vs_G'), False),
    'cBgDimS': (gd['secondary']['K3_test_secondary'], sc(dms, 'test_secondary', 'B_vs_G'), False),
    'cBabDimR': (gd['K4'], sc(dms, 'test_primary', 'B_vs_A@B'), False),
    'cBabDimS': (gd['secondary']['K4_test_secondary'], sc(dms, 'test_secondary', 'B_vs_A@B'), False),
    'cTrCD': (pdir['C2D']['B/G'], None, False),
    'cTrDC': (pdir['D2C']['B/G'], sci['tr_D2C_bg']['ci_subject_and_seed_10k'], False),
}
for rid in ('phys_gtau0_ramps', 'phys_gtau0_stairs', 'phys_gall_ramps', 'phys_gall_stairs', 'low_camargo_k1', 'a10_w6_stairs'):
    assert abs(sci[rid]['ratio'] - sci[rid]['frozen_ratio']) < 2e-6
for name, (cell, sci_, dr) in ROWS.items():
    put(name, pct(cell, sci_, dr))
n_dagger = sum(r'\dagger' in VAL[n] for n in ROWS)
put('nDagger', str(n_dagger))
VAL['stamp'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')

# ------------------------------------------------------------------------------------------------ stair failure analysis (A13)
FR = 'exp_revision/failure/results/'
mr = jl(FR + 'moment_rmse.json')
dec = jl(FR + 'decomposition.json')['tables']
we = jl(FR + 'wrench_error.json')['tables']
sh = jl(FR + 'shift.json')
bs = mr['bootstrap']
assert bs['stairs']['early']['all22']['B/G']['n_boot'] == 10000
put('fEarlyStairs', fmt(bs['stairs']['early']['all22']['B/G']))
put('fEarlyAsc', fmt(bs['stair_ascent']['early']['all22']['B/G']))
put('fEarlyDesc', fmt(bs['stair_descent']['early']['all22']['B/G']))
for th in ('early', 'mid', 'late'):
    assert bs['stair_ascent'][th]['all22']['B/G']['ci95'][0] > 1           # above the conv. net in every stance third on ascent
for th in ('mid', 'late'):
    assert bs['stair_descent'][th]['all22']['B/G']['ci95'][1] < 1          # below it in mid and late stance on descent
assert bs['stair_descent']['early']['all22']['B/G']['ci95'][0] > 1
assert bs['stairs']['swing']['all22']['B/G']['ci95'][1] < 1
put('fSwingStairs', fmt(bs['stairs']['swing']['all22']['B/G']))
exs = mr['excess']['stairs']['all22']['B_minus_G']['by_phase']
put('fShareEarly', str(int(round(100 * exs['early']['share_of_total_diff']))))
put('fShareSwing', str(int(round(100 * exs['swing']['share_of_total_diff']))))
put('fNeverStairs', fmt(bs['stairs']['all']['unseen4']['B/G']))
assert not excl(bs['stairs']['all']['unseen4']['B/G']['ci95'])
put('fRmseBAsc', f3(mr['tables']['stair_ascent']['early']['all22']['B']['pooled']))
put('fRmseGAsc', f3(mr['tables']['stair_ascent']['early']['all22']['G']['pooled']))
comp = jl(FR + 'decomposition.json')['meta']['components']
iz = comp.index('Mz')
assert comp[iz] == 'Mz' and iz == 5
put('fMzShareAsc', f"{dec['stair_ascent']['early']['all22']['share_pooled'][iz]:.2f}")
put('fMzShareDesc', f"{dec['stair_descent']['early']['all22']['share_pooled'][iz]:.2f}")
assert dec['stair_ascent']['early']['all22']['share_pooled'][iz] > 1 and dec['stair_descent']['early']['all22']['share_pooled'][iz] > 1
for cond, nm, grp in (('stair_ascent', 'Asc', 'all22'), ('stair_descent', 'Desc', 'all22'), ('val_level_walk', 'Lev', 'unseen4')):
    c = we[cond]['early'][grp]
    put(f'fMzPl{nm}', f3(c['mean_w_bw'][iz]))
    put(f'fMzB{nm}', f3(c['mean_w_hat'][iz]))
bgmz = [we['stairs']['early']['all22']['Bg_column_rms'][j][iz] for j in range(3)]
put('fBgMin', f'{min(bgmz):.1f}')
put('fBgMax', f'{max(bgmz):.1f}')
assert sh['percentiles'][4] == 50
for st, nm in (('stair_ascent', 'Asc'), ('stair_descent', 'Desc'), ('train', 'Train')):
    put(f'fOff{nm}', f"{sh['lever_arms'][st]['by_third']['early']['forward'][4]:.3f}")

# ------------------------------------------------------------------------------------------------ design constants
def cfg(rel):
    with open(os.path.join(P, rel)) as f:
        return json.load(f)['hparams']


def met(rel):
    with open(os.path.join(P, rel)) as f:
        return json.load(f)


cam_mlp = cfg('camargo_data/lumi_results_a7/B_h512_d3_lr1e-3_s0/config.json')
cam_tcn = cfg('camargo_data/lumi_results_a7/G_c128_L4_lr1e-3_s0/config.json')
dim_mlp = cfg('dimitrov_data/lumi_results/B_h512_d4_lr1e-3_s0/config.json')
dim_tcn = cfg('dimitrov_data/lumi_results/G_c64_L3_lr3e-4_s0/config.json')
assert cam_mlp['patience'] == 10 and cam_mlp['max_epochs'] == 60 and cam_mlp['wd'] == 1e-5, cam_mlp
assert cam_tcn['patience'] == 10 and cam_tcn['max_epochs'] == 60 and cam_tcn['window'] == dim_tcn['window'], cam_tcn
assert dim_mlp['patience'] == 30 and dim_mlp['max_epochs'] == 600 and dim_mlp['wd'] == 1e-5, dim_mlp
put('tcnWindow', str(cam_tcn['window']))
rf_cam = {met(f'camargo_data/lumi_results_a7/G_c128_L4_lr1e-3_s{s}/metrics.json')['receptive_field'] for s in range(3)}
rf_dim = {met(f'dimitrov_data/lumi_results/G_c64_L3_lr3e-4_s{s}/metrics.json')['receptive_field'] for s in range(3)}
rf_in = {met(f'camargo_data/lumi_results/G_c128_L4_lr3e-4_s{s}/metrics.json')['receptive_field'] for s in range(3)}
assert len(rf_cam) == len(rf_dim) == 1 and rf_in == rf_cam
rf_cam, rf_dim = rf_cam.pop(), rf_dim.pop()
assert rf_cam == 1 + 2 * (cam_tcn['kernel'] - 1) * (2 ** cam_tcn['levels'] - 1)
put('rfCam', str(rf_cam))
put('rfDim', str(rf_dim))
import sys  # noqa: E402
sys.path.insert(0, os.path.join(P, 'exp_common'))
import evalcommon as EC  # noqa: E402  (constants only)
put('rfCamSec', f"{rf_cam / EC.DATASETS['camargo']['rate_hz']:.2f}")
put('rfDimSec', f"{rf_dim / EC.DATASETS['dimitrov']['rate_hz']:.2f}")
nf7 = len(jl('camargo_data/dataset_a7/meta.json')['feature_names'])
nf1 = len(jl('camargo_data/dataset_v1/meta.json')['feature_names'])
nfd = len(jl('dimitrov_data/dataset_final/meta.json')['feature_names'])
assert nf7 == nfd
put('nFeat', str(nf7))
put('nFeatOne', str(nf1))
extra = sorted(set(jl('camargo_data/dataset_v1/meta.json')['feature_names']) - set(jl('camargo_data/dataset_a7/meta.json')['feature_names']))
assert extra == ['q_pelvis_rotation', 'q_pelvis_tx', 'q_pelvis_ty', 'q_pelvis_tz', 'qd_pelvis_tx', 'qd_pelvis_tz', 'qdd_pelvis_tx', 'qdd_pelvis_tz'], extra
# GPU use, GCD-hours from sacct as recorded in LOG.md: first Camargo experiment 6.82 (Step 19), A7 3.67 (Step 20),
# Dimitrov 1.236 (Step 24), follow-ups 2.257 (Steps 25-27); the force-balance experiment ran locally (0).
VAL['gcdHours'] = str(round(6.82 + 3.67 + 1.236 + 2.257))
assert VAL['gcdHours'] == '14'

# ------------------------------------------------------------------------------------------------ absolute RMSE table
SHOW = {'camargo_a7': ['A', 'A@B', 'B', 'D', 'G', 'F', 'E', 'G+tau0', 'G+all', 'W6', 'K'],
        'dimitrov': ['A', 'A@B', 'B', 'D', 'G', 'F', 'E'],
        'camargo_exp1': ['A', 'A@B', 'B', 'D', 'G', 'F', 'E']}
KEEP = {'camargo_a7': ['A', 'A@B', 'B', 'D', 'G', 'G+tau0', 'G+all', 'W6', 'K'],   # the models of the ratio rows
        'dimitrov': ['A', 'A@B', 'B', 'G'],
        'camargo_exp1': ['B', 'G']}
assert all(set(KEEP[k]) <= set(SHOW[k]) for k in SHOW)
# caption: the printed rows beyond the overview-table models are the plain MLP (Camargo, Dimitrov) and D (Camargo)
assert set(KEEP['camargo_a7']) - {'A@B', 'B', 'G', 'G+tau0', 'G+all', 'W6', 'K'} == {'A', 'D'}
assert set(KEEP['dimitrov']) - {'A@B', 'B', 'G'} == {'A'} and set(KEEP['camargo_exp1']) == {'B', 'G'}
TEXNAME = {'A': 'MLP', 'A@B': 'MLP, matched size', 'B': 'MLP + physics layer', 'D': 'MLP + physics inputs',
           'G': 'temporal convolutional net', 'F': 'gradient boosting', 'E': 'kernel ridge',
           'G+tau0': r'temporal convolutional net + $\tau_0$ input',
           'G+all': r'temporal convolutional net + $\tau_0$, $B(q)$ inputs',
           'W6': 'MLP + physics layer, force balance enforced',
           'K': r'MLP + physics layer, fitted partial balance$^{a}$'}
HEAD = {'camargo_a7': r'\multicolumn{10}{l}{\textbf{Camargo 2021, trained on level-ground trials}} \\',
        'dimitrov': r'\multicolumn{10}{l}{\textbf{Dimitrov 2023, trained on level-ground trials; kill criterion fired, inconclusive}} \\',
        'camargo_exp1': r'\multicolumn{10}{l}{\textbf{Camargo 2021, first experiment: ramps and stairs also in training}} \\' '\n'
                        r' & Valid. & \multicolumn{4}{c}{18$^{\circ}$ ramp + 7\,in stairs} & \multicolumn{4}{c}{Transitions} \\'}
blocks = {b['key']: b for b in tj['table1_absolute']}
with open(os.path.join(P, 'exp_revision', 'tables', 'tables_abs_rmse.tex')) as f:
    ref_tex = f.read()
ref_rows = {}
for line in ref_tex.split('\\begin{table}')[1].split('\\end{table}')[0].splitlines():   # Table 1 of that file only
    m = re.match(r'^(.*?) & (\d\.\d{3}) & (\d\.\d{3}(?: & \d\.\d{3}){7}) \\\\$', line)
    if m:
        ref_rows.setdefault(m.group(1).strip(), []).append(m.group(2) + ' & ' + m.group(3))
lines = []
used = {}
for key in ('camargo_a7', 'dimitrov', 'camargo_exp1'):
    lines.append(HEAD[key])
    rows = {r['model']: r for r in blocks[key]['rows']}
    for mdl in SHOW[key]:   # every row is asserted; only the rows of KEEP are printed (v3: page length)
        r = rows[mdl]
        cells = [f3(r['val']['pooled'])]
        for sp in ('test_primary', 'test_secondary'):
            cells += [f3(r[sp][j]) for j in ('pooled', 'hip', 'knee', 'ankle')]
        body = ' & '.join(cells)
        nm = TEXNAME[mdl]
        refnm = nm.replace('$^{a}$', '$^{a}$')
        k = used.get(refnm, 0)
        assert ref_rows[refnm][k] == body, (key, mdl, ref_rows[refnm][k], body)   # equal to tables_abs_rmse.tex
        used[refnm] = k + 1
        if mdl in KEEP[key]:   # printed with the short name defined in the text (TCN); matched against the long name
            lines.append(f"{nm.replace('temporal convolutional net', 'TCN')} & {body} \\\\")
    lines.append(r'\hline')
assert blocks['camargo_a7']['rows'][-1]['model'] == 'K' and 'leave-one-subject-out' in blocks['camargo_a7']['rows'][-1]['val']['note']
VAL['absRows'] = '\n'.join(lines)
VAL['absStamp'] = tj['generated']

# ------------------------------------------------------------------------------------------------ matched experiment (v3)
# exp_revision/matched: 11 subject-disjoint folds, every participant tested once and never trained on. All numbers below
# are read from the evaluator output (eval_matched.json), cross-checked against register.csv, the ledger, the unblind
# record, the pre-specification hash record, plan_final.json and the plotted values of fig_pinn_matched.json.
import csv  # noqa: E402
MD = 'exp_revision/matched/'
MR = MD + 'results/eval_files/'
em = jl(MR + 'eval_matched.json')
reg = em['register']
meta = em['meta']
pf = jl(MD + 'plan_final/plan_final.json')
assert meta['mode'] == 'final' and meta['seeds'] == [0, 1, 2] and meta['seed_draw'] == {'m': 2, 'n_seeds': 3, 'seed': 1}
assert meta['n_boot'] == pf['constants']['n_boot'] == int(VAL['nBootFollowup'].replace('\\,', ''))
assert meta['killed'] == [] and all(v == [] for v in meta['k3_failed_folds'].values()) and not meta['k1b_gb_killed']
assert meta['splits_read'] == ['test_primary', 'test_secondary', 'test_level']
# expected family, arms, label suffix and decision of every register contrast (the chapter's wording depends on them)
EXP = {'P1': ('P', ['GB', 'G'], 'blind', 'lower'), 'P2': ('P', ['B', 'A'], 'A7', 'lower'),
       'S1': ('S-stairs', ['GB', 'G'], 'blind', 'higher'), 'S2': ('S-stairs', ['B', 'A'], 'A7', 'nd'),
       'S3': ('S-info', ['GB', 'GD'], 'blind', 'lower'), 'S4': ('S-info', ['B', 'D'], 'A7', 'lower'),
       'S5': ('S-info', ['GS', 'G'], 'blind', 'nd'), 'S6': ('S-info', ['AS', 'A'], 'blind', 'nd'),
       'S7': ('S-shift', ['GB', 'G'], 'blind', 'lower'), 'S8': ('S-shift', ['B', 'A'], 'A7', 'lower'),
       'S9': ('S-shift', ['GB', 'G'], 'blind', 'higher'), 'S10': ('S-shift', ['B', 'A'], 'A7', 'nd')}
assert sorted(reg) == sorted(EXP)
with open(os.path.join(P, MR + 'register.csv')) as f:
    rcsv = {r['id']: r for r in csv.DictReader(f)}
with open(os.path.join(OUT, 'figures', 'fig_pinn_matched.json')) as f:
    figm = json.load(f)['contrasts']
NUMW = {'P1': 'One', 'P2': 'Two', 'S1': 'One', 'S2': 'Two', 'S3': 'Three', 'S4': 'Four', 'S5': 'Five', 'S6': 'Six',
        'S7': 'Seven', 'S8': 'Eight', 'S9': 'Nine', 'S10': 'Ten'}


def lvl(x):
    return f'{x:.2f}'.rstrip('0').rstrip('.')


def ci3(lo, hi):
    """3-decimal interval; a bound that would print as 1.000 while differing from 1 is refused (none does here)."""
    for b in (lo, hi):
        assert f'{b:.3f}' != '1.000' or b == 1.0, b
    return f'[{lo:.3f}, {hi:.3f}]'


for cid, (fam, arms, lab, dec) in EXP.items():
    e = reg[cid]
    assert e['id'] == cid and e['family'] == fam and e['arms'] == arms and e['estimable'] and e['n_subjects'] == 22
    assert e['n_boot'] == meta['n_boot'] and e['subjects_dropped'] == [] and e['seed_mode'] == 'draw'
    assert e['label'].endswith(', blind' if lab == 'blind' else 'analogue seen in A7'), (cid, e['label'])
    assert e['label'].startswith('pre-spec (primary)' if fam == 'P' else 'pre-spec (secondary)'), (cid, e['label'])
    assert e['decision'] == dec, (cid, e['decision'])
    lo, hi = e['ci_holm']
    assert {'lower': hi < 1, 'higher': lo > 1, 'nd': lo <= 1 <= hi}[dec], cid
    fl = em['families'][fam]
    assert e['holm_level'] in fl['levels'] and fl['removed'] == {}
    # register.csv and the plotted values agree with the json
    rc = rcsv[cid]
    for k, v in (('ratio', e['ratio']), ('ci_holm_lo', lo), ('ci_holm_hi', hi), ('holm_level', e['holm_level'])):
        assert abs(float(rc[k]) - v) < 1e-12, (cid, k)
    assert rc['reading'] == e['reading'] and rc['label'] == e['label']
    fm = figm[cid]
    assert fm['ratio'] == e['ratio'] and fm['ci_holm'] == [lo, hi] and fm['holm_level'] == e['holm_level']
    assert fm['blind'] == (lab == 'blind') and fm['pct'] == int(round((e['ratio'] - 1) * 100))
    nm = ('mP' if fam == 'P' else 'mS') + NUMW[cid]
    put(nm, f"{e['ratio']:.3f} {ci3(lo, hi)}")
    put(nm + 'L', f"{lvl(e['holm_level'])}\\,\\%")   # the interval's level, written next to it in the text
# readings that carry the 5 % margin (section 9.3 of the pre-specification); the text says 'by at least 5 %' for these
for cid in ('P2', 'S3', 'S4', 'S7', 'S8'):
    assert 'by at least 5 %' in reg[cid]['reading'], cid
assert 'by at least 5 %' not in reg['P1']['reading']
# Holm families: sizes and step levels as stated in the methodology
FAMS = {'P': 2, 'S-stairs': 2, 'S-info': 4, 'S-shift': 4}
for fam, m in FAMS.items():
    assert em['families'][fam]['m'] == em['families'][fam]['m_full'] == m
assert em['families']['S-info']['tie_blocks'] == [{'level': 98.75, 'members': ['S3', 'S4'], 'step': 1}]
assert em['question']['ramp_statement']['row'] == 'lower|lower'
# design constants (plan_final.json; the selected configurations lie in the 4-configuration grids)
dsg = pf['design']
assert len(dsg['mlp_grid_config_ids']) == len(dsg['tcn_grid_config_ids']) == 4
for key, sel in em['tables']['T1']['selected'].items():
    arm = key.split('|')[0]
    if arm in ('A', 'B', 'D', 'AS'):
        assert sel['config_id'] in dsg['mlp_grid_config_ids'], key
    elif arm in ('G', 'GB', 'GD', 'GS'):
        assert sel['config_id'] in dsg['tcn_grid_config_ids'], key
folds = em['tables']['T1']['folds']
assert len(folds) == 11 and all(len(fo['test']) == 2 and len(fo['val']) == 4 for fo in folds)
assert sorted(s_ for fo in folds for s_ in fo['test']) == sorted(reg['P1']['per_subject']['subjects'])
put('mFolds', str(len(folds)))
put('mRowsCheck', f"{pf['constants']['R_rows']:,}".replace(',', '\\,'))
assert pf['constants']['R_rows'] == 2 ** 20
put('mPatience', str(pf['constants']['patience_checks']))
put('mMaxChecks', str(pf['constants']['max_checks']))
put('mVol', f"{pf['constants']['V']:,}".replace(',', '\\,'))
with open(os.path.join(P, MD + 'scripts', 'matched_common.py')) as f:
    assert re.search(r'^V_ROWS = 450_000$', f.read(), re.M) and pf['constants']['V'] == 450000
assert dsg['diversity_seed'] == 1 and pf['diversity_quotas']['V'] == pf['constants']['V']
# compute (sacct ledger) and the blinding / pre-specification records
led = jl(MR + 'ledger.json')
ub = jl(MR + 'unblind_record.json')
assert abs(ub['ledger']['gcd_h'] - led['gcd_h']) < 1e-9 and abs(ub['ledger']['kwh'] - led['kwh']) < 1e-9
assert led['committed_gcd_h'] == 0 and not led['cap_reached']
put('mGcdh', f"{led['gcd_h']:.2f}")
put('mKwh', f"{led['kwh']:.2f}")
with open(os.path.join(P, MR + 'prespec_sha256.txt')) as f:
    psl = f.read().splitlines()
m_ = re.match(r'^# Pre-specification freeze \(PRE_SPEC\.md 13 step 1\), UTC (\S+Z) \(local file; forwarded hash to the professor pending\)$', psl[0])
assert m_, psl[0]   # not forwarded: the chapter calls the record a local file
put('mFreezeUtc', m_.group(1).replace('T', ' ').replace('Z', ' UTC'))
assert any(ub['prespec_sha256'] in ln for ln in psl), 'unblind record names the last pre-specification hash'
assert meta['prespec_record']['lines'] == [ln for ln in psl if ln.strip()][:len(meta['prespec_record']['lines'])]
with open(os.path.join(P, MR + 'first_test_read_utc.txt')) as f:
    ftr = f.read().strip()
assert re.match(r'^2026-11-09T\d\d:\d\d:\d\dZ$', ftr) and ftr > ub['utc'] and ftr > m_.group(1)
put('mFirstRead', ftr.replace('T', ' ').replace('Z', ' UTC'))
amend = [re.match(r'^# Amendment (M\d) .*UTC (\S+Z)$', ln) for ln in psl if ln.startswith('# Amendment')]
assert [a_.group(1) for a_ in amend] == ['M1', 'M2'] and all(a_.group(2) < ftr for a_ in amend)
put('mNAmend', {2: 'two'}[len(amend)])
# absolute RMSE (T3), asserted equal to the register's rmse_x / rmse_y and per-joint values
T3 = em['tables']['T3']
FS = (('test_level', 'ID'), ('test_primary', 'ramps all'), ('test_secondary', 'stairs all'))
for cid, sp in (('P1', 'test_primary'), ('S1', 'test_secondary'), ('S9', 'test_level'),
                ('P2', 'test_primary'), ('S2', 'test_secondary'), ('S10', 'test_level')):
    e = reg[cid]
    fs = dict(FS)[sp]
    for side, arm in (('x', e['arms'][0]), ('y', e['arms'][1])):
        t = T3[f'{arm}|{fs}']
        assert t['label'] == 'exploratory' and t['seed_mode'] == 'draw'
        assert abs(t['pooled']['rmse'] - e[f'rmse_{side}'][sp]['rmse']) < 1e-12
        assert [t[j]['rmse'] for j in ('hip', 'knee', 'ankle')] == e[f'joint_rmse_{side}'][sp]
MNAME = {'G': 'TCN', 'GB': 'TCN + physics layer', 'A': 'MLP', 'B': 'MLP + physics layer'}
mlines = []
for arm in ('G', 'GB', 'A', 'B'):
    cells = []
    for _, fs in FS:
        t = T3[f'{arm}|{fs}']
        cells += [f3(t[j]['rmse']) for j in ('pooled', 'hip', 'knee', 'ankle')]
    mlines.append(f"{MNAME[arm]} & {' & '.join(cells)} \\\\")
VAL['mAbsRows'] = '\n'.join(mlines)
for arm, nm in (('G', 'G'), ('GB', 'GB'), ('A', 'A'), ('B', 'B')):
    put(f'mR{nm}Ramps', f3(T3[f'{arm}|ramps all']['pooled']['rmse']))
    put(f'mR{nm}Stairs', f3(T3[f'{arm}|stairs all']['pooled']['rmse']))
    put(f'mR{nm}Lev', f3(T3[f'{arm}|ID']['pooled']['rmse']))
# degradation level ground -> ramps per model (T4, exploratory); S7 / S8 are their ratios
T4 = em['tables']['T4']
for arm, nm in (('G', 'G'), ('GB', 'GB'), ('A', 'A'), ('B', 'B')):
    assert T4[f'{arm}|ramps/ID']['label'] == 'exploratory'
    put(f'mDeg{nm}', f3(T4[f'{arm}|ramps/ID']['ratio']))
assert abs(T4['GB|ramps/ID']['ratio'] / T4['G|ramps/ID']['ratio'] - reg['S7']['ratio']) < 1e-9
assert abs(T4['B|ramps/ID']['ratio'] / T4['A|ramps/ID']['ratio'] - reg['S8']['ratio']) < 1e-9
# per joint on ramps (exploratory, 95 %)
EX = em['exploratory']
for pair, nm in (('GB/G', 'T'), ('B/A', 'M')):
    for j, jn in (('hip', 'Hip'), ('knee', 'Knee'), ('ankle', 'Ankle')):
        e = EX[f'{pair}|test_primary|{j}']
        assert e['label'] == 'exploratory'
        put(f'mJ{nm}{jn}', f"{e['ratio']:.3f} {ci3(*e['ci95'])}")
    assert EX[f'{pair}|test_primary|hip']['ci95'][1] < 1 and EX[f'{pair}|test_primary|knee']['ci95'][1] < 1
    _a = EX[f'{pair}|test_primary|ankle']['ci95']
    assert _a[0] <= 1 <= _a[1]          # 'the ankle showed no detectable difference'
# segment-property control: exploratory physics layer vs the segment-informed models; permuted control
for key, nm in (('GB/GS|test_primary', 'mGbGs'), ('B/AS|test_primary', 'mBAs'), ('ASP/AS|test_primary', 'mAspAs')):
    e = EX[key]
    assert e['label'] == 'exploratory' and e['n_subjects'] == 22
    put(nm, f"{e['ratio']:.3f} {ci3(*e['ci95'])}")
assert EX['GB/GS|test_primary']['ci95'][1] < 1 and EX['B/AS|test_primary']['ci95'][1] < 1
assert EX['ASP/AS|test_primary']['ci95'][0] <= 1 <= EX['ASP/AS|test_primary']['ci95'][1]
for q in ('P1', 'P2'):
    assert any('segment-property control is inconclusive' in t for t in em['question']['qualifiers'][q])
# diversity vs volume (V1-V4, pre-specified estimands read descriptively, 95 % fold-cluster CIs, seed 1)
VV = em['V']
for vid, arms, est, code in (('V1', ['GB', 'G'], 'I_div', 'lower'), ('V2', ['B', 'A'], 'I_div', 'lower'),
                             ('V3', ['GB', 'G'], 'I_vol', 'nd'), ('V4', ['B', 'A'], 'I_vol', 'nd')):
    e = VV[vid]
    assert e['arms'] == arms and e['estimand'] == est and e['code_fold'] == code and e['label'] == 'pre-spec estimand (descriptive)'
    assert e['cells'] == (['k16V', 'k2V'] if est == 'I_div' else ['k16all', 'k16V']) and e['frames'] == 'ramps'
    lo, hi = e['ci95_fold']
    assert {'lower': hi < 1, 'nd': lo <= 1 <= hi}[code]
    put('mVd' + {'V1': 'One', 'V2': 'Two', 'V3': 'Three', 'V4': 'Four'}[vid], f"{e['ratio']:.3f} {ci3(lo, hi)}")
# wrench analysis of the stair excess (exploratory, not blind): RMSE ratios per phase from wrench.excess
WX = em['wrench']['excess']
assert em['wrench']['available'] == {'B': True, 'GB': True}
for pair, nm in (('GB-G', 'T'), ('B-A', 'M')):
    for cond, cn in (('stair ascent', 'Asc'), ('stair descent', 'Desc')):
        ph = WX[f'{pair}|{cond}']['phases']
        for part, pn in (('stance', 'St'), ('swing', 'Sw'), ('third early', 'Ea'), ('third mid', 'Mi'), ('third late', 'La')):
            put(f'w{nm}{cn}{pn}', f"{ph[part]['ratio']:.3f}")
        assert ph['stance']['ratio'] > 1 and ph['swing']['ratio'] < 1
    hyp = em['wrench']['hypotheses'][f'DC1|{pair}']
    assert hyp['reading'] == 'supported descriptively' and hyp['label'] == 'descriptive check (not blind)'
# 'largest in the early third' holds for ascent (both pairs) and descent (MLP pair); TCN descent: late third
for pair, cond, top in (('GB-G', 'stair ascent', 'third early'), ('B-A', 'stair ascent', 'third early'),
                        ('B-A', 'stair descent', 'third early'), ('GB-G', 'stair descent', 'third late')):
    ph = WX[f'{pair}|{cond}']['phases']
    assert max(('third early', 'third mid', 'third late'), key=lambda k: ph[k]['excess_mse_per_row']) == top, (pair, cond)
    assert max(('third early', 'third mid', 'third late'), key=lambda k: ph[k]['ratio']) == top, (pair, cond)
# stance excess: interval of the summed squared-error difference (95 %, exploratory) excludes 0 for the TCN pair only
for pair, excl0 in (('GB-G', True), ('B-A', False)):
    for cond in ('stair ascent', 'stair descent'):
        lo, hi = WX[f'{pair}|{cond}']['phases']['stance']['dSSE_ci95']
        assert (lo > 0) == excl0 and (hi > 0)
for arm in ('GB', 'B'):
    assert em['wrench']['hypotheses'][f'DC4|{arm}']['swing_share'] < 0.1
assert dsg['mlp_grid_config_ids'] == ['h256_d3_lr1e-3', 'h256_d4_lr1e-3', 'h512_d3_lr1e-3', 'h512_d4_lr1e-3']   # methodology text
assert dsg['tcn_grid_config_ids'] == ['c64_L4_lr1e-3', 'c64_L4_lr3e-4', 'c128_L4_lr1e-3', 'c128_L4_lr3e-4']
assert dsg['tuned_arms'] == ['A', 'B', 'D', 'AS', 'G', 'GB', 'GD', 'GS'] and dsg['diversity_arms'] == ['A', 'B', 'G', 'GB']
assert dsg['diversity_cells'] == ['k2V', 'k4V', 'k8V', 'k16V', 'k4all', 'k8all']
import numpy as np  # noqa: E402
with np.load(os.path.join(P, MD + 'data', 'folds', 'f00', 'seg_table.npz'), allow_pickle=False) as z:
    segcols = [str(c) for c in z['columns']]
    assert z['seg'].shape == (22, len(segcols))
assert len(segcols) == 29 and segcols[-1] == 'knee_spline_scale'
assert all(re.search(r'_(mass|com[xyz]|I[xyz])$|^off_', c) for c in segcols[:-1])   # methodology wording
put('mSegCols', str(len(segcols)))
# ---- v3 check fixes (2026-11-09): every number below is read from the matched experiment's files ----
# X5: rank and distinct rows of the segment table (the segment inputs act as participant identifiers)
with np.load(os.path.join(P, MD + 'data', 'folds', 'f00', 'seg_table.npz'), allow_pickle=False) as z:
    _seg = np.asarray(z['seg'], dtype=np.float64)
_sd = _seg.std(0)
_sv = np.linalg.svd((_seg - _seg.mean(0)) / np.where(_sd > 0, _sd, 1.0), compute_uv=False)
_ranks = {int((_sv > t * _sv[0]).sum()) for t in (1e-6, 1e-4, 1e-2)}   # standardised columns, PRE_SPEC tolerances
assert len(_ranks) == 1, _ranks
put('mSegRank', str(_ranks.pop()))
put('mSegDistinct', str(len({tuple(r) for r in _seg.tolist()})))
assert VAL['mSegRank'] == '9' and VAL['mSegDistinct'] == '22'   # PRE_SPEC X5
with open(os.path.join(P, MD + 'PRE_SPEC.md')) as f:
    PRESPEC = f.read()
for frag in ('29 columns, rank 9', '22 distinct rows', 'tau0n and Bg (physics arms, D, GD) also carry anatomy',   # X5
             'the fold\'s 16-subject norm', 'unlabeled input context from adjacent non-selected rows',             # X6
             'The 4-config grids were chosen after the A7 and first-experiment validation selections',            # X13
             'cross-architecture B/G results were known when P1, S1, S7 and S9 were written',                     # X1
             '**Exploratory** (95 % CI from the seed-and-subject bootstrap, unadjusted'):                         # 9.2
    assert frag in PRESPEC, frag
# X1: the earlier MLP + physics layer vs TCN ratios known when P1, S1, S7 and S9 were written
pp80 = pf['power_planning_80']
assert f3(pp80['B/G ramps']['ratio']) == f3(g7['K3']['ratio']) == '0.869'
assert f3(pp80['B/G stairs']['ratio']) == f3(g7['secondary']['K3_test_secondary']['ratio']) == '1.054'
put('xOneRamps', f3(g7['K3']['ratio']))
put('xOneStairs', f3(g7['secondary']['K3_test_secondary']['ratio']))
# S2: the 9.3 parenthesis (planned power about 80 % for a loss of the A7 size, no margin)
assert reg['S2']['reading'].startswith('no detectable difference (S2 had about 80 % planned power for a loss of the A7 size')
assert 'with no margin' in reg['S2']['reading']
# information-matched direct models against the plain direct models (exploratory, 95 %): the S3/S4 size is not a
# structure effect
for key, nm in (('D/A|test_primary', 'mDA'), ('GD/G|test_primary', 'mGdG')):
    e = EX[key]
    assert e['label'] == 'exploratory' and e['n_subjects'] == 22 and e['ci95'][0] > 1
    put(nm, f"{e['ratio']:.3f} {ci3(*e['ci95'])}")
K5B = ub['k_events']['K5b_first_check']
assert K5B['D']['n_first_check'] == 3 and K5B['D']['n_selected'] == 11 and K5B['D']['folds'] == [1, 8, 9]
put('mDFirst', str(K5B['D']['n_first_check']))
put('mDSel', str(K5B['D']['n_selected']))
# per-participant consistency and leave-one-fold-out range (register robustness b and c; descriptive)
for cid, nm, side in (('P1', 'One', 'n_below'), ('P2', 'Two', 'n_below'), ('S1', 'SOne', 'n_above')):
    rb = reg[cid]['robust']['b']
    assert rb['n'] == 22 and rb['direction'] == reg[cid]['decision']
    put(f'mCons{nm}', str(rb[side]))
lofo = reg['P1']['robust']['c']['range']
assert len(reg['P1']['robust']['c']['lofo']) == 11
put('mLofoLo', f3(lofo[0]))
put('mLofoHi', f3(lofo[1]))
# costs (exploratory): median training seconds per run and median parameter count, per arm over all its runs
CA = em['costs']['per_arm']
for arm, nm in (('B', 'B'), ('G', 'G'), ('GB', 'GB')):
    assert CA[arm]['n_runs'] == CA[arm]['train_seconds']['n'] == CA[arm]['n_params']['n'] == 67
    put(f'mSec{nm}', str(int(round(CA[arm]['train_seconds']['median']))))
    put(f'mPar{nm}', f"{int(CA[arm]['n_params']['median']):,}".replace(',', '\\,'))
assert (VAL['mSecB'], VAL['mSecG'], VAL['mSecGB']) == ('51', '562', '634')
put('mNRuns', str(CA['B']['n_runs']))
# X9 record items: tier, K events, K4 flag, amendments, the S3/S4 tie block
assert ub['tier'] == 'T0' == em['costs']['tier']
put('mTier', ub['tier'])
ke = ub['k_events']
assert ke['K1a'].startswith('PASS') and ke['K1b'].startswith('PASS') and ke['K1_projection'].startswith('PASS')
assert ke['K3_killed'] == [] and all(v == [] for v in ke['K3'].values())
assert ke['K4_flags']['G']['flagged_folds'] == [3] and ke['K4_flags']['GB']['flagged_folds'] == []
with open(os.path.join(P, MR + 'k4_note.md')) as f:
    k4n = f.read()
assert 'no defect found, so no amendment and no rerun' in k4n and 'larger moment variance of these validation subjects' in k4n
assert '| T0 | full plan |' in PRESPEC
put('mKFourFold', str(ke['K4_flags']['G']['flagged_folds'][0]))
am = {a_['id']: a_['utc'] for a_ in em['costs']['amendments']}
assert sorted(am) == ['M1', 'M2'] and all(am[k] < ftr for k in am)
# the hash record (seconds) and the costs record (M2 rounded to the minute) agree to the minute; the hash record is printed
assert [a_.group(2)[:16] for a_ in amend] == [am['M1'][:16], am['M2'][:16]]
put('mMOne', amend[0].group(2).replace('T', ' ').replace('Z', ' UTC'))
put('mMTwo', amend[1].group(2).replace('T', ' ').replace('Z', ' UTC'))
put('mTie', f"{lvl(em['families']['S-info']['tie_blocks'][0]['level'])}\\,\\%")
assert reg['S3']['holm_level'] == reg['S4']['holm_level'] == 98.75
# wrench hypotheses (exploratory, not blind): HW2 and HW3 not supported descriptively; DC5_Mz is not A13's share
WH = em['wrench']['hypotheses']
for pair in ('GB-G', 'B-A'):
    h = WH[f'HW2|{pair}']
    assert h['reading'] == 'not supported descriptively' and h['ci95'][0] <= 0 <= h['ci95'][1]
    assert h['label'] == 'hypothesis (not blind)'
h = WH['HW2|GB-G']
put('wHwTwoT', f"{h['difference']:.4f} [{h['ci95'][0]:.3f}, {h['ci95'][1]:.3f}]".replace('-', '$-$'))
h = WH['HW2|B-A']
put('wHwTwoM', f"{h['difference']:.3f} [{h['ci95'][0]:.3f}, {h['ci95'][1]:.3f}]".replace('-', '$-$'))
for arm in ('B', 'GB'):
    h = WH[f'HW3|{arm}']
    assert h['reading'] == 'not supported descriptively' and h['label'] == 'hypothesis (not blind)'
    assert all(m_ > f_ for m_, f_ in zip(h['sse_eM'], h['sse_eF']))   # e_M above e_F at every joint, so at hip and knee
for arm in ('B', 'GB'):
    assert WH[f'DC5_Mz|{arm}']['label'] == 'descriptive (A13 comparison)'
assert 'share not defined' in PRESPEC   # 10.4: shares of a total with opposite-signed phases are not defined
# training curves: the plain MLP's best validation epoch
assert VAL['bestEpsCamA'] == '1, 1, 1'


def pctm(e, extra=''):
    """Overview-table cell of a matched contrast: whole-percent change; * = the interval at the contrast's own Holm level
    (participants and seeds resampled) excludes 0, which is the register's decision 'lower' or 'higher'. extra: further
    marks explained in the caption (c: S2 power note; d: information-matched comparison model)."""
    r, (lo, hi) = e['ratio'], e['ci_holm']
    p_ = int(round((r - 1) * 100))
    star = excl((lo, hi))
    assert star == (e['decision'] != 'nd')
    sign = '+' if p_ > 0 else ('-' if p_ < 0 else '')
    marks = ('*' if star else '') + extra
    return f"${sign}{abs(p_)}\\,\\%" + (f'^{{{marks}}}' if marks else '') + '$'


TMARK = {'S2': 'c', 'S3': 'd', 'S4': 'd'}
for cid in EXP:
    put(('tP' if cid.startswith('P') else 'tS') + NUMW[cid], pctm(reg[cid], TMARK.get(cid, '')))

TEMPLATE = r"""% PINN_experiments.tex: generated by paper/scripts/build_pinn_chapter.py on @stamp@. Do not edit by hand; edit the
% template in that script. Every number was read from the project's result files. Requires \usepackage{graphicx} and
% \usepackage{amsmath}; the figures are read from figures/ next to the document. Further tables, figures, robustness
% checks and the earlier experiments in full are in PINN_appendix.tex ("supplementary details"); this file refers to it
% in plain text only, so that it compiles alone.
\label{sec:pinn_experiments}

\subsection{Question, data and models}\label{sec:pinn_question}
We asked when physical structure improves the prediction of joint moments from kinematics under a change of walking
condition: every model, except in a first Camargo experiment (Section~\ref{sec:pinn_earlier}), was trained on the
level-ground trials of a dataset and tested on its ramp and stair trials. The
target is the sagittal hip, knee and ankle moment of the right leg in N\,m/kg, computed from each participant's scaled
model and the measured ground-reaction wrench $w$ by rigid-body inverse dynamics, $\tau = \tau_0 + B(q)\,w$. The physics
layer below contains this computation, so the results are conditional on this definition of the target.

Two public datasets of healthy adults were used: Camargo et al.\ 2021 (@nSubjCam{} participants) and Dimitrov, Bull and
Farina 2023 (@nSubjDim{} participants). The Dimitrov results are inconclusive: our pre-specified kill criterion fired
(kernel ridge validation $R^2$ hip @rTwoDimHip{}, knee @rTwoDimKnee{}, ankle @rTwoDimAnkle{} against @rTwoThr{}, i.e.\
the reference model was inaccurate even within the training condition), the height input is a proxy, and the level
trials come from a different session than the ramps and stairs. They are reported but not read as a replication or a
failed one.

The \emph{MLP} is a multilayer perceptron without physics. \emph{MLP + physics layer} predicts the six-component wrench at
the foot, and a fixed rigid-body layer turns it into the three joint moments, $\tau = \tau_0 + B(q)\,\hat w$; with three
moments constraining six outputs, its wrench is not identified. \emph{MLP + physics inputs} receives $\tau_0$ and $B(q)$
as extra inputs. The \emph{temporal convolutional net} (TCN) receives a centred window of frames; in the earlier
experiments the validation rule fixed it as the comparator. Gradient boosting and kernel ridge are further baselines.
The physics layer and the physics inputs carry each participant's segment masses, lengths and inertias; the data-only
models see only body mass and height.

\paragraph{Matched design.} The central experiment (Section~\ref{sec:pinn_matched}, Camargo) answers the review of an
earlier version of this chapter. Both architectures get the same physics output layer (TCN + physics layer against the
TCN, MLP + physics layer against the MLP) with identical grids, training budgets, seeds and selection; direct models
given $\tau_0$ and $B(q)$ as inputs, or the segment properties of the scaled model, serve as controls; in @mFolds{}
subject-disjoint folds every participant is tested once and never trained on, also on their level-ground trials
(in-distribution); and participant diversity and training volume are varied separately.

Results are ratios of pooled RMSE over the three joints; below 1 favours the first model, and an interval covering 1
means no detectable difference. Matched intervals resample participants and training seeds (@nBootFollowup{}
resamples) and are given at the contrast's Holm level (e.g.\ 97.5\,\%). A contrast is \emph{blind} if no analogue
of the same model pair had been analysed before; the earlier MLP + physics layer against TCN results (ramps
@xOneRamps{}, stairs @xOneStairs{}) were, however, known when the blind contrasts P1, S1, S7 and S9 were written. A
\emph{re-test} repeats, on the same participants, a model pair analysed in the earlier level-ground experiment and is
not independent confirmation. In the earlier experiments the 95\,\% interval resamples participants with the networks
fixed and is not adjusted for multiplicity, and @seenCam{} Camargo and @seenDim{} Dimitrov test participants
contributed level-ground trials to training. Results are marked pre-specified (primary or secondary), descriptive, or
exploratory (no error control, unadjusted 95\,\% interval; in the matched experiment listed in advance in its design,
in the earlier experiments designed after the test data had been read).

\subsection{Results}\label{sec:pinn_results}
\subsubsection{Matched comparison on unseen participants}\label{sec:pinn_matched}
\paragraph{Physics layer against the direct model.} On ramps both architectures had lower error with the physics layer
(Figure~\ref{fig:pinn_matched}): TCN + physics layer against the TCN @mPOne{} (@mPOneL{}; primary, blind), MLP + physics
layer against the MLP @mPTwo{} (@mPTwoL{}; primary, re-test; lower by at least 5\,\%), with pooled RMSE @mRGBRamps{}
against @mRGRamps{} and @mRBRamps{} against @mRARamps{}\,N\,m/kg. Per joint (exploratory) the gain lies at the hip and
the knee, and the ankle showed no detectable difference (absolute and per-joint values, per-participant counts and a
leave-one-fold-out check in the supplementary details). On stairs the TCN + physics layer had higher error, @mSOne{}
(@mSOneL{}; secondary, TCN, blind), and the MLP pair showed no detectable difference, @mSTwo{} (@mSTwoL{}; secondary,
MLP, re-test; S2 had about 80\,\% planned power for a loss of the size seen in the earlier experiment, with no margin;
this does not show that the stair loss is absent). On the level-ground trials of the unseen participants the TCN +
physics layer had higher error, @mSNine{} (@mSNineL{}; secondary, TCN, blind), and the MLP pair showed no detectable
difference, @mSTen{} (@mSTenL{}; secondary, MLP, re-test).

\begin{figure}[tbp]
\centering
\includegraphics[width=\linewidth]{figures/fig_pinn_matched.pdf}
\caption{Matched experiment, Camargo 2021, 22 participants never seen in training, models trained on level-ground
trials. Change in the contrast's ratio (pooled RMSE of the first model relative to the second) with the interval at the
contrast's own Holm level (participants and training seeds resampled); negative favours the first model. P1, P2
pre-specified primary, S1--S10 pre-specified secondary; filled: blind (no analogue of the same pair, but the earlier MLP
+ physics layer against TCN results were known when P1, S1, S7 and S9 were written), open: re-test of a model pair
analysed in the earlier level-ground experiment. Degradation: the ratio of ramp to level-ground RMSE, physics model
divided by direct model; S7 and S8 compare these factors, so their change is a change of that ratio, not of pooled
RMSE. Error control is per family (P; S1--S2; S3--S6; S7--S10); S9 and S10 are drawn with the physics layer against the
direct model but belong to the family S7--S10. No error rate covers the figure as a whole.}
\label{fig:pinn_matched}
\end{figure}

\paragraph{Structure, information and segment properties.} Against direct models given $\tau_0$ and $B(q)$ as inputs,
the physics layer had lower ramp error by at least 5\,\% in both architectures: @mSThree{} (@mSThreeL{}; secondary, TCN,
blind) and @mSFour{} (@mSFourL{}; secondary, MLP, re-test). The ramp gain is therefore not explained by supplying
$\tau_0$ and $B(q)$ as inputs. These two ratios are not the size of a structure effect: in exploratory contrasts the
direct models given $\tau_0$ and $B(q)$ had higher ramp error than the plain direct models. Giving the direct models the
segment properties showed no detectable difference (TCN @mSFive{} (@mSFiveL{}), MLP @mSSix{} (@mSSixL{}); secondary,
both blind), so the segment-property control is inconclusive; the segment columns act as participant identifiers.

\paragraph{Holding accuracy under the condition change.} The pre-specified degradation contrasts (ratio of the factors
by which the error of the same unseen participants grew from level ground to ramps) read smaller degradation with the
physics layer by at least 5\,\%: @mSSeven{} (@mSSevenL{}; secondary, TCN, blind) and @mSEight{} (@mSEightL{};
secondary, MLP, re-test). With the TCN, error was higher with the physics layer on stairs and on level ground and lower
on ramps.

\paragraph{Participant diversity and training volume (descriptive).} The matched experiment varied the two separately
(pre-specified estimands, read descriptively; seed 1; 95\,\% intervals over the @mFolds{} folds as clusters, which tend
to be too narrow with so few clusters). At a fixed @mVol{} training rows, the physics-to-direct ramp ratio with 16
training participants divided by that with 2 was @mVdOne{} for the TCN pair and @mVdTwo{} for the MLP pair (lower with
more participants); at 16 participants, all their rows against @mVol{} rows showed no detectable difference
(@mVdThree{}, @mVdFour{}). The earlier training-size sweep could not separate the two.

\paragraph{Where the physics layer loses on stairs (exploratory).} In the stored predictions of the earlier Camargo
experiment (post hoc, Amendment A13) the stair excess of the MLP + physics layer over the TCN lay in early stance: the
ratio was @fEarlyStairs{} in the loading third of each contact and @fSwingStairs{} in swing. The error of the MLP +
physics layer is exactly $B(q)\,(\hat w - w)$; in early stance on the stairs it lay along $M_z$, the sagittal moment of
the plate force about the heel. The measured $M_z$ was larger on the stairs than on level walking, while the model's
implied $M_z$ stayed near its level-walking value. In the matched experiment (exploratory, not blind) the stair excess
of both physics models lay in stance (for the MLP pair with an interval of the stance excess covering 0, in line
with S2) and was largest in the early third of contact on stair ascent. This locates the
excess and does not explain it; as the wrench is not identified, the analysis gives the direction of the remaining
error, not a force estimate.

\subsubsection{Earlier experiments: test participants seen in training}\label{sec:pinn_earlier}
\begin{table}[tbp]
\centering
\small
\providecommand{\toprule}{\hline}\providecommand{\midrule}{\hline}\providecommand{\bottomrule}{\hline}
\caption{Change in test RMSE of the first model relative to the second; negative means the first model is better.
Trained on level-ground trials unless stated. Matched block: the 22 participants never seen in training; $^{*}$ the
interval at the contrast's own Holm level, resampling participants and seeds, excludes 0 (intervals in the text and in
Figure~\ref{fig:pinn_matched}); each star is read at its own family's Holm level (P; S1--S2; S3--S6; S7--S10); no error
rate covers the table as a whole; $^{b}$ re-test of a model pair analysed in the earlier level-ground experiment, on the
same participants; $^{c}$ about 80\,\% planned power for a loss of the earlier experiment's size, with no margin; not
evidence that the stair loss is absent; $^{d}$ the comparison model had higher ramp error than the plain direct model
(exploratory), so this is not the size of a structure effect; the level-ground rows span both columns. Earlier blocks:
MLP = the MLP of matched size; $^{*}$ the 95\,\% subject-bootstrap interval excludes 0 (intervals in the supplementary
details); $^{\dagger}$ it does, but the interval that also resamples the three training seeds (draws in the
1-participant row) covers 0; $^{\ddagger}$ not consistent across the three participant draws; $^{a}$ fixed after the
stair result of that experiment had been read; post-processing of the MLP + physics layer predictions; their intervals
are not adjusted for multiplicity. Status: pre = pre-specified gate or primary outcome; sec = pre-specified secondary
outcome; expl = exploratory. --: not shown; not a pre-specified contrast (matched block) or the other condition was that
experiment's primary one.}
\label{tab:pinn_results}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{lccl}
\toprule
 & Ramps & Stairs & Status \\
\midrule
\multicolumn{4}{l}{\textbf{Camargo 2021, matched: @nSubjCam{} participants never seen in training}} \\
TCN + physics layer vs TCN & @tPOne{} & @tSOne{} & pre / sec \\
MLP + physics layer vs MLP & @tPTwo{} & @tSTwo{} & pre$^{b}$ / sec$^{b}$ \\
TCN + physics layer vs TCN + $\tau_0$, $B(q)$ inputs & @tSThree{} & -- & sec \\
MLP + physics layer vs MLP + $\tau_0$, $B(q)$ inputs & @tSFour{} & -- & sec$^{b}$ \\
TCN + segment properties vs TCN & @tSFive{} & -- & sec \\
MLP + segment properties vs MLP & @tSSix{} & -- & sec \\
TCN + physics layer vs TCN, level ground & \multicolumn{2}{c}{@tSNine{}} & sec \\
MLP + physics layer vs MLP, level ground & \multicolumn{2}{c}{@tSTen{}} & sec$^{b}$ \\
degradation level ground to ramps, TCN pair & @tSSeven{} & -- & sec \\
degradation level ground to ramps, MLP pair & @tSEight{} & -- & sec$^{b}$ \\
\midrule
\multicolumn{4}{l}{\textbf{Camargo 2021, earlier experiments: @seenCam{} test participants seen in training}} \\
MLP + physics layer vs TCN & @cBgCamR{} & @cBgCamS{} & pre / sec \\
MLP + physics layer vs MLP & @cBabCamR{} & @cBabCamS{} & pre / sec \\
MLP + physics layer vs TCN, 1 training participant & @cLowOne{} & -- & expl \\
MLP + physics layer vs TCN, ramps and stairs in training & \multicolumn{2}{c}{@cInDist{}} & pre \\
TCN + $\tau_0$ input vs TCN & @cTauR{} & @cTauS{} & expl \\
TCN + $\tau_0$, $B(q)$ inputs vs TCN & @cAllR{} & @cAllS{} & expl \\
force balance enforced vs MLP + physics layer & -- & @cTenFull{} & pre$^{a}$ \\
fitted partial balance vs MLP + physics layer & -- & @cTenFit{} & pre$^{a}$ \\
\midrule
\multicolumn{4}{l}{\textbf{Dimitrov 2023, @nSubjDim{} participants; kill criterion fired, inconclusive}} \\
MLP + physics layer vs TCN & @cBgDimR{} & @cBgDimS{} & pre / sec \\
MLP + physics layer vs MLP & @cBabDimR{} & @cBabDimS{} & pre / sec \\
\midrule
\multicolumn{4}{l}{\textbf{Transfer between laboratories: MLP + physics layer vs TCN after transfer}} \\
Camargo to Dimitrov & @cTrCD{} & -- & expl \\
Dimitrov to Camargo & @cTrDC{} & -- & expl \\
\bottomrule
\end{tabular}}
\end{table}

The earlier blocks of Table~\ref{tab:pinn_results} summarise experiments in which most test participants contributed
level-ground trials to training; their intervals, absolute RMSE and figures are in the supplementary details. On
Camargo ramps (pre-specified) the MLP + physics layer had lower RMSE than the TCN, @bgCamRamps{}, which meets the
success rule but not its stricter reading; on stairs (pre-specified secondary) it was worse, @bgCamStairs{}, but with
the seeds resampled the interval covers 1. A first Camargo experiment with ramps and stairs at lower inclines and
heights in training found no detectable difference (@bgInDist{}). With the whole-body force balance enforced on the
predicted wrench at inference (pre-specified after the stair result was known, Amendment A10) the stair error was
larger (@aTenFull{}). On Dimitrov (kill criterion fired) the MLP + physics layer had higher RMSE than the TCN on ramps
(@bgDimRamps{}); these numbers are inconclusive. Three follow-ups were exploratory. With fewer training participants
the Camargo ramp ratio was below 1 only at 9 and 18 of the counts 1, 2, 4, 9 and 18, while participant count, training
volume and seen test participants changed together. The TCN given $\tau_0$ alone had lower RMSE than the TCN on
Camargo ramps and stairs, but with the seeds resampled the ramp interval covers 1. After transfer between laboratories
the MLP + physics layer showed no detectable difference from the TCN from Camargo to Dimitrov and higher RMSE from
Dimitrov to Camargo, but with the seeds resampled that interval covers 1.

\subsection{Summary and outlook}\label{sec:pinn_summary}
For participants never seen in training, both architectures had lower joint-moment error on Camargo ramps with a
rigid-body physics output layer (pre-specified primary; blind for the TCN, though the earlier MLP + physics layer against
TCN result was known, and a re-test for the MLP), at the hip and the knee (per joint, exploratory). The gain is not
explained by supplying $\tau_0$ and $B(q)$ as inputs, and the error grew less from level ground to ramps than without
the layer. With the TCN the error was higher with the layer on stairs, where its excess lay in stance (exploratory), and
on the level-ground trials; the MLP pair showed no detectable difference there, which on stairs does not show that a loss
is absent (about 80\,\% planned power, no margin). The segment-property control was inconclusive. In exploratory cost
figures the MLP + physics layer had a median training time of @mSecB{}\,s per run against @mSecG{}\,s for the TCN, with
ramp RMSE @mRBRamps{} against @mRGRamps{}\,N\,m/kg; no pre-specified contrast compares these two models. More training
participants at a fixed training volume went with a lower physics-to-direct ratio (descriptive). The earlier
experiments, with most test participants seen in training, showed the same ramp direction for the MLP + physics layer
against the TCN; the Dimitrov results are inconclusive. The scope is @nSubjCam{} healthy adults, one dataset and one
equation, so an effect of the physics layer cannot be separated here from an effect of the dataset. Using physical
structure for adaptation (updating only the data-driven part after a shift, retraining less often, or routing a new
condition to a suitable model) is future work and was not tested here.
"""


def sub(m):
    name = m.group(1)
    assert name in VAL, f'no value for @{name}@'
    return VAL[name]


def fill(t):
    out = re.sub(r'@([a-zA-Z]+)(?:\{\}|@)', sub, t)  # placeholders are written @name{} (or @name@)
    assert '@' not in out, out[out.index('@') - 40:out.index('@') + 40]
    return out


FORBIDDEN = (r'equivalen', r'\bprespecified\b', r'pre-?regist', r'able-bodied', r'\bpatients?\b', r'\bweeks?\b',
             r'\bdays?\b', r'\bunderpowered\b', r'\bthe same as\b', r'\bproves?\b', r'\bcaused?\b',
             r'\bcauses\b', r'\bbecause\b', r'demonstrat', r'\bneeds?\b',   # these four added by the check of 2026-11-06
             r'attribut', r'not been run', r'but not run', r'specified but', r'\bconfirm(s|ed)\b',   # v3 (matched results)
             r'\blowered\b', r'\braised\b', r'gave higher', r'\bmade the\b', r'conv\.\\? net', r'matched MLP',
             r'temporal conv\. net')   # v3 check fixes: no causal verbs; one name per model


def wording(text, what):
    for pat in FORBIDDEN:
        hit = re.search(pat, text, re.I)
        assert not hit, (what, pat, text[max(0, hit.start() - 60):hit.end() + 60])


tex = fill(TEMPLATE)
with open(os.path.join(OUT, 'test_main.tex'), 'w') as f:
    f.write(r"""% Test wrapper only: compiles PINN_experiments.tex the way the user's main.tex will input it.
\ifdefined\ptsize\else\def\ptsize{11pt}\fi
\documentclass[\ptsize,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage[hidelinks]{hyperref}
\begin{document}
\section{PINN Experiments}
\input{PINN_experiments}
\end{document}
""")

METHOD_TEMPLATE = r"""% PINN_methodology.tex: generated by paper/scripts/build_pinn_chapter.py on @stamp@. Do not edit by hand; edit the
% template in that script and rerun it. Design constants are asserted against the stored run configurations. Training
% details, the matched experiment's records and compute, and the follow-up designs are in PINN_appendix.tex.
\subsection{Methodology}\label{sec:pinn_methodology}

\paragraph{Data and targets.}
Two public gait datasets of healthy adults: Camargo et al.\ 2021 (@nSubjCam{} participants; treadmill and level-ground
walking, six ramp inclines up to 18 degrees, four stair heights up to 7 inches) and Dimitrov, Bull and Farina 2023
(@nSubjDim{} participants; level-ground tasks, ramps at 5 and 15 degrees, one stair height). The target is the sagittal
hip, knee and ankle moment of the right leg in N\,m/kg from the participant's scaled OpenSim model and the measured
ground-reaction wrench by rigid-body inverse dynamics. Dimitrov 2023 has a height proxy, a session change between level
trials and ramps/stairs, and a fired kill criterion (kernel ridge validation $R^2$ knee @rTwoDimKnee{} and ankle
@rTwoDimAnkle{}, below @rTwoThr{}); its results are inconclusive.

\paragraph{Inputs and models.}
In the level-ground experiments all models receive @nFeat{} per-frame features (joint angles of both legs, pelvis tilt
and list, their derivatives, pelvis heading and height rates, body mass and height), without the laboratory position
and heading of the pelvis; the first Camargo experiment used @nFeatOne{}, including the pelvis rotation and laboratory
position. Models: an MLP; MLP + physics layer, where the network predicts
the six-component wrench at the right foot and a fixed rigid-body layer gives $\tau = \tau_0 + B(q)\,w$ ($\tau_0$: the
moments without ground contact, $B(q)$: the wrench-to-joint map); MLP + physics inputs ($\tau_0$ and $B(q)$ appended to
the inputs); a temporal convolutional net (TCN) on a centred @tcnWindow{}-frame window (receptive field @rfCam{} frames,
@rfCamSec{}\,s, on Camargo and @rfDim{} frames, @rfDimSec{}\,s, on Dimitrov); gradient boosting and kernel ridge.

\paragraph{Earlier experiments.}
Every model was trained on level-ground trials only and tested on all ramp (primary) and stair (secondary) trials; the
level-ground frames of four Camargo and two Dimitrov participants formed the validation set, so @seenCam{} Camargo and
@seenDim{} Dimitrov test participants were seen in training. Networks were trained with AdamW and early stopping on
validation RMSE; per model a grid was trained with seed 0, the best configuration was trained with two more seeds, and
the data-only model with the lowest validation RMSE, on both datasets the TCN, is the comparator. Outcome: RMSE pooled
over joints and test frames, squared errors averaged over seeds, compared by ratios with a 95\,\% paired participant
bootstrap interval that keeps the networks fixed; the overview table also resamples the seeds (or draws). Success rule,
fixed before any run: ratio at most 0.90 with an interval excluding 1. Designs were dated before their runs, and these
intervals are not adjusted for multiplicity. The training-size sweep, the physics inputs, the transfer and the stair
analysis were exploratory follow-ups.

\paragraph{Matched experiment.}
Camargo, @nSubjCam{} participants, @mFolds{} subject-disjoint folds of 2 test, 4 validation and 16 training
participants; every participant is tested once and never trained on. Eight tuned arms: MLP, MLP + physics layer, MLP +
physics inputs ($\tau_0$, $B(q)$), MLP + segment properties of the scaled model, and the same four with the TCN.
Training on level-ground trials; tests on ramps (primary), stairs and the unseen participants' level-ground trials
(secondary). Every arm has a four-configuration grid and the same budget in training rows; per fold and arm the
configuration with the lowest validation RMSE of seed 0 was selected and trained with seeds 1 and 2. Squared errors are
averaged over the three seeds; intervals resample participants and, per fold, two of the three seeds with replacement
(@nBootFollowup{} resamples) and are read at the contrast's Holm level within four families, each at familywise 0.05:
primary (2 contrasts), stairs (2), information and segment controls (4), degradation and level ground (4); no error
rate covers the families together. Diversity and volume: 2, 4, 8 and 16 training participants at @mVol{} rows and 4, 8
and 16 with all their rows (seed 1; intervals over folds, descriptive). The design was frozen with a hash record before
any run, and the test data were read once, in a single final evaluation.
"""
APPENDIX_TEMPLATE = r"""% PINN_appendix.tex: generated by paper/scripts/build_pinn_chapter.py on @stamp@. Do not edit by hand; edit the
% template in that script. Supplementary details of PINN_experiments.tex and PINN_methodology.tex; it refers to their
% labels, so input it in the same document (e.g. \input{PINN_appendix} in the thesis appendix). Every number was read
% from the project's result files. Requires \usepackage{graphicx} and \usepackage{amsmath}.
\subsection{Supplementary details of the PINN experiments}\label{app:pinn_supplement}
This part holds the details of Section~\ref{sec:pinn_experiments} and of the methodology
(Section~\ref{sec:pinn_methodology}) that are not part of the main argument: the full matched design, further matched
results and robustness checks, the earlier experiments in full, the stair analysis, and the experiment records. Model
names, labels (primary, secondary, blind, re-test, exploratory, descriptive) and table marks are those of the main text.

\subsubsection{Matched design and statistics}\label{app:pinn_design}
The matched experiment (Section~\ref{sec:pinn_matched}) answers the review of an earlier version of this chapter point
by point: (i)~both architectures get the same physics output layer (TCN + physics layer against the TCN, MLP + physics
layer against the MLP) with identical grids, training budgets, seeds and selection; (ii)~direct models given $\tau_0$ and
$B(q)$ as inputs separate the layer's structure from the information it supplies; (iii)~direct models given the segment
properties of the scaled model form a segment-property control; (iv)~in @mFolds{} subject-disjoint folds every
participant is tested once and never trained on, also on their level-ground trials (in-distribution); (v)~absolute and
per-joint RMSE; (vi)~labels and a Holm correction within families; (vii)~participant diversity and training volume
varied separately; (viii)~the stair excess located with the measured wrenches.

In the earlier experiments the 95\,\% interval resamples participants with the networks fixed (@nBootGates{} resamples
for the pre-specified gates and the force-balance experiment, @nBootFollowup{} otherwise) and is not adjusted for
multiplicity; @seenCam{} Camargo and @seenDim{} Dimitrov test participants contributed level-ground trials to training,
and the success rule was a ratio of at most 0.90 with an interval excluding 1.

\subsubsection{Matched experiment: further results}\label{app:pinn_matched}
\paragraph{Absolute and per-joint RMSE (exploratory).} Table~\ref{app:pinn_matched_rmse} gives the absolute test RMSE
beside the ratios of Figure~\ref{fig:pinn_matched}. On ramps the pooled RMSE was @mRGBRamps{} (TCN + physics layer)
against @mRGRamps{} (TCN) and @mRBRamps{} (MLP + physics layer) against @mRARamps{}\,N\,m/kg (MLP); on stairs
@mRGBStairs{} against @mRGStairs{} and @mRBStairs{} against @mRAStairs{}; on the level-ground trials of the unseen
participants @mRGBLev{} against @mRGLev{} and @mRBLev{} against @mRALev{}. Per joint on ramps (exploratory, 95\,\%) the
gain lies at the hip (TCN pair @mJTHip{}, MLP pair @mJMHip{}) and the knee (@mJTKnee{}, @mJMKnee{}); the ankle showed no
detectable difference (@mJTAnkle{}, @mJMAnkle{}).

\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Matched experiment: test RMSE (N\,m/kg) on the 22 participants never seen in training, pooled over the three
joints and per joint, squared errors averaged over three seeds, out-of-fold (each participant predicted by models not
trained on them). Level ground: their treadmill and level-ground trials (in-distribution). Exploratory (absolute values),
beside the ratios of Figure~\ref{fig:pinn_matched}. From the matched experiment's file eval\_matched.json.}
\label{app:pinn_matched_rmse}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{l rrrr rrrr rrrr}
\hline
 & \multicolumn{4}{c}{Level ground} & \multicolumn{4}{c}{Ramps} & \multicolumn{4}{c}{Stairs} \\
Model & pooled & hip & knee & ankle & pooled & hip & knee & ankle & pooled & hip & knee & ankle \\
\hline
@mAbsRows@
\hline
\end{tabular}}
\end{table}

\paragraph{Robustness (descriptive).} The ramp ratio of the physics model to the direct model was below 1 in
@mConsOne{} (TCN pair, P1) and @mConsTwo{} (MLP pair, P2) of the @nSubjCam{} participants, and the stair ratio of the
TCN pair (S1) above 1 in @mConsSOne{} of @nSubjCam{}. Leaving out one fold at a time gave @mLofoLo{} to @mLofoHi{} for
P1.

\paragraph{Costs (exploratory).} On ramps the MLP + physics layer had an RMSE of @mRBRamps{} and the TCN of
@mRGRamps{}\,N\,m/kg; no register contrast compares this pair. Over the @mNRuns{} training runs per model, the median
training time per run was @mSecB{}\,s for the MLP + physics layer, @mSecG{}\,s for the TCN and @mSecGB{}\,s for the TCN +
physics layer, and the median parameter count @mParB{} against @mParG{} for the TCN.

\paragraph{Information and segment controls.} The ratios S3 and S4 (Section~\ref{sec:pinn_matched}) are not the size of
a structure effect: in exploratory contrasts (95\,\%) the direct models given $\tau_0$ and $B(q)$ had higher ramp error
than the plain direct models (MLP @mDA{}, TCN @mGdG{}), and the MLP + physics inputs had its best validation check at
the first check in @mDFirst{} of @mDSel{} folds (seed 0). The @mSegCols{} segment columns have rank @mSegRank{} and
@mSegDistinct{} distinct rows, so they act as participant identifiers, and $\tau_0$ and $B(q)$ also carry each
participant's anatomy. In exploratory contrasts (95\,\%) the physics layer also had lower ramp error than these
segment-informed models (TCN @mGbGs{}, MLP @mBAs{}), and for the MLP only, permuting the segment properties among the
training participants showed no detectable difference (@mAspAs{}).

\paragraph{Degradation factors (exploratory).} From level ground to ramps the RMSE of the same unseen participants grew
by a factor of @mDegG{} for the TCN and @mDegGB{} for the TCN + physics layer, and @mDegA{} and @mDegB{} for the MLP pair;
S7 and S8 are the ratios of these factors.

\paragraph{Diversity and volume cells.} The cells with fewer than 16 participants use the 16-participant input
normalisation of their fold, and the TCN also sees unlabelled neighbouring frames of the selected trials through its
receptive field.

\subsubsection{Earlier experiments}\label{app:pinn_earlier}
These are the earlier blocks of Table~\ref{tab:pinn_results} (Section~\ref{sec:pinn_earlier}), with most test
participants seen in training.

\paragraph{Physics layer against data-only models.} On Camargo ramps (pre-specified) the RMSE of the MLP + physics layer
was @bgCamRamps{} times that of the TCN (resampling the three seeds as well: @seedCamRamps{}), which meets the success
rule but not its stricter reading (upper bound below 0.90), and @kFourCam{} times that of an MLP of matched size
(@seedBabRamps{} with the seeds resampled). The gain lies at the hip (@pjHip{}) and the knee (@pjKnee{}); the ankle goes
the other way (@pjAnkle{}; per joint with @nBootFollowup{} resamples). The pooled RMSE was @rmseBRamps{} against
@rmseGRamps{}\,N\,m/kg (Table~\ref{app:pinn_abs_rmse}). On Camargo stairs (pre-specified secondary) the MLP + physics
layer was worse, @bgCamStairs{} against the TCN (@rmseBStairs{} against @rmseGStairs{}\,N\,m/kg) and @babCamStairs{}
against the MLP of matched size, but with the seeds resampled both intervals cover 1 (@seedCamStairs{},
@seedBabStairs{}). The first Camargo experiment, trained on all four conditions (ramps up to 12.4$^{\circ}$, stairs up to
6\,in) of 18 participants with @nFeatOne{} features including the pelvis's laboratory position and heading, and tested on
the 18$^{\circ}$ ramp and 7\,in stairs of all 22, found no detectable difference (@bgInDist{}).

Two outcomes were pre-specified after the stair result was known (Amendment A10): with the whole-body force balance
enforced on the predicted wrench at inference the stair error was larger (@aTenFull{}), and a fitted partial correction
showed no detectable difference (@aTenFit{}). On Dimitrov the MLP + physics layer had higher RMSE than the TCN on ramps
(@bgDimRamps{}, pre-specified) and stairs (@bgDimStairs{}), and than the MLP of matched size (@kFourDim{}, with the seeds
resampled @seedBabDimRamps{}; @babDimStairs{}); given the kill criterion these numbers are inconclusive.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/fig_pinn_ratio_pair.pdf}
\caption{Earlier experiments. Left: RMSE of MLP + physics layer divided by that of the TCN, trained on level-ground
trials (ramps pre-specified, stairs pre-specified secondary). Right (descriptive): the same ratio on ramps with fewer
training participants; Camargo exploratory (1, 2, 4 and 9 participants, three draws each; 18 = the main runs), Dimitrov
a pre-specified secondary outcome of the Dimitrov experiment (its S4, not the matched S4). Participant count, training
frames and the number of test participants seen in training change together. Dimitrov 2023: kill criterion fired,
inconclusive.}
\label{app:pinn_ratio}
\end{figure}

\begin{table}[htbp]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{Earlier experiments: test and validation RMSE (N\,m/kg), pooled over the three joints and per joint, three
seeds pooled. Validation: the participants never seen in training (Camargo 4, Dimitrov 2). Ramps and stairs: all
participants (Camargo 22 = 18 seen on level-ground trials in training + 4 never seen; Dimitrov 10 = 8 + 2). MLP, matched
size: the MLP at the width, depth and learning rate selected for MLP + physics layer. The $\tau_0$ rows are exploratory;
the two balance rows post-process the MLP + physics layer predictions with measured contact states. In the first
experiment ramps and stairs at lower inclines and heights were also in training. $^{a}$ Validation value of the
leave-one-participant-out fit; the blend itself is fitted on the validation frames. Rows: the models compared in the
earlier blocks of Table~\ref{tab:pinn_results}, plus the plain MLP (Camargo, Dimitrov) and the MLP + physics inputs
(Camargo) for reference; all models are in exp\_revision/tables/tables\_abs\_rmse.tex. From
exp\_revision/tables/tables.json (@absStamp@).}
\label{app:pinn_abs_rmse}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{l r rrrr rrrr}
\hline
 & Valid. & \multicolumn{4}{c}{Ramps} & \multicolumn{4}{c}{Stairs} \\
Model & pooled & pooled & hip & knee & ankle & pooled & hip & knee & ankle \\
\hline
@absRows@
\end{tabular}}
\end{table}

\paragraph{Training size (exploratory).} In the earlier sweep the Camargo ramp ratio was @lowOne{}, @lowTwo{},
@lowFour{}, @lowNine{} and @lowFull{} at 1, 2, 4, 9 and 18 training participants, i.e.\ below 1 only at 9 and 18
(Figure~\ref{app:pinn_ratio}, right). The 1-participant value is not consistent across the three draws (@lowDraws{};
resampling the draws as well gives @seedLowOne{}) and is @lowNeverOne{} on the @nNeverLow{} participants no model was
trained on. Participant count, training volume (@framesOneLo{}--@framesOneHi{} million frames per draw at 1
participant, @framesFull{} million at 18) and the number of test participants seen in training (@seenOne{} and
@seenFull{} of @nSubjCam{}) change together, so the sweep does not show which of them the ratio depends on. On Dimitrov
(kill criterion fired) no training size shows a detectable advantage. The matched experiment separates diversity from
volume (Section~\ref{sec:pinn_matched}).

\paragraph{Physics quantities as inputs (exploratory).} The TCN given $\tau_0$ alone had lower RMSE than the TCN on
Camargo ramps (@physCamRampsTau{}; with seeds resampled @seedTauR{}) and stairs (@physCamStairsTau{}). Given $B(q)$ as
well, it had higher ramp error (@physCamRampsAll{}) and lower stair error (@physCamStairsAll{}; with seeds resampled
@seedAllS{}); the experiment's pre-specified main hypothesis, this ratio below 1 on the stairs of both datasets, was met
(Dimitrov stairs @physDimStairsAll{}). On Dimitrov (kill criterion fired) the other variants gave mixed results
(Figure~\ref{app:pinn_inputs}, left).

\paragraph{Transfer between laboratories (exploratory).} On the other dataset's ramps the MLP + physics layer showed no
detectable difference from the TCN from Camargo to Dimitrov (@trCtoD{}) and higher RMSE from Dimitrov to Camargo
(@trDtoC{}; with seeds resampled @seedTrDC{}). Its loss relative to a model of its type trained on the target, divided
by that of the TCN, was @pbgCtoD{} from Camargo to Dimitrov and @pbgDtoC{} from Dimitrov to Camargo
(Figure~\ref{app:pinn_inputs}, right). The target-trained references had seen most test participants on level-ground
trials, so the loss mixes new participants with a new laboratory.

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/fig_pinn_inputs_transfer.pdf}
\caption{Exploratory. Left: the TCN given physics quantities as extra inputs, relative to the plain TCN. Right: each
model trained on the level-ground trials of one dataset and applied to the ramps of the other, divided by the RMSE of the
model of that type trained on the target dataset (at the target dataset's selected configuration). Dimitrov 2023: kill
criterion fired, inconclusive.}
\label{app:pinn_inputs}
\end{figure}

\paragraph{Training curves (descriptive).} In the earlier Camargo runs the validation RMSE of the TCN lies below that of
the three MLP models at all @nCommonEpCam{} epochs they all reach (seed means at the last common epoch: MLP
@valMeanCommonCamA{}, MLP + physics layer @valMeanCommonCamB{}, MLP + physics inputs @valMeanCommonCamD{}, TCN
@valMeanCommonCamG{}\,N\,m/kg; Figure~\ref{app:pinn_train}); the MLP's validation RMSE was lowest at epoch 1 in all
three seeds.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.8\linewidth]{figures/fig_train_curves.pdf}
\caption{Earlier experiments: training RMSE (top, logarithmic axis) and validation RMSE (bottom) per epoch; line: mean
over three seeds, band: their range. The weights of the epoch with the lowest validation RMSE were used on the test
trials. Descriptive. Dimitrov 2023: kill criterion fired.}
\label{app:pinn_train}
\end{figure}

\subsubsection{Where the physics layer loses on stairs}\label{app:pinn_stairs}
This analysis is exploratory, done after unblinding (Amendment A13), on the stored predictions of the earlier Camargo
level-ground experiment without new training. The stair excess of the MLP + physics layer over the TCN lies in early
stance (Figure~\ref{app:pinn_stance}): the loading third of each contact carries @fShareEarly{}\,\% of the difference in
squared error over all stair frames and swing $@fShareSwing{}$\,\% (@fSwingStairs{} in swing); these are shares of a
total to which the phases contribute with opposite signs, which the matched analysis calls not defined, so they are not
compared with it. In the loading third the ratio is @fEarlyStairs{}; on stair ascent @fEarlyAsc{} (@fRmseBAsc{} against
@fRmseGAsc{}\,N\,m/kg, and higher in mid and late stance as well), on stair descent @fEarlyDesc{} (lower in mid and late
stance).

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/fig_pinn_stance_stairs.pdf}
\caption{Earlier level-ground experiment: moment RMSE (pooled over hip, knee and ankle) in 10\,\% bins of right-foot
stance, Camargo 2021, 22 participants. Grey line: the MLP + physics layer on level walking (the walking frames of the
level-ground trials) of the 4 participants never seen in training. Exploratory, post hoc (Amendment A13).}
\label{app:pinn_stance}
\end{figure}

The MLP + physics layer's error is exactly $B(q)\,(\hat w - w)$, so it splits into the six wrench components. In early
stance on the stairs it lies along $M_z$, the sagittal moment of the plate force about the heel (roughly the vertical
force times the forward distance of the centre of pressure): the share of $M_z$ is @fMzShareAsc{} on ascent and
@fMzShareDesc{} on descent; a share above 1 means that the other components partly cancel it. The $M_z$ column of $B(q)$
has a similar size at the three joints (@fBgMin{} to @fBgMax{}\,N\,m/kg per body weight times metre), so an error along
it shifts the hip, knee and ankle moments together. The measured early-stance $M_z$ was @fMzPlAsc{} (ascent) and
@fMzPlDesc{} (descent) body weight times metre against @fMzPlLev{} on level walking, while the MLP + physics layer's
implied $M_z$ stayed near its level-walking value (@fMzBAsc{}, @fMzBDesc{}, @fMzBLev{}); the median forward offset of the
plate force in the loading third was @fOffAsc{} and @fOffDesc{}\,m on the stairs against @fOffTrain{}\,m in training,
i.e.\ the centre of pressure lies further forward than in training. As the wrench is not identified, these numbers give
the direction of the remaining error, not a force estimate. Hypotheses, not tested: (H-a) trained on level-ground
trials, the network learned a heel-strike loading pattern with a small early $M_z$ and keeps it when stairs load the
forefoot or midfoot; (H-b) the data-only models do not route their error through one direction shared by the three
joints. On the 4 participants never seen in training the stair ratio over all frames was @fNeverStairs{}
(descriptive).

\paragraph{Matched experiment (exploratory, not blind).} The analysis was written into the matched design with the
A13 result known. On stairs the RMSE ratio of the TCN + physics layer to the TCN was @wTAscSt{} (ascent) and @wTDescSt{}
(descent) in stance against @wTAscSw{} and @wTDescSw{} in swing; for the MLP pair @wMAscSt{} and @wMDescSt{} against
@wMAscSw{} and @wMDescSw{}, with a 95\,\% interval of its stance excess covering 0, in line with S2. The excess was
largest in the early third of contact on stair ascent (RMSE ratio: TCN pair @wTAscEa{}; MLP pair @wMAscEa{}) and, for the
MLP pair, on stair descent (RMSE ratio @wMDescEa{}); the TCN pair's descent excess was largest in the late third (RMSE
ratio @wTDescLa{}, early @wTDescEa{}); the same ordering holds for the excess squared error per frame. This agrees with
A13 on ascent; it locates the excess and does not explain it. Two hypotheses of the matched design were not supported
descriptively: that the stair-ascent excess per frame is larger in single than in double support (difference TCN pair
@wHwTwoT{}, MLP pair @wHwTwoM{}, 95\,\%), and that the force part of the error exceeds the moment part at the hip and
knee on stair ascent (for both physics models the moment part was larger). The design's early-stance $M_z$ share is a
different quantity from the A13 share above and is not compared with it.

\subsubsection{Methodology details}\label{app:pinn_methods}
\paragraph{Earlier experiments.} The level-ground trials were, on Camargo, treadmill and level-ground circuits with
standing and turns and, on Dimitrov, walking, side-stepping and sit--stand--walk tasks. The first Camargo experiment
trained on treadmill, level-ground, ramp (5.2 to 12.4 degrees) and stair (4 to 6 inches) trials of 18 participants and
tested on the 18-degree ramp and 7-inch stairs of all 22. Early stopping used patience 10 and at most 60 epochs on
Camargo, 30 and 600 on Dimitrov; seed 0 served selection and evaluation. The paired participant bootstrap used
@nBootGates{} resamples for the pre-specified gates and the force-balance experiment and @nBootFollowup{} otherwise; the
overview table's seed-or-draw intervals @nBootFollowup{}.

\paragraph{Matched experiment.} The segment properties are the @mSegCols{} varying mass, centre-of-mass, inertia,
joint-offset and knee-scaling parameters of the scaled model (rank @mSegRank{}, @mSegDistinct{} distinct rows, so they
act as participant identifiers); an MLP with segment properties permuted among the training participants is
exploratory. Grids: MLP width 256 or 512, depth 3 or 4; TCN 64 or 128 channels, learning rate $10^{-3}$ or
$3\cdot10^{-4}$; chosen after the validation selections of the earlier experiments. Budget: a validation check every
@mRowsCheck{} rows, patience @mPatience{} checks, at most @mMaxChecks{}. S3 and S4 tie and are both read at @mTie{}. The
diversity cells use the fold's 16-participant input normalisation. The design was frozen with a hash record at
@mFreezeUtc{} before any run, with @mNAmend{} dated amendments before the test data were read (M1 @mMOne{}, M2
@mMTwo{}); the record is a local file and not independently verifiable. Cost tier @mTier{} (the full plan); the pre-run
checks K1a, K1b and the K1 projection passed; no model was removed under K3; the K4 data check flagged the TCN's
validation RMSE in fold @mKFourFold{} (validation participants with larger moment variance, no defect found, not
rerun). Models were trained and selected on validation data only, and the test data were read once, in a single final
evaluation at @mFirstRead{}. Training ran on LUMI: @mGcdh{} GCD-hours and @mKwh{} kWh (sacct ledger).

\paragraph{Follow-up experiments.} Exploratory, after unblinding: a training-size sweep on Camargo (1, 2, 4, 9
participants, three draws each, seeded by the draw, plus the full 18), $\tau_0$ and $B(q)$ as extra inputs,
cross-laboratory transfer (target standardisation), and the stair failure analysis. The Dimitrov training-size curve (1,
2, 4 participants, plus the full 8) is a pre-specified secondary outcome of the Dimitrov experiment (Dimitrov S4). The
force-balance experiment (inference only) has two primary outcomes fixed after the main Camargo test data had been read.
The earlier experiments ran on LUMI (AMD MI250X GPUs), @gcdHours{} GCD-hours in all.
"""
mtex = fill(METHOD_TEMPLATE)
atex = fill(APPENDIX_TEMPLATE)
# ---- split of 2026-11-09: main chapter / methodology / appendix. The wording guard and the "of N" check cover all
# three files; every computed value is printed in at least one of them; the main file and the methodology compile alone.
for _t, _what in ((tex, 'PINN_experiments.tex'), (mtex, 'PINN_methodology.tex'), (atex, 'PINN_appendix.tex')):
    wording(_t, _what)
    assert not re.search(r'\b(\d+) of (\d+) of \2\b', _t), ('doubled "of N" (seenCam already contains "of 22")', _what)
    assert 'of 22 of 22' not in _t, _what
_PH = re.compile(r'@([a-zA-Z]+)(?:\{\}|@)')
_printed = set(_PH.findall(TEMPLATE)) | set(_PH.findall(METHOD_TEMPLATE)) | set(_PH.findall(APPENDIX_TEMPLATE))
# computed but not printed, as before the split (cross-check values; the wrench mid/late thirds and the TCN + physics
# layer parameter count are filled by loops whose other members are printed)
assert PUT - _printed == {'lowCamOne', 'lowCamFull', 'nDagger', 'nNeverCam', 'nSeenCam', 'mParGB', 'wMAscLa', 'wMAscMi',
                          'wMDescLa', 'wMDescMi', 'wTAscLa', 'wTAscMi', 'wTDescMi'}, sorted(PUT - _printed)
_lab = {_n: set(re.findall(r'\\label\{([^}]+)\}', _t)) for _n, _t in (('main', tex), ('meth', mtex), ('app', atex))}
_ref = {_n: set(re.findall(r'\\ref\{([^}]+)\}', _t)) for _n, _t in (('main', tex), ('meth', mtex), ('app', atex))}
assert _ref['main'] <= _lab['main'], sorted(_ref['main'] - _lab['main'])      # main compiles alone; no \ref to app: labels
assert _ref['meth'] <= _lab['meth'], sorted(_ref['meth'] - _lab['meth'])
assert _ref['app'] <= _lab['main'] | _lab['meth'] | _lab['app'], sorted(_ref['app'] - _lab['main'] - _lab['meth'] - _lab['app'])
assert all(_l.startswith('app:pinn_') for _l in _lab['app']), _lab['app']
assert not (_lab['app'] & (_lab['main'] | _lab['meth']))
assert 'supplementary details' in tex
# main-text short form of the stair analysis: the measured early-stance M_z was larger on the stairs than on level walking
assert float(VAL['fMzPlAsc']) > float(VAL['fMzPlLev']) and float(VAL['fMzPlDesc']) > float(VAL['fMzPlLev'])
with open(os.path.join(OUT, 'PINN_experiments.tex'), 'w') as f:   # written only after the checks of all three files
    f.write(tex)
with open(os.path.join(OUT, 'PINN_methodology.tex'), 'w') as f:
    f.write(mtex)
with open(os.path.join(OUT, 'PINN_appendix.tex'), 'w') as f:
    f.write(atex)
with open(os.path.join(OUT, 'test_method.tex'), 'w') as f:
    f.write(r"""% Test wrapper only: compiles PINN_methodology.tex alone to check its length.
\ifdefined\ptsize\else\def\ptsize{11pt}\fi
\documentclass[\ptsize,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage[hidelinks]{hyperref}
\begin{document}
\section{PINN Experiments}
\input{PINN_methodology}
\end{document}
""")
with open(os.path.join(OUT, 'test_appendix.tex'), 'w') as f:
    f.write(r"""% Test wrapper only: inputs PINN_experiments.tex, PINN_methodology.tex and PINN_appendix.tex in one document so that
% the appendix's references to the chapter and the methodology resolve. The appendix starts on a new page; its length
% is the page count from the label testappendixstart to the end.
\ifdefined\ptsize\else\def\ptsize{11pt}\fi
\documentclass[\ptsize,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2.5cm]{geometry}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage[hidelinks]{hyperref}
\begin{document}
\section{PINN Experiments}
\input{PINN_experiments}
\input{PINN_methodology}
\clearpage
\appendix
\section{Supplementary material}\label{testappendixstart}
\input{PINN_appendix}
\end{document}
""")
# the raw-text introduction is hand-written; check its wording and that it names the dataset sizes of the chapter
with open(os.path.join(OUT, 'introduction_draft.txt')) as f:
    intro = f.read()
wording(intro, 'introduction_draft.txt')
assert f"{VAL['nSubjCam']} " in intro and f"{VAL['nSubjDim']} " in intro, 'introduction: dataset sizes'
# the introduction's 'about a tenth of the TCN's training time per run' (exploratory costs, median seconds per run)
assert "about a tenth of the TCN's training time per run" in intro and 0.08 < int(VAL['mSecB']) / int(VAL['mSecG']) < 0.12
print('methodology written; words in text:', len(re.sub(r'\\[a-zA-Z]+|[{}%]', ' ', mtex).split()))
print('chapter written; words in text:', len(re.sub(r'\\[a-zA-Z]+|[{}%]', ' ', tex).split()))
print('appendix written; words in text:', len(re.sub(r'\\[a-zA-Z]+|[{}%]', ' ', atex).split()))
print('daggers in the overview table:', VAL['nDagger'])
