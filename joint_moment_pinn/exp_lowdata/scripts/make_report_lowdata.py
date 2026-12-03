#!/usr/bin/env python3
"""Generate exp_lowdata/results/REPORT_lowdata.md from exp_lowdata/results/eval_files/lowdata.json (evaluate_lowdata.py),
results/figures/figures.json (plots_lowdata.py), eval_files/sacct.txt and eval_files/unblind_time.txt, plus the prior-result
files named in exp_common/reportcommon.py (A7 gates.json, Step-24 gates_final.json and secondary.json, regression_test.txt),
the LUMI job logs of the sacct jobs (exp_common/lumi_logs/, read as text) and eval_files/code_sha256.txt.
Every number is formatted from those files; nothing is written when the wording scan fails.
Run: python3 -I -B exp_lowdata/scripts/make_report_lowdata.py [--json ..] [--figs ..] [--sacct ..] [--unblind ..] [--out ..] [--check TEXT]
"""
import argparse, collections, glob, os, re, sys
from datetime import datetime, timezone
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, '..', '..', 'exp_common')))
import reportcommon as RC  # noqa: E402
from reportcommon import f, ci, cell, rci, table, J, read_code  # noqa: E402

EXP = os.path.normpath(os.path.join(HERE, '..'))
EV = os.path.join(EXP, 'results', 'eval_files')
LIMIT_GCD_H = 4.0            # exp_lowdata/PRE_SPEC.md, "Compute, energy and limits"
TIME_LIMITS = '`-t 00:30:00` for the MLP/E chunks (array tasks 0-6) and `-t 01:30:00` for the G chunks (array tasks 7-10)'  # note item 15
MAIN_PAIRS = ['B/G', 'D/G', 'B/A@B']
LEGEND = ('reading codes: lower / higher = the 95 % CI is below / above 1; n.d. = no detectable difference (CI covers 1); '
          '* = not consistent across draws (not all three per-draw CIs point the same way as the pooled reading); '
          'two-subject cells print the two per-subject values and are not read')


def sizes_of(ps):
    ks = set()
    for arm in ps.get('rmse', {}).values():
        ks |= set(arm)
    return sorted(ks, key=int)


def seen_label(D, sp, k):
    s = (D['per_split'][sp].get('seen_in_training') or {}).get(str(k)) or {}
    ns = sorted({v['n_seen'] for v in s.values()})
    nsplit = sorted({v['n_split_subjects'] for v in s.values()})
    if not ns:
        return f'k = {k}'
    return f'k = {k} (seen {"/".join(str(n) for n in ns)} of {nsplit[0]})'


def arm_name(a):
    return f'{a} ({RC.ARMDESC.get(a, "")})'


NOT_READ = 'not read (two subjects)'


def dc(r):
    r = r or {}
    d = r.get('draw_consistency')
    if r.get('ci_read', True) is False or (d and (d.get('ci_read') is False or d.get('n_below') is None)):
        return NOT_READ
    if not d:
        return 'n/a'
    return f"{d['n_below']}/{d['n_cover']}/{d['n_above']}"


def incomplete(r, parent=None):
    src = parent if parent is not None else r
    if not src or src.get('complete', True):
        return ''
    note = src.get('note')
    if isinstance(note, str) and note.startswith('incomplete'):
        return ' ' + note
    return f" incomplete ({len(src.get('draws') or src.get('draws_k') or [])} of 3 draws)"


def rmse_tables(D, sp, arms, sizes):
    ps = D['per_split'][sp]
    head = ['arm'] + [seen_label(D, sp, k) for k in sizes]
    rows = []
    for a in arms:
        rows.append([a] + [cell(ps['rmse'].get(a, {}).get(str(k))) + incomplete(ps['rmse'].get(a, {}).get(str(k))) for k in sizes])
    nt_rows = []
    for a in arms:
        nt_rows.append([a] + [cell((ps['rmse'].get(a, {}).get(str(k)) or {}).get('never_trained')) + incomplete(None, ps['rmse'].get(a, {}).get(str(k)))
                              for k in sizes])
    return table(head, rows), table(['arm'] + [f'k = {k}' for k in sizes], nt_rows)


def ratio_table(ps, pairs, sizes, never=False):
    head = ['ratio'] + [f'k = {k}' for k in sizes]
    rows = []
    for p in pairs:
        row = [p]
        for k in sizes:
            r0 = ps['ratios'].get(p, {}).get(str(k))
            r = (r0 or {}).get('never_trained') if never else r0
            row.append('n/a' if not r or 'ratio' not in r else f'{cell(r)} {read_code(r)}{incomplete(r, r0 if never else None)}')
        rows.append(row)
    return table(head, rows)


def detail_table(ps, pairs, sizes):
    head = ['ratio', 'k', 'pooled ratio [95 % CI]', 'reading', 'draws below/cover/above 1', 'never-trained subset', 'reading (never-trained)',
            'draws (never-trained)', 'runs']
    rows = []
    for p in pairs:
        for k in sizes:
            r = ps['ratios'].get(p, {}).get(str(k))
            if not r or 'ratio' not in r:
                rows.append([p, k, 'n/a', 'n/a', 'n/a', 'n/a', 'n/a', 'n/a', ''])
                continue
            nt = r.get('never_trained') or {}
            rows.append([p, k, cell(r), (r.get('reading_qualified') or r.get('reading') or '') if r.get('ci_read', True) else 'not read (two subjects)',
                         dc(r), cell(nt), (nt.get('reading_qualified') or nt.get('reading') or 'n/a') if nt.get('ci_read', True) else 'not read (two subjects)',
                         dc(nt), f"{'complete' if r.get('complete', True) else 'incomplete'} ({len(r.get('draws') or [])} draws)"])
    return table(head, rows)


def interaction_table(ps, pairs, sizes, full, never=False):
    ks = [k for k in sizes if int(k) != int(full)]
    head = ['ratio'] + [f'I_{k} = (ratio at {k}) / (ratio at {full})' for k in ks]
    rows = []
    for p in pairs:
        row = [p]
        for k in ks:
            r0 = (ps.get('interaction') or {}).get(p, {}).get(str(k))
            r = (r0 or {}).get('never_trained') if never else r0
            row.append('n/a' if not r or 'ratio' not in r else f'{cell(r)} {read_code(r)}{incomplete(r, r0 if never else None)}')
        rows.append(row)
    return table(head, rows)


def per_draw_table(ps, pair, sizes, tsub):
    head = ['k', 'draw (= seed)', 'training subjects', 'ratio [95 % CI]', 'reading', 'runs']
    rows = []
    for k in sizes:
        r = ps['ratios'].get(pair, {}).get(str(k)) or {}
        for j, d in sorted((r.get('per_draw') or {}).items()):
            rows.append([k, j, ', '.join(tsub.get(f'{k}/{j}') or []), cell(d) if d.get('ci_read', True) else cell(d),
                         (d.get('reading') or '') if d.get('ci_read', True) else 'not read (two subjects)', ', '.join(d.get('runs') or [])])
    return table(head, rows)


def stop_table(D, arms, sizes):
    per = D['stop_reasons']['per_arm_size']
    head = ['arm'] + [f'k = {k}' for k in sizes]
    rows = []
    for a in arms:
        row = [a]
        for k in sizes:
            e = per.get(a, {}).get(str(k))
            if not e:
                row.append('n/a')
            else:
                caps = [m for m in (e['max_epochs'] if isinstance(e['max_epochs'], list) else [e['max_epochs']]) if m is not None]
                row.append(f"{e['n_max_epochs']} of {e['n_runs']} (max_epochs {', '.join(str(m) for m in caps) if caps else 'n/a, no training loop'})")
        rows.append(row)
    return table(head, rows)


def runs_summary(D, arms, sizes):
    import statistics
    head = ['arm', 'k', 'runs', 'parameters', 'train frames', 'mean best epoch', 'mean epochs run', 'mean train s', 'stop reasons', 'capped']
    rows = []
    for a in arms:
        for k in sizes:
            rs = [r for r in D['runs_table'] if r['arm'] == a and int(r['size']) == int(k)]
            if not rs:
                continue
            def mean(key):
                v = [r[key] for r in rs if isinstance(r.get(key), (int, float))]
                return f(statistics.mean(v), 1) if v else 'n/a'
            rows.append([a, k, len(rs), ', '.join(sorted({str(r.get('n_params')) for r in rs})), ', '.join(sorted({str(r.get('n_train_frames')) for r in rs})),
                         mean('best_epoch'), mean('epochs_run'), mean('train_seconds'), ', '.join(sorted({str(r.get('stop_reason') or 'n/a (no training loop)') for r in rs})),
                         sum(1 for r in rs if r.get('capped'))])
    return table(head, rows)


def kf(v):
    return 'n/a' if v is None else ('yes' if v is True else 'no' if v is False else str(v))


def reach_table(ps, arms):
    head = ['arm', "first k whose RMSE CI lower bound is at or below G's full-data RMSE (pooled)", 'per draw', 'consistent across draws',
            'never-trained subset (pooled)', 'per draw (never-trained)', 'consistent across draws (never-trained)']
    rows = []

    def draws(d):
        return ', '.join(f'draw {j}: {kf(v)}' for j, v in sorted((d or {}).items())) or 'n/a'
    for a in arms:
        r = (ps.get('reach') or {}).get(a)
        if not r:
            continue
        if r.get('not_read') or r.get('ci_read', True) is False:
            pooled = [NOT_READ, NOT_READ, NOT_READ]
        else:
            pooled = [kf(r.get('k')), draws(r.get('per_draw')), kf(r.get('consistent_across_draws'))]
        if r.get('never_trained_not_read'):
            nt = [NOT_READ, NOT_READ, NOT_READ]
        elif r.get('never_trained_ci_read', True) is False:
            nt = ['n/a (no never-trained subjects on this split)', 'n/a', 'n/a']
        else:
            nt = [kf(r.get('never_trained_k')), draws(r.get('never_trained_per_draw')), kf(r.get('never_trained_consistent_across_draws'))]
        rows.append([a + (' (reference)' if r.get('is_reference') else '')] + pooled + nt)
    return table(head, rows)


def slope_table(ps, never=False):
    k1, k2 = ('slope_never_trained', 'ratio_slope_never_trained') if never else ('slope', 'ratio_slope')
    rows = [[a, f(s.get('slope'), 3), f(s.get('intercept'), 3), ', '.join(str(k) for k in s.get('sizes') or []), s.get('note', '')]
            for a, s in sorted((ps.get(k1) or {}).items())]
    rows2 = [[p, f(s.get('slope'), 3), f(s.get('slope_difference'), 3), ', '.join(str(k) for k in s.get('sizes') or [])]
             for p, s in sorted((ps.get(k2) or {}).items())]
    return table(['arm', 'slope of log RMSE on log k', 'intercept', 'sizes', 'note'], rows), table(['ratio', 'slope of log ratio on log k', 'slope(a) - slope(b)', 'sizes'], rows2)


def dataset_section(L, R, name, title, gdim, sacct_note=None):
    w = L.append
    D = R['datasets'][name]
    arms = [a for a in R['arms'] if a in D['arms']]
    full = D['full_size']
    w(f'### {title}\n')
    n_all = max((ps.get('n_subjects') or 0) for ps in D['per_split'].values()) or None
    cav = RC.dim_caveat_lines(gdim, D.get('caveat') or R.get('dimitrov_caveat'), n_subjects=n_all) if name == 'dimitrov' else []
    for s in cav:
        w(f'> {s}\n')
    w(f"Dataset `{os.path.relpath(D['dataset'], RC.PROJECT)}` (created {D['dataset_created']}, split definition version {D.get('split_definition_version')}, "
      f"{D.get('rate_hz')} Hz). {D.get('note', '')}\n")
    w(f"Full training set: {full} subjects ({', '.join(D['train_subjects'])}). Never-trained subjects (the validation subjects, in no "
      f"training set at any size): {', '.join(D['never_trained_subjects'])}.\n")
    w('Arms and configurations (hyperparameters selected at the full training set; the same at every size):\n')
    w(table(['arm', 'model', 'configuration', 'description'], [[a, D['arms'][a]['model'], D['arms'][a]['config_id'], RC.ARMDESC.get(a, '')] for a in arms]))
    w('Runs found per arm and size (draw indices; seed = draw):\n')
    sizes_all = sorted({k for a in D['runs_found'].values() for k in a}, key=int)
    w(table(['arm'] + [f'k = {k}' for k in sizes_all],
            [[a] + [', '.join(str(d) for d in D['runs_found'].get(a, {}).get(k, [])) or 'none' for k in sizes_all] for a in arms]))
    if D.get('skipped'):
        reasons = {}
        for run, why in D['skipped'].items():
            reasons.setdefault(why.split(' (')[0], []).append(run)
        w(f"Skipped run directories: {len(D['skipped'])} (" + '; '.join(f'{len(v)} x "{k}"' for k, v in sorted(reasons.items())) + ').\n')
    tsub = D.get('train_subjects_by_size_draw') or {}
    if tsub:
        w('Training subjects per size and draw:\n')
        w(table(['k / draw', 'subjects'], [[k, ', '.join(v)] for k, v in sorted(tsub.items(), key=lambda kv: (int(kv[0].split('/')[0]), int(kv[0].split('/')[1])))]))
    for sp in R['splits']:
        ps = D['per_split'].get(sp)
        if not ps:
            w(f'#### {RC.SPLIT[sp]}: not evaluated\n')
            continue
        sizes = sizes_of(ps)
        w(f"#### {RC.SPLIT[sp]}: {ps['n_subjects']} subjects, {ps['n_frames']} frames\n")
        nt = ps.get('never_trained') or {}
        for s in cav:
            w(f'> {s}\n')
        if name == 'camargo' and sp == 'val':
            w('> ' + RC.coarse_bootstrap_sentence(nt.get('subjects') or []) + ' ' + RC.EARLY_STOP_LIMIT + '\n')
        w(f"Never-trained subset of this split: {', '.join(nt.get('subjects') or [])} ({nt.get('n_subjects')} subjects, {nt.get('n_frames')} frames"
          f"{'; identical to the full split, so the never-trained tables of this split repeat the full-split tables by construction' if nt.get('identical_to_full_split') else ''}). Comparator G full-data RMSE: "
          f"{f(ps.get('comparator_full_data_rmse'), 4)} (never-trained subset {f(ps.get('comparator_full_data_rmse_never_trained'), 4)}) N m/kg.\n")
        t1, t2 = rmse_tables(D, sp, arms, sizes)
        w('Pooled RMSE (hip, knee, ankle moments, N m/kg; draw-averaged squared errors, subject-bootstrap 95 % CI). Column labels give '
          'the number of this split\'s subjects seen in training at that size (which subjects differ by draw):\n')
        w(t1)
        w('The same on the never-trained subset:\n')
        w(t2)
        w(f'RMSE ratios at equal training-set size (paired subject bootstrap; {LEGEND}):\n')
        w(ratio_table(ps, R['pairs'], sizes))
        w('The same on the never-trained subset:\n')
        w(ratio_table(ps, R['pairs'], sizes, never=True))
        w('All ratios in detail (per-draw CI counts: how many of the three single-draw ratios have a CI below 1 / covering 1 / above 1):\n')
        w(detail_table(ps, [p for p in R['pairs'] if p in ps['ratios']], sizes))
        w(f'Interaction I_k = (ratio at k) / (ratio at the full training set, {full}), one shared paired subject resample; "lower" / "higher" mean '
          'that the ratio is lower / higher at k than at the full set, not that the arm is better or worse than its comparator at k '
          + ('(Q2 reading for B/G on the Camargo ramps, stairs and validation; descriptive for the other pairs):' if name == 'camargo'
             else '(descriptive for every pair: Q2 is a Camargo question; the Dimitrov panel is underpowered, see the caveat above):') + '\n')
        w(interaction_table(ps, [p for p in MAIN_PAIRS if (ps.get('interaction') or {}).get(p)], sizes, full))
        w('The same on the never-trained subset:\n')
        w(interaction_table(ps, [p for p in MAIN_PAIRS if (ps.get('interaction') or {}).get(p)], sizes, full, never=True))
        two_cells = [n for n in (ps.get('n_subjects'), nt.get('n_subjects')) if n is not None and n <= 2]
        if two_cells:
            w('> ' + RC.two_subject_note(nt.get('subjects') or []) + '\n')
        if sp != 'val' or name == 'camargo':
            w('Per-draw B/G ratios (seed = draw; draw and seed vary together):\n')
            w(per_draw_table(ps, 'B/G', sizes, tsub))
        w("Reach: the smallest k at which the lower bound of an arm's RMSE CI is at or below G's full-data RMSE of the same split (the "
          "never-trained columns use G's never-trained full-data RMSE; G reaches its own value at the full set by construction):\n")
        two_here = [lab for lab, n in (('full split', ps.get('n_subjects')), ('never-trained subset', nt.get('n_subjects'))) if n is not None and n <= 2]
        if two_here:
            w(f"With two subjects ({', '.join(nt.get('subjects') or [])}) the CI lower bound is a two-subject range, so the reach is not read on the "
              f"{' or on the '.join(two_here)} of this split (two-subject rule: PRE_SPEC note 2026-11-01T23:56:42Z items 3-4 and note "
              f"2026-11-02T01:52:02Z item 2(b)).\n")
        w(reach_table(ps, arms))
        s1, s2 = slope_table(ps)
        w('Slopes (least squares, descriptive, no CI; E is fitted on subsampled training frames at every size, so its slope is not comparable '
          'with the network arms\'):\n')
        w(s1)
        w(s2)
        n1, n2 = slope_table(ps, never=True)
        w('The same slopes on the never-trained subset (descriptive, no CI, so also given where the subset has two subjects):\n')
        w(n1)
        w(n2)
        if ps.get('bad_runs'):
            w(f"Bad runs on this split: {ps['bad_runs']}\n")
        if ps.get('nonfinite_prediction_rows'):
            w(f"Non-finite prediction rows: {ps['nonfinite_prediction_rows']}\n")
    w('Early stopping: runs that hit the epoch cap (stop_reason == max_epochs) per arm and size:\n')
    w(stop_table(D, arms, sizes_all))
    st = D['stop_reasons']
    w(f"Stop reasons seen: {', '.join(str(x) if x not in (None, 'None') else 'none recorded (E has no training loop)' for x in (st.get('stop_reasons_seen') or []))}; capped runs in total {st.get('total_capped')} of {st.get('n_runs')}.\n")
    w('Run summary from metrics.json (means over the runs of each cell):\n')
    w(runs_summary(D, arms, sizes_all))


def mtime_utc(p):
    try:
        return datetime.fromtimestamp(os.path.getmtime(p), tz=timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    except OSError:
        return None


def pos_reading(d, a='B', b='G'):
    """Reading from the CI position of a ratio dict (render-time wording; the position is read from the evaluation file)."""
    if not d or 'ratio' not in d:
        return 'n/a'
    if d.get('ci_read', True) is False:
        return NOT_READ
    pos = d.get('position') or ''
    return {'below': f'{a} lower RMSE than {b} (95 % CI below 1)', 'above': f'{a} higher RMSE than {b} (95 % CI above 1)',
            'covers': f'no detectable difference between {a} and {b} (95 % CI includes 1)'}.get(pos, 'n/a')


def ik_reading(r, k, full, pair='B/G'):
    """Reading of an interaction I_k from its CI position (render-time wording of the stored position)."""
    if not r or 'ratio' not in r:
        return 'n/a'
    if r.get('ci_read', True) is False:
        return NOT_READ
    pos = r.get('position') or ''
    if pos == 'above':
        return f'{pair} higher at {k} than at {full} training subjects (95 % CI of I_{k} above 1)'
    if pos == 'below':
        return f'{pair} lower at {k} than at {full} training subjects (95 % CI of I_{k} below 1)'
    if pos == 'covers':
        return f'no detectable change of {pair} between {k} and {full} training subjects (95 % CI of I_{k} includes 1)'
    return 'n/a'


def positions_sentence(items, what):
    """items: list of (label, position). Counts per CI position with the labels."""
    byp = collections.OrderedDict((p, []) for p in ('above', 'covers', 'below', 'not read'))
    for lab, pos in items:
        byp.setdefault(pos if pos in byp else 'not read', []).append(lab)
    parts = []
    names = {'above': 'have a 95 % CI above 1', 'covers': 'have a CI that includes 1', 'below': 'have a CI below 1', 'not read': 'have no CI reading (two subjects)'}
    for p, labs in byp.items():
        if labs:
            parts.append(f"{len(labs)} {names[p].replace('have', 'has') if len(labs) == 1 else names[p]} ({', '.join(labs)})")
    return f"Of the {len(items)} {what}, " + '; '.join(parts) + '.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default=os.path.join(EV, 'lowdata.json'))
    ap.add_argument('--figs', default=os.path.join(EXP, 'results', 'figures', 'figures.json'))
    ap.add_argument('--sacct', default=os.path.join(EV, 'sacct.txt'))
    ap.add_argument('--unblind', default=os.path.join(EV, 'unblind_time.txt'))
    ap.add_argument('--prespec', default=os.path.join(EXP, 'PRE_SPEC.md'))
    ap.add_argument('--logs', default=os.path.join(RC.PROJECT, 'exp_common', 'lumi_logs'), help='directory of the LUMI job logs (exp_stage_<jobid>_<task>.out)')
    ap.add_argument('--out', default=os.path.join(EXP, 'results', 'REPORT_lowdata.md'))
    ap.add_argument('--check', default='not yet done at the time this file was generated')
    a = ap.parse_args()

    R = J(a.json)
    figs = J(a.figs)['figures'] if os.path.exists(a.figs) else {}
    ga7, gdim, sec = J(RC.A7_GATES), J(RC.DIM_GATES), J(RC.DIM_SECONDARY)
    jobs = RC.sacct(a.sacct) if os.path.exists(a.sacct) else {}
    stamp = RC.read_stamp(a.unblind)
    t_unblind = RC.stamp_time(stamp) if stamp else None
    reg = open(RC.REGRESSION).read() if os.path.exists(RC.REGRESSION) else ''
    reg_pass = reg.strip().endswith('RESULT: PASS')
    t_prespec, events = RC.prespec_events(a.prespec)
    cam = R['datasets'].get('camargo')
    dim = R['datasets'].get('dimitrov')
    P = R['primary']
    pr = P.get('result') or {}
    have_primary = 'ratio' in pr
    full_cam = (cam or {}).get('full_size', 18)
    log_paths = sorted(p for jid in jobs for p in glob.glob(os.path.join(a.logs, f'exp_stage_{jid}_*.out')))
    comp = RC.job_log_completion(log_paths) if log_paths else None
    first_start = min(RC.to_utc(j['start']) for j in jobs.values()) if jobs else None
    last_end = max(RC.to_utc(j['end']) for j in jobs.values()) if jobs else None
    pre_notes = [(t, h) for t, h in events if first_start and t < first_start]
    post_notes = [(t, h) for t, h in events if not first_start or t >= first_start]
    n_cam = (cam or {}).get('per_split', {}).get('test_primary', {}).get('n_subjects')
    n_dim = (dim or {}).get('per_split', {}).get('test_primary', {}).get('n_subjects')
    cam_val = (cam or {}).get('never_trained_subjects') or []
    dim_val = (dim or {}).get('never_trained_subjects') or []
    cav_lines = RC.dim_caveat_lines(gdim, (dim or {}).get('caveat') or R.get('dimitrov_caveat'), n_subjects=n_dim)
    code_hash_file = os.path.join(EV, 'code_sha256.txt')
    t_hash = mtime_utc(code_hash_file)
    runs_dir = os.path.join(EXP, 'runs')
    done_times = sorted(mtime_utc(p) for p in glob.glob(os.path.join(runs_dir, '*', 'done.txt')))
    t_sacct = mtime_utc(a.sacct)
    ev_code = {k: v for k, v in {'exp_lowdata/scripts/evaluate_lowdata.py': mtime_utc(os.path.join(EXP, 'scripts', 'evaluate_lowdata.py')),
                                 'exp_common/evalcommon.py': mtime_utc(os.path.join(RC.PROJECT, 'exp_common', 'evalcommon.py'))}.items() if v}
    review_ids = sorted({m for _, h in post_notes for m in re.findall(r'wf_[0-9a-f]+-[0-9a-f]+', h)})

    L = []
    w = L.append
    w('# Low-data learning curves on Camargo 2021, with the Dimitrov 2023 curve alongside (Step 25)\n')
    w(f'Generated {RC.now_utc()} by `exp_lowdata/scripts/make_report_lowdata.py` from `{os.path.relpath(a.json, RC.PROJECT)}`, '
      f'`{os.path.relpath(a.figs, RC.PROJECT)}`, `{os.path.relpath(a.sacct, RC.PROJECT)}`, `{os.path.relpath(a.unblind, RC.PROJECT)}`, the LUMI job logs in '
      f'`{os.path.relpath(a.logs, RC.PROJECT)}/` and the prior-result files named in `exp_common/reportcommon.py`; every result number below is formatted from '
      'those files. Protocol constants (compute and time limits, subset sizes, note items) are quoted from `exp_lowdata/PRE_SPEC.md`.\n')

    # 1 status
    w('## 1. Status, blinding and what the author knew\n')
    w(RC.EXPLORATORY + '\n')
    w(f"Post-unblinding status: the Camargo test splits of this experiment were first read at {t_unblind or 'no stamp file found'} "
      f"(`eval_files/unblind_time.txt`{': ' + stamp if stamp else ''}). {RC.A7_UNBLIND}; the Dimitrov Step-24 test splits were unblinded at "
      f"{RC.dimitrov_unblind()}.\n")
    w(f"Protocol: `exp_lowdata/PRE_SPEC.md` was written {t_prespec}; its notes {', '.join(t for t, _ in pre_notes) or 'none'} were added before the first "
      f"LUMI task of this experiment started ({first_start or 'n/a'}). The note {', '.join(t for t, _ in post_notes) or 'none'} was added after all runs "
      f"had finished ({last_end or 'n/a'}) and been fetched, and before any test split of this experiment was read; it records the Opus review of the "
      f"evaluation, plotting and report code ({', '.join(review_ids) or 'id in the note heading'}) and the evaluation-side changes made before the first read "
      f"(run-completeness check, the two-subject rule extended to the reach and draw-consistency counts, never-trained slopes and per-draw never-trained "
      f"reach added as descriptive items, explicit notes on incomplete cells, caveat and caption wording); Q1-Q3, the arms, the splits, the draw-averaged "
      f"statistic, the bootstrap, the CI reading rule and the never-trained subsets were not changed (that note, item 3). The evaluation-side files were last "
      f"modified at {', '.join(f'{k} {v}' for k, v in ev_code.items())} (file times), before the freeze below.\n")
    w(f"Blinding mechanics: each child run's `metrics.json` holds its test-split RMSEs; the runs were fetched from LUMI with those files in place, and no "
      f"evaluation read a Camargo test split of this experiment before the one stamped in `unblind_time.txt`. The code tests of the evaluator before the "
      f"runs used the Dimitrov panel only (its Step-24 test splits were already unblinded). The evaluation reported here started at {R.get('created')} and "
      f"wrote `lowdata.json` {f(R.get('seconds'), 1)} s later. {RC.freeze_sentence('exp_lowdata')} {RC.POST_UNBLIND_RULE} Independent check of this report: {a.check}.\n")
    w('Participants and splits:\n')
    if cam:
        w('- ' + RC.participants_sentence('Camargo 2021 (dataset_a7)', n_cam, cam_val, 'treadmill and level-ground trials', 'ramp trials (test_primary) and stair trials (test_secondary)') +
          f" Children of {', '.join(str(k) for k in sorted({int(x) for ar in cam['runs_found'].values() for x in ar if int(x) != full_cam}))} of the {full_cam} training subjects, "
          f"three draws each (seed = draw); the {full_cam}-subject point is the A7 runs (seeds 0-2).")
    if dim:
        w('- ' + RC.participants_sentence('Dimitrov 2023', n_dim, dim_val, 'level-ground trials', 'ramp trials (test_primary) and stair trials (test_secondary)') +
          ' The Dimitrov panel is the Step-24 S4 runs re-evaluated (no new runs).')
    w('')
    w('What the author knew before this experiment (unblinded A7 and Step-24 results, from the gate files, 1000 resamples):\n')
    for ln in RC.known_lines(ga7, gdim, sec, exclusions=True):
        w(ln)
    w('')
    for s in cav_lines:
        w(f'> {s}')
    w('')
    w(f'Because B/G was already lower than 1 at {full_cam} training subjects on the Camargo ramps, a "lower" at k = 1 alone does not show a '
      'low-data-specific advantage; the interaction I_k (section 2, Q2, and section 4; PRE_SPEC note 2026-11-01T23:56:42Z item 5) is the trend statistic for that. '
      f'The sizes 1/2/4/9 mirror the Dimitrov S4 sizes (1/2/4 of 8); `PLAN_multi_dataset.md` S4 named 10 / 25 / 50 / 100 % of the training subjects, '
      f'and the change to 1/2/4/9 of {full_cam} is a disclosed deviation from that plan (PRE_SPEC). The ramps and k = 1 were made primary with the results above known.\n')

    # 2 question and answer
    w('## 2. Questions and answers\n')
    w(f"Q1 (primary, one cell; exploratory like everything else here): {P.get('rule', '')}\n")
    if have_primary:
        pd = sorted((pr.get('per_draw') or {}).items())
        w(f"- B/G on the Camargo ramps at k = 1: **{cell(pr)}**, {pr.get('reading_qualified') or pr.get('reading')}; CI half-width {f(pr.get('half_width'), 3)}; "
          f"per-draw CIs below/covering/above 1: {dc(pr)}; {'complete' if pr.get('complete', True) else 'incomplete'} ({len(pr.get('draws') or [])} draws).")
        for j, d in pd:
            subj = P.get('conditional_on_subjects', {}).get(j)
            w(f"  - draw {j} (seed {j}; training subject {', '.join(subj) if subj else 'n/a'}): {cell(d)}, {d.get('reading') or pos_reading(d)}.")
        w(f"- Early-stopping cap on the six primary runs: {'capped: ' + ', '.join(P.get('capped_runs') or []) if P.get('capped') else 'none of the six runs hit max_epochs'} "
          f"(runs {', '.join((cam or {}).get('stop_reasons', {}).get('primary_runs') or [])}).")
        nt = pr.get('never_trained') or {}
        if 'ratio' in nt:
            w(f"- The same on the never-trained subset ({', '.join(nt.get('subjects') or [])}; descriptive): {cell(nt)}, {nt.get('reading_qualified') or nt.get('reading')}; "
              f"draws {dc(nt)}.")
            for j, d in sorted((nt.get('per_draw') or {}).items()):
                subj = P.get('conditional_on_subjects', {}).get(j)
                w(f"  - never-trained subset, draw {j} (training subject {', '.join(subj) if subj else 'n/a'}): {cell(d)}, {pos_reading(d)} (descriptive).")
        words = {'below': 'lower (CI below 1)', 'above': 'higher (CI above 1)', 'covers': 'no detectable difference (CI includes 1)'}
        w(f"- Answer: pooled over the three one-subject draws, B's RMSE on the Camargo ramps is {f(pr.get('ratio'), 3)} times G's, "
          f"{words.get(pr.get('position'), 'n/a')}; the per-draw readings are {', '.join(f'draw {j}: {words.get(d.get('position'), 'n/a')}' for j, d in pd)}, so the pooled reading is "
          f"{'consistent' if (pr.get('draw_consistency') or {}).get('consistent') else 'not consistent'} across draws"
          + (f"; on the {len(nt.get('subjects') or [])} never-trained subjects the pooled reading is {words.get(nt.get('position'), 'n/a')}" if 'ratio' in nt else '') + '.')
    else:
        w(f"- Not available: {pr.get('note', 'no result')}.")
    w('')
    w(f'Q2 (trend): I_k = (B/G at k) / (B/G at {full_cam}) on the Camargo ramps, stairs and validation, k = 1, 2, 4, 9 (12 CI readings, descriptive, unadjusted; '
      'readings are worded from the CI position stored in the evaluation file):\n')
    if cam:
        rows, items, items_nt = [], [], []
        for sp in R['splits']:
            ps = cam['per_split'].get(sp) or {}
            bg = (ps.get('interaction') or {}).get('B/G') or {}
            same = (ps.get('never_trained') or {}).get('identical_to_full_split')
            if isinstance(bg.get('note'), str):
                rows.append([RC.SPLIT[sp], 'all', bg['note'], 'not computed', 'n/a', 'n/a'])
            for k, r in sorted(((k, r) for k, r in bg.items() if str(k).isdigit()), key=lambda kv: int(kv[0])):
                nt = r.get('never_trained') or {}
                rows.append([RC.SPLIT[sp], k, cell(r) + incomplete(r), ik_reading(r, k, full_cam),
                             ((cell(nt) + incomplete(nt, r)) if nt else 'n/a') + (' (= full split)' if same and nt else ''),
                             ik_reading(nt, k, full_cam) if nt else 'n/a'])
                items.append((f'{RC.SPLIT_SHORT[sp]} k = {k}', r.get('position') if r.get('ci_read', True) else 'not read'))
                if nt:
                    items_nt.append((f'{RC.SPLIT_SHORT[sp]} k = {k}', nt.get('position') if nt.get('ci_read', True) else 'not read'))
        w(table(['split', 'k', 'I_k [95 % CI]', 'reading', 'I_k never-trained subset', 'reading (never-trained)'], rows))
        w(positions_sentence(items, 'I_k readings') + ' ' + positions_sentence(items_nt, 'never-trained I_k values (descriptive)') +
          f" An I_k above 1 says that B's RMSE relative to G's is higher at k than at {full_cam}, i.e. B's standing against G is worse with fewer training "
          "subjects; it does not by itself say that B is worse than G at k (that is the ratio table in section 4). On the validation split the never-trained "
          "subset is the whole split, so its never-trained column repeats the pooled column by construction; the validation subjects are also the "
          "early-stopping subjects of every network arm (section 7).\n")
    else:
        w('- Not available (no Camargo panel in the evaluation file).\n')
    s4 = (dim or {}).get('s4_check') or {}
    w(f"Q3 (reproduction of the Step-24 S4 panel): {s4.get('n_compared')} entries of `secondary.json` S4 compared at {s4.get('compared_at_n_boot')} resamples "
      f"(secondary.json n_boot {s4.get('secondary_n_boot')}, seed {s4.get('secondary_seed')}); largest absolute difference {s4.get('max_abs_diff')!s} "
      f"against the tolerance {s4.get('tolerance')}; passed = {kf(s4.get('passed'))}.\n")
    w('Multiplicity: one primary cell (Q1), exploratory like the rest (Amendment A11 item 1). The ratio tables (6 ratios x 5 sizes x 3 splits), I_k, the '
      'never-trained subset and the per-draw ratios are descriptive, unadjusted and exploratory.\n')

    # 3 protocol and execution record
    w('## 3. Protocol and execution record\n')
    tl = [[t_prespec, 'exp_lowdata/PRE_SPEC.md written (Camargo A7 and Dimitrov Step-24 test results already unblinded)']]
    tl += [[t, h + (' [before the first job start]' if (t, h) in pre_notes else ' [after the runs, before the first test-split read]')] for t, h in events]
    cfg_dir = os.path.join(RC.PROJECT, 'camargo_data', 'configs_lowdata')
    cfg_times = sorted(t for t in (mtime_utc(p) for p in glob.glob(os.path.join(cfg_dir, '*', '*.json')) + glob.glob(os.path.join(cfg_dir, '*.json'))) if t)
    if cfg_times:
        tl.append([cfg_times[0], f'run configurations written (`camargo_data/configs_lowdata/`, {len(cfg_times)} json files, {cfg_times[0]} to {cfg_times[-1]}; file times)'])
    for jid, j in sorted(jobs.items()):
        tl.append([RC.to_utc(j['start']), f'LUMI job {jid} starts (array task{"s" if len(j["tasks"]) != 1 else ""} {RC.task_range(j["tasks"])}; the submission time was not recorded)'])
        tl.append([RC.to_utc(j['end']), f'LUMI job {jid} ends'])
    if done_times:
        tl.append([done_times[-1], f'last `done.txt` written on LUMI ({len(done_times)} run directories fetched to `exp_lowdata/runs/` with their file times preserved)'])
    if t_sacct:
        tl.append([t_sacct, 'sacct record written (`eval_files/sacct.txt`; runs and job logs fetched before this)'])
    for k, v in ev_code.items():
        if v:
            tl.append([v, f'`{k}` last modified (code-review fixes, before the first test-split read)'])
    if t_hash:
        tl.append([t_hash, 'code freeze: `eval_files/code_sha256.txt` written'])
    tl.append([R.get('created'), 'evaluation (`evaluate_lowdata.py`) starts and reads the Camargo test splits; writes lowdata.json ' + f"{f(R.get('seconds'), 1)} s later (the evaluation reported here)"])
    tl.append([t_unblind or 'n/a', "unblinding stamp (`unblind_time.txt`): first read of the Camargo child runs' test splits"])
    w(table(['time (UTC)', 'event'], sorted(tl, key=lambda r: str(r[0]))))
    if jobs:
        jt, tot = RC.jobs_table(jobs, {jid: ('A, A@B, B, D and E chunks' if min(int(t) for t in j['tasks']) <= 6 else 'G chunks') for jid, j in jobs.items()})
        w('LUMI jobs (`eval_files/sacct.txt`; sacct prints EET = UTC+2, converted here; one MI250 GCD per task):\n')
        w(jt)
        w(f"Total {tot['tasks']} tasks, {tot['gpu_s']} GPU-s = {f(tot['gcd_h'], 3)} GCD-h against the limit of {LIMIT_GCD_H} GCD-h "
          f"({'within' if tot['gcd_h'] <= LIMIT_GCD_H else 'ABOVE'} the limit; the Amendment A11 stop rule was "
          f"{'not triggered' if tot['gcd_h'] < LIMIT_GCD_H else 'reached'}); states {', '.join(sorted(tot['states']))}. Energy {tot['energy_J']} J = "
          f"{f(tot['kwh'], 4)} kWh from the .batch step rows. {RC.energy_note(jobs, comp['task_hosts'] if comp else None)} Time limits: {TIME_LIMITS}.\n")
        if comp:
            planned = ((cam or {}).get('guard') or {}).get('n_planned_children')
            once = (f" {planned} child runs were planned, so every run started exactly once (no retry or resume)." if planned == comp['starts'] == comp['ends'] else
                    f" Planned child runs: {planned}.")
            hosts = ', '.join(f'{n} on {h}' for h, n in sorted(comp['task_hosts'].items()))
            w(f"Completion from the LUMI job logs ({comp['files']} files `exp_common/lumi_logs/exp_stage_<job>_<task>.out`, read as text): {comp['starts']} run starts and "
              f"{comp['ends']} run ends with return codes {dict(comp['rc'])}; task exit status lines {dict(comp['status'])} ({sum(comp['status'].values())} of "
              f"{comp['files']} tasks); lines with Traceback {comp['traceback']}, time limit {comp['timelimit']}, out of memory {comp['oom']}, NaN {comp['nan']}."
              f"{once} Array tasks per node: {hosts}.\n")
        else:
            w('No LUMI job logs found for the sacct job ids.\n')
    else:
        w('No sacct file found.\n')
    defn = (R.get('definition') or '').strip()
    if defn and not defn.endswith('.'):
        defn += '.'
    w(f"Statistics: {defn} Bootstrap {R.get('n_boot')} resamples, seed {R.get('seed')}; A7 and Step-24 reported 1000 resamples, so "
      f"CIs of the {full_cam}-subject Camargo point and of the Dimitrov panel can differ from those reports in the third decimal while point estimates are "
      f"identical. {RC.CI_NOTE}\n")
    w('Code lineage: the 18-subject Camargo point was trained by the A7 code, which differs from the regression-tested snapshot only by the D3 '
      'resource_usage reporting function (the pre-run review reproduced the A7 fingerprints from it); the children were trained by the current '
      'code. The regression test (`exp_physinputs/results/eval_files/regression_test.txt`; local Dimitrov data, CPU, 2 epochs, 20 000 frames, small '
      'configurations) found the current code\'s predictions bitwise identical to the snapshot\'s for A, B, D and G without the `extra` key (section [1]) '
      'and the explicit `extra` default identical to the implicit one for D at extra = all and A at extra = none (section [2]); E (kernel ridge, no '
      f'training loop) is outside that test. Result line: {"RESULT: PASS" if reg_pass else "not PASS or file missing"}. The Dimitrov panel is the Step-24 '
      'S4 panel re-evaluated (no new runs).\n')
    if cam and cam.get('guard'):
        g = cam['guard']
        plan_rel = g.get('plan', 'plan.csv')
        if os.path.isabs(plan_rel):
            plan_rel = plan_rel.split('pinn_feasibility' + os.sep, 1)[-1]
        w(f"Completeness guard: plan `{plan_rel}` with {g.get('n_planned_children', 'n/a')} planned child runs + {g.get('n_planned_full', 'n/a')} "
          f"full-point (A7) runs; missing {len(g.get('missing') or [])}"
          f"{' (' + ', '.join(g['missing']) + ')' if g.get('missing') else ''}; allowed missing: {len(g.get('allow_missing') or [])}. The Dimitrov panel has "
          f"no plan guard here (its runs were checked for completeness in Step 24); run directories of other Step-24 arms are skipped and counted in section 5.\n")

    # 4-5 results
    w('## 4. Camargo 2021 results\n')
    if cam:
        dataset_section(L, R, 'camargo', f'Camargo 2021 (children trained for this experiment; {full_cam}-subject point = A7 runs)', gdim)
    else:
        w('No Camargo panel in the evaluation file (code test on the Dimitrov panel only).\n')
    w('## 5. Dimitrov 2023 panel (Step-24 S4 runs re-evaluated, no new runs)\n')
    if dim:
        dataset_section(L, R, 'dimitrov', 'Dimitrov 2023', gdim)
        w('A@B exists on Dimitrov only at the full training set (the Step-24 S4 children were run without A@B), so B/A@B and its interaction '
          'are Camargo-only curves.\n')
    else:
        w('No Dimitrov panel in the evaluation file.\n')

    # 6 figures
    w('## 6. Figures\n')
    if figs:
        for k, v in figs.items():
            w(f'- `figures/{k}`: {v["caption"] if isinstance(v, dict) else v}')
        w('- Dimitrov rows of the figures: ' + ' '.join(cav_lines))
        w('- Camargo ramps at k = 1 in the figures: the pooled B/G marker carries the draw-consistency qualifier of Q1 (section 2); the per-draw panels '
          '(fig3, fig7) show the three draws separately.')
    else:
        w('- no figures.json found')
    w('')

    # 7 limitations
    w('## 7. Limitations and deviations\n')
    w(f'- {RC.EXPLORATORY}')
    w(f'- The validation split is fixed to the {len(cam_val)} A7 validation subjects ({", ".join(cam_val)}) at every size; hyperparameters of every arm '
      f'(including G\'s configuration) were selected on them at {full_cam} subjects in A7 and kept at every size; inputs are standardised with the parent '
      '(full-data) statistics; one training seed per draw (seed = draw), so draw and seed vary together and Figure 3 cannot separate them.')
    w(f'- {RC.EARLY_STOP_LIMIT} {RC.coarse_bootstrap_sentence(cam_val)}')
    w('- Q1 is conditional on the three drawn training subjects; the draw-consistency counts (per-draw CIs below / covering / above 1) are given for '
      'every ratio at every size in the detail tables of sections 4 and 5, and the per-draw ratios are listed for Q1 and for B/G.')
    w('- Epochs shrink with the training set while max_epochs and patience are fixed, so the arms get fewer optimiser steps at small k; the '
      'early-stopping counts per cell are in sections 4 and 5, and the primary is flagged when any of its six runs is capped.')
    w(f'- The {n_cam}-subject Camargo test curves include subjects seen in training at every size (labelled per column); the never-trained subset '
      f'({len(cam_val)} subjects) is reported alongside. On Dimitrov the never-trained subset and the validation split have two subjects ({", ".join(dim_val)}): '
      'the two per-subject values are printed and no CI is read.')
    w(f'- The {full_cam}-subject Camargo point reuses the A7 runs (seeds 0-2) rather than new runs under this experiment\'s job scripts; the children were '
      'trained by the current code (regression test, section 3).')
    w(f'- `PLAN_multi_dataset.md` S4 named 10 / 25 / 50 / 100 % of the training subjects; this experiment uses 1, 2, 4 and 9 of {full_cam} (disclosed deviation).')
    w('- E is fitted on subsampled training frames at every size, so its slope is not comparable with the network arms\'; G reaches its own '
      'full-data RMSE at the full set by construction.')
    w('- Dimitrov wording: ' + ' '.join(cav_lines) + ' (section 5).')
    w(f'- {RC.POST_UNBLIND_RULE}')
    w(f'- {RC.CAVEAT_JSON_NOTE}')
    w(f'- Wording scan: {RC.WORDING_SOURCE} ({len(RC.WORDING_PATTERNS)} patterns); this file is written only when it passes.\n')

    # 8 files
    w('## 8. Files in this folder\n')
    rows = [
        ['REPORT_lowdata.md', 'this report (generated by `exp_lowdata/scripts/make_report_lowdata.py`)'],
        ['eval_files/lowdata.json', f"evaluation ({R.get('created')}; `evaluate_lowdata.py`; {R.get('n_boot')} resamples, seed {R.get('seed')})"],
        ['eval_files/code_sha256.txt', f"sha256 of the frozen evaluation, plotting and report code ({t_hash or 'n/a'})"],
        ['eval_files/evaluate.log, plots.log, report.log', 'console output of the evaluation, the figure script and this generator'],
        ['eval_files/sacct.txt', 'LUMI accounting of the jobs (local time EET)'],
        ['eval_files/unblind_time.txt', f"unblinding stamp {t_unblind or 'missing'}"],
        ['figures/*.png, figures/figures.json', f'{len(figs)} figures (`exp_lowdata/scripts/plots_lowdata.py`) and their captions'],
        ['runs/<run>/', f"{len(done_times)} child run directories fetched from LUMI (done.txt, metrics.json, curve.csv, idx/pred files of the three splits)"],
        ['../exp_common/lumi_logs/exp_stage_<job>_<task>.out', f"{len(log_paths)} LUMI job logs of the jobs in sacct.txt"]]
    extra = sorted(glob.glob(os.path.join(EXP, 'results', '*v1_before_check*')) + glob.glob(os.path.join(EXP, 'results', '*', '*v1_before_check*')) +
                   glob.glob(os.path.join(EXP, 'results', '*', '*after_check*')))
    for p in extra:
        rows.append([os.path.relpath(p, os.path.join(EXP, 'results')), 'kept from the post-check text/layout pass (before/after copies, hashes, figures.json diff, logs)'])
    w(table(['file', 'content'], rows))
    RC.write_checked(a.out, L)


if __name__ == '__main__':
    main()
