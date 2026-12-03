#!/usr/bin/env python3
"""w0_phases.py - right-leg contact phases and gate W0 (PRE_SPEC.md section 10 "Phases of the right leg" and "Gate W0",
section 12 W0, section 16.11).

Reads only dataset_a7 frames.npz (stance, trial_id, label_id) and meta.json, the split column of the 11 base children
(which rows are test rows: codes 2, 3 and 4), camargo_data/balance_a10/flags.npz (`air_l`) and the A10 meta.json.  No
prediction, no Y and no error is read or computed; the script prints counts and shares only, so it runs before the final
evaluation (section 10).

Definitions (section 10).
  contact     a maximal run of frames.stance rows within one trial; complete if bounded by swing rows of the same trial on
              both sides (it neither starts at the trial's first row nor ends at its last row), else incomplete.
              Phases are computed on all rows of a trial; only test rows are evaluated.
  air_l run   a maximal run of air_l rows inside a contact (air_l outside right stance is ignored).
  phase codes SW 0 (not in right stance); for complete contacts with exactly one air_l run: DS1 1 (rows before the run),
              SS1 2 (first half of the run: run positions i < L_run / 2), SS2 3 (second half), DS2 4 (rows after the run);
              NSS 5 (complete contact with no air_l row); MULTI 6 (two or more air_l runs); INC 7 (rows of incomplete
              contacts); -1 not evaluated (not a test row of any fold).
  third       complete contacts, by the row's contact position p = (j + 0.5) / L (j = 0..L-1): early 0 (p < 1/3), mid 1
              (p < 2/3), late 2 (A13's scheme); -1 otherwise.
  bin5        complete contacts: min(floor(5 p), 4), the bins [0, 20) .. [80, 100] %; -1 otherwise.
  contact_id  global contact number (row order over the whole dataset) on every right-stance row; -1 in swing.
  condition   of a test row: ID (code 4), ramp ascent / ramp descent (code 2, label rampascent / rampdescent), stair ascent
              / stair descent (code 3, label stairascent / stairdescent).  A contact belongs to every condition of which it
              holds a test row (contacts with test rows of two conditions are counted and reported).
Gate W0: per condition, at least 90 % of the complete contacts must contain exactly one contiguous air_l run that starts
after the contact's first row and ends before its last row (pattern DS1-SS-DS2).  NSS and MULTI contacts are counted.  A
condition below 90 % gets fallback = true: its stance phases use the five normalised-time bins (disclosed).
Asserts: flags.npz has 14,444,440 rows; A10 meta.dataset.created equals dataset_a7 meta.created; the base children's
codes 2, 3, 4 are disjoint over the folds.

Outputs (atomic; refuses to overwrite without --overwrite):
  data/phases.npz             phase (N,) int8, third (N,) int8, bin5 (N,) int8, contact_id (N,) int32
  results/eval_files/w0.json  one top-level block per condition name ('ID', 'ramp ascent', ...): {complete_contacts,
                              pattern_ok, share, nss, multi, pass, fallback, single_run_at_contact_edge,
                              incomplete_contacts}; pass_all, fallback_conditions, row counts per condition and phase,
                              provenance (hashes, stamps)

Usage (relative paths are relative to exp_revision/matched/):
  python3 -I -B scripts/w0_phases.py --children data/folds --dataset data/dataset_a7
      --flags ../../camargo_data/balance_a10/flags.npz --a10-meta ../../camargo_data/balance_a10/meta.json
      --out-phases data/phases.npz --out results/eval_files/w0.json [--overwrite]
"""
import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # python -I drops the script dir

import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

import matched_common as MC  # noqa: E402

N_ROWS_A10 = 14_444_440
W0_SHARE = 0.90
PHASES = {'SW': 0, 'DS1': 1, 'SS1': 2, 'SS2': 3, 'DS2': 4, 'NSS': 5, 'MULTI': 6, 'INC': 7}
PHASE_NAMES = {v: k for k, v in PHASES.items()}
CONDITIONS = ('ID', 'ramp ascent', 'ramp descent', 'stair ascent', 'stair descent')
COND_LABEL = {1: 'rampascent', 2: 'rampdescent', 3: 'stairascent', 4: 'stairdescent'}


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(MC.BASE, path)


def test_conditions(children_dir, dataset_frames, labels):
    """(N,) int8 condition index (0..4, -1 not a test row) from the base children's codes 2, 3, 4, and provenance."""
    n = dataset_frames['label_id'].size
    cond = np.full(n, -1, dtype=np.int8)
    lab = dataset_frames['label_id']
    lid = {nm: i for i, nm in enumerate(labels)}
    prov = {}
    for f in range(MC.N_FOLDS):
        name = MC.child_name(f)
        d = os.path.join(children_dir, name)
        listed = dict(ln.split()[::-1] for ln in open(os.path.join(d, 'SHA256SUMS')).read().splitlines())
        if MC.sha256_file(os.path.join(d, 'frames.npz')) != listed['frames.npz']:
            raise SystemExit('%s: frames.npz does not match SHA256SUMS' % name)
        with open(os.path.join(d, 'meta.json')) as fh:
            meta = json.load(fh)
        with np.load(os.path.join(d, 'frames.npz'), allow_pickle=False) as z:
            split = np.asarray(z['split'])
        if split.size != n:
            raise SystemExit('%s: %d rows, dataset %d' % (name, split.size, n))
        t = np.isin(split, (2, 3, 4))
        if (cond[t] != -1).any():
            raise SystemExit('%s: test rows overlap another fold' % name)
        cond[split == 4] = 0
        for code, (asc, desc, ia, idsc) in ((2, ('rampascent', 'rampdescent', 1, 2)),
                                            (3, ('stairascent', 'stairdescent', 3, 4))):
            m = split == code
            ok = np.isin(lab[m], (lid[asc], lid[desc]))
            if not ok.all():
                raise SystemExit('%s: %d code-%d rows with another label' % (name, int((~ok).sum()), code))
            cond[m & (lab == lid[asc])] = ia
            cond[m & (lab == lid[desc])] = idsc
        prov[name] = {'child_digest': meta['child_digest'], 'frames_sha256': listed['frames.npz']}
    return cond, prov


def contacts(stance, trial):
    """Contact structure: (cid (N,) int64 -1 in swing, cstart, cend (inclusive) per contact, complete per contact)."""
    n = stance.size
    newtrial = np.r_[True, trial[1:] != trial[:-1]]
    endtrial = np.r_[trial[1:] != trial[:-1], True]
    start = stance & (newtrial | ~np.r_[False, stance[:-1]])
    end = stance & (endtrial | ~np.r_[stance[1:], False])
    cs, ce = np.flatnonzero(start), np.flatnonzero(end)
    if cs.size != ce.size or np.any(ce < cs):
        raise SystemExit('contact boundaries inconsistent')
    complete = ~(newtrial[cs] | endtrial[ce])
    cid = np.full(n, -1, dtype=np.int64)
    run = np.cumsum(start) - 1
    cid[stance] = run[stance]
    return cid, cs, ce, complete


def phase_arrays(stance, trial, air_l):
    """phase, third, bin5, contact_id for every row (before masking to the test rows), plus per-contact stats."""
    n = stance.size
    cid, cs, ce, complete = contacts(stance, trial)
    nc = cs.size
    air = air_l & stance
    is_cstart = np.zeros(n, bool)
    is_cstart[cs] = True
    is_cend = np.zeros(n, bool)
    is_cend[ce] = True
    rstart = air & (is_cstart | ~np.r_[False, air[:-1]])
    rend = air & (is_cend | ~np.r_[air[1:], False])
    rs_rows, re_rows = np.flatnonzero(rstart), np.flatnonzero(rend)
    if rs_rows.size != re_rows.size or np.any(cid[rs_rows] != cid[re_rows]):
        raise SystemExit('air_l runs cross a contact boundary')
    n_runs = np.bincount(cid[rs_rows], minlength=nc)
    one = n_runs == 1
    run_s = np.full(nc, -1, np.int64)
    run_e = np.full(nc, -1, np.int64)
    sel = one[cid[rs_rows]]
    run_s[cid[rs_rows[sel]]] = rs_rows[sel]
    run_e[cid[re_rows[sel]]] = re_rows[sel]
    pattern = complete & one & (run_s > cs) & (run_e < ce)      # DS1-SS-DS2
    edge_single = complete & one & ~pattern

    phase = np.zeros(n, dtype=np.int8)                     # SW where not in stance
    st_rows = np.flatnonzero(stance)
    c = cid[st_rows]
    comp = complete[c]
    phase[st_rows[~comp]] = PHASES['INC']
    nss = comp & (n_runs[c] == 0)
    multi = comp & (n_runs[c] >= 2)
    phase[st_rows[nss]] = PHASES['NSS']
    phase[st_rows[multi]] = PHASES['MULTI']
    single = comp & one[c]
    r = st_rows[single]
    cc = c[single]
    s_, e_ = run_s[cc], run_e[cc]
    ph = np.where(r < s_, PHASES['DS1'], np.where(r > e_, PHASES['DS2'], -1))
    inrun = ph == -1
    i = r[inrun] - s_[inrun]
    lr = e_[inrun] - s_[inrun] + 1
    ph[inrun] = np.where(2 * i < lr, PHASES['SS1'], PHASES['SS2'])
    phase[r] = ph.astype(np.int8)

    third = np.full(n, -1, dtype=np.int8)
    bin5 = np.full(n, -1, dtype=np.int8)
    rc = st_rows[comp]
    ccc = c[comp]
    L = (ce[ccc] - cs[ccc] + 1).astype(np.float64)
    pos = (rc - cs[ccc] + 0.5) / L
    third[rc] = np.where(pos < 1 / 3, 0, np.where(pos < 2 / 3, 1, 2)).astype(np.int8)
    bin5[rc] = np.minimum(np.floor(pos * 5).astype(np.int64), 4).astype(np.int8)
    contact_id = cid.astype(np.int32)
    return phase, third, bin5, contact_id, dict(cid=cid, cs=cs, ce=ce, complete=complete, n_runs=n_runs,
                                                pattern=pattern, edge_single=edge_single)


def w0_table(cond, info):
    """Per-condition W0 counts from the test-row conditions and the per-contact stats."""
    cid = info['cid']
    nc = info['cs'].size
    ev = (cond >= 0) & (cid >= 0)
    # contact x condition membership
    member = np.zeros((nc, len(CONDITIONS)), dtype=bool)
    member[cid[ev], cond[ev]] = True
    out = {}
    for k, nm in enumerate(CONDITIONS):
        m = member[:, k]
        comp = m & info['complete']
        n_comp = int(comp.sum())
        ok = int((comp & info['pattern']).sum())
        share = ok / n_comp if n_comp else None
        out[nm] = {'complete_contacts': n_comp, 'pattern_ok': ok, 'share': share,
                   'nss': int((comp & (info['n_runs'] == 0)).sum()),
                   'multi': int((comp & (info['n_runs'] >= 2)).sum()),
                   'single_run_at_contact_edge': int((comp & info['edge_single']).sum()),
                   'incomplete_contacts': int((m & ~info['complete']).sum()),
                   'pass': bool(share is not None and share >= W0_SHARE),
                   'fallback': bool(not (share is not None and share >= W0_SHARE))}
    n_mixed = int((member.sum(axis=1) > 1).sum())
    return out, n_mixed


def save_npz_atomic(path, overwrite, **arrays):
    if os.path.exists(path) and not overwrite:
        raise SystemExit('%s exists (use --overwrite)' % path)
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.phases.', suffix='.npz', dir=d)
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def selftest():
    """Hand-built trials with known phases (one interior run, run at the contact edge, NSS, MULTI, odd/even run
    lengths, incomplete contacts at both trial ends)."""
    #     A (pattern, run length 4)  B (run at contact start)  C (NSS)  D (MULTI)  E (incomplete at trial end)
    st0 = '0111111110' + '011110' + '0111110' + '01111111110' + '0111'
    ai0 = '0001111000' + '011000' + '0000000' + '00110011000' + '0010'
    #     F (incomplete at trial start)  G (pattern, odd run length 3)
    st1 = '1110' + '0111110'
    ai1 = '0100' + '0011100'
    stance = np.array([c == '1' for c in st0 + st1])
    air = np.array([c == '1' for c in ai0 + ai1])
    trial = np.array([0] * len(st0) + [1] * len(st1))
    phase, third, bin5, cid, info = phase_arrays(stance, trial, air)
    want = ('0112233440' + '023440' + '0555550' + '06666666660' + '0777' + '7770' + '0122340')
    want = np.array([int(c) for c in want])
    ok = bool(np.array_equal(phase, want))
    ok &= info['cs'].size == 7 and info['complete'].tolist() == [True, True, True, True, False, False, True]
    ok &= info['pattern'].tolist() == [True, False, False, False, False, False, True]
    ok &= info['n_runs'].tolist() == [1, 1, 0, 2, 1, 1, 1]
    # contact A: rows 1..8 (L = 8), p = (j + .5) / 8
    ok &= third[1:9].tolist() == [0, 0, 0, 1, 1, 2, 2, 2] and bin5[1:9].tolist() == [0, 0, 1, 2, 2, 3, 4, 4]
    ok &= third[35] == -1 and bin5[0] == -1 and cid[0] == -1 and cid[1] == 0 and cid[38] == 5 and cid[44] == 6
    cond = np.full(stance.size, -1, np.int8)
    cond[:16] = 0
    cond[16:38] = 1
    cond[38:] = 3
    table, mixed = w0_table(cond, info)
    ok &= (table['ID']['complete_contacts'], table['ID']['pattern_ok'], table['ID']['single_run_at_contact_edge']) \
        == (2, 1, 1) and table['ID']['fallback'] and not table['ID']['pass']
    ra = table['ramp ascent']
    ok &= (ra['complete_contacts'], ra['pattern_ok'], ra['nss'], ra['multi'], ra['incomplete_contacts']) == (2, 0, 1, 1, 1)
    sa = table['stair ascent']
    ok &= (sa['complete_contacts'], sa['pattern_ok'], sa['incomplete_contacts'], sa['pass']) == (1, 1, 1, True)
    ok &= table['ramp descent']['share'] is None and table['ramp descent']['fallback'] and mixed == 0
    print('w0_phases selftest %s' % ('PASS' if ok else 'FAIL'))
    if not ok:
        print('phase', phase.tolist())
        print('want ', want.tolist())
    return 0 if ok else 1


def main(argv=None):
    if argv is None and sys.argv[1:] == ['--selftest']:
        return selftest()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--selftest', action='store_true', help='check the phase rules on hand-built sequences and exit')
    ap.add_argument('--children', default='data/folds')
    ap.add_argument('--dataset', default='data/dataset_a7')
    ap.add_argument('--flags', default='../../camargo_data/balance_a10/flags.npz')
    ap.add_argument('--a10-meta', default='../../camargo_data/balance_a10/meta.json')
    ap.add_argument('--out-phases', default='data/phases.npz')
    ap.add_argument('--out', default='results/eval_files/w0.json')
    ap.add_argument('--overwrite', action='store_true')
    a = ap.parse_args(argv)
    children, dataset, flags_p, a10_p = (resolve(a.children), resolve(a.dataset), resolve(a.flags),
                                         resolve(a.a10_meta))
    out_ph, out_js = resolve(a.out_phases), resolve(a.out)
    for p in (out_ph, out_js):
        if os.path.exists(p) and not a.overwrite:
            raise SystemExit('%s exists (use --overwrite)' % p)

    with open(os.path.join(dataset, 'meta.json')) as f:
        meta = json.load(f)
    with open(a10_p) as f:
        a10 = json.load(f)
    if a10['dataset']['created'] != meta['created']:
        raise SystemExit('A10 meta.dataset.created %r != dataset_a7 meta.created %r'
                         % (a10['dataset']['created'], meta['created']))
    with np.load(flags_p, allow_pickle=False) as z:
        air_l = np.asarray(z['air_l']).astype(bool)
    if air_l.shape != (N_ROWS_A10,):
        raise SystemExit('flags.npz air_l has shape %s, expected (%d,)' % (air_l.shape, N_ROWS_A10))
    with np.load(os.path.join(dataset, 'frames.npz'), allow_pickle=False) as z:
        fr = {k: np.asarray(z[k]) for k in ('stance', 'trial_id', 'label_id')}
    n = fr['stance'].size
    if n != N_ROWS_A10:
        raise SystemExit('dataset has %d rows, expected %d' % (n, N_ROWS_A10))
    trial = fr['trial_id'].astype(np.int64)
    if np.any(np.diff(trial) < 0):
        raise SystemExit('trial_id not non-decreasing')
    stance = fr['stance'].astype(bool)

    cond, prov = test_conditions(children, fr, list(meta['labels']))
    phase, third, bin5, contact_id, info = phase_arrays(stance, trial, air_l)
    ev = cond >= 0
    phase[~ev] = -1
    third[~ev] = -1
    bin5[~ev] = -1
    table, n_mixed = w0_table(cond, info)
    rows = {nm: {PHASE_NAMES[p]: int(np.sum((cond == k) & (phase == p))) for p in PHASE_NAMES}
            for k, nm in enumerate(CONDITIONS)}
    air_outside = int((air_l & ~stance).sum())

    save_npz_atomic(out_ph, a.overwrite, phase=phase, third=third, bin5=bin5, contact_id=contact_id)
    # per-condition blocks at the top level, keyed by the condition name (16.11; evaluate_matched reads them there)
    obj = {**table, 'version': 'matched-1', 'gate': 'W0', 'threshold_share': W0_SHARE, 'conditions_order': list(CONDITIONS),
           'pass_all': all(v['pass'] for v in table.values()),
           'fallback_conditions': [k for k, v in table.items() if v['fallback']],
           'contacts_with_two_conditions': n_mixed,
           'test_rows_by_condition_and_phase': rows,
           'n_contacts_total': int(info['cs'].size), 'n_contacts_complete_total': int(info['complete'].sum()),
           'air_l_rows_outside_right_stance': air_outside,
           'phase_codes': {**PHASES, 'not evaluated': -1}, 'third_codes': {'early': 0, 'mid': 1, 'late': 2},
           'definitions': __doc__.split('Definitions (section 10).')[1].split('Asserts:')[0].strip(),
           'provenance': {'dataset_created': meta['created'], 'a10_dataset_created': a10['dataset']['created'],
                          'a10_created': a10.get('created'), 'flags_rows': int(air_l.size),
                          'flags_sha256': MC.sha256_file(flags_p), 'children': prov,
                          'phases_sha256': MC.sha256_file(out_ph),
                          'script_sha256': MC.sha256_file(os.path.abspath(__file__)),
                          'created_utc': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')},
           'note': 'reads frames (stance, trial_id, label_id), the base children\'s split codes and flags.npz air_l only; '
                   'no prediction and no Y (PRE_SPEC.md section 10)'}
    MC.write_json_atomic(out_js, obj, overwrite=a.overwrite)
    print('W0 (share of complete right contacts with one interior air_l run; threshold %.2f):' % W0_SHARE)
    for nm, v in table.items():
        print('  %-14s complete %6d  pattern %6d  share %s  NSS %5d  MULTI %5d  edge-single %5d  incomplete %4d  %s%s'
              % (nm, v['complete_contacts'], v['pattern_ok'], 'n/a' if v['share'] is None else '%.4f' % v['share'],
                 v['nss'], v['multi'], v['single_run_at_contact_edge'], v['incomplete_contacts'],
                 'PASS' if v['pass'] else 'FAIL', ' (fallback: five normalised-time bins)' if v['fallback'] else ''))
    print('contacts with test rows of two conditions: %d; air_l rows outside right stance: %d' % (n_mixed, air_outside))
    print('wrote %s and %s' % (out_ph, out_js))
    return 0


if __name__ == '__main__':
    sys.exit(main())
