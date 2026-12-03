#!/usr/bin/env python3
"""ref_schedule.py - independent reference of the row-based validation cadence (PRE_SPEC.md section 6.1, gate C1b).

A plain loop over the step row counts n_s of the epoch-ordered training stream, written without any code of
train_matched.py or camargo train.py:
  - epoch e draws its permutation from ONE generator default_rng([seed, 2]) (MLP: permutation(n_tr) of the training
    rows; TCN: permutation(n_tiles) of the training tiles);
  - MLP step i takes perm[i*batch:(i+1)*batch] (n_s = its length, the last of an epoch smaller); TCN step i takes
    tiles perm[i*P:(i+1)*P] and n_s = the sum of their training-row counts; a slice with n_s = 0 is skipped;
  - a check happens right after the step at which floor(rows_before / R) < floor(rows_after / R) (the cumulative
    training rows cross the next multiple of R); asserting that no step crosses two multiples;
  - the check's validation value is taken from `val_values` (scripted); a strictly lower finite value is an
    improvement; stop on bad_checks >= patience ('early_stopping'), else on checks >= max_checks ('max_checks').
tile_counts() computes the training tiles of a child with a plain loop over the trials (trial-anchored tiles of
tile_len frames that hold >= 1 training row, in increasing first-row order, as data_loading.list_tiles defines them).

Returned per check: check, rows_seen, steps, epoch, step_in_epoch (1-based slice position of the check's step),
last_step_of_epoch (the check's step is the last slice of its epoch), epochs_in_interval (the epochs whose steps lie
between the previous check and this one), boundary_inside (len(epochs_in_interval) > 1).
"""
import numpy as np


def tile_counts(trial_start, trial_n, train_rows, tile_len):
    """Training-row count of every training tile (plain loop), in increasing first-row order."""
    is_train = set(int(r) for r in train_rows)
    counts = []
    for start, n in zip(trial_start, trial_n):
        start, n = int(start), int(n)
        k = 0
        while k * tile_len < n:
            a = start + k * tile_len
            b = min(start + (k + 1) * tile_len, start + n)
            c = sum(1 for r in range(a, b) if r in is_train)
            if c:
                counts.append(c)
            k += 1
    return np.array(counts, dtype=np.int64)


def epoch_step_sizes(rng, kind, n_tr=None, batch=None, tile_n_sel=None, tiles_per_step=None):
    """Row counts of the slices of one epoch (draws the epoch's permutation from rng)."""
    if kind == 'mlp':
        perm = rng.permutation(n_tr)
        return [len(perm[a:a + batch]) for a in range(0, n_tr, batch)]
    perm = rng.permutation(len(tile_n_sel))
    return [int(sum(int(tile_n_sel[t]) for t in perm[a:a + tiles_per_step]))
            for a in range(0, len(tile_n_sel), tiles_per_step)]


def schedule(kind, seed, R, patience, max_checks, val_values, n_tr=None, batch=None, tile_n_sel=None,
             tiles_per_step=None, max_epochs=100000):
    """The reference schedule: {'checks': [...], 'checks_run', 'best_check', 'stop_reason', 'rows_seen_total',
    'steps_run', 'rows_seen_at_best', 'steps_to_best', 'epochs_started'}."""
    rng = np.random.default_rng([seed, 2])
    rows, steps, epoch = 0, 0, 0
    checks = []
    best, best_check, bad = float('inf'), 0, 0
    rows_at_best, steps_at_best = 0, 0
    stop = None
    interval_epochs = []
    while stop is None:
        epoch += 1
        if epoch > max_epochs:
            raise RuntimeError('reference schedule did not stop within %d epochs' % max_epochs)
        sizes = epoch_step_sizes(rng, kind, n_tr, batch, tile_n_sel, tiles_per_step)
        for i, n in enumerate(sizes):
            if n == 0:
                continue
            before, rows = rows, rows + n
            steps += 1
            if epoch not in interval_epochs:
                interval_epochs.append(epoch)
            crossed = rows // R - before // R
            if crossed > 1:
                raise AssertionError('a step of %d rows crossed %d multiples of R = %d' % (n, crossed, R))
            if crossed == 1:
                k = len(checks) + 1
                v = float(val_values[k - 1])
                if np.isfinite(v) and v < best:
                    best, best_check, bad = v, k, 0
                    rows_at_best, steps_at_best = rows, steps
                else:
                    bad += 1
                checks.append({'check': k, 'rows_seen': rows, 'steps': steps, 'epoch': epoch,
                               'step_in_epoch': i + 1, 'last_step_of_epoch': i == len(sizes) - 1,
                               'epochs_in_interval': list(interval_epochs),
                               'boundary_inside': len(interval_epochs) > 1})
                interval_epochs = []
                if bad >= patience:
                    stop = 'early_stopping'
                elif k >= max_checks:
                    stop = 'max_checks'
                if stop is not None:
                    break
    return {'checks': checks, 'checks_run': len(checks), 'best_check': best_check, 'stop_reason': stop,
            'rows_seen_total': rows, 'steps_run': steps, 'rows_seen_at_best': rows_at_best,
            'steps_to_best': steps_at_best, 'epochs_started': epoch}


if __name__ == '__main__':
    # tiny self-check of the worked example used by test_c1b_cadence: n_tr 7000, batch 1024, R 5000
    s = schedule('mlp', 0, 5000, 40, 8, [1.0 - 0.01 * k for k in range(8)], n_tr=7000, batch=1024)
    print([(c['check'], c['rows_seen'], c['epoch'], c['step_in_epoch'], c['last_step_of_epoch'],
            c['boundary_inside']) for c in s['checks']])
    print(s['stop_reason'], s['best_check'])
