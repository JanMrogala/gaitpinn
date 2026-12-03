#!/usr/bin/env python3
"""run_config_matched.py - run one matched-experiment config (one line of a chunk file) with resumability
(PRE_SPEC.md section 16.7).

A copy of exp_pde_pinn/scripts/run_config_pde.py (itself a copy of camargo/scripts/run_config.py) whose only changes
are the dispatch table, the log prefix, this docstring and the --overwrite handling (done.txt is left for the
trainer, which removes it and resets its attempt count): every model of this experiment (A, B, D, G, GB) goes to
train_matched.py next to this file; there are no scikit-learn models.  On LUMI this file lives in
WORK/scripts_matched/ next to matched_common.py, the matched modules and the camargo copies (data_loading.py,
models.py, train.py).

Usage
  python -I scripts_matched/run_config_matched.py --config CFG.json [--root WORKDIR] [--device auto|cuda|cpu]
      [--max-epochs N] [--max-frames M] [--overwrite]

- --root: the work dir that relative paths are resolved against (default: the parent of the
  directory containing this file, i.e. WORK when the script is WORK/scripts_matched/run_config_matched.py).
- A relative --config is taken relative to the current directory if it exists there, else
  relative to --root.  The config's dataset and out are resolved against --root.
- Skips (exit 0) when <out>/done.txt exists, unless --overwrite: then the trainer is started with done.txt still
  present; train_matched.py removes it and resets attempts.txt (a rerun of a finished run starts at n_attempts 1).
- Duplicate guard: holds an exclusive non-blocking flock on <out>/.run.lock while the child runs;
  if another process holds it (the same run still executing, e.g. after an array was resubmitted
  too early), this one skips with exit 0.  Where the file system refuses flock the run proceeds
  with a warning (no guard; resubmit only after squeue shows the earlier tasks gone).
- Dispatch: models A, B, D, G, GB -> train_matched.py (next to this file), as [sys.executable, '-I', '-B',
  '-u', script, '--config', CFG, '--dataset', DATASET, '--out', OUT, '--root', ROOT] + the given
  overrides (--device, --max-frames, --max-epochs; train_matched.py refuses the last two in row mode, which every
  run of this experiment uses).  '-u' keeps log.txt current if the job is killed; '-B' writes no __pycache__ into
  the scripts directory.  The child runs with cwd = --root.
- The child's stdout and stderr go to <out>/log.txt (appended, one header and one footer line
  per attempt; the footer is written after the child exits, so log.txt may be newer than
  done.txt); this process prints one start and one end line, plus the log tail on failure.
  The log tail printed here is what train_matched.py wrote; train_matched.py writes no test-split error
  number to log.txt (test frame counts only; PRE_SPEC 6 "Blind metrics"), so this file prints none either.
- Exit code = the child's code, except: killed by signal s -> 128 + s, and 255 -> 254 (xargs
  stops reading its input when a command exits with 255).  train_matched.py exits 3 on a checkpoint fingerprint
  mismatch and 75 from its stop-after test hooks.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import datetime
import errno
import json
import socket
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TORCH_MODELS = ('A', 'B', 'D', 'G', 'GB')
SKLEARN_MODELS = ()
TRAIN_SCRIPT = 'train_matched.py'


def now():
    return datetime.datetime.now().isoformat(timespec='seconds')


def resolve(p, root):
    p = os.path.expanduser(p)
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(root, p))


def tail(path, n=25):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 20000))
            lines = f.read().decode('utf-8', 'replace').splitlines()
        return lines[-n:]
    except OSError:
        return []


def acquire_run_lock(out):
    """Exclusive non-blocking flock on <out>/.run.lock: (open file or None, state) with state
    'locked', 'busy' (held by another process) or 'unsupported' (no flock here)."""
    try:
        import fcntl
    except ImportError:
        return None, 'unsupported'
    try:
        f = open(os.path.join(out, '.run.lock'), 'a+')
    except OSError:
        return None, 'unsupported'
    try:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        f.close()
        if isinstance(e, BlockingIOError) or e.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
            return None, 'busy'
        return None, 'unsupported'
    return f, 'locked'


def build_cmd(script, cfg_path, dataset, out, root, device=None, max_frames=None, max_epochs=None,
              model=None):
    """The child's argv (train.py's CLI form; --root forwarded)."""
    cmd = [sys.executable, '-I', '-B', '-u', script, '--config', cfg_path,
           '--dataset', dataset, '--out', out, '--root', root]
    if device is not None:
        cmd += ['--device', device]
    if max_frames is not None:
        cmd += ['--max-frames', str(max_frames)]
    if max_epochs is not None and (model is None or model in TORCH_MODELS):
        cmd += ['--max-epochs', str(max_epochs)]
    return cmd


def main(argv=None):
    ap = argparse.ArgumentParser(description='Run one matched-experiment config with done.txt resumability.')
    ap.add_argument('--config', required=True)
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--device', default=None, choices=('auto', 'cuda', 'cpu'))
    ap.add_argument('--max-epochs', type=int, default=None)
    ap.add_argument('--max-frames', type=int, default=None)
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)

    root = os.path.abspath(os.path.expanduser(args.root))
    cfg_arg = os.path.expanduser(args.config)
    if os.path.isabs(cfg_arg):
        cfg_path = cfg_arg
    elif os.path.exists(cfg_arg):
        cfg_path = os.path.abspath(cfg_arg)
    else:
        cfg_path = os.path.join(root, cfg_arg)
    try:
        with open(cfg_path) as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        print('[run_config_matched] %s cannot read config %s: %s' % (now(), cfg_path, e), flush=True)
        return 2
    model = str(cfg.get('model'))
    run_name = cfg.get('run_name', os.path.splitext(os.path.basename(cfg_path))[0])
    if model in TORCH_MODELS:
        script = os.path.join(HERE, TRAIN_SCRIPT)
    else:
        print('[run_config_matched] %s %s: unknown model %r (this dispatcher handles %s)'
              % (now(), run_name, model, TORCH_MODELS), flush=True)
        return 2
    if 'dataset' not in cfg or 'out' not in cfg:
        print('[run_config_matched] %s %s: config lacks dataset/out' % (now(), run_name), flush=True)
        return 2
    dataset = resolve(cfg['dataset'], root)
    out = resolve(cfg['out'], root)
    done = os.path.join(out, 'done.txt')
    if os.path.exists(done) and not args.overwrite:
        print('[run_config_matched] %s skip %s: %s exists' % (now(), run_name, done), flush=True)
        return 0
    if not os.path.exists(script):
        print('[run_config_matched] %s %s: missing %s' % (now(), run_name, script), flush=True)
        return 2
    os.makedirs(out, exist_ok=True)
    lock, lock_state = acquire_run_lock(out)
    if lock_state == 'busy':
        print('[run_config_matched] %s skip %s: %s is held by another process (the run is executing '
              'elsewhere)' % (now(), run_name, os.path.join(out, '.run.lock')), flush=True)
        return 0
    if lock_state == 'unsupported':
        print('[run_config_matched] %s %s: WARNING: no flock in %s; no guard against a second concurrent '
              'execution' % (now(), run_name, out), flush=True)
    try:
        return _run_locked(args, cfg_path, model, run_name, script, dataset, out, done, root)
    finally:
        if lock is not None:
            lock.close()


def _run_locked(args, cfg_path, model, run_name, script, dataset, out, done, root):
    if os.path.exists(done) and not args.overwrite:      # finished while we waited for the lock
        print('[run_config_matched] %s skip %s: %s exists' % (now(), run_name, done), flush=True)
        return 0
    # --overwrite of a finished run: done.txt is left in place for train_matched.py, which removes it itself and
    # treats the start as a rerun of a finished run (attempts.txt reset, so n_attempts restarts at 1; review F2).
    # Deleting it here would hide the finished state from the trainer and count the rerun as a second attempt.

    cmd = build_cmd(script, cfg_path, dataset, out, root, device=args.device,
                    max_frames=args.max_frames, max_epochs=args.max_epochs, model=model)

    log_path = os.path.join(out, 'log.txt')
    slurm = '%s %s_%s' % (os.environ.get('SLURM_JOB_ID', '-'),
                          os.environ.get('SLURM_ARRAY_JOB_ID', '-'),
                          os.environ.get('SLURM_ARRAY_TASK_ID', '-'))
    print('[run_config_matched] %s start %s (%s) on %s' % (now(), run_name, model, socket.gethostname()),
          flush=True)
    t0 = time.time()
    with open(log_path, 'a') as lf:
        lf.write('===== %s start %s host %s slurm %s\n===== cmd %s\n'
                 % (now(), run_name, socket.gethostname(), slurm, ' '.join(cmd)))
        lf.flush()
        try:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=root)
            rc = proc.returncode
        except OSError as e:
            lf.write('run_config_matched: cannot start child: %s\n' % e)
            rc = 2
        elapsed = time.time() - t0
        lf.write('===== %s end %s rc %d after %.1f s\n' % (now(), run_name, rc, elapsed))
    if rc < 0:
        rc = 128 + (-rc)
    if rc == 255:
        rc = 254
    print('[run_config_matched] %s end %s rc %d after %.0f s%s'
          % (now(), run_name, rc, elapsed, '' if rc == 0 else ' (see %s)' % log_path),
          flush=True)
    if rc != 0:
        for line in tail(log_path):
            print('    | ' + line, flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
