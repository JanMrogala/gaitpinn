#!/usr/bin/env python3
"""check_stamps.py - the post-fetch stamp checks of the matched experiment (PRE_SPEC.md 12 "Gate order" and C8: "The
build stamp in every run's config.json is checked after each fetch"; 13 step 4 "Then the stamp checks, ...").  Run
after every fetch (k1a, stage1, stage2, asp, div), before selection, projection or any later gate reads the runs.

  python3 -I -B scripts/tests/check_stamps.py --runs runs [--stages k1a,stage1,...] [--configs configs_matched]
      [--children data/folds] [--freeze results/eval_files/code_sha256_freeze1.txt] [--out FILE] [--overwrite]
  python3 -I -B scripts/tests/check_stamps.py --selftest      (synthetic runs, PASS and planted FAIL cases)

For every run directory runs/<stage>/<run> (names parsed by matched_common.parse_run_name) it requires:
  (1) the uploaded cfg configs_matched/<stage>/cfg/<run>.json exists and its sha256 is the one listed in that stage's
      MANIFEST.sha256 (--cfg-flat DIR: <DIR>/<run>.json, no manifest; for the smoke runs);
  (2) config.json run_name, arm, model, seed, config_id and the whole experiment block (name, stage, fold, cell, seed,
      write_wrench, plan_final_sha256, selection_sha256, tier, k1b_kill, created_utc) equal the cfg's; config.json
      dataset and out (absolute: the dispatcher resolves them against WORK) end with the cfg's relative paths;
      and config.json hparams equal models_matched.resolve_hparams_matched(model, cfg hparams);
  (3) cadence 'rows', ignored_hparams ["patience", "max_epochs"], and val_every_rows / patience_checks / max_checks
      equal to CADENCE (CADENCE_K1A for stage k1a; --cadence-from-cfg: the cfg's values, smoke runs only);
  (4) the build stamp: config.json build.sources lists exactly the 7 training-side sources (matched_common.py,
      models_matched.py, data_loading_matched.py, train_matched.py, data_loading.py, models.py, train.py), each with
      the sha256 that the code-freeze-1 record lists for that file name, and build.code_sha256 equals the combined
      hash recomputed from the record (the train_matched.build_stamp algorithm);
  (5) G and GB: tcn_conv_impl 'gemm' in config.json (and in metrics.json);
  (6) config.json child_digest equals the child's meta.json child_digest (<children>/<basename of the cfg dataset>);
      config.json overrides only name dataset, out, root, device or threads (never seed, max_epochs, max_frames);
  (7) complete runs (done.txt): metrics.json cadence 'rows' with the same three cadence values, test_val_sequence
      null (no test hook), build_code_sha256 and fingerprint equal to config.json's.
The freeze record is read as sha256sum lines ('<hex>  <path>', '#' comments); a file name listed twice with two
different hashes is an error.  A run without done.txt is checked for (1)-(6) and counted as incomplete.

Printed and written: PASS/FAIL lines naming runs and checks, and counts.  No metric value is read except the keys
named in (7), none of which is an error or RMSE.  Fetched files are untrusted data (json.load only).
Exit 0 if every check passes, 1 otherwise.
"""
import sys, os  # noqa: E401
HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402

import matched_common as MC  # noqa: E402

MC.add_import_paths()

STAGES = ('k1a', 'stage1', 'stage2', 'asp', 'div')
TRAINING_SOURCES = ('matched_common.py', 'models_matched.py', 'data_loading_matched.py', 'train_matched.py',
                    'data_loading.py', 'models.py', 'train.py')
CADENCE_KEYS = ('val_every_rows', 'patience_checks', 'max_checks')
CFG_KEYS = ('run_name', 'arm', 'model', 'seed', 'config_id', 'dataset', 'out', 'experiment')
PATH_KEYS = ('dataset', 'out')
ALLOWED_OVERRIDES = {'dataset', 'out', 'root', 'device', 'threads'}
TCN_MODELS = ('G', 'GB')
SHA_LINE = re.compile(r'^([0-9a-f]{64})\s+\*?(\S.*?)\s*$')


def combined_hash(sources):
    """train_matched.build_stamp's combined hash of {file name: sha256}."""
    h = hashlib.sha256()
    for name in sorted(sources):
        h.update(name.encode())
        h.update(sources[name].encode())
    return h.hexdigest()


def read_freeze(path):
    """{basename: sha256} of a sha256sum-format record; raises on a basename listed with two different hashes."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            m = SHA_LINE.match(line)
            if not m:
                continue
            b = os.path.basename(m.group(2))
            if b in out and out[b] != m.group(1):
                raise ValueError('%s: %s listed with two different sha256 values' % (path, b))
            out[b] = m.group(1)
    return out


def read_manifest(path):
    out = {}
    with open(path) as f:
        for line in f:
            m = SHA_LINE.match(line.strip())
            if m:
                out[m.group(2)] = m.group(1)
    return out


def canon(obj):
    return json.dumps(obj, sort_keys=True)


class StampChecker:
    def __init__(self, runs, configs=None, children=None, freeze=None, stages=STAGES, cfg_flat=None,
                 cadence_from_cfg=False):
        self.runs = os.path.abspath(runs)
        self.configs = os.path.abspath(configs) if configs else None
        self.cfg_flat = os.path.abspath(cfg_flat) if cfg_flat else None
        self.children = os.path.abspath(children) if children else None
        self.stages = list(stages)
        self.cadence_from_cfg = bool(cadence_from_cfg)
        self.lines = []
        self.ok = True
        self.counts = dict(runs=0, complete=0, incomplete=0, failing=0)
        self.freeze = None
        self.freeze_err = None
        try:
            self.freeze = read_freeze(freeze) if freeze else None
            if freeze and not self.freeze:
                self.freeze_err = 'no sha256 line in %s' % freeze
        except (OSError, ValueError) as e:
            self.freeze_err = str(e)
        self._manifest = {}
        self._digest = {}
        import models_matched as MM
        self.resolve = MM.resolve_hparams_matched

    def say(self, ok, text):
        self.lines.append('%s %s' % ('PASS' if ok else 'FAIL', text))
        if not ok:
            self.ok = False

    def cfg_of(self, stage, name):
        """(cfg dict or None, problem or None)."""
        if self.cfg_flat:
            p = os.path.join(self.cfg_flat, name + '.json')
            if not os.path.exists(p):
                return None, 'cfg %s missing' % p
            return json.load(open(p)), None
        rel = 'cfg/%s.json' % name
        p = os.path.join(self.configs, stage, rel)
        if not os.path.exists(p):
            return None, 'uploaded cfg configs_matched/%s/%s missing' % (stage, rel)
        if stage not in self._manifest:
            mp = os.path.join(self.configs, stage, 'MANIFEST.sha256')
            self._manifest[stage] = read_manifest(mp) if os.path.exists(mp) else None
        man = self._manifest[stage]
        if man is None:
            return None, 'configs_matched/%s/MANIFEST.sha256 missing' % stage
        if man.get(rel) != MC.sha256_file(p):
            return None, 'cfg %s differs from MANIFEST.sha256' % rel
        return json.load(open(p)), None

    def digest(self, child):
        if child not in self._digest:
            p = os.path.join(self.children, child, 'meta.json')
            self._digest[child] = json.load(open(p)).get('child_digest') if os.path.exists(p) else None
        return self._digest[child]

    def expected_build(self):
        if self.freeze is None:
            return None, self.freeze_err or 'no code-freeze-1 record given'
        miss = [s for s in TRAINING_SOURCES if s not in self.freeze]
        if miss:
            return None, 'code-freeze-1 record lacks %s' % ', '.join(miss)
        src = {s: self.freeze[s] for s in TRAINING_SOURCES}
        return dict(sources=src, code_sha256=combined_hash(src)), None

    def check_run(self, stage, name, path, want_build):
        bad = []
        cfgp = os.path.join(path, 'config.json')
        if not os.path.exists(cfgp):
            return ['config.json missing'], False
        c = json.load(open(cfgp))
        cfg, why = self.cfg_of(stage, name)
        if cfg is None:
            bad.append(why)
        else:
            for k in CFG_KEYS:
                if k in PATH_KEYS:
                    # the dispatcher passes --dataset/--out resolved against WORK: config.json holds the absolute
                    # path, which must end with the cfg's relative path
                    got, want = os.path.normpath(str(c.get(k))), os.path.normpath(str(cfg.get(k)))
                    if not (got == want or got.endswith(os.sep + want)):
                        bad.append('config.json %s %s does not end with the cfg value %s' % (k, got, want))
                elif canon(c.get(k)) != canon(cfg.get(k)):
                    bad.append('config.json %s differs from the uploaded cfg' % k)
            try:
                want_hp = self.resolve(str(cfg.get('model')), copy.deepcopy(cfg.get('hparams') or {}))
                if canon(c.get('hparams')) != canon(want_hp):
                    bad.append('config.json hparams differ from resolve_hparams_matched(cfg hparams)')
            except Exception as e:  # noqa: BLE001
                bad.append('cfg hparams do not resolve: %s' % e)
        hp = c.get('hparams') or {}
        if self.cadence_from_cfg and cfg is not None:
            want_cad = {k: (cfg.get('hparams') or {}).get(k) for k in CADENCE_KEYS}
        else:
            want_cad = dict(MC.CADENCE_K1A if stage == 'k1a' else MC.CADENCE)
        if c.get('cadence') != 'rows' or {k: hp.get(k) for k in CADENCE_KEYS} != want_cad:
            bad.append('cadence %s %s, expected rows %s' % (c.get('cadence'), {k: hp.get(k) for k in CADENCE_KEYS},
                                                            want_cad))
        if c.get('ignored_hparams') != ['patience', 'max_epochs']:
            bad.append('ignored_hparams %s' % c.get('ignored_hparams'))
        b = c.get('build') or {}
        if want_build is None:
            bad.append('build stamp not checkable (%s)' % self.expected_build()[1])
        else:
            srcs = b.get('sources') or {}
            if sorted(srcs) != sorted(TRAINING_SOURCES):
                bad.append('build.sources lists %s' % sorted(srcs))
            diff = [s for s in TRAINING_SOURCES if srcs.get(s) != want_build['sources'][s]]
            if diff:
                bad.append('build.sources differ from code freeze 1: %s' % ', '.join(diff))
            if b.get('code_sha256') != want_build['code_sha256']:
                bad.append('build.code_sha256 differs from the code-freeze-1 combined hash')
            if srcs and combined_hash(srcs) != b.get('code_sha256'):
                bad.append('build.code_sha256 is not the combined hash of build.sources')
        model = str(c.get('model'))
        if model in TCN_MODELS and c.get('tcn_conv_impl') != 'gemm':
            bad.append('config.json tcn_conv_impl %r (gemm required)' % c.get('tcn_conv_impl'))
        if self.children is not None:
            child = os.path.basename(os.path.normpath(str((cfg or c).get('dataset') or '')))
            d = self.digest(child)
            if d is None:
                bad.append('child %s has no meta.json child_digest under %s' % (child, self.children))
            elif c.get('child_digest') != d:
                bad.append('config.json child_digest differs from child %s' % child)
        ov = set((c.get('overrides') or {}).keys())
        if not ov <= ALLOWED_OVERRIDES:
            bad.append('overrides %s' % sorted(ov - ALLOWED_OVERRIDES))
        done = os.path.exists(os.path.join(path, 'done.txt'))
        if done:
            mp = os.path.join(path, 'metrics.json')
            if not os.path.exists(mp):
                bad.append('done.txt without metrics.json')
            else:
                m = json.load(open(mp))
                if m.get('cadence') != 'rows' or {k: m.get(k) for k in CADENCE_KEYS} != want_cad:
                    bad.append('metrics.json cadence %s %s' % (m.get('cadence'), {k: m.get(k) for k in CADENCE_KEYS}))
                if m.get('test_val_sequence') is not None:
                    bad.append('metrics.json test_val_sequence is set (test hook used)')
                if m.get('build_code_sha256') != b.get('code_sha256'):
                    bad.append('metrics.json build_code_sha256 differs from config.json')
                if m.get('fingerprint') != c.get('fingerprint'):
                    bad.append('metrics.json fingerprint differs from config.json')
                if model in TCN_MODELS and m.get('tcn_conv_impl') != 'gemm':
                    bad.append('metrics.json tcn_conv_impl %r (gemm required)' % m.get('tcn_conv_impl'))
        return bad, done

    def run_all(self):
        want_build, why = self.expected_build()
        self.say(want_build is not None, 'code-freeze-1 record: %s' % ('%d training-side sources, combined hash %s'
                                                                      % (len(TRAINING_SOURCES),
                                                                         want_build['code_sha256'][:16])
                                                                      if want_build else why))
        n_stage = 0
        for stage in self.stages:
            d = os.path.join(self.runs, stage)
            if not os.path.isdir(d):
                continue
            n_stage += 1
            n = nb = ninc = 0
            for name in sorted(os.listdir(d)):
                p = os.path.join(d, name)
                if not os.path.isdir(p):
                    continue
                try:
                    MC.parse_run_name(name)
                except ValueError:
                    continue
                bad, done = self.check_run(stage, name, p, want_build)
                n += 1
                ninc += int(not done)
                if bad:
                    nb += 1
                    self.say(False, '%s/%s: %s' % (stage, name, '; '.join(bad)))
            self.counts['runs'] += n
            self.counts['incomplete'] += ninc
            self.counts['complete'] += n - ninc
            self.counts['failing'] += nb
            self.say(nb == 0 and n > 0, 'stage %s: %d runs checked (%d complete, %d without done.txt), %d failing'
                     % (stage, n, n - ninc, ninc, nb))
        self.say(n_stage > 0, '%d stage director%s under %s' % (n_stage, 'y' if n_stage == 1 else 'ies', self.runs))
        self.lines.append('%s stamp checks' % ('PASS' if self.ok else 'FAIL'))
        return self.ok


# ---------------------------------------------------------------- self-test
def _fake_run(root, stage, cfg, build, digest, done=True, conv='gemm'):
    """A run directory with the config.json / metrics.json keys train_matched.py writes (no training)."""
    import models_matched as MM
    d = os.path.join(root, stage, cfg['run_name'])
    os.makedirs(d, exist_ok=True)
    hp = MM.resolve_hparams_matched(cfg['model'], copy.deepcopy(cfg['hparams']))
    ds, out = os.path.join(MC.WORK, cfg['dataset']), os.path.join(MC.WORK, cfg['out'])
    c = dict(cfg, hparams=hp, cadence='rows', ignored_hparams=['patience', 'max_epochs'], build=build,
             child_digest=digest, fingerprint='f' * 16, dataset=ds, out=out,
             overrides={'dataset': ds, 'out': out, 'root': MC.WORK})
    m = dict(cadence='rows', test_val_sequence=None, build_code_sha256=build['code_sha256'], fingerprint='f' * 16,
             **{k: hp[k] for k in CADENCE_KEYS})
    if cfg['model'] in TCN_MODELS:
        c['tcn_conv_impl'] = conv
        m['tcn_conv_impl'] = conv
    MC.write_json_atomic(os.path.join(d, 'config.json'), c, overwrite=True)
    if done:
        MC.write_json_atomic(os.path.join(d, 'metrics.json'), m, overwrite=True)
        with open(os.path.join(d, 'done.txt'), 'w') as f:
            f.write('done\n')
    return d


def selftest():
    import contextlib
    import io
    import make_configs_matched as MK
    import train_matched as TM
    out = []

    def ok(cond, what):
        out.append(('PASS ' if cond else 'FAIL ') + what)
    td = tempfile.mkdtemp(prefix='stamps_')
    try:
        st = TM.build_stamp()
        ok(combined_hash(st['sources']) == st['code_sha256'] and sorted(st['sources']) == sorted(TRAINING_SOURCES),
           'combined_hash and TRAINING_SOURCES match train_matched.build_stamp')
        freeze = os.path.join(td, 'code_sha256_freeze1.txt')
        with open(freeze, 'w') as f:
            f.write('# code freeze 1 (synthetic)\n')
            for s in TRAINING_SOURCES:
                f.write('%s  exp_revision/matched/scripts/%s\n' % (st['sources'][s], s))
            f.write('%s  exp_revision/matched/data/folds/MANIFEST.json\n' % ('0' * 64))
        folds = os.path.join(td, 'folds.json')
        json.dump({'folds': [{'fold': i} for i in range(MC.N_FOLDS)]}, open(folds, 'w'))
        cfgs = os.path.join(td, 'configs_matched')
        plan = os.path.join(MC.BASE, 'plan_final', 'plan_final.json')
        with contextlib.redirect_stdout(io.StringIO()):
            for stage in ('k1a', 'stage1'):
                MK.main(['--stage', stage, '--folds', folds, '--plan', plan, '--out', cfgs, '--fold-list', '0',
                         '--created', '2026-11-06T21:00:00Z', '--overwrite'])
        children = os.path.join(td, 'children')
        os.makedirs(os.path.join(children, 'f00'))
        MC.write_json_atomic(os.path.join(children, 'f00', 'meta.json'), {'child_digest': 'digest-f00'})
        runs = os.path.join(td, 'runs')
        build = dict(sources=dict(st['sources']), code_sha256=st['code_sha256'])
        picks = {'k1a': [MC.run_name_k1a(a) for a in ('A', 'GB', 'GBdup')],
                 'stage1': [MC.run_name_main(0, a, MC.grid_of(a)[1][0], 0) for a in ('B', 'G', 'AS')]}
        for stage, names in picks.items():
            for n in names:
                cfg = json.load(open(os.path.join(cfgs, stage, 'cfg', n + '.json')))
                _fake_run(runs, stage, cfg, build, 'digest-f00', done=(n != picks['stage1'][2]))

        def check():
            c = StampChecker(runs, cfgs, children, freeze)
            return c.run_all(), c
        good, c = check()
        ok(good and c.counts == dict(runs=6, complete=5, incomplete=1, failing=0),
           'consistent synthetic runs pass (%s)' % c.counts)
        no_numbers = all(not re.search(r'\d\.\d', ln) for ln in c.lines)
        ok(no_numbers, 'output lines carry names and counts only')

        def planted(label, stage, name, edit, path='config.json', expect=None):
            p = os.path.join(runs, stage, name, path)
            keep = open(p).read()
            obj = json.loads(keep)
            edit(obj)
            MC.write_json_atomic(p, obj, overwrite=True)
            good_, c_ = check()
            hit = [ln for ln in c_.lines if ln.startswith('FAIL') and name in ln]
            ok(not good_ and hit and (expect is None or any(expect in ln for ln in hit)),
               'planted %s detected (%s)' % (label, hit[0][:110] if hit else 'not detected'))
            with open(p, 'w') as f:
                f.write(keep)
        g = picks['stage1'][1]
        k = picks['k1a'][0]
        planted('stale train_matched.py hash', 'stage1', g,
                lambda o: o['build']['sources'].update({'train_matched.py': '1' * 64}), expect='code freeze 1')
        planted('combined hash only', 'stage1', g, lambda o: o['build'].update(code_sha256='2' * 64),
                expect='combined hash')
        planted('conv instead of gemm (config.json)', 'stage1', g, lambda o: o.update(tcn_conv_impl='conv'),
                expect='gemm')
        planted('conv instead of gemm (metrics.json)', 'stage1', g, lambda o: o.update(tcn_conv_impl='conv'),
                path='metrics.json', expect='gemm')
        planted('max_checks 120 in a K1a run', 'k1a', k, lambda o: o['hparams'].update(max_checks=120),
                expect='cadence')
        planted('epoch cadence', 'stage1', g, lambda o: o.update(cadence='epoch'), expect='cadence')
        planted('test hook in metrics.json', 'stage1', g, lambda o: o.update(test_val_sequence='/tmp/x'),
                path='metrics.json', expect='test_val_sequence')
        planted('created_utc differs from the uploaded cfg', 'stage1', g,
                lambda o: o['experiment'].update(created_utc='2026-11-07T00:00:00Z'), expect='experiment')
        planted('seed override', 'stage1', g, lambda o: o['overrides'].update(seed=5), expect='overrides')
        planted('child_digest', 'k1a', k, lambda o: o.update(child_digest='other'), expect='child_digest')
        planted('dataset of another child', 'k1a', k, lambda o: o.update(dataset=MC.WORK + '/data/folds/f01'),
                expect='dataset')
        planted('metrics fingerprint', 'k1a', k, lambda o: o.update(fingerprint='0' * 16), path='metrics.json',
                expect='fingerprint')
        planted('hparams (lr)', 'stage1', picks['stage1'][0], lambda o: o['hparams'].update(lr=3e-4),
                expect='hparams')
        # a cfg edited after the manifest; a missing cfg; a freeze record without a training source
        cp = os.path.join(cfgs, 'stage1', 'cfg', picks['stage1'][0] + '.json')
        keep = open(cp).read()
        with open(cp, 'a') as f:
            f.write(' ')
        good_, c_ = check()
        ok(not good_ and any('MANIFEST' in ln for ln in c_.lines if ln.startswith('FAIL')),
           'planted cfg edit after MANIFEST.sha256 detected')
        with open(cp, 'w') as f:
            f.write(keep)
        os.rename(cp, cp + '.away')
        good_, c_ = check()
        ok(not good_ and any('missing' in ln for ln in c_.lines if ln.startswith('FAIL')), 'planted missing cfg detected')
        os.rename(cp + '.away', cp)
        f2 = os.path.join(td, 'freeze_short.txt')
        with open(f2, 'w') as f:
            f.writelines(ln for ln in open(freeze) if 'models.py' not in ln or 'models_matched' in ln)
        c2 = StampChecker(runs, cfgs, children, f2)
        ok(not c2.run_all() and 'lacks models.py' in c2.lines[0], 'freeze record without models.py refused')
        c3 = StampChecker(runs, cfgs, children, None)
        ok(not c3.run_all(), 'no freeze record: FAIL')
        good, c = check()
        ok(good, 'all checks pass again after the faults are removed')
    finally:
        shutil.rmtree(td, ignore_errors=True)
    for ln in out:
        print(ln)
    allok = all(ln.startswith('PASS') for ln in out)
    print('check_stamps selftest %s (%d checks)' % ('PASS' if allok else 'FAIL', len(out)))
    return 0 if allok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument('--runs', default=os.path.join(MC.BASE, 'runs'))
    ap.add_argument('--stages', default=','.join(STAGES))
    ap.add_argument('--configs', default=os.path.join(MC.BASE, 'configs_matched'))
    ap.add_argument('--cfg-flat', default=None, help='directory of <run>.json cfg files (smoke runs; no manifest)')
    ap.add_argument('--children', default=os.path.join(MC.BASE, 'data', 'folds'))
    ap.add_argument('--freeze', default=os.path.join(MC.BASE, 'results', 'eval_files', 'code_sha256_freeze1.txt'))
    ap.add_argument('--cadence-from-cfg', action='store_true', help='smoke runs only: cadence values from the cfg')
    ap.add_argument('--out', default=None)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    stages = [s for s in a.stages.split(',') if s]
    if any(s not in STAGES for s in stages):
        raise SystemExit('unknown stage in %s' % a.stages)
    c = StampChecker(a.runs, a.configs, a.children, a.freeze if os.path.exists(a.freeze) else None, stages,
                     cfg_flat=a.cfg_flat, cadence_from_cfg=a.cadence_from_cfg)
    if not os.path.exists(a.freeze):
        c.freeze_err = 'code-freeze-1 record %s does not exist' % a.freeze
    ok = c.run_all()
    text = '\n'.join(c.lines) + '\n'
    print(text, end='')
    if a.out:
        MC.write_text_atomic(a.out, text, overwrite=a.overwrite)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
