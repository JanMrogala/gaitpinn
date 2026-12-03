#!/usr/bin/env python3
"""G0 (PLAN_multi_dataset.md section 3.2): path-safe extraction of the Dimitrov 2023 subject zips.

    python3 -I -B g0_extract.py --zips DIR --out DIR [--only P01,P02]

Every member is checked before writing: no absolute path, no '..' component, no backslash, no
symlink entries, must start with 'Pxx/'; '__MACOSX/' and '.DS_Store' members are skipped (macOS
resource forks); nothing is ever executed.  Writes OUT/Pxx/... and prints one summary line per zip
(members written, skipped, bytes) plus a JSON inventory OUT/extract_manifest.json.
"""
import argparse, json, os, stat, sys, zipfile, hashlib, time

def safe(name, subj):
    if not name or name.startswith('/') or '\\' in name:
        return False
    parts = name.split('/')
    if any(p in ('..', '') for p in parts[:-1]) or parts[-1] == '..':
        return False
    return parts[0] == subj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zips', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    only = set(s for s in a.only.split(',') if s)
    os.makedirs(a.out, exist_ok=True)
    manifest = {}
    for zname in sorted(os.listdir(a.zips)):
        if not zname.lower().endswith('.zip'):
            continue
        subj = zname[:-4]
        if only and subj not in only:
            continue
        zp = os.path.join(a.zips, zname)
        t0 = time.time()
        n_w = n_skip = n_bad = 0
        nbytes = 0
        files = []
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                name = info.filename
                if name.startswith('__MACOSX/') or os.path.basename(name) == '.DS_Store':
                    n_skip += 1
                    continue
                if (info.external_attr >> 16) & 0o170000 == stat.S_IFLNK:
                    n_bad += 1; print('SKIP symlink', name); continue
                if not safe(name, subj):
                    n_bad += 1; print('SKIP unsafe', name); continue
                dest = os.path.join(a.out, name)
                if name.endswith('/'):
                    os.makedirs(dest, exist_ok=True)
                    continue
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with zf.open(info) as src, open(dest, 'wb') as dst:
                    h = hashlib.md5()
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk: break
                        dst.write(chunk); h.update(chunk)
                os.chmod(dest, 0o644)
                n_w += 1; nbytes += info.file_size
                files.append({'path': name, 'size': info.file_size, 'md5': h.hexdigest()})
        manifest[subj] = {'zip': zname, 'written': n_w, 'skipped_macos': n_skip, 'rejected': n_bad,
                          'bytes': nbytes, 'files': files}
        print(f'{zname}: written {n_w}, skipped {n_skip}, rejected {n_bad}, {nbytes/1e6:.1f} MB, {time.time()-t0:.1f} s')
    with open(os.path.join(a.out, 'extract_manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=1)
    return 0

if __name__ == '__main__':
    sys.exit(main())
