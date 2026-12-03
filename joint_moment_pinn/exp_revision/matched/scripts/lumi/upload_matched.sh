#!/bin/bash
# Upload the matched physics-layer experiment to LUMI (exp_revision/matched/PRE_SPEC.md 4 "Built once, locally",
# 11.4 "LUMI", 12 C8, 13 step 2, 16.13).  Modelled on exp_pde_pinn/scripts/lumi/upload_pde.sh (same REMOTE, ssh
# options and rsync excludes).  WORK = /scratch/PROJECT_ID/USERNAME/exp_matched.  Run locally:
#   bash upload_matched.sh scripts   # exp_revision/matched/scripts/*.py and camargo/scripts/{data_loading,models,
#                                    # train}.py -> WORK/scripts_matched/; scripts/lumi/*.sbatch -> WORK/scripts_matched/lumi/
#                                    # (never WORK/scripts/; scripts/tests/ stays local)
#   bash upload_matched.sh children  # data/folds/<child>/{frames.npz,trials.csv,meta.json,seg_table.npz,SHA256SUMS}
#                                    # and data/folds/MANIFEST.json -> WORK/data/folds/ (the 5 array links are NOT
#                                    # uploaded; 'layout' recreates them)
#   bash upload_matched.sh layout    # WORK dirs; WORK/data/dataset_a7 -> ../../camargo_pinn/data/dataset_a7; in every
#                                    # uploaded child the links X.npy Y.npy tau0n.npy Bg.npy w_bw.npy ->
#                                    # ../../dataset_a7/<name>, compared by readlink with the local links; then
#                                    # 'sha256sum -c --strict SHA256SUMS' in every child (gate C8, data part); the
#                                    # LUMI dataset_a7 meta.json, frames.npz and trials.csv must have the sha256 of
#                                    # the local ones (CONTENT digest since amendment M1: meta.json without
#                                    # derived_from, frames.npz arrays, trials.csv, X/Y/Bg/tau0n/w_bw arrays),
#                                    # and every local child's meta parent.created must equal the
#                                    # local dataset_a7 created stamp (the children are row-indexed against it)
#   bash upload_matched.sh configs   # configs_matched/ -> WORK/configs_matched/ (cfg/, chunks/, plan.csv, submit.txt,
#                                    # MANIFEST.sha256, build.json); then 'sha256sum -c --strict MANIFEST.sha256' per
#                                    # stage on LUMI
#   bash upload_matched.sh check     # gate C8 parity: the layout checks, the sha256 of every uploaded script equal
#                                    # locally and on LUMI, every configs_matched/<stage>/MANIFEST.sha256 equal locally
#                                    # and on LUMI and verified there (equal cfg bytes => equal created_utc);
#                                    # writes results/eval_files/c8_lumi_parity.txt (PASS/FAIL lines)
#   bash upload_matched.sh all       # scripts children layout configs check
#   bash upload_matched.sh print-layout   # print the remote shell script of 'layout' (no ssh)
# Order before the first sbatch (12 "Gate order"): code freeze 1 hash, then scripts, children, layout, configs, check.
# Nothing is uploaded into data/dataset_a7 (a symlink to the read-only Camargo data).  rsync never deletes remote
# files: stale chunk files on LUMI are never referenced because submit.txt lists the chunks it uses.
set -euo pipefail
REMOTE=lumi.csc.fi
WORK=/scratch/PROJECT_ID/USERNAME/exp_matched
ROOT=/path/to/pinn_feasibility
EXP=$ROOT/exp_revision/matched
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=40)
RSYNC=(rsync -az --info=progress2 -e "ssh -o BatchMode=yes -o ConnectTimeout=40" --exclude '*.tmp' --exclude '*.tmp[0-9]*' --exclude '__pycache__' --exclude '*.bak*' --exclude '.*.tmp')
CAMARGO_COPIES=(data_loading.py models.py train.py)
LINKS=(X.npy Y.npy tau0n.npy Bg.npy w_bw.npy)
CHILD_FILES=(frames.npz trials.csv meta.json seg_table.npz SHA256SUMS)
CHILD_RE='^f[0-9][0-9](_(k2V|k4V|k8V|k16V|k4all|k8all))?$'
PARENT_FILES=(meta.json frames.npz trials.csv)
PY=${PYTHON:-python3}

check_parent_local() {
    # the local parent data/dataset_a7 is the build every child was made from: each child's meta.json
    # parent.created equals data/dataset_a7/meta.json created (review DL1)
    "$PY" -I -B - "$EXP/data/dataset_a7/meta.json" "$EXP/data/folds" <<'PYEOF'
import json, os, sys
created = json.load(open(sys.argv[1])).get('created')
root = sys.argv[2]
bad = []
n = 0
if os.path.isdir(root):
    for c in sorted(os.listdir(root)):
        p = os.path.join(root, c, 'meta.json')
        if not os.path.isfile(p):
            continue
        n += 1
        par = (json.load(open(p)).get('parent') or {})
        if par.get('name') != 'dataset_a7' or par.get('created') != created:
            bad.append(c)
if bad:
    sys.exit('children %s were not built from the local dataset_a7 (created %s)' % (', '.join(bad[:5]), created))
print('local parent check: %d children built from dataset_a7 created %s' % (n, created), file=sys.stderr)
PYEOF
}

children_local() {
    # names of the local child directories (sorted), checked against CHILD_RE
    local d=$EXP/data/folds
    if [ ! -d "$d" ]; then return 0; fi
    find "$d" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | LC_ALL=C sort | grep -E "$CHILD_RE" || true
}

up_scripts() {
    echo "== scripts -> $REMOTE:$WORK/scripts_matched/"
    local src=()
    for f in "${CAMARGO_COPIES[@]}"; do
        if [ ! -f "$ROOT/camargo/scripts/$f" ]; then echo "missing $ROOT/camargo/scripts/$f" >&2; exit 2; fi
        src+=("$ROOT/camargo/scripts/$f")
    done
    for f in "$EXP"/scripts/*.py; do
        b=$(basename "$f")
        for c in "${CAMARGO_COPIES[@]}"; do
            if [ "$b" = "$c" ]; then echo "scripts/$b would shadow the camargo copy" >&2; exit 2; fi
        done
    done
    "${SSH[@]}" "$REMOTE" "mkdir -p $WORK/scripts_matched/lumi"
    "${RSYNC[@]}" "${src[@]}" "$REMOTE:$WORK/scripts_matched/"
    "${RSYNC[@]}" "$EXP"/scripts/*.py "$REMOTE:$WORK/scripts_matched/"
    "${RSYNC[@]}" "$EXP"/scripts/lumi/*.sbatch "$REMOTE:$WORK/scripts_matched/lumi/"
}

up_children() {
    local names
    names=$(children_local)
    if [ -z "$names" ]; then echo "no child directories in $EXP/data/folds (run build_children.py)" >&2; exit 2; fi
    echo "== children ($(echo "$names" | wc -l)) -> $REMOTE:$WORK/data/folds/ (without the array links)"
    for c in $names; do
        for f in "${CHILD_FILES[@]}"; do
            if [ ! -f "$EXP/data/folds/$c/$f" ] || [ -L "$EXP/data/folds/$c/$f" ]; then
                echo "child $c lacks the regular file $f" >&2; exit 2
            fi
        done
    done
    if [ ! -f "$EXP/data/folds/MANIFEST.json" ]; then echo "missing $EXP/data/folds/MANIFEST.json" >&2; exit 2; fi
    "${SSH[@]}" "$REMOTE" "mkdir -p $WORK/data/folds"
    local inc=()
    for f in "${CHILD_FILES[@]}"; do inc+=(--include "/*/$f"); done
    "${RSYNC[@]}" --include '/MANIFEST.json' --include '/f*/' "${inc[@]}" --exclude '*' \
        "$EXP/data/folds/" "$REMOTE:$WORK/data/folds/"
}

parent_digest_py() {
    # prints a python program: argv[1] = a dataset_a7 directory -> one sha256 over its content (see layout_script)
    cat <<'DIGPY'
import hashlib, json, os, sys
import numpy as np
d = sys.argv[1]
h = hashlib.sha256()
def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != 'derived_from'}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o
h.update(json.dumps(strip(json.load(open(os.path.join(d, 'meta.json')))), sort_keys=True).encode())
z = np.load(os.path.join(d, 'frames.npz'), allow_pickle=False)
for k in sorted(z.files):
    a = np.ascontiguousarray(z[k])
    h.update(('%s|%s|%s' % (k, a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
h.update(open(os.path.join(d, 'trials.csv'), 'rb').read())
for n in ('X', 'Y', 'Bg', 'tau0n', 'w_bw'):
    a = np.load(os.path.join(d, n + '.npy'), mmap_mode='r', allow_pickle=False)
    h.update(('%s|%s|%s' % (n, a.dtype.str, a.shape)).encode())
    for i in range(0, a.shape[0], 1 << 20):
        h.update(np.ascontiguousarray(a[i:i + (1 << 20)]).tobytes())
print(h.hexdigest())
DIGPY
}
layout_script() {
    # the remote shell script of 'layout' (links, readlink comparison, sha256sum); prints PASS/FAIL lines
    local names expect
    names=$(children_local)
    echo "set -u; cd $WORK || exit 2"
    echo "mkdir -p scripts_matched/lumi data/folds configs_matched results_matched logs"
    echo "ln -sfn ../../camargo_pinn/data/dataset_a7 data/dataset_a7"
    echo "fail=0"
    echo "if test -f data/dataset_a7/meta.json && test -e data/dataset_a7/Y.npy; then echo 'PASS dataset_a7 link'; else echo 'FAIL dataset_a7 link'; fail=1; fi"
    # the LUMI parent has the same CONTENT as the local dataset_a7 the children were built from (amendment M1,
    # 2026-11-06): the two copies were built separately on each machine, so meta.json differs in its derived_from
    # paths and frames.npz in its zip member metadata.  Compared: meta.json without any 'derived_from' key
    # (canonical JSON), every frames.npz array (dtype, shape, bytes), trials.csv bytes, and the five row arrays
    # X, Y, Bg, tau0n, w_bw (dtype, shape, bytes).  The digest code below runs identically on both machines.
    local want
    want=$(parent_digest_py | "$PY" -I -B - "$EXP/data/dataset_a7")
    echo "cat > /tmp/parent_digest_\$\$.py <<'DIGEOF'"
    parent_digest_py
    echo "DIGEOF"
    echo "got=\$(cd /tmp && python3 -I -B /tmp/parent_digest_\$\$.py $WORK/data/dataset_a7); rm -f /tmp/parent_digest_\$\$.py"
    echo "if [ \"\$got\" = '$want' ]; then echo 'PASS dataset_a7 parent content identical to the local build ($want)'; else echo \"FAIL dataset_a7 parent content differs: local $want LUMI \$got\"; fail=1; fi"
    for c in $names; do
        echo "if [ -d data/folds/$c ]; then"
        for l in "${LINKS[@]}"; do
            expect=$(readlink "$EXP/data/folds/$c/$l" 2>/dev/null || echo "../../dataset_a7/$l")
            echo "  ln -sfn '$expect' data/folds/$c/$l"
            echo "  if [ \"\$(readlink data/folds/$c/$l)\" = '$expect' ] && [ -e data/folds/$c/$l ]; then :; else echo 'FAIL link $c/$l'; fail=1; fi"
        done
        echo "  if (cd data/folds/$c && sha256sum -c --strict --quiet SHA256SUMS); then echo 'PASS $c links and SHA256SUMS'; else echo 'FAIL $c SHA256SUMS'; fail=1; fi"
        echo "else echo 'FAIL $c not uploaded'; fail=1; fi"
    done
    echo "exit \$fail"
}

up_layout() {
    echo "== layout: $REMOTE:$WORK (dirs, dataset_a7 link, child links, readlink and sha256sum checks)"
    if [ -d "$EXP/data/folds" ]; then
        for c in $(children_local); do
            for l in "${LINKS[@]}"; do
                if [ ! -L "$EXP/data/folds/$c/$l" ]; then echo "local $c/$l is not a symlink" >&2; exit 2; fi
            done
        done
    fi
    check_parent_local
    layout_script | "${SSH[@]}" "$REMOTE" bash -s
}

up_configs() {
    if [ ! -d "$EXP/configs_matched" ]; then echo "no $EXP/configs_matched (run make_configs_matched.py)" >&2; exit 2; fi
    echo "== configs_matched -> $REMOTE:$WORK/configs_matched/"
    "${SSH[@]}" "$REMOTE" "mkdir -p $WORK/configs_matched"
    "${RSYNC[@]}" --exclude '.*' "$EXP/configs_matched/" "$REMOTE:$WORK/configs_matched/"
    local st
    for st in $(find "$EXP/configs_matched" -mindepth 1 -maxdepth 1 -type d ! -name '.*' -printf '%f\n' | LC_ALL=C sort); do
        "${SSH[@]}" "$REMOTE" "cd $WORK/configs_matched/$st && sha256sum -c --strict --quiet MANIFEST.sha256 && echo 'PASS configs_matched/$st MANIFEST.sha256 on LUMI'"
    done
}

check_parity() {
    # gate C8 (12): writes results/eval_files/c8_lumi_parity.txt
    local out=$EXP/results/eval_files/c8_lumi_parity.txt tmp fail=0 f b loc rem st
    mkdir -p "$EXP/results/eval_files"
    check_parent_local
    tmp=$(mktemp "$EXP/results/eval_files/.c8.XXXXXX")
    {
        echo "# gate C8 LUMI parity, $(date -u +%Y-%m-%dT%H:%M:%SZ), WORK=$WORK"
        if layout_script | "${SSH[@]}" "$REMOTE" bash -s; then echo "PASS layout (links, readlink, sha256sum -c --strict)"; else echo "FAIL layout"; fail=1; fi
        local files=()
        for f in "$EXP"/scripts/*.py "$EXP"/scripts/lumi/*.sbatch; do files+=("$f"); done
        for f in "${CAMARGO_COPIES[@]}"; do files+=("$ROOT/camargo/scripts/$f"); done
        for f in "${files[@]}"; do
            b=$(basename "$f")
            case "$f" in */lumi/*) rp=scripts_matched/lumi/$b ;; *) rp=scripts_matched/$b ;; esac
            loc=$(sha256sum "$f" | cut -d' ' -f1)
            rem=$("${SSH[@]}" "$REMOTE" "sha256sum $WORK/$rp 2>/dev/null | cut -d' ' -f1" || true)
            if [ "$loc" = "$rem" ]; then echo "PASS script $rp $loc"; else echo "FAIL script $rp local $loc LUMI ${rem:-missing}"; fail=1; fi
        done
        if [ -d "$EXP/configs_matched" ]; then
            for st in $(find "$EXP/configs_matched" -mindepth 1 -maxdepth 1 -type d ! -name '.*' -printf '%f\n' | LC_ALL=C sort); do
                loc=$(sha256sum "$EXP/configs_matched/$st/MANIFEST.sha256" | cut -d' ' -f1)
                rem=$("${SSH[@]}" "$REMOTE" "cd $WORK/configs_matched/$st && sha256sum -c --strict --quiet MANIFEST.sha256 >/dev/null && sha256sum MANIFEST.sha256 | cut -d' ' -f1" || true)
                if [ "$loc" = "$rem" ]; then echo "PASS configs_matched/$st MANIFEST.sha256 $loc (cfg bytes, created_utc included, verified on LUMI)"; else echo "FAIL configs_matched/$st MANIFEST local $loc LUMI ${rem:-missing or not verified}"; fail=1; fi
            done
        fi
        if [ $fail -eq 0 ]; then echo "overall PASS"; else echo "overall FAIL"; fi
    } > "$tmp"
    mv "$tmp" "$out"
    cat "$out"
    return $fail
}

if [ $# -eq 0 ]; then echo "usage: upload_matched.sh scripts|children|layout|configs|check|all ..." >&2; exit 2; fi
for part in "$@"; do
    case "$part" in
        all) up_scripts; up_children; up_layout; up_configs; check_parity ;;
        scripts) up_scripts ;;
        children) up_children ;;
        layout) up_layout ;;
        configs) up_configs ;;
        check) check_parity ;;
        print-layout) layout_script ;;      # prints the remote layout script only (no ssh; for review and tests)
        *) echo "unknown part '$part' (scripts, children, layout, configs, check, all)" >&2; exit 2 ;;
    esac
done
echo "upload done ($*)"
