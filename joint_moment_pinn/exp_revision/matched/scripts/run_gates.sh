#!/bin/bash
# run_gates.sh - run the code gates of the matched experiment and write one PASS/FAIL/MISSING line per gate
# (exp_revision/matched/PRE_SPEC.md 12 "Gate order", 13 step 2, 16.14).
#
#   bash scripts/run_gates.sh pre_upload [--stages k1a,stage1] [--allow-partial-folds] [--smoke] [--overwrite]
#       matched_common self-test, C1, C1b, C2, C3, C4, C4 context test with the real trainer, C5, C6 (evaluator on
#       the pseudo-A7 tree; a code gate, also re-run in post_fetch), C9 (a, c, d for the given config stages, default
#       k1a,stage1), ledger/projection tests, the self-tests of the post-fetch checkers (stamp checks, C7/C9(e-f))
#       -> results/eval_files/gates_code.txt
#       --allow-partial-folds: C9 accepts a stage-1 tree with fewer than 11 folds (the fold-0 pilot configs before
#         code freeze 1; recorded in the header line; the full 352-config C9 must pass before the stage-1 upload)
#       --smoke: also the local smoke integration gate (tests/smoke_matched.py: every arm trained on
#         data/smoke/f00_notest with R = 2^18, 3 checks; outputs, resume, select --pilot, evaluate --val-only)
#   --work-dir DIR: scratch directory of the tests that need one (default a new mktemp -d under $TMPDIR or /tmp;
#       kept after the run, its path is in the header line)
#   bash scripts/run_gates.sh stage STAGE [--overwrite]
#       C9 (b, c, d) for a later config stage (stage2, asp or div) before its upload
#       -> results/eval_files/gates_c9_<STAGE>.txt
#   bash scripts/run_gates.sh stamps STAGE [--overwrite]
#       the post-fetch stamp checks of one fetched stage (k1a, stage1, stage2, asp or div; 12 "Gate order", C8, 13
#       step 4): tests/check_stamps.py on runs/STAGE against results/eval_files/code_sha256_freeze1.txt and the
#       uploaded configs -> results/eval_files/gates_stamps_<STAGE>.txt.  Run after every fetch, before selection,
#       projection or any later gate reads the runs.
#   bash scripts/run_gates.sh post_fetch [--overwrite]
#   --out-dir DIR writes the gates file and the logs to DIR instead of results/eval_files (dry runs only)
#       stamp checks of every fetched stage, C6 (evaluator end to end on the pseudo-A7 tree), C7 + C9 (e, f)
#       -> results/eval_files/gates_post_fetch.txt
#
# Every test file of every implementer is run if it exists; a file that does not exist yet is reported MISSING
# (the gate is not passed).  A test file with an 'if __name__ == "__main__"' block is run as a script
# (python3 -I -B FILE [args]); one with only 'def test_*' functions is run with pytest (python3 -I -B -m pytest -q
# -p no:cacheprovider FILE).  Exit code 0 = PASS.  Each test's output goes to results/eval_files/gate_logs/.
# The gates file ends with the sha256 of every tested script (scripts/*.py, scripts/tests/*.py, scripts/lumi/*,
# this file and the camargo/exp_common/exp_pde_pinn files the scripts import).  The overall line is PASS only if
# every gate passed.  An existing gates file is replaced only with --overwrite.  No test-split number is computed by
# this runner; the tests decide what they read (section 13).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXP=$(dirname "$HERE")
ROOT=$(cd "$EXP/../.." && pwd)
PY=${PYTHON:-python3}
EV=$EXP/results/eval_files
LOGS=$EV/gate_logs
T=$HERE/tests

usage() { echo "usage: run_gates.sh pre_upload [--stages k1a,stage1] | stage STAGE | stamps STAGE | post_fetch  [--overwrite] [--out-dir DIR]" >&2; exit 2; }
[ $# -ge 1 ] || usage
MODE=$1; shift
STAGES=k1a,stage1
STAGE=""
OVERWRITE=0
PARTIAL=0
SMOKE=0
WORK=""
if [ "$MODE" = stage ] || [ "$MODE" = stamps ]; then [ $# -ge 1 ] || usage; STAGE=$1; shift; fi
while [ $# -gt 0 ]; do
    case "$1" in
        --stages) [ $# -ge 2 ] || usage; STAGES=$2; shift 2 ;;
        --overwrite) OVERWRITE=1; shift ;;
        --allow-partial-folds) PARTIAL=1; shift ;;
        --smoke) SMOKE=1; shift ;;
        --work-dir) [ $# -ge 2 ] || usage; WORK=$2; shift 2 ;;
        --out-dir) [ $# -ge 2 ] || usage; EV=$2; LOGS=$EV/gate_logs; shift 2 ;;
        *) usage ;;
    esac
done
case "$MODE" in
    pre_upload) OUT=$EV/gates_code.txt ;;
    post_fetch) OUT=$EV/gates_post_fetch.txt ;;
    stage) case "$STAGE" in stage2|asp|div) OUT=$EV/gates_c9_$STAGE.txt ;; *) usage ;; esac ;;
    stamps) case "$STAGE" in k1a|stage1|stage2|asp|div) OUT=$EV/gates_stamps_$STAGE.txt ;; *) usage ;; esac ;;
    *) usage ;;
esac
if [ -e "$OUT" ] && [ $OVERWRITE -eq 0 ]; then echo "$OUT exists (use --overwrite)" >&2; exit 2; fi
mkdir -p "$EV" "$LOGS"
if [ -z "$WORK" ]; then WORK=$(mktemp -d "${TMPDIR:-/tmp}/matched_gates.XXXXXX"); fi
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
C9X=()
[ $PARTIAL -eq 1 ] && C9X=(--allow-partial-folds)

LINES=()
FAILS=0
TESTED=()

run_gate() {
    # run_gate GATE FILE [ARGS...]
    local gate=$1 file=$2; shift 2
    local log=$LOGS/$(echo "$gate" | tr -c 'A-Za-z0-9_\n-' '_').log
    if [ ! -f "$file" ]; then
        LINES+=("MISSING $gate ${file#$EXP/}")
        FAILS=$((FAILS + 1))
        echo "${LINES[-1]}"
        return
    fi
    TESTED+=("$file")
    local how cmd start rc
    if grep -q '__name__' "$file"; then
        how=script; cmd=("$PY" -I -B "$file" "$@")
    elif grep -qE '^def test_' "$file"; then
        how=pytest; cmd=("$PY" -I -B -m pytest -q -p no:cacheprovider "$file" "$@")
    else
        how=script; cmd=("$PY" -I -B "$file" "$@")
    fi
    start=$(date +%s)
    ( cd "$EXP" && "${cmd[@]}" ) > "$log" 2>&1
    rc=$?
    local dur=$(( $(date +%s) - start ))
    if [ $rc -eq 0 ]; then
        LINES+=("PASS $gate ${file#$EXP/} ($how, ${dur} s, log ${log#$EXP/})")
    else
        LINES+=("FAIL $gate ${file#$EXP/} ($how, exit $rc, ${dur} s, log ${log#$EXP/})")
        FAILS=$((FAILS + 1))
    fi
    echo "${LINES[-1]}"
}

case "$MODE" in
    pre_upload)
        run_gate "matched_common selftest" "$HERE/matched_common.py" --selftest
        run_gate "C1 trainer regression" "$T/test_c1_regression.py" --work "$WORK/c1" --jobs 2 --report "$LOGS/C1_report.txt"
        run_gate "C1b row cadence" "$T/test_c1b_cadence.py" --work "$WORK/c1b" --report "$LOGS/C1b_report.txt"
        run_gate "C2 GB correctness" "$T/test_c2_gb.py" --work "$WORK/c2" --report "$LOGS/C2_report.txt"
        run_gate "C3 seeds resume CRN" "$T/test_c3_seeds_resume.py" --work "$WORK/c3" --report "$LOGS/C3_report.txt"
        run_gate "C4 builder and folds" "$T/test_c4_builder.py"
        run_gate "C4 context test, real trainer" "$T/test_context_trainer.py"
        run_gate "C5 segment inputs" "$T/test_c5_segments.py"
        run_gate "C6 evaluator end to end" "$T/test_c6_evaluator.py" --work "$WORK/c6"
        run_gate "C9 a c d ($STAGES${C9X:+, partial folds})" "$T/test_c9_configs.py" --stages "$STAGES" --parts a,c,d "${C9X[@]}"
        run_gate "ledger and projection" "$T/test_project_matched.py"
        run_gate "stamp checks self-test" "$T/check_stamps.py" --selftest
        run_gate "C7 and C9 e f self-test" "$T/check_c7_c9ef.py" --selftest
        if [ $SMOKE -eq 1 ]; then
            run_gate "smoke integration (local)" "$T/smoke_matched.py" --work "$WORK/smoke"
        fi
        ;;
    stage)
        run_gate "C9 b c d ($STAGE)" "$T/test_c9_configs.py" --stages "$STAGE" --parts b,c,d
        ;;
    stamps)
        run_gate "stamp checks ($STAGE)" "$T/check_stamps.py" --stages "$STAGE"
        ;;
    post_fetch)
        run_gate "stamp checks (all fetched stages)" "$T/check_stamps.py"
        run_gate "C6 evaluator end to end" "$T/test_c6_evaluator.py" --work "$WORK/c6"
        run_gate "C7 wrench and C9 e f" "$T/check_c7_c9ef.py"
        ;;
esac

TMP=$(mktemp "$EV/.gates.XXXXXX")
{
    echo "# run_gates.sh $MODE${STAGE:+ $STAGE} $( [ "$MODE" = pre_upload ] && echo "--stages $STAGES" )$( [ $PARTIAL -eq 1 ] && echo " --allow-partial-folds" )$( [ $SMOKE -eq 1 ] && echo " --smoke" ), $(date -u +%Y-%m-%dT%H:%M:%SZ), host $(hostname), work dir $WORK"
    printf '%s\n' "${LINES[@]}"
    if [ $FAILS -eq 0 ]; then echo "overall PASS"; else echo "overall FAIL ($FAILS gate(s) not passed)"; fi
    echo "# sha256 of the tested scripts"
    {
        for f in "$HERE"/*.py "$HERE"/run_gates.sh "$T"/*.py "$HERE"/lumi/*; do [ -f "$f" ] && echo "$f"; done
        for f in camargo/scripts/data_loading.py camargo/scripts/models.py camargo/scripts/train.py \
                 camargo/scripts/make_dataset_a7.py camargo/scripts/synth_npz.py camargo/scripts/build_dataset.py \
                 camargo/scripts/splits_a7.py camargo/scripts/evaluate.py exp_common/evalcommon.py \
                 exp_common/plotcommon.py exp_common/reportcommon.py exp_pde_pinn/scripts/gcdh.py; do
            [ -f "$ROOT/$f" ] && echo "$ROOT/$f"
        done
    } | LC_ALL=C sort -u | while read -r f; do
        echo "$(sha256sum "$f" | cut -d' ' -f1)  ${f#$ROOT/}"
    done
} > "$TMP"
mv "$TMP" "$OUT"
echo "wrote $OUT ($([ $FAILS -eq 0 ] && echo 'overall PASS' || echo "overall FAIL, $FAILS"))"
[ $FAILS -eq 0 ]
