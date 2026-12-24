#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# tests-quick.sh — Execução da disciplina rápida de testes. Classe A.
# Uso: utils/tests-quick.sh
# Orçamento: 60
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -euo pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh

case "$#:${1:-}" in
  0:) ;;
  1:-h|1:--help) help_exit "Uso: utils/tests-quick.sh" ;;
  *) usage_fail "tests-quick.sh não aceita argumentos ($*)" ;;
esac
lib_init
PHASE_NAME=init; PHASE_LOG="$LOG_DIR/quick-init.log"
trap 'trap_fail $?' ERR
SKIPS="$LOG_DIR/skips-${NAM_RUN_ID}.jsonl"

phase freshness
log_fresh="$LOG_DIR/quick-freshness.log"; rc_fresh=0; PHASE_LOG="$log_fresh"
cargo run --quiet --locked -p nam-qa --bin nam_freshness -- artifacts-hard > "$log_fresh" 2>&1 || rc_fresh=$?
case "$rc_fresh" in
  0) emit "PHASE: freshness PASS log=$log_fresh" ;;
  3) gap "freshness:generator-drift" ;;
  *) FAILS+=("freshness"); emit "PHASE: freshness FAIL rc=$rc_fresh log=$log_fresh"; finish || exit 1; exit 1 ;;
esac

phase tests
log_tests="$LOG_DIR/quick-tests.log"; rc_tests=0; PHASE_LOG="$log_tests"
cargo test --locked --features testing,pinned,rt-hardening --no-fail-fast > "$log_tests" 2>&1 || rc_tests=$?
if [ "$rc_tests" -ne 0 ]; then
  grep -E '(panicked at|FAILED)' "$log_tests" || { echo "--- Cargo/build failure (tail of $log_tests) ---" >&2; tail -n 25 "$log_tests" >&2; }
fi
awk '/test result: / { p+=$4; f+=$6; i+=$8 } END { printf "Tests summary: %d passed, %d failed, %d ignored\n", p, f, i }' "$log_tests"
# Minimum test count floor to detect accidental empty/skip-all runs (see docs/testing.md).
if [ "$rc_tests" -eq 0 ] && assert_ran_tests "$log_tests" 2000; then
  emit "PHASE: tests PASS log=$log_tests"
else
  FAILS+=("tests"); emit "PHASE: tests FAIL rc=$rc_tests log=$log_tests"; finish || exit 1; exit 1
fi

log_skips="$LOG_DIR/quick-skips.log"; rc_skips=0; PHASE_NAME=skips; PHASE_LOG="$log_skips"
cargo run --quiet --locked -p nam-qa --bin nam_skips -- --path "$SKIPS" --run-id "$NAM_RUN_ID" --format counts >"$log_skips" 2>&1 || rc_skips=$?
skip_counts=""; blocking=""
if [ -s "$log_skips" ]; then skip_counts="$(tail -n 1 "$log_skips")"; fi
if [[ "$skip_counts" =~ ^total=[0-9]+\ optional=[0-9]+\ blocking=([0-9]+)$ ]]; then blocking="${BASH_REMATCH[1]}"; fi
if [ "$rc_skips" -ne 0 ] || [ -z "$blocking" ]; then
  cat "$log_skips" >&2 || true
  FAILS+=("skips"); emit "PHASE: skips FAIL rc=${rc_skips:-1} log=$log_skips"; finish || exit 1; exit 1
fi
echo "Skips summary: $skip_counts"
if [ "$blocking" -gt 0 ]; then PHASE_NAME=tests; gap "skip-capability:$blocking"; fi

finish || exit 1
