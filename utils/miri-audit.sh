#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# miri-audit.sh — Out-of-band Miri concurrency and UB audit. Classe D.
# Uso: utils/miri-audit.sh
# Orçamento: 100
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -euo pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh
case "$#:${1:-}" in
    0:) ;;
    1:-h|1:--help) help_exit "Usage: utils/miri-audit.sh" ;;
    *) usage_fail "miri-audit.sh não aceita argumentos ($*)" ;;
esac
lib_init
trap 'rc=$?; [ "$rc" -eq 0 ] || [ "${FINISHED:-0}" = 1 ] || [ -n "${DONE:-}" ] || { FAILS+=("${PHASE_NAME:-precondition}"); emit "PHASE: ${PHASE_NAME:-precondition} FAIL rc=$rc"; finish; }' EXIT

LOG_DIR="target/logs"
mkdir -p "$LOG_DIR"
MIRI_LOG="$LOG_DIR/miri-audit.log"
: > "$MIRI_LOG"

echo "NeuralAmpModeler-rs Miri Concurrency & UB Audit"
echo ""

# ── Toolchain preflight (fail-closed GAP) ────────────────────────────────────
require_nightly miri

echo "Miri environment detected:"
cargo +nightly miri --version | tee -a "$MIRI_LOG"
echo ""

# Ensure the Miri sysroot is pre-compiled/cached. Override [build] warnings =
# "deny" from .cargo/config.toml for the sysroot generator invocation.
# Setup diagnostics are kept on stdout and in MIRI_LOG; a failed setup aborts (rc=1)
# before any target runs, so it can never be mistaken for a prepared sysroot.
setup_rc=0
CARGO_BUILD_WARNINGS=allow cargo +nightly miri setup 2>&1 | tee -a "$MIRI_LOG" || setup_rc=$?
[ "$setup_rc" -eq 0 ] || die "Miri setup failed (rc=${setup_rc}); no Miri target was executed. See ${MIRI_LOG}."
ok "Miri sysroot prepared (miri setup rc=0)"

export MIRIFLAGS="${MIRIFLAGS:--Zmiri-disable-isolation -Zmiri-ignore-leaks -Zmiri-strict-provenance}"

# run_test <label> <min-tests> <extra-miriflags> <cargo-test-args...>
# Runs one Miri target, appends its output to target/logs/miri-audit.log and
# fails closed when the target executes fewer than `min-tests` real tests.
# `extra-miriflags` is scoped to this invocation only (may be empty).
run_test() {
    local label="$1" min="$2" extra="$3"
    shift 3
    phase "Miri test: ${label}"

    local tlog
    tlog="$(mktemp)"

    if ! MIRIFLAGS="${MIRIFLAGS}${extra:+ ${extra}}" cargo +nightly miri test "$@" >"$tlog" 2>&1; then
        cat "$tlog" >> "$MIRI_LOG"
        rm -f "$tlog"
        die "Miri test '${label}' failed (UB, unsupported operation, or test failure). See ${MIRI_LOG}."
    fi

    if ! assert_ran_tests "$tlog" "$min"; then
        cat "$tlog" >> "$MIRI_LOG"
        rm -f "$tlog"
        die "Miri test '${label}' executed fewer than ${min} test(s) — refusing a vacuous pass."
    fi

    cat "$tlog" >> "$MIRI_LOG"
    rm -f "$tlog"
    ok "Test '${label}': ≥ ${min} test(s) executed green"
}

# Minimums are the real counts observed on the pinned nightly (miri 0.1.0,
# 2026-10-11). Lowering a minimum requires re-measuring the target.
run_test "gc_overflow_concurrent" 1 "-Zmiri-preemption-rate=0" --locked --test perf_soak test_overflow_concurrent_push_drain_small
run_test "common::spsc"           28 "" --locked --lib common::spsc
run_test "dsp::pipeline::bridge"   4 "" --locked --lib dsp::pipeline::bridge
run_test "dsp::mirror_buf"         3 "" --locked --lib dsp::mirror_buf
run_test "dsp::smoother"           5 "" --locked --lib dsp::smoother
run_test "dsp::utils::delay_line" 16 "" --locked --lib dsp::utils::delay_line

echo ""
ok "Miri concurrency and aliasing audit completed successfully (all targets green)."
echo "  Full log: ${MIRI_LOG}"
DONE=1; finish
