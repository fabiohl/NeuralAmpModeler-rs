#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# remote-simd-gate.sh — remote AVX-512 parity and benchmarking tool. Classe D.
# Uso: utils/remote-simd-gate.sh [--sde] [--check-only] [--skip-bench] [--out <arquivo>] [-h|--help]
# Orçamento: 110
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -euo pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh

USE_SDE=0; CHECK_ONLY=0; SKIP_BENCH=0; RECEIPT_OUT="target/logs/remote-simd-receipt.json"

while [ $# -gt 0 ]; do
  case "$1" in
    --sde) USE_SDE=1; SKIP_BENCH=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --skip-bench) SKIP_BENCH=1; shift ;;
    --out) [ $# -ge 2 ] && [ -n "$2" ] || usage_fail "remote-simd-gate.sh: --out requer argumento"; RECEIPT_OUT="$2"; shift 2 ;;
    -h|--help) help_exit "Uso: utils/remote-simd-gate.sh [--sde] [--check-only] [--skip-bench] [--out <file>]" ;;
    *) usage_fail "remote-simd-gate.sh: flag não reconhecida '$1'" ;;
  esac
done

lib_init
trap 'trap_fail $?' ERR
PHASE_NAME=preflight; phase preflight
log_probe="$LOG_DIR/remote-simd-probe.log"
if [ "$USE_SDE" -eq 1 ]; then
  if command -v sde64 >/dev/null 2>&1; then export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="sde64 -spr --"
  elif command -v sde >/dev/null 2>&1; then export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="sde -spr --"
  elif [[ ! "${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER:-}" =~ sde ]]; then
    echo "ERROR: --sde specified but neither sde64 nor sde found in PATH" >&2
    FAILS+=("preflight"); emit "PHASE: preflight FAIL rc=2 log=$log_probe"; finish || true; exit 2
  fi
  echo "Hardware: Intel SDE Emulation" > "$log_probe"; emit "PHASE: preflight PASS log=$log_probe"
elif [[ "${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER:-}" =~ sde ]]; then
  echo "Hardware: Intel SDE Emulation" > "$log_probe"; emit "PHASE: preflight PASS log=$log_probe"
else
  rc_probe=0
  cargo run --quiet --locked --bin simd_probe -- --check-avx512 > "$log_probe" 2>&1 || rc_probe=$?
  case "$rc_probe" in
    0) emit "PHASE: preflight PASS log=$log_probe" ;;
    3) GAPS+=("avx512-not-detected"); emit "PHASE: preflight GAP avx512-not-detected"; finish; exit 0 ;;
    *) FAILS+=("preflight"); emit "PHASE: preflight FAIL rc=$rc_probe log=$log_probe"; finish || true; exit 1 ;;
  esac
fi

if [ "$CHECK_ONLY" -eq 1 ]; then finish; exit 0; fi

PHASE_NAME=parity; phase parity
log_parity="$LOG_DIR/remote-simd-parity.log"; parity_jsonl="$LOG_DIR/remote-simd-parity-${NAM_RUN_ID}.jsonl"; metrics_jsonl="$LOG_DIR/remote-simd-metrics-${NAM_RUN_ID}.jsonl"
rc_parity=0; rc_reconcile=0
rm -f "$parity_jsonl" "$metrics_jsonl"
NAM_SIMD_PARITY_JSONL="$parity_jsonl" NAM_METRICS_JSONL="$metrics_jsonl" cargo test --locked --release --features avx512 --test parity -- avx2_vs_avx512 --include-ignored --test-threads=1 --nocapture > "$log_parity" 2>&1 || rc_parity=$?
env -u CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER cargo run --quiet --locked -p nam-qa --bin nam_simd_parity -- --jsonl "$parity_jsonl" --run-id "$NAM_RUN_ID" >> "$log_parity" 2>&1 || rc_reconcile=$?
if [ "$rc_parity" -eq 0 ] && ran_tests "$log_parity" && [ "$rc_reconcile" -eq 0 ]; then
  emit "PHASE: parity PASS log=$log_parity"
else
  fail_rc="$rc_parity"; [ "$fail_rc" -eq 0 ] && fail_rc="${rc_reconcile:-1}"; [ "$fail_rc" -eq 0 ] && fail_rc=1
  FAILS+=("parity"); emit "PHASE: parity FAIL rc=$fail_rc log=$log_parity"; finish || true; exit 1
fi

PHASE_NAME=avx512-unit; phase avx512-unit
log_unit="$LOG_DIR/remote-simd-unit.log"; rc_unit=0
# One `testing,avx512` graph: build every unit-test target once, then select the
# profile per consumer. isa_contract inspects generated code, so it keeps the
# canonical `release` ThinLTO profile; the `--lib` and `models` runs only
# exercise runtime behaviour and use `release-nolto` to avoid a second ThinLTO graph.
avx512_tests=(--locked --features testing,avx512 --no-fail-fast)
{
  cargo test "${avx512_tests[@]}" --test isa_contract --test models --lib --no-run &&
  cargo test "${avx512_tests[@]}" --test isa_contract -- --nocapture &&
  cargo test "${avx512_tests[@]}" --profile release-nolto --test models -- prop_dot_product_avx512_vs_scalar -- --include-ignored --nocapture &&
  cargo test "${avx512_tests[@]}" --profile release-nolto --lib -- --test-threads=1 &&
  cargo test "${avx512_tests[@]}" --profile release-nolto --lib -- avx512 --include-ignored --test-threads=1
} > "$log_unit" 2>&1 || rc_unit=$?
if [ "$rc_unit" -eq 0 ] && assert_ran_tests "$log_unit" 1; then
  emit "PHASE: avx512-unit PASS log=$log_unit"
else
  if [ "$rc_unit" -ge 128 ] && command -v gdb >/dev/null 2>&1; then
    diag_json="$LOG_DIR/remote-simd-diag.json"
    CARGO_PROFILE_RELEASE_NOLTO_STRIP=none CARGO_PROFILE_RELEASE_NOLTO_DEBUG=line-tables-only \
      cargo test "${avx512_tests[@]}" --profile release-nolto --lib --no-run --message-format=json > "$diag_json" 2>>"$log_unit" || true
    diag_bin=$(sed -n 's/.*"executable":"\([^"]*neural_amp_modeler_rs[^"]*\)".*/\1/p' "$diag_json" || true)
    diag_bin="${diag_bin%%$'\n'*}"
    if [ -n "$diag_bin" ] && [ -x "$diag_bin" ]; then
      gdb -batch -ex "set pagination off" -ex "run --test-threads=1" -ex "bt" -ex "info registers rip rsp rbp rdi rsi" "$diag_bin" >> "$log_unit" 2>&1 || true
    fi
    rm -f "$diag_json"
  fi
  FAILS+=("avx512-unit"); emit "PHASE: avx512-unit FAIL rc=${rc_unit:-1} log=$log_unit"; finish || true; exit 1
fi

if [ "$USE_SDE" -eq 0 ] && [ "$SKIP_BENCH" -eq 0 ]; then
  PHASE_NAME=bench; phase bench
  log_bench="$LOG_DIR/remote-simd-bench.log"; rc_bench=0
  cargo bench --locked --features avx512 --bench inference_bench -- ISA_Compare > "$log_bench" 2>&1 || rc_bench=$?
  cargo run --quiet --locked -p nam-qa --bin nam_remote_simd_receipt -- --criterion-dir "target/criterion" --out "$RECEIPT_OUT" --check >> "$log_bench" 2>&1 || rc_bench=$?
  if [ "$rc_bench" -eq 0 ]; then emit "PHASE: bench PASS log=$log_bench"
  else FAILS+=("bench"); emit "PHASE: bench FAIL rc=$rc_bench log=$log_bench"; finish || true; exit 1
  fi
fi

finish
