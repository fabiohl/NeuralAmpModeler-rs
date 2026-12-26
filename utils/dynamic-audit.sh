#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# dynamic-audit.sh — Out-of-band Miri, ASan, TSan and Fuzz dynamic audit. Classe D.
# Uso: utils/dynamic-audit.sh [--only <fase[,…]>] [--fuzz-seconds <n>]
# Orçamento: 260  # +30: cargo-fuzz loop; +30: assert_miri_many_seeds + llvm-symbolizer
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -eEuo pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh

FUZZ_SECONDS=30
ONLY_CSV=""
ALL_PHASES=(miri asan tsan fuzz)
SELECTED=()

usage() {
  cat <<'EOF'
Usage: utils/dynamic-audit.sh [--only <phase[,...]>] [--fuzz-seconds <n>]
  --only <csv>        Run only selected phases (miri,asan,tsan,fuzz); sets scope=partial
  --fuzz-seconds <n>  LibFuzzer budget per target in seconds (integer >= 1; default: 30)
  -h, --help          Show this help message and exit
EOF
}

is_valid_phase() {
  case "$1" in miri|asan|tsan|fuzz) return 0 ;; *) return 1 ;; esac
}

has_phase() {
  local p
  for p in "${SELECTED[@]}"; do [ "$p" = "$1" ] && return 0; done
  return 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage; help_exit ;;
    --only)
      [ $# -ge 2 ] && [ -n "$2" ] || usage_fail "dynamic-audit.sh: --only requires a phase list"
      ONLY_CSV="$2"; SCOPE=partial; shift 2 ;;
    --fuzz-seconds)
      [ $# -ge 2 ] && [[ "$2" =~ ^[1-9][0-9]*$ ]] || usage_fail "dynamic-audit.sh: --fuzz-seconds requires an integer >= 1"
      FUZZ_SECONDS="$2"; shift 2 ;;
    *)
      usage_fail "dynamic-audit.sh: unrecognized argument '$1'" ;;
  esac
done

if [ -n "$ONLY_CSV" ]; then
  [[ "$ONLY_CSV" != *, ]] && [[ "$ONLY_CSV" != ,* ]] && [[ "$ONLY_CSV" != *,,* ]] \
    || usage_fail "dynamic-audit.sh: empty phase name in --only '$ONLY_CSV'"
  IFS=',' read -r -a _req <<< "$ONLY_CSV"
  for _p in "${_req[@]}"; do
    is_valid_phase "$_p" || usage_fail "dynamic-audit.sh: invalid phase '$_p' (expected: miri,asan,tsan,fuzz)"
    has_phase "$_p" || SELECTED+=("$_p")
  done
else
  SELECTED=("${ALL_PHASES[@]}")
fi

lib_init
xtrace_side_channel "$LOG_DIR/dynamic-audit-xtrace.log"
trap 'trap_fail $?' ERR

OS_NAME="$(uname -s)"
HOST_ARCH="$(uname -m)"
ARCH_FLAGS=""
[ "$HOST_ARCH" = "x86_64" ] && ARCH_FLAGS="-Ctarget-cpu=x86-64-v3"
SYM_BIN="$(command -v llvm-symbolizer || command -v llvm-symbolizer-22 || command -v llvm-symbolizer-21 || command -v llvm-symbolizer-20 || command -v llvm-symbolizer-19 || command -v llvm-symbolizer-18 || true)"

fail_closed() {
  local rc="$1" phase_label="$2" msg="${3:-}"
  FAILS+=("$phase_label")
  emit "PHASE: $phase_label FAIL rc=$rc${msg:+ ($msg)}"
  finish || true
  exit "$rc"
}

run_logged_phase() {
  local label="$1" min_tests="$2" log="$LOG_DIR/dynamic-audit-${1}.log" rc=0 trc=0
  shift 2
  PHASE_NAME="$label"; emit "PHASE: $label"
  set +e; trap - ERR
  "$@" 2>&1 | tee "$log"; rc=${PIPESTATUS[0]} trc=${PIPESTATUS[1]}
  set -e; trap 'trap_fail $?' ERR
  if [ "$trc" -ne 0 ]; then
    fail_closed "$trc" "log-$label" "tee failed log=$log"
  fi
  if [ "$rc" -ne 0 ]; then
    FAILS+=("$label"); emit "PHASE: $label FAIL rc=$rc log=$log"; finish || true; exit 1
  fi
  if [ "$min_tests" -gt 0 ] && ! assert_ran_tests "$log" "$min_tests"; then
    FAILS+=("$label"); emit "PHASE: $label FAIL rc=1 log=$log (expected >= $min_tests passed tests)"; finish || true; exit 1
  fi
  emit "PHASE: $label PASS log=$log"
}

assert_miri_many_seeds() {
  local log="$1" min="$2" clean max_p
  clean="$(sed -E 's/\x1b\[[0-9;]*[A-Za-z]//g' "$log")"
  grep -qE 'Trying seed: [0-9]+' <<<"$clean" || return 1
  grep -qE 'test result: FAILED' <<<"$clean" && return 1
  max_p="$(grep -oE '[0-9]+ passed;' <<<"$clean" | awk '{if ($1+0 > m) m=$1+0} END {print m+0}')"
  [ "${max_p:-0}" -ge "$min" ]
}

run_miri_target() {
  local label="$1" min="$2" extra="$3"
  shift 3
  local base_miriflags="-Zmiri-disable-isolation -Zmiri-strict-provenance"
  if [[ "$extra" == *-Zmiri-many-seeds* ]]; then
    local log="$LOG_DIR/dynamic-audit-${label}.log" rc=0 trc=0
    PHASE_NAME="$label"; emit "PHASE: $label"
    set +e; trap - ERR
    env MIRIFLAGS="${base_miriflags}${extra:+ $extra}" CARGO_BUILD_WARNINGS=allow \
      cargo +nightly miri test "$@" -- --quiet 2>&1 | tee "$log"; rc=${PIPESTATUS[0]} trc=${PIPESTATUS[1]}
    set -e; trap 'trap_fail $?' ERR
    [ "$trc" -eq 0 ] || fail_closed "$trc" "log-$label" "tee failed log=$log"
    [ "$rc" -eq 0 ] || fail_closed 1 "$label" "log=$log"
    assert_miri_many_seeds "$log" "$min" || fail_closed 1 "$label" "log=$log (expected >= $min passed tests across seeds)"
    emit "PHASE: $label PASS log=$log"
    return 0
  fi
  run_logged_phase "$label" "$min" env \
    MIRIFLAGS="${base_miriflags}${extra:+ $extra}" \
    CARGO_BUILD_WARNINGS=allow \
    cargo +nightly miri test "$@" -- --quiet
}

phase_miri() {
  PHASE_NAME="miri-preflight"
  require_nightly miri rust-src || fail_closed $? "miri-preflight" "missing nightly/miri/rust-src"
  export CARGO_TARGET_DIR="$PWD/target/dynamic-audit/miri"
  run_logged_phase "miri-setup" 0 env CARGO_BUILD_WARNINGS=allow cargo +nightly miri setup

  # Minimums calibrated against real runs. dsp::limiter has no unsafe and takes
  # ~46 min under Miri, so it is covered by ASan instead of Miri.
  run_miri_target "miri-gc-overflow"         1  "-Zmiri-ignore-leaks -Zmiri-preemption-rate=0" --locked --test perf_soak test_overflow_concurrent_push_drain_small
  run_miri_target "miri-spsc"                42 "-Zmiri-ignore-leaks -Zmiri-many-seeds=0..4"   --locked --lib common::spsc
  run_miri_target "miri-spsc-tb"             42 "-Zmiri-ignore-leaks -Zmiri-tree-borrows"      --locked --lib common::spsc
  run_miri_target "miri-bridge"              10 "-Zmiri-many-seeds=0..4"                       --locked --lib dsp::pipeline::bridge
  run_miri_target "miri-bridge-tb"           10 "-Zmiri-tree-borrows"                          --locked --lib dsp::pipeline::bridge
  run_miri_target "miri-mirror-buf"          5  ""                                             --locked --lib dsp::mirror_buf
  run_miri_target "miri-smoother"            9  ""                                             --locked --lib dsp::smoother
  run_miri_target "miri-delay-line"          16 ""                                             --locked --lib dsp::utils::delay_line
  run_miri_target "miri-fifo"                7  ""                                             --locked --lib dsp::resampling::fifo
  run_miri_target "miri-math-common"         25 ""                                             --locked --lib math::common::common_test
  run_miri_target "miri-dot-4x"              9  ""                                             --locked --lib math::gemm::dot_4x
  run_miri_target "miri-dot-8x"              10 ""                                             --locked --lib math::gemm::dot_8x
  run_miri_target "miri-dot-16x"             10 ""                                             --locked --lib math::gemm::dot_16x
  run_miri_target "miri-cabsim-conv-block1"  1  ""                                             --locked --lib dsp::cabsim::conv::conv_test::block_size_one
  run_miri_target "miri-gate"                19 ""                                             --locked --lib dsp::gate
  run_miri_target "miri-noise-gate"          9  ""                                             --locked --lib dsp::noise_gate
  run_miri_target "miri-musical-gate"        5  ""                                             --locked --lib dsp::musical_gate
}

phase_asan() {
  if [ "$OS_NAME" != "Linux" ]; then
    PHASE_NAME="asan"; gap "asan:unsupported-os"; return 0
  fi
  PHASE_NAME="asan-preflight"
  require_nightly rust-src || fail_closed $? "asan-preflight" "missing nightly/rust-src"
  local host_triple asan_flags asan_opts
  host_triple="$(rustc +nightly -vV | sed -n 's/^host: //p')"
  asan_flags="${ARCH_FLAGS:+$ARCH_FLAGS }-Zsanitizer=address -Copt-level=1 -Cdebuginfo=1 -Cforce-frame-pointers=yes"
  asan_opts="detect_leaks=1:detect_stack_use_after_return=1:strict_string_checks=1:check_initialization_order=1:strict_init_order=1:halt_on_error=1:abort_on_error=1"
  local lsan_opts=""
  [ -f "$PWD/utils/lsan-suppressions.txt" ] && lsan_opts="suppressions=$PWD/utils/lsan-suppressions.txt"
  export CARGO_TARGET_DIR="$PWD/target/dynamic-audit/asan"
  run_logged_phase "asan" 2600 env \
    CARGO_BUILD_WARNINGS=allow \
    RUSTFLAGS="$asan_flags" \
    ASAN_OPTIONS="$asan_opts" \
    ${SYM_BIN:+ASAN_SYMBOLIZER_PATH="$SYM_BIN"} \
    ${lsan_opts:+LSAN_OPTIONS="$lsan_opts"} \
    cargo +nightly test --locked -Zbuild-std --target "$host_triple" \
      --lib --tests --features testing,rt-hardening --no-fail-fast
}

phase_tsan() {
  if [ "$OS_NAME" != "Linux" ]; then
    PHASE_NAME="tsan"; gap "tsan:unsupported-os"; return 0
  fi
  PHASE_NAME="tsan-preflight"
  require_nightly rust-src || fail_closed $? "tsan-preflight" "missing nightly/rust-src"
  local host_triple tsan_flags tsan_opts
  host_triple="$(rustc +nightly -vV | sed -n 's/^host: //p')"
  tsan_flags="${ARCH_FLAGS:+$ARCH_FLAGS }-Zsanitizer=thread -Copt-level=1 -Cdebuginfo=1 -Cforce-frame-pointers=yes"
  tsan_opts="halt_on_error=1:second_deadlock_stack=1:history_size=7"
  if [ -f "$PWD/utils/tsan-suppressions.txt" ]; then
    tsan_opts="${tsan_opts}:suppressions=$PWD/utils/tsan-suppressions.txt"
  fi
  export CARGO_TARGET_DIR="$PWD/target/dynamic-audit/tsan"
  run_tsan_target() {
    local label="$1" min="$2"; shift 2
    run_logged_phase "$label" "$min" env \
      CARGO_BUILD_WARNINGS=allow \
      RUSTFLAGS="$tsan_flags" \
      TSAN_OPTIONS="$tsan_opts" \
      ${SYM_BIN:+TSAN_SYMBOLIZER_PATH="$SYM_BIN"} \
      setarch "$HOST_ARCH" -R cargo +nightly test --locked -Zbuild-std \
        --target "$host_triple" --no-fail-fast "$@"
  }
  run_tsan_target "tsan-spsc"             49 --lib common::spsc
  run_tsan_target "tsan-bridge"           10 --lib dsp::pipeline::bridge
  run_tsan_target "tsan-perf-soak"        7  --test perf_soak
  run_tsan_target "tsan-pipeline-capture" 2  --test pipeline_capture_test
  run_tsan_target "tsan-pipeline-sri"     9  --test pipeline_sri_integration
  run_tsan_target "tsan-dev-primitives"   7  --test developer_primitives
}

assert_fuzz_ran() {
  local log="$1" clean
  clean="$(sed -E 's/\x1b\[[0-9;]*[A-Za-z]//g' "$log")"
  grep -qE 'stat::number_of_executed_units: [1-9]|\bDONE\b' <<<"$clean"
}

phase_fuzz() {
  PHASE_NAME="fuzz-preflight"
  require_nightly fuzz rust-src || fail_closed $? "fuzz-preflight" "missing nightly/fuzz/rust-src"
  [ -f "fuzz/Cargo.toml" ] || fail_closed 2 "fuzz-preflight" "missing fuzz/Cargo.toml"
  local spec t dict_file seed_dir log rc trc
  for spec in fuzz_nam_json:nam_json.dict fuzz_namb:namb.dict fuzz_wav_ir:wav.dict fuzz_dsp_process_structured:; do
    t="${spec%%:*}"; dict_file="${spec#*:}"
    mkdir -p "fuzz/corpus/$t"
    local args=("$t" "fuzz/corpus/$t")
    seed_dir="fuzz/seeds/$t"
    [ -d "$seed_dir" ] && args+=("$seed_dir")
    local fuzzer_args=("-max_total_time=$FUZZ_SECONDS" "-max_len=65536" "-rss_limit_mb=2048" "-timeout=10")
    [ -n "$dict_file" ] && [ -f "fuzz/dict/$dict_file" ] && fuzzer_args+=("-dict=fuzz/dict/$dict_file")
    log="$LOG_DIR/dynamic-audit-fuzz-${t}.log"
    PHASE_NAME="fuzz-$t"; emit "PHASE: fuzz-$t"
    set +e; trap - ERR
    env ${ARCH_FLAGS:+RUSTFLAGS="$ARCH_FLAGS"} CARGO_BUILD_WARNINGS=allow \
      cargo +nightly fuzz run "${args[@]}" -- "${fuzzer_args[@]}" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]} trc=${PIPESTATUS[1]}
    set -e; trap 'trap_fail $?' ERR
    [ "$trc" -eq 0 ] || fail_closed "$trc" "log-fuzz-$t" "tee failed log=$log"
    if [ "$rc" -ne 0 ]; then
      FAILS+=("fuzz-$t"); emit "PHASE: fuzz-$t FAIL rc=$rc log=$log"; finish || true; exit 1
    fi
    if ! assert_fuzz_ran "$log"; then
      FAILS+=("fuzz-$t"); emit "PHASE: fuzz-$t FAIL rc=1 log=$log (no libFuzzer execution proof)"; finish || true; exit 1
    fi
    emit "PHASE: fuzz-$t PASS log=$log"
  done
}

for _p in "${ALL_PHASES[@]}"; do
  if has_phase "$_p"; then "phase_${_p}"; fi
done

finish
