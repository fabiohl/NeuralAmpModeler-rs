#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# tests-long.sh — long-duration audit, stress, and verification suite. Classe B.
# Uso: utils/tests-long.sh [--strict] [--only <fase>[,<fase>]]
# Orçamento: 485         # +15: diagnóstico CMake no run_preflight_render; +25: extração tipada jq de ambos executáveis ISA e rc estrito de grep
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -o pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh

STRICT=0
ONLY_PHASES=()
SCRIPT_NAME="long"
LOG_DIR="target/logs"
RECEIPT_FINAL="$LOG_DIR/long-audit-receipt.jsonl"
LONG_ROOT="target/long"
export CARGO_TARGET_DIR="$LONG_ROOT/release"


usage() {
  cat <<'EOF'
Uso: utils/tests-long.sh [--strict] [--only <fase>[,<fase>]] [-h|--help]
  --strict         GAP converte-se em falha
  --only <fases>   roda só as fases nomeadas (preserva target/long)
  -h, --help       exibe esta ajuda
  preflight-render      render C++ de referência (GAP sem --strict)
  preflight-catalog     catálogo de modelos
  preflight-package     cargo package --locked (verify) + consumer-smoke (x86/aarch64 sem .cargo do repo)
  preflight-freshness   frescor de artefatos
  preflight-simd-probe  sonda de ISA
  phase1 | catch-all    --include-ignored; pinados ficam em alvos com required-features
  phase2 | soak         soak_pinned (1 thread)
  phase3 | isa-codegen  simd_probe e isa_contract
  phase4 | heap-audit   heap audit (target/long/heap-audit)
  phase5 | rt-deadline  prazos RT no núcleo escolhido por pick-core
  phase6 | rt-jitter    jitter RT
  phase7 | loom         testes loom (target/long/loom)
  phase8 | perf         nam_perf_gate run --check --confirm-regressions
EOF
}

VALID_PHASES=(
  preflight-render preflight-catalog preflight-package preflight-freshness preflight-simd-probe
  phase1 catch-all phase2 soak phase3 isa-codegen phase4 heap-audit
  phase5 rt-deadline phase6 rt-jitter phase7 loom phase8 perf
)

while [ $# -gt 0 ]; do
  case "$1" in
    --strict)
      STRICT=1; export NAM_REQUIRE_CPP_ORACLE=1 NAM_RT_STRICT=1; shift ;;
    --only)
      [ $# -ge 2 ] && [ -n "$2" ] || usage_fail "tests-long.sh: --only requer argumento"
      IFS=',' read -r -a ONLY_PHASES <<< "$2"; shift 2 ;;
    -h|--help)
      usage; help_exit ;;
    *)
      usage_fail "tests-long.sh: flag não reconhecida '$1'" ;;
  esac
done

for p in ${ONLY_PHASES[@]+"${ONLY_PHASES[@]}"}; do
  [[ " ${VALID_PHASES[*]} " == *" $p "* ]] || usage_fail "tests-long.sh: fase desconhecida '$p'"
done

PARANOID_ORIG=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo 2)
restore_paranoid() {
  if [ -n "${PARANOID_ORIG:-}" ] && [ "$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)" != "$PARANOID_ORIG" ]; then
    sudo -n sysctl -q -w kernel.perf_event_paranoid="$PARANOID_ORIG" 2>/dev/null || true
  fi
}
trap restore_paranoid EXIT
if [ "${PARANOID_ORIG:-2}" -gt 1 ]; then
  sudo -n sysctl -q -w kernel.perf_event_paranoid=1 2>/dev/null || true
fi

lib_init
if [ ${#ONLY_PHASES[@]} -gt 0 ]; then
  emit "PHASE: phase-selection PASS only-subset:$(IFS=+; echo "${ONLY_PHASES[*]}")"
fi
RECEIPT_OUT="$LOG_DIR/long-audit-receipt.${NAM_RUN_ID}.partial.jsonl"
SKIPS="$LOG_DIR/skips-${NAM_RUN_ID}.jsonl"
export NAM_METRICS_JSONL="$LOG_DIR/fidelity-metrics-${NAM_RUN_ID}.jsonl"
if [ -s "$NAM_METRICS_JSONL" ]; then
  echo "ERROR: NAM_RUN_ID collision: $NAM_METRICS_JSONL already exists and is non-empty" >&2
  FAILS+=("run-id-collision"); emit "PHASE: run-id-collision FAIL"; finish || true; exit 2
fi
: >> "$NAM_METRICS_JSONL"
if [ ${#ONLY_PHASES[@]} -eq 0 ]; then rm -rf "$LONG_ROOT"; fi
rm -f "$RECEIPT_OUT"; xtrace_side_channel "$LOG_DIR/long-xtrace.log"

is_phase_selected() {
  local pid="$1" pname="$2" o
  [ ${#ONLY_PHASES[@]} -eq 0 ] && return 0
  for o in "${ONLY_PHASES[@]}"; do
    { [ "$o" = "$pid" ] || [ "$o" = "$pname" ]; } && return 0
  done
  return 1
}

ensure_long_receipt_bin || {
  echo "ERROR: nam_long_receipt binary could not be built" >&2
  FAILS+=("qa-bins"); emit "PHASE: qa-bins FAIL"; finish || true; exit 1
}
if is_phase_selected phase1 catch-all; then
  SKIPS_BIN=$(ensure_qa_bin nam_skips testing) || { echo "ERROR: nam_skips binary could not be built" >&2; FAILS+=("qa-bins"); emit "PHASE: qa-bins FAIL"; finish || true; exit 1; }
fi
if is_phase_selected phase5 rt-deadline || is_phase_selected phase6 rt-jitter || is_phase_selected phase8 perf; then
  PERF_GATE_BIN=$(ensure_qa_bin nam_perf_gate testing) || {
    echo "ERROR: nam_perf_gate binary could not be built" >&2
    FAILS+=("qa-bins"); emit "PHASE: qa-bins FAIL"; finish || true; exit 1
  }
fi

record_receipt() {
  local pid="$1" pname="$2" status="$3" dur_ms="$4" log_file="${5:-}" reason="${6:-}"
  "$LONG_RECEIPT_BIN" append \
    --phase-id "$pid" \
    --name "$pname" \
    --status "$status" \
    --duration-ms "$dur_ms" \
    ${log_file:+--log "$log_file"} \
    ${reason:+--reason "$reason"} \
    --out "$RECEIPT_OUT" || {
      FAILS+=("receipt-append-$pid")
      echo "WARN: receipt append failed for $pid" >&2
    }
}

run_cmd() { local rc=0; timeout --kill-after=30 "$to_val" "$@" || rc=$?; case "$rc" in 124|137) timed_out=1 ;; esac; return "$rc"; }

# Extracts only the libtest diagnostic headers so the failure cause survives
# even when the last 120 log lines are all `test ... ok`. The full log stays
# untouched and published by the artifact.
extract_failures() {
  local log="$1" out="$2"
  awk '
    /^---- .* stdout ----$/ || /panicked at/ || /^failures:/ || /^error: .* target/ || /test result: FAILED/ {
      print
      want_message = /panicked at/
      next
    }
    want_message { print; want_message = 0 }
  ' "$log" > "$out" 2>/dev/null || true
}

# GAP authorization requires coherent phase evidence: `no-bench-core` means
# no tests ran, `skip-capability:<n>` means catch-all tests ran, and req_tests=0
# phases may report an optional dependency gap.
phase_gap_authorized() {
  local log="$1" req="$2"
  [ -n "$PHASE_GAP" ] || return 1
  [ "$req" -eq 0 ] && return 0
  case "$PHASE_GAP" in
    no-bench-core) ! ran_tests "$log" ;;
    inconclusive-environment) ran_tests "$log" && [ "$STRICT" -eq 0 ] ;;
    rt-jitter-not-measured) ran_tests "$log" && [ "$STRICT" -eq 0 ] ;;
    objdump-missing) ran_tests "$log" ;;
    skip-capability:*) ran_tests "$log" ;;
    *) return 1 ;;
  esac
}

now_ms() {
  local t="${EPOCHREALTIME:-}" sec frac
  if [ -n "$t" ]; then
    sec="${t%%[.,]*}"; frac="${t#*[.,]}000"
    printf '%s\n' "$(( sec * 1000 + 10#${frac:0:3} ))"
  else
    printf '%s\n' "$(( SECONDS * 1000 ))"
  fi
}

exec_phase() {
  local pid="$1" pname="$2" to_s="$3" req_tests="$4"; shift 4
  local log="$LOG_DIR/long-$pname.log"
  if ! is_phase_selected "$pid" "$pname"; then
    record_receipt "$pid" "$pname" "SKIPPED" 0
    return 0
  fi
  phase "$pname"
  export CARGO_TARGET_DIR="$LONG_ROOT/release"
  local t0; t0=$(now_ms)
  local rc=0 note="" timed_out=0 reason=""
  local to_val=${NAM_PHASE_TIMEOUT_S:-$to_s}
  PHASE_GAP=""
  "$@" > "$log" 2>&1 || rc=$?
  [ "$timed_out" -eq 1 ] && rc=124
  local t1; t1=$(now_ms)
  local dur_ms=$(( t1 - t0 ))
  [ "$dur_ms" -lt 0 ] && dur_ms=0
  local status="PASSED"
  local gap_auth=0
  phase_gap_authorized "$log" "$req_tests" && gap_auth=1
  if [ "$rc" -eq 3 ] && [ "$pid" = "phase8" ] && [ "$STRICT" -eq 0 ]; then
    status="SKIP_CAPABILITY"; GAPS+=("$pname:perf-baseline-missing"); emit "PHASE: $pname GAP perf-baseline-missing"
  elif [ "$rc" -eq 6 ] && [ "$pid" = "phase8" ] && [ "$STRICT" -eq 0 ]; then
    status="SKIP_CAPABILITY"; GAPS+=("$pname:perf-incomparable-environment"); emit "PHASE: $pname GAP perf-incomparable-environment"
  elif [ "$rc" -eq 3 ] && [ "$pid" = "preflight-render" ] && [ "$STRICT" -eq 0 ]; then
    status="SKIP_CAPABILITY"
    GAPS+=("$pname:optional-dependency-missing")
    emit "PHASE: $pname GAP optional-dependency-missing"
  elif [ "$rc" -ne 0 ] || { [ "$gap_auth" -eq 0 ] && [ "$req_tests" -eq 1 ] && ! ran_tests "$log"; }; then
    status="FAILED"; FAILS+=("$pname")
    case "$rc" in 124|137) note=" (timeout)"; reason="TIMEOUT" ;; esac
    [ -z "$reason" ] && reason="TEST_FAILURE"
    [ "$pid" = "phase8" ] && { [ "$rc" -eq 4 ] || [ "$rc" -eq 3 ]; } && reason="MISSING_BASELINE"
    [ "$pid" = "phase8" ] && { [ "$rc" -eq 5 ] || [ "$rc" -eq 6 ]; } && reason="INCOMPARABLE_ENVIRONMENT"
    [ "$pid" = "preflight-freshness" ] && [ "$rc" -eq 5 ] && reason="GENERATOR_DRIFT"
    [ "${pid#preflight-}" != "$pid" ] && [ "$reason" = "TEST_FAILURE" ] && reason="PREFLIGHT_FAILURE"
    emit "PHASE: $pname FAIL rc=$rc$note log=$log"
    if [ -f "$log" ]; then
      local fail_out="$LOG_DIR/long-$pname-failures.txt"
      extract_failures "$log" "$fail_out"
      [ -s "$fail_out" ] && { echo "--- [FAILURES: $pname] ---" >&2; cat "$fail_out" >&2; echo "--- [END FAILURES: $pname] ---" >&2; }
      echo "--- [FAIL LOG: $pname (rc=$rc)] ---" >&2; tail -n 120 "$log" >&2 || true; echo "--- [END LOG: $pname] ---" >&2
    fi
  elif [ "$gap_auth" -eq 1 ]; then
    status="SKIP_CAPABILITY"
    [ "$PHASE_GAP" = "inconclusive-environment" ] && status="INCONCLUSIVE"
    GAPS+=("$pname:$PHASE_GAP")
    emit "PHASE: $pname GAP $PHASE_GAP"
  else
    emit "PHASE: $pname PASS log=$log"
  fi
  record_receipt "$pid" "$pname" "$status" "$dur_ms" "$log" "$reason"
}

# --- Preflight 1: render ---
run_preflight_render() {
  local render_bin rc=0 smoke err_log="$LOG_DIR/ensure_namcore_render-stderr.log"
  render_bin=$(run_cmd env lib_quiet=1 bash utils/ensure_namcore_render.sh 2>"$err_log") || rc=$?
  render_bin="${render_bin##*$'\n'}"
  if [ "$rc" -ne 0 ]; then
    [ -s "$err_log" ] && cat "$err_log" >&2
    [ "$rc" -eq 3 ] && { echo "NAMCore mirror missing in third-party"; return 3; }
    [ "$rc" -eq 4 ] && [ -f "$LOG_DIR/cmake-configure.log" ] && { echo "ERROR: cmake configure failed ($LOG_DIR/cmake-configure.log):"; tail -n 40 "$LOG_DIR/cmake-configure.log"; }
    [ "$rc" -eq 5 ] && [ -f "$LOG_DIR/cmake-build.log" ] && { echo "ERROR: cmake build failed ($LOG_DIR/cmake-build.log):"; tail -n 40 "$LOG_DIR/cmake-build.log"; }
    return "$rc"
  fi
  [ -x "$render_bin" ] || { echo "ERROR: render binary not executable: ${render_bin:-<empty>}"; return 6; }
  smoke=$("$render_bin" 2>&1) || rc=$?
  [ -n "$smoke" ] && [ "$rc" -eq 1 ] || { echo "ERROR: render binary smoke check failed (rc=$rc): ${smoke:-<empty>}"; return 6; }
  echo "C++ NAMCore render binary ready at $render_bin commit=$(sed -n 's/^core_commit=//p' build/namcore_render/.build_provenance)"
}
exec_phase "preflight-render" "preflight-render" 300 0 run_preflight_render

# --- Preflight 2: catalog ---
run_preflight_catalog() { run_cmd cargo test --locked --release --features testing,rt-hardening --test models catalog_preflight -- --nocapture; }
exec_phase "preflight-catalog" "preflight-catalog" 300 1 run_preflight_catalog

# --- Preflight 3: package ---
run_preflight_package() {
  local pkg_args=(--locked) cs_tsv="$LOG_DIR/consumer-smoke-status.tsv" cs_status="" cs_gaps=""
  [ -n "$(git status --porcelain 2>/dev/null)" ] && pkg_args+=(--allow-dirty)
  run_cmd cargo package "${pkg_args[@]}" && run_cmd env lib_quiet=1 bash utils/consumer-smoke.sh || return $?
  [ -f "$cs_tsv" ] || { echo "ERROR: missing $cs_tsv" >&2; return 1; }
  IFS=$'\t' read -r _ cs_status cs_gaps _ < "$cs_tsv" || { echo "ERROR: unreadable $cs_tsv" >&2; return 1; }
  case "$cs_status" in
    PASS) return 0 ;;
    PASS_WITH_GAPS)
      PHASE_GAP="${cs_gaps:-consumer-smoke-gap}"
      [ "$STRICT" -eq 1 ] && { echo "ERROR: consumer-smoke reported gaps under --strict: $PHASE_GAP" >&2; return 1; }
      return 0 ;;
    *) echo "ERROR: unexpected consumer-smoke status '$cs_status'" >&2; return 1 ;;
  esac
}
exec_phase "preflight-package" "preflight-package" 600 0 run_preflight_package

# --- Preflight 4: freshness ---
run_preflight_freshness() { run_cmd cargo run --quiet --locked -p nam-qa --bin nam_freshness -- --root "$(cygpath -m "$PWD" 2>/dev/null || echo "$PWD")" hard-fail; }
exec_phase "preflight-freshness" "preflight-freshness" 60 0 run_preflight_freshness

# --- Preflight 5: simd-probe ---
run_preflight_simd_probe() { run_cmd cargo run --quiet --locked --release --bin simd_probe; }
exec_phase "preflight-simd-probe" "preflight-simd-probe" 60 0 run_preflight_simd_probe

# --- Phase 1: catch-all ---
run_phase_catch_all() {
  local rc=0 blocking skips_rc=0
  run_cmd cargo test --locked --release --features testing,rt-hardening --no-fail-fast -- --include-ignored || rc=$?
  blocking=$(run_cmd "$SKIPS_BIN" --path "$SKIPS" --run-id "$NAM_RUN_ID" --format blocking) || skips_rc=$?
  if [ "$skips_rc" -ne 0 ] || ! [[ "$blocking" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid or unreadable skip log $SKIPS (rc=$skips_rc)" >&2
    [ "$rc" -eq 0 ] && rc=1
  elif [ "$blocking" -gt 0 ]; then
    PHASE_GAP="skip-capability:$blocking"
  fi
  return "$rc"
}
exec_phase "phase1" "catch-all" 3600 1 run_phase_catch_all

# --- Phase 2: soak ---
run_phase_soak() {
  run_cmd cargo test --locked --release --features testing,pinned --test soak_pinned -- --include-ignored --test-threads=1
}
exec_phase "phase2" "soak" 600 1 run_phase_soak

# --- Phase 3: isa-codegen ---
# Fail-closed zero-ZMM scan of a linked executable. ThinLTO leaves LLVM bitcode in
# `.rcgu.o` members of the `.rlib`, which GNU objdump cannot disassemble, so the
# gate only accepts real post-LTO machine code: a missing tool, a failed
# disassembly, or an unexpectedly short listing is an error, never a PASS.
zero_zmm_check() {
  local tool="$1" art="$2" asm_tmp lines rc=0
  [ -x "$art" ] || { echo "ERROR: missing $art for zero-ZMM check" >&2; return 1; }
  asm_tmp="$(mktemp)" || { echo "ERROR: cannot create temporary file for zero-ZMM check" >&2; return 1; }
  "$tool" -d "$art" > "$asm_tmp" 2>/dev/null || rc=$?
  if [ "$rc" -ne 0 ]; then
    rm -f "$asm_tmp"; echo "ERROR: $tool -d failed (rc=$rc) on $art" >&2; return 1
  fi
  lines=$(wc -l < "$asm_tmp")
  if [ "$lines" -lt 100 ]; then
    rm -f "$asm_tmp"; echo "ERROR: disassembly unexpectedly short ($lines lines) for $art" >&2; return 1
  fi
  local grep_rc=0
  grep -qE '%zmm[0-9]|\{%k[0-7]\}|\bzmm[0-9]+\b|\{k[0-7]\}' "$asm_tmp" || grep_rc=$?
  rm -f "$asm_tmp"
  case "$grep_rc" in
    0) echo "ERROR: unexpected EVEX zmm/opmask instructions in default artifact $art" >&2; return 1 ;;
    1) echo "zero-ZMM check PASS: $art ($lines lines)" ;;
    *) echo "ERROR: grep failed (rc=$grep_rc) scanning $art" >&2; return 1 ;;
  esac
}
run_phase_isa_codegen() {
  local host_triple tool="" sim_json probe_json sim="" probe="" isa_bins=()
  run_cmd cargo run --quiet --locked --release --bin simd_probe || return 1
  run_cmd cargo test --locked --release --features testing,rt-hardening --test isa_contract -- --nocapture || return 1
  host_triple=$(rustc -vV | sed -n 's/^host: //p')
  [[ "$host_triple" == x86_64-* ]] || return 0
  if ! command -v jq >/dev/null 2>&1; then
    PHASE_GAP="jq-missing"
    [ "$STRICT" -eq 1 ] && { echo "ERROR: jq missing under --strict; typed ISA executable extraction not executed" >&2; return 1; }
    return 0
  fi
  # Link real executables via compiler-artifact JSON so both post-ThinLTO binaries are verified.
  if sim_json=$(cargo build --locked --release --bin simd_probe --message-format=json); then
    sim=$(printf '%s\n' "$sim_json" | jq -r 'select(.reason == "compiler-artifact" and .target.name == "simd_probe" and (.executable | type == "string")) | .executable' | tail -n 1)
  else
    echo "ERROR: cargo build --bin simd_probe --message-format=json failed" >&2; return 1
  fi
  if probe_json=$(cargo test --locked --release --features testing,rt-hardening --test isa_contract --no-run --message-format=json); then
    probe=$(printf '%s\n' "$probe_json" | jq -r 'select(.reason == "compiler-artifact" and .target.name == "isa_contract" and (.executable | type == "string")) | .executable' | tail -n 1)
  else
    echo "ERROR: cargo test --no-run for isa_contract failed" >&2; return 1
  fi
  [ -n "$sim" ] && [ -x "$sim" ] || { echo "ERROR: missing executable simd_probe from compiler-artifact JSON" >&2; return 1; }
  [ -n "$probe" ] && [ -x "$probe" ] || { echo "ERROR: missing executable isa_contract from compiler-artifact JSON" >&2; return 1; }
  isa_bins=("$sim" "$probe")
  if command -v llvm-objdump >/dev/null 2>&1; then tool=llvm-objdump
  elif command -v objdump >/dev/null 2>&1; then tool=objdump
  else
    PHASE_GAP="objdump-missing"
    [ "$STRICT" -eq 1 ] && { echo "ERROR: llvm-objdump/objdump missing under --strict; zero-ZMM scan not executed" >&2; return 1; }
    return 0
  fi
  for art in "${isa_bins[@]}"; do
    zero_zmm_check "$tool" "$art" || return 1
  done
  return 0
}
exec_phase "phase3" "isa-codegen" 300 1 run_phase_isa_codegen

# --- Phase 4: heap-audit (alvos e filtro: ver docs/testing.md; perfil próprio) ---
run_phase_heap_audit() {
  export CARGO_TARGET_DIR="$LONG_ROOT/heap-audit"
  run_cmd cargo test --locked --profile release-nolto --features testing,heap-audit --no-fail-fast --test rt_constraints --test cabsim_stereo \
    --test models -- --include-ignored heap_audit
}
exec_phase "phase4" "heap-audit" 900 1 run_phase_heap_audit

# --- Phase 5: rt-deadline ---
run_phase_rt_deadline() {
  local pick_args=(); [ "$STRICT" -eq 1 ] && pick_args+=("--strict")
  local core; core=$(run_cmd "$PERF_GATE_BIN" pick-core "${pick_args[@]}") || return $?
  [ "$core" = "GAP" ] && { PHASE_GAP=no-bench-core; [ "$STRICT" -eq 1 ] && return 1; return 0; }
  export NAM_BENCH_CORE="$core"
  run_cmd cargo test --locked --release --features testing,pinned --test rt_pinned rt_deadline:: -- --include-ignored --test-threads=1 --nocapture || return $?
  local gm_rc=0
  run_cmd "$LONG_RECEIPT_BIN" gap-markers --log "$LOG_DIR/long-rt-deadline.log" >/dev/null || gm_rc=$?
  case "$gm_rc" in
    0) return 0 ;;
    3) PHASE_GAP=inconclusive-environment; [ "$STRICT" -eq 1 ] && return 1; return 0 ;;
    *) return 1 ;;
  esac
}
exec_phase "phase5" "rt-deadline" 300 1 run_phase_rt_deadline

# --- Phase 6: rt-jitter ---
run_phase_rt_jitter() {
  if [ -z "${NAM_BENCH_CORE:-}" ]; then
    local pick_args=(); [ "$STRICT" -eq 1 ] && pick_args+=("--strict")
    local core; core=$(run_cmd "$PERF_GATE_BIN" pick-core "${pick_args[@]}") || return $?
    if [ "$core" = "GAP" ]; then
      PHASE_GAP=no-bench-core
      [ "$STRICT" -eq 1 ] && return 1
      return 0
    fi
    export NAM_BENCH_CORE="$core"
  fi
  rm -f "$LOG_DIR/rt-jitter-state-${NAM_RUN_ID}.json"
  run_cmd cargo test --locked --release --features testing,pinned --test rt_pinned rt_jitter:: -- --include-ignored --nocapture || return $?
  local jit_rc=0
  run_cmd "$LONG_RECEIPT_BIN" jitter-state --run-id "$NAM_RUN_ID" || jit_rc=$?
  case "$jit_rc" in
    0) return 0 ;;
    3) PHASE_GAP=rt-jitter-not-measured; [ "$STRICT" -eq 1 ] && return 1; return 0 ;;
    *) return 1 ;;
  esac
}
exec_phase "phase6" "rt-jitter" 300 1 run_phase_rt_jitter

# --- Phase 7: loom ---
run_phase_loom() {
  export CARGO_TARGET_DIR="$LONG_ROOT/loom"
  (unset RUSTFLAGS; run_cmd cargo test --locked --release --test loom_tests --config "target.'cfg(all())'.rustflags=['--cfg','loom']" -- --nocapture)
}
exec_phase "phase7" "loom" 600 1 run_phase_loom

# --- Phase 8: perf ---
run_phase_perf() {
  local pick_args=()
  [ "$STRICT" -eq 1 ] && pick_args+=("--strict")
  local core
  core=$(run_cmd "$PERF_GATE_BIN" pick-core "${pick_args[@]}") || return $?
  local perf_args=(run --check --confirm-regressions)
  [ "$core" != "GAP" ] && perf_args+=(--bench-core "$core")
  [ "$STRICT" -eq 1 ] && perf_args+=(--strict)
  run_cmd "$PERF_GATE_BIN" "${perf_args[@]}"
}
exec_phase "phase8" "perf" 600 0 run_phase_perf

ONLY_ARGS=()
if [ ${#ONLY_PHASES[@]} -gt 0 ]; then
  SCOPE=partial
  joined_only=$(IFS=,; echo "${ONLY_PHASES[*]}")
  ONLY_ARGS=(--only "$joined_only")
fi

echo "Emitting suite summary to receipt..."
RECEIPT_READY=0
if "$LONG_RECEIPT_BIN" summary "${ONLY_ARGS[@]}" --out "$RECEIPT_OUT"; then
  VALIDATE_ARGS=()
  [ "$STRICT" -eq 1 ] && VALIDATE_ARGS+=("--strict")
  if "$LONG_RECEIPT_BIN" validate "${VALIDATE_ARGS[@]}" "${ONLY_ARGS[@]}" --out "$RECEIPT_OUT"; then
    RECEIPT_READY=1
  else
    rc=$?
    if [ "$rc" -ne 4 ]; then FAILS+=("receipt-validation"); emit "PHASE: receipt-validation FAIL"; fi
  fi
else
  FAILS+=("receipt-summary")
  emit "PHASE: receipt-summary FAIL"
fi
if [ "$RECEIPT_READY" -eq 1 ] && [ ${#ONLY_PHASES[@]} -eq 0 ]; then
  if mv -f "$RECEIPT_OUT" "$RECEIPT_FINAL"; then
    emit "PHASE: receipt-publish PASS log=$RECEIPT_FINAL"
  else
    FAILS+=("receipt-publish"); emit "PHASE: receipt-publish FAIL"
  fi
fi

finish
