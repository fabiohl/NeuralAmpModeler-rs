#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# _lib.sh — helpers locais de NeuralAmpModeler-rs. Sem cópia pinada, sem hash.
# Orçamento: 275          # +70: Windows MSVC support in ensure_namcore_render (-Wno-error wrapper, exception stderr wrapper, --config, .exe)

LOG_DIR=target/logs
NAM_RUN_ID="${NAM_RUN_ID:-}"
T0=$SECONDS; FAILS=(); GAPS=(); STRICT=0; EMIT_RC=0; FINISHED=0; PHASE_NAME=""; SCOPE="${SCOPE:-full}"
SCRIPT_NAME="$(basename "${0%.sh}")"; STATUS_NAME="$SCRIPT_NAME"

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$LIB_DIR")"
THIRD_PARTY_DIR="$PROJECT_DIR/third-party"
CORE_DIR="$THIRD_PARTY_DIR/NeuralAmpModelerCore"
SETUP_THIRD_PARTY_SH="$PROJECT_DIR/utils/setup-third-party.sh"

warn() { echo "WARN: $*" >&2; }
die()  { echo "ERROR: $*" >&2; exit 1; }

# Fecho sem persistência (D-01): help e uso inválido emitem exatamente um RESULT
# via finish, sem gravar carrier nem summary.txt; a evidência anterior fica intacta.
NO_CARRIER=0
usage_close() {
  NO_CARRIER=1
  case "$1" in
    PASS) finish || true ;;
    *)    FAILS+=("$2"); finish || true ;;
  esac
  return 0
}
usage_fail() { echo "ERROR: $1" >&2; usage_close FAIL uso; exit 2; }
help_exit() { if [ $# -gt 0 ]; then printf '%s\n' "$*"; fi; usage_close PASS; exit 0; }

# lib_init — único ponto que cria target/logs, trunca summary.txt e remove o carrier obsoleto (§5, §9.46).
lib_init() {
  [ "${NO_CARRIER:-0}" = 1 ] && return 0
  mkdir -p "$LOG_DIR" || die "cannot create $LOG_DIR"
  local fresh=0
  if [ -z "$NAM_RUN_ID" ]; then NAM_RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)-$$"; fresh=1; fi
  export NAM_RUN_ID
  rm -f "$LOG_DIR/${STATUS_NAME}-status.tsv"
  [ "${lib_quiet:-}" = "1" ] && return 0
  if [ "$(cat "$LOG_DIR/.summary-run" 2>/dev/null)" != "$NAM_RUN_ID" ]; then
    [ "$fresh" = 0 ] && { : > "$LOG_DIR/summary.txt" || die "cannot reset $LOG_DIR/summary.txt"; }
    printf '%s\n' "$NAM_RUN_ID" > "$LOG_DIR/.summary-run" || die "cannot write $LOG_DIR/.summary-run"
  fi
  [ "$fresh" = 1 ] && emit "RUN: $NAM_RUN_ID"
  return 0
}

emit() {
  printf '%s\n' "$*"
  [ "${lib_quiet:-}" = "1" ] || printf '%s\n' "$*" >> "$LOG_DIR/summary.txt" 2>/dev/null \
    || { echo "ERROR: cannot append summary.txt" >&2; EMIT_RC=1; }
}
ok()    { echo "OK: $*"; }
phase() { PHASE_NAME="$1"; emit "PHASE: $1"; }
gap()   { local m; for m in "${GAPS[@]}"; do [ "$m" = "$1" ] && return 0; done; GAPS+=("$1"); emit "PHASE: ${PHASE_NAME:-$1} GAP $1"; }

run_step() {
  local - name="$1"; shift
  local log="$LOG_DIR/${SCRIPT_NAME}-${name}.log" rc=0 trc=0
  PHASE_NAME="$name"; emit "PHASE: $name"; set +e
  (set -e; "$@") 2>&1 | tee "$log"; rc=${PIPESTATUS[0]} trc=${PIPESTATUS[1]}; set -e
  if [ "$trc" -ne 0 ]; then FAILS+=("log-$name"); emit "PHASE: $name FAIL rc=$trc log=$log (tee)"; finish || true; exit 1; fi
  if [ "$rc" -eq 0 ]; then emit "PHASE: $name PASS"
  else FAILS+=("$name"); emit "PHASE: $name FAIL rc=$rc log=$log"; finish || true; exit 1; fi
}

trap_fail() {
  local rc="${1:-1}"
  [ "${FINISHED:-0}" = 1 ] && return 0
  FAILS+=("${PHASE_NAME:-abort}"); emit "PHASE: ${PHASE_NAME:-abort} FAIL rc=$rc"
  finish || true; exit "$rc"
}

xtrace_side_channel() { [ -n "${BASH_XTRACEFD:-}" ] && return 0; exec 8>"$1"; export BASH_XTRACEFD=8; }

ran_tests() {
  local - log="$1" clean n_run n_start n_res n_fail n_pass; set +x
  clean=$(sed -E 's/\x1b\[[0-9;]*[a-zA-Z]//g' "$log" 2>/dev/null || true)
  n_run=$(grep -c -E '^\s*(Running|Doc-tests)\b' <<<"$clean" || true)
  n_start=$(grep -c -E '^\s*running [0-9]+ tests?' <<<"$clean" || true)
  n_res=$(grep -c -E '^test result: (ok|FAILED)\.' <<<"$clean" || true)
  n_fail=$(grep -c 'test result: FAILED' <<<"$clean" || true)
  n_pass=$(grep -c -E 'test result: ok\. [1-9][0-9]* passed' <<<"$clean" || true)
  [ "$n_run" -gt 0 ] && [ "$n_res" -ge "$n_run" ] && [ "$n_start" -eq "$n_res" ] && [ "$n_fail" -eq 0 ] && [ "$n_pass" -gt 0 ]
}

carrier_write() {
  local s="$1" sf="$LOG_DIR/${STATUS_NAME:-$SCRIPT_NAME}-status.tsv"
  printf '%s\t%s\t%s\t%s\t%s\n' "${STATUS_NAME:-$SCRIPT_NAME}" "$s" \
    "$(IFS=,; echo "${GAPS[*]:-none}")" "$(IFS=,; echo "${FAILS[*]:-none}")" "scope=${SCOPE:-full}" > "$sf" 2>/dev/null
}

finish() {
  FINISHED=1
  local s=PASS e=0 sf="$LOG_DIR/${STATUS_NAME:-$SCRIPT_NAME}-status.tsv" f_csv g_csv line
  [ ${#GAPS[@]} -gt 0 ] && s=PASS_WITH_GAPS
  { [ ${#FAILS[@]} -gt 0 ] || { [ "$STRICT" = 1 ] && [ ${#GAPS[@]} -gt 0 ]; }; } && s=FAIL
  [ "$EMIT_RC" -ne 0 ] && { FAILS+=("emit"); s=FAIL; }
  if [ "${NO_CARRIER:-0}" != 1 ] && ! carrier_write "$s"; then
    echo "ERROR: cannot write status carrier $sf" >&2; emit "PHASE: carrier FAIL path=$sf"
    FAILS+=("carrier"); s=FAIL; e=1
  fi
  f_csv="$(IFS=,; echo "${FAILS[*]:-none}")"; g_csv="$(IFS=,; echo "${GAPS[*]:-none}")"
  line="RESULT: $s ($((SECONDS - T0))s) fails=$f_csv gaps=$g_csv scope=${SCOPE:-full}"
  if [ "${NO_CARRIER:-0}" != 1 ] && [ "${lib_quiet:-}" != "1" ] && ! printf '%s\n' "$line" >> "$LOG_DIR/summary.txt" 2>/dev/null; then
    echo "ERROR: cannot append summary.txt" >&2; EMIT_RC=1; e=1; FAILS+=("emit"); s=FAIL
    f_csv="$(IFS=,; echo "${FAILS[*]:-none}")"; carrier_write "$s" || true
    line="RESULT: $s ($((SECONDS - T0))s) fails=$f_csv gaps=$g_csv scope=${SCOPE:-full}"
  fi
  printf '%s\n' "$line"
  [ "$s" != FAIL ] && [ "$e" -eq 0 ]
}

require_nightly() {
  local comp
  command -v rustup >/dev/null 2>&1 || { echo "ERROR: rustup not found" >&2; return 2; }
  rustup toolchain list 2>/dev/null | grep '^nightly' >/dev/null || { echo "ERROR: no nightly toolchain installed" >&2; return 2; }
  for comp in "$@"; do
    case "$comp" in
      rust-src) rustup component list --installed --toolchain nightly 2>/dev/null | grep -x 'rust-src' >/dev/null || { echo "ERROR: rust-src component missing on nightly" >&2; return 2; } ;;
      *) cargo +nightly "$comp" --version >/dev/null 2>&1 || { echo "ERROR: $comp missing on nightly" >&2; return 2; } ;;
    esac
  done
}

assert_ran_tests() {
  local - log="$1" min="${2:-1}" clean passed; set +x
  ran_tests "$log" || return 1
  clean=$(sed -E 's/\x1b\[[0-9;]*[a-zA-Z]//g' "$log" 2>/dev/null || true)
  passed=$(awk '/test result: ok\./ { p+=$4 } END { print p+0 }' <<<"$clean")
  [ "$passed" -ge "$min" ]
}
ensure_third_party() {
  local mode="${1:-soft}"
  [ -d "$CORE_DIR/.git" ] && [ -n "$(ls -A "$CORE_DIR/Dependencies/eigen" 2>/dev/null)" ] \
    && [ -n "$(ls -A "$CORE_DIR/Dependencies/AudioDSPTools" 2>/dev/null)" ] && return 0
  [ -f "$SETUP_THIRD_PARTY_SH" ] || { warn "setup-third-party.sh missing"; return 1; }
  echo "→ third-party mirrors missing — running utils/setup-third-party.sh..."
  lib_quiet=1 bash "$SETUP_THIRD_PARTY_SH" || return 1
  [ -d "$CORE_DIR" ] && return 0
  [ "$mode" = "hard" ] && { echo "ERROR: NeuralAmpModelerCore missing" >&2; return 1; }
  return 1
}

ensure_namcore_render() {
  local build_dir="$PROJECT_DIR/build/namcore_render" logs_dir="$PROJECT_DIR/target/logs" build_type="Release"
  local flags="-w -fno-fast-math -ffp-contract=off" jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-${NPROC:-$(nproc 2>/dev/null || echo 2)}}"
  local bin="" config_file="$PROJECT_DIR/build/namcore_render/.build_config" prov_file="$PROJECT_DIR/build/namcore_render/.build_provenance"
  local is_win=0 cxx="${CXX:-}" cxx_ver="" cmake_cfg_extra=()
  case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) is_win=1 ;; esac
  command -v cmake >/dev/null 2>&1 || { warn "cmake not found"; return 2; }
  if [ "$is_win" -eq 1 ] && [ -z "$cxx" ]; then
    cxx="msvc"; flags="/w /fp:precise /EHsc /utf-8"; cxx_ver="msvc-vs"
  else
    if [ -z "$cxx" ]; then command -v g++ >/dev/null 2>&1 && cxx=g++ || { command -v clang++ >/dev/null 2>&1 && cxx=clang++; } || true; fi
    [ -n "$cxx" ] && command -v "$cxx" >/dev/null 2>&1 || { warn "no C++ compiler found"; return 1; }
    case "${cxx##*/}" in cl|cl.exe) flags="/w /fp:precise /EHsc /utf-8" ;; esac
    local _cxx_out; _cxx_out=$("$cxx" --version 2>/dev/null) || _cxx_out=""
    cxx_ver="${_cxx_out%%$'\n'*}"
    cmake_cfg_extra=(-DCMAKE_CXX_COMPILER="$cxx")
  fi
  [ -d "$CORE_DIR" ] || { warn "NAMCore missing at $CORE_DIR"; return 3; }
  local cands=(tools/render tools/Release/render.exe tools/render.exe Release/render Release/render.exe tools/Debug/render.exe Debug/render Debug/render.exe render render.exe)
  for cand in "${cands[@]}"; do [ -x "$build_dir/$cand" ] && bin="$build_dir/$cand" && break; done
  local core_commit cmake_ver
  core_commit=$(git -C "$CORE_DIR" rev-parse HEAD 2>/dev/null || echo unknown)
  local _cmake_out
  _cmake_out=$(cmake --version 2>/dev/null) || _cmake_out=""
  cmake_ver="${_cmake_out%%$'\n'*}"
  local fingerprint="$cxx:$build_type:$flags:std=20:a2=ON:compat=v3:core=$core_commit:cc=$cxx_ver:cmake=$cmake_ver"
  if [ -n "$bin" ] && [ -f "$config_file" ] && [ "$(cat "$config_file" 2>/dev/null)" = "$fingerprint" ]; then echo "$bin"; return 0; fi
  rm -rf "$build_dir"; mkdir -p "$build_dir" "$logs_dir"
  # CMake 4.5+ rejects pinned NAMCore's IDE-only `source_group(NAM ${CMAKE_CURRENT_SOURCE_DIR} ...)` and MSVC rejects `-Wno-error` in tools/CMakeLists.txt.
  cat > "$build_dir/cmake_compat.cmake" <<'EOF'
macro(source_group)
endmacro()
if(MSVC)
  function(set_source_files_properties)
    set(_sources "")
    set(_props "")
    set(_in_props FALSE)
    set(_expect_val FALSE)
    set(_cur_prop "")
    foreach(_a IN LISTS ARGV)
      if(NOT _in_props)
        if(_a STREQUAL "PROPERTIES")
          set(_in_props TRUE)
        else()
          list(APPEND _sources "${_a}")
        endif()
      elseif(NOT _expect_val)
        set(_cur_prop "${_a}")
        set(_expect_val TRUE)
      else()
        set(_expect_val FALSE)
        if(_cur_prop MATCHES "^(COMPILE_FLAGS|COMPILE_OPTIONS)$")
          while(_a MATCHES "(^|[ \t;])-Wno-error([ \t;]|$)")
            string(REGEX REPLACE "(^|[ \t;])-Wno-error([ \t;]|$)" "\\1\\2" _a "${_a}")
          endwhile()
          string(REGEX REPLACE "[ \t]+" " " _a "${_a}")
          string(STRIP "${_a}" _a)
        endif()
        if(NOT (_cur_prop MATCHES "^(COMPILE_FLAGS|COMPILE_OPTIONS)$" AND _a STREQUAL ""))
          list(APPEND _props "${_cur_prop}" "${_a}")
        endif()
      endif()
    endforeach()
    if(_props)
      _set_source_files_properties(${_sources} PROPERTIES ${_props})
    endif()
  endfunction()
  function(add_executable _t)
    set(_srcs "")
    foreach(_s IN LISTS ARGN)
      if(_t STREQUAL "render" AND _s STREQUAL "render.cpp")
        file(WRITE "${CMAKE_BINARY_DIR}/msvc_wrap/render.cpp" "#include <algorithm>\n#include <cmath>\n#include <cstdint>\n#include <cstring>\n#include <cstdlib>\n#include <exception>\n#include <filesystem>\n#include <fstream>\n#include <iostream>\n#include <string>\n#include <vector>\n#include \"NAM/dsp.h\"\n#include \"NAM/get_dsp.h\"\n#include \"NAM/slimmable.h\"\n#include \"wav.h\"\n#define main nam_core_render_main\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/render.cpp\"\n#undef main\nint main(int argc, char* argv[]) {\n  try { return nam_core_render_main(argc, argv); }\n  catch (const std::exception& e) { std::cerr << \"terminate called after throwing an instance of 'std::exception'\\n  what():  \" << e.what() << \"\\n\"; return 1; }\n  catch (...) { std::cerr << \"terminate called after throwing an unknown exception\\n\"; return 1; }\n}\n")
        list(APPEND _srcs "${CMAKE_BINARY_DIR}/msvc_wrap/render.cpp")
      else()
        list(APPEND _srcs "${_s}")
      endif()
    endforeach()
    _add_executable(${_t} ${_srcs})
    if(_t STREQUAL "render")
      target_include_directories(render PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
  endfunction()
endif()
EOF
  echo "→ compiling C++ NAMCore render ($cxx, $build_type, -j$jobs)" >&2
  cmake -S "$CORE_DIR" -B "$build_dir" -DCMAKE_BUILD_TYPE="$build_type" \
    "${cmake_cfg_extra[@]}" -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_FLAGS="$flags" \
    -DCMAKE_PROJECT_NAM_INCLUDE="$build_dir/cmake_compat.cmake" \
    -DNAM_ENABLE_A2_FAST=ON > "$logs_dir/cmake-configure.log" 2>&1 || return 4
  cmake --build "$build_dir" --config "$build_type" --target render -j"$jobs" > "$logs_dir/cmake-build.log" 2>&1 || return 5
  bin=""
  for cand in "${cands[@]}"; do [ -x "$build_dir/$cand" ] && bin="$build_dir/$cand" && break; done
  [ -z "$bin" ] && return 6
  echo "$fingerprint" > "$config_file"
  printf 'core_commit=%s\ncompiler=%s\ncompiler_version=%s\ncmake=%s\nflags=%s\n' \
    "$core_commit" "$cxx" "$cxx_ver" "$cmake_ver" "$flags" > "$prov_file"
  echo "$bin"
}

ensure_qa_bin() {
  local bin_name="$1" features="${2:-testing}" build_log="$PROJECT_DIR/$LOG_DIR/qa-bin-$1.jsonl" exe
  (cd "$PROJECT_DIR" && cargo build --locked --workspace ${features:+--features "$features"} --bin "$bin_name" --message-format=json-render-diagnostics > "$build_log" 2>&1) || {
    echo "ERROR: cargo build failed for QA binary $bin_name" >&2; cat "$build_log" >&2 || true; return 1
  }
  exe=$(grep -F '"reason":"compiler-artifact"' "$build_log" | grep -F "\"name\":\"$bin_name\"" | grep -F '"executable":"' | tail -1 | sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')
  exe=$(printf '%s' "$exe" | sed 's/\\\\/\\/g')
  if [ -n "$exe" ] && command -v cygpath >/dev/null 2>&1; then exe=$(cygpath -u "$exe" 2>/dev/null || echo "$exe"); fi
  [ -n "$exe" ] && [ -x "$exe" ] || { echo "ERROR: executable artifact not found in cargo compiler-artifact stream for $bin_name" >&2; return 1; }
  echo "$exe"
}

LONG_RECEIPT_BIN=""
ensure_long_receipt_bin() {
  [ -n "$LONG_RECEIPT_BIN" ] && [ -x "$LONG_RECEIPT_BIN" ] && return 0
  LONG_RECEIPT_BIN=$(ensure_qa_bin nam_long_receipt testing) || return 1
  export LONG_RECEIPT_BIN
}
