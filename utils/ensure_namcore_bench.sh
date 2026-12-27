#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# ensure_namcore_bench.sh — compila benchmarks C++ do NAMCore com flags justas. Classe D: stdout é o diretório dos binários; RESULT: vai para stderr.
# Uso: utils/ensure_namcore_bench.sh [-h|--help]
# Orçamento: 75
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -euo pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh
case "$#:${1:-}" in
  0:) ;;
  1:-h|1:--help) help_exit "Usage: utils/ensure_namcore_bench.sh" >&2 ;;
  *) usage_fail "ensure_namcore_bench.sh não aceita argumentos ($*)" >&2 ;;
esac

ensure_namcore_bench() {
  local build_dir="$PROJECT_DIR/build/namcore_bench" logs_dir="$PROJECT_DIR/target/logs" build_type="Release"
  local arch_flag="" flags="-w -ffp-contract=fast" jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-${NPROC:-$(nproc 2>/dev/null || echo 2)}}"
  local config_file="$build_dir/.build_config" prov_file="$build_dir/.build_provenance"
  local targets=(benchmodel benchmodel_bufsize bench_a2_fast bench_linear) bin_dir="" t cand found
  case "$(uname -m 2>/dev/null || echo unknown)" in x86_64|amd64) arch_flag="-march=x86-64-v3" ;; esac
  [ -n "$arch_flag" ] && flags="$flags $arch_flag"
  command -v cmake >/dev/null 2>&1 || { warn "cmake not found"; return 2; }
  local cxx="${CXX:-}"
  if [ -z "$cxx" ]; then command -v g++ >/dev/null 2>&1 && cxx=g++ || { command -v clang++ >/dev/null 2>&1 && cxx=clang++; } || true; fi
  [ -n "$cxx" ] && command -v "$cxx" >/dev/null 2>&1 || { warn "no C++ compiler found"; return 1; }
  [ -d "$CORE_DIR" ] || { warn "NAMCore missing at $CORE_DIR"; return 3; }
  local core_commit _cxx_out _cmake_out cxx_ver cmake_ver
  core_commit=$(git -C "$CORE_DIR" rev-parse HEAD 2>/dev/null || echo unknown)
  _cxx_out=$("$cxx" --version 2>/dev/null) || _cxx_out=""
  _cmake_out=$(cmake --version 2>/dev/null) || _cmake_out=""
  cxx_ver="${_cxx_out%%$'\n'*}"; cmake_ver="${_cmake_out%%$'\n'*}"
  local fingerprint="$cxx:$build_type:$flags:std=20:lto=ON:a2=ON:targets=${targets[*]}:core=$core_commit:cc=$cxx_ver:cmake=$cmake_ver"
  resolve_bin_dir() {
    bin_dir=""
    for cand in tools tools/Release Release Debug; do
      found=1
      for t in "${targets[@]}"; do [ -x "$build_dir/$cand/$t" ] || { found=0; break; }; done
      [ "$found" -eq 1 ] && { bin_dir="$build_dir/$cand"; return 0; }
    done
    return 1
  }
  if resolve_bin_dir && [ -f "$config_file" ] && [ "$(cat "$config_file" 2>/dev/null)" = "$fingerprint" ]; then echo "$bin_dir"; return 0; fi
  rm -rf "$build_dir"; mkdir -p "$build_dir" "$logs_dir" || return 4
  printf 'macro(source_group)\nendmacro()\n' > "$build_dir/cmake_compat.cmake" || return 4
  echo "→ compiling C++ NAMCore bench tools ($cxx, $build_type, $flags, -j$jobs)" >&2
  cmake -S "$CORE_DIR" -B "$build_dir" -DCMAKE_BUILD_TYPE="$build_type" \
    -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_FLAGS="$flags" \
    -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON \
    -DCMAKE_PROJECT_NAM_INCLUDE="$build_dir/cmake_compat.cmake" \
    -DNAM_ENABLE_A2_FAST=ON > "$logs_dir/cmake-bench-configure.log" 2>&1 || return 4
  cmake --build "$build_dir" --target "${targets[@]}" -j"$jobs" > "$logs_dir/cmake-bench-build.log" 2>&1 || return 5
  resolve_bin_dir || return 6
  echo "$fingerprint" > "$config_file" || return 6
  printf 'core_commit=%s\ncompiler=%s\ncompiler_version=%s\ncmake=%s\nflags=%s\n' \
    "$core_commit" "$cxx" "$cxx_ver" "$cmake_ver" "$flags" > "$prov_file" || return 6
  echo "$bin_dir"
}

lib_init >&2
phase bench >&2
rc=0; set +e
dir=$(ensure_namcore_bench); rc=$?; set -e
if [ "$rc" -eq 0 ]; then
  emit "PHASE: bench PASS" >&2
  printf '%s\n' "$dir"
  finish >&2 || exit 1
else
  FAILS+=(bench); emit "PHASE: bench FAIL rc=$rc" >&2
  finish >&2 || true
  exit "$rc"
fi
