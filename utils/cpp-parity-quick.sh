#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# cpp-parity-quick.sh — Paridade C++ NAMCore direcionada (15 casos multicanal/WAV-IR). Classe D.
# Uso: utils/cpp-parity-quick.sh [-h|--help]
# Orçamento: 35
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -euo pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh

case "${1:-}" in "") ;; -h|--help) help_exit "Uso: utils/cpp-parity-quick.sh" ;; *) usage_fail "cpp-parity-quick.sh aceita apenas -h/--help" ;; esac
SCRIPT_NAME="cpp-parity"
STATUS_NAME="cpp-parity"
lib_init
trap 'trap_fail $?' ERR
export NAM_REQUIRE_CPP_ORACLE="${NAM_REQUIRE_CPP_ORACLE:-1}"

PHASE_NAME="cpp-parity"; phase cpp-parity
log="$LOG_DIR/cpp-parity.log"
rc=0 trc=0
set +e
cargo test --locked --features testing --test parity --no-fail-fast -- --ignored test_linear_multichannel_ test_wav_ir_ 2>&1 | tee "$log"
rc=${PIPESTATUS[0]} trc=${PIPESTATUS[1]}
set -e
if [ "$trc" -eq 0 ] && [ "$rc" -eq 0 ] && assert_ran_tests "$log" 15; then
  emit "PHASE: cpp-parity PASS log=$log"
else
  FAILS+=("cpp-parity")
  emit "PHASE: cpp-parity FAIL rc=${rc:-${trc:-1}} log=$log"
  finish || true
  exit 1
fi
finish
