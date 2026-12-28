#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# quality-dashboard.sh — Quality dashboard and contract verification. Classe A.
# Uso: utils/quality-dashboard.sh [--check [<contrato>] [--fidelity-only] | --save [<contrato>] | -h|--help]
# Orçamento: 50          # +20: cross-ISA receipt reconciliation; falha operacional do reconcile vira FAIL
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
set -euo pipefail
cd "$(dirname "$0")/.."
. utils/_lib.sh
args=("$@")
fidelity_only=0
while [ $# -gt 0 ]; do
  case "$1" in
    -h|--help) help_exit "Uso: utils/quality-dashboard.sh [--check [<contrato>] [--fidelity-only] | --save [<contrato>] | -h|--help]" ;;
    --fidelity-only) fidelity_only=1; shift ;;
    --check|--save) if [ $# -ge 2 ] && [[ "$2" != --* ]]; then shift 2; else shift; fi ;;
    *) usage_fail "quality-dashboard.sh: flag não reconhecida '$1'" ;;
  esac
done
[ "$fidelity_only" -eq 1 ] && SCOPE=fidelity-only
lib_init
trap 'trap_fail $?' ERR
qa_bin=$(ensure_qa_bin nam_quality testing)
run_step quality "$qa_bin" dashboard "${args[@]}"
# Align the recorded `isa_parity_cross_isa` phase with the remote SIMD gate
# receipt before the verdict is emitted: a receipt reconciled for this run_id
# turns the phase into PASS, otherwise the typed cross-ISA gap is propagated
# instead of reporting `gaps=none` while the JSONL carries `SKIP_CAPABILITY`.
phase cross-isa-reconcile
report="target/logs/quality_report.jsonl"
run_id="${NAM_RUN_ID:-}"
[ -n "$run_id" ] || run_id=$(sed -n 's/.*"run_id":"\([^"]*\)".*/\1/p' "$report" 2>/dev/null | head -n 1)
receipt="target/logs/remote-simd-parity-${run_id}.jsonl"
reconcile_rc=0
reconcile_out=$("$qa_bin" reconcile --run-id "$run_id" --receipt "$receipt" --report "$report" 2>&1) || reconcile_rc=$?
printf '%s\n' "$reconcile_out"
if [ "$reconcile_rc" -ne 0 ]; then
  FAILS+=("cross-isa-reconcile"); emit "PHASE: cross-isa-reconcile FAIL rc=$reconcile_rc"
else
  case "$reconcile_out" in
    *CROSS_ISA_RECONCILED=*) emit "PHASE: cross-isa-reconcile PASS" ;;
    *) gap "cross-isa-receipt-absent-or-mismatched" ;;
  esac
fi
rc=0; finish || rc=$?
exit "$rc"
