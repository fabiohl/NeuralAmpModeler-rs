#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
# repro_oversample_hang.sh — reprodução de hang sob cgroup e timeout. Classe D.
# Uso: utils/debug/repro_oversample_hang.sh <timeout_seconds> <label> -- <command...>
# Orçamento: 445          # observação estruturada do scope, prova de invocação via INVOCATION_ID no shim, isolamento por invocação (mktemp -d) e ausência de stop/reset não atômicos
set -x; PS4='+ ${BASH_SOURCE##*/}:${LINENO}: '
#
# General-purpose safety wrapper for reproducing a suspected indefinite hang
# (see docs/postmortem-libm-symbol-interposition.md for the historical origin).
#
# Diagnostic Tool: not intended for automated CI gates. Use for manual
# debugging of thread hangs under resource limits.
#
# CLI note: retains the positional wrapper syntax `<timeout_seconds> <label> --
# <command...>` documented in docs/testing.md §15 and docs/functional-tests.md
# §4.4; it wraps an arbitrary command after `--` like a manual debug runner.
#
# Safety guarantees:
#   1. Resource isolation via `systemd-run --user --scope --unit=<unique>.scope
#      --expand-environment=no --quiet` (omitting `--collect` so systemd keeps
#      `Result` and `InvocationID` after failure/timeout).
#   2. Whole-cgroup timeout via `-p RuntimeMaxSec=<N>` with `KillMode=control-group`
#      and `TimeoutStopSec=5` (no inner `timeout`, which leaks grandchildren).
#   3. Isolated per-invocation artifacts under
#      `target/debug-logs/<label>-<UTC>-<token>/` (`<label>.log`, `<label>.exit`,
#      `summary.txt`, and `repro_oversample_hang-status.tsv`) created atomically
#      with `mktemp -d`, preserving concurrent invocations without racing on
#      shared `target/logs/` files.
#   4. Positive invocation ownership proof without parsing human banners: the
#      in-scope bash shim records systemd's own `INVOCATION_ID` (verified 32-hex
#      and distinct from parent) and cgroup path atomically (`set -C`) before
#      executing `"$@"`, and records `cgroup.procs` after return.
#   5. No automatic destructive `systemctl stop` or `reset-failed`: systemd's
#      CLI/D-Bus mutators address units by name (no atomic compare-and-stop on
#      `InvocationID`), so replacement between check and action cannot be
#      excluded. Residual processes are bounded by `RuntimeMaxSec` inside
#      systemd and reported as FAIL + GAP with safe manual inspection guidance.
#      Never runs global `pgrep` and never signals third-party processes.
#
# Exit codes:
#   0        — command completed normally within timeout (check log/RESULT).
#   128+N    — scope terminated by RuntimeMaxSec/resource kill (typically 143/137).
#   2        — usage error.
#   other    — wrapped command exit code (or launch/isolation failure).
#
# Note: output is redirected straight to `$LOG` (no `| tee` pipe) so `$?`
# captures the authoritative exit status directly.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_ROOT"
. utils/_lib.sh

USAGE_TEXT="Usage: utils/debug/repro_oversample_hang.sh <timeout_seconds> <label> -- <cargo full command...>
Example: utils/debug/repro_oversample_hang.sh 15 varA-stable-debug -- cargo test --lib -- <test_name> --ignored --nocapture --test-threads=1"
case "${1:-}" in -h|--help) help_exit "$USAGE_TEXT" ;; esac
usage() { echo "$USAGE_TEXT" >&2; usage_fail "$1"; }

[ "$#" -ge 4 ] || usage "requires <timeout_seconds> <label> -- <cargo command>"

TIMEOUT_S="$1"
LABEL="$2"
shift 2

[ "$1" = "--" ] || usage "expected '--' before the cargo command"
shift
[ "$#" -gt 0 ] || usage "no cargo command provided after '--'"

case "$TIMEOUT_S" in
    ''|*[!0-9]*) usage "<timeout_seconds> must be a positive integer (received: '${TIMEOUT_S}')" ;;
esac
[[ "$TIMEOUT_S" =~ [1-9] ]] || usage "<timeout_seconds> must be greater than zero"

case "$LABEL" in
    ''|*[!A-Za-z0-9_-]*) usage "<label> must contain only [A-Za-z0-9_-] (received: '${LABEL}')" ;;
esac
# Keep unit name `nam-repro-<label>-<16-char-utc>-<6-char-token>.scope` <= 255 bytes.
[ "${#LABEL}" -le 160 ] || usage "<label> must be at most 160 characters (received length: ${#LABEL})"
trap 'trap_fail $?' ERR
mkdir -p target/debug-logs
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$(mktemp -d "${PROJECT_ROOT}/target/debug-logs/${LABEL}-${RUN_STAMP}-XXXXXX")"
RUN_BASE="${RUN_DIR##*/}"
RUN_TOKEN="${RUN_BASE##*-}"
# Isolate `_lib.sh` summary and carrier per invocation so concurrent runs with
# the same or different labels never race on `rm -f` or interleave summaries.
LOG_DIR="target/debug-logs/${RUN_BASE}"
lib_init

if ! command -v systemd-run >/dev/null 2>&1 || ! command -v systemctl >/dev/null 2>&1 \
    || ! systemctl --user show-environment >/dev/null 2>&1; then
    PHASE_NAME="systemd-user-scope"
    gap "systemd-unavailable"
    finish || true
    exit 0
fi
SYSTEMD_RUN_HELP="$(systemd-run --help 2>&1 || true)"
if ! grep -qF -- '--expand-environment' <<< "$SYSTEMD_RUN_HELP"; then
    PHASE_NAME="systemd-user-scope"
    gap "scope-expand-env-unsupported"
    finish || true
    exit 0
fi
if ! grep -qF -- '--quiet' <<< "$SYSTEMD_RUN_HELP"; then
    PHASE_NAME="systemd-user-scope"
    gap "scope-quiet-unsupported"
    finish || true
    exit 0
fi

read_unit_props() {
    local target="$1" raw k v
    U_ID=""; U_LOAD=""; U_ACTIVE=""; U_SUB=""; U_RESULT=""
    U_CGROUP=""; U_TASKS=""; U_INV=""
    raw="$(systemctl --user show "$target" \
        --property=Id,LoadState,ActiveState,SubState,Result,ControlGroup,TasksCurrent,InvocationID \
        2>/dev/null)" || return 1
    while IFS='=' read -r k v || [ -n "$k" ]; do
        case "$k" in
            Id) U_ID="$v" ;;
            LoadState) U_LOAD="$v" ;;
            ActiveState) U_ACTIVE="$v" ;;
            SubState) U_SUB="$v" ;;
            Result) U_RESULT="$v" ;;
            ControlGroup) U_CGROUP="$v" ;;
            TasksCurrent) U_TASKS="$v" ;;
            InvocationID) U_INV="$v" ;;
        esac
    done <<< "$raw"
    return 0
}

read_cgroup_procs() {
    local cg="$1" p out=""
    [ -n "$cg" ] && [ -r "/sys/fs/cgroup${cg}/cgroup.procs" ] || return 1
    while read -r p || [ -n "$p" ]; do
        [ -n "$p" ] && out="${out:+${out},}${p}"
    done < "/sys/fs/cgroup${cg}/cgroup.procs"
    CG_PROCS="$out"
    CG_POP=""
    if [ -r "/sys/fs/cgroup${cg}/cgroup.events" ]; then
        local ek ev
        while read -r ek ev || [ -n "$ek" ]; do
            [ "$ek" = "populated" ] && CG_POP="$ev"
        done < "/sys/fs/cgroup${cg}/cgroup.events"
    fi
    return 0
}

is_inv_id() {
    [[ "$1" =~ ^[0-9a-f]{32}$ ]]
}

LOG="target/debug-logs/${RUN_BASE}/${LABEL}.log"
EXIT_FILE="target/debug-logs/${RUN_BASE}/${LABEL}.exit"
SCOPE_LAUNCH="${RUN_DIR}/scope-launch"
SCOPE_STATE="${RUN_DIR}/scope-state"
UNIT="nam-repro-${LABEL}-${RUN_STAMP}-${RUN_TOKEN}.scope"
PARENT_INV_ID="${INVOCATION_ID:-}"

# Advisory pre-check only (never treated as ownership proof): if a unit with
# this exact name already exists, abort before invoking systemd-run.
if read_unit_props "$UNIT" && [ "$U_LOAD" = "loaded" ]; then
    FAILS+=("unit-collision")
    emit "PHASE: wrapped-cmd FAIL rc=1 log=${LOG} (unit ${UNIT} already loaded)"
    finish || true
    exit 1
fi

echo "=== $(date -Is) :: ${LABEL} :: run=${RUN_BASE} :: unit=${UNIT} :: RuntimeMaxSec=${TIMEOUT_S}s :: cmd: $* ===" >"$LOG"
cat "$LOG"
phase "wrapped-cmd"

# `--collect` is omitted so systemd retains `Result` and `InvocationID` on
# failure/timeout. `--expand-environment=no` prevents `$` expansion in args.
# `--quiet` suppresses systemd-run's human banner so we never parse it or feed
# it into `ran_tests`.
STATUS=0
systemd-run --user --scope --unit="$UNIT" --expand-environment=no --quiet \
    -p KillMode=control-group -p TimeoutStopSec=5 \
    -p MemoryMax=1G -p MemorySwapMax=0 -p CPUQuota=100% -p TasksMax=64 \
    -p "RuntimeMaxSec=${TIMEOUT_S}" \
    -- bash -c '
        launch="$1"; state="$2"; unit="$3"; parent_inv="$4"; shift 4
        set +e
        shim_pid="$BASHPID"
        cg=""
        while IFS=: read -r _ _ path || [ -n "$path" ]; do cg="$path"; done < /proc/self/cgroup
        inv="${INVOCATION_ID:-}"
        inv_valid=0
        if [[ "$inv" =~ ^[0-9a-f]{32}$ ]] && { [ -z "$parent_inv" ] || [ "$inv" != "$parent_inv" ]; }; then
            inv_valid=1
        fi
        cg_match=0
        if [ -n "$cg" ] && [[ "$cg" == */"$unit" ]]; then
            cg_match=1
        fi
        (
            set -C
            {
                printf "entered=1\n"
                printf "unit=%s\n" "$unit"
                printf "cgroup=%s\n" "$cg"
                printf "cg_match=%s\n" "$cg_match"
                printf "shim_pid=%s\n" "$shim_pid"
                printf "invocation_id=%s\n" "$inv"
                printf "invocation_id_valid=%s\n" "$inv_valid"
            } > "$launch"
        ) 2>/dev/null || exit 125
        if [ "$cg_match" -ne 1 ]; then
            exit 125
        fi
        "$@"
        cmd_rc=$?
        cg_post=""
        while IFS=: read -r _ _ path || [ -n "$path" ]; do cg_post="$path"; done < /proc/self/cgroup
        if [ -n "$cg_post" ] && [[ "$cg_post" == */"$unit" ]] && [ -r "/sys/fs/cgroup${cg_post}/cgroup.procs" ]; then
            pids=""
            while read -r p || [ -n "$p" ]; do
                [ -n "$p" ] && [ "$p" != "$shim_pid" ] && pids="${pids:+${pids},}${p}"
            done < "/sys/fs/cgroup${cg_post}/cgroup.procs"
            (
                set -C
                {
                    printf "observed=1\n"
                    printf "unit=%s\n" "$unit"
                    printf "cgroup=%s\n" "$cg_post"
                    printf "shim_pid=%s\n" "$shim_pid"
                    printf "invocation_id=%s\n" "$inv"
                    printf "invocation_id_valid=%s\n" "$inv_valid"
                    printf "residual_pids=%s\n" "${pids:-none}"
                } > "$state"
            ) 2>/dev/null || true
        else
            (
                set -C
                {
                    printf "observed=0\n"
                    printf "unit=%s\n" "$unit"
                    printf "cgroup=%s\n" "$cg_post"
                    printf "invocation_id=%s\n" "$inv"
                    printf "invocation_id_valid=%s\n" "$inv_valid"
                } > "$state"
            ) 2>/dev/null || true
        fi
        exit "$cmd_rc"
    ' _ "$SCOPE_LAUNCH" "$SCOPE_STATE" "$UNIT" "$PARENT_INV_ID" "$@" >>"$LOG" 2>&1 || STATUS=$?

echo "$STATUS" >"$EXIT_FILE"

L_ENTERED=""; L_UNIT=""; L_CG=""; L_CG_MATCH=""; L_SHIM_PID=""
L_INV_ID=""; L_INV_VALID=""
if [ -r "$SCOPE_LAUNCH" ]; then
    while IFS='=' read -r lk lv || [ -n "$lk" ]; do
        case "$lk" in
            entered) L_ENTERED="$lv" ;;
            unit) L_UNIT="$lv" ;;
            cgroup) L_CG="$lv" ;;
            cg_match) L_CG_MATCH="$lv" ;;
            shim_pid) L_SHIM_PID="$lv" ;;
            invocation_id) L_INV_ID="$lv" ;;
            invocation_id_valid) L_INV_VALID="$lv" ;;
        esac
    done < "$SCOPE_LAUNCH"
fi
rm -f "$SCOPE_LAUNCH"

S_OBS=""; S_UNIT=""; S_CG=""; S_SHIM_PID=""; S_INV_ID=""; S_INV_VALID=""; S_PIDS=""
if [ -r "$SCOPE_STATE" ]; then
    while IFS='=' read -r sk sv || [ -n "$sk" ]; do
        case "$sk" in
            observed) S_OBS="$sv" ;;
            unit) S_UNIT="$sv" ;;
            cgroup) S_CG="$sv" ;;
            shim_pid) S_SHIM_PID="$sv" ;;
            invocation_id) S_INV_ID="$sv" ;;
            invocation_id_valid) S_INV_VALID="$sv" ;;
            residual_pids) S_PIDS="$sv" ;;
        esac
    done < "$SCOPE_STATE"
fi
rm -f "$SCOPE_STATE"

LAUNCH_PROVEN=0
LAUNCH_INV_ID=""
if [ "$L_ENTERED" = "1" ] && [ "$L_UNIT" = "$UNIT" ] && [ "$L_CG_MATCH" = "1" ] \
    && [ "$L_INV_VALID" = "1" ] && is_inv_id "$L_INV_ID" \
    && { [ -z "$PARENT_INV_ID" ] || [ "$L_INV_ID" != "$PARENT_INV_ID" ]; }; then
    LAUNCH_PROVEN=1
    LAUNCH_INV_ID="$L_INV_ID"
fi

SHIM_STATE_TRUSTED=0
if [ "$LAUNCH_PROVEN" -eq 1 ] && [ "$S_OBS" = "1" ] && [ "$S_UNIT" = "$UNIT" ] \
    && [ "$S_SHIM_PID" = "$L_SHIM_PID" ] && [ "$S_INV_VALID" = "1" ] \
    && [ "$S_INV_ID" = "$LAUNCH_INV_ID" ]; then
    SHIM_STATE_TRUSTED=1
fi

SHOW_OK=0
read_unit_props "$UNIT" && SHOW_OK=1 || SHOW_OK=0

OWNED=0
IDENTITY_MISMATCH=0
if [ "$SHOW_OK" -eq 1 ] && [ "$U_LOAD" = "loaded" ]; then
    if [ "$LAUNCH_PROVEN" -eq 1 ] && [ "$U_ID" = "$UNIT" ] \
        && is_inv_id "$U_INV" && [ "$U_INV" = "$LAUNCH_INV_ID" ]; then
        OWNED=1
    else
        IDENTITY_MISMATCH=1
    fi
fi

# Never inspect a foreign/mismatched unit as our scope's residual state.
RESIDUAL=0
RESIDUAL_DETAIL=""
if [ "$SHIM_STATE_TRUSTED" -eq 1 ] && [ -n "$S_PIDS" ] && [ "$S_PIDS" != "none" ]; then
    RESIDUAL=1
    RESIDUAL_DETAIL="shim_pids=${S_PIDS}"
fi
if [ "$OWNED" -eq 1 ]; then
    case "$U_ACTIVE" in
        active|activating|reloading|deactivating)
            RESIDUAL=1
            RESIDUAL_DETAIL="${RESIDUAL_DETAIL:+${RESIDUAL_DETAIL} }active=${U_ACTIVE}/${U_SUB}"
            ;;
    esac
    if [[ "$U_TASKS" =~ ^[0-9]+$ ]] && [ "$U_TASKS" -gt 0 ]; then
        RESIDUAL=1
        RESIDUAL_DETAIL="${RESIDUAL_DETAIL:+${RESIDUAL_DETAIL} }tasks=${U_TASKS}"
    fi
    CG_PROCS=""; CG_POP=""
    if [ -n "$U_CGROUP" ] && read_cgroup_procs "$U_CGROUP"; then
        if [ -n "$CG_PROCS" ] || [ "$CG_POP" = "1" ]; then
            RESIDUAL=1
            RESIDUAL_DETAIL="${RESIDUAL_DETAIL:+${RESIDUAL_DETAIL} }cgroup_pids=${CG_PROCS:-unknown}"
        fi
    fi
fi

print_manual_unit_guidance() {
    local action="$1" inv="$2"
    printf '%s\n' "--- Automatic ${action} skipped: systemd lacks atomic ${action}-by-InvocationID API ---" | tee -a "$LOG"
    printf '%s\n' "--- Manual inspection: systemctl --user show '${UNIT}' --property=Id,LoadState,ActiveState,SubState,Result,TasksCurrent,InvocationID ---" | tee -a "$LOG"
    if [ "$action" = "stop" ]; then
        printf '%s\n' "--- Note: RuntimeMaxSec=${TIMEOUT_S}s with KillMode=control-group bounds the owned scope inside systemd ---" | tee -a "$LOG"
    fi
    printf '%s\n' "--- Manual ${action} only after confirming InvocationID=${inv}: [ \"\$(systemctl --user show -P InvocationID '${UNIT}')\" = '${inv}' ] && systemctl --user ${action} '${UNIT}' ---" | tee -a "$LOG"
}

SCOPE_VERDICT="unobservable"
SCOPE_GAP=""
if [ "$RESIDUAL" -eq 1 ]; then
    SCOPE_VERDICT="residual"
    echo "!!! FAIL: residual process(es) detected in scope ${UNIT} (${RESIDUAL_DETAIL}) !!!" | tee -a "$LOG"
    FAILS+=("residual-scope-procs")
    if [ "$OWNED" -eq 1 ]; then
        gap "scope-stop-non-atomic"
        print_manual_unit_guidance "stop" "$LAUNCH_INV_ID"
    elif [ "$IDENTITY_MISMATCH" -eq 1 ]; then
        echo "--- Loaded unit ${UNIT} identity mismatch (expected=${LAUNCH_INV_ID:-missing}, actual=${U_INV:-missing}); no action taken ---" | tee -a "$LOG"
        SCOPE_GAP="scope-identity-mismatch"
        gap "$SCOPE_GAP"
    fi
elif [ "$SHOW_OK" -eq 0 ]; then
    echo "--- Scope ${UNIT} unobservable: systemctl --user show failed; no action taken ---" | tee -a "$LOG"
    SCOPE_GAP="scope-unobservable"
    gap "$SCOPE_GAP"
elif [ "$IDENTITY_MISMATCH" -eq 1 ]; then
    echo "--- Loaded unit ${UNIT} does not match this invocation (launch_entered=${L_ENTERED:-0}, expected=${LAUNCH_INV_ID:-missing}, actual=${U_INV:-missing}); no action taken ---" | tee -a "$LOG"
    if [ "$L_ENTERED" != "1" ]; then
        SCOPE_GAP="scope-unowned"
    else
        SCOPE_GAP="scope-identity-mismatch"
    fi
    gap "$SCOPE_GAP"
elif [ "$LAUNCH_PROVEN" -eq 0 ]; then
    echo "--- Scope ${UNIT} launch identity unproven (entered=${L_ENTERED:-0}, cg_match=${L_CG_MATCH:-0}, inv_valid=${L_INV_VALID:-0}); no action taken ---" | tee -a "$LOG"
    SCOPE_GAP="scope-unobservable"
    gap "$SCOPE_GAP"
elif [ "$STATUS" -lt 128 ]; then
    if [ "$SHIM_STATE_TRUSTED" -eq 1 ] && [ "$S_PIDS" = "none" ] \
        && { [ "$U_LOAD" = "not-found" ] \
            || { [ "$OWNED" -eq 1 ] && [ -z "$U_CGROUP" ] \
                && { [ "$U_ACTIVE" = "inactive" ] || [ "$U_ACTIVE" = "failed" ]; } \
                && { [ "$U_TASKS" = "[not set]" ] || [ "$U_TASKS" = "0" ]; }; }; }; then
        SCOPE_VERDICT="clean"
        echo "--- Scope verified empty: ${UNIT} (invocation=${LAUNCH_INV_ID}, cgroup=${S_CG}, load=${U_LOAD}, active=${U_ACTIVE}, result=${U_RESULT}) ---" | tee -a "$LOG"
    else
        echo "--- Scope ${UNIT} unobservable after exit ${STATUS} (shim_trusted=${SHIM_STATE_TRUSTED}, load=${U_LOAD}, active=${U_ACTIVE}, tasks=${U_TASKS}) ---" | tee -a "$LOG"
        SCOPE_GAP="scope-unobservable"
        gap "$SCOPE_GAP"
    fi
else
    if [ "$OWNED" -eq 1 ] && [ "$U_ACTIVE" = "failed" ] \
        && [ -z "$U_CGROUP" ] && { [ "$U_TASKS" = "[not set]" ] || [ "$U_TASKS" = "0" ]; }; then
        SCOPE_VERDICT="clean"
        echo "--- Scope terminated and empty: ${UNIT} (result=${U_RESULT}, active=${U_ACTIVE}, invocation=${U_INV}) ---" | tee -a "$LOG"
        print_manual_unit_guidance "reset-failed" "$LAUNCH_INV_ID"
    else
        echo "--- Scope ${UNIT} unobservable after exit ${STATUS} (load=${U_LOAD}, active=${U_ACTIVE}, result=${U_RESULT}, owned=${OWNED}) ---" | tee -a "$LOG"
        SCOPE_GAP="scope-unobservable"
        gap "$SCOPE_GAP"
    fi
fi

if [ "$L_ENTERED" != "1" ]; then
    echo "!!! FAIL: scope launch did not enter shim (exit ${STATUS}) !!!" | tee -a "$LOG"
    FAILS+=("unit-launch-failed")
    emit "PHASE: wrapped-cmd FAIL rc=${STATUS} log=${LOG} (unit-launch-failed)"
elif [ "$STATUS" -ge 128 ]; then
    echo "!!! HANG/RESOURCE-KILL detected (exit ${STATUS}) !!!" | tee -a "$LOG"
    FAILS+=("hang-or-resource-kill:$STATUS")
    emit "PHASE: wrapped-cmd FAIL rc=${STATUS} log=${LOG}"
elif [ "$STATUS" -eq 0 ]; then
    if [ "$RESIDUAL" -eq 1 ]; then
        emit "PHASE: wrapped-cmd FAIL rc=0 log=${LOG} (residual-scope-procs)"
    elif [ "$SCOPE_VERDICT" = "unobservable" ]; then
        emit "PHASE: wrapped-cmd GAP ${SCOPE_GAP:-scope-unobservable} log=${LOG}"
    elif ran_tests "$LOG"; then
        emit "PHASE: wrapped-cmd PASS log=${LOG}"
        echo "--- Command completed normally (exit 0) ---" | tee -a "$LOG"
    else
        echo "!!! SUSPICIOUS: exit 0 without a completed test run in log — treating as INCONCLUSIVE, not success. !!!" | tee -a "$LOG"
        gap "no-tests-ran"
    fi
else
    echo "--- Command finished with exit ${STATUS} (not a hang/OOM) ---" | tee -a "$LOG"
    FAILS+=("cmd-rc=$STATUS")
    emit "PHASE: wrapped-cmd FAIL rc=${STATUS} log=${LOG}"
fi

echo "--- dmesg tail ---" | tee -a "$LOG"
dmesg -T 2>/dev/null | tail -n 20 | tee -a "$LOG" || true

FINISH_RC=0
finish || FINISH_RC=$?
[ "$STATUS" -eq 0 ] || exit "$STATUS"
exit "$FINISH_RC"
