#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

"""Compare C++ NAMCore inference latency against a Rust quality contract.

Builds (via ``utils/ensure_namcore_bench.sh``) and executes upstream C++
``benchmodel_bufsize`` across every model target in a Rust quality contract
that has a 1:1 C++ equivalent, normalizing each measurement to microseconds per
block and computing Rust-vs-C++ speedup ratios.

Environment variables (aligned with ``utils/quality-dashboard.sh`` and
``src/testing/qa/pick_core.rs``):
  - ``NAM_BENCH_CORE``: explicit CPU index/list, ``auto`` (default: isolated
    online permitted CPU, falling back to first permitted online CPU), or
    ``GAP`` (explicitly unpinned).
  - ``NAM_THERMAL_COOLDOWN_S``: non-negative integer seconds to sleep between
    targets for thermal settling (default: ``0``).
  - ``NAM_MODELS_DIR``: override fixture directory
    (default: ``tests/fixtures/models``).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

BENCH_TOTAL_SAMPLES = 48000 * 2  # Fixed 2 s @ 48 kHz window in benchmodel_bufsize.cpp
DEFAULT_CONTRACT = "docs/quality-contract_x86_zen3_laptop.json"
DEFAULT_TRIALS = 5
DEFAULT_ITERS = 1
NOISY_COV_THRESHOLD_PCT = 5.0

OMITTED_NOTE = (
    "Omitted (7): 6 Rust-only DSP/pipeline targets (RT_DSP_*) + "
    "RT_Sequential_Chain (sequential_linear_wavenet.nam has no sample_rate "
    "and throws in benchmodel_bufsize)."
)

METHODOLOGY_NOTES: tuple[str, ...] = (
    "Statistic: Rust contract reports Criterion median; C++ reports median across independent trials "
    "(each trial runs --iters x 2 s after a 2 s warmup inside benchmodel_bufsize).",
    "Input & precision: benchmodel_bufsize feeds all-zero double (f64) buffers without explicit "
    "FTZ/DAZ; Rust regression_gate feeds a 440 Hz sine f32 buffer.",
    "Activations: --no-fast-tanh is passed for every target except RT_WaveNet_Std_CH16_FastAct, "
    "matching Rust ActivationPrecision::Standard vs Fast.",
    "Build flags: upstream C++ bench tools are compiled via utils/ensure_namcore_bench.sh "
    "(Release, -march=x86-64-v3 on x86_64, -ffp-contract=fast, LTO, NAM_ENABLE_A2_FAST=ON).",
)


@dataclass(frozen=True)
class BenchTarget:
    """Mapping between a quality-contract target ID and its C++ benchmark input."""

    contract_id: str
    fixture: str
    block_size: int
    fast_tanh: bool = False
    note: str = ""


BENCH_TARGETS: tuple[BenchTarget, ...] = (
    BenchTarget("RT_WaveNet_Std_CH16", "BossWN-standard.nam", 64),
    BenchTarget("RT_WaveNet_Std_CH16_FastAct", "BossWN-standard.nam", 64, True, "fast_tanh ON"),
    BenchTarget("RT_WaveNet_Lite_CH12", "BossWN-lite.nam", 64),
    BenchTarget("RT_WaveNet_Nano_CH4", "BossWN-nano.nam", 64),
    BenchTarget("RT_A2_Full_CH8", "wavenet_a2_full.nam", 64),
    BenchTarget("RT_A2_Lite_CH3", "wavenet_a2_lite.nam", 64),
    BenchTarget("RT_A2_FiLM_Full_CH8", "wavenet_a2_film_full.nam", 64),
    BenchTarget("RT_LSTM_1x16", "BossLSTM-1x16.nam", 64),
    BenchTarget("RT_LSTM_2x24", "lstm_2x24.nam", 64),
    BenchTarget("RT_Linear_Direct_RF4", "linear_test.nam", 64),
    BenchTarget("RT_Linear_Fft_RF2048", "linear_fft_rf2048.nam", 64, False, "fixture vs synthetic"),
    BenchTarget("RT_ConvNet", "convnet_test.nam", 64),
    BenchTarget("RT_WaveNet_ConditionDsp", "wavenet_condition_dsp.nam", 64),
    BenchTarget("RT_WaveNet_Dyn_Free", "wavenet_dyn_free.nam", 64),
    BenchTarget("RT_LSTM_Dyn_1x7", "lstm_dyn_test.nam", 64),
    BenchTarget("RT_A2_Dyn_Gated_CH8", "a2_dynamic_gated_ch8.nam", 64),
    BenchTarget("RT_A2_Dyn_Blended_CH3", "a2_dynamic_blended_ch3.nam", 64),
    BenchTarget("RT_A2_Max_CH4", "wavenet_a2_max.nam", 64),
    BenchTarget("RT_Container_Slimmable_A2", "a2_example.nam", 64),
    BenchTarget("RT_Block32_WaveNet_Standard", "BossWN-standard.nam", 32),
    BenchTarget("RT_Block32_A2_Full", "wavenet_a2_full.nam", 32),
    BenchTarget("RT_Block32_A2_Dyn_Gated_CH8", "a2_dynamic_gated_ch8.nam", 32),
    BenchTarget("RT_Block32_LSTM_1x16", "BossLSTM-1x16.nam", 32),
)


@dataclass(frozen=True)
class ComparisonRow:
    """Measured comparison record for a single contract target."""

    contract_id: str
    fixture: str
    block_size: int
    fast_tanh: bool
    rust_contract_us: float
    namcore_cpp_us: float
    namcore_cpp_min_us: float
    namcore_cpp_max_us: float
    namcore_cpp_mean_us: float
    namcore_cpp_stddev_us: float
    namcore_cpp_cov_pct: float
    rust_speedup: float
    trials_us: list[float]
    note: str


def parse_cpu_list(spec: str) -> list[int]:
    """Expand a Linux sysfs cpulist string (e.g. ``'0,2-3,8'``) into CPU indices."""
    text = spec.strip()
    if not text:
        return []
    cpus: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            parts = part.split("-")
            if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
                raise ValueError(f"invalid CPU range {part!r} in {spec!r}")
            lo, hi = int(parts[0].strip()), int(parts[1].strip())
            if lo > hi:
                raise ValueError(f"descending CPU range {part!r} in {spec!r}")
            cpus.extend(range(lo, hi + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"invalid CPU index {part!r} in {spec!r}")
            cpus.append(int(part))
    return sorted(set(cpus))


def parse_thermal_cooldown(explicit: int | None) -> tuple[int, str]:
    """Resolve thermal cooldown seconds: explicit flag -> NAM_THERMAL_COOLDOWN_S -> 0."""
    if explicit is not None:
        if explicit < 0:
            raise ValueError("--cooldown must be a non-negative integer")
        return explicit, f"explicit (--cooldown {explicit})"

    raw = os.environ.get("NAM_THERMAL_COOLDOWN_S", "").strip()
    if not raw:
        return 0, "default (0)"
    if not raw.isdigit():
        raise ValueError(
            f"NAM_THERMAL_COOLDOWN_S must be a non-negative integer, got {raw!r}"
        )
    value = int(raw)
    return value, f"NAM_THERMAL_COOLDOWN_S={value}"


def process_allowed_cpus() -> list[int]:
    """Return CPU indices allowed for the current process, or empty if unavailable."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return sorted(os.sched_getaffinity(0))
        except OSError:
            return []
    return []


def is_cpu_online(sysfs_cpu_dir: Path, cpu: int) -> bool:
    """Return True if ``cpu`` appears online according to sysfs."""
    online_file = sysfs_cpu_dir / f"cpu{cpu}" / "online"
    if not online_file.is_file():
        # cpu0 typically has no 'online' file on Linux and is always online.
        return (sysfs_cpu_dir / f"cpu{cpu}").is_dir() or cpu == 0
    try:
        return online_file.read_text(encoding="utf-8").strip() == "1"
    except OSError:
        return False


def format_cpu_list(cpus: list[int]) -> str:
    """Compact sorted CPU indices into a canonical cpulist string."""
    if not cpus:
        return ""
    ranges: list[str] = []
    start = prev = cpus[0]
    for cpu in cpus[1:]:
        if cpu == prev + 1:
            prev = cpu
            continue
        ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
        start = prev = cpu
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def resolve_bench_core(
    explicit_core: str | None,
    no_pin: bool,
    sysfs_cpu_dir: Path = Path("/sys/devices/system/cpu"),
) -> tuple[str | None, str, bool, list[str]]:
    """Resolve CPU affinity matching ``src/testing/qa/pick_core.rs`` semantics.

    Precedence:
      1. ``--no-pin`` -> unpinned
      2. ``--core <spec>`` -> explicit validated cpulist
      3. ``NAM_BENCH_CORE`` -> ``GAP`` (unpinned), explicit validated cpulist, or ``auto``
      4. First online permitted CPU from sysfs ``isolated``
      5. First online permitted CPU from process affinity mask / sysfs ``online``
      6. ``None`` (unpinned / GAP)

    Returns ``(core_spec, description, is_explicit, warnings)``.
    """
    warnings: list[str] = []
    allowed = process_allowed_cpus()
    allowed_set = set(allowed)

    def validate_explicit(raw: str, source: str) -> str:
        cpus = parse_cpu_list(raw)
        if not cpus:
            raise ValueError(f"{source} specified no valid CPU indices: {raw!r}")
        if allowed_set:
            disallowed = [c for c in cpus if c not in allowed_set]
            if disallowed:
                warnings.append(
                    f"{source} includes CPUs outside process affinity mask: {format_cpu_list(disallowed)}"
                )
        if sysfs_cpu_dir.is_dir():
            offline = [c for c in cpus if not is_cpu_online(sysfs_cpu_dir, c)]
            if offline:
                raise ValueError(
                    f"{source} includes offline CPU(s): {format_cpu_list(offline)}"
                )
        return format_cpu_list(cpus)

    if no_pin:
        return None, "unpinned (--no-pin)", True, warnings

    if explicit_core is not None:
        core = validate_explicit(explicit_core, "--core")
        return core, f"explicit (--core {core})", True, warnings

    env_core = os.environ.get("NAM_BENCH_CORE", "").strip()
    if env_core == "GAP":
        warnings.append("NAM_BENCH_CORE=GAP: running unpinned (results may have higher variance)")
        return None, "unpinned (NAM_BENCH_CORE=GAP)", True, warnings
    if env_core and env_core != "auto":
        core = validate_explicit(env_core, "NAM_BENCH_CORE")
        return core, f"NAM_BENCH_CORE={core}", True, warnings

    # Step 4: first online permitted CPU from sysfs isolated list.
    iso_path = sysfs_cpu_dir / "isolated"
    if iso_path.is_file():
        try:
            iso_cpus = parse_cpu_list(iso_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            warnings.append(f"ignoring invalid {iso_path}: {exc}")
            iso_cpus = []
        for cpu in iso_cpus:
            if (not allowed_set or cpu in allowed_set) and is_cpu_online(sysfs_cpu_dir, cpu):
                return str(cpu), f"sysfs isolated (cpu{cpu})", False, warnings

    # Step 5: first permitted online CPU (matches pick_core.rs fallback).
    if allowed:
        for cpu in allowed:
            cpu_dir = sysfs_cpu_dir / f"cpu{cpu}"
            if not sysfs_cpu_dir.is_dir() or not cpu_dir.is_dir() or is_cpu_online(sysfs_cpu_dir, cpu):
                warnings.append(
                    f"no isolated CPU detected; falling back to first permitted online CPU (cpu{cpu})"
                )
                return str(cpu), f"process affinity fallback (cpu{cpu})", False, warnings

    online_path = sysfs_cpu_dir / "online"
    if online_path.is_file():
        try:
            online_cpus = parse_cpu_list(online_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            online_cpus = []
        for cpu in online_cpus:
            if is_cpu_online(sysfs_cpu_dir, cpu):
                warnings.append(
                    f"no isolated CPU detected; falling back to first online CPU (cpu{cpu})"
                )
                return str(cpu), f"sysfs online fallback (cpu{cpu})", False, warnings

    warnings.append("no CPU affinity detected; running unpinned")
    return None, "unpinned (no permitted CPU detected)", False, warnings


def read_host_cpu_model() -> str | None:
    """Read host CPU model name from ``/proc/cpuinfo`` when available."""
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return None
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                _, value = line.split(":", 1)
                return value.strip()
    except OSError:
        return None
    return None


def read_scaling_governors(core_spec: str | None) -> dict[str, str]:
    """Read cpufreq scaling_governor for each CPU in ``core_spec``."""
    if not core_spec:
        return {}
    try:
        cpus = parse_cpu_list(core_spec)
    except ValueError:
        return {}
    governors: dict[str, str] = {}
    for cpu in cpus:
        gov_path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor")
        if gov_path.is_file():
            try:
                governors[f"cpu{cpu}"] = gov_path.read_text(encoding="utf-8").strip()
            except OSError:
                pass
    return governors


def read_bench_provenance(bench_bin: Path) -> dict[str, str]:
    """Load ``.build_provenance`` generated by ``utils/ensure_namcore_bench.sh``."""
    for parent in (bench_bin.parent.parent, bench_bin.parent):
        prov_file = parent / ".build_provenance"
        if prov_file.is_file():
            data: dict[str, str] = {}
            try:
                for line in prov_file.read_text(encoding="utf-8").splitlines():
                    if "=" in line:
                        key, val = line.split("=", 1)
                        data[key.strip()] = val.strip()
                return data
            except OSError:
                return {}
    return {}


def ensure_bench_binary(repo_root: Path, override: Path | None) -> Path:
    """Locate or build ``benchmodel_bufsize`` via ``utils/ensure_namcore_bench.sh``."""
    if override is not None:
        if not override.is_file() or not os.access(override, os.X_OK):
            raise RuntimeError(f"bench binary not executable: {override}")
        return override

    script = repo_root / "utils" / "ensure_namcore_bench.sh"
    env = {**os.environ, "lib_quiet": "1"}
    proc = subprocess.run(
        ["bash", str(script)],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ensure_namcore_bench.sh failed (rc={proc.returncode}):\n{proc.stderr.strip()}"
        )

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("ensure_namcore_bench.sh returned no directory path on stdout")
    bin_dir = Path(lines[-1])
    for name in ("benchmodel_bufsize", "benchmodel_bufsize.exe"):
        candidate = bin_dir / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise RuntimeError(f"benchmodel_bufsize not found in {bin_dir}")


def run_cpp_trial(
    bench_bin: Path,
    model_path: Path,
    target: BenchTarget,
    iters: int,
    core: str | None,
) -> float:
    """Run one ``benchmodel_bufsize`` invocation and return latency in us/block."""
    cmd: list[str] = []
    if core is not None:
        if shutil.which("taskset") is None:
            raise RuntimeError(f"CPU pinning requested (core={core}) but 'taskset' is not in PATH")
        cmd.extend(["taskset", "-c", core])
    cmd.extend([str(bench_bin), str(model_path), str(target.block_size), str(iters)])
    if not target.fast_tanh:
        cmd.append("--no-fast-tanh")

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{target.contract_id} ({target.fixture}) failed (rc={proc.returncode}): "
            f"{proc.stderr.strip()}"
        )

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines or "," not in lines[-1]:
        raise RuntimeError(
            f"{target.contract_id} ({target.fixture}) returned unexpected output: {proc.stdout!r}"
        )
    _, avg_us_str = lines[-1].split(",", 1)
    blocks_per_iter = BENCH_TOTAL_SAMPLES // target.block_size
    value = float(avg_us_str) / blocks_per_iter
    if not math.isfinite(value) or value <= 0.0:
        raise RuntimeError(
            f"{target.contract_id} ({target.fixture}) returned invalid latency: {value!r}"
        )
    return value


def run_cpp_target(
    bench_bin: Path,
    model_path: Path,
    target: BenchTarget,
    trials: int,
    iters: int,
    core: str | None,
) -> tuple[float, float, float, float, float, float, list[float]]:
    """Run ``trials`` independent invocations and return robust latency statistics."""
    samples = [run_cpp_trial(bench_bin, model_path, target, iters, core) for _ in range(trials)]
    median_us = statistics.median(samples)
    mean_us = statistics.fmean(samples)
    stddev_us = statistics.stdev(samples) if len(samples) > 1 else 0.0
    cov_pct = (stddev_us / mean_us * 100.0) if mean_us > 0.0 else 0.0
    return median_us, min(samples), max(samples), mean_us, stddev_us, cov_pct, samples


def summarize_rows(rows: list[ComparisonRow]) -> dict[str, object]:
    """Compute aggregate comparison statistics over measured rows."""
    if not rows:
        return {
            "count": 0,
            "rust_faster": 0,
            "cpp_faster": 0,
            "geomean_speedup": None,
            "slower_ids": [],
            "noisy_ids": [],
        }
    rust_faster = sum(1 for r in rows if r.rust_speedup > 1.0)
    cpp_faster = [r.contract_id for r in rows if r.rust_speedup < 1.0]
    noisy_ids = [r.contract_id for r in rows if r.namcore_cpp_cov_pct > NOISY_COV_THRESHOLD_PCT]
    geomean = math.exp(sum(math.log(r.rust_speedup) for r in rows) / len(rows))
    return {
        "count": len(rows),
        "rust_faster": rust_faster,
        "cpp_faster": len(cpp_faster),
        "geomean_speedup": round(geomean, 4),
        "slower_ids": cpp_faster,
        "noisy_ids": noisy_ids,
    }


def render_markdown(
    contract: dict[str, object],
    core_desc: str,
    cooldown_s: int,
    trials: int,
    iters: int,
    governors: dict[str, str],
    bench_prov: dict[str, str],
    rows: list[ComparisonRow],
    summary: dict[str, object],
    warnings: list[str],
) -> str:
    """Format comparison results as a Markdown report."""
    prov = contract.get("provenance", {})
    commit = str(prov.get("git_commit", "unknown"))[:12]
    cpu_model = str(prov.get("cpu_model", "unknown"))
    gov_text = ", ".join(f"{k}={v}" for k, v in governors.items()) or "unknown"
    core_commit = bench_prov.get("core_commit", "unknown")[:12]
    cpp_flags = bench_prov.get("flags", "unknown")

    lines = [
        f"Contract: `{commit}` | CPU: {cpu_model} | Affinity: `{core_desc}` | Governor: `{gov_text}`",
        f"NAMCore bench: `{core_commit}` | flags: `{cpp_flags}` | trials={trials} | iters={iters} | cooldown={cooldown_s}s",
        "",
        "| Contract ID | Block | Rust Median (us) | C++ Median (us) | C++ Min-Max (us) | CoV % | Rust Speedup | Notes |",
        "|:---|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in rows:
        spread = f"{r.namcore_cpp_min_us:.2f}-{r.namcore_cpp_max_us:.2f}"
        note = r.note
        if r.namcore_cpp_cov_pct > NOISY_COV_THRESHOLD_PCT:
            note = f"{note}; high CoV" if note else "high CoV"
        lines.append(
            f"| `{r.contract_id}` | {r.block_size} | {r.rust_contract_us:.2f} | "
            f"{r.namcore_cpp_us:.2f} | {spread} | {r.namcore_cpp_cov_pct:.1f}% | "
            f"{r.rust_speedup:.2f}x | {note} |"
        )
    if summary["count"]:
        slower = ", ".join(f"`{cid}`" for cid in summary["slower_ids"]) or "none"
        lines.extend(
            [
                "",
                f"Summary: Rust faster in {summary['rust_faster']}/{summary['count']} targets "
                f"(geomean {summary['geomean_speedup']:.2f}x); C++ faster: {slower}.",
            ]
        )
        if summary["noisy_ids"]:
            noisy = ", ".join(f"`{cid}`" for cid in summary["noisy_ids"])
            lines.append(
                f"Noise warning (CoV > {NOISY_COV_THRESHOLD_PCT:.1f}%): {noisy}."
            )
    if warnings:
        lines.extend(["", "Warnings:"])
        for warning in warnings:
            lines.append(f"- {warning}")
    lines.extend(["", OMITTED_NOTE, "", "Methodology:"])
    for item in METHODOLOGY_NOTES:
        lines.append(f"- {item}")
    return "\n".join(lines)


def render_tsv(rows: list[ComparisonRow]) -> str:
    """Format comparison results as tab-separated rows."""
    lines = [
        "contract_id\tblock_size\trust_contract_us\tnamcore_cpp_median_us\t"
        "namcore_cpp_min_us\tnamcore_cpp_max_us\tnamcore_cpp_mean_us\t"
        "namcore_cpp_stddev_us\tnamcore_cpp_cov_pct\trust_speedup\tnotes"
    ]
    for r in rows:
        lines.append(
            f"{r.contract_id}\t{r.block_size}\t{r.rust_contract_us:.4f}\t"
            f"{r.namcore_cpp_us:.4f}\t{r.namcore_cpp_min_us:.4f}\t"
            f"{r.namcore_cpp_max_us:.4f}\t{r.namcore_cpp_mean_us:.4f}\t"
            f"{r.namcore_cpp_stddev_us:.4f}\t{r.namcore_cpp_cov_pct:.2f}\t"
            f"{r.rust_speedup:.4f}\t{r.note}"
        )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Compare C++ NAMCore benchmodel_bufsize latency against a Rust quality contract."
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path(DEFAULT_CONTRACT),
        help=f"Path to quality-contract JSON (default: {DEFAULT_CONTRACT}).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help=(
            "Independent benchmodel_bufsize invocations per target; "
            f"median is reported (default: {DEFAULT_TRIALS})."
        ),
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=DEFAULT_ITERS,
        help=f"Timed 2-second iterations per trial inside benchmodel_bufsize (default: {DEFAULT_ITERS}).",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=None,
        help="Seconds to sleep between targets (overrides NAM_THERMAL_COOLDOWN_S; default: 0).",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Case-insensitive substring filter on contract ID or fixture filename.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json", "tsv"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--core",
        default=None,
        help="Explicit CPU core/list for taskset -c (overrides NAM_BENCH_CORE and sysfs).",
    )
    parser.add_argument(
        "--no-pin",
        action="store_true",
        help="Disable CPU affinity pinning (do not invoke taskset).",
    )
    parser.add_argument(
        "--bench-bin",
        type=Path,
        default=None,
        help="Path to an existing benchmodel_bufsize binary (skips ensure_namcore_bench.sh).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = parse_args(argv)
    if args.iters < 1:
        print("ERROR: --iters must be >= 1", file=sys.stderr)
        return 2
    if args.trials < 1:
        print("ERROR: --trials must be >= 1", file=sys.stderr)
        return 2

    try:
        cooldown_s, cooldown_src = parse_thermal_cooldown(args.cooldown)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    repo_root = Path(__file__).resolve().parent.parent
    contract_path = args.contract if args.contract.is_absolute() else repo_root / args.contract
    if not contract_path.is_file():
        print(f"ERROR: contract not found: {contract_path}", file=sys.stderr)
        return 2

    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: failed to read contract {contract_path}: {exc}", file=sys.stderr)
        return 2

    perf = {entry["id"]: entry for entry in contract.get("performance", [])}
    needle = args.filter.strip().lower()
    selected = [
        t
        for t in BENCH_TARGETS
        if not needle or needle in t.contract_id.lower() or needle in t.fixture.lower()
    ]
    if not selected:
        print(f"ERROR: no targets matched filter {args.filter!r}", file=sys.stderr)
        return 2

    try:
        core, core_desc, is_explicit, warnings = resolve_bench_core(args.core, args.no_pin)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if core is not None and shutil.which("taskset") is None:
        if is_explicit:
            print(
                f"ERROR: explicit CPU pinning requested ({core_desc}) but 'taskset' is not in PATH",
                file=sys.stderr,
            )
            return 2
        warnings.append("taskset not found; running unpinned")
        core, core_desc = None, "unpinned (taskset unavailable)"

    host_cpu = read_host_cpu_model()
    contract_cpu = str(contract.get("provenance", {}).get("cpu_model", "")).strip()
    if host_cpu and contract_cpu and host_cpu != contract_cpu:
        warnings.append(
            f"host CPU ({host_cpu!r}) differs from contract CPU ({contract_cpu!r})"
        )

    governors = read_scaling_governors(core)
    non_perf_govs = {k: v for k, v in governors.items() if v != "performance"}
    if non_perf_govs:
        gov_str = ", ".join(f"{k}={v}" for k, v in non_perf_govs.items())
        warnings.append(f"CPU scaling governor is not 'performance': {gov_str}")

    for warning in warnings:
        print(f"WARN: {warning}", file=sys.stderr)

    try:
        bench_bin = ensure_bench_binary(repo_root, args.bench_bin)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    bench_prov = read_bench_provenance(bench_bin)
    models_dir = Path(os.environ.get("NAM_MODELS_DIR", repo_root / "tests" / "fixtures" / "models"))
    rows: list[ComparisonRow] = []
    for idx, target in enumerate(selected):
        if target.contract_id not in perf:
            print(f"ERROR: contract {contract_path} missing {target.contract_id}", file=sys.stderr)
            return 2
        entry = perf[target.contract_id]
        unit = entry.get("unit")
        if unit is not None and unit != "per_block_us":
            print(
                f"ERROR: unsupported unit {unit!r} for {target.contract_id} in {contract_path}",
                file=sys.stderr,
            )
            return 2
        model_path = models_dir / target.fixture
        if not model_path.is_file():
            print(f"ERROR: fixture not found: {model_path}", file=sys.stderr)
            return 2
        if idx > 0 and cooldown_s > 0:
            print(
                f"INFO: thermal cooldown {cooldown_s}s before {target.contract_id}",
                file=sys.stderr,
            )
            time.sleep(cooldown_s)
        try:
            median_us, min_us, max_us, mean_us, stddev_us, cov_pct, samples = run_cpp_target(
                bench_bin, model_path, target, args.trials, args.iters, core
            )
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        rust_us = float(entry["median_latency_us"])
        rows.append(
            ComparisonRow(
                contract_id=target.contract_id,
                fixture=target.fixture,
                block_size=target.block_size,
                fast_tanh=target.fast_tanh,
                rust_contract_us=round(rust_us, 4),
                namcore_cpp_us=round(median_us, 4),
                namcore_cpp_min_us=round(min_us, 4),
                namcore_cpp_max_us=round(max_us, 4),
                namcore_cpp_mean_us=round(mean_us, 4),
                namcore_cpp_stddev_us=round(stddev_us, 4),
                namcore_cpp_cov_pct=round(cov_pct, 2),
                rust_speedup=round(median_us / rust_us, 4),
                trials_us=[round(s, 4) for s in samples],
                note=target.note,
            )
        )

    summary = summarize_rows(rows)
    if args.format == "markdown":
        print(
            render_markdown(
                contract,
                core_desc,
                cooldown_s,
                args.trials,
                args.iters,
                governors,
                bench_prov,
                rows,
                summary,
                warnings,
            )
        )
    elif args.format == "tsv":
        print(render_tsv(rows))
    else:
        payload = {
            "contract": str(contract_path.relative_to(repo_root))
            if contract_path.is_relative_to(repo_root)
            else str(contract_path),
            "contract_provenance": contract.get("provenance", {}),
            "host_cpu_model": host_cpu,
            "bench_binary": str(bench_bin),
            "bench_provenance": bench_prov,
            "affinity": {"core": core, "source": core_desc, "governors": governors},
            "thermal_cooldown": {"seconds": cooldown_s, "source": cooldown_src},
            "trials": args.trials,
            "iters": args.iters,
            "warnings": warnings,
            "summary": summary,
            "results": [asdict(r) for r in rows],
            "omitted": OMITTED_NOTE,
            "methodology": list(METHODOLOGY_NOTES),
        }
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
