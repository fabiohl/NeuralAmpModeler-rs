#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

"""Compare C++ NAMCore inference latency against a Rust quality contract.

Builds (via ``utils/ensure_namcore_bench.sh``) and executes upstream C++
``benchmodel_bufsize`` across every model target in a Rust quality contract
that has a 1:1 C++ equivalent, normalizing each measurement to microseconds per
block and computing Rust-vs-C++ speedup ratios.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

BENCH_TOTAL_SAMPLES = 48000 * 2  # Fixed 2 s @ 48 kHz window in benchmodel_bufsize.cpp
DEFAULT_CONTRACT = "docs/quality-contract_x86_zen3_laptop.json"
OMITTED_NOTE = (
    "Omitted (7): 6 Rust-only DSP/pipeline targets (RT_DSP_*) + "
    "RT_Sequential_Chain (sequential_linear_wavenet.nam has no sample_rate "
    "and throws in benchmodel_bufsize)."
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
    rust_speedup: float
    note: str


def parse_cpu_list(spec: str) -> list[int]:
    """Expand a Linux sysfs cpulist string (e.g. ``'0,2-3,8'``) into CPU indices."""
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def resolve_bench_core(explicit_core: str | None, no_pin: bool) -> tuple[str | None, str]:
    """Resolve CPU affinity: explicit flag -> NAM_BENCH_CORE -> isolated online CPU."""
    if no_pin:
        return None, "unpinned (--no-pin)"
    if explicit_core:
        return explicit_core.strip(), f"explicit (--core {explicit_core.strip()})"

    env_core = os.environ.get("NAM_BENCH_CORE", "").strip()
    if env_core and env_core not in {"auto", "GAP"}:
        return env_core, f"NAM_BENCH_CORE={env_core}"

    iso_path = Path("/sys/devices/system/cpu/isolated")
    online_path = Path("/sys/devices/system/cpu/online")
    if iso_path.is_file():
        isolated = parse_cpu_list(iso_path.read_text(encoding="utf-8"))
        if isolated:
            if online_path.is_file():
                online = set(parse_cpu_list(online_path.read_text(encoding="utf-8")))
                isolated = [cpu for cpu in isolated if cpu in online]
            if isolated:
                return str(isolated[0]), "sysfs isolated"

    return None, "unpinned (no isolated CPU detected)"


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


def run_cpp_target(
    bench_bin: Path,
    model_path: Path,
    target: BenchTarget,
    iters: int,
    core: str | None,
) -> float:
    """Run ``benchmodel_bufsize`` on one model and return latency in us/block."""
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

    last_line = proc.stdout.strip().splitlines()[-1]
    _, avg_us_str = last_line.split(",", 1)
    blocks_per_iter = BENCH_TOTAL_SAMPLES // target.block_size
    return float(avg_us_str) / blocks_per_iter


def summarize_rows(rows: list[ComparisonRow]) -> dict[str, object]:
    """Compute aggregate comparison statistics over measured rows."""
    if not rows:
        return {"count": 0, "rust_faster": 0, "cpp_faster": 0, "geomean_speedup": None, "slower_ids": []}
    rust_faster = sum(1 for r in rows if r.rust_speedup > 1.0)
    cpp_faster = [r.contract_id for r in rows if r.rust_speedup < 1.0]
    geomean = math.exp(sum(math.log(r.rust_speedup) for r in rows) / len(rows))
    return {
        "count": len(rows),
        "rust_faster": rust_faster,
        "cpp_faster": len(cpp_faster),
        "geomean_speedup": round(geomean, 4),
        "slower_ids": cpp_faster,
    }


def render_markdown(
    contract: dict[str, object],
    core_desc: str,
    iters: int,
    rows: list[ComparisonRow],
    summary: dict[str, object],
) -> str:
    """Format comparison results as a Markdown report."""
    prov = contract.get("provenance", {})
    commit = str(prov.get("git_commit", "unknown"))[:12]
    cpu_model = str(prov.get("cpu_model", "unknown"))
    lines = [
        f"Contract: `{commit}` | CPU: {cpu_model} | Affinity: `{core_desc}` | iters={iters}",
        "",
        "| Contract ID | Block | Rust Contract (us) | NAMCore C++ (us) | Rust Speedup | Notes |",
        "|:---|---:|---:|---:|---:|:---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r.contract_id}` | {r.block_size} | {r.rust_contract_us:.2f} | "
            f"{r.namcore_cpp_us:.2f} | {r.rust_speedup:.2f}x | {r.note} |"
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
    lines.append(OMITTED_NOTE)
    return "\n".join(lines)


def render_tsv(rows: list[ComparisonRow]) -> str:
    """Format comparison results as tab-separated rows."""
    lines = ["contract_id\tblock_size\trust_contract_us\tnamcore_cpp_us\trust_speedup\tnotes"]
    for r in rows:
        lines.append(
            f"{r.contract_id}\t{r.block_size}\t{r.rust_contract_us:.4f}\t"
            f"{r.namcore_cpp_us:.4f}\t{r.rust_speedup:.4f}\t{r.note}"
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
        "--iters",
        type=int,
        default=10,
        help="Timed 2-second iterations per target in benchmodel_bufsize (default: 10).",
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

    repo_root = Path(__file__).resolve().parent.parent
    contract_path = args.contract if args.contract.is_absolute() else repo_root / args.contract
    if not contract_path.is_file():
        print(f"ERROR: contract not found: {contract_path}", file=sys.stderr)
        return 2

    contract = json.loads(contract_path.read_text(encoding="utf-8"))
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

    core, core_desc = resolve_bench_core(args.core, args.no_pin)
    if core is not None and shutil.which("taskset") is None and args.core is None:
        print("WARN: taskset not found; running unpinned", file=sys.stderr)
        core, core_desc = None, "unpinned (taskset unavailable)"

    try:
        bench_bin = ensure_bench_binary(repo_root, args.bench_bin)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    models_dir = Path(os.environ.get("NAM_MODELS_DIR", repo_root / "tests" / "fixtures" / "models"))
    rows: list[ComparisonRow] = []
    for target in selected:
        if target.contract_id not in perf:
            print(f"ERROR: contract {contract_path} missing {target.contract_id}", file=sys.stderr)
            return 2
        model_path = models_dir / target.fixture
        if not model_path.is_file():
            print(f"ERROR: fixture not found: {model_path}", file=sys.stderr)
            return 2
        try:
            cpp_us = run_cpp_target(bench_bin, model_path, target, args.iters, core)
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        rust_us = float(perf[target.contract_id]["median_latency_us"])
        rows.append(
            ComparisonRow(
                contract_id=target.contract_id,
                fixture=target.fixture,
                block_size=target.block_size,
                fast_tanh=target.fast_tanh,
                rust_contract_us=round(rust_us, 4),
                namcore_cpp_us=round(cpp_us, 4),
                rust_speedup=round(cpp_us / rust_us, 4),
                note=target.note,
            )
        )

    summary = summarize_rows(rows)
    if args.format == "markdown":
        print(render_markdown(contract, core_desc, args.iters, rows, summary))
    elif args.format == "tsv":
        print(render_tsv(rows))
    else:
        payload = {
            "contract": str(contract_path.relative_to(repo_root))
            if contract_path.is_relative_to(repo_root)
            else str(contract_path),
            "contract_provenance": contract.get("provenance", {}),
            "bench_binary": str(bench_bin),
            "affinity": {"core": core, "source": core_desc},
            "iters": args.iters,
            "summary": summary,
            "results": [asdict(r) for r in rows],
            "omitted": OMITTED_NOTE,
        }
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
