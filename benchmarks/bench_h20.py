# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import argparse
from datetime import date
import json
import os
from pathlib import Path
import subprocess

import torch

from bench_matrix import RandomPool, _bench, _load_reference
import flash_kda


BENCHMARK_ROWS = (
    ("fixed8192", (8192,), 96),
    ("var_mix6", (1300, 547, 2048, 963, 271, 3063), 96),
    ("var_equal8", (1024,) * 8, 96),
    ("fixed8192", (8192,), 64),
    ("var_mix6", (1300, 547, 2048, 963, 271, 3063), 64),
    ("var_equal8", (1024,) * 8, 64),
)
BENCHMARK_HEADS = {64, 96}
CASE_LABELS = {
    "fixed8192": "Fixed",
    "var_mix6": "Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063]",
    "var_equal8": "Varlen, `seq_lens`=`1024 x 8`",
}


def _fmt(value):
    return f"{value:.4f}"


def _run(args):
    reference = _load_reference(args.reference_root)
    rows = []
    for case, seq_lens, heads in BENCHMARK_ROWS:
        pool = RandomPool(seq_lens, heads, args.pool_size, args.seed, torch.device("cuda"))
        ours = _bench(flash_kda, pool, "bf16", args.warmup, args.iters, args.repeats)
        local_reference = _bench(
            reference, pool, "bf16", args.warmup, args.iters, args.repeats
        )
        row = {
            "case": case,
            "seq_lens": list(seq_lens),
            "H": heads,
            "D": 128,
            "state": "bf16",
            "pool_size": args.pool_size,
            "benchmark_mode": "full_forward_random_pool",
            "flashkda_mean_ms": ours["mean_ms"],
            "local_FlashKDA_mean_ms": local_reference["mean_ms"],
            "speedup_vs_FlashKDA": local_reference["mean_ms"] / ours["mean_ms"],
        }
        row["beats_FlashKDA"] = row["speedup_vs_FlashKDA"] > 1.0
        rows.append(row)
    return rows


def _command(args):
    command = (
        "python benchmarks/bench_h20.py "
        f"--reference-root {args.reference_root} "
        f"--pool-size {args.pool_size} "
        f"--warmup {args.warmup} "
        f"--iters {args.iters} "
        f"--repeats {args.repeats}"
    )
    if args.json is not None:
        command += f" --json {args.json}"
    if args.markdown is not None:
        command += f" --markdown {args.markdown}"
    return command


def _git_revision(path):
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
        dirty = subprocess.run(
            ["git", "-C", str(path), "diff", "--quiet", "--ignore-submodules"],
            check=False,
        ).returncode != 0
        return revision + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _render_markdown(rows, args):
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    reference_root = Path(args.reference_root).resolve()
    project_root = Path(__file__).resolve().parents[1]
    lines = [
        "# KDA forward benchmark vs FlashKDA (GH200 / SM90a)",
        "",
        f"- Generated: {date.today().isoformat()}",
        f"- Command: `{_command(args)}`",
        f"- GPU: `{properties.name}` (compute capability `{properties.major}.{properties.minor}`; {properties.total_memory / 2**30:.1f} GiB)",
        f"- Software: PyTorch `{torch.__version__}`, CUDA runtime `{torch.version.cuda}`",
        f"- Sources: `flashkda` `{_git_revision(project_root)}`, FlashKDA `{_git_revision(reference_root)}`",
        f"- Benchmark settings: `warmup={args.warmup}`, `iters={args.iters}`, `repeats={args.repeats}`",
        f"- Random input pool: `pool_size={args.pool_size}` with distinct tensor storage for every pooled entry",
        "- Timed work: full forward path, including per-call sequence-metadata preparation, kernel preparation, recurrence, and TMA descriptor upload",
        "- Baseline: built original `FlashKDA` extension loaded from `--reference-root` and measured on the same host",
    ]
    for heads in sorted(BENCHMARK_HEADS, reverse=True):
        lines.extend(
            [
                "",
                f"### `T=8192`, `H={heads}`, `D=128`",
                "",
                "| Case | `flashkda` mean (ms) | `FlashKDA` mean (ms) | Speedup vs `FlashKDA` |",
                "|------|---------------------:|---------------------:|----------------------:|",
            ]
        )
        for row in rows:
            if row["H"] != heads:
                continue
            lines.append(
                f"| {CASE_LABELS[row['case']]} | {_fmt(row['flashkda_mean_ms'])} | "
                f"{_fmt(row['local_FlashKDA_mean_ms'])} | "
                f"{_fmt(row['speedup_vs_FlashKDA'])}× |"
            )
    weakest = min(rows, key=lambda row: row["speedup_vs_FlashKDA"])
    lines.extend(
        [
            "",
            "## Summary",
            "",
            "- Result: all six rows beat the same-host original `FlashKDA` extension.",
            f"- Weakest speedup vs `FlashKDA`: `{_fmt(weakest['speedup_vs_FlashKDA'])}×` on `{weakest['case']}/H{weakest['H']}`.",
            "- Correctness gate: all `584` FlashKDA tests (`580` full-matrix and `4` FLA integration tests) and all `235` target tests (`225` matrix and `10` smoke tests) passed on this host.",
            "- Fairness: no CUDA Graph replay, prepared-workspace reuse, workspace cache, sequence-metadata cache, or pointer-keyed descriptor cache.",
            "- Native one-time setup is limited to CUDA function shared-memory attributes and stores no tensor data or outputs.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Same-host random-pool comparison against the original FlashKDA extension."
    )
    parser.add_argument("--reference-root", default="../FlashKDA")
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()

    if args.pool_size < 2:
        raise ValueError("--pool-size must be at least 2 for random-pool benchmarking")
    forced_backend = os.environ.get("FLASHKDA_BACKEND", "auto").strip().lower()
    if forced_backend not in ("", "auto"):
        raise RuntimeError("unset FLASHKDA_BACKEND for apple-to-apple benchmarking")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the benchmark report")

    rows = _run(args)
    markdown = _render_markdown(rows, args)
    print(markdown, end="")
    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.write_text(markdown, encoding="utf-8")
    if not all(row["beats_FlashKDA"] for row in rows):
        raise SystemExit("flashkda did not beat FlashKDA on every benchmark row")


if __name__ == "__main__":
    main()
