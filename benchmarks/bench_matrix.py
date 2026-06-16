# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import argparse
import importlib.util
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flash_kda


D = 128
LOWER_BOUND = -5.0


CASES = {
    "fixed1024": [1024],
    "fixed8192": [8192],
    "fixed16384": [16384],
    "var_equal8": [1024] * 8,
    "var_mix6": [1300, 547, 2048, 963, 271, 3063],
    "var_tail6": [17, 33, 65, 127, 255, 511],
}

BENCHMARK_MODE = "full_forward_random_pool"


@dataclass
class PoolEntry:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor
    out: torch.Tensor
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    initial_bf16: torch.Tensor | None
    final_bf16: torch.Tensor | None
    initial_fp32: torch.Tensor | None
    final_fp32: torch.Tensor | None


class RandomPool:
    def __init__(self, seq_lens, h, pool_size, seed, device):
        self.seq_lens = tuple(int(x) for x in seq_lens)
        self.total_t = sum(self.seq_lens)
        self.h = int(h)
        self.n_seq = len(self.seq_lens)
        self.scale = 1.0 / math.sqrt(D)
        self.entries = []
        self.cu_seqlens = None
        if self.n_seq > 1:
            cu = [0]
            for length in self.seq_lens:
                cu.append(cu[-1] + int(length))
            self.cu_seqlens = torch.tensor(cu, dtype=torch.long, device=device)

        for i in range(pool_size):
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed) + 1009 * i + 9173 * self.h + self.total_t)
            shape = (1, self.total_t, self.h, D)
            q = F.normalize(
                torch.randn(shape, dtype=torch.float32, device=device, generator=gen),
                p=2,
                dim=-1,
            ).to(torch.bfloat16)
            k = F.normalize(
                torch.randn(shape, dtype=torch.float32, device=device, generator=gen),
                p=2,
                dim=-1,
            ).to(torch.bfloat16)
            v = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)
            g = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=gen)
            beta = torch.randn(
                (1, self.total_t, self.h),
                dtype=torch.bfloat16,
                device=device,
                generator=gen,
            )
            out = torch.empty_like(q)
            A_log = torch.rand(self.h, dtype=torch.float32, device=device, generator=gen)
            dt_bias = torch.rand(
                self.h, D, dtype=torch.float32, device=device, generator=gen
            )
            state_shape = (self.n_seq, self.h, D, D)
            initial_fp32 = torch.randn(
                state_shape, dtype=torch.float32, device=device, generator=gen
            )
            final_fp32 = torch.empty_like(initial_fp32)
            initial_bf16 = initial_fp32.to(torch.bfloat16)
            final_bf16 = torch.empty_like(initial_bf16)
            self.entries.append(
                PoolEntry(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    out=out,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    initial_bf16=initial_bf16,
                    final_bf16=final_bf16,
                    initial_fp32=initial_fp32,
                    final_fp32=final_fp32,
                )
            )

        for field in PoolEntry.__dataclass_fields__:
            tensors = [getattr(entry, field) for entry in self.entries]
            pointers = [tensor.data_ptr() for tensor in tensors if tensor is not None]
            if len(pointers) != len(set(pointers)):
                raise RuntimeError(f"random pool reuses storage for {field}")

    def state_args(self, entry, state_mode):
        if state_mode == "none":
            return None, None
        if state_mode == "bf16":
            return entry.initial_bf16, entry.final_bf16
        if state_mode == "fp32":
            return entry.initial_fp32, entry.final_fp32
        raise ValueError(f"unknown state mode: {state_mode}")


def _call(module, pool, entry, state_mode):
    initial, final = pool.state_args(entry, state_mode)
    kwargs = {}
    if pool.cu_seqlens is not None:
        kwargs["cu_seqlens"] = pool.cu_seqlens
    module.fwd(
        entry.q,
        entry.k,
        entry.v,
        entry.g,
        entry.beta,
        pool.scale,
        entry.out,
        A_log=entry.A_log,
        dt_bias=entry.dt_bias,
        lower_bound=LOWER_BOUND,
        initial_state=initial,
        final_state=final,
        **kwargs,
    )


def _bench(module, pool, state_mode, warmup, iters, repeats):
    idx = 0
    for _ in range(max(1, warmup)):
        _call(module, pool, pool.entries[idx % len(pool.entries)], state_mode)
        idx += 1
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
        for i in range(iters):
            entry = pool.entries[idx % len(pool.entries)]
            starts[i].record()
            _call(module, pool, entry, state_mode)
            ends[i].record()
            idx += 1
        torch.cuda.synchronize()
        samples.extend(float(s.elapsed_time(e)) for s, e in zip(starts, ends))
    samples.sort()
    n = len(samples)
    return {
        "mean_ms": sum(samples) / n,
        "median_ms": samples[n // 2],
        "min_ms": samples[0],
        "max_ms": samples[-1],
    }


def _load_reference(reference_root):
    root = Path(reference_root).resolve()
    init_py = root / "flash_kda" / "__init__.py"
    if not init_py.exists():
        raise FileNotFoundError(f"missing FlashKDA package at {init_py}")
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("flash_kda_reference", init_py)
    module = importlib.util.module_from_spec(spec)
    sys.modules["flash_kda_reference"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _parse_csv(value, cast=str):
    return [cast(x) for x in value.split(",") if x]


def _fmt_ms(value):
    return "" if value is None else f"{value:.4f}"


def _run_case(args, case_name, seq_lens, h, state_mode, reference):
    device = torch.device("cuda")
    pool = RandomPool(
        seq_lens=seq_lens,
        h=h,
        pool_size=args.pool_size,
        seed=args.seed,
        device=device,
    )
    row = {
        "case": case_name,
        "seq_lens": list(seq_lens),
        "H": int(h),
        "D": D,
        "state": state_mode,
        "pool_size": args.pool_size,
        "benchmark_mode": BENCHMARK_MODE,
    }

    if args.provider in ("flashkda", "both"):
        row["flashkda"] = _bench(
            flash_kda, pool, state_mode, args.warmup, args.iters, args.repeats
        )
        row["selected_backend"] = getattr(flash_kda, "_last_backend", None)

    if args.provider in ("reference", "both"):
        row["FlashKDA"] = _bench(
            reference, pool, state_mode, args.warmup, args.iters, args.repeats
        )

    if "flashkda" in row and "FlashKDA" in row:
        ours = row["flashkda"]["median_ms"]
        ref = row["FlashKDA"]["median_ms"]
        row["speedup_vs_FlashKDA"] = ref / ours
        row["beats_FlashKDA"] = ours < ref
    return row


def _print_header():
    print(
        "| Case | H | State | Backend | flashkda median ms | "
        "FlashKDA median ms | Speedup |"
    )
    print("|---|---:|---|---|---:|---:|---:|")


def _print_row(row):
    ours = row.get("flashkda", {}).get("median_ms")
    ref = row.get("FlashKDA", {}).get("median_ms")
    speedup = row.get("speedup_vs_FlashKDA")
    print(
        f"| {row['case']} | {row['H']} | {row['state']} | "
        f"{row.get('selected_backend', '')} | {_fmt_ms(ours)} | "
        f"{_fmt_ms(ref)} | {_fmt_ms(speedup)} |"
    )


def _print_table(rows):
    _print_header()
    for row in rows:
        _print_row(row)


def main():
    parser = argparse.ArgumentParser(
        description="FlashKDA benchmark matrix with random input pools."
    )
    parser.add_argument("--provider", choices=["flashkda", "reference", "both"], default="both")
    parser.add_argument("--reference-root", default="../FlashKDA")
    parser.add_argument(
        "--cases",
        default="fixed1024,fixed8192,fixed16384,var_equal8,var_mix6,var_tail6",
    )
    parser.add_argument("--H", default="32,64,96")
    parser.add_argument("--state-modes", default="none,bf16,fp32")
    parser.add_argument("--pool-size", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.pool_size < 2:
        raise ValueError("--pool-size must be at least 2 for random-pool benchmarking")
    forced_backend = os.environ.get("FLASHKDA_BACKEND", "auto").strip().lower()
    if forced_backend not in ("", "auto"):
        raise RuntimeError("unset FLASHKDA_BACKEND for apple-to-apple benchmarking")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the benchmark matrix")

    reference = None
    if args.provider in ("reference", "both"):
        reference = _load_reference(args.reference_root)

    case_names = _parse_csv(args.cases)
    h_values = _parse_csv(args.H, int)
    state_modes = _parse_csv(args.state_modes)

    rows = []
    _print_header()
    for case_name in case_names:
        if case_name not in CASES:
            raise ValueError(f"unknown case {case_name}; choices: {sorted(CASES)}")
        for h in h_values:
            for state_mode in state_modes:
                row = _run_case(
                    args,
                    case_name,
                    CASES[case_name],
                    h,
                    state_mode,
                    reference,
                )
                rows.append(row)
                _print_row(row)

    print("\nSummary")
    _print_table(rows)

    if args.json is not None:
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
