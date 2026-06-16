# Kimi Delta Attention for Hopper

> One of the first four open-source GPU implementations produced by
> [INT21's PTX Kernel Factory](https://int21.ai).

`flashkda` is a FlashKDA-compatible forward implementation of Kimi Delta
Attention (KDA) for NVIDIA Hopper (`sm_90a`). It is built with standalone CUDA
C++ and inline PTX and was validated on an NVIDIA GH200 on June 8, 2026.

## Highlights

- **1.24x to 1.59x as fast as FlashKDA** across six same-host fixed- and
  variable-length scenarios at `T=8192`.
- All **584 upstream tests** and **235 package tests** passed on the validated
  GH200 system.
- Supports fixed and packed variable-length inputs, BF16 and FP32 state, and
  optional input/output state.
- Preserves the public `flash_kda.fwd` interface used by FlashKDA.
- Includes the benchmark commands, source revisions, environment details, and
  correctness gates needed to inspect and reproduce the result.

These are operator-level measurements, not claims about full-model speedups.
Application-level gains depend on the model, workload, shapes, and surrounding
software stack. See [`BENCHMARK_GH200.md`](BENCHMARK_GH200.md) for the full
same-host report.

## About PTX Kernel Factory

[PTX Kernel Factory](https://int21.ai) is INT21's system for generating and
improving low-level NVIDIA GPU software. Human engineers define the operation,
correctness requirements, target hardware, and success metric. The factory
coordinates multiple AI agents to generate candidates, compile them, reject
incorrect results, benchmark valid implementations, and carry useful evidence
into the next round.

This repository is part of the first public release:

| Workload | NVIDIA Hopper | NVIDIA Blackwell |
| --- | --- | --- |
| Kimi Delta Attention | **This repository** | [KDA-B200](https://github.com/Int21-AI/KDA-B200) |
| RMSNorm | [RMSNorm-H100](https://github.com/Int21-AI/RMSNorm-H100) | [RMSNorm-B200](https://github.com/Int21-AI/RMSNorm-B200) |

PTX Kernel Factory is in beta. Learn more and request early access at
[int21.ai](https://int21.ai).

## Compatibility and Implementation

The package keeps the public Python interface:

```python
import flash_kda
flash_kda.fwd(q, k, v, g, beta, scale, out, A_log, dt_bias, lower_bound,
              initial_state=None, final_state=None, cu_seqlens=None)
```

The CUDA implementation is packaged under a distinct extension name,
`flashkda_C`, so it can coexist with the original `FlashKDA` extension during
comparison runs.

See [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) for upstream attribution.

## Hopper Features Used

- TMA tensor-map loads/stores for large workspace and selected input movement.
- `mbarrier` synchronization for TMA stages.
- Tensor-core `mma.sync` BF16/FP16 instructions through inline PTX.
- `ldmatrix` shared-memory tensor loads.
- `cp.async` pipelined global-to-shared copies.
- Fast inline PTX math for approximate exp/reciprocal/rsqrt/tanh paths.

After building on the local Hopper workspace, a SASS sanity check showed the
expected Hopper instructions in `flashkda_C`: `UTMALDG`, `UTMAST`, `MMA`,
`LDSM`, `LDGSTS`, and barrier instructions.

The Python wrapper intentionally keeps policy simple: default `auto` routes
fixed and variable-length cases to the general TMA path without inspecting
sequence lengths on the host. Every public forward call allocates a workspace
and executes both preparation and recurrence. The wrapper does not use CUDA
Graph replay, prepared-workspace reuse, workspace caching, or sequence-metadata
caching. Explicit backend overrides remain available for kernel profiling.
The native extension configures CUDA function shared-memory attributes once per
process; this is launch metadata only and never stores tensor data or outputs.

## Build

```bash
cd flashkda
pip install -e .
```

Useful build/runtime knobs:

- `NVCC_THREADS=8 pip install -e .`
- `FLASHKDA_BACKEND=tma|fixed_tma|hybrid_tma|varlen_split_tma|notma` forces a profiling backend.

## Test From A Source Checkout

```bash
cd flashkda
python -m pytest tests/test_fwd_smoke.py -q
```

The smoke tests compare against the local PyTorch oracle with tolerances that
match the standalone PTX/TMA experiment.

For the broader production regression matrix:

```bash
cd flashkda
python -m pytest tests/test_fwd_matrix.py -q
```

This covers 225 fixed, batched, and variable-length cases; optional input/output
state combinations; BF16 and FP32 state; and short through 8192-token inputs.
The full matrix passes on the documented GH200 workspace.
Development test helpers are intentionally excluded from the production sdist.

## Benchmark Matrix

```bash
cd flashkda
python benchmarks/bench_matrix.py --provider both --reference-root ../FlashKDA
```

The benchmark allocates a random input pool per case and rotates through that
pool during timing. It rejects pools smaller than two entries and verifies that
every tensor field uses distinct storage across the pool. This avoids measuring
a single cache-hot tensor instance.
Rows cover fixed, balanced varlen, mixed varlen, state/no-state, and H32/H64/H96
cases. The `both` provider compares this package against the original
`FlashKDA` package when its extension is buildable/importable. With the default
warmup, each timed invocation still runs preparation and recurrence.

For a FlashKDA-style report covering the six same-host `T=8192` comparison rows:

```bash
cd flashkda
python benchmarks/bench_h20.py \
  --reference-root ../FlashKDA \
  --json benchmark_gh200.json \
  --markdown BENCHMARK_GH200.md
```

See `BENCHMARK_GH200.md` for the latest verified same-host GH200 speedups versus
FlashKDA. The report records the exact command, source revisions, GPU, PyTorch,
CUDA runtime, and correctness gates used for the comparison.

## License

MIT. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for INT21 and upstream
attribution.
