# KDA forward benchmark vs FlashKDA (GH200 / SM90a)

- Generated: 2026-06-08
- Command: `python benchmarks/bench_h20.py --reference-root ../FlashKDA --pool-size 8 --warmup 30 --iters 200 --repeats 5 --json benchmark_gh200.json --markdown BENCHMARK_GH200.md`
- GPU: `NVIDIA GH200 480GB` (compute capability `9.0`; 94.5 GiB)
- Software: PyTorch `2.12.0+cu132`, CUDA runtime `13.2`
- Sources: `flashkda` `038b2a4+dirty`, FlashKDA `d2ff19a`
- Benchmark settings: `warmup=30`, `iters=200`, `repeats=5`
- Random input pool: `pool_size=8` with distinct tensor storage for every pooled entry
- Timed work: full forward path, including per-call sequence-metadata preparation, kernel preparation, recurrence, and TMA descriptor upload
- Baseline: built original `FlashKDA` extension loaded from `--reference-root` and measured on the same host

### `T=8192`, `H=96`, `D=128`

| Case | `flashkda` mean (ms) | `FlashKDA` mean (ms) | Speedup vs `FlashKDA` |
|------|---------------------:|---------------------:|----------------------:|
| Fixed | 1.1386 | 1.4072 | 1.2359× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 0.9490 | 1.3420 | 1.4142× |
| Varlen, `seq_lens`=`1024 x 8` | 0.9073 | 1.1670 | 1.2862× |

### `T=8192`, `H=64`, `D=128`

| Case | `flashkda` mean (ms) | `FlashKDA` mean (ms) | Speedup vs `FlashKDA` |
|------|---------------------:|---------------------:|----------------------:|
| Fixed | 0.7518 | 1.1984 | 1.5941× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 0.7093 | 0.9716 | 1.3698× |
| Varlen, `seq_lens`=`1024 x 8` | 0.6232 | 0.7836 | 1.2573× |

## Summary

- Result: all six rows beat the same-host original `FlashKDA` extension.
- Weakest speedup vs `FlashKDA`: `1.2359×` on `fixed8192/H96`.
- Correctness gate: all `584` FlashKDA tests (`580` full-matrix and `4` FLA integration tests) and all `235` target tests (`225` matrix and `10` smoke tests) passed on this host.
- Fairness: no CUDA Graph replay, prepared-workspace reuse, workspace cache, sequence-metadata cache, or pointer-keyed descriptor cache.
- Native one-time setup is limited to CUDA function shared-memory attributes and stores no tensor data or outputs.
