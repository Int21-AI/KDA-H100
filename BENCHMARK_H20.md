# KDA forward benchmark vs FlashKDA (Hopper / SM90a)

- Generated: 2026-06-03

- Command: `python benchmarks/bench_h20.py --reference-root ../FlashKDA --pool-size 8 --warmup 30 --iters 200 --repeats 5 --json benchmark_h20.json --markdown BENCHMARK_H20.md`

- Benchmark settings: `warmup=30`, `iters=200`, `repeats=5`

- Random input pool: `pool_size=8` with distinct tensor storage for every pooled entry
- Timed work: full forward path, including preparation, recurrence, and per-call TMA descriptor upload
- Baseline: built original `FlashKDA` extension loaded from `--reference-root` and measured on the same host

### `T=8192`, `H=96`, `D=128`

| Case | `flashkda` mean (ms) | `FlashKDA` mean (ms) | Speedup vs `FlashKDA` |
|------|---------------------:|---------------------:|----------------------:|
| Fixed | 1.1903 | 1.3988 | 1.1752× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 1.2078 | 1.3382 | 1.1080× |
| Varlen, `seq_lens`=`1024 x 8` | 0.9864 | 1.1661 | 1.1821× |

### `T=8192`, `H=64`, `D=128`

| Case | `flashkda` mean (ms) | `FlashKDA` mean (ms) | Speedup vs `FlashKDA` |
|------|---------------------:|---------------------:|----------------------:|
| Fixed | 0.7733 | 1.1933 | 1.5430× |
| Varlen, `seq_lens`=[1300, 547, 2048, 963, 271, 3063] | 0.8872 | 0.9703 | 1.0936× |
| Varlen, `seq_lens`=`1024 x 8` | 0.6548 | 0.7835 | 1.1965× |

## Summary

- Result: all six rows beat the same-host original `FlashKDA` extension.
- Weakest speedup vs `FlashKDA`: `1.0936×` on `var_mix6/H64`.
- Fairness: no CUDA Graph replay, prepared-workspace reuse, workspace cache, sequence-metadata cache, or pointer-keyed descriptor cache.
- Native one-time setup is limited to CUDA function shared-memory attributes and stores no tensor data or outputs.
