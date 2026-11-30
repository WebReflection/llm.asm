# Benchmarks against llama.cpp

Decode throughput in tok/s, Q8_0, this engine / llama.cpp. Median of 3 interleaved rounds. How the numbers were taken: [Method](#method). What limits them: [Where llama.cpp wins or ties, and other caveats](#where-llamacpp-wins-or-ties-and-other-caveats).

## Graviton, Qwen3

Measured on 2026-11-29 on `.16xlarge` instances (64 vCPU).

Qwen3-0.6B:

| Threads | Graviton2 (N1) | Graviton3 (V1) | Graviton4 (V2) | Graviton5 (V3, 2 NUMA nodes) |
|---:|---:|---:|---:|---:|
| 1 | 28.0 / 27.9 | 41.5 / 40.5 | 39.3 / 38.0 | 55.8 / 53.9 |
| 2 | 52.4 / 49.6 | 75.8 / 70.2 | 73.0 / 69.5 | 100.3 / 97.5 |
| 4 | 94.8 / 85.1 | 133.5 / 122.1 | 125.8 / 119.5 | 168.0 / 142.6 |
| 8 | 150.1 / 131.0 | 199.1 / 186.3 | 205.7 / 187.7 | 264.5 / 209.4 |
| 16 | 194.7 / 171.5 | 242.1 / 214.1 | 284.8 / 257.2 | 345.5 / 215.6 |
| 32 | 195.4 / 175.8 | 261.3 / 227.5 | 338.4 / 277.2 | 327.9 / 199.7 |
| 64 | 182.9 / 141.2 | 240.6 / 188.7 | 264.9 / 200.4 | 232.6 / 161.7 |

Qwen3-1.7B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 |
|---:|---:|---:|---:|---:|
| 1 | 10.3 / 10.1 | 15.0 / 14.8 | 14.2 / 13.9 | 19.6 / 19.9 |
| 2 | 19.3 / 18.6 | 28.1 / 28.1 | 25.8 / 25.4 | 36.7 / 32.8 |
| 4 | 36.3 / 33.4 | 51.3 / 47.6 | 49.0 / 45.9 | 58.9 / 52.4 |
| 8 | 58.4 / 54.2 | 80.1 / 69.3 | 82.4 / 78.2 | 103.2 / 82.6 |
| 16 | 80.0 / 74.2 | 97.6 / 95.5 | 121.1 / 115.8 | 150.2 / 84.9 |
| 32 | 79.4 / 75.8 | 110.8 / 106.1 | 163.5 / 147.8 | 144.4 / 83.0 |
| 64 | 78.7 / 70.5 | 117.2 / 104.6 | 144.2 / 131.9 | 136.4 / 80.6 |

Qwen3-4B:

| Threads | Graviton2 | Graviton3 | Graviton4 | Graviton5 |
|---:|---:|---:|---:|---:|
| 1 | 4.3 / 4.3 | 6.3 / 6.3 | 6.2 / 6.0 | 8.6 / 8.2 |
| 8 | 25.9 / 24.4 | 35.6 / 34.9 | 35.4 / 35.4 | 45.1 / 35.1 |
| 16 | 35.8 / 33.8 | 45.2 / 44.1 | 56.0 / 53.3 | 66.1 / 36.2 |
| 32 | 35.5 / 34.7 | 51.0 / 49.5 | 73.6 / 69.1 | 65.3 / 35.9 |
| 64 | 36.0 / 33.8 | 54.9 / 51.8 | 71.7 / 65.9 | 64.8 / 37.1 |

Summary of the 76 points above:

- This engine is ahead or level in 74. The two others are one-thread points about 1% behind (Graviton5 on 1.7B, 19.6 vs 19.9; Graviton3 on 4B, 6.26 vs 6.31).
- At one thread both engines wait on memory and are within a few percent of each other everywhere.
- Lead at the best thread count of each engine:

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---:|---:|---:|
| Graviton2 | 11% | 6% | 4% |
| Graviton3 | 15% | 10% | 6% |
| Graviton4 | 22% | 11% | 6% |
| Graviton5 | 60% | 77% | 78% |

That is 4-22% on Graviton2-4 and 60-78% on Graviton5.

- On Graviton5 most of the gap is memory placement across the two NUMA nodes: llama.cpp started under `numactl --interleave=all` reached 284 tok/s at 16 threads on Qwen3-0.6B in an earlier run the same day. The engine's own NUMA copy is described in [USAGE.md](USAGE.md#numa).

## Graviton and Apple M5, Qwen3.5-2B

Measured on 2026-11-29 with the real weights, commit fcaed45, on c6g / c7g / c8g / c9g `.16xlarge`. Fast mode with the existing kernel table (not retuned for this model) against llama.cpp (unsloth `Qwen3.5-2B-Q8_0.gguf`, `llama-bench`, median of 3). Ours / llama.cpp at 1 thread, 8 threads, and each side's best thread count:

| Machine | 1 thread | 8 threads | best (threads) |
|---|---|---|---|
| Graviton2 | 9.0 / 8.6 | 52.8 / 48.0 | 69.9 (32) / 64.1 (16) |
| Graviton3 | 13.5 / 12.7 | 74.2 / 67.3 | 107.4 (64) / 89.6 (32) |
| Graviton4 | 15.2 / 14.1 | 77.3 / 67.9 | 158.1 (32) / 130.9 (32) |
| Graviton5 | 16.9 / 16.1 | 83.6 / 65.3 | 112.2 (64) / 65.3 (8) |

This engine is ahead at all 28 points measured (7 thread counts on 4 chips). One day, one instance per type.

Apple M5 (Linux VM), Qwen3.5-2B:

| Run | 1 thread | 4 | 8 | 12 |
|---|---:|---:|---:|---:|
| this engine alone | 34 | 100 | 113 | 124 |
| interleaved with llama.cpp, this engine | 32.2 | 96.8 | 112.6 | 120.1 |
| interleaved with llama.cpp, llama.cpp | 24.9 | 66.0 | 102.0 | 94.3 |

## Apple M5, Qwen3-1.7B with Q4 weights

Measured on 2026-11-29 with the real Qwen3-1.7B weights on an Apple M5 (Linux VM of Docker Desktop), commit 9b87f36 of the Q4 branch, 64 generated tokens, median of 3. llama.cpp runs GGUF files of the same model. Decode tok/s:

| | 1 thread | 4 | 8 | 12 | peak RSS |
|---|---:|---:|---:|---:|---:|
| this engine, Q8_0 | 39.6 | 107.2 | 119.6 | 132.5 | 2508.6 MB |
| this engine, Q4_0 | 45.2 | 129.1 | 172.2 | 189.3 | 1836.6 MB |
| this engine, Q4_K | 41.4 | 115.1 | 167.5 | 177.0 | 1857.6 MB |
| llama.cpp Q8_0 | 34.4 | 83.9 | 107.5 | 118.8 | - |
| llama.cpp Q4_0 | 33.0 | 101.8 | 141.8 | 157.3 | - |
| llama.cpp Q4_K_M | 29.1 | 86.8 | 126.0 | 144.2 | - |

The text is identical across Q4 kernels and thread counts. Q4_0 runs at 1.14x the Q8_0 speed at one thread and 1.43x at 12. One machine, one day; no Graviton or x86 numbers for Q4. The run predates the merge of the Q4 and Qwen3.5 code; the Q4 kernels are the same in both.

An earlier run the same day (commit 327673a, the first `q4il` inner loop), per Q4 kernel:

| | 1 thread | 4 | 8 | 12 |
|---|---:|---:|---:|---:|
| Q8_0 | 37.8 | 105.3 | 120.6 | 131.3 |
| Q4_0, `q4il` | 40.2 | 117.3 | 166.8 | 170.2 |
| Q4_0, `q4r1` | 37.4 | 104.3 | 159.8 | 164.6 |
| Q4_K, `q4il` | 36.9 | 102.2 | 158.6 | 164.4 |
| Q4_K, `q4r1` | 28.8 | 86.3 | 138.9 | 156.3 |

Both exports are 1,133,805,760 bytes. `scripts/bench_q4.sh` (`make bench-q4-a64`) is the sweep: formats, Q4 kernels, thread counts, optional llama.cpp GGUF runs, load cost, kernel micro-benchmark.

## Other machines, Qwen3

This engine / llama.cpp:

| Machine | Model | 1 thread | 4 | 8 | 12 | 16 |
|---|---|---:|---:|---:|---:|---:|
| Apple M5 (Linux VM) | Qwen3-0.6B | 95.2 / 80.8 | 260.9 / 190.6 | 321.2 / 248.3 | 320.4 / 254.4 | |
| Apple M5 (Linux VM) | Qwen3-1.7B | 34.5 / 29.4 | 99.2 / 73.8 | 118.1 / 111.1 | 127.7 / 110.6 | |
| Apple M5 (Linux VM) | Qwen3-4B | 12.4 / 11.1 | 31.5 / 26.6 | 39.3 / 38.8 | 43.6 / 39.4 | |
| x86 c7a.4xlarge, EPYC 9R14 (x86 engine) | Qwen3-0.6B | 40.6 / 32.1 | 111.4 / 86.4 | 113.0 / 104.0 | | 103.4 / 104.3 |
| x86 c7a.4xlarge | Qwen3-1.7B | 14.2 / 11.4 | 37.8 / 34.7 | 39.4 / 39.7 | | 38.9 / 40.4 |
| x86 c7a.4xlarge | Qwen3-4B | 5.6 / 4.7 | 16.2 / 15.3 | 17.6 / 17.5 | | 17.6 / 17.7 |

Resident memory during these runs is in [MODELS.md](MODELS.md#memory).

## Method

- Date: 2026-11-29. Both engines built on the machine they ran on, the same day.
- This engine: `asm-llm -m qwen3-<size>-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 64 -t N`. Greedy, fast mode. Decode tok/s from the engine's statistics line; the engine reports 25 prompt tokens.
- Kernels on the Gravitons: every kernel was run with `--kernel` in each round and the kernel table was set from those runs afterwards. The tables show the kernel that the shipped table selects for that CPU and thread count; the automatic choice was then run separately (see [VERIFICATION.md](VERIFICATION.md#qwen3-17b-and-4b-real-weights)).
- Kernel on the M5: forced to `il16sdot`, which the table selects for Apple.
- llama.cpp: built from master with `-DGGML_NATIVE=ON -DGGML_OPENMP=OFF` and the GCC of Amazon Linux 2023, run as `llama-bench -m Qwen3-<size>-Q8_0.gguf -ngl 0 -p 0 -n 64 -r 1 -t N`.
- The two engines alternate within each round; the tables show the median of 3 rounds.
- AWS: c6g, c7g, c8g and c9g `.16xlarge` (64 vCPU), us-west-2, Amazon Linux 2023, threads not pinned, nothing else running. x86: c7a.4xlarge (AMD EPYC 9R14, 16 vCPU).
- Apple M5: a MacBook running a Linux arm64 VM (Docker Desktop, 18 CPUs visible, container limited to 12), 3 rounds. llama.cpp built with `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm`.

`make bench-a64` runs the same kind of interleaved sweep (see `scripts/bench_compare.sh`). Its default prompt differs from the one above; set `PROMPT=...` in the environment and `BENCH_ROUNDS=3` to match.

## Where llama.cpp wins or ties, and other caveats

- Two one-thread points on Graviton, about 1% (above). One-thread results differ by a few percent between instances of the same type, so treat one thread as a tie.
- x86 from 8 threads up is a tie on all three models (the x86 engine is upstream's, with a worker mode added).
- The M5 numbers come from a Linux VM on a laptop with other work running. Treat them as indicative. Qwen3-4B there swung by up to 2x between rounds; its row is the median of 3.
- The x86 rows were measured before the ARM interleaved copy got its scales inline; the x86 engine was not changed by it.
- llama.cpp was built without OpenMP. It also degrades badly when given more threads than cores (0.13 tok/s with 12 threads on 8 cores); that case is not in the tables.
- llama.cpp built without SVE, and without SVE and i8mm, is as fast as its native build.
- Single day, one instance per type. Repeatability across days and across instances of the same type is not tested.

One-thread speed on ARM rests on the layout of the interleaved weight copy: it stores each block's scales right after its weights, so the kernel reads one memory stream. The layout and its measurements are in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Interleaved repack".
