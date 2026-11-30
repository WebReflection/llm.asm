# Testing

The tests compare the engines with each other: ARM exact mode against the x86 engine byte for byte, and ARM fast mode against exact mode. Comparisons against Python and PyTorch references are upstream's and are documented upstream.

Needed: `python3` and `numpy`; Go for the front-end tests; on x86-64, `aarch64-linux-gnu-` binutils and `qemu-aarch64` for the A64 targets (see [USAGE.md](USAGE.md#requirements)).

What has been run on which hardware: [VERIFICATION.md](VERIFICATION.md).

## A64 targets

Run as `make <target>`. On x86-64 they run the A64 binaries under `qemu-aarch64` and record the x86 references first.

| Target | Covers |
|---|---|
| `test-kernels-a64` | exact mode kernels, byte comparison with the x86 engine |
| `test-e2e-a64` | exact mode, whole binary, byte comparison with the x86 engine |
| `test-fast-a64` | fast kernels against the exact one |
| `test-rt-a64` | every selectable kernel and the startup table |
| `test-numa-a64` | the NUMA copy |
| `test-rss-a64` | released file pages after a weight copy |
| `test-cpus-a64` | the usable-CPU rule and quota parsing |
| `test-tune-a64` | the tunable build's configurations (see [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Tunable build") |
| `test-repack-e2e-a64` | the interleaved repack on the e2e matrix (see [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Interleaved repack") |
| `test-tp-stress-a64-all` | the thread pool |
| `test-worker-a64` | the worker protocol |
| `test-server` | the HTTP front end with the A64 engine |
| `check-a64-clang` | every A64 source assembles with clang |
| `test-bigfile` | a model file larger than 4 GiB (sparse) on the x86 engine, exact mode and every fast kernel |
| `test-export` | the exporter on fabricated single-file and sharded checkpoints, byte-identical to upstream's exporter (Qwen3 and Qwen3.5) |

## Bare-metal image

Needs `qemu-system-aarch64`, AArch64 UEFI firmware (`qemu-efi-aarch64`), `mtools`, `dosfstools` and `gdisk`; Go for the HTTP comparison. Each test boots the image under QEMU (emulation: behaviour, not speed). See [BAREMETAL.md](BAREMETAL.md).

| Target | Covers |
|---|---|
| `test-baremetal-console-a64` | console output of the image against the Linux binary's stdout, exact and fast builds, 1 and 4 cores, GICv2 / GICv3 / EL2; the 16550 console on a `pci-serial` card |
| `test-baremetal-server-a64` | the image's HTTP API against `server/` driving the Linux binary, request by request; then the HTTP server alone (large and split bodies, parallel clients, a client that goes away, bearer token, boot figures) |
| `test-baremetal-models-a64` | Q4_K, Q4_0 and Qwen3.5 models on the image: console output, and the HTTP comparison on the Qwen3.5 model |
| `test-baremetal-echo-a64` | the model-free engine: platform, HTTP and the parallel-for pool without a model; answers larger than the TCP send buffer |
| `test-baremetal-power-a64` | stop and reboot requests: QEMU's power button (QMP `system_powerdown`) on the ACPI event register and on a PL061 event pin, EL1 / EL2, GICv2 / GICv3, idle, at the console prompt, in the middle of an answer (cut after `stop_ms`) and with a stalled client; the sleep button; the power-off, reboot, power and event routes; the `power=` and `sleep_button=` settings; runs `test-power-scan-a64` first |
| `test-power-scan-a64` | the scan of the ACPI tables for the stop signal source, as a Linux program, on tables built by the test (QEMU's layouts, a Google Cloud C4A's, an AWS Graviton's two-button layout and variations); `power_test.py --table FILE` scans a real DSDT |
| `test-baremetal-big-q4k-a64` | the Qwen3-0.6B shape with Q4_K projections (424 MB) on the image |
| `test-baremetal-big-a64` | a synthetic model of Qwen3-0.6B's shape and size (644 MB) on the image |
| `test-hyperv-a64` | the Hyper-V code (VMBus, netvsc, shutdown channel, the Hyper-V source of `power.s`) linked against a hypercall entry that forwards to a model of the host (`aarch64/baremetal/tests/hv_mock.s`, `hv_test.py`): synthetic registers, channel messages, GPADLs, both ring buffers over several wraps, NVSP and RNDIS, back pressure, malformed input, stop and restart requests, in 6 host variants; runs under `qemu-aarch64` or natively, needs no Hyper-V |
| `test-ena-a64` | the ENA driver linked against a device model (`aarch64/baremetal/tests/ena_mock.s`): admin commands, descriptors and rings checked against the reference layouts; runs under `qemu-aarch64` or natively |
| `test-gvnic-a64` | the gVNIC driver linked against a device model (`aarch64/baremetal/tests/gvnic_mock.s`): PCI probe and MSI-X, admin commands, descriptors and rings in all four queue formats checked against the reference layouts; a format that does not start, a reset by the host, bad completions and frames; runs under `qemu-aarch64` or natively |
| `test-baremetal-a64` | all of the above except the two models of Qwen3-0.6B's size |

## Q4 targets

Synthetic Qwen3 models with Q4_0 and Q4_K tensors; the x86 reference is the default `build/asm-llm`. The Q4 kernel vectors and Q4 models are also part of `test-kernels-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-worker-a64` and `test-export`.

| Target | Covers |
|---|---|
| `test-q4-kernels-a64` | the fast Q4 kernels against each other, the exact kernels and the error bound |
| `test-q4-e2e-a64` | `--q4-kernel` end to end, with and without the NUMA copy |
| `test-q4-rss-a64` | released file pages after a Q4 weight copy |
| `test-q4-a64` | runs the three above |
| `test-q4-plant-a64` | planted Q4 kernel bugs are caught by the suites that should catch them |
| `test-v3-cross` | the two version 3 layouts: each x86 build refuses the other layout by name, the ARM binary runs both, files that mix the layouts give one error line on every engine |

## Qwen3.5 targets

These use `.asmbin` v3 synthetic models; the x86 reference is `build/asm-llm-qwen35`.

| Target | Covers |
|---|---|
| `test-q35-e2e-a64` | exact mode, byte comparison |
| `test-q35-fast-a64` | fast mode against the recordings |
| `test-q35-rt-a64` | every kernel, with and without the NUMA copy |
| `test-q35-ref` | the engines against the numpy reference |
| `test-q35-worker-a64` | the worker protocol on a v3 model |
| `test-q35-server` | the HTTP front end on a v3 model |
| `test-q35-a64` | runs the first five |

## x86 targets

| Target | Covers |
|---|---|
| `make test-math` and `python3 scripts/test_math.py build/test_math` | math kernels |
| `make test-q4` | Q4 kernels against NumPy |
| `make test-threads-x86` | automatic thread count with the quota cap |
| `make test-worker-x86` | worker protocol with the x86 engine |
| `make test-server-x86` | front end with the x86 engine |
| `make test-q35-worker-x86` | worker protocol with the Qwen3.5 build and a v3 model |
| `make test-q35-server-x86` | front end with the Qwen3.5 build and a v3 model |

## Under emulation on x86-64

The explicit A64 targets use `aarch64-linux-gnu-` binutils (`A64_PREFIX`) and run the binaries under `qemu-aarch64 -cpu max` (`A64_RUN`). Each test target records the x86 references it needs before comparing.

`test-rss-a64` and `test-q4-rss-a64` compare resident memory with and without the release of the model file's pages. On the development host they fail after `make golden-pack` has read the model files, and pass again once the models are rewritten:

```bash
python3 aarch64/tests/gen_synth_model.py --out build/golden-rss --shapes rss --fp16-only
```

## Natively on an aarch64 host

The references can only be recorded on x86-64, so record them there and copy the tarball over:

```bash
make golden-pack                                          # x86-64: -> build/golden-a64.tar.gz
make test-a64-native GOLDEN=/path/to/golden-a64.tar.gz    # aarch64: every a64 suite, one PASS/FAIL/SKIP line each
```

`test-a64-native` unpacks the tarball into `build/golden-native/`, records nothing, and exits non-zero if any suite fails. Logs are in `build/native-logs/`. `NATIVE_SUITES="e2e rt"` runs a subset.

Suites it runs:

| Suite | Condition |
|---|---|
| `test-kernels-a64`, `test-cpus-a64`, `test-e2e-a64`, `test-fast-a64`, `test-rt-a64`, `test-numa-a64`, `test-tune-a64`, `test-repack-e2e-a64`, `test-tp-stress-a64-all`, `test-worker-a64`, `test-rss-a64`, `test-bigfile` | always |
| `test-q4-a64` (suite name `q4`) | fails with a tarball that has no Q4 models |
| `test-server` | if Go is installed |
| `test-export` | in a git checkout only |
| `test-q35-e2e-a64`, `test-q35-fast-a64`, `test-q35-rt-a64`, `test-q35-worker-a64`, `test-q35-server` (suite names `q35-e2e` ... `q35-server`) | skipped with a tarball made before they existed |
| `test-q35-ref` | if numpy is installed |
| `test-v3-cross` (suite name `v3-cross`) | skipped with a tarball that lacks the Qwen3.5 or Q4 models |

Checks that need qemu (the `-strace` trace of `set_mempolicy`, a `-cpu neoverse-n1` runner without i8mm) print `SKIP`. On a CPU without i8mm the `il8mmla` kernel and the smmla tunables are left out.

## Real weights

`scripts/verify_real_model.sh` is the procedure for the real Qwen3 weights: prompts, hashes to compare between machines, optional comparison with llama.cpp.

```bash
scripts/verify_real_model.sh -e build/a64/exact/asm-llm -m models/qwen3-1.7b-q8_0.asmbin   # hashes to compare with x86
```

`scripts/verify_qwen35_real.sh` is the procedure for the real Qwen3.5-2B weights:

```bash
hf download Qwen/Qwen3.5-2B --include "*.json" "*.safetensors" --local-dir models/qwen3.5-2b-bf16
make inference-a64-exact inference-a64
scripts/verify_qwen35_real.sh -e build/a64/exact/asm-llm -d models/qwen3.5-2b-bf16 -m models/qwen35-2b-q8_0-v3.asmbin
scripts/verify_qwen35_real.sh -e build/a64/asm-llm -m models/qwen35-2b-q8_0-v3.asmbin    # fast mode
```

It exports the model, checks the prompt token ids, the generated ids and the first-token logits against `scripts/qwen35/golden_2b.json` (a Hugging Face float32 run recorded by the upstream author), and prints the hashes that must be equal between machines: exact mode on ARM and `build/asm-llm-qwen35` on x86; all fast kernels with each other.

## Benchmarks

`make bench-a64` runs an interleaved sweep against llama.cpp: [BENCHMARKS.md](BENCHMARKS.md#method). `make bench-q4-a64` (`scripts/bench_q4.sh`) runs the Q8_0 / Q4_0 / Q4_K sweep: [BENCHMARKS.md](BENCHMARKS.md#apple-m5-qwen3-17b-with-q4-weights).
