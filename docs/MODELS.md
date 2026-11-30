# Models and weight files

The engines read `.asmbin` files written by `scripts/export_weights.py`. Every dimension comes from the file header.

## Qwen3

Qwen3 dense text models with tied embeddings. All share the vocabulary (151,936), head_dim 128, RMSNorm eps 1e-6, RoPE theta 1e6 and SiLU.

| Model | Shape (dim / hidden / layers / heads / KV heads) | `.asmbin` v2 (default) | v1 (`--scale-dtype fp32`) | Status |
|---|---|---:|---:|---|
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | 1024 / 3072 / 28 / 16 / 8 | 643,469,504 B | 680,718,528 B | verified on hardware (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | 2048 / 6144 / 28 / 16 / 8 | 1,838,448,832 B | 1,945,977,024 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | 2560 / 9728 / 36 / 32 / 8 | 4,284,422,336 B | 4,535,814,336 B | verified on hardware with the real weights (Graviton2-5, Apple M5, EPYC) |
| Qwen3-8B and larger | untied LM head | - | - | not supported: the exporter and the engines refuse them |

What "verified" covers is listed in [VERIFICATION.md](VERIFICATION.md).

## Qwen3.5

| Model | Shape | `.asmbin` v3 | Status |
|---|---|---:|---|
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | dim 2048, hidden 6144, 24 layers: 6 x (3 Gated DeltaNet + 1 gated attention), vocabulary 248,320 | 2,015,746,176 B | real weights run on Graviton2-5 and an Apple M5 (ARM engine) and on an EPYC (x86 build): golden token ids of the Hugging Face reference reproduced, same output on all machines. Test suites: synthetic models only |
| Qwen3.5-4B | - | - | not examined |

The Qwen3.5-2B export has sha256 `9cc4697b605aa5dcea5bb2a9cf1be22eee13eccfc12f87c00d897589e8b44e94`.

Qwen3.5 is a different architecture from Qwen3:

- Most layers are Gated DeltaNet: linear attention with a short causal convolution and a recurrent state per head.
- Every fourth layer is full attention with a sigmoid output gate and RoPE on a quarter of each head.
- The special tokens have other ids.

The format, the exporter support and the x86 implementation are an upstream pull request by tcsenpai, included here; upstream builds that x86 code only for its bare-metal OS. This repository adds:

- the same x86 code as a Linux binary, as the reference: `make inference MODEL_ARCH=qwen35` -> `build/asm-llm-qwen35`. It reads v3 only; the default `build/asm-llm` is unchanged, byte for byte;
- v3 in the ARM engine: one binary for v1, v2 and v3. Exact mode is byte-identical with `build/asm-llm-qwen35`. Fast mode uses the same five int8 kernels, the interleaved copy and the run-time kernel selection for every Q8_0 matrix of the new layers, and all kernels give the same bytes, with the NUMA copy on and off;
- the exporter's v3 writer with shards, streaming and refusals; load-time checks for v3 files in both Linux engines; worker mode and the HTTP front end for v3 models (the engine reports the model's template token ids);
- tests on synthetic Qwen3.5-shaped models, and a numpy reference of the model that reads the `.asmbin` file.

Implementation notes: [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Qwen3.5 (`.asmbin` v3)".

## Format versions

| Version | Written with | Models | Layout |
|---|---|---|---|
| v1 | `--scale-dtype fp32` | Qwen3 | fp32 block scales |
| v2 | `--scale-dtype fp16` (the default) | Qwen3 | fp16 block scales |
| v3 | a Qwen3.5 checkpoint | Qwen3.5 | a 256-byte header and a per-layer descriptor table, see [scripts/ASMBIN_V3.md](../scripts/ASMBIN_V3.md) |

The ARM binary reads v1, v2 and v3. On x86, `build/asm-llm-qwen35` reads v3 only.

The header stores section offsets, the layer stride and the file size as 64-bit values, so files over 4 GiB need no format change. The Qwen3-4B v2 file is 10.5 MB under 2^32 bytes, its v1 file 240 MB over.

## Export

Qwen3-0.6B, from a single-file checkpoint:

```bash
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
```

Qwen3-1.7B and Qwen3-4B, from sharded checkpoints. The directory holds `config.json`, `tokenizer.json` and `model-0000N-of-0000M.safetensors`; `model.safetensors.index.json` is used when present:

```bash
hf download Qwen/Qwen3-1.7B --include "*.json" "*.safetensors" --local-dir models/qwen3-1.7b-bf16
python3 scripts/export_weights.py --model-dir models/qwen3-1.7b-bf16 --out models/qwen3-1.7b-q8_0.asmbin
python3 scripts/export_weights.py --model-dir models/qwen3-4b-bf16 --out models/qwen3-4b-q8_0.asmbin
./build/a64/asm-llm -m models/qwen3-4b-q8_0.asmbin -p "Hello" -n 64
```

Qwen3.5-2B: `scripts/verify_qwen35_real.sh`, given the checkpoint directory with `-d`, exports the model and checks it. Commands: [TESTING.md](TESTING.md#real-weights).

The prebuilt images carry exported weights: `qwen3-0.6b`, `qwen3-1.7b` (1.8 GB of weights) or `qwen3-4b` (4.3 GB) in the tag. See [docker/README.md](../docker/README.md).

## Exporter

`scripts/export_weights.py` is upstream's exporter, extended:

- It reads sharded checkpoints (`model-0000N-of-0000M.safetensors`, with or without the index file).
- It quantizes a block of rows at a time: peak RSS 148 MB on a full-size random-weight 4B checkpoint. Qwen's real tokenizer adds some tens of MB.
- It needs the output's size in free disk.
- It refuses models the format cannot hold, such as the untied LM head of Qwen3-8B and larger.
- Its output for Qwen3-0.6B is byte-identical to upstream's exporter (`make test-export`).
- It writes `.asmbin` v3 for Qwen3.5, with the same shard and streaming support.

## Limits checked at load

Both engines check a model when it loads. A file the engine cannot run, or one shorter than its header says, gives one `error:` line and exit status 2. The check and its text are the same on both engines.

Qwen3 files (v1, v2):

- tied embeddings and the QK-norm flag present;
- `dim` and `hidden_dim` multiples of 32; head_dim a multiple of 32;
- `n_heads` a multiple of `n_kv_heads`;
- no matrix row longer than 16,384 values (`dim`, `hidden_dim`, `n_heads * head_dim`);
- at most 255 layers;
- a vocabulary that holds the Qwen3 special tokens;
- every tensor inside the file.

Qwen3.5 files (v3):

- the Gated DeltaNet kernels handle a head dim of 128, at most 32 heads, equal key and value head counts and a conv kernel of 4;
- rotary dims a multiple of 16;
- token ids and the sampling limit inside the vocabulary;
- every tensor of the layer table inside the file.

The messages are listed in [aarch64/DESIGN.md](../aarch64/DESIGN.md), "Model shapes and the larger Qwen3 models".

Tokenizer: there is no regex pre-tokenizer, for Qwen3 and Qwen3.5 alike (as upstream). Prompts where it matters, such as code and indentation, can tokenize differently from Hugging Face.

## Memory

The weights are mapped from the file and every page is read for each token, so the resident size is about the file size, plus the KV cache as the context fills, plus a few MB. The ARM fast build adds the embedding once more when it copies the weights (kernels `il16sdot` / `il8mmla`, or the NUMA copy, see [USAGE.md](USAGE.md#kernel-selection)).

| | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---:|---:|---:|
| KV cache per position | 224 KiB | 224 KiB | 288 KiB |
| KV cache at the default `-c 2048` | 448 MiB | 448 MiB | 576 MiB |
| Embedding copy (ARM fast build, when weights are copied) | 165 MB | 331 MB | 413 MB |
| Estimate, full context of 2048 | 1.1 GB | 2.3 GB | 4.9 GB |
| Estimate, full context, with the copy | 1.3 GB | 2.6 GB | 5.3 GB |
| Measured on Graviton, short prompt | 0.63 GB (631 MB) | 1.8 GB | 4.2 GB |
| Measured on Graviton, short prompt, kernel that copies the weights | 0.85 GB (849 MB) | 2.2 GB | 4.7 GB |

Qwen3.5-2B, peak RSS with a short prompt on Graviton2: 2.0 GB with `r1legacy`, 2.6 GB with a kernel that copies the weights.

Container memory settings: [docker/README.md](../docker/README.md#memory).
