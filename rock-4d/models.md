# Weights for the ROCK 4D

The CPU engine reads the project's `.asmbin` files; the NPU runtime
(charsiu) reads GGUF. Both can be made from the same BF16 checkpoint.

## 1. Download Qwen3-0.6B (BF16, for `.asmbin`)

```bash
mkdir -p models/qwen3-0.6b-bf16
hf download Qwen/Qwen3-0.6B \
  config.json model.safetensors tokenizer.json \
  --local-dir models/qwen3-0.6b-bf16
```

(`huggingface-cli download` is the old spelling.) The checkpoint is about
1.4 GiB. `scripts/export_weights.py` uses NumPy only; no PyTorch is needed.

## 2. Export `.asmbin`

From the repository root:

```bash
# Fastest on this board: Q4_0 projections + Q4_0 LM head.
python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q4_0-embed.asmbin \
  --quant q4_0 --embed-quant q4_0

# Q4_0 projections, Q8_0 LM head (slightly better quality).
python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q4_0.asmbin \
  --quant q4_0

# Q4_K projections, Q8_0 LM head.
python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q4_k.asmbin \
  --quant q4_k

# Q8_0 reference (exact mode; also the Pi 5 benchmark format).
python3 scripts/export_weights.py \
  --model-dir models/qwen3-0.6b-bf16 \
  --out models/qwen3-0.6b-q8_0.asmbin \
  --scale-dtype fp16
```

Expected sizes and validation:

| File | Bytes | Notes |
|---|---:|---|
| `qwen3-0.6b-q4_0-embed.asmbin` | 345,477,312 | `.asmbin v4`, Q4 layers + Q4 LM head |
| `qwen3-0.6b-q4_0.asmbin` | 423,268,544 | `.asmbin v4`, Q4 layers + Q8 LM head |
| `qwen3-0.6b-q4_k.asmbin` | 423,268,544 | `.asmbin v4`, Q4_K layers + Q8 LM head |
| `qwen3-0.6b-q8_0.asmbin` | 643,469,504 | `.asmbin v2`; MD5 `f5f3f75a2f151dec058b4df0c985e8ea` |

The Q8 MD5 matches the benchmark asset in upstream issue #76, so the
exporter and the file layout are unchanged.

The exporter refuses Qwen3-8B and larger (untied LM head). Qwen3-1.7B and
Qwen3-4B work with the same commands (they need more RAM/disk).

## 3. Qwen3-0.6B GGUF (for the NPU)

```bash
mkdir -p ~/.charsiu/models
curl -L -o ~/.charsiu/models/Qwen3-0.6B-Q4_0.gguf \
  https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf
```

410 MiB. `rock-4d/setup/setup-charsiu-config.sh` writes the matching
256-wide group config. Use `-p` raw completion with Qwen3 at int4; its chat
template repeats tokens at this quantisation.

## 4. Llama-3.2-1B GGUF (for coherent NPU chat)

```bash
curl -L -o ~/.charsiu/models/Llama-3.2-1B-Instruct-Q4_0.gguf \
  https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_0.gguf
```

738 MiB. The default charsiu config runs this file and is the recommended
NPU chat model on this board (~20.1 tok/s, coherent).
