# The Kev head file (`MODEL.asmbin.kev`)

`scripts/export_weights.py --kev DIR` writes two files for a Kev decision model
(github.com/jaredpalmer/kev): the `.asmbin` v3 model with Kev's LoRA merged into
the weights, and next to it `OUT.kev`, the pointer head. The `.asmbin` format is
unchanged: the file is an ordinary Qwen3.5 model for every engine, and its header
bytes 216..255 stay reserved. The head is read by the server only
(`server -kev-head FILE`, `server/systemone.go`); the engines never see it.

All integers and floats are little endian.

## Header (256 bytes)

| off | type | field | Kev-0.8B |
|---|---|---|---|
| 0 | char[8] | magic | `KEVHEAD1` |
| 8 | u32 | version | 1 |
| 12 | u32 | dim: length of a hidden vector | 1024 |
| 16 | u32 | head_dim: rows of each matrix | 256 |
| 20 | u32 | most options a question may have | 255 |
| 24 | u32 | id of the state delimiter `<\|fim_prefix\|>` | 248060 |
| 28 | u32 | id of the question delimiter `<\|fim_middle\|>` | 248061 |
| 32 | u32 | id of the option opener `<\|box_start\|>` | 248049 |
| 36 | u32 | id of the option closer `<\|box_end\|>` | 248050 |
| 40 | u32 | id of the decide token `<\|fim_suffix\|>` | 248062 |
| 44 | u32 | reserved, 0 | |
| 48 | f64 | temperature (head.pt `temperature`) | 2.3510958125672174 |
| 56 | f64 | scale = 1 / sqrt(head_dim) | 0.0625 |
| 64 | char[64] | base model name, NUL padded (head.pt `base`) | `Qwen/Qwen3.5-0.8B-Base` |
| 128 | char[48] | base revision, NUL padded (head.pt `base_revision`) | `dc7cdfe2...4e68` |
| 176 | u8[32] | SHA-256 of `adapter_model.safetensors` | `9b908623...885a` |
| 208 | u8[32] | SHA-256 of `head.pt` | `f400bd12...20b6` |
| 240 | u64 | size in bytes of the `.asmbin` file it belongs to | 813844608 |
| 248..255 | | reserved, 0 | |

## Data (from byte 256)

| tensor | type | head.pt name |
|---|---|---|
| Q | f32 [head_dim][dim], row-major | `q.weight` |
| bq | f32 [head_dim] | `q.bias` |
| K | f32 [head_dim][dim], row-major | `k.weight` |
| bk | f32 [head_dim] | `k.bias` |

File size = 256 + 8 * head_dim * dim + 8 * head_dim (Kev-0.8B: 2,099,456 bytes).

## Use

For one question, with `h[t]` the final-norm hidden vector at token `t` of the
row `state + question`:

    logit_j = (K h[closer of option j] + bk) . (Q h[decide token] + bq) * scale
    p       = softmax(logit / temperature)

The server refuses a head file whose size does not fit its header, whose
temperature or scale is not a positive finite number, that holds a value that
is not finite, or whose `dim` and model size differ from the `.asmbin` it is
started with.

## What the exporter takes from a Kev checkpoint

- `adapter_config.json`, `adapter_model.safetensors`: a plain LoRA (no DoRA,
  rsLoRA, biases, saved modules, trained token rows or per-module ranks; any of
  these is refused). Every matrix pair `base_model.model.<path>.lora_A.weight` /
  `.lora_B.weight` is added to `model.language_model.<path>.weight` as
  `W + (B @ A) * alpha / r` in float32 before the weight is quantized, including
  the float32 `in_proj_a` / `in_proj_b` of the DeltaNet layers. An adapter matrix
  that the export did not use is an error.
- `head.pt`: read by `scripts/kev/kevfiles.py`, which never unpickles (its
  docstring lists the pickle opcodes and the three names it accepts). Checkpoints
  with `special_embeddings` or `option_isolation` are refused.
- The delimiter ids come from `tokenizer.json` of the base model.
