#!/usr/bin/env python3
"""
big_model.py -- a synthetic .asmbin with the shape of Qwen3-0.6B (dim 1024,
hidden 3072, 28 layers, 16 heads / 8 KV heads of 128, tied embeddings, fp16
scales): about 600 MB of random weights. For checking that the bare-metal
image copes with a model of the real size (FAT32 image, UEFI read, memory)
when the real weights are not at hand. Uses aarch64/tests/gen_synth_model.py.

Usage: big_model.py OUT.asmbin [q4k]
  q4k   the same shape as a .asmbin v3 with Q4_K projections and a Q8_0
        embedding (what the exporter writes for --quant q4_k): 424 MB
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests"))
import gen_synth_model as g

g.ALL_SHAPES["q06"] = dict(dim=1024, hidden=3072, layers=28, heads=16, kv_heads=8, head_dim=128,
                           max_seq=2048, eos_boost=1.0)
out = sys.argv[1]
seed = 20261128
tok_blob, _ = g.build_tokenizer(np.random.default_rng(seed))
if sys.argv[2:] == ["q4k"]:
    g.Q4_MODELS["q06-q4k"] = ("q06", 2, 0x7F, False)
    info = g.write_q4_model(out, "q06-q4k", tok_blob, seed)
else:
    info = g.write_model(out, "q06", True, tok_blob, seed)
print("wrote %s (%d bytes)" % (out, info["bytes"]))
