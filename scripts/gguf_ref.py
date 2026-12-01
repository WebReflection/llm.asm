#!/usr/bin/env python3
"""gguf_ref.py -- the engine on a GGUF file against a numpy forward pass.

  gguf_ref.py --gguf MODEL.gguf --bin build/a64/fast/asm-llm [--run "qemu-aarch64 -cpu max"]
              [-p TEXT | --tokens 1,2,3] [--threads N] [--tol 0.02] [-- ENGINE ARGS]

A file whose tensor types change from layer to layer (a Q4_K_M file) has no
.asmbin form to compare with, so this is its check: the weights are taken
from the file the way the loader takes them (scripts/gguf_to_asmbin.py:
Q8_0 and Q4_K as they are, the other types by the loader's conversion to Q8_0),
turned into float32, and run through the reference forward pass of
eval_quant.py. The engine's logits for the same token ids (--dump-all-logits)
must agree: the largest difference of any logit, relative to the spread of
that position's logits, at most --tol, and the same most likely token at
every position where the reference's lead over its second choice is larger
than the differences found. Prints both, and the KL divergence.

The engine's Q8_0 kernels round the input vector of every matmul to 127
steps per block of 32 values; the reference computes with the float values
unless --act-quant is given, which makes it round the same way. Without it
single positions of a random-weight model can differ by a few percent of
the spread; with it what is left is float summation order, the engine's
own exp and a rounding that falls the other way here and there (the two
generated test files: 3e-5 and 2e-3 of the spread; the test uses --tol 5e-3;
a real Qwen3-1.7B Q4_K_M file: 1.4e-2 with it as without).

With --also-file the same forward pass runs on the file's own values of the
converted tensors (not requantized) as well, and the report says how far
the conversion moves the logits.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_quant  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402

NAMES = {"input_layernorm": "attn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
         "self_attn.v_proj": "attn_v", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
         "self_attn.o_proj": "attn_output", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
         "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}


class GgufRef(eval_quant.Bf16Ref):
    """Bf16Ref on the weights the engine computes with for a GGUF file (file_values: the file's own values of converted tensors)."""

    def __init__(self, path, file_values=False):
        self.g = ga.GGUF(path)
        kv = self.g.kv
        self.fq, self.stats, self.file_values = None, None, file_values
        self.cfg = {"hidden_size": kv["qwen3.embedding_length"], "num_attention_heads": kv["qwen3.attention.head_count"],
                    "num_key_value_heads": kv["qwen3.attention.head_count_kv"],
                    "head_dim": kv["qwen3.attention.key_length"],
                    "rms_norm_eps": kv["qwen3.attention.layer_norm_rms_epsilon"],
                    "rope_theta": kv["qwen3.rope.freq_base"], "num_hidden_layers": kv["qwen3.block_count"]}
        self.emb_rows = len(kv["tokenizer.ggml.tokens"])

    def matrix(self, name, r0=0, r1=None):
        dims, t, off = self.g.tensors[name]
        K, M = dims
        r1 = M if r1 is None else r1
        out = np.empty((r1 - r0, K), dtype=np.float32)
        step = max(1, (1 << 22) // K)
        for r in range(r0, r1, step):
            e = min(r1, r + step)
            if self.file_values and t not in (ga.T_Q8_0, ga.T_Q4_K):
                out[r - r0:e - r0] = ga.file_weights(self.g, name, M, K, r, e)
            else:
                rows, wt = ga.rows_for(self.g, name, M, K, r, e)
                out[r - r0:e - r0] = ga.dequant(rows, wt, K)
        return out

    def t(self, name):
        if name == "model.norm.weight":
            gn = "output_norm.weight"
        else:
            _, _, l, rest = name.split(".", 3)
            gn = "blk.%s.%s.weight" % (l, NAMES[rest[:-len(".weight")]])
        dims, t, off = self.g.tensors[gn]
        if len(dims) == 1:
            return np.frombuffer(ga.f32_vec(self.g, gn, dims[0]), dtype="<f4")
        return self.matrix(gn)

    def emb(self, r0, r1):
        return self.matrix("token_embd.weight", r0, min(r1, self.emb_rows))


def compare(ref, got):
    """-> (largest |difference| / spread of that position, top-1 agreement, positions, mean KL(ref || got))."""
    spread = ref.max(axis=1) - ref.min(axis=1)
    rel = float((np.abs(ref - got).max(axis=1) / spread).max())
    lr, lg = eval_quant.log_softmax(ref), eval_quant.log_softmax(got)
    kl = float((np.exp(lr) * (lr - lg)).sum() / len(ref))
    return rel, int((ref.argmax(1) == got.argmax(1)).sum()), len(ref), kl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("-p", default="The capital of France is Paris. The capital of Italy is")
    ap.add_argument("--tokens")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--also-file", action="store_true")
    ap.add_argument("--act-quant", action="store_true",
                    help="the reference rounds every matmul input to int8 steps as the engine does")
    ap.add_argument("engine", nargs="*", help="further engine arguments (after --)")
    a = ap.parse_args()
    eval_quant.RUN_PREFIX = a.run.split()
    np.seterr(over="ignore")
    ref = GgufRef(a.gguf)
    if a.act_quant:
        ref.act_quant = eval_quant.act_q8
    toks = [int(x) for x in a.tokens.split(",")] if a.tokens else eval_quant.tokenize(a.bin, a.gguf, a.p)
    want = ref.logits(toks)
    got = eval_quant.asm_logits(a.bin, a.gguf, toks, a.threads, ref.emb_rows, a.engine)
    rel, same, n, kl = compare(want, got)
    # a position counts for top-1 only where the reference's lead is larger than twice the differences found
    srt = np.sort(want, axis=1)
    clear = (srt[:, -1] - srt[:, -2]) > 2 * np.abs(want - got).max(axis=1)
    same_clear = int((want.argmax(1) == got.argmax(1))[clear].sum())
    print("%s: %d tokens; engine against the reference: largest difference %.2g of the logit spread, "
          "top-1 equal at %d of %d positions (%d of %d with a clear lead), KL %.2g"
          % (os.path.basename(a.gguf), n, rel, same, n, same_clear, int(clear.sum()), kl))
    ok = rel <= a.tol and same_clear == int(clear.sum())
    if a.also_file:
        rel2, same2, _, kl2 = compare(GgufRef(a.gguf, file_values=True).logits(toks), want)
        print("  conversion to Q8_0 (reference against the file's own values): largest difference %.5f of the "
              "logit spread, top-1 equal at %d of %d, KL %.6f" % (rel2, same2, n, kl2))
    print("gguf_ref: %s" % ("ok" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
