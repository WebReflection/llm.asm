#!/usr/bin/env python3
"""gguf_to_asmbin.py -- the reference for what the engine's GGUF loader does.

  gguf_to_asmbin.py MODEL.gguf OUT.asmbin      write the .asmbin the loader's result amounts to
  gguf_to_asmbin.py MODEL.gguf --info          metadata keys, tensor types

Reads a Qwen3 GGUF (container version 3; Q8_0 matrices, F32 norm vectors)
with its own parser (python3 + numpy, no gguf package) and writes an .asmbin
v2 with the same quantized weights (the int8 values and fp16 block scales of
the file, moved from GGUF's 34-byte blocks to the .asmbin row layout: no
arithmetic) and the tokenizer tables built from the file's tokens and merges
the way export_weights.py builds them from tokenizer.json. An engine reading
the GGUF must print the bytes it prints for this .asmbin; the tests compare
the two.
"""
import struct
import sys

import numpy as np

MAGIC = b"ASML"
HT_BITS, FIB_MULT = 19, 0x9E3779B97F4A7C15
HT_SIZE, HT_MASK = 1 << HT_BITS, (1 << HT_BITS) - 1
MAX_SEQ_LEN = 4096                      # export_weights.py's default
T_F32, T_F16, T_Q8_0 = 0, 1, 8
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
TOK_NORMAL, TOK_CONTROL, TOK_USER, TOK_UNUSED = 1, 3, 4, 5


class GGUF:
    def __init__(self, path):
        self.m = np.memmap(path, dtype=np.uint8, mode="r")
        self.p = 0
        if bytes(self.m[:4]) != b"GGUF":
            raise SystemExit("not a GGUF file")
        self.p = 4
        self.version = self.u("<I")
        n_tensors, n_kv = self.u("<Q"), self.u("<Q")
        self.kv = {}
        for _ in range(n_kv):
            key = self.string().decode()
            self.kv[key] = self.value(self.u("<I"))
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string().decode()
            dims = [self.u("<Q") for _ in range(self.u("<I"))]
            self.tensors[name] = (dims, self.u("<I"), self.u("<Q"))
        align = self.kv.get("general.alignment", 32)
        self.data = (self.p + align - 1) // align * align

    def u(self, fmt):
        n = struct.calcsize(fmt)
        v = struct.unpack(fmt, bytes(self.m[self.p:self.p + n]))[0]
        self.p += n
        return v

    def string(self):
        n = self.u("<Q")
        s = bytes(self.m[self.p:self.p + n])
        self.p += n
        return s

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u("<I"), self.u("<Q")
            return [self.value(et) for _ in range(n)]
        return self.u(SCALARS[t])

    def raw(self, name, nbytes):
        off = self.data + self.tensors[name][2]
        return np.asarray(self.m[off:off + nbytes])


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def tokenizer_blob(g, vocab_size):
    tokens = g.kv["tokenizer.ggml.tokens"]
    types = g.kv["tokenizer.ggml.token_type"]
    merges = g.kv["tokenizer.ggml.merges"]
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}
    ids = {}
    for i, t in enumerate(tokens):
        ids.setdefault(t, i)
    byte_to_tok = np.array([ids[b2u[b].encode()] for b in range(256)], dtype=np.uint32)
    raw = []
    for i in range(vocab_size):
        if types[i] == TOK_NORMAL:      # byte-level BPE piece: one character per byte
            raw.append(bytes(u2b[ch] for ch in tokens[i].decode()))
        elif types[i] == TOK_UNUSED:    # padding entries of the converter: no text
            raw.append(b"")
        else:                           # control / user-defined: the text as it is
            raw.append(tokens[i])
    offs = np.zeros(vocab_size + 1, dtype=np.uint32)
    offs[1:] = np.cumsum([len(b) for b in raw])
    tok_bytes = b"".join(raw)
    ht = np.zeros(HT_SIZE, dtype=np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")]))
    ht["rank"] = 0xFFFFFFFF
    for rank, m in enumerate(merges):
        a, b = m.split(b" ")
        key = (ids[a] << 32) | ids[b]
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        while ht["rank"][slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
        ht[slot] = (key, ids[a + b], rank)
    a64 = lambda n: (n + 63) & ~63
    o_b2t = 64
    o_offs = a64(o_b2t + 1024)
    o_bytes = a64(o_offs + offs.nbytes)
    o_ht = a64(o_bytes + len(tok_bytes))
    buf = bytearray(a64(o_ht + ht.nbytes))
    struct.pack_into("<QQQQ", buf, 0, o_b2t, o_offs, o_bytes, o_ht)
    buf[o_b2t:o_b2t + 1024] = byte_to_tok.tobytes()
    buf[o_offs:o_offs + offs.nbytes] = offs.tobytes()
    buf[o_bytes:o_bytes + len(tok_bytes)] = tok_bytes
    buf[o_ht:o_ht + ht.nbytes] = ht.tobytes()
    return bytes(buf)


def q8_rows(g, name, M, K):
    """GGUF Q8_0 tensor [M rows of K] -> .asmbin rows: K int8, then K/32 fp16 scales."""
    dims, t, _ = g.tensors[name]
    if t != T_Q8_0 or dims != [K, M]:
        raise SystemExit("%s: type %s dims %r, want Q8_0 [%d, %d]" % (name, TYPE_NAMES.get(t, t), dims, K, M))
    out = bytearray()
    step = max(1, (1 << 24) // (K // 32 * 34))
    for r in range(0, M, step):
        n = min(step, M - r)
        off = g.data + g.tensors[name][2] + r * (K // 32 * 34)
        blk = np.asarray(g.m[off:off + n * (K // 32 * 34)]).reshape(n, K // 32, 34)
        rows = np.concatenate([blk[:, :, 2:].reshape(n, K), blk[:, :, :2].reshape(n, K // 16)], axis=1)
        out += rows.tobytes()
    return out


def f32_vec(g, name, n):
    dims, t, _ = g.tensors[name]
    if t != T_F32 or dims != [n]:
        raise SystemExit("%s: type %s dims %r, want F32 [%d]" % (name, TYPE_NAMES.get(t, t), dims, n))
    return g.raw(name, 4 * n).tobytes()


def convert(g, out_path):
    kv = g.kv
    if kv.get("general.architecture") != b"qwen3":
        raise SystemExit("not a qwen3 file")
    dim, hidden, n_layers = kv["qwen3.embedding_length"], kv["qwen3.feed_forward_length"], kv["qwen3.block_count"]
    n_heads, n_kv = kv["qwen3.attention.head_count"], kv["qwen3.attention.head_count_kv"]
    head_dim = kv["qwen3.attention.key_length"]
    vocab = len(kv["tokenizer.ggml.tokens"])
    if "output.weight" in g.tensors:
        raise SystemExit("untied lm_head")
    with open(out_path, "wb") as f:
        def pad64():
            f.write(b"\0" * (-f.tell() % 64))
            return f.tell()
        f.write(b"\0" * 128)
        off_tok = pad64()
        f.write(tokenizer_blob(g, vocab))
        off_embed = pad64()
        f.write(q8_rows(g, "token_embd.weight", vocab, dim))
        off_layers = pad64()
        stride = 0
        for l in range(n_layers):
            start = pad64()
            b = "blk.%d." % l
            f.write(f32_vec(g, b + "attn_norm.weight", dim))
            f.write(f32_vec(g, b + "attn_q_norm.weight", head_dim))
            f.write(f32_vec(g, b + "attn_k_norm.weight", head_dim))
            f.write(f32_vec(g, b + "ffn_norm.weight", dim))
            for name, M, K in (("attn_q", n_heads * head_dim, dim), ("attn_k", n_kv * head_dim, dim),
                               ("attn_v", n_kv * head_dim, dim), ("attn_output", dim, n_heads * head_dim),
                               ("ffn_gate", hidden, dim), ("ffn_up", hidden, dim), ("ffn_down", dim, hidden)):
                pad64()
                f.write(q8_rows(g, b + name + ".weight", M, K))
            stride = pad64() - start
        off_norm = pad64()
        f.write(f32_vec(g, "output_norm.weight", dim))
        size = pad64()
        f.seek(0)
        f.write(struct.pack("<4sIIIIIIIIIffIIIIQQQQQQI12s", MAGIC, 2, dim, hidden, n_layers, n_heads, n_kv, head_dim,
                            vocab, min(MAX_SEQ_LEN, kv["qwen3.context_length"]),
                            kv["qwen3.attention.layer_norm_rms_epsilon"], kv["qwen3.rope.freq_base"],
                            151645, 151643, HT_MASK, 1 | 2 | 4, off_tok, off_embed, off_layers, stride, off_norm,
                            size, 0, b"\0" * 12))
    print("wrote %s (%d bytes)" % (out_path, size))


def info(g):
    print("GGUF version %d, %d metadata keys, %d tensors, data at %d" % (g.version, len(g.kv), len(g.tensors), g.data))
    for k, v in g.kv.items():
        if isinstance(v, list):
            v = "[%d items]" % len(v)
        elif isinstance(v, bytes):
            v = repr(v[:60].decode(errors="replace")) + ("... (%d bytes)" % len(v) if len(v) > 60 else "")
        print("  %-45s %s" % (k, v))
    count = {}
    for name, (dims, t, _) in g.tensors.items():
        count[TYPE_NAMES.get(t, t)] = count.get(TYPE_NAMES.get(t, t), 0) + 1
    print("tensor types:", count)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    gg = GGUF(sys.argv[1])
    info(gg) if sys.argv[2] == "--info" else convert(gg, sys.argv[2])
