#!/usr/bin/env python3
"""gguf_to_asmbin.py -- the reference for what the engine's GGUF loader does.

  gguf_to_asmbin.py MODEL.gguf OUT.asmbin      write the .asmbin the loader's result amounts to
  gguf_to_asmbin.py MODEL.gguf --info          metadata keys, tensor types

Reads a Qwen3 GGUF (container version 3; Q8_0, Q4_K and Q6_K matrices, F32
norm vectors) with its own parser (python3 + numpy, no gguf package) and
writes an .asmbin with the weights the engine runs for that file and the
tokenizer tables built from the file's tokens and merges the way
export_weights.py builds them from tokenizer.json. An engine reading the
GGUF must print the bytes it prints for this .asmbin; the tests compare the
two.

  Q8_0   the int8 values and fp16 block scales, moved from GGUF's 34-byte
         blocks to the .asmbin row layout: no arithmetic
  Q4_K   the same 4-bit codes, 6-bit scales and mins, d and dmin, repacked
         into the engine's Q4_K row: no arithmetic
  Q6_K   requantized to Q8_0 (the engine has no 6-bit kernel), by the rule
         of q6k_rows below: this changes the weights slightly

An .asmbin has one weight type per projection group for all layers, so a
file that mixes types from layer to layer (a Q4_K_M file) has no .asmbin
form: the script says so. rows_for() still gives any tensor's engine rows,
and dequant() the float weights the engine computes with (scripts/gguf_ref.py).
"""
import struct
import sys

import numpy as np

MAGIC = b"ASML"
HT_BITS, FIB_MULT = 19, 0x9E3779B97F4A7C15
HT_SIZE, HT_MASK = 1 << HT_BITS, (1 << HT_BITS) - 1
MAX_SEQ_LEN = 4096                      # export_weights.py's default
T_F32, T_F16, T_Q8_0, T_Q4_K, T_Q6_K = 0, 1, 8, 12, 14
SRC_ROW = {T_Q8_0: lambda K: K // 32 * 34, T_Q4_K: lambda K: K // 256 * 144, T_Q6_K: lambda K: K // 256 * 210}
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 14: "Q6_K"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
TOK_NORMAL, TOK_CONTROL, TOK_USER, TOK_UNUSED = 1, 3, 4, 5
# texts of the template tokens, in the order of the v3 header fields (the newline tokens in the BPE alphabet)
SPECIAL_TEXTS = (b"<|endoftext|>", b"<|im_start|>", b"<|im_end|>", b"<think>", b"</think>", b"user", b"assistant",
                 "\u010a".encode(), "\u010a\u010a".encode())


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


def q8_rows(blk):
    """[n, K/32, 34] GGUF Q8_0 blocks -> rows: K int8, then K/32 fp16 scales."""
    n, nb, _ = blk.shape
    return np.concatenate([blk[:, :, 2:].reshape(n, nb * 32), blk[:, :, :2].reshape(n, nb * 2)], axis=1)


def q4k_fields(blk):
    """[n, K/256, 144] GGUF Q4_K super-blocks -> d, dmin (uint16 bits), sc, mn [.., 8] (6 bit), codes [.., 128]."""
    d = blk[:, :, 0:2].copy().view("<u2")[..., 0]
    dmin = blk[:, :, 2:4].copy().view("<u2")[..., 0]
    s12 = blk[:, :, 4:16].astype(np.uint32)
    sc = np.empty(blk.shape[:2] + (8,), dtype=np.uint32)
    mn = np.empty_like(sc)
    sc[..., :4] = s12[..., 0:4] & 63
    mn[..., :4] = s12[..., 4:8] & 63
    sc[..., 4:] = (s12[..., 8:12] & 15) | ((s12[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (s12[..., 8:12] >> 4) | ((s12[..., 4:8] >> 6) << 4)
    return d, dmin, sc, mn, blk[:, :, 16:]


def q4k_rows(blk):
    """-> the engine's Q4_K rows: all code bytes, then per super-block {d, dmin, 8 x (sc | mn << 4) low bits, u32 high bits}."""
    n, nsb, _ = blk.shape
    d, dmin, sc, mn, codes = q4k_fields(blk)
    h = np.zeros((n, nsb, 16), dtype=np.uint8)
    h[:, :, 0:2] = d[..., None].astype("<u2").view(np.uint8).reshape(n, nsb, 2)
    h[:, :, 2:4] = dmin[..., None].astype("<u2").view(np.uint8).reshape(n, nsb, 2)
    h[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hb = (((sc >> 4) << sh) | ((mn >> 4) << (sh + 16))).sum(axis=-1).astype("<u4")
    h[:, :, 12:16] = hb[..., None].view(np.uint8).reshape(n, nsb, 4)
    return np.concatenate([codes.reshape(n, nsb * 128), h.reshape(n, nsb * 16)], axis=1)


def q6k_ints(blk):
    """[n, K/256, 210] GGUF Q6_K super-blocks -> v [n, K] int32 and d [n, K/256] uint16 bits: w = d * v."""
    n, nsb, _ = blk.shape
    ql = blk[:, :, 0:128].reshape(n, nsb, 2, 64).astype(np.int32)
    qh = blk[:, :, 128:192].reshape(n, nsb, 2, 32).astype(np.int32)
    sc = blk[:, :, 192:208].view(np.int8).reshape(n, nsb, 2, 8).astype(np.int32)
    q = np.stack([(ql[..., :32] & 15) | ((qh & 3) << 4), (ql[..., 32:] & 15) | (((qh >> 2) & 3) << 4),
                  (ql[..., :32] >> 4) | (((qh >> 4) & 3) << 4), (ql[..., 32:] >> 4) | ((qh >> 6) << 4)], axis=3) - 32
    # strand s of a half covers weights 32 s .. 32 s + 31, sub-block scales 2 s (first 16) and 2 s + 1
    scale = sc.reshape(n, nsb, 2, 4, 2)[..., None].repeat(16, axis=-1).reshape(n, nsb, 2, 4, 32)
    v = (q * scale).reshape(n, nsb * 256)
    return v, blk[:, :, 208:210].copy().view("<u2")[..., 0]


def q6k_rows(blk):
    """-> Q8_0 rows. Per 32 weights, m = max |v|: q8 = sign(v) * ((2 |v| 127 + m) // (2 m)),
    scale = fp16(float32(d) * float32(m) / float32(127)); m = 0: zeros."""
    v, dbits = q6k_ints(blk)
    n, K = v.shape
    vb = v.reshape(n, K // 32, 32)
    m = np.abs(vb).max(axis=2)
    mm = np.maximum(m, 1)[..., None]
    q8 = (np.sign(vb) * ((2 * np.abs(vb) * 127 + mm) // (2 * mm))).astype(np.int8)
    d = dbits.astype("<u2").view("<f2").astype(np.float32).repeat(8, axis=1)
    sc = (d * m.astype(np.float32) / np.float32(127)).astype("<f2")
    sc[m == 0] = 0
    return np.concatenate([q8.reshape(n, K).view(np.uint8), sc.view(np.uint8).reshape(n, K // 16)], axis=1)


ROWS = {T_Q8_0: q8_rows, T_Q4_K: q4k_rows, T_Q6_K: q6k_rows}


def rows_for(g, name, M, K, r0=0, r1=None):
    """Engine rows [r0, r1) of matrix `name` (M rows of K weights) and its engine type (0 Q8_0, 2 Q4_K)."""
    dims, t, _ = g.tensors[name]
    if t not in ROWS or dims != [K, M] or (t != T_Q8_0 and K % 256):
        raise SystemExit("%s: type %s dims %r, want a matrix [%d, %d]" % (name, TYPE_NAMES.get(t, t), dims, K, M))
    rs = SRC_ROW[t](K)
    r1 = M if r1 is None else r1
    off = g.data + g.tensors[name][2] + r0 * rs
    blk = np.asarray(g.m[off:off + (r1 - r0) * rs]).reshape(r1 - r0, -1, rs // (K // (32 if t == T_Q8_0 else 256)))
    return ROWS[t](blk), (2 if t == T_Q4_K else 0)


def dequant(rows, wtype, K):
    """Engine rows -> float32 [n, K]: the weights the engine computes with."""
    n = rows.shape[0]
    if wtype == 0:
        q = rows[:, :K].view(np.int8).astype(np.float32).reshape(n, K // 32, 32)
        return (q * rows[:, K:].copy().view("<f2").astype(np.float32)[..., None]).reshape(n, K)
    nsb = K // 256
    packed = rows[:, :K // 2].reshape(n, K // 64, 32)
    q = np.stack([packed & 15, packed >> 4], axis=2).reshape(n, nsb, 8, 32).astype(np.float32)
    h = rows[:, K // 2:].reshape(n, nsb, 16)
    d = h[:, :, 0:2].copy().view("<f2").astype(np.float32)
    dm = h[:, :, 2:4].copy().view("<f2").astype(np.float32)
    b = h[:, :, 4:12].astype(np.uint32)
    hb = h[:, :, 12:16].copy().view("<u4").astype(np.uint32)
    sh = np.arange(8, dtype=np.uint32) * 2
    sc = (b & 15) | (((hb >> sh) & 3) << 4)
    mn = (b >> 4) | (((hb >> (sh + 16)) & 3) << 4)
    return (q * (d * sc)[..., None] - (dm * mn)[..., None]).reshape(n, K)


def f32_vec(g, name, n):
    dims, t, _ = g.tensors[name]
    if t != T_F32 or dims != [n]:
        raise SystemExit("%s: type %s dims %r, want F32 [%d]" % (name, TYPE_NAMES.get(t, t), dims, n))
    return g.raw(name, 4 * n).tobytes()


def convert(g, out_path):
    kv = g.kv
    if kv.get("general.architecture") == b"qwen35":
        return convert_q35(g, out_path)
    if kv.get("general.architecture") != b"qwen3":
        raise SystemExit("not a qwen3 or qwen35 file")
    dim, hidden, n_layers = kv["qwen3.embedding_length"], kv["qwen3.feed_forward_length"], kv["qwen3.block_count"]
    n_heads, n_kv = kv["qwen3.attention.head_count"], kv["qwen3.attention.head_count_kv"]
    head_dim = kv["qwen3.attention.key_length"]
    vocab = len(kv["tokenizer.ggml.tokens"])
    if "output.weight" in g.tensors:
        raise SystemExit("untied lm_head")
    mats = (("attn_q", n_heads * head_dim, dim), ("attn_k", n_kv * head_dim, dim), ("attn_v", n_kv * head_dim, dim),
            ("attn_output", dim, n_heads * head_dim), ("ffn_gate", hidden, dim), ("ffn_up", hidden, dim),
            ("ffn_down", dim, hidden))
    # one engine type per projection for all layers, and per fused group, or there is no .asmbin
    q4 = []
    for name, _, _ in mats:
        ts = {g.tensors["blk.%d.%s.weight" % (l, name)][1] == T_Q4_K for l in range(n_layers)}
        if len(ts) != 1:
            raise SystemExit("%s is Q4_K in some layers only: this file has no .asmbin form" % name)
        q4.append(ts.pop())
    if len(set(q4[0:3])) != 1 or q4[4] != q4[5]:
        raise SystemExit("q / k / v or gate / up differ in type: this file has no .asmbin form")
    if g.tensors["token_embd.weight"][1] == T_Q4_K:
        raise SystemExit("token_embd.weight is Q4_K: not supported")
    q4_mask = sum(1 << i for i, b in enumerate(q4) if b)

    def matrix(f, name, M, K):
        step = max(4, (1 << 24) // (K + K // 16) // 4 * 4)
        for r in range(0, M, step):
            f.write(rows_for(g, name, M, K, r, min(M, r + step))[0].tobytes())

    with open(out_path, "wb") as f:
        def pad64():
            f.write(b"\0" * (-f.tell() % 64))
            return f.tell()
        f.write(b"\0" * 128)
        off_tok = pad64()
        f.write(tokenizer_blob(g, vocab))
        off_embed = pad64()
        matrix(f, "token_embd.weight", vocab, dim)
        off_layers = pad64()
        stride = 0
        for l in range(n_layers):
            start = pad64()
            b = "blk.%d." % l
            f.write(f32_vec(g, b + "attn_norm.weight", dim))
            f.write(f32_vec(g, b + "attn_q_norm.weight", head_dim))
            f.write(f32_vec(g, b + "attn_k_norm.weight", head_dim))
            f.write(f32_vec(g, b + "ffn_norm.weight", dim))
            for name, M, K in mats:
                pad64()
                matrix(f, b + name + ".weight", M, K)
            stride = pad64() - start
        off_norm = pad64()
        f.write(f32_vec(g, "output_norm.weight", dim))
        size = pad64()
        f.seek(0)
        flags = 1 | 2 | 4 | ((8 | 32) if q4_mask else 0)        # tied, QK-norm, fp16 scales, Q4 layers, Q4_K
        f.write(struct.pack("<4sIIIIIIIIIffIIIIQQQQQQI12s", MAGIC, 3 if q4_mask else 2, dim, hidden, n_layers,
                            n_heads, n_kv, head_dim, vocab, min(MAX_SEQ_LEN, kv["qwen3.context_length"]),
                            kv["qwen3.attention.layer_norm_rms_epsilon"], kv["qwen3.rope.freq_base"],
                            151645, 151643, HT_MASK, flags, off_tok, off_embed, off_layers, stride, off_norm,
                            size, q4_mask, b"\0" * 12))
    print("wrote %s (%d bytes)" % (out_path, size))


def specials(g):
    """Template ids of a Qwen3.5 file, in the order of the v3 header fields, then the sampling limit:
    the first token with each text; the limit is one past the last token that is not an UNUSED entry."""
    tokens, types = g.kv["tokenizer.ggml.tokens"], g.kv["tokenizer.ggml.token_type"]
    ids = []
    for text in SPECIAL_TEXTS:
        if text not in tokens:
            raise SystemExit("token %r is not in the vocabulary" % text)
        ids.append(tokens.index(text))
    return ids + [max(i for i, t in enumerate(types) if t != TOK_UNUSED) + 1]


def f32_matrix(g, name, M, K):
    """A small matrix the engine keeps in float32 (ssm_alpha, ssm_beta): F32 as it is, Q8_0 scale * value."""
    dims, t, _ = g.tensors[name]
    if dims != [K, M]:
        raise SystemExit("%s: dims %r, want [%d, %d]" % (name, dims, K, M))
    if t == T_F32:
        return g.raw(name, 4 * M * K).tobytes()
    rows, wt = rows_for(g, name, M, K)
    return dequant(rows, wt, K).astype("<f4").tobytes()


def convert_q35(g, out_path):
    """Qwen3.5 (general.architecture qwen35) -> .asmbin v3 with a layer table (scripts/ASMBIN_V3.md)."""
    kv = g.kv
    dim, hidden, n_layers = kv["qwen35.embedding_length"], kv["qwen35.feed_forward_length"], kv["qwen35.block_count"]
    n_heads, n_kv = kv["qwen35.attention.head_count"], kv["qwen35.attention.head_count_kv"]
    head_dim = kv["qwen35.attention.key_length"]
    interval = kv["qwen35.full_attention_interval"]
    lin_h, lin_d = kv["qwen35.ssm.group_count"], kv["qwen35.ssm.state_size"]
    n_lk, conv_k, val = kv["qwen35.ssm.time_step_rank"], kv["qwen35.ssm.conv_kernel"], kv["qwen35.ssm.inner_size"]
    if val != lin_h * lin_d or n_lk != lin_h or interval < 1:
        raise SystemExit("unsupported Gated DeltaNet shape")
    conv = 2 * n_lk * lin_d + val
    vocab = len(kv["tokenizer.ggml.tokens"])
    if "output.weight" in g.tensors:
        raise SystemExit("untied lm_head")
    qd, kvd = n_heads * head_dim, n_kv * head_dim
    ids = specials(g)

    with open(out_path, "wb") as f:
        def pad64():
            f.write(b"\0" * (-f.tell() % 64))
            return f.tell()

        def vec(name, n):
            off = pad64()
            f.write(f32_vec(g, name, n))
            return off

        def q8(parts):
            """parts: (tensor, rows of the tensor, K, row ranges or None) written back to back as one matrix."""
            off = pad64()
            for name, M, K, ranges in parts:
                step = max(4, (1 << 24) // (K + K // 16) // 4 * 4)
                for a, b in (ranges or [(0, M)]):
                    for r in range(a, b, step):
                        rows, wt = rows_for(g, name, M, K, r, min(b, r + step))
                        if wt:
                            raise SystemExit("%s: Q4_K in a Qwen3.5 file is not supported" % name)
                        f.write(rows.tobytes())
            return off

        f.write(b"\0" * 256)
        off_table = pad64()
        f.write(b"\0" * (136 * n_layers))
        off_tok = pad64()
        f.write(tokenizer_blob(g, vocab))
        off_embed = q8([("token_embd.weight", vocab, dim, None)])
        off_layers = pad64()
        descs, mask = [], 0
        for l in range(n_layers):
            lin = (l + 1) % interval != 0
            b = "blk.%d." % l
            s = [0] * 16
            s[0] = vec(b + "attn_norm.weight", dim)
            if not lin:
                s[6] = vec(b + "attn_q_norm.weight", head_dim)
                s[7] = vec(b + "attn_k_norm.weight", head_dim)
            else:
                mask |= 1 << l
                dims, t, _ = g.tensors[b + "ssm_conv1d.weight"]
                if t != T_F32 or dims != [conv_k, conv]:
                    raise SystemExit("%sssm_conv1d.weight: type %s dims %r" % (b, TYPE_NAMES.get(t, t), dims))
                s[6] = pad64()                  # the file has [channel][tap]; the engine reads [tap][channel]
                cw = np.frombuffer(g.raw(b + "ssm_conv1d.weight", 4 * conv * conv_k).tobytes(), dtype="<f4")
                f.write(np.ascontiguousarray(cw.reshape(conv, conv_k).T).tobytes())
                s[7] = vec(b + "ssm_a", lin_h)
                s[8] = vec(b + "ssm_dt.bias", lin_h)
                s[9] = vec(b + "ssm_norm.weight", lin_d)
                s[10] = pad64()
                f.write(f32_matrix(g, b + "ssm_beta.weight", lin_h, dim))
                s[11] = pad64()
                f.write(f32_matrix(g, b + "ssm_alpha.weight", lin_h, dim))
            s[1] = vec(b + "post_attention_norm.weight", dim)
            if not lin:
                # attn_q has, per head, head_dim rows of q then head_dim rows of the output gate
                q_rows = [(h * 2 * head_dim, h * 2 * head_dim + head_dim) for h in range(n_heads)]
                g_rows = [(h * 2 * head_dim + head_dim, (h + 1) * 2 * head_dim) for h in range(n_heads)]
                s[2] = q8([(b + "attn_q.weight", 2 * qd, dim, q_rows), (b + "attn_k.weight", kvd, dim, None),
                           (b + "attn_v.weight", kvd, dim, None), (b + "attn_q.weight", 2 * qd, dim, g_rows)])
                s[3] = q8([(b + "attn_output.weight", dim, qd, None)])
            else:
                s[2] = q8([(b + "attn_qkv.weight", conv, dim, None), (b + "attn_gate.weight", val, dim, None)])
                s[3] = q8([(b + "ssm_out.weight", dim, val, None)])
            s[4] = q8([(b + "ffn_gate.weight", hidden, dim, None), (b + "ffn_up.weight", hidden, dim, None)])
            s[5] = q8([(b + "ffn_down.weight", dim, hidden, None)])
            pad64()
            descs.append(struct.pack("<II16Q", 1 if lin else 0, 0, *s))
        off_norm = vec("output_norm.weight", dim)
        size = pad64()
        f.seek(off_table)
        f.write(b"".join(descs))
        f.seek(0)
        hdr = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQ16s", MAGIC, 3, dim, hidden, n_layers, n_heads, n_kv, head_dim,
                          vocab, min(MAX_SEQ_LEN, kv["qwen35.context_length"]),
                          kv["qwen35.attention.layer_norm_rms_epsilon"], kv["qwen35.rope.freq_base"],
                          ids[2], ids[0], HT_MASK, 1 | 2 | 4, off_tok, off_embed, off_layers, 0, off_norm, size,
                          b"\0" * 16)
        hdr += struct.pack("<QQIIIIIIII", off_table, mask, n_lk, lin_h, lin_d, lin_d, conv_k,
                           kv["qwen35.rope.dimension_count"], 1 | 2, 0)     # output gate, norms hold 1 + w
        hdr += struct.pack("<10I", *ids)
        f.write(hdr + b"\0" * (256 - len(hdr)))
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
