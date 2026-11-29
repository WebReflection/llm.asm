#!/usr/bin/env python3
"""
gen_synth_model.py -- deterministic synthetic .asmbin fixtures for the
end-to-end x86 <-> AArch64 comparison (see aarch64/DESIGN.md, "Verification").

Writes small random-weight models that BOTH build/asm-llm (x86) and
build/a64/asm-llm accept:

  * the exact .asmbin layout of scripts/export_weights.py (128-byte header,
    tokenizer blob, Q8_0 tied embeddings, fixed-stride 64-byte aligned layers,
    final norm), v1 (fp32 block scales) and v2 (fp16 block scales);
  * the real vocabulary size (151936) and the special-token ids hardcoded in
    the binaries (<|im_start|>=151644, <|im_end|>=151645, <think>=151667,
    </think>=151668, "user"=872, "assistant"=77091, "\\n"=198, "\\n\\n"=271);
  * a synthesized byte-level BPE tokenizer: GPT-2 byte<->unicode base tokens
    (ids 0..255, so "\\n" lands on 198 like Qwen), merges trained here on a
    built-in multilingual corpus, merge hash table with the same Fibonacci
    hashing (2^19 slots) the binaries hardcode, filler tokens for the rest of
    the vocabulary (multi-byte UTF-8, partial UTF-8 sequences, empty tokens);
  * int8 weights strictly in [-127, 127] (so plain sdot and the x86
    vpsignb path agree), seeded random block scales and norm weights.

Several shapes (dim / heads / GQA ratio / hidden / layers) exercise the matmul
4-block + tail paths, the thread-pool partitioning (x86 side) and GQA indexing.

Also writes a few deliberately broken files for loader error paths.

Usage: gen_synth_model.py --out DIR [--seed N]
Requires numpy. Output is byte-for-byte deterministic for a given seed.
"""

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

MAGIC = b"ASML"
FLAG_TIED_EMB, FLAG_QK_NORM, FLAG_FP16_SCALES = 1, 2, 4
HEADER_SIZE = 128
TOK_HEADER_SIZE = 64
HT_BITS = 19                      # binaries hardcode HT_SHIFT = 64 - 19
HT_SIZE = 1 << HT_BITS
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15
VOCAB_SIZE = 151936

TOK_ENDOFTEXT = 151643
TOK_IM_END = 151645
FIXED_IDS = {"\n\n": 271, "user": 872, "assistant": 77091}
SPECIALS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>",
    "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>",
    "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>",
    "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
    "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
    "<think>", "</think>",
]  # ids 151643 .. 151668; 151669 .. 151935 stay empty, like Qwen3

# Model shapes. head_dim must be a multiple of 32 (dot/saxpy/rmsnorm kernels
# work in 32-float steps, rope in 8-lane half steps); dim / hidden multiples of 32.
SHAPES = {
    # name: dim, hidden, layers, heads, kv_heads, head_dim, max_seq, eos_boost
    "s1": dict(dim=64, hidden=96, layers=2, heads=4, kv_heads=2, head_dim=32, max_seq=512, eos_boost=1.0),
    "s2": dict(dim=96, hidden=160, layers=3, heads=3, kv_heads=1, head_dim=64, max_seq=384, eos_boost=3.0),
    "s3": dict(dim=32, hidden=64, layers=1, heads=2, kv_heads=2, head_dim=32, max_seq=4096, eos_boost=1.0),
    # Qwen3-4B structure at reduced size: 36 layers, 32 query / 8 KV heads,
    # q_dim (1024) > dim, dim = 5 * 32 (4B: 5 * 512), hidden = 19 * 32
    # (4B: 9728 = 19 * 512), so K is never a multiple of 128 for dim / hidden.
    "s4": dict(dim=160, hidden=608, layers=36, heads=32, kv_heads=8, head_dim=32, max_seq=512, eos_boost=1.0),
    # Qwen3-1.7B structure: head_dim 128, q_dim == dim, hidden = 3 * dim,
    # 28 layers, GQA ratio 2.
    "s5": dict(dim=512, hidden=1536, layers=28, heads=4, kv_heads=2, head_dim=128, max_seq=512, eos_boost=1.0),
}
# Not written by default (--shapes rss): layers large next to the embedding,
# for the weight-page release test (tests/rss_test.py).
EXTRA_SHAPES = {
    "rss": dict(dim=256, hidden=2048, layers=12, heads=4, kv_heads=2, head_dim=64, max_seq=256, eos_boost=1.0),
}
ALL_SHAPES = {**SHAPES, **EXTRA_SHAPES}

CORPUS = """
The quick brown fox jumps over the lazy dog. A user asks a question and the
assistant answers it. The assistant thinks before it answers when thinking is
enabled. Hello! How are you today? I am fine, thank you. What is the capital of
France? The capital of France is Paris. Write a short poem about the sea.
The sea is wide and the sea is deep; the waves roll in and the sailors sleep.
Explain how a transformer works: tokens are embedded, attention mixes them,
and a feed forward network transforms every position. Numbers: 0 1 2 3 4 5 6 7
8 9 10 42 100 2024 3.14159 1e-6. Code: def main(): return 0; int x = y + 1;
user assistant user assistant system tool think answer question reply hello
world the and of to in is that for it with as was on be at by this had not
are but from or have an they which one you were her all she there would their
we him been has when who will more no if out so said what up its about into
than them can only other new some could time these two may then do first any
my now such like our over man me even most made after also did many before must
through back years where much your way well down should because each just those
people how too little state good very make world still own see men work long get
here between both life being under never day same another know while last might
us great old year off come since against go came right used take three
Café naïve résumé über Straße à la carte, señor, niño, crème brûlée.
日本語のテキストです。中文测试。你好，世界！
Привет, мир! Как дела?
Γειά σου κόσμε. مرحبا بالعالم.
\U0001F600 \U0001F680 ∑ ∞ → ✓ °C € © …
"""


def bytes_to_unicode():
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return bs  # bs[i] = raw byte of base token id i (Qwen/GPT-2 order)


def align64(n):
    return (n + 63) & ~63


# ----------------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------------
def train_merges(n_merges):
    """Deterministic byte-level BPE on CORPUS (words keep their leading space,
    newlines are their own words). Returns list of (a_bytes, b_bytes)."""
    text = (CORPUS * 3).encode("utf-8")
    words = {}
    cur = b""
    for ch in text.decode("utf-8"):
        c = ch.encode("utf-8")
        if ch == " ":
            if cur:
                words[cur] = words.get(cur, 0) + 1
            cur = c
        elif ch == "\n":
            if cur:
                words[cur] = words.get(cur, 0) + 1
            cur = b""
            words[b"\n\n"] = words.get(b"\n\n", 0) + 1
        else:
            cur += c
    if cur:
        words[cur] = words.get(cur, 0) + 1
    seqs = [([bytes([b]) for b in w], f) for w, f in sorted(words.items())]
    merges = []
    for _ in range(n_merges):
        counts = {}
        for seq, f in seqs:
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                counts[p] = counts.get(p, 0) + f
        if not counts:
            break
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        if counts[best] < 2:
            break
        merges.append(best)
        a, b = best
        new = []
        for seq, f in seqs:
            out = []
            i = 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == a and seq[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            new.append((out, f))
        seqs = new
    return merges


def build_tokenizer(rng):
    bs = bytes_to_unicode()
    tok_raw = [None] * VOCAB_SIZE
    str2id = {}
    for i, b in enumerate(bs):
        tok_raw[i] = bytes([b])
        str2id[bytes([b])] = i
    assert tok_raw[198] == b"\n"

    merges = train_merges(1200)
    # Forced chains so "user", "assistant", "\n\n" exist as merged tokens
    def ensure(s):
        if s in str2id_pending or len(s) == 1:
            return
        ensure(s[:-1])
        merges.append((s[:-1], s[-1:]))
        str2id_pending.add(s)

    str2id_pending = set(a + b for a, b in merges) | set(str2id)
    for s in (b"\n\n", b"user", b"assistant", b" user", b" assistant"):
        ensure(s)

    reserved = set(FIXED_IDS.values())
    next_id = 256
    merge_ids = []
    for a, b in merges:
        s = a + b
        if s in str2id:              # same string reached by a different split
            merge_ids.append((str2id[a], str2id[b], str2id[s]))
            continue
        fixed = FIXED_IDS.get(s.decode("utf-8", "replace"))
        if fixed is not None:
            tid = fixed
        else:
            while next_id in reserved:
                next_id += 1
            tid = next_id
            next_id += 1
        tok_raw[tid] = s
        str2id[s] = tid
        merge_ids.append((str2id[a], str2id[b], tid))
    for s, tid in FIXED_IDS.items():
        assert tok_raw[tid] == s.encode(), (s, tid, tok_raw[tid])

    # Filler for every remaining regular id: concatenations of known pieces,
    # some raw (possibly invalid / partial UTF-8) bytes.
    pieces = [tok_raw[i] for i in range(next_id) if tok_raw[i] is not None]
    n_pieces = len(pieces)
    for tid in range(VOCAB_SIZE):
        if tok_raw[tid] is not None:
            continue
        if tid >= TOK_ENDOFTEXT:
            k = tid - TOK_ENDOFTEXT
            tok_raw[tid] = SPECIALS[k].encode() if k < len(SPECIALS) else b""
            continue
        r = int(rng.integers(0, 100))
        if r < 3:
            tok_raw[tid] = b""
        elif r < 13:
            tok_raw[tid] = bytes(rng.integers(0x80, 0x100, size=int(rng.integers(1, 4))).astype(np.uint8))
        else:
            k = int(rng.integers(1, 4))
            tok_raw[tid] = b"".join(pieces[int(j)] for j in rng.integers(0, n_pieces, size=k))

    # Merge hash table (same probing as export_weights.py)
    ht = np.zeros(HT_SIZE, dtype=[("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht["rank"] = 0xFFFFFFFF
    seen = set()
    rank = 0
    for ia, ib, ic in merge_ids:
        key = (ia << 32) | ib
        if key in seen:
            continue
        seen.add(key)
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        while ht["rank"][slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
        ht["key"][slot] = key
        ht["merged_id"][slot] = ic
        ht["rank"][slot] = rank
        rank += 1

    byte_to_tok = np.arange(256, dtype=np.uint32)
    byte_to_tok = np.array([bs.index(b) for b in range(256)], dtype=np.uint32)
    offs = np.zeros(VOCAB_SIZE + 1, dtype=np.uint32)
    cur = 0
    for tid in range(VOCAB_SIZE):
        offs[tid] = cur
        cur += len(tok_raw[tid])
    offs[VOCAB_SIZE] = cur
    tok_bytes = b"".join(tok_raw)

    off_b2t = TOK_HEADER_SIZE
    off_offs = align64(off_b2t + byte_to_tok.nbytes)
    off_bytes = align64(off_offs + offs.nbytes)
    off_ht = align64(off_bytes + len(tok_bytes))
    total = align64(off_ht + ht.nbytes)
    buf = bytearray(total)
    struct.pack_into("<QQQQ", buf, 0, off_b2t, off_offs, off_bytes, off_ht)
    buf[off_b2t:off_b2t + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_offs:off_offs + offs.nbytes] = offs.tobytes()
    buf[off_bytes:off_bytes + len(tok_bytes)] = tok_bytes
    buf[off_ht:off_ht + ht.nbytes] = ht.tobytes()
    info = dict(n_merges=rank, n_learned_tokens=next_id, tok_bytes=len(tok_bytes))
    return bytes(buf), info


# ----------------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------------
def q8_matrix(rng, M, K, scale, fp16, boost_rows=None, boost=1.0):
    """Random per-row split Q8_0 matrix: [K int8 in [-127,127]][K/32 scales]."""
    assert K % 32 == 0
    nb = K // 32
    q = rng.integers(-127, 128, size=(M, K), dtype=np.int16).astype(np.int8)
    s = (scale * rng.uniform(0.5, 1.5, size=(M, nb))).astype(np.float32)
    if boost_rows:
        for r in boost_rows:
            s[r, :] *= np.float32(boost)
    if fp16:
        sb = s.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    else:
        sb = s.astype("<f4").view(np.uint8).reshape(M, nb * 4)
    assert q.min() >= -127 and q.max() <= 127
    return np.concatenate([q.view(np.uint8), sb], axis=1).tobytes()


def write_model(path, shape, fp16, tok_blob, seed):
    sh = ALL_SHAPES[shape]
    dim, hid, L = sh["dim"], sh["hidden"], sh["layers"]
    H, KV, hd = sh["heads"], sh["kv_heads"], sh["head_dim"]
    qd, kvd = H * hd, KV * hd
    # Same seed for v1 and v2 of a shape: identical int8 weights, scales
    # differ only by fp16 rounding.
    rng = np.random.default_rng([seed, sum(map(ord, shape))])
    emb_scale = 4.0 / (np.sqrt(dim) * 73.0)
    lay_scale = 1.5 / (np.sqrt(dim) * 73.0)

    out = bytearray(HEADER_SIZE)

    def pad():
        out.extend(b"\x00" * (align64(len(out)) - len(out)))
        return len(out)

    off_tok = pad()
    out += tok_blob
    off_emb = pad()
    out += q8_matrix(rng, VOCAB_SIZE, dim, emb_scale, fp16,
                     boost_rows=[TOK_ENDOFTEXT, TOK_IM_END], boost=sh["eos_boost"])
    off_layers = pad()
    stride = None
    for _ in range(L):
        start = pad()
        for n in (dim, hd, hd, dim):
            out += rng.uniform(0.7, 1.3, size=n).astype("<f4").tobytes()
        for (M, K) in ((qd, dim), (kvd, dim), (kvd, dim), (dim, qd), (hid, dim), (hid, dim), (dim, hid)):
            pad()
            out += q8_matrix(rng, M, K, lay_scale * np.sqrt(dim / K), fp16)
        this = pad() - start
        assert stride is None or stride == this
        stride = this
    off_fn = pad()
    out += rng.uniform(0.7, 1.3, size=dim).astype("<f4").tobytes()
    fsize = pad()

    flags = FLAG_TIED_EMB | FLAG_QK_NORM | (FLAG_FP16_SCALES if fp16 else 0)
    hdr = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQ16s", MAGIC, 2 if fp16 else 1, dim, hid, L, H, KV, hd,
                      VOCAB_SIZE, sh["max_seq"], 1e-6, 1000000.0, TOK_IM_END, TOK_ENDOFTEXT,
                      HT_MASK, flags, off_tok, off_emb, off_layers, stride, off_fn, fsize, b"\x00" * 16)
    assert len(hdr) == HEADER_SIZE
    out[0:HEADER_SIZE] = hdr
    with open(path, "wb") as f:
        f.write(out)
    return dict(file=os.path.basename(path), shape=shape, version=2 if fp16 else 1, bytes=len(out),
                sha256=hashlib.sha256(out).hexdigest(), **{k: v for k, v in sh.items()})


def write_bad_files(d):
    """Loader error-path fixtures (each >= 128 bytes so the header read is in
    bounds, except the empty file whose mmap fails)."""
    open(os.path.join(d, "empty.asmbin"), "wb").close()
    with open(os.path.join(d, "bad_magic.asmbin"), "wb") as f:
        f.write(b"GGUF" + b"\x00" * 4092)
    with open(os.path.join(d, "bad_version.asmbin"), "wb") as f:
        f.write(MAGIC + struct.pack("<I", 3) + b"\x00" * 4088)
    os.makedirs(os.path.join(d, "a_directory.asmbin"), exist_ok=True)


# Header edits of synth-s1-v2.asmbin that model_check must reject (engines
# print one "error: ..." line and exit 2; e2e cases err-shape-*). Offsets as
# in the 128-byte header (gen_synth_model.write_model / export_weights.py).
SHAPE_ERRORS = {
    "truncated": None,                                  # file cut in half
    "untied": [(60, "<I", FLAG_QK_NORM | FLAG_FP16_SCALES)],
    "no_qknorm": [(60, "<I", FLAG_TIED_EMB | FLAG_FP16_SCALES)],
    "ht_mask": [(56, "<I", 0xFFFF)],
    "zero_layers": [(16, "<I", 0)],
    "layers_256": [(16, "<I", 256)],
    "dim_not_32": [(8, "<I", 80)],
    "head_dim_48": [(28, "<I", 48)],
    "gqa_3_2": [(20, "<I", 3), (24, "<I", 2)],
    "row_16416": [(8, "<I", 16416)],
    "q_dim_16448": [(20, "<I", 514)],                   # 514 heads * 32 > 16384
    "vocab_small": [(32, "<I", 151668)],
    "eos_past_vocab": [(48, "<I", VOCAB_SIZE)],
    "stride_small": "stride",
    "norm_outside": "final_norm",
    "layers_outside": [(80, "<Q", 1 << 62)],
}


def write_shape_error_files(d):
    src = os.path.join(d, "synth-s1-v2.asmbin")
    if not os.path.exists(src):
        return
    with open(src, "rb") as f:
        base = f.read()
    for name, edits in SHAPE_ERRORS.items():
        b = bytearray(base)
        if edits is None:
            b = b[:len(b) // 2]
        elif edits == "stride":
            struct.pack_into("<Q", b, 88, struct.unpack_from("<Q", b, 88)[0] - 64)
        elif edits == "final_norm":
            struct.pack_into("<Q", b, 96, len(b) - 64)
        else:
            for off, fmt, val in edits:
                struct.pack_into(fmt, b, off, val)
        with open(os.path.join(d, f"bad_{name}.asmbin"), "wb") as f:
            f.write(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--shapes", default=",".join(SHAPES), help="comma list; also: " + ",".join(EXTRA_SHAPES))
    ap.add_argument("--fp16-only", action="store_true", help="write only the v2 (fp16 scales) files")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tok_blob, tinfo = build_tokenizer(rng)
    models = []
    for shape in args.shapes.split(","):
        for fp16 in ((True,) if args.fp16_only else (False, True)):
            p = os.path.join(args.out, f"synth-{shape}-v{2 if fp16 else 1}.asmbin")
            models.append(write_model(p, shape, fp16, tok_blob, args.seed))
            print(f"wrote {p} ({models[-1]['bytes']:,} B)", file=sys.stderr)
    write_bad_files(args.out)
    write_shape_error_files(args.out)
    s3v2 = os.path.join(args.out, "synth-s3-v2.asmbin")
    if os.path.exists(s3v2):
        # same model with max_seq 8448 (header offset 36): room for more than
        # MAX_GEN_TOKENS generated tokens (e2e case long-n-above-gen-buffer)
        with open(s3v2, "rb") as f:
            b = bytearray(f.read())
        struct.pack_into("<I", b, 36, 8448)
        with open(os.path.join(args.out, "long_ctx.asmbin"), "wb") as f:
            f.write(b)
    with open(os.path.join(args.out, "models.json"), "w") as f:
        json.dump(dict(seed=args.seed, tokenizer=tinfo, models=models), f, indent=1, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
