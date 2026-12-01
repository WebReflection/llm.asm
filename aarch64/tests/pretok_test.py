#!/usr/bin/env python3
"""pretok_test.py -- --pretok against the reference tokenizer.

  pretok_test.py --bin EXACT_BINARY [--fast FAST_BINARY] --gguf MODEL.gguf [--run "qemu-aarch64 -cpu max"]
                 [--texts FILE ...] [--max-chunks N] [--asmbin]

--asmbin: the engines get the .asmbin that scripts/gguf_to_asmbin.py makes of
the GGUF file, so the x86 engine (which reads no GGUF) takes the same test:
  pretok_test.py --bin build/asm-llm --gguf MODEL.gguf --asmbin

The reference is Hugging Face `tokenizers` (pip install tokenizers) given the
GGUF file's own vocabulary and merges and the Qwen pre-tokenizer: the Split
on the regular expression of pretok.s, then ByteLevel. The engine runs with
`--raw --pretok --print-tokens` on each chunk of text and its PROMPT_TOKENS
must be the reference's ids. On the hand-written cases also the default and
the switches: without a flag the reference's ids, and --no-pretok gives the
same ids in every build given (--fast: a second binary). Chunks: a list of cases written for the
expression's alternatives (contractions, indentation, digits, punctuation
runs, line ends, other scripts), then the text files cut at line ends into
pieces of at most 300 bytes (the generated test model has a context of 512 tokens). Text is taken as it is: no NFC normalization
(the corpus is already NFC), no special tokens inside it.

The expression is the one of the file's architecture: a Qwen3.5-shaped file
(general.architecture qwen35) is checked against Qwen3.5's, where combining
marks are letters. The cases with marks (decomposed accents, Devanagari, Thai,
Arabic and Hebrew points, emoji with variation selectors and joiners, marks
after spaces, digits and punctuation) are cut differently by the two. The
default files (synth-p1.gguf, synth-p35.gguf) have a vocabulary in which every
piece of the short cases of gen_gguf.py's PIECE_TEXTS is one token, so their
ids show the cuts; the test prints how many cases the other architecture's
expression would tokenize differently with the file's vocabulary.

--tokenizer-json FILE: the reference is a real tokenizer.json (the model file
must have its vocabulary: gen_gguf.py --tokenizer-from), used as it is. The
real tokenizer normalizes to NFC and the engine does not, so a case that NFC
changes is compared with the same tokenizer without its normalizer, and its
normalized form is added as a further case for the whole tokenizer.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import shutil
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import gguf_to_asmbin  # noqa: E402
from gen_gguf import PIECE_TEXTS  # noqa: E402

QWEN_RE = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# Qwen3.5 (tokenizer.json and "pretokenize_regex" of tokenizer_config.json in Qwen/Qwen3.5-0.8B-Base):
# combining marks with the letters
QWEN35_RE = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
             r"|\s*[\r\n]+|\s+(?!\S)|\s+")
CASES = [
    "hello world", "I'm sure it's fine, they'LL say we'Ve DONE it; don't, can'T, he'd, 're 'r 'l '",
    "def fib(n):\n    if n < 2:\n        return n  # café ☕\n", "\tif (x==1) {\n\t\treturn;\n\t}\n",
    "a  b   c    d     e", "x\n\n\ny \n \n z\r\n\r\nw", "   leading and trailing   ", " ", "  ", "\n", " \n ", "\t\t",
    "12345 3.14159 1,000,000 0x1F 2026-11-30", "a1b22c333 ٣٤٥ Ⅷ ½ x²",
    "!!! ??? ... --- ;;;\n\n### $$$ @@@", "(foo) [bar] {baz} <qux> \"q\" 'q' `q`", "a.b,c;d:e!f?g", "foo_bar baz-qux a/b\\c",
    "Привет, мир! 你好，世界。 こんにちは 안녕",
    "naïve résumé über straße İstanbul", "emoji \U0001F600\U0001F680 and ☃️ end",
    "tabs\tand nbsp em　ideographic", "end with spaces  \nnext", "x = [i**2 for i in range(10) if i % 2 == 0]",
    "    return {'a': 1, \"b\": [1, 2, 3]}\n\n\n    # done", "https://example.com/a?b=c&d=1#frag", "'", "''", "'s", "it's",
    "  x", "a b c\u0085d",
    # combining marks (\p{M}): in no class for Qwen3, letters for Qwen3.5
    "cafe\u0301 nai\u0308ve re\u0301sume\u0301, Zu\u0308rich!", "x\u0301 q\u0303 m\u0304\u0301 a\u20dd b\u0489",
    "\u0939\u093f\u0928\u094d\u0926\u0940 \u092e\u0947\u0902 \u0928\u092e\u0938\u094d\u0924\u0947\u0964 "
    "\u0915\u093f\u0924\u093e\u092c\u0947\u0902 \u0967\u0968\u0969",
    "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22 \u0e19\u0e49\u0e33 \u0e17\u0e35\u0e48\u0e19\u0e35\u0e48 "
    "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a \u0e51\u0e52",
    "\u0627\u0644\u0633\u0651\u064e\u0644\u064e\u0627\u0645\u064f \u0639\u064e\u0644\u064e\u064a\u0652\u0643\u064f\u0645\u0652\u060c "
    "\u0645\u064e\u0631\u0652\u062d\u064e\u0628\u064b\u0627!",
    "\u0627\u0644\u0633\u064e\u0651\u0644\u0627\u0645 \u0643\u0650\u062a\u064e\u0627\u0628\u064c \u0661\u0662",
    "\u05e9\u05c1\u05b8\u05dc\u05d5\u05b9\u05dd \u05e2\u05d5\u05b9\u05dc\u05b8\u05dd",
    "\u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u09ac\u09be\u0982\u09b2\u09be \u1100\u1161\u11a8",
    "\u2603\ufe0f \u2764\ufe0f\u200d\U0001f525 ok \U0001f44d\U0001f3fd 1\ufe0f\u20e3 #\ufe0f\u20e3",
    "\U0001f469\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 family \U0001f1eb\U0001f1f7 \U0001f3f3\ufe0f\u200d\U0001f308!",
    "\u0301abc", " \u0301", "\u0301", "\u0301\u0302", "1\u0301 2\u0308", "!\u0301?", "a \u0301b", "\n\u0301x",
    "it'\u0301s", "it's\u0301", "(\u0301a) -\u0301- \u0301", "a\u0301\n\u0301\n",
    "x\ufe0fy z\U000e0100w \U0001d165 \u1ab0",
] + PIECE_TEXTS     # with the vocabulary of synth-p1 / synth-p35 every piece of these is one token


def reference(path):
    """The reference tokenizer: the GGUF file's vocabulary and merges behind the pre-tokenizer of its
    architecture (general.architecture: qwen35 -> Qwen3.5's expression, else Qwen3's)."""
    from tokenizers import Tokenizer
    g = gguf_to_asmbin.GGUF(path)
    arch = g.kv["general.architecture"]
    arch = arch.decode() if isinstance(arch, bytes) else arch
    toks = [t.decode() for t in g.kv["tokenizer.ggml.tokens"]]
    types = g.kv["tokenizer.ggml.token_type"]
    vocab = {}
    for i, t in enumerate(toks):
        if types[i] == 1:
            vocab.setdefault(t, i)
    bl = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)
    tj = dict(version="1.0", truncation=None, padding=None, added_tokens=[], normalizer=None,
              pre_tokenizer=dict(type="Sequence", pretokenizers=[
                  dict(type="Split", pattern=dict(Regex=QWEN35_RE if arch == "qwen35" else QWEN_RE),
                       behavior="Isolated", invert=False), bl]),
              post_processor=None, decoder=bl,
              model=dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="",
                         end_of_word_suffix="", fuse_unk=False, byte_fallback=False, ignore_merges=False,
                         vocab=vocab, merges=[m.decode().split(" ") for m in g.kv["tokenizer.ggml.merges"]]))
    split = tj["pre_tokenizer"]["pretokenizers"][0]["pattern"]
    ref = Tokenizer.from_str(json.dumps(tj))
    split["Regex"] = QWEN_RE if arch == "qwen35" else QWEN35_RE
    return ref, arch, vocab, Tokenizer.from_str(json.dumps(tj))


def real_reference(path, arch, vocab):
    """A real tokenizer.json (Hugging Face), used as it is. Returns (tokenizer, the same without its
    normalizer, normalize function). The file must be the tokenizer of the GGUF file's model: its
    expression the architecture's, every token of its vocabulary at the GGUF file's id."""
    from tokenizers import Tokenizer
    tj = json.load(open(path, encoding="utf-8"))
    pre = tj["pre_tokenizer"]
    rx = [p["pattern"]["Regex"] for p in pre.get("pretokenizers", [pre]) if p.get("type") == "Split"]
    want = QWEN35_RE if arch == "qwen35" else QWEN_RE
    if rx != [want]:
        sys.exit("pretok_test: %s has the pre-tokenizer expression %r, the %s engine path implements %r"
                 % (path, rx, arch, want))
    bad = [t for t, i in tj["model"]["vocab"].items() if vocab.get(t) != i]
    if bad:
        sys.exit("pretok_test: %s is not the tokenizer of the model file: %d of its tokens have another id there"
                 % (path, len(bad)))
    full = Tokenizer.from_str(json.dumps(tj))
    norm = full.normalizer.normalize_str if tj.get("normalizer") else (lambda t: t)
    tj["normalizer"] = None
    return full, Tokenizer.from_str(json.dumps(tj)), norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--fast", help="a fast build: its defaults and switches, on the hand-written cases")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--asmbin", action="store_true",
                    help="run the engines on the .asmbin scripts/gguf_to_asmbin.py makes of the GGUF file "
                         "(the x86 engine reads no GGUF)")
    ap.add_argument("--tokenizer-json", metavar="FILE",
                    help="a real tokenizer.json of the GGUF file's model as the reference, used as it is "
                         "(pre-tokenizer, added tokens, normalizer)")
    ap.add_argument("--run", default="")
    ap.add_argument("--texts", nargs="*", default=[])
    ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()
    try:
        ref, arch, vocab, other = reference(a.gguf)
        own = ref
        full = norm = None
        if a.tokenizer_json:
            full, ref, norm = real_reference(a.tokenizer_json, arch, vocab)
    except ImportError:
        print("SKIP  pretok_test: the reference needs the Python package `tokenizers`")
        return 0
    chunks = list(CASES)
    if norm:
        # the engine does not normalize: a case NFC changes is compared with the real tokenizer without
        # its normalizer, and its normalized form is added as a case of its own (the whole tokenizer)
        chunks += [norm(t) for t in CASES if norm(t) != t]
    n_cases = len(chunks)
    for path in a.texts:
        cur = ""
        for line in open(path, encoding="utf-8").read().splitlines(keepends=True):
            while len(line.encode()) > 300:             # a long line: cut at a space
                cut = line.rfind(" ", 0, 200) + 1 or 200
                if cur:
                    chunks.append(cur)
                    cur = ""
                chunks.append(line[:cut])
                line = line[cut:]
            if cur and len((cur + line).encode()) > 300:
                chunks.append(cur)
                cur = ""
            cur += line
        if cur:
            chunks.append(cur)
    if a.max_chunks:
        chunks = chunks[:a.max_chunks]
    fails = differ_without = n_tok = 0
    model, tmp = a.gguf, None
    if a.asmbin:
        tmp = tempfile.mkdtemp(prefix="pretok-")
        model = os.path.join(tmp, "model.asmbin")
        gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(a.gguf), model)

    def ids(binary, text, flag):
        cmd = shlex.split(a.run) + [binary, "-m", model, "--raw", "-p", text, "-n", "1", "-t", "2", "-c", "1024",
                                    "--print-tokens"] + ([flag] if flag else [])
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
        line = [l for l in p.stderr.split(b"\n") if l.startswith(b"PROMPT_TOKENS:")]
        return [int(x) for x in line[0][14:].split(b",")] if p.returncode == 0 and line else None

    unnormalized = 0
    for n, text in enumerate(chunks):
        r = ref
        if full:
            if norm(text) == text:
                r = full
            else:
                unnormalized += 1
        want = r.encode(text, add_special_tokens=False).ids
        out = {flag: ids(a.bin, text, flag) for flag in ("--pretok", None)}
        if n < n_cases:
            # default and switches: on unless --no-pretok, in every build
            off = ids(a.bin, text, "--no-pretok")
            got = [out[None]] + ([ids(a.fast, text, None), ids(a.fast, text, "--pretok")] if a.fast else [])
            if any(g != want for g in got) or (a.fast and ids(a.fast, text, "--no-pretok") != off) or off is None:
                fails += 1
                print("FAIL  %r: default and switches" % text[:60])
            differ_without += off != want
        n_tok += len(want)
        if out["--pretok"] != want:
            fails += 1
            got = out["--pretok"] or []
            i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), min(len(want), len(got)))
            print("FAIL  %r: %d reference ids, %d from the engine, first difference at %d: %s / %s"
                  % (text[:60], len(want), len(got), i, want[i:i + 6], got[i:i + 6]))
    if tmp:
        shutil.rmtree(tmp)
    apart = sum(own.encode(t, add_special_tokens=False).ids != other.encode(t, add_special_tokens=False).ids
                for t in chunks[:n_cases])
    print("pretok_test: %d of the %d hand-written cases would get other ids from the expression of %s"
          % (apart, n_cases, "Qwen3" if arch == "qwen35" else "Qwen3.5"))
    print("pretok_test: %s, %d chunks, %d reference tokens, %d failure(s); with --no-pretok %d of the hand-written cases get other ids"
          % (arch, len(chunks), n_tok, fails, differ_without))
    if full:
        print("pretok_test: reference %s as it is; %d chunks are not NFC and were compared with it without its normalizer"
              % (a.tokenizer_json, unnormalized))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
