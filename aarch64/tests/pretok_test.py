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
must be the reference's ids. On the hand-written cases also the defaults:
the exact build without a flag gives what --no-pretok gives, the fast build
the reference's ids without a flag and the exact build's with --no-pretok. Chunks: a list of cases written for the
expression's alternatives (contractions, indentation, digits, punctuation
runs, line ends, other scripts), then the text files cut at line ends into
pieces of at most 300 bytes (the generated test model has a context of 512 tokens). Text is taken as it is: no NFC normalization
(the corpus is already NFC), no special tokens inside it.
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

QWEN_RE = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*"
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
]


def reference(path):
    from tokenizers import Tokenizer
    g = gguf_to_asmbin.GGUF(path)
    toks = [t.decode() for t in g.kv["tokenizer.ggml.tokens"]]
    types = g.kv["tokenizer.ggml.token_type"]
    vocab = {}
    for i, t in enumerate(toks):
        if types[i] == 1:
            vocab.setdefault(t, i)
    bl = dict(type="ByteLevel", add_prefix_space=False, trim_offsets=False, use_regex=False)
    tj = dict(version="1.0", truncation=None, padding=None, added_tokens=[], normalizer=None,
              pre_tokenizer=dict(type="Sequence", pretokenizers=[
                  dict(type="Split", pattern=dict(Regex=QWEN_RE), behavior="Isolated", invert=False), bl]),
              post_processor=None, decoder=bl,
              model=dict(type="BPE", dropout=None, unk_token=None, continuing_subword_prefix="",
                         end_of_word_suffix="", fuse_unk=False, byte_fallback=False, ignore_merges=False,
                         vocab=vocab, merges=[m.decode().split(" ") for m in g.kv["tokenizer.ggml.merges"]]))
    return Tokenizer.from_str(json.dumps(tj))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--fast", help="a fast build: its defaults and switches, on the hand-written cases")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--asmbin", action="store_true",
                    help="run the engines on the .asmbin scripts/gguf_to_asmbin.py makes of the GGUF file "
                         "(the x86 engine reads no GGUF)")
    ap.add_argument("--run", default="")
    ap.add_argument("--texts", nargs="*", default=[])
    ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()
    try:
        ref = reference(a.gguf)
    except ImportError:
        print("SKIP  pretok_test: the reference needs the Python package `tokenizers`")
        return 0
    chunks = list(CASES)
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
        tmp = tempfile.mkdtemp(prefix="pretok-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
        model = os.path.join(tmp, "model.asmbin")
        gguf_to_asmbin.convert(gguf_to_asmbin.GGUF(a.gguf), model)

    def ids(binary, text, flag):
        cmd = shlex.split(a.run) + [binary, "-m", model, "--raw", "-p", text, "-n", "1", "-t", "2", "-c", "1024",
                                    "--print-tokens"] + ([flag] if flag else [])
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=3600)
        line = [l for l in p.stderr.split(b"\n") if l.startswith(b"PROMPT_TOKENS:")]
        return [int(x) for x in line[0][14:].split(b",")] if p.returncode == 0 and line else None

    for n, text in enumerate(chunks):
        want = ref.encode(text, add_special_tokens=False).ids
        out = {flag: ids(a.bin, text, flag) for flag in ("--pretok", None)}
        if n < len(CASES):
            # defaults and switches: the exact build is off unless asked, the fast build on unless told not to
            got = [ids(a.bin, text, "--no-pretok")]
            if a.fast:
                got += [ids(a.fast, text, "--no-pretok"), ids(a.fast, text, None), ids(a.fast, text, "--pretok")]
            if got != [out[None]] + ([out[None], want, want] if a.fast else []):
                fails += 1
                print("FAIL  %r: defaults and switches (exact --no-pretok%s)"
                      % (text[:60], "; fast --no-pretok, default, --pretok" if a.fast else ""))
        n_tok += len(want)
        differ_without += out[None] != want
        if out["--pretok"] != want:
            fails += 1
            got = out["--pretok"] or []
            i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), min(len(want), len(got)))
            print("FAIL  %r: %d reference ids, %d from the engine, first difference at %d: %s / %s"
                  % (text[:60], len(want), len(got), i, want[i:i + 6], got[i:i + 6]))
    if tmp:
        shutil.rmtree(tmp)
    print("pretok_test: %d chunks, %d reference tokens, %d failure(s); without --pretok %d chunks get other ids"
          % (len(chunks), n_tok, fails, differ_without))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
