#!/usr/bin/env python3
"""
test_kev_export.py -- tests of the Kev path of the exporter and of the
restricted head.pt reader, on a fabricated Qwen3.5 checkpoint
(scripts/make_synth_hf.py --shape q35a) with a fabricated LoRA adapter and
head. python3 + numpy; no torch, no engine.

  1. export --kev == export of the same checkpoint with the adapter merged
     into its tensors beforehand (W + (B @ A) * alpha / r in float32), byte
     for byte; and != the export without the adapter.
  2. the head file: header fields, tensors, size; ref_kev.read_sidecar.
  3. refusals of the exporter: DoRA, a per-module rank, an adapter matrix
     for an unknown module, for a missing base tensor, of the wrong shape,
     a head with trained delimiter rows, a head of another width.
  4. kevfiles.read_head: the fabricated head.pt reads back; hostile or
     malformed files are refused (other globals, other opcodes, a storage
     outside the archive, wrong sizes, a tensor that is not contiguous).

  python3 scripts/kev/test_kev_export.py --work build/kev-export-test
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kevfiles  # noqa: E402
from ref_kev import read_sidecar  # noqa: E402

EXPORT = os.path.join(HERE, "..", "export_weights.py")
MAKE = os.path.join(HERE, "..", "make_synth_hf.py")
FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        FAILS.append(name)


def run(cmd):
    return subprocess.run([sys.executable] + cmd, capture_output=True, text=True)


def write_st(path, tensors):
    """tensors: [(name, dtype 'F32' | 'BF16', array)]"""
    hdr, blobs, off = {}, [], 0
    for name, dt, arr in tensors:
        if dt == "F32":
            b = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        else:
            b = (np.ascontiguousarray(arr, dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes()
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


# ---- a torch.save style archive written by hand (protocol 2 opcodes) ----
def p_str(s):
    b = s.encode()
    return b"X" + struct.pack("<I", len(b)) + b


def p_int(n):
    return b"J" + struct.pack("<i", n)


def p_tensor(key, shape, numel=None, storage="torch FloatStorage", stride=None, fn="torch._utils _rebuild_tensor_v2"):
    n = int(np.prod(shape)) if numel is None else numel
    if stride is None:
        stride, acc = [], 1
        for s in reversed(shape):
            stride.insert(0, acc)
            acc *= s
    mod, name = fn.split(" ")
    smod, sname = storage.split(" ")
    out = b"c" + mod.encode() + b"\n" + name.encode() + b"\n" + b"("
    out += b"(" + p_str("storage") + b"c" + smod.encode() + b"\n" + sname.encode() + b"\n" + p_str(key) + p_str("cpu") + p_int(n) + b"t" + b"Q"
    out += p_int(0) + b"(" + b"".join(p_int(s) for s in shape) + b"t" + b"(" + b"".join(p_int(s) for s in stride) + b"t"
    out += b"\x89" + b"ccollections\nOrderedDict\n)R" + b"t" + b"R"
    return out


def head_pickle(head, extra=b"", **over):
    """data.pkl of {"base", "head": OrderedDict of 4 tensors, "temperature", flags}"""
    hd, dim = head["q.weight"].shape
    t = b"\x80\x02}(" + p_str("base") + p_str("Test/Base") + p_str("base_revision") + p_str("0123456789abcdef0123456789abcdef01234567")
    t += p_str("head") + b"ccollections\nOrderedDict\n)R("
    for i, k in enumerate(("q.weight", "q.bias", "k.weight", "k.bias")):
        t += p_str(k) + over.get(k, p_tensor(str(i), head[k].shape))
    t += b"u" + b"}(" + p_str("_metadata") + b"}u" + b"b"
    t += p_str("head_dim") + p_int(over.get("head_dim", hd)) + p_str("lora") + p_int(4)
    t += p_str("option_isolation") + b"\x89" + p_str("special_embeddings") + (b"\x88" if over.get("special") else b"\x89")
    t += p_str("temperature") + b"G" + struct.pack(">d", 1.75) + p_str("holdout") + b"]"
    t += extra + b"u."
    return t


def write_head(path, head, pkl=None, members=None):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("head/data.pkl", pkl if pkl is not None else head_pickle(head))
        z.writestr("head/byteorder", "little")
        for i, k in enumerate(("q.weight", "q.bias", "k.weight", "k.bias")):
            z.writestr(f"head/data/{i}", head[k].astype("<f4").tobytes())
        for name, data in (members or {}).items():
            z.writestr(name, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    a = ap.parse_args()
    w = a.work
    shutil.rmtree(w, ignore_errors=True)
    os.makedirs(w)
    base = os.path.join(w, "base")
    r = run([MAKE, "--out", base, "--shape", "q35a"])
    if r.returncode:
        sys.exit(r.stderr)
    with open(os.path.join(base, "config.json")) as f:
        dim = json.load(f)["text_config"]["hidden_size"]
    st = os.path.join(base, "model.safetensors")
    hdr, off = kevfiles.st_header(st)
    names = [n for n in hdr if n != "__metadata__"]
    rng = np.random.default_rng(7)

    # ---- a LoRA over every projection kind of every layer, rank 4, alpha 8 ----
    rk, alpha = 4, 8
    lora, n_kind = [], {}
    for n in names:
        parts = n.split(".")
        if n.startswith("model.language_model.layers.") and parts[-1] == "weight" and parts[-2] in kevfiles.LORA_TARGETS:
            out_f, in_f = hdr[n]["shape"]
            path = n[len("model.language_model."):-len(".weight")]
            A = (rng.standard_normal((rk, in_f)) * 0.05).astype(np.float32)
            B = (rng.standard_normal((out_f, rk)) * 0.05).astype(np.float32)
            lora += [(f"base_model.model.{path}.lora_A.weight", "F32", A), (f"base_model.model.{path}.lora_B.weight", "F32", B)]
            n_kind[parts[-2]] = n_kind.get(parts[-2], 0) + 1
    check("the fabricated adapter covers all twelve projection kinds", set(n_kind) == set(kevfiles.LORA_TARGETS), str(n_kind))
    kev = os.path.join(w, "kev")
    os.makedirs(kev)
    cfg = {"peft_type": "LORA", "r": rk, "lora_alpha": alpha, "bias": "none", "use_dora": False, "use_rslora": False,
           "fan_in_fan_out": False, "modules_to_save": None, "rank_pattern": {}, "alpha_pattern": {},
           "trainable_token_indices": None, "target_modules": sorted(n_kind)}
    with open(os.path.join(kev, "adapter_config.json"), "w") as f:
        json.dump(cfg, f)
    write_st(os.path.join(kev, "adapter_model.safetensors"), lora)
    hd = 8
    head = {k: (rng.standard_normal(s) * 0.1).astype(np.float32) for k, s in
            (("q.weight", (hd, dim)), ("q.bias", (hd,)), ("k.weight", (hd, dim)), ("k.bias", (hd,)))}
    write_head(os.path.join(kev, "head.pt"), head)

    # ---- 4. the reader ----
    got = kevfiles.read_head(os.path.join(kev, "head.pt"))
    check("read_head: tensors, temperature and fields of the fabricated head.pt",
          all(np.array_equal(got[k], head[k]) for k in head) and got["temperature"] == 1.75 and got["base"] == "Test/Base"
          and got["head_dim"] == hd and got["special_embeddings"] is False and got["holdout"] == [])
    bad = os.path.join(w, "bad.pt")

    def refused_head(name, pkl=None, members=None, mutate=None):
        write_head(bad, head, pkl, members)
        if mutate:
            mutate(bad)
        try:
            kevfiles.read_head(bad)
            check(f"read_head refuses {name}", False, "accepted")
        except ValueError as e:
            check(f"read_head refuses {name}", True)
            return str(e)
        except Exception as e:  # anything else is a reader bug
            check(f"read_head refuses {name}", False, f"{type(e).__name__}: {e}")

    marker = os.path.join(w, "PWNED")
    cmd = f"touch {marker}"
    refused_head("os.system through GLOBAL + REDUCE", head_pickle(head, extra=p_str("x") + b"cos\nsystem\n(" + p_str(cmd) + b"tR"))
    refused_head("builtins.eval through STACK_GLOBAL", head_pickle(head, extra=p_str("x") + b"\x8c\x08builtins\x8c\x04eval\x93(" + p_str("1") + b"tR"))
    refused_head("posix.system through INST", head_pickle(head, extra=p_str("x") + b"(" + p_str(cmd) + b"iposix\nsystem\n"))
    refused_head("OBJ", head_pickle(head, extra=p_str("x") + b"(ccollections\nOrderedDict\no"))
    refused_head("NEWOBJ", head_pickle(head, extra=p_str("x") + b"ccollections\nOrderedDict\n)\x81"))
    refused_head("an allowed class called with arguments", head_pickle(head, extra=p_str("x") + b"ccollections\nOrderedDict\n(" + p_int(1) + b"tR"))
    refused_head("a storage class used as a function", head_pickle(head, extra=p_str("x") + b"ctorch\nFloatStorage\n)R"))
    refused_head("BUILD on a plain dictionary", head_pickle(head, extra=p_str("x") + b"}}b"))
    refused_head("another storage type", head_pickle(head, **{"q.bias": p_tensor("1", (hd,), storage="torch LongStorage")}))
    refused_head("a storage key that is a path", head_pickle(head, **{"q.bias": p_tensor("../data/1", (hd,))}))
    refused_head("a storage that is not in the archive", head_pickle(head, **{"q.bias": p_tensor("9", (hd,))}))
    refused_head("a storage size that does not match", head_pickle(head, **{"q.bias": p_tensor("1", (hd,), numel=hd + 1)}))
    refused_head("a tensor larger than its storage", head_pickle(head, **{"q.bias": p_tensor("1", (hd + 1,), numel=hd)}))
    refused_head("a tensor that is not contiguous", head_pickle(head, **{"q.weight": p_tensor("0", (hd, dim), stride=[1, hd])}))
    refused_head("a rebuild function that is not allowed", head_pickle(head, **{"q.bias": p_tensor("1", (hd,), fn="torch._utils _rebuild_parameter")}))
    refused_head("a truncated pickle", head_pickle(head)[:-20])
    refused_head("trailing stack at STOP", head_pickle(head)[:-1] + p_int(1) + b".")
    refused_head("a pickle without the head", b"\x80\x02}(" + p_str("temperature") + b"G" + struct.pack(">d", 1.0) + b"u.")
    refused_head("a head tensor of another shape", head_pickle(head, **{"k.bias": p_tensor("1", (hd,)), "q.bias": p_tensor("3", (hd,)),
                                                                        "k.weight": p_tensor("0", (dim, hd))}))
    refused_head("a non-string dictionary key", head_pickle(head, extra=p_int(3) + p_int(4)))
    refused_head("big-endian storages", mutate=lambda p: rezip(p, {"head/byteorder": b"big"}))
    check("no hostile pickle ran", not os.path.exists(marker))

    # ---- 1. export --kev == export of the merged checkpoint ----
    out_k = os.path.join(w, "kev.asmbin")
    r = run([EXPORT, "--model-dir", base, "--out", out_k, "--kev", kev])
    check("export --kev runs", r.returncode == 0, r.stderr[-400:] + r.stdout[-400:])
    merged = os.path.join(w, "merged")
    shutil.copytree(base, merged)
    L = {n: (A, B) for (n, _, A), (_, _, B) in zip(lora[0::2], lora[1::2])}
    tensors = []
    for n in names:
        wgt = kevfiles.st_read(st, hdr, off, n)
        key = "base_model.model." + n[len("model.language_model."):-len(".weight")] + ".lora_A.weight" \
            if n.startswith("model.language_model.") else None
        if key in L:
            A, B = L[key]
            tensors.append((n, "F32", (wgt + (B @ A) * np.float32(alpha / rk)).astype(np.float32)))
        else:
            tensors.append((n, hdr[n]["dtype"], wgt))
    write_st(os.path.join(merged, "model.safetensors"), tensors)
    out_m, out_b = os.path.join(w, "merged.asmbin"), os.path.join(w, "base.asmbin")
    r1 = run([EXPORT, "--model-dir", merged, "--out", out_m])
    r2 = run([EXPORT, "--model-dir", base, "--out", out_b])
    rd = lambda p: open(p, "rb").read()
    check("exports of the merged and of the plain checkpoint run", r1.returncode == 0 and r2.returncode == 0, r1.stderr + r2.stderr)
    if not FAILS:
        check("export --kev == export of the checkpoint merged beforehand, byte for byte", rd(out_k) == rd(out_m))
        check("export --kev != export without the adapter", rd(out_k) != rd(out_b) and len(rd(out_k)) == len(rd(out_b)))
        check("no head file without --kev", not os.path.exists(out_m + ".kev") and not os.path.exists(out_b + ".kev"))

        # ---- 2. the head file ----
        hb = rd(out_k + ".kev")
        with open(os.path.join(base, "tokenizer.json"), encoding="utf-8") as f:
            added = {t["content"]: t["id"] for t in json.load(f)["added_tokens"]}
        ids = tuple(added[s] for s in kevfiles.SPECIAL)
        sha = lambda p: hashlib.sha256(rd(os.path.join(kev, p))).digest()
        check("head file: size and header fields",
              len(hb) == 256 + 8 * hd * dim + 8 * hd and hb[:8] == b"KEVHEAD1"
              and struct.unpack_from("<IIII", hb, 8) == (1, dim, hd, 255) and struct.unpack_from("<5I", hb, 24) == ids
              and struct.unpack_from("<dd", hb, 48) == (1.75, 1 / np.sqrt(hd))
              and hb[64:128].rstrip(b"\0") == b"Test/Base" and hb[128:176].rstrip(b"\0") == b"0123456789abcdef0123456789abcdef01234567"
              and hb[176:208] == sha("adapter_model.safetensors") and hb[208:240] == sha("head.pt")
              and struct.unpack_from("<Q", hb, 240)[0] == os.path.getsize(out_k) and hb[248:256] == bytes(8))
        sc = read_sidecar(out_k + ".kev")
        check("head file: tensors read back", all(np.array_equal(sc[k], head[k]) for k in head) and sc["ids"] == ids)

    # ---- 3. refusals ----
    def refused(name, expect, edit_cfg=None, tensors=None, head_kw=None, head_arr=None):
        k2 = os.path.join(w, "kev-bad")
        shutil.rmtree(k2, ignore_errors=True)
        shutil.copytree(kev, k2)
        if edit_cfg:
            c = dict(cfg)
            c.update(edit_cfg)
            with open(os.path.join(k2, "adapter_config.json"), "w") as f:
                json.dump(c, f)
        if tensors is not None:
            write_st(os.path.join(k2, "adapter_model.safetensors"), tensors)
        if head_kw is not None or head_arr is not None:
            h2 = head_arr or head
            write_head(os.path.join(k2, "head.pt"), h2, head_pickle(h2, **(head_kw or {})))
        o = os.path.join(w, "refused.asmbin")
        for p in (o, o + ".kev"):
            if os.path.exists(p):
                os.remove(p)
        r = run([EXPORT, "--model-dir", base, "--out", o, "--kev", k2])
        check(f"refused: {name}", r.returncode == 2 and expect in r.stderr and not os.path.exists(o) and not os.path.exists(o + ".kev"),
              f"exit {r.returncode}: {r.stderr[-300:]}")

    refused("DoRA", "use_dora", edit_cfg={"use_dora": True})
    refused("per-module ranks", "per-module ranks", edit_cfg={"rank_pattern": {"q_proj": 8}})
    refused("trained token rows", "trained token rows", edit_cfg={"trainable_token_indices": {"embed_tokens": [1]}})
    A0 = lora[0][2]
    refused("an adapter matrix of an unknown module", "not a LoRA matrix of a known projection",
            tensors=lora + [("base_model.model.embed_tokens.lora_A.weight", "F32", A0), ("base_model.model.embed_tokens.lora_B.weight", "F32", A0)])
    refused("an adapter matrix without its partner", "is missing", tensors=lora[:-1])
    refused("an adapter matrix for a tensor the base does not have", "does not have",
            tensors=lora + [("base_model.model.layers.9.mlp.up_proj.lora_A.weight", "F32", lora[0][2]),
                            ("base_model.model.layers.9.mlp.up_proj.lora_B.weight", "F32", lora[1][2])])
    wrong = list(lora)
    wrong[1] = (wrong[1][0], "F32", wrong[1][2][:-1])
    refused("an adapter matrix of the wrong shape", "do not match", tensors=wrong)
    refused("a head with trained delimiter rows", "trained delimiter embeddings", head_kw={"special": True})
    h2 = {k: (v[:, :dim - 32] if v.ndim == 2 else v) for k, v in head.items()}
    refused("a head of another width", "the model has dim", head_arr=h2)
    r = run([EXPORT, "--model-dir", os.path.join(w, "nope"), "--out", os.path.join(w, "x.asmbin"), "--kev", kev])
    check("a missing model directory is still an error", r.returncode != 0)

    print(f"test_kev_export: {len(FAILS)} failure(s)" if FAILS else "test_kev_export: all checks passed")
    return 1 if FAILS else 0


def rezip(path, replace):
    with zipfile.ZipFile(path) as z:
        items = [(i.filename, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for name, data in items:
            z.writestr(name, replace.get(name, data))


if __name__ == "__main__":
    sys.exit(main())
