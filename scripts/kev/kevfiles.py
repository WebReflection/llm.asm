#!/usr/bin/env python3
"""
kevfiles.py -- readers for the files of a Kev checkpoint (github.com/jaredpalmer/kev)
and the request rendering of its API, with numpy only. No torch, no pickle
module: nothing in a checkpoint is executed.

  read_head(path)      head.pt -> {"q.weight", "q.bias", "k.weight", "k.bias"
                       (float32 arrays), "temperature", "head_dim", "base",
                       "base_revision", "lora", "option_isolation",
                       "special_embeddings", ...scalars}
  load_lora(dir)       adapter_config.json + adapter_model.safetensors ->
                       {base tensor name: (A [r, in], B [out, r], alpha / r)}
  render / to_record   a /v1/systemone request -> state text, per question
                       instruction text and option texts (Kev's kev/api.py)
  user_text            the <|name|> -> <¦name¦> rewrite (kev/model.py)

head.pt is a zip archive written by torch.save: `<root>/data.pkl` is a pickle
that describes the object, `<root>/data/<key>` are raw tensor storages.
read_head() never unpickles. It walks data.pkl with its own interpreter of
the pickle opcodes, which accepts exactly this and fails on anything else:

  opcodes   PROTO (2..5), FRAME, EMPTY_DICT, EMPTY_LIST, EMPTY_TUPLE, MARK,
            BINUNICODE, SHORT_BINUNICODE, BININT, BININT1, BININT2, LONG1
            (at most 8 bytes), BINFLOAT, NEWTRUE, NEWFALSE, NONE, TUPLE,
            TUPLE1, TUPLE2, TUPLE3, BINPUT, LONG_BINPUT, MEMOIZE, BINGET,
            LONG_BINGET, SETITEM, SETITEMS, APPEND, APPENDS, GLOBAL,
            STACK_GLOBAL, BINPERSID, REDUCE, BUILD, STOP
  globals   collections.OrderedDict, torch._utils._rebuild_tensor_v2,
            torch.FloatStorage. Each is a marker object here, never imported.
  REDUCE    OrderedDict with no arguments -> a new dict;
            _rebuild_tensor_v2(storage, offset, size, stride, requires_grad,
            backward_hooks[, metadata]) -> a float32 array
  BINPERSID the tuple ("storage", FloatStorage, key, location, numel) -> the
            bytes of zip member `<root>/data/<key>` (key: digits only),
            which must hold exactly numel little-endian float32 values
  BUILD     on a dict made by OrderedDict only; its state (torch's
            `_metadata`) is dropped
  values    str, int, float, bool, None, and dict / list / tuple of them

So the result can only hold those values and float32 arrays; a file that
names any other callable or class, uses another opcode, another storage
type, a storage outside its own archive or an inconsistent size is refused
with ValueError. Tensors must be contiguous (stride of a C-ordered array).
"""
import json
import os
import re
import struct
import zipfile

import numpy as np


# ----------------------------------------------------------------------------
# head.pt
# ----------------------------------------------------------------------------
class _Global:
    def __init__(self, name):
        self.name = name


_ALLOWED = ("collections OrderedDict", "torch._utils _rebuild_tensor_v2", "torch FloatStorage")
_MARK = object()
_MAX_PKL = 1 << 20
_MAX_STORAGE = 1 << 28


class _OD(dict):
    """a dict made by collections.OrderedDict (the only BUILD target)"""


def _plain(v, depth=0):
    if depth > 16:
        raise ValueError("head.pt: nesting too deep")
    if isinstance(v, np.ndarray) or v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v):
            raise ValueError("head.pt: a dictionary key is not a string")
        return {k: _plain(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x, depth + 1) for x in v]
    raise ValueError("head.pt: unexpected object in the result")


def read_head(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        pkl = [n for n in names if n.endswith("/data.pkl") and n.count("/") == 1]
        if len(pkl) != 1:
            raise ValueError("head.pt: expected one <root>/data.pkl")
        root = pkl[0].split("/")[0]
        if z.getinfo(pkl[0]).file_size > _MAX_PKL:
            raise ValueError("head.pt: data.pkl is too large")
        bo = root + "/byteorder"
        if bo in names and z.read(bo).strip() != b"little":
            raise ValueError("head.pt: not little endian")
        d = z.read(pkl[0])

        def storage(pid):
            if not (isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage"
                    and isinstance(pid[1], _Global) and pid[1].name == "torch FloatStorage"
                    and isinstance(pid[2], str) and re.fullmatch(r"[0-9]{1,6}", pid[2])
                    and isinstance(pid[4], int) and not isinstance(pid[4], bool)):
                raise ValueError("head.pt: persistent id is not a float32 storage of this archive")
            member = f"{root}/data/{pid[2]}"
            if member not in names:
                raise ValueError(f"head.pt: storage {pid[2]} is missing")
            size = z.getinfo(member).file_size
            if size != 4 * pid[4] or size > _MAX_STORAGE:
                raise ValueError(f"head.pt: storage {pid[2]} has {size} bytes for {pid[4]} float32 values")
            return np.frombuffer(z.read(member), dtype="<f4")

        def rebuild(args):
            if len(args) not in (6, 7):
                raise ValueError("head.pt: _rebuild_tensor_v2 with unexpected arguments")
            st, off, size, stride = args[:4]
            if not (isinstance(st, np.ndarray) and isinstance(off, int) and isinstance(size, tuple)
                    and isinstance(stride, tuple) and len(size) == len(stride) <= 4
                    and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in size + stride + (off,))):
                raise ValueError("head.pt: malformed tensor description")
            n = int(np.prod(size, dtype=np.int64)) if size else 1
            want, acc = [], 1
            for s in reversed(size):
                want.insert(0, acc)
                acc *= s
            if tuple(want) != stride or off + n > st.size:
                raise ValueError("head.pt: tensor is not a contiguous part of its storage")
            return st[off:off + n].astype(np.float32).reshape(size)

        stack, memo, i, result = [], {}, 0, None

        def pop_mark():
            for j in range(len(stack) - 1, -1, -1):
                if stack[j] is _MARK:
                    items = stack[j + 1:]
                    del stack[j:]
                    return items
            raise ValueError("head.pt: no MARK on the stack")

        def take(n):
            nonlocal i
            if i + n > len(d):
                raise ValueError("head.pt: data.pkl is truncated")
            b = d[i:i + n]
            i += n
            return b

        def glob(name):
            if name not in _ALLOWED:
                raise ValueError(f"head.pt: global {name!r} is not allowed")
            return _Global(name)

        while True:
            op = take(1)
            if op == b"\x80":
                if not 2 <= take(1)[0] <= 5:
                    raise ValueError("head.pt: pickle protocol")
            elif op == b"\x95":
                take(8)
            elif op == b"}":
                stack.append({})
            elif op == b"]":
                stack.append([])
            elif op == b")":
                stack.append(())
            elif op == b"(":
                stack.append(_MARK)
            elif op == b"X":
                stack.append(take(struct.unpack("<I", take(4))[0]).decode("utf-8"))
            elif op == b"\x8c":
                stack.append(take(take(1)[0]).decode("utf-8"))
            elif op == b"J":
                stack.append(struct.unpack("<i", take(4))[0])
            elif op == b"K":
                stack.append(take(1)[0])
            elif op == b"M":
                stack.append(struct.unpack("<H", take(2))[0])
            elif op == b"\x8a":
                n = take(1)[0]
                if n > 8:
                    raise ValueError("head.pt: integer too long")
                stack.append(int.from_bytes(take(n), "little", signed=True))
            elif op == b"G":
                stack.append(struct.unpack(">d", take(8))[0])
            elif op == b"\x88":
                stack.append(True)
            elif op == b"\x89":
                stack.append(False)
            elif op == b"N":
                stack.append(None)
            elif op == b"t":
                stack.append(tuple(pop_mark()))
            elif op in (b"\x85", b"\x86", b"\x87"):
                n = op[0] - 0x84
                if len(stack) < n:
                    raise ValueError("head.pt: stack underflow")
                items = tuple(stack[-n:])
                del stack[-n:]
                stack.append(items)
            elif op in (b"q", b"r", b"\x94"):
                if not stack or stack[-1] is _MARK:
                    raise ValueError("head.pt: stack underflow")
                key = take(1)[0] if op == b"q" else struct.unpack("<I", take(4))[0] if op == b"r" else len(memo)
                memo[key] = stack[-1]
            elif op in (b"h", b"j"):
                key = take(1)[0] if op == b"h" else struct.unpack("<I", take(4))[0]
                if key not in memo:
                    raise ValueError("head.pt: unknown memo key")
                stack.append(memo[key])
            elif op == b"s":
                if len(stack) < 3:
                    raise ValueError("head.pt: stack underflow")
                v, k = stack.pop(), stack.pop()
                if not isinstance(stack[-1], dict) or not isinstance(k, str):
                    raise ValueError("head.pt: SETITEM on something that is not a dictionary with string keys")
                stack[-1][k] = v
            elif op == b"u":
                items = pop_mark()
                if not stack or not isinstance(stack[-1], dict) or len(items) % 2 \
                        or not all(isinstance(k, str) for k in items[0::2]):
                    raise ValueError("head.pt: SETITEMS on something that is not a dictionary with string keys")
                stack[-1].update(zip(items[0::2], items[1::2]))
            elif op == b"a":
                if len(stack) < 2 or not isinstance(stack[-2], list):
                    raise ValueError("head.pt: APPEND on something that is not a list")
                v = stack.pop()
                stack[-1].append(v)
            elif op == b"e":
                items = pop_mark()
                if not stack or not isinstance(stack[-1], list):
                    raise ValueError("head.pt: APPENDS on something that is not a list")
                stack[-1].extend(items)
            elif op == b"c":
                end = d.index(b"\n", i)
                end2 = d.index(b"\n", end + 1)
                name = d[i:end].decode("ascii") + " " + d[end + 1:end2].decode("ascii")
                i = end2 + 1
                stack.append(glob(name))
            elif op == b"\x93":
                if len(stack) < 2 or not isinstance(stack[-1], str) or not isinstance(stack[-2], str):
                    raise ValueError("head.pt: STACK_GLOBAL without two names")
                n2, n1 = stack.pop(), stack.pop()
                stack.append(glob(n1 + " " + n2))
            elif op == b"Q":
                if not stack:
                    raise ValueError("head.pt: stack underflow")
                stack.append(storage(stack.pop()))
            elif op == b"R":
                if len(stack) < 2 or not isinstance(stack[-2], _Global) or not isinstance(stack[-1], tuple):
                    raise ValueError("head.pt: REDUCE of something that is not an allowed global")
                args, fn = stack.pop(), stack.pop()
                if fn.name == "collections OrderedDict" and args == ():
                    stack.append(_OD())
                elif fn.name == "torch._utils _rebuild_tensor_v2":
                    stack.append(rebuild(args))
                else:
                    raise ValueError(f"head.pt: {fn.name!r} cannot be called")
            elif op == b"b":
                if len(stack) < 2 or not isinstance(stack[-2], _OD) or not isinstance(stack[-1], dict):
                    raise ValueError("head.pt: BUILD on something that is not an OrderedDict")
                stack.pop()
            elif op == b".":
                if len(stack) != 1:
                    raise ValueError("head.pt: stack not empty at STOP")
                result = stack.pop()
                break
            else:
                raise ValueError(f"head.pt: pickle opcode 0x{op[0]:02x} is not allowed")
    out = _plain(result)
    if not isinstance(out, dict) or not isinstance(out.get("head"), dict):
        raise ValueError("head.pt: no head state dictionary")
    h = out.pop("head")
    for k in ("q.weight", "q.bias", "k.weight", "k.bias"):
        if not isinstance(h.get(k), np.ndarray):
            raise ValueError(f"head.pt: head tensor {k} is missing")
    hd = h["q.weight"].shape[0]
    if h["q.weight"].ndim != 2 or h["k.weight"].shape != h["q.weight"].shape \
            or h["q.bias"].shape != (hd,) or h["k.bias"].shape != (hd,) or set(h) - {"q.weight", "q.bias", "k.weight", "k.bias"}:
        raise ValueError("head.pt: head tensors have unexpected shapes or names")
    t = out.get("temperature", 1.0)
    if not isinstance(t, float) or not 0 < t < 1e6:
        raise ValueError("head.pt: temperature")
    out["temperature"] = t
    out.update(h)
    return out


# ----------------------------------------------------------------------------
# safetensors (JSON header + raw data; nothing executable)
# ----------------------------------------------------------------------------
def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > os.path.getsize(path) - 8:
            raise ValueError(f"{path}: safetensors header runs past the end of the file")
        return json.loads(f.read(n)), 8 + n


def st_read(path, hdr, base, name):
    m = hdr[name]
    a, b = m["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        raw = f.read(b - a)
    if m["dtype"] == "F32":
        x = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    elif m["dtype"] == "BF16":
        x = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif m["dtype"] == "F16":
        x = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    else:
        raise ValueError(f"{name}: dtype {m['dtype']}")
    return x.reshape(m["shape"])


LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")


def load_lora(adapter_dir, prefix="model.language_model."):
    """{base tensor name: (A [r, in] f32, B [out, r] f32, scale)} of a PEFT LoRA
    adapter saved over the text model (tensor names
    base_model.model.<path>.lora_A.weight / .lora_B.weight). Refuses what a
    plain merge W + (B @ A) * alpha / r would get wrong."""
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        cfg = json.load(f)
    if cfg.get("peft_type") != "LORA":
        raise ValueError("adapter_config.json: not a LoRA adapter")
    for key in ("use_dora", "use_rslora", "use_qalora", "fan_in_fan_out", "lora_bias"):
        if cfg.get(key):
            raise ValueError(f"adapter_config.json: {key} is set; only a plain LoRA can be merged here")
    if cfg.get("bias", "none") != "none" or cfg.get("modules_to_save") or cfg.get("trainable_token_indices") \
            or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError("adapter_config.json: biases, saved modules, trained token rows or per-module ranks "
                         "are not supported")
    r, alpha = int(cfg["r"]), float(cfg["lora_alpha"])
    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    hdr, base = st_header(path)
    out = {}
    for name in hdr:
        if name == "__metadata__":
            continue
        m = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", name)
        if not m or m.group(1).split(".")[-1] not in LORA_TARGETS:
            raise ValueError(f"adapter tensor {name}: not a LoRA matrix of a known projection")
        if m.group(2) == "A":
            bname = name.replace(".lora_A.", ".lora_B.")
            if bname not in hdr:
                raise ValueError(f"adapter tensor {bname} is missing")
            A, B = st_read(path, hdr, base, name), st_read(path, hdr, base, bname)
            if A.ndim != 2 or B.ndim != 2 or A.shape[0] != r or B.shape[1] != r:
                raise ValueError(f"adapter tensor {name}: rank is not {r}")
            out[prefix + m.group(1) + ".weight"] = (A, B, np.float32(alpha / r))
        elif name.replace(".lora_B.", ".lora_A.") not in hdr:
            raise ValueError(f"adapter tensor {name} has no lora_A")
    return out, cfg


# ----------------------------------------------------------------------------
# Request rendering (the rules of Kev's kev/api.py and kev/model.py)
# ----------------------------------------------------------------------------
SPECIAL = ("<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>")  # state q opt /opt decide
_SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
MAX_OPTIONS = 255


def user_text(text):
    return _SPECIAL_RE.sub(r"<¦\1¦>", text)


def render(v, indent=0):
    pad = "  " * indent
    if v is None:
        return ""
    if isinstance(v, (str, int, float, bool)):
        return str(v)
    if isinstance(v, list):
        return "\n".join(f"{pad}- {x if isinstance(x, str) else render(x, indent + 1).lstrip()}" for x in v)
    return "\n".join(f"{pad}{k}:\n{render(x, indent + 1)}" if isinstance(x, (dict, list)) else f"{pad}{k}: {render(x)}"
                     for k, x in v.items())


def option_text(name, desc):
    return name if desc is None or desc == "" else f"{name}: {render(desc)}"


def to_record(req):
    """request dict -> (state text, [(question id, type, keys, instruction text, [option text])])"""
    qs = []
    for qid, q in req["questions"].items():
        t, crit = q["type"], q.get("criteria")
        if t == "noul":
            c = crit or {}
            keys, opts = ["false", "true"], [option_text("no", c.get("false")), option_text("yes", c.get("true"))]
        elif t == "choice":
            keys, opts = list(crit), [option_text(k, v) for k, v in crit.items()]
        elif t == "score":
            keys, opts = [str(i) for i in range(len(crit))], [render(x) for x in crit]
        else:
            raise ValueError(f"question type {t!r}")
        qs.append((qid, t, keys, render(q.get("instructions")), opts))
    return render(req["state"]), qs


def _normalize(p):
    t = sum(p)
    return [1 / len(p)] * len(p) if t == 0 else [x / t for x in p]


def choice_confidence(p):
    """(p_max - 1/K) / (1 - 1/K): 0 at uniform, 1 at certainty"""
    K = len(p)
    return 1.0 if K == 1 else (max(_normalize(p)) - 1 / K) / (1 - 1 / K)


def score_confidence(p):
    """max(0, 1 - E|level - mode| / D), D = mean absolute deviation of a uniform distribution over the levels"""
    L = len(p)
    if L == 1:
        return 1.0
    p = _normalize(p)
    mode = max(range(L), key=p.__getitem__)
    D = sum(abs(i - (L - 1) / 2) for i in range(L)) / L
    return max(0.0, 1.0 - sum(pi * abs(i - mode) for i, pi in enumerate(p)) / D)


def to_answer(qtype, keys, options, p):
    """one question's answer in the shape of Kev's /v1/systemone (kev/api.py `to_answers`)"""
    r4 = lambda x: round(float(x), 4)
    if qtype == "noul":
        return {"type": "noul", "noul": r4(p[1])}
    if qtype == "choice":
        return {"type": "choice", "choice": keys[max(range(len(p)), key=lambda i: p[i])],
                "confidence": r4(choice_confidence(p)), "probabilities": {k: r4(v) for k, v in zip(keys, p)}}
    return {"type": "score", "score": r4(sum(i * pi for i, pi in enumerate(p))), "legend": dict(zip(keys, options)),
            "probabilities": {str(i): r4(v) for i, v in enumerate(p)}, "confidence": r4(score_confidence(p))}


def label_index(q):
    """index of a suite question's label among its options (Kev's evals/*.jsonl)"""
    t, lab = q["type"], q["label"]
    if t == "noul":
        return int(bool(lab))
    if t == "choice":
        return list(q["criteria"]).index(lab)
    return int(lab)


if __name__ == "__main__":
    import sys
    h = read_head(sys.argv[1])
    for k, v in h.items():
        print(k, (v.shape, str(v.dtype), float(np.abs(v).max())) if isinstance(v, np.ndarray) else v)
