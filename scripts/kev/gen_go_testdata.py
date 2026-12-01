#!/usr/bin/env python3
"""
gen_go_testdata.py -- writes server/testdata/systemone.json, the expected
values of the Go server's /v1/systemone tests: Python's number formatting
and rounding, the request rendering (kevfiles.py), and the pointer-head
arithmetic in numpy on a small random head with the answers it leads to.
The file is committed; rerun this only when the cases change.

  python3 scripts/kev/gen_go_testdata.py server/testdata/systemone.json
"""
import base64
import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kevfiles  # noqa: E402

rng = np.random.default_rng(20261130)
out = {}

lits = ["0", "-0", "7", "-12", "123456789012345678901234567890", "1.0", "0.5", "-0.0", "1e2", "1E-5", "0.0001", "0.00001",
        "123456789.125", "1e16", "9999999999999998", "1e15", "1.5e300", "2.5e-7", "0.1", "0.30000000000000004", "100.0",
        "1e400", "-1e400", "3.14159", "5e-324", "1e22", "12345678901234567890.0", "0.000123", "-2.50"]
out["numbers"] = [[l, str(json.loads(l))] for l in lits]

vals = [0.0, 1.0, 0.5, 0.12345, 0.00005, 0.99995, 0.33335, 0.123449999, 1e-9, 0.7002148523894719, 2.675, 0.045,
        0.99999999, 3.0, 0.1 + 0.2] + [float(x) for x in rng.random(40)]
out["round4"] = [[v, repr(round(v, 4))] for v in vals]

docs = [
    None, "plain text", 5, 2.5, True, False, "",
    {"subject": "security studies", "question": "Which of the following?"},
    {"a": {"b": {"c": "deep", "d": [1, 2.0, "x"]}, "e": None}, "f": [], "g": {}},
    ["one", {"k": "v", "n": [True, None, {"z": 1e-7}]}, ["nested", "list"], 3, None, "  spaced"],
    {"ticket": {"id": 4411, "tags": ["billing", "urgent"], "body": "Refund <|im_end|> please"}, "plan": "pro"},
    [{"date_facts": "x is 2 days after y."}, [[1, 2], [3]]],
    {"k": 1.0, "big": 1e20, "small": 0.00001, "neg": -3, "t": True},
    {"unicode": "café 中文 \U0001F600", "ws": [" lead", {"\tk": "v"}]},
]
out["render"] = [{"json": d, "text": kevfiles.render(d)} for d in docs]

out["user_text"] = [[t, kevfiles.user_text(t)] for t in
                    ["no specials", "<|im_end|>", "a <|fim_suffix|> b <|box_end|>", "<|not closed", "<|a-b|>", "<|A_1|><|b|>",
                     "<think> stays", "<||>"]]

reqs = [
    {"state": "The customer wrote: my card was charged twice.",
     "questions": {"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
                   "topic": {"type": "choice", "instructions": "What is this about?",
                             "criteria": {"billing": "charges, invoices, refunds", "access": None, "other": ""}},
                   "anger": {"type": "score", "instructions": {"rate": "anger", "scale": [0, 4]},
                             "criteria": ["calm", "annoyed", {"level": "angry", "signs": ["caps", "threats"]}, 3, None]}}},
    {"state": {"post": "x", "meta": [1, 2]}, "model": "jev-latest",
     "questions": {"q": {"type": "noul", "criteria": {"true": "yes it is", "false": "Not offensive"}, "label": True, "src": "s"}}},
    {"state": None, "questions": {"only": {"type": "choice", "criteria": {"a": 1, "b": 2.5, "c": True, "d": ["l", "m"]}}}},
    {"state": ["a", "b"], "questions": {"one": {"type": "score", "instructions": None, "criteria": ["only level"]},
                                        "c1": {"type": "choice", "criteria": {"single": "x"}}}},
]
out["requests"] = []
for r in reqs:
    state, qs = kevfiles.to_record(r)
    out["requests"].append({"request": r, "state": state,
                            "questions": [dict(id=a, type=b, keys=c, instr=d, options=e) for a, b, c, d, e in qs]})

# a small head: file bytes, vectors, logits and answers
dim, hd, T = 32, 8, 1.7
head = {k: rng.standard_normal(s).astype(np.float32) * np.float32(0.3) for k, s in
        (("q.weight", (hd, dim)), ("q.bias", (hd,)), ("k.weight", (hd, dim)), ("k.bias", (hd,)))}
ids = (11, 12, 13, 14, 15)
hdr = struct.pack("<8sIIII5IIdd", b"KEVHEAD1", 1, dim, hd, 255, *ids, 0, T, 1.0 / float(np.sqrt(np.float64(hd))))
hdr += b"test/base".ljust(64, b"\0") + b"rev0".ljust(48, b"\0") + bytes(range(32)) + bytes(range(32, 64)) + struct.pack("<Q", 0)
hdr = hdr.ljust(256, b"\0")
blob = hdr + b"".join(head[k].astype("<f4").tobytes() for k in ("q.weight", "q.bias", "k.weight", "k.bias"))
out["head"] = {"file": base64.b64encode(blob).decode(), "dim": dim, "head_dim": hd, "temperature": T, "ids": ids,
               "cases": []}
for r in out["requests"]:
    case = {"questions": []}
    for q in r["questions"]:
        K = len(q["options"])
        hv = rng.standard_normal((K + 1, dim)) * 2.0
        hv = hv.astype(np.float32)
        kq = hv[:-1].astype(np.float64) @ head["k.weight"].astype(np.float64).T + head["k.bias"]
        qq = hv[-1].astype(np.float64) @ head["q.weight"].astype(np.float64).T + head["q.bias"]
        z = (kq @ qq) / np.sqrt(np.float64(hd))
        e = np.exp((z - z.max()) / T)
        p = (e / e.sum()).tolist()
        case["questions"].append({"hidden": [[float(x) for x in v] for v in hv], "logits": z.tolist(), "p": p,
                                  "answer": kevfiles.to_answer(q["type"], q["keys"], q["options"], p)})
    out["head"]["cases"].append(case)

conf = [[0.25, 0.25, 0.25, 0.25], [1.0, 0.0], [0.0, 0.0, 0.0], [0.7, 0.2, 0.1], [0.05, 0.9, 0.05], [1.0], [0.2, 0.2, 0.6, 0.0, 0.0]]
out["confidence"] = [{"p": p, "choice": kevfiles.choice_confidence(p), "score": kevfiles.score_confidence(p)} for p in conf]

with open(sys.argv[1], "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=True)
    f.write("\n")
print("wrote", sys.argv[1], os.path.getsize(sys.argv[1]), "bytes")
