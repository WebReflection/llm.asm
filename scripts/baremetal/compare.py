#!/usr/bin/env python3
"""compare.py CHAT.json EXPECTED.txt -- exit 0 if the completion's content is,
byte for byte, what the Linux CLI printed (minus the CLI's final newline)."""
import json
import sys

j = json.load(open(sys.argv[1], encoding="utf-8"))
got = j["choices"][0]["message"]["content"].encode("utf-8")
want = open(sys.argv[2], "rb").read()
if want.endswith(b"\n"):
    want = want[:-1]
print("     usage", j["usage"], "finish", j["choices"][0]["finish_reason"])
if got != want:
    print("     got ", got[:300])
    print("     want", want[:300])
sys.exit(0 if got == want else 1)
