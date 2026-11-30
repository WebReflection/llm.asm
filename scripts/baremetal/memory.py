#!/usr/bin/env python3
"""memory.py LINUX_MEMINFO BAREMETAL_BOOT_JSON -- memory in use on each side.

Linux: MemTotal - MemAvailable of the whole system (it includes the page
cache holding the model file, the small service that publishes this snapshot,
and everything else the OS runs), and the resident size of the server and the
engine. Bare metal: what the image reports at /v1/internal/boot.
"""
import json
import os
import sys

MIB = 1 << 20
if os.path.exists(sys.argv[1]) and os.path.getsize(sys.argv[1]):
    head, _, procs = open(sys.argv[1]).read().partition("---")
    kb = {}
    for line in head.splitlines():
        k, _, v = line.partition(":")
        if v.strip():
            kb[k] = int(v.split()[0])
    used = kb["MemTotal"] - kb["MemAvailable"]
    print("linux:      %d MiB in use of %d MiB (MemTotal - MemAvailable; page cache %d MiB)"
          % (used * 1024 // MIB, kb["MemTotal"] * 1024 // MIB, kb.get("Cached", 0) * 1024 // MIB))
    for line in procs.split("\n"):
        f = line.split()
        if len(f) == 2:
            print("            %-8s resident %d MiB" % (f[1], int(f[0]) * 1024 // MIB))
else:
    print("linux:      no snapshot")
if len(sys.argv) > 2 and os.path.exists(sys.argv[2]) and os.path.getsize(sys.argv[2]):
    j = json.load(open(sys.argv[2]))
    m = j["memory_bytes"]
    loaded = m.get("loaded", 0)         # the engine's load step (absent in older images)
    print("bare metal: %d MiB in all: payload %d MiB + loaded %d MiB + %d MiB besides them "
          "(engine %d MiB, page tables %d MiB); %d MiB free; threads %d"
          % ((m["payload"] + loaded + m["in_use_besides_payload"]) // MIB, m["payload"] // MIB, loaded // MIB,
             m["in_use_besides_payload"] // MIB, m["engine"] // MIB, m["page_tables"] // MIB, m["free"] // MIB,
             j["threads"]))
    if "model_read_ms" in j:
        print("            model file %d MiB, read in %d ms inside the firmware, load step %d ms"
              % (j["model_file_bytes"] // MIB, j["model_read_ms"], j["model_load_ms"]))
else:
    print("bare metal: no /v1/internal/boot snapshot (run 7-coldstart.sh on the same type)")
