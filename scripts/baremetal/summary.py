#!/usr/bin/env python3
"""summary.py CSV... -- medians of the coldstart.py measurements, one line per
(label, instance type, kind)."""
import csv
import statistics
import sys

rows = []
for path in sys.argv[1:]:
    with open(path, newline="") as f:
        rows += list(csv.DictReader(f))
groups = {}
for r in rows:
    groups.setdefault((r["label"], r["type"], r["kind"]), []).append(r)


def med(rs, key):
    v = [float(r[key]) for r in rs if r.get(key) not in ("", None)]
    return "%.2f" % statistics.median(v) if v else "-"


for (label, typ, kind), rs in sorted(groups.items()):
    if kind == "reboot":
        print("%-10s %-14s reboot   n=%d  median: gone after %s s, /healthz again after %s s, first completion %s s; %s"
              % (label, typ, len(rs), med(rs, "down_after_s"), med(rs, "to_healthz_s"),
                 med(rs, "to_first_completion_s"),
                 "; ".join(sorted({"%s (image: %s)" % (r.get("result"), r.get("event") or "no event") for r in rs}))))
    elif kind == "bench":
        print("%-10s %-14s bench    n=%d  median %s s per request, %s tokens/s end to end, threads %s"
              % (label, typ, len(rs), med(rs, "to_first_completion_s"), med(rs, "tokens_per_s_end_to_end"),
                 rs[0].get("threads") or "?"))
    else:
        print("%-10s %-14s %-8s n=%d  median: running %s s, /healthz %s s (%s s after running), "
              "first completion %s s; image says listening at %s ms"
              % (label, typ, kind, len(rs), med(rs, "to_running_s"), med(rs, "to_healthz_s"),
                 med(rs, "healthz_after_running_s"), med(rs, "to_first_completion_s"), med(rs, "image_listening_ms")))
        if kind == "restart" and any(r.get("stop_kind") for r in rs):
            plain = [r for r in rs if r.get("stop_kind") == "plain"]
            print("%-10s %-14s stop     %d of %d stopped without --force, median %s s to \"stopped\""
                  " (all stops: %s s); image: %s; source: %s"
                  % (label, typ, len(plain), len(rs), med(plain, "stop_s"), med(rs, "stop_s"),
                     ", ".join(sorted({r.get("event") or "no event" for r in rs})),
                     ", ".join(sorted({r.get("power_source") or "?" for r in rs}))))
