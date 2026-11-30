#!/usr/bin/env python3
"""stoptest.py -- what 7-stop-test.sh runs: "az vm stop", "az vm start" and
"az vm restart" against one VM, each stop and restart watched from three
sides: a connection waiting on the image's GET /v1/internal/power/event
(answered by the image when it is asked to stop or restart), /healthz polled
every quarter second, and the serial log polled while the VM still runs.
Python 3 standard library and the az CLI (AZURE_CONFIG_DIR from the
environment)."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def http(url, token=None, timeout=5.0):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def healthy(base, timeout=2.0):
    try:
        return http(base + "/healthz", timeout=timeout)[0] == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


class Event(threading.Thread):
    """Waits on /v1/internal/power/event; .event is the image's answer, if one came."""

    def __init__(self, base, token):
        super().__init__(daemon=True)
        self.base, self.token, self.event, self.at, self.error, self.done = base, token, None, None, "", False
        self.start()

    def run(self):
        while not self.done:
            try:
                _, data = http(self.base + "/v1/internal/power/event", self.token, timeout=900)
                self.event, self.at = json.loads(data), time.time()
                return
            except urllib.error.HTTPError as e:     # no such route, or the token is wrong
                self.error = "HTTP %d" % e.code
                return
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(0.3)                     # connection lost: wait again


class Health(threading.Thread):
    """.down: when /healthz stopped answering (two misses in a row)."""

    def __init__(self, base):
        super().__init__(daemon=True)
        self.base, self.down, self.done = base, None, False
        self.start()

    def run(self):
        miss = None
        while not self.done and self.down is None:
            if healthy(self.base, 1.0):
                miss = None
            elif miss is None:
                miss = time.time()
            else:
                self.down = miss
            time.sleep(0.25)


class Serial(threading.Thread):
    """Keeps every distinct non-empty copy of the serial log: Azure starts it again at a boot."""

    def __init__(self, az, every=3.0):
        super().__init__(daemon=True)
        self.az, self.every, self.copies, self.done = az, every, [], False
        self.start()

    def run(self):
        while not self.done:
            text = self.az("vm", "boot-diagnostics", "get-boot-log", check=False)
            if text.strip() and (not self.copies or self.copies[-1] != text):
                self.copies.append(text)
            time.sleep(self.every)

    def power_lines(self):
        seen = []
        for c in self.copies:
            for line in c.splitlines():
                line = line.strip()
                if line.startswith("power:") and line not in seen:
                    seen.append(line)
        return seen


def main():
    ap = argparse.ArgumentParser()
    for a in ("subscription", "group", "vm", "url", "token", "out"):
        ap.add_argument("--" + a, required=True)
    args = ap.parse_args()

    def az(*words, check=True):
        cmd = ["az"] + list(words) + ["-g", args.group, "-n", args.vm, "--subscription", args.subscription, "--only-show-errors"]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if check and r.returncode:
            sys.exit("az %s failed: %s" % (" ".join(words), r.stderr.strip()))
        return r.stdout

    def save(name, text):
        with open(os.path.join(args.out, "stop-console-%s-%s.txt" % (args.vm, name)), "w") as f:
            f.write(text)

    def wait_up(limit=300):
        t = time.time()
        while time.time() - t < limit:
            if healthy(args.url):
                return time.time() - t
            time.sleep(0.5)
        sys.exit("no answer from %s/healthz in %d s" % (args.url, limit))

    def state():
        j = json.loads(az("vm", "get-instance-view", "-o", "json"))
        return ", ".join(s["code"] for s in j["instanceView"]["statuses"] if s["code"].startswith("PowerState"))

    wait_up()
    before = json.loads(http(args.url + "/v1/internal/power", args.token)[1])
    print("image's stop source: %s" % json.dumps(before))
    save("before", az("vm", "boot-diagnostics", "get-boot-log", check=False))
    results = []
    for verb in ("stop", "restart"):
        ev, hp, sr = Event(args.url, args.token), Health(args.url), Serial(az)
        time.sleep(1.0)                             # the waiter's request is in before az starts
        t0 = time.time()
        az("vm", verb, "-o", "none")
        t_az = time.time() - t0
        ev.join(5.0)
        for t in (ev, hp, sr):
            t.done = True
        r = dict(verb=verb, az_returned_s=round(t_az, 1), power_state=state(),
                 stopped_answering_s=round(hp.down - t0, 1) if hp.down else None,
                 event=ev.event, event_after_s=round(ev.at - t0, 1) if ev.at else None, event_error=ev.error,
                 serial_power_lines=sr.power_lines())
        save(verb, "\n\n==== next copy ====\n\n".join(sr.copies))
        if verb == "stop":
            t1 = time.time()
            az("vm", "start", "-o", "none")
            r["start_returned_s"] = round(time.time() - t1, 1)
        r["healthz_again_s"] = round(wait_up(), 1)
        results.append(r)
        if ev.event:
            verdict = "image saw the request: %s -> %s, %.1f s after az started" % (
                ev.event.get("request"), ev.event.get("action"), r["event_after_s"])
        elif ev.error:
            verdict = "undecided: the event route answered %s" % ev.error
        else:
            verdict = "no event: forced (the VM went away without the image being told)"
        print("az vm %-7s %s" % (verb, verdict))
        print("    /healthz stopped answering after %s s; az returned after %.1f s; %s; serial log power lines: %s"
              % (r["stopped_answering_s"], t_az, r["power_state"], r["serial_power_lines"] or "none"))
    save("after", az("vm", "boot-diagnostics", "get-boot-log", check=False))
    with open(os.path.join(args.out, "stop-test-%s.json" % args.vm), "w") as f:
        json.dump(dict(source=before, results=results), f, indent=1)
    sys.exit(0 if all(r["event"] for r in results) else 1)


if __name__ == "__main__":
    main()
