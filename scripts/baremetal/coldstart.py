#!/usr/bin/env python3
"""
coldstart.py -- time how long an AMI takes to answer, from the workstation.

  launch   N fresh instances, one after another:
             run-instances -> state "running" -> first 200 from /healthz
             -> first completed chat completion
  restart  one instance, N times: stop, then
             start-instances -> "running" -> /healthz -> chat completion
           (the EBS-backed restart: what scale-to-zero costs). The stop is
           a plain stop-instances first, timed until "stopped"; if the
           instance is not stopped after --stop-timeout seconds it is
           forced, and the row says which it was (stop_kind, stop_s).
           With --reboots N the same instance then gets N reboot-instances
           calls: seconds until it stops answering, until /healthz answers
           from a new boot, and to a chat completion (rows of kind "reboot").
           Around every stop and reboot a connection waits on the image's
           GET /v1/internal/power/event, which the image answers with what it
           was asked and what it does about it (column "event"), and the
           serial console is polled while the instance still runs (its
           "power:" lines go to "console_power_lines", the full text to
           --console-out).
  bench    N chat completions of --tokens generated tokens against --url,
           wall time and tokens per second each
  url      only the /healthz and chat timing against --url (no EC2; used to
           test this script against a local QEMU guest)

EC2 calls go through the aws CLI (profile and region from the environment).
The time EC2 takes to report "running" is recorded separately, so that
provisioning is not counted as boot time. One CSV row per measurement.
Python 3 standard library only.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def now():
    return time.time()


def aws(*args):
    r = subprocess.run(["aws", "ec2"] + list(args) + ["--output", "json"], stdout=subprocess.PIPE, check=True)
    return json.loads(r.stdout) if r.stdout.strip() else {}


def http(url, token=None, body=None, timeout=2.0):
    req = urllib.request.Request(url, data=body)
    if token:
        req.add_header("Authorization", "Bearer " + token)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def chat_body(prompt, tokens):
    return json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": tokens}).encode()


def wait_state(iid, want, limit=900):
    """Poll until the instance is in state `want`; return (seconds waited, public ip)."""
    t0 = now()
    while now() - t0 < limit:
        inst = aws("describe-instances", "--instance-ids", iid)["Reservations"][0]["Instances"][0]
        if inst["State"]["Name"] == want:
            return now() - t0, inst.get("PublicIpAddress")
        time.sleep(0.5)
    raise RuntimeError("%s not %s after %d s" % (iid, want, limit))


def wait_answer(base, token, prompt, tokens, t0, limit=900, poll=0.15):
    """From t0: seconds to the first 200 from /healthz and to the first chat completion."""
    t_health = None
    while now() - t0 < limit:
        try:
            if http(base + "/healthz", timeout=1.0)[0] == 200:
                t_health = now() - t0
                break
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(poll)
    if t_health is None:
        raise RuntimeError("no /healthz from %s in %d s" % (base, limit))
    while now() - t0 < limit:
        try:
            st, data = http(base + "/v1/chat/completions", token, chat_body(prompt, tokens), timeout=600)
            if st == 200:
                return t_health, now() - t0, json.loads(data)["usage"]
        except urllib.error.HTTPError as e:      # 503 while the engine loads the model
            if e.code not in (502, 503):
                raise
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(poll)
    raise RuntimeError("no chat completion from %s in %d s" % (base, limit))


def image_figures(base, token):
    """Boot timings the bare-metal image reports itself (absent on Linux)."""
    try:
        st, data = http(base + "/v1/internal/boot", token, timeout=5)
        return json.loads(data)
    except Exception:
        return {}


class Watch(threading.Thread):
    """Waits on GET /v1/internal/power/event; .event is the image's answer, if one came."""

    def __init__(self, base, token):
        super().__init__(daemon=True)
        self.base, self.token, self.event, self.done = base, token, None, False
        self.start()

    def run(self):
        while not self.done:
            try:
                _, data = http(self.base + "/v1/internal/power/event", self.token, timeout=600)
                self.event = json.loads(data)
                return
            except urllib.error.HTTPError:      # no such route (Linux baseline, older image)
                return
            except (urllib.error.URLError, OSError, ValueError):
                time.sleep(0.3)                 # connection lost: wait again

    def result(self, wait=3.0):
        self.join(wait)
        self.done = True
        e = self.event
        return "%s -> %s" % (e.get("request"), e.get("action")) if e else ""


class Console(threading.Thread):
    """Polls the serial console while a stop or reboot is under way. get-console-output
    answers for a running or stopping instance and returns nothing once it is stopped,
    so the last non-empty copy is what counts."""

    def __init__(self, iid, every=2.0):
        super().__init__(daemon=True)
        self.iid, self.every, self.text, self.done = iid, every, "", False
        self.start()

    def run(self):
        while not self.done:
            try:
                r = subprocess.run(["aws", "ec2", "get-console-output", "--instance-id", self.iid, "--latest",
                                    "--query", "Output", "--output", "text"],
                                   stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30)
                out = r.stdout.decode("utf-8", "replace")
                if r.returncode == 0 and out.strip() not in ("", "None"):
                    self.text = out
            except (subprocess.SubprocessError, OSError):
                pass
            time.sleep(self.every)

    def finish(self, path, title):
        """Stop polling, append the text to `path`; return the image's "power:" lines."""
        self.done = True
        self.join(35)
        if path:
            with open(path, "a") as f:
                f.write("\n==== %s %s ====\n%s\n" % (self.iid, title, self.text or "(no console output)"))
        lines = [l.strip() for l in self.text.splitlines() if l.startswith("power:")]
        return " | ".join(lines)


def power_source(base, token):
    """Where the image gets its stop signal from (GET /v1/internal/power), as short text."""
    try:
        j = json.loads(http(base + "/v1/internal/power", token, timeout=5)[1])
    except Exception:
        return ""
    s = j.get("source", "")
    if "address" in j:
        s += " 0x%x" % j["address"]
    for k, name in (("power_button_pin", "power pin"), ("sleep_button_pin", "sleep pin")):
        if k in j:
            s += " %s %d" % (name, j[k])
    return s


def row(args, kind, i, t_run, t_health, t_chat, usage, fig):
    b = fig.get("boot_ms", {})
    return {"label": args.label, "type": args.type, "kind": kind, "run": i,
            "to_running_s": "%.2f" % t_run, "to_healthz_s": "%.2f" % t_health,
            "to_first_completion_s": "%.2f" % t_chat,
            "healthz_after_running_s": "%.2f" % (t_health - t_run),
            "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "image_model_loaded_ms": b.get("model_loaded", ""), "image_listening_ms": b.get("listening", ""),
            "image_first_done_ms": b.get("first_done", ""),
            "image_in_use_besides_payload": fig.get("memory_bytes", {}).get("in_use_besides_payload", ""),
            "image_payload": fig.get("memory_bytes", {}).get("payload", ""),
            "image_loaded": fig.get("memory_bytes", {}).get("loaded", ""),
            "image_model_read_ms": fig.get("model_read_ms", ""), "image_model_load_ms": fig.get("model_load_ms", "")}


def run_instance(args):
    cmd = ["run-instances", "--image-id", args.ami, "--instance-type", args.type,
           "--security-group-ids", args.sg, "--associate-public-ip-address",
           "--tag-specifications", "ResourceType=instance,Tags=[{Key=Name,Value=%s}]" % args.tag]
    if args.profile_arn:
        cmd += ["--iam-instance-profile", "Arn=" + args.profile_arn]
    return aws(*cmd)["Instances"][0]["InstanceId"]


def terminate(iid):
    aws("terminate-instances", "--instance-ids", iid)


def cmd_launch(args, w):
    for i in range(1, args.n + 1):
        t0 = now()
        iid = run_instance(args)
        try:
            t_run, ip = wait_state(iid, "running")
            base = "http://%s:%d" % (ip, args.port)
            t_health, t_chat, usage = wait_answer(base, args.token, args.prompt, args.tokens, t0)
            w.writerow(row(args, "launch", i, t_run, t_health, t_chat, usage, image_figures(base, args.token)))
            print("launch %d: running %.1f s, /healthz %.1f s, first completion %.1f s" % (i, t_run, t_health, t_chat))
        finally:
            terminate(iid)


def stop(args, iid):
    """Stop the instance; return (seconds until "stopped", "plain" or "forced")."""
    t0 = now()
    if not args.force_stop:
        aws("stop-instances", "--instance-ids", iid)
        try:
            wait_state(iid, "stopped", args.stop_timeout)
            return now() - t0, "plain"
        except RuntimeError:
            print("not stopped after %d s: forcing" % args.stop_timeout)
    aws("stop-instances", "--instance-ids", iid, "--force")
    wait_state(iid, "stopped", 1800)
    return now() - t0, "forced"


def probe(base, token):
    """(answers /healthz, the image's uptime in ms or None)."""
    try:
        if http(base + "/healthz", timeout=1.0)[0] != 200:
            return False, None
    except (urllib.error.URLError, OSError):
        return False, None
    try:
        return True, json.loads(http(base + "/v1/internal/boot", token, timeout=2.0)[1]).get("uptime_ms")
    except Exception:
        return True, None


def reboot(args, iid, base):
    """reboot-instances, then watch the instance go away and come back.
    Returns (seconds until it stopped answering or None, seconds until /healthz answered from
    a new boot or None, what happened, base URL afterwards)."""
    t0 = now()
    aws("reboot-instances", "--instance-ids", iid)
    t_down = t_up = None
    what = "rebooted"
    checked = t0
    while now() - t0 < args.reboot_timeout:
        ok, up_ms = probe(base, args.token)
        t = now() - t0
        if not ok:
            if t_down is None:
                t_down = t
        elif t_down is not None or (up_ms is not None and up_ms < t * 1000 - 500):
            t_up = t                    # answers again, or answers from a boot younger than the request
            break
        if now() - checked > 5:         # a power-off that EC2 took as a stop: start it again
            checked = now()
            inst = aws("describe-instances", "--instance-ids", iid)["Reservations"][0]["Instances"][0]
            if inst["State"]["Name"] == "stopped":
                what = "stopped by the request, started again"
                aws("start-instances", "--instance-ids", iid)
                _, ip = wait_state(iid, "running")
                base = "http://%s:%d" % (ip, args.port)
        time.sleep(0.2)
    if t_up is None:
        what = "never went away" if t_down is None else "did not come back"
    return t_down, t_up, what, base


def cmd_restart(args, w):
    iid = run_instance(args)
    try:
        _, ip = wait_state(iid, "running")
        base = "http://%s:%d" % (ip, args.port)
        wait_answer(base, args.token, args.prompt, args.tokens, now())
        for i in range(1, args.n + 1):
            src = power_source(base, args.token)
            watch, console = Watch(base, args.token), Console(iid)
            time.sleep(1.0)             # the waiting connection is in place
            t_stop, how = stop(args, iid)
            event = watch.result()
            seen = console.finish(args.console_out, "stop %d" % i)
            print("stop %d: %s, stopped after %.1f s; image: %s; console: %s" %
                  (i, how, t_stop, event or "no event", seen or "no power: lines"))
            t0 = now()
            aws("start-instances", "--instance-ids", iid)
            t_run, ip = wait_state(iid, "running")
            base = "http://%s:%d" % (ip, args.port)
            t_health, t_chat, usage = wait_answer(base, args.token, args.prompt, args.tokens, t0)
            r = row(args, "restart", i, t_run, t_health, t_chat, usage, image_figures(base, args.token))
            r.update(stop_s="%.2f" % t_stop, stop_kind=how, power_source=src, event=event, console_power_lines=seen)
            w.writerow(r)
            print("restart %d: running %.1f s, /healthz %.1f s, first completion %.1f s" % (i, t_run, t_health, t_chat))
        for i in range(1, args.reboots + 1):
            src = power_source(base, args.token)
            watch, console = Watch(base, args.token), Console(iid)
            time.sleep(1.0)
            t0 = now()
            t_down, t_up, what, base = reboot(args, iid, base)
            event = watch.result()
            r = {"label": args.label, "type": args.type, "kind": "reboot", "run": i, "power_source": src,
                 "event": event, "result": what, "down_after_s": "" if t_down is None else "%.2f" % t_down,
                 "to_healthz_s": "" if t_up is None else "%.2f" % t_up}
            if t_up is not None:
                _, t_chat, usage = wait_answer(base, args.token, args.prompt, args.tokens, t0)
                fig = image_figures(base, args.token).get("boot_ms", {})
                r.update(to_first_completion_s="%.2f" % t_chat, prompt_tokens=usage["prompt_tokens"],
                         completion_tokens=usage["completion_tokens"], image_listening_ms=fig.get("listening", ""))
            r["console_power_lines"] = seen = console.finish(args.console_out, "reboot %d" % i)
            w.writerow(r)
            print("reboot %d: %s; gone after %s s, /healthz again after %s s; image: %s; console: %s" %
                  (i, what, r["down_after_s"] or "-", r["to_healthz_s"] or "-", event or "no event",
                   seen or "no power: lines"))
            if t_up is None:
                break
    finally:
        terminate(iid)


def cmd_url(args, w):
    t0 = now()
    t_health, t_chat, usage = wait_answer(args.url, args.token, args.prompt, args.tokens, t0, limit=args.limit)
    w.writerow(row(args, "url", 1, 0.0, t_health, t_chat, usage, image_figures(args.url, args.token)))
    print("url: /healthz %.2f s, first completion %.2f s" % (t_health, t_chat))


def cmd_bench(args, w):
    fig = image_figures(args.url, args.token)
    for i in range(1, args.n + 1):
        t0 = now()
        st, data = http(args.url + "/v1/chat/completions", args.token, chat_body(args.prompt, args.tokens), timeout=900)
        dt = now() - t0
        u = json.loads(data)["usage"]
        w.writerow({"label": args.label, "type": args.type, "kind": "bench", "run": i,
                    "to_first_completion_s": "%.3f" % dt, "prompt_tokens": u["prompt_tokens"],
                    "completion_tokens": u["completion_tokens"],
                    "tokens_per_s_end_to_end": "%.1f" % ((u["prompt_tokens"] + u["completion_tokens"]) / dt),
                    "threads": fig.get("threads", args.threads or "")})
        print("bench %d: %d + %d tokens in %.3f s" % (i, u["prompt_tokens"], u["completion_tokens"], dt))


FIELDS = ["label", "type", "kind", "run", "to_running_s", "to_healthz_s", "to_first_completion_s",
          "healthz_after_running_s", "prompt_tokens", "completion_tokens", "tokens_per_s_end_to_end", "threads",
          "image_model_loaded_ms", "image_listening_ms", "image_first_done_ms", "image_in_use_besides_payload",
          "stop_s", "stop_kind", "power_source", "event", "console_power_lines", "down_after_s", "result",
          "image_payload", "image_loaded", "image_model_read_ms", "image_model_load_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["launch", "restart", "bench", "url"])
    ap.add_argument("--label", default="baremetal")
    ap.add_argument("--type", default="")
    ap.add_argument("--ami")
    ap.add_argument("--sg")
    ap.add_argument("--profile-arn", default="", help="instance profile for the instances (optional)")
    ap.add_argument("--tag", default="llm-asm-coldstart")
    ap.add_argument("--url", help="bench / url: http://host:port")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--token", default=os.environ.get("TOKEN", ""))
    ap.add_argument("--prompt", default="Explain how a CPU cache works in 3 concise sentences.")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--threads", default="")
    ap.add_argument("-n", type=int, default=3)
    ap.add_argument("--limit", type=int, default=900)
    ap.add_argument("--force-stop", action="store_true", help="restart: do not try a plain stop first")
    ap.add_argument("--stop-timeout", type=int, default=120,
                    help="restart: seconds a plain stop may take before it is forced")
    ap.add_argument("--console-out", help="restart: append the serial console seen around each stop and reboot")
    ap.add_argument("--reboots", type=int, default=0, help="restart: then this many reboot-instances cycles")
    ap.add_argument("--reboot-timeout", type=int, default=420,
                    help="restart: seconds to wait for a reboot to happen and come back")
    ap.add_argument("--csv", required=True, help="appended to; header written when new")
    args = ap.parse_args()
    new = not os.path.exists(args.csv)
    if not new:                                 # a file with other columns is kept aside
        with open(args.csv, newline="") as f:
            if next(csv.reader(f), None) != FIELDS:
                os.rename(args.csv, "%s.%d.old" % (args.csv, int(now())))
                new = True
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        if new:
            w.writeheader()
        {"launch": cmd_launch, "restart": cmd_restart, "bench": cmd_bench, "url": cmd_url}[args.cmd](args, w)


if __name__ == "__main__":
    main()
