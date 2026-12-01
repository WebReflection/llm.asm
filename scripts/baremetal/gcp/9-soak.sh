#!/bin/sh
# 9-soak.sh [N] -- N requests (default 300), each on a connection of its own,
# against the running instance: /healthz, /v1/models without and with the
# token, a short chat completion, in turn. Every request has 15 s; a lost
# one is reported with its number and kind, and whether the time went into
# the handshake or into the answer. At the end the image's own
# counters (the "nic" member of /v1/internal/boot: frames, drops by reason,
# what the card driver saw) are printed and kept in out/soak-boot.json.
# Direct to an external address, or through an IAP tunnel, which adds its
# own delays and failures: for a verdict on the card run it with
# EXTERNAL_IP=1 at 3-launch.sh if the project allows, and in both queue
# formats.
. "$(dirname "$0")/config.sh"
need instance 3-launch.sh
N=${1:-300}
tunnel_open
trap tunnel_close EXIT
URL="$URL" TOKEN="$(get token)" N="$N" OUT="$OUT" python3 - <<'PY'
import http.client, json, os, sys, time, urllib.error, urllib.parse, urllib.request
url, token, n = os.environ["URL"], os.environ["TOKEN"], int(os.environ["N"])
auth = {"Authorization": "Bearer " + token}
body = json.dumps({"messages": [{"role": "user", "content": "soak"}], "max_tokens": 4}).encode()
kinds = [("healthz", "/healthz", {}, None, 200),
         ("models without the token", "/v1/models", {}, None, 401 if token else 200),
         ("models", "/v1/models", auth, None, 200),
         ("chat", "/v1/chat/completions", dict(auth, **{"Content-Type": "application/json"}), body, 200)]
u = urllib.parse.urlsplit(url)
lost, slow, t_all = [], 0, time.time()
for i in range(n):
    name, path, hdrs, data, want = kinds[i % len(kinds)]
    # where the time went: until the connection stood (the handshake), then
    # until the answer was read; and the local port, to find it in a capture
    t0 = time.time()
    t_conn, port, c = None, 0, http.client.HTTPConnection(u.hostname, u.port or 80, timeout=15)
    try:
        c.connect()
        t_conn = time.time() - t0
        port = c.sock.getsockname()[1]
        c.request("POST" if data else "GET", u.path + path, data, dict(hdrs, Connection="close"))
        r = c.getresponse()
        code = r.status
        r.read()
    except Exception as e:
        code = "%s" % (getattr(e, "reason", None) or e)
    finally:
        c.close()
    dt = time.time() - t0
    where = "no connection" if t_conn is None else "connected in %.1f s from port %d" % (t_conn, port)
    if code != want:
        lost.append((i, name, code, dt))
        print("LOST request %d (%s): %s after %.1f s (%s)" % (i, name, code, dt, where), flush=True)
    elif dt > 2:
        slow += 1
        print("slow request %d (%s): %.1f s (%s)" % (i, name, dt, where), flush=True)
print("%d requests in %.0f s: %d lost, %d slower than 2 s" % (n, time.time() - t_all, len(lost), slow))
try:
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/internal/boot", None, auth), timeout=15) as r:
        boot = json.loads(r.read())
    json.dump(boot, open(os.environ["OUT"] + "/soak-boot.json", "w"), indent=1)
    print("the image's counters: %s" % json.dumps(boot.get("nic", "(none in this image)")))
except Exception as e:
    print("no /v1/internal/boot: %s" % e)
sys.exit(1 if lost else 0)
PY
