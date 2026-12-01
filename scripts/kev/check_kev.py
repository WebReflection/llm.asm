#!/usr/bin/env python3
"""
check_kev.py -- checks of a Kev model on the engines and the server.

  check_kev.py engine --engine "CMD" --asmbin M.asmbin --head M.asmbin.kev
                      --rows REF.jsonl [--hidden DIR] [--limit N] [--dump FILE] [-t N] [-c CTX]
      Drives the engine's worker protocol itself: for every row of REF.jsonl
      (written by ref_kev.py: token ids, option and <decide> positions,
      logits) one POINT request with the row's token ids, the state as the
      prefix. Compares the returned hidden vectors with the reference's
      (--hidden DIR, from ref_kev.py --hidden) and the logits the head gives
      on them with the reference's logits. --dump writes the HIDDEN payloads
      (for comparing two engines byte for byte). --cli-check N: for the first
      N rows the engine also runs as a CLI on the row's token ids with
      --dump-all-logits, and the LM head applied here to every returned vector
      (embedding rows from the file, the vector quantized per block of 32 as
      the engines do) must give the CLI's logits at 256 ids: the vectors of a
      POINT are the ones the engine's ordinary forward pass computes.

      The engine and the numpy reference run the same quantized weights but
      add floats in another order; with int8 activations a difference of one
      ulp flips a rounding somewhere and spreads, so the two agree to about
      the quantization noise, not to float32 precision (ref_kev.py --perturb
      shows the reference against itself). The pass rule is therefore: every
      vector's cosine with the reference at least --min-cos, every logit
      within --tol-logit, and the same top option wherever the reference's
      top two logits are further apart than --tol-logit.

  check_kev.py server --url http://HOST:PORT --suite FILE.jsonl --out OUT.jsonl
                      [--golden rows.json] [--ref REF.jsonl] [--every K | --pick N | --index I,J] [--limit N]
      Posts suite records to /v1/systemone (with "logits": true) and records
      per question: the server's raw logits and answer, its token count and
      latency, Kev's recorded logits (--golden) and the reference's token
      count and logits (--ref). Appends to OUT.jsonl; questions already
      there are skipped.

  check_kev.py report OUT.jsonl [--temperature T]
      Agreement of the chosen option and the distribution of logit and
      probability differences against Kev's recorded logits and against the
      reference; accuracy against the labels.

python3 + numpy; `server` and `report` need no model files.
"""
import argparse
import json
import os
import shlex
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kevfiles  # noqa: E402
from ref_kev import AsmbinWeights, head_logits, read_sidecar  # noqa: E402

T_POINT, T_READY, T_DONE, T_ERROR, T_HIDDEN = 0x04, 0x81, 0x83, 0x84, 0x87
SEG_TOKENS, SEG_GROUP, SEG_MARK = 1, 4, 6


def read_exact(f, n):
    b = b""
    while len(b) < n:
        c = f.read(n - len(b))
        if not c:
            raise SystemExit("engine closed its output")
        b += c
    return b


def read_frame(f):
    n, ver, typ, _ = struct.unpack("<IBBH", read_exact(f, 8))
    return typ, read_exact(f, n)


def point_frame(prefix, parts):
    tok = lambda ids: struct.pack("<II", SEG_TOKENS, len(ids)) + struct.pack("<%dI" % len(ids), *ids)
    segs = [tok(prefix), struct.pack("<II", SEG_GROUP, 0)]
    for p in parts:
        segs += [tok(p), struct.pack("<II", SEG_MARK, 0)]
    payload = struct.pack("<IIQ", 0, len(segs), 0) + b"".join(segs)
    return struct.pack("<IBBH", len(payload), 1, T_POINT, 0) + payload


def cli_check(a, w, r, hv, marks):
    """LM head on the POINT vectors against the CLI's logits for the row -> worst |difference| / logit range"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        dump = os.path.join(td, "all.logits")
        cmd = shlex.split(a.engine) + ["-m", a.asmbin, "-t", str(a.threads), "-c", str(a.ctx), "-n", "1", "--tokens",
                                       ",".join(map(str, r["ids"])), "--dump-all-logits", dump]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lg = np.memmap(dump, dtype="<f4", mode="r").reshape(len(r["ids"]), -1)
        rng = np.random.default_rng(r["index"])
        worst = 0.0
        for v, m in zip(hv, marks):
            row = np.asarray(lg[m])
            ids = np.unique(np.concatenate([rng.integers(0, w.vocab, 254), [int(row.argmax()), int(row.argmin())]]))
            q, sc = w._parts(w.emb, ids)
            nb = w.dim // 32
            xb = v.reshape(nb, 32)
            amax = np.abs(xb).max(1)
            inv = np.where(amax > 0, np.float32(127.0) / np.where(amax > 0, amax, 1), 0).astype(np.float32)
            xq = np.rint(xb * inv[:, None]).astype(np.int32)
            dots = np.einsum("mbk,bk->mb", q.reshape(len(ids), nb, 32).astype(np.int32), xq)
            mine = (dots.astype(np.float32) * (sc * (amax / np.float32(127.0)).astype(np.float32)[None, :])).sum(1, dtype=np.float64)
            worst = max(worst, float(np.abs(mine - row[ids]).max() / (row.max() - row.min())))
        del lg
    return worst


def cmd_engine(a):
    head = read_sidecar(a.head)
    w = AsmbinWeights(a.asmbin) if a.cli_check else None
    rows = [json.loads(l) for l in open(a.rows)]
    if a.limit:
        rows = rows[:a.limit]
    argv = shlex.split(a.engine) + ["-m", a.asmbin, "-t", str(a.threads), "-c", str(a.ctx), "--worker"]
    t0 = time.time()
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    typ, pl = read_frame(p.stdout)
    if typ != T_READY:
        raise SystemExit("no READY frame")
    print(f"engine ready in {time.time() - t0:.1f} s: {argv}", flush=True)
    dump = open(a.dump, "wb") if a.dump else None
    qn, worst_v, worst_z, passes, secs, bad, low_cos, worst_cli, dzs = {}, 0.0, 0.0, 0, 0.0, 0, 1.0, 0.0, []
    for ri, r in enumerate(rows):
        ids, ns = r["ids"], r["n_state"]
        marks = r["opt_pos"] + [r["decide_pos"]]
        parts, at = [], ns
        for m in marks:
            parts.append(ids[at:m + 1])
            at = m + 1
        t1 = time.time()
        p.stdin.write(point_frame(ids[:ns], parts))
        p.stdin.flush()
        vecs = []
        while True:
            typ, pl = read_frame(p.stdout)
            if typ == T_HIDDEN:
                g, m, dim, pos = struct.unpack_from("<IIII", pl)
                if pos != marks[len(vecs)] or g != 0 or m != len(vecs):
                    raise SystemExit(f"row {r['index']}: HIDDEN frame for group {g} mark {m} position {pos}")
                vecs.append(np.frombuffer(pl, dtype="<f4", offset=16).astype(np.float32))
                if dump:
                    dump.write(pl)
            elif typ == T_DONE:
                done = struct.unpack("<IIIIQQII", pl)
                break
            elif typ == T_ERROR:
                raise SystemExit(f"row {r['index']}: engine ERROR {pl[8:].decode()}")
            else:
                raise SystemExit(f"unexpected frame 0x{typ:02x}")
        dt = time.time() - t1
        if done[0] != 7 or done[2] != len(ids) or len(vecs) != len(marks):
            raise SystemExit(f"row {r['index']}: DONE {done}")
        passes += len(ids)
        secs += dt
        hv = np.stack(vecs)
        z = head_logits(head, hv)
        dz = float(np.abs(z - np.asarray(r["logits"], np.float32)).max())
        msg = f"row {r['index']} {r['id']}: {len(ids)} passes {dt:.1f} s, logits max|d| vs reference {dz:.2e}"
        if a.hidden:
            k = qn.get(r["index"], 0)
            qn[r["index"]] = k + 1
            ref = np.load(os.path.join(a.hidden, f"{r['index']}-{k}.npy"))
            dv = float(np.abs(hv - ref).max() / np.abs(ref).max())
            cos = float(min((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)) for x, y in zip(hv.astype(np.float64), ref.astype(np.float64))))
            worst_v = max(worst_v, dv)
            low_cos = min(low_cos, cos)
            msg += f", vectors max|d|/max|ref| {dv:.2e}, lowest cosine {cos:.9f}"
        if ri < a.cli_check:
            c = cli_check(a, w, r, hv, marks)
            worst_cli = max(worst_cli, c)
            msg += f", LM head on the vectors vs the CLI's logits {c:.1e} of the range"
        worst_z = max(worst_z, dz)
        dzs.append(dz)
        ref = np.sort(np.asarray(r["logits"]))
        clear = len(ref) < 2 or ref[-1] - ref[-2] > a.tol_logit
        same = int(np.argmax(z)) == int(np.argmax(r["logits"]))
        bad += clear and not same
        print(msg + ("" if same else "  other top option" + ("" if clear else " (a near tie in the reference)")), flush=True)
    p.stdin.close()
    rc = p.wait()
    print(f"{len(rows)} rows, {passes} passes in {secs:.1f} s ({1000 * secs / max(passes, 1):.1f} ms per pass), "
          f"logit difference median {np.median(dzs):.3f} worst {worst_z:.3f}, worst vector difference {worst_v:.2e} of the "
          f"largest component, lowest cosine {low_cos:.6f}, {bad} rows with another top option outside a near tie, "
          f"engine exit {rc}")
    if a.cli_check:
        print(f"LM head on the returned vectors against the CLI's logits, {min(a.cli_check, len(rows))} rows: within "
              f"{worst_cli:.1e} of the logit range (tolerance {a.tol_cli:g})")
    ok = rc == 0 and worst_z <= a.tol_logit and bad == 0 and low_cos >= a.min_cos and worst_cli <= a.tol_cli
    print("PASS" if ok else "FAIL", f"(logit tolerance {a.tol_logit:g}, cosine at least {a.min_cos:g})")
    return 0 if ok else 1


def cmd_server(a):
    recs = [json.loads(l) for l in open(a.suite)]
    gold, ref = {}, {}
    if a.golden:
        for g in json.load(open(a.golden)):
            gold[(g["id"], g["question"])] = g
    if a.ref:
        for l in open(a.ref):
            r = json.loads(l)
            ref.setdefault(r["index"], {})[r["question"]] = r
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            done.add(json.loads(l)["index"])
    sel = range(len(recs))
    if a.index:
        sel = [int(x) for x in a.index.split(",")]
    elif a.every:
        sel = range(0, len(recs), a.every)
    elif a.pick:
        sel = range(min(a.pick, len(recs)))
    sel = [i for i in sel if i not in done]
    if a.limit:
        sel = sel[:a.limit]
    with open(a.out, "a") as out:
        for i in sel:
            rec = recs[i]
            body = {"state": rec["state"], "questions": rec["questions"], "logits": True}
            req = urllib.request.Request(a.url + "/v1/systemone", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=a.timeout) as resp:
                    ans = json.loads(resp.read())
            except urllib.error.HTTPError as e:
                print(f"{i}: HTTP {e.code} {e.read()[:200]!r}", flush=True)
                continue
            wall = time.time() - t0
            for qid, q in rec["questions"].items():
                keys = list(ans["logits"][qid])
                g = gold.get((rec["_meta"]["id"], qid))
                r = ref.get(i, {}).get(qid)
                row = dict(index=i, id=rec["_meta"]["id"], question=qid, type=q["type"], source=rec["_meta"]["source"],
                           variant=rec["_meta"]["variant"], label=kevfiles.label_index(q), keys=keys,
                           logits=[ans["logits"][qid][k] for k in keys], answer=ans["answers"][qid],
                           input_tokens=ans["usage"]["input_tokens"], latency_ms=ans["latency_ms"], wall_s=round(wall, 3),
                           n_questions=len(rec["questions"]))
                if g:
                    if g["keys"] != keys:
                        raise SystemExit(f"{i}: keys differ from the golden row")
                    row["golden_logits"] = g["logits"]
                if r:
                    row["ref_logits"], row["ref_tokens"] = r["logits"], len(r["ids"])
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{i} {row['id']} {qid}: {row['input_tokens']} tokens"
                      + (f" (reference {row['ref_tokens']})" if r else "") + f", {ans['latency_ms']:.0f} ms"
                      + (f", max|dz| vs Kev {np.abs(np.array(row['logits']) - np.array(g['logits'])).max():.3f}" if g else ""),
                      flush=True)
    return 0


def softmax(z, t=1.0):
    z = np.asarray(z, np.float64) / t
    e = np.exp(z - z.max())
    return e / e.sum()


def cmd_report(a):
    rows = [json.loads(l) for l in open(a.file)]
    n = len(rows)
    T = a.temperature
    print(f"{n} questions ({len(set(r['index'] for r in rows))} records); types: "
          + ", ".join(f"{t} {sum(r['type'] == t for r in rows)}" for t in ("choice", "noul", "score")))

    def versus(key, name):
        rs = [r for r in rows if key in r]
        if not rs:
            return
        dz = np.array([np.abs(np.array(r["logits"]) - np.array(r[key])).max() for r in rs])
        dp = np.array([np.abs(softmax(r["logits"], T) - softmax(r[key], T)).max() for r in rs])
        same = sum(int(np.argmax(r["logits"]) == np.argmax(r[key])) for r in rs)
        q = lambda v, p: float(np.percentile(v, p))
        print(f"against {name} ({len(rs)} questions): same top option {same} ({same / len(rs):.4f})")
        print(f"  max |logit difference| per question: median {q(dz, 50):.4f}  mean {dz.mean():.4f}  p90 {q(dz, 90):.4f}  "
              f"p99 {q(dz, 99):.4f}  max {dz.max():.4f}")
        print(f"  max |probability difference| at T = {T:g}: median {q(dp, 50):.5f}  mean {dp.mean():.5f}  p90 {q(dp, 90):.5f}  "
              f"p99 {q(dp, 99):.5f}  max {dp.max():.5f}")
        acc = lambda k, sub: sum(int(np.argmax(r[k]) == r["label"]) for r in sub) / max(len(sub), 1)
        clean = [r for r in rs if r.get("variant", "clean") == "clean"]
        brier = lambda k, sub: float(np.mean([((softmax(r[k], T) - np.eye(len(r[k]))[r["label"]]) ** 2).sum() for r in sub]))
        print(f"  accuracy, all {len(rs)}: here {acc('logits', rs):.4f}, {name} {acc(key, rs):.4f}; "
              f"clean variants ({len(clean)}): here {acc('logits', clean):.4f}, {name} {acc(key, clean):.4f}")
        print(f"  Brier at T = {T:g}, clean variants: here {brier('logits', clean):.4f}, {name} {brier(key, clean):.4f}")
        flips = [r for r in rs if int(np.argmax(r["logits"])) != int(np.argmax(r[key]))]
        for r in flips[:12]:
            z, g = np.array(r["logits"]), np.array(r[key])
            gs = np.sort(g)
            print(f"    other top option: {r['index']} {r['id']} ({r['type']}): {name}'s top two differ by {gs[-1] - gs[-2]:.3f}, "
                  f"max |dz| {np.abs(z - g).max():.3f}")

    versus("golden_logits", "Kev's recorded logits")
    versus("ref_logits", "the float32 reference")
    tk = [r for r in rows if "ref_tokens" in r]
    if tk:
        diff = [r for r in tk if r["ref_tokens"] != r["input_tokens"] and r["n_questions"] == 1]
        print(f"token counts: {len(tk) - len(diff)} of {len(tk)} equal to the reference tokenizer's"
              + ("; differ: " + ", ".join(f"{r['index']} ({r['input_tokens']} vs {r['ref_tokens']})" for r in diff[:10]) if diff else ""))
    lat = np.array([r["latency_ms"] for r in rows])
    toks = np.array([r["input_tokens"] for r in rows])
    print(f"engine time per request: median {np.median(lat):.0f} ms, mean {lat.mean():.0f} ms, max {lat.max():.0f} ms; "
          f"{toks.sum()} passes, {lat.sum() / toks.sum():.1f} ms per pass")
    return 0


def main():
    ap = argparse.ArgumentParser(description="checks of a Kev model on the engines and the server")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("engine")
    e.add_argument("--engine", required=True)
    e.add_argument("--asmbin", required=True)
    e.add_argument("--head", required=True)
    e.add_argument("--rows", required=True)
    e.add_argument("--hidden")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--dump")
    e.add_argument("-t", "--threads", type=int, default=2)
    e.add_argument("-c", "--ctx", type=int, default=2048)
    e.add_argument("--tol-logit", type=float, default=0.3)
    e.add_argument("--min-cos", type=float, default=0.999)
    e.add_argument("--cli-check", type=int, default=0)
    e.add_argument("--tol-cli", type=float, default=1e-5)
    s = sub.add_parser("server")
    s.add_argument("--url", required=True)
    s.add_argument("--suite", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--golden")
    s.add_argument("--ref")
    s.add_argument("--every", type=int)
    s.add_argument("--pick", type=int)
    s.add_argument("--index")
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--timeout", type=float, default=3600)
    r = sub.add_parser("report")
    r.add_argument("file")
    r.add_argument("--temperature", type=float, default=2.3510958125672174)
    a = ap.parse_args()
    return {"engine": cmd_engine, "server": cmd_server, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
