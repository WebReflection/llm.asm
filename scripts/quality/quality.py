#!/usr/bin/env python3
"""quality.py -- this engine against llama.cpp on the same GGUF file.

  quality.py run --gguf M.gguf --text wiki.test.raw --llama-perplexity BIN
                 --fast build/a64/fast/asm-llm [--exact build/a64/exact/asm-llm]
                 --work DIR --out M.json [--ctx 512] [--tokens 20480] [--exact-chunks 8]
                 [--budget SECONDS] [--threads N] [--run "qemu-aarch64 -cpu max"] [--cross-chunks 8]
  quality.py report --json results.json --md results.md M1.json M2.json ...
  quality.py score --bin ENGINE --gguf M.gguf --ids 1,2,3,... [--ctx 512]     ln p of every scored token

What `run` does for one model file:

1. llama.cpp's `llama-perplexity -m M -f TEXT -c CTX --chunks K --kl-divergence-base F`
   tokenizes the text, runs K = tokens / CTX chunks and writes F: the token
   ids and, for every scored position, the log-probabilities of the whole
   vocabulary as 16-bit steps (its own format, read by read_kld below). The
   chunking is llama.cpp's: chunk i is tokens [i*CTX, (i+1)*CTX), every chunk
   starts from an empty context, and the positions CTX/2 .. CTX-2 are scored
   (each predicts the next token; CTX/2 - 1 predictions per chunk, 255 at 512).
2. This engine gets the SAME token ids, read from F (so the tokenizer is
   llama.cpp's for both sides): one process per chunk,
   `asm-llm -m M --raw --tokens <ids> -n 1 -c CTX+8 --dump-all-logits FILE`,
   fast build over all chunks, exact build over the first --exact-chunks.
   If the file says tokenizer.ggml.add_bos_token, the first token of every
   chunk is replaced by the BOS id, as llama-perplexity does (Qwen files say
   false, so nothing is replaced).
3. Per pair of engines, over the positions both have: perplexity of each,
   top-1 agreement, |difference| of ln p of the reference token (mean, 99th
   percentile, largest), KL divergence over the whole vocabulary (mean,
   99th percentile, largest), in both directions.
4. For the first --cross-chunks chunks the fast build's logits are written
   in llama.cpp's format and `llama-perplexity --kl-divergence` compares the
   llama.cpp model with them; its "Mean KLD" and "Same top p" must agree
   with this script's numbers for the same chunks (KL(fast || llama.cpp)),
   which checks this script's arithmetic against llama.cpp's own tool.

The 16-bit steps of F: per position llama.cpp keeps ln p between the largest
and (largest - 16) in 65535 steps, so a decoded ln p is within 1.3e-4 of the
float value, and everything below (largest - 16) reads as that floor. A
reference token under the floor is left out of the ln p differences and
counted (`floor`); the KL sums skip terms with ln p <= -16 as llama.cpp's do.

--budget is wall-clock seconds for the model: llama.cpp gets at most 40% of
it (a run that is cut leaves the chunks it finished), this engine's chunks
stop when 80% is used (the exact build's when 75% is), the cross-check gets
what is left. A cut is reported (`chunks` below what was asked) and is not
an error.

Needs python3 + numpy. Nothing here talks to a network.
"""
import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

KLD_MAGIC = b"_logits_"
FLOOR = 16.0        # llama.cpp keeps ln p down to (largest - 16)


# ------------------------------------------------------------ llama.cpp's logits file
class Kld:
    """A --kl-divergence-base file: header, token ids, then per chunk [n_scored, nv] uint16."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(8) != KLD_MAGIC:
                raise ValueError("%s: not a llama.cpp logits file" % path)
            self.n_ctx, self.n_vocab, self.n_chunk_hdr = struct.unpack("<iii", f.read(12))
            self.tokens = np.frombuffer(f.read(4 * self.n_ctx * self.n_chunk_hdr), dtype="<i4")
            if len(self.tokens) != self.n_ctx * self.n_chunk_hdr:
                raise ValueError("%s: ends inside the token ids" % path)
        self.first = self.n_ctx // 2
        self.n_scored = self.n_ctx - 1 - self.first
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.data_off = 20 + 4 * len(self.tokens)
        self.chunk_bytes = self.n_scored * self.nv * 2
        # a run that was cut has fewer chunks than the header says
        self.n_chunk = min(self.n_chunk_hdr, (os.path.getsize(path) - self.data_off) // self.chunk_bytes)

    def chunk_tokens(self, i):
        return self.tokens[i * self.n_ctx:(i + 1) * self.n_ctx]

    def targets(self, i):
        t = self.chunk_tokens(i)
        return t[self.first + 1:self.first + 1 + self.n_scored]

    def chunk(self, i):
        """-> (ln p [n_scored, n_vocab] float32, at_floor [n_scored, n_vocab] bool)."""
        raw = np.fromfile(self.path, dtype="<u2", count=self.n_scored * self.nv,
                          offset=self.data_off + i * self.chunk_bytes).reshape(self.n_scored, self.nv)
        hdr = np.ascontiguousarray(raw[:, :4]).view("<f4")          # scale, min ln p
        q = raw[:, 4:4 + self.n_vocab]
        lp = q.astype(np.float32) * hdr[:, 0:1] + hdr[:, 1:2]
        return lp, q == 0


def kld_rows(logits):
    """float32 logits [n, n_vocab] -> the uint16 rows llama.cpp writes for them."""
    x = logits.astype(np.float32)
    n, V = x.shape
    nv = 2 * ((V + 1) // 2) + 4
    out = np.zeros((n, nv), dtype="<u2")
    mx = x.max(axis=1)
    mn = np.maximum(x.min(axis=1), mx - np.float32(FLOOR))
    lse = np.log(np.exp((x - mx[:, None]).astype(np.float32)).sum(axis=1, dtype=np.float64)).astype(np.float32)
    scale = ((mx - mn) / np.float32(65535.0)).astype(np.float32)
    hdr = np.stack([scale, (mn - mx - lse).astype(np.float32)], axis=1).astype("<f4")
    out[:, :4] = hdr.view("<u2")
    for r in range(n):
        if scale[r]:
            q = np.rint((np.float32(1) / scale[r]) * (x[r] - mn[r]))
            out[r, 4:4 + V] = np.where(x[r] > mn[r], q, 0).astype("<u2")
    return out


def write_kld_header(f, n_ctx, n_vocab, tokens):
    f.write(KLD_MAGIC + struct.pack("<iii", n_ctx, n_vocab, len(tokens) // n_ctx))
    f.write(np.asarray(tokens, dtype="<i4").tobytes())


# ------------------------------------------------------------ this engine
def engine_logits(binp, run, gguf, ids, threads=None, ctx=None, tmpdir=None, extra=()):
    """The engine's logits at every position of ids -> float32 [len(ids), vocab]."""
    path = os.path.join(tmpdir or "/tmp", "quality-%d.f32" % os.getpid())
    cmd = list(run) + [binp, "-m", gguf, "--raw", "--tokens", ",".join(str(int(t)) for t in ids), "-n", "1",
                       "-c", str(ctx or (len(ids) + 8)), "--dump-all-logits", path] + list(extra)
    if threads:
        cmd += ["-t", str(threads)]
    try:
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError("engine failed (%d): %s" % (r.returncode, r.stderr.decode("utf-8", "replace")[-500:]))
        a = np.fromfile(path, dtype=np.float32)
    finally:
        if os.path.exists(path):
            os.unlink(path)
    if len(a) == 0 or len(a) % len(ids):
        raise RuntimeError("engine wrote %d logits for %d tokens" % (len(a), len(ids)))
    return a.reshape(len(ids), -1)


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def chunk_ids(ids, add_bos, bos):
    ids = [int(t) for t in ids]
    if add_bos:
        ids[0] = bos
    return ids


def score(binp, run, gguf, ids, ctx=512, threads=None, add_bos=False, bos=0, tmpdir=None):
    """ln p of every scored token of ids, chunked as llama-perplexity does -> (positions, ln p)."""
    first, pos, out = ctx // 2, [], []
    for c in range(len(ids) // ctx):
        t = ids[c * ctx:(c + 1) * ctx]
        lp = log_softmax(engine_logits(binp, run, gguf, chunk_ids(t, add_bos, bos), threads, tmpdir=tmpdir)[first:ctx - 1])
        for k in range(ctx - 1 - first):
            pos.append(c * ctx + first + 1 + k)
            out.append(float(lp[k, int(t[first + 1 + k])]))
    return pos, out


def bos_rule(gguf):
    """(add_bos, bos id) as llama.cpp reads them from the file; a BPE vocabulary without the key adds none."""
    import gguf_to_asmbin as ga
    kv = ga.GGUF(gguf).kv
    return bool(kv.get("tokenizer.ggml.add_bos_token", False)), int(kv.get("tokenizer.ggml.bos_token_id", 0))


# ------------------------------------------------------------ statistics
class Side:
    """Perplexity of one engine on the reference tokens."""

    def __init__(self):
        self.nll, self.hit = [], 0

    def add(self, lp, tgt):
        self.nll.extend((-lp[np.arange(len(tgt)), tgt]).tolist())
        self.hit += int((lp.argmax(axis=1) == tgt).sum())

    def result(self):
        a = np.array(self.nll, dtype=np.float64)
        n = len(a)
        if n == 0:
            return {"tokens": 0}
        m = float(a.mean())
        err = math.sqrt(max(float((a * a).mean()) - m * m, 0.0) / (n - 1)) if n > 1 else 0.0
        return {"tokens": n, "ppl": math.exp(m), "ppl_err": err * math.exp(m), "mean_nll": m,
                "top1_text": self.hit / n}


class Pair:
    """Per-token agreement of two engines (a: the one named first)."""

    def __init__(self):
        self.dlp, self.kl_ab, self.kl_ba, self.same, self.n, self.floor = [], [], [], 0, 0, 0

    def add(self, la, lb, tgt, floor_a=None, floor_b=None):
        V = min(la.shape[1], lb.shape[1])
        la, lb = la[:, :V].astype(np.float64), lb[:, :V].astype(np.float64)
        idx = np.arange(len(tgt))
        ok = np.ones(len(tgt), dtype=bool)
        for fl in (floor_a, floor_b):
            if fl is not None:
                ok &= ~fl[idx, tgt]
        self.floor += int((~ok).sum())
        self.dlp.extend((lb[idx, tgt] - la[idx, tgt])[ok].tolist())
        d = la - lb
        self.kl_ab.extend(np.where(la > -FLOOR, np.exp(la) * d, 0.0).sum(axis=1).tolist())
        self.kl_ba.extend(np.where(lb > -FLOOR, np.exp(lb) * -d, 0.0).sum(axis=1).tolist())
        self.same += int((la.argmax(axis=1) == lb.argmax(axis=1)).sum())
        self.n += len(tgt)

    def result(self):
        if self.n == 0:
            return {"tokens": 0}
        d = np.array(self.dlp, dtype=np.float64)
        ad = np.abs(d)
        r = {"tokens": self.n, "top1_same": self.same / self.n, "floor": self.floor}
        if len(d):
            r.update({"dlp_mean": float(d.mean()), "dlp_abs_mean": float(ad.mean()),
                      "dlp_abs_p99": float(np.percentile(ad, 99)), "dlp_abs_max": float(ad.max())})
        for k, v in (("kl_ab", self.kl_ab), ("kl_ba", self.kl_ba)):
            v = np.array(v, dtype=np.float64)
            r.update({k + "_mean": float(v.mean()), k + "_p99": float(np.percentile(v, 99)), k + "_max": float(v.max())})
        return r


# ------------------------------------------------------------ llama.cpp runs
def run_llama(cmd, log, timeout):
    """Run llama-perplexity, keep its output in log -> (returncode or None when cut, seconds)."""
    t0 = time.time()
    with open(log, "wb") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = None
    return rc, time.time() - t0


def parse_ppl_log(text):
    """llama-perplexity's running estimates '[k]ppl,' and its final line."""
    run = {int(k): float(v) for k, v in re.findall(r"\[(\d+)\](\d+\.\d+),", text)}
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", text)
    return run, (float(m.group(1)), float(m.group(2))) if m else None


def parse_kld_log(text):
    out = {}
    for key, pat in (("kld_mean", r"Mean\s+KLD:\s+([-0-9.e]+)"), ("same_top", r"Same top p:\s+([0-9.]+)"),
                     ("ppl_q", r"Mean PPL\(Q\)\s+:\s+([0-9.]+)"), ("ppl_base", r"Mean PPL\(base\)\s+:\s+([0-9.]+)"),
                     ("kld_max", r"Maximum KLD:\s+([-0-9.e]+)")):
        m = re.search(pat, text)
        if m:
            out[key] = float(m.group(1))
    if "kld_mean" not in out:
        # under 100 scored tokens the tool prints no summary: the last line of its running table
        rows = re.findall(r"^\s*\d+\s+[0-9.]+ ±\s*[0-9.]+\s+[-0-9.]+ ±\s*[0-9.]+\s+([-0-9.]+) ±\s*[0-9.]+"
                          r"\s+[0-9.]+ ±\s*[0-9.]+ %\s+([0-9.]+) ±", text, re.M)
        if rows:
            out["kld_mean"], out["same_top"] = float(rows[-1][0]), float(rows[-1][1])
    if "same_top" in out:
        out["same_top"] /= 100.0
    return out


# ------------------------------------------------------------ run
def cmd_run(a):
    t_start = time.time()
    budget = a.budget if a.budget > 0 else float("inf")
    left = lambda: budget - (time.time() - t_start)             # noqa: E731
    used = lambda: (time.time() - t_start) / budget             # noqa: E731  (0 without a budget)
    run = a.run.split()
    os.makedirs(a.work, exist_ok=True)
    name = os.path.basename(a.gguf)
    stem = os.path.join(a.work, re.sub(r"\.gguf$", "", name))
    want = max(2, a.tokens // a.ctx)
    res = {"model": name, "bytes": os.path.getsize(a.gguf), "ctx": a.ctx, "chunks_asked": want,
           "tokenizer": "llama.cpp (ids read from its logits file)", "errors": []}

    def save():
        res["seconds"] = round(time.time() - t_start, 1)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)

    # 1. llama.cpp: tokens, perplexity, log-probabilities
    kld_path = stem + ".llama.kld"
    cmd = [a.llama_perplexity, "-m", a.gguf, "-f", a.text, "-c", str(a.ctx), "--chunks", str(want),
           "--kl-divergence-base", kld_path] + (["-t", str(a.threads)] if a.threads else []) + a.llama_arg
    rc, secs = run_llama(cmd, stem + ".llama.log", None if budget == float("inf") else 0.4 * budget)
    text = open(stem + ".llama.log", errors="replace").read()
    running, final = parse_ppl_log(text)
    res["llama"] = {"seconds": round(secs, 1), "cut": rc is None, "command": " ".join(cmd[1:])}
    if rc not in (0, None) or not os.path.exists(kld_path):
        res["errors"].append("llama-perplexity failed (%s): %s" % (rc, text[-400:]))
        save()
        return 1
    kld = Kld(kld_path)
    n = kld.n_chunk
    if n == 0:
        res["errors"].append("llama-perplexity finished no chunk in its share of the budget")
        save()
        return 1
    add_bos, bos = bos_rule(a.gguf)
    res.update({"n_vocab": kld.n_vocab, "scored_per_chunk": kld.n_scored, "add_bos": add_bos})
    res["llama"].update({"chunks": n, "ppl_printed_final": final,
                         "ppl_printed": running.get(n), "tokens_per_s": round(n * a.ctx / secs, 1)})

    # 2. this engine on the same ids; 3. statistics
    sides = {"llama": Side(), "fast": Side(), "exact": Side()}
    pairs = {"llama/fast": Pair(), "llama/exact": Pair(), "exact/fast": Pair(), "llama/fast@exact": Pair(),
             "llama/fast@cross": Pair()}
    n_exact = min(a.exact_chunks, n) if a.exact else 0
    ours_kld = stem + ".fast.kld"
    cross = a.cross_chunks > 0
    n_cross = 0
    done = {"fast": 0, "exact": 0}
    secs_eng = {"fast": 0.0, "exact": 0.0}
    kf = None
    if cross:
        kf = open(ours_kld, "wb")
    try:
        for i in range(n):
            if used() > 0.8 and done["fast"] >= 1:
                break
            ids = chunk_ids(kld.chunk_tokens(i), add_bos, bos)
            tgt = kld.targets(i).astype(np.int64)
            lp_l, fl_l = kld.chunk(i)
            t0 = time.time()
            raw_f = engine_logits(a.fast, run, a.gguf, ids, a.threads, tmpdir=a.work, extra=a.engine_arg)
            secs_eng["fast"] += time.time() - t0
            res["vocab_engine"] = int(raw_f.shape[1])
            rows = raw_f[kld.first:a.ctx - 1]
            if kf is not None and i < a.cross_chunks:
                if raw_f.shape[1] != kld.n_vocab:
                    kf.close()
                    kf, cross = None, False
                    res["errors"].append("cross-check skipped: the engine dumps %d logits per position, llama.cpp %d"
                                         % (raw_f.shape[1], kld.n_vocab))
                else:
                    if i == 0:
                        write_kld_header(kf, a.ctx, kld.n_vocab, kld.tokens[:n * a.ctx])
                    kf.write(kld_rows(rows).tobytes())
                    n_cross += 1
            lp_f = log_softmax(rows)
            del raw_f
            sides["fast"].add(lp_f, tgt)
            sides["llama"].add(lp_l, tgt)
            pairs["llama/fast"].add(lp_l, lp_f, tgt, floor_a=fl_l)
            if i < a.cross_chunks:
                pairs["llama/fast@cross"].add(lp_l, lp_f, tgt, floor_a=fl_l)
            done["fast"] += 1
            if i < n_exact and used() < 0.75:
                t0 = time.time()
                lp_e = log_softmax(engine_logits(a.exact, run, a.gguf, ids, a.threads, tmpdir=a.work,
                                                 extra=a.engine_arg)[kld.first:a.ctx - 1])
                secs_eng["exact"] += time.time() - t0
                sides["exact"].add(lp_e, tgt)
                pairs["llama/exact"].add(lp_l, lp_e, tgt, floor_a=fl_l)
                pairs["exact/fast"].add(lp_e, lp_f, tgt)
                pairs["llama/fast@exact"].add(lp_l, lp_f, tgt, floor_a=fl_l)
                done["exact"] += 1
            print("%s: chunk %d/%d, %.0f s" % (name, i + 1, n, time.time() - t_start), flush=True)
    except RuntimeError as e:
        res["errors"].append(str(e))
    finally:
        if kf is not None:
            kf.close()
    for k in ("fast", "exact"):
        r = sides[k].result()
        r.update({"chunks": done[k], "seconds": round(secs_eng[k], 1)})
        if done[k]:
            r["tokens_per_s"] = round(done[k] * a.ctx / secs_eng[k], 1)
        res[k] = r
    r = sides["llama"].result()
    res["llama"].update({"ppl_from_file": r.get("ppl"), "ppl_from_file_err": r.get("ppl_err"),
                         "top1_text": r.get("top1_text"), "tokens": r.get("tokens"),
                         "ppl_printed_at_fast_chunks": running.get(done["fast"]),
                         "ppl_printed_at_exact_chunks": running.get(done["exact"])})
    res["pairs"] = {k: p.result() for k, p in pairs.items()}

    # 4. llama.cpp's own comparison, base = the fast build's logits
    if cross and n_cross >= 1 and left() > 0:
        cmd = [a.llama_perplexity, "-m", a.gguf, "-c", str(a.ctx), "--kl-divergence-base", ours_kld,
               "--kl-divergence", "--chunks", str(n_cross)] + (["-t", str(a.threads)] if a.threads else []) + a.llama_arg
        rc, secs = run_llama(cmd, stem + ".cross.log", None if budget == float("inf") else max(left(), 60))
        got = parse_kld_log(open(stem + ".cross.log", errors="replace").read())
        mine = res["pairs"]["llama/fast@cross"]
        res["cross_check"] = {"chunks": n_cross, "seconds": round(secs, 1), "llama_tool": got,
                              "command": " ".join(cmd[1:]),
                              "this_script": {"kld_mean": mine.get("kl_ba_mean"), "same_top": mine.get("top1_same")}}
        if rc != 0 or "kld_mean" not in got:
            res["errors"].append("cross-check: llama-perplexity --kl-divergence %s"
                                 % ("was cut" if rc is None else "failed (%s)" % rc))
        else:
            res["cross_check"]["agree"] = bool(
                abs(got["kld_mean"] - mine["kl_ba_mean"]) <= 2e-4 + 0.02 * abs(mine["kl_ba_mean"])
                and abs(got["same_top"] - mine["top1_same"]) <= 2.0 / mine["tokens"] + 5e-6)
    if not a.keep:
        for p in (kld_path, ours_kld):
            if os.path.exists(p):
                os.unlink(p)
    save()
    print(json.dumps({k: res[k] for k in ("model", "seconds", "errors")}))
    return 0 if done["fast"] else 1


# ------------------------------------------------------------ report
def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def table(results):
    L = []
    L.append("| file | chunks (llama.cpp / fast / exact) | PPL llama.cpp | PPL fast | fast / llama.cpp "
             "| PPL llama.cpp, exact's chunks | PPL exact | exact / llama.cpp |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in results:
        ll, f, e = r.get("llama", {}), r.get("fast", {}), r.get("exact", {})
        base = ll.get("ppl_printed_at_fast_chunks")
        base_e = ll.get("ppl_printed_at_exact_chunks")
        L.append("| %s | %s / %s / %s | %s | %s ± %s | %s | %s | %s | %s |" % (
            r["model"], ll.get("chunks", "-"), f.get("chunks", "-"), e.get("chunks", "-"),
            fmt(base, ".4f"), fmt(f.get("ppl"), ".4f"), fmt(f.get("ppl_err"), ".3f"),
            fmt(f["ppl"] / base if f.get("ppl") and base else None, ".5f"),
            fmt(base_e, ".4f"), fmt(e.get("ppl"), ".4f"),
            fmt(e["ppl"] / base_e if e.get("ppl") and base_e else None, ".5f")))
    L.append("")
    L.append("| file | pair | tokens | top-1 same | mean abs d ln p | p99 | max | mean KL | p99 KL | max KL |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        for k in ("llama/fast", "llama/exact", "exact/fast"):
            p = r.get("pairs", {}).get(k, {})
            if not p.get("tokens"):
                continue
            L.append("| %s | %s | %d | %s%% | %s | %s | %s | %s | %s | %s |" % (
                r["model"], k.replace("llama", "llama.cpp").replace("/", " : "), p["tokens"],
                fmt(100 * p["top1_same"], ".2f"), fmt(p.get("dlp_abs_mean"), ".5f"), fmt(p.get("dlp_abs_p99"), ".4f"),
                fmt(p.get("dlp_abs_max"), ".4f"), fmt(p.get("kl_ab_mean"), ".6f"), fmt(p.get("kl_ab_p99"), ".5f"),
                fmt(p.get("kl_ab_max"), ".4f")))
    L.append("")
    L.append("| file | chunks | llama.cpp's own comparison: mean KLD, same top | this script, same chunks: KL(fast, llama.cpp), top-1 same | agree | s llama.cpp / fast / exact | notes |")
    L.append("|---|---|---|---|---|---|---|")
    for r in results:
        c = r.get("cross_check", {})
        g, m = c.get("llama_tool", {}), c.get("this_script", {})
        L.append("| %s | %s | %s, %s%% | %s, %s%% | %s | %s / %s / %s | %s |" % (
            r["model"], c.get("chunks", "-"), fmt(g.get("kld_mean"), ".6f"), fmt(100 * g["same_top"] if "same_top" in g else None, ".3f"),
            fmt(m.get("kld_mean"), ".6f"), fmt(100 * m["same_top"] if m.get("same_top") is not None else None, ".3f"),
            {True: "yes", False: "NO"}.get(c.get("agree"), "-"),
            fmt(r.get("llama", {}).get("seconds"), ".0f"), fmt(r.get("fast", {}).get("seconds"), ".0f"),
            fmt(r.get("exact", {}).get("seconds"), ".0f"),
            " ".join("; ".join(r.get("errors", [])).replace("|", "/").split())[:400]))
    return "\n".join(L) + "\n"


def cmd_report(a):
    results = []
    for p in a.files:
        with open(p) as f:
            results.append(json.load(f))
    meta = json.loads(a.meta) if a.meta else {}
    with open(a.json, "w") as f:
        json.dump({"meta": meta, "models": results}, f, indent=1)
    head = "# Quality against llama.cpp\n\n" + "".join("- %s: %s\n" % kv for kv in meta.items()) + "\n"
    with open(a.md, "w") as f:
        f.write(head + table(results))
    sys.stdout.write(head + table(results))
    return 0


def cmd_score(a):
    ids = [int(x) for x in a.ids.split(",")]
    add_bos, bos = bos_rule(a.gguf)
    pos, lp = score(a.bin, a.run.split(), a.gguf, ids, a.ctx, a.threads, add_bos, bos)
    for p, v in zip(pos, lp):
        print("%d %d %.6f" % (p, ids[p], v))
    if lp:
        print("ppl %.4f over %d tokens" % (math.exp(-sum(lp) / len(lp)), len(lp)))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--gguf", required=True)
    r.add_argument("--text", required=True)
    r.add_argument("--llama-perplexity", required=True)
    r.add_argument("--fast", required=True)
    r.add_argument("--exact")
    r.add_argument("--work", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--ctx", type=int, default=512)
    r.add_argument("--tokens", type=int, default=20480)
    r.add_argument("--exact-chunks", type=int, default=8)
    r.add_argument("--budget", type=float, default=0, help="seconds for this model; 0: no limit")
    r.add_argument("--threads", type=int, default=0, help="-t of both programs; 0: each one's default")
    r.add_argument("--run", default="", help="prefix of the engine's command line (an emulator)")
    r.add_argument("--cross-chunks", type=int, default=8, help="chunks of llama.cpp's own comparison; 0: none")
    r.add_argument("--keep", action="store_true", help="keep the logits files")
    r.add_argument("--llama-arg", action="append", default=[], help="one more llama-perplexity argument")
    r.add_argument("--engine-arg", action="append", default=[], help="one more engine argument")
    r.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("--json", required=True)
    p.add_argument("--md", required=True)
    p.add_argument("--meta", default="", help="a JSON object printed above the tables")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_report)
    s = sub.add_parser("score")
    s.add_argument("--bin", required=True)
    s.add_argument("--gguf", required=True)
    s.add_argument("--ids", required=True)
    s.add_argument("--ctx", type=int, default=512)
    s.add_argument("--threads", type=int, default=0)
    s.add_argument("--run", default="")
    s.set_defaults(fn=cmd_score)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
