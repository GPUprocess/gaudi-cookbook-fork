#!/usr/bin/env python3
"""GLM-5.3-Flash Session-3 bench harness (P1 pre-warm protocol, S2026-12-20-03).

Extends /data/glm53/bench_baseline.py (Session-2 tool, md5 8449996c3dfb41929a84d6c42c8e6983).
Modes:
  legacy   - identical pass sequence to bench_baseline.py (Session-2 series reproducibility)
  prewarm  - DISCARDED all-lane pre-warm (bs 1/8/16) BEFORE the measured lanes
  isolate8 - @8 lane FIRST on a fresh boot (lane-order isolation arm)
All modes: per-pass raw observations, per-request completion tokens, hl-smi instrument
sweeps around every measured pass. Stdlib + requests only. RESULTS_JSON on stdout.
"""
import json
import statistics
import subprocess
import sys
import threading
import time

import requests

BASE = "http://localhost:8000/v1/chat/completions"
MODEL = "zai-org/GLM-5.3-Flash"
SLEEP = 3.0
HLSMI_FIELDS = ("timestamp,temperature.aip,utilization.aip,utilization.memory,"
                "memory.used,power.draw,stats.violation.power,stats.violation.thermal,"
                "clocks.current.soc")

out = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"),
       "harness": "bench_s3.py",
       "mode": sys.argv[1] if len(sys.argv) > 1 else "prewarm"}


def hlsmi():
    """One hl-smi sweep over all 8 cards; returns parsed rows (or an error row)."""
    try:
        r = subprocess.run(
            ["hl-smi", "-Q", HLSMI_FIELDS, "-f", "csv,noheader"],
            capture_output=True, text=True, timeout=30)
        rows = []
        for line in r.stdout.strip().splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 9:
                continue
            rows.append({"temp_c": p[1], "aip_pct": p[2], "hbm_bw_pct": p[3],
                         "hbm_used_mib": p[4], "power_w": p[5],
                         "viol_power_nsec": p[6], "viol_thermal_nsec": p[7],
                         "clock_mhz": p[8]})
        return rows
    except Exception as exc:  # noqa: BLE001 - instrument failures must not kill a pass
        return [{"error": str(exc)}]


def mid_sweep_async():
    """Fire hl-smi as a non-blocking child; return (handle, reader-thread).

    Used INSIDE the timed window so the sweep itself does not add wall time.
    """
    proc = subprocess.Popen(
        ["hl-smi", "-Q", HLSMI_FIELDS, "-f", "csv,noheader"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    holder = {}

    def reader():
        holder["lines"] = [l.strip() for l in proc.stdout if l.strip()]
        proc.wait(timeout=60)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    return proc, th, holder


def chat(messages, max_tokens=256, temperature=0.0, stream=False, timeout=600):
    return requests.post(BASE, json={
        "model": MODEL, "messages": messages, "max_tokens": max_tokens,
        "temperature": temperature, "stream": stream,
        "chat_template_kwargs": {"reasoning_effort": "low"},
    }, stream=stream, timeout=timeout)


def one_decode(i, results):
    t0 = time.time()
    r = chat([{"role": "user", "content": f"Count from 1 to 200. Request {i}."}],
             max_tokens=256)
    dt = time.time() - t0
    u = r.json().get("usage", {})
    results[i] = {"compl_tokens": u.get("completion_tokens"),
                  "prompt_tokens": u.get("prompt_tokens"),
                  "elapsed": round(dt, 3),
                  "tok_s": round((u.get("completion_tokens") or 0) / dt, 2)}


def run_decode(tag, n, sweep=True):
    """One measured pass of n decode streams: raw rows + pre/mid/post instruments.

    The mid-decode sweep runs as a detached child inside the timed window (the
    Session-2 "69% HBM util" style reading), converted to GB/s offline via the
    2450 GB/s HL-225 aggregate figure.
    """
    pre = hlsmi() if sweep else None
    results = {}
    threads = [threading.Thread(target=one_decode, args=(i, results)) for i in range(n)]
    t0 = time.time()
    for t in threads:
        t.start()
    mid = None
    if sweep and n > 1:
        time.sleep(min(2.0, 0.25 * n))
        proc, th, holder = mid_sweep_async()
        mid_handle = (proc, th, holder)
    else:
        mid_handle = None
    for t in threads:
        t.join()
    wall = time.time() - t0
    if mid_handle is not None:
        proc, th, holder = mid_handle
        th.join(timeout=65)
        mid = holder.get("lines")
    runs = list(results.values())
    tot = sum(r["compl_tokens"] or 0 for r in runs)
    per = [r["tok_s"] for r in runs if r["tok_s"]]
    post = hlsmi() if sweep else None
    out[tag] = {"streams": n, "wall_s": round(wall, 2),
                "aggregate_tok_s": round(tot / wall, 1),
                "per_stream_median": round(statistics.median(per), 2) if per else None,
                "per_stream_min": round(min(per), 2) if per else None,
                "per_stream_max": round(max(per), 2) if per else None,
                "compl_tokens": [r["compl_tokens"] for r in runs],
                "prompt_tokens_set": sorted(set(str(r["prompt_tokens"]) for r in runs)),
                "mid_sweep": mid, "pre_sweep": pre, "post_sweep": post}
    print(tag, json.dumps(out[tag]), flush=True)


def ttft(tag, approx_tokens):
    """TTFT lane (stream first-token latency + usage from a non-stream sibling)."""
    pad = "Read and remember this paragraph for later. " * 2  # ~20 tok
    reps = max(1, approx_tokens // 20)
    content = pad * reps + "\nNow reply with exactly: OK"
    t0 = time.time()
    first = None
    r = chat([{"role": "user", "content": content}], max_tokens=4, stream=True,
             timeout=1800)
    for line in r.iter_lines():
        if not line:
            continue
        if first is None:
            first = time.time()
        if b"[DONE]" in line:
            break
    end = time.time()
    r2 = chat([{"role": "user", "content": content}], max_tokens=2, timeout=1800)
    u = r2.json().get("usage", {})
    ptoks = u.get("prompt_tokens")
    ttft_s = first - t0 if first else None
    out[tag] = {"approx_prompt_tokens": approx_tokens,
                "actual_prompt_tokens": ptoks,
                "ttft_s": round(ttft_s, 2) if ttft_s else None,
                "prefill_tok_s": round(ptoks / ttft_s, 1) if ttft_s and ptoks else None,
                "total_s": round(end - t0, 2)}
    print(tag, json.dumps(out[tag]), flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "prewarm"
    if mode == "legacy":
        # Session-2 bench_baseline.py sequence, unchanged (reproducibility mode).
        one_decode(999, {})
        time.sleep(2)
        run_decode("decode_bs1", 1)
        time.sleep(SLEEP)
        run_decode("decode_bs1_rep", 1)
        time.sleep(SLEEP)
        run_decode("decode_8streams", 8)
        time.sleep(SLEEP)
        run_decode("decode_16streams", 16)
        time.sleep(SLEEP)
        ttft("ttft_4k", 4000)
        time.sleep(2)
        ttft("ttft_32k", 32000)
        time.sleep(2)
        ttft("ttft_128k", 131072)
    elif mode == "isolate8":
        # @8 FIRST on a fresh boot (lane-order isolation arm), then the other lanes.
        one_decode(999, {})
        time.sleep(2)
        run_decode("decode_8streams_first", 8)
        time.sleep(SLEEP)
        run_decode("decode_8streams_first2", 8)
        time.sleep(SLEEP)
        run_decode("decode_8streams_first3", 8)
        time.sleep(SLEEP)
        run_decode("bs1_after", 1)
        time.sleep(SLEEP)
        run_decode("bs1_after2", 1)
        time.sleep(SLEEP)
        run_decode("bs1_after3", 1)
    else:  # prewarm (default)
        # P1 protocol: all-lane pre-warm pass, explicitly DISCARDED, then measured.
        one_decode(999, {})
        time.sleep(2)
        run_decode("prewarm_bs1", 1)
        time.sleep(SLEEP)
        run_decode("prewarm_8streams", 8)
        time.sleep(SLEEP)
        run_decode("prewarm_16streams", 16)
        time.sleep(5)
        run_decode("decode_bs1_p1", 1)
        time.sleep(SLEEP)
        run_decode("decode_bs1_p2", 1)
        time.sleep(SLEEP)
        run_decode("decode_8streams_p1", 8)
        time.sleep(SLEEP)
        run_decode("decode_8streams_p2", 8)
        time.sleep(SLEEP)
        run_decode("decode_16streams_p1", 16)
        time.sleep(SLEEP)
        run_decode("decode_16streams_p2", 16)
        time.sleep(SLEEP)
        ttft("ttft_4k", 4000)
        time.sleep(2)
        ttft("ttft_32k", 32000)
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    print("RESULTS_JSON")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
