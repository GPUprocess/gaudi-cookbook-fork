#!/usr/bin/env python3
"""Offline harness test for bench_s3.py: stub requests + hl-smi, run all 3 modes,
verify RESULTS_JSON structure, lane coverage, and metric-key derivability."""
import json
import re
import subprocess
import sys
import types

sys.path.insert(0, "/tmp")
# stub the requests module before bench_s3 imports it (offline container)
if "requests" not in sys.modules:
    try:
        import requests  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("requests")
        stub.post = lambda *a, **kw: None
        sys.modules["requests"] = stub
import bench_s3  # noqa: E402


def fake_hlsmi():
    return [{"temp_c": "35 C", "aip_pct": "24 %", "hbm_bw_pct": "69 %",
             "hbm_used_mib": "68100 MiB", "power_w": "150 W",
             "viol_power_nsec": "1 nsec", "viol_thermal_nsec": "0 nsec",
             "clock_mhz": "1650 MHz"}]


class FakeResp:
    def __init__(self, usage):
        self._usage = usage
        self.status_code = 200

    def json(self):
        return {"usage": self._usage}

    def iter_lines(self):
        yield b"data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}"
        yield b"data: [DONE]"


CALLS = []


def fake_post(url, json=None, stream=False, timeout=None, **kw):  # noqa: A002
    CALLS.append(json)
    n = 1 if "Request 0" in json["messages"][0]["content"] else 0
    return FakeResp({"completion_tokens": 256, "prompt_tokens": 24})


def fake_popen(*a, **kw):
    class P:
        stdout = iter(["35 C, 24 %, 69 %, 68100 MiB, 150 W, 1 nsec, 0 nsec, 1650 MHz\n"])
        def wait(self, timeout=None):
            return 0
    return P()


bench_s3.hlsmi = fake_hlsmi
bench_s3.requests.post = fake_post
bench_s3.subprocess.Popen = fake_popen
bench_s3.time.sleep = lambda *a: None  # no waiting offline

failures = []
for mode, expect in {
    "prewarm": {"prewarm_": 3, "decode_": 6, "ttft_": 2},
    "isolate8": {"decode_8streams_first": 3, "bs1_after": 3},
    "legacy": {"decode_bs1": 2, "decode_8streams": 1, "decode_16streams": 1, "ttft_": 3},
}.items():
    CALLS.clear()
    sys.argv = ["bench_s3.py", mode]
    bench_s3.out = {"started": "T", "harness": "test", "mode": mode}
    # capture stdout
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        bench_s3.main()
    txt = buf.getvalue()
    assert "RESULTS_JSON" in txt, f"{mode}: no RESULTS_JSON"
    data = json.loads(txt.split("RESULTS_JSON", 1)[1])
    passes = [k for k, v in data.items() if isinstance(v, dict) and "aggregate_tok_s" in v]
    ttfts = [k for k, v in data.items() if isinstance(v, dict) and "ttft_s" in v]
    for prefix, n in expect.items():
        if prefix == "ttft_":
            if len(ttfts) != n:
                failures.append(f"{mode}: ttft expected {n}, got {len(ttfts)}")
            continue
        got = sum(1 for p in passes if p.startswith(prefix))
        if got != n:
            failures.append(f"{mode}: prefix {prefix} expected {n} passes, got {got}")
    # every pass has instruments + token lists
    for p in passes:
        v = data[p]
        if v["streams"] > 1 and not v.get("mid_sweep"):
            failures.append(f"{mode}:{p}: missing mid_sweep")
        if len(v.get("compl_tokens", [])) != v["streams"]:
            failures.append(f"{mode}:{p}: compl_tokens length mismatch")
    print(f"mode {mode}: {len(passes)} passes, {len(CALLS)} API calls -> STRUCTURE OK")

print("\nFAILURES:" if failures else "\nALL OFFLINE TESTS PASS")
for f in failures:
    print(" -", f)
sys.exit(1 if failures else 0)
