#!/usr/bin/env python3
"""Log one boot's bench_s3.py RESULTS_JSON to MLflow (REST, string-ids quirk respected).

Usage: python3 log_boot_to_mlflow.py <results.json> <run_id> <boot_label>
Logs: one metric per raw observation (tok_s_bs{1,8,16}[_pN], prewarm_*_discarded, ttft_ms),
instrument medians as tags (compact JSON), then terminates the run and reads it back.
"""
import json
import sys
import time
import urllib.request

BASE = "http://192.168.0.224:5000/api/2.0/mlflow"


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def log_metric(run_id, key, value, ts):
    post("/runs/log-metric", {"run_id": run_id, "key": key, "value": float(value),
                              "timestamp": ts})


def set_tag(run_id, key, value):
    post("/runs/set-tag", {"run_id": run_id, "key": key, "value": str(value)[:5000]})


def sweep_summary(rows):
    """Compact numeric summary of an hl-smi sweep: per-field max across 8 cards."""
    if not rows or "error" in rows[0]:
        return "sweep-error"
    fields = ("temp_c", "aip_pct", "hbm_bw_pct", "hbm_used_mib", "power_w",
              "clock_mhz", "viol_power_nsec", "viol_thermal_nsec")
    summ = {}
    for f in fields:
        try:
            vals = [float(r[f].split()[0]) for r in rows if f in r]
            summ[f] = {"max": max(vals), "min": min(vals)}
        except (ValueError, KeyError):
            summ[f] = None
    return json.dumps(summ, separators=(",", ":"))


def main():
    results_path, run_id, boot_label = sys.argv[1], sys.argv[2], sys.argv[3]
    txt = open(results_path).read()
    if "RESULTS_JSON" in txt:
        txt = txt.split("RESULTS_JSON", 1)[1]
    data = json.loads(txt)
    ts = int(time.time() * 1000)
    tags = {"boot_label": boot_label,
            "harness": data.get("harness"),
            "mode": data.get("mode"),
            "bench_started": data.get("started"),
            "bench_finished": data.get("finished")}
    n_metrics = 0
    for tag, p in data.items():
        if not isinstance(p, dict) or "aggregate_tok_s" not in p:
            continue
        n = p.get("streams")
        if n == 1:
            key = "tok_s_bs1"
        elif n == 8:
            key = "tok_s_bs8"
        elif n == 16:
            key = "tok_s_bs16"
        else:
            key = f"tok_s_bs{n}"
        # per-boot per-pass key so medians + spread are computable
        per_boot_key = f"{key}_{boot_label}_{tag}"
        log_metric(run_id, key, p["aggregate_tok_s"], ts)
        log_metric(run_id, per_boot_key, p["aggregate_tok_s"], ts)
        n_metrics += 2
        # raw per-request completion tokens preserved as a tag (rules out request-length artifact)
        set_tag(run_id, f"raw_compl_tokens_{tag}", json.dumps(p.get("compl_tokens")))
        set_tag(run_id, f"raw_wall_s_{tag}", p.get("wall_s"))
        for sw in ("mid_sweep", "pre_sweep", "post_sweep"):
            if p.get(sw):
                set_tag(run_id, f"instruments_{sw}_{tag}", sweep_summary(p[sw]))
        # per-stream median as its own metric
        if p.get("per_stream_median") is not None:
            log_metric(run_id, f"per_stream_median_{key}_{boot_label}_{tag}",
                       p["per_stream_median"], ts)
            n_metrics += 1
    for tag, p in data.items():
        if not isinstance(p, dict) or "ttft_s" not in p:
            continue
        log_metric(run_id, f"ttft_ms_{boot_label}_{tag}", (p["ttft_s"] or 0) * 1000, ts)
        set_tag(run_id, f"raw_ttft_{tag}", json.dumps(p))
        n_metrics += 1
    post("/runs/log-batch", {"run_id": run_id, "params": [
        {"key": "boot_end_utc", "value": data.get("finished", "")},
        {"key": "passes_logged", "value": str(n_metrics)},
    ], "metrics": [], "tags": []})
    post("/runs/update", {"run_id": run_id, "status": "FINISHED",
                          "end_time": int(time.time() * 1000)})
    print(f"logged {n_metrics} metric observations for {boot_label} -> {run_id}")
    # mandatory read-back
    req = urllib.request.Request(f"{BASE}/runs/get?run_id={run_id}")
    with urllib.request.urlopen(req, timeout=30) as r:
        rb = json.loads(r.read().decode())["run"]
    print("READBACK:", rb["info"]["run_id"], rb["info"]["status"],
          "metrics:", len(rb["data"].get("metrics", [])),
          "params:", len(rb["data"]["params"]),
          "tags:", len(rb["data"]["tags"]))


if __name__ == "__main__":
    main()
