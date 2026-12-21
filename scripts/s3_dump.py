#!/usr/bin/env python3
"""Dump key passes + instruments from a Session-3 results file."""
import json
import sys

path = sys.argv[1]
txt = open(path).read()
d = json.loads(txt.split("RESULTS_JSON", 1)[1])
for tag in sys.argv[2:]:
    p = d[tag]
    print(f"== {tag}: agg {p['aggregate_tok_s']} tok/s, wall {p['wall_s']}s, "
          f"per-stream med {p['per_stream_median']} (min {p['per_stream_min']}, max {p['per_stream_max']})")
    print("   compl_tokens:", p["compl_tokens"])
    print("   prompt_tokens_set:", p["prompt_tokens_set"])
    for sw in ("pre_sweep", "mid_sweep", "post_sweep"):
        rows = p.get(sw) or []
        if rows and isinstance(rows[0], str):  # raw hl-smi csv lines from the mid-sweep
            rows = [dict(zip(("ts", "temp_c", "aip_pct", "hbm_bw_pct", "hbm_used_mib",
                              "power_w", "viol_power_nsec", "viol_thermal_nsec",
                              "clock_mhz"), [x.strip() for x in ln.split(",")]))
                    for ln in rows]
        if rows and "error" not in rows[0]:
            bw = [r["hbm_bw_pct"] for r in rows]
            aip = [r["aip_pct"] for r in rows]
            pw = [r["power_w"] for r in rows]
            ck = [r["clock_mhz"] for r in rows]
            t = [r["temp_c"] for r in rows]
            vp = [r["viol_power_nsec"] for r in rows]
            vt = [r["viol_thermal_nsec"] for r in rows]
            mu = [r["hbm_used_mib"] for r in rows]
            print(f"   {sw}: hbm_bw% {bw}")
            print(f"        aip% {aip} | pwr {pw} | clk {ck} | temp {t}")
            print(f"        mem {mu} | violP {vp} | violT {vt}")
        else:
            print(f"   {sw}: {rows}")
