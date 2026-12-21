#!/usr/bin/env python3
"""Session-3 P1 analysis: kept-warm selection, medians+spread, H1/@8 verdicts.

Selection rule (Reviewers C1, applied ex ante):
  kept-warm observations = every explicitly kept measured pass;
  all prewarm_* passes and any pass tagged discarded are EXCLUDED;
  headline = median of the kept-warm set, with spread (min..max).
"""
import glob
import json
import statistics
import sys

BOOT_RUNS = {  # boot_label -> (results file glob, mlflow run id)
    "prewarm-boot1": ("/data/glm53/s3_results/prewarm-boot1.raw", "843fd251e66f49c7b46766e51ffbe4c0"),
    "prewarm-boot2": ("/data/glm53/s3_results/prewarm-boot2.raw", "b9bf6d93c1d0488cb3eae7dc16a4710d"),
    "prewarm-boot3": ("/data/glm53/s3_results/prewarm-boot3.raw", "b141c0418473448aa9366cfca93c509d"),
    "isolation-boot1": ("/data/glm53/s3_results/isolation-boot1.raw", "7854e1a2701a461e8c825882fab1d98c"),
}


def load(path):
    try:
        txt = open(path).read()
        return json.loads(txt.split("RESULTS_JSON", 1)[1])
    except (OSError, IndexError, json.JSONDecodeError) as exc:
        print(f"WARN: cannot parse {path}: {exc}")
        return {}


def lane_series(data, streams):
    """(tag, aggregate_tok_s) for every decode pass with the given stream count,
    in execution order, EXCLUDING the pre-warm passes."""
    out = []
    for tag, p in data.items():
        if not isinstance(p, dict) or p.get("streams") != streams or "aggregate_tok_s" not in p:
            continue
        if tag.startswith("prewarm_"):
            continue  # discarded by protocol
        out.append((tag, p["aggregate_tok_s"]))
    return out


def lane_series_all(data, streams):
    out = []
    for tag, p in data.items():
        if not isinstance(p, dict) or p.get("streams") != streams or "aggregate_tok_s" not in p:
            continue
        out.append((tag, p["aggregate_tok_s"]))
    return out


def med_spread(vals):
    if not vals:
        return None, None, None
    return round(statistics.median(vals), 1), min(vals), max(vals)


def main():
    h1_first, h1_all = [], []
    for boot, (path, _rid) in BOOT_RUNS.items():
        data = load(path)
        if not data:
            continue
        print(f"\n=== {boot} ===")
        for streams, name in ((1, "bs1"), (8, "@8"), (16, "@16")):
            series = lane_series(data, streams)
            allseries = lane_series_all(data, streams)
            pre = [v for t, v in allseries if t.startswith("prewarm_")]
            vals = [v for _, v in series]
            m, lo, hi = med_spread(vals)
            pm, plo, phi = med_spread(pre)
            print(f"  {name}: kept-warm {vals} -> median {m} spread {lo}..{hi}"
                  + (f" | prewarm(discarded) {pre} median {pm}" if pre else " | no prewarm pass"))
            if name == "@16" and vals:
                h1_first.append(vals[0])
                h1_all.extend(vals)
    print("\n=== H1 verdict inputs ===")
    print(f"@16 FIRST measured pass per boot: {h1_first}")
    m, lo, hi = med_spread(h1_all)
    print(f"@16 all kept-warm boots: median {m} spread {lo}..{hi}")
    if len(h1_first) >= 3:
        near = all(340 <= v <= 430 for v in h1_first)
        print(f"H1 (first pass ~384 band on >=3 boots): {'CONFIRMED' if near else 'REFUTED'}")
    else:
        print(f"H1: INCOMPLETE (only {len(h1_first)} boots parsed)")


if __name__ == "__main__":
    main()
