# BN-006 — Boot-to-boot variance dominating config effects

- **Layer:** measurement-infra
- **Status:** `CONFIRMED`
- **Impact on targets:** **bounds the significance of every performance claim** — a config effect smaller than the boot spread is not an improvement.
- **Owner:** Implementation. **Date:** 2026-12-05.

## Mechanism (the WHY)

The **same config on two boots swings −22 / −30 / +12 %** — the boot-to-boot variance **dominates every config effect**. So a change that "improves" throughput by, say, 5 % is indistinguishable from boot noise. This is a **measurement-infrastructure** bottleneck: it does not slow the model, but it makes it hard to claim *any* improvement. It is **mitigated by protocol, not eliminated.**

## Evidence

- **Measured (fork commit `38521fd`):** "the same config two boots −22/−30/+12 pct swing; the boot variance dominates every config effect; the multi-boot medians are the only trustworthy quantitative method." `839d8af` (cold-bench trap) is the related capture-contamination finding.

## Proposed fix

- **Mitigate (protocol, done):** **≥3 boots per config, discard the capture-contaminated first pass, keep raw observations, report medians + spread.** An effect < the boot spread is `INCONCLUSIVE`.
- **Investigate the source** (to reduce it, not just bound it): candidate causes are **thermal** (card temperature drift → clock throttling), **graph-capture non-determinism**, and **clock throttling** under load. The new monitoring stack (card-to-card variance panel, thermal + clock metrics, `G2HPUThermal` alert) is the tool for this.
- **A5.7 reconciliation (2026-12-07):** **bucket pinning** is a candidate determinism mitigation (pinning the HPU/clock/thermal state across boots to reduce the boot-to-boot variance). This is a **candidate** (not yet tested); the monitoring stack's thermal + clock-ratio + throttle-reason metrics (the BN-006 instrument) are the tool for validating it.

## Expected gain (uncertainty range)

Protocol mitigation: no numeric perf gain, but it makes every other claim trustworthy (a precondition for the whole project). Reducing the variance *source* would tighten the confidence bands (uncertain until the source is found).

## Trade-offs

**≥3 boots × 25–45 min** (BN-003) = slower experiments — the cost of rigor. The variance source is unknown, so the reduction path is open.

## Measurement plan (to confirm / reduce)

Run the same config on **≥3 boots**, report the **median + spread** (the spread *is* the uncertainty). **Correlate the spread with thermal/clock** (from the new monitoring) to identify the dominant source; if thermal, test a thermal throttle or fan policy; if clock throttling, test `power.max` / clock-limit settings.
