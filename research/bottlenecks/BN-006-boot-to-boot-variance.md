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


## Session-3 update (S2026-12-20-03, 2026-12-20) - @8 isolation arm: ESCALATION MEASURED

The pre-registered @8 isolation arm (isolation-boot1: @8 FIRST on a fresh boot, no bs1/@16 before
it) measured 103.0 / 105.3 / 260.5 aggregate tok/s across 3 passes - UNSTABLE in isolation. Per the
P1 proposal kill criterion, the in-bench @8 decay is NOT a lane-order artifact and @8 aggregate is
ESCALATED to its own open instability entry (Register note added). @8 has at least three levels
(~105 cold / ~195 low-warm / ~260 high-warm); the landing level is not determined by the pre-warm
nor by lane order. bs1 remained flat through every arm (36.7-39.1 across all 4 boots). The @16 band
(~249 vs ~380-392) shares the same open mechanism space (H2/H3/H4). Evidence: snapshot
perf-2026-12-20-session3.md; MLflow run 7854e1a2701a461e8c825882fab1d98c.

## Session-2 delta (verdict C4, 2026-12-20) - CONFIRMED, extended

Boot spread this session: bs1 32.7-35.4 (~+/-4%); @16 pre-shift 281.9-291.3 (2 boots, tight). PLUS a NEW unexplained mode: the @16 band-shift (209 -> 382 within boot3, repeated 384.3/383.8 across boots 3-4; the prose tool did NOT inherit it; bs1 unaffected; no persistent Synapse cache found). Mechanism OPEN; do NOT promote, do NOT quote as a baseline. Session-3 (2026-12-20): the isolation arm measured @8 UNSTABLE in isolation -> the aggregate-band instability escalated to BN-008 (the @16 band-shift and the @8 multi-level instability share one mechanism space); P1 pre-warm did not make the @16 first pass deterministic (2/3 boots). Evidence: snapshots perf-2026-12-19.md + perf-2026-12-20-session3.md; MLflow exp 4 (8 runs).