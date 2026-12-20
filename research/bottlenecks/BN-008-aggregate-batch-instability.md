# BN-008 - @8-aggregate multi-level instability

**Opened:** S2026-12-20-03 (2026-12-20), after the pre-registered @8 isolation arm (P1 proposal kill criterion) measured @8 UNSTABLE in isolation. **Status: SUSPECTED** (measured existence; mechanism open).

## Measured evidence

| boot | arm | @8 passes (aggregate tok/s) | level |
|---|---|---|---|
| isolation-boot1 (7854e1a2) | @8 FIRST, fresh boot, no prior lanes | 103.0 / 105.3 / 260.5 | cold → cold → high-warm |
| prewarm-boot2 (b9bf6d93) | @8 after pre-warm | 194.6 / 194.1 | low-warm (flat) |
| prewarm-boot1 (843fd251) | @8 after pre-warm | 268.0 / 160.8 | high-warm → straggler-degraded |
| prewarm-boot3 (b141c041) | @8 after pre-warm | 262.4 / 252.6 | high-warm |

- Per-stream medians are ~flat WITHIN a pass; the aggregate moves with 1-2 straggler streams stretching wall time (boot1 p2: per-stream median 34.4 vs 33.8 on p1, aggregate 161 vs 268).
- bs1 is flat everywhere (36.7-39.1) - the instability is batch-lane-specific.
- MTP acceptance length 1.86-2.00 in all phases (not the confound).
- No thermal/clock/power difference between fast and slow passes (1650 MHz pinned, 30-39 °C, 130-169 W of 600 W).

## Why it is NOT lane-order (the isolation verdict)

The @8 lane, run FIRST on a fresh boot, still spans 103→260 across three passes - the decay Session 2 attributed to lane order reproduces WITHOUT any prior lane. Lane order is excluded as the primary cause.

## Open mechanism space (shared with the @16 band)

H2 (KV/scheduler settle), H3 (lane-order residuals within the aggregate - the straggler structure suggests per-request scheduling), H4 (co-tenancy/host effects). Session-3 additions: the slow states are NOT capture-related (zero capture lines in-window); discrete per-stream step levels (~30/~41 ms @8-fast/slow) suggest a mode switch; two slow signatures exist for @16 (uniform 15/16-slow vs 1-straggler).

## What would confirm / kill

A instrumented @8-only boot with per-request timestamps + scheduler-state logging (correlate straggler admission with the level shift); then the H2/H3/H4 discriminating arms. Suspects to instrument first: the straggler's admission timing and KV-block state at the level transition.

Evidence links: snapshot research/snapshots/perf-2026-12-20-session3.md; MLflow experiment BN-001-batch-scaling (id 4), runs 843fd251e66f49c7b46766e51ffbe4c0 / b9bf6d93c1d0488cb3eae7dc16a4710d / b141c0418473448aa9366cfca93c509d / 7854e1a2701a461e8c825882fab1d98c; raw /data/glm53/s3_results/*.raw.
