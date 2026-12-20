# BN-003 — Boot + graph-capture cost (25–45 min boot; capture-contaminated first bench pass)

- **Layer:** host / measurement-infra
- **Status:** `CONFIRMED` (documented in the fork's commits)
- **Impact on targets:** iteration speed (how fast experiments can be run); forces the multi-boot protocol (BN-006).
- **Owner:** Implementation. **Date:** 2026-12-05.

## Mechanism (the WHY)

Booting the serving stack (model load from disk + **HPU graph capture**) takes **25–45 min**. Critically, the **first bench per boot pays the graph-capture inside the timed window** — the "cold-bench trap." So the first measured pass after a boot is **capture-contaminated** and does not reflect steady-state throughput. This is both an operational cost (slow iteration) and a measurement hazard (the first pass is invalid).

## Evidence

- **Source-verified (fork commits):** `839d8af` "CAPTURE-COLD BENCH TRAP: the first bench per boot pays graph-capture in the timed window; the warm steady state is @8 ~200-290, @16 ~270-300 tok/s; all historical first-exercise numbers capture-polluted; the bench-twice method now mandatory." `38521fd` "FRESH-BOOT BENCH CONFIRMS VARIANCE … the multi-boot medians are the only trustworthy quantitative method."
- **Measured (derived):** the model checkpoint load (320B FP8) from disk is the bulk of the 25–45 min (host/disk-bound).
- **A5.7 reconciliation (2026-12-07, from fork `EXPERIMENTS.md`):** measured mitigation levers now exist:
  - **B021/B024/E015-A:** the graph-capture count was reduced from **593 → 144 graphs** (a **~10 min boot saving**), with a measured **decode +1.4%** (fewer graphs → less capture overhead → slightly faster steady-state decode).
  - These are single-config measured facts (not protocol-compliant A/B), but they demonstrate the boot-capture cost is **reducible** (the 593→144 graph reduction is the largest measured lever so far).

## Proposed fix

- **Mitigate (protocol, done):** discard the capture-contaminated first pass; bench **twice** per boot; use **≥3-boot medians** (see BN-006 + the corrected benchmark protocol).
- **Reduce (operational, optional):** investigate faster model load (pre-staged checkpoint, faster storage path) and/or graph-capture warm-up that is excluded from timing. Lower priority than BN-001/002.

## Expected gain (uncertainty range)

Protocol mitigation: removes the measurement hazard (no numeric perf gain, but makes every other number trustworthy). Operational reduction: shorter wall-clock per experiment (tens of minutes), **uncertain** until the load path is profiled.

## Trade-offs

A faster-load / pre-staged-checkpoint change touches the boot path (production-adjacent); keep it isolated + reviewed.

## Measurement plan (to confirm the split)

Time the boot phases separately (model load vs. graph capture) to know which dominates the 25–45 min.

## Session-2 delta (verdict C4, 2026-12-20) - CONFIRMED, strengthened

The within-boot capture ramp reproduced 4x independently (cold @16 = 128.7 / 129.1 / 128.2 / 128.5 across 4 boots). Session-3 refinement: with SKIP_WARMUP=true there are NO graph-capture log lines in the bench windows at all - the first-use cost is lazy recipe COMPILATION/warm-up (19 decode + 6 prompt configs x8 workers, paid inside the discarded pre-warm pass by design). Evidence: snapshot perf-2026-12-19.md + perf-2026-12-20-session3.md; MLflow exp 4.