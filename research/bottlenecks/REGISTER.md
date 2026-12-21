# Bottleneck Register
> **Target definition (A5.8, binding):** Targets (200 bs=1 / 800 @16) are measured on the **4-HPU config**; TP8 numbers are dev upper bounds, never target claims.

**Purpose:** the single authoritative, living record of what limits GLM-5.3-Flash performance on Gaudi 2 and why. Every session accounts for bottleneck state here (see `docs/workflow.md`). Sanitized: **no credentials, no internal addresses, no infra secrets.**

**Model (for orientation):** GLM-5.3-Flash is a **MoE** — 288 routed experts + 1 shared expert per MoE layer, **320B total / 18B active per token (320B-A18B)**, each token routed to **8 of 288** routed experts. Hardware: 8× Intel Gaudi 2 (HL-225), 96 GB HBM/card; final target **4 HPUs**.

**Targets:** 200 tok/s single-stream decode · 800 tok/s aggregate @16 · 3,000–6,000 tok/s prefill · 1M context · FP8 · ≤0.5 pp accuracy regression.

## Status rules

- **CONFIRMED** requires a measurement that complies with the corrected protocol: **≥3 boots per config, discard the capture-contaminated first pass, keep raw observations, report medians + spread**. A claimed effect **smaller than the boot-to-boot spread is INCONCLUSIVE, never an improvement**.
- **SUSPECTED** entries **must name the measurement that would confirm or kill them.**
- **Speculation is never recorded as confirmed.** Distinguish **measured** / **source-verified** / **theoretical** on every figure.
- Statuses: `SUSPECTED` → `CONFIRMED` / `RULED_OUT`; then `FIX_PROPOSED` → `FIX_IN_PROGRESS` → `FIX_VERIFIED` / `FIX_REJECTED`.

## Register

| ID | Bottleneck | Layer | Status | Impact on targets | Detail |
|---|---|---|---|---|---|
| **BN-001** | Expert-weight HBM traffic per decode token — dense vs. sparse reads | HPU/HBM | **SUSPECTED** (A5.7: dense-vs-sparse *existence* **RESOLVED** (upstream dense pass source-verified + fork gather backported, env-gated OFF); open question re-scoped to **binding resource at bs=1** (HBM floor vs. launch-bound); batch-scaling measurement EXECUTED S2026-12-19-02 - verdict §9: KEEP SUSPECTED; per-step cost GROWS ~2.0x bs1->bs16, pure-HBM-floor-sole-binder EXCLUDED, the ~33 ms batch-independent base (~47% of the bs16 step) is the refined question; S3: hl-smi utilization.memory is a static floor, HBM arithmetic re-grounding queued (P3-R)) | Gates the 200 tok/s single-stream target; drives the 4-HPU re-derivation | [BN-001](BN-001-expert-weight-hbm-traffic.md) |
| **BN-002** | Non-weight overhead at batch 16 (compute, KV, TP/EP comm, sync) | kernel / serving | **SUSPECTED** (derived; A5.7: compute/KV/comm attribution **CONTESTED** (D1 attempt 1 has caveats); host/launch hypothesis (RA-001, Q18, Q05) is a competing explanation) | The main lever for 800 tok/s @16 once BN-001 is resolved | [BN-002](BN-002-non-weight-overhead-batch16.md) |
| **BN-003** | Boot + graph-capture cost (25–45 min boot; capture-contaminated first bench pass) | host / measurement-infra | **CONFIRMED** (documented) | Iteration speed; forces the multi-boot protocol | [BN-003](BN-003-boot-graph-capture-cost.md) |
| **BN-004** | 4-HPU final deployment gap (per-card expert weight ~doubles) | HPU/HBM | **CONFIRMED** (A5.8: owner decision SETTLED — 4-HPU is the final target; 8-HPU is the dev upper bound; Q14's measured TP4 figures are the standing reference) | Targets (200 bs=1 / 800 @16) are defined on the 4-HPU config; TP8 numbers are dev upper bounds | [BN-004](BN-004-4hpu-deployment-gap.md) |
| **BN-005** | Context gap: production `max_model_len` 32768 vs. 1M target (KV ~64 GiB/card at 32K×8seq) | HBM / serving | **CONFIRMED** as a gap | 1M context needs its own workstream (KV compression/offload) | [BN-005](BN-005-context-gap-32k-1m.md) |
| **BN-006** | Boot-to-boot variance (−22/−30/+12 %) dominating config effects | measurement-infra | **CONFIRMED** | A measurement-infrastructure bottleneck, mitigated by protocol, not eliminated | [BN-006](BN-006-boot-to-boot-variance.md) |
| **BN-007** | Accuracy-gate stack-state sensitivity (Q01 gate failure 97.5%; Q15 unresolved) | measurement-infra / serving | **SUSPECTED** (A5.7: **high priority**; blocks the largest available lever — the 0.5-pp accuracy gate; gate policy → same-boot A/B pairs) | Blocks the promotion criterion for every performance experiment; next action: Q15's exclusion sequence | [BN-007](BN-007-accuracy-gate-stack-state.md) |
| **BN-008** | @8-aggregate multi-level instability (~105 cold / ~195 low-warm / ~260 high-warm tok/s; NOT lane-order) | serving / measurement-infra | **SUSPECTED** (opened S2026-12-20-03 after the pre-registered isolation arm measured @8 UNSTABLE in isolation: 103.0/105.3/260.5 across 3 passes on one fresh boot; escalated per the P1 kill criterion) | Corrupts every @8 claim until resolved; shares its mechanism space with the @16 band (H2/H3/H4) and bounds the 800 t/s @16 assessment | [BN-008](BN-008-aggregate-batch-instability.md) |

## Priority

1. **BN-001** (highest — it is the decisive open question and gates the single-stream target; A5.7: dense-vs-sparse *existence* resolved; the open question is the **binding resource at bs=1**, resolved by the batch-scaling measurement).
2. **BN-007** (high priority — A5.7: **blocks the largest available lever**, the 0.5-pp accuracy gate; without a stable gate, no performance experiment can be promoted; next action: Q15's exclusion sequence).
3. **BN-002** (the aggregate lever; needs BN-001's answer to know how much of the step is weight vs. non-weight; A5.7: compute/KV/comm attribution CONTESTED).
4. **BN-006** (the measurement-integrity gate — it bounds the significance of every other claim).
5. **BN-003 / BN-004 / BN-005** (operational + deployment + context; tracked, lower iteration priority).

## Notes

- **The ~119 tok/s single-stream "physics ceiling" is UNVERIFIED** (it is the EXP-PHYS dense-read assumption). It must not be stated as fact anywhere until BN-001's measurement resolves dense vs. sparse. See BN-001.
- Add further entries from `EXPERIMENTS.md` and audits as they surface. Every status change must be evidence-linked (MLflow run ID / bench JSON path / log line / GaudiGrimoire citation).
- **S2026-12-20-03 (Session 3, CONDITIONAL PASS — review-2026-12-21-session3.md, df3184e; C1'/C2' applied 2026-12-21):** P1 pre-warm run (4 boots, unchanged 32K reference). H1 REFUTED per pre-registered kill criterion - @16 first measured pass ~384 on 2/3 boots (392.1/380.1/249.2); 384 NOT adopted as a floor. The >=380 @16 band REPRODUCED (3/3 boots, kept-warm median 381.1, spread 248.2..392.1) - evidence state: reproduced-but-not-first-pass-deterministic. @8 UNSTABLE in isolation -> BN-008 opened. BN-001 + BN-006 details updated. Evidence: research/snapshots/perf-2026-12-20-session3.md; MLflow experiment 4, runs 843fd251 / b9bf6d93 / b141c041 / 7854e1a2.
