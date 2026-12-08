# BN-002 — Non-weight overhead at batch 16 (compute, KV, TP/EP comm, sync)

- **Layer:** kernel / serving
- **Status:** `SUSPECTED` (derived) — **A5.7 reconciliation (2026-12-07): the compute/KV/comm attribution is CONTESTED** (the D1 profiling window, attempt 1, has caveats — see Evidence); the **host/launch hypothesis** (RA-001, Q18, Q05) is a competing explanation for part of the non-weight overhead.
- **Impact on targets:** the main lever for **800 tok/s @16** once BN-001 is resolved (it tells us how much of the step is weight-read vs. everything else).
- **Owner:** Implementation. **Date:** 2026-12-05.

## Mechanism (the WHY)

At batch 16 the **measured** aggregate is **213–217 tok/s** (no MTP; `EXP-OPT-001/004`). A 16-token decode step therefore takes ≈ 16 / 213 ≈ **75 ms**. The **weight-read floor is batch-independent** (the same expert weights are read regardless of batch), so per-token it is small at bs=16 (~1 ms/token if the dense 38.1 GB/card applies, *to be confirmed by BN-001*). The remaining ~**59 ms of the ~75 ms step** is **non-weight overhead**: compute (GEMM/attention), **KV-cache read/write**, **tensor/expert-parallel communication** (all-to-all for MoE dispatch/combine), and **synchronization** across the 8 HPUs. This is the dominant cost at batch 16 and the thing to compress for the 800 tok/s target.

## Evidence

- **Measured:** aggregate @16 = 213–217 tok/s (no MTP) → ~75 ms/step (derived). The weight-read floor is batch-independent (the basis of the derivation; the magnitude depends on BN-001).
- **Theoretical:** 59 ms = 75 ms step − ~1 ms/token×16 weight component (the split is the open part, pending BN-001).
- **Source-verified (to confirm):** GaudiGrimoire for MoE all-to-all / expert-parallel communication cost and TPC GEMM efficiency on Gaudi 2.
- **A5.7 reconciliation (2026-12-07, from fork `EXPERIMENTS.md` + research proposals):**
  - **The D1 profiling window** is the instrument for decomposing the ~59 ms (HPU kernel timeline / profile trace during an @16 decode step). **Attempt 1 has caveats** (profiling overhead may distort the measurement; the trace window may not capture the full step). The compute/KV/comm/sync attribution is **CONTESTED** pending a clean D1 run.
  - **The host/launch hypothesis** (RA-001, Q18, Q05): part of the non-weight overhead is **host-side** (kernel-launch / host dispatch / tokenizer / scheduler overhead), not HPU-side compute/KV/comm. This is a competing explanation that the HPU-side D1 profiling window may not capture.

## Proposed fix

**Decompose the 59 ms** (attribute it to compute vs. KV vs. comm vs. sync), then attack the largest term: expert-parallel placement / communication reduction, KV handling, MTP engaged **at batch 16** (multi-request speculation), and sync reduction. (This is where the aggregate 800 tok/s headroom — the fork's "10.5× step-inefficiency headroom" — actually lives.)

## Expected gain (uncertainty range)

Reducing the non-weight overhead from ~59 ms toward ~10–20 ms/step would take @16 from ~213 toward the **800 tok/s** target (the fork's physics-max for @16 is ~1,900 t/s, so 800 is feasible). **Wide uncertainty** until the 59 ms is decomposed (BN-001 + profiling).

## Trade-offs

MTP-at-batch and expert-parallel re-placement add scheduling/communication complexity; KV handling changes can interact with the context workstream (BN-005).

## Measurement plan (to confirm)

1. **Profile the @16 decode step** (HPU kernel timeline / profile trace) and attribute the ~59 ms to compute / KV / comm / sync.
2. **Comm volume:** measure MoE all-to-all bytes/step at bs=16 (GaudiGrimoire / profiler).
3. **A/B with MTP at bs=16** (≥3 boots, protocol) to isolate the speculation gain at batch.
