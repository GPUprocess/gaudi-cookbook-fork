# BN-005 — Context gap: production `max_model_len` 32768 vs. 1M target

- **Layer:** HBM / serving
- **Status:** `CONFIRMED` as a gap
- **Impact on targets:** the **1M context** target.
- **Owner:** Implementation + Research. **Date:** 2026-12-05.

## Mechanism (the WHY)

Production runs at `max_model_len` = **32768**; the target is **1M**. At the current 32K×8seq window, HBM under load (MTP k=1) is **64.1 GiB/card** (weights + KV + candidate columns + graphs) on a 96 GB card. Scaling context 32K→1M is ~**30× the KV**, which is a large fraction of the remaining ~32 GiB/card → **likely infeasible without KV compression / offload / paging**. Separately, the **128K prefill is already 4,928 tok/s** (~21 s for ~105K tokens) → a **1M prefill is on the order of minutes**, so long-context *latency* is also a first-order concern, not just capacity.

## Evidence

- **Measured:** HBM under load (MTP k=1) = **64.1 GiB/card** at 32K×8seq (`EXP-MTP-001`); prefill @128K = **4,928 tok/s** (`EXP-OPT-001`).
- **A5.7 reconciliation (2026-12-07, from fork `EXPERIMENTS.md`):** **Q10 measured a 1M-context boot** — the capacity-infeasibility claim on 8 HPU is now **superseded**. Q10: the 1M config **boots successfully**, the **needle test reaches ~860K** tokens (the long-context accuracy check), and the **KV is ~8 GiB/card** (the measured KV at 1M on 8 HPU). **Constraints:** the **TP4** partition (4 HPUs) has a tighter memory budget (the 1M KV per card is larger at TP4); the **current production window is 32K with MTP** (the 1M config is not yet the production default).
- **Source-verified:** the fork's FEASIBILITY analysis (1M capacity feasible; prefill latency at 1M software-blocked). The 32K production window is the validated shape.

## Proposed fix

A **separate workstream** for 1M context (not a config change): **KV compression / offload / paged KV** to fit the memory, plus **prefill optimization** (chunked-prefill tuning, longer-chunk strategies) for the minutes-long 1M prefill. The accuracy regression must stay ≤0.5 pp (KV compression is the accuracy risk).

## Expected gain (uncertainty range)

Enables the 1M context target (currently a hard gap). **Uncertain** until the KV memory wall is profiled and a compression/offload scheme is tested.

## Trade-offs

KV compression can hurt accuracy (must stay within 0.5 pp); offload adds prefill/decode latency; paged KV adds management overhead. 1M prefill latency is a user-facing cost regardless.

## Measurement plan (to confirm)

Profile KV usage at increasing context (32K → 64K → 128K → …) to locate the memory wall on the 96 GB card. Test a KV-compression scheme's accuracy (the 0.5-pp gate) + its memory saving. Time the 1M prefill under candidate prefill optimizations.

## Session-2 delta (verdict C4/C5, 2026-12-20) - 512K/4096 config measured-dead on this box state

THIRD independent non-boot of the 512K/4096 config: (1) the Dec-5 boot, (2) RA-047's recorded synStatus-26 COMPILE fail, (3) S2's PT_DEVMEM 2560.12 MB ALLOCATION fail in initialize_kv_cache - note the mode distinction between (2) and (3). Budget was NOT the binder (46.86 GiB usable/card post-weights). Unblock path identified: the captured-but-unwired ports/glm-5-3-flash/patches/chunked_gdn_compact.patch (BN-005 workstream). Evidence: f5ac3966 (FAILED run), serve_restored.log, EXPERIMENTS.md S2026-12-19-02.