# BN-001 — Expert-weight HBM traffic per decode token (dense vs. sparse reads)

- **Layer:** HPU/HBM
- **Status:** `SUSPECTED` — **decisive open question; conflicting evidence. A5.7 reconciliation (2026-12-07): dense-vs-sparse *existence* is RESOLVED (the upstream dense pass is source-verified + the fork has a backported gather, env-gated OFF); the open question is re-scoped to the **binding resource at bs=1** (HBM floor vs. launch-bound — B003/Q20 contest the HBM-floor framing). The batch-scaling measurement remains the decider.**
- **Impact on targets:** **Gates the 200 tok/s single-stream target.** Also drives the BN-004 4-HPU re-derivation. Highest priority.
- **Owner:** Implementation (measurement) + Research (kernel investigation).
- **Date:** 2026-12-05.

## Mechanism (the WHY)

GLM-5.3-Flash is a **MoE** (288 routed + 1 shared/layer; **320B total, 18B active per token**; top-**8 of 288** routed experts per token). The decode step's HBM cost is dominated by the **expert-weight reads**. The decisive open question:

- **Dense read** — the fused-MoE kernel reads **all** local experts' weights every step (batch-independent) → a large per-step HBM floor.
- **Sparse read** — the kernel reads only the **routed (active)** experts (top-8 per token) → the per-step read scales with the batch's active-expert union.

The fork's **EXP-PHYS (2026-11-08, `BASELINE.md`)** *claims* dense reads: "the stock fused-MoE op reads **EVERY** local expert's weights at every step: 38.1 GB/card/step (304 GB total, FP8) → a 15.5 ms/step weight-read floor, batch-independent," giving a "physics-max (floor only, acceptance 1.85): ~1,900 t/s @16; **~119 t/s single-stream**."

**This claim is UNVERIFIED** — it is a theoretical model, not a measurement. Note the tension: the model activates only **18B/320B** params per token (~18 GB active in FP8), so a *sparse* read would be far smaller than the claimed 304 GB (≈ the whole model). If the kernel truly reads all 304 GB every step, that is a 17× over-read and the ~119 tok/s ceiling is real; if it reads only the active experts, the ceiling is much higher.

**A5.7 re-scope (2026-12-07):** the dense-vs-sparse *existence* question is now resolved — the upstream dense pass is source-verified (GaudiGrimoire battery, 2026-12-06) **and** the fork has a backported gather (`fixes/fp8-moe-gather`, env-gated `VLLM_HPU_MOE_GATHER`, **OFF** by default) whose 2.25×-traffic premise confirms the stock read is dense. The open question is re-scoped: **what is the binding resource at bs=1?** B003/Q20 contest the HBM-floor framing — the evidence suggests the bs=1 decode step is **launch-bound** (kernel-launch / host dispatch overhead), not HBM-bandwidth-bound. The batch-scaling measurement (bs 1→16, fixed config, ≥3 boots) remains the decider: batch-independence of the per-step cost supports the HBM floor; batch-scaling supports a different binding resource.

## Evidence

- **Theoretical (UNVERIFIED):** EXP-PHYS (2026-11-08) dense-read floor (38.1 GB/card/step → 15.5 ms → ~119 t/s). *Not a measured HBM transfer.*
- **Measured (verified):** decode bs=1 = **36.83 mean / 36.91 median** tok/s (MTP k=1, 5 reps; control 32.16/32.05) — `experiments/MTP-001`; aggregate @16 (no MTP) = **213–217 tok/s** — `EXP-OPT-001/004`. MTP=1 ≈ +21 % decode at bs=1 (reported).
- **Source-verified (GaudiGrimoire battery, 2026-12-06):** upstream vllm-gaudi `hpu_fused_moe.py` (commit `90f4499b`, ~lines 180–205) documents (a) the **dense pass reads every local expert's weights per token** and (b) a **"decode-time expert gather (bandwidth reduction)"** path exists upstream. This confirms the dense-read mechanism is real in the upstream fused-MoE and that a gather-based bandwidth-reduction path exists upstream. **The fork's implementation is unverified** — Session 1 Thread B inspects the fork's actual fused-MoE source (does it inherit the dense pass? does the gather exist and apply?). Recorded as a sanctioned local write to the fork in Session 1.
- **A5.7 reconciliation (2026-12-07, from fork `EXPERIMENTS.md` + research proposals):**
  - **The fork has a backported gather** (`fixes/fp8-moe-gather`, env-gated `VLLM_HPU_MOE_GATHER`, **OFF** by default). Its 2.25×-traffic premise confirms the stock read is dense (the gather reduces the dense read by ~2.25×).
  - **Q16 measured −45% at bs=1** (the gather, when enabled, measured a −45% decode-step cost at bs=1). This is a single-config measured fact (not a protocol-compliant A/B).
  - **B003/Q20 contest the HBM-floor framing** — the evidence suggests the bs=1 decode step is **launch-bound** (kernel-launch / host dispatch overhead), not HBM-bandwidth-bound. The naive gather (Q16) is **refuted** as the path to 200 tok/s: it reduces the dense read but does not address the launch-bound overhead.
  - **The viable path is in-kernel** (Q21/RA-002): an in-kernel expert-read restructuring (not a gather) that addresses the launch-bound overhead directly.

## Proposed fix

**Measurement first** (do not resolve by theory). The dense-vs-sparse *existence* is resolved (the stock read is dense; the fork has a backported gather, env-gated OFF). The **naive gather is refuted** as the path to 200 tok/s: Q16 measured −45% at bs=1, but B003/Q20 contest the HBM-floor framing — the bs=1 decode step is **launch-bound** (kernel-launch / host dispatch overhead), not HBM-bandwidth-bound, so reducing the dense read does not address the binding resource. The **viable path is in-kernel** (Q21/RA-002): an in-kernel expert-read restructuring that addresses the launch-bound overhead directly. The **batch-scaling measurement (bs 1→16, fixed config, ≥3 boots)** remains the decider for the binding resource at bs=1.

## Expected gain (uncertainty range)

- **If dense + sparse-read kernel is viable:** the bs=1 expert read drops from ~38.1 GB toward (top-k/total)×38.1 GB (≈ 8/288 of the routed weight ≈ ~11 GB, *theoretical, to be measured*) → a large single-stream gain, plausibly toward the 200 tok/s target with MTP. **Wide uncertainty** until the read is measured.
- **If already sparse:** no gain from BN-001; the bottleneck moves to BN-002 / compute / MTP.

## Trade-offs

A custom sparse-expert kernel is a **TPC-level** change (high complexity). A grouped-GEMM over a *gathered* (non-contiguous) expert subset may have its own efficiency cost vs. the dense fused path; the gather/scatter of tokens-to-experts must be handled.

## Measurement plan (to confirm or kill)

1. **Decode step latency vs. batch size** (bs 1→16, fixed config, **≥3 boots, discard capture-contaminated first pass, medians + spread**). **Batch-independence of the per-step weight cost supports the dense-read floor; batch-scaling supports sparse reads.**
2. **Kernel inspection / instrumentation** of the fused-MoE (GaudiGrimoire + source) to see which experts it actually reads per step.
3. **HBM transfer measurement** of the expert-weight reads per step (if a counter/trace is available) — the direct test of GB/step.

## Fork-source check (Session 1, 2026-12-19)

Read-only inspection of the deployed tree (editable venv install: `/opt/glm53/vllm-gaudi`, vllm-gaudi `0.26.1.dev0+gb059f9c95`) + one live GaudiGrimoire citation. Answers:

1. **Does the fork inherit the upstream DENSE pass (every local expert's weights read per step)? YES.** Source-verified in the deployed `vllm_gaudi/ops/hpu_fused_moe.py`: line 149 — "A dense pass is used (every token through every local expert, masked by the routing weight) to keep static shapes, which the HPU graph compiler requires"; line 230 — "The dense pass above reads EVERY local expert's weights for every token (E_local expert-weight reads) even though each token routes to only top_k experts". The same text is corpus-confirmed by the Grimoire call below. Precision note: the in-file dense-pass/gather pair is the SwiGLU-OAI (MiniMax-M3) path; the FP8 (GLM) path is `HPUFp8MoEMethod`, whose stock leg is the Habana fused op — the upstream v0.30.0 gather-gate docstring states the same dense-read premise for the fused op itself ("reads every local expert's weights each call (~2.3 ms per layer for 512 experts x 2560 x 640 on Gaudi2, flat from 1 to 4 tokens)" — `gaudi2-setup` `ports/qwen4_exp/vllm-gaudi-patches/0005-*.patch`, independent reference measurement).
2. **Is the backported gather present in the deployed tree and OFF by default? YES.** It is applied NOT to `hpu_fused_moe.py` but to `vllm_gaudi/ops/hpu_fp8.py` (marker `[gaudi-fix:fp8-moe-gather]` at :298–299 inside `HPUFp8MoEMethod.apply_monolithic`; combine helpers from :343; `_gaudi_fix_moe_gather_apply` at :534). Gate default OFF: `_HPU_MOE_GATHER = os.environ.get("VLLM_HPU_MOE_GATHER", "0")` (:352); remaining gate conditions: activation == "silu", dynamic-activation quant scheme, and `tokens * top_k <= local_num_experts * 0.4` (ratio default 0.4, :357). Fork fix source: `fixes/fp8-moe-gather/apply.py` (lines 13–17 document the three env vars, default 0; docstring: backport of vllm-gaudi #1731, merged in v0.30.0). Under the adopted boot (`boot_restored.sh` → `serve_mtp.sh`) no `VLLM_HPU_MOE_GATHER` is set → the gather path is inert; consistent with the Q16 do-not-repeat (the naive gather measured −45% at bs1 when enabled).
3. **Which op class/method runs the decode MoE under the adopted config?** `HPUFp8MoEMethod.apply_monolithic` (`vllm_gaudi/ops/hpu_fp8.py:157` class, :220 method) → Q21 two-pass gate `_q21_moe_gate(layer, x.shape[0])` FAIL-CLOSED OFF (no `GLM_Q21_MOE` under the adopted config) → gather gate OFF → `layer.moe_op` = `VllmMixtureOfExpertsOp` (constructed at `hpu_fused_moe.py:523`; class at `vllm_gaudi/extension/ops.py:674`) → `torch.ops.hpu.mixture_of_experts` (`extension/ops.py:747,788`), the Habana fused MoE op. I.e. under the adopted config the (dense) expert read flows through the Habana op.

Grimoire citation (live MCP call, 2026-12-19): `mcp__GaudiGrimoire__search`, collection=source-code — (a) `vllm_gaudi/ops/hpu_fused_moe.py` lines 180–205, pinned/checkout commit `d76518a1`, Tier D vendor-reference: the decode-time expert gather header ("The dense pass above reads EVERY local expert's weights for every token … only `G = min(E_local, tokens * K)` experts stream from HBM instead of E_local … the dominant single-stream decode cost"); (b) `vllm_gaudi/ops/hpu_fp8.py` lines 389–418, `d76518a1`: the upstream gather gate inside `HPUFp8MoEMethod` (`use_gather = _HPU_MOE_GATHER and activation == "silu" and … else layer.moe_op(...)`). Record-keeping note: the A5.7 evidence row cites "commit `90f4499b`, ~lines 180–205" for the same chunk; today's call pins `d76518a1` with identical line anchors — the evidence text is unchanged; the commit-id discrepancy is noted, not silently rewritten.

Status: **SUSPECTED (unchanged).** Fork-source questions (1)–(3) are now closed with deployed-tree file:line evidence; the open question remains the re-scoped one — the binding resource at bs=1 (HBM floor vs launch-bound), decided by the Session-2 batch-scaling measurement (bs 1→16, fixed adopted config, ≥3 boots, discard capture-contaminated first pass, medians + spread, one MLflow run per boot).


## Measurement result - S2026-12-19-02 (2026-12-19/20)

The batch-scaling measurement EXECUTED (the decider named above): prose-prompt decode ladder
bs 1/2/4/8/16 on the ratified 32K production-reference config (see EXPERIMENTS.md
S2026-12-19-02), 3 boots (MLflow runs adcf5f40, 3503ea99, d0be88e3), capture-contaminated
pass-1 discarded per boot, pass-2 medians:

| bs | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| aggregate tok/s | 28.73 | 45.22 | 79.85 | 130.62 | 228.95 |
| per-stream tok/s | 28.73 | 27.45 | 27.64 | 24.13 | 21.01 |
| tok-normalized step cost (ms) | 34.8 | 35.4 | 40.1 | 61.3 | 69.9 |

**Result: per-step cost GROWS with batch (~2.0x from bs1 to bs16; per-stream -27%), NOT
flat.** A pure batch-independent HBM floor is EXCLUDED as the sole binder: the step has a
large batch-independent base (~33-35 ms tok-normalized; ~47% of the bs16 step) PLUS a
per-sequence marginal term that dominates the growth. This is consistent with the
launch/host-dispatch hypothesis class (B003/Q20) for the base, plus real per-row device
work (attention/KV/normalization over 16 rows) for the marginal - attribution NOT yet
settled (BN-002's territory). Note the Research sharpening is confirmed: the 15.5-19.6 ms
HBM floor alone never explained the 25-39 ms measured steps; this measurement shows the
remainder grows with batch rather than staying fixed.

**Status recommendation: KEEP SUSPECTED** - the flat-vs-growing question is ANSWERED
(growing), but the re-scoped question ("the binding resource at bs=1") now refines to:
what composes the ~33 ms batch-independent base at bs=1 (launch/host dispatch vs a device
serial term) - that requires the acceptance-normalized re-derivation + step-phase
breakdown (D1-class profiling, Q09 path), not another batch ladder. The ~119 t/s
"physics ceiling" (EXP-PHYS) remains UNVERIFIED and is further weakened: with a growing
per-step cost and a ~47% batch-independent share, the dense-read-floor arithmetic is not
the binding model at bs=1.

Evidence links: MLflow experiment BN-001-batch-scaling (id 4; runs adcf5f40, 3503ea99,
d0be88e3 for the ladder; 7781e45f for the 2a5a0d6 replication; 4a6d3d63 + d0be88e3 for the
>=380 band anomaly); snapshot research/snapshots/perf-2026-12-19.md; EXPERIMENTS.md
S2026-12-19-02.


## Session-3 update (S2026-12-20-03, 2026-12-20) - steady-state floor question: NOT resolved, refined

The P1 pre-warm experiment (proposal research/proposals/session2-keepit-deterministic-prewarm.md)
ran 3 pre-warm boots + 1 @8-isolation boot on the unchanged 32K reference. VERDICT: H1 REFUTED per
the pre-registered kill criterion - the @16 FIRST measured pass after the discarded all-lane
pre-warm hit the ~384 band on only 2/3 boots (392.1 / 380.1 / 249.2); 384 is NOT adopted as a
measured floor. The band itself REPRODUCED (3/3 boots reached >=380 in some kept-warm pass;
kept-warm @16 median 381.1, spread 248.2..392.1 across boots 1-3). Fall-through: H2 (KV/scheduler
settle) / H3 (lane-order) / H4 (co-tenancy). NEW measured constraints: no graph capture in any
bench window (the first-use cost is lazy recipe compilation, paid inside the discard); TWO slow-pass
signatures (15/16-uniform vs 1-straggler); discrete per-stream step levels (~26/~30/~41/~64 ms;
@16-fast == @8-slow suggests a shared engine-state mode); MTP acceptance 1.86-2.00 in BOTH phases
(not the confound); hl-smi utilization.memory is a static 68-69% floor on driver 1.24.1-b336d5e
(NOT load-correlated; absolute GB/s not derivable from it - corpus anchor 2.45 TB/s HL-225
aggregate, tier B). Evidence: snapshot perf-2026-12-20-session3.md; MLflow runs 843fd251 / b9bf6d93
/ b141c041 / 7854e1a2 (experiment BN-001-batch-scaling, id 4). Evidence state: floor reproduced on
3 boots in >=1 pass each - pending Reviewer (NOT self-marked CONFIRMED).
