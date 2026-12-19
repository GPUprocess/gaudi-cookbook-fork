# PRIOR_WORK_SYNTHESIS — consolidated prior-work map (Thread C, Session 1, 2026-12-19)
> Consolidates everything tried/measured/failed/landed/ready/blocked across TASKS.md, the Register, the BN files, and the box state. The Register + TASKS.md remain authoritative; this file reconciles + prioritizes. Every figure labeled measured / source-verified / theoretical.

## 1. Tried + measured (outcome + protocol quality)
| ID | Config | Result | Protocol quality |
|---|---|---|---|
| B001 | non-MTP production window, TP8 | 30.1/29.8 bs1; 213.2/217.2 @16 | measured, multi-boot (post-38521fd) |
| A001 | MTP k=1, 32K/8seq | +14% like-for-like (35.7 vs 31.4); 36.83/36.91 median | measured, single-config 5 reps |
| A008/A009 | MTP k=1 | pos-0 acceptance 73–98%; accepted 1.73–1.98 | measured |
| Q02/Q03 | pinned-bucket window, MTP | 126.7 @16 (sat ~128 from 8 streams); non-MTP same window ~154/32.8 | measured |
| Q18 | adopted levers (router fast + early draft + device reject) | bs1 38.1 neutral; @16 183–185 (+46% vs eager); BYTE-IDENTICAL | measured; ADOPTED-CANDIDATE (in boot_restored) |
| E015-A | lin bucketing, tamed | 593→144 graphs; boot ~10 min saved; decode 37.44 vs 36.91 (+1.4%) | measured, single-config |
| Q14 | TP4+EP | bs1 33.26 vs 37.44 TP8; @16 113.5 vs 126.7; acc 100% PASS; prefill 19% of TP8 @2K; KV override 1280 OOMs | measured; STANDING TP4 REFERENCE |
| Q10 | 1M window, TP8 | boots; KV ~8 GiB/card; needle ~860K; deep prefill 1,643 t/s | measured |
| Q07/Q07c | prefill ladder 0.5–7K | 3,338/4,802/5,697/2,696/3,782/5,123; >2K fixed 1.2–1.4 s/prompt = target quadratic MLA attention (source-verified) | measured + source-verified; REVISED-NEGATIVE (bucketing can't fix) |
| Q01 | draft HPU graphs (split mode) | +9–11% bs1 / +33% @16 BUT accuracy gate FAIL 97.5% (R003, −2.5 pp) → NOT adopted, env-gated OFF | measured; gate-blocked |
| Q11/A011 | MTP k=2, eager draft | −11% bs1 / −29% @16 | measured; REFUTED under eager draft |
| C015 | KDA anchored-MME | landed in kda.py; 2K–16K within noise (2K −4%, 8K −3%, 16K +9%); upstream 3.23× was at 507–3099 tokens | measured |
| Q17 | EP4xTP2, stock FP8 | −22% bs1 / −21% @16 (correct outputs, R003="5", acc 1.71) | measured; REFUTED on stock stack |
| B023 | skip_layer_markstep | 36.85 vs 36.91 — no change on our k=1 graphs | measured; NEGATIVE |
| Q21 | block-FP8 TPC kernels (w13 v12 + w2 v6) | 12-stage HPU gate GREEN (pass_1 2.3e-4 / pass_2 4.8e-8); Nov-21 serving boot died mid-experiment; A/B arms staged, never run | gate measured; serving-level INCONCLUSIVE (aborted) |

## 2. Tried + failed/refuted (DO-NOT-REPEAT — binds every session)
1. Q16 naive fp8-moe-gather: −45% bs1 (20.4 vs 37.44 median). Do NOT enable VLLM_HPU_MOE_GATHER expecting a win.
2. Q07b bucket step 1024: 2,475 vs 2,696 — bucketing does not fix the >2K dip.
3. Q17 EP4xTP2 on stock FP8: −22/−21%.
4. Q11/A011 eager k=2: net-negative (revisit only under graphed draft / Q21).
5. B023 decode-side markstep knob: inert (prefill path is a different code path — Q09).
6. Q20 PT_HPU_ENABLE_ALLREDUCE_GRAPH_SPLIT: inert in lazy mode.
7. D1 profiling attempt 1: no trace flushed (bracket env form fails boot; trace handler hardcodes "."; engine dies by design at cycle end).
8. Q01 default-on: blocked by the 97.5% gate (R003) — do not adopt before Q15 closes.
9. TP4 KV override 1280: OOM — do not boot.
10. The ~119 t/s bs1 "physics ceiling" is UNVERIFIED (EXP-PHYS dense-read assumption) — never state as fact.

## 3. Landed + unmeasured (first measurement targets)
1. **Q21 serving wiring** (patches/q21_moe_wiring.py, GLM_Q21_MOE=1, fail-closed, decode-gated ≤32 tokens): gate GREEN, but no completed serving-level A/B → complete the aborted Layer-G/H (bs1 + @16, ≥3 boots, vs adopted config).
2. **Q01 draft graphs** (env-gated OFF): perf measured (+33% @16); accuracy gate unresolved (Q15) — the biggest idle lever.
3. H013 clamped-SwiGLU TPC kernel: READY; conflicting gain claims (~nothing vs ~2×) — measure.
4. I015 layer diagnostics (self-arming capture, CPU-verified 24 checks): HPU capture run pending (shares a diagnostic boot).
5. E015-B --enable-ep-weight-filter: READY, unmeasured.

## 4. READY + unrun (ready queue)
- Q04 decode-bs bucket pinning (config-only; graph phase 13.3 min → ~2 min; fold into next boot).
- Q08 KDA anchored-MME short-prompt re-measure (512–2K ladder; the upstream win regime).
- Q14 TP4 full objective pass with pinned buckets (after levers land, so they carry).
- Q13 expert-routing balance histogram (env-gated instrumentation, one decode batch).
- K010 adopt abotsis fork as Phase-2 base (strategic, post-Stage-1 validation).

## 5. Blocked
- **Q15 / BN-007 (accuracy-gate stack-state sensitivity) — UNRESOLVED, HIGH.** Next action: deploy Stage-1-era mtp.py (git 719f5bd) at TP8 → re-probe R003 → decode-bs pinning → kda.py checkout. Per the A7 taxonomy: R003 is an axis-1/2 (equivalence) break surfacing through the axis-3 screen — deterministic axes can compare in-process (cheaper than same-boot A/B). Blocks Q01 adoption + axis-3 gate reliability.
- Q11 (MTP k≥2) — on Q01. A012 (k≥3) — on A014/Q01.
- G001/G002/G004 — fixed hardware/architecture limits (not reassessable).

## 6. Recommended optimization queue (Session 2 onward)
Ordered by Register priority (BN-001 #1, BN-007 #2) + the 4-HPU target definition + the discovery rubric:
1. **BN-001 batch-scaling (Session 2):** decode bs 1→2→4→8→16 on the ADOPTED config (boot_restored), ≥3 boots, discard capture-contaminated first pass, medians + spread, one MLflow run per boot. The decider for the bs1 binding resource (HBM floor vs launch-bound). Pure bench (axis 4) — no accuracy gate required. Add ONE TP4 validation boot for the standing reference.
2. **Q15 (BN-007):** Stage-1 mtp.py (719f5bd) at TP8, re-probe R003 (in-process deterministic compare). Unlocks Q01 (+33% @16) + gate reliability.
3. **Q21 serving measurement:** complete the aborted Layer-G/H — GLM_Q21_MOE=1 vs adopted config, bs1 + @16, ≥3 boots (delete stale .pyc in the live tree __pycache__ before boot). The custom-kernel track to 200 t/s; carries to TP4.
4. **Q04 bucket pinning (BN-003):** config-only; fold into the next planned boot; measure boot time + decode regression.
5. **Q08 KDA short-prompt ladder** (cheap, READY).
6. **Q14 TP4 objective pass** after 1–3 land.
The §2 do-not-repeat list binds every session.

## 7. Register reconciliation (TASKS/box vs Register)
- BN-005: the REGISTER row ("KV ~64 GiB/card at 32K×8seq") is stale vs the detail file (Q10: 1M boots, KV ~8 GiB/card) — update the register row in Session 2 (evidence: EXP-Q10).
- BN-001: register row + detail file consistent post-A5.7 rescope; fork-source check evidence added by this session (status stays SUSPECTED).
- No other contradictions found.
