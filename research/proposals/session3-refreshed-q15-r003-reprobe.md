# Q15 / BN-007 - R003 re-probe discovery report (P-A protocol + P-B T7 decision pack)
Source: Research Q15/BN-007 cycle 2026-12-20 | P-A score 7.6 (RUN after Session-3) | P-B T7 decision pack 6.4 (OWNER-GATED - never adopt, evidence pack only) | Status: complete (P-A protocol + P-B T7 pack; filed 2026-12-20 from the Research cycle delivery)

## What R003 is
The bat-and-ball reasoning item in suite v1: the expected answer is "5", the model returns "10".
- Suite v1: 40 items, greedy, 97.5% (39/40); params reasoning_effort=low, max_tokens=128.
- Answer-position top-2 gap 0.75 logits: "10" at -0.392, "5" at -1.142.
- Item text lives in benchmarks/accuracy/suite_v1.jsonl (NOT in the mirror - must be read+quoted on G2 in pre-flight).

## Two-sided discovery

Timeline fact (Research cycle delivery, verbatim): "11-09..13: 18/18 TP8 runs '10' (power-cycle-stable, 4/4 deterministic probe, 0.75-logit gap); 11-22 T1-era config probed '5' 5/5 BUT carried fp8_inc KV (prohibited) -> unclean attribution; ratified prod-ref (pre-T1 family) expected '10', never suite-measured on its own window; chain-core wiring (commit 4421468, 11-22) postdates all '10' runs -> the current tree's k=1 path (wiring present, VLLM_GLM_MTP_CHAIN unset) has NEVER been R003-probed."
- env-gate != numerical isolation (RA-022): an unset env var does not guarantee the wired path is numerically inert.

## Mechanisms
- M1 recipe/compilation numerics sensitivity: 5 measured flip sources, 3 failed alignments; FINAL verdict - the drift is inherent to captured-recipe deep compilation.
- M2 TP8 sharding: TP4 answers "5".
- M3 MTP verify-shape: weakened by the Q01b REVERSAL, not dead.
- M4 KV-read-order at 32K: no support, deprioritized.

## Protocol P-A (score 7.6 - RUN after Session 3's verdict is recorded; NEXT SESSION)
Pre-flight (no boot):
1. Read + quote the suite_v1.jsonl R003 item on G2.
2. git-diff the deployed mtp.py vs 719f5bd - any non-gated trace into the k=1 path = candidate finding.
3. check RA-051/B0 (if B0 already recorded R003 on bf16 KV, drop A2); confirm Session-3 landed (control arm = POST-Session-3 ratified config) [per the 2.5 pre-flight line, which carries the complete pre-flight sequence]

## P-B T7 decision pack (6.4 - OWNER-GATED)
[The pack's operative content as relayed = the acceptance criteria in section 2.4 (under T7 a flip is excused iff the MEASURED top-2 gap < 1.0 nat AND the item is on the audited trap list per RA-018:203) and the verdict step in the 2.5 tree tail ('owner decision item; NEVER adopt the policy unilaterally'). No separate P-B pack body was relayed; the pack remains OWNER-GATED evidence-only either way.]


## 2.4 Acceptance criteria (appendix)
- "R003 not flipped by this change" = treatment probe returns the SAME ANSWER TEXT as the control arm's probe (and, if both are "5", the top-2 logprobs agree within measurement noise). NOT "returns the expected answer" - *expected* is a trap-item concept; the gate compares arms.
- "Flipped" = the answer differs from the control arm IN EITHER DIRECTION. A move "10"->"5" is a numerics-affecting change (gate-relevant, must be reported as such), NOT a pass - even though it looks like an "improvement".
- Suite gate: candidate vs control on suite v1, same window, <= +0.5 pp. Under the strict gate a single-item flip = -2.5 pp = FAIL; under T7 (if the owner adopts it) a flip is excused iff the MEASURED top-2 gap < 1.0 nat AND the item is on the audited trap list (RA-018:203).

## 2.5 Decision tree (appendix)
pre-flight (no boot): read suite_v1.jsonl R003 item; git-diff mtp.py vs 719f5bd (any non-gated trace into k=1 path = candidate finding); check RA-051/B0 (if B0 already recorded R003 on bf16 KV, drop A2); confirm Session-3 landed (control arm = POST-Session-3 ratified config).
-> Boot A0 (ratified prod-ref as-is; R003 probe 5 reps + suite v1 5 reps + top-2 gaps)
   - A0 == "10" (expected) -> Boot A1 (mtp.py = pure 719f5bd, everything else byte-identical)
       - A1 != A0 -> K2: cand (a) REOPENS - gated-off wiring touches numerics = high-value finding; bisect the mtp.py diff
       - A1 == A0 == "10" -> K3: cand (a) EXCLUDED on the ratified window; residual = cand (d) TP8-shaping/stack-state chaos; unlock moves to the gate policy (T7 or same-boot-family controls) = BN-007 resolution, unblocks the Register
   - A0 == "5" -> K1 TRIP: baseline side drifted since 11-13; STOP; re-derive the control side before any A/B (no A/B verdict valid against an unconfirmed baseline; per no_new_baseline_while_confirming, nothing is "the new baseline" while a confirmation boot is in flight).
-> (K3 branch only, owner-framed, and only if RA-051/B0 not already done) Boot A2: T1-combination, BF16 KV only
   - A2 == "5" -> knife edge confirmed two-sided + config-side-dependent; T7 evidence strengthened
   - A2 == "10" -> the 11-22 "5" was fp8-KV-specific -> RECORD CORRECTION (the chain boot's "5" was never a bf16-KV TP8 result)
-> Verdict + T7 evidence pack (owner decision item; NEVER adopt the policy unilaterally).
