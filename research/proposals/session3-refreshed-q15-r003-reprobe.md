# Q15 / BN-007 - R003 re-probe discovery report (P-A protocol + P-B T7 decision pack)
Source: Research Q15/BN-007 cycle 2026-12-20 | P-A score 7.6 (RUN after Session-3) | P-B T7 decision pack 6.4 (OWNER-GATED - never adopt, evidence pack only) | Status: FILED in S2026-12-20-03 from the coordinator summary - FULL PROTOCOL TEXT PENDING RELAY (summary truncated mid-P-A step 3)

## What R003 is
The bat-and-ball reasoning item in suite v1: the expected answer is "5", the model returns "10".
- Suite v1: 40 items, greedy, 97.5% (39/40); params reasoning_effort=low, max_tokens=128.
- Answer-position top-2 gap 0.75 logits: "10" at -0.392, "5" at -1.142.
- Item text lives in benchmarks/accuracy/suite_v1.jsonl (NOT in the mirror - must be read+quoted on G2 in pre-flight).

## Two-sided discovery
- 2026-11-09..13: 18/18 TP8 runs return "10" (power-cycle-stable, 4/4 deterministic).
- 2026-11-22 (T1-era config): probed "5" 5/5 - BUT carried fp8_inc KV (PROHIBITED per the owner KV lock) -> unclean attribution; this is NOT a valid "5" datapoint for the current config.
- The ratified prod-ref (pre-T1 family) is expected "10" but was never suite-measured on its own window.
- Chain-core wiring (commit 4421468, 2026-11-22) postdates ALL "10" runs -> the current tree's k=1 path (wiring present, VLLM_GLM_MTP_CHAIN unset) has NEVER been R003-probed.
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
3. check RA... [SUMMARY TRUNCATED HERE - full protocol text pending relay; remaining P-A steps to be appended verbatim when relayed]

## P-B T7 decision pack (6.4 - OWNER-GATED)
[Content pending relay. The pack is an evidence-only deliverable informing the owner's T7 tie-aware policy decision; it is NEVER adopted by Implementation.]
