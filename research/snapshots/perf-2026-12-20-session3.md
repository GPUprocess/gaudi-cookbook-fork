# Perf snapshot — 2026-12-20, Session 3 (S2026-12-20-03): P1 pre-warm (H1 kill/confirm) + @8 isolation

**Session:** S2026-12-20-03 · **Fork:** glm53-flash @ 220cdc8 (+ local records commits; engine tree unchanged) · **Config:** the 32K production reference (identical to Session-2's ratified baseline; boot script `boot_prod32k.sh` → `serve_mtp_prod32k.sh`)
**Experiment:** P1 "keep-it" pre-warm (research/proposals/session2-keepit-deterministic-prewarm.md, scored 6.85) — pre-registered kill criteria, 4 boots (3 pre-warm + 1 @8-isolation), bench harness `bench_s3.py` (md5 3c2450fab8e332d440acef64d3fae88e; legacy mode = bench_baseline.py sequence, md5-verified).
**MLflow:** experiment BN-001-batch-scaling (id 4): prewarm-boot1 `843fd251e66f49c7b46766e51ffbe4c0`, prewarm-boot2 `b9bf6d93c1d0488cb3eae7dc16a4710d`, prewarm-boot3 `b141c0418473448aa9366cfca93c509d`, isolation-boot1 `7854e1a2701a461e8c825882fab1d98c` (all FINISHED, read back; per-pass metrics + per-request token tags + instrument sweeps).

## VERDICT (headline)

- **H1 (pre-warm converts 384 into the floor) — REFUTED per the pre-registered kill criterion.** The @16 FIRST measured pass after the discarded all-lane pre-warm was in the ~384 band on only 2/3 boots (392.1, 380.1, **249.2**). A pre-warm does NOT guarantee the fast band on pass 1. **384 is NOT adopted as a measured floor** (no_new_baseline_while_confirming respected; nothing here is called a baseline).
- **The ~380–392 @16 band is REPRODUCIBLE (measured):** it was reached in 3/3 boots (4/6 kept-warm @16 passes ≥ 380; kept-warm @16 median 381.1, spread 248.2..392.1). The band is real; the *deterministic trigger* is not the pre-warm.
- **Fall-through (per proposal): H2 (KV/scheduler settle) / H3 (lane-order) / H4 (co-tenancy) re-opened** for the residual pass-to-pass band-shift. New measured constraints from this session (below) narrow the space.
- **@8 isolation arm:** SEE BELOW (isolation-boot1) — lane-order vs real.

## Per-boot table (aggregate tok/s; raw per-pass values preserved in MLflow + /data/glm53/s3_results/*.raw)

| boot | bs1 p1/p2 | @8 p1/p2 | @16 p1/p2 | pre-warm @8 (disc.) | pre-warm @16 (disc.) |
|---|---|---|---|---|---|
| prewarm-boot1 | 38.3 / 38.6 | 268.0 / 160.8 | **392.1** / 248.2 | 104.6 | 130.1 |
| prewarm-boot2 | 37.5 / 37.4 | 194.6 / 194.1 | **380.1 / 387.1** | 72.1 | 144.4 |
| prewarm-boot3 | 36.7 / 37.2 | 262.4 / 252.6 | **249.2** / 382.0 | 104.1 | 131.1 |
| isolation-boot1 (@8 FIRST) | 38.7/38.4/39.1 (after @8) | **103.0 / 105.3 / 260.5** (FIRST, no prior lanes) | n/a | n/a | n/a |

Kept-warm medians (Selection rule per Reviewer C1: prewarm_* and discarded passes excluded): bs1 37.4 (36.7..38.6, 6 passes) · @8 varies by boot (214.4 / 194.3 / 257.5) · @16 381.1 across boots 1–3 (4 in-band passes; spread 248.2..392.1).

## Measured mechanism constraints (NEW, this session)

1. **No graph capture in the bench window.** Zero capture/compile log lines inside any bench window; SKIP_WARMUP=true means no boot-time capture; the one-time lazy warm-ups (19 decode + 6 prompt configs ×8 workers, `('decode', 16, 1, 32) was not warmed-up!` fired inside the DISCARDED pre-warm @8 pass) were paid inside the discard by design. The historical "capture tax" framing is therefore imprecise: the first-use cost is **lazy recipe compilation/warm-up** (no INFO log), and it does NOT explain the residual band (boot-3's slow first pass followed a fully pre-warmed engine).
2. **The slow @16 pass has TWO measured signatures:** boot-1 p2 = 15/16 streams uniformly slow (per-stream ~15.5 vs fast ~24.7; ratio ≈1.58) — engine-wide slow state; boot-3 p1 = 1 straggler (15.6) among 15 fast (~24.3) stretching the wall. Same aggregate (~249), different structure.
3. **Per-stream step-time levels are discrete (measured, all boots):** bs1 ~26 ms/tok (37–38.5 t/s) · @8-fast ~30 ms (33 t/s/str) · @8-slow ~41 ms (24.3) · @16-fast ~41 ms (24.5) · @16-slow ~64 ms (15.6). The @16-fast step equals the @8-slow step (~41 ms) — suggestive of a shared engine-state mode, not per-lane physics.
4. **MTP acceptance is NOT the confound (measured):** engine SpecDecoding metrics through every lane show mean acceptance length 1.86–2.00 (of 2.0) in BOTH fast and slow phases (boot-1 and boot-2 windows).
5. **@8 decay is not lane-order-internal alone:** boot-2 (STABLE 194.6/194.1) vs boot-1 (268→161 with one straggler; per-stream median unchanged 33.8→34.4) vs boot-3 (262/253). The in-bench @8 "decay" (240→228→169, Session 2) now has a measured counter-example: boot-2's @8 was flat (low but flat) after the same pre-warm.
6. **hl-smi `utilization.memory` is NOT load-correlated on driver 1.24.1-b336d5e (measured):** it reads 68–69% at TRUE idle (AIP 0%, 61–98 W) and identically under load; the Session-2 "69% HBM util" reading must be re-interpreted as a static floor reading. **Absolute GB/s cannot be derived from it.** Live mid-decode instruments (measured): AIP 22–27%, power 130–169 W of 600 W, clocks pinned 1650 MHz, temps 30–39 °C, zero NEW thermal violations (the viol_power counter is cumulative-lifetime, identical across sweeps).
   - Corpus anchor (GaudiGrimoire, gaudi2-hbm-engine-bandwidth.md, tier B/C): HL-225 HBM aggregate **2.45 TB/s** (Intel whitepaper; the 2021 datasheet's "2.45GB/sec" is a flagged 1000× units typo; libSynapse cost model 1945 GB/s tier C). The 69% floor × 2450 GB/s = ~1690 GB/s is the FLOOR reading, not a measured workload bandwidth — do not quote it as device bandwidth.

## Instrument reading (live, per-pass; exact query: `hl-smi -Q timestamp,temperature.aip,utilization.aip,utilization.memory,memory.used,power.draw,stats.violation.power,stats.violation.thermal,clocks.current.soc -f csv,noheader`)

- @16 fast pass mid-decode (boot-2 p1, 18:08Z): AIP 22–27% (8/8), power 139–167 W, 1650 MHz, 38–39 °C, HBM used 68.0–68.3 GiB/card.
- @16 slow pass mid-decode (boot-1 p2): AIP 22–27%, power 133–169 W, 1650 MHz — **identical envelope to the fast pass** (no thermal/power/clock difference; the slow state is not a hardware throttle).
- Idle floor: utilization.memory 68–69% static, AIP 0%, 61–98 W, 1650 MHz.

## @8 ISOLATION ARM (isolation-boot1, @8 FIRST on a fresh boot)

| pass | aggregate tok/s | note |
|---|---|---|
| decode_8streams_first | 103.0 | cold (historical capture-cold @8 band 72–104) |
| decode_8streams_first2 | 105.3 | still cold |
| decode_8streams_first3 | **260.5** | fast band, reached WITHOUT bs1/@16 running first |
| bs1_after p1–p3 | 38.7 / 38.4 / 39.1 | bs1 unaffected |

**@8 verdict per the pre-registered criterion: @8 is UNSTABLE in isolation (103.0 → 105.3 → 260.5 across 3 passes on one boot). ESCALATE @8 to its own bottleneck entry** (Register note added). The in-bench @8 "decay" (240→228→169) is therefore NOT a lane-order artifact: the @8 lane itself carries a boot-to-boot AND pass-to-pass instability, independent of lane order. Boot-2's flat-but-low @8 (194.6/194.1) and boots 1/3 reaching ~260 after the pre-warm now form one picture: **@8 has at least two stable levels (≈105 cold, ≈195 low-warm, ≈260 high-warm) and which level a boot lands in is not determined by the pre-warm** — the same open mechanism as the @16 band (H2/H3/H4), now scoped to BOTH aggregate lanes.


## Protocol notes (for the Reviewer)

- Bench start/finish per boot (raw file timestamps): boot1 09:09:42→09:13:49Z; boot2 18:07:36→~18:11:30Z; boot3 18:55:58→~19:00:20Z; boot4 (isolation) 19:33:33→~19:37:30Z. Boot+bench wall ≈ 60–70 min/boot; 4 boots within the 5-boot budget.
- Boot-1's serve log was truncated by the boot-2 launch (log-overwrite); its engine-log evidence is preserved verbatim in /data/glm53/s3_results/boot1_evidence_reconstructed.md (transcript-extracted). From boot 2 on, per-boot copies exist (serve_s3_boot2.log, serve_s3_boot3.log, serve_s3_boot4.log).
- Every boot: smoke test "17*23" → 391 PASS; GLM-MTP-INIT ×8 in the boot log (plugin engaged, all workers).
- One probe metric `_probe_shape_check=1` sits on prewarm-boot1 (REST-shape verification fired before the first bench; documented, not a measurement).
- All 8 HPUs TP8+EP; KV BF16 (owner-locked); no env/config change vs the Session-2 baseline (numerics-neutral per P1); bench harness committed (scripts/bench_s3.py).

**Offline structure test (2026-12-21, `scripts/test_bench_s3.py`; closes Reviewer F2/C3'):** prewarm 9 passes/80 API calls, isolate8 6/28, legacy 4/33 — ALL PASS (the prior child's verified run; the test file is committed in this records push).

**Data-quality note (Reviewer C2'/F1, 2026-12-21 — recorded as-is; timestamps NOT re-logged):** prewarm-boot1's MLflow metric stamps are ~8.4 h post-hoc (17:36:32Z vs the 09:09–09:14Z bench window); boots 2–4 are compliant (+1–7 min after bench end). Values cross-check the archived raw (single stamp family, no duplicates) — the VALUES are sound; the boot-1 stamp provenance is not contemporaneous and was undocumented. Likely cause = delayed logging after the 17:12Z approval-resume (UNCONFIRMED — actor attribution is an owner item, same class as the open D6 anomaly; do NOT assert an actor). No number changes.
