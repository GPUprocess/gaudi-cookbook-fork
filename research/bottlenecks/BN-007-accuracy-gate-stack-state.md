# BN-007 — Accuracy-gate stack-state sensitivity

- **Layer:** measurement-infra / serving
- **Status:** `SUSPECTED` — **high priority; blocks the largest available lever (the 0.5-pp accuracy gate is the promotion criterion for every performance experiment).**
- **Impact on targets:** **blocks the 0.5-pp accuracy gate.** If the gate is stack-state-sensitive (its result depends on the serving stack's state, not just the model config), then the gate's PASS/FAIL is unreliable, and no experiment can be promoted until the gate is stabilized.
- **Owner:** Implementation + Reviewer. **Date:** 2026-12-07.

## Mechanism (the WHY)

The accuracy gate (the 0.5-pp regression check) is **stack-state-sensitive**: its result depends on the serving stack's state (the boot, the graph capture, the KV-cache state, the MTP engagement) in addition to the model config. So a gate run on a "cold" boot (or with a different stack state) can produce a different result than a gate run on a "warm" boot (or with the same stack state). This means the gate's PASS/FAIL is **not a pure function of the model config** — it is also a function of the stack state, which varies across boots (BN-006).

**A5.7 evidence (from fork `EXPERIMENTS.md`):**
- **Q01 gate failure 97.5%:** the accuracy gate failed at 97.5% (a large regression) on a particular stack state — suggesting the gate is sensitive to the stack state (not just the model config).
- **Q15 unresolved:** the Q15 experiment (the gate's sensitivity to the stack state) is **unresolved** — the exclusion sequence (the process of isolating the stack-state variables) has not been completed.

**The gate policy implication:** the gate should be run as **same-boot A/B pairs** (the candidate config and the baseline config are measured on the **same boot**, with the same stack state, to eliminate the stack-state variable). This is the gate policy that the A5.7 reconciliation recommends.

## Evidence

- **Measured (fork `EXPERIMENTS.md`):** Q01 gate failure 97.5% (the accuracy gate failed at 97.5% on a particular stack state). Q15 unresolved (the gate's sensitivity to the stack state is not yet resolved).
- **A5.7 reconciliation (2026-12-07):** the gate policy → **same-boot A/B pairs** (the candidate and the baseline are measured on the same boot, with the same stack state, to eliminate the stack-state variable).

## Proposed fix

- **Gate policy: same-boot A/B pairs.** The accuracy gate is run as a same-boot A/B pair (the candidate config and the baseline config are measured on the **same boot**, with the same stack state, to eliminate the stack-state variable). This is the gate policy that the A5.7 reconciliation recommends.
- **Next action: Q15's exclusion sequence.** Complete Q15's exclusion sequence (the process of isolating the stack-state variables that affect the gate's result). This will confirm or kill the stack-state-sensitivity hypothesis.

## Expected gain (uncertainty range)

**High priority** — this blocks the largest available lever (the 0.5-pp accuracy gate is the promotion criterion for every performance experiment). If the gate is stabilized (same-boot A/B pairs + Q15's exclusion sequence), then every performance experiment can be promoted (or rejected) with a reliable accuracy gate. **Uncertain** until Q15's exclusion sequence is completed.

## Trade-offs

Same-boot A/B pairs require **two configs on one boot** (the candidate + the baseline), which doubles the boot time (25–45 min × 2, BN-003). This is the cost of a reliable gate.

## Measurement plan (to confirm / kill)

1. **Run Q15's exclusion sequence** (isolate the stack-state variables that affect the gate's result).
2. **Test the same-boot A/B pair** (the candidate + the baseline on the same boot, with the same stack state) and compare to the cross-boot A/B (the candidate on one boot, the baseline on another). If the same-boot A/B gives a more stable gate result, the stack-state-sensitivity hypothesis is confirmed.

## Accuracy taxonomy mapping (A7)

The accuracy gate is **four distinct axes** (the Reviewer's ACCURACY TAXONOMY; every accuracy
verdict names its axis). Mapping them onto this open question:

- **Axis 1 (functional correctness) + Axis 2 (numerical equivalence):** Q01's 97.5% gate
  failure (the R003 deterministic flip) was an **axis-1/2 (equivalence) failure surfacing
  through the axis-3 gate** — the engine produced incoherent / non-greedy outputs (an
  equivalence break), and the general 0.5-pp suite (axis 3) reported it as a large aggregate
  regression. The axis-3 suite is a *screening* gate; it caught the equivalence break, but
  the root cause lives on axis 1/2.
- **Axis 3 (model quality — the 0.5-pp suite):** a screening gate, not a statistical
  guarantee (honesty rule). This is the axis that is **stack-state-sensitive** (the subject
  of this entry): it requires identical stack state (same-boot A/B) to be comparable.
- **Axis 4 (performance regression):** has its own significance gate (the multi-boot
  protocol, effect vs boot spread) — a separate axis from the accuracy axes.

**The Q15 exclusion sequence must now define, per lever class:**
- **which axis each gate exercises** — a functional change → axis 1/2; a numerical / MTP
  change → axis 2 primarily (the primary gate) + axis 3; a model-quality change → axis 3;
  a performance change → axis 4;
- **what "same-boot A/B" means for that axis** — **deterministic axes (1/2) can compare
  in-process** (no re-boot needed when the outputs are deterministic); **axis 3 requires
  identical stack state** (same-boot A/B); **axis 4 has its own significance gate** (the
  multi-boot protocol, not a same-boot requirement).

This refines the "same-boot A/B pairs" gate policy: it applies to **axis 3** (the
stack-state-sensitive model-quality suite); deterministic axes (1/2) are cheaper
(in-process comparison), and axis 4 is governed separately. Q15's exclusion sequence should
be organized per lever class along this axis decomposition.
