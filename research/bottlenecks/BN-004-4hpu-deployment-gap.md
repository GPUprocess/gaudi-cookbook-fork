# BN-004 — 4-HPU final deployment gap

- **Layer:** HPU/HBM
- **Status:** `SUSPECTED`
- **Impact on targets:** **all targets must be re-derived for 4 HPUs**; the 8-HPU numbers are an upper bound, not the deployment number.
- **Owner:** Implementation. **Date:** 2026-12-05.
- **Note:** the owner's 4-HPU deployment question is still **open** (parked here). The answer changes how much weight the agents should give this.

## Mechanism (the WHY)

The dev environment is **8 HPUs** (TP8 + expert parallel); the **final deployment is 4 HPUs.** Halving to 4 cards means each card holds roughly **2× the model** (≈2× the experts/weights). Consequences:
- The per-card expert-weight read (**BN-001**) roughly **doubles** → the bs=1 weight-read floor roughly doubles (e.g., if the dense 38.1 GB/card applies, ~31 ms/token → a lower single-stream ceiling).
- Aggregate throughput roughly **halves** (less parallelism, ~half the HPU compute/HBM).
So every target (200 tok/s bs=1, 800 tok/s @16, prefill) is **materially harder on 4 HPUs** than the 8-HPU figures suggest.

## Evidence

- **Theoretical (derived):** the per-card weight scaling from the 8→4 HPU partition.
- **A5.7 reconciliation (2026-12-07, from fork `EXPERIMENTS.md`):** **Q14 measured a 4-HPU config** — the "no 4-HPU measurement exists yet" claim is now **superseded**. Q14's measured figures + constraints are recorded in `EXPERIMENTS.md` (the 4-HPU run's single-stream + aggregate numbers, the memory constraints, and the TP4/EP partition details). **RA-005** (the 4-HPU research proposal) is **delivered**; the owner's 4-HPU deployment decision is **pending** (it changes how much weight the agents should give this entry).
- **Source-verified:** the current 8-HPU config (TP8+EP) and the 96 GB/card HBM.

## Proposed fix

- **Re-derive all targets for 4 HPUs** (measure on a 4-HPU config when the dev allocation allows).
- **Plan the 4-HPU partition** (TP4 + EP, or a different split) and its memory budget (does 4×96 GB hold the model + KV at the target context?).
- Decide (with the owner's 4-HPU answer) how much to optimize the 4-HPU path vs. the 8-HPU dev path.

## Expected gain (uncertainty range)

Not a "gain" — a **constraint**. The 4-HPU numbers will be lower than 8-HPU (single-stream likely ~halved or worse from the doubled weight-read floor; aggregate ~halved). **Unmeasured** until a 4-HPU run.

## Trade-offs

Fewer HPUs → less parallelism → lower throughput and a higher per-card memory load. The project goal is to **preserve the best possible performance while reducing to 4 HPUs** — so the 4-HPU partition + memory budget are first-class design inputs, not an afterthought.

## Measurement plan (to confirm)

Run the baseline + benchmark on a **4-HPU config** (when dev allows), ≥3 boots, protocol-compliant, and compare to the 8-HPU baseline. Re-derive the single-stream + aggregate + prefill numbers.
