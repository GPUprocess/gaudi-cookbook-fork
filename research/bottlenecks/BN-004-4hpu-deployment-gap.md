# BN-004 — 4-HPU final deployment gap

- **Layer:** HPU/HBM
- **Status:** `CONFIRMED` (A5.8: owner decision SETTLED — 4-HPU is the final target; 8-HPU is the dev upper bound)
- **Impact on targets:** **all targets must be re-derived for 4 HPUs**; the 8-HPU numbers are an upper bound, not the deployment number.
- **Owner:** Implementation. **Date:** 2026-12-05.
- **Note (A5.8):** the owner's 4-HPU deployment question is **SETTLED** — 4-HPU is the final target; 8-HPU is the dev upper bound. The targets (200 t/s @bs1 / 800 t/s @16) are defined on the 4-HPU config.

## Mechanism (the WHY)

The dev environment is **8 HPUs** (TP8 + expert parallel); the **final deployment is 4 HPUs.** Halving to 4 cards means each card holds roughly **2× the model** (≈2× the experts/weights). Consequences:
- The per-card expert-weight read (**BN-001**) roughly **doubles** → the bs=1 weight-read floor roughly doubles (e.g., if the dense 38.1 GB/card applies, ~31 ms/token → a lower single-stream ceiling).
- Aggregate throughput roughly **halves** (less parallelism, ~half the HPU compute/HBM).
So every target (200 tok/s bs=1, 800 tok/s @16, prefill) is **materially harder on 4 HPUs** than the 8-HPU figures suggest.

## Evidence

- **A5.8 (2026-12-08, owner decision SETTLED):** 4-HPU is the final target; 8-HPU is the dev upper bound. The targets (200 t/s @bs1 / 800 t/s @16) are defined on the 4-HPU config. TP8 numbers are dev upper bounds, never target claims.
- **Q14 measured TP4 figures (standing reference, from `EXPERIMENTS.md`):** decode bs=1 **33.26** (TP4) vs **37.44** (TP8); aggregate @16 **113.5** (TP4) vs **126.7** (TP8); accuracy **PASS**; **TP4 KV constraint:** override 1280 OOMs (the TP4 KV pool cannot fit 1280 blocks).
- **TP4 prefill gap:** TP4 prefill is **19% of TP8 @2K** (the TP4 prefill is the weakest metric; optimization priority goes to levers that carry to TP4).
- **Optimization priority:** levers that carry to TP4 (Q21 kernels, Q01 draft graphs, bucket pinning) with **periodic TP4 validation boots** (not just TP8).
- **Theoretical (derived):** the per-card weight scaling from the 8→4 HPU partition.
- **Source-verified:** the current 8-HPU config (TP8+EP) and the 96 GB/card HBM.

## Proposed fix

- **Re-derive all targets for 4 HPUs** (measure on a 4-HPU config when the dev allocation allows).
- **Plan the 4-HPU partition** (TP4 + EP, or a different split) and its memory budget (does 4×96 GB hold the model + KV at the target context?).
- Decide (with the owner's 4-HPU answer) how much to optimize the 4-HPU path vs. the 8-HPU dev path.

## Expected gain (uncertainty range)

Not a "gain" — a **constraint** (now measured). Q14's measured TP4 figures: decode bs=1 33.26 (TP4) vs 37.44 (TP8) — ~11% lower; aggregate @16 113.5 (TP4) vs 126.7 (TP8) — ~11% lower. The TP4 prefill gap is larger (19% of TP8 @2K). The 4-HPU targets (200 bs=1 / 800 @16) require ~6× / ~7× improvement over the current TP4 figures.

## Trade-offs

Fewer HPUs → less parallelism → lower throughput and a higher per-card memory load. The project goal is to **preserve the best possible performance while reducing to 4 HPUs** — so the 4-HPU partition + memory budget are first-class design inputs, not an afterthought.

## Measurement plan (to confirm)

Run the baseline + benchmark on a **4-HPU config** (when dev allows), ≥3 boots, protocol-compliant, and compare to the 8-HPU baseline. Re-derive the single-stream + aggregate + prefill numbers.

## Session-2 delta (verdict C4, 2026-12-20) - standing TP4 reference re-measured

TP4 validation re-measured 2026-12-20 (MLflow 27460ab5): bs1 30.09 (vs Q14 33.26, -9.5%), @16 142.0 (vs Q14 113.5, +25.1%; Q14 predates the Q18 levers now in the TP4 stack); KV pool 299,593 tokens exact-match to the Q14 record (override 320). The "override 1280 OOMs on TP4" constraint STANDS (do-not-repeat #9). Evidence: 27460ab5; EXPERIMENTS.md S2026-12-19-02.