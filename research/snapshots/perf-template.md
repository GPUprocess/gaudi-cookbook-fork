# Performance Snapshot — <YYYY-MM-DD>
> **Target definition (A5.8, binding):** Targets (200 bs=1 / 800 @16) are measured on the **4-HPU config**; TP8 numbers are dev upper bounds, never target claims.

> Fill in by the Implementation agent each session. Every number needs its protocol.
> No number without boots/passes/git-SHA/config. Mark `theoretical` or `unmeasured` where applicable.

## Headline verified numbers

| metric | value | protocol (boots / passes / reps) | git SHA | config (HPU count, TP/EP, max_model_len, max-num-seqs, GMU, MTP k) | MLflow run ID |
|---|---|---|---|---|---|
| decode bs=1 (wall, tok/s) | | ≥3 boots, 2 passes/boot, discard 1st | | | |
| aggregate @8 (tok/s) | | | | | |
| aggregate @16 (tok/s) | | | | | |
| prefill @128K (tok/s) | | | | | |
| TTFT bs=1 (s) | | | | | |
| accuracy (paired, 0.5-pp gate) | | control vs treatment, same conditions | | | |

> Report **medians + spread** across boots. An effect smaller than the boot spread is **INCONCLUSIVE** (BN-006).

## Baseline pinning (A5.7 mandatory)

**The @16 aggregate spans 126.7 / 183–185 / 213–217 / 258 tok/s across configs** — a bare "@16" number is meaningless without its config. **The first snapshot must pin the current adopted-stack baseline with its full config** (HPU count, TP/EP, max_model_len, max-num-seqs, GMU, MTP k, git SHA, and the env-var state — e.g. `VLLM_HPU_MOE_GATHER` OFF/ON). Every subsequent snapshot references that baseline by experiment ID + config; a number without its baseline reference is not a valid comparison.

## Bottleneck state delta (since last snapshot)

| BN | status change | evidence (MLflow run / bench JSON / log / GaudiGrimoire) |
|---|---|---|
| | | |

## Dashboard links

- G2 Hardware: `http://<grafana-host>:3001/d/g2-hardware`
- G2 Serving Performance: `http://<grafana-host>:3001/d/g2-serving`
- Host & VM: `http://<grafana-host>:3001/d/host-vm`
- Experiment Timeline: `http://<grafana-host>:3001/d/experiment-timeline`

## Notes

- What changed this session; regressions introduced; next measurement plan.
- Do **not** state the ~119 tok/s single-stream ceiling as fact (UNVERIFIED, pending BN-001).
