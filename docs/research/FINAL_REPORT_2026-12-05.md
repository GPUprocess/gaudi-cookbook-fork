# Final Report — Observability + Governance Setup Assignment

**Date:** 2026-12-05 · **Role:** independent performance/security research architect (read-only + setup). **Scope:** build the observability + measurement-governance foundation so subsequent sessions produce trustworthy numbers. **This assignment ran NO inference, NO benchmarks, NO HPU tests** — it verified state, deployed a VM-side observability stack, seeded the Bottleneck Register, amended the persona prompts, and codified the workflow. Sanitized: **no credentials, no internal addresses, no infra secrets in the fork.**

## 1. Phase 0 — verified before building (read-only)

| Check | Result |
|---|---|
| MLflow on the orchestration host | Present + persistent (a compose container, `:5000`, volume-backed, LAN-bound) |
| Observability inventory | status server `:8090`; no pre-existing Prometheus/Grafana exporters; `hl-smi` machine-readable flags confirmed on G2; vLLM `/metrics` on `:8000` (vLLM was crash-looping at the time → shown DOWN, correct) |
| VM disk headroom | Confirmed ample (≈128 GB free; retention bounded to fit) |
| Turnstone skill-loading | Per-spawn; skills are `prompt_templates` rows (DB); the Reviewer is spawnable with only `g2-ssh-connect` (no IPMI / fork-git) |
| Permissions | Per-persona tool allowlists (Research = read-only + MCP; Reviewer = read-only + bash + task_agent + MCP; Impl/Master = broad). Allowlists shape behavior but are **not** security boundaries (bash can do anything the OS user can) |

## 2. Running observability stack (deployed + verified, VM-side only)

Deployed as the existing `g2-observability` compose project on the orchestration host. **Nothing was installed on G2.**

| Component | Status (verified) |
|---|---|
| Prometheus `:9090` | up; pinned `v2.53.0`; retention bounded |
| Grafana `:3001` | up; 4 dashboards provisioned |
| node_exporter `:9100` | up (host + VM metrics) |
| alertmanager `:9093` | up; 6 experiment-aware alerts configured |
| notify receiver `:8091` | up (receives alertmanager webhooks) |
| MLflow `:5000` | up (existing; metrics persistence) |
| **G2 HPU poller** | VM systemd service → SSH → `hl-smi` (verified flags) → Prometheus textfile, `host=g2`, 15–30 s |
| vLLM scrape | direct from G2 `:8000` (shows DOWN while crash-looping — correct) |

**Dashboards:** G2 Hardware · G2 Serving Performance · Host & VM · Experiment Timeline. **Alerts:** `G2HPUUtilization`, `G2HPUThermal`, `G2GPUTempHigh`-class thermal, `G2PollerFailing`, `NodeExporterDown`/host, `ProductionHealthDownNoExperiment`, `ExperimentLockStuck` — experiment-aware (suppressed under the lock where appropriate).

**Verified end-to-end:** all 6 containers up; G2 HPU metrics (8 series) + VM host metrics in Prometheus; 4 dashboards provisioned; all 6 alerts loaded; notify receiver reachable.

## 3. Seeded Bottleneck Register (core artifact)

`research/bottlenecks/REGISTER.md` + 6 per-bottleneck files (sanitized, untracked in the fork):

- **BN-001** Expert-weight HBM traffic per decode token — dense vs. sparse reads. **SUSPECTED (decisive open question; conflicting evidence).** The EXP-PHYS "reads all experts → ~119 tok/s ceiling" claim is **UNVERIFIED** (a theoretical model; the model is a sparse MoE, 18B of 320B active). Resolved by **measurement** (decode step latency vs. batch size), not theory. **Gates the 200 tok/s single-stream target.**
- **BN-002** Non-weight overhead at batch 16 (compute, KV, TP/EP comm, sync). **SUSPECTED (derived).** The ~59 ms of the ~75 ms @16 step; the lever for 800 tok/s @16.
- **BN-003** Boot + graph-capture cost (25–45 min; capture-contaminated first pass). **CONFIRMED (documented).**
- **BN-004** 4-HPU final deployment gap (per-card weight ~doubles). **SUSPECTED.** All targets re-derived for 4 HPUs; 8-HPU numbers are an upper bound.
- **BN-005** Context gap (32K production vs. 1M target; KV ~64 GiB/card at 32K×8seq). **CONFIRMED as a gap.**
- **BN-006** Boot-to-boot variance (−22/−30/+12 %) dominating config effects. **CONFIRMED.** Bounds the significance of every claim; mitigated by protocol, not eliminated.

**Status rules baked in:** CONFIRMED requires ≥3 boots, discard first pass, medians + spread; an effect < the boot spread is INCONCLUSIVE; label every figure measured / source-verified / theoretical; the ~119 tok/s ceiling is **not** stated as fact.

**Snapshot mechanism:** `research/snapshots/` (README convention + `perf-template.md`) — the readable data source for Research (no bash).

## 4. Persona prompt amendments (verbatim, in the Turnstone DB)

All four gaudi personas' `base_prompt` were amended (backup preserved, sha256 `cffaac4b…`):
- **gaudi-implementation** — "Measurement protocol (binding)" (≥3 boots, discard first pass, medians + spread, effect < spread = inconclusive, GaudiGrimoire, update the Register + report).
- **gaudi-research** — "Method (binding)" (GaudiGrimoire + citation, work from the Register/snapshot/verdicts, no bash / no live dashboard — consume snapshots, evidence-linked proposals).
- **gaudi-reviewer** — "Verification standard (binding)" (CONFIRMED only under protocol, effect < spread = INCONCLUSIVE, update the Register with the verdict + evidence, GaudiGrimoire for hardware/kernel claims).
- **gaudi-master** — "Canonical session workflow (binding)" (the 10-step checklist; full detail in `docs/workflow.md`).

## 5. Canonical session workflow

- `docs/workflow.md` (fork, sanitized) — the 11-step master checklist + the experiment lock + the multi-boot protocol + the human-approval reference + the role matrix.
- **`g2-session-workflow` skill** created in Turnstone (`prompt_templates`, kind=any, enabled=1) — the runnable form the Master invokes.

## 6. Master checklist (items 31+) + human-approval list

- `docs/master-checklist.md` — the standing governance obligations appended as **items 31+** (Register maintenance, the workflow, the measurement protocol, metric persistence, the Reviewer gate, observability health, escalation, no-push, GaudiGrimoire, figure labeling).
- `docs/human-approval-list.md` — the 10 approval-gated actions (HPU reset/power, firmware, driver, secret rotation, production changes, git push, persona/skill changes, lock reset, host/package changes, data deletion) + how escalation works + what is NOT gated.

## 7. Phase 2 report correction

The Phase 2 report's §9 presented the EXP-PHYS dense-read claim (and ~119 tok/s ceiling) as "verified." **Corrected** (correction banner + §9 relabeled "CONDITIONAL on the unverified EXP-PHYS dense-read assumption") and pointed to **BN-001** as the authoritative open question.

## 8. What was NOT done (by design)

No inference, no benchmarks, no HPU tests, no driver/firmware changes, no model changes, no restarts, no installs on G2, no push to the fork. This was a **setup + research** assignment. All fork changes are **untracked** (the Register, `docs/workflow.md`, the checklist, the human-approval list, the report) — **nothing committed or pushed** (HEAD unchanged).

## 9. Next steps (for normal sessions)

1. **Resolve BN-001 by measurement** (the highest-value open question): decode step latency vs. batch size (bs 1→16, ≥3 boots, protocol) — dense floor vs. sparse reads. This gates the 200 tok/s single-stream target.
2. **Decompose BN-002** (the ~59 ms @16 non-weight step) — profile compute / KV / comm / sync; the 800 tok/s @16 lever.
3. **First normal session** writes the first populated `research/snapshots/perf-<date>.md` (a measurement exists then).
4. The 4-HPU (BN-004) + 1M-context (BN-005) workstreams await the owner's deployment decision.

## 10. Artifact locations

- **Fork (G2, untracked, sanitized):** `research/bottlenecks/` (REGISTER + 6 files), `research/snapshots/` (README + template), `docs/workflow.md`, `docs/master-checklist.md`, `docs/human-approval-list.md`, `docs/research/FINAL_REPORT_2026-12-05.md`, `docs/research/PHASE2_AUDIT_AND_DESIGN.md` (corrected).
- **Turnstone DB (VM):** 4 amended personas (backup preserved); the `g2-session-workflow` skill.
- **Orchestration host (VM):** the `g2-observability` stack + `g2-hpu-poller.service`; `07-OBSERVABILITY.md`.
- **Private (not in the fork):** Permissions & Limitations doc, Monitoring Architecture doc (the working dir `private/`), the persona backup + amendment/skill scripts (the working dir `p3-amend-personas/`).
