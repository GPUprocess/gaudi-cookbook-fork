# Phase 2 — Security, Lifecycle, Verification & Performance Audit

**Project:** GLM-5.3-Flash on 8× Intel Gaudi 2 (HL-225); final deployment 4 HPUs.
**Date:** 2026-12-04
**Author:** Independent performance/security research architect (read-only).
**Method:** Read-only inspection of the Turnstone orchestration source, G2 production scripts, and the fork's source/git. Physics taken from the fork's own verified `EXP-PHYS` (2026-11-08). **No experiments run, no fork files modified, no HPUs touched.** This is a research artifact; it is a *new* file and does not edit any working branch.

**Status legend:** `VERIFIED` (read from source/production and confirmed) · `NOT IMPLEMENTED` (designed, not built) · `REQUIRES HUMAN APPROVAL` (design decision needed) · `BLOCKED` (awaiting that approval).

> **⚠ CORRECTION (2026-12-05, superseding §9's physics framing):** GLM-5.3-Flash is a **MoE** (288 routed + 1 shared/layer, **320B total / 18B active per token**, top-**8 of 288** routed experts per token). The `EXP-PHYS` claim that the fused-MoE "reads **all** local experts every step" (→ ~119 tok/s single-stream ceiling) is a **theoretical model, UNVERIFIED** — not a measurement. The **~119 tok/s ceiling must not be stated as fact.** This is now the authoritative open question **BN-001** in `research/bottlenecks/REGISTER.md` (dense vs. sparse expert reads), to be resolved by **measurement** (decode step latency vs. batch size), not theory. §9 below should be read as *conditional on the EXP-PHYS dense-read assumption*, which is unverified.

---

## 0. Executive summary

**Security and lifecycle are the dominant risks — more than performance.** The orchestration + production layer has structural gaps that make the current "independent agent" setup unsound:

1. **The Master prompt is infeasible as written.** `gaudi-master` is a Turnstone *coordinator* whose base tool set contains **no `bash`, no `edit_file`, no `write_file`** (verified in `tools.py` + the per-tool JSON). The prompt's "you are the only role with write… persist via `g2-ssh-connect`" **cannot execute** — the coordinator has no shell to SSH or write. The *implementation* worker is the only role that actually writes.
2. **The Reviewer is not read-only.** `gaudi-reviewer` is *interactive* with an allowlist that **includes `bash`**. `bash` runs arbitrary commands on a node-shared filesystem (no per-workstream sandbox). A reviewer with `bash` can SSH to G2 (the skill carries the creds), run experiments, reset HPUs, and `git push`. Its "read-only" is **prompt-level only, not enforced**. Its sub-agents inherit `bash` + `edit_file`/`write_file`.
3. **No restricted command executor exists in Turnstone.** `allowed_commands` gates **slash commands only** (coordinator → `/model`); the "read-only bash" judge is an **approval heuristic**, not a boundary. "A runner that runs only approved benchmark commands" **cannot be expressed** in the current tool model.
4. **Multiple plaintext secrets, zero protection.** The G2 password is hardcoded in `/data/glm53/health_watchdog.sh` and `/tmp/stop_and_boot.sh`. The GitHub PAT is in the `origin` remote URL in `.git/config`. **No git hooks, no Gitleaks, no secret-scanning CI.** Verified *absent* from the committed tree/history — but nothing stops the next `git add` from leaking them, and the PAT rides on every push.
5. **The benchmark was capture-polluted** (the team has since discovered this: the first bench per boot pays HPU-graph capture inside the timed window; boot variance −22/−30/+12 % dominates config effects). The in-script method (single warm-up, no multi-boot, no SHA/config record) does not yet encode the bench-twice / multi-boot-median method the team now relies on.
6. **MLflow does not exist yet.** No container, process, pip install, or reference in the fork. Tracking is currently **markdown + git**. "Standardize/harden in MLflow" is **greenfield**, not hardening of a running system.

**Performance is HBM-bandwidth-bound, and the single-stream target needs a structural change.** The stock fused-MoE reads **all** local experts every step (38.1 GB/card, 304 GB total, FP8) → a **15.5 ms/step weight-read floor, batch-independent**. Physics-max (floor + MTP acceptance 1.85): ~1,900 t/s @16, ~119 t/s bs=1. So **200 t/s bs=1 is not reachable by tuning** (needs sparse-expert reads + MTP); **800 t/s @16 is feasible** (10.5× headroom, needs non-weight-overhead reduction + MTP-at-batch); **4 HPUs make every target materially harder** (≈2× per-card expert weight).

---

## 1. Turnstone permission & execution architecture — VERIFIED

**Two tool lanes per session** (`_build_session_tool_lanes`, `session.py:5097`): main `_tools` + sub-agent `_task_tools`. Base sets are **fixed by session kind**:
- `coordinator` → `COORDINATOR_TOOLS` (+ MCP).
- `interactive` → `INTERACTIVE_TOOLS` (+ MCP).
- Sub-agents (`task_agent`) → `TASK_AGENT_TOOLS` (+ MCP), **filtered by the parent's persona allowlist** (`_persona_tool_visible`), and **cannot recurse** (no `task_agent` in the `TASK_AGENT` set).

The **persona allowlist** filters the base set: `null` = whole base set; an explicit list = exact whitelist (a tool not in the set cannot be called — this **is** enforced).

**Per-tool membership (verified from `turnstone/tools/*.json`):**

| capability | coordinator (Master) | interactive (Impl/Research/Reviewer) | task_agent (sub-agent) |
|---|---|---|---|
| `bash` | ✗ | ✓ | ✓ |
| `edit_file` / `write_file` | ✗ | ✓ | ✓ |
| `read_file` / `search` / `web_*` | ✓ | ✓ | ✓ |
| `task_agent` (spawn sub) | ✗ | ✓ | ✗ |
| `spawn_workstream` / `spawn_batch` / `tasks` | ✓ | ✗ | ✗ |
| `memory` / `skills` / `notify` / `read_resource` | ✓ | ✓ | partial |

**auto_approve gate:** read tools auto-approve; **`bash`, `edit_file`, `write_file`, `spawn_*`, `task_agent` are NOT** — they hit an approval flow (`DEFAULT_APPROVAL_TIMEOUT_SECONDS` + a "smart approval" judge). A workstream can be **trusted** to auto-approve (bypasses the gate). The gate is a **soft control, not a sandbox**: `bash` runs as the container OS user on a node-shared filesystem.

**No restricted command executor.** `make_command_handler`/`allowed_commands` (`session_routes.py`) gates **slash commands** (coordinator → `/model`); the "read-only bash" rule in `judge.py` is a **heuristic recommendation**. There is **no** way to run "only these approved commands."

**Worker lifecycle:** creation has a **name-collision guard** (`WorkstreamAlreadyExistsError` → HTTP 409); workstreams are cancellable; approvals time out. **No idle/max-duration reaper** was found → long/idle workstreams persist until closed (orphan risk).

---

## 2. Permissions matrix (as configured) — VERIFIED

| persona | kind | allowlist | Read | Write files | `bash` | G2 (SSH) | HPU | `git push` | Spawn |
|---|---|---|---|---|---|---|---|---|---|
| `gaudi-master` | coordinator | null → all coord tools | ✓ | **✗** | **✗** | **✗** | ✗ | ✗ | ✓ |
| `gaudi-implementation` | interactive | null → all interactive | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `gaudi-research` | interactive | 13 read-only + 22 MCP | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |
| `gaudi-reviewer` | interactive | 13 read-only + `bash` + `task_agent` + 22 MCP | ✓ | ⚠️ via `bash` | ✓ | ✓ (skill has creds) | ✓ | ⚠️ via `bash` | ✓ (children get `bash`) |

**Consequences:** "Master is the only role with write" is **false twice over** (it has no write/bash; the implementation worker writes). "Research is read-only" **is** enforced (allowlist excludes `bash`/edit/write/spawn). "Reviewer is read-only" **is not** (its `bash` makes it fully capable on the VM and, with the skill's creds, on G2).

---

## 3. Corrected Reviewer / Verification split — REQUIRES HUMAN APPROVAL

The current model conflates *code review* (read-only analysis) with *verification* (running benchmarks/accuracy). Turnstone cannot give a persona "run exactly these commands, nothing else" — `bash` is all-or-nothing, no restricted executor.

- **(a) Accept prompt-level only.** Cheapest; keeps one reviewer. A compromised/hallucinating reviewer with `bash` can reach G2/HPUs/git. Not a real boundary.
- **(b) Split into two personas (recommended).**
  - `gaudi-code-reviewer`: interactive, allowlist = **13 read-only + MCP only** (no `bash`, no `task_agent`) → genuinely read-only at the tool level. Produces the verdict.
  - `gaudi-verification-runner`: dedicated, runs only the approved bench/accuracy suite. Constrain by **environment, not tool**: no `g2-ssh-connect` skill, no sudo password, no HPU-reset path, no git push — so `bash` can run the bench but **cannot** reach HPUs or push. Writes to a fixed artifacts path.
- **(c) Isolate verification in a separate container/VM** with no G2 access; the runner only reads results. Strongest; most infrastructure.

**Honest statement:** a *hard* "only approved commands" boundary is **not enforceable in current Turnstone**. Option (b) shrinks the blast radius without claiming a sandbox that doesn't exist.

---

## 4. G2 watchdog + production lifecycle — VERIFIED

- **cron (tmpai2):** `@reboot` → `/data/glm53/status/status_server.py` (serves `OPTIMIZATION_STATUS.md` as HTML on **:8090**, 60 s refresh). `*/5 * * * *` → `/data/glm53/health_watchdog.sh`.
- **Watchdog:** if `:8000/health` is up → clear lock, exit. If a boot is in flight (lock < 40 min) → wait. Else → `fuser /dev/accel/accel*` → **`sudo -S kill -9`** every HPU holder (with the **hardcoded plaintext G2 password**) → `setsid bash /data/glm53/boot_f4ts.sh`.
- **Adopted boot** (`boot_f4ts.sh`): `COOKBOOK=/home/tmpai2/publish_work/fork`, `GLM53_MODEL_PATH=/data/models/GLM-5.3-Flash`, `GLM_F2_DRAFT_PIGGYBACK=1`, `GLM_HPU_GRAPH_ASYNC=1`, `PT_HPU_ENABLE_HPUGRAPH_THREAD=1`, `PT_HPU_QUEUE_SYNLAUNCHES=1`, `GLM_PHASE_TS=1`, `GLM_FP8_MXK=0` → `serve_mtp.sh`.
- **`/tmp/stop_and_boot.sh`** (manual): kills `vllm serve` + HPU holders (hardcoded password), fires a boot script.
- **State at audit:** watchdog **active** (no lock file).

**Implication:** the watchdog **kills HPU processes and reboots** if `:8000/health` drops. Any HPU experiment must **pause the watchdog** (currently `sudo systemctl stop cron`) and **restore** serving + cron on completion — a hard constraint the prompts only partially encode.

---

## 5. Experiment lifecycle controller — REQUIRES HUMAN APPROVAL (design)

No external controller exists; the lifecycle is manual (stop cron → boot → bench → restore → start cron). The watchdog is the only automated actor, and it is a **recovery** actor, not an experiment actor.

**Proposed controller (single-writer, failure-safe):**
```
IDLE -> LOCKED -> BOOTING -> READY -> BENCHING -> RESTORING -> IDLE
              \-> ABORTED -----------------------> RESTORING -> IDLE   (on any failure)
```
- **LOCKED:** acquire a lock that **supersedes** the watchdog's 40-min lock; write an audit line (`ts, actor, exp_id, git_sha, action`). Pause the watchdog (stop cron) *only after* the lock is held.
- **BOOTING → READY:** fire the boot; poll `:8000/health` to a **warm steady state** (N consecutive healthy samples + a throwaway decode that confirms the HPU graph is captured — the timed window must start *after* capture, i.e., past the cold-bench trap).
- **BENCHING:** run the corrected benchmark (§7) + accuracy gate; **record every raw observation (no boot discarded).**
- **RESTORING (always runs, even on ABORT):** restore the adopted boot, verify `:8000/health`, re-enable cron, clear the lock. Idempotent + retried.
- **Audit log:** append-only (`/data/glm53/experiments/audit.log`), one line per transition with git SHA + actor.
- **Ownership:** the controller is a small **external** process (systemd service, or a plain runner). The coordinator/Master has no `bash`, so it *requests* transitions; it never touches HPUs.

**Single-writer rule:** exactly one actor (the controller) may change HPU/serving state. The watchdog, controller, and manual SSH are mutually exclusive via the lock; the watchdog must check the controller's lock (today it checks only its own).

---

## 6. MLflow — VERIFIED (absent)

**MLflow is not part of the system today:** no container, no process, no pip install (VM or G2 venv), no reference in the fork. Experiment tracking is **markdown + git** (`EXPERIMENTS.md`, `docs/experiments/`, `benchmarks/`).

**Consequence:** "Standardize in MLflow" and "Harden MLflow (persistent backend, artifact store, LAN-only, auth)" are **greenfield**, not hardening of a running deployment. Specify: a **persistent** backend (durable SQLite file or Postgres/MariaDB — not in-memory), an **artifact store** (durable local path or S3), **LAN-only binding** (not 0.0.0.0), and **auth** (default MLflow has none). Until then, markdown/git with the §10 schema is the source of truth.

---

## 7. Benchmark + accuracy protocol — VERIFIED (audit) / REQUIRES HUMAN APPROVAL (corrections)

**Accuracy eval (`benchmarks/accuracy/evaluate.py`) — good, keep it.** Paired, deterministic (greedy, `temperature=0`), versioned suite (`suite_v1.jsonl`), strips the `
</think>

`, per-category + aggregate accuracy with uncertainty, and a real **0.5-absolute-pp gate** (`gate` subcommand) that flags CI-overlap before declaring FAIL. Issues: `MAX_TOKENS=128` can truncate long answers (verify the suite's expected lengths fit); the **control must be re-run under identical conditions** (same boot config, same warm state), not a stored number from a different boot.

**Benchmark (`bench_baseline.py`) — must encode the corrected method the team already found:**
- Current: **one** warm-up request, no multi-boot, records only timestamps + metrics (no git SHA, no env/config, no HPU state). `tok_s = completion_tokens / wall` (includes the ~10-token prompt prefill — negligible, but state it).
- The team's own commits establish: **cold-bench trap** (first bench per boot pays graph capture in the timed window) and **boot variance −22/−30/+12 %** (dominates config effects) → bench-twice + multi-boot medians are mandatory.

**Corrected protocol (adopt):**
1. **≥3 boots** (the prompt says "2"; the variance data justifies 3+ so the median is not a 2-point average). Per boot: boot → confirm warm steady state (§5) → bench **twice** → record both.
2. **Separate warm-up from measurement** explicitly: a warm-up pass (graph capture) is discarded; the timed pass starts only after a throwaway decode confirms the graph is live.
3. **Record per run:** git SHA, exact env vars (the boot script's exports), HPU count/allocation, `max_model_len`, `max-num-seqs`, GMU, graph-capture size, chunked-prefill, prefix-caching, checkpoint hash, **all raw observations** (no boot discarded).
4. **Report** the median across boots + per-boot spread (the spread is the uncertainty; a config effect smaller than the boot spread is not significant).
5. **Accuracy gate** runs against the **re-run** control (same conditions), applying the 0.5-pp gate.

---

## 8. Git secret protection — VERIFIED (audit) / REQUIRES HUMAN APPROVAL (plan)

**Exposure (verified):**
- **Not in the repo:** `git grep` at HEAD and `git log -S` for the G2 password and the PAT return **nothing**; no credential/env/`.pem`/`id_rsa` files are tracked; `.git/config` is local/untracked.
- **In local G2 files:** the G2 password is hardcoded in `/data/glm53/health_watchdog.sh` and `/tmp/stop_and_boot.sh`; the **GitHub PAT is in the `origin` remote URL** in `.git/config` (used on every push/fetch, visible in `git remote -v` / any log that prints it).
- **No protection:** `core.hooksPath` = NONE, no non-sample hooks, no `.gitleaks.toml`/`.gitsecrets`, no secret-scanning CI (`ci.yml` is lint-only; `docs.yml` is pages). Gitleaks not installed.

**Plan (adopt):**
1. **Rotate now** (before further pushes): the G2 password, the leaked GitHub PAT (revoke it), and the VM password if it ever reached a repo/log. Rotation is the only real fix for anything already in a URL/log.
2. **Remove secrets from the remote URL**: credential helper / `GIT_ASKPASS` / a short-lived token in a `chmod 600` file outside the repo — not the URL.
3. **Pre-push hook (Gitleaks):** install Gitleaks; add a `pre-push` hook (`core.hooksPath` → a shared hooks dir) that scans the diff and **blocks** on a known-secret match; add a `.gitleaks.toml` with project-specific patterns (HPU model paths, the password shape).
4. **GitHub push protection:** enable **push protection** (secret scanning) + **mandatory code review** on `main`; add a CI job that runs Gitleaks over the full tree.
5. **Watchdog sudo without a plaintext password:** replace `echo "PASS" | sudo -S` with a **dedicated service user with narrow passwordless sudo** for the specific `kill`/`fuser` commands, or a systemd service with the capability — removing the password from the script entirely.
6. **Rotation-on-leak policy:** any detected secret is rotated immediately and logged in the audit trail.

---

## 9. Performance-target gap analysis — CONDITIONAL on the unverified EXP-PHYS dense-read assumption (see BN-001) + NEW proposal

**The bottleneck hypothesis (fork's EXP-PHYS, 2026-11-08 — a THEORETICAL model, UNVERIFIED):** the stock fused-MoE reads **all** local experts' weights every step → **38.1 GB/card/step (304 GB total, FP8) → 15.5 ms/step, batch-independent** — a hard HBM-bandwidth floor on the decode step. **This is an assumption, not a measurement:** the model is a sparse MoE (18B of 320B active per token, 8 of 288 routed experts), so if the kernel reads only the active experts the floor is far smaller and the ceiling higher. **The whole §9 analysis is conditional on the dense-read assumption.** Resolve it via **BN-001** (measure decode step latency vs. batch size; batch-independence ⇒ dense floor, batch-scaling ⇒ sparse reads). Do **not** quote the ~119 tok/s single-stream ceiling as fact until then.

**Roofline (measured vs physics):**

| metric | measured (verified) | physics-max (floor + MTP 1.85) | target | gap |
|---|---|---|---|---|
| decode bs=1 | 36.83 t/s (MTP) / 32.16 (control) | ~119 t/s | 200 t/s | **not reachable by tuning** |
| aggregate @16 (no MTP) | 213–217 t/s | ~1,900 t/s | 800 t/s | feasible (10.5× headroom) |
| prefill @128K | 4,928 t/s | — | 3,000–6,000 t/s | **met** |
| TTFT bs=1 (32K) | 0.14 s (MTP) | — | — | — |

**Conclusions:**
1. **200 t/s bs=1 cannot be reached by config or MTP alone** (physics-max ~119 t/s; the step is floored at 15.5 ms by reading *all* experts). The structural lever is **reading only the active top-k experts** per step (at bs=1 only top-k are needed; if the fused-MoE skips the rest, the bs=1 read drops from 38.1 GB toward (top-k/total)×38.1 GB). *That* + MTP is the only path to 200 t/s.
2. **800 t/s @16 is feasible** (physics-max ~1,900 t/s). The @16 step is ~75 ms for 16 tokens; the weight-read floor is only ~1 ms/token at bs=16 (batch-independent read amortized), so the **non-weight overhead (~59 ms: compute, KV, all-to-all/expert-parallel comm, sync)** must come down, with MTP engaged at bs=16. Levers: expert-parallelism placement, communication reduction, KV handling, MTP-at-batch.
3. **The 4-HPU final target is materially harder.** Halving to 4 cards roughly **doubles the per-card expert weight** (each card reads ~2× the experts) → the bs=1 weight-read floor ~doubles (~31 ms/token) and aggregate ~halves. Re-derive every target for 4 HPUs; the 8-HPU numbers are an upper bound, not the deployment number.
4. **1M context** is capacity-feasible (fork's FEASIBILITY) but the **128K prefill is already 4,928 t/s (~21 s for 105K tokens)** → 1M prefill is minutes, and the KV at 1M (vs 32K/8seq using 64.1 GiB/card) is a large fraction of the 96 GB card — likely infeasible without aggressive KV compression/offload. The 32K→1M jump is a separate workstream, not a config change.

**New research proposal (carried to the RA-track): sparse-expert MoE weight access.** The single-stream target hinges on whether the Gaudi fused-MoE TPC kernel can **read only the routed (active) experts** rather than all local experts each step. This is cross-subsystem (router + HBM + TPC kernel) and is the one change with a plausible path to 200 t/s bs=1. Check against GaudiGrimoire (fused-MoE kernel behavior; whether a grouped/sparse GEMM over a gathered expert subset is expressible) before scoping.

---

## 10. Experiment-tracking schema — REQUIRES HUMAN APPROVAL (design)

Every experiment record (markdown now, MLflow later) must carry:
- **ID**: `EXP-<area>-<seq>` (e.g., `EXP-MTP-001`) + the **full 40-hex git SHA** of the code under test.
- **Baseline reference**: the exact control experiment ID + SHA it is compared against (never a bare number).
- **Parameters**: checkpoint hash + precision, HPU count/allocation, TP/EP, `max_model_len`, `max-num-seqs`, GMU, graph-capture size, chunked-prefill, prefix-caching on/off, all launch env vars, MTP k.
- **Method**: boot count (≥3), warm-up vs timed separation, reps, prompt/output lengths, batch/concurrency, decoding settings.
- **Metrics**: per-run raw observations (all boots kept) + median + spread; decode (bs=1, @8, @16), prefill ladder, TTFT, HBM/card, power.
- **Accuracy**: the paired 0.5-pp gate verdict (control vs treatment, same conditions) + per-category drops.
- **Verdict**: VERIFIED / FAILED / INCONCLUSIVE (with reason, e.g., "effect < boot spread") — and the accuracy gate must pass or the result is explicitly marked failing/inconclusive.
- **Artifacts**: paths to the raw bench JSON + accuracy JSON (never delete a run).

---

## 11. Corrected agent workflow + ownership — REQUIRES HUMAN APPROVAL (design)

**Single-writer per resource:**
- **Code** → `gaudi-implementation` only.
- **Experiments / HPU state** → the **lifecycle controller** (§5) only; no agent touches HPUs directly.
- **Benchmarks / accuracy** → the **verification runner** (§3b) only; the controller runs them, the runner reads results.
- **Docs / experiment records** → implementation writes its own experiment reports; **research** writes `docs/research/` (read-only elsewhere).
- **Production (serving/watchdog)** → the controller (restore) + the watchdog (recovery); no agent edits the watchdog or production boot except via a reviewed, approved change.
- **Git push** → implementation only (with the §8 pre-push Gitleaks gate); reviewer/research have no push path in the corrected model.

**Human approval gates:** secret rotation (§8), permission changes (§3), lifecycle-controller deployment (§5), any watchdog/boot change, and the first controlled end-to-end workflow test.

**The Master's actual role (corrected):** a **coordinator** — orchestration only (spawn/inspect/send/close workstreams, load skills, MCP, memory). It does **not** write code, run benchmarks, touch HPUs, or SSH. It delegates: code→implementation, verification→runner, recovery→controller. Its "persist proposals" becomes: write to `docs/research/` **via** the implementation/research worker, not via its own (nonexistent) bash.

---

## 12. Prompt corrections (4) — REQUIRES HUMAN APPROVAL

1. **"2 boots" → "≥3 boots."** Measured boot variance (−22/−30/+12 %) means a 2-boot average is not a stable median; ≥3 boots with median + spread is the minimum for a quantitative claim. (The bench-twice-per-boot rule stays.)
2. **"GLM-MTP-INIT" is init-only.** It is a *boot/init* marker (graph-capture / init phase), **not** a steady-state throughput signal; it must not be read as a number or used as the timed window. (Recent "chain-mode production crash" + "graphs-on verification" commits show INIT markers get overwritten by the restore — confirm before relying on them.)
3. **Research-artifact vs confidential boundary.** `docs/research/` + experiment records are **sanitized research artifacts** (shareable). They must **never** contain secrets, the HPU reset path, or production credentials. The 7 sanitized facts (§13) are the allowed content; raw creds stay in the (rotated, protected) store.
4. **Recovery → external controller.** "The agent stops cron and reboots on failure" becomes "the **lifecycle controller** owns recovery; agents request it and never act on HPU state directly." The watchdog stays as the *last-resort* recovery actor and must respect the controller's lock.

---

## 13. The 7 sanitized technical facts

1. **Decode is HBM-bandwidth-bound**: the stock fused-MoE reads **all** local expert weights every step — 38.1 GB/card (304 GB total, FP8) → a **15.5 ms/step weight-read floor, batch-independent**.
2. **200 t/s single-stream is not reachable by tuning or MTP alone** (physics-max ~119 t/s); it requires **reading only the active top-k experts** per step, plus MTP.
3. **800 t/s @16 is feasible** (physics-max ~1,900 t/s, ~10.5× headroom); the @16 step's ~59 ms of non-weight overhead (compute/KV/expert-parallel comm/sync) + MTP-at-batch are the levers.
4. **The 4-HPU final deployment roughly doubles the per-card expert weight → ~doubles the bs=1 weight-read floor and ~halves aggregate**; all targets must be re-derived for 4 HPUs.
5. **Turnstone permissions are kind-based + allowlist-filtered + approval-gated, with no sandbox and no restricted command executor**: the coordinator (Master) has no `bash`/write tools; the interactive Reviewer's `bash` makes it not-read-only; only the Research allowlist is genuinely read-only.
6. **The benchmark was capture-polluted** (first bench per boot pays HPU-graph capture in the timed window; boot variance −22/−30/+12 % dominates config effects) → bench-twice + multi-boot (≥3) medians are mandatory.
7. **Multiple plaintext secrets exist with no protection**: the G2 password is hardcoded in the cron watchdog + stop/boot scripts; the GitHub PAT is in the `origin` remote URL; no git hooks, no Gitleaks, no secret-scanning CI. (Verified absent from the committed tree/history — local files only.)

---

## 14. The 3 architectural decisions / questions (need human input)

1. **Reviewer/Verification model (§3):** Turnstone cannot express "run only approved commands" (`bash` is all-or-nothing, no restricted executor). Choose: (a) accept prompt-level only, **(b) split into a read-only `code-reviewer` (no `bash`) + a `verification-runner` that has `bash` but no G2/HPU/git creds (recommended)**, or (c) isolate verification in a separate credentialed container. Which?
2. **Experiment lifecycle controller (§5):** production is auto-recovered by the G2 watchdog (cron `*/5`, kills HPUs + reboots on `:8000/health` down), and there is **no** external experiment controller. Choose: (a) keep the manual stop-cron/boot/bench/restore workflow, **(b) deploy a small external lifecycle controller (IDLE→LOCKED→BOOTING→READY→BENCHING→RESTORING, always-restore, append-only audit log) that pauses the watchdog via a lock (recommended)**, or (c) model it as a Turnstone coordinator workstream (note: the coordinator has no `bash`, so it cannot itself touch HPUs). Which, and who implements it?
3. **Secret handling + the watchdog's sudo (§8):** the G2 password is hardcoded in the watchdog/stop scripts (needed for `sudo -S kill`). Choose: **(a) rotate all secrets now + move them out of scripts/URLs (recommended)**, with the watchdog switched to a **narrow passwordless-sudo service user** (no plaintext password in any script), or (b) keep the password in the script but `chmod 600` it (weaker — still a plaintext secret on disk). Which, and approve the immediate rotation?

---

*Research artifact. No fork files modified, no experiments run, no HPUs touched. All designs are REQUIRES HUMAN APPROVAL; all implementation items remain BLOCKED pending that approval.*
