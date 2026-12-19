# Review verdict — GLM-5.3-Flash G2 · Session-1 Stage-2 handoff (2026-12-19)

- **Date:** 2026-12-19 (verification window 16:30–17:10Z, G2 NTP clock; container clock now agrees with G2)
- **Reviewer:** gaudi-reviewer persona, model `Qwen435ba3bFP8` — independent of the Implementation agent (GLM53flash). Read-only verification; no source edits, no HPU work, no boots, no lock acquisition, no push.
- **Scope:** the 8 claims of the Implementation agent's Stage-2 (Session 1) handoff, 2026-12-19.
- **What this pass is NOT:** Session 1 was the non-HPU bootstrap session — no benchmark, no serving boot, no accuracy suite was claimed or run, so there is no performance number and no accuracy-gate number to re-measure. Accuracy-taxonomy axes 2 (numerical equivalence), 3 (model quality / 0.5-pp gate) and 4 (performance regression) are **not applicable** to this handoff; this verdict covers **axis 1 (functional/record correctness)** of the handoff claims. No MLflow run was logged by the Reviewer because no independent bench/accuracy re-run occurred (MLflow duty attaches to re-runs; the run-inventory audit that *did* happen is recorded below with timestamps).

## Verdict table

| # | Claim | Verdict | Key evidence |
|---|-------|---------|--------------|
| 1 | Thread A orphan kill → box clear | **PASS** | no EngineCore/resource_tracker/vLLM procs; fuser empty; :8000 silent; 8×768 MiB, AIP 0%, 0 uncorrectable |
| 2 | experiment.lock absent = FREE | **PASS** | `/data/glm53/experiment.lock` — No such file; never materialized |
| 3 | Fork state (branch/HEAD/clean/+4) | **PASS** | HEAD `8bb85375…3506`, `## glm53-flash...origin/glm53-flash [ahead 4]`, zero dirty files |
| 4 | Commit 8bb8537 audit (3 files, append-only, sanitized, no engine code) | **PASS** (1 trivial discrepancy: **+96** lines, not +95) | numstat 67+17+12, 0 deletions; name-status A/A/M; 0 secret hits; no vllm/ports/kernels/fixes paths |
| 5 | BN-001 fork-source check (3 answers + SUSPECTED status) | **PASS** | every file:line anchor verified in deployed tree; independent Grimoire calls reproduce cited text; status rules respected |
| 6 | Mirror sync (SESSIONS/SYNTHESIS/BN-001/EXPERIMENTS/5 root files/MIRROR docs) | **PASS** (minor notes) | md5-identical SESSIONS.md, PRIOR_WORK_SYNTHESIS.md (also BN-001 + EXPERIMENTS.md byte-identical); sync-set documented |
| 7 | MLflow server up, ~4 experiments, 0 runs | **PARTIAL** | server 200 OK, exactly 4 experiments ✓; **"0 runs" is false** — 10 runs exist (5 stubs created today + 3 canary-era + 2 zombies); 0 *measured results* is true |
| 8 | Watchdog disabled | **PASS** | crontab line commented `# [A5.8 DISABLED 2026-12-07]`; watchdog.lock absent |

**Overall: CONDITIONAL PASS** — 7 PASS, 1 PARTIAL (claim 7 wording), 0 FAIL, 0 UNVERIFIED. Conditions are record-accuracy fixes, none blocking; push remains owner-gated (human approval #6).

---

## Per-claim detail

### Claim 1 — Thread A orphan kill / box clear — PASS

Commands run on G2 (read-only), 16:36Z:

- `ps -eo pid,etime,args | grep -E 'EngineCore|resource_tracker' | grep -v grep` → **no matches** (exit 1).
- `ps -eo pid,args | grep -iE 'vllm|api_server' | grep -v grep` → **no matches**.
- `fuser -v /dev/accel/*` → **empty** (exit 1).
- `ss -tlnp` filtered on `:8000` → **no listener**.
- `hl-smi`: all 8× HL-225 at **768 MiB / 98304 MiB**, **AIP-Util 0%**, Compute 0%, **Volatile Uncorrectable Events 0** on every card, temps **30–37 °C**, power 60–96 W / 600 W cap, no compute processes listed.

Matches the claimed post-kill state exactly (768 MiB baseline, AIP 0%, 30–38 °C band — measured 30–37). The historical detail (pids 1547559/1547560, started Dec 5 01:36:15, age 14d04h53m, SIGTERM-only, exited <10 s, rc=0) cannot be re-verified now that the processes are gone — their absence is itself consistent with the kill; accepted as recorded, marked as such.

### Claim 2 — experiment.lock convention — PASS

`ls /data/glm53/experiment.lock` → `No such file or directory`; a listing of `/data/glm53/` shows no lock file. Convention (absent/empty = FREE) honored; lock never acquired this stage. Consistent with SESSIONS.md ("lock free (no lock file existed; convention established this session)").

### Claim 3 — fork state — PASS

- `git rev-parse --abbrev-ref HEAD` → `glm53-flash`
- `git rev-parse HEAD` → `8bb853752868cb2a5ea8ec58a783cc77e4833506` (exact match)
- `git status --porcelain -b` → single line `## glm53-flash...origin/glm53-flash [ahead 4]` — **zero** modified/untracked files (re-checked after all my reads: still clean).
- `git rev-list --count origin/glm53-flash..glm53-flash` → `4`.

### Claim 4 — commit 8bb8537 audit — PASS (one trivial discrepancy)

`git show --stat 8bb8537` / `--numstat`:

| File | +/- | Status |
|---|---|---|
| `research/sessions/SESSIONS.md` | +17 / −0 | Added (new) |
| `research/PRIOR_WORK_SYNTHESIS.md` | +67 / −0 | Added (new) |
| `research/bottlenecks/BN-001-expert-weight-hbm-traffic.md` | +12 / −0 | Modified |
| **Total** | **+96 / −0** | 3 files |

- **"Exactly 3 files"** ✓. **"+95 lines"** — actual is **+96** (off-by-one in the handoff text; the BN-001 "+12" matches exactly). Trivial; the file count and zero-deletion properties, which are what matter, hold.
- **No deletions of existing content** ✓: numstat delete column is 0 for all three files; `git diff --name-status 8bb8537^ 8bb8537` = A / A / M.
- **BN-001 append-only** ✓: the diff is a single hunk `@@ -48,3 +48,15 @@` appending after the existing "Next measurements" list; prior content untouched (0 deletions).
- **No engine code** ✓: `git show 8bb8537 --name-only` filtered on `^(vllm|vllm-gaudi|ports|kernels|fixes)/` → none. Record-only commit, per owner commit policy.
- **Sanitization** ✓: exact-pattern grep (`7Lj7|sshpass|SSHPASS|192.168.|BEGIN…PRIVATE|password|api[_-]?key`) over all three committed blobs → **0 hits each** (earlier broad grep hits were the English word "token" in prose — false positives). Broader sweep over the full unpushed diff (849 lines, `origin/glm53-flash..glm53-flash`): 0 hits; **no IPv4 literals, no `tmpai2` anywhere**. Author identity `GPUprocess <GPUprocess@users.noreply.github.com>` — no personal or credential data.
- **Forensics (reflog):** `bab200d` → `8bb8537` is an amend. The amend (a) **added the clock-skew note** and (b) corrected the SESSION END timestamp from the skewed `07:11Z` to true-UTC `16:16Z`, replacing a `[SHA]` placeholder with a `git log --grep` pointer. The final committed content is internally consistent in the true-UTC frame (see clock note below). Author date 16:06:49Z (original `bab200d`), committer 16:20:52Z (amend) — the amend happened *after* the END line was written, consistent sequence.

### Claim 5 — BN-001 fork-source check — PASS

All anchors verified by direct read of the deployed tree (`/opt/glm53/vllm-gaudi`, editable install, `vllm_gaudi 0.26.1.dev0+gb059f9c95`):

| Claimed anchor | Verified content | ✓ |
|---|---|---|
| `hpu_fused_moe.py:149` | "A dense pass is used (every token through every local expert, masked by the routing weight) to keep static shapes, which the HPU graph compiler requires" | ✓ |
| `hpu_fused_moe.py:230` | "# The dense pass above reads EVERY local expert's weights for every token (E_local expert-weight reads)…" under the "Decode-time expert gather (bandwidth reduction)" header (:229) | ✓ |
| `hpu_fp8.py:298` | marker `[gaudi-fix:fp8-moe-gather]` + the `_gaudi_fix_moe_gather_apply` call at :299–300 | ✓ |
| `hpu_fp8.py:352` | `_HPU_MOE_GATHER = _gaudi_fix_os.environ.get("VLLM_HPU_MOE_GATHER", "0")…` → default "0" = **OFF** | ✓ |
| `hpu_fp8.py:534` | `def _gaudi_fix_moe_gather_apply(...)` ("The v0.30.0 gate: gather only while it wins, else the stock fused op") | ✓ |
| `hpu_fused_moe.py:523` | `layer.moe_op = VllmMixtureOfExpertsOp(...)` | ✓ |
| `extension/ops.py:674` | `class VllmMixtureOfExpertsOp(VllmMixtureOfExpertsOpBase)` | ✓ |
| `extension/ops.py:747, :788` | `return torch.ops.hpu.mixture_of_experts(...)` (both the plain and the grouped/expert-slice legs) | ✓ |
| chain: `hpu_fp8.py:157` class `HPUFp8MoEMethod`, `:220` `apply_monolithic`, `:284` `_q21_moe_gate(...)` call, `:555–558` gate | gate reads `GLM_Q21_MOE` default "0" → **fail-closed OFF** | ✓ |

Adopted boot: `/data/glm53/boot_restored.sh` sets **none** of `VLLM_HPU_MOE_GATHER` / `GLM_Q21_MOE` / `VLLM_HPU_FORCE_CHANNEL_FP8` → both gates OFF → decode MoE runs `VllmMixtureOfExpertsOp` → `torch.ops.hpu.mixture_of_experts` (the Habana fused op). The three answers are **consistent with the code I read**. Fork fix source `fixes/fp8-moe-gather/apply.py` (backport of vllm-gaudi #1731, default-off, ratio 0.4) matches the BN-001 description.

**Independent Grimoire verification** (my own `mcp__GaudiGrimoire__search` calls, not trusting Implementation's citations): reproduced both cited chunks verbatim — `vllm_gaudi/ops/hpu_fused_moe.py:180–205` ("The dense pass above reads EVERY local expert's weights for every token … only G = min(E_local, tokens * K) experts stream from HBM … the dominant single-stream decode cost") and `vllm_gaudi/ops/hpu_fp8.py:389–418` (`use_gather = (_HPU_MOE_GATHER and activation == "silu" and …)`). **Discrepancy (D2):** my calls and `describe_source` show the `vllm-gaudi` source pinned/ingested at **`3cfd5702`** (current, `update_pending: false`), not `d76518a1` as the BN-001 citation states. Line anchors are identical; the citation should record both pins.

**Status rule check:** BN-001 staying **SUSPECTED** is *correct* per REGISTER.md: CONFIRMED requires a compliant measurement (≥3 boots per config, discard capture-contaminated first pass, medians + spread); the fork-source check is source-verified evidence that closes the existence questions (dense pass inherited; gather present; decode op identified) but the re-scoped question — the binding resource at bs=1 — is unmeasured, and the SUSPECTED entry names the confirming measurement (Session-2 batch-scaling, bs 1→16). No premature CONFIRMED. ✓

### Claim 6 — mirror sync — PASS (minor notes)

Verified on the VM mirror (local read, no SSH):

- `research/sessions/SESSIONS.md` — present, contains SESSION START (01:35Z) + SESSION END (16:16Z), the Acceptance (A5.5) block, and the clock-skew note (line 11). ✓
- `research/PRIOR_WORK_SYNTHESIS.md` — present. ✓
- `research/bottlenecks/BN-001-…md` — present, "## Fork-source check (Session 1, 2026-12-19)" at line 52. ✓
- `EXPERIMENTS.md` — present; first line is exactly `# EXPERIMENTS.md — experiment index`. ✓
- 5 root state files — ACCURACY.md, BASELINE.md, CURRENT_STATE.md, DECISIONS.md, EXPERIMENTS.md all present. ✓
- MIRROR sync-set — `/opt/g2-mirror/ops/MIRROR.md` (VM-side canonical doc) and fork `docs/MIRROR.md` both document the Session-1 extension ("root state files (added 2026-12-19, Session 1): EXPERIMENTS.md, BASELINE.md, CURRENT_STATE.md, DECISIONS.md, ACCURACY.md") and the rsync command. ✓
- **md5 comparisons (fork on G2 vs mirror):** SESSIONS.md `d958ef92…` == `d958ef92…` ✓; PRIOR_WORK_SYNTHESIS.md `1d7ec147…` == `1d7ec147…` ✓ (byte-identical, as expected). Bonus: BN-001 (`3baff5f0…`) and EXPERIMENTS.md (`29ec3a9d…`) also byte-identical.

Notes: (i) the claim's path `ops/MIRROR.md` inside the fork does not exist — the doc lives at `/opt/g2-mirror/ops/MIRROR.md` (VM-side only, by design, "never synced from G2") plus the git-excluded `docs/MIRROR.md` in the fork (`.git/info/exclude` line 8 — intentional, not an accident); (ii) **TASKS.md is stale on the mirror** (fork `f9143cc6…` vs mirror `67922`-byte Nov-19-era copy, different md5) — TASKS.md is outside the audited sync set; refresh at next sync (D4).

### Claim 7 — MLflow — PARTIAL (server ✓, "0 runs" ✗ as wording)

- `POST /api/2.0/mlflow/experiments/search` → **HTTP 200**; exactly **4 experiments**: `Default` (0), `setup-a5-canary-1796530774` (1), `setup-a5-canary` (2), `mlflow-skill-test` (3). "~4 experiments" ✓.
- **"0 runs logged" is false** as of 16:5xZ. `runs/search` over all four experiments returns **10 runs**: exp0 `p6-postgres-cutover-test` (FINISHED, Dec-5 20:25Z); exp1 two zombie stubs (RUNNING, start_time=0); exp2 `big-snake-838` (FINISHED, Dec-6 04:27Z); exp3 **five runs created 2026-12-19 03:41–05:40Z**, all RUNNING, none carrying experiment data (one carries only the connectivity param `final_check_param=ok` + 1 trivial metric; spot-checked two runs: no metrics/params/tags of substance).
- The *substantive* reading — **no measured experiment results exist** — is true and consistent with Session 1 being a non-measurement session ("reviewer verdicts: n/a (no HPU work)"). The claim's wording should be corrected to "0 runs with measured results (10 runs exist: 5 skill-test connectivity stubs from today, 3 canary-era, 2 zombie stubs)" whenever the record is next touched (D3). No correctness impact on any Stage-2 claim.

### Claim 8 — watchdog — PASS

- `crontab -l` → line 2: `# [A5.8 DISABLED 2026-12-07] */5 * * * * /data/glm53/health_watchdog.sh` — commented out, exactly as claimed; no active watchdog line.
- `watchdog.lock` absent at `/tmp/`, `/data/glm53/`, and `~` (all three checked).

---

## Clock-skew check (requested caveat)

G2 `date -u` (NTP-synchronized): 16:36Z then 17:0xZ during this pass; the review container's clock now reads the same frame (17:07Z) — consistent with the documented mid-session correction. SESSIONS.md timestamps **are internally consistent in the true-UTC frame**: START `01:35Z` → original commit `bab200d` authored `16:06:49Z` (with the skewed `07:11Z` END) → amend to `8bb8537` committer `16:20:52Z` with END corrected to `16:16Z`. The committed record carries the clock note itself; early-session tool logs showing ~9 h-early times are explained and quarantined to the pre-correction frame. The `bab200d` reference inside the clock note is a dangling ref (superseded by the amend) but is *historically accurate* — it names the commit the note was added in; harmless (D5).

## Discrepancies (none blocking)

| ID | Discrepancy | Severity |
|----|-------------|----------|
| D1 | Claim 4 says "+95 lines"; actual +96 (off-by-one in handoff text) | trivial |
| D2 | BN-001 Grimoire citation pins `d76518a1`; the corpus source is currently pinned/ingested at `3cfd5702` (line anchors identical). Record both pins on next touch | low |
| D3 | Claim 7's "0 runs logged" is literally false (10 runs; 0 measured results). Correct the wording on next touch | low |
| D4 | TASKS.md stale on the VM mirror (fork ≠ mirror md5); outside the audited sync set | low |
| D5 | SESSIONS.md clock note references `bab200d`, which the amend superseded (dangling but historically accurate) | trivial |
| D6 | Claim 1's historical kill detail (pids, SIGTERM, <10 s exit) is not re-verifiable post-hoc — absence of the processes is consistent; accepted as recorded | note |

## Sign-off queue — per-commit publishability (human approval #6: git push)

All five commits scanned for credentials/secrets/IPs (`git diff origin/glm53-flash..glm53-flash`, 849 lines: 0 hits; no IPv4 literals; no `tmpai2`; no private keys):

| Commit | Content | Sanitized | Consistent with tree | Fit to publish |
|---|---|---|---|---|
| `8fe8445` governance: workflow/register/mirror/session-1 staging | 15 files, +585/−2 (docs/research, BN-001..007, REGISTER, snapshots, TASKS) | ✓ | ✓ (register/BN docs are referenced by the later commits) | **YES** |
| `d3fe116` targets: 4-HPU target definition (A5.8 reframe) | 3 files (BN-004, REGISTER, perf-template) | ✓ | ✓ (BN-004 row 24 + register header) | **YES** |
| `d0cac1b` register: accuracy taxonomy (A7) | 1 file (BN-007 +31) | ✓ | ✓ (BN-007 row 27) | **YES** |
| `8bb8537` session-1 record | 3 files, +96/−0, append-only, record-only | ✓ | ✓ (mirror byte-identical) | **YES** |
| this review commit | 1 file (this verdict) | ✓ (no credentials; paths only) | ✓ | **YES** |

Notes: the owner's commit policy (commit engine-optimization work; discard unrelated) postdates these four governance/record commits — per instruction they are flagged, **not deleted**; the push decision (owner go/no-go, gated #6) governs. Reflog forensics: `8fe8445` is an amend of `f91b218` (both local-only, unpushed); the `f8032d4` reset (HEAD~1) predates all four and touched nothing unpushed — unpushed lineage is coherent. **I did not push.**

## Overall verdict

**CONDITIONAL PASS.** 7/8 claims PASS, 1 PARTIAL (claim 7 wording only), 0 FAIL, 0 UNVERIFIED. The box is verifiably clear, the fork state and the sanctioned commit are exactly as claimed, the BN-001 fork-source answers are source-verified line-by-line and independently Grimoire-reproduced, the mirror is byte-identical where it matters, and the watchdog is disabled. The only substantive correction is claim 7's "0 runs" wording; the conditions (D1–D4) are record-accuracy fixes for the next touch of each record, not rework.

**Reviewer sign-off:** I (Qwen435ba3bFP8, gaudi-reviewer) sign off, 2026-12-19T17:1xZ, on (a) the Stage-2 handoff claims as tabled — 7 PASS / 1 PARTIAL / 0 FAIL; and (b) the publishability of `8fe8445`, `d3fe116`, `d0cac1b`, `8bb8537` and this verdict commit for the owner-gated push (human approval #6). **This sign-off is not a human approval**; the push requires the owner's go/no-go. Escalations to the owner: the push decision (#6, already raised) and the D1–D4 record corrections (batch them into Session 2's first record commit).

## Verification log (commands actually run, for audit)

On G2 over SSH (SSHPASS-env recipe, read-only): `ps`/`grep` process scans; `fuser -v /dev/accel/*`; `ss -tlnp`; `hl-smi`; `ls /data/glm53/experiment.lock`; `crontab -l`; `git rev-parse/status/log/show/diff/numstat/name-status/reflog/cat-file/config` on the fork; `sed -n` anchor reads of `/opt/glm53/vllm-gaudi/vllm_gaudi/ops/{hpu_fused_moe,hpu_fp8}.py` and `vllm_gaudi/extension/ops.py`; `grep` for `_q21_moe_gate`/`GLM_Q21_MOE`/env vars; `md5sum` of fork files; `pip show vllm-gaudi`; secret greps over committed blobs and the full unpushed diff. Locally: `curl` against the MLflow REST API (`experiments/search`, `runs/search` ×4, `runs/get` ×2); `md5sum`/`head`/`find`/`cat` over `/opt/g2-mirror/`; `read_file` of REGISTER.md; two `mcp__GaudiGrimoire__search` calls + `describe_source(vllm-gaudi)`. Nothing was modified on G2 or the mirror except this verdict file (written via scp + one local git commit).
