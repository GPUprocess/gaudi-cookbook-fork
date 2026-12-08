# Metrics Snapshots (Research's readable data source)

**Why this exists:** the **Research persona has no `bash`** and therefore no live dashboard / Prometheus-API access. It works from **artifacts**, not live hosts. This directory is that artifact channel for performance numbers.

**Convention (each session):**
- The **Implementation agent** writes `research/snapshots/perf-<YYYY-MM-DD>.md` (one file per day/session; keep older files, never delete).
- Each file carries the **headline verified numbers**, **their protocol** (boots, passes, git SHA, config, MLflow run ID), **MLflow run IDs**, and **dashboard links** (Grafana :3001) so anyone with access can follow through.
- **Never a number without its protocol.** A figure without boots/passes/SHA/config is not a verified number — mark it `theoretical` or `unmeasured`.
- The **Research agent** reads the latest snapshot + `research/bottlenecks/REGISTER.md` + the Implementation Bottleneck & Performance Report + the Reviewer verdicts. It does **not** need live dashboard access.

**Template:** see `perf-template.md`.

**Status of the mechanism:** IMPLEMENTED (directory + template in place; the first populated `perf-<date>.md` is written by the Implementation agent in the first normal session, when a measurement exists). No performance experiment was run in this (setup) assignment.
