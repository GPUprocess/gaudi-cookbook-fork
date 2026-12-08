# G2 HPU Metrics Reference (sanitized — for the fork)

**Date:** 2026-12-05. **Scope:** the Gaudi 2 HPU metrics exposed by the VM-side observability poller (read-only `hl-smi` over SSH, no G2 install) and the vLLM serving metrics. **Sanitized:** no internal addresses, no credentials, no model paths. The authoritative private version (with host-specific detail + the full `hl-smi` field enumeration) is not in the fork.

## Why this exists

The decode is suspected **HBM-bandwidth-bound** (BN-001) and the @16 aggregate has a large **non-weight overhead** (BN-002). To measure those — not theorize them — the observability stack exposes the HPU's HBM-bandwidth, clock/throttle, power, and temperature signals at ~20 s resolution. This reference is the single place that maps each Prometheus metric to its `hl-smi` source + meaning, so a figure can always be labeled `measured` / `derived` / `theoretical`.

## G2 HPU metrics (per HPU, labels `hpu="0..7"`)

**Direct (from `hl-smi -Q`):**

| metric | `hl-smi` source | meaning |
|---|---|---|
| `g2_hpu_utilization_aip_percent` | `utilization.aip` | per-card compute (AIP) utilization % (aggregate across AIP engines) |
| `g2_hpu_utilization_memory_percent` | `utilization.memory` | per-card HBM bandwidth utilization % (fraction of the sample period the memory bus was active) |
| `g2_hpu_hbm_bandwidth_util_percent` | `utilization.memory` | **semantic name** of the above (same value) |
| `g2_hpu_memory_used_bytes` / `g2_hpu_memory_total_bytes` | `memory.used` / `memory.total` | HBM used / total (bytes) |
| `g2_hpu_temperature_celsius` | `temperature.aip` | on-chip (AIP) temperature |
| `g2_hpu_power_watts` | `power.draw` | power draw |
| `g2_hpu_power_max_watts` / `g2_hpu_power_limit_watts` | `power.max` / `power.limit` | power max / limit (W) |
| `g2_hpu_clock_mhz` | `clocks.current.soc` | SOC clock |
| `g2_hpu_clock_max_soc_mhz` / `g2_hpu_clock_limit_tpc_mhz` | `clocks.max.soc` / `clocks.limit.tpc` | max SOC clock / TPC clock limit |
| `g2_hpu_power_violation_seconds` / `g2_hpu_thermal_violation_seconds` | `stats.violation.power` / `.thermal` | cumulative time under power / thermal throttle |
| `g2_hpu_hbm_temperature_celsius` | full `hl-smi -q` (HBM 0-5 Temp, max) | HBM memory temperature (distinct from on-chip) |
| `g2_hpu_throttle_reason{reason=...}` | full `hl-smi -q` (Clocks Throttle Reasons) | active clock-throttle reason (0/1): `hw_slowdown` / `thermal_slowdown` / `power_slowdown` |
| `g2_hpu_up` | scrape success | 1 if the last `hl-smi` scrape was valid |

**Derived (labeled DERIVED):**

| metric | formula | meaning |
|---|---|---|
| `g2_hpu_hbm_bandwidth_gbs` | `utilization.memory% × 2450 / 100` | **absolute** HBM bandwidth (GB/s). Peak **2450 GB/s (2.45 TB/s)** — GaudiGrimoire tier B (Intel Gaudi 2 whitepaper + launch fact sheet + all 19 docs.habana.ai mirrors). **The BN-001 instrument.** |
| `g2_hpu_clock_ratio` | `clocks.current.soc / clocks.max.soc` | current/max SOC clock ratio; < 0.9 = throttled. **The BN-006 instrument.** |

**Lock state:** `g2_experiment_lock`, `g2_experiment_lock_age_seconds`, `g2_watchdog_lock`, `g2_experiment_lock_stuck_threshold_seconds` (configurable threshold, default 21600 s).

## G2 NIC metrics (per host NIC, label `iface`)

**Direct (from the host `/sys/class/net/<iface>/statistics`, read-only over SSH — NOT `hl-smi`):**

| metric | source | meaning |
|---|---|---|
| `g2_nic_rx_bytes_total` | `/sys/class/net/<iface>/statistics/rx_bytes` | cumulative bytes received (counter; only UP non-lo NICs with a real link speed) |
| `g2_nic_tx_bytes_total` | `/sys/class/net/<iface>/statistics/tx_bytes` | cumulative bytes transmitted (counter) |
| `g2_nic_speed_mbps` | `/sys/class/net/<iface>/speed` | the NIC link speed (Mbps; the denominator for the utilization %) |

**Derived (in the G2 Hardware dashboard, not the poller):**
- NIC throughput (Gb/s): `rate(g2_nic_rx_bytes_total[1m]) * 8 / 1e9` (and the `tx` equivalent).
- NIC utilization %: `rate(g2_nic_rx_bytes_total[1m]) * 8 / (g2_nic_speed_mbps * 1e6) * 100` (and the `tx` equivalent).

> The Gaudi **HCCS NICs** (`enpXXXs0dYY`) are internal to the cards (down, 0 traffic) and are **excluded** — only the UP host data NICs (currently `enp79s0f0` / `enp79s0f1`, 1000 Mbps each) are emitted. The inter-card (HCCS) volume is a separate gap (below).

### HBM peak — citation + the two traps

- **2450 GB/s (2.45 TB/s)** is the Gaudi 2 HBM2e card peak (GaudiGrimoire tier B).
- ⚠ A vendor datasheet prints **"2.45 GB/sec"** — a **1000× units typo**; do not use it.
- ⚠ libSynapse's internal cost model uses **1945 GB/s** (a software model, not the spec); do not use it for the instrument.

### Known gaps (NOT measurable via `hl-smi` — stated plainly, not fabricated)

- **Per-engine MME / TPC utilization:** `hl-smi` exposes only `utilization.aip` + `utilization.memory`; there is **no** `utilization.mme` / `utilization.tpc` / per-engine breakdown. The MME-vs-TPC split (the BN-002 decomposition) needs the **Intel Gaudi Profiling subsystem** (a device-side profiling run — see below). Do not fabricate an `mme_utilization` metric.
- **Inter-card (HCCS) communication volume:** the inter-HPU collective traffic is not exposed by `hl-smi` (internal to the card cluster). Needs the profiler / HCCL stats.

## How to get the per-engine MME / TPC data (Intel Gaudi Profiling — owner-gated, not run from the poller)

The MME-vs-TPC split (the BN-002 decomposition) is **not** in `hl-smi`. It comes from the **Intel Gaudi Profiling subsystem** — a device-side profiling run during a benchmark (owner-gated; it perturbs the run, so it is **not** part of the continuous ~20 s poller). Steps (GaudiGrimoire tier B, docs.habana.ai Profiling/Intel_Gaudi_Profiling/Configuration + Getting_Started):

1. Configure the session (the `hl-prof-config` CLI): `hl-prof-config -e off -phase=multi-enq -g 1-20 -s <session>` (capture graph launches 1-20).
2. Enable it for the run: `export HABANA_PROFILE=1` (loads the default config; override the config path with `HABANA_PROF_CONFIG=<path>`).
3. For vLLM, the phase-scoped trace: `VLLM_PT_PROFILE=<phase>_<batch>_<size>_<hpu_graph>` (e.g. `decode_16_256_t` = decode, batch 16, 256 blocks, HPU graph on).
4. Output: a `<session>.hltv` trace — open it at https://hltv.habana.ai/ to inspect **MME execution time + kernel activity, TPC execution, H2D/D2H transfers, and the operator execution timeline**.

This is the instrument that fills the BN-002 MME-vs-TPC gap; until it is run, the gap is stated plainly (above) and **no `mme_utilization` metric is fabricated**.

## vLLM serving metrics (source-verified against vLLM v0.26.1)

`vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:time_to_first_token_seconds` (histogram), `vllm:inter_token_latency_seconds` (histogram), `vllm:kv_cache_usage_perc` (gauge, 0-1), `vllm:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total` (Counters — the MTP acceptance signal), `vllm:num_preemptions_total` (Counter), `sum(rate(vllm:request_success_total))` (Counter, summed over `finished_reason`).

> Counters (`prometheus_client.Counter`) are exposed with a `_total` suffix; the source registers them without it. The ITL metric is `inter_token_latency_seconds` (not the legacy `time_per_output_token_seconds`); the KV-cache gauge is `kv_cache_usage_perc` (not the legacy `gpu_cache_usage_perc`).

## How to read them (roofline)

- **BN-001 (expert-weight HBM traffic):** during a decode, watch `g2_hpu_hbm_bandwidth_gbs` (and `_util_percent`). If it is high and **batch-independent** (same at bs=1 and bs=16), the step is HBM-bandwidth-bound by expert-weight reads. If it scales with batch, the reads are sparse (active experts only).
- **BN-006 (boot-to-boot variance):** `g2_hpu_clock_ratio < 1.0` + an active `g2_hpu_throttle_reason` = a card is clock-throttled (a boot-variance confound). `stats.violation.*` counters accumulate the throttle time.
- **Card-to-card variance:** compare the per-`hpu` series (max−min) — a hot/slow card shows up as an outlier in temp/clock/power/bandwidth.

The dashboards (Grafana, folder "G2"): **G2 Hardware** (the per-HPU signals above + the MME-gap panel), **G2 Serving Performance** (the vLLM signals + a metric-name audit), **Host & VM**, **Experiment Timeline**. Alerts: see the canonical list in the private architecture doc (thermal, HBM-near-capacity, poller-failing, HBM-utilization-saturated, clock-throttled, production-down-no-experiment, experiment-lock-stuck, disk, node-exporter-down).
