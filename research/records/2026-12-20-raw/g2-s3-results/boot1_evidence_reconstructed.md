# Boot-1 serve-log evidence (RECONSTRUCTED from the session transcript)

PROVENANCE: /data/glm53/serve_prod32k.log was truncated by the boot-2 launch
(2026-12-20 ~17:46Z; the boot script overwrites the log). The lines below were
captured in-session (grep outputs in the S2026-12-20-03 transcript) BEFORE the
truncation and are transcribed verbatim. From boot 2 on, per-boot copies
(serve_s3_<boot>.log) prevent this loss.

## Engine config line (boot start 08:36:22Z) — confirms the 32K reference config
non-default args: {'model_tag': '/data/models/GLM-5.3-Flash', 'enable_auto_tool_choice': True,
'tool_call_parser': 'glm47', 'dtype': 'bfloat16', 'max_model_len': 32768,
'tensor_parallel_size': 8, 'enable_expert_parallel': True, 'gpu_memory_utilization': 0.82,
'num_gpu_blocks_override': 1280, 'max_num_batched_tokens': 8192, 'max_num_seqs': 32,
'max_cudagraph_capture_size': 2048, 'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 1}}
(kv_cache_dtype=auto -> BF16; enforce_eager=False; quantization=fp8)

## Zero graph-capture/compile lines in the bench window (09:09:42-09:13:49Z)
awk '/09:09:|09:1[0-4]:/' serve_prod32k.log | grep -icE "captur|graph|compile" -> 0
No "Graph/Decode captured" lines exist anywhere in the boot (SKIP_WARMUP=true).

## Lazy warm-up census ("not warmed-up!" warnings, one-time per config per worker; x8 each)
('prompt', 1, 128, 0) | ('prompt', 1, 1536, 244) | ('prompt', 1, 4096, 0) | ('prompt', 1, 8192, 0)
('prompt', 1, 8192, 100) | ('prompt', 1, 8192, 192)
('decode', 2, 1, 2) | ('decode', 2, 1, 32) | ('decode', 2, 1, 64) | ('decode', 2, 1, 512)
('decode', 4, 1, 32) | ('decode', 8, 1, 32) | ('decode', 16, 1, 32) | ('decode', 16, 1, 64)
('decode', 24, 1, 64) | ('decode', 24, 1, 96) | ('decode', 40, 1, 64) | ('decode', 40, 1, 96)
First ('decode', 16, 1, 32) x8 fired 09:10:03Z (inside the DISCARDED pre-warm @8 pass,
which schedules the 16-row MTP verify bucket).
NOTE: 53 recipe/compile keyword lines exist in the full log (boot-phase); none in the window.

## Engine interval lines (10 s), bench window (throughput + acceptance)
09:09:45  gen 7.9 tok/s   Running 1   accept-len 1.86
09:09:55  gen 31.7 tok/s  Running 1   accept-len 1.93
09:10:05  gen 12.6 tok/s  Running 8   accept-len 2.00
09:10:15  gen 182.5 tok/s Running 8   accept-len 1.97
09:10:25  gen 21.3 tok/s  Running 0   accept-len 2.00
09:10:35  gen 91.2 tok/s  Running 16  accept-len 1.86   <- pre-warm @16 (discarded)
09:10:45  gen 313.5 tok/s Running 15  accept-len 2.00   <- measured @16 p1 (fast band)
09:10:55  gen 4.4 tok/s   Running 3
09:11:05  gen 4.3 tok/s   Running 1
09:11:15  gen 21.8 tok/s  Running 0
09:11:25  gen 25.6 tok/s  Running 0
09:11:35  gen 204.8 tok/s Running 0   <- measured @16 p2 (post-pass tail?)
09:11:45  gen 186.4 tok/s Running 8   accept-len 1.96  <- measured @8 p2
Acceptance length 1.86-2.00 of 2.0 (k=1 MTP) across all lanes - no acceptance collapse
during either the fast or the slow phase.
