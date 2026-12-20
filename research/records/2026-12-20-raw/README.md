# Raw-evidence archive - 2026-12-20 (Reviewer D5, Session-2 + Session-3)

Ephemeral raw evidence preserved into the fork. Every file's md5 is in MANIFEST.md (this
directory). Provenance: the Session-2 Reviewer verdict (docs/reviews/review-2026-12-20-session2.md,
commit edddd69) cross-checked MLflow metric points against the VM /tmp files; D5 assigns
Implementation the archive duty ("file moves on G2 are outside this reviewer's write scope").

## vm-s2-raws/ (orchestration-VM /tmp, Session-2 baseline series)
- bl2_run{1,2,3}.txt, bl3_run{1,2,3}.txt, bl3_run4_live.txt, bl4_run{1,2}.txt - per-run bench
  stdout excerpts (mtimes 2026-12-19 22:50Z .. 2026-12-20 00:55Z; the C1 re-derivation source).
- run_b{1,2,3}.json, run_bl{2,3,4}.json - MLflow run-creation envelopes (the clock-provenance
  evidence: mtimes match run start times to the minute -> VM clock correct throughout S2;
  excludes clock skew as the C2 re-stamp explanation).

## g2-s3-results/ (G2 /data/glm53, Session-3 P1 experiment)
- prewarm-boot{1,2,3}.raw, isolation-boot1.raw - full bench_s3.py RESULTS_JSON stdout
  (md5 3c2450fab8e332d440acef64d3fae88e harness; per-pass aggregates, per-request token lists,
  instrument sweeps).
- serve_s3_boot{2,3,4}.log.gz - per-boot serve logs, gzip (original md5s in the manifest;
  boot-1's log was truncated by the boot-2 launch -> reconstructed transcript excerpt below).
- boot1_evidence_reconstructed.md - boot-1 engine-log evidence, verbatim transcript extraction.
- bl3_run4.txt - G2 copy of the Session-2 boot-3 run-4 raw (the 384.3 datapoint's source file).

## Integrity
MANIFEST.md lists sha256 + md5 per file. The archive is append-only evidence; do not edit files
in place - add corrections as new files.
