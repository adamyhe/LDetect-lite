# notes/

Internal working notes — not the polished public documentation (that's `README.md` and `docs/`). Split by purpose:

- **`findings/`** — distilled, current-status summaries of resolved or parked investigations. Read these first; they're written to be reviewed and mined for the paper writeup.
  - `ldetect-original-reproduction.md` — status of reproducing Berisa & Pickrell (2016)'s published LD blocks (ASN exact, AFR/EUR mostly exact, two parked residual divergences).
  - `ldetect-example-benchmarks.md` — current command-level benchmark and exactness summary for the original LDetect chr2 toy example, with links to generated figures.
  - `macdonald2022-reproduction.md` — status of reproducing MacDonald et al. (2022)'s GRCh38 LD blocks (deCODE map interpolation bug + fix, pyrho reproduction mechanisms).
  - `bitpacked-ld-kernel.md` — current status of the bitpacked default backend, validation evidence, performance summary, and follow-up optimization guidance.
  - `step2-covariance-profiling.md` — where Step 2 time goes on real data (EUR chr21), the two shipped fixes (sort-free unique, decode-time packing), the GT-only BCF recommendation, what was ruled out (faster popcount, pair skipping, whole-chromosome packed cache), and worker-scaling/Slurm `-c` guidance.
- **`logs/`** — raw, dated, first-person investigation logs kept for provenance and audit. Not meant to be read end-to-end; each findings doc above links to the relevant log(s) for full detail.
  - `implementation-plan.md` — original architecture/porting plan (historical).
  - `ldetect-original-main-pipeline-audit.md` — full dated audit log behind `findings/ldetect-original-reproduction.md`.
  - `local-search-divergence-asn22.md` — investigation and fix for a historical array-vs-Decimal local-search bug.
  - `macdonald2022-boundary-diagnostics.md` — focused boundary, stage, and local-search diagnostics for MacDonald2022 residual pyrho mismatches.
  - `macdonald2022-pyrho-handoff.md` — full dated handoff log behind `findings/macdonald2022-reproduction.md`.
  - `macdonald2022-interpolation-port.md` — full root-cause writeup for the deCODE interval-interpolation bug.
  - `post-covariance-optimization-review.md` — post-covariance-optimization performance review and roadmap.
  - `ldetect-example-benchmarking.md` — dated log for the VCF-start toy example exactness and command-level timing benchmarks.
  - `bitpacked-ld-kernel.md` — raw bitpacked popcount LD kernel log (`--ld-kernel bitpacked`), toy-scale validation history, and genome-scale diagnostics.
  - `step2-covariance-profiling-2026-11.md` — dated log behind `findings/step2-covariance-profiling.md`: job-by-job measurements, A/B runs, cache prototype, scaling.
  - `step4-profiling-2026-11.md` — Step 4 phase timings and cProfile on EUR chr21, the crossing-first metric A/B (optimizations #21), remaining local-search/filter costs, and the node-scratch-wipe incident.
  - `benchmark-figures-bcf-2026-11.md` — `.vcf.gz` vs GT-only BCF on the same node: toy chr2 covariance, EUR chr21 serialized runs with whole-process-tree memory sampling, the main workflow on BCF, and two harness bugs found along the way (concurrent Snakemake runs, `--forcerun` swallowing the target).
  - `benchmark-figures-0.5.3-2026-11.md` — v0.5.3 re-measurement of the original-LDetect vs ldetect-lite figures (toy chr2 + full EUR chr21) on an exclusive AMD EPYC 7702 node, with a shared-node comparison run, protocol notes and the chr21 legacy-downstream 2-boundary difference.
  - `v0.6.0-replication-2026-12.md` — complete, machine-extracted v0.6.0 (PR #28) genome-wide replication, exactness, and performance verification log: Step A sentinel A/B (wall/CPU/RSS speedups vs `4d4dde5`), Step B full 66-run Berisa & Pickrell (`ldetect_original`) per-chromosome tables, Step C 242-check `oaconvolve` audit, Step D full 88-run `MacDonald2022` per-chromosome tables, 3-way `pyrho` diagnostic, and the v0.6.0 non-monotonic map policy.
  - `legacy-chr21-e2e-2026-12.md` (with machine-readable `.json`) — true end-to-end (Steps 1–5) EUR chr21 benchmark comparing Original LDetect (all 103 `P00_01_calc_covariance.py` partitions + single-threaded `P01`–`P03` on authentic `7.96 GB` legacy `.gz`) against `LDetect-lite` v0.6.0 (`fourier_ls` and `--all-breakpoint-subsets`, `.vcf.gz` and GT `.bcf`) on an exclusive BioHPC AMD EPYC 7702 node (`cbsubscb17`).
  - `toy-chr2-v060-2026-12.md` — `LDetect-lite` v0.6.0 vs. Original LDetect toy EUR chr2 (`100 kb`, `226,074` pairs) CLI stage and in-process API benchmarks plus 15/15 Snakemake exactness checks on the same exclusive BioHPC AMD EPYC 7702 node (`cbsubscb17`).

The performance-optimization counterpart to this directory, `docs/optimizations.md`, lives outside `notes/` because it's human-facing reference documentation, not an internal working note.
