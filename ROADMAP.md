# Roadmap

Planned and in-progress work. Released changes are in
[`CHANGELOG.md`](CHANGELOG.md).

## In progress

### DP-optimal LD block splitter (`dp-ld-splitter` branch)

A new `dp` breakpoint subset that finds the exact-optimal partition for the
same sum(r²) objective that `fourier_ls`/`uniform_ls` only optimize locally by
hill-climbing. It solves every block count up to a maximum in one pass,
following Privé (2022)'s `snp_ldsplit()`. Candidate cut points are restricted
so memory and compute stay bounded on whole chromosomes.

- Done on the branch: `src/ldetect_lite/dp_split.py`; SNP-count and
  physical-distance block-size constraints; `thr_r2`/`max_r2` pruning; CLI
  wiring in `run`, `find-minima` and `extract-bpoints`. Tests cover brute
  force, `metric.py`'s cost definition, and the cost compared with
  `fourier_ls` on the toy fixture.
- Design note: `notes/shrinkage_ld_optimized_dynamic_programming.md` on the
  branch. It describes running the DP directly on the sparse
  shrinkage-correlation pairs in the compact covariance cache, with interval
  scores generated during the sweep instead of stored.
- Rebased onto v0.5.3 and compared with `fourier_ls` on all 22 EUR
  autosomes (`notes/findings/dp-splitter-genome-comparison.md`): at
  fourier_ls's block count the DP's cost is ~1e-5 of fourier_ls's, verified
  independently, but its blocks are far less even.
- Memory fixed (7b18563): the DP streams its weight matrix from the
  partitions instead of loading the chromosome's covariance, 0.45-3.2 GiB
  per chromosome instead of 26-316 GiB, with bitwise-identical results.
  Its suffix sums and block costs now reuse the weight matrix's buffer:
  chr2, the largest, peaks at 2.0 GiB instead of 3.2.
- Max-block-size arms run: a 30,000-SNP cap keeps blocks in fourier_ls's
  size range for a median 15% more cost, but forces costly cuts through
  long-range LD on chr11, chr6 and chr12. A 5 Mb bp cap is far worse
  (block width includes centromere gaps, so cuts land at their edges). To
  do: exempt known long-range-LD regions from the SNP cap or accept it, then
  the PR.

### Whole-genome runtime benchmark (`dp-ld-splitter` branch)

`examples/ldetect_original/Snakefile.runtime_benchmark` compares original
LDetect and ldetect-lite end to end, including original LDetect's own
covariance step (`scripts/run_legacy_covariance.py`). The current chr21
comparison starts original LDetect from ldetect-lite's covariance, so it
understates the speedup. Original LDetect runs on chr19-22 and ldetect-lite
on all 22 autosomes, with CPU-seconds as the main metric.

- Done on the branch: the workflow, a collector script, and local validation
  on the chr2 toy interval.
- Also on the branch: `run_legacy_ldetect.py --filter-window`. This confirmed
  on the original code itself that only the symmetric Hann window reproduces
  the published toy blocks.
- To do: the full cluster run, then merging alongside or ahead of the DP
  splitter.

### BCF benchmark figures

- Done: toy chr2 covariance and EUR chr21 figures on GT-only BCF, plus the
  one-time conversion cost (`notes/logs/benchmark-figures-bcf-2026-11.md`).
- Rerun the replications genome-wide on BCF to confirm byte-identical blocks.

## Planned

- **Array-backed multi-partition local search.** Multi-partition windows and
  `--high-precision` still use the dictionary path, because the array path
  doesn't yet reproduce the legacy multi-partition locus list
  (`notes/logs/local-search-divergence-asn22.md`).

## Shelved

- **Whole-chromosome decode cache for Step 2.** It would save about 1-2 s of
  13 s at 4 workers on BCF input. Worth revisiting for much larger panels
  (`docs/optimizations.md` §20).
- **EUR chr8-12 and AFR chr22 reproduction divergence.** Accepted and
  documented; next steps are in
  `notes/findings/ldetect-original-reproduction.md`.
