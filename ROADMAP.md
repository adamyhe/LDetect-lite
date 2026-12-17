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
- To merge: the branch forked from v0.5.1, so it needs rebasing onto the
  v0.5.3 Step 2/Step 4 changes (`pipeline.py` and `cmd_run.py` both changed),
  then a genome-scale run comparing DP blocks with `fourier_ls`.
- Planned DP optimizations (on `dp-ld-splitter`, before or after merge):
  - **Fused, parallel weight pass + single-pass `max_r2`:** Replace per-row
    chromosome-wide `diag_pos`/`cut_pos` binary searches, per-chunk
    `unique_loci`, and `np.add.at` into the dense `W` matrix with a fused
    Numba chunk kernel (two-pointer `lo`, monotonic `t2` scan for `hi`,
    crossing-first before `r²` normalization, L2-resident per-partition
    accumulation) parallelized across partitions. For `max_r2 < 1.0`,
    accumulate `W` in one pass while recording forbidden cuts and merge
    affected meta-node rows/columns afterwards instead of doing a second full
    HDF5 pass; replace `_apply_max_r2_constraint`'s quadratic loop with a
    difference-array sweep.
  - **Exact active-LD-band + monotonic-deque recurrence:** Exploit the finite
    genetic-distance cutoff (`L[p, j+1] == 0` past LD reach) by tracking the
    provably non-decreasing `active_start[j]`, evaluating the constant-cost
    prefix via an O(1)-amortized monotonic deque over `C[k-1, :]` and only
    scanning the active LD tail. Track `last_row[j]` (`min_size`/`min_size_bp`),
    use a rolling 2-row `C` and `int32` `best_start`, and drop `fastmath=True`
    from `_dp` where `np.isfinite` is checked.
  - **Ragged/banded `W` and `E`:** Store only non-zero LD bands per row to cut
    chr2 DP memory from ~1.35 GiB to ~15–30 MB and unlock denser WGS panels
    and `candidate_mode="all"`.

### Base pipeline optimization batch (`main`)

Completed on `main` (see [`CHANGELOG.md`](CHANGELOG.md) `[Unreleased]`):

- **HDF5 reader & cross-cutting I/O:** O(1) `int32` fast path in
  `_position_array`, pre-clamped zero-copy `iter_owned_rows`, and cached
  `lo_values`/`lo_offsets` indexes on `HDF5CovariancePartitionReader`.
- **Step 4 local search:** Segment reads clipped to `[snp_first, snp_last]`
  (skipping out-of-window segments), fused Numba chunk normalize/lookup/
  accumulate kernel replacing multi-array NumPy passes and `np.argsort`, and
  sorted-in-sorted two-pointer dedupe + linear merge in `_FirstSeenPairFilter`.
- **Step 4 streaming metric:** Persisted `max_hi` HDF5 attribute to skip
  breakpoint-free partitions, `lower_max` clipping to the last crossable
  breakpoint, lazy `shrink_ld` sub-slice reads with a single-breakpoint fast
  path, and shared `OwnedIndex` across metric passes in `find_breakpoints`.
- **Step 4 filter-width search:** Shared width cache across exponential
  search, binary search, and trackback, plus caching `filtered_minima_ind`
  for evaluated widths to skip the final redundant convolution at
  `found_width`. *(Tiled/register-blocked rewrites of `_convolve1d_reflect`
  were benchmarked and ruled out: the existing kernel already saturates
  single-core AVX2 FMA throughput at ~0.26 s for N=233k, W=9k.)*
- **Step 2/3 fused sidecar & bitpacked kernel:** Streaming
  `CovarianceSidecarAccumulator` (no full-partition chunk buffering), Numba
  `_accumulate_vector_chunk` (two-pointer `lo`, same-grid fast path, no
  `np.argsort`), bit-exact `math.exp()` skips in the bitpacked kernel, and
  `assume_sorted_unique=True` for trusted single-pass HDF5 writes.
- **Step 5 LD-neighborhood plot:** Multi-worker boundary sampling wired to
  `--workers`, dense `_PositionIndex` lookups in `r2_with_mask`, and
  geometric-skip sampling in `BottomKSampler` once full.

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

### Next base-pipeline optimizations

Remaining bottlenecks after the v0.5.4 batch (EUR chr21 `--workers 4` at
~18.1 s clean / ~10.3 s cached):

- **Plateau-safe $O(N)$ Hann convolution (`filters.py`).** Replace $O(N \cdot W)$
  direct convolution (~2 s on EUR chr21, scaling quadratically with SNP density)
  with either FFT convolution + exact $O(N)$ constant-plateau masking (fixing
  the `1e-16` ripple on flat regions that caused `docs/optimizations.md` §11's
  revert) or a block-reanchored sliding Hann recurrence. Validate exact minima
  counts across all 66 chromosome × population replications.
- **Partition-centric single-sweep Step 4 local search (`local_search.py`).**
  HDF5 reading/decompression now dominates local search (~2.7 s), and adjacent
  breakpoint windows re-read overlapping partitions 2–3×. Sweep each partition
  once and accumulate into all overlapping windows' `(sum_vert, sum_horiz)`
  arrays (or pin contiguous breakpoint ranges per worker with shared readers);
  bit-exact.
- **Owned-only Step 2 partition writes (`shrinkage.py`, `io/covariance_hdf5.py`).**
  Adjacent partitions currently overlap by ~50%, duplicating BCF decoding,
  bitpacked LD computation, and HDF5 zstd writes only to deduplicate in Step 4.
  Writing only each partition's owned `lo` range `[start, next_start)` (with
  `hi` extending up to the genetic-distance cutoff) would cut Step 2 compute
  and cache size nearly in half; requires a versioned HDF5 layout flag with
  fallback for legacy self-contained caches.
- **Shared worker pool across Steps 2, 4, and 5 (`_cli/cmd_run.py`).** Reuse
  one `ProcessPoolExecutor` instead of spawning separate pools (and
  re-importing `numpy`/`numba`/`h5py`/`cyvcf2`) per stage (~1–2 s fixed savings
  per chromosome).
- **Step 2 kernel & HDF5 I/O tuning (`shrinkage.py`, `io/covariance_hdf5.py`).**
  Hoist `f2` and 4-way register-block `j` in
  `_pairwise_ld_compact_chunk_bitpacked_impl`, tune zstd compression level or
  overlap HDF5 chunk writes with compute, and evaluate an opt-in `float32`
  covariance storage mode for non-bit-exact high-throughput runs.

### Ecosystem & parity

- **Python 3.15 support.** Add `Programming Language :: Python :: 3.15` and
  `"3.15"` to `.github/workflows/tests.yml` once `h5py` and `cyvcf2` publish
  `cp315` wheels on PyPI (currently blocked on `h5py==3.16.0` and
  `cyvcf2==0.35.1` having no `cp315` wheels).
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
