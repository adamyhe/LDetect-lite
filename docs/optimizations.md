# Performance Optimizations

**Human-oriented reference.** This documents completed, shipped performance work only, for readers who want to understand *why* the pipeline is fast. It is not a task list or a log — in-progress investigation notes and design history live under `notes/logs/`; distilled current-status findings live under `notes/findings/`.

This document summarises the performance improvements applied to `ldetect-lite` since the initial implementation.

---

## Example benchmark figures

The toy chr2 benchmark in `examples/ldetect_example/` compares command-level
original LDetect scripts against command-level `ldetect-lite` invocations on
the same VCF-start example interval. Reproduce the figures with:

```bash
cd examples/ldetect_example
uv run snakemake --cores 1
uv run python scripts/benchmark_legacy_pipeline.py --warmups 1 --repeats 5
uv run python scripts/benchmark_legacy_covariance.py --warmups 1 --repeats 2
```

For timing, install with `uv sync --group dev --compile-bytecode` (or set
`UV_COMPILE_BYTECODE=1`) first. Otherwise the first command in a fresh checkout
also pays about 30 s of import-time bytecode compilation, which is how the
EUR chr21 clean run varied between 113 s and 151 s in
`notes/logs/benchmark-figures-bcf-2026-11.md`.

`uv run snakemake --cores 1` must run first — it prepares `ref/` and `work/vcf/`
(downloaded reference intermediates plus the matching 1000G VCF interval) that
both benchmark scripts require, and it also regenerates the exactness figures
described in [`docs/exactness.md`](exactness.md).

Timing plots are tracked under `examples/ldetect_example/plots/`:

![calc-covariance timing](../examples/ldetect_example/plots/timings-calc-covariance.svg)

![matrix-to-vector timing](../examples/ldetect_example/plots/timings-matrix_to_vector.svg)

![find-minima timing](../examples/ldetect_example/plots/timings-find_minima.svg)

![extract-bpoints timing](../examples/ldetect_example/plots/timings-extract_bpoints.svg)

Current measured command-level timings on the example interval (`ldetect-lite` v0.5.3):

| Stage              | Original LDetect mean seconds | `ldetect-lite` mean seconds | Speedup |
| ------------------ | ----------------------------: | --------------------------: | ------: |
| `calc-covariance`  |                       213.458 |                       3.850 |  55.45x |
| `matrix-to-vector` |                         1.832 |                       0.335 |   5.46x |
| `find-minima`      |                        21.036 |                       1.646 |  12.78x |
| `extract-bpoints`  |                         0.916 |                       0.272 |   3.38x |

`calc-covariance` with a GT-only BCF panel (`ldetect-lite` with BCF support from
the `bcf-replications` branch, no `src/` changes since v0.5.3; same host and
pinning, Slurm job 4128926; the tracked `timings-calc-covariance.svg` comes from
this run):

| Input                       | Original LDetect mean seconds | `ldetect-lite` mean seconds | Speedup |
| --------------------------- | ----------------------------: | --------------------------: | ------: |
| `.vcf.gz`                   |                       203.128 |                       3.876 |  52.40x |
| GT-only `.bcf`              |                       203.128 |                       3.642 |  55.78x |
| One-time `.bcf` conversion  |                               |                       0.142 |         |

On this 100 kb interval BCF is only 1.06x faster than `.vcf.gz`, because fixed
startup dominates. At chromosome scale the gain is larger (see below).

The full EUR chr21 timing benchmark is generated from the
`examples/ldetect_original/` reproduction workflow. It compares the vendored
legacy downstream LDetect scripts against `ldetect-lite` on the same staged
chromosome data; see that example's README for the exact commands.

![full EUR chr21 timing](../examples/ldetect_original/plots/timings-full-eur-chr21.svg)

| Stage      | Original LDetect seconds | `ldetect-lite` seconds | Speedup |
| ---------- | -----------------------: | ---------------------: | ------: |
| `pipeline` |                     9018 |                 136.06 |  66.28x |

**Benchmark environment (both tables).** `ldetect-lite` v0.5.3 (the release
tag, installed from `uv.lock`, Python 3.13.5), measured on 2026-11-12 in one
Slurm job on **cbsubscb17, an AMD EPYC 7702 64-Core Processor** (1 socket, 64
cores, 2 threads per core, max 3.35 GHz, 256 MiB L3, 1 TB RAM). The node was
allocated exclusively (`--exclusive`, load average ~1 throughout), and every
command was pinned with `taskset` to CPUs 0-3,64-67 (4 physical cores plus
their hyperthread siblings), the equivalent of an 8-slot allocation. Inputs and
outputs lived on node-local `/workdir` scratch. Original LDetect and
`ldetect-lite` were timed back to back in that job.

- The toy stages used one warmup plus five measured repeats (downstream
  stages) or one warmup plus two measured repeats (`calc-covariance`).
- The chr21 `ldetect-lite` time is one clean `ldetect run` (`workers=4`, the
  workflow default), including covariance computation, first-use Numba JIT
  compilation and the LD-neighborhood plot (~62 s). The original LDetect time
  is its downstream scripts only (vector, minima/local search, BED) on
  covariance converted from `ldetect-lite`'s, so this ratio is conservative.
  With that covariance already cached, the same `ldetect run` took 99.12 s
  (91.0x).
- **GT-only BCF on chr21** (Slurm jobs 4141431 and 4141689, same host and
  pinning). Warm, alternating `.vcf.gz`/BCF `ldetect run`s at `workers=4`:
  Step 2 went from 29 s to 19 s (1.5x) and the full run from 56.7 s to 46.4 s
  (1.22x), with byte-identical BEDs. The main reproduction workflow, which now
  writes GT-only BCF panels, took 99.07 s with covariance cached (v0.5.3:
  99.12 s, since Step 2 is the only format-dependent step). Its clean-run
  total depends on how warm the checkout is: 113.28 s when other commands had
  already run in the checkout, 150.78 s as the first command in a fresh one
  (about 32 s of first-import startup). The 136.06 s headline above is kept
  for the v0.5.3 `.vcf.gz` run. Raw log:
  `notes/logs/benchmark-figures-bcf-2026-11.md`.
- The chr21 `ldetect-lite` BED is byte-identical to the published Berisa &
  Pickrell EUR `fourier_ls` blocks. The legacy downstream scripts, run on the
  same covariance, place 2 of the 23 boundaries differently (see
  `notes/logs/benchmark-figures-0.5.3-2026-11.md`).

Absolute times are not comparable across hosts. These supersede measurements
on an Intel Xeon E5-2620 v4 @ 2.1GHz with earlier code (toy: 259.278 s /
4.651 s / 55.75x for `calc-covariance`; chr21: 10177 s / 168.86 s / 60.27x),
which were also same-host comparisons.

The covariance benchmark is intentionally a command boundary comparison:
legacy uses the vendored `P00_01_calc_covariance.py` script with the prepared
VCF streamed through stdin, while `ldetect-lite` uses the default bitpacked
`ldetect calc-covariance` path on the same indexed VCF interval. Downstream
stage timings use the compact bitpacked covariance cache generated by that
command-level covariance benchmark. See
[`docs/exactness.md`](exactness.md) for the matching equivalence checks and
exactness figures.

A third, function-level benchmark calls the same four stages directly (no CLI
launch overhead) and additionally supports comparing the `bitpacked` vs.
`uint8` covariance backends:

```bash
cd examples/ldetect_example
uv run python scripts/benchmark_functions.py --warmups 1 --repeats 5
uv run python scripts/benchmark_functions.py --warmups 1 --repeats 5 --ld-kernel uint8
```

This writes `results/function_benchmark/{timings,exactness}.tsv`,
`summary.md`, and a per-stage `timings.svg`/`.png` bar plot. `results/` is
git-ignored (scratch/local output), so this plot is not tracked or embedded
here — rerun the command to regenerate it.

For the full-chromosome (EUR chr21) runtime, resource-usage (peak RSS,
core utilization vs. dataset size), and profiling-timeline benchmarks, see the
"Full EUR chr21 Runtime Benchmark" and "Resource Profiling" sections of
[`examples/ldetect_original/README.md`](../examples/ldetect_original/README.md)
for the exact commands; those benchmarks need a full staged chromosome
replication and are not reproducible from the toy example alone.

For the VCF/BCF ingestion micro-benchmarks used to validate items #17 and #18
below (per-process genetic-map caching, vectorized genotype decoding, fused
direct-vector Step 2/3), see the "VCF/BCF Ingestion Profiling" section of
[`examples/ldetect_example/README.md`](../examples/ldetect_example/README.md).
Those scripts write TSV timing tables, not plots.

---

## 1. Numba JIT for pairwise LD kernel (`shrinkage.py`)

**Affected code:** `_pairwise_ld_impl` in `src/ldetect_lite/shrinkage.py`

The inner pairwise LD kernel was decorated with `@_jit` (`numba.njit(cache=True)` when Numba is available, no-op otherwise). The vectorised inner loop uses `np.sum(a * b)` instead of an explicit Python loop (Numba does not support `np.dot` on `uint8` arrays via BLAS).

**Measured speedup:** ~50× over pure Python on a 200-SNP × 400-haplotype matrix. Numba compilation (~300 ms first run) is disk-cached via `cache=True`, so subsequent calls pay no compile cost.

---

## 2. Parallel covariance calculation (`_cli/cmd_run.py`)

**Affected code:** `src/ldetect_lite/_cli/cmd_run.py`

Covariance partitions are fully independent (each writes to its own `{name}.{start}.{end}.h5` file). The sequential loop was replaced with `concurrent.futures.ProcessPoolExecutor`. The tabix spawn + `calc_covariance` call was extracted into a module-level `_calc_partition(...)` function so it is picklable.

**CLI:** `ldetect run --workers N`

**Speedup:** Linear with core count up to the number of partitions (~40 per chromosome).

---

## 3. O(log n) locus index lookup (`local_search.py`, `metric.py`, `matrix_analysis.py`)

**Affected code:** all three modules above

`list.index(value)` performs a linear O(n) scan. Every partition boundary triggers one such lookup to relocate `curr_locus` after the list is updated. Replaced with `bisect.bisect_left` (O(log n)):

```python
# before
curr_locus_index = self.locus_list.index(curr_locus)

# after
i = bisect_left(self.locus_list, curr_locus)
if i < len(self.locus_list) and self.locus_list[i] == curr_locus:
    curr_locus_index = i
else:
    ...  # fallback
```

For a chromosome with ~4 000 loci per partition, the worst case drops from ~4 000 comparisons to ~12.

---

## 4. Float arithmetic by default for local search and metric (`local_search.py`, `metric.py`, `pipeline.py`)

**Affected code:** `LocalSearch`, `Metric`, `find_breakpoints`, CLI flags

The original implementation used `decimal.Decimal` at 50-digit precision for all breakpoint metric comparisons and accumulation. This is ~10–30× slower than native `float` arithmetic with no practical difference in results for typical LD data.

`float` is now the default. Decimal precision is opt-in via `--high-precision`:

```
ldetect find-minima --high-precision ...
ldetect run --high-precision ...
```

Internally controlled by `use_decimal: bool = False` on `LocalSearch.__init__`, `Metric.__init__`, and `find_breakpoints`.

---

## 5. Parallel local search (`pipeline.py`)

**Affected code:** `_run_local_search`, `_local_search_worker`, `_local_search_group_worker` in `src/ldetect_lite/pipeline.py`

Each breakpoint's local search is independent. The sequential loop over breakpoints was replaced with `ProcessPoolExecutor`. The inner `_run_single` closure was extracted to a module-level `_local_search_worker(...)` function for picklability.

**CLI:** `ldetect find-minima --workers N` and `ldetect run --local-search-workers N`.

**Speedup:** Linear with core count up to the number of breakpoints (~50–100 per chromosome).

**Memory fix:** the multi-worker path originally submitted one task per breakpoint, each independently loading its own covariance partitions from disk with no sharing. Concurrent breakpoints whose windows fell in the same region redundantly reloaded the same large partition, so peak memory scaled with in-flight *breakpoints*, not workers — this caused an OOM `BrokenProcessPool` crash on a large real-world run. Fixed by reusing the same partition-grouping already used by the single-worker path (`_group_local_search_tasks`): the process pool now submits one task per *group* of breakpoints that share partition bounds (`_local_search_group_worker`), loading each partition once per group and running that group's breakpoints sequentially within the worker, so peak memory scales with concurrent workers, not concurrent breakpoints. Verified to produce identical loci/metrics to the single-worker path (`tests/integration/test_pipeline.py::test_find_breakpoints_multiworker_matches_single_worker`).

---

## 6. Eliminate `math.sqrt` per pair in matrix-to-vector conversion (`matrix_analysis.py`)

**Affected code:** `calc_diag_lean` in `src/ldetect_lite/matrix_analysis.py`

The correlation coefficient was computed as `corr = cov / sqrt(diag_x * diag_y)` and then squared in `_add_corr_coeff`. Since only `r²` is needed, the sqrt is unnecessary:

```python
# before
corr = matrix[x][y] / math.sqrt(diag_x * diag_y)
self._add_corr_coeff(corr, curr_locus)  # squared inside

# after
cov = matrix[x][y]
self._add_r2(cov * cov / (diag_x * diag_y), curr_locus)
```

`_add_corr_coeff` was renamed `_add_r2` to reflect that it receives `r²` directly. The `calc_diag` (heatmap) path still computes `corr` to store `corr_coeff`, so `math.sqrt` is retained there.

For a partition with N loci, this eliminates one `math.sqrt` call per off-diagonal pair processed (~N²/2 calls total per partition).

---

## 7. Indexed HDF5 covariance partition files (`shrinkage.py`, `io/covariance_hdf5.py`, `io/partitions.py`)

**Affected code:** `calc_covariance` in `src/ldetect_lite/shrinkage.py`; HDF5 readers/writers in `src/ldetect_lite/io/covariance_hdf5.py`; `read_partition_into_matrix_lean`, `read_partition_into_matrix` in `src/ldetect_lite/io/covariance.py`; `CovarianceStore.partition_path` in `src/ldetect_lite/io/partitions.py`

Partition files are stored as indexed HDF5 files (`.h5`). HDF5 gives chunked reads, persistent row indexes, and a compact schema that supports restartable production runs without materializing full partitions.

**Write side:** `calc_covariance` previously iterated over all pairs in Python with an f-string per row. Current writers emit typed HDF5 datasets for canonical position pairs and shrinkage LD values, plus diagonal and `lo` row-offset indexes:

```python
write_covariance_partition_hdf5(
    output_path,
    i_pos=pos_arr[ii],
    j_pos=pos_arr[jj],
    shrink_ld=ds2_arr,
    i_gpos=gpos_flat[ii],
    j_gpos=gpos_flat[jj],
    naive_ld=d_naive_arr,
    i_id=rs_arr[ii],
    j_id=rs_arr[jj],
)
```

**Compact write side:** `ldetect run` defaults to `--covariance-cache compact`, which writes only `lo`, `hi`, `shrink_ld`, diagonal entries, and row indexes. The compact writer streams bounded chunks into HDF5 so large partitions do not need full `i_pos`/`j_pos`/metadata arrays in memory.

**Read side:** matrix-to-vector, metric, and local-search paths read typed HDF5 arrays and use the `lo_offsets` index for bounded row scans.

**Estimated impact** (based on representative partition profiling):

| Operation      | Before                               | After                                   | Speedup                                 |
| -------------- | ------------------------------------ | --------------------------------------- | --------------------------------------- |
| Write          | row-oriented Python formatting       | typed HDF5 dataset writes/chunk appends | removes per-row Python formatting       |
| Read           | row-oriented parsing and broad scans | typed HDF5 reads plus indexed scans     | avoids parsing and full scans           |
| Working memory | full pair arrays plus metadata       | compact chunk streaming in `run`        | bounded by chunk size for compact cache |

---

## 8. Local variable caching for hot inner loop (`matrix_analysis.py`)

**Affected code:** `calc_diag_lean` and `calc_diag` in `src/ldetect_lite/matrix_analysis.py`

`self.matrix` and `self.locus_list` are attribute lookups that Python resolves via `__getattribute__` on every access. In the innermost loop, these are accessed dozens of times per locus. Binding them to local variables before the outer `while` loop reduces attribute lookup overhead:

```python
matrix = self.matrix
locus_list = self.locus_list

while curr_locus <= end_locus:
    ...
    x = locus_list[curr_locus_index]
    ...
    if x in matrix and y in matrix[x]:
```

---

## 9. zstd covariance compression (`io/covariance_hdf5.py`)

**Affected code:** `write_covariance_partition_hdf5`, `write_compact_covariance_partition_hdf5_chunks`/`_append` in `src/ldetect_lite/io/covariance_hdf5.py`

`shrink_ld` dominates covariance partition storage (82% of file size in measurement) and barely compresses under `lzf` (compression ratio 0.972). Switched the default HDF5 compression codec to `zstd` (via the new `hdf5plugin` dependency), which strictly dominates both `lzf` and `gzip` at full float64 precision — smaller, faster to write, and faster to read, with no tradeoff.

**CLI:** `--covariance-compression {lzf,zstd}` on `ldetect run` and `ldetect calc-covariance` (default: `zstd`).

**Measured impact:** validated on the full 1000G dataset (22 chromosomes x 3 populations): 66/66 chromosome x population combinations show byte-identical downstream vectors, exact breakpoints, and exact BED boundaries (compression is lossless), a 12.4% covariance-directory size reduction (1000.65 GB -> 876.43 GB), and a 1.2x aggregate wall-clock speedup.

---

## 10. cyvcf2 VCF/BCF I/O (`shrinkage.py`)

**Affected code:** `calc_covariance` in `src/ldetect_lite/shrinkage.py`; call sites in `src/ldetect_lite/_cli/cmd_run.py` and `src/ldetect_lite/_cli/cmd_covariance.py`

`calc_covariance` previously read genotypes via a per-partition `tabix -h <path> <region>` subprocess piped into a naive per-line text parser (`str.split` on each VCF row). Replaced with [cyvcf2](https://github.com/brentp/cyvcf2), a C-extension VCF/BCF reader backed by htslib: `cyvcf2.VCF(path, samples=...)`, region-restricted via `vcf(region)`. This removes the external `tabix` process spawn on every partition and replaces `str.split`-based genotype parsing with htslib's C bindings. `cyvcf2` is a small dependency (~2.2 MB installed; htslib is statically bundled, no system package required).

Because cyvcf2's region-fetch API is format-agnostic given the right index (`.tbi` for `.vcf.gz`, `.csi` for `.bcf`), BCF input support falls out of the rewrite rather than needing separate code — `ldetect calc-covariance --reference-panel panel.bcf` works with no additional implementation.

This also fixed an untested gap: previously, a requested individual missing from the VCF header silently produced empty output (every row dropped, no error). `calc_covariance` now raises `ValueError` naming every missing individual up front.

**Measured impact:** chr21, EUR panel, full `ldetect run` pipeline. VCF.gz and BCF input (identical content) produced byte-identical output (vector sha256, breakpoints, BED boundaries all exact — 23/23 loci match), confirming BCF correctness at real chromosome scale. BCF input was also faster and lower-memory than VCF.gz: 168.9s vs. 189.2s wall-clock (~11% faster) and 4.21 GB vs. 5.99 GB peak RSS (~30% less), consistent with skipping gzip decompression in favor of BCF's binary encoding. For large reference panels, prefer `.bcf`/`.csi` input over `.vcf.gz`/`.tbi` where practical. *(Superseded for memory: that peak-RSS gap came from the pre-streaming covariance path of the time. With the current streaming/packed Step 2, peak RSS is the same for both inputs: about 530-545 MB on EUR chr21 at 1-8 workers, see the worker-scaling table in §13 / `notes/logs/step2-covariance-profiling-2026-11.md` §6. Re-measured on 2026-11-22 with whole-process-tree sampling at 4 workers: summed PSS peaked at about 1.37 GB for both formats (one BCF repeat 1.53 GB) and the largest single process at 535 vs 549-574 MiB; see `notes/logs/benchmark-figures-bcf-2026-11.md`. BCF is now recommended for speed, not memory.)*

**CLI:** `ldetect calc-covariance --reference-panel PATH --region CHROM:START-END` (direct indexed file); `--reference-panel` omitted reads from stdin instead, unchanged from before.

---

## 11. Thread-parallel filter-width search (`find_minima.py`)

**Affected code:** `_find_end`, `_trackback`, `custom_binary_search_with_trackback` in `src/ldetect_lite/find_minima.py`; `find_breakpoints` in `src/ldetect_lite/pipeline.py`

Profiling a real chromosome run (`examples/ldetect_original/plots/EUR-chr21-timeline.pdf`) surfaced a large, previously-uninstrumented single-threaded span between step 3 (matrix-to-vector) and step 4's metric computation: ~34 of ~64 total seconds, flat single-core CPU and RSS. Root cause: `custom_binary_search_with_trackback` (finding the Hanning filter width that yields a target breakpoint count) makes ~40 sequential calls to `apply_filter`, each running `scipy.ndimage.convolve1d` — a direct (non-FFT) convolution costing O(N·width) — at widths in the thousands.

The coarse/fine trackback refinement phase evaluates a boundable, predictable set of candidates per round and is thread-parallelized without changing numerics: `_trackback` batches each round's candidate window in chunks of `search_workers` and applies the same first-match-wins decision rule in the same order. The exponential doubling search (`_find_end`) is intentionally sequential: later doubling candidates can be much more expensive than earlier ones, so batching them can waste minutes evaluating huge filters after an earlier candidate already satisfies the stopping rule. The core binary search is also sequential because each step is adaptive on the previous comparison. We confirmed empirically that the direct convolution/`argrelextrema` calls release the GIL enough for real `ThreadPoolExecutor` speedup during trackback.

Within-convolution parallelism is available via a split policy: adaptive single-candidate phases (exponential search, binary search, and final minima extraction) use `max(--workers, --filter-workers)` threads over output rows, while trackback keeps candidate-width threading and forces each concurrent candidate filter to one thread to avoid nested parallelism. The within-convolution layer was first implemented with a Numba `prange` kernel and later replaced by a row-chunked `ThreadPoolExecutor` after `prange` turned out not to scale in practice — see #15.

The core binary search (`find_le_ind`) is **not** parallelized: each step is adaptive on the previous comparison, so it can't be pre-batched the same way without a different (k-ary search) algorithm, and it's a shared utility used elsewhere — out of scope for this pass.

An FFT-based convolution (`scipy.signal.fftconvolve`, O(N log N) instead of O(N·width)) was tried and reverted: it is numerically unsafe for this pipeline. Direct convolution produces bit-identical output across flat/constant stretches of the input vector, so the downstream minima detector's strict `<` comparison never fires there; FFT convolution's rounding error is not shift-invariant and injects distinct noise at every position, breaking exact ties and manufacturing spurious minima (confirmed: 1 real minimum became 23 detected on a synthetic flat-plateau test). Since the search hunts for a width producing an exact minima count, spurious minima anywhere could converge to a materially different breakpoint set. See `notes/logs/multicore-utilization-filter-width-search.md` for the full investigation.

**CLI:** candidate-width trackback threading reuses `find_breakpoints`'s existing `workers` parameter (`ldetect find-minima --workers N`, `ldetect run --local-search-workers N`) when `--filter-workers 1`. Within-convolution threading is opt-in via `--filter-workers N`.

---

## 12. numba direct convolution for filter-width search (`filters.py`)

**Affected code:** `_reflect_index`, `_pad_reflect`, `_convolve1d_reflect`, `apply_filter` in `src/ldetect_lite/filters.py`

#11's thread-parallelization sped up two of the filter-width search's three phases, but left the core binary search (`find_le_ind`) sequential and paying the full O(N·width) `scipy.ndimage.convolve1d` cost per call (~13s of a ~20s real chr21 run). Replaced `convolve1d` with a hand-written direct convolution compiled via numba (`@njit(nogil=True, fastmath=True, cache=True)`) — same O(N·width) algorithm and same shift-invariant summation structure as scipy's, so it stays flat-region-safe *by construction* (a constant input run still produces bit-identical output at every position, so the downstream minima detector's strict `<` never fires spuriously there), unlike the FFT approach in #11.

The default window mode is `symmetric`/`np.hanning`. This is not merely a legacy-reproduction fallback: Berisa & Pickrell's own supplement specifies the window mathematically as `sin²(πn/(N-1))`, the denominator-`N-1` formula that defines the symmetric (not periodic) Hann window, and `symmetric` is also the conventional windowed-FIR/convolution filter kernel choice. It's also required to reproduce populations whose published reference blocks were generated under scipy <1.1, where `get_window`'s periodic-window construction was a no-op for odd-length windows (the only length `2*width+1` ever produces) and therefore bit-identical to the symmetric window, despite the original code literally requesting periodic. `scipy-periodic`, which uses SciPy's periodic Hann weights and matches modern `scipy.signal.get_window(..., fftbins=True)` behavior, is needed instead to reproduce modern-scipy-era published output (e.g. MacDonald et al. 2022). See `notes/findings/ldetect-original-reproduction.md` for the full writeup.

`numpy.pad` is not numba-jittable, so the `mode='reflect'` boundary (== `numpy.pad(..., mode="symmetric")`, edge value repeated) is replicated via a closed-form reflect-index formula that correctly cycles when `width >= len(array)` (real widths here can exceed vector length).

**`fastmath=True` is required for this to be a net win at all**, not just a nicety: without it, LLVM does not auto-vectorize the reduction loop and the compiled kernel measured ~2x *slower* than `scipy.ndimage.convolve1d`; with it, ~2x *faster*. `fastmath` permits floating-point reassociation, but that reassociation is fixed at compile time and applied identically at every output position — verified empirically that a constant input run still produces bit-identical output with `fastmath=True` (flat-region safety is a property of *shift-invariant application*, not of any particular summation order, so this doesn't reopen the FFT-style risk).

**`nogil=True` is required to not regress #11's threading**: numba does not release the GIL by default, and #11's `ThreadPoolExecutor`-based `search_workers` parallelism only overlaps real work if the GIL is actually released during each call.

A genuinely near-tied edge case was found and fixed during validation, not in production code: a pre-existing test (`test_apply_filter_larger_width_fewer_minima`) used a periodic synthetic signal at a width where scipy's *own* result was already at an exact tie (20 minima at both compared widths, not a real margin). Minima count is not monotonic in width for this signal at intermediate widths — confirmed by sweeping widths 2 through 95 under plain scipy: counts go 20, 18, 15, 21, 25, 24, 20, 18, 9, 3, non-monotonic until asymptotically far apart. Any two numerically-non-identical implementations (not specific to numba — even two scipy versions or BLAS builds) can disagree on exact minima count when the smoothed *output* has near-zero local variation from the signal's own structure, which is a distinct, narrower failure mode than the FFT bug's global-noise-on-constant-*input* problem. Fixed by widening the test's compared widths to a decisive, non-fragile margin (2 vs. 95: 20 vs. 3, agreeing exactly under both implementations). Validated this isn't a realistic production risk: 0 mismatches across 80 randomized trials of noisy random-walk vectors (mimicking real covariance-sum vector structure) at production-representative widths up to 9,000.

**Measured impact:** ~2x per-call speedup over `scipy.ndimage.convolve1d` at realistic widths (8,000-18,000), multiplicative with #11's ~5x threading speedup — combined ~10x over the original sequential-scipy baseline on an 8-candidate batch, measured on real chr21-scale synthetic data. Verified exact minima-index equivalence to scipy (not just numerical closeness) on the flat-plateau fixtures, 80 randomized realistic-noise trials, and the full existing test suite unmodified.

**Fallback if numba is unavailable**: `apply_filter` checks `_HAVE_NUMBA` and calls `scipy.ndimage.convolve1d` directly in that case, rather than an un-jitted `_convolve1d_reflect` (a pure-Python O(N·width) triple-nested loop — ~10^8 iterations at production widths, catastrophically slow rather than just non-optimal). Numba is a hard dependency (`pyproject.toml`), so this path should be unreachable in a correctly-installed environment, but the fallback should degrade to "non-optimal," not "unusable," if it's ever hit. Covered by `test_apply_filter_falls_back_to_scipy_when_numba_unavailable` (monkeypatches `_HAVE_NUMBA`, since actually uninstalling numba isn't practical in CI).

**CLI:** no change; transparent to `apply_filter`'s callers.

---

## 13. BLAS/OMP thread-count guard (`examples/ldetect_original/Snakefile`, `_cli/cmd_run.py`)

**Affected code:** every `ldetect run`/`ldetect matrix-to-vector`/`ldetect find-minima`-invoking rule across `examples/ldetect_original/Snakefile*` (main + all 5 diagnostic/profiling variants except `Snakefile.provenance_diagnostics`, which doesn't run the pipeline), `examples/MacDonald2022/Snakefile`, and `examples/ldetect_example/Snakefile`; `_run` in `src/ldetect_lite/_cli/cmd_run.py`

Found while diagnosing an apparent multi-worker local-search regression during real-cluster validation of #1-#12 (see `notes/findings/multicore-utilization.md`). Numpy/BLAS and numba size their own internal thread pools to the *whole machine's* core count by default, not `--workers` — harmless when a job has a node to itself, but a real oversubscription risk under Slurm-style shared-node scheduling, where several `ldetect run` processes land on the same physical cores simultaneously and each independently assumes it owns every core.

Fixed in the CLI startup path: `src/ldetect_lite/_cli/main.py` now pre-parses the selected command and relevant worker flags before registering subcommands, because subcommand registration imports numpy/scipy/numba-backed modules such as `io.covariance_hdf5`. For process-parallel commands, it sets BLAS/OpenMP/NumExpr caps (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `BLIS_NUM_THREADS`) to `1` and sets `NUMBA_NUM_THREADS` to the larger of `--workers` and `--filter-workers`. That makes `--workers 4` mean four worker processes total, not four worker processes that can each start four or more native BLAS/OpenMP threads, while preserving a Numba ceiling high enough for phase-specific `prange` sections. The example Snakefiles no longer need to export thread-count environment variables.

**Evidence this matters:** two chromosomes (AFR chr4, chr11) in a 66-row full-replication comparison initially looked like real multi-worker regressions (slower wall-clock, lower core utilization than the general trend). Traced via log timestamps to Slurm scheduling both jobs to start at the identical second — genuine machine contention, confirmed by unrelated/untouched phases (`step3`, `fourier_metric`) also running 7-8x slower under contention, and by a clean 1.7x win when AFR chr4 was re-run in isolation under a 4-CPU cap. That isolated re-run still showed a single ~1-2s sample hitting `cpu_percent_sum=1905%` on a 4-CPU allocation, timed exactly to `_run_local_search`'s `ProcessPoolExecutor` startup — consistent with BLAS/numba worker processes sizing thread pools to the full node rather than the 4-CPU allocation, and a plausible amplifier of the contention above when many such jobs share one Slurm allocation.

**CLI:** no new flags; behavior is driven by `--workers` and `--filter-workers`, not ambient native-thread environment variables.

---

## 14. Bitpacked LD kernel (`shrinkage.py`)

**Affected code:** `_pack_haplotypes_impl`, `_popcount64`, `_compact_pair_chunks_single_pass_bitpacked` in `src/ldetect_lite/shrinkage.py`; `--ld-kernel` on `ldetect run`/`ldetect calc-covariance`

The default pair-count backend for the compact covariance cache: haplotypes are packed into `uint64` words (`_pack_haplotypes_impl`) and pairwise intersection counts are computed via popcount (`_popcount64`) over the packed words, instead of the older `uint8`-array `np.sum(a * b)` kernel. Both backends compute the same popcount-derived pair counts and feed them through the identical Wen-Stephens shrinkage formula, so outputs are expected to be exact matches, not merely close. The `uint8` backend is retained as an optional reference/diagnostic backend.

Landed alongside a shared-arithmetic cleanup in the same hot path: `(1 - theta)^2`, the decay scale, inverse haplotype count, and diagonal adjustment are now computed once per kernel call instead of once per pair; `_genetic_stop_bounds_impl` uses a log-derived genetic-distance threshold equivalent to `exp(-scale * distance) < cutoff`, avoiding an exponential in the bounds pass (preserving the `cutoff <= 0` no-early-stop behavior); VCF/BCF sample-name remapping uses a dictionary rather than repeated `list.index()` calls, with haplotype rows preallocated before filling. These don't change output schema or the shrinkage formula.

**Exactness:** verified bit-exact against the `uint8` kernel in unit tests (`tests/test_shrinkage.py`), at toy-example scale (`examples/ldetect_example/scripts/benchmark_functions.py --ld-kernel bitpacked`), and across all 66 chromosome x population runs for the 1000G EUR, ASN, and AFR diagnostics. Every run produced byte-identical vectors (`vector_sha256_equal=True`, `vector_max_abs_diff=0.0`), exact breakpoint loci, and exact BED boundaries (`bed_jaccard=1.0`).

**Speed and memory:** across EUR, ASN, and AFR, bitpacked reduced aggregate covariance time from 32637.68 s to 30238.12 s (1.079x overall). It was faster on 63/66 chromosome runs; the only slowdowns were AFR chr9 (0.908x), chr12 (0.951x), and chr21 (0.960x). Median chromosome-level speedup was 1.062x. Peak RSS was comparable (`uint8`/bitpacked RSS ratio mean 1.016, median 1.002, range 0.885-1.248). Cache size is unchanged (`covariance_size_ratio=1.0`) because both backends write the same compact HDF5 schema.

**CLI:** `--ld-kernel {bitpacked,uint8}` on `ldetect run`/`ldetect calc-covariance` (default: `bitpacked`). Bitpacked requires compact covariance output. Use `--ld-kernel uint8` for reference-backend comparisons or with `ldetect run --covariance-cache full`.

---

## 15. Row-chunked threaded convolution replaces `prange` for adaptive filter-width search (`filters.py`)

**Affected code:** `_convolve1d_reflect_range`, `_convolve1d_reflect_threaded`, `_chunk_bounds`, `_get_executor` in `src/ldetect_lite/filters.py`; `apply_filter_threaded`/`apply_filter_get_minima_threaded`/`apply_filter_get_minima_ind_threaded` (renamed from the `*_numba_parallel` names); `find_breakpoints` in `pipeline.py`

#11's within-convolution parallelism (adaptive exponential/binary-search/minima-extraction phases, deferred item in `notes/findings/multicore-utilization.md`) originally shipped as a Numba `@njit(parallel=True)` kernel using `prange` over output rows. Real-cluster profiling (`--workers 1 --filter-workers 1` vs. `4`, isolating this from every other pipeline stage) showed it made no measurable difference: the binary-search sub-phase's wall-clock time was identical before and after, despite CPU utilization jumping from ~100% to ~380-400% during that window — i.e. real thread-level parallelism was happening, but not translating into throughput.

**Root cause, isolated with a standalone kernel microbenchmark** (`examples/ldetect_original/scripts/benchmark_filter_threading.py`, no reference panel/VCF needed): ruled out per-call `set_num_threads` reset overhead and threading-layer choice (`workqueue` vs. `tbb` — both showed the same ceiling) before finding the actual mechanism. A thread-count sweep showed the `prange` kernel's per-thread compute throughput was ~3.4x *worse* than the plain serial kernel doing identical work, which fully explained the observed plateau (`4 threads / 3.37x-worse-per-thread ≈ 1.19x`, matching the measured speedup exactly). Narrowing further: Numba's LLVM auto-vectorization of this reduction loop only fires for a literal `range(n)` loop starting at a compile-time-known zero. `prange`'s internally generated per-thread chunk loop has a runtime lower bound (functionally like `range(lo, hi)`), which loses vectorization the same way an explicit `range(lo, hi)` rewrite of the loop measured ~3.4x slower even single-threaded, with no threading involved at all. Confirmed the fix in isolation: slicing the padded input and output arrays to zero-based views per chunk *before* the call (repositioning the pointer instead of the loop bound) fully restored vectorized single-thread throughput and real multi-thread scaling.

**Fix:** removed the `prange`/`parallel=True` kernel and `_numba_thread_limit`/`set_num_threads` machinery entirely. `_convolve1d_reflect_threaded` now splits the output row range into `workers` contiguous chunks (`_chunk_bounds`), slices the padded input and output arrays to zero-based views per chunk, and dispatches each chunk to a plain `nogil`+`fastmath` kernel (`_convolve1d_reflect_range`, no `parallel=True`) via a cached, grow-only `ThreadPoolExecutor` (`_get_executor`) rather than creating/tearing down a pool per call. Reduction order within each row is unchanged from `_convolve1d_reflect` (each row is still computed independently, just possibly on a different thread), so this preserves the same flat-region bit-exactness guarantee as #11/#12 — verified by the existing exactness test suite plus new parametrized tests (`test_threaded_convolve1d_reflect_matches_serial_for_asymmetric_kernel` across 1/2/3/4/8 workers, `test_chunk_bounds_partitions_range_exactly`).

**Measured impact:** synthetic kernel benchmark, N=230,000 (real chr21 vector scale), width=9,000 (real production width), on the actual profiling cluster: `prange` topped out at ~1.19x at 4 threads regardless of thread count (1/2/4/8) or threading layer; the row-chunked replacement measured 1.00x/1.98x/3.92x/7.64x at 1/2/4/8 threads on the same host — real, close-to-linear scaling instead of a hard ceiling. On the real chr21 pipeline (`--workers 4`), the exponential+binary-search portion of `filter_width_search` (the phases this targets) dropped from 5s to 1s (~5x), and the whole `filter_width_search` phase (including still-serial-by-design trackback) from 7s to 4s (~43%), for a 61s -> 58s end-to-end wall-clock improvement (chr21 is a small chromosome; `filter_width_search` is a proportionally larger share of wall-clock on bigger ones). Reproduced identically across four independent measurements: the standalone kernel benchmark, an isolated `--workers 1` phase-only A/B, and two full standard `ldetect run --workers 4` profiling runs on separate occasions (step2/step3/local-search timings matched to the second or better across all of them, confirming the change is cleanly isolated to the targeted phase). See `notes/logs/multicore-utilization-filter-width-search.md` for the full investigation, including the dead ends (per-call reset overhead, threading layer) ruled out along the way and a stale-plot false alarm (a leftover `EUR-chr21-timeline.png`/`.pdf` render showed an unrelated ~3700% one-sample CPU spike; regenerating from the current run's own CSV/log showed no such spike in the actual data — not a real regression, just a stale plot).

**CLI:** no change; `--filter-workers`/`--workers` semantics are unchanged, only the underlying implementation.

---

## 16. Array-backed matrix-to-vector conversion (`matrix_analysis.py`, `_util/vector_array.py`)

**Affected code:** `MatrixAnalysis.calc_diag_lean`/`calc_diag_array` in `src/ldetect_lite/matrix_analysis.py`; `write_diag_vector_array` and its partition helpers in `src/ldetect_lite/_util/vector_array.py`

The original `calc_diag_lean` read each covariance partition into nested Python dictionaries (`{locus: {locus: {"corr_coeff": ...}}}`) and, for every locus, scanned outward through neighboring loci in pure Python to accumulate the `r²` sum for that locus. This is object- and dict-lookup-heavy per pair, on top of the per-partition Python loop itself.

`calc_diag_lean` now defaults to `calc_diag_array`, which reads each partition's `(lo, hi, shrink_ld)` arrays directly, derives the sorted unique locus set with `np.unique`, maps row endpoints to locus indices with `np.searchsorted`, and accumulates each locus's `r²` sum with `np.bincount` instead of a Python-level dict scan. `matrix_workers > 1` additionally parallelizes across partitions via a `ProcessPoolExecutor` (`_write_diag_vector_array_hdf5_parallel`). The old dictionary implementation (`_calc_diag_lean_legacy`) is retained only as a correctness fallback, reachable via `calc_diag_lean(..., backend="legacy")`; it is not used by any CLI path.

**Exactness:** covered by the existing array-vector equivalence regression tests and the toy/full-chromosome reproduction fixtures — array and legacy vector output match exactly, not just within tolerance.

**CLI:** `ldetect matrix-to-vector`/`ldetect run` use the array backend by default. `--matrix-backend {array,legacy}` selects the backend explicitly; `--matrix-workers N` (default: inherit `--workers`) parallelizes Step 3 across partitions.

---

## 17. Fused direct-vector Step 2/3 (`_util/covariance_sidecars.py`, `shrinkage.py`, `_cli/cmd_run.py`)

**Affected code:** `CovarianceSidecarAccumulator` in `src/ldetect_lite/_util/covariance_sidecars.py`; `_diag_values_impl` and the `sidecar` parameter on `calc_covariance` in `src/ldetect_lite/shrinkage.py`; `_calc_partition`, `_fused_vector_ready`, and `_run`'s Step 2/3 wiring in `src/ldetect_lite/_cli/cmd_run.py`

Step 3 (`MatrixAnalysis.calc_diag_lean`) rereads every persisted covariance partition from HDF5 to build the correlation-sum vector, even though that same row data was already fully in memory moments earlier while Step 2 generated it. `calc_covariance` now accepts an optional `sidecar` that tees the exact `CovarianceRowChunk` stream already being written to the HDF5 partition — the persisted output is byte-for-byte unchanged — and accumulates the partition's vector-sum fragment in memory via the existing `_accumulate_vector_chunk`/`_DiagVectorPartitionResult` machinery. The only independently-derived quantity is the per-locus diagonal, computed by the closed-form `_diag_values_impl` (the `i == j` branch of the pairwise kernel collapses to a pure function of `hap_sums`, verified bit-exact against the persisted diagonal) rather than a second kernel pass — avoiding the class of bug that left an unresolved vector residual in an earlier two-kernel-invocation prototype.

Each Step 2 worker returns its fragment directly as its process-pool result; the fragment is small (per-locus sums, not per-pair covariance) so returning it through the pool is cheap relative to the Step 3 re-read it replaces. A sidecar is marked invalid if `calc_covariance` falls off the single-pass write path partway through (a rare defensive fallback, not expected on well-formed data) — its buffered rows would otherwise be an incomplete, silently-wrong view of the partition.

**Saved fragments for cached reruns** (`_util/vector_fragments.py`, `_collect_vector_fragments` in `_cli/cmd_run.py`). Originally the fast path applied only when every partition was freshly computed in the same run, so any rerun that reused the covariance cache (for example to try other breakpoint settings) paid the full Step 3 re-read, about 11 s on EUR chr21 versus about 1 s fused. Each fragment is now also saved next to its partition as `<chrom>.<start>.<end>.vector.npz` (written to a temporary file, then renamed). A saved fragment is reused only if the partition `.h5` still has the size and modification time recorded at save time, and the plan fields that shape a fragment (`end`, the next partition's start, the center-locus lower bound and its inclusiveness, `snp_first`, `snp_last`) and the format version all match. Otherwise only that partition's fragment is recomputed from its `.h5` with the same per-partition function Step 3 uses, and re-saved. Fresh, saved and recomputed fragments are byte-identical for the same partition, so any mix of them gives the Step 3 vector. Partitions deleted by `--force-covariance` or as invalid take their fragment with them, and `--delete-covariance-cache` removes the whole directory. The fragments are deliberately separate files rather than a group inside each `.h5`: existing caches gain them on their first rerun without any cache file being modified in place.

Measured on the EUR chr21 cache (103 partitions, 1.9 GB; Slurm jobs 4141983 and 4142009 on cbsubscb16, AMD EPYC 7763, shared node, 4 workers; relative numbers only), cached `ldetect run` without the LD-neighborhood plot:

| Cached rerun | Step 3 | Whole run |
|---|---:|---:|
| `--no-fused-vector` (Step 3 re-read) | ~11 s | 33.6-33.8 s |
| No saved fragments yet (all 103 recomputed and saved) | ~10 s | 34.8-35.2 s |
| Saved fragments | ~1 s | 24.0-24.2 s (4 runs) |

The 103 fragments take 4.5 MB in total. Decompressed vectors, breakpoint JSON and BEDs were byte-identical across all four paths.

**Exactness:** `tests/test_cmd_run_fused_vector.py` verifies the fused fragment path produces byte-identical vector output to the post-hoc `MatrixAnalysis.calc_diag_lean` read on real bgzip/tabix-indexed data, and that tee-ing through the sidecar does not change the persisted HDF5 partition at all. It also checks that a first run, a full cached rerun, a partial rerun, a deleted fragment and a touched partition file all reproduce the post-hoc vector; `tests/test_vector_fragments.py` covers the save/load checks. `tests/test_covariance_sidecars.py` covers the accumulator's own lifecycle, including the invalid-marking safety net.

**CLI:** `--fused-vector`/`--no-fused-vector` on `ldetect run` (default: enabled). Requires the compact covariance cache (the sidecar only tees the compact single-pass write path) and the default `--matrix-backend array`; with `--covariance-cache full` or `--matrix-backend legacy` the normal Step 3 read runs instead, rather than erroring. `--matrix-workers` only sets the worker count for recomputing missing or stale fragments.

---

## 18. Genetic-map caching and vectorized genotype decoding (`_util/reference_panel.py`)

**Affected code:** `read_genetic_map`, `read_reference_panel` in `src/ldetect_lite/_util/reference_panel.py`

Followed up on an external I/O review (`notes/logs/covariance-io-optimization-review.md`, distilled in `notes/findings/covariance-io-optimization.md`) that flagged two concrete, verifiable inefficiencies in the per-partition covariance ingestion path:

1. `read_genetic_map` fully re-parsed the entire gzipped genetic map on every call, even though one `ldetect run` invocation passes the same chromosome-wide map to every partition's `calc_covariance` call. Now `@functools.cache`d per process — a `ProcessPoolExecutor` worker that handles multiple partitions parses the map once, not once per partition — and the parse itself switched from a per-line Python loop to `np.loadtxt`. Measured on a synthetic 1M-row map (realistic per-chromosome scale): ~0.29s per call, ~8.8s of aggregate waste per chromosome run at ~30 partitions before caching. Safe because the returned dict is read-only downstream (no caller mutates it) and every caller passes a stable path per run.
2. `read_reference_panel` decoded genotypes via `variant.genotypes` (builds a Python list of tuples) followed by a per-individual Python loop to unpack and validate them. Switched to `variant.genotype.array()`, `cyvcf2`'s vectorized `(n_samples, 3)` `int16` array form of the same data, letting the phased/missing check and haplotype-row build run as NumPy ops. Measured 1.71x faster on a synthetic 500-sample/5000-variant panel, byte-identical output. The now-unused `n_haps` parameter was removed from `read_reference_panel`'s signature.

**Exactness:** `tests/test_reference_panel.py` (new) covers the caching behavior directly; the existing `tests/test_shrinkage.py` `calc_covariance` suite (missing-individual, unphased/missing-genotype, duplicate-position edge cases) passed unchanged against the new code path.

**Not done:** the review's higher-effort proposals (a whole-chromosome packed haplotype cache; a CSR/banded covariance storage schema) were evaluated and not implemented — see `notes/findings/covariance-io-optimization.md` for why.

**CLI:** no change; transparent to `calc_covariance`'s callers.

---

## 19. Sort-free unique/count for sorted covariance rows (`_util/sorted_unique.py`)

**Affected code:** `sorted_unique_counts`, `unique_loci` in `src/ldetect_lite/_util/sorted_unique.py`; `write_compact_covariance_partition_hdf5_append` in `io/covariance_hdf5.py`; `CovarianceSidecarAccumulator.finalize_vector` in `_util/covariance_sidecars.py`; `_compute_diag_vector_partition_array` in `_util/vector_array.py`; `_metric_arrays_from_files`/`_metric_arrays_from_partitions` in `_util/covariance_array.py`; `summarize_covariance` in `_util/covariance_summary.py`

A per-row cost breakdown of Step 2 (synthetic 8,000-SNP / 758-haplotype partition with a neutral MAC>=1 frequency spectrum, ~3M emitted rows, cbsubscb19) showed the bitpacked kernel itself was no longer the dominant cost: kernel + position gathers took 28 ns/row, while the compact HDF5 append writer took 50 ns/row, and ~28 ns/row of that was a single `np.unique(lo, return_counts=True)` per chunk building the `lo_values`/`lo_offsets` index. zstd level made no measurable difference (zstd-1, zstd-3 and uncompressed writes were within ~5 ns/row once warmed up). The rows are sorted by `(lo, hi)` by construction (and validated as such on the line before), so the sort was pure waste: distinct values and counts are run boundaries, an O(n) pass (0.4 ns/row).

The same pattern -- `np.unique(np.concatenate((lo, hi)))`, sorting 2n row endpoints to recover a partition's locus set -- appeared in the fused-vector sidecar finalize, the Step 3 array path, both metric loaders, and `covariance-summary`. `unique_loci` takes the run boundaries of sorted `lo` and only membership-checks `hi` against them with `searchsorted`: in compact covariance every locus with any row has its own diagonal row, so `hi` endpoints are normally already present, and any that aren't are merged in with `union1d`, keeping the result exact regardless. Measured 17.8 vs 34.7 ns/row on the same rows. Both helpers detect unsorted input (e.g. legacy full-schema rows) in O(n) and fall back to `np.unique`, so no caller needs schema-specific handling.

**Exactness:** both helpers return exactly what the `np.unique` call they replace would, including dtype; `tests/test_sorted_unique.py` checks parity on edge cases (empty, single, unsorted fallback, `hi` values outside `lo`, mixed int32/int64), randomized partition-shaped rows with and without the diagonal, and that the append writer's `lo_values`/`lo_offsets` index is unchanged when one `lo` run is split across streamed chunks. The existing suite (including the fused-vector byte-identity tests) passes unchanged.

**Speed:** compact HDF5 append writer 50.7 -> 20.7 ns/row (2.4x, identical file size), i.e. Step 2's kernel+write cost per emitted row 79 -> 49 ns, before VCF decode. End to end on EUR chr21 (1000G Phase 1, 379 individuals, `ldetect run --workers 4`, cbsubscb19, two alternating reps after warm-up): Step 2 ~24.5 s -> 22 s, total wall 50.5 s -> 48.1 s, same peak RSS; all 103 covariance partitions, the vector, breakpoint JSON and BED bitwise identical to the pre-change build.

**CLI:** no change.

---

## 20. Pack haplotypes at decode time (`_util/reference_panel.py`)

**Affected code:** `read_reference_panel` (new `layout` argument), `pack_haplotype_rows`/`unpack_haplotypes`, `ReferencePanel` in `src/ldetect_lite/_util/reference_panel.py`; `_build_covariance_inputs`/`calc_covariance` in `src/ldetect_lite/shrinkage.py`

A per-stage profile of serial Step 2 over all 103 EUR chr21 partitions (377,790 partition-SNPs, 281M emitted rows) showed the bitpacked kernel was only 8% of the time (6.5 s) and HDF5 writes another 8%; 83% was getting genotypes into arrays: 39.8 s of VCF reading and 24.4 s of `_build_covariance_inputs`. The panel was decoded into a Python `list[list[int]]` (one `gt.tolist()` of 2N ints per variant), converted back with `np.array(list)`, then re-packed into `uint64` words by `_pack_haplotypes_impl`. `read_reference_panel` now writes each usable record straight into NumPy buffers: with `layout="packed"` (what `calc_covariance` uses for the default bitpacked kernel) rows go into a bounded 4096-row `uint8` block that `np.packbits` packs into the identical word layout whenever it fills; `layout="uint8"` (all other paths) fills a growable `uint8` matrix. Duplicate-position de-duplication moved inline (first usable record wins, as before). The rare `uint8` fallbacks after a failed bitpacked single-pass write unpack via `ReferencePanel.haplotype_matrix()`.

**Exactness:** `tests/test_reference_panel.py` checks `pack_haplotype_rows` against `_pack_haplotypes_impl` across word boundaries (1-758 haplotypes, including allele index 2), and both layouts against an independent list-based oracle on a random 140-haplotype panel with unmapped, unphased, missing and duplicate records, non-VCF sample order, region queries and forced block flushes. EUR chr21 end to end: all 103 partitions, vector, JSON and BED bitwise identical to `main`.

**Speed and memory:** serial Step 2 on EUR chr21 77.4 s -> 51.6 s (`array_seconds` 24.4 -> 1.0 s). With `ldetect run --workers 4` (same node, alternating reps, on top of #19): Step 2 ~32 s -> ~29 s and peak RSS ~630 -> ~580 MB. The 4-worker gain is smaller than serial/4 would suggest; wall times on this run were noisier (node shared) than the #19 measurement.

**What remains in Step 2:** VCF text parsing. ~75% of `vcf_seconds` is htslib iterating records before any genotype access; converting the same panel to a GT-only BCF (`bcftools annotate -x INFO,^FORMAT/GT -Ob`, 15 s once) cuts per-partition decode 3.5-4x (46.1 s -> 11.3 s for all chr21 partitions, serial). Separately, partitions overlap (their lengths sum to 1.55x the chromosome span), so each SNP is decoded ~1.5x; a whole-chromosome packed cache prototype (out-of-tree benchmark script; decodes once and slicing per partition with tabix overlap, per-region skip counts and per-region dedupe reproduced) matched the per-partition path exactly on all 103 partitions, decoding chr21 in 20.0 s serial (6.4 s from the GT-only BCF) vs 37.4 s, with slicing taking 0.03 s total.

**Ruled out on the kernel side:** LLVM already compiles `_popcount64`'s SWAR code to a single hardware `popcnt` instruction, and the bitpacked kernel is only about 8% of Step 2 on real data. An exact frequency-bound pair-skip prototype gave only 1.08-1.14x on the kernel.

**Worker scaling and why the cache was shelved:** Step 2 scales well across physical cores. `ldetect run` on EUR chr21 on a Slurm `-c 8` allocation (4 physical cores plus their hyperthread siblings, AMD EPYC 9554):

| Input | Step 2, 1 worker | 2 workers | 4 workers | 8 workers (4 cores + HT) |
|---|---:|---:|---:|---:|
| `.vcf.gz` | 75 s | 38 s | 20 s | 16 s |
| GT-only `.bcf` | 46 s | 24 s | 13 s | 10 s |

The BED was byte-identical across all eight runs, both inputs and every worker count. An earlier `-c 4` measurement that suggested only ~1.8x at 4 workers was most likely an allocation of 2 physical cores plus hyperthreads; Slurm `-c` counts hardware threads on this cluster. At this scaling, the whole-chromosome cache would save about 4-5 s of a 20 s Step 2 on VCF input and about 1-2 s of 13 s on the recommended GT-only BCF input. That is not worth restructuring `cmd_run` for, so the cache is shelved. Full measurements: `notes/findings/step2-covariance-profiling.md`. If it is revisited (for example, for much larger panels where decode dominates), share it across workers as a read-only memory-mapped `.npy` in node-local scratch rather than pickling it to each worker. Packed size is `n_records x ceil(2N/64) x 8` bytes: ~21 MiB for EUR chr21, ~200 MB estimated for chr2, ~3.5 GB for chr2 at N=10,000.

**CLI:** no change.

---

## 21. Crossing-first streaming metric (`_util/covariance_array.py`)

**Affected code:** `_metric_partition_result` and the new `_metric_crossing_sum` in `src/ldetect_lite/_util/covariance_array.py` (the streaming metric used by `metric_from_files` for the Fourier and final metrics)

A cProfile of serial `find-minima` on EUR chr21 (83.6 s) put 31 s in the two streaming metric passes over the 281M cached covariance rows. Of that, 17.5 s was `np.searchsorted`, mostly looking up both endpoints of every pair row in the chromosome-wide diagonal index (~233k positions), and another 7.3 s was masked copies. Only afterwards were rows filtered to those crossing a breakpoint, which are a small fraction. The metric now computes the crossing mask first, with a `searchsorted` into the ~24 breakpoints, and runs the diagonal lookups, has-diagonal check and positivity filter only on crossing rows.

**Exactness:** the rows that reach `np.sum`, their order and their r2 values are unchanged, so the result is bitwise identical. A test (`test_crossing_first_metric_is_bitwise_identical_to_previous_order`) runs `metric_from_files` against a verbatim copy of the previous per-partition routine, comparing with exact float equality. It uses random overlapping partitions with missing and zero diagonals, breakpoints on and between loci, and both single-chunk and 7-row chunked reads. On EUR chr21, the breakpoint JSON was byte-identical to the old code's in all 10 runs. The debug-only counter `normalized_rows` now counts crossing candidate rows.

**Speed:** each metric pass on chr21 drops from ~16 s to ~6 s serial. `find-minima` on the cached chr21 covariance (cbsubscb19, `-c 8` = 4 cores + HT, two reps after warm-up) went from 80.7 s to 59.7 s serial (-26%) and from 20.8 s to 16.6 s at `--workers 8` (-20%).

**What remains in Step 4:** local search (~36 s serial, ~8 s at 8 workers) is now the largest piece, split between per-row lookups/accumulation, overlap de-duplication (`_first_seen_pair_mask`) and re-reading overlapping partitions for each window. The lookups and de-duplication were later vectorized (section 23); re-reading overlapping partitions would need a redesign of window assembly that respects the multi-partition exactness constraint, and was not attempted. Filter-width search (~13 s serial, 46 direct convolutions) could use FFT convolution, but that changes floating-point rounding and so possibly breakpoints. It would only be acceptable as an opt-in, non-exact mode.

**CLI:** no change.

## 22. Vectorized LD-neighborhood sampling (`ld_neighborhood.py`)

**Affected code:** `BottomKSampler`, `iter_boundary_r2`, `window_row_bounds`, `r2_with_mask` and `chromosome_separation_samples` in `src/ldetect_lite/ld_neighborhood.py`; `examples/MacDonald2022/scripts/plot_ld_neighborhood_separation.py` now uses the same helpers.

**Problem:** `ldetect run --generate-ld-neighborhood-plot`, which the reproduction Snakefiles always request, spent about 62-71 s on EUR chr21, more than Steps 2 and 4 combined. The sampler converted every in-window r² value to a Python list and ran a per-value reservoir loop (~0.6 µs/value). Each boundary also read every owned row of each overlapping partition, not just the rows inside its window, and r² was looked up per category against the whole chromosome's diagonal.

**Fix:**

- **Bottom-k sampling.** Every value gets an independent uniform key and the 200,000 values with the smallest keys are kept, using `np.argpartition` on buffered batches. This is the same distribution as reservoir sampling (a uniform random subset without replacement) and is deterministic for a seed. Once the sample is full, values whose key is above the current cut-off are dropped before buffering.
- **Window-clipped reads.** Each partition's owned `lo` range is clipped to `[boundary - window, boundary + window]` before reading, so rows the window mask would drop are never read or decompressed.
- **One r² pass per chunk.** r² is computed once per chunk against the window's slice of the diagonal (which stays cache-resident), then split into left/across/right.

**Measured impact** (Slurm job 4141936, cbsubscb16, AMD EPYC 7763, shared node, 8 slots; relative numbers only): `chromosome_separation_samples` on the EUR chr21 cache with its 23 `fourier_ls` breakpoints took 50.87 s and 53.69 s with the old code and 7.57 s twice with the new code (**~6.9x**). Inside `ldetect run` the plot step took 8 s with covariance cached and 14 s on the clean run, against ~62-71 s on cbsubscb17 before. On a synthetic 8 Mb cache the speedup was ~4.8x.

**Exactness:** the sample is still a uniform random subset, but different values are drawn than before (different random number generator), so the plot changes slightly. r² quartiles per category on chr21 matched the old code's to the printed precision. The MacDonald2022 script's per-boundary TSV, which summarizes every in-window pair rather than a sample, was byte-identical between old and new code on the synthetic cache, confirming the clipped reads and single r² pass see exactly the same pairs. `tests/test_ld_neighborhood.py` adds sampler tests (cap, determinism, equal inclusion odds under uneven chunking) and a brute-force comparison over overlapping partitions.

**CLI:** no change.

## 23. Vectorized local-search precompute (`local_search.py`)

**Affected code:** `_FirstSeenPairFilter`, `_PositionIndex`, `_add_hdf5_segment_values`, `_add_row_chunk_values` and `DenseLocalSearchAccumulator.lookup` in `src/ldetect_lite/local_search.py`

Local search re-reads every covariance row in each breakpoint's window (505M rows for the 23 Fourier breakpoints on EUR chr21) and sums r2 per locus. With `-v debug` logging, serial `find-minima --subset fourier_ls` on the cached chr21 covariance spent 38 s in this precompute. Three parts were Python- or binary-search-bound:

- **Overlap de-duplication (8.8 s).** Pairs in overlapping partitions appear in both, and the first one read wins (99M of the 505M rows are duplicates). The old `_first_seen_pair_mask` looped over each distinct `lo` in Python, with one `np.isin` and one `np.union1d` per locus. `_FirstSeenPairFilter` keeps the kept pairs as one sorted key array (`lo` and `hi` packed into a `uint64`, or 16-byte keys if a position needs more than 32 bits). Each chunk then costs a range test plus one `searchsorted`. HDF5 writers enforce sorted unique `(lo, hi)` rows within a partition, so pairs only repeat across partitions. The filter therefore keeps only the pairs some later partition can reach (`lo` at or past that partition's first locus) and drops the rest before reading each partition.
- **Diagonal and accumulator lookups (9.2 s + 7.5 s).** Each kept row looked up both endpoints in the segment diagonal and in the accumulator's loci with `np.searchsorted`. The `hi` endpoints arrive in no particular order, so the binary search's cache misses dominate. `_PositionIndex` builds a dense `int32` position-to-index table over the positions' span, so each lookup becomes one gather. The table is used only up to 8M bp (32 MiB) and only when positions are strictly increasing; otherwise it falls back to `searchsorted`. The in-memory (cached) local-search path now shares `_add_row_chunk_values` instead of repeating it inline.

**Exactness:** the same rows are kept, normalized and summed in the same order, so the breakpoint JSON is byte-identical. Unit tests check the filter against a Python `set` reference over random unsorted chunks, including positions past 32 bits. They also check `_PositionIndex` against `searchsorted` for dense, too-wide, non-increasing and empty inputs. Existing tests already compared duplicate pairs across partitions against the legacy path. On EUR chr21, the `fourier_ls` and all-subset JSONs were byte-identical to `main` in every run.

**Speed:** cached EUR chr21 covariance on a shared AMD EPYC 7763 node (cbsubscb16, 4 cores + HT, `-v debug`, two alternating reps; relative numbers only):

| `find-minima` | before | after |
|---|---:|---:|
| Local search precompute, 1 worker (sum over breakpoints) | 38.1 s | 21.0 s |
| - de-duplication | 8.8 s | 4.1 s |
| - diagonal normalize | 9.2 s | 4.0 s |
| - accumulator lookup | 7.5 s | 1.4 s |
| Local search, `--workers 4` | 13.1-13.2 s | 9.2-9.4 s |
| `--subset fourier_ls`, `--workers 4`, whole run | 23.3 s | 19.4-19.7 s |
| All subsets, `--workers 4`, whole run | 41.7 s | 33.3 s |

Peak RSS per process rose by about 50 MB (`--workers 4`: 355 MB to 412 MB; serial: 475-482 MB to 526-529 MB), from the dense lookup tables and the kept-pair keys. HDF5 reads (~6 s serial) are now the largest single part of the precompute.

**CLI:** no change.

---

## 24. Base pipeline optimization batch (HDF5 v2 CSR, owned-only Step 2, plateau-safe O(N log W) Hann filter, single-sweep local search, shared worker pool)

**Affected code:** `io/covariance_hdf5.py`, `_util/covariance_array.py`, `metric.py`, `local_search.py`, `filters.py`, `find_minima.py`, `pipeline.py`, `_util/vector_array.py`, `_util/covariance_sidecars.py`, `shrinkage.py`, `ld_neighborhood.py`, `_cli/cmd_run.py`, `_cli/cmd_covariance.py`

A comprehensive optimization pass across Steps 2–5 on `main`:

- **HDF5 v2 CSR layout & cross-cutting I/O:** Bumped the HDF5 covariance schema to `version=2` (`ldetect run` automatically regenerates older v1 caches). Dropped the redundant `covariance/lo` dataset and reconstruct arbitrary `lo` slices on the fly from CSR `index/lo_values` (stored in `position_dtype`) + `index/lo_offsets` (~17× faster than reading and decompressing `covariance/lo` from disk). Lowered default `zstd` level from 3 to 1 and added `--covariance-compression lz4`. `_position_array` returns immediately on already-`int32` arrays, and `HDF5CovariancePartitionReader` caches `lo_values`/`lo_offsets` per handle and pre-clamps `iter_owned_rows` for a zero-copy fast path.
- **Owned-only Step 2 partition writes & kernel tuning:** In `ldetect run` (`compact` + `array`), each partition computes and stores only its owned `lo` pairs (`[start_0, start_1]` for partition 0; `(start_p, start_{p+1}]` for `p > 0`) while keeping full `[start, end]` diagonals via `_diag_values_impl` and streaming all owned pairs directly into `CovarianceSidecarAccumulator` / Step 3. This cuts Step 2 pair computation nearly in half, shrinks the EUR chr21 HDF5 cache by 34.4% (2.00 GB → 1.31 GB), and eliminates cross-partition duplicate pairs. `_pairwise_ld_compact_chunk_bitpacked_impl` hoists `f_arr = hap_sums / n_total` and adds bit-exact `math.exp()` skips (cutoff pre-check on `d_naive`, `df == 0`, repeated `gpos_j`), and trusted single-pass writes pass `assume_sorted_unique=True`.
- **Plateau-safe $O(N \log W)$ Hann convolution:** For `width >= 64`, `apply_filter_serial` / `apply_filter_threaded` use `scipy.signal.oaconvolve` paired with an $O(N)$ `@_njit_nogil` `_snap_constant_windows` pass over the reversed kernel's active nonzero support (`conv_kernel != 0.0`). This fixes the FFT flat-plateau ripple that caused §11's revert while cutting EUR chr21 filter-width search from ~1.83 s to ~0.21 s (~9×) with identical `found_width` and minima indices in both `symmetric` and `scipy-periodic` modes. One width-to-minima-count cache is shared across exponential search, binary search, and trackback, and `find_breakpoints` caches `filtered_minima_ind` to skip the final redundant convolution at `found_width`.
- **Step 4 partition-centric single-sweep local search:** Segment reads are clipped to `[snp_first, snp_last]`, chunk normalization/lookup/accumulation is fused into Numba kernels (`_accumulate_chunk_dense_tables_impl` / `_accumulate_chunk_bsearch_impl`), and `_FirstSeenPairFilter` is skipped entirely on `owned_only` or single-partition segments (using an $O(n + m)$ Numba two-pointer scan + linear merge when dedup is needed). `run_hdf5_local_search_batch` runs contiguous breakpoint runs per worker in a single ascending partition sweep, opening and decompressing each HDF5 partition at most once per worker while lazily allocating/releasing per-segment dense lookup tables to bound RSS.
- **Step 4 streaming metric:** Writers persist `max_hi` as an HDF5 partition attribute so `metric_from_files` skips breakpoint-free partitions entirely. Partition `lo` reads are clipped to the last crossable breakpoint, single-breakpoint chunks use a direct comparison fast path, `covariance/shrink_ld` is lazily read only for the sub-slice covering crossing rows, and `find_breakpoints` reuses one chromosome `OwnedIndex` across metric passes.
- **Shared worker pool across Steps 2–5:** `ldetect run` creates a single `ProcessPoolExecutor` and passes it through Step 2 covariance, Step 3 fragment recomputation, Step 4 streaming metrics and local search, and Step 5 LD-neighborhood sampling instead of spawning up to 5 separate worker pools per chromosome.
- **Step 3 & Step 5:** Fused Numba `_accumulate_vector_chunk` (two-pointer `lo`, same-grid fast path) and streaming `CovarianceSidecarAccumulator.configure_streaming()`; multi-worker boundary sampling in `chromosome_separation_samples`, dense `_PositionIndex` lookups in `r2_with_mask`, and geometric-skip sampling in `BottomKSampler` once full.

**Exactness:** On 1000G EUR chr21, the breakpoint JSON and BED are **byte-identical** to `4d4dde5` (for both `zstd` and `lz4`, fused and `--no-fused-vector`) and reproduce the published Berisa & Pickrell EUR chr21 blocks exactly (24/24 blocks, 0 bp offset, `bp_jaccard=1.0`). With per-center owner bounds (`_build_owned_center_bounds`, `FRAGMENT_FORMAT_VERSION = 2`), owned-only Step 2 vectors match non-owned vectors with no cross-partition spillover (including across centromeres such as EUR chr6). All toy chr2 exactness checks pass (`max_abs_diff = 2.78e-17` covariance, `5.68e-14` vector, exact breakpoints and BED). On extreme non-monotonic legacy maps (opted in via `--allow-nonmonotonic-map`), `_is_oaconvolve_safe` falls back to exact direct convolution whenever dynamic range or non-finite values would risk FFT spectral leakage, and `LocalSearch._search_array` guards catastrophic cancellation on extreme sums.

**Measured impact** (16-core local workstation, A/B against `4d4dde5` on the same GT-only BCF, EUR chr21 `--workers 4 --generate-ld-neighborhood-plot`):

| Metric / Phase | Before (`4d4dde5`) | After (`zstd`, default) | After (`lz4`) | Speedup vs `4d4dde5` |
|---|---:|---:|---:|---:|
| Clean run wall time | 31.05 s | **13.20 s** | **11.81 s** | **2.35x** / **2.63x** |
| Cached rerun wall time | 19.52 s | **6.37 s** | **4.45 s** | **3.06x** / **4.39x** |
| HDF5 cache size on disk | 2.00 GB | **1.31 GB** (-34.4%) | **1.38 GB** (-31.0%) | — |
| Filter-width search | ~3 s | **~0.21 s** | **~0.21 s** | **~9–14x** |
| Local search (`fourier_ls`, 23 bps) | 6.46 s | **1.37 s** | **~1.1 s** | **4.72x+** |

On the toy chr2 function benchmark (`benchmark_functions.py`, median of 5 repeats): `matrix_to_vector` 21.6 ms -> 10.6 ms (2.04x), `find_minima` 94.7 ms -> 57.1 ms (1.66x).

**Genome-wide cluster replication** (BioHPC SLURM compute nodes, default `zstd` level 1; full per-chromosome tables and Step A A/B details in `notes/logs/v0.6.0-replication-2026-12.md`):

| Suite | Runs | Total v2 HDF5 cache | Sum wall / Sum CPU | Peak single-run RSS | Reproduction / Exactness |
|---|---:|---:|---:|---:|---|
| Step A `ldetect_original` sentinel A/B (`4d4dde5` → `e58e3e9`, `workers=4`) | 12 | — | 2,966 s → **719 s** (**4.13×**) / 9,096 s → **2,027 s** (**4.49×**) | 4,059 → **907 MiB** (**−77.7%**, `EUR chr6`) | 12/12 exact widths, loci & byte-identical BEDs |
| Step A `MacDonald2022` sentinel A/B (`4d4dde5` → `e58e3e9`/`d9a7ed1`, `uint8`, `workers=4`) | 6 | — | 513 s → **204 s** (**2.51×**) / 1,660 s → **604 s** (**2.75×**) | 1,568 → **444 MiB** (**−71.7%**) | 6/6 exact widths, all 4 subsets & byte-identical BEDs |
| Step B `ldetect_original` (AFR/ASN/EUR chr1–22) | 66 | **424.08 GB** (−51.6% vs v1 876.43 GB) | 11,561 s / 7.02 h | 1,165.7 MiB (`EUR chr2`) | All 66 match 2026-07-03 published-BED baseline to 4 dp; EUR 22/22 byte-identical vs v0.5.3 |
| Step D `MacDonald2022` (4 primary tracks chr1–22, `uint8`, all 4 subsets) | 88 | **273.58 GB** | 12,607 s / 12.12 h | 862.9 MiB (`pyrho_AFR chr2`) | `EUR` exact (1.000/0.999/1.000); all 3 `pyrho_*` tracks match or slightly improve vs Jul 2026 |
| Step C `oaconvolve` vs direct audit | 242 | — | — | — | **0 / 242** mismatches (66 `symmetric` + 176 `scipy-periodic`) |

**CLI:** added `--covariance-compression lz4` on `ldetect run` and `ldetect calc-covariance` (default remains `zstd`, now at level 1), and `--allow-nonmonotonic-map` on `ldetect run`, `ldetect partition-chromosome`, and `ldetect calc-covariance` (non-monotonic maps now fail fast by default).

---
