# LDetect-lite

[![PyPI](https://img.shields.io/pypi/v/ldetect-lite)](https://pypi.org/project/ldetect-lite/)
[![Tests](https://github.com/adamyhe/ldetect-lite/actions/workflows/tests.yml/badge.svg)](https://github.com/adamyhe/ldetect-lite/actions/workflows/tests.yml)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/ldetect-lite?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/ldetect-lite)

A fast (~60x) re-implementation of [LDetect](https://bitbucket.org/nygcresearch/ldetect), a method for calculating approximately independent linkage disequilibrium (LD) blocks in the human genome. The algorithm is described in [Berisa & Pickrell, 2016](https://academic.oup.com/bioinformatics/article/32/2/283/1743626).

## Installation

LDetect-lite is available through PyPI:

```bash
pip install ldetect-lite
```

Or, with [uv](https://docs.astral.sh/uv/):

```bash
uv tool install --compile-bytecode ldetect-lite
```

`--compile-bytecode` is optional but recommended: uv skips bytecode compilation by default, so without it the first `ldetect` run in a fresh environment spends extra time compiling NumPy, SciPy, Numba and matplotlib on import (about 30 s on a cluster node). `pip install` already compiles. In a uv-managed checkout, use `uv sync --compile-bytecode` or set `UV_COMPILE_BYTECODE=1`.

This installs three equivalent CLI entry points — `ldetect-lite`, `ldetect`, and `ldl` — so pick whichever is most convenient; examples below use `ldetect`.

The main `ldetect run` pipeline reads the VCF/BCF reference panel via [cyvcf2](https://github.com/brentp/cyvcf2), a core dependency installed automatically — no separate `tabix` binary or htslib system package is required to *run* the pipeline. However, the reference panel must be indexed before running `ldetect run` — `bcftools index` (for `.bcf`, recommended; see below) or `tabix -p vcf` (for `.vcf.gz`), from [htslib](https://www.htslib.org/)/[bcftools](https://samtools.github.io/bcftools/) — since region-based partition reads require one.

## Usage

### Preparing the reference panel (recommended)

Most of the covariance step's runtime goes to parsing the reference panel, not computing LD: `ldetect` only reads `GT`, but htslib still has to parse every other INFO/FORMAT field in a VCF text record (e.g. the `GL`/`DS` fields in 1000 Genomes releases). Converting the panel once to a GT-only BCF removes that cost:

```bash
bcftools annotate -x INFO,^FORMAT/GT -Ob -o 1000G.chr2.gt.bcf 1000G.chr2.vcf.gz
bcftools index 1000G.chr2.gt.bcf
```

Then pass `--reference-panel 1000G.chr2.gt.bcf`. This keeps every record, position, and genotype, so results are unchanged (on EUR chr21 the BED was byte-identical to the VCF run). On EUR chr21 from 1000 Genomes Phase 1 (379 individuals), it made reading genotypes for all covariance partitions 3.5–4x faster (46 s to 11 s, serial). The conversion took 15 s, so it roughly pays for itself in a single run and is pure gain when the same panel is reused across runs or populations. If you're analyzing one population from a larger panel, you can also add `-S individuals.txt` (via `bcftools view -S individuals.txt -Ou ... | bcftools annotate ...`) to drop the other samples.

### End-to-end pipeline

```bash
ldetect run \
  --genetic-map chr2.interpolated_genetic_map.gz \
  --reference-panel 1000G.chr2.gt.bcf \
  --individuals eurinds.txt \
  --chromosome chr2 \
  --output-dir results/chr2/
```

This writes `results/chr2/chr2-ld-blocks.bed` — a BED file of approximately independent LD blocks.

Global options (before the subcommand):

- `-v / --verbosity {debug,info,warning,error}` — logging verbosity (default: `info`; use `warning` to silence progress messages, `debug` for full detail)

Options:

- `--ne FLOAT` — effective population size Ne used by the Wen & Stephens shrinkage estimator (default: 11418.0, the CEU/HapMap II value; reproduction configs may override this for non-European populations)
- `--cov-cutoff FLOAT` — LD pairs with absolute shrinkage correlation below this threshold are not written to disk, reducing storage (default: 1e-7)
- `--covariance-cache {compact,full}` — partition cache schema for `ldetect run` (default: `compact`). Compact caches write only canonical position pairs, `shrink_ld`, diagonals, and lookup indexes, which is enough for restartable matrix-to-vector, metric, and local-search steps. Use `full` when debugging or when later running full-matrix/heatmap readers.
- `--covariance-compression {lzf,zstd}` — HDF5 compression codec for covariance partitions (default: `zstd`). `zstd` is smaller and faster to read/write than `lzf` at equal precision — see `docs/optimizations.md`.
- `--ld-kernel {bitpacked,uint8}` — compact covariance pair-count backend (default: `bitpacked`). `bitpacked` uses packed haplotypes and popcounts. `uint8` keeps the older array-sum backend available for reference and diagnostics; use it when requesting `--covariance-cache full`.
- `--n-snps-bw-bpoints N` — target mean number of SNPs between consecutive breakpoints; controls block granularity (default: 10000, following Berisa & Pickrell 2016). The target breakpoint count is `ceil(n_snps / N - 1)`. Mutually exclusive with `--n-bpoints`.
- `--n-bpoints N` — directly specify the number of breakpoints, bypassing the `--n-snps-bw-bpoints` formula; useful when replicating a published analysis with a known block count
- `--subset {fourier,fourier_ls,uniform,uniform_ls,dp}` — which breakpoint set to write to the BED file (default: `fourier_ls`; see `docs/pipeline-steps.md` step 4). `dp` is the exact-optimal splitter described [below](#exact-dp-block-splitter-dp-subset) and needs `--dp-n-block`.
- `--all-breakpoint-subsets` — compute all four LDetect breakpoint sets in the JSON output (plus `dp` when `--subset dp`). By default, `run` computes only the requested `--subset` and its dependencies to avoid unused local-search work.
- `--workers N` — parallel workers for the pipeline (default: 1); set to the number of available cores to speed up covariance calculation (step 2) and, unless overridden below, matrix-to-vector, local search, and metric scoring as well
- `--matrix-workers N` — override parallel workers for matrix-to-vector partition processing (default: inherit `--workers`)
- `--local-search-workers N` — override parallel workers for local search (default: inherit `--workers`). Higher values can multiply RAM use because each worker loads its own covariance window.
- `--metric-workers N` — override parallel workers for streaming metric row passes during breakpoint scoring (default: inherit `--workers`)
- `--high-precision` — use 50-digit Decimal arithmetic for local search instead of the default float path (slower; mainly useful for exact reference comparisons)
- `--filter-window {symmetric,scipy-periodic}` — Hanning window mode for breakpoint filtering (default: `symmetric`). `symmetric` uses `np.hanning` and is correct for new analyses: Berisa & Pickrell's own supplement specifies the window as `sin²(πn/(N-1))`, the denominator-`N-1` formula that defines the symmetric (not periodic) Hann window — it's also the conventional choice for a windowed-FIR/convolution filter kernel. It's also the setting needed to reproduce published reference blocks generated under scipy <1.1 (e.g. Berisa & Pickrell's original 2015 analysis), where a scipy defect made periodic odd-length windows bit-identical to symmetric ones until it was fixed in scipy 1.1.0 (2018). `scipy-periodic` matches modern SciPy's periodic Hann window (`scipy.signal.get_window(..., fftbins=True)`) and is needed to reproduce modern-scipy-era published output (e.g. MacDonald et al. 2022), which ran the original code after that scipy defect was fixed. See `notes/findings/ldetect-original-reproduction.md` for the full root-cause writeup.
- `--filter-workers N` — minimum Numba threads for adaptive single-filter convolutions during the Step 4 filter-width search (default: 1)
- `--generate-ld-neighborhood-plot` — write a left/across/right LD-separation box plot alongside the BED output: r² distributions sampled from the covariance cache around every computed breakpoint, comparing LD within each neighboring window against pairs that cross it. A useful set of breakpoints should show lower "across" LD than "left"/"right" neighborhood LD. Self-contained sanity check — needs no reference BED. Written to `{output-dir}/{chromosome}-ld-neighborhood.svg`.
- `--ld-neighborhood-window-bp BP` — window size on each side of a breakpoint sampled for `--generate-ld-neighborhood-plot` (default: 500000)
- `--dp-n-block K` — required with `--subset dp`: which block count's solution to write to the BED file
- `--dp-min-size N` / `--dp-max-size N` — minimum / maximum SNPs per `dp` block (defaults: 1 / no limit)
- `--dp-min-size-bp BP` / `--dp-max-size-bp BP` — minimum / maximum physical width per `dp` block (defaults: no limit). A block must satisfy both the SNP and the bp limits. Width is measured from the block's first to its last SNP, so it includes SNP-free gaps such as centromeres; a bp cap narrower than a chromosome's widest gap has no solution.
- `--dp-max-k N` — solve `dp` for every block count from 1 up to N in one pass (default: 500)
- `--dp-candidate-mode {filter,all}` — `filter` (default) allows `dp` cuts only at the local minima of a small fixed-width Hann filter (`--dp-candidate-width`); `all` allows a cut at every SNP, which is exact over every position but only feasible on small regions (memory grows with the square of the candidate count)
- `--dp-candidate-width N` — half-width of the candidate filter for `--dp-candidate-mode filter` (default: 25). Independent of the filter width the `fourier` search finds; smaller widths give more candidates.
- `--dp-thr-r2 FLOAT` — ignore pairs with r² below this in the `dp` objective (default: 0.0)
- `--dp-max-r2 FLOAT` — forbid any `dp` cut that would separate a pair with r² above this (default: 1.0, no constraint)

`ldetect` manages native BLAS/OpenMP/NumExpr/Numba thread caps at CLI startup, before importing numpy/scipy/numba-backed pipeline modules, so `--workers` controls process-level parallelism without multiplying into hidden native thread pools. The default process-parallel stages pin BLAS/OpenMP-style pools to one thread. Step 4's adaptive filter-width search gets its own within-call threading via `--filter-workers`, implemented as a row-chunked `ThreadPoolExecutor` rather than Numba `prange` (see `docs/optimizations.md` #15 for why).

### Exact DP block splitter (`dp` subset)

`fourier_ls` reaches LDetect's objective — the sum of r² over SNP pairs that fall in different blocks — by local search around Fourier-filter minima. The `dp` subset minimizes the same objective exactly, for every block count from 1 to `--dp-max-k` in one dynamic-programming pass, following Privé (2022, `snp_ldsplit()`). Cuts are restricted to the minima of a small Hann filter (`--dp-candidate-width`), about one candidate per 110 SNPs on 1000 Genomes EUR.

```bash
ldetect run \
  --genetic-map chr2.interpolated_genetic_map.gz \
  --reference-panel 1000G.chr2.gt.bcf \
  --individuals eurinds.txt \
  --chromosome chr2 \
  --subset dp --dp-n-block 144 \
  --output-dir results/chr2/
```

The breakpoint JSON's `dp` entry lists every solved block count with its cost and breakpoints (`candidates: [{n_block, cost, loci}]`), so another K can be written later with `ldetect extract-bpoints --subset dp --dp-n-block K` without rerunning. To match `fourier_ls`'s granularity, use its block count: the target breakpoint count plus one (`Target breakpoints` in the log).

At `fourier_ls`'s block count, `dp`'s cost is a median 1e-5 of `fourier_ls`'s across the EUR autosomes, but its blocks are much less even (18 to 155,722 SNPs on EUR). `--dp-min-size` and `--dp-max-size` bound them. With `--dp-min-size 5000 --dp-max-size 30000`, blocks stay within 5,000–30,000 SNPs (block-size CV 0.53, against `fourier_ls`'s 0.34) at a median 15% more cost than the minimum alone, still about 1e-4 of `fourier_ls`'s. The cap does force cuts through long-range LD that the uncapped DP keeps whole (near the chr11, chr6 and chr12 centromeres and in the MHC). The DP streams the covariance partitions into an n_candidates² matrix, so peak memory is about 2 GiB for EUR chr2 and its run time is a few minutes per chromosome. See `notes/findings/dp-splitter-genome-comparison.md`.

Each of the five stages (partition, covariance, matrix-to-vector, find-minima, extract-bpoints) can also be run individually, along with a `covariance-summary` inspection utility — see `docs/pipeline-steps.md`.

The overview command writes `pipeline-overview.svg`; the per-step schematic
command writes SVG/PDF figures under `schematics/plots/`.

### Interpolate genetic maps

Convert a recombination rate map (e.g. the [deCODE map](https://www.science.org/doi/10.1126/science.aau1043) or [HapMap-interpolated 1000G maps](https://github.com/joepickrell/1000-genomes-genetic-maps)) to per-SNP genetic positions required by steps 1 and 2:

```bash
ldetect interpolate-maps \
  --snp-file snps.bed.gz \
  --genetic-map recombination_map.gz \
  --output chr2.interpolated_genetic_map.gz
```

Arguments:
- `--snp-file PATH` — bgzipped BED file of SNP positions (columns: `chrom start end rs_id`); typically extracted from a filtered VCF with `bcftools query -f '%CHROM\t%POS0\t%POS\t%ID\n'`
- `--genetic-map PATH` — gzipped recombination map; interpolation is used to assign a cM value to each SNP position
- `--output PATH` — gzipped output map in the 3-column format expected by steps 1 and 2 (`rs_id  position  cM`)
- `--mode {point,interval,hapmap,macdonald-decode,macdonald-pyrho}` (default: `point`) — interpolation algorithm:
  - `point` — treats `--genetic-map` as discrete `(position, cM)` points and linearly interpolates between the two points bracketing each SNP. Correct for point-sampled maps (e.g. HapMap-interpolated 1000G maps).
  - `interval` — treats each map row as the start of a genomic interval with its own recombination rate (`Begin, rate_cM_Mb, cumulative_cM_at_End`). Correct for interval-rate maps such as deCODE; feeding those into `point` mode silently uses the *next* interval's rate for SNPs in the *current* interval.
  - `hapmap` — treats each map row's cM as the cumulative genetic position at that row's physical position, with the row's rate applying to the following interval. Correct for pyrho/HapMap-format maps.
  - `macdonald-decode` / `macdonald-pyrho` — compatibility modes for reproducing MacDonald et al.'s R interpolation scripts, including their dataframe/indexing conventions. Use these only for replication diagnostics; use `interval`/`hapmap` for corrected coordinates.

## Algorithm

The pipeline detects LD block boundaries by finding local minima in a smoothed diagonal-sum signal derived from the shrinkage LD covariance matrix:

1. **Partition** — chromosome split into ~5000-SNP overlapping windows at low-recombination boundaries
2. **Covariance** — Wen & Stephens shrinkage estimator applied to phased haplotypes; shrinks sample correlations toward the expected LD decay to reduce finite-sample noise
3. **Matrix → vector** — each covariance matrix reduced to a `[position, diagonal_sum]` signal; troughs correspond to LD block boundaries
4. **Find minima** — binary search for optimal Hanning-window filter width; `scipy.signal.argrelextrema` finds local minima; local search refines each breakpoint using sum of squared inter-block correlations as the quality metric
5. **Extract** — chosen breakpoint set written as BED

The available breakpoint sets are `fourier` and `uniform` (raw minima from Fourier-filtered and uniformly-spaced candidates), plus `fourier_ls` and `uniform_ls` (after local search refinement). `fourier_ls` is the recommended output for LDetect-style blocks. `dp` replaces step 4's search and refinement with an exact minimization of the same metric over dense filter-minima candidates (see [Exact DP block splitter](#exact-dp-block-splitter-dp-subset)).

## Known limitations

`ldetect-lite` reproduces the published Berisa & Pickrell (2016) 1000 Genomes LD blocks exactly for ASN (all 22 autosomes) and AFR (all chromosomes except chr22), and matches EUR block counts and coverage exactly but with shifted internal boundaries on chr8–chr12. These two residual divergences (EUR chr8-12, AFR chr22) likely stem from an unidentified upstream input/provenance difference from the original authors' pipeline, not a bug in this implementation — an extensive diagnostic effort ruled out VCF release-version provenance, SNP filtering, genetic map family, `Ne` assignment, duplicate/cross-partition handling, and reference-BED integrity as causes. Reproducing this result uses the `symmetric` default (see above) — the same window shape the original ldetect code's era-contemporary scipy (0.16.0, 2015) actually produced despite the code literally requesting `scipy-periodic`, due to a library defect fixed in scipy 1.1.0 (2018), and the same formula the Berisa & Pickrell supplement specifies mathematically. MacDonald et al. (2022) reproduction, which ran the original code on a post-fix scipy and therefore needs `--filter-window scipy-periodic`, is exact for substantive deCODE/EUR boundaries and high-concordance but not exact for pyrho maps; the remaining pyrho gap is documented as local-search near-tie sensitivity plus map-desert effects, not a planned code change. See `notes/findings/ldetect-original-reproduction.md` and `notes/findings/macdonald2022-reproduction.md` for the full writeups.

## Pre-computed LD blocks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21840998.svg)](https://doi.org/10.5281/zenodo.21840998)

Pre-computed LD blocks are available at [LDetect-lite-replications](https://github.com/adamyhe/LDetect-lite-replications) and on Zenodo.
