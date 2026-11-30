# DP splitter vs fourier_ls, genome-wide EUR — findings

**Findings summary (current as of 2026-11-24).** Distilled for human review.
Dated raw log with job IDs, scripts and the per-chromosome tables:
[`notes/logs/dp-splitter-genome-comparison-2026-11.md`](../logs/dp-splitter-genome-comparison-2026-11.md).
Branch `dp-ld-splitter` at 9af9fbb (rebased onto v0.5.3 `main`).

**Status: not mergeable as is.** The DP gives far lower cost than fourier_ls,
and the comparison is verified, but it needs 26–316 GiB per chromosome
(fourier_ls's whole `ldetect run` needs 2–10 GB, 40 GB on chr11). The fix
(streaming the DP weight matrix from the partitions) is described under
[Memory](#memory) and has not been implemented yet.

## Setup

1000 Genomes Phase 1 EUR, all 22 autosomes, GT-only BCF panels, through
`examples/ldetect_original` (`ldetect run --subset fourier_ls`). Then, per
chromosome, from one whole-chromosome covariance load:

- **Scale check**: DP restricted to fourier_ls's own breakpoints. Its only
  K-block solution is fourier_ls's partition, so its cost must equal the
  breakpoint JSON's `fourier_ls.metric.sum`.
- **Two DP arms** at fourier_ls's block count K, width-25 Hann-minima
  candidates (`--dp-candidate-width` default), `max_k` 500:
  - `unconstrained`: `min_size` 1 (the CLI default);
  - `min5000`: `--dp-min-size 5000`, half the 10,000-SNP target spacing.

The cost is LDetect's objective: the sum of r² over SNP pairs in different
blocks. fourier_ls only reaches it by local search around Fourier minima; the
DP minimizes it exactly over the candidate set.

## Results

At fourier_ls's K, all 22 chromosomes:

| | fourier_ls | DP unconstrained | DP min5000 |
|---|---:|---:|---:|
| Cost / fourier_ls cost, median per chromosome | 1 | 1.2e-5 | 4.0e-5 |
| Highest ratio (chr21 or chr14) | 1 | 0.022 | 0.076 |
| Boundaries within 100 kb of a fourier_ls boundary | — | 353/1681 (21%) | 416/1681 (25%) |
| Block size, SNPs | 57–24,748 | 18–155,722 | 5,000–81,381 |
| Block-size CV, median per chromosome | 0.34 | 1.28 | 0.62 |
| Max crossing r² (6 chromosomes measured) | 0.9989 | ≤ 0.012 | ≤ 0.096 |

fourier_ls's cost ranges from 1.43 (chr21) and 12.6 (chr14) to 388,461
(chr11). The DP's ranges from 0.03 to 3.6.

### Why fourier_ls's cost is so high: a few boundaries in strong LD

Per-boundary decomposition (each crossing pair attributed to the first
boundary it crosses, so the parts sum exactly to the metric) on chr2, 6, 11,
14, 21 and 22:

- **No r² above 1 anywhere** (max 0.9993 on every chromosome). The
  normalization `shrink² / (diag_i · diag_j)` is sound; the large sums are
  real LD.
- **A few boundaries carry most of the cost.** Top 5 boundaries' share:
  chr11 1.00, chr22 1.00 (one boundary: 0.99), chr21 0.83, chr6 0.72,
  chr2 0.72, chr14 0.62.
- **Those boundaries cross many strongly linked pairs**: 55,184 crossing pairs
  with r² > 0.5 on chr11, 17,396 on chr6, 6,413 on chr2, 24 on chr22, none on
  chr14 or chr21.
- **Where:** two of chr11's three costliest boundaries (54.7, 55.1 Mb) sit
  just past the centromere (hg19 gap ~51.6–54.6 Mb) and the third at 49.9 Mb
  before it; the strongest pairs crossing 54.7 Mb run from 51.3 to 54.8 Mb,
  across the gap, which has no SNPs and no recombination. Two of chr6's top
  three (28.9, 29.7 Mb) are in the MHC; the third (61.9 Mb) is at the
  centromere's q-arm edge.

So fourier_ls's fixed ~10,000-SNP spacing forces some boundaries into
long-range-LD regions that local search cannot escape, and these few dominate
its cost. The DP places none there.

### What the cost gap does and does not mean

- The DP is cheaper partly by making blocks very uneven. Unconstrained, it
  produces 18-SNP and 155,722-SNP blocks. A 5,000-SNP minimum halves the CV
  for about 4× the cost genome-wide (3–7× per chromosome), but blocks still reach 81k SNPs (3× the
  largest fourier_ls block). A maximum block size (`--dp-max-size`,
  `--dp-max-size-bp`) was not tested and is the obvious next arm for
  downstream use, where block size sets matrix cost.
- Only ~20–25% of DP boundaries fall within 100 kb of a fourier_ls boundary,
  so the DP is a different partition, not a refinement.
- Restricting candidates to width-25 filter minima means the DP is optimal
  only over those candidates. On chr21, adding fourier_ls's cut positions to
  the candidates lowers the DP cost from 0.031 to 0.019.

## Verification

- **Scale check passes on all 22 chromosomes**: worst relative difference
  4.2e-12 (chr9), all others ≤ 6.4e-13.
- **Independent rescoring** (chr21): `metric_from_files`, the streaming metric
  that reads the HDF5 partitions directly and shares no code with the DP or
  `load_chromosome_covariance`, reproduces fourier_ls's and both DP arms'
  costs to every printed digit (1.434342462, 0.03148985216, 0.109629895).
- **Reproducibility**: chr22's DP costs and cut positions are identical
  across two independent pipeline runs; chr21 matches the earlier smoke test;
  all six re-run per-chromosome BEDs are byte-identical.
- **Pipeline sanity (genome-wide BCF replication)**: the 22-chromosome EUR
  BED matches the published Berisa & Pickrell blocks exactly on chr1–7 and
  chr13–22, with the documented chr8–12 shifts at the recall values recorded
  in `notes/logs/ldetect-original-main-pipeline-audit.md` (0.4105, 0.3467,
  0.2907, 0.4588, 0.3614). 1,703 blocks, mean recall 0.858 at 100 kb.

## Memory

| | Peak RSS |
|---|---:|
| fourier_ls `ldetect run` (whole pipeline, 4 workers) | 2.0–9.2 GB; 40 GB on chr11 |
| DP, whole-chromosome load | 26 GiB (chr21) – 316 GiB (chr11) |

The DP peak is about 150–215 bytes per covariance pair (chr2: 1.74 billion
pairs, 256 GiB; chr11, the worst: 1.59 billion, 316 GiB). It comes from `load_chromosome_covariance`, which the
pipeline also uses for `--subset dp`:

- it keeps the raw per-partition arrays (`partition_arrays`, overlapping
  rows included) alongside the deduplicated chromosome arrays;
- building those arrays concatenates, sorts and masks full copies;
- `optimal_partitions` then makes further full-length copies (region mask,
  loci indices, meta-node indices) before reducing everything to the
  n_meta × n_meta weight matrix W.

Only W is needed. It is at most 13k × 13k (chr2), so W, its suffix matrix L
and the block-cost matrix E together are ~4 GB. Planned fix:

1. **Stream W from the partitions**, in the same two passes
   `metric_from_files` already uses: pass 1 collects loci and diagonals;
   pass 2 normalizes each partition's owned pairs (its ownership rule already
   matches `metric_from_arrays` to every digit), maps them to meta-node
   indices and accumulates into W. Pairs above `max_r2` are kept aside for the
   `max_r2` constraint. Peak memory becomes the largest partition plus
   W/L/E, expected under 10 GB on every chromosome.
2. **Reuse the pipeline's covariance cache when it is already loaded** for
   fourier_ls metrics, instead of loading a second copy.
3. Later, if needed: drop E or L (compute block costs during the DP sweep,
   per the design note `notes/shrinkage_ld_optimized_dynamic_programming.md`
   §2) to bring the dense part from 3 to 1 n_meta² matrix.

The whole-chromosome load also dominates DP wall time: 38–886 s of loading
versus 17–414 s per DP arm.

## Next steps

1. Streaming W (above), checked on chr21 and chr11 to give bit-identical DP
   cut positions and costs to this run's.
2. A max-block-size arm (`--dp-max-size 30000` or a bp limit) on the same
   genome run.
3. Then the `dp-ld-splitter` PR.
