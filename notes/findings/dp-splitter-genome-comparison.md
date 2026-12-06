# DP splitter vs fourier_ls, genome-wide EUR — findings

**Findings summary (current as of 2026-12-04).** Distilled for human review.
Dated raw log with job IDs, scripts and the per-chromosome tables:
[`notes/logs/dp-splitter-genome-comparison-2026-11.md`](../logs/dp-splitter-genome-comparison-2026-11.md).
Branch `dp-ld-splitter`: comparison at 9af9fbb (rebased onto v0.5.3 `main`);
streaming DP and the SNP-cap arms at 7b18563, bp-cap arms at ff616f6,
in-place DP matrices on top of fe0d5fe.

**Status: the memory blocker is fixed.** The DP gives far lower cost than
fourier_ls, and the comparison is verified. It used to need 26–316 GiB per
chromosome; the streaming DP (7b18563) with in-place DP matrices needs at most
2.0 GiB (chr2) with bitwise-identical results (see [Memory](#memory)). A 30,000-SNP block cap keeps the DP's blocks
in fourier_ls's size range at little cost on 19 chromosomes, but forces costly
cuts through long-range LD on chr11, chr6 and chr12
([Max block size](#max-block-size)). A 5 Mb bp cap instead is far worse
(median 28× the SNP cap's cost, worse than fourier_ls on chr9 and chr10),
because block width counts the centromere gaps
([bp cap](#bp-cap-instead-of-a-snp-cap)).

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
  for about 4× the cost genome-wide (3–7× per chromosome), but blocks still
  reach 81k SNPs (3× the largest fourier_ls block). Adding a 30,000-SNP
  maximum brings the CV to 0.53 for a median 15% more; see
  [Max block size](#max-block-size) for the three chromosomes where it costs
  far more.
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
| DP, whole-chromosome load (before 7b18563) | 26 GiB (chr21) – 316 GiB (chr11) |
| DP, streaming (7b18563) | 0.45 GB (chr21) – 3.2 GiB (chr2) |
| DP, streaming + in-place matrices | 0.45 GB (chr21) – 2.0 GiB (chr2; 1.4 GiB with the 30,000-SNP cap) |

The old peak, about 150–215 bytes per covariance pair, came from
`load_chromosome_covariance`: it kept the raw per-partition arrays alongside
the de-duplicated chromosome arrays, and `optimal_partitions` made further
full-length copies before reducing everything to the n_meta × n_meta weight
matrix W, the only thing the DP needs.

`optimal_partitions_from_files` now streams W from the partitions in the same
two passes as `metric_from_files` (index, then each partition's owned pairs
as r², added into W chunk by chunk). The pipeline uses it unless the
covariance is already loaded. Rows are sorted by `(lo, hi)` and owned ranges
are disjoint and ascending, so pairs are accumulated in the same order as
before and the results are bitwise identical: on chr11 and chr21, at min_size
1 and 5000, every point of the cost curve and the cut positions at
fourier_ls's K match the whole-chromosome run (job 4157993). One arm of
`find-minima --subset dp` now takes 28 s on chr21 and 265 s on chr11, against
38 + 17 s and 558 + 207 s for load plus DP before. Reusing the pipeline's
covariance cache for fourier_ls metrics (step 2 of the original plan) no longer
matters for memory.

After streaming, the peak was the DP's own dense matrices: W, its suffix sums L
and the block costs E, about 2.5 n_meta² float64 at once (chr2: n_meta 12,985,
1.26 GiB each). They now share W's buffer: L overwrites W's upper triangle and
E is stored transposed in the lower triangle. On chr2 (job 4172013) peak RSS
fell from 3.2 to 2.0 GiB, 1.4 GiB with the 30,000-SNP cap, and the recurrence
got faster (97 → 44 s; 102 → 3.8 s capped), with output identical to the
previous code on chr2 and chr21 under all three arms. What is left is one
n_meta² matrix plus the ~0.45 GiB process baseline. Packing W's triangles
would halve the matrix again, worth it only if n_meta grows (denser panels or
narrower candidate filters). The fourier_ls `ldetect run` (up to 40 GB on
chr11) now uses more memory than the DP.

## Max block size

Two more arms at fourier_ls's K on all 22 chromosomes (job 4158015, through
the streaming DP): `max30000` (at most 30,000 SNPs per block, about 1.2× the
largest fourier_ls block) and `min5000_max30000` (5,000–30,000).

| | fourier_ls | unconstrained | min5000 | max30000 | min5000 + max30000 |
|---|---:|---:|---:|---:|---:|
| Cost / fourier_ls, median per chromosome | 1 | 1.2e-5 | 4.0e-5 | 5.5e-5 | 8.3e-5 |
| Highest ratio | 1 | 0.022 | 0.076 | 0.046 (chr11) | 0.086 (chr21) |
| Block size, SNPs | 57–24,748 | 18–155,722 | 5,000–81,381 | 18–29,990 | 5,000–29,990 |
| Block-size CV, median per chromosome | 0.34 | 1.28 | 0.62 | 0.88 | 0.53 |
| Boundaries within 100 kb of fourier_ls | — | 21% | 25% | 23% | 25% |
| Max crossing r² | 0.999 | ≤ 0.012 | ≤ 0.096 | 0.958 | 0.958 |

- **Cheap on most chromosomes.** Adding the cap to the 5,000-SNP minimum
  costs a median 15% more per chromosome; on 19 chromosomes the capped cost
  stays between 0.03 and 5.8. With both limits the block-size spread
  (CV 0.53) is close to fourier_ls's (0.34).
- **Costly where the DP had kept long-range LD whole.** Uncapped, the DP put
  chr11 44.8–60.5 Mb (across the centromere), chr6 25.0–36.8 Mb (the MHC)
  and chr6 52.0–71.6 Mb (the centromere) in single blocks. The cap forces
  cuts inside them:
  - chr11: 17,659 (vs 1.41 with min5000 alone), 94% from one cut at
    49.5 Mb crossed by 902 pairs with r² > 0.5. fourier_ls also has a
    costly cut nearby (49.9 Mb).
  - chr6: 71, from cuts at 29.6 Mb (MHC) and 57.4 Mb.
  - chr12: 58, 99% from one cut at 39.6 Mb, near the centromere.

  The DP is exactly optimal over the candidates, so no placement of cuts
  under a 30,000-SNP cap does better there. Even so, the capped DP's worst
  chromosome is 0.046 of fourier_ls's cost.
- **Checks:** every block respects its arm's limits; each per-boundary
  decomposition sums back to its cost; block counts match the earlier run;
  the rebuilt pipeline reproduced all 22 per-chromosome BEDs byte for byte.

### bp cap instead of a SNP cap

Three arms with `--dp-max-size-bp 5000000` and no SNP cap, on all 22
chromosomes (job 4164911): `maxbp5M` alone, `min5000_maxbp5M` (plus the
5,000-SNP minimum) and `minbp750k_maxbp5M` (plus a 0.75 Mb minimum, half
fourier_ls's 1.5 Mb median block). 5 Mb is above every 3 Mb hg19 centromere
gap and 1.4× fourier_ls's largest block that spans no gap (3.66 Mb).

A block's bp width runs from its first to its last SNP, so it includes any
SNP-free gap inside it. On chr1, chr9 and chr16 a single candidate interval
(heterochromatin) is wider than 5 Mb (21.1, 18.4, 11.2 Mb), which makes any
5 Mb cap infeasible; there the cap was raised to that width.

| | 30,000-SNP cap | 5 Mb | 0.75–5 Mb | min5000 + 5 Mb |
|---|---:|---:|---:|---:|
| Cost / fourier_ls, median per chromosome | 5.5e-5 | 0.026 | 0.029 | 0.0065 (18 chr) |
| Worst chromosome | 0.046 (chr11) | 2.19 (chr10) | 2.19 | 2.19 |
| Cost / 30,000-SNP cap, median per chromosome | 1 | 28× | 29× | 23× |
| Block size, SNPs | 18–29,990 | 18–101,220 | 66–50,530 | 5,000–42,555 |
| Block-size CV, median per chromosome | 0.88 | 0.92 | 0.53 | 0.52 |

- **The cap forces cuts at centromere edges.** A block holding a 3 Mb gap
  may extend only ~2 Mb beyond it in total, so cuts land in the
  pericentromeric long-range LD. On 16 chromosomes 98–100% of the capped cost
  is one to three such cuts: chr11 50.5 Mb (122,000; 2,206 pairs with
  r² > 0.5), chr9 47.2 Mb (62,900, so chr9 equals fourier_ls), chr8 43.0 Mb
  (15,900), chr10 38.4 Mb (8,245, 2.2× fourier_ls), chr16 35.3 Mb (4,171),
  chr1 121.5 Mb (3,722), chr7 57.6 Mb (2,639).
- **Cheap only where the gap does not matter:** the acrocentric chr13, 14,
  15, 21 and 22 (gap at the chromosome end) and chr17, all 0.04–1.2, close to
  the SNP cap.
- **It does not bound SNP-dense blocks:** up to 101,220 SNPs (chr1).
- **min5000 + 5 Mb has no solution on chr1, 9, 16 and 21**: a block holding a
  sparse arm end or a heterochromatin gap cannot reach 5,000 SNPs within the
  cap.
- **Checks:** all size limits respected, decompositions sum to the costs,
  block counts match the earlier runs, all 22 BEDs byte-identical to 4158015.

So `--dp-max-size-bp` as implemented penalizes exactly the regions a cap
should leave alone. A bp cap would only work if width skipped SNP-free gaps
(e.g. summed inter-SNP spacing ignoring gaps above a threshold), a code
change not made here.

## Next steps

1. Decide how to handle the 30,000-SNP cap around long-range LD: let blocks
   exceed it only in known long-range-LD regions (centromeres, MHC), or keep
   it and report the few costly boundaries (chr11, chr6, chr12). A bp cap
   is ruled out unless its width ignores gaps.
2. Then the `dp-ld-splitter` PR.
