# DP splitter genome-wide comparison — log (2026-11-22 to 2026-12-02)

Raw log behind
[`notes/findings/dp-splitter-genome-comparison.md`](../findings/dp-splitter-genome-comparison.md).

- **Scripts** (out of tree, `/home2/ayh8/ldetect-bench/`):
  `dp_probe_chr21.{sh,py}`, `dp_cost_check.{sh,py}`, `dp_genome_compare.py`
  (`chrom` / `summarize` modes), `dp_genome_eur.sh` (pipeline + DP job;
  `CHROMS`, `DP_JOBS`, `SNAKEFILE_REF` env), `dp_metric_verify.{sh,py}`,
  `dp_stream_validate.sh` + `dp_stream_compare.py` (streaming DP vs
  4144262), `dp_maxsize_eur.sh` + `dp_maxsize_compare.py` (max-block-size
  arms through the streaming DP, decomposition from one streamed pass;
  bp arms via `--arm NAME:MIN:MAX:MAXBP:MINBP`), `dp_bpcap_eur.sh` (bp-cap
  arms, `ARMS` env),
  `dp_stream.patch` (the streaming change before it was committed as
  7b18563; sha256 prefix aec72e29de41).
- **Raw results**: `results-dp-probe-4144157/`, `results-dp-smoke-4144205/`,
  `results-dp-genome-4144223/`, `results-dp-verify-4144261/`,
  `results-dp-genome-4144262/`, `results-dp-stream-4157993/`,
  `results-dp-maxsize-4158015/`, `results-dp-bpcap-4164911/`, and the merged
  `results-dp-genome-combined/` (`SOURCES.txt` says which run each chromosome
  came from).
- **Refs**: 9af9fbb (`dp-ld-splitter` after the rebase onto v0.5.3 and the
  `--all-breakpoint-subsets` fix) for 4144205/4144223; c8116fc for
  4144261/4144262 (same library code, plus the runtime-benchmark download
  check), with `examples/ldetect_original/Snakefile` from
  `snakefile-download-check` 2a6b6d4 (PR #25). 4157993/4158015: 98e2899 +
  `dp_stream.patch` (identical to the library code in 7b18563). 4164911:
  ff616f6.
- **Nodes**: AMD EPYC 7763 (cbsubscb16) for the genome jobs, cbsubscb18 for
  the probe and verification. Shared nodes, so timings are indicative only.

## Jobs

| Job | What | Outcome |
|---|---|---|
| 4143040 | Build the toy chr2 integration fixture | ok; 13/13 integration tests pass |
| 4144157 | chr21 feasibility probe: n_meta per candidate width, `find-minima --subset fourier_ls --subset dp` | ok (table below) |
| 4144165 | chr21 scale check | DP on fourier_ls's cuts = metric.sum to 1.4e-15 |
| 4144205 | `dp_genome_compare.py chrom` smoke test, chr21 | ok |
| 4144222 | Genome job | failed at once: `--config workers=4` swallowed the snakemake targets (they must come before `--config`) |
| 4144223 | Genome job, all 22, `DP_JOBS=3` | chr21 VCF download corrupt (`bgzf_uncompress: invalid distance too far back`; `wget -q` exits 0) → motivated PR #25. chr2 and chr6 DP OOM-killed: 663 GB total with chr1/chr3 alongside, 640 GB allocated. 19 chromosomes done. 4 h 59 m |
| 4144261 | chr21 independent rescoring with `metric_from_files` + per-boundary decomposition | all three costs match to every printed digit |
| 4144262 | Rerun chr11, 6, 2, 14, 22, 21, `DP_JOBS=1`, with decomposition and crossing-r² diagnostics | ok, 2 h 50 m (pipeline 1 h 35 m, DP 1 h 14 m) |
| 4157993 | Streaming DP validation: rebuild chr11, `find-minima --subset dp` on chr11 and chr21 (saved cache), min_size 1 and 5000 | exact match to 4144262 (all curve points, cut positions at K); 1 h 42 m |
| 4158015 | Max-block-size arms `max30000`, `min5000_max30000`, all 22, streaming DP, `DP_JOBS=6`, 256 GB | ok, 5 h 44 m (pipeline 5 h 0 m, DP 41 m); chr7 VCF download failed `gzip -t` once (CRC error) and passed on retry |
| 4171406 | In-place DP matrices v1 (E in place, untransposed, unused entries filled with inf): old fe0d5fe vs new, chr21 (cache) and chr2 (rebuilt), min_size 1 / 5000 / max_size 30000 | output identical; chr2 peak 3.25 → 1.97 GiB, but chr2 wall 6:28-6:52 → 9:05-10:37; 4 h 05 m |
| 4171409 | v2: no inf fill, `_dp` loop bounded by first feasible row | output identical; chr2 uncapped/min5000 still 6:27 → 8:59, capped 6:23 → 4:55; 2 h 01 m |
| 4171610 | Per-phase timings, chr2 uncapped alternating new, old, new, old | slowdown entirely in the recurrence: 226-228 s vs 85-87 s; weight pass equal; 3 h 26 m |
| 4172013 | v3: E stored transposed in W's lower triangle; same three arms on chr21 and chr2, chr2 uncapped alternated | all output identical, reference curves match; recurrence 97 → 44 s; 4 h 47 m |
| 4164911 | bp-cap arms `maxbp5M`, `min5000_maxbp5M`, `minbp750k_maxbp5M`, all 22, streaming DP, `DP_JOBS=6` | ok, 4 h 48 m (pipeline 3 h 50 m, DP 55 m); chr15 VCF download failed `gzip -t` once (CRC error) and passed on retry |

The 4144223 working tree, including the 337 GB covariance cache, was on node
`/workdir` and removed at job end, which is why 4144262 rebuilt the caches.

## chr21 probe (4144157)

| Candidate width | n_meta | DP cost at K=24 |
|---:|---:|---:|
| 25 | 2,167 | 0.031 |
| 50 | 1,220 | 0.081 |
| 100 | 751 | 0.319 |
| 200 | 459 | 4.08 |
| 400 | 252 | 20.5 |

fourier_ls: 1.434. Peak RSS ~26 GB at every width (181.6M pairs): the
covariance load, not the dense matrices, sets memory.

## Per-chromosome (merged)

Costs at fourier_ls's K. `near` = DP boundaries within 100 kb of a
fourier_ls boundary.

| chr | K | fourier_ls | unconstrained | min5000 | near (unc / min) |
|---:|---:|---:|---:|---:|---:|
| 1 | 133 | 35,900 | 0.572 | 2.13 | 15 / 25 |
| 2 | 144 | 17,707 | 0.725 | 2.61 | 41 / 46 |
| 3 | 122 | 88,501 | 0.510 | 2.29 | 28 / 29 |
| 4 | 122 | 92,334 | 0.996 | 2.99 | 23 / 32 |
| 5 | 110 | 28,813 | 0.536 | 1.73 | 24 / 31 |
| 6 | 112 | 85,994 | 0.515 | 3.62 | 29 / 25 |
| 7 | 99 | 75,843 | 0.587 | 2.74 | 20 / 20 |
| 8 | 94 | 57,063 | 0.595 | 1.84 | 22 / 25 |
| 9 | 74 | 62,526 | 0.264 | 0.897 | 22 / 18 |
| 10 | 85 | 3,807 | 0.226 | 0.859 | 17 / 17 |
| 11 | 84 | 388,461 | 0.371 | 1.41 | 13 / 16 |
| 12 | 82 | 33,224 | 0.330 | 1.04 | 17 / 19 |
| 13 | 62 | 27,116 | 0.126 | 0.802 | 18 / 17 |
| 14 | 56 | 12.6 | 0.257 | 0.856 | 11 / 18 |
| 15 | 50 | 4,055 | 0.0916 | 0.404 | 7 / 15 |
| 16 | 54 | 2,260 | 0.192 | 0.699 | 5 / 10 |
| 17 | 47 | 11,046 | 0.147 | 0.370 | 10 / 11 |
| 18 | 48 | 6,577 | 0.122 | 0.347 | 9 / 13 |
| 19 | 39 | 17,766 | 0.201 | 0.674 | 8 / 9 |
| 20 | 38 | 22,176 | 0.0525 | 0.173 | 6 / 10 |
| 21 | 24 | 1.43 | 0.0315 | 0.110 | 6 / 5 |
| 22 | 24 | 503 | 0.0365 | 0.152 | 2 / 5 |

## Runtime and memory

`pairs` = deduplicated covariance pairs; `load` = `load_chromosome_covariance`;
arm times are one `optimal_partitions` call at max_k 500. fourier_ls run =
the whole `ldetect run` (Steps 1–5, `--workers 4`) from snakemake's benchmark
file.

| chr | pairs (M) | loci | n_cand | load s | unc s | min5000 s | DP peak GiB | fourier_ls run GB / s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,422 | 1,325,744 | 12,267 | 807 | 361 | 371 | 203 | 4.1 / 326 |
| 2 | 1,737 | 1,434,119 | 12,984 | 583 | 289 | 314 | 256 | 4.5 / 407 |
| 3 | 1,605 | 1,215,567 | 11,011 | 886 | 386 | 308 | 245 | 5.9 / 595 |
| 4 | 1,539 | 1,218,448 | 10,522 | 835 | 338 | 337 | 228 | 3.7 / 544 |
| 5 | 1,449 | 1,098,310 | 9,947 | 679 | 317 | 414 | 221 | 7.3 / 587 |
| 6 | 1,765 | 1,112,536 | 9,941 | 582 | 225 | 237 | 271 | 9.2 / 509 |
| 7 | 1,207 | 985,433 | 9,058 | 739 | 261 | 267 | 181 | 6.3 / 371 |
| 8 | 1,267 | 938,625 | 8,493 | 765 | 254 | 237 | 196 | 8.9 / 447 |
| 9 | 761 | 732,158 | 6,882 | 338 | 160 | 101 | 110 | 4.3 / 190 |
| 10 | 1,007 | 845,020 | 7,603 | 465 | 122 | 236 | 152 | 7.7 / 303 |
| 11 | 1,585 | 834,601 | 7,777 | 558 | 207 | 208 | 316 | 39.8 / 553 |
| 12 | 981 | 812,859 | 7,517 | 417 | 209 | 169 | 153 | 8.6 / 319 |
| 13 | 684 | 610,560 | 5,493 | 319 | 144 | 131 | 100 | 2.8 / 177 |
| 14 | 631 | 559,359 | 5,212 | 147 | 74 | 73 | 91 | 3.0 / 188 |
| 15 | 495 | 491,436 | 4,726 | 272 | 61 | 61 | 72 | 3.4 / 130 |
| 16 | 499 | 530,689 | 5,170 | 269 | 63 | 64 | 74 | 3.9 / 168 |
| 17 | 405 | 468,563 | 4,517 | 96 | 48 | 49 | 58 | 2.5 / 101 |
| 18 | 434 | 478,916 | 4,429 | 113 | 51 | 51 | 62 | 2.3 / 113 |
| 19 | 398 | 385,735 | 3,778 | 115 | 46 | 47 | 60 | 2.5 / 144 |
| 20 | 323 | 375,395 | 3,533 | 84 | 35 | 36 | 47 | 3.3 / 86 |
| 21 | 182 | 233,283 | 2,166 | 38 | 17 | 17 | 26 | 2.0 / 47 |
| 22 | 205 | 231,082 | 2,304 | 47 | 20 | 20 | 30 | 3.2 / 62 |

chr2/6/11/14/21/22 rows are from 4144262, the rest from 4144223. The 4144223
chr11/14/22 costs and cut positions were identical, so only peak RSS and
timings differ slightly between runs.

## Decomposition (4144262)

| chr | fourier_ls cost | top-5 share | crossing pairs r² > 0.5 | max crossing r² | DP max crossing r² (unc / min5000) |
|---:|---:|---:|---:|---:|---:|
| 11 | 388,461 | 1.00 | 55,184 | 0.9989 | 0.0092 / 0.056 |
| 6 | 85,994 | 0.72 | 17,396 | 0.9982 | 0.0085 / 0.096 |
| 2 | 17,707 | 0.72 | 6,413 | 0.9976 | 0.0117 / 0.031 |
| 22 | 503 | 1.00 | 24 | 0.94 | 0.0031 / 0.016 |
| 14 | 12.6 | 0.62 | 0 | 0.33 | 0.0076 / 0.041 |
| 21 | 1.43 | 0.83 | 0 | 0.18 | 0.0029 / 0.011 |

Costliest fourier_ls boundaries: chr11 54,695,473 (149k), 55,088,015 (118k),
49,867,055 (107k); chr6 61,880,512 (27.9k), 28,917,608 (13.3k), 29,737,971
(7.9k); chr2 128,034,347 (4.2k), 125,840,921 (3.9k); chr22 40,545,797 (499 of
503). No covariance pair on any of the six has r² > 1 (max 0.9993).

The `worst_boundary_top_pairs` r² values in the 4144262 JSONs are wrong
(`_top_pairs` read `w[q]` instead of `w[idx[q]]`); the pair positions are
right. Fixed in `dp_genome_compare.py` afterwards and checked against brute
force. The per-boundary maxima and counts above come from `_decompose`, which
was correct.

## Harness notes

- `dp_genome_compare.py summarize` first printed ratios with `.3f`, so every
  ratio showed as 0.000; now `.3g` plus per-chromosome median and max.
- In snakemake targets, the breakpoint JSON is not a declared output of
  `run_ldetect`; per-chromosome runs target `results/EUR/{c}/{c}-ld-blocks.bed`.

## Streaming DP validation (4157993)

`find-minima --subset dp` (streaming) vs 4144262's whole-chromosome
`optimal_partitions`, `/usr/bin/time -v`:

| chr | arm | curve points | mismatches | cut positions at K | peak RSS | wall |
|---:|---|---:|---:|---|---:|---:|
| 21 | unconstrained | 500 | 0 | identical (K=24) | 446 MB | 28 s |
| 21 | min5000 | 45 | 0 | identical | 452 MB | 27 s |
| 11 | unconstrained | 500 | 0 | identical (K=84) | 1,542 MB | 265 s |
| 11 | min5000 | 164 | 0 | identical | 1,535 MB | 266 s |

Max |cost difference| 0 everywhere. No run logged a second weight pass (the
index loci were the exact row loci).

## Max block size (4158015)

Costs at fourier_ls's K; `near` = boundaries within 100 kb of fourier_ls's.
Unconstrained/min5000 columns from `results-dp-genome-combined/`.

| chr | K | fourier_ls | unconstrained | min5000 | max30000 | min5000_max30000 | near (max / min+max) | DP peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 133 | 35,900 | 0.572 | 2.13 | 0.919 | 2.18 | 20 / 24 | 2.90 |
| 2 | 144 | 17,707 | 0.725 | 2.61 | 1.01 | 2.62 | 42 / 45 | 3.19 |
| 3 | 122 | 88,501 | 0.510 | 2.29 | 3.40 | 4.61 | 31 / 30 | 2.46 |
| 4 | 122 | 92,334 | 0.996 | 2.99 | 1.60 | 3.05 | 26 / 33 | 2.30 |
| 5 | 110 | 28,813 | 0.536 | 1.73 | 1.65 | 2.59 | 25 / 31 | 2.12 |
| 6 | 112 | 85,994 | 0.515 | 3.62 | 71.4 | 73.2 | 31 / 26 | 2.11 |
| 7 | 99 | 75,843 | 0.587 | 2.74 | 4.02 | 5.81 | 20 / 20 | 1.82 |
| 8 | 94 | 57,063 | 0.595 | 1.84 | 1.83 | 2.79 | 23 / 26 | 1.65 |
| 9 | 74 | 62,526 | 0.264 | 0.897 | 0.370 | 0.897 | 21 / 18 | 1.20 |
| 10 | 85 | 3,807 | 0.226 | 0.859 | 0.434 | 0.986 | 18 / 18 | 1.45 |
| 11 | 84 | 388,461 | 0.371 | 1.41 | 17,659 | 17,660 | 15 / 16 | 1.52 |
| 12 | 82 | 33,224 | 0.330 | 1.04 | 57.5 | 58.1 | 18 / 23 | 1.40 |
| 13 | 62 | 27,116 | 0.126 | 0.802 | 0.821 | 1.28 | 20 / 17 | 0.95 |
| 14 | 56 | 12.6 | 0.257 | 0.856 | 0.331 | 0.856 | 13 / 18 | 0.90 |
| 15 | 50 | 4,055 | 0.0916 | 0.404 | 0.348 | 0.585 | 8 / 14 | 0.80 |
| 16 | 54 | 2,260 | 0.192 | 0.699 | 0.219 | 0.699 | 6 / 10 | 0.90 |
| 17 | 47 | 11,046 | 0.147 | 0.370 | 0.240 | 0.425 | 12 / 12 | 0.76 |
| 18 | 48 | 6,577 | 0.122 | 0.347 | 0.164 | 0.351 | 10 / 11 | 0.71 |
| 19 | 39 | 17,766 | 0.201 | 0.674 | 0.587 | 0.912 | 10 / 10 | 0.67 |
| 20 | 38 | 22,176 | 0.0525 | 0.173 | 0.0835 | 0.173 | 6 / 9 | 0.62 |
| 21 | 24 | 1.43 | 0.0315 | 0.110 | 0.0336 | 0.124 | 6 / 4 | 0.47 |
| 22 | 24 | 503 | 0.0365 | 0.152 | 0.0396 | 0.152 | 2 / 5 | 0.51 |

DP wall time per arm 34–570 s (6 chromosomes at once, shared node). Costliest
capped boundaries (max30000): chr11 49,508,044 (16,670; 902 pairs r² > 0.5;
max 0.958) and 56,471,270 (991); chr6 29,603,632 (40.3) and 57,368,615
(27.5); chr12 39,626,790 (56.8). The uncapped DP's blocks there: chr11
44,786,948–60,535,939; chr6 24,951,300–36,765,899 and 52,050,019–71,609,229.

All `dp_maxsize_compare.py summarize` checks passed (size limits respected,
decompositions sum to the costs to < 1e-9, K matches the reference run). All
22 per-chromosome BEDs are byte-identical to 4144223/4144262; the
published-block comparison gives the recorded chr8–12 recalls.

## bp cap (4164911)

Arms with `max_size_bp` 5 Mb and no SNP cap. `widest` = widest candidate
interval (bp); where it exceeds 5 Mb the cap was raised to it (chr1, 9, 16).
Costs at fourier_ls's K; max30000 from 4158015.

| chr | fourier_ls | max30000 | widest Mb (start) | maxbp5M | min5000_maxbp5M | minbp750k_maxbp5M | costliest maxbp5M cut (Mb: cost, pairs r² > 0.5) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 35,900 | 0.919 | 21.11 (121.47) | 4,000 | no solution | 4,001 | 121.47: 3,722, 731 |
| 2 | 17,707 | 1.01 | 3.08 (92.27) | 494 | 1,572 | 495 | 95.69: 458, 0 |
| 3 | 88,501 | 3.40 | 3.02 (90.49) | 101 | 102 | 102 | 46.91: 50.0, 0 |
| 4 | 92,334 | 1.60 | 3.05 (49.62) | 205 | 206 | 206 | 53.13: 140, 0 |
| 5 | 28,813 | 1.65 | 3.04 (46.40) | 878 | 879 | 879 | 45.29: 877, 2 |
| 6 | 85,994 | 71.4 | 3.11 (58.77) | 186 | 189 | 188 | 62.69: 125, 12 |
| 7 | 75,843 | 4.02 | 3.02 (58.04) | 2,669 | 2,671 | 2,670 | 57.60: 2,639, 59 |
| 8 | 57,063 | 1.83 | 3.08 (43.78) | 21,150 | 21,170 | 21,150 | 43.00: 15,940, 360 |
| 9 | 62,526 | 0.370 | 18.39 (47.21) | 63,260 | no solution | 63,260 | 47.21: 62,910, 1,361 |
| 10 | 3,807 | 0.434 | 3.36 (39.04) | 8,345 | 8,346 | 8,346 | 38.37: 8,245, 0 |
| 11 | 388,461 | 17,659 | 3.14 (51.57) | 128,900 | 128,900 | 128,900 | 50.51: 122,100, 2,206 |
| 12 | 33,224 | 57.5 | 3.03 (34.83) | 1,582 | 1,582 | 1,582 | 34.45: 894, 1 |
| 13 | 27,116 | 0.821 | 0.17 (112.35) | 0.697 | 1.19 | 1.15 | 85.61: 0.27, 0 |
| 14 | 12.6 | 0.331 | 0.15 (19.91) | 0.296 | 0.857 | 0.723 | 106.71: 0.03, 0 |
| 15 | 4,055 | 0.348 | 0.54 (21.40) | 0.361 | 0.585 | 0.540 | 75.94: 0.22, 0 |
| 16 | 2,260 | 0.219 | 11.21 (35.26) | 4,274 | no solution | 4,274 | 35.26: 4,171, 936 |
| 17 | 11,046 | 0.240 | 3.05 (22.24) | 0.403 | 0.530 | 0.511 | 26.28: 0.10, 0 |
| 18 | 6,577 | 0.164 | 3.18 (15.36) | 2.38 | 2.55 | 2.56 | 15.21: 2.22, 0 |
| 19 | 17,766 | 0.587 | 3.15 (24.59) | 10.2 | 10.6 | 10.6 | 28.45: 9.34, 0 |
| 20 | 22,176 | 0.0835 | 3.19 (26.31) | 238 | 238 | 238 | 26.04: 238, 0 |
| 21 | 1.43 | 0.0336 | 3.21 (11.18) | 0.0457 | no solution | 0.107 | 15.86: 0.018, 0 |
| 22 | 503 | 0.0396 | 0.18 (20.51) | 0.0365 | 0.153 | 0.134 | 27.18: 0.005, 0 |

DP peak RSS 0.47–3.22 GiB; wall time per arm 32–486 s (6 chromosomes at
once, shared node). All 22 per-chromosome BEDs byte-identical to 4158015.

## In-place DP matrices (4171406, 4171409, 4171610, 4172013)

Old = fe0d5fe (4171610 and 4172013: plus only the per-phase `log_debug`
timing lines, `ldetect-bench/dpbench/dp_split_old_timed.py`); new = fe0d5fe +
`ldetect-bench/dp_inplace.patch`. All on cbsubscb16, `find-minima --subset dp
--workers 4`, chr2 rebuilt in each job (the cache is on node `/workdir`),
chr21 from `ldetect-bench/eur-chr21-cache`. Scripts:
`ldetect-bench/dp_inplace_validate.sh` (4171406, 4171409),
`ldetect-bench/dp_inplace_timing.sh` (4171610, 4172013).

Final version (4172013), chr2, n_meta 12,985; weight pass 292-355 s in every
run:

| arm | version | wall | peak RSS | suffix + costs | recurrence |
|---|---|---:|---:|---:|---:|
| min_size 1 | new (×2) | 5:43, 5:50 | 1.97, 2.00 GiB | 1.3 s | 43.9 s |
| min_size 1 | old (×2) | 6:39, 6:40 | 3.21, 3.26 GiB | 1.6 s | 96.8-97.1 s |
| min_size 5000 | new | 6:49 | 1.94 GiB | 1.5 s | 46.0 s |
| min_size 5000 | old | 7:22 | 3.19 GiB | 1.7 s | 102.8 s |
| max_size 30000 | new | 5:28 | 1.39 GiB | 0.4 s | 3.8 s |
| max_size 30000 | old | 6:48 | 3.22 GiB | 1.2 s | 102.1 s |

chr21 (n_meta 2,167): 30-32 s and 0.43-0.47 GiB for both, recurrence 0.3-1.0 s
new vs 1.4-1.9 s old. The first new run on a node takes ~30 s longer (numba
compiles the changed functions into its cache).

Old vs new `dp` output identical on all six chromosome/arm pairs (chr2
uncapped: all four runs); min_size 1 and 5000 match
`results-dp-genome-combined` at every curve point and at fourier_ls's K.

Why the earlier versions were slow. v1 wrote E in place without transposing
and filled the unused entries with inf, one column at a time; v2 dropped the
fill. Both kept the old recurrence, which reads `E[i + 1, j]` down a column.
In 4171610 that took 226-228 s on the reused buffer against 85-87 s on the
old freshly allocated E, though a synthetic chr2-sized W showed 83 vs 86 s
(`ldetect-bench/dpbench/bench.py`). The cause on the real buffer was not
pinned down; likely page placement after the sparse `np.add.at` weight pass
(TLB misses with one row per read). Storing E transposed makes the reads
contiguous and the recurrence 2.2× faster than the old code.

