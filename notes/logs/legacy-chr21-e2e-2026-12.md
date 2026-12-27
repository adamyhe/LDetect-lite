# True End-to-End EUR chr21 Benchmark: Original LDetect vs LDetect-lite v0.6.0

## 1. Environment & Provenance

- **Date (UTC):** 2026-12-26T06:37:13.861152+00:00
- **Host:** `cbsubscb17.biohpc.cornell.edu` — AMD EPYC 7702 64-Core Processor (128 logical CPUs, 1002.91 GiB RAM)
- **Platform:** Linux-5.14.0-741.35.1.el9_9.x86_64-x86_64-with-glibc2.34
- **Python:** 3.13.5
- **Commit:** `7e4b0d61728945c82d5af0ef60cc2f9005323f6f` (`v0.6.0-2-g7e4b0d6`)
- **Tools:** `bcftools 1.20`, `tabix (htslib) 1.20`
- **Input panel:** 1000G Phase 1 EUR chr21 (`334.3 MB` `.vcf.gz`, `12.3 MB` GT-only `.bcf`; 103 partitions, 379 individuals)

## 2. Original LDetect True End-to-End (Steps 1–5)

- **Step 1 (partition):** `9.36 s` (103 partitions)
- **Step 2 (`P00_01_calc_covariance.py`, 103 partitions):**
  - Total rows written: `281,959,534` across `7.956 GB` gzipped text
  - Measured parallel wall time (64 workers): `2945.7 s` (`0.82 h`)
  - Exact sum of per-partition wall times (1-core): `87494.3 s` (`24.30 h`)
  - Exact sum of per-partition CPU times (`user+sys`): `86814.0 s` (`24.11 h`)
  - Isolated 1-core turbo calibration ratio (3 partitions): `1.2221`
  - LPT makespan (4 workers): `21967.1 s` (`6.10 h`); (8 workers): `10986.5 s` (`3.05 h`)
  - Peak single-partition RSS: `112.2 MiB`
- **Steps 3–5 (single-threaded on authentic legacy `.gz` files):**
  - Step 3 (`matrix-to-vector`): `1205.27 s`
  - Step 4 (`find-minima`, all 4 subsets): `8503.85 s`
  - Step 5 (`extract-bpoints`): `0.0054 s`
  - Downstream total: `9724.37 s` (`2.70 h`), Peak PSS `1282.8 MiB` (`1.25 GiB`)
  - Legacy BED: `24` blocks (`found_width=4539`, exact internal matches vs published: `21/23`)

### Original LDetect End-to-End Totals (Steps 1–5)

| Mode | Step 2 (s) | Steps 3–5 (s) | **Total End-to-End (s)** | **Total (h)** |
| --- | ---: | ---: | ---: | ---: |
| Serial (1 core) | 87494.3 | 9724.4 | **97228.1** | **27.01 h** |
| Step 2 parallelized (4 cores LPT) + 1c downstream | 21967.1 | 9724.4 | **31700.8** | **8.81 h** |
| Step 2 parallelized (8 cores LPT) + 1c downstream | 10986.5 | 9724.4 | **20720.3** | **5.76 h** |
| Measured cluster (64c Step 2) + 1c downstream | 2945.7 | 9724.4 | **12679.4** | **3.52 h** |

## 3. Same-Node LDetect-lite v0.6.0 End-to-End & Speedup

| Configuration | Subsets | Wall mean (s) | Peak PSS (GiB) | Cache (GB) | Exact BED | Speedup vs Legacy 1c | Speedup vs Legacy Equal-Core |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |
| `vcf_zstd_w1` | `fourier_ls` | 85.79 | 0.62 | 1.31 | PASS (24/24) | **1,133×** | **1,133×** |
| `vcf_zstd_w4` | `fourier_ls` | 27.91 | 1.29 | 1.31 | PASS (24/24) | **3,483×** | **1,136×** |
| `vcf_zstd_w8` | `fourier_ls` | 17.34 | 1.95 | 1.31 | PASS (24/24) | **5,607×** | **1,195×** |
| `bcf_zstd_w1` | `fourier_ls` | 47.11 | 0.62 | 1.31 | PASS (24/24) | **2,064×** | **2,064×** |
| `bcf_zstd_w2` | `fourier_ls` | 27.13 | 0.92 | 1.31 | PASS (24/24) | **3,584×** | **1,974×** |
| `bcf_zstd_w4` | `fourier_ls` | 16.91 | 1.27 | 1.31 | PASS (24/24) | **5,751×** | **1,875×** |
| `bcf_zstd_w8` | `fourier_ls` | 12.06 | 2.03 | 1.31 | PASS (24/24) | **8,059×** | **1,718×** |
| `bcf_zstd_w4_qc` | `fourier_ls` | 20.06 | 1.32 | 1.31 | PASS (24/24) | **4,846×** | **1,580×** |
| `bcf_lz4_w4` | `fourier_ls` | 16.75 | 1.29 | 1.37 | PASS (24/24) | **5,805×** | **1,893×** |
| `vcf_zstd_w1_all4` | all 4 | 90.79 | 0.66 | 1.31 | PASS (24/24) | **1,071×** | **1,071×** |
| `vcf_zstd_w4_all4` | all 4 | 28.77 | 1.31 | 1.31 | PASS (24/24) | **3,379×** | **1,102×** |
| `vcf_zstd_w8_all4` | all 4 | 18.72 | 2.03 | 1.31 | PASS (24/24) | **5,194×** | **1,107×** |
| `bcf_zstd_w1_all4` | all 4 | 51.59 | 0.66 | 1.31 | PASS (24/24) | **1,885×** | **1,885×** |
| `bcf_zstd_w4_all4` | all 4 | 18.77 | 1.29 | 1.31 | PASS (24/24) | **5,181×** | **1,689×** |
| `bcf_zstd_w8_all4` | all 4 | 13.27 | 2.02 | 1.31 | PASS (24/24) | **7,327×** | **1,561×** |


## 4. Slurm Allocation & One-Time BCF Conversion

- **Slurm Job ID:** `4222349` (`--partition=regular --exclusive --mem=128G --nodelist=cbsubscb17`)
- **CPU Summary (`lscpu`):**
```text
Architecture:                            x86_64
CPU(s):                                  128
Model name:                              AMD EPYC 7702 64-Core Processor
Thread(s) per core:                      2
Core(s) per socket:                      64
Socket(s):                               1
CPU(s) scaling MHz:                      61%
CPU max MHz:                             3353.5149
CPU min MHz:                             1500.0000
NUMA node(s):                            1
NUMA node0 CPU(s):                       0-127
```
- **One-time `.vcf.gz -> GT .bcf` + `.csi` conversion (`/usr/bin/time -p`):**
```text
[W::bcf_hdr_check_sanity] GL should be declared as Number=G
real 20.55
user 20.03
sys 0.32
```
