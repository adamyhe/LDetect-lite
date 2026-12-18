# ldetect_original reproduction — findings

**Findings summary (last updated 2026-12-18, v0.6.0).** Distilled for human review — e.g. writing up the paper. Full investigation detail, diagnostic scripts, and dated process notes: `notes/logs/ldetect-original-main-pipeline-audit.md` and `notes/logs/v0.6.0-replication-2026-12.md`.

## Status: full genome-wide v0.6.0 reverification complete (2026-12-18); pre-existing EUR chr8–12 / AFR chr22 residuals unchanged

Full genome-wide reverification across all 66 runs (EUR, AFR, ASN × chr1–22, `filter_window=symmetric`, `ld_kernel=bitpacked`, v2 owned-only HDF5 CSR `zstd` level 1, `workers=4`) ran on BioHPC Slurm (`cbsubscb16`, EPYC 7763, job `4219893`, commit `d9a7ed1`; raw per-chromosome tables in `notes/logs/v0.6.0-replication-2026-12.md`). Every published-BED concordance metric matches the 2026-07-03 baseline to 4 decimal places, and all 22 EUR chromosomes are byte-identical in `*-ld-blocks.bed`, `found_width`, and `fourier`/`fourier_ls` loci to saved v0.5.3 outputs:

| Population | Blocks (`ours`/`ref`, `Δ`) | Exact chroms | Mean recall | Mean precision | Mean Jaccard | Mean bp-Jaccard | Mean block size | Median LD `across/within` (±500 kb) | Sum wall (`workers=4`) / CPU | Peak RSS | HDF5 v2 cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ASN** | 1,445 / 1,445 (`0`) | **22/22** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 1,935.0 kb | `4.77e-05` | 31.6 m / 1.34 h | 1,141.6 MiB (`chr2`) | 77.15 GB |
| **AFR** | 2,584 / 2,581 (`+3`) | **16/22** (+4 1-bp-shift `0.0 kb` med) | **0.9894** | **0.9908** | **0.9829** | **0.9992** | 1,082.1 kb | `5.53e-05` | 87.7 m / 3.18 h | 1,139.8 MiB (`chr2`) | 198.10 GB |
| **EUR** | 1,703 / 1,703 (`0`) | **17/22** (chr8–12 residual) | **0.8576** | **0.8576** | **0.8253** | **1.0000** | 1,641.8 kb | `7.02e-05` | 73.4 m / 2.50 h | 1,165.7 MiB (`chr2`) | 148.84 GB |
| **Total (66)** | **5,732 / 5,729** (`+3`) | **55/66** | — | — | — | — | — | — | **192.7 m / 7.02 h** | **1,165.7 MiB** | **424.08 GB** (−51.6% vs v1 876.43 GB) |

- End-to-end Snakemake `rule all` (including downloads, GT-only BCF filtering, 66 `ldetect run` jobs with `--generate-ld-neighborhood-plot`, and all comparison plots) finished in **60.03 min** on 36 cores (`cbsubscb16`, 9 concurrent 4-worker jobs).
- On the 12-run Step A sentinel A/B (`chr 6, 19, 21, 22` × `EUR, AFR, ASN` on `cbsubscb17`, `workers=4`), v0.6.0 ran **4.13× faster wall** (`2,965.8 s → 718.9 s`), **4.49× less CPU** (`9,096.1 s → 2,027.2 s`), and cut peak RSS by **−77.7%** (`4,059 → 907 MiB` on `EUR chr6`), with 12/12 byte-identical BEDs.
- All 66 `ldetect_original` vectors also passed the `oaconvolve` vs direct `_convolve1d_reflect` audit with **0 / 66** mismatches.

### Historical regression (2026-07-13 to 2026-07-28, fixed)

The 2026-07-03 baseline (ASN exact genome-wide; AFR exact except chr22; EUR exact except chr8-12) was temporarily regressed by two commits, both fixed before v0.6.0:

- `2fa1705` ("Make bitpacked covariance default and add benchmark figures") hoisted `1/n_total` and `(4·ne)/(2·n_ind)` as loop-invariant constants in the shrinkage kernel, replacing per-pair division and the original multiply-multiply-divide exponent order with multiply-by-reciprocal and divide-then-multiply — algebraically equivalent, not bit-identical, causing 1-3 ULP noise on ~40-65% of covariance pairs. Fixed in `a943e28` (reverted to the original per-pair expression order; see `tests/test_shrinkage.py::test_shrink_ld_values_matches_naive_per_pair_formula_bit_exactly`).
- `793928e` ("MacDonald2022 reproduction diagnostics and parity fixes") changed `apply_filter`'s default window from the always-implicit `np.hanning` to `scipy-periodic` (`scipy.signal.get_window(..., fftbins=True)`), needed for MacDonald2022's reproduction. `examples/ldetect_original`'s Snakefile silently inherited this new default instead of pinning its own, which broke `ldetect_original` reproduction specifically — see "The `symmetric`-vs-`scipy-periodic` regression" below for why. Fixed by pinning `filter_window=symmetric` as `ldetect_original`'s own Snakefile default (and later flipping the CLI default back to `symmetric`).

## The `symmetric`-vs-`scipy-periodic` regression: full root cause

`examples/ldetect_original/scripts/legacy_ldetect/ldetect/baselib/filters.py::apply_filter` calls `scipy.signal.get_window('hanning', 2*width+1)` — always an odd length. This file is an untouched copy of the original `nygcresearch/ldetect` Bitbucket repo (verified byte-identical to that repo's final commit, `a3060d0`, 2015-09-18; `filters.py` itself was never modified after the repo's first commit, `e221cc93`, 2015-03-24 — the whole repo's lifetime is 2015-03-24 to 2015-09-18).

Modern scipy (checked directly: 1.17.1) computes a genuinely asymmetric periodic window for `'hanning'`/`'hann'` at odd lengths — reversing the array changes 8338/8339 elements, max diff 3.8e-4. But **scipy 0.16.0** (July 2015, the latest release available throughout the entire window the original repo was developed) has a confirmed implementation defect in `hann(M, sym)`:

```python
odd = M % 2
if not sym and not odd:      # <-- only adjusts for EVEN M
    M = M + 1
n = np.arange(0, M)
w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / (M - 1))
if not sym and not odd:
    w = w[:-1]
return w
```

For odd `M`, `not sym and not odd` is always `False`, so the periodic-length adjustment never fires — `sym=True` and `sym=False` compute **bit-identical** output. Since `2*width+1` is always odd, `get_window('hanning', 2*width+1, fftbins=True)` on scipy 0.16.0 silently returned the *symmetric* window despite requesting periodic. This was fixed in scipy 1.1.0 (2018), which rewrote the periodic-window construction to unconditionally extend-then-truncate regardless of parity (`_extend`/`_truncate` in `scipy/signal/windows/_windows.py`).

Consequence: Berisa & Pickrell's actual 2015 analysis, run on contemporary scipy, computed the *symmetric* Hann window despite the code asking for periodic — a real, undetectable-at-the-time library defect, not an intentional choice. Running the same archived code today with modern (post-1.1.0, bug-fixed) scipy produces a genuinely different, correctly-periodic window, which no longer matches what actually generated the published blocks. `ldetect-lite`'s `symmetric` mode (`np.hanning`) is therefore not a deprecated legacy fallback — it's the historically-accurate reproduction of scipy 0.16.0's actual (buggy) output. `scipy-periodic` remains correct for reproductions run against modern-scipy-era published output (MacDonald2022): there is no contradiction, both modes are "correct" for the actual scipy behavior of their respective eras.

Verification chain (all checked directly, not inferred): `sig.get_window('hanning', N)` maps to periodic `hann` since at least scipy 0.12.0 (2013) — ruling out a naming/alias explanation; `scipy.ndimage.convolve1d`'s `mode='reflect'` default and true-kernel-reversal semantics have also been stable since 2013 — ruling out a boundary-handling explanation; `apply_filter`/`baselib.filters` is the only filtering implementation ever called by the legacy pipeline scripts (`P02_minima_pipeline.py`, `E05_find_minima.py`) — ruling out an alternate-implementation explanation.

## The Berisa & Pickrell supplement's own Hann formula is symmetric, not periodic (2026-08-05)

Read directly from the paper's supplementary methods document ("Approximately independent linkage disequilibrium blocks in human populations - Supplement", Berisa & Pickrell), Section 4 gives the window function as:

```
w[n] = sin²(πn / (N-1)), 0 ≤ n ≤ N-1
```

The denominator is `N-1`. That is definitionally the **symmetric** Hann window (`numpy.hanning`): both endpoints (`n=0`, `n=N-1`) are exactly zero. The periodic/DFT-even form that `scipy.signal.get_window(..., fftbins=True)` computes is `sin²(πn/N)` — denominator `N`, right endpoint never reaches zero — a different formula, not a rounding variant of the same one.

This is a third, independent data point alongside the two established above:

1. The 2015 source code's literal library call requests periodic (`get_window`'s `fftbins=True` default, never overridden).
2. The actual 2015 output was symmetric, because of the scipy 0.16.0 defect (above).
3. The paper's own written formula is symmetric — independent of both the code and the scipy defect.

(2) and (3) agree with each other; (1) is the outlier, and it is the weakest evidence of the three: an unexamined library default is not the same as a deliberate mathematical statement the same authors wrote down in their own supplement. Combined with the fact that a symmetric window is also the conventional choice for a windowed-FIR/convolution filter *kernel* (the periodic/DFT-even form exists for windowing a signal before FFT spectral analysis, which is not what this Hann window is used for here — it's convolved directly as a smoothing kernel), this settles a question that was previously left open by the root-cause analysis above: `ldetect-lite`'s CLI default was `scipy-periodic`, on the reasoning that it "reflects what the original code intended... correct for new analyses." That reasoning rested only on (1), and is no longer well-supported once (2) and (3) are considered together.

**Consequence: the CLI default was flipped from `scipy-periodic` to `symmetric`** (`filters.py`, `pipeline.py`, `cmd_run.py`, `cmd_find_minima.py`, and all docs/examples referencing the default — see git history around this finding's date). `scipy-periodic` remains available and is still the necessary, non-default mode for reproducing modern-scipy-era published output — MacDonald et al. (2022) ran the original code after the scipy defect was fixed, so their published blocks genuinely need the periodic window (see `notes/findings/macdonald2022-reproduction.md`). This does not contradict the root-cause analysis above; it's an additional, independent line of evidence pointing the same direction as the empirical 2015 output.

## Status: parked, not actively being investigated (pre-existing, as of 2026-07-03)

`examples/ldetect_original` reproduces Berisa & Pickrell (2016)'s published LD blocks:

- **ASN**: exact match, all 22 autosomes.
- **AFR**: exact except chr22. (chr11 was previously tracked as divergent too — resolved, see below.)
- **EUR**: exact block *counts* and coverage on every chromosome, but chr8–chr12 (a contiguous run bracketed by exact chr7/chr13 matches) have shifted internal boundary *positions*.

EUR chr8-12 and AFR chr22 are accepted, documented residual divergences. Every concrete, checkable hypothesis for them has been ruled out short of the original authors' own internal processing logs.

## Ruled out

- **VCF release-version provenance** — ruled out twice: once via position-set and phasing-sensitive LD comparisons across releases, and again by a full-pipeline rerun on v1/v2/old2011 and an undocumented `merged_umich` snapshot for every divergent chromosome — none reproduce a divergent chromosome exactly.
- **SNP-only vs. all-variant filtering** — ruled out.
- **Genetic map family** (OMNI vs. HapMap; HapMap Phase 2 Release 22 confirmed as the paper's actual source) — ruled out.
- **`Ne` assignment** — `ldetect-lite` intentionally uses population-specific `Ne` where legacy hardcodes `11418`; a real difference, but ASN (equally affected) still reproduces exactly, so not explanatory.
- **Duplicate-VCF-position / cross-partition-overlap handling** — proven mathematically and empirically equivalent to legacy (regression tests in `tests/test_duplicate_overlap_integration.py` and value-level tests in `test_shrinkage.py`/`test_covariance_io.py`/`test_metric.py`).
- **Sample/panel provenance** — EUR sample list proven byte-identical (379/379) to the panel distributed with the original ldetect toy example.
- **Reference BED file structural integrity** — audited for gaps, overlaps, and duplicate rows across all genome-wide and per-chromosome Bitbucket files; only the AFR chr11 issue below was found.
- **Multiallelic ALT-allele-trimming order** — theoretically plausible but no positive evidence; deprioritized, not disproven.
- **v1/old2011 sample-panel vintage** — ruled out. Neither release ever had its own panel file; 1000G's own documentation for both directs users to the same v3 panel `config.yaml` already uses. v2's distinct panel diffs byte-identical to v3 (1092/1092 samples).

## Resolved: AFR chr11 was never a real divergence

The published reference BED has two corrupted rows at exactly the boundary `ldetect-lite` was flagged for "emitting an extra boundary" at (`chr11 108823642 None` / `chr11 None 111048570`). `ldetect-lite`'s own output (`108823642 -> 109897792 -> 111048570`) is precisely the breakpoint the reference lost to corruption. This is a data bug in the published reference itself, present in the earliest available published source. Treat AFR chr11 as solved.

## The flat-region mechanism

Divergent boundaries consistently fall in flat, low-amplitude, featureless stretches of the smoothed diagonal-sum signal, where many nearby candidate positions are nearly tied — visualized in `examples/ldetect_original/plots/` (EUR chr10, AFR chr22).

This is a real *mechanism*, not proof of unresolvable ambiguity: `--high-precision` (the legacy-equivalent Decimal/dict local-search path) produces byte-identical breakpoints to the default float64/array path on EUR chr10, even in the flat regions causing its divergence — and running the actual legacy downstream scripts on `ldetect-lite`-generated covariance for EUR chr7-13 also fails to reproduce the published chr8-12 reference, while agreeing closely with `ldetect-lite`'s own output. Two numerically distinct implementations agree with each other and disagree with the reference — pointing to the upstream covariance/vector signal itself being subtly different from whatever the original authors computed, not to inherent algorithmic ambiguity. The flat-region correlation explains *why* divergence localizes to specific boundaries (small upstream differences only flip the outcome where the signal is already near-tied), not that it's unfixable in principle.

Caveat: this precision/legacy-downstream check only covers EUR chr8-13, not AFR chr22.

## If this is picked up again

Not currently planned, but in priority order:

- *(Done 2026-12-18 in v0.6.0)* Full genome-wide EUR/AFR/ASN reverification completed (`notes/logs/v0.6.0-replication-2026-12.md`), confirming the 2026-07-03 baseline is fully restored to 4 decimal places.
1. Close the AFR chr22 gap in the precision/legacy-downstream evidence: run `--high-precision` for AFR chr22, and run `Snakefile.legacy_diagnostics` (already generalized to cover AFR chr21/chr22 alongside EUR) to check whether the same "implementations agree with each other, both disagree with the reference" pattern holds there too.
2. The open question is upstream of covariance/local search: what input or preprocessing step produces a subtly different vector than whatever the original authors used, for exactly these chromosomes? Remaining concrete lead: EUR/AFR/ASN subpopulation-code provenance — EUR is proven byte-identical (379/379) against the original toy example's actual sample list, but no equivalent ground-truth AFR list exists to check the same way; AFR's provenance rests only on population counts matching across VCF releases (246 individuals), not a byte-for-byte proof.
3. Absent new evidence (a new data source, an errata from the original authors), this is close to the practical limit of what's resolvable without the authors' internal processing logs.
