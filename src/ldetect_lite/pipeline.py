"""find_minima pipeline: binary search → filter → local search → JSON output."""

from __future__ import annotations

import decimal
import gzip
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import TypedDict

import numpy as np

from ldetect_lite._util.binary_search import find_ge_ind, find_le_ind
from ldetect_lite._util.covariance_array import (
    ChromosomeCovariance,
    LocalSearchPartition,
    load_covariance_arrays,  # noqa: F401 - kept for monkeypatch compatibility
    metric_from_arrays,
)
from ldetect_lite._util.logging import log_msg
from ldetect_lite._util.memory import log_memory_checkpoint, max_rss_mib
from ldetect_lite.dp_split import (
    generate_filter_candidates,
    optimal_partitions,
    optimal_partitions_from_files,
)
from ldetect_lite.filters import (
    apply_filter_get_minima_serial,
    apply_filter_get_minima_threaded,
    apply_filter_threaded,
    get_minima_loc,
)
from ldetect_lite.find_minima import custom_binary_search_with_trackback
from ldetect_lite.io.covariance import MetricDict
from ldetect_lite.io.partitions import CovarianceStore, first_last, get_final_partitions
from ldetect_lite.local_search import (
    LocalSearch,
    LocalSearchHDF5Partition,
    local_search_hdf5_partition,
)
from ldetect_lite.metric import Metric

_LocalSearchDetails = dict[str, decimal.Decimal | float]


class _LocalSearchGroupResult(TypedDict):
    """Return shape of :func:`_run_local_search`: refined loci + per-locus metrics."""

    loci: list[int]
    metrics: list[_LocalSearchDetails | None]


_VALID_SUBSETS = frozenset({"fourier", "fourier_ls", "uniform", "uniform_ls", "dp"})
# `None`/`--all-breakpoint-subsets` historically means these four; `dp` is a
# heavier, distinct algorithm (see dp_split.py) that must be requested
# explicitly rather than silently bundled into "compute everything".
_DEFAULT_SUBSETS = frozenset({"fourier", "fourier_ls", "uniform", "uniform_ls"})


def _count_unrefined(metrics: list[_LocalSearchDetails | None]) -> int:
    """Count breakpoints that kept their raw, un-refined locus.

    ``_local_search_worker`` returns ``metric=None`` whenever ``LocalSearch``
    raises during init/search — most commonly because two adjacent candidate
    breakpoints fall within ~1bp of each other, collapsing that breakpoint's
    search window onto itself. This is the legacy LDetect/MacDonald2022
    "step 4" bug that mostly affects ``uniform_ls`` (see
    ``notes/logs/local-search-divergence-asn22.md``): uniform breakpoints are
    spaced by raw SNP-index count with no minimum physical-distance guarantee,
    unlike Fourier minima.
    """
    return sum(1 for m in metrics if m is None)


def _warn_if_unrefined(subset_name: str, group_result: _LocalSearchGroupResult) -> int:
    """Log a warning when some breakpoints in *group_result* were kept unrefined."""
    unrefined = _count_unrefined(group_result["metrics"])
    if unrefined:
        log_msg(
            f"{subset_name}: {unrefined}/{len(group_result['loci'])} breakpoints "
            "could not be locally searched (adjacent candidates collapsed the "
            "search window) and were kept at their raw, un-refined position. "
            "This is a known legacy LDetect issue affecting uniform breakpoints "
            "far more often than Fourier ones; fourier_ls is the recommended "
            "output. See notes/logs/local-search-divergence-asn22.md."
        )
    return unrefined


def _adaptive_filter_workers(workers: int, filter_workers: int) -> int:
    """Choose threads for single-candidate filter evaluations."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if filter_workers < 1:
        raise ValueError("filter_workers must be >= 1")
    return max(workers, filter_workers)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def find_breakpoints(
    input_path: Path,
    chr_name: str,
    store: CovarianceStore,
    n_snps_bw_bpoints: int,
    output_path: Path,
    snp_first: int = -1,
    snp_last: int = -1,
    trackback_delta: int = 200,
    trackback_step: int = 20,
    init_search_location: int = 1000,
    workers: int = 1,
    metric_workers: int = 1,
    use_decimal: bool = False,
    n_bpoints: int | None = None,
    covariance_cache: ChromosomeCovariance | None = None,
    subsets: set[str] | None = None,
    filter_window: str = "symmetric",
    filter_workers: int = 1,
    dp_min_size: int = 1,
    dp_max_size: int | None = None,
    dp_max_k: int = 500,
    dp_candidate_mode: str = "filter",
    dp_candidate_width: int = 25,
    dp_thr_r2: float = 0.0,
    dp_max_r2: float = 1.0,
    dp_min_size_bp: int | None = None,
    dp_max_size_bp: int | None = None,
) -> None:
    """Run minima detection and write selected breakpoint subsets to JSON.

    Pipeline stages:
    1. Read the correlation-sum vector.
    2. Binary-search for the Hanning filter width that yields the target number
       of breakpoints.
    3. Apply the filter and extract minima positions.
    4. Compute the requested raw Fourier/uniform metrics.
    5. Run requested local-search refinements.
    6. Write computed subsets and explicit skip metadata to *output_path*.

    Args:
        input_path: Gzipped vector file (position \\t corr_sum).
        chr_name: Chromosome name (e.g. ``"chr2"``).
        store: :class:`~ldetect_lite.io.partitions.CovarianceStore` pointing at the
            covariance matrix directory.
        n_snps_bw_bpoints: Target mean number of SNPs between breakpoints.
            Ignored when *n_bpoints* is provided.
        output_path: JSON output path.
        snp_first: Start position; auto-detected from partitions if ``-1``.
        snp_last: End position; auto-detected from partitions if ``-1``.
        trackback_delta: Coarse trackback search range.
        trackback_step: Coarse trackback step size.
        init_search_location: Starting width for exponential search.
        workers: Number of parallel workers for local search, metric
            computation, filter-width trackback candidates, and adaptive
            single-filter threading (default: 1).
        metric_workers: Number of parallel workers for streaming metric row
            passes when not using Decimal arithmetic or an in-memory covariance
            cache (default: 1).
        use_decimal: Use 50-digit Decimal arithmetic instead of float
            (default: False).
        n_bpoints: Direct target breakpoint count.  When provided,
            *n_snps_bw_bpoints* is ignored.
        covariance_cache: Optional in-memory chromosome covariance cache reused
            for normal float metrics.
        subsets: Optional breakpoint subsets to compute and write.  ``None``
            preserves the historical behavior and writes all four subsets.
        filter_window: Hanning window mode. ``"symmetric"`` uses ``np.hanning``
            and is the default: it matches the window Berisa & Pickrell (2016)
            actually specify in their supplement (``sin**2(pi*n/(N-1))``, the
            denominator-``N-1`` formula that defines the symmetric, not
            periodic, Hann window), it is the conventional choice for a
            windowed-FIR/convolution filter kernel, and it is also what
            reproduces published reference blocks generated under scipy <1.1
            (where a library defect made periodic odd-length windows
            bit-identical to symmetric ones anyway). ``"scipy-periodic"``
            matches modern ``scipy.signal.get_window(..., fftbins=True)``;
            it is required to reproduce modern-scipy-era published output
            (e.g. MacDonald et al. 2022), which ran the original code after
            that defect was fixed (see
            ``notes/findings/ldetect-original-reproduction.md``).
        filter_workers: Minimum threads for adaptive single-filter
            convolutions. Trackback candidate sweeps always force each
            concurrent candidate filter to one thread to avoid nested
            parallelism.
        dp_min_size: Minimum SNPs per block for the ``dp`` subset.
        dp_max_size: Maximum SNPs per block for the ``dp`` subset. Defaults
            to the full region span (no upper limit) when ``None``.
        dp_max_k: Solve the DP for every block count from 1 up to this many
            (see :func:`ldetect_lite.dp_split.optimal_partitions`).
        dp_candidate_mode: ``"filter"`` (default) restricts DP candidate
            breakpoints to the local minima of a small, fixed-width Hann
            filter (see *dp_candidate_width*); ``"all"`` allows a cut at
            every SNP with covariance data, which is exact over every
            position but more expensive.
        dp_candidate_width: Half-width of the dense candidate-generating
            Hann filter used when *dp_candidate_mode* is ``"filter"``. This
            is independent of the *n_bpoints*-targeted *found_width* used by
            ``fourier``/``uniform`` -- it should be small enough to yield
            many more candidates than *dp_max_k*.
        dp_thr_r2: Ignore pairs with r^2 below this threshold in the ``dp``
            objective (mirrors bigsnpr's ``snp_ldsplit(thr_r2=...)``).
        dp_max_r2: Forbid any ``dp`` breakpoint that would separate a pair
            whose r^2 exceeds this (mirrors ``snp_ldsplit(max_r2=...)``).
        dp_min_size_bp: Minimum physical (bp) width per block for the ``dp``
            subset. ``None`` (default) means no minimum. Physical-distance
            analog of ``snp_ldsplit()``'s genetic-distance ``pos_scaled``
            constraint -- a block must satisfy this *and* *dp_min_size*.
        dp_max_size_bp: Maximum physical (bp) width per block for the ``dp``
            subset. ``None`` (default) means no maximum. A block must
            satisfy this *and* *dp_max_size*.
    """
    search_workers = workers
    adaptive_filter_workers = _adaptive_filter_workers(workers, filter_workers)
    requested_subsets, explicit_subsets = _normalise_subsets(subsets)
    needs_fourier_metric = bool(requested_subsets & {"fourier", "fourier_ls"})
    needs_uniform = bool(requested_subsets & {"uniform", "uniform_ls"})
    needs_fourier_ls = "fourier_ls" in requested_subsets
    needs_uniform_ls = "uniform_ls" in requested_subsets
    needs_dp = "dp" in requested_subsets
    # `uniform` needs `fourier_loci` only for its length (evenly spaced step
    # count), not its metric -- so the Hann filter-width search below is only
    # skippable when neither actually needs it, e.g. a `dp`-only request.
    needs_filter_search = needs_fourier_metric or needs_uniform

    snp_first, snp_last = first_last(chr_name, store, snp_first, snp_last)

    # 1. Read vector
    log_memory_checkpoint("vector_read_start")
    log_msg("Reading vector data")
    raw_vals, raw_x = _read_vector(input_path)

    begin_ind = find_ge_ind(raw_x, snp_first)
    end_ind = find_le_ind(raw_x, snp_last)

    np_array = np.array(raw_vals[begin_ind : end_ind + 1])
    np_array_x = np.array(raw_x[begin_ind : end_ind + 1])
    log_memory_checkpoint("vector_read_end")

    # 2. Target breakpoint count
    if n_bpoints is None:
        n_bpoints = int(math.ceil(len(np_array_x) / n_snps_bw_bpoints - 1))
    log_msg(f"Target breakpoints: {n_bpoints}")

    # 3-4. Binary search for filter width, then extract minima. Only
    # `fourier`/`fourier_ls`/`uniform`/`uniform_ls` need this -- `dp` (when
    # requested alone) generates its own, independently-widthed candidate set
    # below and never needs `found_width`/`fourier_loci`.
    found_width: int | None = None
    fourier_loci: list[int] = []
    if needs_filter_search:
        log_memory_checkpoint("filter_width_search_start")
        log_msg(
            "Searching for filter width "
            f"(candidate_workers={search_workers}, "
            f"adaptive_filter_workers={adaptive_filter_workers}, "
            "trackback_filter_workers=1)"
        )
        found_width = custom_binary_search_with_trackback(
            np_array,
            lambda arr, width: apply_filter_get_minima_threaded(
                arr,
                width,
                filter_window,
                workers=adaptive_filter_workers,
            ),
            n_bpoints,
            trackback_delta=trackback_delta,
            trackback_step=trackback_step,
            init_search_location=init_search_location,
            search_workers=search_workers,
            trackback_f=lambda arr, width: apply_filter_get_minima_serial(
                arr,
                width,
                filter_window,
            ),
        )
        log_msg(f"Found width: {found_width}")
        log_memory_checkpoint("filter_width_search_end")

        log_memory_checkpoint("minima_extraction_start")
        log_msg("Applying filter and extracting minima")
        g = apply_filter_threaded(
            np_array,
            found_width,
            filter_window,
            workers=adaptive_filter_workers,
        )
        fourier_loci = get_minima_loc(g, np_array_x)
        log_memory_checkpoint("minima_extraction_end")

    metric_cov = None if use_decimal else covariance_cache
    if metric_cov is not None:
        log_msg("Using cached covariance arrays for metrics")

    fourier_metric = None
    if needs_fourier_metric:
        log_msg("Computing Fourier metric")
        log_memory_checkpoint("fourier_metric_start")
        fourier_metric = _apply_metric(
            chr_name,
            snp_first,
            snp_last,
            store,
            fourier_loci,
            use_decimal,
            metric_cov,
            metric_workers,
        )
        _log_metric(fourier_metric)
        log_memory_checkpoint("fourier_metric_end")

    uniform_loci = None
    uniform_metric = None
    if needs_uniform:
        log_msg("Computing uniform breakpoints")
        step = int(len(raw_x) / (len(fourier_loci) + 1))
        uniform_loci = [raw_x[i] for i in range(step, len(raw_x) - step + 1, step)]
        log_msg("Computing uniform metric")
        log_memory_checkpoint("uniform_metric_start")
        uniform_metric = _apply_metric(
            chr_name,
            snp_first,
            snp_last,
            store,
            uniform_loci,
            use_decimal,
            metric_cov,
            metric_workers,
        )
        _log_metric(uniform_metric)
        log_memory_checkpoint("uniform_metric_end")
    if covariance_cache is None:
        metric_cov = None

    # 6. Local search on Fourier
    fourier_ls = None
    fourier_ls_unrefined_count = None
    if needs_fourier_ls:
        if fourier_metric is None:
            raise RuntimeError("Fourier local search requires the Fourier metric")
        log_msg("Running local search on Fourier breakpoints")
        log_memory_checkpoint("fourier_local_search_start")
        fourier_ls = _run_local_search(
            chr_name,
            fourier_loci,
            snp_first,
            snp_last,
            store,
            fourier_metric,
            workers=workers,
            use_decimal=use_decimal,
            covariance_cache=covariance_cache,
            subset_name="fourier_ls",
        )
        log_memory_checkpoint("fourier_local_search_end")
        fourier_ls_unrefined_count = _warn_if_unrefined("fourier_ls", fourier_ls)
    # 7. Local search on uniform
    uniform_ls = None
    uniform_ls_unrefined_count = None
    if needs_uniform_ls:
        if uniform_loci is None or uniform_metric is None:
            raise RuntimeError("Uniform local search requires uniform breakpoints")
        log_msg("Running local search on uniform breakpoints")
        log_memory_checkpoint("uniform_local_search_start")
        uniform_ls = _run_local_search(
            chr_name,
            uniform_loci,
            snp_first,
            snp_last,
            store,
            uniform_metric,
            workers=workers,
            use_decimal=use_decimal,
            covariance_cache=covariance_cache,
            subset_name="uniform_ls",
        )
        log_memory_checkpoint("uniform_local_search_end")
        uniform_ls_unrefined_count = _warn_if_unrefined("uniform_ls", uniform_ls)
    fourier_ls_metric = None
    if fourier_ls is not None:
        log_memory_checkpoint("fourier_ls_metric_start")
        fourier_ls_metric = _apply_metric(
            chr_name,
            snp_first,
            snp_last,
            store,
            fourier_ls["loci"],
            use_decimal,
            metric_cov,
            metric_workers,
        )
        log_memory_checkpoint("fourier_ls_metric_end")
    uniform_ls_metric = None
    if uniform_ls is not None:
        log_memory_checkpoint("uniform_ls_metric_start")
        uniform_ls_metric = _apply_metric(
            chr_name,
            snp_first,
            snp_last,
            store,
            uniform_ls["loci"],
            use_decimal,
            metric_cov,
            metric_workers,
        )
        log_memory_checkpoint("uniform_ls_metric_end")

    # DP-optimal split. Independent of the fourier/uniform pipeline above --
    # it consumes covariance triplets directly, not the corr-sum vector's
    # filter-derived minima (except to generate its own, separately-widthed
    # candidate set in "filter" mode).
    dp_result: dict[str, object] | None = None
    if needs_dp:
        log_msg("Computing DP-optimal breakpoints")
        log_memory_checkpoint("dp_split_start")
        if dp_candidate_mode == "all":
            dp_candidates: list[int] | None = None
        elif dp_candidate_mode == "filter":
            dp_candidates = generate_filter_candidates(
                np_array, np_array_x, dp_candidate_width, filter_window
            )
        else:
            raise ValueError(f"Unknown dp_candidate_mode: {dp_candidate_mode!r}")
        dp_max_size_eff = (
            dp_max_size if dp_max_size is not None else (snp_last - snp_first + 1)
        )
        if covariance_cache is not None and covariance_cache.i_pos.size > 0:
            # Already in memory for the other subsets: reuse it.
            dp_solutions = optimal_partitions(
                covariance_cache,
                snp_first,
                snp_last,
                [int(x) for x in covariance_cache.loci]
                if dp_candidates is None
                else dp_candidates,
                min_size=dp_min_size,
                max_size=dp_max_size_eff,
                max_k=dp_max_k,
                thr_r2=dp_thr_r2,
                max_r2=dp_max_r2,
                min_size_bp=dp_min_size_bp,
                max_size_bp=dp_max_size_bp,
            )
        else:
            # Stream the partitions into the DP's weight matrix instead of
            # loading every pair (bitwise-identical result, a fraction of
            # the memory; see optimal_partitions_from_files).
            dp_solutions = optimal_partitions_from_files(
                chr_name,
                store,
                get_final_partitions(store, chr_name, snp_first, snp_last),
                snp_first,
                snp_last,
                dp_candidates,
                min_size=dp_min_size,
                max_size=dp_max_size_eff,
                max_k=dp_max_k,
                thr_r2=dp_thr_r2,
                max_r2=dp_max_r2,
                min_size_bp=dp_min_size_bp,
                max_size_bp=dp_max_size_bp,
            )
        dp_result = {
            "candidate_mode": dp_candidate_mode,
            "min_size": dp_min_size,
            "max_size": dp_max_size_eff,
            "min_size_bp": dp_min_size_bp,
            "max_size_bp": dp_max_size_bp,
            "candidates": [
                {"n_block": sol.n_block, "cost": sol.cost, "loci": sol.loci}
                for sol in dp_solutions
            ],
        }
        log_msg(f"DP done: {len(dp_solutions)} feasible block counts")
        log_memory_checkpoint("dp_split_end")

    # 8. Serialise to JSON
    result: dict[str, object] = {
        "n_bpoints": n_bpoints,
        "found_width": found_width,
        "computed_subsets": sorted(requested_subsets),
        "skipped_subsets": sorted(_VALID_SUBSETS - requested_subsets)
        if explicit_subsets
        else [],
    }
    if "fourier" in requested_subsets:
        if fourier_metric is None:
            raise RuntimeError("Fourier output requires the Fourier metric")
        result["fourier"] = {
            "loci": fourier_loci,
            "metric": _metric_to_json(fourier_metric),
        }
    if "fourier_ls" in requested_subsets:
        if fourier_ls is None or fourier_ls_metric is None:
            raise RuntimeError("Fourier local-search output was not computed")
        result["fourier_ls"] = {
            "loci": fourier_ls["loci"],
            "metric": _metric_to_json(fourier_ls_metric),
            "unrefined_count": fourier_ls_unrefined_count,
        }
    if "uniform" in requested_subsets:
        if uniform_loci is None or uniform_metric is None:
            raise RuntimeError("Uniform output requires the uniform metric")
        result["uniform"] = {
            "loci": uniform_loci,
            "metric": _metric_to_json(uniform_metric),
        }
    if "uniform_ls" in requested_subsets:
        if uniform_ls is None or uniform_ls_metric is None:
            raise RuntimeError("Uniform local-search output was not computed")
        result["uniform_ls"] = {
            "loci": uniform_ls["loci"],
            "metric": _metric_to_json(uniform_ls_metric),
            "unrefined_count": uniform_ls_unrefined_count,
        }
    if "dp" in requested_subsets:
        if dp_result is None:
            raise RuntimeError("DP output was not computed")
        result["dp"] = dp_result

    output_path.write_text(json.dumps(result, indent=2))
    log_msg(f"Breakpoints written to {output_path}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_vector(path: Path) -> tuple[list[float], list[int]]:
    """Read a gzipped or plain-text (position, value) TSV vector file."""
    import csv

    vals: list[float] = []
    positions: list[int] = []
    opener = (
        gzip.open(path, "rt") if path.suffix.lower() in (".gz", ".gzip") else open(path)
    )
    with opener as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            positions.append(int(row[0]))
            vals.append(float(row[1]))
    return vals, positions


def _normalise_subsets(subsets: set[str] | None) -> tuple[set[str], bool]:
    """Validate requested subsets and add dependencies for local-search outputs.

    Returns the expanded subset set plus a flag indicating whether the caller
    explicitly requested a subset selection.  ``None`` means historical full
    output (the four LDetect subsets, not ``dp``) and is not treated as an
    explicit selection.
    """
    if subsets is None:
        return set(_DEFAULT_SUBSETS), False
    invalid = set(subsets) - _VALID_SUBSETS
    if invalid:
        raise ValueError(f"Invalid breakpoint subset(s): {', '.join(sorted(invalid))}")
    if not subsets:
        raise ValueError("At least one breakpoint subset must be requested")
    requested = set(subsets)
    if "fourier_ls" in requested:
        requested.add("fourier")
    if "uniform_ls" in requested:
        requested.add("uniform")
    return requested, True


def _apply_metric(
    chr_name: str,
    snp_first: int,
    snp_last: int,
    store: CovarianceStore,
    loci: list[int],
    use_decimal: bool = False,
    covariance_arrays: ChromosomeCovariance | None = None,
    metric_workers: int = 1,
) -> MetricDict:
    if covariance_arrays is not None and not use_decimal:
        return metric_from_arrays(covariance_arrays, loci)
    m = Metric(
        chr_name,
        store,
        loci,
        snp_first,
        snp_last,
        use_decimal=use_decimal,
        workers=metric_workers,
    )
    return m.calc_metric()


def _log_metric(metric_out: MetricDict) -> None:
    n_zero = metric_out["N_zero"]
    if n_zero > 0:
        # sum/N_zero are always both-Decimal or both-float/int at runtime
        # (see MetricDict/Metric.use_decimal); mypy can't see that invariant.
        metric = metric_out["sum"] / n_zero  # type: ignore[operator]
        log_msg(f"  sum={metric_out['sum']:.6f}  N_zero={n_zero}  metric={metric:.6e}")


def _midpoint(a: int, b: int) -> int:
    lo, hi = (a, b) if a <= b else (b, a)
    return lo + (hi - lo) // 2


def _local_search_worker(
    chr_name: str,
    start: int,
    stop: int,
    idx: int,
    breakpoint_loci: list[int],
    total_sum: decimal.Decimal | float | int,
    total_n: decimal.Decimal | float | int,
    store: CovarianceStore,
    use_decimal: bool,
    covariance_cache: ChromosomeCovariance | None = None,
    local_search_partitions: tuple[LocalSearchPartition, ...] | None = None,
    local_search_hdf5_partitions: tuple[LocalSearchHDF5Partition, ...] | None = None,
    subset_name: str = "local_search",
) -> tuple[int, _LocalSearchDetails | None]:
    """Run one breakpoint refinement and emit debug timing/memory diagnostics.

    This function is module-level so it can be submitted to
    :class:`ProcessPoolExecutor`.  It keeps the previous fail-soft behavior:
    errors are logged and the original breakpoint is returned unchanged.
    """
    from ldetect_lite._util.logging import log_debug, log_msg

    init_seconds = 0.0
    search_seconds = 0.0
    try:
        start_time = time.perf_counter()
        ls = LocalSearch(
            chr_name,
            start,
            stop,
            idx,
            breakpoint_loci,
            total_sum,
            total_n,
            store,
            use_decimal=use_decimal,
            covariance_cache=covariance_cache,
            local_search_partitions=local_search_partitions,
            local_search_hdf5_partitions=local_search_hdf5_partitions,
        )
        init_start = time.perf_counter()
        ls.init_search()
        init_seconds = time.perf_counter() - init_start
        search_start = time.perf_counter()
        bp, m = ls.search()
        search_seconds = time.perf_counter() - search_start
        total_seconds = time.perf_counter() - start_time
        row_count = getattr(ls, "loaded_row_count", None)
        partition_count = getattr(ls, "loaded_partition_count", len(ls.partitions))
        precompute_stats = getattr(ls, "precompute_stats", None)
        precompute_stats_text = (
            f" {precompute_stats.log_fields()}" if precompute_stats is not None else ""
        )
        rss = max_rss_mib()
        rss_text = f" max_rss_mib={rss:.1f}" if rss is not None else ""
        log_debug(
            f"{subset_name} breakpoint idx={idx} start={start} stop={stop} "
            f"partitions={partition_count} rows={row_count} "
            f"precompute_seconds={init_seconds:.3f} "
            f"search_seconds={search_seconds:.3f} "
            f"total_seconds={total_seconds:.3f}{rss_text}{precompute_stats_text}"
        )
        return (bp if bp is not None else breakpoint_loci[idx]), m
    except Exception as exc:
        log_msg(
            f"LocalSearch error at index {idx} after "
            f"precompute_seconds={init_seconds:.3f} "
            f"search_seconds={search_seconds:.3f}: {exc}; keeping original"
        )
        return breakpoint_loci[idx], None


def _local_search_group_worker(
    chr_name: str,
    partition_bounds: tuple[tuple[int, int], ...],
    group: list[tuple[int, int, int]],
    breakpoint_loci: list[int],
    total_sum: decimal.Decimal | float | int,
    total_n: decimal.Decimal | float | int,
    store: CovarianceStore,
    use_decimal: bool,
    subset_name: str,
) -> list[tuple[int, tuple[int, _LocalSearchDetails | None]]]:
    """Load one partition group once, then run its breakpoints sequentially.

    Module-level (like :func:`_local_search_worker`) so it can be submitted
    to :class:`ProcessPoolExecutor`. One call handles a whole group from
    :func:`_group_local_search_tasks`, so a worker loads each partition once
    no matter how many of its assigned breakpoints share it.
    """
    group_hdf5_partitions = tuple(
        local_search_hdf5_partition(chr_name, store, start, end)
        for start, end in partition_bounds
    )
    group_cache = ChromosomeCovariance(
        loci=np.array([], dtype=np.int64),
        i_pos=np.array([], dtype=np.int64),
        j_pos=np.array([], dtype=np.int64),
        r2=np.array([], dtype=np.float64),
        partitions=partition_bounds,
        partition_arrays=(),
    )
    return [
        (
            idx,
            _local_search_worker(
                chr_name,
                start,
                stop,
                idx,
                breakpoint_loci,
                total_sum,
                total_n,
                store,
                use_decimal,
                covariance_cache=group_cache,
                local_search_hdf5_partitions=group_hdf5_partitions,
                subset_name=subset_name,
            ),
        )
        for idx, start, stop in group
    ]


def _run_local_search(
    chr_name: str,
    breakpoint_loci: list[int],
    snp_first: int,
    snp_last: int,
    store: CovarianceStore,
    metric_out: MetricDict,
    workers: int = 1,
    use_decimal: bool = False,
    covariance_cache: ChromosomeCovariance | None = None,
    subset_name: str = "local_search",
) -> _LocalSearchGroupResult:
    """Refine all breakpoints for one subset and log aggregate elapsed time.

    Each breakpoint search is independent.  The function runs them sequentially
    or through a process pool depending on *workers*, except that an in-memory
    covariance cache is intentionally kept single-process to avoid copying a
    large cache into worker processes.
    """
    run_start = time.perf_counter()
    total_sum = metric_out["sum"]
    total_n = metric_out["N_zero"]

    # Build (idx, start, stop) triples
    if len(breakpoint_loci) == 1:
        tasks = [(0, snp_first, snp_last)]
    else:
        tasks = []
        tasks.append((0, snp_first, _midpoint(breakpoint_loci[0], breakpoint_loci[1])))
        for idx in range(1, len(breakpoint_loci) - 1):
            b_start = _midpoint(breakpoint_loci[idx - 1], breakpoint_loci[idx])
            b_stop = _midpoint(breakpoint_loci[idx], breakpoint_loci[idx + 1])
            tasks.append((idx, b_start, b_stop))
        tasks.append(
            (
                len(breakpoint_loci) - 1,
                _midpoint(breakpoint_loci[-2], breakpoint_loci[-1]),
                snp_last,
            )
        )

    results: dict[int, tuple[int, _LocalSearchDetails | None]] = {}

    if covariance_cache is not None and not use_decimal:
        if workers > 1:
            log_msg(
                "Using cached in-memory array local search in a single process; "
                "ignoring local-search worker parallelism"
            )
        for idx, start, stop in tasks:
            if idx == 0:
                log_memory_checkpoint(f"{subset_name}_breakpoint0_start")
            results[idx] = _local_search_worker(
                chr_name,
                start,
                stop,
                idx,
                breakpoint_loci,
                total_sum,
                total_n,
                store,
                use_decimal,
                covariance_cache=covariance_cache,
                subset_name=subset_name,
            )
            if idx == 0:
                log_memory_checkpoint(f"{subset_name}_breakpoint0_end")
    elif workers == 1:
        if use_decimal:
            for idx, start, stop in tasks:
                if idx == 0:
                    log_memory_checkpoint(f"{subset_name}_breakpoint0_start")
                results[idx] = _local_search_worker(
                    chr_name,
                    start,
                    stop,
                    idx,
                    breakpoint_loci,
                    total_sum,
                    total_n,
                    store,
                    use_decimal,
                    subset_name=subset_name,
                )
                if idx == 0:
                    log_memory_checkpoint(f"{subset_name}_breakpoint0_end")
        else:
            grouped_tasks = _group_local_search_tasks(
                chr_name, tasks, breakpoint_loci, store
            )
            for partition_bounds, group in grouped_tasks:
                group_load_start = time.perf_counter()
                group_hdf5_partitions = tuple(
                    local_search_hdf5_partition(chr_name, store, start, end)
                    for start, end in partition_bounds
                )
                group_load_seconds = time.perf_counter() - group_load_start
                group_row_count = sum(
                    partition.source_row_count for partition in group_hdf5_partitions
                )
                log_msg(
                    f"Local search {subset_name} group loaded: "
                    f"breakpoints={len(group)} partitions={len(partition_bounds)} "
                    f"rows={group_row_count} "
                    f"load_seconds={group_load_seconds:.3f} "
                    "canonicalize_seconds=0.000"
                )
                group_cache = ChromosomeCovariance(
                    loci=np.array([], dtype=np.int64),
                    i_pos=np.array([], dtype=np.int64),
                    j_pos=np.array([], dtype=np.int64),
                    r2=np.array([], dtype=np.float64),
                    partitions=partition_bounds,
                    partition_arrays=(),
                )
                for idx, start, stop in group:
                    if idx == 0:
                        log_memory_checkpoint(f"{subset_name}_breakpoint0_start")
                    results[idx] = _local_search_worker(
                        chr_name,
                        start,
                        stop,
                        idx,
                        breakpoint_loci,
                        total_sum,
                        total_n,
                        store,
                        use_decimal,
                        covariance_cache=group_cache,
                        local_search_hdf5_partitions=group_hdf5_partitions,
                        subset_name=subset_name,
                    )
                    if idx == 0:
                        log_memory_checkpoint(f"{subset_name}_breakpoint0_end")
    elif use_decimal:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _local_search_worker,
                    chr_name,
                    start,
                    stop,
                    idx,
                    breakpoint_loci,
                    total_sum,
                    total_n,
                    store,
                    use_decimal,
                    subset_name=subset_name,
                ): idx
                for idx, start, stop in tasks
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                results[idx] = fut.result()
    else:
        # Group breakpoints that need the same covariance partitions (same
        # grouping used by the single-worker path above) and submit one task
        # per *group*, not per breakpoint. Each worker loads its group's
        # partitions once and reuses them for every breakpoint in the group,
        # instead of every concurrent breakpoint independently reloading
        # overlapping partitions -- which previously let per-worker memory
        # scale with in-flight *breakpoints* rather than in-flight *workers*,
        # and could exhaust memory (see notes/logs on the OOM crash this
        # fixed) when many concurrent tasks touched the same large partition.
        grouped_tasks = _group_local_search_tasks(
            chr_name, tasks, breakpoint_loci, store
        )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            group_futures = [
                pool.submit(
                    _local_search_group_worker,
                    chr_name,
                    partition_bounds,
                    group,
                    breakpoint_loci,
                    total_sum,
                    total_n,
                    store,
                    use_decimal,
                    subset_name,
                )
                for partition_bounds, group in grouped_tasks
            ]
            for group_fut in as_completed(group_futures):
                for idx, result in group_fut.result():
                    results[idx] = result

    new_loci = [results[i][0] for i in range(len(breakpoint_loci))]
    new_metrics = [results[i][1] for i in range(len(breakpoint_loci))]

    elapsed = time.perf_counter() - run_start
    log_msg(
        f"Local search {subset_name} done: breakpoints={len(breakpoint_loci)} "
        f"elapsed_seconds={elapsed:.3f}"
    )

    return {"loci": new_loci, "metrics": new_metrics}


def _group_local_search_tasks(
    chr_name: str,
    tasks: list[tuple[int, int, int]],
    breakpoint_loci: list[int],
    store: CovarianceStore,
) -> list[tuple[tuple[tuple[int, int], ...], list[tuple[int, int, int]]]]:
    """Group local-search tasks that require the same covariance partitions."""
    grouped: dict[tuple[tuple[int, int], ...], list[tuple[int, int, int]]] = {}
    order: list[tuple[tuple[int, int], ...]] = []
    for idx, start, stop in tasks:
        tmp_partitions = get_final_partitions(store, chr_name, start, stop)
        snp_top = (
            breakpoint_loci[idx + 1]
            if idx + 1 < len(breakpoint_loci)
            else tmp_partitions[-1][1]
        )
        snp_bottom = breakpoint_loci[idx - 1] if idx - 1 >= 0 else tmp_partitions[0][0]
        partition_bounds = tuple(
            get_final_partitions(store, chr_name, snp_bottom, snp_top)
        )
        if partition_bounds not in grouped:
            grouped[partition_bounds] = []
            order.append(partition_bounds)
        grouped[partition_bounds].append((idx, start, stop))
    return [(partition_bounds, grouped[partition_bounds]) for partition_bounds in order]


def _metric_to_json(metric_out: MetricDict) -> dict[str, str | int]:
    """Serialise a metric dict; Decimal values become strings to preserve precision."""
    return {
        "sum": str(metric_out["sum"]),
        "N_nonzero": int(metric_out["N_nonzero"]),
        "N_zero": str(metric_out["N_zero"]),
    }
