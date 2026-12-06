"""Dynamic-programming LD block splitter: exact-optimal partition of shrunk LD.

This is an alternative to the heuristic `find_minima`/`local_search` pipeline
(binary-search a Hann filter width, then greedily hill-climb each candidate).
Instead, it finds the partition into exactly ``K`` blocks that minimizes the
same quantity :mod:`ldetect_lite.metric` already computes -- ``sum(r^2)`` over
pairs of variants that fall in different blocks -- for every ``K`` from 1 up
to a requested maximum in a single dynamic-programming pass, following the
approach of Privé (2022, ``snp_ldsplit()``) and Berisa & Pickrell (2016).

Unlike a literal port of ``snp_ldsplit()``, this implementation consumes
ldetect-lite's existing sparse ``(i_pos, j_pos, r2)`` triplets directly
(:class:`~ldetect_lite._util.covariance_array.ChromosomeCovariance`) and
restricts candidate cut points to a caller-supplied subset of loci (typically
the local minima of a densely-sampled Hann filter -- see
:func:`generate_filter_candidates`) rather than every SNP. Restricting
candidates aggregates the correlation structure into a small number of
"meta-nodes" (the intervals between consecutive candidates), which keeps the
whole computation small regardless of chromosome size: the O(max_K *
n_meta^2) recurrence below operates on ``n_meta`` candidates, not ``m`` raw
SNPs, so it does not need bigsnpr's per-partition chunking to stay within
memory. See ``notes/shrinkage_ld_optimized_dynamic_programming.md``.

This is a genuinely different algorithm from LDetect's heuristic, not a
"local search" refinement of it -- it should be treated as a distinct,
clearly-labeled alternative (the ``dp`` breakpoint subset), not folded into
the ``fourier``/``uniform`` reproduction-testing story.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
from numba import njit

from ldetect_lite._util.covariance_array import (
    ChromosomeCovariance,
    iter_owned_pair_chunks,
    read_owned_index,
)
from ldetect_lite._util.logging import log_debug
from ldetect_lite.filters import apply_filter_serial, get_minima_loc
from ldetect_lite.io.partitions import CovarianceStore

# Imported bare, like every other hard dependency in this codebase (numpy,
# h5py, ...) -- unlike filters.py's numba usage, this DP recurrence has no
# independently-maintained fallback to guard for, so there is nothing a
# try/except could usefully do here beyond what a plain ModuleNotFoundError
# already says.
# `nogil=True` matters if a caller ever runs several DP solves concurrently
# from threads; `fastmath=True` is safe here because, unlike the filter
# convolution in filters.py, nothing downstream depends on bit-exact
# reassociation of this loop's sums.
_F = TypeVar("_F", bound=Callable[..., Any])
_numba_decorator = njit(nogil=True, fastmath=True, cache=True)


def _njit(fn: _F) -> _F:
    """Thin typed wrapper: numba ships no type stubs, so without this,
    mypy would see every `@_njit`-decorated function below as untyped."""
    return _numba_decorator(fn)  # type: ignore[no-any-return]


# Without fastmath: the in-place suffix sums must add in exactly the order
# np.cumsum does, so the weights reaching the DP are unchanged.
_strict_numba_decorator = njit(nogil=True, cache=True)


def _njit_strict(fn: _F) -> _F:
    """`_njit` without fastmath, for loops whose summation order must not be
    reassociated."""
    return _strict_numba_decorator(fn)  # type: ignore[no-any-return]


@dataclass(frozen=True)
class DPPartition:
    """One exact-optimal solution from the DP sweep, for a given block count."""

    n_block: int
    cost: float
    loci: list[int]


def generate_filter_candidates(
    vector_vals: Sequence[float] | np.ndarray,
    vector_pos: Sequence[int] | np.ndarray,
    width: int,
    window_mode: str = "symmetric",
) -> list[int]:
    """Return a dense candidate breakpoint set from a small Hann filter width.

    Reuses :func:`ldetect_lite.filters.apply_filter_serial`, the same
    convolution `pipeline.find_breakpoints` uses for the `fourier` subset --
    but at a caller-chosen, typically much smaller, fixed width instead of the
    width the binary search finds for one target breakpoint count. A smaller
    width yields more local minima, giving the DP more candidates to choose
    from than any single target-K filter search would.
    """
    arr = np.asarray(vector_vals, dtype=np.float64)
    result = apply_filter_serial(arr, width, window_mode)
    return get_minima_loc(result, np.asarray(vector_pos))


def _block_starts(cuts: np.ndarray) -> np.ndarray:
    """Real-loci-index start position for each meta-node in `cuts`."""
    starts = np.empty(cuts.shape[0], dtype=np.int64)
    starts[0] = 0
    starts[1:] = cuts[:-1] + 1
    return starts


@_njit_strict
def _suffix_sums_inplace(W: np.ndarray) -> None:
    """Overwrite the strict upper triangle of W with its row suffix sums,
    L[i, j] = sum_{q=j}^{n_meta-1} W[i, q] for j > i, adding right to left
    exactly as ``np.cumsum(W[:, ::-1], axis=1)[:, ::-1]`` does, without the
    second n_meta x n_meta matrix that needs.

    W must be strictly upper triangular (`_add_pairs_to_weights` only writes
    a < b). The diagonal and lower triangle are left as they are: no block
    cost uses them, and `_compute_E_inplace` stores the costs there.
    """
    n_meta = W.shape[0]
    for i in range(n_meta):
        running = 0.0
        for j in range(n_meta - 1, i, -1):
            running += W[i, j]
            W[i, j] = running


def _apply_max_r2_constraint(
    candidate_idx: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    r2: np.ndarray,
    max_r2: float,
) -> np.ndarray:
    """Drop candidates that would split a pair whose r^2 exceeds `max_r2`.

    Mirrors `snp_ldsplit()`'s `max_r2`: such pairs are assumed too strongly
    correlated to ever separate, regardless of what the DP would otherwise
    choose. Pairs this strong are expected to be rare, so a per-pair loop here
    is not a bottleneck relative to the DP itself.
    """
    high = r2 > max_r2
    if not np.any(high):
        return candidate_idx
    keep = np.ones(candidate_idx.shape[0], dtype=bool)
    for lo, hi in zip(i_idx[high], j_idx[high] - 1):
        keep &= ~((candidate_idx >= lo) & (candidate_idx <= hi))
    return candidate_idx[keep]


# ---------------------------------------------------------------------------
# Core recurrence: numba-jitted tight loops.
#
# Both compute the same thing bigsnpr's get_C() does (Privé 2022): for each
# block-end meta-node j, E[i, j] is the cost of a block spanning meta-nodes
# [i, j] (the sum of squared correlation "leaking" past the block's right
# edge), and C[k, j]/best_start[k, j] is the standard partition-DP min-cost
# table and backpointer. n_meta is kept small by candidate restriction, so
# this runs in well under a second at typical scale (n_meta in the hundreds);
# numba is used because it lets the min/max-size early-exit run at native
# speed with no per-element Python/numpy dispatch overhead, not because plain
# numpy vectorization would be intractable here.
# ---------------------------------------------------------------------------


@_njit
def _compute_E_inplace(
    M: np.ndarray,
    starts: np.ndarray,
    cuts: np.ndarray,
    min_size: int,
    max_size: int,
    start_bp: np.ndarray,
    end_bp: np.ndarray,
    min_size_bp: int,
    max_size_bp: int,
) -> np.ndarray:
    """Store the block costs, transposed, in the lower triangle of the buffer
    whose strict upper triangle holds the suffix sums L (from
    `_suffix_sums_inplace`): M[j, i] = E[i, j] = sum_{p=i}^{j} L[p, j + 1],
    with L[:, n_meta] taken as zero, or inf if block [i, j] violates a size
    limit.

    E[i, j] only reads L[p, j + 1] with p <= j, which is strictly above the
    diagonal, and is written at or below it, so no L value is overwritten.
    Storing E transposed makes `_dp`'s inner loop over block starts read
    contiguous memory instead of one row per element.

    Only entries `first_row[j] <= i <= j` of row j are written; the rest must
    not be read (`_dp` never does). They would be inf (infeasible).

    `*_bp` constraints are physical-distance analogs of `min_size`/`max_size`
    (SNP counts): `start_bp`/`end_bp` are `starts`/`cuts` looked up in genomic
    bp position rather than loci-index space. Both size and bp-size grow
    monotonically as `i` decreases (the block only gets wider), so a single
    early-exit `break` on either one is still valid -- no need to check both
    before deciding to stop.
    """
    n_meta = M.shape[0]
    first_row = np.zeros(n_meta, dtype=np.int64)
    for j in range(n_meta):
        running = 0.0
        end_real = cuts[j]
        end_bp_j = end_bp[j]
        for i in range(j, -1, -1):
            if j + 1 < n_meta:
                running += M[i, j + 1]
            size = end_real - starts[i] + 1
            bp_size = end_bp_j - start_bp[i]
            if size > max_size or bp_size > max_size_bp:
                first_row[j] = i + 1
                break
            if size >= min_size and bp_size >= min_size_bp:
                M[j, i] = running
            else:
                M[j, i] = np.inf
    return first_row


@_njit
def _dp(
    ET: np.ndarray, first_row: np.ndarray, max_k: int
) -> tuple[np.ndarray, np.ndarray]:
    """`ET[j, i]` is the block cost E[i, j], defined for
    `first_row[j] <= i <= j` (infeasible outside)."""
    n_meta = ET.shape[0]
    C = np.full((max_k + 1, n_meta), np.inf)
    best_start = np.full((max_k + 1, n_meta), -1, dtype=np.int64)
    for j in range(n_meta):
        if first_row[j] == 0:
            C[1, j] = ET[j, 0]
            best_start[1, j] = 0
    for k in range(2, max_k + 1):
        for j in range(k - 1, n_meta):
            best_cost = np.inf
            best_i = -1
            for i in range(max(k - 2, first_row[j] - 1), j):
                prev = C[k - 1, i]
                if not np.isfinite(prev):
                    continue
                e = ET[j, i + 1]
                if not np.isfinite(e):
                    continue
                cost = prev + e
                if cost < best_cost:
                    best_cost = cost
                    best_i = i + 1
            if best_i >= 0:
                C[k, j] = best_cost
                best_start[k, j] = best_i
    return C, best_start


def _reconstruct(
    k: int, best_start: np.ndarray, cuts: np.ndarray, loci: np.ndarray
) -> list[int] | None:
    """Return interior breakpoint loci for a k-block solution, or None if
    `best_start` has no valid path (should not happen for a finite cost)."""
    j = cuts.shape[0] - 1
    block_end_meta: list[int] = []
    kk = k
    while kk >= 1:
        block_end_meta.append(j)
        i = int(best_start[kk, j])
        if i < 0:
            return None
        j = i - 1
        kk -= 1
    block_end_meta.reverse()
    return [int(loci[int(cuts[b])]) for b in block_end_meta[:-1]]


_NO_BP_LIMIT = 2_000_000_000  # exceeds any real chromosome's length in bp


def optimal_partitions(
    cov: ChromosomeCovariance,
    region_start: int,
    region_end: int,
    candidate_loci: Sequence[int],
    min_size: int,
    max_size: int,
    max_k: int,
    thr_r2: float = 0.0,
    max_r2: float = 1.0,
    min_size_bp: int | None = None,
    max_size_bp: int | None = None,
) -> list[DPPartition]:
    """Solve the exact-optimal LD-block partition for every achievable K.

    Args:
        cov: Chromosome (or wider-region) covariance triplets, e.g. from
            :func:`ldetect_lite._util.covariance_array.load_chromosome_covariance`.
        region_start: First SNP position in scope (inclusive).
        region_end: Last SNP position in scope (inclusive).
        candidate_loci: Positions eligible to be a breakpoint. Strictly
            interior positions are kept; `region_start`/`region_end` and
            anything outside them are dropped. See
            :func:`generate_filter_candidates` for the default candidate
            source, or pass `cov.loci` for an exact-over-every-SNP search.
        min_size: Minimum SNPs per block.
        max_size: Maximum SNPs per block.
        max_k: Solve for every block count from 1 up to this many (capped at
            the number of available meta-nodes).
        thr_r2: Drop pairs with r^2 below this threshold before optimizing
            (mirrors `snp_ldsplit()`'s `thr_r2`: ignores noise so the cost
            curve isn't inflated by near-zero correlations).
        max_r2: Forbid any candidate cut that would separate a pair whose
            r^2 exceeds this (mirrors `snp_ldsplit()`'s `max_r2`).
        min_size_bp: Minimum physical (bp) width per block. `None` (default)
            means no minimum. A block must satisfy this *and* `min_size`.
        max_size_bp: Maximum physical (bp) width per block. `None` (default)
            means no maximum. A block must satisfy this *and* `max_size`.
            Physical-distance analog of `snp_ldsplit()`'s `pos_scaled`
            (genetic-distance) constraint -- SNP-count bounds alone give
            wildly different physical block sizes across variable-density
            regions.

    Returns:
        One :class:`DPPartition` per achievable K (some K may have no
        feasible solution given the size constraints and are omitted).
    """
    _validate_args(min_size, max_size, max_k, min_size_bp, max_size_bp)

    loci_mask = (cov.loci >= region_start) & (cov.loci <= region_end)
    loci = cov.loci[loci_mask]
    if loci.size == 0:
        raise ValueError(f"No covariance loci within [{region_start}, {region_end}]")

    pair_mask = (
        (cov.i_pos >= region_start)
        & (cov.i_pos <= region_end)
        & (cov.j_pos >= region_start)
        & (cov.j_pos <= region_end)
    )
    i_pos = cov.i_pos[pair_mask]
    j_pos = cov.j_pos[pair_mask]
    r2 = cov.r2[pair_mask]
    if thr_r2 > 0.0:
        keep = r2 >= thr_r2
        i_pos, j_pos, r2 = i_pos[keep], j_pos[keep], r2[keep]

    high = r2 > max_r2 if max_r2 < 1.0 else None
    cuts = _cut_indices(
        loci,
        candidate_loci,
        region_start,
        region_end,
        None if high is None else (i_pos[high], j_pos[high], r2[high]),
        max_r2,
    )
    # Meta-node of each pair endpoint, looked up by position: equivalent to
    # searchsorted(cuts, searchsorted(loci, pos)) for pos in loci.
    W = np.zeros((cuts.shape[0], cuts.shape[0]), dtype=np.float64)
    _add_pairs_to_weights(W, loci[cuts], i_pos, j_pos, r2)
    return _solve(
        W, cuts, loci, min_size, max_size, max_k, min_size_bp, max_size_bp
    )


def optimal_partitions_from_files(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    region_start: int,
    region_end: int,
    candidate_loci: Sequence[int] | None,
    min_size: int,
    max_size: int,
    max_k: int,
    thr_r2: float = 0.0,
    max_r2: float = 1.0,
    min_size_bp: int | None = None,
    max_size_bp: int | None = None,
) -> list[DPPartition]:
    """:func:`optimal_partitions` streamed from the covariance partitions.

    Never materializes the chromosome's pairs: one index-only pass reads loci
    and diagonals, then each partition's owned rows are normalized and added
    straight into the ``n_meta x n_meta`` weight matrix. Peak memory is one
    row chunk plus one n_meta x n_meta float64 matrix (W, reused for the
    DP's suffix sums and block costs), instead of
    every pair (~150-215 bytes each through
    :func:`~ldetect_lite._util.covariance_array.load_chromosome_covariance`).

    Results are bitwise identical to ``optimal_partitions(
    load_chromosome_covariance(name, store, partitions, region_start,
    region_end), region_start, region_end, ...)``: the pairs, their r2 values
    and the order they are accumulated in are the same.

    Args:
        name, store, partitions: The chromosome's covariance partitions, as
            for :func:`~ldetect_lite._util.covariance_array.load_chromosome_covariance`.
        region_start, region_end: First/last SNP position in scope (the
            covariance load range).
        candidate_loci: As for :func:`optimal_partitions`; ``None`` allows a
            cut at every locus.
        Other arguments: as for :func:`optimal_partitions`.
    """
    _validate_args(min_size, max_size, max_k, min_size_bp, max_size_bp)
    index = read_owned_index(name, store, partitions, region_start, region_end)
    if index.loci.size == 0:
        raise ValueError(f"No covariance loci within [{region_start}, {region_end}]")

    def pairs() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        for chunk in iter_owned_pair_chunks(
            name, store, partitions, region_start, region_end,
            index.diag_pos, index.diag_val,
        ):
            i_pos, j_pos, r2 = chunk.i_pos, chunk.j_pos, chunk.r2
            if thr_r2 > 0.0:
                keep = r2 >= thr_r2
                i_pos, j_pos, r2 = i_pos[keep], j_pos[keep], r2[keep]
            yield chunk.loci, i_pos, j_pos, r2

    def candidates(loci: np.ndarray) -> Sequence[int] | np.ndarray:
        return loci if candidate_loci is None else candidate_loci

    high: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if max_r2 < 1.0:
        # The max_r2 constraint removes candidates, so it has to be known
        # before the weight matrix's meta-nodes are fixed: one extra pass
        # collects the (rare) strong pairs and the exact loci.
        loci_chunks: list[np.ndarray] = []
        hi_i: list[np.ndarray] = []
        hi_j: list[np.ndarray] = []
        hi_r2: list[np.ndarray] = []
        for chunk_loci, i_pos, j_pos, r2 in pairs():
            loci_chunks.append(chunk_loci)
            strong = r2 > max_r2
            hi_i.append(i_pos[strong])
            hi_j.append(j_pos[strong])
            hi_r2.append(r2[strong])
        loci = np.unique(np.concatenate(loci_chunks))
        high = (np.concatenate(hi_i), np.concatenate(hi_j), np.concatenate(hi_r2))
    else:
        # Index loci are the row loci in practice (every locus has its own
        # diagonal row); the exact set comes out of the weight pass and is
        # checked below.
        loci = index.loci

    cuts = _cut_indices(
        loci, candidates(loci), region_start, region_end, high, max_r2
    )
    cut_pos = loci[cuts]
    t_weights = time.perf_counter()
    while True:
        W = np.zeros((cut_pos.size, cut_pos.size), dtype=np.float64)
        loci_chunks = []
        for chunk_loci, i_pos, j_pos, r2 in pairs():
            loci_chunks.append(chunk_loci)
            _add_pairs_to_weights(W, cut_pos, i_pos, j_pos, r2)
        exact = np.unique(np.concatenate(loci_chunks))
        exact = exact[(exact >= region_start) & (exact <= region_end)]
        if high is not None or np.array_equal(exact, loci):
            break
        # W depends only on the cut positions, so it is still valid if the
        # exact loci give the same cuts; only a changed cut set needs a redo.
        loci = exact
        cuts = _cut_indices(
            loci, candidates(loci), region_start, region_end, high, max_r2
        )
        if np.array_equal(loci[cuts], cut_pos):
            break
        log_debug("dp: row loci changed the cut set; re-accumulating weights")
        cut_pos = loci[cuts]
    log_debug(
        f"dp: weight pass {time.perf_counter() - t_weights:.1f} s "
        f"(n_meta={cut_pos.size})"
    )
    return _solve(
        W, cuts, loci, min_size, max_size, max_k, min_size_bp, max_size_bp
    )


def _validate_args(
    min_size: int,
    max_size: int,
    max_k: int,
    min_size_bp: int | None,
    max_size_bp: int | None,
) -> None:
    if min_size < 1:
        raise ValueError("min_size must be >= 1")
    if max_size < min_size:
        raise ValueError("max_size must be >= min_size")
    if max_k < 1:
        raise ValueError("max_k must be >= 1")
    if min_size_bp is not None and min_size_bp < 0:
        raise ValueError("min_size_bp must be >= 0")
    if (
        min_size_bp is not None
        and max_size_bp is not None
        and max_size_bp < min_size_bp
    ):
        raise ValueError("max_size_bp must be >= min_size_bp")


def _cut_indices(
    loci: np.ndarray,
    candidate_loci: Sequence[int] | np.ndarray,
    region_start: int,
    region_end: int,
    high: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    max_r2: float,
) -> np.ndarray:
    """Meta-node end indices into `loci`: valid candidates plus the last locus.

    `high` holds the pairs with r2 > `max_r2` (positions and r2), or None
    when the constraint is off.
    """
    cand_arr = np.array(sorted({int(c) for c in candidate_loci}), dtype=np.int64)
    cand_arr = cand_arr[(cand_arr > region_start) & (cand_arr < region_end)]
    candidate_idx = np.searchsorted(loci, cand_arr)
    in_bounds = candidate_idx < loci.size
    matches = np.zeros_like(in_bounds)
    matches[in_bounds] = loci[candidate_idx[in_bounds]] == cand_arr[in_bounds]
    candidate_idx = np.unique(candidate_idx[matches])

    if high is not None and candidate_idx.size:
        hi_i, hi_j, hi_r2 = high
        candidate_idx = _apply_max_r2_constraint(
            candidate_idx,
            np.searchsorted(loci, hi_i),
            np.searchsorted(loci, hi_j),
            hi_r2,
            max_r2,
        )
    return np.unique(np.concatenate([candidate_idx, [loci.size - 1]]))


def _add_pairs_to_weights(
    W: np.ndarray,
    cut_pos: np.ndarray,
    i_pos: np.ndarray,
    j_pos: np.ndarray,
    r2: np.ndarray,
) -> None:
    """Add pair weights into the upper-triangular meta-node matrix `W`.

    Pairs whose endpoints share a meta-node are dropped: no candidate cut
    separates them, so they never contribute to any partition's cost.
    `np.add.at` accumulates sequentially in input order, so feeding the pairs
    in chunks gives exactly the same sums as one call.
    """
    t1 = np.searchsorted(cut_pos, i_pos, side="left")
    t2 = np.searchsorted(cut_pos, j_pos, side="left")
    cross = t1 != t2
    if not np.any(cross):
        return
    a = np.minimum(t1[cross], t2[cross])
    b = np.maximum(t1[cross], t2[cross])
    np.add.at(W, (a, b), r2[cross])


def _solve(
    W: np.ndarray,
    cuts: np.ndarray,
    loci: np.ndarray,
    min_size: int,
    max_size: int,
    max_k: int,
    min_size_bp: int | None,
    max_size_bp: int | None,
) -> list[DPPartition]:
    """Solve the DP from the strictly upper-triangular weight matrix W, which
    is overwritten: its upper triangle becomes the suffix sums L and its lower
    triangle the block costs E (transposed), so the solve needs one
    n_meta x n_meta float64 matrix plus the (max_k + 1) x n_meta tables."""
    starts = _block_starts(cuts)
    n_meta = cuts.shape[0]
    max_k_eff = min(max_k, n_meta)

    start_bp = loci[starts].astype(np.int64)
    end_bp = loci[cuts].astype(np.int64)
    min_size_bp_eff = 0 if min_size_bp is None else min_size_bp
    max_size_bp_eff = _NO_BP_LIMIT if max_size_bp is None else max_size_bp

    t0 = time.perf_counter()
    _suffix_sums_inplace(W)
    t1 = time.perf_counter()
    first_row = _compute_E_inplace(
        W, starts, cuts, min_size, max_size,
        start_bp, end_bp, min_size_bp_eff, max_size_bp_eff,
    )
    t2 = time.perf_counter()
    C, best_start = _dp(W, first_row, max_k_eff)
    log_debug(
        f"dp: suffix sums {t1 - t0:.1f} s, block costs {t2 - t1:.1f} s, "
        f"recurrence {time.perf_counter() - t2:.1f} s (n_meta={n_meta}, "
        f"max_k={max_k_eff})"
    )

    results: list[DPPartition] = []
    for k in range(1, max_k_eff + 1):
        cost = C[k, n_meta - 1]
        if not np.isfinite(cost):
            continue
        interior = _reconstruct(k, best_start, cuts, loci)
        if interior is None:
            continue
        results.append(DPPartition(n_block=k, cost=float(cost), loci=interior))
    return results
