"""Tests for the DP-optimal LD-block splitter (`dp_split`)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from ldetect_lite._util.covariance_array import ChromosomeCovariance, metric_from_arrays
from ldetect_lite.dp_split import (
    DPPartition,
    generate_filter_candidates,
    optimal_partitions,
)


def _make_cov(
    loci: list[int], r2_by_pair: dict[tuple[int, int], float]
) -> ChromosomeCovariance:
    items = sorted(r2_by_pair.items())
    i_pos = np.array([pair[0] for pair, _ in items], dtype=np.int64)
    j_pos = np.array([pair[1] for pair, _ in items], dtype=np.int64)
    r2 = np.array([value for _, value in items], dtype=np.float64)
    return ChromosomeCovariance(
        loci=np.array(sorted(loci), dtype=np.int64),
        i_pos=i_pos,
        j_pos=j_pos,
        r2=r2,
        partitions=(),
        partition_arrays=(),
    )


def _block_sizes(loci: np.ndarray, bp: list[int]) -> np.ndarray:
    if not bp:
        return np.array([loci.size])
    bp_arr = np.array(sorted(bp), dtype=np.int64)
    block_ids = np.searchsorted(bp_arr, loci, side="left")
    return np.bincount(block_ids, minlength=bp_arr.size + 1)


def _feasible(loci: np.ndarray, bp: list[int], min_size: int, max_size: int) -> bool:
    sizes = _block_sizes(loci, bp)
    return bool(np.all((sizes >= min_size) & (sizes <= max_size)))


def _brute_force_best(
    cov: ChromosomeCovariance,
    candidates: list[int],
    min_size: int,
    max_size: int,
    max_k: int,
) -> dict[int, float]:
    """Exhaustively search every candidate subset and return the best cost per K."""
    best: dict[int, float] = {}
    for k in range(1, min(max_k, len(candidates) + 1) + 1):
        best_cost = None
        for combo in combinations(sorted(candidates), k - 1):
            bp = list(combo)
            if not _feasible(cov.loci, bp, min_size, max_size):
                continue
            cost = metric_from_arrays(cov, bp)["sum"]
            if best_cost is None or cost < best_cost:
                best_cost = cost
        if best_cost is not None:
            best[k] = best_cost
    return best


# A synthetic chromosome with three tightly-correlated groups and weak
# cross-group leakage. Values are asymmetric enough that each K has a unique
# optimum (no cost ties to worry about when comparing to brute force).
_LOCI = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
_R2 = {
    (10, 20): 0.9, (10, 30): 0.7, (20, 30): 0.8,
    (40, 50): 0.6, (40, 60): 0.5, (40, 70): 0.4,
    (50, 60): 0.7, (50, 70): 0.5, (60, 70): 0.6,
    (80, 90): 0.85, (80, 100): 0.6, (90, 100): 0.75,
    (30, 40): 0.05, (70, 80): 0.05, (20, 90): 0.01,
}
_CANDIDATES = [20, 30, 40, 50, 60, 70, 80, 90]


def test_dp_matches_brute_force_unconstrained() -> None:
    cov = _make_cov(_LOCI, _R2)
    results = optimal_partitions(
        cov, region_start=10, region_end=100, candidate_loci=_CANDIDATES,
        min_size=1, max_size=10, max_k=4,
    )
    expected = _brute_force_best(cov, _CANDIDATES, min_size=1, max_size=10, max_k=4)

    assert {r.n_block for r in results} == set(expected)
    for r in results:
        assert r.cost == pytest.approx(expected[r.n_block], abs=1e-9)


def test_dp_matches_brute_force_with_size_constraints() -> None:
    cov = _make_cov(_LOCI, _R2)
    min_size, max_size = 2, 4
    results = optimal_partitions(
        cov, region_start=10, region_end=100, candidate_loci=_CANDIDATES,
        min_size=min_size, max_size=max_size, max_k=5,
    )
    expected = _brute_force_best(
        cov, _CANDIDATES, min_size=min_size, max_size=max_size, max_k=5
    )

    assert {r.n_block for r in results} == set(expected)
    for r in results:
        assert r.cost == pytest.approx(expected[r.n_block], abs=1e-9)


def test_dp_respects_min_max_size_on_output() -> None:
    cov = _make_cov(_LOCI, _R2)
    min_size, max_size = 3, 4
    results = optimal_partitions(
        cov, region_start=10, region_end=100, candidate_loci=_CANDIDATES,
        min_size=min_size, max_size=max_size, max_k=5,
    )
    for r in results:
        assert _feasible(cov.loci, r.loci, min_size, max_size)


def test_dp_cost_matches_metric_from_arrays() -> None:
    cov = _make_cov(_LOCI, _R2)
    results = optimal_partitions(
        cov, region_start=10, region_end=100, candidate_loci=_CANDIDATES,
        min_size=1, max_size=10, max_k=4,
    )
    for r in results:
        assert r.cost == pytest.approx(metric_from_arrays(cov, r.loci)["sum"], abs=1e-9)


def test_dp_no_candidates_returns_single_block() -> None:
    cov = _make_cov(_LOCI, _R2)
    results = optimal_partitions(
        cov, region_start=10, region_end=100, candidate_loci=[],
        min_size=1, max_size=10, max_k=4,
    )
    assert results == [DPPartition(n_block=1, cost=0.0, loci=[])]


def test_dp_rejects_invalid_size_bounds() -> None:
    cov = _make_cov(_LOCI, _R2)
    with pytest.raises(ValueError):
        optimal_partitions(cov, 10, 100, _CANDIDATES, min_size=0, max_size=10, max_k=2)
    with pytest.raises(ValueError):
        optimal_partitions(cov, 10, 100, _CANDIDATES, min_size=5, max_size=1, max_k=2)
    with pytest.raises(ValueError):
        optimal_partitions(cov, 10, 100, _CANDIDATES, min_size=1, max_size=10, max_k=0)
    with pytest.raises(ValueError):
        optimal_partitions(
            cov, 10, 100, _CANDIDATES, min_size=1, max_size=10, max_k=2,
            min_size_bp=-1,
        )
    with pytest.raises(ValueError):
        optimal_partitions(
            cov, 10, 100, _CANDIDATES, min_size=1, max_size=10, max_k=2,
            min_size_bp=50, max_size_bp=10,
        )


def test_dp_max_size_bp_forbids_physically_wide_blocks() -> None:
    # Two tightly-packed clusters of SNPs 1Mb apart; SNP-count alone can't
    # tell them apart from a physically compact block of the same count.
    loci = [0, 10, 20, 30, 1_000_000, 1_000_010, 1_000_020, 1_000_030]
    r2 = {(0, 30): 0.5, (1_000_000, 1_000_030): 0.5, (30, 1_000_000): 0.2}
    cov = _make_cov(loci, r2)
    candidates = [30]

    unconstrained = optimal_partitions(
        cov, 0, 1_000_030, candidates, min_size=1, max_size=10, max_k=2,
    )
    assert {r.n_block for r in unconstrained} == {1, 2}

    constrained = optimal_partitions(
        cov, 0, 1_000_030, candidates, min_size=1, max_size=10, max_k=2,
        max_size_bp=500_000,
    )
    # The whole-region single block spans 1,000,030bp > 500,000bp: infeasible.
    assert {r.n_block for r in constrained} == {2}


def test_dp_min_size_bp_forbids_physically_narrow_blocks() -> None:
    loci = [0, 1, 2, 100, 101, 102]
    r2 = {(0, 2): 0.5, (100, 102): 0.5, (2, 100): 0.1}
    cov = _make_cov(loci, r2)
    candidates = [2]

    unconstrained = optimal_partitions(
        cov, 0, 102, candidates, min_size=1, max_size=10, max_k=2,
    )
    assert {r.n_block for r in unconstrained} == {1, 2}

    constrained = optimal_partitions(
        cov, 0, 102, candidates, min_size=1, max_size=10, max_k=2,
        min_size_bp=50,
    )
    # Both 2-block halves span only 2bp < 50bp: K=2 becomes infeasible.
    assert {r.n_block for r in constrained} == {1}


def test_dp_thr_r2_drops_weak_pairs() -> None:
    # A single candidate at 10; one strong and one weak pair both cross it.
    cov = _make_cov([0, 10, 20], {(0, 20): 0.5, (10, 20): 0.02})

    unfiltered = optimal_partitions(
        cov, 0, 20, [10], min_size=1, max_size=3, max_k=2, thr_r2=0.0,
    )
    filtered = optimal_partitions(
        cov, 0, 20, [10], min_size=1, max_size=3, max_k=2, thr_r2=0.1,
    )

    cost_unfiltered = next(r.cost for r in unfiltered if r.n_block == 2)
    cost_filtered = next(r.cost for r in filtered if r.n_block == 2)
    assert cost_unfiltered == pytest.approx(0.52)
    assert cost_filtered == pytest.approx(0.5)


def test_dp_max_r2_forbids_splitting_strong_pairs() -> None:
    # A single candidate at 10, with a very strong pair spanning it.
    cov = _make_cov([0, 10, 20], {(0, 20): 0.9})

    unconstrained = optimal_partitions(
        cov, 0, 20, [10], min_size=1, max_size=3, max_k=2, max_r2=1.0,
    )
    constrained = optimal_partitions(
        cov, 0, 20, [10], min_size=1, max_size=3, max_k=2, max_r2=0.5,
    )

    assert {r.n_block for r in unconstrained} == {1, 2}
    assert {r.n_block for r in constrained} == {1}


def test_generate_filter_candidates_finds_valleys() -> None:
    arr = np.ones(200) * 5.0
    arr[40:61] = 1.0 + np.abs(np.arange(21) - 10) * 0.2
    arr[140:161] = 1.0 + np.abs(np.arange(21) - 10) * 0.2
    positions = np.arange(200)

    candidates = generate_filter_candidates(arr, positions, width=5)

    assert 50 in candidates
    assert 150 in candidates


# ---------------------------------------------------------------------------
# Streaming from covariance partitions (optimal_partitions_from_files)
# ---------------------------------------------------------------------------


def _random_overlapping_store(tmp_path, seed: int = 0):
    """Three overlapping compact partitions over 90 loci with random LD.

    Overlapping partitions get independently drawn values for the pairs and
    diagonals they share (so the ownership rule decides which value wins),
    and one locus has a zero diagonal (its pairs must be dropped).
    """
    from tests._partition_fixtures import make_custom_partitioned_store

    rng = np.random.default_rng(seed)
    loci = np.sort(rng.choice(np.arange(1_000, 100_000), 90, replace=False))
    zero_diag = int(loci[37])
    bounds = [(0, 40), (30, 70), (60, 89)]
    partitions: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
    for lo_idx, hi_idx in bounds:
        rows: list[tuple[int, int, float]] = []
        for a in range(lo_idx, hi_idx + 1):
            pa = int(loci[a])
            diag = 0.0 if pa == zero_diag else float(rng.uniform(0.5, 1.0))
            rows.append((pa, pa, diag))
            for b in range(a + 1, min(a + 15, hi_idx) + 1):
                rows.append((pa, int(loci[b]), float(rng.uniform(-0.4, 0.4))))
        partitions[(int(loci[lo_idx]), int(loci[hi_idx]))] = rows
    store = make_custom_partitioned_store(tmp_path, partitions)
    return store, list(partitions), loci


def test_iter_owned_pair_chunks_matches_chromosome_load(tmp_path) -> None:
    from ldetect_lite._util.covariance_array import (
        iter_owned_pair_chunks,
        load_chromosome_covariance,
        read_owned_index,
    )

    store, parts, loci = _random_overlapping_store(tmp_path)
    first, last = int(loci[0]), int(loci[-1])
    full = load_chromosome_covariance("chr1", store, parts, first, last)
    index = read_owned_index("chr1", store, parts, first, last)
    chunks = list(
        iter_owned_pair_chunks(
            "chr1", store, parts, first, last, index.diag_pos, index.diag_val,
            chunk_rows=7,
        )
    )
    assert len(chunks) > len(parts)  # really chunked
    np.testing.assert_array_equal(np.concatenate([c.i_pos for c in chunks]), full.i_pos)
    np.testing.assert_array_equal(np.concatenate([c.j_pos for c in chunks]), full.j_pos)
    # Same values bit for bit, in the same order.
    np.testing.assert_array_equal(np.concatenate([c.r2 for c in chunks]), full.r2)
    np.testing.assert_array_equal(
        np.unique(np.concatenate([c.loci for c in chunks])), full.loci
    )
    np.testing.assert_array_equal(index.loci, full.loci)


def test_add_pairs_to_weights_is_chunk_invariant() -> None:
    from ldetect_lite.dp_split import _add_pairs_to_weights

    rng = np.random.default_rng(3)
    i_pos = np.sort(rng.integers(0, 1_000, 5_000))
    j_pos = i_pos + rng.integers(1, 200, 5_000)
    r2 = rng.random(5_000)
    cut_pos = np.array([100, 250, 400, 555, 700, 1_300])
    whole = np.zeros((6, 6))
    _add_pairs_to_weights(whole, cut_pos, i_pos, j_pos, r2)
    chunked = np.zeros((6, 6))
    for s in range(0, 5_000, 333):
        _add_pairs_to_weights(
            chunked, cut_pos, i_pos[s:s + 333], j_pos[s:s + 333], r2[s:s + 333]
        )
    np.testing.assert_array_equal(chunked, whole)


def _reference_block_costs(
    W: np.ndarray,
    starts: np.ndarray,
    cuts: np.ndarray,
    min_size: int,
    max_size: int,
    start_bp: np.ndarray,
    end_bp: np.ndarray,
    min_size_bp: int,
    max_size_bp: int,
) -> np.ndarray:
    """The two-matrix computation the in-place one replaced: L from
    np.cumsum with a zero sentinel column, then E in a separate inf matrix."""
    n = W.shape[0]
    L = np.zeros((n, n + 1))
    L[:, :n] = np.cumsum(W[:, ::-1], axis=1)[:, ::-1]
    E = np.full((n, n), np.inf)
    for j in range(n):
        running = 0.0
        for i in range(j, -1, -1):
            running += L[i, j + 1]
            size = cuts[j] - starts[i] + 1
            bp_size = end_bp[j] - start_bp[i]
            if size > max_size or bp_size > max_size_bp:
                break
            if size >= min_size and bp_size >= min_size_bp:
                E[i, j] = running
    return E


@pytest.mark.parametrize(
    "limits",
    [
        (1, 10**9, 0, 2_000_000_000),
        (4, 10**9, 0, 2_000_000_000),
        (1, 40, 0, 2_000_000_000),
        (3, 60, 2_000, 30_000),
    ],
)
def test_inplace_block_costs_match_two_matrix_computation(limits) -> None:
    from ldetect_lite.dp_split import (
        _block_starts,
        _compute_E_inplace,
        _suffix_sums_inplace,
    )

    min_size, max_size, min_size_bp, max_size_bp = limits
    rng = np.random.default_rng(11)
    n = 37
    cuts = np.sort(rng.choice(np.arange(200), n, replace=False)).astype(np.int64)
    cuts[-1] = 199
    starts = _block_starts(cuts)
    loci = np.cumsum(rng.integers(50, 900, 200)).astype(np.int64)
    start_bp, end_bp = loci[starts], loci[cuts]
    # Upper-triangular like the accumulated weights, with exact zeros mixed in.
    W = np.triu(rng.random((n, n)) * (rng.random((n, n)) > 0.3))
    expected = _reference_block_costs(
        W, starts, cuts, min_size, max_size, start_bp, end_bp,
        min_size_bp, max_size_bp,
    )
    M = W.copy()
    _suffix_sums_inplace(M)
    first_row = _compute_E_inplace(
        M, starts, cuts, min_size, max_size, start_bp, end_bp,
        min_size_bp, max_size_bp,
    )
    # E is stored transposed (M[j, i] = E[i, j]): bitwise equal where
    # defined; everything outside is infeasible.
    i, j = np.indices(M.shape)
    defined = (i <= j) & (i >= first_row[None, :])
    np.testing.assert_array_equal(M.T[defined], expected[defined])
    assert np.all(np.isinf(expected[~defined]))
    # The suffix sums above the diagonal are untouched by the cost pass.
    L = np.cumsum(W[:, ::-1], axis=1)[:, ::-1]
    above = i < j
    np.testing.assert_array_equal(M[above], L[above])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_size": 1},
        {"min_size": 6},
        {"min_size": 1, "max_size": 30},
        {"min_size": 1, "thr_r2": 0.02},
        {"min_size": 1, "max_r2": 0.08},
        {"min_size": 1, "min_size_bp": 5_000, "max_size_bp": 60_000},
    ],
)
@pytest.mark.parametrize("all_candidates", [False, True])
def test_dp_from_files_matches_in_memory(tmp_path, kwargs, all_candidates) -> None:
    from ldetect_lite._util.covariance_array import load_chromosome_covariance
    from ldetect_lite.dp_split import optimal_partitions_from_files

    store, parts, loci = _random_overlapping_store(tmp_path)
    first, last = int(loci[0]), int(loci[-1])
    candidates = None if all_candidates else [int(x) for x in loci[3:-3:4]]
    kwargs = {"max_size": loci.size, "max_k": 12, **kwargs}
    cov = load_chromosome_covariance("chr1", store, parts, first, last)

    expected = optimal_partitions(
        cov, first, last, cov.loci if candidates is None else candidates, **kwargs
    )
    got = optimal_partitions_from_files(
        "chr1", store, parts, first, last, candidates, **kwargs
    )
    assert expected  # the case is not vacuous
    # Bitwise equality: same pairs, same values, same accumulation order.
    assert [(r.n_block, r.cost, r.loci) for r in got] == [
        (r.n_block, r.cost, r.loci) for r in expected
    ]


def test_dp_from_files_resolves_divergent_overlap_like_in_memory(tmp_path) -> None:
    from ldetect_lite._util.covariance_array import load_chromosome_covariance
    from ldetect_lite.dp_split import optimal_partitions_from_files
    from tests._partition_fixtures import (
        divergent_overlap_partitions,
        make_custom_partitioned_store,
    )

    rows = divergent_overlap_partitions()
    store = make_custom_partitioned_store(tmp_path, rows)
    parts = list(rows)
    cov = load_chromosome_covariance("chr1", store, parts, 100, 500)
    kwargs = {"min_size": 1, "max_size": 5, "max_k": 5}
    expected = optimal_partitions(cov, 100, 500, [200, 300, 400], **kwargs)
    got = optimal_partitions_from_files(
        "chr1", store, parts, 100, 500, [200, 300, 400], **kwargs
    )
    assert [(r.n_block, r.cost, r.loci) for r in got] == [
        (r.n_block, r.cost, r.loci) for r in expected
    ]


def test_dp_from_files_handles_locus_seen_only_as_hi(tmp_path) -> None:
    """A locus with no diagonal row and no row of its own (only ever a pair's
    `hi`) is missing from the partition index but is a locus of the
    materialized load. The streaming path must notice and match anyway."""
    from ldetect_lite._util.covariance_array import (
        load_chromosome_covariance,
        read_owned_index,
    )
    from ldetect_lite.dp_split import optimal_partitions_from_files
    from tests._partition_fixtures import make_custom_partitioned_store

    rows = {
        (100, 600): [
            (100, 100, 1.0), (200, 200, 1.0), (300, 300, 1.0), (400, 400, 1.0),
            (100, 200, 0.6), (200, 300, 0.3), (300, 400, 0.5), (100, 400, 0.1),
            (300, 600, 0.4),  # 600: only ever a `hi`, no diagonal
        ],
    }
    store = make_custom_partitioned_store(tmp_path, rows)
    parts = list(rows)
    cov = load_chromosome_covariance("chr1", store, parts, 100, 600)
    index = read_owned_index("chr1", store, parts, 100, 600)
    assert 600 in cov.loci and 600 not in index.loci

    kwargs = {"min_size": 1, "max_size": 5, "max_k": 5}
    for candidates in ([200, 300, 400], None):
        expected = optimal_partitions(
            cov, 100, 600, cov.loci if candidates is None else candidates, **kwargs
        )
        got = optimal_partitions_from_files(
            "chr1", store, parts, 100, 600, candidates, **kwargs
        )
        assert [(r.n_block, r.cost, r.loci) for r in got] == [
            (r.n_block, r.cost, r.loci) for r in expected
        ]
