"""Tests for array-backed local search."""

from __future__ import annotations

import decimal
from pathlib import Path

import numpy as np
import pytest

from ldetect_lite._util.covariance_array import (
    CovariancePartition,
    load_chromosome_covariance,
    local_search_partition,
)
from ldetect_lite.io.covariance_hdf5 import write_covariance_partition_hdf5
from ldetect_lite.io.partitions import CovarianceStore
from ldetect_lite.local_search import (
    DenseLocalSearchAccumulator,
    LocalSearch,
    _FirstSeenPairFilter,
    _iter_hdf5_canonical_segment_rows,
    _materialize_canonical_row_stream,
    _open_hdf5_reader_pool,
    _PositionIndex,
    _segment_rows_from_hdf5_partitions,
    local_search_hdf5_partition,
)
from ldetect_lite.metric import Metric
from tests._partition_fixtures import (
    divergent_overlap_partitions,
    first_write_wins_pair_value,
)
from tests._partition_fixtures import (
    make_custom_partitioned_store as _make_custom_partitioned_store,
)


def _make_store(
    tmp_path: Path,
    loci: list[int],
    r2_by_pair: dict[tuple[int, int], float],
    compact: bool = False,
) -> CovarianceStore:
    root = tmp_path / "cov"
    chrom_dir = root / "chr1"
    chrom_dir.mkdir(parents=True)
    (root / "chr1_partitions.txt").write_text(f"{loci[0]} {loci[-1]}\n")

    rows: list[tuple[int, int, float]] = []
    for i, pos_i in enumerate(loci):
        for pos_j in loci[i:]:
            r2 = 1.0 if pos_i == pos_j else r2_by_pair.get((pos_i, pos_j), 0.0)
            rows.append((pos_i, pos_j, float(np.sqrt(r2))))

    output = {
        "i_pos": np.array([r[0] for r in rows], dtype=np.int32),
        "j_pos": np.array([r[1] for r in rows], dtype=np.int32),
        "shrink_ld": np.array([r[2] for r in rows]),
    }
    if not compact:
        output.update(
            {
                "i_gpos": np.zeros(len(rows)),
                "j_gpos": np.zeros(len(rows)),
                "naive_ld": np.array([r[2] for r in rows]),
                "i_id": np.array([f"snp{r[0]}" for r in rows]),
                "j_id": np.array([f"snp{r[1]}" for r in rows]),
            }
        )
    write_covariance_partition_hdf5(
        chrom_dir / f"chr1.{loci[0]}.{loci[-1]}.h5",
        i_pos=output["i_pos"],
        j_pos=output["j_pos"],
        shrink_ld=output["shrink_ld"],
        naive_ld=output.get("naive_ld"),
        i_gpos=output.get("i_gpos"),
        j_gpos=output.get("j_gpos"),
        i_id=output.get("i_id"),
        j_id=output.get("j_id"),
    )
    return CovarianceStore(root=root)


def _make_partitioned_store(
    tmp_path: Path,
    loci: list[int],
    partitions: list[tuple[int, int]],
    r2_by_pair: dict[tuple[int, int], float],
    compact: bool = False,
) -> CovarianceStore:
    root = tmp_path / "cov"
    chrom_dir = root / "chr1"
    chrom_dir.mkdir(parents=True)
    with (root / "chr1_partitions.txt").open("w") as f:
        for start, end in partitions:
            f.write(f"{start} {end}\n")

    for start, end in partitions:
        partition_loci = [locus for locus in loci if start <= locus <= end]
        rows: list[tuple[int, int, float]] = []
        for i, pos_i in enumerate(partition_loci):
            for pos_j in partition_loci[i:]:
                r2 = 1.0 if pos_i == pos_j else r2_by_pair.get((pos_i, pos_j), 0.0)
                rows.append((pos_i, pos_j, float(np.sqrt(r2))))

        output = {
            "i_pos": np.array([r[0] for r in rows], dtype=np.int64),
            "j_pos": np.array([r[1] for r in rows], dtype=np.int64),
            "shrink_ld": np.array([r[2] for r in rows]),
        }
        if not compact:
            output.update(
                {
                    "i_gpos": np.zeros(len(rows)),
                    "j_gpos": np.zeros(len(rows)),
                    "naive_ld": np.array([r[2] for r in rows]),
                    "i_id": np.array([f"snp{r[0]}" for r in rows]),
                    "j_id": np.array([f"snp{r[1]}" for r in rows]),
                }
            )
        write_covariance_partition_hdf5(
            chrom_dir / f"chr1.{start}.{end}.h5",
            i_pos=output["i_pos"],
            j_pos=output["j_pos"],
            shrink_ld=output["shrink_ld"],
            naive_ld=output.get("naive_ld"),
            i_gpos=output.get("i_gpos"),
            j_gpos=output.get("j_gpos"),
            i_id=output.get("i_id"),
            j_id=output.get("j_id"),
        )
    return CovarianceStore(root=root)


def _metric(
    store: CovarianceStore,
    breakpoints: list[int],
    first: int = 100,
    last: int = 500,
) -> dict:
    return Metric("chr1", store, breakpoints, first, last).calc_metric()


def _search(
    store: CovarianceStore,
    breakpoints: list[int],
    idx: int,
    start: int,
    stop: int,
    *,
    use_decimal: bool,
    first: int = 100,
    last: int = 500,
) -> tuple[int | None, dict | None]:
    metric = _metric(store, breakpoints, first, last)
    search = LocalSearch(
        "chr1",
        start,
        stop,
        idx,
        breakpoints,
        metric["sum"],
        metric["N_zero"],
        store,
        use_decimal=use_decimal,
    )
    return search.search()


def _assert_searches_match(
    store: CovarianceStore,
    breakpoints: list[int],
    idx: int,
    start: int,
    stop: int,
    first: int = 100,
    last: int = 500,
) -> tuple[int | None, dict | None]:
    fast_bp, fast_metric = _search(
        store, breakpoints, idx, start, stop, use_decimal=False, first=first, last=last
    )
    legacy_bp, legacy_metric = _search(
        store, breakpoints, idx, start, stop, use_decimal=True, first=first, last=last
    )

    assert fast_bp == legacy_bp
    if legacy_metric is None:
        assert fast_metric is None
    else:
        assert fast_metric is not None
        assert fast_metric["sum"] == pytest.approx(float(legacy_metric["sum"]))
        assert fast_metric["N_zero"] == float(legacy_metric["N_zero"])
    return fast_bp, fast_metric


def _assert_precompute_matches_legacy(
    store: CovarianceStore,
    breakpoints: list[int],
    idx: int,
    start: int,
    stop: int,
    first: int,
    last: int,
) -> None:
    metric = _metric(store, breakpoints, first, last)
    fast = LocalSearch(
        "chr1",
        start,
        stop,
        idx,
        breakpoints,
        metric["sum"],
        metric["N_zero"],
        store,
        use_decimal=False,
    )
    legacy = LocalSearch(
        "chr1",
        start,
        stop,
        idx,
        breakpoints,
        metric["sum"],
        metric["N_zero"],
        store,
        use_decimal=True,
    )

    fast.init_search()
    legacy.init_search()

    assert fast._array_loci is not None
    assert fast._array_sum_vert is not None
    assert fast._array_sum_horiz is not None
    assert fast.precomputed["locus_list"] == legacy.precomputed["locus_list"]
    for offset, locus in enumerate(fast.precomputed["locus_list"]):
        legacy_data = legacy.precomputed["data"].get(
            locus, {"sum_vert": 0.0, "sum_horiz": 0.0}
        )
        assert fast._array_sum_vert[offset] == pytest.approx(
            float(legacy_data["sum_vert"])
        )
        assert fast._array_sum_horiz[offset] == pytest.approx(
            float(legacy_data["sum_horiz"])
        )


def test_local_search_partition_canonicalizes_rows_exactly() -> None:
    partition = CovariancePartition(
        start=100,
        end=400,
        i_pos=np.array([300, 100, 200, 100, 200, 400], dtype=np.int64),
        j_pos=np.array([100, 100, 100, 300, 200, 400], dtype=np.int64),
        shrink_ld=np.array([0.3, 1.0, 0.5, 0.9, 1.2, 0.0]),
    )

    canonical = local_search_partition(partition)

    np.testing.assert_array_equal(
        canonical.lo, np.array([100, 100, 100, 200, 400], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        canonical.hi, np.array([100, 200, 300, 200, 400], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        canonical.shrink_ld, np.array([1.0, 0.5, 0.3, 1.2, 0.0])
    )
    np.testing.assert_array_equal(
        canonical.diag_pos, np.array([100, 200, 400], dtype=np.int32)
    )
    np.testing.assert_array_equal(canonical.diag_val, np.array([1.0, 1.2, 0.0]))
    np.testing.assert_array_equal(
        canonical.loci, np.array([100, 200, 400], dtype=np.int64)
    )
    assert canonical.source_row_count == 6


def test_local_search_matches_legacy_with_duplicate_pairs(
    tmp_path: Path,
) -> None:
    rows = [
        (100, 100, 1.0),
        (200, 200, 1.0),
        (300, 300, 1.0),
        (400, 400, 1.0),
        (500, 500, 1.0),
        (300, 100, 0.6),
        (100, 300, 0.9),
        (200, 400, 0.7),
        (300, 500, 0.8),
    ]
    store = _make_custom_partitioned_store(tmp_path, {(100, 500): rows})

    bp, metric = _assert_searches_match(store, [200, 400], 0, 100, 400)

    assert bp is None or 100 <= bp <= 400
    assert metric is not None


def test_local_search_matches_legacy_with_cross_partition_duplicate_pairs(
    tmp_path: Path,
) -> None:
    # Same scenario used to test matrix_analysis/metric overlap resolution;
    # see tests/_partition_fixtures.py::divergent_overlap_partitions.
    partitions = divergent_overlap_partitions()
    store = _make_custom_partitioned_store(tmp_path, partitions)

    _assert_precompute_matches_legacy(
        store,
        [200, 400],
        0,
        100,
        400,
        first=100,
        last=500,
    )
    assert first_write_wins_pair_value(partitions, 200, 400) == pytest.approx(0.7)


def test_hdf5_precompute_matches_legacy_with_duplicate_pairs(
    tmp_path: Path,
) -> None:
    partitions = {
        (100, 500): [
            (100, 100, 1.0),
            (200, 200, 1.0),
            (300, 300, 1.0),
            (400, 400, 1.0),
            (500, 500, 0.0),
            (100, 300, 0.8),
            (200, 400, 0.7),
            (300, 500, 0.6),
        ],
        (200, 600): [
            (200, 200, 1.0),
            (300, 300, 1.0),
            (400, 400, 1.0),
            (500, 500, 1.0),
            (600, 600, 1.0),
            (100, 300, 0.1),
            (400, 200, 0.2),
            (300, 500, 0.9),
        ],
        (400, 700): [
            (400, 400, 1.0),
            (600, 600, 1.0),
            (700, 700, 1.0),
            (400, 600, 0.5),
            (600, 700, 0.4),
        ],
    }
    store = _make_custom_partitioned_store(tmp_path, partitions)

    _assert_precompute_matches_legacy(
        store,
        [300, 500, 650],
        1,
        300,
        650,
        first=100,
        last=700,
    )
    bp, metric = _assert_searches_match(
        store,
        [300, 500, 650],
        1,
        300,
        650,
        first=100,
        last=700,
    )
    assert bp is None or 300 <= bp <= 650
    assert metric is not None


def test_hdf5_segment_stream_preserves_first_partition_duplicate_pair(
    tmp_path: Path,
) -> None:
    partitions = {
        (100, 400): [
            (100, 100, 1.0),
            (200, 200, 1.0),
            (300, 300, 1.0),
            (400, 400, 1.0),
            (200, 400, 0.7),
        ],
        (200, 500): [
            (200, 200, 1.0),
            (300, 300, 1.0),
            (400, 400, 1.0),
            (500, 500, 1.0),
            (400, 200, 0.2),
            (300, 500, 0.8),
        ],
    }
    store = _make_custom_partitioned_store(tmp_path, partitions)
    hdf5_partitions = [
        local_search_hdf5_partition("chr1", store, start, end)
        for start, end in partitions
    ]

    lo, hi, shrink = _segment_rows_from_hdf5_partitions(
        hdf5_partitions,
        active_min_lo=100,
        lo_min=100,
        lo_max=500,
        chunk_rows=2,
    )

    duplicate_idx = np.flatnonzero((lo == 200) & (hi == 400))
    assert duplicate_idx.size == 1
    assert shrink[int(duplicate_idx[0])] == pytest.approx(0.7)


def test_hdf5_segment_stream_matches_with_reader_pool_reuse(tmp_path: Path) -> None:
    partitions = {
        (100, 400): [
            (100, 100, 1.0),
            (200, 200, 1.0),
            (300, 300, 1.0),
            (400, 400, 1.0),
            (200, 400, 0.7),
        ],
        (200, 500): [
            (200, 200, 1.0),
            (300, 300, 1.0),
            (400, 400, 1.0),
            (500, 500, 1.0),
            (400, 200, 0.2),
            (300, 500, 0.8),
        ],
    }
    store = _make_custom_partitioned_store(tmp_path, partitions)
    hdf5_partitions = [
        local_search_hdf5_partition("chr1", store, start, end)
        for start, end in partitions
    ]

    baseline = _segment_rows_from_hdf5_partitions(
        hdf5_partitions,
        active_min_lo=100,
        lo_min=100,
        lo_max=500,
        chunk_rows=2,
    )
    with _open_hdf5_reader_pool(tuple(hdf5_partitions)) as readers_by_partition:
        pooled = _materialize_canonical_row_stream(
            _iter_hdf5_canonical_segment_rows(
                hdf5_partitions,
                active_min_lo=100,
                lo_min=100,
                lo_max=500,
                chunk_rows=2,
                readers_by_partition=readers_by_partition,
            )
        )

    for pooled_values, baseline_values in zip(pooled, baseline):
        np.testing.assert_array_equal(pooled_values, baseline_values)


def test_first_seen_pair_filter_uses_seen_rows_across_chunks() -> None:
    pairs = _FirstSeenPairFilter()
    first_lo = np.array([100, 100, 100, 200], dtype=np.int32)
    first_hi = np.array([100, 200, 300, 200], dtype=np.int32)
    second_lo = np.array([100, 100, 100, 200, 200], dtype=np.int32)
    second_hi = np.array([200, 300, 400, 200, 500], dtype=np.int32)

    np.testing.assert_array_equal(
        pairs.mask(first_lo, first_hi),
        np.array([True, True, True, True]),
    )
    np.testing.assert_array_equal(
        pairs.mask(second_lo, second_hi),
        np.array([False, False, True, False, True]),
    )
    # Pairs kept from the second chunk are remembered too.
    np.testing.assert_array_equal(
        pairs.mask(
            np.array([100, 200, 300], dtype=np.int32),
            np.array([400, 500, 300], dtype=np.int32),
        ),
        np.array([False, False, True]),
    )


@pytest.mark.parametrize("wide_chunk", [None, 0, 2])
def test_first_seen_pair_filter_matches_set_reference(
    wide_chunk: int | None,
) -> None:
    """Random unsorted chunks, optionally with positions past 32 bits."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        pairs = _FirstSeenPairFilter()
        reference: set[tuple[int, int]] = set()
        for chunk_index in range(5):
            lo = rng.integers(0, 40, 150)
            hi = lo + rng.integers(0, 40, 150)
            if chunk_index == wide_chunk:
                lo = lo + (1 << 33)
                hi = hi + (1 << 33)
            unique = np.unique(np.stack([lo, hi], axis=1), axis=0)
            unique = unique[rng.permutation(unique.shape[0])]
            lo, hi = unique[:, 0], unique[:, 1]
            if wide_chunk is None:
                lo, hi = lo.astype(np.int32), hi.astype(np.int32)

            expected = np.array(
                [
                    (a, b) not in reference
                    for a, b in zip(lo.tolist(), hi.tolist(), strict=True)
                ],
                dtype=bool,
            )
            np.testing.assert_array_equal(pairs.mask(lo, hi), expected)
            reference.update(zip(lo.tolist(), hi.tolist(), strict=True))


def test_first_seen_pair_filter_remember_from_skips_unreachable_pairs() -> None:
    pairs = _FirstSeenPairFilter()
    lo = np.array([10, 20, 30], dtype=np.int32)
    hi = np.array([15, 25, 35], dtype=np.int32)

    np.testing.assert_array_equal(
        pairs.mask(lo, hi, remember_from=20), np.ones(3, dtype=bool)
    )
    # (10, 15) was below remember_from, so it was not remembered.
    np.testing.assert_array_equal(pairs.mask(lo, hi), np.array([True, False, False]))


@pytest.mark.parametrize("offset", [0, 1 << 33])
def test_first_seen_pair_filter_forget_below_drops_only_lower_pairs(
    offset: int,
) -> None:
    pairs = _FirstSeenPairFilter()
    lo = np.array([10, 20, 20, 30], dtype=np.int64) + offset
    hi = np.array([15, 25, 40, 30], dtype=np.int64) + offset
    pairs.mask(lo, hi)

    pairs.forget_below(20 + offset)

    # (10, 15) was forgotten, so it is kept again; the rest are still seen.
    np.testing.assert_array_equal(
        pairs.mask(lo, hi), np.array([True, False, False, False])
    )
    pairs.forget_below(np.iinfo(np.int64).max)
    np.testing.assert_array_equal(pairs.mask(lo, hi), np.ones(4, dtype=bool))


@pytest.mark.parametrize(
    "positions",
    [
        np.array([5, 9, 10, 40, 41], dtype=np.int32),  # dense table
        np.array([5, 9, 1 << 30], dtype=np.int64),  # span too wide
        np.array([5, 9, 9, 40], dtype=np.int64),  # not strictly increasing
        np.array([], dtype=np.int64),
    ],
)
def test_position_index_matches_searchsorted(positions: np.ndarray) -> None:
    values = np.array([0, 5, 6, 9, 10, 39, 40, 41, 42, 1 << 30, -3], dtype=np.int64)
    index, found = _PositionIndex(positions).lookup(values)

    if positions.size:
        expected_index = np.searchsorted(positions, values)
        safe = np.minimum(expected_index, positions.size - 1)
        expected_found = (expected_index < positions.size) & (positions[safe] == values)
    else:
        expected_index = np.zeros(values.size, dtype=np.int64)
        expected_found = np.zeros(values.size, dtype=bool)
    np.testing.assert_array_equal(found, expected_found)
    np.testing.assert_array_equal(index[found], expected_index[expected_found])


def test_dense_local_search_accumulator_sums_known_loci() -> None:
    accumulator = DenseLocalSearchAccumulator(np.array([100, 200, 300]))

    accumulator.add_vertical(
        np.array([100, 200, 200, 400]),
        np.array([1.0, 2.0, 3.0, 4.0]),
    )
    accumulator.add_horizontal(
        np.array([300, 100, 300, 500]),
        np.array([5.0, 7.0, 11.0, 13.0]),
    )

    np.testing.assert_allclose(accumulator.sum_vert, np.array([1.0, 5.0, 0.0]))
    np.testing.assert_allclose(accumulator.sum_horiz, np.array([7.0, 0.0, 16.0]))


def test_dense_local_search_accumulator_empty_chunks_are_noops() -> None:
    accumulator = DenseLocalSearchAccumulator(np.array([100, 200, 300]))

    accumulator.add_vertical(np.array([], dtype=np.int32), np.array([], dtype=float))
    accumulator.add_horizontal(np.array([400, 500]), np.array([1.0, 2.0]))

    np.testing.assert_allclose(accumulator.sum_vert, np.zeros(3))
    np.testing.assert_allclose(accumulator.sum_horiz, np.zeros(3))


def test_array_local_search_keeps_unchanged_breakpoint(tmp_path: Path) -> None:
    loci = [100, 200, 300, 400, 500]
    store = _make_store(tmp_path, loci, {})

    bp, metric = _assert_searches_match(store, [200, 400], 0, 100, 400)

    assert bp is None
    assert metric is not None


def test_array_local_search_matches_legacy_move_left(tmp_path: Path) -> None:
    loci = [100, 200, 300, 400, 500]
    r2 = {(300, 400): 1.0}
    store = _make_store(tmp_path, loci, r2)

    bp, _ = _assert_searches_match(store, [200, 400], 1, 200, 500)

    assert bp is not None
    assert bp < 400


def test_array_local_search_matches_legacy_move_right(tmp_path: Path) -> None:
    loci = [100, 200, 300, 400, 500]
    r2 = {
        (100, 200): 1.0,
        (100, 300): 1.0,
        (200, 300): 1.0,
        (400, 500): 1.0,
    }
    store = _make_store(tmp_path, loci, r2)

    bp, _ = _assert_searches_match(store, [200, 400], 0, 100, 400)

    assert bp is not None
    assert bp > 200


def test_array_local_search_matches_legacy_with_neighbor_bounds(
    tmp_path: Path,
) -> None:
    loci = [100, 200, 300, 400, 500]
    store = _make_store(tmp_path, loci, {})

    bp, _ = _assert_searches_match(store, [200, 300, 400], 1, 200, 400)

    assert bp is None or 200 <= bp <= 400


def test_local_search_matches_legacy_across_multiple_partitions(
    tmp_path: Path,
) -> None:
    loci = [100, 200, 300, 400, 500, 600, 700, 800, 900]
    partitions = [(100, 400), (300, 700), (600, 900)]
    r2 = {
        (300, 500): 0.2,
        (400, 500): 0.7,
        (500, 600): 0.5,
        (600, 700): 0.3,
    }
    store = _make_partitioned_store(tmp_path, loci, partitions, r2)

    bp, metric = _assert_searches_match(
        store,
        [300, 600, 800],
        1,
        400,
        750,
        first=100,
        last=900,
    )

    assert bp is None or 400 <= bp <= 750
    assert metric is not None

    _assert_precompute_matches_legacy(
        store,
        [300, 600, 800],
        1,
        400,
        750,
        first=100,
        last=900,
    )


def test_float_local_search_uses_array_path_for_multiple_partitions(
    tmp_path: Path,
) -> None:
    loci = [100, 200, 300, 400, 500, 600, 700, 800, 900]
    partitions = [(100, 400), (300, 700), (600, 900)]
    store = _make_partitioned_store(tmp_path, loci, partitions, {})
    metric = _metric(store, [300, 600, 800], 100, 900)
    search = LocalSearch(
        "chr1",
        400,
        750,
        1,
        [300, 600, 800],
        metric["sum"],
        metric["N_zero"],
        store,
        use_decimal=False,
    )

    search.init_search()

    assert search._array_loci is not None
    assert len(search.precomputed["locus_list"]) > 0
    assert search.precompute_stats.candidate_rows > 0
    assert search.precompute_stats.eligible_rows > 0
    assert search.precompute_stats.active_rows_peak > 0
    assert search.precompute_stats.segments > 0


def test_array_local_search_matches_legacy_across_compact_partitions(
    tmp_path: Path,
) -> None:
    loci = [100, 200, 300, 400, 500, 600, 700, 800, 900]
    partitions = [(100, 400), (300, 700), (600, 900)]
    r2 = {
        (300, 500): 0.2,
        (400, 500): 0.7,
        (500, 600): 0.5,
        (600, 700): 0.3,
    }
    store = _make_partitioned_store(tmp_path, loci, partitions, r2, compact=True)

    bp, metric = _assert_searches_match(
        store,
        [300, 600, 800],
        1,
        400,
        750,
        first=100,
        last=900,
    )

    assert bp is None or 400 <= bp <= 750
    assert metric is not None


def test_cached_array_local_search_does_not_reload_partitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ldetect_lite.local_search as local_search_mod

    loci = [100, 200, 300, 400, 500, 600, 700, 800, 900]
    partitions = [(100, 400), (300, 700), (600, 900)]
    store = _make_partitioned_store(tmp_path, loci, partitions, {(400, 500): 0.7})
    metric = _metric(store, [300, 600, 800], 100, 900)
    cache = load_chromosome_covariance("chr1", store, partitions, 100, 900)

    def fail_reload(*args, **kwargs):
        raise AssertionError("cached local search should not reload covariance arrays")

    monkeypatch.setattr(local_search_mod, "load_covariance_arrays", fail_reload)

    search = LocalSearch(
        "chr1",
        400,
        750,
        1,
        [300, 600, 800],
        metric["sum"],
        metric["N_zero"],
        store,
        covariance_cache=cache,
    )

    bp, search_metric = search.search()

    assert bp is None or 400 <= bp <= 750
    assert search_metric is not None


def test_local_search_fallback_accepts_compact_partition(tmp_path: Path) -> None:
    loci = [100, 200, 300, 400, 500]
    store = _make_store(tmp_path, loci, {}, compact=True)
    metric = _metric(store, [200, 400])
    search = LocalSearch(
        "chr1",
        100,
        400,
        0,
        [200, 400],
        metric["sum"],
        metric["N_zero"],
        store,
        use_decimal=True,
    )

    bp, search_metric = search.search()

    assert bp is None
    assert search_metric is not None


def _set_precomputed_deltas(
    search: LocalSearch,
    horiz: dict[int, float],
    vert: dict[int, float],
) -> None:
    """Override a LocalSearch's precomputed per-locus deltas after init_search().

    Bypasses real covariance data entirely so the incremental sum/N_zero walk
    can be driven to exact, hand-computed values -- used to deterministically
    exercise tie-break and degenerate-N_zero edge cases that are impractical
    to hit reliably through real covariance arithmetic.
    """
    if search.use_decimal:
        for loc, h in horiz.items():
            search.precomputed["data"][loc] = {
                "sum_horiz": decimal.Decimal(str(h)),
                "sum_vert": decimal.Decimal(str(vert[loc])),
            }
    else:
        assert search._array_loci is not None
        index_by_locus = {loc: i for i, loc in enumerate(search._array_loci.tolist())}
        for loc, h in horiz.items():
            i = index_by_locus[loc]
            search._array_sum_horiz[i] = h
            search._array_sum_vert[i] = vert[loc]


def test_local_search_left_tie_prefers_closest_candidate(tmp_path: Path) -> None:
    """A chain of exact left-side ties must resolve to the closest one.

    Regression test for a bug where `min_distance_right` (the tie-break
    distance threshold) was only ever set from a right-side win and never
    refreshed after a left-side tie win. That let a later, farther-out left
    tie incorrectly override an earlier, closer one, since it was still
    compared against the stale (larger) right-side distance instead of the
    closer left candidate's own distance.

    Deltas below are hand-computed (not from real covariance data) for
    loci=[100..700], breakpoint=400, window=[100,700]:
      - Right walk visits 500, 600, 700 in order; only 700 beats the
        baseline metric (2.0), winning at distance 300 from 400.
      - Left walk visits 300, 200, 100 in order; 300 and 200 both tie
        exactly with 700's metric (0.5), at distances 100 and 200
        respectively -- both closer than 700's 300, so both pass the
        tie-break's distance check against the *stale* threshold.
      - Correct behavior: 300 (closer) wins. Buggy behavior: 200
        (farther, visited after 300) incorrectly overrides it.
    """
    loci = [100, 200, 300, 400, 500, 600, 700]
    r2 = {(a, b): 0.01 for a in loci for b in loci if a < b}
    store = _make_store(tmp_path, loci, r2)
    breakpoints = [400, 700]
    total_sum, total_n = 600.0, 1000.0

    horiz = {100: 95.0, 200: 0.0, 300: 0.0, 400: 0.0, 500: 0.6, 600: 1.8, 700: 102.1}
    vert = {100: 0.0, 200: 2.5, 300: 101.5, 400: 0.0, 500: 0.0, 600: 0.0, 700: 0.0}

    results = {}
    for use_decimal in (False, True):
        search = LocalSearch(
            "chr1",
            100,
            700,
            0,
            breakpoints,
            total_sum,
            total_n,
            store,
            use_decimal=use_decimal,
        )
        search.init_search()
        _set_precomputed_deltas(search, horiz, vert)
        bp, metric = search.search()
        results[use_decimal] = bp
        assert metric is not None
        assert float(metric["sum"]) / float(metric["N_zero"]) == pytest.approx(0.5)

    assert results[False] == 300
    assert results[True] == 300


def test_local_search_skips_nonpositive_n_zero_candidates(tmp_path: Path) -> None:
    """A candidate whose incrementally-updated N_zero is <= 0 must be skipped.

    Regression test: the array-backed search (`_search_array`) already
    guards against this (`valid = ns > 0`); the Decimal/dictionary search
    (`search()`) did not, so a position with a nonsensical negative
    denominator could produce a deceptively "better" (very negative) ratio
    and incorrectly win.

    Deltas below (loci=[100..700], breakpoint=400, window=[100,700],
    total_n=5.0) make N_zero go negative at 700 (right) and at 200/100
    (left), each paired with a numerator that would otherwise look
    attractive. 600 (N_zero=1, metric=0.5) is the only valid improvement
    over the baseline (metric=2.0) and must be the result on both paths.
    """
    loci = [100, 200, 300, 400, 500, 600, 700]
    r2 = {(a, b): 0.01 for a in loci for b in loci if a < b}
    store = _make_store(tmp_path, loci, r2)
    breakpoints = [400, 700]
    total_sum, total_n = 10.0, 5.0

    horiz = {100: 0.0, 200: 0.0, 300: 0.0, 400: 0.0, 500: 2.0, 600: 7.5, 700: 0.0}
    vert = {100: 0.0, 200: 0.0, 300: 0.0, 400: 0.0, 500: 0.0, 600: 0.0, 700: 9.5}

    for use_decimal in (False, True):
        search = LocalSearch(
            "chr1",
            100,
            700,
            0,
            breakpoints,
            total_sum,
            total_n,
            store,
            use_decimal=use_decimal,
        )
        search.init_search()
        _set_precomputed_deltas(search, horiz, vert)
        bp, metric = search.search()
        assert bp == 600
        assert metric is not None
        assert float(metric["sum"]) / float(metric["N_zero"]) == pytest.approx(0.5)


@pytest.mark.parametrize("wide_chunk", [None, 0, 2])
def test_first_seen_pair_filter_sorted_input_matches_set_reference(
    wide_chunk: int | None,
) -> None:
    """Sorted-input fast path matches the set reference across overlapping chunks."""
    rng = np.random.default_rng(19)
    for _ in range(40):
        pairs = _FirstSeenPairFilter()
        reference: set[tuple[int, int]] = set()
        for chunk_index in range(5):
            lo = rng.integers(0, 40, 150)
            hi = lo + rng.integers(0, 40, 150)
            if chunk_index == wide_chunk:
                lo = lo + (1 << 33)
                hi = hi + (1 << 33)
            unique = np.unique(np.stack([lo, hi], axis=1), axis=0)
            lo, hi = unique[:, 0], unique[:, 1]
            if wide_chunk is None:
                lo, hi = lo.astype(np.int32), hi.astype(np.int32)
            expected = np.array(
                [
                    (a, b) not in reference
                    for a, b in zip(lo.tolist(), hi.tolist(), strict=True)
                ],
                dtype=bool,
            )
            np.testing.assert_array_equal(
                pairs.mask(lo, hi, sorted_input=True), expected
            )
            reference.update(zip(lo.tolist(), hi.tolist(), strict=True))


def test_local_search_clips_hdf5_reads_to_search_window(tmp_path: Path) -> None:
    """Segments wholly outside [snp_first, snp_last] must not be read from HDF5."""
    loci = list(range(100, 1100, 100))
    r2 = {
        (a, b): 0.2 / (1 + (b - a) / 100.0)
        for i, a in enumerate(loci)
        for b in loci[i + 1 : i + 3]
    }
    partitions = [(100, 400), (300, 700), (600, 1000)]
    store = _make_partitioned_store(tmp_path, loci, partitions, r2)
    # Breakpoint 1 at 600 with neighbours at 100 and 1000; search window [500, 800]
    # excludes the first partition [100, 400] completely.
    breakpoints = [100, 600, 1000]
    hdf5_parts = tuple(
        local_search_hdf5_partition("chr1", store, start, end)
        for start, end in partitions
    )
    array_ls = LocalSearch(
        "chr1",
        500,
        800,
        1,
        breakpoints,
        10.0,
        50.0,
        store,
        use_decimal=False,
        local_search_hdf5_partitions=hdf5_parts,
    )
    legacy_ls = LocalSearch(
        "chr1",
        500,
        800,
        1,
        breakpoints,
        10.0,
        50.0,
        store,
        use_decimal=True,
    )

    array_bp, array_metric = array_ls.search()
    legacy_bp, legacy_metric = legacy_ls.search()

    assert array_bp == legacy_bp
    assert array_metric is not None and legacy_metric is not None
    assert float(array_metric["sum"]) == pytest.approx(float(legacy_metric["sum"]))
    assert array_ls.precompute_stats.hdf5_segment_partition_reads < len(partitions) * 2
    assert array_ls.precompute_stats.rows_read > 0


def test_run_hdf5_local_search_batch_matches_single_breakpoint(
    tmp_path: Path,
) -> None:
    """Partition-centric multi-breakpoint sweep matches single-breakpoint runs."""
    from ldetect_lite.local_search import run_hdf5_local_search_batch

    loci = [i * 100 for i in range(1, 16)]  # 100..1500
    r2 = {
        (a, b): 0.25 / (1 + (b - a) / 100.0)
        for i, a in enumerate(loci)
        for b in loci[i + 1 : i + 4]
    }
    partitions = [(100, 500), (400, 900), (800, 1300), (1200, 1500)]
    store = _make_partitioned_store(tmp_path, loci, partitions, r2, compact=True)
    breakpoints = [400, 800, 1200]
    metric = _metric(store, breakpoints, 100, 1500)
    tasks = [(0, 100, 600), (1, 600, 1000), (2, 1000, 1500)]

    batch_out = dict(
        run_hdf5_local_search_batch(
            "chr1",
            tasks,
            breakpoints,
            metric["sum"],
            metric["N_zero"],
            store,
        )
    )
    for idx, start, stop in tasks:
        ls = LocalSearch(
            "chr1",
            start,
            stop,
            idx,
            breakpoints,
            metric["sum"],
            metric["N_zero"],
            store,
            use_decimal=False,
        )
        ref_bp, ref_m = ls.search()
        got_bp, got_m = batch_out[idx]
        assert got_bp == (ref_bp if ref_bp is not None else breakpoints[idx])
        assert (got_m is None) == (ref_m is None)
        if got_m is not None and ref_m is not None:
            assert float(got_m["sum"]) == float(ref_m["sum"])
            assert float(got_m["N_zero"]) == float(ref_m["N_zero"])


def test_search_array_rejects_catastrophic_cancellation_negative_and_nan(
    tmp_path: Path,
) -> None:
    """Catastrophic float64 cancellation across extreme non-monotonic spikes
    (e.g. 1e237 - 1e237 -> -1e221, or inf - inf -> NaN) must not beat a real
    positive minimum."""
    store = CovarianceStore(root=tmp_path)
    loci = np.array([100, 200, 300, 400, 500, 600, 700, 800], dtype=np.int64)
    # Initial breakpoint at 500 (idx 4), right minimum at 600 (idx 5, sum drops
    # from 100 to 50). Left scan crosses a huge spike at idx 2-3 that leaves a
    # -1e221 residual at idx 1 (pos 200).
    for spike_hi, spike_lo in ((1e237, 1e237 + 1e221), (np.inf, np.inf)):
        ls = LocalSearch.__new__(LocalSearch)
        ls.breakpoints = [500]
        ls.initial_breakpoint_index = 0
        ls.snp_bottom = 100
        ls.snp_top = 800
        ls.snp_first = 100
        ls.snp_last = 800
        ls.total_sum = 100.0
        ls.total_n = 1000.0
        ls.use_decimal = False
        ls.store = store
        ls._array_loci = loci
        sum_vert = np.zeros(len(loci), dtype=np.float64)
        sum_horiz = np.zeros(len(loci), dtype=np.float64)
        # Right move to idx 5 (600): -sum_horiz[5] + sum_vert[5] = -50 -> sum=50
        sum_horiz[5] = 50.0
        # Left move across idx 3 (400) -> idx 2 (300): +spike_hi then -spike_lo
        sum_horiz[3] = spike_hi
        sum_vert[2] = spike_lo
        ls._array_sum_vert = sum_vert
        ls._array_sum_horiz = sum_horiz

        bp, details = ls._search_array()
        assert bp == 600
        assert details is not None
        assert float(details["sum"]) == pytest.approx(50.0)

