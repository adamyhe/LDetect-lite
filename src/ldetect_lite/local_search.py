"""LocalSearch: greedy local refinement of a single breakpoint position."""

from __future__ import annotations

import decimal
import math
import time
from bisect import bisect_left
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
from numba import njit

from ldetect_lite._util.binary_search import find_ge_ind, find_le_ind
from ldetect_lite._util.covariance_array import (
    ChromosomeCovariance,
    CovariancePartition,
    LocalSearchPartition,
    canonical_local_search_rows,
    load_covariance_arrays,  # noqa: F401 - kept for monkeypatch compatibility
    load_covariance_partitions,
    local_search_partition,
)
from ldetect_lite._util.logging import log_debug, log_msg
from ldetect_lite.io.covariance import (
    Matrix,
    delete_loci_smaller_than_leanest,
    read_partition_into_matrix_lean,
)
from ldetect_lite.io.covariance_hdf5 import (
    CovarianceRowChunk,
    HDF5CovariancePartitionReader,
    open_covariance_reader,
)
from ldetect_lite.io.partitions import CovarianceStore, get_final_partitions

_PREC = 50
_F = TypeVar("_F", bound=Callable[..., Any])
_numba_cache_decorator = njit(cache=True)


def _njit_cache(fn: _F) -> _F:
    """JIT-compile a local-search kernel while preserving its type for mypy."""
    return cast(_F, _numba_cache_decorator(fn))


@_njit_cache
def _scatter_add_impl(
    target: np.ndarray,
    idx: np.ndarray,
    weights: np.ndarray,
) -> None:
    """Accumulate weights into dense target indices in exact left-to-right order."""
    n = idx.shape[0]
    for k in range(n):
        target[idx[k]] += weights[k]


@_njit_cache
def _first_seen_sorted_u64_impl(seen: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Return boolean mask of sorted ``keys`` not present in sorted ``seen``."""
    n = keys.shape[0]
    m = seen.shape[0]
    keep = np.ones(n, dtype=np.bool_)
    if n == 0 or m == 0:
        return keep
    k0 = keys[0]
    k_last = keys[n - 1]
    if k_last < seen[0] or k0 > seen[m - 1]:
        return keep
    # Binary search starting point in seen for keys[0].
    lo = 0
    hi = m
    while lo < hi:
        mid = (lo + hi) >> 1
        if seen[mid] < k0:
            lo = mid + 1
        else:
            hi = mid
    j = lo
    for i in range(n):
        kv = keys[i]
        while j < m and seen[j] < kv:
            j += 1
        if j >= m:
            break
        if seen[j] == kv:
            keep[i] = False
    return keep


@_njit_cache
def _merge_sorted_u64_impl(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Merge two sorted uint64 arrays into one sorted array."""
    na = a.shape[0]
    nb = b.shape[0]
    out = np.empty(na + nb, dtype=np.uint64)
    i = 0
    j = 0
    k = 0
    while i < na and j < nb:
        av = a[i]
        bv = b[j]
        if av <= bv:
            out[k] = av
            i += 1
        else:
            out[k] = bv
            j += 1
        k += 1
    while i < na:
        out[k] = a[i]
        i += 1
        k += 1
    while j < nb:
        out[k] = b[j]
        j += 1
        k += 1
    return out


@_njit_cache
def _accumulate_chunk_dense_tables_impl(
    row_lo: np.ndarray,
    row_hi: np.ndarray,
    row_shrink: np.ndarray,
    diag_table: np.ndarray,
    diag_base: int,
    diag_val: np.ndarray,
    acc_table: np.ndarray,
    acc_base: int,
    sum_vert: np.ndarray,
    sum_horiz: np.ndarray,
) -> int:
    """Normalize and accumulate one row chunk using dense position-index tables."""
    n = row_lo.shape[0]
    diag_len = diag_table.shape[0]
    acc_len = acc_table.shape[0]
    normalized = 0
    prev_lo = -1
    has_prev = False
    d_lo = 0.0
    a_lo = -1
    lo_valid = False

    for k in range(n):
        lo = int(row_lo[k])
        if (not has_prev) or lo != prev_lo:
            prev_lo = lo
            has_prev = True
            off_lo = lo - diag_base
            if 0 <= off_lo < diag_len:
                di = int(diag_table[off_lo])
                if di >= 0:
                    d_lo = float(diag_val[di])
                    lo_valid = d_lo > 0.0
                else:
                    lo_valid = False
            else:
                lo_valid = False
            if lo_valid:
                a_off_lo = lo - acc_base
                if 0 <= a_off_lo < acc_len:
                    a_lo = int(acc_table[a_off_lo])
                else:
                    a_lo = -1
            else:
                a_lo = -1

        if not lo_valid:
            continue

        hi = int(row_hi[k])
        off_hi = hi - diag_base
        if off_hi < 0 or off_hi >= diag_len:
            continue
        dj = int(diag_table[off_hi])
        if dj < 0:
            continue
        d_hi = float(diag_val[dj])
        if d_hi <= 0.0:
            continue

        s = float(row_shrink[k])
        r2 = (s * s) / (d_lo * d_hi)
        normalized += 1
        if a_lo >= 0:
            sum_vert[a_lo] += r2
        a_off_hi = hi - acc_base
        if 0 <= a_off_hi < acc_len:
            a_hi = int(acc_table[a_off_hi])
            if a_hi >= 0:
                sum_horiz[a_hi] += r2

    return normalized


@_njit_cache
def _bsearch_exact(positions: np.ndarray, target: np.int64) -> int:
    lo = 0
    hi = positions.shape[0]
    while lo < hi:
        mid = (lo + hi) >> 1
        if positions[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo < positions.shape[0] and positions[lo] == target:
        return lo
    return -1


@_njit_cache
def _accumulate_chunk_bsearch_impl(
    row_lo: np.ndarray,
    row_hi: np.ndarray,
    row_shrink: np.ndarray,
    diag_pos: np.ndarray,
    diag_val: np.ndarray,
    acc_loci: np.ndarray,
    sum_vert: np.ndarray,
    sum_horiz: np.ndarray,
) -> int:
    """Fallback fused chunk normalize + accumulate using binary search."""
    n = row_lo.shape[0]
    normalized = 0
    prev_lo = np.int64(-1)
    has_prev = False
    d_lo = 0.0
    a_lo = -1
    lo_valid = False

    for k in range(n):
        lo = np.int64(row_lo[k])
        if (not has_prev) or lo != prev_lo:
            prev_lo = lo
            has_prev = True
            di = _bsearch_exact(diag_pos, lo)
            if di >= 0:
                d_lo = diag_val[di]
                lo_valid = d_lo > 0.0
            else:
                lo_valid = False
            if lo_valid:
                a_lo = _bsearch_exact(acc_loci, lo)
            else:
                a_lo = -1

        if not lo_valid:
            continue

        hi = np.int64(row_hi[k])
        dj = _bsearch_exact(diag_pos, hi)
        if dj < 0:
            continue
        d_hi = diag_val[dj]
        if d_hi <= 0.0:
            continue

        s = row_shrink[k]
        r2 = (s * s) / (d_lo * d_hi)
        normalized += 1
        if a_lo >= 0:
            sum_vert[a_lo] += r2
        a_hi = _bsearch_exact(acc_loci, hi)
        if a_hi >= 0:
            sum_horiz[a_hi] += r2

    return normalized


@dataclass
class LocalSearchPrecomputeStats:
    """Timing and row-count diagnostics for array local-search precompute."""

    partition_load_seconds: float = 0.0
    canonicalize_seconds: float = 0.0
    append_seconds: float = 0.0
    diagonal_seconds: float = 0.0
    slice_seconds: float = 0.0
    normalize_seconds: float = 0.0
    vertical_seconds: float = 0.0
    horizontal_seconds: float = 0.0
    hdf5_read_seconds: float = 0.0
    chunk_filter_seconds: float = 0.0
    dedup_seconds: float = 0.0
    accumulator_seconds: float = 0.0
    candidate_rows: int = 0
    eligible_rows: int = 0
    normalized_rows: int = 0
    rows_read: int = 0
    rows_after_filter: int = 0
    rows_after_dedup: int = 0
    duplicate_rows_skipped: int = 0
    chunks: int = 0
    segments: int = 0
    active_rows_peak: int = 0
    peak_chunk_rows: int = 0
    hdf5_reader_open_count: int = 0
    hdf5_reader_reuse_count: int = 0
    hdf5_read_calls: int = 0
    hdf5_segment_partition_reads: int = 0
    hdf5_segment_loci: int = 0
    dedup_merge_seconds: float = 0.0
    dense_lookup_seconds: float = 0.0
    dense_accumulate_seconds: float = 0.0

    def log_fields(self) -> str:
        """Return stable key/value fields for debug profiling logs."""
        return (
            f"partition_load_seconds={self.partition_load_seconds:.6f} "
            f"canonicalize_seconds={self.canonicalize_seconds:.6f} "
            f"append_seconds={self.append_seconds:.6f} "
            f"diagonal_seconds={self.diagonal_seconds:.6f} "
            f"slice_seconds={self.slice_seconds:.6f} "
            f"normalize_seconds={self.normalize_seconds:.6f} "
            f"vertical_seconds={self.vertical_seconds:.6f} "
            f"horizontal_seconds={self.horizontal_seconds:.6f} "
            f"hdf5_read_seconds={self.hdf5_read_seconds:.6f} "
            f"chunk_filter_seconds={self.chunk_filter_seconds:.6f} "
            f"dedup_seconds={self.dedup_seconds:.6f} "
            f"dedup_merge_seconds={self.dedup_merge_seconds:.6f} "
            f"dense_lookup_seconds={self.dense_lookup_seconds:.6f} "
            f"dense_accumulate_seconds={self.dense_accumulate_seconds:.6f} "
            f"accumulator_seconds={self.accumulator_seconds:.6f} "
            f"candidate_rows={self.candidate_rows} "
            f"eligible_rows={self.eligible_rows} "
            f"normalized_rows={self.normalized_rows} "
            f"rows_read={self.rows_read} "
            f"rows_after_filter={self.rows_after_filter} "
            f"rows_after_dedup={self.rows_after_dedup} "
            f"duplicate_rows_skipped={self.duplicate_rows_skipped} "
            f"chunks={self.chunks} "
            f"segments={self.segments} "
            f"active_rows_peak={self.active_rows_peak} "
            f"peak_chunk_rows={self.peak_chunk_rows} "
            f"hdf5_reader_open_count={self.hdf5_reader_open_count} "
            f"hdf5_reader_reuse_count={self.hdf5_reader_reuse_count} "
            f"hdf5_read_calls={self.hdf5_read_calls} "
            f"hdf5_segment_partition_reads={self.hdf5_segment_partition_reads} "
            f"hdf5_segment_loci={self.hdf5_segment_loci}"
        )


@dataclass(frozen=True)
class LocalSearchHDF5Partition:
    """Small HDF5 partition handle metadata used for chunked local search."""

    start: int
    end: int
    path: Path
    source_row_count: int
    loci: np.ndarray
    diag_pos: np.ndarray
    diag_val: np.ndarray
    owned_only: bool = False


_HDF5ReaderPool = dict[tuple[str, int, int], HDF5CovariancePartitionReader]


@dataclass(frozen=True)
class _LocalSearchSegment:
    """One planned local-search locus segment and its active partitions."""

    loci_start: int
    loci_stop: int
    active_min_lo: int
    active_partitions: tuple[LocalSearchPartition | LocalSearchHDF5Partition, ...]


# Largest position span given a dense lookup table (int32, so 32 MiB).
_DENSE_POSITION_INDEX_MAX_SPAN = 1 << 23


class _PositionIndex:
    """Exact position -> index lookup into a sorted array of unique positions.

    Equivalent to ``np.searchsorted`` plus an equality check, but when the
    positions span at most ``_DENSE_POSITION_INDEX_MAX_SPAN`` base pairs it
    builds a dense ``int32`` table over that span, so each lookup is one gather
    instead of a binary search.  Covariance rows look up ``hi`` positions in no
    particular order, where the binary search's cache misses dominate.
    Positions that are not strictly increasing, or span too far, use
    ``searchsorted``.
    """

    def __init__(self, positions: np.ndarray) -> None:
        self.positions = np.asarray(positions)
        self._base = 0
        self._table: np.ndarray | None = None
        size = self.positions.size
        if size == 0 or size > np.iinfo(np.int32).max:
            return
        base = int(self.positions[0])
        span = int(self.positions[-1]) - base + 1
        if span > _DENSE_POSITION_INDEX_MAX_SPAN:
            return
        if size > 1 and not bool(np.all(self.positions[1:] > self.positions[:-1])):
            return
        table = np.full(span, -1, dtype=np.int32)
        table[self.positions.astype(np.int64) - base] = np.arange(size, dtype=np.int32)
        self._base = base
        self._table = table

    def lookup(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(index, found)``; ``index`` is meaningful only where found."""
        values = np.asarray(values)
        size = self.positions.size
        if size == 0 or values.size == 0:
            return (
                np.zeros(values.size, dtype=np.int64),
                np.zeros(values.size, dtype=bool),
            )
        table = self._table
        if table is not None:
            offset = values.astype(np.int64) - self._base
            in_range = (offset >= 0) & (offset < table.size)
            index = table[np.where(in_range, offset, 0)]
            return index, in_range & (index >= 0)
        index = np.minimum(np.searchsorted(self.positions, values), size - 1)
        return index, self.positions[index] == values


class DenseLocalSearchAccumulator:
    """Dense per-breakpoint local-search vertical/horizontal sum accumulator."""

    def __init__(
        self,
        loci: np.ndarray,
        stats: LocalSearchPrecomputeStats | None = None,
    ) -> None:
        self.loci = np.asarray(loci, dtype=np.int64)
        self._index = _PositionIndex(self.loci)
        self.sum_vert = np.zeros(self.loci.size, dtype=np.float64)
        self.sum_horiz = np.zeros(self.loci.size, dtype=np.float64)
        self.stats = stats

    def lookup(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return dense indexes for values present in this accumulator's loci."""
        lookup_start = time.perf_counter()
        idx, keep = self._index.lookup(values)
        if self.stats is not None:
            self.stats.dense_lookup_seconds += time.perf_counter() - lookup_start
        return idx[keep], keep

    def add_vertical(self, row_lo: np.ndarray, r2: np.ndarray) -> None:
        """Add vertical sums for row lower endpoints present in ``loci``."""
        self._add(self.sum_vert, row_lo, r2)

    def add_horizontal(self, row_hi: np.ndarray, r2: np.ndarray) -> None:
        """Add horizontal sums for row upper endpoints present in ``loci``."""
        self._add(self.sum_horiz, row_hi, r2)

    def _add(self, target: np.ndarray, loci: np.ndarray, values: np.ndarray) -> None:
        idx, keep = self.lookup(loci)
        if idx.size == 0:
            return

        accumulate_start = time.perf_counter()
        weights = np.asarray(values, dtype=np.float64)[keep]
        _scatter_add_impl(target, idx, weights)
        if self.stats is not None:
            self.stats.dense_accumulate_seconds += (
                time.perf_counter() - accumulate_start
            )


def local_search_hdf5_partition(
    name: str,
    store: CovarianceStore,
    start: int,
    end: int,
) -> LocalSearchHDF5Partition:
    """Load only HDF5 index metadata for one local-search partition."""
    path = store.partition_path(name, start, end)
    with open_covariance_reader(path, start, end) as reader:
        diag_pos, diag_val = reader.read_diagonal()
        owned_only = reader.owned_only
        row_loci = reader.read_loci()
        if owned_only:
            loci = np.union1d(row_loci, diag_pos.astype(np.int64, copy=False))
        else:
            loci = row_loci
        return LocalSearchHDF5Partition(
            start=start,
            end=end,
            path=path,
            source_row_count=reader.row_count,
            loci=loci,
            diag_pos=diag_pos,
            diag_val=diag_val,
            owned_only=owned_only,
        )


def _hdf5_reader_pool_key(
    partition: LocalSearchHDF5Partition,
) -> tuple[str, int, int]:
    return (str(partition.path), int(partition.start), int(partition.end))


@contextmanager
def _open_hdf5_reader_pool(
    partitions: tuple[LocalSearchHDF5Partition, ...],
) -> Iterator[_HDF5ReaderPool]:
    """Open each HDF5 partition reader once for one local-search precompute."""
    readers: _HDF5ReaderPool = {}
    try:
        for partition in partitions:
            key = _hdf5_reader_pool_key(partition)
            if key in readers:
                continue
            reader = open_covariance_reader(
                partition.path,
                partition.start,
                partition.end,
            )
            reader.open()
            readers[key] = reader
        yield readers
    finally:
        for reader in readers.values():
            reader.close()


def _append_partition(
    active_lo: np.ndarray,
    active_hi: np.ndarray,
    active_shrink: np.ndarray,
    partition: LocalSearchPartition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Append a canonical partition and keep sorted first-pair semantics."""
    if not active_lo.size:
        lo = partition.lo
        hi = partition.hi
        shrink = partition.shrink_ld
    else:
        lo = np.concatenate((active_lo, partition.lo))
        hi = np.concatenate((active_hi, partition.hi))
        shrink = np.concatenate((active_shrink, partition.shrink_ld))
        lo, hi, shrink = canonical_local_search_rows(lo, hi, shrink)
    return lo, hi, shrink, _unique_sorted(lo)


def _active_loci_from_partitions(
    partitions: list[LocalSearchPartition],
    active_min_lo: int,
) -> np.ndarray:
    """Return sorted unique active ``lo`` loci across canonical partitions."""
    loci_arrays = []
    for partition in partitions:
        left = int(np.searchsorted(partition.loci, active_min_lo, side="left"))
        if left < partition.loci.size:
            loci_arrays.append(partition.loci[left:])
    if not loci_arrays:
        return np.array([], dtype=np.int64)
    loci = np.concatenate(loci_arrays).astype(np.int64, copy=False)
    loci.sort()
    return _unique_sorted(loci)


def _active_row_count_from_partitions(
    partitions: list[LocalSearchPartition],
    active_min_lo: int,
) -> int:
    """Return the non-deduplicated active row count for instrumentation."""
    total = 0
    for partition in partitions:
        left = int(np.searchsorted(partition.lo, active_min_lo, side="left"))
        total += int(partition.lo.size - left)
    return total


def _segment_rows_from_partitions(
    partitions: list[LocalSearchPartition],
    active_min_lo: int,
    lo_min: int,
    lo_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical rows for a segment from active canonical partitions."""
    min_lo = max(active_min_lo, lo_min)
    lo_parts: list[np.ndarray] = []
    hi_parts: list[np.ndarray] = []
    shrink_parts: list[np.ndarray] = []
    for partition in partitions:
        left = int(np.searchsorted(partition.lo, min_lo, side="left"))
        right = int(np.searchsorted(partition.lo, lo_max, side="right"))
        if left >= right:
            continue
        lo_parts.append(partition.lo[left:right])
        hi_parts.append(partition.hi[left:right])
        shrink_parts.append(partition.shrink_ld[left:right])

    if not lo_parts:
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float64),
        )
    lo = np.concatenate(lo_parts)
    hi = np.concatenate(hi_parts)
    shrink = np.concatenate(shrink_parts)
    return canonical_local_search_rows(lo, hi, shrink)


def _active_diagonal_from_partitions(
    partitions: list[LocalSearchPartition],
    active_min_lo: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return active canonical diagonal rows with partition-order first wins."""
    pos_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for partition in partitions:
        left = int(np.searchsorted(partition.diag_pos, active_min_lo, side="left"))
        if left >= partition.diag_pos.size:
            continue
        pos_parts.append(partition.diag_pos[left:])
        val_parts.append(partition.diag_val[left:])

    if not pos_parts:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
    pos = np.concatenate(pos_parts)
    val = np.concatenate(val_parts)
    diag_pos, _, diag_val = canonical_local_search_rows(pos, pos, val)
    return diag_pos, diag_val


def _active_loci_from_hdf5_partitions(
    partitions: list[LocalSearchHDF5Partition],
    active_min_lo: int,
) -> np.ndarray:
    """Return sorted unique active ``lo`` loci across HDF5 partition indexes."""
    loci_arrays = []
    for partition in partitions:
        left = int(np.searchsorted(partition.loci, active_min_lo, side="left"))
        if left < partition.loci.size:
            loci_arrays.append(partition.loci[left:])
    if not loci_arrays:
        return np.array([], dtype=np.int64)
    loci = np.concatenate(loci_arrays).astype(np.int64, copy=False)
    loci.sort()
    return _unique_sorted(loci)


def _active_row_count_from_hdf5_partitions(
    partitions: list[LocalSearchHDF5Partition],
    active_min_lo: int,
) -> int:
    """Return an approximate active row count from HDF5 indexes."""
    total = 0
    for partition in partitions:
        left = int(np.searchsorted(partition.loci, active_min_lo, side="left"))
        if left < partition.loci.size:
            total += partition.source_row_count
    return total


def _segment_rows_from_hdf5_partitions(
    partitions: list[LocalSearchHDF5Partition],
    active_min_lo: int,
    lo_min: int,
    lo_max: int,
    chunk_rows: int = 1_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return canonical segment rows from the duplicate-safe HDF5 row stream."""
    return _materialize_canonical_row_stream(
        _iter_hdf5_canonical_segment_rows(
            partitions,
            active_min_lo,
            lo_min,
            lo_max,
            chunk_rows=chunk_rows,
        )
    )


def _iter_hdf5_canonical_segment_rows(
    partitions: list[LocalSearchHDF5Partition],
    active_min_lo: int,
    lo_min: int,
    lo_max: int,
    *,
    chunk_rows: int = 1_000_000,
    readers_by_partition: _HDF5ReaderPool | None = None,
) -> Iterator[CovarianceRowChunk]:
    """Yield canonical HDF5 segment rows in local-search precedence order.

    Local search consumes physical ``(lo, hi)`` covariance rows after duplicate
    resolution.  The current HDF5 writer already stores canonical sorted unique
    rows per partition; this stream preserves partition and row order so the
    materializer below keeps the same first-retained-pair-wins semantics as
    :func:`canonical_local_search_rows`.  If duplicate-position handling is made
    legacy-equivalent later, update this boundary rather than the aggregation
    code that consumes it.
    """
    min_lo = max(active_min_lo, lo_min)
    for partition in partitions:
        if readers_by_partition is not None:
            reader = readers_by_partition[_hdf5_reader_pool_key(partition)]
            yield from reader.iter_rows(min_lo, lo_max, chunk_rows)
        else:
            with open_covariance_reader(
                partition.path, partition.start, partition.end
            ) as reader:
                yield from reader.iter_rows(min_lo, lo_max, chunk_rows)


def _materialize_canonical_row_stream(
    chunks: Iterator[CovarianceRowChunk],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Materialize a canonical covariance row stream with first-row wins."""
    lo_parts: list[np.ndarray] = []
    hi_parts: list[np.ndarray] = []
    shrink_parts: list[np.ndarray] = []
    for chunk in chunks:
        lo_parts.append(chunk.lo)
        hi_parts.append(chunk.hi)
        shrink_parts.append(chunk.shrink_ld)

    if not lo_parts:
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float64),
        )
    lo = np.concatenate(lo_parts)
    hi = np.concatenate(hi_parts)
    shrink = np.concatenate(shrink_parts)
    return canonical_local_search_rows(lo, hi, shrink)


def _active_diagonal_from_hdf5_partitions(
    partitions: list[LocalSearchHDF5Partition],
    active_min_lo: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return active canonical diagonal rows with partition-order first wins."""
    pos_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for partition in partitions:
        left = int(np.searchsorted(partition.diag_pos, active_min_lo, side="left"))
        if left >= partition.diag_pos.size:
            continue
        pos_parts.append(partition.diag_pos[left:])
        val_parts.append(partition.diag_val[left:])

    if not pos_parts:
        return np.array([], dtype=np.int32), np.array([], dtype=np.float64)
    pos = np.concatenate(pos_parts)
    val = np.concatenate(val_parts)
    diag_pos, _, diag_val = canonical_local_search_rows(pos, pos, val)
    return diag_pos, diag_val


def _unique_sorted(values: np.ndarray) -> np.ndarray:
    """Return unique values from an already sorted array."""
    if values.size <= 1:
        return values.astype(np.int64, copy=False)
    keep = np.ones(values.size, dtype=bool)
    keep[1:] = values[1:] != values[:-1]
    return values[keep].astype(np.int64, copy=False)


def _active_diagonal(
    active_lo: np.ndarray,
    active_hi: np.ndarray,
    active_shrink: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted diagonal positions and values from canonical active rows."""
    diag_mask = active_lo == active_hi
    return active_lo[diag_mask], active_shrink[diag_mask]


def _add_array_segment_values(
    segment_loci: np.ndarray,
    active_lo: np.ndarray,
    active_hi: np.ndarray,
    active_shrink: np.ndarray,
    diag_pos: np.ndarray,
    diag_val: np.ndarray,
    snp_first: int,
    snp_last: int,
    snp_top: int,
    include_snp_first: bool,
    accumulator: DenseLocalSearchAccumulator,
    chunk_size: int = 2_000_000,
    stats: LocalSearchPrecomputeStats | None = None,
) -> None:
    """Aggregate local-search vertical/horizontal r² sums for one locus segment.

    Scans the active covariance rows once per segment and accumulates
    per-locus sums in bounded chunks, rather than per locus.
    """
    if segment_loci.size == 0:
        return
    if stats is not None:
        stats.segments += 1

    if diag_pos.size == 0:
        return

    lo_min = max(
        int(segment_loci[0]),
        snp_first if include_snp_first else snp_first + 1,
    )
    lo_max = min(int(segment_loci[-1]), snp_last)
    if lo_min > lo_max:
        return
    slice_start = time.perf_counter()
    left = int(np.searchsorted(active_lo, lo_min, side="left"))
    right = int(np.searchsorted(active_lo, lo_max, side="right"))
    if left >= right:
        if stats is not None:
            stats.slice_seconds += time.perf_counter() - slice_start
        return

    candidate_lo = active_lo[left:right]
    candidate_hi = active_hi[left:right]
    candidate_shrink = active_shrink[left:right]
    if stats is not None:
        stats.candidate_rows += int(candidate_lo.size)
    eligible = (candidate_lo <= snp_last) & (candidate_hi <= snp_top)
    if include_snp_first:
        eligible &= candidate_lo >= snp_first
    else:
        eligible &= candidate_lo > snp_first
    eligible_idx = np.flatnonzero(eligible)
    if stats is not None:
        stats.eligible_rows += int(eligible_idx.size)
        stats.slice_seconds += time.perf_counter() - slice_start
    if eligible_idx.size == 0:
        return

    diag_index = _PositionIndex(diag_pos)
    for chunk_start in range(0, eligible_idx.size, chunk_size):
        chunk = eligible_idx[chunk_start : chunk_start + chunk_size]
        row_lo = candidate_lo[chunk]
        row_hi = candidate_hi[chunk]
        row_shrink = candidate_shrink[chunk]
        if stats is not None:
            stats.chunks += 1

        _add_row_chunk_values(
            row_lo,
            row_hi,
            row_shrink,
            diag_index,
            diag_val,
            accumulator,
            stats=stats,
        )


def _add_hdf5_segment_values(
    segment_loci: np.ndarray,
    active_partitions: list[LocalSearchHDF5Partition],
    active_min_lo: int,
    diag_pos: np.ndarray,
    diag_val: np.ndarray,
    snp_first: int,
    snp_last: int,
    snp_top: int,
    include_snp_first: bool,
    accumulator: DenseLocalSearchAccumulator,
    *,
    chunk_rows: int = 1_000_000,
    readers_by_partition: _HDF5ReaderPool | None = None,
    stats: LocalSearchPrecomputeStats | None = None,
) -> None:
    """Stream HDF5 segment rows directly into local-search accumulators."""
    if segment_loci.size == 0:
        return
    if stats is not None:
        stats.segments += 1
        stats.hdf5_segment_loci += int(segment_loci.size)

    if diag_pos.size == 0:
        return

    lo_min = max(
        int(segment_loci[0]),
        snp_first if include_snp_first else snp_first + 1,
    )
    lo_max = min(int(segment_loci[-1]), snp_last)
    if lo_min > lo_max:
        return
    diag_index = _PositionIndex(diag_pos)
    need_dedup = len(active_partitions) > 1 and not all(
        p.owned_only for p in active_partitions
    )
    first_seen_pairs = _FirstSeenPairFilter() if need_dedup else None
    if stats is not None and readers_by_partition is not None:
        stats.hdf5_reader_reuse_count += len(active_partitions)
    if stats is not None:
        stats.hdf5_segment_partition_reads += len(active_partitions)
    # A pair kept from one partition can only repeat in a later partition
    # whose rows reach that pair's ``lo``.  ``later_min_lo[j]`` is the smallest
    # ``lo`` of partitions j..end (``loci`` is each partition's sorted ``lo``
    # index).  Partition j remembers only kept pairs at or above
    # ``later_min_lo[j + 1]``, and the filter forgets pairs below
    # ``later_min_lo[j]`` before reading it, so kept-pair memory tracks
    # partition overlaps, not the whole segment.
    later_min_lo = [_NO_LATER_LO] * (len(active_partitions) + 1)
    if need_dedup:
        for index in range(len(active_partitions) - 1, -1, -1):
            loci = active_partitions[index].loci
            first = int(loci[0]) if loci.size else _NO_LATER_LO
            later_min_lo[index] = min(first, later_min_lo[index + 1])
    for partition_index, partition in enumerate(active_partitions):
        if first_seen_pairs is not None:
            first_seen_pairs.forget_below(later_min_lo[partition_index])
        chunk_iter = _iter_hdf5_canonical_segment_rows(
            [partition],
            active_min_lo,
            lo_min,
            lo_max,
            chunk_rows=chunk_rows,
            readers_by_partition=readers_by_partition,
        )
        while True:
            hdf5_start = time.perf_counter()
            try:
                chunk = next(chunk_iter)
            except StopIteration:
                break
            if stats is not None:
                stats.hdf5_read_seconds += time.perf_counter() - hdf5_start
                stats.rows_read += int(chunk.lo.size)
                stats.hdf5_read_calls += 1
                stats.peak_chunk_rows = max(stats.peak_chunk_rows, int(chunk.lo.size))

            filter_start = time.perf_counter()
            if chunk.lo.size == 0:
                if stats is not None:
                    stats.chunk_filter_seconds += time.perf_counter() - filter_start
                continue
            # iter_rows already restricted lo to [max(active_min_lo, lo_min), lo_max]
            # which is within [min_eligible_lo, snp_last], so only hi <= snp_top
            # needs checking on canonical chunks.
            if int(chunk.hi.max()) <= snp_top:
                row_lo = chunk.lo
                row_hi = chunk.hi
                row_shrink = chunk.shrink_ld
                if stats is not None:
                    stats.chunk_filter_seconds += time.perf_counter() - filter_start
                    stats.rows_after_filter += int(row_lo.size)
            else:
                eligible = chunk.hi <= snp_top
                if stats is not None:
                    stats.chunk_filter_seconds += time.perf_counter() - filter_start
                    stats.rows_after_filter += int(np.count_nonzero(eligible))
                if not np.any(eligible):
                    continue
                row_lo = chunk.lo[eligible]
                row_hi = chunk.hi[eligible]
                row_shrink = chunk.shrink_ld[eligible]

            if first_seen_pairs is not None:
                dedup_start = time.perf_counter()
                first_seen = first_seen_pairs.mask(
                    row_lo,
                    row_hi,
                    remember_from=later_min_lo[partition_index + 1],
                    sorted_input=True,
                )
                if stats is not None:
                    stats.dedup_seconds += time.perf_counter() - dedup_start
                if first_seen is not None:
                    kept_count = int(np.count_nonzero(first_seen))
                    if stats is not None:
                        stats.duplicate_rows_skipped += int(row_lo.size - kept_count)
                    if kept_count == 0:
                        continue
                    if kept_count < row_lo.size:
                        row_lo = row_lo[first_seen]
                        row_hi = row_hi[first_seen]
                        row_shrink = row_shrink[first_seen]
            if stats is not None:
                kept = int(row_lo.size)
                stats.candidate_rows += kept
                stats.eligible_rows += kept
                stats.rows_after_dedup += kept
                stats.chunks += 1

            _add_row_chunk_values(
                row_lo,
                row_hi,
                row_shrink,
                diag_index,
                diag_val,
                accumulator,
                stats=stats,
            )


_PACKED_PAIR_LIMIT = 1 << 32
_NO_LATER_LO = np.iinfo(np.int64).max


class _FirstSeenPairFilter:
    """First-seen-wins filter for physical ``(lo, hi)`` pairs across chunks.

    A row is kept unless the same pair was kept from an earlier chunk.  Every
    HDF5 writer enforces rows sorted by ``(lo, hi)`` with no duplicates within
    a partition (``_validate_canonical_sorted_unique``), so pairs only repeat
    across partitions.  Callers therefore pass ``remember_from`` (the smallest
    ``lo`` any later partition holds) and only pairs a later partition can
    reach are remembered, which keeps the kept-pair set to partition overlaps.

    Kept pairs live in one sorted key array, so each chunk costs a vectorized
    range test plus a ``searchsorted`` over the rows that could repeat, instead
    of one ``isin``/``union1d`` pair per distinct ``lo``.  Keys pack ``lo`` and
    ``hi`` into one ``uint64`` while both fit in 32 bits, and switch (once,
    converting the kept keys) to 16-byte keys if a larger position shows up.
    """

    def __init__(self) -> None:
        self._seen = np.empty(0, dtype=np.uint64)
        self._wide = False

    def _keys(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        if self._wide:
            pairs = np.empty((lo.size, 2), dtype=np.int64)
            pairs[:, 0] = lo
            pairs[:, 1] = hi
            return pairs.view("V16").ravel()
        return np.asarray(
            (lo.astype(np.uint64) << np.uint64(32)) | hi.astype(np.uint64),
            dtype=np.uint64,
        )

    def _widen(self) -> None:
        packed = self._seen
        self._wide = True
        lo = (packed >> np.uint64(32)).astype(np.int64)
        hi = (packed & np.uint64(_PACKED_PAIR_LIMIT - 1)).astype(np.int64)
        self._seen = np.sort(self._keys(lo, hi), kind="stable")

    def forget_below(self, lo_bound: int) -> None:
        """Drop kept pairs with ``lo < lo_bound``; no later row can repeat them."""
        seen = self._seen
        if seen.size == 0:
            return
        if self._wide:
            self._seen = seen[seen.view(np.int64)[0::2] >= lo_bound]
        elif lo_bound >= _PACKED_PAIR_LIMIT:
            self._seen = seen[:0]
        elif lo_bound > 0:
            cut = np.searchsorted(seen, np.uint64(lo_bound) << np.uint64(32))
            self._seen = seen[cut:]

    def mask(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        *,
        remember_from: int | None = None,
        sorted_input: bool = False,
    ) -> np.ndarray:
        """Return the rows of this chunk to keep, and remember them.

        With *remember_from*, only kept rows with ``lo >= remember_from`` are
        remembered; ``None`` remembers every kept row.  When *sorted_input* is
        true, ``(lo, hi)`` must be sorted non-decreasing so membership and
        merging use O(n + m) linear passes instead of binary search + sort.
        """
        if lo.size == 0:
            return np.ones(0, dtype=bool)
        seen = self._seen
        # Fast path: nothing seen yet and nothing needs to be remembered.
        if seen.size == 0 and remember_from is not None:
            max_lo = int(lo[-1]) if sorted_input else int(lo.max())
            if max_lo < remember_from:
                return np.ones(lo.size, dtype=bool)
        if not self._wide:
            if sorted_input:
                lo_min = int(lo[0])
                lo_max = int(lo[-1])
                hi_min = int(hi.min())
                hi_max = int(hi.max())
                needs_wide = (
                    min(lo_min, hi_min) < 0
                    or max(lo_max, hi_max) >= _PACKED_PAIR_LIMIT
                )
            else:
                needs_wide = (
                    int(min(lo.min(), hi.min())) < 0
                    or int(max(lo.max(), hi.max())) >= _PACKED_PAIR_LIMIT
                )
            if needs_wide:
                self._widen()
                seen = self._seen
        keys = self._keys(lo, hi)
        if seen.size:
            if not self._wide and sorted_input:
                keep = _first_seen_sorted_u64_impl(seen, keys)
            else:
                keep = np.ones(lo.size, dtype=bool)
                if self._wide:
                    # Void keys have no ordering ufuncs; look every row up.
                    maybe = np.arange(keys.size)
                else:
                    # Only rows inside the kept key range can repeat a pair.
                    maybe = np.flatnonzero((keys >= seen[0]) & (keys <= seen[-1]))
                if maybe.size:
                    candidates = keys[maybe]
                    found = np.minimum(np.searchsorted(seen, candidates), seen.size - 1)
                    keep[maybe] = seen[found] != candidates
        else:
            keep = np.ones(lo.size, dtype=bool)
        remember = keep if remember_from is None else keep & (lo >= remember_from)
        if not remember.any():
            return keep
        new_keys = keys if remember.all() else keys[remember]
        if not self._wide and sorted_input:
            if seen.size == 0:
                self._seen = new_keys.copy()
            elif int(seen[-1]) < int(new_keys[0]):
                self._seen = np.concatenate((seen, new_keys))
            else:
                self._seen = _merge_sorted_u64_impl(seen, new_keys)
        else:
            if seen.size:
                new_keys = np.concatenate((seen, new_keys))
            self._seen = np.sort(new_keys, kind="stable")
        return keep


def _add_row_chunk_values(
    row_lo: np.ndarray,
    row_hi: np.ndarray,
    row_shrink: np.ndarray,
    diag_index: _PositionIndex,
    diag_val: np.ndarray,
    accumulator: DenseLocalSearchAccumulator,
    *,
    stats: LocalSearchPrecomputeStats | None = None,
) -> None:
    """Normalize one canonical row chunk and add local-search sums.

    *diag_index* indexes the diagonal positions that *diag_val* holds values for.
    """
    if row_lo.size == 0 or diag_val.size == 0:
        return
    normalize_start = time.perf_counter()
    diag_table = diag_index._table
    acc_table = accumulator._index._table
    if diag_table is not None and acc_table is not None:
        normalized = _accumulate_chunk_dense_tables_impl(
            row_lo,
            row_hi,
            row_shrink,
            diag_table,
            diag_index._base,
            diag_val,
            acc_table,
            accumulator._index._base,
            accumulator.sum_vert,
            accumulator.sum_horiz,
        )
    else:
        normalized = _accumulate_chunk_bsearch_impl(
            row_lo,
            row_hi,
            row_shrink,
            diag_index.positions.astype(np.int64, copy=False),
            diag_val,
            accumulator.loci,
            accumulator.sum_vert,
            accumulator.sum_horiz,
        )
    if stats is not None:
        stats.normalized_rows += int(normalized)
        stats.normalize_seconds += time.perf_counter() - normalize_start


class LocalSearch:
    """Precomputes per-locus LD sums and searches for the locally-optimal breakpoint.

    The search evaluates each locus within [start_search, stop_search] as a
    candidate breakpoint and returns the one that minimises
    ``sum(r²) / N_zero``.

    Args:
        use_decimal: When *True*, accumulate sums with 50-digit
            :class:`decimal.Decimal` precision (slower but exact).  When
            *False* (default), use ``float`` arithmetic — sufficient for
            almost all practical inputs.
    """

    def __init__(
        self,
        name: str,
        start_search: int,
        stop_search: int,
        initial_breakpoint_index: int,
        breakpoints: list[int],
        total_sum: decimal.Decimal | float | int,
        total_n: decimal.Decimal | float | int,
        store: CovarianceStore,
        use_decimal: bool = False,
        covariance_cache: ChromosomeCovariance | None = None,
        local_search_partitions: tuple[LocalSearchPartition, ...] | None = None,
        local_search_hdf5_partitions: tuple[LocalSearchHDF5Partition, ...]
        | None = None,
    ) -> None:
        if use_decimal:
            decimal.getcontext().prec = _PREC

        self.name = name
        self.start_search = start_search
        self.stop_search = stop_search
        self.initial_breakpoint_index = initial_breakpoint_index
        self.breakpoints = breakpoints
        self.use_decimal = use_decimal

        self.total_sum: decimal.Decimal | float
        self.total_n: decimal.Decimal | float
        if use_decimal:
            self.total_sum = decimal.Decimal(total_sum)
            self.total_n = decimal.Decimal(total_n)
        else:
            self.total_sum = float(total_sum)
            self.total_n = float(total_n)

        self.store = store
        self.covariance_cache = covariance_cache
        self.local_search_partitions = local_search_partitions
        self.local_search_hdf5_partitions = local_search_hdf5_partitions

        self.matrix: Matrix = {}
        self.locus_list: list[int] = []
        self.locus_list_deleted: list[int] = []

        self.precomputed: dict[str, Any] = {
            "locus_list": [],
            "data": {},
        }
        self._array_loci: np.ndarray | None = None
        self._array_sum_vert: np.ndarray | None = None
        self._array_sum_horiz: np.ndarray | None = None
        self.loaded_partition_count: int | None = None
        self.loaded_row_count: int | None = None
        self.precompute_stats = LocalSearchPrecomputeStats()

        self.dynamic_delete = True
        self.init_complete = False
        self.search_complete = False

        # --- validation ---
        if start_search >= stop_search:
            raise ValueError(
                f"start_search ({start_search}) >= stop_search ({stop_search})"
            )
        if not (0 <= initial_breakpoint_index < len(breakpoints)):
            raise ValueError("initial_breakpoint_index out of bounds")
        if breakpoints[initial_breakpoint_index] >= stop_search:
            raise ValueError("breakpoint >= stop_search")
        if breakpoints[initial_breakpoint_index] <= start_search:
            raise ValueError("breakpoint <= start_search")

        tmp_partitions = get_final_partitions(store, name, start_search, stop_search)

        if not (tmp_partitions[0][0] <= start_search <= tmp_partitions[-1][1]):
            raise ValueError("start_search is out of partition bounds")
        if not (tmp_partitions[0][0] <= stop_search <= tmp_partitions[-1][1]):
            raise ValueError("stop_search is out of partition bounds")

        if initial_breakpoint_index > 0:
            if start_search < breakpoints[initial_breakpoint_index - 1]:
                raise ValueError(
                    "start_search cannot be further than a neighbouring breakpoint"
                )
        if initial_breakpoint_index < len(breakpoints) - 1:
            if stop_search > breakpoints[initial_breakpoint_index + 1]:
                raise ValueError(
                    "stop_search cannot be further than a neighbouring breakpoint"
                )

        self.snp_first = start_search
        self.snp_last = stop_search

        if initial_breakpoint_index + 1 < len(breakpoints):
            self.snp_top = breakpoints[initial_breakpoint_index + 1]
        else:
            self.snp_top = tmp_partitions[-1][1]

        if initial_breakpoint_index - 1 >= 0:
            self.snp_bottom = breakpoints[initial_breakpoint_index - 1]
        else:
            self.snp_bottom = tmp_partitions[0][0]

        log_debug(
            f"LocalSearch: snp_first={self.snp_first} snp_last={self.snp_last} "
            f"snp_bottom={self.snp_bottom} snp_top={self.snp_top}"
        )

        self.partitions = get_final_partitions(
            store, name, self.snp_bottom, self.snp_top
        )

        self.start_locus = -1
        self.start_locus_index = -1
        self.end_locus = -1
        self.end_locus_index = -1

    # ------------------------------------------------------------------
    # Precomputation
    # ------------------------------------------------------------------

    def init_search(self) -> None:
        """Precompute per-locus vertical and horizontal LD sums (lean path)."""
        if not self.use_decimal:
            self._init_search_array()
            return

        if self.use_decimal:
            decimal.getcontext().prec = _PREC
        log_debug("Start local search init (lean)")

        last_p_num = -1
        for p_num_init in range(len(self.partitions) - 1):
            if self.snp_bottom >= self.partitions[p_num_init + 1][0]:
                log_debug(f"Pre-reading partition: {self.partitions[p_num_init]}")
                read_partition_into_matrix_lean(
                    self.partitions,
                    p_num_init,
                    self.matrix,
                    self.locus_list,
                    self.name,
                    self.store,
                    self.snp_bottom,
                    self.snp_top,
                )
                last_p_num = p_num_init
            else:
                break

        curr_locus = -1
        start_locus = -1
        start_locus_index = -1
        end_locus = -1
        end_locus_index = -1

        for p_num in range(last_p_num + 1, len(self.partitions)):
            p = self.partitions[p_num]
            log_debug(f"Reading partition: {p}")
            read_partition_into_matrix_lean(
                self.partitions,
                p_num,
                self.matrix,
                self.locus_list,
                self.name,
                self.store,
                self.snp_bottom,
                self.snp_top,
            )

            if curr_locus < 0:
                if not self.locus_list:
                    raise RuntimeError("locus_list is empty")
                for i, locus in enumerate(self.locus_list):
                    if locus >= self.snp_bottom:
                        curr_locus = locus
                        start_locus = locus
                        curr_locus_index = i
                        start_locus_index = i
                        break
            else:
                i = bisect_left(self.locus_list, curr_locus)
                if i < len(self.locus_list) and self.locus_list[i] == curr_locus:
                    curr_locus_index = i
                else:
                    if self.locus_list:
                        curr_locus = self.locus_list[0]
                        curr_locus_index = 0
                    else:
                        raise RuntimeError("locus_list is empty")

            if curr_locus < 0:
                log_debug(
                    f"Warning: curr_locus not found in partition {p} "
                    f"(snp_bottom={self.snp_bottom}); skipping"
                )
                continue

            if p_num + 1 < len(self.partitions):
                end_locus = self.partitions[p_num + 1][0]
                end_locus_index = -1
            else:
                end_locus_found = False
                for i in reversed(range(len(self.locus_list))):
                    if self.locus_list[i] <= self.snp_last:
                        end_locus = self.locus_list[i]
                        end_locus_index = i
                        end_locus_found = True
                        break
                if not end_locus_found:
                    end_locus_index = 0
                    end_locus = self.locus_list[0]

            log_debug(f"Precomputing for partition: {p}")

            _zero = decimal.Decimal(0) if self.use_decimal else 0.0

            while curr_locus <= end_locus:
                self._add_locus(curr_locus)

                in_range = (
                    curr_locus > self.snp_first or self.initial_breakpoint_index == 0
                ) and curr_locus <= self.snp_last
                if in_range:
                    for key in self.matrix.get(curr_locus, {}):
                        if key <= self.snp_top:
                            diag_curr = self.matrix[curr_locus].get(curr_locus, 0.0)
                            diag_key = self.matrix.get(key, {}).get(key, 0.0)
                            if diag_curr > 0 and diag_key > 0:
                                corr = self.matrix[curr_locus][key] / math.sqrt(
                                    diag_curr * diag_key
                                )
                                r2 = corr**2
                                self._add_val(
                                    decimal.Decimal(r2) if self.use_decimal else r2,
                                    curr_locus,
                                    key,
                                )
                else:
                    self._add_val(_zero, curr_locus, curr_locus)

                if curr_locus_index + 1 < len(self.locus_list):
                    curr_locus_index += 1
                    curr_locus = self.locus_list[curr_locus_index]
                else:
                    log_debug("curr_locus_index out of bounds")
                    break

            delete_loci_smaller_than_leanest(end_locus, self.matrix, self.locus_list)

        self.start_locus = start_locus
        self.start_locus_index = start_locus_index
        self.end_locus = end_locus
        self.end_locus_index = end_locus_index
        self.init_complete = True

    def _init_search_array(self) -> None:
        """Precompute local-search deltas with exact legacy locus semantics."""
        log_debug("Start local search init (array)")
        self.precompute_stats = LocalSearchPrecomputeStats()
        if self.local_search_hdf5_partitions is not None:
            self.loaded_partition_count = len(self.local_search_hdf5_partitions)
            self.loaded_row_count = int(
                sum(
                    partition.source_row_count
                    for partition in self.local_search_hdf5_partitions
                )
            )
            loci, sum_vert, sum_horiz = self._precompute_array_from_hdf5_partitions(
                self.local_search_hdf5_partitions
            )
        elif self.local_search_partitions is None:
            load_start = time.perf_counter()
            partitions = self._local_covariance_partitions()
            self.precompute_stats.partition_load_seconds = (
                time.perf_counter() - load_start
            )
            self.loaded_partition_count = len(partitions)
            self.loaded_row_count = int(
                sum(partition.i_pos.size for partition in partitions)
            )
            loci, sum_vert, sum_horiz = self._precompute_array_from_partitions(
                partitions
            )
        else:
            self.loaded_partition_count = len(self.local_search_partitions)
            self.loaded_row_count = int(
                sum(
                    partition.source_row_count
                    for partition in self.local_search_partitions
                )
            )
            loci, sum_vert, sum_horiz = self._precompute_array_from_local_partitions(
                self.local_search_partitions
            )

        self._array_loci = loci
        self._array_sum_vert = sum_vert
        self._array_sum_horiz = sum_horiz
        self.precomputed["locus_list"] = loci.tolist()
        self.init_complete = True

    def _local_covariance_partitions(self) -> tuple[CovariancePartition, ...]:
        if self.covariance_cache is None:
            return load_covariance_partitions(
                self.name,
                self.store,
                self.partitions,
                snp_first=self.snp_bottom,
                snp_last=self.snp_top,
            )

        by_bounds = {
            (partition.start, partition.end): partition
            for partition in self.covariance_cache.partition_arrays
        }
        missing = [
            (start, end)
            for start, end in self.partitions
            if (start, end) not in by_bounds
        ]
        if missing:
            raise ValueError(
                "Chromosome covariance cache is missing local-search "
                f"partition(s): {missing}"
            )
        return tuple(by_bounds[(start, end)] for start, end in self.partitions)

    def _precompute_array_from_partitions(
        self,
        partitions: tuple[CovariancePartition, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        canonicalize_start = time.perf_counter()
        local_partitions = tuple(
            local_search_partition(partition) for partition in partitions
        )
        self.precompute_stats.canonicalize_seconds += (
            time.perf_counter() - canonicalize_start
        )
        return self._precompute_array_from_local_partitions(local_partitions)

    def _precompute_array_from_local_partitions(
        self,
        local_partitions: tuple[LocalSearchPartition, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute local-search arrays from canonical partition slices."""
        active_partitions: list[LocalSearchPartition] = []
        active_min_lo = -(2**63)
        active_loci = np.array([], dtype=np.int64)
        precomputed_loci: list[int] = []
        planned_segments: list[_LocalSearchSegment] = []

        last_p_num = -1
        for p_num_init in range(len(local_partitions) - 1):
            if self.snp_bottom >= local_partitions[p_num_init + 1].start:
                append_start = time.perf_counter()
                active_partitions.append(local_partitions[p_num_init])
                active_loci = _active_loci_from_partitions(
                    active_partitions, active_min_lo
                )
                self.precompute_stats.append_seconds += (
                    time.perf_counter() - append_start
                )
                self.precompute_stats.active_rows_peak = max(
                    self.precompute_stats.active_rows_peak,
                    _active_row_count_from_partitions(active_partitions, active_min_lo),
                )
                last_p_num = p_num_init
            else:
                break

        curr_locus = -1
        start_locus = -1
        start_locus_index = -1
        end_locus = -1
        end_locus_index = -1

        for p_num in range(last_p_num + 1, len(local_partitions)):
            append_start = time.perf_counter()
            active_partitions.append(local_partitions[p_num])
            active_loci = _active_loci_from_partitions(active_partitions, active_min_lo)
            self.precompute_stats.append_seconds += time.perf_counter() - append_start
            self.precompute_stats.active_rows_peak = max(
                self.precompute_stats.active_rows_peak,
                _active_row_count_from_partitions(active_partitions, active_min_lo),
            )

            if curr_locus < 0:
                if active_loci.size == 0:
                    raise RuntimeError("locus_list is empty")
                curr_locus_index = int(
                    np.searchsorted(active_loci, self.snp_bottom, side="left")
                )
                if curr_locus_index >= active_loci.size:
                    log_debug(
                        "Warning: curr_locus not found in partition "
                        f"{self.partitions[p_num]} (snp_bottom={self.snp_bottom}); "
                        "skipping"
                    )
                    continue
                curr_locus = int(active_loci[curr_locus_index])
                start_locus = curr_locus
                start_locus_index = curr_locus_index
            else:
                curr_locus_index = int(
                    np.searchsorted(active_loci, curr_locus, side="left")
                )
                if (
                    curr_locus_index >= active_loci.size
                    or int(active_loci[curr_locus_index]) != curr_locus
                ):
                    if active_loci.size == 0:
                        raise RuntimeError("locus_list is empty")
                    curr_locus_index = 0
                    curr_locus = int(active_loci[0])

            if p_num + 1 < len(local_partitions):
                end_locus = local_partitions[p_num + 1].start
                end_locus_index = -1
            else:
                end_idx = int(np.searchsorted(active_loci, self.snp_last, side="right"))
                if end_idx > 0:
                    end_locus_index = end_idx - 1
                    end_locus = int(active_loci[end_locus_index])
                else:
                    end_locus_index = 0
                    end_locus = int(active_loci[0])

            segment_end_idx = int(np.searchsorted(active_loci, end_locus, side="right"))
            if curr_locus_index < segment_end_idx:
                segment_loci = active_loci[curr_locus_index:segment_end_idx]
                loci_start = len(precomputed_loci)
                precomputed_loci.extend(int(locus) for locus in segment_loci)
                planned_segments.append(
                    _LocalSearchSegment(
                        loci_start=loci_start,
                        loci_stop=len(precomputed_loci),
                        active_min_lo=active_min_lo,
                        active_partitions=tuple(active_partitions),
                    )
                )

                if segment_end_idx < active_loci.size:
                    curr_locus_index = segment_end_idx
                    curr_locus = int(active_loci[curr_locus_index])
                else:
                    log_debug("curr_locus_index out of bounds")
                    break

            active_min_lo = end_locus
            active_partitions = [
                partition
                for partition in active_partitions
                if partition.end >= active_min_lo
            ]
            active_loci = _active_loci_from_partitions(active_partitions, active_min_lo)

        loci = np.asarray(precomputed_loci, dtype=np.int64)
        accumulator = DenseLocalSearchAccumulator(loci, self.precompute_stats)
        min_eligible_lo = (
            self.snp_first if self.initial_breakpoint_index == 0 else self.snp_first + 1
        )
        for segment in planned_segments:
            segment_loci = loci[segment.loci_start : segment.loci_stop]
            if segment_loci.size == 0:
                continue
            lo_min = max(int(segment_loci[0]), min_eligible_lo)
            lo_max = min(int(segment_loci[-1]), self.snp_last)
            if lo_min > lo_max:
                continue
            # This planning pass only ever builds segments from
            # LocalSearchPartition (see the sibling HDF5-chunked pass below).
            active_partition_list = cast(
                "list[LocalSearchPartition]", list(segment.active_partitions)
            )
            append_start = time.perf_counter()
            active_lo, active_hi, active_shrink = _segment_rows_from_partitions(
                active_partition_list,
                segment.active_min_lo,
                lo_min,
                lo_max,
            )
            self.precompute_stats.append_seconds += time.perf_counter() - append_start
            diagonal_start = time.perf_counter()
            diag_pos, diag_val = _active_diagonal_from_partitions(
                active_partition_list,
                segment.active_min_lo,
            )
            self.precompute_stats.diagonal_seconds += (
                time.perf_counter() - diagonal_start
            )
            _add_array_segment_values(
                segment_loci,
                active_lo,
                active_hi,
                active_shrink,
                diag_pos,
                diag_val,
                self.snp_first,
                self.snp_last,
                self.snp_top,
                self.initial_breakpoint_index == 0,
                accumulator,
                stats=self.precompute_stats,
            )
        self.start_locus = start_locus
        self.start_locus_index = start_locus_index
        self.end_locus = end_locus
        self.end_locus_index = end_locus_index
        return loci, accumulator.sum_vert, accumulator.sum_horiz

    def _precompute_array_from_hdf5_partitions(
        self,
        local_partitions: tuple[LocalSearchHDF5Partition, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute local-search arrays from HDF5 partition row chunks."""
        with _open_hdf5_reader_pool(local_partitions) as readers_by_partition:
            self.precompute_stats.hdf5_reader_open_count += len(readers_by_partition)
            return self._precompute_array_from_hdf5_partitions_with_readers(
                local_partitions,
                readers_by_partition,
            )

    def _plan_hdf5_segments(
        self,
        local_partitions: tuple[LocalSearchHDF5Partition, ...],
    ) -> tuple[
        np.ndarray,
        list[_LocalSearchSegment],
        int,
        int,
        int,
        int,
    ]:
        """Plan locus grid and active partition segments without reading HDF5 rows."""
        active_partitions: list[LocalSearchHDF5Partition] = []
        active_min_lo = -(2**63)
        active_loci = np.array([], dtype=np.int64)
        precomputed_loci: list[int] = []
        planned_segments: list[_LocalSearchSegment] = []

        last_p_num = -1
        for p_num_init in range(len(local_partitions) - 1):
            if self.snp_bottom >= local_partitions[p_num_init + 1].start:
                append_start = time.perf_counter()
                active_partitions.append(local_partitions[p_num_init])
                active_loci = _active_loci_from_hdf5_partitions(
                    active_partitions, active_min_lo
                )
                self.precompute_stats.append_seconds += (
                    time.perf_counter() - append_start
                )
                self.precompute_stats.active_rows_peak = max(
                    self.precompute_stats.active_rows_peak,
                    _active_row_count_from_hdf5_partitions(
                        active_partitions, active_min_lo
                    ),
                )
                last_p_num = p_num_init
            else:
                break

        curr_locus = -1
        start_locus = -1
        start_locus_index = -1
        end_locus = -1
        end_locus_index = -1

        for p_num in range(last_p_num + 1, len(local_partitions)):
            append_start = time.perf_counter()
            active_partitions.append(local_partitions[p_num])
            active_loci = _active_loci_from_hdf5_partitions(
                active_partitions, active_min_lo
            )
            self.precompute_stats.append_seconds += time.perf_counter() - append_start
            self.precompute_stats.active_rows_peak = max(
                self.precompute_stats.active_rows_peak,
                _active_row_count_from_hdf5_partitions(
                    active_partitions, active_min_lo
                ),
            )

            if curr_locus < 0:
                if active_loci.size == 0:
                    raise RuntimeError("locus_list is empty")
                curr_locus_index = int(
                    np.searchsorted(active_loci, self.snp_bottom, side="left")
                )
                if curr_locus_index >= active_loci.size:
                    log_debug(
                        "Warning: curr_locus not found in partition "
                        f"{self.partitions[p_num]} (snp_bottom={self.snp_bottom}); "
                        "skipping"
                    )
                    continue
                curr_locus = int(active_loci[curr_locus_index])
                start_locus = curr_locus
                start_locus_index = curr_locus_index
            else:
                curr_locus_index = int(
                    np.searchsorted(active_loci, curr_locus, side="left")
                )
                if (
                    curr_locus_index >= active_loci.size
                    or int(active_loci[curr_locus_index]) != curr_locus
                ):
                    if active_loci.size == 0:
                        raise RuntimeError("locus_list is empty")
                    curr_locus_index = 0
                    curr_locus = int(active_loci[0])

            if p_num + 1 < len(local_partitions):
                end_locus = local_partitions[p_num + 1].start
                end_locus_index = -1
            else:
                end_idx = int(np.searchsorted(active_loci, self.snp_last, side="right"))
                if end_idx > 0:
                    end_locus_index = end_idx - 1
                    end_locus = int(active_loci[end_locus_index])
                else:
                    end_locus_index = 0
                    end_locus = int(active_loci[0])

            segment_end_idx = int(np.searchsorted(active_loci, end_locus, side="right"))
            if curr_locus_index < segment_end_idx:
                segment_loci = active_loci[curr_locus_index:segment_end_idx]
                loci_start = len(precomputed_loci)
                precomputed_loci.extend(int(locus) for locus in segment_loci)
                planned_segments.append(
                    _LocalSearchSegment(
                        loci_start=loci_start,
                        loci_stop=len(precomputed_loci),
                        active_min_lo=active_min_lo,
                        active_partitions=tuple(active_partitions),
                    )
                )

                if segment_end_idx < active_loci.size:
                    curr_locus_index = segment_end_idx
                    curr_locus = int(active_loci[curr_locus_index])
                else:
                    log_debug("curr_locus_index out of bounds")
                    break

            active_min_lo = end_locus
            active_partitions = [
                partition
                for partition in active_partitions
                if partition.end >= active_min_lo
            ]
            active_loci = _active_loci_from_hdf5_partitions(
                active_partitions, active_min_lo
            )

        loci = np.asarray(precomputed_loci, dtype=np.int64)
        return (
            loci,
            planned_segments,
            start_locus,
            start_locus_index,
            end_locus,
            end_locus_index,
        )

    def _precompute_array_from_hdf5_partitions_with_readers(
        self,
        local_partitions: tuple[LocalSearchHDF5Partition, ...],
        readers_by_partition: _HDF5ReaderPool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Precompute local-search arrays from HDF5 partition row chunks."""
        (
            loci,
            planned_segments,
            start_locus,
            start_locus_index,
            end_locus,
            end_locus_index,
        ) = self._plan_hdf5_segments(local_partitions)
        accumulator = DenseLocalSearchAccumulator(loci, self.precompute_stats)
        min_eligible_lo = (
            self.snp_first if self.initial_breakpoint_index == 0 else self.snp_first + 1
        )
        for segment in planned_segments:
            segment_loci = loci[segment.loci_start : segment.loci_stop]
            if segment_loci.size == 0:
                continue
            if (
                max(int(segment_loci[0]), min_eligible_lo)
                > min(int(segment_loci[-1]), self.snp_last)
            ):
                continue
            # This planning pass only ever builds segments from
            # LocalSearchHDF5Partition (see the sibling array-based pass above).
            active_partition_list = cast(
                "list[LocalSearchHDF5Partition]", list(segment.active_partitions)
            )
            diagonal_start = time.perf_counter()
            diag_pos, diag_val = _active_diagonal_from_hdf5_partitions(
                active_partition_list,
                segment.active_min_lo,
            )
            self.precompute_stats.diagonal_seconds += (
                time.perf_counter() - diagonal_start
            )
            accumulator_start = time.perf_counter()
            _add_hdf5_segment_values(
                segment_loci,
                active_partition_list,
                segment.active_min_lo,
                diag_pos,
                diag_val,
                self.snp_first,
                self.snp_last,
                self.snp_top,
                self.initial_breakpoint_index == 0,
                accumulator,
                readers_by_partition=readers_by_partition,
                stats=self.precompute_stats,
            )
            self.precompute_stats.accumulator_seconds += (
                time.perf_counter() - accumulator_start
            )
        self.start_locus = start_locus
        self.start_locus_index = start_locus_index
        self.end_locus = end_locus
        self.end_locus_index = end_locus_index
        return loci, accumulator.sum_vert, accumulator.sum_horiz

    def _add_val(self, val: decimal.Decimal | float, curr_locus: int, key: int) -> None:
        zero = decimal.Decimal(0) if self.use_decimal else 0.0
        for loc in (curr_locus, key):
            if loc not in self.precomputed["data"]:
                self.precomputed["data"][loc] = {
                    "sum_vert": zero,
                    "sum_horiz": zero,
                }
        self.precomputed["data"][curr_locus]["sum_vert"] += val
        self.precomputed["data"][key]["sum_horiz"] += val

    def _add_locus(self, locus: int) -> None:
        self.precomputed["locus_list"].append(locus)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self) -> tuple[int | None, dict[str, decimal.Decimal | float] | None]:
        """Find the locally-optimal breakpoint position.

        Returns:
            ``(best_position, metric_details)`` where *metric_details* has keys
            ``sum`` and ``N_zero``.  Returns the initial breakpoint unchanged if
            no better position is found.
        """
        if not self.init_complete:
            log_debug("init_search() not called — running automatically")
            self.init_search()

        if not self.use_decimal and self._array_loci is not None:
            return self._search_array()

        log_debug("Starting local search")
        locus_list = self.precomputed["locus_list"]

        try:
            snp_bottom_ind = find_ge_ind(locus_list, self.snp_bottom)
            snp_top_ind = find_le_ind(locus_list, self.snp_top)
        except ValueError as exc:
            log_msg(f"Error finding bounds in precomputed locus_list: {exc}")
            log_msg(f"snp_bottom={self.snp_bottom} snp_top={self.snp_top}")
            log_msg("Returning initial breakpoint unchanged")
            return self.breakpoints[self.initial_breakpoint_index], None

        bp_ind = find_le_ind(
            locus_list, self.breakpoints[self.initial_breakpoint_index]
        )
        init_bp_locus = locus_list[bp_ind]

        curr_sum = self.total_sum
        curr_n = self.total_n

        # use_decimal keeps total_sum/total_n purely Decimal or purely float
        # at runtime (see __init__); mypy can't see that invariant across
        # the two branches below.
        min_metric: decimal.Decimal | float
        if self.use_decimal:
            min_metric = decimal.Decimal(self.total_sum) / decimal.Decimal(self.total_n)
        else:
            min_metric = self.total_sum / self.total_n  # type: ignore[operator]

        min_breakpoint: int | None = None
        min_metric_details: dict[str, decimal.Decimal | float] = {
            "sum": self.total_sum,
            "N_zero": self.total_n,
        }
        min_distance_right = 0

        # Search RIGHT
        log_debug("Searching right...")
        if bp_ind + 1 < len(locus_list):
            curr_loc_ind = bp_ind + 1
            curr_loc = locus_list[curr_loc_ind]

            while curr_loc <= self.snp_last:
                data = self.precomputed["data"]
                curr_sum = (
                    curr_sum - data[curr_loc]["sum_horiz"] + data[curr_loc]["sum_vert"]
                )
                horiz_n = curr_loc_ind - snp_bottom_ind - 1
                vert_n = snp_top_ind - curr_loc_ind
                curr_n = curr_n - horiz_n + vert_n

                if curr_n > 0:
                    if self.use_decimal:
                        curr_metric = decimal.Decimal(curr_sum) / decimal.Decimal(
                            curr_n
                        )
                    else:
                        curr_metric = curr_sum / curr_n

                    if curr_metric < min_metric:
                        min_metric = curr_metric
                        min_breakpoint = curr_loc
                        min_metric_details = {"sum": curr_sum, "N_zero": curr_n}
                        min_distance_right = curr_loc - init_bp_locus

                if curr_loc_ind + 1 < len(locus_list):
                    curr_loc_ind += 1
                    curr_loc = locus_list[curr_loc_ind]
                else:
                    break
        else:
            log_msg("Warning: no loci to the right of initial breakpoint")

        # Reset for left search
        curr_sum = self.total_sum
        curr_n = self.total_n

        # Search LEFT
        log_debug("Searching left...")
        if bp_ind - 1 >= 0:
            curr_loc_ind = bp_ind - 1
            curr_loc = locus_list[curr_loc_ind]

            while curr_loc > self.snp_first:
                data = self.precomputed["data"]
                curr_sum = (
                    curr_sum + data[curr_loc]["sum_horiz"] - data[curr_loc]["sum_vert"]
                )
                horiz_n = curr_loc_ind - snp_bottom_ind - 1
                vert_n = snp_top_ind - curr_loc_ind
                curr_n = curr_n + horiz_n - vert_n

                if curr_n > 0:
                    if self.use_decimal:
                        curr_metric = decimal.Decimal(curr_sum) / decimal.Decimal(
                            curr_n
                        )
                    else:
                        curr_metric = curr_sum / curr_n

                    left_dist = init_bp_locus - curr_loc
                    if curr_metric < min_metric or (
                        curr_metric == min_metric and left_dist < min_distance_right
                    ):
                        min_metric = curr_metric
                        min_breakpoint = curr_loc
                        min_metric_details = {"sum": curr_sum, "N_zero": curr_n}
                        min_distance_right = left_dist

                if curr_loc_ind - 1 >= 0:
                    curr_loc_ind -= 1
                    curr_loc = locus_list[curr_loc_ind]
                else:
                    break
        else:
            log_msg("Warning: no loci to the left of initial breakpoint")

        self.search_complete = True
        log_debug("Search done")
        return min_breakpoint, min_metric_details

    def _search_array(
        self,
    ) -> tuple[int | None, dict[str, decimal.Decimal | float] | None]:
        log_debug("Starting local search (array)")
        loci = self._array_loci
        sum_vert = self._array_sum_vert
        sum_horiz = self._array_sum_horiz
        if loci is None or sum_vert is None or sum_horiz is None or loci.size == 0:
            log_msg("Array local search has no loci; keeping original")
            return self.breakpoints[self.initial_breakpoint_index], None
        if self.total_n <= 0:
            log_msg("Array local search has no valid denominator; keeping original")
            return self.breakpoints[self.initial_breakpoint_index], None

        try:
            snp_bottom_ind = int(np.searchsorted(loci, self.snp_bottom, side="left"))
            snp_top_ind = int(np.searchsorted(loci, self.snp_top, side="right") - 1)
            if snp_bottom_ind >= loci.size or snp_top_ind < 0:
                raise ValueError("bounds not found")
            bp_ind = int(
                np.searchsorted(
                    loci,
                    self.breakpoints[self.initial_breakpoint_index],
                    side="right",
                )
                - 1
            )
            if bp_ind < 0:
                raise ValueError("breakpoint not found")
        except ValueError as exc:
            log_msg(f"Error finding bounds in array local search: {exc}")
            log_msg("Returning initial breakpoint unchanged")
            return self.breakpoints[self.initial_breakpoint_index], None

        init_bp_locus = int(loci[bp_ind])
        # _search_array is only reached when not self.use_decimal (see
        # search() above), so these are always float at runtime.
        min_metric = self.total_sum / self.total_n  # type: ignore[operator]
        min_breakpoint: int | None = None
        min_metric_details: dict[str, decimal.Decimal | float] = {
            "sum": self.total_sum,
            "N_zero": self.total_n,
        }
        min_distance_right = 0

        scale_ref = max(abs(float(self.total_sum)), 1.0)
        extreme_sums = False
        if sum_vert.size:
            max_v = float(np.max(np.abs(sum_vert)))
            max_h = float(np.max(np.abs(sum_horiz)))
            extreme_sums = (
                (not np.isfinite(max_v))
                or (not np.isfinite(max_h))
                or max(max_v, max_h) > 1e10 * scale_ref
            )

        right_stop = int(np.searchsorted(loci, self.snp_last, side="right"))
        if bp_ind + 1 < right_stop:
            right_idx = np.arange(bp_ind + 1, right_stop, dtype=np.int64)
            sum_delta = np.cumsum(-sum_horiz[right_idx] + sum_vert[right_idx])
            n_delta = np.cumsum(
                -(right_idx - snp_bottom_ind - 1) + (snp_top_ind - right_idx)
            )
            sums = self.total_sum + sum_delta
            ns = self.total_n + n_delta
            valid = (ns > 0) & np.isfinite(sums)
            if extreme_sums:
                # Reject catastrophic float64 cancellation residuals (e.g.
                # -1e221 after crossing a 1e237 non-monotonic genetic-map spike).
                valid &= sums >= 0.0
            if np.any(valid):
                valid_metrics = sums[valid] / ns[valid]
                best_valid = int(np.argmin(valid_metrics))
                valid_idx = np.flatnonzero(valid)
                best = int(valid_idx[best_valid])
            else:
                best = -1
            if best >= 0 and valid_metrics[best_valid] < min_metric:
                min_metric = float(valid_metrics[best_valid])
                min_breakpoint = int(loci[right_idx[best]])
                min_metric_details = {
                    "sum": float(sums[best]),
                    "N_zero": float(ns[best]),
                }
                min_distance_right = min_breakpoint - init_bp_locus
        else:
            log_msg("Warning: no loci to the right of initial breakpoint")

        left_start = int(np.searchsorted(loci, self.snp_first, side="right"))
        if left_start < bp_ind:
            left_idx = np.arange(bp_ind - 1, left_start - 1, -1, dtype=np.int64)
            sum_delta = np.cumsum(sum_horiz[left_idx] - sum_vert[left_idx])
            n_delta = np.cumsum(
                (left_idx - snp_bottom_ind - 1) - (snp_top_ind - left_idx)
            )
            sums = self.total_sum + sum_delta
            ns = self.total_n + n_delta
            valid = (ns > 0) & np.isfinite(sums)
            if extreme_sums:
                valid &= sums >= 0.0
            metrics = np.empty_like(sums)
            metrics[valid] = sums[valid] / ns[valid]
            for pos, metric, curr_sum, curr_n, is_valid in zip(
                loci[left_idx],
                metrics,
                sums,
                ns,
                valid,
            ):
                if not is_valid:
                    continue
                left_dist = init_bp_locus - int(pos)
                if metric < min_metric or (
                    metric == min_metric and left_dist < min_distance_right
                ):
                    min_metric = float(metric)
                    min_breakpoint = int(pos)
                    min_metric_details = {
                        "sum": float(curr_sum),
                        "N_zero": float(curr_n),
                    }
                    min_distance_right = left_dist
        else:
            log_msg("Warning: no loci to the left of initial breakpoint")

        self.search_complete = True
        log_debug("Search done")
        return min_breakpoint, min_metric_details


@dataclass
class _SweepSegmentState:
    """Mutable per-segment accumulation state shared across its partitions."""

    snp_top: int
    diag_pos: np.ndarray
    diag_val: np.ndarray
    accumulator: DenseLocalSearchAccumulator
    first_seen: _FirstSeenPairFilter | None
    remaining_partitions: int
    diag_index: _PositionIndex | None = None

    def get_diag_index(self) -> _PositionIndex:
        if self.diag_index is None:
            self.diag_index = _PositionIndex(self.diag_pos)
        return self.diag_index


@dataclass(frozen=True)
class _SweepConsumer:
    """One (segment, partition) binding during a partition-centric sweep."""

    lo_min: int
    lo_max: int
    forget_below: int
    remember_from: int
    state: _SweepSegmentState


def run_hdf5_local_search_batch(
    chr_name: str,
    batch: list[tuple[int, int, int]],
    breakpoint_loci: list[int],
    total_sum: decimal.Decimal | float | int,
    total_n: decimal.Decimal | float | int,
    store: CovarianceStore,
    subset_name: str = "local_search",
    chunk_rows: int = 1_000_000,
) -> list[tuple[int, tuple[int, dict[str, decimal.Decimal | float] | None]]]:
    """Run a contiguous batch of array local-search breakpoints in one partition sweep.

    Each HDF5 covariance partition touched by the batch is opened, read, and
    decompressed at most once, feeding its chunks in ascending partition and row
    order into every active breakpoint window that overlaps it.
    """
    results: dict[int, tuple[int, dict[str, decimal.Decimal | float] | None]] = {}
    prepared: list[tuple[int, LocalSearch]] = []
    unique_bounds: set[tuple[int, int]] = set()

    for idx, start, stop in batch:
        try:
            ls = LocalSearch(
                chr_name,
                start,
                stop,
                idx,
                breakpoint_loci,
                total_sum,
                total_n,
                store,
                use_decimal=False,
            )
            prepared.append((idx, ls))
            unique_bounds.update(ls.partitions)
        except Exception as exc:
            log_msg(
                f"LocalSearch error at index {idx} during setup: {exc}; "
                "keeping original"
            )
            results[idx] = (breakpoint_loci[idx], None)

    if not prepared:
        return [(idx, results[idx]) for idx, _, _ in batch]

    sorted_bounds = sorted(unique_bounds)
    part_meta: dict[tuple[int, int], LocalSearchHDF5Partition] = {
        bounds: local_search_hdf5_partition(chr_name, store, bounds[0], bounds[1])
        for bounds in sorted_bounds
    }

    consumers_by_partition: dict[tuple[int, int], list[_SweepConsumer]] = {}
    planned_jobs: list[
        tuple[int, LocalSearch, np.ndarray, DenseLocalSearchAccumulator]
    ] = []

    for idx, ls in prepared:
        try:
            local_parts = tuple(part_meta[b] for b in ls.partitions)
            ls.loaded_partition_count = len(local_parts)
            ls.loaded_row_count = int(sum(p.source_row_count for p in local_parts))
            (
                loci,
                planned_segments,
                start_locus,
                start_locus_index,
                end_locus,
                end_locus_index,
            ) = ls._plan_hdf5_segments(local_parts)
            ls.start_locus = start_locus
            ls.start_locus_index = start_locus_index
            ls.end_locus = end_locus
            ls.end_locus_index = end_locus_index

            accumulator = DenseLocalSearchAccumulator(loci, ls.precompute_stats)
            min_eligible_lo = (
                ls.snp_first if ls.initial_breakpoint_index == 0 else ls.snp_first + 1
            )
            for segment in planned_segments:
                segment_loci = loci[segment.loci_start : segment.loci_stop]
                if segment_loci.size == 0:
                    continue
                lo_min = max(int(segment_loci[0]), min_eligible_lo)
                lo_max = min(int(segment_loci[-1]), ls.snp_last)
                if lo_min > lo_max:
                    continue
                active_partition_list = cast(
                    "list[LocalSearchHDF5Partition]", list(segment.active_partitions)
                )
                diag_pos, diag_val = _active_diagonal_from_hdf5_partitions(
                    active_partition_list,
                    segment.active_min_lo,
                )
                if diag_pos.size == 0:
                    continue
                eff_lo_min = max(segment.active_min_lo, lo_min)
                if eff_lo_min > lo_max:
                    continue
                need_dedup = len(active_partition_list) > 1 and not all(
                    p.owned_only for p in active_partition_list
                )
                later_min_lo = [_NO_LATER_LO] * (len(active_partition_list) + 1)
                if need_dedup:
                    for p_idx in range(len(active_partition_list) - 1, -1, -1):
                        p_loci = active_partition_list[p_idx].loci
                        first_loc = int(p_loci[0]) if p_loci.size else _NO_LATER_LO
                        later_min_lo[p_idx] = min(first_loc, later_min_lo[p_idx + 1])
                seg_state = _SweepSegmentState(
                    snp_top=ls.snp_top,
                    diag_pos=diag_pos,
                    diag_val=diag_val,
                    accumulator=accumulator,
                    first_seen=_FirstSeenPairFilter() if need_dedup else None,
                    remaining_partitions=len(active_partition_list),
                )
                for p_idx, part in enumerate(active_partition_list):
                    key = (part.start, part.end)
                    consumers_by_partition.setdefault(key, []).append(
                        _SweepConsumer(
                            lo_min=eff_lo_min,
                            lo_max=lo_max,
                            forget_below=later_min_lo[p_idx],
                            remember_from=later_min_lo[p_idx + 1],
                            state=seg_state,
                        )
                    )
            planned_jobs.append((idx, ls, loci, accumulator))
        except Exception as exc:
            log_msg(
                f"LocalSearch error at index {idx} during planning: {exc}; "
                "keeping original"
            )
            results[idx] = (breakpoint_loci[idx], None)

    for bounds in sorted_bounds:
        consumers = consumers_by_partition.get(bounds)
        if not consumers:
            continue
        for c in consumers:
            if c.state.first_seen is not None:
                c.state.first_seen.forget_below(c.forget_below)
        union_lo_min = min(c.lo_min for c in consumers)
        union_lo_max = max(c.lo_max for c in consumers)
        part = part_meta[bounds]
        with open_covariance_reader(part.path, part.start, part.end) as reader:
            for chunk in reader.iter_rows(union_lo_min, union_lo_max, chunk_rows):
                if chunk.lo.size == 0:
                    continue
                c0 = int(chunk.lo[0])
                c1 = int(chunk.lo[-1])
                for c in consumers:
                    if c1 < c.lo_min or c0 > c.lo_max:
                        continue
                    if c0 >= c.lo_min and c1 <= c.lo_max:
                        r_lo = chunk.lo
                        r_hi = chunk.hi
                        r_sh = chunk.shrink_ld
                    else:
                        left = int(np.searchsorted(chunk.lo, c.lo_min, side="left"))
                        right = int(np.searchsorted(chunk.lo, c.lo_max, side="right"))
                        if left >= right:
                            continue
                        r_lo = chunk.lo[left:right]
                        r_hi = chunk.hi[left:right]
                        r_sh = chunk.shrink_ld[left:right]
                    if int(r_hi.max()) > c.state.snp_top:
                        eligible = r_hi <= c.state.snp_top
                        if not np.any(eligible):
                            continue
                        r_lo = r_lo[eligible]
                        r_hi = r_hi[eligible]
                        r_sh = r_sh[eligible]
                    if c.state.first_seen is not None:
                        keep = c.state.first_seen.mask(
                            r_lo,
                            r_hi,
                            remember_from=c.remember_from,
                            sorted_input=True,
                        )
                        if keep is not None:
                            kept_count = int(np.count_nonzero(keep))
                            if kept_count == 0:
                                continue
                            if kept_count < r_lo.size:
                                r_lo = r_lo[keep]
                                r_hi = r_hi[keep]
                                r_sh = r_sh[keep]
                    _add_row_chunk_values(
                        r_lo,
                        r_hi,
                        r_sh,
                        c.state.get_diag_index(),
                        c.state.diag_val,
                        c.state.accumulator,
                    )
        for c in consumers:
            c.state.remaining_partitions -= 1
            if c.state.remaining_partitions <= 0:
                c.state.diag_index = None
                c.state.first_seen = None

    for idx, ls, loci, accumulator in planned_jobs:
        try:
            ls._array_loci = loci
            ls._array_sum_vert = accumulator.sum_vert
            ls._array_sum_horiz = accumulator.sum_horiz
            ls.precomputed["locus_list"] = loci.tolist()
            ls.init_complete = True
            bp, m = ls.search()
            results[idx] = (bp if bp is not None else breakpoint_loci[idx], m)
        except Exception as exc:
            log_msg(
                f"LocalSearch error at index {idx} during search: {exc}; "
                "keeping original"
            )
            results[idx] = (breakpoint_loci[idx], None)

    return [(idx, results[idx]) for idx, _, _ in batch]
