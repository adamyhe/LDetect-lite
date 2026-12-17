"""Array-backed covariance helpers for metric and local search."""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ldetect_lite._util.logging import log_debug
from ldetect_lite._util.sorted_unique import unique_loci
from ldetect_lite.io.covariance import MetricDict
from ldetect_lite.io.covariance_hdf5 import open_covariance_reader
from ldetect_lite.io.partitions import CovarianceStore

_DEFAULT_CHUNK_ROWS = 1_000_000
_METRIC_WORKER_BREAKPOINTS: np.ndarray | None = None
_METRIC_WORKER_DIAG_POS: np.ndarray | None = None
_METRIC_WORKER_DIAG_VAL: np.ndarray | None = None


@dataclass(frozen=True)
class CovariancePartition:
    """Raw covariance arrays for one partition."""

    start: int
    end: int
    i_pos: np.ndarray
    j_pos: np.ndarray
    shrink_ld: np.ndarray


@dataclass(frozen=True)
class OwnedIndex:
    """Index-only view of a chromosome's covariance partitions.

    ``loci`` are the owned partitions' ``lo`` index values in range;
    ``diag_pos``/``diag_val`` are the unique owned diagonal entries (first
    occurrence winning); ``partition_max_hi`` records each partition's
    persisted ``max_hi`` attribute when available (``None`` for legacy caches).
    """

    loci: np.ndarray
    diag_pos: np.ndarray
    diag_val: np.ndarray
    partition_max_hi: tuple[int | None, ...] = ()
    loci_index_seconds: float = 0.0
    diag_read_seconds: float = 0.0
    index_read_seconds: float = 0.0


@dataclass(frozen=True)
class LocalSearchPartition:
    """Canonical covariance rows and diagonals for array local search.

    Rows use lower/upper endpoints, are sorted by ``(lo, hi)``, and keep the
    first value for duplicate endpoint pairs to match the legacy array path.
    ``loci`` contains the sorted unique row ``lo`` values and is used to build
    active local-search segment boundaries without rebuilding full row arrays.
    """

    start: int
    end: int
    source_row_count: int
    lo: np.ndarray
    hi: np.ndarray
    shrink_ld: np.ndarray
    loci: np.ndarray
    diag_pos: np.ndarray
    diag_val: np.ndarray


@dataclass(frozen=True)
class ChromosomeCovariance:
    """Chromosome-level covariance cache for vector and metric calculations."""

    loci: np.ndarray
    i_pos: np.ndarray
    j_pos: np.ndarray
    r2: np.ndarray
    partitions: tuple[tuple[int, int], ...]
    partition_arrays: tuple[CovariancePartition, ...]


@dataclass(frozen=True)
class _MetricPartitionResult:
    p_index: int
    total_sum: float
    n_nonzero: int
    rows_read: int
    pair_rows: int
    normalized_rows: int
    crossing_rows: int
    row_read_seconds: float
    normalize_seconds: float
    crossing_seconds: float


CovarianceArrays = ChromosomeCovariance


def _position_array(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.dtype == np.int32:
        return arr
    if not np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.int64, copy=False)
    if arr.size == 0:
        return arr.astype(np.int32, copy=False)

    int32_info = np.iinfo(np.int32)
    if int(arr.min()) >= int32_info.min and int(arr.max()) <= int32_info.max:
        return arr.astype(np.int32, copy=False)
    return arr.astype(np.int64, copy=False)


def _load_partition_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Covariance partition {path} is missing. Array-backed covariance "
            "operations require HDF5 covariance partitions; regenerate covariance "
            "with `ldetect run` or `ldetect calc-covariance`."
        )

    start, end = _partition_bounds_from_path(path)
    with open_covariance_reader(path, start, end) as reader:
        rows = reader.read_all()
        return (
            _position_array(rows.lo),
            _position_array(rows.hi),
            np.asarray(rows.shrink_ld, dtype=np.float64),
        )


def _partition_bounds_from_path(path: Path) -> tuple[int, int]:
    try:
        parts = path.stem.split(".")
        return int(parts[-2]), int(parts[-1])
    except Exception as exc:
        raise ValueError(f"Cannot infer partition bounds from {path}") from exc


def local_search_partition(partition: CovariancePartition) -> LocalSearchPartition:
    """Return a sorted, deduplicated view of one partition for local search."""
    lo, hi, shrink = canonical_local_search_rows(
        partition.i_pos,
        partition.j_pos,
        partition.shrink_ld,
    )
    diag_mask = lo == hi
    return LocalSearchPartition(
        start=partition.start,
        end=partition.end,
        source_row_count=int(partition.i_pos.size),
        lo=lo,
        hi=hi,
        shrink_ld=shrink,
        loci=_unique_sorted(lo),
        diag_pos=lo[diag_mask],
        diag_val=shrink[diag_mask],
    )


def _unique_sorted(values: np.ndarray) -> np.ndarray:
    """Return unique values from an already sorted array as int64 positions."""
    if values.size == 0:
        return np.array([], dtype=np.int64)
    if values.size == 1:
        return values.astype(np.int64, copy=False)
    keep = np.ones(values.size, dtype=bool)
    keep[1:] = values[1:] != values[:-1]
    return values[keep].astype(np.int64, copy=False)


def canonical_local_search_rows(
    i_pos: np.ndarray,
    j_pos: np.ndarray,
    shrink_ld: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize covariance rows as sorted unique lower/upper endpoints.

    Duplicate endpoint pairs keep the first value from the input arrays.  The
    returned position dtype follows :func:`_position_array`, preserving
    ``int32`` when every position fits.
    """
    i_pos = _position_array(i_pos)
    j_pos = _position_array(j_pos)
    if i_pos.size == 0:
        dtype = np.result_type(i_pos.dtype, j_pos.dtype)
        return (
            np.array([], dtype=dtype),
            np.array([], dtype=dtype),
            np.array([], dtype=np.float64),
        )

    if np.all(i_pos <= j_pos):
        lo = i_pos.astype(np.result_type(i_pos.dtype, j_pos.dtype), copy=False)
        hi = j_pos.astype(lo.dtype, copy=False)
    elif np.all(j_pos <= i_pos):
        hi = i_pos.astype(np.result_type(i_pos.dtype, j_pos.dtype), copy=False)
        lo = j_pos.astype(hi.dtype, copy=False)
    else:
        dtype = np.result_type(i_pos.dtype, j_pos.dtype)
        lo = np.minimum(i_pos, j_pos).astype(dtype, copy=False)
        hi = np.maximum(i_pos, j_pos).astype(dtype, copy=False)
    shrink = np.asarray(shrink_ld, dtype=np.float64)

    original_order = np.arange(lo.size, dtype=np.int64)
    order = np.lexsort((original_order, hi, lo))
    lo = lo[order]
    hi = hi[order]
    shrink = shrink[order]

    keep = np.ones(lo.size, dtype=bool)
    keep[1:] = (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
    return lo[keep], hi[keep], shrink[keep]


def _slice_arrays_to_range(
    i_pos: np.ndarray,
    j_pos: np.ndarray,
    shrink: np.ndarray,
    snp_first: int | None,
    snp_last: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if snp_first is None and snp_last is None:
        return i_pos, j_pos, shrink

    if np.all(i_pos <= j_pos):
        lo = i_pos
        hi = j_pos
    else:
        lo = np.minimum(i_pos, j_pos)
        hi = np.maximum(i_pos, j_pos)
    mask = np.ones(i_pos.size, dtype=bool)
    if snp_first is not None:
        mask &= lo >= snp_first
    if snp_last is not None:
        mask &= hi <= snp_last
    return i_pos[mask], j_pos[mask], shrink[mask]


def load_covariance_arrays(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int,
    snp_last: int,
) -> ChromosomeCovariance:
    """Backward-compatible wrapper for the chromosome covariance cache."""
    return load_chromosome_covariance(name, store, partitions, snp_first, snp_last)


def load_covariance_partitions(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int | None = None,
    snp_last: int | None = None,
) -> tuple[CovariancePartition, ...]:
    """Load raw covariance arrays for the requested partitions only."""
    return tuple(
        _load_chromosome_partitions(
            name,
            store,
            partitions,
            snp_first=snp_first,
            snp_last=snp_last,
        )
    )


def load_chromosome_covariance(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int,
    snp_last: int,
) -> ChromosomeCovariance:
    """Load relevant covariance rows and precompute r² values.

    The returned arrays include only rows whose endpoints are both inside
    ``[snp_first, snp_last]`` and whose diagonal values are positive.
    Diagonal rows are kept in ``loci`` discovery but excluded from pair arrays.
    """
    partition_arrays = _load_chromosome_partitions(name, store, partitions)
    loci, i_pos, j_pos, r2 = _metric_arrays_from_partitions(
        partition_arrays, partitions, snp_first, snp_last
    )
    return ChromosomeCovariance(
        loci=loci,
        i_pos=i_pos,
        j_pos=j_pos,
        r2=r2,
        partitions=tuple(partitions),
        partition_arrays=tuple(partition_arrays),
    )


def load_metric_covariance(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int,
    snp_last: int,
) -> ChromosomeCovariance:
    """Load only the arrays needed for metric calculations.

    Unlike :func:`load_chromosome_covariance`, this does not retain raw
    partition arrays.  It reads partitions in two passes: first to collect
    diagonal values, then to emit normalized pair rows.
    """
    loci, i_pos, j_pos, r2 = _metric_arrays_from_files(
        name, store, partitions, snp_first, snp_last
    )
    return ChromosomeCovariance(
        loci=loci,
        i_pos=i_pos,
        j_pos=j_pos,
        r2=r2,
        partitions=tuple(partitions),
        partition_arrays=(),
    )


def read_owned_index(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int,
    snp_last: int,
) -> OwnedIndex:
    """Read each partition's owned loci, diagonal index, and ``max_hi`` attr."""
    loci_chunks: list[np.ndarray] = []
    diag_pos_chunks: list[np.ndarray] = []
    diag_val_chunks: list[np.ndarray] = []
    partition_max_hi: list[int | None] = []
    index_read_seconds = 0.0
    loci_index_seconds = 0.0
    diag_read_seconds = 0.0

    for p_index, (start, end) in enumerate(partitions):
        path = store.partition_path(name, start, end)
        lower_min, lower_max, include_lower_min = _owned_bounds(
            partitions, p_index, snp_first, snp_last
        )
        with open_covariance_reader(path, start, end) as reader:
            index_start = time.perf_counter()
            partition_max_hi.append(reader.max_hi)
            loci = reader.read_loci()
            lower_owned = (
                loci >= lower_min if include_lower_min else loci > lower_min
            )
            loci_in_range = (
                (loci >= snp_first)
                & (loci <= snp_last)
                & lower_owned
                & (loci <= lower_max)
            )
            if np.any(loci_in_range):
                loci_chunks.append(loci[loci_in_range])
            loci_index_seconds += time.perf_counter() - index_start

            diag_start = time.perf_counter()
            diag_pos, diag_val = reader.read_diagonal()
            diag_in_range = (
                (diag_pos >= snp_first)
                & (diag_pos <= snp_last)
                & (diag_pos >= lower_min if include_lower_min else diag_pos > lower_min)
                & (diag_pos <= lower_max)
            )
            if np.any(diag_in_range):
                diag_pos_chunks.append(diag_pos[diag_in_range])
                diag_val_chunks.append(diag_val[diag_in_range])
            diag_read_seconds += time.perf_counter() - diag_start
            index_read_seconds += time.perf_counter() - index_start

    empty_i = np.array([], dtype=np.int64)
    empty_f = np.array([], dtype=np.float64)
    loci_all = np.unique(np.concatenate(loci_chunks)) if loci_chunks else empty_i
    if not diag_pos_chunks:
        return OwnedIndex(
            loci=loci_all,
            diag_pos=empty_i,
            diag_val=empty_f,
            partition_max_hi=tuple(partition_max_hi),
            loci_index_seconds=loci_index_seconds,
            diag_read_seconds=diag_read_seconds,
            index_read_seconds=index_read_seconds,
        )
    diag_pos = np.concatenate(diag_pos_chunks)
    diag_val = np.concatenate(diag_val_chunks)
    order = np.argsort(diag_pos, kind="stable")
    diag_pos = diag_pos[order]
    diag_val = diag_val[order]
    unique_diag_pos, unique_idx = np.unique(diag_pos, return_index=True)
    return OwnedIndex(
        loci=loci_all,
        diag_pos=unique_diag_pos,
        diag_val=diag_val[unique_idx],
        partition_max_hi=tuple(partition_max_hi),
        loci_index_seconds=loci_index_seconds,
        diag_read_seconds=diag_read_seconds,
        index_read_seconds=index_read_seconds,
    )


def _partition_can_cross(
    partitions: list[tuple[int, int]],
    p_index: int,
    snp_first: int,
    snp_last: int,
    breakpoints: np.ndarray,
    max_hi: int | None,
) -> bool:
    """Return whether partition *p_index* can contain any block-crossing row."""
    lower_min, lower_max, include_lower_min = _owned_bounds(
        partitions, p_index, snp_first, snp_last
    )
    eff_lo_min = max(snp_first, lower_min if include_lower_min else lower_min + 1)
    eff_lo_max = min(snp_last, lower_max)
    if eff_lo_min > eff_lo_max:
        return False
    eff_hi_max = snp_last if max_hi is None else min(snp_last, max_hi)
    if eff_lo_min >= eff_hi_max:
        return False
    bp_left = int(np.searchsorted(breakpoints, eff_lo_min, side="left"))
    bp_right = int(np.searchsorted(breakpoints, eff_hi_max, side="left"))
    return bp_left < bp_right


def metric_from_files(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int,
    snp_last: int,
    breakpoints: list[int],
    workers: int = 1,
    owned_index: OwnedIndex | None = None,
    executor: ProcessPoolExecutor | None = None,
) -> MetricDict:
    """Compute the LD block metric without materializing chromosome-wide pairs.

    The calculation reads each partition's small index (or reuses a caller-
    supplied :class:`OwnedIndex`), skips partitions that cannot contain any
    breakpoint-crossing pair, and streams only the remaining partitions with
    lazy ``shrink_ld`` reads.
    """
    bp = np.asarray(breakpoints, dtype=np.int64)
    if bp.size == 0:
        return {"sum": 0.0, "N_nonzero": 0, "N_zero": 0.0}

    row_read_seconds = 0.0
    normalize_seconds = 0.0
    crossing_seconds = 0.0
    rows_read = 0
    pair_rows = 0
    normalized_rows = 0
    crossing_rows = 0

    index = (
        owned_index
        if owned_index is not None
        else read_owned_index(name, store, partitions, snp_first, snp_last)
    )
    index_read_seconds = index.index_read_seconds
    loci_index_seconds = index.loci_index_seconds
    diag_read_seconds = index.diag_read_seconds
    if index.loci.size == 0:
        return {"sum": 0.0, "N_nonzero": 0, "N_zero": 0.0}

    n_zero = _metric_n_zero(index.loci, bp)
    if index.diag_pos.size == 0:
        return {"sum": 0.0, "N_nonzero": 0, "N_zero": n_zero}

    unique_diag_pos = index.diag_pos
    unique_diag_val = index.diag_val
    max_hi_by_part = (
        index.partition_max_hi
        if len(index.partition_max_hi) == len(partitions)
        else (None,) * len(partitions)
    )
    active_partitions = [
        (p_index, start, end)
        for p_index, (start, end) in enumerate(partitions)
        if _partition_can_cross(
            partitions,
            p_index,
            snp_first,
            snp_last,
            bp,
            max_hi_by_part[p_index],
        )
    ]

    total_sum = 0.0
    n_nonzero = 0
    worker_wait_seconds = 0.0
    worker_merge_seconds = 0.0
    metric_workers = max(1, int(workers))
    if not active_partitions:
        results: list[_MetricPartitionResult] = []
    elif metric_workers > 1 and len(active_partitions) > 1:
        worker_start = time.perf_counter()
        results = _metric_partition_results_parallel(
            name=name,
            store=store,
            partitions=partitions,
            active_partitions=active_partitions,
            snp_first=snp_first,
            snp_last=snp_last,
            breakpoints=bp,
            unique_diag_pos=unique_diag_pos,
            unique_diag_val=unique_diag_val,
            workers=metric_workers,
            executor=executor,
        )
        worker_wait_seconds += time.perf_counter() - worker_start
    else:
        results = [
            _metric_partition_result(
                name=name,
                store=store,
                partitions=partitions,
                p_index=p_index,
                start=start,
                end=end,
                snp_first=snp_first,
                snp_last=snp_last,
                breakpoints=bp,
                unique_diag_pos=unique_diag_pos,
                unique_diag_val=unique_diag_val,
            )
            for p_index, start, end in active_partitions
        ]

    for result in results:
        merge_start = time.perf_counter()
        total_sum += result.total_sum
        n_nonzero += result.n_nonzero
        rows_read += result.rows_read
        pair_rows += result.pair_rows
        normalized_rows += result.normalized_rows
        crossing_rows += result.crossing_rows
        row_read_seconds += result.row_read_seconds
        normalize_seconds += result.normalize_seconds
        crossing_seconds += result.crossing_seconds
        worker_merge_seconds += time.perf_counter() - merge_start

    log_debug(
        "metric_from_files profile "
        f"partitions={len(partitions)} active_partitions={len(active_partitions)} "
        f"rows_read={rows_read} pair_rows={pair_rows} "
        f"normalized_rows={normalized_rows} crossing_rows={crossing_rows} "
        f"metric_workers={metric_workers} "
        f"index_read_seconds={index_read_seconds:.6f} "
        f"loci_index_seconds={loci_index_seconds:.6f} "
        f"diag_read_seconds={diag_read_seconds:.6f} "
        f"worker_wait_seconds={worker_wait_seconds:.6f} "
        f"worker_merge_seconds={worker_merge_seconds:.6f} "
        f"row_read_seconds={row_read_seconds:.6f} "
        f"normalize_seconds={normalize_seconds:.6f} "
        f"crossing_seconds={crossing_seconds:.6f}"
    )
    return {"sum": total_sum, "N_nonzero": n_nonzero, "N_zero": n_zero}


def _metric_partition_results_parallel(
    *,
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    active_partitions: list[tuple[int, int, int]] | None = None,
    snp_first: int,
    snp_last: int,
    breakpoints: np.ndarray,
    unique_diag_pos: np.ndarray,
    unique_diag_val: np.ndarray,
    workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> list[_MetricPartitionResult]:
    selected = (
        active_partitions
        if active_partitions is not None
        else [(p_index, start, end) for p_index, (start, end) in enumerate(partitions)]
    )
    if executor is not None:
        n_batches = min(workers, len(selected))
        batches: list[list[tuple[int, int, int]]] = [[] for _ in range(n_batches)]
        for i, item in enumerate(selected):
            batches[i % n_batches].append(item)
        parts_tuple = tuple(partitions)
        batch_futures = [
            executor.submit(
                _metric_partition_batch_worker,
                (
                    name,
                    store.root,
                    batch,
                    parts_tuple,
                    snp_first,
                    snp_last,
                    breakpoints,
                    unique_diag_pos,
                    unique_diag_val,
                ),
            )
            for batch in batches
        ]
        by_p_index: dict[int, _MetricPartitionResult] = {}
        for fut in batch_futures:
            for res in fut.result():
                by_p_index[res.p_index] = res
        return [by_p_index[p_index] for p_index, _, _ in selected]
    task_args = [
        (
            name,
            store.root,
            p_index,
            start,
            end,
            tuple(partitions),
            snp_first,
            snp_last,
        )
        for p_index, start, end in selected
    ]
    results: list[_MetricPartitionResult | None] = [None] * len(task_args)
    next_submit = 0
    pending: dict[Future[_MetricPartitionResult], int] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_metric_worker,
        initargs=(breakpoints, unique_diag_pos, unique_diag_val),
    ) as pool:
        while next_submit < len(task_args) and len(pending) < workers:
            pending[pool.submit(_metric_partition_worker, task_args[next_submit])] = (
                next_submit
            )
            next_submit += 1

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                result_index = pending.pop(future)
                results[result_index] = future.result()

            while next_submit < len(task_args) and len(pending) < workers:
                pending[
                    pool.submit(_metric_partition_worker, task_args[next_submit])
                ] = next_submit
                next_submit += 1

    return [result for result in results if result is not None]


def _metric_partition_batch_worker(
    args: tuple[
        str,
        Path,
        list[tuple[int, int, int]],
        tuple[tuple[int, int], ...],
        int,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ],
) -> list[_MetricPartitionResult]:
    (
        name,
        root,
        batch,
        partitions,
        snp_first,
        snp_last,
        breakpoints,
        unique_diag_pos,
        unique_diag_val,
    ) = args
    store = CovarianceStore(root=root)
    parts_list = list(partitions)
    return [
        _metric_partition_result(
            name=name,
            store=store,
            partitions=parts_list,
            p_index=p_index,
            start=start,
            end=end,
            snp_first=snp_first,
            snp_last=snp_last,
            breakpoints=breakpoints,
            unique_diag_pos=unique_diag_pos,
            unique_diag_val=unique_diag_val,
        )
        for p_index, start, end in batch
    ]


def _init_metric_worker(
    breakpoints: np.ndarray,
    unique_diag_pos: np.ndarray,
    unique_diag_val: np.ndarray,
) -> None:
    global _METRIC_WORKER_BREAKPOINTS
    global _METRIC_WORKER_DIAG_POS
    global _METRIC_WORKER_DIAG_VAL
    _METRIC_WORKER_BREAKPOINTS = breakpoints
    _METRIC_WORKER_DIAG_POS = unique_diag_pos
    _METRIC_WORKER_DIAG_VAL = unique_diag_val


def _metric_partition_worker(
    args: tuple[
        str,
        Path,
        int,
        int,
        int,
        tuple[tuple[int, int], ...],
        int,
        int,
    ],
) -> _MetricPartitionResult:
    if (
        _METRIC_WORKER_BREAKPOINTS is None
        or _METRIC_WORKER_DIAG_POS is None
        or _METRIC_WORKER_DIAG_VAL is None
    ):
        raise RuntimeError("metric worker was not initialized")
    name, root, p_index, start, end, partitions, snp_first, snp_last = args
    return _metric_partition_result(
        name=name,
        store=CovarianceStore(root=root),
        partitions=list(partitions),
        p_index=p_index,
        start=start,
        end=end,
        snp_first=snp_first,
        snp_last=snp_last,
        breakpoints=_METRIC_WORKER_BREAKPOINTS,
        unique_diag_pos=_METRIC_WORKER_DIAG_POS,
        unique_diag_val=_METRIC_WORKER_DIAG_VAL,
    )


def _metric_partition_result(
    *,
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    p_index: int,
    start: int,
    end: int,
    snp_first: int,
    snp_last: int,
    breakpoints: np.ndarray,
    unique_diag_pos: np.ndarray,
    unique_diag_val: np.ndarray,
) -> _MetricPartitionResult:
    lower_min, lower_max, include_lower_min = _owned_bounds(
        partitions, p_index, snp_first, snp_last
    )
    total_sum = 0.0
    n_nonzero = 0
    rows_read = 0
    pair_rows = 0
    normalized_rows = 0
    crossing_rows = 0
    row_read_seconds = 0.0
    normalize_seconds = 0.0
    crossing_seconds = 0.0

    path = store.partition_path(name, start, end)
    with open_covariance_reader(path, start, end) as reader:
        eff_lo_min = max(
            snp_first, lower_min if include_lower_min else lower_min + 1
        )
        eff_lo_max = min(snp_last, lower_max)
        max_hi = reader.max_hi
        eff_hi_max = snp_last if max_hi is None else min(snp_last, max_hi)
        bp_left_part = int(np.searchsorted(breakpoints, eff_lo_min, side="left"))
        bp_right_part = int(np.searchsorted(breakpoints, eff_hi_max, side="left"))
        if eff_lo_min > eff_lo_max or bp_left_part >= bp_right_part:
            return _MetricPartitionResult(
                p_index=p_index,
                total_sum=0.0,
                n_nonzero=0,
                rows_read=0,
                pair_rows=0,
                normalized_rows=0,
                crossing_rows=0,
                row_read_seconds=0.0,
                normalize_seconds=0.0,
                crossing_seconds=0.0,
            )
        # No row with lo > largest crossable breakpoint can cross any breakpoint.
        eff_lo_max = min(eff_lo_max, int(breakpoints[bp_right_part - 1]))
        part_bp = breakpoints[bp_left_part:bp_right_part]

        chunk_iter = reader.iter_rows_lo_hi(
            eff_lo_min,
            eff_lo_max,
            _DEFAULT_CHUNK_ROWS,
        )
        while True:
            read_start = time.perf_counter()
            try:
                row_start, row_stop, lo, hi = next(chunk_iter)
            except StopIteration:
                break
            row_read_seconds += time.perf_counter() - read_start
            if lo.size == 0:
                continue
            rows_read += int(lo.size)

            # Filter to owned hi bounds and block-crossing rows before reading
            # shrink_ld (82% of HDF5 payload) or looking up diagonals. The
            # surviving rows, their order and chunk grouping match the full-read
            # path, so the sum is bitwise unchanged.
            crossing_start = time.perf_counter()
            hi_min = int(hi.min())
            hi_max = int(hi.max())
            bp_l = int(np.searchsorted(part_bp, int(lo[0]), side="left"))
            bp_r = int(np.searchsorted(part_bp, min(hi_max, snp_last), side="left"))
            if bp_l >= bp_r:
                crossing_seconds += time.perf_counter() - crossing_start
                continue
            if bp_r == bp_l + 1:
                b = int(part_bp[bp_l])
                candidate = (lo <= b) & (hi > b)
            else:
                local_bp = part_bp[bp_l:bp_r]
                candidate = (lo < hi) & (
                    np.searchsorted(local_bp, lo, side="left")
                    != np.searchsorted(local_bp, hi, side="left")
                )
            if hi_max > snp_last:
                candidate &= hi <= snp_last
            if hi_min < snp_first:
                candidate &= hi >= snp_first
            crossing_seconds += time.perf_counter() - crossing_start
            if not np.any(candidate):
                continue

            # Read only the sub-slice of shrink_ld spanning the crossing rows so
            # HDF5 decompresses only the sub-chunks that actually contribute.
            first_hit = int(np.argmax(candidate))
            last_hit = int(candidate.size - 1 - np.argmax(candidate[::-1]))
            sub_mask = candidate[first_hit : last_hit + 1]
            read_start = time.perf_counter()
            sub_shrink = reader.read_shrink_ld(
                row_start + first_hit, row_start + last_hit + 1
            )
            row_read_seconds += time.perf_counter() - read_start

            normalize_start = time.perf_counter()
            chunk_sum, chunk_count = _metric_crossing_sum(
                lo[first_hit : last_hit + 1][sub_mask],
                hi[first_hit : last_hit + 1][sub_mask],
                sub_shrink[sub_mask],
                unique_diag_pos,
                unique_diag_val,
            )
            normalized_rows += int(np.count_nonzero(sub_mask))
            normalize_seconds += time.perf_counter() - normalize_start
            if chunk_count == 0:
                continue
            total_sum += chunk_sum
            n_nonzero += chunk_count
            crossing_rows += chunk_count

    return _MetricPartitionResult(
        p_index=p_index,
        total_sum=total_sum,
        n_nonzero=n_nonzero,
        rows_read=rows_read,
        pair_rows=pair_rows,
        normalized_rows=normalized_rows,
        crossing_rows=crossing_rows,
        row_read_seconds=row_read_seconds,
        normalize_seconds=normalize_seconds,
        crossing_seconds=crossing_seconds,
    )


def _metric_crossing_sum(
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    pair_s: np.ndarray,
    unique_diag_pos: np.ndarray,
    unique_diag_val: np.ndarray,
) -> tuple[float, int]:
    """Sum r2 over block-crossing pairs whose two diagonals exist and are > 0.

    Returns ``(sum, n_rows_summed)``. ``n_rows_summed == 0`` means nothing
    contributed (the sum is then 0.0 and should not be added).
    """
    n_diag = unique_diag_pos.size
    if n_diag == 0:
        return 0.0, 0
    diag_i_idx = np.searchsorted(unique_diag_pos, pair_i)
    diag_j_idx = np.searchsorted(unique_diag_pos, pair_j)
    has_diag = (diag_i_idx < n_diag) & (diag_j_idx < n_diag)
    safe_i_idx = np.minimum(diag_i_idx, n_diag - 1)
    safe_j_idx = np.minimum(diag_j_idx, n_diag - 1)
    has_diag &= (unique_diag_pos[safe_i_idx] == pair_i) & (
        unique_diag_pos[safe_j_idx] == pair_j
    )
    if not np.any(has_diag):
        return 0.0, 0
    pair_s = pair_s[has_diag]
    diag_i = unique_diag_val[diag_i_idx[has_diag]]
    diag_j = unique_diag_val[diag_j_idx[has_diag]]
    positive = (diag_i > 0.0) & (diag_j > 0.0)
    count = int(np.count_nonzero(positive))
    if count == 0:
        return 0.0, 0
    pair_s = pair_s[positive]
    r2 = pair_s * pair_s / (diag_i[positive] * diag_j[positive])
    return float(np.sum(r2)), count


def _owned_bounds(
    partitions: list[tuple[int, int]],
    p_index: int,
    snp_first: int,
    snp_last: int,
) -> tuple[int, int, bool]:
    start = partitions[p_index][0]
    lower_min = snp_first if p_index == 0 else start
    lower_max = (
        partitions[p_index + 1][0] if p_index + 1 < len(partitions) else snp_last
    )
    return lower_min, lower_max, p_index == 0


def _metric_n_zero(loci: np.ndarray, breakpoints: np.ndarray) -> float:
    """Return the block-area denominator used by array-backed metrics."""
    metric_loci = loci[loci <= breakpoints[-1]]
    block_ids = np.searchsorted(breakpoints, metric_loci, side="left")
    block_widths = np.bincount(block_ids, minlength=len(breakpoints)).astype(
        np.float64
    )

    if block_widths.size <= 1 or breakpoints.size <= 1:
        return 0.0
    total = float(block_widths.sum())
    return float((total * total - np.sum(block_widths * block_widths)) / 2.0)


def _load_chromosome_partitions(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int | None = None,
    snp_last: int | None = None,
) -> list[CovariancePartition]:
    partition_arrays: list[CovariancePartition] = []
    for start, end in partitions:
        path = store.partition_path(name, start, end)
        i_pos, j_pos, shrink = _load_partition_arrays(path)
        i_pos, j_pos, shrink = _slice_arrays_to_range(
            i_pos,
            j_pos,
            shrink,
            snp_first,
            snp_last,
        )
        partition_arrays.append(
            CovariancePartition(
                start=start,
                end=end,
                i_pos=i_pos,
                j_pos=j_pos,
                shrink_ld=shrink,
            )
        )
    return partition_arrays


def _owned_in_range_mask(
    i_pos: np.ndarray,
    j_pos: np.ndarray,
    partitions: list[tuple[int, int]],
    p_index: int,
    snp_first: int,
    snp_last: int,
) -> np.ndarray:
    start = partitions[p_index][0]
    lower_min = snp_first if p_index == 0 else start
    lower_max = (
        partitions[p_index + 1][0] if p_index + 1 < len(partitions) else snp_last
    )
    lower_owned = i_pos >= lower_min if p_index == 0 else i_pos > lower_min
    lower_owned &= i_pos <= lower_max
    return (
        (i_pos >= snp_first)
        & (i_pos <= snp_last)
        & (j_pos >= snp_first)
        & (j_pos <= snp_last)
        & lower_owned
    )


def _metric_arrays_from_files(
    name: str,
    store: CovarianceStore,
    partitions: list[tuple[int, int]],
    snp_first: int,
    snp_last: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    diag_pos_chunks: list[np.ndarray] = []
    diag_val_chunks: list[np.ndarray] = []
    loci_chunks: list[np.ndarray] = []

    for p_index, (start, end) in enumerate(partitions):
        path = store.partition_path(name, start, end)
        i_pos, j_pos, shrink = _load_partition_arrays(path)
        in_range = _owned_in_range_mask(
            i_pos, j_pos, partitions, p_index, snp_first, snp_last
        )
        if not np.any(in_range):
            continue

        i_pos = i_pos[in_range]
        j_pos = j_pos[in_range]
        shrink = shrink[in_range]
        loci_chunks.append(unique_loci(i_pos, j_pos))

        diag_mask = i_pos == j_pos
        if np.any(diag_mask):
            diag_pos_chunks.append(i_pos[diag_mask])
            diag_val_chunks.append(shrink[diag_mask])

    if not loci_chunks:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return empty_i, empty_i, empty_i, empty_f

    loci = np.unique(np.concatenate(loci_chunks))
    if not diag_pos_chunks:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return loci, empty_i, empty_i, empty_f

    diag_pos = np.concatenate(diag_pos_chunks)
    diag_val = np.concatenate(diag_val_chunks)
    order = np.argsort(diag_pos, kind="stable")
    diag_pos = diag_pos[order]
    diag_val = diag_val[order]
    unique_diag_pos, unique_idx = np.unique(diag_pos, return_index=True)
    unique_diag_val = diag_val[unique_idx]

    i_chunks: list[np.ndarray] = []
    j_chunks: list[np.ndarray] = []
    r2_chunks: list[np.ndarray] = []

    for p_index, (start, end) in enumerate(partitions):
        path = store.partition_path(name, start, end)
        i_pos, j_pos, shrink = _load_partition_arrays(path)
        in_range = _owned_in_range_mask(
            i_pos, j_pos, partitions, p_index, snp_first, snp_last
        )
        pair_mask = in_range & (i_pos < j_pos)
        if not np.any(pair_mask):
            continue

        pair_i = i_pos[pair_mask]
        pair_j = j_pos[pair_mask]
        pair_s = shrink[pair_mask]
        diag_i_idx = np.searchsorted(unique_diag_pos, pair_i)
        diag_j_idx = np.searchsorted(unique_diag_pos, pair_j)
        has_diag = (diag_i_idx < unique_diag_pos.size) & (
            diag_j_idx < unique_diag_pos.size
        )
        safe_i_idx = np.minimum(diag_i_idx, unique_diag_pos.size - 1)
        safe_j_idx = np.minimum(diag_j_idx, unique_diag_pos.size - 1)
        has_diag &= (unique_diag_pos[safe_i_idx] == pair_i) & (
            unique_diag_pos[safe_j_idx] == pair_j
        )
        if not np.any(has_diag):
            continue

        pair_i = pair_i[has_diag]
        pair_j = pair_j[has_diag]
        pair_s = pair_s[has_diag]
        diag_i = unique_diag_val[diag_i_idx[has_diag]]
        diag_j = unique_diag_val[diag_j_idx[has_diag]]

        positive = (diag_i > 0.0) & (diag_j > 0.0)
        if not np.any(positive):
            continue
        i_chunks.append(pair_i[positive])
        j_chunks.append(pair_j[positive])
        r2_chunks.append(
            pair_s[positive]
            * pair_s[positive]
            / (diag_i[positive] * diag_j[positive])
        )

    if not i_chunks:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return loci, empty_i, empty_i, empty_f

    pair_i = np.concatenate(i_chunks)
    pair_j = np.concatenate(j_chunks)
    r2 = np.concatenate(r2_chunks)
    order = np.lexsort((pair_j, pair_i))
    pair_i = pair_i[order]
    pair_j = pair_j[order]
    r2 = r2[order]
    keep = np.ones(pair_i.size, dtype=bool)
    keep[1:] = (pair_i[1:] != pair_i[:-1]) | (pair_j[1:] != pair_j[:-1])
    return loci, pair_i[keep], pair_j[keep], r2[keep]


def _metric_arrays_from_partitions(
    partition_arrays: list[CovariancePartition],
    partitions: list[tuple[int, int]],
    snp_first: int,
    snp_last: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i_chunks: list[np.ndarray] = []
    j_chunks: list[np.ndarray] = []
    s_chunks: list[np.ndarray] = []
    loci_chunks: list[np.ndarray] = []

    for p_index, partition in enumerate(partition_arrays):
        start = partition.start
        i_pos = partition.i_pos
        j_pos = partition.j_pos
        shrink = partition.shrink_ld
        lower_min = snp_first if p_index == 0 else start
        lower_max = (
            partitions[p_index + 1][0]
            if p_index + 1 < len(partitions)
            else snp_last
        )
        lower_owned = i_pos >= lower_min if p_index == 0 else i_pos > lower_min
        lower_owned &= i_pos <= lower_max
        in_range = (
            (i_pos >= snp_first)
            & (i_pos <= snp_last)
            & (j_pos >= snp_first)
            & (j_pos <= snp_last)
            & lower_owned
        )
        if not np.any(in_range):
            continue

        i_pos = i_pos[in_range]
        j_pos = j_pos[in_range]
        shrink = shrink[in_range]

        # Reduce to this partition's distinct loci now (O(n) for sorted
        # compact rows), so the cross-partition np.unique below only sorts
        # per-partition locus sets instead of every row endpoint.
        loci_chunks.append(unique_loci(i_pos, j_pos))
        i_chunks.append(i_pos)
        j_chunks.append(j_pos)
        s_chunks.append(shrink)

    if not i_chunks:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return empty_i, empty_i, empty_i, empty_f

    raw_i = np.concatenate(i_chunks)
    raw_j = np.concatenate(j_chunks)
    raw_s = np.concatenate(s_chunks)
    loci = np.unique(np.concatenate(loci_chunks))

    diag_mask = raw_i == raw_j
    diag_pos = raw_i[diag_mask]
    diag_val = raw_s[diag_mask]
    if diag_pos.size == 0:
        empty_i = np.array([], dtype=np.int64)
        empty_f = np.array([], dtype=np.float64)
        return loci, empty_i, empty_i, empty_f

    order = np.argsort(diag_pos, kind="stable")
    diag_pos = diag_pos[order]
    diag_val = diag_val[order]
    unique_diag_pos, unique_idx = np.unique(diag_pos, return_index=True)
    unique_diag_val = diag_val[unique_idx]

    pair_mask = raw_i < raw_j
    pair_i = raw_i[pair_mask]
    pair_j = raw_j[pair_mask]
    pair_s = raw_s[pair_mask]

    diag_i_idx = np.searchsorted(unique_diag_pos, pair_i)
    diag_j_idx = np.searchsorted(unique_diag_pos, pair_j)
    has_diag = (diag_i_idx < unique_diag_pos.size) & (
        diag_j_idx < unique_diag_pos.size
    )
    safe_i_idx = np.minimum(diag_i_idx, unique_diag_pos.size - 1)
    safe_j_idx = np.minimum(diag_j_idx, unique_diag_pos.size - 1)
    has_diag &= (unique_diag_pos[safe_i_idx] == pair_i) & (
        unique_diag_pos[safe_j_idx] == pair_j
    )

    pair_i = pair_i[has_diag]
    pair_j = pair_j[has_diag]
    pair_s = pair_s[has_diag]
    diag_i = unique_diag_val[diag_i_idx[has_diag]]
    diag_j = unique_diag_val[diag_j_idx[has_diag]]

    positive = (diag_i > 0.0) & (diag_j > 0.0)
    pair_i = pair_i[positive]
    pair_j = pair_j[positive]
    pair_s = pair_s[positive]
    diag_i = diag_i[positive]
    diag_j = diag_j[positive]

    if pair_i.size:
        order = np.lexsort((pair_j, pair_i))
        pair_i = pair_i[order]
        pair_j = pair_j[order]
        pair_s = pair_s[order]
        diag_i = diag_i[order]
        diag_j = diag_j[order]
        keep = np.ones(pair_i.size, dtype=bool)
        keep[1:] = (pair_i[1:] != pair_i[:-1]) | (pair_j[1:] != pair_j[:-1])
        pair_i = pair_i[keep]
        pair_j = pair_j[keep]
        pair_s = pair_s[keep]
        diag_i = diag_i[keep]
        diag_j = diag_j[keep]

    r2 = pair_s * pair_s / (diag_i * diag_j)
    return loci, pair_i, pair_j, r2


def metric_from_arrays(
    cov: CovarianceArrays,
    breakpoints: list[int],
) -> MetricDict:
    """Compute the LD block metric from array-backed covariance data."""
    if cov.loci.size == 0:
        return {"sum": 0.0, "N_nonzero": 0, "N_zero": 0.0}

    bp = np.asarray(breakpoints, dtype=np.int64)
    if bp.size == 0:
        return {"sum": 0.0, "N_nonzero": 0, "N_zero": 0.0}

    metric_loci = cov.loci[cov.loci <= bp[-1]]
    block_ids = np.searchsorted(bp, metric_loci, side="left")
    block_widths = np.bincount(block_ids, minlength=len(bp)).astype(np.float64)

    if block_widths.size <= 1 or bp.size <= 1:
        n_zero = 0.0
    else:
        total = float(block_widths.sum())
        n_zero = float((total * total - np.sum(block_widths * block_widths)) / 2.0)

    if cov.i_pos.size == 0:
        return {"sum": 0.0, "N_nonzero": 0, "N_zero": n_zero}

    i_blocks = np.searchsorted(bp, cov.i_pos, side="left")
    j_blocks = np.searchsorted(bp, cov.j_pos, side="left")
    crossing = i_blocks != j_blocks

    return {
        "sum": float(np.sum(cov.r2[crossing])),
        "N_nonzero": int(np.count_nonzero(crossing)),
        "N_zero": n_zero,
    }
