"""Signal processing: Hanning-window convolution and local minima detection."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypedDict, TypeVar, cast

import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as sig

from ldetect_lite._util.logging import log_msg

_F = TypeVar("_F", bound=Callable[..., Any])

try:
    from numba import njit

    _HAVE_NUMBA = True
    _numba_nogil_decorator = njit(nogil=True, fastmath=True, cache=True)
    _numba_nogil_strict_decorator = njit(nogil=True, cache=True)

    def _njit_nogil(fn: _F) -> _F:
        """JIT-compile with the GIL released.

        ``nogil=True`` is required, not just a perf nicety: `find_minima.py`'s
        `_find_end`/`_trackback` run this convolution concurrently from
        multiple Python threads (`ThreadPoolExecutor`), which only overlaps
        real work if the GIL is actually released during the call. The same
        requirement applies to `_convolve1d_reflect_threaded`'s row-chunked
        threading below.

        ``fastmath=True`` is also required for a *speed win at all*: without
        it, LLVM does not auto-vectorize `_convolve1d_reflect`'s reduction
        loop and the compiled kernel is ~2x *slower* than
        `scipy.ndimage.convolve1d` (measured); with it, ~2x *faster*. This
        permits floating-point reassociation within the compiled loop, but
        that reassociation is fixed at compile time and applied identically
        at every output position -- it does not compromise the flat-region
        safety property (verified: a constant input run still produces
        bit-identical output at every position), unlike the FFT-based
        convolution that was tried and reverted (docs/optimizations.md #11).
        """
        return cast(_F, _numba_nogil_decorator(fn))

    def _njit_nogil_strict(fn: _F) -> _F:
        """JIT-compile with ``nogil=True`` and IEEE-754 semantics (no fastmath).

        Required for non-finite checks (``math.isfinite``), which LLVM may
        optimize away under ``fastmath=True`` (``-ffinite-math-only``).
        """
        return cast(_F, _numba_nogil_strict_decorator(fn))
except ImportError:
    _HAVE_NUMBA = False

    def _njit_nogil(fn: _F) -> _F:
        return fn

    def _njit_nogil_strict(fn: _F) -> _F:
        return fn


@_njit_nogil
def _reflect_index(i: int, n: int) -> int:
    """Map an arbitrary (possibly out-of-range) index to scipy.ndimage's
    default `mode='reflect'` boundary (== `numpy.pad(..., mode="symmetric")`:
    edge value repeated, `d c b a | a b c d | d c b a`). Handles `i` outside
    `[0, n)` in either direction, including `abs(i) >= n`, by cycling --
    real filter widths here (thousands) can exceed the vector length.
    """
    period = 2 * n
    m = i % period
    if m < 0:
        m += period
    return m if m < n else period - 1 - m


@_njit_nogil
def _pad_reflect(arr: np.ndarray, width: int) -> np.ndarray:
    """Equivalent to `numpy.pad(arr, width, mode="symmetric")`, numba-jittable
    (`numpy.pad` itself is not supported in numba nopython mode)."""
    n = arr.shape[0]
    out = np.empty(n + 2 * width, dtype=np.float64)
    for k in range(out.shape[0]):
        out[k] = arr[_reflect_index(k - width, n)]
    return out


@_njit_nogil
def _convolve1d_reflect(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Direct convolution matching `scipy.ndimage.convolve1d` with its
    default `mode='reflect'`, `origin=0`. `kernel` must be odd-length.

    Same shift-invariant summation structure at every output position as a
    direct convolution (same kernel, same loop, applied uniformly per `i`) --
    this is what makes it flat-region-safe: a constant input stretch produces
    bit-identical output at every position, so `argrelextrema`'s strict `<`
    never fires spuriously there. An FFT-based convolution does not have this
    property (see docs/optimizations.md #11) and was reverted for exactly
    this reason.
    """
    n = arr.shape[0]
    klen = kernel.shape[0]
    width = klen // 2
    conv_kernel = np.empty(klen, dtype=np.float64)
    for k in range(klen):
        conv_kernel[k] = kernel[klen - 1 - k]
    padded = _pad_reflect(arr, width)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        s = 0.0
        for k in range(klen):
            s += padded[i + k] * conv_kernel[k]
        out[i] = s
    return out


@_njit_nogil
def _convolve1d_reflect_range(
    padded_slice: np.ndarray, conv_kernel: np.ndarray, out_slice: np.ndarray
) -> None:
    """Fill ``out_slice`` with the same per-row reduction as
    :func:`_convolve1d_reflect`, given an already-padded, already-sliced
    input and already-reversed kernel. Used to compute disjoint row ranges
    from separate Python threads (see `_convolve1d_reflect_threaded`).

    Deliberately takes zero-based array *slices* rather than a shared array
    plus ``lo``/``hi`` bounds. Numba's LLVM auto-vectorization of this
    reduction loop only fires for a literal ``range(n)`` loop starting at a
    compile-time-known zero: measured, a `range(lo, hi)` version of this same
    loop body was ~3.4x slower even with a single thread (scalar codegen, not
    vectorized) -- the same underlying limitation that made the earlier
    `prange`-based attempt (`docs/optimizations.md` history) not scale either.
    Slicing the arrays before the call keeps the loop zero-based and
    vectorized, repositioning the pointer instead of the loop bound.
    """
    n = out_slice.shape[0]
    klen = conv_kernel.shape[0]
    for i in range(n):
        s = 0.0
        for k in range(klen):
            s += padded_slice[i + k] * conv_kernel[k]
        out_slice[i] = s


_FFT_MIN_WIDTH = 64
_FFT_MAX_DYNAMIC_RANGE = 1e6
_FFT_MAX_ABS = 1e150


@_njit_nogil_strict
def _is_oaconvolve_safe(arr: np.ndarray) -> bool:
    """Return True iff ``arr`` is numerically safe for FFT overlap-add.

    FFT overlap-add convolution has two failure modes avoided by direct
    convolution:
      1. Non-finite entries (``inf`` / ``nan``) poison entire FFT blocks with
         ``nan`` via ``inf * 0`` in the inverse transform.
      2. Extreme dynamic range (e.g., ``1e30``–``1e300`` spikes from
         non-monotonic genetic maps) causes ``~1e-15 * max(|arr|)`` spectral
         leakage across every locus in the overlap-add block, swamping true
         local minima.
    """
    n = arr.shape[0]
    max_abs = 0.0
    for i in range(n):
        v = arr[i]
        if not math.isfinite(v):
            return False
        av = abs(v)
        if av > max_abs:
            max_abs = av
    if max_abs == 0.0:
        return True
    if max_abs > _FFT_MAX_ABS:
        return False
    floor = max_abs / _FFT_MAX_DYNAMIC_RANGE
    nz_count = 0
    below_count = 0
    for i in range(n):
        av = abs(arr[i])
        if av > 0.0:
            nz_count += 1
            if av < floor:
                below_count += 1
    return below_count * 100 < nz_count


@_njit_nogil
def _snap_constant_windows(
    padded: np.ndarray,
    k_lo: int,
    eff_klen: int,
    out: np.ndarray,
) -> None:
    """Snap output entries whose nonzero-kernel support is constant in ``padded``.

    FFT/overlap-add convolution injects ~1e-16 non-shift-invariant rounding
    noise across flat stretches, which causes ``argrelextrema(..., np.less)``
    to fire spuriously. Snapping every window whose nonzero kernel taps all
    see the same input value restores exact flat-plateau invariance in O(N).
    """
    n_out = out.shape[0]
    if n_out == 0:
        return
    if eff_klen <= 1:
        for i in range(n_out):
            out[i] = padded[k_lo + i]
        return
    run_len = 1
    total = n_out + eff_klen - 1
    for t in range(1, total):
        val = padded[k_lo + t]
        if val == padded[k_lo + t - 1]:
            run_len += 1
        else:
            run_len = 1
        if run_len >= eff_klen:
            out[t - eff_klen + 1] = val


def _convolve1d_reflect_oaconvolve(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """O(N log W) overlap-add FFT convolution with exact flat-plateau snapping."""
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    klen = kernel.shape[0]
    width = klen // 2
    padded = _pad_reflect(arr, width)
    out = np.asarray(sig.oaconvolve(padded, kernel, mode="valid"), dtype=np.float64)
    # Trim leading/trailing exact-zero taps of the reversed convolution kernel
    # (e.g., both endpoints of symmetric Hann, or the last tap of scipy-periodic)
    # so constant plateaus remain exact even where an endpoint zero tap meets a step.
    conv_kernel = kernel[::-1]
    nz = np.flatnonzero(conv_kernel != 0.0)
    if nz.size > 0:
        k_lo = int(nz[0])
        eff_klen = int(nz[-1]) - k_lo + 1
        _snap_constant_windows(padded, k_lo, eff_klen, out)
    return out


def _chunk_bounds(n: int, workers: int) -> list[tuple[int, int]]:
    """Split ``range(n)`` into up to ``workers`` contiguous, roughly equal chunks."""
    workers = max(1, min(workers, n)) if n > 0 else 1
    base, extra = divmod(n, workers)
    bounds = []
    lo = 0
    for i in range(workers):
        hi = lo + base + (1 if i < extra else 0)
        bounds.append((lo, hi))
        lo = hi
    return bounds


_executor: ThreadPoolExecutor | None = None
_executor_workers = 0
_executor_lock = threading.Lock()


def _get_executor(workers: int) -> ThreadPoolExecutor:
    """Return a cached thread pool with at least ``workers`` threads.

    Cached and grow-only rather than created fresh per call: a filter-width
    search makes ~15-20 of these calls in a row, and per-call
    `ThreadPoolExecutor` construction/teardown is unnecessary overhead when
    the same pool can be reused across calls.
    """
    global _executor, _executor_workers
    with _executor_lock:
        if _executor is None or workers > _executor_workers:
            if _executor is not None:
                _executor.shutdown(wait=False)
            _executor = ThreadPoolExecutor(max_workers=workers)
            _executor_workers = workers
        return _executor


def _convolve1d_reflect_threaded(
    arr: np.ndarray, kernel: np.ndarray, workers: int
) -> np.ndarray:
    """Row-chunked threaded version of :func:`_convolve1d_reflect`.

    Splits the output row range into ``workers`` contiguous chunks and
    computes each chunk concurrently via Python threads calling the plain
    nogil kernel (`_convolve1d_reflect_range`) on zero-based *slices* of the
    padded input and output arrays, which gets the same LLVM
    auto-vectorization as `_convolve1d_reflect`. This intentionally avoids
    Numba's `parallel=True`/`prange`: on real chr21-scale data, that kernel's
    per-thread compute throughput measured ~3.4x worse than the plain
    `fastmath`-only kernel doing the same work, so 4 `prange` threads only
    recovered ~1.2x over serial regardless of thread count or threading
    layer. See `notes/logs/multicore-utilization-filter-width-search.md`.

    Reduction order within each row is unchanged from `_convolve1d_reflect`
    (each row is computed independently either way), preserving the
    flat-region bit-exactness the minima detector relies on.
    """
    n = arr.shape[0]
    klen = kernel.shape[0]
    width = klen // 2
    conv_kernel = np.empty(klen, dtype=np.float64)
    for k in range(klen):
        conv_kernel[k] = kernel[klen - 1 - k]
    padded = _pad_reflect(arr, width)
    out = np.empty(n, dtype=np.float64)
    bounds = _chunk_bounds(n, workers)
    if len(bounds) <= 1:
        lo, hi = bounds[0] if bounds else (0, 0)
        _convolve1d_reflect_range(
            padded[lo : hi + klen - 1], conv_kernel, out[lo:hi]
        )
        return out
    executor = _get_executor(len(bounds))
    futures = [
        executor.submit(
            _convolve1d_reflect_range,
            padded[lo : hi + klen - 1],
            conv_kernel,
            out[lo:hi],
        )
        for lo, hi in bounds
    ]
    for future in futures:
        future.result()
    return out


class FilterResult(TypedDict):
    """Output of :func:`apply_filter`."""

    width: int
    window: np.ndarray
    filtered: np.ndarray
    filtered_minima_ind: np.ndarray
    filtered_minima_vals: list[float]


def _filter_window(width: int, mode: str = "symmetric") -> np.ndarray:
    n = 2 * width + 1
    if mode == "symmetric":
        return np.asarray(np.hanning(n), dtype=np.float64)
    if mode == "scipy-periodic":
        return np.asarray(sig.get_window("hann", n), dtype=np.float64)
    raise ValueError(f"Unknown filter window mode: {mode}")


def _filter_result(
    width: int,
    window: np.ndarray,
    smoothed: np.ndarray,
) -> FilterResult:
    minima_ind = sig.argrelextrema(smoothed, np.less)[0]
    minima_vals = [smoothed[i] for i in minima_ind]

    log_msg(f"Filter width={2 * width + 1}, minima count={len(minima_ind)}")

    return {
        "width": width,
        "window": window,
        "filtered": smoothed,
        "filtered_minima_ind": minima_ind,
        "filtered_minima_vals": minima_vals,
    }


def apply_filter_serial(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
) -> FilterResult:
    """Apply the serial convolution filter implementation."""
    window = _filter_window(width, window_mode)
    kernel = window / window.sum()
    if _HAVE_NUMBA:
        arr = np.ascontiguousarray(np_init_array, dtype=np.float64)
        if width >= _FFT_MIN_WIDTH and _is_oaconvolve_safe(arr):
            smoothed = _convolve1d_reflect_oaconvolve(arr, kernel)
        else:
            smoothed = _convolve1d_reflect(arr, kernel)
    else:
        # Numba is a hard dependency (pyproject.toml), so this path should be
        # unreachable in a correctly-installed environment. But falling back
        # to an un-jitted `_convolve1d_reflect` here would be catastrophic
        # (a pure-Python O(N*width) triple-nested loop, ~10^8 iterations at
        # production widths) rather than just slower -- fall back to the
        # original scipy implementation instead, which is merely non-optimal.
        smoothed = ndimage.convolve1d(np_init_array, kernel)
    return _filter_result(width, window, smoothed)


def apply_filter_threaded(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
    workers: int = 1,
) -> FilterResult:
    """Apply the filter implementation with a scoped worker count."""
    if workers < 1:
        raise ValueError("filter_workers must be >= 1")
    if workers == 1 or not _HAVE_NUMBA:
        return apply_filter_serial(np_init_array, width, window_mode)

    window = _filter_window(width, window_mode)
    kernel = window / window.sum()
    arr = np.ascontiguousarray(np_init_array, dtype=np.float64)
    if width >= _FFT_MIN_WIDTH and _is_oaconvolve_safe(arr):
        smoothed = _convolve1d_reflect_oaconvolve(arr, kernel)
    else:
        smoothed = _convolve1d_reflect_threaded(arr, kernel, workers)
    return _filter_result(width, window, smoothed)


def apply_filter(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
    filter_workers: int = 1,
) -> FilterResult:
    """Apply a Hanning-window low-pass filter and find local minima.

    Args:
        np_init_array: 1-D array of correlation sums (the "vector").
        width: Half-width of the Hanning window; full window is 2*width+1.

    Returns:
        Dict with keys: width, window, filtered, filtered_minima_ind,
        filtered_minima_vals.
    """
    if filter_workers < 1:
        raise ValueError("filter_workers must be >= 1")
    if filter_workers > 1:
        return apply_filter_threaded(
            np_init_array, width, window_mode, workers=filter_workers
        )
    return apply_filter_serial(np_init_array, width, window_mode)


def apply_filter_get_minima(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
    filter_workers: int = 1,
) -> int:
    """Return the number of local minima for a given filter width."""
    return len(
        apply_filter(np_init_array, width, window_mode, filter_workers)[
            "filtered_minima_ind"
        ]
    )


def apply_filter_get_minima_serial(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
) -> int:
    """Return the local-minima count using the serial filter implementation."""
    return len(
        apply_filter_serial(np_init_array, width, window_mode)["filtered_minima_ind"]
    )


def apply_filter_get_minima_threaded(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
    workers: int = 1,
) -> int:
    """Return the local-minima count using the threaded filter implementation."""
    return len(
        apply_filter_threaded(np_init_array, width, window_mode, workers=workers)[
            "filtered_minima_ind"
        ]
    )


def apply_filter_get_minima_ind(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
    filter_workers: int = 1,
) -> np.ndarray:
    """Return the indices of local minima for a given filter width."""
    return apply_filter(np_init_array, width, window_mode, filter_workers)[
        "filtered_minima_ind"
    ]


def apply_filter_get_minima_ind_threaded(
    np_init_array: np.ndarray,
    width: int,
    window_mode: str = "symmetric",
    workers: int = 1,
) -> np.ndarray:
    """Return local-minima indices using the threaded filter implementation."""
    return apply_filter_threaded(
        np_init_array, width, window_mode, workers=workers
    )["filtered_minima_ind"]


def get_minima_loc(g: FilterResult, np_init_array_x: np.ndarray) -> list[int]:
    """Convert minima indices to genomic positions.

    Args:
        g: Output dict from :func:`apply_filter`.
        np_init_array_x: Array of genomic positions parallel to the value array.

    Returns:
        List of genomic positions at the minima.
    """
    return [int(np_init_array_x[idx]) for idx in g["filtered_minima_ind"]]


def apply_filters(
    np_init_array: np.ndarray,
    first: int,
    last: int,
    step: int,
    window_mode: str = "symmetric",
    filter_workers: int = 1,
) -> list[FilterResult]:
    """Apply filters at a range of widths and return all results."""
    return [
        apply_filter(np_init_array, w, window_mode, filter_workers)
        for w in range(first, last + 1, step)
    ]
