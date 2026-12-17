"""Tests for filter-width search helpers."""

from __future__ import annotations

import numpy as np
import pytest

from ldetect_lite.filters import apply_filter_get_minima
from ldetect_lite.find_minima import (
    FlexibleBoundedAccessor,
    _find_end,
    custom_binary_search_with_trackback,
)


def test_flexible_bounded_accessor_caches_width_counts() -> None:
    calls: list[int] = []

    def count_minima(data: np.ndarray, width: int) -> int:
        calls.append(width)
        return int(data[width])

    data = np.arange(10)
    accessor = FlexibleBoundedAccessor(data, count_minima, 0, 9, invert=True)

    assert accessor[2] == 7
    assert accessor[2] == 7
    assert accessor[3] == 6
    assert calls == [7, 6]


def test_trackback_threaded_matches_sequential() -> None:
    """Threaded search (search_workers>1) must return the identical width.

    The threaded path batches independent width evaluations concurrently but
    applies the same first-match-wins decision rule in the same left-to-right
    order as the sequential path -- this pins that the refactor is a pure
    concurrency change, not a behavior change.
    """
    arr = np.random.default_rng(1).normal(size=3000).cumsum()

    sequential = custom_binary_search_with_trackback(
        arr, apply_filter_get_minima, srch_val=15, search_workers=1
    )
    threaded = custom_binary_search_with_trackback(
        arr, apply_filter_get_minima, srch_val=15, search_workers=4
    )

    assert threaded == sequential


def test_trackback_can_use_separate_evaluator() -> None:
    adaptive_calls: list[int] = []
    trackback_calls: list[int] = []

    def count_for_width(width: int) -> int:
        if width < 16:
            return 20
        if width < 32:
            return 10
        return 1

    def adaptive_count(_data: np.ndarray, width: int) -> int:
        adaptive_calls.append(width)
        return count_for_width(width)

    def trackback_count(_data: np.ndarray, width: int) -> int:
        trackback_calls.append(width)
        return count_for_width(width)

    custom_binary_search_with_trackback(
        np.array([1.0]),
        adaptive_count,
        srch_val=10,
        init_search_location=4,
        trackback_delta=8,
        trackback_step=4,
        search_workers=2,
        trackback_f=trackback_count,
    )

    assert adaptive_calls
    assert trackback_calls


def test_find_end_ignores_workers_and_matches_sequential() -> None:
    """Exponential search must not precompute expensive later candidates."""
    arr = np.random.default_rng(2).normal(size=3000).cumsum()

    sequential = _find_end(arr, apply_filter_get_minima, x=10, val=15)
    threaded = _find_end(arr, apply_filter_get_minima, x=10, val=15, max_workers=4)

    assert threaded == sequential


def test_find_end_stops_before_later_doubling_candidates() -> None:
    calls: list[int] = []

    def threshold(_data: np.ndarray, width: int) -> int:
        calls.append(width)
        return 0 if width >= 4 else 10

    assert _find_end(np.array([1.0]), threshold, x=1, val=5, max_workers=16) == 4
    assert calls == [1, 2, 4]


def test_find_end_threaded_raises_at_max_srch_val() -> None:
    """Hitting max_srch_val must raise the same error regardless of workers."""
    arr = np.random.default_rng(3).normal(size=3000).cumsum()

    with pytest.raises(ValueError, match="Max search value"):
        _find_end(arr, apply_filter_get_minima, x=10, val=15, max_srch_val=20)

    with pytest.raises(ValueError, match="Max search value"):
        _find_end(
            arr,
            apply_filter_get_minima,
            x=10,
            val=15,
            max_srch_val=20,
            max_workers=4,
        )


def test_custom_binary_search_reuses_width_cache_across_phases() -> None:
    """No width should be evaluated twice across exponential, binary, and trackback."""
    evaluated: list[int] = []

    def count(_data: np.ndarray, width: int) -> int:
        evaluated.append(width)
        if width < 12:
            return 20
        if width < 20:
            return 10
        return 1

    width = custom_binary_search_with_trackback(
        np.array([1.0]),
        count,
        srch_val=10,
        init_search_location=4,
        trackback_delta=12,
        trackback_step=4,
        search_workers=1,
    )

    assert width == 12
    assert len(evaluated) == len(set(evaluated))
