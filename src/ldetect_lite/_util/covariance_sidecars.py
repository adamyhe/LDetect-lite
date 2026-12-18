"""Fused direct-vector accumulator for the ``--fused-vector`` Step 2/3 path.

Built by *tee-ing* the exact ``CovarianceRowChunk`` stream that
``write_compact_covariance_partition_hdf5_append`` already consumes to persist
the HDF5 covariance partition (see ``shrinkage.calc_covariance``). Chunks are
passed through unchanged -- what gets persisted is untouched -- while this
module accumulates the per-locus correlation-sum vector fragment (matrix-to-
vector / raw minima input) from the same stream, by replaying buffered chunks
through the *existing* ``_accumulate_vector_chunk`` / ``_DiagVectorPartitionResult``
machinery in ``vector_array.py``, so the result is drop-in compatible with
``_merge_diag_vector_partition_result`` with no adaptation.

Why tee instead of a second kernel pass: an earlier prototype
(``hdf5-experiments-direct-vector-r2-zarr``) computed "direct vector mode" via
an independent second invocation of the pairwise LD kernel, and left an
unresolved chr9/chr14 vector-value residual versus the persisted-cache path.
Tee-ing guarantees this accumulator sees bit-identical ``(lo, hi, shrink_ld)``
values, in the same order, as what is persisted -- the only independently
derived quantity is the per-locus diagonal (``shrinkage._diag_values_impl``),
a closed-form vectorized formula, not a second nested-loop kernel pass, and is
unit-tested against the persisted diagonal for exact equality.

The fragment travels back from the covariance worker process as an ordinary
return value (small -- per-locus sums, not per-pair covariance) and is merged
into the vector output in the parent process. The parent also saves it next to
the partition (``_util/vector_fragments.py``) so later runs that reuse the
covariance cache can skip Step 3's re-read.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np

from ldetect_lite._util.sorted_unique import unique_loci
from ldetect_lite._util.vector_array import (
    OwnerSpan,
    _accumulate_vector_chunk,
    _build_owned_center_bounds,
    _DiagVectorPartitionResult,
)
from ldetect_lite.io.covariance_hdf5 import CovarianceRowChunk


@dataclass
class CovarianceSidecarAccumulator:
    """Tees a ``CovarianceRowChunk`` stream and builds the vector fragment.

    ``wrap()`` yields every chunk unchanged (splicing this into
    ``calc_covariance``'s write path does not change what gets persisted)
    while buffering it. ``finalize_vector`` replays the buffered chunks --
    bounded by one partition's row count, the same data ``calc_covariance``
    already holds transiently -- to build the fragment, preserving per-chunk
    grouping so floating-point summation order matches what the post-hoc
    HDF5 reader would produce.

    If ``calc_covariance`` falls back off the single-pass write path partway
    through (a rare defensive fallback, not expected on well-formed real
    data), the buffered chunks are an incomplete view of the partition.
    ``mark_invalid()`` flags this so ``finalize_vector`` refuses to produce a
    silently-wrong fragment; the caller treats a missing fragment the same
    way it already treats a skipped/cached partition -- falling back to the
    post-hoc Step 3 read for the whole run.
    """

    diag_pos: np.ndarray | None = None
    diag_val: np.ndarray | None = None
    invalid: bool = False
    _buffered: list[CovarianceRowChunk] = field(default_factory=list)
    # Optional streaming configuration: when set before wrap(), chunks are
    # accumulated on the fly into _stream_sums instead of being buffered in RAM.
    _stream_start: int | None = None
    _stream_end: int | None = None
    _stream_next_start: int | None = None
    _stream_snp_last: int | None = None
    _stream_center_lower_bound: int | None = None
    _stream_center_lower_inclusive: bool = True
    _stream_owned_only: bool = False
    _stream_owner_spans: tuple[OwnerSpan, ...] = ()
    _stream_checkpoint: str = "fused_sidecar_vector"
    _stream_active: bool = False
    _stream_has_rows: bool = False
    _stream_end_locus: int = -1
    _stream_write_cutoff: int = -1
    _stream_center_left: int = 0
    _stream_center_right: int = 0
    _stream_center_min_lo: np.ndarray | None = None
    _stream_center_max_hi: np.ndarray | None = None
    _stream_center_first_lo: np.ndarray | None = None
    _stream_sums: np.ndarray | None = None

    def configure_streaming(
        self,
        *,
        end: int,
        next_start: int | None,
        snp_last: int,
        center_lower_bound: int,
        center_lower_inclusive: bool,
        owned_only: bool = False,
        start: int | None = None,
        owner_spans: tuple[OwnerSpan, ...] = (),
        checkpoint: str = "fused_sidecar_vector",
    ) -> None:
        """Enable bounded-memory streaming accumulation during ``wrap()``."""
        self._stream_start = start
        self._stream_end = end
        self._stream_next_start = next_start
        self._stream_snp_last = snp_last
        self._stream_center_lower_bound = center_lower_bound
        self._stream_center_lower_inclusive = center_lower_inclusive
        self._stream_owned_only = owned_only
        self._stream_owner_spans = owner_spans
        self._stream_checkpoint = checkpoint

    def set_diagonals(self, diag_pos: np.ndarray, diag_val: np.ndarray) -> None:
        """Set the vectorized diagonal precompute (``shrinkage._diag_values_impl``).

        Called by ``calc_covariance`` before the row-chunk stream is wrapped,
        since the diagonal is cheap to derive from ``hap_sums`` alone and
        known before any pairwise row is generated.
        """
        self.diag_pos = diag_pos
        self.diag_val = diag_val
        if (
            self._stream_end is not None
            and self._stream_snp_last is not None
            and self._stream_center_lower_bound is not None
        ):
            self._init_streaming_state(diag_pos)

    def _init_streaming_state(self, loci: np.ndarray) -> None:
        assert self._stream_end is not None
        assert self._stream_snp_last is not None
        assert self._stream_center_lower_bound is not None
        self._stream_active = True
        self._stream_has_rows = False
        self._stream_sums = np.zeros(loci.size, dtype=np.float64)
        if loci.size == 0:
            self._stream_end_locus = self._stream_end
            self._stream_write_cutoff = self._stream_end
            self._stream_center_left = 0
            self._stream_center_right = 0
            return
        if self._stream_next_start is not None:
            end_locus = int((self._stream_end + self._stream_next_start) / 2)
            write_cutoff = self._stream_next_start
        else:
            in_requested_range = loci[loci <= self._stream_snp_last]
            if in_requested_range.size == 0:
                self._stream_end_locus = self._stream_end
                self._stream_write_cutoff = self._stream_end
                self._stream_center_left = 0
                self._stream_center_right = 0
                return
            end_locus = int(in_requested_range[-1])
            write_cutoff = end_locus
        self._stream_end_locus = end_locus
        self._stream_write_cutoff = write_cutoff
        self._stream_center_min_lo = None
        self._stream_center_max_hi = None
        self._stream_center_first_lo = None
        if self._stream_owned_only:
            self._stream_center_left = 0
            self._stream_center_right = int(
                np.searchsorted(loci, self._stream_snp_last, side="right")
            )
            if self._stream_owner_spans:
                part_start = (
                    self._stream_start
                    if self._stream_start is not None
                    else int(loci[0])
                )
                (
                    self._stream_center_min_lo,
                    self._stream_center_max_hi,
                    self._stream_center_first_lo,
                ) = _build_owned_center_bounds(
                    loci,
                    self._stream_owner_spans,
                    self._stream_snp_last,
                    part_start,
                )
        else:
            center_hi = min(end_locus, self._stream_snp_last)
            self._stream_center_left = int(
                np.searchsorted(
                    loci,
                    self._stream_center_lower_bound,
                    side="left" if self._stream_center_lower_inclusive else "right",
                )
            )
            self._stream_center_right = int(
                np.searchsorted(loci, center_hi, side="right")
            )

    def mark_invalid(self) -> None:
        """Flag that the buffered chunks no longer reflect the full partition."""
        self.invalid = True

    def wrap(
        self, chunks: Iterator[CovarianceRowChunk]
    ) -> Iterator[CovarianceRowChunk]:
        for chunk in chunks:
            if self._stream_active and not self.invalid:
                if chunk.lo.size:
                    self._stream_has_rows = True
                    assert self.diag_pos is not None
                    assert self.diag_val is not None
                    assert self._stream_sums is not None
                    if self._stream_center_left < self._stream_center_right:
                        unmatched = _accumulate_vector_chunk(
                            loci=self.diag_pos,
                            diag_pos=self.diag_pos,
                            diag_val=self.diag_val,
                            row_lo=chunk.lo,
                            row_hi=chunk.hi,
                            row_shrink=chunk.shrink_ld,
                            center_left=self._stream_center_left,
                            center_right=self._stream_center_right,
                            partition_sums=self._stream_sums,
                            same_grid=True,
                            skip_odd_lo0=(
                                self._stream_center_lower_inclusive
                                if self._stream_owned_only
                                else True
                            ),
                            center_min_lo=self._stream_center_min_lo,
                            center_max_hi=self._stream_center_max_hi,
                            center_first_lo=self._stream_center_first_lo,
                        )
                        if unmatched:
                            # A row's lo had no diagonal entry, so the real
                            # locus grid differs from diag_pos; fall back to
                            # post-hoc recomputation for this partition.
                            self.mark_invalid()
                    else:
                        # Still verify every lo exists in diag_pos so loci matches.
                        lo_u = unique_loci(chunk.lo)
                        idx = np.searchsorted(self.diag_pos, lo_u)
                        if not (
                            np.all(idx < self.diag_pos.size)
                            and np.all(self.diag_pos[idx] == lo_u)
                        ):
                            self.mark_invalid()
            else:
                self._buffered.append(chunk)
            yield chunk

    def finalize_vector(
        self,
        *,
        end: int,
        next_start: int | None,
        snp_last: int,
        center_lower_bound: int,
        center_lower_inclusive: bool,
        checkpoint: str = "fused_sidecar_vector",
    ) -> _DiagVectorPartitionResult:
        """Build the vector fragment, drop-in compatible with the existing merge.

        Parameters mirror ``_compute_diag_vector_partition_hdf5`` exactly so
        the result can be passed straight to
        ``_merge_diag_vector_partition_result`` with no adaptation.
        """
        if self.invalid:
            raise RuntimeError(
                "CovarianceSidecarAccumulator is invalid: this partition did "
                "not complete the single-pass write path, so its buffered "
                "chunks are incomplete"
            )
        if self.diag_pos is None or self.diag_val is None:
            raise ValueError("set_diagonals() must be called before finalize_vector()")
        diag_pos = self.diag_pos
        diag_val = self.diag_val
        if self._stream_active:
            if not self._stream_has_rows or diag_pos.size == 0:
                loci = np.array([], dtype=np.int64)
                return _DiagVectorPartitionResult(
                    loci=loci,
                    sum_loci=loci,
                    sum_values=np.array([], dtype=np.float64),
                    end_locus=end,
                    write_cutoff=end,
                    profile={"checkpoint": checkpoint},
                )
            assert self._stream_sums is not None
            nonzero = self._stream_sums > 0.0
            return _DiagVectorPartitionResult(
                loci=diag_pos,
                sum_loci=diag_pos[nonzero],
                sum_values=self._stream_sums[nonzero],
                end_locus=self._stream_end_locus,
                write_cutoff=self._stream_write_cutoff,
                profile={"checkpoint": checkpoint},
            )
        if not self._buffered:
            loci = np.array([], dtype=np.int64)
            return _DiagVectorPartitionResult(
                loci=loci,
                sum_loci=loci,
                sum_values=np.array([], dtype=np.float64),
                end_locus=end,
                write_cutoff=end,
                profile={"checkpoint": checkpoint},
            )

        # Buffered chunks are globally sorted by (lo, hi), so this is an O(n)
        # run-boundary pass rather than a sort.
        loci = unique_loci(np.concatenate([chunk.lo for chunk in self._buffered]))

        if next_start is not None:
            end_locus = int((end + next_start) / 2)
            write_cutoff = next_start
        else:
            in_requested_range = loci[loci <= snp_last]
            if in_requested_range.size == 0:
                return _DiagVectorPartitionResult(
                    loci=loci,
                    sum_loci=np.array([], dtype=np.int64),
                    sum_values=np.array([], dtype=np.float64),
                    end_locus=end,
                    write_cutoff=end,
                    profile={"checkpoint": checkpoint},
                )
            end_locus = int(in_requested_range[-1])
            write_cutoff = end_locus

        center_hi = min(end_locus, snp_last)
        center_left = int(
            np.searchsorted(
                loci,
                center_lower_bound,
                side="left" if center_lower_inclusive else "right",
            )
        )
        center_right = int(np.searchsorted(loci, center_hi, side="right"))

        partition_sums = np.zeros(loci.size, dtype=np.float64)
        if diag_pos.size and center_left < center_right:
            for chunk in self._buffered:
                _accumulate_vector_chunk(
                    loci=loci,
                    diag_pos=diag_pos,
                    diag_val=diag_val,
                    row_lo=chunk.lo,
                    row_hi=chunk.hi,
                    row_shrink=chunk.shrink_ld,
                    center_left=center_left,
                    center_right=center_right,
                    partition_sums=partition_sums,
                )

        nonzero = partition_sums > 0.0
        return _DiagVectorPartitionResult(
            loci=loci,
            sum_loci=loci[nonzero],
            sum_values=partition_sums[nonzero],
            end_locus=end_locus,
            write_cutoff=write_cutoff,
            profile={"checkpoint": checkpoint},
        )
