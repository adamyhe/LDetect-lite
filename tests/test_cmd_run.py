"""Tests for the run subcommand helpers."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pytest

from ldetect_lite._cli.cmd_run import (
    _breakpoint_subsets_for_run,
    _delete_covariance_cache,
    _is_valid_covariance_partition,
    _missing_thread_cap_env_vars,
    _resolve_workers,
    register,
)
from ldetect_lite.io.covariance_hdf5 import write_covariance_partition_hdf5


def test_full_covariance_partition_validates_against_full_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "valid.h5"
    write_covariance_partition_hdf5(
        path,
        i_pos=np.array([100], dtype=np.int32),
        j_pos=np.array([100], dtype=np.int32),
        shrink_ld=np.array([0.1]),
        i_gpos=np.array([0.1]),
        j_gpos=np.array([0.1]),
        naive_ld=np.array([0.1]),
        i_id=np.array(["rs1"]),
        j_id=np.array(["rs1"]),
    )

    assert _is_valid_covariance_partition(path, require_full=True)
    assert _is_valid_covariance_partition(path, require_full=False)


def test_compact_covariance_partition_validates_against_compact_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "compact.h5"
    write_covariance_partition_hdf5(
        path,
        i_pos=np.array([100], dtype=np.int32),
        j_pos=np.array([100], dtype=np.int32),
        shrink_ld=np.array([0.1]),
    )

    assert _is_valid_covariance_partition(path, require_full=False)
    assert not _is_valid_covariance_partition(path, require_full=True)


def test_invalid_covariance_partition_missing_shrink_ld(tmp_path: Path) -> None:
    path = tmp_path / "invalid.h5"
    path.write_text("not hdf5")

    assert not _is_valid_covariance_partition(path, require_full=False)


def test_run_subset_requests_only_final_breakpoint_subset() -> None:
    assert _breakpoint_subsets_for_run("fourier_ls", False) == {"fourier_ls"}


def test_run_all_breakpoint_subsets_preserves_full_output() -> None:
    assert _breakpoint_subsets_for_run("fourier_ls", True) is None


def _parse_run_args(extra: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register(subparsers)
    return parser.parse_args(
        [
            "run",
            "--genetic-map",
            "map.gz",
            "--reference-panel",
            "panel.vcf.gz",
            "--individuals",
            "inds.txt",
            "--chromosome",
            "chr1",
            "--output-dir",
            "out",
            *extra,
        ]
    )


def test_covariance_compression_defaults_to_zstd() -> None:
    assert _parse_run_args([]).covariance_compression == "zstd"


def test_covariance_compression_accepts_lzf() -> None:
    args = _parse_run_args(["--covariance-compression", "lzf"])
    assert args.covariance_compression == "lzf"


def test_covariance_compression_accepts_lz4() -> None:
    args = _parse_run_args(["--covariance-compression", "lz4"])
    assert args.covariance_compression == "lz4"


def test_ld_kernel_defaults_to_bitpacked() -> None:
    assert _parse_run_args([]).ld_kernel == "bitpacked"


def test_ld_kernel_accepts_uint8_reference_backend() -> None:
    args = _parse_run_args(["--ld-kernel", "uint8"])
    assert args.ld_kernel == "uint8"


def test_stage_workers_default_to_none_and_inherit_shared_workers() -> None:
    args = _parse_run_args(["--workers", "4"])
    assert args.matrix_workers is None
    assert args.local_search_workers is None
    assert args.metric_workers is None
    assert _resolve_workers(args.matrix_workers, args.workers) == 4
    assert _resolve_workers(args.local_search_workers, args.workers) == 4
    assert _resolve_workers(args.metric_workers, args.workers) == 4


def test_stage_worker_override_takes_precedence_over_shared_workers() -> None:
    args = _parse_run_args(["--workers", "4", "--local-search-workers", "1"])
    assert _resolve_workers(args.matrix_workers, args.workers) == 4
    assert _resolve_workers(args.local_search_workers, args.workers) == 1


def test_missing_thread_cap_env_vars_requires_all_caps(monkeypatch) -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")

    assert _missing_thread_cap_env_vars() == [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    ]


def test_matrix_backend_defaults_to_array_and_accepts_legacy() -> None:
    assert _parse_run_args([]).matrix_backend == "array"
    assert _parse_run_args(["--matrix-backend", "legacy"]).matrix_backend == "legacy"


def test_filter_window_defaults_to_symmetric_and_accepts_scipy_periodic() -> None:
    assert _parse_run_args([]).filter_window == "symmetric"
    assert (
        _parse_run_args(["--filter-window", "scipy-periodic"]).filter_window
        == "scipy-periodic"
    )


def test_filter_workers_defaults_to_one_and_accepts_override() -> None:
    assert _parse_run_args([]).filter_workers == 1
    assert _parse_run_args(["--filter-workers", "4"]).filter_workers == 4


def test_delete_covariance_cache_defaults_to_false() -> None:
    assert _parse_run_args([]).delete_covariance_cache is False


def test_delete_covariance_cache_flag_sets_true() -> None:
    args = _parse_run_args(["--delete-covariance-cache"])
    assert args.delete_covariance_cache is True


def test_force_covariance_defaults_to_false_and_flag_sets_true() -> None:
    assert _parse_run_args([]).force_covariance is False
    assert _parse_run_args(["--force-covariance"]).force_covariance is True


def test_delete_covariance_cache_removes_directory(tmp_path: Path) -> None:
    cov_dir = tmp_path / "22"
    cov_dir.mkdir()
    (cov_dir / "22.100.200.h5").write_bytes(b"")
    (cov_dir / "22.200.300.h5").write_bytes(b"")

    _delete_covariance_cache(cov_dir)

    assert not cov_dir.exists()


def test_delete_covariance_cache_noop_when_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    _delete_covariance_cache(missing)  # must not raise
    assert not missing.exists()


def test_allow_nonmonotonic_map_defaults_to_false_and_flag_sets_true() -> None:
    assert _parse_run_args([]).allow_nonmonotonic_map is False
    assert _parse_run_args(["--allow-nonmonotonic-map"]).allow_nonmonotonic_map is True


def test_run_returns_exit_code_1_on_nonmonotonic_map_without_opt_in(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    map_path = tmp_path / "nonmono.map.gz"
    with gzip.open(map_path, "wt") as f:
        f.write("chr1 100 0.5\n")
        f.write("chr1 200 1.0\n")
        f.write("chr1 300 0.2\n")
    inds_path = tmp_path / "inds.txt"
    inds_path.write_text("sample_a\nsample_b\n")
    out_dir = tmp_path / "out"

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register(subparsers)
    args = parser.parse_args(
        [
            "run",
            "--genetic-map",
            str(map_path),
            "--reference-panel",
            str(tmp_path / "unused.vcf.gz"),
            "--individuals",
            str(inds_path),
            "--chromosome",
            "chr1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert args.func(args) == 1
    assert "--allow-nonmonotonic-map" in capsys.readouterr().err
