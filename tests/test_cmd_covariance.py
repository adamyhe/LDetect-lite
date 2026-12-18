"""Tests for calc-covariance and partition-chromosome CLI argument wiring."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import pytest

from ldetect_lite._cli.cmd_covariance import register
from ldetect_lite._cli.cmd_partition import register as register_partition


def _parse_args(extra: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register(subparsers)
    return parser.parse_args(
        [
            "calc-covariance",
            "--genetic-map",
            "map.gz",
            "--individuals",
            "inds.txt",
            "--output",
            "out.h5",
            *extra,
        ]
    )


def _parse_partition_args(extra: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register_partition(subparsers)
    return parser.parse_args(
        [
            "partition-chromosome",
            "--genetic-map",
            "map.gz",
            "--n-individuals",
            "4",
            "--output",
            "parts.txt",
            *extra,
        ]
    )


def test_covariance_compression_defaults_to_zstd() -> None:
    assert _parse_args([]).covariance_compression == "zstd"


def test_covariance_compression_accepts_lzf() -> None:
    args = _parse_args(["--covariance-compression", "lzf"])
    assert args.covariance_compression == "lzf"


def test_ld_kernel_defaults_to_bitpacked() -> None:
    assert _parse_args([]).ld_kernel == "bitpacked"


def test_ld_kernel_accepts_uint8_reference_backend() -> None:
    args = _parse_args(["--ld-kernel", "uint8"])
    assert args.ld_kernel == "uint8"


def test_allow_nonmonotonic_map_flag_on_calc_covariance() -> None:
    assert _parse_args([]).allow_nonmonotonic_map is False
    assert _parse_args(["--allow-nonmonotonic-map"]).allow_nonmonotonic_map is True


def test_allow_nonmonotonic_map_flag_on_partition_chromosome(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _parse_partition_args([]).allow_nonmonotonic_map is False
    assert (
        _parse_partition_args(["--allow-nonmonotonic-map"]).allow_nonmonotonic_map
        is True
    )

    map_path = tmp_path / "nonmono.map.gz"
    with gzip.open(map_path, "wt") as f:
        f.write("chr1 100 0.5\n")
        f.write("chr1 200 1.0\n")
        f.write("chr1 300 0.2\n")
        f.write("chr1 400 0.3\n")
    out_path = tmp_path / "parts.txt"

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers()
    register_partition(subparsers)

    args_fail = parser.parse_args(
        [
            "partition-chromosome",
            "--genetic-map",
            str(map_path),
            "--n-individuals",
            "4",
            "--window-size",
            "2",
            "--output",
            str(out_path),
        ]
    )
    assert args_fail.func(args_fail) == 1
    assert "--allow-nonmonotonic-map" in capsys.readouterr().err
    assert not out_path.exists()

    args_ok = parser.parse_args(
        [
            "partition-chromosome",
            "--genetic-map",
            str(map_path),
            "--n-individuals",
            "4",
            "--window-size",
            "2",
            "--output",
            str(out_path),
            "--allow-nonmonotonic-map",
        ]
    )
    assert args_ok.func(args_ok) == 0
    assert out_path.exists()
    assert "not monotonically non-decreasing" in capsys.readouterr().err
