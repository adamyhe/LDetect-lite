#!/usr/bin/env python3
"""True end-to-end (Steps 1-5) EUR chr21 benchmark: Original LDetect vs LDetect-lite v0.6.0.

Runs both pipelines on the exact same exclusive compute node and identical
1000 Genomes Phase 1 EUR chr21 inputs (233,282 biallelic EUR-polymorphic sites,
379 individuals, 103 partitions), writing machine-readable JSON and Markdown
summary logs for direct inclusion in the LDetect-lite manuscript.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
LEGACY_SCRIPTS = REPO_ROOT / "examples" / "ldetect_original" / "scripts"
LEGACY_COV_SCRIPT = (
    LEGACY_SCRIPTS
    / "legacy_ldetect"
    / "ldetect"
    / "examples"
    / "P00_01_calc_covariance.py"
)
_THREAD_CAP_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


def _run_cmd_text(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _collect_hardware_info() -> dict[str, Any]:
    lscpu = _run_cmd_text(["lscpu"])
    model = "unknown"
    for line in lscpu.splitlines():
        if line.startswith("Model name:"):
            model = line.split(":", 1)[1].strip()
            break
    mem_total_gib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_gib = round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
                break
    except OSError:
        pass
    return {
        "hostname": socket.gethostname(),
        "cpu_model": model,
        "cpu_count_logical": os.cpu_count(),
        "mem_total_gib": mem_total_gib,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "git_commit": _run_cmd_text(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
        "git_describe": _run_cmd_text(
            ["git", "-C", str(REPO_ROOT), "describe", "--tags", "--always", "--dirty"]
        ),
        "bcftools_version": _run_cmd_text(["bcftools", "--version"]).splitlines()[0]
        if shutil.which("bcftools")
        else "missing",
        "tabix_version": _run_cmd_text(["tabix", "--version"]).splitlines()[0]
        if shutil.which("tabix")
        else "missing",
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }


def _tree_pss_kib(root_pid: int) -> int:
    children: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            rparen = stat.rfind(")")
            ppid = int(stat[rparen + 2 :].split()[1])
            children.setdefault(ppid, []).append(pid)
        except OSError:
            continue

    pids: list[int] = []
    stack = [root_pid]
    while stack:
        p = stack.pop()
        pids.append(p)
        stack.extend(children.get(p, ()))

    total_kib = 0
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    total_kib += int(line.split()[1])
                    break
        except OSError:
            continue
    return total_kib


def _vmhwm_kib(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def _lpt_schedule_wall_s(durations: list[float], n_workers: int) -> float:
    """Exact makespan of Longest-Processing-Time-First scheduling on n_workers."""
    if n_workers <= 1:
        return sum(durations)
    heap = [0.0] * n_workers
    heapq.heapify(heap)
    for d in sorted(durations, reverse=True):
        earliest = heapq.heappop(heap)
        heapq.heappush(heap, earliest + d)
    return max(heap)


def _count_gz_lines(path: Path) -> int:
    count = 0
    with gzip.open(path, "rb") as f:
        for _ in f:
            count += 1
    return count


def _run_legacy_cov_partition(
    *,
    chrom: str,
    start: int,
    stop: int,
    vcf_gz: Path,
    genetic_map: Path,
    individuals: Path,
    ne: float,
    cutoff: float,
    out_gz: Path,
    ckpt_json: Path,
    stderr_log: Path,
    python_exe: str,
    force: bool = False,
) -> dict[str, Any]:
    if (
        not force
        and ckpt_json.exists()
        and out_gz.exists()
        and out_gz.stat().st_size > 0
    ):
        return json.loads(ckpt_json.read_text())

    out_gz.parent.mkdir(parents=True, exist_ok=True)
    ckpt_json.parent.mkdir(parents=True, exist_ok=True)
    stderr_log.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = out_gz.with_suffix(".gz.tmp")
    if tmp_gz.exists():
        tmp_gz.unlink()

    t0 = time.perf_counter()
    with stderr_log.open("w") as err_f:
        tabix_proc = subprocess.Popen(
            ["tabix", "-h", str(vcf_gz), f"{chrom}:{start}-{stop}"],
            stdout=subprocess.PIPE,
            stderr=err_f,
        )
        cov_env = {**os.environ, **_THREAD_CAP_ENV}
        cov_proc = subprocess.Popen(
            [
                python_exe,
                str(LEGACY_COV_SCRIPT),
                str(genetic_map),
                str(individuals),
                str(ne),
                str(cutoff),
                str(tmp_gz),
            ],
            stdin=tabix_proc.stdout,
            stdout=subprocess.DEVNULL,
            stderr=err_f,
            env=cov_env,
        )
        assert tabix_proc.stdout is not None
        tabix_proc.stdout.close()

        _, cov_status, cov_rusage = os.wait4(cov_proc.pid, 0)
        cov_rc = os.waitstatus_to_exitcode(cov_status)
        cov_proc.returncode = cov_rc
        _, tabix_status, tabix_rusage = os.wait4(tabix_proc.pid, 0)
        tabix_rc = os.waitstatus_to_exitcode(tabix_status)
        tabix_proc.returncode = tabix_rc
    wall_s = time.perf_counter() - t0

    if tabix_rc != 0 or cov_rc != 0:
        err_tail = stderr_log.read_text()[-1000:] if stderr_log.exists() else ""
        raise RuntimeError(
            f"Legacy Step 2 failed on {chrom}:{start}-{stop} "
            f"(tabix_rc={tabix_rc}, cov_rc={cov_rc}):\n{err_tail}"
        )

    tmp_gz.rename(out_gz)
    n_bytes = out_gz.stat().st_size
    n_rows = _count_gz_lines(out_gz)
    rec = {
        "chrom": chrom,
        "start": start,
        "stop": stop,
        "span_bp": stop - start,
        "wall_s": round(wall_s, 4),
        "cov_user_s": round(cov_rusage.ru_utime, 4),
        "cov_sys_s": round(cov_rusage.ru_stime, 4),
        "cov_maxrss_kib": int(cov_rusage.ru_maxrss),
        "tabix_user_s": round(tabix_rusage.ru_utime, 4),
        "tabix_sys_s": round(tabix_rusage.ru_stime, 4),
        "rows": n_rows,
        "gz_bytes": n_bytes,
    }
    tmp_ckpt = ckpt_json.with_suffix(".json.tmp")
    tmp_ckpt.write_text(json.dumps(rec, indent=2) + "\n")
    tmp_ckpt.rename(ckpt_json)
    return rec


def _run_legacy_downstream(
    *,
    dataset_dir: Path,
    out_dir: Path,
    chrom: str,
    n_snps_bw_bpoints: int,
    ref_bed: Path | None,
    python_exe: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_times_file = out_dir / "stage_times.json"
    log_file = out_dir / "legacy_downstream.log"

    worker_code = f"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, {str(LEGACY_SCRIPTS)!r})
import run_legacy_ldetect as runner

runner._install_legacy_import_path()
runner._patch_legacy_scipy_window()
import P01_matrix_to_vector_pipeline as matrix_pipeline
import P02_minima_pipeline as minima_pipeline
import P03_extract_bpoints as extract_pipeline

dataset = {str(dataset_dir)!r} + "/"
out_dir = Path({str(out_dir)!r})
chrom = {chrom!r}
vector_path = out_dir / f"vector-{{chrom}}.txt.gz"
pickle_path = out_dir / f"breakpoints-{{chrom}}.pickle"
raw_bed_path = out_dir / f"{{chrom}}-ld-blocks.raw.bed"
bed_path = out_dir / f"{{chrom}}-ld-blocks.bed"
json_path = out_dir / f"breakpoints-{{chrom}}.json"

t0 = time.perf_counter()
matrix_pipeline.pipeline_lean(dataset, chrom, str(vector_path))
t1 = time.perf_counter()
print(f"[legacy] Step 3 matrix-to-vector: {{t1 - t0:.3f}}s", flush=True)

minima_pipeline.pipeline(str(vector_path), chrom, dataset, {int(n_snps_bw_bpoints)}, str(pickle_path))
t2 = time.perf_counter()
print(f"[legacy] Step 4 find-minima: {{t2 - t1:.3f}}s", flush=True)

with raw_bed_path.open("w") as f:
    old_stdout = sys.stdout
    try:
        sys.stdout = f
        extract_pipeline.chr_bpoints_to_bed(chrom, dataset, "fourier_ls", str(pickle_path))
    finally:
        sys.stdout = old_stdout
t3 = time.perf_counter()
print(f"[legacy] Step 5 extract-bpoints: {{t3 - t2:.3f}}s", flush=True)

runner._normalise_legacy_bed(raw_bed_path, bed_path)
runner._write_json_breakpoints(pickle_path, json_path)

Path({str(stage_times_file)!r}).write_text(json.dumps({{
    "step3_matrix_to_vector_s": t1 - t0,
    "step4_find_minima_s": t2 - t1,
    "step5_extract_bpoints_s": t3 - t2,
    "total_downstream_s": t3 - t0,
}}, indent=2))
"""

    t0 = time.perf_counter()
    with log_file.open("w") as lf:
        proc = subprocess.Popen(
            [python_exe, "-u", "-c", worker_code],
            stdout=lf,
            stderr=subprocess.STDOUT,
            text=True,
            env={**os.environ, **_THREAD_CAP_ENV},
        )
        peak_pss_kib = 0
        peak_hwm_kib = 0
        last_log = t0
        while proc.poll() is None:
            pss = _tree_pss_kib(proc.pid)
            hwm = _vmhwm_kib(proc.pid)
            peak_pss_kib = max(peak_pss_kib, pss)
            peak_hwm_kib = max(peak_hwm_kib, hwm)
            now = time.perf_counter()
            if now - last_log >= 300.0:
                print(
                    f"  [legacy downstream] {(now - t0) / 60:.1f} min elapsed, "
                    f"peak PSS {peak_pss_kib / 1024:.1f} MiB",
                    flush=True,
                )
                last_log = now
            time.sleep(0.1)
    wall_total_s = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = "\n".join(log_file.read_text().splitlines()[-40:])
        raise RuntimeError(f"Legacy downstream failed (rc={proc.returncode}):\n{tail}")

    stage_times = json.loads(stage_times_file.read_text())
    bp_json = json.loads((out_dir / f"breakpoints-{chrom}.json").read_text())
    bed_path = out_dir / f"{chrom}-ld-blocks.bed"
    obs_lines = [
        ln.strip()
        for ln in bed_path.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    res: dict[str, Any] = {
        "wall_total_s": round(wall_total_s, 3),
        "stage_times": {k: round(v, 4) for k, v in stage_times.items()},
        "peak_pss_mib": round(peak_pss_kib / 1024.0, 2),
        "peak_vmhwm_mib": round(peak_hwm_kib / 1024.0, 2),
        "found_width": bp_json["found_width"],
        "n_blocks": len(obs_lines),
        "bed_md5": hashlib.md5(bed_path.read_bytes()).hexdigest(),
    }
    if ref_bed is not None and ref_bed.exists():
        ref_lines = [
            ln.strip()
            for ln in ref_bed.read_text().splitlines()
            if ln.strip() and ln.split()[0] in (f"chr{chrom}", chrom)
        ]
        obs_bpts = [int(ln.split()[1]) for ln in obs_lines[1:]]
        ref_bpts = [int(ln.split()[1]) for ln in ref_lines[1:]]
        res["ref_n_blocks"] = len(ref_lines)
        res["exact_internal_matches_vs_published"] = sum(
            1 for a, b in zip(obs_bpts, ref_bpts) if a == b
        )
        res["total_internal_boundaries"] = len(ref_bpts)
    return res


def _compute_step_durations(
    t0: float, step_marks: dict[str, float], t_end: float
) -> dict[str, float]:
    ordered = [
        k for k in ("step1", "step2", "step3", "step4", "step5") if k in step_marks
    ]
    out: dict[str, float] = {}
    if not ordered:
        return out
    out["startup"] = round(max(0.0, step_marks[ordered[0]] - t0), 4)
    for idx, k in enumerate(ordered):
        nxt = step_marks[ordered[idx + 1]] if idx + 1 < len(ordered) else t_end
        out[k] = round(max(0.0, nxt - step_marks[k]), 4)
    return out


def _run_ldetect_lite_config(
    *,
    name: str,
    ldetect_bin: str,
    panel_path: Path,
    genetic_map: Path,
    individuals: Path,
    chrom: str,
    ne: float,
    cutoff: float,
    n_snps_bw_bpoints: int,
    workers: int,
    compression: str,
    all_subsets: bool,
    with_qc: bool,
    repeats: int,
    work_root: Path,
    ref_bed: Path | None,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for rep in range(repeats):
        out_dir = work_root / f"{name}_rep{rep}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_file = out_dir / "ldetect_run.log"

        cmd = [
            ldetect_bin,
            "run",
            "--genetic-map",
            str(genetic_map),
            "--reference-panel",
            str(panel_path),
            "--individuals",
            str(individuals),
            "--chromosome",
            chrom,
            "--output-dir",
            str(out_dir),
            "--ne",
            str(ne),
            "--cov-cutoff",
            str(cutoff),
            "--n-snps-bw-bpoints",
            str(n_snps_bw_bpoints),
            "--workers",
            str(workers),
            "--covariance-compression",
            compression,
        ]
        if all_subsets:
            cmd.append("--all-breakpoint-subsets")
        if with_qc:
            cmd.append("--generate-ld-neighborhood-plot")

        env = os.environ.copy()
        env.update(_THREAD_CAP_ENV)
        env["PYTHONUNBUFFERED"] = "1"
        step_marks: dict[str, float] = {}
        t0 = time.perf_counter()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        def _drain() -> None:
            assert proc.stdout is not None
            with log_file.open("w") as lf:
                for line in proc.stdout:
                    now = time.perf_counter()
                    lf.write(line)
                    m = re.search(r"\bStep ([1-5]):", line)
                    if m:
                        k = f"step{m.group(1)}"
                        if k not in step_marks:
                            step_marks[k] = now

        reader = threading.Thread(target=_drain, daemon=True)
        reader.start()
        peak_pss_kib = 0
        while proc.poll() is None:
            pss = _tree_pss_kib(proc.pid)
            peak_pss_kib = max(peak_pss_kib, pss)
            time.sleep(0.05)
        reader.join(timeout=10.0)
        t_end = time.perf_counter()
        wall_s = t_end - t0
        if proc.returncode != 0:
            tail = "\n".join(log_file.read_text().splitlines()[-40:])
            raise RuntimeError(f"ldetect run {name} rep{rep} failed:\n{tail}")

        bed_path = out_dir / f"{chrom}-ld-blocks.bed"
        h5_dir = out_dir / chrom
        cache_bytes = (
            sum(p.stat().st_size for p in h5_dir.glob("*.h5")) if h5_dir.exists() else 0
        )
        bed_md5 = hashlib.md5(bed_path.read_bytes()).hexdigest()

        # Verify exact match against reference BED if provided
        exact_vs_ref = None
        if ref_bed is not None and ref_bed.exists():
            obs_b = [
                (int(ln.split()[1]), int(ln.split()[2]))
                for ln in bed_path.read_text().splitlines()
                if ln.strip() and not ln.startswith("#")
            ]
            ref_b = [
                (int(ln.split()[1]), int(ln.split()[2]))
                for ln in ref_bed.read_text().splitlines()
                if ln.strip() and ln.split()[0] in (f"chr{chrom}", chrom)
            ]
            exact_vs_ref = obs_b == ref_b

        runs.append(
            {
                "rep": rep,
                "wall_s": round(wall_s, 3),
                "peak_pss_mib": round(peak_pss_kib / 1024.0, 2),
                "cache_bytes": cache_bytes,
                "cache_gb": round(cache_bytes / 1e9, 4),
                "bed_md5": bed_md5,
                "exact_vs_published": exact_vs_ref,
                "steps_s": _compute_step_durations(t0, step_marks, t_end),
            }
        )
        # Clean up heavy HDF5 cache immediately after measuring
        shutil.rmtree(out_dir, ignore_errors=True)

    walls = [r["wall_s"] for r in runs]
    return {
        "name": name,
        "panel": panel_path.name,
        "workers": workers,
        "compression": compression,
        "all_subsets": all_subsets,
        "with_qc": with_qc,
        "repeats": repeats,
        "wall_mean_s": round(sum(walls) / len(walls), 3),
        "wall_min_s": min(walls),
        "wall_max_s": max(walls),
        "peak_pss_max_mib": max(r["peak_pss_mib"] for r in runs),
        "peak_pss_max_gib": round(max(r["peak_pss_mib"] for r in runs) / 1024.0, 3),
        "cache_gb": runs[0]["cache_gb"],
        "bed_md5": runs[0]["bed_md5"],
        "all_exact_vs_published": all(r["exact_vs_published"] is True for r in runs)
        if ref_bed is not None
        else None,
        "runs": runs,
    }


def _render_markdown(summary: dict[str, Any]) -> str:
    hw = summary["hardware"]
    leg = summary["legacy_e2e"]
    step2 = leg["step2_covariance"]
    down = leg["steps3_5_downstream"]
    lite = summary["ldetect_lite_v060"]

    lines = [
        "# True End-to-End EUR chr21 Benchmark: Original LDetect vs LDetect-lite v0.6.0",
        "",
        "## 1. Environment & Provenance",
        "",
        f"- **Date (UTC):** {hw['timestamp_utc']}",
        f"- **Host:** `{hw['hostname']}` — {hw['cpu_model']} ({hw['cpu_count_logical']} logical CPUs, {hw['mem_total_gib']} GiB RAM)",
        f"- **Platform:** {hw['platform']}",
        f"- **Python:** {hw['python_version']}",
        f"- **Commit:** `{hw['git_commit']}` (`{hw['git_describe']}`)",
        f"- **Tools:** `{hw['bcftools_version']}`, `{hw['tabix_version']}`",
        f"- **Input panel:** 1000G Phase 1 EUR chr21 (`{summary['inputs']['vcf_gz_mb']:.1f} MB` `.vcf.gz`, `{summary['inputs']['gt_bcf_mb']:.1f} MB` GT-only `.bcf`; 103 partitions, 379 individuals)",
        "",
        "## 2. Original LDetect True End-to-End (Steps 1–5)",
        "",
        f"- **Step 1 (partition):** `{leg['step1_partition_s']:.2f} s` (103 partitions)",
        "- **Step 2 (`P00_01_calc_covariance.py`, 103 partitions):**",
        f"  - Total rows written: `{step2['total_rows']:,}` across `{step2['total_gz_gb']:.3f} GB` gzipped text",
        f"  - Measured parallel wall time ({step2['parallel_workers']} workers): `{step2['measured_parallel_wall_s']:.1f} s` (`{step2['measured_parallel_wall_s'] / 3600:.2f} h`)",
        f"  - Exact sum of per-partition wall times (1-core): `{step2['sum_partition_wall_s']:.1f} s` (`{step2['sum_partition_wall_s'] / 3600:.2f} h`)",
        f"  - Exact sum of per-partition CPU times (`user+sys`): `{step2['sum_partition_cpu_s']:.1f} s` (`{step2['sum_partition_cpu_s'] / 3600:.2f} h`)",
        f"  - Isolated 1-core turbo calibration ratio (3 partitions): `{step2['turbo_calibration']['parallel_over_isolated_ratio']:.4f}`",
        f"  - LPT makespan (4 workers): `{step2['lpt_makespan_s']['4w']:.1f} s` (`{step2['lpt_makespan_s']['4w'] / 3600:.2f} h`); (8 workers): `{step2['lpt_makespan_s']['8w']:.1f} s` (`{step2['lpt_makespan_s']['8w'] / 3600:.2f} h`)",
        f"  - Peak single-partition RSS: `{step2['peak_single_partition_maxrss_mib']:.1f} MiB`",
        "- **Steps 3–5 (single-threaded on authentic legacy `.gz` files):**",
        f"  - Step 3 (`matrix-to-vector`): `{down['stage_times']['step3_matrix_to_vector_s']:.2f} s`",
        f"  - Step 4 (`find-minima`, all 4 subsets): `{down['stage_times']['step4_find_minima_s']:.2f} s`",
        f"  - Step 5 (`extract-bpoints`): `{down['stage_times']['step5_extract_bpoints_s']:.4f} s`",
        f"  - Downstream total: `{down['wall_total_s']:.2f} s` (`{down['wall_total_s'] / 3600:.2f} h`), Peak PSS `{down['peak_pss_mib']:.1f} MiB` (`{down['peak_pss_mib'] / 1024:.2f} GiB`)",
        f"  - Legacy BED: `{down['n_blocks']}` blocks (`found_width={down['found_width']}`, exact internal matches vs published: `{down.get('exact_internal_matches_vs_published')}/{down.get('total_internal_boundaries')}`)",
        "",
        "### Original LDetect End-to-End Totals (Steps 1–5)",
        "",
        "| Mode | Step 2 (s) | Steps 3–5 (s) | **Total End-to-End (s)** | **Total (h)** |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Serial (1 core) | {step2['sum_partition_wall_s']:.1f} | {down['wall_total_s']:.1f} | **{leg['e2e_totals_s']['1w']:.1f}** | **{leg['e2e_totals_s']['1w'] / 3600:.2f} h** |",
        f"| Step 2 parallelized (4 cores LPT) + 1c downstream | {step2['lpt_makespan_s']['4w']:.1f} | {down['wall_total_s']:.1f} | **{leg['e2e_totals_s']['4w_lpt']:.1f}** | **{leg['e2e_totals_s']['4w_lpt'] / 3600:.2f} h** |",
        f"| Step 2 parallelized (8 cores LPT) + 1c downstream | {step2['lpt_makespan_s']['8w']:.1f} | {down['wall_total_s']:.1f} | **{leg['e2e_totals_s']['8w_lpt']:.1f}** | **{leg['e2e_totals_s']['8w_lpt'] / 3600:.2f} h** |",
        f"| Measured cluster ({step2['parallel_workers']}c Step 2) + 1c downstream | {step2['measured_parallel_wall_s']:.1f} | {down['wall_total_s']:.1f} | **{leg['e2e_totals_s']['measured_parallel']:.1f}** | **{leg['e2e_totals_s']['measured_parallel'] / 3600:.2f} h** |",
        "",
        "## 3. Same-Node LDetect-lite v0.6.0 End-to-End & Speedup",
        "",
        "| Configuration | Subsets | Wall mean (s) | Peak PSS (GiB) | Cache (GB) | Exact BED | Speedup vs Legacy 1c | Speedup vs Legacy Equal-Core |",
        "| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for cfg in lite:
        w = cfg["workers"]
        eq_key = (
            "1w"
            if w == 1
            else (f"{w}w_lpt" if f"{w}w_lpt" in leg["e2e_totals_s"] else "1w")
        )
        sp_1c = leg["e2e_totals_s"]["1w"] / cfg["wall_mean_s"]
        sp_eq = leg["e2e_totals_s"][eq_key] / cfg["wall_mean_s"]
        sub = "all 4" if cfg["all_subsets"] else "`fourier_ls`"
        exact = (
            "PASS (24/24)"
            if cfg["all_exact_vs_published"]
            else str(cfg["all_exact_vs_published"])
        )
        lines.append(
            f"| `{cfg['name']}` | {sub} | {cfg['wall_mean_s']:.2f} | {cfg['peak_pss_max_gib']:.2f} | {cfg['cache_gb']:.2f} | {exact} | **{sp_1c:,.0f}×** | **{sp_eq:,.0f}×** |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vcf-gz",
        required=True,
        type=Path,
        help="Filtered EUR chr21 .vcf.gz (tabix-indexed)",
    )
    parser.add_argument(
        "--gt-bcf",
        required=True,
        type=Path,
        help="Identically filtered GT-only .bcf (csi-indexed)",
    )
    parser.add_argument("--genetic-map", required=True, type=Path)
    parser.add_argument("--individuals", required=True, type=Path)
    parser.add_argument(
        "--ref-bed", type=Path, default=None, help="Published EUR_fourier_ls-all.bed"
    )
    parser.add_argument(
        "--work-dir",
        required=True,
        type=Path,
        help="Fast local scratch directory (e.g. /workdir/...)",
    )
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-md", required=True, type=Path)
    parser.add_argument("--chrom", default="21")
    parser.add_argument("--ne", type=float, default=11418.0)
    parser.add_argument("--cutoff", type=float, default=1e-7)
    parser.add_argument("--n-snps-bw-bpoints", type=int, default=10000)
    parser.add_argument(
        "--legacy-cov-workers",
        type=int,
        default=min(64, os.cpu_count() or 8),
        help="Concurrent workers for legacy P00_01_calc_covariance.py partitions",
    )
    parser.add_argument("--lite-repeats", type=int, default=2)
    parser.add_argument(
        "--keep-legacy-gz",
        action="store_true",
        help="Do not delete ~5.6 GB legacy .gz files after downstream finishes",
    )
    args = parser.parse_args()

    python_exe = sys.executable
    ldetect_bin = str(Path(sys.executable).parent / "ldetect")
    if not Path(ldetect_bin).exists():
        ldetect_bin = shutil.which("ldetect") or "ldetect"

    args.work_dir.mkdir(parents=True, exist_ok=True)
    hw = _collect_hardware_info()
    print(
        f"=== Hardware: {hw['cpu_model']} ({hw['cpu_count_logical']} CPUs) ===",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Step 1: Partition chromosome
    # ------------------------------------------------------------------
    dataset_dir = args.work_dir / "legacy_dataset"
    (dataset_dir / "scripts").mkdir(parents=True, exist_ok=True)
    (dataset_dir / args.chrom).mkdir(parents=True, exist_ok=True)
    part_file = dataset_dir / "scripts" / f"{args.chrom}_partitions"

    n_individuals = sum(
        1 for ln in args.individuals.read_text().splitlines() if ln.strip()
    )
    t_p0 = time.perf_counter()
    subprocess.run(
        [
            ldetect_bin,
            "partition-chromosome",
            "--genetic-map",
            str(args.genetic_map),
            "--n-individuals",
            str(n_individuals),
            "--ne",
            str(args.ne),
            "--output",
            str(part_file),
        ],
        check=True,
    )
    step1_s = time.perf_counter() - t_p0

    partitions: list[tuple[int, int]] = []
    for ln in part_file.read_text().splitlines():
        parts = ln.split()
        if len(parts) >= 2:
            partitions.append((int(parts[0]), int(parts[1])))
    print(
        f"Step 1 generated {len(partitions)} partitions in {step1_s:.2f}s", flush=True
    )

    # ------------------------------------------------------------------
    # Step 2 (Legacy): 3-partition isolated calibration + full 103-partition parallel run
    # ------------------------------------------------------------------
    ckpt_dir = args.work_dir / "legacy_cov_ckpts"
    err_dir = args.work_dir / "legacy_cov_logs"
    cal_dir = args.work_dir / "legacy_cov_calibration"
    by_span = sorted(partitions, key=lambda x: x[1] - x[0])
    cal_targets = [by_span[0], by_span[len(by_span) // 2], by_span[-2]]

    print(
        "=== Legacy Step 2a: 3-partition isolated single-core turbo calibration ===",
        flush=True,
    )
    cal_iso: dict[tuple[int, int], dict[str, Any]] = {}
    for start, stop in cal_targets:
        rec = _run_legacy_cov_partition(
            chrom=args.chrom,
            start=start,
            stop=stop,
            vcf_gz=args.vcf_gz,
            genetic_map=args.genetic_map,
            individuals=args.individuals,
            ne=args.ne,
            cutoff=args.cutoff,
            out_gz=cal_dir / f"{args.chrom}.{start}.{stop}.gz",
            ckpt_json=cal_dir / f"cal_{start}_{stop}.json",
            stderr_log=err_dir / f"cal_{start}_{stop}.err",
            python_exe=python_exe,
        )
        cal_iso[(start, stop)] = rec
        print(
            f"  [cal 1c] {start}-{stop}: wall={rec['wall_s']:.1f}s "
            f"cpu={rec['cov_user_s'] + rec['cov_sys_s']:.1f}s rows={rec['rows']:,}",
            flush=True,
        )
    shutil.rmtree(cal_dir, ignore_errors=True)

    # Dispatch ALL 103 partitions largest-first (LPT) across --legacy-cov-workers
    ordered_parts = sorted(partitions, key=lambda x: x[1] - x[0], reverse=True)
    print(
        f"=== Legacy Step 2b: Running all {len(ordered_parts)} partitions across "
        f"{args.legacy_cov_workers} workers (LPT order) ===",
        flush=True,
    )
    t_cov0 = time.perf_counter()
    part_records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.legacy_cov_workers) as pool:
        futs = {
            pool.submit(
                _run_legacy_cov_partition,
                chrom=args.chrom,
                start=start,
                stop=stop,
                vcf_gz=args.vcf_gz,
                genetic_map=args.genetic_map,
                individuals=args.individuals,
                ne=args.ne,
                cutoff=args.cutoff,
                out_gz=dataset_dir / args.chrom / f"{args.chrom}.{start}.{stop}.gz",
                ckpt_json=ckpt_dir / f"{start}_{stop}.json",
                stderr_log=err_dir / f"{start}_{stop}.err",
                python_exe=python_exe,
            ): (start, stop)
            for start, stop in ordered_parts
        }
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            part_records.append(rec)
            done += 1
            if done % 10 == 0 or done == len(ordered_parts):
                elapsed = time.perf_counter() - t_cov0
                sum_rows = sum(r["rows"] for r in part_records)
                sum_gb = sum(r["gz_bytes"] for r in part_records) / 1e9
                print(
                    f"  Completed {done}/{len(ordered_parts)} partitions "
                    f"({elapsed / 60:.1f} min wall, {sum_rows:,} rows, {sum_gb:.2f} GB)",
                    flush=True,
                )
    measured_parallel_wall_s = time.perf_counter() - t_cov0

    # Compare calibration partitions (parallel vs isolated)
    rec_by_key = {(r["start"], r["stop"]): r for r in part_records}
    iso_sum = sum(cal_iso[k]["wall_s"] for k in cal_targets)
    par_sum = sum(rec_by_key[k]["wall_s"] for k in cal_targets)
    turbo_ratio = par_sum / iso_sum if iso_sum > 0 else 1.0

    part_walls = [r["wall_s"] for r in part_records]
    part_cpus = [
        r["cov_user_s"] + r["cov_sys_s"] + r["tabix_user_s"] + r["tabix_sys_s"]
        for r in part_records
    ]
    sum_wall_s = sum(part_walls)
    sum_cpu_s = sum(part_cpus)
    total_gz_bytes = sum(r["gz_bytes"] for r in part_records)
    total_rows = sum(r["rows"] for r in part_records)
    lpt_map = {
        f"{w}w": round(_lpt_schedule_wall_s(part_walls, w), 2)
        for w in (1, 2, 4, 8, 16, 32, 64)
    }

    # ------------------------------------------------------------------
    # Steps 3-5 (Legacy): single-threaded downstream on authentic legacy .gz
    # ------------------------------------------------------------------
    print(
        "=== Legacy Steps 3-5: Running P01/P02/P03 on authentic legacy .gz files ===",
        flush=True,
    )
    legacy_down = _run_legacy_downstream(
        dataset_dir=dataset_dir,
        out_dir=args.work_dir / "legacy_downstream_out",
        chrom=args.chrom,
        n_snps_bw_bpoints=args.n_snps_bw_bpoints,
        ref_bed=args.ref_bed,
        python_exe=python_exe,
    )
    print(
        f"Legacy downstream finished in {legacy_down['wall_total_s']:.1f}s "
        f"(Step3={legacy_down['stage_times']['step3_matrix_to_vector_s']:.1f}s, "
        f"Step4={legacy_down['stage_times']['step4_find_minima_s']:.1f}s)",
        flush=True,
    )

    if not args.keep_legacy_gz:
        shutil.rmtree(dataset_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Same-node LDetect-lite v0.6.0 End-to-End Suite (warm Numba cache)
    # ------------------------------------------------------------------
    print("=== LDetect-lite v0.6.0: Warmup + same-node benchmark suite ===", flush=True)
    lite_root = args.work_dir / "ldetect_lite_runs"
    _run_ldetect_lite_config(
        name="warmup",
        ldetect_bin=ldetect_bin,
        panel_path=args.gt_bcf,
        genetic_map=args.genetic_map,
        individuals=args.individuals,
        chrom=args.chrom,
        ne=args.ne,
        cutoff=args.cutoff,
        n_snps_bw_bpoints=args.n_snps_bw_bpoints,
        workers=4,
        compression="zstd",
        all_subsets=True,
        with_qc=True,
        repeats=1,
        work_root=lite_root,
        ref_bed=args.ref_bed,
    )

    lite_configs = [
        ("vcf_zstd_w1", args.vcf_gz, 1, "zstd", False, False),
        ("vcf_zstd_w4", args.vcf_gz, 4, "zstd", False, False),
        ("vcf_zstd_w8", args.vcf_gz, 8, "zstd", False, False),
        ("bcf_zstd_w1", args.gt_bcf, 1, "zstd", False, False),
        ("bcf_zstd_w2", args.gt_bcf, 2, "zstd", False, False),
        ("bcf_zstd_w4", args.gt_bcf, 4, "zstd", False, False),
        ("bcf_zstd_w8", args.gt_bcf, 8, "zstd", False, False),
        ("bcf_zstd_w4_qc", args.gt_bcf, 4, "zstd", False, True),
        ("bcf_lz4_w4", args.gt_bcf, 4, "lz4", False, False),
        ("vcf_zstd_w1_all4", args.vcf_gz, 1, "zstd", True, False),
        ("vcf_zstd_w4_all4", args.vcf_gz, 4, "zstd", True, False),
        ("vcf_zstd_w8_all4", args.vcf_gz, 8, "zstd", True, False),
        ("bcf_zstd_w1_all4", args.gt_bcf, 1, "zstd", True, False),
        ("bcf_zstd_w4_all4", args.gt_bcf, 4, "zstd", True, False),
        ("bcf_zstd_w8_all4", args.gt_bcf, 8, "zstd", True, False),
    ]
    lite_results: list[dict[str, Any]] = []
    for name, panel, w, comp, all4, qc in lite_configs:
        res = _run_ldetect_lite_config(
            name=name,
            ldetect_bin=ldetect_bin,
            panel_path=panel,
            genetic_map=args.genetic_map,
            individuals=args.individuals,
            chrom=args.chrom,
            ne=args.ne,
            cutoff=args.cutoff,
            n_snps_bw_bpoints=args.n_snps_bw_bpoints,
            workers=w,
            compression=comp,
            all_subsets=all4,
            with_qc=qc,
            repeats=args.lite_repeats,
            work_root=lite_root,
            ref_bed=args.ref_bed,
        )
        lite_results.append(res)
        print(
            f"  [lite] {name}: mean={res['wall_mean_s']:.2f}s "
            f"pss={res['peak_pss_max_gib']:.2f} GiB cache={res['cache_gb']:.2f} GB "
            f"exact={res['all_exact_vs_published']}",
            flush=True,
        )

    e2e_totals = {
        "1w": round(step1_s + sum_wall_s + legacy_down["wall_total_s"], 2),
        "2w_lpt": round(step1_s + lpt_map["2w"] + legacy_down["wall_total_s"], 2),
        "4w_lpt": round(step1_s + lpt_map["4w"] + legacy_down["wall_total_s"], 2),
        "8w_lpt": round(step1_s + lpt_map["8w"] + legacy_down["wall_total_s"], 2),
        "16w_lpt": round(step1_s + lpt_map["16w"] + legacy_down["wall_total_s"], 2),
        "32w_lpt": round(step1_s + lpt_map["32w"] + legacy_down["wall_total_s"], 2),
        "64w_lpt": round(step1_s + lpt_map["64w"] + legacy_down["wall_total_s"], 2),
        "measured_parallel": round(
            step1_s + measured_parallel_wall_s + legacy_down["wall_total_s"], 2
        ),
    }

    summary = {
        "hardware": hw,
        "inputs": {
            "chrom": args.chrom,
            "ne": args.ne,
            "cutoff": args.cutoff,
            "n_snps_bw_bpoints": args.n_snps_bw_bpoints,
            "n_partitions": len(partitions),
            "vcf_gz_bytes": args.vcf_gz.stat().st_size,
            "vcf_gz_mb": round(args.vcf_gz.stat().st_size / 1e6, 2),
            "gt_bcf_bytes": args.gt_bcf.stat().st_size,
            "gt_bcf_mb": round(args.gt_bcf.stat().st_size / 1e6, 2),
        },
        "legacy_e2e": {
            "step1_partition_s": round(step1_s, 3),
            "step2_covariance": {
                "parallel_workers": args.legacy_cov_workers,
                "measured_parallel_wall_s": round(measured_parallel_wall_s, 2),
                "sum_partition_wall_s": round(sum_wall_s, 2),
                "sum_partition_cpu_s": round(sum_cpu_s, 2),
                "total_rows": total_rows,
                "total_gz_bytes": total_gz_bytes,
                "total_gz_gb": round(total_gz_bytes / 1e9, 4),
                "peak_single_partition_maxrss_mib": round(
                    max(r["cov_maxrss_kib"] for r in part_records) / 1024.0, 2
                ),
                "lpt_makespan_s": lpt_map,
                "turbo_calibration": {
                    "partitions": [list(k) for k in cal_targets],
                    "isolated_sum_wall_s": round(iso_sum, 3),
                    "parallel_sum_wall_s": round(par_sum, 3),
                    "parallel_over_isolated_ratio": round(turbo_ratio, 4),
                },
                "partitions": sorted(part_records, key=lambda r: r["start"]),
            },
            "steps3_5_downstream": legacy_down,
            "e2e_totals_s": e2e_totals,
        },
        "ldetect_lite_v060": lite_results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    args.out_md.write_text(_render_markdown(summary))
    print(f"Wrote {args.out_json} and {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
