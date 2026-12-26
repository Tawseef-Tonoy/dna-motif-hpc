#!/usr/bin/env python3
"""
Benchmark OpenMP CPU thread scaling against the sequential reference scanner.

Runs 1+ warm-up executions followed by repeated timed runs, verifies exact hit
agreement between scan_seq and scan_omp, writes results/omp_scaling.csv, and
generates results/omp_scaling.png.
"""

import argparse
import csv
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import preprocess  # noqa: E402
import verify_hits  # noqa: E402

SCAN_TIME_RE = re.compile(r"Scan time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
HITS_RE = re.compile(r"Hits found:\s*([0-9]+)")


def default_exe(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return REPO_ROOT / "build" / f"{name}{suffix}"


def runtime_env() -> Dict[str, str]:
    env = os.environ.copy()
    if os.name == "nt":
        mingw_bin = Path(r"C:\msys64\ucrt64\bin")
        if mingw_bin.is_dir():
            env["PATH"] = f"{mingw_bin};{env.get('PATH', '')}"
    return env


def detect_cpu_name() -> str:
    if os.name == "nt":
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            name = proc.stdout.strip()
            if name:
                return name
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def run_and_parse(cmd: List[str]) -> Tuple[float, int]:
    proc = subprocess.run(cmd, env=runtime_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    m_time = SCAN_TIME_RE.search(proc.stdout)
    m_hits = HITS_RE.search(proc.stdout)
    if not m_time or not m_hits:
        raise RuntimeError(f"Could not parse timing/hits from output:\n{proc.stdout}")
    return float(m_time.group(1)), int(m_hits.group(1))


def measure(cmd: List[str], warmup: int, runs: int) -> Tuple[List[float], int]:
    for _ in range(warmup):
        run_and_parse(cmd)
    times: List[float] = []
    hits = 0
    for _ in range(runs):
        t, h = run_and_parse(cmd)
        times.append(t)
        hits = h
    return times, hits


def parse_thread_list(raw: str) -> List[int]:
    threads = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not threads or any(t <= 0 for t in threads):
        raise ValueError(f"Invalid --threads list: {raw!r}")
    return sorted(set(threads))


def plot_results(
    rows: List[Dict[str, object]],
    seq_row: Dict[str, object],
    cpu_name: str,
    dna_len: int,
    num_motifs: int,
    chunk_size: int,
    out_plot: Path,
) -> None:
    threads = [int(r["threads"]) for r in rows]
    speedup_vs_seq = [float(r["speedup_vs_seq"]) for r in rows]
    speedup_vs_omp1 = [float(r["speedup_vs_omp1"]) for r in rows]
    throughput = [float(r["m_motif_pos_per_sec"]) for r in rows]
    seq_throughput = float(seq_row["m_motif_pos_per_sec"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.suptitle(
        f"OpenMP Thread Scaling — {cpu_name}\n"
        f"{dna_len / 1e6:.1f}M bp × {num_motifs} motifs | chunk={chunk_size} bp",
        fontsize=11,
        fontweight="bold",
    )

    # Left panel: Speedup curve
    ax1.plot(threads, speedup_vs_omp1, marker="o", linewidth=2, label="Speedup vs. OMP 1-thread")
    ax1.plot(threads, speedup_vs_seq, marker="s", linewidth=2, label="Speedup vs. scan_seq")
    ax1.plot(threads, threads, linestyle="--", color="gray", linewidth=1.2, label="Ideal linear")
    ax1.set_title("Speedup Scaling")
    ax1.set_xlabel("OpenMP Threads")
    ax1.set_ylabel("Speedup (×)")
    ax1.set_xticks(threads)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)

    # Right panel: Throughput curve
    ax2.plot(threads, throughput, marker="o", linewidth=2, color="#2a9d8f", label="scan_omp")
    ax2.axhline(
        seq_throughput,
        linestyle="--",
        color="#e76f51",
        linewidth=1.5,
        label=f"scan_seq ({seq_throughput:.1f} M motif-pos/s)",
    )
    for t, tp, r in zip(threads, throughput, rows):
        ax2.annotate(
            f"{float(r['mean_sec']):.2f}s",
            (t, tp),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    ax2.set_title("Motif-Position Throughput")
    ax2.set_xlabel("OpenMP Threads")
    ax2.set_ylabel("Throughput (M motif-pos/s)")
    ax2.set_xticks(threads)
    ax2.set_ylim(top=max(throughput) * 1.14)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_plot, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark OpenMP DNA motif scanner thread scaling.")
    parser.add_argument("--scan-seq", type=Path, default=default_exe("scan_seq"))
    parser.add_argument("--scan-omp", type=Path, default=default_exe("scan_omp"))
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "bench")
    parser.add_argument("--dna-len", type=int, default=10_000_000)
    parser.add_argument("--num-motifs", type=int, default=100)
    parser.add_argument("--threads", type=str, default="1,2,4,6,8,12")
    parser.add_argument("--chunk-size", type=int, default=32768)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "results" / "omp_scaling.csv")
    parser.add_argument("--out-plot", type=Path, default=REPO_ROOT / "results" / "omp_scaling.png")
    args = parser.parse_args()

    if not args.scan_seq.is_file():
        raise FileNotFoundError(f"scan_seq binary not found: {args.scan_seq}")
    if not args.scan_omp.is_file():
        raise FileNotFoundError(f"scan_omp binary not found: {args.scan_omp}")

    thread_list = parse_thread_list(args.threads)
    if 1 not in thread_list:
        thread_list = [1] + thread_list

    cpu_name = detect_cpu_name()
    print(f"CPU: {cpu_name} | logical CPUs: {os.cpu_count()}")
    print(f"Dataset: {args.dna_len:,} bp x {args.num_motifs} motifs | chunk_size={args.chunk_size} bp")

    args.data_dir.mkdir(parents=True, exist_ok=True)
    dna_path = args.data_dir / "dna.bin"
    pwm_path = args.data_dir / "pwms.bin"
    preprocess.generate_synthetic(args.data_dir, dna_len=args.dna_len, num_motifs=args.num_motifs, seed=42)

    # Verify exact agreement on the benchmark dataset before timing
    with tempfile.TemporaryDirectory(prefix="dna_motif_bench_verify_") as tmp:
        tmp_dir = Path(tmp)
        seq_tsv = tmp_dir / "seq.tsv"
        omp_tsv = tmp_dir / "omp.tsv"
        max_t = max(thread_list)
        run_and_parse([str(args.scan_seq), str(dna_path), str(pwm_path), "--out", str(seq_tsv)])
        run_and_parse(
            [
                str(args.scan_omp),
                str(dna_path),
                str(pwm_path),
                "--threads",
                str(max_t),
                "--chunk-size",
                str(args.chunk_size),
                "--out",
                str(omp_tsv),
            ]
        )
        ref = verify_hits.load_hits_tsv(seq_tsv)
        cand = verify_hits.load_hits_tsv(omp_tsv)
        if not verify_hits.compare_hit_maps(ref, cand, tol=1e-5):
            sys.exit(1)

    # Measure sequential baseline (scan_seq)
    print(f"\nBenchmarking scan_seq ({args.warmup} warmup, {args.runs} runs)...")
    seq_times, seq_hits = measure([str(args.scan_seq), str(dna_path), str(pwm_path)], args.warmup, args.runs)
    seq_mean = statistics.mean(seq_times)
    seq_std = statistics.stdev(seq_times) if len(seq_times) > 1 else 0.0
    seq_row: Dict[str, object] = {
        "mode": "scan_seq",
        "threads": 1,
        "chunk_size": 0,
        "dna_len": args.dna_len,
        "num_motifs": args.num_motifs,
        "hits": seq_hits,
        "mean_sec": seq_mean,
        "std_sec": seq_std,
        "speedup_vs_seq": 1.0,
        "speedup_vs_omp1": 1.0,
        "efficiency": 1.0,
        "m_pos_per_sec": (args.dna_len / 1e6) / seq_mean,
        "m_motif_pos_per_sec": (args.dna_len * args.num_motifs / 1e6) / seq_mean,
    }
    print(
        f"  scan_seq        : {seq_mean:.4f} ± {seq_std:.4f} s | "
        f"{seq_row['m_pos_per_sec']:.2f} M pos/s | {seq_row['m_motif_pos_per_sec']:.2f} M motif-pos/s"
    )

    omp_rows: List[Dict[str, object]] = []
    omp1_mean = 0.0
    for t in thread_list:
        print(f"Benchmarking scan_omp threads={t} ({args.warmup} warmup, {args.runs} runs)...")
        cmd = [
            str(args.scan_omp),
            str(dna_path),
            str(pwm_path),
            "--threads",
            str(t),
            "--chunk-size",
            str(args.chunk_size),
        ]
        times, hits = measure(cmd, args.warmup, args.runs)
        if hits != seq_hits:
            raise AssertionError(f"Hit count mismatch at threads={t}: expected {seq_hits}, got {hits}")
        mean_sec = statistics.mean(times)
        std_sec = statistics.stdev(times) if len(times) > 1 else 0.0
        if t == 1:
            omp1_mean = mean_sec
        sp_seq = seq_mean / mean_sec
        sp_omp1 = omp1_mean / mean_sec
        eff = sp_omp1 / t
        m_pos = (args.dna_len / 1e6) / mean_sec
        m_motif_pos = (args.dna_len * args.num_motifs / 1e6) / mean_sec
        row: Dict[str, object] = {
            "mode": "scan_omp",
            "threads": t,
            "chunk_size": args.chunk_size,
            "dna_len": args.dna_len,
            "num_motifs": args.num_motifs,
            "hits": hits,
            "mean_sec": mean_sec,
            "std_sec": std_sec,
            "speedup_vs_seq": sp_seq,
            "speedup_vs_omp1": sp_omp1,
            "efficiency": eff,
            "m_pos_per_sec": m_pos,
            "m_motif_pos_per_sec": m_motif_pos,
        }
        omp_rows.append(row)
        print(
            f"  scan_omp (t={t:2d}) : {mean_sec:.4f} ± {std_sec:.4f} s | "
            f"vs seq: {sp_seq:.2f}x | vs omp1: {sp_omp1:.2f}x (eff {eff * 100:.1f}%) | "
            f"{m_pos:.2f} M pos/s | {m_motif_pos:.2f} M motif-pos/s"
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "threads",
        "chunk_size",
        "dna_len",
        "num_motifs",
        "hits",
        "mean_sec",
        "std_sec",
        "speedup_vs_seq",
        "speedup_vs_omp1",
        "efficiency",
        "m_pos_per_sec",
        "m_motif_pos_per_sec",
    ]
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in [seq_row] + omp_rows:
            out_r = dict(r)
            for k in ["mean_sec", "std_sec", "speedup_vs_seq", "speedup_vs_omp1", "efficiency"]:
                out_r[k] = f"{float(out_r[k]):.6f}"
            for k in ["m_pos_per_sec", "m_motif_pos_per_sec"]:
                out_r[k] = f"{float(out_r[k]):.3f}"
            writer.writerow(out_r)

    plot_results(omp_rows, seq_row, cpu_name, args.dna_len, args.num_motifs, args.chunk_size, args.out_plot)
    print(f"\nWrote CSV:  {args.out_csv}")
    print(f"Wrote plot: {args.out_plot}")


if __name__ == "__main__":
    main()
