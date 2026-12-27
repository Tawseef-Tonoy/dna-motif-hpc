#!/usr/bin/env python3
"""
Benchmark CUDA GPU scanner versions (v1, v2, v3) against scan_seq and scan_omp.

Records both kernel-only and end-to-end runtimes (mean +/- std over repeated runs
after warm-up), verifies exact hit match vs scan_seq, writes results/gpu_benchmark.csv,
and generates results/gpu_benchmark.png.
"""

import argparse
import csv
import os
import re
import statistics
import struct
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
KERN_TIME_RE = re.compile(r"Kernel time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
HITS_RE = re.compile(r"Hits found:\s*([0-9]+)")
DEVICE_RE = re.compile(r"Device:\s*(.+)")


def default_exe(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return REPO_ROOT / "build" / f"{name}{suffix}"


def run_and_parse(cmd: List[str]) -> Tuple[float, float, int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    m_scan = SCAN_TIME_RE.search(proc.stdout)
    m_hits = HITS_RE.search(proc.stdout)
    m_kern = KERN_TIME_RE.search(proc.stdout)
    m_dev = DEVICE_RE.search(proc.stdout)
    if not m_scan or not m_hits:
        raise RuntimeError(f"Could not parse output:\n{proc.stdout}")
    scan_s = float(m_scan.group(1))
    kern_s = float(m_kern.group(1)) if m_kern else scan_s
    hits = int(m_hits.group(1))
    dev = m_dev.group(1).strip() if m_dev else ""
    return scan_s, kern_s, hits, dev


def measure(cmd: List[str], warmup: int, runs: int) -> Tuple[List[float], List[float], int, str]:
    dev = ""
    for _ in range(warmup):
        _, _, _, dev = run_and_parse(cmd)
    e2e_times: List[float] = []
    kern_times: List[float] = []
    hits = 0
    for _ in range(runs):
        s, k, h, d = run_and_parse(cmd)
        e2e_times.append(s)
        kern_times.append(k)
        hits = h
        if d:
            dev = d
    return e2e_times, kern_times, hits, dev


def plot_results(
    rows: List[Dict[str, object]],
    gpu_name: str,
    dna_len: int,
    num_motifs: int,
    out_plot: Path,
) -> None:
    labels = [str(r["label"]) for r in rows]
    e2e_tp = [float(r["e2e_m_motif_pos_per_sec"]) for r in rows]
    kern_tp = [float(r["kern_m_motif_pos_per_sec"]) for r in rows]
    speedups = [float(r["speedup_vs_seq"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle(
        f"CPU vs CUDA GPU Motif Scanning — {gpu_name}\n"
        f"{dna_len / 1e6:.1f}M bp × {num_motifs} motifs",
        fontsize=11,
        fontweight="bold",
    )

    x = list(range(len(labels)))
    colors = ["#e76f51", "#2a9d8f", "#457b9d", "#1d3557", "#6a4c93"]

    bars = ax1.bar(x, speedups, color=colors[: len(labels)], width=0.58)
    ax1.set_title("End-to-End Speedup vs Sequential CPU")
    ax1.set_ylabel("Speedup (×)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, sp, r in zip(bars, speedups, rows):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{sp:.1f}×\n({float(r['e2e_mean_sec']) * 1000:.1f} ms)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax1.set_ylim(top=max(speedups) * 1.18)

    w = 0.36
    ax2.bar([i - w / 2 for i in x], e2e_tp, width=w, color="#264653", label="End-to-End")
    ax2.bar([i + w / 2 for i in x], kern_tp, width=w, color="#2a9d8f", label="Kernel-Only")
    ax2.set_title("Throughput (M motif-positions / sec)")
    ax2.set_ylabel("M motif-pos / s")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax2.set_yscale("log")
    ax2.grid(True, axis="y", alpha=0.3, which="both")
    ax2.legend(loc="upper left", fontsize=9)

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_plot, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark CUDA GPU v1/v2/v3 vs CPU baselines.")
    parser.add_argument("--scan-seq", type=Path, default=default_exe("scan_seq"))
    parser.add_argument("--scan-omp", type=Path, default=default_exe("scan_omp"))
    parser.add_argument("--scan-gpu", type=Path, default=default_exe("scan_gpu"))
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "bench")
    parser.add_argument("--dna-len", type=int, default=10_000_000)
    parser.add_argument("--num-motifs", type=int, default=100)
    parser.add_argument("--omp-threads", type=int, default=os.cpu_count() or 16)
    parser.add_argument("--chunk-size", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--streams", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--dataset-label", type=str, default="")
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "results" / "gpu_benchmark.csv")
    parser.add_argument("--out-plot", type=Path, default=REPO_ROOT / "results" / "gpu_benchmark.png")
    args = parser.parse_args()

    dna_path = args.data_dir / "dna.bin"
    pwm_path = args.data_dir / "pwms.bin"
    if not dna_path.is_file() or not pwm_path.is_file():
        preprocess.generate_synthetic(args.data_dir, dna_len=args.dna_len, num_motifs=args.num_motifs, seed=42)

    with open(dna_path, "rb") as f:
        (args.dna_len,) = struct.unpack("<Q", f.read(8))
    with open(pwm_path, "rb") as f:
        args.num_motifs, _ = struct.unpack("<II", f.read(8))

    # Verify exact match of v3 against scan_seq on the benchmark dataset
    if not args.skip_verify:
        with tempfile.TemporaryDirectory(prefix="dna_motif_gpu_bench_verify_") as tmp:
            tmp_dir = Path(tmp)
            seq_tsv = tmp_dir / "seq.tsv"
            gpu_tsv = tmp_dir / "gpu_v3.tsv"
            run_and_parse([str(args.scan_seq), str(dna_path), str(pwm_path), "--out", str(seq_tsv)])
            run_and_parse([
                str(args.scan_gpu), str(dna_path), str(pwm_path),
                "--version", "v3", "--chunk-size", str(args.chunk_size), "--streams", str(args.streams),
                "--out", str(gpu_tsv),
            ])
            if not verify_hits.compare_hit_maps(
                verify_hits.load_hits_tsv(seq_tsv),
                verify_hits.load_hits_tsv(gpu_tsv),
                tol=1e-5,
            ):
                sys.exit(1)

    configs = [
        ("scan_seq", "CPU Seq (1T)", [str(args.scan_seq), str(dna_path), str(pwm_path)]),
        (
            "scan_omp",
            f"CPU OMP ({args.omp_threads}T)",
            [str(args.scan_omp), str(dna_path), str(pwm_path), "--threads", str(args.omp_threads)],
        ),
        ("cuda_v1", "GPU v1 (Base)", [str(args.scan_gpu), str(dna_path), str(pwm_path), "--version", "v1"]),
        ("cuda_v2", "GPU v2 (MemOpt)", [str(args.scan_gpu), str(dna_path), str(pwm_path), "--version", "v2"]),
        (
            "cuda_v3",
            f"GPU v3 ({args.streams}str)",
            [
                str(args.scan_gpu), str(dna_path), str(pwm_path),
                "--version", "v3", "--chunk-size", str(args.chunk_size), "--streams", str(args.streams),
            ],
        ),
    ]

    rows: List[Dict[str, object]] = []
    seq_mean = 0.0
    omp_mean = 0.0
    gpu_name = "NVIDIA GPU"
    expected_hits = None

    for mode, label, cmd in configs:
        e2e, kern, hits, dev = measure(cmd, args.warmup, args.runs)
        if dev:
            gpu_name = dev
        if expected_hits is None:
            expected_hits = hits
        elif hits != expected_hits:
            raise AssertionError(f"Hit count mismatch for {mode}: expected {expected_hits}, got {hits}")

        e2e_mean = statistics.mean(e2e)
        e2e_std = statistics.stdev(e2e) if len(e2e) > 1 else 0.0
        kern_mean = statistics.mean(kern)
        kern_std = statistics.stdev(kern) if len(kern) > 1 else 0.0

        if mode == "scan_seq":
            seq_mean = e2e_mean
        elif mode == "scan_omp":
            omp_mean = e2e_mean

        sp_seq = seq_mean / e2e_mean
        sp_omp = (omp_mean / e2e_mean) if omp_mean > 0 else 1.0
        nm_m = (args.dna_len * args.num_motifs) / 1e6

        row = {
            "mode": mode,
            "label": label,
            "dna_len": args.dna_len,
            "num_motifs": args.num_motifs,
            "hits": hits,
            "e2e_mean_sec": e2e_mean,
            "e2e_std_sec": e2e_std,
            "kern_mean_sec": kern_mean,
            "kern_std_sec": kern_std,
            "speedup_vs_seq": sp_seq,
            "speedup_vs_omp": sp_omp,
            "e2e_m_motif_pos_per_sec": nm_m / e2e_mean,
            "kern_m_motif_pos_per_sec": nm_m / kern_mean,
        }
        rows.append(row)
        print(
            f"{label:16s} | E2E: {e2e_mean:.4f} ± {e2e_std:.4f} s ({sp_seq:6.1f}x seq, {sp_omp:5.1f}x omp) "
            f"| Kernel: {kern_mean:.4f} s ({nm_m / kern_mean:8.1f} M motif-pos/s)"
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out_r = dict(r)
            for k in ("e2e_mean_sec", "e2e_std_sec", "kern_mean_sec", "kern_std_sec", "speedup_vs_seq", "speedup_vs_omp"):
                out_r[k] = f"{float(out_r[k]):.6f}"
            for k in ("e2e_m_motif_pos_per_sec", "kern_m_motif_pos_per_sec"):
                out_r[k] = f"{float(out_r[k]):.2f}"
            writer.writerow(out_r)

    plot_results(rows, gpu_name, args.dna_len, args.num_motifs, args.out_plot)
    print(f"\nWrote CSV:  {args.out_csv}")
    print(f"Wrote plot: {args.out_plot}")


if __name__ == "__main__":
    main()
