#!/usr/bin/env python3
"""
Benchmark Phase 3 Heterogeneous CPU+GPU execution (Static splits + Adaptive scheduler)
on real Human Chromosome 22 x 200 JASPAR 2024 vertebrate motifs (or any binary dataset).

Sweeps:
  - Static CPU/GPU splits: 100/0 (CPU-only), 50/50, 20/80, 10/90, 5/95, 0/100 (GPU-only)
  - Adaptive chunk sizes: 1 MB, 2 MB, 4 MB, 8 MB

Writes results/chr22_hybrid_benchmark.csv and results/chr22_hybrid_benchmark.png.
"""

import argparse
import csv
import os
import re
import statistics
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent

SCAN_RE = re.compile(r"Scan time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
DEV_TIME_RE = re.compile(r"CPU time:\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*\|\s*GPU time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
SPLIT_RE = re.compile(r"Work split:\s*CPU=\d+ bp \(([0-9.]+)%, \d+ chunks\)\s*\|\s*GPU=\d+ bp \(([0-9.]+)%, \d+ chunks\)")
HITS_RE = re.compile(r"Hits found:\s*([0-9]+)")
DEVICE_RE = re.compile(r"Device:\s*(.+)")


def default_exe(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return REPO_ROOT / "build" / f"{name}{suffix}"


def run_once(cmd: List[str]) -> Tuple[float, float, float, float, float, int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    m_scan = SCAN_RE.search(proc.stdout)
    m_dev_t = DEV_TIME_RE.search(proc.stdout)
    m_split = SPLIT_RE.search(proc.stdout)
    m_hits = HITS_RE.search(proc.stdout)
    m_dev = DEVICE_RE.search(proc.stdout)
    if not (m_scan and m_dev_t and m_split and m_hits):
        raise RuntimeError(f"Could not parse output:\n{proc.stdout}")
    return (
        float(m_scan.group(1)),
        float(m_dev_t.group(1)),
        float(m_dev_t.group(2)),
        float(m_split.group(1)),
        float(m_split.group(2)),
        int(m_hits.group(1)),
        m_dev.group(1).strip() if m_dev else "NVIDIA GPU",
    )


def measure(cmd: List[str], warmup: int, runs: int) -> Dict[str, object]:
    dev = "NVIDIA GPU"
    for _ in range(warmup):
        _, _, _, _, _, _, dev = run_once(cmd)
    scans, cpus, gpus, cpu_pcts, gpu_pcts = [], [], [], [], []
    hits = 0
    for _ in range(runs):
        s, ct, gt, cp, gp, h, d = run_once(cmd)
        scans.append(s)
        cpus.append(ct)
        gpus.append(gt)
        cpu_pcts.append(cp)
        gpu_pcts.append(gp)
        hits = h
        dev = d
    return {
        "mean_sec": statistics.mean(scans),
        "std_sec": statistics.stdev(scans) if len(scans) > 1 else 0.0,
        "cpu_time_sec": statistics.mean(cpus),
        "gpu_time_sec": statistics.mean(gpus),
        "cpu_pct": statistics.mean(cpu_pcts),
        "gpu_pct": statistics.mean(gpu_pcts),
        "hits": hits,
        "device": dev,
    }


def plot_results(
    rows: List[Dict[str, object]],
    gpu_name: str,
    dna_len: int,
    num_motifs: int,
    out_plot: Path,
) -> None:
    # Panel 1: Static split sweep (excluding 100% CPU so GPU-scale bars stay legible; annotate CPU-only)
    static_rows = [r for r in rows if r["group"] == "static" and float(r["cpu_pct"]) < 99.0]
    adapt_rows = [r for r in rows if r["group"] == "adaptive"]
    gpu_only_sec = next(float(r["mean_sec"]) for r in rows if r["label"] == "Static 0/100\n(GPU-only)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.suptitle(
        f"Phase 3 Heterogeneous CPU + GPU Execution — {gpu_name}\n"
        f"Real Human Chr22 ({dna_len / 1e6:.2f}M bp) × {num_motifs} JASPAR 2024 Vertebrate Motifs",
        fontsize=11,
        fontweight="bold",
    )

    # Left: Static CPU/GPU Split Sweep (CPU time vs GPU time vs Total E2E)
    s_labels = [str(r["label"]) for r in static_rows]
    s_means = [float(r["mean_sec"]) * 1000.0 for r in static_rows]
    s_stds = [float(r["std_sec"]) * 1000.0 for r in static_rows]
    x1 = list(range(len(s_labels)))
    bars1 = ax1.bar(x1, s_means, yerr=s_stds, capsize=4, color=["#e76f51", "#f4a261", "#2a9d8f", "#2a9d8f", "#457b9d"], width=0.58)
    ax1.axhline(gpu_only_sec * 1000.0, linestyle="--", color="#1d3557", linewidth=1.3, label=f"GPU-only ({gpu_only_sec * 1000:.1f} ms)")
    ax1.set_title("Static CPU/GPU Split Sweep")
    ax1.set_ylabel("End-to-End Scan Time (ms) — lower is better")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(s_labels, fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)
    for b, v in zip(bars1, s_means):
        ax1.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(top=max(s_means) * 1.16)

    # Right: Adaptive Chunk Size Sweep vs GPU-only & Best Static
    best_static_sec = min(float(r["mean_sec"]) for r in static_rows)
    a_labels = [str(r["label"]) for r in adapt_rows]
    a_means = [float(r["mean_sec"]) * 1000.0 for r in adapt_rows]
    a_stds = [float(r["std_sec"]) * 1000.0 for r in adapt_rows]
    x2 = list(range(len(a_labels)))
    bars2 = ax2.bar(x2, a_means, yerr=a_stds, capsize=4, color="#6a4c93", width=0.55)
    ax2.axhline(gpu_only_sec * 1000.0, linestyle="--", color="#457b9d", linewidth=1.4, label=f"GPU-only ({gpu_only_sec * 1000:.1f} ms)")
    ax2.axhline(best_static_sec * 1000.0, linestyle=":", color="#2a9d8f", linewidth=1.6, label=f"Best Static ({best_static_sec * 1000:.1f} ms)")
    ax2.set_title("Adaptive Scheduler Chunk-Size Sensitivity")
    ax2.set_ylabel("End-to-End Scan Time (ms) — lower is better")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(a_labels, fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)
    for b, r in zip(bars2, adapt_rows):
        v = float(r["mean_sec"]) * 1000.0
        ax2.text(
            b.get_x() + b.get_width() / 2, v,
            f"{v:.1f} ms\n({float(r['cpu_pct']):.1f}% CPU)",
            ha="center", va="bottom", fontsize=8,
        )
    ax2.set_ylim(top=max(max(a_means), gpu_only_sec * 1000.0) * 1.22)

    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_plot, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 3 static & adaptive CPU+GPU hybrid scanner.")
    parser.add_argument("--scan-hybrid", type=Path, default=default_exe("scan_hybrid"))
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "processed" / "chr22_jaspar200")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-csv", type=Path, default=REPO_ROOT / "results" / "chr22_hybrid_benchmark.csv")
    parser.add_argument("--out-plot", type=Path, default=REPO_ROOT / "results" / "chr22_hybrid_benchmark.png")
    args = parser.parse_args()

    dna_path = args.data_dir / "dna.bin"
    pwm_path = args.data_dir / "pwms.bin"
    with open(dna_path, "rb") as f:
        (dna_len,) = struct.unpack("<Q", f.read(8))
    with open(pwm_path, "rb") as f:
        num_motifs, _ = struct.unpack("<II", f.read(8))

    configs = [
        ("static", "Static 100/0\n(CPU-only)", ["--mode", "static", "--cpu-frac", "1.0"]),
        ("static", "Static 50/50", ["--mode", "static", "--cpu-frac", "0.50"]),
        ("static", "Static 20/80", ["--mode", "static", "--cpu-frac", "0.20"]),
        ("static", "Static 10/90", ["--mode", "static", "--cpu-frac", "0.10"]),
        ("static", "Static 5/95", ["--mode", "static", "--cpu-frac", "0.05"]),
        ("static", "Static 0/100\n(GPU-only)", ["--mode", "static", "--cpu-frac", "0.0"]),
        ("adaptive", "Adaptive\n1 MB", ["--mode", "adaptive", "--chunk-size", str(1 * 1024 * 1024)]),
        ("adaptive", "Adaptive\n2 MB", ["--mode", "adaptive", "--chunk-size", str(2 * 1024 * 1024)]),
        ("adaptive", "Adaptive\n4 MB", ["--mode", "adaptive", "--chunk-size", str(4 * 1024 * 1024)]),
        ("adaptive", "Adaptive\n8 MB", ["--mode", "adaptive", "--chunk-size", str(8 * 1024 * 1024)]),
    ]

    rows: List[Dict[str, object]] = []
    gpu_name = "NVIDIA GPU"
    expected_hits = None

    print(f"Dataset: {dna_len:,} bp x {num_motifs} motifs | warmup={args.warmup}, runs={args.runs}\n")

    for group, label, extra in configs:
        cmd = [str(args.scan_hybrid), str(dna_path), str(pwm_path)] + extra
        res = measure(cmd, args.warmup, args.runs)
        gpu_name = str(res["device"])
        if expected_hits is None:
            expected_hits = res["hits"]
        elif res["hits"] != expected_hits:
            raise AssertionError(f"Hit count mismatch for {label}: expected {expected_hits}, got {res['hits']}")

        mean_s = float(res["mean_sec"])
        nm_m = (dna_len * num_motifs) / 1e6
        row = {
            "group": group,
            "label": label,
            "dna_len": dna_len,
            "num_motifs": num_motifs,
            "hits": res["hits"],
            "mean_sec": mean_s,
            "std_sec": res["std_sec"],
            "cpu_time_sec": res["cpu_time_sec"],
            "gpu_time_sec": res["gpu_time_sec"],
            "cpu_pct": res["cpu_pct"],
            "gpu_pct": res["gpu_pct"],
            "m_pos_per_sec": (dna_len / 1e6) / mean_s,
            "m_motif_pos_per_sec": nm_m / mean_s,
        }
        rows.append(row)
        flat_label = label.replace("\n", " ")
        print(
            f"{flat_label:24s} | E2E: {mean_s:.4f} ± {float(res['std_sec']):.4f} s "
            f"| CPU: {float(res['cpu_time_sec']):.4f}s ({float(res['cpu_pct']):5.1f}%) "
            f"| GPU: {float(res['gpu_time_sec']):.4f}s ({float(res['gpu_pct']):5.1f}%) "
            f"| {nm_m / mean_s:8.1f} M motif-pos/s"
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out_r = dict(r)
            out_r["label"] = str(out_r["label"]).replace("\n", " ")
            for k in ("mean_sec", "std_sec", "cpu_time_sec", "gpu_time_sec"):
                out_r[k] = f"{float(out_r[k]):.6f}"
            for k in ("cpu_pct", "gpu_pct", "m_pos_per_sec", "m_motif_pos_per_sec"):
                out_r[k] = f"{float(out_r[k]):.2f}"
            writer.writerow(out_r)

    plot_results(rows, gpu_name, dna_len, num_motifs, args.out_plot)
    print(f"\nWrote CSV:  {args.out_csv}")
    print(f"Wrote plot: {args.out_plot}")


if __name__ == "__main__":
    main()
