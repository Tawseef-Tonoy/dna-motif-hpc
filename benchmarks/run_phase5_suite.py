#!/usr/bin/env python3
"""
Phase 5 Controlled Benchmark Suite & Publication Plots (Real Human Chr1 + JASPAR 2024).

Runs 1 warm-up followed by 3 timed runs (mean +/- std) across all required sweeps:
  1) Motif batch size sweep: 1, 10, 50, 200, 500 JASPAR 2024 PWMs on 10M bp real Human Chr1
     (including GPU H2D / Kernel / D2H phase breakdown)
  2) Sequence length sweep: 1M, 10M, 50M, 100M bp real Human Chr1 x 50 JASPAR 2024 PWMs
  3) All 5 execution modes summary + phase breakdown on 50M bp real Human Chr1 x 200 PWMs:
       - 1-thread CPU (scan_seq)
       - Multi-thread CPU (scan_omp 16T)
       - GPU-only (scan_hybrid 0/100 + scan_gpu v2 phase timings)
       - Static CPU+GPU (10/90)
       - Adaptive CPU+GPU (8 MB chunks)

Writes CSVs and plots into results/.
"""

import argparse
import csv
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import preprocess  # noqa: E402

SCAN_RE = re.compile(r"Scan time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
H2D_RE = re.compile(r"H2D time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
KERN_RE = re.compile(r"Kernel time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
D2H_RE = re.compile(r"D2H time:\s*([0-9]+(?:\.[0-9]+)?)\s*s")
HITS_RE = re.compile(r"Hits found:\s*([0-9]+)")


def exe(name: str) -> str:
    suffix = ".exe" if os.name == "nt" else ""
    return str(REPO_ROOT / "build" / f"{name}{suffix}")


def run_once(cmd: List[str]) -> Dict[str, float]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    m_scan = SCAN_RE.search(proc.stdout)
    m_hits = HITS_RE.search(proc.stdout)
    if not m_scan or not m_hits:
        raise RuntimeError(f"Parse error:\n{proc.stdout}")
    m_h2d = H2D_RE.search(proc.stdout)
    m_kern = KERN_RE.search(proc.stdout)
    m_d2h = D2H_RE.search(proc.stdout)
    return {
        "scan_s": float(m_scan.group(1)),
        "h2d_s": float(m_h2d.group(1)) if m_h2d else 0.0,
        "kern_s": float(m_kern.group(1)) if m_kern else 0.0,
        "d2h_s": float(m_d2h.group(1)) if m_d2h else 0.0,
        "hits": float(m_hits.group(1)),
    }


def measure(cmd: List[str], warmup: int, runs: int) -> Dict[str, float]:
    for _ in range(warmup):
        run_once(cmd)
    vals = [run_once(cmd) for _ in range(runs)]
    scans = [v["scan_s"] for v in vals]
    return {
        "mean_s": statistics.mean(scans),
        "std_s": statistics.stdev(scans) if len(scans) > 1 else 0.0,
        "h2d_s": statistics.mean(v["h2d_s"] for v in vals),
        "kern_s": statistics.mean(v["kern_s"] for v in vals),
        "d2h_s": statistics.mean(v["d2h_s"] for v in vals),
        "hits": int(vals[-1]["hits"]),
    }


def prepare_datasets(raw_dir: Path, proc_dir: Path) -> Tuple[Dict[int, Path], Dict[int, Path]]:
    proc_dir.mkdir(parents=True, exist_ok=True)
    chr1_gz = raw_dir / "Homo_sapiens.GRCh38.dna.chromosome.1.fa.gz"
    jaspar_path = raw_dir / "JASPAR2024_CORE_vertebrates_nr.jaspar"

    dna_sizes = [1_000_000, 10_000_000, 50_000_000, 100_000_000]
    dna_paths: Dict[int, Path] = {}
    for sz in dna_sizes:
        p = proc_dir / f"chr1_{sz // 1_000_000}m.bin"
        if not p.is_file():
            n_bp = preprocess.encode_fasta(chr1_gz, p, max_bases=sz)
            print(f"[prep] {p.name}: {n_bp:,} bp")
        dna_paths[sz] = p

    motif_counts = [1, 10, 50, 200, 500]
    pwm_paths: Dict[int, Path] = {}
    all_motifs = None
    for m in motif_counts:
        p = proc_dir / f"jaspar_{m}.bin"
        if not p.is_file():
            if all_motifs is None:
                all_motifs = preprocess.parse_jaspar_file(jaspar_path, max_motifs=500)
            n_m, max_l = preprocess.write_pwms_bin(all_motifs[:m], p, threshold_frac=0.92)
            print(f"[prep] {p.name}: {n_m} motifs (max_len={max_l})")
        pwm_paths[m] = p

    return dna_paths, pwm_paths


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_motif_sweep(rows: List[Dict[str, object]], phase_rows: List[Dict[str, object]], out_path: Path) -> None:
    motifs = sorted(set(int(r["num_motifs"]) for r in rows))
    modes = ["CPU Seq (1T)", "CPU OMP (16T)", "GPU-only", "Static 10/90", "Adaptive (4MB)"]
    colors = {
        "CPU Seq (1T)": "#e76f51",
        "CPU OMP (16T)": "#f4a261",
        "GPU-only": "#457b9d",
        "Static 10/90": "#2a9d8f",
        "Adaptive (4MB)": "#6a4c93",
    }

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle(
        "Phase 5 Sweep 1: Motif Batch Size Scaling (10M bp Real Human Chr1 × 1–500 JASPAR 2024 PWMs)",
        fontsize=11.5, fontweight="bold",
    )

    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode]
        xs = [int(r["num_motifs"]) for r in sub]
        ys_rt = [float(r["mean_sec"]) * 1000.0 for r in sub]
        ys_tp = [float(r["m_motif_pos_per_sec"]) for r in sub]
        ax1.plot(xs, ys_rt, marker="o", linewidth=2, color=colors[mode], label=mode)
        ax2.plot(xs, ys_tp, marker="s", linewidth=2, color=colors[mode], label=mode)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(motifs)
    ax1.set_xticklabels([str(m) for m in motifs])
    ax1.set_title("End-to-End Runtime (ms)")
    ax1.set_xlabel("Number of PWMs (M)")
    ax1.set_ylabel("Runtime (ms, log scale)")
    ax1.grid(True, alpha=0.3, which="both")
    ax1.legend(fontsize=8)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(motifs)
    ax2.set_xticklabels([str(m) for m in motifs])
    ax2.set_title("Throughput (M motif-pos / s)")
    ax2.set_xlabel("Number of PWMs (M)")
    ax2.set_ylabel("M motif-pos / s (log scale)")
    ax2.grid(True, alpha=0.3, which="both")
    ax2.legend(fontsize=8)

    # Panel 3: GPU v2 Phase Breakdown (H2D, Kernel, D2H) % of GPU execution
    x3 = np.arange(len(phase_rows))
    h2d_ms = np.array([float(r["h2d_sec"]) * 1000.0 for r in phase_rows])
    kern_ms = np.array([float(r["kern_sec"]) * 1000.0 for r in phase_rows])
    d2h_ms = np.array([float(r["d2h_sec"]) * 1000.0 for r in phase_rows])
    tot = np.maximum(h2d_ms + kern_ms + d2h_ms, 1e-6)
    ax3.bar(x3, 100.0 * h2d_ms / tot, label="H2D Transfer", color="#e9c46a", width=0.55)
    ax3.bar(x3, 100.0 * kern_ms / tot, bottom=100.0 * h2d_ms / tot, label="GPU Kernel", color="#2a9d8f", width=0.55)
    ax3.bar(x3, 100.0 * d2h_ms / tot, bottom=100.0 * (h2d_ms + kern_ms) / tot, label="D2H Transfer", color="#e76f51", width=0.55)
    ax3.set_xticks(x3)
    ax3.set_xticklabels([str(r["num_motifs"]) for r in phase_rows])
    ax3.set_title("GPU Phase Breakdown (H2D / Compute / D2H)")
    ax3.set_xlabel("Number of PWMs (M)")
    ax3.set_ylabel("Share of GPU Time (%)")
    ax3.set_ylim(0, 108)
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_length_sweep(rows: List[Dict[str, object]], out_path: Path) -> None:
    lengths = sorted(set(int(r["dna_len"]) for r in rows))
    modes = ["CPU Seq (1T)", "CPU OMP (16T)", "GPU-only", "Static 10/90", "Adaptive (8MB)"]
    colors = {
        "CPU Seq (1T)": "#e76f51",
        "CPU OMP (16T)": "#f4a261",
        "GPU-only": "#457b9d",
        "Static 10/90": "#2a9d8f",
        "Adaptive (8MB)": "#6a4c93",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle(
        "Phase 5 Sweep 2: Sequence Length Scaling (1M–100M bp Real Human Chr1 × 50 JASPAR 2024 PWMs)",
        fontsize=11.5, fontweight="bold",
    )

    for mode in modes:
        sub = [r for r in rows if r["mode"] == mode]
        xs = [int(r["dna_len"]) / 1e6 for r in sub]
        ys_rt = [float(r["mean_sec"]) for r in sub]
        ys_sp = [float(r["speedup_vs_seq"]) for r in sub]
        ax1.plot(xs, ys_rt, marker="o", linewidth=2, color=colors[mode], label=mode)
        if mode != "CPU Seq (1T)":
            ax2.plot(xs, ys_sp, marker="s", linewidth=2, color=colors[mode], label=mode)

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([l / 1e6 for l in lengths])
    ax1.set_xticklabels([f"{l // 1_000_000}M" for l in lengths])
    ax1.set_title("End-to-End Runtime vs Sequence Length")
    ax1.set_xlabel("DNA Sequence Length (bp)")
    ax1.set_ylabel("Runtime (s, log scale)")
    ax1.grid(True, alpha=0.3, which="both")
    ax1.legend(fontsize=8.5)

    ax2.set_xscale("log")
    ax2.set_xticks([l / 1e6 for l in lengths])
    ax2.set_xticklabels([f"{l // 1_000_000}M" for l in lengths])
    ax2.set_title("Speedup vs 1-Thread Sequential CPU")
    ax2.set_xlabel("DNA Sequence Length (bp)")
    ax2.set_ylabel("Speedup (×)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_modes_summary(rows: List[Dict[str, object]], out_path: Path) -> None:
    labels = [str(r["mode"]) for r in rows]
    sp_seq = [float(r["speedup_vs_seq"]) for r in rows]
    sp_omp = [float(r["speedup_vs_omp"]) for r in rows]
    m_pos = [float(r["m_pos_per_sec"]) for r in rows]
    colors = ["#e76f51", "#f4a261", "#457b9d", "#2a9d8f", "#6a4c93"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.suptitle(
        "Phase 5 Sweep 3: All Execution Modes Summary (50M bp Real Human Chr1 × 200 JASPAR 2024 PWMs)",
        fontsize=11.5, fontweight="bold",
    )

    x = np.arange(len(labels))
    b1 = ax1.bar(x, sp_seq, color=colors, width=0.58)
    ax1.set_title("Speedup vs 1-Thread Sequential CPU")
    ax1.set_ylabel("Speedup (×)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)
    for bar, s1, s2, r in zip(b1, sp_seq, sp_omp, rows):
        ax1.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{s1:.1f}× seq\n({s2:.1f}× omp)",
            ha="center", va="bottom", fontsize=8,
        )
    ax1.set_ylim(top=max(sp_seq) * 1.2)

    b2 = ax2.bar(x, m_pos, color=colors, width=0.58)
    ax2.set_title("End-to-End Throughput (M positions / sec)")
    ax2.set_ylabel("M positions / sec")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.3)
    for bar, mp, r in zip(b2, m_pos, rows):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            f"{mp:.1f} M/s\n({float(r['m_motif_pos_per_sec']) / 1000:.1f}B mp/s)",
            ha="center", va="bottom", fontsize=8,
        )
    ax2.set_ylim(top=max(m_pos) * 1.2)

    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 controlled benchmark suite.")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    raw_dir = REPO_ROOT / "data" / "raw"
    proc_dir = REPO_ROOT / "data" / "processed" / "phase5"
    res_dir = REPO_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    dna_paths, pwm_paths = prepare_datasets(raw_dir, proc_dir)

    # =========================================================================
    # SWEEP 1: Motif Batch Size (1, 10, 50, 200, 500) on 10M bp Real Human Chr1
    # =========================================================================
    print("\n=== SWEEP 1: Motif Batch Size (10M bp Chr1 x 1, 10, 50, 200, 500 JASPAR PWMs) ===")
    dna_10m = str(dna_paths[10_000_000])
    motif_rows: List[Dict[str, object]] = []
    phase_rows: List[Dict[str, object]] = []

    for m in [1, 10, 50, 200, 500]:
        pwm_p = str(pwm_paths[m])
        configs = [
            ("CPU Seq (1T)", [exe("scan_seq"), dna_10m, pwm_p]),
            ("CPU OMP (16T)", [exe("scan_omp"), dna_10m, pwm_p, "--threads", "16"]),
            ("GPU-only", [exe("scan_hybrid"), dna_10m, pwm_p, "--mode", "static", "--cpu-frac", "0.0"]),
            ("Static 10/90", [exe("scan_hybrid"), dna_10m, pwm_p, "--mode", "static", "--cpu-frac", "0.10"]),
            ("Adaptive (4MB)", [exe("scan_hybrid"), dna_10m, pwm_p, "--mode", "adaptive", "--chunk-size", str(4 * 1024 * 1024)]),
        ]
        seq_s = omp_s = 0.0
        for label, cmd in configs:
            r = measure(cmd, args.warmup, args.runs)
            if label == "CPU Seq (1T)":
                seq_s = r["mean_s"]
            elif label == "CPU OMP (16T)":
                omp_s = r["mean_s"]
            m_pos = 10.0 / r["mean_s"]
            m_mpos = (10.0 * m) / r["mean_s"]
            motif_rows.append({
                "dna_len": 10_000_000,
                "num_motifs": m,
                "mode": label,
                "hits": r["hits"],
                "mean_sec": f"{r['mean_s']:.6f}",
                "std_sec": f"{r['std_s']:.6f}",
                "speedup_vs_seq": f"{seq_s / r['mean_s']:.2f}",
                "speedup_vs_omp": f"{(omp_s / r['mean_s']) if omp_s > 0 else 1.0:.2f}",
                "m_pos_per_sec": f"{m_pos:.2f}",
                "m_motif_pos_per_sec": f"{m_mpos:.2f}",
            })
            print(f"  M={m:3d} | {label:16s} | {r['mean_s']:.4f} ± {r['std_s']:.4f} s | {seq_s / r['mean_s']:6.1f}x seq | {m_mpos:8.1f} M mp/s")

        # GPU v2 phase breakdown (H2D, Kernel, D2H)
        gp = measure([exe("scan_gpu"), dna_10m, pwm_p, "--version", "v2"], args.warmup, args.runs)
        phase_rows.append({
            "dna_len": 10_000_000,
            "num_motifs": m,
            "h2d_sec": f"{gp['h2d_s']:.6f}",
            "kern_sec": f"{gp['kern_s']:.6f}",
            "d2h_sec": f"{gp['d2h_s']:.6f}",
        })

    write_csv(res_dir / "phase5_motif_sweep.csv", motif_rows)
    write_csv(res_dir / "phase5_gpu_phase_breakdown.csv", phase_rows)
    plot_motif_sweep(motif_rows, phase_rows, res_dir / "phase5_motif_sweep.png")

    # =========================================================================
    # SWEEP 2: Sequence Length (1M, 10M, 50M, 100M bp) on Real Chr1 x 50 PWMs
    # =========================================================================
    print("\n=== SWEEP 2: Sequence Length (1M, 10M, 50M, 100M bp Chr1 x 50 JASPAR PWMs) ===")
    pwm_50 = str(pwm_paths[50])
    length_rows: List[Dict[str, object]] = []

    for sz in [1_000_000, 10_000_000, 50_000_000, 100_000_000]:
        dna_p = str(dna_paths[sz])
        configs = [
            ("CPU Seq (1T)", [exe("scan_seq"), dna_p, pwm_50]),
            ("CPU OMP (16T)", [exe("scan_omp"), dna_p, pwm_50, "--threads", "16"]),
            ("GPU-only", [exe("scan_hybrid"), dna_p, pwm_50, "--mode", "static", "--cpu-frac", "0.0"]),
            ("Static 10/90", [exe("scan_hybrid"), dna_p, pwm_50, "--mode", "static", "--cpu-frac", "0.10"]),
            ("Adaptive (8MB)", [exe("scan_hybrid"), dna_p, pwm_50, "--mode", "adaptive", "--chunk-size", str(8 * 1024 * 1024)]),
        ]
        seq_s = omp_s = 0.0
        for label, cmd in configs:
            r = measure(cmd, args.warmup, args.runs)
            if label == "CPU Seq (1T)":
                seq_s = r["mean_s"]
            elif label == "CPU OMP (16T)":
                omp_s = r["mean_s"]
            m_pos = (sz / 1e6) / r["mean_s"]
            m_mpos = (sz * 50 / 1e6) / r["mean_s"]
            length_rows.append({
                "dna_len": sz,
                "num_motifs": 50,
                "mode": label,
                "hits": r["hits"],
                "mean_sec": f"{r['mean_s']:.6f}",
                "std_sec": f"{r['std_s']:.6f}",
                "speedup_vs_seq": f"{seq_s / r['mean_s']:.2f}",
                "speedup_vs_omp": f"{(omp_s / r['mean_s']) if omp_s > 0 else 1.0:.2f}",
                "m_pos_per_sec": f"{m_pos:.2f}",
                "m_motif_pos_per_sec": f"{m_mpos:.2f}",
            })
            print(f"  L={sz // 1_000_000:3d}M | {label:16s} | {r['mean_s']:.4f} ± {r['std_s']:.4f} s | {seq_s / r['mean_s']:6.1f}x seq | {m_pos:6.1f} M pos/s")

    write_csv(res_dir / "phase5_length_sweep.csv", length_rows)
    plot_length_sweep(length_rows, res_dir / "phase5_length_sweep.png")

    # =========================================================================
    # SWEEP 3: All 5 Execution Modes Summary on 50M bp Real Human Chr1 x 200 PWMs
    # =========================================================================
    print("\n=== SWEEP 3: All 5 Execution Modes (50M bp Real Human Chr1 x 200 JASPAR PWMs) ===")
    dna_50m = str(dna_paths[50_000_000])
    pwm_200 = str(pwm_paths[200])
    mode_rows: List[Dict[str, object]] = []
    configs_s3 = [
        ("1T CPU (scan_seq)", [exe("scan_seq"), dna_50m, pwm_200]),
        ("16T CPU (scan_omp)", [exe("scan_omp"), dna_50m, pwm_200, "--threads", "16"]),
        ("GPU-only (RTX 4070)", [exe("scan_hybrid"), dna_50m, pwm_200, "--mode", "static", "--cpu-frac", "0.0"]),
        ("Static Hybrid (10/90)", [exe("scan_hybrid"), dna_50m, pwm_200, "--mode", "static", "--cpu-frac", "0.10"]),
        ("Adaptive Hybrid (8MB)", [exe("scan_hybrid"), dna_50m, pwm_200, "--mode", "adaptive", "--chunk-size", str(8 * 1024 * 1024)]),
    ]
    seq_s = omp_s = 0.0
    for label, cmd in configs_s3:
        r = measure(cmd, args.warmup, args.runs)
        if label.startswith("1T"):
            seq_s = r["mean_s"]
        elif label.startswith("16T"):
            omp_s = r["mean_s"]
        m_pos = 50.0 / r["mean_s"]
        m_mpos = (50.0 * 200) / r["mean_s"]
        mode_rows.append({
            "dna_len": 50_000_000,
            "num_motifs": 200,
            "mode": label,
            "hits": r["hits"],
            "mean_sec": f"{r['mean_s']:.6f}",
            "std_sec": f"{r['std_s']:.6f}",
            "speedup_vs_seq": f"{seq_s / r['mean_s']:.2f}",
            "speedup_vs_omp": f"{(omp_s / r['mean_s']) if omp_s > 0 else 1.0:.2f}",
            "m_pos_per_sec": f"{m_pos:.2f}",
            "m_motif_pos_per_sec": f"{m_mpos:.2f}",
        })
        print(f"  {label:22s} | {r['mean_s']:.4f} ± {r['std_s']:.4f} s | {seq_s / r['mean_s']:6.1f}x seq | {(omp_s / r['mean_s']) if omp_s > 0 else 1.0:5.1f}x omp | {m_pos:6.1f} M pos/s | {m_mpos:8.1f} M mp/s")

    write_csv(res_dir / "phase5_modes_summary.csv", mode_rows)
    plot_modes_summary(mode_rows, res_dir / "phase5_modes_summary.png")
    print("\nALL PHASE 5 BENCHMARKS AND PLOTS COMPLETE.")


if __name__ == "__main__":
    main()
