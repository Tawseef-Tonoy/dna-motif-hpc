#!/usr/bin/env python3
"""
End-to-end correctness tests for the Heterogeneous CPU+GPU scanner (scan_hybrid).

Verifies exact hit-set, canonical sorted order, and score agreement (tol=1e-5)
against scan_seq across:
  - Static CPU/GPU splits: 0%, 5%, 10%, 20%, 50%, 100%
  - Adaptive chunk sizes: 15, 16, 17, 256, 1024, 65536
  - Boundary-stress dataset (motifs and N bases placed directly on split/chunk boundaries)
  - Larger synthetic dataset (100K bp x 50 motifs)
  - Edge case dna_len < max_len
"""

import argparse
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import preprocess  # noqa: E402
import verify_hits  # noqa: E402


def default_exe(name: str) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return REPO_ROOT / "build" / f"{name}{suffix}"


def run_cmd(cmd: List[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def check_canonical_sorted(path: Path, label: str) -> None:
    strand_rank = {"+": 0, "-": 1}
    prev = None
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.startswith("position\t"):
            raise ValueError(f"Unexpected TSV header in {path}: {header!r}")
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            pos_s, mid_s, strand, _ = line.split("\t")
            key = (int(pos_s), int(mid_s), strand_rank[strand])
            if prev is not None and key <= prev:
                raise AssertionError(f"{label}: not strictly sorted at row {idx}: {prev} >= {key}")
            prev = key


def write_dna_bin(path: Path, dna: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(dna)))
        f.write(dna.astype(np.uint8).tobytes())


def build_boundary_dataset(out_dir: Path, dna_len: int = 4096, num_motifs: int = 16) -> Tuple[Path, Path]:
    rng = np.random.default_rng(123)
    dna = rng.integers(0, 4, size=dna_len, dtype=np.uint8)

    motifs = []
    consensuses = []
    for i in range(num_motifs):
        length = 16 if i == 0 else int(rng.integers(8, 17))
        pfm = rng.integers(1, 10, size=(4, length)).astype(np.float64)
        consensus = rng.integers(0, 4, size=length).astype(np.uint8)
        for col in range(length):
            pfm[consensus[col], col] += 80
        motifs.append((f"HYB_M{i:02d}", pfm))
        consensuses.append(consensus)

    # Plant hits directly spanning static splits (5%, 10%, 20%, 50%) and adaptive chunk edges
    boundary_positions = [10, 14, 15, 16, 200, 204, 405, 409, 815, 819, 1020, 2040, 2047, 2048]
    for idx, pos in enumerate(boundary_positions):
        cons = consensuses[idx % len(consensuses)]
        L = len(cons)
        if pos + L <= dna_len:
            if idx % 2 == 0:
                dna[pos : pos + L] = cons
            else:
                dna[pos : pos + L] = (3 - cons[::-1]).astype(np.uint8)

    for n_pos in [0, 15, 16, 205, 410, 819, 2047, 2048, dna_len - 1]:
        if 0 <= n_pos < dna_len:
            dna[n_pos] = 4

    dna_path = out_dir / "boundary_dna.bin"
    pwm_path = out_dir / "boundary_pwms.bin"
    write_dna_bin(dna_path, dna)
    preprocess.write_pwms_bin(motifs, pwm_path, threshold_frac=0.80)
    return dna_path, pwm_path


def verify_run(
    label: str,
    scan_hybrid: Path,
    dna_path: Path,
    pwm_path: Path,
    seq_hits: dict,
    out_tsv: Path,
    extra_args: List[str],
    tol: float,
) -> None:
    run_cmd([str(scan_hybrid), str(dna_path), str(pwm_path), "--out", str(out_tsv)] + extra_args)
    check_canonical_sorted(out_tsv, label)
    cand = verify_hits.load_hits_tsv(out_tsv)
    if not verify_hits.compare_hit_maps(seq_hits, cand, tol=tol):
        raise AssertionError(f"{label} failed verification against scan_seq")
    print(f"[PASS] {label} | hits={len(cand)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify scan_hybrid static & adaptive correctness.")
    parser.add_argument("--scan-seq", type=Path, default=default_exe("scan_seq"))
    parser.add_argument("--scan-hybrid", type=Path, default=default_exe("scan_hybrid"))
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dna_motif_hybrid_test_") as tmp:
        work_dir = Path(tmp)

        # Case 1: Boundary stress test
        bnd_dna, bnd_pwms = build_boundary_dataset(work_dir)
        seq_tsv = work_dir / "bnd_seq.tsv"
        run_cmd([str(args.scan_seq), str(bnd_dna), str(bnd_pwms), "--out", str(seq_tsv)])
        seq_hits = verify_hits.load_hits_tsv(seq_tsv)

        for frac in (0.0, 0.05, 0.10, 0.20, 0.50, 1.0):
            verify_run(
                f"boundary/static/{int(frac * 100)}%", args.scan_hybrid, bnd_dna, bnd_pwms,
                seq_hits, work_dir / f"bnd_static_{int(frac * 100)}.tsv",
                ["--mode", "static", "--cpu-frac", str(frac)], args.tol,
            )

        for chunk in (15, 16, 17, 256, 1024):
            verify_run(
                f"boundary/adaptive/c={chunk}", args.scan_hybrid, bnd_dna, bnd_pwms,
                seq_hits, work_dir / f"bnd_adapt_{chunk}.tsv",
                ["--mode", "adaptive", "--chunk-size", str(chunk)], args.tol,
            )

        # Case 2: 100K bp x 50 motifs
        syn_dir = work_dir / "syn100k"
        preprocess.generate_synthetic(syn_dir, dna_len=100_000, num_motifs=50, seed=42)
        syn_seq_tsv = work_dir / "syn_seq.tsv"
        run_cmd([str(args.scan_seq), str(syn_dir / "dna.bin"), str(syn_dir / "pwms.bin"), "--out", str(syn_seq_tsv)])
        syn_seq_hits = verify_hits.load_hits_tsv(syn_seq_tsv)

        for frac in (0.05, 0.10, 0.50):
            verify_run(
                f"syn100k/static/{int(frac * 100)}%", args.scan_hybrid,
                syn_dir / "dna.bin", syn_dir / "pwms.bin",
                syn_seq_hits, work_dir / f"syn_static_{int(frac * 100)}.tsv",
                ["--mode", "static", "--cpu-frac", str(frac)], args.tol,
            )
        for chunk in (4096, 16384, 65536):
            verify_run(
                f"syn100k/adaptive/c={chunk}", args.scan_hybrid,
                syn_dir / "dna.bin", syn_dir / "pwms.bin",
                syn_seq_hits, work_dir / f"syn_adapt_{chunk}.tsv",
                ["--mode", "adaptive", "--chunk-size", str(chunk)], args.tol,
            )

        # Case 3: Edge case dna_len < max_len
        short_dna = work_dir / "short_dna.bin"
        write_dna_bin(short_dna, np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1], dtype=np.uint8))
        short_seq_tsv = work_dir / "short_seq.tsv"
        run_cmd([str(args.scan_seq), str(short_dna), str(bnd_pwms), "--out", str(short_seq_tsv)])
        short_seq_hits = verify_hits.load_hits_tsv(short_seq_tsv)

        verify_run(
            "short_dna/static/50%", args.scan_hybrid, short_dna, bnd_pwms,
            short_seq_hits, work_dir / "short_static.tsv",
            ["--mode", "static", "--cpu-frac", "0.5"], args.tol,
        )
        verify_run(
            "short_dna/adaptive/c=16", args.scan_hybrid, short_dna, bnd_pwms,
            short_seq_hits, work_dir / "short_adapt.tsv",
            ["--mode", "adaptive", "--chunk-size", "16"], args.tol,
        )

    print("ALL HYBRID CPU+GPU CORRECTNESS TESTS PASSED.")


if __name__ == "__main__":
    main()
