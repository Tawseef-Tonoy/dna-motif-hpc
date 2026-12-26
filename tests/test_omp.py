#!/usr/bin/env python3
"""
End-to-end correctness tests for the OpenMP CPU motif scanner (scan_omp).

Verifies exact hit-set and score agreement (within tol=1e-5) against both
scan_seq and the independent NumPy oracle across:
  - Thread counts: 1, 2, 4, 8, 12
  - Boundary-stress chunk sizes: 1, 7, 15, 16, 17, 1024, 32768
  - Motifs and 'N' bases placed directly across chunk boundaries
  - Edge case where dna_len < max_len
"""

import argparse
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import preprocess  # noqa: E402
import verify_hits  # noqa: E402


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


def run_scanner(cmd: List[str]) -> None:
    proc = subprocess.run(cmd, env=runtime_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


def load_hits_ordered(path: Path) -> List[Tuple[int, int, str, float]]:
    rows: List[Tuple[int, int, str, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.startswith("position\t"):
            raise ValueError(f"Unexpected TSV header in {path}: {header!r}")
        for line in f:
            line = line.strip()
            if not line:
                continue
            pos_s, mid_s, strand, score_s = line.split("\t")
            rows.append((int(pos_s), int(mid_s), strand, float(score_s)))
    return rows


def check_sorted(rows: List[Tuple[int, int, str, float]], label: str) -> None:
    strand_rank = {"+": 0, "-": 1}
    keys = [(p, m, strand_rank[s]) for p, m, s, _ in rows]
    for i in range(1, len(keys)):
        if keys[i] <= keys[i - 1]:
            raise AssertionError(
                f"{label}: TSV is not strictly sorted in canonical order at row {i}: "
                f"{keys[i - 1]} >= {keys[i]}"
            )


def write_dna_bin(path: Path, dna: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(dna)))
        f.write(dna.astype(np.uint8).tobytes())


def build_boundary_dataset(out_dir: Path, dna_len: int = 4096, num_motifs: int = 16) -> Tuple[Path, Path]:
    """Create DNA with motifs and N bases placed directly on chunk boundaries."""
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
        motifs.append((f"BND_M{i:02d}", pfm))
        consensuses.append(consensus)

    # Plant exact forward and reverse-complement hits spanning chunk boundaries
    boundary_positions = [10, 14, 15, 16, 25, 31, 1018, 1023, 1024, 2040]
    for idx, pos in enumerate(boundary_positions):
        cons = consensuses[idx % len(consensuses)]
        L = len(cons)
        if pos + L <= dna_len:
            if idx % 2 == 0:
                dna[pos : pos + L] = cons
            else:
                dna[pos : pos + L] = (3 - cons[::-1]).astype(np.uint8)

    # Place 'N' bases directly on/adjacent to chunk boundaries
    for n_pos in [0, 15, 16, 17, 1023, 1024, 2047, 2048, dna_len - 1]:
        if 0 <= n_pos < dna_len:
            dna[n_pos] = 4

    dna_path = out_dir / "boundary_dna.bin"
    pwm_path = out_dir / "boundary_pwms.bin"
    write_dna_bin(dna_path, dna)
    preprocess.write_pwms_bin(motifs, pwm_path, threshold_frac=0.80)
    return dna_path, pwm_path


def verify_case(
    name: str,
    scan_seq: Path,
    scan_omp: Path,
    dna_path: Path,
    pwm_path: Path,
    work_dir: Path,
    thread_counts: List[int],
    chunk_sizes: List[int],
    tol: float,
) -> None:
    dna = verify_hits.load_dna_bin(dna_path)
    motifs, _ = verify_hits.load_pwms_bin(pwm_path)
    oracle_hits = verify_hits.numpy_oracle(dna, motifs)

    seq_tsv = work_dir / f"{name}_seq.tsv"
    run_scanner([str(scan_seq), str(dna_path), str(pwm_path), "--out", str(seq_tsv)])
    seq_rows = load_hits_ordered(seq_tsv)
    check_sorted(seq_rows, f"{name}/scan_seq")
    seq_hits = verify_hits.load_hits_tsv(seq_tsv)
    if not verify_hits.compare_hit_maps(oracle_hits, seq_hits, tol=tol):
        raise AssertionError(f"{name}: scan_seq failed against NumPy oracle")

    for threads in thread_counts:
        for chunk_size in chunk_sizes:
            omp_tsv = work_dir / f"{name}_t{threads}_c{chunk_size}.tsv"
            run_scanner(
                [
                    str(scan_omp),
                    str(dna_path),
                    str(pwm_path),
                    "--threads",
                    str(threads),
                    "--chunk-size",
                    str(chunk_size),
                    "--out",
                    str(omp_tsv),
                ]
            )
            omp_rows = load_hits_ordered(omp_tsv)
            check_sorted(omp_rows, f"{name}/t={threads}/c={chunk_size}")
            omp_hits = verify_hits.load_hits_tsv(omp_tsv)
            if not verify_hits.compare_hit_maps(seq_hits, omp_hits, tol=tol):
                raise AssertionError(
                    f"{name}: scan_omp (threads={threads}, chunk_size={chunk_size}) failed vs scan_seq"
                )
            if not verify_hits.compare_hit_maps(oracle_hits, omp_hits, tol=tol):
                raise AssertionError(
                    f"{name}: scan_omp (threads={threads}, chunk_size={chunk_size}) failed vs oracle"
                )
            print(f"[PASS] {name} | threads={threads:2d} | chunk_size={chunk_size:5d} | hits={len(omp_hits)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify scan_omp correctness across threads and chunk boundaries.")
    parser.add_argument("--scan-seq", type=Path, default=default_exe("scan_seq"))
    parser.add_argument("--scan-omp", type=Path, default=default_exe("scan_omp"))
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    if not args.scan_seq.is_file():
        raise FileNotFoundError(f"scan_seq binary not found: {args.scan_seq}")
    if not args.scan_omp.is_file():
        raise FileNotFoundError(f"scan_omp binary not found: {args.scan_omp}")

    thread_counts = [1, 2, 4, 8, 12]
    chunk_sizes = [1, 7, 15, 16, 17, 1024, 32768]

    with tempfile.TemporaryDirectory(prefix="dna_motif_omp_test_") as tmp:
        work_dir = Path(tmp)

        # Case 1: Boundary stress test with N bases and motifs on chunk boundaries
        bnd_dna, bnd_pwms = build_boundary_dataset(work_dir)
        verify_case(
            "boundary_stress",
            args.scan_seq,
            args.scan_omp,
            bnd_dna,
            bnd_pwms,
            work_dir,
            thread_counts,
            chunk_sizes,
            args.tol,
        )

        # Case 2: Larger synthetic dataset (100 KB, 50 motifs)
        syn_dir = work_dir / "syn100k"
        preprocess.generate_synthetic(syn_dir, dna_len=100_000, num_motifs=50, seed=42)
        verify_case(
            "synthetic_100k",
            args.scan_seq,
            args.scan_omp,
            syn_dir / "dna.bin",
            syn_dir / "pwms.bin",
            work_dir,
            thread_counts,
            [15, 16, 17, 1024, 32768],
            args.tol,
        )

        # Case 3: Edge case where dna_len < max_len (10 bp < 16 bp)
        short_dna = work_dir / "short_dna.bin"
        write_dna_bin(short_dna, np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1], dtype=np.uint8))
        verify_case(
            "short_dna_lt_maxlen",
            args.scan_seq,
            args.scan_omp,
            short_dna,
            bnd_pwms,
            work_dir,
            [1, 4, 12],
            [1, 7, 16, 32768],
            args.tol,
        )

    print("ALL OPENMP CORRECTNESS TESTS PASSED.")


if __name__ == "__main__":
    main()
