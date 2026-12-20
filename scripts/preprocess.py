#!/usr/bin/env python3
"""
Preprocess Ensembl FASTA DNA sequences and JASPAR PFM motif files into
fast-to-load binary formats for C++/CUDA scanners.

Binary Formats:
1) dna.bin:
   - uint64 length
   - uint8[length] where A=0, C=1, G=2, T=3, N=4

2) pwms.bin:
   - uint32 num_motifs
   - uint32 max_len
   For each motif:
   - uint32 length
   - float32 threshold (default: fraction of max possible score)
   - char[32] name (UTF-8, null-padded)
   - float32[length * 4] forward log-odds PWM (row-major: pos * 4 + base)
   - float32[length * 4] reverse-complement log-odds PWM
"""

import argparse
import gzip
import os
import re
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np

# Lookup table mapping ASCII bytes -> 0..4 (A=0, C=1, G=2, T=3, everything else=4)
ASCII_TO_BASE = np.full(256, 4, dtype=np.uint8)
for ch, code in [("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3)]:
    ASCII_TO_BASE[ord(ch)] = code


def encode_fasta(fasta_path: Path, out_path: Path, max_bases: int = 0) -> int:
    """Read a FASTA (.fa or .fa.gz) file, strip headers/newlines, and write dna.bin."""
    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    chunks: List[np.ndarray] = []
    total = 0

    with opener(fasta_path, "rb") as f:
        for line in f:
            if not line or line.startswith(b">"):
                continue
            line = line.strip()
            if not line:
                continue
            arr = ASCII_TO_BASE[np.frombuffer(line, dtype=np.uint8)]
            if max_bases > 0 and total + len(arr) > max_bases:
                arr = arr[: max_bases - total]
                chunks.append(arr)
                total += len(arr)
                break
            chunks.append(arr)
            total += len(arr)

    dna = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint8)
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(dna)))
        out.write(dna.tobytes())
    return len(dna)


def pfm_to_log_odds_pwm(
    pfm: np.ndarray, pseudocount: float = 0.8, bg: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25)
) -> np.ndarray:
    """
    Convert a Position Frequency Matrix of shape (4, L) [rows: A, C, G, T]
    into a log2-odds Position Weight Matrix of shape (L, 4).
    """
    # pfm shape: (4, L) -> transpose to (L, 4)
    counts = pfm.T.astype(np.float64)
    bg_arr = np.array(bg, dtype=np.float64)
    col_sums = counts.sum(axis=1, keepdims=True)
    probs = (counts + pseudocount * bg_arr) / (col_sums + pseudocount)
    log_odds = np.log2(probs / bg_arr)
    return log_odds.astype(np.float32)


def reverse_complement_pwm(pwm: np.ndarray) -> np.ndarray:
    """
    Given forward PWM of shape (L, 4) with columns [A, C, G, T],
    return reverse-complement PWM of shape (L, 4):
      - reverse positions (rows)
      - swap A<->T (col 0<->3) and C<->G (col 1<->2)
    """
    return np.ascontiguousarray(pwm[::-1, [3, 2, 1, 0]], dtype=np.float32)


def parse_jaspar_file(jaspar_path: Path, max_motifs: int = 0) -> List[Tuple[str, np.ndarray]]:
    """Parse a JASPAR-format PFM file into [(name, pfm_4xL), ...]."""
    motifs: List[Tuple[str, np.ndarray]] = []
    current_name = None
    rows = {}

    def flush():
        nonlocal current_name, rows
        if current_name is not None and len(rows) == 4:
            pfm = np.vstack([rows["A"], rows["C"], rows["G"], rows["T"]])
            motifs.append((current_name, pfm))
        current_name = None
        rows = {}

    with open(jaspar_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                if max_motifs > 0 and len(motifs) >= max_motifs:
                    break
                parts = line[1:].strip().split()
                current_name = parts[0] if parts else f"MOTIF_{len(motifs)}"
            else:
                m = re.match(r"^([ACGT])\s*\[\s*(.*?)\s*\]$", line)
                if m:
                    base = m.group(1)
                    vals = [float(x) for x in m.group(2).split()]
                    rows[base] = np.array(vals, dtype=np.float64)
        flush()

    return motifs[:max_motifs] if max_motifs > 0 else motifs


def write_pwms_bin(
    motifs: List[Tuple[str, np.ndarray]], out_path: Path, threshold_frac: float = 0.8
) -> Tuple[int, int]:
    """Convert PFMs to forward + revcomp log-odds PWMs and write pwms.bin."""
    num_motifs = len(motifs)
    max_len = max((pfm.shape[1] for _, pfm in motifs), default=0)

    with open(out_path, "wb") as out:
        out.write(struct.pack("<II", num_motifs, max_len))
        for name, pfm in motifs:
            fwd = pfm_to_log_odds_pwm(pfm)
            rev = reverse_complement_pwm(fwd)
            length = fwd.shape[0]

            # Default threshold: fraction of the theoretical max/min score range
            max_score = float(fwd.max(axis=1).sum())
            min_score = float(fwd.min(axis=1).sum())
            threshold = min_score + threshold_frac * (max_score - min_score)

            name_bytes = name.encode("utf-8")[:31].ljust(32, b"\x00")
            out.write(struct.pack("<If", length, threshold))
            out.write(name_bytes)
            out.write(fwd.tobytes())
            out.write(rev.tobytes())

    return num_motifs, max_len


def generate_synthetic(
    out_dir: Path, dna_len: int, num_motifs: int, min_len: int = 8, max_len: int = 16, seed: int = 42
) -> None:
    """Generate a reproducible synthetic DNA sequence (with ~1% N bases) and JASPAR-like PFMs."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # DNA with A/C/G/T (99%) and N (1%)
    dna = rng.choice(np.array([0, 1, 2, 3, 4], dtype=np.uint8), size=dna_len, p=[0.2475, 0.2475, 0.2475, 0.2475, 0.01])

    motifs: List[Tuple[str, np.ndarray]] = []
    for i in range(num_motifs):
        L = int(rng.integers(min_len, max_len + 1))
        # Create a realistic PFM with a dominant consensus base per column
        pfm = rng.integers(1, 15, size=(4, L)).astype(np.float64)
        consensus = rng.integers(0, 4, size=L)
        for pos in range(L):
            pfm[consensus[pos], pos] += rng.integers(40, 120)
        motifs.append((f"SYN_M{i:04d}", pfm))

        # Plant a few exact consensus occurrences into DNA so hits are guaranteed
        if dna_len > L + 10:
            for _ in range(3):
                pos = int(rng.integers(0, dna_len - L))
                dna[pos : pos + L] = consensus.astype(np.uint8)

    dna_path = out_dir / "dna.bin"
    with open(dna_path, "wb") as f:
        f.write(struct.pack("<Q", len(dna)))
        f.write(dna.tobytes())

    pwm_path = out_dir / "pwms.bin"
    n_m, m_len = write_pwms_bin(motifs, pwm_path, threshold_frac=0.85)
    print(f"[synthetic] Wrote {dna_path} ({len(dna):,} bp) and {pwm_path} ({n_m} motifs, max_len={m_len})")


def main():
    parser = argparse.ArgumentParser(description="Preprocess DNA FASTA and JASPAR PFMs into binary format.")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic test DNA and PWMs")
    parser.add_argument("--dna-len", type=int, default=100_000, help="Synthetic DNA length (default: 100,000)")
    parser.add_argument("--num-motifs", type=int, default=20, help="Synthetic motif count (default: 20)")
    parser.add_argument("--fasta", type=Path, help="Input Ensembl FASTA file (.fa or .fa.gz)")
    parser.add_argument("--jaspar", type=Path, help="Input JASPAR PFM file (.jaspar)")
    parser.add_argument("--max-bases", type=int, default=0, help="Optional cap on bases read from FASTA (0 = all)")
    parser.add_argument("--max-motifs", type=int, default=0, help="Optional cap on motifs read from JASPAR (0 = all)")
    parser.add_argument("--threshold-frac", type=float, default=0.85, help="Score threshold fraction (0..1)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="Output directory")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        generate_synthetic(args.out_dir, args.dna_len, args.num_motifs)
        return

    if args.fasta:
        n_bp = encode_fasta(args.fasta, args.out_dir / "dna.bin", max_bases=args.max_bases)
        print(f"[fasta] Wrote {args.out_dir / 'dna.bin'} ({n_bp:,} bp)")

    if args.jaspar:
        motifs = parse_jaspar_file(args.jaspar, max_motifs=args.max_motifs)
        n_m, m_len = write_pwms_bin(motifs, args.out_dir / "pwms.bin", threshold_frac=args.threshold_frac)
        print(f"[jaspar] Wrote {args.out_dir / 'pwms.bin'} ({n_m} motifs, max_len={m_len})")

    if not args.fasta and not args.jaspar:
        parser.error("Provide --synthetic, or at least one of --fasta / --jaspar.")


if __name__ == "__main__":
    main()
