#!/usr/bin/env python3
"""
Verify scanner hit outputs against either:
  1) An independent NumPy ground-truth oracle (for small/medium test sequences), OR
  2) A reference TSV produced by scan_seq (for large chromosome-scale verification).
"""

import argparse
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def load_dna_bin(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return np.frombuffer(f.read(length), dtype=np.uint8)


def load_pwms_bin(path: Path):
    motifs = []
    with open(path, "rb") as f:
        num_motifs, max_len = struct.unpack("<II", f.read(8))
        for m in range(num_motifs):
            length, threshold = struct.unpack("<If", f.read(8))
            name = f.read(32).split(b"\x00", 1)[0].decode("utf-8")
            fwd = np.frombuffer(f.read(length * 4 * 4), dtype=np.float32).reshape(length, 4)
            rev = np.frombuffer(f.read(length * 4 * 4), dtype=np.float32).reshape(length, 4)
            motifs.append((m, name, length, threshold, fwd, rev))
    return motifs, max_len


def load_hits_tsv(path: Path) -> Dict[Tuple[int, int, str], float]:
    hits: Dict[Tuple[int, int, str], float] = {}
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.startswith("position\t"):
            raise ValueError(f"Unexpected TSV header in {path}: {header!r}")
        for line in f:
            line = line.strip()
            if not line:
                continue
            pos_s, mid_s, strand, score_s = line.split("\t")
            key = (int(pos_s), int(mid_s), strand)
            if key in hits:
                raise ValueError(f"Duplicate hit detected in {path}: {key}")
            hits[key] = float(score_s)
    return hits


def numpy_oracle(dna: np.ndarray, motifs) -> Dict[Tuple[int, int, str], float]:
    """Independent vectorized NumPy ground-truth PWM scanner."""
    hits: Dict[Tuple[int, int, str], float] = {}
    n = len(dna)
    for m_id, _name, length, threshold, fwd, rev in motifs:
        if length == 0 or n < length:
            continue
        limit = n - length + 1
        # Build sliding windows of shape (limit, length)
        windows = np.lib.stride_tricks.sliding_window_view(dna, length)
        valid_mask = np.all(windows < 4, axis=1)
        valid_positions = np.nonzero(valid_mask)[0]
        if len(valid_positions) == 0:
            continue

        valid_win = windows[valid_positions]  # (K, L)
        col_idx = np.arange(length)[None, :]

        fwd_scores = fwd[col_idx, valid_win].sum(axis=1, dtype=np.float64)
        rev_scores = rev[col_idx, valid_win].sum(axis=1, dtype=np.float64)

        for idx in np.nonzero(fwd_scores >= threshold)[0]:
            hits[(int(valid_positions[idx]), m_id, "+")] = float(fwd_scores[idx])
        for idx in np.nonzero(rev_scores >= threshold)[0]:
            hits[(int(valid_positions[idx]), m_id, "-")] = float(rev_scores[idx])

    return hits


def compare_hit_maps(
    ref: Dict[Tuple[int, int, str], float],
    cand: Dict[Tuple[int, int, str], float],
    tol: float = 1e-4,
) -> bool:
    ref_keys = set(ref.keys())
    cand_keys = set(cand.keys())
    missing = ref_keys - cand_keys
    extra = cand_keys - ref_keys

    if missing or extra:
        print(f"FAIL: Hit set mismatch! ref={len(ref)}, cand={len(cand)}, missing={len(missing)}, extra={len(extra)}")
        if missing:
            print("  Sample missing:", sorted(missing)[:5])
        if extra:
            print("  Sample extra:  ", sorted(extra)[:5])
        return False

    max_err = 0.0
    worst_key = None
    for k, r_score in ref.items():
        err = abs(r_score - cand[k])
        if err > max_err:
            max_err = err
            worst_key = k

    if max_err > tol:
        print(f"FAIL: Score mismatch! max_err={max_err:.6e} > tol={tol:.1e} at {worst_key}")
        return False

    print(f"PASS: Exact match on {len(ref):,} hits (max float score diff = {max_err:.2e})")
    return True


def main():
    parser = argparse.ArgumentParser(description="Verify motif scanner hits against oracle or reference TSV.")
    parser.add_argument("args", nargs="+", help="<dna.bin> <pwms.bin> <hits.tsv> OR --compare-tsv <ref.tsv> <cand.tsv>")
    parser.add_argument("--compare-tsv", action="store_true", help="Compare two TSV files directly")
    parser.add_argument("--tol", type=float, default=1e-4, help="Floating-point score tolerance (default: 1e-4)")
    parsed = parser.parse_args()

    if parsed.compare_tsv:
        if len(parsed.args) != 2:
            parser.error("--compare-tsv expects <ref.tsv> <cand.tsv>")
        ref = load_hits_tsv(Path(parsed.args[0]))
        cand = load_hits_tsv(Path(parsed.args[1]))
        ok = compare_hit_maps(ref, cand, tol=parsed.tol)
    else:
        if len(parsed.args) != 3:
            parser.error("Expected <dna.bin> <pwms.bin> <hits.tsv>")
        dna = load_dna_bin(Path(parsed.args[0]))
        motifs, _ = load_pwms_bin(Path(parsed.args[1]))
        ref = numpy_oracle(dna, motifs)
        cand = load_hits_tsv(Path(parsed.args[2]))
        ok = compare_hit_maps(ref, cand, tol=parsed.tol)

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
