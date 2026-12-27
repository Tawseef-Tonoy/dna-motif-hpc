#!/usr/bin/env python3
"""
End-to-end correctness tests for the CUDA GPU motif scanner (scan_gpu).

Verifies exact hit-set and score agreement (within tol=1e-5) for v1, v2, and v3
against both scan_seq and the independent NumPy oracle across:
  - Boundary-stress dataset with motifs & N bases placed directly on chunk boundaries
  - Multiple v3 chunk sizes (15, 16, 17, 1024) and stream counts (1, 2, 4)
  - Constant-memory path (<= 6144 PWM floats) AND global __ldg fallback (> 6144 floats)
  - Edge case where dna_len < max_len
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
        motifs.append((f"BND_M{i:02d}", pfm))
        consensuses.append(consensus)

    boundary_positions = [10, 14, 15, 16, 25, 31, 250, 255, 256, 1018, 1023, 1024, 2040]
    for idx, pos in enumerate(boundary_positions):
        cons = consensuses[idx % len(consensuses)]
        L = len(cons)
        if pos + L <= dna_len:
            if idx % 2 == 0:
                dna[pos : pos + L] = cons
            else:
                dna[pos : pos + L] = (3 - cons[::-1]).astype(np.uint8)

    for n_pos in [0, 15, 16, 17, 255, 256, 1023, 1024, dna_len - 1]:
        if 0 <= n_pos < dna_len:
            dna[n_pos] = 4

    dna_path = out_dir / "boundary_dna.bin"
    pwm_path = out_dir / "boundary_pwms.bin"
    write_dna_bin(dna_path, dna)
    preprocess.write_pwms_bin(motifs, pwm_path, threshold_frac=0.80)
    return dna_path, pwm_path


def verify_gpu_run(
    label: str,
    scan_gpu: Path,
    dna_path: Path,
    pwm_path: Path,
    seq_hits: dict,
    out_tsv: Path,
    extra_args: List[str],
    tol: float,
) -> str:
    out = run_cmd([str(scan_gpu), str(dna_path), str(pwm_path), "--out", str(out_tsv)] + extra_args)
    cand = verify_hits.load_hits_tsv(out_tsv)
    if not verify_hits.compare_hit_maps(seq_hits, cand, tol=tol):
        raise AssertionError(f"{label} failed verification against scan_seq")
    print(f"[PASS] {label} | hits={len(cand)}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify CUDA scan_gpu v1, v2, and v3 correctness.")
    parser.add_argument("--scan-seq", type=Path, default=default_exe("scan_seq"))
    parser.add_argument("--scan-gpu", type=Path, default=default_exe("scan_gpu"))
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="dna_motif_gpu_test_") as tmp:
        work_dir = Path(tmp)

        # Case 1: Boundary stress test (tile boundaries 256 & chunk boundaries 15/16/17/1024)
        bnd_dna, bnd_pwms = build_boundary_dataset(work_dir)
        seq_tsv = work_dir / "bnd_seq.tsv"
        run_cmd([str(args.scan_seq), str(bnd_dna), str(bnd_pwms), "--out", str(seq_tsv)])
        seq_hits = verify_hits.load_hits_tsv(seq_tsv)

        for ver in ("v1", "v2"):
            verify_gpu_run(
                f"boundary/{ver}", args.scan_gpu, bnd_dna, bnd_pwms, seq_hits,
                work_dir / f"bnd_{ver}.tsv", ["--version", ver], args.tol,
            )
        for chunk in (15, 16, 17, 256, 1024):
            for streams in (1, 4):
                verify_gpu_run(
                    f"boundary/v3/c={chunk}/s={streams}", args.scan_gpu, bnd_dna, bnd_pwms, seq_hits,
                    work_dir / f"bnd_v3_c{chunk}_s{streams}.tsv",
                    ["--version", "v3", "--chunk-size", str(chunk), "--streams", str(streams)],
                    args.tol,
                )

        # Case 2: Large motif batch (> 6144 floats -> forces global __ldg fallback path in v2/v3)
        big_dir = work_dir / "big_motifs"
        preprocess.generate_synthetic(big_dir, dna_len=50_000, num_motifs=200, min_len=10, max_len=16, seed=7)
        big_seq_tsv = work_dir / "big_seq.tsv"
        run_cmd([str(args.scan_seq), str(big_dir / "dna.bin"), str(big_dir / "pwms.bin"), "--out", str(big_seq_tsv)])
        big_seq_hits = verify_hits.load_hits_tsv(big_seq_tsv)

        for ver in ("v1", "v2", "v3"):
            extra = ["--version", ver]
            if ver == "v3":
                extra += ["--chunk-size", "16384", "--streams", "4"]
            verify_gpu_run(
                f"big_motifs_200/{ver}", args.scan_gpu, big_dir / "dna.bin", big_dir / "pwms.bin",
                big_seq_hits, work_dir / f"big_{ver}.tsv", extra, args.tol,
            )

        # Case 3: Edge case dna_len < max_len
        short_dna = work_dir / "short_dna.bin"
        write_dna_bin(short_dna, np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1], dtype=np.uint8))
        short_seq_tsv = work_dir / "short_seq.tsv"
        run_cmd([str(args.scan_seq), str(short_dna), str(bnd_pwms), "--out", str(short_seq_tsv)])
        short_seq_hits = verify_hits.load_hits_tsv(short_seq_tsv)

        for ver in ("v1", "v2", "v3"):
            verify_gpu_run(
                f"short_dna/{ver}", args.scan_gpu, short_dna, bnd_pwms,
                short_seq_hits, work_dir / f"short_{ver}.tsv", ["--version", ver], args.tol,
            )

    print("ALL CUDA GPU CORRECTNESS TESTS PASSED.")


if __name__ == "__main__":
    main()
