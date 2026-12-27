#!/usr/bin/env python3
"""
Download established real bioinformatics datasets for DNA motif scanning:
  1) Ensembl GRCh38 Human Chromosome 22 FASTA (~50.8M bp, ~11 MB compressed)
  2) JASPAR 2024 CORE Vertebrates non-redundant PFMs (JASPAR format)
"""

import argparse
import urllib.request
from pathlib import Path

ENSEMBL_CHR22_URL = (
    "https://ftp.ensembl.org/pub/current_fasta/homo_sapiens/dna/"
    "Homo_sapiens.GRCh38.dna.chromosome.22.fa.gz"
)
ENSEMBL_CHR1_URL = (
    "https://ftp.ensembl.org/pub/current_fasta/homo_sapiens/dna/"
    "Homo_sapiens.GRCh38.dna.chromosome.1.fa.gz"
)
JASPAR_2024_URL = (
    "https://jaspar.elixir.no/download/data/2024/CORE/"
    "JASPAR2024_CORE_vertebrates_non-redundant_pfms_jaspar.txt"
)


def download_file(url: str, dest: Path, force: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        print(f"[skip] Already exists: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        return
    print(f"[download] {url}\n        -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "dna-motif-hpc/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        total = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    print(f"[done] Saved {dest.name} ({total / 1e6:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Ensembl Chr22 FASTA and JASPAR 2024 PFMs.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--chr1", action="store_true", help="Also download Human Chromosome 1 (~249M bp, ~70 MB)")
    parser.add_argument("--force", action="store_true", help="Re-download even if files already exist")
    args = parser.parse_args()

    download_file(ENSEMBL_CHR22_URL, args.out_dir / "Homo_sapiens.GRCh38.dna.chromosome.22.fa.gz", args.force)
    if args.chr1:
        download_file(ENSEMBL_CHR1_URL, args.out_dir / "Homo_sapiens.GRCh38.dna.chromosome.1.fa.gz", args.force)
    download_file(JASPAR_2024_URL, args.out_dir / "JASPAR2024_CORE_vertebrates_nr.jaspar", args.force)


if __name__ == "__main__":
    main()
