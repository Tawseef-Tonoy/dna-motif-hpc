# High-Throughput DNA Motif Scanning (CPU + GPU)

HPC course project comparing sequential CPU, multithreaded CPU (OpenMP), NVIDIA GPU (CUDA), static CPU+GPU, and adaptive CPU+GPU DNA motif scanning using Position-Weight Matrices (PWMs).

## Project Structure

```text
data/            # Raw FASTA/JASPAR files and preprocessed .bin files
scripts/         # Python preprocessing, synthetic data generator, and plotting
src/
  common/        # Shared binary loaders, PWM/DNA structs, Hit struct, timer
  cpu/           # Sequential reference & OpenMP multithreaded scanners
  gpu/           # CUDA GPU scanners (baseline, shared/constant mem, streams)
  hybrid/        # Static CPU+GPU split & adaptive workload scheduler
tests/           # Correctness verification against independent Python/Biopython oracle
benchmarks/      # Automated sweep scripts
results/         # CSV outputs and plots
```

## Quick Start

```bash
# 1. Build (auto-detects OpenMP and optional CUDA)
cmake -B build
cmake --build build -j

# 2. Generate a small test dataset (or preprocess real Ensembl + JASPAR files)
python3 scripts/preprocess.py --synthetic --dna-len 100000 --num-motifs 20 --out-dir data/processed

# 3. Run the sequential reference scanner
./build/scan_seq data/processed/dna.bin data/processed/pwms.bin --out results/hits_seq.tsv

# 4. Run the multithreaded OpenMP CPU scanner (Step 4)
./build/scan_omp data/processed/dna.bin data/processed/pwms.bin --threads 8 --chunk-size 32768 --out results/hits_omp.tsv

# 5. Verify correctness
python3 tests/verify_hits.py data/processed/dna.bin data/processed/pwms.bin results/hits_seq.tsv
python3 tests/test_omp.py

# 6. Benchmark OpenMP thread scaling (outputs results/omp_scaling.csv and results/omp_scaling.png)
python3 benchmarks/bench_omp_scaling.py
```

## 2-Person Team Workflow

- **Phase 1 (Together):** Binary formats, preprocessing, sequential reference scanner, and verification test suite.
- **Phase 2 (Parallel tracks):**
  - **Member A:** OpenMP CPU scanner (`src/cpu/scan_omp.cpp`) + thread scaling + cache/SIMD tuning.
  - **Member B:** CUDA GPU scanner (`src/gpu/scan_gpu.cu`) + shared/constant memory + CUDA streams.
- **Phase 3 & 5 (Together):** Static CPU+GPU hybrid → Adaptive chunk scheduler → Full benchmarks & report.
