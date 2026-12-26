# High-Throughput DNA Motif Scanning (CPU + GPU)

HPC course project comparing **sequential CPU**, **multithreaded CPU (OpenMP)**, **NVIDIA GPU (CUDA v1/v2/v3)**, **static CPU+GPU hybrid**, and **adaptive CPU+GPU hybrid** DNA motif scanning using Position-Weight Matrices (PWMs) on real **Ensembl GRCh38** human chromosomes and **JASPAR 2024 CORE** vertebrate transcription factor motifs.

## Project Structure

```text
data/
  raw/           # Downloaded Ensembl GRCh38 FASTA (.fa.gz) & JASPAR 2024 PFMs (.jaspar)
  processed/     # Preprocessed flat binary dna.bin (uint8) and pwms.bin (float32)
scripts/
  download_data.py   # Fetches Ensembl GRCh38 Chr22/Chr1 FASTA & JASPAR 2024 PFMs
  preprocess.py      # Encodes FASTA -> uint8 dna.bin and JASPAR PFM -> float32 pwms.bin
src/
  common/        # Shared binary loaders, PWM/DNA structs, Hit struct, timer (motif_io.hpp)
  cpu/           # Sequential oracle (scan_seq.cpp) & OpenMP scanner (omp_scanner.hpp, scan_omp.cpp)
  gpu/           # CUDA v1/v2/v3 scanner (scan_gpu.cu) & reusable GPU context (gpu_scanner.cuh)
  hybrid/        # Static CPU+GPU split & N-gap-aware adaptive scheduler (scan_hybrid.cu)
tests/           # Exactness verification vs NumPy/Biopython oracles (verify_hits.py, test_omp.py, test_gpu.py, test_hybrid.py)
benchmarks/      # Automated sweeps & plots (bench_omp_scaling.py, bench_gpu.py, bench_hybrid.py, run_phase5_suite.py)
results/         # Benchmark CSVs and publication plots
```

## Quick Start

```bash
# 1. Build (auto-detects OpenMP and optional CUDA; supports GCC/Clang and MSVC)
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. Download & preprocess real genomic data (Ensembl GRCh38 Chr22/Chr1 + JASPAR 2024)
python scripts/download_data.py --out-dir data/raw --chr1
python scripts/preprocess.py \
  --fasta data/raw/Homo_sapiens.GRCh38.dna.chromosome.22.fa.gz \
  --jaspar data/raw/JASPAR2024_CORE_vertebrates_nr.jaspar \
  --max-motifs 200 --threshold-frac 0.92 \
  --out-dir data/processed/chr22_jaspar200

# 3. Run scanners
./build/scan_seq    data/processed/chr22_jaspar200/dna.bin data/processed/chr22_jaspar200/pwms.bin --out results/hits_seq.tsv
./build/scan_omp    data/processed/chr22_jaspar200/dna.bin data/processed/chr22_jaspar200/pwms.bin --threads 16
./build/scan_gpu    data/processed/chr22_jaspar200/dna.bin data/processed/chr22_jaspar200/pwms.bin --version v2
./build/scan_hybrid data/processed/chr22_jaspar200/dna.bin data/processed/chr22_jaspar200/pwms.bin --mode adaptive --chunk-size 8388608

# 4. Run full correctness test suites (all verified to 0.00e+00 float diff vs scan_seq)
python tests/test_omp.py
python tests/test_gpu.py
python tests/test_hybrid.py

# 5. Run Phase 5 controlled benchmark suite (1 warm-up + 3–5 timed runs, CSVs + plots)
python benchmarks/bench_omp_scaling.py
python benchmarks/bench_hybrid.py
python benchmarks/run_phase5_suite.py
```

## Verified Benchmark Results

**Testbed:** AMD Ryzen (8 physical cores / 16 threads, Zen 4) + NVIDIA GeForce RTX 4070 (12 GB VRAM, SM 8.9), MSVC 19.50 + OpenMP + CUDA 12.9.  
**Verification Gate:** Exact 1-to-1 match on all **3,785,441 hits** on full Human Chr22 (`max float score diff = 0.00e+00`) and `< 1.54e-6` vs. Biopython `Bio.motifs`.

### 1. All 5 Execution Modes (`50M bp` Real Human Chr1 × `200` JASPAR 2024 PWMs)

| Execution Mode | Runtime (s, mean ± std) | Speedup vs 1T CPU | Speedup vs 16T OMP | Throughput (M pos/s) | Throughput (M motif-pos/s) |
|---|---:|---:|---:|---:|---:|
| 1T CPU (`scan_seq`) | 47.5919 ± 0.0820 | 1.0× | — | 1.1 | 210.1 |
| 16T CPU (`scan_omp`) | 4.4744 ± 0.0071 | **10.6×** | 1.0× | 11.2 | 2,234.9 |
| **GPU-only (RTX 4070)** | **0.2418 ± 0.0045** | **196.8×** | **18.5×** | **206.8** | **41,350.8** |
| Static Hybrid (`10/90`) | 0.4866 ± 0.0029 | 97.8× | 9.2× | 102.8 | 20,550.8 |
| **Adaptive Hybrid (`8 MB`)** | **0.2451 ± 0.0103** | **194.1×** | **18.3×** | **204.0** | **40,794.1** |

### 2. Motif Batch Scaling & GPU Phase Breakdown (`10M bp` Real Human Chr1 × `1–500` JASPAR PWMs)

| Motifs (`M`) | 1T CPU (s) | 16T OMP (s) | GPU-only (s) | Adaptive 4MB (s) | Speedup vs 1T | GPU H2D / Kernel / D2H (ms) |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.0202 | 0.0047 | **0.0017** | 0.0022 | **11.6×** | `0.90 / 0.30 / 0.10` *(69% H2D-bound)* |
| 10 | 0.4750 | 0.0499 | **0.0046** | 0.0056 | **104.0×** | `0.90 / 2.27 / 0.40` *(64% Kernel)* |
| 50 | 2.3210 | 0.2239 | **0.0155** | 0.0177 | **149.7×** | `1.03 / 10.57 / 1.13` *(83% Kernel)* |
| 200 | 9.4069 | 0.9081 | **0.0565** | 0.0697 | **166.4×** | `1.13 / 41.80 / 3.43` *(90% Kernel)* |
| 500 | 20.7763 | 2.0555 | **0.1322** | 0.1693 | **157.2×** | `1.30 / 82.57 / 15.10` *(83% Kernel)* |

### 3. Sequence Length Scaling (`1M–100M bp` Real Human Chr1 × `50` JASPAR PWMs)

| Length | 1T CPU (s) | 16T OMP (s) | GPU-only (s) | Static 10/90 (s) | Adaptive 8MB (s) | Peak Speedup vs 1T |
|---:|---:|---:|---:|---:|---:|---:|
| 1M bp | 0.2036 | 0.0229 | **0.0020** | 0.0097 | 0.0266 | **103.5×** |
| 10M bp | 2.3007 | 0.2245 | **0.0155** | 0.0276 | 0.0302 | **148.4×** |
| 50M bp | 11.6524 | 1.1142 | 0.0716 | 0.1268 | **0.0668** | **174.3×** *(beats GPU-only)* |
| 100M bp | 23.1062 | 2.2215 | **0.1385** | 0.2412 | 0.1497 | **166.9×** |

### 4. Real Human Chr22 (`50.82M bp` × `200` PWMs, `3,785,441` Hits)

- **1T CPU (`scan_seq`):** `38.15 s` (`266 M motif-pos/s`)
- **16T CPU (`scan_omp`):** `3.70 s` (**10.3×**)
- **GPU-only (`v2` + on-device `thrust::sort`):** **`0.1895 s`** E2E (**201.3×** vs 1T CPU, **256×** kernel-only at **68.2 B motif-pos/s**)
- **Adaptive Hybrid (`8 MB`):** **`0.1925 s`** E2E (**198.2×** vs 1T CPU; automatically balanced `CPU = 0.1715 s` vs `GPU = 0.1800 s`)

## Key HPC Findings

1. **Constant-Cache Warp Serialization on SM 8.9:** Placing PWM score tables in `__constant__` memory slowed `v2` (`65.8 ms` vs `25.9 ms`) due to divergent per-base (`A/C/G/T`) warp lookups. Keeping **uniform per-motif metadata** in `__constant__` memory, **DNA tiles + `(max_len - 1)` halo** in shared memory, and **PWM tables** in read-only L1/Tex cache (`__ldg`) cut kernel time by **16.7%** over `v1`.
2. **End-to-End Amdahl's Law (Host vs. GPU Sort):** On real Human Chr22 (`3.78M` hits), single-threaded host `std::sort` accounted for **59%** of end-to-end GPU time (`236 ms` of `400 ms`). Moving canonical hit sorting on-device with `thrust::sort` halved end-to-end runtime (`400 ms → 190 ms`).
3. **`N`-Gap-Aware Adaptive Scheduling:** Acrocentric chromosomes like Human Chr22 begin with ~10.5M bp of `N`-gaps (`chr22p`). Ignoring all-`N` chunks in the EMA throughput estimator prevents straggler stalls on real genomes and beats fixed Static `10/90` by **2.0×** on dense ACGT chromosomes (Chr1) with zero manual tuning.
