---
name: dna-motif-hpc
description: >-
  Guides implementation, verification, optimization, and benchmarking of the
  High-Throughput DNA Motif Scanning (CPU + GPU) HPC course project. Use when
  setting up the repo, preprocessing JASPAR PWMs and Ensembl FASTA data,
  writing sequential/OpenMP/CUDA/hybrid/adaptive-scheduler scanners, verifying
  motif hit correctness, or running performance benchmarks and plots.
---

# High-Throughput DNA Motif Scanning (CPU + GPU)

Use this skill as the project runbook for building and benchmarking the DNA
motif scanning pipeline in this workspace.

## Project Layout

```text
data/            # Raw & preprocessed Ensembl FASTA and JASPAR PWM files
src/
  common/        # Shared data structures, binary loaders, hit structs, timers
  cpu/           # Sequential reference & OpenMP multithreaded scanners
  gpu/           # CUDA kernels (baseline, shared/constant mem, streams)
  hybrid/        # Static CPU+GPU split & adaptive workload scheduler
tests/           # Correctness tests against Biopython & sequential oracle
benchmarks/      # Automated sweep scripts (motif count, length, chunk size)
results/         # CSV outputs and generated performance plots
```

## Core Design Invariants

Follow these rules across every implementation to keep results fair, fast, and
scientifically valid:

1. **No Python GIL in CPU benchmarks:** Implement compute kernels in C/C++
   (OpenMP + CUDA) or Numba (`@njit(parallel=True)` + `numba.cuda`). Use Python
   only for data prep, verification, and plotting.
2. **Standardized Binary Encodings:**
   - **DNA sequence:** Contiguous `uint8` array with `A=0, C=1, G=2, T=3, N=4`
     (strip headers/newlines; uppercase soft-masked bases).
   - **PWMs:** Log-odds `float32` matrices computed from JASPAR PFMs with
     pseudocounts and background frequencies. Always include both forward and
     reverse-complement PWMs.
   - **N-base handling:** Skip any window containing `N` (`4`) consistently
     across all implementations.
3. **Batch multiple PWMs:** Always support scanning `M` motifs simultaneously
   (e.g., 50–500 PWMs) so GPU runs are compute-meaningful rather than purely
   PCIe transfer-bound.
4. **On-device thresholding:** Filter hits against a score threshold inside the
   CPU/GPU kernel and emit only compact records
   `(uint64_t position, uint32_t motif_id, uint8_t strand, float score)`. Never
   transfer full `N x M` score matrices back from the GPU.
5. **Boundary overlap on partitions:** Any sequence split (OpenMP chunks,
   CUDA stream chunks, CPU+GPU partitions, or multi-node chunks) MUST overlap
   adjacent chunks by `max_motif_len - 1` bases so no motif spanning a boundary
   is missed or double-counted.
6. **Exact verification gate:** Every parallel/hybrid version MUST produce the
   exact same sorted hit set (within `1e-5` float tolerance on scores) as the
   sequential reference scanner before benchmarking.

## Execution Workflow

### Phase 1: Setup, Data & Reference Baseline

1. **Environment check:** Verify `lscpu`, `nvidia-smi`, `nvcc --version`, and
   OpenMP compiler support (`g++ -fopenmp`). Scaffold the project directories.
2. **Data preprocessing:**
   - Fetch Ensembl FASTA sequences (e.g., Chr22 ~50M bp for dev, Chr1 ~250M bp
     for full tests) and 100–500 vertebrate JASPAR PFMs.
   - Convert FASTA to flat `uint8` binary and PFMs to flat `float32` PWM tables
     (forward + reverse complement).
3. **Sequential reference oracle:**
   - Implement a single-threaded scanner in `src/cpu/`.
   - **Verify:** Compare scores on a 10 KB test slice against `Bio.motifs`
     (Biopython) and confirm max error `< 1e-5`.

### Phase 2: Parallel Implementations

4. **Multithreaded CPU (OpenMP):**
   - Parallelize over sequence chunks with `#pragma omp parallel for`.
   - Accumulate hits in thread-local buffers and merge after the parallel
     region to avoid lock/atomic contention.
   - **Verify:** Exact hit match vs. sequential oracle; measure scaling on
     `1, 2, 4, 8, ...` threads.
5. **GPU Scanner (CUDA):**
   - **v1 (Baseline):** 1 thread per DNA position, loop over motifs, write hits
     via atomic counter. Verify exact match vs. oracle.
   - **v2 (Memory optimized):** Place PWMs in constant or shared memory; stage
     DNA tiles into shared memory with `max_motif_len - 1` halo padding for
     coalesced global loads.
   - **v3 (Transfer overlap):** Use pinned host memory (`cudaMallocHost`) and
     multiple CUDA streams to overlap H2D copy, kernel execution, and D2H copy.
   - **Verify:** Exact hit match vs. oracle; record both *kernel-only* and
     *end-to-end* runtimes.

### Phase 3: Heterogeneous CPU + GPU Execution

6. **Static CPU + GPU split:**
   - Split the DNA into two overlapping partitions; run GPU asynchronously on a
     dedicated host thread while OpenMP threads scan the CPU partition.
   - Sweep static CPU/GPU split ratios (`50/50`, `20/80`, `10/90`, `5/95`).
   - **Verify:** Merged hits match sequential oracle exactly.
7. **Adaptive workload scheduler:**
   - Slice DNA into overlapping chunks (`1 MB`, `2 MB`, `4 MB`, `8 MB`) in a
     thread-safe work queue consumed concurrently by the CPU pool and GPU
     worker.
   - Track recent per-device throughput (positions/sec) and assign larger
     chunks to the faster device (GPU) and smaller chunks to the slower device
     (CPU) to minimize tail latency.
   - **Verify:** Exact hit match vs. oracle and confirm adaptive runtime
     matches or beats the best static split across workloads.

### Phase 4: Optional Multi-Node Extension

8. **2-machine network distribution (optional):**
   - Use MPI (`mpi4py` or C++ MPI) or TCP sockets to dispatch sequence chunks
     to a second machine, run each node's local scanner, and return compact hit
     lists.
   - Measure network transfer + serialization overhead vs. compute gain.

### Phase 5: Benchmarking & Reporting

9. **Controlled benchmark suite:**
   - Always run 1 warm-up run followed by 3–5 timed runs; report mean and
     standard deviation in `results/*.csv`.
   - **Required sweeps:**
     1. Motif batch size: `1, 10, 50, 200, 500` PWMs on fixed DNA length.
     2. Sequence length: `1M, 10M, 50M, 100M+` bp.
     3. Execution modes: 1-thread CPU, Multi-thread CPU, GPU-only, Static
        CPU+GPU, Adaptive CPU+GPU.
     4. Chunk size sensitivity for the adaptive scheduler.
   - **Required metrics & plots:**
     - End-to-end runtime (s) and phase breakdown (H2D, compute, D2H).
     - Speedup vs. 1-thread CPU and vs. multi-thread CPU.
     - Throughput in **M positions/sec** and **M motif-positions/sec**.
