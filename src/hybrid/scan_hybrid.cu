#include "gpu_scanner.cuh"
#include "motif_io.hpp"
#include "omp_scanner.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <omp.h>

namespace {

struct HybridStats {
    uint64_t cpu_bases = 0;
    uint64_t gpu_bases = 0;
    uint64_t cpu_chunks = 0;
    uint64_t gpu_chunks = 0;
    double cpu_time_sec = 0.0;
    double gpu_time_sec = 0.0;
    double merge_time_sec = 0.0;
    double total_sec = 0.0;
};

struct ChunkResult {
    uint64_t start_pos = 0;
    std::vector<motif::Hit> hits;
};

// ============================================================================
// Phase 3 Step 6: Static CPU + GPU Partitioning
// ============================================================================
std::vector<motif::Hit> run_hybrid_static(
    const motif::DNASequence& dna,
    const motif::PWMSet& pwms,
    motif::GPUScannerContext& gpu_ctx,
    double cpu_frac,
    int cpu_threads,
    uint64_t omp_chunk_size,
    HybridStats& stats
) {
    const uint64_t n = dna.bases.size();
    std::vector<motif::Hit> merged_hits;
    if (n == 0 || pwms.num_motifs == 0 || pwms.max_len == 0) {
        return merged_hits;
    }

    const uint64_t split_pos = std::min<uint64_t>(
        n, static_cast<uint64_t>(std::llround(static_cast<double>(n) * cpu_frac))
    );
    stats.cpu_bases = split_pos;
    stats.gpu_bases = n - split_pos;
    stats.cpu_chunks = (split_pos > 0) ? 1 : 0;
    stats.gpu_chunks = (split_pos < n) ? 1 : 0;

    std::vector<motif::Hit> cpu_hits;
    std::vector<motif::Hit> gpu_hits;
    std::exception_ptr gpu_exc = nullptr;

    motif::Timer total_timer;

    // Launch GPU on a dedicated host thread for [split_pos, n)
    std::thread gpu_thread([&]() {
        try {
            if (split_pos < n) {
                motif::Timer t;
                gpu_ctx.scan_range(dna.bases.data(), n, split_pos, n, gpu_hits);
                stats.gpu_time_sec = t.elapsed_seconds();
            }
        } catch (...) {
            gpu_exc = std::current_exception();
        }
    });

    // Concurrently run OpenMP CPU pool on [0, split_pos) with (max_len - 1) halo overlap
    if (split_pos > 0) {
        motif::Timer t;
        motif::scan_openmp_range(
            dna.bases.data(), n, pwms,
            0, split_pos, cpu_threads, omp_chunk_size, cpu_hits
        );
        stats.cpu_time_sec = t.elapsed_seconds();
    }

    gpu_thread.join();
    if (gpu_exc) {
        std::rethrow_exception(gpu_exc);
    }

    // Both partitions are already sorted in canonical hit_less order and
    // every CPU hit has position < split_pos <= every GPU hit's position.
    motif::Timer merge_timer;
    merged_hits.resize(cpu_hits.size() + gpu_hits.size());
    if (!cpu_hits.empty()) {
        std::memcpy(merged_hits.data(), cpu_hits.data(), cpu_hits.size() * sizeof(motif::Hit));
    }
    if (!gpu_hits.empty()) {
        std::memcpy(merged_hits.data() + cpu_hits.size(), gpu_hits.data(), gpu_hits.size() * sizeof(motif::Hit));
    }
    stats.merge_time_sec = merge_timer.elapsed_seconds();
    stats.total_sec = total_timer.elapsed_seconds();
    return merged_hits;
}

// ============================================================================
// Phase 3 Step 7: Adaptive Throughput-Aware CPU + GPU Workload Scheduler
// ============================================================================
std::vector<motif::Hit> run_hybrid_adaptive(
    const motif::DNASequence& dna,
    const motif::PWMSet& pwms,
    motif::GPUScannerContext& gpu_ctx,
    uint64_t base_chunk_size,
    int cpu_threads,
    uint64_t omp_chunk_size,
    HybridStats& stats
) {
    const uint64_t n = dna.bases.size();
    std::vector<motif::Hit> merged_hits;
    if (n == 0 || pwms.num_motifs == 0 || pwms.max_len == 0) {
        return merged_hits;
    }

    // Minimum and maximum CPU chunk sizes:
    // Cap CPU chunk size to at most base_chunk_size/4 so entering a real ACGT region
    // right after a genomic N-gap (e.g. Chr22 short arm) never creates a straggler tail.
    const uint64_t min_cpu_chunk = std::min<uint64_t>(base_chunk_size, std::max<uint64_t>(1, std::min<uint64_t>(65536, n / 4 + 1)));
    const uint64_t max_cpu_chunk = std::max<uint64_t>(min_cpu_chunk, std::min<uint64_t>(base_chunk_size / 4, 1024ULL * 1024));

    std::mutex queue_mtx;
    uint64_t next_pos = 0;
    double cpu_tps = 0.0;  // measured CPU positions/sec (EMA)
    double gpu_tps = 0.0;  // measured GPU positions/sec (EMA)

    std::vector<ChunkResult> cpu_results;
    std::vector<ChunkResult> gpu_results;
    std::exception_ptr gpu_exc = nullptr;

    auto claim_gpu_chunk = [&](uint64_t& start, uint64_t& end) -> bool {
        std::lock_guard<std::mutex> lock(queue_mtx);
        if (next_pos >= n) return false;
        const uint64_t remaining = n - next_pos;
        const uint64_t len = std::min<uint64_t>(remaining, base_chunk_size);
        start = next_pos;
        end = start + len;
        next_pos = end;
        return true;
    };

    auto claim_cpu_chunk = [&](uint64_t& start, uint64_t& end) -> bool {
        std::lock_guard<std::mutex> lock(queue_mtx);
        if (next_pos >= n) return false;
        const uint64_t remaining = n - next_pos;

        uint64_t target = 0;
        if (cpu_tps <= 0.0 || gpu_tps <= 0.0) {
            // Initial probe chunk: conservative size to avoid straggler tail
            target = std::clamp<uint64_t>(base_chunk_size / 8, min_cpu_chunk, max_cpu_chunk);
        } else {
            // Scale CPU chunk proportionally to CPU/GPU throughput ratio
            const double ratio = cpu_tps / gpu_tps;
            target = static_cast<uint64_t>(static_cast<double>(base_chunk_size) * ratio);
            target = std::clamp<uint64_t>(target, min_cpu_chunk, max_cpu_chunk);

            // Tail-latency guard: ensure CPU finishes no later than GPU on remaining DNA
            const double cpu_share = cpu_tps / (cpu_tps + gpu_tps);
            const uint64_t max_safe_tail = static_cast<uint64_t>(static_cast<double>(remaining) * cpu_share);
            if (max_safe_tail < min_cpu_chunk) {
                return false;  // Let GPU finish the tiny tail without waiting for CPU
            }
            target = std::min<uint64_t>(target, max_safe_tail);
        }

        const uint64_t len = std::min<uint64_t>(remaining, std::max<uint64_t>(1, target));
        start = next_pos;
        end = start + len;
        next_pos = end;
        return true;
    };

    motif::Timer total_timer;

    // GPU worker thread
    std::thread gpu_thread([&]() {
        try {
            motif::Timer dev_timer;
            uint64_t start = 0, end = 0;
            while (claim_gpu_chunk(start, end)) {
                motif::Timer ct;
                ChunkResult res;
                res.start_pos = start;
                gpu_ctx.scan_range(dna.bases.data(), n, start, end, res.hits);
                const double dt = ct.elapsed_seconds();
                const uint64_t len = end - start;
                stats.gpu_bases += len;
                stats.gpu_chunks += 1;
                // Only update throughput EMA on chunks with actual motif work (ignore all-N genomic gaps)
                if (dt > 1e-4 && !res.hits.empty()) {
                    const double inst = static_cast<double>(len) / dt;
                    std::lock_guard<std::mutex> lock(queue_mtx);
                    gpu_tps = (gpu_tps <= 0.0) ? inst : (0.5 * gpu_tps + 0.5 * inst);
                }
                gpu_results.push_back(std::move(res));
            }
            stats.gpu_time_sec = dev_timer.elapsed_seconds();
        } catch (...) {
            gpu_exc = std::current_exception();
        }
    });

    // CPU OpenMP pool worker (runs on main thread)
    {
        motif::Timer dev_timer;
        uint64_t start = 0, end = 0;
        while (claim_cpu_chunk(start, end)) {
            motif::Timer ct;
            ChunkResult res;
            res.start_pos = start;
            motif::scan_openmp_range(
                dna.bases.data(), n, pwms,
                start, end, cpu_threads, omp_chunk_size, res.hits
            );
            const double dt = ct.elapsed_seconds();
            const uint64_t len = end - start;
            stats.cpu_bases += len;
            stats.cpu_chunks += 1;
            // Only update throughput EMA on chunks with actual motif work (ignore all-N genomic gaps)
            if (dt > 1e-4 && !res.hits.empty()) {
                const double inst = static_cast<double>(len) / dt;
                std::lock_guard<std::mutex> lock(queue_mtx);
                cpu_tps = (cpu_tps <= 0.0) ? inst : (0.5 * cpu_tps + 0.5 * inst);
            }
            cpu_results.push_back(std::move(res));
        }
        stats.cpu_time_sec = dev_timer.elapsed_seconds();
    }

    gpu_thread.join();
    if (gpu_exc) {
        std::rethrow_exception(gpu_exc);
    }

    // Merge disjoint, internally-sorted chunks in ascending start_pos order
    motif::Timer merge_timer;
    std::vector<const ChunkResult*> ordered;
    ordered.reserve(cpu_results.size() + gpu_results.size());
    size_t total_hits = 0;
    for (const auto& r : cpu_results) {
        ordered.push_back(&r);
        total_hits += r.hits.size();
    }
    for (const auto& r : gpu_results) {
        ordered.push_back(&r);
        total_hits += r.hits.size();
    }
    std::sort(ordered.begin(), ordered.end(), [](const ChunkResult* a, const ChunkResult* b) {
        return a->start_pos < b->start_pos;
    });

    merged_hits.resize(total_hits);
    size_t offset = 0;
    for (const ChunkResult* r : ordered) {
        if (!r->hits.empty()) {
            std::memcpy(merged_hits.data() + offset, r->hits.data(), r->hits.size() * sizeof(motif::Hit));
            offset += r->hits.size();
        }
    }
    stats.merge_time_sec = merge_timer.elapsed_seconds();
    stats.total_sec = total_timer.elapsed_seconds();
    return merged_hits;
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <dna.bin> <pwms.bin> [--mode static|adaptive] [--cpu-frac <0..1>]"
              << " [--chunk-size <BP>] [--threads <N>] [--omp-chunk <BP>] [--block-size <N>] [--out <hits.tsv>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string dna_path = argv[1];
    const std::string pwm_path = argv[2];
    std::string mode = "adaptive";
    double cpu_frac = 0.10;
    uint64_t chunk_size = 4ULL * 1024 * 1024;  // 4 MB default GPU chunk
    uint64_t omp_chunk_size = motif::DEFAULT_OMP_CHUNK_SIZE;
    int cpu_threads = std::max(1, omp_get_max_threads() - 1);
    int block_size = 256;
    std::string out_path;

    try {
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--mode" && i + 1 < argc) {
                mode = argv[++i];
                if (mode != "static" && mode != "adaptive") {
                    throw std::invalid_argument("--mode must be 'static' or 'adaptive'");
                }
            } else if (arg == "--cpu-frac" && i + 1 < argc) {
                cpu_frac = std::stod(argv[++i]);
                if (cpu_frac < 0.0 || cpu_frac > 1.0) {
                    throw std::invalid_argument("--cpu-frac must be in [0.0, 1.0]");
                }
            } else if (arg == "--chunk-size" && i + 1 < argc) {
                chunk_size = std::stoull(argv[++i]);
                if (chunk_size == 0) throw std::invalid_argument("--chunk-size must be > 0");
            } else if (arg == "--threads" && i + 1 < argc) {
                cpu_threads = std::stoi(argv[++i]);
                if (cpu_threads <= 0 || cpu_threads > 4096) {
                    throw std::invalid_argument("--threads must be in [1, 4096]");
                }
            } else if (arg == "--omp-chunk" && i + 1 < argc) {
                omp_chunk_size = std::stoull(argv[++i]);
                if (omp_chunk_size == 0) throw std::invalid_argument("--omp-chunk must be > 0");
            } else if (arg == "--block-size" && i + 1 < argc) {
                block_size = std::stoi(argv[++i]);
                if (block_size <= 0 || block_size > 1024 || (block_size % 32) != 0) {
                    throw std::invalid_argument("--block-size must be a multiple of 32 in [32, 1024]");
                }
            } else if (arg == "--out" && i + 1 < argc) {
                out_path = argv[++i];
            } else {
                throw std::invalid_argument("Unknown or incomplete option: " + arg);
            }
        }

        motif::Timer load_timer;
        auto dna = motif::DNASequence::load(dna_path);
        auto pwms = motif::PWMSet::load(pwm_path);
        double load_sec = load_timer.elapsed_seconds();

        // Pre-initialize GPU context + upload PWMs before timed hybrid scan
        const uint64_t init_gpu_cap = (mode == "static")
            ? std::max<uint64_t>(1, dna.bases.size() - static_cast<uint64_t>(dna.bases.size() * cpu_frac) + pwms.max_len)
            : std::min<uint64_t>(dna.bases.size() + pwms.max_len, chunk_size + pwms.max_len);
        motif::GPUScannerContext gpu_ctx(pwms, init_gpu_cap, block_size);

        HybridStats stats;
        std::vector<motif::Hit> hits;
        if (mode == "static") {
            hits = run_hybrid_static(dna, pwms, gpu_ctx, cpu_frac, cpu_threads, omp_chunk_size, stats);
        } else {
            hits = run_hybrid_adaptive(dna, pwms, gpu_ctx, chunk_size, cpu_threads, omp_chunk_size, stats);
        }

        const double n = static_cast<double>(dna.bases.size());
        const double cpu_pct = (n > 0.0) ? (100.0 * static_cast<double>(stats.cpu_bases) / n) : 0.0;
        const double gpu_pct = (n > 0.0) ? (100.0 * static_cast<double>(stats.gpu_bases) / n) : 0.0;
        const double m_pos = (stats.total_sec > 0.0) ? (n / 1e6) / stats.total_sec : 0.0;
        const double m_motif_pos = (stats.total_sec > 0.0) ? (n * pwms.num_motifs / 1e6) / stats.total_sec : 0.0;

        std::cout << "Mode: hybrid_" << mode << "\n"
                  << "Device: " << gpu_ctx.device_name() << " (SM " << gpu_ctx.sm_major() << "." << gpu_ctx.sm_minor() << ")\n"
                  << "CPU threads: " << cpu_threads << "\n";
        if (mode == "static") {
            std::cout << "Static split: " << std::fixed << std::setprecision(1)
                      << (cpu_frac * 100.0) << "% CPU / " << ((1.0 - cpu_frac) * 100.0) << "% GPU\n";
        } else {
            std::cout << "Base chunk size: " << chunk_size << " bp\n";
        }
        std::cout << "DNA length: " << dna.bases.size() << " bp\n"
                  << "Motifs: " << pwms.num_motifs << " (max_len=" << pwms.max_len << ")\n"
                  << "Work split: CPU=" << stats.cpu_bases << " bp (" << std::fixed << std::setprecision(1) << cpu_pct
                  << "%, " << stats.cpu_chunks << " chunks) | GPU=" << stats.gpu_bases << " bp ("
                  << gpu_pct << "%, " << stats.gpu_chunks << " chunks)\n"
                  << "Load time: " << std::setprecision(4) << load_sec << " s\n"
                  << "CPU time: " << stats.cpu_time_sec << " s | GPU time: " << stats.gpu_time_sec
                  << " s | Merge time: " << stats.merge_time_sec << " s\n"
                  << "Scan time: " << stats.total_sec << " s\n"
                  << "Hits found: " << hits.size() << "\n"
                  << "Throughput: " << std::setprecision(2) << m_pos
                  << " M pos/s | " << m_motif_pos << " M motif-pos/s\n";

        if (!out_path.empty()) {
            const std::filesystem::path p(out_path);
            if (p.has_parent_path()) {
                std::filesystem::create_directories(p.parent_path());
            }
            motif::write_hits_tsv(out_path, hits);
            std::cout << "Wrote hits to: " << out_path << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
