#include "motif_io.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                    \
    do {                                                                                    \
        cudaError_t err__ = (call);                                                         \
        if (err__ != cudaSuccess) {                                                         \
            std::ostringstream oss__;                                                       \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << " (" << #call       \
                  << "): " << cudaGetErrorString(err__);                                    \
            throw std::runtime_error(oss__.str());                                          \
        }                                                                                   \
    } while (0)

namespace {

// Constant memory for uniform per-motif metadata (100% broadcast across warps)
constexpr uint32_t MAX_CONST_MOTIFS = 2048;

__constant__ uint32_t c_lengths[MAX_CONST_MOTIFS];
__constant__ uint32_t c_offsets[MAX_CONST_MOTIFS];
__constant__ float    c_thresholds[MAX_CONST_MOTIFS];

struct DevicePWMView {
    uint32_t num_motifs = 0;
    uint32_t max_len = 0;
    uint32_t total_floats = 0;
    bool use_const_mem = false;

    uint32_t* d_lengths = nullptr;
    uint32_t* d_offsets = nullptr;
    float*    d_thresholds = nullptr;
    float*    d_fwd_data = nullptr;
    float*    d_rev_data = nullptr;

    void upload(const motif::PWMSet& pwms) {
        num_motifs = pwms.num_motifs;
        max_len = pwms.max_len;
        total_floats = static_cast<uint32_t>(pwms.fwd_data.size());

        if (num_motifs == 0) return;

        CUDA_CHECK(cudaMalloc(&d_lengths, num_motifs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_offsets, num_motifs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_thresholds, num_motifs * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fwd_data, total_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rev_data, total_floats * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_lengths, pwms.lengths.data(), num_motifs * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offsets, pwms.offsets.data(), num_motifs * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_thresholds, pwms.thresholds.data(), num_motifs * sizeof(float), cudaMemcpyHostToDevice));
        if (total_floats > 0) {
            CUDA_CHECK(cudaMemcpy(d_fwd_data, pwms.fwd_data.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_rev_data, pwms.rev_data.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice));
        }

        if (num_motifs <= MAX_CONST_MOTIFS) {
            CUDA_CHECK(cudaMemcpyToSymbol(c_lengths, pwms.lengths.data(), num_motifs * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_offsets, pwms.offsets.data(), num_motifs * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(c_thresholds, pwms.thresholds.data(), num_motifs * sizeof(float)));
            use_const_mem = true;
        } else {
            use_const_mem = false;
        }
    }

    void free_all() {
        if (d_lengths)    cudaFree(d_lengths);
        if (d_offsets)    cudaFree(d_offsets);
        if (d_thresholds) cudaFree(d_thresholds);
        if (d_fwd_data)   cudaFree(d_fwd_data);
        if (d_rev_data)   cudaFree(d_rev_data);
        d_lengths = nullptr;
        d_offsets = nullptr;
        d_thresholds = nullptr;
        d_fwd_data = nullptr;
        d_rev_data = nullptr;
    }

    ~DevicePWMView() { free_all(); }
};

// ============================================================================
// v1 (Baseline): 1 thread per DNA position, global memory DNA + PWMs, atomic hit push
// ============================================================================
__global__ void kernel_scan_v1(
    const uint8_t* __restrict__ dna,
    uint64_t chunk_len,
    uint64_t halo_len,
    uint64_t global_offset,
    uint32_t num_motifs,
    const uint32_t* __restrict__ lengths,
    const uint32_t* __restrict__ offsets,
    const float* __restrict__ thresholds,
    const float* __restrict__ fwd_data,
    const float* __restrict__ rev_data,
    motif::Hit* __restrict__ out_hits,
    uint32_t* __restrict__ out_count,
    uint32_t max_hits
) {
    const uint64_t pos = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pos >= chunk_len) return;

    const uint64_t remaining = halo_len - pos;

    for (uint32_t m = 0; m < num_motifs; ++m) {
        const uint32_t len = lengths[m];
        if (len == 0 || remaining < len) continue;

        const uint32_t off = offsets[m];
        const float* fwd = fwd_data + off;
        const float* rev = rev_data + off;

        float fs = 0.0f;
        float rs = 0.0f;
        bool valid = true;

        for (uint32_t j = 0; j < len; ++j) {
            const uint8_t base = dna[pos + j];
            if (base >= 4) {
                valid = false;
                break;
            }
            const uint32_t idx = j * 4 + base;
            fs += fwd[idx];
            rs += rev[idx];
        }

        if (!valid) continue;

        const float thresh = thresholds[m];
        if (fs >= thresh) {
            const uint32_t slot = atomicAdd(out_count, 1u);
            if (slot < max_hits) {
                out_hits[slot] = {global_offset + pos, m, 0, fs};
            }
        }
        if (rs >= thresh) {
            const uint32_t slot = atomicAdd(out_count, 1u);
            if (slot < max_hits) {
                out_hits[slot] = {global_offset + pos, m, 1, rs};
            }
        }
    }
}

// ============================================================================
// v2 (Memory Optimized): Shared-memory DNA tile with (max_len - 1) halo padding
//                        + Constant-memory PWMs (template fallback to __ldg global)
// ============================================================================
template <bool UseConstMem>
__global__ void kernel_scan_v2(
    const uint8_t* __restrict__ dna,
    uint64_t chunk_len,
    uint64_t halo_len,
    uint64_t global_offset,
    uint32_t num_motifs,
    uint32_t max_len,
    const uint32_t* __restrict__ g_lengths,
    const uint32_t* __restrict__ g_offsets,
    const float* __restrict__ g_thresholds,
    const float* __restrict__ g_fwd_data,
    const float* __restrict__ g_rev_data,
    motif::Hit* __restrict__ out_hits,
    uint32_t* __restrict__ out_count,
    uint32_t max_hits
) {
    extern __shared__ uint8_t s_dna[];

    const uint64_t block_start = static_cast<uint64_t>(blockIdx.x) * blockDim.x;
    if (block_start >= chunk_len) return;

    const uint32_t block_valid = static_cast<uint32_t>(
        (chunk_len - block_start < blockDim.x) ? (chunk_len - block_start) : blockDim.x
    );
    const uint32_t tile_avail = static_cast<uint32_t>(
        (halo_len - block_start < static_cast<uint64_t>(block_valid) + max_len - 1)
            ? (halo_len - block_start)
            : (static_cast<uint64_t>(block_valid) + max_len - 1)
    );

    // Coalesced cooperative load of DNA tile + (max_len - 1) halo into shared memory
    for (uint32_t i = threadIdx.x; i < tile_avail; i += blockDim.x) {
        s_dna[i] = dna[block_start + i];
    }
    __syncthreads();

    if (threadIdx.x >= block_valid) return;

    const uint32_t local_pos = threadIdx.x;
    const uint32_t remaining = tile_avail - local_pos;

    // Precompute consecutive valid (non-N) bases starting at local_pos up to max_len
    uint32_t valid_run = 0;
    const uint32_t check_lim = (remaining < max_len) ? remaining : max_len;
    while (valid_run < check_lim && s_dna[local_pos + valid_run] < 4) {
        ++valid_run;
    }
    if (valid_run == 0) return;

    const uint64_t global_pos = global_offset + block_start + local_pos;

    for (uint32_t m = 0; m < num_motifs; ++m) {
        const uint32_t len = UseConstMem ? c_lengths[m] : __ldg(g_lengths + m);
        if (len == 0 || valid_run < len) continue;

        const uint32_t off = UseConstMem ? c_offsets[m] : __ldg(g_offsets + m);
        const float thresh = UseConstMem ? c_thresholds[m] : __ldg(g_thresholds + m);

        float fs = 0.0f;
        float rs = 0.0f;

        // Read-only L1/Tex cache (__ldg) avoids constant-cache serialization on
        // divergent per-base lookups while keeping 100% uniform metadata in constant memory.
        const float* fwd = g_fwd_data + off;
        const float* rev = g_rev_data + off;
        for (uint32_t j = 0; j < len; ++j) {
            const uint32_t idx = (j << 2) | s_dna[local_pos + j];
            fs += __ldg(fwd + idx);
            rs += __ldg(rev + idx);
        }

        if (fs >= thresh) {
            const uint32_t slot = atomicAdd(out_count, 1u);
            if (slot < max_hits) {
                out_hits[slot] = {global_pos, m, 0, fs};
            }
        }
        if (rs >= thresh) {
            const uint32_t slot = atomicAdd(out_count, 1u);
            if (slot < max_hits) {
                out_hits[slot] = {global_pos, m, 1, rs};
            }
        }
    }
}

struct GPURunStats {
    double h2d_sec = 0.0;
    double kernel_sec = 0.0;
    double d2h_sec = 0.0;
    double total_sec = 0.0;
    bool used_const_mem = false;
    std::string device_name;
    int sm_major = 0;
    int sm_minor = 0;
};

uint32_t initial_hit_capacity(uint64_t chunk_len, uint32_t num_motifs) {
    // Generous heuristic: ~4% hit density cap, bounded to [65536, 16M] hits per buffer
    uint64_t est = std::max<uint64_t>(65536, (chunk_len * std::max<uint32_t>(1, num_motifs)) / 256);
    est = std::min<uint64_t>(est, 16ULL * 1024 * 1024);
    return static_cast<uint32_t>(est);
}

// Launch v1 or v2 over the full DNA sequence on the default stream
std::vector<motif::Hit> run_gpu_single_shot(
    const motif::DNASequence& dna,
    const motif::PWMSet& pwms,
    bool use_v2,
    int block_size,
    GPURunStats& stats
) {
    std::vector<motif::Hit> hits;
    const uint64_t n = dna.bases.size();
    if (n == 0 || pwms.num_motifs == 0 || pwms.max_len == 0) {
        return hits;
    }

    motif::Timer total_timer;

    DevicePWMView d_pwms;
    cudaEvent_t ev_h2d_start, ev_h2d_end, ev_kern_start, ev_kern_end, ev_d2h_start, ev_d2h_end;
    CUDA_CHECK(cudaEventCreate(&ev_h2d_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d_end));
    CUDA_CHECK(cudaEventCreate(&ev_kern_start));
    CUDA_CHECK(cudaEventCreate(&ev_kern_end));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_end));

    uint8_t* d_dna = nullptr;
    motif::Hit* d_hits = nullptr;
    uint32_t* d_count = nullptr;

    uint32_t max_hits = initial_hit_capacity(n, pwms.num_motifs);

    CUDA_CHECK(cudaMalloc(&d_dna, n * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_count, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_hits, static_cast<size_t>(max_hits) * sizeof(motif::Hit)));

    CUDA_CHECK(cudaEventRecord(ev_h2d_start));
    d_pwms.upload(pwms);
    stats.used_const_mem = use_v2 && d_pwms.use_const_mem;
    CUDA_CHECK(cudaMemcpy(d_dna, dna.bases.data(), n * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev_h2d_end));

    const uint32_t grid_size = static_cast<uint32_t>((n + block_size - 1) / block_size);
    const size_t shared_bytes = (static_cast<size_t>(block_size) + pwms.max_len - 1) * sizeof(uint8_t);

    uint32_t h_count = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        CUDA_CHECK(cudaMemset(d_count, 0, sizeof(uint32_t)));

        CUDA_CHECK(cudaEventRecord(ev_kern_start));
        if (!use_v2) {
            kernel_scan_v1<<<grid_size, block_size>>>(
                d_dna, n, n, 0,
                d_pwms.num_motifs,
                d_pwms.d_lengths, d_pwms.d_offsets, d_pwms.d_thresholds,
                d_pwms.d_fwd_data, d_pwms.d_rev_data,
                d_hits, d_count, max_hits
            );
        } else if (d_pwms.use_const_mem) {
            kernel_scan_v2<true><<<grid_size, block_size, shared_bytes>>>(
                d_dna, n, n, 0,
                d_pwms.num_motifs, d_pwms.max_len,
                d_pwms.d_lengths, d_pwms.d_offsets, d_pwms.d_thresholds,
                d_pwms.d_fwd_data, d_pwms.d_rev_data,
                d_hits, d_count, max_hits
            );
        } else {
            kernel_scan_v2<false><<<grid_size, block_size, shared_bytes>>>(
                d_dna, n, n, 0,
                d_pwms.num_motifs, d_pwms.max_len,
                d_pwms.d_lengths, d_pwms.d_offsets, d_pwms.d_thresholds,
                d_pwms.d_fwd_data, d_pwms.d_rev_data,
                d_hits, d_count, max_hits
            );
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_kern_end));

        CUDA_CHECK(cudaEventRecord(ev_d2h_start));
        CUDA_CHECK(cudaMemcpy(&h_count, d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        if (h_count <= max_hits) {
            hits.resize(h_count);
            if (h_count > 0) {
                CUDA_CHECK(cudaMemcpy(hits.data(), d_hits, static_cast<size_t>(h_count) * sizeof(motif::Hit), cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaEventRecord(ev_d2h_end));
            CUDA_CHECK(cudaEventSynchronize(ev_d2h_end));
            break;
        } else {
            // Buffer overflowed: reallocate to exact hit count and re-run once
            CUDA_CHECK(cudaFree(d_hits));
            max_hits = h_count;
            CUDA_CHECK(cudaMalloc(&d_hits, static_cast<size_t>(max_hits) * sizeof(motif::Hit)));
        }
    }

    float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, ev_h2d_start, ev_h2d_end));
    CUDA_CHECK(cudaEventElapsedTime(&kern_ms, ev_kern_start, ev_kern_end));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, ev_d2h_start, ev_d2h_end));

    stats.h2d_sec = h2d_ms / 1000.0;
    stats.kernel_sec = kern_ms / 1000.0;
    stats.d2h_sec = d2h_ms / 1000.0;

    std::sort(hits.begin(), hits.end(), motif::hit_less);
    stats.total_sec = total_timer.elapsed_seconds();

    cudaFree(d_dna);
    cudaFree(d_hits);
    cudaFree(d_count);
    cudaEventDestroy(ev_h2d_start);
    cudaEventDestroy(ev_h2d_end);
    cudaEventDestroy(ev_kern_start);
    cudaEventDestroy(ev_kern_end);
    cudaEventDestroy(ev_d2h_start);
    cudaEventDestroy(ev_d2h_end);

    return hits;
}

// ============================================================================
// v3 (Transfer Overlap): Pinned host memory + Multiple CUDA streams + Overlapping chunks
// ============================================================================
std::vector<motif::Hit> run_gpu_streamed_v3(
    const motif::DNASequence& dna,
    const motif::PWMSet& pwms,
    int block_size,
    uint64_t chunk_size,
    int num_streams,
    GPURunStats& stats
) {
    std::vector<motif::Hit> hits;
    const uint64_t n = dna.bases.size();
    if (n == 0 || pwms.num_motifs == 0 || pwms.max_len == 0) {
        return hits;
    }

    const uint64_t halo = static_cast<uint64_t>(pwms.max_len - 1);
    const uint64_t num_chunks = (n + chunk_size - 1) / chunk_size;
    const int active_streams = static_cast<int>(std::min<uint64_t>(num_streams, num_chunks));
    const uint64_t max_chunk_halo = std::min<uint64_t>(n, chunk_size + halo);
    const uint32_t max_hits_per_slot = initial_hit_capacity(chunk_size, pwms.num_motifs);
    const size_t shared_bytes = (static_cast<size_t>(block_size) + pwms.max_len - 1) * sizeof(uint8_t);

    motif::Timer total_timer;

    DevicePWMView d_pwms;
    d_pwms.upload(pwms);
    stats.used_const_mem = d_pwms.use_const_mem;

    // Pinned host DNA buffer enables true async DMA H2D transfers
    uint8_t* h_pinned_dna = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned_dna, n * sizeof(uint8_t)));
    std::memcpy(h_pinned_dna, dna.bases.data(), n * sizeof(uint8_t));

    struct StreamSlot {
        cudaStream_t stream = nullptr;
        cudaEvent_t ev_kern_start = nullptr;
        cudaEvent_t ev_kern_end = nullptr;
        uint8_t* d_dna = nullptr;
        motif::Hit* d_hits = nullptr;
        uint32_t* d_count = nullptr;
        motif::Hit* h_hits = nullptr;
        uint32_t* h_count = nullptr;
        uint32_t cap = 0;
        bool in_use = false;
        uint64_t chunk_start = 0;
        uint64_t chunk_len = 0;
        uint64_t halo_len = 0;
    };

    std::vector<StreamSlot> slots(active_streams);
    for (int s = 0; s < active_streams; ++s) {
        auto& sl = slots[s];
        sl.cap = max_hits_per_slot;
        CUDA_CHECK(cudaStreamCreate(&sl.stream));
        CUDA_CHECK(cudaEventCreate(&sl.ev_kern_start));
        CUDA_CHECK(cudaEventCreate(&sl.ev_kern_end));
        CUDA_CHECK(cudaMalloc(&sl.d_dna, max_chunk_halo * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&sl.d_hits, static_cast<size_t>(sl.cap) * sizeof(motif::Hit)));
        CUDA_CHECK(cudaMalloc(&sl.d_count, sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocHost(&sl.h_hits, static_cast<size_t>(sl.cap) * sizeof(motif::Hit)));
        CUDA_CHECK(cudaMallocHost(&sl.h_count, sizeof(uint32_t)));
    }

    double accum_kernel_ms = 0.0;

    auto launch_chunk = [&](StreamSlot& sl) {
        const uint32_t grid_size = static_cast<uint32_t>((sl.chunk_len + block_size - 1) / block_size);
        CUDA_CHECK(cudaMemsetAsync(sl.d_count, 0, sizeof(uint32_t), sl.stream));
        CUDA_CHECK(cudaMemcpyAsync(
            sl.d_dna, h_pinned_dna + sl.chunk_start,
            sl.halo_len * sizeof(uint8_t), cudaMemcpyHostToDevice, sl.stream
        ));

        CUDA_CHECK(cudaEventRecord(sl.ev_kern_start, sl.stream));
        if (d_pwms.use_const_mem) {
            kernel_scan_v2<true><<<grid_size, block_size, shared_bytes, sl.stream>>>(
                sl.d_dna, sl.chunk_len, sl.halo_len, sl.chunk_start,
                d_pwms.num_motifs, d_pwms.max_len,
                d_pwms.d_lengths, d_pwms.d_offsets, d_pwms.d_thresholds,
                d_pwms.d_fwd_data, d_pwms.d_rev_data,
                sl.d_hits, sl.d_count, sl.cap
            );
        } else {
            kernel_scan_v2<false><<<grid_size, block_size, shared_bytes, sl.stream>>>(
                sl.d_dna, sl.chunk_len, sl.halo_len, sl.chunk_start,
                d_pwms.num_motifs, d_pwms.max_len,
                d_pwms.d_lengths, d_pwms.d_offsets, d_pwms.d_thresholds,
                d_pwms.d_fwd_data, d_pwms.d_rev_data,
                sl.d_hits, sl.d_count, sl.cap
            );
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(sl.ev_kern_end, sl.stream));

        CUDA_CHECK(cudaMemcpyAsync(sl.h_count, sl.d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, sl.stream));
        sl.in_use = true;
    };

    auto collect_slot = [&](StreamSlot& sl) {
        if (!sl.in_use) return;
        CUDA_CHECK(cudaStreamSynchronize(sl.stream));

        float kms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kms, sl.ev_kern_start, sl.ev_kern_end));
        accum_kernel_ms += kms;

        uint32_t count = *sl.h_count;
        if (count > sl.cap) {
            // Reallocate slot hit buffers to fit exact count and re-run this chunk
            CUDA_CHECK(cudaFree(sl.d_hits));
            CUDA_CHECK(cudaFreeHost(sl.h_hits));
            sl.cap = count;
            CUDA_CHECK(cudaMalloc(&sl.d_hits, static_cast<size_t>(sl.cap) * sizeof(motif::Hit)));
            CUDA_CHECK(cudaMallocHost(&sl.h_hits, static_cast<size_t>(sl.cap) * sizeof(motif::Hit)));
            launch_chunk(sl);
            CUDA_CHECK(cudaStreamSynchronize(sl.stream));
            count = *sl.h_count;
        }

        if (count > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                sl.h_hits, sl.d_hits,
                static_cast<size_t>(count) * sizeof(motif::Hit),
                cudaMemcpyDeviceToHost, sl.stream
            ));
            CUDA_CHECK(cudaStreamSynchronize(sl.stream));
            const size_t old_sz = hits.size();
            hits.resize(old_sz + count);
            std::memcpy(hits.data() + old_sz, sl.h_hits, static_cast<size_t>(count) * sizeof(motif::Hit));
        }
        sl.in_use = false;
    };

    // Pipeline chunks round-robin across streams
    for (uint64_t c = 0; c < num_chunks; ++c) {
        auto& sl = slots[static_cast<size_t>(c % active_streams)];
        if (sl.in_use) {
            collect_slot(sl);
        }
        sl.chunk_start = c * chunk_size;
        const uint64_t chunk_end = std::min<uint64_t>(n, sl.chunk_start + chunk_size);
        const uint64_t halo_end = std::min<uint64_t>(n, chunk_end + halo);
        sl.chunk_len = chunk_end - sl.chunk_start;
        sl.halo_len = halo_end - sl.chunk_start;
        launch_chunk(sl);
    }

    for (auto& sl : slots) {
        collect_slot(sl);
    }

    std::sort(hits.begin(), hits.end(), motif::hit_less);

    stats.kernel_sec = accum_kernel_ms / 1000.0;
    stats.total_sec = total_timer.elapsed_seconds();

    for (auto& sl : slots) {
        cudaFree(sl.d_dna);
        cudaFree(sl.d_hits);
        cudaFree(sl.d_count);
        cudaFreeHost(sl.h_hits);
        cudaFreeHost(sl.h_count);
        cudaEventDestroy(sl.ev_kern_start);
        cudaEventDestroy(sl.ev_kern_end);
        cudaStreamDestroy(sl.stream);
    }
    cudaFreeHost(h_pinned_dna);

    return hits;
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <dna.bin> <pwms.bin> [--out <hits.tsv>] [--version v1|v2|v3]"
              << " [--chunk-size <BP>] [--streams <N>] [--block-size <N>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    const std::string dna_path = argv[1];
    const std::string pwm_path = argv[2];
    std::string out_path;
    std::string version = "v3";
    uint64_t chunk_size = 4ULL * 1024 * 1024;  // 4 MB default chunk for v3 streams
    int num_streams = 4;
    int block_size = 256;

    try {
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--out" && i + 1 < argc) {
                out_path = argv[++i];
            } else if (arg == "--version" && i + 1 < argc) {
                version = argv[++i];
                if (version != "v1" && version != "v2" && version != "v3") {
                    throw std::invalid_argument("--version must be v1, v2, or v3");
                }
            } else if (arg == "--chunk-size" && i + 1 < argc) {
                chunk_size = std::stoull(argv[++i]);
                if (chunk_size == 0) throw std::invalid_argument("--chunk-size must be > 0");
            } else if (arg == "--streams" && i + 1 < argc) {
                num_streams = std::stoi(argv[++i]);
                if (num_streams <= 0 || num_streams > 32) {
                    throw std::invalid_argument("--streams must be in [1, 32]");
                }
            } else if (arg == "--block-size" && i + 1 < argc) {
                block_size = std::stoi(argv[++i]);
                if (block_size <= 0 || block_size > 1024 || (block_size % 32) != 0) {
                    throw std::invalid_argument("--block-size must be a multiple of 32 in [32, 1024]");
                }
            } else {
                throw std::invalid_argument("Unknown or incomplete option: " + arg);
            }
        }

        int dev_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count == 0) {
            throw std::runtime_error("No CUDA-capable GPU detected.");
        }
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        // Warm up CUDA primary context before timed scan
        CUDA_CHECK(cudaFree(0));

        motif::Timer load_timer;
        auto dna = motif::DNASequence::load(dna_path);
        auto pwms = motif::PWMSet::load(pwm_path);
        double load_sec = load_timer.elapsed_seconds();

        GPURunStats stats;
        stats.device_name = prop.name;
        stats.sm_major = prop.major;
        stats.sm_minor = prop.minor;

        std::vector<motif::Hit> hits;
        if (version == "v1") {
            hits = run_gpu_single_shot(dna, pwms, /*use_v2=*/false, block_size, stats);
        } else if (version == "v2") {
            hits = run_gpu_single_shot(dna, pwms, /*use_v2=*/true, block_size, stats);
        } else {
            hits = run_gpu_streamed_v3(dna, pwms, block_size, chunk_size, num_streams, stats);
        }

        const double n_m = static_cast<double>(dna.bases.size()) / 1e6;
        const double nm_m = n_m * pwms.num_motifs;
        const double kern_mpos = (stats.kernel_sec > 0.0) ? (n_m / stats.kernel_sec) : 0.0;
        const double kern_mmpos = (stats.kernel_sec > 0.0) ? (nm_m / stats.kernel_sec) : 0.0;
        const double e2e_mpos = (stats.total_sec > 0.0) ? (n_m / stats.total_sec) : 0.0;
        const double e2e_mmpos = (stats.total_sec > 0.0) ? (nm_m / stats.total_sec) : 0.0;

        std::cout << "Mode: cuda_gpu_" << version << "\n"
                  << "Device: " << stats.device_name << " (SM " << stats.sm_major << "." << stats.sm_minor << ")\n"
                  << "Block size: " << block_size << "\n";
        if (version == "v3") {
            std::cout << "Streams: " << num_streams << " | Chunk size: " << chunk_size << " bp\n";
        }
        if (version != "v1") {
            std::cout << "PWM memory: " << (stats.used_const_mem ? "constant_mem" : "global_ldg") << "\n";
        }
        std::cout << "DNA length: " << dna.bases.size() << " bp\n"
                  << "Motifs: " << pwms.num_motifs << " (max_len=" << pwms.max_len << ")\n"
                  << "Load time: " << std::fixed << std::setprecision(4) << load_sec << " s\n";
        if (version != "v3") {
            std::cout << "H2D time: " << stats.h2d_sec << " s\n"
                      << "Kernel time: " << stats.kernel_sec << " s\n"
                      << "D2H time: " << stats.d2h_sec << " s\n";
        } else {
            std::cout << "Kernel time: " << stats.kernel_sec << " s (sum across chunks)\n";
        }
        std::cout << "Scan time: " << stats.total_sec << " s (end-to-end)\n"
                  << "Hits found: " << hits.size() << "\n"
                  << "Kernel throughput: " << std::setprecision(2) << kern_mpos
                  << " M pos/s | " << kern_mmpos << " M motif-pos/s\n"
                  << "End-to-end throughput: " << e2e_mpos
                  << " M pos/s | " << e2e_mmpos << " M motif-pos/s\n";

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
