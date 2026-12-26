#pragma once

#include "motif_io.hpp"

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/sort.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CUDA_CHECK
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
#endif

namespace motif {

// Constant memory for uniform per-motif metadata (100% broadcast across warp lanes)
constexpr uint32_t HYBRID_MAX_CONST_MOTIFS = 2048;

__constant__ uint32_t hc_lengths[HYBRID_MAX_CONST_MOTIFS];
__constant__ uint32_t hc_offsets[HYBRID_MAX_CONST_MOTIFS];
__constant__ float    hc_thresholds[HYBRID_MAX_CONST_MOTIFS];

struct DeviceHitLess {
    __host__ __device__ bool operator()(const Hit& a, const Hit& b) const {
        if (a.position != b.position) return a.position < b.position;
        if (a.motif_id != b.motif_id) return a.motif_id < b.motif_id;
        return a.strand < b.strand;
    }
};

// Memory-optimized v2 kernel:
// - Coalesced shared-memory DNA tile with (max_len - 1) halo padding
// - Precomputed per-thread valid (non-N) run length
// - Constant-memory uniform per-motif metadata + read-only L1/Tex (__ldg) PWM tables
template <bool UseConstMem>
__global__ void kernel_scan_range_v2(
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
    Hit* __restrict__ out_hits,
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

    for (uint32_t i = threadIdx.x; i < tile_avail; i += blockDim.x) {
        s_dna[i] = dna[block_start + i];
    }
    __syncthreads();

    if (threadIdx.x >= block_valid) return;

    const uint32_t local_pos = threadIdx.x;
    const uint32_t remaining = tile_avail - local_pos;

    uint32_t valid_run = 0;
    const uint32_t check_lim = (remaining < max_len) ? remaining : max_len;
    while (valid_run < check_lim && s_dna[local_pos + valid_run] < 4) {
        ++valid_run;
    }
    if (valid_run == 0) return;

    const uint64_t global_pos = global_offset + block_start + local_pos;

    for (uint32_t m = 0; m < num_motifs; ++m) {
        const uint32_t len = UseConstMem ? hc_lengths[m] : __ldg(g_lengths + m);
        if (len == 0 || valid_run < len) continue;

        const uint32_t off = UseConstMem ? hc_offsets[m] : __ldg(g_offsets + m);
        const float thresh = UseConstMem ? hc_thresholds[m] : __ldg(g_thresholds + m);

        const float* fwd = g_fwd_data + off;
        const float* rev = g_rev_data + off;

        float fs = 0.0f;
        float rs = 0.0f;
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

// Reusable persistent GPU scanner context for Phase 3 static & adaptive schedulers.
// Pre-uploads PWMs once and reuses device DNA/hit buffers across chunks with zero
// per-chunk cudaMalloc overhead.
class GPUScannerContext {
public:
    GPUScannerContext(const PWMSet& pwms, uint64_t initial_dna_cap, int block_size = 256)
        : num_motifs_(pwms.num_motifs),
          max_len_(pwms.max_len),
          block_size_(block_size) {
        int dev_count = 0;
        CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (dev_count == 0) {
            throw std::runtime_error("No CUDA-capable GPU detected.");
        }
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        device_name_ = prop.name;
        sm_major_ = prop.major;
        sm_minor_ = prop.minor;

        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUDA_CHECK(cudaMalloc(&d_count_, sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocHost(&h_count_, sizeof(uint32_t)));

        upload_pwms(pwms);
        ensure_dna_capacity(std::max<uint64_t>(1, initial_dna_cap));
        ensure_hit_capacity(std::max<uint32_t>(65536, static_cast<uint32_t>(
            std::min<uint64_t>(8ULL * 1024 * 1024, (initial_dna_cap * std::max<uint32_t>(1, num_motifs_)) / 256)
        )));
    }

    ~GPUScannerContext() {
        if (d_lengths_)    cudaFree(d_lengths_);
        if (d_offsets_)    cudaFree(d_offsets_);
        if (d_thresholds_) cudaFree(d_thresholds_);
        if (d_fwd_data_)   cudaFree(d_fwd_data_);
        if (d_rev_data_)   cudaFree(d_rev_data_);
        if (d_dna_)        cudaFree(d_dna_);
        if (d_hits_)       cudaFree(d_hits_);
        if (d_count_)      cudaFree(d_count_);
        if (h_count_)      cudaFreeHost(h_count_);
        if (stream_)       cudaStreamDestroy(stream_);
    }

    GPUScannerContext(const GPUScannerContext&) = delete;
    GPUScannerContext& operator=(const GPUScannerContext&) = delete;

    const std::string& device_name() const { return device_name_; }
    int sm_major() const { return sm_major_; }
    int sm_minor() const { return sm_minor_; }

    // Scan DNA start positions [start_pos, end_pos) with (max_len - 1) halo overlap.
    // Returns hits sorted in canonical hit_less order (sorted on-device via thrust::sort).
    void scan_range(
        const uint8_t* seq,
        uint64_t seq_len,
        uint64_t start_pos,
        uint64_t end_pos,
        std::vector<Hit>& out_hits
    ) {
        out_hits.clear();
        if (num_motifs_ == 0 || max_len_ == 0 || seq_len == 0) return;

        const uint64_t clamped_end = std::min(end_pos, seq_len);
        if (start_pos >= clamped_end) return;

        const uint64_t chunk_len = clamped_end - start_pos;
        const uint64_t halo = static_cast<uint64_t>(max_len_ - 1);
        const uint64_t halo_end = std::min(seq_len, clamped_end + halo);
        const uint64_t halo_len = halo_end - start_pos;

        ensure_dna_capacity(halo_len);

        CUDA_CHECK(cudaMemcpyAsync(
            d_dna_, seq + start_pos,
            halo_len * sizeof(uint8_t),
            cudaMemcpyHostToDevice, stream_
        ));

        const uint32_t grid_size = static_cast<uint32_t>((chunk_len + block_size_ - 1) / block_size_);
        const size_t shared_bytes = (static_cast<size_t>(block_size_) + max_len_ - 1) * sizeof(uint8_t);

        for (int attempt = 0; attempt < 2; ++attempt) {
            CUDA_CHECK(cudaMemsetAsync(d_count_, 0, sizeof(uint32_t), stream_));

            if (use_const_mem_) {
                kernel_scan_range_v2<true><<<grid_size, block_size_, shared_bytes, stream_>>>(
                    d_dna_, chunk_len, halo_len, start_pos,
                    num_motifs_, max_len_,
                    d_lengths_, d_offsets_, d_thresholds_,
                    d_fwd_data_, d_rev_data_,
                    d_hits_, d_count_, hit_cap_
                );
            } else {
                kernel_scan_range_v2<false><<<grid_size, block_size_, shared_bytes, stream_>>>(
                    d_dna_, chunk_len, halo_len, start_pos,
                    num_motifs_, max_len_,
                    d_lengths_, d_offsets_, d_thresholds_,
                    d_fwd_data_, d_rev_data_,
                    d_hits_, d_count_, hit_cap_
                );
            }
            CUDA_CHECK(cudaGetLastError());

            CUDA_CHECK(cudaMemcpyAsync(h_count_, d_count_, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));

            const uint32_t count = *h_count_;
            if (count <= hit_cap_) {
                if (count > 1) {
                    thrust::device_ptr<Hit> dev_begin(d_hits_);
                    thrust::sort(thrust::cuda::par.on(stream_), dev_begin, dev_begin + count, DeviceHitLess{});
                }
                out_hits.resize(count);
                if (count > 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        out_hits.data(), d_hits_,
                        static_cast<size_t>(count) * sizeof(Hit),
                        cudaMemcpyDeviceToHost, stream_
                    ));
                    CUDA_CHECK(cudaStreamSynchronize(stream_));
                }
                return;
            } else {
                ensure_hit_capacity(count);
            }
        }
    }

private:
    void upload_pwms(const PWMSet& pwms) {
        if (num_motifs_ == 0) return;
        const size_t total_floats = pwms.fwd_data.size();
        CUDA_CHECK(cudaMalloc(&d_lengths_, num_motifs_ * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_offsets_, num_motifs_ * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_thresholds_, num_motifs_ * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_fwd_data_, total_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rev_data_, total_floats * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_lengths_, pwms.lengths.data(), num_motifs_ * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_offsets_, pwms.offsets.data(), num_motifs_ * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_thresholds_, pwms.thresholds.data(), num_motifs_ * sizeof(float), cudaMemcpyHostToDevice));
        if (total_floats > 0) {
            CUDA_CHECK(cudaMemcpy(d_fwd_data_, pwms.fwd_data.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_rev_data_, pwms.rev_data.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice));
        }

        if (num_motifs_ <= HYBRID_MAX_CONST_MOTIFS) {
            CUDA_CHECK(cudaMemcpyToSymbol(hc_lengths, pwms.lengths.data(), num_motifs_ * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(hc_offsets, pwms.offsets.data(), num_motifs_ * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpyToSymbol(hc_thresholds, pwms.thresholds.data(), num_motifs_ * sizeof(float)));
            use_const_mem_ = true;
        } else {
            use_const_mem_ = false;
        }
    }

    void ensure_dna_capacity(uint64_t needed) {
        if (needed <= dna_cap_) return;
        if (d_dna_) CUDA_CHECK(cudaFree(d_dna_));
        CUDA_CHECK(cudaMalloc(&d_dna_, needed * sizeof(uint8_t)));
        dna_cap_ = needed;
    }

    void ensure_hit_capacity(uint32_t needed) {
        if (needed <= hit_cap_) return;
        if (d_hits_) CUDA_CHECK(cudaFree(d_hits_));
        CUDA_CHECK(cudaMalloc(&d_hits_, static_cast<size_t>(needed) * sizeof(Hit)));
        hit_cap_ = needed;
    }

    uint32_t num_motifs_ = 0;
    uint32_t max_len_ = 0;
    int block_size_ = 256;
    bool use_const_mem_ = false;

    std::string device_name_;
    int sm_major_ = 0;
    int sm_minor_ = 0;

    cudaStream_t stream_ = nullptr;
    uint32_t* d_lengths_ = nullptr;
    uint32_t* d_offsets_ = nullptr;
    float*    d_thresholds_ = nullptr;
    float*    d_fwd_data_ = nullptr;
    float*    d_rev_data_ = nullptr;
    uint8_t*  d_dna_ = nullptr;
    Hit*      d_hits_ = nullptr;
    uint32_t* d_count_ = nullptr;
    uint32_t* h_count_ = nullptr;

    uint64_t dna_cap_ = 0;
    uint32_t hit_cap_ = 0;
};

}  // namespace motif
