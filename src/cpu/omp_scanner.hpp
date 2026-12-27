#pragma once

#include "motif_io.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <omp.h>

namespace motif {

constexpr uint64_t DEFAULT_OMP_CHUNK_SIZE = 32768;

// Scan DNA start positions [start_pos, end_pos) using OpenMP static chunk scheduling.
// Adjacent chunks overlap reads by (pwms.max_len - 1) bases so motifs spanning chunk
// boundaries are neither missed nor double-counted.
//
// Reusable by Phase 3 hybrid static and adaptive CPU+GPU schedulers.
inline void scan_openmp_range(
    const uint8_t* seq,
    uint64_t seq_len,
    const PWMSet& pwms,
    uint64_t start_pos,
    uint64_t end_pos,
    int num_threads,
    uint64_t chunk_size,
    std::vector<Hit>& out_hits
) {
    out_hits.clear();

    if (chunk_size == 0) {
        throw std::invalid_argument("chunk_size must be greater than 0");
    }
    if (pwms.num_motifs == 0 || pwms.max_len == 0 || seq_len == 0) {
        return;
    }

    const uint64_t clamped_end = std::min(end_pos, seq_len);
    if (start_pos >= clamped_end) {
        return;
    }

    const uint64_t range_len = clamped_end - start_pos;
    const uint64_t num_chunks = (range_len + chunk_size - 1) / chunk_size;
    const uint64_t halo = static_cast<uint64_t>(pwms.max_len - 1);

    const int requested_threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
    const int team_size = std::max(1, requested_threads);

    std::vector<std::vector<Hit>> thread_hits(static_cast<size_t>(team_size));
    std::vector<size_t> offsets(static_cast<size_t>(team_size) + 1, 0);
    struct ThreadChunkSpan {
        uint64_t first = std::numeric_limits<uint64_t>::max();
        uint64_t last = 0;
        bool contiguous = true;
    };
    std::vector<ThreadChunkSpan> spans(static_cast<size_t>(team_size));
    int actual_threads = 1;

    #pragma omp parallel num_threads(team_size)
    {
        const int tid = omp_get_thread_num();
        auto& local_hits = thread_hits[static_cast<size_t>(tid)];
        auto& span = spans[static_cast<size_t>(tid)];
        std::vector<uint32_t> valid_run(static_cast<size_t>(chunk_size));

        #pragma omp for schedule(static)
        for (int64_t c = 0; c < static_cast<int64_t>(num_chunks); ++c) {
            const uint64_t chunk_idx = static_cast<uint64_t>(c);
            if (span.first == std::numeric_limits<uint64_t>::max()) {
                span.first = chunk_idx;
            } else if (chunk_idx != span.last + 1) {
                span.contiguous = false;
            }
            span.last = chunk_idx;

            const uint64_t chunk_start = start_pos + chunk_idx * chunk_size;
            const uint64_t chunk_end = std::min(clamped_end, chunk_start + chunk_size);
            const uint64_t halo_end = std::min(seq_len, chunk_end + halo);
            const size_t chunk_len = static_cast<size_t>(chunk_end - chunk_start);
            const size_t halo_len = static_cast<size_t>(halo_end - chunk_start);
            const uint8_t* chunk_seq = seq + chunk_start;

            // Precompute consecutive valid (non-N) base run lengths from the halo end backwards.
            // Checking valid_run[i] >= len once per window makes the inner PWM loop branchless.
            uint32_t run = 0;
            uint32_t max_run = 0;
            for (size_t k = halo_len; k > 0; --k) {
                const size_t idx = k - 1;
                if (chunk_seq[idx] < 4) {
                    if (run < pwms.max_len) {
                        ++run;
                    }
                } else {
                    run = 0;
                }
                if (idx < chunk_len) {
                    valid_run[idx] = run;
                    if (run > max_run) {
                        max_run = run;
                    }
                }
            }

            if (max_run == 0) {
                continue;
            }

            const size_t chunk_hits_begin = local_hits.size();

            for (uint32_t m = 0; m < pwms.num_motifs; ++m) {
                const uint32_t len = pwms.lengths[m];
                if (len == 0 || seq_len < len || max_run < len) {
                    continue;
                }

                const uint64_t limit = seq_len - len + 1;
                if (chunk_start >= limit) {
                    continue;
                }

                const uint64_t pos_end_global = std::min(chunk_end, limit);
                const size_t pos_end_local = static_cast<size_t>(pos_end_global - chunk_start);
                const float threshold = pwms.thresholds[m];
                const float* fwd_pwm = pwms.fwd_data.data() + pwms.offsets[m];
                const float* rev_pwm = pwms.rev_data.data() + pwms.offsets[m];

                for (size_t i = 0; i < pos_end_local; ++i) {
                    if (valid_run[i] < len) {
                        continue;
                    }
                    const uint8_t* win = chunk_seq + i;
                    float fs = 0.0f;
                    float rs = 0.0f;
                    for (uint32_t j = 0; j < len; ++j) {
                        const uint32_t idx = j * 4 + win[j];
                        fs += fwd_pwm[idx];
                        rs += rev_pwm[idx];
                    }
                    if (fs >= threshold) {
                        local_hits.push_back({chunk_start + i, m, 0, fs});
                    }
                    if (rs >= threshold) {
                        local_hits.push_back({chunk_start + i, m, 1, rs});
                    }
                }
            }

            if (local_hits.size() - chunk_hits_begin > 1) {
                std::sort(local_hits.begin() + static_cast<std::ptrdiff_t>(chunk_hits_begin),
                          local_hits.end(),
                          hit_less);
            }
        }

        #pragma omp single
        {
            actual_threads = omp_get_num_threads();
            offsets[0] = 0;
            for (int t = 0; t < actual_threads; ++t) {
                offsets[static_cast<size_t>(t) + 1] =
                    offsets[static_cast<size_t>(t)] + thread_hits[static_cast<size_t>(t)].size();
            }
            out_hits.resize(offsets[static_cast<size_t>(actual_threads)]);
        }

        if (tid < actual_threads && !local_hits.empty()) {
            std::copy(local_hits.begin(),
                      local_hits.end(),
                      out_hits.begin() + static_cast<std::ptrdiff_t>(offsets[static_cast<size_t>(tid)]));
        }
    }

    // O(T) guarantee that thread-local slices concatenate in canonical hit_less order.
    // Falls back to std::sort only if an OpenMP runtime used non-contiguous chunk assignment.
    bool globally_ordered = true;
    bool have_prev = false;
    uint64_t prev_last_chunk = 0;
    const Hit* prev_last_hit = nullptr;
    for (int t = 0; t < actual_threads; ++t) {
        const auto& span = spans[static_cast<size_t>(t)];
        const auto& th = thread_hits[static_cast<size_t>(t)];
        if (span.first == std::numeric_limits<uint64_t>::max()) {
            continue;
        }
        if (!span.contiguous) {
            globally_ordered = false;
            break;
        }
        if (have_prev && span.first <= prev_last_chunk) {
            globally_ordered = false;
            break;
        }
        prev_last_chunk = span.last;
        have_prev = true;
        if (!th.empty()) {
            if (prev_last_hit != nullptr && !hit_less(*prev_last_hit, th.front())) {
                globally_ordered = false;
                break;
            }
            prev_last_hit = &th.back();
        }
    }
    if (!globally_ordered) {
        std::sort(out_hits.begin(), out_hits.end(), hit_less);
    }
}

inline std::vector<Hit> scan_openmp(
    const DNASequence& dna,
    const PWMSet& pwms,
    int num_threads = 0,
    uint64_t chunk_size = DEFAULT_OMP_CHUNK_SIZE
) {
    std::vector<Hit> hits;
    scan_openmp_range(
        dna.bases.data(),
        static_cast<uint64_t>(dna.bases.size()),
        pwms,
        0,
        static_cast<uint64_t>(dna.bases.size()),
        num_threads,
        chunk_size,
        hits
    );
    return hits;
}

}  // namespace motif
