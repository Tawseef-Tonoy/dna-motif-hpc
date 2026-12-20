#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace motif {

// Base encoding used across all CPU, GPU, and hybrid scanners
constexpr uint8_t BASE_A = 0;
constexpr uint8_t BASE_C = 1;
constexpr uint8_t BASE_G = 2;
constexpr uint8_t BASE_T = 3;
constexpr uint8_t BASE_N = 4;

struct Hit {
    uint64_t position;  // 0-based start index in the DNA sequence
    uint32_t motif_id;  // 0-based index into PWMSet
    uint8_t  strand;    // 0 = '+', 1 = '-'
    float    score;
};

// Canonical ordering so outputs from CPU, GPU, and Hybrid can be compared 1-to-1
inline bool hit_less(const Hit& a, const Hit& b) {
    if (a.position != b.position) return a.position < b.position;
    if (a.motif_id != b.motif_id) return a.motif_id < b.motif_id;
    return a.strand < b.strand;
}

struct DNASequence {
    std::vector<uint8_t> bases;

    static DNASequence load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Failed to open DNA file: " + path);

        uint64_t length = 0;
        in.read(reinterpret_cast<char*>(&length), sizeof(length));
        if (!in) throw std::runtime_error("Failed to read DNA length from: " + path);

        DNASequence seq;
        seq.bases.resize(length);
        if (length > 0) {
            in.read(reinterpret_cast<char*>(seq.bases.data()), static_cast<std::streamsize>(length));
            if (!in) throw std::runtime_error("Failed to read DNA bases from: " + path);
        }
        return seq;
    }
};

// Flat-layout PWM storage (cache-friendly for CPU and directly copyable to GPU)
struct PWMSet {
    uint32_t num_motifs = 0;
    uint32_t max_len = 0;

    std::vector<uint32_t> lengths;     // length of motif m
    std::vector<uint32_t> offsets;     // start index in fwd_data/rev_data (in floats: sum of 4*len)
    std::vector<float>    thresholds;  // score threshold for motif m
    std::vector<std::string> names;

    // Flat row-major tables: motif m, pos p, base b -> data[offsets[m] + p * 4 + b]
    std::vector<float> fwd_data;
    std::vector<float> rev_data;

    static PWMSet load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("Failed to open PWM file: " + path);

        PWMSet set;
        in.read(reinterpret_cast<char*>(&set.num_motifs), sizeof(set.num_motifs));
        in.read(reinterpret_cast<char*>(&set.max_len), sizeof(set.max_len));
        if (!in) throw std::runtime_error("Failed to read PWM header from: " + path);

        set.lengths.resize(set.num_motifs);
        set.offsets.resize(set.num_motifs);
        set.thresholds.resize(set.num_motifs);
        set.names.resize(set.num_motifs);

        uint32_t running_offset = 0;
        for (uint32_t m = 0; m < set.num_motifs; ++m) {
            uint32_t len = 0;
            float thresh = 0.0f;
            char name_buf[32] = {0};

            in.read(reinterpret_cast<char*>(&len), sizeof(len));
            in.read(reinterpret_cast<char*>(&thresh), sizeof(thresh));
            in.read(name_buf, sizeof(name_buf));
            if (!in) throw std::runtime_error("Failed to read motif metadata in: " + path);

            set.lengths[m] = len;
            set.offsets[m] = running_offset;
            set.thresholds[m] = thresh;
            set.names[m] = std::string(name_buf, strnlen(name_buf, sizeof(name_buf)));

            const size_t n_floats = static_cast<size_t>(len) * 4;
            const size_t old_size = set.fwd_data.size();
            set.fwd_data.resize(old_size + n_floats);
            set.rev_data.resize(old_size + n_floats);

            in.read(reinterpret_cast<char*>(set.fwd_data.data() + old_size),
                    static_cast<std::streamsize>(n_floats * sizeof(float)));
            in.read(reinterpret_cast<char*>(set.rev_data.data() + old_size),
                    static_cast<std::streamsize>(n_floats * sizeof(float)));
            if (!in) throw std::runtime_error("Failed to read PWM matrix data in: " + path);

            running_offset += static_cast<uint32_t>(n_floats);
        }
        return set;
    }
};

inline void write_hits_tsv(const std::string& path, const std::vector<Hit>& hits) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Failed to open output file: " + path);
    out << "position\tmotif_id\tstrand\tscore\n";
    out << std::fixed << std::setprecision(6);
    for (const auto& h : hits) {
        out << h.position << '\t'
            << h.motif_id << '\t'
            << (h.strand == 0 ? '+' : '-') << '\t'
            << h.score << '\n';
    }
}

class Timer {
public:
    Timer() : start_(std::chrono::steady_clock::now()) {}
    double elapsed_seconds() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(now - start_).count();
    }
private:
    std::chrono::steady_clock::time_point start_;
};

}  // namespace motif
