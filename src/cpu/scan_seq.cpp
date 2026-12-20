#include "motif_io.hpp"

#include <iostream>
#include <string>
#include <vector>

namespace {

// Score a single DNA window [pos, pos + len) against both forward and reverse-complement PWMs.
// Returns false if the window contains an ambiguous 'N' base (value >= 4).
inline bool score_window(
    const uint8_t* dna,
    uint64_t pos,
    uint32_t len,
    const float* fwd_pwm,
    const float* rev_pwm,
    float& fwd_score,
    float& rev_score
) {
    float fs = 0.0f;
    float rs = 0.0f;
    for (uint32_t j = 0; j < len; ++j) {
        const uint8_t base = dna[pos + j];
        if (base >= 4) {
            return false;  // Skip windows containing 'N'
        }
        const uint32_t idx = j * 4 + base;
        fs += fwd_pwm[idx];
        rs += rev_pwm[idx];
    }
    fwd_score = fs;
    rev_score = rs;
    return true;
}

std::vector<motif::Hit> scan_sequential(const motif::DNASequence& dna, const motif::PWMSet& pwms) {
    std::vector<motif::Hit> hits;
    const uint64_t n = dna.bases.size();
    const uint8_t* seq = dna.bases.data();

    for (uint32_t m = 0; m < pwms.num_motifs; ++m) {
        const uint32_t len = pwms.lengths[m];
        if (len == 0 || n < len) continue;

        const float threshold = pwms.thresholds[m];
        const float* fwd_pwm = pwms.fwd_data.data() + pwms.offsets[m];
        const float* rev_pwm = pwms.rev_data.data() + pwms.offsets[m];
        const uint64_t limit = n - len + 1;

        for (uint64_t pos = 0; pos < limit; ++pos) {
            float fwd_score = 0.0f;
            float rev_score = 0.0f;
            if (!score_window(seq, pos, len, fwd_pwm, rev_pwm, fwd_score, rev_score)) {
                continue;
            }
            if (fwd_score >= threshold) {
                hits.push_back({pos, m, 0, fwd_score});
            }
            if (rev_score >= threshold) {
                hits.push_back({pos, m, 1, rev_score});
            }
        }
    }

    std::sort(hits.begin(), hits.end(), motif::hit_less);
    return hits;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <dna.bin> <pwms.bin> [--out <hits.tsv>]\n";
        return 1;
    }

    const std::string dna_path = argv[1];
    const std::string pwm_path = argv[2];
    std::string out_path;
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        }
    }

    try {
        motif::Timer load_timer;
        auto dna = motif::DNASequence::load(dna_path);
        auto pwms = motif::PWMSet::load(pwm_path);
        double load_sec = load_timer.elapsed_seconds();

        motif::Timer scan_timer;
        auto hits = scan_sequential(dna, pwms);
        double scan_sec = scan_timer.elapsed_seconds();

        const double m_pos_per_sec = (static_cast<double>(dna.bases.size()) / 1e6) / scan_sec;
        const double m_motif_pos_per_sec =
            (static_cast<double>(dna.bases.size()) * pwms.num_motifs / 1e6) / scan_sec;

        std::cout << "Mode: sequential_cpu\n"
                  << "DNA length: " << dna.bases.size() << " bp\n"
                  << "Motifs: " << pwms.num_motifs << " (max_len=" << pwms.max_len << ")\n"
                  << "Load time: " << std::fixed << std::setprecision(4) << load_sec << " s\n"
                  << "Scan time: " << scan_sec << " s\n"
                  << "Hits found: " << hits.size() << "\n"
                  << "Throughput: " << std::setprecision(2) << m_pos_per_sec
                  << " M pos/s | " << m_motif_pos_per_sec << " M motif-pos/s\n";

        if (!out_path.empty()) {
            motif::write_hits_tsv(out_path, hits);
            std::cout << "Wrote hits to: " << out_path << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
