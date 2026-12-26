#include "omp_scanner.hpp"

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

#include <omp.h>

namespace {

uint64_t parse_u64(const char* value, const char* flag_name) {
    std::string s(value);
    if (s.empty() || s[0] == '-') {
        throw std::invalid_argument(std::string("Invalid value for ") + flag_name + ": " + s);
    }
    size_t idx = 0;
    unsigned long long parsed = std::stoull(s, &idx);
    if (idx != s.size()) {
        throw std::invalid_argument(std::string("Invalid value for ") + flag_name + ": " + s);
    }
    return static_cast<uint64_t>(parsed);
}

int parse_threads(const char* value) {
    uint64_t parsed = parse_u64(value, "--threads");
    if (parsed == 0 || parsed > 4096) {
        throw std::invalid_argument(std::string("--threads must be in [1, 4096], got: ") + value);
    }
    return static_cast<int>(parsed);
}

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " <dna.bin> <pwms.bin> [--out <hits.tsv>] [--threads <N>] [--chunk-size <BP>]\n";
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
    int num_threads = 0;
    uint64_t chunk_size = motif::DEFAULT_OMP_CHUNK_SIZE;

    try {
        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--out") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --out");
                out_path = argv[++i];
            } else if (arg == "--threads") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --threads");
                num_threads = parse_threads(argv[++i]);
            } else if (arg == "--chunk-size") {
                if (i + 1 >= argc) throw std::invalid_argument("Missing value for --chunk-size");
                chunk_size = parse_u64(argv[++i], "--chunk-size");
                if (chunk_size == 0) {
                    throw std::invalid_argument("--chunk-size must be greater than 0");
                }
            } else {
                throw std::invalid_argument("Unknown option: " + arg);
            }
        }

        const int effective_threads = (num_threads > 0) ? num_threads : omp_get_max_threads();

        motif::Timer load_timer;
        auto dna = motif::DNASequence::load(dna_path);
        auto pwms = motif::PWMSet::load(pwm_path);
        double load_sec = load_timer.elapsed_seconds();

        motif::Timer scan_timer;
        auto hits = motif::scan_openmp(dna, pwms, effective_threads, chunk_size);
        double scan_sec = scan_timer.elapsed_seconds();

        const double m_pos_per_sec =
            (scan_sec > 0.0) ? (static_cast<double>(dna.bases.size()) / 1e6) / scan_sec : 0.0;
        const double m_motif_pos_per_sec =
            (scan_sec > 0.0)
                ? (static_cast<double>(dna.bases.size()) * pwms.num_motifs / 1e6) / scan_sec
                : 0.0;

        std::cout << "Mode: openmp_cpu\n"
                  << "Threads: " << effective_threads << "\n"
                  << "Chunk size: " << chunk_size << " bp\n"
                  << "DNA length: " << dna.bases.size() << " bp\n"
                  << "Motifs: " << pwms.num_motifs << " (max_len=" << pwms.max_len << ")\n"
                  << "Load time: " << std::fixed << std::setprecision(4) << load_sec << " s\n"
                  << "Scan time: " << scan_sec << " s\n"
                  << "Hits found: " << hits.size() << "\n"
                  << "Throughput: " << std::setprecision(2) << m_pos_per_sec
                  << " M pos/s | " << m_motif_pos_per_sec << " M motif-pos/s\n";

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
