#include "corrector.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <limits>

// ================================================================
// SNTCorrector — heavy methods (build / load / save / ownership)
// ================================================================

SNTCorrector::~SNTCorrector() {
    if (owned_ && table_) delete[] table_;
}

SNTCorrector::SNTCorrector(SNTCorrector &&other) noexcept
    : n_(other.n_), eps_(other.eps_), table_(other.table_), owned_(other.owned_)
{
    other.table_ = nullptr;
    other.owned_ = false;
}

SNTCorrector &SNTCorrector::operator=(SNTCorrector &&other) noexcept {
    if (this != &other) {
        if (owned_ && table_) delete[] table_;
        n_ = other.n_; eps_ = other.eps_;
        table_ = other.table_; owned_ = other.owned_;
        other.table_ = nullptr; other.owned_ = false;
    }
    return *this;
}

void SNTCorrector::build(const float *A, int n, int eps) {
    n_ = n; eps_ = eps;
    if (owned_ && table_) delete[] table_;
    size_t sz = size_t(n) * n;
    table_ = new uint8_t[sz];
    owned_ = true;

    for (int r = 0; r < n; r++) {
        int base_r = r * n;
        int r_min = std::max(0, r - eps);
        int r_max = std::min(n - 1, r + eps);
        for (int c = 0; c < n; c++) {
            float best = std::numeric_limits<float>::infinity();
            int best_dr = 0, best_dc = 0;
            int c_min = std::max(0, c - eps);
            int c_max = std::min(n - 1, c + eps);
            for (int rr = r_min; rr <= r_max; rr++) {
                int base_rr = rr * n;
                for (int cc = c_min; cc <= c_max; cc++) {
                    float v = A[base_rr + cc];
                    if (v < best) { best = v; best_dr = rr - r; best_dc = cc - c; }
                }
            }
            table_[base_r + c] = pack(best_dr, best_dc);
        }
    }
    std::printf("  SNTCorrector: built %dx%d eps=%d (%.1f MB)\n",
                n, n, eps, sz / 1e6);
}

bool SNTCorrector::load(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "SNTCorrector: cannot open %s\n", path.c_str());
        return false;
    }

    int32_t n32;
    f.read(reinterpret_cast<char *>(&n32), 4);
    n_ = int(n32);
    eps_ = 4;

    size_t sz = size_t(n_) * n_;
    if (owned_ && table_) delete[] table_;
    table_ = new uint8_t[sz];
    owned_ = true;
    f.read(reinterpret_cast<char *>(table_), sz);

    std::printf("  SNTCorrector: %dx%d eps=%d (%.1f MB)\n",
                n_, n_, eps_, sz / 1e6);
    return true;
}

bool SNTCorrector::save(const std::string &path) const {
    if (!table_) return false;
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    int32_t n32 = int32_t(n_);
    f.write(reinterpret_cast<const char *>(&n32), 4);
    f.write(reinterpret_cast<const char *>(table_), size_t(n_) * n_);
    return bool(f);
}

void SNTCorrector::set_external(const uint8_t *ext_table, int n, int eps) {
    if (owned_ && table_) delete[] table_;
    n_ = n; eps_ = eps;
    table_ = const_cast<uint8_t *>(ext_table);
    owned_ = false;
}

size_t SNTCorrector::storage_bytes(int /*n*/) const {
    return active() ? size_t(n_) * n_ : 0;
}
