#pragma once
#include <cstdint>
#include <vector>
#include <string>

// ================================================================
// CDF Output Flattening (optional, toggle-able)
// ================================================================
// Problem: argmin positions cluster in data hotspots.
//   Direct regression on clustered targets → large φ → poison cells.
// Solution: train model to predict CDF-percentile, inverse-CDF at query.
//
// Usage:
//   CDFTransform cdf;
//   cdf.load("data/models_theta4.bin");  // auto-detects if CDF present
//   if (cdf.active()) {
//       int r_pred, c_pred;
//       model.predict(..., r_pred, c_pred, phi);
//       cdf.apply(r_pred, c_pred);  // bin → physical coordinate
//   }
// ================================================================
class CDFTransform {
public:
    int n = 0;                     // matrix dimension
    std::vector<int> inv_r;        // [n] bin → physical row
    std::vector<int> inv_c;        // [n] bin → physical col

    CDFTransform() = default;

    // Load CDF footer from a model .bin file. Returns true if CDF present.
    bool load(const std::string &path, int matrix_n);

    // Check if CDF is active
    bool active() const { return !inv_r.empty() && !inv_c.empty(); }

    // Apply inverse-CDF to a prediction pair (bin → physical)
    inline void apply(int &r_pred, int &c_pred) const {
        r_pred = inv_r[std::max(0, std::min(n - 1, r_pred))];
        c_pred = inv_c[std::max(0, std::min(n - 1, c_pred))];
    }

    // Extra safety margin needed for inverse-CDF uncertainty
    int extra_margin() const { return active() ? 2 : 0; }
};
