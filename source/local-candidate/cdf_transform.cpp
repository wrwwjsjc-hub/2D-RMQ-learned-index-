#include "cdf_transform.h"
#include <cstdio>
#include <fstream>
using namespace std;

// ================================================================
// CDFTransform::load
// ================================================================
// Reads the CDF footer from a model .bin file.
// File format (end of file):
//   [4 bytes] total_rects
//   [n*4 bytes] inv_r       (if CDF present)
//   [n*4 bytes] inv_c       (if CDF present)
//   [1 byte]   has_cdf      ← ALWAYS the last byte
// ================================================================
bool CDFTransform::load(const string &path, int matrix_n) {
    ifstream f(path, ios::binary);
    if (!f) {
        fprintf(stderr, "  CDF: cannot open %s\n", path.c_str());
        return false;
    }

    // Last byte = has_cdf flag
    f.seekg(-1, ios::end);
    if (!f) { printf("  CDF: not present (file too short)\n"); return false; }

    int8_t has_cdf = 0;
    f.read(reinterpret_cast<char*>(&has_cdf), 1);

    if (!has_cdf) { printf("  CDF: not present\n"); return false; }

    // CDF tables in the 2*n*4 bytes before the last byte
    n = matrix_n;
    inv_r.resize(n);
    inv_c.resize(n);

    streamoff cdf_start = -(1LL + 2LL * n * (streamoff)sizeof(int));
    f.seekg(cdf_start, ios::end);
    f.read(reinterpret_cast<char*>(inv_r.data()), n * sizeof(int));
    f.read(reinterpret_cast<char*>(inv_c.data()), n * sizeof(int));

    printf("  CDF: loaded (%dx%d, %.1f KB)\n",
           n, n, (2.0 * n * sizeof(int)) / 1024.0);
    return true;
}
