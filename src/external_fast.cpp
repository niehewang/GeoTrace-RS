// Native kernel for the validated, contiguous arrays in external_fast.py.
// g++ -O3 -std=c++17 -fPIC -shared src/external_fast.cpp -o src/libexternal_fast.so
// No fast-math: unavailable scores must remain NaNs.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
using count_t = std::uint32_t;
using label_t = std::uint8_t;
using coord_t = std::int32_t;
using std::size_t;
constexpr double missing = std::numeric_limits<double>::quiet_NaN();
constexpr int methods = 10;

// Window edges partition the image into rectangular cells. Every pixel in a
// cell is either inside or outside a query together with every other pixel.
// For edges 0,8,...,128 the SAT therefore has 17x17 entries, not 129x129.
// edge[i] is the rank of the last cut <= i. Pixels go into rank+1 in the SAT.
std::vector<count_t> cuts(size_t length, const coord_t* windows, size_t n, size_t axis) {
    std::vector<count_t> edge(length + 1);
    edge[length] = 1;
    for (size_t i = 0; i < n; ++i) {
        edge[windows[4*i + axis]] = 1;
        edge[windows[4*i + axis + 2]] = 1;
    }
    edge[0] = 0;
    for (size_t i = 1; i <= length; ++i) edge[i] += edge[i-1];
    return edge;
}

struct Corners { size_t tl, tr, bl, br; };
inline double entropy(double p) {
    if (!(p > 0 && p < 1)) return 0;
    const double q = 1 - p;
    return -(p * std::log(p) + q * std::log(q));
}
inline double fbi(double n, double errors, double hits, double only_g) {
    if (errors == 0 || errors == n || hits + only_g == 0 || hits + only_g == n)
        return missing;
    const double p = hits / (n - errors), q = only_g / errors;
    const double h = entropy(.3 * p + .7 * q);
    if (!(h > 0)) return missing;
    const double mi = h - .3 * entropy(p) - .7 * entropy(q);
    return std::clamp(mi / std::min(entropy(.3), h), 0., 1.);
}
inline double ratio(double num, double den) {
    return den > 0 ? num / den : missing;
}
inline double sac(double n, double a2, double b2, double j2) {
    if (n < 2 || (a2 == n*n && b2 == n*n)) return missing;
    return (2*j2 - a2 - b2) / (n*n);
}

template<int K>
using Hist = std::array<count_t, 2*K*K + 1>;

template<int K>
void evaluate(const Hist<K>& table, double* out, size_t stride) {
    // The first K*K bins are source-correct, the next K*K source-wrong.
    // The final count is g correct but f wrong, as in external._tables.
    double a[K]{}, b[K]{}, ae[K]{}, be[K]{}, joint[K*K];
    double matches = 0, shared = 0, j2 = 0, je2 = 0;
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < K; ++j) {
            const int k = i*K + j;
            const double e = table[K*K + k];
            const double z = e + table[k];
            joint[k] = z;
            a[i] += z;
            b[j] += z;
            ae[i] += e;
            be[j] += e;
            j2 += z*z;
            je2 += e*e;
        }
        matches += joint[i*K+i];
        shared += table[K*K+i*K+i];
    }
    double n = 0, errors = 0, a2 = 0, b2 = 0, ae2 = 0, be2 = 0;
    double expected = 0, iou = 0, occupied = 0;
    for (int i = 0; i < K; ++i) {
        n += a[i];
        errors += ae[i];
        a2 += a[i]*a[i];
        b2 += b[i]*b[i];
        ae2 += ae[i]*ae[i];
        be2 += be[i]*be[i];
        expected += a[i]*b[i];
        const double denom = a[i] + b[i] - joint[i*K+i];
        if (denom > 0) {
            iou += joint[i*K+i] / denom;
            ++occupied;
        }
    }
    if (!n) {
        for (int i = 0; i < methods; ++i) out[i*stride] = missing;
        return;
    }
    const double n2 = n*n, only_g = table.back(), both = matches - shared;
    const double g_hits = both + only_g;
    const double observed_status = both + errors - only_g;
    const double expected_status = (n - errors)*g_hits + errors*(n - g_hits);

    // CKA uses the same centered tables as external._cka. Multiply all three
    // by n before squaring, so the scaling cancels. For the within-f table,
    // row i contributes a_i^2 [(n-a_i)^2 + sum_{j!=i} a_j^2], likewise g.
    double cka = missing;
    if (a2 < n2 && b2 < n2) {
        double xx = 0, yy = 0, xy = 0;
        for (int i = 0; i < K; ++i) {
            const double u = n-a[i], v = n-b[i];
            xx += a[i]*a[i]*(u*u + (a2-a[i]*a[i]));
            yy += b[i]*b[i]*(v*v + (b2-b[i]*b[i]));
            for (int j = 0; j < K; ++j) {
                const double z = n*joint[i*K+j] - a[i]*b[j];
                xy += z*z;
            }
        }
        cka = std::clamp(xy / std::sqrt(xx*yy), 0., 1.);
    }
    out[0]          = matches/n;
    out[1*stride]   = ratio(shared, errors);
    out[2*stride]   = sac(n, a2, b2, j2);
    out[3*stride]   = sac(errors, ae2, be2, je2);
    out[4*stride]   = fbi(n, errors, both, only_g);
    out[5*stride]   = ratio(n*observed_status-expected_status, n2-expected_status);
    out[6*stride]   = ratio(n2-a2-b2+j2, std::sqrt((n2-a2)*(n2-b2)));
    out[7*stride]   = cka;
    out[8*stride]   = ratio(n*matches-expected, n2-expected);
    out[9*stride]   = iou/occupied;
}

template<int K>
void run(const label_t* F, const label_t* g, const label_t* y,
         const coord_t* windows, size_t M, size_t H, size_t W, size_t N, double* out) {
    const auto rows = cuts(H, windows, N, 0), cols = cuts(W, windows, N, 1);
    const size_t height = rows.back()+1, width = cols.back()+1;
    std::vector<Corners> boxes(N);
    for (size_t i = 0; i < N; ++i) {
        const auto* w = windows + 4*i;
        const size_t top = rows[w[0]]*width, bottom = rows[w[2]]*width;
        const size_t l = cols[w[1]], r = cols[w[3]];
        boxes[i] = {top+l, top+r, bottom+l, bottom+r};
    }
    std::vector<Hist<K>> sat(width*height);
    for (size_t m = 0; m < M; ++m) {
        if (m) std::fill(sat.begin(), sat.end(), Hist<K>{});
        const label_t* f = F + m*H*W;
        for (size_t i = 0; i < H; ++i) {
            auto* line = sat.data() + (rows[i]+1)*width + 1;
            for (size_t j = 0; j < W; ++j) {
                const size_t p = i*W + j;
                if (y[p] == 255) continue;
                auto& cell = line[cols[j]];
                const bool wrong = f[p] != y[p];
                ++cell[f[p]*K + g[p] + (wrong ? K*K : 0)];
                cell.back() += wrong && g[p] == y[p];
            }
        }
        // Prefix sums of adjacent cells. Scratch storage is reused per source.
        for (size_t i = 1; i < height; ++i) {
            Hist<K> row{};
            for (size_t j = 1; j < width; ++j) {
                auto& here = sat[i*width+j];
                const auto& above = sat[(i-1)*width+j];
                for (size_t k = 0; k < row.size(); ++k) {
                    row[k] += here[k];
                    here[k] = row[k] + above[k];
                }
            }
        }
        for (size_t i = 0; i < N; ++i) {
            const auto& w = boxes[i];
            Hist<K> table;
            for (size_t k = 0; k < table.size(); ++k)
                table[k] = (sat[w.br][k] - sat[w.bl][k]) - (sat[w.tr][k] - sat[w.tl][k]);
            evaluate<K>(table, out + m*N + i, M*N);
        }
    }
}
}  // namespace

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// Private ABI. The Python entry point checks shapes, bounds and all class ids.
EXPORT int external_scores_v1(const label_t* F, const label_t* g, const label_t* y,
                             const coord_t* windows, size_t M, size_t H, size_t W,
                             size_t N, int classes, double* out) noexcept {
    try {
        using Kernel = decltype(&run<1>);
        constexpr Kernel dispatch[] = {run<1>,run<2>,run<3>,run<4>,run<5>,run<6>,run<7>};
        if (classes < 1 || classes > 7) return 1;
        dispatch[classes-1](F, g, y, windows, M, H, W, N, out);
        return 0;
    } catch (const std::bad_alloc&) {
        return 2;
    } catch (...) {
        return 3;
    }
}
