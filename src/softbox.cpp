// Maximum signed rectangle with a minimum height and width, per plane.
// g++ -O3 -std=c++17 -fPIC -shared src/softbox.cpp -o src/softbox_native.so
// Optional: -fopenmp for independent planes, with an explicit OMP_NUM_THREADS.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
constexpr double tol = 1e-8;
using Box = std::array<std::int32_t,4>;
struct Band { int top, bottom; double peak; };

// A signed band has column-prefix sums p(x)=bottom(x)-top(x).
// At right r the best left boundary minimizes p(l) over 0 <= l <= r-side.
inline double band_peak(const double* upper, const double* lower, int w, int side) {
    double minimum = 0;
    double peak = 0;
    for (int r = side; r <= w; ++r) {
        const double left = lower[r-side] - upper[r-side];
        const double right = lower[r] - upper[r];
        minimum = std::min(minimum,left);
        peak = std::max(peak,right-minimum);
    }
    return peak;
}

int solve(const double* values, int h, int w, int side, bool transpose,
          double& score, std::int32_t* output) {
    score = 0;
    std::fill_n(output,4,0);
    const std::size_t stride = std::size_t(w) + 1;
    std::vector<double> prefix((std::size_t(h)+1)*stride, 0);
    bool has_positive = false, has_negative = false;
    for (int y=0; y<h; ++y) {
        const auto* row = values + std::size_t(y)*w;
        auto* above = prefix.data() + std::size_t(y)*stride;
        auto* current = above + stride;
        double cumulative = 0;
        for (int x=0; x<w; ++x) {
            const double v = row[x];
            has_positive |= v > 0;
            has_negative |= v < 0;
            cumulative += v;
            current[x+1] = above[x+1] + cumulative;
            if (!std::isfinite(current[x+1])) return 2;
        }
    }
    if (!has_positive) return 0;
    if (!has_negative) {
        if (prefix.back() > tol) {
            score = prefix.back();
            output[2] = transpose ? w : h;
            output[3] = transpose ? h : w;
        }
        return 0;
    }

    // Retain only bands that can still be tied with the global maximum.
    // No tolerance is applied while finding the actual peak.
    std::vector<Band> candidates;
    candidates.reserve(h);
    double peak = 0;
    for (int top=0; top<=h-side; ++top) {
        const auto* upper = prefix.data() + std::size_t(top)*stride;
        for (int bottom=top+side; bottom<=h; ++bottom) {
            const auto* lower = prefix.data() + std::size_t(bottom)*stride;
            const double current = band_peak(upper,lower,w,side);
            if (!std::isfinite(current)) return 2;
            if (current <= 0 || peak-current > tol) continue;
            if (current-peak > tol) candidates.clear();
            peak = std::max(peak,current);
            candidates.push_back({top,bottom,current});
        }
    }
    if (peak <= tol) return 0;

    // Second pass: pick the longest interval in each near-optimal band.
    // Record-low prefixes are the only possible left edges of a longest
    // interval. Scan right edges downwards so each left edge is popped at
    // its largest qualifying right, or once the minimum width is impossible.
    std::int64_t best_area = 0;
    Box selected{};
    std::vector<double> p(stride);
    std::vector<int> lows;
    lows.reserve(stride);
    for (const Band& band : candidates) {
        const int top=band.top, bottom=band.bottom;
        if (peak-band.peak > tol || std::int64_t(bottom-top)*w < best_area) continue;
        const auto* upper = prefix.data() + std::size_t(top)*stride;
        const auto* lower = prefix.data() + std::size_t(bottom)*stride;
        for (int x=0; x<=w; ++x) p[x] = lower[x] - upper[x];
        lows.clear();
        for (int l=0; l<=w-side; ++l)
            if (lows.empty() || p[l] < p[lows.back()]) lows.push_back(l);
        for (int r=w; r>=side && !lows.empty(); --r) {
            if (std::int64_t(bottom-top)*r < best_area) break;
            while (!lows.empty()) {
                const int l = lows.back();
                if (r-l < side) {
                    lows.pop_back();
                    continue;
                }
                if (peak - (p[r]-p[l]) > tol) break;
                lows.pop_back();
                const auto area = std::int64_t(bottom-top)*(r-l);
                const Box proposal = transpose ? Box{l,top,r,bottom} : Box{top,l,bottom,r};
                if (area > best_area || (area == best_area && proposal < selected)) {
                    best_area = area;
                    selected = proposal;
                }
            }
        }
    }
    if (!best_area) return 4;
    score = peak;
    std::copy(selected.begin(),selected.end(),output);
    return 0;
}
}  // namespace

#if defined(_WIN32)
#define SOFTBOX_EXPORT __declspec(dllexport)
#else
#define SOFTBOX_EXPORT __attribute__((visibility("default")))
#endif

// Python supplies contiguous double planes, transposed when originally taller
// than wide. Compare coordinates only after conversion to the original axes.
extern "C" SOFTBOX_EXPORT int softbox_best(
        const double* values, std::int32_t m, std::int32_t h, std::int32_t w,
        std::int32_t side, std::int32_t transpose, double* scores, std::int32_t* boxes) noexcept {
    if (m < 0 || side <= 0 || side > h || side > w || h >= std::numeric_limits<int>::max()
        || w >= std::numeric_limits<int>::max() || (transpose != 0 && transpose != 1)) return 1;
    if (m == 0) return 0;
    if (!values || !scores || !boxes) return 1;
    const auto plane = std::size_t(h)*w;
    int status = 0;
#if defined(_OPENMP) && _OPENMP >= 201107
#pragma omp parallel for schedule(static) reduction(max:status) if(m>1)
#endif
    for (int i=0; i<m; ++i) {
        try {
            const int rc = solve(values + i*plane, h,w,side,transpose != 0,
                                 scores[i],boxes + std::size_t(i)*4);
            status = std::max(status,rc);
        } catch (const std::bad_alloc&) {
            status = std::max(status,3);
        } catch (...) {
            status = 4;
        }
    }
    return status;
}
