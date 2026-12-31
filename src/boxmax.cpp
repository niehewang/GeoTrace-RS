// Weighted all-true rectangles, one independent scan per model.
// g++ -O3 -std=c++17 -fPIC -shared src/boxmax.cpp -o src/boxmax_native.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

namespace {
using Box = std::array<std::int32_t, 4>;  // top, left, bottom (exclusive), right (exclusive)
using Real = long double;
constexpr Real tolerance = static_cast<Real>(1e-8);
struct Bar { int left, height; };

// At each bottom edge, the increasing stack merges equal-height plateaus.
// Popping a bar emits its widest interval at that height.
template <class Visit>
void scan(const std::uint8_t* mask, int h, int w, int side,
          std::vector<int>& heights, std::vector<Bar>& stack, Visit visit) {
    std::fill(heights.begin(), heights.end(), 0);
    for (int y = 0; y < h; ++y) {
        stack.clear();
        const auto* row = mask + std::size_t(y) * w;
        for (int x = 0; x <= w; ++x) {
            int level = 0;
            if (x < w) {
                level = row[x] ? heights[x] + 1 : 0;
                heights[x] = level;
            }
            int left = x;
            while (!stack.empty() && stack.back().height > level) {
                const Bar old = stack.back();
                stack.pop_back();
                left = old.left;
                if (old.height >= side && x - left >= side)
                    visit(Box{y + 1 - old.height, left, y + 1, x});
            }
            if (level && (stack.empty() || stack.back().height < level))
                stack.push_back(Bar{left, level});
        }
    }
}
}  // namespace

#if defined(_WIN32)
#define BOXMAX_EXPORT __declspec(dllexport)
#else
#define BOXMAX_EXPORT __attribute__((visibility("default")))
#endif

// C-contiguous arrays. shared=1 uses the same H x W weights for every model.
// The Python adapter validates shapes, finite nonnegative weights and strides.
extern "C" BOXMAX_EXPORT int boxmax_best(
    const std::uint8_t* match, const double* weights, std::int32_t m,
    std::int32_t h, std::int32_t w, std::int32_t shared, std::int32_t side,
    double* scores, std::int32_t* outer, std::int32_t* core) noexcept {
    if (m < 0 || h < 0 || w < 0 || side <= 0 || (shared != 0 && shared != 1)
        || w == std::numeric_limits<int>::max()) return 1;
    if (m == 0) return 0;
    if (!scores || !outer || !core) return 1;
    std::fill_n(scores, m, 0.0);
    std::fill_n(outer, std::size_t(m) * 4, 0);
    std::fill_n(core, std::size_t(m) * 4, 0);
    if (side > h || side > w) return 0;
    if (!match || !weights) return 1;
    const std::size_t stride = std::size_t(w) + 1;
    const std::size_t plane = std::size_t(h) * w;
    try {
        std::vector<Real> prefix((std::size_t(h) + 1) * stride, 0);
        std::vector<std::int64_t> counts(prefix.size(), 0);
        std::vector<int> heights(w);
        std::vector<Bar> stack;
        stack.reserve(w);
        for (int i = 0; i < m; ++i) {
            const auto* mask = match + i * plane;
            const auto* value = weights + (shared ? 0 : i * plane);
            // Outside the mask, a weight never contributes to a feasible box.
            for (int y = 0; y < h; ++y) {
                const std::size_t base = std::size_t(y) * w;
                const std::size_t prev = std::size_t(y) * stride;
                Real run = 0;
                std::int64_t positive = 0;
                for (int x = 0; x < w; ++x) {
                    if (mask[base + x]) {
                        run += value[base + x];
                        positive += value[base + x] > 0;
                    }
                    prefix[prev + stride + x + 1] = prefix[prev + x + 1] + run;
                    counts[prev + stride + x + 1] = counts[prev + x + 1] + positive;
                }
            }
            if (!std::isfinite(prefix.back())) return 2;
            if (prefix.back() == 0) continue;
            const auto sum = [&](const Box& b) {
                const auto t = std::size_t(b[0]) * stride;
                const auto u = std::size_t(b[2]) * stride;
                // Subtracting rounded prefixes can make an empty support look positive.
                if (counts[u+b[3]] - counts[u+b[1]]
                    == counts[t+b[3]] - counts[t+b[1]]) return Real(0);
                return (prefix[u+b[3]] - prefix[u+b[1]])
                     - (prefix[t+b[3]] - prefix[t+b[1]]);
            };
            Real peak = 0;
            scan(mask,h,w,side,heights,stack,[&](const Box& b) {
                peak = std::max(peak, sum(b));
            });
            if (peak == 0) continue;
            if (peak > std::numeric_limits<double>::max()) return 2;
            // Compare against a fixed peak. Pairwise approximate ties are not transitive.
            Box selected{};
            std::int64_t area = 0;
            scan(mask,h,w,side,heights,stack,[&](const Box& b) {
                const auto a = std::int64_t(b[2] - b[0]) * (b[3] - b[1]);
                if (a < area || (a == area && !(b < selected))) return;
                const Real score = sum(b);
                if (score > 0 && peak - score <= tolerance) {
                    selected = b;
                    area = a;
                }
            });
            Box tight{h,w,0,0};
            for (int y = selected[0]; y < selected[2]; ++y) {
                const auto base = std::size_t(y) * w;
                for (int x = selected[1]; x < selected[3]; ++x) {
                    if (value[base + x] > 0) {
                        tight[0] = std::min(tight[0], y);
                        tight[1] = std::min(tight[1], x);
                        tight[2] = y + 1;
                        tight[3] = std::max(tight[3], x + 1);
                    }
                }
            }
            scores[i] = static_cast<double>(peak);
            std::copy(selected.begin(),selected.end(),outer + std::size_t(i)*4);
            std::copy(tight.begin(),tight.end(),core + std::size_t(i)*4);
        }
    } catch (const std::bad_alloc&) {
        return 3;
    } catch (...) {
        return 4;
    }
    return 0;
}
