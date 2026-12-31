// Single-threaded categorical fuzzy location similarity. See fuzzy_map.py.
// g++ -O3 -std=c++17 -fPIC -shared tools/fuzzy_map.cpp -o tools/libfuzzy_map.so
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

#ifdef _WIN32
#define FUZZY_EXPORT __declspec(dllexport)
#else
#define FUZZY_EXPORT __attribute__((visibility("default")))
#endif

namespace {
using U8 = std::uint8_t;
using I32 = std::int32_t;
using Size = std::size_t;
constexpr U8 outside = 255;
constexpr int radius = 4;
constexpr int offsets = 48;  // integer Euclidean disk of radius 4 minus the origin

struct Disk {
    std::array<std::ptrdiff_t, offsets> delta{};
    std::array<double, offsets> weight{};
    explicit Disk(std::ptrdiff_t stride) {
        Size j = 0;
        for (int squared = 1; squared <= radius*radius; ++squared) {
            const double w = std::exp2(-0.5 * std::sqrt(static_cast<double>(squared)));
            for (int dy = -radius; dy <= radius; ++dy) {
                for (int dx = -radius; dx <= radius; ++dx) {
                    if (dy*dy + dx*dx != squared) continue;
                    delta[j] = dy*stride + dx;
                    weight[j++] = w;
                }
            }
        }
    }
};

// Source and product are different arrays. Their neighbourhoods are not
// intersected: a match on each side can occur at two different offsets.
inline double similarity(const U8* a, const U8* b, const Disk& disk) {
    const U8 first = *a, second = *b;
    if (first == second) return 1.;
    unsigned hits = 0;
    for (int j = 0; j < offsets; ++j) {
        const auto d = disk.delta[j];
        hits |= static_cast<unsigned>(b[d] == first);
        hits |= static_cast<unsigned>(a[d] == second) << 1;
        // The larger of the two nearest distances gives the smaller weight.
        if (hits == 3) return disk.weight[j];
    }
    return 0.;
}
}  // namespace

// With output_maps != nullptr, write the full M x H x W field. Otherwise
// return M x N means over the requested half-open rectangles. Both paths
// compute each cell on the complete padded image, never on cropped windows.
extern "C" FUZZY_EXPORT int hagen_map_v1(
    const U8* bank, const U8* product, I32 models, I32 height, I32 width,
    const I32* windows, I32 count, double* output_maps, double* means) noexcept {
    if (!bank || !product || models < 1 || height < 1 || width < 1 || count < 0)
        return 1;
    if (!output_maps && (!windows || !means || count == 0)) return 1;
    const Size h = height, w = width, m = models, n = count;
    if (h*w > static_cast<Size>(std::numeric_limits<I32>::max())) return 1;
    for (Size i = 0; i < n; ++i) {
        if (!windows) return 1;
        const auto* p = windows+4*i;
        if (p[0]<0 || p[1]<0 || p[2]<=p[0] || p[3]<=p[1] ||
            p[2]>height || p[3]>width) return 1;
    }
    const Size stride = w + 2*radius, padded = (h+2*radius)*stride;
    try {
        const Disk disk(static_cast<std::ptrdiff_t>(stride));
        std::vector<U8> f(padded, outside), g(padded, outside);
        std::vector<long double> integral(output_maps ? 0 : (h+1)*(w+1), 0.L);
        const auto copy_image = [&](const U8* image, U8* dest) {
            for (Size y = 0; y < h; ++y)
                std::copy_n(image+y*w, w, dest+(y+radius)*stride+radius);
        };
        copy_image(product, g.data());
        for (Size j = 0; j < m; ++j) {
            copy_image(bank+j*h*w, f.data());
            for (Size y = 0; y < h; ++y) {
                const Size start = (y+radius)*stride+radius;
                const U8* a = f.data()+start;
                const U8* b = g.data()+start;
                if (output_maps) {
                    auto* dest = output_maps + (j*h+y)*w;
                    for (Size x = 0; x < w; ++x) dest[x] = similarity(a+x, b+x, disk);
                } else {
                    long double row = 0.L;
                    const Size prev = y*(w+1);
                    for (Size x = 0; x < w; ++x) {
                        row += similarity(a+x, b+x, disk);
                        integral[prev+w+2+x] = integral[prev+x+1] + row;
                    }
                }
            }
            if (output_maps) continue;
            for (Size i = 0; i < n; ++i) {
                const auto* q = windows+4*i;
                const Size t = q[0], l = q[1], bottom = q[2], r = q[3];
                const auto* hi = integral.data() + bottom*(w+1);
                const auto* lo = integral.data() + t*(w+1);
                const auto sum = (hi[r]-hi[l]) - (lo[r]-lo[l]);
                const auto value = sum / ((bottom-t)*(r-l));
                means[j*n+i] = static_cast<double>(std::clamp(value, 0.L, 1.L));
            }
        }
    } catch (const std::bad_alloc&) {
        return 2;
    } catch (...) {
        return 3;
    }
    return 0;
}
