// key_index.h standalone: cmake -DHDRT_BUILD_TESTS=ON ... && ctest (no USD, no Vulkan)
#include "key_index.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <map>

int main()
{
    using namespace rostrum_mesh;
    int failures = 0;
    auto check = [&](bool ok, const char *what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++failures;
        }
    };
    // the same numbers a map gives, first come first, from a table made far too small
    std::map<std::array<uint32_t, 8>, uint32_t> want;
    KeyIndex got(1);
    uint32_t x = 1;
    bool same = true;
    for (int i = 0; i < 200000; ++i) {
        x = x * 1664525u + 1013904223u;
        Key8 k;
        std::array<uint32_t, 8> a{};
        a[(x >> 8) % 8] = k.k[(x >> 8) % 8] = (x >> 12) % 5000;  // many equal, many a field apart
        auto const [it, isNew] = want.try_emplace(a, uint32_t(want.size()));
        got.prefetch(KeyIndex::hash(k));
        auto const [at, fresh] = i % 2 ? got.add(k) : got.add(k, KeyIndex::hash(k));
        same = same && at == it->second && fresh == isNew;
    }
    check(same, "numbered as a map numbers them");
    check(got.size() == want.size(), "as many as there are different ones");
    // a grid's corners: neighbouring floats, whose bits differ in few places
    auto const from = std::chrono::steady_clock::now();
    KeyIndex grid(1000);
    for (int pass = 0; pass < 6; ++pass)
        for (int i = 0; i < 250000; ++i) {
            float const p[2] = {float(i % 500), float(i / 500)};
            Key8 k;
            std::memcpy(k.k, p, sizeof p);
            grid.add(k);
        }
    double const ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
    std::printf("1.5 million corners, 250,000 points: %.0f ms\n", ms);
    check(grid.size() == 250000, "one a point");
    if (!failures) std::puts("key_index_test: OK");
    return failures ? 1 : 0;
}
