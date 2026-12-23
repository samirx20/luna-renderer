// material_table.h standalone: a long random run of materials added, changed and removed leaves tables in which every
// material reads exactly what it reads in tables made whole, and one edit changes that material's bytes alone.
// cmake -DHDRT_BUILD_TESTS=ON ... && ctest
#include "material_table.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

using namespace rostrum_mat;

namespace {
int failures = 0;
void check(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

uint32_t seed = 12345;
uint32_t below(uint32_t n)
{
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed % n;
}

Lowered make(uint32_t maxNodes)
{
    Lowered l;
    l.gpu.base_color_alpha[0] = float(below(1000));
    uint32_t const surf = below(maxNodes), bump = below(4), data = below(6);
    for (uint32_t i = 0; i < data * 4; ++i) l.data.push_back(float(below(1000)));
    for (uint32_t i = 0; i < surf + bump; ++i) {
        RtSvmNode n{};
        n.op[0] = 1 + below(30);
        bool const reads = data && below(3) == 0;
        n.op[3] = reads ? below(data) : below(1000);
        l.nodes.push_back(n);
        l.readsData.push_back(reads);
    }
    l.gpu.svm_span[1] = surf;
    l.gpu.svm_span[2] = surf;
    l.gpu.svm_span[3] = bump;
    if (data && below(2)) l.gpu.udim_tables[3] = 1 + below(data);
    return l;
}

// What the shaders read of a material: its values, its programs, and the data its nodes and tables point at
std::vector<float> seen(Table const &t, Place const &p, Lowered const &l)
{
    RtGpuMaterial g = t.materials[p.index];
    std::vector<float> out;
    auto const f4 = [&](uint32_t at) { out.insert(out.end(), &t.data[size_t(at) * 4], &t.data[size_t(at) * 4] + 4); };
    for (int prog = 0; prog < 2; ++prog) {
        for (uint32_t i = 0; i < g.svm_span[prog * 2 + 1]; ++i) {
            RtSvmNode const &n = t.nodes[g.svm_span[prog * 2] + i];
            out.push_back(float(n.op[0]));
            size_t const own = (prog ? l.gpu.svm_span[2] : 0u) + i;
            if (l.readsData[own]) f4(n.op[3]);
            else out.push_back(float(n.op[3]));
        }
    }
    if (g.udim_tables[3]) f4(g.udim_tables[3] - 1);
    out.push_back(g.base_color_alpha[0]);
    out.push_back(float(g.svm_span[1]));
    out.push_back(float(g.svm_span[3]));
    return out;
}

struct Held {
    Lowered l;
    Place p;
};

template <class T> size_t differing(std::vector<T> const &a, std::vector<T> const &b)
{
    size_t n = a.size() > b.size() ? a.size() - b.size() : b.size() - a.size();
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}
}  // namespace

int main()
{
    RtGpuMaterial fallback{};
    fallback.base_color_alpha[0] = 0.6f;
    Table t(fallback);
    std::map<uint32_t, Held> held;
    uint32_t next = 0;
    for (int step = 0; step < 3000; ++step) {
        uint32_t const what = below(10);
        if (what < 4 || held.empty()) {
            Held &h = held[next++];
            h.l = make(20);
            t.Put(h.p, h.l);
        } else {
            auto it = std::next(held.begin(), below(uint32_t(held.size())));
            if (what < 7) {
                uint32_t const slot = it->second.p.index;
                it->second.l = make(step % 500 == 0 ? 6000 : 20);
                t.Put(it->second.p, it->second.l);
                check(it->second.p.index == slot, "a changed material keeps its slot");
            } else {
                t.Drop(it->second.p);
                held.erase(it);
            }
        }
        if (t.Sparse()) {
            t.Unpack();
            for (auto &[id, h] : held) Table::Unplace(h.p);
            for (auto &[id, h] : held) t.Put(h.p, h.l);
            check(!t.Sparse(), "packed again");
        }
        if (step % 10) continue;
        Table fresh(fallback);
        std::vector<uint8_t> slots(t.materials.size(), 0), used(t.nodes.size(), 0);
        for (auto const &[id, h] : held) {
            Place p;
            fresh.Put(p, h.l);
            check(seen(t, h.p, h.l) == seen(fresh, p, h.l), "a material reads what it reads in tables made whole");
            check(h.p.index > 0 && !slots[h.p.index]++, "a slot of its own");
            for (uint32_t i = 0; i < h.p.nodeLen; ++i) check(!used[h.p.nodeAt + i]++, "a program of its own");
        }
        for (size_t i = 0; i < used.size(); ++i) check(used[i] || t.nodes[i].op[0] == 0, "a gap holds no node");
        for (size_t i = 0; i < slots.size(); ++i)
            check(slots[i] || t.materials[i].base_color_alpha[0] == 0.6f, "a free slot holds the default material");
    }

    // 3,000 materials: what one edit changes in the tables
    Table big(fallback);
    std::vector<Held> all(3000);
    for (Held &h : all) big.Put(h.p, h.l = make(20));
    Table was = big;
    auto const cost = [&](size_t mats, size_t nodes, const char *what) {
        check(differing(was.materials, big.materials) <= mats && differing(was.nodes, big.nodes) <= nodes, what);
        was = big;
    };
    all[7].l.gpu.base_color_alpha[0] = -1.0f;
    big.Put(all[7].p, all[7].l);
    cost(1, 0, "a colour: one material");
    size_t const len = all[70].l.nodes.size();
    big.Drop(all[70].p);
    cost(1, len, "a removed material: itself");
    big.Put(all[70].p, all[70].l);
    cost(1, len, "put back: itself");
    Held extra;
    extra.l = make(20);
    big.Put(extra.p, extra.l);
    cost(1, extra.l.nodes.size(), "an added material: itself");
    if (failures) return EXIT_FAILURE;
    std::printf("material_table_test: ok\n");
    return EXIT_SUCCESS;
}
