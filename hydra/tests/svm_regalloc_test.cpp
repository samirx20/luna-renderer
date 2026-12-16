// Unit tests for svm_regalloc.h (Luna SVM register allocation). Standalone: no USD, no Vulkan.
//   cl /std:c++17 /EHsc /I.. svm_regalloc_test.cpp && svm_regalloc_test.exe      (or the HDRT_BUILD_TESTS target)
//
// The VM model below is svm.slang's: read r0..r3 (>= 48 means "constant"), then write dst0 / dst1 (>= 48 = none).
// Each toy op computes res0 = c + sum(inputs), res1 = 2 * res0.
#include "svm_regalloc.h"

#include <cstdio>
#include <map>
#include <vector>

using namespace rostrum_svm;

static int g_fail = 0;
#define CHECK(c)                                                                      \
    do {                                                                              \
        if (!(c)) {                                                                   \
            std::fprintf(stderr, "%s:%d CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                                 \
        }                                                                             \
    } while (0)

struct Prog {
    std::vector<VInsn> insn;
    std::vector<float> c;
    VReg next = 0;

    VReg Op(std::initializer_list<VReg> srcs, float k, bool secondOut = false, VReg *second = nullptr)
    {
        VInsn v;
        v.dst[0] = next++;
        if (secondOut) {
            v.dst[1] = next++;
            if (second) *second = v.dst[1];
        }
        int i = 0;
        for (VReg s : srcs) v.src[size_t(i++)] = s;
        insn.push_back(v);
        c.push_back(k);
        return v.dst[0];
    }
    void Sink(VReg s)  // SET_BSDF-like: reads, writes nothing
    {
        VInsn v;
        v.src[0] = s;
        insn.push_back(v);
        c.push_back(0.0f);
    }
};

// res0 of every instruction with unlimited virtual registers (the reference).
static std::vector<float> RunVirtual(Prog const &p)
{
    std::map<VReg, float> regs;
    std::vector<float> out;
    for (size_t i = 0; i < p.insn.size(); ++i) {
        float sum = p.c[i];
        for (VReg s : p.insn[i].src)
            if (s != kNoReg) sum += regs.count(s) ? regs[s] : 0.0f;
        if (p.insn[i].dst[0] != kNoReg) regs[p.insn[i].dst[0]] = sum;
        if (p.insn[i].dst[1] != kNoReg) regs[p.insn[i].dst[1]] = sum * 2.0f;
        out.push_back(sum);
    }
    return out;
}

// The same program on svm.slang's 48 physical registers after allocation.
static std::vector<float> RunPhysical(Prog const &p, std::vector<PInsn> const &phys)
{
    float reg[kPhysRegs] = {};
    std::vector<float> out;
    for (size_t i = 0; i < p.insn.size(); ++i) {
        float sum = p.c[i];
        for (int k = 0; k < 4; ++k) {
            uint32_t r = (phys[i].opZ >> (8 * k)) & 0xFFu;
            if (r < kPhysRegs) sum += reg[r];
        }
        uint32_t d0 = phys[i].opY & 0xFFu, d1 = (phys[i].opY >> 8) & 0xFFu;
        if (d0 < kPhysRegs) reg[d0] = sum;
        if (d1 < kPhysRegs) reg[d1] = sum * 2.0f;
        out.push_back(sum);
    }
    return out;
}

static bool SameResults(Prog const &p)
{
    std::vector<PInsn> phys;
    if (!AllocateRegisters(p.insn, phys)) return false;
    std::vector<float> a = RunVirtual(p), b = RunPhysical(p, phys);
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) return false;
    return true;
}

// The Formula shape that broke: hundreds of values, each read soon after it is made. Must fit in 48 and be exact.
static void TestLongChainFits()
{
    Prog p;
    VReg acc = p.Op({}, 1.0f);
    for (int i = 0; i < 300; ++i) {
        VReg k = p.Op({}, float(i % 7));
        VReg dead2 = kNoReg;
        VReg n = p.Op({k, acc}, 0.25f, true, &dead2);  // noise-like: two outputs, the second never read
        acc = p.Op({n, acc}, -0.5f);
    }
    p.Sink(acc);
    CHECK(p.next > 48);
    CHECK(SameResults(p));
}

// Two noise() calls whose results stay live across a long middle section (the amalfi.py pattern).
static void TestValuesLiveAcrossLongSpan()
{
    Prog p;
    VReg uv = p.Op({}, 0.3f);
    VReg n1 = p.Op({uv}, 1.0f, true);
    VReg chain = p.Op({uv}, 2.0f);
    for (int i = 0; i < 100; ++i) chain = p.Op({chain}, float(i));
    VReg n2 = p.Op({uv}, 3.0f, true);
    VReg mixed = p.Op({n1, n2, chain}, 0.0f);
    p.Sink(mixed);
    CHECK(SameResults(p));
}

// A value used by a later program part must not be overwritten by the regs freed in between (old Bump-reset bug).
static void TestFactorSurvivesSecondClosure()
{
    Prog p;
    VReg fac = p.Op({}, 0.7f);
    VReg a = p.Op({}, 1.0f);
    for (int i = 0; i < 60; ++i) a = p.Op({a}, 1.0f);  // closure 1: many short-lived values
    p.Sink(a);
    VReg b = p.Op({}, 2.0f);
    for (int i = 0; i < 60; ++i) b = p.Op({b}, 1.0f);  // closure 2
    p.Sink(b);
    VReg mix = p.Op({fac}, 0.0f);
    p.Sink(mix);
    CHECK(SameResults(p));
}

// More than 48 values all live at once cannot be allocated: refuse (never draw wrong).
static void TestTooManyLiveRefused()
{
    Prog p;
    std::vector<VReg> live;
    for (int i = 0; i < 52; ++i) live.push_back(p.Op({}, float(i)));
    VReg s = live[0];
    for (size_t i = 1; i < live.size(); ++i) s = p.Op({s, live[i]}, 0.0f);
    p.Sink(s);
    std::vector<PInsn> phys;
    CHECK(!AllocateRegisters(p.insn, phys));
}

// Exactly 48 live values fit.
static void TestExactly48Fit()
{
    Prog p;
    std::vector<VReg> live;
    for (int i = 0; i < 48; ++i) live.push_back(p.Op({}, float(i)));
    VReg s = p.Op({live[0], live[1]}, 0.0f);  // reuses one of the two freed registers
    for (size_t i = 2; i < live.size(); ++i) s = p.Op({s, live[i]}, 0.0f);
    p.Sink(s);
    CHECK(SameResults(p));
}

// Dead outputs get no register; all-constant inputs stay 0xFF; the last op's res0 is still computed.
static void TestDeadAndConstEncoding()
{
    Prog p;
    p.Op({}, 5.0f);  // never read
    std::vector<PInsn> phys;
    CHECK(AllocateRegisters(p.insn, phys));
    CHECK(phys.size() == 1);
    CHECK((phys[0].opY & 0xFFu) == kPhysNone);
    CHECK(phys[0].opZ == 0xFFFFFFFFu);
}

// Same value read in two slots of one instruction, and as the input of the op that reuses its register.
static void TestSameValueTwiceAndInPlaceReuse()
{
    Prog p;
    VReg a = p.Op({}, 2.0f);
    VReg b = p.Op({a, a}, 1.0f);  // a's last use: b may take a's register
    VReg c = p.Op({b, b, b}, 0.0f);
    p.Sink(c);
    CHECK(SameResults(p));
    std::vector<PInsn> phys;
    CHECK(AllocateRegisters(p.insn, phys));
    CHECK((phys[1].opY & 0xFFu) == (phys[1].opZ & 0xFFu));  // in-place: read-before-write makes this safe
}

// A read of a value this program never wrote (a stale cache entry from another program) reads as "constant".
static void TestUndefinedReadIsConstant()
{
    Prog p;
    VInsn v;
    v.dst[0] = 7;
    v.src[0] = 3;  // never defined
    p.insn.push_back(v);
    p.c.push_back(1.0f);
    p.Sink(7);
    std::vector<PInsn> phys;
    CHECK(AllocateRegisters(p.insn, phys));
    CHECK((phys[0].opZ & 0xFFu) == kPhysNone);
}

static void TestEmpty()
{
    std::vector<VInsn> none;
    std::vector<PInsn> phys;
    CHECK(AllocateRegisters(none, phys));
    CHECK(phys.empty());
}

int main()
{
    TestLongChainFits();
    TestValuesLiveAcrossLongSpan();
    TestFactorSurvivesSecondClosure();
    TestTooManyLiveRefused();
    TestExactly48Fit();
    TestDeadAndConstEncoding();
    TestSameValueTwiceAndInPlaceReuse();
    TestUndefinedReadIsConstant();
    TestEmpty();
    if (g_fail) {
        std::fprintf(stderr, "svm_regalloc_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("svm_regalloc_test: all passed\n");
    return 0;
}
