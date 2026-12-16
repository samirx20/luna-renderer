// Luna SVM register allocation: the material compiler (material.cpp SvmCompiler) names every value with its own
// virtual register; this maps them onto the shader's 48 physical registers (svm.slang SVM_REG_COUNT) by liveness.
//
// Before, the compiler handed out registers 0..47 in order and then wrapped onto 32..47 while those still held live
// values, so any graph needing more than 48 values (a Formula with two noise()/fbm() calls, a long `let` chain) had
// its intermediates silently overwritten and rendered grey / white / black with no error. A Bump also reset the
// counter to 0 mid-program, so a Mix Shader's factor could be overwritten by its second closure.
//
// Pure C++ (no USD), so it is unit tested on its own: tests/svm_regalloc_test.cpp.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace rostrum_svm {

using VReg = uint16_t;                     // a virtual register (unique per compiled value)
constexpr VReg kNoReg = 0xFFFF;            // no register: the op's constant (p0 / p1) is used instead
constexpr uint32_t kPhysRegs = 48;         // svm.slang SVM_REG_COUNT
constexpr uint32_t kPhysNone = 0xFF;       // >= SVM_REG_COUNT in the shader: "constant" / "don't write"

// One instruction's registers before allocation: two outputs, four inputs (svm.slang reads exactly these).
struct VInsn {
    VReg dst[2] = {kNoReg, kNoReg};
    std::array<VReg, 4> src = {kNoReg, kNoReg, kNoReg, kNoReg};
};

// One instruction's physical registers: op.y = dst0 | dst1 << 8, op.z = src0 | src1 << 8 | src2 << 16 | src3 << 24.
struct PInsn {
    uint32_t opY = kPhysNone | (kPhysNone << 8);
    uint32_t opZ = 0xFFFFFFFFu;
};

// Linear-scan allocation of one straight-line program. Every source is read before either destination is written
// (svm.slang computes res0/res1, then stores), so a register whose last read is instruction i may be the
// destination of instruction i. A value never read later gets no register (the VM still returns the last op's
// res0, which evalSvmBumpNormal relies on). A read of a value this program never wrote becomes "constant".
// Returns false when more than kPhysRegs values are live at once (the caller then drops the program, loudly).
inline bool AllocateRegisters(std::vector<VInsn> const &prog, std::vector<PInsn> &out)
{
    out.assign(prog.size(), PInsn{});
    VReg maxV = 0;
    bool any = false;
    for (VInsn const &in : prog) {
        for (VReg d : in.dst)
            if (d != kNoReg) { maxV = d > maxV ? d : maxV; any = true; }
        for (VReg s : in.src)
            if (s != kNoReg) { maxV = s > maxV ? s : maxV; any = true; }
    }
    if (!any) return true;

    size_t const n = size_t(maxV) + 1;
    std::vector<int64_t> lastUse(n, -1);
    std::vector<uint8_t> defined(n, 0);
    for (size_t i = 0; i < prog.size(); ++i)
        for (VReg s : prog[i].src)
            if (s != kNoReg) lastUse[s] = int64_t(i);

    std::vector<uint32_t> phys(n, kPhysNone);
    std::vector<uint8_t> busy(kPhysRegs, 0);

    auto take = [&]() -> uint32_t {
        for (uint32_t r = 0; r < kPhysRegs; ++r)
            if (!busy[r]) { busy[r] = 1; return r; }
        return kPhysNone;
    };

    for (size_t i = 0; i < prog.size(); ++i) {
        VInsn const &in = prog[i];
        uint32_t s[4];
        for (int k = 0; k < 4; ++k) {
            VReg v = in.src[k];
            s[k] = (v != kNoReg && defined[v]) ? phys[v] : kPhysNone;
        }
        // Free registers read for the last time here (a value read by two slots is freed twice: harmless).
        for (VReg v : in.src) {
            if (v != kNoReg && defined[v] && lastUse[v] == int64_t(i) && phys[v] != kPhysNone) {
                busy[phys[v]] = 0;
            }
        }
        uint32_t d[2] = {kPhysNone, kPhysNone};
        for (int k = 0; k < 2; ++k) {
            VReg v = in.dst[k];
            if (v == kNoReg) continue;
            if (k == 1 && v == in.dst[0]) { d[1] = d[0]; continue; }
            // A redefinition (not emitted today) keeps its register while it is still live.
            if (defined[v] && phys[v] != kPhysNone && busy[phys[v]]) { d[k] = phys[v]; continue; }
            defined[v] = 1;
            if (lastUse[v] <= int64_t(i)) { phys[v] = kPhysNone; continue; }  // never read again: no register
            uint32_t r = take();
            if (r == kPhysNone) return false;
            phys[v] = r;
            d[k] = r;
        }
        out[i].opY = d[0] | (d[1] << 8);
        out[i].opZ = s[0] | (s[1] << 8) | (s[2] << 16) | (s[3] << 24);
    }
    return true;
}

}  // namespace rostrum_svm
