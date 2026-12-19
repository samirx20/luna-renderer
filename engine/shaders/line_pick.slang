// Luna Raster's pick target, w channel, while the Line Style is on (line_style.rs pack_line_w; raster.slang writes it,
// line_style.slang and raster.slang's fsDecal read it). Off, w holds the smooth normal at 16:16 (packDecalNormal).
// On: bits 0..19 the normal octahedral 10:10 (each 1..1023; 0 = no normal), bits 20..31 the material + 1 (wrapping
// past 4094; 0 = none).

static const uint LINE_W_NORMAL_MASK = 0xFFFFFu;
static const uint LINE_W_MATERIAL_SHIFT = 20u;

uint packLineW(float3 n, bool hasNormal, uint material) {
    uint nq = 0u;
    if (hasNormal && dot(n, n) > 1e-4) {
        float3 v = n / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-20);
        float2 e = v.xy;
        if (v.z < 0.0) e = (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 1022.0)) + 1u;
        nq = q.x | (q.y << 10u);
    }
    return nq | (((material % 4095u) + 1u) << LINE_W_MATERIAL_SHIFT);
}

// packLineW's normal back (unit); false when none was written.
bool unpackLineNormal(uint w, out float3 n) {
    n = float3(0.0);
    uint q = w & LINE_W_NORMAL_MASK;
    if ((q & 0x3FFu) == 0u) return false;
    float2 e = (float2(float(q & 0x3FFu), float(q >> 10u)) - 1.0) / 1022.0 * 2.0 - 1.0;
    float3 v = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-v.z);
    v.x += v.x >= 0.0 ? -t : t;
    v.y += v.y >= 0.0 ? -t : t;
    n = normalize(v);
    return true;
}

// packLineW's material + 1 (0 = none).
uint unpackLineMaterial(uint w) {
    return w >> LINE_W_MATERIAL_SHIFT;
}
