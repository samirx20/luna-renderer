// The pick texel the Line Style's pass reads (line_style.slang), shared by raster.slang (which writes it, and whose
// decals read w) and line_pack.slang (which writes it from the path tracer's own passes):
//   x = object id (GpuInstance.objectId, tags included; 0xFFFFFFFF = nothing there);
//   z = material + 1 (0 = none): only while the Line Style's pass runs on the frame (raster.slang's z is the triangle
//       otherwise; a lined frame is never read back as a pick: raster.rs pick_reusable);
//   w = the smooth shading normal, octahedral 16:16 (packDecalNormal; 0 = none), the decals' own format, unchanged.

// The smooth shading normal (unit, world): octahedral, each of the two coordinates as 1..65535 (16 bits), so 0 is
// never a normal and means "none".
uint packDecalNormal(float3 n) {
    float3 v = n / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-20);
    float2 e = v.xy;
    if (v.z < 0.0) e = (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
    uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 65534.0)) + 1u;
    return q.x | (q.y << 16u);
}

// packDecalNormal's normal back; false for 0 (none).
bool unpackDecalNormal(uint w, out float3 n) {
    n = float3(0.0);
    if (w == 0u) return false;
    float2 e = (float2(float(w & 0xFFFFu), float(w >> 16u)) - 1.0) / 65534.0 * 2.0 - 1.0;
    float3 v = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-v.z);
    v.x += v.x >= 0.0 ? -t : t;
    v.y += v.y >= 0.0 ? -t : t;
    n = normalize(v);
    return true;
}
