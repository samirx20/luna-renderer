// What a mesh wears a corner (its UV sets past the first, its own values) slid with a drag's amount (engine slide.rs): each
// row's value at the press and what a unit of the amount adds to it lie here from the press on, a move sends one number,
// and the values are written where Attribute nodes and the second UV set are read (gAttrData, gUv1).

struct SlidePush {
    uint count;   // the vertices that go
    uint first;   // the mesh's first element of this value in gTo
    uint stride;  // words an element there: 4 in gAttrData, 2 in gUv1
    uint values;  // this value's first row in gValues
    float far;    // the drag's amount
};
[[vk::push_constant]] ConstantBuffer<SlidePush> gPush;

[[vk::binding(0, 0)]] StructuredBuffer<uint2> gGoes;     // a vertex that goes, the row it stands for
[[vk::binding(1, 0)]] StructuredBuffer<float4> gValues;  // a row: at the press, and what a unit adds
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gTo;

[shader("compute")]
[numthreads(64, 1, 1)]
void csSlide(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.count) return;
    uint2 go = gGoes[tid.x];
    uint row = gPush.values + go.y * 2u, at = (gPush.first + go.x) * gPush.stride;
    float4 now = gValues[row] + gValues[row + 1u] * gPush.far;
    for (uint k = 0u; k < gPush.stride; ++k) gTo[at + k] = asuint(now[k]);
}
