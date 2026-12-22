#include "palette_lut.slang"

struct SliceUniformBufferObject { float4x4 model; float4x4 view; float4x4 proj; float4 color; };
struct SlicePushConstants {
    int4 viewport; float4 plane; float4 range; uint4 options;
};
struct GMLSValueWeight {
    uint cellIndex;
    float weight;
};
[[vk::binding(0, 0)]] ConstantBuffer<SliceUniformBufferObject> ubo;
[[vk::binding(1, 0)]] StructuredBuffer<float4> velocity;
[[vk::binding(2, 0)]] Sampler2D infernoLut;
[[vk::binding(3, 0)]] Sampler2D viridisLut;
[[vk::binding(4, 0)]] Sampler2D inferno2Lut;
[[vk::binding(5, 0)]] Sampler2D parulaLut;
[[vk::binding(6, 0)]] Sampler2D turboLut;
[[vk::binding(7, 0)]] StructuredBuffer<uint> vertexNodeOffsets;
[[vk::binding(8, 0)]] StructuredBuffer<GMLSValueWeight> vertexWeights;
[[vk::push_constant]] ConstantBuffer<SlicePushConstants> pc;

struct MeshVertex {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] uint vertexId : VERTEX_ID;
};
struct FillVertexOut {
    float4 position : SV_Position;
    [[vk::location(0)]] float3 velocity;
    [[vk::location(1)]] float forwardDepth;
};
[shader("vertex")]
FillVertexOut vsMain(MeshVertex input) {
    const float4 viewPosition = mul(ubo.view, mul(ubo.model, float4(input.position, 1.0f)));
    FillVertexOut output;
    output.position = mul(ubo.proj, viewPosition);
    output.forwardDepth = -viewPosition.z;

    float3 velocitySum = float3(0.0f);
    const uint begin = vertexNodeOffsets[input.vertexId];
    const uint end = vertexNodeOffsets[input.vertexId + 1u];
    for (uint i = begin; i < end; ++i) {
        velocitySum += vertexWeights[i].weight * velocity[vertexWeights[i].cellIndex].xyz;
    }
    output.velocity = velocitySum;
    return output;
}
float3 sliceColor(float speed) {
    return velocityColor(infernoLut, viridisLut, inferno2Lut, parulaLut, turboLut,
                         speed, pc.options.y, pc.range.x, pc.range.y);
}
[shader("fragment")]
float4 fsMain(FillVertexOut input) : SV_Target {
    if (pc.range.z > 0.0f && input.forwardDepth < pc.range.z) discard;
    return float4(sliceColor(length(input.velocity)), 1.0f);
}
