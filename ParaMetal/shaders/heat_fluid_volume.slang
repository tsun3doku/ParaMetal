static const uint InvalidFragment = 0xFFFFFFFFu;
static const uint SolidFragment   = 0xFFFFFFFEu;
static const float InvalidTemperature = -1e30f;
static const float SolidTemperature   = -2e30f;

[[vk::binding(0, 0)]] StructuredBuffer<uint> fragmentIdGrid;
[[vk::binding(1, 0)]] StructuredBuffer<uint> fragmentToThermalNode;
[[vk::binding(2, 0)]] StructuredBuffer<float> temperatureSource;
[[vk::binding(3, 0)]] RWTexture3D<float> temperatureVolume;

[shader("compute")]
[numthreads(8, 8, 8)]
void main(uint3 id : SV_DispatchThreadID) {
    uint3 dim;
    temperatureVolume.GetDimensions(dim.x, dim.y, dim.z);
    if (any(id >= dim)) return;
    uint index = id.x + id.y * dim.x + id.z * dim.x * dim.y;
    uint fragment = fragmentIdGrid[index];
    if (fragment == SolidFragment) { temperatureVolume[id] = SolidTemperature; return; }
    if (fragment == InvalidFragment) { temperatureVolume[id] = InvalidTemperature; return; }
    uint node = fragmentToThermalNode[fragment];
    temperatureVolume[id] = (node != 0xFFFFFFFFu) ? temperatureSource[node] : InvalidTemperature;
}
