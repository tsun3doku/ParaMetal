struct UBO { float4x4 model; float4x4 view; float4x4 proj; float3 color; };
[[vk::binding(0,0)]] ConstantBuffer<UBO> ubo;
struct VI { [[vk::location(0)]] float3 position : POSITION; [[vk::location(1)]] float3 color : COLOR0; };
struct VO { float4 position : SV_Position; [[vk::location(0)]] float3 color : COLOR0; };
[shader("vertex")] VO vsMain(VI i) { VO o; float4 p=float4(i.position,1); o.position=mul(ubo.proj,mul(ubo.view,mul(ubo.model,p))); o.color=i.color; return o; }
[shader("fragment")] float4 fsMain(VO i) : SV_Target { return float4(i.color,1); }
