#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in uint inCellId;

layout(location = 0) out vec3 vWorldPosition;
layout(location = 1) flat out uint vCellId;

layout(binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    vec3 color;
} ubo;

void main() {
    vWorldPosition = inPosition;
    vCellId = inCellId;
    gl_Position = ubo.proj * ubo.view * vec4(inPosition, 1.0);
}
