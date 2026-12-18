#pragma once

#include <cstdint>

#include <cuda_runtime.h>
#include <glm/glm.hpp>

namespace cfd {

constexpr uint32_t IncidenceNegativeBit = 0x80000000u;
constexpr uint32_t IncidenceFaceMask = 0x7fffffffu;

constexpr uint32_t ErrorInvalidBoundary = 1u << 0;
constexpr uint32_t ErrorInvalidVolume = 1u << 1;
constexpr uint32_t ErrorInvalidCoefficient = 1u << 2;
constexpr uint32_t ErrorInvalidFace = 1u << 3;
constexpr uint32_t ErrorIncompatiblePressure = 1u << 4;
constexpr uint32_t ErrorInvalidOperator = 1u << 5;
constexpr uint32_t ErrorInvalidBoundaryState = 1u << 6;
constexpr uint32_t ErrorBoundaryFlux = 1u << 7;
constexpr uint32_t ErrorInvalidCellState = 1u << 8;
constexpr uint32_t ErrorCellContinuity = 1u << 9;

#if defined(__CUDACC__)
#define CFD_INCIDENCE_HD __host__ __device__
#else
#define CFD_INCIDENCE_HD
#endif

CFD_INCIDENCE_HD inline uint32_t incidenceFaceIndex(uint32_t entry) {
    return entry & IncidenceFaceMask;
}

CFD_INCIDENCE_HD inline bool incidenceIsNegative(uint32_t entry) {
    return (entry & IncidenceNegativeBit) != 0u;
}

#undef CFD_INCIDENCE_HD

struct CFDBoundaryFaceGpu {
    uint32_t cell = 0;
    uint32_t boundaryCondition = UINT32_MAX;
    glm::vec3 areaVector{0.0f};
    glm::vec3 centroid{0.0f};
    float area = 0.0f;
    float centerDistance = 0.0f;
};
static_assert(sizeof(CFDBoundaryFaceGpu) == 40, "CFDBoundaryFaceGpu must match GPU stride");

struct BoundaryConditionGpu {
    uint32_t type = 0;
    glm::vec3 velocity{0.0f};
    float pressureReference = 0.0f;
    uint32_t pad[3] = {};
};
static_assert(sizeof(BoundaryConditionGpu) == 32, "BoundaryConditionGpu must match GPU stride");

struct StreamlinePushConstants {
    glm::vec4 gridMinCellSize{0.0f};
    glm::ivec4 gridDimMaxSegments{0};
    glm::vec4 stepLengthPadding{0.0f};
    glm::uvec4 counts{0u};
    glm::vec4 domainMin{0.0f};
    glm::vec4 domainMax{0.0f};
};
static_assert(sizeof(StreamlinePushConstants) == 96, "StreamlinePushConstants must match GPU stride");

struct LineVertex {
    glm::vec4 positionSpeed{0.0f};
};
static_assert(sizeof(LineVertex) == 16, "LineVertex must match GPU stride");

struct SlicePushConstants {
    glm::ivec4 viewport{0};
    glm::uvec4 counts{0u};
    glm::vec4 plane{0.0f};
    glm::vec4 range{0.0f};
    glm::uvec4 options{0u};
};
static_assert(sizeof(SlicePushConstants) == 80, "SlicePushConstants must match GPU block");

}
