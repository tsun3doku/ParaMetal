#pragma once

#include <cstdint>
#include <cstddef>

#include <glm/glm.hpp>

#include "../cuda/GMLS.cuh"

namespace heat {

struct SurfacePoint {
    glm::vec3 position;
    float temperatureC;
    glm::vec3 normal;
    float vertexArea;
    glm::vec4 color;
};

struct HeatModelPushConstant {
    uint32_t elementCount;
    float metersPerUnit;
};
static_assert(sizeof(HeatModelPushConstant) == 8);


struct GMLSSurfaceStencil {
    uint32_t valueWeightOffset;
    uint32_t valueWeightCount;
    uint32_t gradientWeightOffset;
    uint32_t gradientWeightCount;
};
static_assert(sizeof(GMLSSurfaceStencil) == 16, "GMLSSurfaceStencil must match GPU stride");

struct AdvectionFace {
    uint32_t nodeA = 0;
    uint32_t nodeB = 0;
};
static_assert(sizeof(AdvectionFace) == 8, "AdvectionFace must match GPU stride");

struct AdvectionBoundaryFace {
    uint32_t node = 0;
    uint32_t conditionIndex = UINT32_MAX;
};
static_assert(sizeof(AdvectionBoundaryFace) == 8, "AdvectionBoundaryFace must match GPU stride");

}

