#pragma once

#include <cstddef>
#include <cstdint>

#include <glm/glm.hpp>

namespace voronoi {

struct VoronoiSurfaceVertex {
    glm::vec3 position{0.0f};
    uint32_t cellId = 0xffffffffu;
};

static_assert(sizeof(VoronoiSurfaceVertex) == 16, "VoronoiSurfaceVertex must match GPU stride");
static_assert(offsetof(VoronoiSurfaceVertex, position) == 0, "VoronoiSurfaceVertex position offset mismatch");
static_assert(offsetof(VoronoiSurfaceVertex, cellId) == 12, "VoronoiSurfaceVertex cellId offset mismatch");

inline constexpr uint32_t InvalidModelId = 0xffffffffu;

struct Fragment {
    uint32_t cellId = 0;
    uint32_t ownerModelId = InvalidModelId;
    double volume = 0.0;
    glm::dvec3 centroid{0.0};
};

struct ContactCoupling {
    uint32_t faceA = 0xffffffffu;
    uint32_t fragmentA = 0xffffffffu;
    uint32_t faceB = 0xffffffffu;
    uint32_t fragmentB = 0xffffffffu;
    double couplingArea = 0.0;
};

}