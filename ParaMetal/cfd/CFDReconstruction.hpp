#pragma once

#include <cstdint>

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "../cuda/CudaBuffer.cuh"
#include "CFDRuntime.hpp"

namespace cfd {

constexpr uint32_t ReconCentralNeighborLimit = 20u;
constexpr uint32_t ReconDirectionalCandidateLimit = 8u;
constexpr uint32_t ReconQuadraticUnknownCount = 9u;
constexpr uint32_t ReconLinearUnknownCount = 3u;

struct ReconCellGeometry {
    double3 centroid{0.0, 0.0, 0.0};
    double volume = 0.0;
    double h = 0.0;
    double m2[6] = {};
};

enum class ReconstructionScheme : uint32_t {
    Cwenoz3 = 0u,
    Ctenoz3 = 1u,
};

class CFDReconstruction {
public:
    void setScheme(ReconstructionScheme scheme) { reconstructionScheme = scheme; }
    ReconstructionScheme scheme() const { return reconstructionScheme; }

    bool build(
        const CFDRuntime& runtime,
        const glm::dvec3* fragmentCentroids,
        const double* fragmentVolumes,
        const uint32_t* faceFragmentA,
        const double* faceAreasA,
        const double* faceAreasB,
        const glm::dvec3* faceAreaVectorsA,
        const glm::dvec3* faceAreaVectorsB,
        const glm::dvec3* faceMomentsA,
        const glm::dvec3* faceMomentsB,
        const uint32_t* faceLoopOffsets,
        const uint32_t* loopVertexOffsets,
        const glm::dvec3* loopVertices,
        uint32_t domainFaceCount,
        uint32_t loopCount,
        uint32_t loopVertexCount,
        cudaStream_t stream = nullptr);

    bool reconstruct(
        const glm::vec4* velocity,
        float* outCoefficients,
        uint32_t* error,
        cudaStream_t stream = nullptr);

    void reset();

    bool ready() const { return builtCellCount > 0u; }

    const cudaUtils::CudaBuffer<ReconCellGeometry>& cellGeometry() const {
        return d_cellGeometry;
    }
    const cudaUtils::CudaBuffer<float>& faceConvectiveMoments() const {
        return d_faceConvectiveMoments;
    }

private:
    ReconstructionScheme reconstructionScheme = ReconstructionScheme::Cwenoz3;
    uint32_t builtCellCount = 0u;

    cudaUtils::CudaBuffer<uint32_t> d_centralCount;
    cudaUtils::CudaBuffer<uint32_t> d_centralNeighbor;
    cudaUtils::CudaBuffer<float> d_centralOp;
    cudaUtils::CudaBuffer<uint32_t> d_directionalCount;
    cudaUtils::CudaBuffer<uint32_t> d_directionalNeighbor;
    cudaUtils::CudaBuffer<float> d_directionalOp;
    cudaUtils::CudaBuffer<float> d_runtimeMoments;
    cudaUtils::CudaBuffer<ReconCellGeometry> d_cellGeometry;
    cudaUtils::CudaBuffer<float> d_faceConvectiveMoments;
};

} // namespace cfd
