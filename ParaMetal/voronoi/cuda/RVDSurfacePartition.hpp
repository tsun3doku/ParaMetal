#pragma once

#include "RVD.hpp"
#include "RVDRestriction.cuh"
#include "RVDBaseCells.cuh"
#include "RVDModelGeometry.cuh"
#include "RVDSurfacePartition.cuh"
#include "../../cuda/CudaBuffer.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace voronoi {


bool buildSurfacePartition(
    const std::vector<ModelRestriction> &models,
    const std::vector<cudaGeometry::DeviceModelGeometryView> &geometries,
    const ModelRestriction &domainRestriction,
    const cudaGeometry::DeviceModelGeometryView &domainGeometry,
    const BaseCellDomain &baseDomain,
    SurfacePartitionDevice &device,
    cudaStream_t stream = nullptr);

} // namespace voronoi
