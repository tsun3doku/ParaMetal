#pragma once

#include <cuda_runtime.h>

namespace voronoi {

struct RVDBuildScratch;
struct BaseCellDomain;

bool partitionDisconnectedFragments(
    RVDBuildScratch& build,
    uint32_t totalBaseFragmentFaces,
    const BaseCellDomain& baseDomain,
    cudaStream_t stream);

}
