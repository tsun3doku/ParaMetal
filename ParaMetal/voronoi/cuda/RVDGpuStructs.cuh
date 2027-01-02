#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace voronoi {

struct FragmentGpu {
  uint32_t cellId;
  uint32_t ownerModelId;
  double volume;
  double3 centroid;
  uint8_t fillsBaseCell;
};

struct FragmentFaceGpu {
  uint32_t fragmentA;
  uint32_t fragmentB;
  double area;
  double3 areaVector;
  double3 moment;
  uint8_t type;
  uint32_t domainFace;
};

} // namespace voronoi
