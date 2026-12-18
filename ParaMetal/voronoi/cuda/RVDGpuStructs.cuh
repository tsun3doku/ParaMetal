#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace voronoi {

struct FragmentGpu {
  uint32_t cellId;
  uint32_t ownerModelId;
  double volume;
  double3 centroid;
};

struct FragmentFaceGpu {
  uint32_t fragmentA;
  uint32_t fragmentB;
  double areaA;
  double areaB;
  double3 areaVectorA;
  double3 areaVectorB;
  double3 momentA;
  double3 momentB;
  uint8_t type;
  uint32_t domainFace;
};

} // namespace voronoi
