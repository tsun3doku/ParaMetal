#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#include <glm/glm.hpp>

#include "../../../../cuda/SubcycleTimestep.cuh"

namespace cfd::timeIntegration {

struct RKStage {
    double delta;
    double gamma1;
    double gamma2;
    double gamma3;
    double beta;
};

constexpr RKStage RK35Stages[] = {
    {1.0, 0.0, 1.0, 0.0, 0.2300285062878154},
    {0.3407687209321455, 0.2587669070352079, 0.5528418745102161, 0.0,
     0.3021457892454170},
    {0.3414399280584625, -0.1324366873994503, 0.6731844400389674, 0.0,
     0.8025601039472704},
    {0.7229302732875590, 0.0505560123146040, 0.2803103804507635,
     0.2752585813446637, 0.4362158997637630},
    {0.0, 0.5670552807902877, 0.5521508873507393, -0.8950548709279785,
     0.1129268494470295},
};

constexpr uint32_t RK35StageCount =
    sizeof(RK35Stages) / sizeof(RK35Stages[0]);

bool launchRK35Stage(
    uint32_t count,
    const glm::vec4* initial,
    glm::vec4* stage,
    glm::vec4* accumulator,
    const glm::vec4* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    const RKStage& coefficients,
    cudaStream_t stream);

bool launchRK35Stage(
    uint32_t count,
    const float* initial,
    float* stage,
    float* accumulator,
    const float* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    const RKStage& coefficients,
    cudaStream_t stream);

} // namespace cfd::timeIntegration
