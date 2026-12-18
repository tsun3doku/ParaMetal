#include "SspRk33.cuh"

#include "../../../../cuda/CudaCheck.cuh"

namespace cfd::timeIntegration {

constexpr uint32_t SspRk33BlockSize = 256u;

__global__ void sspRk33StageKernel(
    uint32_t count,
    const glm::vec4* __restrict__ initial,
    glm::vec4* __restrict__ stage,
    const glm::vec4* __restrict__ rhs,
    const cudaSubcycle::SubcycleTimestep* __restrict__ timestep,
    float weight) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;

    const float dt = timestep->dt;
    const glm::vec4 base = initial[index];
    const glm::vec4 previous = stage[index];
    stage[index] =
        base + weight * (previous - base + dt * rhs[index]);
}

bool launchSspRk33Stage(
    uint32_t count,
    const glm::vec4* initial,
    glm::vec4* stage,
    const glm::vec4* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    float weight,
    cudaStream_t stream) {
    if (count == 0u) return true;
    if (initial == nullptr || stage == nullptr || rhs == nullptr ||
        timestep == nullptr) {
        return false;
    }
    const uint32_t blocks =
        (count + SspRk33BlockSize - 1u) / SspRk33BlockSize;
    sspRk33StageKernel<<<blocks, SspRk33BlockSize, 0u, stream>>>(
        count, initial, stage, rhs, timestep, weight);
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch SSPRK33 stage");
}

} // namespace cfd::timeIntegration
