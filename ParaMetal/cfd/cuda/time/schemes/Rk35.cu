#include "Rk35.cuh"

#include "../../../../cuda/CudaCheck.cuh"

namespace cfd::timeIntegration {

constexpr uint32_t Rk35BlockSize = 256u;

template <typename T>
__global__ void rk35StageKernel(
    uint32_t count,
    const T* __restrict__ initial,
    T* __restrict__ stage,
    T* __restrict__ accumulator,
    const T* __restrict__ rhs,
    const cudaSubcycle::SubcycleTimestep* __restrict__ timestep,
    RKStage coefficients) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count || timestep == nullptr) return;

    const float dt = timestep->dt;
    const T previous = stage[index];
    const T accumulated =
        accumulator[index] + float(coefficients.delta) * previous;
    accumulator[index] = accumulated;
    stage[index] =
        float(coefficients.gamma1) * previous +
        float(coefficients.gamma2) * accumulated +
        float(coefficients.gamma3) * initial[index] +
        float(coefficients.beta) * dt * rhs[index];
}

template <typename T>
bool launchRK35StageImpl(
    uint32_t count,
    const T* initial,
    T* stage,
    T* accumulator,
    const T* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    const RKStage& coefficients,
    cudaStream_t stream) {
    if (count == 0u) return true;
    if (timestep == nullptr) return false;
    const uint32_t blocks =
        (count + Rk35BlockSize - 1u) / Rk35BlockSize;
    rk35StageKernel<T><<<blocks, Rk35BlockSize, 0u, stream>>>(
        count, initial, stage, accumulator, rhs, timestep, coefficients);
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch RK35 stage");
}

bool launchRK35Stage(
    uint32_t count,
    const glm::vec4* initial,
    glm::vec4* stage,
    glm::vec4* accumulator,
    const glm::vec4* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    const RKStage& coefficients,
    cudaStream_t stream) {
    return launchRK35StageImpl(
        count, initial, stage, accumulator, rhs, timestep, coefficients,
        stream);
}

bool launchRK35Stage(
    uint32_t count,
    const float* initial,
    float* stage,
    float* accumulator,
    const float* rhs,
    const cudaSubcycle::SubcycleTimestep* timestep,
    const RKStage& coefficients,
    cudaStream_t stream) {
    return launchRK35StageImpl(
        count, initial, stage, accumulator, rhs, timestep, coefficients,
        stream);
}

} // namespace cfd::timeIntegration
