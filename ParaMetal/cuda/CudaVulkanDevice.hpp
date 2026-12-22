#pragma once

#include <cuda_runtime_api.h>
#include <vulkan/vulkan.h>

namespace cudaVulkan {

int findDevice(VkPhysicalDevice physicalDevice);
bool deviceWasFound();
bool waitForGpuIdle(VkDevice device, VkPhysicalDevice physicalDevice);
bool createTimelineSemaphore(VkDevice device, VkSemaphore& outSemaphore);
bool importTimelineSemaphoreToCuda(
    VkDevice device, VkSemaphore vkSemaphore,
    cudaExternalSemaphore_t& outCudaSemaphore);


} // namespace cudaVulkan
