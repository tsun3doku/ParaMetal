#include "CudaVulkanDevice.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <vulkan/vulkan_win32.h>

#include <cuda_runtime.h>

#include <atomic>
#include <cstring>
#include <iostream>

namespace cudaVulkan {

static std::atomic<bool> deviceFound{false};

int findDevice(VkPhysicalDevice physicalDevice) {
    if (physicalDevice == VK_NULL_HANDLE) return -1;

    VkPhysicalDeviceIDProperties idProperties{};
    idProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &idProperties;
    vkGetPhysicalDeviceProperties2(physicalDevice, &properties);

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp cudaProperties{};
        if (cudaGetDeviceProperties(&cudaProperties, device) != cudaSuccess) continue;
        if (std::memcmp(cudaProperties.uuid.bytes, idProperties.deviceUUID, VK_UUID_SIZE) == 0) {
            deviceFound.store(true, std::memory_order_release);
            return device;
        }
    }
    return -1;
}

bool deviceWasFound() {
    return deviceFound.load(std::memory_order_acquire);
}

bool waitForGpuIdle(VkDevice device, VkPhysicalDevice physicalDevice) {
    const VkResult vkResult =
        device != VK_NULL_HANDLE ? vkDeviceWaitIdle(device) : VK_SUCCESS;
    cudaError_t cudaResult = cudaSuccess;
    const int cudaDevice = findDevice(physicalDevice);
    if (cudaDevice >= 0) {
        const cudaError_t setDeviceResult = cudaSetDevice(cudaDevice);
        cudaResult = setDeviceResult != cudaSuccess ? setDeviceResult : cudaDeviceSynchronize();
    } else if (deviceWasFound()) {
        cudaResult = cudaErrorInvalidDevice;
    }
    if (vkResult != VK_SUCCESS || cudaResult != cudaSuccess) {
        std::cerr << "[cudaVulkan] waitForGpuIdle failed: vk="
                  << static_cast<int>(vkResult)
                  << " cuda=" << static_cast<int>(cudaResult) << std::endl;
        return false;
    }
    return true;
}

bool createTimelineSemaphore(VkDevice device, VkSemaphore& outSemaphore) {
    if (device == VK_NULL_HANDLE) return false;
    outSemaphore = VK_NULL_HANDLE;

    VkExportSemaphoreCreateInfo exportInfo{};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;

    VkSemaphoreTypeCreateInfo typeInfo{};
    typeInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    typeInfo.pNext = &exportInfo;
    typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    typeInfo.initialValue = 0;

    VkSemaphoreCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    createInfo.pNext = &typeInfo;
    return vkCreateSemaphore(device, &createInfo, nullptr, &outSemaphore) == VK_SUCCESS;
}

bool importTimelineSemaphoreToCuda(
    VkDevice device, VkSemaphore vkSemaphore,
    cudaExternalSemaphore_t& outCudaSemaphore) {
    if (device == VK_NULL_HANDLE || vkSemaphore == VK_NULL_HANDLE) return false;
    outCudaSemaphore = nullptr;

    const auto getHandle = reinterpret_cast<PFN_vkGetSemaphoreWin32HandleKHR>(
        vkGetDeviceProcAddr(device, "vkGetSemaphoreWin32HandleKHR"));
    if (!getHandle) {
        std::cerr << "[cudaVulkan] vkGetSemaphoreWin32HandleKHR proc not found\n";
        return false;
    }

    VkSemaphoreGetWin32HandleInfoKHR handleInfo{};
    handleInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
    handleInfo.semaphore = vkSemaphore;
    handleInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;

    HANDLE handle = nullptr;
    if (getHandle(device, &handleInfo, &handle) != VK_SUCCESS || !handle) {
        std::cerr << "[cudaVulkan] vkGetSemaphoreWin32HandleKHR failed\n";
        return false;
    }

    cudaExternalSemaphoreHandleDesc descriptor{};
    descriptor.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    descriptor.handle.win32.handle = handle;

    const cudaError_t result = cudaImportExternalSemaphore(&outCudaSemaphore, &descriptor);
    CloseHandle(handle);
    if (result != cudaSuccess) {
        std::cerr << "[cudaVulkan] cudaImportExternalSemaphore failed: "
                  << cudaGetErrorString(result) << "\n";
        return false;
    }
    return true;
}

} // namespace cudaVulkan
