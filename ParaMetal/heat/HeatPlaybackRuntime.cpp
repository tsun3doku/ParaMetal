#include "HeatPlaybackRuntime.hpp"

#include "heat/HeatFluidRuntime.hpp"
#include "heat/HeatModelRuntime.hpp"
#include "heat/HeatSystemPlayback.hpp"

#include <vector>
void HeatPlaybackRuntime::recordInitialFrames(
    VkCommandBuffer commandBuffer,
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
    HeatFluidRuntime* fluidRuntime) const {
    for (const auto& [id, heatModel] : activeModels) {
        (void)id;
        if (!heatModel || heatModel->getSimNodeCount() == 0) continue;
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.buffer = heatModel->getTempBufferA();
        barrier.offset = 0;
        barrier.size = heatModel->getSimNodeCount() * sizeof(float);
        vkCmdPipelineBarrier(commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 1, &barrier, 0, nullptr);
        if (auto* playback = heatModel->getPlayback()) {
            playback->recordFrame(commandBuffer, heatModel->getTempBufferA(), 0);
        }
    }
    if (fluidRuntime && fluidRuntime->getNodeCount() > 0 && fluidRuntime->getPlayback()) {
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.buffer = fluidRuntime->getTempBufferA();
        barrier.offset = 0;
        barrier.size = fluidRuntime->getNodeCount() * sizeof(float);
        vkCmdPipelineBarrier(commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 1, &barrier, 0, nullptr);
        fluidRuntime->getPlayback()->recordFrame(
            commandBuffer, fluidRuntime->getTempBufferA(), 0);
    }
}

void HeatPlaybackRuntime::recordCompletedFrame(
    VkCommandBuffer commandBuffer,
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
    HeatFluidRuntime* fluidRuntime,
    bool temperatureBufferAIsCurrent) const {
    std::vector<VkBufferMemoryBarrier> captureBarriers;
    for (const auto& [id, heatModel] : activeModels) {
        (void)id;
        if (!heatModel || heatModel->getSimNodeCount() == 0) continue;
        VkBuffer finalBuf = temperatureBufferAIsCurrent
            ? heatModel->getTempBufferA()
            : heatModel->getTempBufferB();
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.buffer = finalBuf;
        barrier.offset = 0;
        barrier.size = heatModel->getSimNodeCount() * sizeof(float);
        captureBarriers.push_back(barrier);
    }
    if (fluidRuntime && fluidRuntime->getNodeCount() > 0 && fluidRuntime->getPlayback()) {
        VkBuffer finalBuf = temperatureBufferAIsCurrent
            ? fluidRuntime->getTempBufferA()
            : fluidRuntime->getTempBufferB();
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.buffer = finalBuf;
        barrier.offset = 0;
        barrier.size = fluidRuntime->getNodeCount() * sizeof(float);
        captureBarriers.push_back(barrier);
    }
    if (!captureBarriers.empty()) {
        vkCmdPipelineBarrier(commandBuffer,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr,
            static_cast<uint32_t>(captureBarriers.size()), captureBarriers.data(),
            0, nullptr);
    }
    for (const auto& [id, heatModel] : activeModels) {
        (void)id;
        if (!heatModel || heatModel->getSimNodeCount() == 0) continue;
        auto* playback = heatModel->getPlayback();
        if (!playback) continue;
        VkBuffer finalBuf = temperatureBufferAIsCurrent
            ? heatModel->getTempBufferA()
            : heatModel->getTempBufferB();
        playback->recordFrame(commandBuffer, finalBuf, 0);
    }
    if (fluidRuntime && fluidRuntime->getNodeCount() > 0 && fluidRuntime->getPlayback()) {
        VkBuffer finalBuf = temperatureBufferAIsCurrent
            ? fluidRuntime->getTempBufferA()
            : fluidRuntime->getTempBufferB();
        fluidRuntime->getPlayback()->recordFrame(commandBuffer, finalBuf, 0);
    }
}
