#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

class SimulationHistoryBudget {
public:
    static constexpr uint64_t DefaultLimitBytes =
        8ull * 1024ull * 1024ull * 1024ull;

    bool tryReserve(uint64_t bytes);
    void release(uint64_t bytes);
    uint64_t getAllocatedBytes() const;
    uint64_t getLimitBytes() const;

private:
    mutable std::mutex mutex;
    uint64_t limitBytes = DefaultLimitBytes;
    uint64_t allocatedBytes = 0;
};

class SimulationHistory {
public:
    explicit SimulationHistory(SimulationHistoryBudget& budget);
    ~SimulationHistory();

    SimulationHistory(const SimulationHistory&) = delete;
    SimulationHistory& operator=(const SimulationHistory&) = delete;

    bool initialize(
        uint32_t frameCapacity,
        size_t frameBytes,
        uint32_t maxFramesPerBlock = 32u,
        size_t targetBlockBytes = 32ull * 1024ull * 1024ull);
    void reset();
    void cleanup();

    bool isValid() const { return initialized; }
    uint32_t getFrameCapacity() const { return frameCapacity; }
    size_t getFrameBytes() const { return frameBytes; }
    uint32_t getFramesPerBlock() const { return framesPerBlock; }

    bool ensureFrameAllocated(uint32_t frameIndex);
    uint8_t* frameData(uint32_t frameIndex);
    const uint8_t* frameData(uint32_t frameIndex) const;

private:
    bool allocateHistoryBlock();

    SimulationHistoryBudget& budget;
    std::vector<std::vector<uint8_t>> historyBlocks;

    uint32_t frameCapacity = 0;
    uint32_t framesPerBlock = 0;
    size_t frameBytes = 0;
    uint64_t allocatedHistoryBytes = 0;
    bool initialized = false;
};
