#include "HeatProbeRuntime.hpp"
#include "HeatGmls.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <vector>

#pragma comment(lib, "ws2_32.lib")

class HeatProbeRuntime::ServerImpl {
public:
    SOCKET listenSocket = INVALID_SOCKET;
    uint32_t activePort = 0;
    std::vector<SOCKET> clientSockets;
    bool wsaInitialized = false;

    ServerImpl() {
        WSADATA wsaData;
        if (WSAStartup(MAKEWORD(2, 2), &wsaData) == 0) {
            wsaInitialized = true;
        }
    }

    ~ServerImpl() {
        stop();
        if (wsaInitialized) {
            WSACleanup();
        }
    }

    bool start(uint32_t port) {
        if (!wsaInitialized) return false;
        if (listenSocket != INVALID_SOCKET && activePort == port) return true;

        stop();

        listenSocket = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listenSocket == INVALID_SOCKET) {
            return false;
        }

        u_long nonBlocking = 1;
        ioctlsocket(listenSocket, FIONBIO, &nonBlocking);

        BOOL reuse = TRUE;
        setsockopt(listenSocket, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

        sockaddr_in serverAddr{};
        serverAddr.sin_family = AF_INET;
        serverAddr.sin_addr.s_addr = htonl(INADDR_ANY);
        serverAddr.sin_port = htons(static_cast<u_short>(port));

        if (bind(listenSocket, reinterpret_cast<sockaddr*>(&serverAddr), sizeof(serverAddr)) == SOCKET_ERROR) {
            closesocket(listenSocket);
            listenSocket = INVALID_SOCKET;
            return false;
        }

        if (listen(listenSocket, 8) == SOCKET_ERROR) {
            closesocket(listenSocket);
            listenSocket = INVALID_SOCKET;
            return false;
        }

        activePort = port;
        return true;
    }

    void stop() {
        for (SOCKET client : clientSockets) {
            if (client != INVALID_SOCKET) {
                closesocket(client);
            }
        }
        clientSockets.clear();

        if (listenSocket != INVALID_SOCKET) {
            closesocket(listenSocket);
            listenSocket = INVALID_SOCKET;
        }
        activePort = 0;
    }

    void update(const std::vector<ProbeChannel>& channels) {
        if (listenSocket == INVALID_SOCKET) return;

        sockaddr_in clientAddr{};
        int clientAddrLen = sizeof(clientAddr);
        SOCKET newClient = accept(listenSocket, reinterpret_cast<sockaddr*>(&clientAddr), &clientAddrLen);
        if (newClient != INVALID_SOCKET) {
            u_long nonBlocking = 1;
            ioctlsocket(newClient, FIONBIO, &nonBlocking);
            clientSockets.push_back(newClient);
        }

        const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        std::ostringstream json;
        json << "{\"timestampMs\":" << now << ",\"probes\":{";
        for (size_t i = 0; i < channels.size(); ++i) {
            const auto& ch = channels[i];
            if (i > 0) json << ",";
            json << "\"" << ch.name << "\":" << ch.currentTemperatureC;
        }
        json << "},\"items\":[";
        for (size_t i = 0; i < channels.size(); ++i) {
            const auto& ch = channels[i];
            if (i > 0) json << ",";
            json << "{\"id\":" << ch.id
                 << ",\"name\":\"" << ch.name << "\""
                 << ",\"temperatureC\":" << ch.currentTemperatureC
                 << ",\"x\":" << ch.worldPosition.x
                 << ",\"y\":" << ch.worldPosition.y
                 << ",\"z\":" << ch.worldPosition.z
                 << ",\"enabled\":" << (ch.enabled ? "true" : "false") << "}";
        }
        json << "]}\n";

        const std::string jsonPayload = json.str();
        const int jsonLen = static_cast<int>(jsonPayload.size());

        char buffer[1024];

        for (auto it = clientSockets.begin(); it != clientSockets.end();) {
            SOCKET client = *it;
            int bytesRecv = recv(client, buffer, sizeof(buffer) - 1, 0);

            if (bytesRecv > 0) {
                buffer[bytesRecv] = '\0';
                if (strstr(buffer, "GET") != nullptr) {
                    std::ostringstream http;
                    http << "HTTP/1.1 200 OK\r\n"
                         << "Content-Type: application/json\r\n"
                         << "Access-Control-Allow-Origin: *\r\n"
                         << "Content-Length: " << jsonLen << "\r\n"
                         << "Connection: close\r\n\r\n"
                         << jsonPayload;
                    const std::string httpResponse = http.str();
                    send(client, httpResponse.data(), static_cast<int>(httpResponse.size()), 0);
                    closesocket(client);
                    it = clientSockets.erase(it);
                    continue;
                }
            } else if (bytesRecv == 0) {
                closesocket(client);
                it = clientSockets.erase(it);
                continue;
            } else {
                int err = WSAGetLastError();
                if (err != WSAEWOULDBLOCK) {
                    closesocket(client);
                    it = clientSockets.erase(it);
                    continue;
                }
            }

            int sendRes = send(client, jsonPayload.data(), jsonLen, 0);
            if (sendRes == SOCKET_ERROR) {
                int err = WSAGetLastError();
                if (err != WSAEWOULDBLOCK) {
                    closesocket(client);
                    it = clientSockets.erase(it);
                    continue;
                }
            }
            ++it;
        }
    }
};

HeatProbeRuntime::HeatProbeRuntime() = default;

HeatProbeRuntime::~HeatProbeRuntime() {
    cleanup();
}

void HeatProbeRuntime::configure(
    bool isEnabled,
    uint32_t port,
    const std::vector<HeatProbeConfigItem>& items) {
    const bool portChanged = (opcPort != port);
    enabled = isEnabled;
    opcPort = (port > 0) ? port : 4840;

    std::vector<ProbeChannel> updatedChannels;
    updatedChannels.reserve(items.size());

    for (const auto& item : items) {
        ProbeChannel ch{};
        ch.id = item.id;
        ch.name = item.name.empty() ? ("Probe_" + std::to_string(item.id)) : item.name;
        ch.worldPosition = item.worldPosition;
        ch.enabled = item.enabled;

        auto existingIt = std::find_if(channels.begin(), channels.end(),
            [&item](const ProbeChannel& c) { return c.id == item.id; });
        if (existingIt != channels.end()) {
            ch.currentTemperatureC = existingIt->currentTemperatureC;
            const bool posChanged =
                existingIt->worldPosition.x != item.worldPosition.x ||
                existingIt->worldPosition.y != item.worldPosition.y ||
                existingIt->worldPosition.z != item.worldPosition.z;
            if (!posChanged && !existingIt->stencilWeights.empty()) {
                ch.stencilWeights = existingIt->stencilWeights;
                ch.weightsDirty = false;
            } else {
                ch.weightsDirty = true;
            }
        } else {
            ch.weightsDirty = true;
        }
        updatedChannels.push_back(std::move(ch));
    }

    channels = std::move(updatedChannels);
    temperaturesC.resize(channels.size());
    for (size_t i = 0; i < channels.size(); ++i) {
        temperaturesC[i] = channels[i].currentTemperatureC;
    }

    if (!enabled) {
        stopServer();
    } else if (portChanged || !server) {
        startServer();
    }
}

void HeatProbeRuntime::startServer() {
    if (!server) {
        server = std::make_unique<ServerImpl>();
    }
    server->start(opcPort);
}

void HeatProbeRuntime::stopServer() {
    if (server) {
        server->stop();
    }
}

void HeatProbeRuntime::cleanup() {
    stopServer();
    server.reset();
    channels.clear();
    temperaturesC.clear();
}

bool HeatProbeRuntime::rebuildWeights(
    const std::vector<FragmentCentroid>& domainCentroids) {
    if (domainCentroids.empty() || channels.empty()) {
        return false;
    }

    bool anyRebuilt = false;

    for (auto& ch : channels) {
        if (!ch.weightsDirty && !ch.stencilWeights.empty()) {
            continue;
        }

        struct CandidateFragment {
            uint32_t runtimeModelId = 0;
            uint32_t localIndex = 0;
            glm::vec3 worldCentroid{0.0f};
            float distSq = 0.0f;
        };

        uint32_t targetModelId = 0;
        float minDistSq = std::numeric_limits<float>::max();
        for (const auto& dc : domainCentroids) {
            const glm::vec3 diff = dc.worldCentroid - ch.worldPosition;
            const float distSq = glm::dot(diff, diff);
            if (distSq < minDistSq) {
                minDistSq = distSq;
                targetModelId = dc.runtimeModelId;
            }
        }

        std::vector<CandidateFragment> candidates;
        candidates.reserve(domainCentroids.size());
        for (const auto& dc : domainCentroids) {
            if (dc.runtimeModelId != targetModelId) {
                continue;
            }
            const glm::vec3 diff = dc.worldCentroid - ch.worldPosition;
            const float distSq = glm::dot(diff, diff);
            candidates.push_back({dc.runtimeModelId, dc.localIndex, dc.worldCentroid, distSq});
        }

        constexpr size_t SupportCount = 20;
        const size_t k = std::min(SupportCount, candidates.size());
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(),
            [](const CandidateFragment& a, const CandidateFragment& b) {
                return a.distSq < b.distSq;
            });

        std::vector<glm::vec4> sourcePositions;
        sourcePositions.reserve(k);
        std::vector<uint32_t> supportIndices(k);
        for (size_t i = 0; i < k; ++i) {
            sourcePositions.push_back(glm::vec4(candidates[i].worldCentroid, 1.0f));
            supportIndices[i] = static_cast<uint32_t>(i);
        }

        const std::vector<glm::dvec3> targetPositions{glm::dvec3(ch.worldPosition)};
        const std::vector<uint32_t> supportOffsets{0u, static_cast<uint32_t>(k)};
        heat::GmlsWeightResult gmlsResult;
        const bool success = k > 0 && heat::computeGmlsWeightsCuda(
            targetPositions,
            sourcePositions,
            supportOffsets,
            supportIndices,
            1.0e-4,
            false,
            gmlsResult);

        ch.stencilWeights.clear();

        bool valid = success &&
            gmlsResult.targetStatus.size() == 1u &&
            gmlsResult.targetStatus[0] == static_cast<uint32_t>(gmls::TargetStatus::Ok) &&
            gmlsResult.valueWeights.size() == k;
        if (valid) {
            ch.stencilWeights.reserve(k);
            for (size_t i = 0; i < k; ++i) {
                const gmls::GMLSValueWeight& weight = gmlsResult.valueWeights[i];
                if (weight.cellIndex >= k) {
                    valid = false;
                    break;
                }
                const CandidateFragment& candidate = candidates[weight.cellIndex];
                ch.stencilWeights.push_back({
                    candidate.runtimeModelId,
                    candidate.localIndex,
                    weight.weight
                });
            }
        }
        if (valid) {
            ch.weightsDirty = false;
            anyRebuilt = true;
            continue;
        }
        ch.stencilWeights.clear();

        std::cerr << "[HeatProbeRuntime] GMLS stencil failed for probe '" << ch.name
                  << "' (id=" << ch.id << ") at position ("
                  << ch.worldPosition.x << ", " << ch.worldPosition.y << ", " << ch.worldPosition.z
                  << ") with support k=" << k << std::endl;
        ch.weightsDirty = false;
    }

    return anyRebuilt;
}

void HeatProbeRuntime::sample(const std::unordered_map<uint32_t, std::vector<float>>& temperaturesByModel) {
    if (channels.empty()) {
        temperaturesC.clear();
        return;
    }

    if (enabled) {
        for (auto& ch : channels) {
            if (!ch.enabled || ch.stencilWeights.empty()) {
                continue;
            }

            float sampledTemp = 0.0f;
            float weightSum = 0.0f;
            for (const auto& entry : ch.stencilWeights) {
                auto it = temperaturesByModel.find(entry.runtimeModelId);
                if (it != temperaturesByModel.end() && entry.localIndex < it->second.size()) {
                    sampledTemp += entry.weight * it->second[entry.localIndex];
                    weightSum += entry.weight;
                }
            }

            if (std::abs(weightSum) > 1e-5f) {
                ch.currentTemperatureC = sampledTemp / weightSum;
            }
        }
    }

    temperaturesC.resize(channels.size());
    for (size_t i = 0; i < channels.size(); ++i) {
        temperaturesC[i] = channels[i].currentTemperatureC;
    }
}

void HeatProbeRuntime::updateServer() {
    if (enabled && server && !channels.empty()) {
        server->update(channels);
    }
}
