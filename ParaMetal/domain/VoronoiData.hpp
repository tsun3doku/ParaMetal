#pragma once

#include "nodegraph/NodeGraphCoreTypes.hpp"
#include "voronoi/VoronoiConfig.hpp"

#include <vector>

//                                                      [ Invariant:
//                                                        - Payloads are node graph authored data
//                                                        - They may contain authored values and NodeDataHandle values
//                                                        - They must not contain runtime objects/ids, scene objects,
//                                                          backend/controller objects or GPU resources
//                                                        - This header must not be included in any backend ]

struct VoronoiData {
    int voxelResolution = 128;
    float volumePadding = 0.01f;
    int lloydIterations = int(voronoi::DefaultLloydIterations);
    float lloydVolumeThreshold = voronoi::DefaultLloydVolumeThresholdFraction;
    float lloydDamping = voronoi::DefaultLloydDamping;
    float contactRange = voronoi::DefaultContactRange;

    NodeDataHandle pointsPayloadHandle;
    NodeDataHandle domainSourceHandle;

    std::vector<NodeDataHandle> embeddedRemeshHandles;

    bool active = false;
};
