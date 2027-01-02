#pragma once

#include "NodeGraphKernels.hpp"

NodeTypeDefinition buildSphereDefinition();
std::unique_ptr<NodeKernel> createSphereKernel();

class NodeSphere final : public NodeKernel {
public:
    const char* typeId() const override;
    void execute(NodeKernelEval& eval) const override;
    HashValues computeOutputHashes(const NodeKernelHash& hash) const override;
};

namespace nodegraphtypes {
inline constexpr const char* Sphere = "sphere";
}
