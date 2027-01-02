#pragma once

#include "NodeGraphKernels.hpp"

NodeTypeDefinition buildBoxDefinition();
std::unique_ptr<NodeKernel> createBoxKernel();

class NodeBox final : public NodeKernel {
public:
    const char* typeId() const override;
    void execute(NodeKernelEval& eval) const override;
    HashValues computeOutputHashes(const NodeKernelHash& hash) const override;
};

namespace nodegraphtypes {
inline constexpr const char* Box = "box";
}
