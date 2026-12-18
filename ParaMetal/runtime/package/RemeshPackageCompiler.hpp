#pragma once

class NodeGraphRuntime;
class NodePayloadRegistry;

namespace runtimepackage {

struct PackageCompileContext;

bool compileRemeshPackage(const PackageCompileContext& context);
bool publishRemeshPackage(
    const PackageCompileContext& context,
    NodeGraphRuntime& graphRuntime,
    NodePayloadRegistry& payloads);

}
