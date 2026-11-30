//
// Copyright 2026 Arkavo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

import Foundation
@preconcurrency import Metal
import simd

/// Immutable, thread-safe VRM 2.0 GPU blueprint that can be shared across any number of ``VRMInstance`` avatars.
///
/// `VRMAsset` separates static GPU resources (40-byte packed vertex streams, 64-vertex block-sparse
/// morph buffers, compressed/lossless textures, humanoid metadata, and a topological ``VRMSkeleton``
/// template) from per-avatar runtime state (``VRMInstance``). It also builds and commits a Metal
/// `MTLResidencySet` over all asset buffers and textures so ``VRMRenderEngine`` can make an entire
/// crowd resident at queue submission time without per-draw resource tracking overhead.
public final class VRMAsset: @unchecked Sendable {
    /// Metal device that owns this asset's GPU buffers and textures.
    public let device: MTLDevice

    /// Detected VRM specification version (`0.0` or `1.0`).
    public let specVersion: VRMSpecVersion

    /// Author, license, and usage metadata parsed from the VRM file.
    public let meta: VRMMeta

    /// Topological SoA bind-pose skeleton template cloned into each ``VRMInstance``.
    public let skeletonTemplate: VRMSkeleton

    /// Union local-space AABB across all meshes in the asset.
    public let localBounds: (min: SIMD3<Float>, max: SIMD3<Float>)

    /// Metal residency set containing every GPU buffer and texture owned by this asset.
    public let residencySet: (any MTLResidencySet)?

    /// Immutable blueprint model retained solely for copy-on-write instance spawning.
    internal let blueprintModel: VRMModel

    /// Loads an immutable `VRMAsset` from a `.vrm` or `.glb` file URL.
    public static func load(
        from url: URL,
        device: MTLDevice,
        options: VRMLoadingOptions = .default
    ) async throws -> VRMAsset {
        let model = try await VRMModel.load(from: url, device: device, options: options)
        return VRMAsset(blueprintModel: model, device: device)
    }

    /// Loads an immutable `VRMAsset` from in-memory `.vrm` / `.glb` bytes.
    public static func load(
        from data: Data,
        device: MTLDevice,
        options: VRMLoadingOptions = .default
    ) async throws -> VRMAsset {
        let model = try await VRMModel.load(from: data, device: device, options: options)
        return VRMAsset(blueprintModel: model, device: device)
    }

    /// Wraps an existing GPU-backed ``VRMModel`` as a reusable blueprint asset.
    public init(blueprintModel: VRMModel, device: MTLDevice) {
        self.device = device
        self.blueprintModel = blueprintModel
        self.specVersion = blueprintModel.specVersion
        self.meta = blueprintModel.meta
        self.skeletonTemplate = VRMSkeleton(nodes: blueprintModel.nodes, humanoid: blueprintModel.humanoid)
        self.localBounds = blueprintModel.withLock { blueprintModel.modelLocalBoundsLocked() }

        let gpuResources = Self.collectStaticGPUResources(from: blueprintModel)
        if !gpuResources.isEmpty {
            let desc = MTLResidencySetDescriptor()
            desc.label = "VRMAsset Residency (\(blueprintModel.meta.name ?? "unnamed"))"
            desc.initialCapacity = gpuResources.count
            if let set = try? device.makeResidencySet(descriptor: desc) {
                set.addAllocations(gpuResources)
                set.commit()
                self.residencySet = set
            } else {
                self.residencySet = nil
            }
        } else {
            self.residencySet = nil
        }
    }

    /// Attaches this asset's `MTLResidencySet` to a Metal command queue.
    public func attachResidency(to commandQueue: any MTLCommandQueue) {
        guard let residencySet else { return }
        commandQueue.addResidencySet(residencySet)
    }

    /// Detaches this asset's `MTLResidencySet` from a Metal command queue.
    public func detachResidency(from commandQueue: any MTLCommandQueue) {
        guard let residencySet else { return }
        commandQueue.removeResidencySet(residencySet)
    }

    /// Spawns a lightweight `< 2 MiB` runtime ``VRMInstance`` sharing all immutable GPU meshes,
    /// morph delta buffers, and textures from this asset.
    public func makeInstance(enableSpringBone: Bool = true) throws -> VRMInstance {
        try VRMInstance(asset: self, enableSpringBone: enableSpringBone)
    }

    private static func collectStaticGPUResources(from model: VRMModel) -> [any MTLAllocation] {
        let resources = model.liveGPUResources()
        var allocations: [any MTLAllocation] = []
        allocations.reserveCapacity(resources.count)
        for res in resources {
            allocations.append(res)
        }
        return allocations
    }
}
