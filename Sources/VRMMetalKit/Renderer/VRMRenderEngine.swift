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

/// Shared multi-avatar VRM 2.0 render engine for macOS, iOS, and visionOS.
///
/// `VRMRenderEngine` coordinates ``VRMAsset`` residency sets on a shared `MTLCommandQueue`
/// and batches all active ``VRMInstance`` avatars into a single `MTLComputeCommandEncoder`
/// (SpringBone XPBD + 0-lag GPU skinning writeback + block-sparse morphs + pre-skinning)
/// followed by a single `MTLRenderCommandEncoder` per view — eliminating `N - 1` MSAA
/// tile-to-DRAM `.store`/`.load` flushes in crowd and multi-character scenes.
public final class VRMRenderEngine {
    /// Metal device driving this engine.
    public let device: MTLDevice

    /// Shared Metal command queue to which registered ``VRMAsset`` residency sets are attached.
    public let commandQueue: MTLCommandQueue

    /// Pipeline and rendering configuration shared across managed avatar contexts.
    public let config: RendererConfig

    private var instanceRenderers: [ObjectIdentifier: VRMRenderer] = [:]
    private var attachedAssetIDs = Set<ObjectIdentifier>()

    /// Optional performance tracker attached to the primary avatar context.
    public var performanceTracker: PerformanceTracker? {
        didSet {
            primaryRenderer?.performanceTracker = performanceTracker
        }
    }

    private weak var primaryRenderer: VRMRenderer?

    /// Creates a shared multi-avatar render engine.
    public init(device: MTLDevice, commandQueue: MTLCommandQueue? = nil, config: RendererConfig = RendererConfig()) {
        self.device = device
        self.commandQueue = commandQueue ?? MetalQueueFactory.makeCommandQueue(device: device)!
        self.config = config
    }

    /// Registers an immutable ``VRMAsset``'s `MTLResidencySet` with this engine's command queue.
    public func registerAsset(_ asset: VRMAsset) {
        let id = ObjectIdentifier(asset)
        if attachedAssetIDs.insert(id).inserted {
            asset.attachResidency(to: commandQueue)
        }
    }

    /// Unregisters a ``VRMAsset``'s `MTLResidencySet` from this engine's command queue.
    public func unregisterAsset(_ asset: VRMAsset) {
        let id = ObjectIdentifier(asset)
        if attachedAssetIDs.remove(id) != nil {
            asset.detachResidency(from: commandQueue)
        }
    }

    /// Returns or lazily creates the managed ``VRMRenderer`` context for `instance`.
    public func renderer(for instance: VRMInstance) -> VRMRenderer {
        registerAsset(instance.asset)
        let id = ObjectIdentifier(instance)
        if let existing = instanceRenderers[id] {
            syncInstanceSettings(instance, to: existing)
            return existing
        }
        let r = VRMRenderer(device: device, config: config)
        r.expressionController = instance.expressionController
        r.lookAtController = instance.lookAtController
        r.loadModel(instance.runtimeModel)
        syncInstanceSettings(instance, to: r)
        if primaryRenderer == nil {
            primaryRenderer = r
            r.performanceTracker = performanceTracker
        }
        instanceRenderers[id] = r
        return r
    }

    /// Releases cached per-instance rendering resources for `instance`.
    public func removeInstance(_ instance: VRMInstance) {
        instanceRenderers.removeValue(forKey: ObjectIdentifier(instance))
    }

    private func syncInstanceSettings(_ instance: VRMInstance, to renderer: VRMRenderer) {
        renderer.enableSpringBone = instance.enableSpringBone
        renderer.springBoneQuality = instance.springBoneQuality
        renderer.simulationDeltaTime = instance.simulationDeltaTime
    }

    /// Encodes all `instances` into a single shared compute pass and a single shared render pass.
    public func encodeFrame(
        instances: [VRMInstance],
        to colorTexture: MTLTexture,
        depth depthTexture: MTLTexture,
        viewMatrix: simd_float4x4,
        projectionMatrix: simd_float4x4,
        commandBuffer: MTLCommandBuffer,
        renderPassDescriptor: MTLRenderPassDescriptor,
        skipPreDrawTransformUpdate: Bool = false
    ) {
        guard !instances.isEmpty else { return }
        var renderers: [VRMRenderer] = []
        renderers.reserveCapacity(instances.count)
        for instance in instances {
            let r = renderer(for: instance)
            r.viewMatrix = viewMatrix
            r.projectionMatrix = projectionMatrix
            r.skipPreDrawTransformUpdate = skipPreDrawTransformUpdate
            renderers.append(r)
        }
        VRMRenderer.drawComposite(
            renderers: renderers,
            to: colorTexture,
            depth: depthTexture,
            commandBuffer: commandBuffer,
            renderPassDescriptor: renderPassDescriptor
        )
    }

    /// Encodes all `instances` across stereo / multi-view visionOS compositor targets,
    /// simulating physics, morphs, and pre-skinning once and rasterizing one shared pass per view.
    public func encodeCompositorViews(
        instances: [VRMInstance],
        views: [CompositorViewTarget],
        commandBuffer: MTLCommandBuffer,
        skipPreDrawTransformUpdate: Bool = false
    ) {
        guard !instances.isEmpty, !views.isEmpty else { return }
        if instances.count == 1 {
            let r = renderer(for: instances[0])
            r.skipPreDrawTransformUpdate = skipPreDrawTransformUpdate
            r.encodeCompositorViews(commandBuffer: commandBuffer, views: views)
            return
        }
        for (viewIdx, view) in views.enumerated() {
            var renderers: [VRMRenderer] = []
            renderers.reserveCapacity(instances.count)
            for instance in instances {
                let r = renderer(for: instance)
                r.viewMatrix = view.viewMatrix
                r.projectionMatrix = view.projectionMatrix
                r.skipPreDrawTransformUpdate = skipPreDrawTransformUpdate || viewIdx > 0
                if viewIdx > 0 {
                    r.simulationDeltaTime = 0
                }
                renderers.append(r)
            }
            VRMRenderer.drawComposite(
                renderers: renderers,
                to: view.colorTexture,
                depth: view.depthTexture,
                commandBuffer: commandBuffer,
                renderPassDescriptor: view.renderPassDescriptor
            )
            if viewIdx > 0 {
                for instance in instances {
                    let r = renderer(for: instance)
                    r.simulationDeltaTime = instance.simulationDeltaTime
                }
            }
        }
    }
}
