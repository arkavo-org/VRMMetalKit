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

/// Draws any number of ``VRMInstance`` avatars into one render pass.
///
/// The engine keeps one `VRMRenderer` per instance (created on first use) and encodes a frame
/// with ``VRMRenderer/drawComposite(renderers:to:depth:commandBuffer:renderPassDescriptor:)``:
/// every avatar's SpringBone work in one compute encoder, then morphs (and pre-skinning,
/// when ``RendererConfig/enableComputePreSkinning`` is on) in small extra render passes, then
/// all avatars in one render encoder. With ``RendererConfig/vertexStageDeformation`` off, the
/// morph and pre-skinning work joins the compute encoder instead. For stereo (visionOS) rendering of a single avatar, use
/// `renderer(for:)` and ``VRMRenderer/encodeCompositorViews(commandBuffer:views:)``.
///
/// ``registerAsset(_:)`` attaches the asset's residency set to ``commandQueue``; it applies to
/// command buffers the host makes from that queue.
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
    ///
    /// Returns `nil` when `commandQueue` is omitted and `device` cannot create a command queue.
    public init?(device: MTLDevice, commandQueue: MTLCommandQueue? = nil, config: RendererConfig = RendererConfig()) {
        guard let queue = commandQueue ?? MetalQueueFactory.makeCommandQueue(device: device) else {
            return nil
        }
        self.device = device
        self.commandQueue = queue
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

    /// Encodes all `instances` into one compute pass and one render pass on `commandBuffer`,
    /// plus the extra passes that ``RendererConfig/vertexStageDeformation`` adds.
    /// Attachments and load/store actions come from `renderPassDescriptor` unchanged.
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
}
