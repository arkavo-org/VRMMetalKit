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
import Metal
import simd

/// Draws avatars for an editor and answers "what is under this pixel".
///
/// A viewport wraps the same renderer calls a game uses. Frames drawn with no pending
/// query and no inspection layer encode exactly the commands `drawOffscreen` or
/// `drawComposite` would.
///
/// ```swift
/// let viewport = try VRMEditorViewport(device: device, colorPixelFormat: .bgra8Unorm)
/// viewport.requestHit(at: [x, y]) { hit in … }          // UI thread, returns at once
/// viewport.draw([renderer], to: color, depth: depth,     // render thread
///               commandBuffer: commandBuffer, renderPassDescriptor: pass)
/// ```
public final class VRMEditorViewport: @unchecked Sendable {
    /// Inspection layers. Set from the thread that calls ``draw(_:to:depth:commandBuffer:renderPassDescriptor:)``.
    public let overlay: VRMViewportOverlay
    /// How queries choose among stacked translucent layers.
    public var blendedSelectionPolicy: VRMBlendedSelectionPolicy {
        get { lock.withLock { policy } }
        set { lock.withLock { policy = newValue } }
    }

    private var policy: VRMBlendedSelectionPolicy = .dominantContribution

    private struct Request {
        let id: UInt64
        let pixel: SIMD2<Int>
        let handler: @Sendable (VRMSurfaceHit?) -> Void
    }

    private let picker: VRMSurfacePicker
    private let lock = NSLock()
    private var nextRequestID: UInt64 = 0
    private var pending: Request?
    private var latestID: UInt64 = 0
    private var latest: VRMSurfaceHit?
    /// Weak, so that a later model at a freed model's address does not inherit its map.
    private struct SourceMap {
        weak var model: VRMModel?
        let map: VRMSurfaceSourceMap
    }
    private var sourceMaps: [ObjectIdentifier: SourceMap] = [:]

    /// - Throws: ``VRMEditorViewportError/unsupportedDevice(_:)`` on GPUs without
    ///   barycentric coordinates, or a pipeline error.
    public init(device: MTLDevice, colorPixelFormat: MTLPixelFormat) throws {
        picker = try VRMSurfacePicker(device: device)
        overlay = try VRMViewportOverlay(device: device, colorPixelFormat: colorPixelFormat)
    }

    /// The most recently completed query result. Never waits for the GPU.
    public var latestHit: VRMSurfaceHit? { lock.withLock { latest } }

    /// Attaches the host's triangle-to-source sidecar for one model instance, or removes it.
    /// Replace it together with the geometry it describes. It is released with the model.
    public func setSourceMap(_ map: VRMSurfaceSourceMap?, for model: VRMModel) {
        lock.withLock {
            sourceMaps = sourceMaps.filter { $0.value.model != nil }
            sourceMaps[ObjectIdentifier(model)] = map.map { SourceMap(model: model, map: $0) }
        }
    }

    /// Gives `model` the map of `build`, whose content it now shows. Keeps its own when
    /// `build` has none.
    func moveSourceMap(from build: VRMModel, to model: VRMModel) {
        guard build !== model else { return }
        lock.withLock {
            guard let entry = sourceMaps.removeValue(forKey: ObjectIdentifier(build)), entry.model === build else { return }
            sourceMaps[ObjectIdentifier(model)] = SourceMap(model: model, map: entry.map)
        }
    }

    func sourceMap(for model: VRMModel) -> VRMSurfaceSourceMap? {
        lock.withLock {
            guard let entry = sourceMaps[ObjectIdentifier(model)], entry.model === model else { return nil }
            return entry.map
        }
    }

    var sourceMapCount: Int { lock.withLock { sourceMaps.count } }

    /// Asks for the surface under `pixel` (origin top-left, in drawable pixels) in the next
    /// frame drawn.
    ///
    /// Only the newest request survives until that frame, so this can be called on every
    /// pointer move; a replaced request's `handler` is not called. `handler` runs on a Metal
    /// completion thread, with `nil` when nothing covers the pixel.
    public func requestHit(at pixel: SIMD2<Int>, handler: @escaping @Sendable (VRMSurfaceHit?) -> Void = { _ in }) {
        lock.withLock {
            nextRequestID += 1
            pending = Request(id: nextRequestID, pixel: pixel, handler: handler)
        }
    }

    /// Draws `renderers` into the attachments of `renderPassDescriptor`, then answers the
    /// pending query and adds the enabled overlay layers in the same command buffer.
    ///
    /// Overlays go onto the resolve texture when there is one, otherwise onto the colour
    /// attachment, which must then be single-sample and stored. They are left out of
    /// multisampled frames that are never resolved.
    public func draw(
        _ renderers: [VRMRenderer],
        to color: MTLTexture,
        depth: MTLTexture,
        commandBuffer: MTLCommandBuffer,
        renderPassDescriptor: MTLRenderPassDescriptor
    ) {
        let request = lock.withLock {
            defer { pending = nil }
            return pending
        }
        let recorder = request != nil || overlay.needsDrawRecords ? VRMDrawRecorder() : nil
        if request != nil { recorder?.sourceMap = sourceMap(for:) }
        for renderer in renderers { renderer.drawRecorder = recorder }
        defer { for renderer in renderers { renderer.drawRecorder = nil } }
        if renderers.count == 1 {
            renderers[0].drawOffscreen(
                to: color, depth: depth, commandBuffer: commandBuffer, renderPassDescriptor: renderPassDescriptor)
        } else {
            VRMRenderer.drawComposite(
                renderers: renderers, to: color, depth: depth,
                commandBuffer: commandBuffer, renderPassDescriptor: renderPassDescriptor)
        }

        if let request {
            answer(request, renderers: renderers, draws: recorder?.draws ?? [], maps: recorder?.maps ?? [:],
                   size: [color.width, color.height], commandBuffer: commandBuffer)
        }
        if overlay.isActive {
            let target = renderPassDescriptor.colorAttachments[0].resolveTexture ?? color
            if target.sampleCount == 1 {
                do {
                    try overlay.encode(
                        renderers: renderers, draws: recorder?.draws ?? [], over: target, commandBuffer: commandBuffer)
                } catch {
                    vrmLog("[VRMEditorViewport] overlay skipped: \(error.localizedDescription)")
                }
            }
        }
    }

    private func answer(
        _ request: Request,
        renderers: [VRMRenderer],
        draws: [VRMDrawRecorder.Draw],
        maps: [ObjectIdentifier: VRMSurfaceSourceMap],
        size: SIMD2<Int>,
        commandBuffer: MTLCommandBuffer
    ) {
        let finish: @Sendable (VRMSurfaceHit?) -> Void = { [weak self] hit in
            var hit = hit
            if let found = hit, found.attachment == nil {
                hit?.source = maps[found.frame.model]?.entry(
                    mesh: found.mesh, primitive: found.primitive, triangle: found.triangle)
            }
            self?.store(hit, id: request.id)
            request.handler(hit)
        }
        let inside = request.pixel.x >= 0 && request.pixel.y >= 0
            && request.pixel.x < size.x && request.pixel.y < size.y
        var frames: [ObjectIdentifier: VRMDrawnFrame] = [:]
        for renderer in renderers { frames[ObjectIdentifier(renderer)] = renderer.lastDrawnFrame }
        guard inside, !draws.isEmpty, picker.encode(
            at: request.pixel, viewport: size, draws: draws, frames: frames,
            reverseZ: renderers.contains(where: \.useReverseZ), policy: blendedSelectionPolicy,
            commandBuffer: commandBuffer, completion: finish) else {
            commandBuffer.addCompletedHandler { _ in finish(nil) }
            return
        }
    }

    private func store(_ hit: VRMSurfaceHit?, id: UInt64) {
        lock.withLock {
            guard id > latestID else { return }
            latestID = id
            latest = hit
        }
    }
}
