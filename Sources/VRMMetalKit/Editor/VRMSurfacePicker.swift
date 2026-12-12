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

/// The surface under one pixel of a drawn frame.
///
/// Indices refer to the model as it was drawn (``frame``). After a topology change they may
/// name something else, so compare ``frame`` with the current ``VRMModel/revision`` before
/// reusing a hit.
public struct VRMSurfaceHit: Sendable, Equatable {
    /// One joint's share of the deformation at the hit point.
    public struct SkinInfluence: Sendable, Equatable {
        /// Index into `VRMModel.nodes` (or the attachment's nodes).
        public let node: Int
        public let nodeName: String?
        /// Interpolated weight; a hit's influences sum to 1.
        public let weight: Float
    }

    /// The frame, model instance and revision the hit belongs to.
    public let frame: VRMDrawnFrame
    /// Pixel that was queried, origin top-left.
    public let pixel: SIMD2<Int>
    /// Index into `VRMModel.nodes` of the node that draws the mesh.
    public let node: Int
    public let nodeName: String?
    public let mesh: Int
    public let meshName: String?
    /// Primitive index within the mesh.
    public let primitive: Int
    public let material: Int?
    public let materialName: String
    /// Triangle index within the primitive.
    public let triangle: Int
    /// The triangle's vertex indices.
    public let vertices: SIMD3<UInt32>
    /// Perspective-correct weights of ``vertices``; they sum to 1.
    public let barycentrics: SIMD3<Float>
    /// Interpolated `TEXCOORD_0`, before any texture transform or UV animation.
    public let uv: SIMD2<Float>?
    /// Displayed (morphed, skinned, posed) surface point in world space, metres.
    public let worldPosition: SIMD3<Float>
    /// Joints deforming the hit point, largest weight first. Empty for rigid meshes.
    public let influences: [SkinInfluence]
    /// `true` when the visible pixel belongs to the surface's MToon outline hull.
    public let isOutline: Bool
    public let isFrontFacing: Bool
    /// Share of the final pixel this layer contributes, after the layers drawn over it.
    public let contribution: Float
    /// Name of the attached accessory the surface belongs to; `nil` for the avatar itself.
    /// Node and mesh indices then refer to the attachment.
    public let attachment: String?
    /// The host's source range covering the triangle, when the host supplied a
    /// ``VRMSurfaceSourceMap`` that has one.
    public internal(set) var source: VRMSurfaceSourceMap.Entry?
}

/// A spring chain that moves a picked surface.
public struct VRMSurfaceSpring: Sendable, Equatable {
    /// Index into `VRMSpringBone.springs`.
    public let spring: Int
    public let name: String?
    /// The chain's nodes from root to tip.
    public let joints: [Int]
    public let jointNames: [String]
    /// Share of the hit's skin influence on the chain's joints.
    public let weight: Float
}

extension VRMModel {
    /// The spring chains whose joints influence `hit`, largest share first.
    ///
    /// Empty for attachments, and for a hit taken before the node list changed.
    public func springs(moving hit: VRMSurfaceHit) -> [VRMSurfaceSpring] {
        guard hit.attachment == nil, hit.frame.model == ObjectIdentifier(self) else { return [] }
        return withLock {
            guard hit.frame.revision.topology == topologyRevision else { return [] }
            let influences = Dictionary(hit.influences.map { ($0.node, $0.weight) }, uniquingKeysWith: +)
            return (springBone?.springs ?? []).enumerated().compactMap { index, spring -> VRMSurfaceSpring? in
                let joints = spring.joints.map(\.node)
                let weight = Set(joints).reduce(Float(0)) { $0 + (influences[$1] ?? 0) }
                guard weight > 0 else { return nil }
                return VRMSurfaceSpring(
                    spring: index, name: spring.name, joints: joints,
                    jointNames: joints.map { nodes[safe: $0]?.name ?? "node \($0)" }, weight: weight)
            }
            .sorted { ($0.weight, $1.spring) > ($1.weight, $0.spring) }
        }
    }
}

/// A host-supplied sidecar that maps drawn triangles back to whatever authored them.
///
/// VRMMetalKit only stores and returns the host's identifiers.
public struct VRMSurfaceSourceMap: Sendable, Equatable, Codable {
    public struct Entry: Sendable, Equatable, Codable {
        public var mesh: Int
        public var primitive: Int
        /// Triangles this source produced; `nil` covers the whole primitive.
        public var triangles: Range<Int>?
        /// Opaque identifier owned by the host.
        public var source: String

        public init(mesh: Int, primitive: Int, triangles: Range<Int>? = nil, source: String) {
            self.mesh = mesh
            self.primitive = primitive
            self.triangles = triangles
            self.source = source
        }
    }

    public var entries: [Entry]

    public init(entries: [Entry] = []) { self.entries = entries }

    /// The most specific entry covering a triangle: the shortest matching range, then a
    /// whole-primitive entry.
    public func entry(mesh: Int, primitive: Int, triangle: Int) -> Entry? {
        entries
            .filter { $0.mesh == mesh && $0.primitive == primitive && ($0.triangles?.contains(triangle) ?? true) }
            .min { ($0.triangles?.count ?? .max) < ($1.triangles?.count ?? .max) }
    }
}

/// How a query chooses between translucent layers stacked under one pixel.
///
/// Opaque and alpha-masked surfaces always count as fully covering; fragments the beauty
/// pass discards or depth-rejects are never candidates.
public enum VRMBlendedSelectionPolicy: Sendable, Equatable {
    /// The layer that contributes most to the final colour. A faint hair margin does not
    /// steal a click from the skin that is visible through it.
    case dominantContribution
    /// The last layer drawn whose own alpha is at least `minimumAlpha`, however much shows through.
    case frontmost(minimumAlpha: Float)
}

/// Why a viewport query or pass could not run.
public enum VRMEditorViewportError: Error, Equatable {
    case unsupportedDevice(String)
    case allocationFailed(String)
    case unsupportedCapture(String)
}

extension VRMEditorViewportError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .unsupportedDevice(let name):
            return """
            ❌ Surface picking is not supported

            GPU '\(name)' has no barycentric-coordinate support (Apple GPU family 7 or later is required).

            Suggestion: Run the editor viewport on an Apple Silicon Mac or an A14-class or newer device, not in a simulator.
            """
        case .allocationFailed(let what):
            return """
            ❌ Editor viewport allocation failed

            Metal could not create: \(what)

            Suggestion: Reduce the viewport size or release other Metal resources.
            """
        case .unsupportedCapture(let reason):
            return """
            ❌ Frame capture cannot be set up

            \(reason)

            Suggestion: Use a size of at least 1x1 and an 8-bit RGBA or BGRA colour format in RendererConfig.colorPixelFormat.
            """
        }
    }
}

/// Resolves the visible surface under a pixel by replaying the frame's own draws into a
/// 2x2-pixel target.
///
/// The target covers the pixel's shading quad, so texture derivatives match the beauty
/// pass. Work is one pass clipped to four pixels, encoded in the frame's command buffer and
/// read back when that buffer completes; nothing waits on the GPU. With MSAA, the surface at
/// the pixel centre is returned.
final class VRMSurfacePicker {
    private static let surfaceStride = MemoryLayout<SIMD4<UInt32>>.stride
    private static let resultLength = surfaceStride * 4 + MemoryLayout<SIMD4<Float>>.stride * 4

    private let device: MTLDevice
    private let pipelines: VRMReplayPipelines
    private let surface: MTLTexture
    private let position: MTLTexture
    private let depth: MTLTexture

    init(device: MTLDevice) throws {
        guard device.supportsShaderBarycentricCoordinates else {
            throw VRMEditorViewportError.unsupportedDevice(device.name)
        }
        self.device = device
        pipelines = try VRMReplayPipelines(
            device: device, fragment: "editor_pick_fragment",
            colorFormats: [.rgba32Uint, .rgba32Float], depthFormat: .depth32Float)
        func target(_ format: MTLPixelFormat, _ label: String) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: 2, height: 2, mipmapped: false)
            descriptor.usage = .renderTarget
            descriptor.storageMode = .private
            guard let texture = device.makeTexture(descriptor: descriptor) else {
                throw VRMEditorViewportError.allocationFailed("\(label) (2x2)")
            }
            texture.label = label
            return texture
        }
        surface = try target(.rgba32Uint, "VRM Pick Surface")
        position = try target(.rgba32Float, "VRM Pick Position")
        depth = try target(.depth32Float, "VRM Pick Depth")
    }

    /// Encodes the query and calls `completion` once from the command buffer's completion
    /// handler, with `nil` when no surface covers the pixel. Returns `false`, without
    /// calling `completion`, when nothing could be encoded.
    func encode(
        at pixel: SIMD2<Int>,
        viewport: SIMD2<Int>,
        draws: [VRMDrawRecorder.Draw],
        frames: [ObjectIdentifier: VRMDrawnFrame],
        reverseZ: Bool,
        policy: VRMBlendedSelectionPolicy,
        commandBuffer: MTLCommandBuffer,
        completion: @escaping @Sendable (VRMSurfaceHit?) -> Void
    ) -> Bool {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = surface
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[1].texture = position
        pass.colorAttachments[1].loadAction = .clear
        pass.colorAttachments[1].storeAction = .store
        pass.colorAttachments[1].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = reverseZ ? 0 : 1

        guard let result = device.makeBuffer(length: Self.resultLength, options: .storageModeShared),
              let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { return false }
        encoder.label = "VRM Pick"
        let quad = SIMD2(pixel.x & ~1, pixel.y & ~1)
        encoder.setViewport(MTLViewport(
            originX: Double(-quad.x), originY: Double(-quad.y),
            width: Double(viewport.x), height: Double(viewport.y), znear: 0, zfar: 1))

        var constants = EditorDrawConstants()
        if case .frontmost(let minimumAlpha) = policy {
            constants.frontmostPolicy = 1
            constants.minimumAlpha = max(minimumAlpha, 1e-4)
        }
        for (index, draw) in draws.enumerated() {
            constants.drawID = UInt32(index + 1)
            pipelines.encode(draw, constants: constants, into: encoder)
        }
        encoder.endEncoding()

        guard let blit = commandBuffer.makeBlitCommandEncoder() else { return false }
        blit.label = "VRM Pick Readback"
        let size = MTLSize(width: 2, height: 2, depth: 1)
        blit.copy(from: surface, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: size,
                  to: result, destinationOffset: 0, destinationBytesPerRow: Self.surfaceStride * 2,
                  destinationBytesPerImage: Self.surfaceStride * 4)
        blit.copy(from: position, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(), sourceSize: size,
                  to: result, destinationOffset: Self.surfaceStride * 4, destinationBytesPerRow: Self.surfaceStride * 2,
                  destinationBytesPerImage: Self.surfaceStride * 4)
        blit.endEncoding()

        let candidates = draws.map { Candidate($0, frame: frames[ObjectIdentifier($0.renderer)]) }
        let texel = (pixel.y & 1) * 2 + (pixel.x & 1)
        let query = Query(result: result, texel: texel, pixel: pixel, candidates: candidates)
        commandBuffer.addCompletedHandler { _ in completion(query.resolve()) }
        return true
    }

    /// What resolving needs from a draw, copied while the model is locked so nothing live is
    /// read on the completion thread.
    private struct Candidate {
        let frame: VRMDrawnFrame?
        let node: Int
        let nodeName: String?
        let mesh: Int
        let meshName: String?
        let primitive: Int
        let material: Int?
        let materialName: String
        let attachment: String?
        let isOutline: Bool
        let geometry: VRMDrawRecorder.Geometry
        let joints: [(index: Int, name: String?)]

        init(_ draw: VRMDrawRecorder.Draw, frame: VRMDrawnFrame?) {
            self.frame = frame
            node = draw.node.index
            nodeName = draw.node.name
            mesh = draw.meshIndex
            meshName = draw.mesh.name
            primitive = draw.primitiveIndex
            material = draw.materialIndex
            materialName = draw.materialName
            attachment = draw.attachment.map { $0.name ?? "attachment" }
            isOutline = draw.pass.isOutline
            geometry = draw.geometry
            joints = draw.skin?.joints.map { ($0.index, $0.name) } ?? []
        }
    }

    private struct Query: @unchecked Sendable {
        let result: MTLBuffer
        let texel: Int
        let pixel: SIMD2<Int>
        let candidates: [Candidate]

        func resolve() -> VRMSurfaceHit? {
            let surface = result.contents().load(
                fromByteOffset: texel * surfaceStride, as: SIMD4<UInt32>.self)
            let position = result.contents().load(
                fromByteOffset: surfaceStride * 4 + texel * surfaceStride, as: SIMD4<Float>.self)
            let drawID = Int(surface.x & 0x7FFF_FFFF)
            guard drawID > 0, candidates.indices.contains(drawID - 1) else { return nil }
            let draw = candidates[drawID - 1]
            let triangle = Int(surface.y)
            guard let frame = draw.frame, let vertices = draw.geometry.vertices(ofTriangle: triangle) else { return nil }
            let y = Float(bitPattern: surface.z), z = Float(bitPattern: surface.w)
            let barycentrics = SIMD3<Float>(1 - y - z, y, z)

            var uv: SIMD2<Float>?
            var weights: [Int: Float] = [:]
            if let buffer = draw.geometry.attributes {
                let attributes = buffer.contents().bindMemory(
                    to: VRMAttributeVertex.self, capacity: draw.geometry.vertexCount)
                var sum = SIMD2<Float>.zero
                for corner in 0..<3 {
                    let vertex = attributes[Int(vertices[corner])]
                    sum += vertex.texCoord * barycentrics[corner]
                    guard !draw.joints.isEmpty else { continue }
                    let vertexWeights = vertex.weights
                    for slot in 0..<4 where vertexWeights[slot] > 0 {
                        weights[Int(vertex.joints[slot]), default: 0] += vertexWeights[slot] * barycentrics[corner]
                    }
                }
                if draw.geometry.hasTexCoords { uv = sum }
            }
            let total = weights.values.reduce(0, +)
            let influences = weights
                .filter { draw.joints.indices.contains($0.key) && $0.value > 1e-5 }
                .map { VRMSurfaceHit.SkinInfluence(
                    node: draw.joints[$0.key].index, nodeName: draw.joints[$0.key].name,
                    weight: total > 0 ? $0.value / total : 0) }
                .sorted { ($0.weight, $1.node) > ($1.weight, $0.node) }

            return VRMSurfaceHit(
                frame: frame, pixel: pixel,
                node: draw.node, nodeName: draw.nodeName, mesh: draw.mesh, meshName: draw.meshName,
                primitive: draw.primitive, material: draw.material, materialName: draw.materialName,
                triangle: triangle, vertices: vertices, barycentrics: barycentrics, uv: uv,
                worldPosition: SIMD3(position.x, position.y, position.z), influences: influences,
                isOutline: draw.isOutline, isFrontFacing: surface.x & 0x8000_0000 != 0,
                contribution: position.w, attachment: draw.attachment, source: nil)
        }
    }
}
