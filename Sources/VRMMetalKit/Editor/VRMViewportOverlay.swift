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

/// Identifies one drawn primitive for selection and inspection.
public struct VRMSurfaceSelection: Sendable, Hashable {
    /// The model instance, as in ``VRMDrawnFrame/model``.
    public var model: ObjectIdentifier
    public var node: Int
    public var mesh: Int
    public var primitive: Int

    public init(model: VRMModel, node: Int, mesh: Int, primitive: Int) {
        self.model = ObjectIdentifier(model)
        self.node = node
        self.mesh = mesh
        self.primitive = primitive
    }

    /// Selects the primitive a hit landed on. `nil` for attachments, whose indices do not
    /// refer to the avatar.
    public init?(_ hit: VRMSurfaceHit) {
        guard hit.attachment == nil else { return nil }
        model = hit.frame.model
        node = hit.node
        mesh = hit.mesh
        primitive = hit.primitive
    }
}

/// Editor drawing layered over a finished frame. Everything is off by default.
public struct VRMInspectionOptions: OptionSet, Sendable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    /// Silhouette line around the selected primitive, drawn through occluders.
    public static let selectionOutline = VRMInspectionOptions(rawValue: 1 << 0)
    /// Deformed vertex normals of the selected primitive.
    public static let normals = VRMInspectionOptions(rawValue: 1 << 1)
    /// Selected primitive coloured by `TEXCOORD_0` (red = U, green = V, per glTF, fractional part).
    /// Surfaces in front of it hide it.
    public static let uvs = VRMInspectionOptions(rawValue: 1 << 2)
    /// Selected primitive coloured by its weight on ``VRMViewportOverlay/weightNode``, blue 0 to red 1.
    /// Surfaces in front of it hide it.
    public static let weights = VRMInspectionOptions(rawValue: 1 << 3)
    /// X/Y/Z axes of every joint of the selected primitive's skin, or of the humanoid bones
    /// when nothing is selected.
    public static let boneAxes = VRMInspectionOptions(rawValue: 1 << 4)
    /// Pivot crosses and parent links for the same joints.
    public static let pivots = VRMInspectionOptions(rawValue: 1 << 5)
    /// Lines from undeformed to morphed vertex positions, through the current skinning.
    public static let morphDeltas = VRMInspectionOptions(rawValue: 1 << 6)
    /// Authored colliders in green, runtime-synthesised ones in magenta, containment ones in yellow.
    public static let colliders = VRMInspectionOptions(rawValue: 1 << 7)
    /// Spring chains, with each joint's hit radius.
    public static let springPaths = VRMInspectionOptions(rawValue: 1 << 8)
    /// Floor line and grid at world Y = 0, 0.1 m spacing.
    public static let floor = VRMInspectionOptions(rawValue: 1 << 9)

    static let geometry: VRMInspectionOptions = [
        .normals, .uvs, .weights, .boneAxes, .pivots, .morphDeltas, .colliders, .springPaths, .floor,
    ]
    static let fills: VRMInspectionOptions = [.uvs, .weights]
}

/// World-space lines and triangles, metres.
public struct VRMOverlayGeometry: Sendable {
    /// Mirrors `EditorSegment` in EditorShaders.metal.
    public struct Segment: Sendable {
        var startAndWidth: SIMD4<Float>
        var end: SIMD4<Float>
        var color: SIMD4<Float>

        /// - Parameter width: Line width in pixels.
        public init(_ start: SIMD3<Float>, _ end: SIMD3<Float>, color: SIMD4<Float>, width: Float = 1.5) {
            startAndWidth = SIMD4(start, width)
            self.end = SIMD4(end, 1)
            self.color = color
        }

        public var start: SIMD3<Float> { SIMD3(startAndWidth.x, startAndWidth.y, startAndWidth.z) }
        public var finish: SIMD3<Float> { SIMD3(end.x, end.y, end.z) }
    }

    /// Mirrors `EditorColoredVertex` in EditorShaders.metal.
    public struct Vertex: Sendable {
        var position: SIMD4<Float>
        var color: SIMD4<Float>

        public init(_ position: SIMD3<Float>, color: SIMD4<Float>) {
            self.position = SIMD4(position, 1)
            self.color = color
        }
    }

    public var segments: [Segment] = []
    /// Three vertices per triangle.
    public var triangles: [Vertex] = []

    public init() {}

    public var isEmpty: Bool { segments.isEmpty && triangles.isEmpty }

    /// Three great circles of a sphere placed by `transform`.
    mutating func addSphere(_ transform: float4x4, center: SIMD3<Float>, radius: Float, color: SIMD4<Float>) {
        for (u, v) in [(SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0)), ([0, 1, 0], [0, 0, 1]), ([0, 0, 1], [1, 0, 0])] {
            addArc(transform, center: center, u: u * radius, v: v * radius, from: 0, to: 2 * .pi, color: color)
        }
    }

    mutating func addCapsule(
        _ transform: float4x4, from a: SIMD3<Float>, to b: SIMD3<Float>, radius: Float, color: SIMD4<Float>
    ) {
        let axis = b - a
        guard simd_length(axis) > 1e-6 else {
            addSphere(transform, center: a, radius: radius, color: color)
            return
        }
        let w = simd_normalize(axis)
        let u = simd_normalize(simd_cross(w, abs(w.y) < 0.9 ? [0, 1, 0] : [1, 0, 0])) * radius
        let v = simd_cross(w, u)
        for center in [a, b] {
            addArc(transform, center: center, u: u, v: v, from: 0, to: 2 * .pi, color: color)
        }
        for side in [u, v] {
            addArc(transform, center: b, u: side, v: w * radius, from: 0, to: .pi, color: color)
            addArc(transform, center: a, u: side, v: -w * radius, from: 0, to: .pi, color: color)
            for sign: Float in [1, -1] {
                segments.append(Segment(
                    transform.point(a + side * sign), transform.point(b + side * sign), color: color))
            }
        }
    }

    private mutating func addArc(
        _ transform: float4x4, center: SIMD3<Float>, u: SIMD3<Float>, v: SIMD3<Float>,
        from start: Float, to end: Float, color: SIMD4<Float>
    ) {
        let steps = max(4, Int((end - start) / (.pi / 12)))
        var previous = transform.point(center + u * cos(start) + v * sin(start))
        for step in 1...steps {
            let angle = start + (end - start) * Float(step) / Float(steps)
            let next = transform.point(center + u * cos(angle) + v * sin(angle))
            segments.append(Segment(previous, next, color: color))
            previous = next
        }
    }
}

extension float4x4 {
    func point(_ p: SIMD3<Float>) -> SIMD3<Float> {
        let result = self * SIMD4(p, 1)
        return SIMD3(result.x, result.y, result.z)
    }

    func direction(_ d: SIMD3<Float>) -> SIMD3<Float> {
        let result = self * SIMD4(d, 0)
        return SIMD3(result.x, result.y, result.z)
    }
}

/// One primitive's vertices on the CPU, deformed the way the GPU draws them: the same
/// strongest-eight morph selection, then linear blend skinning with the nodes' current
/// world transforms. World space, metres.
public struct VRMDeformedSurface: Sendable {
    public let positions: [SIMD3<Float>]
    /// Positions with every morph weight at zero.
    public let unmorphedPositions: [SIMD3<Float>]
    /// Unit normals. Morph targets do not change them, as in the renderer.
    public let normals: [SIMD3<Float>]
    public let uvs: [SIMD2<Float>]
    /// Per-vertex weight keyed by node index, aligned with ``positions``.
    let influences: [[Int: Float]]
    /// Vertex indices, three per triangle.
    public let triangles: [SIMD3<UInt32>]

    /// Reads the selected primitive from `renderer`'s model. `nil` when the selection does
    /// not exist in it or its buffers are not CPU-readable.
    public init?(_ selection: VRMSurfaceSelection, renderer: VRMRenderer) {
        guard let model = renderer.model, ObjectIdentifier(model) == selection.model else { return nil }
        self.init(selection, renderer: renderer, model: model)
    }

    private init?(_ selection: VRMSurfaceSelection, renderer: VRMRenderer, model: VRMModel) {
        model.lock.lock()
        defer { model.lock.unlock() }
        guard let node = model.nodes[safe: selection.node],
              let primitive = model.meshes[safe: selection.mesh]?.primitives[safe: selection.primitive],
              let positionBuffer = primitive.vertexBuffer, positionBuffer.storageMode != .private,
              let attributeBuffer = primitive.attributeBuffer, attributeBuffer.storageMode != .private else { return nil }
        let count = primitive.vertexCount
        let basePositions = positionBuffer.contents().bindMemory(to: VRMPositionVertex.self, capacity: count)
        let attributes = attributeBuffer.contents().bindMemory(to: VRMAttributeVertex.self, capacity: count)

        let weights = renderer.expressionController?.weightsForMesh(
            selection.mesh, morphCount: primitive.morphTargetCount) ?? []
        let active = weights.enumerated()
            .filter { abs($0.element) > VRMMorphTargetSystem.morphEpsilon }
            .sorted { abs($0.element) > abs($1.element) }
            .prefix(VRMMorphTargetSystem.maxActiveMorphs)

        let skin = node.skin.flatMap { model.skins[safe: $0] }
        let palette = skin.map { skin in
            zip(skin.joints, skin.inverseBindMatrices).map { $0.worldMatrix * $1 }
        }

        var positions: [SIMD3<Float>] = [], unmorphed: [SIMD3<Float>] = [], normals: [SIMD3<Float>] = []
        var uvs: [SIMD2<Float>] = [], influences: [[Int: Float]] = []
        positions.reserveCapacity(count)
        for index in 0..<count {
            let attribute = attributes[index]
            let base = basePositions[index].position
            var morphed = base
            for morph in active {
                morphed += primitive.morphPositionDelta(targetIndex: morph.offset, vertexIndex: index) * morph.element
            }
            var transform = node.worldMatrix
            var vertexInfluences: [Int: Float] = [:]
            if let palette, let skin {
                var sum = float4x4()
                var total: Float = 0
                for slot in 0..<4 {
                    let joint = Int(attribute.joints[slot]), weight = attribute.weights[slot]
                    guard weight > 0, palette.indices.contains(joint) else { continue }
                    sum += palette[joint] * weight
                    total += weight
                    vertexInfluences[skin.joints[joint].index, default: 0] += weight
                }
                if total > 0 {
                    transform = sum * (1 / total)
                    vertexInfluences = vertexInfluences.mapValues { $0 / total }
                }
            }
            positions.append(transform.point(morphed))
            unmorphed.append(transform.point(base))
            let normal = transform.direction(attribute.normal)
            normals.append(simd_length_squared(normal) > 1e-12 ? simd_normalize(normal) : [0, 1, 0])
            uvs.append(attribute.texCoord)
            influences.append(vertexInfluences)
        }
        self.positions = positions
        unmorphedPositions = unmorphed
        self.normals = normals
        self.uvs = uvs
        self.influences = influences

        let geometry = VRMDrawRecorder.Geometry(primitive)
        var triangles: [SIMD3<UInt32>] = []
        var triangle = 0
        while let vertices = geometry.vertices(ofTriangle: triangle) {
            triangles.append(vertices)
            triangle += 1
        }
        self.triangles = triangles
    }

    /// Weight of `node` at `vertex`, 0...1.
    public func weight(ofNode node: Int, atVertex vertex: Int) -> Float { influences[vertex][node] ?? 0 }
}

/// Builds and draws the opt-in inspection layers.
///
/// The overlay is its own pass over a finished, resolved image. The beauty pass is encoded
/// identically whether or not it runs.
public final class VRMViewportOverlay {
    public var options: VRMInspectionOptions = []
    public var selection: VRMSurfaceSelection?
    /// Node whose influence ``VRMInspectionOptions/weights`` shows.
    public var weightNode: Int?
    public var outlineColor = SIMD4<Float>(1, 0.62, 0.1, 1)
    /// Selection outline width in pixels.
    public var outlineWidth: Float = 2.5
    /// Drawn length of normals, metres.
    public var normalLength: Float = 0.01
    /// Drawn length of bone axes, metres.
    public var axisLength: Float = 0.03

    private struct OutlineUniforms {
        var color: SIMD4<Float>
        var width: Float
        var padding: (Float, Float, Float) = (0, 0, 0)
    }

    private struct OverlayUniforms {
        var viewProjection: float4x4
        var viewport: SIMD4<Float>
    }

    private let device: MTLDevice
    private let maskPipelines: VRMReplayPipelines
    private let depthPipelines: VRMReplayPipelines
    private let outlinePipeline: MTLRenderPipelineState
    private let segmentPipeline: MTLRenderPipelineState
    private let trianglePipeline: MTLRenderPipelineState
    private let noDepth: MTLDepthStencilState
    private let fillDepth: (forward: MTLDepthStencilState, reverse: MTLDepthStencilState)
    private var mask: MTLTexture?
    private var depth: MTLTexture?

    public init(device: MTLDevice, colorPixelFormat: MTLPixelFormat) throws {
        self.device = device
        maskPipelines = try VRMReplayPipelines(
            device: device, fragment: "editor_mask_fragment", colorFormats: [.r8Unorm], depthFormat: .invalid)
        depthPipelines = try VRMReplayPipelines(
            device: device, fragment: "editor_mask_fragment", colorFormats: [], depthFormat: .depth32Float)
        let library = try VRMPipelineCache.shared.getLibrary(device: device)
        func pipeline(
            _ vertex: String, _ fragment: String, depthFormat: MTLPixelFormat = .invalid
        ) throws -> MTLRenderPipelineState {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.depthAttachmentPixelFormat = depthFormat
            descriptor.label = "\(fragment) + \(vertex)"
            descriptor.vertexFunction = library.makeFunction(name: vertex)
            descriptor.fragmentFunction = library.makeFunction(name: fragment)
            let color = descriptor.colorAttachments[0]!
            color.pixelFormat = colorPixelFormat
            color.isBlendingEnabled = true
            color.sourceRGBBlendFactor = .sourceAlpha
            color.destinationRGBBlendFactor = .oneMinusSourceAlpha
            color.sourceAlphaBlendFactor = .one
            color.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            return try VRMPipelineCache.shared.getPipelineState(
                device: device, descriptor: descriptor,
                key: "editor|\(fragment)|\(vertex)|\(colorPixelFormat.rawValue)|\(depthFormat.rawValue)")
        }
        outlinePipeline = try pipeline("editor_fullscreen_vertex", "editor_selection_fragment")
        segmentPipeline = try pipeline("editor_segment_vertex", "editor_color_fragment")
        trianglePipeline = try pipeline("editor_triangle_vertex", "editor_color_fragment", depthFormat: .depth32Float)
        func depthState(_ compare: MTLCompareFunction, write: Bool) throws -> MTLDepthStencilState {
            let descriptor = MTLDepthStencilDescriptor()
            descriptor.depthCompareFunction = compare
            descriptor.isDepthWriteEnabled = write
            guard let state = device.makeDepthStencilState(descriptor: descriptor) else {
                throw VRMEditorViewportError.allocationFailed("overlay depth state")
            }
            return state
        }
        noDepth = try depthState(.always, write: false)
        fillDepth = (try depthState(.lessEqual, write: true), try depthState(.greaterEqual, write: true))
    }

    var needsDrawRecords: Bool { selection != nil && !options.isDisjoint(with: [.selectionOutline, .fills]) }
    var isActive: Bool { needsDrawRecords || !options.isDisjoint(with: .geometry) }

    /// World-space geometry for the enabled layers of `renderer`'s current pose.
    public func makeGeometry(for renderer: VRMRenderer) -> VRMOverlayGeometry {
        var geometry = VRMOverlayGeometry()
        guard let model = renderer.model else { return geometry }
        if options.contains(.floor) { Self.addFloor(to: &geometry) }

        let selected = selection.flatMap { $0.model == ObjectIdentifier(model) ? $0 : nil }
        if let selected, !options.isDisjoint(with: [.normals, .uvs, .weights, .morphDeltas]),
           let surface = VRMDeformedSurface(selected, renderer: renderer) {
            addSurface(surface, to: &geometry)
        }
        model.withLock {
            addSkeleton(model, selected: selected, to: &geometry)
            addPhysics(model, to: &geometry)
        }
        return geometry
    }

    private static func addFloor(to geometry: inout VRMOverlayGeometry) {
        for step in -10...10 {
            let offset = Float(step) * 0.1
            let color: SIMD4<Float> = step == 0 ? [0.2, 0.2, 0.2, 0.9] : [0.5, 0.5, 0.5, 0.45]
            geometry.segments.append(.init([offset, 0, -1], [offset, 0, 1], color: color, width: 1))
            geometry.segments.append(.init([-1, 0, offset], [1, 0, offset], color: color, width: 1))
        }
    }

    private func addSurface(_ surface: VRMDeformedSurface, to geometry: inout VRMOverlayGeometry) {
        func fill(_ color: (Int) -> SIMD4<Float>) {
            for triangle in surface.triangles {
                for corner in 0..<3 {
                    let vertex = Int(triangle[corner])
                    geometry.triangles.append(.init(surface.positions[vertex], color: color(vertex)))
                }
            }
        }
        if options.contains(.uvs) {
            fill { vertex in
                let uv = surface.uvs[vertex]
                return [uv.x - floor(uv.x), uv.y - floor(uv.y), 0, 0.85]
            }
        }
        if options.contains(.weights), let weightNode {
            fill { vertex in
                let weight = surface.weight(ofNode: weightNode, atVertex: vertex)
                return [simd_clamp(weight * 2, 0, 1), 1 - abs(weight * 2 - 1), simd_clamp(2 - weight * 2, 0, 1) * 0.9, 0.85]
            }
        }
        for vertex in surface.positions.indices {
            let position = surface.positions[vertex]
            if options.contains(.normals) {
                geometry.segments.append(.init(
                    position, position + surface.normals[vertex] * normalLength, color: [0.2, 0.6, 1, 1], width: 1))
            }
            if options.contains(.morphDeltas) {
                let base = surface.unmorphedPositions[vertex]
                if simd_distance_squared(base, position) > 1e-12 {
                    geometry.segments.append(.init(base, position, color: [1, 0.3, 0.8, 1]))
                }
            }
        }
    }

    private func addSkeleton(_ model: VRMModel, selected: VRMSurfaceSelection?, to geometry: inout VRMOverlayGeometry) {
        guard !options.isDisjoint(with: [.boneAxes, .pivots]) else { return }
        let skinJoints = selected
            .flatMap { model.nodes[safe: $0.node]?.skin }
            .flatMap { model.skins[safe: $0]?.joints }
        let joints = skinJoints
            ?? model.humanoid?.humanBones.values.compactMap { model.nodes[safe: $0.node] }.sorted { $0.index < $1.index }
            ?? []
        let members = Set(joints.map { ObjectIdentifier($0) })
        for joint in joints {
            let origin = joint.worldMatrix.point(.zero)
            if options.contains(.boneAxes) {
                for (axis, color) in [(SIMD3<Float>(1, 0, 0), SIMD4<Float>(1, 0.2, 0.2, 1)),
                                      ([0, 1, 0], [0.2, 0.9, 0.2, 1]), ([0, 0, 1], [0.3, 0.45, 1, 1])] {
                    let direction = joint.worldMatrix.direction(axis)
                    guard simd_length(direction) > 1e-6 else { continue }
                    geometry.segments.append(.init(
                        origin, origin + simd_normalize(direction) * axisLength, color: color, width: 2))
                }
            }
            if options.contains(.pivots) {
                let arm = axisLength * 0.25
                for axis in [SIMD3<Float>(arm, 0, 0), [0, arm, 0], [0, 0, arm]] {
                    geometry.segments.append(.init(origin - axis, origin + axis, color: [1, 1, 1, 1], width: 2))
                }
                if let parent = joint.parent, members.contains(ObjectIdentifier(parent)) {
                    geometry.segments.append(.init(parent.worldMatrix.point(.zero), origin, color: [1, 1, 1, 0.6]))
                }
            }
        }
    }

    private func addPhysics(_ model: VRMModel, to geometry: inout VRMOverlayGeometry) {
        guard let springBone = model.springBone else { return }
        if options.contains(.colliders) {
            let authored = springBone.colliders.map { ($0, SIMD4<Float>(0.2, 0.85, 0.35, 1)) }
            let synthetic = springBone.syntheticColliders.map { ($0, SIMD4<Float>(0.95, 0.25, 0.9, 1)) }
            for (collider, color) in authored + synthetic {
                guard let transform = model.nodes[safe: collider.node]?.worldMatrix else { continue }
                let containment = SIMD4<Float>(0.95, 0.85, 0.2, 1)
                switch collider.shape {
                case .sphere(let offset, let radius):
                    geometry.addSphere(transform, center: offset, radius: radius, color: color)
                case .insideSphere(let offset, let radius):
                    geometry.addSphere(transform, center: offset, radius: radius, color: containment)
                case .capsule(let offset, let radius, let tail):
                    geometry.addCapsule(transform, from: offset, to: tail, radius: radius, color: color)
                case .insideCapsule(let offset, let radius, let tail):
                    geometry.addCapsule(transform, from: offset, to: tail, radius: radius, color: containment)
                case .plane(let offset, let normal):
                    let origin = transform.point(offset)
                    geometry.segments.append(.init(
                        origin, origin + simd_normalize(transform.direction(normal)) * 0.1, color: color, width: 3))
                }
            }
        }
        if options.contains(.springPaths) {
            for spring in springBone.springs {
                let joints = spring.joints.compactMap { joint in
                    model.nodes[safe: joint.node].map { (joint, $0.worldMatrix) }
                }
                for (joint, transform) in joints where joint.hitRadius > 0 {
                    geometry.addSphere(transform, center: .zero, radius: joint.hitRadius, color: [0.2, 0.8, 0.95, 0.5])
                }
                for (start, end) in zip(joints, joints.dropFirst()) {
                    geometry.segments.append(.init(
                        start.1.point(.zero), end.1.point(.zero), color: [0.1, 0.9, 1, 1], width: 2))
                }
            }
        }
    }

    /// Draws the enabled layers over `color`, which must hold the finished single-sample frame.
    func encode(
        renderers: [VRMRenderer],
        draws: [VRMDrawRecorder.Draw],
        over color: MTLTexture,
        commandBuffer: MTLCommandBuffer
    ) throws {
        var outline = false
        if let selection, options.contains(.selectionOutline) {
            let selected = draws.filter {
                !$0.pass.isOutline && $0.attachment == nil && $0.node.index == selection.node
                    && $0.meshIndex == selection.mesh && $0.primitiveIndex == selection.primitive
                    && $0.renderer.model.map(ObjectIdentifier.init) == selection.model
            }
            if !selected.isEmpty {
                try encodeMask(selected, width: color.width, height: color.height, commandBuffer: commandBuffer)
                outline = true
            }
        }

        var geometries: [(geometry: VRMOverlayGeometry, frame: VRMDrawnFrame)] = []
        for renderer in renderers where !options.isDisjoint(with: .geometry) {
            let geometry = makeGeometry(for: renderer)
            guard !geometry.isEmpty, let frame = renderer.lastDrawnFrame else { continue }
            geometries.append((geometry, frame))
            if !geometry.triangles.isEmpty {
                try encodeFill(geometry, frame: frame, reverseZ: renderer.useReverseZ, draws: draws,
                               over: color, commandBuffer: commandBuffer)
            }
        }

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw VRMEditorViewportError.allocationFailed("overlay encoder")
        }
        defer { encoder.endEncoding() }
        encoder.label = "VRM Editor Overlay"
        for (geometry, frame) in geometries where !geometry.segments.isEmpty {
            guard let buffer = geometry.segments.withUnsafeBytes({
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            }) else { throw VRMEditorViewportError.allocationFailed("overlay lines") }
            var uniforms = OverlayUniforms(
                viewProjection: frame.viewProjection,
                viewport: [Float(color.width), Float(color.height), 0, 0])
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<OverlayUniforms>.stride, index: 0)
            encoder.setRenderPipelineState(segmentPipeline)
            encoder.setVertexBuffer(buffer, offset: 0, index: 1)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 6, instanceCount: geometry.segments.count)
        }
        if outline, let mask {
            encoder.setRenderPipelineState(outlinePipeline)
            encoder.setFragmentTexture(mask, index: 0)
            var uniforms = OutlineUniforms(color: outlineColor, width: outlineWidth)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<OutlineUniforms>.stride, index: 0)
            encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
    }

    /// Paints `geometry`'s triangles where they are the nearest surface of the drawn frame.
    /// The frame's own depth may be memoryless or multisampled, so its draws are replayed
    /// into a depth buffer first.
    private func encodeFill(
        _ geometry: VRMOverlayGeometry, frame: VRMDrawnFrame, reverseZ: Bool, draws: [VRMDrawRecorder.Draw],
        over color: MTLTexture, commandBuffer: MTLCommandBuffer
    ) throws {
        if depth?.width != color.width || depth?.height != color.height {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .depth32Float, width: color.width, height: color.height, mipmapped: false)
            descriptor.usage = .renderTarget
            descriptor.storageMode = .private
            depth = device.makeTexture(descriptor: descriptor)
            depth?.label = "VRM Overlay Depth"
        }
        let depthPass = MTLRenderPassDescriptor()
        depthPass.depthAttachment.texture = depth
        depthPass.depthAttachment.loadAction = .clear
        depthPass.depthAttachment.storeAction = .store
        depthPass.depthAttachment.clearDepth = reverseZ ? 0 : 1
        guard let vertices = geometry.triangles.withUnsafeBytes({
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }), depth != nil, let replay = commandBuffer.makeRenderCommandEncoder(descriptor: depthPass) else {
            throw VRMEditorViewportError.allocationFailed("overlay depth (\(color.width)x\(color.height))")
        }
        replay.label = "VRM Overlay Depth"
        var constants = EditorDrawConstants()
        constants.minimumAlpha = 0.5
        for draw in draws { depthPipelines.encode(draw, constants: constants, into: replay) }
        replay.endEncoding()

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .load
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .load
        pass.depthAttachment.storeAction = .dontCare
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw VRMEditorViewportError.allocationFailed("overlay fill encoder")
        }
        encoder.label = "VRM Overlay Fill"
        var uniforms = OverlayUniforms(
            viewProjection: frame.viewProjection,
            viewport: [Float(color.width), Float(color.height),
                       Self.depthOffset(frame, at: geometry.triangles[0].position, metres: 0.001), 0])
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<OverlayUniforms>.stride, index: 0)
        encoder.setVertexBuffer(vertices, offset: 0, index: 1)
        encoder.setRenderPipelineState(trianglePipeline)
        encoder.setDepthStencilState(reverseZ ? fillDepth.reverse : fillDepth.forward)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: geometry.triangles.count)
        encoder.endEncoding()
    }

    /// Change in normalised depth when the world point `position` moves `metres` toward the viewer.
    /// It keeps a fill in front of the surface it lies on.
    private static func depthOffset(_ frame: VRMDrawnFrame, at position: SIMD4<Float>, metres: Float) -> Float {
        let view = frame.viewMatrix * SIMD4(position.x, position.y, position.z, 1)
        let here = frame.projectionMatrix * view, nearer = frame.projectionMatrix * (view + [0, 0, metres, 0])
        guard abs(here.w) > 1e-6, abs(nearer.w) > 1e-6 else { return 0 }
        let offset = nearer.z / nearer.w - here.z / here.w
        return offset.isFinite ? offset : 0
    }

    private func encodeMask(
        _ draws: [VRMDrawRecorder.Draw], width: Int, height: Int, commandBuffer: MTLCommandBuffer
    ) throws {
        if mask?.width != width || mask?.height != height {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .r8Unorm, width: width, height: height, mipmapped: false)
            descriptor.usage = [.renderTarget, .shaderRead]
            descriptor.storageMode = .private
            mask = device.makeTexture(descriptor: descriptor)
            mask?.label = "VRM Selection Mask"
        }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = mask
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        guard mask != nil, let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            throw VRMEditorViewportError.allocationFailed("selection mask (\(width)x\(height))")
        }
        encoder.label = "VRM Selection Mask"
        var constants = EditorDrawConstants()
        constants.minimumAlpha = 0.1
        for draw in draws {
            maskPipelines.encode(draw, constants: constants, depthState: noDepth, into: encoder)
        }
        encoder.endEncoding()
    }
}
