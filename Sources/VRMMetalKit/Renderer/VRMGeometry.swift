//
// Copyright 2025 Arkavo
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
import Synchronization

// MARK: - VRM Mesh

/// Read-only inputs for loading a single primitive, bundled so they can cross a
/// task boundary. `@unchecked Sendable` is sound because the glTF document and
/// buffer loader are immutable during loading and already shared concurrently by
/// the across-mesh parallel path; the wrapper only launders their non-Sendable
/// (cross-module) types past Swift 6 region isolation.
/// Shared identity token for multi-primitive meshes that share a single vertex and morph stream.
internal final class VRMMorphStreamHandle: Sendable {
    init() {}
}

/// 12-byte packed float3 matching Metal's `packed_float3` in `MorphAccumulate.metal`.
internal struct VRMPackedMorphDelta: Sendable {
    var x: Float
    var y: Float
    var z: Float

    @inline(__always)
    init(_ x: Float = 0, _ y: Float = 0, _ z: Float = 0) {
        self.x = x
        self.y = y
        self.z = z
    }

    @inline(__always)
    init(_ v: SIMD3<Float>) {
        self.x = v.x
        self.y = v.y
        self.z = v.z
    }

    @inline(__always)
    var simd: SIMD3<Float> { SIMD3<Float>(x, y, z) }
}

private struct MorphTargetSignature: Hashable, Sendable {
    let position: Int?
    let normal: Int?
    let tangent: Int?
}

private struct PrimitiveStreamSignature: Hashable, Sendable {
    let position: Int?
    let normal: Int?
    let texCoord: Int?
    let color: Int?
    let joints: Int?
    let weights: Int?
    let targets: [MorphTargetSignature]

    init(primitive: GLTFPrimitive) {
        self.position = primitive.attributes["POSITION"]
        self.normal = primitive.attributes["NORMAL"]
        self.texCoord = primitive.attributes["TEXCOORD_0"]
        self.color = primitive.attributes["COLOR_0"]
        self.joints = primitive.attributes["JOINTS_0"]
        self.weights = primitive.attributes["WEIGHTS_0"]
        self.targets = (primitive.targets ?? []).map {
            MorphTargetSignature(position: $0.position, normal: $0.normal, tangent: $0.tangent)
        }
    }
}

private struct SharedStreamGroupJob: @unchecked Sendable {
    let groupIndices: [Int]
    let primitives: [GLTFPrimitive]
    let document: GLTFDocument
    let device: MTLDevice?
    let bufferLoader: BufferLoader
    let retainCPUMorphDeltas: Bool
}

/// A renderable mesh: a named container of ``VRMPrimitive`` draw calls.
///
/// VRM meshes are loaded from glTF `meshes` entries. A node references one
/// mesh; rendering iterates each primitive (one draw call per primitive) and
/// applies the per-primitive material.
public final class VRMMesh: @unchecked Sendable {
    /// Original glTF mesh name, when present.
    public let name: String?
    /// Per-primitive draw calls owned by this mesh (one draw call per primitive).
    public var primitives: [VRMPrimitive] = []

    /// Creates an empty mesh with the given name. Primitives are appended by ``load(from:document:device:bufferLoader:concurrencyLimiter:retainCPUMorphDeltas:)``.
    public init(name: String? = nil) {
        self.name = name
    }

    /// Loads a mesh and all of its primitives from a glTF mesh entry.
    ///
    /// Asynchronous because each primitive may load buffer data and create
    /// Metal vertex/index buffers in parallel.
    ///
    /// - Parameters:
    ///   - gltfMesh: Source glTF mesh.
    ///   - document: Parent glTF document used to resolve accessor indices.
    ///   - device: `MTLDevice` for GPU buffer allocation; `nil` is permitted for tests that only need CPU data.
    ///   - bufferLoader: Buffer/accessor loader for the source document.
    ///   - concurrencyLimiter: Optional limiter capping concurrent primitive decode tasks.
    ///   - retainCPUMorphDeltas: When `true`, retains CPU-side morph delta arrays after GPU upload.
    /// - Returns: A populated ``VRMMesh``.
    /// - Throws: Any ``VRMError`` raised by primitive loading (missing
    ///   attributes, malformed accessors, allocation failure).
    public static func load(from gltfMesh: GLTFMesh,
                           document: GLTFDocument,
                           device: MTLDevice?,
                           bufferLoader: BufferLoader,
                           concurrencyLimiter: AsyncConcurrencyLimiter? = nil,
                           retainCPUMorphDeltas: Bool = false) async throws -> VRMMesh {
        let mesh = VRMMesh(name: gltfMesh.name)
        let primitiveCount = gltfMesh.primitives.count
        vrmLog("[VRMMesh] Loading mesh \(gltfMesh.name ?? "unnamed") with \(primitiveCount) primitives")
        guard primitiveCount > 0 else { return mesh }

        // Group primitives by shared vertex + morph-target accessor signature.
        // VRoid Studio exports split Face.baked / Body.baked into 6-10 material primitives
        // referencing identical vertex and morph accessors; deduplicating here avoids 6-10x
        // duplicate GPU vertex/attribute/morph buffers and duplicate per-frame morph dispatches.
        var signatureOrder: [PrimitiveStreamSignature] = []
        var groupedIndices: [PrimitiveStreamSignature: [Int]] = [:]
        for (index, prim) in gltfMesh.primitives.enumerated() {
            let sig = PrimitiveStreamSignature(primitive: prim)
            if groupedIndices[sig] == nil {
                signatureOrder.append(sig)
                groupedIndices[sig] = [index]
            } else {
                groupedIndices[sig]!.append(index)
            }
        }

        let jobs: [SharedStreamGroupJob] = signatureOrder.map { sig in
            let indices = groupedIndices[sig]!
            return SharedStreamGroupJob(
                groupIndices: indices,
                primitives: indices.map { gltfMesh.primitives[$0] },
                document: document,
                device: device,
                bufferLoader: bufferLoader,
                retainCPUMorphDeltas: retainCPUMorphDeltas
            )
        }

        let maxInFlight = max(1, min(jobs.count, ProcessInfo.processInfo.activeProcessorCount))
        let ordered = try await withThrowingTaskGroup(of: [(Int, VRMPrimitive)].self) { group in
            var nextJob = 0
            func addJob(_ job: SharedStreamGroupJob) {
                group.addTask {
                    try await concurrencyLimiter?.acquire()
                    do {
                        let firstIndex = job.groupIndices[0]
                        let leader = try await VRMPrimitive.load(
                            from: job.primitives[0],
                            document: job.document,
                            device: job.device,
                            bufferLoader: job.bufferLoader,
                            retainCPUMorphDeltas: job.retainCPUMorphDeltas,
                            targetNames: gltfMesh.extras?.targetNames
                        )
                        var results: [(Int, VRMPrimitive)] = []
                        results.reserveCapacity(job.groupIndices.count)
                        results.append((firstIndex, leader))

                        if job.groupIndices.count > 1 {
                            for k in 1..<job.groupIndices.count {
                                let sibling = try VRMPrimitive.loadSharingStream(
                                    from: job.primitives[k],
                                    leader: leader,
                                    document: job.document,
                                    device: job.device,
                                    bufferLoader: job.bufferLoader
                                )
                                results.append((job.groupIndices[k], sibling))
                            }
                        }
                        await concurrencyLimiter?.release()
                        return results
                    } catch {
                        await concurrencyLimiter?.release()
                        throw error
                    }
                }
            }
            while nextJob < jobs.count && nextJob < maxInFlight {
                addJob(jobs[nextJob]); nextJob += 1
            }
            var slots = [VRMPrimitive?](repeating: nil, count: primitiveCount)
            for try await batch in group {
                for (index, primitive) in batch {
                    slots[index] = primitive
                }
                if nextJob < jobs.count {
                    addJob(jobs[nextJob]); nextJob += 1
                }
            }
            return slots.compactMap { $0 }
        }
        mesh.primitives = ordered

        return mesh
    }
}

// MARK: - VRM Primitive

/// A single draw call within a ``VRMMesh``: one vertex buffer, one optional index buffer, one material.
///
/// ## Discussion
/// `VRMPrimitive` owns all of the per-draw-call GPU resources for a slice of
/// a mesh — position-only vertices in ``vertexBuffer``, remaining attributes
/// in ``attributeBuffer``, indices (when present) in ``indexBuffer``,
/// morph-target deltas (both per-target AoS buffers and SoA flattened
/// buffers used by the GPU compute path), and first-person per-vertex
/// visibility flags. Attribute presence is exposed through the `has*`
/// Booleans so the renderer can route to the correct pipeline (skinned vs
/// non-skinned, with/without UVs).
///
/// Primitives are loaded from glTF by ``load(from:document:device:bufferLoader:retainCPUMorphDeltas:)``.
/// During load, joint indices are sanitised to remove sentinel values
/// (see ``sanitizeJoints(maxJointIndex:)``), and the local-space AABB is
/// captured into ``localMin``/``localMax`` for frustum culling.
public final class VRMPrimitive: @unchecked Sendable {
    /// Position-only vertex buffer in ``VRMPositionVertex`` layout.
    public internal(set) var vertexBuffer: MTLBuffer?
    /// Normal / UV / color / joints / weights in ``VRMAttributeVertex`` layout.
    public internal(set) var attributeBuffer: MTLBuffer?
    /// Index buffer; `nil` for non-indexed primitives.
    public internal(set) var indexBuffer: MTLBuffer?
    /// Number of vertices in ``vertexBuffer``.
    public var vertexCount: Int = 0
    /// Number of indices in ``indexBuffer`` (or vertices, for non-indexed primitives).
    public var indexCount: Int = 0
    /// Index element type (`.uint16` or `.uint32`).
    public var indexType: MTLIndexType = .uint16
    /// Byte offset into ``indexBuffer`` where this primitive's indices begin (from the source accessor).
    public var indexBufferOffset: Int = 0
    /// `MTLPrimitiveType` produced from the glTF `mode` field (`triangle`, `triangleStrip`, etc.).
    public var primitiveType: MTLPrimitiveType = .triangle
    /// Index into the model's `materials` array, or `nil` for the default material.
    public var materialIndex: Int?

    /// Whether the source defined per-vertex normals.
    public var hasNormals = false
    /// Whether the source defined `TEXCOORD_0` UVs.
    public var hasTexCoords = false
    /// Whether the source defined per-vertex tangents.
    public var hasTangents = false
    /// Whether the source defined per-vertex colors.
    public var hasColors = false
    /// Whether the source defined `JOINTS_0` data (skinning).
    public var hasJoints = false
    /// Whether the source defined `WEIGHTS_0` data (skinning).
    public var hasWeights = false

    /// Minimum joint palette size needed to skin this primitive (`maxJoint + 1` of the `JOINTS_0` data).
    public var requiredPaletteSize: Int = 0

    internal var _morphTargetCount: Int = 0
    internal var uploadedMorphTargetCount: Int = 0
    internal var uploadedMorphVertexCount: Int = 0
    internal var morphBlocksPerTarget: Int = 0
    internal var morphPhysicalBlockCount: Int = 0
    internal var morphStreamHandle = VRMMorphStreamHandle()

    /// Stable identifier shared across sibling primitives that reference the same vertex & morph stream.
    internal var morphStreamID: ObjectIdentifier {
        ObjectIdentifier(morphStreamHandle)
    }

    /// Number of morph targets authored on this primitive.
    public var morphTargetCount: Int {
        max(_morphTargetCount, morphTargets.count)
    }

    /// Morph-target metadata (and optional CPU deltas when loaded with `retainCPUMorphDeltas` or `device == nil`).
    public var morphTargets: [VRMMorphTarget] = []

    /// Returns the position delta for `vertexIndex` in morph target `targetIndex`,
    /// reading CPU deltas when retained or falling back to the 64-vertex block-sparse GPU buffer.
    public func morphPositionDelta(targetIndex: Int, vertexIndex: Int) -> SIMD3<Float> {
        guard targetIndex >= 0, vertexIndex >= 0, targetIndex < morphTargetCount else { return .zero }
        if let deltas = morphTargets[safe: targetIndex]?.positionDeltas, vertexIndex < deltas.count {
            return deltas[vertexIndex]
        }
        if let blockMap = morphBlockMapBuffer,
           let deltaBlocks = morphPositionsSoA,
           targetIndex < uploadedMorphTargetCount,
           vertexIndex < uploadedMorphVertexCount,
           morphBlocksPerTarget > 0 {
            let blockIdx = vertexIndex >> 6
            let laneIdx = vertexIndex & 63
            let mapIndex = targetIndex * morphBlocksPerTarget + blockIdx
            let mapCap = blockMap.length / MemoryLayout<UInt32>.stride
            guard mapIndex >= 0, mapIndex < mapCap else { return .zero }
            let mapPtr = blockMap.contents().bindMemory(to: UInt32.self, capacity: mapCap)
            let physBlock = mapPtr[mapIndex]
            if physBlock == 0xFFFFFFFF { return .zero }
            let elemIndex = (Int(physBlock) << 6) + laneIdx
            let deltaCap = deltaBlocks.length / MemoryLayout<VRMPackedMorphDelta>.stride
            guard elemIndex >= 0, elemIndex < deltaCap else { return .zero }
            let deltaPtr = deltaBlocks.contents().bindMemory(to: VRMPackedMorphDelta.self, capacity: deltaCap)
            return deltaPtr[elemIndex].simd
        }
        return .zero
    }

    /// Block-sparse packed position deltas (`VRMPackedMorphDelta`) for the GPU compute morph pass.
    public internal(set) var morphPositionsSoA: MTLBuffer?
    /// Per-(target, 64-vertex block) physical block map (`0xFFFFFFFF` = all-zero block).
    internal var morphBlockMapBuffer: MTLBuffer?
    /// Per-target flag indicating whether at least one vertex on this primitive's shared morph
    /// stream has a non-zero position delta. Used by `VRMRenderer` to skip zero-delta targets
    /// before active-set sorting and chunked GPU dispatch.
    internal var nonZeroMorphMask: [Bool] = []
    /// Zero-allocation alias of ``vertexBuffer`` (`VRMPositionVertex` is already 16-byte `SIMD3<Float>`).
    public var basePositionsBuffer: MTLBuffer? { vertexBuffer }

    /// Local-space AABB minimum corner of base positions (pre-skinning, pre-morph). Set by ``load(from:document:device:bufferLoader:retainCPUMorphDeltas:)``.
    public var localMin: SIMD3<Float> = SIMD3<Float>(repeating: 0)
    /// Local-space AABB maximum corner. See ``localMin``.
    public var localMax: SIMD3<Float> = SIMD3<Float>(repeating: 0)

    /// When `true`, the renderer skips this primitive in color, depth-prepass, outline, and contact-shadow passes.
    public var isHidden: Bool = false

    /// Per-vertex first-person hidden flags. `1` = hidden when ``VRMRenderer/cameraMode`` is `.firstPerson`, `0` = visible.
    /// Populated by `VRMFirstPersonProcessor` for meshes whose annotation resolves to `.auto`.
    public var firstPersonHiddenFlags: [UInt8] = []
    /// GPU buffer mirroring ``firstPersonHiddenFlags``; bound to the vertex shader in first-person mode.
    public internal(set) var firstPersonHiddenFlagsBuffer: MTLBuffer?

    /// Cached one-shot joint/weight sample. Vertex skinning attributes are
    /// static after load, so the renderer must not re-walk `vertexBuffer`
    /// every draw.
    var skinningInputSample: SkinningInputSample?

    /// Source glTF accessor indices for deduplicating multi-primitive meshes
    /// that share a single vertex stream (e.g. VRoid Studio exports).
    var positionAccessorIndex: Int?
    var jointsAccessorIndex: Int?
    var weightsAccessorIndex: Int?

    /// Creates an empty primitive. Use ``load(from:document:device:bufferLoader:retainCPUMorphDeltas:)`` to populate from glTF.
    public init() {}

    /// Uploads a CPU ``VRMVertex`` array as the split GPU streams.
    public func uploadVertices(_ vertices: [VRMVertex], device: MTLDevice) {
        morphStreamHandle = VRMMorphStreamHandle()
        vertexCount = vertices.count
        guard !vertices.isEmpty else {
            vertexBuffer = nil
            attributeBuffer = nil
            return
        }
        let posLength = vertices.count * MemoryLayout<VRMPositionVertex>.stride
        let attrLength = vertices.count * MemoryLayout<VRMAttributeVertex>.stride
        guard let posBuf = device.makeBuffer(length: posLength, options: .storageModeShared),
              let attrBuf = device.makeBuffer(length: attrLength, options: .storageModeShared) else {
            vertexBuffer = nil
            attributeBuffer = nil
            return
        }
        let posPtr = posBuf.contents().bindMemory(to: VRMPositionVertex.self, capacity: vertices.count)
        let attrPtr = attrBuf.contents().bindMemory(to: VRMAttributeVertex.self, capacity: vertices.count)
        for i in 0..<vertices.count {
            let (p, a) = VRMVertexStreams.split(vertices[i])
            posPtr[i] = p
            attrPtr[i] = a
        }
        posBuf.label = "VRM Positions (mat \(materialIndex.map(String.init) ?? "—"))"
        attrBuf.label = "VRM Attributes (mat \(materialIndex.map(String.init) ?? "—"))"
        vertexBuffer = posBuf
        attributeBuffer = attrBuf
    }

    /// Uploads 16-bit triangle indices to the GPU index buffer.
    public func uploadIndices(_ indices: [UInt16], device: MTLDevice) {
        indexCount = indices.count
        indexType = .uint16
        indexBufferOffset = 0
        guard !indices.isEmpty else {
            indexBuffer = nil
            return
        }
        indexBuffer = indices.withUnsafeBytes { bytes in
            device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
        }
        indexBuffer?.label = "VRM Indices u16 (mat \(materialIndex.map(String.init) ?? "—"))"
    }

    /// Uploads 32-bit triangle indices to the GPU index buffer.
    public func uploadIndices(_ indices: [UInt32], device: MTLDevice) {
        indexCount = indices.count
        indexType = .uint32
        indexBufferOffset = 0
        guard !indices.isEmpty else {
            indexBuffer = nil
            return
        }
        indexBuffer = indices.withUnsafeBytes { bytes in
            device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
        }
        indexBuffer?.label = "VRM Indices u32 (mat \(materialIndex.map(String.init) ?? "—"))"
    }

    /// Reconstructs interleaved ``VRMVertex`` values from the split GPU streams.
    public func interleavedVertices() -> [VRMVertex] {
        guard vertexCount > 0, let vertexBuffer else { return [] }
        if let attributeBuffer {
            let positions = vertexBuffer.contents().bindMemory(to: VRMPositionVertex.self, capacity: vertexCount)
            let attributes = attributeBuffer.contents().bindMemory(to: VRMAttributeVertex.self, capacity: vertexCount)
            return (0..<vertexCount).map { VRMVertexStreams.join(position: positions[$0], attributes: attributes[$0]) }
        }
        return Array(UnsafeBufferPointer(
            start: vertexBuffer.contents().bindMemory(to: VRMVertex.self, capacity: vertexCount),
            count: vertexCount
        ))
    }

    /// Loads a primitive from a glTF primitive descriptor: vertices, indices, morph targets, and material reference.
    ///
    /// During load, joint indices are sanitised (sentinel values clamped, see
    /// ``sanitizeJoints(maxJointIndex:)``) and the local-space AABB is captured.
    ///
    /// - Parameters:
    ///   - gltfPrimitive: Source primitive entry.
    ///   - document: Parent glTF document used to resolve accessor indices.
    ///   - device: `MTLDevice` for GPU buffer allocation; `nil` skips GPU upload (useful for unit tests).
    ///   - bufferLoader: Buffer/accessor loader bound to the source document.
    ///   - retainCPUMorphDeltas: When `true`, retains CPU-side morph delta arrays after GPU upload.
    /// - Returns: A populated ``VRMPrimitive`` with buffers ready for rendering.
    /// - Throws: ``VRMError`` if required attributes (e.g. `POSITION`) are
    ///   missing or accessor data is malformed.
    public static func load(from gltfPrimitive: GLTFPrimitive,
                           document: GLTFDocument,
                           device: MTLDevice?,
                           bufferLoader: BufferLoader,
                           retainCPUMorphDeltas: Bool = false) async throws -> VRMPrimitive {
        try await load(from: gltfPrimitive, document: document, device: device, bufferLoader: bufferLoader,
                       retainCPUMorphDeltas: retainCPUMorphDeltas, targetNames: nil)
    }

    fileprivate static func load(
        from gltfPrimitive: GLTFPrimitive, document: GLTFDocument, device: MTLDevice?,
        bufferLoader: BufferLoader, retainCPUMorphDeltas: Bool, targetNames: [String]?
    ) async throws -> VRMPrimitive {
        let primitive = VRMPrimitive()
        primitive.materialIndex = gltfPrimitive.material

        let mode = gltfPrimitive.mode ?? 4
        primitive.primitiveType = MTLPrimitiveType(gltfMode: mode)
        vrmLog("[PRIMITIVE MODE] glTF mode=\(mode) → Metal type=\(primitive.primitiveType)")

        guard let positionAccessorIndex = gltfPrimitive.attributes["POSITION"] else {
            throw GLTFError.missingVertexAttribute(
                meshIndex: 0,
                attributeName: "POSITION",
                filePath: bufferLoader.filePath
            )
        }
        primitive.positionAccessorIndex = positionAccessorIndex
        let positions = try bufferLoader.loadAccessorAsFloat(positionAccessorIndex)
        let vCount = positions.count / 3
        primitive.vertexCount = vCount

        let normals: [Float]?
        if let normalAccessorIndex = gltfPrimitive.attributes["NORMAL"] {
            normals = try bufferLoader.loadAccessorAsFloat(normalAccessorIndex)
            primitive.hasNormals = true
        } else {
            normals = nil
        }

        let texCoords: [Float]?
        if let texCoordAccessorIndex = gltfPrimitive.attributes["TEXCOORD_0"] {
            texCoords = try bufferLoader.loadAccessorAsFloat(texCoordAccessorIndex)
            primitive.hasTexCoords = true
        } else {
            texCoords = nil
        }

        let colors: [Float]?
        if let colorAccessorIndex = gltfPrimitive.attributes["COLOR_0"] {
            colors = try bufferLoader.loadAccessorAsFloat(colorAccessorIndex)
            primitive.hasColors = true
        } else {
            colors = nil
        }

        let joints: [UInt32]?
        if let jointsAccessorIndex = gltfPrimitive.attributes["JOINTS_0"] {
            primitive.jointsAccessorIndex = jointsAccessorIndex
            joints = try bufferLoader.loadAccessorAsUInt32(jointsAccessorIndex)
            primitive.hasJoints = true
        } else {
            joints = nil
        }

        let weights: [Float]?
        if let weightsAccessorIndex = gltfPrimitive.attributes["WEIGHTS_0"] {
            primitive.weightsAccessorIndex = weightsAccessorIndex
            weights = try bufferLoader.loadAccessorAsFloat(weightsAccessorIndex)
            primitive.hasWeights = true
        } else {
            weights = nil
        }

        // Single-pass AABB + sentinel joint sanitization + direct GPU buffer packing (zero intermediate Swift arrays).
        if vCount > 0 {
            var lo = SIMD3<Float>(positions[0], positions[1], positions[2])
            var hi = lo
            var maxJoint: UInt32 = 0
            var sanitizedCount = 0

            if let device = device,
               let posBuf = device.makeBuffer(length: vCount * MemoryLayout<VRMPositionVertex>.stride, options: .storageModeShared),
               let attrBuf = device.makeBuffer(length: vCount * MemoryLayout<VRMAttributeVertex>.stride, options: .storageModeShared) {
                posBuf.label = "VRM Positions (mat \(primitive.materialIndex.map(String.init) ?? "—"))"
                attrBuf.label = "VRM Attributes (mat \(primitive.materialIndex.map(String.init) ?? "—"))"

                let posPtr = posBuf.contents().bindMemory(to: VRMPositionVertex.self, capacity: vCount)
                let attrPtr = attrBuf.contents().bindMemory(to: VRMAttributeVertex.self, capacity: vCount)

                let normalElemCount = (normals?.count ?? 0) / 3
                let uvElemCount = (texCoords?.count ?? 0) / 2
                let colorElemCount = (colors?.count ?? 0) / 4
                let jointElemCount = (joints?.count ?? 0) / 4
                let weightElemCount = (weights?.count ?? 0) / 4

                positions.withUnsafeBufferPointer { posSrc in
                    for i in 0..<vCount {
                        let p3 = i * 3
                        let p = SIMD3<Float>(posSrc[p3], posSrc[p3 + 1], posSrc[p3 + 2])
                        lo = simd_min(lo, p)
                        hi = simd_max(hi, p)
                        posPtr[i] = VRMPositionVertex(position: p)

                        let normal: SIMD3<Float>
                        if let normals, i < normalElemCount {
                            normal = SIMD3<Float>(normals[p3], normals[p3 + 1], normals[p3 + 2])
                        } else {
                            normal = [0, 1, 0]
                        }

                        let uv: SIMD2<Float>
                        if let texCoords, i < uvElemCount {
                            let u2 = i * 2
                            uv = SIMD2<Float>(texCoords[u2], texCoords[u2 + 1])
                        } else {
                            uv = .zero
                        }

                        let color: SIMD4<Float>
                        if let colors, i < colorElemCount {
                            let c4 = i * 4
                            color = SIMD4<Float>(colors[c4], colors[c4 + 1], colors[c4 + 2], colors[c4 + 3])
                        } else {
                            color = [1, 1, 1, 1]
                        }

                        let jointIndices: SIMD4<UInt32>
                        if let joints, i < jointElemCount {
                            let j4 = i * 4
                            var j0 = joints[j4]
                            var j1 = joints[j4 + 1]
                            var j2 = joints[j4 + 2]
                            var j3 = joints[j4 + 3]
                            if isSentinelJointIndex(j0) { j0 = 0; sanitizedCount += 1 }
                            if isSentinelJointIndex(j1) { j1 = 0; sanitizedCount += 1 }
                            if isSentinelJointIndex(j2) { j2 = 0; sanitizedCount += 1 }
                            if isSentinelJointIndex(j3) { j3 = 0; sanitizedCount += 1 }
                            let localMax = max(max(j0, j1), max(j2, j3))
                            if localMax > maxJoint { maxJoint = localMax }
                            jointIndices = SIMD4<UInt32>(j0, j1, j2, j3)
                        } else {
                            jointIndices = .zero
                        }

                        let weight: SIMD4<Float>
                        if let weights, i < weightElemCount {
                            let w4 = i * 4
                            weight = SIMD4<Float>(weights[w4], weights[w4 + 1], weights[w4 + 2], weights[w4 + 3])
                        } else {
                            weight = [1, 0, 0, 0]
                        }

                        attrPtr[i] = VRMAttributeVertex(
                            normal: normal,
                            texCoord: uv,
                            color: color,
                            joints: jointIndices,
                            weights: weight
                        )
                    }
                }
                primitive.vertexBuffer = posBuf
                primitive.attributeBuffer = attrBuf
            } else {
                // Headless (device == nil) scan for AABB + palette bounds
                positions.withUnsafeBufferPointer { posSrc in
                    for i in 0..<vCount {
                        let p3 = i * 3
                        let p = SIMD3<Float>(posSrc[p3], posSrc[p3 + 1], posSrc[p3 + 2])
                        lo = simd_min(lo, p)
                        hi = simd_max(hi, p)
                    }
                }
                if let joints {
                    let jointElemCount = joints.count / 4
                    for i in 0..<min(vCount, jointElemCount) {
                        let j4 = i * 4
                        var j0 = joints[j4], j1 = joints[j4 + 1], j2 = joints[j4 + 2], j3 = joints[j4 + 3]
                        if isSentinelJointIndex(j0) { j0 = 0; sanitizedCount += 1 }
                        if isSentinelJointIndex(j1) { j1 = 0; sanitizedCount += 1 }
                        if isSentinelJointIndex(j2) { j2 = 0; sanitizedCount += 1 }
                        if isSentinelJointIndex(j3) { j3 = 0; sanitizedCount += 1 }
                        maxJoint = max(maxJoint, max(max(j0, j1), max(j2, j3)))
                    }
                }
            }

            primitive.localMin = lo
            primitive.localMax = hi
            if primitive.hasJoints {
                primitive.requiredPaletteSize = Int(maxJoint) + 1
                if sanitizedCount > 0 {
                    vrmLog("[VRMPrimitive] ⚠️ SANITIZED \(sanitizedCount) sentinel joint indices (65535)")
                }
            }
        }

        // Load morph targets: build 64-vertex block-sparse GPU buffers directly from float accessors
        // without allocating temporary [SIMD3<Float>] arrays or decoding unread normal accessors when retainCPUMorphDeltas is false.
        if let gltfTargets = gltfPrimitive.targets, !gltfTargets.isEmpty {
            let needCPU = retainCPUMorphDeltas || device == nil
            var firstTargetByPosition: [Int: Int] = [:]
            var positionsByTarget: [MorphPositions] = []
            positionsByTarget.reserveCapacity(gltfTargets.count)
            primitive.morphTargets.reserveCapacity(gltfTargets.count)

            for (targetIndex, target) in gltfTargets.enumerated() {
                let name = targetNames?[safe: targetIndex].flatMap { $0.isEmpty ? nil : $0 }
                var morphTarget = VRMMorphTarget(name: name ?? "target_\(targetIndex)")
                if let positionAccessor = target.position, let first = firstTargetByPosition[positionAccessor] {
                    positionsByTarget.append(.shared(first))
                    morphTarget.positionDeltas = primitive.morphTargets[first].positionDeltas
                } else if let positionAccessor = target.position {
                    firstTargetByPosition[positionAccessor] = targetIndex
                    let deltaPositions = try bufferLoader.loadAccessorAsFloat(positionAccessor)
                    positionsByTarget.append(.values(deltaPositions))
                    if needCPU {
                        let deltaCount = (deltaPositions.count / 3) * 3
                        var vecs = [SIMD3<Float>]()
                        vecs.reserveCapacity(deltaCount / 3)
                        for i in stride(from: 0, to: deltaCount, by: 3) {
                            vecs.append(SIMD3<Float>(deltaPositions[i], deltaPositions[i + 1], deltaPositions[i + 2]))
                        }
                        morphTarget.positionDeltas = vecs
                    }
                } else {
                    positionsByTarget.append(.empty)
                }
                if needCPU, let normalAccessor = target.normal {
                    let deltaNormals = try bufferLoader.loadAccessorAsFloat(normalAccessor)
                    let deltaCount = (deltaNormals.count / 3) * 3
                    var vecs = [SIMD3<Float>]()
                    vecs.reserveCapacity(deltaCount / 3)
                    for i in stride(from: 0, to: deltaCount, by: 3) {
                        vecs.append(SIMD3<Float>(deltaNormals[i], deltaNormals[i + 1], deltaNormals[i + 2]))
                    }
                    morphTarget.normalDeltas = vecs
                }
                primitive.morphTargets.append(morphTarget)
            }
            primitive._morphTargetCount = primitive.morphTargets.count
            if let device = device, vCount > 0 {
                primitive.buildBlockSparseMorphBuffers(positionsByTarget, device: device)
            }
        }

        try primitive.loadIndexBuffer(from: gltfPrimitive, document: document, device: device, bufferLoader: bufferLoader)
        return primitive
    }

    /// Creates a sibling primitive that shares an already-uploaded vertex, attribute, and block-sparse morph stream,
    /// loading only its own index buffer and material index.
    internal static func loadSharingStream(
        from gltfPrimitive: GLTFPrimitive,
        leader: VRMPrimitive,
        document: GLTFDocument,
        device: MTLDevice?,
        bufferLoader: BufferLoader
    ) throws -> VRMPrimitive {
        let primitive = VRMPrimitive()
        primitive.materialIndex = gltfPrimitive.material
        primitive.primitiveType = MTLPrimitiveType(gltfMode: gltfPrimitive.mode ?? 4)
        primitive.vertexBuffer = leader.vertexBuffer
        primitive.attributeBuffer = leader.attributeBuffer
        primitive.vertexCount = leader.vertexCount
        primitive.hasNormals = leader.hasNormals
        primitive.hasTexCoords = leader.hasTexCoords
        primitive.hasTangents = leader.hasTangents
        primitive.hasColors = leader.hasColors
        primitive.hasJoints = leader.hasJoints
        primitive.hasWeights = leader.hasWeights
        primitive.requiredPaletteSize = leader.requiredPaletteSize
        primitive._morphTargetCount = leader._morphTargetCount
        primitive.uploadedMorphTargetCount = leader.uploadedMorphTargetCount
        primitive.uploadedMorphVertexCount = leader.uploadedMorphVertexCount
        primitive.morphBlocksPerTarget = leader.morphBlocksPerTarget
        primitive.morphPhysicalBlockCount = leader.morphPhysicalBlockCount
        primitive.morphStreamHandle = leader.morphStreamHandle
        primitive.morphTargets = leader.morphTargets
        primitive.morphPositionsSoA = leader.morphPositionsSoA
        primitive.morphBlockMapBuffer = leader.morphBlockMapBuffer
        primitive.nonZeroMorphMask = leader.nonZeroMorphMask
        primitive.localMin = leader.localMin
        primitive.localMax = leader.localMax
        primitive.skinningInputSample = leader.skinningInputSample
        primitive.positionAccessorIndex = leader.positionAccessorIndex
        primitive.jointsAccessorIndex = leader.jointsAccessorIndex
        primitive.weightsAccessorIndex = leader.weightsAccessorIndex

        try primitive.loadIndexBuffer(from: gltfPrimitive, document: document, device: device, bufferLoader: bufferLoader)
        return primitive
    }

    private func loadIndexBuffer(
        from gltfPrimitive: GLTFPrimitive,
        document: GLTFDocument,
        device: MTLDevice?,
        bufferLoader: BufferLoader
    ) throws {
        guard let indicesAccessorIndex = gltfPrimitive.indices else { return }
        let accessor = document.accessors?[safe: indicesAccessorIndex]
        var indices = try bufferLoader.loadAccessorAsUInt32(indicesAccessorIndex)

        indexCount = indices.count
        indexBufferOffset = 0

        if !indices.isEmpty && vertexCount > 0 {
            var maxIdx: UInt32 = 0
            var minIdx: UInt32 = .max
            for idx in indices {
                if idx > maxIdx { maxIdx = idx }
                if idx < minIdx { minIdx = idx }
            }
            if maxIdx >= vertexCount {
                for i in indices.indices {
                    indices[i] &-= minIdx
                }
                let rebasedMax = maxIdx &- minIdx
                if rebasedMax >= vertexCount {
                    fputs("⚠️ [VRMMetalKit] Index out of bounds after rebasing: maxIndex=\(rebasedMax) >= vertexCount=\(vertexCount)\n", stderr)
                }
            }
        }

        guard let device = device, !indices.isEmpty else { return }
        if accessor?.componentType == 5125 {
            indexType = .uint32
            indexBuffer = indices.withUnsafeBytes { bytes in
                device.makeBuffer(bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared)
            }
            indexBuffer?.label = "VRM Indices u32 (mat \(materialIndex.map(String.init) ?? "—"))"
        } else {
            indexType = .uint16
            let byteLen = indices.count * MemoryLayout<UInt16>.stride
            if let buf = device.makeBuffer(length: byteLen, options: .storageModeShared) {
                let dst = buf.contents().bindMemory(to: UInt16.self, capacity: indices.count)
                for i in 0..<indices.count {
                    dst[i] = UInt16(truncatingIfNeeded: indices[i])
                }
                buf.label = "VRM Indices u16 (mat \(materialIndex.map(String.init) ?? "—"))"
                indexBuffer = buf
            }
        }
    }

    // MARK: - Index/Accessor Consistency Audit

    /// Walks the index buffer checking for out-of-bounds indices, misaligned offsets, and degenerate triangles.
    ///
    /// Heavy diagnostic intended for debug builds: scans every index, logs
    /// findings, and applies extra heuristics for face materials (suspected
    /// UV anomalies, large index spreads).
    ///
    /// - Parameters:
    ///   - meshIndex: Source mesh index, used only for log output.
    ///   - primitiveIndex: Source primitive index, used only for log output.
    ///   - materialName: Optional material name; if it contains `"face"`, extra face-mesh diagnostics run.
    /// - Returns: `true` if no problems were found, `false` if any error was logged.
    public func auditIndexConsistency(meshIndex: Int, primitiveIndex: Int, materialName: String? = nil) -> Bool {
        let isFaceMaterial = materialName?.lowercased().contains("face") ?? false

        vrmLog("\n[INDEX AUDIT] Mesh \(meshIndex), Primitive \(primitiveIndex), Material: \(materialName ?? "unknown")")
        if isFaceMaterial {
            vrmLog("  🎭 FACE MATERIAL DETECTED - Special attention needed!")
        }

        var hasErrors = false

        // 1. Check vertex count
        vrmLog("  - Vertex count: \(vertexCount)")
        if vertexCount == 0 {
            vrmLog("    ❌ ERROR: Zero vertices!")
            hasErrors = true
        }

        // 2. Check index buffer
        guard let indexBuffer = indexBuffer else {
            vrmLog("  - No index buffer (non-indexed primitive)")
            return !hasErrors
        }

        vrmLog("  - Index count: \(indexCount)")
        vrmLog("  - Index type: \(indexType == .uint32 ? "uint32" : "uint16")")
        vrmLog("  - Index buffer offset: \(indexBufferOffset)")

        // 3. Calculate max index by scanning buffer
        let indexStride = (indexType == .uint32) ? 4 : 2
        var maxIndex: UInt32 = 0

        if indexType == .uint32 {
            let indexPointer = indexBuffer.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<indexCount {
                let index = indexPointer[i]
                maxIndex = max(maxIndex, index)
            }
        } else {
            let indexPointer = indexBuffer.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<indexCount {
                let index = UInt32(indexPointer[i])
                maxIndex = max(maxIndex, index)
            }
        }

        vrmLog("  - Max index found: \(maxIndex)")

        // 4. Assert: maxIndex < vertexCount
        if maxIndex >= vertexCount {
            vrmLog("    ❌ ERROR: Max index (\(maxIndex)) >= vertex count (\(vertexCount))!")
            vrmLog("    This will cause out-of-bounds vertex access!")
            hasErrors = true
        } else {
            vrmLog("    ✅ Index bounds OK: max index < vertex count")
        }

        // 5. Assert: index buffer offset alignment
        if indexBufferOffset % indexStride != 0 {
            vrmLog("    ❌ ERROR: Index buffer offset (\(indexBufferOffset)) not aligned to stride (\(indexStride))!")
            hasErrors = true
        } else {
            vrmLog("    ✅ Index offset alignment OK")
        }

        // 6. Assert: index buffer bounds
        let indexDataSize = indexCount * indexStride
        let totalSize = indexBufferOffset + indexDataSize
        if totalSize > indexBuffer.length {
            vrmLog("    ❌ ERROR: Index data exceeds buffer!")
            vrmLog("      Offset: \(indexBufferOffset), Data size: \(indexDataSize), Buffer size: \(indexBuffer.length)")
            hasErrors = true
        } else {
            vrmLog("    ✅ Index buffer bounds OK")
        }

        // 7. Check for degenerate triangles (if triangle primitive)
        if primitiveType == .triangle && indexCount >= 3 {
            var degenerateCount = 0
            let indices: [UInt32]

            if indexType == .uint32 {
                let indexPointer = indexBuffer.contents().assumingMemoryBound(to: UInt32.self)
                indices = Array(UnsafeBufferPointer(start: indexPointer, count: indexCount))
            } else {
                let indexPointer = indexBuffer.contents().assumingMemoryBound(to: UInt16.self)
                indices = (0..<indexCount).map { UInt32(indexPointer[$0]) }
            }

            for i in stride(from: 0, to: indexCount - 2, by: 3) {
                let i0 = indices[i]
                let i1 = indices[i + 1]
                let i2 = indices[i + 2]

                if i0 == i1 || i1 == i2 || i0 == i2 {
                    degenerateCount += 1
                    if degenerateCount <= 5 {  // Only log first few
                        vrmLog("    ⚠️ Degenerate triangle at index \(i): [\(i0), \(i1), \(i2)]")
                    }
                }
            }

            if degenerateCount > 0 {
                vrmLog("    ⚠️ WARNING: Found \(degenerateCount) degenerate triangles")
            }
        }

        // Additional checks for face primitives
        if isFaceMaterial && vertexBuffer != nil {
            vrmLog("\n  🎭 FACE PRIMITIVE ANALYSIS:")

            // Check if this primitive has morph targets (faces usually do)
            vrmLog("    - Morph targets: \(morphTargets.count)")
            vrmLog("    - Has normals: \(hasNormals)")
            vrmLog("    - Has tex coords: \(hasTexCoords)")
            vrmLog("    - Has colors: \(hasColors)")

            // Sample first few vertices to check for anomalies
            if vertexBuffer != nil {
                let vertices = interleavedVertices()
                vrmLog("    - First 5 vertices (or less):")
                for i in 0..<min(5, vertices.count) {
                    let v = vertices[i]
                    let uvOK = v.texCoord.x >= -0.1 && v.texCoord.x <= 1.1 &&
                              v.texCoord.y >= -0.1 && v.texCoord.y <= 1.1
                    vrmLog("      [\(i)] pos=(\(v.position.x), \(v.position.y), \(v.position.z)), " +
                          "uv=(\(v.texCoord.x), \(v.texCoord.y)) \(uvOK ? "✅" : "⚠️ UV OUT OF RANGE")")

                    if !uvOK {
                        vrmLog("        ⚠️ WARNING: UV coordinates out of expected range!")
                        hasErrors = true
                    }
                }
            }

            // Debug: Check indices for the wedge artifact
            vrmLog("\n    - Index analysis for wedge detection:")
            // indexBuffer already unwrapped above at line 485, so we can use it directly
            let ptr = indexBuffer.contents()
            if indexType == .uint32 {
                    let indices = ptr.bindMemory(to: UInt32.self, capacity: min(30, indexCount))
                    vrmLog("      First 10 triangles (uint32):")
                    for i in stride(from: 0, to: min(30, indexCount), by: 3) {
                        if i+2 < indexCount {
                            let v0 = indices[i]
                            let v1 = indices[i+1]
                            let v2 = indices[i+2]
                            let maxIdx = max(v0, v1, v2)
                            let spread1 = abs(Int(v0) - Int(v1))
                            let spread2 = abs(Int(v1) - Int(v2))
                            let spread3 = abs(Int(v0) - Int(v2))
                            let spread = max(spread1, spread2, spread3)
                            vrmLog("        Tri[\(i/3)]: \(v0), \(v1), \(v2) (max=\(maxIdx), spread=\(spread))")
                            if maxIdx >= vertexCount {
                                vrmLog("          ⚠️ INDEX OUT OF BOUNDS! (vertexCount=\(vertexCount))")
                            }
                            if spread > 500 {
                                vrmLog("          ⚠️ LARGE TRIANGLE SPREAD - potential wedge source!")
                            }
                        }
                    }
                } else if indexType == .uint16 {
                    let indices = ptr.bindMemory(to: UInt16.self, capacity: min(30, indexCount))
                    vrmLog("      First 10 triangles (uint16):")
                    for i in stride(from: 0, to: min(30, indexCount), by: 3) {
                        if i+2 < indexCount {
                            let v0 = indices[i]
                            let v1 = indices[i+1]
                            let v2 = indices[i+2]
                            let maxIdx = max(v0, v1, v2)
                            let spread1 = abs(Int(v0) - Int(v1))
                            let spread2 = abs(Int(v1) - Int(v2))
                            let spread3 = abs(Int(v0) - Int(v2))
                            let spread = max(spread1, spread2, spread3)
                            vrmLog("        Tri[\(i/3)]: \(v0), \(v1), \(v2) (max=\(maxIdx), spread=\(spread))")
                            if maxIdx >= vertexCount {
                                vrmLog("          ⚠️ INDEX OUT OF BOUNDS! (vertexCount=\(vertexCount))")
                            }
                            if spread > 500 {
                                vrmLog("          ⚠️ LARGE TRIANGLE SPREAD - potential wedge source!")
                            }
                        }
                    }
                }
            }

        return !hasErrors
    }

    /// Allocates 64-vertex block-sparse GPU morph buffers (`morphBlockMapBuffer` + `morphPositionsSoA`).
    public func createMorphTargetBuffers(device: MTLDevice) {
        if morphPositionsSoA != nil,
           morphBlockMapBuffer != nil,
           !morphTargets.contains(where: { $0.positionDeltas != nil || $0.normalDeltas != nil }) {
            vrmLog("[VRMPrimitive] Skipping createMorphTargetBuffers: CPU morph deltas were already released after GPU upload")
            return
        }
        _morphTargetCount = morphTargets.count
        vrmLog("[VRMPrimitive] Creating block-sparse GPU morph buffers for \(morphTargetCount) morph targets")
        createSoAMorphBuffers(device: device)
    }

    private enum MorphPositions {
        case empty
        case values([Float])
        case shared(Int)
    }

    private func buildBlockSparseMorphBuffers(_ positionsByTarget: [MorphPositions], device: MTLDevice) {
        let morphCount = positionsByTarget.count
        guard morphCount > 0, vertexCount > 0 else { return }

        let blocksPerTarget = (vertexCount + 63) / 64
        let totalMapEntries = morphCount * blocksPerTarget
        var blockMap = [UInt32](repeating: 0xFFFFFFFF, count: totalMapEntries)
        var packedBlocks: [VRMPackedMorphDelta] = []
        var physBlockCount: UInt32 = 0

        for (morphIdx, positions) in positionsByTarget.enumerated() {
            // Targets keep independent weights and masks, but identical POSITION
            // accessors can reference the same immutable physical blocks.
            if case .shared(let first) = positions {
                for b in 0..<blocksPerTarget {
                    blockMap[morphIdx * blocksPerTarget + b] = blockMap[first * blocksPerTarget + b]
                }
                continue
            }
            guard case .values(let floats) = positions, !floats.isEmpty else { continue }
            let availVerts = min(floats.count / 3, vertexCount)
            floats.withUnsafeBufferPointer { src in
                for b in 0..<blocksPerTarget {
                    let vStart = b * 64
                    if vStart >= availVerts { break }
                    let vEnd = min(vStart + 64, availVerts)
                    var nonZero = false
                    for v in vStart..<vEnd {
                        let idx = v * 3
                        if src[idx] != 0 || src[idx + 1] != 0 || src[idx + 2] != 0 {
                            nonZero = true
                            break
                        }
                    }
                    guard nonZero else { continue }
                    blockMap[morphIdx * blocksPerTarget + b] = physBlockCount
                    physBlockCount &+= 1
                    for lane in 0..<64 {
                        let v = vStart + lane
                        if v < availVerts {
                            let idx = v * 3
                            packedBlocks.append(VRMPackedMorphDelta(src[idx], src[idx + 1], src[idx + 2]))
                        } else {
                            packedBlocks.append(VRMPackedMorphDelta())
                        }
                    }
                }
            }
        }

        uploadBlockSparseBuffers(
            morphCount: morphCount,
            blocksPerTarget: blocksPerTarget,
            physBlockCount: Int(physBlockCount),
            blockMap: blockMap,
            packedBlocks: packedBlocks,
            device: device
        )
    }

    /// Create Structure-of-Arrays morph buffers for efficient GPU compute
    private func createSoAMorphBuffers(device: MTLDevice) {
        let morphCount = morphTargets.count
        guard morphCount > 0, vertexCount > 0 else { return }

        let blocksPerTarget = (vertexCount + 63) / 64
        let totalMapEntries = morphCount * blocksPerTarget
        var blockMap = [UInt32](repeating: 0xFFFFFFFF, count: totalMapEntries)
        var packedBlocks: [VRMPackedMorphDelta] = []
        var physBlockCount: UInt32 = 0

        for (morphIdx, morphTarget) in morphTargets.enumerated() {
            guard let deltas = morphTarget.positionDeltas, !deltas.isEmpty else { continue }
            let availVerts = min(deltas.count, vertexCount)
            for b in 0..<blocksPerTarget {
                let vStart = b * 64
                if vStart >= availVerts { break }
                let vEnd = min(vStart + 64, availVerts)
                var nonZero = false
                for v in vStart..<vEnd {
                    let d = deltas[v]
                    if d.x != 0 || d.y != 0 || d.z != 0 {
                        nonZero = true
                        break
                    }
                }
                guard nonZero else { continue }
                blockMap[morphIdx * blocksPerTarget + b] = physBlockCount
                physBlockCount &+= 1
                for lane in 0..<64 {
                    let v = vStart + lane
                    if v < availVerts {
                        packedBlocks.append(VRMPackedMorphDelta(deltas[v]))
                    } else {
                        packedBlocks.append(VRMPackedMorphDelta())
                    }
                }
            }
        }

        uploadBlockSparseBuffers(
            morphCount: morphCount,
            blocksPerTarget: blocksPerTarget,
            physBlockCount: Int(physBlockCount),
            blockMap: blockMap,
            packedBlocks: packedBlocks,
            device: device
        )
    }

    private func uploadBlockSparseBuffers(
        morphCount: Int,
        blocksPerTarget: Int,
        physBlockCount: Int,
        blockMap: [UInt32],
        packedBlocks: [VRMPackedMorphDelta],
        device: MTLDevice
    ) {
        morphBlocksPerTarget = blocksPerTarget
        morphPhysicalBlockCount = physBlockCount
        uploadedMorphTargetCount = morphCount
        uploadedMorphVertexCount = vertexCount

        var mask = [Bool](repeating: false, count: morphCount)
        if blocksPerTarget > 0 {
            for morphIdx in 0..<morphCount {
                let rowStart = morphIdx * blocksPerTarget
                let rowEnd = min(rowStart + blocksPerTarget, blockMap.count)
                for entryIdx in rowStart..<rowEnd {
                    if blockMap[entryIdx] != 0xFFFFFFFF {
                        mask[morphIdx] = true
                        break
                    }
                }
            }
        }
        nonZeroMorphMask = mask

        morphBlockMapBuffer = blockMap.withUnsafeBytes { bytes in
            device.makeBuffer(
                bytes: bytes.baseAddress!,
                length: max(bytes.count, MemoryLayout<UInt32>.stride),
                options: .storageModeShared
            )
        }
        morphBlockMapBuffer?.label = "Morph Sparse BlockMap"

        if packedBlocks.isEmpty {
            var zero = VRMPackedMorphDelta()
            morphPositionsSoA = device.makeBuffer(
                bytes: &zero,
                length: MemoryLayout<VRMPackedMorphDelta>.stride,
                options: .storageModeShared
            )
        } else {
            morphPositionsSoA = packedBlocks.withUnsafeBytes { bytes in
                device.makeBuffer(
                    bytes: bytes.baseAddress!,
                    length: bytes.count,
                    options: .storageModeShared
                )
            }
        }
        morphPositionsSoA?.label = "Morph Sparse DeltaBlocks"
    }

    // MARK: - Iron Dome Sanitization

    /// Sanitizes joint indices to prevent vertex explosions from out-of-bounds bone references.
    ///
    /// This is the "Iron Dome" sanitizer that catches:
    /// - **Sentinel values**: 65535 (0xFFFF) used by some exporters to mean "no bone"
    /// - **Out-of-bounds indices**: Joint indices >= actual bone count
    ///
    /// Both cases are remapped to joint 0 (root bone) with their weight zeroed out.
    ///
    /// - Parameter maxJointIndex: The maximum valid joint index (skin.joints.count - 1)
    /// - Returns: Number of joints that were sanitized
    @discardableResult
    public func sanitizeJoints(maxJointIndex: Int) -> Int {
        guard hasJoints, let attributeBuffer, vertexCount > 0 else {
            return 0
        }

        let maxValid = UInt32(maxJointIndex)
        var sanitizedCount = 0

        let vertexPointer = attributeBuffer.contents().bindMemory(to: VRMAttributeVertex.self, capacity: vertexCount)

        for i in 0..<vertexCount {
            var vertex = vertexPointer[i]
            var modified = false

            if vertex.joints.x > maxValid || vertex.joints.x == 65535 {
                vertex.joints.x = 0
                vertex.weights.x = 0
                modified = true
                sanitizedCount += 1
            }
            if vertex.joints.y > maxValid || vertex.joints.y == 65535 {
                vertex.joints.y = 0
                vertex.weights.y = 0
                modified = true
                sanitizedCount += 1
            }
            if vertex.joints.z > maxValid || vertex.joints.z == 65535 {
                vertex.joints.z = 0
                vertex.weights.z = 0
                modified = true
                sanitizedCount += 1
            }
            if vertex.joints.w > maxValid || vertex.joints.w == 65535 {
                vertex.joints.w = 0
                vertex.weights.w = 0
                modified = true
                sanitizedCount += 1
            }

            if modified {
                let weightSum = vertex.weights.x + vertex.weights.y + vertex.weights.z + vertex.weights.w
                if weightSum > 0.0001 {
                    vertex.weights = vertex.weights / weightSum
                } else {
                    vertex.weights = SIMD4<Float>(1, 0, 0, 0)
                }
                vertexPointer[i] = vertex
            }
        }

        if sanitizedCount > 0 {
            var newMaxJoint: UInt32 = 0
            for i in 0..<vertexCount {
                let joints = vertexPointer[i].joints
                newMaxJoint = max(newMaxJoint, joints.x, joints.y, joints.z, joints.w)
            }
            requiredPaletteSize = Int(newMaxJoint) + 1

            vrmLog("[IRON DOME] Sanitized \(sanitizedCount) out-of-bounds joint indices")
            vrmLog("  - Max valid joint: \(maxJointIndex)")
            vrmLog("  - New requiredPaletteSize: \(requiredPaletteSize)")
        }

        return sanitizedCount
    }

    // MARK: - First-Person Hidden Flags

    /// Computes per-vertex first-person hidden flags for `auto`-annotated meshes.
    ///
    /// A vertex is marked hidden (1) when any of its four skin joint slots references the
    /// head joint with a weight above `weightThreshold`. Vertices with no influence from
    /// the head joint are marked visible (0).
    ///
    /// - Parameters:
    ///   - joints: Per-vertex joint index quads (parallel to `weights`).
    ///   - weights: Per-vertex weight quads (parallel to `joints`).
    ///   - headJointIndex: The skin-local joint index that corresponds to the head bone.
    ///   - weightThreshold: Minimum weight to consider a joint influential (default 0.001).
    /// - Returns: One byte per vertex: 0 = visible in first-person, 1 = hidden.
    public static func computeFirstPersonHiddenFlags(
        joints: [SIMD4<UInt32>],
        weights: [SIMD4<Float>],
        headJointIndex: UInt32,
        weightThreshold: Float = 0.001
    ) -> [UInt8] {
        let count = min(joints.count, weights.count)
        var flags = [UInt8](repeating: 0, count: count)
        for i in 0..<count {
            let j = joints[i]
            let w = weights[i]
            if (j.x == headJointIndex && w.x > weightThreshold) ||
               (j.y == headJointIndex && w.y > weightThreshold) ||
               (j.z == headJointIndex && w.z > weightThreshold) ||
               (j.w == headJointIndex && w.w > weightThreshold) {
                flags[i] = 1
            }
        }
        return flags
    }

    /// Uploads `firstPersonHiddenFlags` to a Metal buffer on the given device.
    ///
    /// Call after populating `firstPersonHiddenFlags`. The buffer is stored in
    /// `firstPersonHiddenFlagsBuffer` and bound to the vertex shader at draw time
    /// when the camera mode is `.firstPerson`.
    public func uploadFirstPersonHiddenFlagsBuffer(device: MTLDevice) {
        guard !firstPersonHiddenFlags.isEmpty else { return }
        let length = firstPersonHiddenFlags.count * MemoryLayout<UInt8>.stride
        firstPersonHiddenFlagsBuffer = device.makeBuffer(
            bytes: firstPersonHiddenFlags,
            length: length,
            options: .storageModeShared
        )
        firstPersonHiddenFlagsBuffer?.label = "FirstPerson Hidden Flags"
    }

    /// Creates a CPU-side clone sharing immutable GPU buffers (`vertexBuffer`,
    /// `attributeBuffer`, `indexBuffer`, morph buffers) with copy-on-write safety
    /// when per-instance mutations (joint sanitization, scaling, body masks) occur.
    internal func cloneSharingGPUBuffers() -> VRMPrimitive {
        let copy = VRMPrimitive()
        copy.adoptGeometry(from: self)
        copy.materialIndex = materialIndex
        copy.isHidden = isHidden
        copy.firstPersonHiddenFlags = firstPersonHiddenFlags
        copy.firstPersonHiddenFlagsBuffer = nil
        return copy
    }

    /// Takes over `other`'s geometry: buffers by reference, layout flags, morph data and
    /// bounds. Material assignment, visibility and first-person flags stay this primitive's.
    internal func adoptGeometry(from other: VRMPrimitive) {
        vertexBuffer = other.vertexBuffer
        attributeBuffer = other.attributeBuffer
        indexBuffer = other.indexBuffer
        vertexCount = other.vertexCount
        indexCount = other.indexCount
        indexType = other.indexType
        indexBufferOffset = other.indexBufferOffset
        primitiveType = other.primitiveType
        hasNormals = other.hasNormals
        hasTexCoords = other.hasTexCoords
        hasTangents = other.hasTangents
        hasColors = other.hasColors
        hasJoints = other.hasJoints
        hasWeights = other.hasWeights
        requiredPaletteSize = other.requiredPaletteSize
        morphTargets = other.morphTargets
        _morphTargetCount = other.morphTargetCount
        uploadedMorphTargetCount = other.uploadedMorphTargetCount
        uploadedMorphVertexCount = other.uploadedMorphVertexCount
        morphBlocksPerTarget = other.morphBlocksPerTarget
        morphPhysicalBlockCount = other.morphPhysicalBlockCount
        morphStreamHandle = other.morphStreamHandle
        morphPositionsSoA = other.morphPositionsSoA
        morphBlockMapBuffer = other.morphBlockMapBuffer
        nonZeroMorphMask = other.nonZeroMorphMask
        localMin = other.localMin
        localMax = other.localMax
        skinningInputSample = other.skinningInputSample
        positionAccessorIndex = other.positionAccessorIndex
        jointsAccessorIndex = other.jointsAccessorIndex
        weightsAccessorIndex = other.weightsAccessorIndex
    }

    /// Duplicates `attributeBuffer` onto a fresh Metal buffer before mutating
    /// joint indices/weights in place so shared blueprint assets stay immutable.
    internal func ensureMutableAttributeBuffer(device: MTLDevice?) {
        guard let src = attributeBuffer, let dev = device ?? src.device as MTLDevice? else { return }
        guard let dst = dev.makeBuffer(bytes: src.contents(), length: src.length, options: .storageModeShared) else { return }
        dst.label = src.label
        attributeBuffer = dst
        skinningInputSample = nil
    }

    /// Uniformly scales vertex positions, morph deltas, and local AABB into fresh
    /// GPU buffers (copy-on-write) so blueprints remain immutable and DQS/LBS match.
    internal func scaleGeometryCopyOnWrite(by scale: Float, device: MTLDevice?) {
        guard abs(scale - 1.0) > 1e-5 else { return }

        morphStreamHandle = VRMMorphStreamHandle()
        localMin *= scale
        localMax *= scale

        if let src = vertexBuffer, vertexCount > 0 {
            let dev = device ?? src.device
            if let dst = dev.makeBuffer(bytes: src.contents(), length: src.length, options: .storageModeShared) {
                dst.label = src.label
                let ptr = dst.contents().bindMemory(to: VRMPositionVertex.self, capacity: vertexCount)
                for i in 0..<vertexCount {
                    ptr[i].position *= scale
                }
                vertexBuffer = dst
            }
        }

        if !morphTargets.isEmpty {
            for idx in morphTargets.indices {
                if var deltas = morphTargets[idx].positionDeltas {
                    for v in deltas.indices { deltas[v] *= scale }
                    morphTargets[idx].positionDeltas = deltas
                }
            }
        }

        if let src = morphPositionsSoA, morphPhysicalBlockCount > 0 {
            let dev = device ?? src.device
            if let dst = dev.makeBuffer(bytes: src.contents(), length: src.length, options: .storageModeShared) {
                dst.label = src.label
                let total = morphPhysicalBlockCount * 64
                let ptr = dst.contents().bindMemory(to: VRMPackedMorphDelta.self, capacity: total)
                for i in 0..<total {
                    ptr[i].x *= scale
                    ptr[i].y *= scale
                    ptr[i].z *= scale
                }
                morphPositionsSoA = dst
            }
        }
    }
}

// MARK: - Vertex Data

struct VertexData {
    var positions: [SIMD3<Float>] = []
    var normals: [SIMD3<Float>] = []
    var texCoords: [SIMD2<Float>] = []
    var colors: [SIMD4<Float>] = []
    var tangents: [SIMD4<Float>] = []
    var joints: [SIMD4<UInt32>] = []  // Changed to UInt32 to avoid truncation
    var weights: [SIMD4<Float>] = []

    func interleaved() -> [VRMVertex] {
        var vertices: [VRMVertex] = []

        for i in 0..<positions.count {
            var vertex = VRMVertex()

            vertex.position = positions[i]

            if i < normals.count {
                vertex.normal = normals[i]
            }

            if i < texCoords.count {
                vertex.texCoord = texCoords[i]
            }

            if i < colors.count {
                vertex.color = colors[i]
            }

            if i < joints.count {
                vertex.joints = joints[i]
            }

            if i < weights.count {
                vertex.weights = weights[i]
            }

            vertices.append(vertex)
        }

        return vertices
    }
}

// MARK: - Vertex Structure

/// CPU-side interleaved vertex used to construct and inspect mesh data.
///
/// GPU storage is split: ``VRMPositionVertex`` in ``VRMPrimitive/vertexBuffer``
/// and ``VRMAttributeVertex`` in ``VRMPrimitive/attributeBuffer``. Field
/// values are not quantized.
public struct VRMVertex: Sendable {
    /// Object-space position.
    public var position: SIMD3<Float> = [0, 0, 0]
    /// Object-space normal; defaults to `(0, 1, 0)` for meshes without supplied normals.
    public var normal: SIMD3<Float> = [0, 1, 0]
    /// Primary UV channel (`TEXCOORD_0`).
    public var texCoord: SIMD2<Float> = [0, 0]
    /// Per-vertex color from `COLOR_0`; defaults to opaque white when absent.
    public var color: SIMD4<Float> = [1, 1, 1, 1]
    /// Skin joint indices into the joint palette. `UInt32` matches the shader's `uint4`.
    public var joints: SIMD4<UInt32> = [0, 0, 0, 0]
    /// Skin weights summing to 1.0; default `(1, 0, 0, 0)` is identity-rigged to joint 0.
    public var weights: SIMD4<Float> = [1, 0, 0, 0]
}

// MARK: - Helper Types

enum AccessorType {
    case scalar
    case vec2
    case vec3
    case vec4
    case mat2
    case mat3
    case mat4

    var componentCount: Int {
        switch self {
        case .scalar: return 1
        case .vec2: return 2
        case .vec3: return 3
        case .vec4: return 4
        case .mat2: return 4
        case .mat3: return 9
        case .mat4: return 16
        }
    }
}

extension MTLPrimitiveType {
    init(gltfMode: Int) {
        switch gltfMode {
        case 0: self = .point
        case 1: self = .line
        case 2: self = .lineStrip
        case 3: self = .lineStrip // LINE_LOOP not directly supported
        case 4: self = .triangle
        case 5: self = .triangleStrip
        case 6: self = .triangleStrip // TRIANGLE_FAN not directly supported
        default: self = .triangle
        }
    }
}

/// Exporter sentinel for "no bone" (`UInt16.max` / 0xFFFF). Values at or
/// above this are not palette indices. Valid palettes may exceed 255.
func isSentinelJointIndex(_ index: UInt32) -> Bool {
    index >= 65535
}

// MARK: - Metal Format Mapping

extension VRMPrimitive {
    static func metalVertexFormat(componentType: Int, accessorType: String, normalized: Bool = false) -> MTLVertexFormat? {
        switch (componentType, accessorType, normalized) {
        // FLOAT (5126)
        case (5126, "SCALAR", _): return .float
        case (5126, "VEC2", _): return .float2
        case (5126, "VEC3", _): return .float3
        case (5126, "VEC4", _): return .float4

        // UNSIGNED_BYTE (5121)
        case (5121, "SCALAR", false): return .uchar
        case (5121, "SCALAR", true): return .ucharNormalized
        case (5121, "VEC2", false): return .uchar2
        case (5121, "VEC2", true): return .uchar2Normalized
        case (5121, "VEC3", false): return .uchar3
        case (5121, "VEC3", true): return .uchar3Normalized
        case (5121, "VEC4", false): return .uchar4
        case (5121, "VEC4", true): return .uchar4Normalized

        // UNSIGNED_SHORT (5123)
        case (5123, "SCALAR", false): return .ushort
        case (5123, "SCALAR", true): return .ushortNormalized
        case (5123, "VEC2", false): return .ushort2
        case (5123, "VEC2", true): return .ushort2Normalized
        case (5123, "VEC3", false): return .ushort3
        case (5123, "VEC3", true): return .ushort3Normalized
        case (5123, "VEC4", false): return .ushort4
        case (5123, "VEC4", true): return .ushort4Normalized

        // BYTE (5120)
        case (5120, "SCALAR", false): return .char
        case (5120, "SCALAR", true): return .charNormalized
        case (5120, "VEC2", false): return .char2
        case (5120, "VEC2", true): return .char2Normalized
        case (5120, "VEC3", false): return .char3
        case (5120, "VEC3", true): return .char3Normalized
        case (5120, "VEC4", false): return .char4
        case (5120, "VEC4", true): return .char4Normalized

        // SHORT (5122)
        case (5122, "SCALAR", false): return .short
        case (5122, "SCALAR", true): return .shortNormalized
        case (5122, "VEC2", false): return .short2
        case (5122, "VEC2", true): return .short2Normalized
        case (5122, "VEC3", false): return .short3
        case (5122, "VEC3", true): return .short3Normalized
        case (5122, "VEC4", false): return .short4
        case (5122, "VEC4", true): return .short4Normalized

        default:
            vrmLog("[VRMPrimitive] Unsupported format: componentType=\(componentType), type=\(accessorType), normalized=\(normalized)")
            return nil
        }
    }

    static func bytesPerComponent(_ componentType: Int) -> Int {
        switch componentType {
        case 5120, 5121: return 1  // BYTE, UNSIGNED_BYTE
        case 5122, 5123: return 2  // SHORT, UNSIGNED_SHORT
        case 5125, 5126: return 4  // UNSIGNED_INT, FLOAT
        default: return 4
        }
    }

    static func componentCount(for type: String) -> Int {
        switch type {
        case "SCALAR": return 1
        case "VEC2": return 2
        case "VEC3": return 3
        case "VEC4": return 4
        case "MAT2": return 4
        case "MAT3": return 9
        case "MAT4": return 16
        default: return 1
        }
    }
}

// MARK: - VRM Node

/// A node in the VRM scene graph. Owns transform, parent/child links, and optional mesh/skin references.
///
/// ## Discussion
/// `VRMNode` corresponds one-to-one with a glTF `node`. Animation, look-at,
/// constraint solving, and spring-bone simulation all read and write
/// ``translation`` / ``rotation`` / ``scale``; the renderer then composes
/// these into ``localMatrix`` and ``worldMatrix`` via
/// ``updateLocalMatrix()`` and ``updateWorldTransform()``.
///
/// The bind pose is captured at load time in ``initialTranslation``,
/// ``initialRotation``, and ``initialScale`` (after VRM 0.0 → 1.0
/// coordinate normalization, if any).  Procedural systems compute
/// deltas against this rest pose, and ``resetToBindPose()`` restores it.
public final class VRMNode {
    /// Source glTF node index; stable across loads.
    public let index: Int
    /// Source node name (often the humanoid bone name like `J_Bip_C_Head`).
    public let name: String?
    /// Monotonically incremented whenever any `VRMNode.parent` link is mutated so
    /// caches that pre-resolve strong parent pointers can validate in O(1) without
    /// per-frame `weak` reference loads.
    internal static let parentHierarchyRevision = Atomic<UInt64>(0)

    private weak var _parent: VRMNode?

    /// Parent node (weak to avoid retain cycles in the scene graph).
    public var parent: VRMNode? {
        get { _parent }
        set {
            _parent = newValue
            VRMNode.parentHierarchyRevision.wrappingAdd(1, ordering: .relaxed)
        }
    }

    /// Assigns the parent link without bumping the process-global `parentHierarchyRevision`.
    /// Used during offline hierarchy construction so background asset loads do not
    /// invalidate active crowd SpringBone caches.
    internal func setParentOffline(_ newParent: VRMNode?) {
        _parent = newParent
    }

    /// Child nodes; rendering walks this hierarchy.
    public var children: [VRMNode] = []

    /// Tracks the number of live nodes with `isHidden == true` so steady-state
    /// `isEffectivelyHidden` checks return `false` in O(1) without walking weak parent pointers.
    private static let hiddenNodeCount = Atomic<Int>(0)

    /// When `true`, the renderer skips this node and all of its descendants across color,
    /// depth-prepass, outline, and contact-shadow passes.
    public var isHidden: Bool = false {
        didSet {
            if isHidden != oldValue {
                VRMNode.hiddenNodeCount.wrappingAdd(isHidden ? 1 : -1, ordering: .relaxed)
            }
        }
    }

    deinit {
        if isHidden {
            VRMNode.hiddenNodeCount.wrappingAdd(-1, ordering: .relaxed)
        }
    }

    /// Returns `true` when this node or any ancestor has ``isHidden`` set.
    public var isEffectivelyHidden: Bool {
        if VRMNode.hiddenNodeCount.load(ordering: .relaxed) == 0 {
            return false
        }
        if isHidden { return true }
        var current = _parent
        while let node = current {
            if node.isHidden { return true }
            current = node._parent
        }
        return false
    }

    /// Local-space translation. Mutated by animation, constraints, and physics.
    ///
    /// Writing ``translation``, ``rotation`` or ``scale`` leaves ``localMatrix`` and
    /// ``worldMatrix`` unchanged until you call ``updateWorldTransform()``. To read
    /// ``localMatrix`` alone after a write, call ``updateLocalMatrix()`` first.
    /// Deferring lets a batch of writes cost one matrix rebuild.
    public var translation: SIMD3<Float> = [0, 0, 0] { didSet { localMatrixDirty = true } }
    /// Local-space rotation. Mutated by animation, look-at, constraints, and physics.
    /// Writes are deferred; see ``translation``.
    public var rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) { didSet { localMatrixDirty = true } }
    /// Local-space scale. Writes are deferred; see ``translation``.
    public var scale: SIMD3<Float> = [1, 1, 1] { didSet { localMatrixDirty = true } }

    /// Bind-pose translation captured at load time. Used by ``resetToBindPose()`` and retargeting.
    public var initialTranslation: SIMD3<Float>
    /// Bind-pose rotation captured at load time.
    public var initialRotation: simd_quatf
    /// Bind-pose scale captured at load time.
    public var initialScale: SIMD3<Float>

    /// `translation * rotation * scale`, recomputed by ``updateLocalMatrix()`` whenever the components change.
    ///
    /// As of #206, this property is **owned by** ``translation`` / ``rotation``
    /// / ``scale``: ``updateWorldTransform()`` re-derives it from T/R/S at the
    /// top of every call. Direct assignment (`node.localMatrix = …`) is
    /// supported only as a transient injection point — the value will be
    /// overwritten the next time the node, or any of its ancestors, runs
    /// through ``updateWorldTransform()``. To set a stable local pose, mutate
    /// T/R/S instead.
    public internal(set) var localMatrix: float4x4 = matrix_identity_float4x4 { didSet { localMatrixDirty = true } }
    /// `parent.worldMatrix * localMatrix`, recomputed by ``updateWorldTransform()``.
    public internal(set) var worldMatrix: float4x4 = matrix_identity_float4x4 {
        didSet { normalMatrixDirty = true }
    }
    private var _normalMatrix: float4x4 = matrix_identity_float4x4
    private var normalMatrixDirty: Bool = false

    /// Inverse-transpose of the world linear part, computed lazily on read so
    /// skeleton joint nodes that are never drawn non-skinned skip the 3×3
    /// matrix inversion during hierarchy walks. Reading mutates the internal
    /// cache and assumes synchronized access (e.g. under `VRMModel.lock`).
    public var normalMatrix: float4x4 {
        get {
            if normalMatrixDirty {
                _normalMatrix = AffineNormalMatrix.inverseTranspose(of: worldMatrix)
                normalMatrixDirty = false
            }
            return _normalMatrix
        }
        set {
            _normalMatrix = newValue
            normalMatrixDirty = false
        }
    }

    /// Bumps when ``worldMatrix`` is published or changes. Skinning uses this
    /// to skip palette rebuilds for joints that have not moved.
    public internal(set) var worldGeneration: UInt64 = 0
    private var hasPublishedWorld = false

    /// Number of times ``updateLocalMatrix()`` has run on this node.
    private(set) var localMatrixRebuildCount = 0

    /// Set by the ``translation`` / ``rotation`` / ``scale`` / ``localMatrix``
    /// setters and cleared by ``updateLocalMatrix()``; ``updateWorldTransform()``
    /// rebuilds ``localMatrix`` only while this is true. Assumes T/R/S are
    /// mutated on the thread that walks the hierarchy: a writer on another
    /// thread must call ``updateLocalMatrix()`` itself, as the in-tree ones do.
    private var localMatrixDirty = true

    /// World-space position of this node's origin, extracted from ``worldMatrix``. Used by spring-bone colliders.
    public var worldPosition: SIMD3<Float> {
        return SIMD3<Float>(worldMatrix[3][0], worldMatrix[3][1], worldMatrix[3][2])
    }

    /// Index into the model's `meshes` array if this node draws a mesh; `nil` otherwise.
    public var mesh: Int?
    /// Index into the model's `skins` array if this node is a skinned-mesh instance; `nil` otherwise.
    public var skin: Int?

    /// Creates a node programmatically without a glTF descriptor.
    public init(
        index: Int,
        name: String? = nil,
        translation: SIMD3<Float> = [0, 0, 0],
        rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        scale: SIMD3<Float> = [1, 1, 1],
        mesh: Int? = nil,
        skin: Int? = nil
    ) {
        self.index = index
        self.name = name
        self.mesh = mesh
        self.skin = skin
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
        self.initialTranslation = translation
        self.initialRotation = rotation
        self.initialScale = scale
        updateLocalMatrix()
    }

    /// Creates a node from a parsed glTF node. Decomposes a supplied 4x4 matrix into T/R/S when present.
    public init(index: Int, gltfNode: GLTFNode) {
        self.index = index
        self.name = gltfNode.name
        self.mesh = gltfNode.mesh
        self.skin = gltfNode.skin

        // Parse transform
        if let matrix = gltfNode.matrix, matrix.count == 16 {
            // GLTF matrices are stored in column-major order: indices 0-3 = column 0, 4-7 = column 1, etc.
            // float4x4 initializer takes columns, so we pass each column directly
            let m = float4x4(
                SIMD4<Float>(matrix[0], matrix[1], matrix[2], matrix[3]),     // column 0
                SIMD4<Float>(matrix[4], matrix[5], matrix[6], matrix[7]),     // column 1
                SIMD4<Float>(matrix[8], matrix[9], matrix[10], matrix[11]),   // column 2
                SIMD4<Float>(matrix[12], matrix[13], matrix[14], matrix[15])  // column 3 (translation)
            )

            // Decompose matrix to get T/R/S
            // This ensures that even if initialized with a matrix, we have valid T/R/S components
            // for the animation system to work with.
            let decomp = decomposeMatrix(m)
            self.translation = decomp.translation
            self.rotation = decomp.rotation
            self.scale = decomp.scale
        } else {
            if let t = gltfNode.translation, t.count == 3 {
                translation = SIMD3<Float>(t[0], t[1], t[2])
            }
            if let r = gltfNode.rotation, r.count == 4 {
                rotation = simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3])
            }
            if let s = gltfNode.scale, s.count == 3 {
                scale = SIMD3<Float>(s[0], s[1], s[2])
            }
        }

        // Store initial values as bind pose
        self.initialTranslation = translation
        self.initialRotation = rotation
        self.initialScale = scale

        // Update local matrix from T/R/S
        updateLocalMatrix()
    }

    /// Reset node transform to its initial bind pose (as defined in the file)
    public func resetToBindPose() {
        translation = initialTranslation
        rotation = initialRotation
        scale = initialScale
        updateLocalMatrix()
    }

    /// Recomputes ``localMatrix`` as `translate(translation) * rotate(rotation) * scale(scale)`.
    /// Call after mutating ``translation``, ``rotation``, or ``scale`` directly.
    public func updateLocalMatrix() {
        // Direct TRS composition (Column-Major):
        // T * R * S scales each rotation column by S and places T in column 3,
        // avoiding two full 4×4 matrix multiplications.
        let x = rotation.imag.x
        let y = rotation.imag.y
        let z = rotation.imag.z
        let w = rotation.real

        let xx = x * x
        let yy = y * y
        let zz = z * z
        let xy = x * y
        let xz = x * z
        let yz = y * z
        let wx = w * x
        let wy = w * y
        let wz = w * z

        let sx = scale.x
        let sy = scale.y
        let sz = scale.z

        let col0 = SIMD4<Float>((1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0)
        let col1 = SIMD4<Float>((2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0)
        let col2 = SIMD4<Float>((2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0)
        let col3 = SIMD4<Float>(translation.x, translation.y, translation.z, 1.0)

        localMatrix = float4x4(col0, col1, col2, col3)
        localMatrixDirty = false
        localMatrixRebuildCount += 1
    }

    @inline(__always)
    internal func updateWorldTransformShallowRoot() {
        if localMatrixDirty {
            updateLocalMatrix()
        }
        let newWorld = localMatrix
        if !hasPublishedWorld || newWorld != worldMatrix {
            worldMatrix = newWorld
            worldGeneration &+= 1
            hasPublishedWorld = true
        }
    }

    /// Recomputes ``worldMatrix`` for this node only (no recursion into ``children``)
    /// using an already-resolved `parentWorld` matrix, avoiding weak-reference loads.
    @inline(__always)
    internal func updateWorldTransformShallow(parentWorld: float4x4) {
        if localMatrixDirty {
            updateLocalMatrix()
        }

        let local = localMatrix
        #if DEBUG
        if local[0][0].isNaN || local[0][1].isNaN || local[0][2].isNaN || local[0][3].isNaN ||
           local[1][0].isNaN || local[1][1].isNaN || local[1][2].isNaN || local[1][3].isNaN ||
           local[2][0].isNaN || local[2][1].isNaN || local[2][2].isNaN || local[2][3].isNaN ||
           local[3][0].isNaN || local[3][1].isNaN || local[3][2].isNaN || local[3][3].isNaN {
            vrmLogAnimation("!!! CRITICAL ERROR: NaN detected in localMatrix for node \(name ?? "unnamed") BEFORE world transform update")
            localMatrix = matrix_identity_float4x4
        }
        #endif

        let newWorld = parentWorld * localMatrix
        if !hasPublishedWorld || newWorld != worldMatrix {
            worldMatrix = newWorld
            worldGeneration &+= 1
            hasPublishedWorld = true
        }
    }

    /// Recomputes ``worldMatrix`` for this node only (no recursion into ``children``).
    /// Used by SpringBone chain writeback to update chain joints in O(L) instead of O(L²).
    @inline(__always)
    internal func updateWorldTransformShallow() {
        if localMatrixDirty {
            updateLocalMatrix()
        }

        #if DEBUG
        if localMatrix[0][0].isNaN || localMatrix[0][1].isNaN || localMatrix[0][2].isNaN || localMatrix[0][3].isNaN ||
           localMatrix[1][0].isNaN || localMatrix[1][1].isNaN || localMatrix[1][2].isNaN || localMatrix[1][3].isNaN ||
           localMatrix[2][0].isNaN || localMatrix[2][1].isNaN || localMatrix[2][2].isNaN || localMatrix[2][3].isNaN ||
           localMatrix[3][0].isNaN || localMatrix[3][1].isNaN || localMatrix[3][2].isNaN || localMatrix[3][3].isNaN {
            vrmLogAnimation("!!! CRITICAL ERROR: NaN detected in localMatrix for node \(name ?? "unnamed") BEFORE world transform update")
            localMatrix = matrix_identity_float4x4
        }
        #endif

        let newWorld: float4x4
        if let parent = _parent {
            newWorld = parent.worldMatrix * localMatrix
        } else {
            newWorld = localMatrix
        }
        if !hasPublishedWorld || newWorld != worldMatrix {
            worldMatrix = newWorld
            worldGeneration &+= 1
            hasPublishedWorld = true
        }
    }

    /// Recomputes ``worldMatrix`` (and recurses through ``children``) by composing with the parent's world matrix.
    /// Call from each scene-graph root once per frame after animation has mutated local transforms.
    ///
    /// Refreshes ``localMatrix`` from the current ``translation`` / ``rotation``
    /// / ``scale`` first, so external callers that mutate those properties
    /// directly (without remembering to invoke ``updateLocalMatrix()``) still
    /// see the change reach ``worldMatrix``. This closed vrm-conformance #206,
    /// where the adapter's `root.translation = …; updateWorldTransform()`
    /// pattern left every spring-bone swing test SHA-identical to its
    /// no-animation settle pair because the cached `localMatrix` never
    /// picked up the displacement.
    public func updateWorldTransform() {
        updateWorldTransformShallow()

        let myWorld = worldMatrix
        let childList = children
        let count = childList.count
        var i = 0
        while i < count {
            childList[i].updateWorldTransformFromParent(myWorld)
            i &+= 1
        }
    }

    /// Recursive world-transform propagation passing `parentWorld` directly down the tree
    /// to avoid per-node weak-parent loads and dynamic dispatch.
    internal func updateWorldTransformFromParent(_ parentWorld: float4x4) {
        updateWorldTransformShallow(parentWorld: parentWorld)

        let childList = children
        let count = childList.count
        guard count > 0 else { return }
        let myWorld = worldMatrix
        var i = 0
        while i < count {
            childList[i].updateWorldTransformFromParent(myWorld)
            i &+= 1
        }
    }
}

// MARK: - VRM Skin

/// A skeletal skin: ordered joint array plus inverse bind matrices used to compute the per-frame joint palette.
///
/// The renderer's ``VRMSkinningSystem`` packs every model skin's joint matrices
/// into a single shared GPU buffer; ``bufferByteOffset`` and ``matrixOffset``
/// record where this skin's slice begins.
public final class VRMSkin {
    /// Source skin name from glTF.
    public let name: String?
    /// Ordered joint nodes; vertex `JOINTS_0` indices reference positions in this array.
    public var joints: [VRMNode] = []
    /// Inverse bind matrices, one per joint (identity if the source did not supply an accessor).
    public var inverseBindMatrices: [float4x4] = []
    /// Optional skeleton root node, used by debug tools.
    public var skeleton: VRMNode?

    /// Byte offset of this skin's joint matrices within the shared palette buffer.
    public var bufferByteOffset: Int = 0
    /// Matrix-count offset of this skin's palette slice (`bufferByteOffset / sizeof(float4x4)`).
    public var matrixOffset: Int = 0

    /// Creates an empty skin. Used by tests and incremental construction;
    /// production loading goes through ``init(from:nodes:document:bufferLoader:)``.
    public init(name: String? = nil) {
        self.name = name
    }

    /// Loads a skin from glTF: resolves joint node references and reads inverse bind matrices.
    ///
    /// - Throws: Any ``VRMError`` raised by `bufferLoader` when loading the inverse-bind-matrix accessor.
    public init(from gltfSkin: GLTFSkin, nodes: [VRMNode], document: GLTFDocument, bufferLoader: BufferLoader) throws {
        self.name = gltfSkin.name

        // Get joint nodes
        for jointIndex in gltfSkin.joints {
            if jointIndex < nodes.count {
                joints.append(nodes[jointIndex])
            }
        }

        // Get skeleton root
        if let skeletonIndex = gltfSkin.skeleton, skeletonIndex < nodes.count {
            skeleton = nodes[skeletonIndex]
        }

        // Load inverse bind matrices
        if let inverseBindMatricesIndex = gltfSkin.inverseBindMatrices {
            // Load actual inverse bind matrices from accessor
            do {
                inverseBindMatrices = try bufferLoader.loadAccessorAsMatrix4x4(inverseBindMatricesIndex)
                vrmLog("[VRMSkin] Loaded \(inverseBindMatrices.count) inverse bind matrices from accessor \(inverseBindMatricesIndex)")
            } catch {
                vrmLog("[VRMSkin] Failed to load inverse bind matrices: \(error), using identity matrices")
                inverseBindMatrices = Array(repeating: matrix_identity_float4x4, count: joints.count)
            }
        } else {
            // Use identity matrices if not specified
            vrmLog("[VRMSkin] No inverse bind matrices specified, using identity matrices")
            inverseBindMatrices = Array(repeating: matrix_identity_float4x4, count: joints.count)
        }
    }
}

// MARK: - VRM Texture

/// A Metal texture handle plus optional sampler, named per the source glTF texture.
///
/// Used by ``VRMMaterial`` to reference base color, normal, emissive,
/// shade, matcap, rim, and outline-width-mask textures.
public final class VRMTexture {
    /// Decoded GPU texture; `nil` if loading failed or was deferred.
    public var mtlTexture: MTLTexture?
    /// Sampler state resolved from the source glTF sampler — wrap mode per
    /// axis plus the magnification and minification filters it asked for.
    /// Shared between textures whose samplers resolve to the same
    /// descriptor. The renderer falls back to a linear/repeat sampler when
    /// nil (no device at load time, or a texture that failed to decode).
    public var sampler: MTLSamplerState?
    /// Source texture name from glTF, when available.
    public let name: String?

    /// Creates a texture wrapper. Both parameters are optional so the type can be constructed
    /// before GPU resources are ready.
    public init(name: String? = nil, mtlTexture: MTLTexture? = nil) {
        self.name = name
        self.mtlTexture = mtlTexture
    }

    /// Uploads straight-alpha RGBA8 pixel `Data` directly to a Metal texture without PNG/ImageIO decoding.
    ///
    /// Reuses VRMMetalKit's straight-alpha upload, coverage-aware linear-light mipmap generation,
    /// and optional BC7 block-compression pipeline.
    public static func makeRGBA8(
        data: Data,
        width: Int,
        height: Int,
        bytesPerRow: Int? = nil,
        sRGB: Bool = true,
        mipmapped: Bool = true,
        alphaIsCoverage: Bool = false,
        blockCompress: Bool = false,
        name: String? = nil,
        sampler: MTLSamplerState? = nil,
        device: MTLDevice
    ) throws -> VRMTexture {
        let pixelFormat: MTLPixelFormat = sRGB ? .rgba8Unorm_srgb : .rgba8Unorm
        guard let mtlTexture = TextureUploader.makeTexture(
            rgba8Data: data,
            width: width,
            height: height,
            bytesPerRow: bytesPerRow,
            pixelFormat: pixelFormat,
            device: device,
            mipmapped: mipmapped,
            alphaIsCoverage: alphaIsCoverage,
            blockCompress: sRGB && blockCompress
        ) else {
            throw GLTFError.invalidImageData(
                textureIndex: -1,
                reason: "Failed to upload RGBA8 texture '\(name ?? "unnamed")' (\(width)x\(height), \(data.count) bytes)",
                filePath: nil
            )
        }
        let texture = VRMTexture(name: name, mtlTexture: mtlTexture)
        texture.sampler = sampler
        return texture
    }

    /// Uploads a straight-alpha RGBA8 `UnsafeRawBufferPointer` directly to a Metal texture
    /// without copying into `Data` or invoking ImageIO.
    public static func makeRGBA8(
        bytes: UnsafeRawBufferPointer,
        width: Int,
        height: Int,
        bytesPerRow: Int? = nil,
        sRGB: Bool = true,
        mipmapped: Bool = true,
        alphaIsCoverage: Bool = false,
        blockCompress: Bool = false,
        name: String? = nil,
        sampler: MTLSamplerState? = nil,
        device: MTLDevice
    ) throws -> VRMTexture {
        let pixelFormat: MTLPixelFormat = sRGB ? .rgba8Unorm_srgb : .rgba8Unorm
        guard let mtlTexture = TextureUploader.makeTexture(
            rgba8Bytes: bytes,
            width: width,
            height: height,
            bytesPerRow: bytesPerRow,
            pixelFormat: pixelFormat,
            device: device,
            mipmapped: mipmapped,
            alphaIsCoverage: alphaIsCoverage,
            blockCompress: sRGB && blockCompress
        ) else {
            throw GLTFError.invalidImageData(
                textureIndex: -1,
                reason: "Failed to upload RGBA8 texture '\(name ?? "unnamed")' (\(width)x\(height), \(bytes.count) bytes)",
                filePath: nil
            )
        }
        let texture = VRMTexture(name: name, mtlTexture: mtlTexture)
        texture.sampler = sampler
        return texture
    }
}

// MARK: - VRM Material

/// A material: glTF PBR parameters plus optional MToon (VRM) parameters, alpha handling, and render-queue sorting.
///
/// ## Discussion
/// `VRMMaterial` carries both the standard glTF PBR-metallic-roughness fields
/// (base color, normal, emissive, metallic/roughness factors) and a separate
/// ``mtoon`` block holding the VRM-specific toon-shading parameters. The
/// renderer picks an appropriate pipeline based on ``alphaMode``,
/// ``transparentWithZWrite``, and whether ``mtoon`` is present.
///
/// Sorting between transparent primitives is driven by ``renderQueue`` and
/// ``renderQueueOffset`` (see the VRM 1.0 spec for the base values: 2000 for
/// OPAQUE, 2450 for MASK, 2510 for transparent-with-zwrite, 3000 for BLEND).
public final class VRMMaterial: @unchecked Sendable {
    /// Source material name from glTF.
    public let name: String?
    /// Base color (albedo) tint applied to ``baseColorTexture``. Clamped to `[0, 1]` per the glTF 2.0 spec.
    public var baseColorFactor: SIMD4<Float> = [1, 1, 1, 1]
    /// Base color texture (sRGB).
    public var baseColorTexture: VRMTexture?
    /// Tangent-space normal map used for surface detail.
    public var normalTexture: VRMTexture?
    /// glTF-core `normalTextureInfo.scale` — multiplies the X and Y
    /// components of the unpacked tangent-space normal before
    /// renormalisation. Defaults to `1.0`. VMK#290.
    public var normalScale: Float = 1.0
    /// glTF-core ambient-occlusion texture. The R channel carries the
    /// per-fragment occlusion value (0 = fully occluded, 1 = no
    /// occlusion). Modulates the indirect/ambient (GI) term only — never
    /// the direct toon-shaded term — via the spec factor
    /// `1.0 + occlusionStrength * (sample - 1.0)`, matching UniVRM /
    /// three-vrm / godot. VMK#293, VMK#310.
    public var occlusionTexture: VRMTexture?
    /// glTF-core `occlusionTextureInfo.strength` — scales the
    /// occlusion contribution. `0` disables occlusion (final factor =
    /// 1.0); `1` is full occlusion. Defaults to `1.0` per spec.
    /// VMK#293.
    public var occlusionStrength: Float = 1.0
    /// Emissive (self-illuminating) texture.
    public var emissiveTexture: VRMTexture?
    /// glTF `pbrMetallicRoughness.metallicRoughnessTexture` (linear; G = roughness, B = metallic).
    public var metallicRoughnessTexture: VRMTexture?
    /// `true` when ``metallicRoughnessTexture`` carries a runtime cosmetic finish map
    /// (managed by ``VRMTextureLayerStack``) that should render per-pixel gloss/metallic
    /// even when ``RendererConfig/enableMaterialFinish`` is `false`.
    public var hasCosmeticFinishMap: Bool = false
    /// glTF metallic factor. Ignored by the MToon path unless
    /// ``RendererConfig/enableMaterialFinish`` or ``hasCosmeticFinishMap`` is on; then values below ~0.7
    /// produce a broad sheen and values from ~0.7 a tight metal highlight.
    /// See ``MToonSpecularMode``.
    public var metallicFactor: Float = 0.0
    /// glTF roughness factor. Lobe width of the opt-in MToon finish (lower is
    /// tighter); no effect while the finish is off or ``metallicFactor`` is 0.
    public var roughnessFactor: Float = 1.0
    /// Emissive tint multiplied into ``emissiveTexture``.
    public var emissiveFactor: SIMD3<Float> = [0, 0, 0]
    /// Disables back-face culling when true.
    public var doubleSided: Bool = false
    /// Alpha rendering mode (`.opaque`, `.mask`, or `.blend`).
    public var alphaMode: VRMAlphaMode = .opaque
    /// Alpha-cutoff threshold for ``alphaMode`` == `.mask`.
    public var alphaCutoff: Float = 0.5

    /// Optional MToon shading parameters; non-nil for materials with the `VRMC_materials_mtoon` extension.
    public var mtoon: VRMMToonMaterial?

    /// Invokes `body` with `mtoon` if present.
    @inline(__always)
    internal func withMToon<R>(_ body: (VRMMToonMaterial) throws -> R) rethrows -> R? {
        guard let mtoon else { return nil }
        return try body(mtoon)
    }

    /// Spec version the material was authored against. VRM 0.x MToon parameters
    /// are converted to VRM 1.0 ramp space before shading; this flag remains
    /// available for shader paths whose semantics genuinely differ by source
    /// version.
    public var vrmVersion: VRMSpecVersion = .v1_0

    /// Render-queue value for transparency sorting (VRM 0.x uses Unity render-queue numbers; higher = drawn later).
    /// Default 2000 is the geometry queue; transparent materials typically sit at 3000+.
    public var renderQueue: Int = 2000

    /// Transparent material that still writes to the depth buffer.
    /// Critical for correctly layering face details (eyebrows/eyelashes over face skin).
    public var transparentWithZWrite: Bool = false

    /// Offset applied on top of the VRM-1.0 base render queue for the material's alpha mode.
    public var renderQueueOffset: Int = 0

    /// `KHR_texture_transform` UV transform parsed from ``baseColorTexture``'s `textureInfo` extensions.
    public var khrTextureTransform: GLTFKHRTextureTransform?
    /// `KHR_texture_transform` on ``normalTexture``'s `textureInfo`.
    public var normalTextureTransform: GLTFKHRTextureTransform?
    /// `KHR_texture_transform` on ``occlusionTexture``'s `textureInfo`.
    public var occlusionTextureTransform: GLTFKHRTextureTransform?
    /// `KHR_texture_transform` on ``emissiveTexture``'s `textureInfo`.
    public var emissiveTextureTransform: GLTFKHRTextureTransform?
    /// `KHR_texture_transform` on ``metallicRoughnessTexture``'s `textureInfo`.
    public var metallicRoughnessTextureTransform: GLTFKHRTextureTransform?

    /// Recomputes ``renderQueue`` from ``alphaMode``, ``transparentWithZWrite``,
    /// and ``renderQueueOffset`` per the VRM 1.0 specification.
    public func recomputeRenderQueue() {
        let clampedOffset: Int
        let base: Int
        switch alphaMode {
        case .opaque:
            clampedOffset = 0
            base = 2000
        case .mask:
            clampedOffset = 0
            base = 2450
        case .blend:
            if transparentWithZWrite {
                clampedOffset = max(0, min(9, renderQueueOffset))
                base = 2510
            } else {
                clampedOffset = max(-9, min(9, renderQueueOffset))
                base = 3000
            }
        }
        renderQueueOffset = clampedOffset
        renderQueue = base + clampedOffset
    }

    /// Updates ``baseColorFactor`` and optionally derives a matching MToon ``VRMMToonMaterial/shadeColorFactor``.
    public func setTint(
        _ color: SIMD4<Float>,
        updateShadeColor: Bool = true,
        shadeTintMultiplier: Float = 0.75
    ) {
        baseColorFactor = color
        if updateShadeColor, let mtoon = mtoon {
            mtoon.shadeColorFactor = SIMD3<Float>(
                color.x * shadeTintMultiplier,
                color.y * shadeTintMultiplier,
                color.z * shadeTintMultiplier
            )
        }
    }

    /// `true` when this material is transparent and writes to depth.
    /// Used by the render-item sorter to place these materials between OPAQUE and BLEND queues.
    public var isTransparentWithZWrite: Bool {
        transparentWithZWrite
    }

    /// Coarse pipeline bucket used to pick between opaque and blended render-pass pipeline states.
    public enum PipelineCategory: Equatable, Sendable {
        /// `OPAQUE` (and `MASK`, which the renderer also treats as opaque): no color blending.
        case opaque
        /// `BLEND` without depth writes: standard alpha-blend.
        case blend
        /// `BLEND` with depth writes enabled (transparent-with-zwrite layering).
        case blendZWrite
    }

    /// Picks a ``PipelineCategory`` from the alpha mode and the depth-write flag.
    public static func pipelineCategory(alphaMode: VRMAlphaMode, transparentWithZWrite: Bool) -> PipelineCategory {
        switch alphaMode {
        case .blend:
            return transparentWithZWrite ? .blendZWrite : .blend
        case .opaque, .mask:
            return .opaque
        }
    }

    /// Creates a material programmatically without a glTF descriptor.
    public init(name: String? = nil) {
        self.name = name
    }

    /// Creates a deep CPU clone of a material while remapping its `VRMTexture` wrappers.
    internal init(cloning other: VRMMaterial, remapTexture: (VRMTexture?) -> VRMTexture?) {
        self.name = other.name
        copyValues(from: other, remapTexture: remapTexture)
    }

    /// Overwrites every parameter except ``name`` with `other`'s, keeping this object's
    /// identity (and its ``mtoon`` block's, when both sides have one).
    internal func copyValues(from other: VRMMaterial, remapTexture: (VRMTexture?) -> VRMTexture?) {
        baseColorFactor = other.baseColorFactor
        baseColorTexture = remapTexture(other.baseColorTexture)
        normalTexture = remapTexture(other.normalTexture)
        normalScale = other.normalScale
        occlusionTexture = remapTexture(other.occlusionTexture)
        occlusionStrength = other.occlusionStrength
        emissiveTexture = remapTexture(other.emissiveTexture)
        metallicRoughnessTexture = remapTexture(other.metallicRoughnessTexture)
        hasCosmeticFinishMap = other.hasCosmeticFinishMap
        metallicFactor = other.metallicFactor
        roughnessFactor = other.roughnessFactor
        emissiveFactor = other.emissiveFactor
        doubleSided = other.doubleSided
        alphaMode = other.alphaMode
        alphaCutoff = other.alphaCutoff
        vrmVersion = other.vrmVersion
        renderQueue = other.renderQueue
        transparentWithZWrite = other.transparentWithZWrite
        renderQueueOffset = other.renderQueueOffset
        khrTextureTransform = other.khrTextureTransform
        normalTextureTransform = other.normalTextureTransform
        occlusionTextureTransform = other.occlusionTextureTransform
        emissiveTextureTransform = other.emissiveTextureTransform
        metallicRoughnessTextureTransform = other.metallicRoughnessTextureTransform
        if let source = other.mtoon {
            if let existing = mtoon {
                existing.copyValues(from: source, remapTexture: remapTexture)
            } else {
                mtoon = source.clone(remapTexture: remapTexture)
            }
        } else {
            mtoon = nil
        }
    }

    /// Builds a material from glTF + optional VRM 0.x material property block.
    ///
    /// Parses the standard PBR fields, the `VRMC_materials_mtoon` extension
    /// (VRM 1.0), and — when supplied — the legacy `VRM.materialProperties`
    /// dictionary (VRM 0.x). Computes the final ``renderQueue`` from the
    /// alpha-mode base plus the spec-clamped offset.
    ///
    /// - Parameters:
    ///   - gltfMaterial: Source glTF material.
    ///   - textures: Texture array used to resolve texture indices.
    ///   - vrm0MaterialProperty: Optional VRM 0.x material property; pass `nil` for VRM 1.0 sources.
    ///   - vrmVersion: Authored spec version retained for version-specific render paths.
    public init(from gltfMaterial: GLTFMaterial, textures: [VRMTexture], vrm0MaterialProperty: VRM0MaterialProperty? = nil, vrmVersion: VRMSpecVersion = .v1_0) {
        self.name = gltfMaterial.name
        self.vrmVersion = vrmVersion

        if let pbr = gltfMaterial.pbrMetallicRoughness {
            if let baseColor = pbr.baseColorFactor, baseColor.count == 4 {
                let unclamped = SIMD4<Float>(baseColor[0], baseColor[1], baseColor[2], baseColor[3])

                // DEBUG: Log parsed values before clamping
                #if DEBUG
                vrmLog("[VRMMaterial] Parsed '\(gltfMaterial.name ?? "unnamed")' baseColorFactor: \(unclamped)")
                if unclamped.x > 10.0 || unclamped.y > 10.0 || unclamped.z > 10.0 || unclamped.w > 10.0 {
                    vrmLog("  ⚠️ WARNING: Extreme baseColorFactor detected (>10.0)!")
                }
                if unclamped.x < 0.0 || unclamped.y < 0.0 || unclamped.z < 0.0 || unclamped.w < 0.0 {
                    vrmLog("  ⚠️ WARNING: Negative baseColorFactor detected!")
                }
                if unclamped.x.isNaN || unclamped.y.isNaN || unclamped.z.isNaN || unclamped.w.isNaN {
                    vrmLog("  ⚠️ ERROR: NaN detected in baseColorFactor!")
                }
                #endif

                // Clamp to valid range [0.0, 1.0] per glTF 2.0 spec
                baseColorFactor = simd_clamp(unclamped, SIMD4<Float>(repeating: 0.0), SIMD4<Float>(repeating: 1.0))

                if baseColorFactor != unclamped {
                    vrmLog("  🔧 Clamped baseColorFactor from \(unclamped) to \(baseColorFactor)")
                }
            }
            metallicFactor = pbr.metallicFactor ?? 0.0
            roughnessFactor = pbr.roughnessFactor ?? 1.0

            if let baseColorTextureInfo = pbr.baseColorTexture {
                if baseColorTextureInfo.index >= 0 && baseColorTextureInfo.index < textures.count {
                    baseColorTexture = textures[baseColorTextureInfo.index]
                }
                if let transform = baseColorTextureInfo.khrTextureTransform {
                    khrTextureTransform = transform
                }
            }
            if let mrTextureInfo = pbr.metallicRoughnessTexture {
                if mrTextureInfo.index >= 0 && mrTextureInfo.index < textures.count {
                    metallicRoughnessTexture = textures[mrTextureInfo.index]
                }
                metallicRoughnessTextureTransform = mrTextureInfo.khrTextureTransform
            }
        }

        // Load normal texture (provides surface detail like nose contours)
        if let normalTextureInfo = gltfMaterial.normalTexture,
           normalTextureInfo.index < textures.count {
            normalTexture = textures[normalTextureInfo.index]
            // glTF 2.0 normalTextureInfo.scale: amplifies the unpacked
            // tangent-space normal's XY before renormalisation. Default 1.0
            // per spec. VMK#290.
            normalScale = normalTextureInfo.scale ?? 1.0
            normalTextureTransform = normalTextureInfo.khrTextureTransform
        }

        // Load occlusion texture (per-fragment ambient occlusion, R
        // channel per glTF 2.0 spec). Sibling-gap to normalTexture.scale
        // — same wiring shape: a glTF-core textureInfo with its own
        // scalar parameter, missing from the VRMMetalKit MToon path
        // before VMK#293.
        if let occlusionTextureInfo = gltfMaterial.occlusionTexture,
           occlusionTextureInfo.index < textures.count {
            occlusionTexture = textures[occlusionTextureInfo.index]
            occlusionStrength = occlusionTextureInfo.strength ?? 1.0
            occlusionTextureTransform = occlusionTextureInfo.khrTextureTransform
        }

        // Load emissive texture (for glow effects)
        if let emissiveTextureInfo = gltfMaterial.emissiveTexture,
           emissiveTextureInfo.index < textures.count {
            emissiveTexture = textures[emissiveTextureInfo.index]
            emissiveTextureTransform = emissiveTextureInfo.khrTextureTransform
        }

        if let emissive = gltfMaterial.emissiveFactor, emissive.count == 3 {
            emissiveFactor = SIMD3<Float>(emissive[0], emissive[1], emissive[2])
        }

        // VRMC_materials_hdr_emissiveMultiplier-1.0 + KHR_materials_emissive_strength.
        // Both extensions scale `emissiveFactor` by a scalar. The VRMC spec
        // text reads: "Overwrite material.emissiveFactor of the target
        // material with the value multiplied by emissiveMultiplier." KHR is
        // the named glTF replacement and has identical semantics. When both
        // are present (vanishingly rare) the VRMC variant wins for explicit
        // alignment with VRM tooling. Negative multipliers are clamped to 0
        // per VRMC's `minimum: 0.0` schema bound. VMK#287.
        if let extensions = gltfMaterial.extensions {
            if let ext = extensions["VRMC_materials_hdr_emissiveMultiplier"] as? [String: Any],
               let m = floatScalar(from: ext["emissiveMultiplier"]) {
                emissiveFactor *= max(0, m)
            } else if let ext = extensions["KHR_materials_emissive_strength"] as? [String: Any],
                      let s = floatScalar(from: ext["emissiveStrength"]) {
                emissiveFactor *= max(0, s)
            }
        }

        doubleSided = gltfMaterial.doubleSided ?? false
        alphaMode = VRMAlphaMode(gltfValue: gltfMaterial.alphaMode)
        alphaCutoff = gltfMaterial.alphaCutoff ?? 0.5

        // Parse MToon extension if present
        // VRM 1.0: per-material VRMC_materials_mtoon extension
        if let extensions = gltfMaterial.extensions,
           let mtoonExt = extensions["VRMC_materials_mtoon"] as? [String: Any] {
            mtoon = parseMToonExtension(mtoonExt, textures: textures)

            // VRM 1.0: explicit transparentWithZWrite flag
            if let twzw = mtoonExt["transparentWithZWrite"] as? Bool {
                transparentWithZWrite = twzw
            }
            // VRM 1.0: renderQueueOffsetNumber for sorting within category
            // Compute final renderQueue from base + offset per VRM 1.0 spec
            if let rqOffset = mtoonExt["renderQueueOffsetNumber"] as? Int {
                // Clamp offset to spec-defined ranges per alphaMode / transparentWithZWrite
                let clampedOffset: Int
                switch alphaMode {
                case .opaque, .mask:
                    if rqOffset != 0 {
                        vrmLog("[VRMMaterial] renderQueueOffsetNumber \(rqOffset) ignored for \(alphaMode.rawValue) (spec requires 0)")
                    }
                    clampedOffset = 0
                case .blend:
                    if transparentWithZWrite {
                        if rqOffset < 0 || rqOffset > 9 {
                            vrmLog("[VRMMaterial] renderQueueOffsetNumber \(rqOffset) clamped to [0,9] for BLEND+zWrite=true")
                        }
                        clampedOffset = max(0, min(9, rqOffset))
                    } else {
                        if rqOffset < -9 || rqOffset > 9 {
                            vrmLog("[VRMMaterial] renderQueueOffsetNumber \(rqOffset) clamped to [-9,9] for BLEND+zWrite=false")
                        }
                        clampedOffset = max(-9, min(9, rqOffset))
                    }
                }
                renderQueueOffset = clampedOffset
            }
            recomputeRenderQueue()
            // Wire KHR_texture_transform from baseColorTexture into mtoon
            if let transform = khrTextureTransform {
                mtoon?.textureTransform = transform
            }
        }
        // VRM 0.x: material properties from document-level VRM extension
        else if let vrm0Prop = vrm0MaterialProperty {
            mtoon = vrm0Prop.toMToonMaterial(textures: textures)

            // Also get base color from VRM 0.x _Color vector property if present (sRGB to Linear)
            if let colorVec = vrm0Prop.vectorProperties["_Color"], colorVec.count >= 4 {
                // Convert RGB from sRGB to linear, alpha stays linear
                let r = sRGBToLinear(colorVec[0])
                let g = sRGBToLinear(colorVec[1])
                let b = sRGBToLinear(colorVec[2])
                let a = colorVec[3]  // Alpha stays linear
                baseColorFactor = SIMD4<Float>(r, g, b, a)
            }

            // Get renderQueue from VRM 0.x material (used for sorting transparent materials)
            if let queue = vrm0Prop.renderQueue {
                renderQueue = queue
            }

            // VRM 0.x: Read _ZWrite and _BlendMode from floatProperties and normalize to VRM 1.0 fields.
            let explicitZWrite = vrm0Prop.floatProperties["_ZWrite"].map { $0 == 1.0 }
            if vrm0Prop.shader == "VRM/UnlitTransparentZWrite" {
                alphaMode = .blend
                transparentWithZWrite = explicitZWrite ?? true
            } else if let bm = vrm0Prop.floatProperties["_BlendMode"] {
                let vrm0BlendMode = Int(bm)
                switch vrm0BlendMode {
                case 0:
                    alphaMode = .opaque
                case 1:
                    alphaMode = .mask
                case 2:
                    alphaMode = .blend
                    if explicitZWrite == true {
                        transparentWithZWrite = true
                    }
                case 3:
                    alphaMode = .blend
                    transparentWithZWrite = true
                default:
                    alphaMode = .opaque
                }
            } else if alphaMode == .blend, explicitZWrite == true {
                transparentWithZWrite = true
            }
        } else {
            recomputeRenderQueue()
        }
    }

    /// Helper to convert sRGB color value to linear (gamma decoding)
    private func sRGBToLinear(_ value: Float) -> Float {
        return value <= 0.04045 ? value / 12.92 : pow((value + 0.055) / 1.055, 2.4)
    }

    /// Extract a `[Float]` from an MToon JSON value where AnyCodable may have
    /// decoded array elements as `Int` rather than `Double` (e.g. `[1, 1, 1]`
    /// in the JSON literal). The `as? [Double]` cast at the call sites was
    /// silently failing for spec-conformant integer-valued vectors.
    private func floatArray(from value: Any?, count: Int) -> [Float]? {
        guard let array = value as? [Any], array.count >= count else { return nil }
        let parsed: [Float] = array.compactMap { floatScalar(from: $0) }
        return parsed.count >= count ? parsed : nil
    }

    /// Extract a `Float` from an MToon JSON scalar. ``AnyCodable`` tries
    /// `Int` before `Double` when decoding numbers, so JSON literals like
    /// `1.0`, `-1`, and `0` are stored as `Int`. The prior `as? Double`
    /// casts silently failed for those values, leaving every affected
    /// factor (shadingShift, shadingToony, rimLightingMix, …) stuck at
    /// its `VRMMToonMaterial` default — see VMK#238 and VMK#239.
    private func floatScalar(from value: Any?) -> Float? {
        if let intVal = value as? Int { return Float(intVal) }
        if let doubleVal = value as? Double { return Float(doubleVal) }
        if let floatVal = value as? Float { return floatVal }
        return nil
    }

    private func parseMToonExtension(_ mtoonExt: [String: Any], textures: [VRMTexture]) -> VRMMToonMaterial {
        let mtoon = VRMMToonMaterial()

        // Shade color factor
        if let shadeColorFactor = floatArray(from: mtoonExt["shadeColorFactor"], count: 3) {
            mtoon.shadeColorFactor = SIMD3<Float>(shadeColorFactor[0],
                                                  shadeColorFactor[1],
                                                  shadeColorFactor[2])
        }

        // Shading properties
        if let shadingToonyFactor = floatScalar(from: mtoonExt["shadingToonyFactor"]) {
            mtoon.shadingToonyFactor = shadingToonyFactor
        }
        if let shadingShiftFactor = floatScalar(from: mtoonExt["shadingShiftFactor"]) {
            mtoon.shadingShiftFactor = shadingShiftFactor
        }

        // Global illumination
        if let giEqualizationFactor = floatScalar(from: mtoonExt["giEqualizationFactor"]) {
            mtoon.giEqualizationFactor = giEqualizationFactor
        }

        // MatCap properties
        if let matcapFactor = floatArray(from: mtoonExt["matcapFactor"], count: 3) {
            mtoon.matcapFactor = SIMD3<Float>(matcapFactor[0],
                                              matcapFactor[1],
                                              matcapFactor[2])
        }

        // Parametric rim lighting
        if let parametricRimColorFactor = floatArray(from: mtoonExt["parametricRimColorFactor"], count: 3) {
            mtoon.parametricRimColorFactor = SIMD3<Float>(parametricRimColorFactor[0],
                                                          parametricRimColorFactor[1],
                                                          parametricRimColorFactor[2])
        }
        if let parametricRimFresnelPowerFactor = floatScalar(from: mtoonExt["parametricRimFresnelPowerFactor"]) {
            mtoon.parametricRimFresnelPowerFactor = parametricRimFresnelPowerFactor
        }
        if let parametricRimLiftFactor = floatScalar(from: mtoonExt["parametricRimLiftFactor"]) {
            mtoon.parametricRimLiftFactor = parametricRimLiftFactor
        }
        if let rimLightingMixFactor = floatScalar(from: mtoonExt["rimLightingMixFactor"]) {
            mtoon.rimLightingMixFactor = rimLightingMixFactor
        }

        // Outline properties
        if let outlineWidthMode = mtoonExt["outlineWidthMode"] as? String {
            mtoon.outlineWidthMode = VRMOutlineWidthMode(rawValue: outlineWidthMode) ?? .none
        }
        if let outlineWidthFactor = floatScalar(from: mtoonExt["outlineWidthFactor"]) {
            mtoon.outlineWidthFactor = outlineWidthFactor
        }
        if let outlineColorFactor = floatArray(from: mtoonExt["outlineColorFactor"], count: 3) {
            mtoon.outlineColorFactor = SIMD3<Float>(outlineColorFactor[0],
                                                    outlineColorFactor[1],
                                                    outlineColorFactor[2])
        }
        if let outlineLightingMixFactor = floatScalar(from: mtoonExt["outlineLightingMixFactor"]) {
            mtoon.outlineLightingMixFactor = outlineLightingMixFactor
        }

        // UV Animation properties
        if let uvAnimationScrollXSpeedFactor = floatScalar(from: mtoonExt["uvAnimationScrollXSpeedFactor"]) {
            mtoon.uvAnimationScrollXSpeedFactor = uvAnimationScrollXSpeedFactor
        }
        if let uvAnimationScrollYSpeedFactor = floatScalar(from: mtoonExt["uvAnimationScrollYSpeedFactor"]) {
            mtoon.uvAnimationScrollYSpeedFactor = uvAnimationScrollYSpeedFactor
        }
        if let uvAnimationRotationSpeedFactor = floatScalar(from: mtoonExt["uvAnimationRotationSpeedFactor"]) {
            mtoon.uvAnimationRotationSpeedFactor = uvAnimationRotationSpeedFactor
        }

        // Texture references (resolved directly to VRMTexture instances)
        if let shadeMultiplyTexture = mtoonExt["shadeMultiplyTexture"] as? [String: Any],
           let index = shadeMultiplyTexture["index"] as? Int,
           index >= 0, index < textures.count {
            mtoon.shadeMultiplyTexture = textures[index]
            mtoon.shadeMultiplyTextureTransform = Self.textureTransform(in: shadeMultiplyTexture)
        }

        // Shading shift texture with scale support
        if let shadingShiftTexture = mtoonExt["shadingShiftTexture"] as? [String: Any],
           let index = shadingShiftTexture["index"] as? Int,
           index >= 0, index < textures.count {
            let texCoord = shadingShiftTexture["texCoord"] as? Int
            let scale = floatScalar(from: shadingShiftTexture["scale"])
            mtoon.shadingShiftTexture = VRMShadingShiftTexture(
                texture: textures[index],
                texCoord: texCoord,
                scale: scale
            )
            mtoon.shadingShiftTextureTransform = Self.textureTransform(in: shadingShiftTexture)
        }

        // MatCap texture
        if let matcapTexture = mtoonExt["matcapTexture"] as? [String: Any],
           let index = matcapTexture["index"] as? Int,
           index >= 0, index < textures.count {
            mtoon.matcapTexture = textures[index]
            mtoon.matcapTextureTransform = Self.textureTransform(in: matcapTexture)
        }

        // Rim multiply texture
        if let rimMultiplyTexture = mtoonExt["rimMultiplyTexture"] as? [String: Any],
           let index = rimMultiplyTexture["index"] as? Int,
           index >= 0, index < textures.count {
            mtoon.rimMultiplyTexture = textures[index]
            mtoon.rimMultiplyTextureTransform = Self.textureTransform(in: rimMultiplyTexture)
        }

        // Outline width multiply texture
        if let outlineWidthMultiplyTexture = mtoonExt["outlineWidthMultiplyTexture"] as? [String: Any],
           let index = outlineWidthMultiplyTexture["index"] as? Int,
           index >= 0, index < textures.count {
            mtoon.outlineWidthMultiplyTexture = textures[index]
            mtoon.outlineWidthMultiplyTextureTransform = Self.textureTransform(in: outlineWidthMultiplyTexture)
        }

        // UV animation mask texture
        if let uvAnimationMaskTexture = mtoonExt["uvAnimationMaskTexture"] as? [String: Any],
           let index = uvAnimationMaskTexture["index"] as? Int,
           index >= 0, index < textures.count {
            mtoon.uvAnimationMaskTexture = textures[index]
            mtoon.uvAnimationMaskTextureTransform = Self.textureTransform(in: uvAnimationMaskTexture)
        }

        return mtoon
    }

    /// The `KHR_texture_transform` declared on an MToon extension `textureInfo` object.
    private static func textureTransform(in textureInfo: [String: Any]) -> GLTFKHRTextureTransform? {
        guard let extensions = textureInfo["extensions"] as? [String: Any],
              let transform = extensions["KHR_texture_transform"] as? [String: Any] else {
            return nil
        }
        return GLTFKHRTextureTransform.parse(from: transform)
    }
}

// MARK: - Matrix Extensions

extension float4x4 {
    init(translation t: SIMD3<Float>) {
        self = matrix_identity_float4x4
        columns.3.x = t.x
        columns.3.y = t.y
        columns.3.z = t.z
    }

    init(scaling s: SIMD3<Float>) {
        self = matrix_identity_float4x4
        columns.0.x = s.x
        columns.1.y = s.y
        columns.2.z = s.z
    }
}

// MARK: - Matrix Decomposition

private func decomposeMatrix(_ matrix: float4x4) -> (translation: SIMD3<Float>, rotation: simd_quatf, scale: SIMD3<Float>) {
    let translation = SIMD3<Float>(matrix.columns.3.x, matrix.columns.3.y, matrix.columns.3.z)

    var column0 = SIMD3<Float>(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z)
    var column1 = SIMD3<Float>(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z)
    var column2 = SIMD3<Float>(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z)

    var scaleX = length(column0)
    var scaleY = length(column1)
    var scaleZ = length(column2)

    if scaleX > 1e-6 { column0 /= scaleX } else { scaleX = 1 }
    if scaleY > 1e-6 { column1 /= scaleY } else { scaleY = 1 }
    if scaleZ > 1e-6 { column2 /= scaleZ } else { scaleZ = 1 }

    var rotationMatrix = float3x3(columns: (column0, column1, column2))

    // Correct for negative scale
    if simd_determinant(rotationMatrix) < 0 {
        scaleX = -scaleX
        rotationMatrix.columns.0 = -rotationMatrix.columns.0
    }

    let rotation = simd_quatf(rotationMatrix)
    let scale = SIMD3<Float>(scaleX, scaleY, scaleZ)

    return (translation, rotation, scale)
}
