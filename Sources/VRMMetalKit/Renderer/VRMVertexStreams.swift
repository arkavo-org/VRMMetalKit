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

import Metal
import simd

/// Position-only vertex used by depth, silhouette, morph base input, and CPU AABB walks.
///
/// `SIMD3<Float>` is 16 bytes, matching Metal's `float3` alignment so compute kernels
/// can read `vertexBuffer` directly without an extra copy.
public struct VRMPositionVertex: Sendable {
    public var position: SIMD3<Float> = [0, 0, 0]

    public init(position: SIMD3<Float> = [0, 0, 0]) {
        self.position = position
    }
}

/// Packed 40-byte non-position vertex attributes for GPU main, outline, and depth passes.
///
/// ## 2.0 Packed Layout (40 bytes vs. 1.x 80 bytes — 50% bandwidth & memory reduction)
/// - `normalPacked`: `SIMD4<Int16>` (8 B, `.short4Normalized`) — 16-bit signed unit normal
/// - `texCoord`: `SIMD2<Float>` (8 B, `.float2`) — full 32-bit float UV coordinates
/// - `colorPacked`: `SIMD4<Float16>` (8 B, `.half4`) — 16-bit float RGBA color (HDR-capable)
/// - `jointsPacked`: `SIMD4<UInt16>` (8 B, `.ushort4`) — 16-bit glTF joint indices (`0...65535`)
/// - `weightsPacked`: `SIMD4<UInt16>` (8 B, `.ushort4Normalized`) — 16-bit normalized skin weights
public struct VRMAttributeVertex: Sendable {
    public var normalPacked: SIMD4<Int16>
    public var texCoord: SIMD2<Float>
    public var colorPacked: SIMD4<Float16>
    public var jointsPacked: SIMD4<UInt16>
    public var weightsPacked: SIMD4<UInt16>

    @inline(__always)
    public static func packNormal(_ n: SIMD3<Float>) -> SIMD4<Int16> {
        let clamped = simd_clamp(n, SIMD3<Float>(repeating: -1.0), SIMD3<Float>(repeating: 1.0))
        return SIMD4<Int16>(
            Int16((clamped.x * 32767.0).rounded()),
            Int16((clamped.y * 32767.0).rounded()),
            Int16((clamped.z * 32767.0).rounded()),
            0
        )
    }

    @inline(__always)
    public static func unpackNormal(_ p: SIMD4<Int16>) -> SIMD3<Float> {
        let inv: Float = 1.0 / 32767.0
        return SIMD3<Float>(
            max(-1.0, Float(p.x) * inv),
            max(-1.0, Float(p.y) * inv),
            max(-1.0, Float(p.z) * inv)
        )
    }

    @inline(__always)
    public static func packColor(_ c: SIMD4<Float>) -> SIMD4<Float16> {
        SIMD4<Float16>(Float16(c.x), Float16(c.y), Float16(c.z), Float16(c.w))
    }

    @inline(__always)
    public static func unpackColor(_ p: SIMD4<Float16>) -> SIMD4<Float> {
        SIMD4<Float>(Float(p.x), Float(p.y), Float(p.z), Float(p.w))
    }

    @inline(__always)
    public static func packJoints(_ j: SIMD4<UInt32>) -> SIMD4<UInt16> {
        SIMD4<UInt16>(
            UInt16(clamping: j.x),
            UInt16(clamping: j.y),
            UInt16(clamping: j.z),
            UInt16(clamping: j.w)
        )
    }

    @inline(__always)
    public static func unpackJoints(_ p: SIMD4<UInt16>) -> SIMD4<UInt32> {
        SIMD4<UInt32>(UInt32(p.x), UInt32(p.y), UInt32(p.z), UInt32(p.w))
    }

    @inline(__always)
    public static func packWeights(_ w: SIMD4<Float>) -> SIMD4<UInt16> {
        let clamped = simd_clamp(w, SIMD4<Float>(repeating: 0.0), SIMD4<Float>(repeating: 1.0))
        return SIMD4<UInt16>(
            UInt16((clamped.x * 65535.0).rounded()),
            UInt16((clamped.y * 65535.0).rounded()),
            UInt16((clamped.z * 65535.0).rounded()),
            UInt16((clamped.w * 65535.0).rounded())
        )
    }

    @inline(__always)
    public static func unpackWeights(_ p: SIMD4<UInt16>) -> SIMD4<Float> {
        let inv: Float = 1.0 / 65535.0
        return SIMD4<Float>(
            Float(p.x) * inv,
            Float(p.y) * inv,
            Float(p.z) * inv,
            Float(p.w) * inv
        )
    }

    public var normal: SIMD3<Float> {
        get { Self.unpackNormal(normalPacked) }
        set { normalPacked = Self.packNormal(newValue) }
    }

    public var color: SIMD4<Float> {
        get { Self.unpackColor(colorPacked) }
        set { colorPacked = Self.packColor(newValue) }
    }

    public var joints: SIMD4<UInt32> {
        get { Self.unpackJoints(jointsPacked) }
        set { jointsPacked = Self.packJoints(newValue) }
    }

    public var weights: SIMD4<Float> {
        get { Self.unpackWeights(weightsPacked) }
        set { weightsPacked = Self.packWeights(newValue) }
    }

    public init(
        normal: SIMD3<Float> = [0, 1, 0],
        texCoord: SIMD2<Float> = [0, 0],
        color: SIMD4<Float> = [1, 1, 1, 1],
        joints: SIMD4<UInt32> = [0, 0, 0, 0],
        weights: SIMD4<Float> = [1, 0, 0, 0]
    ) {
        self.normalPacked = Self.packNormal(normal)
        self.texCoord = texCoord
        self.colorPacked = Self.packColor(color)
        self.jointsPacked = Self.packJoints(joints)
        self.weightsPacked = Self.packWeights(weights)
    }

    @inline(__always)
    internal static func initFromPacked(
        normalPacked: SIMD4<Int16>,
        texCoord: SIMD2<Float>,
        colorPacked: SIMD4<Float16>,
        jointsPacked: SIMD4<UInt16>,
        weightsPacked: SIMD4<UInt16>
    ) -> VRMAttributeVertex {
        VRMAttributeVertex(
            normalPacked: normalPacked,
            texCoord: texCoord,
            colorPacked: colorPacked,
            jointsPacked: jointsPacked,
            weightsPacked: weightsPacked
        )
    }

    internal init(
        normalPacked: SIMD4<Int16>,
        texCoord: SIMD2<Float>,
        colorPacked: SIMD4<Float16>,
        jointsPacked: SIMD4<UInt16>,
        weightsPacked: SIMD4<UInt16>
    ) {
        self.normalPacked = normalPacked
        self.texCoord = texCoord
        self.colorPacked = colorPacked
        self.jointsPacked = jointsPacked
        self.weightsPacked = weightsPacked
    }
}

/// Split / join and per-pass Metal vertex descriptors for packed 2.0 vertex streams.
public enum VRMVertexStreams {
    public static func split(_ vertex: VRMVertex) -> (VRMPositionVertex, VRMAttributeVertex) {
        (
            VRMPositionVertex(position: vertex.position),
            VRMAttributeVertex(
                normal: vertex.normal,
                texCoord: vertex.texCoord,
                color: vertex.color,
                joints: vertex.joints,
                weights: vertex.weights
            )
        )
    }

    public static func split(_ vertices: [VRMVertex]) -> ([VRMPositionVertex], [VRMAttributeVertex]) {
        var positions = [VRMPositionVertex]()
        var attributes = [VRMAttributeVertex]()
        positions.reserveCapacity(vertices.count)
        attributes.reserveCapacity(vertices.count)
        for vertex in vertices {
            let parts = split(vertex)
            positions.append(parts.0)
            attributes.append(parts.1)
        }
        return (positions, attributes)
    }

    public static func join(position: VRMPositionVertex, attributes: VRMAttributeVertex) -> VRMVertex {
        var vertex = VRMVertex()
        vertex.position = position.position
        vertex.normal = attributes.normal
        vertex.texCoord = attributes.texCoord
        vertex.color = attributes.color
        vertex.joints = attributes.joints
        vertex.weights = attributes.weights
        return vertex
    }

    /// Main / outline / skinned color pass: positions in buffer 0, packed attributes in
    /// ``ResourceIndices/attributeBuffer``.
    public static func applyMainPass(to descriptor: MTLVertexDescriptor, skinned: Bool) {
        let posIdx = ResourceIndices.vertexBuffer
        let attrIdx = ResourceIndices.attributeBuffer

        descriptor.attributes[0].format = .float3
        descriptor.attributes[0].offset = MemoryLayout<VRMPositionVertex>.offset(of: \.position)!
        descriptor.attributes[0].bufferIndex = posIdx

        descriptor.attributes[1].format = .short4Normalized
        descriptor.attributes[1].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.normalPacked)!
        descriptor.attributes[1].bufferIndex = attrIdx

        descriptor.attributes[2].format = .float2
        descriptor.attributes[2].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.texCoord)!
        descriptor.attributes[2].bufferIndex = attrIdx

        descriptor.attributes[3].format = .half4
        descriptor.attributes[3].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.colorPacked)!
        descriptor.attributes[3].bufferIndex = attrIdx

        if skinned {
            descriptor.attributes[4].format = .ushort4
            descriptor.attributes[4].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.jointsPacked)!
            descriptor.attributes[4].bufferIndex = attrIdx

            descriptor.attributes[5].format = .ushort4Normalized
            descriptor.attributes[5].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.weightsPacked)!
            descriptor.attributes[5].bufferIndex = attrIdx
        }

        descriptor.layouts[posIdx].stride = MemoryLayout<VRMPositionVertex>.stride
        descriptor.layouts[attrIdx].stride = MemoryLayout<VRMAttributeVertex>.stride
    }

    /// Depth prepass: positions always; packed 16-bit joints/weights only when skinned.
    public static func applyDepth(to descriptor: MTLVertexDescriptor, skinned: Bool) {
        let posIdx = ResourceIndices.vertexBuffer
        descriptor.attributes[0].format = .float3
        descriptor.attributes[0].offset = MemoryLayout<VRMPositionVertex>.offset(of: \.position)!
        descriptor.attributes[0].bufferIndex = posIdx
        descriptor.layouts[posIdx].stride = MemoryLayout<VRMPositionVertex>.stride

        guard skinned else { return }
        let attrIdx = ResourceIndices.attributeBuffer
        descriptor.attributes[4].format = .ushort4
        descriptor.attributes[4].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.jointsPacked)!
        descriptor.attributes[4].bufferIndex = attrIdx
        descriptor.attributes[5].format = .ushort4Normalized
        descriptor.attributes[5].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.weightsPacked)!
        descriptor.attributes[5].bufferIndex = attrIdx
        descriptor.layouts[attrIdx].stride = MemoryLayout<VRMAttributeVertex>.stride
    }
}
