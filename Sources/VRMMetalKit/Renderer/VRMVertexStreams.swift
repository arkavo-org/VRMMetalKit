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

/// Three tightly packed 32-bit floats (12 bytes, 4-byte aligned), matching MSL `packed_float3`.
public struct VRMPackedFloat3: Sendable, Equatable {
    public var x: Float
    public var y: Float
    public var z: Float

    public init(_ v: SIMD3<Float>) {
        x = v.x
        y = v.y
        z = v.z
    }

    public var simd: SIMD3<Float> { SIMD3<Float>(x, y, z) }
}

/// Non-position vertex attributes for the main, outline, and skinned depth passes.
///
/// 64-byte lossless layout (1.x used 80 bytes). Every value is stored at the precision the
/// glTF accessor can carry: float weights, color, UV, and normal, and 16-bit joint indices
/// (glTF `JOINTS_0` is `UNSIGNED_BYTE` or `UNSIGNED_SHORT`). Matches `AttributeVertexGPU`
/// in `SkinnedShader.metal`.
///
/// | Offset | Field          | Metal format |
/// |-------:|----------------|--------------|
/// | 0      | `weights`      | `.float4`    |
/// | 16     | `color`        | `.float4`    |
/// | 32     | `texCoord`     | `.float2`    |
/// | 40     | `jointIndices` | `.ushort4`   |
/// | 48     | `packedNormal` | `.float3`    |
public struct VRMAttributeVertex: Sendable {
    public var weights: SIMD4<Float>
    public var color: SIMD4<Float>
    public var texCoord: SIMD2<Float>
    public var jointIndices: SIMD4<UInt16>
    public var packedNormal: VRMPackedFloat3

    public var normal: SIMD3<Float> {
        get { packedNormal.simd }
        set { packedNormal = VRMPackedFloat3(newValue) }
    }

    /// Joint indices widened to 32 bits. Values above `UInt16.max` clamp; glTF cannot author them.
    public var joints: SIMD4<UInt32> {
        get { SIMD4<UInt32>(truncatingIfNeeded: jointIndices) }
        set { jointIndices = SIMD4<UInt16>(clamping: newValue) }
    }

    public init(
        normal: SIMD3<Float> = [0, 1, 0],
        texCoord: SIMD2<Float> = [0, 0],
        color: SIMD4<Float> = [1, 1, 1, 1],
        joints: SIMD4<UInt32> = [0, 0, 0, 0],
        weights: SIMD4<Float> = [1, 0, 0, 0]
    ) {
        self.weights = weights
        self.color = color
        self.texCoord = texCoord
        self.jointIndices = SIMD4<UInt16>(clamping: joints)
        self.packedNormal = VRMPackedFloat3(normal)
    }
}

/// Split / join and per-pass Metal vertex descriptors for the position and attribute streams.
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

    /// Main / outline / skinned color pass: positions in buffer 0, attributes in
    /// ``ResourceIndices/attributeBuffer``.
    public static func applyMainPass(to descriptor: MTLVertexDescriptor, skinned: Bool) {
        let posIdx = ResourceIndices.vertexBuffer
        let attrIdx = ResourceIndices.attributeBuffer

        descriptor.attributes[0].format = .float3
        descriptor.attributes[0].offset = MemoryLayout<VRMPositionVertex>.offset(of: \.position)!
        descriptor.attributes[0].bufferIndex = posIdx

        descriptor.attributes[1].format = .float3
        descriptor.attributes[1].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.packedNormal)!
        descriptor.attributes[1].bufferIndex = attrIdx

        descriptor.attributes[2].format = .float2
        descriptor.attributes[2].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.texCoord)!
        descriptor.attributes[2].bufferIndex = attrIdx

        descriptor.attributes[3].format = .float4
        descriptor.attributes[3].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.color)!
        descriptor.attributes[3].bufferIndex = attrIdx

        if skinned {
            applySkinningAttributes(to: descriptor, bufferIndex: attrIdx)
        }

        descriptor.layouts[posIdx].stride = MemoryLayout<VRMPositionVertex>.stride
        descriptor.layouts[attrIdx].stride = MemoryLayout<VRMAttributeVertex>.stride
    }

    /// Depth prepass: positions always; joints/weights only when skinned.
    public static func applyDepth(to descriptor: MTLVertexDescriptor, skinned: Bool) {
        let posIdx = ResourceIndices.vertexBuffer
        descriptor.attributes[0].format = .float3
        descriptor.attributes[0].offset = MemoryLayout<VRMPositionVertex>.offset(of: \.position)!
        descriptor.attributes[0].bufferIndex = posIdx
        descriptor.layouts[posIdx].stride = MemoryLayout<VRMPositionVertex>.stride

        guard skinned else { return }
        let attrIdx = ResourceIndices.attributeBuffer
        applySkinningAttributes(to: descriptor, bufferIndex: attrIdx)
        descriptor.layouts[attrIdx].stride = MemoryLayout<VRMAttributeVertex>.stride
    }

    private static func applySkinningAttributes(to descriptor: MTLVertexDescriptor, bufferIndex: Int) {
        descriptor.attributes[4].format = .ushort4
        descriptor.attributes[4].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.jointIndices)!
        descriptor.attributes[4].bufferIndex = bufferIndex
        descriptor.attributes[5].format = .float4
        descriptor.attributes[5].offset = MemoryLayout<VRMAttributeVertex>.offset(of: \.weights)!
        descriptor.attributes[5].bufferIndex = bufferIndex
    }
}
