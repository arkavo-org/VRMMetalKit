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

/// Identifies exactly what a draw put on screen: which model object, in which state,
/// through which camera.
public struct VRMDrawnFrame: Sendable, Equatable {
    /// The model instance drawn. Two previews of one asset have different values.
    public let model: ObjectIdentifier
    /// The model's revision counters while its lock was held for encoding.
    public let revision: VRMModelRevision
    /// The renderer's frame number.
    public let frameIndex: UInt64
    /// World-to-view transform, metres.
    public let viewMatrix: float4x4
    /// View-to-clip transform.
    public let projectionMatrix: float4x4

    /// World-to-clip transform.
    public var viewProjection: float4x4 { projectionMatrix * viewMatrix }
}

/// Bindings live on the beauty encoder at one draw.
struct EncoderBindings {
    var depthStencilState: MTLDepthStencilState?
    var cullMode: MTLCullMode
    var depthBias: SIMD3<Float>
    var vertexBuffers: [(index: Int, buffer: MTLBuffer, offset: Int)]
    var vertexTextures: (MTLTexture?, MTLTexture?)
    var vertexSampler: MTLSamplerState?
    var materialBuffer: (buffer: MTLBuffer, offset: Int)?
    var baseColorTexture: MTLTexture?
    var uvAnimationMaskTexture: MTLTexture?
    var fragmentSampler: MTLSamplerState?
}

/// Records the surface and outline draws of one frame, in submission order across every
/// avatar in it, so editor passes can replay them with their own fragment functions.
///
/// Replaying the recorded bindings, rather than selecting state a second time, is what keeps
/// picking and selection outlines identical to the displayed image: same deformation, depth
/// state, cull mode, bias, visibility and order.
///
/// The records reference the frame's ring buffers, so a replay must be encoded into the same
/// command buffer as the frame it describes.
final class VRMDrawRecorder {
    enum Pass {
        case surface
        case mergedOutline
        case dedicatedOutline

        var isOutline: Bool { self != .surface }
    }

    /// The buffers a primitive was drawn from. Edits replace buffers instead of writing into
    /// them, so these keep describing the drawn frame after later edits.
    struct Geometry {
        let attributes: MTLBuffer?
        let indices: MTLBuffer?
        let indexCount: Int
        let indexType: MTLIndexType
        let indexOffset: Int
        let vertexCount: Int
        let type: MTLPrimitiveType
        let hasTexCoords: Bool

        init(_ primitive: VRMPrimitive) {
            attributes = primitive.attributeBuffer
            indices = primitive.indexBuffer
            indexCount = primitive.indexCount
            indexType = primitive.indexType
            indexOffset = primitive.indexBufferOffset
            vertexCount = primitive.vertexCount
            type = primitive.primitiveType
            hasTexCoords = primitive.hasTexCoords
        }

        /// Vertex indices of `triangle`, or `nil` when the primitive has no such triangle.
        func vertices(ofTriangle triangle: Int) -> SIMD3<UInt32>? {
            let first: Int
            switch type {
            case .triangle: first = triangle * 3
            case .triangleStrip: first = triangle
            default: return nil
            }
            guard triangle >= 0 else { return nil }
            guard let indices else {
                return first + 2 < vertexCount
                    ? SIMD3(UInt32(first), UInt32(first + 1), UInt32(first + 2)) : nil
            }
            guard first + 2 < indexCount else { return nil }
            let base = indices.contents().advanced(by: indexOffset)
            func index(_ position: Int) -> UInt32 {
                indexType == .uint16
                    ? UInt32(base.load(fromByteOffset: position * 2, as: UInt16.self))
                    : base.load(fromByteOffset: position * 4, as: UInt32.self)
            }
            let result = SIMD3(index(first), index(first + 1), index(first + 2))
            return result.max() < UInt32(vertexCount) ? result : nil
        }
    }

    struct Draw {
        unowned let renderer: VRMRenderer
        let node: VRMNode
        let mesh: VRMMesh
        let meshIndex: Int
        let primitiveIndex: Int
        let geometry: Geometry
        let materialIndex: Int?
        let materialName: String
        let attachment: VRMAttachmentInstance?
        let skin: VRMSkin?
        let isSkinned: Bool
        let alphaMode: VRMAlphaMode
        let pass: Pass
        let morphFlag: UInt32
        let rigidUniforms: Uniforms?
        let bindings: EncoderBindings
    }

    private(set) var draws: [Draw] = []

    func append(_ draw: Draw) { draws.append(draw) }
}

/// Mirrors `EditorDrawConstants` in EditorShaders.metal.
struct EditorDrawConstants {
    var drawID: UInt32 = 0
    var alphaMode: UInt32 = 0
    var isOutline: UInt32 = 0
    var frontmostPolicy: UInt32 = 0
    var minimumAlpha: Float = 0
    var padding: (Float, Float, Float) = (0, 0, 0)
}

/// Pipelines that run one editor fragment function behind each beauty vertex function.
struct VRMReplayPipelines {
    private let surface: MTLRenderPipelineState
    private let skinnedSurface: MTLRenderPipelineState
    private let outline: MTLRenderPipelineState
    private let skinnedOutline: MTLRenderPipelineState

    init(
        device: MTLDevice,
        fragment: String,
        colorFormats: [MTLPixelFormat],
        depthFormat: MTLPixelFormat
    ) throws {
        let library = try VRMPipelineCache.shared.getLibrary(device: device)
        let constants = MToonFunctionConstantKey.fallback.makeFunctionConstantValues()
        func pipeline(vertex: String, skinned: Bool) throws -> MTLRenderPipelineState {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = "\(fragment) + \(vertex)"
            descriptor.vertexFunction = try library.makeFunction(name: vertex, constantValues: constants)
            descriptor.fragmentFunction = try library.makeFunction(name: fragment, constantValues: constants)
            let vertexDescriptor = MTLVertexDescriptor()
            VRMVertexStreams.applyMainPass(to: vertexDescriptor, skinned: skinned)
            descriptor.vertexDescriptor = vertexDescriptor
            for (index, format) in colorFormats.enumerated() {
                descriptor.colorAttachments[index].pixelFormat = format
            }
            descriptor.depthAttachmentPixelFormat = depthFormat
            return try VRMPipelineCache.shared.getPipelineState(
                device: device, descriptor: descriptor,
                key: "editor|\(fragment)|\(vertex)|\(colorFormats.map(\.rawValue))|\(depthFormat.rawValue)")
        }
        surface = try pipeline(vertex: "mtoon_vertex", skinned: false)
        skinnedSurface = try pipeline(vertex: "skinned_mtoon_vertex", skinned: true)
        outline = try pipeline(vertex: "mtoon_outline_vertex", skinned: false)
        skinnedOutline = try pipeline(vertex: "skinned_mtoon_outline_vertex", skinned: true)
    }

    private func state(for draw: VRMDrawRecorder.Draw) -> MTLRenderPipelineState {
        switch (draw.pass, draw.isSkinned) {
        case (.dedicatedOutline, true): skinnedOutline
        case (.dedicatedOutline, false): outline
        case (_, true): skinnedSurface
        case (_, false): surface
        }
    }

    /// Issues `draw` again. `depthState` overrides the recorded depth state.
    func encode(
        _ draw: VRMDrawRecorder.Draw,
        constants: EditorDrawConstants,
        depthState: MTLDepthStencilState? = nil,
        into encoder: MTLRenderCommandEncoder
    ) {
        guard let material = draw.bindings.materialBuffer else { return }
        encoder.setRenderPipelineState(state(for: draw))
        encoder.setDepthStencilState(depthState ?? draw.bindings.depthStencilState)
        encoder.setCullMode(draw.bindings.cullMode)
        encoder.setFrontFacing(.counterClockwise)
        let bias = draw.bindings.depthBias
        encoder.setDepthBias(bias.x, slopeScale: bias.y, clamp: bias.z)

        for bound in draw.bindings.vertexBuffers {
            encoder.setVertexBuffer(bound.buffer, offset: bound.offset, index: bound.index)
        }
        if var uniforms = draw.rigidUniforms {
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: ResourceIndices.uniformsBuffer)
        }
        var morphFlag = draw.morphFlag
        encoder.setVertexBytes(&morphFlag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
        encoder.setVertexTexture(draw.bindings.vertexTextures.0, index: 0)
        encoder.setVertexTexture(draw.bindings.vertexTextures.1, index: 1)
        encoder.setVertexSamplerState(draw.bindings.vertexSampler, index: 0)

        encoder.setFragmentBuffer(material.buffer, offset: material.offset, index: 8)
        var constants = constants
        constants.alphaMode = draw.alphaMode.uniformRawValue
        constants.isOutline = draw.pass.isOutline ? 1 : 0
        encoder.setFragmentBytes(&constants, length: MemoryLayout<EditorDrawConstants>.stride, index: 9)
        let fallback = draw.bindings.vertexTextures.0
        encoder.setFragmentTexture(draw.bindings.baseColorTexture ?? fallback, index: 0)
        encoder.setFragmentTexture(draw.bindings.uvAnimationMaskTexture ?? fallback, index: 7)
        encoder.setFragmentSamplerState(draw.bindings.fragmentSampler ?? draw.bindings.vertexSampler, index: 0)

        guard let indices = draw.geometry.indices else {
            encoder.drawPrimitives(type: draw.geometry.type, vertexStart: 0, vertexCount: draw.geometry.vertexCount)
            return
        }
        encoder.drawIndexedPrimitives(
            type: draw.geometry.type,
            indexCount: draw.geometry.indexCount,
            indexType: draw.geometry.indexType,
            indexBuffer: indices,
            indexBufferOffset: draw.geometry.indexOffset,
            instanceCount: 1,
            baseVertex: 0,
            baseInstance: draw.pass == .mergedOutline ? Int(MToonOutlineDraw.hullInstanceID) : 0)
    }
}
