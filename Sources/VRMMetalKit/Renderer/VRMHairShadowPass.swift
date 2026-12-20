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

/// Head-local orthographic depth shadow map pass casting soft PCF shadows from hair
/// (both card meshes and Ultra GPU strands) onto the avatar's face, neck, and inner hair layers.
internal final class VRMHairShadowPass {
    private let device: MTLDevice
    private(set) var shadowTexture: MTLTexture?
    private(set) var fallbackShadowTexture: MTLTexture?
    private(set) var shadowResolution: Int = 0
    private(set) var lastShadowViewProjection: float4x4 = matrix_identity_float4x4
    private(set) var lastShadowActive: Bool = false

    private var rigidOpaquePipeline: MTLRenderPipelineState?
    private var rigidAlphaPipeline: MTLRenderPipelineState?
    private var skinnedOpaquePipeline: MTLRenderPipelineState?
    private var skinnedAlphaPipeline: MTLRenderPipelineState?
    private var depthStencilState: MTLDepthStencilState?
    private var samplerState: MTLSamplerState?

    init(device: MTLDevice, library: MTLLibrary?) {
        self.device = device
        buildDepthState()
        buildSamplerState()
        buildFallbackShadowTexture()
        if let library {
            buildPipelines(library: library)
        }
    }

    var effectiveShadowTexture: MTLTexture? {
        lastShadowActive ? (shadowTexture ?? fallbackShadowTexture) : fallbackShadowTexture
    }

    var activeShadowTexelSize: Float {
        guard lastShadowActive, shadowResolution > 0 else { return 0 }
        return 1.0 / Float(shadowResolution)
    }

    func resetFrame() {
        lastShadowActive = false
        lastShadowViewProjection = matrix_identity_float4x4
    }

    private func buildDepthState() {
        let desc = MTLDepthStencilDescriptor()
        desc.depthCompareFunction = .lessEqual
        desc.isDepthWriteEnabled = true
        depthStencilState = device.makeDepthStencilState(descriptor: desc)
    }

    private func buildSamplerState() {
        let desc = MTLSamplerDescriptor()
        desc.minFilter = .linear
        desc.magFilter = .linear
        desc.sAddressMode = .repeat
        desc.tAddressMode = .repeat
        samplerState = device.makeSamplerState(descriptor: desc)
    }

    private func buildFallbackShadowTexture() {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth16Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        desc.usage = [.shaderRead, .renderTarget]
        desc.storageMode = .private
        fallbackShadowTexture = device.makeTexture(descriptor: desc)
    }

    private func ensureShadowTexture(resolution: Int) -> MTLTexture? {
        let clamped = max(128, min(resolution, 1024))
        if let existing = shadowTexture, shadowResolution == clamped {
            return existing
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth16Unorm,
            width: clamped,
            height: clamped,
            mipmapped: false
        )
        desc.usage = [.renderTarget, .shaderRead]
        desc.storageMode = .private
        guard let tex = device.makeTexture(descriptor: desc) else { return nil }
        tex.label = "VRMHairShadowMap_\(clamped)"
        shadowTexture = tex
        shadowResolution = clamped
        return tex
    }

    private func buildPipelines(library: MTLLibrary) {
        let alphaFrag = library.makeFunction(name: "hair_shadow_alpha_fragment")

        if let rigidVert = library.makeFunction(name: "hair_shadow_vertex") {
            let vd = MTLVertexDescriptor()
            VRMVertexStreams.applyMainPass(to: vd, skinned: false)

            let opaque = MTLRenderPipelineDescriptor()
            opaque.label = "VRMHairShadow_rigid_opaque"
            opaque.vertexFunction = rigidVert
            opaque.fragmentFunction = nil
            opaque.vertexDescriptor = vd
            opaque.depthAttachmentPixelFormat = .depth16Unorm
            rigidOpaquePipeline = try? device.makeRenderPipelineState(descriptor: opaque)

            if let alphaFrag {
                let masked = opaque.copy() as! MTLRenderPipelineDescriptor
                masked.label = "VRMHairShadow_rigid_alpha"
                masked.fragmentFunction = alphaFrag
                rigidAlphaPipeline = try? device.makeRenderPipelineState(descriptor: masked)
            }
        }

        if let skinnedVert = library.makeFunction(name: "skinned_hair_shadow_vertex") {
            let vd = MTLVertexDescriptor()
            VRMVertexStreams.applyMainPass(to: vd, skinned: true)

            let opaque = MTLRenderPipelineDescriptor()
            opaque.label = "VRMHairShadow_skinned_opaque"
            opaque.vertexFunction = skinnedVert
            opaque.fragmentFunction = nil
            opaque.vertexDescriptor = vd
            opaque.depthAttachmentPixelFormat = .depth16Unorm
            skinnedOpaquePipeline = try? device.makeRenderPipelineState(descriptor: opaque)

            if let alphaFrag {
                let masked = opaque.copy() as! MTLRenderPipelineDescriptor
                masked.label = "VRMHairShadow_skinned_alpha"
                masked.fragmentFunction = alphaFrag
                skinnedAlphaPipeline = try? device.makeRenderPipelineState(descriptor: masked)
            }
        }
    }

    /// Computes a tightly fitted orthographic view-projection matrix centered on the avatar's head
    /// looking along `keyLightDirection` (direction light rays travel, matching `Uniforms.lightDirection`).
    static func computeHeadShadowViewProjection(
        model: VRMModel,
        keyLightDirection: SIMD3<Float>
    ) -> float4x4 {
        model.withLock {
            computeHeadShadowViewProjectionLocked(model: model, keyLightDirection: keyLightDirection)
        }
    }

    static func computeHeadShadowViewProjectionLocked(
        model: VRMModel,
        keyLightDirection: SIMD3<Float>
    ) -> float4x4 {
        let headCenter: SIMD3<Float>
        if let headIdx = model.humanoid?.getBoneNode(.head),
           let headNode = model.nodes[safe: headIdx] {
            let p = headNode.worldMatrix.columns.3
            headCenter = SIMD3<Float>(p.x, p.y + 0.04, p.z)
        } else {
            let bounds = model.modelLocalBoundsLocked()
            let mid = (bounds.min + bounds.max) * 0.5
            headCenter = SIMD3<Float>(mid.x, bounds.max.y - 0.16, mid.z)
        }

        let dirLen = simd_length(keyLightDirection)
        let lightDir = dirLen > 1e-4 ? (keyLightDirection / dirLen) : SIMD3<Float>(0, -0.7, -0.7)
        let eye = headCenter - lightDir * 1.2
        let upHint = abs(lightDir.y) > 0.92 ? SIMD3<Float>(0, 0, 1) : SIMD3<Float>(0, 1, 0)

        let zAxis = simd_normalize(eye - headCenter) // +Z away from target (right-handed)
        let xAxis = simd_normalize(simd_cross(upHint, zAxis))
        let yAxis = simd_cross(zAxis, xAxis)

        let view = float4x4(
            SIMD4<Float>(xAxis.x, yAxis.x, zAxis.x, 0),
            SIMD4<Float>(xAxis.y, yAxis.y, zAxis.y, 0),
            SIMD4<Float>(xAxis.z, yAxis.z, zAxis.z, 0),
            SIMD4<Float>(-simd_dot(xAxis, eye), -simd_dot(yAxis, eye), -simd_dot(zAxis, eye), 1)
        )

        // Tight 0.45 m half-extent covers the cranium, bangs, long hair, neck, and shoulders.
        let halfExtent: Float = 0.45
        let nearZ: Float = 0.1
        let farZ: Float = 2.6
        let invDepth = 1.0 / (farZ - nearZ)
        let proj = float4x4(
            SIMD4<Float>(1.0 / halfExtent, 0, 0, 0),
            SIMD4<Float>(0, 1.0 / halfExtent, 0, 0),
            SIMD4<Float>(0, 0, -invDepth, 0),
            SIMD4<Float>(0, 0, -nearZ * invDepth, 1)
        )
        return simd_mul(proj, view)
    }

    /// Encodes the head-local hair shadow pass into `commandBuffer`. Caller holds `model`'s lock.
    func encodeLocked(
        commandBuffer: MTLCommandBuffer,
        model: VRMModel,
        profile: VRMHairQualityProfile,
        keyLightDirection: SIMD3<Float>,
        useDQS: Bool,
        cameraMode: UInt32,
        skinningSystem: VRMSkinningSystem?,
        morphedBuffers: [VRMRenderer.MorphKey: MTLBuffer],
        preSkinnedBuffers: [VRMRenderer.PreSkinStreamKey: MTLBuffer],
        dummyMorphedBuffer: MTLBuffer?,
        dummyHiddenFlagsBuffer: MTLBuffer?,
        defaultFallbackTexture: MTLTexture?,
        strandSystem: VRMHairStrandSystem?,
        renderStrandShadows: ((MTLRenderCommandEncoder, float4x4) -> Bool)? = nil
    ) {
        guard profile.enableHairShadow,
              let depthStencilState,
              let target = ensureShadowTexture(resolution: profile.hairShadowResolution) else {
            resetFrame()
            return
        }

        let shadowVP = Self.computeHeadShadowViewProjectionLocked(model: model, keyLightDirection: keyLightDirection)
        lastShadowViewProjection = shadowVP

        let rpd = MTLRenderPassDescriptor()
        rpd.depthAttachment.texture = target
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .store
        rpd.depthAttachment.clearDepth = 1.0

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else {
            resetFrame()
            return
        }
        encoder.label = "VRMHairShadowPass"
        encoder.setDepthStencilState(depthStencilState)
        encoder.setCullMode(.none)
        encoder.setDepthBias(1.5, slopeScale: 2.0, clamp: 0.02)

        var zeroFlag: UInt32 = 0
        var oneFlag: UInt32 = 1
        var twoFlag: UInt32 = 2
        var drewAny = false

        let contents = model.allSceneContentsLocked()
        for content in contents {
            if (content as? VRMAttachmentInstance)?.isHidden == true { continue }
            let isHairAttachment = (content as? VRMAttachmentInstance) != nil
            for node in content.nodes {
                if node.isEffectivelyHidden { continue }
                guard let meshIdx = node.mesh, let mesh = content.meshes[safe: meshIdx] else { continue }
                let skin: VRMSkin? = node.skin.flatMap { content.skins[safe: $0] }

                for (primIdx, primitive) in mesh.primitives.enumerated() {
                    guard !primitive.isHidden,
                          let posBuf = primitive.vertexBuffer,
                          let attrBuf = primitive.attributeBuffer,
                          let idxBuf = primitive.indexBuffer else { continue }
                    let material = primitive.materialIndex.flatMap { content.materials[safe: $0] }
                    let isHair = profile.matchesHairMaterial(material?.name)
                        || (isHairAttachment && VRMHairCosmeticOptions.defaultMatchesHostHairMaterial(material?.name))
                    guard isHair else { continue }

                    let isSkinned = (skin != nil && primitive.hasJoints && primitive.hasWeights)
                    let alphaMode = material?.alphaMode ?? .opaque
                    let needsAlphaTest = (alphaMode == .mask || alphaMode == .blend)
                    let pso: MTLRenderPipelineState?
                    if isSkinned {
                        pso = needsAlphaTest ? skinnedAlphaPipeline : skinnedOpaquePipeline
                    } else {
                        pso = needsAlphaTest ? rigidAlphaPipeline : rigidOpaquePipeline
                    }
                    guard let pipeline = pso else { continue }

                    var shadowUniforms = HairShadowPassUniforms(
                        shadowViewProjection: shadowVP,
                        modelMatrix: isSkinned ? matrix_identity_float4x4 : node.worldMatrix,
                        alphaCutoff: max(material?.alphaCutoff ?? 0.5, 0.30),
                        useDualQuaternionSkinning: useDQS ? 1 : 0,
                        cameraMode: cameraMode,
                        hasBaseColorTexture: material?.baseColorTexture?.mtlTexture != nil ? 1 : 0
                    )

                    encoder.setRenderPipelineState(pipeline)
                    encoder.setVertexBuffer(posBuf, offset: 0, index: ResourceIndices.vertexBuffer)
                    encoder.setVertexBuffer(attrBuf, offset: 0, index: ResourceIndices.attributeBuffer)
                    encoder.setVertexBytes(&shadowUniforms, length: MemoryLayout<HairShadowPassUniforms>.stride, index: 1)

                    let morphKey = ObjectIdentifier(primitive)
                    if isSkinned {
                        guard let skin,
                              let jointBuf = skinningSystem?.getJointMatricesBuffer() else { continue }
                        let jointOffset = skinningSystem?.getBufferOffset(for: skin) ?? skin.bufferByteOffset
                        encoder.setVertexBuffer(jointBuf, offset: jointOffset, index: ResourceIndices.jointMatricesBuffer)
                        if primitive.firstPersonHiddenFlagsBuffer == nil && primitive.vertexCount > 0 {
                            let length = primitive.vertexCount * MemoryLayout<UInt8>.stride
                            if let buffer = device.makeBuffer(length: length, options: .storageModeShared) {
                                memset(buffer.contents(), 0, length)
                                primitive.firstPersonHiddenFlagsBuffer = buffer
                            }
                        }
                        if let hiddenBuf = primitive.firstPersonHiddenFlagsBuffer ?? dummyHiddenFlagsBuffer {
                            encoder.setVertexBuffer(hiddenBuf, offset: 0, index: ResourceIndices.firstPersonHiddenFlagsBuffer)
                        }
                        let preKey = VRMRenderer.PreSkinStreamKey(
                            streamID: primitive.morphStreamID,
                            skinID: ObjectIdentifier(skin)
                        )
                        if let preBuf = preSkinnedBuffers[preKey] {
                            encoder.setVertexBuffer(preBuf, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                            encoder.setVertexBytes(&twoFlag, length: MemoryLayout<UInt32>.stride, index: ResourceIndices.hasMorphedPositionsFlag)
                        } else if let mBuf = morphedBuffers[morphKey] {
                            encoder.setVertexBuffer(mBuf, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                            encoder.setVertexBytes(&oneFlag, length: MemoryLayout<UInt32>.stride, index: ResourceIndices.hasMorphedPositionsFlag)
                        } else if let dummy = dummyMorphedBuffer {
                            encoder.setVertexBuffer(dummy, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                            encoder.setVertexBytes(&zeroFlag, length: MemoryLayout<UInt32>.stride, index: ResourceIndices.hasMorphedPositionsFlag)
                        }
                    } else {
                        if let mBuf = morphedBuffers[morphKey] {
                            encoder.setVertexBuffer(mBuf, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                            encoder.setVertexBytes(&oneFlag, length: MemoryLayout<UInt32>.stride, index: ResourceIndices.hasMorphedPositionsFlag)
                        } else if let dummy = dummyMorphedBuffer {
                            encoder.setVertexBuffer(dummy, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                            encoder.setVertexBytes(&zeroFlag, length: MemoryLayout<UInt32>.stride, index: ResourceIndices.hasMorphedPositionsFlag)
                        }
                    }

                    if needsAlphaTest {
                        encoder.setFragmentBytes(&shadowUniforms, length: MemoryLayout<HairShadowPassUniforms>.stride, index: 1)
                        let baseTex = material?.baseColorTexture?.mtlTexture ?? defaultFallbackTexture
                        if let baseTex {
                            encoder.setFragmentTexture(baseTex, index: 0)
                        }
                        if let sampler = material?.baseColorTexture?.sampler ?? samplerState {
                            encoder.setFragmentSamplerState(sampler, index: 0)
                        }
                    }

                    encoder.drawIndexedPrimitives(
                        type: primitive.primitiveType,
                        indexCount: primitive.indexCount,
                        indexType: primitive.indexType,
                        indexBuffer: idxBuf,
                        indexBufferOffset: primitive.indexBufferOffset
                    )
                    drewAny = true
                    _ = primIdx
                }
            }
        }

        if let renderStrandShadows, strandSystem != nil {
            if renderStrandShadows(encoder, shadowVP) {
                drewAny = true
            }
        }

        encoder.endEncoding()
        lastShadowActive = drewAny
    }
}
