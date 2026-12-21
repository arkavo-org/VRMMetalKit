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

/// Swift layout mirror of `HairGuideControlPoint` in `HairStrandShader.metal` (48 bytes).
internal struct HairGuideControlPointGPU: Sendable {
    var posAndRadius: SIMD4<Float>
    var joints: SIMD4<UInt32>
    var weights: SIMD4<Float>
}

/// Swift layout mirror of `HairGuideDescriptor` in `HairStrandShader.metal` (48 bytes).
internal struct HairGuideDescriptorGPU: Sendable {
    var firstPoint: UInt32
    var pointCount: UInt32
    var strandsInClump: UInt32
    var seed: UInt32
    var clumpParams: SIMD4<Float>
    var colorAndWidth: SIMD4<Float>
}

/// Swift layout mirror of `HairSkinnedGuidePoint` in `HairStrandShader.metal` (32 bytes).
internal struct HairSkinnedGuidePointGPU: Sendable {
    var worldPosAndRadius: SIMD4<Float>
    var tangentAndT: SIMD4<Float>
}

/// Swift layout mirror of `HairStrandFrameUniforms` in `HairStrandShader.metal` (608 bytes).
internal struct HairStrandFrameUniformsGPU: Sendable {
    var viewMatrix: float4x4 = matrix_identity_float4x4
    var projectionMatrix: float4x4 = matrix_identity_float4x4
    var viewProjectionMatrix: float4x4 = matrix_identity_float4x4
    var shadowViewProjection: float4x4 = matrix_identity_float4x4
    var modelMatrix: float4x4 = matrix_identity_float4x4
    var cameraPosAndDensity: SIMD4<Float> = SIMD4<Float>(0, 0, 2, 1)
    var viewportAndSegments: SIMD4<Float> = SIMD4<Float>(1024, 1024, 12, 1.35)
    var light0DirAndInt: SIMD4<Float> = SIMD4<Float>(0, -0.7, -0.7, 1)
    var light0ColorAndNorm: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 1)
    var light1DirAndInt: SIMD4<Float> = .zero
    var light1ColorAndPad: SIMD4<Float> = .zero
    var light2DirAndInt: SIMD4<Float> = .zero
    var light2ColorAndPad: SIMD4<Float> = .zero
    var ambientAndGI: SIMD4<Float> = SIMD4<Float>(0.15, 0.15, 0.15, 0.9)
    var groundAmbientAndTexel: SIMD4<Float> = SIMD4<Float>(0.15, 0.15, 0.15, 0)
    var rootColorAndExtent: SIMD4<Float> = SIMD4<Float>(0.08, 0.05, 0.04, 0.28)
    var midColorAndPrimaryStr: SIMD4<Float> = SIMD4<Float>(0.24, 0.14, 0.09, 0.78)
    var tipColorAndStart: SIMD4<Float> = SIMD4<Float>(0.38, 0.23, 0.14, 0.65)
    var shadingParams0: SIMD4<Float> = SIMD4<Float>(36, -0.09, 0.52, 12)
    var shadingParams1: SIMD4<Float> = SIMD4<Float>(0.19, 0.48, 0.30, 0.32)
    var highlightTintAndJitter: SIMD4<Float> = SIMD4<Float>(1, 0.98, 0.95, 0.36)
    var skinMeta: SIMD4<Float> = .zero
    var headCenterAndPad: SIMD4<Float> = .zero
}

/// Ultra-tier Metal 4 `object` + `mesh` shader GPU Strand Hair renderer and guide skinner.
internal final class VRMHairStrandSystem {
    private struct UploadedStrandBuffers {
        let guideCount: Int
        let pointCount: Int
        let guideBuffer: MTLBuffer
        let sourcePointBuffer: MTLBuffer
        let skinnedPointBuffers: [MTLBuffer]
        let jointBuffers: [MTLBuffer]
        let jointCount: Int

        func slotIndex(for frameSlot: Int) -> Int {
            let count = skinnedPointBuffers.count
            guard count > 0 else { return 0 }
            return ((frameSlot % count) + count) % count
        }
    }

    private let device: MTLDevice
    private let colorPixelFormat: MTLPixelFormat
    private let sampleCount: Int
    private let useAlphaToCoverage: Bool
    private let allowMeshShaders: Bool

    private var skinComputePipeline: MTLComputePipelineState?
    private var strandMeshPipeline: MTLRenderPipelineState?
    private var strandShadowMeshPipeline: MTLRenderPipelineState?
    private var depthStencilState: MTLDepthStencilState?
    private var reverseZDepthStencilState: MTLDepthStencilState?
    private var shadowDepthStencilState: MTLDepthStencilState?

    private var uploadedByHandle: [VRMHairStrandHandle: UploadedStrandBuffers] = [:]
    private var frameUniformsByHandle: [VRMHairStrandHandle: HairStrandFrameUniformsGPU] = [:]
    private var skinnedHandlesThisFrame: Set<VRMHairStrandHandle> = []

    /// True when the active GPU supports Metal 3/4 object + mesh shader pipelines.
    var isMeshShaderSupported: Bool {
        strandMeshPipeline != nil && skinComputePipeline != nil
    }

    var uploadedInstanceCount: Int {
        uploadedByHandle.count
    }

    init(
        device: MTLDevice,
        library: MTLLibrary?,
        colorPixelFormat: MTLPixelFormat,
        sampleCount: Int,
        useAlphaToCoverage: Bool,
        allowMeshShaders: Bool = true
    ) {
        self.device = device
        self.colorPixelFormat = colorPixelFormat
        self.sampleCount = sampleCount
        self.useAlphaToCoverage = useAlphaToCoverage
        self.allowMeshShaders = allowMeshShaders
        buildDepthStates()
        if let library {
            buildPipelines(library: library)
        }
    }

    private func buildDepthStates() {
        let mainDesc = MTLDepthStencilDescriptor()
        mainDesc.depthCompareFunction = .lessEqual
        mainDesc.isDepthWriteEnabled = true
        depthStencilState = device.makeDepthStencilState(descriptor: mainDesc)

        let reverseZDesc = MTLDepthStencilDescriptor()
        reverseZDesc.depthCompareFunction = .greaterEqual
        reverseZDesc.isDepthWriteEnabled = true
        reverseZDepthStencilState = device.makeDepthStencilState(descriptor: reverseZDesc)

        let shadowDesc = MTLDepthStencilDescriptor()
        shadowDesc.depthCompareFunction = .lessEqual
        shadowDesc.isDepthWriteEnabled = true
        shadowDepthStencilState = device.makeDepthStencilState(descriptor: shadowDesc)
    }

    static func supportsMeshShaderStrands(
        deviceName: String,
        supportsMetal3: Bool,
        isSimulator: Bool
    ) -> Bool {
        if isSimulator || deviceName.localizedCaseInsensitiveContains("paravirtual") {
            return false
        }
        return supportsMetal3
    }

    static func supportsMeshShaderStrands(device: MTLDevice) -> Bool {
        #if targetEnvironment(simulator)
        return supportsMeshShaderStrands(
            deviceName: device.name,
            supportsMetal3: device.supportsFamily(.metal3),
            isSimulator: true
        )
        #else
        return supportsMeshShaderStrands(
            deviceName: device.name,
            supportsMetal3: device.supportsFamily(.metal3),
            isSimulator: false
        )
        #endif
    }

    private func buildPipelines(library: MTLLibrary) {
        if let skinFn = library.makeFunction(name: "hair_strand_skin_guides") {
            skinComputePipeline = try? device.makeComputePipelineState(function: skinFn)
        }

        guard allowMeshShaders, Self.supportsMeshShaderStrands(device: device) else {
            return
        }

        if let objFn = library.makeFunction(name: "hair_strand_object"),
           let meshFn = library.makeFunction(name: "hair_strand_mesh"),
           let fragFn = library.makeFunction(name: "hair_strand_fragment") {
            let desc = MTLMeshRenderPipelineDescriptor()
            desc.label = "VRMHairStrand_main"
            desc.objectFunction = objFn
            desc.meshFunction = meshFn
            desc.fragmentFunction = fragFn
            desc.payloadMemoryLength = MemoryLayout<SIMD4<UInt32>>.stride
            desc.maxTotalThreadsPerObjectThreadgroup = 1
            desc.maxTotalThreadsPerMeshThreadgroup = 64
            desc.colorAttachments[0].pixelFormat = colorPixelFormat
            desc.depthAttachmentPixelFormat = .depth32Float
            desc.rasterSampleCount = sampleCount
            if sampleCount > 1 && useAlphaToCoverage {
                desc.isAlphaToCoverageEnabled = true
                desc.colorAttachments[0].isBlendingEnabled = false
            } else {
                desc.colorAttachments[0].isBlendingEnabled = true
                desc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
                desc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
                desc.colorAttachments[0].rgbBlendOperation = .add
                desc.colorAttachments[0].sourceAlphaBlendFactor = .one
                desc.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
                desc.colorAttachments[0].alphaBlendOperation = .add
            }
            if let (state, _) = try? device.makeRenderPipelineState(descriptor: desc, options: []) {
                strandMeshPipeline = state
            }
        }

        if let sObjFn = library.makeFunction(name: "hair_strand_shadow_object"),
           let sMeshFn = library.makeFunction(name: "hair_strand_shadow_mesh") {
            let sDesc = MTLMeshRenderPipelineDescriptor()
            sDesc.label = "VRMHairStrand_shadow"
            sDesc.objectFunction = sObjFn
            sDesc.meshFunction = sMeshFn
            sDesc.fragmentFunction = nil
            sDesc.payloadMemoryLength = MemoryLayout<SIMD4<UInt32>>.stride
            sDesc.maxTotalThreadsPerObjectThreadgroup = 1
            sDesc.maxTotalThreadsPerMeshThreadgroup = 64
            sDesc.depthAttachmentPixelFormat = .depth16Unorm
            if let (state, _) = try? device.makeRenderPipelineState(descriptor: sDesc, options: []) {
                strandShadowMeshPipeline = state
            }
        }
    }

    private func ensureUploaded(instance: VRMHairStrandInstance) -> UploadedStrandBuffers? {
        if let existing = uploadedByHandle[instance.handle] {
            return existing
        }
        let guides = instance.asset.guides
        guard !guides.isEmpty else { return nil }

        var guideGPUs: [HairGuideDescriptorGPU] = []
        var pointGPUs: [HairGuideControlPointGPU] = []
        guideGPUs.reserveCapacity(guides.count)
        pointGPUs.reserveCapacity(instance.asset.totalControlPoints)

        for guide in guides {
            guard guide.controlPoints.count >= 2 else { continue }
            let first = UInt32(pointGPUs.count)
            for cp in guide.controlPoints {
                pointGPUs.append(HairGuideControlPointGPU(
                    posAndRadius: SIMD4<Float>(cp.position, cp.radius),
                    joints: cp.joints,
                    weights: cp.weights
                ))
            }
            guideGPUs.append(HairGuideDescriptorGPU(
                firstPoint: first,
                pointCount: UInt32(guide.controlPoints.count),
                strandsInClump: UInt32(max(1, min(guide.strandsInClump, 32))),
                seed: guide.seed,
                clumpParams: SIMD4<Float>(
                    guide.clumpRadiusM,
                    guide.curlAmplitudeM,
                    guide.curlFrequency,
                    guide.frizzAmplitudeM
                ),
                colorAndWidth: SIMD4<Float>(guide.colorTint, guide.widthMultiplier)
            ))
        }

        guard !guideGPUs.isEmpty, !pointGPUs.isEmpty else { return nil }
        let ringCount = max(1, VRMConstants.Rendering.maxBufferedFrames)
        let skinnedByteLength = pointGPUs.count * MemoryLayout<HairSkinnedGuidePointGPU>.stride
        let jointCount = max(1, instance.jointNodes.count)
        let jointByteLength = jointCount * MemoryLayout<float4x4>.stride

        guard let guideBuf = device.makeBuffer(
            bytes: guideGPUs,
            length: guideGPUs.count * MemoryLayout<HairGuideDescriptorGPU>.stride,
            options: .storageModeShared
        ),
        let srcBuf = device.makeBuffer(
            bytes: pointGPUs,
            length: pointGPUs.count * MemoryLayout<HairGuideControlPointGPU>.stride,
            options: .storageModeShared
        ) else { return nil }

        var skinnedRing: [MTLBuffer] = []
        var jointRing: [MTLBuffer] = []
        skinnedRing.reserveCapacity(ringCount)
        jointRing.reserveCapacity(ringCount)
        for slot in 0..<ringCount {
            guard let dstBuf = device.makeBuffer(length: skinnedByteLength, options: .storageModePrivate),
                  let jointBuf = device.makeBuffer(length: jointByteLength, options: .storageModeShared) else {
                return nil
            }
            dstBuf.label = "VRMHairStrandSkinned_\(slot)"
            jointBuf.label = "VRMHairStrandJoints_\(slot)"
            skinnedRing.append(dstBuf)
            jointRing.append(jointBuf)
        }

        let uploaded = UploadedStrandBuffers(
            guideCount: guideGPUs.count,
            pointCount: pointGPUs.count,
            guideBuffer: guideBuf,
            sourcePointBuffer: srcBuf,
            skinnedPointBuffers: skinnedRing,
            jointBuffers: jointRing,
            jointCount: instance.jointNodes.count
        )
        uploadedByHandle[instance.handle] = uploaded
        return uploaded
    }

    func pruneDetached(activeHandles: Set<VRMHairStrandHandle>) {
        uploadedByHandle = uploadedByHandle.filter { activeHandles.contains($0.key) }
        frameUniformsByHandle = frameUniformsByHandle.filter { activeHandles.contains($0.key) }
        skinnedHandlesThisFrame.formIntersection(activeHandles)
    }

    func clearAll() {
        uploadedByHandle.removeAll()
        frameUniformsByHandle.removeAll()
        skinnedHandlesThisFrame.removeAll()
    }

    /// Skins every visible strand hairstyle's guide curves on the GPU using live skeleton + SpringBone matrices.
    /// Caller holds `model`'s lock. `frameSlot` indexes the per-frame ring buffer so concurrent in-flight
    /// command buffers never race on joint palettes or skinned guide points.
    func encodeSkinningLocked(
        model: VRMModel,
        profile: VRMHairQualityProfile,
        rendererUniforms: Uniforms,
        viewMatrix: float4x4,
        projectionMatrix: float4x4,
        shadowViewProjection: float4x4,
        shadowTexelSize: Float,
        frameSlot: Int,
        commandBuffer: MTLCommandBuffer,
        sharedEncoder: inout MTLComputeCommandEncoder?
    ) {
        skinnedHandlesThisFrame.removeAll(keepingCapacity: true)
        guard isMeshShaderSupported, profile.enableMeshShaderStrands, profile.strandDensityScale > 0 else {
            clearAll()
            return
        }
        let instances = model.hairStrandInstances
        let activeHandles = Set(instances.map(\.handle))
        pruneDetached(activeHandles: activeHandles)

        let visible = instances.filter { !$0.isEffectivelyHidden && $0.anchorNode?.isEffectivelyHidden != true }
        guard !visible.isEmpty, let skinPipeline = skinComputePipeline else { return }

        if sharedEncoder == nil {
            sharedEncoder = commandBuffer.makeComputeCommandEncoder()
            sharedEncoder?.label = "VRMHairStrandSkinning"
        }
        guard let encoder = sharedEncoder else { return }

        let cameraPos = Uniforms.extractCameraWorldPosition(from: viewMatrix)
        let vp = simd_mul(projectionMatrix, viewMatrix)

        for instance in visible {
            guard let buffers = ensureUploaded(instance: instance) else { continue }
            let slot = buffers.slotIndex(for: frameSlot)
            let jointBuffer = buffers.jointBuffers[slot]
            let skinnedPointBuffer = buffers.skinnedPointBuffers[slot]

            // Upload live joint matrices (for modelBindSpace SpringBone-driven strands).
            if buffers.jointCount > 0 {
                let ptr = jointBuffer.contents().bindMemory(to: float4x4.self, capacity: buffers.jointCount)
                for j in 0..<buffers.jointCount {
                    let world = instance.jointNodes[j].worldMatrix
                    let ibm = instance.jointInverseBindMatrices[j]
                    ptr[j] = simd_mul(world, ibm)
                }
            }

            let anchorWorld = instance.anchorNode?.worldMatrix ?? matrix_identity_float4x4
            let headCenter4 = anchorWorld * SIMD4<Float>(instance.hostHeadCenterLocal, 1.0)
            let headCenterWorld = SIMD3<Float>(headCenter4.x, headCenter4.y, headCenter4.z)

            let modelMat: float4x4
            if instance.asset.space == .headLocal {
                let scaleVec = instance.transform.scale * instance.fitScale
                let localTRS = VRMSkeletonRemapper.trsMatrix(
                    translation: instance.fitTranslation + instance.transform.translation,
                    rotation: instance.transform.rotation,
                    scale: scaleVec
                )
                modelMat = simd_mul(anchorWorld, localTRS)
            } else {
                modelMat = matrix_identity_float4x4
            }

            let style = instance.style
            let sheen = max(0, min(style.sheenMultiplier, 2.0))
            var frameU = HairStrandFrameUniformsGPU()
            frameU.viewMatrix = viewMatrix
            frameU.projectionMatrix = projectionMatrix
            frameU.viewProjectionMatrix = vp
            frameU.shadowViewProjection = shadowViewProjection
            frameU.modelMatrix = modelMat
            frameU.cameraPosAndDensity = SIMD4<Float>(cameraPos, profile.strandDensityScale)
            frameU.viewportAndSegments = SIMD4<Float>(
                max(rendererUniforms.viewportSize.x, 1),
                max(rendererUniforms.viewportSize.y, 1),
                Float(max(4, min(profile.maxStrandSegments, 14))),
                1.05
            )
            frameU.light0DirAndInt = SIMD4<Float>(rendererUniforms.lightDirection, rendererUniforms.lightColor_packed.w)
            frameU.light0ColorAndNorm = SIMD4<Float>(
                rendererUniforms.lightColor.x,
                rendererUniforms.lightColor.y,
                rendererUniforms.lightColor.z,
                rendererUniforms.lightNormalizationFactor
            )
            frameU.light1DirAndInt = SIMD4<Float>(rendererUniforms.light1Direction, rendererUniforms.light1Color_packed.w)
            frameU.light1ColorAndPad = SIMD4<Float>(
                rendererUniforms.light1Color.x,
                rendererUniforms.light1Color.y,
                rendererUniforms.light1Color.z,
                0
            )
            frameU.light2DirAndInt = SIMD4<Float>(rendererUniforms.light2Direction, rendererUniforms.light2Color_packed.w)
            frameU.light2ColorAndPad = SIMD4<Float>(
                rendererUniforms.light2Color.x,
                rendererUniforms.light2Color.y,
                rendererUniforms.light2Color.z,
                0
            )
            frameU.ambientAndGI = SIMD4<Float>(rendererUniforms.ambientColor, 0.85)
            frameU.groundAmbientAndTexel = SIMD4<Float>(rendererUniforms.groundAmbientColor, shadowTexelSize)
            frameU.rootColorAndExtent = SIMD4<Float>(style.rootColor, style.rootExtent)
            frameU.midColorAndPrimaryStr = SIMD4<Float>(style.midColor, profile.primaryHighlightStrength * sheen)
            frameU.tipColorAndStart = SIMD4<Float>(style.tipColor, style.tipStart)
            frameU.shadingParams0 = SIMD4<Float>(
                profile.primaryHighlightSharpness,
                profile.primaryTangentShift,
                profile.secondaryHighlightStrength * sheen,
                profile.secondaryHighlightSharpness
            )
            frameU.shadingParams1 = SIMD4<Float>(
                profile.secondaryTangentShift,
                profile.backlitStrength,
                profile.rootAOStrength,
                profile.hairSelfShadowStrength
            )
            frameU.highlightTintAndJitter = SIMD4<Float>(style.highlightTint, profile.strandJitterStrength)
            frameU.skinMeta = SIMD4<Float>(
                Float(buffers.guideCount),
                Float(buffers.pointCount),
                Float(buffers.jointCount),
                rendererUniforms.useDualQuaternionSkinning
            )
            frameU.headCenterAndPad = SIMD4<Float>(headCenterWorld, 0)
            frameUniformsByHandle[instance.handle] = frameU

            encoder.setComputePipelineState(skinPipeline)
            encoder.setBuffer(buffers.guideBuffer, offset: 0, index: 0)
            encoder.setBuffer(buffers.sourcePointBuffer, offset: 0, index: 1)
            encoder.setBuffer(jointBuffer, offset: 0, index: 2)
            encoder.setBytes(&frameU, length: MemoryLayout<HairStrandFrameUniformsGPU>.stride, index: 3)
            encoder.setBuffer(skinnedPointBuffer, offset: 0, index: 4)

            let tg = MTLSize(width: min(64, buffers.guideCount), height: 1, depth: 1)
            let groups = MTLSize(width: (buffers.guideCount + tg.width - 1) / tg.width, height: 1, depth: 1)
            encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: tg)
            skinnedHandlesThisFrame.insert(instance.handle)
        }
    }

    /// Renders visible GPU strand hairstyles into the head-local shadow map. Caller holds `model`'s lock.
    /// Returns `true` when at least one strand hairstyle emitted geometry into the shadow map.
    @discardableResult
    func encodeShadowsLocked(
        encoder: MTLRenderCommandEncoder,
        model: VRMModel,
        profile: VRMHairQualityProfile,
        shadowViewProjection: float4x4,
        frameSlot: Int
    ) -> Bool {
        guard isMeshShaderSupported,
              profile.enableMeshShaderStrands,
              profile.strandDensityScale > 0,
              let shadowPipeline = strandShadowMeshPipeline,
              let shadowDepth = shadowDepthStencilState else { return false }
        let instances = model.hairStrandInstances
        var drewAny = false
        for instance in instances where !instance.isEffectivelyHidden
            && instance.anchorNode?.isEffectivelyHidden != true
            && skinnedHandlesThisFrame.contains(instance.handle) {
            guard let buffers = uploadedByHandle[instance.handle],
                  var frameU = frameUniformsByHandle[instance.handle] else { continue }
            let skinnedPointBuffer = buffers.skinnedPointBuffers[buffers.slotIndex(for: frameSlot)]
            frameU.shadowViewProjection = shadowViewProjection
            frameUniformsByHandle[instance.handle] = frameU

            encoder.setRenderPipelineState(shadowPipeline)
            encoder.setDepthStencilState(shadowDepth)
            encoder.setCullMode(.none)

            encoder.setObjectBuffer(buffers.guideBuffer, offset: 0, index: 0)
            encoder.setObjectBytes(&frameU, length: MemoryLayout<HairStrandFrameUniformsGPU>.stride, index: 2)

            encoder.setMeshBuffer(buffers.guideBuffer, offset: 0, index: 0)
            encoder.setMeshBuffer(skinnedPointBuffer, offset: 0, index: 1)
            encoder.setMeshBytes(&frameU, length: MemoryLayout<HairStrandFrameUniformsGPU>.stride, index: 2)

            encoder.drawMeshThreadgroups(
                MTLSize(width: buffers.guideCount, height: 1, depth: 1),
                threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
                threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            drewAny = true
        }
        return drewAny
    }

    /// Renders visible GPU strand hairstyles into the main render pass using Metal 4 mesh shaders.
    /// Caller holds `model`'s lock. Returns the number of strand instances encoded.
    @discardableResult
    func encodeMainPassLocked(
        encoder: MTLRenderCommandEncoder,
        model: VRMModel,
        profile: VRMHairQualityProfile,
        cameraMode: VRMRenderer.VRMCameraMode,
        useReverseZ: Bool,
        viewMatrix: float4x4,
        projectionMatrix: float4x4,
        shadowTexture: MTLTexture?,
        shadowViewProjection: float4x4,
        shadowTexelSize: Float,
        frameSlot: Int
    ) -> Int {
        guard isMeshShaderSupported,
              profile.enableMeshShaderStrands,
              profile.strandDensityScale > 0,
              let pipeline = strandMeshPipeline,
              let depthState = useReverseZ ? reverseZDepthStencilState : depthStencilState,
              let shadowTexture else { return 0 }

        let cameraPos = Uniforms.extractCameraWorldPosition(from: viewMatrix)
        let vp = simd_mul(projectionMatrix, viewMatrix)
        let instances = model.hairStrandInstances
        var encodedCount = 0
        for instance in instances where !instance.isEffectivelyHidden
            && instance.anchorNode?.isEffectivelyHidden != true
            && skinnedHandlesThisFrame.contains(instance.handle)
            && shouldRenderPrimitive(annotation: instance.firstPersonFlag, cameraMode: cameraMode) {
            guard let buffers = uploadedByHandle[instance.handle],
                  var frameU = frameUniformsByHandle[instance.handle] else { continue }
            let skinnedPointBuffer = buffers.skinnedPointBuffers[buffers.slotIndex(for: frameSlot)]
            frameU.viewMatrix = viewMatrix
            frameU.projectionMatrix = projectionMatrix
            frameU.viewProjectionMatrix = vp
            frameU.cameraPosAndDensity = SIMD4<Float>(cameraPos, profile.strandDensityScale)
            frameU.shadowViewProjection = shadowViewProjection
            frameU.groundAmbientAndTexel.w = shadowTexelSize

            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setDepthBias(0, slopeScale: 0, clamp: 0)
            encoder.setCullMode(.none)

            encoder.setObjectBuffer(buffers.guideBuffer, offset: 0, index: 0)
            encoder.setObjectBuffer(skinnedPointBuffer, offset: 0, index: 1)
            encoder.setObjectBytes(&frameU, length: MemoryLayout<HairStrandFrameUniformsGPU>.stride, index: 2)

            encoder.setMeshBuffer(buffers.guideBuffer, offset: 0, index: 0)
            encoder.setMeshBuffer(skinnedPointBuffer, offset: 0, index: 1)
            encoder.setMeshBytes(&frameU, length: MemoryLayout<HairStrandFrameUniformsGPU>.stride, index: 2)

            encoder.setFragmentBytes(&frameU, length: MemoryLayout<HairStrandFrameUniformsGPU>.stride, index: 0)
            encoder.setFragmentTexture(shadowTexture, index: 0)

            encoder.drawMeshThreadgroups(
                MTLSize(width: buffers.guideCount, height: 1, depth: 1),
                threadsPerObjectThreadgroup: MTLSize(width: 1, height: 1, depth: 1),
                threadsPerMeshThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            encodedCount += 1
        }
        return encodedCount
    }
}
