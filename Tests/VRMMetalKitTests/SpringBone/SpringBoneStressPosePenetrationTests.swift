//
// Copyright 2025 Arkavo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Measures cloth joints against the frozen skin oracle with authored-only
/// playback and with generated body protection. The static head pose measures
/// settled penetration, while the limb clips capture transient contact.
final class SpringBoneStressPosePenetrationTests: XCTestCase {

    private static let frameCount = 150
    private static let fps: Float = 30
    private static let penetrationTolerance: Float = 0.005   // 5 mm
    private static let maxPenetrationRate: Float = 0.01

    private var device: MTLDevice!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    // MARK: - Cloth joint discovery

    /// Cloth joints whose penetration we measure: every joint of any spring
    /// chain whose name mentions hair / skirt / hood / sleeve, EXCEPT the chain
    /// root (index 0), which is kinematically driven by its parent bone and thus
    /// intentionally exempt from collision response. AvatarSample_U adds
    /// `Sleeve` chains at arm height, so "sleeve" is included here.
    @MainActor
    private func clothJointNodeIndices(_ model: VRMModel) -> [Int] {
        guard let springBone = model.springBone else { return [] }
        var indices: [Int] = []
        for spring in springBone.springs {
            let name = (spring.name ?? "").lowercased()
            guard name.contains("hair") || name.contains("skirt")
                || name.contains("hood") || name.contains("sleeve") else {
                continue
            }
            for (i, joint) in spring.joints.enumerated() where i > 0 {
                indices.append(joint.node)
            }
        }
        return indices
    }

    // MARK: - Measurement harness

    @MainActor
    private func measurePenetrationRate(
        modelPath: String,
        oracleName: String,
        pose: StressPose,
        augment: Bool
    ) async throws -> (rate: Float, worst: Float) {
        try requireFixture(modelPath, hint: (modelPath as NSString).lastPathComponent)

        let options = VRMLoadingOptions(augmentSpringBoneColliders: augment)
        let model = try await VRMModel.load(
            from: URL(fileURLWithPath: modelPath),
            device: device,
            options: options
        )

        let oracle = try SkinReferenceOracle.load(named: oracleName)

        // Drive the static stress pose.
        let clip = StressPoseFactory.clip(pose, duration: Float(Self.frameCount) / Self.fps)
        let player = AnimationPlayer()
        player.load(clip)
        player.play()

        // Renderer setup mirrored from HairHeadCollisionTests, with
        // synchronousSpringBone (see #267) for deterministic physics.
        var config = RendererConfig()
        config.sampleCount = 1
        config.strict = .off
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        renderer.simulationDeltaTime = 1.0 / Double(Self.fps)
        if !augment { renderer.springBoneCollisionPolicy = .standard }
        renderer.loadModel(model)
        renderer.enableSpringBone = true
        renderer.viewMatrix = matrix_identity_float4x4
        renderer.projectionMatrix = matrix_identity_float4x4

        let clothJoints = clothJointNodeIndices(model)
        XCTAssertFalse(clothJoints.isEmpty,
            "Model must declare hair/skirt/hood/sleeve spring chains with child joints")

        // Offscreen render target (we only need the spring-bone update path).
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 64, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .private
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 64, height: 64, mipmapped: false)
        depthDesc.usage = .renderTarget
        depthDesc.storageMode = .private
        guard let colorTex = device.makeTexture(descriptor: colorDesc),
              let depthTex = device.makeTexture(descriptor: depthDesc),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not allocate Metal resources")
        }

        let dt: Float = 1.0 / Self.fps
        let measureFromFrame = Self.frameCount / 2

        var totalSamples = 0
        var penetrationSamples = 0
        var worstPenetration: Float = 0

        for frameIndex in 0..<Self.frameCount {
            player.update(deltaTime: dt, model: model)

            guard let cb = queue.makeCommandBuffer() else {
                XCTFail("Could not create command buffer at frame \(frameIndex)")
                break
            }
            let rpd = MTLRenderPassDescriptor()
            rpd.colorAttachments[0].texture = colorTex
            rpd.colorAttachments[0].loadAction = .clear
            rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            rpd.colorAttachments[0].storeAction = .store
            rpd.depthAttachment.texture = depthTex
            rpd.depthAttachment.loadAction = .clear
            rpd.depthAttachment.clearDepth = 1.0
            rpd.depthAttachment.storeAction = .dontCare
            renderer.drawOffscreen(
                to: colorTex, depth: depthTex,
                commandBuffer: cb, renderPassDescriptor: rpd)
            cb.commit()
            await cb.completed()
            XCTAssertEqual(cb.status, .completed)

            // Only measure after the pose has settled (second half).
            guard frameIndex >= measureFromFrame else { continue }

            let shapes = oracle.resolveWorldShapes(model: model)
            for nodeIdx in clothJoints {
                guard nodeIdx >= 0, nodeIdx < model.nodes.count else { continue }
                let p = model.nodes[nodeIdx].worldPosition
                let pen = SkinReferenceOracle.worstPenetration(of: p, shapes: shapes)
                totalSamples += 1
                if pen > Self.penetrationTolerance {
                    penetrationSamples += 1
                    if pen > worstPenetration { worstPenetration = pen }
                }
            }
        }

        XCTAssertGreaterThan(totalSamples, 0, "No penetration samples collected")
        let rate = totalSamples > 0 ? Float(penetrationSamples) / Float(totalSamples) : 0
        return (rate, worstPenetration)
    }

    // MARK: - Dynamic peak-penetration harness (#309 motion-transient repro)

    private struct LimbMeasurement {
        var peak: Float = 0
        var penetratingFrames = 0
        var sleevePenetratingFrames = 0
        var sleeveSamples: [SIMD3<UInt32>] = []
    }

    private static let motionFrames = 180

    @MainActor
    private func measurePeakLimbPenetration(
        modelPath: String,
        oracleName: String,
        clip: AnimationClip,
        augment: Bool,
        mode: VRMSpringBoneIntegrationMode? = nil
    ) async throws -> LimbMeasurement {
        try requireFixture(modelPath, hint: (modelPath as NSString).lastPathComponent)

        let options = VRMLoadingOptions(augmentSpringBoneColliders: augment)
        let model = try await VRMModel.load(
            from: URL(fileURLWithPath: modelPath),
            device: device,
            options: options
        )

        let oracle = try SkinReferenceOracle.load(named: oracleName)

        let player = AnimationPlayer()
        player.load(clip)
        player.play()

        var config = RendererConfig()
        config.sampleCount = 1
        config.strict = .off
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        if let mode { renderer.springBoneIntegrationMode = mode }
        if !augment { renderer.springBoneCollisionPolicy = .standard }
        renderer.simulationDeltaTime = 1.0 / 60.0
        renderer.loadModel(model)
        renderer.enableSpringBone = true
        renderer.viewMatrix = matrix_identity_float4x4
        renderer.projectionMatrix = matrix_identity_float4x4

        let sleeves = try XCTUnwrap(model.springBone).springs.filter { $0.name == "Sleeve" }
        XCTAssertFalse(sleeves.isEmpty)
        XCTAssertTrue(sleeves.allSatisfy { $0.colliderGroups.isEmpty })
        let sleeveJoints = Set(sleeves.flatMap { $0.joints.dropFirst().map(\.node) })

        let clothJoints = clothJointNodeIndices(model)
        XCTAssertFalse(clothJoints.isEmpty,
            "Model must declare hair/skirt/hood/sleeve spring chains with child joints")

        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 64, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .private
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 64, height: 64, mipmapped: false)
        depthDesc.usage = .renderTarget
        depthDesc.storageMode = .private
        guard let colorTex = device.makeTexture(descriptor: colorDesc),
              let depthTex = device.makeTexture(descriptor: depthDesc),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not allocate Metal resources")
        }

        var result = LimbMeasurement()
        for frameIndex in 0..<Self.motionFrames {
            player.update(deltaTime: 1.0 / 60.0, model: model)

            guard let cb = queue.makeCommandBuffer() else {
                XCTFail("Could not create command buffer at frame \(frameIndex)")
                break
            }
            let rpd = MTLRenderPassDescriptor()
            rpd.colorAttachments[0].texture = colorTex
            rpd.colorAttachments[0].loadAction = .clear
            rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            rpd.colorAttachments[0].storeAction = .store
            rpd.depthAttachment.texture = depthTex
            rpd.depthAttachment.loadAction = .clear
            rpd.depthAttachment.clearDepth = 1.0
            rpd.depthAttachment.storeAction = .dontCare
            renderer.drawOffscreen(
                to: colorTex, depth: depthTex,
                commandBuffer: cb, renderPassDescriptor: rpd)
            cb.commit()
            await cb.completed()
            XCTAssertEqual(cb.status, .completed)

            let shapes = oracle.resolveLimbWorldShapes(model: model)
            XCTAssertFalse(shapes.isEmpty)
            var framePenetrated = false
            var sleevePenetrated = false
            for nodeIdx in clothJoints {
                let p = model.nodes[nodeIdx].worldPosition
                let pen = SkinReferenceOracle.worstPenetration(of: p, shapes: shapes)
                result.peak = max(result.peak, pen)
                if pen > Self.penetrationTolerance { framePenetrated = true }
                if sleeveJoints.contains(nodeIdx) {
                    result.sleeveSamples.append([p.x.bitPattern, p.y.bitPattern, p.z.bitPattern])
                    if pen > Self.penetrationTolerance { sleevePenetrated = true }
                }
            }
            if framePenetrated { result.penetratingFrames += 1 }
            if sleevePenetrated { result.sleevePenetratingFrames += 1 }
        }
        XCTAssertEqual(result.sleeveSamples.count, sleeveJoints.count * Self.motionFrames)
        return result
    }

    // MARK: - Authored and protected playback

    /// AvatarSample_A head reproduction: the short head-hugging Hair/Hood chains
    /// clip into the skull/brow oracle when the head tips back. A has no
    /// limb-reaching cloth, so this is the only A penetration manifestation; the
    /// arm/leg manifestations live on AvatarSample_U below.
    @MainActor
    func testLookUp_currentColliders_penetrate() async throws {
        let (rate, worst) = try await measurePenetrationRate(
            modelPath: getTestVRM10ModelPath(),
            oracleName: "avatar_a_skin_reference",
            pose: .lookUp, augment: false)
        print("[#309 repro] A lookUp current-collider penetration rate=\(rate) worst=\(worst)m")
        XCTAssertGreaterThan(rate, Self.maxPenetrationRate,
            "Expected look-up to penetrate the oracle with coarse colliders (rate \(rate), worst \(worst)m). If 0, the pose isn't driving hair to the brow or the oracle is too loose.")
    }

    // MARK: - Dynamic U limb reproduction (#309 motion-transient manifestations)

    /// The Sleeve chains have no authored collider groups. Without generated
    /// protection, both clocks must reproduce the same sleeve trajectory.
    @MainActor
    func testU_armSwing_unassignedSleevesMatchRawReference() async throws {
        let path = getTestModelPath("AvatarSample_U_1.0.vrm.glb")
        let clip = DynamicPoseFactory.armSwingFast()
        let raw = try await measurePeakLimbPenetration(
            modelPath: path, oracleName: "avatar_u_skin_reference",
            clip: clip, augment: false, mode: .vrm1Reference)
        let fixed = try await measurePeakLimbPenetration(
            modelPath: path, oracleName: "avatar_u_skin_reference",
            clip: clip, augment: false, mode: .vrm1Fixed60)

        XCTAssertGreaterThan(raw.peak, Self.penetrationTolerance)
        XCTAssertEqual(raw.penetratingFrames, 55)
        XCTAssertEqual(raw.sleevePenetratingFrames, 55)
        XCTAssertEqual(fixed.penetratingFrames, raw.penetratingFrames)
        XCTAssertEqual(fixed.sleevePenetratingFrames, raw.sleevePenetratingFrames)
        XCTAssertEqual(fixed.sleeveSamples.count, raw.sleeveSamples.count)
        for (index, pair) in zip(fixed.sleeveSamples, raw.sleeveSamples).enumerated() where pair.0 != pair.1 {
            XCTFail("Sleeve sample \(index) differs at the bit level. Fixed \(pair.0), raw \(pair.1)")
            break
        }
    }

    /// The #313 re-entry budget applies to playback with body protection.
    @MainActor
    func testU_armSwing_protectedReentryStaysBounded() async throws {
        let result = try await measurePeakLimbPenetration(
            modelPath: getTestModelPath("AvatarSample_U_1.0.vrm.glb"),
            oracleName: "avatar_u_skin_reference",
            clip: DynamicPoseFactory.armSwingFast(), augment: true)
        XCTAssertLessThanOrEqual(result.penetratingFrames, 19,
            "Fast arm swings must stay within 19 penetrating frames per 180-frame clip")
        XCTAssertEqual(result.penetratingFrames, 0, "Default playback must keep all 180 frames clear")
        XCTAssertLessThan(result.peak, 0.035,
            "Synthetic arm colliders must keep peak penetration below 35 mm (#321)")
    }

    @MainActor
    func testU_legMarch_currentColliders_penetrateLeg() async throws {
        let coarse = try await measurePeakLimbPenetration(
            modelPath: getTestModelPath("AvatarSample_U_1.0.vrm.glb"),
            oracleName: "avatar_u_skin_reference",
            clip: DynamicPoseFactory.legMarchFast(), augment: false)
        XCTAssertGreaterThan(coarse.peak, 0.005,
            "The unprotected march must exercise the leg penetration oracle")
    }

    @MainActor
    func testU_legMarch_augmented_noPenetration() async throws {
        let path = getTestModelPath("AvatarSample_U_1.0.vrm.glb")
        let coarse = try await measurePeakLimbPenetration(
            modelPath: path, oracleName: "avatar_u_skin_reference",
            clip: DynamicPoseFactory.legMarchFast(), augment: false)
        let protected = try await measurePeakLimbPenetration(
            modelPath: path, oracleName: "avatar_u_skin_reference",
            clip: DynamicPoseFactory.legMarchFast(), augment: true)
        XCTAssertLessThan(protected.peak, coarse.peak * 0.6)
        XCTAssertLessThan(protected.peak, 0.015)
        XCTAssertLessThanOrEqual(protected.penetratingFrames, 1)
    }

    /// A forward brow capsule protects the front strands, and a lateral
    /// skull sphere reaches the side bang at the temple.
    @MainActor func testLookUp_augmented_noForeheadPenetration() async throws {
        let path = getTestVRM10ModelPath()
        let (coarseRate, coarseWorst) = try await measurePenetrationRate(
            modelPath: path, oracleName: "avatar_a_skin_reference",
            pose: .lookUp, augment: false)
        let (rate, worst) = try await measurePenetrationRate(
            modelPath: path, oracleName: "avatar_a_skin_reference",
            pose: .lookUp, augment: true)
        print("[#309 green] A lookUp augmented head/brow penetration rate=\(rate) worst=\(worst)m (coarse rate=\(coarseRate) worst=\(coarseWorst)m)")
        // The forward brow capsule + lateral skull sphere together remove ALL
        // coarse head penetrators — a large, monotonic reduction that never worsens.
        XCTAssertLessThan(rate, coarseRate * 0.5,
            "Head colliders must remove the front-hair + temple penetrators (augmented rate \(rate) vs coarse \(coarseRate))")
        XCTAssertLessThanOrEqual(worst, coarseWorst + 1e-4,
            "Augmentation must never worsen peak head penetration (augmented \(worst)m vs coarse \(coarseWorst)m)")
        // The lateral skull sphere closes the temple side-bang residual: augmented
        // head penetration drops to a bounded sub-2mm contact (clean zero in
        // practice; the bound carries margin for GPU parallel-scheduling jitter).
        XCTAssertLessThan(worst, 0.002,
            "Lateral skull sphere must close the temple residual (worst \(worst)m)")
    }
}
