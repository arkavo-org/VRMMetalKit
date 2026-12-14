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

import XCTest
import Metal
import simd
@testable import VRMMetalKit

@MainActor
final class SpringBoneCollisionPolicyTests: XCTestCase {

    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!

    override func setUp() async throws {
        guard let d = MTLCreateSystemDefaultDevice(),
              let q = d.makeCommandQueue() else {
            throw XCTSkip("Metal device not available")
        }
        device = d
        commandQueue = q
    }

    // MARK: - Helpers

    private func makeSyntheticNode(
        index: Int,
        name: String,
        translation: SIMD3<Float>,
        parent: VRMNode?
    ) throws -> VRMNode {
        let json = """
        {"name":"\(name)","translation":[\(translation.x),\(translation.y),\(translation.z)],"rotation":[0,0,0,1],"scale":[1,1,1]}
        """
        let gltfNode = try JSONDecoder().decode(GLTFNode.self, from: Data(json.utf8))
        let node = VRMNode(index: index, gltfNode: gltfNode)
        if let parent {
            node.parent = parent
            parent.children.append(node)
        }
        return node
    }

    /// Builds a humanoid model with a single offset authored breast sphere on
    /// `upperChest` and a 2-joint hair chain positioned to sweep across it.
    private func makeBreastSweepModel(
        augment: Bool
    ) throws -> (model: VRMModel, rootNode: VRMNode, sphereCenter: SIMD3<Float>) {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        let humanoid = try XCTUnwrap(model.humanoid)
        let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))
        let upperChestNode = model.nodes[upperChestIdx]
        for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

        let localOffset = SIMD3<Float>(0.12, 0.0, 0.0)
        let sphereRadius: Float = 0.03
        let hitRadius: Float = 0.005
        let sphereCenter = upperChestNode.worldPosition
            + SpringBoneBoneGeometry.upperLeft3x3(upperChestNode.worldMatrix) * localOffset

        let baseIndex = model.nodes.count
        let rootNode = try makeSyntheticNode(
            index: baseIndex,
            name: "HairRoot",
            translation: sphereCenter + SIMD3<Float>(0, 0.04, -0.045),
            parent: nil
        )
        let tipNode = try makeSyntheticNode(
            index: baseIndex + 1,
            name: "HairTip",
            translation: SIMD3<Float>(0, -0.04, 0),
            parent: rootNode
        )
        rootNode.updateWorldTransform()
        model.nodes.append(contentsOf: [rootNode, tipNode])

        var j0 = VRMSpringJoint(node: baseIndex)
        j0.stiffness = 0.0
        j0.dragForce = 0.0
        j0.gravityPower = 0.0
        j0.hitRadius = hitRadius
        let j1 = VRMSpringJoint(node: baseIndex + 1)

        var spring = VRMSpring(name: "Hair")
        spring.joints = [j0, j1]
        spring.colliderGroups = [0]

        let authoredSphere = VRMCollider(
            node: upperChestIdx,
            shape: .sphere(offset: localOffset, radius: sphereRadius)
        )
        var springBone = VRMSpringBone()
        springBone.colliders = [authoredSphere]
        springBone.colliderGroups = [VRMColliderGroup(name: "UpperChest", colliders: [0])]
        springBone.springs = [spring]
        model.springBone = springBone

        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: augment)
        return (model, rootNode, sphereCenter)
    }

    private func runBreastSweep(
        augment: Bool,
        policy: VRMSpringBoneCollisionPolicy
    ) throws -> (tipPos: SIMD3<Float>, syntheticCount: Int, warningCount: Int) {
        let (model, rootNode, sphereCenter) = try makeBreastSweepModel(augment: augment)
        let system = try SpringBoneComputeSystem(device: device)
        system.quality = .ultra
        system.integrationMode = .vrm1Fixed60
        system.collisionPolicy = policy
        try system.populateSpringBoneData(model: model)

        func stepSync(_ dt: TimeInterval) throws {
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: dt, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        try stepSync(1.0 / 60.0)

        // The root stays 40 mm above the sphere, so the 40 mm strand can
        // reach either side of the inflated 35 mm surface during a forward toss.
        rootNode.translation = sphereCenter + SIMD3<Float>(0, 0.04, 0)
        model.springBoneGlobalParams?.gravity = [0, 0, 7.2]
        rootNode.updateWorldTransform()
        try stepSync(1.0 / 60.0)

        let currBuf = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr)
        let tipPos = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)[1]
        return (
            tipPos: tipPos,
            syntheticCount: model.springBone?.syntheticColliders.count ?? 0,
            warningCount: system.augmentationOptOutWarningCount
        )
    }

    // MARK: - 1. Policy Resolution & Codable

    func testPolicyResolutionAndCodable() throws {
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.allCases, [.automatic, .standard, .enhanced])

        XCTAssertEqual(VRMSpringBoneCollisionPolicy.automatic.resolved(for: .vrm1Fixed60), .enhanced)
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.automatic.resolved(for: .vrm1Reference), .standard)

        XCTAssertEqual(VRMSpringBoneCollisionPolicy.standard.resolved(for: .vrm1Fixed60), .standard)
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.standard.resolved(for: .vrm1Reference), .standard)

        XCTAssertEqual(VRMSpringBoneCollisionPolicy.enhanced.resolved(for: .vrm1Fixed60), .enhanced)
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.enhanced.resolved(for: .vrm1Reference), .enhanced)

        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        for policy in VRMSpringBoneCollisionPolicy.allCases {
            let data = try encoder.encode(policy)
            let decoded = try decoder.decode(VRMSpringBoneCollisionPolicy.self, from: data)
            XCTAssertEqual(decoded, policy)
        }
    }

    // MARK: - 2. Renderer Defaults & Order Independence

    func testRendererDefaultsAndOrderIndependence() {
        var config = RendererConfig()
        config.strict = .off
        let renderer = VRMRenderer(device: device, config: config)

        XCTAssertEqual(renderer.springBoneIntegrationMode, .vrm1Fixed60)
        XCTAssertEqual(renderer.springBoneCollisionPolicy, .automatic)
        XCTAssertEqual(renderer.effectiveSpringBoneCollisionPolicy, .enhanced)

        // Switching integration mode preserves .automatic and updates resolved policy.
        renderer.springBoneIntegrationMode = .vrm1Reference
        XCTAssertEqual(renderer.springBoneCollisionPolicy, .automatic)
        XCTAssertEqual(renderer.effectiveSpringBoneCollisionPolicy, .standard)

        // Explicit policy is preserved across mode switches regardless of set order.
        renderer.springBoneCollisionPolicy = .enhanced
        XCTAssertEqual(renderer.effectiveSpringBoneCollisionPolicy, .enhanced)
        renderer.springBoneIntegrationMode = .vrm1Fixed60
        XCTAssertEqual(renderer.springBoneCollisionPolicy, .enhanced)
        XCTAssertEqual(renderer.effectiveSpringBoneCollisionPolicy, .enhanced)

        renderer.springBoneCollisionPolicy = .standard
        XCTAssertEqual(renderer.effectiveSpringBoneCollisionPolicy, .standard)
        renderer.springBoneIntegrationMode = .vrm1Reference
        XCTAssertEqual(renderer.effectiveSpringBoneCollisionPolicy, .standard)
    }

    // MARK: - 3. Fixed 60 Hz Standard Matches Unaugmented Model Bit-for-Bit

    func testFixed60StandardMatchesUnaugmentedModelWithoutMutatingModel() throws {
        let augStandard = try runBreastSweep(augment: true, policy: .standard)
        let unaugStandard = try runBreastSweep(augment: false, policy: .standard)
        let augEnhanced = try runBreastSweep(augment: true, policy: .enhanced)
        let augAutomatic = try runBreastSweep(augment: true, policy: .automatic)

        // Model still holds its synthesized colliders — policy never mutates model state.
        XCTAssertGreaterThan(augStandard.syntheticCount, 0)
        XCTAssertEqual(unaugStandard.syntheticCount, 0)

        // .standard on an augmented model matches an unaugmented model bit-for-bit.
        XCTAssertEqual(augStandard.tipPos, unaugStandard.tipPos,
            "Fixed 60 Hz .standard must ignore synthetic colliders and match unaugmented playback bit-for-bit")
        XCTAssertEqual(augStandard.warningCount, 0)
        XCTAssertEqual(unaugStandard.warningCount, 0)

        // .automatic on fixed 60 Hz matches .enhanced bit-for-bit and clamps on the entry side.
        XCTAssertEqual(augAutomatic.tipPos, augEnhanced.tipPos,
            "Fixed 60 Hz .automatic must resolve to .enhanced and match bit-for-bit")
        XCTAssertEqual(augEnhanced.warningCount, 0)
        XCTAssertGreaterThan(simd_distance(augStandard.tipPos, augEnhanced.tipPos), 0.05,
            "Enhanced swept breast twin must meaningfully separate from standard discrete fallback")
    }

    // MARK: - 4. Runtime Policy Switch Wakes Sleeping Chains Without Reload

    func testRuntimePolicySwitchWakesSleepingChainsAndDeflectsWithoutReload() throws {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        let humanoid = try XCTUnwrap(model.humanoid)
        let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
        for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

        // Place a hair chain parented under `head` whose resting tip sits 10 mm
        // off-center inside a 40 mm synthetic sphere (non-degenerate outward normal).
        let headNode = model.nodes[headIdx]
        let headRotInv = SpringBoneBoneGeometry.upperLeft3x3(headNode.worldMatrix).inverse
        let synthCenter = headNode.worldPosition + SIMD3<Float>(0.15, 0.0, 0.0)
        let synthLocalOffset = headRotInv * (synthCenter - headNode.worldPosition)
        let restTipOffset = SIMD3<Float>(0, 0, -0.01)
        let rootWorldPos = synthCenter + restTipOffset + SIMD3<Float>(0, 0.06, 0)
        let rootLocalPos = headRotInv * (rootWorldPos - headNode.worldPosition)

        let baseIndex = model.nodes.count
        let rootNode = try makeSyntheticNode(
            index: baseIndex,
            name: "HairRoot",
            translation: rootLocalPos,
            parent: headNode
        )
        let tipNode = try makeSyntheticNode(
            index: baseIndex + 1,
            name: "HairTip",
            translation: SIMD3<Float>(0, -0.06, 0),
            parent: rootNode
        )
        headNode.updateWorldTransform()
        model.nodes.append(contentsOf: [rootNode, tipNode])

        var j0 = VRMSpringJoint(node: baseIndex)
        j0.stiffness = 1.0
        j0.dragForce = 0.8
        j0.gravityPower = 0.0
        j0.hitRadius = 0.01
        let j1 = VRMSpringJoint(node: baseIndex + 1)

        var spring = VRMSpring(name: "Hair")
        spring.joints = [j0, j1]
        spring.colliderGroups = []

        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        springBone.syntheticColliders = [
            VRMCollider(node: headIdx, shape: .sphere(offset: synthLocalOffset, radius: 0.04))
        ]
        model.springBone = springBone
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

        var config = RendererConfig()
        config.sampleCount = 1
        config.strict = .off
        config.synchronousSpringBone = false
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.springBoneQuality = .ultra
        renderer.springBoneIntegrationMode = .vrm1Fixed60
        renderer.springBoneCollisionPolicy = .standard
        renderer.springBoneSleepThreshold = 0.01
        renderer.springBoneSleepDelayFrames = 2
        renderer.simulationDeltaTime = 1.0 / 60.0
        renderer.loadModelWithoutWarmup(model)

        func stepAsync(_ count: Int) throws {
            for _ in 0..<count {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                renderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
            }
        }

        // Settle and sleep under .standard (synthetic sphere is ignored, so tip stays at rest offset).
        try stepAsync(8)
        XCTAssertGreaterThan(renderer.sleepingBoneCount, 0,
            "Still chain should enter sleep under .standard")
        let tipStandard = tipNode.worldPosition
        XCTAssertLessThan(simd_distance(tipStandard, synthCenter + restTipOffset), 0.005,
            "Under .standard, synthetic sphere must not push tip away from rest")

        // Switch to .enhanced at runtime without reloading: sleeping chain must wake and deflect.
        renderer.springBoneCollisionPolicy = .enhanced
        try stepAsync(1)
        XCTAssertEqual(renderer.sleepingBoneCount, 0,
            "Switching collisionPolicy must wake sleeping chains immediately")

        try stepAsync(6)
        let tipEnhanced = tipNode.worldPosition
        XCTAssertGreaterThan(simd_distance(tipEnhanced, synthCenter), 0.035,
            "Switching to .enhanced at runtime must deflect the chain out of the synthetic sphere")

        // Switch back to .standard without reloading: chain returns to rest inside the ignored sphere.
        renderer.springBoneCollisionPolicy = .standard
        try stepAsync(20)
        let tipBackToStandard = tipNode.worldPosition
        XCTAssertLessThan(simd_distance(tipBackToStandard, synthCenter + restTipOffset), 0.015,
            "Switching back to .standard at runtime must disable synthetic deflection without reload")
    }

    // MARK: - 5. Load-Time Augmentation Opt-Out & One-Time Diagnostic

    func testLoadTimeAugmentationOptOutRespectedWithOneTimeWarning() throws {
        let (optedOutModel, _, _) = try makeBreastSweepModel(augment: false)
        XCTAssertFalse(optedOutModel.springBoneColliderAugmentationRequested)
        XCTAssertTrue(optedOutModel.springBone?.syntheticColliders.isEmpty ?? false)

        let system = try SpringBoneComputeSystem(device: device)
        system.quality = .ultra
        system.integrationMode = .vrm1Fixed60
        system.collisionPolicy = .standard
        try system.populateSpringBoneData(model: optedOutModel)

        func step(_ dt: TimeInterval) throws {
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: optedOutModel, deltaTime: dt, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        // Standard policy (both fixed 60 Hz and Reference): no warning.
        try step(1.0 / 60.0)
        XCTAssertEqual(system.augmentationOptOutWarningCount, 0)

        system.integrationMode = .vrm1Reference
        system.collisionPolicy = .automatic
        try step(1.0 / 60.0)
        XCTAssertEqual(system.effectiveCollisionPolicy, .standard)
        XCTAssertEqual(system.augmentationOptOutWarningCount, 0)

        // Switching to .enhanced under Reference: respects opt-out and warns exactly once.
        system.collisionPolicy = .enhanced
        for _ in 0..<5 { try step(1.0 / 60.0) }
        XCTAssertTrue(optedOutModel.springBone?.syntheticColliders.isEmpty ?? false,
            "Enhanced policy must respect load-time augmentSpringBoneColliders: false opt-out")
        XCTAssertTrue(system.warnedAugmentationOptOut)
        XCTAssertEqual(system.augmentationOptOutWarningCount, 1,
            "Opt-out diagnostic warning must fire once per model load, not every frame")

        // Switching to .enhanced under fixed 60 Hz on the same model does not re-warn.
        system.integrationMode = .vrm1Fixed60
        for _ in 0..<3 { try step(1.0 / 60.0) }
        XCTAssertEqual(system.augmentationOptOutWarningCount, 1)

        // Populating a fresh opted-out model resets the per-load guard and warns once again.
        let (secondOptedOut, _, _) = try makeBreastSweepModel(augment: false)
        try system.populateSpringBoneData(model: secondOptedOut)
        let cb2 = try XCTUnwrap(commandQueue.makeCommandBuffer())
        system.update(model: secondOptedOut, deltaTime: 1.0 / 60.0, commandBuffer: cb2)
        cb2.commit()
        cb2.waitUntilCompleted()
        XCTAssertEqual(system.augmentationOptOutWarningCount, 2)

        // Populating an augmented model never warns under .enhanced.
        let (augmentedModel, _, _) = try makeBreastSweepModel(augment: true)
        XCTAssertTrue(augmentedModel.springBoneColliderAugmentationRequested)
        try system.populateSpringBoneData(model: augmentedModel)
        let cb3 = try XCTUnwrap(commandQueue.makeCommandBuffer())
        system.update(model: augmentedModel, deltaTime: 1.0 / 60.0, commandBuffer: cb3)
        cb3.commit()
        cb3.waitUntilCompleted()
        XCTAssertFalse(system.warnedAugmentationOptOut)
        XCTAssertEqual(system.augmentationOptOutWarningCount, 2)
    }

    // MARK: - 6. Reference Mode Zero-Perturbation Invariant

    func testReferenceModeZeroPerturbationWhenEnhancedMakesNoCorrection() throws {
        func runClearReference(
            mode: VRMSpringBoneIntegrationMode, policy: VRMSpringBoneCollisionPolicy
        ) throws -> (samples: [SIMD3<UInt32>], lastPolicy: VRMSpringBoneCollisionPolicy) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

            let baseIndex = model.nodes.count
            let rootNode = try makeSyntheticNode(
                index: baseIndex,
                name: "ClearHairRoot",
                translation: SIMD3<Float>(2.5, 1.4, 0.0),
                parent: nil
            )
            let tipNode = try makeSyntheticNode(
                index: baseIndex + 1,
                name: "ClearHairTip",
                translation: SIMD3<Float>(0, -0.1, 0),
                parent: rootNode
            )
            rootNode.updateWorldTransform()
            model.nodes.append(contentsOf: [rootNode, tipNode])

            var j0 = VRMSpringJoint(node: baseIndex)
            j0.stiffness = 0.5
            j0.dragForce = 0.3
            j0.gravityPower = 0.8
            j0.hitRadius = 0.01
            let j1 = VRMSpringJoint(node: baseIndex + 1)

            var spring = VRMSpring(name: "ClearHair")
            spring.joints = [j0, j1]
            var sb = VRMSpringBone()
            sb.springs = [spring]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: true)
            XCTAssertGreaterThan(model.springBone?.syntheticColliders.count ?? 0, 0)

            var config = RendererConfig()
            config.sampleCount = 1
            config.strict = .off
            config.synchronousSpringBone = true
            let renderer = VRMRenderer(device: device, config: config)
            renderer.enableSpringBone = true
            renderer.springBoneIntegrationMode = mode
            renderer.springBoneCollisionPolicy = policy
            renderer.simulationDeltaTime = 1.0 / 60.0
            renderer.loadModelWithoutWarmup(model)

            var samples: [SIMD3<UInt32>] = []
            for stepIdx in 0..<8 {
                let x = 2.5 + sin(Float(stepIdx) * 0.4) * 0.08
                rootNode.translation = SIMD3<Float>(x, 1.4, 0.0)
                rootNode.updateWorldTransform()
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                renderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
                let p = tipNode.worldPosition
                samples.append([p.x.bitPattern, p.y.bitPattern, p.z.bitPattern])
            }

            let lastPolicy = try XCTUnwrap(renderer.springBoneComputeSystem?.lastExecutedCollisionPolicy)
            return (samples, lastPolicy)
        }

        for mode in [VRMSpringBoneIntegrationMode.vrm1Reference, .vrm1Fixed60] {
            let automatic = try runClearReference(mode: mode, policy: .automatic)
            let standard = try runClearReference(mode: mode, policy: .standard)
            let enhanced = try runClearReference(mode: mode, policy: .enhanced)
            XCTAssertEqual(automatic.lastPolicy, mode == .vrm1Reference ? .standard : .enhanced)
            XCTAssertEqual(standard.lastPolicy, .standard)
            XCTAssertEqual(enhanced.lastPolicy, .enhanced)
            XCTAssertGreaterThan(Set(standard.samples).count, 1, "The free strand must move")
            XCTAssertEqual(automatic.samples, standard.samples)
            XCTAssertEqual(enhanced.samples, standard.samples,
                           "Without contact, enhanced protection must preserve every tip sample")
        }
    }

    // MARK: - 7. Instance Clone Preserves Load-Time Augmentation Opt-Out

    func testCloneInstanceModelPreservesAugmentationOptOut() throws {
        let blueprint = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        let humanoid = try XCTUnwrap(blueprint.humanoid)
        let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
        let baseIndex = blueprint.nodes.count
        let rootNode = try makeSyntheticNode(index: baseIndex, name: "HairRoot", translation: SIMD3<Float>(0, 1.5, 0), parent: nil)
        let tipNode = try makeSyntheticNode(index: baseIndex + 1, name: "HairTip", translation: SIMD3<Float>(0, -0.1, 0), parent: rootNode)
        blueprint.nodes.append(contentsOf: [rootNode, tipNode])

        var spring = VRMSpring(name: "Hair")
        spring.joints = [VRMSpringJoint(node: baseIndex), VRMSpringJoint(node: baseIndex + 1)]
        var sb = VRMSpringBone()
        sb.colliders = [VRMCollider(node: headIdx, shape: .sphere(offset: .zero, radius: 0.08))]
        sb.colliderGroups = [VRMColliderGroup(name: "Head", colliders: [0])]
        sb.springs = [spring]

        let model = try VRMModel.make(
            specVersion: .v1_0,
            meta: blueprint.meta,
            humanoid: blueprint.humanoid,
            nodes: blueprint.nodes,
            springBone: sb,
            device: nil,
            augmentSpringBoneColliders: false
        )
        XCTAssertFalse(model.springBoneColliderAugmentationRequested)
        XCTAssertNil(model.springBoneBuffers)

        let cloned = try model.cloneInstanceModel(device: device, enableSpringBone: true)
        XCTAssertFalse(cloned.springBoneColliderAugmentationRequested)
        XCTAssertTrue(cloned.springBone?.syntheticColliders.isEmpty ?? false,
            "Cloning an opted-out CPU blueprint must not silently synthesize colliders")
    }

    // MARK: - 8. Fixed 60 Hz Standard Disables Segment-Span Contact Aux

    func testFixed60StandardDisablesSegmentSpanCollisionAux() throws {
        // Long vertical link [0, 0.2, 0] -> [0, 0.0, 0] with an authored sphere
        // centered at [0.005, 0.1, 0] (radius 0.03): both endpoints are 100 mm away
        // (outside), while the link midpoint cuts straight through the sphere.
        func runSpanCheck(policy: VRMSpringBoneCollisionPolicy) throws -> SIMD3<Float> {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            let baseIndex = model.nodes.count
            let anchorNode = try makeSyntheticNode(
                index: baseIndex, name: "SphereAnchor", translation: SIMD3<Float>(0.005, 0.1, 0), parent: nil)
            let rootNode = try makeSyntheticNode(
                index: baseIndex + 1, name: "StrandRoot", translation: SIMD3<Float>(0, 0.2, 0), parent: nil)
            let tipNode = try makeSyntheticNode(
                index: baseIndex + 2, name: "StrandTip", translation: SIMD3<Float>(0, -0.2, 0), parent: rootNode)
            anchorNode.updateWorldTransform()
            rootNode.updateWorldTransform()
            model.nodes.append(contentsOf: [anchorNode, rootNode, tipNode])

            var j0 = VRMSpringJoint(node: baseIndex + 1)
            j0.stiffness = 0.0
            j0.dragForce = 0.0
            j0.gravityPower = 0.0
            j0.hitRadius = 0.005
            let j1 = VRMSpringJoint(node: baseIndex + 2)

            var spring = VRMSpring(name: "Strand")
            spring.joints = [j0, j1]
            spring.colliderGroups = [0]

            var sb = VRMSpringBone()
            sb.colliders = [VRMCollider(node: baseIndex, shape: .sphere(offset: .zero, radius: 0.03))]
            sb.colliderGroups = [VRMColliderGroup(name: "SpanTest", colliders: [0])]
            sb.springs = [spring]
            model.springBone = sb

            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
            let system = try SpringBoneComputeSystem(device: device)
            system.quality = .ultra
            system.integrationMode = .vrm1Fixed60
            system.collisionPolicy = policy
            try system.populateSpringBoneData(model: model)

            // Enable segment-span contact on the link in `buffers.collisionAux`
            // (mirrors `VRMLoadingOptions(enableSpringBoneSegmentCollision: true)`).
            let buffers = try XCTUnwrap(model.springBoneBuffers)
            let aux = [
                SpringBoneCollisionAux(flags: SpringBoneCollisionAux.segmentContact),
                SpringBoneCollisionAux(flags: SpringBoneCollisionAux.segmentContact)
            ]
            XCTAssertTrue(buffers.updateCollisionAux(aux))

            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let currBuf = try XCTUnwrap(buffers.bonePosCurr)
            return currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)[1]
        }

        let tipStandard = try runSpanCheck(policy: .standard)
        let tipEnhanced = try runSpanCheck(policy: .enhanced)

        // Under .standard, segment-span aux is bypassed: endpoints are outside the sphere so tip stays at rest.
        XCTAssertLessThan(simd_distance(tipStandard, SIMD3<Float>(0, 0, 0)), 1e-4,
            "Fixed 60 Hz .standard must bypass segment-span aux when endpoints are outside authored colliders")
        // Under .enhanced, segment-span aux pushes the tip laterally in -X away from the sphere center.
        XCTAssertLessThan(tipEnhanced.x, -0.02,
            "Fixed 60 Hz .enhanced must apply segment-span aux deflection")
    }
}
