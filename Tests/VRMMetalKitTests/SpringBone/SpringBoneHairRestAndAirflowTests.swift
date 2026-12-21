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
import XCTest
import simd
@testable import VRMMetalKit

@MainActor
final class SpringBoneHairRestAndAirflowTests: XCTestCase {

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

    // MARK: - Synthetic Fixture Helpers

    private func wireSkeletonHierarchy(_ model: VRMModel) {
        if let gltfNodes = model.gltf?.nodes {
            for (parentIdx, gltfNode) in gltfNodes.enumerated() where parentIdx < model.nodes.count {
                let parentNode = model.nodes[parentIdx]
                for childIdx in gltfNode.children ?? [] where childIdx < model.nodes.count {
                    let childNode = model.nodes[childIdx]
                    childNode.parent = parentNode
                    if !parentNode.children.contains(where: { $0 === childNode }) {
                        parentNode.children.append(childNode)
                    }
                }
            }
        }
        model.updateNodeTransforms()
    }

    private func makeNode(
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

    private func makeRenderer(
        mode: VRMSpringBoneIntegrationMode = .vrm1Fixed60,
        policy: VRMSpringBoneCollisionPolicy = .automatic,
        dt: TimeInterval = 1.0 / 60.0
    ) -> VRMRenderer {
        var config = RendererConfig(synchronousSpringBone: true)
        config.sampleCount = 1
        config.strict = .off
        config.enableContactShadows = false
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.springBoneQuality = .ultra
        renderer.springBoneIntegrationMode = mode
        renderer.springBoneCollisionPolicy = policy
        renderer.simulationDeltaTime = dt
        return renderer
    }

    private func stepSync(_ renderer: VRMRenderer) throws {
        let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
        renderer.advanceSimulation(commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
    }

    private func stepAsync(_ renderer: VRMRenderer) async throws {
        let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
        renderer.advanceSimulation(commandBuffer: cb)
        let status: MTLCommandBufferStatus = await withCheckedContinuation { continuation in
            cb.addCompletedHandler { completed in
                continuation.resume(returning: completed.status)
            }
            cb.commit()
        }
        XCTAssertEqual(status, .completed)
    }

    private func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
        let t = simd_clamp((x - edge0) / (edge1 - edge0), 0, 1)
        return t * t * (3 - 2 * t)
    }

    /// Builds a humanoid avatar in a neutral arms-down standing pose with an
    /// authored shoulder sphere (`r = 0.042 m`), a coarser synthetic shoulder
    /// envelope (`r = 0.072 m`) and upper-arm capsule (`r = 0.044 m`), and a
    /// fitted front hair lock hanging in front of the right shoulder clearing
    /// the authored shoulder sphere at rest.
    private func buildFrontShoulderHairModel(
        excludeSynthetic: Bool = false
    ) throws -> (model: VRMModel, hairNodeIndices: [Int], rightUpperArmIdx: Int, headIdx: Int) {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        wireSkeletonHierarchy(model)
        let humanoid = try XCTUnwrap(model.humanoid)
        let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
        let rightUpperArmIdx = try XCTUnwrap(humanoid.getBoneNode(.rightUpperArm))
        let leftUpperArmIdx = try XCTUnwrap(humanoid.getBoneNode(.leftUpperArm))
        let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))

        // Neutral arms-down standing pose.
        model.nodes[leftUpperArmIdx].rotation = simd_quatf(angle: -70 * .pi / 180, axis: [0, 0, 1])
        model.nodes[leftUpperArmIdx].updateLocalMatrix()
        model.nodes[rightUpperArmIdx].rotation = simd_quatf(angle: 70 * .pi / 180, axis: [0, 0, 1])
        model.nodes[rightUpperArmIdx].updateLocalMatrix()
        model.updateNodeTransforms()

        let headNode = model.nodes[headIdx]
        let armNode = model.nodes[rightUpperArmIdx]
        let armWorld = armNode.worldPosition

        // Place a 5-joint fitted front hair lock hanging from the head down in front
        // of the right shoulder (+Z), clearing the authored 42 mm shoulder sphere
        // (distance >= 52 mm > 42 + 8 = 50 mm) while sitting inside the coarse
        // 72 mm synthetic shoulder sphere.
        let lockStartWorld = SIMD3<Float>(armWorld.x, headNode.worldPosition.y - 0.02, armWorld.z + 0.056)
        let invHead = simd_inverse(headNode.worldMatrix)
        let startLocal4 = invHead * SIMD4<Float>(lockStartWorld, 1)
        let startLocal = SIMD3<Float>(startLocal4.x, startLocal4.y, startLocal4.z)

        let baseIdx = model.nodes.count
        let segLen: Float = 0.052
        var hairIndices: [Int] = []
        var parent: VRMNode = headNode
        for i in 0..<5 {
            let t = i == 0 ? startLocal : SIMD3<Float>(0, -segLen, 0)
            let node = try makeNode(
                index: baseIdx + i,
                name: "FrontShoulderLock_\(i)",
                translation: t,
                parent: parent
            )
            model.nodes.append(node)
            hairIndices.append(node.index)
            parent = node
        }
        model.updateNodeTransforms()

        var sb = VRMSpringBone()
        // Authored colliders: right shoulder sphere (42 mm), head sphere (95 mm), upperChest sphere (80 mm).
        sb.colliders = [
            VRMCollider(node: rightUpperArmIdx, shape: .sphere(offset: .zero, radius: 0.042)),
            VRMCollider(node: headIdx, shape: .sphere(offset: SIMD3<Float>(0, 0.08, 0), radius: 0.095)),
            VRMCollider(node: upperChestIdx, shape: .sphere(offset: .zero, radius: 0.080)),
        ]
        sb.colliderGroups = [
            VRMColliderGroup(name: "Body", colliders: [0, 1, 2])
        ]

        // Synthetic colliders: coarse 72 mm shoulder sphere + upper-arm capsule + head sphere.
        let armLocalDown: SIMD3<Float> = {
            let lowerIdx = humanoid.getBoneNode(.rightLowerArm)
            if let lowerIdx {
                let dWorld = model.nodes[lowerIdx].worldPosition - armWorld
                let invArm = simd_inverse(armNode.worldMatrix)
                let d4 = invArm * SIMD4<Float>(dWorld, 0)
                return SIMD3<Float>(d4.x, d4.y, d4.z)
            }
            return SIMD3<Float>(-0.25, 0, 0)
        }()
        sb.syntheticColliders = [
            VRMCollider(node: rightUpperArmIdx, shape: .sphere(offset: .zero, radius: 0.072)),
            VRMCollider(node: rightUpperArmIdx, shape: .capsule(offset: .zero, radius: 0.044, tail: armLocalDown)),
            VRMCollider(node: headIdx, shape: .sphere(offset: SIMD3<Float>(0, 0.08, 0), radius: 0.095)),
        ]

        var spring = VRMSpring(name: "FrontShoulderLock")
        spring.colliderGroups = [0]
        spring.excludeSyntheticColliders = excludeSynthetic
        spring.joints = hairIndices.enumerated().map { (i, nodeIdx) in
            var j = VRMSpringJoint(node: nodeIdx)
            j.hitRadius = 0.008
            j.stiffness = 0.65
            j.dragForce = 0.45
            j.gravityPower = 0.15
            j.gravityDir = SIMD3<Float>(0, -1, 0)
            if i == hairIndices.count - 1 { j.hitRadius = 0.008 }
            return j
        }
        sb.springs = [spring]
        model.springBone = sb
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)
        return (model, hairIndices, rightUpperArmIdx, headIdx)
    }

    /// Builds the multi-chain locomotion airflow fixture:
    /// 1. Over-shoulder braid (11 joints, `center = upperChest`, drag `0.50 -> 0.23`,
    ///    gravity `0.10 -> 0.53`) hanging forward of the right shoulder (~`-16°`).
    /// 2. Longer centered ponytail (10 joints) hanging behind the head.
    /// 3. Independent low-drag (`0.10`) ribbon ends hanging behind the head.
    private func buildMaeveStyleLocomotionModel(
        braidUsesCenter: Bool = true
    ) throws -> (
        model: VRMModel,
        rootIdx: Int,
        headIdx: Int,
        rightUpperArmIdx: Int,
        braidIndices: [Int],
        ponytailIndices: [Int],
        ribbonIndices: [Int]
    ) {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        wireSkeletonHierarchy(model)
        let humanoid = try XCTUnwrap(model.humanoid)
        let hipsIdx = try XCTUnwrap(humanoid.getBoneNode(.hips))
        let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))
        let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
        let rightUpperArmIdx = try XCTUnwrap(humanoid.getBoneNode(.rightUpperArm))
        let leftUpperArmIdx = try XCTUnwrap(humanoid.getBoneNode(.leftUpperArm))

        // Neutral standing arms-down pose.
        model.nodes[leftUpperArmIdx].rotation = simd_quatf(angle: -72 * .pi / 180, axis: [0, 0, 1])
        model.nodes[leftUpperArmIdx].updateLocalMatrix()
        model.nodes[rightUpperArmIdx].rotation = simd_quatf(angle: 72 * .pi / 180, axis: [0, 0, 1])
        model.nodes[rightUpperArmIdx].updateLocalMatrix()
        model.updateNodeTransforms()

        let headNode = model.nodes[headIdx]
        let armWorld = model.nodes[rightUpperArmIdx].worldPosition
        let invHead = simd_inverse(headNode.worldMatrix)

        // 1. Over-shoulder braid: 11 joints (10 segments × 0.036 m = 0.36 m),
        //    slanted forward at -16° from vertical so it drapes in front of the right shoulder.
        let braidStartWorld = SIMD3<Float>(armWorld.x + 0.01, headNode.worldPosition.y - 0.01, armWorld.z + 0.065)
        let braidStartLocal4 = invHead * SIMD4<Float>(braidStartWorld, 1)
        let braidSegLen: Float = 0.036
        let forwardAngle: Float = 16.0 * .pi / 180.0
        let braidStep = SIMD3<Float>(0, -cos(forwardAngle) * braidSegLen, sin(forwardAngle) * braidSegLen)

        var braidIndices: [Int] = []
        var parent: VRMNode = headNode
        for i in 0..<11 {
            let t = i == 0 ? SIMD3<Float>(braidStartLocal4.x, braidStartLocal4.y, braidStartLocal4.z) : braidStep
            let node = try makeNode(index: model.nodes.count, name: "OverShoulderBraid_\(i)", translation: t, parent: parent)
            model.nodes.append(node)
            braidIndices.append(node.index)
            parent = node
        }

        // 2. Centered ponytail: 10 joints (9 segments × 0.050 m = 0.45 m) behind head (-Z).
        var ponytailIndices: [Int] = []
        parent = headNode
        for i in 0..<10 {
            let t = i == 0 ? SIMD3<Float>(0, 0.04, -0.10) : SIMD3<Float>(0, -0.050, -0.008)
            let node = try makeNode(index: model.nodes.count, name: "CenteredPonytail_\(i)", translation: t, parent: parent)
            model.nodes.append(node)
            ponytailIndices.append(node.index)
            parent = node
        }

        // 3. Independent low-drag ribbon ends: 6 joints (5 segments × 0.060 m = 0.30 m),
        //    dragForce = 0.10 (below the legacy 0.15..0.35 smoothstep gate).
        var ribbonIndices: [Int] = []
        parent = headNode
        for i in 0..<6 {
            let t = i == 0 ? SIMD3<Float>(0.025, 0.03, -0.105) : SIMD3<Float>(0, -0.060, -0.010)
            let node = try makeNode(index: model.nodes.count, name: "PonytailRibbon_\(i)", translation: t, parent: parent)
            model.nodes.append(node)
            ribbonIndices.append(node.index)
            parent = node
        }
        model.updateNodeTransforms()

        var sb = VRMSpringBone()
        // Authored right upper-arm shoulder sphere + chest sphere.
        sb.colliders = [
            VRMCollider(node: rightUpperArmIdx, shape: .sphere(offset: .zero, radius: 0.042)),
            VRMCollider(node: upperChestIdx, shape: .sphere(offset: .zero, radius: 0.085)),
            VRMCollider(node: headIdx, shape: .sphere(offset: SIMD3<Float>(0, 0.08, 0), radius: 0.095)),
        ]
        sb.colliderGroups = [
            VRMColliderGroup(name: "UpperBody", colliders: [0, 1, 2])
        ]

        var braidSpring = VRMSpring(name: "OverShoulderBraid")
        braidSpring.center = braidUsesCenter ? upperChestIdx : nil
        braidSpring.colliderGroups = [0]
        braidSpring.joints = braidIndices.enumerated().map { (i, nodeIdx) in
            let f = Float(i) / Float(max(1, braidIndices.count - 1))
            var j = VRMSpringJoint(node: nodeIdx)
            j.hitRadius = 0.014
            j.stiffness = 0.20
            j.dragForce = 0.50 + (0.23 - 0.50) * f
            j.gravityPower = 0.10 + (0.53 - 0.10) * f
            j.gravityDir = SIMD3<Float>(0, -1, 0)
            return j
        }

        var ponytailSpring = VRMSpring(name: "CenteredPonytail")
        ponytailSpring.colliderGroups = [0]
        ponytailSpring.joints = ponytailIndices.map { nodeIdx in
            var j = VRMSpringJoint(node: nodeIdx)
            j.hitRadius = 0.015
            j.stiffness = 0.15
            j.dragForce = 0.35
            j.gravityPower = 0.30
            j.gravityDir = SIMD3<Float>(0, -1, 0)
            return j
        }

        var ribbonSpring = VRMSpring(name: "PonytailRibbon")
        ribbonSpring.colliderGroups = [0]
        ribbonSpring.joints = ribbonIndices.map { nodeIdx in
            var j = VRMSpringJoint(node: nodeIdx)
            j.hitRadius = 0.008
            j.stiffness = 0.10
            j.dragForce = 0.10
            j.gravityPower = 0.15
            j.gravityDir = SIMD3<Float>(0, -1, 0)
            return j
        }

        sb.springs = [braidSpring, ponytailSpring, ribbonSpring]
        model.springBone = sb
        try model.initializeSpringBoneGPUSystem(device: device)

        // Root node driving root-translated motion (hips parent or hips itself).
        let rootIdx = model.nodes[hipsIdx].parent?.index ?? hipsIdx
        return (model, rootIdx, headIdx, rightUpperArmIdx, braidIndices, ponytailIndices, ribbonIndices)
    }

    private func chainTrailingAngleDeg(model: VRMModel, indices: [Int]) -> Float {
        let root = model.nodes[indices[0]].worldPosition
        let tip = model.nodes[indices[indices.count - 1]].worldPosition
        let v = tip - root
        // Positive angle means trailing behind (-Z); negative means draping forward (+Z).
        return atan2(-v.z, max(1e-5, -v.y)) * 180.0 / .pi
    }

    // MARK: - Fitted Hair Rest Silhouette & Warm-up Diagnostics

    func testFittedFrontHairPreservesRestSilhouetteAndSweptProtection() throws {
        // 1. Compare pre-physics, step 1, and settled under `.automatic` (enhanced),
        //    `.standard`, and `excludeSyntheticColliders = true`.
        func runRestCheck(
            policy: VRMSpringBoneCollisionPolicy,
            excludeSynthetic: Bool
        ) throws -> (
            restTip: SIMD3<Float>,
            step1Tip: SIMD3<Float>,
            settledTip: SIMD3<Float>,
            step1Trace: [VRMSpringBoneReferenceSegmentTrace]
        ) {
            let (model, hairIndices, _, _) = try buildFrontShoulderHairModel(excludeSynthetic: excludeSynthetic)
            let restTip = model.nodes[hairIndices.last!].worldPosition

            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: policy)
            renderer.captureSpringBoneReferenceTrace = true
            renderer.loadModelWithoutWarmup(model)

            try stepSync(renderer)
            let step1Tip = model.nodes[hairIndices.last!].worldPosition
            let step1Trace = renderer.latestSpringBoneReferenceTrace

            for _ in 0..<29 {
                try stepSync(renderer)
            }
            let settledTip = model.nodes[hairIndices.last!].worldPosition
            return (restTip, step1Tip, settledTip, step1Trace)
        }

        let enh = try runRestCheck(policy: .automatic, excludeSynthetic: false)
        let std = try runRestCheck(policy: .standard, excludeSynthetic: false)
        let excl = try runRestCheck(policy: .automatic, excludeSynthetic: true)

        XCTAssertEqual(simd_distance(excl.step1Tip, std.step1Tip), 0, accuracy: 1e-4,
                       "excludeSyntheticColliders must match standard on step 1")
        XCTAssertEqual(simd_distance(excl.settledTip, std.settledTip), 0, accuracy: 1e-4,
                       "excludeSyntheticColliders must match standard after settling")

        let step1DeltaFromStd = simd_distance(enh.step1Tip, std.step1Tip)
        let settledDeltaFromStd = simd_distance(enh.settledTip, std.settledTip)
        XCTAssertLessThan(step1DeltaFromStd, 0.002,
                          "Fitted front shoulder hair must not be pushed outward on frame 1 (delta=\(step1DeltaFromStd * 1000) mm)")
        XCTAssertLessThan(settledDeltaFromStd, 0.003,
                          "Fitted front shoulder hair must preserve resting silhouette after settling (delta=\(settledDeltaFromStd * 1000) mm)")

        // Trace metadata carries the chain name.
        XCTAssertFalse(enh.step1Trace.isEmpty)
        XCTAssertEqual(enh.step1Trace.first?.chainName, "FrontShoulderLock")

        // 2. Dynamic movement: head turns, running with backward airflow, return to rest.
        let (dynModel, dynHair, rightArmIdx, headIdx) = try buildFrontShoulderHairModel(excludeSynthetic: false)
        let dynRenderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
        dynRenderer.loadModel(dynModel)
        let initialSettledTip = dynModel.nodes[dynHair.last!].worldPosition

        // Head turns left and right.
        for f in 0..<60 {
            let yaw = Float(sin(Double(f) / 60.0 * 2.0 * .pi)) * (30.0 * .pi / 180.0)
            dynModel.nodes[headIdx].rotation = simd_quatf(angle: yaw, axis: [0, 1, 0])
            dynModel.nodes[headIdx].updateLocalMatrix()
            dynModel.updateNodeTransforms()
            try stepSync(dynRenderer)
        }
        dynModel.nodes[headIdx].rotation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        dynModel.nodes[headIdx].updateLocalMatrix()
        dynModel.updateNodeTransforms()

        // Run forward (+Z at 4.1 m/s) producing backward relative airflow, then return to rest.
        var maxBackwardZ: Float = 0
        for _ in 0..<60 {
            dynRenderer.characterVelocity = SIMD3<Float>(0, 0, 4.1)
            try stepSync(dynRenderer)
            let tip = dynModel.nodes[dynHair.last!].worldPosition
            maxBackwardZ = max(maxBackwardZ, initialSettledTip.z - tip.z)
            // Keep clear of head and right shoulder solid cores during movement.
            let armCenter = dynModel.nodes[rightArmIdx].worldPosition
            XCTAssertGreaterThanOrEqual(simd_distance(tip, armCenter), 0.040,
                                        "Hair lock must remain clear of authored shoulder surface during airflow")
        }
        XCTAssertGreaterThan(maxBackwardZ, 0.015, "Running forward should trail front hair backward")

        dynRenderer.characterVelocity = .zero
        for _ in 0..<90 {
            try stepSync(dynRenderer)
        }
        let recoveredTip = dynModel.nodes[dynHair.last!].worldPosition
        XCTAssertLessThan(simd_distance(recoveredTip, initialSettledTip), 0.008,
                          "Front hair lock should return to resting silhouette after stopping")

        // 3. Swept limb protection during fast single-tick arm crossing starting right
        //    from the fitted resting boundary: a 220 mm front strand rests at d = 56 mm
        //    (clearing the authored 42 mm shoulder sphere, rest-capped inside the 72 mm
        //    synthetic sphere). Moving the shoulder +120 mm along +Z in a single tick
        //    crosses completely past the resting strand (beyond discrete range) while
        //    remaining reachable on the +Z entry hemisphere.
        func measureSingleTickArmCrossing(excludeSynthetic: Bool) throws -> (lockZMinusArmZ: Float, dist: Float) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            wireSkeletonHierarchy(model)
            let humanoid = try XCTUnwrap(model.humanoid)
            let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
            let armIdx = try XCTUnwrap(humanoid.getBoneNode(.rightUpperArm))
            let headNode = model.nodes[headIdx]
            let armPos = model.nodes[armIdx].worldPosition

            let rootWorld = SIMD3<Float>(armPos.x, armPos.y + 0.22, armPos.z + 0.056)
            let invHead = simd_inverse(headNode.worldMatrix)
            let rootLocal4 = invHead * SIMD4<Float>(rootWorld, 1)
            let n0 = try makeNode(index: model.nodes.count, name: "CrossRoot",
                                  translation: SIMD3<Float>(rootLocal4.x, rootLocal4.y, rootLocal4.z), parent: headNode)
            model.nodes.append(n0)
            let n1 = try makeNode(index: model.nodes.count, name: "CrossTip",
                                  translation: SIMD3<Float>(0, -0.22, 0), parent: n0)
            model.nodes.append(n1)
            model.updateNodeTransforms()

            var sb = VRMSpringBone()
            sb.colliders = [VRMCollider(node: armIdx, shape: .sphere(offset: .zero, radius: 0.042))]
            sb.colliderGroups = [VRMColliderGroup(name: "Shoulder", colliders: [0])]
            sb.syntheticColliders = [VRMCollider(node: armIdx, shape: .sphere(offset: .zero, radius: 0.072))]
            var j0 = VRMSpringJoint(node: n0.index)
            j0.hitRadius = 0.008
            j0.stiffness = 0.5
            j0.dragForce = 0.4
            var sp = VRMSpring(name: "FittedCrossLock")
            sp.colliderGroups = [0]
            sp.excludeSyntheticColliders = excludeSynthetic
            sp.joints = [j0, VRMSpringJoint(node: n1.index)]
            sb.springs = [sp]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            let r = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            r.loadModel(model)

            // Single-tick crossing: shoulder jumps +120 mm along +Z across the fitted lock
            // (lock at +56 mm; after jump arm is at +120 mm, 64 mm past the lock, outside
            // the 42+8=50 mm authored discrete sphere).
            model.nodes[armIdx].translation.z += 0.12
            model.nodes[armIdx].updateLocalMatrix()
            model.updateNodeTransforms()
            try stepSync(r)

            let newArmPos = model.nodes[armIdx].worldPosition
            let tipPos = model.nodes[n1.index].worldPosition
            return (tipPos.z - newArmPos.z, simd_distance(tipPos, newArmPos))
        }

        let crossEnh = try measureSingleTickArmCrossing(excludeSynthetic: false)
        let crossExcl = try measureSingleTickArmCrossing(excludeSynthetic: true)
        XCTAssertGreaterThan(crossEnh.lockZMinusArmZ, 0.045,
                             "Single-tick fast shoulder sweep from fitted rest boundary must keep lock on +Z entry hemisphere")
        XCTAssertLessThan(crossExcl.lockZMinusArmZ, -0.05,
                          "Excluding synthetic colliders must fail to catch the single-tick crossing (control)")
        XCTAssertGreaterThan(crossEnh.dist, 0.054)
    }

    func testWarmupDisplacementExposesColliderAndChainDiagnostics() throws {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        wireSkeletonHierarchy(model)
        let humanoid = try XCTUnwrap(model.humanoid)
        let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
        let rightUpperArmIdx = try XCTUnwrap(humanoid.getBoneNode(.rightUpperArm))
        model.updateNodeTransforms()

        let headNode = model.nodes[headIdx]
        let armPos = model.nodes[rightUpperArmIdx].worldPosition
        let invHead = simd_inverse(headNode.worldMatrix)
        let rootWorld = SIMD3<Float>(armPos.x, armPos.y + 0.06, armPos.z + 0.01)
        let rootLocal4 = invHead * SIMD4<Float>(rootWorld, 1)

        let n0 = try makeNode(
            index: model.nodes.count,
            name: "OverlapLock_0",
            translation: SIMD3<Float>(rootLocal4.x, rootLocal4.y, rootLocal4.z),
            parent: headNode
        )
        model.nodes.append(n0)
        let n1 = try makeNode(
            index: model.nodes.count,
            name: "OverlapLock_1",
            translation: SIMD3<Float>(0, -0.06, 0),
            parent: n0
        )
        model.nodes.append(n1)
        model.updateNodeTransforms()

        // Synthetic sphere directly overlapping n1; no authored colliders on the chain.
        var sb = VRMSpringBone()
        sb.syntheticColliders = [
            VRMCollider(node: rightUpperArmIdx, shape: .sphere(offset: .zero, radius: 0.075))
        ]
        var spring = VRMSpring(name: "ShoulderOverlapHair")
        var j0 = VRMSpringJoint(node: n0.index)
        j0.stiffness = 0.5
        j0.dragForce = 0.4
        j0.hitRadius = 0.01
        spring.joints = [j0, VRMSpringJoint(node: n1.index)]
        sb.springs = [spring]
        model.springBone = sb
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

        let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
        renderer.loadModel(model)

        let reports = renderer.latestSpringBoneWarmupDisplacements
        let report = try XCTUnwrap(reports.first(where: { $0.chainName == "ShoulderOverlapHair" }),
                                   "Significant synthetic warm-up displacement must be exposed")
        XCTAssertEqual(report.chainIndex, 0)
        XCTAssertTrue(report.sourceIsHost)
        XCTAssertGreaterThan(report.firstStepDisplacement, 0.005)
        XCTAssertGreaterThan(report.settledDisplacement, 0.005)

        let contact = try XCTUnwrap(report.primaryBodyContact,
                                    "Warm-up displacement report must identify the responsible synthetic collider")
        XCTAssertEqual(contact.colliderIndex, 0)
        XCTAssertEqual(contact.colliderNodeName, model.nodes[rightUpperArmIdx].name)
        XCTAssertEqual(contact.colliderShape, .sphere)
        XCTAssertEqual(try XCTUnwrap(contact.colliderRadius), 0.075, accuracy: 1e-4)
        XCTAssertGreaterThan(contact.correctionDistance, 0.005)

        // Reloading with excludeSyntheticColliders clears synthetic warm-up displacement.
        model.springBone?.springs[0].excludeSyntheticColliders = true
        renderer.loadModel(model)
        let afterExclude = renderer.latestSpringBoneWarmupDisplacements.first(where: { $0.chainName == "ShoulderOverlapHair" })
        XCTAssertNil(afterExclude?.primaryBodyContact,
                     "Excluded chain must not report synthetic warm-up body contacts")
    }

    func testWearableHairCosmeticExcludeSyntheticCollidersOverride() throws {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        wireSkeletonHierarchy(model)
        let humanoid = try XCTUnwrap(model.humanoid)
        let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
        model.updateNodeTransforms()

        // Host carries one authored collider on head (near FrontLock) and one overlapping
        // synthetic sphere on upperChest covering both wearable hair locks.
        let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))
        let headNode = model.nodes[headIdx]
        let chestNode = model.nodes[upperChestIdx]
        let authoredOffset = SIMD3<Float>(0.05, -0.08, 0.04)
        let synthWorldTarget = headNode.worldPosition + SIMD3<Float>(0.0, -0.08, 0.03)
        let synthOffset4 = simd_inverse(chestNode.worldMatrix) * SIMD4<Float>(synthWorldTarget, 1)
        let synthOffset = SIMD3<Float>(synthOffset4.x, synthOffset4.y, synthOffset4.z)
        var hostSB = VRMSpringBone()
        hostSB.colliders = [
            VRMCollider(node: headIdx, shape: .sphere(offset: authoredOffset, radius: 0.035))
        ]
        hostSB.colliderGroups = [
            VRMColliderGroup(name: "HostHead", colliders: [0])
        ]
        hostSB.syntheticColliders = [
            VRMCollider(node: upperChestIdx, shape: .sphere(offset: synthOffset, radius: 0.075))
        ]
        model.springBone = hostSB
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

        // Wearable hair cosmetic with two locks: FrontLock (will be excluded) and BackLock (stays protected).
        let f0 = VRMNode(index: 0, name: "FrontLock_0", translation: SIMD3<Float>(0.02, 0, 0.05))
        let f1 = VRMNode(index: 1, name: "FrontLock_1", translation: SIMD3<Float>(0, -0.08, 0))
        f1.setParentOffline(f0); f0.children.append(f1)

        let b0 = VRMNode(index: 2, name: "BackLock_0", translation: SIMD3<Float>(-0.02, 0, 0.05))
        let b1 = VRMNode(index: 3, name: "BackLock_1", translation: SIMD3<Float>(0, -0.08, 0))
        b1.setParentOffline(b0); b0.children.append(b1)

        func makeLockSpring(name: String, rIdx: Int, tIdx: Int) -> VRMSpring {
            var j0 = VRMSpringJoint(node: rIdx)
            j0.stiffness = 0.5
            j0.dragForce = 0.4
            j0.hitRadius = 0.01
            var sp = VRMSpring(name: name)
            sp.joints = [j0, VRMSpringJoint(node: tIdx)]
            return sp
        }
        var cSB = VRMSpringBone()
        cSB.springs = [
            makeLockSpring(name: "FrontLock", rIdx: 0, tIdx: 1),
            makeLockSpring(name: "BackLock", rIdx: 2, tIdx: 3),
        ]
        let cosmetic = VRMCosmeticAsset(
            name: "WearableHair",
            specVersion: .v1_0,
            nodes: [f0, f1, b0, b1],
            meshes: [], materials: [], textures: [], skins: [],
            rootNodeIndices: [0, 2],
            humanoid: nil,
            springBone: cSB,
            faceLandmarks: nil,
            pbrFallbackMaterialIndices: [],
            estimatedBufferBytes: 1024
        )
        let handle = try model.attach(
            cosmetic,
            to: .head,
            options: VRMAttachmentOptions(colliderBinding: .allHostColliders)
        )

        // Exclude only "FrontLock" before loadModel / warmupPhysics and verify revision advances by 1
        // on a mutating edit and 0 on a no-op.
        let revBeforeExclude = model.springBoneRevision
        let updatedCount = model.setSpringBoneExcludeSyntheticColliders(true, for: handle, springNamed: "FrontLock")
        XCTAssertEqual(updatedCount, 1)
        XCTAssertEqual(model.springBoneRevision, revBeforeExclude + 1,
                       "Mutating setSpringBoneExcludeSyntheticColliders must advance springBoneRevision by 1")
        let noopCount = model.setSpringBoneExcludeSyntheticColliders(true, for: handle, springNamed: "FrontLock")
        XCTAssertEqual(noopCount, 1)
        XCTAssertEqual(model.springBoneRevision, revBeforeExclude + 1,
                       "No-op setSpringBoneExcludeSyntheticColliders must not bump springBoneRevision")

        // Also exercise updateSpringBone(for:_:) to set a per-chain windScale.
        let revBeforeUpdate = model.springBoneRevision
        let mutated = model.updateSpringBone(for: handle) { sb in
            sb.springs[1].windScale = 0.5
        }
        XCTAssertTrue(mutated)
        XCTAssertEqual(model.springBoneRevision, revBeforeUpdate + 1,
                       "updateSpringBone must advance springBoneRevision by exactly 1")
        let instance = try XCTUnwrap(model.attachments.first(where: { $0.handle == handle }))
        XCTAssertTrue(instance.springBone?.springs[0].excludeSyntheticColliders ?? false)
        XCTAssertFalse(instance.springBone?.springs[1].excludeSyntheticColliders ?? true)
        XCTAssertEqual(instance.springBone?.springs[1].windScale, 0.5)

        let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
        renderer.captureSpringBoneReferenceTrace = true
        renderer.loadModel(model)

        let headRot = SpringBoneBoneGeometry.upperLeft3x3(headNode.worldMatrix)
        let chestRot = SpringBoneBoneGeometry.upperLeft3x3(chestNode.worldMatrix)
        let synthCenter = chestNode.worldPosition + chestRot * synthOffset
        let authoredCenter = headNode.worldPosition + headRot * authoredOffset

        let frontTip = instance.nodes[1].worldPosition
        let backTip = instance.nodes[3].worldPosition

        // BackLock stays pushed outside the host synthetic sphere (r = 75 mm + 10 mm hitRadius = 85 mm).
        XCTAssertGreaterThanOrEqual(simd_distance(backTip, synthCenter), 0.082,
                                    "Non-excluded wearable lock must retain host synthetic protection")
        // FrontLock skips the host synthetic sphere (stays inside 75 mm) while still obeying the
        // authored host sphere (r = 35 mm + 10 mm hitRadius = 45 mm).
        XCTAssertLessThan(simd_distance(frontTip, synthCenter), 0.068,
                          "Excluded wearable lock must skip host synthetic colliders")
        XCTAssertGreaterThanOrEqual(simd_distance(frontTip, authoredCenter), 0.043,
                                    "Excluded wearable lock must still collide with authored host colliders")

        // Warm-up displacement report lists BackLock as non-host with synthetic contact, not FrontLock.
        let backReport = renderer.latestSpringBoneWarmupDisplacements.first(where: { $0.chainName == "BackLock" })
        XCTAssertNotNil(backReport?.primaryBodyContact)
        XCTAssertEqual(backReport?.sourceIsHost, false)
        let frontReport = renderer.latestSpringBoneWarmupDisplacements.first(where: { $0.chainName == "FrontLock" })
        XCTAssertNil(frontReport?.primaryBodyContact)
    }

    func testRealAvatarFrontShoulderLocksPreserveRestSilhouette() async throws {
        let path = getTestModelPath("AvatarSample_H_1.0.vrm")
        guard FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("AvatarSample_H_1.0.vrm fixture not present")
        }

        func runNeutralStep1(policy: VRMSpringBoneCollisionPolicy) async throws -> [VRMSpringBoneReferenceSegmentTrace] {
            let model = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device)
            if let l = model.humanoid?.getBoneNode(.leftUpperArm).flatMap({ model.nodes[safe: $0] }) {
                l.rotation = simd_quatf(angle: -70 * .pi / 180, axis: [0, 0, 1]) * l.initialRotation
                l.updateLocalMatrix()
            }
            if let r = model.humanoid?.getBoneNode(.rightUpperArm).flatMap({ model.nodes[safe: $0] }) {
                r.rotation = simd_quatf(angle: 70 * .pi / 180, axis: [0, 0, 1]) * r.initialRotation
                r.updateLocalMatrix()
            }
            model.updateNodeTransforms()

            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: policy)
            renderer.captureSpringBoneReferenceTrace = true
            renderer.loadModelWithoutWarmup(model)
            try await stepAsync(renderer)
            return renderer.latestSpringBoneReferenceTrace
        }

        let enhTrace = try await runNeutralStep1(policy: .automatic)
        let hairSegments = enhTrace.filter { ($0.chainName ?? "").lowercased().contains("hair") }
        XCTAssertFalse(hairSegments.isEmpty, "AvatarSample_H must report hair trace segments")
        let shoulderContacts = hairSegments.flatMap { seg -> [VRMSpringBoneBodyContactTrace] in
            seg.bodyContacts.filter { c in
                (c.colliderNodeName ?? "").contains("UpperArm") && c.correctionDistance > 0.002
            }
        }
        XCTAssertTrue(shoulderContacts.isEmpty,
                      "AvatarSample_H fitted hair locks should not receive upper-arm synthetic pushouts on frame 1 at rest: \(shoulderContacts)")
    }

    // MARK: - Locomotion Airflow & Inertia

    func testMaeveStyleLocomotionClip1xAnd2xPlayback() throws {
        struct ClipMetrics {
            var walkMaxBraidAngleDeg: Float = -.greatestFiniteMagnitude
            var walkMinShoulderClearance: Float = .greatestFiniteMagnitude
            var runMeanBraidAngleDeg: Float = 0
            var runMinBraidAngleDeg: Float = .greatestFiniteMagnitude
            var runMaxBraidAngleDeg: Float = -.greatestFiniteMagnitude
            var runMeanPonytailAngleDeg: Float = 0
            var runMeanRibbonAngleDeg: Float = 0
            var restBraidTip: SIMD3<Float> = .zero
            var settledBraidTip: SIMD3<Float> = .zero
            var restPonytailTip: SIMD3<Float> = .zero
            var settledPonytailTip: SIMD3<Float> = .zero
            var restRibbonTip: SIMD3<Float> = .zero
            var settledRibbonTip: SIMD3<Float> = .zero
            var finalRibbonTip: SIMD3<Float> = .zero
        }

        func runClip(playbackSpeed: Double) throws -> ClipMetrics {
            let (model, _, headIdx, rightArmIdx, braidIdx, ponytailIdx, ribbonIdx) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
            let frameDt = playbackSpeed / 60.0
            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic, dt: frameDt)
            renderer.loadModel(model)

            var m = ClipMetrics()
            m.restBraidTip = model.nodes[braidIdx.last!].worldPosition
            m.restPonytailTip = model.nodes[ponytailIdx.last!].worldPosition
            m.restRibbonTip = model.nodes[ribbonIdx.last!].worldPosition

            let totalDuration: Double = 15.0
            let totalFrames = Int((totalDuration / frameDt).rounded())
            var runBraidSum: Float = 0
            var runPonytailSum: Float = 0
            var runRibbonSum: Float = 0
            var runSamples: Int = 0

            for frame in 1...totalFrames {
                let t = Float(Double(frame) * frameDt)

                // 0..5 s: head turns.
                let headYaw: Float
                if t < 5.0 {
                    headYaw = sin(t * 2.0 * .pi / 2.5) * (25.0 * .pi / 180.0)
                } else {
                    headYaw = 0
                }
                model.nodes[headIdx].rotation = simd_quatf(angle: headYaw, axis: [0, 1, 0])
                model.nodes[headIdx].updateLocalMatrix()
                model.updateNodeTransforms()

                // Idle -> walk -> run -> decelerate speed profile.
                let speed: Float
                if t < 5.0 {
                    speed = 0
                } else if t < 5.52 {
                    speed = 1.3 * smoothstep(5.0, 5.52, t)
                } else if t < 9.64 {
                    speed = 1.3
                } else if t < 10.34 {
                    speed = 1.3 + (4.1 - 1.3) * smoothstep(9.64, 10.34, t)
                } else if t < 13.38 {
                    speed = 4.1
                } else if t < 14.06 {
                    speed = 4.1 * (1.0 - smoothstep(13.38, 14.06, t))
                } else {
                    speed = 0
                }

                renderer.characterVelocity = SIMD3<Float>(0, 0, speed)
                try stepSync(renderer)

                let braidAngle = chainTrailingAngleDeg(model: model, indices: braidIdx)
                let ponytailAngle = chainTrailingAngleDeg(model: model, indices: ponytailIdx)
                let ribbonAngle = chainTrailingAngleDeg(model: model, indices: ribbonIdx)

                if t >= 6.0 && t <= 9.5 {
                    m.walkMaxBraidAngleDeg = max(m.walkMaxBraidAngleDeg, braidAngle)
                    let armPos = model.nodes[rightArmIdx].worldPosition
                    for bi in braidIdx.dropFirst() {
                        let d = simd_distance(model.nodes[bi].worldPosition, armPos) - (0.042 + 0.014)
                        m.walkMinShoulderClearance = min(m.walkMinShoulderClearance, d)
                    }
                } else if t >= 11.0 && t <= 13.3 {
                    runBraidSum += braidAngle
                    runPonytailSum += ponytailAngle
                    runRibbonSum += ribbonAngle
                    runSamples += 1
                    m.runMinBraidAngleDeg = min(m.runMinBraidAngleDeg, braidAngle)
                    m.runMaxBraidAngleDeg = max(m.runMaxBraidAngleDeg, braidAngle)
                }
            }

            if runSamples > 0 {
                m.runMeanBraidAngleDeg = runBraidSum / Float(runSamples)
                m.runMeanPonytailAngleDeg = runPonytailSum / Float(runSamples)
                m.runMeanRibbonAngleDeg = runRibbonSum / Float(runSamples)
            }
            m.settledBraidTip = model.nodes[braidIdx.last!].worldPosition
            m.settledPonytailTip = model.nodes[ponytailIdx.last!].worldPosition
            m.settledRibbonTip = model.nodes[ribbonIdx.last!].worldPosition
            // Additional stationary settle confirms low-drag ribbons fully converge.
            let extraSettleFrames = Int((1.5 / frameDt).rounded())
            for _ in 0..<extraSettleFrames {
                renderer.characterVelocity = .zero
                try stepSync(renderer)
            }
            m.finalRibbonTip = model.nodes[ribbonIdx.last!].worldPosition
            return m
        }

        for speed in [1.0, 2.0] {
            let m = try runClip(playbackSpeed: speed)
            let tag = "\(Int(speed))x playback"

            // Walk phase: braid stays clear of the shoulder and stays forward (does not get swept back across arm).
            XCTAssertGreaterThanOrEqual(m.walkMinShoulderClearance, -0.003,
                                        "\(tag): over-shoulder braid must stay clear of shoulder during walk")
            XCTAssertLessThan(m.walkMaxBraidAngleDeg, 5.0,
                              "\(tag): walk airflow must remain gentle so over-shoulder braid stays forward (got \(m.walkMaxBraidAngleDeg)°)")

            // Run phase: braid, ponytail, and low-drag ribbon ends all trail clearly backward.
            XCTAssertGreaterThan(m.runMeanBraidAngleDeg, 20.0,
                                 "\(tag): over-shoulder braid must trail clearly during 4.1 m/s run")
            XCTAssertLessThan(m.runMeanBraidAngleDeg, 72.0,
                              "\(tag): over-shoulder braid must not be pinned flat during 4.1 m/s run")
            XCTAssertGreaterThan(m.runMaxBraidAngleDeg - m.runMinBraidAngleDeg, 1.5,
                                 "\(tag): steady run airflow must remain lively rather than rigidly pinned")
            XCTAssertGreaterThan(m.runMeanPonytailAngleDeg, 25.0,
                                 "\(tag): centered ponytail must trail backward during run")
            XCTAssertGreaterThan(m.runMeanRibbonAngleDeg, 35.0,
                                 "\(tag): low-drag (0.10) ribbon ends must catch airflow without legacy drag gate")
            XCTAssertGreaterThan(m.runMeanRibbonAngleDeg, m.runMeanBraidAngleDeg + 5.0,
                                 "\(tag): lighter ribbon ends should trail higher than heavier over-shoulder braid")

            // Settling after braking: all chains recover to their authored resting pose.
            XCTAssertLessThan(simd_distance(m.settledBraidTip, m.restBraidTip), 0.025,
                              "\(tag): over-shoulder braid must restore resting pose after braking")
            XCTAssertLessThan(simd_distance(m.settledPonytailTip, m.restPonytailTip), 0.025,
                              "\(tag): centered ponytail must restore resting pose after braking")
            XCTAssertLessThan(simd_distance(m.settledRibbonTip, m.restRibbonTip), 0.045,
                              "\(tag): low-drag ribbon ends must swing back near rest within 1s of braking")
            XCTAssertLessThan(simd_distance(m.finalRibbonTip, m.restRibbonTip), 0.010,
                              "\(tag): low-drag ribbon ends must fully converge to rest pose")
        }
    }

    func testLocomotionAirflowInPlaceRootTranslatedDirectionChangeAndNoDoubleCount() throws {
        // 1. Chain WITHOUT center node: root-translated + characterVelocity must NOT double-count
        //    root travel (matches root-only with characterVelocity == .zero).
        func runNoCenterRootMotion(setCharacterVelocity: Bool) throws -> Float {
            let (model, rootIdx, _, _, _, ponytailIdx, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: false)
            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.loadModel(model)

            let speed: Float = 4.1
            let dt: Float = 1.0 / 60.0
            for frame in 1...90 {
                model.nodes[rootIdx].translation.z = speed * dt * Float(frame)
                model.nodes[rootIdx].updateLocalMatrix()
                model.updateNodeTransforms()
                renderer.characterVelocity = setCharacterVelocity ? SIMD3<Float>(0, 0, speed) : .zero
                try stepSync(renderer)
            }
            return chainTrailingAngleDeg(model: model, indices: ponytailIdx)
        }

        let rootOnlyAngle = try runNoCenterRootMotion(setCharacterVelocity: false)
        let rootPlusVelAngle = try runNoCenterRootMotion(setCharacterVelocity: true)
        XCTAssertEqual(rootPlusVelAngle, rootOnlyAngle, accuracy: 0.25,
                       "Non-center chain must not double-count root translation when characterVelocity matches root travel")

        // 2. Chain WITH center node (`center = upperChest`): root-translated + characterVelocity
        //    must match in-place + characterVelocity (center space cancels world travel, so locomotion
        //    airflow still drives the braid identically).
        func runCenteredBraid(translateRoot: Bool) throws -> Float {
            let (model, rootIdx, _, _, braidIdx, _, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.loadModel(model)

            let speed: Float = 4.1
            let dt: Float = 1.0 / 60.0
            for frame in 1...120 {
                if translateRoot {
                    model.nodes[rootIdx].translation.z = speed * dt * Float(frame)
                    model.nodes[rootIdx].updateLocalMatrix()
                    model.updateNodeTransforms()
                }
                renderer.characterVelocity = SIMD3<Float>(0, 0, speed)
                try stepSync(renderer)
            }
            return chainTrailingAngleDeg(model: model, indices: braidIdx)
        }

        let inPlaceCenterAngle = try runCenteredBraid(translateRoot: false)
        let rootTranslatedCenterAngle = try runCenteredBraid(translateRoot: true)
        XCTAssertGreaterThan(inPlaceCenterAngle, 20.0)
        XCTAssertEqual(rootTranslatedCenterAngle, inPlaceCenterAngle, accuracy: 0.5,
                       "Center-space chain must receive identical locomotion airflow whether in-place or root-translated")

        // 3. Direction change (+Z run -> +X turn): hair shifts from trailing -Z to trailing -X.
        let (turnModel, _, _, _, _, ponytailIdx, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
        let turnRenderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
        turnRenderer.loadModel(turnModel)

        for _ in 0..<90 {
            turnRenderer.characterVelocity = SIMD3<Float>(0, 0, 4.1)
            try stepSync(turnRenderer)
        }
        let zRunOffset = turnModel.nodes[ponytailIdx.last!].worldPosition - turnModel.nodes[ponytailIdx[0]].worldPosition
        XCTAssertLessThan(zRunOffset.z, -0.15, "Running along +Z should trail ponytail along -Z")

        for _ in 0..<120 {
            turnRenderer.characterVelocity = SIMD3<Float>(4.1, 0, 0)
            try stepSync(turnRenderer)
        }
        let xRunOffset = turnModel.nodes[ponytailIdx.last!].worldPosition - turnModel.nodes[ponytailIdx[0]].worldPosition
        XCTAssertLessThan(xRunOffset.x, -0.15, "Turning to run along +X should trail ponytail along -X")
        XCTAssertGreaterThan(xRunOffset.z, zRunOffset.z + 0.08, "Trailing along -Z should relax after turning to +X")
    }

    func testAirflowModesWindScaleAmbientWindAndReferenceParity() throws {
        // 1. `.disabled` suppresses steady-speed airflow while retaining acceleration inertia
        //    and allowing host wind to drive chains cleanly.
        let (modelDis, _, _, _, braidDis, _, ribbonDis) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
        let rendererDis = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
        rendererDis.springBoneLocomotionAirflowMode = .disabled
        rendererDis.loadModel(modelDis)
        let restBraidZ = modelDis.nodes[braidDis.last!].worldPosition.z

        // Sudden acceleration generates a transient inertial kick even when airflow is `.disabled`.
        rendererDis.characterVelocity = SIMD3<Float>(0, 0, 4.1)
        for _ in 0..<5 { try stepSync(rendererDis) }
        let afterAccelZ = modelDis.nodes[braidDis.last!].worldPosition.z
        XCTAssertLessThan(afterAccelZ, restBraidZ - 0.005,
                          "Acceleration inertia should still respond when locomotion airflow is .disabled")

        // Holding steady speed with `.disabled` settles back to rest (no steady-state airflow).
        for _ in 0..<120 { try stepSync(rendererDis) }
        let steadyDisabledZ = modelDis.nodes[braidDis.last!].worldPosition.z
        XCTAssertEqual(steadyDisabledZ, restBraidZ, accuracy: 0.015,
                       "Steady speed with .disabled airflow must settle back near rest without steady drag")

        // 2. Ambient wind superposes with locomotion airflow.
        let (modelAmb, _, _, _, _, ponytailAmb, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
        let rendererAmb = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
        rendererAmb.loadModel(modelAmb)
        rendererAmb.characterVelocity = SIMD3<Float>(0, 0, 3.0)
        modelAmb.springBoneGlobalParams?.windDirection = SIMD3<Float>(1, 0, 0)
        modelAmb.springBoneGlobalParams?.windAmplitude = 1.5
        modelAmb.springBoneGlobalParams?.windFrequency = 2.0
        for frame in 0..<90 {
            modelAmb.springBoneGlobalParams?.windPhase = Float(frame) / 60.0
            try stepSync(rendererAmb)
        }
        let ambOffset = modelAmb.nodes[ponytailAmb.last!].worldPosition - modelAmb.nodes[ponytailAmb[0]].worldPosition
        XCTAssertLessThan(ambOffset.z, -0.10, "Locomotion along +Z must push ponytail toward -Z")
        XCTAssertGreaterThan(ambOffset.x, 0.08, "Ambient +X wind must superpose laterally with locomotion airflow")

        // 3. Per-spring `windScale`: setting `windScale = 0` shields a chain from both wind and airflow,
        //    while `.custom(...)` scales airflow force deterministically.
        let (modelScale, _, _, _, braidScale, ponytailScale, ribbonScale) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
        modelScale.springBone?.springs[0].windScale = 0 // braid shielded
        modelScale.springBone?.springs[2].windScale = 1.5 // low-drag ribbon boosted
        let rendererScale = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
        rendererScale.springBoneLocomotionAirflowMode = .custom(
            VRMSpringBoneLocomotionAirflow(
                onsetSpeed: 0.5,
                fullSpeed: 2.0,
                dragCoefficient: 0.09,
                maxForce: 3.0,
                turbulenceAmplitude: 0.12,
                turbulenceFrequency: 3.5
            )
        )
        rendererScale.loadModel(modelScale)
        let restBraidTip = modelScale.nodes[braidScale.last!].worldPosition
        rendererScale.characterVelocity = SIMD3<Float>(0, 0, 4.1)
        modelScale.springBoneGlobalParams?.windDirection = SIMD3<Float>(0, 0, -1)
        modelScale.springBoneGlobalParams?.windAmplitude = 1.2
        modelScale.springBoneGlobalParams?.windFrequency = 2.0
        for frame in 0..<120 {
            modelScale.springBoneGlobalParams?.windPhase = Float(frame) / 60.0
            try stepSync(rendererScale)
        }

        XCTAssertLessThan(simd_distance(modelScale.nodes[braidScale.last!].worldPosition, restBraidTip), 0.015,
                          "windScale = 0 must shield a chain from steady ambient wind and locomotion airflow")
        XCTAssertGreaterThan(chainTrailingAngleDeg(model: modelScale, indices: ponytailScale), 25.0)
        XCTAssertGreaterThan(chainTrailingAngleDeg(model: modelScale, indices: ribbonScale), 45.0)

        // 4. `.vrm1Reference` ignores `characterVelocity`, locomotion airflow, and ambient wind.
        let (modelRefA, _, _, _, _, ponytailRefA, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
        let (modelRefB, _, _, _, _, ponytailRefB, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
        let rendererRefA = makeRenderer(mode: .vrm1Reference, policy: .standard)
        let rendererRefB = makeRenderer(mode: .vrm1Reference, policy: .standard)
        rendererRefA.loadModel(modelRefA)
        rendererRefB.loadModel(modelRefB)

        rendererRefB.characterVelocity = SIMD3<Float>(0, 0, 4.1)
        modelRefB.springBoneGlobalParams?.windDirection = SIMD3<Float>(0, 0, -1)
        modelRefB.springBoneGlobalParams?.windAmplitude = 2.0
        modelRefB.springBoneGlobalParams?.windFrequency = 3.0
        for frame in 0..<60 {
            modelRefB.springBoneGlobalParams?.windPhase = Float(frame) / 60.0
            try stepSync(rendererRefA)
            try stepSync(rendererRefB)
        }
        XCTAssertEqual(
            modelRefA.nodes[ponytailRefA.last!].worldPosition,
            modelRefB.nodes[ponytailRefB.last!].worldPosition,
            ".vrm1Reference must remain bit-identical regardless of characterVelocity, airflow, or ambient wind"
        )
        _ = ribbonDis
    }

    func testRestLimitIdentityInvalidationSlewAndTraceBufferCleanup() throws {
        // 1. Cosmetic-local node index aliasing: a cosmetic collider on cosmetic-local node 3
        //    must NOT alias host `upperChest` (index 3) and weaken host synthetic protection.
        do {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            wireSkeletonHierarchy(model)
            let humanoid = try XCTUnwrap(model.humanoid)
            let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
            let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))
            XCTAssertEqual(upperChestIdx, 3, "Default humanoid upperChest should occupy index 3")

            let headNode = model.nodes[headIdx]
            let chestNode = model.nodes[upperChestIdx]
            let synthWorldTarget = headNode.worldPosition + SIMD3<Float>(0, -0.08, 0.03)
            let synthOff4 = simd_inverse(chestNode.worldMatrix) * SIMD4<Float>(synthWorldTarget, 1)
            var hostSB = VRMSpringBone()
            hostSB.syntheticColliders = [
                VRMCollider(node: upperChestIdx, shape: .sphere(offset: SIMD3<Float>(synthOff4.x, synthOff4.y, synthOff4.z), radius: 0.075))
            ]
            model.springBone = hostSB
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            // Cosmetic with 4 local nodes (0..3), placing a local collider on cosmetic node index 3
            // (which numerically matches host upperChest index 3, but is a different node).
            let c0 = VRMNode(index: 0, name: "C0", translation: SIMD3<Float>(0, 0, 0.05))
            let c1 = VRMNode(index: 1, name: "C1", translation: SIMD3<Float>(0, -0.08, 0))
            let c2 = VRMNode(index: 2, name: "C2", translation: SIMD3<Float>(0.2, 0, 0))
            let c3 = VRMNode(index: 3, name: "C3_LocalIndex3", translation: SIMD3<Float>(0.2, 0, 0))
            c1.parent = c0; c0.children.append(c1)

            var j0 = VRMSpringJoint(node: 0); j0.hitRadius = 0.01; j0.stiffness = 0.5; j0.dragForce = 0.4
            var sp = VRMSpring(name: "AliasedCosmeticLock"); sp.joints = [j0, VRMSpringJoint(node: 1)]; sp.colliderGroups = [0]
            var cSB = VRMSpringBone()
            cSB.colliders = [VRMCollider(node: 3, shape: .sphere(offset: .zero, radius: 0.02))]
            cSB.colliderGroups = [VRMColliderGroup(name: "Local", colliders: [0])]
            cSB.springs = [sp]
            let cosmetic = VRMCosmeticAsset(
                name: "AliasTest", specVersion: .v1_0, nodes: [c0, c1, c2, c3],
                meshes: [], materials: [], textures: [], skins: [], rootNodeIndices: [0, 2, 3],
                humanoid: nil, springBone: cSB, faceLandmarks: nil,
                pbrFallbackMaterialIndices: [], estimatedBufferBytes: 512
            )
            _ = try model.attach(cosmetic, to: .head, options: VRMAttachmentOptions(colliderBinding: .allHostColliders))
            let instance = try XCTUnwrap(model.attachments.last)

            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.loadModel(model)

            let synthCenter = chestNode.worldPosition + SpringBoneBoneGeometry.upperLeft3x3(chestNode.worldMatrix) * SIMD3<Float>(synthOff4.x, synthOff4.y, synthOff4.z)
            XCTAssertGreaterThanOrEqual(simd_distance(instance.nodes[1].worldPosition, synthCenter), 0.082,
                                        "Cosmetic collider on local index 3 must never alias host upperChest index 3")
        }

        // 2. Runtime hitRadius edit invalidates cached rest limits on commitSpringBoneChanges().
        do {
            let (model, hairIndices, rightArmIdx, _) = try buildFrontShoulderHairModel(excludeSynthetic: false)
            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.loadModel(model)
            let armPos = model.nodes[rightArmIdx].worldPosition
            let initialDist = simd_distance(model.nodes[hairIndices[2]].worldPosition, armPos)

            // Increase hitRadius from 8 mm to 40 mm so the lock no longer clears the authored 42 mm sphere
            // (42 + 40 = 82 mm > 56 mm) and commit without reloading.
            for j in model.springBone!.springs[0].joints.indices {
                model.springBone?.springs[0].joints[j].hitRadius = 0.040
            }
            try renderer.commitSpringBoneChanges()
            for _ in 0..<10 { try stepSync(renderer) }
            let afterEditDist = simd_distance(model.nodes[hairIndices[2]].worldPosition, armPos)
            XCTAssertGreaterThan(afterEditDist, initialDist + 0.020,
                                 "Increasing hitRadius via commitSpringBoneChanges must invalidate stale rest limits")
        }

        // 3. Editing windScale mid-run via commitSpringBoneChanges applies new windScale AND
        //    preserves locomotion velocity history so surviving chains get no false kick.
        do {
            let (model, _, _, _, braidIdx, _, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.springBoneLocomotionAirflowMode = .disabled
            renderer.loadModel(model)

            renderer.characterVelocity = SIMD3<Float>(0, 0, 4.1)
            for _ in 0..<90 { try stepSync(renderer) }
            let beforeEditTip = model.nodes[braidIdx.last!].worldPosition

            // Edit only the ribbon's windScale and commit mid-run.
            model.springBone?.springs[2].windScale = 0.25
            try renderer.commitSpringBoneChanges()
            for _ in 0..<5 { try stepSync(renderer) }
            let afterEditTip = model.nodes[braidIdx.last!].worldPosition
            XCTAssertLessThan(simd_distance(afterEditTip, beforeEditTip), 0.003,
                              "Mid-run spring edit must preserve locomotion velocity history without kicking surviving chains")
        }

        // 4. 30 Hz (2-tick) root-translated stop matches root-only with zero spurious braking pulse.
        do {
            func run30HzStop(setVelocity: Bool) throws -> SIMD3<Float> {
                let (model, rootIdx, _, _, _, ponytailIdx, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: false)
                let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic, dt: 1.0 / 30.0)
                renderer.loadModel(model)

                let speed: Float = 4.1
                let dt: Float = 1.0 / 30.0
                for frame in 1...30 {
                    model.nodes[rootIdx].translation.z = speed * dt * Float(frame)
                    model.nodes[rootIdx].updateLocalMatrix()
                    model.updateNodeTransforms()
                    renderer.characterVelocity = setVelocity ? SIMD3<Float>(0, 0, speed) : .zero
                    try stepSync(renderer)
                }
                // Stop abruptly on frame 31 (2 substeps at 30 Hz).
                renderer.characterVelocity = .zero
                try stepSync(renderer)
                return model.nodes[ponytailIdx.last!].worldPosition - model.nodes[ponytailIdx[0]].worldPosition
            }
            let rootOnly = try run30HzStop(setVelocity: false)
            let withVel = try run30HzStop(setVelocity: true)
            XCTAssertLessThan(simd_distance(withVel, rootOnly), 0.002,
                              "30 Hz root-translated stop must not double-count braking across two ticks")
        }

        // 5. Warm-up with tracing disabled shrinks temporary trace buffers back to minimal.
        do {
            let (model, _, _, _) = try buildFrontShoulderHairModel(excludeSynthetic: false)
            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.captureSpringBoneReferenceTrace = false
            renderer.loadModel(model)
            let sys = try XCTUnwrap(renderer.springBoneComputeSystem)
            let headerBytes = sys.referenceState.traceHeadersBuffer?.length ?? 0
            let tailBytes = sys.referenceState.traceTailsBuffer?.length ?? 0
            XCTAssertLessThanOrEqual(headerBytes, 1024,
                                     "Temporary warmup trace header buffer must shrink back after load when tracing is off")
            XCTAssertLessThanOrEqual(tailBytes, 1024,
                                     "Temporary warmup trace tail buffer must shrink back after load when tracing is off")
            XCTAssertTrue(renderer.latestSpringBoneReferenceTrace.isEmpty)
        }

        // 6. Span-only upper-arm warmup displacement reports primaryBodyContact on the matching segment.
        do {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            wireSkeletonHierarchy(model)
            let humanoid = try XCTUnwrap(model.humanoid)
            let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
            let rightArmIdx = try XCTUnwrap(humanoid.getBoneNode(.rightUpperArm))
            let headNode = model.nodes[headIdx]
            let armPos = model.nodes[rightArmIdx].worldPosition

            // 200 mm long hair segment whose head is 100 mm above the right upper-arm capsule
            // and whose tail is 100 mm below it — both endpoints are outside the 44 mm capsule
            // while the midpoint passes straight through the arm centerline.
            let invHead = simd_inverse(headNode.worldMatrix)
            let pHeadWorld = armPos + SIMD3<Float>(-0.05, 0.10, 0.0)
            let local4 = invHead * SIMD4<Float>(pHeadWorld, 1)
            let n0 = try makeNode(index: model.nodes.count, name: "SpanHair_0",
                                  translation: SIMD3<Float>(local4.x, local4.y, local4.z), parent: headNode)
            model.nodes.append(n0)
            let n1 = try makeNode(index: model.nodes.count, name: "SpanHair_1",
                                  translation: SIMD3<Float>(0, -0.20, 0), parent: n0)
            model.nodes.append(n1)
            model.updateNodeTransforms()

            var sb = VRMSpringBone()
            sb.syntheticColliders = [
                VRMCollider(node: rightArmIdx, shape: .capsule(offset: .zero, radius: 0.044, tail: SIMD3<Float>(-0.20, 0, 0)))
            ]
            var j0 = VRMSpringJoint(node: n0.index); j0.hitRadius = 0.005; j0.stiffness = 0.5; j0.dragForce = 0.4
            var sp = VRMSpring(name: "SpanOnlyHair"); sp.joints = [j0, VRMSpringJoint(node: n1.index)]
            sb.springs = [sp]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.loadModel(model)

            let report = try XCTUnwrap(renderer.latestSpringBoneWarmupDisplacements.first(where: { $0.chainName == "SpanOnlyHair" }))
            XCTAssertGreaterThan(report.firstStepDisplacement, 0.005)
            let contact = try XCTUnwrap(report.primaryBodyContact,
                                        "Span-only upper-arm warmup displacement must attribute the synthetic arm capsule")
            XCTAssertEqual(contact.colliderShape, .capsule)
            XCTAssertEqual(contact.colliderNodeName, model.nodes[rightArmIdx].name)
            XCTAssertEqual(report.segmentIndex, 0)
        }

        // 7. windScale == 0 chain can sleep during steady locomotion while windScale == 1 stays awake.
        do {
            let (model, _, _, _, _, _, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: true)
            model.springBone?.springs[0].windScale = 0 // braid shielded
            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Fixed60
            system.collisionPolicy = .standard
            system.locomotionAirflowMode = .automatic
            try system.populateSpringBoneData(model: model)
            model.springBoneGlobalParams?.externalVelocity = SIMD3<Float>(0, 0, 4.1)

            // Run enough frames on a shared command buffer (async sleep-enabled path) for
            // windScale == 0 braid to settle and sleep while windScale == 1 ponytail stays awake.
            for _ in 0..<180 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            XCTAssertTrue(system.testChainAsleep[0], "windScale == 0 chain should sleep during steady locomotion")
            XCTAssertFalse(system.testChainAsleep[1], "windScale == 1 chain should stay awake for turbulent locomotion airflow")
        }

        // 8. Turbulent airflow wake keys off per-chain unrepresented velocity rather than raw
        //    externalVelocity: a center == nil chain moving with root translation gets zero
        //    unrepresented velocity and is not force-woken by airflow, while in-place motion wakes it.
        do {
            let (model, rootIdx, _, _, _, _, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: false)
            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Fixed60
            system.collisionPolicy = .standard
            system.locomotionAirflowMode = .automatic
            system.sleepThreshold = 100.0
            try system.populateSpringBoneData(model: model)

            let dt: Float = 1.0 / 60.0
            let runVelocity = SIMD3<Float>(0, 0, 4.1)
            model.springBoneGlobalParams?.externalVelocity = runVelocity

            // Advance root synchronously with externalVelocity: unrepresentedVelocity == 0,
            // so turbulent airflow never force-wakes the center == nil chain and it sleeps.
            for frame in 1...180 {
                model.nodes[rootIdx].translation.z = runVelocity.z * dt * Float(frame)
                model.nodes[rootIdx].updateLocalMatrix()
                model.updateNodeTransforms()
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: TimeInterval(dt), commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            XCTAssertTrue(system.testChainAsleep[1],
                          "Root-translated center == nil chain with zero unrepresented velocity must not be force-woken by airflow")

            // Hold the root stationary (in-place locomotion) with the same externalVelocity:
            // unrepresentedVelocity == runVelocity, so turbulent airflow wakes the chain immediately.
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: TimeInterval(dt), commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertFalse(system.testChainAsleep[1],
                           "In-place center == nil chain with non-zero unrepresented velocity must be woken by turbulent airflow")
        }

        // 9. Mid-animation cosmetic equip (`commitSpringBoneChanges`) and in-place spring edits
        //    (`ensureReferenceState`) measure rest-clearance limits against the captured rest
        //    body pose rather than the live animated pose.
        do {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            wireSkeletonHierarchy(model)
            let humanoid = try XCTUnwrap(model.humanoid)
            let hipsIdx = try XCTUnwrap(humanoid.getBoneNode(.hips))
            let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
            let rightArmIdx = try XCTUnwrap(humanoid.getBoneNode(.rightUpperArm))
            let headNode = model.nodes[headIdx]
            let armNode = model.nodes[rightArmIdx]

            // Put the model in a standing rest pose (right arm hanging straight down).
            armNode.rotation = simd_quatf(angle: 80 * .pi / 180, axis: [0, 0, 1])
            armNode.updateLocalMatrix()
            model.updateNodeTransforms()

            // Author a small sphere near the shoulder (offset -0.05, r = 0.025) and a larger
            // synthetic capsule (r = 0.056, length 0.24) along the arm. At the animated pose
            // below, the lock sits ~137 mm down the arm — well clear (> 60 mm) of the authored
            // sphere while passing straight through the synthetic capsule — so live-pose sampling
            // would wrongly cap the arm capsule down to 0.5 * col.radius.
            let invHead = simd_inverse(headNode.worldMatrix)
            let lockWorldStart = headNode.worldPosition + SIMD3<Float>(-0.08, -0.02, 0.06)
            let local4 = invHead * SIMD4<Float>(lockWorldStart, 1)
            let h0 = try makeNode(index: model.nodes.count, name: "HostFrontLock_0",
                                  translation: SIMD3<Float>(local4.x, local4.y, local4.z), parent: headNode)
            model.nodes.append(h0)
            let h1 = try makeNode(index: model.nodes.count, name: "HostFrontLock_1",
                                  translation: SIMD3<Float>(0, -0.10, 0), parent: h0)
            model.nodes.append(h1)

            // Positive control: a second host lock fitted 50 mm from the arm capsule at rest
            // (clearing the 25 mm authored sphere at -0.05 by > 15 mm while sitting inside the
            // 56 mm synthetic capsule) so it genuinely receives a non-sentinel rest cap at load
            // and must preserve that exact cap across mid-run rebuilds.
            model.updateNodeTransforms()
            let restArmShoulder50 = armNode.worldMatrix * SIMD4<Float>(-0.05, 0, 0, 1)
            let fittedWorldTail = SIMD3<Float>(restArmShoulder50.x, restArmShoulder50.y, restArmShoulder50.z) + SIMD3<Float>(0, 0, 0.048)
            let fittedWorldHead = fittedWorldTail + SIMD3<Float>(0, 0.08, 0)
            let fHeadLocal4 = invHead * SIMD4<Float>(fittedWorldHead, 1)
            let f0 = try makeNode(index: model.nodes.count, name: "FittedControlLock_0",
                                  translation: SIMD3<Float>(fHeadLocal4.x, fHeadLocal4.y, fHeadLocal4.z), parent: headNode)
            model.nodes.append(f0)
            let f1 = try makeNode(index: model.nodes.count, name: "FittedControlLock_1",
                                  translation: SIMD3<Float>(0, -0.08, 0), parent: f0)
            model.nodes.append(f1)
            model.updateNodeTransforms()

            var sb = VRMSpringBone()
            sb.colliders = [
                VRMCollider(node: rightArmIdx, shape: .sphere(offset: SIMD3<Float>(-0.05, 0, 0), radius: 0.025))
            ]
            sb.colliderGroups = [VRMColliderGroup(name: "RightArm", colliders: [0])]
            sb.syntheticColliders = [
                VRMCollider(node: rightArmIdx, shape: .capsule(offset: .zero, radius: 0.056, tail: SIMD3<Float>(-0.24, 0, 0)))
            ]
            var j0 = VRMSpringJoint(node: h0.index); j0.hitRadius = 0.008; j0.stiffness = 0.5; j0.dragForce = 0.4
            var hostSpring = VRMSpring(name: "HostFrontLock")
            hostSpring.joints = [j0, VRMSpringJoint(node: h1.index)]
            hostSpring.colliderGroups = [0]

            var fj0 = VRMSpringJoint(node: f0.index); fj0.hitRadius = 0.008; fj0.stiffness = 0.5; fj0.dragForce = 0.4
            var fittedSpring = VRMSpring(name: "FittedControlLock")
            fittedSpring.joints = [fj0, VRMSpringJoint(node: f1.index)]
            fittedSpring.colliderGroups = [0]

            sb.springs = [hostSpring, fittedSpring]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
            renderer.loadModel(model)
            let sys = try XCTUnwrap(renderer.springBoneComputeSystem)

            // Verify positive control received a real rest cap (~0.048 m, not -1 sentinel) at load.
            let initialLimitsBuf = try XCTUnwrap(sys.referenceState.syntheticRestLimitsBuffer)
            let initialPtr = initialLimitsBuf.contents().bindMemory(to: SIMD2<Float>.self, capacity: 4)
            let initialFittedCap = initialPtr[3]
            XCTAssertGreaterThan(initialFittedCap.x, 0.040, "FittedControlLock must be capped at rest (~48 mm)")
            XCTAssertLessThan(initialFittedCap.x, 0.055, "FittedControlLock cap must be strictly below nominal 64 mm")

            // Sanity-check: at rest, the synthetic arm capsule is > 100 mm away from HostFrontLock.
            let restArmTipPos = armNode.worldMatrix * SIMD4<Float>(-0.24, 0, 0, 1)
            XCTAssertGreaterThan(
                simd_distance(h1.worldPosition, SIMD3<Float>(restArmTipPos.x, restArmTipPos.y, restArmTipPos.z)),
                0.10,
                "Test fixture must keep arm well clear of front lock at rest"
            )

            // Now animate mid-run: translate hips 5 m forward and swing rightUpperArm straight up
            // and forward right through the front lock volume (while keeping the authored sphere at
            // -0.05 well clear of h1 so live-pose sampling would have allowRestLimit == true!).
            model.nodes[hipsIdx].translation.z += 5.0
            model.nodes[hipsIdx].updateLocalMatrix()
            model.updateNodeTransforms()
            let targetWorld = h1.worldPosition
            let dirFromArm = simd_normalize(targetWorld - armNode.worldPosition)
            let armParentWorld = armNode.parent?.worldMatrix ?? matrix_identity_float4x4
            let invArmParent = simd_inverse(SpringBoneBoneGeometry.upperLeft3x3(armParentWorld))
            let dirLocal = simd_normalize(invArmParent * dirFromArm)
            armNode.rotation = simd_quatf(from: SIMD3<Float>(-1, 0, 0), to: dirLocal)
            armNode.updateLocalMatrix()
            model.updateNodeTransforms()

            // Verify LIVE animated arm capsule passes through h1 (< 15 mm << 56 mm) while the
            // authored sphere at -0.05 clears h1 by > 40 mm (so allowRestLimit is true at live pose).
            let liveArmA = armNode.worldPosition
            let liveArmB4 = armNode.worldMatrix * SIMD4<Float>(-0.24, 0, 0, 1)
            let liveArmB = SIMD3<Float>(liveArmB4.x, liveArmB4.y, liveArmB4.z)
            let liveDistToLock = CrowdContactClamp.segmentDistance(h1.worldPosition, h1.worldPosition, liveArmA, liveArmB)
            XCTAssertLessThan(liveDistToLock, 0.015,
                              "Animated arm capsule must pass through the front lock position to exercise live-pose leakage")
            let liveAuthoredCenter4 = armNode.worldMatrix * SIMD4<Float>(-0.05, 0, 0, 1)
            let liveAuthoredClearance = simd_distance(
                h1.worldPosition,
                SIMD3<Float>(liveAuthoredCenter4.x, liveAuthoredCenter4.y, liveAuthoredCenter4.z)
            ) - 0.025 - 0.008
            XCTAssertGreaterThan(liveAuthoredClearance, 0.030,
                                 "Animated lock must clear authored sphere so live-pose sampling would wrongly cap synthetic arm")

            // Path A: Equip a new wearable front hair cosmetic mid-run at the exact same head-local
            // offset and commit via commitSpringBoneChanges().
            let c0 = VRMNode(index: 0, name: "CosmeticLock_0",
                             translation: SIMD3<Float>(local4.x, local4.y, local4.z))
            let c1 = VRMNode(index: 1, name: "CosmeticLock_1",
                             translation: SIMD3<Float>(0, -0.10, 0))
            c1.parent = c0; c0.children.append(c1)
            var cj0 = VRMSpringJoint(node: 0); cj0.hitRadius = 0.008; cj0.stiffness = 0.5; cj0.dragForce = 0.4
            var cSpring = VRMSpring(name: "MidRunCosmeticLock")
            cSpring.joints = [cj0, VRMSpringJoint(node: 1)]
            var cSB = VRMSpringBone()
            cSB.springs = [cSpring]
            let cosmetic = VRMCosmeticAsset(
                name: "MidRunHair", specVersion: .v1_0, nodes: [c0, c1],
                meshes: [], materials: [], textures: [], skins: [], rootNodeIndices: [0],
                humanoid: nil, springBone: cSB, faceLandmarks: nil,
                pbrFallbackMaterialIndices: [], estimatedBufferBytes: 512
            )
            let cosmeticHandle = try model.attach(
                cosmetic, to: .head, options: VRMAttachmentOptions(colliderBinding: .allHostColliders)
            )
            try renderer.commitSpringBoneChanges()

            // HostFrontLock (bones 0, 1) and MidRunCosmeticLock (bones 4, 5) must stay at sentinel (-1, -1),
            // while FittedControlLock (bone 3) must retain its exact rest cap!
            let numSynth = sys.referenceState.syntheticRestLimitsCount
            XCTAssertEqual(numSynth, 1)
            let limitsBuf = try XCTUnwrap(sys.referenceState.syntheticRestLimitsBuffer)
            let boneCount = model.springBoneBuffers?.numBones ?? 0
            XCTAssertEqual(boneCount, 6)
            let ptr = limitsBuf.contents().bindMemory(to: SIMD2<Float>.self, capacity: boneCount * numSynth)
            for b in [0, 1, 4, 5] {
                XCTAssertEqual(ptr[b].x, -1, accuracy: 1e-6,
                               "Mid-run cosmetic equip must not cap bone \(b) effectiveR from live animated arm pose")
                XCTAssertEqual(ptr[b].y, -1, accuracy: 1e-6,
                               "Mid-run cosmetic equip must not cap bone \(b) sweepCore from live animated arm pose")
            }
            XCTAssertEqual(ptr[3].x, initialFittedCap.x, accuracy: 1e-5,
                           "FittedControlLock positive control must keep its exact rest cap after mid-run rebuild")
            XCTAssertEqual(ptr[3].y, initialFittedCap.y, accuracy: 1e-5)

            // Path B: Mutate springBoneRevision in place (without physicsRevision rebuild) and drive
            // SpringBoneComputeSystem directly to exercise ensureReferenceState's `else if springBoneChanged`
            // branch while the arm is still raised through the lock.
            let genBeforeInPlace = sys.physicsLayoutGeneration
            model.springBone?.springs[0].joints[0].hitRadius = 0.009
            model.withLock { model.springBoneRevision &+= 1 }
            let cbInPlace = try XCTUnwrap(commandQueue.makeCommandBuffer())
            sys.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cbInPlace)
            cbInPlace.commit()
            cbInPlace.waitUntilCompleted()
            XCTAssertEqual(sys.physicsLayoutGeneration, genBeforeInPlace,
                           "Path B must exercise ensureReferenceState in-place without triggering a full layout rebuild")

            let limitsBufAfterEdit = try XCTUnwrap(sys.referenceState.syntheticRestLimitsBuffer)
            let ptrAfterEdit = limitsBufAfterEdit.contents().bindMemory(to: SIMD2<Float>.self, capacity: boneCount * numSynth)
            for b in [0, 1, 4, 5] {
                XCTAssertEqual(ptrAfterEdit[b].x, -1, accuracy: 1e-6,
                               "Mid-run springBoneChanged recompute must not cap bone \(b) from live animated arm pose")
                XCTAssertEqual(ptrAfterEdit[b].y, -1, accuracy: 1e-6,
                               "Mid-run springBoneChanged recompute must not cap bone \(b) from live animated arm pose")
            }
            XCTAssertEqual(ptrAfterEdit[3].x, initialFittedCap.x, accuracy: 1e-5)

            // Rotation-only updateTransform on a physics cosmetic invalidates rest limits and must not
            // trap even with extreme finite or non-finite coordinates.
            let sigBeforeRot = sys.referenceState.chainRestLimitsSignatures.last ?? 0
            XCTAssertTrue(model.updateTransform(
                for: cosmeticHandle,
                rotation: simd_quatf(angle: .pi / 2, axis: [1, 0, 0])
            ))
            let cbRot = try XCTUnwrap(commandQueue.makeCommandBuffer())
            sys.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cbRot)
            cbRot.commit()
            cbRot.waitUntilCompleted()
            let sigAfterRot = sys.referenceState.chainRestLimitsSignatures.last ?? 0
            XCTAssertNotEqual(sigAfterRot, sigBeforeRot,
                              "Rotation-only updateTransform must invalidate cached restLimitsSignature")

            // Extreme finite coordinate (> 214,748 m, past Int32.max / 10_000) and NaN must never trap.
            XCTAssertTrue(model.updateTransform(
                for: cosmeticHandle,
                translation: SIMD3<Float>(250_000, -300_000, .nan)
            ))
            let cbHuge = try XCTUnwrap(commandQueue.makeCommandBuffer())
            sys.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cbHuge)
            cbHuge.commit()
            cbHuge.waitUntilCompleted()
        }

        // 10. Steady locomotion airflow (turbulenceAmplitude == 0) wakes settled chains, and
        //     slew-limited inertia keeps chains awake until applied velocity settles to target.
        do {
            let (model, _, _, _, _, _, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: false)
            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Fixed60
            system.collisionPolicy = .standard
            system.locomotionAirflowMode = .custom(VRMSpringBoneLocomotionAirflow(turbulenceAmplitude: 0))
            try system.populateSpringBoneData(model: model)

            // Let all chains settle and sleep at rest.
            for _ in 0..<180 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            XCTAssertTrue(system.testChainAsleep.allSatisfy { $0 })

            // Steady constant airflow with turbulenceAmplitude == 0 must wake windScale == 1 chains.
            model.springBoneGlobalParams?.externalVelocity = SIMD3<Float>(0, 0, 4.1)
            for _ in 0..<10 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            XCTAssertFalse(system.testChainAsleep[1],
                           "Steady locomotion airflow (turbulenceAmplitude == 0) must keep exposed chains awake")

            // With airflow disabled and a high sleepThreshold, an abrupt stop must keep the chain
            // awake while slew-limited inertia is still converging back to zero.
            system.locomotionAirflowMode = .disabled
            system.sleepThreshold = 100.0
            for _ in 0..<120 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            XCTAssertTrue(system.testChainAsleep[1], "Chain should sleep once velocity and slew have settled")

            // Trigger an abrupt stop (4.1 -> 0 takes ~11 ticks at 0.40 m/s/tick); check mid-slew
            // on tick 4 that the chain is still awake, and once slew finishes it sleeps again.
            model.springBoneGlobalParams?.externalVelocity = .zero
            for tick in 1...4 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                if tick == 4 {
                    XCTAssertFalse(system.testChainAsleep[1],
                                   "Slew-limited braking inertia must keep chain awake mid-slew")
                }
            }
            for _ in 0..<90 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            XCTAssertTrue(system.testChainAsleep[1], "Chain should return to sleep once slew finishes")
        }

        // 11. Mid-run dynamic rebuild preserves prior-frame chain transforms so root-translated
        //     center == nil chains do not double-count locomotion on the rebuild frame.
        do {
            func runRootTranslatedStep(triggerRebuildBeforeStep: Bool) throws -> SIMD3<Float> {
                let (model, rootIdx, _, _, _, ponytailIdx, _) = try buildMaeveStyleLocomotionModel(braidUsesCenter: false)
                let renderer = makeRenderer(mode: .vrm1Fixed60, policy: .automatic)
                renderer.loadModel(model)

                let speed: Float = 4.1
                let dt: Float = 1.0 / 60.0
                for frame in 1...30 {
                    model.nodes[rootIdx].translation.z = speed * dt * Float(frame)
                    model.nodes[rootIdx].updateLocalMatrix()
                    model.updateNodeTransforms()
                    renderer.characterVelocity = SIMD3<Float>(0, 0, speed)
                    try stepSync(renderer)
                }

                // Advance root for frame 31 BEFORE rebuild + physics tick.
                model.nodes[rootIdx].translation.z = speed * dt * 31
                model.nodes[rootIdx].updateLocalMatrix()
                model.updateNodeTransforms()
                if triggerRebuildBeforeStep {
                    model.springBone?.springs[2].windScale = 0.5
                    try renderer.commitSpringBoneChanges()
                }
                try stepSync(renderer)
                return model.nodes[ponytailIdx.last!].worldPosition - model.nodes[ponytailIdx[0]].worldPosition
            }

            let baseline = try runRootTranslatedStep(triggerRebuildBeforeStep: false)
            let rebuilt = try runRootTranslatedStep(triggerRebuildBeforeStep: true)
            XCTAssertLessThan(simd_distance(rebuilt, baseline), 0.002,
                              "Mid-run dynamic rebuild must preserve prior root transform so root-translated chains do not spike")
        }
    }
}
