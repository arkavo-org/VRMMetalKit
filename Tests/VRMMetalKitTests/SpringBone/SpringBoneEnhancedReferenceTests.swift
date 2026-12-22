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
import QuartzCore
import simd
@testable import VRMMetalKit

@MainActor
final class SpringBoneEnhancedReferenceTests: XCTestCase {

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

    private func pointSegmentDistance(_ p: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
        let ab = b - a
        let len2 = simd_length_squared(ab)
        if len2 < 1e-12 { return simd_length(p - a) }
        let t = max(0, min(1, simd_dot(p - a, ab) / len2))
        return simd_length(p - (a + t * ab))
    }

    private func authoredChestSpheres(model: VRMModel, humanoid: VRMHumanoid)
        -> [(node: Int, offset: SIMD3<Float>, radius: Float)] {
        let chestNodes = Set([VRMHumanoidBone.chest, .upperChest, .spine]
            .compactMap { humanoid.getBoneNode($0) })
        var out: [(node: Int, offset: SIMD3<Float>, radius: Float)] = []
        for c in model.springBone?.colliders ?? [] {
            guard c.node >= 0, c.node < model.nodes.count else { continue }
            let name = (model.nodes[c.node].name ?? "").lowercased()
            let isBust = name.contains("bust") || name.contains("breast")
            guard chestNodes.contains(c.node) || isBust else { continue }
            if case let .sphere(off, r) = c.shape { out.append((c.node, off, r)) }
        }
        return out
    }

    private func maxBoneLengthDrift(model: VRMModel, renderer: VRMRenderer) throws -> Float {
        let buffers = try XCTUnwrap(model.springBoneBuffers)
        let current = try XCTUnwrap(buffers.bonePosCurr)
        let geometry = try XCTUnwrap(renderer.springBoneComputeSystem).solverGeometry
        let count = buffers.numBones
        XCTAssertFalse(geometry.ranges.isEmpty)
        XCTAssertEqual(geometry.restLengths.count, count)
        guard geometry.restLengths.count == count else { return .infinity }
        let positions = current.contents().bindMemory(to: SIMD3<Float>.self, capacity: count)
        var maxDrift: Float = 0
        for range in geometry.ranges {
            for index in range.dropFirst() {
                let expected = geometry.restLengths[index]
                if expected > 1e-5 {
                    let actual = simd_distance(positions[index], positions[index - 1])
                    maxDrift = max(maxDrift, abs(actual - expected))
                }
            }
        }
        return maxDrift
    }

    // MARK: - 1. Metal ABI Layout Parity

    func testEnhancedReferenceStructLayoutsMatchMetalHeader() {
        XCTAssertEqual(MemoryLayout<ReferenceSegmentTraceHeaderGPU>.offset(of: \.contactCount), 28)
        XCTAssertEqual(MemoryLayout<ReferenceBodyContactTraceGPU>.stride, 20)
        XCTAssertEqual(MemoryLayout<ReferenceBodyContactTraceGPU>.offset(of: \.fallbackReason), 16)

        XCTAssertEqual(MemoryLayout<ReferenceChainDescGPU>.stride, 368)
        XCTAssertEqual(MemoryLayout<ReferenceChainDescGPU>.alignment, 16)
        XCTAssertEqual(MemoryLayout<ReferenceChainDescGPU>.offset(of: \.airflow), 336)
        XCTAssertEqual(MemoryLayout<ReferenceChainDescGPU>.offset(of: \.windScale), 352)

        XCTAssertEqual(MemoryLayout<ReferenceEnhancedParamsGPU>.stride, 16)
        XCTAssertEqual(MemoryLayout<ReferenceEnhancedParamsGPU>.alignment, 4)
        XCTAssertEqual(MemoryLayout<ReferenceEnhancedParamsGPU>.offset(of: \.numForeignColliders), 12)

        XCTAssertEqual(MemoryLayout<ReferenceSyntheticColliderGPU>.stride, 80)
        XCTAssertEqual(MemoryLayout<ReferenceSyntheticColliderGPU>.alignment, 16)
        XCTAssertEqual(MemoryLayout<ReferenceSyntheticColliderGPU>.offset(of: \.isUpperArm), 76)
    }

    // MARK: - 2. Phase B & C: Length-Preserving Swept Breast-Twin Protection

    func testReachableBreastTwinSweepPreventsFrontPierceWhilePreservingExactLength() throws {
        func runSweep(policy: VRMSpringBoneCollisionPolicy) throws -> (tipPos: SIMD3<Float>, rootPos: SIMD3<Float>, sphereCenter: SIMD3<Float>, sphereRadius: Float, hitRadius: Float) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            let humanoid = try XCTUnwrap(model.humanoid)
            let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))
            let upperChestNode = model.nodes[upperChestIdx]
            for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

            // Offset authored breast sphere (30 mm radius) + 5 mm hitRadius => R = 35 mm.
            let localOffset = SIMD3<Float>(0.12, 0.0, 0.0)
            let sphereRadius: Float = 0.03
            let hitRadius: Float = 0.005
            let sphereCenter = upperChestNode.worldPosition
                + SpringBoneBoneGeometry.upperLeft3x3(upperChestNode.worldMatrix) * localOffset

            // 40 mm strand starting behind the sphere (z = -0.042) with forward +Z drive so
            // on the sweep step (root -> z = +0.015), S(head, 40 mm) straddles S(center, 35 mm)
            // while the unconstrained tip tunnels straight across the sphere core to z > +0.035.
            let baseIndex = model.nodes.count
            let rootNode = try makeSyntheticNode(
                index: baseIndex,
                name: "HairRoot",
                translation: sphereCenter + SIMD3<Float>(0, 0.04, -0.042),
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
            j0.gravityPower = 3.0
            j0.gravityDir = SIMD3<Float>(0, 0, 1)
            j0.hitRadius = hitRadius
            let j1 = VRMSpringJoint(node: baseIndex + 1)

            var spring = VRMSpring(name: "Hair")
            spring.joints = [j0, j1]
            spring.colliderGroups = [0]

            let authoredSphere = VRMCollider(
                node: upperChestIdx,
                shape: .sphere(offset: localOffset, radius: sphereRadius)
            )
            var sb = VRMSpringBone()
            sb.colliders = [authoredSphere]
            sb.colliderGroups = [VRMColliderGroup(name: "UpperChest", colliders: [0])]
            sb.springs = [spring]
            model.springBone = sb

            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: true)

            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Reference
            system.collisionPolicy = policy
            try system.populateSpringBoneData(model: model)

            func step(_ dt: TimeInterval) throws {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: dt, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
            }

            // Frame 1: seed history with tip still on the -z entry side (outside R).
            try step(1.0 / 120.0)

            // Frame 2: advance root to z = +0.015 with a 30 FPS step; the unconstrained tip
            // sweeps cleanly through the sphere core and exits on the +z front side (> +35 mm),
            // where discrete authored collision sees no penetration.
            rootNode.translation = sphereCenter + SIMD3<Float>(0, 0.04, 0.015)
            rootNode.updateWorldTransform()
            try step(1.0 / 30.0)

            let currBuf = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr)
            let ptr = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
            return (ptr[1], ptr[0], sphereCenter, sphereRadius, hitRadius)
        }

        let std = try runSweep(policy: .standard)
        let enh = try runSweep(policy: .enhanced)

        let intendedLength: Float = 0.04
        let R = enh.sphereRadius + enh.hitRadius

        // Enhanced reference preserves BOTH skeletal length (40 mm) AND entry-side clearance.
        let enhLength = simd_length(enh.tipPos - enh.rootPos)
        let enhSphereDist = simd_length(enh.tipPos - enh.sphereCenter)
        XCTAssertEqual(enhLength, intendedLength, accuracy: 1e-4,
            "Enhanced reference must strictly preserve 40 mm strand length")
        XCTAssertGreaterThanOrEqual(enhSphereDist, R - 1e-4,
            "Enhanced reference must keep tip on or outside the inflated breast sphere (R=35 mm)")
        XCTAssertLessThan(enh.tipPos.z - enh.sphereCenter.z, -0.01,
            "Enhanced reference swept breast twin must retain tip on the -z entry side (no front pierce)")

        // Standard reference (discrete-only) tunnels through the core to the +z front side.
        XCTAssertGreaterThan(std.tipPos.z - std.sphereCenter.z, 0.02,
            "Standard discrete reference reproduces front-side tunneling on the same reachable sweep")
    }

    func testUnreachableTeleportStressCasePreservesExactStrandLength() throws {
        // After this 130 mm root teleport the two constraint spheres are disjoint.
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        let humanoid = try XCTUnwrap(model.humanoid)
        let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))
        let upperChestNode = model.nodes[upperChestIdx]
        for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

        let localOffset = SIMD3<Float>(0.12, 0.0, 0.0)
        let sphereCenter = upperChestNode.worldPosition
            + SpringBoneBoneGeometry.upperLeft3x3(upperChestNode.worldMatrix) * localOffset

        let baseIndex = model.nodes.count
        let rootNode = try makeSyntheticNode(
            index: baseIndex, name: "HairRoot",
            translation: sphereCenter + SIMD3<Float>(0, 0.04, -0.045), parent: nil)
        let tipNode = try makeSyntheticNode(
            index: baseIndex + 1, name: "HairTip",
            translation: SIMD3<Float>(0, -0.04, 0), parent: rootNode)
        rootNode.updateWorldTransform()
        model.nodes.append(contentsOf: [rootNode, tipNode])

        var j0 = VRMSpringJoint(node: baseIndex)
        j0.stiffness = 1.0
        j0.dragForce = 0.0
        j0.gravityPower = 0.0
        j0.hitRadius = 0.005
        var spring = VRMSpring(name: "Hair")
        spring.joints = [j0, VRMSpringJoint(node: baseIndex + 1)]
        spring.colliderGroups = [0]

        var sb = VRMSpringBone()
        sb.colliders = [VRMCollider(node: upperChestIdx, shape: .sphere(offset: localOffset, radius: 0.03))]
        sb.colliderGroups = [VRMColliderGroup(name: "UpperChest", colliders: [0])]
        sb.springs = [spring]
        model.springBone = sb
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: true)

        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        system.collisionPolicy = .enhanced
        system.captureReferenceTrace = true
        try system.populateSpringBoneData(model: model)

        func step(_ dt: TimeInterval) throws {
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: dt, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        try step(1.0 / 120.0)
        rootNode.translation = sphereCenter + SIMD3<Float>(0, 0.04, 0.085)
        rootNode.updateWorldTransform()
        try step(1.0 / 120.0)

        let currBuf = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr)
        let ptr = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
        let measuredLength = simd_length(ptr[1] - ptr[0])
        let trace = try XCTUnwrap(system.latestReferenceStepTrace.first)
        XCTAssertEqual(system.readReferenceStepTraceNow(), [trace])
        let contact = try XCTUnwrap(trace.bodyContacts.first { $0.fallbackReason == .unreachableSurface })
        let impact = try XCTUnwrap(contact.timeOfImpact)
        XCTAssertTrue((0..<1).contains(impact))
        XCTAssertEqual(contact.correctionDistance, 0)
        XCTAssertEqual(contact.residualDepth, 0)
        XCTAssertLessThan(trace.finalLengthError, 1e-6)
        XCTAssertEqual(measuredLength, 0.04, accuracy: 1e-4,
            "Enhanced reference must never stretch the strand past 40 mm even on an unreachable teleport")
    }

    func testRelativeMotionSweepCatchesMovingSphereHittingStationaryStrand() throws {
        // Stationary hair strand at z = 0; synthetic chest sphere sweeps from z = -0.06
        // to z = +0.02 across the resting hair tip in one 30 FPS step.
        func runMovingSphere(policy: VRMSpringBoneCollisionPolicy) throws -> (tip: SIMD3<Float>, root: SIMD3<Float>, sphereCenter: SIMD3<Float>) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

            let baseIndex = model.nodes.count
            let moverNode = try makeSyntheticNode(
                index: baseIndex, name: "MovingChest",
                translation: SIMD3<Float>(1.0, 1.0, -0.06), parent: nil)
            let rootNode = try makeSyntheticNode(
                index: baseIndex + 1, name: "HairRoot",
                translation: SIMD3<Float>(1.0, 1.045, 0.0), parent: nil)
            let tipNode = try makeSyntheticNode(
                index: baseIndex + 2, name: "HairTip",
                translation: SIMD3<Float>(0, -0.045, 0), parent: rootNode)
            moverNode.updateWorldTransform()
            rootNode.updateWorldTransform()
            model.nodes.append(contentsOf: [moverNode, rootNode, tipNode])

            var j0 = VRMSpringJoint(node: baseIndex + 1)
            j0.stiffness = 0.2
            j0.dragForce = 0.5
            j0.gravityPower = 0.0
            j0.hitRadius = 0.005
            var spring = VRMSpring(name: "Hair")
            spring.joints = [j0, VRMSpringJoint(node: baseIndex + 2)]

            var sb = VRMSpringBone()
            sb.springs = [spring]
            sb.syntheticColliders = [VRMCollider(node: baseIndex, shape: .sphere(offset: .zero, radius: 0.03))]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Reference
            system.collisionPolicy = policy
            system.captureReferenceTrace = true
            try system.populateSpringBoneData(model: model)

            func step(_ dt: TimeInterval) throws {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: dt, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
            }

            // Frame 1 establishes previous synthetic collider position at z = -0.06.
            try step(1.0 / 30.0)

            // Frame 2 moves collider center to z = +0.02 (hair tip at z = 0 is now on the -z side,
            // wait: sphere moved +z from -0.06 to +0.02, so hair entered from the +z side of the sphere!).
            moverNode.translation = SIMD3<Float>(1.0, 1.0, 0.02)
            moverNode.updateWorldTransform()
            try step(1.0 / 30.0)

            let currBuf = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr)
            let ptr = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
            let trace = try XCTUnwrap(system.latestReferenceStepTrace.first)
            XCTAssertEqual(system.readReferenceStepTraceNow(), [trace])
            if policy == .enhanced {
                // The sphere starts 60 mm away and travels 80 mm to cross the tip.
                let contact = try XCTUnwrap(trace.bodyContacts.first)
                XCTAssertEqual(trace.bodyContacts.count, 1)
                XCTAssertEqual(contact.colliderIndex, 0)
                XCTAssertEqual(try XCTUnwrap(contact.timeOfImpact), (0.060 - 0.035) / 0.080, accuracy: 1e-5)
                XCTAssertEqual(contact.correctionDistance, simd_distance(trace.finalTail, ptr[1]), accuracy: 1e-6)
                XCTAssertNil(contact.fallbackReason)
                XCTAssertLessThan(contact.residualDepth, 1e-6)
                XCTAssertLessThan(trace.finalLengthError, 1e-6)
            } else {
                XCTAssertTrue(trace.bodyContacts.isEmpty)
            }
            return (ptr[1], ptr[0], moverNode.worldPosition)
        }

        let enh = try runMovingSphere(policy: .enhanced)
        let std = try runMovingSphere(policy: .standard)

        // Under enhanced, sphere sweeping +z pushes stationary hair tip forward onto the +z entry side!
        XCTAssertEqual(simd_length(enh.tip - enh.root), 0.045, accuracy: 1e-4)
        XCTAssertGreaterThanOrEqual(simd_length(enh.tip - enh.sphereCenter), 0.035 - 1e-4)
        XCTAssertGreaterThan(enh.tip.z - enh.sphereCenter.z, 0.01,
            "Relative-motion sweep must push stationary hair onto the +z leading face of the advancing sphere")
        // Standard ignores synthetic colliders completely.
        XCTAssertLessThan(abs(std.tip.z), 1e-4)
    }

    func testBodyContactTracePreservesMultipleProjectionsAndClearsReusedSlot() throws {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        let body = try makeSyntheticNode(index: model.nodes.count, name: "Body", translation: .zero, parent: nil)
        let root = try makeSyntheticNode(index: body.index + 1, name: "Hair", translation: .zero, parent: nil)
        let tip = try makeSyntheticNode(index: root.index + 1, name: "Tip", translation: [0, -0.08, 0], parent: root)
        model.nodes.append(contentsOf: [body, root, tip])
        var hair = VRMSpring(name: "Hair")
        hair.joints = [VRMSpringJoint(node: root.index), VRMSpringJoint(node: tip.index)]
        hair.joints[0].hitRadius = 0.005
        var sb = VRMSpringBone()
        sb.springs = [hair]
        // The capsule encloses every reachable endpoint, including the first sphere's correction.
        sb.syntheticColliders = [
            VRMCollider(node: body.index, shape: .capsule(offset: [0, 0, -0.1], radius: 0.1, tail: [0, 0, 0.1])),
            VRMCollider(node: body.index, shape: .sphere(offset: [-0.025, -0.08, 0], radius: 0.05))
        ]
        model.springBone = sb
        model.updateNodeTransforms()
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)
        let system = try SpringBoneComputeSystem(device: device)
        system.captureReferenceTrace = true
        try system.populateSpringBoneData(model: model)

        func tick() throws -> VRMSpringBoneReferenceSegmentTrace {
            system.update(model: model, deltaTime: 1.0 / 60)
            system.waitForPendingFrame()
            XCTAssertEqual(system.latestReferenceStepTrace, system.readReferenceStepTraceNow())
            return try XCTUnwrap(system.latestReferenceStepTrace.first)
        }

        let trace = try tick()
        XCTAssertEqual(trace.bodyContacts.map(\.colliderIndex), [0, 1])
        let sphere = try XCTUnwrap(trace.bodyContacts.first)
        let capsule = try XCTUnwrap(trace.bodyContacts.last)
        XCTAssertGreaterThan(sphere.correctionDistance, 0)
        XCTAssertNil(sphere.fallbackReason)
        XCTAssertEqual(capsule.fallbackReason, .enclosedLink)
        XCTAssertNil(capsule.timeOfImpact)
        XCTAssertEqual(capsule.residualDepth, 0.025, accuracy: 1e-6)
        XCTAssertLessThan(trace.finalLengthError, 1e-6)

        // Move the body away from the +X contact face so no sweep intersects the strand
        // and verify the reused trace buffer slot is cleared.
        body.translation = [-1, 0, 0]
        body.updateWorldTransform()
        XCTAssertTrue(try tick().bodyContacts.isEmpty)
    }

    func testContactVelocityCorrectionPreventsCoastOffBounce() throws {
        // Drop a zero-stiffness strand under gravity onto a synthetic sphere; verify it
        // settles cleanly on the surface without bouncing high off the sphere.
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

        let baseIndex = model.nodes.count
        let sphereNode = try makeSyntheticNode(
            index: baseIndex, name: "BodySphere",
            translation: SIMD3<Float>(1.0, 0.90, 0.04), parent: nil)
        let rootNode = try makeSyntheticNode(
            index: baseIndex + 1, name: "HairRoot",
            translation: SIMD3<Float>(1.0, 1.00, 0.0), parent: nil)
        let tipNode = try makeSyntheticNode(
            index: baseIndex + 2, name: "HairTip",
            translation: SIMD3<Float>(0, 0.0, 0.10), parent: rootNode)
        sphereNode.updateWorldTransform()
        rootNode.updateWorldTransform()
        model.nodes.append(contentsOf: [sphereNode, rootNode, tipNode])

        var j0 = VRMSpringJoint(node: baseIndex + 1)
        j0.stiffness = 0.0
        j0.dragForce = 0.1
        j0.gravityPower = 1.5
        j0.gravityDir = SIMD3<Float>(0, -1, 0)
        j0.hitRadius = 0.005
        var spring = VRMSpring(name: "Hair")
        spring.joints = [j0, VRMSpringJoint(node: baseIndex + 2)]

        var sb = VRMSpringBone()
        sb.springs = [spring]
        sb.syntheticColliders = [VRMCollider(node: baseIndex, shape: .sphere(offset: .zero, radius: 0.045))]
        model.springBone = sb
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        system.collisionPolicy = .enhanced
        try system.populateSpringBoneData(model: model)

        let currBuf = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr)
        let ptr = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
        let center = sphereNode.worldPosition
        let R: Float = 0.05

        var contacted = false
        var maxClearanceAfterContact: Float = 0
        for _ in 0..<45 {
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let len = simd_length(ptr[1] - ptr[0])
            XCTAssertEqual(len, 0.10, accuracy: 1e-4)

            let dist = simd_length(ptr[1] - center)
            XCTAssertGreaterThanOrEqual(dist, R - 1e-3, "Must not penetrate synthetic sphere")
            if dist <= R + 0.003 {
                contacted = true
            } else if contacted {
                maxClearanceAfterContact = max(maxClearanceAfterContact, dist - R)
            }
        }
        XCTAssertTrue(contacted, "Strand must reach contact with the sphere")
        XCTAssertLessThan(maxClearanceAfterContact, 0.015,
            "Contact velocity correction must prevent coast-off bounce after impact")
    }

    // MARK: - 3. Phase D: Swept Capsule, Garment Segment Span, and Skirt Ring Chords

    func testSweptCapsuleStopsTunnelingAndPreservesLengthWithDepthGate() throws {
        func runCapsuleSweep(
            rootZStart: Float, rootZEnd: Float, rootYOffset: Float, policy: VRMSpringBoneCollisionPolicy
        ) throws -> (tip: SIMD3<Float>, root: SIMD3<Float>, trace: VRMSpringBoneReferenceSegmentTrace) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

            let baseIndex = model.nodes.count
            let capNode = try makeSyntheticNode(
                index: baseIndex, name: "ArmCapsule",
                translation: SIMD3<Float>(1.0, 1.0, 0.0), parent: nil)
            let rootNode = try makeSyntheticNode(
                index: baseIndex + 1, name: "StrandRoot",
                translation: SIMD3<Float>(1.0, 1.0 + rootYOffset, rootZStart), parent: nil)
            let tipNode = try makeSyntheticNode(
                index: baseIndex + 2, name: "StrandTip",
                translation: SIMD3<Float>(0, -0.05, 0), parent: rootNode)
            capNode.updateWorldTransform()
            rootNode.updateWorldTransform()
            model.nodes.append(contentsOf: [capNode, rootNode, tipNode])

            var j0 = VRMSpringJoint(node: baseIndex + 1)
            j0.stiffness = 2.0
            j0.dragForce = 0.0
            j0.gravityPower = 0.0
            j0.hitRadius = 0.01
            var spring = VRMSpring(name: "Sleeve")
            spring.joints = [j0, VRMSpringJoint(node: baseIndex + 2)]

            var sb = VRMSpringBone()
            sb.springs = [spring]
            // Horizontal capsule along X: p0 = (-0.1, 0, 0), p1 = (+0.1, 0, 0), r = 0.025 (R = 0.035).
            sb.syntheticColliders = [
                VRMCollider(
                    node: baseIndex,
                    shape: .capsule(offset: SIMD3<Float>(-0.1, 0, 0), radius: 0.025, tail: SIMD3<Float>(0.1, 0, 0))
                )
            ]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Reference
            system.collisionPolicy = policy
            system.captureReferenceTrace = true
            try system.populateSpringBoneData(model: model)

            func step(_ dt: TimeInterval) throws {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: dt, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
            }

            try step(1.0 / 30.0)
            rootNode.translation = SIMD3<Float>(1.0, 1.0 + rootYOffset, rootZEnd)
            rootNode.updateWorldTransform()
            try step(1.0 / 30.0)

            let currBuf = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr)
            let ptr = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
            return (ptr[1], ptr[0], try XCTUnwrap(system.latestReferenceStepTrace.first))
        }

        // Core sweep: tip cuts directly through the capsule axis (y = 1.0, axisApproach = 0 < 0.025).
        let coreEnh = try runCapsuleSweep(rootZStart: -0.045, rootZEnd: 0.020, rootYOffset: 0.05, policy: .enhanced)
        let contact = try XCTUnwrap(coreEnh.trace.bodyContacts.first)
        let impact = try XCTUnwrap(contact.timeOfImpact)
        let entry = simd_mix(SIMD3<Float>(1, 1, -0.045), coreEnh.trace.finalTail, SIMD3(repeating: impact))
        XCTAssertEqual(pointSegmentDistance(entry, [0.9, 1, 0], [1.1, 1, 0]), 0.035, accuracy: 1e-5)
        XCTAssertGreaterThan(contact.correctionDistance, 0)
        XCTAssertNil(contact.fallbackReason)
        XCTAssertLessThan(contact.residualDepth, 1e-6)
        let capDist = pointSegmentDistance(coreEnh.tip, SIMD3<Float>(0.9, 1.0, 0), SIMD3<Float>(1.1, 1.0, 0))
        XCTAssertEqual(simd_length(coreEnh.tip - coreEnh.root), 0.05, accuracy: 1e-4,
            "Swept capsule resolution must preserve exact 50 mm bone length")
        XCTAssertGreaterThanOrEqual(capDist, 0.035 - 1e-4,
            "Swept capsule resolution must clear R = 35 mm")
        XCTAssertLessThan(coreEnh.tip.z, -0.01,
            "Swept capsule must clamp core-penetrating sweep on the -z entry side")

        // Shallow graze: tip passes at y = 1.030 (axisApproach = 30 mm >= col.radius 25 mm, inside inflated 35 mm)
        // with endpoints outside R: depth gate must NOT snap the grazing strand.
        let grazeEnh = try runCapsuleSweep(rootZStart: -0.045, rootZEnd: 0.045, rootYOffset: 0.080, policy: .enhanced)
        let grazeStd = try runCapsuleSweep(rootZStart: -0.045, rootZEnd: 0.045, rootYOffset: 0.080, policy: .standard)
        XCTAssertTrue(grazeEnh.trace.bodyContacts.isEmpty)
        XCTAssertTrue(grazeStd.trace.bodyContacts.isEmpty)
        XCTAssertEqual(grazeEnh.tip, grazeStd.tip,
            "Solid-core depth gate must leave shallow bone-radius grazes bit-identical to standard")
    }

    func testGarmentSegmentSpanProtectionPreservesExactLength() throws {
        // Long 200 mm vertical garment link [0, 0.2, 0] -> [0, 0.0, 0] spanning an authored sphere
        // at [0.005, 0.1, 0] (r = 0.03, hitR = 0.005 => R = 0.035). Both endpoints are outside (100 mm away).
        func runSpan(policy: VRMSpringBoneCollisionPolicy) throws -> (root: SIMD3<Float>, tip: SIMD3<Float>) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            let baseIndex = model.nodes.count
            let sphereNode = try makeSyntheticNode(
                index: baseIndex, name: "Obstacle", translation: SIMD3<Float>(0.005, 0.1, 0), parent: nil)
            let rootNode = try makeSyntheticNode(
                index: baseIndex + 1, name: "SkirtRoot", translation: SIMD3<Float>(0, 0.2, 0), parent: nil)
            let tipNode = try makeSyntheticNode(
                index: baseIndex + 2, name: "SkirtTip", translation: SIMD3<Float>(0, -0.2, 0), parent: rootNode)
            sphereNode.updateWorldTransform()
            rootNode.updateWorldTransform()
            model.nodes.append(contentsOf: [sphereNode, rootNode, tipNode])

            var j0 = VRMSpringJoint(node: baseIndex + 1)
            j0.stiffness = 0.0
            j0.dragForce = 0.0
            j0.gravityPower = 0.0
            j0.hitRadius = 0.005
            var spring = VRMSpring(name: "Skirt")
            spring.joints = [j0, VRMSpringJoint(node: baseIndex + 2)]
            spring.colliderGroups = [0]

            var sb = VRMSpringBone()
            sb.colliders = [VRMCollider(node: baseIndex, shape: .sphere(offset: .zero, radius: 0.03))]
            sb.colliderGroups = [VRMColliderGroup(name: "Body", colliders: [0])]
            sb.springs = [spring]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)

            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Reference
            system.collisionPolicy = policy
            try system.populateSpringBoneData(model: model)

            let buffers = try XCTUnwrap(model.springBoneBuffers)
            XCTAssertTrue(buffers.updateCollisionAux([
                SpringBoneCollisionAux(flags: SpringBoneCollisionAux.segmentContact),
                SpringBoneCollisionAux(flags: SpringBoneCollisionAux.segmentContact)
            ]))

            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let ptr = try XCTUnwrap(buffers.bonePosCurr).contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
            return (ptr[0], ptr[1])
        }

        let std = try runSpan(policy: .standard)
        let enh = try runSpan(policy: .enhanced)
        let sphereCenter = SIMD3<Float>(0.005, 0.1, 0)

        // Standard misses the mid-span intersection.
        XCTAssertLessThan(pointSegmentDistance(sphereCenter, std.root, std.tip), 0.01)

        // Enhanced rotates the link onto the tangent cone: exact 200 mm length AND clear segment!
        XCTAssertEqual(simd_length(enh.tip - enh.root), 0.20, accuracy: 1e-4,
            "Segment-span protection must preserve exact 200 mm bone length")
        XCTAssertGreaterThanOrEqual(pointSegmentDistance(sphereCenter, enh.root, enh.tip), 0.035 - 1e-3,
            "Segment-span protection must clear the entire link outside R = 35 mm")
    }

    func testSkirtRingChordPassClearsSyntheticCapsuleWhilePreservingLength() throws {
        // Two adjacent skirt chains at x = -0.06 and x = +0.06 hanging from y = 0.8 to y = 0.6.
        // A vertical synthetic capsule sits right between them at x = 0, z = -0.01 (r = 0.025):
        // both endpoints are 60 mm away (clear), while the horizontal skirt chord cuts right through it.
        func runRingChord(policy: VRMSpringBoneCollisionPolicy, travelCap: Float? = nil) throws -> (leftRoot: SIMD3<Float>, leftTip: SIMD3<Float>, rightRoot: SIMD3<Float>, rightTip: SIMD3<Float>) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

            let baseIndex = model.nodes.count
            let legNode = try makeSyntheticNode(
                index: baseIndex, name: "SyntheticHandOrLeg", translation: SIMD3<Float>(0, 0.7, -0.01), parent: nil)
            let lRoot = try makeSyntheticNode(
                index: baseIndex + 1, name: "SkirtL_0", translation: SIMD3<Float>(-0.06, 0.8, 0), parent: nil)
            let lTip = try makeSyntheticNode(
                index: baseIndex + 2, name: "SkirtL_1", translation: SIMD3<Float>(0, -0.2, 0), parent: lRoot)
            let rRoot = try makeSyntheticNode(
                index: baseIndex + 3, name: "SkirtR_0", translation: SIMD3<Float>(0.06, 0.8, 0), parent: nil)
            let rTip = try makeSyntheticNode(
                index: baseIndex + 4, name: "SkirtR_1", translation: SIMD3<Float>(0, -0.2, 0), parent: rRoot)
            legNode.updateWorldTransform()
            lRoot.updateWorldTransform()
            rRoot.updateWorldTransform()
            model.nodes.append(contentsOf: [legNode, lRoot, lTip, rRoot, rTip])

            func makeSkirtChain(_ rIdx: Int, _ tIdx: Int, _ name: String) -> VRMSpring {
                var j0 = VRMSpringJoint(node: rIdx)
                j0.stiffness = 0.1
                j0.dragForce = 0.4
                j0.gravityPower = 0.0
                j0.hitRadius = 0.01
                var sp = VRMSpring(name: name)
                sp.tipTravelLimit = travelCap.map {
                    VRMSpringTipTravelLimit(maxDisplacementMeters: $0, chainLengthMeters: 0.2)
                }
                sp.joints = [j0, VRMSpringJoint(node: tIdx)]
                return sp
            }

            var sb = VRMSpringBone()
            sb.springs = [
                makeSkirtChain(baseIndex + 1, baseIndex + 2, "SkirtL"),
                makeSkirtChain(baseIndex + 3, baseIndex + 4, "SkirtR")
            ]
            sb.syntheticColliders = [
                VRMCollider(
                    node: baseIndex,
                    shape: .capsule(offset: SIMD3<Float>(0, -0.15, 0), radius: 0.025, tail: SIMD3<Float>(0, 0.15, 0))
                )
            ]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Reference
            system.collisionPolicy = policy
            try system.populateSpringBoneData(model: model)

            // Link bone 1 (SkirtL_1) <-> bone 3 (SkirtR_1) as circumferential ring neighbors,
            // then trigger a reference buffer rebuild via revision bump so chain enhancedFlags pick up bit 1.
            let buffers = try XCTUnwrap(model.springBoneBuffers)
            let aux: [SpringBoneCollisionAux] = [
                SpringBoneCollisionAux(),
                SpringBoneCollisionAux(ringLeft: SpringBoneSkirtRingDetector.noNeighbor, ringRight: 3, syntheticRadius: 0.01),
                SpringBoneCollisionAux(),
                SpringBoneCollisionAux(ringLeft: 1, ringRight: SpringBoneSkirtRingDetector.noNeighbor, syntheticRadius: 0.01)
            ]
            XCTAssertTrue(buffers.updateCollisionAux(aux))
            model.springBoneRevision &+= 1
            system.captureReferenceTrace = true

            for _ in 0..<3 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
                let trace = system.readReferenceStepTraceNow()
                let positions = try XCTUnwrap(buffers.bonePosCurr).contents().bindMemory(to: SIMD3<Float>.self, capacity: 4)
                XCTAssertEqual(trace.map(\.postProtectionTail), [positions[1], positions[3]])
            }

            let ptr = try XCTUnwrap(buffers.bonePosCurr).contents().bindMemory(to: SIMD3<Float>.self, capacity: 4)
            return (ptr[0], ptr[1], ptr[2], ptr[3])
        }

        let std = try runRingChord(policy: .standard)
        let enh = try runRingChord(policy: .enhanced)

        // Under .standard, both tips remain at z = 0 so the chord cuts through the capsule at z = -0.01.
        XCTAssertLessThan(abs(std.leftTip.z), 1e-4)
        XCTAssertLessThan(abs(std.rightTip.z), 1e-4)

        // Under .enhanced, Pass 2 pushes both skirt tips in +Z clear of the capsule while preserving exact 200 mm length!
        XCTAssertEqual(simd_length(enh.leftTip - enh.leftRoot), 0.20, accuracy: 1e-4)
        XCTAssertEqual(simd_length(enh.rightTip - enh.rightRoot), 0.20, accuracy: 1e-4)
        XCTAssertGreaterThan(enh.leftTip.z, 0.02, "Left skirt tip must clear the capsule via ring-chord pass")
        XCTAssertGreaterThan(enh.rightTip.z, 0.02, "Right skirt tip must clear the capsule via ring-chord pass")
        XCTAssertEqual(enh.leftTip.z, enh.rightTip.z, accuracy: 1e-4, "Symmetric chord push must be race-free and symmetric")

        // The chord pass moves tips after the main step, so it has to respect the chain travel cap too.
        let capped = try runRingChord(policy: .enhanced, travelCap: 0.01)
        XCTAssertEqual(simd_distance(capped.leftTip, [-0.06, 0.6, 0]), 0.01, accuracy: 2e-4)
        XCTAssertEqual(simd_distance(capped.rightTip, [0.06, 0.6, 0]), 0.01, accuracy: 2e-4)
    }

    func testCrossLevelRingNeighborsAreSanitizedAndNeverReadUninitializedMemory() throws {
        // Multi-level topology:
        //   - Level 0 Chain A (bones 0, 1): skirt panel at x = -0.06
        //   - Level 1 Chain B (bones 2, 3): nested tassel rooted on Chain A's tip (depends on bone 1)
        //   - Level 0 Chain C (bones 4, 5): sibling skirt panel at x = +0.06
        // Inject BOTH a cross-level link (bone 1 <-> bone 3) and a valid same-level link (bone 1 <-> bone 5).
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

        let baseIndex = model.nodes.count
        let legNode = try makeSyntheticNode(
            index: baseIndex, name: "SyntheticObstacle", translation: SIMD3<Float>(0, 0.7, -0.01), parent: nil)
        let aRoot = try makeSyntheticNode(
            index: baseIndex + 1, name: "SkirtA_0", translation: SIMD3<Float>(-0.06, 0.8, 0), parent: nil)
        let aTip = try makeSyntheticNode(
            index: baseIndex + 2, name: "SkirtA_1", translation: SIMD3<Float>(0, -0.2, 0), parent: aRoot)
        let bRoot = try makeSyntheticNode(
            index: baseIndex + 3, name: "NestedTassel_0", translation: SIMD3<Float>(0, -0.02, 0), parent: aTip)
        let bTip = try makeSyntheticNode(
            index: baseIndex + 4, name: "NestedTassel_1", translation: SIMD3<Float>(0, -0.1, 0), parent: bRoot)
        let cRoot = try makeSyntheticNode(
            index: baseIndex + 5, name: "SkirtC_0", translation: SIMD3<Float>(0.06, 0.8, 0), parent: nil)
        let cTip = try makeSyntheticNode(
            index: baseIndex + 6, name: "SkirtC_1", translation: SIMD3<Float>(0, -0.2, 0), parent: cRoot)
        legNode.updateWorldTransform()
        aRoot.updateWorldTransform()
        cRoot.updateWorldTransform()
        model.nodes.append(contentsOf: [legNode, aRoot, aTip, bRoot, bTip, cRoot, cTip])

        func makeChain(_ rIdx: Int, _ tIdx: Int, _ name: String) -> VRMSpring {
            var j0 = VRMSpringJoint(node: rIdx)
            j0.stiffness = 0.2
            j0.dragForce = 0.4
            j0.gravityPower = 0.0
            j0.hitRadius = 0.01
            var sp = VRMSpring(name: name)
            sp.joints = [j0, VRMSpringJoint(node: tIdx)]
            return sp
        }

        var sb = VRMSpringBone()
        sb.springs = [
            makeChain(baseIndex + 1, baseIndex + 2, "SkirtA"),
            makeChain(baseIndex + 3, baseIndex + 4, "NestedTassel"),
            makeChain(baseIndex + 5, baseIndex + 6, "SkirtC")
        ]
        sb.syntheticColliders = [
            VRMCollider(
                node: baseIndex,
                shape: .capsule(offset: SIMD3<Float>(0, -0.15, 0), radius: 0.025, tail: SIMD3<Float>(0, 0.15, 0))
            )
        ]
        model.springBone = sb
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        system.collisionPolicy = .enhanced
        try system.populateSpringBoneData(model: model)

        let buffers = try XCTUnwrap(model.springBoneBuffers)
        // Bone 1 (level 0) gets cross-level ringLeft = 3 (level 1) and same-level ringRight = 5 (level 0).
        // Bone 3 (level 1) gets cross-level ringRight = 1 (level 0).
        // Bone 5 (level 0) gets same-level ringLeft = 1 (level 0).
        let aux: [SpringBoneCollisionAux] = [
            SpringBoneCollisionAux(),
            SpringBoneCollisionAux(ringLeft: 3, ringRight: 5, syntheticRadius: 0.01),
            SpringBoneCollisionAux(),
            SpringBoneCollisionAux(ringLeft: SpringBoneSkirtRingDetector.noNeighbor, ringRight: 1, syntheticRadius: 0.01),
            SpringBoneCollisionAux(),
            SpringBoneCollisionAux(ringLeft: 1, ringRight: SpringBoneSkirtRingDetector.noNeighbor, syntheticRadius: 0.01)
        ]
        XCTAssertTrue(buffers.updateCollisionAux(aux))
        model.springBoneRevision &+= 1

        for _ in 0..<3 {
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        // Verify genuinely 2 dependency levels and exact level-0-only ring activation.
        XCTAssertEqual(system.referenceState.levelRanges.count, 2,
            "Nested tassel chain must form a second topological dependency level")
        XCTAssertEqual(system.referenceState.levelHasRingNeighbors, [true, false],
            "Only level 0 has valid same-level ring neighbors; cross-level link must be stripped")

        // Verify sanitized reference aux stripped both cross-level links while keeping same-level 1 <-> 5.
        let sanitizedBuf = try XCTUnwrap(system.referenceState.collisionAuxBuffer)
        let sanitized = sanitizedBuf.contents().bindMemory(to: SpringBoneCollisionAux.self, capacity: 6)
        XCTAssertEqual(sanitized[1].ringLeft, SpringBoneSkirtRingDetector.noNeighbor,
            "Cross-level link 1 -> 3 (level 0 -> level 1) must be stripped")
        XCTAssertEqual(sanitized[1].ringRight, 5,
            "Same-level link 1 -> 5 (level 0 -> level 0) must be preserved")
        XCTAssertEqual(sanitized[3].ringRight, SpringBoneSkirtRingDetector.noNeighbor,
            "Cross-level link 3 -> 1 (level 1 -> level 0) must be stripped")
        XCTAssertEqual(sanitized[5].ringLeft, 1,
            "Same-level link 5 -> 1 (level 0 -> level 0) must be preserved")

        // Verify all 6 bone positions are finite, exact length, and the valid same-level chord deflected in +Z.
        let posPtr = try XCTUnwrap(buffers.bonePosCurr).contents().bindMemory(to: SIMD3<Float>.self, capacity: 6)
        for b in 0..<6 {
            XCTAssertTrue(posPtr[b].x.isFinite && posPtr[b].y.isFinite && posPtr[b].z.isFinite,
                "Bone \(b) must remain finite with no uninitialized memory reads")
        }
        XCTAssertEqual(simd_length(posPtr[1] - posPtr[0]), 0.20, accuracy: 1e-4)
        XCTAssertEqual(simd_length(posPtr[3] - posPtr[2]), 0.10, accuracy: 1e-4)
        XCTAssertEqual(simd_length(posPtr[5] - posPtr[4]), 0.20, accuracy: 1e-4)
        XCTAssertGreaterThan(posPtr[1].z, 0.02, "Same-level skirt chord A <-> C must still clear the capsule")
        XCTAssertGreaterThan(posPtr[5].z, 0.02, "Same-level skirt chord A <-> C must still clear the capsule")
    }

    // MARK: - 4. Phase E: Body Tissue (Bust), Cosmetics, and Nested Accessories

    func testImportedTissueRequiresMatchingMetadataAndJointPair() throws {
        let json = """
        {"asset":{"version":"2.0"},"extras":{"adultMotion":{"chains":{
          "Seat":{"region":"buttocks","root":0,"tip":1},
          "Stale":{"region":"thighs","root":2,"tip":99},
          "Sleeve":{"region":"clothing","root":4,"tip":5}
        }}},"extensions":{"VRMC_springBone":{"springs":[
          {"name":"Seat","joints":[{"node":0},{"node":1}]},
          {"name":"Stale","joints":[{"node":2},{"node":3}]},
          {"name":"Sleeve","joints":[{"node":4},{"node":5}]},
          {"name":"leftThigh","joints":[{"node":6},{"node":7}]}
        ]}}}
        """
        let document = try JSONDecoder().decode(GLTFDocument.self, from: Data(json.utf8))
        let result = try VRMExtensionParser().parseCosmeticExtensions(document: document)
        XCTAssertEqual(result.springBone?.springs.map(\.excludeSyntheticColliders), [true, false, false, false])
    }

    func testNeighborContactProtectsHairAndSleevesWithoutPushingTissue() throws {
        for mode in [VRMSpringBoneIntegrationMode.vrm1Reference, .vrm1Fixed60] {
            for policy in [VRMSpringBoneCollisionPolicy.standard, .enhanced] {
                let context = "\(mode) \(policy)"
                let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
                model.device = device
                var sb = VRMSpringBone()
                // Internal chains without assigned groups must ignore this authored sphere.
                let anchor = try makeSyntheticNode(
                    index: model.nodes.count, name: "Anchor", translation: [0, 1, 0], parent: nil)
                model.nodes.append(anchor)
                sb.colliders = [VRMCollider(node: anchor.index, shape: .sphere(offset: [-0.025, -0.08, 0], radius: 0.05))]
                sb.colliderGroups = [VRMColliderGroup(colliders: [0]), VRMColliderGroup(colliders: [])]
                // Identical spring geometry for tissue and visible hair. No host synthetics.
                for (i, name) in ["Tissue", "Hair", "Sleeve", "Bust", "Ghost"].enumerated() {
                    let x: Float = i == 2 ? 0.25 : i == 4 ? 0.5 : 0
                    let root = try makeSyntheticNode(
                        index: model.nodes.count, name: name, translation: [x, 1, 0], parent: nil)
                    let tip = try makeSyntheticNode(
                        index: root.index + 1, name: name + "Tip", translation: [0, -0.08, 0], parent: root)
                    model.nodes.append(contentsOf: [root, tip])
                    var spring = VRMSpring(name: name)
                    spring.excludeSyntheticColliders = i == 0
                    if spring.allowsSyntheticColliders { spring.colliderGroups = [1] }
                    spring.joints = [VRMSpringJoint(node: root.index), VRMSpringJoint(node: tip.index)]
                    spring.joints[0].hitRadius = 0.005
                    sb.springs.append(spring)
                }
                model.updateNodeTransforms()
                model.springBone = sb
                try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)
                let system = try SpringBoneComputeSystem(device: device)
                system.quality = .ultra
                system.integrationMode = mode
                system.collisionPolicy = policy
                system.captureReferenceTrace = true
                try system.populateSpringBoneData(model: model)
                var ghost = SphereCollider(center: [0.475, 0.92, 0], radius: 0.05)
                ghost.responseScale = 0
                let neighbor = ForeignColliderSnapshot(
                    spheres: [SphereCollider(center: [-0.025, 0.92, 0], radius: 0.05), ghost],
                    capsules: [CapsuleCollider(p0: [0.225, 0.92, -0.1], p1: [0.225, 0.92, 0.1], radius: 0.05)])
                func tick(rate: Double = 60) {
                    system.update(model: model, deltaTime: 1.0 / rate)
                    system.waitForPendingFrame()
                    system.writeBonesToNodes(model: model)
                }
                // A previous partner on the opposite side must not sweep through
                // the tip when a new neighbor takes the same slot.
                for x: Float in [-0.2, 0.2] {
                    system.setForeignColliders(ForeignColliderSnapshot(
                        spheres: [SphereCollider(center: [x, 0.92, 0], radius: 0.05)]))
                    tick()
                    XCTAssertLessThan(try XCTUnwrap(system.latestSolverSnapshot().first {
                        $0.chainName == "Hair"
                    }).tipDisplacementFromRest, 1e-5, context)
                }
                system.setForeignColliders(neighbor)
                tick()
                let chains = system.latestSolverSnapshot()
                XCTAssertEqual(chains.count, 5, context)
                guard chains.count == 5 else { continue }
                for i in [0, 3, 4] {
                    XCTAssertLessThan(chains[i].tipDisplacementFromRest, 1e-5, "\(context) \(i)")
                }
                for i in [1, 2] {
                    if policy == .enhanced {
                        XCTAssertGreaterThan(chains[i].tipDisplacementFromRest, 0.01, "\(context) \(i)")
                    } else {
                        XCTAssertLessThan(chains[i].tipDisplacementFromRest, 1e-5, "\(context) \(i)")
                    }
                }
                let trace = system.latestReferenceStepTrace
                XCTAssertEqual(trace.count, 5)
                for (i, sample) in trace.enumerated() {
                    XCTAssertTrue(sample.bodyContacts.isEmpty)
                    XCTAssertEqual(sample.finalTail, sample.tailBeforeColliders)
                    XCTAssertEqual(sample.postProtectionTail != sample.finalTail,
                                   policy == .enhanced && [1, 2].contains(i), "\(context) \(i)")
                }
                if mode == .vrm1Fixed60 && policy == .enhanced {
                    for rate in [30, 60, 90, 120] {
                        system.setForeignColliders(ForeignColliderSnapshot())
                        for _ in 0..<rate { tick(rate: Double(rate)) }
                        let hair = try XCTUnwrap(system.latestSolverSnapshot().first { $0.chainName == "Hair" })
                        XCTAssertLessThan(hair.tipDisplacementFromRest, 0.001, "Recovery at \(rate) fps")
                        system.setForeignColliders(neighbor)
                        for _ in 0..<(rate / 30) { tick(rate: Double(rate)) }
                        let moved = try XCTUnwrap(system.latestSolverSnapshot().first { $0.chainName == "Hair" })
                        XCTAssertGreaterThan(moved.tipDisplacementFromRest, 0.01, "Contact at \(rate) fps")
                    }
                }
                system.setForeignColliders(ForeignColliderSnapshot())
                for _ in 0..<60 { tick() }
                for chain in system.latestSolverSnapshot() {
                    XCTAssertLessThan(chain.tipDisplacementFromRest, 0.001, "\(context) \(chain.chainName ?? "")")
                }
            }
        }
    }

    func testChainExclusionPreservesRestPoseHairProtectionAndAuthoredOrder() throws {
        for mode in [VRMSpringBoneIntegrationMode.vrm1Reference, .vrm1Fixed60] {
            for policy in [VRMSpringBoneCollisionPolicy.standard, .enhanced] {
                let context = "\(mode) \(policy)"
                let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
                model.device = device
                let anchor = try makeSyntheticNode(
                    index: model.nodes.count, name: "Anchor", translation: [0, 1, 0], parent: nil)
                model.nodes.append(anchor)
                var sb = VRMSpringBone()
                sb.syntheticColliders = [
                    VRMCollider(node: anchor.index, shape: .sphere(offset: [-0.025, -0.08, 0], radius: 0.05))
                ]
                sb.colliders = [
                    VRMCollider(node: anchor.index, shape: .sphere(offset: [0.225, -0.08, 0], radius: 0.05)),
                    VRMCollider(node: anchor.index, shape: .sphere(offset: [1, 0, 0], radius: 0.05))
                ]
                sb.colliderGroups = [VRMColliderGroup(colliders: [0]), VRMColliderGroup(colliders: [1])]

                // The first two tips coincide inside the generated sphere. The third
                // exercises an authored collision on another excluded chain.
                for (i, name) in ["rightThigh", "Hair", "lowerAbdomen"].enumerated() {
                    let root = try makeSyntheticNode(
                        index: model.nodes.count, name: name, translation: [i == 2 ? 0.25 : 0, 0, 0], parent: anchor)
                    let tip = try makeSyntheticNode(
                        index: root.index + 1, name: name + "Tip", translation: [0, -0.08, 0], parent: root)
                    model.nodes.append(contentsOf: [root, tip])
                    var spring = VRMSpring(name: name)
                    spring.joints = [VRMSpringJoint(node: root.index), VRMSpringJoint(node: tip.index)]
                    spring.joints[0].hitRadius = 0.005
                    if i == 2 { spring.colliderGroups = [1, 0] }
                    sb.springs.append(spring)
                }
                for node in model.nodes where node.parent == nil { node.updateWorldTransform() }
                model.springBone = sb
                try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)
                model.springBone?.springs[0].excludeSyntheticColliders = true
                model.springBone?.springs[2].excludeSyntheticColliders = true

                let system = try SpringBoneComputeSystem(device: device)
                system.quality = .ultra
                system.integrationMode = mode
                system.collisionPolicy = policy
                system.captureReferenceTrace = true
                try system.populateSpringBoneData(model: model)
                system.setForeignColliders(ForeignColliderSnapshot(
                    spheres: [SphereCollider(center: [0.30, 0.92, 0], radius: 0.06)]))
                system.update(model: model, deltaTime: 1.0 / 60.0)
                system.waitForPendingFrame()
                system.writeBonesToNodes(model: model)

                let chains = system.latestSolverSnapshot()
                XCTAssertEqual(chains.map(\.chainName), sb.springs.map(\.name), context)
                guard chains.count == 3 else { continue }
                XCTAssertLessThan(chains[0].tipDisplacementFromRest, 1e-5, context)
                XCTAssertLessThan(model.nodes[sb.springs[0].joints[0].node].rotation.angle, 1e-5, context)
                XCTAssertGreaterThan(chains[2].tipDisplacementFromRest, 0.01, context)
                if policy == .enhanced {
                    XCTAssertGreaterThan(chains[1].tipDisplacementFromRest, 0.01, context)
                } else {
                    XCTAssertLessThan(chains[1].tipDisplacementFromRest, 1e-5, context)
                }

                let trace = system.latestReferenceStepTrace
                XCTAssertEqual(trace, system.readReferenceStepTraceNow(), context)
                XCTAssertEqual(trace.map(\.postProtectionTail), chains.map { $0.worldPositions[1] }, context)
                guard trace.count == 3 else { continue }
                XCTAssertTrue(trace[0].bodyContacts.isEmpty)
                XCTAssertTrue(trace[2].bodyContacts.isEmpty)
                if policy == .enhanced {
                    let contact = try XCTUnwrap(trace[1].bodyContacts.first)
                    XCTAssertNil(contact.timeOfImpact)
                    XCTAssertNil(contact.fallbackReason)
                    XCTAssertGreaterThan(contact.correctionDistance, 0)
                } else {
                    XCTAssertTrue(trace[1].bodyContacts.isEmpty)
                }
                XCTAssertEqual(trace[0].postProtectionTail, trace[0].finalTail, context)
                XCTAssertEqual(trace[1].finalTail, trace[1].tailBeforeColliders, context)
                XCTAssertEqual(trace[1].postProtectionTail != trace[1].finalTail, policy == .enhanced, context)
                XCTAssertEqual(trace[2].tailsAfterEachCollider, [trace[2].tailBeforeColliders, trace[2].finalTail], context)
                XCTAssertNotEqual(trace[2].finalTail, trace[2].tailBeforeColliders, context)
                XCTAssertEqual(trace[2].postProtectionTail, trace[2].finalTail, context)
            }
        }
    }

    func testBustBodyTissueExemptFromSyntheticCollidersInEnhancedReference() throws {
        func runBust(policy: VRMSpringBoneCollisionPolicy) throws -> SIMD3<Float> {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            let humanoid = try XCTUnwrap(model.humanoid)
            let chestIdx = try XCTUnwrap(humanoid.getBoneNode(.chest))
            let chestNode = model.nodes[chestIdx]
            for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

            let baseIndex = model.nodes.count
            let bustRoot = try makeSyntheticNode(
                index: baseIndex, name: "Bust_L_0",
                translation: SIMD3<Float>(0.05, 0.0, 0.06), parent: chestNode)
            let bustTip = try makeSyntheticNode(
                index: baseIndex + 1, name: "Bust_L_1",
                translation: SIMD3<Float>(0, -0.04, 0.04), parent: bustRoot)
            chestNode.updateWorldTransform()
            model.nodes.append(contentsOf: [bustRoot, bustTip])

            var j0 = VRMSpringJoint(node: baseIndex)
            j0.stiffness = 0.8
            j0.dragForce = 0.4
            j0.gravityPower = 0.5
            j0.hitRadius = 0.02
            var spring = VRMSpring(name: "Bust_L")
            spring.joints = [j0, VRMSpringJoint(node: baseIndex + 1)]

            var sb = VRMSpringBone()
            sb.springs = [spring]
            // Large synthetic sphere overlapping the bust tip directly.
            sb.syntheticColliders = [
                VRMCollider(node: chestIdx, shape: .sphere(offset: SIMD3<Float>(0.05, -0.04, 0.09), radius: 0.08))
            ]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .vrm1Reference
            system.collisionPolicy = policy
            try system.populateSpringBoneData(model: model)

            for _ in 0..<5 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            let ptr = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr).contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
            return ptr[1]
        }

        let std = try runBust(policy: .standard)
        let enh = try runBust(policy: .enhanced)
        XCTAssertEqual(enh, std,
            "Bust body-tissue chains must be exempt from synthetic colliders (bit-identical between .standard and .enhanced)")
    }

    func testCosmeticAttachmentBindingsAndNestedAccessoryPreserveLengthInEnhancedReference() throws {
        func runCosmetic(
            binding: VRMCosmeticColliderBinding,
            policy: VRMSpringBoneCollisionPolicy,
            excludeSyntheticColliders: Bool = false
        ) throws -> (tipPos: SIMD3<Float>, rootPos: SIMD3<Float>, obstacleCenter: SIMD3<Float>) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.device = device
            let humanoid = try XCTUnwrap(model.humanoid)
            let headIdx = try XCTUnwrap(humanoid.getBoneNode(.head))
            let headNode = model.nodes[headIdx]
            for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

            // Host carries one synthetic sphere directly overlapping the cosmetic ponytail tip.
            let obstacleOffset = SIMD3<Float>(0.0, -0.08, -0.05)
            var hostSB = VRMSpringBone()
            hostSB.syntheticColliders = [
                VRMCollider(node: headIdx, shape: .sphere(offset: obstacleOffset, radius: 0.06))
            ]
            model.springBone = hostSB
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)

            // Build a 2-joint cosmetic ponytail attached to head.
            let cRoot = VRMNode(index: 0, name: "PonytailRoot", translation: SIMD3<Float>(0, 0, -0.06))
            let cTip = VRMNode(index: 1, name: "PonytailTip", translation: SIMD3<Float>(0, -0.08, 0))
            cTip.setParentOffline(cRoot)
            cRoot.children.append(cTip)
            var cJ0 = VRMSpringJoint(node: 0)
            cJ0.stiffness = 0.5
            cJ0.dragForce = 0.3
            cJ0.gravityPower = 0.5
            cJ0.hitRadius = 0.01
            var cSpring = VRMSpring(name: "CosmeticPonytail")
            cSpring.excludeSyntheticColliders = excludeSyntheticColliders
            cSpring.joints = [cJ0, VRMSpringJoint(node: 1)]
            var cSB = VRMSpringBone()
            cSB.springs = [cSpring]

            let cosmetic = VRMCosmeticAsset(
                name: "Ponytail",
                specVersion: .v1_0,
                nodes: [cRoot, cTip],
                meshes: [],
                materials: [],
                textures: [],
                skins: [],
                rootNodeIndices: [0],
                humanoid: nil,
                springBone: cSB,
                faceLandmarks: nil,
                pbrFallbackMaterialIndices: [],
                estimatedBufferBytes: 1024
            )
            _ = try model.attach(cosmetic, to: .head, options: VRMAttachmentOptions(colliderBinding: binding))
            let instance = try XCTUnwrap(model.attachments.last)

            var config = RendererConfig()
            config.sampleCount = 1
            config.strict = .off
            config.synchronousSpringBone = true
            let renderer = VRMRenderer(device: device, config: config)
            renderer.enableSpringBone = true
            renderer.springBoneIntegrationMode = .vrm1Reference
            renderer.springBoneCollisionPolicy = policy
            renderer.simulationDeltaTime = 1.0 / 60.0
            renderer.loadModelWithoutWarmup(model)

            for _ in 0..<8 {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                renderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)
            }

            let obstacleWorld = headNode.worldPosition
                + SpringBoneBoneGeometry.upperLeft3x3(headNode.worldMatrix) * obstacleOffset
            return (instance.nodes[1].worldPosition, instance.nodes[0].worldPosition, obstacleWorld)
        }

        let allEnh = try runCosmetic(binding: .allHostColliders, policy: .enhanced)
        let allStd = try runCosmetic(binding: .allHostColliders, policy: .standard)
        let excluded = try runCosmetic(binding: .allHostColliders, policy: .enhanced, excludeSyntheticColliders: true)
        XCTAssertEqual(excluded.tipPos, allStd.tipPos)
        let onlyEnh = try runCosmetic(binding: .cosmeticOnly, policy: .enhanced)
        let onlyStd = try runCosmetic(binding: .cosmeticOnly, policy: .standard)

        // `.allHostColliders` under `.enhanced` deflects outside the host synthetic sphere (R=70 mm) and keeps exact 80 mm length.
        XCTAssertEqual(simd_length(allEnh.tipPos - allEnh.rootPos), 0.08, accuracy: 1e-4)
        XCTAssertGreaterThanOrEqual(simd_length(allEnh.tipPos - allEnh.obstacleCenter), 0.07 - 1e-3,
            "Cosmetic with .allHostColliders must be protected by host synthetic colliders in enhanced reference")
        XCTAssertLessThan(simd_length(allStd.tipPos - allStd.obstacleCenter), 0.03,
            "Standard mode skips host synthetic colliders on cosmetic ponytail")

        // `.cosmeticOnly` receives zero host synthetic colliders -> bit-identical to `.standard`.
        XCTAssertEqual(onlyEnh.tipPos, onlyStd.tipPos,
            "Cosmetic with .cosmeticOnly must remain bit-identical between .standard and .enhanced")
    }

    // MARK: - 5. Phase B & F: AvatarSample_A Greeting Across 30/60/90/120 FPS

    private struct GreetingMetrics {
        var deepHairChest: Int = 0
        var totalSamples: Int = 0
        var worstDepthMm: Float = 0
        var maxLengthDriftMm: Float = 0
        var nanCount: Int = 0
        var avgStepMs: Double = 0
    }

    private func measureAvatarGreeting(
        modelFile: String,
        vrmaRelPath: String,
        fps: Double,
        durationSeconds: Double,
        mode: VRMSpringBoneIntegrationMode,
        policy: VRMSpringBoneCollisionPolicy
    ) async throws -> GreetingMetrics {
        let modelPath = getTestModelPath(modelFile)
        let vrmaPath = getTestModelPath(vrmaRelPath)
        try requireFixture(modelPath, hint: modelFile)
        try requireFixture(vrmaPath, hint: vrmaRelPath)

        let model = try await VRMModel.load(
            from: URL(fileURLWithPath: modelPath),
            device: device,
            options: VRMLoadingOptions(augmentSpringBoneColliders: true)
        )
        let clip = try VRMAnimationLoader.loadVRMA(from: URL(fileURLWithPath: vrmaPath), model: model)
        let player = AnimationPlayer()
        player.load(clip)
        player.play()

        var config = RendererConfig()
        config.sampleCount = 1
        config.strict = .off
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.springBoneQuality = .ultra
        renderer.springBoneIntegrationMode = mode
        renderer.springBoneCollisionPolicy = policy
        renderer.simulationDeltaTime = 1.0 / fps
        renderer.loadModel(model)

        let humanoid = try XCTUnwrap(model.humanoid)
        let springBone = try XCTUnwrap(model.springBone)
        let oracle = authoredChestSpheres(model: model, humanoid: humanoid)

        var hairJoints: [Int] = []
        for spring in springBone.springs where (spring.name ?? "").lowercased().contains("hair") {
            for (i, joint) in spring.joints.enumerated() where i > 0 {
                hairJoints.append(joint.node)
            }
        }

        let frames = max(1, Int((durationSeconds * fps).rounded()))
        let dt = Float(1.0 / fps)
        var metrics = GreetingMetrics()
        let startTime = CACurrentMediaTime()

        for _ in 0..<frames {
            player.update(deltaTime: dt, model: model)
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            while cb.status != .completed && cb.status != .error { await Task.yield() }
            XCTAssertEqual(cb.status, .completed)

            let drift = try maxBoneLengthDrift(model: model, renderer: renderer) * 1000.0
            if drift > metrics.maxLengthDriftMm { metrics.maxLengthDriftMm = drift }

            var worldSpheres: [(center: SIMD3<Float>, r: Float)] = []
            for o in oracle where o.node < model.nodes.count {
                let node = model.nodes[o.node]
                let rot = SpringBoneBoneGeometry.upperLeft3x3(node.worldMatrix)
                worldSpheres.append((node.worldPosition + rot * o.offset, o.radius))
            }

            for jn in hairJoints where jn < model.nodes.count {
                let p = model.nodes[jn].worldPosition
                if !p.x.isFinite || !p.y.isFinite || !p.z.isFinite {
                    metrics.nanCount += 1
                    continue
                }
                metrics.totalSamples += 1
                for s in worldSpheres {
                    let depth = s.r - simd_length(p - s.center)
                    if depth > 0.005 {
                        metrics.deepHairChest += 1
                        let mm = depth * 1000.0
                        if mm > metrics.worstDepthMm { metrics.worstDepthMm = mm }
                    }
                }
            }
        }

        metrics.avgStepMs = (CACurrentMediaTime() - startTime) * 1000.0 / Double(frames)
        return metrics
    }

    func testAvatarSampleAGreetingZeroDeepHairPenetrationsAcrossFourFrameRates() async throws {
        let emote = "VRMA_Avatar_Mega_Pack/Action_Greeting.vrma"
        try requireFixture(getTestModelPath(emote), hint: emote)
        try requireFixture(getTestModelPath(testVRM10Filename), hint: testVRM10Filename)

        print("\n=== AvatarSample_A Action_Greeting: Reference Standard vs Enhanced vs Fixed 60 Hz Enhanced ===")
        print("FPS | Ref-Std deep (worst mm, drift mm) | Ref-Enh deep (worst mm, drift mm) | Fixed-Enh deep (drift mm)")
        for fps in [30.0, 60.0, 90.0, 120.0] {
            let duration = 200.0 / 30.0  // 6.67 s full greeting clip
            let refStd = try await measureAvatarGreeting(
                modelFile: testVRM10Filename, vrmaRelPath: emote, fps: fps,
                durationSeconds: duration, mode: .vrm1Reference, policy: .standard)
            let refEnh = try await measureAvatarGreeting(
                modelFile: testVRM10Filename, vrmaRelPath: emote, fps: fps,
                durationSeconds: duration, mode: .vrm1Reference, policy: .enhanced)
            let fixedEnh = try await measureAvatarGreeting(
                modelFile: testVRM10Filename, vrmaRelPath: emote, fps: fps,
                durationSeconds: duration, mode: .vrm1Fixed60, policy: .enhanced)

            print(String(
                format: "%3.0f | %4d (%5.1f mm, %5.2f mm)        | %4d (%5.1f mm, %5.2f mm)        | %4d (%5.2f mm)",
                fps,
                refStd.deepHairChest, refStd.worstDepthMm, refStd.maxLengthDriftMm,
                refEnh.deepHairChest, refEnh.worstDepthMm, refEnh.maxLengthDriftMm,
                fixedEnh.deepHairChest, fixedEnh.maxLengthDriftMm
            ))

            for (mode, metrics) in [("raw", refEnh), ("fixed 60 Hz", fixedEnh)] {
                let context = "\(mode) enhanced at \(fps) FPS"
                XCTAssertGreaterThan(metrics.totalSamples, 0, context)
                XCTAssertEqual(metrics.nanCount, 0, context)
                XCTAssertEqual(metrics.deepHairChest, 0, "\(context) must avoid deep hair penetrations")
                XCTAssertLessThan(metrics.maxLengthDriftMm, 0.25, "\(context) must preserve bone length")
            }
        }
    }

    // MARK: - 6. Phase F: AvatarSample Corpus Benchmark & Validation

    func testAvatarSampleCorpusEnhancedReferenceBenchmark() async throws {
        let emote = "VRMA_Avatar_Mega_Pack/Action_Greeting.vrma"
        try requireFixture(getTestModelPath(emote), hint: emote)

        let candidates = [
            "AvatarSample_A_1.0.vrm.glb",
            "AvatarSample_H_1.0.vrm",
            "AvatarSample_K_1.0.vrm",
            "AvatarSample_M_1.0.vrm",
            "AvatarSample_O_1.0.vrm",
            "AvatarSample_U_1.0.vrm.glb",
            "vroid_default_F_1_0.vrm"
        ]
        let available = candidates.filter { FileManager.default.fileExists(atPath: getTestModelPath($0)) }
        guard !available.isEmpty else {
            throw XCTSkip("No AvatarSample VRM 1.0 fixtures available in workspace")
        }

        print("\n=== Phase F AvatarSample Corpus @ 30 FPS (Action_Greeting, 120 frames) ===")
        print("Avatar                      | Ref-Std deep | Ref-Enh deep | Ref-Enh drift (mm) | Ref-Enh ms/f | Fixed-Enh drift (mm) | Fixed-Enh ms/f")
        for file in available {
            let refStd = try await measureAvatarGreeting(
                modelFile: file, vrmaRelPath: emote, fps: 30.0,
                durationSeconds: 4.0, mode: .vrm1Reference, policy: .standard)
            let refEnh = try await measureAvatarGreeting(
                modelFile: file, vrmaRelPath: emote, fps: 30.0,
                durationSeconds: 4.0, mode: .vrm1Reference, policy: .enhanced)
            let fixedEnh = try await measureAvatarGreeting(
                modelFile: file, vrmaRelPath: emote, fps: 30.0,
                durationSeconds: 4.0, mode: .vrm1Fixed60, policy: .enhanced)

            print(String(
                format: "%-27s | %12d | %12d | %18.3f | %12.3f | %18.3f | %12.3f",
                (file as NSString).utf8String!,
                refStd.deepHairChest,
                refEnh.deepHairChest,
                refEnh.maxLengthDriftMm,
                refEnh.avgStepMs,
                fixedEnh.maxLengthDriftMm,
                fixedEnh.avgStepMs
            ))

            for (mode, metrics) in [("raw", refEnh), ("fixed 60 Hz", fixedEnh)] {
                let context = "\(file) \(mode) enhanced"
                XCTAssertGreaterThan(metrics.totalSamples, 0, context)
                XCTAssertEqual(metrics.nanCount, 0, context)
                XCTAssertLessThan(metrics.maxLengthDriftMm, 0.25, "\(context) must preserve bone length")
            }
            XCTAssertLessThanOrEqual(refEnh.deepHairChest, refStd.deepHairChest,
                "\(file): enhanced reference must not regress deep hair-chest penetrations vs standard")
        }
    }

    // MARK: - 7. Phase D Real-Avatar Torso, Upper-Arm, Sleeve & Skirt Validation

    func testHairRecoversAfterJumpWithUpperArmProtection() async throws {
        let avatar = getTestModelPath("AvatarSample_H_1.0.vrm")
        let motion = getTestModelPath("VRMA_Avatar_Mega_Pack/Action_Jump.vrma")
        try requireFixture(avatar, hint: "AvatarSample H")
        try requireFixture(motion, hint: "Action_Jump")

        func replay(_ policy: VRMSpringBoneCollisionPolicy) async throws -> [SIMD3<Float>] {
            let model = try await VRMModel.load(
                from: URL(fileURLWithPath: avatar), device: device,
                options: .init(augmentSpringBoneColliders: true))
            let springBone = try XCTUnwrap(model.springBone)
            let chain = try XCTUnwrap(springBone.springs.firstIndex { spring in
                guard let tip = spring.joints.last else { return false }
                return model.nodes[tip.node].name == "J_Sec_Hair6_09_end"
            })
            let armNode = try XCTUnwrap(model.humanoid?.getBoneNode(.rightUpperArm))
            let arm = try XCTUnwrap(springBone.syntheticColliders.first {
                if case .capsule = $0.shape { return $0.node == armNode }
                return false
            })

            let player = AnimationPlayer()
            player.load(try VRMAnimationLoader.loadVRMA(from: URL(fileURLWithPath: motion), model: model))
            player.applyRootMotion = true
            player.isLooping = false
            player.update(deltaTime: 0, model: model)
            let renderer = VRMRenderer(device: device, config: .init(synchronousSpringBone: true))
            renderer.springBoneIntegrationMode = .vrm1Fixed60
            renderer.springBoneCollisionPolicy = policy
            renderer.simulationDeltaTime = 1.0 / 60
            renderer.captureSpringBoneReferenceTrace = true
            renderer.loadModel(model)
            renderer.enableSpringBone = true

            var tips: [SIMD3<Float>] = []
            var minSpan = Float.infinity
            var minTail = Float.infinity
            var maxCorrection: Float = 0
            var maxLengthError: Float = 0
            for frame in 0..<900 {
                player.update(deltaTime: frame < 40 ? 0 : 1.0 / 60, model: model)
                model.updateNodeTransforms()
                let capsule = try XCTUnwrap(SpringBoneContactColliderSet.worldCapsule(arm, model: model))
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                renderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                while cb.status != .completed && cb.status != .error { await Task.yield() }
                if let error = cb.error { throw error }

                let links = renderer.latestSpringBoneReferenceTrace.filter { $0.chainIndex == chain }
                XCTAssertEqual(links.count, 6)
                for link in links {
                    let tail = link.postProtectionTail
                    let head = link.headPosition
                    let span = CrowdContactClamp.segmentDistance(head, tail, capsule.p0, capsule.p1) - capsule.radius
                    let clearance = pointSegmentDistance(tail, capsule.p0, capsule.p1) - capsule.radius
                    let correction = simd_distance(link.finalTail, tail)
                    let lengthError = abs(simd_distance(head, tail) - link.boneLength)
                    XCTAssertTrue(span.isFinite && clearance.isFinite && correction.isFinite && lengthError.isFinite)
                    minSpan = min(minSpan, span)
                    minTail = min(minTail, clearance)
                    maxCorrection = max(maxCorrection, correction)
                    maxLengthError = max(maxLengthError, lengthError)
                }
                tips.append(try XCTUnwrap(links.last).postProtectionTail)
            }
            XCTAssertTrue(player.isFinished)
            print("[H jump \(policy)] arm span=\(minSpan * 1000) mm, endpoint=\(minTail * 1000) mm, "
                + "peak correction=\(maxCorrection * 1000) mm, length error=\(maxLengthError * 1000) mm")
            XCTAssertLessThan(maxLengthError, 1e-5)
            if policy == .enhanced {
                XCTAssertGreaterThanOrEqual(minSpan, -0.0001)
                XCTAssertGreaterThanOrEqual(minTail, 0.010, "Retain the strand's 10.8 mm endpoint margin")
                XCTAssertLessThan(maxCorrection, 0.050, "Recovery must not snap a whole link across the arm")
            } else {
                XCTAssertLessThan(minSpan, -0.010, "The unprotected jump must cross the arm")
            }
            return tips
        }

        let standard = try await replay(.standard)
        let enhanced = try await replay(.enhanced)
        let offsets = zip(standard, enhanced).map { simd_distance($0, $1) }
        let peak = try XCTUnwrap(offsets.max())
        print("[H jump] separation in mm at rest, peak, frame 299 and 899",
              offsets[39] * 1000, peak * 1000, offsets[299] * 1000, offsets[899] * 1000)
        XCTAssertLessThan(try XCTUnwrap(offsets[299...].max()), 0.025,
                          "The strand must return near its authored position and stay there for ten seconds")
        XCTAssertEqual(offsets[899], offsets[39], accuracy: 0.002)
    }

    func testAvatarSampleHWalkTorsoAndUpperArmHairProtectionInEnhancedReference() async throws {
        let modelPath = getTestModelPath("AvatarSample_H_1.0.vrm")
        let vrmaPath = getTestModelPath("VRMA_Locomotion_Pack/Walk.vrma")
        try requireFixture(modelPath, hint: "AvatarSample_H_1.0.vrm")
        try requireFixture(vrmaPath, hint: "VRMA_Locomotion_Pack/Walk.vrma")

        func measureWalk(policy: VRMSpringBoneCollisionPolicy) async throws -> (deep: Int, total: Int, worstMm: Float, driftMm: Float) {
            let model = try await VRMModel.load(
                from: URL(fileURLWithPath: modelPath),
                device: device,
                options: VRMLoadingOptions(augmentSpringBoneColliders: true)
            )
            let clip = try VRMAnimationLoader.loadVRMA(from: URL(fileURLWithPath: vrmaPath), model: model)
            let player = AnimationPlayer(); player.load(clip); player.play()

            var config = RendererConfig()
            config.sampleCount = 1; config.strict = .off; config.synchronousSpringBone = true
            let renderer = VRMRenderer(device: device, config: config)
            renderer.enableSpringBone = true
            renderer.springBoneIntegrationMode = .vrm1Reference
            renderer.springBoneCollisionPolicy = policy
            renderer.simulationDeltaTime = 1.0 / 30.0
            renderer.loadModel(model)

            let humanoid = try XCTUnwrap(model.humanoid)
            let sb = try XCTUnwrap(model.springBone)
            var oracleCapsules: [VRMCollider] = []
            if let torso = SpringBoneContactColliderSet.torsoCollider(model: model) {
                oracleCapsules.append(torso)
            }
            for (from, to) in [(VRMHumanoidBone.leftUpperArm, VRMHumanoidBone.leftLowerArm),
                               (VRMHumanoidBone.rightUpperArm, VRMHumanoidBone.rightLowerArm)] {
                if let c = SpringBoneBoneGeometry.limbCapsule(
                    fromBone: from, toBone: to, radiusFraction: 0.22, humanoid: humanoid, model: model) {
                    oracleCapsules.append(c)
                }
            }
            XCTAssertEqual(oracleCapsules.count, 3)

            var hairJoints: [Int] = []
            for sp in sb.springs where (sp.name ?? "").lowercased().contains("hair") {
                for (i, j) in sp.joints.enumerated() where i > 0 { hairJoints.append(j.node) }
            }

            var deep = 0, total = 0
            var worstMm: Float = 0, driftMm: Float = 0
            for _ in 0..<150 {
                player.update(deltaTime: 1.0 / 30.0, model: model)
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                renderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                while cb.status != .completed && cb.status != .error { await Task.yield() }
                XCTAssertEqual(cb.status, .completed)

                driftMm = max(driftMm, try maxBoneLengthDrift(model: model, renderer: renderer) * 1000.0)
                var worldCaps: [(SIMD3<Float>, SIMD3<Float>, Float)] = []
                for c in oracleCapsules {
                    guard case let .capsule(off, r, tail) = c.shape, c.node < model.nodes.count else { continue }
                    let n = model.nodes[c.node]
                    let rot = SpringBoneBoneGeometry.upperLeft3x3(n.worldMatrix)
                    worldCaps.append((n.worldPosition + rot * off, n.worldPosition + rot * tail, r))
                }
                for jn in hairJoints where jn < model.nodes.count {
                    let p = model.nodes[jn].worldPosition
                    total += 1
                    for (p0, p1, r) in worldCaps {
                        let depth = r - pointSegmentDistance(p, p0, p1)
                        if depth > 0.005 {
                            deep += 1
                            worstMm = max(worstMm, depth * 1000.0)
                        }
                    }
                }
            }
            return (deep, total, worstMm, driftMm)
        }

        let std = try await measureWalk(policy: .standard)
        let enh = try await measureWalk(policy: .enhanced)
        print(String(
            format: "[Phase D H Walk @ 30fps] Ref-Std deep=%d/%d (worst=%.1fmm)  Ref-Enh deep=%d/%d (worst=%.1fmm, drift=%.3fmm)",
            std.deep, std.total, std.worstMm, enh.deep, enh.total, enh.worstMm, enh.driftMm
        ))

        XCTAssertGreaterThan(std.deep, 50, "AvatarSample_H Walk must penetrate deeply under standard (unprotected) reference")
        XCTAssertEqual(enh.deep, 0, "Enhanced reference must eliminate deep torso/upper-arm hair penetrations on AvatarSample_H Walk")
        XCTAssertLessThan(enh.driftMm, 0.25, "Enhanced reference must strictly preserve bone length")
    }

    func testAvatarSampleUStressPosesSleevesAndSkirtsInEnhancedReference() async throws {
        let modelPath = getTestModelPath("AvatarSample_U_1.0.vrm.glb")
        try requireFixture(modelPath, hint: "AvatarSample_U_1.0.vrm.glb")

        let clips: [(String, AnimationClip)] = [
            ("legMarchFast", DynamicPoseFactory.legMarchFast(duration: 3.0)),
            ("armSwingFast", DynamicPoseFactory.armSwingFast(duration: 3.0)),
            ("lookUp", StressPoseFactory.clip(.lookUp, duration: 3.0)),
            ("armsAtSides", StressPoseFactory.clip(.armsAtSides, duration: 3.0))
        ]
        for (label, clip) in clips {
            let model = try await VRMModel.load(
                from: URL(fileURLWithPath: modelPath),
                device: device,
                options: VRMLoadingOptions(augmentSpringBoneColliders: true)
            )
            let player = AnimationPlayer(); player.load(clip); player.play()

            var config = RendererConfig()
            config.sampleCount = 1; config.strict = .off; config.synchronousSpringBone = true
            let renderer = VRMRenderer(device: device, config: config)
            renderer.enableSpringBone = true
            renderer.springBoneIntegrationMode = .vrm1Reference
            renderer.springBoneCollisionPolicy = .enhanced
            renderer.simulationDeltaTime = 1.0 / 30.0
            renderer.loadModel(model)

            var maxDriftMm: Float = 0
            var nanCount = 0
            for _ in 0..<90 {
                player.update(deltaTime: 1.0 / 30.0, model: model)
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                renderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                while cb.status != .completed && cb.status != .error { await Task.yield() }
                XCTAssertEqual(cb.status, .completed)

                maxDriftMm = max(maxDriftMm, try maxBoneLengthDrift(model: model, renderer: renderer) * 1000.0)
                if let sb = model.springBone {
                    for sp in sb.springs {
                        for j in sp.joints where j.node < model.nodes.count {
                            let p = model.nodes[j.node].worldPosition
                            if !p.x.isFinite || !p.y.isFinite || !p.z.isFinite { nanCount += 1 }
                        }
                    }
                }
            }
            print(String(format: "[Phase D U %@ @ 30fps] Ref-Enh drift=%.3fmm nan=%d", label, maxDriftMm, nanCount))
            XCTAssertEqual(nanCount, 0)
            XCTAssertLessThan(maxDriftMm, 0.25, "AvatarSample_U \(label): enhanced reference must preserve exact bone length")
        }
    }
}
