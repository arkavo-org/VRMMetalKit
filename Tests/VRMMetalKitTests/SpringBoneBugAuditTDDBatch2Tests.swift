// Copyright 2025 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

final class SpringBoneBugAuditTDDBatch2Tests: XCTestCase {

    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not create Metal command queue")
        }
        self.device = device
        self.commandQueue = queue
    }

    // MARK: - Helpers

    private func createGLTFNode(name: String, translation: SIMD3<Float>) throws -> GLTFNode {
        let json = """
        {
            "name": "\(name)",
            "translation": [\(translation.x), \(translation.y), \(translation.z)],
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "scale": [1.0, 1.0, 1.0]
        }
        """
        let data = json.data(using: .utf8)!
        return try JSONDecoder().decode(GLTFNode.self, from: data)
    }

    /// Build a minimal model whose `nodes` are exactly the names/translations supplied.
    /// Each node `i` is parented to node `i-1` (single chain) and gets its world transform
    /// computed. Returns the model with `device` set.
    private func makeChainModel(names: [String], translations: [SIMD3<Float>]) throws -> VRMModel {
        precondition(names.count == translations.count, "names and translations must match")
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()
        var previous: VRMNode?
        for (i, name) in names.enumerated() {
            let gltf = try createGLTFNode(name: name, translation: translations[i])
            let node = VRMNode(index: i, gltfNode: gltf)
            if let prev = previous {
                node.parent = prev
                prev.children.append(node)
            }
            model.nodes.append(node)
            previous = node
        }
        for n in model.nodes { n.updateWorldTransform() }
        model.device = device
        return model
    }

    private func runFrame(
        system: SpringBoneComputeSystem, model: VRMModel, deltaTime: TimeInterval = 1.0 / 60.0
    ) throws -> VRMSpringBoneChainSolverSnapshot {
        let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
        system.update(model: model, deltaTime: deltaTime, commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        return try XCTUnwrap(system.latestSolverSnapshot().first)
    }

    private func hangingChain() throws -> (VRMModel, SpringBoneComputeSystem) {
        let model = try makeChainModel(names: ["A", "B"], translations: [.zero, SIMD3<Float>(0, -1, 0)])
        var spring = VRMSpring(name: "Test")
        spring.joints = (0..<2).map { index in
            var joint = VRMSpringJoint(node: index)
            joint.hitRadius = 0.02
            joint.stiffness = 0
            joint.gravityPower = 0
            joint.dragForce = 0
            return joint
        }
        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        model.springBone = springBone
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        return (model, system)
    }

    func testRootPositionHistoryTracksPreviousSolverTick() throws {
        let (model, system) = try hangingChain()
        let initial = try runFrame(system: system, model: model)
        XCTAssertEqual(initial.worldPositions[0], .zero)

        model.nodes[0].translation = SIMD3<Float>(1, 0, 0)
        model.updateNodeTransforms()
        let moved = try runFrame(system: system, model: model)
        XCTAssertGreaterThan(simd_distance(moved.worldPositions[0], moved.previousWorldPositions[0]), 0.5)
        XCTAssertEqual(moved.previousWorldPositions[0], initial.worldPositions[0])
        XCTAssertEqual(moved.worldPositions[0], SIMD3<Float>(1, 0, 0))

        model.nodes[0].translation = .zero
        model.updateNodeTransforms()
        let returned = try runFrame(system: system, model: model, deltaTime: 1.0 / 30.0)
        XCTAssertEqual(system.lastExecutedSubstepCount, 2)
        XCTAssertEqual(returned.previousWorldPositions[0].x, 0.5, accuracy: 1e-5)
        XCTAssertEqual(returned.worldPositions[0].x, 0, accuracy: 1e-5)
    }

    func testInertiaCarriesTheTailAfterTheRootStops() throws {
        let (model, system) = try hangingChain()
        let initial = try runFrame(system: system, model: model)
        model.nodes[0].translation.x = 0.2
        model.updateNodeTransforms()
        let moved = try runFrame(system: system, model: model)
        XCTAssertLessThan(moved.worldPositions[1].x, moved.worldPositions[0].x - 0.1)
        let expected = simd_normalize(SIMD3<Float>(-0.2, -1, 0))
        let head = moved.worldPositions[0]
        XCTAssertEqual(simd_distance(moved.worldPositions[1], head + expected), 0, accuracy: 1e-5)
        // A single root translation yields only radial velocity, which the
        // next length projection removes. Moving again gives a tangential component.
        model.nodes[0].translation.x = 0.4
        model.updateNodeTransforms()
        let second = try runFrame(system: system, model: model)
        let stopped = try runFrame(system: system, model: model)
        let anchor = second.worldPositions[0]
        let firstPrediction = 2 * moved.worldPositions[1] - initial.worldPositions[1]
        let secondTail = anchor + simd_normalize(firstPrediction - anchor)
        XCTAssertEqual(simd_distance(second.worldPositions[1], secondTail), 0, accuracy: 1e-5)
        let next = anchor + simd_normalize(2 * secondTail - moved.worldPositions[1] - anchor)
        XCTAssertGreaterThan(simd_distance(next, secondTail), 1e-3)
        XCTAssertEqual(simd_distance(stopped.worldPositions[1], next), 0, accuracy: 1e-5)
    }

    func testBoneInGroup0NotAffectedByColliderWithGroupIndexAbove31() throws {
        let model = try makeChainModel(
            names: ["A", "B"],
            translations: [SIMD3<Float>(0, 0, 0), SIMD3<Float>(0, 1, 0)]
        )

        // Only the last group overlaps the tail. Group 32 must not alias group 0.
        let groupCount = 33
        var colliders: [VRMCollider] = []
        for i in 0..<groupCount {
            let offset: SIMD3<Float> = (i == 32)
                ? SIMD3<Float>(0.1, 1, 0)            // overlap B with defined normal
                : SIMD3<Float>(100, 100, 100)         // far away
            colliders.append(VRMCollider(node: 0, shape: .sphere(offset: offset, radius: 0.3)))
        }
        let groups: [VRMColliderGroup] = (0..<groupCount).map { i in
            VRMColliderGroup(name: "Group_\(i)", colliders: [i])
        }

        var joints: [VRMSpringJoint] = []
        for i in 0..<2 {
            var j = VRMSpringJoint(node: i)
            j.hitRadius = 0.1
            j.stiffness = 0.0
            j.gravityPower = 0.0
            j.dragForce = 0.0
            joints.append(j)
        }
        var spring = VRMSpring(name: "Test")
        spring.joints = joints
        spring.colliderGroups = [0]

        var sb = VRMSpringBone()
        sb.springs = [spring]
        sb.colliders = colliders
        sb.colliderGroups = groups
        model.springBone = sb

        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        let initial = model.nodes[1].worldPosition
        let isolated = try runFrame(system: system, model: model)
        XCTAssertLessThan(simd_distance(isolated.worldPositions[1], initial), 0.05)

        model.springBone?.springs[0].colliderGroups = [32]
        try system.populateSpringBoneData(model: model)
        let overlapping = try runFrame(system: system, model: model)
        XCTAssertGreaterThan(simd_distance(overlapping.worldPositions[1], initial), 0.05)
    }
}
