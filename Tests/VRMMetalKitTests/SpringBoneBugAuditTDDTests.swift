// Copyright 2025 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

final class SpringBoneBugAuditTDDTests: XCTestCase {

    var device: MTLDevice!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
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

    private func setupSystem(_ model: VRMModel) throws -> SpringBoneComputeSystem {
        model.device = device
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        return system
    }

    private func step(
        _ system: SpringBoneComputeSystem, model: VRMModel
    ) throws -> VRMSpringBoneChainSolverSnapshot {
        system.update(model: model, deltaTime: 1.0 / 60.0)
        system.waitForPendingFrame()
        return try XCTUnwrap(system.latestSolverSnapshot().first)
    }

    func testNilNodeDoesNotDesyncSubsequentJointMapping() throws {
        let builder = VRMBuilder()
        let model = try builder.setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()

        // Skeleton: A(0)→B(1)→C(2).  Spring chain: A, nil(missing), B, C.
        let nodeA = VRMNode(index: 0, gltfNode: try createGLTFNode(name: "A", translation: SIMD3<Float>(0, 0, 0)))
        let nodeB = VRMNode(index: 1, gltfNode: try createGLTFNode(name: "B", translation: SIMD3<Float>(1, 1, 0)))
        let nodeC = VRMNode(index: 2, gltfNode: try createGLTFNode(name: "C", translation: SIMD3<Float>(1, 0, 0)))
        nodeB.parent = nodeA; nodeA.children.append(nodeB)
        nodeC.parent = nodeB; nodeB.children.append(nodeC)
        let nodeD = VRMNode(index: 3, name: "D", translation: SIMD3<Float>(1, 0, 0))
        let nodeE = VRMNode(index: 4, name: "E", translation: SIMD3<Float>(0, -0.1, 0))
        nodeE.parent = nodeD
        nodeD.children.append(nodeE)
        model.nodes = [nodeA, nodeB, nodeC, nodeD, nodeE]
        for node in model.nodes {
            node.updateWorldTransform()
        }

        var joints: [VRMSpringJoint] = []
        for nodeIdx in [0, 999, 1, 2] {
            var j = VRMSpringJoint(node: nodeIdx)
            j.hitRadius = 0.02
            j.stiffness = 0.0
            j.gravityPower = 0.0
            j.dragForce = 0.0
            joints.append(j)
        }

        var springBone = VRMSpringBone()
        var spring = VRMSpring(name: "Test")
        spring.joints = joints
        // A valid chain after the gap must still read its own GPU rotation.
        var driven = VRMSpring(name: "Driven")
        var head = VRMSpringJoint(node: 3)
        head.stiffness = 0
        head.gravityDir = SIMD3<Float>(1, 0, 0)
        head.gravityPower = 2
        driven.joints = [head, VRMSpringJoint(node: 4)]
        springBone.springs = [spring, driven]
        model.springBone = springBone

        let system = try setupSystem(model)
        let completed = try step(system, model: model)
        XCTAssertEqual(completed.worldPositions.count, 4)
        system.writeBonesToNodes(model: model)

        let angle = 2 * acos(min(abs(nodeB.rotation.real), 1))
        XCTAssertLessThan(angle, 0.2, "The missing joint must leave B aligned with its child in the rest pose")
        let rotations = system.referenceState.latestRotationsSnapshot
        XCTAssertEqual(rotations.count, 6)
        XCTAssertGreaterThan(nodeD.rotation.angle, 0.2)
        XCTAssertEqual(nodeD.rotation.vector, rotations[4])
        let valid = try XCTUnwrap(system.latestSolverSnapshot().last)
        XCTAssertEqual(simd_distance(nodeE.worldPosition, try XCTUnwrap(valid.worldPositions.last)), 0, accuracy: 1e-5)
    }

    func testDistanceConstraintRecoversCollapsedBoneUsingParentDirection() throws {
        let builder = VRMBuilder()
        let model = try builder.setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()

        let nodeA = VRMNode(index: 0, gltfNode: try createGLTFNode(name: "A", translation: SIMD3<Float>(0, 0, 0)))
        let nodeB = VRMNode(index: 1, gltfNode: try createGLTFNode(name: "B", translation: SIMD3<Float>(1, 0, 0)))
        nodeB.parent = nodeA; nodeA.children.append(nodeB)
        model.nodes = [nodeA, nodeB]
        for node in model.nodes {
            node.updateWorldTransform()
        }

        var joints: [VRMSpringJoint] = []
        for i in 0..<2 {
            var j = VRMSpringJoint(node: i)
            j.hitRadius = 0.02
            j.stiffness = 0.0
            j.gravityPower = 0.0
            j.dragForce = 0.0
            joints.append(j)
        }

        var springBone = VRMSpringBone()
        var spring = VRMSpring(name: "Test")
        spring.joints = joints
        springBone.springs = [spring]
        model.springBone = springBone

        let system = try setupSystem(model)
        let initial = try step(system, model: model)
        // Put the head at the previous tail. The zero-length prediction must
        // recover along the head's bind axis, including its full rest length.
        nodeA.translation = initial.worldPositions[1]
        model.updateNodeTransforms()
        let completed = try step(system, model: model)
        XCTAssertEqual(completed.worldPositions[0], initial.worldPositions[1])
        let offset = completed.worldPositions[1] - completed.worldPositions[0]
        XCTAssertGreaterThan(offset.x, 0.5)
        XCTAssertLessThan(abs(offset.y), 0.5)
        XCTAssertEqual(simd_distance(offset, SIMD3<Float>(1, 0, 0)), 0, accuracy: 1e-5)
    }

    /// Root bones are kinematic and must not be pushed by colliders.
    func testRootBonePositionUnchangedAfterCollision() throws {
        let builder = VRMBuilder()
        let model = try builder.setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()

        let nodeA = VRMNode(index: 0, gltfNode: try createGLTFNode(name: "A", translation: SIMD3<Float>(0, 0, 0)))
        let nodeB = VRMNode(index: 1, gltfNode: try createGLTFNode(name: "B", translation: SIMD3<Float>(0, 1, 0)))
        nodeB.parent = nodeA; nodeA.children.append(nodeB)
        model.nodes = [nodeA, nodeB]
        for node in model.nodes {
            node.updateWorldTransform()
        }

        var joints: [VRMSpringJoint] = []
        for i in 0..<2 {
            var j = VRMSpringJoint(node: i)
            j.hitRadius = 0.1 // large so root intersects collider
            j.stiffness = 0.0
            j.gravityPower = 0.0
            j.dragForce = 0.0
            joints.append(j)
        }

        var springBone = VRMSpringBone()
        var spring = VRMSpring(name: "Test")
        spring.joints = joints
        spring.colliderGroups = [0]
        springBone.springs = [spring]

        // Sphere collider offset so penetration has a defined normal
        let collider = VRMCollider(node: 0, shape: .sphere(offset: SIMD3<Float>(0.1, 0, 0), radius: 0.2))
        let tailCollider = VRMCollider(node: 0, shape: .sphere(offset: SIMD3<Float>(0.1, 1, 0), radius: 0.2))
        springBone.colliders = [collider, tailCollider]
        let group = VRMColliderGroup(name: "Body", colliders: [0, 1])
        springBone.colliderGroups = [group]
        model.springBone = springBone

        let system = try setupSystem(model)
        let completed = try step(system, model: model)
        XCTAssertEqual(simd_length(completed.worldPositions[0]), 0, accuracy: 0.001)
        XCTAssertGreaterThan(simd_distance(completed.worldPositions[1], nodeB.worldPosition), 0.1,
                             "The collider must be active for the dynamic tail")
    }

    func testJointAxesInitializedDespiteNilNode() throws {
        let builder = VRMBuilder()
        let model = try builder.setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()

        let nodeA = VRMNode(index: 0, gltfNode: try createGLTFNode(name: "A", translation: SIMD3<Float>(0, 0, 0)))
        let nodeB = VRMNode(index: 1, gltfNode: try createGLTFNode(name: "B", translation: SIMD3<Float>(0, 1, 0)))
        nodeB.parent = nodeA; nodeA.children.append(nodeB)
        model.nodes = [nodeA, nodeB]
        for node in model.nodes {
            node.updateWorldTransform()
        }

        var joints: [VRMSpringJoint] = []
        for nodeIdx in [0, 999, 1] {
            var j = VRMSpringJoint(node: nodeIdx)
            j.hitRadius = 0.02
            j.stiffness = 1.0 // stiffness requires bind directions
            j.gravityPower = 0.0
            j.dragForce = 0.0
            joints.append(j)
        }

        var springBone = VRMSpringBone()
        var spring = VRMSpring(name: "Test")
        spring.joints = joints
        springBone.springs = [spring]
        model.springBone = springBone

        let system = try setupSystem(model)
        let completed = try step(system, model: model)
        XCTAssertEqual(completed.worldPositions.count, 3)
        let state = system.referenceState
        XCTAssertEqual(state.baseJointDescs.count, 3)
        let descriptors = try XCTUnwrap(state.jointDescsBuffer).contents()
            .assumingMemoryBound(to: ReferenceJointDescGPU.self)
        for i in 0..<state.baseJointDescs.count {
            let axis = descriptors[i].boneAxis
            XCTAssertTrue(axis.x.isFinite && axis.y.isFinite && axis.z.isFinite)
            XCTAssertEqual(simd_length(axis), 1, accuracy: 0.001, "Invalid bind axis for joint \(i)")
        }
    }
}
