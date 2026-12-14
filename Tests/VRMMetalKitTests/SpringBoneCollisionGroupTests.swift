// Copyright 2025 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Tests for SpringBone collision groups and collider functionality.
///
/// These tests verify:
/// - Collision group bitmask filtering
/// - Sphere collider collision detection
/// - Capsule collider collision detection (including tail offset fix)
/// - Plane collider collision detection
/// - Mixed collider types working together
///
/// Reference: VRM 1.0 Specification - SpringBone
final class SpringBoneCollisionGroupTests: XCTestCase {

    var device: MTLDevice!
    var commandQueue: MTLCommandQueue!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not create Metal command queue")
        }
        self.device = device
        self.commandQueue = queue
    }

    /// Complete each frame before reading the shared solver outputs.
    private func runSimulation(system: SpringBoneComputeSystem, model: VRMModel,
                               frames: Int, deltaTime: TimeInterval = 1.0 / 60.0) throws {
        for _ in 0..<frames {
            guard let cb = commandQueue.makeCommandBuffer() else {
                throw XCTSkip("Could not create command buffer")
            }
            system.update(model: model, deltaTime: deltaTime, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
        let springBone = try XCTUnwrap(model.springBone)
        let spring = try XCTUnwrap(springBone.springs.first)
        XCTAssertEqual(system.latestSolverSnapshot().first?.worldPositions.count, spring.joints.count)
        let expected = spring.colliderGroups.flatMap { springBone.colliderGroups[$0].colliders }
        XCTAssertEqual(try uploadedColliderIndices(system), expected.map(UInt32.init))
    }

    private func uploadedColliderIndices(_ system: SpringBoneComputeSystem) throws -> [UInt32] {
        let state = system.referenceState
        let descriptor = try XCTUnwrap(state.chainDescsBuffer).contents().load(as: ReferenceChainDescGPU.self)
        let indices = try XCTUnwrap(state.chainColliderIndicesBuffer).contents()
            .assumingMemoryBound(to: UInt32.self)
        return Array(UnsafeBufferPointer(start: indices + Int(descriptor.colliderStart),
                                         count: Int(descriptor.colliderCount)))
    }

    // MARK: - Collision Group Filtering Tests

    /// Test that collision group mask correctly filters collisions
    /// Bone with mask 0x1 should only collide with colliders in group 0
    func testCollisionGroupMaskFiltersSingleGroup() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(0, 0.5, 0), radius: 0.3, group: 0),  // Group 0 - should collide
                (center: SIMD3<Float>(0.5, 0.5, 0), radius: 0.3, group: 1) // Group 1 - should NOT collide
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0x1  // Only collide with group 0
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 30)

        verifyNoNaNPositions(model: model)
    }

    /// Test that mask 0x0 prevents all collisions
    func testCollisionGroupMaskZeroNoCollisions() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(0.04, 0.85, 0), radius: 0.15, group: 0)
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0x0  // Collide with nothing
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        for position in readBonePositions(model: model) {
            XCTAssertEqual(position.x, 0, accuracy: 1e-6)
        }
        verifyNoNaNPositions(model: model)
    }

    /// Test that mask 0xFFFFFFFF collides with all groups
    func testCollisionGroupMaskAllBitsCollidesWithAll() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(0, 0.5, 0), radius: 0.2, group: 0),
                (center: SIMD3<Float>(0.3, 0.5, 0), radius: 0.2, group: 5),
                (center: SIMD3<Float>(-0.3, 0.5, 0), radius: 0.2, group: 15)
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF  // Collide with everything
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// Test spring with multiple collision groups specified
    func testMultipleCollisionGroupsPerSpring() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(0, 0.5, 0), radius: 0.2, group: 0),
                (center: SIMD3<Float>(0.3, 0.5, 0), radius: 0.2, group: 2)
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0x5  // Groups 0 and 2 (bits 0 and 2)
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// Test higher group index filtering (group 5 only affects bones with bit 5 set)
    func testHigherGroupIndexFiltering() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(0, 0.5, 0), radius: 0.3, group: 5)  // Group 5
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0x20  // Bit 5 = 0x20 = 32
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    // MARK: - Sphere Collider Tests

    /// An off-axis overlap must deflect the chain even with a fixed segment length.
    func testSphereColliderPushesOutPenetratingBone() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(0.04, 0.85, 0), radius: 0.15, group: 0)
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        let positions = readBonePositions(model: model)

        verifyNoNaNPositions(model: model)

        XCTAssertFalse(positions.isEmpty, "Should have bone positions")
        XCTAssertTrue(positions.contains { $0.x < -0.001 }, "The sphere must deflect at least one joint")
        for pos in positions {
            XCTAssertLessThan(simd_length(pos), 100.0, "Bone position should be reasonable")
        }
    }

    /// Test sphere collider has no effect when bone is outside
    func testSphereColliderNoEffectWhenOutside() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(5, 5, 5), radius: 0.1, group: 0)  // Far away
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// Test multiple sphere colliders
    func testMultipleSphereColliders() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [
                (center: SIMD3<Float>(-0.2, 0.8, 0), radius: 0.1, group: 0),
                (center: SIMD3<Float>(0, 0.8, 0), radius: 0.1, group: 0),
                (center: SIMD3<Float>(0.2, 0.8, 0), radius: 0.1, group: 0)
            ],
            capsules: [],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    // MARK: - Capsule Collider Tests

    /// Test capsule collision at P0 (start endpoint)
    func testCapsuleColliderCollisionAtP0() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [
                (p0: SIMD3<Float>(0, 0.8, 0), p1: SIMD3<Float>(0.5, 0.8, 0), radius: 0.1, group: 0)
            ],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// Test capsule collision at P1 (end endpoint)
    func testCapsuleColliderCollisionAtP1() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [
                (p0: SIMD3<Float>(-0.5, 0.8, 0), p1: SIMD3<Float>(0, 0.8, 0), radius: 0.1, group: 0)
            ],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// Test capsule collision at midpoint
    func testCapsuleColliderCollisionAtMidpoint() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [
                (p0: SIMD3<Float>(-0.25, 0.85, 0), p1: SIMD3<Float>(0.25, 0.85, 0), radius: 0.1, group: 0)
            ],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// A capsule whose `offset` and `tail` are both non-zero local positions
    /// (VRMC_springBone-1.0: `tail` is "the center position of the capsule
    /// end-side semicircle in the local coordinates of the target node")
    /// simulates without NaNs. Endpoint placement is pinned by
    /// `SpringBoneCapsuleTailTests`.
    func testCapsuleTailOffsetInterpretation() throws {
        let model = try buildModelWithCapsuleOffset(
            offset: SIMD3<Float>(0.1, 0, 0),
            tail: SIMD3<Float>(0.3, 0, 0),
            radius: 0.1
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 30)

        verifyNoNaNPositions(model: model)
    }

    /// Test degenerate capsule (zero length) acts like sphere
    func testCapsuleZeroLengthActsAsSphere() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [
                (p0: SIMD3<Float>(0, 0.85, 0), p1: SIMD3<Float>(0, 0.85, 0), radius: 0.15, group: 0)
            ],
            planes: [],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    // MARK: - Plane Collider Tests

    /// Test plane collider pushes bone above the plane
    func testPlaneColliderPushesBoneAbove() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [],
            planes: [
                (point: SIMD3<Float>(0, 0.5, 0), normal: SIMD3<Float>(0, 1, 0), group: 0)
            ],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 120)

        let positions = readBonePositions(model: model)
        let planeY: Float = 0.5

        for (i, pos) in positions.enumerated() {
            XCTAssertGreaterThanOrEqual(
                pos.y, planeY - 0.1,
                "Bone \(i) at Y=\(pos.y) should be above or at plane Y=\(planeY)"
            )
        }
    }

    /// Test plane collider has no effect when bone is above
    func testPlaneColliderNoEffectWhenAbove() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [],
            planes: [
                (point: SIMD3<Float>(0, -5, 0), normal: SIMD3<Float>(0, 1, 0), group: 0)  // Far below
            ],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// Test floor plane at Y=0 prevents bones from going negative
    func testFloorPlaneCollider() throws {
        let model = try buildModelWithColliders(
            boneCount: 5,
            spheres: [],
            capsules: [],
            planes: [
                (point: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(0, 1, 0), group: 0)
            ],
            boneColliderGroupMask: 0xFFFFFFFF,
            gravityPower: 1.0
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 180)

        let positions = readBonePositions(model: model)

        for (i, pos) in positions.enumerated() {
            XCTAssertGreaterThanOrEqual(
                pos.y, -0.15,
                "Bone \(i) at Y=\(pos.y) should not penetrate floor at Y=0"
            )
        }
    }

    /// Test tilted (non-axis-aligned) plane
    func testTiltedPlaneCollider() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [],
            planes: [
                (point: SIMD3<Float>(0, 0.5, 0), normal: simd_normalize(SIMD3<Float>(0.5, 1, 0)), group: 0)
            ],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    /// Test multiple plane colliders forming a collision boundary
    func testMultiplePlaneColliders() throws {
        let model = try buildModelWithColliders(
            boneCount: 3,
            spheres: [],
            capsules: [],
            planes: [
                (point: SIMD3<Float>(0, 0, 0), normal: SIMD3<Float>(0, 1, 0), group: 0),   // Floor
                (point: SIMD3<Float>(-1, 0, 0), normal: SIMD3<Float>(1, 0, 0), group: 0), // Left wall
                (point: SIMD3<Float>(1, 0, 0), normal: SIMD3<Float>(-1, 0, 0), group: 0)  // Right wall
            ],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 60)

        verifyNoNaNPositions(model: model)
    }

    // MARK: - Mixed Collider Types Tests

    /// Test all collider types working simultaneously
    func testMixedColliderTypes() throws {
        let model = try buildModelWithColliders(
            boneCount: 5,
            spheres: [
                (center: SIMD3<Float>(-0.2, 0.8, 0), radius: 0.1, group: 0)
            ],
            capsules: [
                (p0: SIMD3<Float>(0.1, 0.8, 0), p1: SIMD3<Float>(0.3, 0.8, 0), radius: 0.05, group: 0)
            ],
            planes: [
                (point: SIMD3<Float>(0, 0.3, 0), normal: SIMD3<Float>(0, 1, 0), group: 0)
            ],
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        try runSimulation(system: system, model: model, frames: 120)

        verifyNoNaNPositions(model: model)
    }

    // MARK: - Performance Tests

    /// Test performance with many colliders
    func testManyCollidersPerformance() throws {
        var spheres: [(center: SIMD3<Float>, radius: Float, group: UInt32)] = []
        var capsules: [(p0: SIMD3<Float>, p1: SIMD3<Float>, radius: Float, group: UInt32)] = []
        var planes: [(point: SIMD3<Float>, normal: SIMD3<Float>, group: UInt32)] = []

        for i in 0..<50 {
            let angle = Float(i) * 0.126
            let x = cos(angle) * 0.5
            let z = sin(angle) * 0.5
            spheres.append((center: SIMD3<Float>(x, 0.5, z), radius: 0.05, group: UInt32(i % 4)))
        }

        for i in 0..<20 {
            let angle = Float(i) * 0.314
            let x = cos(angle) * 0.3
            let z = sin(angle) * 0.3
            capsules.append((
                p0: SIMD3<Float>(x, 0.4, z),
                p1: SIMD3<Float>(x, 0.6, z),
                radius: 0.03,
                group: UInt32(i % 4)
            ))
        }

        for i in 0..<5 {
            let y = Float(i) * 0.1
            planes.append((
                point: SIMD3<Float>(0, y, 0),
                normal: SIMD3<Float>(0, 1, 0),
                group: UInt32(i)
            ))
        }

        let model = try buildModelWithColliders(
            boneCount: 10,
            spheres: spheres,
            capsules: capsules,
            planes: planes,
            boneColliderGroupMask: 0xFFFFFFFF
        )

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)

        measure {
            for _ in 0..<10 {
                system.update(model: model, deltaTime: 1.0 / 60.0)
            }
        }
    }

    // MARK: - Helper Methods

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

    private func buildModelWithColliders(
        boneCount: Int,
        spheres: [(center: SIMD3<Float>, radius: Float, group: UInt32)],
        capsules: [(p0: SIMD3<Float>, p1: SIMD3<Float>, radius: Float, group: UInt32)],
        planes: [(point: SIMD3<Float>, normal: SIMD3<Float>, group: UInt32)],
        boneColliderGroupMask: UInt32,
        gravityPower: Float = 0.5
    ) throws -> VRMModel {
        let builder = VRMBuilder()
        let model = try builder.setSkeleton(.defaultHumanoid).build()

        let boneLength: Float = 0.1
        model.nodes.removeAll()

        var previousNode: VRMNode? = nil
        for i in 0..<boneCount {
            let localY: Float = (i == 0) ? 1.0 : -boneLength
            let gltfNode = try createGLTFNode(name: "spring_bone_\(i)", translation: SIMD3<Float>(0, localY, 0))
            let node = VRMNode(index: i, gltfNode: gltfNode)

            if let parent = previousNode {
                node.parent = parent
                parent.children.append(node)
            }

            model.nodes.append(node)
            previousNode = node
        }

        for node in model.nodes where node.parent == nil {
            node.updateWorldTransform()
        }

        var vrmColliders: [VRMCollider] = []
        var groupToColliders: [UInt32: [Int]] = [:]

        // The fixture specifies world positions. Anchor shapes to an identity node.
        let anchor = try createGLTFNode(name: "colliderAnchor", translation: .zero)
        model.nodes.append(VRMNode(index: boneCount, gltfNode: anchor))
        model.nodes[boneCount].updateWorldTransform()

        for sphere in spheres {
            let colliderIndex = vrmColliders.count
            vrmColliders.append(VRMCollider(
                node: boneCount,
                shape: .sphere(offset: sphere.center, radius: sphere.radius)
            ))
            groupToColliders[sphere.group, default: []].append(colliderIndex)
        }

        for capsule in capsules {
            let colliderIndex = vrmColliders.count
            vrmColliders.append(VRMCollider(
                node: boneCount,
                shape: .capsule(offset: capsule.p0, radius: capsule.radius, tail: capsule.p1)
            ))
            groupToColliders[capsule.group, default: []].append(colliderIndex)
        }

        for plane in planes {
            let colliderIndex = vrmColliders.count
            vrmColliders.append(VRMCollider(
                node: boneCount,
                shape: .plane(offset: plane.point, normal: plane.normal)
            ))
            groupToColliders[plane.group, default: []].append(colliderIndex)
        }

        let groupCount = groupToColliders.keys.max().map { Int($0) + 1 } ?? 0
        let vrmColliderGroups = (0..<groupCount).map { index in
            VRMColliderGroup(name: "Group\(index)", colliders: groupToColliders[UInt32(index)] ?? [])
        }

        var joints: [VRMSpringJoint] = []
        for i in 0..<boneCount {
            var joint = VRMSpringJoint(node: i)
            joint.hitRadius = 0.02
            joint.stiffness = 0.5
            joint.gravityPower = gravityPower
            joint.gravityDir = SIMD3<Float>(0, -1, 0)
            joint.dragForce = 0.4
            joints.append(joint)
        }

        var springBone = VRMSpringBone()
        springBone.colliders = vrmColliders
        springBone.colliderGroups = vrmColliderGroups

        var spring = VRMSpring(name: "TestSpring")
        spring.joints = joints

        spring.colliderGroups = vrmColliderGroups.indices.filter { boneColliderGroupMask & (1 << $0) != 0 }
        springBone.springs = [spring]
        model.springBone = springBone

        model.device = device
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        model.springBoneGlobalParams?.gravity = SIMD3<Float>(0, -9.8, 0)
        return model
    }

    private func buildModelWithCapsuleOffset(
        offset: SIMD3<Float>,
        tail: SIMD3<Float>,
        radius: Float
    ) throws -> VRMModel {
        let builder = VRMBuilder()
        let model = try builder.setSkeleton(.defaultHumanoid).build()

        let boneLength: Float = 0.1
        model.nodes.removeAll()

        var previousNode: VRMNode? = nil
        for i in 0..<3 {
            let localY: Float = (i == 0) ? 1.0 : -boneLength
            let gltfNode = try createGLTFNode(name: "spring_bone_\(i)", translation: SIMD3<Float>(0, localY, 0))
            let node = VRMNode(index: i, gltfNode: gltfNode)

            if let parent = previousNode {
                node.parent = parent
                parent.children.append(node)
            }

            model.nodes.append(node)
            previousNode = node
        }

        for node in model.nodes where node.parent == nil {
            node.updateWorldTransform()
        }

        let collider = VRMCollider(
            node: 0,
            shape: .capsule(offset: offset, radius: radius, tail: tail)
        )

        var joints: [VRMSpringJoint] = []
        for i in 0..<3 {
            var joint = VRMSpringJoint(node: i)
            joint.hitRadius = 0.02
            joint.stiffness = 0.5
            joint.gravityPower = 0.5
            joint.gravityDir = SIMD3<Float>(0, -1, 0)
            joint.dragForce = 0.4
            joints.append(joint)
        }

        var springBone = VRMSpringBone()
        springBone.colliders = [collider]
        springBone.colliderGroups = [VRMColliderGroup(name: "TestGroup", colliders: [0])]

        var spring = VRMSpring(name: "TestSpring")
        spring.joints = joints
        spring.colliderGroups = [0]
        springBone.springs = [spring]
        model.springBone = springBone

        model.device = device
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        model.springBoneGlobalParams?.gravity = SIMD3<Float>(0, -9.8, 0)
        return model
    }

    private func readBonePositions(model: VRMModel) -> [SIMD3<Float>] {
        guard let buffers = model.springBoneBuffers,
              let bonePosCurr = buffers.bonePosCurr,
              buffers.numBones > 0 else {
            return []
        }

        let ptr = bonePosCurr.contents().bindMemory(to: SIMD3<Float>.self, capacity: buffers.numBones)
        return Array(UnsafeBufferPointer(start: ptr, count: buffers.numBones))
    }

    private func verifyNoNaNPositions(model: VRMModel) {
        let positions = readBonePositions(model: model)
        for (i, pos) in positions.enumerated() {
            XCTAssertFalse(pos.x.isNaN, "Bone \(i) X is NaN")
            XCTAssertFalse(pos.y.isNaN, "Bone \(i) Y is NaN")
            XCTAssertFalse(pos.z.isNaN, "Bone \(i) Z is NaN")
            XCTAssertTrue(pos.x.isFinite, "Bone \(i) X is not finite")
            XCTAssertTrue(pos.y.isFinite, "Bone \(i) Y is not finite")
            XCTAssertTrue(pos.z.isFinite, "Bone \(i) Z is not finite")
            XCTAssertLessThan(simd_length(pos), 1000.0, "Bone \(i) position exploded")
        }
    }

    // MARK: - Multi-group collider membership mask (32-bit groupMask)

    /// Builds a minimal 3-joint chain with two sphere colliders and five collider
    /// groups, with one collider shared between two of the groups.
    ///   - collider 0 ("shared") is a member of group 1 AND group 4
    ///   - collider 1 ("single") is a member of group 2 only
    private func buildModelWithMultiGroupColliders(groups: [Int]) throws -> VRMModel {
        let builder = VRMBuilder()
        let model = try builder.setSkeleton(.defaultHumanoid).build()

        model.nodes.removeAll()
        var previousNode: VRMNode? = nil
        for i in 0..<3 {
            let localY: Float = (i == 0) ? 1.0 : -0.1
            let gltfNode = try createGLTFNode(name: "spring_bone_\(i)", translation: SIMD3<Float>(0, localY, 0))
            let node = VRMNode(index: i, gltfNode: gltfNode)
            if let parent = previousNode {
                node.parent = parent
                parent.children.append(node)
            }
            model.nodes.append(node)
            previousNode = node
        }
        for node in model.nodes where node.parent == nil {
            node.updateWorldTransform()
        }

        var springBone = VRMSpringBone()
        springBone.colliders = [
            VRMCollider(node: 0, shape: .sphere(offset: SIMD3<Float>(0.2, 0.5, 0), radius: 0.1)),  // index 0: groups 1 + 4
            VRMCollider(node: 0, shape: .sphere(offset: SIMD3<Float>(-0.2, 0.5, 0), radius: 0.1)), // index 1: group 2 only
        ]
        springBone.colliderGroups = [
            VRMColliderGroup(name: "G0", colliders: []),
            VRMColliderGroup(name: "G1", colliders: [0]),
            VRMColliderGroup(name: "G2", colliders: [1]),
            VRMColliderGroup(name: "G3", colliders: []),
            VRMColliderGroup(name: "G4", colliders: [0]),
        ]

        var joints: [VRMSpringJoint] = []
        for i in 0..<3 {
            var joint = VRMSpringJoint(node: i)
            joint.hitRadius = 0.02
            joint.stiffness = 0.5
            joint.gravityPower = 0.5
            joint.gravityDir = SIMD3<Float>(0, -1, 0)
            joint.dragForce = 0.4
            joints.append(joint)
        }
        var spring = VRMSpring(name: "TestSpring")
        spring.joints = joints
        spring.colliderGroups = groups
        springBone.springs = [spring]
        model.springBone = springBone

        model.device = device
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        model.springBoneGlobalParams?.gravity = SIMD3<Float>(0, -9.8, 0)
        return model
    }

    /// Group masks drive sleep and wake. The solver uses an ordered index span.
    func testSharedColliderUploadsOROfGroupMembershipMasks() throws {
        let model = try buildModelWithMultiGroupColliders(groups: [4])
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        try runSimulation(system: system, model: model, frames: 1)

        let colliders = try XCTUnwrap(system.activeLayout?.authoredColliders)
        XCTAssertEqual(colliders.count, 2)
        XCTAssertEqual(colliders.first?.groupMask, UInt32(1 << 1) | UInt32(1 << 4))
        let mask = try XCTUnwrap(system.testChainColliderMasks.first)
        XCTAssertNotEqual(mask & UInt32(1 << 4), 0)
        XCTAssertEqual(mask & UInt32(1 << 1), 0)
        XCTAssertEqual(try uploadedColliderIndices(system), [0])
    }

    func testSingleGroupColliderUploadsExactlyItsGroupBit() throws {
        let model = try buildModelWithMultiGroupColliders(groups: [2])
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        try runSimulation(system: system, model: model, frames: 1)

        let colliders = try XCTUnwrap(system.activeLayout?.authoredColliders)
        XCTAssertEqual(colliders.count, 2)
        XCTAssertEqual(colliders.last?.groupMask, UInt32(1 << 2))
        XCTAssertEqual(try uploadedColliderIndices(system), [1])
    }

    func testSharedColliderPreservesAuthoredGroupOrderAndRepetition() throws {
        let model = try buildModelWithMultiGroupColliders(groups: [4, 2, 1])
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        try runSimulation(system: system, model: model, frames: 1)
        XCTAssertEqual(try uploadedColliderIndices(system), [0, 1, 0])
    }
}
