// Copyright 2025 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Tests convergence, zero-velocity warmup and handoff to live 60 Hz simulation.
final class SpringBoneSettlingTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    func testBonesFallUnderAuthoredGravity() throws {
        let model = try makeChain()
        let system = try makeSystem(model)
        let initial = SpringBoneTestFixtures.readBonePositions(model: model)
        let settled = try advance(system, model: model, frames: 60)
        XCTAssertEqual(settled.worldPositions[0], initial[0])
        for i in 1..<5 {
            XCTAssertLessThan(settled.worldPositions[i].y, initial[i].y - 0.05)
        }
    }

    func testSettledChainDoesNotRiseDuringContinuedPlayback() throws {
        let model = try makeChain()
        let system = try makeSystem(model)
        let early = try advance(system, model: model, frames: 55)
        let settled = try advance(system, model: model, frames: 10)
        let later = try advance(system, model: model, frames: 30)
        for i in 1..<5 {
            XCTAssertLessThanOrEqual(settled.worldPositions[i].y, early.worldPositions[i].y + 0.001)
            XCTAssertLessThanOrEqual(later.worldPositions[i].y, settled.worldPositions[i].y + 0.001)
            XCTAssertEqual(later.worldPositions[i].y, 1 - 0.1 * Float(i), accuracy: 1e-5)
        }
    }

    func testWarmupClearsWorldAndCenterSpaceVelocity() throws {
        let model = try makeChain(count: 3)
        model.springBone?.springs[0].center = 0
        let system = try makeSystem(model)
        system.warmupPhysics(model: model, steps: 4)
        let state = system.referenceState
        let previous = try XCTUnwrap(state.prevTailBuffer).contents()
            .bindMemory(to: SIMD3<Float>.self, capacity: 3)
        let current = try XCTUnwrap(state.currTailBuffer).contents()
            .bindMemory(to: SIMD3<Float>.self, capacity: 3)
        for i in 0..<3 {
            XCTAssertEqual(previous[i], current[i])
            XCTAssertEqual(SpringBoneTestFixtures.readBonePrevPosition(model: model, boneIndex: i),
                           SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: i))
        }
        let live = try advance(system, model: model, frames: 1)
        XCTAssertLessThan(live.worldPositions[1].y, live.previousWorldPositions[1].y)
    }

    func testFirstMovingFramePreservesInertiaAfterWarmup() throws {
        let model = try makeChain(count: 3, gravityPower: 0)
        let system = try makeSystem(model)
        system.warmupPhysics(model: model, steps: 10)
        model.nodes[0].translation.y += 0.05
        model.updateNodeTransforms()
        let chain = try advance(system, model: model, frames: 1)
        let direction = simd_normalize(SIMD3<Float>(0.1, -0.05, 0))
        let expected = SIMD3<Float>(0, 1.05, 0) + 0.1 * direction
        XCTAssertLessThan(simd_distance(chain.worldPositions[1], expected), 1e-6)
        XCTAssertLessThan(chain.worldPositions[1].y, chain.worldPositions[0].y)
    }

    func testProjectionPreservesEveryLinkThroughoutSettling() throws {
        let model = try makeChain(count: 3)
        let system = try makeSystem(model)
        for _ in 0..<60 {
            let chain = try advance(system, model: model, frames: 1)
            for i in 0..<2 {
                XCTAssertEqual(chain.segmentLength(at: i), 0.1, accuracy: 1e-6)
            }
        }
    }

    func testBonesInitializedAtBindPose() throws {
        let model = try makeChain(gravityPower: 0.5)
        let system = try makeSystem(model)
        let positions = SpringBoneTestFixtures.readBonePositions(model: model)
        XCTAssertEqual(positions.count, 5)
        XCTAssertEqual(system.lastExecutedSubstepCount, 0)
        for (i, position) in positions.enumerated() {
            let expected = SIMD3<Float>(0.1 * Float(i), 1, 0)
            XCTAssertLessThan(simd_distance(position, expected), 1e-6)
        }
    }

    func testHorizontalVsVerticalChainSettling() throws {
        let horizontal = try makeChain()
        let vertical = try makeChain(direction: [0, -1, 0])
        let horizontalPose = try advance(makeSystem(horizontal), model: horizontal, frames: 60)
        let verticalPose = try advance(makeSystem(vertical), model: vertical, frames: 60)
        XCTAssertGreaterThan(1 - horizontalPose.worldPositions[4].y, 0.05)
        XCTAssertLessThan(verticalPose.tipDisplacementFromRest, 1e-6)
    }

    func testWarmupExecutesRequestedTickCount() throws {
        let model = try makeChain(count: 3)
        let system = try makeSystem(model)
        let fresh = try makeChain(count: 3)
        let control = try makeSystem(fresh)
        for steps in [1, 10, 30] {
            system.warmupPhysics(model: model, steps: steps)
            control.warmupPhysics(model: fresh, steps: 0)
            let expected = try advance(control, model: fresh, frames: steps)
            let actual = SpringBoneTestFixtures.readBonePositions(model: model)
            XCTAssertEqual(actual, expected.worldPositions)
        }
    }

    func testLoadModelWarmsUpButWithoutWarmupDefers() throws {
        let model = try makeChain()
        let renderer = VRMRenderer(device: device)
        renderer.loadModelWithoutWarmup(model)
        let cold = try XCTUnwrap(SpringBoneTestFixtures.readBonePositions(model: model).last)
        XCTAssertEqual(cold.y, 1, accuracy: 1e-6)

        renderer.warmupPhysics(steps: 120)
        let warm = try XCTUnwrap(SpringBoneTestFixtures.readBonePositions(model: model).last)
        XCTAssertLessThan(warm.y, cold.y - 0.05)

        let autoModel = try makeChain()
        let autoRenderer = VRMRenderer(device: device)
        autoRenderer.loadModel(autoModel)
        let auto = SpringBoneTestFixtures.readBonePositions(model: autoModel)
        XCTAssertEqual(auto.count, 5)
        XCTAssertLessThan(try XCTUnwrap(auto.last).y, cold.y - 0.01)
    }

    func testWarmupUsesAuthoredStiffnessInBothModes() throws {
        var poses: [[SIMD3<Float>]] = []
        for mode: VRMSpringBoneIntegrationMode in [.vrm1Reference, .vrm1Fixed60] {
            let model = try makeChain(count: 4, gravityPower: 0.25, stiffness: 0.85)
            let system = try makeSystem(model, mode: mode)
            system.warmupPhysics(model: model, steps: 30)
            let positions = SpringBoneTestFixtures.readBonePositions(model: model)
            XCTAssertEqual(positions.count, 4)
            XCTAssertGreaterThan(positions[1].x, 0.09)
            XCTAssertLessThan(positions[1].y, 0.99)
            poses.append(positions)
        }
        for index in poses[0].indices {
            XCTAssertLessThan(simd_distance(poses[0][index], poses[1][index]), 0.00001)
        }
    }

    func testWarmupPublishesCollisionResponseWithZeroGravity() throws {
        let model = try makeChain(count: 3, gravityPower: 0)
        let anchor = VRMNode(index: 3, gltfNode: GLTFNode(name: "anchor", translation: [0, 0, 0]))
        anchor.children = [model.nodes[0]]
        model.nodes[0].parent = anchor
        model.nodes.append(anchor)
        anchor.updateWorldTransform()
        model.springBone?.colliders = [VRMCollider(
            node: 0, shape: .sphere(offset: SIMD3<Float>(0.1, -0.02, 0), radius: 0.04))]
        model.springBone?.colliderGroups = [VRMColliderGroup(colliders: [0])]
        model.springBone?.springs[0].colliderGroups = [0]
        let system = try makeSystem(model)
        let before = model.nodes[1].worldPosition
        system.warmupPhysics(model: model, steps: 30)
        let positions = SpringBoneTestFixtures.readBonePositions(model: model)
        XCTAssertGreaterThan(simd_distance(positions[1], before), 0.001)
        XCTAssertGreaterThan(simd_distance(model.nodes[1].worldPosition, before), 0.001)
        XCTAssertLessThan(simd_distance(model.nodes[1].worldPosition, positions[1]), 1e-5)
    }

    private func makeChain(
        count: Int = 5, direction: SIMD3<Float> = [1, 0, 0],
        gravityPower: Float = 1, stiffness: Float = 0
    ) throws -> VRMModel {
        let model = try SpringBoneTestFixtures.makeChainModel(
            device: device,
            names: (0..<count).map { "spring_\($0)" },
            translations: [[0, 1, 0]] + Array(repeating: direction * 0.1, count: count - 1)
        )
        var spring = VRMSpring(name: "Chain")
        spring.joints = (0..<count).map { i in
            var joint = SpringBoneTestFixtures.defaultJoint(node: i)
            joint.gravityPower = gravityPower
            joint.stiffness = stiffness
            return joint
        }
        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        model.springBone = springBone
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        return model
    }

    private func makeSystem(
        _ model: VRMModel, mode: VRMSpringBoneIntegrationMode = .vrm1Fixed60
    ) throws -> SpringBoneComputeSystem {
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = mode
        try system.rebuildSpringBoneData(model: model, warmupNewChainSteps: 0)
        return system
    }

    private func advance(
        _ system: SpringBoneComputeSystem, model: VRMModel, frames: Int
    ) throws -> VRMSpringBoneChainSolverSnapshot {
        for _ in 0..<frames {
            system.update(model: model, deltaTime: 1.0 / 60)
            system.waitForPendingFrame()
            XCTAssertEqual(system.lastExecutedSubstepCount, 1)
        }
        return try XCTUnwrap(system.latestSolverSnapshot().first)
    }
}
