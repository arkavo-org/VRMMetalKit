// Copyright 2025 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Per-joint gravityPower is applied once per tick in addition to world gravity.
final class SpringBoneGravityScaleTests: XCTestCase {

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

    /// Sideways gravity separates the joint's contribution from the downward
    /// force supplied by the host. The first link has an exact projected solution.
    private func buildSidewaysGravityChain(
        boneCount: Int,
        gravityPower: Float
    ) throws -> VRMModel {
        let boneLength: Float = 1.0
        let model = try SpringBoneTestFixtures.makeVerticalChain(
            device: device,
            boneCount: boneCount,
            boneLength: boneLength,
            rootY: Float(boneCount)
        )

        var joints: [VRMSpringJoint] = []
        for i in 0..<boneCount {
            var joint = VRMSpringJoint(node: i)
            joint.hitRadius = 0.02
            joint.stiffness = 0.0                       // isolate gravity from bind-pose pull
            joint.gravityPower = gravityPower
            joint.gravityDir = SIMD3<Float>(1, 0, 0)    // sideways: bends the vertical chain
            joint.dragForce = 0.0
            joints.append(joint)
        }
        var spring = VRMSpring(name: "SidewaysGravityChain")
        spring.joints = joints
        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        model.springBone = springBone

        let buffers = SpringBoneBuffers(device: device)
        buffers.allocateBuffers(numBones: boneCount, numSpheres: 0, numCapsules: 0)
        model.springBoneBuffers = buffers

        model.springBoneGlobalParams = SpringBoneTestFixtures.defaultGlobalParams(
            numBones: boneCount,
            gravity: SIMD3<Float>(0, -9.8, 0)
        )
        return model
    }

    private func firstStep(
        mode: VRMSpringBoneIntegrationMode, dt: Double, gravityPower: Float
    ) throws -> Float {
        let model = try buildSidewaysGravityChain(boneCount: 4, gravityPower: gravityPower)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = mode
        try system.populateSpringBoneData(model: model)
        let cb = try SpringBoneTestFixtures.runFrame(
            system: system, model: model, commandQueue: commandQueue, deltaTime: dt)
        XCTAssertNil(cb.error)
        XCTAssertEqual(system.lastExecutedSubstepCount, 1)

        let link = SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: 1)
        let unprojected = SIMD3<Float>(gravityPower * Float(dt), -1 - 9.8 * Float(dt), 0)
        XCTAssertEqual(link.x, simd_normalize(unprojected).x, accuracy: 1e-6)
        return SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: 3).x
    }

    func testFirstStepGravityMatchesSpecScale() throws {
        for mode: VRMSpringBoneIntegrationMode in [.vrm1Fixed60, .vrm1Reference] {
            let dt = mode == .vrm1Fixed60 ? 1.0 / 60 : 1.0 / 120
            let displacement = try firstStep(mode: mode, dt: dt, gravityPower: 0.5)
            let expected = 0.5 * Float(dt)
            XCTAssertEqual(displacement, expected, accuracy: expected * 0.25)
        }
    }

    func testGravityScalesLinearlyWithPower() throws {
        for mode: VRMSpringBoneIntegrationMode in [.vrm1Fixed60, .vrm1Reference] {
            let dt = mode == .vrm1Fixed60 ? 1.0 / 60 : 1.0 / 120
            let half = try firstStep(mode: mode, dt: dt, gravityPower: 0.5)
            let full = try firstStep(mode: mode, dt: dt, gravityPower: 1)
            XCTAssertEqual(full, 2 * half, accuracy: half * 0.1)
            XCTAssertEqual(full, Float(dt), accuracy: Float(dt) * 0.25)
        }
    }
}
