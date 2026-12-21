// Copyright 2025 Arkavo
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

final class SpringBoneGlobalParamsLayoutTests: XCTestCase {
    func testStepParameterLayout() {
        typealias Step = MemoryLayout<ReferenceStepParamsGPU>
        XCTAssertEqual(Step.size, 52)
        XCTAssertEqual(Step.stride, 64)
        XCTAssertEqual(Step.alignment, 16)
        XCTAssertEqual(Step.offset(of: \.externalForce), 0)
        XCTAssertEqual(Step.offset(of: \.deltaTime), 16)
        XCTAssertEqual(Step.offset(of: \.numChains), 20)
        XCTAssertEqual(Step.offset(of: \.traceEnabled), 24)
        XCTAssertEqual(Step.offset(of: \.numBones), 28)
        XCTAssertEqual(Step.offset(of: \.wind), 32)
        XCTAssertEqual(Step.offset(of: \.dragMultiplier), 48)
    }

    func testChainDescriptorLayout() {
        typealias Chain = MemoryLayout<ReferenceChainDescGPU>
        XCTAssertEqual(Chain.size, 368)
        XCTAssertEqual(Chain.stride, 368)
        XCTAssertEqual(Chain.alignment, 16)
        XCTAssertEqual(Chain.offset(of: \.boneStart), 0)
        XCTAssertEqual(Chain.offset(of: \.boneCount), 4)
        XCTAssertEqual(Chain.offset(of: \.colliderStart), 8)
        XCTAssertEqual(Chain.offset(of: \.colliderCount), 12)
        XCTAssertEqual(Chain.offset(of: \.rootLiveTranslation), 16)
        XCTAssertEqual(Chain.offset(of: \.rootLiveScale), 32)
        XCTAssertEqual(Chain.offset(of: \.parentDepBoneIndex), 48)
        XCTAssertEqual(Chain.offset(of: \.enhancedFlags), 52)
        XCTAssertEqual(Chain.offset(of: \.asleep), 56)
        XCTAssertEqual(Chain.offset(of: \.hasDependents), 60)
        XCTAssertEqual(Chain.offset(of: \.rootParentWorld), 64)
        XCTAssertEqual(Chain.offset(of: \.parentDepRelativePrefix), 128)
        XCTAssertEqual(Chain.offset(of: \.centerToWorld), 192)
        XCTAssertEqual(Chain.offset(of: \.worldToCenter), 256)
        XCTAssertEqual(Chain.offset(of: \.inertia), 320)
        XCTAssertEqual(Chain.offset(of: \.airflow), 336)
        XCTAssertEqual(Chain.offset(of: \.windScale), 352)
    }

    func testDefaultValues() {
        // Test that default initializer sets correct values
        let params = SpringBoneGlobalParams(
            gravity: SIMD3<Float>(0, -9.8, 0),
            windAmplitude: 0,
            windFrequency: 1.0,
            windPhase: 0,
            windDirection: SIMD3<Float>(1, 0, 0),
            numBones: 10,
            numSpheres: 2,
            numCapsules: 1
        )

        XCTAssertEqual(params.gravity.y, -9.8, accuracy: 0.001)
        XCTAssertEqual(params.numPlanes, 0, "Default numPlanes should be 0")
        XCTAssertEqual(params.dragMultiplier, 1)
        XCTAssertEqual(params.externalVelocity, .zero, "Default externalVelocity should be zero")
    }

    func testExternalVelocity() {
        // Test custom external velocity for character movement inertia
        let velocity = SIMD3<Float>(1.5, 0, -0.5)
        let params = SpringBoneGlobalParams(
            gravity: SIMD3<Float>(0, -9.8, 0),
            windAmplitude: 0,
            windFrequency: 1.0,
            windPhase: 0,
            windDirection: SIMD3<Float>(1, 0, 0),
            numBones: 10,
            numSpheres: 2,
            numCapsules: 1,
            externalVelocity: velocity
        )

        XCTAssertEqual(params.externalVelocity.x, 1.5, accuracy: 0.001)
        XCTAssertEqual(params.externalVelocity.y, 0, accuracy: 0.001)
        XCTAssertEqual(params.externalVelocity.z, -0.5, accuracy: 0.001)
    }

    func testUploadedInertiaDuringMovementAndStop() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let (model, system) = try SpringBoneTestFixtures.makePopulatedSystem(device: device)

        func stepVelocity(_ velocity: SIMD3<Float>) throws -> ReferenceChainDescGPU {
            model.springBoneGlobalParams?.externalVelocity = velocity
            let cb = try SpringBoneTestFixtures.runFrame(system: system, model: model, commandQueue: queue)
            XCTAssertNil(cb.error)
            let buffer = try XCTUnwrap(system.referenceState.chainDescsBuffer)
            return buffer.contents().load(as: ReferenceChainDescGPU.self)
        }

        // Accelerating 0 -> (2, 0, 0) produces slew-limited backward acceleration inertia (-0.4/tick)
        // and -X airflow; once slewed across 5 ticks, steady (2, 0, 0) has zero inertia and active airflow.
        let accel = try stepVelocity([2, 0, 0])
        XCTAssertEqual(simd_distance(accel.inertia, [-0.4, 0, 0]), 0, accuracy: 0.001)
        XCTAssertLessThan(accel.airflow.x, -0.05)
        XCTAssertEqual(accel.airflow.y, 0, accuracy: 1e-5)
        XCTAssertEqual(accel.airflow.z, 0, accuracy: 1e-5)

        var steady = accel
        for _ in 0..<5 { steady = try stepVelocity([2, 0, 0]) }
        XCTAssertEqual(steady.inertia, .zero)
        XCTAssertLessThan(steady.airflow.x, -0.05)

        // Turning (2, 0, 0) -> (0, 0, 1.5) triggers acceleration inertia along (+X, -Z) and -Z airflow.
        let turn = try stepVelocity([0, 0, 1.5])
        XCTAssertGreaterThan(turn.inertia.x, 0.1)
        XCTAssertLessThan(turn.inertia.z, -0.1)
        XCTAssertLessThan(turn.airflow.z, 0)

        // Braking to zero triggers forward follow-through inertia and zero airflow;
        // once slewed to rest, both inertia and airflow return to zero.
        let brake = try stepVelocity(.zero)
        XCTAssertGreaterThan(simd_length(brake.inertia), 0.1)
        XCTAssertEqual(brake.airflow, .zero)

        var stopped = brake
        for _ in 0..<6 { stopped = try stepVelocity(.zero) }
        XCTAssertEqual(stopped.inertia, .zero)
        XCTAssertEqual(stopped.airflow, .zero)
    }
}
