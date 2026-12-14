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
        XCTAssertEqual(Chain.size, 336)
        XCTAssertEqual(Chain.stride, 336)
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
        let velocities: [SIMD3<Float>] = [[2, 0, 0], [0, 0, 1.5], .zero]
        for velocity in velocities {
            model.springBoneGlobalParams?.externalVelocity = velocity
            let cb = try SpringBoneTestFixtures.runFrame(system: system, model: model, commandQueue: queue)
            XCTAssertNil(cb.error)
            let buffer = try XCTUnwrap(system.referenceState.chainDescsBuffer)
            let chain = buffer.contents().load(as: ReferenceChainDescGPU.self)
            XCTAssertEqual(simd_distance(chain.inertia, velocity * -0.5), 0, accuracy: 0.001)
            if velocity == .zero {
                XCTAssertEqual(chain.inertia, .zero)
            }
        }
    }
}
