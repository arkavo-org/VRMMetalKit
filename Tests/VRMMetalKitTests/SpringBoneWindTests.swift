// Copyright 2025 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Tests for SpringBone wind functionality
/// Verifies that wind parameters actually affect spring bone physics
final class SpringBoneWindTests: XCTestCase {

    var device: MTLDevice!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    private func step(
        _ system: SpringBoneComputeSystem, _ model: VRMModel, queue: MTLCommandQueue,
        deltaTime: Double = 1.0 / 60
    ) throws -> [SIMD3<Float>] {
        let cb = try SpringBoneTestFixtures.runFrame(
            system: system, model: model, commandQueue: queue, deltaTime: deltaTime)
        XCTAssertNil(cb.error)
        let state = system.referenceState
        let params = try XCTUnwrap(state.stepParamsBuffer)
        return (0..<system.lastExecutedSubstepCount).map { tick in
            params.contents().advanced(by: state.stepParamsStride * tick)
                .load(as: ReferenceStepParamsGPU.self).wind
        }
    }

    func testZeroAmplitudeAndRawReferenceIgnoreWind() throws {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        for mode: VRMSpringBoneIntegrationMode in [.vrm1Fixed60, .vrm1Reference] {
            let (model, system) = try SpringBoneTestFixtures.makePopulatedSystem(device: device, mode: mode)
            model.springBoneGlobalParams?.windAmplitude = mode == .vrm1Reference ? 5 : 0
            model.springBoneGlobalParams?.windPhase = 0.5
            let wind = try step(system, model, queue: queue)
            XCTAssertEqual(wind, [.zero])
            let chain = try XCTUnwrap(system.latestSolverSnapshot().first)
            XCTAssertEqual(chain.tipOffsetFromRest.x, 0, accuracy: 1e-6)
        }
    }

    func testStaticWindAtZeroPhaseDeflectsTail() throws {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let (model, system) = try SpringBoneTestFixtures.makePopulatedSystem(device: device)
        model.springBoneGlobalParams?.windAmplitude = 5
        model.springBoneGlobalParams?.windFrequency = 2
        model.springBoneGlobalParams?.windPhase = 0
        model.springBoneGlobalParams?.windDirection = [0, 0, -1]
        let initial = try step(system, model, queue: queue)
        XCTAssertEqual(initial, [[0, 0, -4.25]])
        try SpringBoneTestFixtures.runFrames(59, system: system, model: model, commandQueue: queue)
        XCTAssertEqual(system.testChainAsleep, [true])
        let chain = try XCTUnwrap(system.latestSolverSnapshot().first)
        XCTAssertLessThan(chain.tipOffsetFromRest.z, -0.01)
        XCTAssertEqual(chain.tipOffsetFromRest.x, 0, accuracy: 1e-6)
        model.springBoneGlobalParams?.windDirection = [0, 0, 1]
        let reversed = try step(system, model, queue: queue)
        XCTAssertEqual(reversed, [[0, 0, 4.25]])
        XCTAssertEqual(system.testChainAsleep, [false])
    }

    func testWindPhaseIsInterpolatedAtEachFixedTick() throws {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let (model, system) = try SpringBoneTestFixtures.makePopulatedSystem(device: device)
        model.springBoneGlobalParams?.windAmplitude = 5
        model.springBoneGlobalParams?.windFrequency = 2
        model.springBoneGlobalParams?.windPhase = 0
        let initial = try step(system, model, queue: queue)
        XCTAssertEqual(initial, [[4.25, 0, 0]])
        model.springBoneGlobalParams?.windPhase = 1
        let wind = try step(system, model, queue: queue, deltaTime: 1.0 / 30)
        XCTAssertEqual(wind.count, 2)
        for (value, phase) in zip(wind, [Float(0.5), 1]) {
            let gust: Float = 0.85 + 0.15 * sin(phase) + 0.045 * sin(2.6 * phase)
            XCTAssertEqual(value.x, 5 * gust, accuracy: 1e-5)
            XCTAssertGreaterThan(value.x, 1)
        }
    }

    func testAdvancingWindPhaseModulatesForceWithoutReversingIt() throws {
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let (model, system) = try SpringBoneTestFixtures.makePopulatedSystem(device: device)
        model.springBoneGlobalParams?.windAmplitude = 5
        model.springBoneGlobalParams?.windFrequency = 2 * .pi
        var forces: [Float] = []
        for frame in 1...120 {
            model.springBoneGlobalParams?.windPhase = Float(frame) / 60
            let wind = try step(system, model, queue: queue)
            let force = try XCTUnwrap(wind.first).x
            XCTAssertGreaterThan(force, 0)
            forces.append(force)
        }
        XCTAssertEqual(try XCTUnwrap(model.springBoneGlobalParams).windPhase, 2)
        XCTAssertEqual(try XCTUnwrap(forces.max()), 5.0002, accuracy: 0.001)
        XCTAssertEqual(try XCTUnwrap(forces.min()), 3.3331, accuracy: 0.001)
        XCTAssertGreaterThan(Set(forces.map { Int($0 * 100) }).count, 10)
    }

    // MARK: - SpringBoneGlobalParams Wind Tests

    /// Test SpringBoneGlobalParams can hold wind configuration
    func testGlobalParamsWindConfiguration() throws {
        let params = SpringBoneGlobalParams(
            gravity: SIMD3<Float>(0, -10, 0),
            windAmplitude: 5.0,
            windFrequency: 2.0,
            windPhase: 1.5,
            windDirection: simd_normalize(SIMD3<Float>(1, 0, 0.3)),
            numBones: 10,
            numSpheres: 0,
            numCapsules: 0
        )

        XCTAssertEqual(params.windAmplitude, 5.0)
        XCTAssertEqual(params.windFrequency, 2.0)
        XCTAssertEqual(params.windPhase, 1.5)
        XCTAssertGreaterThan(simd_length(params.windDirection), 0.99)
    }

    /// Test that wind parameters can be updated on existing params
    func testGlobalParamsWindUpdate() throws {
        var params = SpringBoneGlobalParams(
            gravity: SIMD3<Float>(0, -10, 0),
            windAmplitude: 0.0,
            windFrequency: 0.0,
            windPhase: 0.0,
            windDirection: SIMD3<Float>(1, 0, 0),
            numBones: 10,
            numSpheres: 0,
            numCapsules: 0
        )

        // Enable wind
        params.windAmplitude = 5.0
        params.windFrequency = 2.0
        params.windPhase = 0.5
        params.windDirection = simd_normalize(SIMD3<Float>(1, 0, 0.3))

        XCTAssertEqual(params.windAmplitude, 5.0)
        XCTAssertEqual(params.windPhase, 0.5)
    }
}
