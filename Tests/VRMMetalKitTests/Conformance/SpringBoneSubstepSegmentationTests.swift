//
// Copyright 2025 Arkavo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Each encoded tick must retain its input transforms and contacts until the GPU reads them.
@MainActor
final class SpringBoneSubstepSegmentationTests: XCTestCase {
    private let residentTicks = 6

    func testHostRewrittenBuffersAreAllocatedOneSlotPerSubstep() async throws {
        let (system, _) = try await loadSimulated()
        let state = system.referenceState
        let slots = SpringBoneBuffers.maxBufferedFrames * residentTicks
        let inputs = [
            (state.chainDescsBuffer, state.chainDescsStride),
            (state.collidersBuffer, state.collidersStride),
            (state.stepParamsBuffer, state.stepParamsStride),
            (state.enhancedParamsBuffer, state.enhancedParamsStride),
            (state.syntheticCollidersBuffer, state.syntheticCollidersStride),
        ]
        for (buffer, stride) in inputs {
            let allocated = try XCTUnwrap(buffer)
            XCTAssertGreaterThan(stride, 0)
            XCTAssertEqual(allocated.length, stride * slots, allocated.label ?? "SpringBone input")
        }
        XCTAssertEqual(SpringBoneComputeSystem.maxFixed60SubstepsPerFrame, 60)
    }

    func testEachSubstepInterpolatesIntoItsOwnSlot() async throws {
        let (system, model) = try await loadSimulated()
        let state = system.referenceState
        let root = try XCTUnwrap(state.chainMeta.first?.rootNode)
        let parent = try XCTUnwrap(root.parent)
        let start = parent.rotation
        parent.rotation = start * simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(1, 0, 0))
        model.updateNodeTransforms()
        system.update(model: model, deltaTime: 1.0 / 30.0)
        system.waitForPendingFrame()
        XCTAssertEqual(system.lastExecutedSubstepCount, 2)

        let buffer = try XCTUnwrap(state.chainDescsBuffer)
        let down = SIMD3<Float>(0, -1, 0)
        for slot in 0..<2 {
            let descriptor = buffer.contents().advanced(by: state.chainDescsStride * slot)
                .load(as: ReferenceChainDescGPU.self)
            let axis = descriptor.rootParentWorld * SIMD4<Float>(down, 0)
            let expected = slot == 0 ? simd_normalize(SIMD3<Float>(0, -1, -1)) : SIMD3<Float>(0, 0, -1)
            XCTAssertEqual(simd_length(SIMD3<Float>(axis.x, axis.y, axis.z) - expected), 0, accuracy: 1e-5,
                           "Tick \(slot) must read its own interpolated transform")
        }
    }

    func testOverflowTicksUseDistinctInputsAndLeaveResidentSlotsIntact() async throws {
        let (batched, model) = try await loadSimulated()
        let (control, controlModel) = try await loadSimulated()
        let anchor = try XCTUnwrap(batched.referenceState.chainMeta.first?.rootNode)
        let controlAnchor = try XCTUnwrap(control.referenceState.chainMeta.first?.rootNode)
        let start = anchor.translation
        let end = start + SIMD3<Float>(0.125, 0, 0)
        let resident = try XCTUnwrap(batched.referenceState.chainDescsBuffer)
        let first = resident.contents().load(as: ReferenceChainDescGPU.self)

        anchor.translation = end
        model.updateNodeTransforms()
        batched.update(model: model, deltaTime: 1)
        batched.waitForPendingFrame()
        XCTAssertEqual(batched.lastExecutedSubstepCount, 60)
        XCTAssertEqual(resident.contents().load(as: ReferenceChainDescGPU.self).rootLiveTranslation,
                       first.rootLiveTranslation)

        for tick in 1...60 {
            controlAnchor.translation = simd_mix(start, end, SIMD3<Float>(repeating: Float(tick) / 60))
            controlModel.updateNodeTransforms()
            control.update(model: controlModel, deltaTime: 1.0 / 60.0)
            control.waitForPendingFrame()
        }
        let actual = try XCTUnwrap(batched.latestSolverSnapshot().first)
        let expected = try XCTUnwrap(control.latestSolverSnapshot().first)
        XCTAssertEqual(actual.worldPositions.count, expected.worldPositions.count)
        XCTAssertGreaterThan(actual.worldPositions.count, 1)
        for (a, b) in zip(actual.worldPositions, expected.worldPositions) {
            XCTAssertEqual(simd_distance(a, b), 0, accuracy: 1e-5)
        }
        for (a, b) in zip(actual.previousWorldPositions, expected.previousWorldPositions) {
            XCTAssertEqual(simd_distance(a, b), 0, accuracy: 1e-5)
        }
    }

    private func loadSimulated() async throws -> (SpringBoneComputeSystem, VRMModel) {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let url = try XCTUnwrap(Bundle.module.url(
            forResource: "swing_springbone_stiffness_0p2", withExtension: "vrm",
            subdirectory: "TestData/Conformance"))
        let model = try await VRMModel.load(from: url, device: device)
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        system.warmupPhysics(model: model, steps: 30)
        return (system, model)
    }
}
