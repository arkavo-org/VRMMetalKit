//
// Copyright 2025 Arkavo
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
import simd
@testable import VRMMetalKit

@MainActor
func loadContactTestSystem(_ device: MTLDevice) async throws -> (VRMModel, SpringBoneComputeSystem) {
    let path = getTestVRM10ModelPath()
    try requireFixture(path, hint: testVRM10Filename)
    let model = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device,
        options: VRMLoadingOptions(augmentSpringBoneColliders: true))
    model.updateNodeTransforms()
    try model.initializeSpringBoneGPUSystem(device: device)
    let system = try SpringBoneComputeSystem(device: device)
    try system.populateSpringBoneData(model: model)
    return (model, system)
}

/// Compare the same settling motion with and without injected contacts.
@MainActor
func assertInjectedSpherePushesBones(
    file: StaticString = #filePath, line: UInt = #line,
    inject: (SpringBoneComputeSystem, ForeignColliderSnapshot) -> Void
) async throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
    let (model, system) = try await loadContactTestSystem(device)
    let (control, baseline) = try await loadContactTestSystem(device)
    func advance(_ model: VRMModel, _ system: SpringBoneComputeSystem) {
        system.update(model: model, deltaTime: 1.0 / 60.0)
        system.waitForPendingFrame()
    }

    for _ in 0..<10 {
        inject(system, ForeignColliderSnapshot())
        advance(model, system)
        advance(control, baseline)
    }
    let settled = system.latestSolverSnapshot().flatMap(\.worldPositions)
    XCTAssertFalse(settled.isEmpty, file: file, line: line)
    XCTAssertEqual(settled, baseline.latestSolverSnapshot().flatMap(\.worldPositions), file: file, line: line)
    let centroid = settled.reduce(SIMD3<Float>.zero, +) / Float(max(settled.count, 1))
    let sphere = SphereCollider(center: centroid, radius: 0.5, groupMask: 0)
    for _ in 0..<20 {
        inject(system, ForeignColliderSnapshot(spheres: [sphere]))
        advance(model, system)
        advance(control, baseline)
    }

    let pushed = system.latestSolverSnapshot().flatMap(\.worldPositions)
    let unperturbed = baseline.latestSolverSnapshot().flatMap(\.worldPositions)
    XCTAssertEqual(pushed.count, settled.count, file: file, line: line)
    XCTAssertEqual(unperturbed.count, pushed.count, file: file, line: line)
    XCTAssertTrue(zip(pushed, unperturbed).contains { simd_distance($0, $1) > 1e-3 },
                  "The sphere must move a joint relative to the unperturbed simulation", file: file, line: line)
}

final class SpringBoneForeignSinkTests: XCTestCase {
    @MainActor func testInjectedForeignSpherePushesBones() async throws {
        try await assertInjectedSpherePushesBones { $0.setForeignColliders($1) }
    }

    /// A departed partner must leave no active contacts in the next solver tick.
    @MainActor func testClearLeavesZeroActiveForeign() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let (model, system) = try await loadContactTestSystem(device)
        let s = SphereCollider(center: .zero, radius: 0.3, groupMask: 0)
        system.setForeignColliders(ForeignColliderSnapshot(spheres: [s], capsules: []))
        system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertEqual(system.activeForeignSpheres, 1)
        // Clear (empty snapshot) — must zero the active count, not keep the last.
        system.setForeignColliders(ForeignColliderSnapshot())
        system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertEqual(system.activeForeignSpheres, 0)
        let params = try XCTUnwrap(system.referenceState.enhancedParamsBuffer)
            .contents().load(as: ReferenceEnhancedParamsGPU.self)
        XCTAssertEqual(params.numForeignColliders, 0)
    }

    /// Over-capacity injection is clamped, not silently dropped without notice.
    @MainActor func testOverCapacityClampsToReservedSlots() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let (model, system) = try await loadContactTestSystem(device)
        let cap = VRMConstants.Physics.maxContactPartners * VRMConstants.Physics.foreignSphereSlotsPerPartner
        let center = try XCTUnwrap(system.referenceState.chainMeta.first?.rootNode).worldPosition
        let many = (0..<(cap + 5)).map { _ in SphereCollider(center: center, radius: 0.1, groupMask: 0) }
        system.setForeignColliders(ForeignColliderSnapshot(spheres: many, capsules: []))
        system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertEqual(system.activeForeignSpheres, cap, "clamped to reserved sphere slots")
        let params = try XCTUnwrap(system.referenceState.enhancedParamsBuffer)
            .contents().load(as: ReferenceEnhancedParamsGPU.self)
        XCTAssertEqual(Int(params.numForeignColliders), cap)
    }

    @MainActor func testWarmupHonorsActiveForeignSphereCount() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let (model, system) = try await loadContactTestSystem(device)
        let center = try XCTUnwrap(system.referenceState.chainMeta.first?.rootNode).worldPosition
        let s = SphereCollider(center: center, radius: 0.3, groupMask: 0)
        system.setForeignColliders(ForeignColliderSnapshot(spheres: [s], capsules: []))
        system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertEqual(system.activeForeignSpheres, 1, "a foreign contact must be active before warmup")

        system.warmupPhysics(model: model, steps: 2)

        XCTAssertEqual(system.activeForeignSpheres, 1, "warmup must not reset the active foreign count")
        let state = system.referenceState
        let params = try XCTUnwrap(state.enhancedParamsBuffer).contents().load(as: ReferenceEnhancedParamsGPU.self)
        XCTAssertEqual(params.numForeignColliders, 1)
        XCTAssertEqual(Int(params.numSyntheticColliders), state.syntheticColliders.count)
        let uploaded = try XCTUnwrap(state.syntheticCollidersBuffer).contents()
            .assumingMemoryBound(to: ReferenceSyntheticColliderGPU.self)[Int(params.numSyntheticColliders)]
        XCTAssertEqual(uploaded.shapeType, 0)
        XCTAssertEqual(uploaded.p0, s.center)
        XCTAssertEqual(uploaded.radius, s.radius)
    }

    /// Model-reload boundary (review follow-up): the compute system is
    /// constructed once per `VRMRenderer` and reused across `loadModel()`
    /// calls. `populateSpringBoneData` must reset the foreign sink so a
    /// freshly populated model never inherits a stale, wrong-world-space
    /// foreign set from the previously loaded model (design §4.1's
    /// replace-or-clear contract applies across model boundaries too).
    @MainActor func testPopulateResetsForeignStateAcrossModelReload() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let (modelA, system) = try await loadContactTestSystem(device)

        let s = SphereCollider(center: .zero, radius: 0.3, groupMask: 0)
        system.setForeignColliders(ForeignColliderSnapshot(spheres: [s], capsules: []))
        system.update(model: modelA, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertGreaterThan(system.activeForeignSpheres, 0,
            "sanity check: avatar A's foreign sphere must be active before the reload")

        // Reuse the SAME compute system for a second model load, as
        // VRMRenderer does across loadModel() calls.
        let path = getTestVRM10ModelPath()
        try requireFixture(path, hint: testVRM10Filename)
        let modelB = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device,
            options: VRMLoadingOptions(augmentSpringBoneColliders: true))
        modelB.updateNodeTransforms()
        try modelB.initializeSpringBoneGPUSystem(device: device)
        try system.populateSpringBoneData(model: modelB)

        // No setForeignColliders call for modelB — if the sink carried A's
        // state forward, this would still report the stale active count.
        system.update(model: modelB, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertEqual(system.activeForeignSpheres, 0,
            "avatar A's foreign colliders must not carry into freshly populated avatar B")
    }
}
