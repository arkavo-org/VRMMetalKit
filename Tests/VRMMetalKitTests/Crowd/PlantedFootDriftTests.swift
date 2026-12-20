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

final class PlantedFootDriftTests: XCTestCase {

    @MainActor private func avatar(_ device: MTLDevice, index: Int) async throws
        -> CrowdFrameStepper.Avatar {
        let path = getTestVRM10ModelPath(); try requireFixture(path, hint: testVRM10Filename)
        let model = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device,
            options: VRMLoadingOptions(augmentSpringBoneColliders: false))
        var config = RendererConfig(); config.synchronousSpringBone = true
        let r = VRMRenderer(device: device, config: config)
        r.loadModel(model)
        for root in model.nodes where root.parent == nil {
            root.rotation = CrowdPlacement.facing(avatarIndex: index, avatarCount: 2)
        }
        model.updateNodeTransforms()
        return CrowdFrameStepper.Avatar(renderer: r, model: model, player: AnimationPlayer(), index: index)
    }

    @MainActor private func anklePositions(_ model: VRMModel) throws -> (SIMD3<Float>, SIMD3<Float>) {
        let humanoid = try XCTUnwrap(model.humanoid)
        let l = try XCTUnwrap(humanoid.getBoneNode(.leftFoot))
        let r = try XCTUnwrap(humanoid.getBoneNode(.rightFoot))
        return (model.nodes[l].worldPosition, model.nodes[r].worldPosition)
    }

    private static let crowdCumulativeDriftThreshold: Float = 0.002

    @MainActor func testPlantedFootHoldsWorldPositionUnderShove() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let a = try await avatar(device, index: 0)
        let b = try await avatar(device, index: 1)
        let driver = CrowdMotionDriver(startSep: 0.12, holdSep: 0.12,
                                       approachStart: 0.0, approachEnd: 0.01, holdEnd: 1.0, partEnd: 1.0)
        let stepper = CrowdFrameStepper(avatars: [a, b], driver: driver, group: nil, fps: 60,
                                        stagger: StaggerShoveParams())

        var maxDrift: Float = 0
        for f in 0..<60 {
            stepper.step(frameTime: Float(f) / 60.0)
            let controller = try XCTUnwrap(stepper.captureStepController(forAvatar: 0))
            let now = try anklePositions(a.model)
            // Compare against the controller's own OWN locked target, not the
            // previous frame's ankle position: `target(_:)` is fixed for the
            // whole planted interval, so this measures CUMULATIVE drift from
            // the plant, not a per-frame delta. Per-frame delta cannot fail
            // for a root-tracking foot, because the shove itself is
            // rate-limited to ≤2.3mm/frame (`StaggerShoveSolver.velocityCap`
            // = 0.14 m/s at 1/60s) — a foot that slides in lockstep with the
            // root would ALSO show ≤2.3mm/frame, indistinguishable from a
            // correctly-held foot's solver noise at a per-frame threshold.
            if case .planted = controller.phase(.left) {
                maxDrift = max(maxDrift, simd_length(now.0 - controller.target(.left)))
            }
            if case .planted = controller.phase(.right) {
                maxDrift = max(maxDrift, simd_length(now.1 - controller.target(.right)))
            }
        }

        XCTAssertLessThan(maxDrift, Self.crowdCumulativeDriftThreshold,
                          "a planted foot tracked the shoved root instead of holding its world pivot")
    }
}


private final class FixedPlant: FootTargetSource {
    var target: SIMD3<Float>?
    private(set) var updates = 0
    private(set) var resets = 0
    private(set) var lastLeft: SIMD3<Float>?
    func reset() {
        resets += 1
        target = nil
    }
    func update(leftFootPos: SIMD3<Float>, rightFootPos: SIMD3<Float>, deltaTime: Float) {
        updates += 1
        lastLeft = leftFootPos
    }
    func plantedTarget(_ foot: BalanceModel.Foot) -> SIMD3<Float>? { foot == .left ? target : nil }
}

extension PlantedFootDriftTests {
    @MainActor func testFootIKResumesAfterEachStagger() async throws {
        try await verifyRecovery(reactions: nil)
    }

    @MainActor func testCustomClipLeavesCaptureAndFootRecoveryActive() async throws {
        let reactions = CrowdReactionController()
        var starts = 0
        var ends = 0
        reactions.onContact = { if $0.avatarID == 0 && $0.phase == .ended { ends += 1 } }
        reactions.reactionFor = { event in
            guard event.avatarID == 0 else { return .suppressGesture }
            starts += 1
            var clip = AnimationClip(duration: 2)
            clip.addEulerTrack(bone: .leftUpperArm, axis: .z) { time in 0.4 * cos(time) }
            return .clip(clip)
        }
        try await verifyRecovery(reactions: reactions)
        XCTAssertEqual(starts, 2)
        XCTAssertEqual(ends, 2)
    }

    @MainActor private func verifyRecovery(reactions: CrowdReactionController?) async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let a = try await avatar(device, index: 0)
        let b = try await avatar(device, index: 1)
        let plant = FixedPlant()
        let ik = IKLayer()
        ik.footTargetSource = plant
        let first = CrowdFrameStepper.Avatar(renderer: a.renderer, model: a.model, player: a.player,
                                             index: 0, footIK: ik)
        let driver = CrowdMotionDriver(startSep: 0.8, holdSep: 0.05, approachStart: 0.1,
                                       approachEnd: 0.3, holdEnd: 0.5, partEnd: 0.7)
        let stepper = CrowdFrameStepper(avatars: [first, b], driver: driver, group: nil, fps: 60,
                                        stagger: StaggerShoveParams(shoveGain: 1),
                                        armCounterbalance: ArmCounterbalanceParams())
        let controller = try XCTUnwrap(stepper.captureStepController(forAvatar: 0))
        stepper.reactions = reactions
        controller.params.swingDuration = 0.21
        let brace = try XCTUnwrap(stepper.armCounterbalanceLayer(forAvatar: 0))
        let armIndex = try XCTUnwrap(a.model.humanoid?.getBoneNode(.leftUpperArm))
        let arm = a.model.nodes[armIndex]
        var expectedArm = arm.rotation

        for cycle in 1...2 {
            var duringContact = 0
            var afterSeparation = 0
            var peakOffset: Float = 0
            var peakArmAngle: Float = 0
            var resumed = false
            var hostEdited = false
            for frame in 0..<360 {
                if cycle == 2 && brace.currentPose.isActive && !hostEdited {
                    expectedArm = simd_quatf(angle: 0.1, axis: SIMD3<Float>(0, 0, 1))
                    arm.rotation = expectedArm
                    hostEdited = true
                }
                if frame == 140 { plant.target = try anklePositions(a.model).0 }
                let previous = plant.updates
                stepper.step(frameTime: Float(frame) / 359)
                let calls = plant.updates - previous
                if frame > 170 && calls > 0 && !resumed {
                    resumed = true
                    XCTAssertNil(plant.target)
                    XCTAssertEqual(plant.resets, cycle)
                    let ankle = try anklePositions(a.model).0
                    XCTAssertLessThan(try simd_distance(ankle, XCTUnwrap(plant.lastLeft)), 0.002)
                }
                if (130..<170).contains(frame) { duringContact += calls }
                if frame >= 300 && calls == 1 { afterSeparation += 1 }
                let solver = try XCTUnwrap(stepper.staggerSolver(forAvatar: 0))
                peakOffset = max(peakOffset, simd_length(solver.offset))
                peakArmAngle = max(peakArmAngle, simd_angle(expectedArm.inverse * arm.rotation))
            }
            XCTAssertGreaterThan(peakOffset, 0.01)
            XCTAssertEqual(duringContact, 0, "Capture stepping owns the feet during contact")
            XCTAssertEqual(afterSeparation, 60, "Foot IK must resume after cycle \(cycle)")
            XCTAssertEqual(plant.resets, cycle)
            XCTAssertTrue(stepper.captureStepController(forAvatar: 0) === controller)
            XCTAssertEqual(controller.params.swingDuration, 0.21)
            XCTAssertNil(controller.lastBalance)
            XCTAssertFalse(brace.currentPose.isActive)
            XCTAssertGreaterThan(peakArmAngle, 0.01)
            if cycle == 2 { XCTAssertTrue(hostEdited) }
            XCTAssertEqual(arm.rotation.vector, expectedArm.vector, "An unkeyed arm must return to its base pose")
        }
    }

    @MainActor func testCompositorReSolvesAgainstDisplacedRoot() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let model = try await avatar(device, index: 0).model
        let compositor = AnimationLayerCompositor()
        compositor.setup(model: model)
        let layer = IKLayer()
        let plant = FixedPlant()
        plant.target = try anklePositions(model).0 + SIMD3<Float>(0, 0.04, 0)
        layer.footTargetSource = plant
        compositor.addIKLayer(layer, for: model)
        for root in model.nodes where root.parent == nil { root.translation.x += 0.05 }
        for _ in 0..<3 {
            compositor.update(deltaTime: 1 / 60, context: AnimationContext())
            XCTAssertLessThan(try simd_distance(anklePositions(model).0, XCTUnwrap(plant.target)), 0.005)
        }
        XCTAssertNotNil(compositor.getCompositedBoneRotation(.leftUpperLeg))
    }

    @MainActor func testCrowdSolvesAfterScriptedPlacement() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let a = try await avatar(device, index: 0)
        let b = try await avatar(device, index: 1)
        let plant = FixedPlant()
        plant.target = try anklePositions(a.model).0 + SIMD3<Float>(0, 0.04, 0)
        let layer = IKLayer()
        layer.footTargetSource = plant
        let first = CrowdFrameStepper.Avatar(renderer: a.renderer, model: a.model, player: a.player,
                                              index: 0, footIK: layer)
        let driver = CrowdMotionDriver(startSep: 0.05, holdSep: 0.05, approachStart: 0,
                                       approachEnd: 0.1, holdEnd: 1, partEnd: 1)
        let stepper = CrowdFrameStepper(avatars: [first, b], driver: driver, group: nil, fps: 60)
        stepper.step(frameTime: 0)
        XCTAssertLessThan(try simd_distance(anklePositions(a.model).0, XCTUnwrap(plant.target)), 0.005)
    }
}
