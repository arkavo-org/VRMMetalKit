//
// Copyright 2026 Arkavo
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

final class CrowdReactionTests: XCTestCase {
    typealias Controller = CrowdReactionController

    private func model() -> VRMModel {
        let humanoid = VRMHumanoid()
        let bones: [VRMHumanoidBone] = [.hips, .leftUpperArm, .rightUpperArm, .leftLowerArm, .leftFoot]
        let model = VRMModel(specVersion: .v1_0, meta: VRMMeta(licenseUrl: ""), humanoid: humanoid)
        model.nodes = bones.enumerated().map { index, bone in
            humanoid.humanBones[bone] = .init(node: index)
            return VRMNode(index: index)
        }
        model.updateNodeTransforms()
        return model
    }

    private func hit(_ other: Int = 1, depth: Float = 0.02, speed: Float = 0.1) -> Controller.Contact {
        .init(a: other, b: 0, point: SIMD3(1, 2, 3), normalForA: SIMD3(2, 0, 0),
              depth: depth, closingSpeed: speed)
    }

    func testDiscardStaleContactsAndPreserveSubmissionOnSeek() {
        let c = Controller(), models = [0: model(), 1: model()]
        var phases: [Controller.Phase] = []
        c.onContact = { if $0.avatarID == 0 { phases.append($0.phase) } }
        c.submit(contacts: [hit()], tick: 9)
        XCTAssertTrue(c.beginTick(10))
        c.advance(models: models, dt: 0.1)
        XCTAssertTrue(phases.isEmpty)
        c.submit(contacts: [hit()], tick: 9)
        XCTAssertFalse(c.beginTick(10))
        XCTAssertNil(c.submittedTick)

        c.submit(contacts: [hit()], tick: 0)
        XCTAssertTrue(c.beginTick())
        c.advance(models: models, dt: 0.1)
        XCTAssertEqual(c.time, 0.1)
        XCTAssertEqual(phases, [.began])
        c.submit(contacts: [], tick: 0)
        XCTAssertFalse(c.beginTick())
        XCTAssertTrue(c.beginTick())
        c.advance(models: models, dt: 0.1)
        XCTAssertEqual(phases, [.began, .ended])
    }

    func testMirroredHysteresisAndReentryAtFourRates() {
        for rate: Float in [30, 60, 90, 120] {
            let c = Controller()
            let models = [0: model(), 1: model()]
            var events: [Controller.Event] = []
            var starts = 0
            c.onContact = { events.append($0) }
            c.reactionFor = { _ in starts += 1; return .procedural }
            for (tick, depth) in [Float(0.001), 0.02, 0, -0.004, -0.005, 0.001, 0.02].enumerated() {
                c.submit(contacts: [hit(depth: depth)], tick: UInt64(tick))
                c.advance(models: models, dt: 1 / rate)
            }
            c.reset()
            XCTAssertEqual(starts, 4)
            XCTAssertEqual(events.filter { $0.avatarID == 0 }.map(\.phase),
                           [.began, .changed, .changed, .ended, .began, .ended])
            XCTAssertEqual(events.first?.side, .left)
            XCTAssertEqual(events.dropFirst().first?.side, .right)
            XCTAssertEqual(events.first?.normal, SIMD3(-1, 0, 0))
            XCTAssertEqual(events.first?.point, SIMD3(1, 2, 3))
            XCTAssertEqual(events.last?.contactID, .init(1, 0))
            XCTAssertEqual(events.first?.time, 1 / rate)
        }
    }

    func testSqueezePromotesAtElapsedTimeAndNeverReplaysInterruptedClips() {
        let c = Controller()
        let models = [0: model(), 1: model(), 2: model()]
        var samples: [(Int, Float)] = []
        c.reactionFor = { event in
            guard event.avatarID == 0 else { return .procedural }
            var clip = AnimationClip(duration: 1)
            clip.addEulerTrack(bone: .leftUpperArm, axis: .x) { time in
                samples.append((event.contactID.second, time))
                return 0.3
            }
            return .clip(clip, blendIn: 0, blendOut: 0)
        }
        let a = hit(1), b = hit(2), hard = hit(2, speed: 1)
        let frames = [[b, a], [hard, a], [b], [b, a], [a], [a, hard], [a], [], [a]]
        for (tick, contacts) in frames.enumerated() {
            c.restore()
            c.submit(contacts: contacts, tick: UInt64(tick))
            c.advance(models: models, dt: 0.1)
            c.compose(id: 0, model: models[0]!, dt: 0.1)
        }
        XCTAssertEqual(samples.map { $0.0 }, [1, 1, 2, 2, 1, 2, 1])
        XCTAssertEqual(samples[2].1, 0.2, accuracy: 0.0001)
        XCTAssertEqual(samples[4].1, 0.1, accuracy: 0.0001)
        XCTAssertEqual(samples.last?.1, 0)
    }

    func testShortClipDoesNotRestartOrSampleForbiddenTracks() {
        let c = Controller(), a = model(), b = model()
        var clip = AnimationClip(duration: 0.25)
        var evaluations = 0
        clip.addEulerTrack(bone: .leftUpperArm, axis: .z) { _ in evaluations += 1; return 0.7 }
        for bone: VRMHumanoidBone in [.leftFoot, .hips, .rightUpperArm] {
            clip.addEulerTrack(bone: bone, axis: .z) { _ in XCTFail("Outside mask"); return 0.5 }
        }
        c.reactionFor = { _ in .clip(clip, mask: .init([.leftUpperArm, .hips, .leftFoot]), blendIn: 0, blendOut: 0) }
        for tick in 0..<10 {
            c.restore()
            c.submit(contacts: [hit()], tick: UInt64(tick))
            c.advance(models: [0: a, 1: b], dt: 0.1)
            c.compose(id: 0, model: a, dt: 0.1)
            XCTAssertEqual(a.nodes[1].rotation.angle, tick < 3 ? 0.7 : 0, accuracy: 0.001)
        }
        XCTAssertEqual(evaluations, 3)
    }

    func testMaskedLayerPreservesExternalEditsAndRejectsNonFiniteAndNonArmOutput() {
        let c = Controller(), a = model(), b = model()
        let layer = TestLayer()
        c.reactionFor = { _ in .layer(layer, blendIn: 0, blendOut: 0) }
        for tick in 0..<5 {
            c.restore()
            c.submit(contacts: [hit()], tick: UInt64(tick))
            c.advance(models: [0: a, 1: b], dt: 0.1)
            c.compose(id: 0, model: a, dt: 0.1)
            XCTAssertEqual(a.nodes[1].rotation.angle, 0.6, accuracy: 0.001)
            for (i, node) in a.nodes.enumerated() {
                if i != 1 { XCTAssertEqual(node.rotation.angle, 0) }
                XCTAssertEqual(node.translation, .zero)
                XCTAssertEqual(node.scale, SIMD3(repeating: 1))
            }
        }
        let edit = simd_quatf(angle: 0.3, axis: SIMD3<Float>(1, 0, 0))
        a.nodes[1].rotation = edit
        c.reset()
        XCTAssertEqual(a.nodes[1].rotation.vector, edit.vector)
    }

    func testExitFadeAndRemovalRestoreFreshBase() {
        let c = Controller(), a = model(), b = model()
        var clip = AnimationClip(duration: 2)
        clip.addEulerTrack(bone: .leftUpperArm, axis: .z) { _ in 1 }
        c.reactionFor = { _ in .clip(clip, blendIn: 0.2, blendOut: 0.2) }
        var ends = 0
        c.onContact = { if $0.phase == .ended { ends += 1 } }
        for (tick, angle) in [Float(0.5), 1, 0.5, 0].enumerated() {
            c.restore()
            c.submit(contacts: [hit()], tick: UInt64(tick))
            c.advance(models: tick < 2 ? [0: a, 1: b] : [0: a], dt: 0.1)
            c.compose(id: 0, model: a, dt: 0.1)
            XCTAssertEqual(a.nodes[1].rotation.angle, angle, accuracy: 0.001)
        }
        XCTAssertEqual(ends, 2)
    }

    func testStrongerSuppressedContactReleasesActiveBraceSmoothly() {
        for rate: Float in [30, 60, 90, 120] {
            let c = Controller(), a = model()
            let models = [0: a, 1: model(), 2: model()]
            c.reactionFor = { $0.contactID.second == 2 ? .suppressGesture : .procedural }
            let brace = hit(1, speed: 1)
            let suppress = hit(2, speed: 2)
            func step(_ tick: Int, _ contacts: [Controller.Contact]) -> Float {
                c.restore()
                c.submit(contacts: contacts, tick: UInt64(tick))
                c.advance(models: models, dt: 1 / rate)
                c.compose(id: 0, model: a, dt: 1 / rate, useImpactBrace: true)
                return a.nodes[1].rotation.angle
            }
            var angle: Float = 0
            for tick in 0..<10 { angle = step(tick, [brace]) }
            XCTAssertGreaterThan(angle, 0.1)
            let first = step(10, [brace, suppress])
            XCTAssertGreaterThan(first, 0)
            XCTAssertLessThan(first, angle)
            angle = first
            for tick in 11...40 {
                let next = step(tick, [brace, suppress])
                XCTAssertLessThanOrEqual(next, angle + 0.0001)
                angle = next
            }
            XCTAssertEqual(angle, 0, accuracy: 0.0001)
        }
    }

    func testSuppressionFadesBraceOnBonesOutsideClipAndLayerTracks() {
        var clip = AnimationClip(duration: 2)
        clip.addEulerTrack(bone: .leftUpperArm, axis: .z) { _ in 0.6 }
        let reactions: [Controller.Reaction] = [
            .clip(clip, blendIn: 0, blendOut: 0.2),
            .layer(TestLayer(), mask: .init([.leftUpperArm]), blendIn: 0, blendOut: 0.2)
        ]
        for reaction in reactions {
            let c = Controller(), a = model()
            let models = [0: a, 1: model(), 2: model()]
            c.reactionFor = { $0.contactID.second == 2 ? .suppressGesture : reaction }
            var angles: [Float] = []
            for tick in 0...2 {
                c.restore()
                var contacts = [hit(1, speed: 1)]
                if tick > 0 { contacts.append(hit(2, speed: 2)) }
                c.submit(contacts: contacts, tick: UInt64(tick))
                c.advance(models: models, dt: 0.1)
                c.compose(id: 0, model: a, dt: 0.1, useImpactBrace: true)
                let current = a.nodes[1...3].map { $0.rotation.angle }
                if tick == 0 {
                    angles = current
                    XCTAssertTrue(angles.allSatisfy { $0 > 0.05 })
                } else {
                    for (start, angle) in zip(angles, current) {
                        XCTAssertEqual(angle, tick == 1 ? start / 2 : 0, accuracy: 0.001)
                    }
                }
            }
        }
    }

    func testSuppressionReleaseBlendsLiveBalanceBraceOverMovingBase() throws {
        for promote in [false, true] {
            let c = Controller(), a = model()
            let models = [0: a, 1: model(), 2: model()]
            let brace = ArmCounterbalanceLayer()
            brace.initialize(with: a)
            brace.intensity = 1
            c.reactionFor = { $0.contactID.second == 1 ? .suppressGesture : .procedural }
            let arm = a.nodes[3]
            for tick in 0...2 {
                c.restore()
                let base = simd_quatf(angle: Float(tick) * 0.3, axis: SIMD3<Float>(1, 0, 0))
                arm.rotation = base
                brace.update(deltaTime: 0.08, context: AnimationContext())
                let delta = try XCTUnwrap(brace.evaluate().bones[.leftLowerArm]?.rotation)
                XCTAssertGreaterThan(delta.angle, 0.1)
                let contacts = tick == 0 ? [hit(1)] : (promote ? [hit(2)] : [])
                c.submit(contacts: contacts, tick: UInt64(tick))
                c.advance(models: models, dt: 0.08)
                c.compose(id: 0, model: a, dt: 0.08, brace: brace)
                let expected = base * simd_slerp(simd_quatf(real: 1, imag: .zero), delta, Float(tick) / 2)
                XCTAssertLessThan(simd_angle(expected.inverse * arm.rotation), 0.001)
            }
        }
    }

    func testEmptyClipFallsBackToBraceWhileSuppressionLeavesArmsAlone() {
        let c = Controller(), a = model(), b = model()
        c.reactionFor = { $0.avatarID == 0 ? .clip(AnimationClip(duration: 0)) : .suppressGesture }
        c.submit(contacts: [hit(speed: 1)], tick: 0)
        c.advance(models: [0: a, 1: b], dt: 0.1)
        c.compose(id: 0, model: a, dt: 0.1, useImpactBrace: true)
        c.compose(id: 1, model: b, dt: 0.1, useImpactBrace: true)
        XCTAssertGreaterThan(a.nodes[1].rotation.angle, 0)
        XCTAssertEqual(b.nodes[1].rotation.angle, 0)
    }
}

private final class TestLayer: AnimationLayer {
    let identifier = "test"
    let priority = 1
    var isEnabled = true
    let affectedBones: Set<VRMHumanoidBone> = [.leftUpperArm, .rightUpperArm, .leftFoot, .hips]

    func update(deltaTime: Float, context: AnimationContext) {}

    func evaluate(into output: inout LayerOutput) {
        let q = simd_quatf(angle: 0.6, axis: SIMD3<Float>(0, 1, 0))
        for bone in affectedBones {
            output.bones[bone] = .init(rotation: simd_quatf(vector: q.vector * 2), translation: .one, scale: .zero)
        }
        output.bones[.rightUpperArm] = .init(rotation: simd_quatf(vector: .init(repeating: .nan)))
        output.bones[.leftLowerArm] = .init(rotation: simd_quatf(vector: .zero))
        output.morphWeights["blink"] = 1
    }
}
