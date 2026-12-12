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
import simd
@testable import VRMMetalKit

final class VRMAppendageControllerTests: XCTestCase {
    typealias Controller = VRMAppendageController

    private func rig() -> VRMModel {
        let humanoid = VRMHumanoid()
        humanoid.humanBones[.head] = .init(node: 0)
        let model = VRMModel(specVersion: .v1_0, meta: VRMMeta(licenseUrl: ""), humanoid: humanoid)
        model.nodes = ["Head", "L", "R", "Base", "Spring", "Tip"].enumerated().map {
            VRMNode(index: $0.offset, name: $0.element)
        }
        var spring = VRMSpring()
        spring.joints = [.init(node: 4)]
        var physics = VRMSpringBone()
        physics.springs = [spring]
        model.springBone = physics
        return model
    }

    func testRejectsMissingDuplicatedAndRuntimeOwnedNodes() {
        let model = rig()
        func reject(_ controls: [Controller.Part: Controller.Control], _ expected: Controller.BindingError) {
            XCTAssertThrowsError(try Controller(model: model, controls: controls)) {
                XCTAssertEqual($0 as? Controller.BindingError, expected)
                let message = $0.localizedDescription
                XCTAssertTrue(message.contains("Where: VRMAppendageController.init(model:controls:seed:)"))
                XCTAssertTrue(message.contains("Suggestion: "))
                XCTAssertTrue(message.contains("Spec: https://github.com/vrm-c/vrm-specification/"))
                if case .reserved(let name, let index, let owner) = expected {
                    XCTAssertTrue(message.contains("'\(name)' (index \(index))"))
                    XCTAssertTrue(message.contains("/\(owner.rawValue)-1.0/README.md"))
                    XCTAssertTrue(message.components(separatedBy: "\n")[0].contains(owner.rawValue))
                }
            }
        }
        model.nodeConstraints = [.init(targetNode: 5, constraint: .rotation(sourceNode: 1, weight: 1))]
        reject([.tailTip: .init("Tip")], .reserved("Tip", node: 5, owner: .constraint))
        reject([:], .empty)
        reject([.tailLift: .init("Base")], .incompleteTail)
        reject([.leftEar: .init("absent")], .missing("absent"))
        reject([.leftEar: .init("Head")], .reserved("Head", node: 0, owner: .humanoid))
        reject([.tail: .init("Spring")], .reserved("Spring", node: 4, owner: .springBone))
        reject([.tail: .init("Base", limitDegrees: .nan)], .invalidControl("Base"))
        reject([.leftEar: .init("R"), .rightEar: .init("R")], .ambiguous("R"))
        model.nodes.append(VRMNode(index: 6, name: "R"))
        reject([.rightEar: .init("R")], .ambiguous("R"))
    }

    func testBindRotationLimitResetAndNoAccumulation() throws {
        let model = rig()
        let node = model.nodes[3]
        let rest = simd_quatf(angle: 1.2, axis: [1, 0, 0])
        node.initialRotation = rest
        let controller = try Controller(model: model, controls: [.tail: .init("Base", limitDegrees: 9)])
        for _ in 0..<600 { controller.update(state: .sad, deltaTime: 1.0 / 60) }
        XCTAssertEqual((rest.inverse * node.rotation).angle, 9 * .pi / 180, accuracy: 0.0001)
        let prior = node.rotation.vector
        controller.update(state: .happy, deltaTime: 0)
        XCTAssertEqual(simd_distance(prior, node.rotation.vector), 0, accuracy: 0.00001)
        controller.update(state: .happy, deltaTime: .nan)
        controller.update(state: .idle, deltaTime: 0.5, intensity: .infinity)
        XCTAssertEqual(simd_distance(prior, node.rotation.vector), 0, accuracy: 0.00001)
        controller.reset()
        XCTAssertEqual(rest.vector, node.rotation.vector)
    }

    func testIndependentEarsAndListeningDirection() throws {
        let model = rig()
        let controller = try Controller(model: model, controls: [
            .leftEar: .init("L"), .rightEar: .init("R"), .tail: .init("Base"), .tailTip: .init("Tip")
        ])
        controller.update(state: .idle, deltaTime: 0.54)
        XCTAssertGreaterThan(model.nodes[1].rotation.angle, 0.1)
        XCTAssertEqual(model.nodes[2].rotation.angle, 0)
        XCTAssertGreaterThan(model.nodes[3].rotation.angle, 0.01)
        controller.update(state: .listening, deltaTime: 0.4, speakerDirection: 1)
        XCTAssertGreaterThan(model.nodes[1].rotation.imag.y, 0)
        XCTAssertEqual(model.nodes[3].rotation.angle, 0)
        XCTAssertEqual(model.nodes[5].rotation.angle, 0)
        controller.update(state: .listening, deltaTime: 1.0 / 60, speakerDirection: -1)
        XCTAssertGreaterThan(model.nodes[1].rotation.imag.y, 0)
        controller.update(state: .listening, deltaTime: 0.4, speakerDirection: -1)
        XCTAssertLessThan(model.nodes[1].rotation.imag.y, 0)
        controller.update(state: .thinking, deltaTime: 0.35)
        XCTAssertGreaterThan(model.nodes[5].rotation.angle, model.nodes[3].rotation.angle)
    }

    func testBasisAndMutedControl() throws {
        let model = rig()
        let basis = simd_quatf(angle: .pi / 2, axis: [0, 1, 0])
        let controller = try Controller(model: model, controls: [.tailTip: .init("Tip", basis: basis)])
        controller.update(state: .curious, deltaTime: 0.5, intensity: 2)
        let q = model.nodes[5].rotation
        XCTAssertEqual(q.axis.x, 1, accuracy: 0.001)
        XCTAssertEqual(q.angle, 28 * .pi / 180, accuracy: 0.001)
        controller.update(state: .curious, deltaTime: 0.5, intensity: -1)
        XCTAssertEqual(model.nodes[5].rotation.angle, 0)
    }

    func testFrameRatesAndSpringIsolation() throws {
        func simulate(fps: Int) throws -> [SIMD4<Float>] {
            let model = rig()
            let controller = try Controller(model: model, controls: [
                .leftEar: .init("L"), .rightEar: .init("R"), .tail: .init("Base"), .tailTip: .init("Tip")
            ])
            let springPose = simd_quatf(angle: 0.7, axis: [0, 1, 0])
            model.nodes[4].rotation = springPose
            var samples = [SIMD4<Float>]()
            for state in Controller.State.allCases {
                for _ in 0..<fps { controller.update(state: state, deltaTime: 1 / Double(fps)) }
                XCTAssertEqual(model.nodes[4].rotation.vector, springPose.vector)
                XCTAssertEqual(model.nodes[0].rotation.angle, 0)
                samples += model.nodes.map { $0.rotation.vector }
            }
            return samples
        }
        for (a, b) in zip(try simulate(fps: 30), try simulate(fps: 120)) {
            XCTAssertEqual(simd_distance(a, b), 0, accuracy: 0.00001)
        }
    }
}

extension VRMAppendageControllerTests {
    private func tail(seed: UInt64) throws -> (VRMModel, Controller) {
        let model = rig()
        model.nodes += [VRMNode(index: 6, name: "Lift"), VRMNode(index: 7, name: "Roll"),
                        VRMNode(index: 8, name: "Bend")]
        let indices = [3, 6, 7, 8, 5, 4]
        for (parent, child) in zip(indices, indices.dropFirst()) {
            model.nodes[parent].children = [model.nodes[child]]
            model.nodes[child].parent = model.nodes[parent]
        }
        let controller = try Controller(model: model, controls: [
            .tail: .init("Base"), .tailLift: .init("Lift"), .tailRoll: .init("Roll"),
            .tailBend: .init("Bend"), .tailTip: .init("Tip")
        ], seed: seed)
        return (model, controller)
    }

    func testUpperChainDelayAndCrestHold() throws {
        let (model, controller) = try tail(seed: 725)
        XCTAssertThrowsError(try Controller(model: model, controls: [.tailLift: .init("Lift")])) {
            XCTAssertEqual($0 as? Controller.BindingError, .incompleteTail)
        }
        controller.update(state: .idle, deltaTime: 0.22)
        XCTAssertGreaterThan(model.nodes[3].rotation.imag.z, 0)
        XCTAssertEqual(model.nodes[5].rotation.angle, 0)
        for _ in 0..<3 { controller.update(state: .idle, deltaTime: 0.96) }
        let crest = model.nodes.map { $0.rotation.vector }
        controller.update(state: .idle, deltaTime: 0.4)
        XCTAssertEqual(crest, model.nodes.map { $0.rotation.vector })
        controller.update(state: .idle, deltaTime: 0.25)
        XCTAssertNotEqual(crest[5], model.nodes[5].rotation.vector)
        XCTAssertEqual(crest[3], model.nodes[3].rotation.vector)
        XCTAssertEqual(crest[4], model.nodes[4].rotation.vector)
    }

    func testVariationIsReproducibleAcrossRatesAndReset() throws {
        for state in [Controller.State.idle, .cute, .flirtatious] {
            let (a, first) = try tail(seed: 1)
            let (b, second) = try tail(seed: 1)
            let (c, another) = try tail(seed: 9)
            var diverged = false
            var initial = [SIMD4<Float>]()
            for i in 0..<480 {
                first.update(state: state, deltaTime: 1.0 / 30)
                another.update(state: state, deltaTime: 1.0 / 30)
                for _ in 0..<4 { second.update(state: state, deltaTime: 1.0 / 120) }
                if i == 29 { initial = a.nodes.map { $0.rotation.vector } }
                for index in [3, 5, 6, 7, 8] {
                    let q = a.nodes[index].rotation
                    XCTAssertLessThanOrEqual(q.angle, 40 * .pi / 180 + 0.0001)
                    XCTAssertLessThan(simd_distance(q.vector, b.nodes[index].rotation.vector), 0.0001)
                    if simd_distance(q.vector, c.nodes[index].rotation.vector) > 0.02 { diverged = true }
                }
            }
            XCTAssertTrue(diverged)
            first.reset()
            first.update(state: state, deltaTime: 1)
            XCTAssertEqual(initial, a.nodes.map { $0.rotation.vector })
        }
    }
}

extension VRMAppendageControllerTests {
    func testWavePreservesHookAndRollsThroughTheTurn() {
        let chain = VRMTailGesture.Segment.chain
        XCTAssertEqual(chain.reduce(Float.zero) { $0 + $1.wave }, 0, accuracy: 1e-6)
        var gesture = VRMTailGesture(seed: 725)
        gesture.advance(.idle, by: 1)
        gesture.advance(.idle, by: 0.6)
        let pose = chain.map { gesture.sample(.idle, segment: $0) }
        // A rising shaft and downward tip need opposite axes for the same depth motion.
        XCTAssertGreaterThan(pose[0].x, 0)
        XCTAssertGreaterThan(pose[2].y, 1)
        XCTAssertLessThan(pose[4].x, -1)
        XCTAssertGreaterThan(pose[1].z, 0)
        XCTAssertLessThan(pose[4].z, 0)
    }

    func testSeededCycleSeamsReturnSmoothlyToRest() {
        for state in [Controller.State.idle, .flirtatious, .cute] {
            var gesture = VRMTailGesture(seed: 3)
            let chain = VRMTailGesture.Segment.chain
            var previous = chain.map { gesture.sample(state, segment: $0) }
            for _ in 0..<7200 {
                gesture.advance(state, by: 1.0 / 240)
                let current = chain.map { gesture.sample(state, segment: $0) }
                for (a, b) in zip(previous, current) {
                    // This also bounds the fastest cute tip flick at 240 Hz.
                    XCTAssertLessThan(simd_distance(a, b), 3.0)
                }
                previous = current
            }
        }
    }
}
