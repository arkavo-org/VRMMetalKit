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
            }
        }
        model.nodeConstraints = [.init(targetNode: 5, constraint: .rotation(sourceNode: 1, weight: 1))]
        reject([.tailTip: .init("Tip")], .reserved("Tip"))
        reject([:], .empty)
        reject([.leftEar: .init("absent")], .missing("absent"))
        reject([.leftEar: .init("Head")], .reserved("Head"))
        reject([.tail: .init("Spring")], .reserved("Spring"))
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
