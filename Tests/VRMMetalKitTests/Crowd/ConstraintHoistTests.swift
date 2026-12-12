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

final class ConstraintHoistTests: XCTestCase {

    @MainActor private func loadModel(_ device: MTLDevice) async throws -> VRMModel {
        let path = getTestVRM10ModelPath(); try requireFixture(path, hint: testVRM10Filename)
        return try await VRMModel.load(from: URL(fileURLWithPath: path), device: device,
            options: VRMLoadingOptions(augmentSpringBoneColliders: false))
    }

    @MainActor func testOnlyCrowdSamplingDefersConstraints() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }

        let modelOn = try await loadModel(device)
        let humanoid = try XCTUnwrap(modelOn.humanoid)

        guard let sourceNodeIdx = humanoid.getBoneNode(.leftLowerArm),
              let targetNodeIdx = humanoid.getBoneNode(.leftHand),
              sourceNodeIdx < modelOn.nodes.count,
              targetNodeIdx < modelOn.nodes.count else {
            throw XCTSkip("Fixture does not have left lower arm and left hand bones")
        }

        let constraintAxis = SIMD3<Float>(0, 1, 0)
        let sourceAngle = Float.pi / 4
        let weight: Float = 0.5

        let constraint = VRMNodeConstraint(
            targetNode: targetNodeIdx,
            constraint: .roll(sourceNode: sourceNodeIdx, axis: constraintAxis, weight: weight)
        )
        modelOn.nodeConstraints = [constraint]

        let playerOn = AnimationPlayer()
        let emptyClip = AnimationClip(duration: 1.0)
        playerOn.load(emptyClip)

        let sourceRotation = simd_quatf(angle: sourceAngle, axis: constraintAxis)
        modelOn.nodes[sourceNodeIdx].rotation = sourceRotation
        modelOn.nodes[sourceNodeIdx].updateLocalMatrix()
        playerOn.update(deltaTime: 0, model: modelOn)
        let targetRotationOn = modelOn.nodes[targetNodeIdx].rotation

        let modelOff = try await loadModel(device)
        modelOff.nodeConstraints = [constraint]

        let playerOff = AnimationPlayer()
        playerOff.load(emptyClip)

        modelOff.nodes[sourceNodeIdx].rotation = sourceRotation
        modelOff.nodes[sourceNodeIdx].updateLocalMatrix()
        playerOff.update(deltaTime: 0, model: modelOff, deferConstraints: true)
        XCTAssertNotEqual(targetRotationOn.vector, modelOff.nodes[targetNodeIdx].rotation.vector)
        modelOff.withLock { playerOff.solveConstraintsLocked(on: modelOff) }
        XCTAssertEqual(targetRotationOn.vector, modelOff.nodes[targetNodeIdx].rotation.vector)
    }

    @MainActor func testStepperWiresConstrainAfterLimbSolve() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }

        @MainActor func crowdAvatar(index: Int) async throws -> CrowdFrameStepper.Avatar {
            let model = try await loadModel(device)
            var config = RendererConfig(); config.synchronousSpringBone = true
            let renderer = VRMRenderer(device: device, config: config)
            renderer.loadModel(model)
            for root in model.nodes where root.parent == nil {
                root.rotation = CrowdPlacement.facing(avatarIndex: index, avatarCount: 2)
            }
            model.updateNodeTransforms()
            return CrowdFrameStepper.Avatar(renderer: renderer, model: model, player: AnimationPlayer(), index: index)
        }

        let a = try await crowdAvatar(index: 0)
        let b = try await crowdAvatar(index: 1)
        let humanoid = try XCTUnwrap(a.model.humanoid)
        let sourceIdx = try XCTUnwrap(humanoid.getBoneNode(.leftLowerArm))
        let targetIdx = try XCTUnwrap(humanoid.getBoneNode(.leftHand))

        let axis = SIMD3<Float>(0, 1, 0)
        let constraint = VRMNodeConstraint(
            targetNode: targetIdx, constraint: .roll(sourceNode: sourceIdx, axis: axis, weight: 1.0))
        a.model.nodeConstraints = [constraint]

        let driver = CrowdMotionDriver(startSep: 0.05, holdSep: 0.05,
                                       approachStart: 0.0, approachEnd: 0.01, holdEnd: 1.0, partEnd: 1.0)
        let stepper = CrowdFrameStepper(avatars: [a, b], driver: driver, group: nil, fps: 60,
                                        stagger: StaggerShoveParams(), armCounterbalance: ArmCounterbalanceParams())
        let armLayer = try XCTUnwrap(stepper.armCounterbalanceLayer(forAvatar: 0), "brace wired for avatar 0")

        var beforeBraceSource = a.model.nodes[sourceIdx].rotation
        var engaged = false
        for f in 0..<180 {
            beforeBraceSource = a.model.nodes[sourceIdx].rotation
            stepper.step(frameTime: Float(f) / 180.0)
            if armLayer.currentPose.leftElbow > 1e-3 { engaged = true; break }
        }
        XCTAssertTrue(engaged,
                      "fixture precondition: halfSep 0.05 must engage the arm brace's elbow term within 180 frames, else the ordering probe never exercises S3's write")

        let afterBraceSource = a.model.nodes[sourceIdx].rotation
        let actualTarget = a.model.nodes[targetIdx].rotation
        XCTAssertNotEqual(beforeBraceSource.vector, afterBraceSource.vector,
                          "the elbow term must change the source bone this frame, else both poses are indistinguishable")

        // Solve the identical constraint against each candidate source value with
        // a fresh, isolated solver — mutating and immediately restoring the live
        // nodes so this probe has no lasting effect on the model.
        func solvedTarget(usingSource source: simd_quatf) -> simd_quatf {
            let savedSource = a.model.nodes[sourceIdx].rotation
            let savedTarget = a.model.nodes[targetIdx].rotation
            a.model.nodes[sourceIdx].rotation = source
            ConstraintSolver().solve(constraints: [constraint], nodes: a.model.nodes)
            let result = a.model.nodes[targetIdx].rotation
            a.model.nodes[sourceIdx].rotation = savedSource
            a.model.nodes[targetIdx].rotation = savedTarget
            return result
        }

        let expectedAfterBrace = solvedTarget(usingSource: afterBraceSource)
        let expectedBeforeBrace = solvedTarget(usingSource: beforeBraceSource)

        XCTAssertEqual(actualTarget.vector.x, expectedAfterBrace.vector.x, accuracy: 1e-6)
        XCTAssertEqual(actualTarget.vector.y, expectedAfterBrace.vector.y, accuracy: 1e-6)
        XCTAssertEqual(actualTarget.vector.z, expectedAfterBrace.vector.z, accuracy: 1e-6)
        XCTAssertEqual(actualTarget.vector.w, expectedAfterBrace.vector.w, accuracy: 1e-6)
        XCTAssertNotEqual(actualTarget.vector, expectedBeforeBrace.vector,
                          "The hand must track the elbow after the brace")
    }
}
