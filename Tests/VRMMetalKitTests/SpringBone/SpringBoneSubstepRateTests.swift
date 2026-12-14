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

/// Check the tick duration and count actually uploaded for every active quality.
final class SpringBoneSubstepRateTests: XCTestCase {

    var device: MTLDevice!
    var commandQueue: MTLCommandQueue!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not create Metal command queue")
        }
        self.device = device
        self.commandQueue = queue
    }

    func testUploadedStepDurationAcrossLiveQualityChanges() throws {
        for mode: VRMSpringBoneIntegrationMode in [.vrm1Fixed60, .vrm1Reference] {
            let model = try buildSpringChainModel(boneCount: 3)
            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = mode
            try system.populateSpringBoneData(model: model)
            let expectedSteps = mode == .vrm1Fixed60 ? 3 : 1
            let expectedDuration: Float = mode == .vrm1Fixed60 ? 1.0 / 60 : 0.05
            for quality: VRMConstants.SpringBoneQuality in [.ultra, .high, .medium, .low, .extreme] {
                system.quality = quality
                let cb = try SpringBoneTestFixtures.runFrame(
                    system: system, model: model, commandQueue: commandQueue, deltaTime: 0.05)
                XCTAssertNil(cb.error)
                XCTAssertEqual(system.lastExecutedSubstepCount, expectedSteps)
                let state = system.referenceState
                let buffer = try XCTUnwrap(state.stepParamsBuffer)
                for i in 0..<expectedSteps {
                    let params = buffer.contents().advanced(by: i * state.stepParamsStride)
                        .load(as: ReferenceStepParamsGPU.self)
                    XCTAssertEqual(params.deltaTime, expectedDuration, accuracy: 1e-6,
                                   "Unexpected step at quality \(quality), tick \(i)")
                }
            }
            system.quality = .off
            let cb = try SpringBoneTestFixtures.runFrame(
                system: system, model: model, commandQueue: commandQueue, deltaTime: 0.05)
            XCTAssertNil(cb.error)
            XCTAssertEqual(system.lastExecutedSubstepCount, 0)
        }
    }

    private func buildSpringChainModel(boneCount: Int) throws -> VRMModel {
        let model = try SpringBoneTestFixtures.makeVerticalChain(device: device, boneCount: boneCount)
        var spring = VRMSpring(name: "TestSpring")
        spring.joints = (0..<boneCount).map { SpringBoneTestFixtures.defaultJoint(node: $0) }
        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        model.springBone = springBone
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        return model
    }
}
