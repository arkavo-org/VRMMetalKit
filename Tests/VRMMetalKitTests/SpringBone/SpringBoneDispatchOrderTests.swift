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

/// Independent chains in the same level must produce identical results
/// whether encoded as one dispatch or as separate serialized dispatches.
final class SpringBoneDispatchOrderTests: XCTestCase {

    private var device: MTLDevice!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    func testSubstepIsIndependentOfIntraDispatchBoneOrder() throws {
        let parallel = try simulate(serialized: false)
        let serialized = try simulate(serialized: true)

        XCTAssertEqual(parallel.curr.count, serialized.curr.count)
        for bone in parallel.curr.indices {
            XCTAssertEqual(parallel.curr[bone], serialized.curr[bone],
                           "bonePosCurr[\(bone)] depends on the order the GPU runs the dispatch's threads")
            XCTAssertEqual(parallel.prev[bone], serialized.prev[bone],
                           "bonePosPrev[\(bone)] depends on the order the GPU runs the dispatch's threads")
        }
    }

    // MARK: - Helpers

    private func simulate(serialized: Bool) throws -> (curr: [SIMD3<Float>], prev: [SIMD3<Float>]) {
        let chainLength = 8
        let chainCount = 35
        let boneCount = chainLength * chainCount
        let model = try SpringBoneTestFixtures.makeVerticalChain(device: device, boneCount: chainLength)
        var springBone = VRMSpringBone()
        for index in 0..<chainCount {
            let start = index * chainLength
            if index > 0 {
                for joint in 0..<chainLength {
                    let gltf = try SpringBoneTestFixtures.makeGLTFNode(
                        name: "chain_\(index)_joint_\(joint)",
                        translation: joint == 0 ? [Float(index), 1, 0] : [0, -0.1, 0])
                    let node = VRMNode(index: start + joint, gltfNode: gltf)
                    if joint > 0 {
                        node.parent = model.nodes.last
                        model.nodes.last?.children.append(node)
                    }
                    model.nodes.append(node)
                }
                model.nodes[start].updateWorldTransform()
            }
            var spring = VRMSpring(name: "OrderChain_\(index)")
            spring.joints = (start..<(start + chainLength)).map { SpringBoneTestFixtures.defaultJoint(node: $0) }
            springBone.springs.append(spring)
        }
        model.springBone = springBone

        let buffers = SpringBoneBuffers(device: device)
        buffers.allocateBuffers(numBones: boneCount, numSpheres: 0, numCapsules: 0, numPlanes: 0)
        model.springBoneBuffers = buffers
        model.springBoneGlobalParams = SpringBoneTestFixtures.defaultGlobalParams(numBones: boneCount)

        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: model)
        system.testSerializeBoneDispatches = serialized

        for bone in 1..<boneCount where bone % chainLength != 0 {
            let rest = SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: bone)
            let swing = SIMD3<Float>(0.03 * Float(bone % chainLength), 0.01, -0.02 * Float(bone % chainLength))
            try SpringBoneTestFixtures.seedBonePosition(system: system, buffers: buffers, boneIndex: bone,
                                                   curr: rest + swing,
                                                   prev: rest + swing * 0.5)
        }

        system.update(model: model, deltaTime: 1.0 / 30.0, commandBuffer: nil)
        system.waitForPendingFrame()

        XCTAssertEqual(system.lastExecutedSubstepCount, 2)
        XCTAssertEqual(system.referenceState.chainMeta.count, chainCount)
        let prevBuffer = try XCTUnwrap(buffers.bonePosPrev)
        let prevPointer = prevBuffer.contents().bindMemory(to: SIMD3<Float>.self, capacity: boneCount)
        return (SpringBoneTestFixtures.readBonePositions(model: model),
                Array(UnsafeBufferPointer(start: prevPointer, count: boneCount)))
    }
}
