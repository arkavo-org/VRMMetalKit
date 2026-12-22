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

import simd
import XCTest
@testable import VRMMetalKit

/// Translation, rotation and scale writes are deferred: matrices keep their old
/// values until an update call, so a batch of writes costs one rebuild (#212).
final class VRMNodeTransformContractTests: XCTestCase {
    private let turn = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(0, 0, 1))

    func testEveryComponentWriteDefersLocalMatrix() {
        let writes: [(String, (VRMNode) -> Void)] = [
            ("translation", { $0.translation = [1, 2, 3] }),
            ("rotation", { $0.rotation = self.turn }),
            ("scale", { $0.scale = [2, 2, 2] }),
        ]
        for (name, write) in writes {
            let node = VRMNode(index: 0)
            let before = node.localMatrix
            write(node)
            XCTAssertEqual(node.localMatrix, before, "\(name) must not rebuild localMatrix on write")
            node.updateLocalMatrix()
            XCTAssertNotEqual(node.localMatrix, before, "updateLocalMatrix() must apply \(name)")
        }
    }

    func testBatchedWritesRebuildOnceAndReachChildren() {
        let parent = VRMNode(index: 0)
        let child = VRMNode(index: 1, translation: [1, 0, 0])
        child.parent = parent
        parent.children = [child]
        parent.updateWorldTransform()
        let rebuilds = parent.localMatrixRebuildCount

        parent.translation = [0, 5, 0]
        parent.rotation = turn
        parent.scale = [2, 2, 2]
        XCTAssertEqual(child.worldPosition, [1, 0, 0], "World transforms wait for updateWorldTransform()")

        parent.updateWorldTransform()
        XCTAssertEqual(parent.localMatrixRebuildCount, rebuilds + 1)
        XCTAssertLessThan(simd_distance(child.worldPosition, [0, 7, 0]), 1e-5)
    }
}
