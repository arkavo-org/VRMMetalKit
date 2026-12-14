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

final class SpringBoneForeignCapacityTests: XCTestCase {
    @MainActor func testEmptyForeignSnapshotIsBitIdentical() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }

        func run(injectEmpty: Bool) async throws -> [[VRMSpringBoneChainSolverSnapshot]] {
            let (model, system) = try await loadContactTestSystem(device)
            var frames: [[VRMSpringBoneChainSolverSnapshot]] = []
            for _ in 0..<30 {
                if injectEmpty { system.setForeignColliders(ForeignColliderSnapshot()) }
                system.update(model: model, deltaTime: 1.0 / 60.0)
                system.waitForPendingFrame()
                frames.append(system.latestSolverSnapshot())
            }
            return frames
        }

        let baseline = try await run(injectEmpty: false)
        let empty = try await run(injectEmpty: true)
        XCTAssertEqual(baseline.count, 30)
        XCTAssertEqual(empty.count, baseline.count)
        for (frame, pair) in zip(baseline, empty).enumerated() {
            XCTAssertFalse(pair.0.isEmpty)
            XCTAssertEqual(pair.0, pair.1, "Empty foreign snapshot changed frame \(frame)")
        }
    }

    @MainActor func testCapacityCoversGeneratedCrowdAndPropContacts() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let (_, system) = try await loadContactTestSystem(device)

        typealias Physics = VRMConstants.Physics
        let state = system.referenceState
        let perPeer = Physics.foreignSphereSlotsPerPartner + Physics.foreignCapsuleSlotsPerPartner
        let props = Physics.externalColliderSphereSlots + Physics.externalColliderCapsuleSlots
        let required = state.syntheticColliders.count + Physics.maxContactPartners * perPeer + props
        XCTAssertGreaterThanOrEqual(
            state.syntheticCollidersStride, required * MemoryLayout<ReferenceSyntheticColliderGPU>.stride)
        let buffer = try XCTUnwrap(state.syntheticCollidersBuffer)
        XCTAssertGreaterThanOrEqual(
            buffer.length, state.syntheticCollidersStride * 6 * SpringBoneBuffers.maxBufferedFrames)
    }
}
