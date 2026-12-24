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

/// Every skinning pass shares `vrm_skin`, so the compute stream stands in for them all (#578).
final class SkinWeightNormalizationTests: XCTestCase {
    func testSmallWeightsDoNotMoveAVertexAtRest() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        let pipeline = try VRMPipelineCache.shared.getComputePipelineState(
            device: device, functionName: "skinned_deform_stream")
        let weights: [SIMD4<Float>] = [
            [1, 0, 0, 0], [0.999, 0.001, 0, 0], [0.997, 0.001, 0.001, 0.001],
            [0.5, 0.4992, 0.0008, 0], [0.0004, 0.0004, 0, 0], [0, 0, 0, 0],
        ]
        let position = SIMD3<Float>(0.3, 1.5, -0.2)
        var positions = [SIMD3<Float>](repeating: position, count: weights.count)
        var attributes = weights.map {
            VRMAttributeVertex(normal: [0, 0, 1], joints: [0, 1, 2, 3], weights: $0)
        }
        var joints = [float4x4](repeating: matrix_identity_float4x4, count: 4)
        let output = try XCTUnwrap(device.makeBuffer(length: weights.count * 24, options: .storageModeShared))

        for useDQS: UInt32 in [0, 1] {
            let buffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(buffer.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBytes(&positions, length: MemoryLayout<SIMD3<Float>>.stride * positions.count, index: 0)
            encoder.setBytes(&attributes, length: MemoryLayout<VRMAttributeVertex>.stride * attributes.count, index: 1)
            encoder.setBytes(&joints, length: MemoryLayout<float4x4>.stride * joints.count, index: 2)
            var count = UInt32(weights.count), dqs = useDQS, thighs: UInt32 = 0
            encoder.setBytes(&count, length: 4, index: 3)
            encoder.setBytes(&dqs, length: 4, index: 4)
            encoder.setBuffer(output, offset: 0, index: 5)
            encoder.setBytes(&thighs, length: 4, index: 6)
            encoder.setBuffer(output, offset: 0, index: 7)
            encoder.setBuffer(output, offset: 0, index: 8)
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 16, height: 1, depth: 1))
            encoder.endEncoding()
            buffer.commit()
            buffer.waitUntilCompleted()
            XCTAssertNil(buffer.error)
            let floats = output.contents().assumingMemoryBound(to: Float.self)
            for (i, weight) in weights.enumerated() {
                let actual = SIMD3(floats[i * 6], floats[i * 6 + 1], floats[i * 6 + 2])
                XCTAssertLessThan(simd_distance(actual, position), 1e-5, "weights \(weight), dqs \(useDQS)")
            }
        }
    }
}
