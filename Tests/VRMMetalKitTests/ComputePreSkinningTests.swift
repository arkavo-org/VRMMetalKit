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

/// Compute pre-skinning is opt-in: on A18 Pro it cost ~1.6 ms of GPU time for four
/// avatars (vertex-stage skinning overlaps fragment work on tile-based GPUs), and it
/// moves silhouette pixels by FP contraction. The default skins in the vertex stage.
@MainActor
final class ComputePreSkinningTests: XCTestCase {

    func testComputePreSkinningIsOffByDefault() async throws {
        XCTAssertFalse(RendererConfig().enableComputePreSkinning)

        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let (renderer, _) = try await render(device: device, preSkinning: false)
        XCTAssertTrue(renderer.activePreSkinnedBuffers.isEmpty,
                      "The default renderer must skin in the vertex stage")
    }

    func testOptInPreSkinningMatchesVertexStageSkinning() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let (vertexRenderer, vertexStage) = try await render(device: device, preSkinning: false)
        let (computeRenderer, compute) = try await render(device: device, preSkinning: true)

        XCTAssertTrue(vertexRenderer.activePreSkinnedBuffers.isEmpty)
        XCTAssertFalse(computeRenderer.activePreSkinnedBuffers.isEmpty,
                       "enableComputePreSkinning must route skinned draws through the pre-skinned stream")
        XCTAssertEqual(vertexStage.count, compute.count)

        var changed = 0
        for i in 0..<vertexStage.count where abs(Int(vertexStage[i]) - Int(compute[i])) > 1 {
            changed += 1
        }
        XCTAssertLessThanOrEqual(changed, vertexStage.count / 1000,
            "Pre-skinned output may differ only at silhouette edges (FP contraction); \(changed) bytes differ by more than 1")
    }

    private func render(device: MTLDevice, preSkinning: Bool) async throws -> (VRMRenderer, [UInt8]) {
        guard let url = Bundle.module.url(
            forResource: "finish_swatches_skinned",
            withExtension: "vrm",
            subdirectory: "TestData/MToon") else {
            throw XCTSkip("finish_swatches_skinned.vrm fixture missing")
        }
        let model = try await VRMModel.load(from: url, device: device)
        var config = RendererConfig()
        config.colorPixelFormat = .rgba8Unorm
        config.sampleCount = 1
        config.enableComputePreSkinning = preSkinning
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.viewMatrix = RenderTestSupport.makeLookAt(
            eye: SIMD3<Float>(0.4, 0.5, 5),
            center: SIMD3<Float>(0, 0, 0),
            up: SIMD3<Float>(0, 1, 0))
        renderer.projectionMatrix = RenderTestSupport.makePerspective(
            fovRadians: Float.pi / 4, aspect: 1, near: 0.1, far: 100)
        let pixels = try RenderTestSupport.renderFrame(
            renderer: renderer,
            device: device,
            size: 256,
            pixelFormat: .rgba8Unorm,
            clearColor: MTLClearColor(red: 1, green: 1, blue: 1, alpha: 1))
        return (renderer, pixels)
    }
}
