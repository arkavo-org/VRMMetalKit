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

/// `RendererConfig.vertexStageDeformation` must match the compute path (#579).
final class VertexStageDeformationTests: XCTestCase {
    private var device: MTLDevice!
    private var queue: MTLCommandQueue!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
        self.queue = queue
    }

    func testMorphsMatchComputeForSparseAndDenseStreams() throws {
        let vertexCount = 200
        // The larger count no longer fits in inline vertex bytes.
        for morphCount in [3, 12, 600] {
            let primitive = VRMPrimitive()
            primitive.vertexCount = vertexCount
            var dense: [SIMD3<Float>] = []
            primitive.morphTargets = (0..<morphCount).map { morph in
                let deltas = (0..<vertexCount).map { vertex -> SIMD3<Float> in
                    (vertex / 64 + morph) % 3 == 0
                        ? .zero : [Float(vertex % 7) * 0.01, Float(morph % 5) * 0.02, -0.01]
                }
                dense += deltas
                var target = VRMMorphTarget(name: "morph_\(morph)")
                target.positionDeltas = deltas
                return target
            }
            primitive.createMorphTargetBuffers(device: device)
            let blocks = try XCTUnwrap(primitive.morphPositionsSoA)
            let map = try XCTUnwrap(primitive.morphBlockMapBuffer)
            let stride = MemoryLayout<SIMD3<Float>>.stride
            let base = (0..<vertexCount).map { SIMD3<Float>(Float($0), 1, 2) }
            let baseBuffer = try XCTUnwrap(device.makeBuffer(bytes: base, length: stride * vertexCount))
            let denseBuffer = try XCTUnwrap(device.makeBuffer(bytes: dense, length: stride * dense.count))
            let outputs = try (0..<4).map { _ in
                try XCTUnwrap(device.makeBuffer(length: stride * vertexCount, options: .storageModeShared))
            }

            let system = try VRMMorphTargetSystem(device: device)
            let weights = (0..<morphCount).map { 0.2 + Float($0 % 4) * 0.1 }
            XCTAssertEqual(system.buildActiveSet(weights: weights[...], limit: nil).count, morphCount)

            let commands = try XCTUnwrap(queue.makeCommandBuffer())
            let compute = try XCTUnwrap(commands.makeComputeCommandEncoder())
            XCTAssertTrue(system.applyMorphsBlockSparseCompute(
                encoder: compute, basePositions: baseBuffer, deltaBlocks: blocks, blockMap: map,
                blocksPerTarget: primitive.morphBlocksPerTarget, outputPositions: outputs[0], vertexCount: vertexCount))
            XCTAssertTrue(system.applyMorphsCompute(
                encoder: compute, basePositions: baseBuffer, deltaPositions: denseBuffer,
                outputPositions: outputs[1], vertexCount: vertexCount, morphCount: morphCount))
            compute.endEncoding()
            let pass = try XCTUnwrap(VRMPipelineCache.makeVertexStagePass(device: device))
            let vertex = try XCTUnwrap(commands.makeRenderCommandEncoder(descriptor: pass))
            XCTAssertTrue(system.applyMorphsInVertexStage(
                encoder: vertex, basePositions: baseBuffer, deltaPositions: blocks, blockMap: map,
                blocksPerTarget: primitive.morphBlocksPerTarget, outputPositions: outputs[2], vertexCount: vertexCount))
            XCTAssertTrue(system.applyMorphsInVertexStage(
                encoder: vertex, basePositions: baseBuffer, deltaPositions: denseBuffer, blockMap: nil,
                blocksPerTarget: 0, outputPositions: outputs[3], vertexCount: vertexCount))
            vertex.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            XCTAssertNil(commands.error)

            let results = outputs.map {
                Array(UnsafeBufferPointer(start: $0.contents().assumingMemoryBound(to: SIMD3<Float>.self), count: vertexCount))
            }
            for index in 0..<vertexCount {
                var expected = base[index]
                for morph in 0..<morphCount { expected += dense[morph * vertexCount + index] * weights[morph] }
                for (path, result) in results.enumerated() {
                    XCTAssertLessThan(simd_distance(result[index], expected), 2e-3, "path \(path), \(morphCount) morphs, vertex \(index)")
                }
            }
        }
    }

    @MainActor
    func testAvatarImageMatchesCompute() async throws {
        let path = getTestVRM10ModelPath()
        try requireFixture(path, hint: "a VRM 1.0 sample avatar")
        for preSkinning in [false, true] {
            var images: [[UInt8]] = []
            for (vertexStage, mouth) in [(false, Float(0)), (false, 1), (true, 1)] {
                let model = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device)
                var config = RendererConfig()
                config.colorPixelFormat = .rgba8Unorm
                config.enableComputePreSkinning = preSkinning
                config.vertexStageDeformation = vertexStage
                let renderer = VRMRenderer(device: device, config: config)
                renderer.loadModel(model)
                renderer.setupBrightToonLighting()
                renderer.expressionController?.setExpressionWeight(.aa, weight: mouth)
                renderer.projectionMatrix = RenderTestSupport.makePerspective(
                    fovRadians: 0.3, aspect: 1, near: 0.01, far: 100)
                renderer.viewMatrix = RenderTestSupport.makeLookAt(eye: [0, 1.4, 1.2], center: [0, 1.4, 0], up: [0, 1, 0])
                images.append(try RenderTestSupport.renderFrame(
                    renderer: renderer, device: device, size: 384, pixelFormat: .rgba8Unorm,
                    clearColor: MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)))
            }
            func differing(_ a: [UInt8], _ b: [UInt8]) -> Int {
                zip(a, b).filter { abs(Int($0) - Int($1)) > 2 }.count
            }
            XCTAssertGreaterThan(differing(images[0], images[1]), 100, "The expression must change the image")
            XCTAssertEqual(differing(images[1], images[2]), 0, "preSkinning \(preSkinning)")
        }
    }
}
