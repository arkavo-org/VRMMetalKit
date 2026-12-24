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
@preconcurrency import Metal
@testable import VRMMetalKit

final class AsyncPipelineWarmupTests: XCTestCase {
    var device: MTLDevice!

    override func setUp() {
        super.setUp()
        device = MTLCreateSystemDefaultDevice()
    }

    func testDefaultInitSkipsUnusedOptionalPipelines() throws {
        guard let device else { throw XCTSkip("Metal device unavailable") }

        VRMPipelineCache.shared.clearCache()
        let renderer = VRMRenderer(device: device, config: RendererConfig(strict: .off))

        // Core pipelines are ready immediately.
        XCTAssertNotNil(renderer.opaquePipelineState)
        XCTAssertNotNil(renderer.blendPipelineState)
        XCTAssertNotNil(renderer.mtoonOutlinePipelineState)
        XCTAssertNotNil(renderer.skinnedOpaquePipelineState)
        XCTAssertNotNil(renderer.skinnedBlendPipelineState)
        XCTAssertNotNil(renderer.mtoonSkinnedOutlinePipelineState)

        // Optional / debug pipelines are deferred on default config.
        XCTAssertFalse(renderer.hasCompiledWireframePipeline)
        XCTAssertFalse(renderer.hasCompiledMaskA2CPipeline)
        XCTAssertFalse(renderer.hasCompiledSkinnedMaskA2CPipeline)
        XCTAssertNil(renderer.depthPrepassPipelineState)
        XCTAssertNil(renderer.skinnedDepthPrepassPipelineState)
        XCTAssertNil(renderer.spritePipelineState)

        let stats = VRMPipelineCache.shared.getStatistics()
        XCTAssertEqual(stats.pipelineStateCount, 9,
                       "Default init should compile only the 6 core render pipelines (opaque, blend, outline × rigid/skinned) and the 3 vertex-stage deformation pipelines")
    }

    func testLazyPipelinesCompileOnDemand() throws {
        guard let device else { throw XCTSkip("Metal device unavailable") }

        let renderer = VRMRenderer(device: device, config: RendererConfig(strict: .off))
        XCTAssertFalse(renderer.hasCompiledWireframePipeline)
        XCTAssertFalse(renderer.hasCompiledMaskA2CPipeline)

        let wireframe = renderer.selectPipelineForDraw(alphaMode: .opaque, isSkinned: false, debugWireframe: true)
        XCTAssertNotNil(wireframe)
        XCTAssertTrue(renderer.hasCompiledWireframePipeline)

        let a2c = renderer.maskAlphaToCoveragePipelineState
        XCTAssertNotNil(a2c)
        XCTAssertTrue(renderer.hasCompiledMaskA2CPipeline)
    }

    func testOptInConfigFeaturesBuildCorrespondingPipelines() throws {
        guard let device else { throw XCTSkip("Metal device unavailable") }

        VRMPipelineCache.shared.clearCache()
        let config = RendererConfig(
            strict: .off,
            sampleCount: 4,
            enableDepthPrepass: true,
            alphaToCoverageForMASK: true,
            enableContactShadows: true
        )
        let renderer = VRMRenderer(device: device, config: config)

        XCTAssertTrue(renderer.hasCompiledMaskA2CPipeline)
        XCTAssertTrue(renderer.hasCompiledSkinnedMaskA2CPipeline)
        XCTAssertNotNil(renderer.depthPrepassPipelineState)
        XCTAssertNotNil(renderer.skinnedDepthPrepassPipelineState)
        XCTAssertNotNil(renderer.spritePipelineState)
        XCTAssertFalse(renderer.hasCompiledWireframePipeline)
    }

    @MainActor
    func testWarmUpPipelinesPopulatesCacheBeforeSyncInit() async throws {
        guard let device else { throw XCTSkip("Metal device unavailable") }

        VRMPipelineCache.shared.clearCache()
        XCTAssertEqual(VRMPipelineCache.shared.getStatistics().pipelineStateCount, 0)

        let config = RendererConfig(strict: .off)
        await VRMRenderer.warmUpPipelines(device: device, config: config)

        let statsAfterWarmup = VRMPipelineCache.shared.getStatistics()
        XCTAssertEqual(statsAfterWarmup.libraryCount, 1)
        XCTAssertEqual(statsAfterWarmup.pipelineStateCount, 9)

        // Subsequent synchronous init hits the warm cache without adding new render PSOs.
        let renderer = VRMRenderer(device: device, config: config)
        XCTAssertNotNil(renderer.opaquePipelineState)
        XCTAssertNotNil(renderer.skinnedOpaquePipelineState)
        XCTAssertEqual(VRMPipelineCache.shared.getStatistics().pipelineStateCount, 9)
    }

    @MainActor
    func testComputeDeformationSkipsVertexStagePipelines() async throws {
        guard let device else { throw XCTSkip("Metal device unavailable") }
        XCTAssertTrue(RendererConfig().vertexStageDeformation)

        VRMPipelineCache.shared.clearCache()
        let config = RendererConfig(strict: .off, vertexStageDeformation: false)
        await VRMRenderer.warmUpPipelines(device: device, config: config)
        _ = VRMRenderer(device: device, config: config)
        XCTAssertEqual(VRMPipelineCache.shared.getStatistics().pipelineStateCount, 6)
    }

    @MainActor
    func testCreateAsyncFromMainActorProducesReadyRenderer() async throws {
        guard let device else { throw XCTSkip("Metal device unavailable") }

        VRMPipelineCache.shared.clearCache()
        let config = RendererConfig(strict: .off, enableDepthPrepass: true)
        let renderer = await VRMRenderer.createAsync(device: device, config: config)

        XCTAssertNotNil(renderer.opaquePipelineState)
        XCTAssertNotNil(renderer.blendPipelineState)
        XCTAssertNotNil(renderer.mtoonOutlinePipelineState)
        XCTAssertNotNil(renderer.skinnedOpaquePipelineState)
        XCTAssertNotNil(renderer.skinnedBlendPipelineState)
        XCTAssertNotNil(renderer.mtoonSkinnedOutlinePipelineState)
        XCTAssertNotNil(renderer.depthPrepassPipelineState)
        XCTAssertNotNil(renderer.skinnedDepthPrepassPipelineState)
        XCTAssertNotNil(renderer.morphTargetSystem)
        XCTAssertNotNil(renderer.springBoneComputeSystem)
    }

    func testPipelineCacheAsyncDeduplicatesConcurrentRequests() async throws {
        guard let device else { throw XCTSkip("Metal device unavailable") }

        let cache = VRMPipelineCache()
        let results = try await withThrowingTaskGroup(of: MTLComputePipelineState.self) { group in
            for _ in 0..<4 {
                group.addTask {
                    try await cache.getComputePipelineStateAsync(
                        device: device,
                        functionName: "morph_accumulate_positions"
                    )
                }
            }
            var collected: [MTLComputePipelineState] = []
            for try await pso in group {
                collected.append(pso)
            }
            return collected
        }
        XCTAssertEqual(results.count, 4)
        for pso in results {
            XCTAssertTrue(pso === results[0], "Concurrent async requests should resolve to one cached PSO instance")
        }
    }

    @MainActor
    func testAsyncWarmUpWithPersistentArchiveRoundTripsCleanly() async throws {
        try skipOnBetaMetalDriverAborts()
        guard let device else { throw XCTSkip("Metal device unavailable") }
        guard VRMPipelineCache.isPersistentArchiveSupported else {
            throw XCTSkip("Persistent binary archive unavailable on simulator")
        }

        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("vrm-async-archive-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let config = RendererConfig(
            strict: .off,
            enablePipelineArchive: true,
            pipelineArchiveDirectory: dir
        )

        // Cold async warm-up writes the archive off the cache lookup lock.
        VRMPipelineCache.shared.clearCache()
        let coldRenderer = await VRMRenderer.createAsync(device: device, config: config)
        XCTAssertNotNil(coldRenderer.opaquePipelineState)
        XCTAssertNotNil(coldRenderer.skinnedOpaquePipelineState)

        let files = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        XCTAssertFalse(files.isEmpty, "Cold async warm-up should serialize the persistent binary archive")

        // Warm async warm-up reloads from the preloaded archive cleanly.
        VRMPipelineCache.shared.clearCache()
        let warmRenderer = await VRMRenderer.createAsync(device: device, config: config)
        XCTAssertNotNil(warmRenderer.opaquePipelineState)
        XCTAssertNotNil(warmRenderer.skinnedOpaquePipelineState)
    }
}
