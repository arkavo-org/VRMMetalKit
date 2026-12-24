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

import Foundation
import Metal
import QuartzCore
import simd
import VRMMetalKit

private enum CrowdBenchmarkError: LocalizedError {
    case resource(String)
    var errorDescription: String? {
        switch self {
        case .resource(let name):
            return "Crowd benchmark could not create \(name). Check available Metal memory and the benchmark arguments."
        }
    }
}

/// Keeps one compute command buffer running on its own queue, like on-device ML inference.
private final class BackgroundGPULoad: @unchecked Sendable {
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let buffer: MTLBuffer
    private let lock = NSLock()
    private let drained = DispatchSemaphore(value: 0)
    private var stopping = false
    private var iterations: UInt32 = 2_000

    init(device: MTLDevice, milliseconds: Double) throws {
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void busy(device float* data [[buffer(0)]], constant uint& n [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) {
            float x = data[i];
            for (uint k = 0; k < n; ++k) x = fma(x, 0.999f, sin(x));
            data[i] = x;
        }
        """
        let library = try device.makeLibrary(source: source, options: nil)
        guard let function = library.makeFunction(name: "busy"), let queue = device.makeCommandQueue(),
              let buffer = device.makeBuffer(length: 65_536 * 4, options: .storageModePrivate) else {
            throw CrowdBenchmarkError.resource("the background GPU load")
        }
        self.queue = queue
        self.buffer = buffer
        pipeline = try device.makeComputePipelineState(function: function)
        for _ in 0..<4 {
            guard let probe = encode() else { throw CrowdBenchmarkError.resource("the background GPU load") }
            probe.commit()
            probe.waitUntilCompleted()
            let elapsed = max(0.05, (probe.gpuEndTime - probe.gpuStartTime) * 1000)
            iterations = UInt32(min(4_000_000, max(1, Double(iterations) * milliseconds / elapsed)))
        }
    }

    private func encode() -> MTLCommandBuffer? {
        guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else { return nil }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(buffer, offset: 0, index: 0)
        encoder.setBytes(&iterations, length: 4, index: 1)
        encoder.dispatchThreads(MTLSize(width: 65_536, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        return commands
    }

    func submit() {
        guard !lock.withLock({ stopping }), let commands = encode() else {
            drained.signal()
            return
        }
        commands.addCompletedHandler { _ in self.submit() }
        commands.commit()
    }

    func stop() {
        lock.withLock { stopping = true }
        drained.wait()
    }
}

/// `--mode crowd`: N independently animated avatars in a camera-fitted grid, drawn each
/// frame by ``VRMCrowdRenderer`` with up to `--frames-in-flight` command buffers queued.
/// Avatars are placed through each renderer's view matrix, so models are never moved.
@MainActor
func runCrowdBenchmark(opts: BenchmarkOptions, device: MTLDevice,
                       commandQueue: MTLCommandQueue) async throws -> BenchmarkReport {
    guard device.supportsTextureSampleCount(opts.sampleCount) else {
        throw CrowdBenchmarkError.resource("targets with MSAA \(opts.sampleCount)")
    }
    let quality: VRMConstants.SpringBoneQuality
    switch opts.springBoneQuality {
    case "off": quality = .off
    case "low": quality = .low
    case "medium": quality = .medium
    case "high": quality = .high
    case "ultra": quality = .ultra
    default: throw CrowdBenchmarkError.resource("spring-bone quality '\(opts.springBoneQuality)' (use off/low/medium/high/ultra)")
    }

    var config = RendererConfig()
    config.colorPixelFormat = .rgba8Unorm
    config.sampleCount = opts.sampleCount
    config.strict = .off
    config.enableDepthPrepass = opts.depthPrepass
    opts.applySurfaceFeatures(to: &config)

    let columns = Int(ceil(sqrt(Double(opts.avatarCount))))
    let rows = (opts.avatarCount + columns - 1) / columns
    let span = Float(columns) * opts.avatarSpacing
    let aspect = Float(opts.width) / Float(opts.height)
    let view = lookAtMatrix(
        eye: SIMD3<Float>(0, 1.3 + span * 0.4 + opts.cameraOffsetY, (1.8 + span * 0.9) / min(1, aspect)),
        center: SIMD3<Float>(0, 1 + opts.cameraOffsetY, -Float(rows) * opts.avatarSpacing * 0.5),
        up: SIMD3<Float>(0, 1, 0))
    let projection = perspectiveMatrix(fovRadians: 50 * .pi / 180, aspect: aspect, near: 0.05, far: max(200, span * 10))

    let loadStart = CACurrentMediaTime()
    let url = URL(fileURLWithPath: opts.inputPath)
    let first = try await VRMModel.load(from: url, device: device, options: loadingOptions(for: opts.loadingPreset))
    let asset = opts.crowdLoad == "instance" ? VRMAsset(blueprintModel: first, device: device) : nil
    var models = [first]
    for _ in 1..<max(1, opts.avatarCount) {
        if let asset {
            models.append(try asset.makeInstance(enableSpringBone: opts.enableSpringBone).runtimeModel)
        } else {
            models.append(try await VRMModel.load(from: url, device: device, options: loadingOptions(for: opts.loadingPreset)))
        }
    }

    // Every avatar has the same rig, so one retargeted clip serves all of them.
    let clip = try opts.vrmaPath.map {
        try VRMAnimationLoader.loadVRMA(from: URL(fileURLWithPath: $0), model: first)
    }

    var avatars: [VRMCrowdRenderer.Avatar] = []
    for (i, model) in models.enumerated() {
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.performanceTracker = PerformanceTracker()
        // Placement lives in the view matrix and AnimationPlayer owns node-transform updates.
        renderer.skipPreDrawTransformUpdate = true
        opts.applyOutlineFeatures(to: renderer)
        renderer.enableSpringBone = opts.enableSpringBone
        renderer.springBoneQuality = quality
        renderer.debugWireframe = opts.wireframe
        renderer.debugUVs = opts.debugUVs
        switch opts.lighting {
        case "ambient":
            renderer.disableLight(0); renderer.disableLight(1); renderer.disableLight(2)
        case "single":
            renderer.setLight(0, direction: SIMD3<Float>(-0.2, 0.5, -0.85), color: SIMD3<Float>(1, 1, 1), intensity: 0.3183)
            renderer.disableLight(1); renderer.disableLight(2)
        default:
            renderer.setLight(0, direction: SIMD3<Float>(-0.2, 0.5, -0.85), color: SIMD3<Float>(1, 1, 1), intensity: 0.3183)
            renderer.disableLight(1)
            renderer.setLight(2, direction: SIMD3<Float>(0, 0.2, 1), color: SIMD3<Float>(1, 1, 1), intensity: 0.0955)
        }
        renderer.setAmbientColor(SIMD3<Float>(repeating: 0.04))
        renderer.setLightNormalizationMode(.radiometric)

        var placement = matrix_identity_float4x4
        placement.columns.3 = SIMD4<Float>((Float(i % columns) - Float(columns - 1) / 2) * opts.avatarSpacing,
                                           0, -Float(i / columns) * opts.avatarSpacing, 1)
        if opts.crowdLayout == "stack" { placement.columns.3 = SIMD4<Float>(0, 0, -Float(i) * 0.02, 1) }
        renderer.viewMatrix = view * placement
        renderer.projectionMatrix = projection

        let player: AnimationPlayer?
        if let clip {
            let animation = AnimationPlayer()
            animation.load(clip)
            animation.play()
            animation.seek(to: Float(i) * 0.3)
            animation.lookAtController = renderer.lookAtController
            player = animation
        } else {
            player = nil
        }
        avatars.append(.init(renderer: renderer, player: player))
    }
    let loadMs = (CACurrentMediaTime() - loadStart) * 1000
    let crowd = VRMCrowdRenderer(avatars: avatars, policy: opts.crowdPolicy == "balanced" ? .balanced : .full)
    let submission: VRMCrowdRenderer.Submission = opts.crowdSubmit == "individual" ? .individualPasses : .sharedPass

    func texture(_ format: MTLPixelFormat, samples: Int) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: format, width: opts.width, height: opts.height, mipmapped: false)
        descriptor.sampleCount = samples
        descriptor.textureType = samples > 1 ? .type2DMultisample : .type2D
        descriptor.usage = .renderTarget
        descriptor.storageMode = .private
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            throw CrowdBenchmarkError.resource("\(format) render target")
        }
        return texture
    }
    let color = try texture(.rgba8Unorm, samples: opts.sampleCount)
    let depth = try texture(.depth32Float, samples: opts.sampleCount)
    let pass = MTLRenderPassDescriptor()
    pass.colorAttachments[0].texture = color
    pass.colorAttachments[0].loadAction = .clear
    pass.colorAttachments[0].storeAction = opts.sampleCount > 1 ? .multisampleResolve : .store
    pass.colorAttachments[0].clearColor = MTLClearColor(red: 0.12, green: 0.14, blue: 0.18, alpha: 1)
    if opts.sampleCount > 1 { pass.colorAttachments[0].resolveTexture = try texture(.rgba8Unorm, samples: 1) }
    pass.depthAttachment.texture = depth
    pass.depthAttachment.loadAction = .clear
    pass.depthAttachment.storeAction = .dontCare
    pass.depthAttachment.clearDepth = 1

    var pending: [(buffer: MTLCommandBuffer, measuredIndex: Int?, committed: Double)] = []
    var latencies = Array(repeating: 0.0, count: opts.frames)
    var frameNumber = 0
    var samples: [String: [Double]] = [:]
    var gpuSamples = Array(repeating: 0.0, count: opts.frames)
    var totals = Dictionary(uniqueKeysWithValues:
        ["drawCalls", "culledDraws", "triangles", "vertices", "morphDispatches",
         "visibleAvatars", "fullQualityAvatars", "animationUpdates"].map { ($0, 0.0) })
    var lastSequence = Array(repeating: 0, count: avatars.count)

    func retireFirst() throws {
        let item = pending.removeFirst()
        item.buffer.waitUntilCompleted()
        if let error = item.buffer.error { throw error }
        if let index = item.measuredIndex {
            gpuSamples[index] = measuredGPUTime(item.buffer)
            latencies[index] = (item.buffer.gpuEndTime - item.committed) * 1000
        }
    }

    func frame(measuredIndex: Int?) throws {
        let start = CACurrentMediaTime()
        if pending.count == opts.framesInFlight { try retireFirst() }
        let ready = CACurrentMediaTime()
        guard let buffer = commandQueue.makeCommandBuffer() else { throw CrowdBenchmarkError.resource("command buffer") }
        buffer.label = "Crowd Frame"
        frameNumber += 1
        if opts.movingExpression {
            for avatar in avatars {
                avatar.renderer.expressionController?.setExpressionWeight(.aa, weight: 0.5 + 0.4 * sin(Float(frameNumber) * 0.2))
            }
        }
        crowd.draw(deltaTime: Float(1 / opts.fps), to: color, depth: depth,
                   commandBuffer: buffer, renderPassDescriptor: pass, submission: submission)
        let committed = CACurrentMediaTime()
        buffer.commit()
        let encoded = CACurrentMediaTime()
        pending.append((buffer, measuredIndex, committed))
        if opts.framesInFlight == 1 { try retireFirst() }
        let end = CACurrentMediaTime()
        guard measuredIndex != nil else { return }
        samples["render", default: []].append((end - start) * 1000)
        samples["cpuBudget", default: []].append((encoded - ready) * 1000)
        samples["wait", default: []].append((ready - start + end - encoded) * 1000)
        var phases: [PerformanceTracker.Phase: Double] = [:]
        for (i, avatar) in avatars.enumerated() {
            guard let sample = avatar.renderer.performanceTracker?.latestFrame,
                  sample.sequence != lastSequence[i] else { continue }
            lastSequence[i] = sample.sequence
            for (phase, value) in sample.phases { phases[phase, default: 0] += value }
            totals["drawCalls", default: 0] += Double(sample.drawCalls)
            totals["culledDraws", default: 0] += Double(sample.culledDraws)
            totals["triangles", default: 0] += Double(sample.triangles)
            totals["vertices", default: 0] += Double(sample.vertices)
            totals["morphDispatches", default: 0] += Double(sample.morphComputes)
        }
        for phase in PerformanceTracker.Phase.allCases where phase != .total {
            samples["\(phase)", default: []].append(phases[phase, default: 0])
        }
        totals["visibleAvatars", default: 0] += Double(crowd.visibleAvatarCount)
        totals["fullQualityAvatars", default: 0] += Double(crowd.fullQualityAvatarCount)
        totals["animationUpdates", default: 0] += Double(crowd.animationUpdates)
    }

    for _ in 0..<opts.warmup { try autoreleasepool { try frame(measuredIndex: nil) } }
    while !pending.isEmpty { try retireFirst() }
    for avatar in avatars { avatar.renderer.resetPerformanceMetrics() }
    lastSequence = Array(repeating: 0, count: avatars.count)
    let background = opts.backgroundGPUMilliseconds > 0
        ? try BackgroundGPULoad(device: device, milliseconds: opts.backgroundGPUMilliseconds) : nil
    background?.submit()
    defer { background?.stop() }
    let start = CACurrentMediaTime()
    for index in 0..<opts.frames {
        if opts.paced {
            let delay = start + Double(index) / opts.fps - CACurrentMediaTime()
            if delay > 0 { usleep(UInt32(delay * 1_000_000)) }
        }
        try autoreleasepool { try frame(measuredIndex: index) }
    }
    while !pending.isEmpty { try retireFirst() }
    let wallMs = (CACurrentMediaTime() - start) * 1000
    samples["gpu"] = gpuSamples
    samples["latency"] = latencies
    let counters = totals.mapValues { $0 / Double(opts.frames) }

    let report = BenchmarkReport.Crowd(
        workload: .init(avatarCount: opts.avatarCount, spacing: opts.avatarSpacing, layout: opts.crowdLayout,
                        load: opts.crowdLoad, policy: opts.crowdPolicy, submission: opts.crowdSubmit,
                        framesInFlight: opts.framesInFlight, fps: opts.fps,
                        springBoneEnabled: opts.enableSpringBone, outlineScale: opts.effectiveOutlineScale,
                        cameraOffsetY: opts.cameraOffsetY, depthPrepass: opts.depthPrepass,
                        wireframe: opts.wireframe, debugUVs: opts.debugUVs),
        device: device.name, osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
        metalAllocatedBytes: device.currentAllocatedSize,
        loadMilliseconds: loadMs, wallMilliseconds: wallMs, counters: counters)
    print("\nCrowd benchmark — \(opts.label): \(device.name), \(opts.avatarCount) avatars (\(opts.crowdLoad) load)")
    print("\(opts.crowdLayout), \(opts.crowdPolicy) quality, \(opts.crowdSubmit) pass, \(opts.framesInFlight) frames in flight, fixed \(opts.fps) Hz")
    print("\(opts.width)x\(opts.height), MSAA \(opts.sampleCount), physics \(opts.enableSpringBone ? opts.springBoneQuality : "disabled"), animation \(opts.vrmaPath ?? "none")")
    for key in ["render", "cpuBudget", "gpu", "wait", "latency"] { printCompactStats(label: key, samples: samples[key] ?? []) }
    print("Commit to GPU end over 8 ms: \(latencies.filter { $0 > 8 }.count) of \(opts.frames) frames")
    print("Drained throughput: \(String(format: "%.1f", Double(opts.frames) * 1000 / wallMs)) FPS")
    print("Mean scene counters: \(counters.sorted { $0.key < $1.key }.map { "\($0.key)=\(String(format: "%.1f", $0.value))" }.joined(separator: " "))")
    print("Metal allocated: \(String(format: "%.1f", Double(device.currentAllocatedSize) / 1_048_576)) MiB; load \(String(format: "%.0f", loadMs)) ms")
    _ = asset
    return makeReport(opts: opts, stats: samples.mapValues { snapshot(FrameStats.compute($0)) }, crowd: report)
}
