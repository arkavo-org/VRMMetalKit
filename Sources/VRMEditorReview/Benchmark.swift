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
import VRMMetalKit
import simd

/// Frame cost, edit latency and memory of the live preview.
enum Benchmark {
    struct Distribution: Encodable {
        var count: Int
        var p50, p95, maximum: Double

        init(_ values: [Double]) {
            let sorted = values.sorted()
            func at(_ fraction: Double) -> Double { sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(Double(sorted.count) * fraction))] }
            count = sorted.count
            p50 = at(0.5)
            p95 = at(0.95)
            maximum = sorted.last ?? 0
        }

        var text: String { String(format: "p50 %.2f ms, p95 %.2f ms, max %.2f ms (n=%d)", p50, p95, maximum, count) }
    }

    struct Memory: Encodable {
        var footprintMB, gpuMB: Double
    }

    struct Report: Encodable {
        var machine, gpu, os, model: String
        var buildConfiguration: String
        var width, height, samples: Int
        var coldLoadMilliseconds, coldFirstFrameMilliseconds: Double
        var frameCPU, frameGPU, unpacedFrameInterval: Distribution
        var framesPerSecondUnpaced: Double
        var pickFrameGPU, overlayFrameGPU: Distribution
        var editToVisible: [String: Distribution]
        var latencyDefinition: String
        var memoryBeforeEdits, memoryAfterEdits: Memory
        var peakFootprintMB: Double
        var edits: Int
        var modelReplacements: Int
        var newGPUMegabytesFromTintEdits: Double
    }

    /// Times at which edits were made and at which a finished frame first showed them.
    private final class Ledger: @unchecked Sendable {
        private let lock = NSLock()
        private var sent: [UInt64: Double] = [:]
        private var visible: [UInt64: Double] = [:]
        func send(_ revision: UInt64, at time: Double) { lock.withLock { sent[revision] = time } }
        func show(_ revision: UInt64, at time: Double) {
            lock.withLock {
                // A frame that shows a revision shows every earlier one as well.
                for pending in sent.keys where pending <= revision && visible[pending] == nil { visible[pending] = time }
            }
        }
        func latencies(_ range: ClosedRange<UInt64>) -> [Double] {
            lock.withLock { range.compactMap { key in visible[key].flatMap { end in sent[key].map { (end - $0) * 1000 } } } }
        }
        func isVisible(_ revision: UInt64) -> Bool { lock.withLock { visible[revision] != nil } }
    }

    private final class Samples: @unchecked Sendable {
        private let lock = NSLock()
        private var stored: [Double] = []
        func add(_ value: Double) { lock.withLock { stored.append(value) } }
        var values: [Double] { lock.withLock { stored } }
    }

    private static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    private static func system(_ name: String) -> String {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return "unknown" }
        var value = [UInt8](repeating: 0, count: size)
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else { return "unknown" }
        return String(decoding: value.prefix { $0 != 0 }, as: UTF8.self)
    }

    private static func footprint() -> (current: Double, peak: Double) {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let status = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return (0, 0) }
        return (Double(info.phys_footprint) / 1_048_576, Double(info.ledger_phys_footprint_peak) / 1_048_576)
    }

    private static func memory(_ device: MTLDevice) -> Memory {
        Memory(footprintMB: footprint().current, gpuMB: Double(device.currentAllocatedSize) / 1_048_576)
    }

    /// Everything the render thread owns.
    private final class Stage: @unchecked Sendable {
        let renderer: VRMRenderer
        let session: VRMPreviewSession
        let viewport: VRMEditorViewport
        let queue: MTLCommandQueue
        let color: [MTLTexture]
        let pass: MTLRenderPassDescriptor
        let depth: MTLTexture
        var index = 0

        init(_ renderer: VRMRenderer, session: VRMPreviewSession, viewport: VRMEditorViewport, device: MTLDevice, size: SIMD2<Int>) throws {
            self.renderer = renderer
            self.session = session
            self.viewport = viewport
            guard let queue = device.makeCommandQueue() else { throw ReviewError("No Metal command queue.") }
            self.queue = queue
            let samples = renderer.config.sampleCount
            func texture(_ format: MTLPixelFormat, _ samples: Int, memoryless: Bool) throws -> MTLTexture {
                let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: format, width: size.x, height: size.y, mipmapped: false)
                descriptor.textureType = samples > 1 ? .type2DMultisample : .type2D
                descriptor.sampleCount = samples
                descriptor.usage = .renderTarget
                descriptor.storageMode = memoryless ? .memoryless : .private
                guard let texture = device.makeTexture(descriptor: descriptor) else { throw ReviewError("No render target.") }
                return texture
            }
            color = try (0..<3).map { _ in try texture(renderer.config.colorPixelFormat, 1, memoryless: false) }
            depth = try texture(.depth32Float, samples, memoryless: true)
            pass = MTLRenderPassDescriptor()
            if samples > 1 {
                pass.colorAttachments[0].texture = try texture(renderer.config.colorPixelFormat, samples, memoryless: true)
                pass.colorAttachments[0].storeAction = .multisampleResolve
            } else {
                pass.colorAttachments[0].storeAction = .store
            }
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0.9, green: 0.9, blue: 0.9, alpha: 1)
            pass.depthAttachment.texture = depth
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.storeAction = .dontCare
            pass.depthAttachment.clearDepth = renderer.useReverseZ ? 0 : 1
        }

        /// Encodes one frame; returns CPU seconds. `finished` gets GPU seconds and the host revision shown.
        @discardableResult
        func frame(wait: Bool = false, finished: @escaping @Sendable (Double, UInt64?) -> Void = { _, _ in }) throws -> Double {
            let start = Benchmark.now()
            session.prepareFrame()
            guard let buffer = queue.makeCommandBuffer() else { throw ReviewError("No Metal command buffer.") }
            let target = color[index % color.count]
            index += 1
            if renderer.config.sampleCount > 1 {
                pass.colorAttachments[0].resolveTexture = target
            } else {
                pass.colorAttachments[0].texture = target
            }
            viewport.draw([renderer], to: target, depth: depth, commandBuffer: buffer, renderPassDescriptor: pass)
            let shown = renderer.lastDrawnFrame.flatMap(session.hostRevision(of:))
            buffer.addCompletedHandler { finished($0.gpuEndTime - $0.gpuStartTime, shown) }
            buffer.commit()
            let elapsed = Benchmark.now() - start
            if wait { buffer.waitUntilCompleted() }
            return elapsed
        }
    }

    static func run(_ source: URL, output: URL, samples: Int, edits: Int, device: MTLDevice) async throws {
        let size = SIMD2(1920, 1080)
        // The interactive configuration: springs run asynchronously, unlike in a review.
        let config = Studio.config(samples: samples, synchronousSprings: false)
        let loadStart = now()
        let model = try await VRMModel.load(from: source, device: device)
        let coldLoad = (now() - loadStart) * 1000
        let frameStart = now()
        let renderer = Studio.renderer(model, device: device, config: config)
        renderer.simulationDeltaTime = nil
        let viewport = try VRMEditorViewport(device: device, colorPixelFormat: config.colorPixelFormat)
        let session = VRMPreviewSession(renderer: renderer, model: model, revision: 1, viewport: viewport)
        VRMReviewCamera.framing(model, .front).apply(to: renderer, viewport: size)
        let stage = try Stage(renderer, session: session, viewport: viewport, device: device, size: size)
        try stage.frame(wait: true)
        let coldFrame = (now() - frameStart) * 1000

        // Warm cost, as fast as the in-flight ring allows.
        for _ in 0..<120 { try stage.frame() }
        var cpu: [Double] = [], intervals: [Double] = [], previous = now()
        let gpu = Samples()
        for _ in 0..<600 {
            cpu.append(try stage.frame { gpuTime, _ in gpu.add(gpuTime * 1000) } * 1000)
            let time = now()
            intervals.append((time - previous) * 1000)
            previous = time
        }
        try stage.frame(wait: true)

        let pick = Samples(), overlay = Samples()
        for step in 0..<200 {
            viewport.requestHit(at: [size.x / 2 + step % 20, size.y / 4])
            try stage.frame(wait: true) { gpuTime, _ in pick.add(gpuTime * 1000) }
        }
        if let hit = viewport.latestHit { viewport.overlay.selection = VRMSurfaceSelection(hit) }
        viewport.overlay.options = [.selectionOutline, .springPaths, .colliders, .floor]
        for _ in 0..<200 { try stage.frame(wait: true) { gpuTime, _ in overlay.add(gpuTime * 1000) } }
        viewport.overlay.options = []

        // Edits arrive from another thread while a render thread runs at 60 Hz.
        let material = model.materials.indices.first { model.materials[$0].baseColorTexture != nil } ?? 0
        guard let texture = model.materials[material].baseColorTexture,
              let textureIndex = model.textures.firstIndex(where: { $0 === texture }), let pixels = texture.mtlTexture else {
            throw ReviewError("The benchmark needs a material with a base colour texture.")
        }
        let vertexMesh = model.meshes.firstIndex { !$0.primitives.isEmpty } ?? 0
        let ledger = Ledger()
        let stopped = Samples()
        let (renderEnd, renderEnded) = AsyncStream<Void>.makeStream()
        let failure = Samples()
        let thread = Thread {
            let period = 1.0 / 60.0
            var next = now()
            while stopped.values.isEmpty {
                do {
                    try stage.frame { _, shown in
                        if let shown { ledger.show(shown, at: now()) }
                    }
                } catch {
                    failure.add(1)
                    break
                }
                next = max(next + period, now())
                let pause = next - now()
                if pause > 0 { Thread.sleep(forTimeInterval: pause) }
            }
            renderEnded.finish()
        }
        thread.qualityOfService = .userInteractive
        thread.stackSize = 4 << 20
        thread.start()

        var revision: UInt64 = 1
        var generator = SystemRandomNumberGenerator()
        func drag(_ count: Int, _ body: (Int, VRMModelEditor) throws -> Void) async throws -> ClosedRange<UInt64> {
            let first = revision + 1
            for step in 0..<count {
                revision += 1
                ledger.send(revision, at: now())
                try session.update(revision: revision) { try body(step, $0) }
                // Pointer events at about 120 Hz, at no fixed phase to the frames.
                try await Task.sleep(for: .microseconds(Int.random(in: 4_000...12_000, using: &generator)))
            }
            let deadline = now() + 5
            while !ledger.isVisible(revision), now() < deadline { try await Task.sleep(for: .milliseconds(2)) }
            return first...revision
        }
        _ = try await drag(60) { step, editor in
            editor.mutateMaterial(at: material) { $0.baseColorFactor.x = Float(step % 60) / 60 }
        }
        let before = memory(device)
        let tint = try await drag(edits) { step, editor in
            editor.mutateMaterial(at: material) { $0.baseColorFactor.x = Float(step % 100) / 100 }
        }
        let afterTint = memory(device)
        let side = (pixels.width, pixels.height)
        let textures = try await drag(60) { step, editor in
            let data = Data(repeating: UInt8(100 + step), count: side.0 * side.1 * 4)
            try editor.replaceTexturePixels(at: textureIndex, rgba8Data: data, width: side.0, height: side.1)
        }
        let bind = VRMDeformedSurface(
            VRMSurfaceSelection(model: model, node: model.nodes.firstIndex { $0.mesh == vertexMesh } ?? 0, mesh: vertexMesh, primitive: 0),
            renderer: renderer)
        let count = bind?.positions.count ?? 0
        let vertices = count == 0 ? nil : try await drag(60) { step, editor in
            let shift = Float(step) * 1e-5
            try editor.updatePositions(
                (0..<count).map { (bind?.unmorphedPositions[$0] ?? .zero) + SIMD3(0, shift, 0) }, meshIndex: vertexMesh, primitiveIndex: 0)
        }
        stopped.add(1)
        for await _ in renderEnd {}
        guard failure.values.isEmpty else { throw ReviewError("The render thread failed during the edit test.") }
        let after = memory(device)

        var latency = ["tint": Distribution(ledger.latencies(tint)), "texture \(side.0)x\(side.1)": Distribution(ledger.latencies(textures))]
        if let vertices { latency["\(count) vertex positions"] = Distribution(ledger.latencies(vertices)) }
        #if DEBUG
        let configuration = "debug"
        #else
        let configuration = "release"
        #endif
        let report = Report(
            machine: "\(system("hw.model")), \(system("machdep.cpu.brand_string")), \(ProcessInfo.processInfo.physicalMemory >> 30) GB",
            gpu: device.name, os: ProcessInfo.processInfo.operatingSystemVersionString, model: source.lastPathComponent,
            buildConfiguration: configuration, width: size.x, height: size.y, samples: samples,
            coldLoadMilliseconds: coldLoad, coldFirstFrameMilliseconds: coldFrame,
            frameCPU: Distribution(cpu), frameGPU: Distribution(gpu.values), unpacedFrameInterval: Distribution(intervals),
            framesPerSecondUnpaced: 1000 * Double(intervals.count) / intervals.reduce(0, +),
            pickFrameGPU: Distribution(pick.values), overlayFrameGPU: Distribution(overlay.values),
            editToVisible: latency,
            latencyDefinition: "From the call that makes the edit to GPU completion of the first frame that contains it, with a 60 Hz render loop. Display scan-out is not included.",
            memoryBeforeEdits: before, memoryAfterEdits: after, peakFootprintMB: footprint().peak,
            edits: Int(revision - 1), modelReplacements: session.statistics.replaced,
            newGPUMegabytesFromTintEdits: afterTint.gpuMB - before.gpuMB)
        try writeJSON(report, to: output.appending(path: "benchmark-\(samples)x.json"))
        print("""
        \(report.machine), \(report.os), \(configuration) build
        \(report.model) at \(size.x)x\(size.y), \(samples) sample(s)
        Cold     load \(String(format: "%.0f", coldLoad)) ms, first frame \(String(format: "%.0f", coldFrame)) ms
        Frame    CPU \(report.frameCPU.text)
                 GPU \(report.frameGPU.text)
                 \(String(format: "%.0f", report.framesPerSecondUnpaced)) fps unpaced
        Picking  GPU \(report.pickFrameGPU.text)
        Overlays GPU \(report.overlayFrameGPU.text)
        """)
        for (name, value) in latency.sorted(by: { $0.key < $1.key }) { print("Edit     \(name): \(value.text)") }
        print(String(
            format: "Memory   footprint %.0f -> %.0f MB (peak %.0f), GPU %.0f -> %.0f MB; %d tint edits added %.2f MB of GPU memory",
            before.footprintMB, after.footprintMB, report.peakFootprintMB, before.gpuMB, after.gpuMB, edits, report.newGPUMegabytesFromTintEdits))
    }
}
