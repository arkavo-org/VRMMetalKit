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

#if os(iOS)
import SwiftUI

@main
struct SpringBoneBenchmark: App {
    @State private var report = "Measuring SpringBone…"

    var body: some Scene {
        WindowGroup {
            ScrollView {
                Text(report).font(.system(.footnote, design: .monospaced)).padding()
            }
            .task {
                do {
                    report = try await Benchmark.run(resources: Bundle.main.bundleURL)
                } catch {
                    report = error.localizedDescription
                }
                print(report)
            }
        }
    }
}
#else
@main
struct SpringBoneBenchmark {
    static func main() async throws {
        let directory = CommandLine.arguments.dropFirst().first ?? FileManager.default.currentDirectoryPath
        print(try await Benchmark.run(resources: URL(filePath: directory)))
    }
}
#endif

private struct BenchmarkError: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
        errorDescription = message
    }
}

@MainActor
private enum Benchmark {
    struct Avatar {
        let renderer: VRMRenderer
        let model: VRMModel
        let roots: [(VRMNode, SIMD3<Float>)]

        init(asset: VRMAsset, group: SpringBoneContactGroup?) throws {
            let model = try asset.makeInstance().runtimeModel
            self.model = model
            roots = model.nodes.filter { $0.parent == nil }.map { ($0, $0.translation) }
            renderer = VRMRenderer(device: asset.device)
            renderer.enableSpringBone = true
            renderer.simulationDeltaTime = 1.0 / 60
            if group != nil {
                renderer.springBoneIntegrationMode = .vrm1Fixed60
                renderer.springBoneCollisionPolicy = .enhanced
            }
            renderer.loadModelWithoutWarmup(model)
            if let group { renderer.joinContactGroup(group) }
            renderer.recordSpringBoneSolverTrace = true
        }

        func move(_ offset: SIMD3<Float>) {
            for (node, origin) in roots { node.translation = origin + offset }
            model.updateNodeTransforms()
        }
    }

    static func run(resources: URL) async throws -> String {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw BenchmarkError("SpringBone benchmark requires a Metal device and command queue.")
        }

        func asset(_ name: String) async throws -> VRMAsset {
            try await VRMAsset.load(from: resources.appendingPathComponent(name), device: device,
                                    options: .init(augmentSpringBoneColliders: true))
        }
        let soloFile = FileManager.default.fileExists(atPath: resources.appendingPathComponent("avatar.vrm").path)
            ? "avatar.vrm" : "AvatarSample_A_1.0.vrm.glb"
        let solo = try await Avatar(asset: asset(soloFile), group: nil)
        let group = SpringBoneContactGroup()
        let a = try await asset("AvatarSample_A_1.0.vrm.glb")
        let u = try await asset("AvatarSample_U_1.0.vrm.glb")
        let crowd = try (0..<18).map { try Avatar(asset: $0.isMultiple(of: 2) ? a : u, group: group) }
        var report = "\(device.name) • \(soloFile) • \(solo.renderer.springBoneIntegrationMode) "
        report += "\(solo.renderer.effectiveSpringBoneCollisionPolicy)\n"

        func measure(_ name: String, _ avatars: [Avatar], warmup: Int, frames: Int,
                     pose: (Float) -> Void) async throws {
            var times: [Double] = []
            var steps = 0
            var active = 0
            for i in -warmup..<frames {
                pose(Float(i) / 60)
                guard let cb = queue.makeCommandBuffer() else {
                    throw BenchmarkError("Could not allocate a Metal command buffer for \(name) frame \(i).")
                }
                for avatar in avatars { avatar.renderer.advanceSimulation(commandBuffer: cb) }
                cb.commit()
                await cb.completed()
                if let error = cb.error { throw error }
                for avatar in avatars {
                    let trace = avatar.renderer.springBoneSolverTrace
                    if i >= 0 {
                        guard trace.count == 1, !trace[0].chains.isEmpty else {
                            throw BenchmarkError("Missing SpringBone trace for \(name) frame \(i). Check the model's springs.")
                        }
                        let ticks = trace[0].substepsExecuted
                        steps += ticks
                        if ticks > 0 { active += 1 }
                    }
                    avatar.renderer.clearSpringBoneSolverTrace()
                }
                if i >= 0 {
                    guard cb.gpuStartTime > 0, cb.gpuEndTime >= cb.gpuStartTime else {
                        throw BenchmarkError("No valid GPU timestamps for \(name) frame \(i). Run on a physical device.")
                    }
                    times.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6)
                }
            }
            times.sort()
            report += "\(name) frames=\(frames) active=\(active)/\(frames * avatars.count) steps=\(steps) "
            report += String(format: "p50=%.3f p95=%.3f µs\n", times[frames / 2], times[frames * 95 / 100])
        }

        for trial in 1...3 {
            report += "Trial \(trial)\n"
            try await measure("solo", [solo], warmup: 120, frames: 360) { t in
                solo.move([0.12 * sin(t * 4), 0.035 * sin(t * 11), 0])
            }
            try await measure("idle", [solo], warmup: 360, frames: 240) { _ in solo.move(.zero) }
            try await measure("crowd", crowd, warmup: 60, frames: 300) { t in
                for (index, avatar) in crowd.enumerated() {
                    let direction: Float = index.isMultiple(of: 2) ? 1 : -1
                    let x = direction * (t - 1.25 - Float(index / 6) * 1.25)
                    let z = Float(index / 2 % 3 - 1) * 1.1 + direction * 0.17
                    avatar.move([x, 0.03 * sin(t * 10 + Float(index)), z])
                }
                group.exchange()
            }
        }
        return report
    }
}
