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

let usage = """
VRMEditorReview: exercises the editor viewport services on one avatar.

Usage: VRMEditorReview <command> <model.vrm> [options]

Commands
  workflow   Pick hair, tint it, scrub a head turn, compare with a reloaded export (VRM 1.0)
  captures   Orthographic views, inspection overlays and shading layers
  movie      Film a motion from the front, with springs, and from behind
  review     Run the standard motions with authored springs and with runtime fixes
  parity     Compare a preview built in memory with the loaded file, layer by layer
  benchmark  Frame time, edit latency and memory at 1920x1080

Options
  --out DIR          Output folder (default: ./editor-review)
  --samples N        MSAA samples: 1, 2 or 4 (default: 4)
  --pixel X,Y        workflow: pixel to pick in the 960x720 view
  --motion NAME      movie: \(VRMReviewMotion.standard.map(\.name).joined(separator: ", ")) (default: head-turn)
  --against FILE     parity: compare with this file instead of the model itself
  --edits N          benchmark: tint edits to time (default: 600)
  --recordings       review: also write every frame's joints
"""

func run() async throws {
    var arguments = Array(CommandLine.arguments.dropFirst())
    if arguments.isEmpty || arguments.contains("--help") || arguments.contains("-h") {
        print(usage)
        return
    }
    func option(_ name: String) throws -> String? {
        guard let index = arguments.firstIndex(of: name) else { return nil }
        guard index + 1 < arguments.count else { throw ReviewError("\(name) needs a value. Run with --help for usage.") }
        defer { arguments.removeSubrange(index...index + 1) }
        return arguments[index + 1]
    }
    func number(_ name: String, default value: Int, allowed: ClosedRange<Int>) throws -> Int {
        guard let text = try option(name) else { return value }
        guard let number = Int(text), allowed.contains(number) else {
            throw ReviewError("\(name) must be between \(allowed.lowerBound) and \(allowed.upperBound), not '\(text)'.")
        }
        return number
    }
    let output = URL(fileURLWithPath: try option("--out") ?? "editor-review", isDirectory: true)
    let samples = try number("--samples", default: 4, allowed: 1...4)
    let edits = try number("--edits", default: 600, allowed: 1...100_000)
    let against = try option("--against").map { URL(fileURLWithPath: $0) }
    let pixel = try option("--pixel").map { text -> SIMD2<Int> in
        let parts = text.split(separator: ",").compactMap { Int($0) }
        guard parts.count == 2, (0..<960).contains(parts[0]), (0..<720).contains(parts[1]) else {
            throw ReviewError("--pixel must be X,Y inside 960x720, not '\(text)'.")
        }
        return SIMD2(parts[0], parts[1])
    }
    let motionName = try option("--motion") ?? "head-turn"
    guard let motion = VRMReviewMotion.standard.first(where: { $0.name == motionName }) else {
        throw ReviewError("There is no motion named '\(motionName)'. Run with --help for the list.")
    }
    let recordings = arguments.contains("--recordings")
    arguments.removeAll { $0 == "--recordings" }
    guard arguments.count == 2 else {
        throw ReviewError("Expected a command and a model, got: \(arguments.joined(separator: " ")). Run with --help for usage.")
    }
    guard let device = MTLCreateSystemDefaultDevice() else { throw ReviewError("This Mac has no usable Metal device.") }
    guard device.supportsTextureSampleCount(samples) else { throw ReviewError("\(device.name) does not support \(samples) samples.") }
    let source = URL(fileURLWithPath: arguments[1])
    guard FileManager.default.fileExists(atPath: source.path) else { throw ReviewError("No file at \(source.path).") }
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

    switch arguments[0] {
    case "workflow": try await Workflow.run(source, output: output, pixel: pixel, samples: samples, device: device)
    case "captures": try await Captures.run(source, output: output, samples: samples, device: device)
    case "movie": try await Captures.movie(source, output: output, motion: motion, samples: samples, device: device)
    case "review": try await SimulationReport.run(source, output: output, recordings: recordings, device: device)
    case "parity": try await Parity.run(source, reference: against, output: output, samples: samples, device: device)
    case "benchmark": try await Benchmark.run(source, output: output, samples: samples, edits: edits, device: device)
    default: throw ReviewError("Unknown command '\(arguments[0])'. Run with --help for the list.")
    }
}

do {
    try await run()
} catch {
    FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
    exit(1)
}
