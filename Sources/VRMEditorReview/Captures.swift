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
import CoreGraphics
import Foundation
import Metal
import VRMMetalKit
import simd

/// Labelled stills: orthographic views, inspection overlays and shading layers.
enum Captures {
    static func run(_ source: URL, output: URL, samples: Int, device: MTLDevice) async throws {
        let config = Studio.config(samples: samples)
        let model = try await VRMModel.load(from: source, device: device)
        let renderer = Studio.renderer(model, device: device, config: config)
        let viewport = try VRMEditorViewport(device: device, colorPixelFormat: config.colorPixelFormat)
        let overlay = viewport.overlay
        // Settles the strands in the relaxed pose.
        _ = try VRMSimulationReview(renderer: renderer, motion: .stillness)

        let tall = SIMD2(640, 960)
        let full = try VRMFrameCapture(device: device, width: tall.x, height: tall.y, config: config)
        var tiles: [(CGImage, String)] = []
        overlay.options = [.floor]
        for view in VRMReviewCamera.View.allCases {
            let camera = VRMReviewCamera.framing(model, view)
            camera.apply(to: renderer, viewport: tall)
            let scale = String(format: "%.3f mm/px", camera.metresPerPixel(viewport: tall) * 1000)
            tiles.append((try image(full.capture([renderer], viewport: viewport)), "\(view.rawValue), orthographic, \(scale)"))
        }
        try Images.write(try Images.sheet(tiles, columns: 4), to: output.appending(path: "views.png"))

        let side = SIMD2(720, 720)
        let close = try VRMFrameCapture(device: device, width: side.x, height: side.y, config: config)
        Studio.portrait(model).apply(to: renderer, viewport: side)
        overlay.options = []
        guard let hit = try Picking.strand(of: model, renderer: renderer, viewport: viewport, capture: close) else {
            throw ReviewError("No spring-driven surface is visible in the portrait view.")
        }
        overlay.selection = VRMSurfaceSelection(hit)
        overlay.weightNode = hit.influences.first?.node
        overlay.normalLength = 0.006
        tiles = []
        for (options, label) in [
            ([], "beauty"), (.selectionOutline, "selection outline: \(hit.materialName)"), (.normals, "normals"), (.uvs, "UVs"),
            (.weights, "weights of \(hit.influences.first?.nodeName ?? "?")"), ([.boneAxes, .pivots], "bone axes and pivots"),
            (.colliders, "colliders"), (.springPaths, "spring paths"),
        ] as [(VRMInspectionOptions, String)] {
            overlay.options = options
            tiles.append((try image(close.capture([renderer], viewport: viewport)), label))
        }
        try Images.write(try Images.sheet(tiles, columns: 4), to: output.appending(path: "overlays.png"))

        overlay.options = []
        tiles = try VRMCaptureLayer.allCases.map { (try image(close.capture([renderer], layer: $0)), $0.rawValue) }
        try Images.write(try Images.sheet(tiles, columns: 4), to: output.appending(path: "layers.png"))
        print("Wrote views.png, overlays.png and layers.png to \(output.path)")
    }

    static func image(_ frame: VRMCapturedFrame) throws -> CGImage {
        guard let image = frame.makeCGImage() else { throw ReviewError("Could not wrap a captured frame as an image.") }
        return image
    }

    /// A head turn filmed from the front and from behind.
    static func movie(_ source: URL, output: URL, motion: VRMReviewMotion, samples: Int, device: MTLDevice) async throws {
        let config = Studio.config(samples: samples)
        let model = try await VRMModel.load(from: source, device: device)
        let renderer = Studio.renderer(model, device: device, config: config)
        let viewport = try VRMEditorViewport(device: device, colorPixelFormat: config.colorPixelFormat)
        let size = SIMD2(640, 720)
        let capture = try VRMFrameCapture(device: device, width: size.x, height: size.y, config: config)
        let review = try VRMSimulationReview(renderer: renderer, motion: motion)
        // Wide enough for the hop and for long hair.
        let front = Studio.portrait(model, side: 0.95), rear = Studio.portrait(model, direction: [0, 0, -1], side: 0.95)
        let url = output.appending(path: "\(motion.name).mp4")
        let movie = try Movie(url: url, width: size.x * 3, height: size.y + 34)
        while true {
            front.apply(to: renderer, viewport: size)
            viewport.overlay.options = []
            let beauty = try image(capture.capture([renderer]))
            viewport.overlay.options = [.springPaths, .colliders]
            let springs = try image(capture.capture([renderer], viewport: viewport))
            rear.apply(to: renderer, viewport: size)
            let behind = try image(capture.capture([renderer]))
            try await movie.append(try Images.sheet([
                (beauty, "\(motion.name), frame \(review.frame)"), (springs, "spring paths and colliders"), (behind, "rear"),
            ], columns: 3))
            if review.frame >= review.lastFrame { break }
            review.step()
        }
        try await movie.finish()
        print("Wrote \(url.path)")
    }
}

/// Runs the standard motions with the authored springs and with runtime fixes.
enum SimulationReport {
    struct Summary: Encodable {
        struct Motion: Encodable {
            var name: String
            var frames: Int
            var repeatable: Bool
            var largestJointDistanceMetres: Float
            var authored, runtimeFixes: [VRMSimulationFinding]
        }
        var model: String
        var timestep: Double
        var warmupSteps: Int
        var joints, authoredColliders, synthesizedColliders: Int
        var tolerances: VRMSimulationTolerances
        var motions: [Motion]
    }

    static func run(_ source: URL, output: URL, recordings: Bool, device: MTLDevice) async throws {
        let model = try await VRMModel.load(from: source, device: device)
        let renderer = Studio.renderer(model, device: device, config: Studio.config(samples: 1))
        let camera = Studio.portrait(model)
        var motions: [Summary.Motion] = [], last: VRMSimulationComparison?, tolerances = VRMSimulationTolerances()
        let name = source.deletingPathExtension().lastPathComponent
        for motion in VRMReviewMotion.standard {
            let review = try VRMSimulationReview(renderer: renderer, motion: motion)
            review.camera = camera
            tolerances = review.tolerances
            let comparison = try review.compare()
            let repeated = try review.record(variant: .runtimeFixes)
            let repeatable = repeated.frames == comparison.runtimeFixes.frames
            motions.append(.init(
                name: motion.name, frames: comparison.authored.frames.count, repeatable: repeatable,
                largestJointDistanceMetres: comparison.largestJointDistance,
                authored: comparison.authored.findings, runtimeFixes: comparison.runtimeFixes.findings))
            print("\(name) \(motion.name): repeatable \(repeatable), authored \(describe(comparison.authored.findings)), runtime fixes \(describe(comparison.runtimeFixes.findings)), largest joint distance \(String(format: "%.1f mm", comparison.largestJointDistance * 1000))")
            if recordings {
                try writeJSON(comparison, to: output.appending(path: "\(name)-\(motion.name)-recording.json"))
            }
            last = comparison
        }
        guard let last else { return }
        try writeJSON(Summary(
            model: source.lastPathComponent, timestep: last.authored.timestep, warmupSteps: last.authored.warmupSteps,
            joints: last.authored.joints.count, authoredColliders: last.authored.authoredColliders,
            synthesizedColliders: last.runtimeFixes.synthesizedColliders, tolerances: tolerances, motions: motions),
            to: output.appending(path: "\(name)-simulation.json"))
    }

    private static func describe(_ findings: [VRMSimulationFinding]) -> String {
        guard !findings.isEmpty else { return "clean" }
        return Dictionary(grouping: findings) { "\($0.kind.rawValue)/\($0.cause.rawValue)" }
            .sorted { $0.key < $1.key }.map { "\($0.value.count) \($0.key)" }.joined(separator: ", ")
    }
}

/// Compares a preview built from memory with the same file loaded from disk.
enum Parity {
    struct Report: Encodable {
        var model, reference: String
        var samples: Int
        var views: [String: [LayerDifference]]
    }

    /// - Parameter reference: A file to compare against; the model itself when `nil`.
    static func run(_ source: URL, reference: URL?, output: URL, samples: Int, device: MTLDevice) async throws {
        let config = Studio.config(samples: samples)
        let file = try Data(contentsOf: source)
        let (document, binary) = try GLTFParser().parse(data: file)
        // The pixels an authoring host would hand over, taken from the file's own images.
        let textures = try await TexturePixels.read(document: document, binary: binary, device: device)
        let direct = try await VRMModel.load(
            document: document, binaryData: binary, device: device, options: VRMLoadingOptions(preloadedTextures: textures))
        let reloaded = try await VRMModel.load(from: reference ?? source, device: device)
        let renderers = [direct, reloaded].map { Studio.renderer($0, device: device, config: config) }
        for renderer in renderers { _ = try VRMSimulationReview(renderer: renderer, motion: .stillness) }
        let size = SIMD2(720, 720)
        let capture = try VRMFrameCapture(device: device, width: size.x, height: size.y, config: config)
        var views: [String: [LayerDifference]] = [:]
        for (name, camera) in [
            ("face", Studio.portrait(direct, side: 0.3)), ("body", VRMReviewCamera.framing(direct, .front)),
        ] {
            for renderer in renderers { camera.apply(to: renderer, viewport: size) }
            let layers = try compareLayers(
                renderers[0], renderers[1], capture: capture, names: ("direct preview", "reloaded file"),
                sheet: output.appending(path: "parity-\(name).png"))
            views[name] = layers
            for layer in layers {
                print("\(name) \(layer.layer.rawValue): max \(layer.difference.maximum), \(layer.difference.differingPixels) px differ")
            }
        }
        try writeJSON(Report(
            model: source.lastPathComponent, reference: (reference ?? source).lastPathComponent, samples: samples, views: views),
            to: output.appending(path: "parity.json"))
        let same = views.values.allSatisfy { $0.allSatisfy { $0.difference.maximum == 0 } }
        print(same ? "Every layer is byte-identical." : "The layers differ; see parity-face.png and parity-body.png.")
    }
}
