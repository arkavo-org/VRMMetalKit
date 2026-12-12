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

/// Takes the hit out of the completion handler's thread.
final class HitBox: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: VRMSurfaceHit?
    var hit: VRMSurfaceHit? {
        get { lock.withLock { stored } }
        set { lock.withLock { stored = newValue } }
    }
}

enum Picking {
    static func hit(
        at pixel: SIMD2<Int>, renderer: VRMRenderer, viewport: VRMEditorViewport, capture: VRMFrameCapture
    ) throws -> VRMSurfaceHit? {
        let box = HitBox()
        viewport.requestHit(at: pixel) { box.hit = $0 }
        _ = try capture.capture([renderer], viewport: viewport)
        return box.hit
    }

    /// A point on the spring-driven strand that covers most of the picture, hair first.
    static func strand(
        of model: VRMModel, renderer: VRMRenderer, viewport: VRMEditorViewport, capture: VRMFrameCapture
    ) throws -> VRMSurfaceHit? {
        var strands: [Int: [VRMSurfaceHit]] = [:], hair: Set<Int> = []
        for y in stride(from: 8, to: capture.height, by: 24) {
            for x in stride(from: 8, to: capture.width, by: 24) {
                guard let hit = try hit(at: [x, y], renderer: renderer, viewport: viewport, capture: capture),
                      let spring = model.springs(moving: hit).first, spring.weight > 0.5 else { continue }
                strands[spring.spring, default: []].append(hit)
                let names = [hit.materialName, hit.meshName ?? "", spring.name ?? "", spring.jointNames.first ?? ""]
                if names.contains(where: { $0.localizedCaseInsensitiveContains("hair") }) { hair.insert(spring.spring) }
            }
        }
        let largest = strands.max {
            (hair.contains($0.key) ? 1 : 0, $0.value.count, $1.key) < (hair.contains($1.key) ? 1 : 0, $1.value.count, $0.key)
        }
        return largest.map { $0.value[$0.value.count / 2] }
    }
}

struct LayerDifference: Codable {
    var layer: VRMCaptureLayer
    var difference: VRMFrameDifference
}

/// Captures every layer of two avatars and measures how far apart they are.
func compareLayers(
    _ a: VRMRenderer, _ b: VRMRenderer, capture: VRMFrameCapture, names: (String, String), sheet: URL
) throws -> [LayerDifference] {
    var tiles: [(CGImage, String)] = [], results: [LayerDifference] = []
    for layer in VRMCaptureLayer.allCases {
        let left = try capture.capture([a], layer: layer), right = try capture.capture([b], layer: layer)
        guard let difference = VRMFrameDifference(left, right, threshold: 0),
              let leftImage = left.makeCGImage(), let rightImage = right.makeCGImage(),
              let map = Images.difference(left, right, gain: 32) else {
            throw ReviewError("The two captures of layer \(layer.rawValue) could not be compared.")
        }
        tiles += [
            (leftImage, "\(layer.rawValue): \(names.0)"), (rightImage, "\(layer.rawValue): \(names.1)"),
            (map, "difference x32: max \(difference.maximum), \(difference.differingPixels) px"),
        ]
        results.append(LayerDifference(layer: layer, difference: difference))
    }
    try Images.write(try Images.sheet(tiles, columns: 3), to: sheet)
    return results
}

/// The first usable editor workflow, start to finish.
enum Workflow {
    struct Report: Encodable {
        struct Hit: Encodable {
            var pixel: [Int]
            var mesh, node, material: String
            var meshIndex, primitive: Int
            var materialIndex: Int?
            var triangle: Int
            var barycentrics, worldPosition: [Float]
            var uv: [Float]?
            var influences: [String: Float]
            var springs: [String]
            var source: String?
        }
        var model: String
        var hit: Hit
        var editOutcome: String
        var editKeptModelAndGeometry: Bool
        var otherPreviewDifference, originalDifference: VRMFrameDifference
        var liveVersusReloadedExport: [String: [LayerDifference]]
        var largestJointDistanceMetres: Float
        var sourceFileUnchanged: Bool
    }

    static func run(_ source: URL, output: URL, pixel: SIMD2<Int>?, samples: Int, device: MTLDevice) async throws {
        let file = try Data(contentsOf: source)
        let config = Studio.config(samples: samples)
        let size = SIMD2(960, 720)
        let capture = try VRMFrameCapture(device: device, width: size.x, height: size.y, config: config)

        // One parsed source, three previews: the edited one, a second document, and an untouched original.
        let asset = try await VRMAsset.load(from: file, device: device)
        let edited = try asset.makeInstance(), second = try asset.makeInstance(), original = try asset.makeInstance()
        let live = Studio.renderer(edited.runtimeModel, device: device, config: config)
        let other = Studio.renderer(second.runtimeModel, device: device, config: config)
        let untouched = Studio.renderer(original.runtimeModel, device: device, config: config)
        let viewport = try VRMEditorViewport(device: device, colorPixelFormat: config.colorPixelFormat)
        let session = VRMPreviewSession(renderer: live, model: edited.runtimeModel, revision: 1, viewport: viewport)
        let camera = Studio.portrait(edited.runtimeModel)
        let motion = VRMReviewMotion.headTurn
        let reviews = try [live, other, untouched].map { try VRMSimulationReview(renderer: $0, motion: motion) }
        for renderer in [live, other, untouched] { camera.apply(to: renderer, viewport: size) }
        let otherBefore = try capture.capture([other]), originalBefore = try capture.capture([untouched])

        // Click the hair: the given pixel, or the middle of the most visible springing strand.
        let model = edited.runtimeModel
        func pick(_ pixel: SIMD2<Int>) throws -> VRMSurfaceHit? {
            try Picking.hit(at: pixel, renderer: live, viewport: viewport, capture: capture)
        }
        let found = try pixel.map(pick) ?? Picking.strand(of: model, renderer: live, viewport: viewport, capture: capture)
        guard let first = found, let material = first.material else {
            throw ReviewError(pixel == nil
                ? "No spring-driven hair is visible. Pass --pixel X,Y to choose a surface."
                : "Nothing is drawn at that pixel. Choose another with --pixel X,Y.")
        }
        // A host maps triangles to its own objects; a range around the hit stands in for a recipe lock.
        viewport.setSourceMap(VRMSurfaceSourceMap(entries: [
            .init(mesh: first.mesh, primitive: first.primitive, source: "host:hair"),
        ]), for: model)
        guard let hit = try pick(first.pixel) else { throw ReviewError("The picked strand was gone in the next frame.") }
        let springs = model.springs(moving: hit)
        viewport.overlay.selection = VRMSurfaceSelection(hit)
        viewport.overlay.options = [.selectionOutline, .springPaths]
        try Images.write(try Images.labelled(
            try capture.capture([live], viewport: viewport),
            "picked \(hit.materialName), triangle \(hit.triangle), spring \(springs.first?.name ?? "none")"),
            to: output.appending(path: "workflow-1-picked.png"))
        viewport.overlay.options = []

        // Change its appearance while the head turn is under way.
        reviews[0].seek(to: 20)
        let revisionBefore = model.revision
        let base = SIMD4<Float>(0.45, 0.7, 1, 1), shade = SIMD3<Float>(0.3, 0.45, 0.9)
        let outcome = try session.update(revision: 2) { editor in
            editor.mutateMaterial(at: material) {
                $0.baseColorFactor = SIMD4(base.x, base.y, base.z, $0.baseColorFactor.w)
                $0.mtoon?.shadeColorFactor = shade
            }
        }
        let alpha = model.materials[material].baseColorFactor.w
        let kept = session.model === model && model.revision.geometry == revisionBefore.geometry
            && model.revision.topology == revisionBefore.topology && reviews[0].frame == 20

        // Export, reload, and scrub both through the same head turn.
        let exported = try GLBPatch.retint(
            file, material: material, base: [Double(base.x), Double(base.y), Double(base.z), Double(alpha)],
            shade: [shade.x, shade.y, shade.z].map(Double.init))
        let exportURL = output.appending(path: "workflow-export.vrm")
        try exported.write(to: exportURL)
        let reloadedModel = try await VRMModel.load(from: exportURL, device: device)
        let reloaded = Studio.renderer(reloadedModel, device: device, config: config)
        let reloadedReview = try VRMSimulationReview(renderer: reloaded, motion: motion)
        camera.apply(to: reloaded, viewport: size)
        var comparisons: [String: [LayerDifference]] = [:], largest: Float = 0
        for frame in [90, 30, 0, 60] {
            reviews[0].seek(to: frame)
            reloadedReview.seek(to: frame)
            for (a, b) in zip(model.nodes, reloadedModel.nodes) { largest = max(largest, simd_distance(a.worldPosition, b.worldPosition)) }
            comparisons["frame \(frame)"] = try compareLayers(
                live, reloaded, capture: capture, names: ("live edit", "reloaded export"),
                sheet: output.appending(path: "workflow-compare-frame-\(frame).png"))
        }

        guard let otherDifference = VRMFrameDifference(otherBefore, try capture.capture([other]), threshold: 0),
              let originalDifference = VRMFrameDifference(originalBefore, try capture.capture([untouched]), threshold: 0) else {
            throw ReviewError("The other previews could not be compared.")
        }
        reviews[0].seek(to: 30)
        let tiles = try [(live, "edited preview, frame 30"), (other, "second preview"), (untouched, "original")].map {
            renderer, label -> (CGImage, String) in
            guard let image = try capture.capture([renderer]).makeCGImage() else { throw ReviewError("Capture failed.") }
            return (image, label)
        }
        try Images.write(try Images.sheet(tiles, columns: 3), to: output.appending(path: "workflow-2-isolation.png"))

        let report = Report(
            model: source.lastPathComponent,
            hit: .init(
                pixel: [hit.pixel.x, hit.pixel.y], mesh: hit.meshName ?? "", node: hit.nodeName ?? "",
                material: hit.materialName, meshIndex: hit.mesh, primitive: hit.primitive, materialIndex: hit.material,
                triangle: hit.triangle, barycentrics: [hit.barycentrics.x, hit.barycentrics.y, hit.barycentrics.z],
                worldPosition: [hit.worldPosition.x, hit.worldPosition.y, hit.worldPosition.z],
                uv: hit.uv.map { [$0.x, $0.y] },
                influences: Dictionary(hit.influences.map { ($0.nodeName ?? "node \($0.node)", $0.weight) }, uniquingKeysWith: +),
                springs: springs.map { "\($0.name ?? "spring \($0.spring)") (\(Int(($0.weight * 100).rounded()))%): \($0.jointNames.joined(separator: " > "))" },
                source: hit.source?.source),
            editOutcome: "\(outcome)", editKeptModelAndGeometry: kept,
            otherPreviewDifference: otherDifference, originalDifference: originalDifference,
            liveVersusReloadedExport: comparisons, largestJointDistanceMetres: largest,
            sourceFileUnchanged: try Data(contentsOf: source) == file)
        try writeJSON(report, to: output.appending(path: "workflow.json"))

        print("Picked   \(hit.meshName ?? "?") / primitive \(hit.primitive) / \(hit.materialName), triangle \(hit.triangle) at pixel \(hit.pixel.x),\(hit.pixel.y)")
        print("Skin     " + hit.influences.map { "\($0.nodeName ?? "node \($0.node)") \(String(format: "%.2f", $0.weight))" }.joined(separator: ", "))
        print("Springs  " + (report.hit.springs.isEmpty ? "none" : report.hit.springs.joined(separator: "; ")))
        print("Edit     \(outcome), model and geometry kept: \(kept)")
        print("Others   second preview max difference \(otherDifference.maximum), original \(originalDifference.maximum), source file unchanged: \(report.sourceFileUnchanged)")
        for (frame, layers) in comparisons.sorted(by: { $0.key < $1.key }) {
            let worst = layers.max { $0.difference.maximum < $1.difference.maximum }!
            let beauty = layers.first { $0.layer == .beauty }!.difference
            print("Reload   \(frame): beauty max \(beauty.maximum), \(beauty.differingPixels) px; worst layer \(worst.layer.rawValue) max \(worst.difference.maximum), \(worst.difference.differingPixels) px")
        }
        print(String(format: "Joints   largest live/reloaded distance %.2e m", largest))
    }
}
