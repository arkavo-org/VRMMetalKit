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
import VRMAuthorKit
import VRMMetalKit
import simd

// Runs the editor's first workflow on a starter avatar: pick hair, recolour it, reshape it,
// then compare the live preview with the exported bytes.

struct Failure: LocalizedError {
    let errorDescription: String?
    init(_ text: String) { errorDescription = text }
}

func light(_ renderer: VRMRenderer) {
    renderer.setLight(0, direction: [0.25, -0.35, -0.9], color: [1, 0.98, 0.95], intensity: 1)
    renderer.disableLight(1)
    renderer.disableLight(2)
    renderer.setAmbientColor([0.2, 0.2, 0.2])
    renderer.setLightNormalizationMode(.radiometric)
}

func run() async throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw Failure("This Mac has no usable Metal device.") }
    let output = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ?? "editor-host", isDirectory: true)
    try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
    var config = RendererConfig(synchronousSpringBone: true)
    config.sampleCount = 4
    config.alphaToCoverageForMASK = true

    let compiler = AvatarCompileSession(defaultOptions: .preview(maxTextureSize: 1024))
    var recipe = try NativeAnimeStarters.starterRecipe(base: .female, registry: .standard())
    let document = try await PreviewDocument(recipe: recipe, compiler: compiler, device: device, config: config)
    let (session, viewport, renderer) = (document.session, document.viewport, document.renderer)
    light(renderer)
    let size = SIMD2(720, 720)
    let capture = try VRMFrameCapture(device: device, width: size.x, height: size.y, config: config)
    var camera = VRMReviewCamera.framing(session.model, .front)
    camera.target.y += camera.height * 0.32
    camera.height *= 0.4
    camera.apply(to: renderer, viewport: size)
    _ = try VRMSimulationReview(renderer: renderer, motion: .headTurn)

    // A real host calls prepareFrame() and viewport.draw(_:) from its display link.
    func frame(_ name: String) throws -> VRMCapturedFrame {
        session.prepareFrame()
        let frame = try capture.capture([renderer], viewport: viewport)
        try frame.writePNG(to: output.appending(path: "\(name).png"))
        guard let drawn = frame.drawn.first else { throw Failure("Nothing was drawn.") }
        print("\(name): drew host revision \(session.hostRevision(of: drawn).map(String.init) ?? "?")")
        return frame
    }

    // Pick: scan for the hair a pointer would land on.
    var picked: VRMSurfaceHit?
    search: for y in stride(from: 40, to: size.y, by: 24) {
        for x in stride(from: 40, to: size.x, by: 24) {
            viewport.requestHit(at: [x, y])
            _ = try capture.capture([renderer], viewport: viewport)
            if let hit = viewport.latestHit, hit.source?.source.contains("hair") == true {
                picked = hit
                break search
            }
        }
    }
    guard let hit = picked, let source = hit.source?.source else { throw Failure("No hair is visible.") }
    viewport.overlay.selection = VRMSurfaceSelection(hit)
    viewport.overlay.options = .selectionOutline
    _ = try frame("1-picked")
    print("  recipe material \(source), triangle \(hit.triangle), springs: \(session.model.springs(moving: hit).map { $0.name ?? "?" })")
    viewport.overlay.options = []

    // Colour drag: each step changes one material factor and compiles nothing.
    let package = try compiler.previewPackage(recipe)
    for step in 2...31 as ClosedRange<UInt64> {
        let warmth = Float(step) / 31
        _ = try document.drag(material: source, tint: [1, 1 - 0.4 * warmth, 1 - 0.6 * warmth, 1], in: package, revision: step)
        session.prepareFrame()
        _ = try capture.capture([renderer], viewport: viewport)
    }
    _ = try frame("1b-dragged")
    print("  \(session.statistics)")

    // Colour change in the recipe: same structure, so the live model is patched.
    recipe.hair[0].texture.baseColour = Colour(rgba: [0.15, 0.45, 0.90, 1])
    recipe.hair[0].texture.tipColour = Colour(rgba: [0.35, 0.70, 1.00, 1])
    print("recolour: \(try await document.apply(recipe, revision: 32))")
    _ = try frame("2-recoloured")

    // New hair preset: the session patches it if the node, mesh and material layout still
    // matches, and otherwise swaps in the new model at the next prepareFrame().
    recipe.hair[0].preset = "long-v1"
    print("reshape: \(try await document.apply(recipe, revision: 33))")
    _ = try frame("3-reshaped")

    // A build that finishes late does not replace a newer one.
    print("late revision 32: \(try await document.apply(recipe, revision: 32))")

    // The written file, compiled with the same options, loaded as any viewer would.
    let file = try compiler.previewGLB(recipe).data
    let reloaded = VRMRenderer(device: device, config: config)
    reloaded.enableSpringBone = true
    reloaded.loadModel(try await VRMModel.load(from: file, device: device))
    light(reloaded)
    camera.apply(to: reloaded, viewport: size)
    let reviews = try [renderer, reloaded].map { try VRMSimulationReview(renderer: $0, motion: .headTurn) }
    for target in [0, 30, 90] {
        for review in reviews { review.seek(to: target) }
        let live = try capture.capture([renderer]), fresh = try capture.capture([reloaded])
        guard let difference = VRMFrameDifference(live, fresh, threshold: 0) else { throw Failure("Sizes differ.") }
        if target == 30 {
            try live.writePNG(to: output.appending(path: "4-live-frame-30.png"))
            try fresh.writePNG(to: output.appending(path: "4-reloaded-frame-30.png"))
        }
        print("live against reloaded file, head turn frame \(target): max \(difference.maximum), \(difference.differingPixels) pixels")
    }
}

do {
    try await run()
} catch {
    FileHandle.standardError.write(Data("error: \(error.localizedDescription)\n".utf8))
    exit(1)
}
