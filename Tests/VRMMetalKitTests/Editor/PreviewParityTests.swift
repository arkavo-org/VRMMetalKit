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
import Metal
import XCTest
import simd
@testable import VRMMetalKit

/// The live preview must look like the exported file will.
@MainActor
final class PreviewParityTests: XCTestCase {
    private var device: MTLDevice!

    override func setUp() async throws { device = try EditorFixture.device() }

    private func renderer(_ model: VRMModel, samples: Int, format: MTLPixelFormat) -> VRMRenderer {
        var config = RendererConfig(synchronousSpringBone: true)
        config.sampleCount = samples
        config.alphaToCoverageForMASK = samples > 1
        config.colorPixelFormat = format
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.setLight(0, direction: [0.3, -0.4, -0.85], color: [1, 0.97, 0.92], intensity: 1)
        renderer.setLight(1, direction: [-0.6, 0, -0.5], color: [0.5, 0.6, 0.9], intensity: 0.4)
        renderer.disableLight(2)
        renderer.setAmbientColor([0.15, 0.15, 0.18])
        return renderer
    }

    private func captures(
        _ model: VRMModel, samples: Int = 1, format: MTLPixelFormat = .bgra8Unorm, layers: [VRMCaptureLayer] = VRMCaptureLayer.allCases,
        height: Float = 1.1
    ) throws -> [VRMCaptureLayer: VRMCapturedFrame] {
        let renderer = renderer(model, samples: samples, format: format)
        VRMReviewCamera(target: [0, 1.2, 0], direction: [0.12, 0.05, 1], height: height).apply(to: renderer, viewport: [640, 384])
        let capture = try VRMFrameCapture(device: device, width: 640, height: 384, config: renderer.config)
        return try Dictionary(uniqueKeysWithValues: layers.map { ($0, try capture.capture([renderer], layer: $0)) })
    }

    /// Compares a live preview with the same avatar reloaded from its file.
    private func assertEqual(
        _ a: [VRMCaptureLayer: VRMCapturedFrame], _ b: [VRMCaptureLayer: VRMCapturedFrame],
        _ message: String = "", file: StaticString = #filePath, line: UInt = #line
    ) throws {
        for (layer, frame) in a {
            let reloaded = try XCTUnwrap(b[layer])
            let difference = try XCTUnwrap(VRMFrameDifference(frame, reloaded, threshold: 0))
            let label = "\(message) \(layer.rawValue)"
            var details = ""
            if difference.maximum > 0 {
                details = try attachMismatch(frame, reloaded, label: label, maximum: difference.maximum)
            }
            XCTAssertEqual(difference.maximum, 0, "\(label): \(difference)\(details)", file: file, line: line)
        }
    }

    /// Save the compared frames without drawing again. The mask shows every
    /// changed RGB pixel in white, including one-level differences.
    private func attachMismatch(
        _ preview: VRMCapturedFrame, _ reloaded: VRMCapturedFrame, label: String, maximum: Int
    ) throws -> String {
        let width = preview.width
        func attach(_ pixels: [UInt8], _ name: String) throws {
            let image = ParityAvatar.Image(name: name, width: width, height: preview.height, rgba: Data(pixels))
            let attachment = XCTAttachment(data: try ParityAvatar.png(image), uniformTypeIdentifier: "public.png")
            attachment.name = "\(label) \(name).png"
            attachment.lifetime = .keepAlways
            add(attachment)
        }

        var mask = [UInt8](repeating: 255, count: preview.rgba.count)
        var peak = ""
        for offset in stride(from: 0, to: mask.count, by: 4) {
            let rgb = offset..<(offset + 3)
            let delta = rgb.reduce(0) { max($0, abs(Int(preview.rgba[$1]) - Int(reloaded.rgba[$1]))) }
            if delta == 0 {
                for channel in rgb { mask[channel] = 0 }
            } else if delta == maximum && peak.isEmpty {
                let pixel = offset / 4
                peak = " Peak at (\(pixel % width), \(pixel / width)) on \(device.name)." +
                    " Preview RGB \(preview.rgba[rgb]), reloaded RGB \(reloaded.rgba[rgb])."
            }
        }
        try attach(preview.rgba, "preview")
        try attach(reloaded.rgba, "reloaded")
        try attach(mask, "changed-pixels")
        return peak
    }

    func testCosmeticLayerPreservesStraightAlpha() throws {
        let image = ParityAvatar.Image(name: "edge", width: 2, height: 1, rgba: Data([230, 17, 48, 0, 5, 201, 31, 3]))
        let texture = try VRMTextureLayerStack.makeTexture(from: ParityAvatar.png(image), device: device)
        var pixels = [UInt8](repeating: 0, count: 8)
        texture.getBytes(&pixels, bytesPerRow: 8, from: MTLRegionMake2D(0, 0, 2, 1), mipmapLevel: 0)
        XCTAssertEqual(pixels, Array(image.rgba))
    }

    func testEveryFeatureOfTheFixtureIsVisible() async throws {
        let plain = try captures(try await ParityAvatar().reload(device))
        let beauty = try XCTUnwrap(plain[.beauty])
        for layer in VRMCaptureLayer.allCases where layer != .beauty {
            let difference = try XCTUnwrap(VRMFrameDifference(beauty, try XCTUnwrap(plain[layer])))
            XCTAssertGreaterThan(difference.differingPixels, 300, layer.rawValue)
        }
        // Each edited setting changes the picture, so a missed one cannot pass for parity.
        for (name, change) in [
            ("tint", { $0.tint = ParityAvatar.Look.edited.tint }), ("shade", { $0.shade = ParityAvatar.Look.edited.shade }),
            ("toony", { $0.toony = 0.95 }), ("rim", { $0.rim = [0.8, 0.1, 0.1] }), ("outline", { $0.outlineWidth = 0.02 }),
            ("cutoff", { $0.cutoff = 0.3 }), ("pattern", { $0.pattern = [40, 200, 160] }), ("mode", { $0.maskAlphaMode = "BLEND" }),
        ] as [(String, (inout ParityAvatar.Look) -> Void)] {
            var look = ParityAvatar.Look()
            change(&look)
            let changed = try captures(try await ParityAvatar(look).reload(device), layers: [.beauty])
            XCTAssertGreaterThan(
                try XCTUnwrap(VRMFrameDifference(beauty, try XCTUnwrap(changed[.beauty]), threshold: 4)).differingPixels, 50, name)
        }
    }

    func testCaptureRejectsTargetsItCannotRead() {
        var config = RendererConfig()
        config.colorPixelFormat = .rgba16Float
        XCTAssertThrowsError(try VRMFrameCapture(device: device, width: 8, height: 8, config: config))
        config.colorPixelFormat = .bgra8Unorm
        XCTAssertThrowsError(try VRMFrameCapture(device: device, width: 0, height: 8, config: config))
        XCTAssertNoThrow(try VRMFrameCapture(device: device, width: 8, height: 8, config: config))
    }

    func testDirectPreviewMatchesTheReloadedFile() async throws {
        let avatar = try ParityAvatar()
        let control = try ParityAvatar(.edited)
        for (samples, format) in [(1, MTLPixelFormat.bgra8Unorm), (4, .bgra8Unorm), (4, .bgra8Unorm_srgb)] {
            // Warm the shared MToon pipelines with a visibly different avatar.
            // Both sides of the equality check still start with fresh models and renderers.
            let reference = try captures(
                try await control.reload(device), samples: samples, format: format, layers: [.beauty, .surfacesOnly])
            let preview = try captures(try await avatar.direct(device), samples: samples, format: format)
            let reloaded = try captures(try await avatar.reload(device), samples: samples, format: format)
            let label = "\(samples)x \(format.rawValue)"
            try assertEqual(preview, reloaded, label)
            for (layer, frame) in reference {
                let difference = try XCTUnwrap(VRMFrameDifference(frame, try XCTUnwrap(preview[layer]), threshold: 4))
                XCTAssertGreaterThan(difference.differingPixels, 300, "\(label) \(layer.rawValue) must show the edited look")
            }
        }
    }

    private func applyEditedLook(to model: VRMModel, _ look: ParityAvatar.Look, pixels: ParityAvatar) throws {
        try model.editAtomically { editor in
            for name in ["Skin", "Matcap", "Rim", "Outline", "Mask", "HairBlend"] {
                editor.mutateMaterial(at: ParityAvatar.material(name)) {
                    $0.baseColorFactor = SIMD4(look.tint.map(Float.init))
                }
            }
            for index in ParityAvatar.materials.indices {
                editor.mutateMaterial(at: index) {
                    $0.mtoon?.shadeColorFactor = SIMD3(look.shade.map(Float.init))
                    $0.mtoon?.shadingToonyFactor = Float(look.toony)
                }
            }
            editor.mutateMaterial(at: ParityAvatar.material("Rim")) { $0.mtoon?.parametricRimColorFactor = SIMD3(look.rim.map(Float.init)) }
            editor.mutateMaterial(at: ParityAvatar.material("Outline")) { $0.mtoon?.outlineWidthFactor = Float(look.outlineWidth) }
            editor.mutateMaterial(at: ParityAvatar.material("Mask")) { $0.alphaCutoff = Float(look.cutoff) }
            let base = pixels.images[ParityAvatar.base]
            try editor.replaceTexturePixels(at: ParityAvatar.base, rgba8Data: base.rgba, width: base.width, height: base.height)
        }
    }

    func testLiveEditsMatchTheReloadedExport() async throws {
        let edited = try ParityAvatar(.edited)
        for samples in [1, 4] {
            let live = try await ParityAvatar().direct(device)
            let before = live.revision
            _ = try captures(live, samples: samples, layers: [.beauty])
            try applyEditedLook(to: live, .edited, pixels: edited)
            XCTAssertEqual(live.revision.geometry, before.geometry)
            try assertEqual(captures(live, samples: samples), captures(try await edited.reload(device), samples: samples), "\(samples)x")
        }
    }

    /// Changing a material's alpha mode changes how its texture's mip levels must be built.
    func testLiveAlphaModeSwitchMatchesTheReloadedExport() async throws {
        var opaque = ParityAvatar.Look()
        opaque.maskAlphaMode = "OPAQUE"
        for mode in [VRMAlphaMode.mask, .blend] {
            var look = opaque
            look.maskAlphaMode = mode.rawValue
            let target = try ParityAvatar(look)
            let live = try await ParityAvatar(opaque).direct(device)
            try live.editAtomically { editor in
                editor.mutateMaterial(at: ParityAvatar.material("Mask")) { $0.alphaMode = mode }
            }
            let reloaded = try await target.reload(device)
            try assertEqual(captures(live), captures(reloaded), mode.rawValue)
            // Far enough away that the texture is minified.
            try assertEqual(captures(live, height: 5), captures(reloaded, height: 5), "\(mode.rawValue) far")
        }
    }

    func testSingleSampleQuadDerivativePreservationPolicyAndParity() async throws {
        XCTAssertTrue(VRMRenderer.requiresDeterministicSingleSampleQuads(deviceName: "Apple Paravirtual device", isSimulator: false))
        XCTAssertTrue(VRMRenderer.requiresDeterministicSingleSampleQuads(deviceName: "Apple iOS simulator GPU", isSimulator: true))
        XCTAssertFalse(VRMRenderer.requiresDeterministicSingleSampleQuads(deviceName: "Apple M4 Max", isSimulator: false))
        XCTAssertFalse(VRMRenderer.requiresDeterministicSingleSampleQuads(deviceName: "Apple A18 Pro GPU", isSimulator: false))

        let avatar = try ParityAvatar()
        let modelA = try await avatar.direct(device)
        let modelB = try await avatar.reload(device)

        func makeConfiguredRenderer(_ model: VRMModel, enableMaterialization: Bool, preserveQuads: Bool) -> VRMRenderer {
            var config = RendererConfig(synchronousSpringBone: true)
            config.sampleCount = 1
            config.alphaToCoverageForMASK = false
            config.colorPixelFormat = .bgra8Unorm
            config.enableMaterialization = enableMaterialization
            let r = VRMRenderer(device: device, config: config)
            r.preserveSingleSampleQuadDerivatives = preserveQuads
            r.loadModel(model)
            r.setLight(0, direction: [0.3, -0.4, -0.85], color: [1, 0.97, 0.92], intensity: 1)
            r.setLight(1, direction: [-0.6, 0, -0.5], color: [0.5, 0.6, 0.9], intensity: 0.4)
            r.disableLight(2)
            r.setAmbientColor([0.15, 0.15, 0.18])
            VRMReviewCamera(target: [0, 1.2, 0], direction: [0.12, 0.05, 1], height: 1.1).apply(to: r, viewport: [640, 384])
            return r
        }

        let preserved = makeConfiguredRenderer(modelA, enableMaterialization: false, preserveQuads: true)
        let hsrDisabledRef = makeConfiguredRenderer(modelB, enableMaterialization: true, preserveQuads: false)
        let capture = try VRMFrameCapture(device: device, width: 640, height: 384, config: preserved.config)

        for layer in [VRMCaptureLayer.beauty, .surfacesOnly] {
            let a = try capture.capture([preserved], layer: layer)
            let b = try capture.capture([hsrDisabledRef], layer: layer)
            let diff = try XCTUnwrap(VRMFrameDifference(a, b, threshold: 0))
            XCTAssertEqual(
                diff.maximum, 0,
                "Single-sample specialized OPAQUE with preserveSingleSampleQuadDerivatives=true must match per-triangle 2x2 quad shading on \(layer.rawValue): \(diff)"
            )
        }
    }
}
