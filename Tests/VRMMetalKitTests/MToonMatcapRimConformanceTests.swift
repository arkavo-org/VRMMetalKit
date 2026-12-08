// Copyright 2026 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// GPU renderer conformance tests for `VRMC_materials_mtoon-1.0` §Rim Lighting:
///
///     rim = (matcapFactor * matcap + parametricRim)
///           * rimMultiplyTexture
///           * mix(1, lighting, rimLightingMixFactor)
///
/// Uses the bundled MToon swatch sphere (`finish_swatches.vrm`, middle sphere)
/// lit strictly from the right (`+X`) so the sphere splits cleanly into four
/// orthogonal quadrants:
///   - Top half (`v < 0.5`): masked (`rimMultiplyTexture = (0, 0, 0)`)
///   - Bottom half (`v >= 0.5`): unmasked (`rimMultiplyTexture = (1, 1, 1)`)
///   - Right half (`+X` normal): lit side
///   - Left half (`-X` normal): shaded side
@MainActor
final class MToonMatcapRimConformanceTests: XCTestCase {
    private var device: MTLDevice!
    private let frameSize = 512

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    // MARK: - Conformance Tests

    /// A half-black `rimMultiplyTexture` must block matcap completely on the
    /// masked half (both lit and shaded sides) at `rimLightingMixFactor` 0 and 1,
    /// while allowing matcap through on the unmasked half.
    func testMaskedHalfReceivesNoMatcapAtMixZeroAndMixOne() async throws {
        let baseline = try await renderSphere(withMatcap: false, rimLightingMix: 0.0)
        let mixZero = try await renderSphere(withMatcap: true, rimLightingMix: 0.0)
        let mixOne = try await renderSphere(withMatcap: true, rimLightingMix: 1.0)

        let maskedLit = quadrantRect(top: true, right: true)
        let maskedShaded = quadrantRect(top: true, right: false)
        let unmaskedLit = quadrantRect(top: false, right: true)

        for (label, frame) in [("mix=0", mixZero), ("mix=1", mixOne)] {
            let litDiff = SwatchScene.stats(frame, reference: baseline, size: frameSize,
                                            columns: maskedLit.cols, rows: maskedLit.rows, threshold: 1)
            let shadedDiff = SwatchScene.stats(frame, reference: baseline, size: frameSize,
                                               columns: maskedShaded.cols, rows: maskedShaded.rows, threshold: 1)
            XCTAssertEqual(litDiff.changedPixels, 0,
                "Masked lit quadrant received matcap at \(label) (\(litDiff.changedPixels) px, maxDelta=\(litDiff.maxDelta))")
            XCTAssertEqual(shadedDiff.changedPixels, 0,
                "Masked shaded quadrant received matcap at \(label) (\(shadedDiff.changedPixels) px, maxDelta=\(shadedDiff.maxDelta))")

            // Confirm the unmasked lit quadrant strongly exhibits the green matcap signal.
            let unmaskedGreenExcess = meanGreenExcess(frame, rect: unmaskedLit)
            XCTAssertGreaterThan(unmaskedGreenExcess, 0.35,
                "Unmasked lit quadrant must show strong green matcap at \(label); got G-R=\(unmaskedGreenExcess)")
        }
    }

    /// At `rimLightingMixFactor = 0`, matcap is unmodulated by scene lighting on
    /// both lit and shaded sides. At `rimLightingMixFactor = 1`, matcap scales
    /// with `directLight + indirectLight`: strong on the lit side and dimmed on
    /// the shaded side.
    func testRimLightingMixOneScalesMatcapWithLighting() async throws {
        let mixZero = try await renderSphere(withMatcap: true, rimLightingMix: 0.0)
        let mixOne = try await renderSphere(withMatcap: true, rimLightingMix: 1.0)

        let unmaskedLit = quadrantRect(top: false, right: true)
        let unmaskedShaded = quadrantRect(top: false, right: false)

        let litMix0 = meanGreenExcess(mixZero, rect: unmaskedLit)
        let shadedMix0 = meanGreenExcess(mixZero, rect: unmaskedShaded)
        let litMix1 = meanGreenExcess(mixOne, rect: unmaskedLit)
        let shadedMix1 = meanGreenExcess(mixOne, rect: unmaskedShaded)

        // Mix 0: unlit emission-like matcap — both lit and shaded sides stay bright and nearly equal.
        XCTAssertGreaterThan(litMix0, 0.35, "Unmasked lit side at mix=0 must receive full matcap (G-R=\(litMix0))")
        XCTAssertGreaterThan(shadedMix0, 0.35, "Unmasked shaded side at mix=0 must receive full matcap (G-R=\(shadedMix0))")
        XCTAssertEqual(litMix0, shadedMix0, accuracy: 0.06,
            "At mix=0 matcap should be independent of lighting (lit=\(litMix0), shaded=\(shadedMix0))")

        // Mix 1: matcap scales with scene lighting — lit side stays bright, shaded side drops with ambient.
        XCTAssertGreaterThan(litMix1, 0.35, "Unmasked lit side at mix=1 must retain strong matcap (G-R=\(litMix1))")
        XCTAssertLessThan(shadedMix1, 0.08,
            "Unmasked shaded side at mix=1 must drop sharply when modulated by shadow+low ambient (G-R=\(shadedMix1))")
        XCTAssertLessThan(shadedMix1, shadedMix0 * 0.20,
            "Mix=1 must scale shaded matcap down sharply relative to mix=0 (mix1=\(shadedMix1), mix0=\(shadedMix0))")
        XCTAssertLessThan(shadedMix1, litMix1 * 0.20,
            "At mix=1 shaded matcap must be much dimmer than lit matcap (shaded=\(shadedMix1), lit=\(litMix1))")
    }

    /// When both `matcapTexture` and `parametricRimColorFactor` are active,
    /// `rimMultiplyTexture` masks their sum and `rimLightingMixFactor` scales
    /// both together.
    func testMatcapAndParametricRimShareMaskAndLightingMix() async throws {
        let baseline = try await renderSphere(withMatcap: false, parametricRimRed: 0.0, rimLightingMix: 1.0)
        let combined = try await renderSphere(withMatcap: true, parametricRimRed: 0.85, rimLightingMix: 1.0)

        let maskedLit = quadrantRect(top: true, right: true)
        let unmaskedLit = quadrantRect(top: false, right: true)
        let unmaskedShaded = quadrantRect(top: false, right: false)

        let maskedDiff = SwatchScene.stats(combined, reference: baseline, size: frameSize,
                                           columns: maskedLit.cols, rows: maskedLit.rows, threshold: 1)
        XCTAssertEqual(maskedDiff.changedPixels, 0,
            "Masked quadrant leaked matcap or parametric rim (\(maskedDiff.changedPixels) px, maxDelta=\(maskedDiff.maxDelta))")

        // On unmasked lit quadrant: both green matcap and red parametric rim exceed neutral blue diffuse.
        let litR = meanChannel(combined, channel: 0, rect: unmaskedLit)
        let litG = meanChannel(combined, channel: 1, rect: unmaskedLit)
        let litB = meanChannel(combined, channel: 2, rect: unmaskedLit)
        XCTAssertGreaterThan(litG - litB, 0.35, "Unmasked lit quadrant missing green matcap (G=\(litG), B=\(litB))")
        XCTAssertGreaterThan(litR - litB, 0.15, "Unmasked lit quadrant missing red parametric rim (R=\(litR), B=\(litB))")

        // On unmasked shaded quadrant at mix=1: both drop near neutral diffuse+low ambient.
        let shadedR = meanChannel(combined, channel: 0, rect: unmaskedShaded)
        let shadedG = meanChannel(combined, channel: 1, rect: unmaskedShaded)
        let shadedB = meanChannel(combined, channel: 2, rect: unmaskedShaded)
        XCTAssertLessThan(shadedG - shadedB, 0.08, "Shaded matcap not attenuated at mix=1 (G=\(shadedG), B=\(shadedB))")
        XCTAssertLessThan(shadedR - shadedB, 0.08, "Shaded parametric rim not attenuated at mix=1 (R=\(shadedR), B=\(shadedB))")
    }

    // MARK: - Helpers

    private struct PixelRect {
        let cols: Range<Int>
        let rows: Range<Int>
    }

    /// Middle sphere in `finish_swatches.vrm` sits at center `(256, 256)` with radius ~62 px
    /// at `frameSize = 512`. Sample 20×20 patches strictly inside each quadrant, clear of the
    /// `v = 0.5` mask seam (`y = 256`), the `x = 256` terminator, and the sphere silhouette edge.
    private func quadrantRect(top: Bool, right: Bool) -> PixelRect {
        let cols = right ? 272..<294 : 218..<240
        let rows = top ? 222..<242 : 270..<290
        return PixelRect(cols: cols, rows: rows)
    }

    private func solidTexture(name: String, rgba: (UInt8, UInt8, UInt8, UInt8)) throws -> VRMTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 4, height: 4, mipmapped: false)
        desc.usage = .shaderRead
        let tex = try XCTUnwrap(device.makeTexture(descriptor: desc))
        var pixels = [UInt8](repeating: 0, count: 4 * 4 * 4)
        for i in 0..<16 {
            pixels[i * 4 + 0] = rgba.0
            pixels[i * 4 + 1] = rgba.1
            pixels[i * 4 + 2] = rgba.2
            pixels[i * 4 + 3] = rgba.3
        }
        tex.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, withBytes: &pixels, bytesPerRow: 16)
        return VRMTexture(name: name, mtlTexture: tex)
    }

    /// 64×64 `rimMultiplyTexture`: top half (`v < 0.5`, rows 0..<32) = black `(0,0,0)`,
    /// bottom half (`v >= 0.5`, rows 32..<64) = white `(255,255,255)`.
    private func halfBlackRimMaskTexture() throws -> VRMTexture {
        let w = 64, h = 64
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: w, height: h, mipmapped: false)
        desc.usage = .shaderRead
        let tex = try XCTUnwrap(device.makeTexture(descriptor: desc))
        var pixels = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            let v: UInt8 = y < (h / 2) ? 0 : 255
            for x in 0..<w {
                let idx = (y * w + x) * 4
                pixels[idx + 0] = v
                pixels[idx + 1] = v
                pixels[idx + 2] = v
                pixels[idx + 3] = 255
            }
        }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: &pixels, bytesPerRow: w * 4)
        return VRMTexture(name: "rim_half_black_mask", mtlTexture: tex)
    }

    private func renderSphere(
        withMatcap: Bool,
        parametricRimRed: Float = 0.0,
        rimLightingMix: Float
    ) async throws -> [UInt8] {
        let model = try await SwatchScene.load(.rigid, device: device)
        let sphere = model.materials[1]
        sphere.baseColorTexture = nil
        sphere.baseColorFactor = [0.12, 0.12, 0.12, 1.0]
        sphere.mtoon?.shadeColorFactor = [0.04, 0.04, 0.04]
        sphere.mtoon?.shadeMultiplyTexture = nil
        sphere.mtoon?.shadingToonyFactor = 0.90
        sphere.mtoon?.shadingShiftFactor = 0.0
        sphere.mtoon?.outlineWidthMode = .none
        sphere.mtoon?.rimLightingMixFactor = rimLightingMix
        sphere.mtoon?.rimMultiplyTexture = try halfBlackRimMaskTexture()
        if withMatcap {
            sphere.mtoon?.matcapTexture = try solidTexture(name: "matcap_green", rgba: (0, 230, 0, 255))
            sphere.mtoon?.matcapFactor = [0.0, 0.85, 0.0]
        } else {
            sphere.mtoon?.matcapTexture = nil
            sphere.mtoon?.matcapFactor = [0.0, 0.0, 0.0]
        }
        sphere.mtoon?.parametricRimColorFactor = [parametricRimRed, 0.0, 0.0]
        sphere.mtoon?.parametricRimLiftFactor = 0.45
        sphere.mtoon?.parametricRimFresnelPowerFactor = 1.0

        var setup = SwatchScene.Setup()
        setup.size = frameSize
        // Side-on directional light pointing toward -X so normals with +X (right side) are lit
        // and normals with -X (left side) are shaded.
        setup.lightDirection = SIMD3<Float>(-1.0, 0.0, 0.0)
        setup.lightIntensity = 1.0
        setup.normalization = .manual(1.0)
        setup.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)

        return try SwatchScene.render(model, device: device, setup: setup) { renderer in
            renderer.setAmbientColor(SIMD3<Float>(0.02, 0.02, 0.02))
        }
    }

    private func meanChannel(_ bytes: [UInt8], channel: Int, rect: PixelRect) -> Float {
        RenderTestSupport.meanChannelRGBA(
            bytes,
            size: frameSize,
            channel: channel,
            xRange: rect.cols.lowerBound...(rect.cols.upperBound - 1),
            yRange: rect.rows.lowerBound...(rect.rows.upperBound - 1)
        )
    }

    private func meanGreenExcess(_ bytes: [UInt8], rect: PixelRect) -> Float {
        meanChannel(bytes, channel: 1, rect: rect) - meanChannel(bytes, channel: 0, rect: rect)
    }
}
