// Copyright 2026 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// The renderer writes the same linear-light values whatever the colour
/// attachment's format, so an `_srgb` attachment holds the sRGB encoding of
/// what a non-sRGB attachment holds.
@MainActor
final class OutputColourContractTests: XCTestCase {

    private var device: MTLDevice!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    func testSRGBAttachmentHoldsTheEncodingOfTheNonSRGBAttachment() async throws {
        for fixture in [SwatchScene.Fixture.rigid, .skinned] {
            let plain = try await frame(fixture, pixelFormat: .rgba8Unorm)
            let encoded = try await frame(fixture, pixelFormat: .rgba8Unorm_srgb)

            XCTAssertGreaterThan(SwatchScene.differingBytes(plain, encoded), 10_000,
                "\(fixture): both formats hold the same bytes, so the comparison below is vacuous")

            var mismatched = 0
            var worst: Float = 0
            for index in stride(from: 0, to: plain.count, by: 4) {
                for channel in 0..<3 {
                    let decoded = Self.sRGBToLinear(Float(encoded[index + channel]) / 255) * 255
                    let difference = abs(decoded - Float(plain[index + channel]))
                    worst = max(worst, difference)
                    if difference > 1.5 { mismatched += 1 }
                }
                XCTAssertEqual(plain[index + 3], encoded[index + 3], "\(fixture): alpha is never encoded")
            }
            XCTAssertEqual(mismatched, 0,
                "\(fixture): \(mismatched) channel values in the _srgb frame do not decode to the non-sRGB frame (worst \(worst)/255)")
        }
    }

    private func frame(_ fixture: SwatchScene.Fixture, pixelFormat: MTLPixelFormat) async throws -> [UInt8] {
        var setup = SwatchScene.Setup()
        setup.size = 256
        setup.clearColor = MTLClearColor(red: 0.5, green: 0.25, blue: 0.125, alpha: 1)
        let model = try await SwatchScene.load(fixture, device: device)
        let renderer = SwatchScene.makeRenderer(model: model, device: device, setup: setup, pixelFormat: pixelFormat)
        return try RenderTestSupport.renderFrame(
            renderer: renderer, device: device, size: setup.size, pixelFormat: pixelFormat, clearColor: setup.clearColor)
    }

    private static func sRGBToLinear(_ value: Float) -> Float {
        value <= 0.04045 ? value / 12.92 : powf((value + 0.055) / 1.055, 2.4)
    }
}
