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

import Accelerate
import CoreGraphics
import ImageIO
import Metal
import UniformTypeIdentifiers
import XCTest
@testable import GLTFCore
@testable import VRMMetalKit

/// CI-executed (macOS + iOS) regression coverage for `TextureUploader.decodeBitmap(from:)`
/// and `TextureUploader.makeStraightRGBA8Buffer(from:allowTiling:)`, exercising the
/// `materializePixels` + non-tiled `vImageConverter` path on formats that bypass
/// `StraightAlphaPNG` (opaque PNG, JPEG, Display P3, inverted CMYK JPEG) as well as
/// caller-supplied cropped and color-key masked `CGImage`s.
final class TextureDecodeRegressionTests: XCTestCase {

    // MARK: - Helpers

    private func encodeImage(_ image: CGImage, as type: UTType) throws -> Data {
        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(out, type.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest), "Failed to encode \(type.identifier)")
        return out as Data
    }

    private func extractTightRGBA(_ buffer: vImage_Buffer) -> [UInt8] {
        let width = Int(buffer.width)
        let height = Int(buffer.height)
        var out = [UInt8](repeating: 0, count: width * height * 4)
        out.withUnsafeMutableBytes { dst in
            for y in 0..<height {
                memcpy(
                    dst.baseAddress!.advanced(by: y * width * 4),
                    buffer.data.advanced(by: y * buffer.rowBytes),
                    width * 4
                )
            }
        }
        return out
    }

    private func referenceRGBA8(fromCGImage cgImage: CGImage) throws -> [UInt8] {
        var format = try XCTUnwrap(vImage_CGImageFormat(
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            colorSpace: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue),
            renderingIntent: .defaultIntent
        ))
        var buffer = vImage_Buffer()
        let status = vImageBuffer_InitWithCGImage(&buffer, &format, nil, cgImage, vImage_Flags(kvImageNoFlags))
        XCTAssertEqual(status, kvImageNoError)
        let data = try XCTUnwrap(buffer.data)
        defer { free(data) }
        return extractTightRGBA(buffer)
    }

    private func independentReferenceRGBA8(fromEncoded data: Data) throws -> [UInt8] {
        let source = try XCTUnwrap(CGImageSourceCreateWithData(data as CFData, nil))
        let options = [
            kCGImageSourceShouldCache: true,
            kCGImageSourceShouldCacheImmediately: true,
        ] as CFDictionary
        let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, options))
        return try referenceRGBA8(fromCGImage: image)
    }

    private func readBack(_ texture: MTLTexture) -> [UInt8] {
        let width = texture.width
        let height = texture.height
        var out = [UInt8](repeating: 0, count: width * height * 4)
        out.withUnsafeMutableBytes { buf in
            texture.getBytes(
                buf.baseAddress!,
                bytesPerRow: width * 4,
                from: MTLRegionMake2D(0, 0, width, height),
                mipmapLevel: 0
            )
        }
        return out
    }

    // MARK: - Tests

    func testOpaquePNGThroughDecodeBitmapMatchesAuthoredPixels() throws {
        // Opaque RGB24 PNG has no alpha channel, so on both macOS and iOS it bypasses
        // StraightAlphaPNG and exercises materializePixels + non-tiled vImageConverter.
        let authoredRGB: [UInt8] = [
            12, 34, 56,
            240, 128, 15,
            0, 255, 192,
            101, 202, 44,
        ]
        let expectedRGBA: [UInt8] = [
            12, 34, 56, 255,
            240, 128, 15, 255,
            0, 255, 192, 255,
            101, 202, 44, 255,
        ]
        let sourceImage = try XCTUnwrap(CGImage(
            width: 2, height: 2, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: 6,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(authoredRGB) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let encoded = try encodeImage(sourceImage, as: .png)

        let decoded = try XCTUnwrap(TextureUploader.decodeBitmap(from: encoded))
        XCTAssertTrue(decoded.hasDirectBitmap)

        for allowTiling in [false, true] {
            let (buffer, status) = TextureUploader.makeStraightRGBA8Buffer(from: decoded, allowTiling: allowTiling)
            XCTAssertEqual(status, kvImageNoError)
            let data = try XCTUnwrap(buffer.data)
            defer { free(data) }
            XCTAssertEqual(extractTightRGBA(buffer), expectedRGBA)
        }

        if let device = MTLCreateSystemDefaultDevice() {
            let texture = try XCTUnwrap(TextureUploader.makeTexture(
                decoded: decoded,
                pixelFormat: .rgba8Unorm,
                device: device
            ))
            XCTAssertEqual(readBack(texture), expectedRGBA)
        }
    }

    func testJPEGThroughDecodeBitmapMatchesIndependentReference() throws {
        // Constant-color 8x8 JPEG compresses cleanly and always takes the materializePixels path.
        var pixels = [UInt8](repeating: 0, count: 8 * 8 * 4)
        for p in 0..<64 {
            pixels[p * 4 + 0] = 64
            pixels[p * 4 + 1] = 160
            pixels[p * 4 + 2] = 224
            pixels[p * 4 + 3] = 255
        }
        let srgb = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let sourceImage = try XCTUnwrap(CGImage(
            width: 8, height: 8, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 32,
            space: srgb,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(pixels) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let encoded = try encodeImage(sourceImage, as: .jpeg)
        let reference = try independentReferenceRGBA8(fromEncoded: encoded)

        let decoded = try XCTUnwrap(TextureUploader.decodeBitmap(from: encoded))
        XCTAssertTrue(decoded.hasDirectBitmap)

        for allowTiling in [false, true] {
            let (buffer, status) = TextureUploader.makeStraightRGBA8Buffer(from: decoded, allowTiling: allowTiling)
            XCTAssertEqual(status, kvImageNoError)
            let data = try XCTUnwrap(buffer.data)
            defer { free(data) }
            let actual = extractTightRGBA(buffer)
            XCTAssertEqual(actual, reference)
            XCTAssertEqual(Int(actual[0]), 64, accuracy: 3)
            XCTAssertEqual(Int(actual[1]), 160, accuracy: 3)
            XCTAssertEqual(Int(actual[2]), 224, accuracy: 3)
            XCTAssertEqual(actual[3], 255)
        }

        if let device = MTLCreateSystemDefaultDevice() {
            let texture = try XCTUnwrap(TextureUploader.makeTexture(
                decoded: decoded,
                pixelFormat: .rgba8Unorm_srgb,
                device: device
            ))
            XCTAssertEqual(readBack(texture), reference)
        }
    }

    func testDisplayP3OpaquePNGAndCMYKJPEGMatchIndependentReference() throws {
        // 1. Display P3 opaque PNG: exercises ColorSync transform in non-tiled vImageConverter.
        let p3 = try XCTUnwrap(CGColorSpace(name: CGColorSpace.displayP3))
        let p3RGB: [UInt8] = [200, 100, 50, 230, 17, 48, 5, 201, 31, 12, 34, 56]
        let p3Image = try XCTUnwrap(CGImage(
            width: 2, height: 2, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: 6,
            space: p3,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(p3RGB) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let p3Encoded = try encodeImage(p3Image, as: .png)

        // 2. Inverted CMYK JPEG: exercises non-nil CGImage.decode preservation.
        let cmykRaw: [UInt8] = (0..<64).map { (i: Int) -> UInt8 in
            UInt8((i * 73 + 29) & 0xFF)
        }
        let cmykImage = try XCTUnwrap(CGImage(
            width: 4, height: 4, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 16,
            space: CGColorSpaceCreateDeviceCMYK(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(cmykRaw) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let cmykEncoded = try encodeImage(cmykImage, as: .jpeg)

        for (label, encoded) in [("displayP3PNG", p3Encoded), ("cmykJPEG", cmykEncoded)] {
            let reference = try independentReferenceRGBA8(fromEncoded: encoded)
            let decoded = try XCTUnwrap(TextureUploader.decodeBitmap(from: encoded))
            XCTAssertTrue(decoded.hasDirectBitmap, "\(label) should materialize directly")

            for allowTiling in [false, true] {
                let (buffer, status) = TextureUploader.makeStraightRGBA8Buffer(from: decoded, allowTiling: allowTiling)
                XCTAssertEqual(status, kvImageNoError, "\(label) failed with vImage status \(status)")
                let data = try XCTUnwrap(buffer.data)
                defer { free(data) }
                XCTAssertEqual(extractTightRGBA(buffer), reference, "\(label) (tiling=\(allowTiling)) diverged")
            }
        }
    }

    func testCallerSuppliedCroppedAndMaskedCGImagesPreserveInitWithCGImageSemantics() throws {
        var grid = [UInt8](repeating: 0, count: 4 * 4 * 4)
        for y in 0..<4 {
            for x in 0..<4 {
                let i = (y * 4 + x) * 4
                grid[i + 0] = UInt8(x * 60)
                grid[i + 1] = UInt8(y * 60)
                grid[i + 2] = UInt8((x + y) * 30)
                grid[i + 3] = UInt8(50 + x * 50)
            }
        }
        let fullGrid = try XCTUnwrap(CGImage(
            width: 4, height: 4, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 16,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(grid) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let cropped = try XCTUnwrap(fullGrid.cropping(to: CGRect(x: 1, y: 1, width: 2, height: 2)))

        let rgbBytes: [UInt8] = [10, 20, 30, 100, 150, 200]
        let rgbImage = try XCTUnwrap(CGImage(
            width: 2, height: 1, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: 6,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(rgbBytes) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let masked = try XCTUnwrap(rgbImage.copy(maskingColorComponents: [10, 10, 20, 20, 30, 30]))

        for (label, image) in [("cropped", cropped), ("colorKeyMasked", masked)] {
            let expected = try referenceRGBA8(fromCGImage: image)
            let (buffer, status) = TextureUploader.makeStraightRGBA8Buffer(from: image)
            XCTAssertEqual(status, kvImageNoError, "\(label) failed with vImage status \(status)")
            let data = try XCTUnwrap(buffer.data)
            defer { free(data) }
            XCTAssertEqual(extractTightRGBA(buffer), expected, "\(label) diverged from vImageBuffer_InitWithCGImage")
        }
    }

    func testStraightAlphaPNGPreservesZeroAlphaColorOnGPU() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device not available")
        }
        let authored: [UInt8] = [230, 17, 48, 0, 5, 201, 31, 3]
        let sourceImage = try XCTUnwrap(CGImage(
            width: 2, height: 1, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 8,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(authored) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let encoded = try encodeImage(sourceImage, as: .png)
        let decoded = try XCTUnwrap(TextureUploader.decodeBitmap(from: encoded))
        XCTAssertTrue(decoded.hasDirectBitmap)

        let texture = try XCTUnwrap(TextureUploader.makeTexture(
            decoded: decoded,
            pixelFormat: .rgba8Unorm,
            device: device
        ))
        XCTAssertEqual(readBack(texture), authored)
    }
}
