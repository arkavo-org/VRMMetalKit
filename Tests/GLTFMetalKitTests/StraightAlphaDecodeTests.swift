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
import XCTest
import zlib
import Metal
import ImageIO
import UniformTypeIdentifiers
@testable import GLTFCore

/// Exactness checks for decoding PNG straight into a straight-alpha texture.
///
/// PNG stores unassociated (straight) alpha by spec, and the blend pipelines
/// consume straight alpha, so the two ends already agree — anything the
/// loader does in between is loss. Decoding through a `CGBitmapContext`
/// premultiplies (that format cannot represent unpremultiplied 8-bit RGBA)
/// and unpremultiplying afterwards only approximates the inverse, because
/// the premultiply quantized to 8 bits first. These tests pin the property
/// that a round-tripping decode cannot have: the bytes the GPU stores are
/// the bytes the PNG holds.
final class StraightAlphaDecodeTests: XCTestCase {

    private var device: MTLDevice!

    override func setUp() {
        device = MTLCreateSystemDefaultDevice()
    }

    // MARK: - Helpers

    /// Straight-alpha RGBA texels spanning the cases that separate the two
    /// error sources: opaque texels (any error there is colorspace
    /// conversion, which is alpha-independent), partial-alpha texels where a
    /// channel exceeds alpha (impossible to represent premultiplied, so
    /// error there is the premultiply round trip, which scales as 1/alpha),
    /// and fully transparent texels carrying color.
    private func authoredStraightTexels() -> (bytes: [UInt8], width: Int, height: Int) {
        var texels: [[UInt8]] = []

        // Opaque, across the range — isolates colorspace error.
        for v in stride(from: 0, through: 255, by: 51) {
            texels.append([UInt8(v), UInt8(255 - v), UInt8((v &* 2) % 256), 255])
        }

        // Partial alpha with channels above alpha — white-ish art at low
        // coverage, the worst case for the premultiply round trip.
        for a in [1, 2, 4, 8, 16, 32, 64, 128, 192, 254] as [Int] {
            texels.append([250, 240, 230, UInt8(a)])
            texels.append([255, 0, 128, UInt8(a)])
        }

        // Fully transparent but carrying authored color. Premultiplication
        // destroys this outright: rgb·0 = 0, and unpremultiply cannot
        // recover it. Bilinear filtering samples these at every alpha edge.
        texels.append([200, 100, 50, 0])
        texels.append([255, 255, 255, 0])

        let width = 8
        let height = (texels.count + width - 1) / width
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for (i, t) in texels.enumerated() {
            bytes[i * 4 + 0] = t[0]
            bytes[i * 4 + 1] = t[1]
            bytes[i * 4 + 2] = t[2]
            bytes[i * 4 + 3] = t[3]
        }
        return (bytes, width, height)
    }

    /// Encodes straight-alpha bytes as a PNG, the way the art in a GLB is
    /// stored. `CGImage` (unlike `CGBitmapContext`) can represent
    /// unassociated alpha, so nothing is premultiplied on the way in.
    private func pngData(from straight: [UInt8], width: Int, height: Int) throws -> Data {
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue
            | CGBitmapInfo.byteOrder32Big.rawValue)
        let provider = try XCTUnwrap(CGDataProvider(data: Data(straight) as CFData))
        let image = try XCTUnwrap(CGImage(
            width: width, height: height,
            bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: info,
            provider: provider, decode: nil, shouldInterpolate: false,
            intent: .defaultIntent))

        let out = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(
            out, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest), "PNG encode failed")
        return out as Data
    }

    private func decodePNG(_ data: Data) throws -> CGImage {
        try XCTUnwrap(TextureUploader.decodeImage(from: data), "decodeImage returned nil")
    }

    private func readBack(_ texture: MTLTexture) -> [UInt8] {
        let w = texture.width, h = texture.height
        var out = [UInt8](repeating: 0, count: w * h * 4)
        out.withUnsafeMutableBytes { buf in
            texture.getBytes(buf.baseAddress!, bytesPerRow: w * 4,
                             from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        }
        return out
    }

    /// Authored PNG -> uploaded texture, through the loader's decode seam.
    private func upload(_ straight: [UInt8], width: Int, height: Int) throws -> [UInt8] {
        guard let device else { throw XCTSkip("Metal device not available") }
        let cgImage = try decodePNG(try pngData(from: straight, width: width, height: height))
        let texture = try XCTUnwrap(
            TextureUploader.makeTexture(cgImage: cgImage,
                                        pixelFormat: .rgba8Unorm,
                                        device: device),
            "makeTexture returned nil")
        return readBack(texture)
    }

    // MARK: - Tests

    /// The bytes the GPU stores are the bytes the PNG holds, exactly.
    ///
    /// Errors are reported split by alpha so a regression names its own
    /// cause: alpha-independent error is colorspace conversion, error
    /// growing as alpha falls is a premultiply round trip.
    func testDecodedTexelsMatchAuthoredPNGExactly() throws {
        let (authored, width, height) = authoredStraightTexels()
        let uploaded = try upload(authored, width: width, height: height)

        var opaqueMax = 0, partialMax = 0, worstAlpha = 255
        for p in 0..<(width * height) {
            let a = Int(authored[p * 4 + 3])
            var maxChannel = 0
            for c in 0..<4 {
                maxChannel = max(maxChannel, abs(Int(uploaded[p * 4 + c]) - Int(authored[p * 4 + c])))
            }
            if a == 255 {
                opaqueMax = max(opaqueMax, maxChannel)
            } else if maxChannel > partialMax {
                partialMax = maxChannel
                worstAlpha = a
            }
        }

        XCTAssertEqual(opaqueMax, 0,
                       "Opaque texels differ by \(opaqueMax); alpha-independent error means colorspace conversion, not premultiply")
        XCTAssertEqual(partialMax, 0,
                       "Partial-alpha texels differ by \(partialMax) (worst at alpha=\(worstAlpha)); error that grows as alpha falls means the decode round-tripped through premultiplied bytes")
    }

    /// Fully transparent texels keep their authored color.
    ///
    /// Premultiplication zeroes them irrecoverably (rgb·0 = 0), and a
    /// bilinear sample straddling an alpha edge mixes those texels into the
    /// visible result, so black leaks into the edge. This is the one case
    /// where the decode change is visible beyond quantization noise.
    func testFullyTransparentTexelsKeepAuthoredColor() throws {
        let authored: [UInt8] = [
            200, 100, 50, 0,
            255, 255, 255, 0,
            10, 220, 130, 0,
            128, 128, 128, 255,
        ]
        let uploaded = try upload(authored, width: 2, height: 2)
        XCTAssertEqual(uploaded, authored,
                       "Transparent texels lost their color — the decode premultiplied")
    }

    private func png(type: UInt8, rows: [UInt8], width: UInt32 = 3, height: UInt32 = 5,
                     profile: Bool = false, transparency: Bool = true, interlace: UInt8 = 0) -> Data {
        var data = Data([137, 80, 78, 71, 13, 10, 26, 10])
        func word(_ value: UInt32) -> [UInt8] { withUnsafeBytes(of: value.bigEndian) { Array($0) } }
        func chunk(_ name: String, _ bytes: [UInt8]) {
            let payload = Array(name.utf8) + bytes
            data.append(contentsOf: word(UInt32(bytes.count)) + payload)
            data.append(contentsOf: word(UInt32(crc32(0, payload, UInt32(payload.count)))))
        }
        chunk("IHDR", word(width) + word(height) + [8, type, 0, 0, interlace])
        if profile { chunk("iCCP", [65, 0, 0, 1]) }
        if type == 3 { chunk("PLTE", [230, 17, 48, 5, 201, 31, 9, 17, 81]) }
        if transparency {
            switch type {
            case 0: chunk("tRNS", [0, 230])
            case 2: chunk("tRNS", [0, 230, 0, 17, 0, 48])
            case 3: chunk("tRNS", [0, 3])
            default: break
            }
        }
        var count = compressBound(uLong(rows.count))
        var deflated = [UInt8](repeating: 0, count: Int(count))
        XCTAssertEqual(compress(&deflated, &count, rows, uLong(rows.count)), Z_OK)
        chunk("IDAT", Array(deflated.prefix(2)))
        chunk("IDAT", Array(deflated[2..<Int(count)]))
        chunk("IEND", [])
        return data
    }

    func testAllFiltersAndStraightAlphaColourTypes() throws {
        let cases: [(UInt8, Int, [UInt8], [UInt8])] = [
            (0, 1, [230, 5, 9], [230, 230, 230, 0, 5, 5, 5, 255, 9, 9, 9, 255]),
            (2, 3, [230, 17, 48, 5, 201, 31, 9, 17, 81], [230, 17, 48, 0, 5, 201, 31, 255, 9, 17, 81, 255]),
            (3, 1, [0, 1, 2], [230, 17, 48, 0, 5, 201, 31, 3, 9, 17, 81, 255]),
            (4, 2, [230, 0, 5, 3, 9, 255], [230, 230, 230, 0, 5, 5, 5, 3, 9, 9, 9, 255]),
            (6, 4, [230, 17, 48, 0, 5, 201, 31, 3, 9, 17, 81, 255], [230, 17, 48, 0, 5, 201, 31, 3, 9, 17, 81, 255]),
        ]
        for (type, stride, raw, rgba) in cases {
            var rows: [UInt8] = [], expected: [UInt8] = [], previous = raw.map { _ in 0 }
            for filter in 0...4 {
                let order = (0..<3).map { ($0 + filter) % 3 }
                let row = order.flatMap { raw[($0 * stride)..<(($0 + 1) * stride)].map(Int.init) }
                rows.append(UInt8(filter))
                for i in row.indices {
                    let left = i < stride ? 0 : row[i - stride], up = previous[i]
                    let diagonal = i < stride ? 0 : previous[i - stride]
                    let p = left + up - diagonal
                    let paeth = [left, up, diagonal].min { abs(p - $0) < abs(p - $1) }!
                    let predicted = [0, left, up, (left + up) / 2, paeth][filter]
                    rows.append(UInt8(truncatingIfNeeded: row[i] - predicted))
                }
                previous = row
                for i in order { expected += rgba[(4 * i)..<(4 * i + 4)] }
            }
            let data = png(type: type, rows: rows)
            let decoded = try XCTUnwrap(StraightAlphaPNG.decode(data), "type \(type)")
            XCTAssertEqual(Array(decoded.rgba), expected, "type \(type), rows use filters 0...4")
            guard let device else { continue }
            #if os(macOS)
            let source = try XCTUnwrap(CGImageSourceCreateWithData(data as CFData, nil))
            let image = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
            #else
            let image = try decodePNG(data)
            #endif
            let texture = try XCTUnwrap(TextureUploader.makeTexture(cgImage: image, pixelFormat: .rgba8Unorm, device: device))
            XCTAssertEqual(readBack(texture), expected, "uploaded type \(type)")
        }
    }

    func testRejectsMalformedOrUnsupportedPNG() throws {
        let row: [UInt8] = [0, 230, 17, 48, 0]
        let valid = png(type: 6, rows: row, width: 1, height: 1)
        XCTAssertEqual(StraightAlphaPNG.decode(valid)?.rgba, Data(row.dropFirst()))
        for length in 0..<valid.count {
            XCTAssertNil(StraightAlphaPNG.decode(valid.prefix(length)), "truncated at \(length)")
        }
        for index in valid.indices {
            var damaged = valid
            damaged[index] ^= 0xFF
            XCTAssertNil(StraightAlphaPNG.decode(damaged), "corrupt byte \(index)")
        }
        for invalid in [
            png(type: 6, rows: row, width: 1, height: 1, profile: true),
            png(type: 6, rows: row, width: 1, height: 1, interlace: 1),
            png(type: 6, rows: row, width: .max, height: .max),
            png(type: 6, rows: row + [0], width: 1, height: 1),
            png(type: 6, rows: row, width: 1, height: 2),
            png(type: 6, rows: [5, 1, 2, 3, 4], width: 1, height: 1),
            png(type: 3, rows: [0, 3], width: 1, height: 1),
            png(type: 0, rows: [0, 1], width: 1, height: 1, transparency: false),
        ] { XCTAssertNil(StraightAlphaPNG.decode(invalid)) }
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

    private func referenceRGBA8(_ cgImage: CGImage) throws -> [UInt8] {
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
        return try referenceRGBA8(image)
    }

    func testMakeStraightRGBA8BufferPreservesStraightAlpha() throws {
        let authored: [UInt8] = [230, 17, 48, 0, 5, 201, 31, 3]
        let encoded = try pngData(from: authored, width: 2, height: 1)
        let decoded = try XCTUnwrap(TextureUploader.decodeBitmap(from: encoded))
        XCTAssertTrue(decoded.hasDirectBitmap)

        for allowTiling in [false, true] {
            let (buffer, status) = TextureUploader.makeStraightRGBA8Buffer(from: decoded, allowTiling: allowTiling)
            XCTAssertEqual(status, kvImageNoError, "Straight RGBA8 conversion failed with vImage status \(status)")
            let data = try XCTUnwrap(buffer.data)
            defer { free(data) }

            XCTAssertEqual(Int(buffer.width), 2)
            XCTAssertEqual(Int(buffer.height), 1)
            XCTAssertEqual(extractTightRGBA(buffer), authored)
        }
    }

    func testMakeStraightRGBA8BufferMatchesInitWithCGImageAcrossFormats() throws {
        // 1. Display P3 opaque PNG (color space conversion via materializePixels + non-tiled converter)
        let p3 = try XCTUnwrap(CGColorSpace(name: CGColorSpace.displayP3))
        let p3RGB: [UInt8] = [200, 100, 50, 230, 17, 48, 5, 201, 31, 12, 34, 56]
        let p3Source = try XCTUnwrap(CGImage(
            width: 2, height: 2, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: 6,
            space: p3,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(p3RGB) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let p3PNG = NSMutableData()
        let p3Dest = try XCTUnwrap(CGImageDestinationCreateWithData(
            p3PNG, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(p3Dest, p3Source, nil)
        XCTAssertTrue(CGImageDestinationFinalize(p3Dest))

        // 2. Inverted CMYK JPEG (exercises materializePixels + non-nil CGImage.decode array)
        let cmykRaw: [UInt8] = (0..<64).map { (i: Int) -> UInt8 in
            UInt8((i * 73 + 29) & 0xFF)
        }
        let cmykSource = try XCTUnwrap(CGImage(
            width: 4, height: 4, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 16,
            space: CGColorSpaceCreateDeviceCMYK(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(cmykRaw) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let cmykJPEG = NSMutableData()
        let cmykDest = try XCTUnwrap(CGImageDestinationCreateWithData(
            cmykJPEG, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(cmykDest, cmykSource, nil)
        XCTAssertTrue(CGImageDestinationFinalize(cmykDest))

        for (label, encoded) in [("displayP3PNG", p3PNG as Data), ("cmykJPEG", cmykJPEG as Data)] {
            let expected = try independentReferenceRGBA8(fromEncoded: encoded)
            let decoded = try XCTUnwrap(TextureUploader.decodeBitmap(from: encoded))
            XCTAssertTrue(decoded.hasDirectBitmap, "\(label) should materialize directly")
            for allowTiling in [false, true] {
                let (buffer, status) = TextureUploader.makeStraightRGBA8Buffer(from: decoded, allowTiling: allowTiling)
                XCTAssertEqual(status, kvImageNoError, "\(label) (tiling=\(allowTiling)) failed with status \(status)")
                let data = try XCTUnwrap(buffer.data, "\(label) returned nil buffer")
                defer { free(data) }
                XCTAssertEqual(extractTightRGBA(buffer), expected, "\(label) (tiling=\(allowTiling)) diverged from independent reference")
            }
        }

        // 3. Arbitrary caller-supplied cropped & color-key masked CGImages stay on vImageBuffer_InitWithCGImage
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
        let rgbCG = try XCTUnwrap(CGImage(
            width: 2, height: 1, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: 6,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
            provider: try XCTUnwrap(CGDataProvider(data: Data(rgbBytes) as CFData)),
            decode: nil, shouldInterpolate: false, intent: .defaultIntent
        ))
        let masked = try XCTUnwrap(rgbCG.copy(maskingColorComponents: [10, 10, 20, 20, 30, 30]))

        for (label, image) in [("cropped", cropped), ("colorKeyMasked", masked)] {
            let expected = try referenceRGBA8(image)
            let (buffer, status) = TextureUploader.makeStraightRGBA8Buffer(from: image)
            XCTAssertEqual(status, kvImageNoError, "\(label) failed with status \(status)")
            let data = try XCTUnwrap(buffer.data, "\(label) returned nil buffer")
            defer { free(data) }
            XCTAssertEqual(extractTightRGBA(buffer), expected, "\(label) diverged from vImageBuffer_InitWithCGImage")
        }
    }
}
