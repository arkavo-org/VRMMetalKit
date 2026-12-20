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

/// Decodes a `CGImage` into a Metal texture holding straight
/// (non-premultiplied) alpha.
///
/// The quality bug this fixes is **double alpha multiplication**:
/// `CGContext` decodes with premultiplied alpha, and uploading those bytes
/// directly while the blend pipelines use `.sourceAlpha` factors multiplies
/// partial-alpha texels by alpha twice (rgb·a²). Alpha-blended art (mouths,
/// brows) darkens toward black at every soft edge — invisible up close where
/// interiors dominate, but a heavy dark border once the art shrinks to a few
/// screen pixels.
///
/// PNG stores unassociated (straight) alpha by spec and the pipelines
/// consume straight alpha, so the decode is the only place the two can
/// disagree. ``makeTexture(cgImage:pixelFormat:device:)`` therefore decodes
/// straight in the first place, via `vImageBuffer_InitWithCGImage` into an
/// unpremultiplied format. Going through a `CGBitmapContext` instead — which
/// cannot represent unpremultiplied 8-bit RGBA — premultiplies and quantizes
/// to 8 bits, and unpremultiplying afterwards only approximates the inverse:
/// error grows as 1/alpha, and texels at alpha 0 lose their color outright.
public enum TextureUploader {

    /// Uploads straight-alpha RGBA8 pixel bytes directly to an `MTLTexture`,
    /// bypassing ImageIO / PNG decoding.
    ///
    /// - Parameters:
    ///   - rgba8Bytes: Read-only buffer of straight-alpha RGBA8 pixels (4 bytes per pixel).
    ///   - width: Texture width in pixels (must be `> 0`).
    ///   - height: Texture height in pixels (must be `> 0`).
    ///   - bytesPerRow: Row stride in bytes; defaults to `width * 4` when `nil`.
    ///   - pixelFormat: `.rgba8Unorm` (linear data) or `.rgba8Unorm_srgb` (sRGB color).
    ///   - device: Metal device to allocate on.
    ///   - mipmapped: When `true`, generates a straight-alpha linear-light mip chain.
    ///   - alphaIsCoverage: When `mipmapped` is `true`, weights RGB by alpha (for MASK/BLEND base colors).
    ///   - blockCompress: When `true` and the device supports BC7, re-encodes the uploaded texture as BC7.
    /// - Returns: The uploaded `MTLTexture`, or `nil` if dimensions/buffer length are invalid or allocation fails.
    public static func makeTexture(
        rgba8Bytes: UnsafeRawBufferPointer,
        width: Int,
        height: Int,
        bytesPerRow: Int? = nil,
        pixelFormat: MTLPixelFormat,
        device: MTLDevice,
        mipmapped: Bool = true,
        alphaIsCoverage: Bool = false,
        blockCompress: Bool = false
    ) -> MTLTexture? {
        guard width > 0, height > 0 else { return nil }
        let minRowBytes = width * 4
        let stride = bytesPerRow ?? minRowBytes
        guard stride >= minRowBytes else { return nil }
        let requiredBytes = stride * (height - 1) + minRowBytes
        guard rgba8Bytes.count >= requiredBytes, let baseAddress = rgba8Bytes.baseAddress else {
            return nil
        }
        return finalize(
            upload(
                straightBytes: baseAddress,
                width: width,
                height: height,
                bytesPerRow: stride,
                pixelFormat: pixelFormat,
                device: device,
                mipmapped: mipmapped,
                alphaIsCoverage: alphaIsCoverage
            ),
            blockCompress: blockCompress,
            device: device
        )
    }

    /// Uploads straight-alpha RGBA8 `Data` directly to an `MTLTexture`, bypassing ImageIO / PNG decoding.
    public static func makeTexture(
        rgba8Data: Data,
        width: Int,
        height: Int,
        bytesPerRow: Int? = nil,
        pixelFormat: MTLPixelFormat,
        device: MTLDevice,
        mipmapped: Bool = true,
        alphaIsCoverage: Bool = false,
        blockCompress: Bool = false
    ) -> MTLTexture? {
        rgba8Data.withUnsafeBytes { raw in
            makeTexture(
                rgba8Bytes: raw,
                width: width,
                height: height,
                bytesPerRow: bytesPerRow,
                pixelFormat: pixelFormat,
                device: device,
                mipmapped: mipmapped,
                alphaIsCoverage: alphaIsCoverage,
                blockCompress: blockCompress
            )
        }
    }

    /// An image produced by ``decodeBitmap(from:)`` together with whether its
    /// `CGDataProvider` is guaranteed to hold a contiguous decoded bitmap
    /// constructed by this module (rather than an arbitrary or lazy `CGImage`).
    package struct DecodedImage: @unchecked Sendable {
        package let cgImage: CGImage
        package let hasDirectBitmap: Bool

        fileprivate init(cgImage: CGImage, hasDirectBitmap: Bool) {
            self.cgImage = cgImage
            self.hasDirectBitmap = hasDirectBitmap
        }
    }

    /// Decodes the first image in `data`, eagerly.
    ///
    /// Without eager decoding, ImageIO returns a lazy image and defers the
    /// decode to its first use — inside pixel conversion — where the loading
    /// thread can block on an ImageIO worker without a QoS class (flagged by
    /// the Thread Performance Checker). Materializing the decoded bitmap here
    /// keeps the work on the caller's thread at the caller's QoS and avoids a
    /// second ImageIO decode when reading straight-alpha pixels.
    package static func decodeBitmap(from data: Data) -> DecodedImage? {
        guard let imageSource = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        // Where ImageIO premultiplies, it discards RGB at zero alpha. The header alone says so.
        let deferred = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let header = CGImageSourceCreateImageAtIndex(imageSource, 0, deferred) else { return nil }
        if header.alphaInfo == .premultipliedLast || header.alphaInfo == .premultipliedFirst,
           let png = StraightAlphaPNG.decode(data), png.width == header.width, png.height == header.height,
           let provider = CGDataProvider(data: png.rgba as CFData),
           let straight = CGImage(
               width: png.width, height: png.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: png.width * 4,
               space: CGColorSpaceCreateDeviceRGB(),
               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
               provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) {
            return DecodedImage(cgImage: straight, hasDirectBitmap: true)
        }
        if let materialized = materializePixels(header) {
            return DecodedImage(cgImage: materialized, hasDirectBitmap: true)
        }
        // Re-create the source: probing index 0 with kCGImageSourceShouldCache=false
        // causes ImageIO to hand back the same uncached CGImage on subsequent calls
        // to that source, ignoring kCGImageSourceShouldCacheImmediately.
        guard let eagerSource = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options = [
            kCGImageSourceShouldCache: true,
            kCGImageSourceShouldCacheImmediately: true,
        ] as CFDictionary
        guard let eager = CGImageSourceCreateImageAtIndex(eagerSource, 0, options) else { return nil }
        return DecodedImage(cgImage: eager, hasDirectBitmap: false)
    }

    /// Convenience wrapper over ``decodeBitmap(from:)`` returning only the `CGImage`.
    package static func decodeImage(from data: Data) -> CGImage? {
        decodeBitmap(from: data)?.cgImage
    }

    /// Materializes an ImageIO-backed `CGImage` into a data-backed `CGImage`
    /// synchronously on the caller's thread, avoiding both deferred decoding
    /// and a second decode pass when reading unpremultiplied pixels.
    private static func materializePixels(_ image: CGImage) -> CGImage? {
        let width = image.width, height = image.height
        guard width > 0, height > 0,
              image.bitsPerComponent > 0, image.bitsPerPixel > 0,
              let colorSpace = image.colorSpace,
              let rawData = image.dataProvider?.data else { return nil }
        let (bitsPerRow, ov1) = width.multipliedReportingOverflow(by: image.bitsPerPixel)
        guard !ov1 else { return nil }
        let rowDataBytes = (bitsPerRow + 7) / 8
        let (strideSpan, ov2) = (height - 1).multipliedReportingOverflow(by: image.bytesPerRow)
        let (minBytes, ov3) = strideSpan.addingReportingOverflow(rowDataBytes)
        guard !ov2, !ov3,
              image.bytesPerRow >= rowDataBytes,
              CFDataGetLength(rawData) >= minBytes,
              let provider = CGDataProvider(data: rawData) else { return nil }
        return CGImage(
            width: width, height: height,
            bitsPerComponent: image.bitsPerComponent,
            bitsPerPixel: image.bitsPerPixel,
            bytesPerRow: image.bytesPerRow,
            space: colorSpace,
            bitmapInfo: image.bitmapInfo,
            provider: provider,
            decode: image.decode,
            shouldInterpolate: image.shouldInterpolate,
            intent: image.renderingIntent
        )
    }

    /// Decodes a ``DecodedImage`` from ``decodeBitmap(from:)`` and uploads it
    /// as a straight-alpha texture, keeping pixel conversion on the caller's
    /// thread when `decoded.hasDirectBitmap` holds.
    package static func makeTexture(decoded: DecodedImage,
                                    pixelFormat: MTLPixelFormat,
                                    device: MTLDevice,
                                    mipmapped: Bool = false,
                                    alphaIsCoverage: Bool = false,
                                    blockCompress: Bool = false) -> MTLTexture? {
        switch makeTextureFromStraightDecode(decoded: decoded,
                                             pixelFormat: pixelFormat,
                                             device: device,
                                             mipmapped: mipmapped,
                                             alphaIsCoverage: alphaIsCoverage,
                                             blockCompress: blockCompress) {
        case .uploaded(let texture):
            return texture
        case .uploadFailed:
            vrmLog("[TextureUploader] Straight decode succeeded but Metal texture upload failed")
            return nil
        case .conversionFailed(let status):
            vrmLog("[TextureUploader] Straight decode unavailable (vImage status \(status)); falling back to premultiplied context")
            let fallback = makeTextureFromPremultipliedContext(cgImage: decoded.cgImage,
                                                               pixelFormat: pixelFormat,
                                                               device: device,
                                                               mipmapped: mipmapped,
                                                               alphaIsCoverage: alphaIsCoverage)
            return finalize(fallback, blockCompress: blockCompress, device: device)
        }
    }

    /// Decodes `cgImage` and uploads it as a straight-alpha texture.
    ///
    /// Caller-supplied `CGImage` values may carry sub-image crops, color-key
    /// masks, or custom providers, so this overload converts through
    /// `vImageBuffer_InitWithCGImage`. Loaders that start from encoded bytes
    /// should use ``decodeBitmap(from:)`` + ``makeTexture(decoded:pixelFormat:device:mipmapped:alphaIsCoverage:blockCompress:)``.
    package static func makeTexture(cgImage: CGImage,
                                    pixelFormat: MTLPixelFormat,
                                    device: MTLDevice,
                                    mipmapped: Bool = false,
                                    alphaIsCoverage: Bool = false,
                                    blockCompress: Bool = false) -> MTLTexture? {
        makeTexture(decoded: DecodedImage(cgImage: cgImage, hasDirectBitmap: false),
                    pixelFormat: pixelFormat,
                    device: device,
                    mipmapped: mipmapped,
                    alphaIsCoverage: alphaIsCoverage,
                    blockCompress: blockCompress)
    }

    /// Converts a ``DecodedImage`` into a newly allocated straight-alpha
    /// RGBA8888 `vImage_Buffer` (DeviceRGB, unpremultiplied alpha last). The
    /// caller owns `buffer.data` and must release it with `free(_:)`.
    ///
    /// When `decoded.hasDirectBitmap` is `true`, uses
    /// `vImageConverter_CreateWithCGImageFormat` and `vImageConvert_AnyToAny`
    /// with `kvImageDoNotTile` (unless `allowTiling` is `true`), keeping
    /// conversion on the caller's thread without fanning out to vImage worker
    /// threads (`vImageBuffer_InitWithCGImage` rejects `kvImageDoNotTile` with
    /// `kvImageUnknownFlagsBit`). Otherwise, or if the direct converter fails,
    /// falls back to `vImageBuffer_InitWithCGImage` with `kvImageNoFlags`.
    package static func makeStraightRGBA8Buffer(
        from decoded: DecodedImage,
        allowTiling: Bool = false
    ) -> (buffer: vImage_Buffer, status: vImage_Error) {
        let dstColorSpace = CGColorSpaceCreateDeviceRGB()
        var dstFormat = vImage_CGImageFormat(
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            colorSpace: Unmanaged.passUnretained(dstColorSpace),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue),
            version: 0,
            decode: nil,
            renderingIntent: .defaultIntent
        )

        if decoded.hasDirectBitmap,
           let direct = convertDirectBitmapToStraightRGBA8(
               cgImage: decoded.cgImage,
               dstFormat: &dstFormat,
               dstColorSpace: dstColorSpace,
               allowTiling: allowTiling
           ) {
            return (direct, kvImageNoError)
        }

        var buffer = vImage_Buffer()
        let status: vImage_Error = withExtendedLifetime(dstColorSpace) {
            vImageBuffer_InitWithCGImage(&buffer, &dstFormat, nil, decoded.cgImage,
                                         vImage_Flags(kvImageNoFlags))
        }
        if status != kvImageNoError, let ptr = buffer.data {
            free(ptr)
            buffer.data = nil
        }
        return (buffer, status)
    }

    /// Converts an arbitrary caller-supplied `CGImage` into a straight-alpha
    /// RGBA8888 `vImage_Buffer` via `vImageBuffer_InitWithCGImage`.
    package static func makeStraightRGBA8Buffer(
        from cgImage: CGImage
    ) -> (buffer: vImage_Buffer, status: vImage_Error) {
        makeStraightRGBA8Buffer(
            from: DecodedImage(cgImage: cgImage, hasDirectBitmap: false),
            allowTiling: true
        )
    }

    private static func convertDirectBitmapToStraightRGBA8(
        cgImage: CGImage,
        dstFormat: inout vImage_CGImageFormat,
        dstColorSpace: CGColorSpace,
        allowTiling: Bool
    ) -> vImage_Buffer? {
        let width = cgImage.width
        let height = cgImage.height
        guard width > 0, height > 0,
              cgImage.bitsPerComponent > 0, cgImage.bitsPerPixel > 0,
              let bitsPerComponent = UInt32(exactly: cgImage.bitsPerComponent),
              let bitsPerPixel = UInt32(exactly: cgImage.bitsPerPixel),
              let srcColorSpace = cgImage.colorSpace,
              let cfData = cgImage.dataProvider?.data else {
            return nil
        }

        let (bitsPerRow, ov1) = width.multipliedReportingOverflow(by: cgImage.bitsPerPixel)
        guard !ov1 else { return nil }
        let rowDataBytes = (bitsPerRow + 7) / 8
        let (strideSpan, ov2) = (height - 1).multipliedReportingOverflow(by: cgImage.bytesPerRow)
        let (minBytes, ov3) = strideSpan.addingReportingOverflow(rowDataBytes)
        guard !ov2, !ov3,
              cgImage.bytesPerRow >= rowDataBytes,
              CFDataGetLength(cfData) >= minBytes,
              let srcBytes = CFDataGetBytePtr(cfData) else {
            return nil
        }

        var srcFormat = vImage_CGImageFormat(
            bitsPerComponent: bitsPerComponent,
            bitsPerPixel: bitsPerPixel,
            colorSpace: Unmanaged.passUnretained(srcColorSpace),
            bitmapInfo: cgImage.bitmapInfo,
            version: 0,
            decode: cgImage.decode,
            renderingIntent: cgImage.renderingIntent
        )

        let flags = vImage_Flags(allowTiling ? kvImageNoFlags : kvImageDoNotTile)
        var createError = kvImageNoError
        let converter: vImageConverter? = withExtendedLifetime((cgImage, srcColorSpace, dstColorSpace)) {
            vImageConverter_CreateWithCGImageFormat(
                &srcFormat,
                &dstFormat,
                nil,
                flags,
                &createError
            )?.takeRetainedValue()
        }
        guard let converter, createError == kvImageNoError else { return nil }

        var dst = vImage_Buffer()
        let allocStatus = vImageBuffer_Init(
            &dst,
            vImagePixelCount(height),
            vImagePixelCount(width),
            32,
            vImage_Flags(kvImageNoFlags)
        )
        guard allocStatus == kvImageNoError, let dstData = dst.data else { return nil }

        let convertStatus: vImage_Error = withExtendedLifetime(cfData) {
            var src = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: srcBytes),
                height: vImagePixelCount(height),
                width: vImagePixelCount(width),
                rowBytes: cgImage.bytesPerRow
            )
            return vImageConvert_AnyToAny(
                converter,
                &src,
                &dst,
                nil,
                flags
            )
        }
        guard convertStatus == kvImageNoError else {
            free(dstData)
            return nil
        }
        return dst
    }

    private enum StraightUploadResult {
        case uploaded(MTLTexture)
        case conversionFailed(vImage_Error)
        case uploadFailed
    }

    /// Decodes directly into unpremultiplied RGBA8888, so the stored bytes
    /// are the bytes the source image holds.
    private static func makeTextureFromStraightDecode(decoded: DecodedImage,
                                                      pixelFormat: MTLPixelFormat,
                                                      device: MTLDevice,
                                                      mipmapped: Bool,
                                                      alphaIsCoverage: Bool,
                                                      blockCompress: Bool) -> StraightUploadResult {
        let (buffer, status) = makeStraightRGBA8Buffer(from: decoded, allowTiling: false)
        guard status == kvImageNoError, let data = buffer.data else {
            return .conversionFailed(status == kvImageNoError ? kvImageMemoryAllocationError : status)
        }
        defer { free(data) }

        if blockCompress && !mipmapped,
           let direct = TextureBlockCompressor.makeCompressedSingleLevelTexture(
               straightBytes: data,
               width: Int(buffer.width),
               height: Int(buffer.height),
               bytesPerRow: buffer.rowBytes,
               pixelFormat: pixelFormat,
               device: device
           ) {
            return .uploaded(direct)
        }

        let uploaded = upload(straightBytes: data,
                              width: Int(buffer.width),
                              height: Int(buffer.height),
                              bytesPerRow: buffer.rowBytes,
                              pixelFormat: pixelFormat,
                              device: device,
                              mipmapped: mipmapped,
                              alphaIsCoverage: alphaIsCoverage)
        guard let texture = finalize(uploaded, blockCompress: blockCompress, device: device) else {
            return .uploadFailed
        }
        return .uploaded(texture)
    }

    /// Draws into a premultiplied bitmap context and unpremultiplies, for
    /// images `vImageBuffer_InitWithCGImage` cannot convert.
    private static func makeTextureFromPremultipliedContext(cgImage: CGImage,
                                                            pixelFormat: MTLPixelFormat,
                                                            device: MTLDevice,
                                                            mipmapped: Bool,
                                                            alphaIsCoverage: Bool) -> MTLTexture? {
        let width = cgImage.width
        let height = cgImage.height
        let bytesPerRow = width * 4
        guard let bitmapData = malloc(height * bytesPerRow) else { return nil }
        defer { free(bitmapData) }

        // `.copy` blend mode: source-over compositing destroys alpha=0 pixels.
        guard let context = CGContext(
            data: bitmapData,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        context.setBlendMode(.copy)
        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        return makeTexture(bitmapData: bitmapData,
                           width: width, height: height,
                           pixelFormat: pixelFormat,
                           device: device,
                           mipmapped: mipmapped,
                           alphaIsCoverage: alphaIsCoverage)
    }

    /// Unpremultiplies `bitmapData` in place and uploads it.
    ///
    /// - Parameters:
    ///   - bitmapData: Bitmap as decoded by `CGContext` with
    ///     `.premultipliedLast` (RGBA, 4 bytes per pixel, tightly packed rows).
    ///     Unpremultiplied in place; on return it holds straight alpha.
    ///   - width: Bitmap width in pixels.
    ///   - height: Bitmap height in pixels.
    ///   - pixelFormat: `.rgba8Unorm` or `.rgba8Unorm_srgb`.
    ///   - device: Device to allocate on.
    ///   - mipmapped: Build a full mip chain (see ``makeTexture(cgImage:pixelFormat:device:mipmapped:alphaIsCoverage:)``).
    ///   - alphaIsCoverage: Weight RGB by alpha when building the chain.
    ///   - blockCompress: When `true` and the device can sample BC,
    ///     re-encode the uploaded RGBA8 as BC7.
    /// - Returns: A texture holding the straight-alpha image, or `nil` on
    ///   allocation or unpremultiply failure.
    static func makeTexture(bitmapData: UnsafeMutableRawPointer,
                            width: Int, height: Int,
                            pixelFormat: MTLPixelFormat,
                            device: MTLDevice,
                            mipmapped: Bool = false,
                            alphaIsCoverage: Bool = false,
                            blockCompress: Bool = false) -> MTLTexture? {
        // vImageUnpremultiplyData_RGBA8888 operates in place when source and
        // destination share `data` and `rowBytes`.
        var buffer = vImage_Buffer(data: bitmapData,
                                   height: vImagePixelCount(height),
                                   width: vImagePixelCount(width),
                                   rowBytes: width * 4)
        let status = vImageUnpremultiplyData_RGBA8888(&buffer, &buffer, vImage_Flags(kvImageDoNotTile))
        guard status == kvImageNoError else { return nil }

        return finalize(
            upload(straightBytes: bitmapData,
                   width: width, height: height,
                   bytesPerRow: width * 4,
                   pixelFormat: pixelFormat,
                   device: device,
                   mipmapped: mipmapped,
                   alphaIsCoverage: alphaIsCoverage),
            blockCompress: blockCompress,
            device: device
        )
    }

    private static func finalize(_ texture: MTLTexture?,
                                 blockCompress: Bool,
                                 device: MTLDevice) -> MTLTexture? {
        guard let texture else { return nil }
        if blockCompress, let compressed = TextureBlockCompressor.compress(texture, device: device) {
            return compressed
        }
        return texture
    }

    /// Both decode paths land here with straight-alpha bytes; the sampler's
    /// mip request picks the uploader, and the material's use of the texture
    /// says whether alpha weights the chain.
    private static func upload(straightBytes: UnsafeRawPointer,
                               width: Int, height: Int,
                               bytesPerRow: Int,
                               pixelFormat: MTLPixelFormat,
                               device: MTLDevice,
                               mipmapped: Bool,
                               alphaIsCoverage: Bool) -> MTLTexture? {
        mipmapped
            ? TextureMipUploader.makeTexture(straightData: straightBytes,
                                             width: width, height: height,
                                             bytesPerRow: bytesPerRow,
                                             pixelFormat: pixelFormat,
                                             alphaIsCoverage: alphaIsCoverage,
                                             device: device)
            : makeTexture(bytes: straightBytes,
                          width: width, height: height,
                          bytesPerRow: bytesPerRow,
                          pixelFormat: pixelFormat,
                          device: device)
    }

    private static func makeTexture(bytes: UnsafeRawPointer,
                                    width: Int, height: Int,
                                    bytesPerRow: Int,
                                    pixelFormat: MTLPixelFormat,
                                    device: MTLDevice) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }

        texture.replace(region: MTLRegionMake2D(0, 0, width, height),
                        mipmapLevel: 0,
                        withBytes: bytes,
                        bytesPerRow: bytesPerRow)

        #if DEBUG
        let first = bytes.assumingMemoryBound(to: UInt8.self)
        vrmLog("[TextureUploader] First uploaded pixel RGBA: (\(first[0]), \(first[1]), \(first[2]), \(first[3]))")
        #endif

        return texture
    }
}
