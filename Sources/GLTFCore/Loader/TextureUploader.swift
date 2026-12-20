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

    /// Decodes the first image in `data`, eagerly.
    ///
    /// Without `kCGImageSourceShouldCacheImmediately`, ImageIO returns a lazy
    /// image and defers the decode to its first use — inside
    /// `vImageBuffer_InitWithCGImage` — where the loading thread blocks on an
    /// ImageIO worker with no QoS class (a priority inversion the Thread
    /// Performance Checker flags). Decoding here keeps the work on the
    /// caller's thread at the caller's QoS.
    package static func decodeImage(from data: Data) -> CGImage? {
        guard let imageSource = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options = [kCGImageSourceShouldCacheImmediately: true] as CFDictionary
        func decoded() -> CGImage? { CGImageSourceCreateImageAtIndex(imageSource, 0, options) }
        // Where ImageIO premultiplies, it discards RGB at zero alpha. The header alone says so.
        let deferred = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let header = CGImageSourceCreateImageAtIndex(imageSource, 0, deferred) else { return nil }
        guard header.alphaInfo == .premultipliedLast || header.alphaInfo == .premultipliedFirst,
              let png = StraightAlphaPNG.decode(data), png.width == header.width, png.height == header.height,
              let provider = CGDataProvider(data: png.rgba as CFData) else { return decoded() }
        return CGImage(
            width: png.width, height: png.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: png.width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
            provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent) ?? decoded()
    }

    /// Decodes `cgImage` and uploads it as a straight-alpha texture.
    ///
    /// - Parameters:
    ///   - cgImage: Decoded image, typically from `CGImageSource`.
    ///   - pixelFormat: `.rgba8Unorm` or `.rgba8Unorm_srgb`.
    ///   - device: Device to allocate on.
    ///   - mipmapped: Build a full mip chain (the glTF sampler's call — see
    ///     ``TextureLoader/samplerRequestsMipmaps(_:)``). Level 0 stores the
    ///     decoded bytes either way; see ``TextureMipUploader`` for how the
    ///     chain keeps straight alpha without transparent-texel bleed.
    ///   - alphaIsCoverage: When building a chain, weight RGB by alpha
    ///     (base color of a MASK/BLEND material — see
    ///     ``TextureLoader/textureAlphaIsCoverage(_:in:)``); otherwise
    ///     every channel filters independently. Ignored without a chain.
    ///   - blockCompress: When `true` and the device can sample BC,
    ///     re-encode the uploaded RGBA8 as BC7 (issue #359). Linear
    ///     callers should leave this off.
    /// - Returns: A texture holding the straight-alpha image, or `nil` if
    ///   both the straight decode and the premultiplied fallback fail.
    package static func makeTexture(cgImage: CGImage,
                                    pixelFormat: MTLPixelFormat,
                                    device: MTLDevice,
                                    mipmapped: Bool = false,
                                    alphaIsCoverage: Bool = false,
                                    blockCompress: Bool = false) -> MTLTexture? {
        if let decoded = makeTextureFromStraightDecode(cgImage: cgImage,
                                                       pixelFormat: pixelFormat,
                                                       device: device,
                                                       mipmapped: mipmapped,
                                                       alphaIsCoverage: alphaIsCoverage,
                                                       blockCompress: blockCompress) {
            return decoded
        }
        vrmLog("[TextureUploader] Straight decode unavailable for this image; falling back to premultiplied context")
        let fallback = makeTextureFromPremultipliedContext(cgImage: cgImage,
                                                           pixelFormat: pixelFormat,
                                                           device: device,
                                                           mipmapped: mipmapped,
                                                           alphaIsCoverage: alphaIsCoverage)
        return finalize(fallback, blockCompress: blockCompress, device: device)
    }

    /// Decodes directly into unpremultiplied RGBA8888, so the stored bytes
    /// are the bytes the source image holds.
    private static func makeTextureFromStraightDecode(cgImage: CGImage,
                                                      pixelFormat: MTLPixelFormat,
                                                      device: MTLDevice,
                                                      mipmapped: Bool,
                                                      alphaIsCoverage: Bool,
                                                      blockCompress: Bool) -> MTLTexture? {
        guard var format = vImage_CGImageFormat(
            bitsPerComponent: 8,
            bitsPerPixel: 32,
            colorSpace: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue
                | CGBitmapInfo.byteOrder32Big.rawValue),
            renderingIntent: .defaultIntent
        ) else { return nil }

        var buffer = vImage_Buffer()
        // kvImageDoNotTile: vImage's internal tiling fans out to worker threads
        // with no QoS class, and the loading thread (user-initiated) blocks on
        // them — a priority inversion the Thread Performance Checker flags.
        // Callers already parallelize across textures, so stay on this thread.
        let status = vImageBuffer_InitWithCGImage(&buffer, &format, nil, cgImage,
                                                  vImage_Flags(kvImageDoNotTile))
        guard status == kvImageNoError, let data = buffer.data else { return nil }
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
            return direct
        }

        let uploaded = upload(straightBytes: data,
                              width: Int(buffer.width),
                              height: Int(buffer.height),
                              bytesPerRow: buffer.rowBytes,
                              pixelFormat: pixelFormat,
                              device: device,
                              mipmapped: mipmapped,
                              alphaIsCoverage: alphaIsCoverage)
        return finalize(uploaded, blockCompress: blockCompress, device: device)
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
