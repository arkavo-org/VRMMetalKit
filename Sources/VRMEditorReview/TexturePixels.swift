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
import Foundation
import ImageIO
import Metal
import VRMMetalKit

/// Reads a file's embedded images as straight-alpha RGBA8.
enum TexturePixels {
    static func read(document: GLTFDocument, binary: Data?, device: MTLDevice) async throws -> [Int: VRMPreloadedTexture] {
        var result: [Int: VRMPreloadedTexture] = [:]
        for (index, texture) in (document.textures ?? []).enumerated() {
            guard let source = texture.source, let images = document.images, images.indices.contains(source),
                  let viewIndex = images[source].bufferView, let views = document.bufferViews, views.indices.contains(viewIndex),
                  let binary else { continue }
            let offset = views[viewIndex].byteOffset ?? 0, length = views[viewIndex].byteLength
            guard offset >= 0, length > 0, length <= binary.count, offset <= binary.count - length else {
                throw ReviewError("Image \(source) lies outside the file's binary chunk.")
            }
            let start = binary.startIndex + offset
            let encoded = binary.subdata(in: start..<start + length)
            guard let decoder = CGImageSourceCreateWithData(encoded as CFData, nil),
                  let image = CGImageSourceCreateImageAtIndex(decoder, 0, nil),
                  var format = vImage_CGImageFormat(
                    bitsPerComponent: 8, bitsPerPixel: 32, colorSpace: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)) else {
                throw ReviewError("Image \(source) could not be decoded.")
            }
            var buffer = vImage_Buffer()
            guard vImageBuffer_InitWithCGImage(&buffer, &format, nil, image, vImage_Flags(kvImageNoFlags)) == kvImageNoError,
                  let data = buffer.data else { throw ReviewError("Image \(source) could not be converted to RGBA8.") }
            defer { free(data) }
            result[index] = .rgba8(
                data: Data(bytes: data, count: buffer.rowBytes * Int(buffer.height)),
                width: Int(buffer.width), height: Int(buffer.height), bytesPerRow: buffer.rowBytes)
        }
        return result
    }
}
