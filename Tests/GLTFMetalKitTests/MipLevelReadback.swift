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

/// Reads one mip level of a 4-byte-per-pixel texture through a GPU blit,
/// tightly packed.
///
/// `MTLTexture.getBytes` ignores `mipmapLevel` on the iOS simulator and
/// returns level 0 for every level; a blit returns the requested level on
/// every platform.
func readMipLevel(_ texture: MTLTexture, _ level: Int,
                  file: StaticString = #filePath, line: UInt = #line) throws -> [UInt8] {
    let width = max(1, texture.width >> level)
    let height = max(1, texture.height >> level)
    let bytesPerRow = width * 4
    let byteCount = bytesPerRow * height

    let buffer = try XCTUnwrap(
        texture.device.makeBuffer(length: byteCount, options: .storageModeShared), file: file, line: line)
    let queue = try XCTUnwrap(texture.device.makeCommandQueue(), file: file, line: line)
    let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer(), file: file, line: line)
    let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder(), file: file, line: line)
    blit.copy(from: texture, sourceSlice: 0, sourceLevel: level,
              sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
              sourceSize: MTLSize(width: width, height: height, depth: 1),
              to: buffer, destinationOffset: 0,
              destinationBytesPerRow: bytesPerRow, destinationBytesPerImage: byteCount)
    blit.endEncoding()
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    if let error = commandBuffer.error { throw error }

    return [UInt8](UnsafeRawBufferPointer(start: buffer.contents(), count: byteCount))
}
