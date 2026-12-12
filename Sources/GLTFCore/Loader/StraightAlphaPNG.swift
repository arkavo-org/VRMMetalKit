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

import Compression
import Foundation
import zlib

/// Non-interlaced PNGs whose unassociated colour would be lost by premultiplication.
struct StraightAlphaPNG {
    let width: Int
    let height: Int
    let rgba: Data

    static func decode(_ data: Data) -> Self? {
        data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) -> Self? in
            guard bytes.count >= 33, bytes.loadUnaligned(as: UInt64.self).bigEndian == 0x89504E470D0A1A0A else {
                return nil
            }
            func word(_ offset: Int) -> UInt32 {
                bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self).bigEndian
            }
            guard word(8) == 13, word(12) == 0x49484452, bytes[24] == 8,
                  bytes[26] == 0, bytes[27] == 0, bytes[28] == 0 else { return nil }
            let width = Int(word(16)), height = Int(word(20)), type = bytes[25]
            // Bounds both the Metal texture and all row and image products below.
            guard (1...16384).contains(width), (1...16384).contains(height) else { return nil }
            let channels: Int
            switch type {
            case 0, 3: channels = 1
            case 2: channels = 3
            case 4: channels = 2
            case 6: channels = 4
            default: return nil
            }

            var palette: [SIMD4<UInt8>] = []
            var transparent: SIMD3<UInt8>?
            var compressed = Data()
            var offset = 8
            var started = false, ended = false
            while bytes.count - offset >= 12 {
                let length = Int(word(offset)), tag = word(offset + 4)
                guard length <= Int(Int32.max), length <= bytes.count - offset - 12 else { return nil }
                let start = offset + 8, end = start + length
                let chunk = bytes.baseAddress!.advanced(by: offset + 4).assumingMemoryBound(to: UInt8.self)
                guard crc32(0, chunk, UInt32(length + 4)) == word(end) else { return nil }
                if started && tag != 0x49444154 { ended = true }
                switch tag {
                case 0x49484452: // IHDR
                    guard offset == 8 else { return nil }
                case 0x504C5445: // PLTE
                    guard !started, palette.isEmpty, transparent == nil, type != 0, type != 4,
                          (3...768).contains(length), length.isMultiple(of: 3) else { return nil }
                    for i in stride(from: start, to: end, by: 3) {
                        palette.append([bytes[i], bytes[i + 1], bytes[i + 2], 255])
                    }
                case 0x74524E53: // tRNS
                    guard !started, transparent == nil else { return nil }
                    switch type {
                    case 0 where length == 2 && bytes[start] == 0:
                        transparent = SIMD3(repeating: bytes[start + 1])
                    case 2 where length == 6 && bytes[start] == 0 && bytes[start + 2] == 0 && bytes[start + 4] == 0:
                        transparent = [bytes[start + 1], bytes[start + 3], bytes[start + 5]]
                    case 3 where length > 0 && length <= palette.count:
                        for i in 0..<length { palette[i].w = bytes[start + i] }
                        transparent = .zero
                    default: return nil
                    }
                case 0x49444154: // IDAT
                    guard !ended, type == 4 || type == 6 || transparent != nil else { return nil }
                    started = true
                    compressed.append(chunk + 4, count: length)
                case 0x49454E44: // IEND
                    guard length == 0, end + 4 == bytes.count, compressed.count > 6 else { return nil }
                    return inflate(compressed, width: width, height: height, channels: channels,
                                   type: type, palette: palette, transparent: transparent)
                case 0x69434350: return nil // iCCP needs colour management
                default:
                    guard tag & 0x20000000 != 0, tag & 0x2000 == 0,
                          (0..<4).allSatisfy({ (65...90).contains(chunk[$0] & 0xDF) }) else { return nil }
                }
                offset = end + 4
            }
            return nil
        }
    }

    private static func inflate(
        _ compressed: Data, width: Int, height: Int, channels: Int, type: UInt8,
        palette: [SIMD4<UInt8>], transparent: SIMD3<UInt8>?
    ) -> Self? {
        compressed.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) -> Self? in
            // Compression consumes raw DEFLATE. Validate the zlib wrapper separately.
            guard bytes[0] & 15 == 8, bytes[0] >> 4 <= 7, bytes[1] & 32 == 0,
                  (Int(bytes[0]) * 256 + Int(bytes[1])) % 31 == 0 else { return nil }
            let rowBytes = width * channels + 1
            let rows = UnsafeMutablePointer<UInt8>.allocate(capacity: 2 * rowBytes)
            defer { rows.deallocate() }
            let source = bytes.baseAddress!.advanced(by: 2).assumingMemoryBound(to: UInt8.self)
            var stream = compression_stream(dst_ptr: rows, dst_size: 0, src_ptr: source, src_size: 0, state: nil)
            guard compression_stream_init(&stream, COMPRESSION_STREAM_DECODE, COMPRESSION_ZLIB) == COMPRESSION_STATUS_OK
            else { return nil }
            defer { compression_stream_destroy(&stream) }
            stream.src_ptr = source
            stream.src_size = bytes.count - 6
            rows.initialize(repeating: 0, count: rowBytes)
            var previous = rows, row = rows + rowBytes
            let size = width * height * 4
            guard let pixels = malloc(size) else { return nil }
            var transferred = false
            defer { if !transferred { free(pixels) } }
            var checksum: uLong = 1
            let flags = Int32(COMPRESSION_STREAM_FINALIZE.rawValue)
            var status = COMPRESSION_STATUS_OK
            for y in 0..<height {
                stream.dst_ptr = row
                stream.dst_size = rowBytes
                guard status == COMPRESSION_STATUS_OK else { return nil }
                status = compression_stream_process(&stream, flags)
                guard status != COMPRESSION_STATUS_ERROR, stream.dst_size == 0 else { return nil }
                checksum = adler32(checksum, row, UInt32(rowBytes))
                guard unfilter(row, previous, rowBytes, channels) else { return nil }
                let output = pixels.advanced(by: y * width * 4)
                if type == 6 {
                    memcpy(output, row + 1, width * 4)
                } else {
                    let dest = output.assumingMemoryBound(to: SIMD4<UInt8>.self)
                    for x in 0..<width {
                        let p = row + 1 + x * channels
                        switch type {
                        case 3:
                            guard Int(p[0]) < palette.count else { return nil }
                            dest[x] = palette[Int(p[0])]
                        case 4:
                            dest[x] = [p[0], p[0], p[0], p[1]]
                        default:
                            let rgb: SIMD3<UInt8> = type == 0 ? SIMD3(repeating: p[0]) : [p[0], p[1], p[2]]
                            dest[x] = SIMD4(rgb, rgb == transparent ? 0 : 255)
                        }
                    }
                }
                swap(&row, &previous)
            }
            if status == COMPRESSION_STATUS_OK {
                stream.dst_ptr = row
                stream.dst_size = 1
                status = compression_stream_process(&stream, flags)
                guard stream.dst_size == 1 else { return nil }
            }
            guard status == COMPRESSION_STATUS_END, stream.src_size == 0,
                  checksum == bytes.loadUnaligned(fromByteOffset: bytes.count - 4, as: UInt32.self).bigEndian
            else { return nil }
            transferred = true
            return Self(width: width, height: height, rgba: Data(bytesNoCopy: pixels, count: size, deallocator: .free))
        }
    }

    private static func unfilter(
        _ row: UnsafeMutablePointer<UInt8>, _ up: UnsafePointer<UInt8>, _ end: Int, _ stride: Int
    ) -> Bool {
        switch row[0] {
        case 0: break
        case 1:
            for i in (1 + stride)..<end { row[i] &+= row[i - stride] }
        case 2:
            for i in 1..<end { row[i] &+= up[i] }
        case 3:
            for i in 1...stride { row[i] &+= up[i] >> 1 }
            for i in (1 + stride)..<end { row[i] &+= UInt8((Int(row[i - stride]) + Int(up[i])) >> 1) }
        case 4:
            for i in 1...stride { row[i] &+= up[i] }
            for i in (1 + stride)..<end {
                let a = Int(row[i - stride]), b = Int(up[i]), c = Int(up[i - stride])
                let pa = abs(b - c), pb = abs(a - c), pc = abs(a + b - 2 * c)
                row[i] &+= UInt8(pa <= pb && pa <= pc ? a : pb <= pc ? b : c)
            }
        default: return false
        }
        return true
    }
}
