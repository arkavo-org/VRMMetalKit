//
// Copyright 2025 Arkavo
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

import Foundation

/// One argument of an Open Sound Control 1.0 message.
public enum OSCArgument: Sendable, Equatable {
    case int32(Int32)
    case float32(Float)
    case string(String)
    case blob(Data)
    case int64(Int64)
    case double(Double)
    case boolean(Bool)
    case null
    case impulse

    /// Numeric value as `Float` for int32/float32/int64/double arguments, otherwise `nil`.
    public var floatValue: Float? {
        switch self {
        case .int32(let v): return Float(v)
        case .float32(let v): return v
        case .int64(let v): return Float(v)
        case .double(let v): return Float(v)
        default: return nil
        }
    }

    /// Integer value for int32/int64 arguments (float arguments are truncated), otherwise `nil`.
    public var intValue: Int? {
        switch self {
        case .int32(let v): return Int(v)
        case .int64(let v): return Int(v)
        case .float32(let v): return Int(exactly: v.rounded(.towardZero))
        case .double(let v): return Int(exactly: v.rounded(.towardZero))
        default: return nil
        }
    }

    public var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }
}

/// An OSC message: an address pattern plus typed arguments.
public struct OSCMessage: Sendable, Equatable {
    public var address: String
    public var arguments: [OSCArgument]

    public init(address: String, arguments: [OSCArgument] = []) {
        self.address = address
        self.arguments = arguments
    }

    public init(_ address: String, _ arguments: OSCArgument...) {
        self.init(address: address, arguments: arguments)
    }

    /// Encodes the message per OSC 1.0: padded address, padded type-tag string, then arguments.
    public func encode() -> Data {
        var data = Data()
        OSCCodec.appendString(address, to: &data)
        var tags = ","
        for argument in arguments {
            switch argument {
            case .int32: tags.append("i")
            case .float32: tags.append("f")
            case .string: tags.append("s")
            case .blob: tags.append("b")
            case .int64: tags.append("h")
            case .double: tags.append("d")
            case .boolean(let b): tags.append(b ? "T" : "F")
            case .null: tags.append("N")
            case .impulse: tags.append("I")
            }
        }
        OSCCodec.appendString(tags, to: &data)
        for argument in arguments {
            switch argument {
            case .int32(let v): OSCCodec.appendBigEndian(UInt32(bitPattern: v), to: &data)
            case .float32(let v): OSCCodec.appendBigEndian(v.bitPattern, to: &data)
            case .string(let s): OSCCodec.appendString(s, to: &data)
            case .blob(let b):
                OSCCodec.appendBigEndian(UInt32(b.count), to: &data)
                data.append(b)
                OSCCodec.pad(&data)
            case .int64(let v): OSCCodec.appendBigEndian(UInt64(bitPattern: v), to: &data)
            case .double(let v): OSCCodec.appendBigEndian(v.bitPattern, to: &data)
            case .boolean, .null, .impulse: break
            }
        }
        return data
    }
}

/// An OSC bundle: a time tag plus nested packets.
public struct OSCBundle: Sendable, Equatable {
    /// NTP time tag; `1` means "immediately".
    public var timeTag: UInt64
    public var elements: [OSCPacket]

    public init(timeTag: UInt64 = 1, elements: [OSCPacket]) {
        self.timeTag = timeTag
        self.elements = elements
    }

    public func encode() -> Data {
        var data = Data()
        OSCCodec.appendString("#bundle", to: &data)
        OSCCodec.appendBigEndian(timeTag, to: &data)
        for element in elements {
            let encoded = element.encode()
            OSCCodec.appendBigEndian(UInt32(encoded.count), to: &data)
            data.append(encoded)
        }
        return data
    }
}

/// A decoded OSC datagram: either a single message or a bundle.
public indirect enum OSCPacket: Sendable, Equatable {
    case message(OSCMessage)
    case bundle(OSCBundle)

    /// Nesting depth past which ``decode(_:)`` rejects a bundle. Real senders nest one or two levels.
    public static let maxBundleDepth = 8

    /// Every message in the packet, bundles flattened in order.
    public var messages: [OSCMessage] {
        var result: [OSCMessage] = []
        var stack: [OSCPacket] = [self]
        while let packet = stack.popLast() {
            switch packet {
            case .message(let m): result.append(m)
            case .bundle(let b): stack.append(contentsOf: b.elements.reversed())
            }
        }
        return result
    }

    public func encode() -> Data {
        switch self {
        case .message(let m): return m.encode()
        case .bundle(let b): return b.encode()
        }
    }

    /// Decodes one datagram without copying `data` into an intermediate `[UInt8]`.
    /// Bundles nested deeper than ``maxBundleDepth`` are rejected.
    public static func decode(_ data: Data) throws -> OSCPacket {
        try data.withUnsafeBytes { rawBuf in
            var reader = OSCReader(buffer: rawBuf, fullData: data, start: 0, end: rawBuf.count)
            return try decode(&reader, depth: 0)
        }
    }

    private static func decode(_ reader: inout OSCReader, depth: Int) throws -> OSCPacket {
        guard let first = reader.peekByte() else { throw OSCDecodingError.truncated }
        if first == UInt8(ascii: "#") {
            guard depth < maxBundleDepth else { throw OSCDecodingError.bundleTooDeep(maxBundleDepth) }
            let marker = try reader.readString()
            guard marker == "#bundle" else { throw OSCDecodingError.malformedBundle }
            let timeTag: UInt64 = try reader.readBigEndian()
            var elements: [OSCPacket] = []
            while reader.remaining > 0 {
                let size = Int(try reader.readBigEndian() as UInt32)
                guard size <= reader.remaining else { throw OSCDecodingError.truncated }
                var sub = reader.subreader(count: size)
                elements.append(try decode(&sub, depth: depth + 1))
            }
            return .bundle(OSCBundle(timeTag: timeTag, elements: elements))
        }

        let address = try reader.readString()
        guard address.hasPrefix("/") else { throw OSCDecodingError.malformedAddress(address) }
        var arguments: [OSCArgument] = []
        if reader.remaining > 0 {
            let tags = try reader.readString()
            guard tags.hasPrefix(",") else { throw OSCDecodingError.malformedTypeTags(tags) }
            for tag in tags.dropFirst() {
                switch tag {
                case "i": arguments.append(.int32(Int32(bitPattern: try reader.readBigEndian())))
                case "f": arguments.append(.float32(Float(bitPattern: try reader.readBigEndian())))
                case "s", "S": arguments.append(.string(try reader.readString()))
                case "b":
                    let size = Int(try reader.readBigEndian() as UInt32)
                    guard size <= reader.remaining else { throw OSCDecodingError.truncated }
                    let bytes = reader.readBytes(size)
                    reader.skipPadding(after: size)
                    arguments.append(.blob(bytes))
                case "h": arguments.append(.int64(Int64(bitPattern: try reader.readBigEndian())))
                case "d": arguments.append(.double(Double(bitPattern: try reader.readBigEndian())))
                case "T": arguments.append(.boolean(true))
                case "F": arguments.append(.boolean(false))
                case "N": arguments.append(.null)
                case "I": arguments.append(.impulse)
                default: throw OSCDecodingError.unsupportedTypeTag(tag)
                }
            }
        }
        return .message(OSCMessage(address: address, arguments: arguments))
    }
}

public enum OSCDecodingError: Error, Equatable, LocalizedError {
    case truncated
    case malformedAddress(String)
    case malformedTypeTags(String)
    case malformedBundle
    case bundleTooDeep(Int)
    case unsupportedTypeTag(Character)

    public var errorDescription: String? {
        switch self {
        case .truncated:
            return "OSC packet ended before a complete value was read. Check that the sender pads strings and blobs to 4 bytes (OSC 1.0 §1). Spec: https://opensoundcontrol.stanford.edu/spec-1_0.html"
        case .malformedAddress(let a):
            return "OSC address '\(a)' must start with '/'. Spec: https://opensoundcontrol.stanford.edu/spec-1_0.html"
        case .malformedTypeTags(let t):
            return "OSC type-tag string '\(t)' must start with ','. Spec: https://opensoundcontrol.stanford.edu/spec-1_0.html"
        case .malformedBundle:
            return "OSC bundle must begin with '#bundle'. Spec: https://opensoundcontrol.stanford.edu/spec-1_0.html"
        case .bundleTooDeep(let limit):
            return "OSC bundle nesting exceeds \(limit) levels; the packet was rejected as malformed or hostile. Real senders nest one or two levels. Spec: https://opensoundcontrol.stanford.edu/spec-1_0.html"
        case .unsupportedTypeTag(let c):
            return "OSC type tag '\(c)' is not supported (supported: i f s b h d T F N I). Spec: https://opensoundcontrol.stanford.edu/spec-1_0.html"
        }
    }
}

// MARK: - Codec helpers

enum OSCCodec {
    static func pad(_ data: inout Data) {
        let remainder = data.count % 4
        if remainder != 0 {
            data.append(contentsOf: [UInt8](repeating: 0, count: 4 - remainder))
        }
    }

    static func appendString(_ s: String, to data: inout Data) {
        s.utf8.withContiguousStorageIfAvailable { buf in
            data.append(buf)
        } ?? data.append(contentsOf: s.utf8)
        data.append(0)
        pad(&data)
    }

    static func appendBigEndian<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        var be = value.bigEndian
        withUnsafeBytes(of: &be) { data.append(contentsOf: $0) }
    }
}

/// Zero-copy cursor over an `UnsafeRawBufferPointer` backed by `Data`.
struct OSCReader {
    private let buffer: UnsafeRawBufferPointer
    private let fullData: Data
    private var cursor: Int
    private let end: Int

    init(buffer: UnsafeRawBufferPointer, fullData: Data, start: Int, end: Int) {
        self.buffer = buffer
        self.fullData = fullData
        self.cursor = start
        self.end = end
    }

    var remaining: Int { end - cursor }

    @inline(__always)
    func peekByte() -> UInt8? {
        cursor < end ? buffer[cursor] : nil
    }

    /// A reader over the next `count` bytes; advances this reader past them.
    mutating func subreader(count: Int) -> OSCReader {
        let sub = OSCReader(buffer: buffer, fullData: fullData, start: cursor, end: cursor + count)
        cursor += count
        return sub
    }

    mutating func readBytes(_ count: Int) -> Data {
        let baseStart = fullData.startIndex + cursor
        let slice = Data(fullData[baseStart..<(baseStart + count)])
        cursor += count
        return slice
    }

    @inline(__always)
    mutating func skipPadding(after size: Int) {
        let remainder = size & 3
        if remainder != 0 {
            cursor = min(end, cursor + 4 - remainder)
        }
    }

    mutating func readString() throws -> String {
        guard let base = buffer.baseAddress else { throw OSCDecodingError.truncated }
        let searchLen = end - cursor
        guard searchLen > 0,
              let zeroPtr = memchr(base.advanced(by: cursor), 0, searchLen) else {
            throw OSCDecodingError.truncated
        }
        let strLen = base.advanced(by: cursor).distance(to: UnsafeRawPointer(zeroPtr))
        let slice = UnsafeBufferPointer(
            start: base.advanced(by: cursor).assumingMemoryBound(to: UInt8.self),
            count: strLen
        )
        let s = String(decoding: slice, as: UTF8.self)
        let consumed = strLen + 1
        cursor += consumed
        skipPadding(after: consumed)
        return s
    }

    @inline(__always)
    mutating func readBigEndian<T: FixedWidthInteger>() throws -> T {
        let size = MemoryLayout<T>.size
        guard remaining >= size, let base = buffer.baseAddress else {
            throw OSCDecodingError.truncated
        }
        let raw = base.loadUnaligned(fromByteOffset: cursor, as: T.self)
        cursor += size
        return T(bigEndian: raw)
    }
}
