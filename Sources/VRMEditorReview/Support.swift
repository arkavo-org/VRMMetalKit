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
import AVFoundation
import CoreGraphics
import CoreText
import Foundation
import Metal
import VRMMetalKit
import simd

struct ReviewError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

/// Renderer, lights and targets every command shares, so their images are comparable.
enum Studio {
    static func config(samples: Int, synchronousSprings: Bool = true) -> RendererConfig {
        var config = RendererConfig(synchronousSpringBone: synchronousSprings)
        config.colorPixelFormat = .bgra8Unorm
        config.sampleCount = samples
        config.alphaToCoverageForMASK = samples > 1
        return config
    }

    static func renderer(_ model: VRMModel, device: MTLDevice, config: RendererConfig) -> VRMRenderer {
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = model.springBone != nil
        renderer.loadModel(model)
        renderer.simulationDeltaTime = 1.0 / 60.0
        light(renderer)
        return renderer
    }

    static func light(_ renderer: VRMRenderer) {
        renderer.setLight(0, direction: [0.25, -0.35, -0.9], color: [1, 0.98, 0.95], intensity: 1)
        renderer.setLight(1, direction: [-0.7, -0.1, -0.6], color: [0.75, 0.82, 1], intensity: 0.35)
        renderer.disableLight(2)
        renderer.setAmbientColor([0.18, 0.18, 0.2])
        // Authored intensities as three-vrm and UniVRM show them.
        renderer.setLightNormalizationMode(.radiometric)
    }

    static func bone(_ model: VRMModel, _ bone: VRMHumanoidBone) -> SIMD3<Float>? {
        model.humanoid?.getBoneNode(bone).flatMap { model.nodes.indices.contains($0) ? model.nodes[$0].worldPosition : nil }
    }

    /// Head and shoulders, `side` metres tall, from `direction` in VRM 1.0 axes.
    static func portrait(_ model: VRMModel, direction: SIMD3<Float> = [0, 0, 1], side: Float = 0.62) -> VRMReviewCamera {
        let head = bone(model, .head) ?? [0, 1.4, 0]
        let turn: Float = model.specVersion == .v0_0 ? -1 : 1
        return VRMReviewCamera(target: head + [0, 0.04, 0], direction: direction * [turn, 1, turn], height: side)
    }
}

enum Images {
    static func labelled(_ frame: VRMCapturedFrame, _ label: String) throws -> CGImage {
        guard let image = frame.makeCGImage() else { throw ReviewError("Could not wrap a captured frame as an image.") }
        return try sheet([(image, label)], columns: 1)
    }

    /// Tiles images under their labels.
    static func sheet(_ tiles: [(CGImage, String)], columns: Int) throws -> CGImage {
        let strip = 34
        let width = tiles.map(\.0.width).max() ?? 0, height = (tiles.map(\.0.height).max() ?? 0) + strip
        let rows = (tiles.count + columns - 1) / columns
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(
                data: nil, width: width * columns, height: height * rows, bitsPerComponent: 8, bytesPerRow: 0,
                space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else {
            throw ReviewError("Could not create a \(width * columns)x\(height * rows) image sheet.")
        }
        context.setFillColor(CGColor(gray: 0.12, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width * columns, height: height * rows))
        for (index, (image, label)) in tiles.enumerated() {
            let x = index % columns * width, y = (rows - 1 - index / columns) * height
            context.draw(image, in: CGRect(x: x, y: y, width: image.width, height: image.height))
            let font = CTFontCreateWithName("Helvetica" as CFString, 16, nil)
            let text = NSAttributedString(string: label, attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(gray: 0.95, alpha: 1),
            ])
            context.textPosition = CGPoint(x: x + 10, y: y + height - strip + 11)
            CTLineDraw(CTLineCreateWithAttributedString(text), context)
        }
        guard let result = context.makeImage() else { throw ReviewError("Could not finish an image sheet.") }
        return result
    }

    static func write(_ image: CGImage, to url: URL) throws {
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
            throw ReviewError("Could not create \(url.path). Check that the output folder is writable.")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw ReviewError("Could not write \(url.path).") }
    }

    /// Per-channel difference of two frames, multiplied by `gain` so one step is visible.
    static func difference(_ a: VRMCapturedFrame, _ b: VRMCapturedFrame, gain: Int) -> CGImage? {
        var bytes = [UInt8](repeating: 255, count: a.rgba.count)
        for index in bytes.indices where index % 4 != 3 {
            bytes[index] = UInt8(min(255, abs(Int(a.rgba[index]) - Int(b.rgba[index])) * gain))
        }
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: Data(bytes) as CFData) else { return nil }
        return CGImage(
            width: a.width, height: a.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: a.width * 4,
            space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}

/// Writes captured frames to an H.264 movie.
final class Movie {
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let frameRate: Int32
    private var count: Int64 = 0

    init(url: URL, width: Int, height: Int, frameRate: Int32 = 60) throws {
        if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
        writer = try AVAssetWriter(url: url, fileType: .mp4)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 12_000_000],
        ])
        input.expectsMediaDataInRealTime = false
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height,
        ])
        self.frameRate = frameRate
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? ReviewError("Could not start writing \(url.path).") }
        writer.startSession(atSourceTime: .zero)
    }

    func append(_ image: CGImage) async throws {
        while !input.isReadyForMoreMediaData {
            if writer.status == .failed { throw writer.error ?? ReviewError("The movie writer failed.") }
            try await Task.sleep(for: .milliseconds(2))
        }
        var buffer: CVPixelBuffer?
        guard let pool = adaptor.pixelBufferPool,
              CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer) == kCVReturnSuccess, let buffer else {
            throw ReviewError("Could not allocate a movie frame.")
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer), width: CVPixelBufferGetWidth(buffer),
            height: CVPixelBufferGetHeight(buffer), bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue) else {
            throw ReviewError("Could not draw a movie frame.")
        }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        guard adaptor.append(buffer, withPresentationTime: CMTime(value: count, timescale: frameRate)) else {
            throw writer.error ?? ReviewError("The movie writer rejected a frame.")
        }
        count += 1
    }

    func finish() async throws {
        input.markAsFinished()
        await writer.finishWriting()
        if writer.status != .completed { throw writer.error ?? ReviewError("The movie was not completed.") }
    }
}

/// Edits the JSON of a VRM 1.0 GLB, standing in for an authoring tool's export.
enum GLBPatch {
    static func retint(_ data: Data, material index: Int, base: [Double], shade: [Double]) throws -> Data {
        func word(_ offset: Int) throws -> Int {
            guard offset + 4 <= data.count else { throw ReviewError("The GLB header is truncated.") }
            return Int(data[data.startIndex + offset..<data.startIndex + offset + 4].reversed().reduce(UInt32(0)) { $0 << 8 | UInt32($1) })
        }
        guard try word(0) == 0x4654_6C67, try word(16) == 0x4E4F_534A else { throw ReviewError("The model is not a binary glTF file.") }
        let length = try word(12)
        guard 20 + length <= data.count else { throw ReviewError("The GLB JSON chunk is truncated.") }
        let json = data.subdata(in: data.startIndex + 20..<data.startIndex + 20 + length)
        guard var root = try JSONSerialization.jsonObject(with: json) as? [String: Any],
              var materials = root["materials"] as? [[String: Any]], materials.indices.contains(index),
              (root["extensions"] as? [String: Any])?["VRMC_vrm"] != nil else {
            throw ReviewError("The export step needs a VRM 1.0 file that has material \(index).")
        }
        var pbr = materials[index]["pbrMetallicRoughness"] as? [String: Any] ?? [:]
        pbr["baseColorFactor"] = base
        materials[index]["pbrMetallicRoughness"] = pbr
        if var extensions = materials[index]["extensions"] as? [String: Any],
           var mtoon = extensions["VRMC_materials_mtoon"] as? [String: Any] {
            mtoon["shadeColorFactor"] = shade
            extensions["VRMC_materials_mtoon"] = mtoon
            materials[index]["extensions"] = extensions
        }
        root["materials"] = materials
        var chunk = try JSONSerialization.data(withJSONObject: root)
        while chunk.count % 4 != 0 { chunk.append(0x20) }
        let rest = data.suffix(from: data.startIndex + 20 + length)
        var result = Data()
        for value in [0x4654_6C67, 2, 20 + chunk.count + rest.count, chunk.count, 0x4E4F_534A] {
            withUnsafeBytes(of: UInt32(value).littleEndian) { result.append(contentsOf: $0) }
        }
        return result + chunk + rest
    }
}

func writeJSON(_ value: some Encodable, to url: URL) throws {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
    try encoder.encode(value).write(to: url)
}
