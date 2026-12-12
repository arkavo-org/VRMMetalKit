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
import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd

/// A slice of the MToon result, for finding which term two images disagree in.
public enum VRMCaptureLayer: String, Sendable, CaseIterable, Codable {
    /// The displayed image.
    case beauty
    /// Surfaces without outline hulls.
    case surfacesOnly = "surfaces-only"
    /// Base colour factor times texture.
    case baseColor = "base-color"
    /// Shade multiply texture, grey where a material has none.
    case shadeTexture = "shade-texture"
    /// Toon ramp of the key light.
    case shadingRamp = "shading-ramp"
    /// Matcap texture lookup, black where a material has none.
    case matcap
    /// Alpha after the cutout test.
    case alpha
    /// World normals.
    case normals

    var debugMode: Int32 {
        switch self {
        case .beauty, .surfacesOnly: 0
        case .baseColor: 12
        case .shadeTexture: 31
        case .shadingRamp: 14
        case .matcap: 32
        case .alpha: 26
        case .normals: 5
        }
    }
}

/// Pixels of one finished frame, with what was drawn in it.
public struct VRMCapturedFrame: Sendable {
    public let width: Int
    public let height: Int
    /// RGBA8 rows from the top, as stored in the render target.
    public let rgba: [UInt8]
    /// `true` when the stored values are linear light encoded by an sRGB target format.
    public let isSRGBTarget: Bool
    /// One entry per avatar drawn, in the order given.
    public let drawn: [VRMDrawnFrame]
    public let layer: VRMCaptureLayer

    /// The frame as displayed: MToon output is display-referred, so values are tagged sRGB.
    public func makeCGImage() -> CGImage? {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4, space: space,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue), provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    /// Writes an opaque PNG.
    public func writePNG(to url: URL) throws {
        guard let image = makeCGImage(),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil) else {
            throw VRMEditorViewportError.allocationFailed("PNG at \(url.path)")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw VRMEditorViewportError.allocationFailed("PNG at \(url.path)")
        }
    }
}

/// How far two captures of the same size are apart.
public struct VRMFrameDifference: Sendable, Equatable, Codable {
    /// Largest difference in any colour channel, 0...255.
    public let maximum: Int
    /// Mean absolute difference over all colour channels, 0...255.
    public let mean: Double
    /// Pixels with any channel more than ``threshold`` apart.
    public let differingPixels: Int
    public let threshold: Int
    /// Bounds of those pixels: minimum x, y then maximum x, y, inclusive.
    public let bounds: [Int]?

    /// `nil` when the sizes differ.
    public init?(_ a: VRMCapturedFrame, _ b: VRMCapturedFrame, threshold: Int = 1) {
        guard a.width == b.width, a.height == b.height else { return nil }
        var maximum = 0, total = 0, count = 0
        var low = SIMD2(Int.max, Int.max), high = SIMD2(-1, -1)
        for y in 0..<a.height {
            for x in 0..<a.width {
                let base = (y * a.width + x) * 4
                var largest = 0
                for channel in 0..<3 {
                    let delta = abs(Int(a.rgba[base + channel]) - Int(b.rgba[base + channel]))
                    largest = max(largest, delta)
                    total += delta
                }
                maximum = max(maximum, largest)
                if largest > threshold {
                    count += 1
                    low = SIMD2(min(low.x, x), min(low.y, y))
                    high = SIMD2(max(high.x, x), max(high.y, y))
                }
            }
        }
        self.maximum = maximum
        mean = Double(total) / Double(max(1, a.width * a.height * 3))
        differingPixels = count
        self.threshold = threshold
        bounds = count > 0 ? [low.x, low.y, high.x, high.y] : nil
    }
}

/// Renders still frames off screen with a viewport's renderers.
public final class VRMFrameCapture {
    public let width: Int
    public let height: Int
    public var background = MTLClearColor(red: 0.9, green: 0.9, blue: 0.9, alpha: 1)

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let format: MTLPixelFormat
    private let sampleCount: Int
    private let color: MTLTexture
    private let multisample: MTLTexture?
    private let depth: MTLTexture

    /// - Parameter config: The configuration of the renderers that will be captured; pixel
    ///   format and sample count are taken from it.
    /// - Throws: ``VRMEditorViewportError/unsupportedCapture(_:)`` unless the colour format is
    ///   8-bit RGBA or BGRA.
    public init(device: MTLDevice, width: Int, height: Int, config: RendererConfig) throws {
        guard width > 0, height > 0 else {
            throw VRMEditorViewportError.unsupportedCapture("The requested size is \(width)x\(height).")
        }
        guard [.rgba8Unorm, .rgba8Unorm_srgb, .bgra8Unorm, .bgra8Unorm_srgb].contains(config.colorPixelFormat) else {
            throw VRMEditorViewportError.unsupportedCapture(
                "The renderer draws to pixel format \(config.colorPixelFormat.rawValue), which does not store four 8-bit channels.")
        }
        guard let queue = MetalQueueFactory.makeCommandQueue(device: device) else {
            throw VRMEditorViewportError.allocationFailed("capture command queue")
        }
        self.device = device
        self.queue = queue
        self.width = width
        self.height = height
        format = config.colorPixelFormat
        sampleCount = max(1, config.sampleCount)
        func texture(_ format: MTLPixelFormat, samples: Int, storage: MTLStorageMode, _ label: String) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: width, height: height, mipmapped: false)
            descriptor.textureType = samples > 1 ? .type2DMultisample : .type2D
            descriptor.sampleCount = samples
            descriptor.usage = samples > 1 || storage == .private ? .renderTarget : [.renderTarget, .shaderRead]
            descriptor.storageMode = storage
            guard let texture = device.makeTexture(descriptor: descriptor) else {
                throw VRMEditorViewportError.allocationFailed("\(label) (\(width)x\(height), \(samples) samples)")
            }
            texture.label = label
            return texture
        }
        color = try texture(format, samples: 1, storage: .shared, "VRM Capture Color")
        multisample = sampleCount > 1
            ? try texture(format, samples: sampleCount, storage: .private, "VRM Capture Multisample") : nil
        depth = try texture(.depth32Float, samples: sampleCount, storage: .private, "VRM Capture Depth")
    }

    /// Draws one frame and waits for it. The avatar's simulation does not advance.
    ///
    /// - Parameter viewport: Adds its overlay layers and answers its pending query.
    public func capture(
        _ renderers: [VRMRenderer],
        layer: VRMCaptureLayer = .beauty,
        viewport: VRMEditorViewport? = nil
    ) throws -> VRMCapturedFrame {
        let saved = renderers.map { ($0.simulationDeltaTime, $0.debugUVs, $0.outlineScale) }
        defer {
            for (renderer, state) in zip(renderers, saved) {
                (renderer.simulationDeltaTime, renderer.debugUVs, renderer.outlineScale) = state
            }
        }
        for renderer in renderers {
            renderer.simulationDeltaTime = 0
            renderer.debugUVs = layer.debugMode
            if layer != .beauty { renderer.outlineScale = 0 }
        }

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = multisample ?? color
        pass.colorAttachments[0].resolveTexture = multisample == nil ? nil : color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = multisample == nil ? .store : .multisampleResolve
        pass.colorAttachments[0].clearColor = background
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = renderers.contains(where: \.useReverseZ) ? 0 : 1

        guard let commandBuffer = queue.makeCommandBuffer() else {
            throw VRMEditorViewportError.allocationFailed("capture command buffer")
        }
        if let viewport {
            viewport.draw(renderers, to: color, depth: depth, commandBuffer: commandBuffer, renderPassDescriptor: pass)
        } else if renderers.count == 1 {
            renderers[0].drawOffscreen(to: color, depth: depth, commandBuffer: commandBuffer, renderPassDescriptor: pass)
        } else {
            VRMRenderer.drawComposite(
                renderers: renderers, to: color, depth: depth, commandBuffer: commandBuffer, renderPassDescriptor: pass)
        }
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }

        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        color.getBytes(&bytes, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        if format == .bgra8Unorm || format == .bgra8Unorm_srgb {
            for pixel in stride(from: 0, to: bytes.count, by: 4) { bytes.swapAt(pixel, pixel + 2) }
        }
        return VRMCapturedFrame(
            width: width, height: height, rgba: bytes,
            isSRGBTarget: format == .rgba8Unorm_srgb || format == .bgra8Unorm_srgb,
            drawn: renderers.compactMap(\.lastDrawnFrame), layer: layer)
    }
}
