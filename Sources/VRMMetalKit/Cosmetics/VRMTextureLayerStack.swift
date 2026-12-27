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
import GLTFCore
import Metal
import simd

/// Errors raised by VRMMetalKit cosmetic texture compositing and decoding.
public enum VRMCosmeticError: Error, LocalizedError, Sendable {
    case unsupportedPixelFormat(MTLPixelFormat, context: String)
    case imageDecodingFailed(context: String)
    case computePipelineUnavailable(String)
    case invalidCanvasSize(width: Int, height: Int)
    case textureAllocationFailed(width: Int, height: Int, pixelFormat: MTLPixelFormat)
    case commandEncodingFailed(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedPixelFormat(let format, let context):
            return """
            [VRMCosmeticError] Unsupported base texture pixel format \(format.rawValue).
            Where: \(context)
            Suggestion: Provide a color or compressed color texture (e.g. rgba8Unorm, rgba8Unorm_srgb, bgra8Unorm_srgb, bc7_rgbaUnorm_srgb, astc_4x4_srgb). Depth, stencil, integer, and planar YUV formats cannot be composited.
            Spec: https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_materials_mtoon-1.0/README.md
            """
        case .imageDecodingFailed(let context):
            return """
            [VRMCosmeticError] Failed to decode cosmetic image data in memory.
            Where: \(context)
            Suggestion: Supply valid PNG, JPEG, or HEIF image bytes (not corrupted or empty) to VRMTextureLayerStack.makeTexture(from:device:sRGB:).
            Spec: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#images
            """
        case .computePipelineUnavailable(let detail):
            return """
            [VRMCosmeticError] Cosmetic compute pipeline could not be created: \(detail)
            Where: VRMTextureLayerStack (CosmeticComposite.metal)
            Suggestion: Ensure VRMMetalKitShaders metallib slices are up to date by running `make shaders`.
            Spec: https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_materials_mtoon-1.0/README.md
            """
        case .invalidCanvasSize(let width, let height):
            return """
            [VRMCosmeticError] Invalid cosmetic composite canvas dimensions (\(width)x\(height)).
            Where: VRMTextureLayerStack.encodeComposite
            Suggestion: Pass explicit positive width/height or supply a non-nil base texture or at least one visible layer.
            Spec: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#textures
            """
        case .textureAllocationFailed(let width, let height, let pixelFormat):
            return """
            [VRMCosmeticError] Failed to allocate Metal texture (\(width)x\(height), format \(pixelFormat.rawValue)).
            Where: VRMTextureLayerStack
            Suggestion: Check device texture limits and available GPU memory, or reduce output canvas resolution.
            Spec: https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#textures
            """
        case .commandEncodingFailed(let detail):
            return """
            [VRMCosmeticError] Failed to encode cosmetic GPU command: \(detail)
            Where: VRMTextureLayerStack
            Suggestion: Ensure the Metal command queue and command buffer are valid and not already committed.
            Spec: https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_materials_mtoon-1.0/README.md
            """
        }
    }
}

/// Blend modes supported by the GPU cosmetic texture compositor (`CosmeticComposite.metal`).
public enum VRMTextureBlendMode: UInt32, Codable, Sendable {
    case normal = 0
    case multiply = 1
    case screen = 2
    case overlay = 3
    case additive = 4
    case eraseAlpha = 5
}

/// Per-layer metallic/roughness finish override written into the glTF-packed
/// finish map (`G = roughness`, `B = metallic`) sampled by `MToonShader.metal` `texture(9)`.
public struct VRMFinishOverride: Codable, Equatable, Sendable {
    public var metallic: Float
    public var roughness: Float

    public init(metallic: Float, roughness: Float) {
        self.metallic = metallic
        self.roughness = roughness
    }
}

/// One compositable 2D decal, makeup, tattoo, or alpha-cutout layer.
public struct VRMTextureLayer: Identifiable, @unchecked Sendable {
    public let id: UUID
    public var name: String?
    public var texture: MTLTexture
    public var blendMode: VRMTextureBlendMode
    public var opacity: Float
    public var tint: SIMD4<Float>
    public var finish: VRMFinishOverride?
    public var landmarkRegion: VRMFaceLandmarkRegion?
    public var uvOffset: SIMD2<Float>
    public var uvScale: SIMD2<Float>
    public var uvRotation: Float
    public var isVisible: Bool

    public init(
        id: UUID = UUID(),
        name: String? = nil,
        texture: MTLTexture,
        blendMode: VRMTextureBlendMode = .normal,
        opacity: Float = 1.0,
        tint: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 1),
        finish: VRMFinishOverride? = nil,
        landmarkRegion: VRMFaceLandmarkRegion? = nil,
        uvOffset: SIMD2<Float> = SIMD2<Float>(0, 0),
        uvScale: SIMD2<Float> = SIMD2<Float>(1, 1),
        uvRotation: Float = 0.0,
        isVisible: Bool = true
    ) {
        self.id = id
        self.name = name
        self.texture = texture
        self.blendMode = blendMode
        self.opacity = opacity
        self.tint = tint
        self.finish = finish
        self.landmarkRegion = landmarkRegion
        self.uvOffset = uvOffset
        self.uvScale = uvScale
        self.uvRotation = uvRotation
        self.isVisible = isVisible
    }
}

/// Material texture slot targeted by ``VRMTextureLayerStack/apply(to:slot:in:width:height:preserveAuthoredFinish:commandQueue:)``.
public enum VRMTextureSlot: Hashable, Sendable {
    case baseColor
    case emissive
    case shadeMultiply
}

// MARK: - Metal Uniform Payloads (Mirrors CosmeticComposite.metal)

private struct CosmeticBaseCopyParamsCPU {
    var solidColor: SIMD4<Float>
    var baseMultiplier: SIMD4<Float>
    var hasBaseTexture: UInt32
    var decodeBaseSRGB: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
}

private struct CosmeticLayerParamsCPU {
    var tint: SIMD4<Float>
    var rectMin: SIMD2<Float>
    var rectSize: SIMD2<Float>
    var uvOffset: SIMD2<Float>
    var uvScale: SIMD2<Float>
    var cosNegRot: Float
    var opacity: Float
    var blendMode: UInt32
    var decodeLayerSRGB: UInt32
    var finishMetallic: Float
    var finishRoughness: Float
    var hasFinish: UInt32
    var sinNegRot: Float
    var flipV: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0

    static let empty = CosmeticLayerParamsCPU(
        tint: .zero,
        rectMin: .zero,
        rectSize: .zero,
        uvOffset: .zero,
        uvScale: SIMD2<Float>(1, 1),
        cosNegRot: 1,
        opacity: 0,
        blendMode: 0,
        decodeLayerSRGB: 0,
        finishMetallic: 0,
        finishRoughness: 1,
        hasFinish: 0,
        sinNegRot: 0,
        flipV: 0
    )
}

private struct CosmeticFusedStackParamsCPU {
    var base: CosmeticBaseCopyParamsCPU
    var layerCount: UInt32
    var encodeSRGB: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var layer0: CosmeticLayerParamsCPU = .empty
    var layer1: CosmeticLayerParamsCPU = .empty
    var layer2: CosmeticLayerParamsCPU = .empty
    var layer3: CosmeticLayerParamsCPU = .empty
}

private struct CosmeticFinalizeParamsCPU {
    var encodeSRGB: UInt32
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
    var pad2: UInt32 = 0
}

/// GPU-accelerated 2D layer compositor for runtime avatar makeup, decals, tattoos,
/// emissive markings, alpha cutouts, and per-pixel glossy/metallic finishes.
///
/// ## Key Guarantees
/// - **Zero disk I/O**: ``makeTexture(from:device:sRGB:label:)`` decodes PNG/JPEG/HEIF
///   directly from in-memory `Data` (TDF-friendly) into GPU memory.
/// - **Shared wrapper isolation & linked `shadeMultiplyTexture` sync**: Never mutates shared
///   source `VRMTexture` wrappers in place. Instead assigns material-local `VRMTexture` wrappers
///   while preserving samplers and keeping linked MToon `shadeMultiplyTexture` slots in sync so
///   shadow-side shading matches makeup and preserves the shader's `shadeUsesBaseColor` fast path.
///   If a base or shade texture is updated via `VRMModelEditor.replaceTexture(...)` while painted,
///   re-call `apply(...)` to re-composite onto the updated underlying texture.
/// - **Complete mipmap chains & BC7/sRGB support**: Samples compressed base atlases through
///   Metal's hardware sampler, composites in linear float16, writes a full mipmapped
///   `.rgba8Unorm_srgb` / `.rgba8Unorm` texture, and rejects unsupported formats with
///   ``VRMCosmeticError/unsupportedPixelFormat(_:context:)``.
public final class VRMTextureLayerStack: @unchecked Sendable {
    public let device: MTLDevice

    private let stateLock = NSLock()
    private var _layers: [VRMTextureLayer]
    private var _faceLandmarks: VRMFaceLandmarks?
    private var _solidBaseColor: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 1)
    private var _lastOutputTexture: MTLTexture?
    private var _lastFinishTexture: MTLTexture?

    public var layers: [VRMTextureLayer] {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _layers
        }
        set {
            stateLock.lock()
            _layers = newValue
            stateLock.unlock()
        }
    }

    /// Atomically reads or mutates ``layers`` while holding the stack's internal non-recursive lock,
    /// preventing lost updates during concurrent compound mutations (such as `append` or filtering).
    ///
    /// - Important: `body` executes while `stateLock` is held and **must not** re-enter other
    ///   ``VRMTextureLayerStack`` properties or methods on `self`, as doing so will deadlock.
    public func withLayers<R>(_ body: (inout [VRMTextureLayer]) throws -> R) rethrows -> R {
        stateLock.lock()
        defer { stateLock.unlock() }
        return try body(&_layers)
    }

    public var faceLandmarks: VRMFaceLandmarks? {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _faceLandmarks
        }
        set {
            stateLock.lock()
            _faceLandmarks = newValue
            stateLock.unlock()
        }
    }

    /// Base color used when compositing without a `baseTexture`.
    public var solidBaseColor: SIMD4<Float> {
        get {
            stateLock.lock()
            defer { stateLock.unlock() }
            return _solidBaseColor
        }
        set {
            stateLock.lock()
            _solidBaseColor = newValue
            stateLock.unlock()
        }
    }

    /// Most recently composited color texture.
    public var lastOutputTexture: MTLTexture? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _lastOutputTexture
    }

    /// Most recently composited linear finish map (`G=roughness`, `B=metallic`), or `nil` when no visible layer specifies a finish override.
    public var lastFinishTexture: MTLTexture? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return _lastFinishTexture
    }

    private let copyBasePipeline: MTLComputePipelineState
    private let compositeLayerPipeline: MTLComputePipelineState
    private let compositeFinishPipeline: MTLComputePipelineState
    private let finalizeOutputPipeline: MTLComputePipelineState
    private let fusedColorStackPipeline: MTLComputePipelineState?
    private let defaultCommandQueue: MTLCommandQueue?

    internal static let cosmeticLayerParamsStride = MemoryLayout<CosmeticLayerParamsCPU>.stride
    internal static let cosmeticFusedStackParamsStride = MemoryLayout<CosmeticFusedStackParamsCPU>.stride

    // MARK: - In-Flight GPU Resource Pools (All Mutated Strictly Under stateLock)

    private static let maxWorkingCanvasPoolBuckets = 8

    private struct CanvasSizeKey: Hashable {
        let width: Int
        let height: Int
    }

    private struct CanvasPoolKey: Hashable {
        let queueID: ObjectIdentifier
        let width: Int
        let height: Int
    }

    private final class WorkingCanvasPair: @unchecked Sendable {
        let a: MTLTexture
        let b: MTLTexture
        var inFlight: Int = 0

        init(a: MTLTexture, b: MTLTexture) {
            self.a = a
            self.b = b
        }
    }

    private var workingCanvasPool: [CanvasPoolKey: [WorkingCanvasPair]] = [:]

    internal var workingCanvasPoolBucketCount: Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return workingCanvasPool.count
    }

    internal var trackedGenerationCounts: (materials: Int, models: Int) {
        stateLock.lock()
        defer { stateLock.unlock() }
        return (materialTrackers.count, modelTrackers.count)
    }

    internal var testingFailAfterEncodedGroupIndex: Int?
    internal var testingOnSingleAsyncComplete: (@Sendable () -> Error?)?
    internal var testingOnModelAsyncComplete: (@Sendable (Int) -> Error?)?
    internal var testingBeforeModelAsyncPublish: (@Sendable (Int) -> Void)?
    private var testingModelAsyncCounter: Int = 0

    private final class RingSlot: @unchecked Sendable {
        let texture: MTLTexture
        var inFlight: Int = 0

        init(texture: MTLTexture) {
            self.texture = texture
        }
    }

    private struct TextureRing {
        static let slotCount = 3
        var slots: [RingSlot] = []
        var nextIndex: Int = 0
        var width: Int = 0
        var height: Int = 0
        var sRGB: Bool = false
    }

    /// Splits GPU-execution leases (input read-leases + working canvases, released on GPU completion)
    /// from destination output-slot leases (held until the output is bound onto the material or
    /// cancelled/rolled back, preventing another apply from overwriting an unpublished result).
    private final class LeaseBatch: @unchecked Sendable {
        var gpuWorkRingSlots: [RingSlot] = []
        var canvasPairs: [WorkingCanvasPair] = []
        var outputRingSlots: [RingSlot] = []
        private var releasedGPUWork = false
        private var releasedOutputs = false

        var hasGPUWorkLeases: Bool {
            !gpuWorkRingSlots.isEmpty || !canvasPairs.isEmpty
        }

        var hasAnyLeases: Bool {
            hasGPUWorkLeases || !outputRingSlots.isEmpty
        }

        func releaseGPUWorkLocked() {
            guard !releasedGPUWork else { return }
            releasedGPUWork = true
            for slot in gpuWorkRingSlots {
                slot.inFlight = max(0, slot.inFlight - 1)
            }
            for pair in canvasPairs {
                pair.inFlight = max(0, pair.inFlight - 1)
            }
            gpuWorkRingSlots.removeAll(keepingCapacity: false)
            canvasPairs.removeAll(keepingCapacity: false)
        }

        func releaseOutputsLocked() {
            guard !releasedOutputs else { return }
            releasedOutputs = true
            for slot in outputRingSlots {
                slot.inFlight = max(0, slot.inFlight - 1)
            }
            outputRingSlots.removeAll(keepingCapacity: false)
        }

        func releaseAllLocked() {
            releaseGPUWorkLocked()
            releaseOutputsLocked()
        }
    }

    // Standalone rings used by direct encodeComposite / composite calls (disjoint from material bindings).
    private var standaloneColorRing = TextureRing()
    private var standaloneFinishRing = TextureRing()
    private var dummy1x1Texture: MTLTexture?

    // MARK: - Material & Model Bindings (Lock Order: model.lock -> stateLock)

    private struct MaterialBindingKey: Hashable {
        let materialID: ObjectIdentifier
        let slot: VRMTextureSlot
    }

    private struct ModelBindingKey: Hashable {
        let modelID: ObjectIdentifier
        let slot: VRMTextureSlot
    }

    private final class WeakMaterialBox: @unchecked Sendable {
        weak var material: VRMMaterial?
        let id: ObjectIdentifier

        init(_ material: VRMMaterial) {
            self.material = material
            self.id = ObjectIdentifier(material)
        }
    }

    private struct ModelBindingRecord {
        weak var model: VRMModel?
        var materials: [WeakMaterialBox]
        /// Active material IDs from the most recently committed model-level batch.
        var lastCommittedActiveIDs: Set<ObjectIdentifier> = []
        /// Stale material keys whose restoration by a committed batch was deferred because
        /// a newer pending op existed on those materials (maps staleKey -> maxSupersededGen).
        var deferredStaleSuperseded: [MaterialBindingKey: UInt64] = [:]
    }

    /// Tracks monotonic per-target operation generations so:
    /// - A newer batch that fails on GPU does not advance `highestCommittedOrCleared`, allowing an
    ///   earlier valid in-flight batch to still commit cleanly and allowing deferred stale restores
    ///   to complete once no newer pending generation remains.
    /// - `clear()` advances `highestCommittedOrCleared` past all staged generations and empties
    ///   `pendingGenerations`, cancelling every older in-flight operation.
    /// - Generations are drawn from a single stack-wide monotonic counter (`nextOperationGeneration`)
    ///   so deleted idle trackers can never collide with an old generation number.
    private struct GenerationTracker {
        var highestCommittedOrCleared: UInt64 = 0
        var pendingGenerations: Set<UInt64> = []

        /// Highest generation that is either committed/cleared or still actively pending.
        /// Shrinks when a newer pending operation fails and is cancelled.
        var effectiveLatestGeneration: UInt64 {
            max(highestCommittedOrCleared, pendingGenerations.max() ?? 0)
        }

        mutating func recordPending(_ gen: UInt64) {
            pendingGenerations.insert(gen)
        }

        mutating func cancelPending(_ gen: UInt64) {
            pendingGenerations.remove(gen)
        }

        mutating func tryCommit(_ gen: UInt64) -> Bool {
            let wasPending = pendingGenerations.remove(gen) != nil
            guard wasPending, gen > highestCommittedOrCleared else {
                return false
            }
            highestCommittedOrCleared = gen
            return true
        }

        mutating func invalidateAllPending(using clearGen: UInt64) {
            highestCommittedOrCleared = max(highestCommittedOrCleared, clearGen)
            pendingGenerations.removeAll(keepingCapacity: false)
        }

        var hasPending: Bool { !pendingGenerations.isEmpty }
    }

    private struct MaterialBindingState {
        weak var material: VRMMaterial?
        var originalSlotWrapper: VRMTexture?
        var originalBaseMTLTexture: MTLTexture?
        var originalShadeWrapper: VRMTexture?
        var shouldSyncShade: Bool
        var shadeUsesSeparateSampler: Bool
        var cosmeticSlotWrapper: VRMTexture?
        var cosmeticShadeWrapper: VRMTexture?
        var cosmeticFinishWrapper: VRMTexture?
        var originalMetallicRoughnessTexture: VRMTexture?
        var originalHasCosmeticFinishMap: Bool
        var originalMetallicFactor: Float
        var originalRoughnessFactor: Float
        var modifiedFinish: Bool
        var hasCommittedMutation: Bool
        var colorRing = TextureRing()
        var finishRing = TextureRing()
    }

    private var nextOperationGeneration: UInt64 = 0
    private var bindings: [MaterialBindingKey: MaterialBindingState] = [:]
    private var materialTrackers: [MaterialBindingKey: GenerationTracker] = [:]
    private var modelBindings: [ModelBindingKey: ModelBindingRecord] = [:]
    private var modelTrackers: [ModelBindingKey: GenerationTracker] = [:]

    /// Creates a GPU texture compositor bound to `device`.
    public init(
        device: MTLDevice,
        layers: [VRMTextureLayer] = [],
        faceLandmarks: VRMFaceLandmarks? = nil
    ) throws {
        self.device = device
        self._layers = layers
        self._faceLandmarks = faceLandmarks
        self.defaultCommandQueue = MetalQueueFactory.makeCommandQueue(device: device)

        let library: MTLLibrary
        do {
            library = try VRMShaderLibraryLoader.loadBundledLibrary(device: device)
        } catch {
            if let fallback = device.makeDefaultLibrary() {
                library = fallback
            } else {
                throw VRMCosmeticError.computePipelineUnavailable(error.localizedDescription)
            }
        }

        func makePipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = library.makeFunction(name: name) else {
                throw VRMCosmeticError.computePipelineUnavailable("Shader function '\(name)' not found in metallib")
            }
            do {
                return try device.makeComputePipelineState(function: fn)
            } catch {
                throw VRMCosmeticError.computePipelineUnavailable("Failed to compile '\(name)': \(error.localizedDescription)")
            }
        }

        self.copyBasePipeline = try makePipeline("cosmetic_copy_base")
        self.compositeLayerPipeline = try makePipeline("cosmetic_composite_layer")
        self.compositeFinishPipeline = try makePipeline("cosmetic_composite_finish")
        self.finalizeOutputPipeline = try makePipeline("cosmetic_finalize_output")
        self.fusedColorStackPipeline = try? makePipeline("cosmetic_fused_color_stack")
    }

    // MARK: - Zero-Disk In-Memory Image Decoding (TDF-Ready)

    /// Decodes PNG, JPEG, or HEIF image bytes directly from memory into a Metal texture
    /// with straight (unpremultiplied) RGBA8 channels. Never writes to disk.
    public static func makeTexture(
        from imageData: Data,
        device: MTLDevice,
        sRGB: Bool = true,
        label: String? = nil
    ) throws -> MTLTexture {
        guard let decoded = TextureUploader.decodeBitmap(from: imageData) else {
            throw VRMCosmeticError.imageDecodingFailed(context: label ?? "in-memory image data (\(imageData.count) bytes)")
        }

        let width = decoded.cgImage.width
        let height = decoded.cgImage.height
        guard width > 0, height > 0 else {
            throw VRMCosmeticError.invalidCanvasSize(width: width, height: height)
        }

        let pixelFormat: MTLPixelFormat = sRGB ? .rgba8Unorm_srgb : .rgba8Unorm
        guard let texture = TextureUploader.makeTexture(decoded: decoded, pixelFormat: pixelFormat, device: device) else {
            throw VRMCosmeticError.textureAllocationFailed(width: width, height: height, pixelFormat: pixelFormat)
        }
        texture.label = label ?? "Cosmetic Layer (\(width)x\(height))"
        return texture
    }

    /// Uploads raw straight-alpha RGBA8 pixel bytes directly to a Metal texture without
    /// PNG encoding or ImageIO decoding.
    public static func makeTexture(
        rgba8Data: Data,
        width: Int,
        height: Int,
        bytesPerRow: Int? = nil,
        device: MTLDevice,
        sRGB: Bool = true,
        mipmapped: Bool = false,
        label: String? = nil
    ) throws -> MTLTexture {
        guard width > 0, height > 0 else {
            throw VRMCosmeticError.invalidCanvasSize(width: width, height: height)
        }
        let pixelFormat: MTLPixelFormat = sRGB ? .rgba8Unorm_srgb : .rgba8Unorm
        guard let texture = TextureUploader.makeTexture(
            rgba8Data: rgba8Data,
            width: width,
            height: height,
            bytesPerRow: bytesPerRow,
            pixelFormat: pixelFormat,
            device: device,
            mipmapped: mipmapped
        ) else {
            throw VRMCosmeticError.textureAllocationFailed(
                width: width,
                height: height,
                pixelFormat: pixelFormat
            )
        }
        texture.label = label ?? "Cosmetic Layer RGBA8 (\(width)x\(height))"
        return texture
    }

    // MARK: - Pixel Format Validation

    /// Returns `true` when `format` can be hardware-sampled as a normalized/float color texture
    /// by `CosmeticComposite.metal`.
    public static func isSupportedBasePixelFormat(_ format: MTLPixelFormat) -> Bool {
        switch format {
        case .rgba8Unorm, .rgba8Unorm_srgb,
             .bgra8Unorm, .bgra8Unorm_srgb,
             .rgba16Unorm, .rgba16Float, .rgba32Float,
             .r8Unorm, .rg8Unorm, .r16Float, .rg16Float,
             .rgb10a2Unorm, .bgr10a2Unorm, .rg11b10Float:
            return true
        #if os(macOS)
        case .bc1_rgba, .bc1_rgba_srgb,
             .bc2_rgba, .bc2_rgba_srgb,
             .bc3_rgba, .bc3_rgba_srgb,
             .bc4_rUnorm, .bc5_rgUnorm,
             .bc6H_rgbFloat, .bc6H_rgbuFloat,
             .bc7_rgbaUnorm, .bc7_rgbaUnorm_srgb:
            return true
        #endif
        case .astc_4x4_srgb, .astc_4x4_ldr,
             .astc_6x6_srgb, .astc_6x6_ldr,
             .astc_8x8_srgb, .astc_8x8_ldr,
             .eac_r11Unorm, .eac_rg11Unorm,
             .etc2_rgb8, .etc2_rgb8_srgb,
             .etc2_rgb8a1, .etc2_rgb8a1_srgb,
             .eac_rgba8, .eac_rgba8_srgb:
            return true
        default:
            return false
        }
    }

    // MARK: - Asynchronous & Synchronous Standalone GPU Compositing

    /// Encodes GPU compositing of all visible layers onto a caller-owned `commandBuffer`,
    /// generating complete mipmap chains on both the color output and optional per-pixel finish map.
    ///
    /// - Note: The caller owns committing `commandBuffer`. Any output ring slots, read-leased
    ///   ring inputs, and pooled working canvases remain leased until `commandBuffer` completes
    ///   (including when an error is thrown after GPU passes were already recorded into
    ///   `commandBuffer`; discarding an uncommitted buffer leaves those leases pinned and
    ///   subsequent composites fall back to transient allocations).
    public func encodeComposite(
        baseTexture: MTLTexture?,
        width explicitWidth: Int? = nil,
        height explicitHeight: Int? = nil,
        sRGB: Bool = true,
        baseFinishTexture: MTLTexture? = nil,
        baseFinishMetallicFactor: Float? = nil,
        baseFinishRoughnessFactor: Float? = nil,
        commandBuffer: MTLCommandBuffer
    ) throws -> (color: MTLTexture, finish: MTLTexture?) {
        stateLock.lock()
        defer { stateLock.unlock() }

        let visibleLayers = _layers.filter { $0.isVisible && $0.opacity > 0 }
        let validated = try validateCompositeInputs(
            baseTexture: baseTexture,
            explicitWidth: explicitWidth,
            explicitHeight: explicitHeight,
            baseFinishTexture: baseFinishTexture,
            visibleLayers: visibleLayers
        )
        let resolvedLandmarks = _faceLandmarks ?? .vroidDefault
        let leases = LeaseBatch()
        var cbCanvases: [CanvasSizeKey: (a: MTLTexture, b: MTLTexture)] = [:]
        var recordedGPUWork = false
        let result: (color: MTLTexture, finish: MTLTexture?)
        do {
            result = try encodeCompositeInternalLocked(
                baseTexture: baseTexture,
                resolvedWidth: validated.width,
                resolvedHeight: validated.height,
                sRGB: sRGB,
                baseFinishTexture: baseFinishTexture,
                baseFinishMetallicFactor: baseFinishMetallicFactor,
                baseFinishRoughnessFactor: baseFinishRoughnessFactor,
                bindingKey: nil,
                visibleLayers: visibleLayers,
                landmarks: resolvedLandmarks,
                queueID: ObjectIdentifier(commandBuffer.commandQueue),
                commandBufferCanvases: &cbCanvases,
                preLeasedExcludedRootIDs: nil,
                leases: leases,
                recordedGPUWork: &recordedGPUWork,
                commandBuffer: commandBuffer
            )
        } catch {
            if recordedGPUWork {
                registerReleaseAllCompletionHandler(on: commandBuffer, leases: leases)
            } else {
                leases.releaseAllLocked()
            }
            throw error
        }

        registerReleaseAllCompletionHandler(on: commandBuffer, leases: leases)
        _lastOutputTexture = result.color
        _lastFinishTexture = result.finish
        return result
    }

    /// Synchronously composites all visible layers and blocks until GPU completion.
    @discardableResult
    public func composite(
        baseTexture: MTLTexture?,
        width: Int? = nil,
        height: Int? = nil,
        sRGB: Bool = true,
        baseFinishTexture: MTLTexture? = nil,
        baseFinishMetallicFactor: Float? = nil,
        baseFinishRoughnessFactor: Float? = nil,
        commandQueue: MTLCommandQueue? = nil
    ) throws -> (color: MTLTexture, finish: MTLTexture?) {
        // Allocate MTLCommandBuffer OUTSIDE stateLock (queue.makeCommandBuffer can block at queue capacity).
        guard let queue = commandQueue ?? defaultCommandQueue,
              let commandBuffer = queue.makeCommandBuffer() else {
            throw VRMCosmeticError.commandEncodingFailed("Failed to create command buffer")
        }
        commandBuffer.label = "VRM Cosmetic Composite Sync"

        let leases = LeaseBatch()
        let result: (color: MTLTexture, finish: MTLTexture?)

        stateLock.lock()
        do {
            let visibleLayers = _layers.filter { $0.isVisible && $0.opacity > 0 }
            let validated = try validateCompositeInputs(
                baseTexture: baseTexture,
                explicitWidth: width,
                explicitHeight: height,
                baseFinishTexture: baseFinishTexture,
                visibleLayers: visibleLayers
            )
            let resolvedLandmarks = _faceLandmarks ?? .vroidDefault
            var cbCanvases: [CanvasSizeKey: (a: MTLTexture, b: MTLTexture)] = [:]
            var recordedGPUWork = false
            result = try encodeCompositeInternalLocked(
                baseTexture: baseTexture,
                resolvedWidth: validated.width,
                resolvedHeight: validated.height,
                sRGB: sRGB,
                baseFinishTexture: baseFinishTexture,
                baseFinishMetallicFactor: baseFinishMetallicFactor,
                baseFinishRoughnessFactor: baseFinishRoughnessFactor,
                bindingKey: nil,
                visibleLayers: visibleLayers,
                landmarks: resolvedLandmarks,
                queueID: ObjectIdentifier(queue),
                commandBufferCanvases: &cbCanvases,
                preLeasedExcludedRootIDs: nil,
                leases: leases,
                recordedGPUWork: &recordedGPUWork,
                commandBuffer: commandBuffer
            )
            commandBuffer.commit()
            stateLock.unlock()
        } catch {
            leases.releaseAllLocked()
            stateLock.unlock()
            throw error
        }

        commandBuffer.waitUntilCompleted()
        stateLock.lock()
        leases.releaseAllLocked()
        if commandBuffer.error == nil {
            _lastOutputTexture = result.color
            _lastFinishTexture = result.finish
        }
        stateLock.unlock()

        if let error = commandBuffer.error {
            throw VRMCosmeticError.commandEncodingFailed(error.localizedDescription)
        }
        return result
    }

    // MARK: - Core GPU Composite Encoder (Caller Holds stateLock)

    /// Resolves any `MTLTexture` (including `.makeTextureView(...)` sub-views) to the
    /// `ObjectIdentifier` of its root backing texture so views cannot bypass read-leases or exclusion.
    private static func rootTextureID(_ texture: MTLTexture) -> ObjectIdentifier {
        var current = texture
        while let parent = current.parent {
            current = parent
        }
        return ObjectIdentifier(current)
    }

    private func validateCompositeInputs(
        baseTexture: MTLTexture?,
        explicitWidth: Int?,
        explicitHeight: Int?,
        baseFinishTexture: MTLTexture?,
        visibleLayers: [VRMTextureLayer]
    ) throws -> (width: Int, height: Int) {
        if let baseTexture {
            guard Self.isSupportedBasePixelFormat(baseTexture.pixelFormat) else {
                throw VRMCosmeticError.unsupportedPixelFormat(
                    baseTexture.pixelFormat,
                    context: "baseTexture '\(baseTexture.label ?? "unnamed")'"
                )
            }
        }
        if let baseFinishTexture {
            guard Self.isSupportedBasePixelFormat(baseFinishTexture.pixelFormat) else {
                throw VRMCosmeticError.unsupportedPixelFormat(
                    baseFinishTexture.pixelFormat,
                    context: "baseFinishTexture '\(baseFinishTexture.label ?? "unnamed")'"
                )
            }
        }
        for layer in visibleLayers {
            guard Self.isSupportedBasePixelFormat(layer.texture.pixelFormat) else {
                throw VRMCosmeticError.unsupportedPixelFormat(
                    layer.texture.pixelFormat,
                    context: "layer '\(layer.name ?? layer.id.uuidString)'"
                )
            }
        }

        let resolvedWidth = explicitWidth ?? baseTexture?.width ?? visibleLayers.first?.texture.width ?? 0
        let resolvedHeight = explicitHeight ?? baseTexture?.height ?? visibleLayers.first?.texture.height ?? 0
        guard resolvedWidth > 0, resolvedHeight > 0 else {
            throw VRMCosmeticError.invalidCanvasSize(width: resolvedWidth, height: resolvedHeight)
        }
        return (width: resolvedWidth, height: resolvedHeight)
    }

    /// Retains GPU read-leases on any tracked `RingSlot` referenced by `textures` (matching by root
    /// parent texture so `.makeTextureView(...)` views are also matched) and returns the set of
    /// root texture IDs to exclude from destination selection.
    private func retainInputRingReadLeasesLocked(
        textures: [MTLTexture],
        leases: LeaseBatch
    ) -> Set<ObjectIdentifier> {
        var inputRootIDs = Set<ObjectIdentifier>()
        inputRootIDs.reserveCapacity(textures.count)
        for tex in textures {
            inputRootIDs.insert(Self.rootTextureID(tex))
        }
        guard !inputRootIDs.isEmpty else { return inputRootIDs }

        var leasedSlotIDs = Set<ObjectIdentifier>()
        func retainFromRing(_ ring: TextureRing) {
            for slot in ring.slots {
                let rootID = Self.rootTextureID(slot.texture)
                if inputRootIDs.contains(rootID), leasedSlotIDs.insert(ObjectIdentifier(slot)).inserted {
                    slot.inFlight += 1
                    leases.gpuWorkRingSlots.append(slot)
                }
            }
        }

        retainFromRing(standaloneColorRing)
        retainFromRing(standaloneFinishRing)
        for state in bindings.values {
            retainFromRing(state.colorRing)
            retainFromRing(state.finishRing)
        }
        return inputRootIDs
    }

    private func encodeCompositeInternalLocked(
        baseTexture: MTLTexture?,
        resolvedWidth: Int,
        resolvedHeight: Int,
        sRGB: Bool,
        baseFinishTexture: MTLTexture?,
        baseFinishMetallicFactor: Float?,
        baseFinishRoughnessFactor: Float?,
        bindingKey: MaterialBindingKey?,
        visibleLayers: [VRMTextureLayer],
        landmarks: VRMFaceLandmarks,
        queueID: ObjectIdentifier,
        commandBufferCanvases: inout [CanvasSizeKey: (a: MTLTexture, b: MTLTexture)],
        preLeasedExcludedRootIDs: Set<ObjectIdentifier>?,
        leases: LeaseBatch,
        recordedGPUWork: inout Bool,
        commandBuffer: MTLCommandBuffer
    ) throws -> (color: MTLTexture, finish: MTLTexture?) {
        let hasFinishLayers = visibleLayers.contains { $0.finish != nil }
        let canFuseColorStack = visibleLayers.count <= 4 && fusedColorStackPipeline != nil

        // Pin any ring slots read as inputs (unless the caller already reserved the union across all groups).
        let excludedRootIDs: Set<ObjectIdentifier>
        if let preLeasedExcludedRootIDs {
            excludedRootIDs = preLeasedExcludedRootIDs
        } else {
            var inputs: [MTLTexture] = []
            inputs.reserveCapacity(visibleLayers.count + 2)
            if let baseTexture { inputs.append(baseTexture) }
            if let baseFinishTexture { inputs.append(baseFinishTexture) }
            for layer in visibleLayers { inputs.append(layer.texture) }
            excludedRootIDs = retainInputRingReadLeasesLocked(textures: inputs, leases: leases)
        }

        let outTexture = try acquireOutputTextureLocked(
            width: resolvedWidth,
            height: resolvedHeight,
            sRGB: sRGB,
            bindingKey: bindingKey,
            excludedRootTextureIDs: excludedRootIDs,
            leases: leases
        )
        guard let outWriteView = sRGB ? outTexture.makeTextureView(pixelFormat: .rgba8Unorm) : outTexture else {
            throw VRMCosmeticError.textureAllocationFailed(
                width: resolvedWidth,
                height: resolvedHeight,
                pixelFormat: .rgba8Unorm
            )
        }
        let dummy = try getOrCreateDummyTextureLocked()

        // Acquire working canvases and finish output BEFORE opening the compute encoder.
        let needsWorkingCanvases = (!canFuseColorStack) || hasFinishLayers
        let workingCanvases: (a: MTLTexture, b: MTLTexture)? = needsWorkingCanvases
            ? try acquireWorkingCanvasesLocked(
                queueID: queueID,
                width: resolvedWidth,
                height: resolvedHeight,
                commandBufferCanvases: &commandBufferCanvases,
                leases: leases
            )
            : nil

        let finishTexture: MTLTexture? = hasFinishLayers
            ? try acquireFinishTextureLocked(
                width: resolvedWidth,
                height: resolvedHeight,
                bindingKey: bindingKey,
                excludedRootTextureIDs: excludedRootIDs,
                leases: leases
            )
            : nil

        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw VRMCosmeticError.commandEncodingFailed("makeComputeCommandEncoder returned nil")
        }
        encoder.label = "VRM Cosmetic Composite"
        var encoderEnded = false
        defer {
            if !encoderEnded {
                encoder.endEncoding()
            }
        }

        let copyParams = CosmeticBaseCopyParamsCPU(
            solidColor: _solidBaseColor,
            baseMultiplier: SIMD4<Float>(1, 1, 1, 1),
            hasBaseTexture: baseTexture != nil ? 1 : 0,
            decodeBaseSRGB: 0
        )

        // --- Color pass ---
        if canFuseColorStack, let fusedPipeline = fusedColorStackPipeline {
            var fusedParams = CosmeticFusedStackParamsCPU(
                base: copyParams,
                layerCount: UInt32(visibleLayers.count),
                encodeSRGB: sRGB ? 1 : 0
            )
            if visibleLayers.count > 0 { fusedParams.layer0 = makeLayerParams(for: visibleLayers[0], landmarks: landmarks) }
            if visibleLayers.count > 1 { fusedParams.layer1 = makeLayerParams(for: visibleLayers[1], landmarks: landmarks) }
            if visibleLayers.count > 2 { fusedParams.layer2 = makeLayerParams(for: visibleLayers[2], landmarks: landmarks) }
            if visibleLayers.count > 3 { fusedParams.layer3 = makeLayerParams(for: visibleLayers[3], landmarks: landmarks) }

            encoder.setComputePipelineState(fusedPipeline)
            encoder.setTexture(baseTexture ?? dummy, index: 0)
            encoder.setTexture(visibleLayers.count > 0 ? visibleLayers[0].texture : dummy, index: 1)
            encoder.setTexture(visibleLayers.count > 1 ? visibleLayers[1].texture : dummy, index: 2)
            encoder.setTexture(visibleLayers.count > 2 ? visibleLayers[2].texture : dummy, index: 3)
            encoder.setTexture(visibleLayers.count > 3 ? visibleLayers[3].texture : dummy, index: 4)
            encoder.setTexture(outWriteView, index: 5)
            encoder.setBytes(&fusedParams, length: MemoryLayout<CosmeticFusedStackParamsCPU>.stride, index: 0)
            dispatch2D(encoder: encoder, pipeline: fusedPipeline, width: resolvedWidth, height: resolvedHeight)
            recordedGPUWork = true
        } else if let canvases = workingCanvases {
            var src = canvases.a
            var dst = canvases.b
            var mutableCopy = copyParams

            encoder.setComputePipelineState(copyBasePipeline)
            encoder.setTexture(baseTexture ?? dummy, index: 0)
            encoder.setTexture(src, index: 1)
            encoder.setBytes(&mutableCopy, length: MemoryLayout<CosmeticBaseCopyParamsCPU>.stride, index: 0)
            dispatch2D(encoder: encoder, pipeline: copyBasePipeline, width: resolvedWidth, height: resolvedHeight)
            recordedGPUWork = true

            for layer in visibleLayers {
                var layerParams = makeLayerParams(for: layer, landmarks: landmarks)
                encoder.setComputePipelineState(compositeLayerPipeline)
                encoder.setTexture(src, index: 0)
                encoder.setTexture(layer.texture, index: 1)
                encoder.setTexture(dst, index: 2)
                encoder.setBytes(&layerParams, length: MemoryLayout<CosmeticLayerParamsCPU>.stride, index: 0)
                dispatch2D(encoder: encoder, pipeline: compositeLayerPipeline, width: resolvedWidth, height: resolvedHeight)
                swap(&src, &dst)
            }

            var finalizeColor = CosmeticFinalizeParamsCPU(encodeSRGB: sRGB ? 1 : 0)
            encoder.setComputePipelineState(finalizeOutputPipeline)
            encoder.setTexture(src, index: 0)
            encoder.setTexture(outWriteView, index: 1)
            encoder.setBytes(&finalizeColor, length: MemoryLayout<CosmeticFinalizeParamsCPU>.stride, index: 0)
            dispatch2D(encoder: encoder, pipeline: finalizeOutputPipeline, width: resolvedWidth, height: resolvedHeight)
        }

        // --- Optional per-pixel finish pass (G=roughness, B=metallic) ---
        if let finOut = finishTexture, let canvases = workingCanvases {
            var src = canvases.a
            var dst = canvases.b

            let solidRoughness = max(0, min(1, baseFinishRoughnessFactor ?? 1.0))
            let solidMetallic = max(0, min(1, baseFinishMetallicFactor ?? 0.0))
            let mulRoughness = max(0, min(1, baseFinishRoughnessFactor ?? 1.0))
            let mulMetallic = max(0, min(1, baseFinishMetallicFactor ?? 1.0))

            var finCopy = CosmeticBaseCopyParamsCPU(
                solidColor: SIMD4<Float>(0, solidRoughness, solidMetallic, 1),
                baseMultiplier: SIMD4<Float>(1, mulRoughness, mulMetallic, 1),
                hasBaseTexture: baseFinishTexture != nil ? 1 : 0,
                decodeBaseSRGB: 0
            )
            encoder.setComputePipelineState(copyBasePipeline)
            encoder.setTexture(baseFinishTexture ?? dummy, index: 0)
            encoder.setTexture(src, index: 1)
            encoder.setBytes(&finCopy, length: MemoryLayout<CosmeticBaseCopyParamsCPU>.stride, index: 0)
            dispatch2D(encoder: encoder, pipeline: copyBasePipeline, width: resolvedWidth, height: resolvedHeight)
            recordedGPUWork = true

            for layer in visibleLayers where layer.finish != nil || layer.blendMode == .eraseAlpha {
                var layerParams = makeLayerParams(for: layer, landmarks: landmarks)
                encoder.setComputePipelineState(compositeFinishPipeline)
                encoder.setTexture(src, index: 0)
                encoder.setTexture(layer.texture, index: 1)
                encoder.setTexture(dst, index: 2)
                encoder.setBytes(&layerParams, length: MemoryLayout<CosmeticLayerParamsCPU>.stride, index: 0)
                dispatch2D(encoder: encoder, pipeline: compositeFinishPipeline, width: resolvedWidth, height: resolvedHeight)
                swap(&src, &dst)
            }

            var finalizeFinish = CosmeticFinalizeParamsCPU(encodeSRGB: 0)
            encoder.setComputePipelineState(finalizeOutputPipeline)
            encoder.setTexture(src, index: 0)
            encoder.setTexture(finOut, index: 1)
            encoder.setBytes(&finalizeFinish, length: MemoryLayout<CosmeticFinalizeParamsCPU>.stride, index: 0)
            dispatch2D(encoder: encoder, pipeline: finalizeOutputPipeline, width: resolvedWidth, height: resolvedHeight)
        }

        encoder.endEncoding()
        encoderEnded = true

        // Generate full mipmap chains on the composited textures
        let needsColorMips = outTexture.mipmapLevelCount > 1
        let needsFinishMips = (finishTexture?.mipmapLevelCount ?? 0) > 1
        if needsColorMips || needsFinishMips {
            guard let blit = commandBuffer.makeBlitCommandEncoder() else {
                throw VRMCosmeticError.commandEncodingFailed("makeBlitCommandEncoder returned nil for mipmap generation")
            }
            blit.label = "VRM Cosmetic Mipmaps"
            var blitEnded = false
            defer {
                if !blitEnded {
                    blit.endEncoding()
                }
            }
            if needsColorMips {
                blit.generateMipmaps(for: outTexture)
                recordedGPUWork = true
            }
            if let finishTexture, needsFinishMips {
                blit.generateMipmaps(for: finishTexture)
                recordedGPUWork = true
            }
            blit.endEncoding()
            blitEnded = true
        }

        return (color: outTexture, finish: finishTexture)
    }

    private func registerReleaseAllCompletionHandler(on commandBuffer: MTLCommandBuffer, leases: LeaseBatch) {
        guard leases.hasAnyLeases else { return }
        commandBuffer.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            self.stateLock.lock()
            leases.releaseAllLocked()
            self.stateLock.unlock()
        }
    }

    // MARK: - Lock-Ordered Binding & Routing Helpers (Lock Order: model.lock -> stateLock)

    private func withModelEdit<T>(_ model: VRMModel?, _ body: (VRMModelEditor?) throws -> T) rethrows -> T {
        if let model {
            return try model.edit { editor in
                try body(editor)
            }
        }
        return try body(nil)
    }

    private func withOrderedModelEditsRecursive<R>(
        _ owners: ArraySlice<VRMModel>,
        accumulated: [(model: VRMModel, editor: VRMModelEditor)],
        _ body: ([(model: VRMModel, editor: VRMModelEditor)]) throws -> R
    ) rethrows -> R {
        guard let first = owners.first else {
            return try body(accumulated)
        }
        return try first.edit { editor in
            var next = accumulated
            next.append((model: first, editor: editor))
            return try withOrderedModelEditsRecursive(owners.dropFirst(), accumulated: next, body)
        }
    }

    /// Deduplicates `owners`, sorts them deterministically by `ObjectIdentifier` bit-pattern
    /// (deadlock-free global lock order), recursively opens `owner.edit` for every owner, and
    /// invokes `body` inside the innermost closure with all `(model, editor)` pairs.
    private func withOrderedModelEdits<R>(
        _ owners: [VRMModel],
        _ body: ([(model: VRMModel, editor: VRMModelEditor)]) throws -> R
    ) rethrows -> R {
        var uniqueByID: [ObjectIdentifier: VRMModel] = [:]
        for owner in owners {
            uniqueByID[ObjectIdentifier(owner)] = owner
        }
        let sortedOwners = uniqueByID.values.sorted {
            UInt(bitPattern: ObjectIdentifier($0)) < UInt(bitPattern: ObjectIdentifier($1))
        }
        return try withOrderedModelEditsRecursive(sortedOwners[...], accumulated: [], body)
    }

    private enum StableOwnerEditStep<R> {
        case retry([VRMModel])
        case done(R)
    }

    /// Acquires `edit` locks for every discovered owner in deterministic `ObjectIdentifier` order
    /// followed by `stateLock`, re-checking the live owner set inside the locks and retrying if
    /// new owners appeared while waiting. Guarantees `bodyLocked` runs **exactly once** with all
    /// live owners locked and `stateLock` held, never holding `stateLock` while acquiring any
    /// `VRMModel.lock`.
    private func withStableOwnerEdits<R>(
        initialOwnersLocked: () -> [VRMModel],
        currentOwnersLocked: ([(model: VRMModel, editor: VRMModelEditor)]) -> [VRMModel],
        bodyLocked: ([(model: VRMModel, editor: VRMModelEditor)]) throws -> R
    ) rethrows -> R {
        stateLock.lock()
        var snapshotOwners = initialOwnersLocked()
        stateLock.unlock()

        while true {
            let snapshotIDs = Set(snapshotOwners.map { ObjectIdentifier($0) })
            let step: StableOwnerEditStep<R> = try withOrderedModelEdits(snapshotOwners) { entries in
                stateLock.lock()
                defer { stateLock.unlock() }
                let currentOwners = currentOwnersLocked(entries)
                let currentIDs = Set(currentOwners.map { ObjectIdentifier($0) })
                if currentIDs.isSubset(of: snapshotIDs) {
                    return .done(try bodyLocked(entries))
                }
                return .retry(currentOwners)
            }
            switch step {
            case .done(let value):
                return value
            case .retry(let updatedOwners):
                snapshotOwners = updatedOwners
            }
        }
    }

    private func allocateGenerationLocked() -> UInt64 {
        nextOperationGeneration &+= 1
        return nextOperationGeneration
    }

    private func cleanupMaterialTrackerIfIdleLocked(for key: MaterialBindingKey) {
        if bindings[key] == nil,
           let tracker = materialTrackers[key],
           !tracker.hasPending {
            materialTrackers.removeValue(forKey: key)
        }
    }

    private func cleanupModelTrackerIfIdleLocked(for modelKey: ModelBindingKey) {
        if modelBindings[modelKey] == nil,
           let tracker = modelTrackers[modelKey],
           !tracker.hasPending {
            modelTrackers.removeValue(forKey: modelKey)
        }
    }

    private func pruneDeadBindingsLocked() {
        var deadBindingKeys: [MaterialBindingKey] = []
        for (key, state) in bindings where state.material == nil {
            deadBindingKeys.append(key)
        }
        for key in deadBindingKeys {
            bindings.removeValue(forKey: key)
            cleanupMaterialTrackerIfIdleLocked(for: key)
        }

        var deadMaterialTrackers: [MaterialBindingKey] = []
        for (key, tracker) in materialTrackers where bindings[key] == nil && !tracker.hasPending {
            deadMaterialTrackers.append(key)
        }
        for key in deadMaterialTrackers {
            materialTrackers.removeValue(forKey: key)
        }

        var deadModelBindingKeys: [ModelBindingKey] = []
        for (modelKey, var record) in modelBindings {
            if record.model == nil {
                deadModelBindingKeys.append(modelKey)
            } else {
                record.materials.removeAll { $0.material == nil }
                if record.materials.isEmpty {
                    deadModelBindingKeys.append(modelKey)
                } else {
                    modelBindings[modelKey] = record
                }
            }
        }
        for modelKey in deadModelBindingKeys {
            modelBindings.removeValue(forKey: modelKey)
            cleanupModelTrackerIfIdleLocked(for: modelKey)
        }

        var deadModelTrackers: [ModelBindingKey] = []
        for (modelKey, tracker) in modelTrackers where modelBindings[modelKey] == nil && !tracker.hasPending {
            deadModelTrackers.append(modelKey)
        }
        for modelKey in deadModelTrackers {
            modelTrackers.removeValue(forKey: modelKey)
        }
    }

    private func liveBindingLocked(
        for material: VRMMaterial,
        slot: VRMTextureSlot
    ) -> (key: MaterialBindingKey, state: MaterialBindingState)? {
        let key = MaterialBindingKey(materialID: ObjectIdentifier(material), slot: slot)
        guard let state = bindings[key] else { return nil }
        if state.material === material {
            return (key, state)
        }
        bindings.removeValue(forKey: key)
        cleanupMaterialTrackerIfIdleLocked(for: key)
        return nil
    }

    private func hasCommittedShadeBindingLocked(for material: VRMMaterial) -> Bool {
        guard let shadeBinding = liveBindingLocked(for: material, slot: .shadeMultiply) else {
            return false
        }
        return shadeBinding.state.hasCommittedMutation
    }

    /// Evaluates whether `.baseColor` should keep `mtoon.shadeMultiplyTexture` synced and whether
    /// it needs a distinct wrapper to preserve a different sampler.
    private static func evaluateShadeSync(
        originalBaseWrapper: VRMTexture?,
        originalShadeWrapper: VRMTexture?,
        hasCommittedShadeBinding: Bool
    ) -> (shouldSyncShade: Bool, shadeUsesSeparateSampler: Bool) {
        guard !hasCommittedShadeBinding, let shadeWrapper = originalShadeWrapper else {
            return (false, false)
        }
        if let baseWrapper = originalBaseWrapper, shadeWrapper === baseWrapper {
            return (true, false)
        }
        if let baseMTL = originalBaseWrapper?.mtlTexture,
           let shadeMTL = shadeWrapper.mtlTexture,
           shadeMTL === baseMTL {
            let separateSampler = !(originalBaseWrapper?.sampler === shadeWrapper.sampler)
            return (true, separateSampler)
        }
        return (false, false)
    }

    private func makeNewBindingStateLocked(
        for material: VRMMaterial,
        slot: VRMTextureSlot
    ) -> MaterialBindingState {
        let currentWrapper: VRMTexture?
        switch slot {
        case .baseColor:
            currentWrapper = material.baseColorTexture
        case .emissive:
            currentWrapper = material.emissiveTexture
        case .shadeMultiply:
            // Cross-slot coordination: if `.baseColor` already has a binding syncing
            // `shadeMultiplyTexture`, capture its true pre-cosmetic shade wrapper rather than
            // `.baseColor`'s cosmetic wrapper.
            if let baseBinding = liveBindingLocked(for: material, slot: .baseColor),
               baseBinding.state.shouldSyncShade {
                currentWrapper = baseBinding.state.originalShadeWrapper
            } else {
                currentWrapper = material.mtoon?.shadeMultiplyTexture
            }
        }

        let originalMTL = currentWrapper?.mtlTexture
        let originalShadeWrapper: VRMTexture?
        if slot == .baseColor {
            // Symmetric cross-slot coordination: if `.shadeMultiply` already has a committed binding,
            // capture its true pre-cosmetic wrapper rather than `.shadeMultiply`'s cosmetic wrapper.
            if let shadeBinding = liveBindingLocked(for: material, slot: .shadeMultiply),
               shadeBinding.state.hasCommittedMutation {
                originalShadeWrapper = shadeBinding.state.originalSlotWrapper
            } else {
                originalShadeWrapper = material.mtoon?.shadeMultiplyTexture
            }
        } else {
            originalShadeWrapper = nil
        }
        let evaluated = (slot == .baseColor)
            ? Self.evaluateShadeSync(
                originalBaseWrapper: currentWrapper,
                originalShadeWrapper: originalShadeWrapper,
                hasCommittedShadeBinding: hasCommittedShadeBindingLocked(for: material)
            )
            : (shouldSyncShade: false, shadeUsesSeparateSampler: false)

        return MaterialBindingState(
            material: material,
            originalSlotWrapper: currentWrapper,
            originalBaseMTLTexture: originalMTL,
            originalShadeWrapper: originalShadeWrapper,
            shouldSyncShade: evaluated.shouldSyncShade,
            shadeUsesSeparateSampler: evaluated.shadeUsesSeparateSampler,
            cosmeticSlotWrapper: nil,
            cosmeticShadeWrapper: nil,
            cosmeticFinishWrapper: nil,
            originalMetallicRoughnessTexture: material.metallicRoughnessTexture,
            originalHasCosmeticFinishMap: material.hasCosmeticFinishMap,
            originalMetallicFactor: material.metallicFactor,
            originalRoughnessFactor: material.roughnessFactor,
            modifiedFinish: false,
            hasCommittedMutation: false
        )
    }

    /// Refreshes `originalBaseMTLTexture` (and captures an authored `mtoon.shadeMultiplyTexture`
    /// if a prior `.shadeMultiply` apply ran while `material.mtoon` was still `nil`) so edits via
    /// `VRMModelEditor.replaceTexture(...)` or late MToon attachment are honored on the next `apply`.
    private func refreshProspectiveOriginalLocked(
        _ prospective: inout MaterialBindingState,
        for material: VRMMaterial,
        slot: VRMTextureSlot
    ) -> MTLTexture? {
        if slot == .shadeMultiply, !prospective.hasCommittedMutation, prospective.originalSlotWrapper == nil {
            if let baseBinding = liveBindingLocked(for: material, slot: .baseColor),
               baseBinding.state.shouldSyncShade {
                prospective.originalSlotWrapper = baseBinding.state.originalShadeWrapper
            } else {
                prospective.originalSlotWrapper = material.mtoon?.shadeMultiplyTexture
            }
        }
        let refreshed = prospective.originalSlotWrapper?.mtlTexture ?? prospective.originalBaseMTLTexture
        prospective.originalBaseMTLTexture = refreshed
        return refreshed
    }

    private func registerModelBindingLocked(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        model: VRMModel
    ) {
        let modelKey = ModelBindingKey(modelID: ObjectIdentifier(model), slot: slot)
        var record: ModelBindingRecord
        if let existing = modelBindings[modelKey], existing.model === model {
            record = existing
            record.materials.removeAll { $0.material == nil }
        } else {
            record = ModelBindingRecord(model: model, materials: [])
        }
        let matID = ObjectIdentifier(material)
        if !record.materials.contains(where: { $0.id == matID && $0.material === material }) {
            record.materials.append(WeakMaterialBox(material))
        }
        modelBindings[modelKey] = record
    }

    private func unregisterModelBindingLocked(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        model: VRMModel
    ) {
        let modelKey = ModelBindingKey(modelID: ObjectIdentifier(model), slot: slot)
        guard var record = modelBindings[modelKey], record.model === model else { return }
        let matID = ObjectIdentifier(material)
        let key = MaterialBindingKey(materialID: matID, slot: slot)
        record.materials.removeAll { $0.material == nil || ($0.id == matID && $0.material === material) }
        record.deferredStaleSuperseded.removeValue(forKey: key)
        if record.materials.isEmpty {
            modelBindings.removeValue(forKey: modelKey)
            cleanupModelTrackerIfIdleLocked(for: modelKey)
        } else {
            modelBindings[modelKey] = record
        }
    }

    private func resolveLandmarksLocked(for model: VRMModel?) -> VRMFaceLandmarks {
        _faceLandmarks ?? model?.faceLandmarks ?? .vroidDefault
    }

    /// Resolves the default face material in `landmarks.faceMaterialNames` priority order,
    /// checking exact name match then substring match per name so `"Face_00_SKIN"` (including
    /// VRoid prefixes like `"F00_000_00_Face_00_SKIN"`) wins before lower-priority names like `"Eyeline_00"`.
    private func resolveDefaultFaceMaterial(
        in model: VRMModel,
        landmarks: VRMFaceLandmarks,
        override defaultMaterial: VRMMaterial?
    ) -> VRMMaterial? {
        if let defaultMaterial {
            return defaultMaterial
        }
        for name in landmarks.faceMaterialNames {
            if let exact = model.materials.first(where: { $0.name == name }) {
                return exact
            }
            if let partial = model.materials.first(where: { ($0.name ?? "").contains(name) }) {
                return partial
            }
        }
        return nil
    }

    private func layerMatchesMaterial(
        _ layer: VRMTextureLayer,
        material: VRMMaterial,
        in model: VRMModel?,
        primaryMaterial: VRMMaterial?,
        explicitTargetMaterialNames: Set<String>,
        landmarks: VRMFaceLandmarks
    ) -> Bool {
        guard let region = layer.landmarkRegion else {
            return true
        }
        if let targetMaterialName = landmarks.rect(for: region)?.material {
            return material.name == targetMaterialName
        }
        // Untargeted landmark region (`rect.material == nil`):
        // Skip only when `material` is a known secondary material explicitly targeted by another
        // valid region in `landmarks` (and not the primary face material). This prevents untargeted
        // primary skin layers from bleeding onto `FaceMouth_00` when passed directly, while
        // preserving backward compatibility when callers pass a renamed face-skin material
        // (e.g. `"Face_SKIN"`) on legacy `vroidDefault` models that also contain `"Eyeline_00"`.
        if let matName = material.name,
           explicitTargetMaterialNames.contains(matName) {
            let isPrimary: Bool
            if model != nil, let primaryMaterial {
                isPrimary = (primaryMaterial === material)
            } else if let primaryName = landmarks.faceMaterialNames.first {
                isPrimary = (matName == primaryName || matName.contains(primaryName))
            } else {
                isPrimary = false
            }
            if !isPrimary {
                return false
            }
        }
        return true
    }

    private func matchingLayersLocked(
        for material: VRMMaterial,
        in model: VRMModel?,
        primaryMaterial: VRMMaterial?,
        landmarks: VRMFaceLandmarks
    ) -> [VRMTextureLayer] {
        var explicitTargetNames = Set<String>()
        for rect in landmarks.regions.values where rect.isValid {
            if let name = rect.material {
                explicitTargetNames.insert(name)
            }
        }
        return _layers.filter { layer in
            layer.isVisible && layer.opacity > 0
                && layerMatchesMaterial(
                    layer,
                    material: material,
                    in: model,
                    primaryMaterial: primaryMaterial,
                    explicitTargetMaterialNames: explicitTargetNames,
                    landmarks: landmarks
                )
        }
    }

    private func resolveTargetMaterialGroupsLocked(
        for model: VRMModel,
        landmarks: VRMFaceLandmarks,
        defaultMaterial: VRMMaterial?
    ) -> (primaryMaterial: VRMMaterial?, groups: [(material: VRMMaterial, layers: [VRMTextureLayer])]) {
        let primary = resolveDefaultFaceMaterial(in: model, landmarks: landmarks, override: defaultMaterial)
        let visibleLayers = _layers.filter { $0.isVisible && $0.opacity > 0 }

        var orderedMaterialIDs: [ObjectIdentifier] = []
        var materialsByID: [ObjectIdentifier: VRMMaterial] = [:]
        var layersByID: [ObjectIdentifier: [VRMTextureLayer]] = [:]
        var warnedMissingMaterials = Set<String>()

        for layer in visibleLayers {
            let target: VRMMaterial?
            if let region = layer.landmarkRegion,
               let targetName = landmarks.rect(for: region)?.material {
                // Explicit `VRMUVRect.material` matches glTF `material.name` by exact name
                // (avoiding accidental substring collisions like `"Face"` vs `"FaceMouth_00"`).
                if let defaultMaterial, defaultMaterial.name == targetName {
                    target = defaultMaterial
                } else if let found = model.materials.first(where: { $0.name == targetName }) {
                    target = found
                } else {
                    if warnedMissingMaterials.insert(targetName).inserted {
                        vrmLog(
                            "[VRMTextureLayerStack] Skipping cosmetic region '\(region.rawValue)': target material '\(targetName)' not found in model",
                            level: .warning
                        )
                    }
                    target = nil
                }
            } else {
                target = primary
            }
            guard let target else { continue }
            let id = ObjectIdentifier(target)
            if materialsByID[id] == nil {
                orderedMaterialIDs.append(id)
                materialsByID[id] = target
            }
            layersByID[id, default: []].append(layer)
        }

        if let primary {
            let primaryID = ObjectIdentifier(primary)
            if let idx = orderedMaterialIDs.firstIndex(of: primaryID), idx != 0 {
                orderedMaterialIDs.remove(at: idx)
                orderedMaterialIDs.insert(primaryID, at: 0)
            }
        }

        let groups = orderedMaterialIDs.compactMap { id -> (material: VRMMaterial, layers: [VRMTextureLayer])? in
            guard let mat = materialsByID[id], let matLayers = layersByID[id] else { return nil }
            return (material: mat, layers: matLayers)
        }
        return (primary, groups)
    }

    private static func currentSlotTexture(on material: VRMMaterial, slot: VRMTextureSlot) -> MTLTexture? {
        switch slot {
        case .baseColor: return material.baseColorTexture?.mtlTexture
        case .emissive: return material.emissiveTexture?.mtlTexture
        case .shadeMultiply: return material.mtoon?.shadeMultiplyTexture?.mtlTexture
        }
    }

    /// Assigns material-local `VRMTexture` wrappers onto `material` without mutating any
    /// shared original `VRMTexture` wrappers. Caller holds `model.lock` (if any) and `stateLock`.
    private static func applyMutation(
        result: (color: MTLTexture, finish: MTLTexture?),
        material: VRMMaterial,
        slot: VRMTextureSlot,
        state: inout MaterialBindingState
    ) {
        switch slot {
        case .baseColor:
            let colorWrapper: VRMTexture
            if let existing = state.cosmeticSlotWrapper {
                existing.mtlTexture = result.color
                existing.sampler = state.originalSlotWrapper?.sampler
                colorWrapper = existing
            } else {
                let created = VRMTexture(
                    name: state.originalSlotWrapper?.name ?? "cosmetic_baseColor",
                    mtlTexture: result.color
                )
                created.sampler = state.originalSlotWrapper?.sampler
                state.cosmeticSlotWrapper = created
                colorWrapper = created
            }
            material.baseColorTexture = colorWrapper

            if state.shouldSyncShade, let mtoon = material.mtoon {
                if state.shadeUsesSeparateSampler {
                    let shadeWrapper: VRMTexture
                    if let existingShade = state.cosmeticShadeWrapper {
                        existingShade.mtlTexture = result.color
                        existingShade.sampler = state.originalShadeWrapper?.sampler
                        shadeWrapper = existingShade
                    } else {
                        let created = VRMTexture(
                            name: state.originalShadeWrapper?.name ?? "cosmetic_shade",
                            mtlTexture: result.color
                        )
                        created.sampler = state.originalShadeWrapper?.sampler
                        state.cosmeticShadeWrapper = created
                        shadeWrapper = created
                    }
                    mtoon.shadeMultiplyTexture = shadeWrapper
                } else {
                    mtoon.shadeMultiplyTexture = colorWrapper
                }
            }

            if let finishTex = result.finish {
                let finishWrapper: VRMTexture
                if let existingFinish = state.cosmeticFinishWrapper {
                    existingFinish.mtlTexture = finishTex
                    existingFinish.sampler = state.originalSlotWrapper?.sampler ?? colorWrapper.sampler
                    finishWrapper = existingFinish
                } else {
                    let created = VRMTexture(name: "cosmetic_finish", mtlTexture: finishTex)
                    created.sampler = state.originalSlotWrapper?.sampler ?? colorWrapper.sampler
                    state.cosmeticFinishWrapper = created
                    finishWrapper = created
                }
                material.metallicRoughnessTexture = finishWrapper
                material.hasCosmeticFinishMap = true
                material.metallicFactor = 1.0
                material.roughnessFactor = 1.0
                state.modifiedFinish = true
            } else if state.modifiedFinish {
                material.metallicRoughnessTexture = state.originalMetallicRoughnessTexture
                material.hasCosmeticFinishMap = state.originalHasCosmeticFinishMap
                material.metallicFactor = state.originalMetallicFactor
                material.roughnessFactor = state.originalRoughnessFactor
                state.modifiedFinish = false
            }

        case .emissive:
            let emissiveWrapper: VRMTexture
            if let existing = state.cosmeticSlotWrapper {
                existing.mtlTexture = result.color
                existing.sampler = state.originalSlotWrapper?.sampler
                emissiveWrapper = existing
            } else {
                let created = VRMTexture(
                    name: state.originalSlotWrapper?.name ?? "cosmetic_emissive",
                    mtlTexture: result.color
                )
                created.sampler = state.originalSlotWrapper?.sampler
                state.cosmeticSlotWrapper = created
                emissiveWrapper = created
            }
            material.emissiveTexture = emissiveWrapper

        case .shadeMultiply:
            guard let mtoon = material.mtoon else { return }
            let shadeWrapper: VRMTexture
            if let existing = state.cosmeticSlotWrapper {
                existing.mtlTexture = result.color
                existing.sampler = state.originalSlotWrapper?.sampler
                shadeWrapper = existing
            } else {
                let created = VRMTexture(
                    name: state.originalSlotWrapper?.name ?? "cosmetic_shade",
                    mtlTexture: result.color
                )
                created.sampler = state.originalSlotWrapper?.sampler
                state.cosmeticSlotWrapper = created
                shadeWrapper = created
            }
            mtoon.shadeMultiplyTexture = shadeWrapper
        }
        state.hasCommittedMutation = true
    }

    /// Restores the original `VRMTexture` wrappers and finish properties captured before compositing.
    /// Caller holds `model.lock` (if any) and `stateLock`.
    private static func restoreMutation(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        state: MaterialBindingState
    ) {
        switch slot {
        case .baseColor:
            material.baseColorTexture = state.originalSlotWrapper
            if state.shouldSyncShade {
                material.mtoon?.shadeMultiplyTexture = state.originalShadeWrapper
            }
            if state.modifiedFinish {
                material.metallicRoughnessTexture = state.originalMetallicRoughnessTexture
                material.hasCosmeticFinishMap = state.originalHasCosmeticFinishMap
                material.metallicFactor = state.originalMetallicFactor
                material.roughnessFactor = state.originalRoughnessFactor
            }

        case .emissive:
            material.emissiveTexture = state.originalSlotWrapper

        case .shadeMultiply:
            material.mtoon?.shadeMultiplyTexture = state.originalSlotWrapper
        }
    }

    /// Hands off `shadeMultiplyTexture` ownership when a `.shadeMultiply` binding commits while
    /// `.baseColor` was syncing shade. Caller holds `model.lock` (if any) and `stateLock`.
    private func handoffShadeOwnershipOnCommitLocked(for material: VRMMaterial, committedSlot: VRMTextureSlot) {
        guard committedSlot == .shadeMultiply else { return }
        if let baseBinding = liveBindingLocked(for: material, slot: .baseColor),
           baseBinding.state.shouldSyncShade {
            bindings[baseBinding.key]?.shouldSyncShade = false
        }
    }

    /// Re-evaluates `.baseColor` shade sync before committing (handling `replaceTexture` changes to
    /// shade texture or sampler on distinct wrappers). Caller holds `model.lock` (if any) and `stateLock`.
    private func refreshBaseShadeSyncBeforeCommitLocked(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        state: inout MaterialBindingState
    ) {
        guard slot == .baseColor else { return }
        let wasSyncingShade = state.shouldSyncShade
        let hasCommittedShade = hasCommittedShadeBindingLocked(for: material)
        let evaluated = Self.evaluateShadeSync(
            originalBaseWrapper: state.originalSlotWrapper,
            originalShadeWrapper: state.originalShadeWrapper,
            hasCommittedShadeBinding: hasCommittedShade
        )
        state.shouldSyncShade = evaluated.shouldSyncShade
        state.shadeUsesSeparateSampler = evaluated.shadeUsesSeparateSampler
        if wasSyncingShade && !state.shouldSyncShade && !hasCommittedShade {
            // Shade texture became independent (e.g. via replaceTexture): restore its original wrapper.
            material.mtoon?.shadeMultiplyTexture = state.originalShadeWrapper
        }
    }

    /// When `.shadeMultiply` is cleared or a pending `.shadeMultiply` apply fails, re-enables
    /// `.baseColor` shade sync if `.baseColor` is still committed and its original wrappers are linked.
    /// Caller holds `model.lock` (if any) and `stateLock`.
    @discardableResult
    private func resyncBaseShadeAfterShadeReleaseLocked(for material: VRMMaterial) -> Bool {
        guard !hasCommittedShadeBindingLocked(for: material),
              let baseBinding = liveBindingLocked(for: material, slot: .baseColor),
              baseBinding.state.hasCommittedMutation else {
            return false
        }
        let wasSyncingShade = baseBinding.state.shouldSyncShade
        var baseState = baseBinding.state
        let evaluated = Self.evaluateShadeSync(
            originalBaseWrapper: baseState.originalSlotWrapper,
            originalShadeWrapper: baseState.originalShadeWrapper,
            hasCommittedShadeBinding: false
        )
        baseState.shouldSyncShade = evaluated.shouldSyncShade
        baseState.shadeUsesSeparateSampler = evaluated.shadeUsesSeparateSampler
        guard baseState.shouldSyncShade,
              let colorWrapper = baseState.cosmeticSlotWrapper,
              let mtoon = material.mtoon else {
            bindings[baseBinding.key] = baseState
            if wasSyncingShade && !baseState.shouldSyncShade {
                guard let mtoon = material.mtoon,
                      mtoon.shadeMultiplyTexture !== baseState.originalShadeWrapper else {
                    return false
                }
                mtoon.shadeMultiplyTexture = baseState.originalShadeWrapper
                return true
            }
            return false
        }
        let targetWrapper: VRMTexture
        var didMutate = false
        if baseState.shadeUsesSeparateSampler {
            if let existingShade = baseState.cosmeticShadeWrapper {
                if existingShade.mtlTexture !== colorWrapper.mtlTexture {
                    existingShade.mtlTexture = colorWrapper.mtlTexture
                    didMutate = true
                }
                if existingShade.sampler !== baseState.originalShadeWrapper?.sampler {
                    existingShade.sampler = baseState.originalShadeWrapper?.sampler
                    didMutate = true
                }
                targetWrapper = existingShade
            } else {
                let created = VRMTexture(
                    name: baseState.originalShadeWrapper?.name ?? "cosmetic_shade",
                    mtlTexture: colorWrapper.mtlTexture
                )
                created.sampler = baseState.originalShadeWrapper?.sampler
                baseState.cosmeticShadeWrapper = created
                targetWrapper = created
                didMutate = true
            }
        } else {
            targetWrapper = colorWrapper
        }
        if mtoon.shadeMultiplyTexture !== targetWrapper {
            mtoon.shadeMultiplyTexture = targetWrapper
            didMutate = true
        }
        bindings[baseBinding.key] = baseState
        return didMutate
    }

    @discardableResult
    private func restoreSingleBindingLocked(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        model: VRMModel?
    ) -> Bool {
        let key = MaterialBindingKey(materialID: ObjectIdentifier(material), slot: slot)
        if let model {
            unregisterModelBindingLocked(material: material, slot: slot, model: model)
        }
        guard let existing = liveBindingLocked(for: material, slot: slot) else {
            if materialTrackers[key] != nil {
                let clearGen = allocateGenerationLocked()
                materialTrackers[key]?.invalidateAllPending(using: clearGen)
                cleanupMaterialTrackerIfIdleLocked(for: key)
            }
            if slot == .shadeMultiply {
                return resyncBaseShadeAfterShadeReleaseLocked(for: material)
            }
            return false
        }
        let clearGen = allocateGenerationLocked()
        materialTrackers[key, default: GenerationTracker()].invalidateAllPending(using: clearGen)
        bindings.removeValue(forKey: key)
        cleanupMaterialTrackerIfIdleLocked(for: key)

        var mutated = false
        if existing.state.hasCommittedMutation {
            Self.restoreMutation(material: material, slot: slot, state: existing.state)
            mutated = true
        }
        if slot == .shadeMultiply, resyncBaseShadeAfterShadeReleaseLocked(for: material) {
            mutated = true
        }
        return mutated
    }

    private func cancelPendingSingleLocked(
        key: MaterialBindingKey,
        material: VRMMaterial,
        generation: UInt64,
        model: VRMModel?,
        slot: VRMTextureSlot
    ) {
        materialTrackers[key]?.cancelPending(generation)
        let hasRemainingPending = materialTrackers[key]?.hasPending ?? false
        if !hasRemainingPending,
           let state = bindings[key],
           state.material === material,
           !state.hasCommittedMutation {
            bindings.removeValue(forKey: key)
            if let model {
                unregisterModelBindingLocked(material: material, slot: slot, model: model)
            }
        }
        cleanupMaterialTrackerIfIdleLocked(for: key)
    }

    /// Restores any stale materials whose restoration by a previously committed model-level batch
    /// was deferred due to a newer pending operation that has now failed/cancelled.
    /// Caller holds every affected model's lock (via `withStableOwnerEdits`) and `stateLock`.
    /// Returns the materials whose state actually mutated so the caller can mark every owning
    /// model's editor as modified.
    private func restoreDeferredStaleMaterialsLocked(
        for model: VRMModel,
        slot: VRMTextureSlot
    ) -> [VRMMaterial] {
        let modelKey = ModelBindingKey(modelID: ObjectIdentifier(model), slot: slot)
        guard var record = modelBindings[modelKey],
              record.model === model,
              !record.deferredStaleSuperseded.isEmpty else {
            return []
        }

        var mutatedMaterials: [VRMMaterial] = []
        var restoredIDs = Set<ObjectIdentifier>()

        for (staleKey, maxSuperseded) in Array(record.deferredStaleSuperseded) {
            guard !record.lastCommittedActiveIDs.contains(staleKey.materialID) else {
                record.deferredStaleSuperseded.removeValue(forKey: staleKey)
                continue
            }
            let effectiveLatest = materialTrackers[staleKey]?.effectiveLatestGeneration ?? 0
            if effectiveLatest <= maxSuperseded {
                record.deferredStaleSuperseded.removeValue(forKey: staleKey)
                guard let staleState = bindings[staleKey],
                      let staleMat = staleState.material else {
                    restoredIDs.insert(staleKey.materialID)
                    continue
                }
                let clearGen = allocateGenerationLocked()
                materialTrackers[staleKey, default: GenerationTracker()].invalidateAllPending(using: clearGen)
                bindings.removeValue(forKey: staleKey)
                cleanupMaterialTrackerIfIdleLocked(for: staleKey)
                restoredIDs.insert(staleKey.materialID)
                var matMutated = false
                if staleState.hasCommittedMutation {
                    Self.restoreMutation(material: staleMat, slot: slot, state: staleState)
                    matMutated = true
                }
                if slot == .shadeMultiply, resyncBaseShadeAfterShadeReleaseLocked(for: staleMat) {
                    matMutated = true
                }
                if matMutated {
                    mutatedMaterials.append(staleMat)
                }
            }
        }

        if !restoredIDs.isEmpty {
            record.materials.removeAll { $0.material == nil || restoredIDs.contains($0.id) }
        }
        if record.materials.isEmpty {
            modelBindings.removeValue(forKey: modelKey)
            cleanupModelTrackerIfIdleLocked(for: modelKey)
        } else {
            modelBindings[modelKey] = record
        }

        return mutatedMaterials
    }

    // MARK: - Single-Material Application & Restore

    private struct SingleMaterialEncoded: @unchecked Sendable {
        let key: MaterialBindingKey
        let generation: UInt64
        let color: MTLTexture
        let finish: MTLTexture?
    }

    private enum SingleStageOutcome: @unchecked Sendable {
        case zeroMatch(existingTexture: MTLTexture?)
        case deferredZeroMatch
        case encoded(SingleMaterialEncoded, leases: LeaseBatch)
    }

    private func owningModelsLocked(
        for material: VRMMaterial,
        slot: VRMTextureSlot,
        excluding excludedModel: VRMModel? = nil
    ) -> [VRMModel] {
        let matID = ObjectIdentifier(material)
        var owners: [VRMModel] = []
        var seenModelIDs = Set<ObjectIdentifier>()
        for (modelKey, record) in modelBindings where modelKey.slot == slot {
            guard let owner = record.model, owner !== excludedModel else { continue }
            if record.materials.contains(where: { $0.id == matID && $0.material === material }),
               seenModelIDs.insert(ObjectIdentifier(owner)).inserted {
                owners.append(owner)
            }
        }
        return owners
    }

    private func owningModelsForClearOrZeroMatchLocked(
        for material: VRMMaterial,
        slot: VRMTextureSlot
    ) -> [VRMModel] {
        var owners = owningModelsLocked(for: material, slot: slot)
        let crossSlot: VRMTextureSlot?
        switch slot {
        case .shadeMultiply:
            crossSlot = .baseColor
        case .baseColor:
            crossSlot = .shadeMultiply
        case .emissive:
            crossSlot = nil
        }
        if let crossSlot {
            let crossOwners = owningModelsLocked(for: material, slot: crossSlot)
            var seen = Set(owners.map { ObjectIdentifier($0) })
            for owner in crossOwners where seen.insert(ObjectIdentifier(owner)).inserted {
                owners.append(owner)
            }
        }
        return owners
    }

    private func discoverSingleCommitOwnersLocked(
        for material: VRMMaterial,
        slot: VRMTextureSlot,
        explicitModel: VRMModel?
    ) -> [VRMModel] {
        allOwnersLocked(for: material, slot: slot, including: explicitModel)
    }

    private func allOwnersLocked(
        for material: VRMMaterial,
        slot: VRMTextureSlot,
        including explicitModel: VRMModel? = nil
    ) -> [VRMModel] {
        var owners = owningModelsForClearOrZeroMatchLocked(for: material, slot: slot)
        if let explicitModel {
            owners.append(explicitModel)
        }
        return owners
    }

    /// Executes a deferred zero-match restore strictly inside ALL live owning models' nested
    /// `model.edit` locks (revalidated via `withStableOwnerEdits` in deterministic
    /// `ObjectIdentifier` order) -> `stateLock`, ensuring full restoration, shade resync,
    /// `materialRevision` bumps on every owner, and final `_lastOutputTexture` consistency.
    private func executeDeferredZeroMatch(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        explicitModel: VRMModel?,
        fallbackDummyIfNil: Bool
    ) throws -> MTLTexture? {
        try withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                return allOwnersLocked(for: material, slot: slot, including: explicitModel)
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                return allOwnersLocked(for: material, slot: slot, including: explicitModel)
            },
            bodyLocked: { entries in
                var didMutate = false
                if entries.isEmpty {
                    didMutate = restoreSingleBindingLocked(material: material, slot: slot, model: nil)
                } else {
                    for (idx, entry) in entries.enumerated() {
                        if idx == 0 {
                            if restoreSingleBindingLocked(material: material, slot: slot, model: entry.model) {
                                didMutate = true
                            }
                        } else {
                            unregisterModelBindingLocked(material: material, slot: slot, model: entry.model)
                        }
                    }
                }
                if didMutate {
                    for entry in entries {
                        entry.editor.markMaterialsModified()
                    }
                }

                let existing = Self.currentSlotTexture(on: material, slot: slot)
                _lastOutputTexture = existing
                _lastFinishTexture = nil
                if let existing {
                    return existing
                }
                if fallbackDummyIfNil {
                    return try getOrCreateDummyTextureLocked()
                }
                return nil
            }
        )
    }

    private func executeDeferredZeroMatchRequiringTexture(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        explicitModel: VRMModel?
    ) throws -> MTLTexture {
        if let texture = try executeDeferredZeroMatch(
            material: material,
            slot: slot,
            explicitModel: explicitModel,
            fallbackDummyIfNil: true
        ) {
            return texture
        }
        stateLock.lock()
        defer { stateLock.unlock() }
        return try getOrCreateDummyTextureLocked()
    }

    private func discoverFailureCleanupOwnersLocked(
        materials: [VRMMaterial],
        slot: VRMTextureSlot,
        explicitModel: VRMModel?
    ) -> (owners: [VRMModel], staleTargetModelIDs: Set<ObjectIdentifier>) {
        var owners: [VRMModel] = []
        var staleModels: [VRMModel] = []
        var staleModelIDs = Set<ObjectIdentifier>()

        if let explicitModel {
            owners.append(explicitModel)
            let modelKey = ModelBindingKey(modelID: ObjectIdentifier(explicitModel), slot: slot)
            if let record = modelBindings[modelKey],
               record.model === explicitModel,
               !record.deferredStaleSuperseded.isEmpty {
                staleModels.append(explicitModel)
                staleModelIDs.insert(ObjectIdentifier(explicitModel))
            }
        }

        for mat in materials {
            owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot))
            let matKey = MaterialBindingKey(materialID: ObjectIdentifier(mat), slot: slot)
            for staleOwner in owningModelsWithDeferredStaleLocked(for: matKey, slot: slot) {
                let id = ObjectIdentifier(staleOwner)
                if staleModelIDs.insert(id).inserted {
                    staleModels.append(staleOwner)
                }
                owners.append(staleOwner)
            }
        }

        // For every model with deferred stale materials on `slot`, ALSO lock every owner of every
        // stale material (e.g., an external `.baseColor` owner whose synced shade mutates when a
        // stale `.shadeMultiply` binding restores).
        for staleModel in staleModels {
            let modelKey = ModelBindingKey(modelID: ObjectIdentifier(staleModel), slot: slot)
            guard let record = modelBindings[modelKey], record.model === staleModel else { continue }
            for staleKey in record.deferredStaleSuperseded.keys {
                if let staleMat = bindings[staleKey]?.material {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: staleMat, slot: slot))
                }
            }
        }

        return (owners: owners, staleTargetModelIDs: staleModelIDs)
    }

    private func runFailureCleanup(
        materials: [VRMMaterial],
        slot: VRMTextureSlot,
        explicitModel: VRMModel?,
        leases: LeaseBatch?,
        cancelLocked: () -> Void = {}
    ) {
        withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                return discoverFailureCleanupOwnersLocked(
                    materials: materials,
                    slot: slot,
                    explicitModel: explicitModel
                ).owners
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                return discoverFailureCleanupOwnersLocked(
                    materials: materials,
                    slot: slot,
                    explicitModel: explicitModel
                ).owners
            },
            bodyLocked: { entries in
                let editorByModelID = Dictionary(
                    uniqueKeysWithValues: entries.map { (ObjectIdentifier($0.model), $0.editor) }
                )

                // Snapshot owners BEFORE cancel/restore drops bindings so every affected owner's
                // editor receives markMaterialsModified() when its material mutates.
                var ownersByMatID: [ObjectIdentifier: Set<ObjectIdentifier>] = [:]
                func recordOwners(for mat: VRMMaterial, extra: VRMModel?) {
                    let matID = ObjectIdentifier(mat)
                    let matOwners = allOwnersLocked(for: mat, slot: slot, including: extra)
                    ownersByMatID[matID, default: []].formUnion(matOwners.map { ObjectIdentifier($0) })
                }

                for mat in materials {
                    recordOwners(for: mat, extra: explicitModel)
                }

                leases?.releaseAllLocked()
                cancelLocked()

                let (_, staleTargetIDs) = discoverFailureCleanupOwnersLocked(
                    materials: materials,
                    slot: slot,
                    explicitModel: explicitModel
                )
                for entry in entries where staleTargetIDs.contains(ObjectIdentifier(entry.model)) {
                    let modelKey = ModelBindingKey(modelID: ObjectIdentifier(entry.model), slot: slot)
                    guard let record = modelBindings[modelKey], record.model === entry.model else { continue }
                    for staleKey in record.deferredStaleSuperseded.keys {
                        if let staleMat = bindings[staleKey]?.material {
                            recordOwners(for: staleMat, extra: entry.model)
                        }
                    }
                }

                var mutatedModelIDs = Set<ObjectIdentifier>()

                // 1. Restore deferred stale materials while every affected owner is locked.
                for entry in entries where staleTargetIDs.contains(ObjectIdentifier(entry.model)) {
                    let mutatedMats = restoreDeferredStaleMaterialsLocked(for: entry.model, slot: slot)
                    for mat in mutatedMats {
                        let matID = ObjectIdentifier(mat)
                        mutatedModelIDs.insert(ObjectIdentifier(entry.model))
                        if let owners = ownersByMatID[matID] {
                            mutatedModelIDs.formUnion(owners)
                        }
                    }
                }

                // 2. For `.shadeMultiply`, re-sync base shade in case linkage decoupled via
                //    `replaceTexture` or an uncommitted shade binding was cancelled.
                if slot == .shadeMultiply {
                    for mat in materials {
                        if resyncBaseShadeAfterShadeReleaseLocked(for: mat) {
                            let matID = ObjectIdentifier(mat)
                            if let owners = ownersByMatID[matID] {
                                mutatedModelIDs.formUnion(owners)
                            }
                        }
                    }
                }

                for modelID in mutatedModelIDs {
                    editorByModelID[modelID]?.markMaterialsModified()
                }
            }
        )
    }

    private func stageAndEncodeSingleLocked(
        material: VRMMaterial,
        slot: VRMTextureSlot,
        in model: VRMModel?,
        editor: VRMModelEditor?,
        allOwnerEntries: [(model: VRMModel, editor: VRMModelEditor)]? = nil,
        width: Int?,
        height: Int?,
        preserveAuthoredFinish: Bool,
        isCallerOwnedCommandBuffer: Bool,
        commandBuffer: MTLCommandBuffer
    ) throws -> SingleStageOutcome {
        pruneDeadBindingsLocked()
        let resolvedLandmarks = resolveLandmarksLocked(for: model)
        let primaryMaterial = model.flatMap { resolveDefaultFaceMaterial(in: $0, landmarks: resolvedLandmarks, override: nil) }
        let matched = matchingLayersLocked(
            for: material,
            in: model,
            primaryMaterial: primaryMaterial,
            landmarks: resolvedLandmarks
        )

        if matched.isEmpty {
            if let entries = allOwnerEntries {
                var didMutate = false
                if entries.isEmpty {
                    didMutate = restoreSingleBindingLocked(material: material, slot: slot, model: nil)
                } else {
                    for (idx, entry) in entries.enumerated() {
                        if idx == 0 {
                            if restoreSingleBindingLocked(material: material, slot: slot, model: entry.model) {
                                didMutate = true
                            }
                        } else {
                            unregisterModelBindingLocked(material: material, slot: slot, model: entry.model)
                        }
                    }
                }
                if didMutate {
                    for entry in entries {
                        entry.editor.markMaterialsModified()
                    }
                }
                let existing = Self.currentSlotTexture(on: material, slot: slot)
                _lastOutputTexture = existing
                _lastFinishTexture = nil
                return .zeroMatch(existingTexture: existing)
            }
            let otherOwners = owningModelsForClearOrZeroMatchLocked(for: material, slot: slot)
                .filter { $0 !== model }
            if !otherOwners.isEmpty {
                // Defer ALL material mutations and texture reads until we hold every live owner's
                // lock (revalidated via `withStableOwnerEdits`) -> `stateLock`.
                return .deferredZeroMatch
            }
            if restoreSingleBindingLocked(material: material, slot: slot, model: model) {
                editor?.markMaterialsModified()
            }
            let existing = Self.currentSlotTexture(on: material, slot: slot)
            _lastOutputTexture = existing
            _lastFinishTexture = nil
            return .zeroMatch(existingTexture: existing)
        }

        let key = MaterialBindingKey(materialID: ObjectIdentifier(material), slot: slot)
        let existingLive = liveBindingLocked(for: material, slot: slot)?.state
        var prospective = existingLive ?? makeNewBindingStateLocked(for: material, slot: slot)
        let refreshedBase = refreshProspectiveOriginalLocked(&prospective, for: material, slot: slot)

        let seedAuthored = slot == .baseColor && preserveAuthoredFinish
        let baseFinishTex = seedAuthored ? prospective.originalMetallicRoughnessTexture?.mtlTexture : nil

        // Pre-validate formats & dimensions BEFORE mutating bindings or trackers.
        let validated = try validateCompositeInputs(
            baseTexture: refreshedBase,
            explicitWidth: width,
            explicitHeight: height,
            baseFinishTexture: baseFinishTex,
            visibleLayers: matched
        )

        let wasCreated = (existingLive == nil)
        bindings[key] = prospective

        let leases = LeaseBatch()
        var cbCanvases: [CanvasSizeKey: (a: MTLTexture, b: MTLTexture)] = [:]
        var recordedGPUWork = false
        let result: (color: MTLTexture, finish: MTLTexture?)
        do {
            result = try encodeCompositeInternalLocked(
                baseTexture: refreshedBase,
                resolvedWidth: validated.width,
                resolvedHeight: validated.height,
                sRGB: true,
                baseFinishTexture: baseFinishTex,
                baseFinishMetallicFactor: seedAuthored ? prospective.originalMetallicFactor : nil,
                baseFinishRoughnessFactor: seedAuthored ? prospective.originalRoughnessFactor : nil,
                bindingKey: key,
                visibleLayers: matched,
                landmarks: resolvedLandmarks,
                queueID: ObjectIdentifier(commandBuffer.commandQueue),
                commandBufferCanvases: &cbCanvases,
                preLeasedExcludedRootIDs: nil,
                leases: leases,
                recordedGPUWork: &recordedGPUWork,
                commandBuffer: commandBuffer
            )
        } catch {
            if isCallerOwnedCommandBuffer && recordedGPUWork {
                registerReleaseAllCompletionHandler(on: commandBuffer, leases: leases)
            } else {
                leases.releaseAllLocked()
            }
            if wasCreated {
                bindings.removeValue(forKey: key)
                cleanupMaterialTrackerIfIdleLocked(for: key)
            }
            throw error
        }

        let generation = allocateGenerationLocked()
        materialTrackers[key, default: GenerationTracker()].recordPending(generation)
        if let model {
            registerModelBindingLocked(material: material, slot: slot, model: model)
        }
        return .encoded(
            SingleMaterialEncoded(
                key: key,
                generation: generation,
                color: result.color,
                finish: result.finish
            ),
            leases: leases
        )
    }

    private func owningModelsWithDeferredStaleLocked(
        for key: MaterialBindingKey,
        slot: VRMTextureSlot,
        excluding excludedModel: VRMModel? = nil
    ) -> [VRMModel] {
        var owners: [VRMModel] = []
        for (modelKey, record) in modelBindings where modelKey.slot == slot {
            if let owner = record.model,
               owner !== excludedModel,
               record.deferredStaleSuperseded[key] != nil {
                owners.append(owner)
            }
        }
        return owners
    }

    private func isGenerationSupersededByDeferredStaleLocked(
        key: MaterialBindingKey,
        generation: UInt64,
        slot: VRMTextureSlot
    ) -> Bool {
        for (modelKey, record) in modelBindings where modelKey.slot == slot {
            if record.model != nil,
               let deferredSuperseded = record.deferredStaleSuperseded[key],
               generation <= deferredSuperseded {
                return true
            }
        }
        return false
    }

    private func clearDeferredStaleForCommittedGenerationLocked(
        key: MaterialBindingKey,
        generation: UInt64,
        slot: VRMTextureSlot
    ) {
        for (modelKey, var record) in modelBindings where modelKey.slot == slot {
            guard record.model != nil,
                  let deferredSuperseded = record.deferredStaleSuperseded[key],
                  generation > deferredSuperseded else {
                continue
            }
            record.deferredStaleSuperseded.removeValue(forKey: key)
            modelBindings[modelKey] = record
        }
    }

    private func commitSingleMaterialLocked(
        encoded: SingleMaterialEncoded,
        material: VRMMaterial,
        slot: VRMTextureSlot,
        model: VRMModel?,
        editorByModelID: [ObjectIdentifier: VRMModelEditor]
    ) {
        // Reject older single-material applies already marked for deferred restoration by a newer model batch.
        if isGenerationSupersededByDeferredStaleLocked(
            key: encoded.key,
            generation: encoded.generation,
            slot: slot
        ) {
            cancelPendingSingleLocked(
                key: encoded.key,
                material: material,
                generation: encoded.generation,
                model: model,
                slot: slot
            )
            return
        }

        let canCommit = materialTrackers[encoded.key]?.tryCommit(encoded.generation) ?? false
        guard canCommit,
              var state = bindings[encoded.key],
              state.material === material else {
            cancelPendingSingleLocked(
                key: encoded.key,
                material: material,
                generation: encoded.generation,
                model: model,
                slot: slot
            )
            return
        }
        let affectedOwners = discoverSingleCommitOwnersLocked(
            for: material,
            slot: slot,
            explicitModel: model
        )
        handoffShadeOwnershipOnCommitLocked(for: material, committedSlot: slot)
        refreshBaseShadeSyncBeforeCommitLocked(material: material, slot: slot, state: &state)
        Self.applyMutation(
            result: (color: encoded.color, finish: encoded.finish),
            material: material,
            slot: slot,
            state: &state
        )
        bindings[encoded.key] = state
        if let model {
            registerModelBindingLocked(material: material, slot: slot, model: model)
        }
        clearDeferredStaleForCommittedGenerationLocked(
            key: encoded.key,
            generation: encoded.generation,
            slot: slot
        )
        _lastOutputTexture = encoded.color
        _lastFinishTexture = encoded.finish

        var markedIDs = Set<ObjectIdentifier>()
        for owner in affectedOwners {
            let id = ObjectIdentifier(owner)
            if markedIDs.insert(id).inserted {
                editorByModelID[id]?.markMaterialsModified()
            }
        }
    }

    private func publishSingleMaterial(
        encoded: SingleMaterialEncoded,
        material: VRMMaterial,
        slot: VRMTextureSlot,
        model: VRMModel?,
        leases: LeaseBatch,
        releaseGPUWorkFirst: Bool
    ) {
        withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                return discoverSingleCommitOwnersLocked(
                    for: material,
                    slot: slot,
                    explicitModel: model
                )
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                return discoverSingleCommitOwnersLocked(
                    for: material,
                    slot: slot,
                    explicitModel: model
                )
            },
            bodyLocked: { entries in
                let editorByModelID = Dictionary(
                    uniqueKeysWithValues: entries.map { (ObjectIdentifier($0.model), $0.editor) }
                )
                if releaseGPUWorkFirst {
                    leases.releaseGPUWorkLocked()
                }
                commitSingleMaterialLocked(
                    encoded: encoded,
                    material: material,
                    slot: slot,
                    model: model,
                    editorByModelID: editorByModelID
                )
                // Release output-slot leases right AFTER binding so avoidTexture now protects the slot.
                leases.releaseOutputsLocked()
            }
        )
    }

    /// Encodes GPU compositing onto a caller-owned `commandBuffer` without committing or blocking,
    /// and immediately binds material-local triple-buffered output texture(s) onto `material`'s `slot`.
    ///
    /// Layers whose landmark region targets a different material are excluded.
    /// When zero visible layers match `material`, any previously applied cosmetic state is
    /// restored, the material is left untouched, and its existing base texture (or a 1x1
    /// transparent dummy texture if untextured) is returned.
    ///
    /// - Important: `material`'s texture slot is updated immediately before `commandBuffer` runs.
    ///   The caller owns committing `commandBuffer`; if `commandBuffer` is discarded without
    ///   committing, `material` will remain bound to uninitialized textures until
    ///   ``clear(from:slot:in:)`` or a subsequent `apply` is called, and leased ring/canvas slots
    ///   remain pinned with subsequent applies falling back to transient allocations. If encoding
    ///   fails after GPU passes were already recorded into `commandBuffer`, leases are released
    ///   upon `commandBuffer` completion rather than immediately.
    @discardableResult
    public func encodeApply(
        to material: VRMMaterial,
        slot: VRMTextureSlot = .baseColor,
        in model: VRMModel? = nil,
        width: Int? = nil,
        height: Int? = nil,
        preserveAuthoredFinish: Bool = false,
        commandBuffer: MTLCommandBuffer
    ) throws -> (color: MTLTexture, finish: MTLTexture?) {
        try withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                return allOwnersLocked(for: material, slot: slot, including: model)
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                return allOwnersLocked(for: material, slot: slot, including: model)
            },
            bodyLocked: { entries in
                let editorByModelID = Dictionary(
                    uniqueKeysWithValues: entries.map { (ObjectIdentifier($0.model), $0.editor) }
                )
                let primaryEditor = model.flatMap { editorByModelID[ObjectIdentifier($0)] }

                let outcome = try stageAndEncodeSingleLocked(
                    material: material,
                    slot: slot,
                    in: model,
                    editor: primaryEditor,
                    allOwnerEntries: entries,
                    width: width,
                    height: height,
                    preserveAuthoredFinish: preserveAuthoredFinish,
                    isCallerOwnedCommandBuffer: true,
                    commandBuffer: commandBuffer
                )

                switch outcome {
                case .zeroMatch(let existing):
                    if let existing {
                        return (color: existing, finish: nil)
                    }
                    let dummy = try getOrCreateDummyTextureLocked()
                    return (color: dummy, finish: nil)

                case .deferredZeroMatch:
                    let existing = Self.currentSlotTexture(on: material, slot: slot)
                    return (color: try existing ?? getOrCreateDummyTextureLocked(), finish: nil)

                case .encoded(let encoded, let leases):
                    registerReleaseAllCompletionHandler(on: commandBuffer, leases: leases)
                    commitSingleMaterialLocked(
                        encoded: encoded,
                        material: material,
                        slot: slot,
                        model: model,
                        editorByModelID: editorByModelID
                    )
                    return (color: encoded.color, finish: encoded.finish)
                }
            }
        )
    }

    /// Asynchronously composites this layer stack onto `material`'s `slot` without blocking
    /// the calling thread, suspending until GPU completion before updating the material.
    ///
    /// - Note: If a newer apply or `clear` supersedes this call while it is in flight on the GPU,
    ///   this call still returns the textures it composited without binding them onto `material`.
    @discardableResult
    public func applyAsync(
        to material: VRMMaterial,
        slot: VRMTextureSlot = .baseColor,
        in model: VRMModel? = nil,
        width: Int? = nil,
        height: Int? = nil,
        preserveAuthoredFinish: Bool = false,
        commandQueue: MTLCommandQueue? = nil
    ) async throws -> (color: MTLTexture, finish: MTLTexture?) {
        // Allocate MTLCommandBuffer OUTSIDE all locks (queue.makeCommandBuffer can block at queue capacity).
        guard let queue = commandQueue ?? defaultCommandQueue,
              let commandBuffer = queue.makeCommandBuffer() else {
            throw VRMCosmeticError.commandEncodingFailed("Failed to create command buffer")
        }
        commandBuffer.label = "VRM Cosmetic Composite Async"

        enum AsyncSingleResult: @unchecked Sendable {
            case zeroMatch(color: MTLTexture)
            case deferredZeroMatch
            case completed(SingleMaterialEncoded, LeaseBatch)
        }

        var stagedLeasesForError: LeaseBatch?
        let outcome: AsyncSingleResult
        do {
            outcome = try await withCheckedThrowingContinuation { continuation in
                var immediateResult: AsyncSingleResult?
                var immediateError: Error?

                do {
                    try withModelEdit(model) { editor in
                        stateLock.lock()
                        defer { stateLock.unlock() }

                        let staged = try stageAndEncodeSingleLocked(
                            material: material,
                            slot: slot,
                            in: model,
                            editor: editor,
                            width: width,
                            height: height,
                            preserveAuthoredFinish: preserveAuthoredFinish,
                            isCallerOwnedCommandBuffer: false,
                            commandBuffer: commandBuffer
                        )

                        switch staged {
                        case .zeroMatch(let existing):
                            let tex = try existing ?? getOrCreateDummyTextureLocked()
                            immediateResult = .zeroMatch(color: tex)

                        case .deferredZeroMatch:
                            immediateResult = .deferredZeroMatch

                        case .encoded(let encoded, let leases):
                            stagedLeasesForError = leases
                            let completionHook = testingOnSingleAsyncComplete
                            commandBuffer.addCompletedHandler { [weak self] completedCB in
                                let cbError = completedCB.error
                                let finish: @Sendable (Error?) -> Void = { injectedError in
                                    let effectiveError: Error? = cbError ?? injectedError
                                    if let self {
                                        self.stateLock.lock()
                                        if effectiveError != nil {
                                            leases.releaseAllLocked()
                                            self.cancelPendingSingleLocked(
                                                key: encoded.key,
                                                material: material,
                                                generation: encoded.generation,
                                                model: model,
                                                slot: slot
                                            )
                                        } else {
                                            // Release GPU-work leases now; keep output-slot leases pinned until Phase 3 publishes.
                                            leases.releaseGPUWorkLocked()
                                        }
                                        self.stateLock.unlock()
                                    }
                                    if let error = effectiveError {
                                        continuation.resume(throwing: VRMCosmeticError.commandEncodingFailed(error.localizedDescription))
                                    } else {
                                        continuation.resume(returning: .completed(encoded, leases))
                                    }
                                }
                                if let completionHook {
                                    // Offload test hooks from Metal's completion callback thread
                                    // (which is serial across queues on iOS Simulator).
                                    DispatchQueue.global(qos: .userInitiated).async {
                                        finish(completionHook())
                                    }
                                } else {
                                    finish(nil)
                                }
                            }
                            // Commit BEFORE unlocking stateLock so FIFO submission matches ring acquisition.
                            commandBuffer.commit()
                        }
                    }
                } catch {
                    immediateError = error
                }

                // Resume early/error continuations strictly OUTSIDE model.lock and stateLock.
                if let immediateError {
                    continuation.resume(throwing: immediateError)
                } else if let immediateResult {
                    continuation.resume(returning: immediateResult)
                }
            }
        } catch {
            runFailureCleanup(
                materials: [material],
                slot: slot,
                explicitModel: model,
                leases: stagedLeasesForError
            )
            throw error
        }

        switch outcome {
        case .zeroMatch(let color):
            return (color: color, finish: nil)

        case .deferredZeroMatch:
            let tex = try executeDeferredZeroMatchRequiringTexture(
                material: material,
                slot: slot,
                explicitModel: model
            )
            return (color: tex, finish: nil)

        case .completed(let encoded, let leases):
            publishSingleMaterial(
                encoded: encoded,
                material: material,
                slot: slot,
                model: model,
                leases: leases,
                releaseGPUWorkFirst: false
            )
            return (color: encoded.color, finish: encoded.finish)
        }
    }

    /// Composites this layer stack onto `material`'s `slot` (non-destructively from its original base texture).
    ///
    /// Layers whose landmark region targets a different material are skipped.
    /// When zero visible layers match `material`, any prior cosmetic state on `material` is restored
    /// and its base texture is left intact.
    ///
    /// - Note: If the underlying base or shade texture is updated via `VRMModelEditor.replaceTexture(...)`
    ///   while painted, re-call `apply(...)` to re-composite onto the updated texture.
    public func apply(
        to material: VRMMaterial,
        slot: VRMTextureSlot = .baseColor,
        in model: VRMModel? = nil,
        width: Int? = nil,
        height: Int? = nil,
        preserveAuthoredFinish: Bool = false,
        commandQueue: MTLCommandQueue? = nil
    ) throws {
        // Allocate MTLCommandBuffer OUTSIDE all locks (queue.makeCommandBuffer can block at queue capacity).
        guard let queue = commandQueue ?? defaultCommandQueue,
              let commandBuffer = queue.makeCommandBuffer() else {
            throw VRMCosmeticError.commandEncodingFailed("Failed to create command buffer")
        }
        commandBuffer.label = "VRM Cosmetic Composite Sync"

        var stagedEncoded: SingleMaterialEncoded?
        var stagedLeases: LeaseBatch?
        var isDeferredZeroMatch = false

        try withModelEdit(model) { editor in
            stateLock.lock()
            defer { stateLock.unlock() }

            let outcome = try stageAndEncodeSingleLocked(
                material: material,
                slot: slot,
                in: model,
                editor: editor,
                width: width,
                height: height,
                preserveAuthoredFinish: preserveAuthoredFinish,
                isCallerOwnedCommandBuffer: false,
                commandBuffer: commandBuffer
            )

            switch outcome {
            case .zeroMatch:
                return

            case .deferredZeroMatch:
                isDeferredZeroMatch = true
                return

            case .encoded(let encoded, let leases):
                commandBuffer.commit()
                stagedEncoded = encoded
                stagedLeases = leases
            }
        }

        if isDeferredZeroMatch {
            _ = try executeDeferredZeroMatch(
                material: material,
                slot: slot,
                explicitModel: model,
                fallbackDummyIfNil: false
            )
            return
        }

        guard let encoded = stagedEncoded, let leases = stagedLeases else {
            return
        }

        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error {
            runFailureCleanup(
                materials: [material],
                slot: slot,
                explicitModel: model,
                leases: leases,
                cancelLocked: {
                    cancelPendingSingleLocked(
                        key: encoded.key,
                        material: material,
                        generation: encoded.generation,
                        model: model,
                        slot: slot
                    )
                }
            )
            throw VRMCosmeticError.commandEncodingFailed(error.localizedDescription)
        }

        publishSingleMaterial(
            encoded: encoded,
            material: material,
            slot: slot,
            model: model,
            leases: leases,
            releaseGPUWorkFirst: true
        )
    }

    /// Restores `material`'s `slot` (including any synced `shadeMultiplyTexture` and finish map)
    /// back to its original pre-cosmetic state.
    public func clear(
        from material: VRMMaterial,
        slot: VRMTextureSlot = .baseColor,
        in model: VRMModel? = nil
    ) {
        withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                return allOwnersLocked(for: material, slot: slot, including: model)
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                return allOwnersLocked(for: material, slot: slot, including: model)
            },
            bodyLocked: { entries in
                var didMutate = false
                if entries.isEmpty {
                    didMutate = restoreSingleBindingLocked(material: material, slot: slot, model: nil)
                } else {
                    for (idx, entry) in entries.enumerated() {
                        if idx == 0 {
                            if restoreSingleBindingLocked(material: material, slot: slot, model: entry.model) {
                                didMutate = true
                            }
                        } else {
                            unregisterModelBindingLocked(material: material, slot: slot, model: entry.model)
                        }
                    }
                }
                if didMutate {
                    for entry in entries {
                        entry.editor.markMaterialsModified()
                    }
                }
            }
        )
    }

    // MARK: - Multi-Material Model-Level Application & Restore

    private struct MultiMaterialEncodedEntry: @unchecked Sendable {
        let material: VRMMaterial
        let key: MaterialBindingKey
        let generation: UInt64
        let color: MTLTexture
        let finish: MTLTexture?
    }

    private struct MultiMaterialEncodedBatch: @unchecked Sendable {
        let entries: [MultiMaterialEncodedEntry]
        let primaryMaterial: VRMMaterial?
        let modelKey: ModelBindingKey
        let batchGeneration: UInt64
        let staleMaxSupersededGeneration: [MaterialBindingKey: UInt64]
    }

    private enum ModelStageOutcome: @unchecked Sendable {
        case empty
        case deferredEmpty(primaryMaterial: VRMMaterial?)
        case encoded(MultiMaterialEncodedBatch, leases: LeaseBatch)
    }

    private func collectModelClearCandidatesLocked(
        for model: VRMModel,
        slot: VRMTextureSlot,
        includeModelMaterials: Bool
    ) -> [VRMMaterial] {
        let modelKey = ModelBindingKey(modelID: ObjectIdentifier(model), slot: slot)
        var candidates: [VRMMaterial] = []
        var seen = Set<ObjectIdentifier>()
        if let record = modelBindings[modelKey], record.model === model {
            for box in record.materials {
                if let mat = box.material, seen.insert(ObjectIdentifier(mat)).inserted {
                    candidates.append(mat)
                }
            }
        }
        if includeModelMaterials {
            for mat in model.materials where seen.insert(ObjectIdentifier(mat)).inserted {
                candidates.append(mat)
            }
        }
        return candidates
    }

    private func executeDeferredModelEmpty(
        model: VRMModel,
        slot: VRMTextureSlot,
        primaryMaterial: VRMMaterial?
    ) {
        withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                let tracked = collectModelClearCandidatesLocked(for: model, slot: slot, includeModelMaterials: false)
                var owners: [VRMModel] = [model]
                for mat in tracked {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot))
                }
                return owners
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                let tracked = collectModelClearCandidatesLocked(for: model, slot: slot, includeModelMaterials: false)
                var owners: [VRMModel] = [model]
                for mat in tracked {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot))
                }
                return owners
            },
            bodyLocked: { entries in
                let editorByModelID = Dictionary(
                    uniqueKeysWithValues: entries.map { (ObjectIdentifier($0.model), $0.editor) }
                )
                let modelKey = ModelBindingKey(modelID: ObjectIdentifier(model), slot: slot)
                let clearGen = allocateGenerationLocked()
                modelTrackers[modelKey, default: GenerationTracker()].invalidateAllPending(using: clearGen)

                let tracked = collectModelClearCandidatesLocked(for: model, slot: slot, includeModelMaterials: false)
                var ownersByMatID: [ObjectIdentifier: [ObjectIdentifier]] = [:]
                for mat in tracked {
                    let matOwners = allOwnersLocked(for: mat, slot: slot, including: model)
                    ownersByMatID[ObjectIdentifier(mat)] = matOwners.map { ObjectIdentifier($0) }
                }

                modelBindings.removeValue(forKey: modelKey)
                cleanupModelTrackerIfIdleLocked(for: modelKey)

                var mutatedModelIDs = Set<ObjectIdentifier>()
                for mat in tracked {
                    let matID = ObjectIdentifier(mat)
                    if let ownerIDs = ownersByMatID[matID] {
                        for entry in entries where entry.model !== model && ownerIDs.contains(ObjectIdentifier(entry.model)) {
                            unregisterModelBindingLocked(material: mat, slot: slot, model: entry.model)
                        }
                    }
                    if restoreSingleBindingLocked(material: mat, slot: slot, model: nil) {
                        if let ownerIDs = ownersByMatID[matID] {
                            mutatedModelIDs.formUnion(ownerIDs)
                        }
                    }
                }
                for modelID in mutatedModelIDs {
                    editorByModelID[modelID]?.markMaterialsModified()
                }
                _lastOutputTexture = primaryMaterial.flatMap { Self.currentSlotTexture(on: $0, slot: slot) }
                _lastFinishTexture = nil
            }
        )
    }

    private func stageAndEncodeModelBatchLocked(
        for model: VRMModel,
        slot: VRMTextureSlot,
        editor: VRMModelEditor,
        defaultMaterial: VRMMaterial?,
        width: Int?,
        height: Int?,
        preserveAuthoredFinish: Bool,
        isCallerOwnedCommandBuffer: Bool,
        commandBuffer: MTLCommandBuffer
    ) throws -> ModelStageOutcome {
        pruneDeadBindingsLocked()
        let resolvedLandmarks = resolveLandmarksLocked(for: model)
        let (primaryMaterial, groups) = resolveTargetMaterialGroupsLocked(
            for: model,
            landmarks: resolvedLandmarks,
            defaultMaterial: defaultMaterial
        )

        let modelKey = ModelBindingKey(modelID: ObjectIdentifier(model), slot: slot)

        if groups.isEmpty {
            let tracked = collectModelClearCandidatesLocked(for: model, slot: slot, includeModelMaterials: false)
            let hasExternalOwners = tracked.contains { mat in
                owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot).contains { $0 !== model }
            }
            if hasExternalOwners {
                return .deferredEmpty(primaryMaterial: primaryMaterial)
            }
            let clearGen = allocateGenerationLocked()
            modelTrackers[modelKey, default: GenerationTracker()].invalidateAllPending(using: clearGen)
            var anyRestored = false
            if let record = modelBindings.removeValue(forKey: modelKey), record.model === model {
                for box in record.materials {
                    guard let mat = box.material else { continue }
                    if restoreSingleBindingLocked(material: mat, slot: slot, model: nil) {
                        anyRestored = true
                    }
                }
            }
            cleanupModelTrackerIfIdleLocked(for: modelKey)
            if anyRestored {
                editor.markMaterialsModified()
            }
            _lastOutputTexture = primaryMaterial.flatMap { Self.currentSlotTexture(on: $0, slot: slot) }
            _lastFinishTexture = nil
            return .empty
        }

        let seedAuthored = slot == .baseColor && preserveAuthoredFinish

        // 1. Pre-validate EVERY group BEFORE mutating bindings, trackers, or modelBindings.
        struct ProspectiveGroup {
            let material: VRMMaterial
            let key: MaterialBindingKey
            let layers: [VRMTextureLayer]
            let existing: MaterialBindingState?
            let prospective: MaterialBindingState
            let refreshedBase: MTLTexture?
            let resolvedWidth: Int
            let resolvedHeight: Int
            let baseFinishTexture: MTLTexture?
        }

        var prospectiveGroups: [ProspectiveGroup] = []
        prospectiveGroups.reserveCapacity(groups.count)
        for group in groups {
            let key = MaterialBindingKey(materialID: ObjectIdentifier(group.material), slot: slot)
            let existing = liveBindingLocked(for: group.material, slot: slot)?.state
            var prospective = existing ?? makeNewBindingStateLocked(for: group.material, slot: slot)
            let refreshedBase = refreshProspectiveOriginalLocked(&prospective, for: group.material, slot: slot)
            let baseFinishTex = seedAuthored ? prospective.originalMetallicRoughnessTexture?.mtlTexture : nil
            let validated = try validateCompositeInputs(
                baseTexture: refreshedBase,
                explicitWidth: width,
                explicitHeight: height,
                baseFinishTexture: baseFinishTex,
                visibleLayers: group.layers
            )
            prospectiveGroups.append(ProspectiveGroup(
                material: group.material,
                key: key,
                layers: group.layers,
                existing: existing,
                prospective: prospective,
                refreshedBase: refreshedBase,
                resolvedWidth: validated.width,
                resolvedHeight: validated.height,
                baseFinishTexture: baseFinishTex
            ))
        }

        // 2. Reserve the union of ALL groups' input textures up front so an earlier group can
        //    never acquire and overwrite a ring texture needed as input by a later group.
        let leases = LeaseBatch()
        var allGroupInputs: [MTLTexture] = []
        for item in prospectiveGroups {
            if let base = item.refreshedBase { allGroupInputs.append(base) }
            if let fin = item.baseFinishTexture { allGroupInputs.append(fin) }
            for layer in item.layers { allGroupInputs.append(layer.texture) }
        }
        let batchExcludedRootIDs = retainInputRingReadLeasesLocked(textures: allGroupInputs, leases: leases)

        // 3. Stage & encode all groups into the command buffer. Roll back cleanly on failure.
        let queueID = ObjectIdentifier(commandBuffer.commandQueue)
        var cbCanvases: [CanvasSizeKey: (a: MTLTexture, b: MTLTexture)] = [:]
        var newlyCreatedKeys: [MaterialBindingKey] = []
        var rawEncoded: [(material: VRMMaterial, key: MaterialBindingKey, color: MTLTexture, finish: MTLTexture?)] = []
        rawEncoded.reserveCapacity(prospectiveGroups.count)
        var recordedGPUWork = false

        do {
            for (groupIndex, item) in prospectiveGroups.enumerated() {
                bindings[item.key] = item.prospective
                if item.existing == nil {
                    newlyCreatedKeys.append(item.key)
                }
                let result = try encodeCompositeInternalLocked(
                    baseTexture: item.refreshedBase,
                    resolvedWidth: item.resolvedWidth,
                    resolvedHeight: item.resolvedHeight,
                    sRGB: true,
                    baseFinishTexture: item.baseFinishTexture,
                    baseFinishMetallicFactor: seedAuthored ? item.prospective.originalMetallicFactor : nil,
                    baseFinishRoughnessFactor: seedAuthored ? item.prospective.originalRoughnessFactor : nil,
                    bindingKey: item.key,
                    visibleLayers: item.layers,
                    landmarks: resolvedLandmarks,
                    queueID: queueID,
                    commandBufferCanvases: &cbCanvases,
                    preLeasedExcludedRootIDs: batchExcludedRootIDs,
                    leases: leases,
                    recordedGPUWork: &recordedGPUWork,
                    commandBuffer: commandBuffer
                )
                rawEncoded.append((material: item.material, key: item.key, color: result.color, finish: result.finish))
                if let failIdx = testingFailAfterEncodedGroupIndex, failIdx == groupIndex {
                    throw VRMCosmeticError.commandEncodingFailed("Injected partial-encode failure after group \(groupIndex)")
                }
            }
        } catch {
            if isCallerOwnedCommandBuffer && recordedGPUWork {
                registerReleaseAllCompletionHandler(on: commandBuffer, leases: leases)
            } else {
                leases.releaseAllLocked()
            }
            for key in newlyCreatedKeys {
                bindings.removeValue(forKey: key)
                cleanupMaterialTrackerIfIdleLocked(for: key)
            }
            throw error
        }

        // 4. Encoding succeeded for all groups: capture read-only stale snapshot, register pending targets,
        //    and record pending generations on both material and model trackers.
        let activeIDs = Set(prospectiveGroups.map { ObjectIdentifier($0.material) })
        var staleMaxSupersededGeneration: [MaterialBindingKey: UInt64] = [:]
        if let record = modelBindings[modelKey], record.model === model {
            for box in record.materials {
                guard let staleMat = box.material, !activeIDs.contains(box.id) else { continue }
                let staleKey = MaterialBindingKey(materialID: box.id, slot: slot)
                if let staleState = bindings[staleKey], staleState.material === staleMat {
                    staleMaxSupersededGeneration[staleKey] = materialTrackers[staleKey]?.effectiveLatestGeneration ?? 0
                }
            }
        }

        var entries: [MultiMaterialEncodedEntry] = []
        entries.reserveCapacity(rawEncoded.count)
        for item in rawEncoded {
            let gen = allocateGenerationLocked()
            materialTrackers[item.key, default: GenerationTracker()].recordPending(gen)
            registerModelBindingLocked(material: item.material, slot: slot, model: model)
            entries.append(MultiMaterialEncodedEntry(
                material: item.material,
                key: item.key,
                generation: gen,
                color: item.color,
                finish: item.finish
            ))
        }

        let batchGeneration = allocateGenerationLocked()
        modelTrackers[modelKey, default: GenerationTracker()].recordPending(batchGeneration)

        return .encoded(
            MultiMaterialEncodedBatch(
                entries: entries,
                primaryMaterial: primaryMaterial,
                modelKey: modelKey,
                batchGeneration: batchGeneration,
                staleMaxSupersededGeneration: staleMaxSupersededGeneration
            ),
            leases: leases
        )
    }

    private func cancelPendingModelBatchLocked(
        _ batch: MultiMaterialEncodedBatch,
        slot: VRMTextureSlot,
        model: VRMModel
    ) {
        modelTrackers[batch.modelKey]?.cancelPending(batch.batchGeneration)
        for entry in batch.entries {
            cancelPendingSingleLocked(
                key: entry.key,
                material: entry.material,
                generation: entry.generation,
                model: model,
                slot: slot
            )
        }
        cleanupModelTrackerIfIdleLocked(for: batch.modelKey)
    }

    private func discoverModelBatchCommitOwnersLocked(
        _ batch: MultiMaterialEncodedBatch,
        slot: VRMTextureSlot,
        model: VRMModel
    ) -> [VRMModel] {
        var owners: [VRMModel] = [model]
        for entry in batch.entries {
            owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: entry.material, slot: slot))
        }
        if let record = modelBindings[batch.modelKey], record.model === model {
            for box in record.materials {
                if let prevMat = box.material {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: prevMat, slot: slot))
                }
            }
        }
        return owners
    }

    private func commitModelBatchLocked(
        _ batch: MultiMaterialEncodedBatch,
        slot: VRMTextureSlot,
        model: VRMModel,
        editorByModelID: [ObjectIdentifier: VRMModelEditor]
    ) {
        pruneDeadBindingsLocked()

        let canCommitBatch = modelTrackers[batch.modelKey]?.tryCommit(batch.batchGeneration) ?? false
        guard canCommitBatch else {
            cancelPendingModelBatchLocked(batch, slot: slot, model: model)
            return
        }

        // Snapshot affected owners BEFORE mutations/stale restorations remove bindings so every
        // owning model whose material changes receives editor.markMaterialsModified().
        var ownersByMatID: [ObjectIdentifier: Set<ObjectIdentifier>] = [:]
        func recordOwners(for mat: VRMMaterial) {
            let matID = ObjectIdentifier(mat)
            let owners = allOwnersLocked(for: mat, slot: slot, including: model)
            ownersByMatID[matID, default: []].formUnion(owners.map { ObjectIdentifier($0) })
        }
        for entry in batch.entries {
            recordOwners(for: entry.material)
        }
        if let record = modelBindings[batch.modelKey], record.model === model {
            for box in record.materials {
                if let prevMat = box.material {
                    recordOwners(for: prevMat)
                }
            }
        }

        var mutatedModelIDs = Set<ObjectIdentifier>()
        var committedPrimary: (color: MTLTexture, finish: MTLTexture?)?
        var committedLast: (color: MTLTexture, finish: MTLTexture?)?
        var committedMaterials: [VRMMaterial] = []

        for entry in batch.entries {
            let canCommitEntry = materialTrackers[entry.key]?.tryCommit(entry.generation) ?? false
            guard canCommitEntry,
                  var state = bindings[entry.key],
                  state.material === entry.material else {
                cancelPendingSingleLocked(
                    key: entry.key,
                    material: entry.material,
                    generation: entry.generation,
                    model: model,
                    slot: slot
                )
                continue
            }
            handoffShadeOwnershipOnCommitLocked(for: entry.material, committedSlot: slot)
            refreshBaseShadeSyncBeforeCommitLocked(material: entry.material, slot: slot, state: &state)
            Self.applyMutation(
                result: (color: entry.color, finish: entry.finish),
                material: entry.material,
                slot: slot,
                state: &state
            )
            bindings[entry.key] = state
            mutatedModelIDs.insert(ObjectIdentifier(model))
            if let owners = ownersByMatID[ObjectIdentifier(entry.material)] {
                mutatedModelIDs.formUnion(owners)
            }
            committedMaterials.append(entry.material)
            if batch.primaryMaterial === entry.material {
                committedPrimary = (color: entry.color, finish: entry.finish)
            }
            committedLast = (color: entry.color, finish: entry.finish)
        }

        // Restore stale materials from prior batches unless a newer committed or still-pending
        // operation exists on that material (in which case defer restoration until that op resolves).
        var survivingBoxes = committedMaterials.map { WeakMaterialBox($0) }
        var survivingIDs = Set(survivingBoxes.map(\.id))
        let committedActiveIDs = survivingIDs
        var deferredStaleSuperseded: [MaterialBindingKey: UInt64] = [:]

        if let record = modelBindings[batch.modelKey], record.model === model {
            for box in record.materials {
                guard let prevMat = box.material, !survivingIDs.contains(box.id) else { continue }
                let staleKey = MaterialBindingKey(materialID: box.id, slot: slot)
                guard let staleState = bindings[staleKey], staleState.material === prevMat else { continue }

                if let maxSuperseded = batch.staleMaxSupersededGeneration[staleKey] {
                    let effectiveLatest = materialTrackers[staleKey]?.effectiveLatestGeneration ?? 0
                    if effectiveLatest <= maxSuperseded {
                        let clearGen = allocateGenerationLocked()
                        materialTrackers[staleKey, default: GenerationTracker()].invalidateAllPending(using: clearGen)
                        bindings.removeValue(forKey: staleKey)
                        cleanupMaterialTrackerIfIdleLocked(for: staleKey)
                        var prevMutated = false
                        if staleState.hasCommittedMutation {
                            Self.restoreMutation(material: prevMat, slot: slot, state: staleState)
                            prevMutated = true
                        }
                        if slot == .shadeMultiply, resyncBaseShadeAfterShadeReleaseLocked(for: prevMat) {
                            prevMutated = true
                        }
                        if prevMutated {
                            mutatedModelIDs.insert(ObjectIdentifier(model))
                            if let owners = ownersByMatID[ObjectIdentifier(prevMat)] {
                                mutatedModelIDs.formUnion(owners)
                            }
                        }
                    } else {
                        // A newer pending (or already committed) op exists on this material.
                        // Prune any older pending generations <= maxSuperseded so they cannot commit later,
                        // and record the deferred stale target so if the newer pending op fails, it still restores.
                        if var tracker = materialTrackers[staleKey] {
                            tracker.pendingGenerations = tracker.pendingGenerations.filter { $0 > maxSuperseded }
                            materialTrackers[staleKey] = tracker
                        }
                        survivingBoxes.append(box)
                        survivingIDs.insert(box.id)
                        if (materialTrackers[staleKey]?.highestCommittedOrCleared ?? 0) <= maxSuperseded {
                            deferredStaleSuperseded[staleKey] = maxSuperseded
                        }
                    }
                } else {
                    survivingBoxes.append(box)
                    survivingIDs.insert(box.id)
                }
            }
        }

        if survivingBoxes.isEmpty {
            modelBindings.removeValue(forKey: batch.modelKey)
            cleanupModelTrackerIfIdleLocked(for: batch.modelKey)
        } else {
            modelBindings[batch.modelKey] = ModelBindingRecord(
                model: model,
                materials: survivingBoxes,
                lastCommittedActiveIDs: committedActiveIDs,
                deferredStaleSuperseded: deferredStaleSuperseded
            )
        }

        if let primaryOut = committedPrimary {
            _lastOutputTexture = primaryOut.color
            _lastFinishTexture = primaryOut.finish
        } else if let lastOut = committedLast {
            _lastOutputTexture = lastOut.color
            _lastFinishTexture = lastOut.finish
        }

        for modelID in mutatedModelIDs {
            editorByModelID[modelID]?.markMaterialsModified()
        }
    }

    private func publishModelBatch(
        _ batch: MultiMaterialEncodedBatch,
        slot: VRMTextureSlot,
        model: VRMModel,
        leases: LeaseBatch,
        releaseGPUWorkFirst: Bool
    ) {
        withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                return discoverModelBatchCommitOwnersLocked(batch, slot: slot, model: model)
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                return discoverModelBatchCommitOwnersLocked(batch, slot: slot, model: model)
            },
            bodyLocked: { entries in
                let editorByModelID = Dictionary(
                    uniqueKeysWithValues: entries.map { (ObjectIdentifier($0.model), $0.editor) }
                )
                if releaseGPUWorkFirst {
                    leases.releaseGPUWorkLocked()
                }
                commitModelBatchLocked(
                    batch,
                    slot: slot,
                    model: model,
                    editorByModelID: editorByModelID
                )
                // Release output-slot leases right AFTER binding so avoidTexture now protects published slots.
                leases.releaseOutputsLocked()
            }
        )
    }

    /// Encodes multi-material GPU compositing onto a caller-owned `commandBuffer` without committing
    /// or blocking, immediately binding each targeted material to its output texture(s).
    ///
    /// Regions with an explicit `"material"` field (e.g. `FaceMouth_00` for `.lips`) route to
    /// their named material; all other layers route to the resolved default face material.
    /// Any previously modified material on `(model, slot)` that now has zero matching layers is
    /// automatically restored to its pre-cosmetic state.
    ///
    /// - Important: Targeted materials are updated immediately before `commandBuffer` runs. The
    ///   caller owns committing `commandBuffer`; if `commandBuffer` is discarded without committing,
    ///   materials remain bound to uninitialized textures until ``clear(from:slot:)`` or a
    ///   subsequent `apply` is called, and leased ring/canvas slots remain pinned with subsequent
    ///   applies falling back to transient allocations. If encoding fails after GPU passes were
    ///   already recorded into `commandBuffer`, leases are released upon `commandBuffer` completion
    ///   rather than immediately.
    @discardableResult
    public func encodeApply(
        to model: VRMModel,
        slot: VRMTextureSlot = .baseColor,
        defaultMaterial: VRMMaterial? = nil,
        width: Int? = nil,
        height: Int? = nil,
        preserveAuthoredFinish: Bool = false,
        commandBuffer: MTLCommandBuffer
    ) throws -> [(material: VRMMaterial, color: MTLTexture, finish: MTLTexture?)] {
        enum EncodeModelResult {
            case resolved([(material: VRMMaterial, color: MTLTexture, finish: MTLTexture?)])
            case deferredEmpty(primaryMaterial: VRMMaterial?)
        }

        let step: EncodeModelResult = try withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                let tracked = collectModelClearCandidatesLocked(for: model, slot: slot, includeModelMaterials: false)
                var owners: [VRMModel] = [model]
                for mat in tracked {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot))
                }
                return owners
            },
            currentOwnersLocked: { _ in
                pruneDeadBindingsLocked()
                let tracked = collectModelClearCandidatesLocked(for: model, slot: slot, includeModelMaterials: false)
                let landmarks = resolveLandmarksLocked(for: model)
                let (_, groups) = resolveTargetMaterialGroupsLocked(
                    for: model,
                    landmarks: landmarks,
                    defaultMaterial: defaultMaterial
                )
                var owners: [VRMModel] = [model]
                for mat in tracked {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot))
                }
                for group in groups {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: group.material, slot: slot))
                }
                return owners
            },
            bodyLocked: { entries in
                let editorByModelID = Dictionary(
                    uniqueKeysWithValues: entries.map { (ObjectIdentifier($0.model), $0.editor) }
                )
                guard let primaryEditor = editorByModelID[ObjectIdentifier(model)] else {
                    return .resolved([])
                }

                let outcome = try stageAndEncodeModelBatchLocked(
                    for: model,
                    slot: slot,
                    editor: primaryEditor,
                    defaultMaterial: defaultMaterial,
                    width: width,
                    height: height,
                    preserveAuthoredFinish: preserveAuthoredFinish,
                    isCallerOwnedCommandBuffer: true,
                    commandBuffer: commandBuffer
                )

                switch outcome {
                case .empty:
                    return .resolved([])

                case .deferredEmpty(let primaryMaterial):
                    return .deferredEmpty(primaryMaterial: primaryMaterial)

                case .encoded(let batch, let leases):
                    registerReleaseAllCompletionHandler(on: commandBuffer, leases: leases)
                    commitModelBatchLocked(
                        batch,
                        slot: slot,
                        model: model,
                        editorByModelID: editorByModelID
                    )
                    return .resolved(batch.entries.map { (material: $0.material, color: $0.color, finish: $0.finish) })
                }
            }
        )

        switch step {
        case .resolved(let results):
            return results
        case .deferredEmpty(let primaryMaterial):
            executeDeferredModelEmpty(model: model, slot: slot, primaryMaterial: primaryMaterial)
            return []
        }
    }

    /// Asynchronously composites visible layers onto each targeted material in `model` in a single
    /// GPU command buffer submission without blocking the calling thread.
    ///
    /// - Note: If a newer batch or `clear(from: model)` supersedes this call while it is in flight on
    ///   the GPU, this call still returns the textures it composited without binding them onto `model`.
    @discardableResult
    public func applyAsync(
        to model: VRMModel,
        slot: VRMTextureSlot = .baseColor,
        defaultMaterial: VRMMaterial? = nil,
        width: Int? = nil,
        height: Int? = nil,
        preserveAuthoredFinish: Bool = false,
        commandQueue: MTLCommandQueue? = nil
    ) async throws -> [(material: VRMMaterial, color: MTLTexture, finish: MTLTexture?)] {
        // Allocate MTLCommandBuffer OUTSIDE all locks (queue.makeCommandBuffer can block at queue capacity).
        guard let queue = commandQueue ?? defaultCommandQueue,
              let commandBuffer = queue.makeCommandBuffer() else {
            throw VRMCosmeticError.commandEncodingFailed("Failed to create command buffer")
        }
        commandBuffer.label = "VRM Cosmetic Model Composite Async"

        enum AsyncModelOutcome: @unchecked Sendable {
            case empty
            case deferredEmpty(primaryMaterial: VRMMaterial?)
            case completed(MultiMaterialEncodedBatch, LeaseBatch, Int)
        }

        var stagedLeasesForError: LeaseBatch?
        var stagedMaterialsForCleanup: [VRMMaterial] = []
        var beforePublishHook: (@Sendable (Int) -> Void)?
        let completed: AsyncModelOutcome

        do {
            completed = try await withCheckedThrowingContinuation { continuation in
                var immediateOutcome: AsyncModelOutcome?
                var immediateError: Error?

                do {
                    try model.edit { editor in
                        stateLock.lock()
                        defer { stateLock.unlock() }

                        let outcome = try stageAndEncodeModelBatchLocked(
                            for: model,
                            slot: slot,
                            editor: editor,
                            defaultMaterial: defaultMaterial,
                            width: width,
                            height: height,
                            preserveAuthoredFinish: preserveAuthoredFinish,
                            isCallerOwnedCommandBuffer: false,
                            commandBuffer: commandBuffer
                        )

                        switch outcome {
                        case .empty:
                            immediateOutcome = .empty

                        case .deferredEmpty(let primaryMaterial):
                            immediateOutcome = .deferredEmpty(primaryMaterial: primaryMaterial)

                        case .encoded(let batch, let leases):
                            stagedLeasesForError = leases
                            stagedMaterialsForCleanup = batch.entries.map(\.material)
                            testingModelAsyncCounter &+= 1
                            let invocationIndex = testingModelAsyncCounter
                            let completionHook = testingOnModelAsyncComplete
                            beforePublishHook = testingBeforeModelAsyncPublish
                            commandBuffer.addCompletedHandler { [weak self] completedCB in
                                let cbError = completedCB.error
                                let finish: @Sendable (Error?) -> Void = { injectedError in
                                    let effectiveError: Error? = cbError ?? injectedError
                                    if let self {
                                        self.stateLock.lock()
                                        if effectiveError != nil {
                                            leases.releaseAllLocked()
                                            self.cancelPendingModelBatchLocked(batch, slot: slot, model: model)
                                        } else {
                                            // Release GPU-work leases now; keep output-slot leases pinned until Phase 3 publishes.
                                            leases.releaseGPUWorkLocked()
                                        }
                                        self.stateLock.unlock()
                                    }
                                    if let error = effectiveError {
                                        continuation.resume(throwing: VRMCosmeticError.commandEncodingFailed(error.localizedDescription))
                                    } else {
                                        continuation.resume(returning: .completed(batch, leases, invocationIndex))
                                    }
                                }
                                if let completionHook {
                                    // Offload test hooks from Metal's completion callback thread
                                    // (which is serial across queues on iOS Simulator).
                                    DispatchQueue.global(qos: .userInitiated).async {
                                        finish(completionHook(invocationIndex))
                                    }
                                } else {
                                    finish(nil)
                                }
                            }
                            // Commit BEFORE unlocking stateLock so FIFO submission matches ring acquisition.
                            commandBuffer.commit()
                        }
                    }
                } catch {
                    immediateError = error
                }

                // Resume early/error continuations strictly OUTSIDE model.lock and stateLock.
                if let immediateError {
                    continuation.resume(throwing: immediateError)
                } else if let immediateOutcome {
                    continuation.resume(returning: immediateOutcome)
                }
            }
        } catch {
            runFailureCleanup(
                materials: stagedMaterialsForCleanup,
                slot: slot,
                explicitModel: model,
                leases: stagedLeasesForError
            )
            throw error
        }

        switch completed {
        case .empty:
            return []

        case .deferredEmpty(let primaryMaterial):
            executeDeferredModelEmpty(model: model, slot: slot, primaryMaterial: primaryMaterial)
            return []

        case .completed(let batch, let leases, let invocationIndex):
            beforePublishHook?(invocationIndex)

            publishModelBatch(
                batch,
                slot: slot,
                model: model,
                leases: leases,
                releaseGPUWorkFirst: false
            )
            return batch.entries.map { (material: $0.material, color: $0.color, finish: $0.finish) }
        }
    }

    /// Synchronously composites visible layers onto each targeted material in `model`, routing
    /// regions with an explicit `VRMUVRect.material` (matched by exact glTF `material.name`, e.g.
    /// `"FaceMouth_00"` for `.lips`) to their respective materials and all other layers to the
    /// resolved default face material (matched via `VRMFaceLandmarks.faceMaterialNames` using
    /// exact-then-substring matching for legacy VRoid prefixes).
    ///
    /// Previously modified materials on `(model, slot)` that no longer have any matching layers
    /// are automatically restored to their original pre-cosmetic state.
    ///
    /// - Note: If a base or shade texture is updated via `VRMModelEditor.replaceTexture(...)`
    ///   while painted, re-call `apply(to: model)` to re-composite onto the updated texture.
    public func apply(
        to model: VRMModel,
        slot: VRMTextureSlot = .baseColor,
        defaultMaterial: VRMMaterial? = nil,
        width: Int? = nil,
        height: Int? = nil,
        preserveAuthoredFinish: Bool = false,
        commandQueue: MTLCommandQueue? = nil
    ) throws {
        // Allocate MTLCommandBuffer OUTSIDE all locks (queue.makeCommandBuffer can block at queue capacity).
        guard let queue = commandQueue ?? defaultCommandQueue,
              let commandBuffer = queue.makeCommandBuffer() else {
            throw VRMCosmeticError.commandEncodingFailed("Failed to create command buffer")
        }
        commandBuffer.label = "VRM Cosmetic Model Composite Sync"

        var stagedBatch: MultiMaterialEncodedBatch?
        var stagedLeases: LeaseBatch?
        var deferredEmptyPrimary: (isDeferred: Bool, primary: VRMMaterial?) = (false, nil)

        try model.edit { editor in
            stateLock.lock()
            defer { stateLock.unlock() }

            let outcome = try stageAndEncodeModelBatchLocked(
                for: model,
                slot: slot,
                editor: editor,
                defaultMaterial: defaultMaterial,
                width: width,
                height: height,
                preserveAuthoredFinish: preserveAuthoredFinish,
                isCallerOwnedCommandBuffer: false,
                commandBuffer: commandBuffer
            )

            switch outcome {
            case .empty:
                return

            case .deferredEmpty(let primaryMaterial):
                deferredEmptyPrimary = (true, primaryMaterial)
                return

            case .encoded(let batch, let leases):
                commandBuffer.commit()
                stagedBatch = batch
                stagedLeases = leases
            }
        }

        if deferredEmptyPrimary.isDeferred {
            executeDeferredModelEmpty(model: model, slot: slot, primaryMaterial: deferredEmptyPrimary.primary)
            return
        }

        guard let batch = stagedBatch, let leases = stagedLeases else {
            return
        }

        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error {
            runFailureCleanup(
                materials: batch.entries.map(\.material),
                slot: slot,
                explicitModel: model,
                leases: leases,
                cancelLocked: {
                    cancelPendingModelBatchLocked(batch, slot: slot, model: model)
                }
            )
            throw VRMCosmeticError.commandEncodingFailed(error.localizedDescription)
        }

        publishModelBatch(
            batch,
            slot: slot,
            model: model,
            leases: leases,
            releaseGPUWorkFirst: true
        )
    }

    /// Restores every material previously modified by this stack on `model` for `slot`
    /// back to its original pre-cosmetic texture, linked shade texture, and finish state.
    public func clear(
        from model: VRMModel,
        slot: VRMTextureSlot = .baseColor
    ) {
        withStableOwnerEdits(
            initialOwnersLocked: {
                pruneDeadBindingsLocked()
                // Do not read model.materials before holding model.lock; inspect modelBindings
                // first, then re-discover including model.materials inside currentOwnersLocked.
                let tracked = collectModelClearCandidatesLocked(
                    for: model,
                    slot: slot,
                    includeModelMaterials: false
                )
                var owners: [VRMModel] = [model]
                for mat in tracked {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot))
                }
                return owners
            },
            currentOwnersLocked: { _ in
                // Safe to read model.materials here because `model` is always in snapshotOwners and locked.
                pruneDeadBindingsLocked()
                let candidates = collectModelClearCandidatesLocked(
                    for: model,
                    slot: slot,
                    includeModelMaterials: true
                )
                var owners: [VRMModel] = [model]
                for mat in candidates {
                    owners.append(contentsOf: owningModelsForClearOrZeroMatchLocked(for: mat, slot: slot))
                }
                return owners
            },
            bodyLocked: { entries in
                let editorByModelID = Dictionary(
                    uniqueKeysWithValues: entries.map { (ObjectIdentifier($0.model), $0.editor) }
                )
                let modelKey = ModelBindingKey(modelID: ObjectIdentifier(model), slot: slot)
                let clearGen = allocateGenerationLocked()
                modelTrackers[modelKey, default: GenerationTracker()].invalidateAllPending(using: clearGen)

                let candidates = collectModelClearCandidatesLocked(
                    for: model,
                    slot: slot,
                    includeModelMaterials: true
                )
                var ownersByMatID: [ObjectIdentifier: [ObjectIdentifier]] = [:]
                for mat in candidates {
                    let matOwners = allOwnersLocked(for: mat, slot: slot, including: model)
                    ownersByMatID[ObjectIdentifier(mat)] = matOwners.map { ObjectIdentifier($0) }
                }

                modelBindings.removeValue(forKey: modelKey)
                cleanupModelTrackerIfIdleLocked(for: modelKey)

                var mutatedModelIDs = Set<ObjectIdentifier>()
                for mat in candidates {
                    let matID = ObjectIdentifier(mat)
                    if let ownerIDs = ownersByMatID[matID] {
                        for entry in entries where entry.model !== model && ownerIDs.contains(ObjectIdentifier(entry.model)) {
                            unregisterModelBindingLocked(material: mat, slot: slot, model: entry.model)
                        }
                    }
                    if restoreSingleBindingLocked(material: mat, slot: slot, model: nil) {
                        if let ownerIDs = ownersByMatID[matID] {
                            mutatedModelIDs.formUnion(ownerIDs)
                        }
                    }
                }

                for modelID in mutatedModelIDs {
                    editorByModelID[modelID]?.markMaterialsModified()
                }
            }
        )
    }

    // MARK: - Internal Helpers (Caller Holds stateLock)

    private func makeLayerParams(
        for layer: VRMTextureLayer,
        landmarks: VRMFaceLandmarks
    ) -> CosmeticLayerParamsCPU {
        let rect: VRMUVRect
        if let region = layer.landmarkRegion {
            rect = landmarks.rect(for: region) ?? .full
        } else {
            rect = .full
        }
        let negRot = -layer.uvRotation
        return CosmeticLayerParamsCPU(
            tint: layer.tint,
            rectMin: rect.origin,
            rectSize: rect.size,
            uvOffset: layer.uvOffset,
            uvScale: layer.uvScale,
            cosNegRot: cos(negRot),
            opacity: max(0, min(1, layer.opacity)),
            blendMode: layer.blendMode.rawValue,
            decodeLayerSRGB: 0,
            finishMetallic: layer.finish?.metallic ?? 0,
            finishRoughness: layer.finish?.roughness ?? 1,
            hasFinish: layer.finish != nil ? 1 : 0,
            sinNegRot: sin(negRot),
            flipV: rect.effectiveUp == .posV ? 1 : 0
        )
    }

    private func makeWorkingCanvases(width: Int, height: Int) throws -> (a: MTLTexture, b: MTLTexture) {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .private

        guard let a = device.makeTexture(descriptor: desc),
              let b = device.makeTexture(descriptor: desc) else {
            throw VRMCosmeticError.textureAllocationFailed(width: width, height: height, pixelFormat: .rgba16Float)
        }
        a.label = "Cosmetic Canvas A (\(width)x\(height))"
        b.label = "Cosmetic Canvas B (\(width)x\(height))"
        return (a, b)
    }

    private func acquireWorkingCanvasesLocked(
        queueID: ObjectIdentifier,
        width: Int,
        height: Int,
        commandBufferCanvases: inout [CanvasSizeKey: (a: MTLTexture, b: MTLTexture)],
        leases: LeaseBatch
    ) throws -> (a: MTLTexture, b: MTLTexture) {
        let sizeKey = CanvasSizeKey(width: width, height: height)
        if let reusedInCB = commandBufferCanvases[sizeKey] {
            return reusedInCB
        }

        let poolKey = CanvasPoolKey(queueID: queueID, width: width, height: height)
        if let pairs = workingCanvasPool[poolKey] {
            if let freePair = pairs.first(where: { $0.inFlight == 0 }) {
                freePair.inFlight += 1
                leases.canvasPairs.append(freePair)
                let result = (freePair.a, freePair.b)
                commandBufferCanvases[sizeKey] = result
                return result
            }
            if pairs.count < 2 {
                let created = try makeWorkingCanvases(width: width, height: height)
                let pair = WorkingCanvasPair(a: created.a, b: created.b)
                pair.inFlight = 1
                workingCanvasPool[poolKey, default: []].append(pair)
                leases.canvasPairs.append(pair)
                commandBufferCanvases[sizeKey] = created
                return created
            }
            let transient = try makeWorkingCanvases(width: width, height: height)
            commandBufferCanvases[sizeKey] = transient
            return transient
        }

        if workingCanvasPool.count >= Self.maxWorkingCanvasPoolBuckets {
            if let idleKey = workingCanvasPool.first(where: { $0.value.allSatisfy { $0.inFlight == 0 } })?.key {
                workingCanvasPool.removeValue(forKey: idleKey)
            } else {
                let transient = try makeWorkingCanvases(width: width, height: height)
                commandBufferCanvases[sizeKey] = transient
                return transient
            }
        }

        let created = try makeWorkingCanvases(width: width, height: height)
        let pair = WorkingCanvasPair(a: created.a, b: created.b)
        pair.inFlight = 1
        workingCanvasPool[poolKey] = [pair]
        leases.canvasPairs.append(pair)
        commandBufferCanvases[sizeKey] = created
        return created
    }

    private func makeColorOutputTexture(width: Int, height: Int, sRGB: Bool, label: String) throws -> MTLTexture {
        let pixelFormat: MTLPixelFormat = sRGB ? .rgba8Unorm_srgb : .rgba8Unorm
        let mipCount = max(1, Int(floor(log2(Double(max(width, height))))) + 1)
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: mipCount > 1
        )
        desc.mipmapLevelCount = mipCount
        desc.usage = [.shaderRead, .shaderWrite, .pixelFormatView]
        desc.storageMode = .shared

        guard let tex = device.makeTexture(descriptor: desc) else {
            throw VRMCosmeticError.textureAllocationFailed(width: width, height: height, pixelFormat: pixelFormat)
        }
        tex.label = label
        return tex
    }

    private func makeFinishOutputTexture(width: Int, height: Int, label: String) throws -> MTLTexture {
        let mipCount = max(1, Int(floor(log2(Double(max(width, height))))) + 1)
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: width,
            height: height,
            mipmapped: mipCount > 1
        )
        desc.mipmapLevelCount = mipCount
        desc.usage = [.shaderRead, .shaderWrite]
        desc.storageMode = .shared

        guard let tex = device.makeTexture(descriptor: desc) else {
            throw VRMCosmeticError.textureAllocationFailed(width: width, height: height, pixelFormat: .rgba8Unorm)
        }
        tex.label = label
        return tex
    }

    private func acquireOutputTextureLocked(
        width: Int,
        height: Int,
        sRGB: Bool,
        bindingKey: MaterialBindingKey?,
        excludedRootTextureIDs: Set<ObjectIdentifier>,
        leases: LeaseBatch
    ) throws -> MTLTexture {
        if let key = bindingKey, var state = bindings[key] {
            let currentlyBoundRootID = state.cosmeticSlotWrapper?.mtlTexture.map(Self.rootTextureID)
            let tex = try acquireColorTextureLocked(
                from: &state.colorRing,
                width: width,
                height: height,
                sRGB: sRGB,
                avoidRootTextureID: currentlyBoundRootID,
                excludedRootTextureIDs: excludedRootTextureIDs,
                leases: leases
            )
            bindings[key] = state
            return tex
        }
        return try acquireColorTextureLocked(
            from: &standaloneColorRing,
            width: width,
            height: height,
            sRGB: sRGB,
            avoidRootTextureID: nil,
            excludedRootTextureIDs: excludedRootTextureIDs,
            leases: leases
        )
    }

    private func acquireColorTextureLocked(
        from ring: inout TextureRing,
        width: Int,
        height: Int,
        sRGB: Bool,
        avoidRootTextureID: ObjectIdentifier?,
        excludedRootTextureIDs: Set<ObjectIdentifier>,
        leases: LeaseBatch
    ) throws -> MTLTexture {
        if ring.width != width || ring.height != height || ring.sRGB != sRGB || ring.slots.count != TextureRing.slotCount {
            var slots: [RingSlot] = []
            slots.reserveCapacity(TextureRing.slotCount)
            for i in 0..<TextureRing.slotCount {
                let tex = try makeColorOutputTexture(
                    width: width,
                    height: height,
                    sRGB: sRGB,
                    label: "Cosmetic Output \(i) (\(width)x\(height))"
                )
                slots.append(RingSlot(texture: tex))
            }
            ring = TextureRing(slots: slots, nextIndex: 0, width: width, height: height, sRGB: sRGB)
        }

        for offset in 0..<TextureRing.slotCount {
            let idx = (ring.nextIndex + offset) % TextureRing.slotCount
            let slot = ring.slots[idx]
            let slotRootID = Self.rootTextureID(slot.texture)
            if slot.inFlight == 0
                && !excludedRootTextureIDs.contains(slotRootID)
                && (avoidRootTextureID == nil || slotRootID != avoidRootTextureID) {
                slot.inFlight += 1
                ring.nextIndex = (idx + 1) % TextureRing.slotCount
                leases.outputRingSlots.append(slot)
                return slot.texture
            }
        }

        return try makeColorOutputTexture(
            width: width,
            height: height,
            sRGB: sRGB,
            label: "Cosmetic Output Transient (\(width)x\(height))"
        )
    }

    private func acquireFinishTextureLocked(
        width: Int,
        height: Int,
        bindingKey: MaterialBindingKey?,
        excludedRootTextureIDs: Set<ObjectIdentifier>,
        leases: LeaseBatch
    ) throws -> MTLTexture {
        if let key = bindingKey, var state = bindings[key] {
            let currentlyBoundRootID = state.cosmeticFinishWrapper?.mtlTexture.map(Self.rootTextureID)
            let tex = try acquireFinishTextureLocked(
                from: &state.finishRing,
                width: width,
                height: height,
                avoidRootTextureID: currentlyBoundRootID,
                excludedRootTextureIDs: excludedRootTextureIDs,
                leases: leases
            )
            bindings[key] = state
            return tex
        }
        return try acquireFinishTextureLocked(
            from: &standaloneFinishRing,
            width: width,
            height: height,
            avoidRootTextureID: nil,
            excludedRootTextureIDs: excludedRootTextureIDs,
            leases: leases
        )
    }

    private func acquireFinishTextureLocked(
        from ring: inout TextureRing,
        width: Int,
        height: Int,
        avoidRootTextureID: ObjectIdentifier?,
        excludedRootTextureIDs: Set<ObjectIdentifier>,
        leases: LeaseBatch
    ) throws -> MTLTexture {
        if ring.width != width || ring.height != height || ring.slots.count != TextureRing.slotCount {
            var slots: [RingSlot] = []
            slots.reserveCapacity(TextureRing.slotCount)
            for i in 0..<TextureRing.slotCount {
                let tex = try makeFinishOutputTexture(
                    width: width,
                    height: height,
                    label: "Cosmetic Finish Map \(i) (\(width)x\(height))"
                )
                slots.append(RingSlot(texture: tex))
            }
            ring = TextureRing(slots: slots, nextIndex: 0, width: width, height: height, sRGB: false)
        }

        for offset in 0..<TextureRing.slotCount {
            let idx = (ring.nextIndex + offset) % TextureRing.slotCount
            let slot = ring.slots[idx]
            let slotRootID = Self.rootTextureID(slot.texture)
            if slot.inFlight == 0
                && !excludedRootTextureIDs.contains(slotRootID)
                && (avoidRootTextureID == nil || slotRootID != avoidRootTextureID) {
                slot.inFlight += 1
                ring.nextIndex = (idx + 1) % TextureRing.slotCount
                leases.outputRingSlots.append(slot)
                return slot.texture
            }
        }

        return try makeFinishOutputTexture(
            width: width,
            height: height,
            label: "Cosmetic Finish Map Transient (\(width)x\(height))"
        )
    }

    private func getOrCreateDummyTextureLocked() throws -> MTLTexture {
        if let existing = dummy1x1Texture { return existing }
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let tex = device.makeTexture(descriptor: desc) else {
            throw VRMCosmeticError.textureAllocationFailed(width: 1, height: 1, pixelFormat: .rgba8Unorm)
        }
        var px: [UInt8] = [0, 0, 0, 0]
        tex.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &px, bytesPerRow: 4)
        tex.label = "Cosmetic Dummy 1x1"
        dummy1x1Texture = tex
        return tex
    }

    private func dispatch2D(
        encoder: MTLComputeCommandEncoder,
        pipeline: MTLComputePipelineState,
        width: Int,
        height: Int
    ) {
        let tgW = max(1, min(16, pipeline.threadExecutionWidth))
        let tgH = max(1, min(16, pipeline.maxTotalThreadsPerThreadgroup / tgW))
        let threadsPerGroup = MTLSize(width: tgW, height: tgH, depth: 1)
        let threadgroups = MTLSize(
            width: (width + tgW - 1) / tgW,
            height: (height + tgH - 1) / tgH,
            depth: 1
        )
        encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerGroup)
    }
}
