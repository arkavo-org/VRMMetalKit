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
@preconcurrency import Metal
import MetalKit
import simd

extension VRMRenderer {
    /// Build a ``VRMPipelineCache`` key that captures every property of the
    /// pipeline descriptor that affects compilation.
    ///
    /// The static `name` pins the shader-function pair, blend state,
    /// alpha-to-coverage flag, and vertex layout (which are constant per
    /// call site). `config.colorPixelFormat` and `config.sampleCount` vary
    /// per renderer, so they must be part of the cache key — otherwise a
    /// second renderer asking for the "same" pipeline at a different format
    /// or sample count receives the first renderer's pipeline back and the
    /// GPU silently writes the wrong attachment layout. That latent collision
    /// is what surfaced as the framebuffer-format mismatch behind
    /// vrm-conformance #213 (linear bytes where sRGB-encoded bytes were
    /// expected, because the cache returned a `.bgra8Unorm` pipeline for a
    /// `.rgba8Unorm_srgb` render target).
    static func pipelineKey(_ name: String, config: RendererConfig) -> String {
        // enableMaterialization, surface extensions, and advanced hair change the
        // compiled fragment (function constants 14, 15, 18, 19) — include them in
        // the shared cache key so variants never collide across renderers.
        let hairFlag = (config.advancedHairShadersEnabled ? 1 : 0) | (config.resolvedHairProfile.enableHairShadow ? 2 : 0)
        return "\(name)|fmt=\(config.colorPixelFormat.rawValue)|samples=\(config.sampleCount)|mat=\(config.enableMaterialization ? 1 : 0)|ext=\(config.surfaceExtensionsEnabled ? 1 : 0)|hair=\(hairFlag)"
    }

    func pipelineKey(_ name: String) -> String {
        Self.pipelineKey(name, config: config)
    }

    static func fallbackConstantKey(for config: RendererConfig) -> MToonFunctionConstantKey {
        var key = MToonFunctionConstantKey.fallback
        key.enableMaterialization = config.enableMaterialization
        key.enableSurfaceExtensions = config.surfaceExtensionsEnabled
        key.enableAdvancedHair = config.advancedHairShadersEnabled
        key.enableHairShadowReceive = config.resolvedHairProfile.enableHairShadow
        return key
    }

    /// Enables the process-wide pipeline binary archive when
    /// ``RendererConfig/enablePipelineArchive`` is set, so the pipeline builds
    /// that follow are served from / recorded into an on-disk archive. Resolves
    /// the archive directory (config override or the caches dir) and the
    /// shader-hash invalidation key. Returns whether persistence was enabled;
    /// any failure degrades silently to plain in-memory caching.
    static func enablePipelineArchiveIfRequested(device: MTLDevice, config: RendererConfig) -> Bool {
        guard config.enablePipelineArchive else { return false }
        guard VRMPipelineCache.isPersistentArchiveSupported else {
            vrmLog("[VRMRenderer] Pipeline archive requested but archive serialisation aborts on the simulator; skipping persistence.")
            return false
        }
        guard let shaderHash = VRMShaderLibraryLoader.bundledLibraryHash() else {
            vrmLog("[VRMRenderer] Pipeline archive requested but the bundled shader hash is unavailable; skipping persistence.")
            return false
        }
        let directory: URL
        if let dir = config.pipelineArchiveDirectory {
            directory = dir
        } else if let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first {
            directory = caches.appendingPathComponent("VRMMetalKitPipelineArchive", isDirectory: true)
        } else {
            vrmLog("[VRMRenderer] Pipeline archive requested but no caches directory is available; skipping persistence.")
            return false
        }
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try VRMPipelineCache.shared.enablePersistentArchive(
                device: device, directory: directory, shaderHash: shaderHash)
            return true
        } catch {
            vrmLog("[VRMRenderer] Failed to enable pipeline archive: \(error); falling back to in-memory cache.")
            return false
        }
    }

    func validateMaterialUniformAlignment() {
        // Calculate Swift struct size and stride
        let swiftSize = MemoryLayout<MToonMaterialUniforms>.size
        let swiftStride = MemoryLayout<MToonMaterialUniforms>.stride

        // Expected Metal struct size — sourced from the canonical constant in StrictMode.
        let expectedMetalSize = MetalSizeConstants.mtoonMaterialSize

        if strict != .off {
            vrmLog("[VRMRenderer] MToonMaterialUniforms alignment check:")
            vrmLog("  - Swift size: \(swiftSize) bytes")
            vrmLog("  - Swift stride: \(swiftStride) bytes")
            vrmLog("  - Expected Metal size: \(expectedMetalSize) bytes")
        }

        // In strict mode, fail if sizes don't match
        if strict != .off {
            if swiftStride != expectedMetalSize {
                let message = "MToonMaterialUniforms stride mismatch! Swift: \(swiftStride), Expected: \(expectedMetalSize)"
                if strict == .fail {
                    do {
                        try strictValidator?.handle(.uniformLayoutMismatch(swift: swiftStride, metal: expectedMetalSize, type: "MToonMaterialUniforms"))
                    } catch {
                        vrmLog("⚠️ [StrictMode] Error handling validation: \(error)")
                    }
                } else {
                    vrmLog("⚠️ [StrictMode] \(message)")
                }
            }
        }
    }

    /// The dynamic-fallback function-constant key, with renderer-config
    /// options (materialization, surface extensions) folded in so fallback pipelines
    /// specialize consistently with the per-material path.
    func fallbackConstantKey() -> MToonFunctionConstantKey {
        Self.fallbackConstantKey(for: config)
    }

    // MARK: - Asynchronous Pipeline Warm-Up & Construction (#512)

    /// Creates a ``VRMRenderer`` asynchronously off the caller's actor so
    /// Metal shader library loading and pipeline compilation never block
    /// `@MainActor` during app launch.
    ///
    /// Pre-compiles the pipelines required by `config` concurrently into
    /// ``VRMPipelineCache/shared`` using Metal's async pipeline-state APIs
    /// (and honors ``RendererConfig/enablePipelineArchive``), then constructs
    /// the renderer with instant cache hits.
    ///
    /// - Parameters:
    ///   - device: The `MTLDevice` to render on.
    ///   - config: Immutable renderer configuration.
    /// - Returns: A fully initialized ``VRMRenderer`` ready to load and draw a model.
    @concurrent
    public static func createAsync(
        device: MTLDevice,
        config: RendererConfig = RendererConfig(strict: .off)
    ) async -> VRMRenderer {
        await warmUpPipelines(device: device, config: config)
        return VRMRenderer(device: device, config: config, managePipelineArchive: false)
    }

    /// Pre-compiles the Metal render and compute pipelines required for
    /// `config` asynchronously into ``VRMPipelineCache/shared`` off the
    /// caller's actor.
    ///
    /// Call during startup (for example from a SwiftUI `.task`) so a later
    /// synchronous ``init(device:config:)`` hits the warm cache without
    /// triggering main-thread launch hangs. Optional pipelines disabled in
    /// `config` (depth prepass, alpha-to-coverage without MSAA, wireframe,
    /// contact-shadow sprites, compute pre-skinning) are skipped.
    ///
    /// - Parameters:
    ///   - device: The `MTLDevice` to compile pipelines against.
    ///   - config: Renderer configuration whose required pipelines should be warmed.
    @concurrent
    public static func warmUpPipelines(
        device: MTLDevice,
        config: RendererConfig = RendererConfig(strict: .off)
    ) async {
        let pipelineArchiveEnabled = enablePipelineArchiveIfRequested(device: device, config: config)
        defer {
            if pipelineArchiveEnabled {
                _ = try? VRMPipelineCache.shared.flushPersistentArchive()
                VRMPipelineCache.shared.disablePersistentArchive()
            }
        }

        guard let library = try? VRMPipelineCache.shared.getLibrary(device: device) else {
            return
        }

        let renderSpecs = makeWarmupRenderSpecs(library: library, config: config)
        let computeFunctions = warmupComputeFunctionNames

        await withTaskGroup(of: Void.self) { group in
            for spec in renderSpecs {
                group.addTask {
                    _ = try? await VRMPipelineCache.shared.getPipelineStateAsync(
                        device: device,
                        descriptor: spec.descriptor,
                        key: spec.key
                    )
                }
            }
            for fnName in computeFunctions {
                group.addTask {
                    _ = try? await VRMPipelineCache.shared.getComputePipelineStateAsync(
                        device: device,
                        functionName: fnName
                    )
                }
            }
        }
    }

    private struct WarmupRenderSpec: @unchecked Sendable {
        let key: String
        let descriptor: MTLRenderPipelineDescriptor
    }

    private static let warmupComputeFunctionNames = [
        "morph_accumulate_positions",
        "morph_accumulate_positions_block_sparse",
        "springBoneReferenceStep",
        "springBoneReferenceRingChords",
        "skinned_deform_stream",
    ]

    private static func makeWarmupRenderSpecs(
        library: MTLLibrary,
        config: RendererConfig
    ) -> [WarmupRenderSpec] {
        var specs: [WarmupRenderSpec] = []
        let constants = fallbackConstantKey(for: config).makeFunctionConstantValues()

        if let fragmentFunc = try? library.makeFunction(name: "mtoon_fragment_v2", constantValues: constants) {
            for isSkinned in [false, true] {
                let vertexName = isSkinned ? "skinned_mtoon_vertex" : "mtoon_vertex"
                guard let vertexFunc = library.makeFunction(name: vertexName) else { continue }
                let vd = MTLVertexDescriptor()
                VRMVertexStreams.applyMainPass(to: vd, skinned: isSkinned)

                let base = MTLRenderPipelineDescriptor()
                base.vertexFunction = vertexFunc
                base.fragmentFunction = fragmentFunc
                base.vertexDescriptor = vd
                base.depthAttachmentPixelFormat = .depth32Float
                base.rasterSampleCount = config.sampleCount

                let prefix = isSkinned ? "mtoon_skinned" : "mtoon"

                let opaque = base.copy() as! MTLRenderPipelineDescriptor
                opaque.label = "\(prefix)_opaque"
                opaque.colorAttachments[0].pixelFormat = config.colorPixelFormat
                opaque.colorAttachments[0].isBlendingEnabled = false
                specs.append(WarmupRenderSpec(key: pipelineKey("\(prefix)_opaque", config: config), descriptor: opaque))

                let blend = base.copy() as! MTLRenderPipelineDescriptor
                blend.label = "\(prefix)_blend"
                blend.colorAttachments[0].pixelFormat = config.colorPixelFormat
                blend.colorAttachments[0].isBlendingEnabled = true
                blend.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
                blend.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
                blend.colorAttachments[0].rgbBlendOperation = .add
                blend.colorAttachments[0].sourceAlphaBlendFactor = .one
                blend.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
                blend.colorAttachments[0].alphaBlendOperation = .add
                specs.append(WarmupRenderSpec(key: pipelineKey("\(prefix)_blend", config: config), descriptor: blend))

                if config.sampleCount > 1 && config.effectiveAlphaToCoverageForMASK {
                    let a2c = base.copy() as! MTLRenderPipelineDescriptor
                    a2c.label = "\(prefix)_mask_a2c"
                    a2c.isAlphaToCoverageEnabled = true
                    a2c.colorAttachments[0].pixelFormat = config.colorPixelFormat
                    a2c.colorAttachments[0].isBlendingEnabled = false
                    specs.append(WarmupRenderSpec(key: pipelineKey("\(prefix)_mask_a2c", config: config), descriptor: a2c))
                }
            }
        }

        if let outlineFragmentFunc = try? library.makeFunction(name: "mtoon_outline_fragment", constantValues: constants) {
            for isSkinned in [false, true] {
                let vertexName = isSkinned ? "skinned_mtoon_outline_vertex" : "mtoon_outline_vertex"
                guard let vertexFunc = try? library.makeFunction(name: vertexName, constantValues: constants) else { continue }
                let vd = MTLVertexDescriptor()
                VRMVertexStreams.applyMainPass(to: vd, skinned: isSkinned)

                let name = isSkinned ? "mtoon_skinned_outline" : "mtoon_outline"
                let desc = MTLRenderPipelineDescriptor()
                desc.label = name
                desc.vertexFunction = vertexFunc
                desc.fragmentFunction = outlineFragmentFunc
                desc.vertexDescriptor = vd
                desc.depthAttachmentPixelFormat = .depth32Float
                desc.rasterSampleCount = config.sampleCount
                desc.colorAttachments[0].pixelFormat = config.colorPixelFormat
                desc.colorAttachments[0].isBlendingEnabled = false
                specs.append(WarmupRenderSpec(key: pipelineKey(name, config: config), descriptor: desc))
            }
        }

        if config.enableDepthPrepass {
            for isSkinned in [false, true] {
                let vertexName = isSkinned ? "skinned_mtoon_depth_vertex" : "mtoon_depth_vertex"
                guard let vertexFunc = library.makeFunction(name: vertexName) else { continue }
                let vd = MTLVertexDescriptor()
                VRMVertexStreams.applyDepth(to: vd, skinned: isSkinned)

                let name = isSkinned ? "mtoon_skinned_depth_prepass" : "mtoon_depth_prepass"
                let desc = MTLRenderPipelineDescriptor()
                desc.label = name
                desc.vertexFunction = vertexFunc
                desc.fragmentFunction = nil
                desc.vertexDescriptor = vd
                desc.colorAttachments[0].pixelFormat = config.colorPixelFormat
                desc.colorAttachments[0].writeMask = []
                desc.depthAttachmentPixelFormat = .depth32Float
                desc.rasterSampleCount = config.sampleCount
                specs.append(WarmupRenderSpec(key: pipelineKey(name, config: config), descriptor: desc))
            }
        }

        if config.enableContactShadows,
           let spriteVertex = library.makeFunction(name: "sprite_vertex"),
           let spriteFragment = library.makeFunction(name: "sprite_fragment") {
            let desc = makeSpritePipelineDescriptor(
                vertexFunction: spriteVertex,
                fragmentFunction: spriteFragment,
                config: config
            )
            specs.append(WarmupRenderSpec(key: pipelineKey("sprite", config: config), descriptor: desc))
        }

        if config.vertexStageDeformation {
            for name in VRMPipelineCache.vertexStageFunctionNames {
                guard let desc = VRMPipelineCache.makeVertexStageDescriptor(library: library, functionName: name) else { continue }
                specs.append(WarmupRenderSpec(key: name, descriptor: desc))
            }
        }

        return specs
    }

    private static func makeSpritePipelineDescriptor(
        vertexFunction: MTLFunction,
        fragmentFunction: MTLFunction,
        config: RendererConfig
    ) -> MTLRenderPipelineDescriptor {
        let vertexDescriptor = MTLVertexDescriptor()
        vertexDescriptor.attributes[0].format = .float2
        vertexDescriptor.attributes[0].offset = 0
        vertexDescriptor.attributes[0].bufferIndex = 0
        vertexDescriptor.attributes[1].format = .float2
        vertexDescriptor.attributes[1].offset = MemoryLayout<Float>.stride * 2
        vertexDescriptor.attributes[1].bufferIndex = 0
        vertexDescriptor.layouts[0].stride = MemoryLayout<Float>.stride * 4
        vertexDescriptor.layouts[0].stepRate = 1
        vertexDescriptor.layouts[0].stepFunction = .perVertex

        let pipelineDescriptor = MTLRenderPipelineDescriptor()
        pipelineDescriptor.label = "Sprite Pipeline"
        pipelineDescriptor.vertexFunction = vertexFunction
        pipelineDescriptor.fragmentFunction = fragmentFunction
        pipelineDescriptor.vertexDescriptor = vertexDescriptor
        pipelineDescriptor.rasterSampleCount = config.sampleCount
        pipelineDescriptor.colorAttachments[0].pixelFormat = config.colorPixelFormat
        pipelineDescriptor.colorAttachments[0].isBlendingEnabled = true
        pipelineDescriptor.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        pipelineDescriptor.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        pipelineDescriptor.colorAttachments[0].rgbBlendOperation = .add
        pipelineDescriptor.colorAttachments[0].sourceAlphaBlendFactor = .one
        pipelineDescriptor.colorAttachments[0].destinationAlphaBlendFactor = .oneMinusSourceAlpha
        pipelineDescriptor.colorAttachments[0].alphaBlendOperation = .add
        pipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
        return pipelineDescriptor
    }

    // MARK: - Lazy Optional Pipeline Builders

    func ensureWireframePipelineState() -> MTLRenderPipelineState? {
        if let cached = cachedWireframePipelineState {
            return cached
        }
        do {
            let library = try VRMPipelineCache.shared.getLibrary(device: device)
            guard let vertexFunc = library.makeFunction(name: "mtoon_vertex"),
                  let fragmentFunc = try? library.makeFunction(
                      name: "mtoon_fragment_v2",
                      constantValues: fallbackConstantKey().makeFunctionConstantValues()
                  ) else {
                return nil
            }
            let vertexDescriptor = MTLVertexDescriptor()
            VRMVertexStreams.applyMainPass(to: vertexDescriptor, skinned: false)
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = "mtoon_wireframe"
            descriptor.vertexFunction = vertexFunc
            descriptor.fragmentFunction = fragmentFunc
            descriptor.vertexDescriptor = vertexDescriptor
            descriptor.depthAttachmentPixelFormat = .depth32Float
            descriptor.rasterSampleCount = config.sampleCount
            descriptor.colorAttachments[0].pixelFormat = config.colorPixelFormat
            descriptor.colorAttachments[0].isBlendingEnabled = false

            let state = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: descriptor,
                key: pipelineKey("mtoon_wireframe")
            )
            cachedWireframePipelineState = state
            return state
        } catch {
            vrmLog("[VRMRenderer] Lazy wireframe pipeline setup failed: \(error.localizedDescription)")
            return nil
        }
    }

    func ensureMaskAlphaToCoveragePipelineState(skinned: Bool) -> MTLRenderPipelineState? {
        if skinned, let cached = cachedSkinnedMaskAlphaToCoveragePipelineState {
            return cached
        }
        if !skinned, let cached = cachedMaskAlphaToCoveragePipelineState {
            return cached
        }
        do {
            let library = try VRMPipelineCache.shared.getLibrary(device: device)
            let vertexName = skinned ? "skinned_mtoon_vertex" : "mtoon_vertex"
            guard let vertexFunc = library.makeFunction(name: vertexName),
                  let fragmentFunc = try? library.makeFunction(
                      name: "mtoon_fragment_v2",
                      constantValues: fallbackConstantKey().makeFunctionConstantValues()
                  ) else {
                return nil
            }
            let vertexDescriptor = MTLVertexDescriptor()
            VRMVertexStreams.applyMainPass(to: vertexDescriptor, skinned: skinned)
            let name = skinned ? "mtoon_skinned_mask_a2c" : "mtoon_mask_a2c"
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = name
            descriptor.vertexFunction = vertexFunc
            descriptor.fragmentFunction = fragmentFunc
            descriptor.vertexDescriptor = vertexDescriptor
            descriptor.depthAttachmentPixelFormat = .depth32Float
            descriptor.rasterSampleCount = config.sampleCount
            descriptor.isAlphaToCoverageEnabled = true
            descriptor.colorAttachments[0].pixelFormat = config.colorPixelFormat
            descriptor.colorAttachments[0].isBlendingEnabled = false

            let state = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: descriptor,
                key: pipelineKey(name)
            )
            if skinned {
                cachedSkinnedMaskAlphaToCoveragePipelineState = state
            } else {
                cachedMaskAlphaToCoveragePipelineState = state
            }
            return state
        } catch {
            vrmLog("[VRMRenderer] Lazy MASK A2C pipeline setup failed: \(error.localizedDescription)")
            return nil
        }
    }

    func setupTripleBuffering() {
        // Create triple-buffered uniform buffers sized for stereo / multi-view
        // compositor frames (256-byte aligned slice per view).
        let bufferLength = Self.uniformViewSliceStride * Self.defaultUniformViewCapacity
        let materialBufferLength = Self.materialUniformSlotStride * Self.defaultMaterialSlotCapacity
        for _ in 0..<Self.maxBufferedFrames {
            if let buffer = device.makeBuffer(length: bufferLength, options: .storageModeShared) {
                buffer.label = "Uniform Buffer \(uniformsBuffers.count)"
                uniformsBuffers.append(buffer)
            }
            if let matBuffer = device.makeBuffer(length: materialBufferLength, options: .storageModeShared) {
                matBuffer.label = "Material Uniform Buffer \(materialUniformsBuffers.count)"
                materialUniformsBuffers.append(matBuffer)
            }
        }

        if uniformsBuffers.count != Self.maxBufferedFrames {
            vrmLog("[VRMRenderer] Warning: Failed to create all uniform buffers. Created \(uniformsBuffers.count)/\(Self.maxBufferedFrames)")
        }
    }

    func setupCachedStates() {
        // Depth compare direction: standard Z (compare .less, clear 1.0) by default;
        // reverse-Z (compare .greater, clear 0.0) when `useReverseZ` is set — required
        // for CompositorServices drawables on visionOS, whose projection matrices map
        // far→0. The matching clear-depth value lives in the caller's render pass
        // descriptor.
        let lessish: MTLCompareFunction = useReverseZ ? .greater : .less
        let lessEqualish: MTLCompareFunction = useReverseZ ? .greaterEqual : .lessEqual

        // Pre-create depth stencil states
        // Opaque/Mask state
        let opaqueDepthDescriptor = MTLDepthStencilDescriptor()
        opaqueDepthDescriptor.depthCompareFunction = lessish
        opaqueDepthDescriptor.isDepthWriteEnabled = true
        if let state = device.makeDepthStencilState(descriptor: opaqueDepthDescriptor) {
            depthStencilStates["opaque"] = state
            depthStencilStates["mask"] = state  // Same as opaque
            opaqueDepthState = state
        }

        // Blend state (no depth write)
        let blendDepthDescriptor = MTLDepthStencilDescriptor()
        blendDepthDescriptor.depthCompareFunction = lessEqualish
        blendDepthDescriptor.isDepthWriteEnabled = false
        if let state = device.makeDepthStencilState(descriptor: blendDepthDescriptor) {
            depthStencilStates["blend"] = state
            blendDepthState = state
        }

        // Blend state for `VRMC_materials_mtoon.transparentWithZWrite`: the
        // surface writes depth (three-vrm sets depthWrite for it), which also
        // keeps the material's own outline hull behind it.
        let blendZWriteDepthDescriptor = MTLDepthStencilDescriptor()
        blendZWriteDepthDescriptor.depthCompareFunction = lessEqualish
        blendZWriteDepthDescriptor.isDepthWriteEnabled = true
        if let state = device.makeDepthStencilState(descriptor: blendZWriteDepthDescriptor) {
            depthStencilStates["blendZWrite"] = state
            blendZWriteDepthState = state
        }

        // Kill switch test state (always pass, no depth write)
        let alwaysDepthDescriptor = MTLDepthStencilDescriptor()
        alwaysDepthDescriptor.depthCompareFunction = .always  // Always pass depth test
        alwaysDepthDescriptor.isDepthWriteEnabled = false     // Don't write to depth buffer
        if let state = device.makeDepthStencilState(descriptor: alwaysDepthDescriptor) {
            depthStencilStates["always"] = state
        }

        // Face materials depth state - more permissive to avoid z-fighting
        let faceDepthDescriptor = MTLDepthStencilDescriptor()
        faceDepthDescriptor.depthCompareFunction = lessEqualish  // More permissive than .less
        faceDepthDescriptor.isDepthWriteEnabled = true
        if let state = device.makeDepthStencilState(descriptor: faceDepthDescriptor) {
            depthStencilStates["face"] = state
            faceDepthState = state
        }

        // Face overlay depth state - for materials that render on top of face skin (mouth, eyebrows)
        // Uses lessEqual (wins at equal depth) but doesn't write depth to avoid Z-fighting
        let faceOverlayDescriptor = MTLDepthStencilDescriptor()
        faceOverlayDescriptor.depthCompareFunction = lessEqualish
        faceOverlayDescriptor.isDepthWriteEnabled = false  // Don't write - prevents Z-fighting
        if let state = device.makeDepthStencilState(descriptor: faceOverlayDescriptor) {
            depthStencilStates["faceOverlay"] = state
            faceOverlayDepthState = state
        }

        // Depth prepass: write opaque depth ahead of the main pass (same as opaque).
        let prepassDescriptor = MTLDepthStencilDescriptor()
        prepassDescriptor.depthCompareFunction = lessish
        prepassDescriptor.isDepthWriteEnabled = true
        if let state = device.makeDepthStencilState(descriptor: prepassDescriptor) {
            depthStencilStates["prepass"] = state
            prepassDepthState = state
        }

        // Opaque main pass AFTER a depth prepass: test `.lessEqual` against the
        // prepass-written depth and do NOT write (early-Z rejects occluded
        // fragments). `.lessEqual` (not `.equal`) tolerates depth-bias / tiny
        // differences without dropping visible fragments.
        let opaqueEqualDescriptor = MTLDepthStencilDescriptor()
        opaqueEqualDescriptor.depthCompareFunction = lessEqualish
        opaqueEqualDescriptor.isDepthWriteEnabled = false
        if let state = device.makeDepthStencilState(descriptor: opaqueEqualDescriptor) {
            depthStencilStates["opaqueEqual"] = state
            opaqueEqualDepthState = state
        }

        #if DEBUG
        // MTLDepthStencilState cannot be introspected after creation, so a
        // wrong compare direction in ONE state above is invisible to any
        // render-level test whose asset happens to cover that state's pixels
        // another way. Record what each descriptor actually asked for;
        // ReverseZPixelIdentityTests.testEveryDepthStateFlipsItsCompareDirection
        // pins the full table in both directions.
        depthCompareByKey = [
            "opaque": opaqueDepthDescriptor.depthCompareFunction,
            "mask": opaqueDepthDescriptor.depthCompareFunction,
            "blend": blendDepthDescriptor.depthCompareFunction,
            "always": alwaysDepthDescriptor.depthCompareFunction,
            "face": faceDepthDescriptor.depthCompareFunction,
            "faceOverlay": faceOverlayDescriptor.depthCompareFunction,
            "prepass": prepassDescriptor.depthCompareFunction,
            "opaqueEqual": opaqueEqualDescriptor.depthCompareFunction,
        ]
        depthWriteByKey = [
            "opaque": opaqueDepthDescriptor.isDepthWriteEnabled,
            "mask": opaqueDepthDescriptor.isDepthWriteEnabled,
            "blend": blendDepthDescriptor.isDepthWriteEnabled,
            "always": alwaysDepthDescriptor.isDepthWriteEnabled,
            "face": faceDepthDescriptor.isDepthWriteEnabled,
            "faceOverlay": faceOverlayDescriptor.isDepthWriteEnabled,
            "prepass": prepassDescriptor.isDepthWriteEnabled,
            "opaqueEqual": opaqueEqualDescriptor.isDepthWriteEnabled,
        ]
        #endif

        // Pre-create sampler states
        let samplerDescriptor = MTLSamplerDescriptor()
        samplerDescriptor.minFilter = .linear
        samplerDescriptor.magFilter = .linear
        samplerDescriptor.mipFilter = .linear
        samplerDescriptor.sAddressMode = .repeat
        samplerDescriptor.tAddressMode = .repeat
        samplerDescriptor.maxAnisotropy = 16
        if let sampler = device.makeSamplerState(descriptor: samplerDescriptor) {
            samplerStates["default"] = sampler
            defaultSamplerState = sampler
        }
    }

    func setupPipeline() {
        // Use MToon shader for proper VRM rendering

        do {
            // Load precompiled shader library (50-100x faster than runtime compilation)
            let library = try VRMPipelineCache.shared.getLibrary(device: device)

            // Validate vertex function
            let vertexFunction = library.makeFunction(name: "mtoon_vertex")
            try strictValidator?.validateFunction(vertexFunction, name: "mtoon_vertex", type: "vertex")
            guard let vertexFunc = vertexFunction else {
                if strict == .off {
                    vrmLog("[VRMRenderer] Failed to find mtoon_vertex function")
                    return
                }
                throw StrictModeError.missingVertexFunction(name: "mtoon_vertex")
            }

            // Validate fragment function. Use function constants in fallback mode
            // so the same shader source supports both the dynamic path and future
            // per-material specializations.
            vrmLog("[SHADER DEBUG] Looking for fragment function: mtoon_fragment_v2")
            let fragmentFunction = try? library.makeFunction(
                name: "mtoon_fragment_v2",
                constantValues: fallbackConstantKey().makeFunctionConstantValues()
            )
            vrmLog("[SHADER DEBUG] Fragment function found: \(fragmentFunction != nil)")
            try strictValidator?.validateFunction(fragmentFunction, name: "mtoon_fragment_v2", type: "fragment")
            guard let fragmentFunc = fragmentFunction else {
                if strict == .off {
                    vrmLog("[VRMRenderer] Failed to find mtoon_fragment_v2 function")
                    return
                }
                throw StrictModeError.missingFragmentFunction(name: "mtoon_fragment_v2")
            }

            let vertexDescriptor = MTLVertexDescriptor()
            VRMVertexStreams.applyMainPass(to: vertexDescriptor, skinned: false)

            // Create base pipeline descriptor
            let basePipelineDescriptor = MTLRenderPipelineDescriptor()
            basePipelineDescriptor.vertexFunction = vertexFunc
            basePipelineDescriptor.fragmentFunction = fragmentFunc
            basePipelineDescriptor.vertexDescriptor = vertexDescriptor
            basePipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
            basePipelineDescriptor.rasterSampleCount = config.sampleCount

            // Create OPAQUE/MASK pipeline (no blending)
            let opaqueDescriptor = basePipelineDescriptor.copy() as! MTLRenderPipelineDescriptor
            opaqueDescriptor.label = "mtoon_opaque"  // Add label for debugging
            let opaqueColorAttachment = opaqueDescriptor.colorAttachments[0]
            opaqueColorAttachment?.pixelFormat = config.colorPixelFormat
            opaqueColorAttachment?.isBlendingEnabled = false

            // Use cached pipeline state for better performance
            let opaqueState = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: opaqueDescriptor,
                key: pipelineKey("mtoon_opaque")
            )
            try strictValidator?.validatePipelineState(opaqueState, name: "mtoon_opaque_pipeline")
            opaquePipelineState = opaqueState

            // Create BLEND pipeline (blending enabled)
            let blendDescriptor = basePipelineDescriptor.copy() as! MTLRenderPipelineDescriptor
            blendDescriptor.label = "mtoon_blend"  // Add label for debugging
            let blendColorAttachment = blendDescriptor.colorAttachments[0]
            blendColorAttachment?.pixelFormat = config.colorPixelFormat
            blendColorAttachment?.isBlendingEnabled = true
            blendColorAttachment?.sourceRGBBlendFactor = .sourceAlpha
            blendColorAttachment?.destinationRGBBlendFactor = .oneMinusSourceAlpha
            blendColorAttachment?.rgbBlendOperation = .add
            // Alpha union: final.a = src.a + dst.a*(1-src.a). `.one` (not `.sourceAlpha`)
            // keeps dst.a=1 when src draws over an already-opaque pixel, so transparent
            // MTKView compositing doesn't bleed background through stacked BLEND layers.
            blendColorAttachment?.sourceAlphaBlendFactor = .one
            blendColorAttachment?.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            blendColorAttachment?.alphaBlendOperation = .add

            // Use cached pipeline state for better performance
            let blendState = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: blendDescriptor,
                key: pipelineKey("mtoon_blend")
            )
            try strictValidator?.validatePipelineState(blendState, name: "mtoon_blend_pipeline")
            blendPipelineState = blendState

            // Wireframe is debug-only and built lazily in ensureWireframePipelineState().

            // Build MASK alpha-to-coverage eagerly only when MSAA + A2C are active;
            // otherwise it builds lazily on first demand.
            if config.sampleCount > 1 && config.effectiveAlphaToCoverageForMASK {
                let maskA2CDescriptor = basePipelineDescriptor.copy() as! MTLRenderPipelineDescriptor
                maskA2CDescriptor.label = "mtoon_mask_a2c"
                maskA2CDescriptor.isAlphaToCoverageEnabled = true
                let maskA2CColorAttachment = maskA2CDescriptor.colorAttachments[0]
                maskA2CColorAttachment?.pixelFormat = config.colorPixelFormat
                maskA2CColorAttachment?.isBlendingEnabled = false

                let maskA2CState = try VRMPipelineCache.shared.getPipelineState(
                    device: device,
                    descriptor: maskA2CDescriptor,
                    key: pipelineKey("mtoon_mask_a2c")
                )
                try strictValidator?.validatePipelineState(maskA2CState, name: "mtoon_mask_a2c_pipeline")
                cachedMaskAlphaToCoveragePipelineState = maskA2CState
                vrmLog("[VRMRenderer] Created MASK alpha-to-coverage pipeline")
            }

            // Create MToon OUTLINE pipeline (inverted hull technique).
            // The outline vertex shader also references function constants, so
            // build it with the fallback key to preserve the dynamic uniform path.
            let outlineVertexFunction = try? library.makeFunction(
                name: "mtoon_outline_vertex",
                constantValues: fallbackConstantKey().makeFunctionConstantValues()
            )
            // The outline fragment references fc_materializationEnabled via
            // mat_resolve, so it must also be built specialized.
            let outlineFragmentFunction = try? library.makeFunction(
                name: "mtoon_outline_fragment",
                constantValues: fallbackConstantKey().makeFunctionConstantValues()
            )
            if let outlineVertexFunc = outlineVertexFunction,
               let outlineFragmentFunc = outlineFragmentFunction {
                let outlineDescriptor = MTLRenderPipelineDescriptor()
                outlineDescriptor.label = "mtoon_outline"
                outlineDescriptor.vertexFunction = outlineVertexFunc
                outlineDescriptor.fragmentFunction = outlineFragmentFunc
                outlineDescriptor.vertexDescriptor = vertexDescriptor
                outlineDescriptor.depthAttachmentPixelFormat = .depth32Float
                outlineDescriptor.rasterSampleCount = config.sampleCount

                let outlineColorAttachment = outlineDescriptor.colorAttachments[0]
                outlineColorAttachment?.pixelFormat = config.colorPixelFormat
                outlineColorAttachment?.isBlendingEnabled = false  // Outlines are opaque

                let outlineState = try VRMPipelineCache.shared.getPipelineState(
                    device: device,
                    descriptor: outlineDescriptor,
                    key: pipelineKey("mtoon_outline")
                )
                mtoonOutlinePipelineState = outlineState
                vrmLog("[VRMRenderer] Created MToon outline pipeline successfully")
            } else {
                vrmLog("[VRMRenderer] MToon outline shaders not found - outlines will be disabled")
            }

            // Non-skinned depth-prepass pipeline: only compiled when depth prepass is enabled.
            if config.enableDepthPrepass,
               let depthVertexFunc = library.makeFunction(name: "mtoon_depth_vertex") {
                let depthVD = MTLVertexDescriptor()
                VRMVertexStreams.applyDepth(to: depthVD, skinned: false)

                let depthDescriptor = MTLRenderPipelineDescriptor()
                depthDescriptor.label = "mtoon_depth_prepass"
                depthDescriptor.vertexFunction = depthVertexFunc
                depthDescriptor.fragmentFunction = nil  // depth-only
                depthDescriptor.vertexDescriptor = depthVD
                // Encoded inside the main render pass, which binds colorAttachments[0].
                depthDescriptor.colorAttachments[0].pixelFormat = config.colorPixelFormat
                depthDescriptor.colorAttachments[0].writeMask = []
                depthDescriptor.depthAttachmentPixelFormat = .depth32Float
                depthDescriptor.rasterSampleCount = config.sampleCount

                let state = try VRMPipelineCache.shared.getPipelineState(
                    device: device,
                    descriptor: depthDescriptor,
                    key: pipelineKey("mtoon_depth_prepass")
                )
                depthPrepassPipelineState = state
                vrmLog("[VRMRenderer] Created depth-prepass pipeline successfully")
            }

            // Note: Depth stencil states are created in setupCachedStates()
            // Note: Uniforms buffers are created in setupTripleBuffering()
            // Validate uniform size in strict mode
            let uniformSize = MemoryLayout<Uniforms>.size
            if strict != .off {
                try strictValidator?.validateUniformSize(swift: uniformSize, metal: MetalSizeConstants.uniformsSize, type: "Uniforms")
                // Validate all uniform buffers
                for buffer in uniformsBuffers {
                    try strictValidator?.validateUniformBuffer(buffer, requiredSize: uniformSize)
                }
            }

        } catch {
            vrmLogError(
                "[VRMRenderer] MToon pipeline setup failed — this renderer will not draw. " +
                "Underlying error: \(error.localizedDescription) " +
                "If the bundled shader library failed to load, rebuild the metallib slices with the release toolchain (`make shaders`). " +
                "See https://github.com/arkavo-org/VRMMetalKit/issues/336"
            )
            if strict == .fail {
                // In strict mode, propagate the error through validator
                do {
                    try strictValidator?.handle(.pipelineCreationFailed(error.localizedDescription))
                } catch {
                    vrmLog("❌ [VRMRenderer] StrictMode validation failed: \(error)")
                }
            }
        }
    }

    func setupSkinnedPipeline() {
        do {
            // For now, use the same MToon shader for skinned meshes
            // TODO: Create a proper skinned MToon vertex shader
            // Load precompiled shader library (reuses cached library from setupPipeline)
            let library = try VRMPipelineCache.shared.getLibrary(device: device)
            vrmLog("[VRMRenderer] Successfully loaded precompiled shader library")

            // Validate skinned vertex function for MToon
            let skinnedVertexFunction = library.makeFunction(name: "skinned_mtoon_vertex")
            try strictValidator?.validateFunction(skinnedVertexFunction, name: "skinned_mtoon_vertex", type: "vertex")
            guard let skinnedVertexFunc = skinnedVertexFunction else {
                vrmLog("[VRMRenderer] ❌ CRITICAL: Failed to find skinned_mtoon_vertex function - skinned models will not render correctly!")
                vrmLog("[VRMRenderer] This will cause golden/corrupted rendering for skinned meshes")
                if strict == .off {
                    return
                }
                throw StrictModeError.missingVertexFunction(name: "skinned_mtoon_vertex")
            }

            // Use MToon fragment shader for proper rendering (reuse library from above).
            // Build with fallback function constants so the dynamic path continues to
            // read feature flags from the uniform buffer.
            let fragmentFunction = try? library.makeFunction(
                name: "mtoon_fragment_v2",
                constantValues: fallbackConstantKey().makeFunctionConstantValues()
            )
            try strictValidator?.validateFunction(fragmentFunction, name: "mtoon_fragment_v2", type: "fragment")
            guard let fragmentFunc = fragmentFunction else {
                if strict == .off {
                    vrmLog("[VRMRenderer] Failed to find mtoon_fragment_v2 for skinned pipeline")
                    return
                }
                throw StrictModeError.missingFragmentFunction(name: "mtoon_fragment_v2")
            }

            let vertexDescriptor = MTLVertexDescriptor()
            VRMVertexStreams.applyMainPass(to: vertexDescriptor, skinned: true)

            vrmLog("📐 [VERTEX LAYOUT] MToon Skinned Pipeline (split streams):")
            vrmLog("   position stride: \(MemoryLayout<VRMPositionVertex>.stride)")
            vrmLog("   attribute stride: \(MemoryLayout<VRMAttributeVertex>.stride)")

            // Create base skinned pipeline descriptor
            let basePipelineDescriptor = MTLRenderPipelineDescriptor()
            basePipelineDescriptor.vertexFunction = skinnedVertexFunc  // Use skinned vertex shader
            basePipelineDescriptor.fragmentFunction = fragmentFunc
            basePipelineDescriptor.vertexDescriptor = vertexDescriptor
            basePipelineDescriptor.depthAttachmentPixelFormat = .depth32Float
            basePipelineDescriptor.rasterSampleCount = config.sampleCount

            // Create SKINNED OPAQUE/MASK pipeline (no blending)
            let skinnedOpaqueDescriptor = basePipelineDescriptor.copy() as! MTLRenderPipelineDescriptor
            skinnedOpaqueDescriptor.label = "mtoon_skinned_opaque"  // Add label for debugging
            let skinnedOpaqueColorAttachment = skinnedOpaqueDescriptor.colorAttachments[0]
            skinnedOpaqueColorAttachment?.pixelFormat = config.colorPixelFormat
            skinnedOpaqueColorAttachment?.isBlendingEnabled = false

            let skinnedOpaqueState = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: skinnedOpaqueDescriptor,
                key: pipelineKey("mtoon_skinned_opaque")
            )
            try strictValidator?.validatePipelineState(skinnedOpaqueState, name: "skinned_opaque_pipeline")
            skinnedOpaquePipelineState = skinnedOpaqueState
            vrmLog("[SKINNED PSO] Created skinned opaque pipeline successfully")

            // Create SKINNED BLEND pipeline (blending enabled)
            let skinnedBlendDescriptor = basePipelineDescriptor.copy() as! MTLRenderPipelineDescriptor
            skinnedBlendDescriptor.label = "mtoon_skinned_blend"  // Add label for debugging
            let skinnedBlendColorAttachment = skinnedBlendDescriptor.colorAttachments[0]
            skinnedBlendColorAttachment?.pixelFormat = config.colorPixelFormat
            skinnedBlendColorAttachment?.isBlendingEnabled = true
            skinnedBlendColorAttachment?.sourceRGBBlendFactor = .sourceAlpha
            skinnedBlendColorAttachment?.destinationRGBBlendFactor = .oneMinusSourceAlpha
            skinnedBlendColorAttachment?.rgbBlendOperation = .add
            // See comment on the non-skinned BLEND pipeline above.
            skinnedBlendColorAttachment?.sourceAlphaBlendFactor = .one
            skinnedBlendColorAttachment?.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            skinnedBlendColorAttachment?.alphaBlendOperation = .add

            let skinnedBlendState = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: skinnedBlendDescriptor,
                key: pipelineKey("mtoon_skinned_blend")
            )
            try strictValidator?.validatePipelineState(skinnedBlendState, name: "skinned_blend_pipeline")
            skinnedBlendPipelineState = skinnedBlendState
            vrmLog("[SKINNED PSO] Created skinned blend pipeline successfully")
            
            // Build skinned MASK alpha-to-coverage eagerly only when MSAA + A2C are active.
            if config.sampleCount > 1 && config.effectiveAlphaToCoverageForMASK {
                let skinnedMaskA2CDescriptor = basePipelineDescriptor.copy() as! MTLRenderPipelineDescriptor
                skinnedMaskA2CDescriptor.label = "mtoon_skinned_mask_a2c"
                skinnedMaskA2CDescriptor.isAlphaToCoverageEnabled = true
                let skinnedMaskA2CColorAttachment = skinnedMaskA2CDescriptor.colorAttachments[0]
                skinnedMaskA2CColorAttachment?.pixelFormat = config.colorPixelFormat
                skinnedMaskA2CColorAttachment?.isBlendingEnabled = false

                let skinnedMaskA2CState = try VRMPipelineCache.shared.getPipelineState(
                    device: device,
                    descriptor: skinnedMaskA2CDescriptor,
                    key: pipelineKey("mtoon_skinned_mask_a2c")
                )
                try strictValidator?.validatePipelineState(skinnedMaskA2CState, name: "skinned_mask_a2c_pipeline")
                cachedSkinnedMaskAlphaToCoveragePipelineState = skinnedMaskA2CState
                vrmLog("[SKINNED PSO] Created skinned MASK alpha-to-coverage pipeline")
            }

            // Create SKINNED MToon OUTLINE pipeline (inverted hull technique).
            // Use function-constant fallback so the outline vertex shader keeps
            // reading feature flags from the uniform buffer.
            let skinnedOutlineVertexFunction = try? library.makeFunction(
                name: "skinned_mtoon_outline_vertex",
                constantValues: fallbackConstantKey().makeFunctionConstantValues()
            )
            let skinnedOutlineFragmentFunction = try? library.makeFunction(
                name: "mtoon_outline_fragment",
                constantValues: fallbackConstantKey().makeFunctionConstantValues()
            )
            if let skinnedOutlineVertexFunc = skinnedOutlineVertexFunction,
               let skinnedOutlineFragmentFunc = skinnedOutlineFragmentFunction {
                let skinnedOutlineDescriptor = MTLRenderPipelineDescriptor()
                skinnedOutlineDescriptor.label = "mtoon_skinned_outline"
                skinnedOutlineDescriptor.vertexFunction = skinnedOutlineVertexFunc
                skinnedOutlineDescriptor.fragmentFunction = skinnedOutlineFragmentFunc
                skinnedOutlineDescriptor.vertexDescriptor = vertexDescriptor
                skinnedOutlineDescriptor.depthAttachmentPixelFormat = .depth32Float
                skinnedOutlineDescriptor.rasterSampleCount = config.sampleCount

                let skinnedOutlineColorAttachment = skinnedOutlineDescriptor.colorAttachments[0]
                skinnedOutlineColorAttachment?.pixelFormat = config.colorPixelFormat
                skinnedOutlineColorAttachment?.isBlendingEnabled = false

                let skinnedOutlineState = try VRMPipelineCache.shared.getPipelineState(
                    device: device,
                    descriptor: skinnedOutlineDescriptor,
                    key: pipelineKey("mtoon_skinned_outline")
                )
                mtoonSkinnedOutlinePipelineState = skinnedOutlineState
                vrmLog("[SKINNED PSO] Created skinned MToon outline pipeline successfully")
            } else {
                vrmLog("[SKINNED PSO] Skinned MToon outline shaders not found - outlines will be disabled for skinned meshes")
            }

            // Skinned depth-prepass pipeline: only compiled when depth prepass is enabled.
            if config.enableDepthPrepass,
               let depthVertexFunc = library.makeFunction(name: "skinned_mtoon_depth_vertex") {
                let depthVD = MTLVertexDescriptor()
                VRMVertexStreams.applyDepth(to: depthVD, skinned: true)

                let depthDescriptor = MTLRenderPipelineDescriptor()
                depthDescriptor.label = "mtoon_skinned_depth_prepass"
                depthDescriptor.vertexFunction = depthVertexFunc
                depthDescriptor.fragmentFunction = nil  // depth-only
                depthDescriptor.vertexDescriptor = depthVD
                // Encoded inside the main render pass, which binds colorAttachments[0].
                depthDescriptor.colorAttachments[0].pixelFormat = config.colorPixelFormat
                depthDescriptor.colorAttachments[0].writeMask = []
                depthDescriptor.depthAttachmentPixelFormat = .depth32Float
                depthDescriptor.rasterSampleCount = config.sampleCount

                let state = try VRMPipelineCache.shared.getPipelineState(
                    device: device,
                    descriptor: depthDescriptor,
                    key: pipelineKey("mtoon_skinned_depth_prepass")
                )
                skinnedDepthPrepassPipelineState = state
                vrmLog("[SKINNED PSO] Created skinned depth-prepass pipeline successfully")
            }

            skinnedDeformPipelineState = try? VRMPipelineCache.shared.getComputePipelineState(
                device: device,
                functionName: "skinned_deform_stream"
            )
            if config.vertexStageDeformation {
                for name in VRMPipelineCache.vertexStageFunctionNames {
                    _ = try? VRMPipelineCache.shared.getVertexStagePipelineState(device: device, functionName: name)
                }
            }
        } catch {
            vrmLogError(
                "[VRMRenderer] Skinned MToon pipeline setup failed — skinned meshes will not draw. " +
                "Underlying error: \(error.localizedDescription) " +
                "If the bundled shader library failed to load, rebuild the metallib slices with the release toolchain (`make shaders`). " +
                "See https://github.com/arkavo-org/VRMMetalKit/issues/336"
            )
            if strict == .fail {
                // In strict mode, propagate the error through validator
                do {
                    try strictValidator?.handle(.pipelineCreationFailed(error.localizedDescription))
                } catch {
                    vrmLog("❌ [VRMRenderer] StrictMode validation failed: \(error)")
                }
            }
        }
    }

    // MARK: - MToon Function-Constant Specialization

    /// Creates a fresh MToon pipeline descriptor specialized for the given
    /// material feature flags. The vertex function is shared with the fallback
    /// pipeline; only the fragment function is specialized via Metal function
    /// constants.
    func makeMToonSpecializedDescriptor(
        library: MTLLibrary,
        isSkinned: Bool,
        features: MToonFunctionConstantKey
    ) throws -> MTLRenderPipelineDescriptor {
        let vertexDescriptor = MTLVertexDescriptor()
        VRMVertexStreams.applyMainPass(to: vertexDescriptor, skinned: isSkinned)

        let vertexFunctionName = isSkinned ? "skinned_mtoon_vertex" : "mtoon_vertex"
        guard let vertexFunction = library.makeFunction(name: vertexFunctionName) else {
            throw StrictModeError.missingVertexFunction(name: vertexFunctionName)
        }

        let fragmentFunction: MTLFunction?
        if features.debugVisualization {
            fragmentFunction = library.makeFunction(name: "mtoon_fragment_debug")
        } else {
            fragmentFunction = try? library.makeFunction(
                name: "mtoon_fragment_v2",
                constantValues: features.makeFunctionConstantValues()
            )
        }
        guard let fragmentFunction else {
            throw StrictModeError.missingFragmentFunction(
                name: features.debugVisualization ? "mtoon_fragment_debug" : "mtoon_fragment_v2")
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.label = "mtoon_\(isSkinned ? "skinned" : "non_skinned")_fc_\(features.alphaMode)_L\(features.lightCount)"
        descriptor.vertexFunction = vertexFunction
        descriptor.fragmentFunction = fragmentFunction
        descriptor.vertexDescriptor = vertexDescriptor
        descriptor.depthAttachmentPixelFormat = .depth32Float
        descriptor.rasterSampleCount = config.sampleCount

        let colorAttachment = descriptor.colorAttachments[0]
        colorAttachment?.pixelFormat = config.colorPixelFormat

        switch features.alphaMode {
        case 2: // BLEND
            colorAttachment?.isBlendingEnabled = true
            colorAttachment?.sourceRGBBlendFactor = .sourceAlpha
            colorAttachment?.destinationRGBBlendFactor = .oneMinusSourceAlpha
            colorAttachment?.rgbBlendOperation = .add
            colorAttachment?.sourceAlphaBlendFactor = .one
            colorAttachment?.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            colorAttachment?.alphaBlendOperation = .add
        default: // OPAQUE / MASK
            colorAttachment?.isBlendingEnabled = false
        }

        return descriptor
    }

    /// Returns a cached or freshly built MToon pipeline specialized for the
    /// given material feature flags. Falls back to `nil` if specialization
    /// fails, so callers can use the dynamic fallback pipeline.
    func specializedMToonPipelineState(
        isSkinned: Bool,
        features: MToonFunctionConstantKey
    ) -> MTLRenderPipelineState? {
        // A cleared shared cache invalidates the memo: keeping the entries would
        // retain states `clearCache()` was called to release, and would keep
        // serving the old specialization after a shader reload.
        let generation = VRMPipelineCache.shared.generation
        if generation != specializedMToonPipelinesGeneration {
            specializedMToonPipelines.removeAll(keepingCapacity: true)
            specializedMToonPipelinesGeneration = generation
        }

        let memoKey = SpecializedMToonPipelineKey(
            features: features,
            isSkinned: isSkinned,
            colorPixelFormat: config.colorPixelFormat,
            sampleCount: config.sampleCount
        )
        if let memoized = specializedMToonPipelines[memoKey] {
            return memoized
        }

        // The memo key carries every field of `features`; the string below is
        // what the *shared* cache uses for identity, so it must fold in the
        // same fields or two distinct memo entries collide on one compiled
        // pipeline. See `MToonFunctionConstantKey.sharedCacheKey`.
        let key = features.sharedCacheKey(
            isSkinned: isSkinned,
            colorPixelFormat: config.colorPixelFormat,
            sampleCount: config.sampleCount
        )

        let descriptor: MTLRenderPipelineDescriptor
        do {
            let library = try VRMPipelineCache.shared.getLibrary(device: device)
            descriptor = try makeMToonSpecializedDescriptor(
                library: library,
                isSkinned: isSkinned,
                features: features
            )
        } catch {
            // Resolving the library and its functions depends only on the
            // bundled metallib and this key's constant payload, so the failure
            // is deterministic: it will fail identically on every later draw.
            // Cache the miss so the fallback pipeline is chosen without
            // retrying a build that cannot start succeeding.
            vrmLog("[VRMRenderer] Failed to build specialized MToon descriptor, falling back: \(error)")
            specializedMToonPipelines[memoKey] = MTLRenderPipelineState?.none
            return nil
        }

        do {
            let state = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: descriptor,
                key: key
            )
            specializedMToonPipelines[memoKey] = state
            return state
        } catch {
            // Pipeline compilation depends on live device state, so this can
            // fail transiently (memory pressure, a recoverable driver error).
            // Deliberately *not* negatively cached: a transient failure must
            // not permanently pin this variant to the fallback pipeline for
            // the renderer's lifetime. The retry costs a rebuilt descriptor
            // per draw, which is the pre-memo behaviour and only applies while
            // compilation keeps failing.
            vrmLog("[VRMRenderer] Failed to compile specialized MToon pipeline, falling back: \(error)")
            return nil
        }
    }

    /// Identity of a specialized MToon PSO: every input that changes what
    /// Metal compiles. `features` covers the function constants and alpha
    /// mode, the rest cover the descriptor's render-target configuration.
    struct SpecializedMToonPipelineKey: Hashable {
        let features: MToonFunctionConstantKey
        let isSkinned: Bool
        let colorPixelFormat: MTLPixelFormat
        let sampleCount: Int
    }


    // MARK: - Sprite Rendering Pipeline Setup

    func setupSpritePipeline() {
        do {
            // Create shader library
            let library = try VRMPipelineCache.shared.getLibrary(device: device)

            guard let vertexFunction = library.makeFunction(name: "sprite_vertex"),
                  let fragmentFunction = library.makeFunction(name: "sprite_fragment") else {
                vrmLog("[VRMRenderer] Failed to load sprite shader functions")
                return
            }

            let pipelineDescriptor = Self.makeSpritePipelineDescriptor(
                vertexFunction: vertexFunction,
                fragmentFunction: fragmentFunction,
                config: config
            )

            // Create pipeline state
            spritePipelineState = try VRMPipelineCache.shared.getPipelineState(
                device: device,
                descriptor: pipelineDescriptor,
                key: pipelineKey("sprite")
            )
            vrmLog("[VRMRenderer] Created sprite pipeline successfully")

            // Create sprite quad buffers
            if let buffers = SpriteQuadMesh.createBuffers(device: device) {
                spriteVertexBuffer = buffers.vertexBuffer
                spriteIndexBuffer = buffers.indexBuffer
                vrmLog("[VRMRenderer] Created sprite quad buffers")
            } else {
                vrmLog("[VRMRenderer] Failed to create sprite quad buffers")
            }

        } catch {
            vrmLogError(
                "[VRMRenderer] Sprite pipeline setup failed — sprite rendering is disabled. " +
                "Underlying error: \(error.localizedDescription)"
            )
            if strict == .fail {
                // In strict mode, propagate the error through validator
                do {
                    try strictValidator?.handle(.pipelineCreationFailed(error.localizedDescription))
                } catch {
                    vrmLog("❌ [VRMRenderer] StrictMode validation failed: \(error)")
                }
            }
        }
    }
}