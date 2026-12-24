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
import Metal

// MARK: - Strict Mode Configuration

/// Renderer validation severity. Configured via ``RendererConfig/strict`` and reported through ``StrictModeError``.
///
/// - ``off`` is the production default: validators silently fall back and only log.
/// - ``warn`` keeps frames rendering but flags every violation and surfaces a
///   per-frame summary. Use in CI smoke tests and integration runs.
/// - ``fail`` aborts the encoder on the first violation. Use in unit tests
///   and during local debugging to catch regressions immediately.
public enum StrictLevel: String, CaseIterable, Sendable {
    /// Validation is disabled; the renderer logs violations but continues with soft fallbacks.
    case off
    /// Validation logs violations and tags the frame as invalid, without throwing.
    case warn
    /// Validation throws ``StrictModeError`` on the first violation, aborting the frame.
    case fail
}

/// Single-primitive selector used during renderer debugging to isolate a draw call.
///
/// Set on ``RendererConfig/renderFilter`` to instruct ``VRMRenderer`` to skip
/// every draw call except the one matching this filter.
public enum RenderFilter: Sendable {
    /// Render only primitives belonging to the named mesh.
    case mesh(String)
    /// Render only primitives using the named material.
    case material(String)
    /// Render only the primitive at the given sorted-draw-list index.
    case primitive(Int)
}

/// Opt-in anisotropic hair highlight configuration.
///
/// The highlight is a stylized strand band, not a physical hair BSDF. The
/// strand direction follows the material's UV `v` axis (how VRoid-style hair
/// UVs run), falling back to a view-based tangent where the UVs do not vary.
/// The band's tint follows the base colour more closely as the hair darkens,
/// so dark hair is brightened in its own hue rather than streaked grey.
/// It is off by default so existing models render unchanged. The renderer only
/// applies it to materials whose name contains ``materialNameContains``
/// (case-insensitive); pass `nil` to apply it to every material.
public struct HairHighlightConfig: Equatable, Sendable {
    /// Enables the band. Default `false`.
    public var isEnabled: Bool
    /// Additive band strength, clamped to `0...2` when used. Default `0.6`.
    public var strength: Float
    /// Band sharpness, clamped to `1...64` when used. Higher values narrow the
    /// band; `6...12` reads as a broad painted sweep. Default `8`.
    public var sharpness: Float
    /// Case-insensitive substring used to select hair materials. `nil` applies
    /// the band to every material (useful for props and fur). Default `"hair"`.
    public var materialNameContains: String?

    /// A disabled configuration.
    public static let disabled = HairHighlightConfig()

    /// Creates a hair-highlight configuration.
    public init(
        isEnabled: Bool = false,
        strength: Float = 0.6,
        sharpness: Float = 8.0,
        materialNameContains: String? = "hair"
    ) {
        self.isEnabled = isEnabled
        self.strength = strength
        self.sharpness = sharpness
        self.materialNameContains = materialNameContains
    }

    /// Whether the config opts the named material into the band.
    public func applies(toMaterialNamed name: String?) -> Bool {
        guard isEnabled else { return false }
        guard let needle = materialNameContains, !needle.isEmpty else {
            return true
        }
        return (name ?? "").range(of: needle, options: .caseInsensitive) != nil
    }

    /// Strength actually uploaded to the shader.
    var resolvedStrength: Float { strength.isFinite ? max(0, min(strength, 2)) : 0 }
    /// Sharpness actually uploaded to the shader.
    var resolvedSharpness: Float { sharpness.isFinite ? max(1, min(sharpness, 64)) : 8 }
}

/// Configuration for ``VRMRenderer`` covering pixel format, validation level, MSAA, depth bias, and debug filters.
public struct RendererConfig: Sendable {
    /// Strict-mode validation level applied to every draw call.
    public var strict: StrictLevel = .off

    /// Color-attachment pixel format. Defaults to `MTKView`'s standard `.bgra8Unorm`.
    ///
    /// Pipelines are compiled for this format, so the colour attachment of every
    /// render pass handed to the renderer must use it.
    ///
    /// ## Output colour
    /// The values the renderer writes do not depend on this format: it shades in
    /// linear light, applies no transfer function of its own, and never branches on
    /// the format's colour space. What the attachment holds is decided by the format.
    /// - **`_srgb` formats** (`.bgra8Unorm_srgb`, `.rgba8Unorm_srgb`): Metal encodes
    ///   on write, so the stored bytes are sRGB-encoded. Metal also treats the pass's
    ///   `clearColor` as linear and encodes it; convert an sRGB-specified background
    ///   to linear before passing it.
    /// - **Non-sRGB formats** (the default `.bgra8Unorm`, `.rgba8Unorm`, float
    ///   formats): the linear values are stored unencoded, and `clearColor` is stored
    ///   as given. The bytes of an 8-bit `_srgb` attachment are the sRGB encoding of
    ///   the bytes this produces.
    ///
    /// Alpha is never encoded.
    public var colorPixelFormat: MTLPixelFormat = .bgra8Unorm

    /// Enables Metal API validation in debug builds.
    public var enableMetalValidation: Bool = true

    /// Enables command-buffer error checking at frame end.
    public var checkCommandBufferErrors: Bool = true

    /// Minimum number of draw calls expected per frame; `0` disables the check.
    public var minDrawCallsPerFrame: Int = 0

    /// Maximum average luma allowed by ``StrictModeError/frameAllWhite(luma:)`` validation (1.0 = pure white).
    public var maxFrameLuma: Float = 0.95

    /// Optional debug filter that restricts rendering to a single mesh, material, or primitive.
    public var renderFilter: RenderFilter? = nil

    /// Debug: render only draw calls `0...N` from the sorted draw list.
    public var drawUntil: Int? = nil

    /// Debug: render only the single draw call `K` from the sorted draw list.
    public var drawOnlyIndex: Int? = nil

    /// Debug: replace the palette of skin index `i` with identity matrices (A/B testing for palette corruption).
    public var testIdentityPalette: Int? = nil

    /// MSAA sample count (`1` = disabled, `4` = 4x MSAA). Alpha-to-coverage for `MASK` materials requires `> 1`.
    public var sampleCount: Int = 1

    /// Global multiplier for per-material depth bias. Increase to push coplanar surfaces further apart.
    public var depthBiasScale: Float = 1.0

    /// Experimental: render a position-only depth prepass for opaque, non-face
    /// geometry before the main pass, so the fragment-bound main pass gets
    /// early-Z rejection of occluded fragments. Face materials are excluded and
    /// keep their current depth state. Default `false`; only a net win when
    /// opaque overdraw is high — measure with the benchmark before enabling.
    public var enableDepthPrepass: Bool = false

    /// Quality extension: when `true` AND `sampleCount > 1`, MASK materials
    /// render through a hardware alpha-to-coverage pipeline that fades cutout
    /// edges across MSAA subsamples. Smooths hair / foliage / lace silhouettes.
    ///
    /// Default `false` matches UniVRM (Unity Built-in RP) and three-vrm
    /// (WebGL), which use plain alpha-test in the shader. Enable to opt out
    /// of bit-exact reference parity in exchange for nicer edges — note that
    /// hair-silhouette pixel-SSIM against the conformance reference will drop.
    public var alphaToCoverageForMASK: Bool = false

    /// Quality extension: when `true`, the spring-bone physics step runs in
    /// its own command buffer that the renderer commits *and waits on* before
    /// encoding draw commands. Skinning sees the current frame's physics,
    /// not the previous frame's snapshot — matches UniVRM and three-vrm,
    /// which run physics on the CPU synchronously per frame. Costs one
    /// GPU/CPU sync per frame; fine for offline rendering, may drop fps at
    /// 60 fps interactive. Default `false` preserves the interactive
    /// low-latency async path. See #267.
    ///
    /// Enabling this flag also switches the spring-bone integrator to a
    /// fixed 60Hz timestep when `VRMRenderer.simulationDeltaTime` is unset.
    /// Wall-clock pacing would otherwise feed a varying deltaTime into the
    /// fixed-step accumulator, producing different substep counts and
    /// divergent joint positions across repeated runs of the same input
    /// (issue #283). Set `simulationDeltaTime` explicitly to override the
    /// 60Hz default.
    public var synchronousSpringBone: Bool = false

    /// Opt-in dual-quaternion skinning (#197). Default `false` = linear-blend
    /// skinning (LBS), the glTF-standard reference behaviour shared by all VRM
    /// renderers. When `true`, the skinning vertex shader blends joint dual
    /// quaternions instead of matrices, preserving volume at high-deformation
    /// joints (the deltoid/armpit "candy-wrapper" collapse). This is a deliberate
    /// QUALITY-ABOVE-REFERENCE divergence — flag it / baseline it / pre-release it,
    /// per the ADR-007-class conformance policy. Assumes rigid joints (no
    /// non-uniform scale).
    public var dualQuaternionSkinning: Bool = false

    /// Opt-in compute pre-skinning. When `true`, each frame skins every skinned
    /// vertex (with morphs applied) once in a compute pass, and the depth prepass,
    /// color pass, outlines and stereo views read the result instead of skinning in
    /// their vertex stages. By default, only streams with active enhanced
    /// skirt contacts use compute skinning, so all passes see the same fabric.
    ///
    /// Measure before enabling. On an A18 Pro (iPhone 16 Pro Max) it added ~1.6 ms of
    /// GPU time for four avatars, because vertex-stage skinning on a tile-based GPU
    /// overlaps fragment work that a separate compute pass cannot; it is most likely
    /// to pay off when many passes or views re-skin the same vertices. Results can
    /// differ from vertex-stage skinning by a few silhouette pixels (floating-point
    /// contraction differs between the compute and vertex compilers).
    public var enableComputePreSkinning: Bool = false

    /// Opt-in for apps that run other long GPU compute work, such as on-device ML
    /// inference, in the same process. When `true`, morph targets, garment contacts and
    /// ``enableComputePreSkinning`` run in a vertex stage with rasterization disabled
    /// instead of a compute pass.
    ///
    /// A draw that reads a compute pass's output can wait for the other work's current
    /// command buffer to finish, even on a separate command queue, so a 1 ms frame can
    /// take 30 ms whenever an expression moves. The images match the compute path.
    /// Default `false`: without competing compute work the compute path is the better
    /// tested choice. Hair strand skinning still uses compute.
    public var vertexStageDeformation: Bool = false

    /// Opt-in on-disk pipeline persistence. When `true`, ``VRMRenderer``
    /// persists its compiled pipeline states to an `MTLBinaryArchive` and
    /// reloads them on the next launch, eliminating cold first-launch pipeline
    /// compilation. The win is large on mobile GPUs (≈275 ms → ≈9 ms for the
    /// MToon variant set on A18 Pro) and negligible on desktop, where the Metal
    /// driver already caches aggressively. Default `false`.
    ///
    /// The archive auto-invalidates when the bundled shaders change and is
    /// keyed per GPU, so a stale or wrong-device archive is never loaded.
    public var enablePipelineArchive: Bool = false

    /// Directory for the persistent pipeline archive when
    /// ``enablePipelineArchive`` is `true`. `nil` (default) uses the user
    /// caches directory.
    public var pipelineArchiveDirectory: URL? = nil

    /// Performance: when `true` (default), ``VRMRenderer`` builds per-material
    /// MToon fragment-shader variants using Metal function constants. This
    /// dead-strips unused texture samples and alpha-mode branches for each
    /// material. Disable to force the dynamic fallback path that reads feature
    /// flags from the uniform buffer at runtime.
    public var enableMToonFunctionConstants: Bool = true

    /// Opt-in materialization spawn effects (VMK#materialize). When `false`
    /// (default), the materialization block is dead-stripped from every
    /// compiled MToon fragment via function constant — zero register or
    /// instruction cost — and ``VRMRenderer/materialization`` has no visual
    /// effect. Set `true` on the `RendererConfig` value passed into
    /// ``VRMRenderer/init(device:config:)`` (same as ``sampleCount`` /
    /// ``enablePipelineArchive``).
    public var enableMaterialization: Bool = false

    /// Opt-in stylized finish driven by each material's glTF
    /// `pbrMetallicRoughness` factors. Default `false`.
    ///
    /// MToon ignores the glTF metallic/roughness pair (as do UniVRM and
    /// three-vrm), and VRoid/UniVRM exports routinely write the glTF default
    /// `metallicFactor = 1.0` on every material, skin and eyes included.
    /// Enabling the finish on such an avatar puts a metal highlight on its
    /// face, so enable it only for assets whose metallic/roughness values were
    /// authored for this finish (props, armour, leather, or avatars built by a
    /// pipeline that writes them deliberately).
    ///
    /// Set it, like ``hairHighlight`` and ``enableSSAO``, on the configuration
    /// passed to ``VRMRenderer/init(device:config:)`` so the surface-extension
    /// shader code is compiled into this renderer's pipelines.
    public var enableMaterialFinish: Bool = false

    /// Opt-in anisotropic hair highlight. Off by default (existing models are
    /// unchanged). Stylized pipelines opt in with
    /// `HairHighlightConfig(isEnabled: true, ...)`. Seeds
    /// ``VRMRenderer/hairHighlight``; enabling it at init time compiles the
    /// surface-extension shader code into this renderer's pipelines.
    public var hairHighlight: HairHighlightConfig = .disabled

    /// Unified hair rendering, shadow, GPU strand, and physics quality tier.
    /// Defaults to `.off` for strict VRM 1.0 conformance.
    public var hairQuality: VRMHairQuality = .off

    /// Optional custom hair quality profile overriding `hairQuality.profile`.
    public var hairProfile: VRMHairQualityProfile? = nil

    /// Effective hair profile resolved from `hairProfile` or `hairQuality`.
    public var resolvedHairProfile: VRMHairQualityProfile {
        hairProfile ?? hairQuality.profile
    }

    /// True when MASK pipelines should enable hardware alpha-to-coverage (either via
    /// explicit `alphaToCoverageForMASK` or the configured hair quality profile).
    internal var effectiveAlphaToCoverageForMASK: Bool {
        alphaToCoverageForMASK || resolvedHairProfile.enableAlphaToCoverage
    }

    /// Configures hair shading, shadows, GPU strands, alpha-to-coverage, and physics
    /// from a single quality preset.
    public mutating func applyHairQuality(_ quality: VRMHairQuality) {
        self.hairQuality = quality
        let profile = quality.profile
        self.hairProfile = profile
        if profile.enableAlphaToCoverage && sampleCount > 1 {
            self.alphaToCoverageForMASK = true
        }
    }

    /// Opt-in soft contact shadow under the model's footprint. Default `false`
    /// so model sheets keep a clean background.
    public var enableContactShadows: Bool = false

    /// Initial opacity of the contact shadow, clamped to `0...1` when drawn.
    /// Default `0.45`. Seeds ``VRMRenderer/contactShadowOpacity``.
    public var contactShadowOpacity: Float = 0.45

    /// Initial radius multiplier applied to the shadow footprint (the feet for a
    /// humanoid, the mesh bounds otherwise), clamped to at least `0.1`.
    /// Default `1.15`. Seeds ``VRMRenderer/contactShadowScale``.
    public var contactShadowScale: Float = 1.15

    /// Opt-in screen-space crease AO for clothing and hair creases. Default
    /// `false`. This is a derivative-based approximation (no depth prepass or
    /// ray marching), confined to the indirect/ambient term like a glTF
    /// occlusion map.
    public var enableSSAO: Bool = false

    /// Initial crease AO strength, clamped to `0...2` when used. Default `0.6`;
    /// ignored when ``enableSSAO`` is `false`. Seeds ``VRMRenderer/ssaoStrength``.
    public var ssaoStrength: Float = 0.6

    /// Opt-in v1 compatibility flag for legacy English material-name heuristics
    /// (face/eye/body/clothing name-based render ordering, face doubleSided forcing,
    /// skin MASK→OPAQUE demotion, and non-MToon face white-albedo overrides).
    ///
    /// Default `false` (v2.0): uses strict VRM 1.0 / glTF 2.0 spec-driven rendering
    /// (`OPAQUE → MASK → BLEND+ZWrite → BLEND` with per-view transparent Z-sorting
    /// and unmodified authored material properties).
    public var legacyMaterialHeuristics: Bool = false

    /// Whether any opt-in surface extension is enabled, which compiles the
    /// extension code into this renderer's MToon pipelines.
    var surfaceExtensionsEnabled: Bool {
        enableMaterialFinish
            || hairHighlight.isEnabled
            || enableSSAO
            || resolvedHairProfile.shadingTier != .none
            || resolvedHairProfile.enableHairShadow
    }

    /// Whether advanced dual-lobe hair or hair-shadow-receiving shaders are compiled in.
    var advancedHairShadersEnabled: Bool {
        resolvedHairProfile.shadingTier != .none || resolvedHairProfile.enableHairShadow
    }

    /// Creates a renderer configuration. Defaults match the production baseline.
    public init(
        strict: StrictLevel = .off,
        colorPixelFormat: MTLPixelFormat = .bgra8Unorm,
        enableMetalValidation: Bool = true,
        checkCommandBufferErrors: Bool = true,
        minDrawCallsPerFrame: Int = 0,
        maxFrameLuma: Float = 0.95,
        renderFilter: RenderFilter? = nil,
        drawUntil: Int? = nil,
        drawOnlyIndex: Int? = nil,
        testIdentityPalette: Int? = nil,
        sampleCount: Int = 1,
        depthBiasScale: Float = 1.0,
        enableDepthPrepass: Bool = false,
        alphaToCoverageForMASK: Bool = false,
        synchronousSpringBone: Bool = false,
        dualQuaternionSkinning: Bool = false,
        enableComputePreSkinning: Bool = false,
        vertexStageDeformation: Bool = false,
        enablePipelineArchive: Bool = false,
        pipelineArchiveDirectory: URL? = nil,
        enableMToonFunctionConstants: Bool = true,
        enableMaterialization: Bool = false,
        enableMaterialFinish: Bool = false,
        hairHighlight: HairHighlightConfig = .disabled,
        hairQuality: VRMHairQuality = .off,
        hairProfile: VRMHairQualityProfile? = nil,
        enableContactShadows: Bool = false,
        contactShadowOpacity: Float = 0.45,
        contactShadowScale: Float = 1.15,
        enableSSAO: Bool = false,
        ssaoStrength: Float = 0.6,
        legacyMaterialHeuristics: Bool = false
    ) {
        self.strict = strict
        self.colorPixelFormat = colorPixelFormat
        self.enableMetalValidation = enableMetalValidation
        self.checkCommandBufferErrors = checkCommandBufferErrors
        self.minDrawCallsPerFrame = minDrawCallsPerFrame
        self.maxFrameLuma = maxFrameLuma
        self.renderFilter = renderFilter
        self.drawUntil = drawUntil
        self.drawOnlyIndex = drawOnlyIndex
        self.testIdentityPalette = testIdentityPalette
        self.sampleCount = sampleCount
        self.depthBiasScale = depthBiasScale
        self.enableDepthPrepass = enableDepthPrepass
        self.alphaToCoverageForMASK = alphaToCoverageForMASK
        self.synchronousSpringBone = synchronousSpringBone
        self.dualQuaternionSkinning = dualQuaternionSkinning
        self.enableComputePreSkinning = enableComputePreSkinning
        self.vertexStageDeformation = vertexStageDeformation
        self.enablePipelineArchive = enablePipelineArchive
        self.pipelineArchiveDirectory = pipelineArchiveDirectory
        self.enableMToonFunctionConstants = enableMToonFunctionConstants
        self.enableMaterialization = enableMaterialization
        self.enableMaterialFinish = enableMaterialFinish
        self.hairHighlight = hairHighlight
        self.hairQuality = hairQuality
        self.hairProfile = hairProfile
        self.enableContactShadows = enableContactShadows
        self.contactShadowOpacity = contactShadowOpacity
        self.contactShadowScale = contactShadowScale
        self.enableSSAO = enableSSAO
        self.ssaoStrength = ssaoStrength
        self.legacyMaterialHeuristics = legacyMaterialHeuristics
    }
}

// MARK: - Strict Mode Errors

/// Validation failures detected by ``StrictValidator``.
///
/// Cases are grouped by validation surface: pipeline creation, uniform/buffer
/// binding, vertex layout, draw-call shape, frame-level sanity checks, and
/// skinning/morph index ranges. Each case provides enough context for a
/// log-level read (which buffer, which index) without dumping full stack
/// state.
public enum StrictModeError: LocalizedError {
    /// A vertex function with the given name is missing from the shader library.
    case missingVertexFunction(name: String)
    /// A fragment function with the given name is missing from the shader library.
    case missingFragmentFunction(name: String)
    /// A compute function with the given name is missing from the shader library.
    case missingComputeFunction(name: String)
    /// Pipeline-state creation failed for the named pipeline.
    case pipelineCreationFailed(String)
    /// Depth-stencil state creation failed.
    case depthStencilCreationFailed

    /// A uniform struct size differs between Swift and Metal declarations.
    case uniformLayoutMismatch(swift: Int, metal: Int, type: String)
    /// A uniform buffer is smaller than the encoder expects.
    case uniformBufferTooSmall(required: Int, actual: Int)
    /// Two distinct uniforms try to bind to the same buffer index.
    case uniformIndexConflict(index: Int, usage: String)

    /// A resource index falls outside the valid range for its argument table.
    case resourceIndexOutOfBounds(index: Int, max: Int)
    /// A buffer index conflict: an existing binding collides with a new one.
    case bufferIndexConflict(index: Int, existing: String, new: String)
    /// A texture index is already bound and cannot be reused.
    case textureIndexConflict(index: Int)
    /// A sampler index is already bound and cannot be reused.
    case samplerIndexConflict(index: Int)

    /// A vertex attribute has an unexpected Metal format.
    case invalidVertexFormat(attribute: String, expected: String, actual: String)
    /// A vertex buffer is smaller than `vertexCount * stride`.
    case vertexBufferTooSmall(required: Int, actual: Int)
    /// A vertex stride differs from the expected value.
    case vertexStrideInvalid(expected: Int, actual: Int)
    /// A required vertex attribute (e.g. `POSITION`, `NORMAL`) is missing.
    case missingVertexAttribute(name: String)

    /// The frame contained fewer draw calls than ``RendererConfig/minDrawCallsPerFrame`` requires.
    case noDrawCalls(expected: Int)
    /// A primitive's vertex count is zero.
    case zeroVertices(primitive: Int)
    /// A primitive's index count is zero.
    case zeroIndices(primitive: Int)
    /// An index value exceeds the vertex count.
    case invalidIndexRange(max: Int, vertexCount: Int)

    /// The captured frame is uniformly white above the configured luma threshold.
    case frameAllWhite(luma: Float)
    /// The captured frame is uniformly black.
    case frameAllBlack
    /// The command buffer ended in the `.error` state.
    case commandBufferFailed(error: Error?)
    /// Creating a command encoder of the named type failed.
    case encoderCreationFailed(type: String)

    /// A primitive declares skinning but lacks the required `JOINTS_0`/`WEIGHTS_0` data.
    case missingSkinningData
    /// A joint index references a joint outside the skin's joint array.
    case jointIndexOutOfBounds(joint: Int, max: Int)
    /// A skin's joint count differs from the expected value.
    case invalidJointCount(expected: Int, actual: Int)

    /// A morph target index references a target outside the mesh's morph array.
    case morphIndexOutOfBounds(index: Int, max: Int)
    /// A morph buffer's byte length differs from the expected value.
    case morphBufferSizeMismatch(expected: Int, actual: Int)
    /// A morph weight is `NaN`, infinite, or outside `0...1`.
    case morphWeightInvalid(index: Int, weight: Float)

    /// Human-readable description with subsystem prefix and concrete numeric context.
    public var errorDescription: String? {
        switch self {
        case .missingVertexFunction(let name):
            return "❌ [StrictMode] Missing vertex function '\(name)' in shader library"
        case .missingFragmentFunction(let name):
            return "❌ [StrictMode] Missing fragment function '\(name)' in shader library"
        case .missingComputeFunction(let name):
            return "❌ [StrictMode] Missing compute function '\(name)' in shader library"
        case .pipelineCreationFailed(let reason):
            return "❌ [StrictMode] Pipeline state creation failed: \(reason)"
        case .depthStencilCreationFailed:
            return "❌ [StrictMode] Depth stencil state creation failed"

        case .uniformLayoutMismatch(let swift, let metal, let type):
            return "❌ [StrictMode] Uniform struct size mismatch for \(type): Swift=\(swift) bytes, Metal=\(metal) bytes"
        case .uniformBufferTooSmall(let required, let actual):
            return "❌ [StrictMode] Uniform buffer too small: required=\(required), actual=\(actual)"
        case .uniformIndexConflict(let index, let usage):
            return "❌ [StrictMode] Buffer index \(index) conflict: already used for \(usage)"

        case .resourceIndexOutOfBounds(let index, let max):
            return "❌ [StrictMode] Resource index \(index) out of bounds (max: \(max))"
        case .bufferIndexConflict(let index, let existing, let new):
            return "❌ [StrictMode] Buffer index \(index) conflict: existing=\(existing), new=\(new)"
        case .textureIndexConflict(let index):
            return "❌ [StrictMode] Texture index \(index) already in use"
        case .samplerIndexConflict(let index):
            return "❌ [StrictMode] Sampler index \(index) already in use"

        case .invalidVertexFormat(let attribute, let expected, let actual):
            return "❌ [StrictMode] Invalid vertex format for \(attribute): expected=\(expected), actual=\(actual)"
        case .vertexBufferTooSmall(let required, let actual):
            return "❌ [StrictMode] Vertex buffer too small: required=\(required), actual=\(actual)"
        case .vertexStrideInvalid(let expected, let actual):
            return "❌ [StrictMode] Invalid vertex stride: expected=\(expected), actual=\(actual)"
        case .missingVertexAttribute(let name):
            return "❌ [StrictMode] Missing required vertex attribute: \(name)"

        case .noDrawCalls(let expected):
            return "❌ [StrictMode] No draw calls in frame (expected >= \(expected))"
        case .zeroVertices(let primitive):
            return "❌ [StrictMode] Primitive \(primitive) has zero vertices"
        case .zeroIndices(let primitive):
            return "❌ [StrictMode] Primitive \(primitive) has zero indices"
        case .invalidIndexRange(let max, let vertexCount):
            return "❌ [StrictMode] Index \(max) exceeds vertex count \(vertexCount)"

        case .frameAllWhite(let luma):
            return "❌ [StrictMode] Frame is all white (luma=\(luma))"
        case .frameAllBlack:
            return "❌ [StrictMode] Frame is all black"
        case .commandBufferFailed(let error):
            return "❌ [StrictMode] Command buffer failed: \(error?.localizedDescription ?? "unknown")"
        case .encoderCreationFailed(let type):
            return "❌ [StrictMode] Failed to create \(type) encoder"

        case .missingSkinningData:
            return "❌ [StrictMode] Missing skinning data for skinned mesh"
        case .jointIndexOutOfBounds(let joint, let max):
            return "❌ [StrictMode] Joint index \(joint) out of bounds (max: \(max))"
        case .invalidJointCount(let expected, let actual):
            return "❌ [StrictMode] Invalid joint count: expected=\(expected), actual=\(actual)"

        case .morphIndexOutOfBounds(let index, let max):
            return "❌ [StrictMode] Morph target index \(index) out of bounds (max: \(max))"
        case .morphBufferSizeMismatch(let expected, let actual):
            return "❌ [StrictMode] Morph buffer size mismatch: expected=\(expected), actual=\(actual)"
        case .morphWeightInvalid(let index, let weight):
            return "❌ [StrictMode] Invalid morph weight at index \(index): \(weight)"
        }
    }
}

// MARK: - Resource Index Contract

/// Canonical buffer, texture, and sampler indices shared by Swift and Metal code.
///
/// These constants are the single source of truth for argument-table layout.
/// Vertex/fragment indices, spring-bone compute kernel indices, and texture
/// slots are namespaced by comment groups below. Changes here must be
/// mirrored in the corresponding `.metal` shaders.
public struct ResourceIndices: Sendable {
    /// Vertex shader: position-only stream (`VRMPositionVertex`).
    public static let vertexBuffer = 0
    /// Vertex shader: attribute stream (`VRMAttributeVertex`).
    public static let attributeBuffer = 3
    /// Vertex shader: per-frame uniform buffer.
    public static let uniformsBuffer = 1
    /// Vertex shader: morph-target weights buffer.
    public static let morphWeightsBuffer = 4
    /// Vertex shader: morph-position delta buffers (8 slots).
    public static let morphPositionDeltas = 5...12
    /// Vertex shader: morph-normal delta buffers (7 slots; avoids collision with `morphedPositionsBuffer`).
    public static let morphNormalDeltas = 13...19
    /// Vertex shader: morphed-position output from the compute pass.
    public static let morphedPositionsBuffer = 20
    /// Vertex shader: per-draw vertex offset (`uint32`).
    public static let vertexOffsetBuffer = 21
    /// Vertex shader: flag indicating whether `morphedPositionsBuffer` holds valid data.
    public static let hasMorphedPositionsFlag = 22
    /// Vertex shader: joint matrices for skinning, placed high to avoid argument-table collisions.
    public static let jointMatricesBuffer = 25
    /// Vertex shader: per-vertex first-person visibility flags (`uint8`, 0 = visible, 1 = hidden).
    public static let firstPersonHiddenFlagsBuffer = 26

    /// Fragment shader: material uniform buffer.
    public static let materialUniforms = 0
    /// Fragment shader: advanced hair shading, live dye, and head-local shadow uniforms (`HairExtensionUniforms`).
    public static let hairExtensionUniforms = 10

    /// Fragment shader: base color (albedo) texture.
    public static let baseColorTexture = 0
    /// Fragment shader: MToon shade texture.
    public static let shadeTexture = 1
    /// Fragment shader: tangent-space normal map.
    public static let normalTexture = 2
    /// Fragment shader: emissive texture.
    public static let emissiveTexture = 3
    /// Fragment shader: MToon matcap texture.
    public static let matcapTexture = 4
    /// Fragment shader: MToon rim multiply texture.
    public static let rimMultiplyTexture = 5
    /// Fragment shader: MToon outline-width mask (linear R8).
    public static let outlineWidthMultiplyTexture = 6
    /// Fragment shader: MToon UV-animation mask (linear R8).
    public static let uvAnimationMaskTexture = 7
    /// Fragment shader: glTF ambient occlusion texture (R channel).
    public static let occlusionTexture = 8
    /// Fragment shader: per-pixel metallic/roughness finish map (G = roughness, B = metallic).
    public static let finishMapTexture = 9
    /// Fragment shader: head-local orthographic hair shadow depth map (`depth16Unorm`).
    public static let hairShadowMapTexture = 10

    /// Fragment shader: default sampler slot.
    public static let defaultSampler = 0

    // MARK: - SpringBone Compute Shader Buffer Indices

    /// Spring-bone compute: previous-frame bone positions (read/write).
    public static let springBonePosPrev = 0
    /// Spring-bone compute: current-frame bone positions (read/write).
    public static let springBonePosCurr = 1
    /// Center-space Verlet history.
    public static let springBonePreviousTail = 2
    public static let springBoneCurrentTail = 3
    public static let springBoneRotations = 4
    public static let springBoneStepParams = 5
    public static let springBoneChains = 6
    public static let springBoneJoints = 7
    public static let springBoneColliderIndices = 8
    public static let springBoneColliders = 9
}

// MARK: - Strict Mode Validator

/// Validates renderer state across a frame, dispatching ``StrictModeError`` according to ``strict``.
public final class StrictValidator {
    private let config: RendererConfig
    /// Active validation level (seeded from ``RendererConfig/strict`` and updatable at runtime).
    public var strict: StrictLevel
    private var drawCallCount = 0
    private(set) var frameErrors: [StrictModeError] = []

    /// Creates a validator bound to the supplied renderer configuration.
    public init(config: RendererConfig) {
        self.config = config
        self.strict = config.strict
    }

    // MARK: - Error Handling

    /// Routes a validation failure through the configured ``StrictLevel`` (log, warn-and-collect, or throw).
    public func handle(_ error: StrictModeError) throws {
        switch strict {
        case .off:
            // Log only
            vrmLog(error.localizedDescription)
        case .warn:
            // Log and track
            vrmLog("⚠️ [StrictMode.warn] \(error.localizedDescription)")
            frameErrors.append(error)
        case .fail:
            // Fail immediately
            throw error
        }
    }

    /// Resets per-frame counters and the collected-error list. Call at the start of each frame.
    public func beginFrame() {
        drawCallCount = 0
        frameErrors = []
    }

    /// Performs end-of-frame validation (minimum draw-call count, summary logging in `.warn` mode).
    ///
    /// - Parameter requireDrawCalls: Pass `false` for a frame that encodes no render
    ///   pass by design, which skips the ``RendererConfig/minDrawCallsPerFrame`` check.
    public func endFrame(requireDrawCalls: Bool = true) throws {
        if requireDrawCalls && config.minDrawCallsPerFrame > 0 && drawCallCount < config.minDrawCallsPerFrame {
            try handle(.noDrawCalls(expected: config.minDrawCallsPerFrame))
        }

        // In warn mode, report all collected errors
        if strict == .warn && !frameErrors.isEmpty {
            vrmLog("⚠️ [StrictMode] Frame completed with \(frameErrors.count) errors")
        }
    }

    // MARK: - Pipeline Validation

    /// Verifies that a shader function was loaded; raises ``StrictModeError/missingVertexFunction(name:)`` and friends otherwise.
    public func validateFunction(_ function: MTLFunction?, name: String, type: String) throws {
        guard function != nil else {
            switch type {
            case "vertex":
                try handle(.missingVertexFunction(name: name))
            case "fragment":
                try handle(.missingFragmentFunction(name: name))
            case "compute":
                try handle(.missingComputeFunction(name: name))
            default:
                try handle(.pipelineCreationFailed("Unknown function type: \(type)"))
            }
            return
        }
    }

    /// Verifies that a render pipeline state was created; raises ``StrictModeError/pipelineCreationFailed(_:)`` otherwise.
    public func validatePipelineState(_ state: MTLRenderPipelineState?, name: String) throws {
        guard state != nil else {
            try handle(.pipelineCreationFailed(name))
            return
        }
    }

    // MARK: - Uniform Validation

    /// Verifies that a Swift uniform struct matches its Metal counterpart in size.
    public func validateUniformSize(swift: Int, metal: Int, type: String) throws {
        guard swift == metal else {
            try handle(.uniformLayoutMismatch(swift: swift, metal: metal, type: type))
            return
        }
    }

    /// Verifies that a uniform buffer is non-nil and at least `requiredSize` bytes.
    public func validateUniformBuffer(_ buffer: MTLBuffer?, requiredSize: Int) throws {
        guard let buffer = buffer else {
            try handle(.uniformBufferTooSmall(required: requiredSize, actual: 0))
            return
        }

        guard buffer.length >= requiredSize else {
            try handle(.uniformBufferTooSmall(required: requiredSize, actual: buffer.length))
            return
        }
    }

    // MARK: - Draw Call Validation

    /// Records a draw call and raises validation errors for zero-vertex or zero-index primitives.
    public func recordDrawCall(vertexCount: Int, indexCount: Int, primitiveIndex: Int) throws {
        drawCallCount += 1

        if vertexCount == 0 {
            try handle(.zeroVertices(primitive: primitiveIndex))
        }

        if indexCount == 0 {
            try handle(.zeroIndices(primitive: primitiveIndex))
        }
    }

    // MARK: - Command Buffer Validation

    /// Checks that a completed command buffer is not in the `.error` state.
    public func validateCommandBuffer(_ buffer: MTLCommandBuffer) throws {
        guard config.checkCommandBufferErrors else { return }

        if buffer.status == .error {
            try handle(.commandBufferFailed(error: buffer.error))
        }
    }

    // MARK: - Vertex Format Validation

    /// Verifies a vertex attribute's Metal format matches the expected value.
    public func validateVertexFormat(attribute: String, expected: MTLVertexFormat, actual: MTLVertexFormat) throws {
        guard expected == actual else {
            try handle(.invalidVertexFormat(
                attribute: attribute,
                expected: String(describing: expected),
                actual: String(describing: actual)
            ))
            return
        }
    }

    /// Verifies that a vertex buffer is non-nil and at least `vertexCount * stride` bytes.
    public func validateVertexBuffer(_ buffer: MTLBuffer?, vertexCount: Int, stride: Int) throws {
        let requiredSize = vertexCount * stride

        guard let buffer = buffer else {
            try handle(.vertexBufferTooSmall(required: requiredSize, actual: 0))
            return
        }

        guard buffer.length >= requiredSize else {
            try handle(.vertexBufferTooSmall(required: requiredSize, actual: buffer.length))
            return
        }
    }
}

// MARK: - Metal Size Constants

/// Byte sizes of key Metal shader structs, used by ``StrictValidator`` to detect layout drift.
///
/// Any change to a corresponding Metal struct must be mirrored here or the
/// validator will raise ``StrictModeError/uniformLayoutMismatch(swift:metal:type:)``.
public struct MetalSizeConstants {
    /// Byte size of the Metal `Uniforms` struct; kept in sync with the
    /// `struct Uniforms` definitions in `Shaders/MToonShader.metal` and
    /// `Shaders/SkinnedShader.metal`.
    /// Validated at runtime by the strict-mode `uniformLayoutMismatch` check.
    public static let uniformsSize = 496

    /// Byte size of the Metal `MToonMaterial` struct (35 blocks × 16 bytes).
    /// Blocks 15 and 16 carry the opt-in hair band / crease AO and the
    /// outline minimum-width parameters; blocks 17-34 carry the per-texture
    /// `KHR_texture_transform` rows.
    public static let mtoonMaterialSize = 592

    /// Byte size of the Metal `Vertex` struct.
    public static let vertexSize = 44

    /// Byte size of the Metal `SkinnedVertex` struct.
    public static let skinnedVertexSize = 60
}
