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
import QuartzCore  // For CACurrentMediaTime

/// VRM 1.0 spec per-frame update order: LookAt → Expression → Constraint → SpringBone
///
/// VRMMetalKit distributes this across two sites:
/// - Expression weights are aggregated by `VRMExpressionController` (set by the user or `AnimationPlayer`).
/// - `AnimationPlayer.update` applies node animation, solves constraints (step 4), then propagates
///   world transforms (step 5).
/// - `VRMRenderer.drawCore` runs SpringBone GPU simulation, then applies LookAt to eye-bone rotations.
///
/// The split is correct: LookAt writes only to eye-bone rotations, which are independent of
/// the spring-physics bones read by SpringBone. SpringBone reads skeletal nodes that are not
/// driven by LookAt, so running SpringBone before LookAt within `drawCore` does not violate
/// the per-frame contract.

/// The Metal-backed avatar renderer: encodes a complete VRM frame (skinning, morphs, physics, MToon shading, outlines).
///
/// ## Discussion
/// `VRMRenderer` owns the per-instance render state for one avatar (or one
/// avatar slot): the pipeline-state handles vended by ``VRMPipelineCache``,
/// the triple-buffered uniform ring, the morph-target compute system, the
/// spring-bone compute system, and the cached render-item list.
///
/// ### Per-frame call sequence
/// A typical host integration looks like:
/// ```swift
/// let renderer = VRMRenderer(device: device)             // construct once
/// renderer.loadModel(model)                              // when the model changes
/// renderer.enableSpringBone = true                       // optional physics
///
/// // Each frame, from MTKViewDelegate.draw(in:):
/// renderer.viewMatrix = view
/// renderer.projectionMatrix = renderer.makeProjectionMatrix(aspectRatio: aspect)
/// renderer.draw(in: view, commandBuffer: cb, renderPassDescriptor: rpd)
/// ```
/// During ``draw(in:commandBuffer:renderPassDescriptor:)`` the renderer:
/// 1. Acquires the model's internal lock and runs the morph-compute pass.
/// 2. Runs the spring-bone GPU substeps (when ``enableSpringBone`` is on).
/// 3. Applies look-at to eye bones.
/// 4. Encodes the opaque, masked, and blended draw lists in render-queue order, then the MToon outline pass.
///
/// ### Triple-buffered uniforms
/// The renderer keeps three `MTLBuffer` copies of its per-frame uniforms and
/// cycles through them under a `DispatchSemaphore`, so CPU-side uniform
/// updates never stall on the GPU finishing the previous frame.
///
/// ### Pipeline cache
/// Every pipeline state is created via ``VRMPipelineCache/shared``. Re-creating
/// a `VRMRenderer` in the same process after the first one has loaded is
/// effectively free — the cache returns the same compiled pipelines.
///
/// ### Strict mode
/// `RendererConfig(strict:)` controls how the renderer responds to invalid
/// draw calls and resource bindings. ``StrictLevel/off`` (the production
/// default) logs only; ``StrictLevel/warn`` annotates frames with a summary;
/// ``StrictLevel/fail`` throws ``StrictModeError`` on the first violation.
/// See ``RendererConfig`` and ``StrictValidator`` for the validator surface.
///
/// ### MSAA
/// Set ``RendererConfig/sampleCount`` to `4` (or higher, device-permitting)
/// to enable MSAA. Materials with `alphaMode == "MASK"` automatically pick up
/// alpha-to-coverage when MSAA is active, smoothly fading cutout edges.
///
/// ## Thread Safety
/// Marked `@unchecked Sendable` so the renderer can be stored in `Sendable`
/// contexts (e.g., captured by `Task`), while ``draw(in:commandBuffer:renderPassDescriptor:)``
/// is pinned to `@MainActor`. ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)``
/// and ``encodeCompositorViews(commandBuffer:views:)`` are the off-thread
/// headless and compositor entry points.
///
/// Whichever entry point a host picks, exactly one of them drives a given
/// renderer instance, from one thread. They all funnel into the same
/// unsynchronized per-frame state — the inflight ring, the uniform-buffer
/// index, ``viewMatrix``/``projectionMatrix``, the compositor deferral flags,
/// ``springBoneSleepThreshold``, ``springBoneSleepDelayFrames`` —
/// so mixing them (a `@MainActor` preview calling `draw(in:)` while a
/// CompositorServices thread calls `encodeCompositorViews` on the same object)
/// interleaves those writes mid-frame. Two render loops means two renderers.
///
/// Animation updates running concurrently on the same
/// ``VRMModel`` from a background actor remain safe because the renderer
/// cooperates with the model's internal `NSLock` (the same lock
/// ``AnimationPlayer`` acquires), so the scene graph stays consistent during
/// command encoding.
///
/// ```swift
/// // SAFE: animation on a background thread
/// DispatchQueue.global().async {
///     animationPlayer.update(deltaTime: dt, model: model)
/// }
///
/// // SAFE: rendering on the main thread concurrently
/// renderer.draw(in: view, commandBuffer: cb, renderPassDescriptor: rpd)
/// ```
public final class VRMRenderer: NSObject, @unchecked Sendable {
    // OPTIMIZATION: Numeric key for morph buffer dictionary (avoids string interpolation)
    typealias MorphKey = ObjectIdentifier

    // Helper wrapper to capture Metal buffers in @Sendable closures
    private final class SendableMTLBuffer: @unchecked Sendable {
        let buffer: MTLBuffer
        init(_ buffer: MTLBuffer) { self.buffer = buffer }
    }
    // Metal resources
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    // Pipeline states for different alpha modes (non-skinned)
    var opaquePipelineState: MTLRenderPipelineState?     // OPAQUE/MASK (no blending)
    var blendPipelineState: MTLRenderPipelineState?      // BLEND (blending enabled)
    private var _wireframePipelineState: MTLRenderPipelineState?  // WIREFRAME (debug mode, lazy)
    var wireframePipelineState: MTLRenderPipelineState? {
        get { ensureWireframePipelineState() }
        set { _wireframePipelineState = newValue }
    }

    // Pipeline states for different alpha modes (skinned)
    var skinnedOpaquePipelineState: MTLRenderPipelineState?  // OPAQUE/MASK (no blending)
    var skinnedBlendPipelineState: MTLRenderPipelineState?   // BLEND (blending enabled)

    // Pipeline states for alpha-to-coverage (MASK materials with MSAA; built lazily unless MSAA+A2C is configured)
    private var _maskAlphaToCoveragePipelineState: MTLRenderPipelineState?      // Non-skinned
    private var _skinnedMaskAlphaToCoveragePipelineState: MTLRenderPipelineState? // Skinned
    var maskAlphaToCoveragePipelineState: MTLRenderPipelineState? {
        get { ensureMaskAlphaToCoveragePipelineState(skinned: false) }
        set { _maskAlphaToCoveragePipelineState = newValue }
    }
    var skinnedMaskAlphaToCoveragePipelineState: MTLRenderPipelineState? {
        get { ensureMaskAlphaToCoveragePipelineState(skinned: true) }
        set { _skinnedMaskAlphaToCoveragePipelineState = newValue }
    }
    var hasCompiledMaskA2CPipeline: Bool { _maskAlphaToCoveragePipelineState != nil }
    var hasCompiledSkinnedMaskA2CPipeline: Bool { _skinnedMaskAlphaToCoveragePipelineState != nil }
    var hasCompiledWireframePipeline: Bool { _wireframePipelineState != nil }
    var cachedWireframePipelineState: MTLRenderPipelineState? {
        get { _wireframePipelineState }
        set { _wireframePipelineState = newValue }
    }
    var cachedMaskAlphaToCoveragePipelineState: MTLRenderPipelineState? {
        get { _maskAlphaToCoveragePipelineState }
        set { _maskAlphaToCoveragePipelineState = newValue }
    }
    var cachedSkinnedMaskAlphaToCoveragePipelineState: MTLRenderPipelineState? {
        get { _skinnedMaskAlphaToCoveragePipelineState }
        set { _skinnedMaskAlphaToCoveragePipelineState = newValue }
    }
    
    // Multisample texture for MSAA render targets
    var multisampleTexture: MTLTexture?
    
    /// Returns true if multisampling is enabled (sampleCount > 1)
    var usesMultisampling: Bool { config.sampleCount > 1 }
    
    // MARK: - Depth Bias
    
    /// Calculator for material-specific depth bias values
    ///
    /// Depth bias resolves true Z-fighting between coplanar surfaces
    /// by pushing fragments toward the camera in depth buffer space.
    public lazy var depthBiasCalculator: DepthBiasCalculator = {
        DepthBiasCalculator(scale: depthBiasScale)
    }()

    // MARK: - Configuration

    /// Immutable init-time renderer configuration (pixel format, MSAA, pipeline feature flags).
    public let config: RendererConfig

    /// Runtime strict-mode validation level (seeded from ``RendererConfig/strict``).
    /// Use `.warn` during development to catch issues, `.off` in production for performance.
    public var strict: StrictLevel {
        didSet {
            strictValidator?.strict = strict
        }
    }

    /// Runtime debug filter restricting rendering to a single mesh, material, or primitive
    /// (seeded from ``RendererConfig/renderFilter``).
    public var renderFilter: RenderFilter?

    /// Debug: render only draw calls `0...N` from the sorted draw list (seeded from ``RendererConfig/drawUntil``).
    public var drawUntil: Int?

    /// Debug: render only draw call `K` from the sorted draw list (seeded from ``RendererConfig/drawOnlyIndex``).
    public var drawOnlyIndex: Int?

    /// Debug: replace the palette of skin index `i` with identity matrices (seeded from ``RendererConfig/testIdentityPalette``).
    public var testIdentityPalette: Int? {
        didSet {
            skinningSystem?.testIdentityPalette = testIdentityPalette
        }
    }

    /// Global multiplier for per-material depth bias (seeded from ``RendererConfig/depthBiasScale``).
    public var depthBiasScale: Float {
        didSet {
            if depthBiasScale != oldValue {
                depthBiasCalculator = DepthBiasCalculator(scale: depthBiasScale)
            }
        }
    }

    /// Runtime anisotropic hair highlight parameters (seeded from ``RendererConfig/hairHighlight``).
    ///
    /// - Note: Enabling hair highlights requires ``RendererConfig/hairHighlight`` (or another
    ///   surface extension) to be enabled at init time so the surface-extension shader code is
    ///   compiled into this renderer's MToon pipelines; otherwise runtime edits have no visual effect.
    public var hairHighlight: HairHighlightConfig

    /// Unified hair quality tier scaling shading, shadows, GPU strands, and SpringBone physics.
    /// Changing this property updates ``hairProfile``, shadows, strand density, hair SpringBone caps,
    /// and physics decimation immediately.
    ///
    /// - Note: Advanced hair shaders and hardware MASK alpha-to-coverage require configuring
    ///   ``RendererConfig/hairQuality`` (or calling ``RendererConfig/applyHairQuality(_:)``)
    ///   before initializing the renderer so the corresponding Metal pipelines are compiled.
    public var hairQuality: VRMHairQuality {
        didSet {
            if hairQuality != oldValue {
                hairProfile = hairQuality.profile
            }
        }
    }

    /// Detailed active hair quality profile (seeded from ``RendererConfig/resolvedHairProfile``).
    public var hairProfile: VRMHairQualityProfile {
        didSet {
            if hairProfile != oldValue {
                applyHairProfileRuntimeSettings()
            }
        }
    }

    /// True when the active GPU supports Metal 4 object + mesh shaders for Ultra GPU strand hair.
    public var supportsMeshShaderHairStrands: Bool {
        ensureHairStrandSystemIfNeeded()?.isMeshShaderSupported ?? false
    }

    internal var forceDisableMeshShaderStrands: Bool = false {
        didSet {
            if forceDisableMeshShaderStrands != oldValue {
                hairStrandSystem = nil
            }
        }
    }

    internal var uploadedHairStrandInstanceCount: Int {
        hairStrandSystem?.uploadedInstanceCount ?? 0
    }

    internal private(set) var lastEncodedHairStrandCount: Int = 0

    /// Runtime opacity of the ground contact shadow, clamped to `0...1` when drawn
    /// (seeded from ``RendererConfig/contactShadowOpacity``). Takes effect when
    /// ``RendererConfig/enableContactShadows`` is `true`.
    public var contactShadowOpacity: Float

    /// Runtime radius multiplier applied to the contact shadow footprint, clamped to at least `0.1`
    /// (seeded from ``RendererConfig/contactShadowScale``). Takes effect when
    /// ``RendererConfig/enableContactShadows`` is `true`.
    public var contactShadowScale: Float

    /// Runtime screen-space crease AO strength, clamped to `0...2` when drawn
    /// (seeded from ``RendererConfig/ssaoStrength``). Takes effect when
    /// ``RendererConfig/enableSSAO`` is `true`.
    public var ssaoStrength: Float

    var strictValidator: StrictValidator?

    /// The VRM model to render. Set via `loadModel(_:)`.
    public var model: VRMModel?

    // MARK: - Camera Mode (First-Person / Third-Person)

    /// Camera perspective mode for VRM first-person rendering.
    ///
    /// Set to `.firstPerson` when rendering from the avatar's head perspective (e.g., in VR).
    /// Head-skinned vertices and `firstPersonOnly` meshes are culled in first-person mode.
    /// Third-person (the default) renders all meshes according to their annotation.
    public enum VRMCameraMode {
        /// Standard third-person view. All geometry renders normally. (Default)
        case thirdPerson
        /// First-person view from inside the avatar's head. Head-skinned vertices
        /// and `thirdPersonOnly` meshes are hidden; `firstPersonOnly` meshes are shown.
        case firstPerson
    }

    /// The current camera perspective mode. Defaults to `.thirdPerson`.
    ///
    /// Changing this property invalidates the render item cache so the new visibility
    /// rules take effect on the next frame.
    public var cameraMode: VRMCameraMode = .thirdPerson {
        didSet {
            if cameraMode != oldValue {
                cacheNeedsRebuild = true
            }
        }
    }

    // MARK: - Debug Options

    /// Debug UV visualization mode.
    /// - 0: Off (normal rendering)
    /// - 1: UV gradient visualization
    /// - 2: Base color texture presence (red=missing, green=present)
    /// - 3: Base color factor only
    public var debugUVs: Int32 = 0

    /// Enable wireframe rendering mode for debugging geometry.
    public var debugWireframe: Bool = false

    // MARK: - 2.5D Rendering Mode

    /// Light normalization mode for multi-light setups
    public enum LightNormalizationMode {
        case automatic              // Auto-normalize when total intensity > 1.0 (default)
        case disabled               // No normalization (naive additive, for testing)
        case manual(Float)          // Custom normalization factor
        /// Treat per-light `intensity` as **pre-π-absorbed radiance** — the
        /// convention used by UniVRM Built-in RP (`_LightColor0` already
        /// includes the Lambert /π) and three-vrm's adapter (which scales
        /// authored intensity by π before passing to the shader).
        ///
        /// Sets `uniforms.lightNormalizationFactor = π`, cancelling the
        /// shader's internal `BRDF_LAMBERT_NORM = 1/π` so a caller passing
        /// `intensity: 1.0` produces spec-matching brightness against the
        /// vrm-conformance corpus (see [issue #213](https://github.com/arkavo-org/VRMMetalKit/issues/213)).
        case radiometric
    }

    /// Current light normalization mode
    public var lightNormalizationMode: LightNormalizationMode = .automatic

    /// Stored light directions (world-space, shader negates for NdotL calculation)
    /// VRM models face -Z after rotation. For front lighting, use positive Z direction.
    private var storedLightDirections: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) = (
        SIMD3<Float>(0.2, 0.3, 0.9),   // Key light: front with slight right/above
        SIMD3<Float>(-0.3, 0.1, 0.9),  // Fill light: front-left
        SIMD3<Float>(0.0, -0.5, -0.85) // Rim light: from behind/above
    )

    /// Orthographic camera height in world units
    public var orthoSize: Float = 1.7 {
        didSet {
            if orthoSize <= 0 {
                vrmLog("[VRMRenderer] Warning: orthoSize must be positive, clamping \(orthoSize) to 0.1")
                orthoSize = max(0.1, orthoSize)
            }
        }
    }

    /// Explicit multiplier on the authored outline width, where `1.0` means
    /// "use the material exactly as authored" and `0` disables outlines.
    public var outlineScale: Float = 1.0 {
        didSet {
            if outlineScale < 0 {
                vrmLog("[VRMRenderer] Warning: outlineScale cannot be negative, clamping \(outlineScale) to 0")
                outlineScale = max(0, outlineScale)
            }
        }
    }

    /// Minimum rendered outline width in device pixels.
    ///
    /// VRoid-typical world-mode widths are a fraction of a millimetre, so at
    /// full-body distances they project to under a pixel. When this is greater
    /// than zero, every hull vertex whose authored width projects thinner than
    /// this many pixels is extruded in screen space by this width instead. The
    /// floor is scaled by the material's `outlineWidthMultiplyTexture`, and a
    /// zero authored width never gains a line. Where the floor applies,
    /// ``outlineScale`` has no visible effect.
    ///
    /// `0` (the default) draws the authored width only. A value of `1.0...2.0`
    /// is a good starting point for 512–1024 px sheets.
    public var outlineMinimumPixels: Float = 0.0 {
        didSet {
            if outlineMinimumPixels < 0 {
                vrmLog("[VRMRenderer] Warning: outlineMinimumPixels cannot be negative, clamping \(outlineMinimumPixels) to 0")
                outlineMinimumPixels = max(0, outlineMinimumPixels)
            }
        }
    }

    /// Authored-width multiplier applied to every MToon outline (`1.0` by default).
    var effectiveOutlineWidthScale: Float {
        outlineScale
    }

    /// Global outline color override (RGB). When non-zero, overrides per-material outline colors.
    /// Expression-driven overrides take precedence over this value.
    public var outlineColor: SIMD3<Float> = SIMD3<Float>(0, 0, 0)

    /// Use orthographic projection instead of perspective
    public var useOrthographic: Bool = false

    /// Field of view in degrees (for perspective projection)
    public var fovDegrees: Float = 60.0 {
        didSet {
            if fovDegrees <= 0 || fovDegrees >= 180 {
                let clampedValue = max(1.0, min(179.0, fovDegrees))
                vrmLog("[VRMRenderer] Warning: fovDegrees \(fovDegrees) out of range (0, 180), clamped to \(clampedValue)")
                fovDegrees = clampedValue
            }
        }
    }

    /// Calculate projection matrix based on useOrthographic flag
    /// - Parameter aspectRatio: Viewport aspect ratio (width / height)
    /// - Returns: Projection matrix for current settings
    public func makeProjectionMatrix(aspectRatio: Float) -> matrix_float4x4 {
        // Validate aspect ratio
        guard aspectRatio > 0 && aspectRatio.isFinite else {
            vrmLog("[VRMRenderer] Warning: Invalid aspectRatio \(aspectRatio), using default 1.0")
            return makeProjectionMatrix(aspectRatio: 1.0)
        }

        if useOrthographic {
            let halfHeight = orthoSize / 2.0
            let halfWidth = halfHeight * aspectRatio
            let width = halfWidth * 2.0
            let height = halfHeight * 2.0
            let nearZ: Float = 0.1
            let farZ: Float = 100.0
            let depth = farZ - nearZ
            // Metal's standard clip range, NDC Z in [0, 1]: nearZ -> 0, farZ -> 1.
            // Eye-space z is NEGATIVE here, matching the perspective branch below
            // (right-handed, camera looking down -Z), so the z row is
            // ndc_z = (-z_eye - nearZ) / depth. Reverse-Z is the separate opt-in
            // `useReverseZ`, which flips the depth-compare functions, not this matrix.
            return matrix_float4x4(columns: (
                SIMD4<Float>(2.0 / width, 0, 0, 0),
                SIMD4<Float>(0, 2.0 / height, 0, 0),
                SIMD4<Float>(0, 0, -1.0 / depth, 0),
                SIMD4<Float>(0, 0, -nearZ / depth, 1)
            ))
        } else {
            // Convert FOV from degrees to radians
            let fovy = fovDegrees * Float.pi / 180.0
            let ys = 1.0 / tan(fovy * 0.5)
            let xs = ys / aspectRatio
            let nearZ: Float = 0.1
            let farZ: Float = 100.0
            let zs = farZ / (nearZ - farZ)
            return matrix_float4x4(columns: (
                SIMD4<Float>(xs, 0, 0, 0),
                SIMD4<Float>(0, ys, 0, 0),
                SIMD4<Float>(0, 0, zs, -1),
                SIMD4<Float>(0, 0, zs * nearZ, 0)
            ))
        }
    }

    // MARK: - Lighting API

    /// Set a light source (0 = key, 1 = fill, 2 = rim/back)
    /// - Parameters:
    ///   - index: Light index (0-2)
    ///   - direction: Light direction in world space (will be normalized)
    ///   - color: Light color (RGB, typically 0-1 range)
    ///   - intensity: Light intensity multiplier (default 1.0)
    public func setLight(
        _ index: Int,
        direction: SIMD3<Float>,
        color: SIMD3<Float>,
        intensity: Float = 1.0
    ) {
        // Validate direction vector
        var normalizedDir = direction
        let length = simd_length(direction)
        if length < 0.0001 {
            vrmLog("[VRMRenderer] Warning: Light \(index) direction near zero, using default (0,1,0)")
            normalizedDir = SIMD3<Float>(0, 1, 0)
        } else {
            normalizedDir = simd_normalize(direction)
        }

        let finalColor = color * intensity

        // Store directions separately - they'll be transformed by camera each frame
        // Also update uniforms directly so values are accessible immediately
        switch index {
        case 0:
            storedLightDirections.0 = normalizedDir
            uniforms.lightDirection = normalizedDir
            uniforms.lightColor = finalColor
        case 1:
            storedLightDirections.1 = normalizedDir
            uniforms.light1Direction = normalizedDir
            uniforms.light1Color = finalColor
        case 2:
            storedLightDirections.2 = normalizedDir
            uniforms.light2Direction = normalizedDir
            uniforms.light2Color = finalColor
        default:
            vrmLog("[VRMRenderer] Warning: Invalid light index \(index), must be 0-2")
        }
    }

    /// Disable a light source by setting its color to black
    /// - Parameter index: Light index (0-2)
    public func disableLight(_ index: Int) {
        setLight(index, direction: SIMD3<Float>(0, 1, 0), color: SIMD3<Float>(0, 0, 0))
    }

    /// Configure classic 3-point lighting setup for VTuber/character rendering.
    ///
    /// Auto-invoked from `init` (see #147). To replace it with a single-key setup,
    /// call `disableLight(1)` and `disableLight(2)` after init — calling
    /// `setLight(0, …)` alone overrides only the key light and leaves the
    /// auto-configured fill (light 1) and rim (light 2) in place.
    ///
    /// - Parameters:
    ///   - keyIntensity: Key light intensity (default 1.0)
    ///   - fillIntensity: Fill light intensity (default 0.5)
    ///   - rimIntensity: Rim light intensity (default 0.3)
    public func setup3PointLighting(
        keyIntensity: Float = 1.0,
        fillIntensity: Float = 0.5,
        rimIntensity: Float = 0.3
    ) {
        // VRM models face +Z. Light direction points FROM light TO scene.
        // Shader negates direction: NdotL = dot(normal, -lightDir)
        // So lightDir with negative Z = light from front

        // Key light: front-right-slightly-above (anime-style soft lighting)
        setLight(0,
                 direction: SIMD3<Float>(0.3, -0.2, -0.9),
                 color: SIMD3<Float>(1.0, 0.98, 0.95),
                 intensity: keyIntensity)

        // Fill light: front-left at eye level (softer, slightly cool)
        setLight(1,
                 direction: SIMD3<Float>(-0.4, -0.1, -0.9),
                 color: SIMD3<Float>(0.85, 0.88, 0.95),
                 intensity: fillIntensity)

        // Rim/back light: behind and above (edge highlight)
        setLight(2,
                 direction: SIMD3<Float>(0.0, -0.5, 0.85),
                 color: SIMD3<Float>(0.9, 0.95, 1.0),
                 intensity: rimIntensity)
    }

    /// Configure the brighter toon-lighting preset used by the `VRMRender`
    /// sample CLI.
    ///
    /// This is an application lighting preset, not an MToon shader semantic:
    /// it keeps character renders readable while preserving VRM 1.0's raw-NdotL
    /// ramp path in the production shader. Uses `.radiometric` normalization
    /// (vrm-conformance #213) so the convention matches UniVRM Built-in RP +
    /// three-vrm; the per-light intensities are rescaled by the previous
    /// `1.25 / π` factor to preserve the prior visual output exactly.
    public func setupBrightToonLighting() {
        setLight(0,
                 direction: SIMD3<Float>(-0.2, 0.5, -0.85),
                 color: SIMD3<Float>(1.0, 1.0, 1.0),
                 intensity: 0.7162)
        setLight(1,
                 direction: SIMD3<Float>(0.35, 0.05, -0.9),
                 color: SIMD3<Float>(0.95, 0.96, 1.0),
                 intensity: 0.1393)
        setLight(2,
                 direction: SIMD3<Float>(0.0, 0.2, 1.0),
                 color: SIMD3<Float>(1.0, 1.0, 1.0),
                 intensity: 0.1790)
        setAmbientColor(SIMD3<Float>(0.14, 0.14, 0.14))
        setLightNormalizationMode(.radiometric)
    }

    /// Set ambient light color
    ///
    /// The ambient is the same from every direction; this replaces any
    /// ``setHemisphereAmbient(sky:ground:)``.
    /// - Parameter color: Ambient light color (RGB, will be clamped to 0-1 range)
    public func setAmbientColor(_ color: SIMD3<Float>) {
        uniforms.ambientColor = simd_clamp(color, SIMD3<Float>(repeating: 0.0), SIMD3<Float>(repeating: 1.0))
    }

    /// Set a hemisphere ambient light, the MToon `rawGi(n)` source.
    ///
    /// Surfaces facing world +Y receive `sky`, surfaces facing -Y receive
    /// `ground`, and others blend between them by the normal's Y component
    /// (as three.js `HemisphereLight` does). Each MToon material's
    /// ``VRMMToonMaterial/giEqualizationFactor`` then mixes that toward the
    /// up/down average, `(sky + ground) / 2`, as MToon 1.0 §GI Equalization
    /// defines; at the default `0.9` the ambient is mostly uniform.
    /// ``setAmbientColor(_:)`` sets both to one colour.
    /// - Parameters:
    ///   - sky: Ambient colour from above (RGB, clamped to 0-1).
    ///   - ground: Ambient colour from below (RGB, clamped to 0-1).
    public func setHemisphereAmbient(sky: SIMD3<Float>, ground: SIMD3<Float>) {
        let zero = SIMD3<Float>(repeating: 0.0)
        let one = SIMD3<Float>(repeating: 1.0)
        uniforms.ambientColor = simd_clamp(sky, zero, one)
        uniforms.groundAmbientColor = simd_clamp(ground, zero, one)
    }

    /// Set light normalization mode for multi-light setups
    /// - Parameter mode: Normalization mode (.automatic, .disabled, .manual(factor), or .radiometric)
    ///
    /// # Modes:
    /// - `.automatic`: Normalize when total light intensity > 1.0 (prevents over-brightness)
    /// - `.disabled`: No normalization (naive additive accumulation, for testing)
    /// - `.manual(factor)`: Custom normalization factor (for artistic control)
    /// - `.radiometric`: Sets the factor to π. Cancels the shader's internal
    ///   `BRDF_LAMBERT_NORM = 1/π` so an authored `intensity: 1.0` produces
    ///   brightness matching UniVRM Built-in RP and three-vrm against the
    ///   vrm-conformance corpus (see issue #213).
    public func setLightNormalizationMode(_ mode: LightNormalizationMode) {
        lightNormalizationMode = mode
    }

    /// 1×1 white (G=1) so merged-outline vertex shaders can always bind
    /// `texture(0)` even when the material has no multiply map.
    private var outlineWidthFallbackTexture: MTLTexture?

    // Pipeline states for MToon outline rendering
    var mtoonOutlinePipelineState: MTLRenderPipelineState?
    var mtoonSkinnedOutlinePipelineState: MTLRenderPipelineState?

    /// Depth-only prepass pipelines (position[+joints/weights] vertex, no fragment).
    /// Used when ``RendererConfig/enableDepthPrepass`` is set.
    var depthPrepassPipelineState: MTLRenderPipelineState?
    var skinnedDepthPrepassPipelineState: MTLRenderPipelineState?
    var skinnedDeformPipelineState: MTLComputePipelineState?

    /// Optional sprite cache used by hybrid multi-character rendering. Auto-instantiated in ``init(device:config:)``.
    /// See ``SpriteCacheSystem``.
    public var spriteCacheSystem: SpriteCacheSystem?

    /// Controls how ``VRMRenderer`` cooperates with ``spriteCacheSystem`` and ``prioritySystem``.
    public enum DetailLevel {
        /// Always render the full 3D avatar; the sprite cache is never consulted.
        case full3D
        /// Use a cached sprite for this character when one exists, otherwise fall back to 3D.
        case cachedSprite
        /// Let ``prioritySystem`` decide per character (main speaker = 3D, background = cached sprite).
        case hybrid
    }

    /// Detail level used when drawing this renderer's avatar. Defaults to ``DetailLevel/full3D``.
    public var detailLevel: DetailLevel = .full3D

    /// Optional priority system that classifies characters as main speaker / listener / background for hybrid rendering.
    public var prioritySystem: CharacterPrioritySystem?

    // Sprite rendering pipeline
    var spritePipelineState: MTLRenderPipelineState?
    var spriteVertexBuffer: MTLBuffer?
    var spriteIndexBuffer: MTLBuffer?
    let spriteIndexCount: Int = 6

    /// Lazily-built radial falloff texture for the opt-in contact shadow.
    var contactShadowTexture: MTLTexture?
    /// Contact-shadow mesh bounds for the most recently drawn model + topology revision.
    private var contactShadowMeshCache: (model: ObjectIdentifier, topologyRevision: UInt64, entries: [ContactShadowMeshEntry])?
    /// Per-material hair-band opt-in for the current model and config.
    private var hairHighlightMaterials: Set<ObjectIdentifier> = []
    private var hairHighlightMaterialsKey: (model: ObjectIdentifier, topologyRevision: UInt64, config: HairHighlightConfig)?
    private var advancedHairMaterials: Set<ObjectIdentifier> = []
    private var hairShadowReceiverMaterials: Set<ObjectIdentifier> = []
    private var hairProfileMaterialsKey: (model: ObjectIdentifier, topologyRevision: UInt64, profile: VRMHairQualityProfile)?
    private var hairShadowPass: VRMHairShadowPass?
    private var hairStrandSystem: VRMHairStrandSystem?

    // Revision-driven model synchronization state
    private var syncedModelID: ObjectIdentifier?
    private var lastTopologyRevision: UInt64 = 0
    private var lastMaterialRevision: UInt64 = 0
    private var lastGeometryRevision: UInt64 = 0
    private var lastSkinLayoutRevision: UInt64 = 0
    private var lastSkinContentRevision: UInt64 = 0
    private var lastPhysicsRevision: UInt64 = 0
    private var lastLegacyHeuristicsFlag: Bool = false

    // Skinning
    private var skinningSystem: VRMSkinningSystem?

    /// Morph-target compute system used to evaluate blend shapes on the GPU. Auto-created in ``init(device:config:)``.
    public var morphTargetSystem: VRMMorphTargetSystem?
    /// Expression controller responsible for aggregating per-expression weights into morph weights.
    /// Auto-created in ``init(device:config:)``.
    ///
    /// Reassigning this drops the cached morph output. The fingerprint that
    /// gates that cache is computed from the controller's weights, so a new
    /// controller with coincidentally equal weights would otherwise be handed
    /// buffers built for the old one's expression set.
    public var expressionController: VRMExpressionController? {
        didSet {
            morphedBuffers.removeAll(keepingCapacity: true)
            lastMorphWeightsFingerprint = nil
        }
    }

    /// Look-at controller that drives eye-bone rotations to track a world-space target. Auto-created in ``init(device:config:)``.
    public var lookAtController: VRMLookAtController?

    /// Sets a preset expression's weight, e.g. `renderer.setExpression(.happy, weight: 1.0)`.
    ///
    /// Thin convenience over ``expressionController`` so callers don't thread
    /// `?.` through the optional controller. Weight is clamped to `[0, 1]`; the
    /// change is applied on the next ``draw(in:commandBuffer:renderPassDescriptor:)``.
    /// No-op if the controller is unavailable. Call on the main thread.
    public func setExpression(_ preset: VRMExpressionPreset, weight: Float) {
        expressionController?.setExpressionWeight(preset, weight: weight)
    }

    /// Sets a registered custom expression's weight by name. No-op if the name
    /// was never registered (or the controller is unavailable). Call on the main thread.
    public func setExpression(_ name: String, weight: Float) {
        expressionController?.setCustomExpressionWeight(name, weight: weight)
    }

    // MARK: - Spring Bone Physics

    var springBoneComputeSystem: SpringBoneComputeSystem?
    private let referenceConstraintSolver = ConstraintSolver()

    /// Enables GPU-accelerated spring bone physics simulation.
    ///
    /// When enabled, hair, clothing, and accessories with spring bone configurations
    /// will simulate physics each frame. GPU integration defaults to 60 Hz.
    ///
    /// - Note: The model must have spring bone data for this to have any effect.
    public var enableSpringBone: Bool = false

    /// Explicit SpringBone timestep in seconds. The solver receives this value
    /// unchanged, including during raw conformance replay.
    ///
    /// With no override, synchronous playback uses 1/60 s. Live playback measures
    /// elapsed time between draws. Fixed playback accumulates that interval, while
    /// the single raw step is capped at 1/30 s to bound motion after a stall.
    ///
    /// Use this when:
    /// - **Offline rendering** drives frames faster (or slower) than the
    ///   target playback rate — e.g., a test harness rendering a 15-frame
    ///   swing without 16.67ms between calls would see near-zero wall-clock
    ///   deltaTime and therefore near-zero physics substeps, making
    ///   stiffness-dependent dynamics invisible (VMK#240).
    /// - **Conformance harnesses** need bit-determinism across machines.
    /// - **Video frame extraction** at non-realtime rates.
    ///
    /// Live applications driving frames at display-refresh rate should leave
    /// this `nil` so physics tracks actual elapsed time.
    public var simulationDeltaTime: TimeInterval?

    /// Seconds of MToon UV animation (`uvAnimationScrollXSpeedFactor`,
    /// `uvAnimationScrollYSpeedFactor`, `uvAnimationRotationSpeedFactor`).
    /// Each simulated draw renders at the current value, then advances it by
    /// that frame's simulation step (``simulationDeltaTime`` when set). Set it
    /// to capture a specific moment.
    public var uvAnimationTime: TimeInterval = 0
    /// The ``uvAnimationTime`` the current draw renders at.
    private var drawUVAnimationTime: Float = 0

    /// World-space locomotion in metres per second. In ``VRMSpringBoneIntegrationMode/vrm1Fixed60``
    /// playback, drives speed-dependent relative airflow (controlled by
    /// ``springBoneLocomotionAirflowMode``) and acceleration-derived inertia after
    /// subtracting translation already present in each chain's integration frame.
    /// Ignored in ``VRMSpringBoneIntegrationMode/vrm1Reference`` mode.
    public var characterVelocity: SIMD3<Float> = .zero

    /// Controls how ``characterVelocity`` generates speed-dependent relative airflow
    /// in ``VRMSpringBoneIntegrationMode/vrm1Fixed60`` playback.
    ///
    /// Defaults to ``VRMSpringBoneLocomotionAirflowMode/automatic``. Relative airflow
    /// adds to any ambient wind configured on `model.springBoneGlobalParams` and scales
    /// by each spring's ``VRMSpring/windScale``. Leaving ``characterVelocity`` at `.zero`
    /// or selecting ``VRMSpringBoneLocomotionAirflowMode/disabled`` keeps existing host
    /// wind controls unchanged.
    public var springBoneLocomotionAirflowMode: VRMSpringBoneLocomotionAirflowMode = .automatic

    /// Quality preset for spring bone physics simulation.
    ///
    /// All active tiers preserve calibrated 60 Hz motion.
    public var springBoneQuality: VRMConstants.SpringBoneQuality = .ultra {
        didSet {
            springBoneComputeSystem?.quality = springBoneQuality
        }
    }

    /// Selects the SpringBone numerical integration path.
    ///
    /// Fixed 60 Hz is the default. Select ``VRMSpringBoneIntegrationMode/vrm1Reference``
    /// to run once per frame with raw delta time and authored forces.
    ///
    /// This property does not acquire the model lock or touch GPU buffers; changes
    /// take effect safely under the model lock on the next draw, simulation step,
    /// warmup, or ``commitSpringBoneChanges()`` call.
    public var springBoneIntegrationMode: VRMSpringBoneIntegrationMode = .vrm1Fixed60

    /// Selects the SpringBone collision-protection policy independently of
    /// ``springBoneIntegrationMode``.
    ///
    /// Defaults to ``VRMSpringBoneCollisionPolicy/automatic``, which resolves to
    /// ``VRMSpringBoneCollisionPolicy/enhanced`` for
    /// ``VRMSpringBoneIntegrationMode/vrm1Fixed60`` and authored-only contacts for
    /// ``VRMSpringBoneIntegrationMode/vrm1Reference``.
    ///
    /// This property does not acquire the model lock or touch GPU buffers; changes
    /// take effect safely under the model lock on the next draw, simulation step,
    /// warmup, or ``commitSpringBoneChanges()`` call.
    public var springBoneCollisionPolicy: VRMSpringBoneCollisionPolicy = .automatic

    /// Concrete collision policy (``VRMSpringBoneCollisionPolicy/standard`` or
    /// ``VRMSpringBoneCollisionPolicy/enhanced``) active for the current
    /// ``springBoneIntegrationMode``.
    public var effectiveSpringBoneCollisionPolicy: VRMSpringBoneCollisionPolicy {
        springBoneCollisionPolicy.resolved(for: springBoneIntegrationMode)
    }

    /// Per-chain travel limits keyed by chain index (`0 ..< chainCount` in the
    /// active spring layout: host `model.springBone.springs` followed by attached
    /// cosmetic springs). Muted chains and hair chains beyond the quality setting's
    /// limit are left out of the layout and take no index, so these can differ from
    /// indices into `springs`. Prefer ``setSpringBoneTravelLimit(_:forChainNamed:)``.
    ///
    /// An entry replaces the chain's authored ``VRMSpring/tipTravelLimit``. Remove the
    /// entry to restore it.
    ///
    /// Enforced on the final pose after collision resolution and length projection
    /// across every ``VRMSpringBoneIntegrationMode`` (`.vrm1Reference`,
    /// and `.vrm1Fixed60`). Changes take effect safely on the next simulation step,
    /// warmup, or ``commitSpringBoneChanges()`` without reloading the model.
    public var springBoneChainTravelLimits: [Int: VRMSpringBoneChainTravelLimit] = [:]

    /// Assigns or removes a travel limit for every host or attached spring chain
    /// matching `name`. Requires a model to be loaded (`loadModel(_:)`).
    ///
    /// - Returns: The chain indices updated.
    @discardableResult
    public func setSpringBoneTravelLimit(
        _ limit: VRMSpringBoneChainTravelLimit?,
        forChainNamed name: String
    ) -> [Int] {
        guard let model else { return [] }
        let matchedIndices: [Int] = model.withLock {
            // The solver's own layout leaves out muted and over-budget hair chains.
            guard let layout = try? ComposedSpringBoneLayout.build(model: model) else { return [] }
            return layout.chains.indices.filter { layout.chains[$0].name == name }
        }
        for idx in matchedIndices {
            springBoneChainTravelLimits[idx] = limit
        }
        return matchedIndices
    }

    /// When enabled, records per-segment
    /// tail positions before collision, after each authored collider, and after
    /// all protection passes in ``latestSpringBoneReferenceTrace``.
    public var captureSpringBoneReferenceTrace: Bool = false

    /// Most recently captured per-segment reference step trace when
    /// ``captureSpringBoneReferenceTrace`` is enabled in a reference solver mode.
    public var latestSpringBoneReferenceTrace: [VRMSpringBoneReferenceSegmentTrace] {
        springBoneComputeSystem?.latestReferenceStepTrace ?? []
    }

    /// Chains that moved significantly from their initial rest pose during the most
    /// recent ``loadModel(_:)`` or ``warmupPhysics(steps:)`` call, sorted by largest
    /// settled displacement first.
    ///
    /// Inspect ``VRMSpringBoneWarmupDisplacement/primaryBodyContact`` to identify the
    /// generated body collider responsible for warm-up displacement.
    public var latestSpringBoneWarmupDisplacements: [VRMSpringBoneWarmupDisplacement] {
        springBoneComputeSystem?.latestWarmupDisplacements ?? []
    }

    /// Most recent raw GPU solver position snapshot for every active SpringBone
    /// chain, captured directly from the solver's final post-collision,
    /// post-length-projection, and post-travel-limit state. Materialized on demand.
    /// Asynchronous frames become visible after GPU readback completes.
    public var latestSpringBoneSolverSnapshot: [VRMSpringBoneChainSolverSnapshot] {
        springBoneComputeSystem?.latestSolverSnapshot() ?? []
    }

    /// When `true`, appends a ``VRMSpringBoneSolverTraceSample`` containing raw
    /// GPU solver positions for every chain on each simulation step into
    /// ``springBoneSolverTrace``. Defaults to `false`. On the asynchronous path,
    /// each sample is published when that frame's GPU readback completes.
    public var recordSpringBoneSolverTrace: Bool = false

    /// Accumulated trace of raw GPU solver positions recorded while
    /// ``recordSpringBoneSolverTrace`` is `true` (for offline tuning and decay analysis).
    public var springBoneSolverTrace: [VRMSpringBoneSolverTraceSample] {
        guard let system = springBoneComputeSystem else { return [] }
        return system.snapshotLock.withLock { system.solverTrace }
    }

    /// Clears ``springBoneSolverTrace`` and resets its accumulated simulation clock to zero.
    public func clearSpringBoneSolverTrace() {
        springBoneComputeSystem?.clearSolverTrace()
    }

    /// Runtime clamps applied to spring-bone joint parameters at `loadModel` time.
    /// Use this to rescue assets that author rigid hair (e.g., `gravityPower = 0`
    /// with high `stiffness`) without modifying the source `.vrm`.
    ///
    /// Set this **before** calling ``loadModel(_:)``. The clamps are consumed
    /// when joint descriptors are uploaded to the GPU during populate, so setting
    /// after `loadModel` leaves the live physics state unchanged — a fresh
    /// `loadModel` call is required to apply the new override. Setting post-load
    /// triggers a one-time warning via `vrmLog` so the silent-no-op case is
    /// observable.
    public var springBoneOverride: VRMSpringBoneOverride = .passthrough {
        didSet {
            springBoneComputeSystem?.springBoneOverride = springBoneOverride
            if model != nil && !springBoneOverride.isNoOp {
                vrmLog("[VRMRenderer] springBoneOverride changed after loadModel; " +
                       "live joint descriptors are not re-uploaded — reload the model to apply.")
            }
        }
    }

    /// Velocity in m/s below which a spring chain may fall asleep on the
    /// async (shared command-buffer) path. Default `0.001` (1 mm/s). Set `0`
    /// to disable velocity-based sleep so a settled chain keeps stepping.
    /// Negative values clamp to `0`. The sync/offline path never sleeps.
    ///
    /// Use with ``springBoneSleepDelayFrames`` to A/B the sleep gate — a
    /// chain that rested against a collider can otherwise stay frozen if
    /// the collider later moves under the threshold (#423).
    ///
    /// Write this from the same thread that drives ``encodeCompositorViews(commandBuffer:views:)`` /
    /// ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)`` (or
    /// before that thread starts). The value is a plain `Float` forwarded into
    /// `SpringBoneComputeSystem` with no lock; a concurrent setter racing
    /// `update` is a data race.
    public var springBoneSleepThreshold: Float = 0.001 {
        didSet {
            if springBoneSleepThreshold < 0 { springBoneSleepThreshold = 0 }
            springBoneComputeSystem?.sleepThreshold = springBoneSleepThreshold
        }
    }

    /// Consecutive below-threshold frames before a still chain sleeps.
    /// Default `5`. Values below `1` clamp to `1`. Same single-writer-thread
    /// contract as ``springBoneSleepThreshold``.
    public var springBoneSleepDelayFrames: Int = 5 {
        didSet {
            if springBoneSleepDelayFrames < 1 { springBoneSleepDelayFrames = 1 }
            springBoneComputeSystem?.sleepDelayFrames = springBoneSleepDelayFrames
        }
    }

    /// When `true`, `drawCore` skips the safety-net root-node `updateWorldTransform`
    /// pass before encoding. Set this on hosts that already update world transforms
    /// every frame (e.g. callers that tick `AnimationPlayer.update` per frame, which
    /// itself calls `model.updateNodeTransforms`). Saves one full hierarchy walk per
    /// instance per frame.
    ///
    /// Defaults to `false` to preserve the historical guarantee that `draw` produces
    /// correct results even if the caller mutated `node.localMatrix` without telling
    /// anyone. Note: SpringBone writeback propagates only mutated spring chains, so
    /// hosts enabling this flag must update world transforms for any non-spring
    /// node edits before calling `draw`.
    public var skipPreDrawTransformUpdate: Bool = false

    private var lastUpdateTime: CFTimeInterval = 0

    func simulationTimesteps(at time: CFTimeInterval) -> (frame: Float, physics: TimeInterval) {
        defer { lastUpdateTime = time }
        if let override = simulationDeltaTime { return (Float(override), override) }
        guard !config.synchronousSpringBone, lastUpdateTime > 0 else {
            return (1.0 / 60.0, 1.0 / 60.0)
        }
        let elapsed = time - lastUpdateTime
        let bounded = min(elapsed, 1.0 / 30.0)
        return (Float(bounded), springBoneIntegrationMode == .vrm1Fixed60 ? elapsed : bounded)
    }

    var temporaryGravity: SIMD3<Float>?
    var temporaryWind: SIMD3<Float>?
    var forceTimer: Float = 0

    /// Resets spring bone physics state (zeros velocities).
    ///
    /// Call this when teleporting the character or resetting to idle pose to prevent
    /// physics artifacts from large position changes.
    public func resetPhysics() {
        springBoneComputeSystem?.requestPhysicsReset = true
    }

    /// Force every spring-bone chain to wake on the next update.
    ///
    /// Call this after teleporting the avatar or applying any discontinuous change
    /// that should not be treated as rest.
    public func wakeAllBones() {
        springBoneComputeSystem?.wakeAllBones()
    }

    /// Number of spring-bone joints currently considered asleep by the sleep gate.
    ///
    /// This is a performance readout; when it equals the total bone count the
    /// SpringBone pipeline and CPU readback are skipped for the frame.
    public var sleepingBoneCount: Int {
        return springBoneComputeSystem?.sleepingBoneCount ?? 0
    }

    /// Sets a runtime radius override for a sphere collider.
    ///
    /// Use this to dynamically adjust collision boundaries at runtime, for example
    /// to prevent hair from clipping through the forehead during head tilts.
    ///
    /// - Parameters:
    ///   - index: The index of the sphere collider (0-based, as defined in VRM metadata)
    ///   - radius: The new radius value in meters
    public func setColliderRadius(at index: Int, radius: Float) {
        springBoneComputeSystem?.setSphereColliderRadius(index: index, radius: radius)
    }

    /// Clears a sphere collider radius override, reverting to the original VRM-defined value.
    ///
    /// - Parameter index: The index of the sphere collider
    public func clearColliderRadiusOverride(at index: Int) {
        springBoneComputeSystem?.clearSphereColliderRadiusOverride(index: index)
    }

    /// Clears all sphere collider radius overrides, reverting all to VRM-defined values.
    public func clearAllColliderRadiusOverrides() {
        springBoneComputeSystem?.clearAllColliderRadiusOverrides()
    }

    /// Warms up physics to prevent initial bounce/oscillation when loading a model.
    ///
    /// This runs silent physics steps to let spring bones settle into their natural
    /// hanging positions before the first render frame. Call this after loading
    /// a model if you see violent bouncing on initial display.
    ///
    /// - Parameter steps: Number of physics steps to run (default: 30, ~0.5s at 60fps)
    public func warmupPhysics(steps: Int = 30) {
        guard let model = model else { return }
        model.withLock {
            springBoneComputeSystem?.integrationMode = springBoneIntegrationMode
            springBoneComputeSystem?.collisionPolicy = springBoneCollisionPolicy
            springBoneComputeSystem?.locomotionAirflowMode = springBoneLocomotionAirflowMode
            springBoneComputeSystem?.captureReferenceTrace = captureSpringBoneReferenceTrace
            springBoneComputeSystem?.setChainTravelLimits(springBoneChainTravelLimits)
            springBoneComputeSystem?.warmupPhysics(model: model, steps: steps)
        }
    }

    /// When spring simulation is enabled, uploads pending spring edits and runs
    /// ``warmupPhysics(steps:)`` with no edit from another thread in between.
    ///
    /// - Parameter keepsEarlierFrames: Settles in new buffers, for strands that a frame
    ///   still running on the GPU may be using.
    func settleSpringBones(steps: Int, keepsEarlierFrames: Bool = false) {
        guard enableSpringBone, let model else { return }
        model.withLock {
            synchronizeSpringBoneDataLocked(model, always: keepsEarlierFrames)
            springBoneComputeSystem?.integrationMode = springBoneIntegrationMode
            springBoneComputeSystem?.collisionPolicy = springBoneCollisionPolicy
            springBoneComputeSystem?.locomotionAirflowMode = springBoneLocomotionAirflowMode
            springBoneComputeSystem?.captureReferenceTrace = captureSpringBoneReferenceTrace
            springBoneComputeSystem?.setChainTravelLimits(springBoneChainTravelLimits)
            springBoneComputeSystem?.warmupPhysics(model: model, steps: steps)
        }
    }

    private func synchronizeSpringBoneDataLocked(_ model: VRMModel, always: Bool = false) {
        guard enableSpringBone, always || model.physicsRevision != lastPhysicsRevision else { return }
        model.updateAttachmentWorldTransformsLocked()
        do {
            springBoneComputeSystem?.springBoneOverride = springBoneOverride
            springBoneComputeSystem?.integrationMode = springBoneIntegrationMode
            springBoneComputeSystem?.collisionPolicy = springBoneCollisionPolicy
            springBoneComputeSystem?.locomotionAirflowMode = springBoneLocomotionAirflowMode
            springBoneComputeSystem?.captureReferenceTrace = captureSpringBoneReferenceTrace
            springBoneComputeSystem?.setChainTravelLimits(springBoneChainTravelLimits)
            try springBoneComputeSystem?.rebuildSpringBoneData(model: model, warmupNewChainSteps: 15)
        } catch {
            vrmLogPhysics("⚠️ [VRMRenderer] Dynamic SpringBone rebuild failed: \(error)")
        }
        lastPhysicsRevision = model.physicsRevision
    }

    /// Joins this renderer's spring-bone system to a cross-avatar contact group
    /// so its hair/cloth yields to other members' bodies (and vice versa). Call
    /// after `loadModel`. No-op if this renderer has no spring-bone system yet.
    ///
    /// Enhanced protection also brings hanging arms forward during close
    /// passes, including when sleeves have no springs. This pose adjustment
    /// lasts through drawing only. Standard playback ignores the group.
    public func joinContactGroup(_ group: SpringBoneContactGroup) {
        guard let system = springBoneComputeSystem, let model = model else { return }
        group.add(system: system, model: model) { [weak self, weak model] in
            guard let self, let model, self.model === model else { return false }
            return self.enhancedContactsActive && model.springBoneBuffers != nil
        }
    }

    private var enhancedContactsActive: Bool {
        enableSpringBone && springBoneQuality != .off && effectiveSpringBoneCollisionPolicy == .enhanced
    }

    private var hadPeerArmPose = false

    /// Split compute/render passes and stereo views reuse the same correction.
    /// Keep the authored rotations on the model between calls to drawCore.
    private var frameArmContacts: [PeerArmContact] = []

    private func applyArmContacts(to model: VRMModel) -> [(VRMNode, simd_quatf)] {
        var original: [(VRMNode, simd_quatf)] = []
        for contact in frameArmContacts {
            for (index, delta) in [(contact.upper, contact.lift), (contact.lower, contact.swing)] {
                guard let node = model.nodes[safe: index], let parent = node.parent else { continue }
                // Compose rotations alone. A scaled world matrix is not a
                // rotation matrix, even if its resulting quaternion is normalized.
                var basis = parent.rotation
                var ancestor = parent.parent
                while let current = ancestor {
                    basis = current.rotation * basis
                    ancestor = current.parent
                }
                basis = simd_normalize(basis)
                original.append((node, node.rotation))
                node.rotation = basis.inverse * delta * basis * node.rotation
                node.updateWorldTransform()
            }
        }
        return original
    }

    /// Removes this renderer's spring-bone system from a contact group.
    /// `SpringBoneContactGroup.remove(system:)` clears any previously-injected
    /// foreign colliders on this system as part of its own contract.
    public func leaveContactGroup(_ group: SpringBoneContactGroup) {
        guard let system = springBoneComputeSystem else { return }
        group.remove(system: system)
    }

    /// Sets how firmly this avatar's body pushes OTHER participants' hair/cloth in
    /// a contact group (subsystem 4, per-source): 1.0 = full (default), 0.5 =
    /// gentle, 0.0 = ghost (present but no push). The value is clamped to [0, 1].
    /// Call after `joinContactGroup`.
    public func setContactResponseScale(_ scale: Float, in group: SpringBoneContactGroup) {
        guard let system = springBoneComputeSystem else { return }
        group.setResponseScale(scale, for: system)
    }

    /// Feeds this frame's external world-space colliders (rigid-body props, an
    /// external physics engine, etc.) into this renderer's live spring-bone
    /// simulation so they deflect the avatar's hair/cloth. No-op if this renderer
    /// has no spring-bone system yet.
    ///
    /// Replace-or-clear: call every frame with the current world-space colliders;
    /// pass empty arrays (the default) to clear — a removed prop leaves no ghost.
    /// Snap semantics, no interpolation. Composes with `joinContactGroup`: external
    /// colliders are UNIONED with cross-avatar contact into a dedicated reserved
    /// budget, not replaced by it, so an avatar feels both props and neighbours the
    /// same frame. Over-budget colliders are clamped with a log, never silently
    /// dropped. A settled/sleeping avatar wakes when an external collider moves or
    /// appears. An empty set is bit-identical to the authored simulation.
    ///
    /// The internal `SpringBoneComputeSystem` is never exposed; the public
    /// `SphereCollider` / `CapsuleCollider` values carry world-space positions.
    ///
    /// Threading: the write is consumed by `update()` on the render path; callers
    /// on a live/async path own frame-boundary synchronization (set between
    /// frames, not while a frame's `update()` is in flight).
    public func setExternalColliders(spheres: [SphereCollider] = [], capsules: [CapsuleCollider] = []) {
        springBoneComputeSystem?.setExternalColliders(
            ForeignColliderSnapshot(spheres: spheres, capsules: capsules))
    }

    private var hasLoggedSpringBone = false
    private var hasLoggedPipelinesUnavailable = false

    /// Pre-flight for non-strict draws: `false` when the pipeline state a
    /// frame requires is missing — i.e. `setupPipeline()` failed and, with
    /// `strict: .off`, swallowed the error. Logs the condition once per
    /// renderer through the always-on error log so an undrawable renderer is
    /// diagnosable without `VRM_METALKIT_ENABLE_LOGS` (issue #336).
    func pipelinesReadyForDraw() -> Bool {
        if opaquePipelineState != nil && !uniformsBuffers.isEmpty {
            return true
        }
        if !hasLoggedPipelinesUnavailable {
            hasLoggedPipelinesUnavailable = true
            vrmLogError(
                "[VRMRenderer] Draw skipped: required render pipeline state is missing, so this renderer can never draw. " +
                "Pipeline setup failed during init — check the preceding VRMMetalKit fault log for the cause " +
                "(commonly an unloadable bundled metallib; rebuild with `make shaders`). " +
                "See https://github.com/arkavo-org/VRMMetalKit/issues/336"
            )
        }
        return false
    }

    /// When `true` (the default), the renderer rebuilds a skin palette only if
    /// one of that skin's joints published a new world matrix this frame.
    /// Set to `false` for a static avatar to skip recomputation after the
    /// first upload (even if a host later moves a joint without flipping this
    /// flag back on).
    public var isAnimationActive: Bool = true

    // Triple-buffered uniforms for avoiding CPU-GPU sync.
    // Each frame buffer holds one 256-byte-aligned slice per compositor view so
    // stereo / multi-view frames encoded into a single command buffer never
    // overwrite earlier eyes' view/projection matrices.
    static let maxBufferedFrames = VRMConstants.Rendering.maxBufferedFrames
    static let uniformViewSliceStride = (MemoryLayout<Uniforms>.stride + 255) & ~255
    static let defaultUniformViewCapacity = 2
    static let materialUniformSlotStride = (MemoryLayout<MToonMaterialUniforms>.stride + 255) & ~255
    static let defaultMaterialSlotCapacity = 96
    var uniformsBuffers: [MTLBuffer] = []
    var materialUniformsBuffers: [MTLBuffer] = []
    private var frameMaterialSlotCursor: Int = 0
    private var materialSlotEpoch: UInt64 = 0
    private var currentUniformBufferIndex = 0
    var uniforms = Uniforms()
    let inflightSemaphore: DispatchSemaphore

    struct PreSkinStreamKey: Hashable {
        let streamID: ObjectIdentifier
        let skinID: ObjectIdentifier
    }

    struct PreSkinnedSlotEntry {
        var buffer: MTLBuffer
        var geometryRevision: UInt64
        var morphEpoch: UInt64
        var skinVersion: UInt64
        var garmentContacts: [SIMD4<Float>]
        var garmentLayout: UInt64?
        var useDQS: Bool
        var testIdentityPalette: Int?
    }

    private var preSkinnedBufferRings: [[PreSkinStreamKey: PreSkinnedSlotEntry]] = Array(
        repeating: [:],
        count: VRMConstants.Rendering.maxBufferedFrames
    )
    private(set) var activePreSkinnedBuffers: [PreSkinStreamKey: MTLBuffer] = [:]
    private var compositorPreSkinnedBuffers: [PreSkinStreamKey: MTLBuffer] = [:]
    private var morphDispatchEpoch: UInt64 = 0

    /// When true, `drawCore` skips inflight wait, morphs, SpringBone, and
    /// skin rebuild — used for the second+ eye of ``encodeCompositorViews``.
    private var compositorSkipSimulation = false
    /// When true, `drawCore` does not increment the frame counter or attach
    /// the inflight completion handler; ``finishDeferredCompositorFrame`` does.
    private var compositorDeferCompletion = false
    /// Set by ``VRMCrowdRenderer`` for background avatars between physics steps: the
    /// frame skips SpringBone and keeps the previous spring pose.
    var crowdSkipsPhysicsStep = false
    /// Set by ``VRMCrowdRenderer`` for background avatars: the frame reuses the last
    /// morph output instead of recomputing it.
    var crowdFreezesMorphs = false
    /// Set by `drawComposite` while it holds this renderer's model lock across both
    /// of its phases; `drawCore` then skips taking the (non-recursive) lock itself.
    private var compositeHoldsModelLock = false
    private var compositorHeldSlot = false
    private var compositorViewIndex = 0
    private var compositorViewCount = 1
    private var compositorMorphedBuffers: [MorphKey: MTLBuffer] = [:]
    private var compositePopulateMaterialSlots = false

    // MARK: - Camera

    /// View matrix (camera transform). Set this each frame before calling `draw()`.
    ///
    /// The view matrix transforms world coordinates to camera/eye space.
    /// Use `simd_inverse(cameraWorldMatrix)` or a look-at function to compute this.
    public var viewMatrix = matrix_identity_float4x4

    /// Projection matrix (perspective or orthographic). Set this each frame or when viewport changes.
    ///
    /// Use `makeProjectionMatrix(aspectRatio:)` for convenience, or compute manually
    /// for custom projection parameters.
    public var projectionMatrix = matrix_identity_float4x4

    /// Reverse-Z depth: compare `.greater`/`.greaterEqual` instead of
    /// `.less`/`.lessEqual`. Required when rendering into CompositorServices
    /// drawables on visionOS, whose `computeProjection` matrices map far→0.
    /// The caller's render pass descriptor must clear depth to 0.0 (not 1.0).
    /// Toggling rebuilds the cached depth-stencil states.
    public var useReverseZ: Bool = false {
        didSet {
            if useReverseZ != oldValue {
                setupCachedStates()
            }
        }
    }

    // MARK: - Debug Flags

    /// Disables back-face culling (shows both sides of all triangles).
    public var disableCulling = false

    /// Renders all materials as solid white color for debugging.
    public var solidColorMode = false

    /// Disables skeletal skinning (shows bind pose).
    public var disableSkinning = false

    /// Disables morph target/blend shape deformation.
    public var disableMorphs = false

    /// Renders only the first mesh for debugging.
    public var debugSingleMesh = false

    /// Enables an additive directional rim term in the MToon fragment shader.
    /// For every enabled scene light, the shader adds
    ///   `pow(1 - N·V, additiveDirectionalRimPower) * max(0, N·L) * lightColor * intensity`
    /// on top of the lit pass — independently of base albedo. Designed for
    /// pure-black silhouette setups where the standard rim (which multiplies
    /// against base) cannot survive. Default `false`; legacy gameplay paths
    /// see no behaviour change.
    public var additiveDirectionalRimEnabled = false

    /// Fresnel exponent for the additive directional rim. Higher = narrower
    /// edge. Typical 4..12. Only applies when `additiveDirectionalRimEnabled`
    /// is true.
    public var additiveDirectionalRimPower: Float = 5.0

    /// Progress-driven spawn effect (VMK#materialize). `nil` (default) or a
    /// value with `progress >= 1` renders identically to no effect. The caller
    /// owns the ramp: set the struct each frame with an advancing `progress`.
    ///
    /// Requires `RendererConfig.enableMaterialization` — pipelines compiled
    /// without it dead-strip the effect, so setting this has no visual result.
    public var materialization: VRMMaterialization? {
        didSet {
            if materialization != nil, !config.enableMaterialization,
               !warnedMaterializationDisabled {
                warnedMaterializationDisabled = true
                vrmLog("[VRMRenderer] materialization set but RendererConfig.enableMaterialization is false — the effect is compiled out of this renderer's pipelines")
            }
        }
    }
    private var warnedMaterializationDisabled = false

    /// True while an active materialization uses fragment discard. The opaque
    /// depth prepass is skipped in this state: prepass depth for pixels the
    /// colour pass then discards would linger in the depth buffer and occlude
    /// later draws.
    var materializationUsesDiscard: Bool {
        guard config.enableMaterialization, let mat = materialization else { return false }
        return mat.clampedProgress < 1.0 && mat.style.usesDiscard
    }

    // Frame counter for debug logging
    var frameCounter = 0

    // PERFORMANCE OPTIMIZATION: Cached render items to avoid rebuilding every frame
    private var cachedRenderItems: [RenderItem]?
    private var cacheNeedsRebuild = true

    /// Resolved specialized-MToon PSOs, keyed by everything that affects
    /// compilation.
    ///
    /// The shared `VRMPipelineCache` can only be consulted with a fully built
    /// `MTLRenderPipelineDescriptor`, and building one calls
    /// `MTLLibrary.makeFunction(name:constantValues:)` — Metal hashes the
    /// constant payload and validates its on-disk function cache there. On a
    /// cache hit that whole descriptor is then discarded, so the cost was paid
    /// once per draw per frame. This memo answers before the descriptor exists.
    ///
    /// A `nil` value is a negative entry, recorded only for failures that are
    /// deterministic for the key (missing library or shader function). Failures
    /// from pipeline compilation itself are left uncached so a transient device
    /// error cannot permanently pin a variant to the fallback pipeline.
    ///
    /// Unsynchronized, like `cachedRenderItems` and the in-flight uniform ring
    /// alongside it: the renderer is a single-frame-producer object, as
    /// ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)`` documents.
    var specializedMToonPipelines: [SpecializedMToonPipelineKey: MTLRenderPipelineState?] = [:]

    /// The ``VRMPipelineCache/generation`` `specializedMToonPipelines` was
    /// populated at. When the shared cache is cleared the generation moves and
    /// the memo is dropped, so `clearCache()` releases the states this renderer
    /// retains and a recompiled shader library is picked up.
    var specializedMToonPipelinesGeneration: UInt64 = VRMPipelineCache.shared.generation

    /// Hips world position captured at `loadModel` (rest pose). Anchors the
    /// skinned-primitive cull volume — see `SkinnedCullBounds.cullModelMatrix`.
    private var restHipsWorldPosition: SIMD3<Float>?

    // Scratch dictionary reused by the transparency-sort pass to avoid a
    // per-frame dictionary allocation. Keys are primitiveIndex.
    private var viewZByIndex: [Float] = []

    // Reuse the authored material conversion across primitives and outline draws.
    // Reset per pass so edits made between frames/views remain visible.
    private var baseMToonUniformsByMaterial: [ObjectIdentifier: MToonMaterialUniforms] = [:]
    private var morphedBuffers: [MorphKey: MTLBuffer] = [:]
    /// Expression-weight fingerprint that produced ``morphedBuffers``.
    private var lastMorphWeightsFingerprint: UInt64?
    private var lastAttachmentMorphRevision: UInt64?

    /// When set, every surface and outline draw of the next render pass is recorded so an
    /// editor pass can replay it. `nil` costs one optional check per draw.
    var drawRecorder: VRMDrawRecorder?

    /// The model state the most recent draw was encoded from.
    public private(set) var lastDrawnFrame: VRMDrawnFrame?
    /// Model `geometryRevision` that produced ``morphedBuffers``.
    private var lastMorphGeometryRevision: UInt64 = 0

    /// Spec-driven render bucket for v2.0 rendering (`RendererConfig.legacyMaterialHeuristics == false`).
    ///
    /// - `0`: `OPAQUE`
    /// - `1`: `MASK`
    /// - `2`: `BLEND` with `transparentWithZWrite`
    /// - `3`: `BLEND` without Z-write (sorted back-to-front per view by `viewZ`)
    public static func specDrivenRenderOrder(alphaMode: VRMAlphaMode, transparentWithZWrite: Bool) -> Int {
        switch alphaMode {
        case .opaque:
            return 0
        case .mask:
            return 1
        case .blend:
            return transparentWithZWrite ? 2 : 3
        }
    }

    /// Snapshot of the most recently sorted render items for white-box tests.
    internal var cachedRenderItemSummary: [(materialName: String, renderOrder: Int, effectiveAlphaMode: VRMAlphaMode, effectiveDoubleSided: Bool, renderQueue: Int)] {
        (cachedRenderItems ?? []).map {
            ($0.materialName, $0.renderOrder, $0.effectiveAlphaMode, $0.effectiveDoubleSided, $0.materialRenderQueue)
        }
    }

    /// Atomically commits pending SpringBone layout changes (attached or detached
    /// physics cosmetics) to the host's single GPU solver while preserving live state
    /// on surviving chains and running selective warmup only on newly attached chains.
    public func commitSpringBoneChanges(
        warmupNewChainSteps: Int = 15,
        limits: VRMLoaderLimits = .default
    ) throws {
        guard let model, let springBoneCompute = springBoneComputeSystem else { return }
        try model.withLock {
            model.updateAttachmentWorldTransformsLocked()
            springBoneCompute.springBoneOverride = self.springBoneOverride
            springBoneCompute.integrationMode = self.springBoneIntegrationMode
            springBoneCompute.collisionPolicy = self.springBoneCollisionPolicy
            springBoneCompute.locomotionAirflowMode = self.springBoneLocomotionAirflowMode
            springBoneCompute.captureReferenceTrace = self.captureSpringBoneReferenceTrace
            springBoneCompute.setChainTravelLimits(self.springBoneChainTravelLimits)
            try springBoneCompute.rebuildSpringBoneData(
                model: model,
                warmupNewChainSteps: warmupNewChainSteps,
                limits: limits
            )
            lastPhysicsRevision = model.physicsRevision
        }
    }

    /// Invalidates cached render items, contact-shadow bounds, and hair-highlight lookups
    /// so they are rebuilt on the next draw.
    public func invalidateRenderItems() {
        cacheNeedsRebuild = true
        cachedRenderItems = nil
        contactShadowMeshCache = nil
        hairHighlightMaterialsKey = nil
        hairProfileMaterialsKey = nil
        if hairQuality != .off || hairProfile != .off {
            applyHairProfileRuntimeSettings(invalidateCache: false)
        }
    }

    /// Refreshes expression controller base material colors for all materials on the loaded model.
    public func refreshBaseMaterialColors() {
        guard let model else { return }
        model.withLock {
            expressionController?.refreshBaseMaterialColors(from: model)
        }
    }

    /// Refreshes expression controller base material colors for the material at `materialIndex`.
    public func refreshBaseMaterialColor(at materialIndex: Int) {
        guard let model else { return }
        model.withLock {
            guard materialIndex >= 0 && materialIndex < model.materials.count else { return }
            expressionController?.refreshBaseMaterialColor(
                materialIndex: materialIndex,
                from: model.materials[materialIndex]
            )
        }
    }

    /// Render-order slot for a NON-face material, from its alpha mode and VRM
    /// `renderQueue`. Used only when ``RendererConfig/legacyMaterialHeuristics`` is `true`.
    ///
    /// - `0` opaque
    /// - `1` cutout — alpha-tested MASK in the VRM Cutout band (`renderQueue < 2500`).
    ///   It zWrites, so the depth buffer resolves its occlusion per pixel, and per
    ///   the VRM spec it renders BEFORE Transparent overlays. Sorting it early (with
    ///   opaque/face-skin) means alpha-tested hair (queue 2450) precedes the BLEND
    ///   eyeline/brow face overlays (queue ~2998), matching the author's
    ///   `renderQueue`; depth — not draw order — then decides hair-vs-eyelash, which
    ///   stops the semi-transparent eyelash bleeding through gaps in the bangs (#322).
    /// - `4` transparent-band MASK (`renderQueue >= 2500`) — kept in the later slot.
    /// - `7` blend (true transparency)
    static func nonFaceRenderOrder(alphaMode: VRMAlphaMode, renderQueue: Int) -> Int {
        switch alphaMode {
        case .opaque: return 0
        case .mask:   return renderQueue < 2500 ? 1 : 4
        case .blend:  return 7
        }
    }

    // RENDER ITEM: Reference-counted item for sorting and rendering primitives without
    // per-frame multi-field value-witness copies or ARC refcount churn during traversal/sort.
    private final class RenderItem {
        let content: any VRMSceneContent
        let attachment: VRMAttachmentInstance?
        let node: VRMNode
        let mesh: VRMMesh
        let primitive: VRMPrimitive
        let alphaMode: VRMAlphaMode  // Original material alpha mode
        let materialName: String
        let meshIndex: Int
        var effectiveAlphaMode: VRMAlphaMode  // Override-able alpha mode
        var effectiveDoubleSided: Bool  // Override-able double sided
        var effectiveAlphaCutoff: Float  // Override-able alpha cutoff for MASK mode
        var faceCategory: String?  // Face sub-category: skin, eyebrow, eyeline, eye, highlight

        // OPTIMIZATION: Cached lowercased strings to avoid repeated allocations
        let materialNameLower: String
        let nodeNameLower: String
        let meshNameLower: String
        let isFaceMaterial: Bool
        let isEyeMaterial: Bool
        let isBodyMaterial: Bool
        var effectiveAlphaModeRaw: UInt32
        var selectedCullMode: MTLCullMode

        // OPTIMIZATION: Render order for single-array sorting (avoids concatenation)
        var renderOrder: Int  // 0=opaque, 1=faceSkin, 2=faceEyebrow, 3=faceEyeline, 4=mask, 5=faceEye, 6=faceHighlight, 7=blend

        // VRM material renderQueue for primary sorting (computed from base + offset)
        // OPAQUE base=2000, MASK base=2450, BLEND base=3000
        let materialRenderQueue: Int

        // Scene graph order for stable tie-breaking in sort (global)
        let primitiveIndex: Int

        // Per-mesh primitive index for morph buffer lookup (matches compute pass key)
        let primIdxInMesh: Int

        // Cached per-frame view-independent state populated on view 0 and reused across stereo views.
        var frameColorMatOffset: Int = -1
        var frameHullMatOffset: Int = -1
        var frameMergeOutline: Bool = false
        var frameResolvedPSO: MTLRenderPipelineState?
        var frameOutlineColorMatOffset: Int = -1
        // `materialSlotEpoch` at which the cached offsets above were written. A view
        // may reuse them only when they belong to the current frame's slot ring; an
        // item culled in view 0 but visible in a later view resolves afresh.
        var frameMaterialEpoch: UInt64 = 0
        var frameOutlineMaterialEpoch: UInt64 = 0

        init(
            content: any VRMSceneContent,
            attachment: VRMAttachmentInstance?,
            node: VRMNode,
            mesh: VRMMesh,
            primitive: VRMPrimitive,
            alphaMode: VRMAlphaMode,
            materialName: String,
            meshIndex: Int,
            effectiveAlphaMode: VRMAlphaMode,
            effectiveDoubleSided: Bool,
            effectiveAlphaCutoff: Float,
            faceCategory: String?,
            materialNameLower: String,
            nodeNameLower: String,
            meshNameLower: String,
            isFaceMaterial: Bool,
            isEyeMaterial: Bool,
            isBodyMaterial: Bool,
            effectiveAlphaModeRaw: UInt32,
            selectedCullMode: MTLCullMode,
            renderOrder: Int,
            materialRenderQueue: Int,
            primitiveIndex: Int,
            primIdxInMesh: Int
        ) {
            self.content = content
            self.attachment = attachment
            self.node = node
            self.mesh = mesh
            self.primitive = primitive
            self.alphaMode = alphaMode
            self.materialName = materialName
            self.meshIndex = meshIndex
            self.effectiveAlphaMode = effectiveAlphaMode
            self.effectiveDoubleSided = effectiveDoubleSided
            self.effectiveAlphaCutoff = effectiveAlphaCutoff
            self.faceCategory = faceCategory
            self.materialNameLower = materialNameLower
            self.nodeNameLower = nodeNameLower
            self.meshNameLower = meshNameLower
            self.isFaceMaterial = isFaceMaterial
            self.isEyeMaterial = isEyeMaterial
            self.isBodyMaterial = isBodyMaterial
            self.effectiveAlphaModeRaw = effectiveAlphaModeRaw
            self.selectedCullMode = selectedCullMode
            self.renderOrder = renderOrder
            self.materialRenderQueue = materialRenderQueue
            self.primitiveIndex = primitiveIndex
            self.primIdxInMesh = primIdxInMesh
        }
    }

    /// Get current performance metrics
    /// - Returns: Performance metrics snapshot, or nil if tracking is disabled
    public func getPerformanceMetrics() -> PerformanceMetrics? {
        return performanceTracker?.generateMetrics()
    }

    /// Reset accumulated performance metrics
    public func resetPerformanceMetrics() {
        performanceTracker?.reset()
    }

    /// Optional ``PerformanceTracker`` accumulating per-frame draw call, vertex, and timing stats.
    /// Assign one to enable tracking; query via ``getPerformanceMetrics()``.
    public var performanceTracker: PerformanceTracker?

    // State caching to reduce allocations
    var depthStencilStates: [String: MTLDepthStencilState] = [:]
    var opaqueDepthState: MTLDepthStencilState?
    var blendDepthState: MTLDepthStencilState?
    var blendZWriteDepthState: MTLDepthStencilState?
    var faceDepthState: MTLDepthStencilState?
    var faceOverlayDepthState: MTLDepthStencilState?
    var prepassDepthState: MTLDepthStencilState?
    var opaqueEqualDepthState: MTLDepthStencilState?
    #if DEBUG
    /// The depth compare each cached state was created with, keyed like
    /// `depthStencilStates`. Test-only visibility: `MTLDepthStencilState`
    /// cannot be introspected, so this is the only way to pin the
    /// direction table (see `setupCachedStates`).
    var depthCompareByKey: [String: MTLCompareFunction] = [:]
    /// Whether each cached state was created with depth writes enabled, keyed
    /// like `depthStencilStates`. Same test-only rationale as
    /// `depthCompareByKey`.
    var depthWriteByKey: [String: Bool] = [:]
    #endif
    var samplerStates: [String: MTLSamplerState] = [:]
    var defaultSamplerState: MTLSamplerState?
    private var lastPipelineState: MTLRenderPipelineState?
    private var lastMaterialId: ObjectIdentifier? = nil

    /// Encoder state cache: skips redundant Metal binding calls within a single render pass.
    private let encoderStateCache = EncoderStateCache()
    // Dummy buffer to satisfy Metal validation when morphs are not used
    private var emptyFloat3Buffer: MTLBuffer?

    /// Creates a new VRMRenderer with the given Metal device.
    ///
    /// Automatically configures 3-point lighting so that hands-off consumers
    /// get a usable image immediately. Apps that want different lighting can
    /// call `setLight(_:direction:color:intensity:)` or `setup3PointLighting()`
    /// after init to override the defaults.
    ///
    /// To avoid blocking `@MainActor` during app launch (for example on iOS
    /// where synchronous Metal PSO compilation can trigger `HangTracer`),
    /// prefer ``createAsync(device:config:)`` or pre-warm with
    /// ``warmUpPipelines(device:config:)``.
    public convenience init(device: MTLDevice, config: RendererConfig = RendererConfig(strict: .off)) {
        self.init(device: device, config: config, managePipelineArchive: true)
    }

    /// Whether single-sample opaque MToon pipelines opt into per-triangle 2×2
    /// quad derivatives to avoid non-deterministic Apple TBDR cross-triangle
    /// HSR quad merging on virtualized/simulator GPUs.
    var preserveSingleSampleQuadDerivatives: Bool

    static func requiresDeterministicSingleSampleQuads(deviceName: String, isSimulator: Bool) -> Bool {
        if isSimulator {
            return true
        }
        return deviceName.localizedCaseInsensitiveContains("paravirtual")
    }

    static func requiresDeterministicSingleSampleQuads(device: MTLDevice) -> Bool {
        #if targetEnvironment(simulator)
        return requiresDeterministicSingleSampleQuads(deviceName: device.name, isSimulator: true)
        #else
        return requiresDeterministicSingleSampleQuads(deviceName: device.name, isSimulator: false)
        #endif
    }

    init(device: MTLDevice, config: RendererConfig, managePipelineArchive: Bool) {
        self.device = device
        self.preserveSingleSampleQuadDerivatives = Self.requiresDeterministicSingleSampleQuads(device: device)
        self.commandQueue = MetalQueueFactory.makeCommandQueue(device: device)!
        self.config = config
        self.strict = config.strict
        self.renderFilter = config.renderFilter
        self.drawUntil = config.drawUntil
        self.drawOnlyIndex = config.drawOnlyIndex
        self.testIdentityPalette = config.testIdentityPalette
        self.depthBiasScale = config.depthBiasScale
        self.hairHighlight = config.hairHighlight
        self.hairQuality = config.hairQuality
        self.hairProfile = config.resolvedHairProfile
        self.contactShadowOpacity = config.contactShadowOpacity
        self.contactShadowScale = config.contactShadowScale
        self.ssaoStrength = config.ssaoStrength
        self.strictValidator = StrictValidator(config: config)
        self.skinningSystem = VRMSkinningSystem(device: device)
        self.skinningSystem?.testIdentityPalette = config.testIdentityPalette

        // Initialize morph target system (may fail if GPU compute unavailable)
        do {
            self.morphTargetSystem = try VRMMorphTargetSystem(device: device)
            vrmLog("[VRMRenderer] Morph target system initialized successfully")
        } catch {
            vrmLog("⚠️ [VRMRenderer] Failed to create morph target system: \(error)")
            self.morphTargetSystem = nil
        }

        self.expressionController = VRMExpressionController()
        do {
            self.springBoneComputeSystem = try SpringBoneComputeSystem(device: device)
            self.springBoneComputeSystem?.integrationMode = springBoneIntegrationMode
            self.springBoneComputeSystem?.collisionPolicy = springBoneCollisionPolicy
            self.springBoneComputeSystem?.captureReferenceTrace = captureSpringBoneReferenceTrace
            self.springBoneComputeSystem?.sleepThreshold = max(0, springBoneSleepThreshold)
            self.springBoneComputeSystem?.sleepDelayFrames = max(1, springBoneSleepDelayFrames)
            vrmLogPhysics("[VRMRenderer] SpringBone GPU compute system created")
        } catch {
            vrmLogPhysics("⚠️ [VRMRenderer] Failed to create SpringBone GPU system: \(error)")
            self.springBoneComputeSystem = nil
        }
        self.lookAtController = VRMLookAtController()
        self.inflightSemaphore = DispatchSemaphore(value: Self.maxBufferedFrames)

        // Initialize sprite cache system for multi-character optimization
        self.spriteCacheSystem = SpriteCacheSystem(device: device, commandQueue: commandQueue)

        // Initialize character priority system
        self.prioritySystem = CharacterPrioritySystem()

        super.init()

        vrmLog("[VRMRenderer] Initializing VRMRenderer...")

        // Verify MToonMaterialUniforms alignment
        validateMaterialUniformAlignment()

        // Set up expression controller with morph target system
        if let morphTargetSystem = morphTargetSystem {
            self.expressionController?.setMorphTargetSystem(morphTargetSystem)
        } else {
            vrmLog("⚠️ [VRMRenderer] Morph target system unavailable, expressions may be limited")
        }

        // Opt-in pipeline persistence: route the pipeline builds below through
        // an on-disk MTLBinaryArchive so the next launch reloads them instead
        // of recompiling (large win on mobile GPUs). Enabled before the builds,
        // flushed after. Failures degrade silently to plain in-memory caching.
        let pipelineArchiveEnabled = managePipelineArchive
            ? Self.enablePipelineArchiveIfRequested(device: device, config: config)
            : false

        setupPipeline()
        vrmLog("[VRMRenderer] About to setup skinned pipeline...")
        setupSkinnedPipeline()
        vrmLog("[VRMRenderer] Finished setup skinned pipeline")
        if config.enableContactShadows {
            vrmLog("[VRMRenderer] About to setup sprite pipeline...")
            setupSpritePipeline()
            vrmLog("[VRMRenderer] Finished setup sprite pipeline")
        }

        if pipelineArchiveEnabled {
            _ = try? VRMPipelineCache.shared.flushPersistentArchive()
            // Don't leave the process-wide cache pinned to this renderer's
            // device + archive: later renderers (other GPUs, or flag off) must
            // not record into it, and concurrent inits must not race on it.
            VRMPipelineCache.shared.disablePersistentArchive()
        }

        // Issue #147: Auto-configure 3-point lighting so hands-off consumers
        // get a usable image immediately. Apps that want different lighting
        // can still override after init.
        setup3PointLighting()
        setupCachedStates()
        setupTripleBuffering()
        applyHairProfileRuntimeSettings(invalidateCache: false)
    }

    private func applyHairProfileRuntimeSettings(invalidateCache: Bool = true) {
        let profile = hairProfile
        if hairQuality != .off || profile != .off {
            let effectiveDivisor = profile.physicsEnabled ? max(1, profile.physicsUpdateDivisor) : 1
            let effectiveHairCap: Int? = profile.physicsEnabled ? profile.maxActiveHairSpringChains : 0
            springBoneComputeSystem?.updateDivisor = effectiveDivisor
            model?.setMaxActiveHairSpringChains(effectiveHairCap)
        } else if invalidateCache {
            springBoneComputeSystem?.updateDivisor = 1
            model?.setMaxActiveHairSpringChains(nil)
        }
        if invalidateCache {
            materialSlotEpoch &+= 1
            hairProfileMaterialsKey = nil
        }
    }

    private func applyHairProfileRuntimeSettingsLocked(model: VRMModel, invalidateCache: Bool = true) {
        let profile = hairProfile
        if hairQuality != .off || profile != .off {
            let effectiveDivisor = profile.physicsEnabled ? max(1, profile.physicsUpdateDivisor) : 1
            let effectiveHairCap: Int? = profile.physicsEnabled ? profile.maxActiveHairSpringChains : 0
            springBoneComputeSystem?.updateDivisor = effectiveDivisor
            model.setMaxActiveHairSpringChainsLocked(effectiveHairCap)
        } else if invalidateCache {
            springBoneComputeSystem?.updateDivisor = 1
            model.setMaxActiveHairSpringChainsLocked(nil)
        }
        if invalidateCache {
            materialSlotEpoch &+= 1
            hairProfileMaterialsKey = nil
        }
    }

    private func ensureHairShadowPassIfNeeded() -> VRMHairShadowPass? {
        if let existing = hairShadowPass { return existing }
        let library = try? VRMPipelineCache.shared.getLibrary(device: device)
        let pass = VRMHairShadowPass(device: device, library: library)
        hairShadowPass = pass
        return pass
    }

    private func ensureHairStrandSystemIfNeeded() -> VRMHairStrandSystem? {
        if let existing = hairStrandSystem { return existing }
        let library = try? VRMPipelineCache.shared.getLibrary(device: device)
        let system = VRMHairStrandSystem(
            device: device,
            library: library,
            colorPixelFormat: config.colorPixelFormat,
            sampleCount: config.sampleCount,
            useAlphaToCoverage: config.alphaToCoverageForMASK || hairProfile.enableAlphaToCoverage,
            allowMeshShaders: !forceDisableMeshShaderStrands
        )
        hairStrandSystem = system
        return system
    }

    /// Encodes the head-local hair shadow pass into `commandBuffer` before a shared render pass.
    /// Called automatically on single-renderer `draw` / `drawOffscreen` paths; multi-avatar
    /// hosts using shared encoders can invoke this right after compute preparation.
    public func encodeHairShadowPass(commandBuffer: MTLCommandBuffer) {
        guard let model else {
            hairShadowPass?.resetFrame()
            return
        }
        model.withLock {
            encodeHairShadowPassLocked(commandBuffer: commandBuffer, model: model)
        }
    }

    private func encodeHairShadowPassLocked(commandBuffer: MTLCommandBuffer, model: VRMModel) {
        guard hairProfile.enableHairShadow else {
            hairShadowPass?.resetFrame()
            return
        }
        guard let pass = ensureHairShadowPassIfNeeded() else { return }
        if emptyFloat3Buffer == nil {
            emptyFloat3Buffer = device.makeBuffer(length: MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared)
        }
        let strandSys = (hairProfile.enableMeshShaderStrands && hairProfile.strandDensityScale > 0)
            ? ensureHairStrandSystemIfNeeded()
            : nil
        let activeHairProfile = hairProfile
        pass.encodeLocked(
            commandBuffer: commandBuffer,
            model: model,
            profile: activeHairProfile,
            keyLightDirection: storedLightDirections.0,
            useDQS: config.dualQuaternionSkinning,
            cameraMode: cameraMode == .firstPerson ? 1 : 0,
            skinningSystem: skinningSystem,
            morphedBuffers: compositorMorphedBuffers,
            preSkinnedBuffers: compositorPreSkinnedBuffers,
            dummyMorphedBuffer: emptyFloat3Buffer,
            dummyHiddenFlagsBuffer: nil,
            defaultFallbackTexture: makeOutlineWidthFallbackTexture(),
            strandSystem: strandSys,
            renderStrandShadows: strandSys.map { sys in
                let slot = currentUniformBufferIndex
                return { shadowEncoder, shadowVP in
                    sys.encodeShadowsLocked(
                        encoder: shadowEncoder,
                        model: model,
                        profile: activeHairProfile,
                        shadowViewProjection: shadowVP,
                        frameSlot: slot
                    )
                }
            }
        )
    }

    /// Loads a VRM model into the renderer and initializes all subsystems,
    /// then warms up spring-bone physics against the current model pose.
    ///
    /// This method sets up skinning, expressions, spring bone physics, and look-at controllers,
    /// then runs 30 silent physics steps to settle the bones. If you need to apply a specific
    /// pose (for example, the first frame of an animation) before physics settle, call
    /// ``loadModelWithoutWarmup(_:)`` instead, set the pose, then call ``warmupPhysics(steps:)``.
    ///
    /// - Parameter model: The VRM model to render (loaded via `VRMModel.load(from:)`).
    ///
    /// ## Example
    /// ```swift
    /// let renderer = VRMRenderer(device: device)
    /// let model = try await VRMModel.load(from: modelURL, device: device)
    /// renderer.loadModel(model)
    /// renderer.enableSpringBone = true  // Enable physics after loading
    /// ```
    ///
    /// - Note: Loading a new model invalidates cached render data and reinitializes all subsystems.
    public func loadModel(_ model: VRMModel) {
        loadModelWithoutWarmup(model)
        warmupPhysics(steps: 30)
    }

    /// Loads a VRM model into the renderer and initializes all subsystems
    /// without running spring-bone physics warmup.
    ///
    /// Use this when you need to apply a pose or animation frame before physics
    /// are settled. After setting the desired pose, call ``warmupPhysics(steps:)``
    /// to prevent the initial bounce/oscillation that occurs with cold spring bones.
    ///
    /// - Parameter model: The VRM model to render (loaded via `VRMModel.load(from:)`).
    ///
    /// ## Example
    /// ```swift
    /// let renderer = VRMRenderer(device: device)
    /// let model = try await VRMModel.load(from: modelURL, device: device)
    /// renderer.loadModelWithoutWarmup(model)
    /// animationPlayer.update(deltaTime: 0, model: model)  // apply first-frame pose
    /// renderer.warmupPhysics(steps: 30)
    /// ```
    ///
    /// - Note: Loading a new model invalidates cached render data and reinitializes all subsystems.
    public func loadModelWithoutWarmup(_ model: VRMModel) {
        self.model = model

        // PERFORMANCE: Invalidate cached render items when model changes
        cacheNeedsRebuild = true
        cachedRenderItems = nil
        contactShadowMeshCache = nil
        hairHighlightMaterialsKey = nil
        hairProfileMaterialsKey = nil
        if syncedModelID != ObjectIdentifier(model) {
            hairStrandSystem?.clearAll()
        }
        if hairQuality != .off || hairProfile != .off {
            applyHairProfileRuntimeSettings(invalidateCache: false)
        }
        morphedBuffers.removeAll(keepingCapacity: true)
        compositorMorphedBuffers.removeAll(keepingCapacity: true)
        activePreSkinnedBuffers.removeAll(keepingCapacity: true)
        compositorPreSkinnedBuffers.removeAll(keepingCapacity: true)
        for slot in 0..<preSkinnedBufferRings.count {
            preSkinnedBufferRings[slot].removeAll(keepingCapacity: true)
        }
        lastMorphWeightsFingerprint = nil
        syncedModelID = ObjectIdentifier(model)
        lastTopologyRevision = model.topologyRevision
        lastMaterialRevision = model.materialRevision
        lastGeometryRevision = model.geometryRevision
        lastSkinLayoutRevision = model.skinLayoutRevision
        lastSkinContentRevision = model.skinContentRevision
        lastPhysicsRevision = model.physicsRevision
        lastLegacyHeuristicsFlag = config.legacyMaterialHeuristics

        // Rest-pose hips anchor for the skinned-primitive frustum cull
        // (#301): each frame the inflated rest bounds are translated by the
        // hips' displacement from this position, so a character that moves
        // away from its load position keeps a valid cull volume.
        if let hipsIndex = model.humanoid?.getBoneNode(.hips), hipsIndex >= 0, hipsIndex < model.nodes.count {
            restHipsWorldPosition = model.nodes[hipsIndex].worldPosition
        } else {
            restHipsWorldPosition = nil
        }

        // Initialize skinning system with all skins (host + attachments) for proper offset allocation
        let allSkins = model.withLock { model.allSkinsLocked() }
        skinningSystem?.syncForSkins(
            allSkins,
            layoutRevision: model.skinLayoutRevision,
            contentRevision: model.skinContentRevision
        )

        // Pre-compute per-vertex first-person hidden flags for auto-annotated skinned meshes.
        processFirstPersonAutoFlags(model: model, device: device)

        // Load expressions if available
        if let expressions = model.expressions {
            // Register preset expressions
            for (preset, expression) in expressions.preset {
                expressionController?.registerExpression(expression, for: preset)
            }

            // Register custom expressions
            for (name, expression) in expressions.custom {
                expressionController?.registerCustomExpression(expression, name: name)
            }
        }

        // Initialize base material colors for expression-driven material color binds
        expressionController?.refreshBaseMaterialColors(from: model)

        // Initialize SpringBone GPU compute system if host or attached cosmetics have SpringBone data
        let (hasPhysics, hasCosmeticSpringBone) = model.withLock {
            (model.hasAnySpringBoneLocked(), model.attachments.contains(where: { $0.springBone != nil }))
        }
        if hasPhysics {
            do {
                springBoneComputeSystem?.springBoneOverride = self.springBoneOverride
                springBoneComputeSystem?.integrationMode = self.springBoneIntegrationMode
                springBoneComputeSystem?.collisionPolicy = self.springBoneCollisionPolicy
                springBoneComputeSystem?.locomotionAirflowMode = self.springBoneLocomotionAirflowMode
                springBoneComputeSystem?.captureReferenceTrace = self.captureSpringBoneReferenceTrace
                springBoneComputeSystem?.setChainTravelLimits(self.springBoneChainTravelLimits)
                if model.springBoneBuffers != nil && !hasCosmeticSpringBone {
                    try springBoneComputeSystem?.populateSpringBoneData(model: model)
                } else {
                    try model.withLock {
                        try springBoneComputeSystem?.rebuildSpringBoneData(
                            model: model,
                            warmupNewChainSteps: 0
                        )
                    }
                }
                vrmLog("[VRMRenderer] SpringBone GPU compute system initialized")
                vrmLog("  - Total bones: \(model.springBoneBuffers?.numBones ?? 0)")
                vrmLog("  - Sphere colliders: \(model.springBoneBuffers?.numSpheres ?? 0)")
                vrmLog("  - Capsule colliders: \(model.springBoneBuffers?.numCapsules ?? 0)")
            } catch {
                vrmLog("[VRMRenderer] Failed to initialize SpringBone GPU: \(error)")
            }
        } else if springBoneComputeSystem?.activeLayout != nil {
            springBoneComputeSystem?.clearSpringBoneLayout()
        }

        // Initialize LookAt controller if model has lookAt data or eye bones
        if model.lookAt != nil || model.humanoid?.humanBones[.leftEye] != nil || model.humanoid?.humanBones[.rightEye] != nil {
            lookAtController?.setup(model: model, expressionController: expressionController)
            // Default to DISABLED to avoid misaligned eyes; can be enabled explicitly by apps
            lookAtController?.enabled = false
            lookAtController?.target = .camera
            vrmLog("[VRMRenderer] LookAt controller initialized - DISABLED by default")
        }
    }

    // MARK: - Compute Pass for Morphs

    /// Package-visible (not `private`) so tests can drive the fingerprint/gate
    /// bookkeeping directly across frames without a full render pass.
    func applyMorphTargetsCompute(commandBuffer: MTLCommandBuffer) -> [MorphKey: MTLBuffer] {
        var sharedEncoder: MTLComputeCommandEncoder?
        let result = encodeMorphTargetsCompute(commandBuffer: commandBuffer, sharedEncoder: &sharedEncoder)
        sharedEncoder?.endEncoding()
        return result
    }

    private lazy var vertexDeformationPass = VRMPipelineCache.makeVertexStagePass(device: device)

    /// Opens the render pass for ``RendererConfig/vertexStageDeformation``.
    /// Ends the shared compute encoder first: a command buffer has one open encoder at a time.
    private func makeVertexDeformationEncoder(
        commandBuffer: MTLCommandBuffer,
        sharedEncoder: inout MTLComputeCommandEncoder?
    ) -> MTLRenderCommandEncoder? {
        sharedEncoder?.endEncoding()
        sharedEncoder = nil
        guard let pass = vertexDeformationPass else { return nil }
        let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass)
        encoder?.label = "VRM Deformation Vertex (batched)"
        return encoder
    }

    private func encodeMorphTargetsCompute(
        commandBuffer: MTLCommandBuffer,
        sharedEncoder: inout MTLComputeCommandEncoder?
    ) -> [MorphKey: MTLBuffer] {
        guard !disableMorphs,
              let model = model,
              let morphTargetSystem = morphTargetSystem else {
            lastMorphWeightsFingerprint = nil
            if !morphedBuffers.isEmpty {
                morphedBuffers.removeAll(keepingCapacity: true)
                morphDispatchEpoch &+= 1
            }
            return [:]
        }

        morphTargetSystem.currentFrameSlot = currentUniformBufferIndex
        if crowdFreezesMorphs, lastMorphGeometryRevision == model.geometryRevision {
            return morphedBuffers
        }

        var currentFingerprint: UInt64?
        if let controller = expressionController {
            let fingerprint = controller.morphWeightsFingerprint()
            currentFingerprint = fingerprint
            if lastMorphGeometryRevision == model.geometryRevision,
               lastAttachmentMorphRevision == model.attachmentMorphRevision,
               MorphComputeGate.shouldReusePreviousOutput(
                   currentFingerprint: fingerprint,
                   previousFingerprint: lastMorphWeightsFingerprint
               ) {
                return morphedBuffers
            }
        }

        lastAttachmentMorphRevision = model.attachmentMorphRevision
        var needsComputePath = model.attachments.contains { !$0.morphWeights.isEmpty }
        var hasActiveMorphs = false
        if let controller = expressionController {
            for (meshIndex, mesh) in model.meshes.enumerated() {
                var meshHasMorphs = false
                for primitive in mesh.primitives where !primitive.morphTargets.isEmpty {
                    meshHasMorphs = true
                    if primitive.morphTargets.count > 8 {
                        needsComputePath = true
                    }
                }
                guard meshHasMorphs else { continue }
                if !hasActiveMorphs, let raw = controller.rawWeights(forMesh: meshIndex) {
                    for w in raw where w > 0.001 {
                        hasActiveMorphs = true
                        break
                    }
                }
            }
        } else {
            for mesh in model.meshes {
                for primitive in mesh.primitives where primitive.morphTargets.count > 8 {
                    needsComputePath = true
                    break
                }
                if needsComputePath { break }
            }
        }

        if hasActiveMorphs {
            needsComputePath = true
        }

        guard needsComputePath else {
            if !morphedBuffers.isEmpty {
                morphedBuffers.removeAll(keepingCapacity: true)
                morphDispatchEpoch &+= 1
            }
            if let fingerprint = currentFingerprint {
                lastMorphWeightsFingerprint = fingerprint
                lastMorphGeometryRevision = model.geometryRevision
            }
            return [:]
        }

        let hadPreviousMorphed = !morphedBuffers.isEmpty
        morphedBuffers.removeAll(keepingCapacity: true)

        var dispatchedStreams: [ObjectIdentifier: MTLBuffer] = [:]
        var emptyActiveStreams: Set<ObjectIdentifier> = []
        var hadPartialFailure = false
        var vertexEncoder: MTLRenderCommandEncoder?
        defer { vertexEncoder?.endEncoding() }

        func encodeMesh(_ mesh: VRMMesh, weights rawMeshWeights: [Float]) {
            for primitive in mesh.primitives where !primitive.morphTargets.isEmpty {
                let streamID = primitive.morphStreamID
                if let existingOutput = dispatchedStreams[streamID] {
                    morphedBuffers[ObjectIdentifier(primitive)] = existingOutput
                    continue
                }
                if emptyActiveStreams.contains(streamID) {
                    continue
                }

                guard let basePositions = primitive.basePositionsBuffer,
                      let deltaPositions = primitive.morphPositionsSoA,
                      let outputBuffer = morphTargetSystem.getOrCreateMorphedPositionBuffer(
                          for: primitive,
                          vertexCount: primitive.vertexCount
                      ) else {
                    hadPartialFailure = true
                    continue
                }

                let morphCount = primitive.morphTargets.count
                performanceTracker?.beginPhase(.morphActiveSet)
                let primitiveActiveSet = buildActiveMorphsForStream(
                    primitive: primitive,
                    rawMeshWeights: rawMeshWeights
                )
                performanceTracker?.endPhase(.morphActiveSet)

                guard !primitiveActiveSet.isEmpty else {
                    emptyActiveStreams.insert(streamID)
                    continue
                }

                if config.vertexStageDeformation {
                    if vertexEncoder == nil {
                        vertexEncoder = makeVertexDeformationEncoder(
                            commandBuffer: commandBuffer, sharedEncoder: &sharedEncoder)
                    }
                    if let vertexEncoder, morphTargetSystem.applyMorphsInVertexStage(
                        encoder: vertexEncoder,
                        basePositions: basePositions,
                        deltaPositions: deltaPositions,
                        blockMap: primitive.morphBlockMapBuffer,
                        blocksPerTarget: primitive.morphBlocksPerTarget,
                        outputPositions: outputBuffer,
                        vertexCount: primitive.vertexCount
                    ) {
                        dispatchedStreams[streamID] = outputBuffer
                        morphedBuffers[ObjectIdentifier(primitive)] = outputBuffer
                        performanceTracker?.recordMorphCompute()
                    } else {
                        hadPartialFailure = true
                    }
                    continue
                }

                if sharedEncoder == nil {
                    guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                        hadPartialFailure = true
                        continue
                    }
                    encoder.label = "VRM Deformation Compute (batched)"
                    sharedEncoder = encoder
                }
                guard let encoder = sharedEncoder else { continue }

                let success: Bool
                if let blockMap = primitive.morphBlockMapBuffer, primitive.morphBlocksPerTarget > 0 {
                    success = morphTargetSystem.applyMorphsBlockSparseCompute(
                        encoder: encoder,
                        basePositions: basePositions,
                        deltaBlocks: deltaPositions,
                        blockMap: blockMap,
                        blocksPerTarget: primitive.morphBlocksPerTarget,
                        outputPositions: outputBuffer,
                        vertexCount: primitive.vertexCount
                    )
                } else {
                    success = morphTargetSystem.applyMorphsCompute(
                        encoder: encoder,
                        basePositions: basePositions,
                        deltaPositions: deltaPositions,
                        outputPositions: outputBuffer,
                        vertexCount: primitive.vertexCount,
                        morphCount: morphCount
                    )
                }

                if success {
                    dispatchedStreams[streamID] = outputBuffer
                    morphedBuffers[ObjectIdentifier(primitive)] = outputBuffer
                    performanceTracker?.recordMorphCompute()
                } else {
                    hadPartialFailure = true
                }
            }
        }

        for (index, mesh) in model.meshes.enumerated() {
            encodeMesh(mesh, weights: expressionController?.rawWeights(forMesh: index) ?? [])
        }
        for instance in model.attachments {
            for (index, weights) in instance.morphWeights {
                encodeMesh(instance.meshes[index], weights: weights)
            }
        }

        if !morphedBuffers.isEmpty || hadPreviousMorphed {
            morphDispatchEpoch &+= 1
        }

        if let fingerprint = currentFingerprint {
            lastMorphWeightsFingerprint = hadPartialFailure ? nil : fingerprint
            lastMorphGeometryRevision = model.geometryRevision
        }

        return morphedBuffers
    }

    internal func buildActiveMorphsForStream(
        primitive: VRMPrimitive,
        rawMeshWeights: [Float]
    ) -> [ActiveMorph] {
        guard let morphTargetSystem else { return [] }
        let availableCount = min(rawMeshWeights.count, primitive.morphTargets.count)
        let localWeights = rawMeshWeights[0..<availableCount]
        let nonZeroMask = primitive.nonZeroMorphMask.isEmpty ? nil : primitive.nonZeroMorphMask
        return morphTargetSystem.buildActiveSet(
            weights: localWeights,
            nonZeroMask: nonZeroMask,
            streamKey: primitive.morphStreamID,
            limit: nil
        )
    }

    private func encodePreSkinnedStreams(
        model: VRMModel,
        morphedBuffers: [MorphKey: MTLBuffer],
        commandBuffer: MTLCommandBuffer,
        sharedEncoder: inout MTLComputeCommandEncoder?
    ) -> [PreSkinStreamKey: MTLBuffer] {
        activePreSkinnedBuffers.removeAll(keepingCapacity: true)
        let contacts = enhancedContactsActive && testIdentityPalette == nil
            ? springBoneComputeSystem?.garmentContacts(model: model) ?? [] : []
        guard (config.enableComputePreSkinning || !contacts.isEmpty), !disableSkinning,
              let pipeline = skinnedDeformPipelineState,
              let jointBuffer = skinningSystem?.getJointMatricesBuffer() else {
            return [:]
        }

        let slot = currentUniformBufferIndex
        let geomRev = model.geometryRevision
        let useDQS = config.dualQuaternionSkinning
        let useDQSFlag: UInt32 = useDQS ? 1 : 0
        var boundPipeline = false
        let vertexPipeline = config.vertexStageDeformation
            ? try? VRMPipelineCache.shared.getVertexStagePipelineState(
                device: device, functionName: "skinned_deform_stream_vertex")
            : nil
        var vertexEncoder: MTLRenderCommandEncoder?
        defer { vertexEncoder?.endEncoding() }

        for content in model.allSceneContentsLocked() {
            if (content as? VRMAttachmentInstance)?.isHidden == true { continue }
            let skins = content.skins
            guard !skins.isEmpty else { continue }

            for node in content.nodes {
                guard !node.isEffectivelyHidden,
                      let meshIndex = node.mesh,
                      meshIndex >= 0,
                      meshIndex < content.meshes.count else { continue }
                let mesh = content.meshes[meshIndex]

                for primitive in mesh.primitives {
                    guard !primitive.isHidden,
                          primitive.vertexCount > 0,
                          let baseVertexBuffer = primitive.vertexBuffer,
                          let attributeBuffer = primitive.attributeBuffer else { continue }

                    let meshUsesSkinning = primitive.hasJoints && primitive.hasWeights
                    let skinIndex: Int
                    if let nodeSkin = node.skin {
                        skinIndex = nodeSkin
                    } else if meshUsesSkinning {
                        skinIndex = 0
                    } else {
                        continue
                    }

                    guard skinIndex >= 0, skinIndex < skins.count else { continue }
                    let skin = skins[skinIndex]
                    guard primitive.requiredPaletteSize <= skin.joints.count else { continue }

                    let key = PreSkinStreamKey(
                        streamID: primitive.morphStreamID,
                        skinID: ObjectIdentifier(skin)
                    )
                    if activePreSkinnedBuffers[key] != nil {
                        continue
                    }

                    let mask = contacts.isEmpty ? nil : springBoneComputeSystem?.garmentMasks[key]
                    let protect = (mask?.length ?? 0) >= primitive.vertexCount
                    guard config.enableComputePreSkinning || protect else { continue }
                    let thighs = protect ? contacts : []
                    let layout = protect ? springBoneComputeSystem?.physicsLayoutGeneration : nil
                    let requiredBytes = primitive.vertexCount * MemoryLayout<Float>.stride * 6
                    let skinVer = skinningSystem?.skinPaletteVersion(for: skin) ?? 0
                    let hasMorphForPrim = morphedBuffers[ObjectIdentifier(primitive)] != nil
                    let effectiveMorphEpoch: UInt64 = hasMorphForPrim ? morphDispatchEpoch : 0

                    if let cached = preSkinnedBufferRings[slot][key],
                       cached.buffer.length >= requiredBytes,
                       cached.geometryRevision == geomRev,
                       cached.morphEpoch == effectiveMorphEpoch,
                       cached.skinVersion == skinVer,
                       cached.garmentContacts == thighs,
                       cached.garmentLayout == layout,
                       cached.useDQS == useDQS,
                       cached.testIdentityPalette == testIdentityPalette {
                        activePreSkinnedBuffers[key] = cached.buffer
                        continue
                    }

                    let outBuffer: MTLBuffer
                    if let existing = preSkinnedBufferRings[slot][key]?.buffer,
                       existing.length >= requiredBytes {
                        outBuffer = existing
                    } else {
                        let allocSize = ((requiredBytes + 255) / 256) * 256
                        guard let created = device.makeBuffer(length: allocSize, options: .storageModePrivate) else {
                            continue
                        }
                        created.label = "PreSkinned Stream [slot \(slot)] (\(primitive.vertexCount)v)"
                        outBuffer = created
                    }

                    let inputPos = morphedBuffers[ObjectIdentifier(primitive)] ?? baseVertexBuffer
                    let skinByteOffset = skinningSystem?.getBufferOffset(for: skin) ?? skin.bufferByteOffset
                    var vCount = UInt32(primitive.vertexCount)
                    var dqs = useDQSFlag
                    var count = UInt32(thighs.count / 2)

                    if let vertexPipeline {
                        if vertexEncoder == nil {
                            vertexEncoder = makeVertexDeformationEncoder(
                                commandBuffer: commandBuffer, sharedEncoder: &sharedEncoder)
                            vertexEncoder?.setRenderPipelineState(vertexPipeline)
                        }
                        guard let encoder = vertexEncoder else { continue }
                        encoder.setVertexBuffer(inputPos, offset: 0, index: 0)
                        encoder.setVertexBuffer(attributeBuffer, offset: 0, index: 1)
                        encoder.setVertexBuffer(jointBuffer, offset: skinByteOffset, index: 2)
                        encoder.setVertexBytes(&dqs, length: MemoryLayout<UInt32>.size, index: 4)
                        encoder.setVertexBuffer(outBuffer, offset: 0, index: 5)
                        encoder.setVertexBytes(&count, length: MemoryLayout<UInt32>.size, index: 6)
                        encoder.setVertexBuffer(mask ?? attributeBuffer, offset: 0, index: 7)
                        if protect {
                            thighs.withUnsafeBytes {
                                encoder.setVertexBytes($0.baseAddress!, length: $0.count, index: 8)
                            }
                        } else {
                            encoder.setVertexBuffer(attributeBuffer, offset: 0, index: 8)
                        }
                        encoder.drawPrimitives(type: .point, vertexStart: 0, vertexCount: primitive.vertexCount)
                    } else {
                        if sharedEncoder == nil {
                            guard let enc = commandBuffer.makeComputeCommandEncoder() else {
                                continue
                            }
                            enc.label = "VRM Deformation Compute (batched)"
                            sharedEncoder = enc
                        }
                        guard let encoder = sharedEncoder else { continue }

                        if !boundPipeline {
                            encoder.setComputePipelineState(pipeline)
                            boundPipeline = true
                        }

                        encoder.setBuffer(inputPos, offset: 0, index: 0)
                        encoder.setBuffer(attributeBuffer, offset: 0, index: 1)
                        encoder.setBuffer(jointBuffer, offset: skinByteOffset, index: 2)
                        encoder.setBytes(&vCount, length: MemoryLayout<UInt32>.size, index: 3)
                        encoder.setBytes(&dqs, length: MemoryLayout<UInt32>.size, index: 4)
                        encoder.setBuffer(outBuffer, offset: 0, index: 5)
                        encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 6)
                        encoder.setBuffer(mask ?? attributeBuffer, offset: 0, index: 7)
                        if protect {
                            thighs.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 8) }
                        } else {
                            encoder.setBuffer(attributeBuffer, offset: 0, index: 8)
                        }

                        let tgWidth = min(64, pipeline.maxTotalThreadsPerThreadgroup)
                        let tgSize = MTLSize(width: tgWidth, height: 1, depth: 1)
                        let numGroups = (primitive.vertexCount + tgWidth - 1) / tgWidth
                        encoder.dispatchThreadgroups(
                            MTLSize(width: numGroups, height: 1, depth: 1),
                            threadsPerThreadgroup: tgSize
                        )
                    }

                    preSkinnedBufferRings[slot][key] = PreSkinnedSlotEntry(
                        buffer: outBuffer,
                        geometryRevision: geomRev,
                        morphEpoch: effectiveMorphEpoch,
                        skinVersion: skinVer,
                        garmentContacts: thighs,
                        garmentLayout: layout,
                        useDQS: useDQS,
                        testIdentityPalette: testIdentityPalette
                    )
                    activePreSkinnedBuffers[key] = outBuffer
                }
            }
        }

        return activePreSkinnedBuffers
    }

    /// Where ``drawCore(viewport:commandBuffer:renderPassDescriptor:)`` sources
    /// the frame's viewport size.
    ///
    /// Modelled as a sum type rather than an optional `MTKView` plus an
    /// optional size so that "exactly one of the two is present" is enforced by
    /// the type rather than by convention: there is no fourth case to fall
    /// through to, and no per-frame renderer state for concurrent entry points
    /// to race on.
    private enum ViewportSource {
        case view(MTKView)
        case explicit(CGSize)
    }

    /// Applies depth bias respecting the depth direction. All authored bias
    /// constants in this file assume standard Z, where a positive bias raises
    /// the depth value and pushes fragments away from the camera (Metal adds
    /// the bias to the rasterized depth). Under reverse-Z the depth axis inverts,
    /// so bias, slope scale, and clamp are negated to preserve the intended
    /// push direction (a negative clamp is a lower bound per Metal semantics).
    private func applyDepthBias(_ encoder: MTLRenderCommandEncoder, _ bias: Float, slopeScale: Float, clamp: Float) {
        let sign: Float = useReverseZ ? -1 : 1
        encoderStateCache.setDepthBias(encoder, bias * sign, slopeScale: slopeScale * sign, clamp: clamp * sign)
    }

    private static let surfaceSlopeScale: Float = 0.5
    /// Keeps a separately drawn outline hull behind its own surface at the silhouette.
    private static let outlineExtraSlopeScale: Float = 1

    /// Resolves the standard-Z depth bias triple `(bias, slopeScale, clamp)` used
    /// by the color pass for `item`.
    ///
    /// Shared across the opaque depth prepass, main color pass, merged outline
    /// hull, and dedicated MToon outline pass so:
    /// - prepass depth matches the opaque main pass (`.lessEqual` does not reject
    ///   sloped opaque fragments), and
    /// - an outline pass (`cullMode = .front`) cannot jump in front of its own
    ///   slope-biased color pass at grazing angles (e.g. thin double-walled cloth
    ///   with an inward-wound lining a few millimetres behind the outer shell).
    ///
    /// Clothes and unclassified materials get a small slope bias. It grows with the angle
    /// to the camera, so a large one moves nearly edge-on cloth behind skin a few
    /// millimetres under it that faces the camera (#576).
    private func depthBiasParameters(for item: RenderItem) -> (bias: Float, slopeScale: Float, clamp: Float) {
        if let faceCategory = item.faceCategory {
            switch faceCategory {
            case "body":
                return (-0.1, 4.0, 1.0)
            case "clothing", "transparentZWrite":
                let bias = depthBiasCalculator.depthBias(for: item.materialName, isOverlay: true)
                return (bias, Self.surfaceSlopeScale, depthBiasCalculator.clamp)
            case "faceOverlay", "eyebrow", "eyeline", "eye", "highlight":
                let bias = depthBiasCalculator.depthBias(for: item.materialName, isOverlay: true)
                return (bias, depthBiasCalculator.slopeScale, depthBiasCalculator.clamp)
            case "skin":
                let isOverlay = item.materialNameLower.contains("mouth") || item.materialNameLower.contains("eyebrow")
                let bias = depthBiasCalculator.depthBias(for: item.materialName, isOverlay: isOverlay)
                return (bias, depthBiasCalculator.slopeScale, depthBiasCalculator.clamp)
            default:
                return (0.0, 0.0, 0.0)
            }
        } else {
            let baseBias = depthBiasCalculator.depthBias(for: item.materialName, isOverlay: false)
            return (baseBias, Self.surfaceSlopeScale, depthBiasCalculator.clamp)
        }
    }

    private enum DrawExecutionMode {
        case full(MTLRenderPassDescriptor)
        case computeOnly(UnsafeMutablePointer<MTLComputeCommandEncoder?>)
        case renderIntoShared(MTLRenderCommandEncoder)
    }

    /// Thread-safe offscreen draw for headless rendering and render loops that
    /// don't run on the main actor (e.g. a CompositorServices frame loop on
    /// visionOS). Passes the viewport size explicitly from `colorTexture`
    /// instead of routing it through an `MTKView`, so it is callable from any
    /// thread.
    ///
    /// The colour and depth attachments come from `renderPassDescriptor`;
    /// `colorTexture` supplies the viewport dimensions and `depth` identifies
    /// the companion depth target.
    ///
    /// - Important: Not reentrant. The renderer expects a single frame
    ///   producer — the in-flight ring (uniform buffers + `inflightSemaphore`)
    ///   assumes one thread issues frames. "Any thread" means "any one thread",
    ///   the same expectation `MTKViewDelegate.draw(in:)` carries, minus the
    ///   main-actor pin.
    public func drawOffscreen(to colorTexture: MTLTexture, depth: MTLTexture, commandBuffer: MTLCommandBuffer, renderPassDescriptor: MTLRenderPassDescriptor) {
        drawCore(
            viewport: .explicit(CGSize(width: colorTexture.width, height: colorTexture.height)),
            commandBuffer: commandBuffer,
            mode: .full(renderPassDescriptor))
    }

    /// Test hook: called by ``drawComposite(renderers:to:depth:commandBuffer:renderPassDescriptor:)``
    /// after the compute phase and before the render phase.
    nonisolated(unsafe) static var testHookBetweenCompositePhases: (([VRMRenderer]) -> Void)?

    /// Test hook: when `true`, a composite containing this renderer behaves as if Metal
    /// could not create its render encoder.
    var testHookFailCompositeRenderEncoder = false

    /// Renders multiple avatars into a single shared render pass on `commandBuffer`,
    /// encoding every avatar's SpringBone, morph, and (opt-in) pre-skinning compute work into
    /// one `MTLComputeCommandEncoder` followed by one `MTLRenderCommandEncoder`.
    /// ``RendererConfig/vertexStageDeformation`` splits the morph and pre-skinning part
    /// into small render passes of its own.
    ///
    /// Compared with one `drawOffscreen` pass per avatar (`.load`/`.store` between
    /// them), this avoids `N - 1` intermediate MSAA color/depth stores and loads.
    /// Avatars are drawn far-to-near by hips view-space depth so translucent parts
    /// of different avatars blend back to front. A renderer listed more than once
    /// is drawn once.
    ///
    /// Like ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)``, the
    /// attachments, load actions and store actions come from `renderPassDescriptor`
    /// unchanged; `colorTexture` only sizes the viewport.
    public static func drawComposite(
        renderers: [VRMRenderer],
        to colorTexture: MTLTexture,
        depth depthTexture: MTLTexture,
        commandBuffer: MTLCommandBuffer,
        renderPassDescriptor: MTLRenderPassDescriptor
    ) {
        // One frame per renderer: drawing it twice would release its in-flight slot twice.
        var seen = Set<ObjectIdentifier>()
        let active = renderers.filter { $0.model != nil && seen.insert(ObjectIdentifier($0)).inserted }
        guard !active.isEmpty else { return }

        if active.count == 1 {
            active[0].drawOffscreen(
                to: colorTexture,
                depth: depthTexture,
                commandBuffer: commandBuffer,
                renderPassDescriptor: renderPassDescriptor
            )
            return
        }

        // Wait for the GPU before locking. The wait lasts as long as the GPU is behind,
        // and animation threads would stall on the model locks for all of it (#215).
        for r in active where !r.compositorHeldSlot {
            r.waitForInflightSlot()
            r.compositorHeldSlot = true
        }

        // Hold every model's lock from the compute phase (palettes, morphs, physics)
        // through the render phase (node transforms for rigid draws), so another thread
        // cannot move nodes in between. A stable order keeps concurrent composites from
        // deadlocking; a model shared by several renderers is locked once.
        var lockedIDs = Set<ObjectIdentifier>()
        let lockOrder = active.compactMap(\.model)
            .filter { lockedIDs.insert(ObjectIdentifier($0)).inserted }
            .sorted { UInt(bitPattern: ObjectIdentifier($0)) < UInt(bitPattern: ObjectIdentifier($1)) }
        for model in lockOrder { model.lock.lock() }
        for r in active { r.compositeHoldsModelLock = true }
        defer {
            for r in active { r.compositeHoldsModelLock = false }
            for model in lockOrder.reversed() { model.lock.unlock() }
        }

        let ordered = compositeOrder(active)

        let vp = ViewportSource.explicit(CGSize(width: colorTexture.width, height: colorTexture.height))

        var sharedComputeEncoder: MTLComputeCommandEncoder?
        withUnsafeMutablePointer(to: &sharedComputeEncoder) { sharedPtr in
            for r in ordered {
                r.compositorDeferCompletion = true
                r.compositorSkipSimulation = false
                r.compositePopulateMaterialSlots = false
                r.compositorViewIndex = 0
                r.compositorViewCount = 1
                r.drawCore(
                    viewport: vp,
                    commandBuffer: commandBuffer,
                    mode: .computeOnly(sharedPtr)
                )
            }
        }
        sharedComputeEncoder?.endEncoding()
        testHookBetweenCompositePhases?(ordered)

        for r in ordered {
            if let model = r.model, r.hairProfile.enableHairShadow {
                r.encodeHairShadowPassLocked(commandBuffer: commandBuffer, model: model)
            } else {
                r.hairShadowPass?.resetFrame()
            }
        }

        guard !ordered.contains(where: \.testHookFailCompositeRenderEncoder),
              let sharedRenderEncoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
            // The compute pass is already encoded and will run when the caller
            // commits, so release each held in-flight slot only after the GPU is done.
            for r in ordered {
                r.compositorDeferCompletion = false
                if r.compositorHeldSlot {
                    let semaphore = r.inflightSemaphore
                    commandBuffer.addCompletedHandler { _ in semaphore.signal() }
                    r.compositorHeldSlot = false
                }
            }
            return
        }
        sharedRenderEncoder.label = "VRM Composite Render Pass (\(ordered.count) avatars)"

        for r in ordered {
            r.compositorSkipSimulation = true
            r.compositePopulateMaterialSlots = true
            r.drawCore(
                viewport: vp,
                commandBuffer: commandBuffer,
                mode: .renderIntoShared(sharedRenderEncoder)
            )
            r.compositorSkipSimulation = false
            r.compositePopulateMaterialSlots = false
            r.compositorDeferCompletion = false
            r.finishDeferredCompositorFrame(commandBuffer: commandBuffer)
        }
        sharedRenderEncoder.endEncoding()
    }

    /// Conservative world AABB of the whole skinned avatar: the model's local bounds,
    /// inflated by a quarter of their extent per side, following the hips. The caller
    /// holds the model lock. Shared by `drawCore`'s skinned cull and `crowdVisibility()`.
    private func skinnedAvatarWorldAABBLocked(_ model: VRMModel) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        let modelLocalBounds = model.modelLocalBoundsLocked()
        let inflatedHalfExtent = (modelLocalBounds.max - modelLocalBounds.min) * 0.25
        let skinnedCullMatrix: matrix_float4x4
        if let hipsIndex = model.humanoid?.getBoneNode(.hips), hipsIndex >= 0, hipsIndex < model.nodes.count {
            skinnedCullMatrix = SkinnedCullBounds.cullModelMatrix(
                hipsWorldPosition: model.nodes[hipsIndex].worldPosition,
                restHipsWorldPosition: restHipsWorldPosition)
        } else {
            skinnedCullMatrix = matrix_identity_float4x4
        }
        return AABBTransform.worldAABB(
            localMin: modelLocalBounds.min - inflatedHalfExtent,
            localMax: modelLocalBounds.max + inflatedHalfExtent,
            modelMatrix: skinnedCullMatrix)
    }

    /// Whether any part of the avatar can be inside this renderer's view frustum, and
    /// the view-space distance to its bounds' center. Uses the same skinned bounds as
    /// the draw-time cull, plus each rigid primitive's bounds.
    func crowdVisibility() -> (visible: Bool, distance: Float) {
        guard let model else { return (false, .infinity) }
        return model.withLock {
            var bounds = skinnedAvatarWorldAABBLocked(model)
            for node in model.nodes where node.skin == nil {
                guard let index = node.mesh, model.meshes.indices.contains(index) else { continue }
                for primitive in model.meshes[index].primitives where !primitive.hasJoints {
                    let rigid = AABBTransform.worldAABB(localMin: primitive.localMin,
                                                        localMax: primitive.localMax,
                                                        modelMatrix: node.worldMatrix)
                    bounds.min = simd_min(bounds.min, rigid.min)
                    bounds.max = simd_max(bounds.max, rigid.max)
                }
            }
            let center = viewMatrix * SIMD4<Float>((bounds.min + bounds.max) * 0.5, 1)
            let frustum = Frustum(viewProjection: simd_mul(projectionMatrix, viewMatrix))
            return (!frustum.cullsAABB(min: bounds.min, max: bounds.max),
                    simd_length(SIMD3<Float>(center.x, center.y, center.z)))
        }
    }

    /// The order `drawComposite` draws avatars in: far to near by hips view-space depth.
    static func compositeOrder(_ renderers: [VRMRenderer]) -> [VRMRenderer] {
        renderers.sorted { $0.avatarViewSpaceZ() < $1.avatarViewSpaceZ() }
    }

    private func avatarViewSpaceZ() -> Float {
        guard let model else { return 0 }
        let worldPos: SIMD3<Float>
        if let hipsIdx = model.humanoid?.getBoneNode(.hips),
           hipsIdx >= 0, hipsIdx < model.nodes.count {
            worldPos = model.nodes[hipsIdx].worldPosition
        } else if let first = model.nodes.first {
            worldPos = first.worldPosition
        } else {
            worldPos = .zero
        }
        return (viewMatrix * SIMD4<Float>(worldPos.x, worldPos.y, worldPos.z, 1.0)).z
    }

    /// One stereo / multi-view compositor frame: view-independent work
    /// (morphs, SpringBone, skin palettes, inflight slot) runs once, then
    /// each view rasters with its own matrices and attachments.
    ///
    /// This is the preferred visionOS submit path. Calling
    /// ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)`` once
    /// per eye is still correct, but it double-steps physics, double-waits
    /// the inflight ring, and double-encodes compute.
    ///
    /// - Important: One frame producer per renderer, same as
    ///   ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)``. This
    ///   drives a whole frame — it sets ``viewMatrix``/``projectionMatrix`` per
    ///   view and walks the inflight ring and the deferred-completion flags —
    ///   none of which is synchronized. A second thread calling
    ///   ``draw(in:commandBuffer:renderPassDescriptor:)`` or
    ///   ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)`` on the
    ///   *same* renderer while this is in flight interleaves those mutations and
    ///   yields wrong per-eye matrices or an unbalanced inflight semaphore. Give
    ///   a preview or debug view its own ``VRMRenderer``.
    public func encodeCompositorViews(
        commandBuffer: MTLCommandBuffer,
        views: [CompositorViewTarget]
    ) {
        guard !views.isEmpty else { return }
        compositorDeferCompletion = true
        compositorHeldSlot = false
        compositorViewCount = views.count
        defer {
            compositorDeferCompletion = false
            compositorSkipSimulation = false
            compositorViewIndex = 0
            compositorViewCount = 1
        }
        for (index, view) in views.enumerated() {
            compositorSkipSimulation = index > 0
            compositorViewIndex = index
            viewMatrix = view.viewMatrix
            projectionMatrix = view.projectionMatrix
            drawOffscreen(
                to: view.colorTexture,
                depth: view.depthTexture,
                commandBuffer: commandBuffer,
                renderPassDescriptor: view.renderPassDescriptor)
        }
        finishDeferredCompositorFrame(commandBuffer: commandBuffer)
    }

    /// Advances one frame of simulation without encoding a render pass.
    ///
    /// Runs everything a draw does before it renders: node transforms, expression
    /// weights, spring bones, look-at, morph and skinning compute, and the
    /// ``uvAnimationTime`` advance, using the same timestep rule (``simulationDeltaTime``
    /// when set). N of these calls followed by a draw therefore render the frame the
    /// last of N + 1 draws would. Use it to step an offline simulation between the
    /// frames you capture.
    ///
    /// - Parameter commandBuffer: Receives the frame's compute work. Commit it: the
    ///   frame holds one of the renderer's in-flight slots until the buffer completes,
    ///   so a fourth call with three uncommitted buffers outstanding blocks.
    ///
    /// - Important: One frame producer per renderer, same as
    ///   ``drawOffscreen(to:depth:commandBuffer:renderPassDescriptor:)``. Unless
    ///   ``RendererConfig/synchronousSpringBone`` is set, spring-bone results reach
    ///   the model's nodes one frame later, as they do when drawing.
    public func advanceSimulation(commandBuffer: MTLCommandBuffer) {
        compositorDeferCompletion = true
        compositorHeldSlot = false
        defer { compositorDeferCompletion = false }

        var computeEncoder: MTLComputeCommandEncoder?
        withUnsafeMutablePointer(to: &computeEncoder) { encoderPointer in
            drawCore(
                viewport: .explicit(CGSize(width: 1, height: 1)),
                commandBuffer: commandBuffer,
                mode: .computeOnly(encoderPointer)
            )
        }
        computeEncoder?.endEncoding()
        finishDeferredCompositorFrame(commandBuffer: commandBuffer, encodedRenderPass: false)
    }

    /// Renders the VRM model to the view.
    ///
    /// Call this method once per frame from your `MTKViewDelegate.draw(in:)` implementation.
    /// The renderer handles skinning, morphs, physics, and all material types automatically.
    ///
    /// - Parameters:
    ///   - view: The MetalKit view to render into.
    ///   - commandBuffer: Command buffer for encoding render commands.
    ///   - renderPassDescriptor: Render pass configuration (typically from `view.currentRenderPassDescriptor`).
    ///
    /// ## Example
    /// ```swift
    /// func draw(in view: MTKView) {
    ///     guard let commandBuffer = commandQueue.makeCommandBuffer(),
    ///           let descriptor = view.currentRenderPassDescriptor else { return }
    ///     renderer.draw(in: view, commandBuffer: commandBuffer, renderPassDescriptor: descriptor)
    ///     commandBuffer.present(view.currentDrawable!)
    ///     commandBuffer.commit()
    /// }
    /// ```
    ///
    /// - Important: Ensure `viewMatrix` and `projectionMatrix` are set before calling.
    @MainActor public func draw(in view: MTKView, commandBuffer: MTLCommandBuffer, renderPassDescriptor: MTLRenderPassDescriptor) {
        drawCore(viewport: .view(view), commandBuffer: commandBuffer, mode: .full(renderPassDescriptor))
    }

    /// Drops morph and pre-skin output for streams no primitive uses any more. Both are
    /// keyed by the shared stream, not the primitive. Caller holds the model lock.
    private func pruneStreamCachesLocked(_ model: VRMModel) {
        var live = Set<ObjectIdentifier>()
        for content in model.allSceneContentsLocked() {
            for mesh in content.meshes {
                for primitive in mesh.primitives {
                    live.insert(ObjectIdentifier(primitive))
                    live.insert(primitive.morphStreamID)
                }
            }
        }
        morphTargetSystem?.prune(keeping: live)
        for slot in preSkinnedBufferRings.indices {
            preSkinnedBufferRings[slot] = preSkinnedBufferRings[slot].filter { live.contains($0.key.streamID) }
        }
    }

    /// Streams with cached pre-skin output in any frame slot.
    var cachedPreSkinStreamCount: Int {
        Set(preSkinnedBufferRings.flatMap { $0.keys.map(\.streamID) }).count
    }

    /// Test hook: called on the encoding thread just before it waits for an in-flight slot.
    var testHookBeforeInflightWait: (() -> Void)?

    /// Waits until the GPU has retired a frame, freeing a uniform buffer in the ring.
    private func waitForInflightSlot() {
        testHookBeforeInflightWait?()
        _ = inflightSemaphore.wait(timeout: .distantFuture)
    }

    private func drawCore(viewport: ViewportSource, commandBuffer: MTLCommandBuffer, mode: DrawExecutionMode) {
        // DEBUG: Confirm we're in drawCore
        if frameCounter <= 2 || frameCounter % 60 == 0 {
            vrmLog("[VRMRenderer] drawCore() executing, frame \(frameCounter)")
            vrmLog("[VRMRenderer] useOrthographic = \(useOrthographic)")
        }

        let simulate = !compositorSkipSimulation
        drawUVAnimationTime = Float(uvAnimationTime)
        if simulate && !compositorHeldSlot {
            waitForInflightSlot()
            if compositorDeferCompletion {
                compositorHeldSlot = true
            }
        }

        if simulate {
            // Start performance tracking
            performanceTracker?.beginFrame()

            // Start frame validation
            strictValidator?.beginFrame()
        }

        guard let model = model else {
            vrmLog("[VRMRenderer] No model loaded!")
            if simulate {
                inflightSemaphore.signal()
                compositorHeldSlot = false
            }
            return
        }

        // LOCK THE MODEL: Prevent animation updates while we encode draw commands
        let ownsModelLock = !compositeHoldsModelLock
        if ownsModelLock { model.lock.lock() }
        defer { if ownsModelLock { model.lock.unlock() } }

        vrmLog("[VRMRenderer] Model has \(model.nodes.count) nodes, \(model.meshes.count) meshes")

        if simulate {
            // Revision-driven synchronization (frozen across stereo compositor eyes when simulate == false).
            let currentModelID = ObjectIdentifier(model)
            if syncedModelID != currentModelID {
                syncedModelID = currentModelID
                lastTopologyRevision = model.topologyRevision
                lastMaterialRevision = model.materialRevision
                lastGeometryRevision = model.geometryRevision
                lastSkinLayoutRevision = model.skinLayoutRevision
                lastSkinContentRevision = model.skinContentRevision
                lastPhysicsRevision = model.physicsRevision
                lastLegacyHeuristicsFlag = config.legacyMaterialHeuristics
                cacheNeedsRebuild = true
                cachedRenderItems = nil
                contactShadowMeshCache = nil
                hairHighlightMaterialsKey = nil
                hairProfileMaterialsKey = nil
                if hairQuality != .off || hairProfile != .off {
                    applyHairProfileRuntimeSettingsLocked(model: model, invalidateCache: false)
                }
                morphedBuffers.removeAll(keepingCapacity: true)
                compositorMorphedBuffers.removeAll(keepingCapacity: true)
                activePreSkinnedBuffers.removeAll(keepingCapacity: true)
                compositorPreSkinnedBuffers.removeAll(keepingCapacity: true)
                for slot in 0..<preSkinnedBufferRings.count {
                    preSkinnedBufferRings[slot].removeAll(keepingCapacity: true)
                }
                lastMorphWeightsFingerprint = nil
                expressionController?.refreshBaseMaterialColors(from: model)
            } else {
                let topologyChanged = (model.topologyRevision != lastTopologyRevision)
                    || (config.legacyMaterialHeuristics != lastLegacyHeuristicsFlag)
                if topologyChanged {
                    lastTopologyRevision = model.topologyRevision
                    lastLegacyHeuristicsFlag = config.legacyMaterialHeuristics
                    cacheNeedsRebuild = true
                    cachedRenderItems = nil
                    contactShadowMeshCache = nil
                    hairHighlightMaterialsKey = nil
                    hairProfileMaterialsKey = nil
                    if hairQuality != .off || hairProfile != .off {
                        applyHairProfileRuntimeSettingsLocked(model: model, invalidateCache: false)
                    }
                    morphedBuffers.removeAll(keepingCapacity: true)
                    compositorMorphedBuffers.removeAll(keepingCapacity: true)
                    activePreSkinnedBuffers.removeAll(keepingCapacity: true)
                    compositorPreSkinnedBuffers.removeAll(keepingCapacity: true)
                    for slot in 0..<preSkinnedBufferRings.count {
                        preSkinnedBufferRings[slot].removeAll(keepingCapacity: true)
                    }
                    lastMorphWeightsFingerprint = nil
                    pruneStreamCachesLocked(model)
                    lastGeometryRevision = model.geometryRevision
                    expressionController?.refreshBaseMaterialColors(from: model)
                    lastMaterialRevision = model.materialRevision
                } else if model.materialRevision != lastMaterialRevision {
                    lastMaterialRevision = model.materialRevision
                    expressionController?.refreshBaseMaterialColors(from: model)
                }
                if model.geometryRevision != lastGeometryRevision {
                    // Every vertex upload starts a new stream, so repeated edits would
                    // otherwise keep the output buffers of every superseded one.
                    lastGeometryRevision = model.geometryRevision
                    contactShadowMeshCache = nil
                    pruneStreamCachesLocked(model)
                    lastMorphWeightsFingerprint = nil
                }
            }
            expressionController?.ensureWeightsUpdated()

            // CRITICAL: Update world transforms for all nodes.
            // This must be done before rendering to calculate proper positions UNLESS the
            // host has already done it (e.g. via AnimationPlayer.update, which calls
            // model.updateNodeTransforms internally). Hosts that always tick per-frame can
            // opt out via `skipPreDrawTransformUpdate`.
            if !skipPreDrawTransformUpdate {
                performanceTracker?.beginPhase(.transformUpdate)
                model.updateNodeTransformsHierarchyOnly()
                if !model.nodeConstraints.isEmpty {
                    referenceConstraintSolver.solve(constraints: model.nodeConstraints, nodes: model.nodes)
                    model.updateNodeTransformsHierarchyOnly()
                }
                performanceTracker?.endPhase(.transformUpdate)
            }

            // DEBUG: Check if transforms are actually set
            if frameCounter <= 2 {
                for (idx, node) in model.nodes.prefix(5).enumerated() {
                    let local = node.localMatrix.columns.3
                    let world = node.worldMatrix.columns.3
                    vrmLog("[TRANSFORM DEBUG] Node \(idx) '\(node.name ?? "unnamed")': local=(\(local.x),\(local.y),\(local.z)) world=(\(world.x),\(world.y),\(world.z))")
                }
            }

            // Get the next uniform buffer in the ring
            currentUniformBufferIndex = (currentUniformBufferIndex + 1) % Self.maxBufferedFrames
            // Grow the ring slot if a multi-view compositor frame exceeds its capacity.
            let requiredUniformBytes = max(Self.defaultUniformViewCapacity, compositorViewCount) * Self.uniformViewSliceStride
            if currentUniformBufferIndex < uniformsBuffers.count,
               uniformsBuffers[currentUniformBufferIndex].length < requiredUniformBytes,
               let grown = device.makeBuffer(length: requiredUniformBytes, options: .storageModeShared) {
                grown.label = "Uniform Buffer \(currentUniformBufferIndex)"
                uniformsBuffers[currentUniformBufferIndex] = grown
            }
        }
        guard currentUniformBufferIndex < uniformsBuffers.count else {
            vrmLog("[VRMRenderer] No uniform buffer available at index \(currentUniformBufferIndex)")
            if simulate {
                inflightSemaphore.signal()
                compositorHeldSlot = false
            }
            return
        }
        let uniformsBuffer = uniformsBuffers[currentUniformBufferIndex]
        let uniformOffset = compositorViewIndex * Self.uniformViewSliceStride
        guard uniformOffset + MemoryLayout<Uniforms>.size <= uniformsBuffer.length else {
            vrmLog("[VRMRenderer] Uniform buffer too small for view \(compositorViewIndex)")
            if simulate {
                inflightSemaphore.signal()
                compositorHeldSlot = false
            }
            return
        }

        // Validate pipeline states in strict mode
        if strict != .off {
            do {
                try strictValidator?.validatePipelineState(opaquePipelineState, name: "opaque_pipeline")
                try strictValidator?.validateUniformBuffer(uniformsBuffer, requiredSize: uniformOffset + MemoryLayout<Uniforms>.size)
                if morphTargetSystem?.morphAccumulatePipelineState == nil {
                    throw StrictModeError.missingComputeFunction(name: "morph_accumulate")
                }
            } catch {
                if strict == .fail {
                    if simulate {
                        inflightSemaphore.signal()
                        compositorHeldSlot = false
                    }
                    vrmLog("❌ [VRMRenderer] Draw validation failed: \(error)")
                    // The slot is released; encoding the frame anyway would
                    // double-signal once the command buffer completes.
                    return
                } else {
                    vrmLog("⚠️ [VRMRenderer] Draw validation warning: \(error)")
                }
            }
        } else {
            // Non-strict: a missing pipeline means setup failed earlier (e.g.
            // the bundled metallib didn't load — issue #336). Skip the frame
            // loudly instead of wedging the host in an assert at first draw.
            guard pipelinesReadyForDraw() else {
                if simulate {
                    inflightSemaphore.signal()
                    compositorHeldSlot = false
                }
                return
            }
        }

        let allSkins = model.allSkinsLocked()
        let hasSkinning = !allSkins.isEmpty

        if !hasLoggedSpringBone {
            vrmLog("[VRMRenderer] Draw called: enableSpringBone=\(enableSpringBone), springBone=\(model.springBone != nil ? "exists" : "nil"), springBoneComputeSystem=\(springBoneComputeSystem != nil ? "exists" : "nil")")
            hasLoggedSpringBone = true
        }

        var frameDeltaTime: Float = 1.0 / 60.0
        let morphedBuffers: [MorphKey: MTLBuffer]
        let preSkinnedBuffers: [PreSkinStreamKey: MTLBuffer]

        // Rigid children read their live matrices in every render pass. Release
        // the pose only after encoding, while the model lock is still held.
        var armPose: [(VRMNode, simd_quatf)] = []
        defer {
            if !armPose.isEmpty {
                for (node, rotation) in armPose { node.rotation = rotation }
                for contact in frameArmContacts { model.nodes[safe: contact.upper]?.updateWorldTransform() }
                model.updateAttachmentWorldTransformsLocked()
            }
        }

        if simulate {
            frameMaterialSlotCursor = 0
            materialSlotEpoch &+= 1
            baseMToonUniformsByMaterial.removeAll(keepingCapacity: true)

            let (clampedDeltaTime, physicsDelta) = simulationTimesteps(at: CACurrentMediaTime())
            frameDeltaTime = clampedDeltaTime
            uvAnimationTime += TimeInterval(clampedDeltaTime)

            synchronizeSpringBoneDataLocked(model)

            var localComputeEncoder: MTLComputeCommandEncoder?
            let encodeIntoExternalCompute: Bool
            if case .computeOnly = mode {
                encodeIntoExternalCompute = true
            } else {
                encodeIntoExternalCompute = false
            }

            func withActiveComputeEncoder(_ body: (inout MTLComputeCommandEncoder?) -> Void) {
                if case .computeOnly(let ptr) = mode {
                    body(&ptr.pointee)
                } else {
                    body(&localComputeEncoder)
                }
            }

            let hasActiveSpringBone = enableSpringBone && model.hasAnySpringBoneLocked() && model.springBoneBuffers != nil

            if hasActiveSpringBone, enhancedContactsActive,
               let system = springBoneComputeSystem, system.hasForeignColliderGroup {
                frameArmContacts = system.peerArmContacts
            } else {
                frameArmContacts = []
            }
            armPose = applyArmContacts(to: model)

            if hasActiveSpringBone && !crowdSkipsPhysicsStep {
                performanceTracker?.beginPhase(.springBone)
                updateSpringBoneForces(deltaTime: clampedDeltaTime)

                // Run GPU physics simulation. In the default (async) path every
                // substep is encoded into the renderer's shared compute encoder on
                // its own command buffer, so there are no extra makeCommandBuffer +
                // commit round trips per frame. `writeBonesToNodes` then consumes the
                // snapshot the addCompletedHandler populated for the *previous*
                // frame — a one-frame physics lag during fast head motion (#267).
                //
                // When `config.synchronousSpringBone` is set, spring-bone runs in its
                // own command buffer that we commit and wait on here, so the snapshot
                // populated by the completion handler is for *this* frame before
                // writeBonesToNodes consumes it.
                if let springBoneCompute = springBoneComputeSystem {
                    springBoneCompute.integrationMode = springBoneIntegrationMode
                    springBoneCompute.collisionPolicy = springBoneCollisionPolicy
                    springBoneCompute.locomotionAirflowMode = springBoneLocomotionAirflowMode
                    springBoneCompute.captureReferenceTrace = captureSpringBoneReferenceTrace
                    springBoneCompute.setChainTravelLimits(springBoneChainTravelLimits)
                    springBoneCompute.performanceTracker = performanceTracker
                    if recordSpringBoneSolverTrace {
                        springBoneCompute.beginSolverTraceFrame(deltaTime: physicsDelta)
                    }
                    if config.synchronousSpringBone {
                        springBoneCompute.update(model: model,
                                                 deltaTime: physicsDelta,
                                                 commandBuffer: nil)
                        springBoneCompute.waitForPendingFrame()
                        springBoneCompute.writeBonesToNodes(model: model)
                    } else {
                        withActiveComputeEncoder { sharedComputeEncoder in
                            springBoneCompute.updateSharingEncoder(
                                model: model,
                                deltaTime: physicsDelta,
                                commandBuffer: commandBuffer,
                                sharedEncoder: &sharedComputeEncoder,
                                frameBufferSlot: currentUniformBufferIndex
                            )
                        }
                        // `writeBonesToNodes` propagates every mutated chain node and
                        // its descendants directly, so a second full-skeleton walk over
                        // untouched bones is redundant.
                        springBoneCompute.writeBonesToNodes(model: model)
                    }
                    performanceTracker?.recordSleepingBones(springBoneCompute.sleepingBoneCount)
                }
                performanceTracker?.endPhase(.springBone)
            }

            if let lookAtController = lookAtController, lookAtController.enabled {
                lookAtController.cameraPosition = Uniforms.extractCameraWorldPosition(from: viewMatrix)
                lookAtController.update(deltaTime: frameDeltaTime)
            }

            model.updateAttachmentWorldTransformsLocked()

            if hasSkinning || lastSkinLayoutRevision != model.skinLayoutRevision || lastSkinContentRevision != model.skinContentRevision {
                skinningSystem?.syncForSkins(
                    allSkins,
                    layoutRevision: model.skinLayoutRevision,
                    contentRevision: model.skinContentRevision
                )
                lastSkinLayoutRevision = model.skinLayoutRevision
                lastSkinContentRevision = model.skinContentRevision
            }

            if hasSkinning {
                skinningSystem?.beginFrame(bufferIndex: currentUniformBufferIndex)
                performanceTracker?.beginPhase(.skinPalette)
                if isAnimationActive || !armPose.isEmpty || hadPeerArmPose {
                    skinningSystem?.markSkinsDirtyIfJointsMoved(allSkins)
                }
                hadPeerArmPose = !armPose.isEmpty
                for skin in allSkins {
                    skinningSystem?.updateJointMatrices(for: skin)
                }
                performanceTracker?.endPhase(.skinPalette)
                skinningSystem?.markAllSkinsUpdated(frameNumber: frameCounter)
            }

            performanceTracker?.beginPhase(.morphSetup)
            var computedMorphs: [MorphKey: MTLBuffer] = [:]
            withActiveComputeEncoder { sharedComputeEncoder in
                computedMorphs = encodeMorphTargetsCompute(
                    commandBuffer: commandBuffer,
                    sharedEncoder: &sharedComputeEncoder
                )
            }
            performanceTracker?.endPhase(.morphSetup)

            var computedPreSkinned: [PreSkinStreamKey: MTLBuffer] = [:]
            if hasSkinning {
                withActiveComputeEncoder { sharedComputeEncoder in
                    computedPreSkinned = encodePreSkinnedStreams(
                        model: model,
                        morphedBuffers: computedMorphs,
                        commandBuffer: commandBuffer,
                        sharedEncoder: &sharedComputeEncoder
                    )
                }
            } else {
                activePreSkinnedBuffers.removeAll(keepingCapacity: true)
            }

            if hairProfile.enableMeshShaderStrands && hairProfile.strandDensityScale > 0 && !model.hairStrandInstances.isEmpty {
                var strandUniforms = uniforms
                strandUniforms.lightDirection = storedLightDirections.0
                strandUniforms.light1Direction = storedLightDirections.1
                strandUniforms.light2Direction = storedLightDirections.2
                switch lightNormalizationMode {
                case .automatic, .disabled: strandUniforms.lightNormalizationFactor = 1.0
                case .manual(let factor): strandUniforms.lightNormalizationFactor = max(0.0, factor)
                case .radiometric: strandUniforms.lightNormalizationFactor = .pi
                }
                switch viewport {
                case .explicit(let size):
                    strandUniforms.viewportSize = SIMD2<Float>(Float(size.width), Float(size.height))
                case .view(let view):
                    let size = MainActor.assumeIsolated { view.drawableSize }
                    strandUniforms.viewportSize = SIMD2<Float>(Float(size.width), Float(size.height))
                }
                let shadowVP = hairProfile.enableHairShadow
                    ? VRMHairShadowPass.computeHeadShadowViewProjectionLocked(model: model, keyLightDirection: storedLightDirections.0)
                    : matrix_identity_float4x4
                let shadowTexel: Float = hairProfile.enableHairShadow
                    ? (1.0 / Float(max(128, min(hairProfile.hairShadowResolution, 1024))))
                    : 0.0
                if let strandSys = ensureHairStrandSystemIfNeeded() {
                    withActiveComputeEncoder { sharedComputeEncoder in
                        strandSys.encodeSkinningLocked(
                            model: model,
                            profile: hairProfile,
                            rendererUniforms: strandUniforms,
                            viewMatrix: viewMatrix,
                            projectionMatrix: projectionMatrix,
                            shadowViewProjection: shadowVP,
                            shadowTexelSize: shadowTexel,
                            frameSlot: currentUniformBufferIndex,
                            commandBuffer: commandBuffer,
                            sharedEncoder: &sharedComputeEncoder
                        )
                    }
                }
            } else if let strandSys = hairStrandSystem {
                strandSys.clearAll()
            }

            if !encodeIntoExternalCompute {
                localComputeEncoder?.endEncoding()
            }

            compositorMorphedBuffers = computedMorphs
            compositorPreSkinnedBuffers = computedPreSkinned
            morphedBuffers = computedMorphs
            preSkinnedBuffers = computedPreSkinned

            if hairProfile.enableHairShadow {
                switch mode {
                case .full:
                    encodeHairShadowPassLocked(commandBuffer: commandBuffer, model: model)
                case .computeOnly:
                    hairShadowPass?.resetFrame()
                case .renderIntoShared:
                    break
                }
            } else {
                hairShadowPass?.resetFrame()
            }
        } else {
            armPose = applyArmContacts(to: model)
            if !armPose.isEmpty { model.updateAttachmentWorldTransformsLocked() }
            morphedBuffers = compositorMorphedBuffers
            preSkinnedBuffers = compositorPreSkinnedBuffers
        }

        if case .computeOnly = mode {
            return
        }

        let encoder: MTLRenderCommandEncoder
        let ownsRenderEncoder: Bool
        switch mode {
        case .full(let renderPassDescriptor):
            guard let created = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor) else {
                if strict != .off {
                    do {
                        try strictValidator?.handle(.encoderCreationFailed(type: "render"))
                    } catch {
                        vrmLog("❌ [VRMRenderer] Failed to create render encoder: \(error)")
                    }
                }
                if simulate && !compositorDeferCompletion {
                    inflightSemaphore.signal()
                }
                return
            }
            encoder = created
            ownsRenderEncoder = true
        case .renderIntoShared(let sharedEncoder):
            encoder = sharedEncoder
            ownsRenderEncoder = false
        case .computeOnly:
            return
        }
        encoderStateCache.reset()

        var totalMeshesWithNodes = 0
        var totalPrimitivesDrawn = 0
        var totalTriangles = 0

        encoderStateCache.setDepthStencilState(encoder, opaqueDepthState)
        encoderStateCache.setCullMode(encoder, .back)
        encoderStateCache.setFrontFacing(encoder, .counterClockwise)

        uniforms.viewMatrix = viewMatrix
        uniforms.projectionMatrix = projectionMatrix

        let frameFrustum = Frustum(viewProjection: simd_mul(projectionMatrix, viewMatrix))
        let skinnedWorldAABB = skinnedAvatarWorldAABBLocked(model)
        let skinnedAvatarCulled = frameFrustum.cullsAABB(
            min: skinnedWorldAABB.min,
            max: skinnedWorldAABB.max
        )
        var culledThisFrame = 0

        // Use stored light directions directly (world-space lighting)
        // Camera-following lights caused washout - reverting to fixed world-space
        uniforms.lightDirection = storedLightDirections.0
        uniforms.light1Direction = storedLightDirections.1
        uniforms.light2Direction = storedLightDirections.2

        // Lighting colors are configured via setup3PointLighting() or setLight()
        // Ambient color default is set in Uniforms struct initialization
        // Get viewport size from view
        let viewportSize: CGSize
        switch viewport {
        case .explicit(let size):
            // drawOffscreen(to:...) path — no view involved at all, so nothing
            // here touches the main actor.
            viewportSize = size
        case .view(let view):
            // Real MTKView requires main actor isolation. Only reachable
            // from the @MainActor entry points, which is why the explicit
            // case above must not route through here.
            viewportSize = MainActor.assumeIsolated { view.drawableSize }
        }
        uniforms.viewportSize = SIMD2<Float>(Float(viewportSize.width), Float(viewportSize.height))
        // Set debug mode (0=off, 1=UV, 2=hasBaseColorTexture, 3=baseColorFactor)
        uniforms.debugUVs = debugUVs

        // DEBUG: Log what's being set to track UV debug issue
        if frameCounter <= 2 {
            vrmLog("[UNIFORMS] Setting debugUVs uniform to \(uniforms.debugUVs)")
        }

        // Calculate light normalization factor based on mode
        switch lightNormalizationMode {
        case .automatic:
            // Shader handles energy conservation internally via intensity-weighted lighting
            uniforms.lightNormalizationFactor = 1.0
        case .disabled:
            uniforms.lightNormalizationFactor = 1.0
        case .manual(let factor):
            uniforms.lightNormalizationFactor = max(0.0, factor)  // Clamp to non-negative
        case .radiometric:
            // π cancels the shader's BRDF_LAMBERT_NORM (1/π). Caller is asserting
            // that authored intensity is radiometric (UniVRM Built-in RP / three-vrm
            // post-π convention). See `LightNormalizationMode.radiometric` doc.
            uniforms.lightNormalizationFactor = .pi
        }

        // Pipe the additive directional rim toggle + power through to the
        // shader. The shader gates on `> 0.5`.
        uniforms.additiveDirectionalRimEnabled = additiveDirectionalRimEnabled ? 1.0 : 0.0
        uniforms.additiveDirectionalRimPower = additiveDirectionalRimPower

        // Camera mode for first-person vertex culling (0 = third-person, 1 = first-person).
        uniforms.cameraMode = cameraMode == .firstPerson ? 1 : 0

        // Materialization spawn effect (VMK#materialize). A disabled config,
        // progress >= 1 or a nil struct uploads the inert sentinel (x = 1,
        // style = 0).
        if config.enableMaterialization, let mat = materialization, mat.clampedProgress < 1.0 {
            uniforms.materializeParams = SIMD4<Float>(
                mat.clampedProgress,
                Float(mat.style.rawValue),
                mat.heightRange.lowerBound,
                mat.heightRange.upperBound)
            uniforms.materializeColor_packed = SIMD4<Float>(
                mat.color.x, mat.color.y, mat.color.z, mat.seed)
            let origin = mat.resolvedOrigin
            uniforms.materializeOrigin_packed = SIMD4<Float>(
                origin.x, origin.y, origin.z, mat.encodedBoilPhase)
        } else {
            uniforms.materializeParams = SIMD4<Float>(1.0, 0.0, 0.0, 1.0)
        }

        // #197 opt-in dual-quaternion skinning (default off = LBS reference).
        uniforms.useDualQuaternionSkinning = config.dualQuaternionSkinning ? 1.0 : 0.0

        // VRM version drives the toon-ramp NdotL convention in MToonShader.metal:
        // VRM 1.0 uses raw dot(N,L) (spec-correct); VRM 0.x keeps Half-Lambert.
        uniforms.vrmVersion = (model.specVersion == .v1_0) ? 1 : 0

        // DEBUG: Log lighting values to verify 3-point lighting is configured
        #if DEBUG
        if frameCounter % 60 == 0 {  // Log every second at 60fps
            vrmLog("[Lighting] Frame \(frameCounter) GPU upload:")
            vrmLog("  Light 0 (key):  dir=\(uniforms.lightDirection), color=\(uniforms.lightColor)")
            vrmLog("  Light 1 (fill): dir=\(uniforms.light1Direction), color=\(uniforms.light1Color)")
            vrmLog("  Light 2 (rim):  dir=\(uniforms.light2Direction), color=\(uniforms.light2Color)")
            vrmLog("  Ambient: \(uniforms.ambientColor)")
            vrmLog("  Normalization: \(uniforms.lightNormalizationFactor) (mode: \(lightNormalizationMode))")
        }
        #endif

        // Ensure uniformsBuffer holds identity model/normal matrices so all
        // skinned draws can bind uniformsBuffer directly instead of calling
        // setVertexBytes(496 bytes) on every draw.
        uniforms.modelMatrix = matrix_identity_float4x4
        uniforms.normalMatrix = matrix_identity_float4x4

        // Copy uniforms to the current view's slice in the ring buffer
        uniformsBuffer.contents()
            .advanced(by: uniformOffset)
            .copyMemory(from: &uniforms, byteCount: MemoryLayout<Uniforms>.size)

        // ALPHA MODE QUEUING: Collect all primitives and sort by alpha mode
        // PERFORMANCE OPTIMIZATION: Use cached render items if available
        performanceTracker?.beginPhase(.renderItemBuild)
        var allItems: [RenderItem]

        if let cached = cachedRenderItems, !cacheNeedsRebuild {
            // Release extra ref before optional in-place transparent tail sort to avoid CoW.
            cachedRenderItems = nil
            allItems = cached
            if frameCounter % 300 == 0 {
                vrmLog("[VRMRenderer] 🚀 PERF: Using cached render items (\(allItems.count) items)")
            }
        } else {
            // Build render items from scratch
            if frameCounter % 60 == 0 {
                vrmLog("[VRMRenderer] 🔨 Building render item cache...")
            }

            let allContents = model.allSceneContentsLocked()
            let estimatedPrimitiveCount = allContents.reduce(0) { sum, content in
                sum + content.meshes.reduce(0) { $0 + $1.primitives.count }
            }
            allItems = []
            allItems.reserveCapacity(estimatedPrimitiveCount)

            let firstPersonLookup = firstPersonAnnotationLookup(in: model)
            let useLegacyHeuristics = config.legacyMaterialHeuristics

            var opaqueCount = 0
            var maskCount = 0
            var blendCount = 0
            var faceSkinCount = 0
            var faceEyebrowCount = 0
            var faceEyelineCount = 0
            var faceEyeCount = 0
            var faceHighlightCount = 0
            var globalPrimitiveIndex = 0

            for content in allContents {
                let attachment = content as? VRMAttachmentInstance
                for (nodeIndex, node) in content.nodes.enumerated() {
                    if frameCounter <= 2 {
                        vrmLog("[NODE SCAN] Node \(nodeIndex) '\(node.name ?? "unnamed")': mesh=\(node.mesh ?? -1)")
                    }

                    guard let meshIndex = node.mesh,
                          meshIndex >= 0,
                          meshIndex < content.meshes.count else {
                        continue
                    }

                    let mesh = content.meshes[meshIndex]
                    if frameCounter < 2 {
                        vrmLog("[DRAW LIST] Node[\(nodeIndex)] '\(node.name ?? "?")' → mesh[\(meshIndex)] '\(mesh.name ?? "?")' skin=\(node.skin ?? -1)")
                    }
                    totalMeshesWithNodes += 1

                    for (primIdxInMesh, primitive) in mesh.primitives.enumerated() {
                        let material = primitive.materialIndex.flatMap { idx in
                            (idx >= 0 && idx < content.materials.count) ? content.materials[idx] : nil
                        }
                        let alphaMode = material?.alphaMode ?? .opaque
                        let materialName = material?.name ?? "unnamed"
                        let nodeName = node.name ?? "unnamed"
                        let meshName = mesh.name ?? "unnamed_mesh"

                        let materialNameLower = materialName.lowercased()
                        let nodeNameLower = nodeName.lowercased()
                        let meshNameLower = meshName.lowercased()

                        let originalDoubleSided = material?.doubleSided ?? false
                        let originalAlphaCutoff = material?.alphaCutoff ?? 0.5
                        let materialRenderQueue = material?.renderQueue ?? 2000
                        let isTransparentWithZWrite = material?.isTransparentWithZWrite ?? false

                        // First-person annotation filter (VRMC_vrm-1.0 §firstPerson).
                        let fpAnnotation = attachment?.firstPersonFlag ?? (firstPersonLookup[nodeIndex] ?? .auto)
                        if !shouldRenderPrimitive(annotation: fpAnnotation, cameraMode: cameraMode) {
                            globalPrimitiveIndex += 1
                            continue
                        }

                        var item: RenderItem
                        if useLegacyHeuristics && attachment == nil {
                            let isFaceMaterial = materialNameLower.contains("face") || materialNameLower.contains("eye") ||
                                                nodeNameLower.contains("face") || nodeNameLower.contains("eye") ||
                                                (materialNameLower.contains("body") && !materialNameLower.contains("face")) ||
                                                materialNameLower.contains("cloth") || materialNameLower.contains("tops") ||
                                                materialNameLower.contains("bottoms") || materialNameLower.contains("skirt") ||
                                                materialNameLower.contains("shorts") || materialNameLower.contains("pants") ||
                                                materialNameLower.contains("lace") || materialNameLower.contains("collar") ||
                                                materialNameLower.contains("ribbon") || materialNameLower.contains("frill") ||
                                                materialNameLower.contains("ruffle")
                            let isEyeMaterial = materialNameLower.contains("eye") && !materialNameLower.contains("brow")
                            let isBodyMaterial = materialNameLower.contains("body") || materialNameLower.contains("skin") ||
                                                 nodeNameLower.contains("body") || meshNameLower.contains("body")
                            let nodeOrMeshIsFace = nodeNameLower.contains("face") || nodeNameLower.contains("eye") ||
                                                  meshNameLower.contains("face") || meshNameLower.contains("eye")

                            item = RenderItem(
                                content: content,
                                attachment: attachment,
                                node: node,
                                mesh: mesh,
                                primitive: primitive,
                                alphaMode: alphaMode,
                                materialName: materialName,
                                meshIndex: meshIndex,
                                effectiveAlphaMode: alphaMode,
                                effectiveDoubleSided: originalDoubleSided,
                                effectiveAlphaCutoff: originalAlphaCutoff,
                                faceCategory: nil,
                                materialNameLower: materialNameLower,
                                nodeNameLower: nodeNameLower,
                                meshNameLower: meshNameLower,
                                isFaceMaterial: isFaceMaterial,
                                isEyeMaterial: isEyeMaterial,
                                isBodyMaterial: isBodyMaterial,
                                effectiveAlphaModeRaw: 0,
                                selectedCullMode: .back,
                                renderOrder: 0,
                                materialRenderQueue: materialRenderQueue,
                                primitiveIndex: globalPrimitiveIndex,
                                primIdxInMesh: primIdxInMesh
                            )

                            if nodeOrMeshIsFace {
                                item.effectiveDoubleSided = true
                                if let material, item.materialNameLower.contains("skin") && item.effectiveAlphaMode == .mask {
                                    item.effectiveAlphaCutoff = max(0.5, material.alphaCutoff)
                                }
                            }

                            let isBodyOrSkinMaterial = materialNameLower.contains("body") || materialNameLower.contains("skin")
                            if isBodyOrSkinMaterial && !item.isFaceMaterial && item.effectiveAlphaMode == .mask {
                                item.effectiveAlphaMode = .opaque
                            }

                            if item.isFaceMaterial {
                                if item.materialNameLower.contains("body") && !item.materialNameLower.contains("face") {
                                    item.faceCategory = "body"
                                    item.renderOrder = 0
                                } else if item.materialNameLower.contains("lace") || item.materialNameLower.contains("collar") ||
                                          item.materialNameLower.contains("ribbon") || item.materialNameLower.contains("frill") ||
                                          item.materialNameLower.contains("ruffle") {
                                    item.faceCategory = "transparentZWrite"
                                    item.renderOrder = 8
                                } else if item.materialNameLower.contains("cloth") || item.materialNameLower.contains("tops") ||
                                          item.materialNameLower.contains("bottoms") || item.materialNameLower.contains("skirt") ||
                                          item.materialNameLower.contains("shorts") || item.materialNameLower.contains("pants") {
                                    item.faceCategory = "clothing"
                                    item.renderOrder = 8
                                } else if item.materialNameLower.contains("mouth") || item.materialNameLower.contains("lip") {
                                    item.faceCategory = "faceOverlay"
                                    item.renderOrder = 2
                                    faceSkinCount += 1
                                } else if item.materialNameLower.contains("skin") || (item.materialNameLower.contains("face") && !item.materialNameLower.contains("eye")) {
                                    item.faceCategory = "skin"
                                    item.renderOrder = 1
                                    faceSkinCount += 1
                                } else if item.materialNameLower.contains("brow") {
                                    item.faceCategory = "eyebrow"
                                    item.renderOrder = 2
                                    faceEyebrowCount += 1
                                } else if item.materialNameLower.contains("line") || item.materialNameLower.contains("lash") {
                                    item.faceCategory = "eyeline"
                                    item.renderOrder = 3
                                    faceEyelineCount += 1
                                } else if item.materialNameLower.contains("highlight") {
                                    item.faceCategory = "highlight"
                                    item.renderOrder = 6
                                    faceHighlightCount += 1
                                } else if item.materialNameLower.contains("eye") {
                                    item.faceCategory = "eye"
                                    item.renderOrder = 5
                                    faceEyeCount += 1
                                } else {
                                    item.faceCategory = "skin"
                                    item.renderOrder = 1
                                    faceSkinCount += 1
                                }

                                switch item.faceCategory {
                                case "eye":
                                    item.effectiveAlphaMode = .opaque
                                    item.effectiveDoubleSided = true
                                case "highlight":
                                    item.effectiveAlphaMode = .blend
                                    item.effectiveDoubleSided = true
                                case "eyeline", "eyebrow":
                                    item.effectiveDoubleSided = true
                                default:
                                    break
                                }
                            } else {
                                item.renderOrder = VRMRenderer.nonFaceRenderOrder(
                                    alphaMode: item.effectiveAlphaMode, renderQueue: materialRenderQueue)
                                switch item.effectiveAlphaMode {
                                case .mask: maskCount += 1
                                case .blend: blendCount += 1
                                case .opaque: opaqueCount += 1
                                }
                            }
                        } else {
                            // Spec-driven v2.0 default: strictly honour glTF/VRM alphaMode,
                            // transparentWithZWrite, doubleSided, alphaCutoff, and renderQueue.
                            let bucket = VRMRenderer.specDrivenRenderOrder(
                                alphaMode: alphaMode,
                                transparentWithZWrite: isTransparentWithZWrite
                            )
                            item = RenderItem(
                                content: content,
                                attachment: attachment,
                                node: node,
                                mesh: mesh,
                                primitive: primitive,
                                alphaMode: alphaMode,
                                materialName: materialName,
                                meshIndex: meshIndex,
                                effectiveAlphaMode: alphaMode,
                                effectiveDoubleSided: originalDoubleSided,
                                effectiveAlphaCutoff: originalAlphaCutoff,
                                faceCategory: nil,
                                materialNameLower: materialNameLower,
                                nodeNameLower: nodeNameLower,
                                meshNameLower: meshNameLower,
                                isFaceMaterial: false,
                                isEyeMaterial: false,
                                isBodyMaterial: false,
                                effectiveAlphaModeRaw: 0,
                                selectedCullMode: .back,
                                renderOrder: bucket,
                                materialRenderQueue: materialRenderQueue,
                                primitiveIndex: globalPrimitiveIndex,
                                primIdxInMesh: primIdxInMesh
                            )
                            switch alphaMode {
                            case .mask: maskCount += 1
                            case .blend: blendCount += 1
                            case .opaque: opaqueCount += 1
                            }
                        }

                        item.effectiveAlphaModeRaw = item.effectiveAlphaMode.uniformRawValue
                        item.selectedCullMode = selectCullMode(
                            faceCategory: item.faceCategory,
                            alphaMode: item.effectiveAlphaMode,
                            isDoubleSided: item.effectiveDoubleSided
                        )

                        allItems.append(item)
                        globalPrimitiveIndex += 1
                    }
                }
            }

            vrmLog("[VRMRenderer] 🎨 Alpha queuing: opaque=\(opaqueCount), mask=\(maskCount), blend=\(blendCount)")

            if useLegacyHeuristics {
                viewZByIndex = [Float](repeating: .infinity, count: globalPrimitiveIndex)
                for item in allItems where item.materialRenderQueue >= 2500 {
                    let worldPos = item.node.worldMatrix.columns.3
                    viewZByIndex[item.primitiveIndex] = (viewMatrix * worldPos).z
                }
                allItems.sort { a, b in
                    if a.renderOrder != b.renderOrder {
                        return a.renderOrder < b.renderOrder
                    }
                    if a.materialRenderQueue != b.materialRenderQueue {
                        return a.materialRenderQueue < b.materialRenderQueue
                    }
                    if a.materialRenderQueue >= 2500 {
                        return viewZByIndex[a.primitiveIndex] < viewZByIndex[b.primitiveIndex]
                    }
                    return a.primitiveIndex < b.primitiveIndex
                }
            } else {
                // Static sort of all buckets (0=OPAQUE, 1=MASK, 2=BLEND+ZWrite, 3=BLEND).
                // The contiguous bucket == 3 tail is re-sorted per view below.
                allItems.sort { a, b in
                    if a.renderOrder != b.renderOrder {
                        return a.renderOrder < b.renderOrder
                    }
                    if a.materialRenderQueue != b.materialRenderQueue {
                        return a.materialRenderQueue < b.materialRenderQueue
                    }
                    return a.primitiveIndex < b.primitiveIndex
                }
            }

            if frameCounter <= 2 || allItems.count > 50 {
                vrmLog("[RENDER ITEMS] Total: \(allItems.count) (opaque=\(opaqueCount), mask=\(maskCount), blend=\(blendCount))")
            }

            cacheNeedsRebuild = false
        } // End of cache rebuild block

        // Per-view back-to-front Z-sorting for spec-driven BLEND (no Z-write) tail.
        // Runs on every view (including cache hits and each stereo compositor eye)
        // using the transformed primitive bounds center.
        if !config.legacyMaterialHeuristics,
           let blendTailStart = allItems.firstIndex(where: { $0.renderOrder == 3 }),
           allItems.count - blendTailStart > 1 {
            var maxPrimIndex = 0
            for i in blendTailStart..<allItems.count {
                if allItems[i].primitiveIndex > maxPrimIndex {
                    maxPrimIndex = allItems[i].primitiveIndex
                }
            }
            if viewZByIndex.count <= maxPrimIndex {
                viewZByIndex = [Float](repeating: .infinity, count: maxPrimIndex + 1)
            }
            for i in blendTailStart..<allItems.count {
                let item = allItems[i]
                let localCenter = (item.primitive.localMin + item.primitive.localMax) * 0.5
                let worldCenter = item.node.worldMatrix * SIMD4<Float>(localCenter.x, localCenter.y, localCenter.z, 1.0)
                viewZByIndex[item.primitiveIndex] = (viewMatrix * worldCenter).z
            }
            allItems[blendTailStart...].sort { a, b in
                if a.materialRenderQueue != b.materialRenderQueue {
                    return a.materialRenderQueue < b.materialRenderQueue
                }
                let za = viewZByIndex[a.primitiveIndex]
                let zb = viewZByIndex[b.primitiveIndex]
                if za != zb {
                    return za < zb
                }
                return a.primitiveIndex < b.primitiveIndex
            }
        }
        cachedRenderItems = allItems
        performanceTracker?.endPhase(.renderItemBuild)

        // DEBUG SINGLE MESH MODE: Only render the first item for systematic testing
        // CRITICAL DEBUG: Log execution path to understand why workaround isn't triggered
        vrmLog("[WORKAROUND PATH] debugSingleMesh = \(debugSingleMesh), allItems.count = \(allItems.count)")

        let itemsToRender: [RenderItem]
        if debugSingleMesh {
            if let firstItem = allItems.first {
                itemsToRender = [firstItem]
                vrmLog("[DEBUG] 🔧 Debug single-mesh mode: rendering only '\(firstItem.materialName)' from mesh '\(firstItem.mesh.name ?? "unnamed")'")
            } else {
                itemsToRender = []
                vrmLog("[DEBUG] 🔧 Debug single-mesh mode: no items to render")
            }
        } else {
            itemsToRender = allItems
        }

        // CRITICAL: Log all items we're about to render to understand what's happening
        vrmLog("[WORKAROUND LOOP] Starting render loop with \(itemsToRender.count) items")

        // DRAW LIST BISECT: Filter by draw index if requested
        performanceTracker?.beginPhase(.commandEncode)
        var drawIndex = 0

        // Experimental opaque depth prepass (default off). When it runs, the
        // non-face opaque main draws switch to `.lessEqual` + no-write so early-Z
        // rejects occluded fragments instead of re-writing depth.
        var depthPrepassRan = false
        if config.enableDepthPrepass && !materializationUsesDiscard {
            performanceTracker?.beginPhase(.depthPrepass)
            depthPrepassRan = renderDepthPrepass(
                encoder: encoder,
                itemsToRender: itemsToRender,
                morphedBuffers: morphedBuffers,
                preSkinnedBuffers: preSkinnedBuffers,
                model: model,
                frustum: frameFrustum,
                skinnedAvatarCulled: skinnedAvatarCulled,
                hasSkinning: hasSkinning)
            performanceTracker?.endPhase(.depthPrepass)
        }

        // Optional contact shadow, drawn before any model geometry like part
        // of the ground: opaque geometry overdraws it, and translucent
        // surfaces and outline hulls (neither writes depth) composite over it
        // instead of being darkened by it.
        if config.enableContactShadows && !materializationUsesDiscard {
            performanceTracker?.beginPhase(.contactShadowPass)
            renderContactShadow(
                encoder: encoder,
                model: model,
                viewMatrix: viewMatrix,
                projectionMatrix: projectionMatrix,
                viewportSize: uniforms.viewportSize)
            performanceTracker?.endPhase(.contactShadowPass)
        }

        // Baseline sampler for draws whose material binds no base color
        // texture; materials that do override it per draw below.
        if let cachedSampler = defaultSamplerState {
            encoderStateCache.setFragmentSamplerState(encoder, cachedSampler, index: 0)
        }

        // Bind frame-constant vertex offset (always 0) once for the whole pass
        // instead of issuing setVertexBytes on every draw call.
        var initialVertexOffset: UInt32 = 0
        encoder.setVertexBytes(&initialVertexOffset, length: MemoryLayout<UInt32>.size, index: ResourceIndices.vertexOffsetBuffer)
        encoderStateCache.setFragmentBuffer(encoder, uniformsBuffer, offset: uniformOffset, index: 1)

        // Frame-constant specialization inputs hoisted out of the draw loop.
        let frameLightCount = MToonLightSpecialization.count(
            keyIntensity: uniforms.lightColor_packed.w,
            fillIntensity: uniforms.light1Color_packed.w,
            rimIntensity: uniforms.light2Color_packed.w
        )
        let usesDebugFrag = MToonDebugMode.usesDebugFragment(debugUVs)
        let willTrySpecialize = config.enableMToonFunctionConstants && !debugWireframe
        let hasAnyMorphedBuffers = !morphedBuffers.isEmpty
        var lastHasMorphedFlag: UInt32? = nil

        refreshHairHighlightMaterials(model: model)
        refreshHairProfileMaterials(model: model)
        lastEncodedHairStrandCount = 0
        var encodedUltraHairStrands = false
        let shouldDrawUltraHairStrands = hairProfile.enableMeshShaderStrands
            && hairProfile.strandDensityScale > 0
            && model.hairStrandInstances.contains(where: {
                !$0.isEffectivelyHidden
                    && $0.anchorNode?.isEffectivelyHidden != true
                    && shouldRenderPrimitive(annotation: $0.firstPersonFlag, cameraMode: cameraMode)
            })
        for index in 0..<itemsToRender.count {
            let item = itemsToRender[index]
            if shouldDrawUltraHairStrands && !encodedUltraHairStrands && item.renderOrder >= 3 {
                encodeUltraHairStrandsIntoMainPass(encoder: encoder, model: model)
                encodedUltraHairStrands = true
            }
            if item.attachment?.isHidden == true || item.primitive.isHidden || item.node.isEffectivelyHidden {
                continue
            }
            let meshName = item.mesh.name ?? "unnamed"
            let materialName = item.materialName

            // RENDER FILTER: Skip items that don't match the filter
            if let filter = renderFilter {
                let shouldRender: Bool
                switch filter {
                case .mesh(let name):
                    shouldRender = meshName == name
                case .material(let name):
                    shouldRender = materialName == name
                case .primitive(let primIndex):
                    shouldRender = item.primIdxInMesh == primIndex
                }

                if !shouldRender {
                    continue
                }

                if frameCounter == 1 {
                    let meshPrimIndex = item.primIdxInMesh
                    vrmLog("[FILTER] Rendering: mesh='\(meshName)', material='\(materialName)', primIndex=\(meshPrimIndex)")

                    // Log detailed primitive information once
                    let prim = item.primitive
                    vrmLog("\n━━━━━ FILTERED PRIMITIVE DETAILS ━━━━━")
                    vrmLog("Mesh: '\(meshName)'")
                    vrmLog("Material: '\(materialName)'")
                    vrmLog("Primitive index: \(meshPrimIndex)")
                    vrmLog("")

                    // Mode mapping
                    let modeStr: String
                    switch prim.primitiveType {
                    case .point: modeStr = "POINTS (0)"
                    case .line: modeStr = "LINES (1)"
                    case .lineStrip: modeStr = "LINE_STRIP (2)"
                    case .triangle: modeStr = "TRIANGLES (4)"
                    case .triangleStrip: modeStr = "TRIANGLE_STRIP (5)"
                    @unknown default: modeStr = "UNKNOWN"
                    }
                    vrmLog("Mode (glTF → Metal): \(modeStr) → \(prim.primitiveType)")

                    // Index type
                    let indexTypeStr = prim.indexType == .uint16 ? "uint16" : "uint32"
                    let indexElemSize = prim.indexType == .uint16 ? 2 : 4
                    vrmLog("Index type: \(indexTypeStr)")
                    vrmLog("Index count: \(prim.indexCount)")
                    vrmLog("Index buffer offset: \(prim.indexBufferOffset) bytes")

                    if let indexBuffer = prim.indexBuffer {
                        vrmLog("Index buffer length: \(indexBuffer.length) bytes")

                        // Assertions
                        assert(prim.indexBufferOffset % indexElemSize == 0,
                               "❌ Index buffer offset \(prim.indexBufferOffset) not aligned to element size \(indexElemSize)")
                        assert(prim.indexBufferOffset + prim.indexCount * indexElemSize <= indexBuffer.length,
                               "❌ Index buffer overflow: offset(\(prim.indexBufferOffset)) + count(\(prim.indexCount)) * elemSize(\(indexElemSize)) > buffer.length(\(indexBuffer.length))")

                        // Read first 24 indices
                        vrmLog("\nFirst 24 indices:")
                        let indicesToRead = min(24, prim.indexCount)
                        var indicesStr: [String] = []
                        var maxIndex = 0

                        if prim.indexType == .uint16 {
                            let base = indexBuffer.contents().advanced(by: prim.indexBufferOffset)
                            let indexPtr = base.bindMemory(to: UInt16.self, capacity: prim.indexCount)
                            for i in 0..<indicesToRead {
                                let idx = Int(indexPtr[i])
                                indicesStr.append("\(idx)")
                                maxIndex = max(maxIndex, idx)
                            }
                        } else {
                            let base = indexBuffer.contents().advanced(by: prim.indexBufferOffset)
                            let indexPtr = base.bindMemory(to: UInt32.self, capacity: prim.indexCount)
                            for i in 0..<indicesToRead {
                                let idx = Int(indexPtr[i])
                                indicesStr.append("\(idx)")
                                maxIndex = max(maxIndex, idx)
                            }
                        }
                        vrmLog("  [\(indicesStr.joined(separator: ", "))]")
                        vrmLog("  Max index in sample: \(maxIndex)")

                        // Check max index against vertex count
                        vrmLog("\nPOSITION.count (vertexCount): \(prim.vertexCount)")
                        assert(maxIndex < prim.vertexCount,
                               "❌ Max index \(maxIndex) >= vertex count \(prim.vertexCount)")

                        vrmLog("\n✅ All assertions passed")
                    } else {
                        vrmLog("❌ No index buffer!")
                    }

                    vrmLog("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
                }
            }

            // DRAW LIST BISECT: Check if this draw should be rendered
            if let drawUntil = drawUntil {
                if drawIndex > drawUntil {
                    continue
                }
            }

            if let drawOnlyIndex = drawOnlyIndex {
                if drawIndex != drawOnlyIndex {
                    drawIndex += 1
                    continue
                }
            }

            let prim = item.primitive
            let meshPrimIndex = item.primIdxInMesh

            if frameCounter < 2 {
                var skinIdxStr = "none"
                var paletteCountStr = "0"
                if let skinIndex = item.node.skin {
                    skinIdxStr = "\(skinIndex)"
                    if skinIndex >= 0 && skinIndex < item.content.skins.count {
                        paletteCountStr = "\(item.content.skins[skinIndex].joints.count)"
                    }
                }
                let positionSlot = prim.morphTargets.isEmpty ? 0 : 20
                let modeStr: String
                switch prim.primitiveType {
                case .point: modeStr = "POINTS"
                case .line: modeStr = "LINES"
                case .lineStrip: modeStr = "LINE_STRIP"
                case .triangle: modeStr = "TRIANGLES"
                case .triangleStrip: modeStr = "TRIANGLE_STRIP"
                @unknown default: modeStr = "UNKNOWN"
                }
                let indexTypeStr = prim.indexType == .uint16 ? "u16" : "u32"
                let psoLabel: String
                switch item.effectiveAlphaMode {
                case .opaque: psoLabel = "opaque"
                case .mask: psoLabel = "mask"
                case .blend: psoLabel = "blend"
                }
                vrmLog("[DRAW] i=\(drawIndex) mesh='\(meshName)' prim=\(meshPrimIndex) mat='\(materialName)' mode=\(modeStr) idx=\(indexTypeStr)/\(prim.indexBufferOffset)/\(prim.indexCount) skin=\(skinIdxStr)/\(paletteCountStr)/0 pso=\(psoLabel) pos_slot=\(positionSlot)")
            }

            // 🎯 DECISIVE CHECK: For draw index 14 (face.baked prim 0 - the WEDGE primitive), validate INDEX BUFFER
            if drawIndex == 14 && frameCounter <= 2 {
                vrmLog("")
                vrmLog("🔍 [DRAW 5 DECISIVE CHECK] Frame=\(frameCounter) - Validating index buffer and primitive mode...")

                // Check 1: Primitive mode
                let gltfModeStr: String
                switch prim.primitiveType {
                case .point: gltfModeStr = "POINTS (0)"
                case .line: gltfModeStr = "LINES (1)"
                case .lineStrip: gltfModeStr = "LINE_STRIP (3)"
                case .triangle: gltfModeStr = "TRIANGLES (4)"
                case .triangleStrip: gltfModeStr = "TRIANGLE_STRIP (5)"
                @unknown default: gltfModeStr = "UNKNOWN"
                }

                vrmLog("📐 [PRIMITIVE MODE]")
                vrmLog("   Stored primitiveType: \(gltfModeStr)")
                vrmLog("   IndexType: \(prim.indexType == .uint16 ? "uint16" : "uint32")")
                vrmLog("   Index buffer offset: \(prim.indexBufferOffset)")
                vrmLog("   Index count: \(prim.indexCount)")
                vrmLog("   Vertex count: \(prim.vertexCount)")

                // Check 2: Scan ALL indices for out-of-range values
                if let indexBuffer = prim.indexBuffer {
                    vrmLog("")
                    vrmLog("📊 [INDEX BUFFER VALIDATION] Scanning ALL \(prim.indexCount) indices:")

                    let indicesToCheck = prim.indexCount  // Scan all to find any out-of-range
                    var indices: [UInt32] = []
                    var outOfRangeCount = 0
                    var maxIndex: UInt32 = 0

                    if prim.indexType == .uint16 {
                        let ptr = indexBuffer.contents().advanced(by: prim.indexBufferOffset).assumingMemoryBound(to: UInt16.self)
                        for i in 0..<indicesToCheck {
                            let idx = UInt32(ptr[i])
                            indices.append(idx)
                            if idx >= prim.vertexCount {
                                outOfRangeCount += 1
                            }
                            maxIndex = max(maxIndex, idx)
                        }
                    } else {
                        let ptr = indexBuffer.contents().advanced(by: prim.indexBufferOffset).assumingMemoryBound(to: UInt32.self)
                        for i in 0..<indicesToCheck {
                            let idx = ptr[i]
                            indices.append(idx)
                            if idx >= prim.vertexCount {
                                outOfRangeCount += 1
                            }
                            maxIndex = max(maxIndex, idx)
                        }
                    }

                    vrmLog("   First 24 of \(indicesToCheck) indices: \(Array(indices.prefix(24)))")
                    vrmLog("   Max index across ALL \(indicesToCheck) indices: \(maxIndex) (vertexCount=\(prim.vertexCount))")

                    if outOfRangeCount > 0 {
                        vrmLog("")
                        vrmLog("❌ [CRITICAL] Found \(outOfRangeCount) out-of-range indices!")
                        vrmLog("   → This WILL cause the wedge artifact (referencing invalid vertices)")
                    } else if maxIndex < prim.vertexCount {
                        vrmLog("   ✅ All indices within valid range [0..\(prim.vertexCount-1)]")
                    }

                    // Check 3: Sample vertex positions to look for extreme values
                    if let vertexBuffer = prim.vertexBuffer {
                        vrmLog("")
                        vrmLog("📍 [VERTEX POSITION CHECK] Sampling positions referenced by first 24 indices:")

                        let verts = vertexBuffer.contents().bindMemory(to: VRMPositionVertex.self, capacity: prim.vertexCount)
                        var extremeFound = false

                        for (i, idx) in indices.prefix(12).enumerated() {
                            let pos = verts[Int(idx)].position
                            let magnitude = sqrt(pos.x*pos.x + pos.y*pos.y + pos.z*pos.z)

                            if magnitude > 100.0 || pos.x.isNaN || pos.y.isNaN || pos.z.isNaN {
                                vrmLog("   ❌ idx[\(i)]=\(idx): pos=(\(pos.x), \(pos.y), \(pos.z)) mag=\(magnitude) EXTREME!")
                                extremeFound = true
                            } else if i < 6 {
                                vrmLog("   idx[\(i)]=\(idx): pos=(\(String(format: "%.3f", pos.x)), \(String(format: "%.3f", pos.y)), \(String(format: "%.3f", pos.z))) mag=\(String(format: "%.3f", magnitude))")
                            }
                        }

                        if !extremeFound {
                            vrmLog("   ✅ All sampled positions within normal range")
                        }
                    }
                }

                vrmLog("")
            }

            // Increment draw index for next iteration
            drawIndex += 1

            // PERFORMANCE: Wedge detection disabled - this was running every frame for every primitive
            // causing significant performance overhead (memory binding + SIMD calculations × 400+ primitives/frame)
            // If wedge artifacts appear, this should be moved to load time and cached
            let primitive = item.primitive

            let contentSkins = item.content.skins
            let contentHasSkinning = !contentSkins.isEmpty
            let nodeHasSkin = item.node.skin != nil
            let meshUsesSkinning = primitive.hasJoints && primitive.hasWeights
            let isSkinned = !disableSkinning && (nodeHasSkin || meshUsesSkinning) && contentHasSkinning

            if isSkinned {
                if skinnedAvatarCulled {
                    culledThisFrame &+= 1
                    performanceTracker?.recordCulledDraw()
                    continue
                }
            } else {
                let worldAABB = AABBTransform.worldAABB(
                    localMin: primitive.localMin,
                    localMax: primitive.localMax,
                    modelMatrix: item.node.worldMatrix)
                if frameFrustum.cullsAABB(min: worldAABB.min, max: worldAABB.max) {
                    culledThisFrame &+= 1
                    performanceTracker?.recordCulledDraw()
                    continue
                }
            }

            let materialAlphaMode = item.effectiveAlphaMode
            let isDoubleSided = item.effectiveDoubleSided

            let activePipelineState = selectPipelineForDraw(
                alphaMode: materialAlphaMode,
                isSkinned: isSkinned,
                debugWireframe: debugWireframe
            )

            guard let pipeline = activePipelineState else {
                vrmLog("[VRMRenderer] ❌ No pipeline state! isSkinned=\(isSkinned), alphaMode=\(materialAlphaMode)")
                continue
            }

            if !willTrySpecialize {
                encoderStateCache.setRenderPipelineState(encoder, pipeline)
            }

            #if os(macOS)
            if debugWireframe {
                encoderStateCache.setTriangleFillMode(encoder, .lines)
            }
            #endif

            if !willTrySpecialize && lastPipelineState !== pipeline {
                performanceTracker?.recordStateChange(type: .pipeline)
                lastPipelineState = pipeline
            }

            guard let vertexBuffer = primitive.vertexBuffer else {
                vrmLog("[VRMRenderer] Warning: Primitive has no vertex buffer")
                continue
            }

            let resolvedSkin: VRMSkin?
            let resolvedSkinIndex: Int
            if isSkinned {
                if let nodeSkinIndex = item.node.skin {
                    resolvedSkinIndex = nodeSkinIndex
                } else if meshUsesSkinning && !contentSkins.isEmpty {
                    resolvedSkinIndex = 0
                } else {
                    resolvedSkinIndex = -1
                }
                resolvedSkin = (resolvedSkinIndex >= 0 && resolvedSkinIndex < contentSkins.count) ? contentSkins[resolvedSkinIndex] : nil
            } else {
                resolvedSkinIndex = -1
                resolvedSkin = nil
            }

            // The wireframe pipeline uses the rigid vertex function, which cannot
            // read the 24-byte pre-skinned layout.
            let preSkinnedBuf: MTLBuffer? = debugWireframe ? nil : resolvedSkin.flatMap { skin in
                preSkinnedBuffers[PreSkinStreamKey(streamID: primitive.morphStreamID, skinID: ObjectIdentifier(skin))]
            }
            let stableKey: MorphKey = ObjectIdentifier(primitive)
            let morphedPosBuffer: MTLBuffer? = hasAnyMorphedBuffers ? morphedBuffers[stableKey] : nil

            encoderStateCache.setVertexBuffer(encoder, vertexBuffer, offset: 0, index: ResourceIndices.vertexBuffer)
            bindAttributeStream(encoder, primitive: primitive)

            if let preSkinnedBuf {
                encoderStateCache.setVertexBuffer(encoder, preSkinnedBuf, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                if lastHasMorphedFlag != 2 {
                    var hasMorphedFlag: UInt32 = 2
                    encoder.setVertexBytes(&hasMorphedFlag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
                    lastHasMorphedFlag = 2
                }
            } else if let morphedPosBuffer {
                encoderStateCache.setVertexBuffer(encoder, morphedPosBuffer, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                if lastHasMorphedFlag != 1 {
                    var hasMorphedFlag: UInt32 = 1
                    encoder.setVertexBytes(&hasMorphedFlag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
                    lastHasMorphedFlag = 1
                }
            } else {
                if emptyFloat3Buffer == nil {
                    emptyFloat3Buffer = device.makeBuffer(length: MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared)
                }
                encoderStateCache.setVertexBuffer(encoder, emptyFloat3Buffer, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                if lastHasMorphedFlag != 0 {
                    var hasMorphedFlag: UInt32 = 0
                    encoder.setVertexBytes(&hasMorphedFlag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
                    lastHasMorphedFlag = 0
                }
            }

            if isSkinned {
                encoderStateCache.setVertexBuffer(encoder, uniformsBuffer, offset: uniformOffset, index: ResourceIndices.uniformsBuffer)
            } else {
                uniforms.modelMatrix = item.node.worldMatrix
                uniforms.normalMatrix = item.node.normalMatrix
                encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: ResourceIndices.uniformsBuffer)
                encoderStateCache.invalidateVertexBuffer(index: ResourceIndices.uniformsBuffer)
            }

            if let skin = resolvedSkin {
                skinningSystem?.verifySkinFreshness(for: skin, frameNumber: frameCounter)
                if primitive.hasJoints && primitive.hasWeights {
                    validateSkinningInputs(
                        primitive: primitive,
                        paletteCount: skin.joints.count,
                        meshName: item.node.name ?? "unknown",
                        materialName: item.materialName,
                        skinIndex: resolvedSkinIndex
                    )
                }
                if preSkinnedBuf == nil, let jointBuffer = skinningSystem?.getJointMatricesBuffer() {
                    let byteOffset = skinningSystem?.getBufferOffset(for: skin) ?? skin.bufferByteOffset
                    encoderStateCache.setVertexBuffer(encoder, jointBuffer, offset: byteOffset, index: ResourceIndices.jointMatricesBuffer)
                } else if let identityJoints = skinningSystem?.identityJointMatricesBuffer {
                    // Pre-skinned draws never read the palette, but the skinned vertex
                    // function still declares buffer(25); API validation requires a binding.
                    encoderStateCache.setVertexBuffer(encoder, identityJoints, offset: 0, index: ResourceIndices.jointMatricesBuffer)
                }
            } else if hasSkinning {
                // Rigid mesh in the skinned pipeline (node.skin == nil and the mesh
                // doesn't carry usable JOINTS_0/WEIGHTS_0). Bind a dedicated
                // identity-matrix buffer at the joint slot so this draw does NOT
                // inherit whichever skin's joint palette was bound by the previous
                // skinned draw (issue #161).
                if let identityJoints = skinningSystem?.identityJointMatricesBuffer {
                    encoderStateCache.setVertexBuffer(encoder, identityJoints, offset: 0, index: ResourceIndices.jointMatricesBuffer)
                }
            }

            if primitive.firstPersonHiddenFlagsBuffer == nil && primitive.vertexCount > 0 {
                let length = primitive.vertexCount * MemoryLayout<UInt8>.stride
                if let buffer = device.makeBuffer(length: length, options: .storageModeShared) {
                    memset(buffer.contents(), 0, length)
                    primitive.firstPersonHiddenFlagsBuffer = buffer
                }
            }
            if let fpBuffer = primitive.firstPersonHiddenFlagsBuffer {
                encoderStateCache.setVertexBuffer(encoder, fpBuffer, offset: 0, index: ResourceIndices.firstPersonHiddenFlagsBuffer)
            }

            // Morphed positions are already set at the primary vertex buffer slot above
            // No need to pass them again at a different index

                // GPU compute has already applied morphs - no need for vertex shader morphing.
                // The legacy morphWeightsBuffer vertex slot is no longer read by any shader,
                // so we skip binding it entirely.

                // Set material and textures using MToon system
                var mtoonUniforms: MToonMaterialUniforms
                var textureCount = 0

                let isFaceMaterial = item.isFaceMaterial
                let isFaceOrBodyMaterial = isFaceMaterial || item.isBodyMaterial

                // Log material processing for debugging
                if frameCounter <= 2 || (frameCounter % 60 == 0 && isFaceMaterial) {
                    vrmLog("[MATERIAL PROCESSING] Material: '\(item.materialName)', Node: '\(item.node.name ?? "unnamed")', Mesh: '\(item.mesh.name ?? "unnamed")'")
                    vrmLog("  - Original alpha mode: \(materialAlphaMode)")
                    vrmLog("  - Is face/body: \(isFaceOrBodyMaterial)")
                    vrmLog("  - Is face: \(isFaceMaterial)")
                }

                let contentMaterials = item.content.materials
                let drawMaterial: VRMMaterial?
                if let materialIndex = primitive.materialIndex,
                   materialIndex >= 0, materialIndex < contentMaterials.count {
                    let mat = contentMaterials[materialIndex]
                    let matID = ObjectIdentifier(mat)
                    if matID != lastMaterialId {
                        performanceTracker?.recordStateChange(type: .other)
                        lastMaterialId = matID
                    }
                    drawMaterial = mat
                } else {
                    drawMaterial = nil
                }

                if let material = drawMaterial {
                    if let baseUniforms = material.withMToon({ mtoon in
                        baseMToonUniforms(material: material, mtoon: mtoon)
                    }) {
                        mtoonUniforms = baseUniforms
                        mtoonUniforms.time = drawUVAnimationTime
                        mtoonUniforms.baseColorFactor = material.baseColorFactor // Keep base color from PBR
                        mtoonUniforms.normalScale = material.normalScale
                        mtoonUniforms.occlusionStrength = material.occlusionStrength
                        mtoonUniforms.vrmVersion = material.vrmVersion == .v0_0 ? 0 : 1

                        mtoonUniforms.emissiveFactor = material.emissiveFactor
                        mtoonUniforms.alphaMode = item.effectiveAlphaModeRaw
                        if item.effectiveAlphaModeRaw == 1 {
                            mtoonUniforms.alphaCutoff = item.effectiveAlphaCutoff
                        }
                    } else {
                        mtoonUniforms = MToonMaterialUniforms()
                        mtoonUniforms.vrmVersion = material.vrmVersion == .v0_0 ? 0 : 1
                        mtoonUniforms.baseColorFactor = material.baseColorFactor
                        mtoonUniforms.normalScale = material.normalScale
                        mtoonUniforms.occlusionStrength = material.occlusionStrength
                        mtoonUniforms.metallicFactor = material.metallicFactor
                        mtoonUniforms.roughnessFactor = material.roughnessFactor
                        mtoonUniforms.emissiveFactor = material.emissiveFactor
                        if let transform = material.khrTextureTransform {
                            mtoonUniforms.textureTransformOffsetX = transform.offset.x
                            mtoonUniforms.textureTransformOffsetY = transform.offset.y
                            mtoonUniforms.textureTransformRotation = transform.rotation
                            mtoonUniforms.textureTransformScaleX = transform.scale.x
                            mtoonUniforms.textureTransformScaleY = transform.scale.y
                        }

                        if config.legacyMaterialHeuristics {
                            if isFaceMaterial {
                                mtoonUniforms.baseColorFactor = SIMD4<Float>(1.0, 1.0, 1.0, 1.0)
                                if item.faceCategory != "eye" {
                                    mtoonUniforms.shadeColorFactor = SIMD3<Float>(0.78, 0.65, 0.60)
                                    mtoonUniforms.shadingToonyFactor = 0.3
                                    mtoonUniforms.shadingShiftFactor = -0.2
                                }
                                if material.baseColorTexture != nil {
                                    mtoonUniforms.hasBaseColorTexture = 1
                                }
                            }
                            if let faceCat = item.faceCategory, faceCat == "eye" {
                                mtoonUniforms.shadeColorFactor = SIMD3<Float>(repeating: 1.0)
                                mtoonUniforms.shadingToonyFactor = 0.0
                                mtoonUniforms.shadingShiftFactor = 0.0
                                mtoonUniforms.rimLightingMixFactor = 0.0
                                mtoonUniforms.parametricRimColorFactor = SIMD3<Float>(repeating: 0.0)
                                mtoonUniforms.hasMatcapTexture = 0
                            }
                        }

                        mtoonUniforms.alphaMode = item.effectiveAlphaModeRaw
                        mtoonUniforms.alphaCutoff = item.effectiveAlphaCutoff
                    }

                    applySurfaceExtensionUniforms(&mtoonUniforms, material: material)

                    encoderStateCache.setFragmentSamplerState(
                        encoder,
                        material.baseColorTexture?.sampler ?? defaultSamplerState,
                        index: 0)

                    // Index 0: Base color texture
                    let baseColorMTL = material.baseColorTexture?.mtlTexture
                    if let mtlTexture = baseColorMTL {
                        encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 0)
                        mtoonUniforms.hasBaseColorTexture = 1
                        textureCount += 1
                        performanceTracker?.recordStateChange(type: .texture)
                    }

                    // Single borrow of `material.mtoon` for all MToon texture slots (1, 2, 5, 6, 7)
                    // avoids repeated value copies and ARC retain/release churn on its 7 texture refs.
                    material.withMToon { mtoon in
                        // Index 1: Shade multiply texture (direct VRMTexture reference)
                        if let shadeTex = mtoon.shadeMultiplyTexture,
                           let mtlTexture = shadeTex.mtlTexture {
                            let isSameAsBaseColor = baseColorMTL === mtlTexture
                                && MToonMaterialUniforms.textureTransformRows(mtoon.textureTransform)
                                    == MToonMaterialUniforms.textureTransformRows(mtoon.shadeMultiplyTextureTransform)
                            if isSameAsBaseColor {
                                encoderStateCache.setFragmentTexture(encoder, nil, index: 1)
                                mtoonUniforms.hasShadeMultiplyTexture = 0
                                mtoonUniforms.shadeUsesBaseColor = 1
                            } else {
                                encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 1)
                                mtoonUniforms.hasShadeMultiplyTexture = 1
                                mtoonUniforms.shadeUsesBaseColor = 0
                                textureCount += 1
                            }
                        } else {
                            encoderStateCache.setFragmentTexture(encoder, nil, index: 1)
                            mtoonUniforms.hasShadeMultiplyTexture = 0
                            mtoonUniforms.shadeUsesBaseColor = 0
                        }

                        // Index 2: Shading shift texture
                        if let shadingShift = mtoon.shadingShiftTexture,
                           let mtlTexture = shadingShift.texture.mtlTexture {
                            encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 2)
                            mtoonUniforms.hasShadingShiftTexture = 1
                            mtoonUniforms.shadingShiftTextureScale = shadingShift.scale ?? 1.0
                            textureCount += 1
                        }

                        // Index 5: Matcap texture
                        if let mtlTexture = mtoon.matcapTexture?.mtlTexture {
                            encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 5)
                            mtoonUniforms.hasMatcapTexture = 1
                            textureCount += 1
                        }

                        // Index 6: Rim multiply texture
                        if let mtlTexture = mtoon.rimMultiplyTexture?.mtlTexture {
                            encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 6)
                            mtoonUniforms.hasRimMultiplyTexture = 1
                            textureCount += 1
                        }

                        // Index 7: UV animation mask texture
                        if let mtlTexture = mtoon.uvAnimationMaskTexture?.mtlTexture {
                            encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 7)
                            mtoonUniforms.hasUvAnimationMaskTexture = 1
                            textureCount += 1
                        }
                    }

                    // Index 3: Normal texture
                    if let mtlTexture = material.normalTexture?.mtlTexture {
                        encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 3)
                        mtoonUniforms.hasNormalTexture = 1
                        (mtoonUniforms.normalUvRow0, mtoonUniforms.normalUvRow1) =
                            MToonMaterialUniforms.textureTransformRows(material.normalTextureTransform)
                        textureCount += 1
                    }

                    // Index 4: Emissive texture
                    if let mtlTexture = material.emissiveTexture?.mtlTexture {
                        encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 4)
                        mtoonUniforms.hasEmissiveTexture = 1
                        (mtoonUniforms.emissiveUvRow0, mtoonUniforms.emissiveUvRow1) =
                            MToonMaterialUniforms.textureTransformRows(material.emissiveTextureTransform)
                        textureCount += 1
                    }

                    // Index 8: Occlusion texture (glTF-core, VMK#293/#310).
                    // R-channel ambient-occlusion sample; modulates the
                    // indirect/ambient (GI) term only per the spec factor
                    // `1 + strength * (sample - 1)`. `occlusionStrength` is
                    // already on mtoonUniforms from the population block above.
                    if let mtlTexture = material.occlusionTexture?.mtlTexture {
                        encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 8)
                        mtoonUniforms.hasOcclusionTexture = 1
                        (mtoonUniforms.occlusionUvRow0, mtoonUniforms.occlusionUvRow1) =
                            MToonMaterialUniforms.textureTransformRows(material.occlusionTextureTransform)
                        textureCount += 1
                    }

                    // Index 9: Per-pixel metallic/roughness finish map (glTF G=roughness, B=metallic).
                    // Gated by RendererConfig.enableMaterialFinish for authored glTF MR textures, or
                    // activated per-material when a cosmetic finish map is applied via VRMTextureLayerStack.
                    if (config.enableMaterialFinish || material.hasCosmeticFinishMap),
                       let mtlTexture = material.metallicRoughnessTexture?.mtlTexture {
                        encoderStateCache.setFragmentTexture(encoder, mtlTexture, index: 9)
                        mtoonUniforms.hasFinishMapTexture = 1
                        (mtoonUniforms.finishMapUvRow0, mtoonUniforms.finishMapUvRow1) =
                            MToonMaterialUniforms.textureTransformRows(material.metallicRoughnessTextureTransform)
                        textureCount += 1
                    } else {
                        mtoonUniforms.hasFinishMapTexture = 0
                    }

                    // Log texture binding only once per material
                    // Removed per-primitive logging to reduce noise
                } else {
                    mtoonUniforms = MToonMaterialUniforms()
                    mtoonUniforms.baseColorFactor = SIMD4<Float>(1.0, 1.0, 1.0, 1.0)
                }

            // Enhanced face/body material detection - check both material names AND mesh/node names
            // Variables already declared above, reuse them

            let isBodyMaterial = item.isBodyMaterial

            // PHASE 4: Log MToon uniforms for face materials
            if isFaceMaterial && frameCounter % 60 == 0 {
                vrmLog("\n━━━ [FACE MATERIAL DEBUG] ━━━")
                vrmLog("  Material: '\(item.materialName)'")
                vrmLog("  Node: '\(item.node.name ?? "unnamed")', Mesh: '\(item.mesh.name ?? "unnamed")'")
                vrmLog("  Alpha mode: \(materialAlphaMode), Double-sided: \(isDoubleSided)")
                vrmLog("  MToon Uniforms:")
                vrmLog("    - baseColorFactor: \(mtoonUniforms.baseColorFactor)")
                vrmLog("    - hasBaseColorTexture: \(mtoonUniforms.hasBaseColorTexture)")
                vrmLog("    - alphaMode: \(mtoonUniforms.alphaMode) (0=opaque, 1=mask, 2=blend)")
                vrmLog("    - alphaCutoff: \(mtoonUniforms.alphaCutoff)")
                vrmLog("    - emissiveFactor: \(mtoonUniforms.emissiveFactor)")
                vrmLog("  Textures bound: \(textureCount)")
                vrmLog("━━━━━━━━━━━━━━━━━━━━━━━━━\n")
            }

            if (isFaceMaterial || isBodyMaterial) && frameCounter % 60 == 0 {
                vrmLog("[MATERIAL FIX] Face/Body material detected:")
                vrmLog("  - Material: '\(item.materialName)'")
                vrmLog("  - Node: '\(item.node.name ?? "unnamed")'")
                vrmLog("  - Mesh: '\(item.mesh.name ?? "unnamed")'")
                vrmLog("  - Alpha mode: \(materialAlphaMode)")
                vrmLog("  - Will apply special rendering fixes")
            }

            let selectedCullMode = item.selectedCullMode
            let colorDepthBias = depthBiasParameters(for: item)

            if let faceCategory = item.faceCategory {
                switch faceCategory {
                case "body":
                    encoderStateCache.setDepthStencilState(encoder, faceDepthState ?? opaqueDepthState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                case "clothing":
                    encoderStateCache.setDepthStencilState(encoder, faceDepthState ?? opaqueDepthState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                case "skin":
                    let isOverlay = item.materialNameLower.contains("mouth") || item.materialNameLower.contains("eyebrow")
                    if isOverlay {
                        encoderStateCache.setDepthStencilState(encoder, faceOverlayDepthState ?? faceDepthState)
                    } else {
                        encoderStateCache.setDepthStencilState(encoder, faceDepthState ?? opaqueDepthState)
                    }
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                case "faceOverlay", "eyebrow", "eyeline", "eye":
                    encoderStateCache.setDepthStencilState(encoder, faceDepthState ?? opaqueDepthState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                case "highlight":
                    encoderStateCache.setDepthStencilState(encoder, blendDepthState ?? opaqueDepthState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                case "transparentZWrite":
                    let state: MTLDepthStencilState?
                    if materialAlphaMode == .blend {
                        let writesDepth = drawMaterial?.transparentWithZWrite ?? false
                        state = writesDepth ? blendZWriteDepthState : blendDepthState
                    } else {
                        state = faceDepthState
                    }
                    encoderStateCache.setDepthStencilState(encoder, state ?? opaqueDepthState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                default:
                    encoderStateCache.setDepthStencilState(encoder, opaqueDepthState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)
                }
            } else {
                switch materialAlphaMode {
                case .opaque:
                    let opaqueState = (depthPrepassRan ? opaqueEqualDepthState : nil) ?? opaqueDepthState
                    encoderStateCache.setDepthStencilState(encoder, opaqueState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                case .mask:
                    encoderStateCache.setDepthStencilState(encoder, opaqueDepthState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    encoderStateCache.setFrontFacing(encoder, .counterClockwise)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)

                case .blend:
                    let writesDepth = drawMaterial?.isTransparentWithZWrite ?? false
                    let resolvedBlendState = (writesDepth ? blendZWriteDepthState : blendDepthState) ?? opaqueDepthState
                    encoderStateCache.setDepthStencilState(encoder, resolvedBlendState)
                    encoderStateCache.setCullMode(encoder, selectedCullMode)
                    applyDepthBias(encoder, colorDepthBias.bias, slopeScale: colorDepthBias.slopeScale, clamp: colorDepthBias.clamp)
                }
            }

            let drawMaterialID = drawMaterial.map(ObjectIdentifier.init)
            let itemHasLiveHairStyle = (item.attachment?.hairStyle?.gradientEnabled == true)
                || (item.attachment == nil && model.hostHairStyle?.gradientEnabled == true
                    && drawMaterialID.map { advancedHairMaterials.contains($0) } == true)
            let isAdvancedHairDraw = (drawMaterialID.map { advancedHairMaterials.contains($0) } ?? false)
                || itemHasLiveHairStyle
            let hairShadowIsActive = hairShadowPass?.lastShadowActive == true
            let isHairShadowReceiver = hairShadowIsActive
                && (isAdvancedHairDraw || (drawMaterialID.map { hairShadowReceiverMaterials.contains($0) } ?? false))

            let resolveFreshMaterial = simulate || compositePopulateMaterialSlots
                || item.frameMaterialEpoch != materialSlotEpoch
            if !resolveFreshMaterial, let cachedPSO = item.frameResolvedPSO {
                encoderStateCache.setRenderPipelineState(encoder, cachedPSO)
                if lastPipelineState !== cachedPSO {
                    performanceTracker?.recordStateChange(type: .pipeline)
                    lastPipelineState = cachedPSO
                }
            } else if !debugWireframe,
               let specializedPipeline = specializedMToonPipelineIfAvailable(
                isSkinned: isSkinned,
                materialAlphaMode: materialAlphaMode,
                mtoonUniforms: mtoonUniforms,
                lightCount: frameLightCount,
                usesDebugFragment: usesDebugFrag,
                enableAdvancedHair: isAdvancedHairDraw,
                enableHairShadowReceive: isHairShadowReceiver
            ) {
                item.frameResolvedPSO = specializedPipeline
                encoderStateCache.setRenderPipelineState(encoder, specializedPipeline)
                if lastPipelineState !== specializedPipeline {
                    performanceTracker?.recordStateChange(type: .pipeline)
                    lastPipelineState = specializedPipeline
                }
            } else {
                item.frameResolvedPSO = pipeline
                if willTrySpecialize {
                    encoderStateCache.setRenderPipelineState(encoder, pipeline)
                    if lastPipelineState !== pipeline {
                        performanceTracker?.recordStateChange(type: .pipeline)
                        lastPipelineState = pipeline
                    }
                }
            }

            if isAdvancedHairDraw || isHairShadowReceiver || config.advancedHairShadersEnabled {
                let effectiveStyle = item.attachment?.hairStyle
                    ?? (item.attachment == nil ? model.hostHairStyle : nil)
                var hairExt = HairExtensionUniforms(
                    profile: hairProfile,
                    style: effectiveStyle,
                    isHairMaterial: isAdvancedHairDraw,
                    shadowViewProjection: hairShadowPass?.lastShadowViewProjection ?? matrix_identity_float4x4,
                    shadowTexelSize: isHairShadowReceiver ? (hairShadowPass?.activeShadowTexelSize ?? 0) : 0
                )
                encoder.setFragmentBytes(
                    &hairExt,
                    length: MemoryLayout<HairExtensionUniforms>.stride,
                    index: ResourceIndices.hairExtensionUniforms
                )
            }
            if isHairShadowReceiver || config.resolvedHairProfile.enableHairShadow {
                if let shadowTex = ensureHairShadowPassIfNeeded()?.effectiveShadowTexture {
                    encoderStateCache.setFragmentTexture(encoder, shadowTex, index: ResourceIndices.hairShadowMapTexture)
                }
            }

            if mtoonUniforms.alphaMode == 1, !usesDebugFrag {
                mtoonUniforms.alphaMode = alphaModeForUniform(
                    alphaMode: .mask,
                    isSkinned: isSkinned
                )
            }

            if let indexBuffer = primitive.indexBuffer {
                if strict != .off {
                    do {
                        try strictValidator?.recordDrawCall(
                            vertexCount: primitive.vertexCount,
                            indexCount: primitive.indexCount,
                            primitiveIndex: item.meshIndex
                        )
                    } catch {
                        if strict == .fail {
                            if ownsRenderEncoder { encoder.endEncoding() }
                            vrmLog("❌ [VRMRenderer] Draw validation failed: \(error)")
                        } else {
                            vrmLog("⚠️ [VRMRenderer] Draw validation warning: \(error)")
                        }
                        continue
                    }
                }

                if resolveFreshMaterial {
                    if item.attachment == nil,
                       let materialIndex = primitive.materialIndex,
                       expressionController?.hasMaterialColorOverrides == true {
                        if let colorOverride = expressionController?.getMaterialColorOverride(materialIndex: materialIndex, type: .color) {
                            mtoonUniforms.baseColorFactor = colorOverride
                        }
                        if let emissionOverride = expressionController?.getMaterialColorOverride(materialIndex: materialIndex, type: .emissionColor) {
                            mtoonUniforms.emissiveFactor = SIMD3<Float>(emissionOverride.x, emissionOverride.y, emissionOverride.z)
                        }
                        if let shadeOverride = expressionController?.getMaterialColorOverride(materialIndex: materialIndex, type: .shadeColor) {
                            mtoonUniforms.shadeColorFactor = SIMD3<Float>(shadeOverride.x, shadeOverride.y, shadeOverride.z)
                        }
                        if let matcapOverride = expressionController?.getMaterialColorOverride(materialIndex: materialIndex, type: .matcapColor) {
                            mtoonUniforms.matcapFactor = SIMD3<Float>(matcapOverride.x, matcapOverride.y, matcapOverride.z)
                        }
                        if let rimOverride = expressionController?.getMaterialColorOverride(materialIndex: materialIndex, type: .rimColor) {
                            mtoonUniforms.parametricRimColorFactor = SIMD3<Float>(rimOverride.x, rimOverride.y, rimOverride.z)
                        }
                        if let outlineOverride = expressionController?.getMaterialColorOverride(materialIndex: materialIndex, type: .outlineColor) {
                            mtoonUniforms.outlineColorFactor = SIMD3<Float>(outlineOverride.x, outlineOverride.y, outlineOverride.z)
                        }
                    }

                    let mergeOutline: Bool = drawMaterial?.withMToon { mtoon in
                        MToonOutlineDraw.shouldMerge(
                            globalOutlineWidth: effectiveOutlineWidthScale,
                            outlineWidthMode: mtoon.outlineWidthMode,
                            outlineWidthFactor: mtoon.outlineWidthFactor,
                            isDoubleSided: isDoubleSided)
                    } ?? false
                    item.frameMergeOutline = mergeOutline
                    item.frameMaterialEpoch = materialSlotEpoch
                    item.frameColorMatOffset = bindMaterialUniforms(
                        encoder: encoder,
                        uniforms: &mtoonUniforms,
                        reusedOffset: -1
                    )
                } else {
                    _ = bindMaterialUniforms(
                        encoder: encoder,
                        uniforms: &mtoonUniforms,
                        reusedOffset: item.frameColorMatOffset
                    )
                }

                let mergeOutline = item.frameMergeOutline
                let encodeMergedHull = MToonOutlineDraw.shouldEncodeMergedHull(merged: mergeOutline, debugMode: debugUVs)
                // The main vertex functions declare the outline-width texture/sampler
                // for the merged hull; bind them on every draw so API validation
                // sees a binding even when this draw has no hull.
                bindOutlineWidthVertexTexture(
                    encoder: encoder,
                    material: drawMaterial,
                    model: model)

                encoderStateCache.setFragmentBuffer(encoder, uniformsBuffer, offset: uniformOffset, index: 1)

                // CRITICAL DEBUG: Test if we're reaching draw code
                if frameCounter < 2 {
                    vrmLog("[DRAW DEBUG] Frame \(frameCounter): About to draw primitive, index=\(index), material=\(item.materialName)")
                }

                // PHASE 4: Diagnose face geometry issues (artifact is PART OF FACE)
                if isFaceMaterial && frameCounter == 0, let vertexBuffer = primitive.vertexBuffer,
                   let bounds = FaceGeometryDiagnostic.computeBounds(vertexBuffer: vertexBuffer, vertexCount: primitive.vertexCount) {
                    vrmLog("📐 [FACE GEOMETRY] '\(item.mesh.name ?? "unnamed")'")
                    vrmLog("    - Center: (\(bounds.center.x), \(bounds.center.y), \(bounds.center.z))")
                    vrmLog("    - Size: (\(bounds.size.x), \(bounds.size.y), \(bounds.size.z))")
                    vrmLog("    - Bounds: [\(bounds.min.x) to \(bounds.max.x), \(bounds.min.y) to \(bounds.max.y), \(bounds.min.z) to \(bounds.max.z)]")
                    vrmLog("    - Vertex count: \(primitive.vertexCount)")
                    vrmLog("    - Node world transform: \(item.node.worldMatrix.columns.3)")
                }

                // DEBUG: Log actual draw calls
                if allItems.count > 50 {
                    totalPrimitivesDrawn += 1
                    vrmLog("[DRAW CALL] Drawing primitive \(totalPrimitivesDrawn)/\(itemsToRender.count) - IndexCount: \(primitive.indexCount)")
                }

                // DEBUG RENDERER: Use debug renderer if in debug mode
                // CRITICAL: Simple test to see which path we're taking
                if index == 0 && frameCounter == 0 {
                    vrmLog("[PATH TEST] Reached draw code, debugSingleMesh=\(debugSingleMesh)")
                }

                // Normal production render path
                    if frameCounter < 2 {  // Only log first couple frames
                        vrmLog("[SHADER PATH DEBUG] Frame \(frameCounter): USING PRODUCTION RENDERER (mtoon_fragment_v2)")
                        vrmLog("[SHADER PATH DEBUG]   - pipeline = \(isSkinned ? "skinned" : "static") \(materialAlphaMode != .blend ? "opaque" : "blend")")
                        vrmLog("[SHADER PATH DEBUG]   - debugUVs uniform = \(uniforms.debugUVs)")
                    }
                    // Texture binding verification in strict mode
                    if strict != .off {
                        // Verify texture binding consistency for the current material
                        if let material = drawMaterial {

                            if mtoonUniforms.hasBaseColorTexture > 0 && material.baseColorTexture == nil {
                                let message = "Material \(material.name ?? "unknown") expects base texture but none loaded!"
                                vrmLog("⚠️ [StrictMode] \(message)")
                            }

                            // Verify alpha mode consistency
                            if material.alphaMode == .opaque && material.baseColorFactor.w < 0.99 {
                                let message = "OPAQUE material has alpha < 1.0: \(material.baseColorFactor.w)"
                                vrmLog("⚠️ [StrictMode] \(message)")
                            }
                        }
                    }

                    // Matrix slice validation before draw
                    if isSkinned, let skinIndex = item.node.skin ?? (primitive.hasJoints ? 0 : nil),
                       skinIndex >= 0 && skinIndex < contentSkins.count {
                        let skin = contentSkins[skinIndex]
                        let jointBuffer = skinningSystem?.getJointMatricesBuffer()

                        // Validate matrix slice bounds
                        assert(jointBuffer != nil, "[MATRIX SLICE] Joint buffer is nil for skinned draw!")
                        let totalMatrices = skinningSystem?.getTotalMatrixCount() ?? 0
                        let matrixOffset = skin.matrixOffset
                        let paletteCount = skin.joints.count

                        assert(matrixOffset + paletteCount <= totalMatrices,
                               "[MATRIX SLICE] Out of bounds! offset=\(matrixOffset) + count=\(paletteCount) > total=\(totalMatrices)")

                        if frameCounter < 5 {
                            vrmLog("[MATRIX SLICE] Valid: skin \(skinIndex) offset=\(matrixOffset), count=\(paletteCount), total=\(totalMatrices)")
                        }
                    }

                    // Index buffer validation
                    if frameCounter < 2 {
                        vrmLog("\n[INDEX BUFFER] Mesh '\(item.node.name ?? "unknown")':")
                        vrmLog("  - Index count: \(primitive.indexCount)")
                        vrmLog("  - Index type: \(primitive.indexType == MTLIndexType.uint16 ? "uint16" : "uint32")")
                        vrmLog("  - Buffer size: \(indexBuffer.length) bytes")
                        vrmLog("  - Required size: \(primitive.indexCount * (primitive.indexType == MTLIndexType.uint16 ? 2 : 4)) bytes")

                        // Validate buffer size
                        let requiredSize = primitive.indexCount * (primitive.indexType == MTLIndexType.uint16 ? 2 : 4)
                        assert(indexBuffer.length >= requiredSize,
                               "[INDEX BUFFER] Too small! Has \(indexBuffer.length) bytes, needs \(requiredSize)")

                        // Sample first few indices - use offset!
                        if primitive.indexType == MTLIndexType.uint16 {
                            let base = indexBuffer.contents().advanced(by: primitive.indexBufferOffset)
                            let ptr = base.bindMemory(to: UInt16.self, capacity: primitive.indexCount)
                            let samples = min(10, primitive.indexCount)
                            var maxIndex: UInt16 = 0
                            for i in 0..<samples {
                                maxIndex = max(maxIndex, ptr[i])
                            }
                            vrmLog("  - Sample indices (first \(samples)): \((0..<samples).map { ptr[$0] })")
                            vrmLog("  - Max index in sample: \(maxIndex) (vertex count: \(primitive.vertexCount))")

                            assert(Int(maxIndex) < primitive.vertexCount,
                                   "[INDEX BUFFER] Index \(maxIndex) >= vertex count \(primitive.vertexCount)!")
                        }
                    }

                    // CPU GUARDRAIL: Validate index buffer bounds (first frames only)
                    if frameCounter < 2 {
                        let indexBufferSize = indexBuffer.length
                        let indexTypeSize = primitive.indexType == MTLIndexType.uint16 ? 2 : 4
                        let requiredSize = primitive.indexBufferOffset + (primitive.indexCount * indexTypeSize)

                        precondition(primitive.indexBufferOffset < indexBufferSize,
                                   "[INDEX GUARDRAIL] indexBufferOffset \(primitive.indexBufferOffset) >= buffer size \(indexBufferSize)")
                        precondition(requiredSize <= indexBufferSize,
                                   "[INDEX GUARDRAIL] Required size \(requiredSize) > buffer size \(indexBufferSize) (offset=\(primitive.indexBufferOffset), count=\(primitive.indexCount), typeSize=\(indexTypeSize))")
                        precondition(primitive.indexCount > 0,
                                   "[INDEX GUARDRAIL] indexCount must be > 0, got \(primitive.indexCount)")
                        precondition(primitive.indexBufferOffset % indexTypeSize == 0,
                                   "[INDEX GUARDRAIL] indexBufferOffset \(primitive.indexBufferOffset) not aligned to \(indexTypeSize) bytes")
                    }

                    // CRITICAL VALIDATION: Skin/palette compatibility check
                    if let skinIndex = item.node.skin, skinIndex >= 0, skinIndex < contentSkins.count {
                        let skin = contentSkins[skinIndex]
                        let paletteCount = skin.joints.count
                        let required = prim.requiredPaletteSize

                        // Condition 1: Required palette fits. A mismatch is bad
                        // model data, not a renderer bug — skip this primitive's
                        // draw instead of crashing the host in release.
                        if required > paletteCount {
                            if frameCounter < 2 {
                                fputs("⚠️ [VRMRenderer] Skin palette too small — skipping draw. " +
                                      "Node '\(item.node.name ?? "?")' mesh '\(meshName)' prim \(meshPrimIndex): " +
                                      "needs ≥\(required) joints, bound skin \(skinIndex) '\(skin.name ?? "?")' has \(paletteCount). " +
                                      "Check node.skin assignment in the VRM file.\n", stderr)
                            }
                            continue
                        }

                        // Full-mesh `requiredPaletteSize` (computed at load) already
                        // covers every vertex. A per-draw 10-vertex sample was a
                        // weaker, more expensive check of the same static data.
                    }

                    // Edge case: node.skin == nil but primitive has JOINTS_0
                    if item.node.skin == nil && prim.hasJoints {
                        if frameCounter < 2 {
                            vrmLog("[SKIN WARNING] Mesh '\(meshName)' prim \(meshPrimIndex) has JOINTS_0 but node.skin=nil (treating as rigid)")
                        }
                    }

                    // 🎯 FACE DEBUG: Dump vertex/index data for face meshes
                    if item.materialNameLower.contains("face") && frameCounter < 2 {
                        vrmLog("\n[FACE DATA DUMP] Material: '\(item.materialName)'")
                        vrmLog("[FACE DATA DUMP] Primitive: vertices=\(primitive.vertexCount), indices=\(primitive.indexCount), indexType=\(primitive.indexType)")

                        let vertices = primitive.interleavedVertices()

                        // Handle both uint16 and uint32 index types
                        // Use offset even though it should be 0 for safety
                        if primitive.indexType == MTLIndexType.uint16 {
                            let base = indexBuffer.contents().advanced(by: primitive.indexBufferOffset)
                            let indexPointer = base.bindMemory(to: UInt16.self, capacity: primitive.indexCount)
                            for i in 0..<min(5, primitive.indexCount) {
                                let index = indexPointer[i]
                                if Int(index) < primitive.vertexCount {
                                    let vertex = vertices[Int(index)]
                                    vrmLog("  - Index[\(i)]=\(index) -> Pos=\(vertex.position), UV=\(vertex.texCoord), Normal=\(vertex.normal)")
                                } else {
                                    vrmLog("  - Index[\(i)]=\(index) -> OUT OF BOUNDS (vertexCount=\(primitive.vertexCount))")
                                }
                            }
                        } else {
                            let base = indexBuffer.contents().advanced(by: primitive.indexBufferOffset)
                            let indexPointer = base.bindMemory(to: UInt32.self, capacity: primitive.indexCount)
                            for i in 0..<min(5, primitive.indexCount) {
                                let index = indexPointer[i]
                                if Int(index) < primitive.vertexCount {
                                    let vertex = vertices[Int(index)]
                                    vrmLog("  - Index[\(i)]=\(index) -> Pos=\(vertex.position), UV=\(vertex.texCoord), Normal=\(vertex.normal)")
                                } else {
                                    vrmLog("  - Index[\(i)]=\(index) -> OUT OF BOUNDS (vertexCount=\(primitive.vertexCount))")
                                }
                            }
                        }
                        vrmLog("[FACE DATA DUMP] Complete\n")
                    }

                    // WEDGE/INDEX BUFFER DEBUG: Comprehensive validation (first frames only)
                    if frameCounter < 2 {
                        let elemSize = primitive.indexType == .uint32 ? 4 : 2
                        let offset = primitive.indexBufferOffset
                        let length = indexBuffer.length
                        let count = primitive.indexCount

                        if offset != 0 {
                            vrmLog("[OFFSET WARNING] Non-zero offset! mesh='\(meshName)' offset=\(offset)")
                        }
                        if offset % elemSize != 0 {
                            vrmLog("[INDEX ERROR] Misaligned offset! offset=\(offset) elemSize=\(elemSize)")
                        }
                        if offset + count * elemSize > length {
                            vrmLog("[INDEX ERROR] Out of bounds! offset=\(offset) + count*elemSize=\(count*elemSize) > length=\(length)")
                        }

                        if primitive.primitiveType == MTLPrimitiveType.triangleStrip {
                            vrmLog("[DRAW] ⚠️ Drawing TRIANGLE_STRIP with \(primitive.indexCount) indices - mesh='\(meshName)'")
                        }

                        if primitive.indexType == .uint16 {
                            let base = indexBuffer.contents().advanced(by: primitive.indexBufferOffset)
                            let ptr = base.bindMemory(to: UInt16.self, capacity: primitive.indexCount)
                            let samplesToCheck = min(24, primitive.indexCount)
                            var maxIdx: UInt16 = 0
                            for i in 0..<samplesToCheck {
                                let idx = ptr[i]
                                maxIdx = max(maxIdx, idx)
                                if idx >= primitive.vertexCount {
                                    vrmLog("[WEDGE FOUND] Out-of-bounds index! mesh='\(meshName)' index[\(i)]=\(idx) >= vertexCount=\(primitive.vertexCount)")
                                }
                            }
                            if meshName.lowercased().contains("other") || meshName.lowercased().contains("hair") {
                                vrmLog("[INDEX SAMPLE] mesh='\(meshName)' material='\(materialName)' meshIndex=\(item.meshIndex) primitiveIndex=\(meshPrimIndex)")
                                vrmLog("  - First 12 indices: \((0..<min(12, primitive.indexCount)).map { ptr[$0] })")
                                vrmLog("  - Max index in sample: \(maxIdx), vertexCount: \(primitive.vertexCount)")
                                vrmLog("  - Index count: \(primitive.indexCount), triangles: \(primitive.indexCount/3)")
                                vrmLog("  - Index buffer GPU address: 0x\(String(indexBuffer.gpuAddress, radix: 16))")
                                vrmLog("  - Index buffer length: \(indexBuffer.length) bytes")
                                vrmLog("  - Index buffer offset: \(primitive.indexBufferOffset)")
                                if let vertexBuffer = primitive.vertexBuffer {
                                    vrmLog("  - Vertex buffer GPU address: 0x\(String(vertexBuffer.gpuAddress, radix: 16))")
                                    vrmLog("  - Vertex buffer length: \(vertexBuffer.length) bytes")
                                }
                            }
                        } else {
                            let base = indexBuffer.contents().advanced(by: primitive.indexBufferOffset)
                            let ptr = base.bindMemory(to: UInt32.self, capacity: primitive.indexCount)
                            let samplesToCheck = min(24, primitive.indexCount)
                            var maxIdx: UInt32 = 0
                            for i in 0..<samplesToCheck {
                                let idx = ptr[i]
                                maxIdx = max(maxIdx, idx)
                                if idx >= primitive.vertexCount {
                                    vrmLog("[WEDGE FOUND] Out-of-bounds index! mesh='\(meshName)' index[\(i)]=\(idx) >= vertexCount=\(primitive.vertexCount)")
                                }
                            }
                            if meshName.lowercased().contains("other") || meshName.lowercased().contains("hair") {
                                vrmLog("[INDEX SAMPLE] mesh='\(meshName)' material='\(materialName)' meshIndex=\(item.meshIndex) primitiveIndex=\(meshPrimIndex)")
                                vrmLog("  - First 12 indices: \((0..<min(12, primitive.indexCount)).map { ptr[$0] })")
                                vrmLog("  - Max index: \(maxIdx), vertexCount: \(primitive.vertexCount)")
                                vrmLog("  - Index count: \(primitive.indexCount), triangles: \(primitive.indexCount/3)")
                                vrmLog("  - Index buffer GPU address: 0x\(String(indexBuffer.gpuAddress, radix: 16))")
                                vrmLog("  - Index buffer length: \(indexBuffer.length) bytes")
                                vrmLog("  - Index buffer offset: \(primitive.indexBufferOffset)")
                                if let vertexBuffer = primitive.vertexBuffer {
                                    vrmLog("  - Vertex buffer GPU address: 0x\(String(vertexBuffer.gpuAddress, radix: 16))")
                                    vrmLog("  - Vertex buffer length: \(vertexBuffer.length) bytes")
                                }
                            }
                        }
                    }

                    precondition(primitive.indexBufferOffset == 0,
                               "[INDEX BUG] Primitive has its own buffer but a non-zero offset! Offset: \(primitive.indexBufferOffset)")

                    encoder.drawIndexedPrimitives(
                        type: primitive.primitiveType,
                        indexCount: primitive.indexCount,
                        indexType: primitive.indexType,
                        indexBuffer: indexBuffer,
                        indexBufferOffset: MToonOutlineDraw.indexBufferOffset(for: primitive)
                    )
                recordDraw(item, skin: resolvedSkin, isSkinned: isSkinned,
                           morphFlag: preSkinnedBuf != nil ? 2 : (morphedPosBuffer != nil ? 1 : 0), pass: .surface)
                totalPrimitivesDrawn += 1
                totalTriangles += primitive.indexCount / 3
                performanceTracker?.recordDrawCall(triangles: primitive.indexCount / 3, vertices: primitive.vertexCount)

                if encodeMergedHull {
                    item.frameHullMatOffset = encodeMergedOutlineHull(
                        encoder: encoder,
                        primitive: primitive,
                        indexBuffer: indexBuffer,
                        materialIndex: item.attachment == nil ? primitive.materialIndex : nil,
                        baseUniforms: mtoonUniforms,
                        depthBias: colorDepthBias,
                        reusedOffset: resolveFreshMaterial ? -1 : item.frameHullMatOffset)
                    recordDraw(item, skin: resolvedSkin, isSkinned: isSkinned,
                               morphFlag: preSkinnedBuf != nil ? 2 : (morphedPosBuffer != nil ? 1 : 0), pass: .mergedOutline)
                    performanceTracker?.recordDrawCall(triangles: primitive.indexCount / 3, vertices: primitive.vertexCount)
                }
            } else {
                if strict != .off {
                    do {
                        try strictValidator?.recordDrawCall(
                            vertexCount: primitive.vertexCount,
                            indexCount: 0,
                            primitiveIndex: item.meshIndex
                        )
                    } catch {
                        if strict == .fail {
                            if ownsRenderEncoder { encoder.endEncoding() }
                            vrmLog("❌ [VRMRenderer] Draw validation failed: \(error)")
                        } else {
                            vrmLog("⚠️ [VRMRenderer] Draw validation warning: \(error)")
                        }
                        continue
                    }
                }

                if resolveFreshMaterial {
                    item.frameMaterialEpoch = materialSlotEpoch
                    item.frameColorMatOffset = bindMaterialUniforms(
                        encoder: encoder,
                        uniforms: &mtoonUniforms,
                        reusedOffset: -1
                    )
                } else {
                    _ = bindMaterialUniforms(
                        encoder: encoder,
                        uniforms: &mtoonUniforms,
                        reusedOffset: item.frameColorMatOffset
                    )
                }
                bindOutlineWidthVertexTexture(encoder: encoder, material: drawMaterial, model: model)
                encoderStateCache.setFragmentBuffer(encoder, uniformsBuffer, offset: uniformOffset, index: 1)

                encoder.drawPrimitives(
                    type: primitive.primitiveType,
                    vertexStart: 0,
                    vertexCount: primitive.vertexCount
                )
                recordDraw(item, skin: resolvedSkin, isSkinned: isSkinned,
                           morphFlag: preSkinnedBuf != nil ? 2 : (morphedPosBuffer != nil ? 1 : 0), pass: .surface)
                totalPrimitivesDrawn += 1
                totalTriangles += primitive.vertexCount / 3
                performanceTracker?.recordDrawCall(triangles: primitive.vertexCount / 3, vertices: primitive.vertexCount)
            }
        }

        if shouldDrawUltraHairStrands && !encodedUltraHairStrands {
            encodeUltraHairStrandsIntoMainPass(encoder: encoder, model: model)
            encodedUltraHairStrands = true
        }

        if !compositorDeferCompletion {
            frameCounter += 1
        }

        lastDrawnFrame = VRMDrawnFrame(
            model: ObjectIdentifier(model),
            revision: model.revisionLocked,
            frameIndex: UInt64(frameCounter),
            viewMatrix: viewMatrix,
            projectionMatrix: projectionMatrix)

        performanceTracker?.beginPhase(.outlinePass)
        renderMToonOutlines(
            encoder: encoder,
            renderItems: allItems,
            model: model,
            uniformsBuffer: uniformsBuffer,
            uniformOffset: uniformOffset,
            morphedBuffers: morphedBuffers,
            preSkinnedBuffers: preSkinnedBuffers,
            frustum: frameFrustum,
            skinnedAvatarCulled: skinnedAvatarCulled,
            simulate: simulate || compositePopulateMaterialSlots
        )
        performanceTracker?.endPhase(.outlinePass)

        performanceTracker?.endPhase(.commandEncode)
        if ownsRenderEncoder {
            encoder.endEncoding()
        }

        if compositorDeferCompletion {
            return
        }

        finishOffscreenFrame(commandBuffer: commandBuffer)
    }

    private func finishDeferredCompositorFrame(commandBuffer: MTLCommandBuffer, encodedRenderPass: Bool = true) {
        frameCounter += 1
        if compositorHeldSlot {
            finishOffscreenFrame(commandBuffer: commandBuffer, encodedRenderPass: encodedRenderPass)
        }
        compositorMorphedBuffers = [:]
        compositorPreSkinnedBuffers = [:]
        compositorHeldSlot = false
    }

    /// Ends frame bookkeeping and attaches the inflight-slot completion handler.
    private func finishOffscreenFrame(commandBuffer: MTLCommandBuffer, encodedRenderPass: Bool = true) {
        // End performance tracking
        performanceTracker?.endFrame()

        // End frame validation
        if strict != .off {
            do {
                try strictValidator?.endFrame(requireDrawCalls: encodedRenderPass)
            } catch {
                if strict == .fail {
                    vrmLog("❌ [VRMRenderer] Frame validation failed: \(error)")
                } else {
                    vrmLog("⚠️ [VRMRenderer] Frame validation warning: \(error)")
                }
            }
        }

        // Add command buffer completion handler for error checking and semaphore signaling.
        // The semaphore is captured STRONGLY (not through weak self): if the
        // renderer's last reference drops while this frame is still on the GPU
        // (host tears down its render loop — e.g. a visionOS immersive space
        // closing), a `self?.…signal()` would be skipped and the semaphore
        // would be deallocated below its creation value, which libdispatch
        // traps on ("BUG IN CLIENT OF LIBDISPATCH: Semaphore object
        // deallocated while in use"). Holding it here keeps it alive until
        // every outstanding wait has been balanced.
        let inflight = inflightSemaphore
        commandBuffer.addCompletedHandler { [weak self] buffer in
            // Signal that this frame's uniform buffer is available again
            inflight.signal()

            // Record GPU timing if performance tracking is enabled
            if let tracker = self?.performanceTracker {
                let gpuTime = buffer.gpuEndTime - buffer.gpuStartTime
                tracker.recordGPUTime(gpuTime)
            }

            if self?.config.checkCommandBufferErrors == true {
                if buffer.status == .error {
                    let error = buffer.error
                    if self?.strict == .fail {
                        vrmLog("❌ [VRMRenderer] Command buffer failed: \(error?.localizedDescription ?? "unknown error")")
                    } else if self?.strict == .warn {
                        vrmLog("⚠️ [StrictMode] Command buffer error: \(error?.localizedDescription ?? "unknown")")
                    }
                }
            }
        }
    }

    // MARK: - Contact Shadow

    /// Draws a soft, radial ground shadow under the model's footprint (see
    /// ``ContactShadowFootprint``). Reuses the sprite pipeline and its unit
    /// quad; disabling it removes the draw entirely.
    ///
    /// Bypasses the encoder state cache, so it resets the cache afterwards the
    /// same way the depth prepass does.
    private func renderContactShadow(
        encoder: MTLRenderCommandEncoder,
        model: VRMModel,
        viewMatrix: matrix_float4x4,
        projectionMatrix: matrix_float4x4,
        viewportSize: SIMD2<Float>
    ) {
        let opacity = contactShadowOpacity.isFinite ? max(0, min(contactShadowOpacity, 1)) : 0
        guard opacity > 0 else { return }
        if spritePipelineState == nil {
            setupSpritePipeline()
        }
        guard let pipeline = spritePipelineState,
              let vertexBuffer = spriteVertexBuffer,
              let indexBuffer = spriteIndexBuffer,
              let shadowTexture = contactShadowTexture ?? makeContactShadowTexture(),
              let sampler = samplerStates["default"],
              let footprint = contactShadowFootprint(model: model) else {
            return
        }
        contactShadowTexture = shadowTexture

        let scale = contactShadowScale.isFinite ? max(0.1, contactShadowScale) : 1.15
        let radius = max(footprint.radius * scale, 0.01)
        // A small lift keeps the quad in front of an authored ground plane at
        // the model's base without visibly floating.
        let centerY = footprint.center.y + 0.0015

        // Local quad XY plane -> world XZ plane. Column 1 maps local +Y to
        // world -Z; column 2 maps local +Z to world +Y.
        var modelMatrix = matrix_identity_float4x4
        modelMatrix.columns.0 = SIMD4<Float>(radius * 2, 0, 0, 0)
        modelMatrix.columns.1 = SIMD4<Float>(0, 0, -radius * 2 * 0.72, 0)
        modelMatrix.columns.2 = SIMD4<Float>(0, 1, 0, 0)
        modelMatrix.columns.3 = SIMD4<Float>(footprint.center.x, centerY, footprint.center.z, 1)

        var spriteUniforms = SpriteUniformsCPU(
            viewProjectionMatrix: simd_mul(projectionMatrix, viewMatrix),
            viewportSize: viewportSize)
        var instance = SpriteInstanceCPU(
            modelMatrix: modelMatrix,
            tintColor: SIMD4<Float>(0, 0, 0, opacity))

        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthStencilStates["blend"])
        encoder.setCullMode(.none)
        encoder.setDepthBias(0, slopeScale: 0, clamp: 0)
        encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(
            &spriteUniforms,
            length: MemoryLayout<SpriteUniformsCPU>.stride,
            index: 1)
        encoder.setVertexBytes(
            &instance,
            length: MemoryLayout<SpriteInstanceCPU>.stride,
            index: 2)
        encoder.setFragmentTexture(shadowTexture, index: 0)
        encoder.setFragmentSamplerState(sampler, index: 0)
        encoder.drawIndexedPrimitives(
            type: .triangle,
            indexCount: spriteIndexCount,
            indexType: .uint16,
            indexBuffer: indexBuffer,
            indexBufferOffset: 0)
        performanceTracker?.recordDrawCall(triangles: 2, vertices: 4)
        encoderStateCache.reset()
    }

    /// Current contact-shadow footprint: the foot joints for a skinned
    /// humanoid, the world bounds of every visible mesh primitive otherwise.
    func contactShadowFootprint(model: VRMModel) -> ContactShadowFootprint? {
        let entries = contactShadowMeshEntries(for: model)
        var boxes: [ContactShadowFootprint.MeshBox] = []
        boxes.reserveCapacity(entries.count)
        for entry in entries {
            if entry.primitive.isHidden || entry.node.isEffectivelyHidden {
                continue
            }
            boxes.append(ContactShadowFootprint.MeshBox(
                localMin: entry.localMin,
                localMax: entry.localMax,
                transform: entry.transformNode.worldMatrix))
        }
        guard let bounds = ContactShadowFootprint.worldBounds(of: boxes) else { return nil }

        if !model.skins.isEmpty, let humanoid = model.humanoid {
            let footBones: [VRMHumanoidBone] = [.leftFoot, .rightFoot, .leftToes, .rightToes]
            let feet: [SIMD3<Float>] = footBones.compactMap { bone in
                guard let index = humanoid.getBoneNode(bone), index >= 0, index < model.nodes.count else { return nil }
                return model.nodes[index].worldPosition
            }
            var legLength: Float = 0
            if let hips = humanoid.getBoneNode(.hips), hips >= 0, hips < model.nodes.count {
                legLength = model.nodes[hips].worldPosition.y - bounds.min.y
            }
            if let footprint = ContactShadowFootprint.fromFeet(feet, groundY: bounds.min.y, legLength: legLength) {
                return footprint
            }
        }
        return ContactShadowFootprint.fromMeshBounds(boxes)
    }

    /// Per-model primitive bounds for the contact shadow, cached by model identity + topology revision.
    /// Hidden status is evaluated dynamically at consumption time in ``contactShadowFootprint(model:)``.
    private func contactShadowMeshEntries(for model: VRMModel) -> [ContactShadowMeshEntry] {
        let key = ObjectIdentifier(model)
        let topoRev = model.topologyRevision
        if let cached = contactShadowMeshCache, cached.model == key, cached.topologyRevision == topoRev {
            return cached.entries
        }
        var entries: [ContactShadowMeshEntry] = []
        for content in model.allSceneContentsLocked() {
            for node in content.nodes {
                guard let meshIndex = node.mesh, meshIndex >= 0, meshIndex < content.meshes.count else { continue }
                var transformNode = node
                if node.skin != nil {
                    while let parent = transformNode.parent { transformNode = parent }
                }
                for primitive in content.meshes[meshIndex].primitives where primitive.vertexCount > 0 {
                    entries.append(ContactShadowMeshEntry(
                        node: node,
                        primitive: primitive,
                        transformNode: transformNode,
                        localMin: primitive.localMin,
                        localMax: primitive.localMax))
                }
            }
        }
        contactShadowMeshCache = (key, topoRev, entries)
        return entries
    }

    /// Builds the 64×64 radial alpha texture used by the contact-shadow quad.
    private func makeContactShadowTexture() -> MTLTexture? {
        let size = 64
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: size,
            height: size,
            mipmapped: false)
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            return nil
        }
        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        for y in 0..<size {
            for x in 0..<size {
                let nx = (Float(x) + 0.5) / Float(size) * 2 - 1
                let ny = (Float(y) + 0.5) / Float(size) * 2 - 1
                // Slightly squashed ellipse reads as a grounded footprint
                // rather than a perfect disc.
                let r = sqrt(nx * nx + (ny * 1.15) * (ny * 1.15))
                let alpha = pow(max(0, 1 - r), 1.7)
                let index = (y * size + x) * 4
                pixels[index] = 255
                pixels[index + 1] = 255
                pixels[index + 2] = 255
                pixels[index + 3] = UInt8(max(0, min(alpha * 255, 255)))
            }
        }
        pixels.withUnsafeBytes { raw in
            texture.replace(
                region: MTLRegionMake2D(0, 0, size, size),
                mipmapLevel: 0,
                withBytes: raw.baseAddress!,
                bytesPerRow: size * 4)
        }
        return texture
    }

    // MARK: - MToon Outline Rendering

    @inline(__always)
    private func bindMaterialUniforms(
        encoder: MTLRenderCommandEncoder,
        uniforms: inout MToonMaterialUniforms,
        reusedOffset: Int
    ) -> Int {
        if reusedOffset >= 0,
           currentUniformBufferIndex < materialUniformsBuffers.count,
           reusedOffset + MemoryLayout<MToonMaterialUniforms>.stride <= materialUniformsBuffers[currentUniformBufferIndex].length {
            let buffer = materialUniformsBuffers[currentUniformBufferIndex]
            encoderStateCache.setVertexBuffer(encoder, buffer, offset: reusedOffset, index: 8)
            encoderStateCache.setFragmentBuffer(encoder, buffer, offset: reusedOffset, index: 8)
            return reusedOffset
        }

        guard currentUniformBufferIndex < materialUniformsBuffers.count else {
            encoder.setVertexBytes(&uniforms, length: MemoryLayout<MToonMaterialUniforms>.stride, index: 8)
            encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MToonMaterialUniforms>.stride, index: 8)
            encoderStateCache.invalidateVertexBuffer(index: 8)
            encoderStateCache.invalidateFragmentBuffer(index: 8)
            return -1
        }

        let slotIndex = frameMaterialSlotCursor
        frameMaterialSlotCursor += 1
        let byteOffset = slotIndex * Self.materialUniformSlotStride
        let requiredLength = (slotIndex + 1) * Self.materialUniformSlotStride
        var buffer = materialUniformsBuffers[currentUniformBufferIndex]
        if buffer.length < requiredLength {
            let newCap = max(requiredLength, buffer.length * 2)
            if let grown = device.makeBuffer(length: newCap, options: .storageModeShared) {
                grown.label = "Material Uniform Buffer \(currentUniformBufferIndex)"
                if byteOffset > 0 {
                    grown.contents().copyMemory(from: buffer.contents(), byteCount: byteOffset)
                }
                materialUniformsBuffers[currentUniformBufferIndex] = grown
                buffer = grown
            } else {
                encoder.setVertexBytes(&uniforms, length: MemoryLayout<MToonMaterialUniforms>.stride, index: 8)
                encoder.setFragmentBytes(&uniforms, length: MemoryLayout<MToonMaterialUniforms>.stride, index: 8)
                encoderStateCache.invalidateVertexBuffer(index: 8)
                encoderStateCache.invalidateFragmentBuffer(index: 8)
                return -1
            }
        }

        buffer.contents()
            .advanced(by: byteOffset)
            .copyMemory(from: &uniforms, byteCount: MemoryLayout<MToonMaterialUniforms>.stride)
        encoderStateCache.setVertexBuffer(encoder, buffer, offset: byteOffset, index: 8)
        encoderStateCache.setFragmentBuffer(encoder, buffer, offset: byteOffset, index: 8)
        return byteOffset
    }

    /// Opaque-only depth prepass (experimental, gated by ``RendererConfig/enableDepthPrepass``).
    /// Writes depth for opaque, non-face geometry using the position-only depth
    /// pipelines so the fragment-bound main pass can early-Z reject occluded
    /// fragments. Uses raw encoder calls and resets the encoder state cache on
    /// exit so the main loop re-binds cleanly. Returns true if it issued draws.
    @discardableResult
    private func renderDepthPrepass(
        encoder: MTLRenderCommandEncoder,
        itemsToRender: [RenderItem],
        morphedBuffers: [MorphKey: MTLBuffer],
        preSkinnedBuffers: [PreSkinStreamKey: MTLBuffer],
        model: VRMModel,
        frustum: Frustum,
        skinnedAvatarCulled: Bool,
        hasSkinning: Bool
    ) -> Bool {
        guard depthPrepassPipelineState != nil || skinnedDepthPrepassPipelineState != nil,
              let prepassState = prepassDepthState else { return false }

        encoder.setDepthStencilState(prepassState)
        encoder.setCullMode(.back)
        encoder.setFrontFacing(.counterClockwise)
        applyDepthBias(encoder, 0.0, slopeScale: 0.0, clamp: 0.0)

        var issued = false
        for item in itemsToRender {
            if item.attachment?.isHidden == true || item.primitive.isHidden || item.node.isEffectivelyHidden { continue }
            guard item.effectiveAlphaMode == .opaque, !item.isFaceMaterial else { continue }
            let primitive = item.primitive
            guard let vertexBuffer = primitive.vertexBuffer,
                  let indexBuffer = primitive.indexBuffer else { continue }

            let contentSkins = item.content.skins
            let contentHasSkinning = !contentSkins.isEmpty
            let nodeHasSkin = item.node.skin != nil && contentHasSkinning
            let meshUsesSkinning = primitive.hasJoints && primitive.hasWeights
            let isSkinned = !disableSkinning && (nodeHasSkin || meshUsesSkinning) && contentHasSkinning

            var resolvedSkin: VRMSkin?
            if isSkinned {
                let guardSkinIndex = item.node.skin ?? (meshUsesSkinning ? 0 : -1)
                if guardSkinIndex >= 0, guardSkinIndex < contentSkins.count {
                    let skin = contentSkins[guardSkinIndex]
                    if primitive.requiredPaletteSize > skin.joints.count {
                        continue
                    }
                    resolvedSkin = skin
                }
            }

            if isSkinned {
                if skinnedAvatarCulled { continue }
            } else {
                let aabb = AABBTransform.worldAABB(
                    localMin: primitive.localMin,
                    localMax: primitive.localMax,
                    modelMatrix: item.node.worldMatrix)
                if frustum.cullsAABB(min: aabb.min, max: aabb.max) { continue }
            }

            let pipeline = isSkinned ? skinnedDepthPrepassPipelineState : depthPrepassPipelineState
            guard let pipeline else { continue }
            encoder.setRenderPipelineState(pipeline)

            uniforms.modelMatrix = isSkinned ? matrix_identity_float4x4 : item.node.worldMatrix

            encoder.setVertexBuffer(vertexBuffer, offset: 0, index: ResourceIndices.vertexBuffer)
            if isSkinned {
                bindAttributeStream(encoder, primitive: primitive)
            }

            let preSkinnedBuf = resolvedSkin.flatMap { skin in
                preSkinnedBuffers[PreSkinStreamKey(streamID: primitive.morphStreamID, skinID: ObjectIdentifier(skin))]
            }
            if let preSkinnedBuf {
                encoder.setVertexBuffer(preSkinnedBuf, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                var flag: UInt32 = 2
                encoder.setVertexBytes(&flag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
            } else if let morphedPosBuffer = morphedBuffers[ObjectIdentifier(primitive)] {
                encoder.setVertexBuffer(morphedPosBuffer, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                var flag: UInt32 = 1
                encoder.setVertexBytes(&flag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
            } else {
                if emptyFloat3Buffer == nil {
                    emptyFloat3Buffer = device.makeBuffer(length: MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared)
                }
                encoder.setVertexBuffer(emptyFloat3Buffer, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                var flag: UInt32 = 0
                encoder.setVertexBytes(&flag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
            }

            encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: ResourceIndices.uniformsBuffer)

            if isSkinned {
                if preSkinnedBuf == nil,
                   let skin = resolvedSkin,
                   let jointBuffer = skinningSystem?.getJointMatricesBuffer() {
                    let byteOffset = skinningSystem?.getBufferOffset(for: skin) ?? skin.bufferByteOffset
                    encoder.setVertexBuffer(jointBuffer, offset: byteOffset, index: ResourceIndices.jointMatricesBuffer)
                } else if let identityJoints = skinningSystem?.identityJointMatricesBuffer {
                    encoder.setVertexBuffer(identityJoints, offset: 0, index: ResourceIndices.jointMatricesBuffer)
                }
                if primitive.firstPersonHiddenFlagsBuffer == nil && primitive.vertexCount > 0 {
                    let length = primitive.vertexCount * MemoryLayout<UInt8>.stride
                    if let buffer = device.makeBuffer(length: length, options: .storageModeShared) {
                        memset(buffer.contents(), 0, length)
                        primitive.firstPersonHiddenFlagsBuffer = buffer
                    }
                }
                if let fpBuffer = primitive.firstPersonHiddenFlagsBuffer {
                    encoder.setVertexBuffer(fpBuffer, offset: 0, index: ResourceIndices.firstPersonHiddenFlagsBuffer)
                }
            }

            let prepassBias = depthBiasParameters(for: item)
            applyDepthBias(encoder, prepassBias.bias, slopeScale: prepassBias.slopeScale, clamp: prepassBias.clamp)

            encoder.drawIndexedPrimitives(
                type: primitive.primitiveType,
                indexCount: primitive.indexCount,
                indexType: primitive.indexType,
                indexBuffer: indexBuffer,
                indexBufferOffset: primitive.indexBufferOffset
            )
            issued = true
        }

        encoderStateCache.reset()
        return issued
    }

    private func bindOutlineWidthVertexTexture(
        encoder: MTLRenderCommandEncoder,
        material: VRMMaterial?,
        model: VRMModel
    ) {
        var texture: MTLTexture?
        var sampler: MTLSamplerState?
        var animationMask: MTLTexture?
        material?.withMToon { mtoon in
            if let outlineTex = mtoon.outlineWidthMultiplyTexture,
               let mtlTexture = outlineTex.mtlTexture {
                texture = mtlTexture
                sampler = outlineTex.sampler ?? defaultSamplerState
            }
            animationMask = mtoon.uvAnimationMaskTexture?.mtlTexture
        }
        if texture == nil {
            texture = outlineWidthFallbackTexture ?? makeOutlineWidthFallbackTexture()
            sampler = defaultSamplerState
        }
        encoderStateCache.setVertexTexture(encoder, texture, index: 0)
        encoderStateCache.setVertexSamplerState(encoder, sampler, index: 0)
        encoderStateCache.setVertexTexture(encoder, animationMask ?? outlineWidthFallbackTexture ?? makeOutlineWidthFallbackTexture(), index: 1)
    }

    private func makeOutlineWidthFallbackTexture() -> MTLTexture? {
        if let existing = outlineWidthFallbackTexture { return existing }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        descriptor.usage = .shaderRead
        guard let texture = device.makeTexture(descriptor: descriptor) else { return nil }
        var pixel: [UInt8] = [255, 255, 255, 255]
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &pixel, bytesPerRow: 4)
        outlineWidthFallbackTexture = texture
        return texture
    }

    /// Issues the inverted hull for a material whose outline is merged into its
    /// color draw. The hull reuses the color draw's pipeline, depth bias, and
    /// bindings; only the material uniforms, depth-stencil state, and cull mode
    /// differ. Keeping the color draw's depth bias prevents the hull from jumping
    /// ahead of its own slope-biased surface at grazing angles.
    ///
    /// It is a separate draw rather than a second instance because Metal binds
    /// one depth-stencil state per draw: the hull must test `.lessEqual` and
    /// never write, exactly as the dedicated outline pass does, while the color
    /// draw keeps whatever depth policy its alpha mode / face category chose.
    /// Every following state is re-bound by the next loop iteration, and the
    /// encoder ends right after the dedicated outline pass, so nothing here
    /// needs restoring.
    @discardableResult
    private func encodeMergedOutlineHull(
        encoder: MTLRenderCommandEncoder,
        primitive: VRMPrimitive,
        indexBuffer: MTLBuffer,
        materialIndex: Int?,
        baseUniforms: MToonMaterialUniforms,
        depthBias: (bias: Float, slopeScale: Float, clamp: Float),
        reusedOffset: Int = -1
    ) -> Int {
        guard let hullDepthState = blendDepthState ?? depthStencilStates[MToonOutlineDraw.hullDepthStateKey] else { return -1 }

        encoderStateCache.setDepthStencilState(encoder, hullDepthState)
        encoderStateCache.setCullMode(encoder, .front)
        applyDepthBias(encoder, depthBias.bias, slopeScale: depthBias.slopeScale, clamp: depthBias.clamp)

        var hullUniforms = baseUniforms
        if reusedOffset < 0 {
            hullUniforms.outlineWidthFactor *= effectiveOutlineWidthScale
            hullUniforms.outlineMinPixels = outlineMinimumPixels
            let globalColor = outlineColor
            if globalColor.x > 0 || globalColor.y > 0 || globalColor.z > 0 {
                hullUniforms.outlineColorFactor = globalColor
            }
            if let materialIndex,
               expressionController?.hasMaterialColorOverrides == true,
               let outlineOverride = expressionController?.getMaterialColorOverride(
                   materialIndex: materialIndex, type: .outlineColor) {
                hullUniforms.outlineColorFactor = SIMD3<Float>(outlineOverride.x, outlineOverride.y, outlineOverride.z)
            }
        }

        let offset = bindMaterialUniforms(
            encoder: encoder,
            uniforms: &hullUniforms,
            reusedOffset: reusedOffset
        )

        encoder.drawIndexedPrimitives(
            type: primitive.primitiveType,
            indexCount: primitive.indexCount,
            indexType: primitive.indexType,
            indexBuffer: indexBuffer,
            indexBufferOffset: MToonOutlineDraw.indexBufferOffset(for: primitive),
            instanceCount: 1,
            baseVertex: 0,
            baseInstance: Int(MToonOutlineDraw.hullInstanceID)
        )
        return offset
    }

    /// Writes the opt-in surface-extension uniforms for one draw. With every
    /// extension off the payload keeps its extension-free values: metallic 0 (the shader
    /// skips the finish), no hair band, no crease AO.
    private func applySurfaceExtensionUniforms(
        _ uniforms: inout MToonMaterialUniforms,
        material: VRMMaterial
    ) {
        if config.enableMaterialFinish || material.hasCosmeticFinishMap {
            uniforms.metallicFactor = material.metallicFactor
            uniforms.roughnessFactor = material.roughnessFactor
        } else {
            uniforms.metallicFactor = 0
        }
        let hair = hairHighlight
        let hairOn = hairHighlightMaterials.contains(ObjectIdentifier(material))
        uniforms.hairHighlightStrength = hairOn ? hair.resolvedStrength : 0
        uniforms.hairHighlightSharpness = hair.resolvedSharpness
        let crease = ssaoStrength.isFinite ? max(0, min(ssaoStrength, 2)) : 0
        var resolvedCrease = config.enableSSAO ? crease : 0
        if advancedHairMaterials.contains(ObjectIdentifier(material)), hairProfile.creaseAOStrength > 0 {
            resolvedCrease = max(resolvedCrease, min(hairProfile.creaseAOStrength, 2))
        }
        uniforms.ssaoStrength = resolvedCrease
    }

    private func encodeUltraHairStrandsIntoMainPass(
        encoder: MTLRenderCommandEncoder,
        model: VRMModel
    ) {
        guard let strandSys = ensureHairStrandSystemIfNeeded(),
              let shadowTex = ensureHairShadowPassIfNeeded()?.effectiveShadowTexture else { return }
        let encodedCount = strandSys.encodeMainPassLocked(
            encoder: encoder,
            model: model,
            profile: hairProfile,
            cameraMode: cameraMode,
            useReverseZ: useReverseZ,
            viewMatrix: viewMatrix,
            projectionMatrix: projectionMatrix,
            shadowTexture: shadowTex,
            shadowViewProjection: hairShadowPass?.lastShadowViewProjection ?? matrix_identity_float4x4,
            shadowTexelSize: hairShadowPass?.activeShadowTexelSize ?? 0,
            frameSlot: currentUniformBufferIndex
        )
        lastEncodedHairStrandCount = encodedCount
        // Clear fragment texture slot 0 so subsequent textureless MToon draws (e.g. MASK A2C
        // fallback pipelines where baseColorTexture stays live) never inherit the depth shadow map.
        encoder.setFragmentTexture(nil, index: ResourceIndices.baseColorTexture)
        encoderStateCache.reset()
        lastPipelineState = nil
    }

    /// Recomputes which materials opt into advanced hair shading or receive head-local
    /// hair-on-face shadows when the model, topology, or ``hairProfile`` changes.
    private func refreshHairProfileMaterials(model: VRMModel) {
        let key = ObjectIdentifier(model)
        let topoRev = model.topologyRevision
        let profile = hairProfile
        if hairProfileMaterialsKey?.model == key,
           hairProfileMaterialsKey?.topologyRevision == topoRev,
           hairProfileMaterialsKey?.profile == profile {
            return
        }
        var hairMats = Set<ObjectIdentifier>()
        var faceMats = Set<ObjectIdentifier>()
        if profile.shadingTier != .none || profile.enableHairShadow {
            for content in model.allSceneContentsLocked() {
                let isHairAttachment = (content as? VRMAttachmentInstance)?.hairStyle != nil
                for material in content.materials {
                    let id = ObjectIdentifier(material)
                    if profile.matchesHairMaterial(material.name)
                        || (isHairAttachment && VRMHairCosmeticOptions.defaultMatchesHostHairMaterial(material.name)) {
                        hairMats.insert(id)
                    } else if profile.matchesFaceShadowReceiver(material.name) {
                        faceMats.insert(id)
                    }
                }
            }
        }
        advancedHairMaterials = hairMats
        hairShadowReceiverMaterials = faceMats
        hairProfileMaterialsKey = (key, topoRev, profile)
    }

    /// Recomputes which materials receive the hair band when the model or
    /// ``VRMRenderer/hairHighlight`` changed, so the per-draw path does no
    /// string matching.
    private func refreshHairHighlightMaterials(model: VRMModel) {
        let key = ObjectIdentifier(model)
        let topoRev = model.topologyRevision
        let hair = hairHighlight
        if hairHighlightMaterialsKey?.model == key,
           hairHighlightMaterialsKey?.topologyRevision == topoRev,
           hairHighlightMaterialsKey?.config == hair {
            return
        }
        var highlighted = Set<ObjectIdentifier>()
        for content in model.allSceneContentsLocked() {
            for material in content.materials where hair.applies(toMaterialNamed: material.name) {
                highlighted.insert(ObjectIdentifier(material))
            }
        }
        hairHighlightMaterials = highlighted
        hairHighlightMaterialsKey = (key, topoRev, hair)
    }

    private func baseMToonUniforms(material: VRMMaterial, mtoon: VRMMToonMaterial) -> MToonMaterialUniforms {
        let id = ObjectIdentifier(material)
        if let cached = baseMToonUniformsByMaterial[id] { return cached }
        let uniforms = MToonMaterialUniforms(from: mtoon)
        baseMToonUniformsByMaterial[id] = uniforms
        return uniforms
    }

    private func renderMToonOutlines(
        encoder: MTLRenderCommandEncoder,
        renderItems: [RenderItem],
        model: VRMModel,
        uniformsBuffer: MTLBuffer,
        uniformOffset: Int,
        morphedBuffers: [MorphKey: MTLBuffer],
        preSkinnedBuffers: [PreSkinStreamKey: MTLBuffer],
        frustum: Frustum,
        skinnedAvatarCulled: Bool,
        simulate: Bool
    ) {
        guard mtoonOutlinePipelineState != nil || mtoonSkinnedOutlinePipelineState != nil else {
            return
        }

        guard self.effectiveOutlineWidthScale > 0 else {
            return
        }

        encoderStateCache.setCullMode(encoder, .front)
        encoderStateCache.setFrontFacing(encoder, .counterClockwise)

        if let outlineDepthState = blendDepthState ?? depthStencilStates[MToonOutlineDraw.hullDepthStateKey] {
            encoderStateCache.setDepthStencilState(encoder, outlineDepthState)
        }

        var lastOutlineMorphFlag: UInt32? = nil

        for i in 0..<renderItems.count {
            let item = renderItems[i]
            let primitive = item.primitive
            if item.attachment?.isHidden == true || primitive.isHidden || item.node.isEffectivelyHidden {
                continue
            }

            let contentMaterials = item.content.materials
            guard let materialIndex = primitive.materialIndex,
                  materialIndex >= 0,
                  materialIndex < contentMaterials.count else {
                continue
            }

            let material = contentMaterials[materialIndex]

            let shouldDrawDedicatedOutline: Bool = material.withMToon { mtoon in
                guard mtoon.outlineWidthMode != .none,
                      mtoon.outlineWidthFactor > 0.0001 else {
                    return false
                }
                return !MToonOutlineDraw.shouldMerge(
                    globalOutlineWidth: effectiveOutlineWidthScale,
                    outlineWidthMode: mtoon.outlineWidthMode,
                    outlineWidthFactor: mtoon.outlineWidthFactor,
                    isDoubleSided: item.effectiveDoubleSided)
            } ?? false
            guard shouldDrawDedicatedOutline else {
                continue
            }

            guard let vertexBuffer = primitive.vertexBuffer,
                  let indexBuffer = primitive.indexBuffer else {
                continue
            }

            let contentSkins = item.content.skins
            let contentHasSkinning = !contentSkins.isEmpty
            let nodeHasSkin = item.node.skin != nil && contentHasSkinning
            let meshUsesSkinning = primitive.hasJoints && primitive.hasWeights
            let isSkinned = !disableSkinning && (nodeHasSkin || meshUsesSkinning) && contentHasSkinning

            var resolvedSkin: VRMSkin?
            if isSkinned {
                let guardSkinIndex = item.node.skin ?? (meshUsesSkinning ? 0 : -1)
                if guardSkinIndex >= 0, guardSkinIndex < contentSkins.count {
                    let guardSkin = contentSkins[guardSkinIndex]
                    if primitive.requiredPaletteSize > guardSkin.joints.count {
                        continue
                    }
                    resolvedSkin = guardSkin
                }
            }

            if isSkinned {
                if skinnedAvatarCulled {
                    performanceTracker?.recordCulledDraw()
                    continue
                }
            } else {
                let outlineAABB = AABBTransform.worldAABB(
                    localMin: primitive.localMin,
                    localMax: primitive.localMax,
                    modelMatrix: item.node.worldMatrix)
                if frustum.cullsAABB(min: outlineAABB.min, max: outlineAABB.max) {
                    performanceTracker?.recordCulledDraw()
                    continue
                }
            }

            guard let pipeline = isSkinned ? mtoonSkinnedOutlinePipelineState : mtoonOutlinePipelineState else {
                continue
            }

            encoderStateCache.setRenderPipelineState(encoder, pipeline)
            encoderStateCache.setVertexBuffer(encoder, vertexBuffer, offset: 0, index: ResourceIndices.vertexBuffer)
            bindAttributeStream(encoder, primitive: primitive)

            let preSkinnedBuf = resolvedSkin.flatMap { skin in
                preSkinnedBuffers[PreSkinStreamKey(streamID: primitive.morphStreamID, skinID: ObjectIdentifier(skin))]
            }
            if let preSkinnedBuf {
                encoderStateCache.setVertexBuffer(encoder, preSkinnedBuf, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                if lastOutlineMorphFlag != 2 {
                    var hasMorphedFlag: UInt32 = 2
                    encoder.setVertexBytes(&hasMorphedFlag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
                    lastOutlineMorphFlag = 2
                }
            } else if let morphedPosBuffer = morphedBuffers[ObjectIdentifier(primitive)] {
                encoderStateCache.setVertexBuffer(encoder, morphedPosBuffer, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                if lastOutlineMorphFlag != 1 {
                    var hasMorphedFlag: UInt32 = 1
                    encoder.setVertexBytes(&hasMorphedFlag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
                    lastOutlineMorphFlag = 1
                }
            } else {
                if emptyFloat3Buffer == nil {
                    emptyFloat3Buffer = device.makeBuffer(length: MemoryLayout<SIMD3<Float>>.stride, options: .storageModeShared)
                }
                encoderStateCache.setVertexBuffer(encoder, emptyFloat3Buffer, offset: 0, index: ResourceIndices.morphedPositionsBuffer)
                if lastOutlineMorphFlag != 0 {
                    var hasMorphedFlag: UInt32 = 0
                    encoder.setVertexBytes(&hasMorphedFlag, length: MemoryLayout<UInt32>.size, index: ResourceIndices.hasMorphedPositionsFlag)
                    lastOutlineMorphFlag = 0
                }
            }

            if isSkinned {
                encoderStateCache.setVertexBuffer(encoder, uniformsBuffer, offset: uniformOffset, index: ResourceIndices.uniformsBuffer)
            } else {
                uniforms.modelMatrix = item.node.worldMatrix
                uniforms.normalMatrix = item.node.normalMatrix
                encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: ResourceIndices.uniformsBuffer)
                encoderStateCache.invalidateVertexBuffer(index: ResourceIndices.uniformsBuffer)
            }

            if simulate || compositePopulateMaterialSlots || item.frameOutlineMaterialEpoch != materialSlotEpoch {
                guard var mtoonUniforms = material.withMToon({ mtoon in
                    baseMToonUniforms(material: material, mtoon: mtoon)
                }) else {
                    continue
                }
                mtoonUniforms.baseColorFactor = material.baseColorFactor
                mtoonUniforms.vrmVersion = material.vrmVersion == .v0_0 ? 0 : 1
                mtoonUniforms.outlineWidthFactor *= self.effectiveOutlineWidthScale
                mtoonUniforms.outlineMinPixels = self.outlineMinimumPixels
                mtoonUniforms.time = drawUVAnimationTime

                let globalColor = self.outlineColor
                if globalColor.x > 0 || globalColor.y > 0 || globalColor.z > 0 {
                    mtoonUniforms.outlineColorFactor = globalColor
                }

                if item.attachment == nil,
                   expressionController?.hasMaterialColorOverrides == true,
                   let outlineOverride = expressionController?.getMaterialColorOverride(materialIndex: materialIndex, type: .outlineColor) {
                    mtoonUniforms.outlineColorFactor = SIMD3<Float>(outlineOverride.x, outlineOverride.y, outlineOverride.z)
                }

                item.frameOutlineMaterialEpoch = materialSlotEpoch
                item.frameOutlineColorMatOffset = bindMaterialUniforms(
                    encoder: encoder,
                    uniforms: &mtoonUniforms,
                    reusedOffset: -1
                )
            } else {
                var dummy = MToonMaterialUniforms()
                _ = bindMaterialUniforms(
                    encoder: encoder,
                    uniforms: &dummy,
                    reusedOffset: item.frameOutlineColorMatOffset
                )
            }

            bindOutlineWidthVertexTexture(encoder: encoder, material: material, model: model)

            if isSkinned {
                if preSkinnedBuf == nil, let skin = resolvedSkin,
                   let jointBuffer = skinningSystem?.getJointMatricesBuffer() {
                    let byteOffset = skinningSystem?.getBufferOffset(for: skin) ?? skin.bufferByteOffset
                    encoderStateCache.setVertexBuffer(encoder, jointBuffer, offset: byteOffset, index: ResourceIndices.jointMatricesBuffer)
                } else if let identityJoints = skinningSystem?.identityJointMatricesBuffer {
                    encoderStateCache.setVertexBuffer(encoder, identityJoints, offset: 0, index: ResourceIndices.jointMatricesBuffer)
                }
            }

            if isSkinned {
                if primitive.firstPersonHiddenFlagsBuffer == nil && primitive.vertexCount > 0 {
                    let length = primitive.vertexCount * MemoryLayout<UInt8>.stride
                    if let buffer = device.makeBuffer(length: length, options: .storageModeShared) {
                        memset(buffer.contents(), 0, length)
                        primitive.firstPersonHiddenFlagsBuffer = buffer
                    }
                }
                if let fpBuffer = primitive.firstPersonHiddenFlagsBuffer {
                    encoderStateCache.setVertexBuffer(encoder, fpBuffer, offset: 0, index: ResourceIndices.firstPersonHiddenFlagsBuffer)
                }
            }

            let outlineBias = depthBiasParameters(for: item)
            applyDepthBias(encoder, outlineBias.bias, slopeScale: outlineBias.slopeScale + Self.outlineExtraSlopeScale, clamp: outlineBias.clamp)

            encoder.drawIndexedPrimitives(
                type: primitive.primitiveType,
                indexCount: primitive.indexCount,
                indexType: primitive.indexType,
                indexBuffer: indexBuffer,
                indexBufferOffset: MToonOutlineDraw.indexBufferOffset(for: primitive)
            )
            recordDraw(item, skin: resolvedSkin, isSkinned: isSkinned,
                       morphFlag: preSkinnedBuf != nil ? 2 : (morphedBuffers[ObjectIdentifier(primitive)] != nil ? 1 : 0),
                       pass: .dedicatedOutline)

            performanceTracker?.recordDrawCall(triangles: primitive.indexCount / 3, vertices: primitive.vertexCount)
        }

        encoderStateCache.setCullMode(encoder, .back)
        applyDepthBias(encoder, 0.0, slopeScale: 0.0, clamp: 0.0)
        if let opaqueState = opaqueDepthState {
            encoderStateCache.setDepthStencilState(encoder, opaqueState)
        }
        encoderStateCache.invalidateVertexBuffer(index: ResourceIndices.hasMorphedPositionsFlag)
    }

    private func recordDraw(
        _ item: RenderItem,
        skin: VRMSkin?,
        isSkinned: Bool,
        morphFlag: UInt32,
        pass: VRMDrawRecorder.Pass
    ) {
        guard let drawRecorder else { return }
        var bindings = encoderStateCache.snapshot()
        // The prepass already laid down this surface's depth; a replay has not. Metal shares one
        // object between equal states, so a blend or outline draw can carry this one too.
        if item.effectiveAlphaMode == .opaque, item.faceCategory == nil, !pass.isOutline,
           let state = bindings.depthStencilState, state === opaqueEqualDepthState {
            bindings.depthStencilState = opaqueDepthState
        }
        drawRecorder.append(VRMDrawRecorder.Draw(
            renderer: self,
            node: item.node,
            mesh: item.mesh,
            meshIndex: item.meshIndex,
            primitiveIndex: item.primIdxInMesh,
            geometry: VRMDrawRecorder.Geometry(item.primitive),
            materialIndex: item.primitive.materialIndex,
            materialName: item.materialName,
            attachment: item.attachment,
            skin: skin,
            isSkinned: isSkinned,
            alphaMode: item.effectiveAlphaMode,
            pass: pass,
            morphFlag: morphFlag,
            rigidUniforms: isSkinned ? nil : uniforms,
            bindings: bindings))
    }

    private func bindAttributeStream(_ encoder: MTLRenderCommandEncoder, primitive: VRMPrimitive) {
        if let attributes = primitive.attributeBuffer {
            encoderStateCache.setVertexBuffer(encoder, attributes, offset: 0, index: ResourceIndices.attributeBuffer)
        }
    }

    // MARK: - Skinning Input Validation

    private func validateSkinningInputs(primitive: VRMPrimitive, paletteCount: Int, meshName: String, materialName: String, skinIndex: Int) {
        // Joint / weight data is static after load. Sample once and reuse.
        let sample = SkinningInputValidator.resolve(
            cache: &primitive.skinningInputSample,
            vertexBuffer: primitive.attributeBuffer,
            vertexCount: primitive.vertexCount,
            paletteCount: paletteCount
        )
        guard let sample else { return }

        if frameCounter < 2 {
            vrmLog("\n[VERTEX DESCRIPTOR] Mesh '\(meshName)':")
            vrmLog("  - Vertex count: \(primitive.vertexCount)")
            vrmLog("  - Index count: \(primitive.indexCount)")
            vrmLog("  - Index type: \(primitive.indexType)")
            vrmLog("  - Primitive type: \(primitive.primitiveType)")
            vrmLog("  - Has joints: \(primitive.hasJoints)")
            vrmLog("  - Has weights: \(primitive.hasWeights)")
            vrmLog("  - Position stride: \(MemoryLayout<VRMPositionVertex>.stride) bytes")
            vrmLog("  - Attribute stride: \(MemoryLayout<VRMAttributeVertex>.stride) bytes")
        }

        if sample.hasOutOfRangeJoint {
            vrmLog("⚠️ [JOINTS BOUNDS] Mesh '\(meshName)' material '\(materialName)' skin \(skinIndex):")
            vrmLog("   max joint index \(sample.maxJointIndex) >= palette count \(paletteCount)")
            vrmLog("   → Iron Dome should have sanitized this. Check sanitizeAllMeshJoints() was called.")
        }

        if sample.hasUnnormalizedWeight && frameCounter < 2 {
            vrmLog("⚠️ [WEIGHTS SUM] Mesh '\(meshName)' material '\(materialName)' skin \(skinIndex):")
            vrmLog("   Sampled \(sample.sampledVertexCount) vertices; at least one weight sum is outside [0.99, 1.01]")
        }

        if frameCounter < 2 {
            vrmLog("✅ [SKINNING VALIDATION] Mesh '\(meshName)' skin \(skinIndex): \(sample.sampledVertexCount) vertices sampled")
        }
    }

    // MARK: - MSAA Alpha-to-Coverage Support
    
    /// Current drawable size for MSAA texture management
    private var currentDrawableSize: CGSize = .zero
    
    /// Allocates or re-creates the MSAA color texture when the drawable size changes.
    ///
    /// Call when `MTKViewDelegate.mtkView(_:drawableSizeWillChange:)` fires
    /// or whenever the host's offscreen framebuffer is resized. The renderer
    /// only allocates a texture when ``RendererConfig/sampleCount`` is `> 1`.
    ///
    /// - Parameter size: New drawable size in pixels.
    /// - Returns: `true` if a multisample texture is in place after the call (created, updated, or already valid).
    @discardableResult
    public func updateDrawableSize(_ size: CGSize) -> Bool {
        // Only recreate if size changed and MSAA is enabled
        guard size != currentDrawableSize || multisampleTexture == nil else {
            return multisampleTexture != nil
        }
        
        currentDrawableSize = size
        
        // Clean up existing texture
        multisampleTexture = nil
        
        // Create multisample texture if MSAA enabled
        guard usesMultisampling else {
            return false
        }
        
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DMultisample
        descriptor.width = Int(size.width)
        descriptor.height = Int(size.height)
        descriptor.pixelFormat = config.colorPixelFormat
        descriptor.sampleCount = config.sampleCount
        descriptor.usage = .renderTarget
        #if targetEnvironment(simulator)
        descriptor.storageMode = .private
        #else
        descriptor.storageMode = device.supportsFamily(.apple1) ? .memoryless : .private
        #endif
        
        // Debug logging
        vrmLog("[MSAA] Creating texture: \(Int(size.width))x\(Int(size.height)), samples: \(config.sampleCount), format: \(config.colorPixelFormat)")
        
        multisampleTexture = device.makeTexture(descriptor: descriptor)
        multisampleTexture?.label = "MSAA Color Texture (\(config.sampleCount)x)"
        
        if multisampleTexture != nil {
            vrmLog("[MSAA] ✅ Created multisample texture: \(Int(size.width))x\(Int(size.height)) @ \(config.sampleCount)x")
        } else {
            vrmLog("❌ [MSAA] Failed to create multisample texture - descriptor may be invalid")
            vrmLog("   Width: \(descriptor.width), Height: \(descriptor.height)")
            vrmLog("   SampleCount: \(descriptor.sampleCount), PixelFormat: \(descriptor.pixelFormat)")
        }
        
        return multisampleTexture != nil
    }
    
    /// Returns an `MTLRenderPassDescriptor` configured to draw into the renderer's MSAA color texture.
    ///
    /// The descriptor sets `loadAction = .clear` and `storeAction = .multisampleResolve`,
    /// so Metal automatically resolves to the drawable when the encoder ends. On Apple
    /// GPUs the MSAA texture is memoryless: keep `.multisampleResolve` (a store action
    /// that keeps the samples, such as `.store`, is invalid).
    ///
    /// - Returns: A configured descriptor, or `nil` when MSAA is disabled or the multisample texture has not been allocated.
    public func getMultisampleRenderPassDescriptor() -> MTLRenderPassDescriptor? {
        guard usesMultisampling, let multisampleTexture = multisampleTexture else {
            return nil
        }
        
        let descriptor = MTLRenderPassDescriptor()
        
        // Color attachment - multisample
        let colorAttachment = descriptor.colorAttachments[0]
        colorAttachment?.texture = multisampleTexture
        colorAttachment?.loadAction = .clear
        colorAttachment?.storeAction = .multisampleResolve
        colorAttachment?.clearColor = MTLClearColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
        
        return descriptor
    }
    
    /// Returns an empty `MTLRenderPassDescriptor`.
    ///
    /// Resolve happens inside the pass from ``getMultisampleRenderPassDescriptor()``.
    /// A separate resolve pass cannot read the renderer's MSAA texture, which is
    /// memoryless on Apple GPUs.
    public func getResolveRenderPassDescriptor() -> MTLRenderPassDescriptor? {
        // For now, return a basic descriptor - actual resolve happens automatically
        // when using .multisampleResolve store action
        let descriptor = MTLRenderPassDescriptor()
        return descriptor
    }
    
    /// Returns a fresh `MTLRenderPipelineDescriptor` preconfigured for alpha-to-coverage rendering of `MASK` materials.
    ///
    /// Used by hosts that want to build their own pipeline variant on top of
    /// the renderer's MASK + MSAA path. Returns `nil` when the renderer's own
    /// alpha-to-coverage pipeline has not been built (typically because MSAA
    /// is disabled).
    public func getMASKPipelineDescriptor() -> MTLRenderPipelineDescriptor? {
        guard maskAlphaToCoveragePipelineState != nil else {
            return nil
        }
        
        // Create a descriptor from the existing pipeline
        // This is a simplified version - in practice, you'd recreate from library
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.isAlphaToCoverageEnabled = true
        descriptor.colorAttachments[0].pixelFormat = config.colorPixelFormat
        
        return descriptor
    }
    
    /// Returns a function-constant-specialized MToon pipeline for the given
    /// material configuration, or `nil` to keep the fallback dynamic pipeline.
    ///
    /// Specialization is skipped for MASK materials that are routed to the
    /// alpha-to-coverage pipeline, and for any alpha-mode value outside the
    /// OPAQUE/MASK/BLEND range, so those paths continue to use the existing
    /// fallback PSOs.
    ///
    /// A debug visualization outranks that skip: it must reach every material
    /// the mode used to cover, or the frame mixes debug-coloured and shaded
    /// surfaces and misleads the diagnosis it exists for. Modes answered inside
    /// the production fragment (``MToonDebugMode``) take the ordinary path.
    func specializedMToonPipelineIfAvailable(
        isSkinned: Bool,
        materialAlphaMode: VRMAlphaMode,
        mtoonUniforms: MToonMaterialUniforms
    ) -> MTLRenderPipelineState? {
        let lightCount = MToonLightSpecialization.count(
            keyIntensity: uniforms.lightColor_packed.w,
            fillIntensity: uniforms.light1Color_packed.w,
            rimIntensity: uniforms.light2Color_packed.w
        )
        return specializedMToonPipelineIfAvailable(
            isSkinned: isSkinned,
            materialAlphaMode: materialAlphaMode,
            mtoonUniforms: mtoonUniforms,
            lightCount: lightCount,
            usesDebugFragment: MToonDebugMode.usesDebugFragment(debugUVs)
        )
    }

    private func specializedMToonPipelineIfAvailable(
        isSkinned: Bool,
        materialAlphaMode: VRMAlphaMode,
        mtoonUniforms: MToonMaterialUniforms,
        lightCount: UInt8,
        usesDebugFragment: Bool,
        enableAdvancedHair: Bool = false,
        enableHairShadowReceive: Bool = false
    ) -> MTLRenderPipelineState? {
        var features = MToonFunctionConstantKey(material: mtoonUniforms)
        features.enableMaterialization = config.enableMaterialization
        features.lightCount = lightCount
        if enableAdvancedHair {
            features.enableAdvancedHair = true
            features.enableSurfaceExtensions = true
        }
        if enableHairShadowReceive {
            features.enableHairShadowReceive = true
        }
        if usesDebugFragment {
            features.debugVisualization = true
            return specializedMToonPipelineState(isSkinned: isSkinned, features: features)
        }

        let usingA2C = materialAlphaMode == .mask && config.effectiveAlphaToCoverageForMASK && usesMultisampling
        guard !usingA2C, mtoonUniforms.alphaMode <= 2 else { return nil }
        guard config.enableMToonFunctionConstants else { return nil }
        if !usesMultisampling && features.alphaMode == 0 && preserveSingleSampleQuadDerivatives {
            features.preserveTriangleQuadDerivatives = true
        }
        return specializedMToonPipelineState(isSkinned: isSkinned, features: features)
    }

    /// Returns the render-pipeline state that the draw loop should bind for a
    /// given material's alpha mode and skinning state.
    ///
    /// `OPAQUE` and `MASK` both use the opaque PSO (alpha-test in the shader),
    /// `BLEND` uses the blend PSO. When `RendererConfig.alphaToCoverageForMASK`
    /// is set AND MSAA is active, MASK opts into the hardware
    /// alpha-to-coverage pipeline instead — a quality extension that drifts
    /// from reference rendering.
    public func selectPipelineForDraw(
        alphaMode: VRMAlphaMode,
        isSkinned: Bool,
        debugWireframe: Bool
    ) -> MTLRenderPipelineState? {
        if debugWireframe {
            return wireframePipelineState
        }
        switch alphaMode {
        case .blend:
            return isSkinned ? skinnedBlendPipelineState : blendPipelineState
        case .mask where config.effectiveAlphaToCoverageForMASK && usesMultisampling:
            let a2c = isSkinned ? skinnedMaskAlphaToCoveragePipelineState : maskAlphaToCoveragePipelineState
            return a2c ?? (isSkinned ? skinnedOpaquePipelineState : opaquePipelineState)
        case .opaque, .mask:
            return isSkinned ? skinnedOpaquePipelineState : opaquePipelineState
        }
    }

    /// The face-rasterization cull mode for a draw, given its face category
    /// (nil for non-face materials), effective alpha mode, and effective
    /// `doubleSided` flag. This is the single source of truth the draw loop's
    /// per-category / per-alpha-mode state switches call, so a cull regression
    /// (e.g. hair vanishing when viewed from behind) is caught at the logic
    /// level rather than only visually.
    ///
    /// - Single-sided surfaces (face `skin`/`body`/`clothing`, the
    ///   lace/collar/ribbon/frill/ruffle `transparentZWrite` accessories, and
    ///   every non-face alpha mode, `blend` included) cull back faces, as
    ///   glTF 2.0 requires; marking them `doubleSided` disables culling.
    /// - Overlay/feature face categories (`eye`, `eyebrow`, `eyeline`,
    ///   `highlight`, `faceOverlay`) always render two-sided — back-face
    ///   culling would drop alpha strokes regardless of the authored
    ///   `doubleSided` flag.
    public func selectCullMode(
        faceCategory: String?,
        alphaMode: VRMAlphaMode,
        isDoubleSided: Bool
    ) -> MTLCullMode {
        let solidCull: MTLCullMode = isDoubleSided ? .none : .back
        switch faceCategory {
        case "eye", "eyebrow", "eyeline", "highlight", "faceOverlay":
            return .none
        default:
            return solidCull
        }
    }

    /// Returns the integer value the shader's `MToonMaterial.alphaMode`
    /// uniform must carry for this draw, given the material's authored
    /// alpha mode and skinning state.
    ///
    /// Spec-default mapping (`OPAQUE → 0`, `MASK → 1`, `BLEND → 2`)
    /// matches the shader's discard/blend branches. The fourth value
    /// (`3 = MASK_A2C`) is the VMK#264 fix: when MASK + MSAA + the
    /// `alphaToCoverageForMASK` opt-in have routed the draw to the
    /// alpha-to-coverage pipeline, the shader must SKIP its
    /// `discard_fragment()` so the fragment survives long enough for
    /// hardware A2C to read its alpha output and compute subsample
    /// coverage. The shader's discard fires only on `alphaMode == 1`,
    /// so remapping to `3` here keeps the fragment alive while still
    /// signalling "this is a MASK material" to downstream logic.
    public func alphaModeForUniform(
        alphaMode: VRMAlphaMode,
        isSkinned: Bool
    ) -> UInt32 {
        switch alphaMode {
        case .opaque:
            return 0
        case .blend:
            return 2
        case .mask:
            let usingA2CPipeline =
                config.effectiveAlphaToCoverageForMASK && usesMultisampling &&
                (isSkinned
                    ? skinnedMaskAlphaToCoveragePipelineState != nil
                    : maskAlphaToCoveragePipelineState != nil)
            return usingA2CPipeline ? 3 : 1
        }
    }

    // MARK: - CLI Rendering Support

    /// Sets the integer debug-mode selector consumed by the MToon fragment shader.
    ///
    /// `0` is normal rendering; values 1-16 select diagnostic visualisations
    /// (UVs, normals, shading terms). Used by the VRMRender CLI tool's
    /// `--debug` flag; rarely needed by application code.
    public func setDebugMode(_ mode: Int) {
        currentDebugMode = mode
    }
    
    /// Current debug mode (0 = normal, 1-16 = various debug visualizations)
    private var currentDebugMode: Int = 0

}
