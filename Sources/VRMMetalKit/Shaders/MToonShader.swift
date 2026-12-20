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
import simd

// NOTE: MToon shaders are pre-compiled into VRMMetalKitShaders.metallib
// See Sources/VRMMetalKit/Shaders/MToonShader.metal for the actual shader source
// The structs below must match the Metal shader struct layouts exactly

// MARK: - MToonMaterialUniforms

/// CPU-side uniform payload uploaded to the MToon shader.
///
/// Field layout, ordering, and padding must match the `MToonMaterialUniforms`
/// struct in the Metal shader source. Floating-point colours are stored as
/// explicit packed R/G/B fields (rather than `SIMD3`) to mirror Metal's
/// `float3` storage layout exactly — the `*Factor` computed properties on this
/// type provide a `SIMD3<Float>` view for convenience.
///
/// ## Responsibility split
///
/// This Swift type is responsible for **uniform packing** — it gathers VRM 1.0
/// MToon material parameters into a 16-byte-aligned blob, exposes
/// ``MToonMaterialUniforms/init(from:time:)`` to derive that blob from a
/// ``VRMMToonMaterial``, and provides ``MToonMaterialUniforms/validate()``
/// for range checks before binding.
///
/// The **actual MToon shading** is implemented in
/// `Sources/VRMMetalKit/Shaders/MToonShader.metal`. That `.metal` source is
/// excluded from SPM build (see `Package.swift` exclusions) and is pre-compiled
/// into `Resources/VRMMetalKitShaders.metallib` via `make shaders`; the
/// runtime pipeline is built by ``VRMPipelineCache`` against the metallib.
public struct MToonMaterialUniforms: Sendable {
    // Block 0: 16 bytes - Base material properties

    /// Base colour (sRGB) and alpha factor.
    public var baseColorFactor: SIMD4<Float> = [1, 1, 1, 1]

    // Block 1: 16 bytes - Shade and basic factors (packed float3 + float)

    /// Shade colour, red channel. Use ``MToonMaterialUniforms/shadeColorFactor`` for a `SIMD3` view.
    public var shadeColorR: Float = 0.0
    /// Shade colour, green channel.
    public var shadeColorG: Float = 0.0
    /// Shade colour, blue channel.
    public var shadeColorB: Float = 0.0
    /// MToon "toony" factor (0…1). Higher values produce harder shade transitions.
    public var shadingToonyFactor: Float = 0.9

    // Block 2: 16 bytes - Material factors (float + packed float3)

    /// MToon shading shift (-1…1). Offsets the lit/shade transition along
    /// the raw-NdotL axis; VRM 0.x inputs are converted to this space on load.
    public var shadingShiftFactor: Float = 0.0
    /// Emissive colour, red channel. Use ``MToonMaterialUniforms/emissiveFactor`` for a `SIMD3` view.
    public var emissiveR: Float = 0.0
    /// Emissive colour, green channel.
    public var emissiveG: Float = 0.0
    /// Emissive colour, blue channel.
    public var emissiveB: Float = 0.0

    // Block 3: 16 bytes - PBR factors

    /// glTF metallic factor (0…1) for the opt-in stylized finish.
    ///
    /// The renderer uploads the material's authored value only when
    /// ``RendererConfig/enableMaterialFinish`` is on, and `0` otherwise. With a
    /// non-zero value the finish adds a broad sheen below ~0.7 and a tight,
    /// base-colour-tinted band from ~0.7 up. See ``MToonSpecularMode``.
    public var metallicFactor: Float = 0.0
    /// glTF roughness factor (0…1) for the opt-in stylized finish. Lower values
    /// narrow the highlight, higher values widen it. It has no effect while
    /// ``metallicFactor`` is `0`.
    public var roughnessFactor: Float = 1.0
    /// GI equalization factor (0…1) controlling how strongly indirect light is normalized.
    public var giEqualizationFactor: Float = 0.9
    /// Multiplier applied to sampled shading-shift texture values.
    public var shadingShiftTextureScale: Float = 1.0

    // Block 4: 16 bytes - MatCap properties (packed float3 + int)

    /// MatCap colour, red channel. Use ``MToonMaterialUniforms/matcapFactor`` for a `SIMD3` view.
    public var matcapR: Float = 1.0
    /// MatCap colour, green channel.
    public var matcapG: Float = 1.0
    /// MatCap colour, blue channel.
    public var matcapB: Float = 1.0
    /// Non-zero if a MatCap texture is bound for this material.
    public var hasMatcapTexture: Int32 = 0

    // Block 5: 16 bytes - Rim lighting part 1 (packed float3 + float)

    /// Parametric rim colour, red channel.
    public var rimColorR: Float = 0.0
    /// Parametric rim colour, green channel.
    public var rimColorG: Float = 0.0
    /// Parametric rim colour, blue channel.
    public var rimColorB: Float = 0.0
    /// Fresnel power for the parametric rim term; higher values narrow the rim edge.
    public var parametricRimFresnelPowerFactor: Float = 5.0

    // Block 6: 16 bytes - Rim lighting part 2

    /// Parametric rim lift (typically 0…1). Lifts the rim term off zero.
    public var parametricRimLiftFactor: Float = 0.0
    /// Mix between unlit rim and scene-radiance-modulated rim (0…1).
    /// Validation rejects out-of-range CPU values; the shader also clamps this
    /// defensively for fuzzed or unchecked uniform buffers.
    public var rimLightingMixFactor: Float = 1.0
    /// Non-zero if a rim-multiply texture is bound for this material.
    public var hasRimMultiplyTexture: Int32 = 0
    /// >0.5 when this draw instances the inverted hull (`instance_id == 1`).
    public var mergedOutline: Float = 0.0

    // Block 7: 16 bytes - Outline properties part 1 (float + packed float3)

    /// Inverted-hull outline width factor (world or screen units depending on `outlineMode`).
    public var outlineWidthFactor: Float = 0.0
    /// Outline colour, red channel.
    public var outlineColorR: Float = 0.0
    /// Outline colour, green channel.
    public var outlineColorG: Float = 0.0
    /// Outline colour, blue channel.
    public var outlineColorB: Float = 0.0

    // Block 8: 16 bytes - Outline properties part 2

    /// Mix between unlit outline and lit-coloured outline (0…1).
    public var outlineLightingMixFactor: Float = 1.0
    /// Outline mode: 0 = none, 1 = world coordinates, 2 = screen coordinates.
    public var outlineMode: Float = 0.0
    /// Non-zero if an outline-width-multiply texture is bound for this material.
    public var hasOutlineWidthMultiplyTexture: Int32 = 0
    /// Non-zero when shadeMultiplyTexture is the same image as baseColorTexture.
    /// The shader reuses the already-sampled baseColor instead of fetching tex[1].
    public var shadeUsesBaseColor: Int32 = 0

    // Block 9: 16 bytes - UV Animation

    /// UV scroll speed along X in UV-units per second.
    public var uvAnimationScrollXSpeedFactor: Float = 0.0
    /// UV scroll speed along Y in UV-units per second.
    public var uvAnimationScrollYSpeedFactor: Float = 0.0
    /// UV rotation speed in radians per second.
    public var uvAnimationRotationSpeedFactor: Float = 0.0
    /// Animation time in seconds; the renderer ticks this each frame.
    public var time: Float = 0.0

    // Block 10: 16 bytes - Texture flags

    /// Non-zero if a UV-animation mask texture is bound.
    public var hasUvAnimationMaskTexture: Int32 = 0
    /// Non-zero if a base-colour texture is bound.
    public var hasBaseColorTexture: Int32 = 0
    /// Non-zero if a shade-multiply texture is bound.
    public var hasShadeMultiplyTexture: Int32 = 0
    /// Non-zero if a shading-shift texture is bound.
    public var hasShadingShiftTexture: Int32 = 0

    // Block 11: 16 bytes - More texture flags

    /// Non-zero if a normal map is bound.
    public var hasNormalTexture: Int32 = 0
    /// Non-zero if an emissive texture is bound.
    public var hasEmissiveTexture: Int32 = 0
    /// Alpha mode: 0 = OPAQUE, 1 = MASK, 2 = BLEND.
    public var alphaMode: UInt32 = 0
    /// Alpha cutoff value used when `alphaMode` is MASK.
    public var alphaCutoff: Float = 0.5

    // Block 12: 16 bytes - Version flag and UV offset

    /// VRM spec version (0 = VRM 0.x, 1 = VRM 1.0) retained for shader paths
    /// that genuinely differ. MToon ramp parameters are already converted to
    /// VRM 1.0's raw-NdotL space before they reach this uniform.
    public var vrmVersion: UInt32 = 1
    /// UV offset for texture remapping (e.g., face overlays), X component.
    public var uvOffsetX: Float = 0.0
    /// UV offset for texture remapping, Y component.
    public var uvOffsetY: Float = 0.0
    /// UV scale for texture remapping.
    public var uvScale: Float = 1.0

    // Block 13: 16 bytes - KHR_texture_transform of baseColorTexture (offset, rotation, scale)

    /// `KHR_texture_transform` offset, X component.
    public var textureTransformOffsetX: Float = 0.0
    /// `KHR_texture_transform` offset, Y component.
    public var textureTransformOffsetY: Float = 0.0
    /// `KHR_texture_transform` rotation in radians.
    public var textureTransformRotation: Float = 0.0 {
        didSet {
            baseColorCos = cos(textureTransformRotation)
            baseColorSin = sin(textureTransformRotation)
            baseColorTrigValid = 1.0
        }
    }
    /// `KHR_texture_transform` scale, X component.
    public var textureTransformScaleX: Float = 1.0

    // Block 14: 16 bytes - KHR_texture_transform scale Y + padding

    /// `KHR_texture_transform` scale, Y component.
    public var textureTransformScaleY: Float = 1.0
    /// glTF-core `normalTextureInfo.scale` — multiplies the X and Y
    /// components of the unpacked tangent-space normal before
    /// renormalisation, per the glTF 2.0 spec formula
    /// `normalize((sample * 2.0 - 1.0) * vec3(scale, scale, 1.0))`.
    /// Defaults to 1.0 (no amplification). VMK#290.
    public var normalScale: Float = 1.0
    /// glTF-core `occlusionTextureInfo.strength` — scales the
    /// occlusion contribution per the spec formula `1 + strength *
    /// (sample - 1)`. Defaults to 1.0 (full occlusion). VMK#293.
    public var occlusionStrength: Float = 1.0
    /// Non-zero if an occlusion texture is bound for this material.
    public var hasOcclusionTexture: Int32 = 0

    // Block 15: 16 bytes - Opt-in surface extensions

    /// Additive strength of the hair band (`0...2`). `0` (the default) means
    /// the material does not receive the band. The renderer sets it from
    /// ``RendererConfig/hairHighlight`` for materials whose names match.
    public var hairHighlightStrength: Float = 0.0
    /// Hair band sharpness (`1...64`). Higher values narrow the band.
    public var hairHighlightSharpness: Float = 8.0
    /// Crease AO strength (`0...2`). `0` disables the term; the renderer sets
    /// it from ``RendererConfig/enableSSAO`` and ``RendererConfig/ssaoStrength``.
    public var ssaoStrength: Float = 0.0
    /// Non-zero when a per-pixel metallic/roughness finish map is bound at fragment `texture(9)`.
    public var hasFinishMapTexture: Int32 = 0

    // Block 16: 16 bytes - Outline minimum-width guard band

    /// Minimum outline width in device pixels. `0` (the default) draws the
    /// authored width only; the renderer sets it from
    /// ``VRMRenderer/outlineMinimumPixels``.
    public var outlineMinPixels: Float = 0.0
    var baseColorCos: Float = 1.0
    var baseColorSin: Float = 0.0
    var baseColorTrigValid: Float = 1.0

    // Blocks 17-34: KHR_texture_transform of every texture except baseColor,
    // as affine rows: uv' = (dot(row0.xyz, (u, v, 1)), dot(row1.xyz, (u, v, 1))).
    // Compute them with ``textureTransformRows(_:)``.

    /// First affine row of the `KHR_texture_transform` on `shadeMultiplyTexture`.
    public var shadeMultiplyUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `shadeMultiplyTexture`.
    public var shadeMultiplyUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `shadingShiftTexture`.
    public var shadingShiftUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `shadingShiftTexture`.
    public var shadingShiftUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `normalTexture`.
    public var normalUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `normalTexture`.
    public var normalUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `emissiveTexture`.
    public var emissiveUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `emissiveTexture`.
    public var emissiveUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `occlusionTexture`.
    public var occlusionUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `occlusionTexture`.
    public var occlusionUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `rimMultiplyTexture`.
    public var rimMultiplyUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `rimMultiplyTexture`.
    public var rimMultiplyUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `matcapTexture`.
    public var matcapUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `matcapTexture`.
    public var matcapUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `uvAnimationMaskTexture`.
    public var uvAnimationMaskUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `uvAnimationMaskTexture`.
    public var uvAnimationMaskUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// First affine row of the `KHR_texture_transform` on `outlineWidthMultiplyTexture`.
    public var outlineWidthMultiplyUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `outlineWidthMultiplyTexture`.
    public var outlineWidthMultiplyUvRow1: SIMD4<Float> = [0, 1, 0, 0]
    /// First affine row of the `KHR_texture_transform` on `metallicRoughnessTexture` (finish map).
    public var finishMapUvRow0: SIMD4<Float> = [1, 0, 0, 0]
    /// Second affine row of the `KHR_texture_transform` on `metallicRoughnessTexture` (finish map).
    public var finishMapUvRow1: SIMD4<Float> = [0, 1, 0, 0]

    /// Creates a default-initialized uniform payload.
    public init() {}

    /// The two affine rows the shader applies for a `KHR_texture_transform`,
    /// `uv' = R(rotation) * (scale * uv) + offset`; `nil` is identity.
    public static func textureTransformRows(
        _ transform: GLTFKHRTextureTransform?
    ) -> (row0: SIMD4<Float>, row1: SIMD4<Float>) {
        guard let transform else {
            return ([1, 0, 0, 0], [0, 1, 0, 0])
        }
        if transform.rotation == 0 {
            return ([transform.scale.x, 0, transform.offset.x, 0],
                    [0, transform.scale.y, transform.offset.y, 0])
        }
        let c = cos(transform.rotation)
        let s = sin(transform.rotation)
        return ([c * transform.scale.x, s * transform.scale.y, transform.offset.x, 0],
                [-s * transform.scale.x, c * transform.scale.y, transform.offset.y, 0])
    }

    // Computed properties for convenient SIMD3 access

    /// Shade colour as a `SIMD3<Float>` view over the packed R/G/B fields.
    public var shadeColorFactor: SIMD3<Float> {
        get { SIMD3<Float>(shadeColorR, shadeColorG, shadeColorB) }
        set { shadeColorR = newValue.x; shadeColorG = newValue.y; shadeColorB = newValue.z }
    }

    /// Emissive colour as a `SIMD3<Float>` view over the packed R/G/B fields.
    public var emissiveFactor: SIMD3<Float> {
        get { SIMD3<Float>(emissiveR, emissiveG, emissiveB) }
        set { emissiveR = newValue.x; emissiveG = newValue.y; emissiveB = newValue.z }
    }

    /// MatCap colour as a `SIMD3<Float>` view over the packed R/G/B fields.
    public var matcapFactor: SIMD3<Float> {
        get { SIMD3<Float>(matcapR, matcapG, matcapB) }
        set { matcapR = newValue.x; matcapG = newValue.y; matcapB = newValue.z }
    }

    /// Parametric rim colour as a `SIMD3<Float>` view over the packed R/G/B fields.
    public var parametricRimColorFactor: SIMD3<Float> {
        get { SIMD3<Float>(rimColorR, rimColorG, rimColorB) }
        set { rimColorR = newValue.x; rimColorG = newValue.y; rimColorB = newValue.z }
    }

    /// Outline colour as a `SIMD3<Float>` view over the packed R/G/B fields.
    public var outlineColorFactor: SIMD3<Float> {
        get { SIMD3<Float>(outlineColorR, outlineColorG, outlineColorB) }
        set { outlineColorR = newValue.x; outlineColorG = newValue.y; outlineColorB = newValue.z }
    }

    /// Whether any opt-in surface extension (finish, per-pixel finish map, hair band, crease AO) is
    /// active in this payload.
    public var usesSurfaceExtensions: Bool {
        metallicFactor > MToonSpecularMode.metallicEpsilon
            || hasFinishMapTexture != 0
            || hairHighlightStrength > 0
            || ssaoStrength > 0
    }

    /// The finish the shader will use for this material's metallic/roughness pair.
    public var specularMode: MToonSpecularMode {
        MToonSpecularMode(
            metallicFactor: metallicFactor,
            roughnessFactor: roughnessFactor)
    }

    /// Builds a uniform payload from a ``VRMMToonMaterial`` plus the current animation time.
    public init(from mtoon: VRMMToonMaterial, time: Float = 0.0) {
        self.shadeColorFactor = mtoon.shadeColorFactor
        self.shadingToonyFactor = mtoon.shadingToonyFactor
        self.shadingShiftFactor = mtoon.shadingShiftFactor
        self.giEqualizationFactor = mtoon.giEqualizationFactor
        self.shadingShiftTextureScale = mtoon.shadingShiftTexture?.scale ?? 1.0

        self.matcapFactor = mtoon.matcapFactor
        self.hasMatcapTexture = mtoon.matcapTexture != nil ? 1 : 0

        self.parametricRimColorFactor = mtoon.parametricRimColorFactor
        self.parametricRimFresnelPowerFactor = mtoon.parametricRimFresnelPowerFactor
        self.parametricRimLiftFactor = mtoon.parametricRimLiftFactor
        self.rimLightingMixFactor = mtoon.rimLightingMixFactor
        self.hasRimMultiplyTexture = mtoon.rimMultiplyTexture != nil ? 1 : 0

        self.outlineWidthFactor = mtoon.outlineWidthFactor
        self.outlineColorFactor = mtoon.outlineColorFactor
        self.outlineLightingMixFactor = mtoon.outlineLightingMixFactor
        switch mtoon.outlineWidthMode {
        case .none:
            self.outlineMode = 0.0
        case .worldCoordinates:
            self.outlineMode = 1.0
        case .screenCoordinates:
            self.outlineMode = 2.0
        }
        self.hasOutlineWidthMultiplyTexture = mtoon.outlineWidthMultiplyTexture != nil ? 1 : 0

        self.uvAnimationScrollXSpeedFactor = mtoon.uvAnimationScrollXSpeedFactor
        self.uvAnimationScrollYSpeedFactor = mtoon.uvAnimationScrollYSpeedFactor
        self.uvAnimationRotationSpeedFactor = mtoon.uvAnimationRotationSpeedFactor
        self.time = time
        self.hasUvAnimationMaskTexture = mtoon.uvAnimationMaskTexture != nil ? 1 : 0

        self.hasShadeMultiplyTexture = mtoon.shadeMultiplyTexture != nil ? 1 : 0
        self.hasShadingShiftTexture = mtoon.shadingShiftTexture != nil ? 1 : 0

        if let transform = mtoon.textureTransform {
            self.textureTransformOffsetX = transform.offset.x
            self.textureTransformOffsetY = transform.offset.y
            self.textureTransformRotation = transform.rotation
            self.textureTransformScaleX = transform.scale.x
            self.textureTransformScaleY = transform.scale.y
            self.baseColorCos = cos(transform.rotation)
            self.baseColorSin = sin(transform.rotation)
            self.baseColorTrigValid = 1.0
        }
        (shadeMultiplyUvRow0, shadeMultiplyUvRow1) = Self.textureTransformRows(mtoon.shadeMultiplyTextureTransform)
        (shadingShiftUvRow0, shadingShiftUvRow1) = Self.textureTransformRows(mtoon.shadingShiftTextureTransform)
        (matcapUvRow0, matcapUvRow1) = Self.textureTransformRows(mtoon.matcapTextureTransform)
        (rimMultiplyUvRow0, rimMultiplyUvRow1) = Self.textureTransformRows(mtoon.rimMultiplyTextureTransform)
        (outlineWidthMultiplyUvRow0, outlineWidthMultiplyUvRow1) =
            Self.textureTransformRows(mtoon.outlineWidthMultiplyTextureTransform)
        (uvAnimationMaskUvRow0, uvAnimationMaskUvRow1) = Self.textureTransformRows(mtoon.uvAnimationMaskTextureTransform)
    }

    /// Validates packed uniform values against MToon parameter ranges.
    ///
    /// Throws ``VRMMaterialValidationError`` when any of the following holds:
    /// `outlineMode` is not 0/1/2, `matcapFactor` falls outside `[0, 4]`,
    /// `parametricRimFresnelPowerFactor` is negative, `rimLightingMixFactor` /
    /// `outlineLightingMixFactor` / `giEqualizationFactor` / `shadingToonyFactor`
    /// fall outside `[0, 1]`, or `shadingShiftFactor` falls outside `[-1, 1]`.
    /// In debug builds, additional non-fatal warnings are logged for unusually
    /// large rim-lift, UV-rotation, or outline-width values.
    public func validate() throws {
        // Validate outline mode
        guard outlineMode == 0 || outlineMode == 1 || outlineMode == 2 else {
            throw VRMMaterialValidationError.invalidOutlineMode(Int(outlineMode))
        }

        // Validate matcap factor
        guard all(matcapFactor .>= 0) && all(matcapFactor .<= 4) else {
            throw VRMMaterialValidationError.matcapFactorOutOfRange(SIMD4<Float>(matcapFactor, 1.0))
        }

        // Validate rim fresnel power
        guard parametricRimFresnelPowerFactor >= 0 else {
            throw VRMMaterialValidationError.rimFresnelPowerNegative(parametricRimFresnelPowerFactor)
        }

        // Validate rim lighting mix
        guard rimLightingMixFactor >= 0 && rimLightingMixFactor <= 1 else {
            throw VRMMaterialValidationError.rimLightingMixOutOfRange(rimLightingMixFactor)
        }

        // Validate outline lighting mix
        guard outlineLightingMixFactor >= 0 && outlineLightingMixFactor <= 1 else {
            throw VRMMaterialValidationError.outlineLightingMixOutOfRange(outlineLightingMixFactor)
        }

        // Validate GI intensity
        guard giEqualizationFactor >= 0 && giEqualizationFactor <= 1 else {
            throw VRMMaterialValidationError.giEqualizationOutOfRange(giEqualizationFactor)
        }

        // Validate shading toony factor
        guard shadingToonyFactor >= 0 && shadingToonyFactor <= 1 else {
            throw VRMMaterialValidationError.shadingToonyOutOfRange(shadingToonyFactor)
        }

        // Validate shading shift factor
        guard shadingShiftFactor >= -1 && shadingShiftFactor <= 1 else {
            throw VRMMaterialValidationError.shadingShiftOutOfRange(shadingShiftFactor)
        }

        #if DEBUG
        // Additional debug checks
        let epsilon: Float = 0.001
        if parametricRimLiftFactor < -epsilon || parametricRimLiftFactor > 1 + epsilon {
            vrmLog("Warning: Rim lift factor unusual value: \(parametricRimLiftFactor)")
        }
        if uvAnimationRotationSpeedFactor > 10 {
            vrmLog("Warning: Very high UV rotation speed: \(uvAnimationRotationSpeedFactor) rad/s")
        }
        if outlineWidthFactor > 0.1 {
            vrmLog("Warning: Very large outline width: \(outlineWidthFactor)")
        }
        #endif
    }

    /// Multi-line human-readable summary of the uniform payload for debugging.
    public var debugDescription: String {
        return """
        MToon Material Debug:
        - Metallic: \(metallicFactor), Roughness: \(roughnessFactor), Specular: \(specularMode.rawValue)
        - Outline Mode: \(outlineMode) (0=none, 1=world, 2=screen), Width: \(outlineWidthFactor), MinPixels: \(outlineMinPixels)
        - MatCap Factor: \(matcapFactor)
        - Rim Color: \(parametricRimColorFactor), Power: \(parametricRimFresnelPowerFactor), Lift: \(parametricRimLiftFactor)
        - Hair Highlight Strength: \(hairHighlightStrength), Sharpness: \(hairHighlightSharpness)
        - Crease AO Strength: \(ssaoStrength)
        - Outline Color: \(outlineColorFactor)
        - UV Animation: scroll(\(uvAnimationScrollXSpeedFactor), \(uvAnimationScrollYSpeedFactor)), rot(\(uvAnimationRotationSpeedFactor))
        - Textures: base(\(hasBaseColorTexture)), matcap(\(hasMatcapTexture)), rim(\(hasRimMultiplyTexture))
        """
    }
}

/// The stylized finish selected by a material's glTF metallic/roughness pair
/// when ``RendererConfig/enableMaterialFinish`` is on.
///
/// The MToon shader does not run a PBR BRDF. It blends two toon lobes by
/// metallic factor: a broad sheen weight and a metal weight that ramps over
/// `0.6...0.8`. The mode names the dominant lobe:
///
/// - ``off``: `metallicFactor` is at or below ``metallicEpsilon``. The finish
///   is skipped.
/// - ``sheen``: below ``metalThreshold``, where the sheen lobe dominates —
///   leather, scuffed metal, painted props. It reflects at most 10% of the
///   incident light, like a dielectric, in the base colour's hue.
/// - ``metal``: at or above ``metalThreshold``, where the tight,
///   base-colour-tinted band dominates.
///
/// `roughnessFactor` sets the lobe width for both modes and does not change
/// the mode.
public enum MToonSpecularMode: String, Codable, Sendable, CaseIterable {
    /// No stylized finish.
    case off
    /// Broad, soft sheen for low-metallic leather/patina materials.
    case sheen
    /// Tight, view-dependent metal highlight.
    case metal

    /// Metallic factors at or below this value skip the finish
    /// (`mtoonFinishActive` in MToonShader.metal).
    public static let metallicEpsilon: Float = 0.0001
    /// Midpoint of the shader's `smoothstep(0.6, 0.8, metallic)` metal weight
    /// (`mtoonFinishMetalMask` in MToonShader.metal).
    public static let metalThreshold: Float = 0.7

    /// Classifies a glTF metallic/roughness pair with the shader's thresholds.
    public init(metallicFactor: Float, roughnessFactor: Float) {
        if metallicFactor <= Self.metallicEpsilon {
            self = .off
        } else if metallicFactor >= Self.metalThreshold {
            self = .metal
        } else {
            self = .sheen
        }
    }
}

/// MToon outline width interpretation mode.
///
/// Mirrors the VRM 1.0 MToon spec values that select how
/// ``MToonMaterialUniforms/outlineWidthFactor`` is interpreted by the
/// inverted-hull pass.
public enum MToonOutlineWidthMode: String {
    /// No outline is rendered.
    case none = "none"
    /// Outline width is measured in world units.
    case worldCoordinates = "worldCoordinates"
    /// Outline width is measured in screen units.
    case screenCoordinates = "screenCoordinates"
}

// MARK: - Function Constant Specialization

/// How many of the 3-point lights the specialized MToon fragment compiles.
public enum MToonLightSpecialization: Sendable {
    public static let maxLights: UInt8 = 3

    /// Highest occupied slot in 0...2, or 1 when every light is off.
    public static func count(keyIntensity: Float, fillIntensity: Float, rimIntensity: Float) -> UInt8 {
        if rimIntensity > 0 { return 3 }
        if fillIntensity > 0 { return 2 }
        return 1
    }
}

/// Feature flags used to specialize the MToon fragment shader at pipeline
/// creation time via Metal function constants.
///
/// Each unique combination produces a distinct compiled pipeline where unused
/// texture samples and alpha-mode branches are dead-stripped. The
/// ``useMaterialFlags`` sentinel selects the dynamic fallback path that reads
/// feature flags from the uniform buffer at runtime, matching the historical
/// behavior.
public struct MToonFunctionConstantKey: Hashable, Sendable {
    /// When `true`, the shader reads feature flags from the uniform buffer
    /// instead of the function constants. This is the dynamic fallback path.
    public var useMaterialFlags: Bool

    public var hasBaseColorTexture: Bool
    public var hasShadeMultiplyTexture: Bool
    public var hasShadingShiftTexture: Bool
    public var hasNormalTexture: Bool
    public var hasMatcapTexture: Bool
    public var hasRimMultiplyTexture: Bool
    public var hasEmissiveTexture: Bool
    public var hasOcclusionTexture: Bool
    public var hasUvAnimationMaskTexture: Bool

    /// True when the material has a non-zero parametric rim color. When false,
    /// the parametric rim Fresnel math is dead-stripped from the specialized
    /// fragment shader. Pixel-identical for zero-rim materials.
    public var hasParametricRim: Bool

    /// 0=OPAQUE, 1=MASK, 2=BLEND, 3=MASK_A2C.
    public var alphaMode: UInt8

    /// Compiled 3-point light count, 1...3. Fallback path ignores this and
    /// always evaluates three slots.
    public var lightCount: UInt8

    /// Selects `mtoon_fragment_debug` instead of the production fragment.
    public var debugVisualization: Bool

    /// When `false` (the default), the materialization spawn-effect block
    /// (VMK#materialize) is dead-stripped from the specialized fragment —
    /// zero register/instruction cost for pipelines that never spawn-animate.
    /// Renderers with `RendererConfig.enableMaterialization` compile it in.
    public var enableMaterialization: Bool

    /// When `false` (the default), the opt-in surface extensions (stylized
    /// metallic/roughness finish, hair band, crease AO) are dead-stripped from
    /// the fragment. A per-material key turns it on only for materials whose
    /// uniforms use an extension; the fallback key turns it on when the
    /// renderer enables any of them.
    public var enableSurfaceExtensions: Bool

    /// When `true`, samples the per-pixel glTF `G=roughness / B=metallic` finish map
    /// at fragment `texture(9)`. Dead-stripped when `false`.
    public var hasFinishMapTexture: Bool

    /// When `true`, disables Apple TBDR cross-triangle 2×2 quad merging on
    /// single-sample opaque pipelines so texture derivatives stay deterministic
    /// on virtualized/simulator GPUs. Dead-stripped when `false`.
    public var preserveTriangleQuadDerivatives: Bool

    /// Enables dual-lobe Marschner/Kajiya-Kay hair shading and live dye gradient (`buffer(10)`).
    public var enableAdvancedHair: Bool

    /// Enables head-local soft PCF hair-on-face and hair self-shadowing (`texture(10)`).
    public var enableHairShadowReceive: Bool

    public init(
        useMaterialFlags: Bool = false,
        hasBaseColorTexture: Bool = false,
        hasShadeMultiplyTexture: Bool = false,
        hasShadingShiftTexture: Bool = false,
        hasNormalTexture: Bool = false,
        hasMatcapTexture: Bool = false,
        hasRimMultiplyTexture: Bool = false,
        hasEmissiveTexture: Bool = false,
        hasOcclusionTexture: Bool = false,
        hasUvAnimationMaskTexture: Bool = false,
        hasParametricRim: Bool = false,
        alphaMode: UInt8 = 0,
        lightCount: UInt8 = MToonLightSpecialization.maxLights,
        debugVisualization: Bool = false,
        enableMaterialization: Bool = false,
        enableSurfaceExtensions: Bool = false,
        hasFinishMapTexture: Bool = false,
        preserveTriangleQuadDerivatives: Bool = false,
        enableAdvancedHair: Bool = false,
        enableHairShadowReceive: Bool = false
    ) {
        self.useMaterialFlags = useMaterialFlags
        self.hasBaseColorTexture = hasBaseColorTexture
        self.hasShadeMultiplyTexture = hasShadeMultiplyTexture
        self.hasShadingShiftTexture = hasShadingShiftTexture
        self.hasNormalTexture = hasNormalTexture
        self.hasMatcapTexture = hasMatcapTexture
        self.hasRimMultiplyTexture = hasRimMultiplyTexture
        self.hasEmissiveTexture = hasEmissiveTexture
        self.hasOcclusionTexture = hasOcclusionTexture
        self.hasUvAnimationMaskTexture = hasUvAnimationMaskTexture
        self.hasParametricRim = hasParametricRim
        self.alphaMode = alphaMode
        self.lightCount = lightCount
        self.debugVisualization = debugVisualization
        self.enableMaterialization = enableMaterialization
        self.enableSurfaceExtensions = enableSurfaceExtensions
        self.hasFinishMapTexture = hasFinishMapTexture
        self.preserveTriangleQuadDerivatives = preserveTriangleQuadDerivatives
        self.enableAdvancedHair = enableAdvancedHair
        self.enableHairShadowReceive = enableHairShadowReceive
    }

    /// The dynamic fallback key that preserves pre-specialization behavior.
    public static let fallback = MToonFunctionConstantKey(useMaterialFlags: true)

    /// A key derived from a material's actual feature flags and alpha mode.
    public init(material: MToonMaterialUniforms) {
        self.useMaterialFlags = false
        self.hasBaseColorTexture = material.hasBaseColorTexture != 0
        self.hasShadeMultiplyTexture = material.hasShadeMultiplyTexture != 0
        self.hasShadingShiftTexture = material.hasShadingShiftTexture != 0
        self.hasNormalTexture = material.hasNormalTexture != 0
        self.hasMatcapTexture = material.hasMatcapTexture != 0
        self.hasRimMultiplyTexture = material.hasRimMultiplyTexture != 0
        self.hasEmissiveTexture = material.hasEmissiveTexture != 0
        self.hasOcclusionTexture = material.hasOcclusionTexture != 0
        self.hasUvAnimationMaskTexture = material.hasUvAnimationMaskTexture != 0
        let rim = material.parametricRimColorFactor
        // Keep in sync with `hasParametricRim` in MToonShared.h (`> 0.0`).
        self.hasParametricRim = rim.x > 0.0 || rim.y > 0.0 || rim.z > 0.0
        self.alphaMode = UInt8(material.alphaMode)
        self.lightCount = MToonLightSpecialization.maxLights
        self.debugVisualization = false
        self.enableMaterialization = false
        self.hasFinishMapTexture = material.hasFinishMapTexture != 0
        self.enableSurfaceExtensions = material.usesSurfaceExtensions
        self.preserveTriangleQuadDerivatives = false
        self.enableAdvancedHair = false
        self.enableHairShadowReceive = false
    }

    /// Builds the Metal function-constant payload for this key.
    public func makeFunctionConstantValues() -> MTLFunctionConstantValues {
        let values = MTLFunctionConstantValues()

        var useMaterialFlags = self.useMaterialFlags
        values.setConstantValue(&useMaterialFlags, type: .bool, index: 0)

        var hasBaseColorTexture = self.hasBaseColorTexture
        values.setConstantValue(&hasBaseColorTexture, type: .bool, index: 1)

        var hasShadeMultiplyTexture = self.hasShadeMultiplyTexture
        values.setConstantValue(&hasShadeMultiplyTexture, type: .bool, index: 2)

        var hasShadingShiftTexture = self.hasShadingShiftTexture
        values.setConstantValue(&hasShadingShiftTexture, type: .bool, index: 3)

        var hasNormalTexture = self.hasNormalTexture
        values.setConstantValue(&hasNormalTexture, type: .bool, index: 4)

        var hasMatcapTexture = self.hasMatcapTexture
        values.setConstantValue(&hasMatcapTexture, type: .bool, index: 5)

        var hasRimMultiplyTexture = self.hasRimMultiplyTexture
        values.setConstantValue(&hasRimMultiplyTexture, type: .bool, index: 6)

        var hasEmissiveTexture = self.hasEmissiveTexture
        values.setConstantValue(&hasEmissiveTexture, type: .bool, index: 7)

        var hasOcclusionTexture = self.hasOcclusionTexture
        values.setConstantValue(&hasOcclusionTexture, type: .bool, index: 8)

        var hasUvAnimationMaskTexture = self.hasUvAnimationMaskTexture
        values.setConstantValue(&hasUvAnimationMaskTexture, type: .bool, index: 9)

        var alphaMode = UInt32(self.alphaMode)
        values.setConstantValue(&alphaMode, type: .uint, index: 10)

        var hasOutlineWidthMultiplyTexture: Bool = false
        values.setConstantValue(&hasOutlineWidthMultiplyTexture, type: .bool, index: 11)

        var hasParametricRim = self.hasParametricRim
        values.setConstantValue(&hasParametricRim, type: .bool, index: 12)

        var lightCount = UInt32(max(1, min(self.lightCount, MToonLightSpecialization.maxLights)))
        values.setConstantValue(&lightCount, type: .uint, index: 13)

        var enableMaterialization = self.enableMaterialization
        values.setConstantValue(&enableMaterialization, type: .bool, index: 14)

        var enableSurfaceExtensions = self.enableSurfaceExtensions
        values.setConstantValue(&enableSurfaceExtensions, type: .bool, index: 15)

        var hasFinishMapTexture = self.hasFinishMapTexture
        values.setConstantValue(&hasFinishMapTexture, type: .bool, index: 16)

        var preserveTriangleQuadDerivatives = self.preserveTriangleQuadDerivatives
        values.setConstantValue(&preserveTriangleQuadDerivatives, type: .bool, index: 17)

        var enableAdvancedHair = self.enableAdvancedHair
        values.setConstantValue(&enableAdvancedHair, type: .bool, index: 18)

        var enableHairShadowReceive = self.enableHairShadowReceive
        values.setConstantValue(&enableHairShadowReceive, type: .bool, index: 19)

        return values
    }

    /// Builds the compact integer bitfield that forms the shared
    /// ``VRMPipelineCache`` string key's identity for a compiled pipeline
    /// variant. Every field of `self` must appear here: this key is what the
    /// shared cache uses for identity, so a field dropped here lets two
    /// distinct variants collide on one compiled pipeline.
    ///
    /// Bit layout: [skinned:1][umf:1][bc:1][sm:1][ss:1][nm:1][mc:1][rm:1][em:1][oc:1][uv:1][rim:1][alpha:4][lights:2][debug:1][mat:1][ext:1][fin:1][pqd:1][advHair:1][hairShadow:1]
    func sharedCacheKeyBits(isSkinned: Bool) -> UInt32 {
        var bits: UInt32 = isSkinned ? 1 : 0
        bits = (bits << 1) | (useMaterialFlags ? 1 : 0)
        bits = (bits << 1) | (hasBaseColorTexture ? 1 : 0)
        bits = (bits << 1) | (hasShadeMultiplyTexture ? 1 : 0)
        bits = (bits << 1) | (hasShadingShiftTexture ? 1 : 0)
        bits = (bits << 1) | (hasNormalTexture ? 1 : 0)
        bits = (bits << 1) | (hasMatcapTexture ? 1 : 0)
        bits = (bits << 1) | (hasRimMultiplyTexture ? 1 : 0)
        bits = (bits << 1) | (hasEmissiveTexture ? 1 : 0)
        bits = (bits << 1) | (hasOcclusionTexture ? 1 : 0)
        bits = (bits << 1) | (hasUvAnimationMaskTexture ? 1 : 0)
        bits = (bits << 1) | (hasParametricRim ? 1 : 0)
        bits = (bits << 4) | (UInt32(alphaMode) & 0xF)
        let clampedLightCount = UInt32(max(1, min(lightCount, MToonLightSpecialization.maxLights)))
        bits = (bits << 2) | (clampedLightCount & 0x3)
        bits = (bits << 1) | (debugVisualization ? 1 : 0)
        bits = (bits << 1) | (enableMaterialization ? 1 : 0)
        bits = (bits << 1) | (enableSurfaceExtensions ? 1 : 0)
        bits = (bits << 1) | (hasFinishMapTexture ? 1 : 0)
        bits = (bits << 1) | (preserveTriangleQuadDerivatives ? 1 : 0)
        bits = (bits << 1) | (enableAdvancedHair ? 1 : 0)
        bits = (bits << 1) | (enableHairShadowReceive ? 1 : 0)
        return bits
    }

    /// The shared ``VRMPipelineCache`` string key for a compiled pipeline
    /// variant of this feature set at the given render-target configuration.
    func sharedCacheKey(isSkinned: Bool, colorPixelFormat: MTLPixelFormat, sampleCount: Int) -> String {
        "mtfc_\(sharedCacheKeyBits(isSkinned: isSkinned))_\(colorPixelFormat.rawValue)_\(sampleCount)"
    }
}

/// Swift layout mirror of `HairExtensionUniforms` in `MToonShared.h` (176 bytes).
public struct HairExtensionUniforms: Sendable, Equatable {
    public var shadowViewProjection: float4x4 = matrix_identity_float4x4
    /// x = primaryStrength, y = primarySharpness, z = primaryShift, w = shadingTier (0/1/2)
    public var primaryParams: SIMD4<Float> = .zero
    /// x = secondaryStrength, y = secondarySharpness, z = secondaryShift, w = strandJitter
    public var secondaryParams: SIMD4<Float> = .zero
    /// x = backlitStrength, y = rootAOStrength, z = faceShadowStrength, w = selfShadowStrength
    public var lightingParams: SIMD4<Float> = .zero
    /// xyz = rootColor (linear), w = rootExtent
    public var rootColorAndExtent: SIMD4<Float> = SIMD4<Float>(0, 0, 0, 0.28)
    /// xyz = midColor (linear), w = tintStrength (0 = authored color)
    public var midColorAndStrength: SIMD4<Float> = .zero
    /// xyz = tipColor (linear), w = tipStart
    public var tipColorAndStart: SIMD4<Float> = SIMD4<Float>(0, 0, 0, 0.65)
    /// xyz = highlightTint, w = shadowTexelSize (0 = shadow inactive)
    public var highlightTintAndTexel: SIMD4<Float> = SIMD4<Float>(1, 1, 1, 0)

    public init() {}

    public init(
        profile: VRMHairQualityProfile,
        style: VRMHairStyle?,
        isHairMaterial: Bool,
        shadowViewProjection: float4x4,
        shadowTexelSize: Float
    ) {
        self.shadowViewProjection = shadowViewProjection
        let sheen = style.map { max(0, min($0.sheenMultiplier, 2.0)) } ?? 1.0
        if isHairMaterial && profile.shadingTier != .none {
            self.primaryParams = SIMD4<Float>(
                profile.primaryHighlightStrength * sheen,
                profile.primaryHighlightSharpness,
                profile.primaryTangentShift,
                Float(profile.shadingTier.rawValue)
            )
            self.secondaryParams = SIMD4<Float>(
                profile.secondaryHighlightStrength * sheen,
                profile.secondaryHighlightSharpness,
                profile.secondaryTangentShift,
                profile.strandJitterStrength
            )
            self.lightingParams = SIMD4<Float>(
                profile.backlitStrength,
                profile.rootAOStrength,
                profile.hairShadowStrength,
                profile.hairSelfShadowStrength
            )
        } else {
            self.primaryParams = .zero
            self.secondaryParams = .zero
            self.lightingParams = SIMD4<Float>(
                0,
                0,
                profile.hairShadowStrength,
                profile.hairSelfShadowStrength
            )
        }
        if isHairMaterial, let style, style.gradientEnabled {
            self.rootColorAndExtent = SIMD4<Float>(style.rootColor, style.rootExtent)
            self.midColorAndStrength = SIMD4<Float>(style.midColor, max(0, min(style.tintStrength, 1)))
            self.tipColorAndStart = SIMD4<Float>(style.tipColor, style.tipStart)
            self.highlightTintAndTexel = SIMD4<Float>(style.highlightTint, shadowTexelSize)
        } else {
            self.rootColorAndExtent = SIMD4<Float>(0, 0, 0, 0.28)
            self.midColorAndStrength = .zero
            self.tipColorAndStart = SIMD4<Float>(0, 0, 0, 0.65)
            let tint = (isHairMaterial ? style?.highlightTint : nil) ?? SIMD3<Float>(1, 1, 1)
            self.highlightTintAndTexel = SIMD4<Float>(tint, shadowTexelSize)
        }
    }
}

/// Swift layout mirror of `HairShadowPassUniforms` in `MToonShared.h` (144 bytes).
internal struct HairShadowPassUniforms: Sendable {
    var shadowViewProjection: float4x4 = matrix_identity_float4x4
    var modelMatrix: float4x4 = matrix_identity_float4x4
    var alphaCutoff: Float = 0.5
    var useDualQuaternionSkinning: UInt32 = 0
    var cameraMode: UInt32 = 0
    var hasBaseColorTexture: UInt32 = 0
}
