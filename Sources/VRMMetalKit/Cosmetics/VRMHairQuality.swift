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

import Foundation
import GLTFCore
import simd

/// High-level quality presets scaling hair shading, shadows, GPU strand geometry,
/// and SpringBone physics from desktop hero closeups down to background crowd NPCs.
public enum VRMHairQuality: String, CaseIterable, Codable, Hashable, Sendable {
    /// Strict VRM 1.0 conformance with all hair rendering extensions disabled.
    case off
    /// Minimal-cost background NPC / crowd preset: hair shader extensions dead-stripped,
    /// shadows off, SpringBone physics disabled.
    case low
    /// Mobile / iOS / mid-distance preset: fast single-lobe anisotropic highlight,
    /// alpha-to-coverage when multisampled, and 30 Hz decimated SpringBone physics.
    case balanced
    /// Desktop gameplay / cast preset: dual-lobe stylized Marschner shading, backlit
    /// rim translucency, head-local soft hair-on-face shadows, crease AO, and 60 Hz physics.
    case high
    /// Desktop hero / closeup preset: Metal mesh-shader GPU strand hair (with automatic
    /// fallback to full dual-lobe card shading), volumetric self-shadowing, and full physics.
    case ultra

    /// Default tuned ``VRMHairQualityProfile`` for this tier.
    public var profile: VRMHairQualityProfile {
        switch self {
        case .off: return .off
        case .low: return .low
        case .balanced: return .balanced
        case .high: return .high
        case .ultra: return .ultra
        }
    }

    /// Selects a default quality tier from character scene role and GPU class.
    public static func recommended(
        for role: CharacterPrioritySystem.CharacterRole,
        isMobileGPU: Bool = false
    ) -> VRMHairQuality {
        switch role {
        case .mainSpeaker:
            return isMobileGPU ? .balanced : .ultra
        case .listener:
            return isMobileGPU ? .balanced : .high
        case .background, .offscreen:
            return .low
        }
    }
}

/// Hair fragment shading model compiled into MToon pipelines via function constants.
public enum VRMHairShadingTier: Int, Codable, Hashable, Sendable {
    /// Plain MToon without hair extensions.
    case none = 0
    /// Fast stylized single-lobe Kajiya-Kay band.
    case singleLobe = 1
    /// Dual-lobe primary (`R`) + shifted colored scatter (`TRT`) + backlit (`TT`) + strand jitter + root AO.
    case dualLobeMarschner = 2
}

/// Detailed tuning parameters driving hair shading, shadows, GPU strand tessellation,
/// and SpringBone simulation cadence.
public struct VRMHairQualityProfile: Equatable, Hashable, Codable, Sendable {
    public var shadingTier: VRMHairShadingTier

    /// Primary silk / angel-ring specular intensity (`0...2`).
    public var primaryHighlightStrength: Float
    /// Primary highlight exponent (`1...128`).
    public var primaryHighlightSharpness: Float
    /// Tangent shift along the strand normal for the primary `R` lobe (`-0.5...0.5`).
    public var primaryTangentShift: Float

    /// Secondary colored internal-scatter (`TRT`) intensity (`0...2`).
    public var secondaryHighlightStrength: Float
    /// Secondary highlight exponent (`1...128`).
    public var secondaryHighlightSharpness: Float
    /// Tangent shift for the secondary `TRT` lobe (`-0.5...0.5`).
    public var secondaryTangentShift: Float

    /// High-frequency procedural tangent shift jitter across neighboring strands (`0...1`).
    public var strandJitterStrength: Float
    /// Backlit rim translucency (`TT`) strength for thin bangs and tips (`0...2`).
    public var backlitStrength: Float
    /// Root-to-tip ambient depth darkening near the scalp (`0...1`).
    public var rootAOStrength: Float
    /// Screen-space crease ambient occlusion on hair folds (`0...2`).
    public var creaseAOStrength: Float

    /// Enables the head-local orthographic PCF hair shadow map for face and neck shadows.
    public var enableHairShadow: Bool
    /// Maximum shadow darkening cast by hair onto face/skin (`0...1`).
    public var hairShadowStrength: Float
    /// Resolution of the square head-local hair shadow map (e.g. 256 or 512).
    public var hairShadowResolution: Int
    /// Soft transmittance self-shadowing intensity inside hair layers (`0...1`).
    public var hairSelfShadowStrength: Float

    /// Opts MASK hair materials into hardware alpha-to-coverage when `sampleCount > 1`
    /// (resolved at renderer initialization via ``RendererConfig``).
    public var enableAlphaToCoverage: Bool

    /// Enables Metal `object` + `mesh` shader GPU strand rendering when strand guide assets are attached.
    public var enableMeshShaderStrands: Bool
    /// Strand count multiplier relative to each guide's authored density (`0...2`).
    public var strandDensityScale: Float
    /// Maximum Catmull-Rom subdivisions emitted per GPU strand (`4...14`).
    public var maxStrandSegments: Int

    /// Whether SpringBone physics simulates for this tier.
    public var physicsEnabled: Bool
    /// Frame divisor for GPU SpringBone dispatches (`1` = 60 Hz, `2` = 30 Hz, `3` = 20 Hz).
    public var physicsUpdateDivisor: Int
    /// Optional cap on active hair SpringBone chains (`nil` = unlimited).
    public var maxActiveHairSpringChains: Int?

    /// Case-insensitive substring identifying hair materials (`nil` matches all materials).
    public var materialNameContains: String?
    /// Case-insensitive substrings identifying skin/face materials that receive hair-on-face shadows.
    public var faceMaterialNameSubstrings: [String]

    public init(
        shadingTier: VRMHairShadingTier = .none,
        primaryHighlightStrength: Float = 0.0,
        primaryHighlightSharpness: Float = 16.0,
        primaryTangentShift: Float = -0.08,
        secondaryHighlightStrength: Float = 0.0,
        secondaryHighlightSharpness: Float = 10.0,
        secondaryTangentShift: Float = 0.16,
        strandJitterStrength: Float = 0.0,
        backlitStrength: Float = 0.0,
        rootAOStrength: Float = 0.0,
        creaseAOStrength: Float = 0.0,
        enableHairShadow: Bool = false,
        hairShadowStrength: Float = 0.35,
        hairShadowResolution: Int = 512,
        hairSelfShadowStrength: Float = 0.25,
        enableAlphaToCoverage: Bool = false,
        enableMeshShaderStrands: Bool = false,
        strandDensityScale: Float = 1.0,
        maxStrandSegments: Int = 12,
        physicsEnabled: Bool = true,
        physicsUpdateDivisor: Int = 1,
        maxActiveHairSpringChains: Int? = nil,
        materialNameContains: String? = "hair",
        faceMaterialNameSubstrings: [String] = ["face", "skin", "head", "body"]
    ) {
        self.shadingTier = shadingTier
        self.primaryHighlightStrength = primaryHighlightStrength
        self.primaryHighlightSharpness = primaryHighlightSharpness
        self.primaryTangentShift = primaryTangentShift
        self.secondaryHighlightStrength = secondaryHighlightStrength
        self.secondaryHighlightSharpness = secondaryHighlightSharpness
        self.secondaryTangentShift = secondaryTangentShift
        self.strandJitterStrength = strandJitterStrength
        self.backlitStrength = backlitStrength
        self.rootAOStrength = rootAOStrength
        self.creaseAOStrength = creaseAOStrength
        self.enableHairShadow = enableHairShadow
        self.hairShadowStrength = hairShadowStrength
        self.hairShadowResolution = hairShadowResolution
        self.hairSelfShadowStrength = hairSelfShadowStrength
        self.enableAlphaToCoverage = enableAlphaToCoverage
        self.enableMeshShaderStrands = enableMeshShaderStrands
        self.strandDensityScale = strandDensityScale
        self.maxStrandSegments = maxStrandSegments
        self.physicsEnabled = physicsEnabled
        self.physicsUpdateDivisor = physicsUpdateDivisor
        self.maxActiveHairSpringChains = maxActiveHairSpringChains
        self.materialNameContains = materialNameContains
        self.faceMaterialNameSubstrings = faceMaterialNameSubstrings
    }

    public static let off = VRMHairQualityProfile()

    public static let low = VRMHairQualityProfile(
        shadingTier: .none,
        enableHairShadow: false,
        enableAlphaToCoverage: false,
        enableMeshShaderStrands: false,
        strandDensityScale: 0.0,
        maxStrandSegments: 4,
        physicsEnabled: false,
        physicsUpdateDivisor: 1,
        maxActiveHairSpringChains: 0
    )

    public static let balanced = VRMHairQualityProfile(
        shadingTier: .singleLobe,
        primaryHighlightStrength: 0.48,
        primaryHighlightSharpness: 38.0,
        primaryTangentShift: -0.07,
        secondaryHighlightStrength: 0.0,
        secondaryHighlightSharpness: 16.0,
        secondaryTangentShift: 0.14,
        strandJitterStrength: 0.14,
        backlitStrength: 0.16,
        rootAOStrength: 0.18,
        creaseAOStrength: 0.25,
        enableHairShadow: false,
        hairShadowStrength: 0.28,
        hairShadowResolution: 256,
        hairSelfShadowStrength: 0.14,
        enableAlphaToCoverage: true,
        enableMeshShaderStrands: false,
        strandDensityScale: 0.0,
        maxStrandSegments: 8,
        physicsEnabled: true,
        physicsUpdateDivisor: 2,
        maxActiveHairSpringChains: 12
    )

    public static let high = VRMHairQualityProfile(
        shadingTier: .dualLobeMarschner,
        primaryHighlightStrength: 0.62,
        primaryHighlightSharpness: 48.0,
        primaryTangentShift: -0.09,
        secondaryHighlightStrength: 0.36,
        secondaryHighlightSharpness: 18.0,
        secondaryTangentShift: 0.17,
        strandJitterStrength: 0.26,
        backlitStrength: 0.32,
        rootAOStrength: 0.26,
        creaseAOStrength: 0.45,
        enableHairShadow: true,
        hairShadowStrength: 0.32,
        hairShadowResolution: 512,
        hairSelfShadowStrength: 0.26,
        enableAlphaToCoverage: true,
        enableMeshShaderStrands: false,
        strandDensityScale: 0.5,
        maxStrandSegments: 10,
        physicsEnabled: true,
        physicsUpdateDivisor: 1,
        maxActiveHairSpringChains: nil
    )

    public static let ultra = VRMHairQualityProfile(
        shadingTier: .dualLobeMarschner,
        primaryHighlightStrength: 0.72,
        primaryHighlightSharpness: 56.0,
        primaryTangentShift: -0.10,
        secondaryHighlightStrength: 0.44,
        secondaryHighlightSharpness: 20.0,
        secondaryTangentShift: 0.18,
        strandJitterStrength: 0.32,
        backlitStrength: 0.38,
        rootAOStrength: 0.32,
        creaseAOStrength: 0.55,
        enableHairShadow: true,
        hairShadowStrength: 0.36,
        hairShadowResolution: 512,
        hairSelfShadowStrength: 0.36,
        enableAlphaToCoverage: true,
        enableMeshShaderStrands: true,
        strandDensityScale: 1.0,
        maxStrandSegments: 14,
        physicsEnabled: true,
        physicsUpdateDivisor: 1,
        maxActiveHairSpringChains: nil
    )

    /// Returns `true` when `materialName` is matched as a hair material.
    public func matchesHairMaterial(_ materialName: String?) -> Bool {
        guard shadingTier != .none || enableHairShadow || enableMeshShaderStrands else {
            return false
        }
        guard let needle = materialNameContains, !needle.isEmpty else {
            return true
        }
        guard let name = materialName, !name.isEmpty else { return false }
        let lower = name.lowercased()
        if lower.contains("brow") || lower.contains("lash") || lower.contains("eye") {
            return false
        }
        return lower.contains(needle.lowercased())
            || lower.contains("bang")
            || lower.contains("fringe")
            || lower.contains("ahoge")
            || lower.contains("ponytail")
            || lower.contains("twintail")
            || lower.contains("braid")
    }

    /// Returns `true` when `materialName` should receive head-local hair-on-face shadows.
    public func matchesFaceShadowReceiver(_ materialName: String?) -> Bool {
        guard enableHairShadow, let name = materialName, !name.isEmpty else { return false }
        let lower = name.lowercased()
        if lower.contains("eye") || lower.contains("lash") || lower.contains("brow")
            || lower.contains("hair") || lower.contains("mouth") || lower.contains("tooth") {
            return false
        }
        return faceMaterialNameSubstrings.contains { lower.contains($0.lowercased()) }
    }
}

/// Live non-destructive dye, 3-stop root-to-tip gradient, and sheen overrides applied
/// on the GPU to either host hair or an equipped cosmetic hairstyle.
public struct VRMHairStyle: Equatable, Hashable, Codable, Sendable {
    public var gradientEnabled: Bool
    /// Linear RGB color near the scalp (`v ≈ 0`).
    public var rootColor: SIMD3<Float>
    /// Linear RGB color along the mid-shaft (`v ≈ 0.45`).
    public var midColor: SIMD3<Float>
    /// Linear RGB color toward the strand tips (`v ≈ 1`).
    public var tipColor: SIMD3<Float>
    /// Linear RGB multiplier for the primary specular lobe.
    public var highlightTint: SIMD3<Float>
    /// Blend weight (`0...1`) combining the gradient with authored albedo detail.
    public var tintStrength: Float
    /// UV `v` position where the root-to-mid transition finishes (`0.05...0.6`).
    public var rootExtent: Float
    /// UV `v` position where the mid-to-tip transition begins (`0.4...0.95`).
    public var tipStart: Float
    /// Multiplier on specular sheen intensity (`0...2`).
    public var sheenMultiplier: Float

    public init(
        gradientEnabled: Bool = false,
        rootColor: SIMD3<Float> = SIMD3<Float>(0.12, 0.08, 0.06),
        midColor: SIMD3<Float> = SIMD3<Float>(0.28, 0.18, 0.12),
        tipColor: SIMD3<Float> = SIMD3<Float>(0.42, 0.28, 0.18),
        highlightTint: SIMD3<Float> = SIMD3<Float>(1.0, 0.98, 0.95),
        tintStrength: Float = 0.85,
        rootExtent: Float = 0.28,
        tipStart: Float = 0.65,
        sheenMultiplier: Float = 1.0
    ) {
        self.gradientEnabled = gradientEnabled
        self.rootColor = rootColor
        self.midColor = midColor
        self.tipColor = tipColor
        self.highlightTint = highlightTint
        self.tintStrength = tintStrength
        self.rootExtent = rootExtent
        self.tipStart = tipStart
        self.sheenMultiplier = sheenMultiplier
    }

    /// Leaves the hair asset's authored colors untouched.
    public static let authored = VRMHairStyle()

    /// Convenience preset for a smooth 3-stop ombré / balayage tint.
    public static func ombre(
        root: SIMD3<Float>,
        mid: SIMD3<Float>,
        tip: SIMD3<Float>,
        highlightTint: SIMD3<Float> = SIMD3<Float>(1.0, 0.98, 0.95),
        strength: Float = 0.9
    ) -> VRMHairStyle {
        VRMHairStyle(
            gradientEnabled: true,
            rootColor: root,
            midColor: mid,
            tipColor: tip,
            highlightTint: highlightTint,
            tintStrength: strength
        )
    }
}

/// Optional skull/cranium fit metadata embedded in `ARKAVO_vrm_cosmetics.hairFit`
/// or `extras.vrmHairFit` so a head-only hair cosmetic scales accurately across
/// adult, teen, and chibi avatars.
public struct VRMHairFitMetadata: Codable, Equatable, Hashable, Sendable {
    public static let extrasKey = "vrmHairFit"

    /// Cranium radius in meters for which the hair geometry was authored.
    public var headRadiusM: Float
    /// Cranium center relative to the `head` humanoid bone in meters.
    public var headCenterOffset: SIMD3<Float>

    public init(
        headRadiusM: Float = 0.095,
        headCenterOffset: SIMD3<Float> = SIMD3<Float>(0, 0.085, 0)
    ) {
        self.headRadiusM = headRadiusM
        self.headCenterOffset = headCenterOffset
    }

    public var isValid: Bool {
        headRadiusM.isFinite && headRadiusM > 0.02 && headRadiusM < 0.5
            && headCenterOffset.x.isFinite && headCenterOffset.y.isFinite && headCenterOffset.z.isFinite
    }

    /// Parses optional `hairFit` metadata from `ARKAVO_vrm_cosmetics` or `extras.vrmHairFit`.
    public static func parse(from document: GLTFDocument) -> VRMHairFitMetadata? {
        if let ext = document.extensions?[VRMFaceLandmarks.extensionName] as? [String: Any],
           let hairFit = ext["hairFit"] as? [String: Any],
           let parsed = parseDict(hairFit) {
            return parsed
        }
        if let extras = document.extras?[extrasKey] as? [String: Any],
           let parsed = parseDict(extras) {
            return parsed
        }
        return nil
    }

    private static func parseDict(_ dict: [String: Any]) -> VRMHairFitMetadata? {
        guard let radiusNum = (dict["headRadiusM"] as? NSNumber)?.floatValue else { return nil }
        var offset = SIMD3<Float>(0, 0.085, 0)
        if let arr = dict["headCenterOffset"] as? [NSNumber], arr.count == 3 {
            offset = SIMD3<Float>(arr[0].floatValue, arr[1].floatValue, arr[2].floatValue)
        }
        let result = VRMHairFitMetadata(headRadiusM: radiusNum, headCenterOffset: offset)
        return result.isValid ? result : nil
    }
}

/// Configuration for equipping a hairstyle `.glb` as a first-class cosmetic on a ``VRMModel``.
public struct VRMHairCosmeticOptions: Sendable {
    /// Underlying attachment options (defaults to `.thirdPersonOnly`, head/upper-body
    /// collider binding, and automatic proportion fitting).
    public var attachmentOptions: VRMAttachmentOptions
    /// Automatically hides the host avatar's base hair primitives while this hair is equipped,
    /// restoring their previous visibility on detach.
    public var hideHostHair: Bool
    /// Automatically excludes the host avatar's hidden base hair SpringBone chains from GPU
    /// simulation while this hair is equipped, freeing solver budget and collider group slots.
    public var muteHostHairSpringBones: Bool
    /// Optional custom predicate selecting which host material names represent base hair.
    public var hostHairMaterialMatcher: (@Sendable (String?) -> Bool)?
    /// Optional live dye/gradient style applied immediately to the equipped hair.
    public var style: VRMHairStyle?

    public init(
        attachmentOptions: VRMAttachmentOptions = VRMAttachmentOptions(
            firstPersonFlag: .thirdPersonOnly,
            proportionFit: .proportionFit,
            colliderBinding: .matchingHostRegions([.head, .neck, .chest, .leftArm, .rightArm])
        ),
        hideHostHair: Bool = true,
        muteHostHairSpringBones: Bool = true,
        hostHairMaterialMatcher: (@Sendable (String?) -> Bool)? = nil,
        style: VRMHairStyle? = nil
    ) {
        self.attachmentOptions = attachmentOptions
        self.hideHostHair = hideHostHair
        self.muteHostHairSpringBones = muteHostHairSpringBones
        self.hostHairMaterialMatcher = hostHairMaterialMatcher
        self.style = style
    }

    /// Default material-name heuristic identifying base hair while excluding brows/lashes/eyes.
    public static func defaultMatchesHostHairMaterial(_ name: String?) -> Bool {
        guard let name, !name.isEmpty else { return false }
        let lower = name.lowercased()
        if lower.contains("brow") || lower.contains("lash") || lower.contains("eye") {
            return false
        }
        return lower.contains("hair")
            || lower.contains("bang")
            || lower.contains("fringe")
            || lower.contains("ahoge")
            || lower.contains("ponytail")
            || lower.contains("twintail")
            || lower.contains("braid")
            || lower.contains("scalp")
    }
}
