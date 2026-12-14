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
import simd

/// Centralized configuration constants for VRMMetalKit subsystems.
///
/// Each nested namespace (``Rendering``, ``Physics``, ``Animation``,
/// ``BufferLimits``, ``Performance``, ``Debug``) groups defaults that are
/// referenced from across the package.
public enum VRMConstants {

    // MARK: - Rendering

    /// Default rendering pipeline parameters (triple-buffering, FOV, clip planes, morph limits).
    public enum Rendering {
        /// Number of in-flight frames for triple-buffered uniforms; prevents CPU-GPU sync stalls.
        public static let maxBufferedFrames: Int = 3

        /// Default field of view in radians (60 degrees).
        public static let defaultFOV: Float = .pi / 3.0

        /// Default near-clip plane distance in meters.
        public static let defaultNearPlane: Float = 0.1

        /// Default far-clip plane distance in meters.
        public static let defaultFarPlane: Float = 100.0

        /// Maximum number of morph targets simultaneously active during vertex shading.
        public static let maxActiveMorphs: Int = 8

        /// Highest addressable morph index, and therefore the length (in
        /// floats) of the dense weights buffer.
        ///
        /// This is a *bounds check on expression binds*, not a resource cap and
        /// not a hardware limit. Its safety role is to keep a bind's
        /// `morphIndex` inside the weights buffer, which is allocated from this
        /// same constant — the two must always move together. It does **not**
        /// bound how much morph geometry a file can load: the loader never
        /// consults it, and the morphed position/normal buffers are sized from
        /// vertex counts. Raising it therefore does not widen the memory
        /// exposure of a hostile file.
        ///
        /// Keep it comfortably above real avatars: avatars made for VRChat can
        /// be baked with blendshape sets of 150+ targets (expression binds
        /// observed at index 150), which a 64 cap silently discarded — every
        /// emotion preset dropped, leaving the face static.
        public static let maxMorphTargets: Int = 256

        /// Unused. Morph accumulation always runs on the GPU compute path; there
        /// is no CPU evaluation to switch away from. Kept for source compatibility.
        public static let morphComputeThreshold: Int = 8
    }

    // MARK: - Physics

    /// Quality controls the trade-off between CPU culling and GPU collision work.
    /// Every enabled preset uses the same integration step and contact response.
    public enum SpringBoneQuality: Int, Sendable {
        case extreme = 5
        case ultra = 0
        case high = 1
        case medium = 2
        case low = 3
        case off = 4

        public var substepRateHz: Double { self == .off ? 0 : Physics.substepRateHz }
        public var maxSubstepsPerFrame: Int { self == .off ? 0 : Physics.maxSubstepsPerFrame }

        /// Run the conservative CPU broad phase for smaller sets on GPU-limited devices.
        var contactCullingThreshold: Int {
            switch self {
            case .extreme: 16
            case .ultra: 8
            case .high: 6
            case .medium: 4
            case .low, .off: 2
            }
        }
    }

    public enum Physics {
        public static let substepRateHz: Double = 60
        /// Keep up to one second of missed simulation ticks.
        public static let maxSubstepsPerFrame = 60

        /// Default global external force (VRMC_springBone-1.0 `model.ExternalForce`
        /// analog), added on top of per-joint `gravityDir · gravityPower`. Defaults
        /// to zero so per-joint gravity is the sole, spec-exact gravity source (#324).
        public static let defaultGravity = SIMD3<Float>(0, 0, 0)

        /// Epsilon for morph target weight comparison (weights below this are considered zero)
        public static let morphEpsilon: Float = 1e-4

        /// Minimum model scale for threshold calculation
        /// Prevents division issues and ensures very small models still have reasonable teleportation detection
        public static let minScaleForThreshold: Float = 0.1

        /// Max simultaneous contact-group partners a single avatar yields to
        /// (design §6). The reserved foreign-collider tail is sized to this. The
        /// coordinator keeps each avatar's NEAREST `maxContactPartners` partners
        /// (SpringBoneContactGroup.nearestPartnerIndices), so this bounds memory
        /// for arbitrary crowd sizes while covering small crowds fully (up to
        /// N = maxContactPartners + 1 avatars all contact each other).
        public static let maxContactPartners: Int = 6
        /// Foreign sphere slots reserved per partner: 1 skeleton skull sphere +
        /// up to `maxAuthoredContactColliders` (8) authored body spheres
        /// (subsystem 3), sized for the all-sphere worst case.
        public static let foreignSphereSlotsPerPartner: Int = 9
        /// Foreign capsule slots reserved per partner: 10 skeleton capsules (torso
        /// + 2 upper arms + 2 forearms + 2 hands + brow + 2 thighs) + up to `maxAuthoredContactColliders`
        /// (8) authored body capsules, sized for the all-capsule worst case.
        public static let foreignCapsuleSlotsPerPartner: Int = 18
        /// Sphere slots reserved for EXTERNAL colliders (rigid-body props, external
        /// physics) injected via `VRMRenderer.setExternalColliders`. Dedicated so
        /// props never contend with a full cross-avatar crowd for tail slots — the
        /// external set is unioned into the same reserved tail but gets its own
        /// budget on top of the per-partner cross-avatar budget. Bump this if a
        /// consumer needs more than a handful of prop colliders per frame.
        public static let externalColliderSphereSlots: Int = 8
        /// Capsule slots reserved for external colliders (see `externalColliderSphereSlots`).
        public static let externalColliderCapsuleSlots: Int = 8
    }

    // MARK: - Animation

    /// Animation defaults (joint capacity, playback speed).
    public enum Animation {
        /// Maximum number of joints supported per skinned mesh.
        /// VRoid skirt/cloth chains routinely push palettes past 256
        /// (AvatarSample_U is 276; rightLowerLeg sits at 257).
        public static let maxJointCount: Int = 1024

        /// Default animation playback rate multiplier (1.0 = real-time).
        public static let defaultPlaybackSpeed: Float = 1.0
    }

    // MARK: - Buffer Limits

    /// GPU resource budget defaults (texture size, draw-call thresholds).
    public enum BufferLimits {
        /// Maximum texture size in pixels per dimension (Metal hard cap on most devices).
        public static let maxTextureSize: Int = 8192

        /// Preferred texture size that balances visual quality and VRAM footprint.
        public static let preferredTextureSize: Int = 2048

        /// Draw-call count above which a performance warning is logged.
        public static let maxDrawCallsWarningThreshold: Int = 1000
    }

    // MARK: - Performance

    /// Performance-monitoring and timeout defaults.
    public enum Performance {
        /// Frame interval between periodic status log messages.
        public static let statusLogInterval: Int = 120

        /// Command-buffer completion timeout in milliseconds (2 minutes).
        public static let commandBufferTimeout: Int = 120000  // 2 minutes
    }

    // MARK: - Debug

    /// Diagnostic-logging cadence used by the renderer and physics systems.
    public enum Debug {
        /// Number of leading frames to log verbose diagnostics for.
        public static let initialFrameLogCount: Int = 3

        /// Frame interval between periodic debug log messages once the warmup window has elapsed.
        public static let periodicLogInterval: Int = 60
    }
}
