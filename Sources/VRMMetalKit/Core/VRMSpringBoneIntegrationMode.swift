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
import simd

/// Selects the numerical integration path used by the SpringBone solver.
///
/// Collision protection is configured independently through
/// ``VRMSpringBoneCollisionPolicy`` on ``VRMRenderer/springBoneCollisionPolicy``.
///
/// - ``vrm1Reference``: implements the non-normative `VRMC_springBone` 1.0
///   reference Verlet algorithm directly with each frame's raw `deltaTime` for
///   cross-player parity against UniVRM and three-vrm.
/// - ``vrm1Fixed60``: executes the same `VRMC_springBone` 1.0 reference Verlet
///   algorithm on a fixed 60 Hz (`1/60 s`) timestep accumulator with substep
///   transform interpolation, keeping a calibrated 60 Hz spring response (with
///   physical `1 / L` inverse rest-length scaling) across 30/60/120 Hz
///   presentation rates and across render quality tiers (`springBoneQuality`,
///   except `.off`).
///
/// All modes accept neighboring body colliders from a shared
/// ``SpringBoneContactGroup`` with ``VRMSpringBoneCollisionPolicy/enhanced``.
public enum VRMSpringBoneIntegrationMode: String, Sendable, Equatable, Codable, CaseIterable {
    /// Explicit `VRMC_springBone` 1.0 reference Verlet integration path stepped once
    /// per frame with raw `deltaTime`.
    case vrm1Reference
    /// Calibrated 60 Hz fixed-timestep `VRMC_springBone` 1.0 reference Verlet path,
    /// invariant to presentation frame rate and `springBoneQuality` tier (except `.off`).
    case vrm1Fixed60
}

/// Per-chain travel limit enforced on the final SpringBone pose after collision
/// resolution and length projection across all ``VRMSpringBoneIntegrationMode`` modes.
/// Reference modes also apply the limit during collision resolution.
///
/// Both angular (cone half-angle around each segment's bind direction) and linear
/// (chordal tail displacement on the bone sphere relative to the segment's bind-pose
/// tail target) bounds may be specified; when both or an authored joint `angleLimit`
/// are present, the tightest active bound wins while preserving exact bone length.
///
/// Setting one replaces the chain's authored ``VRMSpring/tipTravelLimit``. Joint
/// limits from the file still apply. A value with neither bound removes the authored
/// cap without adding another.
public struct VRMSpringBoneChainTravelLimit: Sendable, Equatable, Hashable, Codable {
    /// Maximum swing half-angle in radians from each segment's bind direction.
    /// Non-positive or `nil` values leave angular travel unconstrained.
    public var maxAngleRadians: Float?

    /// Maximum chordal displacement in metres from each segment's bind-pose tail
    /// target on its bone sphere. Converted per segment into the length-preserving
    /// cone half-angle `2 * asin(clamp(d / (2 * L), 0, 1))` using the live projection radius.
    /// Non-positive or `nil` values leave linear travel unconstrained.
    public var maxDisplacementMeters: Float?

    public init(
        maxAngleRadians: Float? = nil,
        maxDisplacementMeters: Float? = nil
    ) {
        self.maxAngleRadians = maxAngleRadians
        self.maxDisplacementMeters = maxDisplacementMeters
    }

    /// Creates an angular travel limit in radians.
    public static func angle(radians: Float) -> VRMSpringBoneChainTravelLimit {
        VRMSpringBoneChainTravelLimit(maxAngleRadians: radians)
    }

    /// Creates an angular travel limit in degrees.
    public static func angle(degrees: Float) -> VRMSpringBoneChainTravelLimit {
        VRMSpringBoneChainTravelLimit(maxAngleRadians: degrees * .pi / 180.0)
    }

    /// Creates a linear tail-displacement travel limit in metres.
    public static func displacement(meters: Float) -> VRMSpringBoneChainTravelLimit {
        VRMSpringBoneChainTravelLimit(maxDisplacementMeters: meters)
    }

    /// Resolves the effective length-preserving cone half-angle (in radians) for a
    /// segment of length `boneLength` and authored `authoredAngleLimit` (`0` = none).
    /// Returns `0` when no active bound restricts the segment below `π`.
    public func effectiveAngleLimit(boneLength: Float, authoredAngleLimit: Float = 0) -> Float {
        var best: Float = .pi
        var hasLimit = false

        if authoredAngleLimit.isFinite && authoredAngleLimit > 1e-4 {
            best = min(best, authoredAngleLimit)
            hasLimit = true
        }
        if let angle = maxAngleRadians, angle.isFinite && angle > 1e-4 {
            best = min(best, angle)
            hasLimit = true
        }
        if let disp = maxDisplacementMeters, disp.isFinite && disp > 0, boneLength > 1e-6 {
            let ratio = min(max(disp / (2.0 * boneLength), 0.0), 1.0)
            let dispAngle = 2.0 * asin(ratio)
            if dispAngle < .pi - 1e-5 {
                best = min(best, max(dispAngle, 1.01e-4))
                hasLimit = true
            }
        }

        guard hasLimit, best < .pi - 1e-5 else { return 0 }
        return best
    }
}

/// Raw GPU solver position snapshot for one SpringBone chain after the most
/// recent completed simulation step (post-collision, post-length-projection,
/// and post-travel-limit, before rotation writeback).
public struct VRMSpringBoneChainSolverSnapshot: Sendable, Equatable {
    /// Chain index in the active layout (`0 ..< chainCount`).
    public var chainIndex: Int
    /// Authored spring chain name, if present.
    public var chainName: String?
    /// Integration mode that produced this snapshot.
    public var integrationMode: VRMSpringBoneIntegrationMode
    /// World-space solver positions for every joint in the chain (`[root, ..., tip]`).
    public var worldPositions: [SIMD3<Float>]
    /// Previous-step world-space solver positions for every joint in the chain.
    public var previousWorldPositions: [SIMD3<Float>]
    /// Bind-pose (rest) world-space target positions for every joint in the chain,
    /// anchored at the current frame's root and parent transforms.
    public var restWorldPositions: [SIMD3<Float>]
    /// World-space unit bind direction for each segment (`0 ..< max(0, worldPositions.count - 1)`),
    /// matching the direction used by stiffness and travel-limit enforcement.
    public var segmentBindDirections: [SIMD3<Float>]
    /// Projection radius for each tail in world space (`0` for the root).
    /// Reference modes include the live root and parent scale at the solver tick.
    public var restLengths: [Float]

    public init(
        chainIndex: Int,
        chainName: String?,
        integrationMode: VRMSpringBoneIntegrationMode,
        worldPositions: [SIMD3<Float>],
        previousWorldPositions: [SIMD3<Float>],
        restWorldPositions: [SIMD3<Float>],
        segmentBindDirections: [SIMD3<Float>],
        restLengths: [Float]
    ) {
        self.chainIndex = chainIndex
        self.chainName = chainName
        self.integrationMode = integrationMode
        self.worldPositions = worldPositions
        self.previousWorldPositions = previousWorldPositions
        self.restWorldPositions = restWorldPositions
        self.segmentBindDirections = segmentBindDirections
        self.restLengths = restLengths
    }

    /// Signed world-space offset of the terminal tip relative to its bind-pose rest position
    /// (`tipWorldPosition - tipRestWorldPosition`), or `.zero` if the chain is empty.
    public var tipOffsetFromRest: SIMD3<Float> {
        guard let tip = worldPositions.last, let rest = restWorldPositions.last else { return .zero }
        return tip - rest
    }

    /// World-space distance from the terminal tip to its bind-pose rest position.
    public var tipDisplacementFromRest: Float {
        simd_length(tipOffsetFromRest)
    }

    /// Actual world-space length of segment `segmentIndex` (`head -> tail`), or `0` if out of range.
    public func segmentLength(at segmentIndex: Int) -> Float {
        guard segmentIndex >= 0, segmentIndex + 1 < worldPositions.count else { return 0 }
        return simd_distance(worldPositions[segmentIndex], worldPositions[segmentIndex + 1])
    }

    /// Swing angle in radians of segment `segmentIndex` relative to its world-space
    /// bind direction, or `0` if out of range or degenerate.
    public func segmentSwingAngleRadians(at segmentIndex: Int) -> Float {
        guard segmentIndex >= 0,
              segmentIndex + 1 < worldPositions.count,
              segmentIndex < segmentBindDirections.count else {
            return 0
        }
        let delta = worldPositions[segmentIndex + 1] - worldPositions[segmentIndex]
        let len = simd_length(delta)
        guard len > 1e-6 else { return 0 }
        let dir = delta / len
        let bindDir = segmentBindDirections[segmentIndex]
        guard simd_length_squared(bindDir) > 1e-6 else { return 0 }
        let cosTheta = min(max(simd_dot(dir, simd_normalize(bindDir)), -1.0), 1.0)
        return acos(cosTheta)
    }

    /// Chordal displacement in metres of segment `segmentIndex`'s tail from its
    /// segment-local bind-pose target (`head + bindDir * restLength`).
    public func segmentDisplacementFromBindTarget(at segmentIndex: Int) -> Float {
        guard segmentIndex >= 0,
              segmentIndex + 1 < worldPositions.count,
              segmentIndex < segmentBindDirections.count,
              segmentIndex + 1 < restLengths.count else {
            return 0
        }
        let head = worldPositions[segmentIndex]
        let tail = worldPositions[segmentIndex + 1]
        let bindTarget = head + segmentBindDirections[segmentIndex] * restLengths[segmentIndex + 1]
        return simd_distance(tail, bindTarget)
    }
}

/// One frame's recorded entry in a SpringBone solver position trace for offline tuning.
public struct VRMSpringBoneSolverTraceSample: Sendable, Equatable {
    /// Monotonic simulation time in seconds accumulated across recorded steps.
    public var time: TimeInterval
    /// Frame delta time passed to the simulation step.
    public var deltaTime: TimeInterval
    /// Active integration mode for this frame.
    public var integrationMode: VRMSpringBoneIntegrationMode
    /// Active quality tier for this frame.
    public var quality: VRMConstants.SpringBoneQuality
    /// Number of physics substeps executed during this frame.
    public var substepsExecuted: Int
    /// Per-chain raw GPU solver snapshots after this frame's final step.
    public var chains: [VRMSpringBoneChainSolverSnapshot]

    public init(
        time: TimeInterval,
        deltaTime: TimeInterval,
        integrationMode: VRMSpringBoneIntegrationMode,
        quality: VRMConstants.SpringBoneQuality,
        substepsExecuted: Int,
        chains: [VRMSpringBoneChainSolverSnapshot]
    ) {
        self.time = time
        self.deltaTime = deltaTime
        self.integrationMode = integrationMode
        self.quality = quality
        self.substepsExecuted = substepsExecuted
        self.chains = chains
    }
}

/// Parameters governing how world-space locomotion velocity
/// (``VRMRenderer/characterVelocity``) generates relative airflow in
/// ``VRMSpringBoneIntegrationMode/vrm1Fixed60`` playback.
///
/// Relative airflow is zero below ``onsetSpeed``, eases smoothly through a cubic
/// smoothstep between ``onsetSpeed`` and ``fullSpeed`` on top of quadratic aerodynamic
/// drag (`dragCoefficient * speed²`), and saturates smoothly toward ``maxForce`` via
/// `tanh` so walking barely disturbs fitted front hair while running streams hair and
/// ribbons naturally behind the travel direction.
public struct VRMSpringBoneLocomotionAirflow: Sendable, Equatable, Hashable, Codable {
    /// Speed in m/s below which relative airflow is zero.
    public var onsetSpeed: Float
    /// Speed in m/s at which quadratic airflow reaches full strength.
    public var fullSpeed: Float
    /// Quadratic aerodynamic drag coefficient mapping `speed²` (m²/s²) to solver
    /// velocity-force units (m/s).
    public var dragCoefficient: Float
    /// Soft upper bound on mean relative airflow force (m/s) via hyperbolic tangent
    /// saturation (`<= 0` or non-finite produces zero airflow).
    public var maxForce: Float
    /// Longitudinal gust modulation amplitude (`0` produces steady airflow).
    public var turbulenceAmplitude: Float
    /// Base gust phase rate (rad/s) at 4 m/s, scaled by speed in `[0.35, 2.5]` and
    /// driving `0.5×` and `1.3×` harmonic gust terms.
    public var turbulenceFrequency: Float

    public init(
        onsetSpeed: Float = 0.8,
        fullSpeed: Float = 2.2,
        dragCoefficient: Float = 0.048,
        maxForce: Float = 3.0,
        turbulenceAmplitude: Float = 0.22,
        turbulenceFrequency: Float = 3.7
    ) {
        self.onsetSpeed = onsetSpeed
        self.fullSpeed = fullSpeed
        self.dragCoefficient = dragCoefficient
        self.maxForce = maxForce
        self.turbulenceAmplitude = turbulenceAmplitude
        self.turbulenceFrequency = turbulenceFrequency
    }

    /// Default speed-dependent airflow tuned for walking, running, and braking.
    public static let `default` = VRMSpringBoneLocomotionAirflow()

    /// Evaluates the mean (unmodulated) airflow magnitude in m/s for `speed` (m/s).
    public func meanForce(forSpeed speed: Float) -> Float {
        guard speed.isFinite, speed > 0,
              dragCoefficient.isFinite, dragCoefficient > 0,
              maxForce.isFinite, maxForce > 0 else {
            return 0
        }
        let low = max(0, onsetSpeed.isFinite ? onsetSpeed : 0)
        let high = max(low, fullSpeed.isFinite ? fullSpeed : low)
        let ramp: Float
        if high > low + 1e-6 {
            let t = min(max((speed - low) / (high - low), 0), 1)
            ramp = t * t * (3 - 2 * t)
        } else {
            ramp = speed >= low ? 1 : 0
        }
        let raw = dragCoefficient * speed * speed * ramp
        guard raw > 0 else { return 0 }
        return maxForce * tanh(raw / maxForce)
    }
}

/// Controls how ``VRMRenderer/characterVelocity`` drives relative airflow in
/// ``VRMSpringBoneIntegrationMode/vrm1Fixed60`` playback.
///
/// Hosts that drive their own ambient wind while still passing `characterVelocity`
/// can select ``disabled`` to suppress locomotion airflow while retaining
/// acceleration-derived inertia. Hosts leaving `characterVelocity` at `.zero`
/// receive no locomotion force under any mode. ``VRMSpringBoneIntegrationMode/vrm1Reference``
/// always ignores both `characterVelocity` and ambient wind.
public enum VRMSpringBoneLocomotionAirflowMode: Sendable, Equatable, Hashable, Codable {
    /// Suppresses speed-dependent relative airflow from `characterVelocity`.
    /// Acceleration-derived inertia still responds to velocity changes.
    case disabled
    /// Uses ``VRMSpringBoneLocomotionAirflow/default`` to drive relative airflow
    /// and acceleration inertia from `characterVelocity`.
    case automatic
    /// Uses caller-supplied relative airflow parameters.
    case custom(VRMSpringBoneLocomotionAirflow)

    /// Active airflow parameters, or `nil` when ``disabled``.
    public var parameters: VRMSpringBoneLocomotionAirflow? {
        switch self {
        case .disabled:
            return nil
        case .automatic:
            return .default
        case .custom(let params):
            return params
        }
    }
}

/// One generated-body contact with an outside sphere or capsule for the wearer
/// (from the first endpoint pass or a head-attached upper-arm span projection).
public struct VRMSpringBoneBodyContactTrace: Sendable, Equatable {
    /// Geometric shape of a generated body collider.
    public enum ColliderShape: String, Sendable, Equatable, Hashable, Codable {
        case sphere
        case insideSphere
        case capsule
        case insideCapsule
        case plane
    }

    /// Why the solver could not place the endpoint on the requested surface.
    public enum FallbackReason: UInt32, Sendable {
        /// The entry surface is beyond the link's reach. The predicted tail is retained.
        case unreachableSurface = 1
        /// The link cannot clear the collider. The solver aims away from its center.
        case enclosedLink = 2
        /// The link or contact radius is too small for a stable projection.
        case degenerateGeometry = 3
    }

    /// Index in this layout's generated collider list, spheres first, then capsules.
    public let colliderIndex: Int
    /// Entry fraction (0...1) along the relative sweep for this tick, or nil for discrete contact.
    public let timeOfImpact: Float?
    /// Tail movement in metres from this collider's endpoint and any head-attached
    /// upper-arm span projection, before refinement passes.
    public let correctionDistance: Float
    /// Remaining endpoint penetration in metres against this inflated collider after all passes.
    public let residualDepth: Float
    /// Geometric fallback taken during this projection, independent of final clearance.
    public let fallbackReason: FallbackReason?
    /// Name of the host skeleton node carrying this generated collider, if available.
    public let colliderNodeName: String?
    /// Geometric shape of this generated collider, if available.
    public let colliderShape: ColliderShape?
    /// Solid radius of this generated collider in metres, if available.
    public let colliderRadius: Float?

    public init(
        colliderIndex: Int,
        timeOfImpact: Float?,
        correctionDistance: Float,
        residualDepth: Float,
        fallbackReason: FallbackReason?,
        colliderNodeName: String? = nil,
        colliderShape: ColliderShape? = nil,
        colliderRadius: Float? = nil
    ) {
        self.colliderIndex = colliderIndex
        self.timeOfImpact = timeOfImpact
        self.correctionDistance = correctionDistance
        self.residualDepth = residualDepth
        self.fallbackReason = fallbackReason
        self.colliderNodeName = colliderNodeName
        self.colliderShape = colliderShape
        self.colliderRadius = colliderRadius
    }
}

/// Diagnostic report for a SpringBone chain that moved significantly from its
/// initial rest pose during ``VRMRenderer/warmupPhysics(steps:)``.
public struct VRMSpringBoneWarmupDisplacement: Sendable, Equatable {
    /// Index of the chain in the active composed SpringBone layout.
    public let chainIndex: Int
    /// Authored spring chain name, if present.
    public let chainName: String?
    /// `true` for a host avatar chain, `false` for an attached cosmetic chain.
    public let sourceIsHost: Bool
    /// Segment index (`0 ..< jointCount - 1`) this report anchors to: the segment of
    /// ``primaryBodyContact`` when one was recorded, otherwise the segment with the
    /// largest settled warm-up displacement.
    public let segmentIndex: Int
    /// Maximum joint displacement from rest after the first warm-up tick, in metres.
    public let firstStepDisplacement: Float
    /// Maximum joint displacement from rest after warm-up completed, in metres.
    public let settledDisplacement: Float
    /// Generated body collider contact with the largest first-step correction on this chain, if any.
    public let primaryBodyContact: VRMSpringBoneBodyContactTrace?

    public init(
        chainIndex: Int,
        chainName: String?,
        sourceIsHost: Bool,
        segmentIndex: Int,
        firstStepDisplacement: Float,
        settledDisplacement: Float,
        primaryBodyContact: VRMSpringBoneBodyContactTrace?
    ) {
        self.chainIndex = chainIndex
        self.chainName = chainName
        self.sourceIsHost = sourceIsHost
        self.segmentIndex = segmentIndex
        self.firstStepDisplacement = firstStepDisplacement
        self.settledDisplacement = settledDisplacement
        self.primaryBodyContact = primaryBodyContact
    }
}

/// Per-segment diagnostic snapshot captured during a ``VRMSpringBoneIntegrationMode/vrm1Reference``
/// or ``VRMSpringBoneIntegrationMode/vrm1Fixed60`` simulation step.
///
/// Records the length-projected world-space tail position of a joint pair
/// (`head -> tail`) immediately before collision resolution and after each
/// authored collider assigned to the chain, in exact `(colliderGroup, collider)`
/// evaluation order.
public struct VRMSpringBoneReferenceSegmentTrace: Sendable, Equatable {
    /// Index of the spring chain in the active layout.
    public var chainIndex: Int
    /// Authored spring chain name, if present.
    public var chainName: String?
    /// Index of the driving head joint within the chain (`0 ..< jointCount - 1`).
    public var segmentIndex: Int
    /// World-space position of the segment's head joint.
    public var headPosition: SIMD3<Float>
    /// World-space bone length enforced by each projection.
    public var boneLength: Float
    /// Length-projected world-space tail position before any collider is tested.
    public var tailBeforeColliders: SIMD3<Float>
    /// Length-projected world-space tail position after each collider assigned
    /// to this chain, in exact authored evaluation order.
    public var tailsAfterEachCollider: [SIMD3<Float>]
    /// World-space tail after the last authored collider, or ``tailBeforeColliders``
    /// when the chain has no authored colliders.
    public var finalTail: SIMD3<Float>
    /// World-space solver output after enhanced contacts, ring corrections and
    /// travel limits. Compare with ``finalTail`` to measure their net correction.
    public var postProtectionTail: SIMD3<Float>
    /// Final head position, including any ring correction to the preceding link.
    public var postProtectionHead: SIMD3<Float>
    /// First-pass contacts in solver order. Sweeps that cannot reach the entry surface
    /// are included even when they leave the tail unchanged.
    public var bodyContacts: [VRMSpringBoneBodyContactTrace]
    /// Absolute link length error in metres using both endpoints after all passes.
    public var finalLengthError: Float {
        abs(simd_distance(postProtectionHead, postProtectionTail) - boneLength)
    }

    public init(
        chainIndex: Int,
        chainName: String? = nil,
        segmentIndex: Int,
        headPosition: SIMD3<Float>,
        boneLength: Float,
        tailBeforeColliders: SIMD3<Float>,
        tailsAfterEachCollider: [SIMD3<Float>],
        finalTail: SIMD3<Float>,
        postProtectionTail: SIMD3<Float>? = nil,
        bodyContacts: [VRMSpringBoneBodyContactTrace] = [],
        postProtectionHead: SIMD3<Float>? = nil
    ) {
        self.chainIndex = chainIndex
        self.chainName = chainName
        self.segmentIndex = segmentIndex
        self.headPosition = headPosition
        self.boneLength = boneLength
        self.tailBeforeColliders = tailBeforeColliders
        self.tailsAfterEachCollider = tailsAfterEachCollider
        self.finalTail = finalTail
        self.postProtectionTail = postProtectionTail ?? finalTail
        self.postProtectionHead = postProtectionHead ?? headPosition
        self.bodyContacts = bodyContacts
    }
}
