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
/// The default ``pbd`` path runs VRMMetalKit's GPU XPBD fixed-substep solver,
/// preserving existing behavior for production clients.
///
/// Opt into ``vrm1Reference`` for cross-player calibration against UniVRM and
/// three-vrm. It implements the non-normative `VRMC_springBone` 1.0 reference
/// Verlet algorithm directly with each frame's `deltaTime`, center-space
/// inertia `(currentTail - prevTail) * (1 - dragForce)`, world-space
/// directional stiffness `worldBoneAxis * stiffness * deltaTime` and gravity
/// `gravityDir * gravityPower * deltaTime`, length projection before collision
/// and after each colliding collider in exact authored group order, topological
/// parent-before-child evaluation for nested spring chains, and deadzone-free
/// quaternion writeback.
///
/// Non-spec PBD force and crowd extensions — wind forces, `characterVelocity`
/// inertia, and cross-avatar/external colliders (`setExternalColliders`,
/// `joinContactGroup`) — are intentionally not applied in ``vrm1Reference``
/// mode and log a one-time diagnostic warning when set.
public enum VRMSpringBoneIntegrationMode: String, Sendable, Equatable, Codable, CaseIterable {
    /// VRMMetalKit's default GPU XPBD fixed-substep solver.
    case pbd
    /// Explicit `VRMC_springBone` 1.0 reference Verlet integration path.
    case vrm1Reference
}

/// Per-segment diagnostic snapshot captured during a ``VRMSpringBoneIntegrationMode/vrm1Reference``
/// simulation step.
///
/// Records the length-projected world-space tail position of a joint pair
/// (`head -> tail`) immediately before collision resolution and after each
/// authored collider assigned to the chain, in exact `(colliderGroup, collider)`
/// evaluation order.
public struct VRMSpringBoneReferenceSegmentTrace: Sendable, Equatable {
    /// Index of the spring chain in the active layout.
    public var chainIndex: Int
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
    /// Final length-projected world-space tail position after all colliders.
    public var finalTail: SIMD3<Float>

    public init(
        chainIndex: Int,
        segmentIndex: Int,
        headPosition: SIMD3<Float>,
        boneLength: Float,
        tailBeforeColliders: SIMD3<Float>,
        tailsAfterEachCollider: [SIMD3<Float>],
        finalTail: SIMD3<Float>
    ) {
        self.chainIndex = chainIndex
        self.segmentIndex = segmentIndex
        self.headPosition = headPosition
        self.boneLength = boneLength
        self.tailBeforeColliders = tailBeforeColliders
        self.tailsAfterEachCollider = tailsAfterEachCollider
        self.finalTail = finalTail
    }
}
