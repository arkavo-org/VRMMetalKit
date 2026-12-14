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

/// Coordinates cross-avatar spring-bone contact across independently-stateful
/// `SpringBoneComputeSystem`s (design §2.1, §3). Owns ONLY membership and the
/// snapshot->inject ordering; holds NO per-model simulation state. Each system
/// remains the sole owner of its own mirror.
///
/// Usage per frame (option (b), one-frame-lagged): after ALL participants'
/// last-frame render commits, call `exchange()` once, then run each
/// participant's `update()`/render as usual.
public final class SpringBoneContactGroup {
    private struct Member {
        let system: SpringBoneComputeSystem
        var model: VRMModel
        var armResponseEnabled: () -> Bool
        /// Per-source firmness (subsystem 4): how firmly THIS avatar's body
        /// pushes others' spring bones. 1.0 = full (default), 0.0 = ghost.
        var responseScale: Float = 1.0
    }
    private var members: [Member] = []

    public init() {}

    /// Adds a participant. Re-joining with a system that is already a member
    /// REPLACES its model in place (keeping its `responseScale`) instead of
    /// appending a duplicate: `VRMRenderer.springBoneComputeSystem` is created
    /// once per renderer and reused across `loadModel`, and the documented usage
    /// is "call `joinContactGroup` after `loadModel`", so a model reload re-joins
    /// the same system. A duplicate entry would keep injecting the OLD model's
    /// colliders into partners (ghost) and, since `nearestPartnerIndices` only
    /// excludes the receiver's own index, would become the system's own nearest
    /// partner (self-collision).
    ///
    /// Not `public`: `SpringBoneComputeSystem` is package-internal, so this
    /// method's access level follows its parameter type (Swift requires a
    /// public method's signature to be built only from public types).
    func add(system: SpringBoneComputeSystem, model: VRMModel, armResponseEnabled: @escaping () -> Bool = { false }) {
        if let existing = members.firstIndex(where: { $0.system === system }) {
            members[existing].model = model
            members[existing].armResponseEnabled = armResponseEnabled
            return
        }
        members.append(Member(system: system, model: model, armResponseEnabled: armResponseEnabled))
    }

    /// Not `public`: see `add(system:model:)`. Clears the departing system's
    /// injected foreign colliders (`setForeignColliders` docs: "a departed
    /// partner leaves no ghost") — `exchange()` never revisits a removed
    /// member, so without this the last-injected tail would persist
    /// indefinitely. Every removal path goes through here, so this is the
    /// coordinator's contract, not the caller's (design §4.1, §8.1).
    func remove(system: SpringBoneComputeSystem) {
        members.removeAll { $0.system === system }
        system.setForeignColliders(ForeignColliderSnapshot())
    }

    /// Sets how firmly `system`'s avatar body pushes OTHER participants' spring
    /// bones (subsystem 4, per-source): 1.0 = full (default), 0.5 = gentle,
    /// 0.0 = ghost. Not `public` (takes the internal system); app code calls it
    /// through `VRMRenderer.setContactResponseScale(_:in:)`.
    func setResponseScale(_ scale: Float, for system: SpringBoneComputeSystem) {
        for i in members.indices where members[i].system === system {
            members[i].responseScale = max(0, min(scale, 1))
        }
    }

    /// Phase 1 (snapshot all) + Phase 2 (inject union-minus-self). Precondition
    /// (design §3.2): call after ALL participants' node transforms are in their
    /// last-frame-committed state — the caller sequences this after every
    /// participant's render commit, not merely after "a" commit.
    public func exchange() {
        // Phase 1: pure snapshots, no integrate, no mirror mutation.
        let snapshots = members.map { $0.system.contactColliderSnapshot(model: $0.model) }
        let positions = snapshots.map { Self.centroid(of: $0) }
        // A participant with an empty snapshot (e.g. no humanoid → no torso/arm/head
        // colliders) has no meaningful body position: its centroid falls back to the
        // origin. Exclude such participants from partner SELECTION so they can't sort
        // in at the origin and displace a genuinely nearby partner from the fixed-K
        // slot set (they inject nothing anyway). They still RECEIVE contact below.
        let empty = snapshots.map { $0.spheres.isEmpty && $0.capsules.isEmpty }
        let k = VRMConstants.Physics.maxContactPartners
        let partners = members.indices.map {
            Self.nearestPartnerIndices(positions: positions, for: $0, count: k, excludingEmpty: empty)
        }
        // Solve from the same unmodified poses for every participant, then
        // publish matching arm volumes. No partner history or swept contacts.
        let torsos = members.map { $0.system.contactTorsoCapsule(model: $0.model) }
        let arms = members.enumerated().map { i, member -> [PeerArmContact] in
            guard member.armResponseEnabled(), member.system.hasForeignColliderGroup else { return [] }
            return PeerArmContact.solve(model: member.model, peers: partners[i].compactMap { j in
                torsos[j].map { ($0, members[j].responseScale) }
            })
        }
        let posed = members.enumerated().map { i, member in
            arms[i].isEmpty ? snapshots[i] : member.system.contactColliderSnapshot(model: member.model, arms: arms[i])
        }

        // Phase 2: NEAREST-K union-minus-self per participant, then inject.
        // Nearest-K is physically motivated, not just a memory bound: an avatar
        // only contacts nearby neighbours, so keeping the closest K partners is
        // both correct physics (you don't collide with someone across the room)
        // and a bounded-memory guarantee — the union fits the fixed reserved tail
        // for ANY crowd size. When capped it drops the FARTHEST partners, never an
        // arbitrary tail.
        for (i, member) in members.enumerated() {
            var spheres: [SphereCollider] = []
            var capsules: [CapsuleCollider] = []
            for j in partners[i] {
                // Tag each partner's colliders with THAT partner's firmness
                // (per-source), so avatar i yields to a gentle partner softly and
                // a firm partner firmly (subsystem 4).
                let scale = members[j].responseScale
                spheres.append(contentsOf: posed[j].spheres.map { var s = $0; s.responseScale = scale; return s })
                capsules.append(contentsOf: posed[j].capsules.map { var c = $0; c.responseScale = scale; return c })
            }
            member.system.setForeignColliders(ForeignColliderSnapshot(spheres: spheres, capsules: capsules), arms: arms[i])
        }
    }

    /// Indices of the `count` members nearest to member `i` (excluding `i`),
    /// ranked by centroid distance (nearest first). Pure and testable — the
    /// nearest-K partner selection that makes cross-avatar contact correct and
    /// bounded for arbitrary crowd sizes.
    ///
    /// `emptyMask`, when non-empty, marks participants whose contact snapshot is
    /// empty; those indices are excluded from candidacy so an origin-defaulted
    /// empty participant can't displace a real nearby partner from the fixed-K set.
    /// Defaults to no exclusion.
    static func nearestPartnerIndices(positions: [SIMD3<Float>], for i: Int, count: Int,
                                      excludingEmpty emptyMask: [Bool] = []) -> ArraySlice<Int> {
        let others = (0..<positions.count).filter { $0 != i && (emptyMask.isEmpty || !emptyMask[$0]) }
        let sorted = others.sorted {
            simd_distance_squared(positions[i], positions[$0]) < simd_distance_squared(positions[i], positions[$1])
        }
        return sorted.prefix(count)
    }

    /// Centroid of a contact snapshot (sphere centres + capsule midpoints), used
    /// to rank partner proximity. Returns the origin for an empty snapshot.
    static func centroid(of snap: ForeignColliderSnapshot) -> SIMD3<Float> {
        var sum = SIMD3<Float>(0, 0, 0)
        var n = 0
        for s in snap.spheres { sum += s.center; n += 1 }
        for c in snap.capsules { sum += (c.p0 + c.p1) * 0.5; n += 1 }
        return n > 0 ? sum / Float(n) : sum
    }
}

/// A fitted sleeve can be entirely skinned to the arm, with no cloth springs
/// to displace. Draw a hanging arm toward its side as the hand approaches
/// another body. The shoulder is the pivot, so limb lengths stay constant.
struct PeerArmContact {
    let upper, lower, hand: Int
    let shoulder, elbow: SIMD3<Float>
    let lift, swing: simd_quatf

    private static func swing(from start: SIMD3<Float>, to target: SIMD3<Float>,
                              weight: Float, limit: Float) -> simd_quatf {
        let turn = simd_quatf(from: start, to: simd_normalize(target))
        let fraction = min(1, limit / max(1e-5, turn.angle))
        return simd_slerp(simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), turn, weight * fraction)
    }

    static func solve(model: VRMModel, peers: [(CapsuleCollider, Float)]) -> [Self] {
        guard !peers.isEmpty, let rig = model.humanoid else { return [] }
        func node(_ bone: VRMHumanoidBone) -> VRMNode? {
            rig.getBoneNode(bone).flatMap { model.nodes[safe: $0] }
        }
        guard let hips = node(.hips), let neck = node(.neck) ?? node(.head),
              let left = node(.leftUpperArm), let right = node(.rightUpperArm) else { return [] }
        guard simd_distance_squared(neck.worldPosition, hips.worldPosition) > 1e-8,
              simd_distance_squared(left.worldPosition, right.worldPosition) > 1e-8 else { return [] }
        let up = simd_normalize(neck.worldPosition - hips.worldPosition)
        let lateral = simd_normalize(left.worldPosition - right.worldPosition)
        return SpringBoneContactColliderSet.arms.compactMap { arm in
            guard let shoulder = node(arm.upper), let elbow = node(arm.lower),
                  let wrist = node(arm.hand),
                  let palm = SpringBoneContactColliderSet.handCapsule(arm, model: model) else { return nil }
            let pivot = shoulder.worldPosition
            let length = simd_distance(palm.p0, elbow.worldPosition)
            let tip = palm.p1
            let outward = arm.upper == .leftUpperArm ? lateral : -lateral
            let reach = simd_dot(tip - pivot, outward)
            let drop = simd_dot(pivot - tip, up)
            // Keep raised gestures and arms already against the body intact.
            guard drop > length, reach > length * 0.2,
                  simd_distance_squared(elbow.worldPosition, pivot) > 1e-8,
                  simd_distance_squared(tip, elbow.worldPosition) > 1e-8 else { return nil }
            // Measure approach in forearm lengths from the torso to avoid
            // switching the response on and off with each walking arm swing.
            var weight: Float = 0
            for (body, scale) in peers where scale > 0 {
                let lateralGap = simd_dot(body.p0 - hips.worldPosition, outward)
                guard lateralGap > 0 else { continue }
                let gap = CrowdContactClamp.segmentDistance(hips.worldPosition, pivot, body.p0, body.p1) - body.radius
                let t = simd_clamp((length * 2.95 - gap) / (length * 1.35), 0, 1)
                let side = simd_clamp(lateralGap / length, 0, 1)
                weight = max(weight, scale * t * t * (3 - 2 * t) * side)
            }
            let forward = simd_cross(lateral, up)
            guard weight > 0, simd_length_squared(forward) > 1e-6 else { return nil }
            let blend = weight * simd_clamp((reach / length - 0.20) / 0.55, 0, 1)
            // Keep the elbow outside the ribs and bring the hand in front
            // of the wearer. Cap the shoulder and elbow swings in radians.
            func proposed(_ weight: Float) -> Self {
                let lift = swing(from: simd_normalize(elbow.worldPosition - pivot),
                                 to: forward * 0.45 - up + outward * 0.30, weight: weight, limit: 0.65)
                let flex = swing(from: lift.act(simd_normalize(tip - elbow.worldPosition)),
                                 to: forward - up * 0.26 - outward * 0.45, weight: weight, limit: 1.30)
                return Self(upper: shoulder.index, lower: elbow.index, hand: wrist.index,
                            shoulder: pivot, elbow: elbow.worldPosition, lift: lift, swing: flex)
            }
            // A forward tuck can put the hand inside a diagonal neighbour.
            // Compare discrete poses against every active torso. Keep the
            // original pose as the fallback if no safer rotation fits.
            func fits(_ pose: Self) -> Bool {
                let start = pose.transform(palm.p0, node: pose.hand)
                let end = pose.transform(palm.p1, node: pose.hand)
                for (body, scale) in peers where scale > 0 {
                    let gap = CrowdContactClamp.segmentDistance(start, end, body.p0, body.p1)
                    guard gap < palm.radius + body.radius else { continue }
                    if gap < CrowdContactClamp.segmentDistance(palm.p0, palm.p1, body.p0, body.p1) {
                        return false
                    }
                }
                return true
            }
            let full = proposed(blend)
            if fits(full) { return full }
            var safe: Self?
            var low: Float = 0
            var high = blend
            for _ in 0..<8 {
                let mid = (low + high) * 0.5
                let candidate = proposed(mid)
                if fits(candidate) {
                    safe = candidate
                    low = mid
                } else {
                    high = mid
                }
            }
            return safe
        }
    }

    func transform(_ point: SIMD3<Float>, node: Int) -> SIMD3<Float> {
        let lifted = shoulder + lift.act(point - shoulder)
        guard node != upper else { return lifted }
        let pivot = shoulder + lift.act(elbow - shoulder)
        return pivot + swing.act(lifted - pivot)
    }
}
