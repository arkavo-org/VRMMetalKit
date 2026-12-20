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

/// One controller per crowd. Configure and advance it on the simulation thread.
/// Both callbacks run synchronously outside the animation and model locks.
public final class CrowdReactionController {
    public struct Pair: Hashable, Comparable, Sendable {
        public let first: Int
        public let second: Int

        public init(_ a: Int, _ b: Int) {
            first = min(a, b)
            second = max(a, b)
        }

        public static func < (lhs: Pair, rhs: Pair) -> Bool {
            (lhs.first, lhs.second) < (rhs.first, rhs.second)
        }
    }

    /// One world-space sample for both participants. Normal points away from B towards A.
    /// Depth is signed overlap in metres. Speed is positive on approach, in m/s.
    public struct Contact: Sendable {
        public let pair: Pair
        public let point: SIMD3<Float>
        public let normalForFirst: SIMD3<Float>
        public let depth: Float
        public let closingSpeed: Float

        public init(a: Int, b: Int, point: SIMD3<Float>, normalForA: SIMD3<Float>,
                    depth: Float, closingSpeed: Float) {
            pair = Pair(a, b)
            self.point = point
            normalForFirst = a < b ? normalForA : -normalForA
            self.depth = depth
            self.closingSpeed = closingSpeed
        }
    }

    public enum Phase: Sendable { case began, changed, ended }
    public enum Side: Sendable { case left, right, front, back }

    public struct Event: Sendable {
        public let contactID: Pair
        public let avatarID: Int
        public let phase: Phase
        public let time: Float
        public let point: SIMD3<Float>
        public let normal: SIMD3<Float>
        public let side: Side
        public let depth: Float
        public let closingSpeed: Float
    }

    public struct Mask: Sendable {
        let bones: Set<VRMHumanoidBone>
        public init(_ bones: Set<VRMHumanoidBone>) { self.bones = bones.intersection(Self.allowed) }
        static let allowed: Set<VRMHumanoidBone> = [.leftUpperArm, .rightUpperArm, .leftLowerArm, .rightLowerArm]
        public static let arms = Mask(allowed)
    }

    public enum Reaction {
        case procedural
        case suppressGesture
        /// Supply a clip already retargeted to this participant. Only local arm rotations are read.
        case clip(AnimationClip, mask: Mask = .arms, blendIn: Float = 0.08, blendOut: Float = 0.16)
        /// Supply a dedicated layer. Its rotations are deltas from the current unbraced pose.
        case layer(any AnimationLayer, mask: Mask = .arms, blendIn: Float = 0.08, blendOut: Float = 0.16)
    }

    public var onContact: ((Event) -> Void)?
    public var reactionFor: ((Event) -> Reaction)?

    /// A selection lives for the whole encounter, even while another pair wins.
    final class Selection {
        var event: Event
        let entry: Event
        let reaction: Reaction
        var interrupted = false
        var sampledAt: Float?

        init(event: Event, reaction: Reaction) {
            self.event = event
            entry = event
            self.reaction = reaction
        }

        func outranks(_ other: Selection) -> Bool {
            if entry.closingSpeed != other.entry.closingSpeed {
                return entry.closingSpeed > other.entry.closingSpeed
            }
            return entry.depth > other.entry.depth
        }
    }

    private var contacts: [Pair: [Selection]] = [:]
    private var submitted: (tick: UInt64, contacts: [Contact])?
    private var previousCenters: [Int: SIMD3<Float>] = [:]
    private(set) var time: Float = 0
    private(set) var winners: [Int: Selection] = [:]
    private var gestures: [Int: CrowdArmGesture] = [:]
    var submittedTick: UInt64? { submitted?.tick }

    private var lastTick: UInt64?

    /// Identical ticks render the already composed pose, including the other eye.
    func beginTick(_ simulationTick: UInt64? = nil) -> Bool {
        guard let tick = simulationTick ?? submittedTick else { lastTick = nil; return true }
        if tick == lastTick {
            if let submittedTick, submittedTick <= tick { submitted = nil }
            return false
        }
        if submittedTick != tick { submitted = nil }
        if let lastTick, tick < lastTick {
            let pending = submitted
            reset()
            submitted = pending
        }
        lastTick = tick
        return true
    }

    public init() {}

    /// Override automatic detection for one tick. An empty set ends all contacts.
    /// The first submission for a tick wins. Omit the next submission to resume detection.
    public func submit(contacts: [Contact], tick: UInt64) {
        guard submittedTick != tick else { return }
        submitted = (tick, contacts)
    }

    /// End every pair, restore the last base pose and clear timing on a seek or scene change.
    public func reset() {
        restore()
        for pair in contacts.keys.sorted() { end(pair) }
        gestures.removeAll()
        previousCenters.removeAll()
        winners.removeAll()
        lastTick = nil
        submitted = nil
        time = 0
    }

    func restore() {
        for gesture in gestures.values { gesture.restore() }
    }

    private func end(_ pair: Pair) {
        for selection in contacts.removeValue(forKey: pair) ?? [] {
            let e = selection.event
            onContact?(Event(contactID: pair, avatarID: e.avatarID, phase: .ended, time: time,
                             point: e.point, normal: e.normal, side: e.side, depth: 0, closingSpeed: 0))
        }
    }

    private func side(of normal: SIMD3<Float>, in model: VRMModel) -> Side {
        let index = model.humanoid?.getBoneNode(.hips)
        let hips = index.flatMap { model.nodes.indices.contains($0) ? model.nodes[$0] : nil }
        let basis = (hips ?? model.nodes.first { $0.parent == nil })?.worldMatrix ?? matrix_identity_float4x4
        let local = simd_mul(basis.transpose, SIMD4(-normal, 0))
        if abs(local.x) > abs(local.z) { return local.x > 0 ? .left : .right }
        return local.z >= 0 ? .front : .back
    }

    func advance(models: [Int: VRMModel], dt: Float) {
        let samples: [Contact]
        if let submitted {
            samples = submitted.contacts
            self.submitted = nil
            // A later automatic sample cannot infer speed across a gap in torso observations.
            previousCenters.removeAll(keepingCapacity: true)
        } else {
            samples = detect(models: models, dt: dt)
        }
        var active: [Pair: Contact] = [:]
        for c in samples {
            let pair = c.pair
            guard pair.first != pair.second, models[pair.first] != nil, models[pair.second] != nil,
                  c.depth.isFinite, c.closingSpeed.isFinite, simd_length_squared(c.point).isFinite,
                  simd_length_squared(c.normalForFirst).isFinite,
                  c.depth > (contacts[pair] == nil ? 0.001 : -0.005) else { continue }
            if let other = active[pair], (other.closingSpeed, other.depth) >= (c.closingSpeed, c.depth) { continue }
            active[pair] = c
        }
        for key in contacts.keys.sorted() where active[key] == nil { end(key) }

        var next: [Int: Selection] = [:]
        for pair in active.keys.sorted() {
            guard let c = active[pair] else { continue }
            let n = simd_length_squared(c.normalForFirst) > 1e-10
                ? simd_normalize(c.normalForFirst) : SIMD3<Float>(1, 0, 0)
            let previous = contacts[pair]
            var selections: [Selection] = []
            for (index, id) in [pair.first, pair.second].enumerated() {
                guard let model = models[id] else { continue }
                let normal = index == 0 ? n : -n
                let event = Event(contactID: pair, avatarID: id, phase: previous == nil ? .began : .changed,
                                  time: time, point: c.point, normal: normal, side: side(of: normal, in: model),
                                  depth: max(0, c.depth), closingSpeed: max(0, c.closingSpeed))
                onContact?(event)
                let selection = previous?[index] ?? Selection(event: event, reaction: reactionFor?(event) ?? .procedural)
                selection.event = event
                selections.append(selection)
                if let best = next[id], best.outranks(selection) ||
                    (!selection.outranks(best) && selection !== winners[id]) { continue }
                next[id] = selection
            }
            contacts[pair] = selections
        }
        for (id, winner) in winners where next[id] !== winner { winner.interrupted = true }
        winners = next
        gestures = gestures.filter { models[$0.key] === $0.value.model }
        time += dt
    }

    /// Pass the stepper's balance-driven brace when available. Real-time crowds use the impact.
    func compose(id: Int, model: VRMModel, dt: Float, brace: ArmCounterbalanceLayer? = nil,
                 useImpactBrace: Bool = false) {
        guard winners[id] != nil || gestures[id] != nil || brace != nil else { return }
        let gesture = gestures[id] ?? CrowdArmGesture(model: model)
        gestures[id] = gesture
        gesture.apply(model: model, winner: winners[id], dt: dt, brace: brace, useImpactBrace: useImpactBrace)
        if winners[id] == nil && gesture.isIdle { gestures[id] = nil }
    }

    func didConstrain(id: Int) { gestures[id]?.didConstrain() }

    /// Sweep the torso bounds on X. Keep previous centres even for separated pairs so
    /// entry velocity is available without keeping an all-pairs history.
    private func detect(models: [Int: VRMModel], dt: Float) -> [Contact] {
        var centers: [Int: SIMD3<Float>] = [:]
        var bounds: [(id: Int, capsule: CapsuleCollider, low: Float, high: Float)] = []
        for (id, model) in models {
            guard let c = SpringBoneContactColliderSet.worldTorsoCapsule(model: model) else { continue }
            centers[id] = (c.p0 + c.p1) * 0.5
            bounds.append((id, c, min(c.p0.x, c.p1.x) - c.radius, max(c.p0.x, c.p1.x) + c.radius))
        }
        bounds.sort { ($0.low, $0.id) < ($1.low, $1.id) }
        var samples: [Contact] = []
        for (i, a) in bounds.enumerated() {
            for b in bounds[(i + 1)...] {
                if b.low >= a.high + 0.005 { break }
                let ca = a.capsule, cb = b.capsule
                let points = CrowdContactClamp.closestPoints(ca.p0, ca.p1, cb.p0, cb.p1)
                let offset = points.onA - points.onB
                let distance = simd_length(offset)
                let depth = ca.radius + cb.radius - distance
                guard depth > -0.005 else { continue }
                let n = distance > 1e-6 ? offset / distance : SIMD3<Float>(a.id < b.id ? 1 : -1, 0, 0)
                let point = points.onA - n * (ca.radius - depth * 0.5)
                var speed: Float = 0
                if dt > 0, let pa = previousCenters[a.id], let pb = previousCenters[b.id],
                   let ma = centers[a.id], let mb = centers[b.id] {
                    speed = simd_dot((pa - pb) - (ma - mb), n) / dt
                }
                samples.append(Contact(a: a.id, b: b.id, point: point, normalForA: n,
                                       depth: depth, closingSpeed: speed))
            }
        }
        previousCenters = centers
        return samples
    }
}
