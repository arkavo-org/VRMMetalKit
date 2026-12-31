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

/// Keeps an avatar's hands outside its own body, clothes and face.
///
/// Gestures authored for one body push the hands of another into its hips, skirt or
/// cheeks. SpringBone moves cloth away from the hands; this controller does the other
/// half and moves the hands away from the body. It is opt-in: nothing in VRMMetalKit
/// runs it unless you call ``apply(to:deltaTime:)``.
///
/// ```swift
/// let handClearance = VRMHandClearanceController()
///
/// // Each frame, once the pose is final and before the renderer steps SpringBone:
/// player.update(deltaTime: dt, model: model)
/// handClearance.apply(to: model, deltaTime: dt)
/// renderer.draw(in: view, ...)
/// ```
///
/// ## How it works
/// The first call measures convex horizontal slices of the torso, hips, thighs and face
/// from the bind pose, including skinned clothing and visible attachments. Hair, tails and
/// other long accessories are left out. After that only the vertices that define each slice
/// are re-skinned per frame, so the outline follows the clothes and their cloth physics.
///
/// The wrist, palm, finger joints and fingertips are tested against that outline. If any is
/// inside, the hand moves out by the shortest horizontal route, ``TwoBoneIKSolver`` bends the
/// arm to match, and the hand keeps its angle. A hand that is already clear is not moved.
///
/// ## Limits
/// - Slices are convex, so a hand resting in a hollow such as an open coat is pushed out to
///   its edge.
/// - The hand moves as one piece; fingers do not bend to rest on a surface.
/// - The forearm and elbow are not tested.
/// - Morph targets that reshape the body are not measured.
///
/// Use one controller per avatar, on the same executor as animation playback.
/// ``apply(to:deltaTime:)`` takes the model lock, so do not call it inside
/// ``VRMModel/withLock(_:)``.
public final class VRMHandClearanceController {

    /// Tuning for ``VRMHandClearanceController``. The defaults favour contact: a margin
    /// around the whole hand makes hands on hips float beside the body.
    public struct Configuration: Sendable, Equatable {
        /// Gap kept in front of each fingertip, as a fraction of avatar height. Applies to
        /// fingertips only. The default is about 5 mm on a 1.6 m avatar.
        public var fingertipMargin: Float
        /// Time constant, in seconds, for moving a hand out of the body.
        public var attackTime: Float
        /// Time constant, in seconds, for giving the hand back to the animation.
        public var releaseTime: Float
        /// Furthest a hand may be moved, as a fraction of arm length.
        public var maximumCorrection: Float

        public init(
            fingertipMargin: Float = 0.003,
            attackTime: Float = 0.03,
            releaseTime: Float = 0.12,
            maximumCorrection: Float = 1
        ) {
            self.fingertipMargin = fingertipMargin
            self.attackTime = attackTime
            self.releaseTime = releaseTime
            self.maximumCorrection = maximumCorrection
        }
    }

    public var configuration: Configuration

    /// Turning this off eases any active correction out over ``Configuration/releaseTime``.
    /// Keep calling ``apply(to:deltaTime:)`` until then.
    public var isEnabled = true

    /// World-space distance the left hand is currently moved from its animated position.
    public private(set) var leftCorrection: SIMD3<Float> = .zero
    /// World-space distance the right hand is currently moved from its animated position.
    public private(set) var rightCorrection: SIMD3<Float> = .zero

    private struct Revisions: Equatable {
        var topology: UInt64
        var visibility: UInt64
        var geometry: UInt64
        var skinLayout: UInt64
        var skinContent: UInt64
    }

    private struct ArmState {
        /// Smoothed correction in the hips' bind frame, so turning the avatar does not lag it.
        var correction = SIMD3<Float>.zero
    }

    /// What this controller wrote last frame. If a node still holds exactly that value, no
    /// animation replaced it and the original comes back first, so corrections never add up.
    private struct Written {
        let node: VRMNode
        let before: simd_quatf
        let after: simd_quatf
    }

    private weak var measuredModel: VRMModel?
    private var measuredRevisions: Revisions?
    private var envelope: HandClearanceEnvelope?
    private var arms = [ArmState(), ArmState()]
    private var written: [Written] = []
    private var armConstraints: [VRMNodeConstraint] = []
    private let constraintSolver = ConstraintSolver()
    private var snapsNextFrame = true

    public init(configuration: Configuration = Configuration()) {
        self.configuration = configuration
    }

    /// Measures `model` now instead of on the first ``apply(to:deltaTime:)``.
    ///
    /// Measuring walks every visible triangle, so call this while loading. It happens again
    /// on its own when attachments, visibility, body masks, geometry or skins change. Call it
    /// yourself after moving an attachment with
    /// ``VRMModel/updateTransform(for:translation:rotation:scale:)``. Active corrections carry over.
    public func measure(_ model: VRMModel) {
        model.withLock { measureLocked(model) }
    }

    /// Forgets the smoothed corrections, for use after a cut or teleport. The next
    /// ``apply(to:deltaTime:)`` places the hands without easing.
    public func reset() {
        arms = [ArmState(), ArmState()]
        snapsNextFrame = true
    }

    /// Moves the hands out of the body in the model's current pose.
    ///
    /// Call once per frame after animation, IK and constraints have been applied and world
    /// transforms are up to date, and before SpringBone runs.
    ///
    /// - Parameters:
    ///   - model: The avatar to correct. Passing a different model measures it first.
    ///   - deltaTime: Seconds since the previous call. Only the correction is smoothed, never
    ///     the animation.
    public func apply(to model: VRMModel, deltaTime: Float) {
        model.withLock { applyLocked(to: model, deltaTime: deltaTime) }
    }

    // MARK: - Private

    private func measureLocked(_ model: VRMModel) {
        if measuredModel !== model {
            written.removeAll()
            reset()
        }
        measuredModel = model
        measuredRevisions = Self.revisions(of: model)
        envelope = HandClearanceEnvelope.measure(model)
        armConstraints = Self.constraints(under: envelope?.hands.compactMap { $0?.upperArm } ?? [], in: model)
    }

    private static func revisions(of model: VRMModel) -> Revisions {
        Revisions(topology: model.topologyRevision, visibility: model.visibilityRevision,
                  geometry: model.geometryRevision, skinLayout: model.skinLayoutRevision,
                  skinContent: model.skinContentRevision)
    }

    private static func constraints(under arms: [VRMNode], in model: VRMModel) -> [VRMNodeConstraint] {
        model.nodeConstraints.filter { constraint in
            guard model.nodes.indices.contains(constraint.targetNode) else { return false }
            var cursor: VRMNode? = model.nodes[constraint.targetNode]
            while let node = cursor {
                if arms.contains(where: { $0 === node }) { return true }
                cursor = node.parent
            }
            return false
        }
    }

    private func applyLocked(to model: VRMModel, deltaTime: Float) {
        if measuredModel !== model || measuredRevisions != Self.revisions(of: model)
            || envelope?.visibility.contains(where: \.isStale) == true {
            measureLocked(model)
        }
        restoreAnimatedPose()
        leftCorrection = .zero
        rightCorrection = .zero
        guard envelope != nil, let hips = envelope?.hips,
              let hipsRotation = HandClearanceEnvelope.rotation(of: hips.node.worldMatrix * hips.inverseBindWorld) else { return }
        guard isEnabled || arms.contains(where: { $0.correction != .zero }) else { return }

        let scale = simd_length((hips.node.worldMatrix * hips.inverseBindWorld).columns.1)
        guard scale > 1e-6, scale.isFinite else { return }
        if isEnabled { envelope?.beginFrame() }
        let hands = envelope?.hands ?? []
        let height = envelope?.avatarHeight ?? 0

        for (side, hand) in hands.enumerated() {
            guard let hand else { continue }
            let target = isEnabled
                ? hipsRotation.inverse.act(exit(for: hand, side: side, scale: scale, hipsRotation: hipsRotation))
                : .zero
            let correction = smooth(arms[side].correction, towards: target, deltaTime: deltaTime,
                                    settled: height * 1e-5)
            arms[side].correction = correction
            guard correction != .zero else { continue }
            let offset = hipsRotation.act(correction) * scale
            let moved = move(hand, by: offset, hipsRotation: hipsRotation)
            if side == 0 { leftCorrection = moved } else { rightCorrection = moved }
        }
        snapsNextFrame = false

        if !written.isEmpty, !armConstraints.isEmpty {
            constraintSolver.solve(constraints: armConstraints, nodes: model.nodes)
            for hand in hands { hand?.upperArm.updateWorldTransform() }
        }
    }

    private func restoreAnimatedPose() {
        guard !written.isEmpty else { return }
        var restored: [VRMNode] = []
        for entry in written where entry.node.rotation.vector == entry.after.vector {
            entry.node.rotation = entry.before
            restored.append(entry.node)
        }
        written.removeAll(keepingCapacity: true)
        for node in restored { node.updateWorldTransform() }
    }

    private func exit(
        for hand: HandClearanceEnvelope.Hand, side: Int, scale: Float, hipsRotation: simd_quatf
    ) -> SIMD3<Float> {
        let margin = max(0, configuration.fingertipMargin) * (envelope?.avatarHeight ?? 0)
        let points = hand.points.map { point in
            let p = point.node.worldMatrix * SIMD4(point.offset, 1)
            return (position: SIMD3(p.x, p.y, p.z), margin: point.isFingertip ? margin : 0)
        }
        let previous = arms[side].correction
        let length = simd_length(previous)
        let preferred = length > 1e-5 ? hipsRotation.act(previous / length) : nil
        let wrist = (hand.hand.worldPosition - hand.upperArm.worldPosition) / scale
        let up = hipsRotation.act(SIMD3(0, 1, 0))
        let reach = max(hand.armLength * 0.998, simd_length(wrist))
        let exit = envelope?.shortestExit(points: points, unitScale: scale, preferred: preferred) { wanted in
            Self.lifted(wanted, wrist: wrist, up: up, reach: reach)
        } ?? .zero
        let limit = hand.armLength * max(0, configuration.maximumCorrection)
        let distance = simd_length(exit)
        return distance > limit ? exit * (limit / distance) : exit
    }

    /// Raises or lowers `translation` until the wrist is within `reach` of the shoulder,
    /// leaving its horizontal part alone where the arm is long enough.
    private static func lifted(
        _ translation: SIMD3<Float>, wrist: SIMD3<Float>, up: SIMD3<Float>, reach: Float
    ) -> SIMD3<Float> {
        let target = wrist + translation
        guard simd_length(target) > reach else { return translation }
        let height = simd_dot(target, up)
        let outward = target - up * height
        let distance = simd_length(outward)
        guard distance < reach else { return target * (reach / simd_length(target)) - wrist }
        let limit = (reach * reach - distance * distance).squareRoot()
        return outward + up * (height < 0 ? -limit : limit) - wrist
    }

    private func smooth(
        _ current: SIMD3<Float>, towards target: SIMD3<Float>, deltaTime: Float, settled: Float
    ) -> SIMD3<Float> {
        if snapsNextFrame { return target }
        let isGrowing = simd_length_squared(target) >= simd_length_squared(current)
        let time = isGrowing ? configuration.attackTime : configuration.releaseTime
        let blend = time > 1e-5 ? 1 - exp(-max(0, deltaTime) / time) : 1
        let next = current + (target - current) * blend
        return simd_distance(next, target) < settled ? target : next
    }

    /// Bends the arm so the hand lands `offset` away, keeping the hand's own orientation.
    private func move(
        _ hand: HandClearanceEnvelope.Hand, by offset: SIMD3<Float>, hipsRotation: simd_quatf
    ) -> SIMD3<Float> {
        let shoulder = hand.upperArm.worldPosition
        let elbow = hand.lowerArm.worldPosition
        let wrist = hand.hand.worldPosition
        let target = wrist + offset
        guard let upperRotation = HandClearanceEnvelope.rotation(of: hand.upperArm.worldMatrix),
              let lowerRotation = HandClearanceEnvelope.rotation(of: hand.lowerArm.worldMatrix),
              let handRotation = HandClearanceEnvelope.rotation(of: hand.hand.worldMatrix),
              let solution = TwoBoneIKSolver.solve(
                rootPos: shoulder, midPos: elbow, endPos: wrist, targetPos: target,
                poleVector: elbowDirection(shoulder: shoulder, elbow: elbow, wrist: wrist, hipsRotation: hipsRotation),
                rootWorldRotation: upperRotation, midWorldRotation: lowerRotation) else { return .zero }

        let before = [hand.upperArm, hand.lowerArm, hand.hand].map { ($0, $0.rotation) }
        hand.upperArm.rotation = simd_normalize(hand.upperArm.rotation * solution.rootRotation)
        hand.lowerArm.rotation = simd_normalize(hand.lowerArm.rotation * solution.midRotation)
        hand.upperArm.updateWorldTransform()

        // The solver leaves aims under about 0.8 degrees alone, which is several millimetres
        // at the hand. Finish the swing exactly.
        let reached = hand.hand.worldPosition - shoulder
        let wanted = target - shoulder
        if simd_length(reached) > 1e-6, simd_length(wanted) > 1e-6,
           let swung = HandClearanceEnvelope.rotation(of: hand.upperArm.worldMatrix) {
            let swing = simd_quatf(from: simd_normalize(reached), to: simd_normalize(wanted))
            if swing.vector.x.isFinite {
                hand.upperArm.rotation = simd_normalize(hand.upperArm.rotation * (swung.inverse * swing * swung))
                hand.upperArm.updateWorldTransform()
            }
        }
        if let turned = HandClearanceEnvelope.rotation(of: hand.hand.worldMatrix) {
            hand.hand.rotation = simd_normalize(hand.hand.rotation * (turned.inverse * handRotation))
            hand.hand.updateWorldTransform()
        }
        for (node, rotation) in before {
            written.append(Written(node: node, before: rotation, after: node.rotation))
        }
        return hand.hand.worldPosition - wrist
    }

    /// Keeps the elbow where the animation put it. A straight arm has no bend to keep, so it
    /// folds backwards.
    private func elbowDirection(
        shoulder: SIMD3<Float>, elbow: SIMD3<Float>, wrist: SIMD3<Float>, hipsRotation: simd_quatf
    ) -> SIMD3<Float> {
        let length = simd_distance(shoulder, elbow) + simd_distance(elbow, wrist)
        let along = wrist - shoulder
        let line = simd_length(along) > 1e-6 ? simd_normalize(along) : SIMD3<Float>(0, -1, 0)
        let bend = (elbow - shoulder) - line * simd_dot(elbow - shoulder, line)
        let straightness = max(0, 1 - simd_length(bend) / max(length * 0.04, 1e-6))
        let direction = bend + backward(hipsRotation) * (straightness * length * 0.04)
        return simd_length(direction) > 1e-6 ? simd_normalize(direction) : backward(hipsRotation)
    }

    private func backward(_ hipsRotation: simd_quatf) -> SIMD3<Float> {
        guard let envelope, let left = envelope.hands[0], let right = envelope.hands[1] else {
            return hipsRotation.act(SIMD3(0, 0, -1))
        }
        let lateral = left.upperArm.worldPosition - right.upperArm.worldPosition
        let forward = simd_cross(lateral, hipsRotation.act(SIMD3(0, 1, 0)))
        return simd_length(forward) > 1e-6 ? -simd_normalize(forward) : hipsRotation.act(SIMD3(0, 0, -1))
    }
}
