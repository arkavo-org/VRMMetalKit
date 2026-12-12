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

/// A pose expressed as offsets from the bind pose, independent of one model's node layout.
public struct VRMReviewPose: Sendable, Equatable, Codable {
    /// Rotation per humanoid bone (`VRMHumanoidBone.rawValue`) about the avatar's axes at
    /// bind pose, as quaternion `xyzw`: +X toward the avatar's left, +Y up, +Z forward.
    public var rotations: [String: SIMD4<Float>] = [:]
    /// Hips offset in metres, in the same axes.
    public var rootTranslation: SIMD3<Float> = .zero
    /// Expression weights by preset raw value or custom name. Others are zero.
    public var expressions: [String: Float] = [:]
    /// Gaze yaw (toward the avatar's left) and pitch (up), degrees.
    public var gaze: SIMD2<Float> = .zero

    public init() {}

    public mutating func rotate(_ bone: VRMHumanoidBone, degrees: Float, axis: SIMD3<Float>) {
        let previous = rotations[bone.rawValue].map { simd_quatf(vector: $0) } ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        rotations[bone.rawValue] = (simd_quatf(angle: degrees * .pi / 180, axis: simd_normalize(axis)) * previous).vector
    }

    /// Arms lowered from the T-pose to the avatar's sides.
    public static let relaxed: VRMReviewPose = {
        var pose = VRMReviewPose()
        pose.rotate(.leftUpperArm, degrees: -70, axis: [0, 0, 1])
        pose.rotate(.rightUpperArm, degrees: 70, axis: [0, 0, 1])
        return pose
    }()
}

/// A named, repeatable motion: the same time always gives the same pose.
public struct VRMReviewMotion: Sendable {
    public let name: String
    /// Seconds.
    public let duration: Double
    public let pose: @Sendable (Double) -> VRMReviewPose

    public init(name: String, duration: Double, pose: @escaping @Sendable (Double) -> VRMReviewPose) {
        self.name = name
        self.duration = duration
        self.pose = pose
    }

    /// 0 at the ends of `period`, 1 in its middle, smooth throughout.
    private static func pulse(_ time: Double, period: Double) -> Float {
        Float(0.5 - 0.5 * cos(2 * .pi * time / period))
    }

    public static let stillness = VRMReviewMotion(name: "stillness", duration: 2) { _ in .relaxed }

    public static let blink = VRMReviewMotion(name: "blink", duration: 2) { time in
        var pose = VRMReviewPose.relaxed
        let phase = time.truncatingRemainder(dividingBy: 1)
        pose.expressions["blink"] = phase < 0.2 ? pulse(phase, period: 0.2) : 0
        return pose
    }

    public static let speech = VRMReviewMotion(name: "speech", duration: 2.5) { time in
        var pose = VRMReviewPose.relaxed
        let visemes = ["aa", "ih", "ou", "ee", "oh"]
        let phase = time.truncatingRemainder(dividingBy: 0.25)
        pose.expressions[visemes[Int(time / 0.25) % visemes.count]] = 0.8 * pulse(phase, period: 0.25)
        pose.rotate(.head, degrees: 4 * Float(sin(2 * .pi * time / 1.25)), axis: [1, 0, 0])
        return pose
    }

    public static let gaze = VRMReviewMotion(name: "gaze", duration: 2) { time in
        var pose = VRMReviewPose.relaxed
        pose.gaze = [12 * Float(sin(2 * .pi * time / 2)), 6 * Float(sin(2 * .pi * time))]
        return pose
    }

    /// Head to 60° on each side, shared between neck and head.
    public static let headTurn = VRMReviewMotion(name: "head-turn", duration: 4) { time in
        var pose = VRMReviewPose.relaxed
        let degrees = 60 * Float(sin(2 * .pi * time / 2) * min(time / 0.5, 1))
        pose.rotate(.neck, degrees: degrees * 0.4, axis: [0, 1, 0])
        pose.rotate(.head, degrees: degrees * 0.6, axis: [0, 1, 0])
        return pose
    }

    /// Crouch, 0.35 m ballistic hop, landing.
    public static let jump = VRMReviewMotion(name: "jump", duration: 2) { time in
        var pose = VRMReviewPose.relaxed
        let takeoff = 0.5, gravity = 9.81, height = 0.35
        let airtime = 2 * (2 * height / gravity).squareRoot()
        var crouch: Float = 0
        if time < takeoff {
            crouch = pulse(time, period: takeoff)
        } else if time < takeoff + airtime {
            let t = time - takeoff
            pose.rootTranslation.y = Float(gravity * airtime / 2 * t - gravity / 2 * t * t)
        } else if time < takeoff + airtime + 0.5 {
            crouch = pulse(time - takeoff - airtime, period: 0.5)
        }
        pose.rootTranslation.y -= 0.12 * crouch
        for side in [(VRMHumanoidBone.leftUpperLeg, VRMHumanoidBone.leftLowerLeg), (.rightUpperLeg, .rightLowerLeg)] {
            pose.rotate(side.0, degrees: -35 * crouch, axis: [1, 0, 0])
            pose.rotate(side.1, degrees: 70 * crouch, axis: [1, 0, 0])
        }
        return pose
    }

    /// Arms from the sides to 60° above horizontal and back.
    public static let raisedArms = VRMReviewMotion(name: "raised-arms", duration: 3) { time in
        var pose = VRMReviewPose()
        let degrees = -70 + 130 * pulse(time, period: 3)
        pose.rotate(.leftUpperArm, degrees: degrees, axis: [0, 0, 1])
        pose.rotate(.rightUpperArm, degrees: -degrees, axis: [0, 0, 1])
        return pose
    }

    /// The motions every avatar is reviewed with.
    public static let standard: [VRMReviewMotion] = [
        stillness, blink, speech, gaze, headTurn, jump, raisedArms,
    ]
}

extension VRMReviewPose {
    /// Writes the whole pose to `model`: every node returns to bind pose, then the offsets
    /// are applied. Expression weights go to `controller`.
    func apply(to model: VRMModel, expressions controller: VRMExpressionController?) {
        model.withLock {
            for node in model.nodes {
                node.translation = node.initialTranslation
                node.rotation = node.initialRotation
                node.scale = node.initialScale
                node.updateLocalMatrix()
            }
            // VRM 0.x avatars face -Z, so the avatar's axes are turned half way round.
            let turn = model.specVersion == .v0_0
                ? simd_quatf(angle: .pi, axis: [0, 1, 0]) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            func rotate(_ bone: VRMHumanoidBone, by offset: simd_quatf) {
                guard let index = model.humanoid?.getBoneNode(bone), let node = model.nodes[safe: index] else { return }
                let bind = Self.bindWorldRotation(node)
                let world = turn * offset * turn.inverse
                node.rotation = simd_normalize(node.rotation * (bind.inverse * world * bind))
                node.updateLocalMatrix()
            }
            for (name, vector) in rotations {
                if let bone = VRMHumanoidBone(rawValue: name) { rotate(bone, by: simd_quatf(vector: vector)) }
            }
            if gaze != .zero, model.lookAt?.type != .expression {
                let offset = simd_quatf(angle: gaze.x * .pi / 180, axis: [0, 1, 0])
                    * simd_quatf(angle: -gaze.y * .pi / 180, axis: [1, 0, 0])
                rotate(.leftEye, by: offset)
                rotate(.rightEye, by: offset)
            }
            if let index = model.humanoid?.getBoneNode(.hips), let node = model.nodes[safe: index] {
                let parent = node.parent.map(Self.bindWorldRotation) ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                node.translation += parent.inverse.act(turn.act(rootTranslation))
                node.updateLocalMatrix()
            }
            for node in model.nodes where node.parent == nil { node.updateWorldTransform() }
        }
        guard let controller else { return }
        var weights = expressions
        if model.lookAt?.type == .expression {
            weights["lookLeft"] = max(gaze.x, 0) / 30
            weights["lookRight"] = max(-gaze.x, 0) / 30
            weights["lookUp"] = max(gaze.y, 0) / 30
            weights["lookDown"] = max(-gaze.y, 0) / 30
        }
        for preset in VRMExpressionPreset.allCases {
            controller.setExpressionWeight(preset, weight: weights.removeValue(forKey: preset.rawValue) ?? 0)
        }
        controller.setCustomExpressionWeights(
            controller.assignedWeights.custom.mapValues { _ in 0 }.merging(weights) { _, new in new })
    }

    private static func bindWorldRotation(_ node: VRMNode) -> simd_quatf {
        var rotation = node.initialRotation
        var current = node.parent
        while let parent = current {
            rotation = parent.initialRotation * rotation
            current = parent.parent
        }
        return simd_normalize(rotation)
    }
}
