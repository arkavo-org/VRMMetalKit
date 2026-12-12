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

/// Drives dedicated controls upstream of spring chains. Use one instance per
/// avatar, on the same executor as animation playback. Rebind after rig edits.
public final class VRMAppendageController {
    public enum State: String, CaseIterable, Sendable, Codable {
        case idle, curious, happy, angry, sad, surprised, listening, thinking, mischievous, flirtatious, cute
    }

    public enum Part: String, CaseIterable, Sendable, Codable {
        case leftEar, rightEar, tail, tailLift, tailRoll, tailBend, tailTip
    }

    /// A named control, its maximum angular excursion and the orientation
    /// mapping canonical axes (+Y up, +Z forward) into the node's bind space.
    public struct Control: Sendable {
        public let name: String
        public let limitDegrees: Float
        public let basis: simd_quatf

        public init(_ name: String, limitDegrees: Float = 40,
                    basis: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)) {
            self.name = name
            self.limitDegrees = limitDegrees
            self.basis = basis
        }
    }

    public enum BindingError: LocalizedError, Equatable {
        public enum Owner: String, Sendable {
            case humanoid = "VRMC_vrm"
            case constraint = "VRMC_node_constraint"
            case springBone = "VRMC_springBone"
        }

        case empty, incompleteTail, invalidControl(String), missing(String), ambiguous(String)
        case reserved(String, node: Int, owner: Owner)

        public var errorDescription: String? {
            let problem: String
            let suggestion: String
            var specification = "VRMC_vrm"
            switch self {
            case .empty:
                problem = "No appendage controls were supplied."
                suggestion = "Map at least one ear or tail part to a named node."
            case .incompleteTail:
                problem = "The articulated tail mapping is incomplete."
                suggestion = "Map all five tail controls or omit tailLift, tailRoll and tailBend."
            case .invalidControl(let name):
                problem = "Invalid appendage control '\(name)'."
                suggestion = "Use a nonempty name, a finite nonzero orientation and a limit from 0° to 180°."
            case .missing(let name):
                problem = "No node named '\(name)' exists in the model."
                suggestion = "Use the exact glTF node name from the host model."
            case .ambiguous(let name):
                problem = "The node name '\(name)' is ambiguous or used by multiple parts."
                suggestion = "Give each control a unique node name and bind it to only one part."
            case .reserved(let name, let node, let owner):
                specification = owner.rawValue
                let role: String
                switch owner {
                case .humanoid:
                    role = "humanoid bone"
                    suggestion = "Bind a separate control under the head or hips."
                case .constraint:
                    role = "constraint target"
                    suggestion = "Bind a separate control that no node constraint drives."
                case .springBone:
                    role = "spring joint"
                    suggestion = "Bind a separate control above the spring chain and parent the chain to it."
                }
                problem = "Node '\(name)' (index \(node)) is already a \(specification) \(role)."
            }
            return """
            [VRMAppendageController] \(problem)
            Where: VRMAppendageController.init(model:controls:seed:)
            Suggestion: \(suggestion)
            Spec: https://github.com/vrm-c/vrm-specification/blob/master/specification/\(specification)-1.0/README.md
            """
        }
    }

    private struct Binding {
        let part: Part
        let segment: VRMTailGesture.Segment?
        let node: VRMNode
        let rest: simd_quatf
        let basis: simd_quatf
        let limit: Float
        var angles = SIMD3<Float>.zero
        var start = SIMD3<Float>.zero
    }

    private var bindings: [Binding] = []
    private let seed: UInt64
    private var gesture: VRMTailGesture
    private var current: State?
    private var elapsed: Double = 0
    private var direction: Float = 0

    /// Resolve the mapping once. Partial rigs are supported. Never take
    /// ownership of humanoid, constraint target or SpringBone joint rotations.
    /// Supply a seed to reproduce the timing and amplitude variations across runs.
    /// The five-control mapping uses a proximal-to-distal sequence starting
    /// at the base of the flexible section. A base/tip pair also works.
    public init(model: VRMModel, controls: [Part: Control],
                seed: UInt64 = UInt64.random(in: .min ... .max)) throws {
        self.seed = seed
        gesture = VRMTailGesture(seed: seed)
        let segments: [Part] = [.tail, .tailLift, .tailRoll, .tailBend, .tailTip]
        let articulated = segments[1...3].contains { controls[$0] != nil }
        if articulated && !segments.allSatisfy({ controls[$0] != nil }) {
            throw BindingError.incompleteTail
        }
        guard !controls.isEmpty else { throw BindingError.empty }
        var reserved: [Int: BindingError.Owner] = [:]
        if let humanoid = model.humanoid {
            for bone in humanoid.humanBones.values { reserved[bone.node] = .humanoid }
        }
        for constraint in model.nodeConstraints { reserved[constraint.targetNode] = .constraint }
        for spring in model.springBone?.springs ?? [] {
            for joint in spring.joints { reserved[joint.node] = .springBone }
        }
        var used = Set<String>()
        for part in Part.allCases {
            guard let control = controls[part] else { continue }
            let name = control.name
            let length = simd_length(control.basis.vector)
            guard !name.isEmpty, (0...180).contains(control.limitDegrees),
                  length.isFinite, length > 1e-6 else { throw BindingError.invalidControl(name) }
            let matches = model.nodes.indices.filter { model.nodes[$0].name == name }
            guard let index = matches.first else { throw BindingError.missing(name) }
            guard matches.count == 1, used.insert(name).inserted else { throw BindingError.ambiguous(name) }
            if let owner = reserved[index] {
                throw BindingError.reserved(name, node: index, owner: owner)
            }
            let node = model.nodes[index]
            let segment = segments.firstIndex(of: part).map { index in
                articulated ? VRMTailGesture.Segment.chain[index] : (part == .tail ? .base : .tip)
            }
            bindings.append(Binding(part: part, segment: segment, node: node, rest: node.initialRotation,
                                    basis: control.basis.normalized, limit: control.limitDegrees))
        }
    }

    /// Apply after the body pose and before updating world transforms and
    /// simulating springs. Seconds beyond the first in a single step are
    /// discarded after a pause. Speaker direction ranges from
    /// -1 (avatar right) to +1 (avatar left). Intensity ranges from 0 to 1.
    public func update(state: State, deltaTime: TimeInterval, intensity: Float = 1,
                       speakerDirection: Float = 0) {
        guard deltaTime.isFinite, deltaTime >= 0, intensity.isFinite, speakerDirection.isFinite else { return }
        if state != current {
            for i in bindings.indices { bindings[i].start = bindings[i].angles }
            gesture.begin()
            current = state
            elapsed = 0
        }
        elapsed += min(deltaTime, 1)
        gesture.advance(state, by: min(deltaTime, 1))
        let duration: Double = state == .surprised ? 0.09 : 0.28
        let x = min(1, Float(elapsed / duration))
        let blend = x * x * (3 - 2 * x)
        let strength = min(1, max(0, intensity))
        let requested = min(1, max(-1, speakerDirection))
        // Smooth speaker changes independently of the gesture transition.
        direction += (requested - direction) * Float(1 - exp(-deltaTime * 14))
        for i in bindings.indices {
            let binding = bindings[i]
            let target: SIMD3<Float>
            if let segment = binding.segment {
                switch state {
                case .idle, .flirtatious, .cute:
                    target = gesture.sample(state, segment: segment) * strength
                default:
                    let sweep = Self.sample(state, .tail, Float(elapsed), direction)
                    let hook = Self.sample(state, .tailTip, Float(elapsed), direction)
                    target = (sweep * segment.sweep + hook * segment.curl) * strength
                }
            } else {
                target = Self.sample(state, binding.part, Float(elapsed), direction) * strength
            }
            let angles = binding.start + (target - binding.start) * blend
            let magnitude = simd_length(angles)
            let limited = angles * min(1, binding.limit / max(magnitude, 1e-6))
            bindings[i].angles = limited
            var rotation = binding.rest
            if magnitude > 1e-6 && binding.limit > 0 {
                let axis = binding.basis.act(angles / magnitude)
                rotation = binding.rest * simd_quatf(angle: min(binding.limit, magnitude) * .pi / 180, axis: axis)
            }
            binding.node.rotation = rotation
            binding.node.updateLocalMatrix()
        }
    }

    /// Restore captured bind rotations and restart the next gesture from rest.
    public func reset() {
        gesture = VRMTailGesture(seed: seed)
        current = nil
        direction = 0
        elapsed = 0
        for i in bindings.indices {
            bindings[i].angles = .zero
            bindings[i].node.rotation = bindings[i].rest
            bindings[i].node.updateLocalMatrix()
        }
    }

    private static func sample(_ state: State, _ part: Part, _ t: Float, _ direction: Float) -> SIMD3<Float> {
        let side: Float = part == .leftEar ? 1 : -1
        let ear = part == .leftEar || part == .rightEar
        let tip = part == .tailTip
        switch state {
        case .idle, .flirtatious, .cute:
            let phase = t.truncatingRemainder(dividingBy: 5.8) - (side > 0 ? 0.54 : 1.49)
            let twitch = max(0, 1 - abs(phase) / 0.14)
            let lift: Float = state == .cute ? 11 : 0
            return [9 * twitch, 0, (lift - 12 * twitch) * side]
        case .mischievous:
            if ear { return side > 0 ? [5, 0, -24] : [5, 0, -14] }
            return tip ? [0, 0, 28] : [5, 3, -9]
        case .curious:
            if ear { return [19, 7 * side, 6 * side] }
            return tip ? [0, 0, 28] : [9, 0, -14]
        case .happy:
            if ear { return [3, 0, side * (13 + 5 * sin(9 * t))] }
            return tip ? [0, 0, 16 * sin(5 * t - 0.8)] : [6, 8 * sin(5 * t), -7 + 10 * sin(5 * t)]
        case .angry:
            if ear { return [-31, 0, -32 * side] }
            return tip ? [0, 0, 25 * sin(14 * t)] : [0, 13 * sin(14 * t), 4 * sin(14 * t)]
        case .sad:
            if ear { return [-8, 0, -32 * side] }
            return tip ? [0, 0, -16] : [-6, 0, 26]
        case .surprised:
            if ear { return [0, 0, 18 * side] }
            return tip ? [0, 0, -28] : [10, 0, -20]
        case .listening:
            if ear {
                let toward = max(0, side * direction)
                return [7 + 18 * toward, direction * (4 + 20 * toward), -18 * direction]
            }
            return .zero
        case .thinking:
            if ear { return side > 0 ? [12, 0, 8] : [-4, 0, 19] }
            let flick = max(0, sin(4.6 * t))
            return tip ? [0, 0, 24 * flick * flick] : [0, 0, 3 * flick * flick]
        }
    }
}
