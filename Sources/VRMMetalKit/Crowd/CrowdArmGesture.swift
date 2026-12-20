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

import simd

/// Composes one avatar's arm rotations. Neither the host's clip nor its layer
/// gets a model reference through this path.
final class CrowdArmGesture {
    private typealias Bone = VRMHumanoidBone
    private typealias Pose = [Bone: simd_quatf]
    private typealias Selection = CrowdReactionController.Selection
    private enum FadeSource {
        case local(simd_quatf)
        case offset(simd_quatf)

        func rotation(over base: simd_quatf) -> simd_quatf {
            switch self {
            case .local(let rotation): return rotation
            case .offset(let delta): return base * delta
            }
        }
    }

    private struct Write {
        let node: VRMNode
        let base: simd_quatf
        var result: simd_quatf
    }

    weak var model: VRMModel?
    private var writes: [Write] = []
    private var selected: Selection?
    private var age: Float = 0
    private var last: [Bone: FadeSource] = [:]
    private var outgoing: [Bone: FadeSource] = [:]
    private var fadeDuration: Float = 0
    private var impactBrace: ArmCounterbalanceLayer?

    var isIdle: Bool { writes.isEmpty && outgoing.isEmpty && impactBrace?.currentPose.isActive != true }

    init(model: VRMModel) { self.model = model }

    func didConstrain() {
        for i in writes.indices { writes[i].result = writes[i].node.rotation }
    }

    func restore() {
        for write in writes where write.node.rotation.vector == write.result.vector {
            write.node.rotation = write.base
        }
        if !writes.isEmpty { model?.updateNodeTransforms() }
        writes.removeAll(keepingCapacity: true)
    }

    private func unit(_ q: simd_quatf) -> simd_quatf? {
        let norm = simd_length_squared(q.vector)
        guard norm.isFinite, norm > 1e-10 else { return nil }
        return simd_normalize(q)
    }

    private func weight(_ elapsed: Float, _ duration: Float) -> Float {
        duration.isFinite && duration > 0 ? min(1, max(0, elapsed / duration)) : 1
    }

    private func sample(_ selection: Selection, base: Pose, dt: Float) -> (Pose, Float) {
        let elapsed = selection.event.time - selection.entry.time
        var target: Pose = [:]
        switch selection.reaction {
        case .procedural:
            return ([:], 0)
        case .suppressGesture:
            return (base, 1)
        case let .clip(clip, mask, blendIn, blendOut):
            guard !selection.interrupted, clip.duration.isFinite, elapsed < clip.duration else { return ([:], 0) }
            for track in clip.jointTracks where mask.bones.contains(track.bone) && base[track.bone] != nil {
                if let q = track.rotationSampler?(elapsed), let rotation = unit(q) { target[track.bone] = rotation }
            }
            return (target, min(weight(age, blendIn), weight(clip.duration - elapsed, blendOut)))
        case let .layer(layer, mask, blendIn, _):
            guard layer.isEnabled else { return ([:], 0) }
            let step = selection.sampledAt.map { elapsed - $0 } ?? (elapsed + dt)
            selection.sampledAt = elapsed
            layer.update(deltaTime: step, context: AnimationContext(time: elapsed, deltaTime: step))
            let output = layer.evaluate()
            for (bone, transform) in output.bones where mask.bones.contains(bone) {
                if let q = base[bone], let delta = unit(transform.rotation) { target[bone] = q * delta }
            }
            return (target, weight(age, blendIn))
        }
    }

    private func updateBrace(_ winner: Selection?, model: VRMModel, dt: Float) -> ArmCounterbalanceLayer? {
        if case .suppressGesture = winner?.reaction {
            impactBrace = nil
            return nil
        }
        if impactBrace == nil, winner != nil {
            impactBrace = ArmCounterbalanceLayer()
            impactBrace?.initialize(with: model)
        }
        guard let layer = impactBrace else { return nil }
        let impact = winner?.event
        layer.intensity = min(1, max((impact?.depth ?? 0) / 0.08, impact?.closingSpeed ?? 0))
        let normal = impact?.normal ?? .zero
        layer.fallDirXZ = SIMD2(normal.x, normal.z)
        layer.update(deltaTime: dt, context: AnimationContext())
        return layer
    }

    func apply(model: VRMModel, winner: CrowdReactionController.Selection?, dt: Float,
               brace: ArmCounterbalanceLayer?, useImpactBrace: Bool) {
        if selected !== winner {
            switch (selected?.reaction, winner?.reaction) {
            case (.clip(_, _, _, let duration), _), (.layer(_, _, _, let duration), _):
                fadeDuration = duration
            case (.suppressGesture, _), (_, .suppressGesture):
                fadeDuration = 0.16
            default: fadeDuration = 0
            }
            outgoing = last
            age = 0
            selected = winner
        }
        age += dt
        let layer = useImpactBrace ? updateBrace(winner, model: model, dt: dt) : brace
        let procedural = layer?.evaluate().bones ?? [:]
        let fade = weight(age, fadeDuration)
        if fade >= 1 { outgoing.removeAll(keepingCapacity: true) }
        last.removeAll(keepingCapacity: true)
        guard winner != nil || !procedural.isEmpty || !outgoing.isEmpty else { return }

        var nodes: [Bone: VRMNode] = [:]
        var base: Pose = [:]
        for bone in CrowdReactionController.Mask.allowed {
            guard let index = model.humanoid?.getBoneNode(bone), model.nodes.indices.contains(index) else { continue }
            let node = model.nodes[index]
            nodes[bone] = node
            base[bone] = unit(node.rotation)
        }
        let (targets, blend) = winner.map { sample($0, base: base, dt: dt) } ?? ([:], 0)
        for (bone, q) in base {
            guard let node = nodes[bone] else { continue }
            let delta = procedural[bone].flatMap { unit($0.rotation) }
            guard delta != nil || targets[bone] != nil || outgoing[bone] != nil else { continue }
            let fallback = delta.map { q * $0 } ?? q
            var result = fallback
            if let target = targets[bone] {
                result = simd_slerp(fallback, target, blend)
            }
            if let prior = outgoing[bone] { result = simd_slerp(prior.rotation(over: q), result, fade) }
            guard let rotation = unit(result) else { continue }
            // Suppression follows the live animation. Carry only the residual offset
            // when releasing it, including interruptions partway through a fade.
            if case .suppressGesture = winner?.reaction {
                last[bone] = .offset(q.inverse * rotation)
            } else {
                last[bone] = .local(rotation)
            }
            writes.append(Write(node: node, base: node.rotation, result: rotation))
            node.rotation = rotation
        }
        if !writes.isEmpty { model.updateNodeTransforms() }
    }
}
