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

/// Foot IK layer that prevents foot sliding during locomotion.
///
/// This layer detects when feet are planted (contact phase) and uses
/// two-bone IK to lock them in place, preventing the "moonwalk" effect
/// when animations are retargeted to models with different proportions.
///
/// ## Usage
/// ```swift
/// let compositor = AnimationLayerCompositor()
/// compositor.setup(model: model)
///
/// let ikLayer = IKLayer()
/// compositor.addIKLayer(ikLayer, for: model)
/// ```
public final class IKLayer: AnimationLayer {

    /// Identifies which leg an IK operation targets.
    public enum Side {
        /// Left leg (`leftUpperLeg` → `leftLowerLeg` → `leftFoot`).
        case left
        /// Right leg (`rightUpperLeg` → `rightLowerLeg` → `rightFoot`).
        case right
    }

    /// Foot-locking strategy used by the layer.
    public enum GroundingMode: Sendable {
        /// Use ``FootContactDetector`` to pin feet only during their contact phase. Suitable for walk and run cycles.
        case walkCycle
        /// Continuously pin both feet at their captured hip-relative rest offsets. Suitable for idle stances.
        case idleGrounding
    }

    /// Layer identifier used by ``AnimationLayerCompositor`` for lookup.
    public let identifier: String = "footIK"
    /// The compositor evaluates foot IK after applying the other layers.
    public let priority: Int = 4
    /// Whether the layer participates in composition this frame.
    public var isEnabled: Bool = true

    /// Bones this layer may rewrite: both legs from upper through foot.
    public var affectedBones: Set<VRMHumanoidBone> {
        [.leftUpperLeg, .leftLowerLeg, .leftFoot,
         .rightUpperLeg, .rightLowerLeg, .rightFoot]
    }

    /// Stride scale multiplier (1.0 = original animation stride)
    public var strideScale: Float = 1.0

    /// Blend weight for IK corrections (0.0 = no IK, 1.0 = full IK)
    public var ikBlendWeight: Float = 1.0

    /// Forward direction for knee pole vector (default: +Z in VRM coordinate system)
    public var kneeForwardDirection: SIMD3<Float> = SIMD3<Float>(0, 0, 1)

    /// Grounding mode: walkCycle uses FootContactDetector, idleGrounding pins both feet
    public var groundingMode: GroundingMode = .walkCycle

    /// Hip-to-foot offsets captured during initialize() for idle grounding.
    /// Stored as offsets from hips so they work regardless of model world position.
    private var leftFootHipOffset: SIMD3<Float>?
    private var rightFootHipOffset: SIMD3<Float>?

    /// Contact detector configuration
    public var contactConfig: FootContactDetector.Config {
        get { contactDetector.config }
        set { contactDetector.config = newValue }
    }

    private weak var model: VRMModel?
    private let contactDetector = FootContactDetector()
    /// Optional world-space planting targets for walk cycles. Defaults to the contact detector.
    public var footTargetSource: FootTargetSource?

    private var leftLegLength: Float = 0
    private var rightLegLength: Float = 0
    private var leftThighLength: Float = 0
    private var leftShinLength: Float = 0
    private var rightThighLength: Float = 0
    private var rightShinLength: Float = 0

    private var pendingOutput: LayerOutput?

    /// Creates an unconfigured IK layer. Call ``initialize(with:)`` (or use ``AnimationLayerCompositor/addIKLayer(_:for:)``) before evaluation.
    public init() {}

    /// Initialize the IK layer with a VRM model.
    ///
    /// This calculates leg bone lengths and sets up internal state.
    /// Must be called before the layer can produce valid output.
    ///
    /// - Parameter model: The VRM model to apply IK to
    public func initialize(with model: VRMModel) {
        self.model = model
        calculateLegLengths()

        // Capture hip-to-foot offsets for idle grounding (position-independent)
        if let hipPos = getJointWorldPosition(.hips) {
            if let leftFoot = getJointWorldPosition(.leftFoot) {
                leftFootHipOffset = leftFoot - hipPos
            }
            if let rightFoot = getJointWorldPosition(.rightFoot) {
                rightFootHipOffset = rightFoot - hipPos
            }
        }
    }

    /// Computes foot-IK rotations for this frame, storing them for the next ``evaluate()`` call.
    ///
    /// In ``GroundingMode/idleGrounding`` mode both feet are pinned to their
    /// captured hip-relative offsets. In ``GroundingMode/walkCycle`` mode
    /// the internal ``FootContactDetector`` is updated and only planted
    /// feet are pinned. Skipped entirely when ``ikBlendWeight`` is `0` or
    /// the layer has not been initialised.
    public func update(deltaTime: Float, context: AnimationContext) {
        guard model != nil, ikBlendWeight > 0 else {
            pendingOutput = nil
            return
        }

        var bones: [VRMHumanoidBone: ProceduralBoneTransform] = [:]

        switch groundingMode {
        case .idleGrounding:
            // Compute foot targets relative to current hip position
            guard let hipPos = getJointWorldPosition(.hips) else { break }
            if let offset = leftFootHipOffset {
                let leftTarget = hipPos + offset
                if let result = solveIKForLeg(side: .left, targetFootPos: leftTarget) {
                    bones[.leftUpperLeg] = ProceduralBoneTransform(rotation: result.rootRotation)
                    bones[.leftLowerLeg] = ProceduralBoneTransform(rotation: result.midRotation)
                }
            }
            if let offset = rightFootHipOffset {
                let rightTarget = hipPos + offset
                if let result = solveIKForLeg(side: .right, targetFootPos: rightTarget) {
                    bones[.rightUpperLeg] = ProceduralBoneTransform(rotation: result.rootRotation)
                    bones[.rightLowerLeg] = ProceduralBoneTransform(rotation: result.midRotation)
                }
            }

        case .walkCycle:
            let leftFootPos = getJointWorldPosition(.leftFoot) ?? .zero
            let rightFootPos = getJointWorldPosition(.rightFoot) ?? .zero

            let source = footTargetSource ?? contactDetector
            source.update(
                leftFootPos: leftFootPos,
                rightFootPos: rightFootPos,
                deltaTime: deltaTime
            )

            if let targetPos = source.plantedTarget(.left) {
                if let result = solveIKForLeg(side: .left, targetFootPos: targetPos) {
                    bones[.leftUpperLeg] = ProceduralBoneTransform(rotation: result.rootRotation)
                    bones[.leftLowerLeg] = ProceduralBoneTransform(rotation: result.midRotation)
                }
            }

            if let targetPos = source.plantedTarget(.right) {
                if let result = solveIKForLeg(side: .right, targetFootPos: targetPos) {
                    bones[.rightUpperLeg] = ProceduralBoneTransform(rotation: result.rootRotation)
                    bones[.rightLowerLeg] = ProceduralBoneTransform(rotation: result.midRotation)
                }
            }
        }

        if bones.isEmpty {
            pendingOutput = nil
        } else {
            pendingOutput = LayerOutput(
                bones: bones,
                morphWeights: [:],
                blendMode: .blend(ikBlendWeight)
            )
        }
    }

    /// Writes the leg-rotation overrides computed by the most recent ``update(deltaTime:context:)`` into `output`.
    public func evaluate(into output: inout LayerOutput) {
        guard let pending = pendingOutput else {
            output.reset()
            return
        }
        output.reset(blendMode: pending.blendMode)
        for (bone, transform) in pending.bones {
            output.bones[bone] = transform
        }
    }

    /// Apply solver deltas in the same local frames from which they were measured.
    /// The input pose must have current world matrices.
    func applyAfterPose(to model: VRMModel, deltaTime: Float, context: AnimationContext,
                        didRotate: (VRMHumanoidBone, simd_quatf) -> Void = { _, _ in }) {
        guard isEnabled, model === self.model, let humanoid = model.humanoid else { return }
        update(deltaTime: deltaTime, context: context)
        guard let output = pendingOutput else { return }
        for (bone, delta) in output.bones {
            guard let index = humanoid.getBoneNode(bone), let node = model.nodes[safe: index] else { continue }
            let target = simd_normalize(node.rotation * delta.rotation)
            node.rotation = simd_slerp(node.rotation, target, min(1, ikBlendWeight))
            node.updateLocalMatrix()
            didRotate(bone, node.rotation)
        }
        model.updateNodeTransforms()
    }

    /// Reset the IK layer state (call when animation changes).
    public func reset() {
        contactDetector.reset()
        footTargetSource?.reset()
        pendingOutput = nil
    }

    private func calculateLegLengths() {
        guard let model = model, let humanoid = model.humanoid else { return }

        if let hipIdx = humanoid.getBoneNode(.leftUpperLeg),
           let kneeIdx = humanoid.getBoneNode(.leftLowerLeg),
           let ankleIdx = humanoid.getBoneNode(.leftFoot),
           hipIdx < model.nodes.count,
           kneeIdx < model.nodes.count,
           ankleIdx < model.nodes.count {
            let hipPos = model.nodes[hipIdx].worldPosition
            let kneePos = model.nodes[kneeIdx].worldPosition
            let anklePos = model.nodes[ankleIdx].worldPosition

            leftThighLength = TwoBoneIKSolver.boneLength(from: hipPos, to: kneePos)
            leftShinLength = TwoBoneIKSolver.boneLength(from: kneePos, to: anklePos)
            leftLegLength = leftThighLength + leftShinLength
        }

        if let hipIdx = humanoid.getBoneNode(.rightUpperLeg),
           let kneeIdx = humanoid.getBoneNode(.rightLowerLeg),
           let ankleIdx = humanoid.getBoneNode(.rightFoot),
           hipIdx < model.nodes.count,
           kneeIdx < model.nodes.count,
           ankleIdx < model.nodes.count {
            let hipPos = model.nodes[hipIdx].worldPosition
            let kneePos = model.nodes[kneeIdx].worldPosition
            let anklePos = model.nodes[ankleIdx].worldPosition

            rightThighLength = TwoBoneIKSolver.boneLength(from: hipPos, to: kneePos)
            rightShinLength = TwoBoneIKSolver.boneLength(from: kneePos, to: anklePos)
            rightLegLength = rightThighLength + rightShinLength
        }
    }

    private func solveIKForLeg(side: Side, targetFootPos: SIMD3<Float>) -> TwoBoneIKSolver.SolveResult? {
        guard let model = model, let humanoid = model.humanoid else { return nil }

        let (upperBone, lowerBone, endBone): (VRMHumanoidBone, VRMHumanoidBone, VRMHumanoidBone)
        let (thighLen, shinLen): (Float, Float)

        switch side {
        case .left:
            upperBone = .leftUpperLeg
            lowerBone = .leftLowerLeg
            endBone = .leftFoot
            thighLen = leftThighLength
            shinLen = leftShinLength
        case .right:
            upperBone = .rightUpperLeg
            lowerBone = .rightLowerLeg
            endBone = .rightFoot
            thighLen = rightThighLength
            shinLen = rightShinLength
        }

        guard let hipIdx = humanoid.getBoneNode(upperBone),
              let kneeIdx = humanoid.getBoneNode(lowerBone),
              let ankleIdx = humanoid.getBoneNode(endBone),
              hipIdx < model.nodes.count,
              kneeIdx < model.nodes.count,
              ankleIdx < model.nodes.count else {
            return nil
        }

        let hipNode = model.nodes[hipIdx]
        let kneeNode = model.nodes[kneeIdx]
        let hipPos = hipNode.worldPosition
        let kneePos = kneeNode.worldPosition
        let anklePos = model.nodes[ankleIdx].worldPosition

        // The solver returns local deltas for the pose these positions
        // describe, so hand it the bones' current world orientations.
        // The compositor composes the deltas onto the base pose it captured
        // at setup; the two agree whenever the leg is at that base pose when
        // positions are read.
        return TwoBoneIKSolver.solve(
            rootPos: hipPos,
            midPos: kneePos,
            endPos: anklePos,
            targetPos: targetFootPos,
            poleVector: kneeForwardDirection,
            upperLength: thighLen,
            lowerLength: shinLen,
            rootWorldRotation: Self.worldRotation(of: hipNode),
            midWorldRotation: Self.worldRotation(of: kneeNode)
        )
    }

    /// Rotation part of a node's world matrix with any scale removed.
    private static func worldRotation(of node: VRMNode) -> simd_quatf {
        let m = node.worldMatrix
        let c0 = SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z)
        let c1 = SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        let c2 = SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        let l0 = simd_length(c0), l1 = simd_length(c1), l2 = simd_length(c2)
        guard l0 > 1e-8, l1 > 1e-8, l2 > 1e-8 else { return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1) }
        return simd_normalize(simd_quatf(simd_float3x3(c0 / l0, c1 / l1, c2 / l2)))
    }

    private func getJointWorldPosition(_ bone: VRMHumanoidBone) -> SIMD3<Float>? {
        guard let model = model,
              let humanoid = model.humanoid,
              let nodeIdx = humanoid.getBoneNode(bone),
              nodeIdx < model.nodes.count else {
            return nil
        }
        return model.nodes[nodeIdx].worldPosition
    }
}

extension AnimationLayerCompositor {
    /// Add an IK layer with automatic initialization.
    ///
    /// - Parameters:
    ///   - layer: The IK layer to add
    ///   - model: VRM model to initialize the layer with
    public func addIKLayer(_ layer: IKLayer, for model: VRMModel) {
        layer.initialize(with: model)
        addLayer(layer)
    }
}

/// Supplies world-space planting targets after root motion and postural edits.
public protocol FootTargetSource: AnyObject {
    /// Drop cached world targets when the layer resets, including after a capture step.
    /// Stateful sources should seed from the next update's ankle positions.
    func reset()
    func update(leftFootPos: SIMD3<Float>, rightFootPos: SIMD3<Float>, deltaTime: Float)
    /// Returns nil when the foot is free.
    func plantedTarget(_ foot: BalanceModel.Foot) -> SIMD3<Float>?
}

public extension FootTargetSource {
    /// Stateless sources have no cached plants to discard.
    func reset() {}
}

extension FootContactDetector: FootTargetSource {
    public func plantedTarget(_ foot: BalanceModel.Foot) -> SIMD3<Float>? {
        switch foot {
        case .left: return isLeftFootPlanted ? leftFootPlantedPosition : nil
        case .right: return isRightFootPlanted ? rightFootPlantedPosition : nil
        }
    }
}
