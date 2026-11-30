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
import Metal
import simd

/// Lightweight per-avatar runtime state spawned from a shared ``VRMAsset``.
///
/// Multiple `VRMInstance` objects share 100% of their ``VRMAsset``'s immutable GPU textures,
/// vertex streams, index buffers, and 64-vertex block-sparse morph targets, while keeping
/// independent skeletal pose (``skeleton``), facial expression weights (``expressionController``),
/// eye gaze (``lookAtController``), world placement (``worldTransform``), and SpringBone state.
public final class VRMInstance: @unchecked Sendable {
    /// Shared GPU blueprint backing this avatar instance.
    public let asset: VRMAsset

    /// Flat topological SoA skeleton for cache-linear pose updates.
    public var skeleton: VRMSkeleton

    /// World-space placement matrix applied to root bones during ``propagateSkeletonTransforms()``.
    public var worldTransform: simd_float4x4 = matrix_identity_float4x4

    /// Shallow copy-on-write runtime model sharing GPU buffers and textures with ``asset``.
    public let runtimeModel: VRMModel

    /// Per-instance expression controller for preset and custom blend shapes.
    public let expressionController: VRMExpressionController

    /// Per-instance gaze controller.
    public let lookAtController: VRMLookAtController

    /// Enables GPU SpringBone simulation for this instance.
    public var enableSpringBone: Bool

    /// SpringBone simulation quality preset for this instance.
    public var springBoneQuality: VRMConstants.SpringBoneQuality = .ultra

    /// Optional fixed physics timestep override in seconds (`nil` uses wall-clock delta).
    public var simulationDeltaTime: TimeInterval?

    /// Creates a new avatar instance backed by `asset`.
    public init(asset: VRMAsset, enableSpringBone: Bool = true) throws {
        self.asset = asset
        self.skeleton = asset.skeletonTemplate
        self.enableSpringBone = enableSpringBone
        let cloned = try asset.blueprintModel.cloneInstanceModel(
            device: asset.device,
            enableSpringBone: enableSpringBone
        )
        self.runtimeModel = cloned

        let expr = VRMExpressionController()
        if let expressions = cloned.expressions {
            for (preset, expression) in expressions.preset {
                expr.registerExpression(expression, for: preset)
            }
            for (name, expression) in expressions.custom {
                expr.registerCustomExpression(expression, name: name)
            }
        }
        expr.refreshBaseMaterialColors(from: cloned)
        self.expressionController = expr

        let lookAt = VRMLookAtController()
        lookAt.setup(model: cloned, expressionController: expr)
        lookAt.enabled = false
        self.lookAtController = lookAt
    }

    /// Sets a preset VRM expression weight (`0...1`) on this instance.
    public func setExpression(_ preset: VRMExpressionPreset, weight: Float) {
        expressionController.setExpressionWeight(preset, weight: weight)
    }

    /// Sets a custom VRM expression weight (`0...1`) on this instance.
    public func setExpression(_ name: String, weight: Float) {
        expressionController.setCustomExpressionWeight(name, weight: weight)
    }

    /// Evaluates linear forward kinematics on ``skeleton`` using ``worldTransform`` and publishes
    /// the resulting matrices to ``runtimeModel``'s nodes without recursive tree traversal.
    public func propagateSkeletonTransforms() {
        skeleton.propagateWorldTransforms(rootTransform: worldTransform)
        runtimeModel.withLock {
            skeleton.applyToNodes(runtimeModel.nodes)
            runtimeModel.updateAttachmentWorldTransformsLocked()
        }
    }

    /// Synchronizes ``skeleton`` from ``runtimeModel`` after external `AnimationPlayer`, ARKit, or VMC updates.
    public func syncSkeletonFromRuntimeModel() {
        runtimeModel.withLock {
            skeleton.syncFromNodes(runtimeModel.nodes, rootTransform: matrix_identity_float4x4)
        }
    }
}
