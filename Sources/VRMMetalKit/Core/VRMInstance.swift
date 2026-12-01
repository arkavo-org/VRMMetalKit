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

/// One avatar spawned from a shared ``VRMAsset``.
///
/// The instance shares the asset's textures and its vertex, index and morph-delta buffers.
/// Its pose (``runtimeModel`` nodes), expression weights (``expressionController``), gaze
/// (``lookAtController``) and SpringBone state are its own. Place and animate it exactly as a
/// 1.x `VRMModel`: set root node transforms on ``runtimeModel`` and drive it with an
/// `AnimationPlayer`. Render it with ``VRMRenderEngine`` or by loading ``runtimeModel`` into a
/// `VRMRenderer`; that renderer's per-frame buffers (joint palettes, morph outputs,
/// pre-skinned vertices when enabled, material uniforms) are per instance too.
public final class VRMInstance: @unchecked Sendable {
    /// Shared GPU blueprint backing this avatar instance.
    public let asset: VRMAsset

    /// The instance's model: its own nodes, skins and materials over the asset's shared GPU buffers and textures.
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
}
