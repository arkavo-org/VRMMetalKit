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

/// Schedules animation, physics and morphs for a crowd, then draws the visible avatars
/// in one pass with ``VRMRenderer/drawComposite(renderers:to:depth:commandBuffer:renderPassDescriptor:)``.
///
/// Each avatar owns its renderer and model (for example a ``VRMInstance``'s
/// `runtimeModel` loaded into its own `VRMRenderer`). The host keeps control of
/// placement and camera matrices. Use one frame producer.
///
/// With ``Policy/full`` every visible avatar updates every frame and the output equals a
/// plain `drawComposite` of the visible avatars. A budgeted policy keeps the nearest
/// avatars at full quality and runs the rest as background avatars: animation sampled
/// at ``Policy/backgroundAnimationFPS`` (playback speed is preserved), physics stepped
/// with the sampled pose at ``Policy/backgroundSpringBoneQuality``, and morphs frozen
/// unless ``Policy/updateBackgroundMorphs`` is set. Avatars outside the view skip
/// compute and drawing entirely unless marked ``Avatar/alwaysUpdate``.
public final class VRMCrowdRenderer {
    public struct Avatar {
        public let renderer: VRMRenderer
        public let player: AnimationPlayer?
        /// Keep animation and physics running at full quality even outside the view
        /// (for contacts or gameplay).
        public var alwaysUpdate: Bool
        /// Physics quality at full quality; background tiers may lower it temporarily.
        public var springBoneQuality: VRMConstants.SpringBoneQuality

        public init(renderer: VRMRenderer, player: AnimationPlayer? = nil, alwaysUpdate: Bool = false) {
            self.renderer = renderer
            self.player = player
            self.alwaysUpdate = alwaysUpdate
            self.springBoneQuality = renderer.springBoneQuality
        }
    }

    public struct Policy: Sendable {
        /// Number of nearest visible avatars kept at full quality; `nil` keeps every visible
        /// avatar at full quality, `0` runs every avatar as background.
        public var maxFullQualityAvatars: Int?
        /// Animation sampling rate for background avatars.
        public var backgroundAnimationFPS: Float
        /// Physics quality for background avatars.
        public var backgroundSpringBoneQuality: VRMConstants.SpringBoneQuality
        /// Whether background avatars keep updating expression morphs.
        public var updateBackgroundMorphs: Bool

        public init(maxFullQualityAvatars: Int? = nil,
                    backgroundAnimationFPS: Float = 30,
                    backgroundSpringBoneQuality: VRMConstants.SpringBoneQuality = .low,
                    updateBackgroundMorphs: Bool = false) {
            self.maxFullQualityAvatars = maxFullQualityAvatars.map { max(0, $0) }
            self.backgroundAnimationFPS = max(1, backgroundAnimationFPS)
            self.backgroundSpringBoneQuality = backgroundSpringBoneQuality
            self.updateBackgroundMorphs = updateBackgroundMorphs
        }

        /// Every visible avatar at full quality.
        public static let full = Policy()
        /// The eight nearest visible avatars at full quality, the rest in the background.
        public static let balanced = Policy(maxFullQualityAvatars: 8)
    }

    /// How a frame is submitted. `.individualPasses` draws one pass per avatar in the
    /// same order as the shared pass; it exists for comparison and testing.
    public enum Submission: Sendable { case sharedPass, individualPasses }

    /// Real-time contact IDs use the avatar's array index. Submit contacts before drawing
    /// or leave detection to the controller. Reset on a seek or a change of models.
    public var reactions: CrowdReactionController? {
        willSet { if reactions !== newValue { reactions?.reset() } }
    }
    private let constraintSolver = ConstraintSolver()
    public var policy: Policy
    public private(set) var avatars: [Avatar]
    /// Avatars inside the view in the last frame.
    public private(set) var visibleAvatarCount = 0
    /// Avatars drawn at full quality in the last frame.
    public private(set) var fullQualityAvatarCount = 0
    /// Animation samples taken in the last frame.
    public private(set) var animationUpdates = 0

    private var elapsed: [Float]
    private var sampled: [Bool]
    private var cadence: [Float]
    private var physicsElapsed: [Float]
    private var physicsDue: [Bool]

    /// Offscreen avatars without root motion still sample at this rate, so a pose that
    /// moves back into view is noticed.
    private static let offscreenSampleInterval: Float = 0.2

    public init(avatars: [Avatar], policy: Policy = .full) {
        precondition(Set(avatars.map { ObjectIdentifier($0.renderer) }).count == avatars.count,
                     "Each crowd avatar requires its own renderer")
        let models = avatars.compactMap { $0.renderer.model }.map(ObjectIdentifier.init)
        precondition(Set(models).count == models.count, "Animated crowd avatars require distinct models")
        self.avatars = avatars
        self.policy = policy
        elapsed = Array(repeating: 0, count: avatars.count)
        sampled = Array(repeating: false, count: avatars.count)
        cadence = Array(repeating: 0, count: avatars.count)
        physicsElapsed = Array(repeating: 0, count: avatars.count)
        physicsDue = Array(repeating: false, count: avatars.count)
    }

    /// Changes an avatar's scheduling settings from the next frame on without resetting
    /// its playback timing. Omitted settings keep their values. The crowd owns each
    /// renderer's physics quality while drawing, so change it here, not on the renderer.
    public func updateAvatar(at index: Int, alwaysUpdate: Bool? = nil,
                             springBoneQuality: VRMConstants.SpringBoneQuality? = nil) {
        precondition(avatars.indices.contains(index), "Crowd avatar index is out of range")
        if let alwaysUpdate { avatars[index].alwaysUpdate = alwaysUpdate }
        if let springBoneQuality { avatars[index].springBoneQuality = springBoneQuality }
    }

    /// Advances the crowd by `deltaTime` and encodes one frame into `renderPassDescriptor`,
    /// whose attachments and load/store actions are used as given (`colorTexture` sizes
    /// the viewport). Set each renderer's camera and any root placement before calling.
    ///
    /// With reactions enabled, pass the same simulationTick for both eyes. An explicit
    /// tick only accepts contacts submitted for that tick. Without one, the next draw
    /// consumes any pending submission, then subsequent unticked draws advance normally.
    /// Root-motion players and ``Avatar/alwaysUpdate`` avatars sample every frame.
    /// When no avatar is active the pass is still encoded, so the target is cleared.
    public func draw(deltaTime: Float,
                     to colorTexture: MTLTexture,
                     depth depthTexture: MTLTexture,
                     commandBuffer: MTLCommandBuffer,
                     renderPassDescriptor: MTLRenderPassDescriptor,
                     submission: Submission = .sharedPass,
                     simulationTick: UInt64? = nil) {
        let reactions = self.reactions
        let advance = reactions?.beginTick(simulationTick) ?? true
        if advance { reactions?.restore() }
        let dt = advance ? max(0, deltaTime) : 0
        let visibility = avatars.map { avatar -> (visible: Bool, distance: Float) in
            if !avatar.renderer.skipPreDrawTransformUpdate {
                avatar.renderer.model?.updateNodeTransforms()
            }
            return avatar.renderer.crowdVisibility()
        }
        let ranked = avatars.indices
            .filter { visibility[$0].visible || avatars[$0].alwaysUpdate }
            .sorted {
                if avatars[$0].alwaysUpdate != avatars[$1].alwaysUpdate { return avatars[$0].alwaysUpdate }
                if visibility[$0].distance != visibility[$1].distance {
                    return visibility[$0].distance < visibility[$1].distance
                }
                return $0 < $1
            }
        let budget = max(0, policy.maxFullQualityAvatars ?? avatars.count)
        let full = Set(ranked.prefix(budget))

        var active: [VRMRenderer] = []
        visibleAvatarCount = 0
        fullQualityAvatarCount = 0
        animationUpdates = 0
        for i in avatars.indices {
            let avatar = avatars[i]
            let renderer = avatar.renderer
            let isFull = full.contains(i) || avatar.alwaysUpdate
            elapsed[i] += dt
            cadence[i] += dt
            let interval: Float = visibility[i].visible
                ? (isFull ? 0 : 1 / policy.backgroundAnimationFPS)
                : Self.offscreenSampleInterval
            let samplePose = !sampled[i] || avatar.alwaysUpdate || avatar.player?.applyRootMotion == true
                || cadence[i] + 0.000001 >= interval
            if advance && samplePose {
                if let player = avatar.player, let model = renderer.model {
                    player.update(deltaTime: elapsed[i], model: model, deferConstraints: reactions != nil)
                    if let expressions = renderer.expressionController, isFull || policy.updateBackgroundMorphs {
                        player.applyMorphWeights(to: expressions)
                    }
                    animationUpdates += 1
                }
                elapsed[i] = 0
                if !sampled[i] {
                    // Spread background sampling across frames without advancing playback early.
                    cadence[i] = Float(i) / Float(max(1, avatars.count)) * interval
                } else if interval > 0 {
                    cadence[i] = max(0, cadence[i] - floor((cadence[i] + 0.000001) / interval) * interval)
                } else {
                    cadence[i] = 0
                }
                sampled[i] = true
            }

            physicsDue[i] = advance && (isFull || samplePose)
        }

        if advance, let reactions {
            var models: [Int: VRMModel] = [:]
            for i in avatars.indices { models[i] = avatars[i].renderer.model }
            reactions.advance(models: models, dt: dt)
            for id in avatars.indices {
                guard let model = models[id] else { continue }
                reactions.compose(id: id, model: model, dt: dt, useImpactBrace: true)
                if !model.nodeConstraints.isEmpty {
                    model.withLock {
                        constraintSolver.solve(constraints: model.nodeConstraints, nodes: model.nodes)
                        model.updateNodeTransforms()
                    }
                    reactions.didConstrain(id: id)
                }
            }
        }

        for i in avatars.indices {
            let avatar = avatars[i]
            let renderer = avatar.renderer
            let isFull = full.contains(i) || avatar.alwaysUpdate
            let visible = renderer.crowdVisibility().visible
            if visible { visibleAvatarCount += 1 }
            guard visible || avatar.alwaysUpdate else {
                if advance { physicsElapsed[i] = 0 }
                continue
            }
            if isFull { fullQualityAvatarCount += 1 }
            renderer.springBoneQuality = isFull ? avatar.springBoneQuality : policy.backgroundSpringBoneQuality
            physicsElapsed[i] += dt
            let stepsPhysics = physicsDue[i]
            renderer.crowdSkipsPhysicsStep = !stepsPhysics
            renderer.simulationDeltaTime = TimeInterval(physicsElapsed[i])
            if stepsPhysics { physicsElapsed[i] = 0 }
            renderer.crowdFreezesMorphs = !advance || !(isFull || policy.updateBackgroundMorphs)
            active.append(renderer)
        }

        // Node transforms were propagated above and by the animation samples.
        let transformFlags = active.map(\.skipPreDrawTransformUpdate)
        for renderer in active { renderer.skipPreDrawTransformUpdate = true }
        defer {
            for (i, renderer) in active.enumerated() {
                renderer.skipPreDrawTransformUpdate = transformFlags[i]
                renderer.crowdSkipsPhysicsStep = false
                renderer.crowdFreezesMorphs = false
            }
        }

        guard !active.isEmpty else {
            commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDescriptor)?.endEncoding()
            return
        }
        switch submission {
        case .sharedPass:
            VRMRenderer.drawComposite(renderers: active, to: colorTexture, depth: depthTexture,
                                      commandBuffer: commandBuffer, renderPassDescriptor: renderPassDescriptor)
        case .individualPasses:
            let ordered = active.count > 1 ? VRMRenderer.compositeOrder(active) : active
            for (i, renderer) in ordered.enumerated() {
                guard let pass = renderPassDescriptor.copy() as? MTLRenderPassDescriptor else { continue }
                if i > 0 {
                    pass.colorAttachments[0].loadAction = .load
                    pass.depthAttachment.loadAction = .load
                }
                if i + 1 < ordered.count {
                    // Keep samples for the next avatar; only the last pass resolves.
                    pass.colorAttachments[0].resolveTexture = nil
                    pass.colorAttachments[0].storeAction = .store
                    pass.depthAttachment.storeAction = .store
                }
                renderer.drawOffscreen(to: colorTexture, depth: depthTexture,
                                       commandBuffer: commandBuffer, renderPassDescriptor: pass)
            }
        }
    }
}
