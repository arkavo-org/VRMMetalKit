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
import Metal
import simd

/// Per-frame orchestration for the crowd collision demo (design §3). Owns the
/// load-bearing ordering: Phase 0 poses EVERY avatar for this frame (animation +
/// scripted motion, via T/R/S so `updateWorldTransform` picks it up), then
/// Phase 1+2 runs the coordinator's `exchange()` (snapshot all → inject
/// union-minus-self) — so every snapshot reads a fresh, fully-committed pose and
/// all snapshots precede any spring integrate. Phase 3 (`drawComposite`) renders
/// the avatars into one shared frame. Keeps the video executable a thin shell.
///
/// Validated for offline-synchronous single-caller use; see design §2.2.
public final class CrowdFrameStepper {
    public struct Avatar {
        public let renderer: VRMRenderer
        public let model: VRMModel
        public let player: AnimationPlayer
        public let index: Int
        /// A layer dedicated to this avatar. Active capture steps take precedence over foot IK.
        public let footIK: IKLayer?
        public init(renderer: VRMRenderer, model: VRMModel, player: AnimationPlayer, index: Int,
                    footIK: IKLayer? = nil) {
            self.footIK = footIK
            footIK?.initialize(with: model)
            self.renderer = renderer; self.model = model; self.player = player; self.index = index
        }
    }

    /// Offsets are in world metres, heading is a rotation about +Y in radians.
    public struct Placement {
        public enum Motion { case additive, absolute }
        public let translation: SIMD3<Float>
        public let heading: Float
        public let motion: Motion

        public init(translation: SIMD3<Float>, heading: Float = 0, motion: Motion = .absolute) {
            self.translation = translation
            self.heading = heading
            self.motion = motion
        }
    }

    /// Replace the ring driver with independent paths. Called once per avatar per step.
    public var placement: ((_ avatarID: Int, _ frameTime: Float) -> Placement)?
    public var reactions: CrowdReactionController? {
        willSet { if reactions !== newValue { reactions?.reset() } }
    }

    private struct RootPose {
        let node: VRMNode
        let translation: SIMD3<Float>
        let rotation: simd_quatf
        var placedTranslation: SIMD3<Float>
        var placedRotation: simd_quatf
    }
    private var placed: [RootPose] = []
    private var previousTime: Float?

    private let avatars: [Avatar]
    private let driver: CrowdMotionDriver
    private let group: SpringBoneContactGroup?
    private let dt: Float
    private let baseTranslations: [Int: [ObjectIdentifier: SIMD3<Float>]]

    /// Max torso-capsule overlap allowed by the contact-aware clamp (Component A,
    /// design §2). `nil` ⇒ clamp off (the driver's raw separation passes through).
    private let bodyContactMargin: Float?
    /// Per-avatar postural yield layers (Component B), keyed by avatar index.
    /// Empty ⇒ postural yield off. Fed each frame with the nearest partner torso.
    private let posturalLayers: [Int: PosturalContactLayer]
    /// The half-separation actually applied last frame — the radius the clamp's
    /// one-frame-lagged torso snapshot was measured at (design §2/§4).
    public private(set) var lastAppliedHalfSeparation: Float?
    /// Stagger shove tuning (design 2026-07-07 §3). `nil` ⇒ stagger off; the
    /// solver/controller dictionaries below stay empty and Phase 0e is skipped.
    private let staggerParams: StaggerShoveParams?
    /// Per-avatar shove solvers / capture-step controllers, keyed by avatar index.
    private var staggerSolvers: [Int: StaggerShoveSolver] = [:]
    private var captureSteppers: [Int: CaptureStepController] = [:]
    /// Per-avatar arm-counterbalance layers, keyed by avatar index. Empty ⇒ brace
    /// off. Driven by the capture-step controller's own balance read (Phase 0f),
    /// so the brace tracks the imbalance transient and releases as the step
    /// restores the margin — never a latched pose.
    private let armLayers: [Int: ArmCounterbalanceLayer]
    /// Balance residual (metres of CoM outside the support base) that maps to a
    /// full brace. Sized against the measured stagger peaks (≈0.05 m under-capacity,
    /// ≈0.076 m over-capacity — StaggerShoveIntegrationTests) so a hard shove reads
    /// as a near-full brace and the step's contraction releases it.
    private static let fullBraceResidual: Float = 0.08
    /// Avatars in contact, returning from a shove, or landing a capture step.
    /// Dormant avatars are byte-identical to the stagger-off path, so Phase 0b's
    /// scripted approach never reads as a CoM disturbance.
    private var staggerActive: Set<Int> = []

    /// The avatars, exposed so a host can set a shared camera on each renderer.
    public var avatarsForCamera: [Avatar] { avatars }

    /// The postural yield layer for `avatarIndex`, if postural yield is enabled.
    public func posturalLayer(forAvatar avatarIndex: Int) -> PosturalContactLayer? {
        posturalLayers[avatarIndex]
    }

    /// The stagger shove solver state for `avatarIndex` (a copy), if stagger is enabled.
    public func staggerSolver(forAvatar avatarIndex: Int) -> StaggerShoveSolver? {
        staggerSolvers[avatarIndex]
    }

    /// The capture-step controller for `avatarIndex`, if stagger is enabled.
    public func captureStepController(forAvatar avatarIndex: Int) -> CaptureStepController? {
        captureSteppers[avatarIndex]
    }

    /// The arm-counterbalance layer for `avatarIndex`, if the brace is enabled.
    public func armCounterbalanceLayer(forAvatar avatarIndex: Int) -> ArmCounterbalanceLayer? {
        armLayers[avatarIndex]
    }

    /// - Parameters:
    ///   - avatars: Crowd avatars managed and stepped together.
    ///   - driver: Motion driver advancing root transforms and animation clips.
    ///   - group: Optional cross-avatar SpringBone contact group.
    ///   - fps: Fixed simulation frame rate used to derive the per-frame timestep.
    ///   - bodyContactMargin: enables Component A (contact-aware clamp) — the max
    ///     torso overlap allowed. `nil` leaves the driver's separation untouched.
    ///   - postural: enables Component B (postural yield) with these params; a
    ///     `PosturalContactLayer` is built and bound per avatar. `nil` ⇒ off.
    ///   - stagger: enables the stagger shove (design 2026-07-07) with these params;
    ///     a `StaggerShoveSolver` + `CaptureStepController` (committed arrest
    ///     defaults — the configuration the ~0.2 m/s capacity was validated with)
    ///     is built per avatar, dormant until first contact. `nil` ⇒ off.
    ///   - armCounterbalance: enables the arm brace (Component C) with these params;
    ///     an `ArmCounterbalanceLayer` is built and bound per avatar, driven each
    ///     frame by that avatar's balance residual (Phase 0f). Requires the stagger
    ///     channel (its `CaptureStepController` provides the balance read); with
    ///     stagger off the layers exist but never see a non-zero intensity.
    ///     `nil` ⇒ off.
    public init(avatars: [Avatar], driver: CrowdMotionDriver, group: SpringBoneContactGroup?, fps: Float,
                bodyContactMargin: Float? = nil, postural: PosturalContactParams? = nil,
                stagger: StaggerShoveParams? = nil, armCounterbalance: ArmCounterbalanceParams? = nil) {
        self.avatars = avatars
        self.driver = driver
        self.group = group
        self.dt = fps > 0 ? 1.0 / fps : 1.0 / 60.0
        self.bodyContactMargin = bodyContactMargin
        if let postural = postural {
            var layers: [Int: PosturalContactLayer] = [:]
            for avatar in avatars {
                let layer = PosturalContactLayer(params: postural)
                layer.initialize(with: avatar.model)
                layers[avatar.index] = layer
            }
            self.posturalLayers = layers
        } else {
            self.posturalLayers = [:]
        }
        self.staggerParams = stagger
        if let stagger = stagger {
            for avatar in avatars {
                staggerSolvers[avatar.index] = StaggerShoveSolver(params: stagger)
                var stepParams = CaptureStepParams()
                stepParams.captureDistance = CaptureStepParams.committedCaptureDistanceMax
                stepParams.stepDamping = CaptureStepParams.committedStepDampingMin
                captureSteppers[avatar.index] = CaptureStepController(params: stepParams)
            }
        }
        if let armCounterbalance = armCounterbalance {
            var layers: [Int: ArmCounterbalanceLayer] = [:]
            for avatar in avatars {
                let layer = ArmCounterbalanceLayer(params: armCounterbalance)
                layer.initialize(with: avatar.model)
                layers[avatar.index] = layer
            }
            self.armLayers = layers
        } else {
            self.armLayers = [:]
        }
        // Snapshot each root's authored (bind) translation so scripted motion is
        // applied additively and never loses the model's base pose.
        var bases: [Int: [ObjectIdentifier: SIMD3<Float>]] = [:]
        for avatar in avatars {
            var perRoot: [ObjectIdentifier: SIMD3<Float>] = [:]
            for root in avatar.model.nodes where root.parent == nil {
                perRoot[ObjectIdentifier(root)] = root.translation
            }
            bases[avatar.index] = perRoot
        }
        self.baseTranslations = bases
    }

    /// Phase 0 (pose all) + Phase 1+2 (exchange). `frameTime` is normalized [0,1].
    public func step(frameTime: Float) {
        let driverHalfSep = placement == nil ? driver.halfSeparation(at: frameTime) : 0

        if let previousTime, frameTime < previousTime, reactions?.submittedTick == nil {
            reactions?.reset()
        }
        guard reactions?.beginTick() != false else { return }
        previousTime = frameTime
        reactions?.restore()
        for pose in placed {
            if pose.node.translation == pose.placedTranslation { pose.node.translation = pose.translation }
            if pose.node.rotation.vector == pose.placedRotation.vector { pose.node.rotation = pose.rotation }
        }
        placed.removeAll(keepingCapacity: true)
        let placement = self.placement
        // World-space torso capsules from the CURRENT (previous-frame-committed)
        // world matrices — the one-frame-lagged partner geometry (design §4) both
        // the clamp and the postural feed read. Gathered only when a component
        // needs it, so the default path stays untouched.
        let needsTorsos = bodyContactMargin != nil || !posturalLayers.isEmpty || staggerParams != nil
        var torsos: [Int: CapsuleCollider] = [:]
        if placement == nil && (bodyContactMargin != nil || (needsTorsos && reactions == nil)) {
            for avatar in avatars {
                if let t = SpringBoneContactColliderSet.worldTorsoCapsule(model: avatar.model) {
                    torsos[avatar.index] = t
                }
            }
        }

        // Component A: raise the shared placement radius so the closest torso pair
        // overlaps by at most `bodyContactMargin` (the driver still governs when it
        // is already beyond the contact floor). Skipped on the first frame: there is
        // no committed-pose measurement to correct against yet — the lagged torsos
        // still reflect the un-placed bind pose (all roots coincident at origin ⇒
        // overlap ≈ 2·r), so clamping against them would kick frame 0's placement
        // outward by ≈(2r − margin)/chordFactor for exactly one frame, a visible
        // pop at video start.
        let halfSep: Float
        if placement == nil, let margin = bodyContactMargin, let lastHalfSep = lastAppliedHalfSeparation {
            halfSep = CrowdContactClamp.clampedHalfSeparation(
                driverHalfSep: driverHalfSep,
                lastAppliedHalfSep: lastHalfSep,
                torsos: avatars.map { torsos[$0.index] },
                avatarCount: avatars.count, margin: margin)
        } else {
            halfSep = driverHalfSep
        }
        lastAppliedHalfSeparation = placement == nil ? halfSep : nil

        for avatar in avatars {
            // Phase 0a: animation (applies to bones + internal updateNodeTransforms).
            armLayers[avatar.index]?.restoreBasePose(in: avatar.model)
            avatar.player.update(deltaTime: dt, model: avatar.model, deferConstraints: true)
            avatar.player.applyMorphWeights(to: avatar.renderer.expressionController)
            // Phase 0b: scripted placement/motion on the scene root(s), via T/R/S.
            if let placement {
                let pose = placement(avatar.index, frameTime)
                let yaw = simd_quatf(angle: pose.heading, axis: SIMD3<Float>(0, 1, 0))
                for root in avatar.model.nodes where root.parent == nil {
                    let t = root.translation, q = root.rotation
                    root.translation = pose.motion == .absolute ? pose.translation : t + pose.translation
                    root.rotation = pose.motion == .absolute ? yaw : yaw * q
                    placed.append(RootPose(node: root, translation: t, rotation: q,
                                           placedTranslation: root.translation, placedRotation: root.rotation))
                }
            } else {
                let offset = CrowdPlacement.rootTranslation(
                    avatarIndex: avatar.index, avatarCount: avatars.count, halfSeparation: halfSep)
                let bases = baseTranslations[avatar.index] ?? [:]
                for root in avatar.model.nodes where root.parent == nil {
                    let base = bases[ObjectIdentifier(root)] ?? .zero
                    root.translation = base + offset
                }
            }
            avatar.model.updateNodeTransforms()
        }

        // Host paths have no shared radius. Correct pairs before any observer or
        // physical response reads the new placement, including frame zero.
        if placement != nil, let margin = bodyContactMargin { separate(margin: margin) }
        if (!posturalLayers.isEmpty || staggerParams != nil) && (placement != nil || reactions != nil) {
            for avatar in avatars {
                torsos[avatar.index] = SpringBoneContactColliderSet.worldTorsoCapsule(model: avatar.model)
            }
        }
        if let reactions {
            var models: [Int: VRMModel] = [:]
            for avatar in avatars { models[avatar.index] = avatar.model }
            reactions.advance(models: models, dt: dt)
        }
        for avatar in avatars {
            var brace: ArmCounterbalanceLayer?
            if let layer = posturalLayers[avatar.index] {
                layer.partnerTorso = nearestPartnerTorso(of: avatar.index, torsos: torsos)
            }
            // Phase 0d: postural yield in the kinematic phase — writes the leaned
            // spine/chest BEFORE the spring solver (in drawComposite) runs, so the
            // chest's spring bones inherit the lean (design §3/§3.1). Direct
            // post-multiply onto the animated pose, then re-propagate for the snapshot.
            if let layer = posturalLayers[avatar.index] {
                layer.update(deltaTime: dt, context: AnimationContext())
                layer.applyDirect(to: avatar.model)
                avatar.model.updateNodeTransforms()
            }
            // Phase 0e: stagger shove + capture step (design 2026-07-07 §3).
            // Dormant until this avatar's first contact so Phase 0b's scripted
            // approach never reads as a CoM disturbance; from onset, the
            // rate-limited shove displaces the scene root and the capture-step
            // controller absorbs it by holding the planted feet and stepping.
            // Runs after 0d so the penetration signal is the lean-relieved one
            // and the spring snapshot sees the stepped pose.
            // Depth is the torso-pair surface overlap -- the same quantity
            // Component A's clamp measures -- rather than the chest point's
            // penetration into the partner capsule: the chest bone lies ON its
            // own torso capsule axis (torsoCollider is spine->chest), so that
            // signal is structurally zero at the clamp's contact floor, where
            // depth = bodyContactMargin. `mine` is recomputed fresh from this
            // avatar's just-updated pose (not the one-frame-stale `torsos`
            // snapshot) so it reflects 0d's lean and never spuriously overlaps
            // an unplaced partner. Host placement and reactions use a common
            // current-tick snapshot. The original ring demo retains its lag.
            var captureOwnsFeet = false
            if staggerParams != nil {
                var depth: Float = 0
                var pushDirXZ = SIMD2<Float>.zero
                if let partner = nearestPartnerTorso(of: avatar.index, torsos: torsos),
                   let mine = SpringBoneContactColliderSet.worldTorsoCapsule(model: avatar.model) {
                    let pts = CrowdContactClamp.closestPoints(mine.p0, mine.p1, partner.p0, partner.p1)
                    depth = max(0, mine.radius + partner.radius - simd_length(pts.onA - pts.onB))
                    let away = pts.onA - pts.onB
                    pushDirXZ = SIMD2<Float>(away.x, away.z)
                }
                if depth > 0 { staggerActive.insert(avatar.index) }
                if staggerActive.contains(avatar.index), let controller = captureSteppers[avatar.index] {
                    let offset = staggerSolvers[avatar.index]?.update(depth: depth, pushDirXZ: pushDirXZ, dt: dt) ?? .zero
                    if offset != .zero {
                        for root in avatar.model.nodes where root.parent == nil {
                            root.translation.x += offset.x
                            root.translation.z += offset.y
                        }
                        avatar.model.updateNodeTransforms()
                    }
                    if depth == 0 && offset == .zero {
                        // The landing frame still belongs to capture, even when the swing ends.
                        captureOwnsFeet = controller.isEnabled && controller.isSwinging
                        if controller.finishCapture(deltaTime: dt, model: avatar.model) {
                            staggerActive.remove(avatar.index)
                            avatar.footIK?.reset()
                        }
                    } else {
                        captureOwnsFeet = controller.isEnabled
                        controller.update(deltaTime: dt, model: avatar.model)
                        avatar.model.updateNodeTransforms()
                    }
                }
                // Phase 0f: let the brace decay independently of the leg handoff.
                if let layer = armLayers[avatar.index],
                   staggerActive.contains(avatar.index) || layer.currentPose.isActive {
                    let balance = captureSteppers[avatar.index]?.lastBalance
                    let residual = max(0, -(balance?.margin ?? 0))
                    layer.intensity = min(residual / Self.fullBraceResidual, 1)
                    layer.fallDirXZ = balance?.imbalanceDirection ?? .zero
                    layer.update(deltaTime: dt, context: AnimationContext())
                    if reactions == nil {
                        layer.applyDirect(to: avatar.model)
                        avatar.model.updateNodeTransforms()
                    } else {
                        brace = layer
                    }
                }
            }
            if !captureOwnsFeet, let ik = avatar.footIK {
                ik.applyAfterPose(to: avatar.model, deltaTime: dt, context: AnimationContext())
            }
            reactions?.compose(id: avatar.index, model: avatar.model, dt: dt, brace: brace)
            // Constraints follow the final pose even for avatars without an active clip.
            avatar.model.withLock {
                avatar.player.solveConstraintsLocked(on: avatar.model)
            }
            reactions?.didConstrain(id: avatar.index)
        }
        for i in placed.indices {
            placed[i].placedTranslation = placed[i].node.translation
            placed[i].placedRotation = placed[i].node.rotation
        }
        // Phase 1+2: snapshot all (post-motion, post-yield poses), inject union-minus-self.
        group?.exchange()
    }

    /// Split horizontal correction equally. Re-measure after each correction
    /// because a third participant can move either member of an earlier pair.
    private func separate(margin: Float) {
        for _ in 0..<8 {
            var changed = false
            for (i, a) in avatars.enumerated() {
                for b in avatars[(i + 1)...] {
                    guard let ca = SpringBoneContactColliderSet.worldTorsoCapsule(model: a.model),
                          let cb = SpringBoneContactColliderSet.worldTorsoCapsule(model: b.model) else { continue }
                    let pts = CrowdContactClamp.closestPoints(ca.p0, ca.p1, cb.p0, cb.p1)
                    let v = pts.onA - pts.onB
                    let radius = ca.radius + cb.radius - margin
                    guard radius > 0, simd_length(v) < radius - 1e-5 else { continue }
                    let flat = SIMD3<Float>(v.x, 0, v.z)
                    let axis = simd_length(flat) > 1e-6 ? simd_normalize(flat) : SIMD3<Float>(1, 0, 0)
                    let move = axis * (sqrt(max(0, radius * radius - v.y * v.y)) - simd_length(flat)) * 0.5
                    for root in a.model.nodes where root.parent == nil { root.translation += move }
                    for root in b.model.nodes where root.parent == nil { root.translation -= move }
                    a.model.updateNodeTransforms()
                    b.model.updateNodeTransforms()
                    changed = true
                }
            }
            if !changed { break }
        }
    }

    /// The nearest OTHER avatar's torso capsule to `avatarIndex`, by capsule-midpoint
    /// distance. `nil` when this or every other avatar lacks a torso.
    private func nearestPartnerTorso(of avatarIndex: Int, torsos: [Int: CapsuleCollider]) -> CapsuleCollider? {
        guard let mine = torsos[avatarIndex] else { return nil }
        let myMid = (mine.p0 + mine.p1) * 0.5
        var best: CapsuleCollider?
        var bestDist = Float.greatestFiniteMagnitude
        for avatar in avatars where avatar.index != avatarIndex {
            guard let t = torsos[avatar.index] else { continue }
            let d = simd_length((t.p0 + t.p1) * 0.5 - myMid)
            if d < bestDist { bestDist = d; best = t }
        }
        return best
    }

    /// Phase 3: composite every avatar into `color`/`depth` in one shared compute pass
    /// and one shared render pass (keeping MSAA color/depth on-chip in tile memory
    /// across all avatars and resolving once at the end of the pass). The pass
    /// clears color and depth, resolves color into the descriptor's resolve texture
    /// when one is set (stores it otherwise), and discards depth.
    @MainActor
    public func drawComposite(color: MTLTexture, depth: MTLTexture,
                              commandBuffer: MTLCommandBuffer, renderPassDescriptor: MTLRenderPassDescriptor) {
        let resolves = renderPassDescriptor.colorAttachments[0].resolveTexture != nil
        renderPassDescriptor.colorAttachments[0].loadAction = .clear
        renderPassDescriptor.depthAttachment.loadAction = .clear
        renderPassDescriptor.colorAttachments[0].storeAction = resolves ? .multisampleResolve : .store
        renderPassDescriptor.depthAttachment.storeAction = .dontCare
        VRMRenderer.drawComposite(
            renderers: avatars.map(\.renderer),
            to: color,
            depth: depth,
            commandBuffer: commandBuffer,
            renderPassDescriptor: renderPassDescriptor
        )
    }
}
