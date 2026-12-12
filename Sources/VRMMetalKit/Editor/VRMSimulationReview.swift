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

/// Which spring setup a review runs.
public enum VRMSpringVariant: String, Sendable, Codable, CaseIterable {
    /// Exactly what the file says: no synthesised colliders, no joint clamps.
    case authored
    /// What VRMMetalKit runs by default: the authored setup plus synthesised body colliders
    /// and the renderer's ``VRMRenderer/springBoneOverride``.
    case runtimeFixes
}

/// Limits a review judges a simulation by. Lengths are metres.
public struct VRMSimulationTolerances: Sendable, Equatable, Codable {
    /// Largest joint movement in one frame, relative to the strand's anchor, as a fraction
    /// of the strand's length. Scaled by the timestep; the value is for 60 Hz.
    public var excursionFraction: Float = 0.35
    /// Largest movement of hair at the scalp relative to the bone the strand hangs from.
    public var scalpSeparation: Float = 0.005
    /// Vertices within this fraction of the strand's length of its first joint count as "at the scalp".
    public var scalpBand: Float = 0.12
    /// Depth of a joint's hit sphere inside a collider it is assigned to.
    public var penetrationDepth: Float = 0.003
    /// Seconds a penetration must last to be reported.
    public var penetrationDuration: Double = 0.2
    /// Largest change of a segment's length, as a fraction of its rest length.
    public var stretchFraction: Float = 0.05

    public init() {}
}

/// One problem a review found.
public struct VRMSimulationFinding: Sendable, Equatable, Codable {
    public enum Kind: String, Sendable, Codable {
        case nonFiniteTransform, strandExcursion, scalpSeparation, persistentPenetration, segmentStretch
    }

    /// What has to change to remove the problem, as far as the recorded data shows.
    public enum Cause: String, Sendable, Codable {
        /// The file's own data: skin weights, a rest pose that already overlaps, a spring
        /// whose colliders are missing.
        case authoredSetup
        /// A collider VRMMetalKit synthesised at load overlaps the strand at rest, holds it
        /// where its segments cannot reach, or conflicts with another collider. The file is not
        /// at fault, and other runtimes will not show it.
        case runtimeAugmentation
        /// The solver broke a constraint it was given.
        case solver
        /// The recorded data does not separate the two.
        case undetermined
    }

    public var kind: Kind
    public var cause: Cause
    /// First frame over the tolerance.
    public var frame: Int
    /// Frame with the largest value.
    public var worstFrame: Int
    public var spring: String
    public var joint: Int
    public var jointName: String
    /// The collider involved, as an index into the authored colliders followed by the
    /// synthesised ones.
    public var collider: Int?
    public var value: Float
    public var tolerance: Float
    public var detail: String
}

/// Everything needed to repeat a review and to see what it looked at.
public struct VRMSimulationRecording: Sendable, Equatable, Codable {
    public struct Joint: Sendable, Equatable, Codable {
        public var spring: String
        public var node: Int
        public var name: String
        public var stiffness, gravityPower, dragForce, hitRadius: Float
        public var gravityDir: SIMD3<Float>
    }

    public struct Frame: Sendable, Equatable, Codable {
        public var index: Int
        public var time: Double
        /// Pose and active expressions.
        public var pose: VRMReviewPose
        /// World position of each entry of ``VRMSimulationRecording/joints``, metres.
        public var positions: [SIMD3<Float>]
    }

    public var motion: String
    public var variant: VRMSpringVariant
    public var modelRevision: VRMModelRevision
    /// Seconds per frame.
    public var timestep: Double
    public var warmupSteps: Int
    public var camera: VRMReviewCamera?
    /// Joint settings as simulated.
    public var joints: [Joint]
    public var authoredColliders: Int
    /// Colliders VRMMetalKit added at run time.
    public var synthesizedColliders: Int
    /// Human-readable summary of the joint clamp in force, if any.
    public var jointOverride: String?
    public var frames: [Frame]
    public var findings: [VRMSimulationFinding]
}

/// The same motion run with and without runtime fixes.
public struct VRMSimulationComparison: Sendable, Codable {
    public var authored: VRMSimulationRecording
    public var runtimeFixes: VRMSimulationRecording
    /// Largest distance between matching joints in matching frames, metres.
    public var largestJointDistance: Float

    /// Problems the fixes remove.
    public var resolved: [VRMSimulationFinding] { Self.missing(from: runtimeFixes, in: authored) }
    /// Problems the fixes cause.
    public var introduced: [VRMSimulationFinding] { Self.missing(from: authored, in: runtimeFixes) }

    private static func missing(from other: VRMSimulationRecording, in recording: VRMSimulationRecording) -> [VRMSimulationFinding] {
        recording.findings.filter { finding in
            !other.findings.contains { $0.kind == finding.kind && $0.joint == finding.joint && $0.spring == finding.spring }
        }
    }
}

public enum VRMSimulationReviewError: Error, Equatable {
    case noModel
    case notRepeatable
    case invalidTiming(timestep: Double, duration: Double)
    case commandQueueUnavailable
}

extension VRMSimulationReviewError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .noModel:
            return """
            ❌ No model to review

            Suggestion: Call `renderer.loadModel(_:)` before creating a VRMSimulationReview.
            """
        case .notRepeatable:
            return """
            ❌ Renderer cannot repeat a simulation

            Its spring bones run asynchronously, so results depend on GPU timing.

            Suggestion: Create the review renderer with `RendererConfig(synchronousSpringBone: true)`.
            """
        case .invalidTiming(let timestep, let duration):
            return """
            ❌ Invalid review timing

            A timestep of \(timestep) s over \(duration) s does not give a playable number of frames.

            Suggestion: Use a timestep between 0.001 s and 0.1 s and a motion between 0 s and 600 s long.
            """
        case .commandQueueUnavailable:
            return """
            ❌ Metal command queue unavailable

            Suggestion: Release unused Metal resources and try again.
            """
        }
    }
}

/// Plays a motion frame by frame with a fixed timestep, so any frame can be reached again
/// with the same strands.
///
/// Reset puts the avatar in the motion's first pose, restarts every strand there and lets
/// it settle silently. Every later frame depends only on that state, so seeking replays
/// from it. Use a model instance of its own: the review drives the pose of the model it
/// is given.
public final class VRMSimulationReview {
    public let renderer: VRMRenderer
    public let motion: VRMReviewMotion
    /// Seconds per frame.
    public let timestep: Double
    public let warmupSteps: Int
    public var tolerances = VRMSimulationTolerances()
    /// Written into recordings.
    public var camera: VRMReviewCamera?
    /// While `true`, ``advance()`` does nothing.
    public var isPaused = false
    /// The frame the avatar is in. 0 is the settled first pose.
    public private(set) var frame = 0

    private let model: VRMModel
    private let queue: MTLCommandQueue

    /// - Throws: ``VRMSimulationReviewError`` when the renderer has no model or runs
    ///   springs asynchronously.
    public init(
        renderer: VRMRenderer,
        motion: VRMReviewMotion,
        timestep: Double = 1.0 / 60.0,
        warmupSteps: Int = 60
    ) throws {
        guard let model = renderer.model else { throw VRMSimulationReviewError.noModel }
        guard renderer.config.synchronousSpringBone else { throw VRMSimulationReviewError.notRepeatable }
        guard (0.001...0.1).contains(timestep), (0...600).contains(motion.duration) else {
            throw VRMSimulationReviewError.invalidTiming(timestep: timestep, duration: motion.duration)
        }
        guard let queue = MetalQueueFactory.makeCommandQueue(device: renderer.device) else {
            throw VRMSimulationReviewError.commandQueueUnavailable
        }
        self.renderer = renderer
        self.model = model
        self.queue = queue
        self.motion = motion
        self.timestep = timestep
        self.warmupSteps = warmupSteps
        renderer.simulationDeltaTime = timestep
        renderer.enableSpringBone = model.springBone != nil
        reset()
    }

    /// Last frame of the motion.
    public var lastFrame: Int { Int((motion.duration / timestep).rounded()) }

    /// Returns to frame 0: first pose, strands restarted and settled.
    public func reset() {
        motion.pose(0).apply(to: model, expressions: renderer.expressionController)
        // One zero-length step lets the renderer pick up pending spring edits before settling.
        simulate(step: 0)
        motion.pose(0).apply(to: model, expressions: renderer.expressionController)
        renderer.settleSpringBones(steps: warmupSteps)
        simulate(step: 0)
        renderer.uvAnimationTime = 0
        frame = 0
    }

    /// Advances one timestep unless paused. Returns the new frame.
    @discardableResult
    public func advance() -> Int {
        if !isPaused { step() }
        return frame
    }

    /// Advances one timestep even while paused.
    public func step() {
        frame += 1
        pose(at: frame).apply(to: model, expressions: renderer.expressionController)
        simulate(step: timestep)
    }

    /// Goes to `target`, replaying from frame 0 when it lies in the past.
    public func seek(to target: Int) {
        let target = max(0, target)
        if target < frame { reset() }
        while frame < target { step() }
    }

    private func pose(at frame: Int) -> VRMReviewPose { motion.pose(min(Double(frame) * timestep, motion.duration)) }

    private func simulate(step: Double) {
        guard let commandBuffer = queue.makeCommandBuffer() else { return }
        renderer.simulationDeltaTime = step
        renderer.advanceSimulation(commandBuffer: commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        renderer.simulationDeltaTime = timestep
    }

    /// Replays the whole motion and judges it. `onFrame` runs after each frame, for capture.
    ///
    /// Ends on ``lastFrame``, or back on frame 0 when `variant` is not the live setup.
    public func record(
        variant: VRMSpringVariant = .runtimeFixes,
        onFrame: (Int) throws -> Void = { _ in }
    ) throws -> VRMSimulationRecording {
        let previous = try select(variant)
        defer { restore(previous) }
        reset()
        var analysis = VRMSimulationAnalysis(model: model, tolerances: tolerances, timestep: timestep)
        var frames: [VRMSimulationRecording.Frame] = []
        while true {
            frames.append(.init(
                index: frame, time: Double(frame) * timestep, pose: pose(at: frame),
                positions: analysis.observe(frame: frame, solver: solverPositions())))
            try onFrame(frame)
            if frame >= lastFrame { break }
            step()
        }
        return VRMSimulationRecording(
            motion: motion.name, variant: variant, modelRevision: model.revision, timestep: timestep,
            warmupSteps: warmupSteps, camera: camera, joints: analysis.jointDescriptions(override: renderer.springBoneOverride),
            authoredColliders: model.springBone?.colliders.count ?? 0,
            synthesizedColliders: model.springBone?.syntheticColliders.count ?? 0,
            jointOverride: Self.describe(renderer.springBoneOverride),
            frames: frames, findings: analysis.finish())
    }

    /// Records the motion with the authored setup and with runtime fixes.
    public func compare() throws -> VRMSimulationComparison {
        let authored = try record(variant: .authored), fixed = try record(variant: .runtimeFixes)
        var largest: Float = 0
        for (a, b) in zip(authored.frames, fixed.frames) {
            for (x, y) in zip(a.positions, b.positions) { largest = max(largest, simd_distance(x, y)) }
        }
        return VRMSimulationComparison(authored: authored, runtimeFixes: fixed, largestJointDistance: largest)
    }

    private static func describe(_ override: VRMSpringBoneOverride) -> String? {
        guard !override.isNoOp else { return nil }
        let clamps = [
            ("minGravityPower", override.minGravityPower), ("maxStiffness", override.maxStiffness),
            ("maxDragForce", override.maxDragForce),
        ]
        return clamps.compactMap { name, value in value.map { "\(name)=\($0)" } }.joined(separator: " ")
    }

    private struct Setup {
        let springBone: VRMSpringBone?
        let override: VRMSpringBoneOverride
        let changed: Bool
    }

    /// Switches the live springs to `variant`. Clamps reach the solver only with a spring edit.
    private func select(_ variant: VRMSpringVariant) throws -> Setup {
        let override = renderer.springBoneOverride
        guard let springBone = model.springBone else {
            return Setup(springBone: nil, override: override, changed: false)
        }
        let wantsSynthetic = variant == .runtimeFixes
        let dropsClamps = variant == .authored && !override.isNoOp
        guard dropsClamps || wantsSynthetic == springBone.syntheticColliders.isEmpty else {
            return Setup(springBone: springBone, override: override, changed: false)
        }
        if dropsClamps { renderer.springBoneOverride = .passthrough }
        do {
            try replace(springBone, augmentColliders: wantsSynthetic)
        } catch {
            renderer.springBoneOverride = override
            throw error
        }
        return Setup(springBone: springBone, override: override, changed: true)
    }

    private func restore(_ previous: Setup) {
        guard previous.changed, let springBone = previous.springBone else { return }
        renderer.springBoneOverride = previous.override
        do {
            try replace(springBone, augmentColliders: !springBone.syntheticColliders.isEmpty)
        } catch {
            vrmLog("[VRMSimulationReview] could not restore the spring setup: \(error.localizedDescription)")
        }
        reset()
    }

    private func replace(_ springBone: VRMSpringBone, augmentColliders: Bool) throws {
        // Synthesised colliders are fitted to the current transforms.
        VRMReviewPose().apply(to: model, expressions: nil)
        try model.editAtomically { try $0.replaceSpringBone(springBone, augmentColliders: augmentColliders) }
    }

    private func solverPositions() -> [SIMD3<Float>] {
        guard let buffers = model.springBoneBuffers, let current = buffers.bonePosCurr else { return [] }
        return Array(UnsafeBufferPointer(
            start: current.contents().bindMemory(to: SIMD3<Float>.self, capacity: buffers.numBones), count: buffers.numBones))
    }
}

/// Judges a simulation as it plays. Reads node transforms, never changes them.
struct VRMSimulationAnalysis {
    private struct Strand {
        let firstBone: Int
        let name: String
        let joints: [VRMSpringJoint]
        let nodes: [VRMNode]
        let anchor: VRMNode?
        let length: Float
        let restLengths: [Float]
        let colliders: [Int]
        let scalp: [ScalpPoint]
        /// Radius per joint against synthesised colliders, where the solver has its own.
        let syntheticRadii: [Float]

        /// A joint's settings drive the segment below it, so the solver collides joint `index`
        /// with the radius of the joint above.
        func radius(_ index: Int, synthetic: Bool) -> Float {
            let radius = joints[max(index - 1, 0)].hitRadius
            return synthetic ? max(radius, syntheticRadii[safe: index] ?? 0) : radius
        }
    }

    /// A vertex at the top of a strand and where its anchor bone expects it.
    private struct ScalpPoint {
        let skin: VRMSkin
        let position: SIMD3<Float>
        let joints: SIMD4<UInt32>
        let weights: SIMD4<Float>
        let expected: SIMD3<Float>
        /// The bind position in the space of the strand's first joint.
        let inRoot: SIMD3<Float>
        /// Share of the weight that is on joints below the strand's first, 0...1.
        let lowerWeight: Float
    }

    private struct Key: Hashable {
        let kind: VRMSimulationFinding.Kind
        let strand: Int
        let joint: Int
        let collider: Int
    }

    private let model: VRMModel
    private let tolerances: VRMSimulationTolerances
    private let timestep: Double
    private let strands: [Strand]
    private let colliders: [VRMCollider]
    /// Index in ``colliders`` of the first synthesised one.
    private let firstSynthetic: Int
    private let restPenetration: [Key: Float]
    private var previous: [SIMD3<Float>] = []
    private var contactStart: [Key: Int] = [:]
    private var findings: [Key: VRMSimulationFinding] = [:]

    init(model: VRMModel, tolerances: VRMSimulationTolerances, timestep: Double) {
        self.model = model
        self.tolerances = tolerances
        self.timestep = timestep
        let springBone = model.springBone ?? VRMSpringBone()
        colliders = springBone.colliders + springBone.syntheticColliders
        let bind = Self.bindMatrices(model)
        firstSynthetic = springBone.colliders.count
        let reachable = Self.reachableColliders(model, springBone)

        var syntheticRadii: [Float] = []
        if let buffers = model.springBoneBuffers, let aux = buffers.collisionAux,
           buffers.numBones >= springBone.springs.reduce(0, { $0 + $1.joints.count }) {
            let values = aux.contents().bindMemory(to: SpringBoneCollisionAux.self, capacity: buffers.numBones)
            syntheticRadii = (0..<buffers.numBones).map { values[$0].syntheticRadius }
        }

        var strands: [Strand] = []
        var firstBone = 0
        for (index, spring) in springBone.springs.enumerated() {
            // The solver reserves every joint slot, even for unresolved nodes.
            defer { firstBone += spring.joints.count }
            let nodes = spring.joints.compactMap { model.nodes[safe: $0.node] }
            guard nodes.count == spring.joints.count, !nodes.isEmpty else { continue }
            let positions = nodes.map { (bind[ObjectIdentifier($0)] ?? matrix_identity_float4x4).point(.zero) }
            let rest = zip(positions, positions.dropFirst()).map { simd_distance($0, $1) }
            strands.append(Strand(
                firstBone: firstBone,
                name: spring.name ?? "spring \(index)", joints: spring.joints, nodes: nodes, anchor: nodes[0].parent,
                length: max(rest.reduce(0, +), 1e-3), restLengths: rest,
                colliders: reachable[index] ?? [],
                scalp: Self.scalpPoints(
                    model: model, nodes: nodes, bind: bind, length: rest.reduce(0, +), band: tolerances.scalpBand),
                syntheticRadii: Array(syntheticRadii.dropFirst(firstBone).prefix(nodes.count))))
        }
        self.strands = strands

        var overlap: [Key: Float] = [:]
        for (strandIndex, strand) in strands.enumerated() {
            for jointIndex in strand.joints.indices.dropFirst() {
                let position = (bind[ObjectIdentifier(strand.nodes[jointIndex])] ?? matrix_identity_float4x4).point(.zero)
                for collider in strand.colliders {
                    guard let shape = colliders[safe: collider], let node = model.nodes[safe: shape.node],
                          let transform = bind[ObjectIdentifier(node)] else { continue }
                    overlap[Key(kind: .persistentPenetration, strand: strandIndex, joint: jointIndex, collider: collider)] =
                        Self.penetration(
                            of: position, radius: strand.radius(jointIndex, synthetic: collider >= firstSynthetic),
                            in: shape.shape, transform: transform)
                }
            }
        }
        restPenetration = overlap
    }

    /// For each spring, the colliders the solver lets its joints touch, from the solver's own masks.
    private static func reachableColliders(_ model: VRMModel, _ springBone: VRMSpringBone) -> [Int: [Int]] {
        guard let layout = model.withLock({ try? ComposedSpringBoneLayout.build(model: model, enforceCosmeticBudget: false) }) else {
            return [:]
        }
        // The layout leaves out colliders on missing nodes and synthesised planes.
        var masks: [(index: Int, mask: UInt32)] = []
        var authored = layout.authoredColliders.makeIterator(), synthetic = layout.syntheticColliders.makeIterator()
        for (index, collider) in springBone.colliders.enumerated() where model.nodes.indices.contains(collider.node) {
            if let composed = authored.next() { masks.append((index, composed.groupMask)) }
        }
        for (index, collider) in springBone.syntheticColliders.enumerated() where model.nodes.indices.contains(collider.node) {
            if case .plane = collider.shape { continue }
            if let composed = synthetic.next() { masks.append((springBone.colliders.count + index, composed.groupMask)) }
        }
        var chains = layout.chains.filter(\.sourceIsHost).makeIterator()
        var result: [Int: [Int]] = [:]
        for (index, spring) in springBone.springs.enumerated() where !spring.joints.isEmpty {
            guard let chain = chains.next() else { break }
            result[index] = masks.filter { $0.mask & chain.colliderGroupMask != 0 }.map(\.index)
        }
        return result
    }

    private static func bindMatrices(_ model: VRMModel) -> [ObjectIdentifier: float4x4] {
        var result: [ObjectIdentifier: float4x4] = [:]
        func visit(_ node: VRMNode, _ parent: float4x4) {
            var local = float4x4(node.initialRotation)
            local.columns.0 *= node.initialScale.x
            local.columns.1 *= node.initialScale.y
            local.columns.2 *= node.initialScale.z
            local.columns.3 = SIMD4(node.initialTranslation, 1)
            let world = parent * local
            result[ObjectIdentifier(node)] = world
            for child in node.children { visit(child, world) }
        }
        for node in model.nodes where node.parent == nil { visit(node, matrix_identity_float4x4) }
        return result
    }

    private static func scalpPoints(
        model: VRMModel, nodes: [VRMNode], bind: [ObjectIdentifier: float4x4], length: Float, band: Float
    ) -> [ScalpPoint] {
        guard let anchor = nodes[0].parent, let anchorBind = bind[ObjectIdentifier(anchor)],
              let rootBind = bind[ObjectIdentifier(nodes[0])] else { return [] }
        let root = rootBind.point(.zero), toAnchor = anchorBind.inverse, toRoot = rootBind.inverse
        let radius = max(length * band, 0.005)
        let members = Dictionary(nodes.enumerated().map { (ObjectIdentifier($1), $0) }, uniquingKeysWith: min)
        var result: [ScalpPoint] = []
        for node in model.nodes {
            guard let meshIndex = node.mesh, let mesh = model.meshes[safe: meshIndex],
                  let skin = node.skin.flatMap({ model.skins[safe: $0] }) else { continue }
            let depth = skin.joints.map { members[ObjectIdentifier($0)] }
            guard depth.contains(where: { $0 != nil }) else { continue }
            let palette = zip(skin.joints, skin.inverseBindMatrices).map {
                (bind[ObjectIdentifier($0)] ?? matrix_identity_float4x4) * $1
            }
            for primitive in mesh.primitives {
                guard let positions = primitive.vertexBuffer, positions.storageMode != .private,
                      let attributes = primitive.attributeBuffer, attributes.storageMode != .private,
                      primitive.vertexCount >= 0,
                      primitive.vertexCount <= positions.length / MemoryLayout<VRMPositionVertex>.stride,
                      primitive.vertexCount <= attributes.length / MemoryLayout<VRMAttributeVertex>.stride else { continue }
                let p = positions.contents().bindMemory(to: VRMPositionVertex.self, capacity: primitive.vertexCount)
                let a = attributes.contents().bindMemory(to: VRMAttributeVertex.self, capacity: primitive.vertexCount)
                for index in 0..<primitive.vertexCount {
                    let joints = a[index].joints, weights = a[index].weights
                    var own: Float = 0, lower: Float = 0, total: Float = 0
                    for slot in 0..<4 where weights[slot] > 0 && weights[slot].isFinite {
                        total += weights[slot]
                        guard let position = depth[safe: Int(joints[slot])] ?? nil else { continue }
                        own += weights[slot]
                        if position > 0 { lower += weights[slot] }
                    }
                    guard total > 0, own / total > 0.5 else { continue }
                    let world = skinned(p[index].position, joints, weights, palette)
                    guard simd_distance(world, root) < radius else { continue }
                    result.append(ScalpPoint(
                        skin: skin, position: p[index].position, joints: joints, weights: weights,
                        expected: toAnchor.point(world), inRoot: toRoot.point(world), lowerWeight: lower / total))
                }
            }
        }
        return result
    }

    private static func skinned(
        _ position: SIMD3<Float>, _ joints: SIMD4<UInt32>, _ weights: SIMD4<Float>, _ palette: [float4x4]
    ) -> SIMD3<Float> {
        var sum = SIMD3<Float>.zero, total: Float = 0
        for slot in 0..<4 where weights[slot] > 0 {
            guard let matrix = palette[safe: Int(joints[slot])] else { continue }
            sum += matrix.point(position) * weights[slot]
            total += weights[slot]
        }
        return total > 0 ? sum / total : position
    }

    /// Depth of a sphere inside a collider; zero or negative when clear. Collider sizes are
    /// not scaled by their node, as in the solver.
    static func penetration(
        of point: SIMD3<Float>, radius: Float, in shape: VRMColliderShape, transform: float4x4
    ) -> Float {
        func segmentDistance(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
            let axis = b - a, lengthSquared = simd_length_squared(axis)
            let t = lengthSquared > 1e-12 ? simd_clamp(simd_dot(point - a, axis) / lengthSquared, 0, 1) : 0
            return simd_distance(point, a + axis * t)
        }
        switch shape {
        case .sphere(let offset, let size):
            return size + radius - simd_distance(point, transform.point(offset))
        case .insideSphere(let offset, let size):
            return simd_distance(point, transform.point(offset)) + radius - size
        case .capsule(let offset, let size, let tail):
            return size + radius - segmentDistance(transform.point(offset), transform.point(tail))
        case .insideCapsule(let offset, let size, let tail):
            return segmentDistance(transform.point(offset), transform.point(tail)) + radius - size
        case .plane(let offset, let normal):
            return radius - simd_dot(point - transform.point(offset), simd_normalize(transform.direction(normal)))
        }
    }

    private mutating func report(
        _ key: Key, frame: Int, value: Float, tolerance: Float,
        cause: VRMSimulationFinding.Cause, collider: Int? = nil, detail: @autoclosure () -> String
    ) {
        let collider = collider ?? (key.collider >= 0 ? key.collider : nil)
        if var existing = findings[key] {
            guard value > existing.value || value.isNaN else { return }
            existing.value = value
            existing.worstFrame = frame
            existing.detail = detail()
            existing.cause = cause
            existing.collider = collider
            findings[key] = existing
            return
        }
        let strand = strands[key.strand]
        findings[key] = VRMSimulationFinding(
            kind: key.kind, cause: cause, frame: frame, worstFrame: frame, spring: strand.name,
            joint: strand.nodes[key.joint].index, jointName: strand.nodes[key.joint].name ?? "node \(strand.nodes[key.joint].index)",
            collider: collider, value: value, tolerance: tolerance, detail: detail())
    }

    /// Judges the current transforms and returns every joint's world position.
    mutating func observe(frame: Int, solver: [SIMD3<Float>]) -> [SIMD3<Float>] {
        var positions: [SIMD3<Float>] = []
        var relative: [SIMD3<Float>] = []
        for (strandIndex, strand) in strands.enumerated() {
            let first = strand.firstBone
            let solverMatches = solver.count >= first + strand.nodes.count
            let motionStart = relative.count
            let anchor = strand.anchor?.worldMatrix ?? matrix_identity_float4x4
            let toAnchor = anchor.inverse
            let anchorScale = max(simd_length(anchor.direction([1, 0, 0])), 1e-6)
            for (jointIndex, node) in strand.nodes.enumerated() {
                let position = node.worldMatrix.point(.zero)
                positions.append(position)
                relative.append(toAnchor.point(position) * anchorScale)
                let solverPosition = solverMatches ? solver[first + jointIndex] : position
                let finite = (position + solverPosition).sum().isFinite && node.worldMatrix.determinant.isFinite
                guard finite else {
                    report(Key(kind: .nonFiniteTransform, strand: strandIndex, joint: jointIndex, collider: -1),
                           frame: frame, value: .infinity, tolerance: 0,
                           cause: anchor.determinant.isFinite ? .solver : .undetermined,
                           detail: "world position \(position)")
                    continue
                }
                observeMotion(strandIndex, jointIndex, index: motionStart + jointIndex, relative: relative, frame: frame)
                if jointIndex > 0 {
                    observeContacts(
                        strandIndex, jointIndex, position: position,
                        solverPosition: solverMatches ? solverPosition : nil, frame: frame)
                    let rest = strand.restLengths[jointIndex - 1]
                    if solverMatches, rest > 1e-4 {
                        let length = simd_distance(solver[first + jointIndex], solver[first + jointIndex - 1])
                        let stretch = abs(length / rest - 1)
                        if stretch > tolerances.stretchFraction {
                            reportStretch(
                                strandIndex, jointIndex, solver: Array(solver[first..<(first + strand.nodes.count)]),
                                length: length, rest: rest, value: stretch, frame: frame)
                        }
                    }
                }
            }
            observeScalp(strandIndex, toAnchor: toAnchor, scale: anchorScale, frame: frame)
        }
        previous = relative
        return positions
    }

    private func origin(of collider: Int) -> VRMSimulationFinding.Cause {
        collider < firstSynthetic ? .authoredSetup : .runtimeAugmentation
    }

    /// Depth of a point inside one collider as it stands now, with the solver's radius for `joint`.
    private func depth(of point: SIMD3<Float>, joint: Int, strand: Strand, collider: Int) -> Float? {
        guard let shape = colliders[safe: collider], let node = model.nodes[safe: shape.node] else { return nil }
        return Self.penetration(
            of: point, radius: strand.radius(joint, synthetic: collider >= firstSynthetic),
            in: shape.shape, transform: node.worldMatrix)
    }

    /// Cause of colliders asking for what a strand cannot do: reach further than its segments,
    /// or be clear of two at once. The file is only at fault when they already overlap the
    /// strand in its bind pose; otherwise the motion brought them together.
    private func conflictCause(_ colliders: Int...) -> VRMSimulationFinding.Cause {
        colliders.allSatisfy { $0 < firstSynthetic } ? .undetermined : .runtimeAugmentation
    }

    /// A segment cannot keep its length while a collider pushes one end out of its reach.
    private mutating func reportStretch(
        _ strandIndex: Int, _ joint: Int, solver: [SIMD3<Float>], length: Float, rest: Float, value: Float, frame: Int
    ) {
        let strand = strands[strandIndex]
        var atRest: (collider: Int, overlap: Float)?, inMotion: (collider: Int, overlap: Float)?
        for end in [joint - 1, joint] where end > 0 {
            for collider in strand.colliders {
                guard let drawn = depth(
                        of: strand.nodes[end].worldMatrix.point(.zero), joint: end, strand: strand, collider: collider),
                      let solved = depth(of: solver[end], joint: end, strand: strand, collider: collider) else { continue }
                let overlap = restPenetration[Key(kind: .persistentPenetration, strand: strandIndex, joint: end, collider: collider)] ?? 0
                if overlap > max(tolerances.penetrationDepth, atRest?.overlap ?? 0), drawn > -tolerances.penetrationDepth {
                    atRest = (collider, overlap)
                }
                // The solver holds the joint on the surface; with its own length it would be inside.
                if drawn > max(tolerances.penetrationDepth, inMotion?.overlap ?? 0),
                   abs(solved) <= tolerances.penetrationDepth {
                    inMotion = (collider, drawn)
                }
            }
        }
        // One finding per segment, whichever colliders it meets along the way.
        let key = Key(kind: .segmentStretch, strand: strandIndex, joint: joint, collider: -1)
        let lengths = "solver segment is \(length) m, rest length \(rest) m"
        let cause: VRMSimulationFinding.Cause, detail: String
        if let atRest {
            cause = origin(of: atRest.collider)
            detail = "\(lengths); collider \(atRest.collider) overlaps it by \(atRest.overlap) m at bind pose"
        } else if let inMotion {
            cause = conflictCause(inMotion.collider)
            detail = "\(lengths); collider \(inMotion.collider) pushes the joint \(inMotion.overlap) m further than it reaches"
        } else {
            (cause, detail) = (.solver, lengths)
        }
        report(key, frame: frame, value: value, tolerance: tolerances.stretchFraction,
               cause: cause, collider: (atRest ?? inMotion)?.collider, detail: detail)
    }

    private mutating func observeMotion(_ strand: Int, _ joint: Int, index: Int, relative: [SIMD3<Float>], frame: Int) {
        guard let last = previous[safe: index], joint > 0 else { return }
        let limit = tolerances.excursionFraction * Float(timestep * 60), length = strands[strand].length
        let moved = simd_distance(relative[index], last) / length
        guard moved > limit else { return }
        report(Key(kind: .strandExcursion, strand: strand, joint: joint, collider: -1), frame: frame, value: moved,
               tolerance: limit, cause: .undetermined,
               detail: "moved \(moved * length) m in one frame relative to its anchor")
    }

    private mutating func observeContacts(
        _ strandIndex: Int, _ joint: Int, position: SIMD3<Float>, solverPosition: SIMD3<Float>?, frame: Int
    ) {
        let strand = strands[strandIndex]
        let needed = max(1, Int((simd_clamp(tolerances.penetrationDuration, 0, 600) / timestep).rounded()))
        for collider in strand.colliders {
            guard let depth = depth(of: position, joint: joint, strand: strand, collider: collider) else { continue }
            let key = Key(kind: .persistentPenetration, strand: strandIndex, joint: joint, collider: collider)
            let solverDepth = solverPosition.flatMap { self.depth(of: $0, joint: joint, strand: strand, collider: collider) }
            guard depth > tolerances.penetrationDepth else {
                contactStart[key] = nil
                continue
            }
            let start = contactStart[key] ?? frame
            contactStart[key] = start
            guard frame - start + 1 >= needed else { continue }
            let rest = restPenetration[key] ?? 0
            let cause: VRMSimulationFinding.Cause, detail: String
            if rest > tolerances.penetrationDepth {
                (cause, detail) = (origin(of: collider), "the bind pose already overlaps by \(rest) m")
            } else if let solverDepth, solverDepth <= tolerances.penetrationDepth {
                cause = conflictCause(collider)
                detail = "clear at bind pose; the solver holds the joint outside, further than its segment reaches"
            } else if let solverPosition, let other = strand.colliders.first(where: {
                // The solver resolves colliders in turn and leaves the joint on the last one's surface.
                $0 != collider
                    && abs(self.depth(of: solverPosition, joint: joint, strand: strand, collider: $0) ?? .infinity) < 1e-4
            }) {
                cause = conflictCause(collider, other)
                detail = "clear at bind pose; collider \(other) pushes the joint \(depth) m into this one"
            } else {
                (cause, detail) = (.solver, "clear at bind pose, \(depth) m deep since frame \(start)")
            }
            report(key, frame: start, value: depth, tolerance: tolerances.penetrationDepth, cause: cause, detail: detail)
        }
    }

    private mutating func observeScalp(_ strandIndex: Int, toAnchor: float4x4, scale: Float, frame: Int) {
        var palettes: [ObjectIdentifier: [float4x4]] = [:]
        guard let root = strands[strandIndex].nodes.first else { return }
        let rootToAnchor = toAnchor * root.worldMatrix
        var worst: (distance: Float, turned: Float, lower: Float) = (0, 0, 0)
        for point in strands[strandIndex].scalp {
            let palette = palettes[ObjectIdentifier(point.skin)]
                ?? zip(point.skin.joints, point.skin.inverseBindMatrices).map { $0.worldMatrix * $1 }
            palettes[ObjectIdentifier(point.skin)] = palette
            let current = toAnchor.point(Self.skinned(point.position, point.joints, point.weights, palette))
            let distance = simd_distance(current, point.expected) * scale
            if distance > worst.distance {
                worst = (distance, simd_distance(rootToAnchor.point(point.inRoot), point.expected) * scale, point.lowerWeight)
            }
        }
        guard worst.distance > tolerances.scalpSeparation else { return }
        // Where the vertex would be if it followed the first joint alone separates a root
        // that swings from weights that pull the vertex off with the rest of the strand.
        let rootAlone = worst.turned > tolerances.scalpSeparation && worst.turned > worst.distance / 2
        let share = "\(Int((worst.lower * 100).rounded()))% of its weight is on lower joints"
        report(Key(kind: .scalpSeparation, strand: strandIndex, joint: 0, collider: -1), frame: frame,
               value: worst.distance, tolerance: tolerances.scalpSeparation, cause: rootAlone ? .undetermined : .authoredSetup,
               detail: rootAlone
                   ? "the first joint's own turn moves a vertex at the root by \(worst.turned) m; \(share)"
                   : "a vertex at the root moved with the strand; \(share)")
    }

    func jointDescriptions(override: VRMSpringBoneOverride) -> [VRMSimulationRecording.Joint] {
        strands.flatMap { strand in
            zip(strand.joints, strand.nodes).map { joint, node in
                let name = node.name ?? ""
                let applies = override.jointNameMatches?(name) ?? true
                return VRMSimulationRecording.Joint(
                    spring: strand.name, node: joint.node, name: name,
                    stiffness: applies ? min(joint.stiffness, override.maxStiffness ?? .infinity) : joint.stiffness,
                    gravityPower: applies ? max(joint.gravityPower, override.minGravityPower ?? 0) : joint.gravityPower,
                    dragForce: applies ? min(joint.dragForce, override.maxDragForce ?? .infinity) : joint.dragForce,
                    hitRadius: joint.hitRadius, gravityDir: joint.gravityDir)
            }
        }
    }

    func finish() -> [VRMSimulationFinding] {
        findings.values.sorted {
            ($0.frame, $0.joint, $0.collider ?? -1, $0.kind.rawValue) < ($1.frame, $1.joint, $1.collider ?? -1, $1.kind.rawValue)
        }
    }
}
