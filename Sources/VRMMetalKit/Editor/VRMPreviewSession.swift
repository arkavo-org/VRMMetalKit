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

/// How a ``VRMPreviewSession`` handled a revision.
public enum VRMPreviewOutcome: Sendable, Equatable {
    /// The revision describes what is already live.
    case unchanged
    /// The live model took the change in place; the next frame shows it.
    case patched
    /// The change needs a new model, which the next ``VRMPreviewSession/prepareFrame()``
    /// puts on screen. The reason names the first incompatible part.
    case replacing(reason: String)
    /// A newer revision got there first, so this one was discarded.
    case superseded
}

/// Counts of what a session did, for diagnosing previews that reload too often.
public struct VRMPreviewStatistics: Sendable, Equatable {
    public var unchanged = 0
    public var patched = 0
    public var replaced = 0
    public var superseded = 0
    public var failed = 0
}

/// Keeps one on-screen avatar in step with a document that is being edited.
///
/// The host numbers its document states with increasing revisions and delivers each as
/// either a full build (``submit(revision:build:)``) or a small change
/// (``update(revision:_:)``). Builds and comparisons run on the calling task, not the
/// render thread. A failed, cancelled or superseded revision leaves the avatar as it was.
///
/// ```swift
/// let session = VRMPreviewSession(renderer: renderer, model: model, revision: 1, viewport: viewport)
/// // any thread, while dragging a colour
/// try session.update(revision: 2) { try $0.mutateMaterial(at: 3) { $0.baseColorFactor = tint } }
/// // background task, after a geometry edit
/// try await session.submit(revision: 3) { try await VRMModel.load(from: package, device: device) }
/// // render thread, once per frame, before drawing
/// session.prepareFrame()
/// ```
public final class VRMPreviewSession: @unchecked Sendable {
    public let renderer: VRMRenderer
    /// Its selection follows the avatar through model replacements.
    public let viewport: VRMEditorViewport?
    /// Silent spring steps run after a replacement, or a patch that moves the rig, so strands
    /// start settled. They run inside ``prepareFrame()``, so fewer steps shorten that call
    /// and leave soft strands swinging for longer.
    public var replacementWarmupSteps: Int {
        get { stateLock.withLock { warmupSteps } }
        set { stateLock.withLock { warmupSteps = newValue } }
    }

    private var warmupSteps = 60

    private struct Publication {
        let model: ObjectIdentifier
        let modelRevision: VRMModelRevision
        let hostRevision: UInt64
    }

    /// Serialises staging. The render thread never takes it.
    private let stagingLock = NSLock()
    private let stateLock = NSLock()
    private var liveModel: VRMModel
    private var replacement: (model: VRMModel, revision: UInt64)?
    private var newestRevision: UInt64
    /// A patch moved the rig under the live model's strands.
    private var rigMoved = false
    private var publications: [Publication] = []
    private var counts = VRMPreviewStatistics()

    /// Loads `model` into `renderer` and starts tracking it as `revision`.
    /// Call from the render thread.
    public init(renderer: VRMRenderer, model: VRMModel, revision: UInt64 = 0, viewport: VRMEditorViewport? = nil) {
        self.renderer = renderer
        self.viewport = viewport
        liveModel = model
        newestRevision = revision
        if renderer.model !== model { renderer.loadModel(model) }
        publications = [Publication(
            model: ObjectIdentifier(model), modelRevision: model.revision, hostRevision: revision)]
    }

    /// The model on screen.
    public var model: VRMModel { stateLock.withLock { liveModel } }
    public var statistics: VRMPreviewStatistics { stateLock.withLock { counts } }

    /// Host revision shown by a drawn frame, or `nil` for a frame of another model or one
    /// older than the session remembers.
    public func hostRevision(of frame: VRMDrawnFrame) -> UInt64? {
        stateLock.withLock {
            publications.last { $0.model == frame.model && $0.modelRevision.isContained(in: frame.revision) }?.hostRevision
        }
    }

    /// Applies a small change to the newest model state, all or nothing.
    ///
    /// Builds started for earlier revisions do not contain this change, so they are
    /// discarded when they finish; the host's next full build must include it.
    ///
    /// - Returns: ``VRMPreviewOutcome/patched``, or ``VRMPreviewOutcome/superseded`` when
    ///   `revision` is not newer than what the session already has.
    /// - Throws: Whatever `body` throws, or ``VRMStagedEditError``. Nothing changes.
    @discardableResult
    public func update(revision: UInt64, _ body: (VRMModelEditor) throws -> Void) throws -> VRMPreviewOutcome {
        try update(revision: revision, body, didCommit: { _ in })
    }

    /// Observes the publication before a renderer can acquire the model lock.
    func update(
        revision: UInt64, _ body: (VRMModelEditor) throws -> Void, didCommit: (VRMModelRevision) -> Void
    ) throws -> VRMPreviewOutcome {
        try stagingLock.withLock {
            guard let head = claim(revision) else { return .superseded }
            do {
                var movesRig = false
                try head.editAtomically { editor in
                    let chains = Self.chains(editor.model)
                    try body(editor)
                    movesRig = !editor.touchedBindNodes.isEmpty || Self.chains(editor.model) != chains
                } publish: { modelRevision in
                    publish(head, modelRevision, revision, movesRig: movesRig)
                    didCommit(modelRevision)
                }
                return .patched
            } catch {
                countFailure()
                throw error
            }
        }
    }

    /// Builds a complete model for `revision` and makes it the preview.
    ///
    /// When the result has the same structure as the live model, only the materials,
    /// textures, vertices, bind poses and springs that differ are moved over; everything
    /// else keeps its GPU resources and animation. Otherwise the new model replaces the
    /// live one at the next ``prepareFrame()``.
    ///
    /// Run it from a background task. The builder's model belongs to the session
    /// afterwards. Cancelling the task discards the build. A source map that `build` set on
    /// the session's viewport for its model applies to the preview either way.
    ///
    /// - Throws: Whatever `build` throws, `CancellationError`, or ``VRMStagedEditError``.
    ///   The preview is unchanged.
    @discardableResult
    public func submit(
        revision: UInt64,
        build: @Sendable () async throws -> VRMModel
    ) async throws -> VRMPreviewOutcome {
        do {
            let candidate = try await build()
            try Task.checkCancellation()
            return try stage(candidate, revision: revision)
        } catch {
            countFailure()
            throw error
        }
    }

    func stage(
        _ candidate: VRMModel, revision: UInt64, didCommit: (VRMModelRevision) -> Void = { _ in }
    ) throws -> VRMPreviewOutcome {
        try stagingLock.withLock {
            try Task.checkCancellation()
            guard let head = claim(revision) else { return .superseded }
            // Compared inside the edit, against a private copy: the live model's lock is
            // held by every frame being encoded.
            var difference: VRMModelDifference?
            var movesRig = false
            do {
                try head.editAtomically { editor in
                    let found = VRMModelDifference(from: editor.model, to: candidate)
                    difference = found
                    guard found.incompatibility == nil else { throw CandidateIncompatible() }
                    let chains = Self.chains(editor.model)
                    found.apply(candidate, to: editor)
                    movesRig = !editor.touchedBindNodes.isEmpty || Self.chains(editor.model) != chains
                } publish: { modelRevision in
                    viewport?.moveSourceMap(from: candidate, to: head)
                    publish(head, modelRevision, revision, unchanged: difference?.isEmpty == true, movesRig: movesRig)
                    didCommit(modelRevision)
                }
                return difference?.isEmpty == true ? .unchanged : .patched
            } catch is CandidateIncompatible {
                stateLock.withLock {
                    replacement = (candidate, revision)
                    newestRevision = revision
                }
                return .replacing(reason: difference?.incompatibility ?? "")
            }
        }
    }

    private struct CandidateIncompatible: Error {}

    private static func chains(_ model: VRMModel) -> [[Int]] {
        model.springBone?.springs.map { $0.joints.map(\.node) } ?? []
    }

    /// The model the next change applies to, or `nil` when `revision` is too old.
    private func claim(_ revision: UInt64) -> VRMModel? {
        stateLock.withLock {
            guard revision > newestRevision else {
                counts.superseded += 1
                return nil
            }
            return replacement?.model ?? liveModel
        }
    }

    private func publish(
        _ model: VRMModel, _ modelRevision: VRMModelRevision, _ revision: UInt64,
        unchanged: Bool = false, movesRig: Bool = false
    ) {
        stateLock.withLock {
            newestRevision = revision
            // A waiting replacement settles when it goes on screen.
            if movesRig, replacement?.model !== model { rigMoved = true }
            if unchanged { counts.unchanged += 1 } else { counts.patched += 1 }
            if replacement?.model === model {
                replacement?.revision = revision
            } else {
                remember(model, modelRevision, revision)
            }
        }
    }

    private func remember(_ model: VRMModel, _ modelRevision: VRMModelRevision, _ revision: UInt64) {
        publications.append(Publication(
            model: ObjectIdentifier(model), modelRevision: modelRevision, hostRevision: revision))
        if publications.count > 64 { publications.removeFirst(publications.count - 64) }
    }

    private func countFailure() { stateLock.withLock { counts.failed += 1 } }

    /// Puts a pending replacement model on screen, and settles strands whose rig a patch
    /// moved. Call on the render thread before each draw; otherwise it does nothing.
    ///
    /// A patch that arrives between this call and the draw shows one frame with the strands'
    /// previous shape.
    ///
    /// Carried over where the new model has the same target: humanoid and named-node pose
    /// (as offsets from the bind pose), expression weights, gaze settings and the
    /// viewport's selection. The renderer's camera and lights are untouched. Spring strands
    /// restart settled in the carried pose.
    ///
    /// While another thread is inside ``update(revision:_:)`` or finishing a
    /// ``submit(revision:build:)``, the replacement waits for the next frame.
    ///
    /// - Returns: `true` when the model on screen changed. An animation player keeps
    ///   working; pass it ``model`` from now on.
    @discardableResult
    public func prepareFrame() -> Bool {
        let (waiting, settles) = stateLock.withLock {
            defer { rigMoved = false }
            return (replacement != nil, rigMoved)
        }
        if settles, renderer.enableSpringBone {
            renderer.settleSpringBones(steps: replacementWarmupSteps, keepsEarlierFrames: true)
        }
        // A change being applied right now may be meant for the waiting model, so the swap
        // leaves it to the next frame instead of making this one wait.
        guard waiting, stagingLock.try() else { return false }
        defer { stagingLock.unlock() }
        guard let next = stateLock.withLock({ replacement }) else { return false }
        let old = model
        let pose = CarriedPose(old)
        let expressions = renderer.expressionController?.assignedWeights
        let gaze = renderer.lookAtController.map { ($0.enabled, $0.target) }

        renderer.expressionController?.removeAllExpressions()
        renderer.loadModelWithoutWarmup(next.model)
        next.model.withLock { pose.apply(to: next.model) }
        if let expressions { renderer.expressionController?.assign(expressions) }
        if let gaze {
            let bones = next.model.humanoid?.humanBones
            if next.model.lookAt != nil || bones?[.leftEye] != nil || bones?[.rightEye] != nil {
                renderer.lookAtController?.enabled = gaze.0
                renderer.lookAtController?.target = gaze.1
            } else {
                renderer.lookAtController?.detach()
            }
        }
        renderer.settleSpringBones(steps: replacementWarmupSteps)
        if let selection = viewport?.overlay.selection, selection.model == ObjectIdentifier(old) {
            viewport?.overlay.selection = Self.carry(selection, from: old, to: next.model)
        }
        next.model.withLock {
            stateLock.withLock {
                liveModel = next.model
                replacement = nil
                rigMoved = false
                counts.replaced += 1
                remember(next.model, next.model.revisionLocked, next.revision)
            }
        }
        return true
    }

    /// The primitive in `new` drawn by a node and mesh of the same names with the same
    /// material. `nil` when that is missing or ambiguous.
    static func carry(_ selection: VRMSurfaceSelection, from old: VRMModel, to new: VRMModel) -> VRMSurfaceSelection? {
        guard let node = old.nodes[safe: selection.node], let mesh = old.meshes[safe: selection.mesh],
              let primitive = mesh.primitives[safe: selection.primitive] else { return nil }
        let material = primitive.materialIndex.flatMap { old.materials[safe: $0]?.name }
        var matches: [VRMSurfaceSelection] = []
        for candidate in new.nodes where candidate.name == node.name {
            guard let meshIndex = candidate.mesh, let candidateMesh = new.meshes[safe: meshIndex],
                  candidateMesh.name == mesh.name else { continue }
            for (index, other) in candidateMesh.primitives.enumerated()
            where other.materialIndex.flatMap({ new.materials[safe: $0]?.name }) == material {
                matches.append(VRMSurfaceSelection(model: new, node: candidate.index, mesh: meshIndex, primitive: index))
            }
        }
        return matches.first { $0.primitive == selection.primitive } ?? (matches.count == 1 ? matches[0] : nil)
    }
}

extension VRMModelRevision {
    /// `true` when every counter is at or before the matching one in `other`.
    func isContained(in other: VRMModelRevision) -> Bool {
        topology <= other.topology && material <= other.material && visibility <= other.visibility
            && skinLayout <= other.skinLayout && skinContent <= other.skinContent
            && physics <= other.physics && geometry <= other.geometry
    }
}

/// Node offsets from the bind pose, keyed so they survive renumbering. Nodes driven by
/// springs are left out: the new strands settle on their own.
private struct CarriedPose {
    private struct Offset {
        let translation: SIMD3<Float>
        let rotation: simd_quatf
        let scale: SIMD3<Float>
    }

    private var bones: [VRMHumanoidBone: Offset] = [:]
    private var names: [String: Offset] = [:]

    init(_ model: VRMModel) {
        model.withLock {
            let driven = Self.springDriven(model)
            let humanoid = model.humanoid?.humanBones ?? [:]
            for (bone, entry) in humanoid {
                if let node = model.nodes[safe: entry.node] { bones[bone] = Self.offset(node) }
            }
            for (name, node) in Self.uniquelyNamed(model) where !driven.contains(node.index) {
                names[name] = Self.offset(node)
            }
        }
    }

    func apply(to model: VRMModel) {
        let driven = Self.springDriven(model)
        var placed = Set<Int>()
        for (bone, entry) in model.humanoid?.humanBones ?? [:] {
            guard let node = model.nodes[safe: entry.node], let offset = bones[bone] else { continue }
            Self.place(node, offset)
            placed.insert(node.index)
        }
        for (name, node) in Self.uniquelyNamed(model) where !placed.contains(node.index) && !driven.contains(node.index) {
            if let offset = names[name] { Self.place(node, offset) }
        }
        for node in model.nodes where node.parent == nil { node.updateWorldTransform() }
    }

    private static func offset(_ node: VRMNode) -> Offset {
        Offset(translation: node.translation - node.initialTranslation,
               rotation: node.initialRotation.inverse * node.rotation,
               scale: node.scale / node.initialScale)
    }

    private static func place(_ node: VRMNode, _ offset: Offset) {
        node.translation = node.initialTranslation + offset.translation
        node.rotation = simd_normalize(node.initialRotation * offset.rotation)
        node.scale = node.initialScale * offset.scale
        node.updateLocalMatrix()
    }

    private static func springDriven(_ model: VRMModel) -> Set<Int> {
        Set(model.springBone?.springs.flatMap { $0.joints.map(\.node) } ?? [])
    }

    private static func uniquelyNamed(_ model: VRMModel) -> [String: VRMNode] {
        Dictionary(grouping: model.nodes.filter { $0.name != nil }, by: { $0.name! })
            .compactMapValues { $0.count == 1 ? $0[0] : nil }
    }
}
