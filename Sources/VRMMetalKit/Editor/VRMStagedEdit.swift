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

/// Every revision counter of a ``VRMModel``, read together under its lock.
///
/// Two equal values mean nothing a renderer caches changed in between.
public struct VRMModelRevision: Hashable, Sendable, Codable {
    public var topology: UInt64 = 0
    public var material: UInt64 = 0
    public var visibility: UInt64 = 0
    public var skinLayout: UInt64 = 0
    public var skinContent: UInt64 = 0
    public var physics: UInt64 = 0
    public var geometry: UInt64 = 0

    public init() {}
}

/// Why a staged edit was not committed. The live model is unchanged in every case.
public enum VRMStagedEditError: Error, Equatable {
    /// The model changed after the edit was staged in a part the edit also changes.
    /// Stage it again against the current model.
    case stale(base: VRMModelRevision, current: VRMModelRevision)
    /// The edit was already committed.
    case alreadyCommitted
    /// The closure made a change the staged path cannot transfer, such as adding a node.
    /// Build a replacement model and hand it to ``VRMPreviewSession`` instead.
    case unsupported(String)
    /// The staged values failed validation.
    case invalid(String)
}

extension VRMStagedEditError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .stale(let base, let current):
            return """
            ❌ Stale staged edit

            The model moved from \(base) to \(current) after this edit was staged.

            Suggestion: Call `stageEdit(_:)` again and commit the new result.
            """
        case .alreadyCommitted:
            return """
            ❌ Staged edit already committed

            Suggestion: Stage a new edit for each update.
            """
        case .unsupported(let reason):
            return """
            ❌ Unsupported staged edit

            Reason: \(reason)

            Suggestion: Load or make a replacement VRMModel and submit it to `VRMPreviewSession`.
            """
        case .invalid(let reason):
            return """
            ❌ Invalid staged edit

            Reason: \(reason)

            Suggestion: Check indices, counts and finite values before staging. The previous model state is still live.
            Spec: https://github.com/vrm-c/vrm-specification/tree/master/specification/VRMC_vrm-1.0
            """
        }
    }
}

extension VRMModel {
    /// The model's current revision counters, read together.
    public var revision: VRMModelRevision { withLock { revisionLocked } }

    /// Runs `body` against a private copy of this model and returns the validated result,
    /// ready to ``VRMStagedEdit/commit()``.
    ///
    /// The copy shares this model's GPU buffers, so staging is cheap; editor calls that
    /// upload geometry or textures allocate new resources without holding this model's
    /// lock. Call it from any thread. If `body` throws or validation fails, this model is
    /// untouched.
    ///
    /// Supported edits are the ones ``VRMModelEditor`` performs on existing objects:
    /// materials, textures, visibility, vertex data, bind poses, inverse bind matrices and
    /// spring bones. Structural additions throw ``VRMStagedEditError/unsupported(_:)``.
    /// Changes made directly to objects reached through `editor.model` transfer only for
    /// the category named by a matching `mark…Modified()` call.
    public func stageEdit(_ body: (VRMModelEditor) throws -> Void) throws -> VRMStagedEdit {
        var origins: [ObjectIdentifier: VRMTexture] = [:]
        let (base, copy) = try withLock {
            (revisionLocked, try cloneInstanceModelLocked(
                device: device, enableSpringBone: false, textureOrigins: &origins))
        }
        let shape = VRMStagedEdit.Shape(copy)
        let editor = VRMModelEditor(model: copy)
        let coverage = Self.coverageTextures(of: copy)
        try copy.withLock {
            try body(editor)
            try Self.rebuildMipmaps(from: coverage, in: editor)
        }
        let edit = VRMStagedEdit(target: self, base: base, editor: editor, textureOrigins: origins)
        try edit.validate(originalShape: shape)
        return edit
    }

    /// Textures whose alpha is coverage: base colour of a masked or blended material.
    private static func coverageTextures(of model: VRMModel) -> Set<Int> {
        let used = Set(model.materials.filter { $0.alphaMode != .opaque }
            .compactMap { $0.baseColorTexture.map(ObjectIdentifier.init) })
        return Set(model.textures.indices.filter { used.contains(ObjectIdentifier(model.textures[$0])) })
    }

    /// The loader averages mip levels by alpha for textures used as coverage. When an edit
    /// moves a texture in or out of that use, its levels are built again, or the preview
    /// would differ from the reloaded file wherever the texture is minified.
    /// Block-compressed textures keep their levels.
    private static func rebuildMipmaps(from before: Set<Int>, in editor: VRMModelEditor) throws {
        let after = coverageTextures(of: editor.model)
        for index in before.symmetricDifference(after) {
            guard let texture = editor.model.textures[safe: index]?.mtlTexture,
                  texture.pixelFormat == .rgba8Unorm_srgb, texture.mipmapLevelCount > 1,
                  texture.storageMode != .private else { continue }
            let rowBytes = texture.width * 4
            var pixels = Data(count: rowBytes * texture.height)
            pixels.withUnsafeMutableBytes {
                texture.getBytes($0.baseAddress!, bytesPerRow: rowBytes,
                                 from: MTLRegionMake2D(0, 0, texture.width, texture.height), mipmapLevel: 0)
            }
            try editor.replaceTexture(
                at: index, rgba8Data: pixels, width: texture.width, height: texture.height,
                alphaIsCoverage: after.contains(index), device: texture.device)
        }
    }

    /// Applies `body` as one all-or-nothing update: ``stageEdit(_:)`` then
    /// ``VRMStagedEdit/commit()``.
    ///
    /// If `body` throws or the result is invalid, the model, its revisions and the next
    /// rendered frame are exactly what they were. If another thread changed the same part
    /// of the model while `body` ran, it runs again against the newer state.
    @discardableResult
    public func editAtomically(_ body: (VRMModelEditor) throws -> Void) throws -> VRMModelRevision {
        try editAtomically(body, publish: { _ in })
    }

    @discardableResult
    func editAtomically(
        _ body: (VRMModelEditor) throws -> Void, publish: (VRMModelRevision) -> Void
    ) throws -> VRMModelRevision {
        for _ in 0..<3 {
            do {
                return try stageEdit(body).commit(publish: publish)
            } catch VRMStagedEditError.stale {
                continue
            }
        }
        return try stageEdit(body).commit(publish: publish)
    }
}

/// A validated model update that has not reached the live model yet.
///
/// ``commit()`` swaps the prepared values in under one lock hold and bumps each affected
/// revision once, so a renderer sees either the whole update or none of it. A frame that is
/// already encoded keeps the buffers and textures it was encoded with.
public final class VRMStagedEdit: @unchecked Sendable {
    /// Revision of the live model the edit was staged from.
    public let baseRevision: VRMModelRevision

    private let target: VRMModel
    private let editor: VRMModelEditor
    private let textureOrigins: [ObjectIdentifier: VRMTexture]
    private var committed = false

    internal init(
        target: VRMModel,
        base: VRMModelRevision,
        editor: VRMModelEditor,
        textureOrigins: [ObjectIdentifier: VRMTexture]
    ) {
        self.target = target
        self.baseRevision = base
        self.editor = editor
        self.textureOrigins = textureOrigins
    }

    /// `true` when the closure changed nothing.
    public var isEmpty: Bool {
        !(editor.topologyDirty || editor.materialsDirty || editor.visibilityDirty || editor.skinLayoutDirty
            || editor.skinContentDirty || editor.physicsDirty || editor.geometryDirty)
    }

    /// Publishes the update and returns the model's new revision.
    ///
    /// - Throws: ``VRMStagedEditError/stale(base:current:)`` when a part of the model this
    ///   edit changes was changed by someone else since staging, or
    ///   ``VRMStagedEditError/alreadyCommitted``. The model is unchanged in both cases.
    @discardableResult
    public func commit() throws -> VRMModelRevision {
        try commit(publish: { _ in })
    }

    fileprivate func commit(publish: (VRMModelRevision) -> Void) throws -> VRMModelRevision {
        try target.withLock {
            guard !committed else { throw VRMStagedEditError.alreadyCommitted }
            let current = target.revisionLocked
            guard !conflicts(with: current) else {
                throw VRMStagedEditError.stale(base: baseRevision, current: current)
            }
            transferLocked()
            committed = true
            let revision = target.revisionLocked
            publish(revision)
            return revision
        }
    }

    /// Edits to unrelated parts commute, so a tint staged before a bind-pose edit still commits.
    private func conflicts(with current: VRMModelRevision) -> Bool {
        (editor.topologyDirty && current.topology != baseRevision.topology)
            || (editor.materialsDirty && (current.material != baseRevision.material
                || current.topology != baseRevision.topology))
            || (editor.visibilityDirty && (current.visibility != baseRevision.visibility
                || current.topology != baseRevision.topology))
            || (editor.geometryDirty && (current.geometry != baseRevision.geometry
                || current.topology != baseRevision.topology))
            || (editor.skinContentDirty && (current.skinContent != baseRevision.skinContent
                || current.skinLayout != baseRevision.skinLayout))
            || (editor.physicsDirty && current.physics != baseRevision.physics)
    }

    // MARK: - Transfer

    private func liveTexture(_ staged: VRMTexture?) -> VRMTexture? {
        staged.map { textureOrigins[ObjectIdentifier($0)] ?? $0 }
    }

    private func transferLocked() {
        let staged = editor.model

        let textures = editor.markedMaterials ? Set(staged.textures.indices) : editor.touchedTextures
        for index in textures {
            guard let live = liveTexture(staged.textures[index]) else { continue }
            live.mtlTexture = staged.textures[index].mtlTexture
            live.sampler = staged.textures[index].sampler
        }
        let materials = editor.markedMaterials ? Set(staged.materials.indices) : editor.touchedMaterials
        for index in materials {
            target.materials[index].copyValues(from: staged.materials[index], remapTexture: liveTexture)
        }

        for address in editor.touchedPrimitives {
            let live = target.meshes[address.mesh].primitives[address.primitive]
            let source = staged.meshes[address.mesh].primitives[address.primitive]
            if live.vertexCount != source.vertexCount {
                live.firstPersonHiddenFlags = source.firstPersonHiddenFlags
                live.firstPersonHiddenFlagsBuffer = source.firstPersonHiddenFlagsBuffer
            }
            live.adoptGeometry(from: source)
        }

        let hiddenNodes = editor.markedVisibility ? Set(staged.nodes.indices) : editor.touchedNodeVisibility
        for index in hiddenNodes where target.nodes[index].isHidden != staged.nodes[index].isHidden {
            target.nodes[index].isHidden = staged.nodes[index].isHidden
        }
        let hiddenPrimitives = editor.markedVisibility ? Self.allPrimitives(of: staged) : editor.touchedPrimitiveVisibility
        for address in hiddenPrimitives {
            target.meshes[address.mesh].primitives[address.primitive].isHidden =
                staged.meshes[address.mesh].primitives[address.primitive].isHidden
        }

        for index in editor.touchedBindNodes {
            Self.rebind(target.nodes[index], to: staged.nodes[index])
        }
        for index in editor.touchedBindNodes where !Self.hasAncestor(of: index, in: editor.touchedBindNodes, nodes: target.nodes) {
            target.nodes[index].updateWorldTransform()
        }
        let skins = editor.markedSkinContent ? Set(staged.skins.indices) : editor.touchedSkins
        for index in skins {
            target.skins[index].inverseBindMatrices = staged.skins[index].inverseBindMatrices
        }

        target.publishStagedLocked(
            editor: editor,
            springBone: editor.springBoneReplaced
                ? .some((staged.springBone, staged.springBoneBuffers, staged.springBoneGlobalParams))
                : nil)
    }

    /// Moves `node` to a new bind pose and carries its current offset from the old bind
    /// pose along, so an avatar edited mid-animation keeps its pose.
    private static func rebind(_ node: VRMNode, to staged: VRMNode) {
        let translationOffset = node.translation - node.initialTranslation
        let rotationOffset = node.initialRotation.inverse * node.rotation
        let scaleRatio = node.scale / node.initialScale
        node.initialTranslation = staged.initialTranslation
        node.initialRotation = staged.initialRotation
        node.initialScale = staged.initialScale
        node.translation = staged.initialTranslation + translationOffset
        node.rotation = simd_normalize(staged.initialRotation * rotationOffset)
        node.scale = staged.initialScale * scaleRatio
        node.updateLocalMatrix()
    }

    private static func hasAncestor(of index: Int, in set: Set<Int>, nodes: [VRMNode]) -> Bool {
        var current = nodes[index].parent
        while let node = current {
            if let position = nodes.firstIndex(where: { $0 === node }), set.contains(position) { return true }
            current = node.parent
        }
        return false
    }

    private static func allPrimitives(of model: VRMModel) -> Set<VRMModelEditor.PrimitiveAddress> {
        var result = Set<VRMModelEditor.PrimitiveAddress>()
        for (meshIndex, mesh) in model.meshes.enumerated() {
            for primitiveIndex in mesh.primitives.indices {
                result.insert(VRMModelEditor.PrimitiveAddress(mesh: meshIndex, primitive: primitiveIndex))
            }
        }
        return result
    }

    // MARK: - Validation

    /// Object counts of the staging copy before the closure ran.
    internal struct Shape: Equatable {
        var nodes, materials, textures, skins: Int
        var primitives: [Int]

        init(_ model: VRMModel) {
            nodes = model.nodes.count
            materials = model.materials.count
            textures = model.textures.count
            skins = model.skins.count
            primitives = model.meshes.map(\.primitives.count)
        }
    }

    internal func validate(originalShape: Shape) throws {
        let staged = editor.model
        guard Shape(staged) == originalShape else {
            throw VRMStagedEditError.unsupported("the edit added or removed nodes, meshes, primitives, materials, textures or skins")
        }
        guard !editor.markedUntrackedStructure else {
            throw VRMStagedEditError.unsupported("markTopologyModified() and markSkinsLayoutModified() do not say what changed")
        }

        let materials = editor.markedMaterials ? Set(staged.materials.indices) : editor.touchedMaterials
        for index in materials { try Self.validate(staged.materials[index], index: index) }
        for index in editor.touchedTextures where staged.textures[index].mtlTexture == nil {
            throw VRMStagedEditError.invalid("texture \(index) has no GPU texture")
        }
        for address in editor.touchedPrimitives {
            try Self.validate(staged.meshes[address.mesh].primitives[address.primitive], address: address)
        }
        for index in editor.touchedBindNodes {
            let node = staged.nodes[index]
            let values = [node.initialTranslation, node.initialScale, node.initialRotation.imag]
            guard values.allSatisfy(Self.isFinite), node.initialRotation.real.isFinite,
                  abs(simd_length(node.initialRotation) - 1) < 1e-2,
                  node.initialScale.x != 0, node.initialScale.y != 0, node.initialScale.z != 0 else {
                throw VRMStagedEditError.invalid("bind pose of node \(index) is not a finite, invertible transform")
            }
        }
        let skins = editor.markedSkinContent ? Set(staged.skins.indices) : editor.touchedSkins
        for index in skins {
            let skin = staged.skins[index]
            guard skin.inverseBindMatrices.count == skin.joints.count else {
                throw VRMStagedEditError.invalid("skin \(index) has \(skin.inverseBindMatrices.count) inverse bind matrices for \(skin.joints.count) joints")
            }
            for matrix in skin.inverseBindMatrices where !(0..<4).allSatisfy({ column in
                (0..<4).allSatisfy { matrix[column][$0].isFinite }
            }) {
                throw VRMStagedEditError.invalid("skin \(index) has a non-finite inverse bind matrix")
            }
        }
        if editor.springBoneReplaced, let springBone = staged.springBone {
            try Self.validate(springBone, nodeCount: staged.nodes.count)
        }
    }

    private static func isFinite(_ value: SIMD3<Float>) -> Bool {
        value.x.isFinite && value.y.isFinite && value.z.isFinite
    }

    private static func validate(_ material: VRMMaterial, index: Int) throws {
        let name = material.name ?? "#\(index)"
        let color = material.baseColorFactor
        guard isFinite(SIMD3(color.x, color.y, color.z)), color.w.isFinite, (0...1).contains(color.w) else {
            throw VRMStagedEditError.invalid("material '\(name)' baseColorFactor \(color) is not finite with alpha in 0...1")
        }
        guard material.alphaCutoff.isFinite, isFinite(material.emissiveFactor),
              material.metallicFactor.isFinite, material.roughnessFactor.isFinite,
              material.normalScale.isFinite, material.occlusionStrength.isFinite else {
            throw VRMStagedEditError.invalid("material '\(name)' has a non-finite factor")
        }
        guard let mtoon = material.mtoon else { return }
        let scalars = [
            mtoon.shadingShiftFactor, mtoon.shadingToonyFactor, mtoon.giEqualizationFactor,
            mtoon.parametricRimFresnelPowerFactor, mtoon.parametricRimLiftFactor, mtoon.rimLightingMixFactor,
            mtoon.outlineWidthFactor, mtoon.outlineLightingMixFactor,
            mtoon.uvAnimationScrollXSpeedFactor, mtoon.uvAnimationScrollYSpeedFactor, mtoon.uvAnimationRotationSpeedFactor,
        ]
        let colors = [mtoon.shadeColorFactor, mtoon.matcapFactor, mtoon.parametricRimColorFactor, mtoon.outlineColorFactor]
        guard scalars.allSatisfy(\.isFinite), colors.allSatisfy(isFinite) else {
            throw VRMStagedEditError.invalid("material '\(name)' has a non-finite MToon parameter")
        }
        guard mtoon.outlineWidthFactor >= 0 else {
            throw VRMStagedEditError.invalid("material '\(name)' has a negative outline width")
        }
    }

    private static func validate(_ primitive: VRMPrimitive, address: VRMModelEditor.PrimitiveAddress) throws {
        let label = "primitive (\(address.mesh), \(address.primitive))"
        guard primitive.vertexCount > 0 else { return }
        guard let positions = primitive.vertexBuffer, primitive.attributeBuffer != nil else {
            throw VRMStagedEditError.invalid("\(label) has no vertex streams")
        }
        let pointer = positions.contents().bindMemory(to: VRMPositionVertex.self, capacity: primitive.vertexCount)
        for vertex in 0..<primitive.vertexCount where !isFinite(pointer[vertex].position) {
            throw VRMStagedEditError.invalid("\(label) vertex \(vertex) has a non-finite position")
        }
    }

    private static func validate(_ springBone: VRMSpringBone, nodeCount: Int) throws {
        for (index, spring) in springBone.springs.enumerated() {
            for joint in spring.joints {
                guard (0..<nodeCount).contains(joint.node) else {
                    throw VRMStagedEditError.invalid("spring \(index) references node \(joint.node) of \(nodeCount)")
                }
                guard joint.stiffness.isFinite, joint.gravityPower.isFinite, joint.dragForce.isFinite,
                      joint.hitRadius.isFinite, joint.hitRadius >= 0, isFinite(joint.gravityDir) else {
                    throw VRMStagedEditError.invalid("spring \(index) has a non-finite joint setting at node \(joint.node)")
                }
            }
            for group in spring.colliderGroups where !springBone.colliderGroups.indices.contains(group) {
                throw VRMStagedEditError.invalid("spring \(index) references collider group \(group) of \(springBone.colliderGroups.count)")
            }
        }
        for (index, collider) in springBone.colliders.enumerated() where !(0..<nodeCount).contains(collider.node) {
            throw VRMStagedEditError.invalid("collider \(index) references node \(collider.node) of \(nodeCount)")
        }
    }
}
