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

/// Opaque handle uniquely identifying an attached 3D cosmetic on a ``VRMModel``.
public struct VRMAttachmentHandle: Hashable, Sendable {
    public let id: UUID

    public init(id: UUID = UUID()) {
        self.id = id
    }
}

/// Local TRS transform applied to an attached cosmetic's pivot node relative to its anchor.
public struct VRMAttachmentTransform: Sendable, Equatable {
    public var translation: SIMD3<Float>
    public var rotation: simd_quatf
    public var scale: SIMD3<Float>

    public init(
        translation: SIMD3<Float> = .zero,
        rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        scale: SIMD3<Float> = SIMD3<Float>(1, 1, 1)
    ) {
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
    }

    public static let identity = VRMAttachmentTransform()

    public static func == (lhs: VRMAttachmentTransform, rhs: VRMAttachmentTransform) -> Bool {
        lhs.translation == rhs.translation
            && lhs.rotation.vector == rhs.rotation.vector
            && lhs.scale == rhs.scale
    }
}

/// Strategy used by ``VRMModel/attachSkinned(_:options:)`` to fit a skinned
/// garment's bind pose onto a target avatar's proportions.
public enum VRMProportionFitMode: Sendable, Equatable {
    /// Transfers bind frames without uniform scaling (1:1 metric fit).
    case exact
    /// Computes a single uniform garment scale and hips/torso translation from
    /// matched humanoid bone spans, baking scale into cloned geometry so LBS and DQS match.
    case proportionFit
}

/// Semantic avatar body region used by ``VRMCosmeticColliderBinding/matchingHostRegions(_:)``.
public enum VRMColliderRegion: String, CaseIterable, Hashable, Sendable {
    case head
    case neck
    case chest
    case torso
    case hips
    case leftArm
    case rightArm
    case leftLeg
    case rightLeg
}

/// Controls which host collider groups interact with an attached cosmetic's SpringBone chains.
public enum VRMCosmeticColliderBinding: Equatable, Sendable {
    /// Collide against all authored host collider groups (plus the host's synthetic swept group).
    case allHostColliders
    /// Collide only against host collider groups whose collider nodes fall in the requested regions.
    case matchingHostRegions(Set<VRMColliderRegion>)
    /// Collide only against explicit authored host collider group indices.
    case hostGroupIndices([Int])
    /// Collide only against colliders authored on the cosmetic itself (no host colliders).
    case cosmeticOnly
}

/// Configuration for attaching a ``VRMCosmeticAsset`` via ``VRMModel/attach(_:to:options:)``
/// or ``VRMModel/attachSkinned(_:options:)``.
public struct VRMAttachmentOptions: Sendable {
    /// Initial local TRS offset applied to the attachment pivot.
    public var transform: VRMAttachmentTransform
    /// First-person camera visibility override. When `nil`, `.head`-anchored rigid
    /// attachments default to `.thirdPersonOnly` and all other attachments default to `.both`.
    public var firstPersonFlag: VRMFirstPersonFlag?
    /// Explicit opt-in allowing ``VRMModel/attach(_:to:options:)`` to strip skinning attributes
    /// from a skinned `.glb` and attach it rigidly. Defaults to `false` (rejects skinned assets).
    public var rigidifySkinnedMeshes: Bool
    /// Optional MToon fallback override applied to plain PBR materials in the attached instance.
    public var mtoonFallback: VRMCosmeticMToonFallback?
    /// Proportion-fitting mode used by ``VRMModel/attachSkinned(_:options:)``.
    public var proportionFit: VRMProportionFitMode
    /// Optional set of host humanoid bones to hide beneath this cosmetic using the
    /// composable 2-bit vertex body mask (auto-cleaned on detach).
    public var bodyMaskBones: Set<VRMHumanoidBone>?
    /// Skinning weight threshold used when generating a body mask from ``bodyMaskBones``.
    public var bodyMaskWeightThreshold: Float
    /// Host collider binding policy for any SpringBone chains carried by the cosmetic.
    public var colliderBinding: VRMCosmeticColliderBinding
    /// Cumulative resource quotas enforced across host + all active attachments.
    public var limits: VRMLoaderLimits

    public init(
        transform: VRMAttachmentTransform = .identity,
        firstPersonFlag: VRMFirstPersonFlag? = nil,
        rigidifySkinnedMeshes: Bool = false,
        mtoonFallback: VRMCosmeticMToonFallback? = nil,
        proportionFit: VRMProportionFitMode = .proportionFit,
        bodyMaskBones: Set<VRMHumanoidBone>? = nil,
        bodyMaskWeightThreshold: Float = 0.25,
        colliderBinding: VRMCosmeticColliderBinding = .allHostColliders,
        limits: VRMLoaderLimits = .default
    ) {
        self.transform = transform
        self.firstPersonFlag = firstPersonFlag
        self.rigidifySkinnedMeshes = rigidifySkinnedMeshes
        self.mtoonFallback = mtoonFallback
        self.proportionFit = proportionFit
        self.bodyMaskBones = bodyMaskBones
        self.bodyMaskWeightThreshold = bodyMaskWeightThreshold
        self.colliderBinding = colliderBinding
        self.limits = limits
    }
}

/// Live side-scene instance representing an attached 3D cosmetic on a ``VRMModel``.
///
/// Conforms to ``VRMSceneContent`` so ``VRMRenderer`` renders base and attached
/// geometry through a single unified pipeline without mutating the host model's
/// `nodes`, `meshes`, `materials`, `textures`, `skins`, or `nodeLookupTable`.
public final class VRMAttachmentInstance: VRMSceneContent, @unchecked Sendable {
    public let handle: VRMAttachmentHandle
    public let name: String?
    public let anchorBone: VRMHumanoidBone?
    public weak var anchorNode: VRMNode?
    public let pivotNode: VRMNode
    public let nodes: [VRMNode]
    public let meshes: [VRMMesh]
    public let materials: [VRMMaterial]
    public let textures: [VRMTexture]
    public let skins: [VRMSkin]
    public internal(set) var firstPersonFlag: VRMFirstPersonFlag
    public internal(set) var isHidden: Bool = false
    /// Optional live dye/gradient/sheen override for hair cosmetic attachments.
    public internal(set) var hairStyle: VRMHairStyle?
    public let colliderBinding: VRMCosmeticColliderBinding
    public internal(set) var springBone: VRMSpringBone?

    /// Mesh-local weights, accessed under the host model lock.
    internal fileprivate(set) var morphWeights: [Int: [Float]] = [:]
    internal let isSkinnedAttachment: Bool
    internal let parentAttachmentHandle: VRMAttachmentHandle?
    internal let bodyMaskID: String?
    internal let secondaryRoots: [VRMNode]
    internal let estimatedBufferBytes: Int
    internal let springBoneJointCount: Int

    internal init(
        handle: VRMAttachmentHandle,
        name: String?,
        anchorBone: VRMHumanoidBone?,
        anchorNode: VRMNode?,
        pivotNode: VRMNode,
        nodes: [VRMNode],
        meshes: [VRMMesh],
        materials: [VRMMaterial],
        textures: [VRMTexture],
        skins: [VRMSkin],
        firstPersonFlag: VRMFirstPersonFlag,
        colliderBinding: VRMCosmeticColliderBinding,
        springBone: VRMSpringBone?,
        isSkinnedAttachment: Bool,
        parentAttachmentHandle: VRMAttachmentHandle?,
        bodyMaskID: String?,
        secondaryRoots: [VRMNode],
        estimatedBufferBytes: Int,
        springBoneJointCount: Int
    ) {
        self.handle = handle
        self.name = name
        self.anchorBone = anchorBone
        self.anchorNode = anchorNode
        self.pivotNode = pivotNode
        self.nodes = nodes
        self.meshes = meshes
        self.materials = materials
        self.textures = textures
        self.skins = skins
        self.firstPersonFlag = firstPersonFlag
        self.colliderBinding = colliderBinding
        self.springBone = springBone
        self.isSkinnedAttachment = isSkinnedAttachment
        self.parentAttachmentHandle = parentAttachmentHandle
        self.bodyMaskID = bodyMaskID
        self.secondaryRoots = secondaryRoots
        self.estimatedBufferBytes = estimatedBufferBytes
        self.springBoneJointCount = springBoneJointCount
    }

    internal func updateWorldTransforms() {
        pivotNode.updateWorldTransform()
        for root in secondaryRoots {
            root.updateWorldTransform()
        }
    }
}

// MARK: - VRMModel Attachment APIs

extension VRMModel {
    /// Attaches a rigid ``VRMCosmeticAsset`` to the specified humanoid anchor bone.
    ///
    /// Rejects skinned assets with ``VRMError/unsupportedSkinnedAttachment(assetName:skinCount:)``
    /// unless `options.rigidifySkinnedMeshes` is explicitly set to `true`.
    @discardableResult
    public func attach(
        _ asset: VRMCosmeticAsset,
        to bone: VRMHumanoidBone,
        options: VRMAttachmentOptions = VRMAttachmentOptions()
    ) throws -> VRMAttachmentHandle {
        let anchorNode: VRMNode = try withLock {
            guard let nodeIndex = humanoid?.getBoneNode(bone),
                  nodeIndex >= 0, nodeIndex < nodes.count else {
                throw VRMError.anchorBoneNotFound(bone: bone)
            }
            return nodes[nodeIndex]
        }
        return try attachRigid(asset, toNode: anchorNode, anchorBone: bone, options: options)
    }

    /// Attaches a rigid ``VRMCosmeticAsset`` to an explicit host or attachment scene node.
    @discardableResult
    public func attach(
        _ asset: VRMCosmeticAsset,
        toNode anchorNode: VRMNode,
        options: VRMAttachmentOptions = VRMAttachmentOptions()
    ) throws -> VRMAttachmentHandle {
        try attachRigid(asset, toNode: anchorNode, anchorBone: nil, options: options)
    }

    private func attachRigid(
        _ asset: VRMCosmeticAsset,
        toNode anchorNode: VRMNode,
        anchorBone: VRMHumanoidBone?,
        options: VRMAttachmentOptions,
        beforeLimitCheckLocked: ((VRMAttachmentHandle) -> Void)? = nil,
        onCommitLocked: ((VRMAttachmentInstance) -> Void)? = nil
    ) throws -> VRMAttachmentHandle {
        if asset.isSkinned && !options.rigidifySkinnedMeshes {
            throw VRMError.unsupportedSkinnedAttachment(
                assetName: asset.name,
                skinCount: max(1, asset.skins.count)
            )
        }

        // Off-lock preparation: clone CPU scene graph and optionally strip skinning.
        var cloned = asset.cloneScene(mtoonFallbackOverride: options.mtoonFallback)
        if asset.isSkinned && options.rigidifySkinnedMeshes {
            cloned.skins.removeAll()
            for node in cloned.nodes {
                node.skin = nil
            }
            for mesh in cloned.meshes {
                for primitive in mesh.primitives {
                    primitive.hasJoints = false
                    primitive.hasWeights = false
                    primitive.requiredPaletteSize = 0
                }
            }
        }

        let handle = VRMAttachmentHandle()
        let pivotNode = VRMNode(
            index: -1,
            name: "attachment_pivot_\(handle.id.uuidString)",
            translation: options.transform.translation,
            rotation: options.transform.rotation,
            scale: options.transform.scale
        )
        // Offline parent links keep VRMNode.parentHierarchyRevision and host anchorNode.children untouched.
        pivotNode.setParentOffline(anchorNode)
        for rootIdx in cloned.rootNodeIndices where rootIdx >= 0 && rootIdx < cloned.nodes.count {
            let root = cloned.nodes[rootIdx]
            if root.parent == nil {
                root.setParentOffline(pivotNode)
                pivotNode.children.append(root)
            }
        }

        let effectiveFPFlag = options.firstPersonFlag ?? (anchorBone == .head ? .thirdPersonOnly : .both)
        let bodyMaskID = (options.bodyMaskBones?.isEmpty == false)
            ? "attachment.\(handle.id.uuidString)"
            : nil

        // Brief locked splice into side-scene list.
        try withLock {
            beforeLimitCheckLocked?(handle)
            do {
                try validateCumulativeLimitsLocked(adding: asset, limits: options.limits)
            } catch {
                _ = hiddenHostHairRecords.removeValue(forKey: handle)
                throw error
            }

            let parentHandle = attachments.first { existing in
                existing.pivotNode === anchorNode || existing.nodes.contains { $0 === anchorNode }
            }?.handle

            let instance = VRMAttachmentInstance(
                handle: handle,
                name: asset.name,
                anchorBone: anchorBone,
                anchorNode: anchorNode,
                pivotNode: pivotNode,
                nodes: cloned.nodes,
                meshes: cloned.meshes,
                materials: cloned.materials,
                textures: cloned.textures,
                skins: cloned.skins,
                firstPersonFlag: effectiveFPFlag,
                colliderBinding: options.colliderBinding,
                springBone: cloned.springBone,
                isSkinnedAttachment: false,
                parentAttachmentHandle: parentHandle,
                bodyMaskID: bodyMaskID,
                secondaryRoots: [],
                estimatedBufferBytes: asset.estimatedBufferBytes,
                springBoneJointCount: asset.springBoneJointCount
            )
            instance.updateWorldTransforms()
            attachments.append(instance)

            if let bodyMaskID, let bones = options.bodyMaskBones {
                setBodyMaskLocked(
                    id: bodyMaskID,
                    bones: bones,
                    weightThreshold: options.bodyMaskWeightThreshold
                )
            }

            onCommitLocked?(instance)

            bumpTopologyRevisionLocked()
            if cloned.springBone != nil {
                bumpPhysicsRevisionLocked()
            }
        }

        finalizeModelLocalBounds()
        return handle
    }

    /// Updates an attached cosmetic's local TRS transform in place without detaching,
    /// re-attaching, or rebuilding renderer caches.
    @discardableResult
    public func updateTransform(
        for handle: VRMAttachmentHandle,
        translation: SIMD3<Float>? = nil,
        rotation: simd_quatf? = nil,
        scale: SIMD3<Float>? = nil
    ) -> Bool {
        let updated: Bool = withLock {
            guard let instance = attachments.first(where: { $0.handle == handle }) else {
                return false
            }
            if let translation {
                instance.pivotNode.translation = translation
                instance.pivotNode.initialTranslation = translation
            }
            if let rotation {
                instance.pivotNode.rotation = rotation
                instance.pivotNode.initialRotation = rotation
            }
            if let scale {
                instance.pivotNode.scale = scale
                instance.pivotNode.initialScale = scale
            }
            instance.pivotNode.updateLocalMatrix()
            updateAttachmentWorldTransformsLocked()
            if instance.springBone != nil {
                springBoneRevision &+= 1
            }
            return true
        }
        if updated {
            finalizeModelLocalBounds()
        }
        return updated
    }

    /// Sets a morph on one attached mesh by its zero-based target index, across all primitives.
    /// Returns false for an unknown handle, invalid mesh or target, or a non-finite weight.
    /// A weight of zero restores the target to neutral.
    @discardableResult
    public func setMorphWeight(
        _ weight: Float, for handle: VRMAttachmentHandle, mesh: Int = 0, target: Int
    ) -> Bool {
        setAttachmentMorphWeight(weight, for: handle, mesh: mesh) { _ in target }
    }

    /// Sets a morph by its exact name on one attached mesh, independently of host expressions.
    /// Missing or ambiguous names return false. Use the target index to disambiguate.
    @discardableResult
    public func setMorphWeight(
        _ weight: Float, for handle: VRMAttachmentHandle, mesh: Int = 0, targetNamed name: String
    ) -> Bool {
        setAttachmentMorphWeight(weight, for: handle, mesh: mesh) { targets in
            guard let index = targets.firstIndex(where: { $0.name == name }),
                  index == targets.lastIndex(where: { $0.name == name }) else { return nil }
            return index
        }
    }

    private func setAttachmentMorphWeight(
        _ weight: Float, for handle: VRMAttachmentHandle, mesh: Int,
        resolve: ([VRMMorphTarget]) -> Int?
    ) -> Bool {
        withLock {
            guard weight.isFinite, let instance = attachments.first(where: { $0.handle == handle }),
                  let targets = instance.meshes[safe: mesh]?.primitives.first?.morphTargets,
                  let index = resolve(targets), targets.indices.contains(index) else { return false }
            if let existing = instance.morphWeights[mesh], existing.count != targets.count { return false }
            if (instance.morphWeights[mesh]?[index] ?? 0) == weight { return true }
            instance.morphWeights[mesh, default: Array(repeating: 0, count: targets.count)][index] = weight
            if weight == 0, instance.morphWeights[mesh]?.allSatisfy({ $0 == 0 }) == true {
                instance.morphWeights.removeValue(forKey: mesh)
            }
            attachmentMorphRevision &+= 1
            return true
        }
    }

    /// Restores every mesh on this attachment to neutral. Returns false if it was detached.
    @discardableResult
    public func resetMorphWeights(for handle: VRMAttachmentHandle) -> Bool {
        withLock {
            guard let instance = attachments.first(where: { $0.handle == handle }) else { return false }
            if !instance.morphWeights.isEmpty {
                instance.morphWeights.removeAll()
                attachmentMorphRevision &+= 1
            }
            return true
        }
    }

    /// Updates the first-person visibility flag for an attached cosmetic.
    @discardableResult
    public func setFirstPersonFlag(
        _ flag: VRMFirstPersonFlag,
        for handle: VRMAttachmentHandle
    ) -> Bool {
        withLock {
            guard let instance = attachments.first(where: { $0.handle == handle }) else {
                return false
            }
            if instance.firstPersonFlag != flag {
                instance.firstPersonFlag = flag
                bumpTopologyRevisionLocked()
            }
            return true
        }
    }

    /// Shows or hides an attached cosmetic without detaching it or rebuilding render items.
    @discardableResult
    public func setHidden(_ hidden: Bool, for handle: VRMAttachmentHandle) -> Bool {
        var changed = false
        let found: Bool = withLock {
            guard let instance = attachments.first(where: { $0.handle == handle }) else {
                return false
            }
            if instance.isHidden != hidden {
                instance.isHidden = hidden
                instance.pivotNode.isHidden = hidden
                bumpVisibilityRevisionLocked()
                changed = true
            }
            return true
        }
        if changed {
            finalizeModelLocalBounds()
        }
        return found
    }

    /// Detaches the cosmetic identified by `handle` along with any nested child attachments
    /// anchored to its nodes. Returns every detached handle (empty if `handle` was not found).
    @discardableResult
    public func detach(_ handle: VRMAttachmentHandle) -> [VRMAttachmentHandle] {
        let removedHandles: [VRMAttachmentHandle] = withLock {
            guard attachments.contains(where: { $0.handle == handle }) else { return [] }

            // Collect handle plus all transitive child attachments.
            var toRemove: Set<VRMAttachmentHandle> = [handle]
            var expanded = true
            while expanded {
                expanded = false
                for inst in attachments where !toRemove.contains(inst.handle) {
                    if let parentHandle = inst.parentAttachmentHandle, toRemove.contains(parentHandle) {
                        toRemove.insert(inst.handle)
                        expanded = true
                    }
                }
            }

            var removedList: [VRMAttachmentHandle] = []
            var hadSkins = false
            var hadPhysics = false
            var restoredHairVisibility = false
            var restoredHairPhysics = false

            attachments.removeAll { inst in
                guard toRemove.contains(inst.handle) else { return false }
                removedList.append(inst.handle)
                if !inst.skins.isEmpty { hadSkins = true }
                if inst.springBone != nil { hadPhysics = true }
                if let maskID = inst.bodyMaskID {
                    removeBodyMaskLocked(id: maskID)
                }
                if let hairRecord = hiddenHostHairRecords.removeValue(forKey: inst.handle) {
                    if restoreHostHairRecordLocked(hairRecord) {
                        restoredHairVisibility = true
                    }
                    if !hairRecord.mutedSpringChainIndices.isEmpty {
                        restoredHairPhysics = true
                    }
                }
                if embeddedHairStrandSuppressors.remove(inst.handle) != nil {
                    if syncEmbeddedHairStrandSuppressionLocked() {
                        restoredHairVisibility = true
                    }
                }
                inst.pivotNode.setParentOffline(nil)
                for secRoot in inst.secondaryRoots {
                    secRoot.setParentOffline(nil)
                }
                return true
            }

            if !removedList.isEmpty {
                bumpTopologyRevisionLocked()
                if restoredHairVisibility { bumpVisibilityRevisionLocked() }
                if hadSkins { bumpSkinLayoutRevisionLocked() }
                if hadPhysics || restoredHairPhysics { bumpPhysicsRevisionLocked() }
            }
            return removedList
        }

        if !removedHandles.isEmpty {
            finalizeModelLocalBounds()
        }
        return removedHandles
    }

    /// Detaches every active cosmetic attachment and removes their body masks.
    @discardableResult
    public func detachAll() -> [VRMAttachmentHandle] {
        let removedHandles: [VRMAttachmentHandle] = withLock {
            guard !attachments.isEmpty else { return [] }
            let handles = attachments.map(\.handle)
            let hadSkins = attachments.contains { !$0.skins.isEmpty }
            let hadPhysics = attachments.contains { $0.springBone != nil }
            var restoredHairVisibility = false
            var restoredHairPhysics = false
            for inst in attachments {
                if let maskID = inst.bodyMaskID {
                    removeBodyMaskLocked(id: maskID)
                }
                if let hairRecord = hiddenHostHairRecords.removeValue(forKey: inst.handle) {
                    if restoreHostHairRecordLocked(hairRecord) {
                        restoredHairVisibility = true
                    }
                    if !hairRecord.mutedSpringChainIndices.isEmpty {
                        restoredHairPhysics = true
                    }
                }
                if embeddedHairStrandSuppressors.remove(inst.handle) != nil {
                    if syncEmbeddedHairStrandSuppressionLocked() {
                        restoredHairVisibility = true
                    }
                }
                inst.pivotNode.setParentOffline(nil)
                for secRoot in inst.secondaryRoots {
                    secRoot.setParentOffline(nil)
                }
            }
            attachments.removeAll()
            bumpTopologyRevisionLocked()
            if restoredHairVisibility { bumpVisibilityRevisionLocked() }
            if hadSkins { bumpSkinLayoutRevisionLocked() }
            if hadPhysics || restoredHairPhysics { bumpPhysicsRevisionLocked() }
            return handles
        }

        if !removedHandles.isEmpty {
            finalizeModelLocalBounds()
        }
        return removedHandles
    }

    /// Returns the live attachment instance for `handle`, if still attached.
    public func attachment(for handle: VRMAttachmentHandle) -> VRMAttachmentInstance? {
        withLock {
            attachments.first { $0.handle == handle }
        }
    }

    /// Updates world matrices for all attached side scenes from their current anchor nodes.
    public func updateAttachmentWorldTransforms() {
        withLock {
            updateAttachmentWorldTransformsLocked()
        }
    }

    internal func updateAttachmentWorldTransformsLocked() {
        for attachment in attachments {
            attachment.updateWorldTransforms()
        }
    }

    internal func validateCumulativeLimitsLocked(
        adding asset: VRMCosmeticAsset,
        limits: VRMLoaderLimits
    ) throws {
        let hostBufferBytes: Int
        if let gltfBuffers = gltf?.buffers {
            hostBufferBytes = try VRMModel.checkedSumBufferBytes(gltfBuffers.map { max(0, $0.byteLength) }, limit: limits.maxTotalBufferBytes)
        } else {
            hostBufferBytes = estimatedHostBufferBytes
        }
        let existingAttachedBytes = try VRMModel.checkedSumBufferBytes(attachments.map { max(0, $0.estimatedBufferBytes) }, limit: limits.maxTotalBufferBytes)
        let totalBytes = try VRMModel.checkedSumBufferBytes([hostBufferBytes, existingAttachedBytes, max(0, asset.estimatedBufferBytes)], limit: limits.maxTotalBufferBytes)
        if totalBytes > limits.maxTotalBufferBytes {
            throw VRMError.limitExceeded(
                kind: "totalBufferBytes",
                limit: limits.maxTotalBufferBytes,
                observed: totalBytes
            )
        }

        let mutedHostChains = mutedHostSpringChainIndices
        let hostSpringJoints = springBone?.springs.enumerated().reduce(0) { sum, pair in
            mutedHostChains.contains(pair.offset) ? sum : (sum + pair.element.joints.count)
        } ?? 0
        let existingAttachedJoints = attachments.reduce(0) { $0 + $1.springBoneJointCount }
        let totalSpringJoints = hostSpringJoints + existingAttachedJoints + asset.springBoneJointCount
        if totalSpringJoints > limits.maxSpringBones {
            throw VRMError.limitExceeded(
                kind: "springBones",
                limit: limits.maxSpringBones,
                observed: totalSpringJoints
            )
        }
    }

    // MARK: - Cosmetic Hair APIs

    /// Equips a standalone hairstyle `.glb` as a cosmetic on this avatar.
    ///
    /// Automatically chooses skinned vs. head-anchored rigid attachment, applies
    /// head-only skull/landmark fitting when available, hides the host's base hair
    /// primitives, mutes hidden host hair SpringBone chains to preserve GPU solver
    /// budget, and restores host hair cleanly when `detach(_:)` is called.
    @discardableResult
    public func attachHairCosmetic(
        _ asset: VRMCosmeticAsset,
        options: VRMHairCosmeticOptions = VRMHairCosmeticOptions()
    ) throws -> VRMAttachmentHandle {
        let matcher = options.hostHairMaterialMatcher ?? VRMHairCosmeticOptions.defaultMatchesHostHairMaterial
        var opts = options.attachmentOptions
        if opts.firstPersonFlag == nil {
            opts.firstPersonFlag = .thirdPersonOnly
        }

        var pendingHiddenPrims: [(meshIndex: Int, primitiveIndex: Int)] = []
        var pendingMutedChains: Set<Int> = []

        // Pre-compute matching host hair claims and provisionally mute matching chains inside
        // the splice lock before cumulative SpringBone limits are checked, so replacement hair
        // counts in place of base hair without any lock-gap race against concurrent detachAll().
        let beforeLimitCheck: (VRMAttachmentHandle) -> Void = { handle in
            pendingHiddenPrims.removeAll(keepingCapacity: true)
            pendingMutedChains.removeAll(keepingCapacity: true)
            guard options.hideHostHair else { return }
            let alreadyOwned = self.hostHairOwnedPrimitiveKeysLocked()
            for (meshIndex, mesh) in self.meshes.enumerated() {
                for (primIndex, prim) in mesh.primitives.enumerated() {
                    let key = "\(meshIndex):\(primIndex)"
                    guard (!prim.isHidden || alreadyOwned.contains(key)),
                          let matIdx = prim.materialIndex,
                          let mat = self.materials[safe: matIdx],
                          matcher(mat.name) else { continue }
                    pendingHiddenPrims.append((meshIndex, primIndex))
                }
            }
            if options.muteHostHairSpringBones && !pendingHiddenPrims.isEmpty {
                pendingMutedChains = self.hostHairSpringChainIndicesLocked(materialMatcher: matcher)
                if !pendingMutedChains.isEmpty {
                    self.hiddenHostHairRecords[handle] = HiddenHostHairRecord(
                        hiddenPrimitives: [],
                        mutedSpringChainIndices: pendingMutedChains
                    )
                }
            }
        }

        let onCommit: (VRMAttachmentInstance) -> Void = { instance in
            var changedVisibility = false
            var changedPhysics = false
            if options.hideHostHair {
                for entry in pendingHiddenPrims {
                    let prim = self.meshes[entry.meshIndex].primitives[entry.primitiveIndex]
                    if !prim.isHidden {
                        prim.isHidden = true
                        changedVisibility = true
                    }
                }
                self.embeddedHairStrandSuppressors.insert(instance.handle)
                if self.syncEmbeddedHairStrandSuppressionLocked() {
                    changedVisibility = true
                }
                if !pendingHiddenPrims.isEmpty {
                    self.hiddenHostHairRecords[instance.handle] = HiddenHostHairRecord(
                        hiddenPrimitives: pendingHiddenPrims,
                        mutedSpringChainIndices: pendingMutedChains
                    )
                    if !pendingMutedChains.isEmpty {
                        changedPhysics = true
                    }
                } else {
                    _ = self.hiddenHostHairRecords.removeValue(forKey: instance.handle)
                }
            }
            if let style = options.style {
                instance.hairStyle = style
                self.bumpMaterialRevisionLocked()
            }
            if changedVisibility { self.bumpVisibilityRevisionLocked() }
            if changedPhysics { self.bumpPhysicsRevisionLocked() }
        }

        if asset.isSkinned {
            return try attachSkinnedInternal(
                asset,
                options: opts,
                beforeLimitCheckLocked: beforeLimitCheck,
                onCommitLocked: onCommit
            )
        } else {
            let anchorNode: VRMNode = try withLock {
                guard let nodeIndex = humanoid?.getBoneNode(.head),
                      nodeIndex >= 0, nodeIndex < nodes.count else {
                    throw VRMError.anchorBoneNotFound(bone: .head)
                }
                return nodes[nodeIndex]
            }
            return try attachRigid(
                asset,
                toNode: anchorNode,
                anchorBone: .head,
                options: opts,
                beforeLimitCheckLocked: beforeLimitCheck,
                onCommitLocked: onCommit
            )
        }
    }

    /// Updates the live dye/gradient/sheen style on an equipped hair cosmetic without rebuilding geometry.
    @discardableResult
    public func setHairStyle(_ style: VRMHairStyle?, for handle: VRMAttachmentHandle) -> Bool {
        withLock {
            guard let instance = attachments.first(where: { $0.handle == handle }) else {
                return false
            }
            instance.hairStyle = style
            bumpMaterialRevisionLocked()
            return true
        }
    }

    /// Mutates an attached cosmetic's SpringBone configuration under the model lock
    /// and marks physics data dirty so the next renderer load, warmup, or
    /// ``VRMRenderer/commitSpringBoneChanges(warmupNewChainSteps:)`` applies the changes.
    ///
    /// - Important: `body` runs while the model lock is held; do not call other
    ///   locking `VRMModel` APIs from inside `body`.
    /// - Returns: `true` if `handle` matched an attachment carrying SpringBone data.
    @discardableResult
    public func updateSpringBone(
        for handle: VRMAttachmentHandle,
        _ body: (inout VRMSpringBone) -> Void
    ) -> Bool {
        withLock {
            guard let instance = attachments.first(where: { $0.handle == handle }),
                  var springBone = instance.springBone else {
                return false
            }
            body(&springBone)
            instance.springBone = springBone
            bumpPhysicsRevisionLocked()
            return true
        }
    }

    /// Sets ``VRMSpring/excludeSyntheticColliders`` on matching SpringBone chains of an
    /// attached cosmetic (such as wearable hair) while keeping authored colliders active.
    ///
    /// Call before ``VRMRenderer/loadModel(_:)`` / ``VRMRenderer/warmupPhysics(steps:)``
    /// or follow with ``VRMRenderer/commitSpringBoneChanges(warmupNewChainSteps:)``.
    ///
    /// - Parameters:
    ///   - exclude: `true` to skip generated body and foreign colliders while keeping
    ///     authored colliders (including the cosmetic's ``VRMCosmeticColliderBinding``).
    ///   - handle: Attachment handle returned when equipping the cosmetic.
    ///   - name: Optional spring chain name to update; pass `nil` to update every spring
    ///     on the attachment.
    /// - Returns: Number of spring chains matching `name` (or all springs when `nil`).
    @discardableResult
    public func setSpringBoneExcludeSyntheticColliders(
        _ exclude: Bool,
        for handle: VRMAttachmentHandle,
        springNamed name: String? = nil
    ) -> Int {
        withLock {
            guard let instance = attachments.first(where: { $0.handle == handle }),
                  var springBone = instance.springBone else {
                return 0
            }
            var matched = 0
            var changed = false
            for i in springBone.springs.indices {
                if let name, springBone.springs[i].name != name { continue }
                matched += 1
                if springBone.springs[i].excludeSyntheticColliders != exclude {
                    springBone.springs[i].excludeSyntheticColliders = exclude
                    changed = true
                }
            }
            if changed {
                instance.springBone = springBone
                bumpPhysicsRevisionLocked()
            }
            return matched
        }
    }

    /// Updates the live dye/gradient/sheen style on the host avatar's base hair materials.
    public func setHostHairStyle(_ style: VRMHairStyle?) {
        withLock {
            hostHairStyle = style
            bumpMaterialRevisionLocked()
        }
    }

    /// Returns the active live hair style override for the host avatar, if any.
    public var currentHostHairStyle: VRMHairStyle? {
        withLock { hostHairStyle }
    }

    /// Updates the optional cap on active hair SpringBone chains for LOD scaling.
    public func setMaxActiveHairSpringChains(_ limit: Int?) {
        withLock {
            setMaxActiveHairSpringChainsLocked(limit)
        }
    }

    internal func setMaxActiveHairSpringChainsLocked(_ limit: Int?) {
        if maxActiveHairSpringChains != limit {
            maxActiveHairSpringChains = limit
            bumpPhysicsRevisionLocked()
        }
    }

    internal func hostHairOwnedPrimitiveKeysLocked() -> Set<String> {
        var keys = Set<String>()
        for record in hiddenHostHairRecords.values {
            for entry in record.hiddenPrimitives {
                keys.insert("\(entry.meshIndex):\(entry.primitiveIndex)")
            }
        }
        return keys
    }

    internal func restoreHostHairRecordLocked(_ record: HiddenHostHairRecord) -> Bool {
        // Only unhide primitives that are no longer hidden by another active hair cosmetic.
        let stillHiddenByOther = hostHairOwnedPrimitiveKeysLocked()
        var changed = false
        for entry in record.hiddenPrimitives {
            let key = "\(entry.meshIndex):\(entry.primitiveIndex)"
            guard !stillHiddenByOther.contains(key),
                  let prim = meshes[safe: entry.meshIndex]?.primitives[safe: entry.primitiveIndex],
                  prim.isHidden else { continue }
            prim.isHidden = false
            changed = true
        }
        return changed
    }

    internal func hostHairSpringChainIndicesLocked(
        materialMatcher: (String?) -> Bool
    ) -> Set<Int> {
        guard let hostSB = springBone, !hostSB.springs.isEmpty else { return [] }
        let headNodeIndex = humanoid?.getBoneNode(.head)

        // Collect every node descending from the host's head humanoid bone.
        var headSubtreeNodeIndices = Set<Int>()
        if let headIdx = headNodeIndex, let headNode = nodes[safe: headIdx] {
            var stack: [VRMNode] = [headNode]
            while let current = stack.popLast() {
                if current.index >= 0 && headSubtreeNodeIndices.insert(current.index).inserted {
                    stack.append(contentsOf: current.children)
                }
            }
        }

        // Also identify joints referenced exclusively by hair-material primitives.
        var hairOnlyJointIndices = Set<Int>()
        var nonHairJointIndices = Set<Int>()
        for node in nodes {
            guard let meshIdx = node.mesh, let mesh = meshes[safe: meshIdx],
                  let skinIdx = node.skin, let skin = skins[safe: skinIdx] else { continue }
            let prims = mesh.primitives
            guard !prims.isEmpty else { continue }
            let hasHairPrim = prims.contains { p in
                p.materialIndex.flatMap { materials[safe: $0] }.map { materialMatcher($0.name) } ?? false
            }
            let hasNonHairPrim = prims.contains { p in
                !(p.materialIndex.flatMap { materials[safe: $0] }.map { materialMatcher($0.name) } ?? false)
            }
            for joint in skin.joints where joint.index >= 0 {
                if hasHairPrim && !hasNonHairPrim {
                    hairOnlyJointIndices.insert(joint.index)
                } else if hasNonHairPrim {
                    nonHairJointIndices.insert(joint.index)
                }
            }
        }
        hairOnlyJointIndices.subtract(nonHairJointIndices)

        var result = Set<Int>()
        for (idx, spring) in hostSB.springs.enumerated() {
            guard !spring.joints.isEmpty else { continue }
            let nameLower = (spring.name ?? "").lowercased()
            let explicitlyHairNamed = nameLower.contains("hair")
                || nameLower.contains("bang")
                || nameLower.contains("fringe")
                || nameLower.contains("ponytail")
                || nameLower.contains("twintail")
                || nameLower.contains("braid")
                || nameLower.contains("ahoge")
            let allInHeadSubtree = !headSubtreeNodeIndices.isEmpty
                && spring.joints.allSatisfy { headSubtreeNodeIndices.contains($0.node) }
            let allHairOnly = !hairOnlyJointIndices.isEmpty
                && spring.joints.allSatisfy { hairOnlyJointIndices.contains($0.node) }
            let rootNodeName = nodes[safe: spring.joints[0].node]?.name?.lowercased() ?? ""
            let rootLooksLikeHair = rootNodeName.contains("hair")
                || rootNodeName.contains("bang")
                || rootNodeName.contains("pony")
                || rootNodeName.contains("twin")
                || rootNodeName.contains("braid")
                || rootNodeName.contains("ahoge")

            if explicitlyHairNamed || allHairOnly || (allInHeadSubtree && rootLooksLikeHair) {
                result.insert(idx)
            }
        }
        return result
    }

    internal func estimateHostHeadFitLocked(
        boneToNode: [VRMHumanoidBone: VRMNode],
        bindWorlds: [ObjectIdentifier: float4x4]
    ) -> (center: SIMD3<Float>, radius: Float)? {
        if let headNode = boneToNode[.head], let sb = springBone {
            var best: (center: SIMD3<Float>, radius: Float)?
            for collider in sb.colliders where collider.node == headNode.index {
                switch collider.shape {
                case .sphere(let offset, let r), .insideSphere(let offset, let r):
                    if r >= 0.04 && r <= 0.25 {
                        if best == nil || r > best!.radius {
                            best = (offset, r)
                        }
                    }
                case .capsule(let offset, let r, let tail), .insideCapsule(let offset, let r, let tail):
                    if r >= 0.04 && r <= 0.25 {
                        let mid = (offset + tail) * 0.5
                        if best == nil || r > best!.radius {
                            best = (mid, r)
                        }
                    }
                case .plane:
                    break
                }
            }
            if let best {
                return best
            }
        }
        if let leftEye = boneToNode[.leftEye], let rightEye = boneToNode[.rightEye],
           let lMat = bindWorlds[ObjectIdentifier(leftEye)],
           let rMat = bindWorlds[ObjectIdentifier(rightEye)] {
            let lPos = SIMD3<Float>(lMat.columns.3.x, lMat.columns.3.y, lMat.columns.3.z)
            let rPos = SIMD3<Float>(rMat.columns.3.x, rMat.columns.3.y, rMat.columns.3.z)
            let ipd = simd_distance(lPos, rPos)
            if ipd > 0.02 && ipd < 0.20 {
                let radius = max(0.055, min(0.18, ipd * 1.55))
                if let headNode = boneToNode[.head], let hMat = bindWorlds[ObjectIdentifier(headNode)] {
                    let invH = simd_inverse(hMat)
                    let midWorld = (lPos + rPos) * 0.5
                    let midLocal4 = invH * SIMD4<Float>(midWorld, 1)
                    let center = SIMD3<Float>(0, midLocal4.y + radius * 0.40, midLocal4.z - radius * 0.36)
                    return (center, radius)
                }
                return (SIMD3<Float>(0, radius, -radius * 0.14), radius)
            }
        }
        if let hips = boneToNode[.hips], let head = boneToNode[.head],
           let hipsMat = bindWorlds[ObjectIdentifier(hips)],
           let headMat = bindWorlds[ObjectIdentifier(head)] {
            let span = abs(headMat.columns.3.y - hipsMat.columns.3.y)
            if span > 0.15 {
                let radius = max(0.055, min(0.18, 0.095 * (span / 0.62)))
                return (SIMD3<Float>(0, radius, -radius * 0.14), radius)
            }
        }
        return nil
    }

    internal func estimateHostHeadRadiusLocked(
        boneToNode: [VRMHumanoidBone: VRMNode],
        bindWorlds: [ObjectIdentifier: float4x4]
    ) -> Float? {
        estimateHostHeadFitLocked(boneToNode: boneToNode, bindWorlds: bindWorlds)?.radius
    }
}
