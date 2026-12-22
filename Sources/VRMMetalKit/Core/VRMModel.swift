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
import Metal
import Synchronization

/// Non-fatal diagnostic recorded while loading an optional glTF or VRM extension payload.
public struct VRMLoadDiagnostic: Equatable, Hashable, Sendable {
    /// glTF/VRM extension name associated with the diagnostic (for example `"ARKAVO_hair_strands"`).
    public let extensionName: String
    /// Human-readable description of why the optional payload was skipped or adjusted.
    public let message: String

    public init(extensionName: String, message: String) {
        self.extensionName = extensionName
        self.message = message
    }
}

/// A loaded VRM avatar with GPU-resident geometry, materials, and runtime state.
///
/// `VRMModel` is the central type produced by ``load(from:device:options:)``
/// and consumed by ``VRMRenderer``. It owns the scene graph (``nodes``),
/// mesh and material arrays, textures, skinning data, optional spring-bone
/// physics state, and the VRM-specific subsystems exposed via ``humanoid``,
/// ``firstPerson``, ``lookAt``, and ``expressions``.
///
/// ## Lifecycle
/// 1. **Load** with ``VRMModel/load(from:device:options:)`` or
///    ``VRMModel/load(from:filePath:device:options:)``. Pass a Metal device to make
///    the model immediately ready for rendering; omit it to keep the model
///    CPU-only (for headless inspection or offline transforms).
/// 2. **Use** the model with ``VRMRenderer`` and the animation/expression
///    subsystems. Mutations to nodes or expression weights should be
///    coordinated via ``withLock(_:)`` when accessed from multiple threads.
/// 3. **Release** by letting the model deallocate; all Metal resources are
///    owned and freed automatically.
///
/// ## Thread Safety
/// `VRMModel` is declared `@unchecked Sendable` and coordinates concurrent
/// access via an internal `NSLock` that ``AnimationPlayer`` and ``VRMRenderer``
/// acquire automatically. Application code that mutates the model's public
/// collections (``nodes``, ``meshes``, ``materials``) from background threads
/// must do so inside ``withLock(_:)``.
///
/// ```swift
/// model.withLock {
///     model.nodes[headIndex].rotation = simd_quatf(angle: 0.1, axis: [0, 1, 0])
/// }
/// ```
///
/// - SeeAlso: ``VRMRenderer``, ``VRMLoadingOptions``, ``VRMError``.
public final class VRMModel: VRMSceneContent, @unchecked Sendable {
    // MARK: - Thread Safety
    let lock = NSLock()

    /// Runs `body` while holding the model's internal lock, serializing access with the renderer and animation player.
    public func withLock<T>(_ body: () throws -> T) rethrows -> T {
        lock.lock()
        defer { lock.unlock() }
        return try body()
    }

    // MARK: - Granular Mutation Revisions

    /// Bumped whenever scene topology changes (nodes, meshes, primitives, attachments, or pipeline-affecting material modes).
    public private(set) var topologyRevision: UInt64 = 0
    /// Bumped whenever material colors, textures, or MToon parameters change.
    public private(set) var materialRevision: UInt64 = 0
    /// Bumped whenever node or primitive visibility flags change.
    public private(set) var visibilityRevision: UInt64 = 0
    /// Bumped whenever the set of skins or any skin's joint count changes.
    public private(set) var skinLayoutRevision: UInt64 = 0
    /// Bumped whenever skin joint mappings or inverse bind matrices change without changing layout.
    public private(set) var skinContentRevision: UInt64 = 0
    /// Bumped whenever SpringBone chains or colliders change.
    public private(set) var physicsRevision: UInt64 = 0
    /// Bumped whenever vertex positions or vertex attributes change on an existing primitive.
    public private(set) var geometryRevision: UInt64 = 0

    internal func bumpTopologyRevisionLocked() { topologyRevision &+= 1 }
    internal func bumpMaterialRevisionLocked() { materialRevision &+= 1 }
    internal func bumpVisibilityRevisionLocked() { visibilityRevision &+= 1 }
    internal func bumpSkinLayoutRevisionLocked() { skinLayoutRevision &+= 1 }
    internal func bumpSkinContentRevisionLocked() { skinContentRevision &+= 1 }
    internal func bumpPhysicsRevisionLocked() {
        physicsRevision &+= 1
        springBoneRevision &+= 1
    }

    /// Both SpringBone counters, so a rolled-back replacement can restore them. Caller holds `lock`.
    internal var springBoneRevisionsLocked: (physics: UInt64, springBone: UInt64) {
        get { (physicsRevision, springBoneRevision) }
        set { (physicsRevision, springBoneRevision) = newValue }
    }

    /// All revision counters. Caller holds `lock`.
    internal var revisionLocked: VRMModelRevision {
        var revision = VRMModelRevision()
        revision.topology = topologyRevision
        revision.material = materialRevision
        revision.visibility = visibilityRevision
        revision.skinLayout = skinLayoutRevision
        revision.skinContent = skinContentRevision
        revision.physics = physicsRevision
        revision.geometry = geometryRevision
        return revision
    }

    /// Nodes whose rest transform changed since the spring solver last rebuilt. Chains that
    /// contain or hang below them restart from the new rest pose instead of keeping
    /// positions simulated for the old one.
    internal var rebindNodeIDs = Set<ObjectIdentifier>()

    /// Publishes what a ``VRMStagedEdit`` transferred: each affected revision advances by
    /// one. `springBone` is non-nil when the edit replaced the spring setup. Caller holds `lock`.
    internal func publishStagedLocked(
        editor: VRMModelEditor,
        springBone replacement: (VRMSpringBone?, SpringBoneBuffers?, SpringBoneGlobalParams?)?
    ) {
        let before = springBoneRevisionsLocked
        if let (newSpringBone, newBuffers, newParams) = replacement {
            springBone = newSpringBone
            if newSpringBone == nil {
                springBoneBuffers = nil
                springBoneGlobalParams = nil
            } else {
                // A staging copy has no solver state unless the edit built some. The next
                // rebuild needs the live state to carry motion over.
                springBoneBuffers = newBuffers ?? springBoneBuffers
                if let newParams {
                    var kept = springBoneGlobalParams ?? newParams
                    kept.numBones = newParams.numBones
                    kept.numSpheres = newParams.numSpheres
                    kept.numCapsules = newParams.numCapsules
                    kept.numPlanes = newParams.numPlanes
                    springBoneGlobalParams = kept
                }
            }
        }
        springBoneRevisionsLocked = editor.physicsDirty
            ? (before.physics &+ 1, before.springBone &+ 1)
            : before
        rebindNodeIDs.formUnion(editor.touchedBindNodes.map { ObjectIdentifier(nodes[$0]) })
        if editor.topologyDirty { topologyRevision &+= 1 }
        if editor.materialsDirty { materialRevision &+= 1 }
        if editor.visibilityDirty { visibilityRevision &+= 1 }
        if editor.skinContentDirty { skinContentRevision &+= 1 }
        if editor.geometryDirty { geometryRevision &+= 1 }
        if editor.topologyDirty || editor.geometryDirty {
            refreshModelLocalBoundsLocked()
        }
    }

    /// Runs a batch of model edits while holding the model lock once, publishing each
    /// affected revision counter once on exit.
    ///
    /// This entry point is **not atomic**. If `body` throws, edits made before the throw
    /// remain in the model and their revisions are still published, so a renderer redraws
    /// exactly what the model now holds. Use ``editAtomically(_:)`` when a failed update
    /// must leave the previous state on screen.
    public func edit<T>(_ body: (VRMModelEditor) throws -> T) rethrows -> T {
        lock.lock()
        let editor = VRMModelEditor(model: self)
        defer {
            if editor.topologyDirty { topologyRevision &+= 1 }
            if editor.materialsDirty { materialRevision &+= 1 }
            if editor.visibilityDirty { visibilityRevision &+= 1 }
            if editor.skinLayoutDirty { skinLayoutRevision &+= 1 }
            if editor.skinContentDirty { skinContentRevision &+= 1 }
            if editor.physicsDirty {
                physicsRevision &+= 1
                springBoneRevision &+= 1
            }
            rebindNodeIDs.formUnion(editor.touchedBindNodes.map { ObjectIdentifier(nodes[$0]) })
            if editor.geometryDirty {
                geometryRevision &+= 1
            }
            if editor.topologyDirty || editor.boundsDirty || editor.geometryDirty {
                refreshModelLocalBoundsLocked()
            }
            lock.unlock()
        }
        return try body(editor)
    }

    /// Marks the model's materials as modified after direct property mutations outside ``edit(_:)``.
    /// Renderers watching ``materialRevision`` will refresh expression base colors on the next draw.
    public func markMaterialsModified() {
        withLock {
            materialRevision &+= 1
        }
    }

    /// Returns a deduplicated list of every live Metal texture and buffer currently
    /// referenced by this model (base textures, material-referenced/composited textures,
    /// mesh vertex/index/morph/visibility buffers, and SpringBone GPU buffers).
    ///
    /// Hosts using Metal 4 residency sets can call this on load and whenever
    /// ``topologyRevision``, ``materialRevision``, or ``physicsRevision`` advances.
    public func liveGPUResources() -> [any MTLResource] {
        withLock {
            liveGPUResourcesLocked()
        }
    }

    internal func liveGPUResourcesLocked() -> [any MTLResource] {
        var resources: [any MTLResource] = []
        var seen = Set<ObjectIdentifier>()

        @inline(__always)
        func appendIfNew(_ resource: (any MTLResource)?) {
            guard let resource else { return }
            let id = ObjectIdentifier(resource as AnyObject)
            if seen.insert(id).inserted {
                resources.append(resource)
            }
        }

        func collect(from content: any VRMSceneContent) {
            for texture in content.textures {
                appendIfNew(texture.mtlTexture)
            }
            for material in content.materials {
                appendIfNew(material.baseColorTexture?.mtlTexture)
                appendIfNew(material.normalTexture?.mtlTexture)
                appendIfNew(material.occlusionTexture?.mtlTexture)
                appendIfNew(material.emissiveTexture?.mtlTexture)
                appendIfNew(material.metallicRoughnessTexture?.mtlTexture)
                if let mtoon = material.mtoon {
                    appendIfNew(mtoon.shadeMultiplyTexture?.mtlTexture)
                    appendIfNew(mtoon.shadingShiftTexture?.texture.mtlTexture)
                    appendIfNew(mtoon.matcapTexture?.mtlTexture)
                    appendIfNew(mtoon.rimMultiplyTexture?.mtlTexture)
                    appendIfNew(mtoon.outlineWidthMultiplyTexture?.mtlTexture)
                    appendIfNew(mtoon.uvAnimationMaskTexture?.mtlTexture)
                }
            }
            for mesh in content.meshes {
                for primitive in mesh.primitives {
                    appendIfNew(primitive.vertexBuffer)
                    appendIfNew(primitive.attributeBuffer)
                    appendIfNew(primitive.indexBuffer)
                    appendIfNew(primitive.morphPositionsSoA)
                    appendIfNew(primitive.morphBlockMapBuffer)
                    appendIfNew(primitive.firstPersonHiddenFlagsBuffer)
                }
            }
        }

        collect(from: self)
        for attachment in attachments {
            collect(from: attachment)
        }

        if let sb = springBoneBuffers {
            appendIfNew(sb.bonePosPrev)
            appendIfNew(sb.bonePosCurr)
            appendIfNew(sb.parentPosCurr)
            appendIfNew(sb.collisionAux)
        }

        return resources
    }

    // MARK: - Properties

    /// The VRM specification version of this model (0.0 or 1.0).
    public let specVersion: VRMSpecVersion

    /// Model metadata including title, author, license, and usage permissions.
    public let meta: VRMMeta

    /// Returns `true` if this model uses VRM 0.0 format.
    ///
    /// VRM 0.0 uses Unity's left-handed coordinate system while VRM 1.0 uses glTF's right-handed system.
    /// This affects coordinate conversion when playing VRMA animations.
    public var isVRM0: Bool {
        return specVersion == .v0_0
    }

    /// Humanoid bone mapping for this avatar.
    ///
    /// Maps standard VRM bones (hips, spine, head, arms, legs, etc.) to node indices.
    /// Use `humanoid?.getBoneNode(.hips)` to get a specific bone's node index.
    public var humanoid: VRMHumanoid?

    /// First-person rendering configuration.
    ///
    /// Defines which meshes should be visible in first-person vs third-person cameras.
    public var firstPerson: VRMFirstPerson?

    /// Eye gaze (look-at) configuration.
    ///
    /// Defines how the avatar's eyes track a target point, including range limits.
    public var lookAt: VRMLookAt?

    /// Facial expressions (blend shapes) for this avatar.
    ///
    /// Contains both preset expressions (happy, angry, blink, etc.) and custom expressions.
    /// Use `VRMExpressionController` to animate expressions at runtime.
    public var expressions: VRMExpressions?

    /// Face UV landmarks parsed from the `ARKAVO_vrm_cosmetics` glTF extension
    /// (or `extras.vrmFaceLandmarks`), if authored on this avatar.
    public var faceLandmarks: VRMFaceLandmarks?

    private(set) var enableSpringBoneSegmentCollision = false
    internal private(set) var springBoneColliderAugmentationRequested = true

    /// Spring bone physics configuration for hair, clothing, and accessories.
    ///
    /// Defines physics chains, stiffness, gravity, and colliders. Physics simulation
    /// is performed on the GPU via `SpringBoneComputeSystem`.
    public var springBone: VRMSpringBone? {
        didSet {
            springBoneRevision &+= 1
            physicsRevision &+= 1
        }
    }

    /// Monotonically incremented whenever `springBone` or `nodes` is mutated so
    /// `SpringBoneComputeSystem` can validate pre-resolved caches in O(1) while
    /// immediately invalidating on any same-count runtime edit.
    internal var springBoneRevision: UInt64 = 0

    /// VRM 0.x MToon material properties stored at document level.
    public var vrm0MaterialProperties: [VRM0MaterialProperty] = []

    /// Node constraints for twist bones and other constrained nodes.
    ///
    /// VRM 1.0 parses these from VRMC_node_constraint extension.
    /// VRM 0.0 synthesizes constraints automatically from humanoid bone definitions.
    public var nodeConstraints: [VRMNodeConstraint] = []

    // MARK: - glTF Data

    /// The underlying glTF document structure, retained only when constructed directly
    /// with a document or loaded with ``VRMLoadingOptions/retainGLTFDocument`` set to `true`.
    public var gltf: GLTFDocument?

    /// Cached total byte length of the host model's binary buffers so cosmetic attachment
    /// quota validation continues to work even after ``gltf`` is released.
    internal var estimatedHostBufferBytes: Int = 0

    /// All meshes in the model, each containing one or more primitives.
    /// Mutate via ``edit(_:)`` to keep renderer revisions and bounds synchronized.
    public internal(set) var meshes: [VRMMesh] = []

    /// All materials used by this model (MToon, PBR, or unlit).
    /// Mutate via ``edit(_:)`` to keep renderer revisions synchronized.
    public internal(set) var materials: [VRMMaterial] = []

    /// All textures loaded for this model.
    /// Mutate via ``edit(_:)`` to keep renderer revisions synchronized.
    public internal(set) var textures: [VRMTexture] = []

    /// All nodes in the scene graph hierarchy.
    ///
    /// Nodes form a tree structure via `parent` and `children` properties.
    /// Each node has local and world transforms that can be animated.
    /// Structural array mutations go through ``edit(_:)``.
    public internal(set) var nodes: [VRMNode] = [] {
        didSet { springBoneRevision &+= 1 }
    }

    /// Skin data for skeletal animation (joint matrices, inverse bind matrices).
    /// Mutate via ``edit(_:)`` to keep skin layout/content revisions synchronized.
    public internal(set) var skins: [VRMSkin] = []

    // MARK: - Cosmetic Side Scenes & Body Masks

    /// Live attached 3D cosmetic side scenes managed by ``attach(_:to:options:)``
    /// and ``attachSkinned(_:options:)``.
    public internal(set) var attachments: [VRMAttachmentInstance] = []

    /// Live mounted Ultra-tier GPU strand hairstyles managed by ``attachHairStrands(_:options:)``
    /// and embedded `ARKAVO_hair_strands` extension payloads.
    public internal(set) var hairStrandInstances: [VRMHairStrandInstance] = []

    /// Handle of the GPU strand hairstyle automatically mounted from the VRM's optional
    /// `extensions.ARKAVO_hair_strands` payload, if present and valid.
    public internal(set) var embeddedHairStrandHandle: VRMHairStrandHandle?

    /// Non-fatal diagnostics recorded while loading optional extension payloads on this model.
    public internal(set) var loadDiagnostics: [VRMLoadDiagnostic] = []

    internal var embeddedHairStrandSuppressors: Set<VRMAttachmentHandle> = []

    internal var attachmentMorphRevision: UInt64 = 0

    internal struct HiddenHostHairRecord {
        var hiddenPrimitives: [(meshIndex: Int, primitiveIndex: Int)]
        var mutedSpringChainIndices: Set<Int>
    }

    internal var hiddenHostHairRecords: [VRMAttachmentHandle: HiddenHostHairRecord] = [:]
    internal var explicitMutedHostSpringChainIndices: Set<Int> = []
    internal var hostHairStyle: VRMHairStyle?
    internal var maxActiveHairSpringChains: Int?

    internal var mutedHostSpringChainIndices: Set<Int> {
        var result = explicitMutedHostSpringChainIndices
        for record in hiddenHostHairRecords.values {
            result.formUnion(record.mutedSpringChainIndices)
        }
        return result
    }

    /// Composable named vertex body-mask layers applied to bit 1 of skinned primitives'
    /// per-vertex hidden-flag buffers.
    internal var bodyMaskLayers: [String: [ObjectIdentifier: [UInt8]]] = [:]

    /// Runtime floor planes configured via ``setFloorPlane(at:)`` / ``setFloorPlane(arkitTransform:)``
    /// so they survive dynamic SpringBone buffer reallocations across cosmetic attach/detach.
    internal var runtimeFloorPlanes: [PlaneCollider] = []

    /// Cached host-only synthetic colliders for avatars that have no base `springBone`
    /// but later attach a SpringBone cosmetic (never refit onto attached cosmetics).
    internal var cachedHostSyntheticColliders: [VRMCollider]? = nil

    /// Returns `true` when either the base model or any attached cosmetic carries SpringBone data.
    /// Caller must hold `lock`.
    internal func hasAnySpringBoneLocked() -> Bool {
        if springBone != nil { return true }
        return attachments.contains { $0.springBone != nil }
    }

    /// Returns `[self] + attachments` for uniform rendering traversal. Caller must hold `lock`.
    internal func allSceneContentsLocked() -> [any VRMSceneContent] {
        var result: [any VRMSceneContent] = [self]
        result.reserveCapacity(1 + attachments.count)
        for attachment in attachments {
            result.append(attachment)
        }
        return result
    }

    /// Returns all base and attached skins in deterministic order. Caller must hold `lock`.
    internal func allSkinsLocked() -> [VRMSkin] {
        if attachments.isEmpty { return skins }
        var result = skins
        for attachment in attachments where !attachment.skins.isEmpty {
            result.append(contentsOf: attachment.skins)
        }
        return result
    }

    // MARK: - Runtime State

    /// Base URL for resolving relative resource paths (set during loading).
    public var baseURL: URL?

    /// Metal device used for GPU resources. Required for rendering and physics.
    public var device: MTLDevice?

    /// GPU buffers for spring bone physics simulation.
    public var springBoneBuffers: SpringBoneBuffers?

    /// Global parameters for spring bone physics (gravity, wind and inertia).
    public var springBoneGlobalParams: SpringBoneGlobalParams?

    /// Texture indices used as outline-width mask (linear R8, not sRGB).
    public var outlineWidthMaskTextureIndices: Set<Int> = []

    /// Texture indices used as UV animation mask (linear R8, not sRGB).
    public var uvAnimationMaskTextureIndices: Set<Int> = []

    // PERFORMANCE: Pre-computed node lookup table (normalized names)
    private var nodeLookupTable: [String: VRMNode] = [:]

    // Guards `expandVRM0SpringBoneChains()` so repeated calls (e.g. quota validation
    // during `load` followed by `initializeSpringBoneGPUSystem`) are idempotent.
    private var didExpandVRM0SpringBoneChains = false

    // MARK: - Initialization

    /// Creates a VRM model from already-parsed VRM extension data and an optional glTF document.
    ///
    /// Application code rarely calls this directly — prefer
    /// ``load(from:device:options:)`` for loading `.vrm` files or ``make(specVersion:meta:humanoid:nodes:meshes:materials:textures:skins:expressions:firstPerson:lookAt:springBone:nodeConstraints:faceLandmarks:device:augmentSpringBoneColliders:limits:)``
    /// for programmatic in-memory construction.
    public init(specVersion: VRMSpecVersion,
                meta: VRMMeta,
                humanoid: VRMHumanoid?,
                gltf: GLTFDocument? = nil) {
        self.specVersion = specVersion
        self.meta = meta
        self.humanoid = humanoid
        self.gltf = gltf
    }

    /// Constructs a render-ready ``VRMModel`` directly from typed Swift scene objects
    /// without building or parsing a ``GLTFDocument`` or GLB container.
    ///
    /// Designed for authoring hosts (such as `VRMAuthorKit`) that generate meshes, materials,
    /// textures, skeletons, and physics data in memory. Builds the normalized node lookup table,
    /// propagates bind-pose world transforms, sanitizes mesh skinning joint indices, initializes
    /// SpringBone GPU buffers when a Metal device and physics data are provided, and precomputes
    /// whole-model frustum bounds.
    public static func make(
        specVersion: VRMSpecVersion = .v1_0,
        meta: VRMMeta,
        humanoid: VRMHumanoid? = nil,
        nodes: [VRMNode] = [],
        meshes: [VRMMesh] = [],
        materials: [VRMMaterial] = [],
        textures: [VRMTexture] = [],
        skins: [VRMSkin] = [],
        expressions: VRMExpressions? = nil,
        firstPerson: VRMFirstPerson? = nil,
        lookAt: VRMLookAt? = nil,
        springBone: VRMSpringBone? = nil,
        nodeConstraints: [VRMNodeConstraint] = [],
        faceLandmarks: VRMFaceLandmarks? = nil,
        device: MTLDevice? = nil,
        augmentSpringBoneColliders: Bool = true,
        limits: VRMLoaderLimits = .default
    ) throws -> VRMModel {
        let model = VRMModel(
            specVersion: specVersion,
            meta: meta,
            humanoid: humanoid,
            gltf: nil
        )
        model.device = device
        model.nodes = nodes
        model.meshes = meshes
        model.materials = materials
        model.textures = textures
        model.skins = skins
        model.expressions = expressions
        model.firstPerson = firstPerson
        model.lookAt = lookAt
        model.springBone = springBone
        model.nodeConstraints = nodeConstraints
        model.faceLandmarks = faceLandmarks

        model.buildNodeLookupTable()
        for node in model.nodes where node.parent == nil {
            node.updateWorldTransform()
        }

        VRMResourceLoader.sanitizeAllMeshJoints(
            nodes: model.nodes,
            meshes: model.meshes,
            skins: model.skins
        )

        var byteLengths: [Int] = []
        for mesh in model.meshes {
            for primitive in mesh.primitives {
                if let l = primitive.vertexBuffer?.length { byteLengths.append(l) }
                if let l = primitive.attributeBuffer?.length { byteLengths.append(l) }
                if let l = primitive.indexBuffer?.length { byteLengths.append(l) }
                if let l = primitive.morphPositionsSoA?.length { byteLengths.append(l) }
            }
        }
        model.estimatedHostBufferBytes = try checkedSumBufferBytes(byteLengths, limit: limits.maxTotalBufferBytes)

        model.springBoneColliderAugmentationRequested = augmentSpringBoneColliders

        if model.springBone != nil {
            model.expandVRM0SpringBoneChains()
            let totalBones = model.springBone?.springs.reduce(0) { $0 + $1.joints.count } ?? 0
            if totalBones > limits.maxSpringBones {
                throw VRMError.limitExceeded(
                    kind: "springBones",
                    limit: limits.maxSpringBones,
                    observed: totalBones
                )
            }
            if let device {
                try model.initializeSpringBoneGPUSystem(
                    device: device,
                    augmentColliders: augmentSpringBoneColliders,
                    limits: limits
                )
            }
        }

        model.finalizeModelLocalBounds()
        return model
    }

    // MARK: - Bounding Box Calculation

    /// Union of all primitive local-space AABBs, computed from
    /// `VRMPrimitive.localMin/localMax`. Used by the renderer for whole-model
    /// frustum culling without touching GPU buffers.
    ///
    /// Populated lazily on first access, or eagerly via
    /// `finalizeModelLocalBounds()` which `VRMModel.load(...)` calls once all
    /// primitives are populated. Access is guarded by `_boundsLock` so reads
    /// from any thread are safe (the model is `@unchecked Sendable`).
    private var _cachedLocalBounds: (min: SIMD3<Float>, max: SIMD3<Float>)?
    private let _boundsLock = NSLock()

    /// Bind-pose model-space AABB across every primitive's `localMin`/`localMax`. Computed lazily and cached.
    public var modelLocalBounds: (min: SIMD3<Float>, max: SIMD3<Float>) {
        _boundsLock.lock()
        if let b = _cachedLocalBounds {
            _boundsLock.unlock()
            return b
        }
        _boundsLock.unlock()
        finalizeModelLocalBounds()
        _boundsLock.lock()
        defer { _boundsLock.unlock() }
        return _cachedLocalBounds ?? (min: SIMD3<Float>(-0.5, 0, -0.5), max: SIMD3<Float>(0.5, 1.8, 0.5))
    }

    /// Lock-safe variant for callers that already hold `model.lock` (such as `VRMRenderer.drawCore`).
    internal func modelLocalBoundsLocked() -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        _boundsLock.lock()
        if let b = _cachedLocalBounds {
            _boundsLock.unlock()
            return b
        }
        _boundsLock.unlock()
        let computed = computeModelLocalBoundsWithModelLock()
        _boundsLock.lock()
        _cachedLocalBounds = computed
        _boundsLock.unlock()
        return computed
    }

    /// Eagerly computes and caches `modelLocalBounds`. Call this once after
    /// the model's meshes or attachments are populated so subsequent concurrent
    /// reads from any thread hit the cached value without contending on `lock`.
    public func finalizeModelLocalBounds() {
        let computed = withLock {
            computeModelLocalBoundsWithModelLock()
        }
        _boundsLock.lock()
        _cachedLocalBounds = computed
        _boundsLock.unlock()
    }

    /// Recomputes the cached bounds before `lock` is released, so no frame can cull new
    /// geometry against old bounds. Caller must hold `lock`.
    internal func refreshModelLocalBoundsLocked() {
        let computed = computeModelLocalBoundsWithModelLock()
        _boundsLock.lock()
        _cachedLocalBounds = computed
        _boundsLock.unlock()
    }

    /// Caller must hold `lock`.
    private func computeModelLocalBoundsWithModelLock() -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        var lo = SIMD3<Float>(repeating: Float.infinity)
        var hi = SIMD3<Float>(repeating: -Float.infinity)
        var found = false
        for mesh in meshes {
            for primitive in mesh.primitives where primitive.vertexCount > 0 {
                lo = simd_min(lo, primitive.localMin)
                hi = simd_max(hi, primitive.localMax)
                found = true
            }
        }
        for attachment in attachments where !attachment.isHidden {
            for node in attachment.nodes {
                guard let meshIdx = node.mesh, meshIdx >= 0, meshIdx < attachment.meshes.count else { continue }
                let bindMat = attachment.isSkinnedAttachment
                    ? matrix_identity_float4x4
                    : VRMSkeletonRemapper.bindWorldMatrix(of: node)
                for primitive in attachment.meshes[meshIdx].primitives where primitive.vertexCount > 0 {
                    let worldAABB = AABBTransform.worldAABB(
                        localMin: primitive.localMin,
                        localMax: primitive.localMax,
                        modelMatrix: bindMat
                    )
                    lo = simd_min(lo, worldAABB.min)
                    hi = simd_max(hi, worldAABB.max)
                    found = true
                }
            }
        }
        if !found {
            lo = SIMD3<Float>(-0.5, 0, -0.5)
            hi = SIMD3<Float>(0.5, 1.8, 0.5)
        }
        return (min: lo, max: hi)
    }

    /// Whole-model frustum cull. Returns `true` when the model's bind-pose
    /// `modelLocalBounds`, transformed by `modelMatrix`, lies entirely outside
    /// `frustum`. Constant-time — does not touch GPU buffers, the node
    /// hierarchy, or animation state, so it is safe (and intended) to call
    /// before spring-bone simulation, skinning, and `VRMRenderer.draw(...)`
    /// to skip those costs for off-screen instances.
    ///
    /// The returned answer is approximate at the bind-pose extent: an avatar
    /// that animates outside its bind-pose AABB (e.g. raised arms beyond the
    /// rest extent) may be culled when partially visible. For typical idle /
    /// locomotion clips the bind-pose envelope is conservative enough.
    public func isOutsideFrustum(_ frustum: Frustum, modelMatrix: matrix_float4x4) -> Bool {
        let local = modelLocalBounds
        let world = AABBTransform.worldAABB(
            localMin: local.min,
            localMax: local.max,
            modelMatrix: modelMatrix)
        return frustum.cullsAABB(min: world.min, max: world.max)
    }

    /// Calculates an axis-aligned bounding box from every mesh vertex.
    ///
    /// Unlike ``modelLocalBounds``, this method walks the actual GPU vertex
    /// buffers and is exact (and considerably slower). Prefer
    /// ``modelLocalBounds`` for per-frame culling.
    ///
    /// - Parameter includeAnimated: When `true`, transforms vertices by their
    ///   owning node's current world matrix; when `false`, uses bind-pose positions.
    /// - Returns: Min/max corners of the resulting AABB in model space.
    public func calculateBoundingBox(includeAnimated: Bool = false) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        var minBounds = SIMD3<Float>(Float.infinity, Float.infinity, Float.infinity)
        var maxBounds = SIMD3<Float>(-Float.infinity, -Float.infinity, -Float.infinity)
        var foundAnyVertex = false

        // Iterate through all meshes and primitives
        for (meshIndex, mesh) in meshes.enumerated() {
            for primitive in mesh.primitives {
                // Try to read vertex positions from the Metal buffer
                guard let vertexBuffer = primitive.vertexBuffer,
                      primitive.vertexCount > 0 else {
                    continue
                }

                // Map the buffer to read vertex data
                let bufferPointer = vertexBuffer.contents().bindMemory(to: VRMPositionVertex.self, capacity: primitive.vertexCount)

                // Apply world transform if requested
                let worldTransform: float4x4
                if includeAnimated {
                    // Find the node that references this mesh
                    if let nodeIndex = nodes.firstIndex(where: { $0.mesh == meshIndex }) {
                        worldTransform = nodes[nodeIndex].worldMatrix
                    } else {
                        worldTransform = matrix_identity_float4x4
                    }
                } else {
                    worldTransform = matrix_identity_float4x4
                }

                // Process each vertex
                for vertexIndex in 0..<primitive.vertexCount {
                    let vertex = bufferPointer[vertexIndex]
                    var position = vertex.position

                    // Apply transform if not identity
                    if includeAnimated {
                        let position4 = worldTransform * SIMD4<Float>(position.x, position.y, position.z, 1.0)
                        position = SIMD3<Float>(position4.x, position4.y, position4.z)
                    }

                    minBounds = min(minBounds, position)
                    maxBounds = max(maxBounds, position)
                    foundAnyVertex = true
                }
            }
        }

        // Fallback to reasonable defaults if no vertices found
        if !foundAnyVertex {
            vrmLog("[BOUNDS] No vertices found, using default humanoid bounds")
            minBounds = SIMD3<Float>(-0.5, 0, -0.5)
            maxBounds = SIMD3<Float>(0.5, 1.8, 0.5)  // ~1.8m tall
        }

        vrmLog("[BOUNDS] Calculated from vertex buffers: min=\(minBounds), max=\(maxBounds)")

        return (minBounds, maxBounds)
    }

    /// Estimates a skinned bounding box from the current skeleton pose plus humanoid anchor bones.
    ///
    /// Cheaper than ``calculateBoundingBox(includeAnimated:)`` because it only
    /// touches node world positions. Returns the AABB along with its center
    /// and size for camera framing.
    public func calculateSkinnedBoundingBox() -> (min: SIMD3<Float>, max: SIMD3<Float>, center: SIMD3<Float>, size: SIMD3<Float>) {
        // For skinned models, estimate from the skeleton
        var minBounds = SIMD3<Float>(Float.infinity, Float.infinity, Float.infinity)
        var maxBounds = SIMD3<Float>(-Float.infinity, -Float.infinity, -Float.infinity)

        // Use joint positions after skinning
        for node in nodes {
            let worldPos = SIMD3<Float>(
                node.worldMatrix[3][0],
                node.worldMatrix[3][1],
                node.worldMatrix[3][2]
            )

            // Add some padding around each joint
            let padding: Float = 0.1
            minBounds = min(minBounds, worldPos - padding)
            maxBounds = max(maxBounds, worldPos + padding)
        }

        // If we have a humanoid, use key bones to estimate bounds
        if let humanoid = humanoid {
            // Get hips position as center reference
            if let hipsIndex = humanoid.getBoneNode(.hips),
               hipsIndex < nodes.count {
                let hipsNode = nodes[hipsIndex]
                let hipsPos = SIMD3<Float>(
                    hipsNode.worldMatrix[3][0],
                    hipsNode.worldMatrix[3][1],
                    hipsNode.worldMatrix[3][2]
                )

                // Get head for height
                if let headIndex = humanoid.getBoneNode(.head),
                   headIndex < nodes.count {
                    let headNode = nodes[headIndex]
                    let headPos = SIMD3<Float>(
                        headNode.worldMatrix[3][0],
                        headNode.worldMatrix[3][1],
                        headNode.worldMatrix[3][2]
                    )
                    maxBounds = max(maxBounds, headPos + SIMD3<Float>(0.2, 0.2, 0.2))  // Add head padding
                }

                // Get feet for bottom
                if let leftFootIndex = humanoid.getBoneNode(.leftFoot),
                   leftFootIndex < nodes.count {
                    let footNode = nodes[leftFootIndex]
                    let footPos = SIMD3<Float>(
                        footNode.worldMatrix[3][0],
                        footNode.worldMatrix[3][1],
                        footNode.worldMatrix[3][2]
                    )
                    minBounds = min(minBounds, footPos - SIMD3<Float>(0.1, 0.1, 0.1))
                }

                // Log hips position for debugging
                vrmLog("[BOUNDS] Hips world position: \(hipsPos)")
            }
        }

        // Fallback to reasonable defaults if bounds are invalid
        if minBounds.x == Float.infinity {
            vrmLog("[BOUNDS] Using default humanoid bounds")
            minBounds = SIMD3<Float>(-0.5, 0, -0.5)
            maxBounds = SIMD3<Float>(0.5, 1.8, 0.5)  // ~1.8m tall
        }

        let center = (minBounds + maxBounds) * 0.5
        let size = maxBounds - minBounds

        vrmLog("[BOUNDS] Calculated: min=\(minBounds), max=\(maxBounds), center=\(center), size=\(size)")

        return (minBounds, maxBounds, center, size)
    }

    // MARK: - Loading

    /// Loads a VRM model from a file URL with progress and cancellation support.
    ///
    /// This is the primary entry point for loading VRM avatars. The method parses the VRM/GLB file,
    /// loads all resources (meshes, textures, materials), and initializes physics if a Metal device is provided.
    ///
    /// - Parameters:
    ///   - url: File URL to a `.vrm` or `.glb` file.
    ///   - device: Optional Metal device for GPU resources. If provided, textures and physics buffers are created.
    ///   - options: Loading options including progress callbacks and cancellation support.
    ///
    /// - Returns: A fully loaded `VRMModel` ready for rendering.
    ///
    /// - Throws: `VRMError` if the file is invalid or missing required data, or if loading is cancelled.
    ///
    /// ## Example
    /// ```swift
    /// let device = MTLCreateSystemDefaultDevice()!
    /// 
    /// // With progress
    /// let options = VRMLoadingOptions(
    ///     progressCallback: { progress in
    ///         print("Loading: \(Int(progress.overallProgress * 100))%")
    ///     }
    /// )
    /// let model = try await VRMModel.load(from: modelURL, device: device, options: options)
    /// ```
    ///
    /// ## Performance
    /// Loading is marked `@concurrent` so callers isolated to `@MainActor`
    /// (including Swift 6 projects using `ApproachableConcurrency`) always
    /// execute parsing, texture decoding, and GPU upload on the concurrent
    /// executor rather than stalling the UI thread.
    @concurrent
    public static func load(
        from url: URL,
        device: MTLDevice? = nil,
        options: VRMLoadingOptions = .default
    ) async throws -> VRMModel {
        let context = await VRMLoadingContext(options: options)

        await context.updatePhase(.parsingGLTF, progress: 0.0)

        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        try await context.checkCancellation()

        await context.updatePhase(.parsingGLTF, progress: 1.0)

        return try await load(
            from: data,
            filePath: url.path,
            baseURL: url.deletingLastPathComponent(),
            device: device,
            context: context,
            limits: options.limits
        )
    }

    /// Loads a VRM model from raw data.
    ///
    /// Use this method when loading from network responses or in-memory data.
    /// External relative resource URIs are not resolved for in-memory loads (`baseURL` remains `nil`).
    /// Marked `@concurrent` so `@MainActor` callers run parsing and texture decoding off the main thread.
    ///
    /// - Parameters:
    ///   - data: Raw VRM/GLB file data.
    ///   - filePath: Optional path for error messages.
    ///   - device: Optional Metal device for GPU resources.
    ///   - options: Loading options (progress, cancellation, optimizations, and limits).
    ///
    /// - Returns: A fully loaded `VRMModel` ready for rendering.
    ///
    /// - Throws: `VRMError` if the data is invalid or exceeds configured quotas.
    @concurrent
    public static func load(
        from data: Data,
        filePath: String? = nil,
        device: MTLDevice? = nil,
        options: VRMLoadingOptions = .default
    ) async throws -> VRMModel {
        let context = await VRMLoadingContext(options: options)
        return try await load(
            from: data,
            filePath: filePath,
            baseURL: nil,
            device: device,
            context: context,
            limits: options.limits
        )
    }

    /// Loads a VRM model directly from an already-constructed ``GLTFDocument`` and
    /// optional binary buffer, bypassing GLB container serialization and JSON parsing.
    ///
    /// Designed for interactive authoring hosts (such as `VRMAuthorKit`) that construct
    /// glTF documents and raw RGBA8 / `MTLTexture` assets in memory. Pair with
    /// ``VRMLoadingOptions/preloadedTextures`` to skip PNG encoding and ImageIO decoding.
    /// Marked `@concurrent` so `@MainActor` callers execute off the main thread.
    ///
    /// - Parameters:
    ///   - document: Parsed or in-memory ``GLTFDocument`` containing `VRMC_vrm` or `VRM`.
    ///   - binaryData: Optional binary buffer payload backing buffer index 0.
    ///   - filePath: Optional identifier for error messages.
    ///   - baseURL: Optional base directory for resolving external URIs.
    ///   - device: Optional Metal device for GPU resources.
    ///   - options: Loading options (including ``VRMLoadingOptions/preloadedTextures`` and ``VRMLoadingOptions/limits``).
    ///
    /// - Returns: A fully loaded `VRMModel` ready for rendering.
    ///
    /// - Throws: `VRMError` or `GLTFError` if the document is invalid or exceeds configured quotas.
    @concurrent
    public static func load(
        document: GLTFDocument,
        binaryData: Data? = nil,
        filePath: String? = nil,
        baseURL: URL? = nil,
        device: MTLDevice? = nil,
        options: VRMLoadingOptions = .default
    ) async throws -> VRMModel {
        let context = await VRMLoadingContext(options: options)
        return try await loadParsed(
            document: document,
            binaryData: binaryData,
            filePath: filePath,
            baseURL: baseURL,
            device: device,
            context: context,
            limits: options.limits
        )
    }

    /// Internal loading method with context for progress, cancellation, and loader limits.
    @concurrent
    private static func load(
        from data: Data,
        filePath: String? = nil,
        baseURL: URL? = nil,
        device: MTLDevice? = nil,
        context: VRMLoadingContext?,
        limits: VRMLoaderLimits
    ) async throws -> VRMModel {
        let skipLogging = context?.options.optimizations.contains(.skipVerboseLogging) ?? false
        
        if !skipLogging {
            vrmLog("[VRMModel] Starting load from data")
        }
        
        let parser = GLTFParser()
        let (document, binaryData) = try parser.parseZeroCopy(data: data, filePath: filePath)
        try await context?.checkCancellation()
        
        if !skipLogging {
            vrmLog("[VRMModel] Parsed GLTF document")
        }

        return try await loadParsed(
            document: document,
            binaryData: binaryData,
            filePath: filePath,
            baseURL: baseURL,
            device: device,
            context: context,
            limits: limits
        )
    }

    /// Shared post-parse loading pipeline used by both GLB/Data loads and direct in-memory document loads.
    @concurrent
    private static func loadParsed(
        document: GLTFDocument,
        binaryData: Data?,
        filePath: String? = nil,
        baseURL: URL? = nil,
        device: MTLDevice? = nil,
        context: VRMLoadingContext?,
        limits: VRMLoaderLimits
    ) async throws -> VRMModel {

        // Validate extensionsRequired against the set of extensions this runtime supports.
        // Per glTF spec §3.2: if any required extension is unsupported, loading MUST fail.
        let supportedExtensions: Set<String> = [
            "VRMC_vrm",
            "VRMC_springBone",
            "VRMC_springBone_limit",
            "VRMC_node_constraint",
            "VRMC_materials_mtoon",
            "KHR_texture_transform",
            "KHR_materials_unlit",
            VRMFaceLandmarks.extensionName,
        ]
        if let required = document.extensionsRequired {
            let unsupported = Set(required).subtracting(supportedExtensions)
            if !unsupported.isEmpty {
                throw GLTFError.unsupportedRequiredExtension(unsupported.sorted())
            }
        }

        // Check for VRM 1.0 (VRMC_vrm) or VRM 0.0 (VRM)
        let vrmExtension = document.extensions?["VRMC_vrm"] ?? document.extensions?["VRM"]
        guard let vrmExtension = vrmExtension else {
            throw VRMError.missingVRMExtension(
                filePath: filePath,
                suggestion: "Ensure this file is a VRM model exported with proper VRM extensions. If it's a regular glTF/GLB file, convert it to VRM format using VRM exporter tools."
            )
        }

        await context?.updatePhase(.parsingVRMExtension, progress: 0.5)
        
        let vrmParser = VRMExtensionParser()
        let model = try vrmParser.parseVRMExtension(
            vrmExtension,
            document: document,
            filePath: filePath,
            limits: limits
        )
        model.baseURL = baseURL
        model.device = device
        model.faceLandmarks = VRMFaceLandmarks.parse(from: document)
        if let gltfBuffers = document.buffers {
            model.estimatedHostBufferBytes = try checkedSumBufferBytes(
                gltfBuffers.map { max(0, $0.byteLength) },
                limit: limits.maxTotalBufferBytes
            )
        } else {
            model.estimatedHostBufferBytes = 0
        }
        
        await context?.updatePhase(.parsingVRMExtension, progress: 1.0)
        
        // Load resources with buffer data
        do {
            try await model.loadResources(document: document, binaryData: binaryData, context: context, limits: limits)
        } catch GLTFError.limitExceeded(let kind, let limit, let observed) {
            throw VRMError.limitExceeded(kind: kind, limit: limit, observed: observed)
        }

        // Release parsed glTF AST by default after resources are materialized to reduce memory footprint.
        if !(context?.options.retainGLTFDocument ?? false) {
            model.gltf = nil
        }

        // Enforce spring-bone quota even on CPU-only (device == nil) loads.
        if model.springBone != nil {
            model.expandVRM0SpringBoneChains()
            let totalBones = model.springBone?.springs.reduce(0) { $0 + $1.joints.count } ?? 0
            if totalBones > limits.maxSpringBones {
                throw VRMError.limitExceeded(
                    kind: "springBones",
                    limit: limits.maxSpringBones,
                    observed: totalBones
                )
            }
        }

        model.enableSpringBoneSegmentCollision = context?.options.enableSpringBoneSegmentCollision ?? false
        model.springBoneColliderAugmentationRequested = context?.options.augmentSpringBoneColliders ?? true

        // Initialize SpringBone GPU system if device and spring bone data present
        if let device = device, model.springBone != nil {
            await context?.updatePhase(.initializingPhysics, progress: 0.5)
            let augmentColliders = model.springBoneColliderAugmentationRequested
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: augmentColliders, limits: limits)
            await context?.updatePhase(.initializingPhysics, progress: 1.0)
        }

        // Parse, validate, and mount optional embedded ARKAVO_hair_strands guides once the
        // final node graph, humanoid, and SpringBone setup are available.
        model.loadEmbeddedHairStrands(from: document, limits: limits)

        // All meshes/primitives are now populated; pre-compute the model AABB so
        // subsequent reads from any thread hit the cached value (#153).
        model.finalizeModelLocalBounds()

        await context?.updatePhase(.complete, progress: 1.0)

        return model
    }

    private func loadResources(
        document: GLTFDocument,
        binaryData: Data? = nil,
        context: VRMLoadingContext? = nil,
        limits: VRMLoaderLimits = .default
    ) async throws {
        let loaded = try await VRMResourceLoader.load(
            document: document,
            binaryData: binaryData,
            baseURL: baseURL,
            device: device,
            vrm0MaterialProperties: vrm0MaterialProperties,
            specVersion: specVersion,
            context: context,
            limits: limits,
            offlineHierarchy: false,
            sanitizeJoints: true
        )
        textures = loaded.textures
        materials = loaded.materials
        meshes = loaded.meshes
        nodes = loaded.nodes
        skins = loaded.skins
        outlineWidthMaskTextureIndices = loaded.outlineWidthMaskTextureIndices
        uvAnimationMaskTextureIndices = loaded.uvAnimationMaskTextureIndices
        buildNodeLookupTable()
    }

    /// Overflow-safe byte-length sum used for loader and cosmetic attachment quota enforcement.
    internal static func checkedSumBufferBytes(_ lengths: [Int], limit: Int) throws -> Int {
        var total = 0
        for length in lengths where length > 0 {
            let (next, overflow) = total.addingReportingOverflow(length)
            if overflow {
                throw VRMError.limitExceeded(kind: "totalBufferBytes", limit: limit, observed: Int.max)
            }
            total = next
        }
        return total
    }

    internal func buildNodeLookupTable() {
        nodeLookupTable.removeAll()
        for node in nodes {
            guard let name = node.name else { continue }

            // Normalize name the same way AnimationPlayer does
            let normalizedName = name.lowercased()
                .replacingOccurrences(of: "_", with: "")
                .replacingOccurrences(of: ".", with: "")

            nodeLookupTable[normalizedName] = node
        }

        vrmLog("[VRMModel] Built node lookup table with \(nodeLookupTable.count) entries")
    }

    /// Finds a node by its normalized name using O(1) hash table lookup.
    ///
    /// This method is optimized for the animation system which needs fast bone lookups.
    /// Names are normalized by lowercasing and removing underscores/periods.
    ///
    /// - Parameter normalizedName: The normalized node name (lowercase, no underscores or periods).
    /// - Returns: The matching node, or `nil` if not found.
    ///
    /// ## Example
    /// ```swift
    /// // "LeftUpperArm" -> "leftupperarm"
    /// if let node = model.findNodeByNormalizedName("leftupperarm") {
    ///     node.rotation = newRotation
    /// }
    /// ```
    public func findNodeByNormalizedName(_ normalizedName: String) -> VRMNode? {
        return nodeLookupTable[normalizedName]
    }

    // MARK: - SpringBone GPU System

    /// Expands VRM 0.0 spring-bone chains by traversing the node hierarchy from each root joint.
    ///
    /// VRM 0.0 stores only root joints; all descendant nodes are implicit
    /// chain members. This method matches three-vrm's `root.traverse()`
    /// behavior using a DFS walk that preserves parent-to-child ordering.
    /// No-op on VRM 1.0 models, which already encode the full joint list.
    public func expandVRM0SpringBoneChains() {
        // VRMC_springBone-1.0 already encodes the full chain in springs[].joints.
        // Re-expanding would treat every joint as a chain root and inflate the
        // joint count (see issue #182).
        guard isVRM0, !didExpandVRM0SpringBoneChains, var springBone = springBone else { return }
        didExpandVRM0SpringBoneChains = true

        var expandedSprings: [VRMSpring] = []

        for spring in springBone.springs {
            // For each root in the spring, create a separate chain with proper ordering
            for rootJoint in spring.joints {
                guard rootJoint.node < nodes.count else { continue }
                let rootNode = nodes[rootJoint.node]

                // DFS traversal to build chain in parent-child order
                var chainJoints: [VRMSpringJoint] = []
                traverseChainDFS(node: rootNode, settings: rootJoint, joints: &chainJoints)

                if chainJoints.count >= 2 {
                    // Create a new spring for this chain
                    var chainSpring = spring
                    chainSpring.joints = chainJoints
                    expandedSprings.append(chainSpring)
                    vrmLog("[SpringBone] Created chain from root '\(rootNode.name ?? "?")': \(chainJoints.count) joints")
                }
            }
        }

        // Only replace if we expanded
        if !expandedSprings.isEmpty {
            let originalCount = springBone.springs.reduce(0) { $0 + $1.joints.count }
            let expandedCount = expandedSprings.reduce(0) { $0 + $1.joints.count }
            if expandedCount > originalCount {
                springBone.springs = expandedSprings
                self.springBone = springBone
                vrmLog("[SpringBone] Expanded VRM 0.0: \(originalCount) → \(expandedCount) joints across \(expandedSprings.count) chains")
            }
        }
    }

    /// DFS traversal to build a chain in correct parent-child order
    private func traverseChainDFS(node: VRMNode, settings: VRMSpringJoint, joints: inout [VRMSpringJoint]) {
        guard let nodeIndex = nodes.firstIndex(where: { $0 === node }) else { return }

        // Create joint for this node
        var joint = VRMSpringJoint(node: nodeIndex)
        joint.stiffness = settings.stiffness
        joint.gravityPower = settings.gravityPower
        joint.dragForce = settings.dragForce
        joint.hitRadius = settings.hitRadius
        joint.gravityDir = settings.gravityDir
        joints.append(joint)

        // Recurse to children (DFS maintains order)
        for child in node.children {
            traverseChainDFS(node: child, settings: settings, joints: &joints)
        }
    }

    /// Allocates GPU buffers and seeds global parameters for the spring-bone simulation.
    ///
    /// Called automatically by ``load(from:device:options:)`` when both a
    /// Metal device and spring-bone data are present. Per-bone parameters,
    /// rest lengths, and collider data are populated separately by
    /// `SpringBoneComputeSystem.populateSpringBoneData(model:)` once the
    /// renderer's compute system has been created.
    ///
    /// - Parameters:
    ///   - device: Metal device used to allocate spring-bone buffers.
    ///   - augmentColliders: When true, synthesizes additive bone-derived
    ///     colliders (issue #309) and persists them on `springBone.syntheticColliders`
    ///     before sizing GPU buffers. Authored colliders are never mutated.
    ///   - limits: Resource quotas enforced on spring-bone counts during initialization.
    /// - Throws: An error if buffer allocation fails.
    public func initializeSpringBoneGPUSystem(
        device: MTLDevice,
        augmentColliders: Bool = true,
        limits: VRMLoaderLimits = .default
    ) throws {
        try initializeSpringBoneGPUSystem(
            device: device, syntheticColliders: augmentColliders ? .synthesize : .omit, limits: limits)
    }

    internal enum SyntheticColliderSource {
        case synthesize
        case omit
        /// Use the ones already on `springBone`.
        case keep
    }

    internal func initializeSpringBoneGPUSystem(
        device: MTLDevice,
        syntheticColliders source: SyntheticColliderSource,
        limits: VRMLoaderLimits = .default
    ) throws {
        switch source {
        case .synthesize:
            springBoneColliderAugmentationRequested = true
        case .omit:
            springBoneColliderAugmentationRequested = false
        case .keep:
            break
        }

        guard springBone != nil else {
            return // No SpringBone data in this model
        }

        // Expand VRM 0.0 chains (no-op for VRM 1.0 which already has full joint lists)
        expandVRM0SpringBoneChains()

        // Re-read after expansion
        guard var expandedSpringBone = self.springBone else { return }

        // Synthesize additive colliders (issue #309) BEFORE counting so the GPU
        // buffers are sized to hold authored + synthetic colliders. The upload
        // path hard-guards `colliders.count == numCapsules`, so the count seeded
        // here must match the count uploaded later in
        // `SpringBoneComputeSystem.populateSpringBoneData(model:)`.
        // Preserve the 32-bit collider-group mask invariant (CLAUDE.md §4): up to 31
        // authored groups (bits 0–30) leave bit 31 free for the synthetic group; with
        // 32+ authored groups every bit is claimed, so disable all synthetic augmentation.
        if source == .synthesize && expandedSpringBone.colliderGroups.count < 32 {
            var synthetic = SpringBoneColliderAugmentor.synthesize(model: self)
            let prefixCount = synthetic.count
            // Single-pass mesh-name-agnostic collider fit (#377, #478): scans all
            // skinned meshes once (deduplicating shared vertex accessors) to emit
            // breast capsules, deltoid shoulder spheres, upper-torso capsule, and
            // adaptive 2/3-capsule hand paddles. All capsules are appended after
            // slots 0–9 so the validated #309/#381 slot order is preserved and
            // every fitted collider inherits swept CCD automatically.
            let meshFitted = SpringBoneMeshFit.computeAll(model: self)
            synthetic.append(contentsOf: meshFitted.breasts)
            synthetic.append(contentsOf: meshFitted.shoulders)
            synthetic.append(contentsOf: meshFitted.torso)
            synthetic.append(contentsOf: meshFitted.hands)
            // #381/#478: replace fraction palm spheres where fitted hand paddles
            // cover the hand, and clamp remaining fraction-derived colliders
            // (except legs) to the authored radius on the same node.
            SpringBoneSegmentFit.apply(to: &synthetic, prefixCount: prefixCount, model: self)
            expandedSpringBone.syntheticColliders = synthetic
        } else if source != .keep {
            expandedSpringBone.syntheticColliders = []
        }
        self.springBone = expandedSpringBone

        // Count total bones from all springs
        var totalBones = 0
        for spring in expandedSpringBone.springs {
            totalBones += spring.joints.count
        }

        // Count colliders. Inverted (`insideSphere` / `insideCapsule`) variants
        // from `VRMC_springBone_extended_collider` share the same GPU buffer
        // layout as their non-inverted counterparts (an `inside` flag on the
        // collider struct selects the kernel's containment vs outside math),
        // so they count toward the same totals.
        // Count authored + synthetic colliders together — both share the same
        // GPU buffers, so allocation must cover the combined total.
        let allColliders = expandedSpringBone.colliders + expandedSpringBone.syntheticColliders
        let totalSpheres = allColliders.filter {
            switch $0.shape {
            case .sphere, .insideSphere: return true
            default: return false
            }
        }.count

        let totalCapsules = allColliders.filter {
            switch $0.shape {
            case .capsule, .insideCapsule: return true
            default: return false
            }
        }.count

        let totalPlanes = runtimeFloorPlanes.count + allColliders.filter {
            switch $0.shape {
            case .plane: return true
            default: return false
            }
        }.count

        // Initialize buffers
        springBoneBuffers = SpringBoneBuffers(device: device)
        try springBoneBuffers?.allocateBuffers(
            numBones: totalBones,
            numSpheres: totalSpheres,
            numCapsules: totalCapsules,
            numPlanes: totalPlanes,
            limits: limits
        )

        // Initialize global parameters
        springBoneGlobalParams = SpringBoneGlobalParams(
            gravity: VRMConstants.Physics.defaultGravity, // Additive external force; zero so per-joint gravityPower is the sole gravity source (#324)
            windAmplitude: 0.0,
            windFrequency: 1.0,
            windPhase: 0.0,
            windDirection: SIMD3<Float>(1, 0, 0),
            numBones: UInt32(totalBones),
            numSpheres: UInt32(totalSpheres),
            numCapsules: UInt32(totalCapsules),
            numPlanes: UInt32(totalPlanes)
        )

        // Bone parameters, rest lengths, and collider data are populated
        // separately by `SpringBoneComputeSystem.populateSpringBoneData(model:)`,
        // which is called by the renderer (see `VRMRenderer.swift` ~770) after
        // the renderer's compute system is created. This function only
        // allocates the GPU buffers and seeds the global params.
    }

    // MARK: - Floor Plane Colliders

    /// Adds a horizontal floor plane collider at the specified Y position.
    ///
    /// Floor planes prevent spring bone chains (hair, clothing) from passing through the ground.
    /// The plane extends infinitely in the X and Z directions.
    ///
    /// - Parameter floorY: The Y position of the floor in world space (typically 0).
    ///
    /// ## Example
    /// ```swift
    /// model.setFloorPlane(at: 0.0)  // Ground level
    /// ```
    public func setFloorPlane(at floorY: Float) {
        let floor = PlaneCollider(floorY: floorY, groupMask: 1)
        updateFloor([floor])
    }

    /// Adds a floor plane collider from an ARKit plane anchor transform.
    ///
    /// Use this method when integrating with ARKit plane detection to create
    /// physics-accurate floor collision from detected surfaces.
    ///
    /// - Parameter transform: The `ARPlaneAnchor.transform` matrix.
    public func setFloorPlane(arkitTransform transform: simd_float4x4) {
        let floor = PlaneCollider(arkitTransform: transform, groupMask: 1)
        updateFloor([floor])
    }

    /// Removes the floor plane collider.
    ///
    /// Call this when the avatar is no longer grounded (e.g., jumping, flying).
    public func removeFloorPlane() {
        updateFloor([])
    }

    private func updateFloor(_ planes: [PlaneCollider]) {
        let authoredCount = max(0, (springBoneBuffers?.numPlanes ?? 0) - runtimeFloorPlanes.count)
        runtimeFloorPlanes = planes
        springBoneBuffers?.numPlanes = authoredCount + planes.count
        springBoneGlobalParams?.numPlanes = UInt32(authoredCount + planes.count)
    }

    private var cachedTopoNodes: ContiguousArray<VRMNode> = []
    private var cachedTopoParentSlots: ContiguousArray<Int32> = []
    private var cachedTopoNodeCount: Int = -1
    private var cachedTopoHierarchyRev: UInt64 = .max
    private var cachedTopoModelRev: UInt64 = .max
    // Guards only the cached schedule above. `updateNodeTransforms()` is public and
    // callable without the model lock, as in 1.x, so the schedule cannot rely on it.
    private let topoScheduleLock = NSLock()

    @inline(__always)
    internal func updateNodeTransformsHierarchyOnly() {
        let count = nodes.count
        guard count > 0 else { return }
        topoScheduleLock.lock()
        defer { topoScheduleLock.unlock() }
        let hierRev = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
        if cachedTopoNodeCount != count
            || cachedTopoHierarchyRev != hierRev
            || cachedTopoModelRev != topologyRevision {
            rebuildTopologicalSchedule(hierarchyRev: hierRev)
        }
        let orderedCount = cachedTopoNodes.count
        for i in 0..<orderedCount {
            let pSlot = cachedTopoParentSlots[i]
            if pSlot >= 0 {
                cachedTopoNodes[i].updateWorldTransformShallow(parentWorld: cachedTopoNodes[Int(pSlot)].worldMatrix)
            } else {
                cachedTopoNodes[i].updateWorldTransformShallowRoot()
            }
        }
    }

    private func rebuildTopologicalSchedule(hierarchyRev: UInt64) {
        cachedTopoNodes.removeAll(keepingCapacity: true)
        cachedTopoParentSlots.removeAll(keepingCapacity: true)
        cachedTopoNodes.reserveCapacity(nodes.count)
        cachedTopoParentSlots.reserveCapacity(nodes.count)

        var visited = Set<ObjectIdentifier>()
        visited.reserveCapacity(nodes.count)

        func visit(_ node: VRMNode, parentSlot: Int32) {
            let id = ObjectIdentifier(node)
            guard visited.insert(id).inserted else { return }
            let mySlot = Int32(cachedTopoNodes.count)
            cachedTopoNodes.append(node)
            cachedTopoParentSlots.append(parentSlot)
            for child in node.children {
                visit(child, parentSlot: mySlot)
            }
        }

        // Only parentless nodes are roots. A subtree whose parent lives outside
        // `nodes` (an avatar attached under a host scene node) follows that external
        // parent, which the host updates; treating it as a root would reset it.
        for node in nodes where node.parent == nil {
            visit(node, parentSlot: -1)
        }

        cachedTopoNodeCount = nodes.count
        cachedTopoHierarchyRev = hierarchyRev
        cachedTopoModelRev = topologyRevision
    }

    /// Recalculates world transforms for all nodes based on their local transforms.
    ///
    /// Call this after modifying node local transforms (translation, rotation, scale)
    /// to propagate changes through the hierarchy. This is automatically called
    /// during animation updates.
    ///
    /// - Complexity: O(n) where n is the number of nodes.
    public func updateNodeTransforms() {
        updateNodeTransformsHierarchyOnly()
        updateAttachmentWorldTransformsLocked()
    }

    internal func cloneInstanceModel(device targetDevice: MTLDevice?, enableSpringBone: Bool) throws -> VRMModel {
        var textureOrigins: [ObjectIdentifier: VRMTexture] = [:]
        return try withLock {
            try cloneInstanceModelLocked(
                device: targetDevice ?? self.device,
                enableSpringBone: enableSpringBone,
                textureOrigins: &textureOrigins)
        }
    }

    /// `textureOrigins` receives the source wrapper of every cloned texture, keyed by the clone.
    internal func cloneInstanceModelLocked(
        device targetDevice: MTLDevice?,
        enableSpringBone: Bool,
        textureOrigins: inout [ObjectIdentifier: VRMTexture]
    ) throws -> VRMModel {
        let clonedHumanoid: VRMHumanoid?
        if let h = humanoid {
            let copyH = VRMHumanoid()
            copyH.humanBones = h.humanBones
            clonedHumanoid = copyH
        } else {
            clonedHumanoid = nil
        }

        let clone = VRMModel(
            specVersion: specVersion,
            meta: meta,
            humanoid: clonedHumanoid,
            gltf: nil
        )
        clone.baseURL = baseURL
        clone.device = targetDevice
        clone.estimatedHostBufferBytes = estimatedHostBufferBytes
        clone.outlineWidthMaskTextureIndices = outlineWidthMaskTextureIndices
        clone.uvAnimationMaskTextureIndices = uvAnimationMaskTextureIndices
        clone.vrm0MaterialProperties = vrm0MaterialProperties
        clone.nodeConstraints = nodeConstraints
        clone.faceLandmarks = faceLandmarks
        clone.firstPerson = firstPerson
        clone.lookAt = lookAt
        clone.expressions = expressions
        clone.cachedHostSyntheticColliders = cachedHostSyntheticColliders

        var textureMap: [ObjectIdentifier: VRMTexture] = [:]
        textureMap.reserveCapacity(textures.count)
        var clonedTextures: [VRMTexture] = []
        clonedTextures.reserveCapacity(textures.count)
        for tex in textures {
            let copy = VRMTexture(name: tex.name, mtlTexture: tex.mtlTexture)
            copy.sampler = tex.sampler
            textureMap[ObjectIdentifier(tex)] = copy
            textureOrigins[ObjectIdentifier(copy)] = tex
            clonedTextures.append(copy)
        }

        func remapTexture(_ original: VRMTexture?) -> VRMTexture? {
            guard let original else { return nil }
            if let existing = textureMap[ObjectIdentifier(original)] {
                return existing
            }
            let copy = VRMTexture(name: original.name, mtlTexture: original.mtlTexture)
            copy.sampler = original.sampler
            textureMap[ObjectIdentifier(original)] = copy
            textureOrigins[ObjectIdentifier(copy)] = original
            clonedTextures.append(copy)
            return copy
        }

        var clonedMaterials: [VRMMaterial] = []
        clonedMaterials.reserveCapacity(materials.count)
        for material in materials {
            clonedMaterials.append(VRMMaterial(cloning: material, remapTexture: remapTexture))
        }

        // Reconstruct base visibility on cloned instances by removing transient hiding applied
        // by equipped cosmetics or strand replacements on the source blueprint.
        let cosmeticHiddenPrimKeys = hostHairOwnedPrimitiveKeysLocked()

        var clonedMeshes: [VRMMesh] = []
        clonedMeshes.reserveCapacity(meshes.count)
        for (meshIndex, mesh) in meshes.enumerated() {
            let copy = VRMMesh(name: mesh.name)
            copy.primitives = mesh.primitives.enumerated().map { primIndex, prim in
                let p = prim.cloneSharingGPUBuffers()
                if cosmeticHiddenPrimKeys.contains("\(meshIndex):\(primIndex)") {
                    p.isHidden = false
                }
                if p.firstPersonHiddenFlags.isEmpty {
                    p.firstPersonHiddenFlagsBuffer = prim.firstPersonHiddenFlagsBuffer
                }
                return p
            }
            clonedMeshes.append(copy)
        }

        var nodeMap: [ObjectIdentifier: VRMNode] = [:]
        nodeMap.reserveCapacity(nodes.count)
        var clonedNodes: [VRMNode] = []
        clonedNodes.reserveCapacity(nodes.count)
        for node in nodes {
            let copy = VRMNode(
                index: node.index,
                name: node.name,
                translation: node.translation,
                rotation: node.rotation,
                scale: node.scale,
                mesh: node.mesh,
                skin: node.skin
            )
            copy.initialTranslation = node.initialTranslation
            copy.initialRotation = node.initialRotation
            copy.initialScale = node.initialScale
            copy.isHidden = node.isHidden
            nodeMap[ObjectIdentifier(node)] = copy
            clonedNodes.append(copy)
        }

        for (idx, node) in nodes.enumerated() {
            let clonedParent = clonedNodes[idx]
            for child in node.children {
                if let clonedChild = nodeMap[ObjectIdentifier(child)] {
                    clonedChild.setParentOffline(clonedParent)
                    clonedParent.children.append(clonedChild)
                }
            }
        }

        var clonedSkins: [VRMSkin] = []
        clonedSkins.reserveCapacity(skins.count)
        for skin in skins {
            let remappedJoints = skin.joints.map { joint in
                nodeMap[ObjectIdentifier(joint)] ?? joint
            }
            let remappedRoot = skin.skeleton.flatMap { nodeMap[ObjectIdentifier($0)] }
            let copySkin = VRMSkin(name: skin.name)
            copySkin.joints = remappedJoints
            copySkin.inverseBindMatrices = skin.inverseBindMatrices
            copySkin.skeleton = remappedRoot
            clonedSkins.append(copySkin)
        }

        clone.enableSpringBoneSegmentCollision = enableSpringBoneSegmentCollision
        clone.springBoneColliderAugmentationRequested = springBoneColliderAugmentationRequested
        clone.textures = clonedTextures
        clone.materials = clonedMaterials
        clone.meshes = clonedMeshes
        clone.nodes = clonedNodes
        clone.skins = clonedSkins
        clone.loadDiagnostics = loadDiagnostics
        clone.buildNodeLookupTable()
        clone.updateNodeTransformsHierarchyOnly()
        clone.finalizeModelLocalBounds()

        if let sb = springBone {
            clone.springBone = sb
            clone.didExpandVRM0SpringBoneChains = didExpandVRM0SpringBoneChains
            if enableSpringBone, let dev = targetDevice {
                // An initialised blueprint already holds the colliders its load options asked for.
                try clone.initializeSpringBoneGPUSystem(
                    device: dev,
                    syntheticColliders: springBoneBuffers == nil
                        ? (springBoneColliderAugmentationRequested ? .synthesize : .omit)
                        : .keep
                )
            }
        }

        if let embeddedHandle = embeddedHairStrandHandle,
           let embeddedInstance = hairStrandInstances.first(where: { $0.handle == embeddedHandle }) {
            let mountedHandle = clone.mountEmbeddedHairStrands(
                embeddedInstance.asset,
                style: embeddedInstance.style,
                transform: embeddedInstance.transform,
                firstPersonFlag: embeddedInstance.firstPersonFlag,
                precomputedIBMs: embeddedInstance.jointInverseBindMatrices
            )
            if let mountedHandle, embeddedInstance.isHidden {
                _ = clone.setHairStrandsHidden(true, for: mountedHandle)
            }
        }

        return clone
    }

    // MARK: - Index/Accessor Audit

    /// Walks every mesh primitive and logs any index/accessor inconsistencies.
    ///
    /// Diagnostic tool used while debugging malformed glTF buffers; safe but
    /// noisy in production. Output goes through the package's `vrmLog` helper.
    public func runIndexAccessorAudit() {
        vrmLog("\n" + String(repeating: "=", count: 80))
        vrmLog("INDEX/ACCESSOR CONSISTENCY AUDIT")
        vrmLog(String(repeating: "=", count: 80))

        var totalPrimitives = 0
        var failedPrimitives = 0

        for (meshIndex, mesh) in meshes.enumerated() {
            let meshName = mesh.name ?? "mesh_\(meshIndex)"
            vrmLog("\n📦 Mesh \(meshIndex): \(meshName)")

            for (primitiveIndex, primitive) in mesh.primitives.enumerated() {
                totalPrimitives += 1

                // Get material name if available
                var materialName: String? = nil
                if let materialIndex = primitive.materialIndex,
                   materialIndex < materials.count {
                    materialName = materials[materialIndex].name ?? "material_\(materialIndex)"
                }

                // Run audit
                let passed = primitive.auditIndexConsistency(
                    meshIndex: meshIndex,
                    primitiveIndex: primitiveIndex,
                    materialName: materialName
                )

                if !passed {
                    failedPrimitives += 1
                    vrmLog("    🚨 PRIMITIVE FAILED AUDIT!")
                }
            }
        }

        vrmLog("\n" + String(repeating: "=", count: 80))
        vrmLog("AUDIT SUMMARY:")
        vrmLog("  Total primitives: \(totalPrimitives)")
        vrmLog("  Failed primitives: \(failedPrimitives)")
        if failedPrimitives > 0 {
            vrmLog("  ❌ AUDIT FAILED - Found \(failedPrimitives) primitives with index/accessor issues")
        } else {
            vrmLog("  ✅ AUDIT PASSED - All primitives have valid index/accessor data")
        }
        vrmLog(String(repeating: "=", count: 80) + "\n")
    }

    // MARK: - Convenience Methods for Bone Manipulation

    /// Sets the local rotation for a specific humanoid bone.
    ///
    /// This is a convenience method for directly manipulating bone rotations. The rotation
    /// is applied in the bone's local space (relative to its parent).
    ///
    /// - Parameters:
    ///   - rotation: The quaternion rotation to apply in local space
    ///   - bone: The humanoid bone to rotate (e.g., `.leftUpperArm`, `.head`)
    ///
    /// ## Example
    /// ```swift
    /// // Rotate the head to look left
    /// let rotation = simd_quatf(angle: Float.pi/4, axis: SIMD3<Float>(0, 1, 0))
    /// model.setLocalRotation(rotation, for: .head)
    /// ```
    public func setLocalRotation(_ rotation: simd_quatf, for bone: VRMHumanoidBone) {
        guard let humanoid = humanoid,
              let nodeIndex = humanoid.getBoneNode(bone),
              nodeIndex < nodes.count else {
            vrmLog("[VRMModel] Warning: Cannot set rotation for bone \(bone) - bone not found")
            return
        }
        
        withLock {
            nodes[nodeIndex].rotation = rotation
            nodes[nodeIndex].updateLocalMatrix()
        }
    }

    /// Gets the local rotation for a specific humanoid bone.
    ///
    /// - Parameter bone: The humanoid bone to query (e.g., `.leftUpperArm`, `.head`)
    /// - Returns: The current local rotation quaternion, or `nil` if the bone doesn't exist
    ///
    /// ## Example
    /// ```swift
    /// // Get current head rotation
    /// if let currentRotation = model.getLocalRotation(for: .head) {
    ///     print("Head is rotated: \(currentRotation)")
    /// }
    /// ```
    public func getLocalRotation(for bone: VRMHumanoidBone) -> simd_quatf? {
        guard let humanoid = humanoid,
              let nodeIndex = humanoid.getBoneNode(bone),
              nodeIndex < nodes.count else {
            return nil
        }
        
        return withLock {
            nodes[nodeIndex].rotation
        }
    }

    /// Sets the translation of the hips bone.
    ///
    /// This is commonly used for root motion - moving the character's entire body
    /// through the scene. The hips is the root of the humanoid skeleton.
    ///
    /// - Parameter translation: The translation vector in local space (typically relative to parent)
    ///
    /// ## Example
    /// ```swift
    /// // Move character up by 1 unit (jump)
    /// model.setHipsTranslation(SIMD3<Float>(0, 1, 0))
    /// ```
    public func setHipsTranslation(_ translation: simd_float3) {
        guard let humanoid = humanoid,
              let hipsIndex = humanoid.getBoneNode(.hips),
              hipsIndex < nodes.count else {
            vrmLog("[VRMModel] Warning: Cannot set hips translation - hips bone not found")
            return
        }
        
        withLock {
            nodes[hipsIndex].translation = translation
            nodes[hipsIndex].updateLocalMatrix()
        }
    }

    /// Gets the current translation of the hips bone.
    ///
    /// - Returns: The current hips translation in local space, or `nil` if hips bone doesn't exist
    ///
    /// ## Example
    /// ```swift
    /// // Get current hips position
    /// if let hipsPos = model.getHipsTranslation() {
    ///     print("Character is at: \(hipsPos)")
    /// }
    /// ```
    public func getHipsTranslation() -> simd_float3? {
        guard let humanoid = humanoid,
              let hipsIndex = humanoid.getBoneNode(.hips),
              hipsIndex < nodes.count else {
            return nil
        }
        
        return withLock {
            nodes[hipsIndex].translation
        }
    }
}

// MARK: - Supporting Classes

/// Humanoid bone configuration for a VRM avatar.
///
/// Maps standard humanoid bones (hips, spine, arms, legs, etc.) to node indices
/// in the model's scene graph. This enables animations to target bones by semantic
/// name rather than model-specific node names.
///
/// ## Required Bones
/// VRM requires these bones: hips, spine, head, and all arm/leg bones.
/// Use `validate()` to check if all required bones are present.
public final class VRMHumanoid {
    /// Maps humanoid bone types to their node references.
    public var humanBones: [VRMHumanoidBone: VRMHumanBone] = [:] {
        didSet {
            rebuildOrdinalTable()
        }
    }

    private var boneNodesByOrdinal: ContiguousArray<Int32> = ContiguousArray(
        repeating: -1,
        count: VRMHumanoidBone.boneCount
    )

    private func rebuildOrdinalTable() {
        for i in 0..<VRMHumanoidBone.boneCount {
            boneNodesByOrdinal[i] = -1
        }
        for (bone, entry) in humanBones {
            boneNodesByOrdinal[bone.ordinal] = Int32(entry.node)
        }
    }

    /// A reference to a humanoid bone's node.
    public struct VRMHumanBone: Sendable {
        /// The index into `VRMModel.nodes` for this bone.
        public let node: Int

        /// Creates a humanoid bone reference pointing at the given node index.
        public init(node: Int) {
            self.node = node
        }
    }

    /// Creates an empty humanoid configuration. Populate ``humanBones`` to map bones to nodes.
    public init() {}

    /// Returns the node index for a humanoid bone in O(1) without dictionary hashing.
    ///
    /// - Parameter bone: The bone type to look up (e.g., `.hips`, `.leftHand`).
    /// - Returns: The node index, or `nil` if the bone isn't mapped.
    @inline(__always)
    public func getBoneNode(_ bone: VRMHumanoidBone) -> Int? {
        let idx = boneNodesByOrdinal[bone.ordinal]
        return idx >= 0 ? Int(idx) : nil
    }

    /// Validates that all required humanoid bones are present.
    ///
    /// - Parameter filePath: Optional file path for error messages.
    /// - Throws: `VRMError.missingRequiredBone` if a required bone is missing.
    public func validate(filePath: String? = nil) throws {
        // Check all required bones are present
        for bone in VRMHumanoidBone.allCases where bone.isRequired {
            guard humanBones[bone] != nil else {
                let availableBoneNames = humanBones.keys.map { $0.rawValue }
                throw VRMError.missingRequiredBone(
                    bone: bone,
                    availableBones: availableBoneNames,
                    filePath: filePath
                )
            }
        }
    }
}

/// First-person camera configuration for VRM avatars.
///
/// Defines which meshes should be visible or hidden when rendering from the avatar's
/// perspective. This prevents the avatar's head from blocking the camera view.
public final class VRMFirstPerson {
    /// Mesh visibility annotations for first-person rendering.
    public var meshAnnotations: [VRMMeshAnnotation] = []

    /// Annotation specifying how a mesh should be rendered in first-person view.
    public struct VRMMeshAnnotation: Sendable {
        /// The node index of the annotated mesh.
        public let node: Int
        /// The visibility flag for this mesh.
        public let type: VRMFirstPersonFlag

        /// Creates a mesh annotation associating a node with a first-person visibility flag.
        public init(node: Int, type: VRMFirstPersonFlag) {
            self.node = node
            self.type = type
        }
    }

    /// Creates an empty first-person configuration. Populate ``meshAnnotations`` per mesh.
    public init() {}
}

/// Eye gaze (look-at) configuration for VRM avatars.
///
/// Defines how the avatar's eyes track a target point, including the offset from the
/// head bone and range limits for horizontal and vertical eye movement.
public final class VRMLookAt {
    /// The method used to control gaze (bone rotation or blend shapes).
    public var type: VRMLookAtType = .bone

    /// Offset from the head bone to the eye position in local space.
    public var offsetFromHeadBone: SIMD3<Float> = [0, 0, 0]

    /// Range map for inward horizontal eye movement.
    public var rangeMapHorizontalInner: VRMLookAtRangeMap = VRMLookAtRangeMap()

    /// Range map for outward horizontal eye movement.
    public var rangeMapHorizontalOuter: VRMLookAtRangeMap = VRMLookAtRangeMap()

    /// Range map for downward vertical eye movement.
    public var rangeMapVerticalDown: VRMLookAtRangeMap = VRMLookAtRangeMap()

    /// Range map for upward vertical eye movement.
    public var rangeMapVerticalUp: VRMLookAtRangeMap = VRMLookAtRangeMap()

    /// Creates a look-at configuration with default range maps and zero head offset.
    public init() {}
}

/// Facial expression configuration for VRM avatars.
///
/// Contains both preset expressions (happy, angry, sad, etc.) defined by the VRM spec
/// and custom expressions defined by the model creator.
///
/// ## Usage
/// ```swift
/// // Get a preset expression
/// if let happy = model.expressions?.preset[.happy] {
///     // Apply with VRMExpressionController
/// }
///
/// // Get a custom expression
/// if let wink = model.expressions?.custom["wink"] {
///     // Apply custom expression
/// }
/// ```
public final class VRMExpressions {
    /// Standard VRM expressions (happy, angry, sad, surprised, blink, etc.).
    public var preset: [VRMExpressionPreset: VRMExpression] = [:]

    /// Model-specific custom expressions keyed by name.
    public var custom: [String: VRMExpression] = [:]

    /// Creates an empty expressions container. Populate ``preset`` and ``custom`` during loading.
    public init() {}
}

