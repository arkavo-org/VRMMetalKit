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
import simd

/// One control vertex along a GPU hair guide curve.
public struct VRMHairStrandControlPoint: Codable, Equatable, Hashable, Sendable {
    /// Position in head-local bind space (when `space == .headLocal`) or model bind space.
    public var position: SIMD3<Float>
    /// Base individual strand radius in meters (typically `0.0012...0.0032`).
    public var radius: Float
    /// Indices into the strand asset's joint node table.
    public var joints: SIMD4<UInt32>
    /// Normalized skinning weights corresponding to `joints`.
    public var weights: SIMD4<Float>

    public init(
        position: SIMD3<Float>,
        radius: Float = 0.0022,
        joints: SIMD4<UInt32> = .zero,
        weights: SIMD4<Float> = SIMD4<Float>(1, 0, 0, 0)
    ) {
        self.position = position
        self.radius = radius
        self.joints = joints
        self.weights = weights
    }
}

/// Guide curve driving a procedural clump of GPU-tessellated hair strands in Metal mesh shaders.
public struct VRMHairStrandGuide: Codable, Equatable, Hashable, Sendable {
    public var controlPoints: [VRMHairStrandControlPoint]
    /// Number of child strands emitted around this guide at `strandDensityScale == 1.0` (`1...32`).
    public var strandsInClump: Int
    /// Cross-sectional radius of the clump around the guide curve in meters.
    public var clumpRadiusM: Float
    /// Helical wave / curl displacement amplitude in meters.
    public var curlAmplitudeM: Float
    /// Curl turns along the full length of the guide.
    public var curlFrequency: Float
    /// Random tip/outer flyaway displacement amplitude in meters.
    public var frizzAmplitudeM: Float
    /// Per-clump linear RGB tint multiplier.
    public var colorTint: SIMD3<Float>
    /// Per-clump ribbon width multiplier.
    public var widthMultiplier: Float
    /// Deterministic RNG seed for repeatable strand placement.
    public var seed: UInt32

    public init(
        controlPoints: [VRMHairStrandControlPoint],
        strandsInClump: Int = 20,
        clumpRadiusM: Float = 0.016,
        curlAmplitudeM: Float = 0.004,
        curlFrequency: Float = 1.5,
        frizzAmplitudeM: Float = 0.003,
        colorTint: SIMD3<Float> = SIMD3<Float>(1, 1, 1),
        widthMultiplier: Float = 1.0,
        seed: UInt32 = 1
    ) {
        self.controlPoints = controlPoints
        self.strandsInClump = max(1, min(strandsInClump, 32))
        self.clumpRadiusM = clumpRadiusM
        self.curlAmplitudeM = curlAmplitudeM
        self.curlFrequency = curlFrequency
        self.frizzAmplitudeM = frizzAmplitudeM
        self.colorTint = colorTint
        self.widthMultiplier = widthMultiplier
        self.seed = seed
    }
}

/// Coordinate space of a ``VRMHairStrandAsset``'s guide control points.
public enum VRMHairStrandSpace: String, Codable, Equatable, Hashable, Sendable {
    /// Control points are authored relative to the host's `head` humanoid bone.
    case headLocal
    /// Control points are authored in host model bind space and driven by explicit host node indices.
    case modelBindSpace
}

/// Portable guide-curve hair asset for the Ultra Metal 4 `object` + `mesh` shader strand pipeline
/// (`ARKAVO_hair_strands` extension payload).
public struct VRMHairStrandAsset: Codable, Equatable, Hashable, Sendable {
    public static let extensionName = "ARKAVO_hair_strands"
    public static let currentSchemaVersion = "0.1"

    public var schemaVersion: String
    public var name: String
    public var space: VRMHairStrandSpace
    public var guides: [VRMHairStrandGuide]
    /// Optional host node indices (into `VRMModel.nodes`) driving skinned guides in `.modelBindSpace`.
    public var jointNodeIndices: [Int]
    /// Optional skull fit metadata enabling automatic scaling across adult, teen, and chibi heads.
    public var headFit: VRMHairFitMetadata?
    /// Default 3-stop pigment and highlight styling for this strand hairstyle.
    public var defaultStyle: VRMHairStyle

    public init(
        name: String,
        space: VRMHairStrandSpace = .headLocal,
        guides: [VRMHairStrandGuide],
        jointNodeIndices: [Int] = [],
        headFit: VRMHairFitMetadata? = VRMHairFitMetadata(),
        defaultStyle: VRMHairStyle = VRMHairStyle.ombre(
            root: SIMD3<Float>(0.08, 0.05, 0.04),
            mid: SIMD3<Float>(0.22, 0.13, 0.09),
            tip: SIMD3<Float>(0.36, 0.22, 0.14)
        ),
        schemaVersion: String = VRMHairStrandAsset.currentSchemaVersion
    ) {
        self.schemaVersion = schemaVersion
        self.name = name
        self.space = space
        self.guides = guides
        self.jointNodeIndices = jointNodeIndices
        self.headFit = headFit
        self.defaultStyle = defaultStyle
    }

    public var totalControlPoints: Int {
        guides.reduce(0) { $0 + $1.controlPoints.count }
    }

    public var maxStrandCount: Int {
        guides.reduce(0) { $0 + $1.strandsInClump }
    }
}

/// Opaque handle identifying an active GPU strand hair attachment on a ``VRMModel``.
public struct VRMHairStrandHandle: Hashable, Sendable {
    public let id: UUID
    public init(id: UUID = UUID()) { self.id = id }
}

/// Options for equipping a ``VRMHairStrandAsset`` onto a ``VRMModel``.
public struct VRMHairStrandOptions: Sendable {
    /// Automatically hides host base hair primitives while this strand hairstyle is equipped.
    /// Set to `false` when using extracted strands to augment an existing card hairstyle.
    public var hideHostHair: Bool
    /// Mutes hidden host hair SpringBone chains when `hideHostHair == true`.
    public var muteHostHairSpringBones: Bool
    /// Optional custom predicate identifying host hair materials to hide.
    public var hostHairMaterialMatcher: (@Sendable (String?) -> Bool)?
    /// Live style override (defaults to `asset.defaultStyle`).
    public var style: VRMHairStyle?
    /// Local transform offset applied relative to the head anchor for `.headLocal` assets.
    public var transform: VRMAttachmentTransform

    public init(
        hideHostHair: Bool = true,
        muteHostHairSpringBones: Bool = false,
        hostHairMaterialMatcher: (@Sendable (String?) -> Bool)? = nil,
        style: VRMHairStyle? = nil,
        transform: VRMAttachmentTransform = .identity
    ) {
        self.hideHostHair = hideHostHair
        self.muteHostHairSpringBones = muteHostHairSpringBones
        self.hostHairMaterialMatcher = hostHairMaterialMatcher
        self.style = style
        self.transform = transform
    }
}

/// Live mounted strand hair instance owned by a ``VRMModel``.
public final class VRMHairStrandInstance: @unchecked Sendable {
    public let handle: VRMHairStrandHandle
    public let asset: VRMHairStrandAsset
    public internal(set) var style: VRMHairStyle
    public internal(set) var isHidden: Bool = false
    public internal(set) var transform: VRMAttachmentTransform
    /// Resolved uniform scale adapting `.headLocal` guides to the host's cranium radius.
    public let fitScale: Float
    /// Resolved head-local translation aligning the authored cranium center to the host's cranium center.
    public let fitTranslation: SIMD3<Float>
    /// Cranium center in host `.head`-local space (used to compute smooth macro lock normals).
    internal let hostHeadCenterLocal: SIMD3<Float>
    /// Joint nodes resolved from `asset.jointNodeIndices` (empty for pure head-anchored guides).
    internal let jointNodes: [VRMNode]
    /// Inverse bind matrices for `jointNodes` (in host model bind space).
    internal let jointInverseBindMatrices: [float4x4]
    /// Anchor node (typically host `.head`) for `.headLocal` strand guides.
    internal weak var anchorNode: VRMNode?

    internal init(
        handle: VRMHairStrandHandle,
        asset: VRMHairStrandAsset,
        style: VRMHairStyle,
        transform: VRMAttachmentTransform,
        fitScale: Float,
        fitTranslation: SIMD3<Float>,
        hostHeadCenterLocal: SIMD3<Float>,
        jointNodes: [VRMNode],
        jointInverseBindMatrices: [float4x4],
        anchorNode: VRMNode?
    ) {
        self.handle = handle
        self.asset = asset
        self.style = style
        self.transform = transform
        self.fitScale = fitScale
        self.fitTranslation = fitTranslation
        self.hostHeadCenterLocal = hostHeadCenterLocal
        self.jointNodes = jointNodes
        self.jointInverseBindMatrices = jointInverseBindMatrices
        self.anchorNode = anchorNode
    }
}

// MARK: - VRMModel GPU Strand Hair APIs

extension VRMModel {
    /// Attaches a ``VRMHairStrandAsset`` for Ultra-tier Metal 4 mesh-shader strand rendering.
    @discardableResult
    public func attachHairStrands(
        _ asset: VRMHairStrandAsset,
        options: VRMHairStrandOptions = VRMHairStrandOptions()
    ) -> VRMHairStrandHandle {
        let handle = VRMHairStrandHandle()
        let matcher = options.hostHairMaterialMatcher ?? VRMHairCosmeticOptions.defaultMatchesHostHairMaterial
        var changedVisibility = false

        withLock {
            let headNode = humanoid?.getBoneNode(.head).flatMap { nodes[safe: $0] }
            var boneToNode: [VRMHumanoidBone: VRMNode] = [:]
            var bindWorlds: [ObjectIdentifier: float4x4] = [:]
            if let humanoid {
                for (bone, entry) in humanoid.humanBones where entry.node >= 0 && entry.node < nodes.count {
                    let node = nodes[entry.node]
                    boneToNode[bone] = node
                    bindWorlds[ObjectIdentifier(node)] = VRMSkeletonRemapper.bindWorldMatrix(of: node)
                }
            }

            var fitScale: Float = 1.0
            var fitTranslation: SIMD3<Float> = .zero
            let hostFit = estimateHostHeadFitLocked(boneToNode: boneToNode, bindWorlds: bindWorlds)
            let hostHeadCenterLocal = hostFit?.center ?? SIMD3<Float>(0, 0.10, -0.014)
            if asset.space == .headLocal,
               let fit = asset.headFit, fit.headRadiusM > 0.02,
               let hostFit {
                fitScale = max(0.45, min(2.0, hostFit.radius / fit.headRadiusM))
                fitTranslation = hostFit.center - fit.headCenterOffset * fitScale
            }

            var jointNodes: [VRMNode] = []
            var ibms: [float4x4] = []
            if asset.space == .modelBindSpace && !asset.jointNodeIndices.isEmpty {
                jointNodes.reserveCapacity(asset.jointNodeIndices.count)
                ibms.reserveCapacity(asset.jointNodeIndices.count)
                for nodeIdx in asset.jointNodeIndices {
                    if let node = nodes[safe: nodeIdx] {
                        jointNodes.append(node)
                        let bindWorld = VRMSkeletonRemapper.bindWorldMatrix(of: node)
                        ibms.append(simd_inverse(bindWorld))
                    } else if let headNode {
                        jointNodes.append(headNode)
                        ibms.append(simd_inverse(VRMSkeletonRemapper.bindWorldMatrix(of: headNode)))
                    }
                }
            }

            let instance = VRMHairStrandInstance(
                handle: handle,
                asset: asset,
                style: options.style ?? asset.defaultStyle,
                transform: options.transform,
                fitScale: fitScale,
                fitTranslation: fitTranslation,
                hostHeadCenterLocal: hostHeadCenterLocal,
                jointNodes: jointNodes,
                jointInverseBindMatrices: ibms,
                anchorNode: headNode
            )
            hairStrandInstances.append(instance)

            var hiddenPrims: [(meshIndex: Int, primitiveIndex: Int)] = []
            if options.hideHostHair {
                for (meshIndex, mesh) in meshes.enumerated() {
                    for (primIndex, prim) in mesh.primitives.enumerated() {
                        guard !prim.isHidden,
                              let matIdx = prim.materialIndex,
                              let mat = materials[safe: matIdx],
                              matcher(mat.name) else { continue }
                        prim.isHidden = true
                        hiddenPrims.append((meshIndex, primIndex))
                        changedVisibility = true
                    }
                }
            }
            var mutedChains: Set<Int> = []
            if options.muteHostHairSpringBones && options.hideHostHair {
                mutedChains = hostHairSpringChainIndicesLocked(materialMatcher: matcher)
            }
            if !hiddenPrims.isEmpty || !mutedChains.isEmpty {
                let recordKey = VRMAttachmentHandle(id: handle.id)
                hiddenHostHairRecords[recordKey] = HiddenHostHairRecord(
                    hiddenPrimitives: hiddenPrims,
                    mutedSpringChainIndices: mutedChains
                )
                if !mutedChains.isEmpty { bumpPhysicsRevisionLocked() }
            }
            bumpTopologyRevisionLocked()
            if changedVisibility { bumpVisibilityRevisionLocked() }
        }

        if changedVisibility {
            finalizeModelLocalBounds()
        }
        return handle
    }

    /// Detaches a mounted GPU strand hairstyle and restores any host hair hidden by it.
    @discardableResult
    public func detachHairStrands(_ handle: VRMHairStrandHandle) -> Bool {
        var restoredVisibility = false
        let removed: Bool = withLock {
            let before = hairStrandInstances.count
            hairStrandInstances.removeAll { $0.handle == handle }
            guard hairStrandInstances.count != before else { return false }
            let recordKey = VRMAttachmentHandle(id: handle.id)
            if let record = hiddenHostHairRecords.removeValue(forKey: recordKey) {
                if restoreHostHairRecordLocked(record) {
                    restoredVisibility = true
                    bumpVisibilityRevisionLocked()
                }
                if !record.mutedSpringChainIndices.isEmpty {
                    bumpPhysicsRevisionLocked()
                }
            }
            bumpTopologyRevisionLocked()
            return true
        }
        if restoredVisibility {
            finalizeModelLocalBounds()
        }
        return removed
    }

    /// Updates the live dye/gradient/sheen styling of a mounted GPU strand hairstyle.
    @discardableResult
    public func setHairStrandStyle(_ style: VRMHairStyle, for handle: VRMHairStrandHandle) -> Bool {
        withLock {
            guard let inst = hairStrandInstances.first(where: { $0.handle == handle }) else {
                return false
            }
            inst.style = style
            bumpMaterialRevisionLocked()
            return true
        }
    }

    /// Shows or hides a mounted GPU strand hairstyle without rebuilding GPU buffers.
    @discardableResult
    public func setHairStrandsHidden(_ hidden: Bool, for handle: VRMHairStrandHandle) -> Bool {
        withLock {
            guard let inst = hairStrandInstances.first(where: { $0.handle == handle }) else {
                return false
            }
            if inst.isHidden != hidden {
                inst.isHidden = hidden
                bumpVisibilityRevisionLocked()
            }
            return true
        }
    }
}

// MARK: - Procedural & SpringBone-Extracted Strand Generators

/// Built-in generator producing Ultra-tier ``VRMHairStrandAsset`` guide curves either
/// from parametric cosmetic hairstyles or directly from an existing avatar's SpringBone hair chains.
public enum VRMHairStrandGenerator {
    /// Extracts live-skinned GPU strand guides directly from an avatar's existing hair
    /// SpringBone chains so Ultra strand hair animates with the model's exact hair physics.
    public static func extractFromSpringBones(
        model: VRMModel,
        strandsPerGuide: Int = 20,
        clumpRadiusM: Float = 0.022,
        strandRadiusM: Float = 0.0020,
        style: VRMHairStyle? = nil
    ) -> VRMHairStrandAsset? {
        model.withLock {
            guard let sb = model.springBone, !sb.springs.isEmpty else { return nil }
            let hairIndices = model.hostHairSpringChainIndicesLocked(
                materialMatcher: VRMHairCosmeticOptions.defaultMatchesHostHairMaterial
            )
            let chosenIndices = hairIndices.isEmpty
                ? Array(sb.springs.indices)
                : hairIndices.sorted()

            var jointNodeIndices: [Int] = []
            var nodeToSlot: [Int: UInt32] = [:]
            func slot(for nodeIndex: Int) -> UInt32 {
                if let existing = nodeToSlot[nodeIndex] { return existing }
                let next = UInt32(jointNodeIndices.count)
                jointNodeIndices.append(nodeIndex)
                nodeToSlot[nodeIndex] = next
                return next
            }

            var guides: [VRMHairStrandGuide] = []
            var seedCounter: UInt32 = 101
            for chainIdx in chosenIndices {
                let spring = sb.springs[chainIdx]
                let validNodes = spring.joints.compactMap { model.nodes[safe: $0.node] }
                guard validNodes.count >= 2 else { continue }

                var controlPoints: [VRMHairStrandControlPoint] = []
                controlPoints.reserveCapacity(validNodes.count + 1)

                // Extend a short scalp root stub if the parent node is available.
                if let rootParent = validNodes[0].parent, rootParent.index >= 0 {
                    let parentPos = VRMSkeletonRemapper.bindWorldMatrix(of: rootParent).columns.3
                    let firstPos = VRMSkeletonRemapper.bindWorldMatrix(of: validNodes[0]).columns.3
                    let p0 = SIMD3<Float>(parentPos.x, parentPos.y, parentPos.z)
                    let p1 = SIMD3<Float>(firstPos.x, firstPos.y, firstPos.z)
                    let scalpPos = simd_mix(p0, p1, SIMD3<Float>(repeating: 0.72))
                    let rootSlot = slot(for: rootParent.index)
                    controlPoints.append(VRMHairStrandControlPoint(
                        position: scalpPos,
                        radius: strandRadiusM * 0.9,
                        joints: SIMD4<UInt32>(rootSlot, 0, 0, 0),
                        weights: SIMD4<Float>(1, 0, 0, 0)
                    ))
                }

                for (k, node) in validNodes.enumerated() {
                    let m = VRMSkeletonRemapper.bindWorldMatrix(of: node)
                    let pos = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
                    let s0 = slot(for: node.index)
                    let sPrev = (k > 0) ? slot(for: validNodes[k - 1].index) : s0
                    let weights = (k > 0)
                        ? SIMD4<Float>(0.78, 0.22, 0, 0)
                        : SIMD4<Float>(1, 0, 0, 0)
                    controlPoints.append(VRMHairStrandControlPoint(
                        position: pos,
                        radius: strandRadiusM,
                        joints: SIMD4<UInt32>(s0, sPrev, 0, 0),
                        weights: weights
                    ))
                }

                // Append a soft tip continuation following the final bone segment.
                if controlPoints.count >= 2 {
                    let last = controlPoints[controlPoints.count - 1]
                    let prev = controlPoints[controlPoints.count - 2]
                    let extDir = last.position - prev.position
                    let extLen = simd_length(extDir)
                    if extLen > 1e-4 {
                        controlPoints.append(VRMHairStrandControlPoint(
                            position: last.position + extDir * 0.45,
                            radius: strandRadiusM * 0.65,
                            joints: last.joints,
                            weights: last.weights
                        ))
                    }
                }

                guides.append(VRMHairStrandGuide(
                    controlPoints: controlPoints,
                    strandsInClump: strandsPerGuide,
                    clumpRadiusM: clumpRadiusM,
                    curlAmplitudeM: 0.005,
                    curlFrequency: 1.4,
                    frizzAmplitudeM: 0.0035,
                    colorTint: SIMD3<Float>(1, 1, 1),
                    widthMultiplier: 1.0,
                    seed: seedCounter
                ))
                seedCounter &+= 37
            }

            guard !guides.isEmpty else { return nil }
            let resolvedStyle = style ?? inferDominantHairStyleLocked(model: model)
            return VRMHairStrandAsset(
                name: "ExtractedSpringStrands",
                space: .modelBindSpace,
                guides: guides,
                jointNodeIndices: jointNodeIndices,
                headFit: nil,
                defaultStyle: resolvedStyle
            )
        }
    }

    private static func clampOutsideEllipsoid(
        _ point: SIMD3<Float>,
        center: SIMD3<Float>,
        radii: SIMD3<Float>
    ) -> SIMD3<Float> {
        let d = point - center
        let q = SIMD3<Float>(d.x / radii.x, d.y / radii.y, d.z / radii.z)
        let len = simd_length(q)
        if len < 1.0 && len > 1e-5 {
            let pushed = q / len
            return center + SIMD3<Float>(pushed.x * radii.x, pushed.y * radii.y, pushed.z * radii.z)
        }
        return point
    }

    private static func sculptStylizedHair(
        name: String,
        headRadiusM: Float,
        lengthM: Float,
        strandsPerGuide: Int,
        curlAmplitudeM: Float,
        curlFrequency: Float,
        frizzAmplitudeM: Float,
        clumpScale: Float,
        inwardHemCurve: Float,
        bangCenterDropRatio: Float,
        style: VRMHairStyle
    ) -> VRMHairStrandAsset {
        var guides: [VRMHairStrandGuide] = []
        let R = max(headRadiusM, 0.05)
        let C = SIMD3<Float>(0, R, -R * 0.14)
        // Outer scalp shell slightly larger than the inner SpringBone skull collider so strands
        // glide cleanly over the forehead, temples, and crown apex with zero poke-through.
        let skullRadii = SIMD3<Float>(R * 1.07, R * 1.13, R * 1.08)
        let innerCapRadii = SIMD3<Float>(R * 1.04, R * 1.10, R * 1.05)
        var seed: UInt32 = 1001

        // 1. Inner crown root fill layer (dense scalp coverage from apex across top & upper forehead).
        let capRings: [(elevDeg: Float, count: Int, drop: Float)] = [
            (84, 14, R * 0.85),
            (68, 22, R * 0.92),
        ]
        for ring in capRings {
            let elev = ring.elevDeg * .pi / 180
            for i in 0..<ring.count {
                let az = (Float(i) + 0.5) / Float(ring.count) * (.pi * 2.0)
                let isFront = cos(az) > 0.35
                let dir = SIMD3<Float>(sin(az) * cos(elev), sin(elev), cos(az) * cos(elev))
                let root = C + SIMD3<Float>(dir.x * innerCapRadii.x, dir.y * innerCapRadii.y, dir.z * innerCapRadii.z)
                let outXZ = simd_length(SIMD2<Float>(dir.x, dir.z)) > 1e-4
                    ? simd_normalize(SIMD3<Float>(dir.x, 0, dir.z))
                    : SIMD3<Float>(0, 0, -1)
                let dropLen = isFront ? min(ring.drop, R * 0.92) : min(lengthM * 0.65, R * 1.45)

                var pts: [VRMHairStrandControlPoint] = []
                for s in 0..<6 {
                    let t = Float(s) / 5.0
                    var p = root
                        + outXZ * (R * 0.36 * sin(min(1, t * 1.7) * .pi * 0.5))
                        + SIMD3<Float>(0, R * 0.06 * sin(t * .pi) * (1 - t) - dropLen * pow(t, 1.25), 0)
                    p = clampOutsideEllipsoid(p, center: C, radii: innerCapRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.0019))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: max(12, strandsPerGuide - 6),
                    clumpRadiusM: 0.014 * clumpScale,
                    curlAmplitudeM: curlAmplitudeM * 0.35,
                    curlFrequency: curlFrequency,
                    frizzAmplitudeM: frizzAmplitudeM * 0.35,
                    colorTint: SIMD3<Float>(repeating: 0.82),
                    widthMultiplier: 1.15,
                    seed: seed
                ))
                seed &+= 41
            }
        }

        // 2. Crown part-line & full 360° upper volume draping smoothly over the cranium.
        let partX: Float = R * 0.06
        let partSteps = 14
        for sideSign in [-1.0 as Float, 1.0 as Float] {
            for i in 0..<partSteps {
                let frac = Float(i) / Float(partSteps - 1) // 0 (front crown) .. 1 (rear crown)
                let zPart = simd_mix(R * 0.56, -R * 0.42, frac)
                let xPart = partX + sideSign * R * 0.015
                let yCrown = C.y + skullRadii.y * sqrt(max(0.15, 1.0 - (xPart * xPart) / (skullRadii.x * skullRadii.x) - ((zPart) * (zPart)) / (skullRadii.z * skullRadii.z)))
                let root = SIMD3<Float>(xPart, yCrown, C.z + zPart)

                let drapeDir = simd_normalize(SIMD3<Float>(
                    sideSign * (0.92 - 0.35 * frac),
                    0,
                    simd_mix(0.35, -0.82, frac)
                ))
                let tangentXZ = SIMD3<Float>(-drapeDir.z, 0, drapeDir.x)
                let len = lengthM * (0.94 + 0.10 * sin(Float(i) * 1.7))

                var pts: [VRMHairStrandControlPoint] = []
                let steps = 9
                for s in 0..<steps {
                    let t = Float(s) / Float(steps - 1)
                    // Natural root lift at the part, arch gracefully over temple/parietal, then cascade down.
                    let lift = R * (0.11 - 0.03 * inwardHemCurve) * sin(min(1, t * 2.5) * .pi) * (1 - t)
                    let arch = R * ((1.02 - 0.14 * inwardHemCurve) * sin(min(1, t * 1.95) * .pi * 0.5))
                    let shoulderFlare = (t > 0.48) ? (t - 0.48) * (0.028 - inwardHemCurve * 0.08) : 0
                    let hemTuck = (t > 0.60) ? -inwardHemCurve * pow((t - 0.60) / 0.40, 1.65) * R * 0.36 : 0
                    let wave = sin(t * .pi * 2.4 + Float(i) * 0.65) * (curlAmplitudeM * 1.15) * t
                    var p = root
                        + drapeDir * (arch + shoulderFlare + hemTuck)
                        + tangentXZ * wave
                        + SIMD3<Float>(0, lift - len * pow(t, 1.24), 0)
                    p = clampOutsideEllipsoid(p, center: C, radii: skullRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.00185))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: strandsPerGuide,
                    clumpRadiusM: 0.0135 * clumpScale,
                    curlAmplitudeM: curlAmplitudeM,
                    curlFrequency: curlFrequency,
                    frizzAmplitudeM: frizzAmplitudeM,
                    seed: seed
                ))
                seed &+= 59
            }
        }

        // 3. Layered side & back cascade rings (rich silhouette volume behind ears & neck).
        let backRings: [(elevDeg: Float, count: Int, lenMul: Float, clump: Float, curlMul: Float)] = [
            (62, 26, 1.02, 0.0145, 1.0),
            (38, 28, 0.90, 0.0140, 0.9),
            (16, 22, 0.74, 0.0130, 0.7),
        ]
        for ring in backRings {
            let elev = ring.elevDeg * .pi / 180
            for i in 0..<ring.count {
                // Span from right temple (+52°) around back (180°) to left temple (308°).
                let frac = Float(i) / Float(max(1, ring.count - 1))
                let az = (52.0 + frac * 256.0) * .pi / 180.0
                let dir = SIMD3<Float>(sin(az) * cos(elev), sin(elev), cos(az) * cos(elev))
                let root = C + SIMD3<Float>(dir.x * skullRadii.x, dir.y * skullRadii.y, dir.z * skullRadii.z)
                let outXZ = simd_normalize(SIMD3<Float>(dir.x, 0, dir.z))
                let tangentXZ = SIMD3<Float>(-outXZ.z, 0, outXZ.x)
                let len = lengthM * ring.lenMul * (0.93 + 0.14 * sin(Float(i) * 2.1))

                var pts: [VRMHairStrandControlPoint] = []
                let steps = 8
                for s in 0..<steps {
                    let t = Float(s) / Float(steps - 1)
                    let arch = R * ((0.24 - 0.09 * inwardHemCurve) * sin(min(1, t * 2.0) * .pi * 0.5))
                    let flare = (t > 0.52) ? (t - 0.52) * (0.030 - inwardHemCurve * 0.07) : 0
                    let hemTuck = (t > 0.60) ? -inwardHemCurve * pow((t - 0.60) / 0.40, 1.65) * R * 0.34 : 0
                    let wave = sin(t * .pi * 2.2 + Float(i) * 0.75) * (curlAmplitudeM * 1.1) * t
                    var p = root
                        + outXZ * (arch + flare + hemTuck)
                        + tangentXZ * wave
                        + SIMD3<Float>(0, R * 0.05 * sin(t * .pi) * (1 - t) - len * pow(t, 1.18), 0)
                    p = clampOutsideEllipsoid(p, center: C, radii: skullRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.00185))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: strandsPerGuide,
                    clumpRadiusM: ring.clump * clumpScale,
                    curlAmplitudeM: curlAmplitudeM * ring.curlMul,
                    curlFrequency: curlFrequency,
                    frizzAmplitudeM: frizzAmplitudeM,
                    seed: seed
                ))
                seed &+= 53
            }
        }

        // 4a. Feathered, organic crown-originated forehead bangs (grouped into lush tapered salon locks).
        let bangSpecs: [(u: Float, dropAdd: Float, clump: Float, strands: Int, sweep: Float)] = [
            (-0.96, 0.24, 0.0115, 22, -0.04),
            (-0.78, 0.16, 0.0120, 22, -0.03),
            (-0.56, 0.11, 0.0130, 24, -0.02),
            (-0.34, 0.04, 0.0135, 24, -0.01),
            (-0.14, 0.09, 0.0130, 24,  0.00),
            ( 0.06, 0.02, 0.0135, 24,  0.01),
            ( 0.26, 0.10, 0.0130, 24,  0.02),
            ( 0.48, 0.06, 0.0125, 22,  0.03),
            ( 0.70, 0.15, 0.0120, 22,  0.03),
            ( 0.92, 0.23, 0.0115, 22,  0.04),
        ]
        for (i, spec) in bangSpecs.enumerated() {
            let u = spec.u
            let absU = abs(u)
            let rootX = u * R * 0.34
            let rootZ = C.z + R * (0.26 - 0.08 * absU)
            let rootY = C.y + skullRadii.y * sqrt(max(0.20, 1.0 - (rootX * rootX) / (skullRadii.x * skullRadii.x) - ((rootZ - C.z) * (rootZ - C.z)) / (skullRadii.z * skullRadii.z)))
            let root = SIMD3<Float>(rootX, rootY, rootZ)

            let targetTipY = C.y - R * (bangCenterDropRatio + spec.dropAdd)
            let targetTipX = u * R * 0.72 + spec.sweep * R
            let targetTipZ = C.z + R * (1.13 - 0.16 * absU * absU)
            let totalDrop = max(root.y - targetTipY, R * 0.78)

            var pts: [VRMHairStrandControlPoint] = []
            let steps = 8
            for s in 0..<steps {
                let t = Float(s) / Float(steps - 1)
                let archT = sin(min(1, t * 1.38) * .pi * 0.5)
                let x = simd_mix(root.x, targetTipX, pow(t, 0.85))
                let z = simd_mix(root.z, targetTipZ, archT) + R * 0.055 * sin(t * .pi) - R * 0.06 * pow(t, 2.3)
                let y = root.y + R * 0.045 * sin(min(1, t * 2.2) * .pi) * (1 - t) - totalDrop * pow(t, 1.40)
                let p = clampOutsideEllipsoid(SIMD3<Float>(x, y, z), center: C, radii: skullRadii)
                pts.append(VRMHairStrandControlPoint(position: p, radius: 0.00165))
            }
            guides.append(VRMHairStrandGuide(
                controlPoints: pts,
                strandsInClump: min(30, max(16, spec.strands)),
                clumpRadiusM: spec.clump * clumpScale,
                curlAmplitudeM: curlAmplitudeM * 0.12,
                curlFrequency: 1.0,
                frizzAmplitudeM: frizzAmplitudeM * 0.25,
                seed: seed &+ UInt32(i * 19)
            ))
            seed &+= 67
        }

        // 4b. Graceful cheek- and jaw-framing temple side locks (strictly outside the eyes).
        let sideLocksPerSide = 5
        for sideSign in [-1.0 as Float, 1.0 as Float] {
            for j in 0..<sideLocksPerSide {
                let frac = Float(j) / Float(sideLocksPerSide - 1) // 0 (front temple) .. 1 (behind cheekbone)
                let rootX = sideSign * R * simd_mix(0.32, 0.54, frac)
                let rootZ = C.z + R * simd_mix(0.26, -0.02, frac)
                let rootY = C.y + skullRadii.y * sqrt(max(0.18, 1.0 - (rootX * rootX) / (skullRadii.x * skullRadii.x) - ((rootZ - C.z) * (rootZ - C.z)) / (skullRadii.z * skullRadii.z)))
                let root = SIMD3<Float>(rootX, rootY, rootZ)

                let dropLen = R * simd_mix(1.72, min(2.35, lengthM / R * 0.88), frac)
                let outerX = sideSign * R * simd_mix(0.96, 1.14, frac)
                let jawTipX = sideSign * R * simd_mix(0.76, 0.94, frac)
                let cheekZ = C.z + R * simd_mix(0.74, 0.32, frac)

                var pts: [VRMHairStrandControlPoint] = []
                let steps = 8
                for s in 0..<steps {
                    let t = Float(s) / Float(steps - 1)
                    let arch = sin(min(1, t * 1.75) * .pi * 0.5)
                    let jawTuck = pow(max(0, t - 0.52) / 0.48, 1.6)
                    let x = simd_mix(simd_mix(root.x, outerX, arch), jawTipX, jawTuck)
                    let z = simd_mix(root.z, cheekZ, arch) - R * 0.08 * jawTuck
                    let y = root.y + R * 0.06 * sin(min(1, t * 2.2) * .pi) * (1 - t) - dropLen * pow(t, 1.28)
                    let p = clampOutsideEllipsoid(SIMD3<Float>(x, y, z), center: C, radii: skullRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.0016))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: max(16, strandsPerGuide - 4),
                    clumpRadiusM: 0.011 * clumpScale,
                    curlAmplitudeM: curlAmplitudeM * 0.42,
                    curlFrequency: curlFrequency * 0.85,
                    frizzAmplitudeM: frizzAmplitudeM * 0.40,
                    seed: seed
                ))
                seed &+= 73
            }
        }

        return VRMHairStrandAsset(
            name: name,
            space: .headLocal,
            guides: guides,
            headFit: VRMHairFitMetadata(headRadiusM: R, headCenterOffset: C),
            defaultStyle: style
        )
    }

    /// Generates a lush layered shoulder-length wavy cosmetic strand hairstyle in head-local space.
    public static func layeredWaves(
        headRadiusM: Float = 0.10,
        lengthM: Float = 0.34,
        strandsPerGuide: Int = 28,
        style: VRMHairStyle = .ombre(
            root: SIMD3<Float>(0.012, 0.006, 0.003),
            mid: SIMD3<Float>(0.044, 0.019, 0.009),
            tip: SIMD3<Float>(0.092, 0.044, 0.018)
        )
    ) -> VRMHairStrandAsset {
        sculptStylizedHair(
            name: "LayeredWavesStrands",
            headRadiusM: headRadiusM,
            lengthM: lengthM,
            strandsPerGuide: strandsPerGuide,
            curlAmplitudeM: 0.0062,
            curlFrequency: 1.5,
            frizzAmplitudeM: 0.0012,
            clumpScale: 1.0,
            inwardHemCurve: 0.0,
            bangCenterDropRatio: 0.28,
            style: style
        )
    }

    /// Generates a sleek chin-length bob cosmetic strand hairstyle in head-local space.
    public static func sleekBob(
        headRadiusM: Float = 0.10,
        strandsPerGuide: Int = 26,
        style: VRMHairStyle = .ombre(
            root: SIMD3<Float>(0.005, 0.007, 0.014),
            mid: SIMD3<Float>(0.013, 0.020, 0.044),
            tip: SIMD3<Float>(0.026, 0.036, 0.078),
            highlightTint: SIMD3<Float>(0.88, 0.93, 1.0)
        )
    ) -> VRMHairStrandAsset {
        sculptStylizedHair(
            name: "SleekBobStrands",
            headRadiusM: headRadiusM,
            lengthM: 0.21,
            strandsPerGuide: strandsPerGuide,
            curlAmplitudeM: 0.0015,
            curlFrequency: 0.8,
            frizzAmplitudeM: 0.0005,
            clumpScale: 0.84,
            inwardHemCurve: 1.0,
            bangCenterDropRatio: 0.26,
            style: style
        )
    }

    private static func inferDominantHairStyleLocked(model: VRMModel) -> VRMHairStyle {
        for mat in model.materials where VRMHairCosmeticOptions.defaultMatchesHostHairMaterial(mat.name) {
            let base = SIMD3<Float>(mat.baseColorFactor.x, mat.baseColorFactor.y, mat.baseColorFactor.z)
            let root = base * 0.52
            let tip = simd_clamp(base * 1.25, .zero, SIMD3<Float>(repeating: 1))
            return VRMHairStyle.ombre(root: root, mid: base, tip: tip)
        }
        return VRMHairStyle.ombre(
            root: SIMD3<Float>(0.015, 0.007, 0.004),
            mid: SIMD3<Float>(0.052, 0.022, 0.010),
            tip: SIMD3<Float>(0.118, 0.058, 0.024)
        )
    }
}
