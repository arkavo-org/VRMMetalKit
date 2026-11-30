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

/// Cache-friendly Structure-of-Arrays (SoA) skeleton sorted in topological parent-before-child order.
///
/// Every slot `i` satisfies `parentIndex[i] < Int32(i)` (with `-1` for root bones), allowing
/// ``propagateWorldTransforms(rootTransform:)`` to compute forward kinematics in a single
/// branchless linear sweep without pointer chasing, recursion, or ARC traffic.
public struct VRMSkeleton: Sendable {
    /// Number of bones in topological order.
    public let count: Int

    /// Topological parent slot for each bone (`-1` = root; guaranteed `< i` for all `i`).
    public let parentIndex: ContiguousArray<Int32>

    /// Original `VRMModel.nodes` index for each topological slot.
    public let sourceNodeIndex: ContiguousArray<Int32>

    /// Map from original `VRMModel.nodes` index to topological slot (`-1` if unmapped).
    public let slotForNodeIndex: ContiguousArray<Int32>

    /// O(1) map from `VRMHumanoidBone.ordinal` (`0..<63`) to topological slot (`-1` if absent).
    public let humanoidSlots: ContiguousArray<Int32>

    /// Immutable bind-pose translations in topological order.
    public let initialTranslations: ContiguousArray<SIMD3<Float>>

    /// Immutable bind-pose rotations in topological order.
    public let initialRotations: ContiguousArray<simd_quatf>

    /// Immutable bind-pose scales in topological order.
    public let initialScales: ContiguousArray<SIMD3<Float>>

    /// Live local translations in topological order.
    public var translations: ContiguousArray<SIMD3<Float>>

    /// Live local rotations in topological order.
    public var rotations: ContiguousArray<simd_quatf>

    /// Live local scales in topological order.
    public var scales: ContiguousArray<SIMD3<Float>>

    /// Recomputed `T * R * S` local matrices in topological order.
    public var localMatrices: ContiguousArray<simd_float4x4>

    /// Recomputed world-space matrices in topological order.
    public var worldMatrices: ContiguousArray<simd_float4x4>

    /// Builds a topologically ordered SoA skeleton from a scene graph and optional humanoid mapping.
    public init(nodes: [VRMNode], humanoid: VRMHumanoid? = nil) {
        var orderedNodes: [VRMNode] = []
        orderedNodes.reserveCapacity(nodes.count)
        var parents: ContiguousArray<Int32> = []
        parents.reserveCapacity(nodes.count)
        var srcIndices: ContiguousArray<Int32> = []
        srcIndices.reserveCapacity(nodes.count)

        var nodeToSlot = [ObjectIdentifier: Int32]()
        nodeToSlot.reserveCapacity(nodes.count)

        func visit(_ node: VRMNode, parentSlot: Int32, originalArrayIndex: Int) {
            let id = ObjectIdentifier(node)
            if nodeToSlot[id] != nil { return }
            let slot = Int32(orderedNodes.count)
            nodeToSlot[id] = slot
            orderedNodes.append(node)
            parents.append(parentSlot)
            srcIndices.append(Int32(originalArrayIndex))
        }

        var arrayIndexByID = [ObjectIdentifier: Int]()
        arrayIndexByID.reserveCapacity(nodes.count)
        for (idx, node) in nodes.enumerated() {
            arrayIndexByID[ObjectIdentifier(node)] = idx
        }

        func traverse(_ node: VRMNode, parentSlot: Int32) {
            let id = ObjectIdentifier(node)
            if nodeToSlot[id] != nil { return }
            let origIdx = arrayIndexByID[id] ?? node.index
            let mySlot = Int32(orderedNodes.count)
            visit(node, parentSlot: parentSlot, originalArrayIndex: origIdx)
            for child in node.children {
                traverse(child, parentSlot: mySlot)
            }
        }

        for node in nodes where node.parent == nil {
            traverse(node, parentSlot: -1)
        }
        if orderedNodes.count < nodes.count {
            for node in nodes {
                traverse(node, parentSlot: -1)
            }
        }

        let n = orderedNodes.count
        self.count = n
        self.parentIndex = parents
        self.sourceNodeIndex = srcIndices

        var revMap = ContiguousArray<Int32>(repeating: -1, count: nodes.count)
        for slot in 0..<n {
            let orig = Int(srcIndices[slot])
            if orig >= 0 && orig < revMap.count {
                revMap[orig] = Int32(slot)
            }
        }
        self.slotForNodeIndex = revMap

        var hSlots = ContiguousArray<Int32>(repeating: -1, count: VRMHumanoidBone.boneCount)
        if let humanoid {
            var slotForGLTFIndex = [Int: Int32]()
            slotForGLTFIndex.reserveCapacity(n)
            for slot in 0..<n {
                slotForGLTFIndex[orderedNodes[slot].index] = Int32(slot)
            }
            for bone in VRMHumanoidBone.allCases {
                if let nodeIdx = humanoid.getBoneNode(bone),
                   let slot = slotForGLTFIndex[nodeIdx] {
                    hSlots[bone.ordinal] = slot
                }
            }
        }
        self.humanoidSlots = hSlots

        var initT = ContiguousArray<SIMD3<Float>>()
        var initR = ContiguousArray<simd_quatf>()
        var initS = ContiguousArray<SIMD3<Float>>()
        var curT = ContiguousArray<SIMD3<Float>>()
        var curR = ContiguousArray<simd_quatf>()
        var curS = ContiguousArray<SIMD3<Float>>()
        var locals = ContiguousArray<simd_float4x4>()
        var worlds = ContiguousArray<simd_float4x4>()

        initT.reserveCapacity(n)
        initR.reserveCapacity(n)
        initS.reserveCapacity(n)
        curT.reserveCapacity(n)
        curR.reserveCapacity(n)
        curS.reserveCapacity(n)
        locals.reserveCapacity(n)
        worlds.reserveCapacity(n)

        for node in orderedNodes {
            initT.append(node.initialTranslation)
            initR.append(node.initialRotation)
            initS.append(node.initialScale)
            curT.append(node.translation)
            curR.append(node.rotation)
            curS.append(node.scale)
            locals.append(node.localMatrix)
            worlds.append(node.worldMatrix)
        }

        self.initialTranslations = initT
        self.initialRotations = initR
        self.initialScales = initS
        self.translations = curT
        self.rotations = curR
        self.scales = curS
        self.localMatrices = locals
        self.worldMatrices = worlds

        propagateWorldTransforms()
    }

    /// Returns the topological slot index for a standard VRM humanoid bone in O(1).
    @inline(__always)
    public func slot(for bone: VRMHumanoidBone) -> Int? {
        let s = humanoidSlots[bone.ordinal]
        return s >= 0 ? Int(s) : nil
    }

    /// Sets the local rotation of a humanoid bone in O(1).
    @inline(__always)
    public mutating func setRotation(_ rotation: simd_quatf, for bone: VRMHumanoidBone) {
        let s = humanoidSlots[bone.ordinal]
        if s >= 0 {
            rotations[Int(s)] = rotation
        }
    }

    /// Sets the local translation of a humanoid bone in O(1).
    @inline(__always)
    public mutating func setTranslation(_ translation: SIMD3<Float>, for bone: VRMHumanoidBone) {
        let s = humanoidSlots[bone.ordinal]
        if s >= 0 {
            translations[Int(s)] = translation
        }
    }

    /// Restores every bone to its authored bind pose and updates matrices.
    public mutating func resetToBindPose(rootTransform: simd_float4x4 = matrix_identity_float4x4) {
        translations = initialTranslations
        rotations = initialRotations
        scales = initialScales
        propagateWorldTransforms(rootTransform: rootTransform)
    }

    /// Recomputes `localMatrices` and `worldMatrices` across all bones in a single linear pass.
    public mutating func propagateWorldTransforms(rootTransform: simd_float4x4 = matrix_identity_float4x4) {
        guard count > 0 else { return }
        for i in 0..<count {
            let q = rotations[i]
            let s = scales[i]
            let t = translations[i]

            let x = q.imag.x, y = q.imag.y, z = q.imag.z, w = q.real
            let xx = x * x, yy = y * y, zz = z * z
            let xy = x * y, xz = x * z, yz = y * z
            let wx = w * x, wy = w * y, wz = w * z

            let col0 = SIMD4<Float>((1.0 - 2.0 * (yy + zz)) * s.x, (2.0 * (xy + wz)) * s.x, (2.0 * (xz - wy)) * s.x, 0.0)
            let col1 = SIMD4<Float>((2.0 * (xy - wz)) * s.y, (1.0 - 2.0 * (xx + zz)) * s.y, (2.0 * (yz + wx)) * s.y, 0.0)
            let col2 = SIMD4<Float>((2.0 * (xz + wy)) * s.z, (2.0 * (yz - wx)) * s.z, (1.0 - 2.0 * (xx + yy)) * s.z, 0.0)
            let col3 = SIMD4<Float>(t.x, t.y, t.z, 1.0)
            let local = simd_float4x4(col0, col1, col2, col3)
            localMatrices[i] = local

            let p = parentIndex[i]
            if p >= 0 {
                worldMatrices[i] = worldMatrices[Int(p)] * local
            } else {
                worldMatrices[i] = rootTransform * local
            }
        }
    }

    /// Copies live `VRMNode` local transforms into this skeleton and propagates world matrices.
    public mutating func syncFromNodes(_ nodes: [VRMNode], rootTransform: simd_float4x4 = matrix_identity_float4x4) {
        for i in 0..<count {
            let src = Int(sourceNodeIndex[i])
            guard src >= 0 && src < nodes.count else { continue }
            let node = nodes[src]
            translations[i] = node.translation
            rotations[i] = node.rotation
            scales[i] = node.scale
        }
        propagateWorldTransforms(rootTransform: rootTransform)
    }

    /// Publishes this skeleton's pose into `nodes` without recursive tree walks.
    public func applyToNodes(_ nodes: [VRMNode]) {
        for i in 0..<count {
            let src = Int(sourceNodeIndex[i])
            guard src >= 0 && src < nodes.count else { continue }
            let node = nodes[src]
            node.translation = translations[i]
            node.rotation = rotations[i]
            node.scale = scales[i]
            node.updateLocalMatrix()
            let newWorld = worldMatrices[i]
            if newWorld != node.worldMatrix {
                node.worldMatrix = newWorld
                node.worldGeneration &+= 1
            }
        }
    }
}
