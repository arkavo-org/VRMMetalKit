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

/// What separates a freshly built model from the live one, and whether the live one can
/// take it on without being replaced.
struct VRMModelDifference {
    /// Why the candidate cannot be patched in. `nil` when it can.
    var incompatibility: String?
    var materials = Set<Int>()
    var textures = Set<Int>()
    var primitives = Set<VRMModelEditor.PrimitiveAddress>()
    /// Nodes and primitives to show or hide.
    var nodeVisibility = Set<Int>()
    var primitiveVisibility = Set<VRMModelEditor.PrimitiveAddress>()
    var bindNodes = Set<Int>()
    var skins = Set<Int>()
    var springBone = false

    var isEmpty: Bool {
        incompatibility == nil && materials.isEmpty && textures.isEmpty && primitives.isEmpty
            && nodeVisibility.isEmpty && primitiveVisibility.isEmpty && bindNodes.isEmpty && skins.isEmpty && !springBone
    }

    /// Reads both models without locking; pass private copies.
    init(from live: VRMModel, to candidate: VRMModel) {
        incompatibility = Self.structuralDifference(live, candidate)
        guard incompatibility == nil else { return }

        let changedTextures = Self.changedIndices(count: candidate.textures.count) {
            !Self.sameContent(live.textures[$0], candidate.textures[$0])
        }
        textures = changedTextures
        // A staging copy appends material-only textures after the glTF texture list.
        let count = candidate.textures.count
        let pool = Self.texturePool(live)
        func match(_ texture: VRMTexture) -> Int? {
            pool.indices.first { !changedTextures.contains($0) && Self.sameContent(pool[$0], texture) }
        }
        var liveTextures = Self.indices(of: live.textures)
        var newTextures = Self.indices(of: candidate.textures)
        for texture in pool.dropFirst(count) {
            liveTextures[ObjectIdentifier(texture)] = match(texture)
        }
        for texture in Self.texturePool(candidate).dropFirst(count) {
            newTextures[ObjectIdentifier(texture)] = match(texture)
        }
        for index in live.materials.indices
        where ContentDescription.describe(live.materials[index], textures: liveTextures)
            != ContentDescription.describe(candidate.materials[index], textures: newTextures) {
            materials.insert(index)
        }
        for (meshIndex, mesh) in live.meshes.enumerated() {
            for (primitiveIndex, primitive) in mesh.primitives.enumerated() {
                let other = candidate.meshes[meshIndex].primitives[primitiveIndex]
                let address = VRMModelEditor.PrimitiveAddress(mesh: meshIndex, primitive: primitiveIndex)
                if !Self.sameVertices(primitive, other) { primitives.insert(address) }
                if primitive.isHidden != other.isHidden { primitiveVisibility.insert(address) }
            }
        }
        for (index, node) in live.nodes.enumerated() {
            let other = candidate.nodes[index]
            if node.isHidden != other.isHidden { nodeVisibility.insert(index) }
            if simd_distance(node.initialTranslation, other.initialTranslation) > 1e-6
                || simd_distance(node.initialScale, other.initialScale) > 1e-6
                || abs(simd_dot(node.initialRotation.vector, other.initialRotation.vector)) < 1 - 1e-6 {
                bindNodes.insert(index)
            }
        }
        for (index, skin) in live.skins.enumerated()
        where !zip(skin.inverseBindMatrices, candidate.skins[index].inverseBindMatrices)
            .allSatisfy({ simd_almost_equal_elements($0, $1, 1e-5) }) {
            skins.insert(index)
        }
        springBone = !Self.sameSpringBone(live.springBone, candidate.springBone)
    }

    /// Records the candidate's values in `editor`, sharing its GPU resources.
    func apply(_ candidate: VRMModel, to editor: VRMModelEditor) {
        let model = editor.model
        for index in textures {
            model.textures[index].mtlTexture = candidate.textures[index].mtlTexture
            model.textures[index].sampler = candidate.textures[index].sampler
            editor.touchedTextures.insert(index)
            editor.materialsDirty = true
        }
        let pool = Self.texturePool(model)
        var matches = Self.indices(of: candidate.textures)
        for index in materials {
            editor.mutateMaterial(at: index) { material in
                material.copyValues(from: candidate.materials[index]) { texture in
                    guard let texture else { return nil }
                    let id = ObjectIdentifier(texture)
                    if matches[id] == nil { matches[id] = pool.firstIndex { Self.sameContent($0, texture) } }
                    return matches[id].map { pool[$0] } ?? texture
                }
            }
        }
        for index in nodeVisibility { editor.setNodeHidden(candidate.nodes[index].isHidden, at: index) }
        for address in primitiveVisibility {
            editor.setPrimitiveHidden(
                candidate.meshes[address.mesh].primitives[address.primitive].isHidden,
                meshIndex: address.mesh, primitiveIndex: address.primitive)
        }
        for address in primitives {
            model.meshes[address.mesh].primitives[address.primitive]
                .adoptGeometry(from: candidate.meshes[address.mesh].primitives[address.primitive])
            editor.touchedPrimitives.insert(address)
            editor.geometryDirty = true
            editor.boundsDirty = true
        }
        for index in bindNodes.sorted() {
            let node = candidate.nodes[index]
            editor.updateNodeBindPose(
                at: index, translation: node.initialTranslation, rotation: node.initialRotation, scale: node.initialScale)
        }
        for index in skins {
            model.skins[index].inverseBindMatrices = candidate.skins[index].inverseBindMatrices
            editor.touchedSkins.insert(index)
            editor.skinContentDirty = true
        }
        if springBone {
            model.springBone = candidate.springBone
            model.springBoneBuffers = candidate.springBoneBuffers
            model.springBoneGlobalParams = candidate.springBoneGlobalParams
            editor.springBoneReplaced = true
            editor.physicsDirty = true
        }
    }

    private static func texturePool(_ model: VRMModel) -> [VRMTexture] {
        var pool = model.textures
        var seen = Set(pool.map(ObjectIdentifier.init))
        for material in model.materials {
            let toon = material.mtoon
            let references = [
                material.baseColorTexture, material.normalTexture, material.emissiveTexture,
                material.occlusionTexture, material.metallicRoughnessTexture, toon?.shadeMultiplyTexture,
                toon?.shadingShiftTexture?.texture, toon?.matcapTexture, toon?.rimMultiplyTexture,
                toon?.outlineWidthMultiplyTexture, toon?.uvAnimationMaskTexture,
            ]
            for case let texture? in references where seen.insert(ObjectIdentifier(texture)).inserted {
                pool.append(texture)
            }
        }
        return pool
    }

    private static func indices(of textures: [VRMTexture]) -> [ObjectIdentifier: Int] {
        Dictionary(textures.enumerated().map { (ObjectIdentifier($1), $0) }, uniquingKeysWith: { first, _ in first })
    }

    private static func changedIndices(count: Int, _ changed: @Sendable (Int) -> Bool) -> Set<Int> {
        guard count > 0 else { return [] }
        let lock = NSLock()
        nonisolated(unsafe) var result = Set<Int>()
        withoutActuallyEscaping(changed) { changed in
            DispatchQueue.concurrentPerform(iterations: count) { index in
                if changed(index) { lock.withLock { _ = result.insert(index) } }
            }
        }
        return result
    }

    // MARK: - Structure

    private static func structuralDifference(_ live: VRMModel, _ candidate: VRMModel) -> String? {
        func differs<T: Equatable>(_ read: (VRMModel) -> T) -> Bool { read(live) != read(candidate) }
        func differs(describing read: (VRMModel) -> Any) -> Bool {
            ContentDescription.describe(read(live), textures: [:]) != ContentDescription.describe(read(candidate), textures: [:])
        }
        if differs({ $0.specVersion }) { return "spec version" }
        if differs({ $0.nodes.map(links) }) { return "node hierarchy" }
        if differs({ $0.skins.map { $0.joints.map(\.index) } }) { return "skin joints" }
        if differs({ $0.materials.map(\.name) }) { return "material list" }
        // A live model may hold extra textures that edits assigned to its materials.
        if live.textures.count < candidate.textures.count { return "texture count" }
        if differs({ $0.meshes.map(layout) }) { return "mesh layout" }
        if differs({ ($0.humanoid?.humanBones ?? [:]).mapValues(\.node) }) { return "humanoid" }
        if differs(describing: { $0.expressions as Any }) { return "expressions" }
        if differs(describing: { $0.lookAt as Any }) { return "look-at" }
        if differs(describing: { $0.firstPerson as Any }) { return "first-person annotations" }
        if differs(describing: { $0.nodeConstraints }) { return "node constraints" }
        return indexDifference(live, candidate)
    }

    private static func links(_ node: VRMNode) -> String {
        let indices: [Int] = [node.parent?.index ?? -1, node.mesh ?? -1, node.skin ?? -1]
        return "\(node.name ?? "") \(indices)"
    }

    private static func layout(_ mesh: VRMMesh) -> [String] {
        [mesh.name ?? ""] + mesh.primitives.map { layout($0) }
    }

    private static func layout(_ primitive: VRMPrimitive) -> String {
        let counts = [
            primitive.materialIndex ?? -1, primitive.vertexCount, primitive.indexCount,
            Int(primitive.indexType.rawValue), Int(primitive.primitiveType.rawValue), primitive.morphTargetCount,
        ]
        return "\(counts) \(primitive.hasJoints) \(primitive.hasWeights)"
    }

    private static func indexDifference(_ live: VRMModel, _ candidate: VRMModel) -> String? {
        for (mesh, other) in zip(live.meshes, candidate.meshes) {
            for (a, b) in zip(mesh.primitives, other.primitives) {
                guard let left = a.indexBuffer, let right = b.indexBuffer else {
                    if a.indexBuffer == nil && b.indexBuffer == nil { continue }
                    return "triangle indices"
                }
                if left === right && a.indexBufferOffset == b.indexBufferOffset { continue }
                let stride = a.indexType == .uint16 ? 2 : 4
                guard left.storageMode != .private, right.storageMode != .private, a.indexCount >= 0,
                      (0...left.length).contains(a.indexBufferOffset), (0...right.length).contains(b.indexBufferOffset),
                      a.indexCount <= (left.length - a.indexBufferOffset) / stride,
                      a.indexCount <= (right.length - b.indexBufferOffset) / stride,
                      memcmp(left.contents() + a.indexBufferOffset, right.contents() + b.indexBufferOffset, a.indexCount * stride) == 0
                else { return "triangle indices" }
            }
        }
        return nil
    }

    // MARK: - Content

    private static func sameBytes(_ a: MTLBuffer?, _ b: MTLBuffer?) -> Bool {
        if a === b { return true }
        guard let a, let b, a.storageMode != .private, b.storageMode != .private, a.length == b.length else { return false }
        return memcmp(a.contents(), b.contents(), a.length) == 0
    }

    private static func sameVertices(_ a: VRMPrimitive, _ b: VRMPrimitive) -> Bool {
        guard sameBytes(a.morphPositionsSoA, b.morphPositionsSoA), sameBytes(a.morphBlockMapBuffer, b.morphBlockMapBuffer)
        else { return false }
        if a.vertexBuffer === b.vertexBuffer && a.attributeBuffer === b.attributeBuffer { return true }
        guard let pa = a.vertexBuffer, let pb = b.vertexBuffer, let va = a.attributeBuffer, let vb = b.attributeBuffer
        else { return false }
        // Compared by value: SIMD3 padding bytes are unspecified.
        let count = a.vertexCount
        guard count >= 0, [pa, pb].allSatisfy({
            $0.storageMode != .private && count <= $0.length / MemoryLayout<VRMPositionVertex>.stride
        }), [va, vb].allSatisfy({
            $0.storageMode != .private && count <= $0.length / MemoryLayout<VRMAttributeVertex>.stride
        }) else { return false }
        let positionsA = pa.contents().bindMemory(to: VRMPositionVertex.self, capacity: count)
        let positionsB = pb.contents().bindMemory(to: VRMPositionVertex.self, capacity: count)
        let attributesA = va.contents().bindMemory(to: VRMAttributeVertex.self, capacity: count)
        let attributesB = vb.contents().bindMemory(to: VRMAttributeVertex.self, capacity: count)
        for index in 0..<count {
            let x = attributesA[index], y = attributesB[index]
            guard positionsA[index].position == positionsB[index].position, x.weights == y.weights, x.color == y.color,
                  x.texCoord == y.texCoord, x.jointIndices == y.jointIndices, x.packedNormal == y.packedNormal
            else { return false }
        }
        return true
    }

    private static func sameContent(_ a: VRMTexture, _ b: VRMTexture) -> Bool {
        guard a.sampler === b.sampler else { return false }
        guard let x = a.mtlTexture, let y = b.mtlTexture else { return a.mtlTexture == nil && b.mtlTexture == nil }
        if x === y { return true }
        guard x.pixelFormat == y.pixelFormat, x.width == y.width, x.height == y.height,
              x.mipmapLevelCount == y.mipmapLevelCount,
              x.storageMode != .private, y.storageMode != .private, let layout = blockLayout(x.pixelFormat) else { return false }
        let rowBytes = (x.width + layout.side - 1) / layout.side * layout.bytes
        let bandRows = 64 * layout.side
        var left = [UInt8](repeating: 0, count: rowBytes * 64), right = left
        for row in stride(from: 0, to: x.height, by: bandRows) {
            let region = MTLRegionMake2D(0, row, x.width, min(bandRows, x.height - row))
            x.getBytes(&left, bytesPerRow: rowBytes, from: region, mipmapLevel: 0)
            y.getBytes(&right, bytesPerRow: rowBytes, from: region, mipmapLevel: 0)
            if memcmp(left, right, rowBytes * ((region.size.height + layout.side - 1) / layout.side)) != 0 { return false }
        }
        return true
    }

    private static func blockLayout(_ format: MTLPixelFormat) -> (side: Int, bytes: Int)? {
        switch format {
        case .rgba8Unorm, .rgba8Unorm_srgb, .bgra8Unorm, .bgra8Unorm_srgb: (1, 4)
        case .bc7_rgbaUnorm, .bc7_rgbaUnorm_srgb, .astc_4x4_ldr, .astc_4x4_srgb: (4, 16)
        case .rgba16Float: (1, 8)
        default: nil
        }
    }

    private static func sameSpringBone(_ a: VRMSpringBone?, _ b: VRMSpringBone?) -> Bool {
        guard let a, let b else { return a == nil && b == nil }
        let empty: [ObjectIdentifier: Int] = [:]
        guard ContentDescription.describe(a.springs, textures: empty) == ContentDescription.describe(b.springs, textures: empty),
              ContentDescription.describe(a.colliderGroups, textures: empty)
                == ContentDescription.describe(b.colliderGroups, textures: empty) else { return false }
        return sameColliders(a.colliders, b.colliders) && sameColliders(a.syntheticColliders, b.syntheticColliders)
    }

    /// Synthetic colliders are fitted to world transforms, which differ in the last bits
    /// between loads of one file.
    private static func sameColliders(_ a: [VRMCollider], _ b: [VRMCollider]) -> Bool {
        func values(_ shape: VRMColliderShape) -> (Int, [Float]) {
            switch shape {
            case .sphere(let o, let r): (0, [o.x, o.y, o.z, r])
            case .capsule(let o, let r, let t): (1, [o.x, o.y, o.z, r, t.x, t.y, t.z])
            case .plane(let o, let n): (2, [o.x, o.y, o.z, n.x, n.y, n.z])
            case .insideSphere(let o, let r): (3, [o.x, o.y, o.z, r])
            case .insideCapsule(let o, let r, let t): (4, [o.x, o.y, o.z, r, t.x, t.y, t.z])
            }
        }
        return a.count == b.count && zip(a, b).allSatisfy { x, y in
            let (kindX, valuesX) = values(x.shape), (kindY, valuesY) = values(y.shape)
            return x.node == y.node && kindX == kindY && zip(valuesX, valuesY).allSatisfy { abs($0 - $1) < 1e-5 }
        }
    }
}

/// A canonical text form of a value's stored properties, for comparing model data whose
/// types are not `Equatable`. Textures are written as their index in the owning model.
enum ContentDescription {
    static func describe(_ value: Any, textures: [ObjectIdentifier: Int]) -> String {
        var output = ""
        write(value, textures: textures, to: &output)
        return output
    }

    private static func write(_ value: Any, textures: [ObjectIdentifier: Int], to output: inout String) {
        switch value {
        case let texture as VRMTexture:
            output += "texture(\(textures[ObjectIdentifier(texture)].map(String.init) ?? "?"))"
            return
        case let buffer as any MTLResource:
            output += "resource(\(buffer.label ?? ""))"
            return
        case let vector as any SIMD:
            // Mirror cannot see into a SIMD value's builtin storage.
            output += String(describing: vector)
            return
        case let text as String:
            output += "\"\(text)\""
            return
        default: break
        }
        let mirror = Mirror(reflecting: value)
        switch mirror.displayStyle {
        case .dictionary, .set:
            let entries = mirror.children.map { describe($0.value, textures: textures) }.sorted()
            output += "{" + entries.joined(separator: ",") + "}"
        default:
            if mirror.children.isEmpty {
                output += String(describing: value)
                return
            }
            output += "("
            var current: Mirror? = mirror
            while let level = current {
                for child in level.children {
                    output += (child.label ?? "") + ":"
                    write(child.value, textures: textures, to: &output)
                    output += ","
                }
                current = level.superclassMirror
            }
            output += ")"
        }
    }
}
