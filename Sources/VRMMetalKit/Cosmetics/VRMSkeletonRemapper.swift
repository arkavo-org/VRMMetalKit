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

/// Skeleton retargeting and bind-pose adaptation engine for skinned 3D garments.
public enum VRMSkeletonRemapper {
    /// Resolves a cosmetic joint node name to a ``VRMHumanoidBone``, extending
    /// `VRMAnimationLoader.heuristicBone` with fingers and eyes while strictly
    /// excluding `J_Sec_*` secondary physics bones and rig helper nodes.
    public static func heuristicBone(forNodeName name: String) -> VRMHumanoidBone? {
        let stripped = stripNamespace(name)
        let lower = stripped.lowercased()
        guard !lower.isEmpty else { return nil }

        let tokens = lower.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        let wordTokens = splitWordTokens(stripped)
        let compact = tokens.joined()

        // Strictly exclude VRoid secondary physics bones (e.g. J_Sec_L_Arm_01) and rig helpers.
        if lower.hasPrefix("j_sec") || lower.contains("_sec_")
            || (tokens.count >= 2 && tokens[0] == "j" && tokens[1] == "sec")
            || (wordTokens.count >= 2 && wordTokens[0] == "j" && wordTokens[1] == "sec") {
            return nil
        }
        let excludedHelpers: Set<String> = ["end", "nub", "twist", "roll", "ik", "fk"]
        if tokens.contains(where: { excludedHelpers.contains($0) })
            || wordTokens.contains(where: { excludedHelpers.contains($0) }) {
            return nil
        }
        if compact.hasSuffix("headtop") || compact.hasSuffix("nub") {
            return nil
        }
        if tokens.contains(where: { $0.count >= 3 && $0.allSatisfy(\.isNumber) }) {
            return nil
        }

        // Exact VRM 1.0 rawValue match first.
        if let exact = VRMHumanoidBone.allCases.first(where: { $0.rawValue.lowercased() == compact }) {
            return exact
        }

        let isLeft = hasLeftSide(lower: lower, tokens: tokens)
        let isRight = hasRightSide(lower: lower, tokens: tokens)

        // Extended eye and finger resolution (excluded by VRMA fallback, supported for gloves/goggles).
        if isLeft != isRight {
            if compact.contains("eye") && !compact.contains("brow") && !compact.contains("lash") && !compact.contains("lid") {
                return isLeft ? .leftEye : .rightEye
            }
            if let finger = resolveFingerBone(wordTokens: wordTokens, isLeft: isLeft) {
                return finger
            }
        }

        // Delegate primary torso/limb resolution to VRMAnimationLoader.heuristicBone.
        return VRMAnimationLoader.heuristicBone(forNodeName: name)
    }

    internal static func isSecondaryBoneName(_ name: String) -> Bool {
        let stripped = stripNamespace(name)
        let lower = stripped.lowercased()
        let tokens = lower.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        let wordTokens = splitWordTokens(stripped)
        return lower.hasPrefix("j_sec") || lower.contains("_sec_")
            || (tokens.count >= 2 && tokens[0] == "j" && tokens[1] == "sec")
            || (wordTokens.count >= 2 && wordTokens[0] == "j" && wordTokens[1] == "sec")
    }

    internal static func isSecondaryHairOrApparelName(_ name: String) -> Bool {
        let wordTokens = splitWordTokens(stripNamespace(name))
        return wordTokens.contains(where: { nonFingerContextTokens.contains($0) })
    }

    internal static func isFingerBone(_ bone: VRMHumanoidBone) -> Bool {
        switch bone {
        case .leftThumbMetacarpal, .leftThumbProximal, .leftThumbDistal,
             .leftIndexProximal, .leftIndexIntermediate, .leftIndexDistal,
             .leftMiddleProximal, .leftMiddleIntermediate, .leftMiddleDistal,
             .leftRingProximal, .leftRingIntermediate, .leftRingDistal,
             .leftLittleProximal, .leftLittleIntermediate, .leftLittleDistal,
             .rightThumbMetacarpal, .rightThumbProximal, .rightThumbDistal,
             .rightIndexProximal, .rightIndexIntermediate, .rightIndexDistal,
             .rightMiddleProximal, .rightMiddleIntermediate, .rightMiddleDistal,
             .rightRingProximal, .rightRingIntermediate, .rightRingDistal,
             .rightLittleProximal, .rightLittleIntermediate, .rightLittleDistal:
            return true
        default:
            return false
        }
    }

    internal static func isSameSideArmOrFingerAncestor(_ ancestor: VRMHumanoidBone, forFinger finger: VRMHumanoidBone) -> Bool {
        let isLeftFinger: Bool
        switch finger {
        case .leftThumbMetacarpal, .leftThumbProximal, .leftThumbDistal,
             .leftIndexProximal, .leftIndexIntermediate, .leftIndexDistal,
             .leftMiddleProximal, .leftMiddleIntermediate, .leftMiddleDistal,
             .leftRingProximal, .leftRingIntermediate, .leftRingDistal,
             .leftLittleProximal, .leftLittleIntermediate, .leftLittleDistal:
            isLeftFinger = true
        default:
            isLeftFinger = false
        }
        if isLeftFinger {
            switch ancestor {
            case .leftShoulder, .leftUpperArm, .leftLowerArm, .leftHand,
                 .leftThumbMetacarpal, .leftThumbProximal, .leftThumbDistal,
                 .leftIndexProximal, .leftIndexIntermediate, .leftIndexDistal,
                 .leftMiddleProximal, .leftMiddleIntermediate, .leftMiddleDistal,
                 .leftRingProximal, .leftRingIntermediate, .leftRingDistal,
                 .leftLittleProximal, .leftLittleIntermediate, .leftLittleDistal:
                return true
            default:
                return false
            }
        } else {
            switch ancestor {
            case .rightShoulder, .rightUpperArm, .rightLowerArm, .rightHand,
                 .rightThumbMetacarpal, .rightThumbProximal, .rightThumbDistal,
                 .rightIndexProximal, .rightIndexIntermediate, .rightIndexDistal,
                 .rightMiddleProximal, .rightMiddleIntermediate, .rightMiddleDistal,
                 .rightRingProximal, .rightRingIntermediate, .rightRingDistal,
                 .rightLittleProximal, .rightLittleIntermediate, .rightLittleDistal:
                return true
            default:
                return false
            }
        }
    }

    private static func stripNamespace(_ name: String) -> String {
        var result = name
        if let pipe = result.lastIndex(of: "|") {
            result = String(result[result.index(after: pipe)...])
        }
        if let colon = result.lastIndex(of: ":") {
            result = String(result[result.index(after: colon)...])
        }
        return result
    }

    /// Splits a namespace-stripped node name into lowercase word and number tokens along
    /// delimiter, camelCase, and letter/digit boundaries.
    private static func splitWordTokens(_ stripped: String) -> [String] {
        let chars = Array(stripped)
        var result: [String] = []
        var current: [Character] = []

        func flush() {
            if !current.isEmpty {
                result.append(String(current).lowercased())
                current.removeAll(keepingCapacity: true)
            }
        }

        for i in chars.indices {
            let ch = chars[i]
            guard ch.isLetter || ch.isNumber else {
                flush()
                continue
            }
            if let prev = current.last {
                let splitLetterDigit = prev.isLetter != ch.isLetter
                let splitCamel = prev.isLowercase && ch.isUppercase
                let splitAcronymEnd = prev.isUppercase && ch.isUppercase
                    && (i + 1 < chars.count) && chars[i + 1].isLowercase
                if splitLetterDigit || splitCamel || splitAcronymEnd {
                    flush()
                }
            }
            current.append(ch)
        }
        flush()
        return result
    }

    private static func hasLeftSide(lower: String, tokens: [String]) -> Bool {
        lower.contains("left")
            || lower.contains("_l_")
            || lower.hasSuffix(".l") || lower.contains(".l.") || lower.contains(".l_")
            || lower.hasSuffix("_l") || lower.hasSuffix("-l") || lower.contains("-l-")
            || lower.hasPrefix("l_") || lower.hasPrefix("l.") || lower.hasPrefix("l-")
            || tokens.contains("l")
    }

    private static func hasRightSide(lower: String, tokens: [String]) -> Bool {
        lower.contains("right")
            || lower.contains("_r_")
            || lower.hasSuffix(".r") || lower.contains(".r.") || lower.contains(".r_")
            || lower.hasSuffix("_r") || lower.hasSuffix("-r") || lower.contains("-r-")
            || lower.hasPrefix("r_") || lower.hasPrefix("r.") || lower.hasPrefix("r-")
            || tokens.contains("r")
    }

    private enum FingerKind {
        case thumb, index, middle, ring, little
    }

    private enum NamedPhalanx {
        case metacarpal
        case proximal
        case intermediate
        case distal
    }

    private static let nonFingerContextTokens: Set<String> = [
        "hair", "fringe", "bang", "bangs", "ponytail", "twintail", "braid", "ahoge",
        "skirt", "coat", "cape", "dress", "ribbon", "cloth", "collar", "sleeve",
        "scarf", "tie", "bow", "tassel", "strap", "lace", "chain", "spring",
        "ear", "earring", "tail", "wing", "string", "drawstring", "ringlet",
    ]

    private static func matchFingerKind(_ token: String) -> FingerKind? {
        switch token {
        case "thumb": return .thumb
        case "index": return .index
        case "middle": return .middle
        case "ring": return .ring
        case "little", "pinky": return .little
        default: return nil
        }
    }

    private static func matchNamedPhalanx(_ token: String) -> NamedPhalanx? {
        switch token {
        case "metacarpal": return .metacarpal
        case "proximal": return .proximal
        case "intermediate", "mid": return .intermediate
        case "distal": return .distal
        default: return nil
        }
    }

    private static func resolveFingerBone(
        wordTokens: [String],
        isLeft: Bool
    ) -> VRMHumanoidBone? {
        guard !wordTokens.isEmpty else { return nil }
        if wordTokens.contains(where: { nonFingerContextTokens.contains($0) }) {
            return nil
        }

        var matchedFinger: (kind: FingerKind, tokenIndex: Int)?
        var namedPhalanx: NamedPhalanx?

        let gluedPrefixes = ["left", "right", "hand", "finger"]
        let gluedPhalanxSuffixes: [(String, NamedPhalanx)] = [
            ("metacarpal", .metacarpal),
            ("intermediate", .intermediate),
            ("proximal", .proximal),
            ("distal", .distal),
            ("mid", .intermediate),
        ]

        for (idx, rawToken) in wordTokens.enumerated() {
            if let phalanx = matchNamedPhalanx(rawToken) {
                namedPhalanx = phalanx
                continue
            }
            if let directKind = matchFingerKind(rawToken) {
                matchedFinger = (directKind, idx)
                continue
            }

            // Handle all-lowercase compound finger names (e.g. "lefthandring", "ringfinger", "ringdistal")
            // without matching arbitrary substrings like "fringe", "spring", or "earring".
            var core = rawToken
            var strippedAny = true
            while strippedAny {
                strippedAny = false
                for prefix in gluedPrefixes where core.hasPrefix(prefix) && core.count > prefix.count {
                    core.removeFirst(prefix.count)
                    strippedAny = true
                }
            }
            var suffixPhalanx: NamedPhalanx?
            if matchFingerKind(core) == nil {
                for (suffix, phalanx) in gluedPhalanxSuffixes where core.hasSuffix(suffix) && core.count > suffix.count {
                    core.removeLast(suffix.count)
                    suffixPhalanx = phalanx
                    break
                }
            }
            if core.hasSuffix("finger") && core.count > "finger".count {
                core.removeLast("finger".count)
            }
            if let kind = matchFingerKind(core) {
                matchedFinger = (kind, idx)
                if let suffixPhalanx {
                    namedPhalanx = suffixPhalanx
                }
            }
        }

        guard let (fingerKind, fingerIndex) = matchedFinger else {
            return nil
        }

        var numericPhalanx: Int?
        if namedPhalanx == nil {
            for tok in wordTokens[(fingerIndex + 1)...] where tok.allSatisfy(\.isNumber) {
                guard tok.count <= 2, let value = Int(tok), (1...3).contains(value) else {
                    return nil
                }
                numericPhalanx = value
                break
            }
        }

        guard namedPhalanx != nil || numericPhalanx != nil else {
            return nil
        }

        switch fingerKind {
        case .thumb:
            if let namedPhalanx {
                switch namedPhalanx {
                case .metacarpal:
                    return isLeft ? .leftThumbMetacarpal : .rightThumbMetacarpal
                case .proximal, .intermediate:
                    return isLeft ? .leftThumbProximal : .rightThumbProximal
                case .distal:
                    return isLeft ? .leftThumbDistal : .rightThumbDistal
                }
            }
            switch numericPhalanx {
            case 1: return isLeft ? .leftThumbMetacarpal : .rightThumbMetacarpal
            case 2: return isLeft ? .leftThumbProximal : .rightThumbProximal
            default: return isLeft ? .leftThumbDistal : .rightThumbDistal
            }

        case .index:
            switch resolvedThreeBonePhalanx(named: namedPhalanx, numeric: numericPhalanx) {
            case 1: return isLeft ? .leftIndexProximal : .rightIndexProximal
            case 2: return isLeft ? .leftIndexIntermediate : .rightIndexIntermediate
            default: return isLeft ? .leftIndexDistal : .rightIndexDistal
            }

        case .middle:
            switch resolvedThreeBonePhalanx(named: namedPhalanx, numeric: numericPhalanx) {
            case 1: return isLeft ? .leftMiddleProximal : .rightMiddleProximal
            case 2: return isLeft ? .leftMiddleIntermediate : .rightMiddleIntermediate
            default: return isLeft ? .leftMiddleDistal : .rightMiddleDistal
            }

        case .ring:
            switch resolvedThreeBonePhalanx(named: namedPhalanx, numeric: numericPhalanx) {
            case 1: return isLeft ? .leftRingProximal : .rightRingProximal
            case 2: return isLeft ? .leftRingIntermediate : .rightRingIntermediate
            default: return isLeft ? .leftRingDistal : .rightRingDistal
            }

        case .little:
            switch resolvedThreeBonePhalanx(named: namedPhalanx, numeric: numericPhalanx) {
            case 1: return isLeft ? .leftLittleProximal : .rightLittleProximal
            case 2: return isLeft ? .leftLittleIntermediate : .rightLittleIntermediate
            default: return isLeft ? .leftLittleDistal : .rightLittleDistal
            }
        }
    }

    private static func resolvedThreeBonePhalanx(named: NamedPhalanx?, numeric: Int?) -> Int {
        if let named {
            switch named {
            case .metacarpal, .proximal: return 1
            case .intermediate: return 2
            case .distal: return 3
            }
        }
        return numeric ?? 1
    }

    /// Computes a node's immutable bind-pose world matrix from `initialTranslation`,
    /// `initialRotation`, and `initialScale` along its ancestor chain.
    internal static func bindWorldMatrix(of node: VRMNode) -> float4x4 {
        var chain: [VRMNode] = []
        var cursor: VRMNode? = node
        var visited = Set<ObjectIdentifier>()
        while let current = cursor, visited.insert(ObjectIdentifier(current)).inserted {
            chain.append(current)
            cursor = current.parent
        }
        var world = matrix_identity_float4x4
        for item in chain.reversed() {
            world = simd_mul(world, trsMatrix(
                translation: item.initialTranslation,
                rotation: item.initialRotation,
                scale: item.initialScale
            ))
        }
        return world
    }

    internal static func trsMatrix(
        translation: SIMD3<Float>,
        rotation: simd_quatf,
        scale: SIMD3<Float>
    ) -> float4x4 {
        let q = simd_normalize(rotation)
        let rotMat = float4x4(q)
        let col0 = rotMat.columns.0 * scale.x
        let col1 = rotMat.columns.1 * scale.y
        let col2 = rotMat.columns.2 * scale.z
        let col3 = SIMD4<Float>(translation.x, translation.y, translation.z, 1.0)
        return float4x4(col0, col1, col2, col3)
    }

    internal static func decomposeTRS(_ m: float4x4) -> (translation: SIMD3<Float>, rotation: simd_quatf, scale: SIMD3<Float>) {
        let t = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
        var c0 = SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z)
        var c1 = SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        var c2 = SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        var sx = length(c0)
        var sy = length(c1)
        var sz = length(c2)
        if sx > 1e-6 { c0 /= sx } else { sx = 1; c0 = SIMD3<Float>(1, 0, 0) }
        if sy > 1e-6 { c1 /= sy } else { sy = 1; c1 = SIMD3<Float>(0, 1, 0) }
        if sz > 1e-6 { c2 /= sz } else { sz = 1; c2 = SIMD3<Float>(0, 0, 1) }
        var rot3 = float3x3(columns: (c0, c1, c2))
        if simd_determinant(rot3) < 0 {
            sx = -sx
            rot3.columns.0 = -rot3.columns.0
        }
        return (t, simd_normalize(simd_quatf(rot3)), SIMD3<Float>(sx, sy, sz))
    }

    internal static func orthonormalRotationMatrix(of m: float4x4) -> float4x4 {
        let (_, rot, _) = decomposeTRS(m)
        return float4x4(rot)
    }
}

// MARK: - VRMModel Skinned Garment Attachment

extension VRMModel {
    /// Attaches a skinned 3D garment (`.vrm` or skinned `.glb`) onto this avatar's
    /// skeleton via bind-pose adaptation and side-scene skinning.
    ///
    /// - Maps garment joints via `asset.humanoid` → extended `VRMSkeletonRemapper.heuristicBone`
    ///   (excluding `J_Sec_*` secondary physics bones) → host bone name match.
    /// - Reparents unmapped secondary cloth/hair roots offline under their nearest mapped host bone.
    /// - Computes adapted inverse bind matrices from `inverse(IBM)` bind frames with zero double
    ///   VRM 0.x `Ry180` conjugation, baking any uniform proportion-fit scale into copy-on-write
    ///   cloned vertex/morph buffers so LBS and DQS agree identically.
    @discardableResult
    public func attachSkinned(
        _ asset: VRMCosmeticAsset,
        options: VRMAttachmentOptions = VRMAttachmentOptions()
    ) throws -> VRMAttachmentHandle {
        try attachSkinnedInternal(asset, options: options, beforeLimitCheckLocked: nil, onCommitLocked: nil)
    }

    internal func attachSkinnedInternal(
        _ asset: VRMCosmeticAsset,
        options: VRMAttachmentOptions,
        beforeLimitCheckLocked: ((VRMAttachmentHandle) -> Void)?,
        onCommitLocked: ((VRMAttachmentInstance) -> Void)?
    ) throws -> VRMAttachmentHandle {
        // Snapshot immutable host skeleton metadata under a brief lock.
        struct HostBoneSnapshot {
            let boneToNode: [VRMHumanoidBone: VRMNode]
            let normalizedNameToNode: [String: VRMNode]
            let hostBindWorldByNode: [ObjectIdentifier: float4x4]
            let anchorRootNode: VRMNode?
            let hostHeadRadiusM: Float?
            let device: MTLDevice?
        }

        let hostSnapshot: HostBoneSnapshot = withLock {
            var boneToNode: [VRMHumanoidBone: VRMNode] = [:]
            var normalizedNameToNode: [String: VRMNode] = [:]
            var bindWorlds: [ObjectIdentifier: float4x4] = [:]

            var hostSpringNodeIDs = Set<ObjectIdentifier>()
            if let hostSB = springBone {
                var stack: [VRMNode] = []
                for spring in hostSB.springs {
                    for j in spring.joints where j.node >= 0 && j.node < nodes.count {
                        stack.append(nodes[j.node])
                    }
                }
                while let current = stack.popLast() {
                    if hostSpringNodeIDs.insert(ObjectIdentifier(current)).inserted {
                        stack.append(contentsOf: current.children)
                    }
                }
            }

            if let humanoid {
                for (bone, entry) in humanoid.humanBones where entry.node >= 0 && entry.node < nodes.count {
                    let node = nodes[entry.node]
                    boneToNode[bone] = node
                    bindWorlds[ObjectIdentifier(node)] = VRMSkeletonRemapper.bindWorldMatrix(of: node)
                }
            }
            for node in nodes {
                // Exclude host SpringBone secondary joints from normalized name fallback so
                // cosmetics never hijack the host's own hair/skirt physics chains.
                if hostSpringNodeIDs.contains(ObjectIdentifier(node)) { continue }
                if let name = node.name, !VRMSkeletonRemapper.isSecondaryBoneName(name) {
                    let key = name.lowercased()
                        .replacingOccurrences(of: "_", with: "")
                        .replacingOccurrences(of: ".", with: "")
                    if !key.isEmpty && normalizedNameToNode[key] == nil {
                        normalizedNameToNode[key] = node
                    }
                }
            }
            let hipsNode = boneToNode[.hips] ?? nodes.first(where: { $0.parent == nil })
            if let hipsNode, bindWorlds[ObjectIdentifier(hipsNode)] == nil {
                bindWorlds[ObjectIdentifier(hipsNode)] = VRMSkeletonRemapper.bindWorldMatrix(of: hipsNode)
            }
            let hostHeadRadiusM = estimateHostHeadRadiusLocked(boneToNode: boneToNode, bindWorlds: bindWorlds)
            return HostBoneSnapshot(
                boneToNode: boneToNode,
                normalizedNameToNode: normalizedNameToNode,
                hostBindWorldByNode: bindWorlds,
                anchorRootNode: hipsNode,
                hostHeadRadiusM: hostHeadRadiusM,
                device: device
            )
        }

        // Off-lock clone so blueprint stays 100% immutable.
        let cloned = asset.cloneScene(mtoonFallbackOverride: options.mtoonFallback)
        let isAssetVRM0 = (asset.specVersion == .v0_0)
        let ry180 = float4x4(
            SIMD4<Float>(-1, 0,  0, 0),
            SIMD4<Float>( 0, 1,  0, 0),
            SIMD4<Float>( 0, 0, -1, 0),
            SIMD4<Float>( 0, 0,  0, 1)
        )

        // Precompute bind-pose world matrices of cloned asset nodes (already in VRM 1.0 space).
        var assetNodeBindWorld: [ObjectIdentifier: float4x4] = [:]
        assetNodeBindWorld.reserveCapacity(cloned.nodes.count)
        for node in cloned.nodes {
            assetNodeBindWorld[ObjectIdentifier(node)] = VRMSkeletonRemapper.bindWorldMatrix(of: node)
        }

        // Build authoritative asset node-index → VRMHumanoidBone map from asset.humanoid.
        var assetIndexToBone: [Int: VRMHumanoidBone] = [:]
        if let assetHumanoid = asset.humanoid {
            for (bone, entry) in assetHumanoid.humanBones {
                assetIndexToBone[entry.node] = bone
            }
        }

        // Guard explicitly declared SpringBone secondary joints (and their non-humanoid
        // subtrees) before heuristic or host-name inference so ambiguous bone names stay
        // bound to their authored parent and SpringBone chains.
        var explicitSecondaryNodeIDs = Set<ObjectIdentifier>()
        if let sb = cloned.springBone {
            var visited = Set<ObjectIdentifier>()
            var stack: [VRMNode] = []
            for spring in sb.springs {
                for joint in spring.joints where joint.node >= 0 && joint.node < cloned.nodes.count {
                    stack.append(cloned.nodes[joint.node])
                }
            }
            while let current = stack.popLast() {
                let id = ObjectIdentifier(current)
                guard visited.insert(id).inserted else { continue }
                if assetIndexToBone[current.index] == nil {
                    explicitSecondaryNodeIDs.insert(id)
                }
                for child in current.children where assetIndexToBone[child.index] == nil {
                    stack.append(child)
                }
            }
        }

        // Resolve each cloned asset node to a target host node (when mapped).
        var mappedHostNodeByAssetNode: [ObjectIdentifier: VRMNode] = [:]
        var mappedBoneByAssetNode: [ObjectIdentifier: VRMHumanoidBone] = [:]
        var hostBindWorldCache = hostSnapshot.hostBindWorldByNode

        func hostBindWorld(for node: VRMNode) -> float4x4 {
            let id = ObjectIdentifier(node)
            if let cached = hostBindWorldCache[id] { return cached }
            let computed = VRMSkeletonRemapper.bindWorldMatrix(of: node)
            hostBindWorldCache[id] = computed
            return computed
        }

        // Order cloned nodes topologically (parents before children) so structural
        // ancestry checks can inspect already-resolved parent mappings.
        var orderedNodes: [VRMNode] = []
        orderedNodes.reserveCapacity(cloned.nodes.count)
        var visitedOrder = Set<ObjectIdentifier>()
        func visitTopo(_ node: VRMNode) {
            let id = ObjectIdentifier(node)
            guard visitedOrder.insert(id).inserted else { return }
            if let parent = node.parent {
                visitTopo(parent)
            }
            orderedNodes.append(node)
        }
        for node in cloned.nodes {
            visitTopo(node)
        }

        func nearestMappedBoneAncestor(of node: VRMNode) -> VRMHumanoidBone? {
            var cursor = node.parent
            while let current = cursor {
                if let bone = mappedBoneByAssetNode[ObjectIdentifier(current)] {
                    return bone
                }
                cursor = current.parent
            }
            return nil
        }

        for node in orderedNodes {
            let nodeID = ObjectIdentifier(node)
            // 1. Authoritative asset.humanoid mapping.
            if let bone = assetIndexToBone[node.index],
               let hostNode = hostSnapshot.boneToNode[bone] {
                mappedHostNodeByAssetNode[nodeID] = hostNode
                mappedBoneByAssetNode[nodeID] = bone
                continue
            }
            // Never infer humanoid or host-name bindings for explicitly declared secondary nodes.
            if explicitSecondaryNodeIDs.contains(nodeID) {
                continue
            }
            guard let name = node.name, !name.isEmpty else { continue }
            // Never map J_Sec_* secondary physics bones to host skeleton bones.
            if VRMSkeletonRemapper.isSecondaryBoneName(name) {
                continue
            }
            // 2. Extended heuristicBone (torso, limbs, fingers, eyes; J_Sec_* excluded).
            if let bone = VRMSkeletonRemapper.heuristicBone(forNodeName: name),
               let hostNode = hostSnapshot.boneToNode[bone] {
                // Structural guard: only accept heuristic finger mappings when the node either
                // has no mapped ancestor or descends from the same-side arm/hand/finger chain.
                if VRMSkeletonRemapper.isFingerBone(bone),
                   let ancestorBone = nearestMappedBoneAncestor(of: node),
                   !VRMSkeletonRemapper.isSameSideArmOrFingerAncestor(ancestorBone, forFinger: bone) {
                    continue
                }
                mappedHostNodeByAssetNode[nodeID] = hostNode
                mappedBoneByAssetNode[nodeID] = bone
                continue
            }
            // 3. Direct normalized host bone name match (skip secondary hair/apparel names).
            if VRMSkeletonRemapper.isSecondaryHairOrApparelName(name) {
                continue
            }
            let norm = name.lowercased()
                .replacingOccurrences(of: "_", with: "")
                .replacingOccurrences(of: ".", with: "")
            if !norm.isEmpty, let hostNode = hostSnapshot.normalizedNameToNode[norm] {
                mappedHostNodeByAssetNode[nodeID] = hostNode
            }
        }

        // Derive each asset joint's VRM 1.0 bind frame from inverse(IBM) when invertible.
        var assetBindFrameByNode: [ObjectIdentifier: float4x4] = [:]
        for skin in cloned.skins {
            let count = min(skin.joints.count, skin.inverseBindMatrices.count)
            for i in 0..<count {
                let joint = skin.joints[i]
                let jointID = ObjectIdentifier(joint)
                guard assetBindFrameByNode[jointID] == nil else { continue }
                let ibm = skin.inverseBindMatrices[i]
                if abs(simd_determinant(ibm)) > 1e-8 {
                    let invIBM = simd_inverse(ibm)
                    // For VRM 0.0 assets, VRMResourceLoader left-multiplied IBM by Ry180:
                    //   IBM_vrm1 = Ry180 * IBM_raw => inv(IBM_vrm1) = C_raw * Ry180.
                    // Left-multiplying by Ry180 yields C_vrm1 = Ry180 * C_raw * Ry180.
                    assetBindFrameByNode[jointID] = isAssetVRM0 ? simd_mul(ry180, invIBM) : invIBM
                } else if let nodeBind = assetNodeBindWorld[jointID] {
                    assetBindFrameByNode[jointID] = nodeBind
                }
            }
        }
        for node in cloned.nodes {
            let id = ObjectIdentifier(node)
            if assetBindFrameByNode[id] == nil {
                assetBindFrameByNode[id] = assetNodeBindWorld[id] ?? matrix_identity_float4x4
            }
        }

        // Compute uniform garment proportion fit (scale + rigid offset).
        var fitScale: Float = 1.0
        var fitTranslation: SIMD3<Float> = .zero

        if options.proportionFit == .proportionFit {
            var matchedBonePositions: [VRMHumanoidBone: (host: SIMD3<Float>, asset: SIMD3<Float>)] = [:]
            for node in cloned.nodes {
                let id = ObjectIdentifier(node)
                guard let bone = mappedBoneByAssetNode[id],
                      let hostNode = mappedHostNodeByAssetNode[id],
                      matchedBonePositions[bone] == nil else { continue }
                let hPos = hostBindWorld(for: hostNode).columns.3
                let cPos = (assetBindFrameByNode[id] ?? matrix_identity_float4x4).columns.3
                matchedBonePositions[bone] = (
                    SIMD3<Float>(hPos.x, hPos.y, hPos.z),
                    SIMD3<Float>(cPos.x, cPos.y, cPos.z)
                )
            }

            let referencePairs: [(VRMHumanoidBone, VRMHumanoidBone)] = [
                (.hips, .neck),
                (.hips, .head),
                (.hips, .chest),
                (.leftUpperArm, .rightUpperArm),
                (.leftUpperLeg, .leftFoot),
                (.rightUpperLeg, .rightFoot),
            ]
            var ratios: [Float] = []
            for (a, b) in referencePairs {
                guard let pa = matchedBonePositions[a], let pb = matchedBonePositions[b] else { continue }
                let assetDist = simd_distance(pa.asset, pb.asset)
                let hostDist = simd_distance(pa.host, pb.host)
                if assetDist > 0.02 && hostDist > 0.02 {
                    ratios.append(hostDist / assetDist)
                }
            }
            if !ratios.isEmpty {
                let meanRatio = ratios.reduce(0, +) / Float(ratios.count)
                fitScale = max(0.5, min(2.0, meanRatio))
            } else if matchedBonePositions[.head] != nil {
                // Head-only cosmetics (e.g. standalone hair) have no torso/limb bone pairs;
                // fall back to head-region bone spans or authored hairFit skull radius.
                let headPairs: [(VRMHumanoidBone, VRMHumanoidBone)] = [
                    (.neck, .head),
                    (.head, .leftEye),
                    (.head, .rightEye),
                    (.leftEye, .rightEye),
                ]
                var headRatios: [Float] = []
                for (a, b) in headPairs {
                    guard let pa = matchedBonePositions[a], let pb = matchedBonePositions[b] else { continue }
                    let assetDist = simd_distance(pa.asset, pb.asset)
                    let hostDist = simd_distance(pa.host, pb.host)
                    if assetDist > 0.01 && hostDist > 0.01 {
                        headRatios.append(hostDist / assetDist)
                    }
                }
                if !headRatios.isEmpty {
                    let meanRatio = headRatios.reduce(0, +) / Float(headRatios.count)
                    fitScale = max(0.45, min(2.0, meanRatio))
                } else if let hairFit = asset.hairFit,
                          let hostHeadRadius = hostSnapshot.hostHeadRadiusM,
                          hairFit.headRadiusM > 0.02 {
                    fitScale = max(0.45, min(2.0, hostHeadRadius / hairFit.headRadiusM))
                }
            }

            let anchorPriority: [VRMHumanoidBone] = [.hips, .chest, .spine, .neck, .head]
            if let anchorBone = anchorPriority.first(where: { matchedBonePositions[$0] != nil }),
               let pair = matchedBonePositions[anchorBone] {
                fitTranslation = pair.host - fitScale * pair.asset
            } else if let firstPair = matchedBonePositions.values.first {
                fitTranslation = firstPair.host - fitScale * firstPair.asset
            }
        }

        // Fold any user-supplied uniform scale and rigid transform from options.transform.
        let userScale = (options.transform.scale.x + options.transform.scale.y + options.transform.scale.z) / 3.0
        let totalUniformScale = fitScale * userScale
        let userRigidMatrix = VRMSkeletonRemapper.trsMatrix(
            translation: options.transform.translation,
            rotation: options.transform.rotation,
            scale: SIMD3<Float>(1, 1, 1)
        )
        let fitRigidMatrix = simd_mul(userRigidMatrix, float4x4(translation: fitTranslation))

        // Bake uniform scale into copy-on-write cloned geometry (positions, morph deltas, AABBs)
        // so both LBS and DQS see strictly rigid joint matrices and agree identically.
        if abs(totalUniformScale - 1.0) > 1e-5 {
            for mesh in cloned.meshes {
                for primitive in mesh.primitives {
                    primitive.scaleGeometryCopyOnWrite(by: totalUniformScale, device: hostSnapshot.device)
                }
            }
        }

        // Create attachment pivot node anchored offline to host root (hips or scene root).
        let handle = VRMAttachmentHandle()
        let pivotNode = VRMNode(
            index: -1,
            name: "skinned_attachment_pivot_\(handle.id.uuidString)"
        )
        pivotNode.setParentOffline(hostSnapshot.anchorRootNode)

        // Identify unmapped secondary cloth/hair roots (unmapped nodes whose nearest mapped
        // ancestor is a host bone) and reparent them offline under that host bone.
        var secondaryRoots: [VRMNode] = []
        var secondaryRootSet = Set<ObjectIdentifier>()
        var targetSecondaryBindWorld: [ObjectIdentifier: float4x4] = [:]

        func nearestMappedHostAncestor(of node: VRMNode) -> VRMNode? {
            var cursor = node.parent
            while let current = cursor {
                if let hostNode = mappedHostNodeByAssetNode[ObjectIdentifier(current)] {
                    return hostNode
                }
                cursor = current.parent
            }
            return nil
        }

        var unmappedJointIDs = Set<ObjectIdentifier>()
        for skin in cloned.skins {
            for joint in skin.joints {
                let id = ObjectIdentifier(joint)
                if mappedHostNodeByAssetNode[id] == nil {
                    unmappedJointIDs.insert(id)
                }
            }
        }
        // Also include SpringBone joint nodes that are unmapped.
        if let sb = cloned.springBone {
            for spring in sb.springs {
                for j in spring.joints where j.node >= 0 && j.node < cloned.nodes.count {
                    let id = ObjectIdentifier(cloned.nodes[j.node])
                    if mappedHostNodeByAssetNode[id] == nil {
                        unmappedJointIDs.insert(id)
                    }
                }
            }
        }

        // Find top-most unmapped nodes (roots of secondary subtrees).
        func collectSecondarySubtreeBind(root: VRMNode, parentTargetBind: float4x4, isRoot: Bool) {
            let id = ObjectIdentifier(root)
            if isRoot {
                let origBind = assetBindFrameByNode[id] ?? matrix_identity_float4x4
                let origPos = SIMD3<Float>(origBind.columns.3.x, origBind.columns.3.y, origBind.columns.3.z)
                let scaledPos4 = simd_mul(fitRigidMatrix, SIMD4<Float>(origPos * totalUniformScale, 1.0))
                let origRot = VRMSkeletonRemapper.orthonormalRotationMatrix(of: origBind)
                let userRot = VRMSkeletonRemapper.orthonormalRotationMatrix(of: fitRigidMatrix)
                var targetBind = simd_mul(userRot, origRot)
                targetBind.columns.3 = SIMD4<Float>(scaledPos4.x, scaledPos4.y, scaledPos4.z, 1.0)

                let localMat = simd_mul(simd_inverse(parentTargetBind), targetBind)
                let (t, r, s) = VRMSkeletonRemapper.decomposeTRS(localMat)
                root.translation = t
                root.rotation = r
                root.scale = s
                root.initialTranslation = t
                root.initialRotation = r
                root.initialScale = s
                root.updateLocalMatrix()
                targetSecondaryBindWorld[id] = targetBind

                for child in root.children where mappedHostNodeByAssetNode[ObjectIdentifier(child)] == nil {
                    collectSecondarySubtreeBind(root: child, parentTargetBind: targetBind, isRoot: false)
                }
            } else {
                // Scale child translation along the secondary chain consistently with garment scale.
                root.translation *= totalUniformScale
                root.initialTranslation *= totalUniformScale
                root.updateLocalMatrix()
                let childBind = simd_mul(parentTargetBind, root.localMatrix)
                targetSecondaryBindWorld[id] = childBind
                for child in root.children where mappedHostNodeByAssetNode[ObjectIdentifier(child)] == nil {
                    collectSecondarySubtreeBind(root: child, parentTargetBind: childBind, isRoot: false)
                }
            }
        }

        // Identify ancestors of any mapped humanoid node so intermediary unmapped
        // container roots (e.g. Armature) are never hijacked as secondary roots.
        var ancestorsOfMappedNodes = Set<ObjectIdentifier>()
        for node in cloned.nodes where mappedHostNodeByAssetNode[ObjectIdentifier(node)] != nil {
            var cursor = node.parent
            while let current = cursor {
                if !ancestorsOfMappedNodes.insert(ObjectIdentifier(current)).inserted { break }
                cursor = current.parent
            }
        }

        // For each unmapped skin or SpringBone joint, walk upward through intermediary
        // unmapped transform nodes (e.g. Head -> HairPivot -> Hair_Fringe_L_1) BEFORE
        // mutating any parent links, so children never walk into already-reparented host nodes.
        let clonedNodeIDs = Set(cloned.nodes.map(ObjectIdentifier.init))
        var pendingSecondaryRoots: [(root: VRMNode, newParent: VRMNode)] = []
        for node in cloned.nodes {
            let id = ObjectIdentifier(node)
            guard unmappedJointIDs.contains(id) else { continue }
            var rootCandidate = node
            var walkVisited = Set<ObjectIdentifier>([id])
            while let p = rootCandidate.parent {
                let pID = ObjectIdentifier(p)
                guard clonedNodeIDs.contains(pID), walkVisited.insert(pID).inserted else { break }
                if mappedHostNodeByAssetNode[pID] != nil || ancestorsOfMappedNodes.contains(pID) {
                    break
                }
                rootCandidate = p
            }
            let rootID = ObjectIdentifier(rootCandidate)
            guard secondaryRootSet.insert(rootID).inserted else { continue }
            let newParent = nearestMappedHostAncestor(of: rootCandidate) ?? pivotNode
            pendingSecondaryRoots.append((root: rootCandidate, newParent: newParent))
        }

        for (rootCandidate, newParent) in pendingSecondaryRoots {
            let newParentBind: float4x4
            if newParent === pivotNode {
                newParentBind = hostSnapshot.anchorRootNode.map { hostBindWorld(for: $0) } ?? matrix_identity_float4x4
            } else {
                newParentBind = hostBindWorld(for: newParent)
            }

            // Detach from cloned parent's children list and attach offline to host parent.
            if let oldParent = rootCandidate.parent {
                oldParent.children.removeAll { $0 === rootCandidate }
            }
            rootCandidate.setParentOffline(newParent)
            secondaryRoots.append(rootCandidate)
            collectSecondarySubtreeBind(root: rootCandidate, parentTargetBind: newParentBind, isRoot: true)
        }

        // Remap every cloned skin's joints and compute adapted inverse bind matrices:
        //   IBM_adapted_i = inverse(Target_bind_i) * Fit_rigid * (C_bind_i * IBM_asset_i)
        // where C_bind_i * IBM_asset_i is Identity for VRM 1.0 and Ry180 for VRM 0.0
        // (or preserves any non-identity mesh bind offset when IBM was not exact inverse).
        for skin in cloned.skins {
            var remappedJoints: [VRMNode] = []
            remappedJoints.reserveCapacity(skin.joints.count)
            var adaptedIBMs: [float4x4] = []
            adaptedIBMs.reserveCapacity(skin.joints.count)

            for i in 0..<skin.joints.count {
                let assetJoint = skin.joints[i]
                let jointID = ObjectIdentifier(assetJoint)
                let origIBM = i < skin.inverseBindMatrices.count ? skin.inverseBindMatrices[i] : matrix_identity_float4x4
                let cBind = assetBindFrameByNode[jointID] ?? matrix_identity_float4x4
                let cBindTimesIBM = simd_mul(cBind, origIBM)

                if let hostNode = mappedHostNodeByAssetNode[jointID] {
                    let hBind = hostBindWorld(for: hostNode)
                    let adapted = simd_mul(simd_mul(simd_inverse(hBind), fitRigidMatrix), cBindTimesIBM)
                    remappedJoints.append(hostNode)
                    adaptedIBMs.append(adapted)
                } else {
                    let secBind = targetSecondaryBindWorld[jointID]
                        ?? (assetNodeBindWorld[jointID] ?? matrix_identity_float4x4)
                    let adapted = simd_mul(simd_mul(simd_inverse(secBind), fitRigidMatrix), cBindTimesIBM)
                    remappedJoints.append(assetJoint)
                    adaptedIBMs.append(adapted)
                }
            }

            skin.joints = remappedJoints
            skin.inverseBindMatrices = adaptedIBMs
            if let skel = skin.skeleton,
               let mappedSkel = mappedHostNodeByAssetNode[ObjectIdentifier(skel)] {
                skin.skeleton = mappedSkel
            }
        }

        // Copy-on-write sanitize joint indices against the remapped skins so blueprints
        // remain untouched across multiple attachments.
        for node in cloned.nodes {
            guard let meshIdx = node.mesh, meshIdx >= 0, meshIdx < cloned.meshes.count,
                  let skinIdx = node.skin, skinIdx >= 0, skinIdx < cloned.skins.count else {
                continue
            }
            let maxJoint = cloned.skins[skinIdx].joints.count - 1
            guard maxJoint >= 0 else { continue }
            for primitive in cloned.meshes[meshIdx].primitives where primitive.hasJoints {
                // Only copy attributeBuffer if sanitization actually has out-of-bounds indices.
                if primitive.requiredPaletteSize > cloned.skins[skinIdx].joints.count {
                    primitive.ensureMutableAttributeBuffer(device: hostSnapshot.device)
                    primitive.sanitizeJoints(maxJointIndex: maxJoint)
                }
            }
        }

        // Wire any non-skinned mesh nodes inside the asset under pivotNode.
        for rootIdx in cloned.rootNodeIndices where rootIdx >= 0 && rootIdx < cloned.nodes.count {
            let root = cloned.nodes[rootIdx]
            if root.parent == nil && !secondaryRootSet.contains(ObjectIdentifier(root)) {
                root.setParentOffline(pivotNode)
                pivotNode.children.append(root)
            }
        }

        let effectiveFPFlag = options.firstPersonFlag ?? .both
        let bodyMaskID = (options.bodyMaskBones?.isEmpty == false)
            ? "attachment.\(handle.id.uuidString)"
            : nil

        try withLock {
            beforeLimitCheckLocked?(handle)
            do {
                try validateCumulativeLimitsLocked(adding: asset, limits: options.limits)
            } catch {
                // Roll back any provisional pre-limit state registered for this handle.
                _ = hiddenHostHairRecords.removeValue(forKey: handle)
                throw error
            }

            let instance = VRMAttachmentInstance(
                handle: handle,
                name: asset.name,
                anchorBone: nil,
                anchorNode: hostSnapshot.anchorRootNode,
                pivotNode: pivotNode,
                nodes: cloned.nodes,
                meshes: cloned.meshes,
                materials: cloned.materials,
                textures: cloned.textures,
                skins: cloned.skins,
                firstPersonFlag: effectiveFPFlag,
                colliderBinding: options.colliderBinding,
                springBone: cloned.springBone,
                isSkinnedAttachment: true,
                parentAttachmentHandle: nil,
                bodyMaskID: bodyMaskID,
                secondaryRoots: secondaryRoots,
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
            if !cloned.skins.isEmpty {
                bumpSkinLayoutRevisionLocked()
            }
            if cloned.springBone != nil {
                bumpPhysicsRevisionLocked()
            }
        }

        finalizeModelLocalBounds()
        return handle
    }
}
