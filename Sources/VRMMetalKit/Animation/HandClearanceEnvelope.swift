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

/// A stack of convex cross-sections measured once from the bind pose, then
/// followed each frame by re-skinning only the vertices that define them.
///
/// Every section is stored as a support function: for each of 32 directions,
/// how far the section reaches. That makes the per-frame outline a max over
/// re-skinned points, and lets neighbouring sections blend without
/// matching up vertices.
///
/// "Bind units" below are the model's own units in its bind pose, so root scale
/// (for example an AR tabletop placement) cancels out.
struct HandClearanceEnvelope {

    typealias Lanes = SIMD32<Float>

    static let directionCosines = Lanes((0..<32).map { cos(Float($0) / 32 * 2 * .pi) })
    static let directionSines = Lanes((0..<32).map { sin(Float($0) / 32 * 2 * .pi) })

    // The standard library's min, max and masked replace run lane by lane at this width.
    // The simd framework's 16-lane versions compile to vector instructions.
    @inline(__always)
    static func larger(_ a: Lanes, _ b: Lanes) -> Lanes {
        Lanes(lowHalf: simd_max(a.lowHalf, b.lowHalf), highHalf: simd_max(a.highHalf, b.highHalf))
    }

    @inline(__always)
    static func largest(_ a: Lanes) -> Float { simd_reduce_max(simd_max(a.lowHalf, a.highHalf)) }

    enum Region: Int, CaseIterable {
        case trunk, leftThigh, rightThigh, head
    }

    /// One skin joint used by at least one section, with its inverse bind matrix.
    struct PaletteEntry {
        let joint: VRMNode
        let inverseBind: float4x4
    }

    /// `palette[joint] * weightedPosition`, summed over a point's influences, gives the point.
    struct Influence {
        let palette: Int
        let weightedPosition: SIMD4<Float>
    }

    /// Bones whose blended motion carries a section, so it bends with the spine.
    struct Carrier {
        let lower: Int
        let upper: Int
        let upperWeight: Float
    }

    struct Section {
        let region: Region
        let height: Float
        let center: SIMD3<Float>
        let carrier: Carrier
        let points: Range<Int>
    }

    struct CarrierBone {
        let node: VRMNode
        let inverseBindWorld: float4x4
    }

    /// A section placed in the current pose.
    struct LiveSection {
        var isPlaced = false
        /// Nil until a hand comes near enough to need the outline.
        var isValid: Bool?
        /// World-space gradient of the bind-unit height above the section, and its offset.
        var up = SIMD3<Float>.zero
        var upOffset: Float = 0
        var worldToBind = matrix_identity_float4x4
        /// World-space unit axes of the section plane.
        var axisX = SIMD3<Float>(1, 0, 0)
        var axisZ = SIMD3<Float>(0, 0, 1)
        var reach = Lanes(repeating: 0)
        var worldCenter = SIMD3<Float>.zero
    }

    struct HandPoint {
        let node: VRMNode
        let offset: SIMD3<Float>
        let isFingertip: Bool
    }

    struct Hand {
        let upperArm: VRMNode
        let lowerArm: VRMNode
        let hand: VRMNode
        let points: [HandPoint]
        let armLength: Float
    }

    /// Where a hand point sits between two sections.
    struct Contact {
        /// Signed distance to each facet; all negative means inside.
        var facets: Lanes
        let axisX: SIMD3<Float>
        let axisZ: SIMD3<Float>
        let depth: Float

        /// Distance to travel along world direction `n` before leaving the outline.
        func exitDistance(along n: SIMD3<Float>) -> Float {
            let speed = directionCosines * simd_dot(axisX, n) + directionSines * simd_dot(axisZ, n)
            // The nearest facet ahead has the largest speed / depth. Facets behind are
            // negative. Every depth is positive because the point is inside.
            let fastest = largest(speed / -facets)
            return fastest > 1e-6 ? 1 / fastest : .infinity
        }
    }

    private(set) var palette: [PaletteEntry] = []
    private(set) var carriers: [CarrierBone] = []
    private(set) var influences: [Influence] = []
    private(set) var pointRanges: [Range<Int>] = []
    private(set) var sections: [Section] = []
    private(set) var hands: [Hand?] = [nil, nil]
    private(set) var hips: CarrierBone?
    /// Bind-pose height from the lowest foot joint to the top of the face.
    private(set) var avatarHeight: Float = 0
    private(set) var visibility: [VisibilityRecord] = []
    /// A point this far off its section's plane no longer describes that section.
    private var planeTolerance: Float = 0
    /// Nothing measured reaches further than this from its section's centre.
    private var searchRadius: Float = 0

    var paletteMatrices: [float4x4] = []
    var carrierMatrices: [float4x4] = []
    var live: [LiveSection] = []

    /// Visibility flags that can change without a model revision.
    struct VisibilityRecord {
        let node: VRMNode
        let primitive: VRMPrimitive
        let wasHidden: Bool

        var isStale: Bool { (node.isEffectivelyHidden || primitive.isHidden) != wasHidden }
    }

    // MARK: - Per-frame outline

    /// Moves every section with its bones. Outlines follow lazily, for sections a hand is near.
    mutating func beginFrame() {
        for i in palette.indices {
            paletteMatrices[i] = palette[i].joint.worldMatrix * palette[i].inverseBind
        }
        for i in carriers.indices {
            carrierMatrices[i] = carriers[i].node.worldMatrix * carriers[i].inverseBindWorld
        }
        for i in sections.indices {
            live[i] = place(sections[i])
        }
    }

    private func place(_ section: Section) -> LiveSection {
        var out = LiveSection()
        guard let frame = Self.blendedFrame(
            carrierMatrices[section.carrier.lower], carrierMatrices[section.carrier.upper],
            t: section.carrier.upperWeight, pivot: section.center) else { return out }
        let inverse = frame.inverse
        out.isPlaced = true
        out.worldToBind = inverse
        out.up = SIMD3(inverse.columns.0.y, inverse.columns.1.y, inverse.columns.2.y)
        out.upOffset = inverse.columns.3.y - section.height
        out.axisX = simd_normalize(frame.columns.0.xyz)
        out.axisZ = simd_normalize(frame.columns.2.xyz)
        out.worldCenter = (frame * SIMD4(section.center, 1)).xyz
        return out
    }

    /// Re-skins the vertices that define section `i` and rebuilds its outline.
    private mutating func hasOutline(_ i: Int) -> Bool {
        if let known = live[i].isValid { return known }
        let section = sections[i]
        let inverse = live[i].worldToBind
        let cosines = Self.directionCosines, sines = Self.directionSines
        var reach = Lanes(repeating: -.greatestFiniteMagnitude)
        var used = 0
        for range in pointRanges[section.points] {
            var world = SIMD4<Float>.zero
            for influence in influences[range] {
                world += paletteMatrices[influence.palette] * influence.weightedPosition
            }
            let local = inverse * SIMD4(world.xyz, 1)
            guard abs(local.y - section.height) <= planeTolerance, local.x.isFinite, local.z.isFinite else { continue }
            reach = Self.larger(reach, cosines * local.x + sines * local.z)
            used += 1
        }
        live[i].reach = reach
        live[i].isValid = used >= 3
        return used >= 3
    }

    /// Rigid, uniformly scaled blend of two bone motions that both act on `pivot`.
    private static func blendedFrame(_ a: float4x4, _ b: float4x4, t: Float, pivot: SIMD3<Float>) -> float4x4? {
        guard let ra = rotation(of: a), let rb = rotation(of: b) else { return nil }
        let scale = simd_mix(simd_length(a.columns.1.xyz), simd_length(b.columns.1.xyz), t)
        let position = simd_mix((a * SIMD4(pivot, 1)).xyz, (b * SIMD4(pivot, 1)).xyz, SIMD3(repeating: t))
        let r = float3x3(t <= 0 ? ra : (t >= 1 ? rb : simd_slerp(ra, rb, t))) * scale
        let origin = position - r * pivot
        return float4x4(SIMD4(r.columns.0, 0), SIMD4(r.columns.1, 0), SIMD4(r.columns.2, 0), SIMD4(origin, 1))
    }

    static func rotation(of m: float4x4) -> simd_quatf? {
        let x = m.columns.0.xyz, y = m.columns.1.xyz, z = m.columns.2.xyz
        let lx = simd_length(x), ly = simd_length(y), lz = simd_length(z)
        guard lx > 1e-8, ly > 1e-8, lz > 1e-8, (lx + ly + lz).isFinite else { return nil }
        return simd_normalize(simd_quatf(float3x3(x / lx, y / ly, z / lz)))
    }

    /// Every outline that `world` is inside of, grown by `margin` bind units.
    mutating func contacts(at world: SIMD3<Float>, margin: Float, into out: inout [Contact]) {
        guard live.count > 1 else { return }
        for i in 0..<(live.count - 1) {
            guard live[i].isPlaced, live[i + 1].isPlaced,
                  sections[i].region == sections[i + 1].region else { continue }
            let above = simd_dot(live[i].up, world) + live[i].upOffset
            let below = simd_dot(live[i + 1].up, world) + live[i + 1].upOffset
            guard above >= 0, below < 0 else { continue }
            let toCenter = live[i].worldToBind * SIMD4(world - live[i].worldCenter, 0)
            guard simd_length_squared(toCenter) < searchRadius * searchRadius,
                  hasOutline(i), hasOutline(i + 1) else { continue }
            let t = above / (above - below)
            let facets = signedFacets(i, world) * (1 - t) + signedFacets(i + 1, world) * t - margin
            let nearest = Self.largest(facets)
            guard nearest < 0 else { continue }
            out.append(Contact(
                facets: facets,
                axisX: simd_mix(live[i].axisX, live[i + 1].axisX, SIMD3(repeating: t)),
                axisZ: simd_mix(live[i].axisZ, live[i + 1].axisZ, SIMD3(repeating: t)),
                depth: -nearest))
        }
    }

    private func signedFacets(_ i: Int, _ world: SIMD3<Float>) -> Lanes {
        let p = live[i].worldToBind * SIMD4(world, 1)
        return Self.directionCosines * p.x + Self.directionSines * p.z - live[i].reach
    }

    // MARK: - Shortest way out

    /// Smallest translation, in bind units along world axes, that moves the rigid set of
    /// `points` out of every outline. Horizontal in the frame of the body part it touches.
    ///
    /// - Parameter preferred: Last frame's direction. Ties lean towards it so a hand deep
    ///   in the middle of the body does not flip sides from frame to frame.
    /// - Parameter reachable: Turns a wanted translation into one the arm can make. An arm
    ///   that is already straight has to lift the hand to move it outwards.
    mutating func shortestExit(
        points: [(position: SIMD3<Float>, margin: Float)],
        unitScale: Float,
        preferred: SIMD3<Float>?,
        reachable: (SIMD3<Float>) -> SIMD3<Float>
    ) -> SIMD3<Float> {
        var total = SIMD3<Float>.zero
        var best = SIMD3<Float>.zero
        var bestDepth = Float.infinity
        var found: [Contact] = []
        // A step out of one body part can enter another, so look again after each.
        for _ in 0..<10 {
            found.removeAll(keepingCapacity: true)
            for point in points {
                contacts(at: point.position + total * unitScale, margin: point.margin, into: &found)
            }
            // Deepest first, so directions that cannot win are dropped early.
            found.sort { $0.depth > $1.depth }
            guard let deepest = found.first else { return total }
            if deepest.depth < bestDepth {
                bestDepth = deepest.depth
                best = total
            }
            if deepest.depth < 1e-5 { break }

            var next = total
            var nextCost = Float.infinity
            for lane in 0..<32 {
                let n = simd_normalize(deepest.axisX * Self.directionCosines[lane]
                    + deepest.axisZ * Self.directionSines[lane])
                let lean = preferred.map { 1 + 0.15 * (1 - simd_dot($0, n)) } ?? 1
                var distance: Float = 0
                for contact in found {
                    distance = max(distance, contact.exitDistance(along: n))
                    if distance * lean >= nextCost { break }
                }
                guard distance * lean < nextCost else { continue }
                let moved = reachable(total + n * (distance + 1e-5))
                // A direction the arm cannot follow far enough is a last resort.
                let shortfall = max(0, distance - simd_dot(moved - total, n))
                let cost = max(distance, simd_distance(moved, total)) * lean + shortfall * 10
                if cost < nextCost {
                    nextCost = cost
                    next = moved
                }
            }
            guard nextCost.isFinite else { break }
            total = next
        }
        return best
    }
}

extension SIMD4 where Scalar == Float {
    fileprivate var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}

// MARK: - Measuring

extension HandClearanceEnvelope {

    private static let thumbAndFingers: [[(left: VRMHumanoidBone, right: VRMHumanoidBone)]] = [
        [(.leftThumbMetacarpal, .rightThumbMetacarpal), (.leftThumbProximal, .rightThumbProximal), (.leftThumbDistal, .rightThumbDistal)],
        [(.leftIndexProximal, .rightIndexProximal), (.leftIndexIntermediate, .rightIndexIntermediate), (.leftIndexDistal, .rightIndexDistal)],
        [(.leftMiddleProximal, .rightMiddleProximal), (.leftMiddleIntermediate, .rightMiddleIntermediate), (.leftMiddleDistal, .rightMiddleDistal)],
        [(.leftRingProximal, .rightRingProximal), (.leftRingIntermediate, .rightRingIntermediate), (.leftRingDistal, .rightRingDistal)],
        [(.leftLittleProximal, .rightLittleProximal), (.leftLittleIntermediate, .rightLittleIntermediate), (.leftLittleDistal, .rightLittleDistal)],
    ]

    /// Horizontal reach, in shoulder widths from the body's centre line, beyond which
    /// geometry is treated as an accessory. Wide skirts reach about 1.7 and tails 2.5 or more.
    /// Relative to the shoulders because chibi bodies wear clothes that are wide for their height.
    static let accessoryReach: Float = 2

    /// Measures `model` from its bind pose. The current animated pose does not affect the result.
    /// Caller holds the model lock.
    static func measure(_ model: VRMModel) -> HandClearanceEnvelope? {
        Measurement(model)?.run()
    }

    private final class Measurement {
        private let model: VRMModel
        private let humanoid: VRMHumanoid
        private var bindWorld: [ObjectIdentifier: float4x4] = [:]
        private var regionOfNode: [ObjectIdentifier: NodeRole] = [:]
        private var humanoidRole: [ObjectIdentifier: NodeRole] = [:]
        private var springNodes = Set<ObjectIdentifier>()
        private var accessoryNodes = Set<ObjectIdentifier>()
        private var trunkLine: [(height: Float, position: SIMD3<Float>)] = []
        private var maximumReach: Float = 0
        private var planes: [Plane] = []
        private var planeRange: [Region: Range<Int>] = [:]
        private var spacing: Float = 0.02
        private var tips: [ObjectIdentifier: Tip] = [:]
        private var headTop = -Float.infinity
        private var facePrimitivesOnly = false
        private var out = HandClearanceEnvelope()

        private enum NodeRole: Equatable {
            case body(Region)
            case ignored
        }

        private struct Tip {
            let origin: SIMD3<Float>
            let direction: SIMD3<Float>
            let limit: Float
            var reach: Float = 0
        }

        private struct Vertex {
            var position = SIMD3<Float>.zero
            var region: Region?
            var isSpring = false
        }

        /// The edge crossing that reaches furthest in one direction.
        private struct Extreme {
            var reach = -Float.infinity
            var mesh = 0
            var a = 0
            var b = 0
            var t: Float = 0
        }

        private struct Plane {
            let region: Region
            let height: Float
            let center: SIMD3<Float>
            /// 32 extremes over all geometry, then 32 over geometry without cloth physics,
            /// so the body still counts when a skirt or coat swings away from it.
            var extremes = [Extreme](repeating: Extreme(), count: 64)
        }

        private struct SkinnedStream {
            let positions: UnsafeMutablePointer<VRMPositionVertex>
            let attributes: UnsafeMutablePointer<VRMAttributeVertex>?
            let joints: [VRMNode]
            let inverseBinds: [float4x4]
        }
        private var streams: [SkinnedStream] = []

        init?(_ model: VRMModel) {
            guard let humanoid = model.humanoid else { return nil }
            self.model = model
            self.humanoid = humanoid
        }

        func run() -> HandClearanceEnvelope? {
            guard let hips = node(.hips), let head = node(.head),
                  let leftArm = node(.leftUpperArm), let rightArm = node(.rightUpperArm) else { return nil }
            let shoulderWidth = simd_distance(position(leftArm), position(rightArm))
            let torso = position(head).y - position(hips).y
            guard shoulderWidth > 1e-4, torso > 1e-4 else { return nil }
            maximumReach = shoulderWidth * HandClearanceEnvelope.accessoryReach
            spacing = torso / 30
            out.planeTolerance = torso * 0.12
            out.searchRadius = maximumReach * 1.5

            assignRoles()
            buildCenterLine()
            findAccessoryChains()
            buildPlanes(head: head)
            prepareTips()

            // Same rule as the renderer. Hidden nodes, pivots included, are recorded by `scan`, so
            // showing them again is noticed.
            let attachments = model.attachments.filter { !$0.isHidden }
            facePrimitivesOnly = hasNamedFace()
            scan(nodes: model.nodes, meshes: model.meshes, skins: model.skins, materials: model.materials, isHost: true)
            for attachment in attachments {
                scan(nodes: attachment.nodes, meshes: attachment.meshes, skins: attachment.skins,
                     materials: attachment.materials, isHost: false)
            }

            finishSections()
            guard out.sections.count > 1 else { return nil }
            out.hips = CarrierBone(node: hips, inverseBindWorld: bind(hips).inverse)
            out.hands = [makeHand(left: true), makeHand(left: false)]
            let feet = [VRMHumanoidBone.leftFoot, .rightFoot].compactMap { node($0).map { position($0).y } }
            let top = headTop.isFinite ? headTop : position(head).y
            out.avatarHeight = top - (feet.min() ?? (position(hips).y - torso * 1.5))
            out.paletteMatrices = Array(repeating: matrix_identity_float4x4, count: out.palette.count)
            out.carrierMatrices = Array(repeating: matrix_identity_float4x4, count: out.carriers.count)
            out.live = Array(repeating: LiveSection(), count: out.sections.count)
            return out
        }

        // MARK: Skeleton

        private func node(_ bone: VRMHumanoidBone) -> VRMNode? {
            guard let index = humanoid.getBoneNode(bone), model.nodes.indices.contains(index) else { return nil }
            return model.nodes[index]
        }

        private func bind(_ node: VRMNode) -> float4x4 {
            if let cached = bindWorld[ObjectIdentifier(node)] { return cached }
            let r = float3x3(simd_normalize(node.initialRotation))
            let s = node.initialScale
            let local = float4x4(
                SIMD4(r.columns.0 * s.x, 0), SIMD4(r.columns.1 * s.y, 0),
                SIMD4(r.columns.2 * s.z, 0), SIMD4(node.initialTranslation, 1))
            let world = node.parent.map { bind($0) * local } ?? local
            bindWorld[ObjectIdentifier(node)] = world
            return world
        }

        private func position(_ node: VRMNode) -> SIMD3<Float> { bind(node).columns.3.xyz }

        private func assignRoles() {
            for bone in VRMHumanoidBone.allCases {
                guard let node = node(bone) else { continue }
                let role: NodeRole
                switch bone {
                case .hips, .spine, .chest, .upperChest, .neck, .leftShoulder, .rightShoulder:
                    role = .body(.trunk)
                case .leftUpperLeg, .leftUpperLegTwist, .leftLowerLeg:
                    role = .body(.leftThigh)
                case .rightUpperLeg, .rightUpperLegTwist, .rightLowerLeg:
                    role = .body(.rightThigh)
                case .head, .jaw, .leftEye, .rightEye:
                    role = .body(.head)
                default:
                    role = .ignored
                }
                humanoidRole[ObjectIdentifier(node)] = role
            }
        }

        /// The role of the nearest humanoid ancestor, or ignored for hair and long accessories.
        private func role(_ node: VRMNode) -> NodeRole {
            let id = ObjectIdentifier(node)
            if let cached = regionOfNode[id] { return cached }
            let result: NodeRole
            if accessoryNodes.contains(id) {
                result = .ignored
            } else if let own = humanoidRole[id] {
                result = own
            } else if let parent = node.parent {
                let inherited = role(parent)
                // Spring chains on the head are hair, ears or ornaments.
                result = inherited == .body(.head) && springNodes.contains(id) ? .ignored : inherited
            } else {
                result = .ignored
            }
            regionOfNode[id] = result
            return result
        }

        private func buildCenterLine() {
            trunkLine = [VRMHumanoidBone.hips, .spine, .chest, .upperChest, .neck, .head]
                .compactMap { node($0).map { let p = position($0); return (p.y, p) } }
                .sorted { $0.height < $1.height }
        }

        private func trunkCenter(at height: Float) -> SIMD3<Float> {
            guard let first = trunkLine.first, let last = trunkLine.last else { return .zero }
            var p = height <= first.height ? first.position : last.position
            for (a, b) in zip(trunkLine, trunkLine.dropFirst()) where height > a.height && height <= b.height {
                p = simd_mix(a.position, b.position, SIMD3(repeating: (height - a.height) / max(b.height - a.height, 1e-6)))
            }
            p.y = height
            return p
        }

        /// Drops whole spring chains that reach past the body, such as tails and long ribbons,
        /// rather than keeping the half of them that lies close to it.
        private func findAccessoryChains() {
            func visit(_ springBone: VRMSpringBone?, nodes: [VRMNode]) {
                for spring in springBone?.springs ?? [] {
                    let joints = spring.joints.compactMap { nodes.indices.contains($0.node) ? nodes[$0.node] : nil }
                    springNodes.formUnion(joints.map(ObjectIdentifier.init))
                    let reachesOut = joints.contains {
                        let p = position($0), c = trunkCenter(at: p.y)
                        return hypot(p.x - c.x, p.z - c.z) > maximumReach
                    }
                    if reachesOut { accessoryNodes.formUnion(joints.map(ObjectIdentifier.init)) }
                }
            }
            visit(model.springBone, nodes: model.nodes)
            for attachment in model.attachments { visit(attachment.springBone, nodes: attachment.nodes) }
        }

        private func buildPlanes(head: VRMNode) {
            func add(_ region: Region, from top: Float, to bottom: Float, center: (Float) -> SIMD3<Float>) {
                let start = planes.count
                let count = Int(max(0, min(200, ((top - bottom) / spacing).rounded(.up))))
                if count > 0 {
                    for i in 0...count {
                        let y = top + (bottom - top) * Float(i) / Float(count)
                        planes.append(Plane(region: region, height: y, center: center(y)))
                    }
                }
                planeRange[region] = start..<planes.count
            }
            let headPosition = position(head)
            let knees = [VRMHumanoidBone.leftLowerLeg, .rightLowerLeg].compactMap { node($0).map { position($0).y } }
            let hipHeight = trunkLine.first?.height ?? 0
            let torso = headPosition.y - hipHeight
            add(.trunk, from: headPosition.y, to: knees.min() ?? hipHeight - torso * 0.7, center: trunkCenter)
            for (region, upper, lower) in [(Region.leftThigh, VRMHumanoidBone.leftUpperLeg, VRMHumanoidBone.leftLowerLeg),
                                           (.rightThigh, .rightUpperLeg, .rightLowerLeg)] {
                guard let upperNode = node(upper), let lowerNode = node(lower) else { continue }
                let a = position(upperNode), b = position(lowerNode)
                guard a.y > b.y else { continue }
                add(region, from: a.y, to: b.y) { y in
                    var p = simd_mix(b, a, SIMD3(repeating: (y - b.y) / (a.y - b.y)))
                    p.y = y
                    return p
                }
            }
            // Chins sit below the head joint, and chibi heads can be taller than the torso.
            add(.head, from: headPosition.y + torso * 1.6, to: headPosition.y - torso * 0.3) { y in
                SIMD3(headPosition.x, y, headPosition.z)
            }
        }

        // MARK: Hands

        private func prepareTips() {
            for finger in HandClearanceEnvelope.thumbAndFingers {
                for left in [true, false] {
                    let chain = finger.compactMap { node(left ? $0.left : $0.right) }
                    guard let last = chain.last else { continue }
                    let previous = chain.count > 1 ? chain[chain.count - 2] : node(left ? .leftHand : .rightHand)
                    guard let previous else { continue }
                    let segment = position(last) - position(previous)
                    let length = simd_length(segment)
                    guard length > 1e-5 else { continue }
                    tips[ObjectIdentifier(last)] = Tip(
                        origin: position(last), direction: segment / length, limit: length * 1.6)
                }
            }
            for (hand, elbow) in [(VRMHumanoidBone.leftHand, VRMHumanoidBone.leftLowerArm), (.rightHand, .rightLowerArm)] {
                guard let hand = node(hand), let elbow = node(elbow) else { continue }
                let segment = position(hand) - position(elbow)
                let length = simd_length(segment)
                guard length > 1e-5 else { continue }
                tips[ObjectIdentifier(hand)] = Tip(
                    origin: position(hand), direction: segment / length, limit: length)
            }
        }

        private func tipOwner(_ node: VRMNode) -> ObjectIdentifier? {
            var cursor: VRMNode? = node
            while let current = cursor {
                let id = ObjectIdentifier(current)
                if tips[id] != nil { return id }
                if humanoidRole[id] != nil { return nil }
                cursor = current.parent
            }
            return nil
        }

        private func makeHand(left: Bool) -> Hand? {
            guard let upper = node(left ? .leftUpperArm : .rightUpperArm),
                  let lower = node(left ? .leftLowerArm : .rightLowerArm),
                  let hand = node(left ? .leftHand : .rightHand) else { return nil }
            func local(_ world: SIMD3<Float>, _ node: VRMNode) -> SIMD3<Float> {
                (bind(node).inverse * SIMD4(world, 1)).xyz
            }
            var points = [HandPoint(node: hand, offset: .zero, isFingertip: false)]
            let wrist = position(hand)
            var hasFingers = false
            for (index, finger) in HandClearanceEnvelope.thumbAndFingers.enumerated() {
                let chain = finger.compactMap { node(left ? $0.left : $0.right) }
                guard let first = chain.first, let last = chain.last else { continue }
                hasFingers = hasFingers || index > 0
                points += chain.map { HandPoint(node: $0, offset: .zero, isFingertip: false) }
                if index > 0 {
                    points.append(HandPoint(
                        node: hand, offset: local((wrist + position(first)) / 2, hand), isFingertip: false))
                }
                if let tip = tips[ObjectIdentifier(last)] {
                    let reach = tip.reach > 0 ? tip.reach : tip.limit * 0.5
                    points.append(HandPoint(
                        node: last, offset: local(tip.origin + tip.direction * reach, last), isFingertip: true))
                }
            }
            if !hasFingers, let tip = tips[ObjectIdentifier(hand)] {
                let reach = tip.reach > 0 ? tip.reach : tip.limit * 0.5
                points.append(HandPoint(
                    node: hand, offset: local(tip.origin + tip.direction * reach * 0.5, hand), isFingertip: false))
                points.append(HandPoint(
                    node: hand, offset: local(tip.origin + tip.direction * reach, hand), isFingertip: true))
            }
            let armLength = simd_distance(position(upper), position(lower)) + simd_distance(position(lower), wrist)
            return Hand(upperArm: upper, lowerArm: lower, hand: hand, points: points, armLength: armLength)
        }

        // MARK: Meshes

        private static func isHair(_ names: [String?]) -> Bool {
            names.contains { name in
                guard let name = name?.lowercased() else { return false }
                return name.contains("hair") || name.contains("髪")
            }
        }

        private static func isFace(_ names: [String?]) -> Bool {
            names.contains { $0?.lowercased().contains("face") == true || $0?.contains("顔") == true }
        }

        /// The scalp is often part of the body's skin rather than the face mesh.
        private static func isSkin(_ names: [String?]) -> Bool {
            names.contains { $0?.lowercased().contains("skin") == true }
        }

        private func names(_ node: VRMNode, _ mesh: VRMMesh, _ primitive: VRMPrimitive, _ materials: [VRMMaterial]) -> [String?] {
            let material = primitive.materialIndex.flatMap { materials.indices.contains($0) ? materials[$0].name : nil }
            return [node.name, mesh.name, material]
        }

        /// When the file names a face, only that and skin shape the head: other head geometry
        /// is usually hair, hats or ears.
        private func hasNamedFace() -> Bool {
            model.nodes.contains { node in
                guard let index = node.mesh, model.meshes.indices.contains(index) else { return false }
                let mesh = model.meshes[index]
                return mesh.primitives.contains {
                    let n = names(node, mesh, $0, model.materials)
                    return Self.isFace(n) && !Self.isHair(n)
                }
            }
        }

        private func scan(nodes: [VRMNode], meshes: [VRMMesh], skins: [VRMSkin], materials: [VRMMaterial], isHost: Bool) {
            for node in nodes {
                guard let meshIndex = node.mesh, meshes.indices.contains(meshIndex) else { continue }
                let mesh = meshes[meshIndex]
                let skin = node.skin.flatMap { skins.indices.contains($0) ? skins[$0] : nil }
                let joints = skin?.joints ?? [node]
                guard !joints.isEmpty else { continue }
                let inverseBinds = joints.indices.map { i in
                    skin.flatMap { $0.inverseBindMatrices.indices.contains(i) ? $0.inverseBindMatrices[i] : nil }
                        ?? matrix_identity_float4x4
                }
                let bindMatrices = zip(joints, inverseBinds).map { bind($0) * $1 }
                let roles = joints.map(role)
                let springs = joints.map { springNodes.contains(ObjectIdentifier($0)) }
                let tipOwners = isHost && skin != nil ? joints.map(tipOwner) : []

                for primitive in mesh.primitives {
                    let isHidden = node.isEffectivelyHidden || primitive.isHidden
                    out.visibility.append(VisibilityRecord(node: node, primitive: primitive, wasHidden: isHidden))
                    let names = names(node, mesh, primitive, materials)
                    guard !isHidden, primitive.primitiveType == .triangle, !Self.isHair(names) else { continue }
                    scan(primitive, joints: joints, inverseBinds: inverseBinds, bindMatrices: bindMatrices,
                         roles: roles, springs: springs, tipOwners: tipOwners, isSkinned: skin != nil,
                         allowsHead: isHost && (!facePrimitivesOnly || Self.isFace(names) || Self.isSkin(names)))
                }
            }
        }

        private func scan(
            _ primitive: VRMPrimitive, joints: [VRMNode], inverseBinds: [float4x4], bindMatrices: [float4x4],
            roles: [NodeRole], springs: [Bool], tipOwners: [ObjectIdentifier?], isSkinned: Bool, allowsHead: Bool
        ) {
            let count = primitive.vertexCount
            guard count > 0, let positionBuffer = primitive.vertexBuffer, positionBuffer.storageMode != .private,
                  positionBuffer.length >= count * MemoryLayout<VRMPositionVertex>.stride else { return }
            let positions = positionBuffer.contents().bindMemory(to: VRMPositionVertex.self, capacity: count)
            var attributes: UnsafeMutablePointer<VRMAttributeVertex>?
            if isSkinned {
                guard let buffer = primitive.attributeBuffer, buffer.storageMode != .private,
                      buffer.length >= count * MemoryLayout<VRMAttributeVertex>.stride else { return }
                attributes = buffer.contents().bindMemory(to: VRMAttributeVertex.self, capacity: count)
            }
            let bodyMask = primitive.firstPersonHiddenFlags.count == count ? primitive.firstPersonHiddenFlags : []
            let stream = streams.count
            streams.append(SkinnedStream(positions: positions, attributes: attributes, joints: joints, inverseBinds: inverseBinds))

            var vertices = [Vertex](repeating: Vertex(), count: count)
            var isReady = [Bool](repeating: false, count: count)

            func load(_ v: Int) {
                isReady[v] = true
                if !bodyMask.isEmpty, bodyMask[v] & 0x02 != 0 { return }
                var regionWeights = SIMD4<Float>.zero
                var ignoredWeight: Float = 0, springWeight: Float = 0, total: Float = 0
                var world = SIMD4<Float>.zero
                var strongest = (weight: Float(0), slot: 0)
                let local = SIMD4(positions[v].position, 1)
                for k in 0..<(attributes == nil ? 1 : 4) {
                    let slot = attributes.map { Int($0[v].jointIndices[k]) } ?? 0
                    let weight = attributes.map { $0[v].weights[k] } ?? 1
                    guard weight > 0, slot < joints.count else { continue }
                    total += weight
                    world += bindMatrices[slot] * local * weight
                    if case .body(let region) = roles[slot] { regionWeights[region.rawValue] += weight } else { ignoredWeight += weight }
                    if springs[slot] { springWeight += weight }
                    if weight > strongest.weight { strongest = (weight, slot) }
                }
                guard total > 1e-6 else { return }
                let p = world.xyz / total
                guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { return }
                vertices[v].position = p

                if !tipOwners.isEmpty, let owner = tipOwners[strongest.slot], var tip = tips[owner] {
                    tip.reach = min(tip.limit, max(tip.reach, simd_dot(p - tip.origin, tip.direction)))
                    tips[owner] = tip
                }
                let top = regionWeights.max()
                guard top > ignoredWeight, let region = Region.allCases.first(where: { regionWeights[$0.rawValue] == top }) else { return }
                if region == .head {
                    guard allowsHead else { return }
                    headTop = max(headTop, p.y)
                } else {
                    let c = trunkCenter(at: p.y)
                    guard hypot(p.x - c.x, p.z - c.z) <= maximumReach else { return }
                }
                vertices[v].region = region
                vertices[v].isSpring = springWeight > 0.25 * total
            }

            func edge(_ a: Int, _ b: Int) {
                guard let ra = vertices[a].region, let rb = vertices[b].region else { return }
                let isSpring = vertices[a].isSpring || vertices[b].isSpring
                let thighs = Set([ra, rb]).intersection([.leftThigh, .rightThigh])
                if ra == .head, rb == .head {
                    add(a, b, to: .head, isSpring: isSpring, above: -.infinity)
                    return
                }
                // Cloth between two body parts belongs to both, so neither leaves a gap when
                // one of them moves.
                for thigh in thighs { add(a, b, to: thigh, isSpring: isSpring, above: -.infinity) }
                // The top of the leg shapes the pelvis, and skirts often hang from the leg
                // bones while wrapping both legs.
                var floor = -Float.infinity
                if ra == rb, !isSpring, let thigh = thighs.first, let range = planeRange[thigh], !range.isEmpty {
                    floor = planes[range.lowerBound].height
                }
                add(a, b, to: .trunk, isSpring: isSpring, above: floor)
            }

            func add(_ a: Int, _ b: Int, to region: Region, isSpring: Bool, above floor: Float) {
                guard let range = planeRange[region], range.count > 1 else { return }
                let pa = vertices[a].position, pb = vertices[b].position
                let top = planes[range.lowerBound].height
                let step = (top - planes[range.upperBound - 1].height) / Float(range.count - 1)
                // Clamped before converting: a stray vertex can lie further out than Int can hold.
                let end = Float(range.count)
                let first = Int(max(0, min(end, ((top - max(pa.y, pb.y)) / step).rounded(.up))))
                let last = Int(max(-1, min(end - 1, ((top - min(pa.y, pb.y)) / step).rounded(.down))))
                guard first <= last, abs(pa.y - pb.y) > 1e-7 else { return }
                for i in first...last {
                    let plane = range.lowerBound + i
                    guard planes[plane].height >= floor else { break }
                    let t = min(1, max(0, (planes[plane].height - pa.y) / (pb.y - pa.y)))
                    let p = simd_mix(pa, pb, SIMD3(repeating: t))
                    let reach = HandClearanceEnvelope.directionCosines * p.x + HandClearanceEnvelope.directionSines * p.z
                    for lane in 0..<32 {
                        if reach[lane] > planes[plane].extremes[lane].reach {
                            planes[plane].extremes[lane] = Extreme(reach: reach[lane], mesh: stream, a: a, b: b, t: t)
                        }
                        if !isSpring, reach[lane] > planes[plane].extremes[lane + 32].reach {
                            planes[plane].extremes[lane + 32] = Extreme(reach: reach[lane], mesh: stream, a: a, b: b, t: t)
                        }
                    }
                }
            }

            func triangle(_ a: Int, _ b: Int, _ c: Int) {
                guard a < count, b < count, c < count else { return }
                for v in [a, b, c] where !isReady[v] { load(v) }
                edge(a, b)
                edge(b, c)
                edge(c, a)
            }

            if let indexBuffer = primitive.indexBuffer {
                guard indexBuffer.storageMode != .private else { return }
                let base = indexBuffer.contents() + primitive.indexBufferOffset
                let isShort = primitive.indexType == .uint16
                let available = (indexBuffer.length - primitive.indexBufferOffset) / (isShort ? 2 : 4)
                func index(_ i: Int) -> Int {
                    isShort ? Int(base.load(fromByteOffset: i * 2, as: UInt16.self))
                        : Int(base.load(fromByteOffset: i * 4, as: UInt32.self))
                }
                for i in stride(from: 0, to: min(primitive.indexCount, available) - 2, by: 3) {
                    triangle(index(i), index(i + 1), index(i + 2))
                }
            } else {
                for i in stride(from: 0, to: count - 2, by: 3) { triangle(i, i + 1, i + 2) }
            }
        }

        // MARK: Result

        private func finishSections() {
            struct PaletteKey: Hashable { let stream: Int; let slot: Int }
            var paletteIndex: [PaletteKey: Int] = [:]
            var carrierIndex: [ObjectIdentifier: Int] = [:]

            func carrier(_ node: VRMNode) -> Int {
                if let known = carrierIndex[ObjectIdentifier(node)] { return known }
                out.carriers.append(CarrierBone(node: node, inverseBindWorld: bind(node).inverse))
                carrierIndex[ObjectIdentifier(node)] = out.carriers.count - 1
                return out.carriers.count - 1
            }

            let spine = [VRMHumanoidBone.hips, .spine, .chest, .upperChest, .neck, .head]
                .compactMap { node($0) }
                .sorted { position($0).y < position($1).y }
            // Each bone fully owns the middle of its segment; joints blend their two neighbours.
            let knots: [(height: Float, node: VRMNode)] = zip(spine, spine.dropFirst()).map {
                ((position($0).y + position($1).y) / 2, $0)
            }

            func carrier(for plane: Plane) -> Carrier? {
                switch plane.region {
                case .trunk:
                    guard let first = knots.first, let last = knots.last else { return nil }
                    for (a, b) in zip(knots, knots.dropFirst()) where plane.height >= a.height && plane.height < b.height {
                        return Carrier(lower: carrier(a.node), upper: carrier(b.node),
                                       upperWeight: (plane.height - a.height) / (b.height - a.height))
                    }
                    let end = carrier(plane.height < first.height ? first.node : last.node)
                    return Carrier(lower: end, upper: end, upperWeight: 0)
                case .leftThigh, .rightThigh, .head:
                    let bone: VRMHumanoidBone = plane.region == .head ? .head
                        : (plane.region == .leftThigh ? .leftUpperLeg : .rightUpperLeg)
                    guard let node = node(bone) else { return nil }
                    let only = carrier(node)
                    return Carrier(lower: only, upper: only, upperWeight: 0)
                }
            }

            // Bottom to top, so consecutive sections bracket a point as (below, above).
            for region in Region.allCases {
                guard let range = planeRange[region] else { continue }
                for plane in planes[range].reversed() {
                    struct EdgeKey: Hashable { let mesh, a, b: Int }
                    var seen = Set<EdgeKey>()
                    let start = out.pointRanges.count
                    for extreme in plane.extremes where extreme.reach.isFinite {
                        let key = EdgeKey(mesh: extreme.mesh, a: min(extreme.a, extreme.b), b: max(extreme.a, extreme.b))
                        guard seen.insert(key).inserted else { continue }
                        let stream = streams[extreme.mesh]
                        var merged: [(slot: Int, value: SIMD4<Float>)] = []
                        for (vertex, share) in [(extreme.a, 1 - extreme.t), (extreme.b, extreme.t)] where share > 0 {
                            let local = SIMD4(stream.positions[vertex].position, 1)
                            guard let attributes = stream.attributes else {
                                merged.append((0, local * share))
                                continue
                            }
                            let weights = attributes[vertex].weights
                            let slots = attributes[vertex].jointIndices
                            var total: Float = 0
                            for k in 0..<4 where weights[k] > 0 && Int(slots[k]) < stream.joints.count { total += weights[k] }
                            for k in 0..<4 where weights[k] > 0 && Int(slots[k]) < stream.joints.count {
                                let value = local * (weights[k] / total * share)
                                if let i = merged.firstIndex(where: { $0.slot == Int(slots[k]) }) {
                                    merged[i].value += value
                                } else {
                                    merged.append((Int(slots[k]), value))
                                }
                            }
                        }
                        let first = out.influences.count
                        for (slot, value) in merged {
                            let key = PaletteKey(stream: extreme.mesh, slot: slot)
                            let index = paletteIndex[key] ?? {
                                out.palette.append(PaletteEntry(joint: stream.joints[slot], inverseBind: stream.inverseBinds[slot]))
                                paletteIndex[key] = out.palette.count - 1
                                return out.palette.count - 1
                            }()
                            out.influences.append(Influence(palette: index, weightedPosition: value))
                        }
                        out.pointRanges.append(first..<out.influences.count)
                    }
                    // Sections with too few points stay in the list and never validate, so the
                    // sections on either side of a gap are not bridged.
                    guard let carrier = carrier(for: plane) else { continue }
                    out.sections.append(Section(region: region, height: plane.height, center: plane.center,
                                                carrier: carrier, points: start..<out.pointRanges.count))
                }
            }
        }
    }
}
