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


import Metal
import simd
import XCTest
@testable import VRMMetalKit

/// Hands stay outside the avatar's own body, clothes and face (#588).
final class VRMHandClearanceTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        self.device = device
    }

    // MARK: - Rig

    private struct Build {
        var name = "adult"
        var scale: Float = 1
        /// Half the distance between the upper arm joints.
        var shoulder: Float = 0.10
        var headRadius: Float = 0.09
        var trunkRadius: Float = 0.12
        var spec: VRMSpecVersion = .v1_0

        static let adult = Build()
        static let chibi = Build(name: "chibi", scale: 0.55, shoulder: 0.07, headRadius: 0.16, trunkRadius: 0.10)

        static var all: [Build] {
            [adult, chibi].flatMap { build in
                [VRMSpecVersion.v1_0, .v0_0].map { spec in
                    var b = build
                    b.spec = spec
                    b.name += spec == .v1_0 ? " 1.0" : " 0.x"
                    return b
                }
            }
        }
    }

    private final class Rig {
        let build: Build
        let model: VRMModel
        /// Facing direction: VRM 1.0 avatars face +Z, VRM 0.x avatars face -Z.
        let front: Float

        init(build: Build, model: VRMModel, front: Float) {
            self.build = build
            self.model = model
            self.front = front
        }

        func node(_ bone: VRMHumanoidBone) -> VRMNode { model.nodes[model.humanoid!.getBoneNode(bone)!] }

        /// Poses the left arm so the wrist lands on `target` with the fingers pointing along `fingers`.
        func reachLeft(to target: SIMD3<Float>, fingers: SIMD3<Float>) {
            for bone in [VRMHumanoidBone.leftUpperArm, .leftLowerArm, .leftHand] { node(bone).resetToBindPose() }
            node(.leftUpperArm).updateWorldTransform()
            let upper = node(.leftUpperArm), lower = node(.leftLowerArm), hand = node(.leftHand)
            // Start slightly bent so the elbow has a side to fold to.
            lower.rotation = simd_quatf(angle: -0.4 * front, axis: [0, 1, 0])
            upper.updateWorldTransform()
            for _ in 0..<4 {
                let solved = TwoBoneIKSolver.solve(
                    rootPos: upper.worldPosition, midPos: lower.worldPosition, endPos: hand.worldPosition,
                    targetPos: target, poleVector: [0.6, -0.3, -0.7 * front],
                    rootWorldRotation: HandClearanceEnvelope.rotation(of: upper.worldMatrix)!,
                    midWorldRotation: HandClearanceEnvelope.rotation(of: lower.worldMatrix)!)!
                upper.rotation = simd_normalize(upper.rotation * solved.rootRotation)
                lower.rotation = simd_normalize(lower.rotation * solved.midRotation)
                upper.updateWorldTransform()
            }
            let bindFingers = SIMD3<Float>(front, 0, 0)
            let wanted = simd_quatf(from: bindFingers, to: simd_normalize(fingers))
            let parent = HandClearanceEnvelope.rotation(of: lower.worldMatrix)!
            hand.rotation = simd_normalize(parent.inverse * wanted)
            hand.updateWorldTransform()
        }

        var leftHandPoints: [SIMD3<Float>] {
            let bones: [VRMHumanoidBone] = [
                .leftHand, .leftThumbMetacarpal, .leftThumbProximal, .leftThumbDistal,
                .leftIndexProximal, .leftIndexIntermediate, .leftIndexDistal,
                .leftLittleProximal, .leftLittleIntermediate, .leftLittleDistal,
            ]
            return bones.map { node($0).worldPosition }
        }

        /// How far the deepest hand joint is inside an upright cylinder on the hips' axis.
        func depth(inRadius radius: Float, heights: ClosedRange<Float> = -10...10) -> Float {
            let axis = node(.hips).worldPosition
            return leftHandPoints.filter { heights.contains($0.y) }
                .map { max(0, radius - hypot($0.x - axis.x, $0.z - axis.z)) }.max() ?? 0
        }
    }

    private enum Garment {
        case none
        /// A stiff tube around the hips, `radius` wide.
        case skirt(radius: Float)
        /// The same tube hung from a SpringBone chain.
        case springSkirt(radius: Float)
        /// A narrow tail that sticks out behind the hips, on a SpringBone chain or fixed to the hips.
        case tail(onChain: Bool)
    }

    private func makeRig(_ build: Build = .adult, garment: Garment = .none) throws -> Rig {
        let s = build.scale
        let front: Float = build.spec == .v1_0 ? 1 : -1
        var nodes: [VRMNode] = []
        var bones: [VRMHumanoidBone: Int] = [:]

        @discardableResult
        func add(_ bone: VRMHumanoidBone?, _ name: String, _ offset: SIMD3<Float>, under parent: Int?) -> Int {
            let node = VRMNode(index: nodes.count, name: name, translation: offset)
            if let parent {
                node.parent = nodes[parent]
                nodes[parent].children.append(node)
            }
            nodes.append(node)
            if let bone { bones[bone] = node.index }
            return node.index
        }

        let hips = add(.hips, "hips", [0, 0.9 * s, 0], under: nil)
        let spine = add(.spine, "spine", [0, 0.10 * s, 0], under: hips)
        let chest = add(.chest, "chest", [0, 0.15 * s, 0], under: spine)
        let neck = add(.neck, "neck", [0, 0.22 * s, 0], under: chest)
        let head = add(.head, "head", [0, 0.06 * s, 0], under: neck)
        for left in [true, false] {
            // The avatar's left is +X when it faces +Z.
            let side: Float = left ? front : -front
            func b(_ l: VRMHumanoidBone, _ r: VRMHumanoidBone) -> VRMHumanoidBone { left ? l : r }
            let thigh = add(b(.leftUpperLeg, .rightUpperLeg), "thigh", [side * 0.07 * s, -0.05 * s, 0], under: hips)
            let shin = add(b(.leftLowerLeg, .rightLowerLeg), "shin", [0, -0.40 * s, 0], under: thigh)
            add(b(.leftFoot, .rightFoot), "foot", [0, -0.40 * s, 0], under: shin)
            let upper = add(b(.leftUpperArm, .rightUpperArm), "upperArm", [side * build.shoulder * s, 0.18 * s, 0], under: chest)
            let lower = add(b(.leftLowerArm, .rightLowerArm), "lowerArm", [side * 0.24 * s, 0, 0], under: upper)
            let hand = add(b(.leftHand, .rightHand), "hand", [side * 0.22 * s, 0, 0], under: lower)
            let fingers: [([VRMHumanoidBone], Float)] = [
                (left ? [.leftThumbMetacarpal, .leftThumbProximal, .leftThumbDistal]
                    : [.rightThumbMetacarpal, .rightThumbProximal, .rightThumbDistal], 0.035),
                (left ? [.leftIndexProximal, .leftIndexIntermediate, .leftIndexDistal]
                    : [.rightIndexProximal, .rightIndexIntermediate, .rightIndexDistal], 0.02),
                (left ? [.leftLittleProximal, .leftLittleIntermediate, .leftLittleDistal]
                    : [.rightLittleProximal, .rightLittleIntermediate, .rightLittleDistal], -0.02),
            ]
            for (chain, z) in fingers {
                var parent = add(chain[0], "finger", [side * 0.06 * s, 0, z * front * s], under: hand)
                parent = add(chain[1], "finger", [side * 0.03 * s, 0, 0], under: parent)
                add(chain[2], "finger", [side * 0.02 * s, 0, 0], under: parent)
            }
        }
        for node in nodes where node.parent == nil { node.updateWorldTransform() }

        var springBone: VRMSpringBone?
        func chain(_ offsets: [SIMD3<Float>]) -> [Int] {
            var parent = hips
            let joints = offsets.map { offset in
                parent = add(nil, "chain", offset, under: parent)
                return parent
            }
            var spring = VRMSpring(name: "chain")
            spring.joints = joints.map { VRMSpringJoint(node: $0) }
            var bone = springBone ?? VRMSpringBone()
            bone.springs.append(spring)
            springBone = bone
            return joints
        }

        var tubes: [Tube] = [
            Tube(material: "Body_SKIN", bottom: 0.80 * s, top: 1.33 * s, radius: build.trunkRadius * s, center: .zero,
                 joint: { y in y < 0.98 * s ? hips : (y < 1.12 * s ? spine : chest) }),
            Tube(material: "Face_SKIN", bottom: 1.38 * s, top: 1.38 * s + 2 * build.headRadius * s,
                 radius: build.headRadius * s, center: .zero, joint: { _ in head }),
            Tube(material: "Hair", bottom: 1.30 * s, top: 1.38 * s + 2.4 * build.headRadius * s,
                 radius: build.headRadius * s * 2, center: .zero, joint: { _ in head }),
        ]
        for thigh in [bones[.leftUpperLeg]!, bones[.rightUpperLeg]!] {
            tubes.append(Tube(material: "Body_SKIN", bottom: 0.45 * s, top: 0.85 * s, radius: 0.06 * s,
                              center: SIMD3(nodes[thigh].worldPosition.x, 0, 0), joint: { _ in thigh }))
        }
        switch garment {
        case .none: break
        case .skirt(let radius):
            tubes.append(Tube(material: "Skirt", bottom: 0.60 * s, top: 0.98 * s, radius: radius * s, center: .zero, joint: { _ in hips }))
        case .springSkirt(let radius):
            let joints = chain([[0, -0.02 * s, 0], [0, -0.2 * s, 0]])
            tubes.append(Tube(material: "Skirt", bottom: 0.60 * s, top: 0.98 * s, radius: radius * s, center: .zero, joint: { _ in joints[0] }))
        case .tail(let onChain):
            let joint = onChain ? chain([[0, 0, -0.1 * front * s], [0, 0, -0.5 * front * s]])[0] : hips
            tubes.append(Tube(material: "Tail", bottom: 0.82 * s, top: 0.98 * s, radius: 0.03 * s,
                              center: [0, 0, -0.2 * front * s], joint: { _ in joint }))
        }
        for node in nodes where node.parent == nil { node.updateWorldTransform() }

        let skin = VRMSkin(name: "Skin")
        skin.joints = nodes
        skin.inverseBindMatrices = nodes.map { simd_inverse($0.worldMatrix) }
        let mesh = VRMMesh(name: "Merged")
        var materials: [VRMMaterial] = []
        for tube in tubes {
            let primitive = try makePrimitive(tube)
            primitive.materialIndex = materials.count
            mesh.primitives.append(primitive)
            materials.append(VRMMaterial(
                from: try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"\#(tube.material)"}"#.utf8)),
                textures: [], vrm0MaterialProperty: nil, vrmVersion: build.spec))
        }
        nodes.append(VRMNode(index: nodes.count, name: "Body", mesh: 0, skin: 0))

        let humanoid = VRMHumanoid()
        humanoid.humanBones = bones.mapValues { VRMHumanoid.VRMHumanBone(node: $0) }
        let model = try VRMModel.make(
            specVersion: build.spec, meta: VRMMeta(licenseUrl: ""), humanoid: humanoid, nodes: nodes, meshes: [mesh],
            materials: materials, skins: [skin], springBone: springBone)
        return Rig(build: build, model: model, front: front)
    }

    private struct Tube {
        let material: String
        let bottom: Float
        let top: Float
        let radius: Float
        let center: SIMD3<Float>
        let joint: (Float) -> Int
    }

    /// Few, tall rings: slices must come from triangle edges, not just from vertices near them.
    private func makePrimitive(_ tube: Tube, rings: Int = 5, segments: Int = 32) throws -> VRMPrimitive {
        var vertices: [VRMVertex] = []
        var indices: [UInt16] = []
        for ring in 0..<rings {
            let y = tube.bottom + (tube.top - tube.bottom) * Float(ring) / Float(rings - 1)
            for segment in 0..<segments {
                let angle = Float(segment) / Float(segments) * 2 * .pi
                var vertex = VRMVertex()
                vertex.position = tube.center + [cos(angle) * tube.radius, y, sin(angle) * tube.radius]
                vertex.joints = SIMD4(UInt32(tube.joint(y)), 0, 0, 0)
                vertex.weights = [1, 0, 0, 0]
                vertices.append(vertex)
                guard ring + 1 < rings else { continue }
                let a = UInt16(ring * segments + segment), b = UInt16(ring * segments + (segment + 1) % segments)
                let c = a + UInt16(segments), d = b + UInt16(segments)
                indices += [a, c, b, b, c, d]
            }
        }
        let primitive = VRMPrimitive()
        primitive.uploadVertices(vertices, device: device)
        primitive.uploadIndices(indices, device: device)
        primitive.hasJoints = true
        primitive.hasWeights = true
        return primitive
    }

    private func controller(fingertipMargin: Float = 0) -> VRMHandClearanceController {
        VRMHandClearanceController(configuration: .init(fingertipMargin: fingertipMargin))
    }

    private let frame: Float = 1 / 60

    // MARK: - Moving out

    func testHandInsideTheTorsoMovesToItsSurfaceOnEveryBuildAndSpec() throws {
        for build in Build.all {
            let rig = try makeRig(build)
            let s = build.scale, radius = build.trunkRadius * s
            // Hand flat across the belly, wrist out to the left, fingers 4 cm deep.
            rig.reachLeft(to: [0.10 * s * rig.front, 1.08 * s, (radius - 0.04 * s) * rig.front], fingers: [-rig.front, 0, 0])
            XCTAssertGreaterThan(rig.depth(inRadius: radius), 0.03 * s, build.name)
            controller().apply(to: rig.model, deltaTime: frame)
            XCTAssertLessThan(rig.depth(inRadius: radius), 0.002 * s, build.name)
            let axis = rig.node(.hips).worldPosition
            let nearest = rig.leftHandPoints.map { hypot($0.x - axis.x, $0.z - axis.z) }.min()!
            XCTAssertLessThan(nearest, radius + 0.004 * s, "\(build.name): contact, not clearance")
        }
    }

    func testHandInsideTheFaceMovesOutAndHairIsIgnored() throws {
        for build in Build.all {
            let rig = try makeRig(build)
            let s = build.scale, radius = build.headRadius * s
            let y = 1.38 * s + build.headRadius * s
            rig.reachLeft(to: [0.02 * s * rig.front, y - 0.04 * s, (radius + 0.03 * s) * rig.front], fingers: [0, 0.2, -rig.front])
            let before = rig.depth(inRadius: radius)
            XCTAssertGreaterThan(before, 0.02 * s, build.name)
            let sut = controller()
            sut.apply(to: rig.model, deltaTime: frame)
            XCTAssertLessThan(rig.depth(inRadius: radius), 0.002 * s, build.name)
            // The hair tube is twice as wide as the face.
            XCTAssertLessThan(simd_length(sut.leftCorrection), before + 0.02 * s, build.name)
        }
    }

    func testHandAlreadyClearIsNotTouched() throws {
        for build in Build.all {
            let rig = try makeRig(build, garment: .skirt(radius: 0.16))
            let s = build.scale
            rig.reachLeft(to: [0.30 * s * rig.front, 0.95 * s, 0.05 * s], fingers: [0, -1, 0])
            let before = rig.model.nodes.map { ($0.rotation.vector, $0.worldMatrix) }
            let sut = controller(fingertipMargin: 0.003)
            for _ in 0..<5 { sut.apply(to: rig.model, deltaTime: frame) }
            for (node, old) in zip(rig.model.nodes, before) {
                XCTAssertEqual(node.rotation.vector, old.0, build.name)
                XCTAssertEqual(node.worldMatrix, old.1, build.name)
            }
            XCTAssertEqual(sut.leftCorrection, .zero)
            XCTAssertEqual(sut.rightCorrection, .zero)
        }
    }

    func testHandKeepsItsAngleAndMovesHorizontally() throws {
        let rig = try makeRig()
        rig.reachLeft(to: [0.10, 1.08, 0.08], fingers: [-1, 0, 0])
        let hand = rig.node(.leftHand)
        let rotation = HandClearanceEnvelope.rotation(of: hand.worldMatrix)!
        let position = hand.worldPosition
        controller().apply(to: rig.model, deltaTime: frame)
        let after = HandClearanceEnvelope.rotation(of: hand.worldMatrix)!
        XCTAssertGreaterThan(abs(simd_dot(rotation.vector, after.vector)), 0.99999)
        XCTAssertGreaterThan(simd_distance(hand.worldPosition, position), 0.01)
        XCTAssertEqual(hand.worldPosition.y, position.y, accuracy: 0.001)
    }

    func testStraightArmLiftsTheHandToReachTheSurface() throws {
        let rig = try makeRig(garment: .skirt(radius: 0.17))
        let shoulder = rig.node(.leftUpperArm).worldPosition
        rig.reachLeft(to: shoulder + SIMD3(0.03, -0.4585, 0), fingers: [0, -1, 0])
        XCTAssertGreaterThan(rig.depth(inRadius: 0.17, heights: 0.60...0.98), 0.02)
        controller().apply(to: rig.model, deltaTime: frame)
        XCTAssertLessThan(rig.depth(inRadius: 0.17, heights: 0.60...0.98), 0.003)
    }

    func testRootTransformAndScaleDoNotChangeTheResult() throws {
        let plain = try makeRig(), moved = try makeRig()
        plain.reachLeft(to: [0.10, 1.08, 0.08], fingers: [-1, 0, 0])
        moved.reachLeft(to: [0.10, 1.08, 0.08], fingers: [-1, 0, 0])
        let hips = moved.node(.hips)
        let turn = simd_quatf(angle: 1.1, axis: [0, 1, 0])
        hips.scale = SIMD3(repeating: 0.25)
        hips.rotation = turn
        hips.translation = [3, 0.2, -2]
        hips.updateWorldTransform()
        let a = controller(), b = controller()
        a.apply(to: plain.model, deltaTime: frame)
        b.apply(to: moved.model, deltaTime: frame)
        XCTAssertGreaterThan(simd_length(a.leftCorrection), 0.01)
        XCTAssertLessThan(simd_distance(turn.act(a.leftCorrection) * 0.25, b.leftCorrection), 0.001)
    }

    // MARK: - Clothes

    func testSkirtCountsAndFollowsItsBones() throws {
        for garment in [Garment.skirt(radius: 0.18), .springSkirt(radius: 0.18)] {
            let rig = try makeRig(garment: garment)
            rig.reachLeft(to: [0.15, 0.93, 0.02], fingers: [0, -1, 0])
            let sut = controller()
            sut.apply(to: rig.model, deltaTime: frame)
            XCTAssertLessThan(rig.depth(inRadius: 0.18, heights: 0.6...0.98), 0.002)
            XCTAssertGreaterThan(simd_length(sut.leftCorrection), 0.02)
        }
        // Cloth physics carries the skirt 10 cm away from the hand: only the body is left there.
        let rig = try makeRig(garment: .springSkirt(radius: 0.18))
        let chain = try XCTUnwrap(rig.model.springBone?.springs.first?.joints.first?.node)
        rig.model.nodes[chain].translation.x -= 0.10
        rig.model.nodes[chain].updateWorldTransform()
        rig.reachLeft(to: [0.15, 0.93, 0.02], fingers: [0, -1, 0])
        let sut = controller()
        sut.apply(to: rig.model, deltaTime: frame)
        XCTAssertLessThan(simd_length(sut.leftCorrection), 0.005)
    }

    func testTailIsNotBody() throws {
        for build in [Build.adult, .chibi] {
            for (garment, isBody) in [(Garment.none, false), (.tail(onChain: true), false), (.tail(onChain: false), true)] {
                let rig = try makeRig(build, garment: garment)
                let s = build.scale
                // Behind the hips, level with the tail and clear of the body.
                rig.reachLeft(to: [0.06 * s, 0.93 * s, -(build.trunkRadius + 0.045) * s], fingers: [-1, -0.2, 0])
                let sut = controller()
                sut.apply(to: rig.model, deltaTime: frame)
                if isBody {
                    XCTAssertGreaterThan(simd_length(sut.leftCorrection), 0.01 * s, build.name)
                } else {
                    XCTAssertEqual(sut.leftCorrection, .zero, "\(build.name) \(garment)")
                }
            }
        }
    }

    func testHidingAndMaskingClothesRefreshesTheOutline() throws {
        let rig = try makeRig(garment: .skirt(radius: 0.18))
        let skirt = try XCTUnwrap(rig.model.meshes[0].primitives.last)
        rig.reachLeft(to: [0.15, 0.93, 0.02], fingers: [0, -1, 0])
        func correction(_ sut: VRMHandClearanceController) -> Float {
            sut.reset()
            sut.apply(to: rig.model, deltaTime: frame)
            return simd_length(sut.leftCorrection)
        }
        let sut = controller()
        XCTAssertGreaterThan(correction(sut), 0.02)
        skirt.isHidden = true
        XCTAssertLessThan(correction(sut), 0.001, "hidden without a revision bump")
        skirt.isHidden = false
        XCTAssertGreaterThan(correction(sut), 0.02)
        rig.model.setBodyMask(id: "test", hiddenVertices: Set(0..<skirt.vertexCount), meshIndex: 0,
                              primitiveIndex: rig.model.meshes[0].primitives.count - 1)
        XCTAssertLessThan(correction(sut), 0.001, "masked")
        rig.model.removeBodyMask(id: "test")
        XCTAssertGreaterThan(correction(sut), 0.02)
    }

    func testAttachedCosmeticCountsUntilHiddenOrDetached() throws {
        let rig = try makeRig()
        let belt = VRMMesh(name: "Belt")
        belt.primitives = [try makePrimitive(Tube(
            material: "Belt", bottom: -0.15, top: 0.08, radius: 0.18, center: .zero, joint: { _ in 0 }))]
        belt.primitives[0].hasJoints = false
        belt.primitives[0].hasWeights = false
        let asset = VRMCosmeticAsset(
            name: "Belt", specVersion: .v1_0, nodes: [VRMNode(index: 0, name: "Belt", mesh: 0)], meshes: [belt],
            materials: [], textures: [], skins: [], rootNodeIndices: [0], humanoid: nil, springBone: nil,
            faceLandmarks: nil, pbrFallbackMaterialIndices: [], estimatedBufferBytes: 0)
        rig.reachLeft(to: [0.15, 0.93, 0.02], fingers: [0, -1, 0])
        func correction(_ sut: VRMHandClearanceController) -> Float {
            sut.reset()
            sut.apply(to: rig.model, deltaTime: frame)
            return simd_length(sut.leftCorrection)
        }
        let sut = controller()
        XCTAssertLessThan(correction(sut), 0.001)
        let handle = try rig.model.attach(asset, to: .hips)
        XCTAssertGreaterThan(correction(sut), 0.02)
        rig.model.setHidden(true, for: handle)
        XCTAssertLessThan(correction(sut), 0.001)
        rig.model.setHidden(false, for: handle)
        XCTAssertGreaterThan(correction(sut), 0.02)
        rig.model.detach(handle)
        XCTAssertLessThan(correction(sut), 0.001)
    }

    func testGeometryHiddenAtTheFirstCallCountsOnceShown() throws {
        let rig = try makeRig()
        let body = try XCTUnwrap(rig.model.nodes.last)
        let belt = VRMMesh(name: "Belt")
        belt.primitives = [try makePrimitive(Tube(
            material: "Belt", bottom: -0.15, top: 0.08, radius: 0.18, center: .zero, joint: { _ in 0 }))]
        belt.primitives[0].hasJoints = false
        belt.primitives[0].hasWeights = false
        let handle = try rig.model.attach(VRMCosmeticAsset(
            name: "Belt", specVersion: .v1_0, nodes: [VRMNode(index: 0, name: "Belt", mesh: 0)], meshes: [belt],
            materials: [], textures: [], skins: [], rootNodeIndices: [0], humanoid: nil, springBone: nil,
            faceLandmarks: nil, pbrFallbackMaterialIndices: [], estimatedBufferBytes: 0), to: .hips)
        let pivot = try XCTUnwrap(rig.model.attachments.first { $0.handle == handle }).pivotNode
        func correction(_ sut: VRMHandClearanceController) -> Float {
            sut.reset()
            sut.apply(to: rig.model, deltaTime: frame)
            return simd_length(sut.leftCorrection)
        }

        // These flags are set on the nodes, so no model revision changes.
        body.isHidden = true
        pivot.isHidden = true
        let sut = controller()
        rig.reachLeft(to: [0.10, 1.08, 0.08], fingers: [-1, 0, 0])
        XCTAssertEqual(correction(sut), 0)
        body.isHidden = false
        XCTAssertGreaterThan(correction(sut), 0.01, "body shown")

        rig.reachLeft(to: [0.15, 0.93, 0.02], fingers: [0, -1, 0])
        XCTAssertLessThan(correction(sut), 0.001)
        pivot.isHidden = false
        XCTAssertGreaterThan(correction(sut), 0.02, "attachment pivot shown")
    }

    // MARK: - Over time

    func testStaticPoseDoesNotDriftAndTheAnimatedPoseComesBack() throws {
        let rig = try makeRig()
        rig.reachLeft(to: [0.10, 1.08, 0.08], fingers: [-1, 0, 0])
        let arm = [VRMHumanoidBone.leftUpperArm, .leftLowerArm, .leftHand].map(rig.node)
        let animated = arm.map(\.rotation.vector)
        let sut = controller()
        sut.apply(to: rig.model, deltaTime: frame)
        let first = rig.node(.leftHand).worldPosition
        for _ in 0..<120 { sut.apply(to: rig.model, deltaTime: frame) }
        XCTAssertLessThan(simd_distance(rig.node(.leftHand).worldPosition, first), 0.0005)

        sut.isEnabled = false
        sut.apply(to: rig.model, deltaTime: frame)
        XCTAssertGreaterThan(simd_length(sut.leftCorrection), 0.01, "eases out instead of snapping")
        for _ in 0..<120 { sut.apply(to: rig.model, deltaTime: frame) }
        XCTAssertEqual(sut.leftCorrection, .zero)
        XCTAssertEqual(arm.map(\.rotation.vector), animated)
    }

    func testCorrectionEasesInAndSnapsAfterReset() throws {
        let rig = try makeRig()
        let sut = controller()
        rig.reachLeft(to: [0.35, 1.08, 0.08], fingers: [-1, 0, 0])
        sut.apply(to: rig.model, deltaTime: frame)
        XCTAssertEqual(sut.leftCorrection, .zero)
        rig.reachLeft(to: [0.10, 1.08, 0.08], fingers: [-1, 0, 0])
        sut.apply(to: rig.model, deltaTime: frame)
        let eased = simd_length(sut.leftCorrection)
        sut.reset()
        sut.apply(to: rig.model, deltaTime: frame)
        let full = simd_length(sut.leftCorrection)
        XCTAssertGreaterThan(eased, 0)
        XCTAssertLessThan(eased, full * 0.7)
    }

    func testStrayVertexFarAwayDoesNotTrapOrMoveClearHands() throws {
        let rig = try makeRig()
        for primitive in rig.model.meshes[0].primitives {
            let positions = try XCTUnwrap(primitive.vertexBuffer).contents()
                .bindMemory(to: VRMPositionVertex.self, capacity: primitive.vertexCount)
            positions[0].position = [0, 1e30, 0]
            positions[1].position = [0, -1e30, 0]
        }
        rig.reachLeft(to: [0.30, 0.95, 0.05], fingers: [0, -1, 0])
        let sut = controller()
        sut.apply(to: rig.model, deltaTime: frame)
        XCTAssertEqual(sut.leftCorrection, .zero)
    }

    func testModelWithoutArmsOrMeshIsLeftAlone() throws {
        let model = try VRMModel.make(meta: VRMMeta(licenseUrl: ""), humanoid: VRMHumanoid(), nodes: [VRMNode(index: 0)])
        let sut = VRMHandClearanceController()
        sut.apply(to: model, deltaTime: frame)
        XCTAssertEqual(sut.leftCorrection, .zero)
    }
}
