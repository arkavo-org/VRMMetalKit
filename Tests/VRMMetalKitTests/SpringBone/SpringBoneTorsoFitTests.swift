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

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// The fitted torso capsule describes the body, not the clothes over it (#577).
final class SpringBoneTorsoFitTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        self.device = device
    }

    private struct Shell {
        var radius: Float
        var material: String
        /// Part of the spine to upper chest span that the shell covers.
        var span: ClosedRange<Float> = 0...1
        var rings = 9
        var width: Float?
        var blended = false
    }

    private func torsoRadius(_ shells: [Shell]) throws -> Float? {
        try fit(shells)?.radius
    }

    private func fit(_ shells: [Shell]) throws -> (radius: Float, shift: Float)? {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        let humanoid = try XCTUnwrap(model.humanoid)
        let bones = [VRMHumanoidBone.spine, .chest, .upperChest].compactMap { humanoid.getBoneNode($0) }
        // VRMBuilder creates nodes with local translations but leaves them
        // unlinked. The two 15 cm segments must form a 30 cm torso.
        for (parent, child) in zip(bones, bones.dropFirst()) where model.nodes[child].parent == nil {
            model.nodes[child].parent = model.nodes[parent]
            model.nodes[parent].children.append(model.nodes[child])
        }
        for node in model.nodes where node.parent == nil { node.updateWorldTransform() }
        let bottom = model.nodes[bones[0]].worldPosition, top = model.nodes[try XCTUnwrap(bones.last)].worldPosition
        XCTAssertEqual(simd_distance(top, bottom), 0.30, accuracy: 0.0001)
        let skin = VRMSkin(name: "Body")
        skin.joints = bones.map { model.nodes[$0] }
        skin.inverseBindMatrices = skin.joints.map { simd_inverse($0.worldMatrix) }
        model.skins = [skin]

        let mesh = VRMMesh(name: "Merged")
        model.materials = []
        mesh.primitives = try shells.enumerated().map { index, shell in
            var vertices: [VRMVertex] = []
            for ring in 0..<shell.rings {
                let along = shell.span.lowerBound
                    + (shell.span.upperBound - shell.span.lowerBound) * Float(ring) / Float(shell.rings - 1)
                for step in 0..<16 {
                    let angle = Float(step) / 16 * 2 * .pi
                    var vertex = VRMVertex()
                    vertex.position = simd_mix(bottom, top, SIMD3(repeating: along))
                        + SIMD3(cos(angle) * (shell.width ?? shell.radius), 0, sin(angle) * shell.radius)
                    vertex.joints = SIMD4(along < 0.5 ? 0 : UInt32(bones.count - 1), 0, 0, 0)
                    vertex.weights = [1, 0, 0, 0]
                    if shell.blended {
                        vertex.joints = [0, 1, 0, 0]
                        vertex.weights = [0.5, 0.5, 0, 0]
                    }
                    vertices.append(vertex)
                }
            }
            let primitive = VRMPrimitive()
            primitive.uploadVertices(vertices, device: device)
            primitive.hasJoints = true
            primitive.hasWeights = true
            primitive.materialIndex = index
            let json = Data(#"{"name":"\#(shell.material)"}"#.utf8)
            model.materials.append(VRMMaterial(
                from: try JSONDecoder().decode(GLTFMaterial.self, from: json),
                textures: [], vrm0MaterialProperty: nil, vrmVersion: .v1_0))
            return primitive
        }
        model.meshes = [mesh]
        let node = VRMNode(index: model.nodes.count, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(name: "Body", translation: .zero))
        node.mesh = 0
        node.skin = 0
        model.nodes.append(node)

        guard let collider = SpringBoneBreastCollider.computeTorsoCollider(model: model).first else { return nil }
        guard case .capsule(let offset, let radius, let tail) = collider.shape else {
            XCTFail("Expected a capsule")
            return nil
        }
        let left = try XCTUnwrap(humanoid.getBoneNode(.leftUpperArm))
        let right = try XCTUnwrap(humanoid.getBoneNode(.rightUpperArm))
        let forward = simd_normalize(simd_cross(model.nodes[left].worldPosition - model.nodes[right].worldPosition, top - bottom))
        let spine = model.nodes[bones[0]].worldMatrix
        let delta = spine * SIMD4<Float>(offset, 0)
        let shift = simd_dot(forward, SIMD3(delta.x, delta.y, delta.z))
        let end = spine * SIMD4<Float>(tail, 1)
        XCTAssertEqual(simd_distance(SIMD3(end.x, end.y, end.z), top + shift * forward), 0, accuracy: 0.0001)
        return (radius, shift)
    }

    func testBroadTorsoPreservesFrontReachWithoutProjectingWidthBehindBack() throws {
        let shell = Shell(radius: 0.12, material: "Body_00_SKIN", width: 0.20)
        let fitted = try XCTUnwrap(try fit([shell]))
        XCTAssertEqual(fitted.radius + fitted.shift, 0.20, accuracy: 0.001)
        XCTAssertEqual(fitted.radius - fitted.shift, 0.129, accuracy: 0.001)
        let wider = try XCTUnwrap(try fit([Shell(radius: 0.12, material: "Skin", width: 0.22)]))
        XCTAssertEqual(wider.radius - wider.shift, fitted.radius - fitted.shift, accuracy: 0.001)
    }

    func testBlendedBackBoundsRearReachAndPartialSkinDoesNot() throws {
        let shirt = Shell(radius: 0.20, material: "Shirt")
        let skin = Shell(radius: 0.12, material: "Skin", blended: true)
        let fitWithSkin = try XCTUnwrap(try fit([shirt, skin]))
        XCTAssertEqual(fitWithSkin.radius - fitWithSkin.shift, 0.129, accuracy: 0.001)
        let partial = try XCTUnwrap(try fit([shirt, Shell(radius: 0.05, material: "Skin", span: 0.8...1)]))
        XCTAssertEqual(partial.shift, 0, accuracy: 0.0001)
    }

    func testNarrowingInsideTheSkeletalCapsuleKeepsLateralProtection() throws {
        let narrow = try XCTUnwrap(try fit([Shell(radius: 0.09, material: "Skin", width: 0.17)]))
        XCTAssertEqual(narrow.radius, 0.17, accuracy: 0.001)
        XCTAssertEqual(narrow.shift, 0, accuracy: 0.0001)
    }

    func testThickClothesBarelyChangeTheTorsoRadius() throws {
        let skin = Shell(radius: 0.10, material: "Body_00_SKIN")
        let bare = try XCTUnwrap(try torsoRadius([skin]))
        let robe = try XCTUnwrap(try torsoRadius([skin, Shell(radius: 0.13, material: "Robe", rings: 20)]))
        let sash = try XCTUnwrap(try torsoRadius([
            skin, Shell(radius: 0.13, material: "Robe", rings: 20), Shell(radius: 0.18, material: "Sash", rings: 40),
        ]))
        XCTAssertEqual(bare, 0.10, accuracy: 1e-3)
        XCTAssertGreaterThanOrEqual(robe, bare)
        XCTAssertLessThan(robe, bare + 0.010)
        XCTAssertEqual(sash, robe, accuracy: 1e-4, "More layers must not add more")
    }

    func testClothesWithoutSkinUnderThemStillGetACollider() throws {
        let fitted = try XCTUnwrap(try torsoRadius([Shell(radius: 0.10, material: "Robe")]))
        XCTAssertEqual(fitted, 0.10, accuracy: 1e-3)
        let puffy = try XCTUnwrap(try torsoRadius([Shell(radius: 0.40, material: "Robe")]))
        XCTAssertLessThan(puffy, 0.25, "Thick clothes must not decide the size alone")
        XCTAssertGreaterThan(puffy, 0.08)
    }

    func testSkinAtTheNecklineAloneDoesNotSizeTheTorso() throws {
        let radius = try XCTUnwrap(try torsoRadius([
            Shell(radius: 0.04, material: "Body_00_SKIN", span: 0.85...1),
            Shell(radius: 0.10, material: "Robe"),
        ]))
        XCTAssertEqual(radius, 0.10, accuracy: 1e-3)
    }
}
