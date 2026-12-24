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
    }

    private func torsoRadius(_ shells: [Shell]) throws -> Float? {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        for node in model.nodes where node.parent == nil { node.updateWorldTransform() }
        let humanoid = try XCTUnwrap(model.humanoid)
        let bones = [VRMHumanoidBone.spine, .chest, .upperChest].compactMap { humanoid.getBoneNode($0) }
        let bottom = model.nodes[bones[0]].worldPosition, top = model.nodes[try XCTUnwrap(bones.last)].worldPosition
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
                        + SIMD3(cos(angle), 0, sin(angle)) * shell.radius
                    vertex.joints = SIMD4(along < 0.5 ? 0 : UInt32(bones.count - 1), 0, 0, 0)
                    vertex.weights = [1, 0, 0, 0]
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
        guard case .capsule(_, let radius, _) = collider.shape else {
            XCTFail("Expected a capsule")
            return nil
        }
        return radius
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
