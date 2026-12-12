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

/// Contract of the non-atomic `VRMModel.edit(_:)`: writes made before a throw
/// stay in the model, and every revision they affect is published, so a
/// renderer never draws new material state through stale cached render items.
final class LegacyEditPublicationTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws { device = try EditorFixture.device() }

    func testThrowingMaterialMutationPublishesTheWritesItKept() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let before = RevisionSnapshot(model)

        XCTAssertThrowsError(try model.edit { editor in
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { material in
                material.alphaMode = .blend
                material.baseColorFactor = [1, 0, 0, 0.5]
                throw EditorFixture.InjectedFailure()
            }
        }) { XCTAssertTrue($0 is EditorFixture.InjectedFailure) }

        XCTAssertEqual(model.materials[EditorFixture.hairMaterial].alphaMode, .blend,
            "edit(_:) is documented as non-atomic: it hands out the live material and cannot roll it back")
        XCTAssertEqual(model.materialRevision, before.material + 1, "tint changed without a material revision")
        XCTAssertEqual(model.topologyRevision, before.topology + 1, "alpha mode changed without a topology revision")
    }

    func testFailingSecondEditStillPublishesBothEditsOnce() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let before = RevisionSnapshot(model)

        XCTAssertThrowsError(try model.edit { editor in
            editor.setTint([0, 1, 0, 1], forMaterialAt: EditorFixture.bodyMaterial)
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { material in
                material.doubleSided = true
                throw EditorFixture.InjectedFailure()
            }
        })

        XCTAssertEqual(model.materials[EditorFixture.bodyMaterial].baseColorFactor, [0, 1, 0, 1])
        XCTAssertEqual(model.materialRevision, before.material + 1)
        XCTAssertEqual(model.topologyRevision, before.topology + 1, "doubleSided changed without a topology revision")
    }

    @MainActor
    func testRendererRebuildsCachedItemsAfterAThrowingMaterialMutation() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        _ = try EditorFixture.render(renderer, device: device)

        try? model.edit { editor in
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { material in
                material.alphaMode = .blend
                throw EditorFixture.InjectedFailure()
            }
        }
        _ = try EditorFixture.render(renderer, device: device)

        let hair = try XCTUnwrap(renderer.cachedRenderItemSummary.first { $0.materialName == "Hair" })
        XCTAssertEqual(hair.effectiveAlphaMode, .blend, "the renderer kept drawing the pre-edit alpha mode")
    }

    func testUpdateVerticesSanitizesAgainstTheEditedMeshsOwnSkin() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let hair = model.meshes[EditorFixture.hairMesh].primitives[0]
        let vertices = hair.interleavedVertices()
        XCTAssertTrue(vertices.contains { $0.joints.max() == 2 }, "fixture must use the third hair joint")

        try model.edit { editor in
            try editor.updateVertices(vertices, meshIndex: EditorFixture.hairMesh, primitiveIndex: 0)
        }

        XCTAssertEqual(hair.interleavedVertices().map(\.joints), vertices.map(\.joints),
            "mesh 1 was sanitized against the two-joint skin of the node that draws mesh 0")
    }
}
