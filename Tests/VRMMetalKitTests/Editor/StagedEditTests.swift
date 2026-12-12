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

/// Contract of `stageEdit(_:)` / `editAtomically(_:)`: the whole update reaches the live
/// model in one publication, or none of it does.
final class StagedEditTests: XCTestCase {
    private var device: MTLDevice!

    override func setUpWithError() throws { device = try EditorFixture.device() }

    // MARK: - All or nothing

    @MainActor
    func testThrowingClosureLeavesModelRevisionsAndFrameUntouched() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let revisions = RevisionSnapshot(model)
        let content = ModelContent(model)
        let frame = try EditorFixture.render(renderer, device: device)

        XCTAssertThrowsError(try model.editAtomically { editor in
            editor.setTint([0, 1, 0, 1], forMaterialAt: EditorFixture.bodyMaterial)
            editor.setNodeHidden(true, at: EditorFixture.NodeIndex.hairMesh)
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { material in
                material.alphaMode = .blend
                material.baseColorFactor = [1, 0, 0, 0.5]
                throw EditorFixture.InjectedFailure()
            }
        }) { XCTAssertTrue($0 is EditorFixture.InjectedFailure) }

        XCTAssertEqual(RevisionSnapshot(model), revisions)
        XCTAssertEqual(ModelContent(model), content)
        XCTAssertEqual(try EditorFixture.render(renderer, device: device), frame)
    }

    func testEveryInvalidValueIsRejectedBeforePublication() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let revisions = RevisionSnapshot(model)
        let content = ModelContent(model)
        let cases: [(String, (VRMModelEditor) throws -> Void)] = [
            ("NaN tint", { $0.setTint([.nan, 0, 0, 1], forMaterialAt: 0) }),
            ("alpha above one", { $0.setTint([0, 0, 0, 2], forMaterialAt: 0) }),
            ("infinite MToon value", { try $0.mutateMaterial(at: 0) { $0.mtoon?.shadingShiftFactor = .infinity } }),
            ("negative outline", { try $0.mutateMaterial(at: 0) { $0.mtoon?.outlineWidthFactor = -1 } }),
            ("zero bind scale", { $0.updateNodeBindPose(at: 1, scale: .zero) }),
            ("NaN inverse bind", {
                var matrices = $0.model.skins[0].inverseBindMatrices
                matrices[0][3][0] = .nan
                try $0.updateSkinInverseBindMatrices(matrices, skinIndex: 0)
            }),
            ("inverse bind count", { try $0.updateSkinInverseBindMatrices([], skinIndex: 0) }),
            ("spring joint out of range", {
                var spring = EditorFixture.hairSpring()
                spring.springs[0].joints[2].node = 99
                try $0.replaceSpringBone(spring, augmentColliders: false)
            }),
        ]
        for (label, body) in cases {
            XCTAssertThrowsError(try model.editAtomically(body), label)
            XCTAssertEqual(RevisionSnapshot(model), revisions, label)
            XCTAssertEqual(ModelContent(model), content, label)
        }
    }

    func testStructuralAdditionIsRefused() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let revisions = RevisionSnapshot(model)
        XCTAssertThrowsError(try model.editAtomically { editor in
            _ = editor.addTexture(VRMTexture(name: "new"))
        }) { error in
            guard case VRMStagedEditError.unsupported = error else { return XCTFail("\(error)") }
        }
        XCTAssertEqual(model.textures.count, 2)
        XCTAssertEqual(RevisionSnapshot(model), revisions)
    }

    // MARK: - Publication

    @MainActor
    func testCommitPublishesEachAffectedRevisionOnceAndDrawsTheResult() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let before = try EditorFixture.render(renderer, device: device)
        var expected = RevisionSnapshot(model)

        try model.editAtomically { editor in
            editor.setTint([0, 1, 0, 1], forMaterialAt: EditorFixture.hairMaterial)
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { $0.doubleSided = true }
            editor.setTint([0, 0.9, 0, 1], forMaterialAt: EditorFixture.bodyMaterial)
        }

        expected.material += 1
        expected.topology += 1
        XCTAssertEqual(RevisionSnapshot(model), expected)
        let after = try EditorFixture.render(renderer, device: device)
        XCTAssertNotEqual(before, after)
        let body = EditorFixture.pixel(after, 64, 100)
        XCTAssertGreaterThan(body.y, body.x)
        XCTAssertGreaterThan(body.y, body.z)
    }

    func testCommitKeepsObjectIdentityAndUntouchedBuffers() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let material = model.materials[EditorFixture.hairMaterial]
        let mtoon = try XCTUnwrap(material.mtoon)
        let texture = try XCTUnwrap(material.baseColorTexture)
        let buffers = BufferIdentities(model)

        try model.editAtomically { editor in
            editor.setTint([0, 1, 0, 1], forMaterialAt: EditorFixture.hairMaterial)
        }

        XCTAssertTrue(model.materials[EditorFixture.hairMaterial] === material)
        XCTAssertTrue(material.mtoon === mtoon)
        XCTAssertTrue(material.baseColorTexture === texture, "a staging texture wrapper leaked into the live model")
        XCTAssertEqual(BufferIdentities(model), buffers, "a tint must not replace geometry buffers")
        XCTAssertEqual(material.baseColorFactor, [0, 1, 0, 1])
    }

    func testTextureReplacementReachesMaterialsThroughTheLiveWrapper() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let wrapper = model.textures[1]
        let old = wrapper.mtlTexture

        try model.editAtomically { editor in
            try editor.replaceTexture(
                at: 1, rgba8Data: EditorFixture.rgba([0, 0, 255, 255]), width: 4, height: 4)
        }

        XCTAssertTrue(model.textures[1] === wrapper)
        XCTAssertFalse(wrapper.mtlTexture === old)
        XCTAssertTrue(model.materials[EditorFixture.hairMaterial].baseColorTexture === wrapper)
    }

    @MainActor
    func testRepeatedVertexEditsDoNotAccumulateStreams() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        var config = RendererConfig(synchronousSpringBone: true)
        config.enableComputePreSkinning = true
        let renderer = EditorFixture.makeRenderer(model, device: device, config: config)
        _ = try EditorFixture.render(renderer, device: device)
        let baseline = renderer.cachedPreSkinStreamCount
        XCTAssertEqual(baseline, 2, "both skinned primitives must be pre-skinned for this test to mean anything")
        let vertices = model.meshes[EditorFixture.hairMesh].primitives[0].interleavedVertices()
        for _ in 0..<12 {
            try model.editAtomically {
                try $0.updateVertices(vertices, meshIndex: EditorFixture.hairMesh, primitiveIndex: 0)
            }
            _ = try EditorFixture.render(renderer, device: device)
        }
        XCTAssertEqual(renderer.cachedPreSkinStreamCount, baseline)
    }

    // MARK: - Ordering

    func testOlderStagedEditCannotOverwriteANewerOne() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let older = try model.stageEdit { $0.setTint([1, 0, 0, 1], forMaterialAt: EditorFixture.hairMaterial) }
        let newer = try model.stageEdit { $0.setTint([0, 1, 0, 1], forMaterialAt: EditorFixture.hairMaterial) }
        try newer.commit()
        let revisions = RevisionSnapshot(model)

        XCTAssertThrowsError(try older.commit()) { error in
            guard case VRMStagedEditError.stale = error else { return XCTFail("\(error)") }
        }
        XCTAssertEqual(model.materials[EditorFixture.hairMaterial].baseColorFactor, [0, 1, 0, 1])
        XCTAssertEqual(RevisionSnapshot(model), revisions)
        XCTAssertThrowsError(try newer.commit()) { XCTAssertEqual($0 as? VRMStagedEditError, .alreadyCommitted) }
    }

    func testUnrelatedStagedEditsCommute() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let tint = try model.stageEdit { $0.setTint([1, 0, 0, 1], forMaterialAt: EditorFixture.hairMaterial) }
        try model.editAtomically { $0.setNodeHidden(true, at: EditorFixture.NodeIndex.bodyMesh) }
        XCTAssertNoThrow(try tint.commit())
        XCTAssertTrue(model.nodes[EditorFixture.NodeIndex.bodyMesh].isHidden)
        XCTAssertEqual(model.materials[EditorFixture.hairMaterial].baseColorFactor, [1, 0, 0, 1])
    }

    // MARK: - Frames in flight

    @MainActor
    func testFrameEncodedBeforeAnEditDrawsTheOldState() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let reference = try EditorFixture.render(renderer, device: device)

        let target = try EditorRenderTarget(device: device, size: 128)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.drawOffscreen(
            to: target.color, depth: target.depth, commandBuffer: commandBuffer,
            renderPassDescriptor: target.passDescriptor)

        let moved = model.meshes[EditorFixture.hairMesh].primitives[0].interleavedVertices().map { vertex -> VRMVertex in
            var vertex = vertex
            vertex.position.x += 0.3
            return vertex
        }
        try model.editAtomically { editor in
            editor.setTint([0, 1, 0, 1], forMaterialAt: EditorFixture.bodyMaterial)
            try editor.replaceTexture(
                at: 1, rgba8Data: EditorFixture.rgba([0, 0, 255, 255]), width: 4, height: 4)
            try editor.updateVertices(moved, meshIndex: EditorFixture.hairMesh, primitiveIndex: 0)
        }

        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)
        XCTAssertEqual(target.bytes(), reference, "an edit reached a frame that was already encoded")
        XCTAssertNotEqual(try EditorFixture.render(renderer, device: device), reference)
    }

    // MARK: - Isolation

    @MainActor
    func testEditsInOneInstanceNeverReachTheSourceOrASecondPreview() throws {
        let hairMesh = EditorFixture.hairMesh
        let edits: [(String, (VRMModelEditor) throws -> Void)] = [
            ("tint", { $0.setTint([0, 1, 0, 1], forMaterialAt: 1) }),
            ("pipeline state", { try $0.mutateMaterial(at: 1) { $0.alphaMode = .blend; $0.baseColorFactor.w = 0.3 } }),
            ("texture", { try $0.replaceTexture(at: 1, rgba8Data: EditorFixture.rgba([0, 0, 255, 255]), width: 4, height: 4) }),
            ("visibility", { $0.setNodeHidden(true, at: EditorFixture.NodeIndex.hairMesh) }),
            ("vertices", { editor in
                let moved = editor.model.meshes[hairMesh].primitives[0].interleavedVertices().map { vertex -> VRMVertex in
                    var vertex = vertex
                    vertex.position.x += 0.3
                    vertex.joints = [9, 9, 9, 9]
                    return vertex
                }
                try editor.updateVertices(moved, meshIndex: hairMesh, primitiveIndex: 0)
            }),
            ("bind pose", { $0.updateNodeBindPose(at: EditorFixture.NodeIndex.head, translation: [0.2, 0.5, 0]) }),
            ("inverse bind", { editor in
                let shifted = editor.model.skins[1].inverseBindMatrices.map { matrix -> float4x4 in
                    var matrix = matrix
                    matrix[3].x += 0.2
                    return matrix
                }
                try editor.updateSkinInverseBindMatrices(shifted, skinIndex: 1)
            }),
            ("spring", { try $0.replaceSpringBone(EditorFixture.hairSpring(stiffness: 0.1), augmentColliders: false) }),
        ]
        for atomic in [true, false] {
            for (label, edit) in edits {
                let name = "\(label), \(atomic ? "staged" : "legacy")"
                let source = try EditorFixture.makeAvatar(device: device)
                let asset = VRMAsset(blueprintModel: source, device: device)
                let first = try asset.makeInstance().runtimeModel
                let second = try asset.makeInstance().runtimeModel
                let secondRenderer = EditorFixture.makeRenderer(second, device: device)
                let frame = try EditorFixture.render(secondRenderer, device: device)
                let sourceContent = ModelContent(source), secondContent = ModelContent(second)
                let sourceRevisions = RevisionSnapshot(source), secondRevisions = RevisionSnapshot(second)
                let firstContent = ModelContent(first)

                if atomic { try first.editAtomically(edit) } else { try first.edit(edit) }

                XCTAssertNotEqual(ModelContent(first), firstContent, "\(name): the edit did nothing")
                XCTAssertEqual(ModelContent(source), sourceContent, "\(name) reached the source model")
                XCTAssertEqual(ModelContent(second), secondContent, "\(name) reached the second preview")
                XCTAssertEqual(RevisionSnapshot(source), sourceRevisions, name)
                XCTAssertEqual(RevisionSnapshot(second), secondRevisions, name)
                secondRenderer.resetPhysics()
                XCTAssertEqual(try EditorFixture.render(secondRenderer, device: device), frame,
                    "\(name) changed the second preview's pixels")
            }
        }
    }

    // MARK: - Rig and physics

    func testBindPoseEditKeepsTheCurrentPose() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let head = model.nodes[EditorFixture.NodeIndex.head]
        let turn = simd_quatf(angle: 0.5, axis: [0, 1, 0])
        head.rotation = turn
        head.translation += [0, 0.01, 0]
        head.updateLocalMatrix()
        model.updateNodeTransforms()

        try model.editAtomically { $0.updateNodeBindPose(at: EditorFixture.NodeIndex.head, translation: [0, 0.6, 0]) }

        XCTAssertEqual(simd_distance(head.translation, [0, 0.61, 0]), 0, accuracy: 1e-6)
        XCTAssertEqual(head.rotation.angle, turn.angle, accuracy: 1e-5)
        XCTAssertEqual(head.worldPosition.y, 1.51, accuracy: 1e-5)
        XCTAssertEqual(
            model.nodes[EditorFixture.NodeIndex.hair0].worldPosition.y, 1.61, accuracy: 1e-5,
            "children of the edited bone kept their old world transform")
    }

    func testFailedSpringReplacementDoesNotDisturbLiveStrands() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let revisions = RevisionSnapshot(model)
        let buffers = model.springBoneBuffers
        var limits = VRMLoaderLimits.default
        limits.maxSpringBones = 1
        for atomic in [true, false] {
            let edit: (VRMModelEditor) throws -> Void = {
                try $0.replaceSpringBone(EditorFixture.hairSpring(), augmentColliders: false, limits: limits)
            }
            XCTAssertThrowsError(atomic ? try { _ = try model.editAtomically(edit) }() : try model.edit(edit))
            XCTAssertEqual(RevisionSnapshot(model), revisions)
            XCTAssertTrue(model.springBoneBuffers === buffers)
        }
    }

    @MainActor
    func testBindPoseEditRestartsTheChainsBelowIt() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        for _ in 0..<30 { _ = try EditorFixture.render(renderer, device: device) }

        try model.editAtomically { editor in
            editor.updateNodeBindPose(at: EditorFixture.NodeIndex.head, translation: [0.05, 0.5, 0])
        }
        _ = try EditorFixture.render(renderer, device: device)

        let root = model.nodes[EditorFixture.NodeIndex.hair0].worldPosition
        let tip = model.nodes[EditorFixture.NodeIndex.hair2].worldPosition
        XCTAssertTrue(tip.x.isFinite && tip.y.isFinite && tip.z.isFinite)
        XCTAssertEqual(tip.x, root.x, accuracy: 0.005, "the strand kept positions simulated for the old head position")
    }

    @MainActor
    func testSpringEditBeforeTheFirstFrameCompletesKeepsTheStrandsInPlace() throws {
        for atomic in [true, false] {
            let model = try EditorFixture.makeAvatar(device: device)
            let renderer = EditorFixture.makeRenderer(model, device: device, config: RendererConfig())
            let queue = try XCTUnwrap(device.makeCommandQueue())
            var pending: [MTLCommandBuffer] = []
            func encodeFrame() throws {
                let target = try EditorRenderTarget(device: device, size: 64)
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                renderer.drawOffscreen(
                    to: target.color, depth: target.depth, commandBuffer: commandBuffer,
                    renderPassDescriptor: target.passDescriptor)
                pending.append(commandBuffer)
            }

            try encodeFrame()
            let edit: (VRMModelEditor) throws -> Void = {
                try $0.replaceSpringBone(EditorFixture.hairSpring(stiffness: 0.6), augmentColliders: false)
            }
            if atomic { try model.editAtomically(edit) } else { try model.edit(edit) }
            try encodeFrame()

            let buffers = try XCTUnwrap(model.springBoneBuffers)
            let positions = try XCTUnwrap(buffers.bonePosCurr).contents()
                .bindMemory(to: SIMD3<Float>.self, capacity: buffers.numBones)
            for bone in 0..<buffers.numBones {
                XCTAssertGreaterThan(positions[bone].y, 1, "bone \(bone) restarted at the origin (staged: \(atomic))")
            }
            pending.forEach { $0.commit() }
            pending.last?.waitUntilCompleted()
        }
    }

    @MainActor
    func testMarkedSpringMutationKeepsSolverSettingsAndMotion() throws {
        @MainActor func swinging() throws -> (VRMModel, VRMRenderer) {
            let model = try EditorFixture.makeAvatar(device: device)
            model.springBoneGlobalParams?.gravity = [0.5, -3, 0]
            let renderer = EditorFixture.makeRenderer(model, device: device)
            for _ in 0..<30 { _ = try EditorFixture.render(renderer, device: device) }
            model.nodes[EditorFixture.NodeIndex.head].rotation = simd_quatf(angle: 0.9, axis: [0, 0, 1])
            model.updateNodeTransforms()
            for _ in 0..<3 { _ = try EditorFixture.render(renderer, device: device) }
            return (model, renderer)
        }
        let (edited, editedRenderer) = try swinging()
        let (control, controlRenderer) = try swinging()
        let before = control.nodes[EditorFixture.NodeIndex.hair2].worldPosition

        try edited.editAtomically { editor in
            editor.model.springBone?.springs[0].joints[0].dragForce += 0.01
            editor.markPhysicsModified()
        }
        XCTAssertNotNil(edited.springBoneBuffers)
        XCTAssertEqual(edited.springBoneGlobalParams?.gravity, [0.5, -3, 0])

        _ = try EditorFixture.render(editedRenderer, device: device)
        _ = try EditorFixture.render(controlRenderer, device: device)
        let expected = control.nodes[EditorFixture.NodeIndex.hair2].worldPosition
        XCTAssertGreaterThan(simd_distance(expected, before), 0.01, "the strand is in motion")
        XCTAssertLessThan(simd_distance(edited.nodes[EditorFixture.NodeIndex.hair2].worldPosition, expected), 0.002)
        XCTAssertEqual(edited.springBoneGlobalParams?.gravity, [0.5, -3, 0])
    }

    /// The buffers kept for a longer chain are too small until the solver rebuilds them.
    func testLoadingAfterAChainGrewRebuildsTheBuffers() throws {
        for atomic in [true, false] {
            let model = try EditorFixture.makeAvatar(device: device)
            let grow: (VRMModelEditor) throws -> Void = { editor in
                let joints = try XCTUnwrap(editor.model.springBone?.springs[0].joints)
                var extra = VRMSpring(name: "Copy")
                extra.joints = joints
                editor.model.springBone?.springs.append(contentsOf: Array(repeating: extra, count: 8))
                editor.markPhysicsModified()
            }
            if atomic { try model.editAtomically(grow) } else { try model.edit(grow) }
            XCTAssertEqual(model.springBoneBuffers?.numBones, 3)
            _ = EditorFixture.makeRenderer(model, device: device)
            XCTAssertEqual(model.springBoneBuffers?.numBones, 27, "staged: \(atomic)")
            XCTAssertEqual(model.springBoneGlobalParams?.numBones, 27)
        }
    }

    func testRemovingTheSpringsReleasesTheirBuffers() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        XCTAssertNotNil(model.springBoneBuffers)
        try model.editAtomically { editor in
            editor.model.springBone = nil
            editor.markPhysicsModified()
        }
        XCTAssertNil(model.springBone)
        XCTAssertNil(model.springBoneBuffers)
        XCTAssertNil(model.springBoneGlobalParams)
    }
}

/// Colour and depth targets with CPU readback.
struct EditorRenderTarget {
    let size: Int
    let color: MTLTexture
    let depth: MTLTexture

    init(device: MTLDevice, size: Int) throws {
        self.size = size
        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: size, height: size, mipmapped: false)
        colorDescriptor.usage = [.renderTarget, .shaderRead]
        colorDescriptor.storageMode = .shared
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        depthDescriptor.usage = .renderTarget
        depthDescriptor.storageMode = .private
        color = try XCTUnwrap(device.makeTexture(descriptor: colorDescriptor))
        depth = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))
    }

    var passDescriptor: MTLRenderPassDescriptor {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 1, alpha: 1)
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 1
        return pass
    }

    func bytes() -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: size * size * 4)
        color.getBytes(&bytes, bytesPerRow: size * 4, from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        return bytes
    }
}

/// Identity of every GPU buffer a primitive draws with.
struct BufferIdentities: Equatable {
    var ids: [ObjectIdentifier?]

    init(_ model: VRMModel) {
        ids = model.meshes.flatMap(\.primitives).flatMap { primitive in
            [primitive.vertexBuffer, primitive.attributeBuffer, primitive.indexBuffer].map { $0.map { ObjectIdentifier($0) } }
        }
    }
}

/// Everything an editor call can change, by value.
struct ModelContent: Equatable {
    var buffers: BufferIdentities
    var vertices: [[Float]]
    var materials: [[Float]]
    var states: [String]
    var textures: [ObjectIdentifier?]
    var nodes: [[Float]]
    var hidden: [Bool]
    var inverseBinds: [[SIMD4<Float>]]
    var springs: [Float]

    init(_ model: VRMModel) {
        buffers = BufferIdentities(model)
        vertices = model.meshes.flatMap(\.primitives).map { primitive in
            primitive.interleavedVertices().flatMap { vertex -> [Float] in
                [vertex.position.x, vertex.position.y, vertex.position.z] + (0..<4).map { Float(vertex.joints[$0]) }
            }
        }
        materials = model.materials.map { material in
            let shade = material.mtoon?.shadeColorFactor ?? .zero
            return (0..<4).map { material.baseColorFactor[$0] } + [shade.x, shade.y, shade.z, material.alphaCutoff]
                + [material.mtoon?.shadingShiftFactor ?? 0, material.mtoon?.outlineWidthFactor ?? 0]
        }
        states = model.materials.map { "\($0.alphaMode) \($0.doubleSided) \($0.renderQueue)" }
        textures = model.textures.map { $0.mtlTexture.map { ObjectIdentifier($0) } }
        nodes = model.nodes.map { node in
            [node.initialTranslation.x, node.initialTranslation.y, node.initialTranslation.z,
             node.initialScale.x, node.translation.x, node.translation.y, node.translation.z]
        }
        hidden = model.nodes.map(\.isHidden) + model.meshes.flatMap(\.primitives).map(\.isHidden)
        inverseBinds = model.skins.map { $0.inverseBindMatrices.flatMap { m in (0..<4).map { m[$0] } } }
        springs = (model.springBone?.springs ?? []).flatMap { spring in
            spring.joints.flatMap { [Float($0.node), $0.stiffness, $0.gravityPower, $0.dragForce, $0.hitRadius] }
        }
    }
}
