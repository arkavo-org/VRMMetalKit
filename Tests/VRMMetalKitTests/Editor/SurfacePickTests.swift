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

@MainActor
final class SurfacePickTests: XCTestCase {
    private var device: MTLDevice!
    private var queue: MTLCommandQueue!
    private var viewport: VRMEditorViewport!
    private let size = 128

    override func setUp() async throws {
        device = try EditorFixture.device()
        queue = try XCTUnwrap(device.makeCommandQueue())
        viewport = try EditorFixture.viewport(device: device)
    }

    /// Fixture camera: 128 px over 2 m centred on (0, 1).
    private func pixel(_ x: Float, _ y: Float) -> SIMD2<Int> {
        [Int((x + 1) * 64), Int((2 - y) * 64)]
    }

    private func world(_ pixel: SIMD2<Int>) -> SIMD2<Float> {
        [(Float(pixel.x) + 0.5) / 64 - 1, 2 - (Float(pixel.y) + 0.5) / 64]
    }

    private final class Box: @unchecked Sendable { var hit: VRMSurfaceHit?; var calls = 0 }

    @discardableResult
    private func pick(_ renderers: [VRMRenderer], at pixel: SIMD2<Int>) throws -> VRMSurfaceHit? {
        let box = Box()
        viewport.requestHit(at: pixel) { box.hit = $0; box.calls += 1 }
        _ = try draw(renderers)
        XCTAssertEqual(box.calls, 1)
        return box.hit
    }

    private func draw(_ renderers: [VRMRenderer]) throws -> [UInt8] {
        let target = try EditorRenderTarget(device: device, size: size)
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        viewport.draw(renderers, to: target.color, depth: target.depth,
                      commandBuffer: commandBuffer, renderPassDescriptor: target.passDescriptor)
        let done = expectation(description: "frame")
        commandBuffer.addCompletedHandler { _ in done.fulfill() }
        commandBuffer.commit()
        wait(for: [done], timeout: 10)
        XCTAssertNil(commandBuffer.error)
        return target.bytes()
    }

    private func makeStill() throws -> (VRMModel, VRMRenderer) {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        return (model, EditorFixture.makeRenderer(model, device: device))
    }

    /// Hair texture: opaque left half, `alpha` right half.
    private func setHairMargin(_ model: VRMModel, alpha: UInt8, mode: VRMAlphaMode) throws {
        var data = Data()
        for _ in 0..<4 { for x in 0..<4 { data.append(contentsOf: [255, 255, 255, x < 2 ? 255 : alpha]) } }
        let texture = try VRMTexture.makeRGBA8(
            data: data, width: 4, height: 4, mipmapped: false, name: "margin", device: device)
        try model.edit { editor in
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { material in
                material.baseColorTexture = texture
                material.alphaMode = mode
                material.alphaCutoff = 0.5
            }
        }
    }

    func testHitDescribesTheVisibleSurface() throws {
        let (model, renderer) = try makeStill()
        let target = pixel(-0.25, 0.8)
        let hit = try XCTUnwrap(try pick([renderer], at: target))

        XCTAssertEqual(hit.node, EditorFixture.NodeIndex.bodyMesh)
        XCTAssertEqual(hit.nodeName, "BodyMesh")
        XCTAssertEqual(hit.mesh, EditorFixture.bodyMesh)
        XCTAssertEqual(hit.meshName, "Body")
        XCTAssertEqual(hit.primitive, 0)
        XCTAssertEqual(hit.material, EditorFixture.bodyMaterial)
        XCTAssertEqual(hit.materialName, "Body")
        XCTAssertEqual(hit.frame.model, ObjectIdentifier(model))
        XCTAssertEqual(hit.frame.revision, model.revision)
        XCTAssertTrue(hit.isFrontFacing)
        XCTAssertFalse(hit.isOutline)
        XCTAssertEqual(hit.contribution, 1)

        let point = world(target)
        XCTAssertEqual(hit.worldPosition.x, point.x, accuracy: 1e-3)
        XCTAssertEqual(hit.worldPosition.y, point.y, accuracy: 1e-3)
        XCTAssertEqual(hit.barycentrics.sum(), 1, accuracy: 1e-5)
        let uv = try XCTUnwrap(hit.uv)
        XCTAssertEqual(uv.x, (point.x + 0.4) / 0.8, accuracy: 1e-3)
        XCTAssertEqual(uv.y, (1.6 - point.y) / 1.2, accuracy: 1e-3)

        XCTAssertEqual(hit.influences.map(\.node), [EditorFixture.NodeIndex.hips, EditorFixture.NodeIndex.head])
        XCTAssertEqual(hit.influences[0].weight, uv.y, accuracy: 1e-3)
        XCTAssertEqual(hit.influences.reduce(0) { $0 + $1.weight }, 1, accuracy: 1e-5)

        let surface = try XCTUnwrap(VRMDeformedSurface(try XCTUnwrap(VRMSurfaceSelection(hit)), renderer: renderer))
        XCTAssertEqual(surface.triangles[hit.triangle], hit.vertices)
        XCTAssertNil(try pick([renderer], at: [2, 2]))
        XCTAssertNil(viewport.latestHit)
    }

    func testHitNamesTheSpringThatMovesIt() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let hair = try XCTUnwrap(try pick([renderer], at: pixel(0, 1.3)))
        let springs = model.springs(moving: hair)
        XCTAssertEqual(springs.map(\.name), ["Hair"])
        XCTAssertEqual(springs[0].jointNames, ["Hair_0", "Hair_1", "Hair_2"])
        XCTAssertEqual(springs[0].weight, 1, accuracy: 1e-5)
        XCTAssertEqual(model.springs(moving: try XCTUnwrap(try pick([renderer], at: pixel(0, 0.6)))), [])
        try model.edit { $0.markTopologyModified() }
        XCTAssertEqual(model.springs(moving: hair), [], "a hit from before a topology change is stale")
    }

    func testOverlappingLayersReturnTheNearest() throws {
        let (_, renderer) = try makeStill()
        XCTAssertEqual(try pick([renderer], at: pixel(0.05, 1.35))?.materialName, "Hair")
        XCTAssertEqual(try pick([renderer], at: pixel(0.15, 1.35))?.materialName, "Body")
    }

    func testMaskedHairMarginSelectsTheSurfaceSeenThroughIt() throws {
        let (model, renderer) = try makeStill()
        try setHairMargin(model, alpha: 0, mode: .mask)
        XCTAssertEqual(try pick([renderer], at: pixel(-0.06, 1.35))?.materialName, "Hair")
        XCTAssertEqual(try pick([renderer], at: pixel(0.06, 1.35))?.materialName, "Body")
    }

    func testCutoutFollowsTheMaterialTextureTransform() throws {
        let (model, renderer) = try makeStill()
        try setHairMargin(model, alpha: 0, mode: .mask)
        try model.edit { editor in
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { material in
                material.mtoon?.textureTransform = GLTFKHRTextureTransform(offset: [0.5, 0])
            }
        }
        XCTAssertEqual(try pick([renderer], at: pixel(-0.06, 1.35))?.materialName, "Body")
        XCTAssertEqual(try pick([renderer], at: pixel(0.06, 1.35))?.materialName, "Hair")
    }

    func testBlendedLayersFollowTheSelectionPolicy() throws {
        let (model, renderer) = try makeStill()
        let faint = pixel(0.06, 1.35), solid = pixel(-0.06, 1.35)
        try setHairMargin(model, alpha: 51, mode: .blend)

        let under = try XCTUnwrap(try pick([renderer], at: faint))
        XCTAssertEqual(under.materialName, "Body")
        XCTAssertEqual(under.contribution, 0.8, accuracy: 0.01)
        XCTAssertEqual(try pick([renderer], at: solid)?.materialName, "Hair")

        viewport.blendedSelectionPolicy = .frontmost(minimumAlpha: 0.1)
        XCTAssertEqual(try pick([renderer], at: faint)?.materialName, "Hair")
        viewport.blendedSelectionPolicy = .frontmost(minimumAlpha: 0.5)
        XCTAssertEqual(try pick([renderer], at: faint)?.materialName, "Body")
    }

    func testOverlappingTrianglesInOneBlendDraw() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let card = EditorFixture.card(center: [0, 1], size: [1, 1], z: 0.2)
        let material = EditorFixture.material("Veil", color: [1, 1, 1, 0.2])
        material.alphaMode = .blend
        let layers = try EditorFixture.add(
            "Veil", (card.vertices, Array(repeating: card.indices, count: 5).flatMap { $0 }),
            material: material, to: model, device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let point = pixel(-0.2, 1.1)
        let hit = try XCTUnwrap(try pick([renderer], at: point))
        XCTAssertEqual(hit.materialName, "Body")
        XCTAssertEqual(hit.contribution, 0.32768, accuracy: 0.002, "five layers each transmit 80%")
        viewport.blendedSelectionPolicy = .frontmost(minimumAlpha: 0.1)
        XCTAssertEqual(try pick([renderer], at: point)?.triangle, 8)
        let primitive = model.meshes[layers.mesh].primitives[0]
        primitive.uploadIndices(Array(repeating: card.indices, count: VRMSurfacePicker.capacity + 1).flatMap { $0 },
                                device: device)
        try model.edit { $0.markTopologyModified() }
        XCTAssertNil(try pick([renderer], at: point), "an incomplete layer list cannot identify a winner")
    }

    func testStrictMaskKeepsFirstCoplanarTriangle() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let card = EditorFixture.card(center: [0, 1], size: [1, 1], z: 0.2)
        let material = EditorFixture.material("Cutout", color: [1, 1, 1, 1])
        material.alphaMode = .mask
        try EditorFixture.add("Cutout", (card.vertices, card.indices + card.indices),
                              material: material, to: model, device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let hit = try XCTUnwrap(try pick([renderer], at: pixel(-0.2, 1.1)))
        XCTAssertEqual(hit.materialName, "Cutout")
        XCTAssertEqual(hit.triangle, 0)
    }

    func testStripBarycentricsWithAndWithoutIndices() throws {
        for indexed in [false, true] {
            let model = try EditorFixture.makeAvatar(device: device, spring: false)
            let card = EditorFixture.card(center: [0, 1], size: [1, 1], z: 0)
            let order = [0, 2, 1, 3]
            let vertices = indexed ? card.vertices : order.map { card.vertices[$0] }
            let strip = EditorFixture.primitive((vertices, order.map { UInt16($0) }), material: 0,
                                                skinned: false, device: device)
            strip.primitiveType = .triangleStrip
            if !indexed {
                strip.indexBuffer = nil
                strip.indexCount = 0
            }
            model.materials[0].baseColorTexture = nil
            model.nodes[EditorFixture.NodeIndex.bodyMesh].skin = nil
            model.meshes[0].primitives = [strip]
            model.meshes[1].primitives = []
            try model.edit { $0.markTopologyModified() }
            let renderer = EditorFixture.makeRenderer(model, device: device)
            let hit = try XCTUnwrap(try pick([renderer], at: pixel(0.32, 0.82)), "indexed = \(indexed)")
            XCTAssertEqual(hit.triangle, 1)
            XCTAssertEqual(hit.vertices, indexed ? [2, 3, 1] : [1, 3, 2])
            var position = SIMD3<Float>.zero, uv = SIMD2<Float>.zero
            for corner in 0..<3 {
                let vertex = vertices[Int(hit.vertices[corner])]
                position += vertex.position * hit.barycentrics[corner]
                uv += vertex.texCoord * hit.barycentrics[corner]
            }
            XCTAssertLessThan(simd_distance(position, hit.worldPosition), 0.001)
            XCTAssertLessThan(simd_distance(uv, try XCTUnwrap(hit.uv)), 0.001)
            XCTAssertLessThan(simd_distance(uv, [hit.worldPosition.x + 0.5, 1.5 - hit.worldPosition.y]), 0.001)
        }
    }

    func testUnreadableGeometryIsRejected() throws {
        let (model, renderer) = try makeStill()
        let primitive = model.meshes[0].primitives[0]
        let selection = VRMSurfaceSelection(model: model, node: EditorFixture.NodeIndex.bodyMesh, mesh: 0, primitive: 0)
        let original = primitive.indexBuffer
        for options: MTLResourceOptions in [.storageModeShared, .storageModePrivate] {
            primitive.indexBuffer = try XCTUnwrap(device.makeBuffer(length: options == .storageModePrivate ? 128 : 2,
                                                                      options: options))
            let geometry = VRMDrawRecorder.Geometry(primitive)
            XCTAssertNil(geometry.vertices(ofTriangle: 0))
            XCTAssertNil(geometry.vertices(ofTriangle: Int.max))
            primitive.indexBuffer = original
            primitive.attributeBuffer = device.makeBuffer(length: 16, options: options)
            XCTAssertNil(VRMDeformedSurface(selection, renderer: renderer))
        }
    }

    func testFailedBufferDoesNotReadPickRecords() {
        XCTAssertNil(VRMSurfacePicker.result(for: .error) {
            XCTFail("failed command buffer has no valid pick records")
            return nil
        })
    }

    func testMissWaitsForCommandBufferCompletion() throws {
        let (_, renderer) = try makeStill()
        for outside in [true, false] {
            let box = Box()
            let target = try EditorRenderTarget(device: device, size: size)
            let buffer = try XCTUnwrap(queue.makeCommandBuffer())
            viewport.requestHit(at: outside ? [-1, 0] : [32, 32]) { box.hit = $0; box.calls += 1 }
            viewport.draw(outside ? [renderer] : [], to: target.color, depth: target.depth,
                          commandBuffer: buffer, renderPassDescriptor: target.passDescriptor)
            XCTAssertEqual(box.calls, 0, "handler ran before commit")
            buffer.commit()
            buffer.waitUntilCompleted()
            XCTAssertEqual(box.calls, 1)
            XCTAssertNil(box.hit)
        }
    }

    func testOutlineHullIsReportedAsOutline() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let mesh = model.meshes[EditorFixture.hairMesh]
        mesh.primitives = [EditorFixture.primitive(
            EditorFixture.sphere(center: [0, 1.35, 0.3], radius: 0.15), material: EditorFixture.hairMaterial,
            skinned: true, device: device)]
        try model.edit { editor in
            editor.markTopologyModified()
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { material in
                material.mtoon?.outlineWidthMode = .worldCoordinates
                material.mtoon?.outlineWidthFactor = 0.05
            }
        }
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let surface = try XCTUnwrap(try pick([renderer], at: pixel(0, 1.35)))
        XCTAssertEqual(surface.materialName, "Hair")
        XCTAssertFalse(surface.isOutline)
        let line = try XCTUnwrap(try pick([renderer], at: pixel(0.175, 1.35)))
        XCTAssertEqual(line.materialName, "Hair")
        XCTAssertTrue(line.isOutline)
        XCTAssertEqual(line.influences.first?.nodeName, "Hair_0")
    }

    func testMirroredRigidNodeKeepsItsDisplayedSurface() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let node = model.nodes[EditorFixture.NodeIndex.hairMesh]
        node.skin = nil
        model.meshes[EditorFixture.hairMesh].primitives = [EditorFixture.primitive(
            EditorFixture.card(center: [0.3, 1.35], size: [0.2, 0.3], z: 0.1, columns: 1, rows: 2),
            material: EditorFixture.hairMaterial, skinned: false, device: device)]
        node.scale = [-1, 1, 1]
        node.updateWorldTransform()
        try model.edit { editor in
            editor.markTopologyModified()
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { $0.doubleSided = true }
        }
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let target = pixel(-0.35, 1.35)
        let hit = try XCTUnwrap(try pick([renderer], at: target))
        XCTAssertEqual(hit.materialName, "Hair")
        XCTAssertFalse(hit.isFrontFacing)
        XCTAssertEqual(hit.worldPosition.x, world(target).x, accuracy: 1e-3)
        XCTAssertEqual(try XCTUnwrap(hit.uv).x, (-world(target).x - 0.2) / 0.2, accuracy: 1e-3)
        XCTAssertTrue(hit.influences.isEmpty)
        XCTAssertEqual(try pick([renderer], at: pixel(0.3, 1.35))?.materialName, "Body")
    }

    func testEveryPixelAgreesWithTheDisplayedImage() throws {
        let (model, renderer) = try makeStill()
        try setHairMargin(model, alpha: 0, mode: .mask)
        model.nodes[EditorFixture.NodeIndex.head].rotation = simd_quatf(angle: 0.35, axis: [0, 0, 1])
        try model.edit { editor in
            try editor.mutateMaterial(at: EditorFixture.bodyMaterial) { $0.mtoon?.shadeColorFactor = [0, 1, 0]; $0.baseColorFactor = [0, 1, 0, 1] }
            try editor.mutateMaterial(at: EditorFixture.hairMaterial) { $0.mtoon?.shadeColorFactor = [1, 0, 0]; $0.baseColorFactor = [1, 0, 0, 1] }
        }
        let image = try draw([renderer])
        var kinds = Set<String>()
        for y in stride(from: 1, to: size, by: 5) {
            for x in stride(from: 2, to: size, by: 7) {
                let color = EditorFixture.pixel(image, x, y)
                let shown = color.x > 60 ? "Hair" : color.y > 60 ? "Body" : "none"
                let hit = try pick([renderer], at: [x, y])
                XCTAssertEqual(hit?.materialName ?? "none", shown, "pixel \(x),\(y)")
                kinds.insert(shown)
            }
        }
        XCTAssertEqual(kinds, ["Hair", "Body", "none"])
    }

    func testSameTriangleIsFoundAfterDeformation() throws {
        let (model, renderer) = try makeStill()
        let first = try XCTUnwrap(try pick([renderer], at: pixel(-0.05, 1.28)))
        XCTAssertEqual(first.materialName, "Hair")
        let selection = try XCTUnwrap(VRMSurfaceSelection(first))

        model.nodes[EditorFixture.NodeIndex.hair0].rotation = simd_quatf(angle: 0.9, axis: [0, 0, 1])
        _ = try draw([renderer])
        let surface = try XCTUnwrap(VRMDeformedSurface(selection, renderer: renderer))
        let corners = (0..<3).map { surface.positions[Int(first.vertices[$0])] }
        let moved = corners[0] * first.barycentrics.x + corners[1] * first.barycentrics.y + corners[2] * first.barycentrics.z
        XCTAssertGreaterThan(simd_distance(moved, first.worldPosition), 0.05)

        let second = try XCTUnwrap(try pick([renderer], at: pixel(moved.x, moved.y)))
        XCTAssertEqual(second.triangle, first.triangle)
        XCTAssertEqual(second.vertices, first.vertices)
        XCTAssertEqual(simd_distance(second.barycentrics, first.barycentrics), 0, accuracy: 0.12)
        XCTAssertEqual(simd_distance(second.worldPosition, moved), 0, accuracy: 0.02)
    }

    func testEyelashIsPickedWhereTheBlinkPutsIt() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let selection = try EditorFixture.addEyelash(to: model, device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        // Texture columns are 5 cm wide: the first is lash, the second is a gap.
        let lash = pixel(-0.325, 1.2), gap = pixel(-0.275, 1.2), closedLash = pixel(-0.325, 1.1)
        let open = try XCTUnwrap(try pick([renderer], at: lash))
        XCTAssertEqual(open.materialName, "Eyelash")
        XCTAssertEqual(try pick([renderer], at: gap)?.materialName, "Body")
        XCTAssertEqual(try pick([renderer], at: closedLash)?.materialName, "Body")

        renderer.setExpression(.blink, weight: 1)
        _ = try draw([renderer])
        XCTAssertEqual(try pick([renderer], at: lash)?.materialName, "Body")
        let closed = try XCTUnwrap(try pick([renderer], at: closedLash))
        XCTAssertEqual(closed.materialName, "Eyelash")
        XCTAssertEqual(closed.mesh, selection.mesh)
        XCTAssertEqual(closed.worldPosition.y, world(closedLash).y, accuracy: 1e-3)
        let uv = try XCTUnwrap(closed.uv)
        XCTAssertEqual(uv.y, (1.12 - world(closedLash).y) / 0.04, accuracy: 0.01, "the UV moves with the surface")
    }

    /// Two layers of cloth 2 mm apart, the outer one open at one side and drawn first.
    func testCloseGarmentLayersAreToldApart() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        try EditorFixture.add(
            "Jacket", EditorFixture.card(center: [-0.2, 0.8], size: [0.2, 0.4], z: 0.012),
            material: EditorFixture.material("Jacket", color: [0.1, 0.3, 0.1, 1]), to: model, device: device)
        try EditorFixture.add(
            "Shirt", EditorFixture.card(center: [-0.1, 0.8], size: [0.4, 0.4], z: 0.010),
            material: EditorFixture.material("Shirt", color: [0.9, 0.9, 0.8, 1]), to: model, device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        XCTAssertEqual(try pick([renderer], at: pixel(-0.2, 0.8))?.materialName, "Jacket")
        XCTAssertEqual(try pick([renderer], at: pixel(0, 0.8))?.materialName, "Shirt")
        XCTAssertEqual(try pick([renderer], at: pixel(0.2, 0.8))?.materialName, "Body")
    }

    func testInstancesOfOneAssetAreToldApart() throws {
        let (left, leftRenderer) = try makeStill()
        let (right, rightRenderer) = try makeStill()
        for (model, x) in [(left, Float(-0.5)), (right, 0.5)] {
            model.nodes[EditorFixture.NodeIndex.hips].translation.x = x
        }
        let both = [leftRenderer, rightRenderer]
        XCTAssertEqual(try pick(both, at: pixel(-0.5, 0.8))?.frame.model, ObjectIdentifier(left))
        XCTAssertEqual(try pick(both, at: pixel(0.5, 0.8))?.frame.model, ObjectIdentifier(right))
        right.nodes[EditorFixture.NodeIndex.hips].translation = [-0.5, 0.9, 1]
        XCTAssertEqual(try pick(both, at: pixel(-0.5, 0.8))?.frame.model, ObjectIdentifier(right))
    }

    func testHiddenPrimitivesAreNotHit() throws {
        let (model, renderer) = try makeStill()
        let target = pixel(0.05, 1.35)
        XCTAssertEqual(try pick([renderer], at: target)?.materialName, "Hair")
        try model.edit { try $0.setPrimitiveHidden(true, meshIndex: EditorFixture.hairMesh, primitiveIndex: 0) }
        XCTAssertEqual(try pick([renderer], at: target)?.materialName, "Body")
    }

    func testOnlyTheNewestRequestIsAnswered() throws {
        let (_, renderer) = try makeStill()
        let dropped = Box(), kept = Box()
        viewport.requestHit(at: pixel(0, 0.6)) { dropped.hit = $0; dropped.calls += 1 }
        viewport.requestHit(at: pixel(0.05, 1.35)) { kept.hit = $0; kept.calls += 1 }
        _ = try draw([renderer])
        XCTAssertEqual(dropped.calls, 0)
        XCTAssertEqual(kept.hit?.materialName, "Hair")
        XCTAssertEqual(viewport.latestHit, kept.hit)
        _ = try draw([renderer])
        XCTAssertEqual(kept.calls, 1)
    }

    func testSourceMapReturnsTheHostsRange() throws {
        let (model, renderer) = try makeStill()
        viewport.setSourceMap(VRMSurfaceSourceMap(entries: [
            .init(mesh: EditorFixture.hairMesh, primitive: 0, source: "hair"),
            .init(mesh: EditorFixture.hairMesh, primitive: 0, triangles: 0..<2, source: "hair/root"),
        ]), for: model)
        XCTAssertEqual(try pick([renderer], at: pixel(0, 1.45))?.source?.source, "hair/root")
        XCTAssertEqual(try pick([renderer], at: pixel(0, 1.25))?.source?.source, "hair")
        XCTAssertNil(try XCTUnwrap(try pick([renderer], at: pixel(0, 0.6))).source)
    }

    func testPickingAndIdleViewportLeaveTheImageUnchanged() throws {
        let (_, renderer) = try makeStill()
        let plain = try EditorFixture.render(renderer, device: device)
        XCTAssertEqual(try draw([renderer]), plain)
        viewport.requestHit(at: pixel(0, 1.35))
        XCTAssertEqual(try draw([renderer]), plain)
        XCTAssertNil(renderer.drawRecorder)
        viewport.overlay.options = [.selectionOutline]
        viewport.overlay.selection = VRMSurfaceSelection(try XCTUnwrap(viewport.latestHit))
        XCTAssertNotEqual(try draw([renderer]), plain)
        viewport.overlay.options = []
        XCTAssertEqual(try draw([renderer]), plain)
    }
}
