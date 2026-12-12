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
final class ViewportOverlayTests: XCTestCase {
    private var device: MTLDevice!
    private var queue: MTLCommandQueue!
    private let size = 128

    override func setUp() async throws {
        device = try EditorFixture.device()
        queue = try XCTUnwrap(device.makeCommandQueue())
    }

    private func draw(_ viewport: VRMEditorViewport, _ renderer: VRMRenderer) throws -> [UInt8] {
        let target = try EditorRenderTarget(device: device, size: size)
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let pass = target.passDescriptor
        pass.depthAttachment.clearDepth = renderer.useReverseZ ? 0 : 1
        viewport.draw([renderer], to: target.color, depth: target.depth,
                      commandBuffer: commandBuffer, renderPassDescriptor: pass)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)
        return target.bytes()
    }

    private func hairSelection(_ model: VRMModel) -> VRMSurfaceSelection {
        VRMSurfaceSelection(model: model, node: EditorFixture.NodeIndex.hairMesh, mesh: EditorFixture.hairMesh, primitive: 0)
    }

    func testReviewCameraScaleAndFloorAreExact() throws {
        let viewport = SIMD2(400, 800)
        for view in VRMReviewCamera.View.allCases {
            let camera = VRMReviewCamera(view, subjectHeight: 1.6, floorY: 0.1, margin: 0.05)
            XCTAssertEqual(camera.height, 1.76, accuracy: 1e-5)
            XCTAssertEqual(camera.metresPerPixel(viewport: viewport), 1.76 / 800, accuracy: 1e-7)
            let floor = camera.pixel(of: [0, 0.1, 0], viewport: viewport)
            XCTAssertEqual(floor.x, 200, accuracy: 1e-2)
            XCTAssertEqual(floor.y, 800 - 0.08 / 1.76 * 800, accuracy: 1e-2)
            let point = SIMD2<Float>(37, 512)
            XCTAssertEqual(simd_distance(camera.pixel(of: camera.world(at: point, viewport: viewport), viewport: viewport), point), 0, accuracy: 1e-2)
        }
        let left = SIMD3<Float>(0.3, 1, 0), forward = SIMD3<Float>(0, 1, 0.3)
        XCTAssertGreaterThan(VRMReviewCamera(.front, subjectHeight: 2).pixel(of: left, viewport: viewport).x, 200)
        XCTAssertLessThan(VRMReviewCamera(.rear, subjectHeight: 2).pixel(of: left, viewport: viewport).x, 200)
        XCTAssertLessThan(VRMReviewCamera(.leftProfile, subjectHeight: 2).pixel(of: forward, viewport: viewport).x, 200)
        XCTAssertGreaterThan(VRMReviewCamera(.rightProfile, subjectHeight: 2).pixel(of: forward, viewport: viewport).x, 200)
    }

    func testReviewCameraMatchesTheRenderedPixels() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let camera = VRMReviewCamera(.front, subjectHeight: 2, margin: 0)
        camera.apply(to: renderer, viewport: [size, size])
        let image = try EditorFixture.render(renderer, device: device)
        let corner = camera.pixel(of: [-0.4, 0.4, 0], viewport: [size, size])
        let x = Int(corner.x.rounded()), y = Int(corner.y.rounded())
        XCTAssertEqual(EditorFixture.pixel(image, x - 2, y - 3), [0, 0, 255, 255])
        XCTAssertNotEqual(EditorFixture.pixel(image, x + 2, y - 3), [0, 0, 255, 255])
        XCTAssertEqual(EditorFixture.pixel(image, x + 2, y + 2), [0, 0, 255, 255])
    }

    func testCameraRoundTripsThroughCodable() throws {
        let camera = VRMReviewCamera(.leftProfile, subjectHeight: 1.37, floorY: 0.02)
        XCTAssertEqual(try JSONDecoder().decode(VRMReviewCamera.self, from: JSONEncoder().encode(camera)), camera)
    }

    func testDeformedSurfaceMatchesTheDrawnSilhouette() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        model.nodes[EditorFixture.NodeIndex.hair0].rotation = simd_quatf(angle: 1.2, axis: [0, 0, 1])
        let viewport = try EditorFixture.viewport(device: device)
        try model.edit { editor in
            editor.mutateMaterial(at: EditorFixture.hairMaterial) {
                $0.baseColorFactor = [1, 0, 0, 1]; $0.mtoon?.shadeColorFactor = [1, 0, 0]
            }
        }
        let image = try draw(viewport, renderer)
        let surface = try XCTUnwrap(VRMDeformedSurface(hairSelection(model), renderer: renderer))
        for triangle in surface.triangles {
            let centre = (surface.positions[Int(triangle.x)] + surface.positions[Int(triangle.y)] + surface.positions[Int(triangle.z)]) / 3
            let color = EditorFixture.pixel(image, Int((centre.x + 1) * 64), Int((2 - centre.y) * 64))
            XCTAssertGreaterThan(color.x, 100, "triangle \(triangle)")
            XCTAssertLessThan(color.y, 60)
        }
        XCTAssertEqual(surface.weight(ofNode: EditorFixture.NodeIndex.hair0, atVertex: 0), 1, accuracy: 1e-5)
    }

    func testOutlineSurroundsTheSelectionAndLeavesItsInterior() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let viewport = try EditorFixture.viewport(device: device)
        let plain = try draw(viewport, renderer)
        viewport.overlay.options = .selectionOutline
        viewport.overlay.selection = hairSelection(model)
        viewport.overlay.outlineColor = [1, 1, 1, 1]
        let outlined = try draw(viewport, renderer)
        // Hair covers x 57.6..<70.4, y 32..<51.2.
        XCTAssertEqual(EditorFixture.pixel(outlined, 64, 40), EditorFixture.pixel(plain, 64, 40))
        XCTAssertEqual(EditorFixture.pixel(outlined, 71, 40), [255, 255, 255, 255])
        XCTAssertEqual(EditorFixture.pixel(outlined, 64, 30), [255, 255, 255, 255])
        XCTAssertEqual(EditorFixture.pixel(outlined, 80, 40), EditorFixture.pixel(plain, 80, 40))
    }

    /// A UV or weight map shows the surface that is visible, not parts behind others.
    func testFillsAreHiddenBehindNearerSurfaces() throws {
        for reverseZ in [false, true] {
            let model = try EditorFixture.makeAvatar(device: device, spring: false)
            let renderer = EditorFixture.makeRenderer(model, device: device)
            if reverseZ {
                renderer.useReverseZ = true
                var projection = renderer.projectionMatrix
                // z' = w - z flips near and far.
                for column in 0..<4 { projection[column].z = projection[column].w - projection[column].z }
                renderer.projectionMatrix = projection
            }
            let viewport = try EditorFixture.viewport(device: device)
            let plain = try draw(viewport, renderer)
            viewport.overlay.selection = VRMSurfaceSelection(
                model: model, node: EditorFixture.NodeIndex.bodyMesh, mesh: EditorFixture.bodyMesh, primitive: 0)
            viewport.overlay.options = .uvs
            let body = try draw(viewport, renderer)
            XCTAssertNotEqual(EditorFixture.pixel(body, 45, 60), EditorFixture.pixel(plain, 45, 60), "reverse Z \(reverseZ)")
            XCTAssertEqual(EditorFixture.pixel(body, 64, 40), EditorFixture.pixel(plain, 64, 40), "hair is in front, reverse Z \(reverseZ)")
            viewport.overlay.selection = hairSelection(model)
            let hair = try draw(viewport, renderer)
            for y in 33...50 {
                for x in 59...69 {
                    XCTAssertNotEqual(EditorFixture.pixel(hair, x, y), EditorFixture.pixel(plain, x, y), "\(x),\(y) reverse Z \(reverseZ)")
                }
            }
        }
    }

    func testCaptureWhileInteractiveFrameIsInFlight() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let viewport = try EditorFixture.viewport(device: device)
        let capture = try VRMFrameCapture(device: device, width: size, height: size, config: renderer.config)
        capture.background = MTLClearColor(red: 0, green: 0, blue: 1, alpha: 1)
        let hair = hairSelection(model)
        let body = VRMSurfaceSelection(model: model, node: EditorFixture.NodeIndex.bodyMesh, mesh: 0, primitive: 0)
        viewport.overlay.options = [.selectionOutline, .uvs]
        viewport.overlay.selection = hair
        let interactive = try draw(viewport, renderer)
        viewport.overlay.selection = body
        let still = try capture.capture([renderer], viewport: viewport).rgba
        XCTAssertTrue(still != interactive)
        let target = try EditorRenderTarget(device: device, size: size)
        for frame in 0..<8 {
            viewport.overlay.selection = hair
            viewport.requestHit(at: [64, 41])
            let buffer = try XCTUnwrap(queue.makeCommandBuffer())
            viewport.draw([renderer], to: target.color, depth: target.depth,
                          commandBuffer: buffer, renderPassDescriptor: target.passDescriptor)
            buffer.commit()
            viewport.overlay.selection = body
            viewport.requestHit(at: [64, 80])
            let captured = try capture.capture([renderer], viewport: viewport)
            buffer.waitUntilCompleted()
            XCTAssertNil(buffer.error)
            XCTAssertTrue(target.bytes() == interactive, "interactive frame \(frame)")
            XCTAssertTrue(captured.rgba == still, "capture \(frame)")
            XCTAssertEqual(viewport.latestHit?.materialName, "Body", "capture query \(frame)")
        }
    }

    func testPerspectiveFillStaysBehindThinGarment() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let near = EditorFixture.card(center: [-0.2, 1], size: [0.1, 0.1], z: 4)
        let far = EditorFixture.card(center: [0, 1], size: [1.2, 0.6], z: 0.1)
        let selection = try EditorFixture.add(
            "Shirt", (near.vertices + far.vertices, near.indices + far.indices.map { $0 + 4 }),
            material: EditorFixture.material("Shirt", color: [1, 1, 1, 1]), to: model, device: device)
        try EditorFixture.add(
            "Jacket", EditorFixture.card(center: [0.25, 1], size: [0.5, 0.6], z: 0.103),
            material: EditorFixture.material("Jacket", color: [1, 0, 0, 1]), to: model, device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        renderer.useOrthographic = false
        renderer.fovDegrees = 30
        let viewport = try EditorFixture.viewport(device: device)
        viewport.overlay.selection = selection
        for reverse in [false, true] {
            renderer.useReverseZ = reverse
            var projection = renderer.makeProjectionMatrix(aspectRatio: 1)
            if reverse {
                for column in 0..<4 { projection[column].z = projection[column].w - projection[column].z }
            }
            renderer.projectionMatrix = projection
            viewport.overlay.options = []
            let plain = try draw(viewport, renderer)
            viewport.overlay.options = .uvs
            let filled = try draw(viewport, renderer)
            XCTAssertNotEqual(EditorFixture.pixel(filled, 52, 64), EditorFixture.pixel(plain, 52, 64))
            XCTAssertEqual(EditorFixture.pixel(filled, 76, 64), EditorFixture.pixel(plain, 76, 64),
                           "3 mm in front of far surface, reverse Z = \(reverse)")
        }
    }

    func testEveryGeometryLayerDrawsWhereItsDataIs() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        model.springBone?.colliders = [VRMCollider(node: EditorFixture.NodeIndex.hips, shape: .capsule(offset: [-0.6, 0, 0], radius: 0.1, tail: [-0.6, -0.3, 0]))]
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let viewport = try EditorFixture.viewport(device: device)
        viewport.overlay.selection = hairSelection(model)
        viewport.overlay.weightNode = EditorFixture.NodeIndex.hair0
        let plain = try draw(viewport, renderer)
        for option in [VRMInspectionOptions.normals, .uvs, .weights, .boneAxes, .pivots, .colliders, .springPaths, .floor] {
            viewport.overlay.options = option
            let geometry = viewport.overlay.makeGeometry(for: renderer)
            XCTAssertFalse(geometry.isEmpty, "\(option)")
            if option == .normals {
                // Facing the orthographic camera, each normal is a dot; check it in world space.
                XCTAssertEqual(geometry.segments.count, 6)
                XCTAssertEqual(geometry.segments[0].finish.z - geometry.segments[0].start.z, viewport.overlay.normalLength, accuracy: 1e-5)
            }
            XCTAssertNotEqual(try draw(viewport, renderer), plain, "\(option)")
        }
        viewport.overlay.options = .weights
        let weights = try draw(viewport, renderer)
        XCTAssertGreaterThan(EditorFixture.pixel(weights, 64, 33).x, 150, "full weight is red at the root")
        XCTAssertLessThan(EditorFixture.pixel(weights, 64, 49).x, 60, "no weight is blue at the tip")
        viewport.overlay.options = .colliders
        let colliders = try draw(viewport, renderer)
        // Capsule side line at x = -0.7, y 0.6...0.9.
        XCTAssertGreaterThan((17...21).map { Int(EditorFixture.pixel(colliders, $0, 80).y) }.max() ?? 0, 100)
    }

    func testMorphDeltasRunFromTheNeutralToTheMorphedVertex() throws {
        let model = try EditorFixture.makeAvatar(device: device, spring: false)
        let lash = try EditorFixture.addEyelash(to: model, device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let viewport = try EditorFixture.viewport(device: device)
        viewport.overlay.selection = lash
        viewport.overlay.options = .morphDeltas
        _ = try draw(viewport, renderer)
        XCTAssertTrue(viewport.overlay.makeGeometry(for: renderer).segments.isEmpty, "no morph is active")

        renderer.setExpression(.blink, weight: 0.5)
        viewport.overlay.options = []
        let plain = try draw(viewport, renderer)
        viewport.overlay.options = .morphDeltas
        let image = try draw(viewport, renderer)
        let segments = viewport.overlay.makeGeometry(for: renderer).segments
        XCTAssertEqual(segments.count, 4)
        for segment in segments {
            XCTAssertEqual(simd_distance(segment.finish - segment.start, [0, -0.05, 0]), 0, accuracy: 1e-5)
        }
        // Left edge x = -0.35, between the neutral lower corner y = 1.18 and the morphed one.
        let x = Int((1 - 0.35) * 64), y = Int((2 - 1.145) * 64)
        XCTAssertTrue((x - 1...x + 1).contains { EditorFixture.pixel(image, $0, y) != EditorFixture.pixel(plain, $0, y) })
    }
}
