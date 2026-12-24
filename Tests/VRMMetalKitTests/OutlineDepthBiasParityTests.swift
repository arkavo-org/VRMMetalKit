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

/// Regression tests verifying depth-bias parity between the opaque color pass,
/// MToon outline draws (dedicated pass and merged hull), and the opaque depth
/// prepass.
///
/// A thin double-walled garment (outward-facing outer shell + inward-wound
/// inner lining separated by 4 mm, sharing one MToon material) must never let
/// its inner lining's outline pass punch through the outer shell at grazing
/// angles. Previously the color pass pushed the outer shell back with
/// `slopeScale = 2.0` while outlines reset bias to `0`, letting the unbiased
/// inner lining win `.lessEqual` across the entire grazing side of the skirt.
@MainActor
final class OutlineDepthBiasParityTests: XCTestCase {

    private var device: MTLDevice!
    private static let renderSize = 256

    private func ensureDevice() throws {
        if device != nil { return }
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available on this host")
        }
        device = dev
    }

    func testDoubleSidedThinClothInnerLiningOutlineDoesNotPunchThroughStandardZ() throws {
        try ensureDevice()
        try assertNoInnerLiningPunchThrough(doubleSided: true, reverseZ: false, skinned: false)
    }

    func testDoubleSidedThinClothInnerLiningOutlineDoesNotPunchThroughReverseZ() throws {
        try ensureDevice()
        try assertNoInnerLiningPunchThrough(doubleSided: true, reverseZ: true, skinned: false)
    }

    func testSkinnedDoubleSidedThinClothInnerLiningOutlineDoesNotPunchThrough() throws {
        try ensureDevice()
        try assertNoInnerLiningPunchThrough(doubleSided: true, reverseZ: false, skinned: true)
    }

    func testSingleSidedMergedHullDoesNotPunchThroughGrazingSurface() throws {
        try ensureDevice()
        try assertNoInnerLiningPunchThrough(doubleSided: false, reverseZ: false, skinned: false)
    }

    func testSkinnedFoldCannotInkItsOwnInterior() throws {
        try ensureDevice()
        for reverseZ in [false, true] {
            let model = try makeDoubleWalledCylinderModel(
                doubleSided: true, outlineWidth: 0.00065, skinned: true)
            let primitive = model.meshes[0].primitives[0]
            // A crease flips the winding of a strip without flipping the
            // interpolated skin normals. Both sides share the same material.
            var vertices = primitive.interleavedVertices()
            for (i, xy) in [(-1, -1), (-1, 1), (1, -1), (1, 1)].enumerated() {
                vertices[i].position = SIMD3(Float(xy.0) * 0.10, Float(xy.1) * 0.04, 0)
                vertices[i].normal = SIMD3(Float(xy.0) * 0.9, 0, 0.436)
            }
            primitive.uploadVertices(Array(vertices.prefix(4)), device: device)
            primitive.uploadIndices([UInt16(0), 1, 2, 2, 1, 3], device: device)
            let pixels = try renderScene(model: model, reverseZ: reverseZ,
                                         depthPrepass: false, folded: true)
            XCTAssertGreaterThan(countColor(pixels, .green, xRange: 45..<211, yRange: 112..<144), 5000)
            XCTAssertEqual(countColor(pixels, .red, xRange: 45..<211, yRange: 112..<144), 0)
            XCTAssertGreaterThan(countColor(pixels, .red, xRange: 0..<45, yRange: 112..<144), 0,
                                 "Keep the outline at the outer silhouette")
        }
    }

    func testDepthPrepassMatchesSlopedOpaqueColorPass() throws {
        try ensureDevice()
        let model = try makeDoubleWalledCylinderModel(doubleSided: false, outlineWidth: 0.0, skinned: false)

        let baseline = try renderScene(model: model, reverseZ: false, depthPrepass: false)
        let withPrepass = try renderScene(model: model, reverseZ: false, depthPrepass: true)

        let baseGreen = countColor(baseline, .green, xRange: 0..<Self.renderSize, yRange: 0..<Self.renderSize)
        let prepassGreen = countColor(withPrepass, .green, xRange: 0..<Self.renderSize, yRange: 0..<Self.renderSize)

        XCTAssertGreaterThan(baseGreen, 500, "Scaffolding: sloped cylinder must be visible")
        // Before matching prepass depth bias to the color pass, slopeScale=2.0
        // pushed sloped opaque fragments behind the unbiased prepass and dropped
        // 100% of them (0 / 1728). Allow minor 1-ULP variance between the depth
        // and main vertex shaders while guarding against depth-bias divergence.
        let retainedRatio = Double(prepassGreen) / Double(baseGreen)
        XCTAssertGreaterThan(retainedRatio, 0.90,
                             "Depth prepass dropped \(baseGreen - prepassGreen)/\(baseGreen) sloped opaque pixels (retained \(String(format: "%.1f%%", retainedRatio * 100)))")
    }

    /// Closed cloth 4 mm or more above skin that faces the camera (#576).
    func testSteepClothHidesTheSkinJustUnderIt() throws {
        try ensureDevice()
        for (cloth, skin, legacy) in [("Robe", "Torso", false), ("Tops_01_CLOTH", "Body_00_SKIN", true)] {
            for reverseZ in [false, true] {
                for depthPrepass in [false, true] {
                    let context = "legacy=\(legacy) reverseZ=\(reverseZ) prepass=\(depthPrepass)"
                    let model = try makeDoubleWalledCylinderModel(doubleSided: true, outlineWidth: 0, skinned: false)
                    let template = model.meshes[0].primitives[0]
                    func quad(_ z: (Float) -> Float, halfWidth: Float, material: Int) -> VRMPrimitive {
                        var vertices = Array(template.interleavedVertices().prefix(4))
                        for (i, xy) in [(-1, -1), (-1, 1), (1, -1), (1, 1)].enumerated() {
                            let x = Float(xy.0) * halfWidth
                            vertices[i].position = SIMD3(x, Float(xy.1) * 0.2, z(x))
                            vertices[i].normal = [0, 0, 1]
                        }
                        let primitive = VRMPrimitive()
                        primitive.uploadVertices(vertices, device: device)
                        primitive.uploadIndices([UInt16(0), 2, 1, 1, 2, 3], device: device)
                        primitive.localMin = [-0.3, -0.2, 0]
                        primitive.localMax = [0.3, 0.2, 0.7]
                        primitive.primitiveType = .triangle
                        primitive.hasNormals = true
                        primitive.materialIndex = material
                        return primitive
                    }
                    model.meshes[0].primitives = [
                        quad({ _ in 0 }, halfWidth: 0.1, material: 1),
                        quad({ 0.004 + ($0 + 0.1) * 3 }, halfWidth: 0.1, material: 0),
                    ]
                    let colors: [(String, SIMD3<Float>)] = [(cloth, [0.2, 0.9, 0.2]), (skin, [1, 0.1, 0.1])]
                    model.materials = try colors.map { name, color in
                        let json = """
                        {"name":"\(name)","doubleSided":true,
                         "pbrMetallicRoughness":{"baseColorFactor":[\(color.x),\(color.y),\(color.z),1.0]}}
                        """
                        let material = VRMMaterial(
                            from: try JSONDecoder().decode(GLTFMaterial.self, from: Data(json.utf8)),
                            textures: [], vrm0MaterialProperty: nil, vrmVersion: .v1_0)
                        let mtoon = VRMMToonMaterial()
                        mtoon.shadeColorFactor = color
                        material.mtoon = mtoon
                        return material
                    }

                    let pixels = try renderScene(model: model, reverseZ: reverseZ,
                                                 depthPrepass: depthPrepass, legacyHeuristics: legacy)
                    let all = 0..<Self.renderSize
                    XCTAssertGreaterThan(countColor(pixels, .green, xRange: all, yRange: all), 500, context)
                    XCTAssertEqual(countColor(pixels, .red, xRange: all, yRange: all), 0, context)
                }
            }
        }
    }

    // MARK: - Core assertion

    private func assertNoInnerLiningPunchThrough(doubleSided: Bool, reverseZ: Bool, skinned: Bool) throws {
        // Render the exact same geometry with outlines OFF to obtain the ground-truth
        // outer-shell pixel mask, then with outlines ON (`outlineWidth = 0.00065` m,
        // matching VRMAuthorKit's `pencil-skirt-v1`) to verify that ZERO outer-shell
        // pixels are overwritten by the inner lining's outline pass.
        let noOutlineModel = try makeDoubleWalledCylinderModel(
            doubleSided: doubleSided, outlineWidth: 0.0, skinned: skinned)
        let outlinedModel = try makeDoubleWalledCylinderModel(
            doubleSided: doubleSided, outlineWidth: 0.00065, skinned: skinned)

        let baseline = try renderScene(model: noOutlineModel, reverseZ: reverseZ, depthPrepass: false)
        let outlined = try renderScene(model: outlinedModel, reverseZ: reverseZ, depthPrepass: false)

        let yStart = Self.renderSize / 2 - 24
        let yEnd = Self.renderSize / 2 + 24

        var baselineGreen = 0
        var punchedThrough = 0
        var silhouetteRed = 0
        for y in yStart..<yEnd {
            for x in 0..<Self.renderSize {
                let idx = (y * Self.renderSize + x) * 4
                let baseClass = classify(baseline, idx)
                let outClass = classify(outlined, idx)
                if baseClass == .green {
                    baselineGreen += 1
                    if outClass == .red {
                        punchedThrough += 1
                    }
                } else if outClass == .red {
                    silhouetteRed += 1
                }
            }
        }

        XCTAssertGreaterThan(baselineGreen, 500,
                             "Scaffolding: expected substantial outer cloth coverage, got \(baselineGreen)")
        XCTAssertGreaterThan(silhouetteRed, 10,
                             "Silhouette outline must still render outside the cylinder (doubleSided=\(doubleSided), reverseZ=\(reverseZ), skinned=\(skinned))")
        XCTAssertEqual(punchedThrough, 0,
                       "Inner lining outline punched through \(punchedThrough)/\(baselineGreen) outer-shell pixels (doubleSided=\(doubleSided), reverseZ=\(reverseZ), skinned=\(skinned))")
    }

    // MARK: - Scene construction

    /// Double-walled cylinder matching VRMAuthorKit's `pencil-skirt-v1`:
    /// outward-wound outer shell (R = 0.14 m) + inward-wound inner lining
    /// (R = 0.136 m, 4 mm inside) sharing one MToon cloth material.
    private func makeDoubleWalledCylinderModel(
        doubleSided: Bool,
        outlineWidth: Float,
        skinned: Bool
    ) throws -> VRMModel {
        let gltfJSON: String
        if skinned {
            gltfJSON = """
            {"asset":{"version":"2.0"},"scene":0,
             "scenes":[{"nodes":[0]}],
             "nodes":[{"name":"root"},{"name":"joint0"},{"name":"skirt","mesh":0,"skin":0}]}
            """
        } else {
            gltfJSON = """
            {"asset":{"version":"2.0"},"scene":0,
             "scenes":[{"nodes":[0]}],
             "nodes":[{"name":"skirt","mesh":0}]}
            """
        }
        let gltf = try JSONDecoder().decode(GLTFDocument.self, from: gltfJSON.data(using: .utf8)!)
        let model = VRMModel(
            specVersion: .v1_0,
            meta: VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/"),
            humanoid: nil,
            gltf: gltf
        )
        for (i, gltfNode) in (gltf.nodes ?? []).enumerated() {
            model.nodes.append(VRMNode(index: i, gltfNode: gltfNode))
        }
        if skinned {
            let root = model.nodes[0]
            model.nodes[1].parent = root
            root.children.append(model.nodes[1])
            model.nodes[2].parent = root
            root.children.append(model.nodes[2])
            model.nodes[2].mesh = 0
            model.nodes[2].skin = 0
            root.updateWorldTransform()

            let skin = VRMSkin(name: "skirt_skin")
            skin.joints = [model.nodes[1]]
            skin.inverseBindMatrices = [matrix_identity_float4x4]
            model.skins = [skin]
        } else {
            model.nodes[0].updateWorldTransform()
        }

        let segments = 48
        let halfHeight: Float = 0.25
        let outerRadius: Float = 0.14
        let innerRadius: Float = 0.136 // 4 mm wall separation

        var verts: [VRMVertex] = []
        var indices: [UInt16] = []

        func appendShell(radius: Float, outward: Bool) {
            let base = UInt16(verts.count)
            for s in 0...segments {
                let theta = (Float(s) / Float(segments)) * 2.0 * .pi
                let nx = cos(theta)
                let nz = sin(theta)
                let nSign: Float = outward ? 1.0 : -1.0
                let normal = SIMD3<Float>(nx * nSign, 0, nz * nSign)

                var bot = VRMVertex()
                bot.position = SIMD3<Float>(radius * nx, -halfHeight, radius * nz)
                bot.normal = normal
                bot.texCoord = SIMD2<Float>(Float(s) / Float(segments), 0)
                bot.color = SIMD4<Float>(1, 1, 1, 1)
                if skinned {
                    bot.joints = SIMD4<UInt32>(0, 0, 0, 0)
                    bot.weights = SIMD4<Float>(1, 0, 0, 0)
                }

                var top = VRMVertex()
                top.position = SIMD3<Float>(radius * nx, halfHeight, radius * nz)
                top.normal = normal
                top.texCoord = SIMD2<Float>(Float(s) / Float(segments), 1)
                top.color = SIMD4<Float>(1, 1, 1, 1)
                if skinned {
                    top.joints = SIMD4<UInt32>(0, 0, 0, 0)
                    top.weights = SIMD4<Float>(1, 0, 0, 0)
                }

                verts.append(bot)
                verts.append(top)
            }

            for s in 0..<segments {
                let b0 = base + UInt16(s * 2)
                let t0 = b0 + 1
                let b1 = b0 + 2
                let t1 = b0 + 3
                if outward {
                    // Counter-clockwise when viewed from outside (+normal).
                    indices.append(contentsOf: [b0, t0, t1, b0, t1, b1])
                } else {
                    // Counter-clockwise when viewed from inside (-normal).
                    indices.append(contentsOf: [b0, t1, t0, b0, b1, t1])
                }
            }
        }

        appendShell(radius: outerRadius, outward: true)
        appendShell(radius: innerRadius, outward: false)

        let primitive = VRMPrimitive()
        primitive.uploadVertices(verts, device: device)
        primitive.localMin = SIMD3<Float>(-outerRadius, -halfHeight, -outerRadius)
        primitive.localMax = SIMD3<Float>( outerRadius,  halfHeight,  outerRadius)
        primitive.indexBuffer = device.makeBuffer(
            bytes: indices,
            length: indices.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        )
        primitive.indexCount = indices.count
        primitive.indexType = .uint16
        primitive.indexBufferOffset = 0
        primitive.primitiveType = .triangle
        primitive.hasNormals = true
        primitive.hasTexCoords = true
        primitive.hasColors = false
        primitive.hasJoints = skinned
        primitive.hasWeights = skinned
        primitive.requiredPaletteSize = skinned ? 1 : 0
        primitive.materialIndex = 0

        let mesh = VRMMesh(name: "pencil_skirt")
        mesh.primitives = [primitive]
        model.meshes = [mesh]

        let matJSON = """
        {"name":"Bottoms_01_CLOTH","alphaMode":"OPAQUE","doubleSided":\(doubleSided ? "true" : "false"),
         "pbrMetallicRoughness":{"baseColorFactor":[0.2,0.9,0.2,1.0]}}
        """
        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: matJSON.data(using: .utf8)!)
        let material = VRMMaterial(from: gltfMat, textures: [], vrm0MaterialProperty: nil, vrmVersion: .v1_0)
        material.doubleSided = doubleSided
        let mtoon = VRMMToonMaterial()
        mtoon.shadeColorFactor = SIMD3<Float>(0.2, 0.9, 0.2)
        mtoon.outlineWidthMode = outlineWidth > 0 ? .worldCoordinates : .none
        mtoon.outlineWidthFactor = outlineWidth
        mtoon.outlineColorFactor = SIMD3<Float>(1.0, 0.0, 0.0)
        mtoon.outlineLightingMixFactor = 0.0
        material.mtoon = mtoon
        model.materials = [material]

        return model
    }

    private func renderScene(model: VRMModel, reverseZ: Bool, depthPrepass: Bool, folded: Bool = false,
                             legacyHeuristics: Bool = false) throws -> [UInt8] {
        var config = RendererConfig()
        config.sampleCount = folded ? 4 : 1
        config.strict = .off
        config.enableDepthPrepass = depthPrepass
        config.legacyMaterialHeuristics = legacyHeuristics

        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.useReverseZ = reverseZ
        renderer.outlineScale = 1.0
        renderer.setLight(0, direction: SIMD3<Float>(0, 0, -1), color: SIMD3<Float>(1, 1, 1), intensity: 1.0)
        renderer.disableLight(1)
        renderer.disableLight(2)
        renderer.setAmbientColor(SIMD3<Float>(1, 1, 1))

        let proj = RenderTestSupport.makePerspective(
            fovRadians: 45.0 * .pi / 180.0,
            aspect: 1.0,
            near: 0.05,
            far: 50.0
        )
        renderer.projectionMatrix = reverseZ ? reverseZProjection(proj) : proj
        renderer.viewMatrix = RenderTestSupport.makeLookAt(
            eye: SIMD3<Float>(0, 0, 2.8),
            center: SIMD3<Float>(0, 0, 0),
            up: SIMD3<Float>(0, 1, 0)
        )

        if folded {
            var ortho = float4x4(diagonal: SIMD4<Float>(8, 8, -0.1, 1))
            if reverseZ { ortho = reverseZProjection(ortho) }
            renderer.projectionMatrix = ortho
        }

        let size = Self.renderSize
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: size, height: size, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false)
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private

        guard let colorTex = device.makeTexture(descriptor: colorDesc),
              let depthTex = device.makeTexture(descriptor: depthDesc),
              let queue = device.makeCommandQueue(),
              let cb = queue.makeCommandBuffer() else {
            throw XCTSkip("Could not allocate Metal render targets")
        }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = colorTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        rpd.colorAttachments[0].storeAction = .store
        var colorTarget = colorTex
        var depthTarget = depthTex
        if folded {
            colorDesc.storageMode = .private
            for descriptor in [colorDesc, depthDesc] {
                descriptor.textureType = .type2DMultisample
                descriptor.sampleCount = 4
                descriptor.usage = .renderTarget
            }
            colorTarget = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))
            depthTarget = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))
            rpd.colorAttachments[0].texture = colorTarget
            rpd.colorAttachments[0].resolveTexture = colorTex
            rpd.colorAttachments[0].storeAction = .multisampleResolve
        }
        rpd.depthAttachment.texture = depthTarget
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.clearDepth = reverseZ ? 0.0 : 1.0
        rpd.depthAttachment.storeAction = .dontCare

        renderer.drawOffscreen(to: colorTarget, depth: depthTarget, commandBuffer: cb, renderPassDescriptor: rpd)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        var bytes = [UInt8](repeating: 0, count: size * size * 4)
        colorTex.getBytes(&bytes, bytesPerRow: size * 4, from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        return bytes
    }

    private func reverseZProjection(_ p: float4x4) -> float4x4 {
        var r = p
        r.columns.0.z = p.columns.0.w - p.columns.0.z
        r.columns.1.z = p.columns.1.w - p.columns.1.z
        r.columns.2.z = p.columns.2.w - p.columns.2.z
        r.columns.3.z = p.columns.3.w - p.columns.3.z
        return r
    }

    private enum PixelClass { case clear, red, green, other }

    private func classify(_ bytes: [UInt8], _ index: Int) -> PixelClass {
        let b = Int(bytes[index]), g = Int(bytes[index + 1]), r = Int(bytes[index + 2])
        if r < 12 && g < 12 && b < 12 { return .clear }
        if r > g + 30 && r > b + 30 { return .red }
        if g > r + 30 && g > b + 30 { return .green }
        return .other
    }

    private func countColor(_ bytes: [UInt8], _ wanted: PixelClass, xRange: Range<Int>, yRange: Range<Int>) -> Int {
        var total = 0
        for y in yRange {
            for x in xRange {
                if classify(bytes, (y * Self.renderSize + x) * 4) == wanted { total += 1 }
            }
        }
        return total
    }
}
