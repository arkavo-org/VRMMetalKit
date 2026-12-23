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
@testable import GLTFMetalKit

/// References that point outside their array must be ignored, whether they are
/// past the end or negative. They must never reach a subscript on the CPU or an
/// unchecked read on the GPU.
final class GLTFInvalidIndexTests: XCTestCase {

    private static let invalidIndices = [-1, Int.min, 99]

    func testLoadsValidReferences() async throws {
        let asset = try await load(Indices())
        for draws in [asset.drawCalls, asset.drawCalls(animationIndex: 0, time: 0)] {
            XCTAssertEqual(draws.count, 1)
            XCTAssertEqual(draws.first?.mesh.isSkinned, true)
            XCTAssertEqual(draws.first?.skinPalette?.count, 1)
            XCTAssertEqual(draws.first?.material.uniforms.metallicFactor, 0.25)
        }
        XCTAssertEqual(asset.lights.count, 1)
        XCTAssertEqual(asset.animations.first?.channels.count, 1)
    }

    func testInvalidMeshDrawsNothing() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(mesh: index))
            XCTAssertTrue(asset.drawCalls.isEmpty, "mesh \(index)")
            XCTAssertTrue(asset.drawCalls(animationIndex: 0, time: 0).isEmpty, "mesh \(index)")
        }
    }

    func testInvalidSkinDrawsWithoutPalette() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(skin: index))
            for draws in [asset.drawCalls, asset.drawCalls(animationIndex: 0, time: 0)] {
                XCTAssertEqual(draws.count, 1, "skin \(index)")
                XCTAssertNil(draws.first?.skinPalette, "skin \(index)")
            }
        }
    }

    func testInvalidJointUsesIdentityAndKeepsBoundsFinite() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(joint: index))
            for draws in [asset.drawCalls, asset.drawCalls(animationIndex: 0, time: 0)] {
                XCTAssertEqual(draws.first?.skinPalette, [matrix_identity_float4x4], "joint \(index)")
            }
            XCTAssertEqual(asset.worldBounds.min, SIMD3<Float>(-1, -1, -1), "joint \(index)")
            XCTAssertEqual(asset.worldBounds.max, SIMD3<Float>(1, 1, 1), "joint \(index)")
        }
    }

    func testInvalidMaterialUsesDefault() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(material: index))
            for draws in [asset.drawCalls, asset.drawCalls(animationIndex: 0, time: 0)] {
                XCTAssertEqual(draws.count, 1, "material \(index)")
                XCTAssertEqual(draws.first?.material.uniforms.metallicFactor,
                               GLTFMaterialUniforms().metallicFactor, "material \(index)")
            }
        }
    }

    func testInvalidLightIsIgnored() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(light: index))
            XCTAssertTrue(asset.lights.isEmpty, "light \(index)")
            XCTAssertEqual(asset.drawCalls.count, 1, "light \(index)")
        }
    }

    func testInvalidAnimationSamplerDropsChannel() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(animationSampler: index))
            XCTAssertEqual(asset.animations.first?.channels.count, 0, "sampler \(index)")
            XCTAssertEqual(asset.drawCalls(animationIndex: 0, time: 0).count, 1, "sampler \(index)")
        }
    }

    func testInvalidAnimationTargetIsIgnored() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(animationTarget: index))
            XCTAssertEqual(asset.drawCalls(animationIndex: 0, time: 0).count, 1, "target \(index)")
        }
    }

    func testInvalidTextureIsIgnored() async throws {
        for index in Self.invalidIndices {
            let asset = try await load(Indices(texture: index))
            XCTAssertEqual(asset.drawCalls.count, 1, "texture \(index)")
            XCTAssertNil(asset.drawCalls.first?.material.baseColorTexture, "texture \(index)")
        }
    }

    // MARK: - Skin palette coverage

    func testSkinnedDrawNeedsPaletteCoveringItsJoints() async throws {
        let cases: [(name: String, indices: Indices, drawable: Bool)] = [
            ("valid", Indices(), true),
            ("missing skin", Indices(skin: -1), false),
            ("joint past palette", Indices(vertexJoint: 1), false),
            ("unweighted joint past palette", Indices(unweightedVertexJoint: 200), true),
        ]
        for (name, indices, drawable) in cases {
            let asset = try await load(indices)
            for draws in [asset.drawCalls, asset.drawCalls(animationIndex: 0, time: 0)] {
                XCTAssertEqual(draws.map(\.hasRequiredSkinPalette), [drawable], name)
            }
        }
    }

    func testMorphedSkinnedDrawKeepsJointRequirement() async throws {
        let asset = try await load(Indices(vertexJoint: 1, morphWeight: 1))
        let draw = try XCTUnwrap(asset.drawCalls(animationIndex: 0, time: 0).first)
        XCTAssertFalse(draw.mesh.vertexBuffer === asset.drawCalls[0].mesh.vertexBuffer)
        XCTAssertFalse(draw.hasRequiredSkinPalette)
    }

    /// Without the palette check this aborts under `MTL_DEBUG_LAYER=1`.
    func testInvalidSkinRendersNothing() async throws {
        let covered = try await render(load(Indices(skin: -1)))
        XCTAssertEqual(covered, 0)
    }

    /// 64 joints fill the 4 KB that `setVertexBytes` accepts. Binding a larger
    /// palette that way aborts under `MTL_DEBUG_LAYER=1`.
    func testRendersSkinsOfAnySize() async throws {
        let expected = try await render(load(Indices()))
        XCTAssertGreaterThan(expected, 0)
        for count in [64, 65, 256] {
            let asset = try await load(Indices(jointCount: count, vertexJoint: UInt8(count - 1)))
            XCTAssertEqual(asset.drawCalls.first?.skinPalette?.count, count)
            let covered = try await render(asset)
            XCTAssertEqual(covered, expected, "\(count) joints")
        }
    }

    // MARK: - Triangle indices

    func testValidTriangleIndicesDraw() async throws {
        let asset = try await load(Indices(triangle: [2, 1, 0]))
        XCTAssertEqual(asset.drawCalls.map(\.mesh.indexCount), [3])
    }

    func testTriangleIndicesPastVerticesDrawNothing() async throws {
        for triangle: [UInt32] in [[0, 1, 3], [0, 1, 0xFFFF], [0, 1, 0x1_0000], [0, 1, .max]] {
            let asset = try await load(Indices(triangle: triangle))
            XCTAssertTrue(asset.drawCalls.isEmpty, "\(triangle)")
            XCTAssertTrue(asset.drawCalls(animationIndex: 0, time: 0).isEmpty, "\(triangle)")
        }
    }

    // MARK: - Helpers

    /// Draws the asset with an identity camera and returns the covered pixel count.
    private func render(_ asset: GLTFAsset) async throws -> Int {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let renderer = try GLTFRenderer(device: device)
        let pipelines = try renderer.makePipelineStates(colorFormat: .bgra8Unorm, depthFormat: .depth32Float)
        let depthState = try XCTUnwrap(device.makeDepthStencilState(descriptor: MTLDepthStencilDescriptor()))
        let size = 16

        func target(_ format: MTLPixelFormat, _ storage: MTLStorageMode) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: format, width: size, height: size, mipmapped: false)
            descriptor.usage = .renderTarget
            descriptor.storageMode = storage
            return try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        }
        let color = try target(.bgra8Unorm, .shared)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = try target(.depth32Float, .private)
        pass.depthAttachment.loadAction = .clear

        let commandBuffer = try XCTUnwrap(device.makeCommandQueue()?.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeRenderCommandEncoder(descriptor: pass))
        renderer.encodeOpaqueDrawCalls(
            asset.drawCalls,
            scene: GLTFSceneState(
                viewProjection: matrix_identity_float4x4,
                cameraPosition: SIMD3<Float>(0, 0, 1),
                lightDirection: SIMD3<Float>(0, 0, -1),
                lightColor: SIMD3<Float>(1, 1, 1)
            ),
            pipelineStates: pipelines,
            depthState: depthState,
            encoder: encoder
        )
        encoder.endEncoding()
        commandBuffer.commit()
        await commandBuffer.completed()
        XCTAssertNil(commandBuffer.error)

        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        color.getBytes(&pixels, bytesPerRow: size * 4,
                       from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        return stride(from: 3, to: pixels.count, by: 4).count { pixels[$0] > 0 }
    }

    private struct Indices {
        var mesh = 0
        var skin = 0
        var joint = 0
        var jointCount = 1
        var material = 0
        var light = 0
        var animationSampler = 0
        var animationTarget = 0
        var texture: Int?
        /// `JOINTS_0.x`, which carries the full weight.
        var vertexJoint: UInt8 = 0
        /// `JOINTS_0.y`, which has zero weight.
        var unweightedVertexJoint: UInt8 = 0
        var morphWeight: Float?
        var triangle: [UInt32]?
    }

    /// Loads one node with a skinned triangle, a light and a one-key animation.
    private func load(_ indices: Indices) async throws -> GLTFAsset {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available (CI without GPU)")
        }
        let baseColor = indices.texture.map { #","baseColorTexture":{"index":\#($0)}"# } ?? ""
        let targets = indices.morphWeight == nil ? "" : #","targets":[{"POSITION":0}]"#
        let weights = indices.morphWeight.map { #","weights":[\#($0)]"# } ?? ""
        let triangle = indices.triangle == nil ? "" : #","indices":5"#
        let joints = [Int](repeating: indices.joint, count: indices.jointCount)
        let json = """
        {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"mesh":\(indices.mesh),"skin":\(indices.skin),
            "extensions":{"KHR_lights_punctual":{"light":\(indices.light)}}}],
        "meshes":[{"primitives":[{"material":\(indices.material),
            "attributes":{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2}\(targets)\(triangle)}]\(weights)}],
        "skins":[{"joints":\(joints)}],
        "materials":[{"pbrMetallicRoughness":{"metallicFactor":0.25\(baseColor)}}],
        "animations":[{"samplers":[{"input":3,"output":4}],
            "channels":[{"sampler":\(indices.animationSampler),
                "target":{"node":\(indices.animationTarget),"path":"translation"}}]}],
        "extensionsUsed":["KHR_lights_punctual"],
        "extensions":{"KHR_lights_punctual":{"lights":[{"type":"point"}]}},
        "buffers":[{"byteLength":124}],
        "bufferViews":[{"buffer":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":12},
            {"buffer":0,"byteOffset":48,"byteLength":48},{"buffer":0,"byteOffset":96,"byteLength":4},
            {"buffer":0,"byteOffset":100,"byteLength":12},
            {"buffer":0,"byteOffset":112,"byteLength":12}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
            {"bufferView":1,"componentType":5121,"count":3,"type":"VEC4"},
            {"bufferView":2,"componentType":5126,"count":3,"type":"VEC4"},
            {"bufferView":3,"componentType":5126,"count":1,"type":"SCALAR"},
            {"bufferView":4,"componentType":5126,"count":1,"type":"VEC3"},
            {"bufferView":5,"componentType":5125,"count":3,"type":"SCALAR"}]}
        """

        var bin = Data()
        func append(_ floats: [Float]) {
            floats.withUnsafeBytes { bin.append(contentsOf: $0) }
        }
        append([0, 0, 0, 1, 0, 0, 0, 1, 0])
        for _ in 0..<3 { bin.append(contentsOf: [indices.vertexJoint, indices.unweightedVertexJoint, 0, 0]) }
        append([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0])
        append([0])
        append([0, 0, 0])
        (indices.triangle ?? [0, 0, 0]).withUnsafeBytes { bin.append(contentsOf: $0) }

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("invalid-index-\(UUID().uuidString).glb")
        try Self.glb(json: json, bin: bin).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try await GLTFAssetLoader().load(from: url, device: device)
    }

    private static func glb(json: String, bin: Data) -> Data {
        var chunk = Data(json.utf8)
        while chunk.count % 4 != 0 { chunk.append(0x20) }
        var data = Data()
        func append(_ words: [UInt32]) {
            for word in words {
                withUnsafeBytes(of: word.littleEndian) { data.append(contentsOf: $0) }
            }
        }
        append([0x46546C67, 2, UInt32(28 + chunk.count + bin.count)])
        append([UInt32(chunk.count), 0x4E4F534A])
        data.append(chunk)
        append([UInt32(bin.count), 0x004E4942])
        data.append(bin)
        return data
    }
}
