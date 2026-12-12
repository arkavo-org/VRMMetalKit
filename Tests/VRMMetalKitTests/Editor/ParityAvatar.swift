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
import CoreGraphics
import Foundation
import GLTFCore
import ImageIO
import Metal
import XCTest
import simd
@testable import VRMMetalKit

/// A complete VRM 1.0 file built in memory: spheres and cards covering each MToon feature
/// the preview has to match, with the same pixels available as PNG and as raw RGBA8.
struct ParityAvatar {
    /// Material settings a test edits live, then writes into a file.
    struct Look: Sendable {
        var tint: [Double] = [0.9, 0.7, 0.6, 1]
        var shade: [Double] = [0.5, 0.3, 0.35]
        var toony = 0.7
        var rim: [Double] = [0.2, 0.25, 0.4]
        var outlineWidth = 0.008
        var cutoff = 0.5
        var maskAlphaMode = "MASK"
        /// Colour of the detail pattern in the base texture.
        var pattern: SIMD3<UInt8> = [230, 120, 90]

        static let edited = Look(
            tint: [0.4, 0.8, 0.9, 1], shade: [0.1, 0.4, 0.3], toony: 0.95, rim: [0.8, 0.1, 0.1],
            outlineWidth: 0.02, cutoff: 0.3, pattern: [40, 200, 160])
    }

    struct Image { let name: String; let width: Int; let height: Int; let rgba: Data }

    /// Material order, which is also the mesh and primitive order.
    static let materials = ["Skin", "Matcap", "Rim", "Outline", "Mask", "EyeWhite", "Iris", "Brow", "HairBlend", "HairZWrite"]
    static func material(_ name: String) -> Int { materials.firstIndex(of: name)! }
    /// Texture order.
    static let base = 0, shade = 1, matcap = 2, strand = 3, maskStrand = 4

    let look: Look
    let json: Data
    let bin: Data
    let images: [Image]

    init(_ look: Look = Look()) throws {
        self.look = look
        let pictures = Self.images(look)
        images = pictures
        var bin = Data()
        var views: [[String: Any]] = []
        func view(_ data: Data) -> Int {
            while bin.count % 4 != 0 { bin.append(0) }
            views.append(["buffer": 0, "byteOffset": bin.count, "byteLength": data.count])
            bin.append(data)
            return views.count - 1
        }
        var accessors: [[String: Any]] = []
        func accessor(_ data: Data, _ type: String, _ component: Int, _ count: Int, _ bounds: [String: Any] = [:]) -> Int {
            accessors.append(["bufferView": view(data), "componentType": component, "count": count, "type": type]
                .merging(bounds) { $1 })
            return accessors.count - 1
        }
        func geometry(_ source: (vertices: [VRMVertex], indices: [UInt16])) -> [String: Any] {
            func floats(_ read: (VRMVertex) -> [Float]) -> Data {
                source.vertices.flatMap(read).withUnsafeBytes { Data($0) }
            }
            let points = source.vertices.map(\.position)
            let low = points.reduce(points[0], simd_min), high = points.reduce(points[0], simd_max)
            let position = accessor(floats { [$0.position.x, $0.position.y, $0.position.z] }, "VEC3", 5126, points.count, [
                "min": [Double(low.x), Double(low.y), Double(low.z)], "max": [Double(high.x), Double(high.y), Double(high.z)],
            ])
            let normal = accessor(floats { [$0.normal.x, $0.normal.y, $0.normal.z] }, "VEC3", 5126, points.count)
            let uv = accessor(floats { [$0.texCoord.x, $0.texCoord.y] }, "VEC2", 5126, points.count)
            let indices = accessor(source.indices.withUnsafeBytes { Data($0) }, "SCALAR", 5123, source.indices.count)
            return ["attributes": ["POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv], "indices": indices]
        }

        let ball = geometry(EditorFixture.sphere(center: .zero, radius: 0.22, segments: 32))
        let card = geometry(EditorFixture.card(center: .zero, size: [0.4, 0.4], z: 0))
        // name, geometry, position
        let parts: [(String, [String: Any], [Double])] = [
            ("Skin", ball, [-0.6, 1.5, 0]), ("Matcap", ball, [0, 1.5, 0]), ("Rim", ball, [0.6, 1.5, 0]),
            ("Outline", ball, [-0.6, 0.9, 0]), ("Mask", card, [0, 0.9, 0]),
            // A layered eye with a brow and two kinds of translucent fringe in front.
            ("EyeWhite", card, [0.6, 0.9, 0]), ("Iris", card, [0.6, 0.9, 0.002]), ("Brow", card, [0.6, 1.02, 0.004]),
            ("HairBlend", card, [0.5, 0.95, 0.1]), ("HairZWrite", card, [0.7, 0.9, 0.15]),
        ]
        var nodes: [[String: Any]] = [], meshes: [[String: Any]] = []
        for (index, part) in parts.enumerated() {
            precondition(part.0 == Self.materials[index])
            nodes.append(["name": part.0, "mesh": index, "translation": part.2])
            var primitive = part.1
            primitive["material"] = index
            meshes.append(["name": part.0, "primitives": [primitive]])
        }
        // A minimal humanoid so the file is a valid VRM.
        let bones = ["hips", "spine", "head", "leftUpperArm", "leftLowerArm", "leftHand", "rightUpperArm", "rightLowerArm",
                     "rightHand", "leftUpperLeg", "leftLowerLeg", "leftFoot", "rightUpperLeg", "rightLowerLeg", "rightFoot"]
        let firstBone = nodes.count
        for bone in bones { nodes.append(["name": bone]) }
        nodes[firstBone]["children"] = Array((firstBone + 1)..<(firstBone + bones.count))

        let imageViews = try pictures.map { try view(Self.png($0)) }
        let document: [String: Any] = [
            "asset": ["version": "2.0", "generator": "VRMMetalKit parity fixture"],
            "extensionsUsed": ["VRMC_vrm", "VRMC_materials_mtoon"],
            "scene": 0, "scenes": [["nodes": Array(0...firstBone)]],
            "nodes": nodes, "meshes": meshes, "accessors": accessors, "bufferViews": views,
            "buffers": [["byteLength": bin.count]],
            "images": zip(pictures, imageViews).map { ["name": $0.name, "mimeType": "image/png", "bufferView": $1] as [String: Any] },
            "samplers": [["magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497]],
            "textures": pictures.indices.map { ["source": $0, "sampler": 0, "name": pictures[$0].name] as [String: Any] },
            "materials": Self.materialsJSON(look),
            "extensions": ["VRMC_vrm": [
                "specVersion": "1.0",
                "meta": ["name": "Parity", "version": "1", "authors": ["VRMMetalKit"], "licenseUrl": "https://vrm.dev/licenses/1.0/"],
                "humanoid": ["humanBones": Dictionary(uniqueKeysWithValues: bones.enumerated().map { ($1, ["node": firstBone + $0]) })],
            ]],
        ]
        json = try JSONSerialization.data(withJSONObject: document, options: [.sortedKeys])
        self.bin = bin
    }

    private static func materialsJSON(_ look: Look) -> [[String: Any]] {
        func material(
            _ name: String, color: [Double], texture: Int? = base, alphaMode: String = "OPAQUE",
            mtoon: [String: Any] = [:], extra: [String: Any] = [:]
        ) -> [String: Any] {
            var pbr: [String: Any] = ["baseColorFactor": color, "metallicFactor": 0, "roughnessFactor": 1]
            if let texture { pbr["baseColorTexture"] = ["index": texture] }
            let defaults: [String: Any] = [
                "specVersion": "1.0", "shadeColorFactor": look.shade, "shadingToonyFactor": look.toony,
                "shadingShiftFactor": -0.05, "giEqualizationFactor": 0.9,
            ]
            return ["name": name, "pbrMetallicRoughness": pbr, "alphaMode": alphaMode, "doubleSided": false,
                    "extensions": ["VRMC_materials_mtoon": defaults.merging(mtoon) { $1 }]].merging(extra) { $1 }
        }
        return [
            material("Skin", color: look.tint, mtoon: ["shadeMultiplyTexture": ["index": shade]]),
            material("Matcap", color: look.tint, mtoon: ["matcapFactor": [1, 1, 1], "matcapTexture": ["index": matcap]]),
            material("Rim", color: look.tint, mtoon: [
                "parametricRimColorFactor": look.rim, "parametricRimFresnelPowerFactor": 3, "parametricRimLiftFactor": 0.1,
                "rimLightingMixFactor": 0.5,
            ]),
            material("Outline", color: look.tint, mtoon: [
                "outlineWidthMode": "worldCoordinates", "outlineWidthFactor": look.outlineWidth,
                "outlineColorFactor": [0.1, 0.05, 0.2], "outlineLightingMixFactor": 0.3,
            ]),
            material("Mask", color: look.tint, texture: maskStrand, alphaMode: look.maskAlphaMode,
                     extra: look.maskAlphaMode == "MASK" ? ["alphaCutoff": look.cutoff] : [:]),
            material("EyeWhite", color: [1, 1, 1, 1], texture: nil),
            material("Iris", color: [0.2, 0.5, 0.9, 1], texture: strand, alphaMode: "MASK", extra: ["alphaCutoff": 0.6]),
            material("Brow", color: [0.3, 0.2, 0.1, 0.9], texture: strand, alphaMode: "BLEND",
                     mtoon: ["renderQueueOffsetNumber": -1]),
            material("HairBlend", color: look.tint, texture: strand, alphaMode: "BLEND"),
            material("HairZWrite", color: [0.7, 0.3, 0.6, 0.7], texture: strand, alphaMode: "BLEND",
                     mtoon: ["transparentWithZWrite": true, "renderQueueOffsetNumber": 1]),
        ]
    }

    private static func images(_ look: Look) -> [Image] {
        // Soft strands over transparent green texels, which must never show.
        func strands(_ x: Int, _ y: Int) -> SIMD4<UInt8> {
            let t = Float(x % 32) / 31, alpha = max(0, 1 - abs(t - 0.5) * 2.6)
            return alpha == 0 ? [0, 255, 0, 0] : [240, 225, 210, UInt8(alpha * 255)]
        }
        func image(_ name: String, _ side: Int, _ pixel: (Int, Int) -> SIMD4<UInt8>) -> Image {
            var data = Data(capacity: side * side * 4)
            for y in 0..<side { for x in 0..<side { let p = pixel(x, y); data.append(contentsOf: [p.x, p.y, p.z, p.w]) } }
            return Image(name: name, width: side, height: side, rgba: data)
        }
        return [
            image("base", 128) { x, y in
                (x / 8 + y / 8) % 2 == 0 ? [look.pattern.x, look.pattern.y, look.pattern.z, 255] : [250, 240, 225, 255]
            },
            image("shade", 64) { x, _ in x < 32 ? [200, 150, 160, 255] : [120, 130, 190, 255] },
            image("matcap", 64) { x, y in
                let dx = Float(x - 24), dy = Float(y - 20), d = min(1, (dx * dx + dy * dy).squareRoot() / 40)
                let v = UInt8((1 - d) * 120)
                return [v, v, UInt8(min(255, Int(v) + 20)), 255]
            },
            image("strand", 128, strands),
            image("mask-strand", 128, strands),
        ]
    }

    static func png(_ image: Image) throws -> Data {
        let space = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let provider = try XCTUnwrap(CGDataProvider(data: image.rgba as CFData))
        let cgImage = try XCTUnwrap(CGImage(
            width: image.width, height: image.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: image.width * 4,
            space: space, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue), provider: provider,
            decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let data = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(data, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return data as Data
    }

    /// The exported file.
    var glb: Data {
        func padded(_ data: Data, _ filler: UInt8) -> Data {
            data + Data(repeating: filler, count: (4 - data.count % 4) % 4)
        }
        let json = padded(self.json, 0x20), bin = padded(self.bin, 0)
        var data = Data()
        func append(_ value: UInt32) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        append(0x4654_6C67); append(2); append(UInt32(28 + json.count + bin.count))
        append(UInt32(json.count)); append(0x4E4F_534A); data.append(json)
        append(UInt32(bin.count)); append(0x004E_4942); data.append(bin)
        return data
    }

    /// Loads the file as a user would after export.
    func reload(_ device: MTLDevice) async throws -> VRMModel {
        try await VRMModel.load(from: glb, device: device)
    }

    /// Builds the model the way an authoring host does: parsed document, raw pixels, no PNG.
    func direct(_ device: MTLDevice) async throws -> VRMModel {
        let document = try JSONDecoder().decode(GLTFDocument.self, from: json)
        let textures = Dictionary(uniqueKeysWithValues: images.enumerated().map { index, image in
            (index, VRMPreloadedTexture(source: .rgba8(data: image.rgba, width: image.width, height: image.height)))
        })
        return try await VRMModel.load(
            document: document, binaryData: bin, device: device, options: VRMLoadingOptions(preloadedTextures: textures))
    }

    /// `true` when loading the file gives back the exact pixels written to it.
    static func decodesExactly(_ device: MTLDevice) async throws -> Bool {
        let avatar = try ParityAvatar()
        let model = try await avatar.reload(device)
        return try zip(avatar.images, model.textures).allSatisfy { image, texture in
            let texture = try XCTUnwrap(texture.mtlTexture)
            var pixels = Data(count: image.rgba.count)
            pixels.withUnsafeMutableBytes {
                texture.getBytes($0.baseAddress!, bytesPerRow: image.width * 4,
                                 from: MTLRegionMake2D(0, 0, image.width, image.height), mipmapLevel: 0)
            }
            return pixels == image.rgba
        }
    }
}
