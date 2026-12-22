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

import Foundation
import Metal
import XCTest
import simd
@testable import VRMMetalKit

@MainActor
final class EmbeddedHairStrandsTests: XCTestCase {
    private var device: MTLDevice!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    // MARK: - GLB Builders

    private func packGLB(json: [String: Any], bin: Data) throws -> Data {
        let jsonRaw = try JSONSerialization.data(withJSONObject: json, options: [])
        return try packGLB(jsonData: jsonRaw, bin: bin)
    }

    private func packGLB(jsonData: Data, bin: Data) throws -> Data {
        let jsonPad = (4 - (jsonData.count % 4)) % 4
        var jsonChunk = jsonData
        if jsonPad > 0 { jsonChunk.append(Data(repeating: 0x20, count: jsonPad)) }

        var binChunk = bin
        let binPad = (4 - (binChunk.count % 4)) % 4
        if binPad > 0 { binChunk.append(Data(repeating: 0x00, count: binPad)) }

        let totalLength = UInt32(12 + 8 + jsonChunk.count + 8 + binChunk.count)
        var glb = Data()
        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { glb.append(contentsOf: $0) }
        }
        appendU32(0x46546C67)
        appendU32(2)
        appendU32(totalLength)
        appendU32(UInt32(jsonChunk.count))
        appendU32(0x4E4F534A)
        glb.append(jsonChunk)
        appendU32(UInt32(binChunk.count))
        appendU32(0x004E4942)
        glb.append(binChunk)
        return glb
    }

    private func encodeStrandAssetToJSONObject(_ asset: VRMHairStrandAsset) throws -> [String: Any] {
        let data = try JSONEncoder().encode(asset)
        return try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    /// Builds a minimal renderable VRM 1.0 head + hair mesh with a 2-joint hair SpringBone chain
    /// (nodes 15 and 16 under Head node 2) and optional `extensions.ARKAVO_hair_strands`.
    private func makeSyntheticHairVRM(
        embeddedStrandsJSON: Any? = nil,
        declareInExtensionsUsed: Bool = true,
        declareInExtensionsRequired: Bool = false,
        springRootScale: [Float]? = nil,
        springRootTranslation: [Float] = [0.0, 0.08, 0.10],
        headColliderRadius: Float = 0.10
    ) throws -> Data {
        let positions: [Float] = [
            // Face quad (0..3)
            -0.09, 1.45, 0.08,
             0.09, 1.45, 0.08,
             0.09, 1.63, 0.08,
            -0.09, 1.63, 0.08,
            // Hair lock quad (4..7)
            -0.08, 1.46, 0.10,
             0.08, 1.46, 0.10,
             0.08, 1.64, 0.10,
            -0.08, 1.64, 0.10,
        ]
        let normals: [Float] = Array(repeating: [Float(0), Float(0), Float(1)], count: 8).flatMap { $0 }
        let uvs: [Float] = [
            0, 1, 1, 1, 1, 0, 0, 0,
            0, 1, 1, 1, 1, 0, 0, 0,
        ]
        let joints: [UInt16] = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            2, 1, 0, 0, 2, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
        ]
        let weights: [Float] = [
            1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
            0.7, 0.3, 0, 0, 0.7, 0.3, 0, 0, 0.8, 0.2, 0, 0, 0.8, 0.2, 0, 0,
        ]
        let faceIndices: [UInt16] = [0, 1, 2, 0, 2, 3]
        let hairIndices: [UInt16] = [4, 5, 6, 4, 6, 7]

        let ibms: [float4x4] = [
            float4x4(translation: SIMD3<Float>(0, -1.5, 0)),
            float4x4(translation: SIMD3<Float>(0, -1.58, -0.10)),
            float4x4(translation: SIMD3<Float>(0, -1.46, -0.10)),
        ]
        var ibmFloats: [Float] = []
        for m in ibms {
            for c in 0..<4 {
                ibmFloats.append(contentsOf: [m[c].x, m[c].y, m[c].z, m[c].w])
            }
        }

        var bin = Data()
        func appendBytes<T>(_ arr: [T]) -> (offset: Int, length: Int) {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            arr.withUnsafeBytes { bin.append(contentsOf: $0) }
            return (offset, arr.count * MemoryLayout<T>.stride)
        }
        let posV = appendBytes(positions)
        let nrmV = appendBytes(normals)
        let uvV = appendBytes(uvs)
        let jntV = appendBytes(joints)
        let wgtV = appendBytes(weights)
        let fIdxV = appendBytes(faceIndices)
        let hIdxV = appendBytes(hairIndices)
        let ibmV = appendBytes(ibmFloats)

        var springRootNode: [String: Any] = [
            "name": "HairSpring_0",
            "translation": springRootTranslation,
            "children": [16],
        ]
        if let springRootScale {
            springRootNode["scale"] = springRootScale
        }

        let nodes: [[String: Any]] = [
            ["name": "Hips", "translation": [0.0, 0.9, 0.0], "children": [1, 3, 6]],
            ["name": "Spine", "translation": [0.0, 0.3, 0.0], "children": [2, 9, 12]],
            ["name": "Head", "translation": [0.0, 0.3, 0.0], "children": [15]],
            ["name": "LeftUpperLeg", "translation": [0.1, -0.05, 0.0], "children": [4]],
            ["name": "LeftLowerLeg", "translation": [0.0, -0.4, 0.0], "children": [5]],
            ["name": "LeftFoot", "translation": [0.0, -0.4, 0.0]],
            ["name": "RightUpperLeg", "translation": [-0.1, -0.05, 0.0], "children": [7]],
            ["name": "RightLowerLeg", "translation": [0.0, -0.4, 0.0], "children": [8]],
            ["name": "RightFoot", "translation": [0.0, -0.4, 0.0]],
            ["name": "LeftUpperArm", "translation": [0.15, 0.2, 0.0], "children": [10]],
            ["name": "LeftLowerArm", "translation": [0.25, 0.0, 0.0], "children": [11]],
            ["name": "LeftHand", "translation": [0.25, 0.0, 0.0]],
            ["name": "RightUpperArm", "translation": [-0.15, 0.2, 0.0], "children": [13]],
            ["name": "RightLowerArm", "translation": [-0.25, 0.0, 0.0], "children": [14]],
            ["name": "RightHand", "translation": [-0.25, 0.0, 0.0]],
            springRootNode, // node 15
            ["name": "HairSpring_1", "translation": [0.0, -0.12, 0.0]], // node 16
            ["name": "AvatarMesh", "mesh": 0, "skin": 0], // node 17
        ]

        var extensionsUsed = ["VRMC_vrm", "VRMC_springBone", "VRMC_materials_mtoon"]
        var extensions: [String: Any] = [
            "VRMC_vrm": [
                "specVersion": "1.0",
                "meta": [
                    "name": "EmbeddedStrandAvatar",
                    "authors": ["Test"],
                    "licenseUrl": "https://vrm.dev/licenses/1.0/",
                ],
                "humanoid": [
                    "humanBones": [
                        "hips": ["node": 0],
                        "spine": ["node": 1],
                        "head": ["node": 2],
                        "leftUpperLeg": ["node": 3],
                        "leftLowerLeg": ["node": 4],
                        "leftFoot": ["node": 5],
                        "rightUpperLeg": ["node": 6],
                        "rightLowerLeg": ["node": 7],
                        "rightFoot": ["node": 8],
                        "leftUpperArm": ["node": 9],
                        "leftLowerArm": ["node": 10],
                        "leftHand": ["node": 11],
                        "rightUpperArm": ["node": 12],
                        "rightLowerArm": ["node": 13],
                        "rightHand": ["node": 14],
                    ]
                ],
            ],
            "VRMC_springBone": [
                "specVersion": "1.0",
                "colliders": [
                    ["node": 2, "shape": ["sphere": ["offset": [0.0, 0.10, -0.014], "radius": headColliderRadius]]],
                ],
                "colliderGroups": [
                    ["name": "HeadGroup", "colliders": [0]],
                ],
                "springs": [[
                    "name": "HairFrontSpring",
                    "joints": [
                        ["node": 15, "stiffness": 0.4, "dragForce": 0.25, "gravityPower": 1.0, "gravityDir": [0.0, -1.0, 0.0], "hitRadius": 0.02],
                        ["node": 16, "stiffness": 0.4, "dragForce": 0.25, "gravityPower": 1.0, "gravityDir": [0.0, -1.0, 0.0], "hitRadius": 0.02],
                    ],
                    "colliderGroups": [0],
                ]],
            ],
        ]

        if let embeddedStrandsJSON {
            extensions[VRMHairStrandAsset.extensionName] = embeddedStrandsJSON
            if declareInExtensionsUsed {
                extensionsUsed.append(VRMHairStrandAsset.extensionName)
            }
        }

        var json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0, 17]]],
            "extensionsUsed": extensionsUsed,
            "nodes": nodes,
            "skins": [["joints": [2, 15, 16], "inverseBindMatrices": 7]],
            "materials": [
                [
                    "name": "Face_00_SKIN",
                    "pbrMetallicRoughness": ["baseColorFactor": [0.92, 0.80, 0.72, 1.0]],
                    "extensions": [
                        "VRMC_materials_mtoon": [
                            "specVersion": "1.0",
                            "shadeColorFactor": [0.78, 0.62, 0.56],
                            "shadingToonyFactor": 0.7,
                        ]
                    ],
                ],
                [
                    "name": "Host_00_HAIR",
                    "pbrMetallicRoughness": ["baseColorFactor": [0.16, 0.10, 0.08, 1.0]],
                    "extensions": [
                        "VRMC_materials_mtoon": [
                            "specVersion": "1.0",
                            "shadeColorFactor": [0.08, 0.05, 0.04],
                            "shadingToonyFactor": 0.75,
                        ]
                    ],
                ],
            ],
            "meshes": [[
                "name": "AvatarHeadMesh",
                "primitives": [
                    [
                        "attributes": ["POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "JOINTS_0": 3, "WEIGHTS_0": 4],
                        "indices": 5,
                        "material": 0,
                    ],
                    [
                        "attributes": ["POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "JOINTS_0": 3, "WEIGHTS_0": 4],
                        "indices": 6,
                        "material": 1,
                    ],
                ],
            ]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [
                ["buffer": 0, "byteOffset": posV.offset, "byteLength": posV.length],
                ["buffer": 0, "byteOffset": nrmV.offset, "byteLength": nrmV.length],
                ["buffer": 0, "byteOffset": uvV.offset, "byteLength": uvV.length],
                ["buffer": 0, "byteOffset": jntV.offset, "byteLength": jntV.length],
                ["buffer": 0, "byteOffset": wgtV.offset, "byteLength": wgtV.length],
                ["buffer": 0, "byteOffset": fIdxV.offset, "byteLength": fIdxV.length],
                ["buffer": 0, "byteOffset": hIdxV.offset, "byteLength": hIdxV.length],
                ["buffer": 0, "byteOffset": ibmV.offset, "byteLength": ibmV.length],
            ],
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3",
                 "min": [-0.09, 1.45, 0.08], "max": [0.09, 1.64, 0.10]],
                ["bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": 8, "type": "VEC2"],
                ["bufferView": 3, "componentType": 5123, "count": 8, "type": "VEC4"],
                ["bufferView": 4, "componentType": 5126, "count": 8, "type": "VEC4"],
                ["bufferView": 5, "componentType": 5123, "count": 6, "type": "SCALAR"],
                ["bufferView": 6, "componentType": 5123, "count": 6, "type": "SCALAR"],
                ["bufferView": 7, "componentType": 5126, "count": 3, "type": "MAT4"],
            ],
            "extensions": extensions,
        ]

        if declareInExtensionsRequired {
            json["extensionsRequired"] = [VRMHairStrandAsset.extensionName]
        }

        return try packGLB(json: json, bin: bin)
    }

    private func makeVRM0WithEmbeddedStrands(embeddedStrandsJSON: [String: Any]) throws -> Data {
        let requiredBones = [
            "hips", "spine", "head",
            "leftUpperLeg", "leftLowerLeg", "leftFoot",
            "rightUpperLeg", "rightLowerLeg", "rightFoot",
            "leftUpperArm", "leftLowerArm", "leftHand",
            "rightUpperArm", "rightLowerArm", "rightHand",
        ]
        let nodes = requiredBones.map { ["name": $0] }
        let humanBones = requiredBones.enumerated().map { idx, name in ["bone": name, "node": idx] as [String: Any] }
        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": Array(0..<nodes.count)]],
            "nodes": nodes,
            "extensionsUsed": ["VRM", VRMHairStrandAsset.extensionName],
            "extensions": [
                "VRM": [
                    "specVersion": "0.0",
                    "meta": ["title": "LegacyVRM0", "author": "Test"],
                    "humanoid": ["humanBones": humanBones],
                ],
                VRMHairStrandAsset.extensionName: embeddedStrandsJSON,
            ],
        ]
        return try packGLB(json: json, bin: Data())
    }

    private func makeHeadLocalFixtureAsset() -> VRMHairStrandAsset {
        let style = VRMHairStyle.ombre(
            root: SIMD3<Float>(0.10, 0.04, 0.18),
            mid: SIMD3<Float>(0.36, 0.12, 0.56),
            tip: SIMD3<Float>(0.78, 0.34, 0.88),
            highlightTint: SIMD3<Float>(1.0, 0.95, 1.0),
            strength: 0.92
        )
        let guides: [VRMHairStrandGuide] = [
            VRMHairStrandGuide(
                controlPoints: [
                    VRMHairStrandControlPoint(position: SIMD3<Float>(-0.04, 0.16, 0.09), radius: 0.0026),
                    VRMHairStrandControlPoint(position: SIMD3<Float>(-0.05, 0.09, 0.12), radius: 0.0024),
                    VRMHairStrandControlPoint(position: SIMD3<Float>(-0.04, 0.00, 0.13), radius: 0.0020),
                ],
                strandsInClump: 24,
                clumpRadiusM: 0.022,
                curlAmplitudeM: 0.004,
                curlFrequency: 1.3,
                frizzAmplitudeM: 0.002,
                colorTint: SIMD3<Float>(0.95, 0.92, 1.0),
                widthMultiplier: 1.25,
                seed: 4242
            ),
            VRMHairStrandGuide(
                controlPoints: [
                    VRMHairStrandControlPoint(position: SIMD3<Float>(0.04, 0.16, 0.09), radius: 0.0026),
                    VRMHairStrandControlPoint(position: SIMD3<Float>(0.05, 0.09, 0.12), radius: 0.0024),
                    VRMHairStrandControlPoint(position: SIMD3<Float>(0.04, 0.00, 0.13), radius: 0.0020),
                ],
                strandsInClump: 22,
                clumpRadiusM: 0.020,
                curlAmplitudeM: 0.003,
                curlFrequency: 1.1,
                frizzAmplitudeM: 0.0015,
                colorTint: SIMD3<Float>(1.0, 0.95, 0.98),
                widthMultiplier: 1.15,
                seed: 7777
            ),
        ]
        return VRMHairStrandAsset(
            name: "HeadLocalFittedStrands",
            space: .headLocal,
            guides: guides,
            jointNodeIndices: [],
            headFit: VRMHairFitMetadata(headRadiusM: 0.08, headCenterOffset: SIMD3<Float>(0.0, 0.09, -0.01)),
            defaultStyle: style
        )
    }

    private func makeModelBindSpaceFixtureAsset() -> VRMHairStrandAsset {
        let style = VRMHairStyle.ombre(
            root: SIMD3<Float>(0.05, 0.16, 0.35),
            mid: SIMD3<Float>(0.12, 0.42, 0.78),
            tip: SIMD3<Float>(0.36, 0.78, 0.96),
            highlightTint: SIMD3<Float>(0.92, 0.98, 1.0),
            strength: 0.95
        )
        let guide = VRMHairStrandGuide(
            controlPoints: [
                VRMHairStrandControlPoint(
                    position: SIMD3<Float>(0.0, 1.62, 0.115),
                    radius: 0.0030,
                    joints: SIMD4<UInt32>(0, 0, 0, 0),
                    weights: SIMD4<Float>(1.0, 0.0, 0.0, 0.0)
                ),
                VRMHairStrandControlPoint(
                    position: SIMD3<Float>(0.0, 1.56, 0.125),
                    radius: 0.0028,
                    joints: SIMD4<UInt32>(1, 0, 0, 0),
                    weights: SIMD4<Float>(0.75, 0.25, 0.0, 0.0)
                ),
                VRMHairStrandControlPoint(
                    position: SIMD3<Float>(0.0, 1.46, 0.130),
                    radius: 0.0024,
                    joints: SIMD4<UInt32>(2, 1, 0, 0),
                    weights: SIMD4<Float>(0.80, 0.20, 0.0, 0.0)
                ),
            ],
            strandsInClump: 28,
            clumpRadiusM: 0.028,
            curlAmplitudeM: 0.004,
            curlFrequency: 1.5,
            frizzAmplitudeM: 0.002,
            colorTint: SIMD3<Float>(1.0, 0.98, 0.95),
            widthMultiplier: 1.4,
            seed: 9001
        )
        return VRMHairStrandAsset(
            name: "SpringDrivenStrands",
            space: .modelBindSpace,
            guides: [guide],
            jointNodeIndices: [2, 15, 16],
            headFit: nil,
            defaultStyle: style
        )
    }

    private func makeCosmeticReplacementHairGLB() throws -> Data {
        let positions: [Float] = [
            -0.09, 0.02, 0.11,
             0.09, 0.02, 0.11,
             0.00, 0.16, 0.11,
        ]
        let normals: [Float] = [0, 0, 1, 0, 0, 1, 0, 0, 1]
        let uvs: [Float] = [0, 1, 1, 1, 0.5, 0]
        let indices: [UInt16] = [0, 1, 2]

        var bin = Data()
        func appendBytes<T>(_ arr: [T]) -> (offset: Int, length: Int) {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            arr.withUnsafeBytes { bin.append(contentsOf: $0) }
            return (offset, arr.count * MemoryLayout<T>.stride)
        }
        let posV = appendBytes(positions)
        let nrmV = appendBytes(normals)
        let uvV = appendBytes(uvs)
        let idxV = appendBytes(indices)

        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": [["name": "ReplacementHair", "mesh": 0]],
            "meshes": [[
                "name": "ReplacementHairMesh",
                "primitives": [[
                    "attributes": ["POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2],
                    "indices": 3,
                    "material": 0,
                ]],
            ]],
            "materials": [["name": "Cosmetic_Bob_HAIR", "pbrMetallicRoughness": ["baseColorFactor": [0.85, 0.25, 0.18, 1.0]]]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [
                ["buffer": 0, "byteOffset": posV.offset, "byteLength": posV.length],
                ["buffer": 0, "byteOffset": nrmV.offset, "byteLength": nrmV.length],
                ["buffer": 0, "byteOffset": uvV.offset, "byteLength": uvV.length],
                ["buffer": 0, "byteOffset": idxV.offset, "byteLength": idxV.length],
            ],
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [-0.09, 0.02, 0.11], "max": [0.09, 0.16, 0.11]],
                ["bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"],
                ["bufferView": 3, "componentType": 5123, "count": 3, "type": "SCALAR"],
            ],
        ]
        return try packGLB(json: json, bin: bin)
    }

    // MARK: - Render Helpers

    private func makeConfiguredRenderer(
        model: VRMModel,
        quality: VRMHairQuality,
        forceDisableMeshShaders: Bool = false,
        useReverseZ: Bool = false
    ) -> VRMRenderer {
        var config = RendererConfig(strict: .off, colorPixelFormat: .bgra8Unorm_srgb)
        config.sampleCount = device.supportsTextureSampleCount(4) ? 4 : 1
        config.applyHairQuality(quality)
        let renderer = VRMRenderer(device: device, config: config)
        renderer.forceDisableMeshShaderStrands = forceDisableMeshShaders
        renderer.useReverseZ = useReverseZ
        renderer.loadModelWithoutWarmup(model)
        renderer.setLight(0, direction: simd_normalize(SIMD3<Float>(0.25, -0.55, -0.78)), color: SIMD3<Float>(1.0, 0.97, 0.92), intensity: 1.2)
        renderer.setAmbientColor(SIMD3<Float>(0.22, 0.22, 0.24))

        let target = SIMD3<Float>(0, 1.54, 0.08)
        let eye = target + SIMD3<Float>(0.02, 0.02, 0.55)
        renderer.viewMatrix = makeLookAt(eye: eye, target: target, up: SIMD3<Float>(0, 1, 0))
        renderer.projectionMatrix = useReverseZ
            ? makeReverseZPerspective(fovYRadians: 42 * .pi / 180, aspect: 1.0, near: 0.05, far: 10.0)
            : makePerspective(fovYRadians: 42 * .pi / 180, aspect: 1.0, near: 0.05, far: 10.0)
        return renderer
    }

    private func renderFrame(renderer: VRMRenderer, size: Int = 192) throws -> [UInt8] {
        let sampleCount = renderer.config.sampleCount
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm_srgb, width: size, height: size, mipmapped: false
        )
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let resolveTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        var msaaTex: MTLTexture?
        if sampleCount > 1 {
            let msaaDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm_srgb, width: size, height: size, mipmapped: false
            )
            msaaDesc.textureType = .type2DMultisample
            msaaDesc.sampleCount = sampleCount
            msaaDesc.usage = .renderTarget
            msaaDesc.storageMode = .private
            msaaTex = device.makeTexture(descriptor: msaaDesc)
        }

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false
        )
        depthDesc.textureType = sampleCount > 1 ? .type2DMultisample : .type2D
        depthDesc.sampleCount = sampleCount
        depthDesc.usage = .renderTarget
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        let rpd = MTLRenderPassDescriptor()
        if let msaaTex {
            rpd.colorAttachments[0].texture = msaaTex
            rpd.colorAttachments[0].resolveTexture = resolveTex
            rpd.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            rpd.colorAttachments[0].texture = resolveTex
            rpd.colorAttachments[0].storeAction = .store
        }
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.08, green: 0.09, blue: 0.11, alpha: 1.0)
        rpd.depthAttachment.texture = depthTex
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .dontCare
        rpd.depthAttachment.clearDepth = renderer.useReverseZ ? 0.0 : 1.0

        let queue = try XCTUnwrap(MetalQueueFactory.makeCommandQueue(device: device))
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.drawOffscreen(to: resolveTex, depth: depthTex, commandBuffer: cb, renderPassDescriptor: rpd)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "GPU command buffer failed: \(String(describing: cb.error))")

        var bgra = [UInt8](repeating: 0, count: size * size * 4)
        resolveTex.getBytes(&bgra, bytesPerRow: size * 4, from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        var rgba = [UInt8](repeating: 0, count: bgra.count)
        for i in stride(from: 0, to: bgra.count, by: 4) {
            rgba[i + 0] = bgra[i + 2]
            rgba[i + 1] = bgra[i + 1]
            rgba[i + 2] = bgra[i + 0]
            rgba[i + 3] = bgra[i + 3]
        }
        return rgba
    }

    private func runAdvanceSimulationSteps(renderer: VRMRenderer, steps: Int) throws {
        renderer.simulationDeltaTime = 1.0 / 60.0
        let queue = try XCTUnwrap(MetalQueueFactory.makeCommandQueue(device: device))
        for _ in 0..<steps {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
    }

    private func meanPixelDelta(_ a: [UInt8], _ b: [UInt8]) -> Double {
        let count = min(a.count, b.count)
        guard count > 0 else { return 0 }
        var total = 0.0
        for i in stride(from: 0, to: count, by: 4) {
            total += abs(Double(a[i]) - Double(b[i]))
            total += abs(Double(a[i + 1]) - Double(b[i + 1]))
            total += abs(Double(a[i + 2]) - Double(b[i + 2]))
        }
        return total / Double((count / 4) * 3)
    }

    private func makeLookAt(eye: SIMD3<Float>, target: SIMD3<Float>, up: SIMD3<Float>) -> float4x4 {
        let z = simd_normalize(eye - target)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        return float4x4(
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        )
    }

    private func makePerspective(fovYRadians: Float, aspect: Float, near: Float, far: Float) -> float4x4 {
        let ys = 1.0 / tan(fovYRadians * 0.5)
        let xs = ys / aspect
        let zs = far / (near - far)
        return float4x4(
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, zs * near, 0)
        )
    }

    private func makeReverseZPerspective(fovYRadians: Float, aspect: Float, near: Float, far: Float) -> float4x4 {
        let ys = 1.0 / tan(fovYRadians * 0.5)
        let xs = ys / aspect
        let zs = near / (far - near)
        return float4x4(
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, far * zs, 0)
        )
    }

    private func assertMatricesEqual(_ a: float4x4, _ b: float4x4, accuracy: Float = 1e-5, file: StaticString = #filePath, line: UInt = #line) {
        for c in 0..<4 {
            XCTAssertEqual(a[c].x, b[c].x, accuracy: accuracy, file: file, line: line)
            XCTAssertEqual(a[c].y, b[c].y, accuracy: accuracy, file: file, line: line)
            XCTAssertEqual(a[c].z, b[c].z, accuracy: accuracy, file: file, line: line)
            XCTAssertEqual(a[c].w, b[c].w, accuracy: accuracy, file: file, line: line)
        }
    }

    /// A copy of an example from `docs/ARKAVO_HAIR_STRANDS.md`. Bundled because Xcode Cloud
    /// runs tests on a machine without the repository.
    private func bundledFixture(_ name: String) throws -> Data {
        let url = try XCTUnwrap(Bundle.module.url(forResource: name, withExtension: "json",
                                                  subdirectory: "TestData/HairStrands"))
        return try Data(contentsOf: url)
    }

    private func documentedFixture(_ name: String, in markdown: String) throws -> Data {
        let marker = try XCTUnwrap(markdown.range(of: "<!-- fixture:\(name) -->"))
        let start = try XCTUnwrap(markdown.range(of: "```json\n", range: marker.upperBound..<markdown.endIndex))
        let end = try XCTUnwrap(markdown.range(of: "\n```", range: start.upperBound..<markdown.endIndex))
        return Data(markdown[start.upperBound..<end.lowerBound].utf8)
    }

    // MARK: - 1. URL, In-Memory Data, Document Loading, Instancing & Mount-Once Semantics

    func testURLDataAndDocumentLoadingRecognizeSameEmbeddedAssetAndPreserveHostHair() async throws {
        let expected = makeHeadLocalFixtureAsset()
        let glb = try makeSyntheticHairVRM(embeddedStrandsJSON: try encodeStrandAssetToJSONObject(expected))
        let undeclaredUsedGLB = try makeSyntheticHairVRM(
            embeddedStrandsJSON: try encodeStrandAssetToJSONObject(expected),
            declareInExtensionsUsed: false
        )

        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("embedded-strands-\(UUID().uuidString).vrm")
        try glb.write(to: tempURL)
        defer { try? FileManager.default.removeItem(at: tempURL) }

        let (parsedDoc, parsedBin) = try GLTFParser().parseZeroCopy(data: glb)

        // Full GLTFDocument Codable round-trip with Foundation JSONSerialization extension dictionary.
        let reencodedDoc = try JSONEncoder().encode(parsedDoc)
        let roundTrippedDoc = try JSONDecoder().decode(GLTFDocument.self, from: reencodedDoc)
        let parsedViaPublicHelper = try XCTUnwrap(VRMHairStrandAsset.parse(from: roundTrippedDoc))
        XCTAssertEqual(parsedViaPublicHelper, expected)

        let urlModel = try await VRMModel.load(from: tempURL, device: device)
        let dataModel = try await VRMModel.load(from: glb, device: device)
        let docModel = try await VRMModel.load(document: roundTrippedDoc, binaryData: parsedBin, device: device)
        let tolerantModel = try await VRMModel.load(from: undeclaredUsedGLB, device: device)

        for model in [urlModel, dataModel, docModel, tolerantModel] {
            XCTAssertTrue(model.loadDiagnostics.isEmpty)
            XCTAssertEqual(model.hairStrandInstances.count, 1)
            let handle = try XCTUnwrap(model.embeddedHairStrandHandle)
            let inst = try XCTUnwrap(model.hairStrandInstances.first)
            XCTAssertEqual(inst.handle, handle)
            XCTAssertTrue(inst.isEmbedded)
            XCTAssertFalse(inst.isHidden)
            XCTAssertFalse(inst.isSuppressedByOverride)
            XCTAssertEqual(inst.asset, expected)

            let hairPrim = try XCTUnwrap(model.meshes.first?.primitives[safe: 1])
            XCTAssertFalse(hairPrim.isHidden, "Embedded hair strands must preserve host hair mesh visibility")
            XCTAssertTrue(model.withLock { model.mutedHostSpringChainIndices.isEmpty },
                          "Embedded hair strands must preserve host hair SpringBone chains")
        }

        // Cloning an equipped blueprint must reconstruct base host hair visibility and re-bind embedded strands.
        let cosmeticAsset = try await VRMCosmeticAsset.load(from: try makeCosmeticReplacementHairGLB(), device: device)
        let equippedHandle = try dataModel.attachHairCosmetic(cosmeticAsset)
        XCTAssertTrue(dataModel.meshes[0].primitives[1].isHidden)
        let equippedAsset = VRMAsset(blueprintModel: dataModel, device: device)
        let clonedInstance = try equippedAsset.makeInstance(enableSpringBone: true)
        XCTAssertFalse(clonedInstance.runtimeModel.meshes[0].primitives[1].isHidden,
                       "Cloned instance must restore base host hair visibility rather than inheriting transient cosmetic hiding")
        XCTAssertEqual(clonedInstance.runtimeModel.hairStrandInstances.count, 1)
        let clonedStrand = try XCTUnwrap(clonedInstance.runtimeModel.hairStrandInstances.first)
        XCTAssertTrue(clonedStrand.isEmbedded)
        XCTAssertFalse(clonedStrand.isSuppressedByOverride)
        XCTAssertEqual(clonedStrand.asset, expected)
        XCTAssertTrue(clonedStrand.anchorNode === clonedInstance.runtimeModel.nodes[2])
        XCTAssertFalse(clonedStrand.anchorNode === dataModel.nodes[2])
        dataModel.detach(equippedHandle)

        // Cloning a modelBindSpace blueprint must bind jointNodes to the clone's own nodes independently.
        let bindAsset = makeModelBindSpaceFixtureAsset()
        let bindGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: try encodeStrandAssetToJSONObject(bindAsset))
        let bindBlueprint = try await VRMModel.load(from: bindGLB, device: device)
        let bindVRMAsset = VRMAsset(blueprintModel: bindBlueprint, device: device)
        let bindInstA = try bindVRMAsset.makeInstance(enableSpringBone: true)
        let bindInstB = try bindVRMAsset.makeInstance(enableSpringBone: true)
        let strandA = try XCTUnwrap(bindInstA.runtimeModel.hairStrandInstances.first)
        let strandB = try XCTUnwrap(bindInstB.runtimeModel.hairStrandInstances.first)
        XCTAssertEqual(strandA.jointNodes.count, 3)
        for (slot, nodeIdx) in bindAsset.jointNodeIndices.enumerated() {
            XCTAssertTrue(strandA.jointNodes[slot] === bindInstA.runtimeModel.nodes[nodeIdx])
            XCTAssertTrue(strandB.jointNodes[slot] === bindInstB.runtimeModel.nodes[nodeIdx])
            XCTAssertFalse(strandA.jointNodes[slot] === bindBlueprint.nodes[nodeIdx])
            XCTAssertFalse(strandA.jointNodes[slot] === strandB.jointNodes[slot])
        }

        // Repeated reloads & quality switches mount once with zero duplicates.
        let renderer = makeConfiguredRenderer(model: urlModel, quality: .ultra)
        renderer.loadModelWithoutWarmup(urlModel)
        renderer.loadModelWithoutWarmup(urlModel)
        renderer.invalidateRenderItems()
        renderer.hairQuality = .high
        renderer.hairQuality = .low
        renderer.hairQuality = .ultra
        XCTAssertEqual(urlModel.hairStrandInstances.count, 1)
    }

    // MARK: - 2. Parity Against Explicit Attachment (headLocal + modelBindSpace with Spring Motion)

    func testHeadLocalEmbeddedFixtureMatchesExplicitAttachment() async throws {
        let asset = makeHeadLocalFixtureAsset()
        let embeddedGLB = try makeSyntheticHairVRM(
            embeddedStrandsJSON: try encodeStrandAssetToJSONObject(asset),
            headColliderRadius: 0.10
        )
        let plainGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: nil, headColliderRadius: 0.10)

        let embeddedModel = try await VRMModel.load(from: embeddedGLB, device: device)
        let explicitModel = try await VRMModel.load(from: plainGLB, device: device)
        _ = explicitModel.attachHairStrands(asset, options: VRMHairStrandOptions(hideHostHair: false))

        let emb = try XCTUnwrap(embeddedModel.hairStrandInstances.first)
        let exp = try XCTUnwrap(explicitModel.hairStrandInstances.first)

        XCTAssertEqual(emb.asset.guides.count, exp.asset.guides.count)
        XCTAssertEqual(emb.asset, exp.asset)
        XCTAssertEqual(emb.style, exp.style)
        XCTAssertEqual(emb.fitScale, exp.fitScale, accuracy: 1e-5)
        XCTAssertEqual(emb.fitScale, 0.10 / 0.08, accuracy: 1e-5, "Fit scale should adapt 0.08m authored headFit to 0.10m host collider")
        XCTAssertEqual(emb.fitTranslation.x, exp.fitTranslation.x, accuracy: 1e-5)
        XCTAssertEqual(emb.fitTranslation.y, exp.fitTranslation.y, accuracy: 1e-5)
        XCTAssertEqual(emb.fitTranslation.z, exp.fitTranslation.z, accuracy: 1e-5)
        XCTAssertEqual(emb.hostHeadCenterLocal.x, exp.hostHeadCenterLocal.x, accuracy: 1e-5)
        XCTAssertEqual(emb.hostHeadCenterLocal.y, exp.hostHeadCenterLocal.y, accuracy: 1e-5)
        XCTAssertEqual(emb.hostHeadCenterLocal.z, exp.hostHeadCenterLocal.z, accuracy: 1e-5)
        XCTAssertEqual(emb.anchorNode?.index, exp.anchorNode?.index)
        XCTAssertEqual(emb.jointNodes.count, exp.jointNodes.count)
        XCTAssertEqual(emb.asset.guides.map(\.seed), exp.asset.guides.map(\.seed))
    }

    func testModelBindSpaceEmbeddedFixtureFollowsSimulatedSpringJointAndMatchesExplicitAttachment() async throws {
        let asset = makeModelBindSpaceFixtureAsset()
        let embeddedGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: try encodeStrandAssetToJSONObject(asset))
        let plainGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: nil)

        let embeddedModel = try await VRMModel.load(from: embeddedGLB, device: device)
        let explicitModel = try await VRMModel.load(from: plainGLB, device: device)
        _ = explicitModel.attachHairStrands(asset, options: VRMHairStrandOptions(hideHostHair: false))

        let emb = try XCTUnwrap(embeddedModel.hairStrandInstances.first)
        let exp = try XCTUnwrap(explicitModel.hairStrandInstances.first)

        XCTAssertEqual(emb.asset.guides.count, exp.asset.guides.count)
        XCTAssertEqual(emb.asset.jointNodeIndices, exp.asset.jointNodeIndices)
        XCTAssertEqual(emb.jointNodes.map(\.index), exp.jointNodes.map(\.index))
        XCTAssertEqual(emb.jointInverseBindMatrices.count, exp.jointInverseBindMatrices.count)
        for (a, b) in zip(emb.jointInverseBindMatrices, exp.jointInverseBindMatrices) {
            assertMatricesEqual(a, b)
        }
        for (gEmb, gExp) in zip(emb.asset.guides, exp.asset.guides) {
            XCTAssertEqual(gEmb.seed, gExp.seed)
            XCTAssertEqual(gEmb.strandsInClump, gExp.strandsInClump)
            XCTAssertEqual(gEmb.controlPoints.count, gExp.controlPoints.count)
            for (pEmb, pExp) in zip(gEmb.controlPoints, gExp.controlPoints) {
                XCTAssertEqual(pEmb.position, pExp.position)
                XCTAssertEqual(pEmb.radius, pExp.radius)
                XCTAssertEqual(pEmb.joints, pExp.joints)
                XCTAssertEqual(pEmb.weights, pExp.weights)
            }
        }
        XCTAssertEqual(emb.style, exp.style)

        // Isolate the pure strand contribution by hiding the host hair mesh card while keeping
        // the SpringBone simulation running, so any pixel delta proves the GPU strands themselves moved.
        for m in [embeddedModel, explicitModel] {
            m.withLock { m.meshes[0].primitives[1].isHidden = true }
        }

        let embRenderer = makeConfiguredRenderer(model: embeddedModel, quality: .ultra)
        let expRenderer = makeConfiguredRenderer(model: explicitModel, quality: .ultra)
        embRenderer.enableSpringBone = true
        expRenderer.enableSpringBone = true

        let expectMeshShaders = VRMHairStrandSystem.supportsMeshShaderStrands(device: device)
        if expectMeshShaders {
            XCTAssertTrue(embRenderer.supportsMeshShaderHairStrands, "Compatible Metal 3+ GPU must compile hair strand pipelines")
            XCTAssertTrue(expRenderer.supportsMeshShaderHairStrands)
        }

        let embRestImg = try renderFrame(renderer: embRenderer)
        let expRestImg = try renderFrame(renderer: expRenderer)
        XCTAssertLessThan(meanPixelDelta(embRestImg, expRestImg), 0.1,
                          "Embedded modelBindSpace strands must match explicit attachment at rest")

        // Advance real SpringBone physics with a strong sideways force on both models identically.
        let restJointPos = embeddedModel.withLock { embeddedModel.nodes[16].worldPosition }
        embRenderer.applySpringBoneForce(gravity: SIMD3<Float>(18.0, -9.8, 0.0), duration: 2.0)
        expRenderer.applySpringBoneForce(gravity: SIMD3<Float>(18.0, -9.8, 0.0), duration: 2.0)
        try runAdvanceSimulationSteps(renderer: embRenderer, steps: 20)
        try runAdvanceSimulationSteps(renderer: expRenderer, steps: 20)

        let movedJointPos = embeddedModel.withLock { embeddedModel.nodes[16].worldPosition }
        XCTAssertGreaterThan(simd_distance(restJointPos, movedJointPos), 0.005,
                             "SpringBone physics must genuinely deflect the referenced spring joint")

        // Freeze simulation during capture so both renderers image the exact simulated spring pose.
        embRenderer.enableSpringBone = false
        expRenderer.enableSpringBone = false
        let embMovedImg = try renderFrame(renderer: embRenderer)
        let expMovedImg = try renderFrame(renderer: expRenderer)
        XCTAssertLessThan(meanPixelDelta(embMovedImg, expMovedImg), 0.1,
                          "Embedded modelBindSpace strands must match explicit attachment under simulated spring motion")
        if expectMeshShaders {
            XCTAssertGreaterThan(meanPixelDelta(embMovedImg, embRestImg), 0.4,
                                 "Simulated spring joint motion must move the isolated rendered strands")
        }
    }

    // MARK: - 3. Validation, Diagnostics, Quotas, Zero GPU Allocation & Missing Extension

    func testMissingExtensionLeavesExistingBehaviorUnchanged() async throws {
        let glb = try makeSyntheticHairVRM(embeddedStrandsJSON: nil)
        let model = try await VRMModel.load(from: glb, device: device)
        XCTAssertTrue(model.hairStrandInstances.isEmpty)
        XCTAssertNil(model.embeddedHairStrandHandle)
        XCTAssertTrue(model.loadDiagnostics.isEmpty)
        XCTAssertEqual(model.meshes.count, 1)
        XCTAssertNotNil(model.springBone)
    }

    func testExtensionsRequiredRejectsOptionalHairStrandsExtension() async throws {
        let asset = makeHeadLocalFixtureAsset()
        let glb = try makeSyntheticHairVRM(
            embeddedStrandsJSON: try encodeStrandAssetToJSONObject(asset),
            declareInExtensionsUsed: true,
            declareInExtensionsRequired: true
        )
        do {
            _ = try await VRMModel.load(from: glb, device: device)
            XCTFail("Expected GLTFError.unsupportedRequiredExtension when ARKAVO_hair_strands is in extensionsRequired")
        } catch GLTFError.unsupportedRequiredExtension(let missing) {
            XCTAssertEqual(missing, [VRMHairStrandAsset.extensionName])
        }
    }

    func testInvalidAndUnsupportedOptionalPayloadsEmitDiagnosticRetainVRMAndAllocateNoGPU() async throws {
        let validHeadLocal = try encodeStrandAssetToJSONObject(makeHeadLocalFixtureAsset())
        let validBindSpace = try encodeStrandAssetToJSONObject(makeModelBindSpaceFixtureAsset())

        func mutate(_ base: [String: Any], _ block: (inout [String: Any]) -> Void) -> [String: Any] {
            var copy = base
            block(&copy)
            return copy
        }

        let invalidPayloads: [(label: String, payload: Any, expectedSubstring: String)] = [
            ("non-object root", "not-an-object", "JSON object"),
            ("missing schemaVersion", mutate(validHeadLocal) { $0.removeValue(forKey: "schemaVersion") }, "schemaVersion"),
            ("unsupported schemaVersion", mutate(validHeadLocal) { $0["schemaVersion"] = "0.2" }, "schemaVersion"),
            ("unsupported space", mutate(validHeadLocal) { $0["space"] = "worldSpace" }, "space"),
            ("empty jointNodeIndices on modelBindSpace", mutate(validBindSpace) { $0["jointNodeIndices"] = [] }, "at least one entry"),
            ("non-empty jointNodeIndices on headLocal", mutate(validHeadLocal) { $0["jointNodeIndices"] = [2] }, "headLocal"),
            ("non-zero joints on headLocal", mutate(validHeadLocal) {
                var guides = $0["guides"] as! [[String: Any]]
                var pts = guides[0]["controlPoints"] as! [[String: Any]]
                pts[0]["joints"] = [1, 0, 0, 0]
                guides[0]["controlPoints"] = pts
                $0["guides"] = guides
            }, "must be 0"),
            ("empty guides", mutate(validHeadLocal) { $0["guides"] = [] }, "at least one guide"),
            ("single control point", mutate(validHeadLocal) {
                var guides = $0["guides"] as! [[String: Any]]
                guides[0]["controlPoints"] = [["position": [0.0, 0.1, 0.1], "radius": 0.002]]
                $0["guides"] = guides
            }, "at least 2 points"),
            ("zero strandsInClump", mutate(validHeadLocal) {
                var guides = $0["guides"] as! [[String: Any]]
                guides[0]["strandsInClump"] = 0
                $0["guides"] = guides
            }, "strandsInClump"),
            ("excessive strandsInClump", mutate(validHeadLocal) {
                var guides = $0["guides"] as! [[String: Any]]
                guides[0]["strandsInClump"] = 64
                $0["guides"] = guides
            }, "strandsInClump"),
            ("bool strandsInClump", mutate(validHeadLocal) {
                var guides = $0["guides"] as! [[String: Any]]
                guides[0]["strandsInClump"] = true
                $0["guides"] = guides
            }, "strandsInClump"),
            ("number gradientEnabled", mutate(validHeadLocal) {
                var style = $0["defaultStyle"] as! [String: Any]
                style["gradientEnabled"] = 1
                $0["defaultStyle"] = style
            }, "gradientEnabled"),
            ("explicit null radius", mutate(validHeadLocal) {
                var guides = $0["guides"] as! [[String: Any]]
                var pts = guides[0]["controlPoints"] as! [[String: Any]]
                pts[0]["radius"] = NSNull()
                guides[0]["controlPoints"] = pts
                $0["guides"] = guides
            }, "radius"),
            ("non-positive radius", mutate(validHeadLocal) {
                var guides = $0["guides"] as! [[String: Any]]
                var pts = guides[0]["controlPoints"] as! [[String: Any]]
                pts[0]["radius"] = 0.0
                guides[0]["controlPoints"] = pts
                $0["guides"] = guides
            }, "radius"),
            ("negative weight", mutate(validBindSpace) {
                var guides = $0["guides"] as! [[String: Any]]
                var pts = guides[0]["controlPoints"] as! [[String: Any]]
                pts[0]["weights"] = [-0.2, 1.2, 0.0, 0.0]
                guides[0]["controlPoints"] = pts
                $0["guides"] = guides
            }, "non-negative"),
            ("unnormalized zero weights", mutate(validBindSpace) {
                var guides = $0["guides"] as! [[String: Any]]
                var pts = guides[0]["controlPoints"] as! [[String: Any]]
                pts[0]["weights"] = [0.0, 0.0, 0.0, 0.0]
                guides[0]["controlPoints"] = pts
                $0["guides"] = guides
            }, "sum to 1.0"),
            ("out-of-range jointNodeIndices", mutate(validBindSpace) {
                $0["jointNodeIndices"] = [2, 15, 999]
            }, "out of range"),
            ("negative jointNodeIndices", mutate(validBindSpace) {
                $0["jointNodeIndices"] = [2, -1, 16]
            }, "non-negative"),
            ("out-of-range control point joint slot", mutate(validBindSpace) {
                var guides = $0["guides"] as! [[String: Any]]
                var pts = guides[0]["controlPoints"] as! [[String: Any]]
                pts[1]["joints"] = [5, 0, 0, 0]
                guides[0]["controlPoints"] = pts
                $0["guides"] = guides
            }, "jointNodeIndices.count"),
            ("invalid headFit radius", mutate(validHeadLocal) {
                $0["headFit"] = ["headRadiusM": -0.05, "headCenterOffset": [0.0, 0.1, 0.0]]
            }, "headFit"),
        ]

        for entry in invalidPayloads {
            let glb = try makeSyntheticHairVRM(embeddedStrandsJSON: entry.payload)
            let model = try await VRMModel.load(from: glb, device: device)
            XCTAssertTrue(model.hairStrandInstances.isEmpty, "Case '\(entry.label)' must not mount invalid strands")
            XCTAssertNil(model.embeddedHairStrandHandle, "Case '\(entry.label)' must not set embeddedHairStrandHandle")
            XCTAssertEqual(model.meshes.count, 1, "Case '\(entry.label)' must retain ordinary VRM meshes")
            XCTAssertNotNil(model.springBone, "Case '\(entry.label)' must retain ordinary VRM SpringBone")
            XCTAssertFalse(model.loadDiagnostics.isEmpty, "Case '\(entry.label)' must emit a load diagnostic")
            let diag = try XCTUnwrap(model.loadDiagnostics.first)
            XCTAssertEqual(diag.extensionName, VRMHairStrandAsset.extensionName)
            XCTAssertTrue(diag.message.localizedCaseInsensitiveContains(entry.expectedSubstring),
                          "Case '\(entry.label)' diagnostic '\(diag.message)' did not mention '\(entry.expectedSubstring)'")

            let renderer = makeConfiguredRenderer(model: model, quality: .ultra)
            _ = try renderFrame(renderer: renderer, size: 64)
            XCTAssertEqual(renderer.uploadedHairStrandInstanceCount, 0, "Case '\(entry.label)' must allocate zero strand GPU resources")
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 0)
        }

        // Raw JSON numeric overflow (1e400 decodes to NSNull in AnyCodable and must be rejected, not defaulted).
        var sentinelHeadLocal = validHeadLocal
        var sentinelGuides = try XCTUnwrap(sentinelHeadLocal["guides"] as? [[String: Any]])
        var sentinelPoints = try XCTUnwrap(sentinelGuides[0]["controlPoints"] as? [[String: Any]])
        sentinelPoints[0]["radius"] = "__OVERFLOW_RADIUS_SENTINEL__"
        sentinelGuides[0]["controlPoints"] = sentinelPoints
        sentinelHeadLocal["guides"] = sentinelGuides
        let baseValidGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: sentinelHeadLocal)
        let jsonLen = Int(baseValidGLB.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) })
        let jsonStr = try XCTUnwrap(String(data: baseValidGLB.subdata(in: 20..<(20 + jsonLen)), encoding: .utf8))
        let binStart = 20 + jsonLen + 8
        let binLen = Int(baseValidGLB.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 20 + jsonLen, as: UInt32.self) })
        let rawBin = baseValidGLB.subdata(in: binStart..<(binStart + binLen))
        let overflowJSONStr = jsonStr.replacingOccurrences(of: "\"__OVERFLOW_RADIUS_SENTINEL__\"", with: "1e400")
        XCTAssertNotEqual(overflowJSONStr, jsonStr)
        let overflowGLB = try packGLB(jsonData: Data(overflowJSONStr.utf8), bin: rawBin)
        let overflowModel = try await VRMModel.load(from: overflowGLB, device: device)
        XCTAssertTrue(overflowModel.hairStrandInstances.isEmpty, "Overflowing JSON radius (1e400) must be rejected")
        XCTAssertEqual(overflowModel.loadDiagnostics.count, 1)
        let overflowDiag = try XCTUnwrap(overflowModel.loadDiagnostics.first)
        XCTAssertTrue(overflowDiag.message.contains("radius"), "Unexpected diagnostic: \(overflowDiag.message)")

        // Non-finite control point positions and weights tested via direct GLTFDocument.
        let baseGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: nil)
        let (baseDoc, baseBin) = try GLTFParser().parseZeroCopy(data: baseGLB)
        for nonFiniteCase in [("NaN position", Float.nan, true), ("Inf weight", Float.infinity, false)] {
            var payload = validHeadLocal
            var guides = payload["guides"] as! [[String: Any]]
            var pts = guides[0]["controlPoints"] as! [[String: Any]]
            if nonFiniteCase.2 {
                pts[0]["position"] = [nonFiniteCase.1, Float(0.1), Float(0.1)]
            } else {
                pts[0]["weights"] = [nonFiniteCase.1, Float(0), Float(0), Float(0)]
            }
            guides[0]["controlPoints"] = pts
            payload["guides"] = guides

            var exts = baseDoc.extensions ?? [:]
            exts[VRMHairStrandAsset.extensionName] = payload
            let docWithNonFinite = GLTFDocument(
                asset: baseDoc.asset,
                scene: baseDoc.scene,
                scenes: baseDoc.scenes,
                nodes: baseDoc.nodes,
                meshes: baseDoc.meshes,
                materials: baseDoc.materials,
                textures: baseDoc.textures,
                images: baseDoc.images,
                samplers: baseDoc.samplers,
                buffers: baseDoc.buffers,
                bufferViews: baseDoc.bufferViews,
                accessors: baseDoc.accessors,
                skins: baseDoc.skins,
                animations: baseDoc.animations,
                extensions: exts,
                extras: baseDoc.extras,
                extensionsUsed: (baseDoc.extensionsUsed ?? []) + [VRMHairStrandAsset.extensionName],
                extensionsRequired: baseDoc.extensionsRequired,
                binaryBufferData: baseDoc.binaryBufferData
            )
            let model = try await VRMModel.load(document: docWithNonFinite, binaryData: baseBin, device: device)
            XCTAssertTrue(model.hairStrandInstances.isEmpty, "\(nonFiniteCase.0) must be rejected")
            XCTAssertEqual(model.loadDiagnostics.count, 1)
            XCTAssertEqual(model.loadDiagnostics[0].extensionName, VRMHairStrandAsset.extensionName)
        }

        // VRM 0.x embedded payload emits a diagnostic and retains ordinary VRM.
        let vrm0GLB = try makeVRM0WithEmbeddedStrands(embeddedStrandsJSON: validHeadLocal)
        let vrm0Model = try await VRMModel.load(from: vrm0GLB, device: nil)
        XCTAssertTrue(vrm0Model.isVRM0)
        XCTAssertTrue(vrm0Model.hairStrandInstances.isEmpty)
        XCTAssertEqual(vrm0Model.loadDiagnostics.count, 1)
        XCTAssertTrue(vrm0Model.loadDiagnostics[0].message.contains("VRM 1.0"))

        // Scale-aware bind-matrix validation:
        // - Valid small uniform scale (0.001, det = 1e-9) MUST be accepted.
        let smallScaleGLB = try makeSyntheticHairVRM(
            embeddedStrandsJSON: validBindSpace,
            springRootScale: [0.001, 0.001, 0.001]
        )
        let smallScaleModel = try await VRMModel.load(from: smallScaleGLB, device: device)
        XCTAssertEqual(smallScaleModel.hairStrandInstances.count, 1, "Valid small-scale invertible joint must be accepted")
        XCTAssertTrue(smallScaleModel.loadDiagnostics.isEmpty)

        // - Singular zero scale MUST be rejected.
        let singularGLB = try makeSyntheticHairVRM(
            embeddedStrandsJSON: validBindSpace,
            springRootScale: [0.0, 0.0, 0.0]
        )
        let singularModel = try await VRMModel.load(from: singularGLB, device: device)
        XCTAssertTrue(singularModel.hairStrandInstances.isEmpty)
        XCTAssertEqual(singularModel.loadDiagnostics.count, 1)
        XCTAssertTrue(singularModel.loadDiagnostics[0].message.contains("singular"))

        // - Overflowing inverse (scale 0.01 + translation 1e37) MUST be rejected.
        let overflowInvGLB = try makeSyntheticHairVRM(
            embeddedStrandsJSON: validBindSpace,
            springRootScale: [0.01, 1.0, 1.0],
            springRootTranslation: [1e37, 0.08, 0.10]
        )
        let overflowInvModel = try await VRMModel.load(from: overflowInvGLB, device: device)
        XCTAssertTrue(overflowInvModel.hairStrandInstances.isEmpty)
        XCTAssertEqual(overflowInvModel.loadDiagnostics.count, 1)
        XCTAssertTrue(overflowInvModel.loadDiagnostics[0].message.contains("non-invertible"))

        // Quota boundaries: guides (2), cumulative control points (6), joints (3), and GPU byte footprint.
        let headLocalGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: validHeadLocal)
        let bindSpaceGLB = try makeSyntheticHairVRM(embeddedStrandsJSON: validBindSpace)

        // Exact boundary accepted.
        let exactLimits = VRMLoadingOptions(limits: VRMLoaderLimits(
            maxHairStrandGuides: 2,
            maxHairStrandControlPoints: 6,
            maxHairStrandJoints: 3
        ))
        let atGuideAndPointLimit = try await VRMModel.load(from: headLocalGLB, device: device, options: exactLimits)
        XCTAssertEqual(atGuideAndPointLimit.hairStrandInstances.count, 1)
        let atJointLimit = try await VRMModel.load(from: bindSpaceGLB, device: device, options: exactLimits)
        XCTAssertEqual(atJointLimit.hairStrandInstances.count, 1)

        // Above guide limit rejected.
        let guideCapModel = try await VRMModel.load(
            from: headLocalGLB, device: device,
            options: VRMLoadingOptions(limits: VRMLoaderLimits(maxHairStrandGuides: 1))
        )
        XCTAssertTrue(guideCapModel.hairStrandInstances.isEmpty)
        XCTAssertEqual(guideCapModel.loadDiagnostics.count, 1)

        // Above cumulative multi-guide control point limit (6 > 5) rejected.
        let pointCapModel = try await VRMModel.load(
            from: headLocalGLB, device: device,
            options: VRMLoadingOptions(limits: VRMLoaderLimits(maxHairStrandControlPoints: 5))
        )
        XCTAssertTrue(pointCapModel.hairStrandInstances.isEmpty)
        XCTAssertEqual(pointCapModel.loadDiagnostics.count, 1)
        XCTAssertTrue(pointCapModel.loadDiagnostics[0].message.contains("control point"))

        // Above joint-table limit (3 > 2) rejected.
        let jointCapModel = try await VRMModel.load(
            from: bindSpaceGLB, device: device,
            options: VRMLoadingOptions(limits: VRMLoaderLimits(maxHairStrandJoints: 2))
        )
        XCTAssertTrue(jointCapModel.hairStrandInstances.isEmpty)
        XCTAssertEqual(jointCapModel.loadDiagnostics.count, 1)
        XCTAssertTrue(jointCapModel.loadDiagnostics[0].message.contains("jointNodeIndices"))

        // Above cumulative maxTotalBufferBytes rejected (host binary + strand GPU bytes).
        let (parsedHeadDoc, _) = try GLTFParser().parseZeroCopy(data: headLocalGLB)
        let hostBytes = parsedHeadDoc.buffers?.first?.byteLength ?? 0
        let footprintCapModel = try await VRMModel.load(
            from: headLocalGLB, device: device,
            options: VRMLoadingOptions(limits: VRMLoaderLimits(maxTotalBufferBytes: hostBytes + 128))
        )
        XCTAssertTrue(footprintCapModel.hairStrandInstances.isEmpty)
        XCTAssertEqual(footprintCapModel.loadDiagnostics.count, 1)
        XCTAssertTrue(footprintCapModel.loadDiagnostics[0].message.contains("maxTotalBufferBytes"))
    }

    // MARK: - 4. Ultra Draw, Reverse-Z, Camera Visibility, Lower Tiers, Unsupported Hardware & Tier Switching

    func testUltraDrawsStrandsLowerTiersAndUnsupportedHardwarePreserveMeshAndSpringMotion() async throws {
        let asset = makeModelBindSpaceFixtureAsset()
        let glb = try makeSyntheticHairVRM(embeddedStrandsJSON: try encodeStrandAssetToJSONObject(asset))
        let model = try await VRMModel.load(from: glb, device: device)
        let embeddedHandle = try XCTUnwrap(model.embeddedHairStrandHandle)
        let expectMeshShaders = VRMHairStrandSystem.supportsMeshShaderStrands(device: device)

        // Start on Ultra renderer and isolate pure strand contribution under the same Ultra profile.
        let renderer = makeConfiguredRenderer(model: model, quality: .ultra)
        renderer.enableSpringBone = true
        let ultraVisibleImg = try renderFrame(renderer: renderer)
        if expectMeshShaders {
            XCTAssertTrue(renderer.supportsMeshShaderHairStrands)
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 1)
            XCTAssertEqual(renderer.uploadedHairStrandInstanceCount, 1)

            XCTAssertTrue(model.setHairStrandsHidden(true, for: embeddedHandle))
            let ultraHiddenImg = try renderFrame(renderer: renderer)
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 0)
            XCTAssertGreaterThan(meanPixelDelta(ultraVisibleImg, ultraHiddenImg), 0.5,
                                 "Ultra strands must visibly contribute pixels under identical Ultra shading")
            XCTAssertTrue(model.setHairStrandsHidden(false, for: embeddedHandle))
            _ = try renderFrame(renderer: renderer)
        }

        // First-person camera mode hides thirdPersonOnly embedded strands; third-person restores them.
        renderer.cameraMode = .firstPerson
        _ = try renderFrame(renderer: renderer)
        XCTAssertEqual(renderer.lastEncodedHairStrandCount, 0,
                       "First-person camera must hide thirdPersonOnly embedded strands")
        renderer.cameraMode = .thirdPerson

        // Hiding the anchor head node hides embedded strands; restoring it resumes strand drawing.
        model.withLock { model.nodes[2].isHidden = true }
        _ = try renderFrame(renderer: renderer)
        XCTAssertEqual(renderer.lastEncodedHairStrandCount, 0,
                       "Hiding the head anchor node must suppress strand drawing")
        model.withLock { model.nodes[2].isHidden = false }

        // Custom zero-density profile skips shadows/draws and frees strand GPU buffers cleanly.
        var zeroDensityProfile = VRMHairQuality.ultra.profile
        zeroDensityProfile.strandDensityScale = 0.0
        renderer.hairProfile = zeroDensityProfile
        _ = try renderFrame(renderer: renderer)
        XCTAssertEqual(renderer.lastEncodedHairStrandCount, 0)
        XCTAssertEqual(renderer.uploadedHairStrandInstanceCount, 0)
        renderer.hairProfile = VRMHairQuality.ultra.profile

        // Switch down through every lower tier: strands stop drawing, GPU buffers clear, host mesh stays intact.
        for tier in [VRMHairQuality.high, .balanced, .low, .off] {
            renderer.hairQuality = tier
            _ = try renderFrame(renderer: renderer)
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 0, "Tier \(tier) must not draw Ultra strands")
            XCTAssertEqual(renderer.uploadedHairStrandInstanceCount, 0, "Tier \(tier) must release cached strand GPU buffers")
            XCTAssertEqual(model.hairStrandInstances.count, 1, "Tier switch must not drop or duplicate embedded instance")
            XCTAssertFalse(model.meshes[0].primitives[1].isHidden, "Host hair mesh must remain visible on tier \(tier)")
        }

        // Verify deterministic SpringBone hair motion on High, Balanced, and Off tiers.
        for tier in [VRMHairQuality.high, .balanced, .off] {
            let tierModel = try await VRMModel.load(from: glb, device: device)
            let tierRenderer = makeConfiguredRenderer(model: tierModel, quality: tier)
            tierRenderer.enableSpringBone = true
            let beforePos = tierModel.withLock { tierModel.nodes[16].worldPosition }
            tierRenderer.applySpringBoneForce(gravity: SIMD3<Float>(12.0, -9.8, 0.0), duration: 2.0)
            try runAdvanceSimulationSteps(renderer: tierRenderer, steps: 16)
            let afterPos = tierModel.withLock { tierModel.nodes[16].worldPosition }
            XCTAssertGreaterThan(simd_distance(beforePos, afterPos), 1e-3,
                                 "Host hair SpringBone chain must remain active on tier \(tier)")
        }

        // Switching from .low (which caps hair SpringBone chains to 0 for background NPCs)
        // back to .balanced restores full host hair SpringBone motion.
        let restoreModel = try await VRMModel.load(from: glb, device: device)
        let restoreRenderer = makeConfiguredRenderer(model: restoreModel, quality: .low)
        restoreRenderer.enableSpringBone = true
        _ = try renderFrame(renderer: restoreRenderer)
        restoreRenderer.hairQuality = .balanced
        let restoreBefore = restoreModel.withLock { restoreModel.nodes[16].worldPosition }
        restoreRenderer.applySpringBoneForce(gravity: SIMD3<Float>(12.0, -9.8, 0.0), duration: 2.0)
        try runAdvanceSimulationSteps(renderer: restoreRenderer, steps: 16)
        let restoreAfter = restoreModel.withLock { restoreModel.nodes[16].worldPosition }
        XCTAssertGreaterThan(simd_distance(restoreBefore, restoreAfter), 1e-3,
                             "Switching .low -> .balanced must restore host hair SpringBone motion")

        // Switch back up through every tier to Ultra and verify zero duplicate strands or GPU uploads.
        for tier in [VRMHairQuality.low, .balanced, .high, .ultra] {
            renderer.hairQuality = tier
            _ = try renderFrame(renderer: renderer)
        }
        XCTAssertEqual(model.hairStrandInstances.count, 1)
        if expectMeshShaders {
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 1)
            XCTAssertEqual(renderer.uploadedHairStrandInstanceCount, 1)
        }

        // Reverse-Z rendering (visionOS / CompositorServices depth convention) draws visible strands cleanly.
        if expectMeshShaders {
            let revModel = try await VRMModel.load(from: glb, device: device)
            let revHandle = try XCTUnwrap(revModel.embeddedHairStrandHandle)
            let revRenderer = makeConfiguredRenderer(model: revModel, quality: .ultra, useReverseZ: true)
            let revVisibleImg = try renderFrame(renderer: revRenderer)
            XCTAssertEqual(revRenderer.lastEncodedHairStrandCount, 1)
            XCTAssertTrue(revModel.setHairStrandsHidden(true, for: revHandle))
            let revHiddenImg = try renderFrame(renderer: revRenderer)
            XCTAssertGreaterThan(meanPixelDelta(revVisibleImg, revHiddenImg), 0.5,
                                 "Ultra strands must render visibly under reverse-Z depth comparison")
        }

        // Unsupported mesh-shader hardware: stays intact on Ultra with zero strand draws or uploads.
        let fallbackModel = try await VRMModel.load(from: glb, device: device)
        let unsupportedRenderer = makeConfiguredRenderer(model: fallbackModel, quality: .ultra, forceDisableMeshShaders: true)
        unsupportedRenderer.enableSpringBone = true
        XCTAssertFalse(unsupportedRenderer.supportsMeshShaderHairStrands)
        _ = try renderFrame(renderer: unsupportedRenderer)
        XCTAssertEqual(unsupportedRenderer.lastEncodedHairStrandCount, 0)
        XCTAssertEqual(unsupportedRenderer.uploadedHairStrandInstanceCount, 0)
        XCTAssertFalse(fallbackModel.meshes[0].primitives[1].isHidden)

        let fbBefore = fallbackModel.withLock { fallbackModel.nodes[16].worldPosition }
        unsupportedRenderer.applySpringBoneForce(gravity: SIMD3<Float>(12.0, -9.8, 0.0), duration: 2.0)
        try runAdvanceSimulationSteps(renderer: unsupportedRenderer, steps: 16)
        let fbAfter = fallbackModel.withLock { fallbackModel.nodes[16].worldPosition }
        XCTAssertGreaterThan(simd_distance(fbBefore, fbAfter), 1e-3,
                             "SpringBone hair motion must remain intact when mesh shader strands are unsupported")
    }

    // MARK: - 5. Documented Minimal Fixtures & Stacked Cosmetic Override Precedence

    func testBundledFixturesMatchTheDocumentation() throws {
        let docURL = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("docs/ARKAVO_HAIR_STRANDS.md")
        guard FileManager.default.fileExists(atPath: docURL.path) else {
            throw XCTSkip("docs/ARKAVO_HAIR_STRANDS.md needs a repository checkout")
        }
        let markdown = try String(contentsOf: docURL, encoding: .utf8)
        for name in ["headLocal", "modelBindSpace"] {
            let documented = try JSONSerialization.jsonObject(with: documentedFixture(name, in: markdown)) as? NSDictionary
            let bundled = try JSONSerialization.jsonObject(with: bundledFixture(name)) as? NSDictionary
            XCTAssertNotNil(documented)
            XCTAssertEqual(bundled, documented,
                           "Copy the \(name) example into TestData/HairStrands/\(name).json")
        }
    }

    func testDocumentedMinimalFixturesAndStackedCosmeticOverridePrecedence() async throws {
        let headLocalFixtureData = try bundledFixture("headLocal")
        let modelBindFixtureData = try bundledFixture("modelBindSpace")

        let decodedHeadLocal = try JSONDecoder().decode(VRMHairStrandAsset.self, from: headLocalFixtureData)
        let decodedModelBind = try JSONDecoder().decode(VRMHairStrandAsset.self, from: modelBindFixtureData)
        XCTAssertEqual(decodedHeadLocal.space, .headLocal)
        XCTAssertEqual(decodedModelBind.space, .modelBindSpace)

        let headLocalObj = try XCTUnwrap(try JSONSerialization.jsonObject(with: headLocalFixtureData) as? [String: Any])
        let modelBindObj = try XCTUnwrap(try JSONSerialization.jsonObject(with: modelBindFixtureData) as? [String: Any])

        // Both documented fixtures must load cleanly when embedded in a VRM.
        let bindFixtureModel = try await VRMModel.load(from: try makeSyntheticHairVRM(embeddedStrandsJSON: modelBindObj), device: device)
        XCTAssertEqual(bindFixtureModel.hairStrandInstances.first?.asset, decodedModelBind)
        XCTAssertTrue(bindFixtureModel.loadDiagnostics.isEmpty)

        let glb = try makeSyntheticHairVRM(embeddedStrandsJSON: headLocalObj)
        let model = try await VRMModel.load(from: glb, device: device)
        let embeddedHandle = try XCTUnwrap(model.embeddedHairStrandHandle)
        let embeddedInst = try XCTUnwrap(model.hairStrandInstances.first)
        XCTAssertEqual(embeddedInst.asset, decodedHeadLocal)

        let expectMeshShaders = VRMHairStrandSystem.supportsMeshShaderStrands(device: device)
        let renderer = makeConfiguredRenderer(model: model, quality: .ultra)
        _ = try renderFrame(renderer: renderer)
        if expectMeshShaders {
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 1)
        }

        // 1. Replacement hair cosmetic (hideHostHair: true, muteHostHairSpringBones: true) hides host hair & suppresses embedded strands.
        let cosmeticGLB = try makeCosmeticReplacementHairGLB()
        let cosmeticAsset = try await VRMCosmeticAsset.load(from: cosmeticGLB, device: device)
        let cosmeticHandle = try model.attachHairCosmetic(cosmeticAsset)
        XCTAssertTrue(embeddedInst.isSuppressedByOverride)
        XCTAssertTrue(embeddedInst.isEffectivelyHidden)
        XCTAssertTrue(model.meshes[0].primitives[1].isHidden)
        XCTAssertFalse(model.withLock { model.mutedHostSpringChainIndices.isEmpty })
        _ = try renderFrame(renderer: renderer)
        XCTAssertEqual(renderer.lastEncodedHairStrandCount, 0,
                       "Replacement hair cosmetic must suppress embedded strands on Ultra")

        // 2. Stack an explicit replacement strand asset on top, then detach the cosmetic first:
        //    host hair MUST stay hidden, spring chains MUST stay muted, and embedded strands MUST stay suppressed.
        let overrideStrands = makeHeadLocalFixtureAsset()
        let overrideStrandHandle = model.attachHairStrands(
            overrideStrands,
            options: VRMHairStrandOptions(hideHostHair: true, muteHostHairSpringBones: true)
        )
        model.detach(cosmeticHandle)
        XCTAssertTrue(model.meshes[0].primitives[1].isHidden,
                      "Host hair mesh must stay hidden while stacked explicit strand replacement remains attached")
        XCTAssertFalse(model.withLock { model.mutedHostSpringChainIndices.isEmpty },
                       "Host hair SpringBone chains must stay muted while stacked strand replacement requests muting")
        XCTAssertTrue(embeddedInst.isSuppressedByOverride,
                      "Embedded strands must stay suppressed while explicit strand override remains attached")
        _ = try renderFrame(renderer: renderer)
        if expectMeshShaders {
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 1,
                           "Only the explicit replacement strand asset should render")
        }

        // Stack another cosmetic and test detachAll() while explicit strand override stays active.
        _ = try model.attachHairCosmetic(cosmeticAsset)
        _ = model.detachAll()
        XCTAssertTrue(model.meshes[0].primitives[1].isHidden,
                      "detachAll() must not unhide host hair while an explicit strand override remains active")
        XCTAssertTrue(embeddedInst.isSuppressedByOverride)

        // Detaching the final explicit strand override restores host hair, spring chains, and embedded strands.
        XCTAssertTrue(model.detachHairStrands(overrideStrandHandle))
        XCTAssertFalse(embeddedInst.isSuppressedByOverride)
        XCTAssertFalse(embeddedInst.isEffectivelyHidden)
        XCTAssertFalse(model.meshes[0].primitives[1].isHidden)
        XCTAssertTrue(model.withLock { model.mutedHostSpringChainIndices.isEmpty })
        _ = try renderFrame(renderer: renderer)
        if expectMeshShaders {
            XCTAssertEqual(renderer.lastEncodedHairStrandCount, 1)
        }

        // 3. Reverse detach order: attach strands first, then cosmetic, detach strands first -> cosmetic still owns host hair.
        let strandFirst = model.attachHairStrands(overrideStrands, options: VRMHairStrandOptions(hideHostHair: true))
        let cosmeticSecond = try model.attachHairCosmetic(cosmeticAsset)
        XCTAssertTrue(model.detachHairStrands(strandFirst))
        XCTAssertTrue(model.meshes[0].primitives[1].isHidden,
                      "Host hair must stay hidden when first strand override detaches while hair cosmetic remains")
        XCTAssertTrue(embeddedInst.isSuppressedByOverride)
        model.detach(cosmeticSecond)
        XCTAssertFalse(model.meshes[0].primitives[1].isHidden)
        XCTAssertFalse(embeddedInst.isSuppressedByOverride)

        // 4. Additive cosmetic (hideHostHair: false) leaves embedded strands active.
        let additiveHandle = try model.attachHairCosmetic(
            cosmeticAsset,
            options: VRMHairCosmeticOptions(hideHostHair: false, muteHostHairSpringBones: false)
        )
        XCTAssertFalse(embeddedInst.isSuppressedByOverride)
        model.detach(additiveHandle)

        // 5. Explicitly detaching embedded strands clears embeddedHairStrandHandle and never re-mounts on reload.
        XCTAssertTrue(model.detachHairStrands(embeddedHandle))
        XCTAssertNil(model.embeddedHairStrandHandle)
        XCTAssertTrue(model.hairStrandInstances.isEmpty)
        renderer.loadModelWithoutWarmup(model)
        renderer.hairQuality = .high
        renderer.hairQuality = .ultra
        XCTAssertTrue(model.hairStrandInstances.isEmpty)
    }
}
