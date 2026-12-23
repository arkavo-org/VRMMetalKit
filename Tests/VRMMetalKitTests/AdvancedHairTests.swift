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
import ImageIO
import Metal
import UniformTypeIdentifiers
import XCTest
import simd
@testable import VRMMetalKit

@MainActor
final class AdvancedHairTests: XCTestCase {
    private var device: MTLDevice!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    // MARK: - Struct Alignment & Shader Layout Parity

    func testHairUniformStructLayoutsMatchMetal() {
        XCTAssertEqual(MemoryLayout<MToonMaterialUniforms>.stride, 592)
        XCTAssertEqual(MemoryLayout<HairExtensionUniforms>.stride, 176)
        XCTAssertEqual(MemoryLayout<HairShadowPassUniforms>.stride, 144)
        XCTAssertEqual(MemoryLayout<HairGuideControlPointGPU>.stride, 48)
        XCTAssertEqual(MemoryLayout<HairGuideDescriptorGPU>.stride, 48)
        XCTAssertEqual(MemoryLayout<HairSkinnedGuidePointGPU>.stride, 32)
        XCTAssertEqual(MemoryLayout<HairStrandFrameUniformsGPU>.stride, 608)
    }

    // MARK: - Quality Tiers & Runtime Scaling

    func testHairQualityProfilesAndRoleRecommendations() {
        XCTAssertEqual(VRMHairQuality.off.profile.shadingTier, .none)
        XCTAssertEqual(VRMHairQuality.low.profile.shadingTier, .none)
        XCTAssertFalse(VRMHairQuality.low.profile.physicsEnabled)
        XCTAssertEqual(VRMHairQuality.low.profile.maxActiveHairSpringChains, 0)

        XCTAssertEqual(VRMHairQuality.balanced.profile.shadingTier, .singleLobe)
        XCTAssertEqual(VRMHairQuality.balanced.profile.physicsUpdateDivisor, 2)
        XCTAssertFalse(VRMHairQuality.balanced.profile.enableMeshShaderStrands)

        XCTAssertEqual(VRMHairQuality.high.profile.shadingTier, .dualLobeMarschner)
        XCTAssertTrue(VRMHairQuality.high.profile.enableHairShadow)
        XCTAssertEqual(VRMHairQuality.high.profile.physicsUpdateDivisor, 1)

        XCTAssertEqual(VRMHairQuality.ultra.profile.shadingTier, .dualLobeMarschner)
        XCTAssertTrue(VRMHairQuality.ultra.profile.enableHairShadow)
        XCTAssertTrue(VRMHairQuality.ultra.profile.enableMeshShaderStrands)
        XCTAssertEqual(VRMHairQuality.ultra.profile.strandDensityScale, 1.0)

        XCTAssertEqual(VRMHairQuality.recommended(for: .mainSpeaker, isMobileGPU: false), .ultra)
        XCTAssertEqual(VRMHairQuality.recommended(for: .mainSpeaker, isMobileGPU: true), .balanced)
        XCTAssertEqual(VRMHairQuality.recommended(for: .listener, isMobileGPU: false), .high)
        XCTAssertEqual(VRMHairQuality.recommended(for: .background, isMobileGPU: false), .low)

        let ultra = VRMHairQuality.ultra.profile
        XCTAssertTrue(ultra.matchesHairMaterial("N00_000_Hair_00_HAIR"))
        XCTAssertTrue(ultra.matchesHairMaterial("LongBangs"))
        XCTAssertFalse(ultra.matchesHairMaterial("FaceEyebrow_00"))
        XCTAssertFalse(ultra.matchesHairMaterial("EyeLash_00"))
        XCTAssertFalse(ultra.matchesHairMaterial("Face_00_SKIN"))
        XCTAssertTrue(ultra.matchesFaceShadowReceiver("Face_00_SKIN"))
        XCTAssertFalse(ultra.matchesFaceShadowReceiver("N00_000_Hair_00_HAIR"))
        XCTAssertFalse(ultra.matchesFaceShadowReceiver("EyeIris_00"))
    }

    func testRendererConfigApplyHairQualityAndRuntimeSwitching() throws {
        var config = RendererConfig(strict: .off, colorPixelFormat: .bgra8Unorm_srgb)
        config.sampleCount = 4
        config.applyHairQuality(.ultra)
        XCTAssertEqual(config.hairQuality, .ultra)
        XCTAssertTrue(config.alphaToCoverageForMASK)
        XCTAssertTrue(config.surfaceExtensionsEnabled)
        XCTAssertTrue(config.advancedHairShadersEnabled)

        let host = try makeSyntheticHostModel(headColliderRadius: 0.10, hairChainCount: 3)
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.loadModelWithoutWarmup(host)
        XCTAssertEqual(renderer.hairQuality, .ultra)
        XCTAssertEqual(renderer.springBoneComputeSystem?.updateDivisor, 1)
        XCTAssertTrue(renderer.enableSpringBone)

        renderer.hairQuality = .balanced
        XCTAssertEqual(renderer.hairProfile, .balanced)
        XCTAssertEqual(renderer.springBoneComputeSystem?.updateDivisor, 2)
        XCTAssertTrue(renderer.enableSpringBone)

        // Switching to .low drops hair SpringBone chains via maxActiveHairSpringChains = 0
        // without latching enableSpringBone = false (non-hair cloth/skirt physics keep running).
        renderer.hairQuality = .low
        XCTAssertTrue(renderer.enableSpringBone)
        XCTAssertEqual(host.withLock { host.maxActiveHairSpringChains }, 0)
        let lowLayout = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }
        XCTAssertEqual(lowLayout.chains.map(\.name), ["SkirtFront"])

        // Raising tier back to .high restores full hair SpringBone physics cleanly.
        renderer.hairQuality = .high
        XCTAssertTrue(renderer.enableSpringBone)
        XCTAssertEqual(renderer.springBoneComputeSystem?.updateDivisor, 1)
        XCTAssertNil(host.withLock { host.maxActiveHairSpringChains })
        let highLayout = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }
        XCTAssertEqual(highLayout.chains.count, 4)

        // Switching back to .off also restores default divisor and uncapped hair chains.
        renderer.hairQuality = .balanced
        renderer.hairQuality = .off
        XCTAssertTrue(renderer.enableSpringBone)
        XCTAssertEqual(renderer.springBoneComputeSystem?.updateDivisor, 1)
        XCTAssertNil(host.withLock { host.maxActiveHairSpringChains })

        // Passing hairQuality directly to RendererConfig.init must also enable MASK A2C when multisampled.
        let initBalancedConfig = RendererConfig(
            strict: .off,
            sampleCount: 4,
            hairQuality: .balanced
        )
        XCTAssertTrue(initBalancedConfig.effectiveAlphaToCoverageForMASK)
        let initBalancedRenderer = VRMRenderer(device: device, config: initBalancedConfig)
        XCTAssertEqual(initBalancedRenderer.alphaModeForUniform(alphaMode: .mask, isSkinned: true), 3)
        XCTAssertEqual(VRMHairQuality.low.profile.physicsUpdateDivisor, 1)
    }

    func testMeshShaderCapabilityGuardRejectsParavirtualAndSimulator() {
        XCTAssertTrue(VRMHairStrandSystem.supportsMeshShaderStrands(
            deviceName: "Apple M4 Max",
            supportsMetal3: true,
            isSimulator: false
        ))
        XCTAssertFalse(VRMHairStrandSystem.supportsMeshShaderStrands(
            deviceName: "Apple Paravirtual device",
            supportsMetal3: true,
            isSimulator: false
        ))
        XCTAssertFalse(VRMHairStrandSystem.supportsMeshShaderStrands(
            deviceName: "Apple M4 Max",
            supportsMetal3: true,
            isSimulator: true
        ))
        XCTAssertFalse(VRMHairStrandSystem.supportsMeshShaderStrands(
            deviceName: "Intel Iris Plus Graphics",
            supportsMetal3: false,
            isSimulator: false
        ))
    }

    // MARK: - Cosmetic Hair Fitting, Host Hair Hiding & SpringBone Muting

    private func packGLB(json: [String: Any], bin: Data) throws -> Data {
        let jsonRaw = try JSONSerialization.data(withJSONObject: json, options: [])
        let jsonPad = (4 - (jsonRaw.count % 4)) % 4
        var jsonChunk = jsonRaw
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

    /// Builds a head-only skinned hair cosmetic GLB carrying a 3-joint ponytail SpringBone chain
    /// and `ARKAVO_vrm_cosmetics.hairFit` skull radius metadata.
    private func makeCosmeticHairGLB(authoredHeadRadiusM: Float = 0.10) throws -> Data {
        let positions: [Float] = [
            -0.08, 0.02, -0.05,
             0.08, 0.02, -0.05,
             0.00, -0.25, -0.08,
        ]
        let normals: [Float] = [0, 0, -1, 0, 0, -1, 0, 0, -1]
        let uvs: [Float] = [0, 0, 1, 0, 0.5, 1]
        let joints: [UInt16] = [0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 0, 0]
        let weights: [Float] = [1, 0, 0, 0, 1, 0, 0, 0, 0.7, 0.3, 0, 0]
        let indices: [UInt16] = [0, 1, 2]

        // 4 inverse bind matrices: head, pony_0, pony_1, pony_2
        let ibmMats: [float4x4] = [
            matrix_identity_float4x4,
            float4x4(translation: SIMD3<Float>(0, 0.0, 0.08)),
            float4x4(translation: SIMD3<Float>(0, 0.12, 0.08)),
            float4x4(translation: SIMD3<Float>(0, 0.24, 0.08)),
        ]
        var ibmFloats: [Float] = []
        for m in ibmMats {
            for c in 0..<4 {
                ibmFloats.append(m[c].x)
                ibmFloats.append(m[c].y)
                ibmFloats.append(m[c].z)
                ibmFloats.append(m[c].w)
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
        let idxV = appendBytes(indices)
        let ibmV = appendBytes(ibmFloats)

        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0, 4]]],
            "nodes": [
                ["name": "Head", "translation": [0, 0, 0], "children": [1]],
                ["name": "J_Sec_CosmeticPony_0", "translation": [0, 0, -0.08], "children": [2]],
                ["name": "J_Sec_CosmeticPony_1", "translation": [0, -0.12, 0], "children": [3]],
                ["name": "J_Sec_CosmeticPony_2", "translation": [0, -0.12, 0]],
                ["name": "CosmeticHairMesh", "mesh": 0, "skin": 0],
            ],
            "skins": [[
                "joints": [0, 1, 2, 3],
                "inverseBindMatrices": 6,
            ]],
            "meshes": [[
                "name": "CosmeticHair",
                "primitives": [[
                    "attributes": [
                        "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2,
                        "JOINTS_0": 3, "WEIGHTS_0": 4,
                    ],
                    "indices": 5,
                    "material": 0,
                ]],
            ]],
            "materials": [[
                "name": "Cosmetic_Ponytail_HAIR",
                "pbrMetallicRoughness": ["baseColorFactor": [0.7, 0.2, 0.3, 1.0]],
            ]],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [
                ["buffer": 0, "byteOffset": posV.offset, "byteLength": posV.length],
                ["buffer": 0, "byteOffset": nrmV.offset, "byteLength": nrmV.length],
                ["buffer": 0, "byteOffset": uvV.offset, "byteLength": uvV.length],
                ["buffer": 0, "byteOffset": jntV.offset, "byteLength": jntV.length],
                ["buffer": 0, "byteOffset": wgtV.offset, "byteLength": wgtV.length],
                ["buffer": 0, "byteOffset": idxV.offset, "byteLength": idxV.length],
                ["buffer": 0, "byteOffset": ibmV.offset, "byteLength": ibmV.length],
            ],
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [-0.08, -0.25, -0.08], "max": [0.08, 0.02, -0.05]],
                ["bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"],
                ["bufferView": 3, "componentType": 5123, "count": 3, "type": "VEC4"],
                ["bufferView": 4, "componentType": 5126, "count": 3, "type": "VEC4"],
                ["bufferView": 5, "componentType": 5123, "count": 3, "type": "SCALAR"],
                ["bufferView": 6, "componentType": 5126, "count": 4, "type": "MAT4"],
            ],
            "extensionsUsed": ["VRMC_springBone", "ARKAVO_vrm_cosmetics"],
            "extensions": [
                "VRMC_springBone": [
                    "specVersion": "1.0",
                    "springs": [[
                        "name": "CosmeticPonytail",
                        "joints": [
                            ["node": 1, "stiffness": 0.6, "dragForce": 0.4, "gravityPower": 0.8, "hitRadius": 0.02],
                            ["node": 2, "stiffness": 0.6, "dragForce": 0.4, "gravityPower": 0.8, "hitRadius": 0.02],
                            ["node": 3, "stiffness": 0.6, "dragForce": 0.4, "gravityPower": 0.8, "hitRadius": 0.02],
                        ],
                    ]],
                ],
                "ARKAVO_vrm_cosmetics": [
                    "schemaVersion": "0.1",
                    "hairFit": [
                        "headRadiusM": authoredHeadRadiusM,
                        "headCenterOffset": [0.0, 0.08, 0.0],
                    ],
                ],
            ],
        ]
        return try packGLB(json: json, bin: bin)
    }

    private func makeSyntheticHostModel(headColliderRadius: Float = 0.10, hairChainCount: Int = 2) throws -> VRMModel {
        let gltf = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"{"asset":{"version":"2.0"}}"#.utf8))
        let meta = VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/")
        let humanoid = VRMHumanoid()
        humanoid.humanBones[.hips] = VRMHumanoid.VRMHumanBone(node: 0)
        humanoid.humanBones[.chest] = VRMHumanoid.VRMHumanBone(node: 1)
        humanoid.humanBones[.head] = VRMHumanoid.VRMHumanBone(node: 2)

        let model = VRMModel(specVersion: .v1_0, meta: meta, humanoid: humanoid, gltf: gltf)
        model.device = device

        let hips = VRMNode(index: 0, name: "Hips", translation: SIMD3<Float>(0, 0.9, 0))
        let chest = VRMNode(index: 1, name: "Chest", translation: SIMD3<Float>(0, 0.4, 0))
        let head = VRMNode(index: 2, name: "Head", translation: SIMD3<Float>(0, 0.3, 0))
        chest.setParentOffline(hips); hips.children.append(chest)
        head.setParentOffline(chest); chest.children.append(head)

        // Non-hair skirt chain under Hips
        let s0 = VRMNode(index: 3, name: "Skirt_0", translation: SIMD3<Float>(0, -0.05, 0.12))
        let s1 = VRMNode(index: 4, name: "Skirt_1", translation: SIMD3<Float>(0, -0.15, 0))
        s0.setParentOffline(hips); hips.children.append(s0)
        s1.setParentOffline(s0); s0.children.append(s1)

        var nodes: [VRMNode] = [hips, chest, head, s0, s1]
        var sb = VRMSpringBone()
        sb.colliders = [
            VRMCollider(node: 2, shape: .sphere(offset: SIMD3<Float>(0, 0.05, 0), radius: headColliderRadius)),
            VRMCollider(node: 1, shape: .sphere(offset: .zero, radius: 0.12)),
        ]
        sb.colliderGroups = [
            VRMColliderGroup(name: "HeadGroup", colliders: [0]),
            VRMColliderGroup(name: "ChestGroup", colliders: [1]),
        ]

        // Skirt spring (must stay active when hair cosmetic replaces base hair)
        var skirtSpring = VRMSpring(name: "SkirtFront")
        skirtSpring.joints = [3, 4].map { VRMSpringJoint(node: $0) }
        sb.springs.append(skirtSpring)

        // Hair springs under Head
        for c in 0..<hairChainCount {
            let baseIdx = nodes.count
            let h0 = VRMNode(index: baseIdx, name: "Hair\(c)_0", translation: SIMD3<Float>(Float(c) * 0.04, 0, -0.08))
            let h1 = VRMNode(index: baseIdx + 1, name: "Hair\(c)_1", translation: SIMD3<Float>(0, -0.14, 0))
            let h2 = VRMNode(index: baseIdx + 2, name: "Hair\(c)_2", translation: SIMD3<Float>(0, -0.14, 0))
            h0.setParentOffline(head); head.children.append(h0)
            h1.setParentOffline(h0); h0.children.append(h1)
            h2.setParentOffline(h1); h1.children.append(h2)
            nodes.append(contentsOf: [h0, h1, h2])

            var hairSpring = VRMSpring(name: "HostHair_\(c)")
            hairSpring.joints = [baseIdx, baseIdx + 1, baseIdx + 2].map { VRMSpringJoint(node: $0) }
            sb.springs.append(hairSpring)
        }

        hips.updateWorldTransform()
        model.nodes = nodes
        model.springBone = sb

        // Add host materials & primitives: Face skin + Base Hair
        let faceMat = VRMMaterial(name: "Face_00_SKIN")
        let hairMat = VRMMaterial(name: "Base_Hair_00")
        model.materials = [faceMat, hairMat]

        let mesh = VRMMesh(name: "AvatarMesh")
        let facePrim = VRMPrimitive()
        facePrim.materialIndex = 0
        let hairPrim = VRMPrimitive()
        hairPrim.materialIndex = 1
        mesh.primitives = [facePrim, hairPrim]
        model.meshes = [mesh]
        model.finalizeModelLocalBounds()
        return model
    }

    func testAttachHairCosmeticHidesBaseHairMutesHostHairSpringsAndRestoresOnDetach() async throws {
        let host = try makeSyntheticHostModel(headColliderRadius: 0.10, hairChainCount: 2)
        let glb = try makeCosmeticHairGLB(authoredHeadRadiusM: 0.10)
        let hairAsset = try await VRMCosmeticAsset.load(from: glb, device: device)

        XCTAssertEqual(hairAsset.hairFit?.headRadiusM, 0.10)

        let baselineLayout = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }
        XCTAssertEqual(baselineLayout.chains.count, 3) // 1 skirt + 2 host hair

        let customDye = VRMHairStyle.ombre(
            root: SIMD3<Float>(0.2, 0.05, 0.1),
            mid: SIMD3<Float>(0.6, 0.15, 0.25),
            tip: SIMD3<Float>(0.9, 0.45, 0.55)
        )
        let handle = try host.attachHairCosmetic(hairAsset, options: VRMHairCosmeticOptions(style: customDye))

        // Host hair primitive hidden, face skin untouched
        XCTAssertFalse(host.meshes[0].primitives[0].isHidden)
        XCTAssertTrue(host.meshes[0].primitives[1].isHidden)
        XCTAssertEqual(host.attachment(for: handle)?.hairStyle, customDye)
        XCTAssertEqual(host.attachment(for: handle)?.firstPersonFlag, .thirdPersonOnly)

        // Composed layout must drop the 2 hidden host hair chains, keep the skirt chain,
        // and include the 1 cosmetic ponytail chain.
        let equippedLayout = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }
        XCTAssertEqual(equippedLayout.chains.count, 2)
        XCTAssertEqual(equippedLayout.chains.map(\.name), ["SkirtFront", "CosmeticPonytail"])

        // Detach restores host hair visibility AND host hair SpringBone chains atomically.
        _ = host.detach(handle)
        XCTAssertFalse(host.meshes[0].primitives[1].isHidden)
        let restoredLayout = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }
        XCTAssertEqual(restoredLayout.chains.count, 3)
    }

    func testAttachHairCosmeticWithHideHostHairFalsePreservesHostHairSpringBones() async throws {
        let host = try makeSyntheticHostModel(headColliderRadius: 0.10, hairChainCount: 2)
        let glb = try makeCosmeticHairGLB(authoredHeadRadiusM: 0.10)
        let hairAsset = try await VRMCosmeticAsset.load(from: glb, device: device)

        // Default muteHostHairSpringBones is true, but when hideHostHair is false
        // the visible host hair must keep its SpringBone simulation active.
        let handle = try host.attachHairCosmetic(hairAsset, options: VRMHairCosmeticOptions(hideHostHair: false))
        XCTAssertFalse(host.meshes[0].primitives[1].isHidden)
        let layout = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }
        XCTAssertEqual(layout.chains.count, 4) // 1 skirt + 2 visible host hair + 1 cosmetic ponytail
        _ = host.detach(handle)
    }

    func testAttachHairCosmeticPreservesNonHairHeadAccessorySpringsAndUnmatchedMatcher() async throws {
        let host = try makeSyntheticHostModel(headColliderRadius: 0.10, hairChainCount: 1)
        // Add a non-hair head accessory SpringBone chain (e.g. a hat ribbon under Head).
        let headNode = try XCTUnwrap(host.humanoid?.getBoneNode(.head).flatMap { host.nodes[safe: $0] })
        let ribbonRootIdx = host.nodes.count
        let ribbonRoot = VRMNode(
            index: ribbonRootIdx,
            gltfNode: GLTFNode(name: "RibbonRoot", translation: [0.06, 0.14, 0.0])
        )
        let ribbonTipIdx = ribbonRootIdx + 1
        let ribbonTip = VRMNode(
            index: ribbonTipIdx,
            gltfNode: GLTFNode(name: "RibbonTip", translation: [0.0, -0.08, 0.0])
        )
        ribbonRoot.parent = headNode
        headNode.children.append(ribbonRoot)
        ribbonTip.parent = ribbonRoot
        ribbonRoot.children.append(ribbonTip)
        host.nodes.append(contentsOf: [ribbonRoot, ribbonTip])
        var ribbonSpring = VRMSpring(name: "HeadRibbon")
        ribbonSpring.joints = [
            VRMSpringJoint(node: ribbonRootIdx),
            VRMSpringJoint(node: ribbonTipIdx),
        ]
        host.springBone?.springs.append(ribbonSpring)
        host.nodes[0].updateWorldTransform()

        let glb = try makeCosmeticHairGLB(authoredHeadRadiusM: 0.10)
        let hairAsset = try await VRMCosmeticAsset.load(from: glb, device: device)

        // 1. Default matcher hides Base_Hair_00 and mutes HairBack_0, while preserving SkirtFront AND HeadRibbon.
        let handle = try host.attachHairCosmetic(hairAsset)
        let equippedNames = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }.chains.map(\.name)
        XCTAssertEqual(equippedNames, ["SkirtFront", "HeadRibbon", "CosmeticPonytail"])
        _ = host.detach(handle)

        // 2. When hostHairMaterialMatcher hides zero primitives, host hair SpringBone chains must NOT be muted.
        let unmatchedHandle = try host.attachHairCosmetic(
            hairAsset,
            options: VRMHairCosmeticOptions(
                hideHostHair: true,
                muteHostHairSpringBones: true,
                hostHairMaterialMatcher: { _ in false }
            )
        )
        XCTAssertFalse(host.meshes[0].primitives[1].isHidden)
        let unmatchedNames = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }.chains.map(\.name)
        XCTAssertTrue(unmatchedNames.contains("HostHair_0"))
        XCTAssertTrue(unmatchedNames.contains("HeadRibbon"))
        _ = host.detach(unmatchedHandle)
    }

    func testHeadOnlyHairCosmeticScalesForChibiAndLargeHeadsViaHairFitMetadata() async throws {
        let chibiHost = try makeSyntheticHostModel(headColliderRadius: 0.06, hairChainCount: 0)
        let largeHost = try makeSyntheticHostModel(headColliderRadius: 0.15, hairChainCount: 0)
        let glb = try makeCosmeticHairGLB(authoredHeadRadiusM: 0.10)
        let hairAsset = try await VRMCosmeticAsset.load(from: glb, device: device)

        let chibiHandle = try chibiHost.attachHairCosmetic(hairAsset)
        let largeHandle = try largeHost.attachHairCosmetic(hairAsset)

        let chibiPrim = try XCTUnwrap(chibiHost.attachment(for: chibiHandle)?.meshes.first?.primitives.first)
        let largePrim = try XCTUnwrap(largeHost.attachment(for: largeHandle)?.meshes.first?.primitives.first)

        let chibiSpan = chibiPrim.localMax.x - chibiPrim.localMin.x
        let largeSpan = largePrim.localMax.x - largePrim.localMin.x
        // Authored width = 0.16 m; chibi scale = 0.6 -> ~0.096 m; large scale = 1.5 -> ~0.24 m
        XCTAssertEqual(chibiSpan, 0.16 * 0.6, accuracy: 0.005)
        XCTAssertEqual(largeSpan, 0.16 * 1.5, accuracy: 0.005)
    }

    func testMaxActiveHairSpringChainsCapPreservesNonHairChains() throws {
        let host = try makeSyntheticHostModel(headColliderRadius: 0.10, hairChainCount: 5)
        host.setMaxActiveHairSpringChains(2)
        let layout = try host.withLock { try ComposedSpringBoneLayout.build(model: host) }
        // 1 skirt + 2 kept hair chains = 3 total
        XCTAssertEqual(layout.chains.count, 3)
        XCTAssertTrue(layout.chains.contains { $0.name == "SkirtFront" })
    }

    func testSpringBonePhysicsRateDecimationSkipsIntermediateFrames() throws {
        let host = try makeSyntheticHostModel(headColliderRadius: 0.10, hairChainCount: 1)
        try host.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: host)
        system.updateDivisor = 2

        var executedFrames = 0
        for _ in 0..<6 {
            system.update(model: host, deltaTime: 1.0 / 60.0)
            system.waitForPendingFrame()
            if system.lastExecutedSubstepCount > 0 {
                executedFrames += 1
            }
        }
        XCTAssertEqual(executedFrames, 3, "updateDivisor = 2 should execute GPU physics on half the frames")
    }

    // MARK: - GPU Visual Rendering Across All Tiers & Ultra Metal 4 Mesh-Shader Strands

    private func fixtureAvatarURL() -> URL? {
        let fileNames = [
            "AvatarSample_A_1.0.vrm.glb",
            "AvatarSample_U_1.0.vrm.glb",
            "vroid_default_F_1_0.vrm",
        ]
        var searchDirs: [URL] = []
        let env = ProcessInfo.processInfo.environment
        if let path = env["MUSE_RESOURCES_PATH"], !path.isEmpty {
            searchDirs.append(URL(fileURLWithPath: path, isDirectory: true))
        }
        if let path = env["VRM_MODELS_PATH"], !path.isEmpty {
            searchDirs.append(URL(fileURLWithPath: path, isDirectory: true))
        }
        let repoRoot = URL(fileURLWithPath: getProjectRoot(), isDirectory: true)
        searchDirs.append(repoRoot)
        // Also check primary checkout root when running from a git worktree under `.worktrees/`.
        if repoRoot.deletingLastPathComponent().lastPathComponent == ".worktrees" {
            searchDirs.append(repoRoot.deletingLastPathComponent().deletingLastPathComponent())
        }
        for dir in searchDirs {
            for name in fileNames {
                let candidate = dir.appendingPathComponent(name)
                if FileManager.default.fileExists(atPath: candidate.path) {
                    return candidate
                }
            }
        }
        for name in fileNames {
            let url = URL(fileURLWithPath: name)
            if let bundled = Bundle.module.url(
                forResource: url.deletingPathExtension().lastPathComponent,
                withExtension: url.pathExtension
            ) {
                return bundled
            }
        }
        return nil
    }

    /// Builds a self-contained VRM 1.0 head + face + hair card GLB in memory so CI runners
    /// exercise every GPU hair tier, shadow map, dye, and Ultra mesh-shader strand path
    /// without depending on external avatar files.
    private func makeSyntheticRenderableHeadVRM(includeTexturelessMaskOverlay: Bool = false) throws -> Data {
        // Face quad at z = 0.08 (y in [1.45, 1.65]), Hair bangs quad in front at z = 0.11 (y in [1.56, 1.68]).
        let positions: [Float] = [
            // Face (verts 0..3)
            -0.09, 1.44, 0.08,
             0.09, 1.44, 0.08,
             0.09, 1.66, 0.08,
            -0.09, 1.66, 0.08,
            // Hair bangs & crown card (verts 4..7)
            -0.11, 1.54, 0.115,
             0.11, 1.54, 0.115,
             0.11, 1.69, 0.115,
            -0.11, 1.69, 0.115,
        ]
        let normals: [Float] = [
            0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
            0, 0.15, 0.9887,  0, 0.15, 0.9887,  0, 0.15, 0.9887,  0, 0.15, 0.9887,
        ]
        let uvs: [Float] = [
            0, 1,  1, 1,  1, 0,  0, 0,
            0, 1,  1, 1,  1, 0,  0, 0,
        ]
        let joints: [UInt16] = Array(repeating: 0, count: 8 * 4)
        var weights: [Float] = []
        for _ in 0..<8 { weights.append(contentsOf: [1, 0, 0, 0]) }
        let faceIdx: [UInt16] = [0, 1, 2, 0, 2, 3]
        let hairIdx: [UInt16] = [4, 5, 6, 4, 6, 7]

        // IBM for head bone at (0, 1.46, 0)
        let ibm: [Float] = [
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, -1.46, 0, 1,
        ]

        var bin = Data()
        func appendFloats(_ arr: [Float]) -> (offset: Int, length: Int) {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            arr.withUnsafeBytes { bin.append(contentsOf: $0) }
            return (offset, arr.count * 4)
        }
        func appendU16(_ arr: [UInt16]) -> (offset: Int, length: Int) {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            arr.withUnsafeBytes { bin.append(contentsOf: $0) }
            return (offset, arr.count * 2)
        }

        let posV = appendFloats(positions)
        let nrmV = appendFloats(normals)
        let uvV = appendFloats(uvs)
        let jntV = appendU16(joints)
        let wgtV = appendFloats(weights)
        let fIdxV = appendU16(faceIdx)
        let hIdxV = appendU16(hairIdx)
        let ibmV = appendFloats(ibm)

        var materials: [[String: Any]] = [
            [
                "name": "Face_00_SKIN",
                "doubleSided": true,
                "pbrMetallicRoughness": ["baseColorFactor": [0.92, 0.78, 0.68, 1.0]],
                "extensions": [
                    "VRMC_materials_mtoon": [
                        "specVersion": "1.0",
                        "shadeColorFactor": [0.72, 0.54, 0.46],
                        "shadingToonyFactor": 0.4,
                        "shadingShiftFactor": 0.0,
                    ]
                ],
            ],
            [
                "name": "N00_000_Hair_00_HAIR",
                "doubleSided": true,
                "pbrMetallicRoughness": ["baseColorFactor": [0.10, 0.05, 0.03, 1.0]],
                "extensions": [
                    "VRMC_materials_mtoon": [
                        "specVersion": "1.0",
                        "shadeColorFactor": [0.05, 0.025, 0.015],
                        "shadingToonyFactor": 0.6,
                        "shadingShiftFactor": 0.0,
                    ]
                ],
            ],
        ]
        var primitives: [[String: Any]] = [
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
        ]
        if includeTexturelessMaskOverlay {
            materials.append([
                "name": "Accessory_MASK_Overlay",
                "alphaMode": "MASK",
                "alphaCutoff": 0.5,
                "doubleSided": true,
                "pbrMetallicRoughness": ["baseColorFactor": [0.85, 0.20, 0.30, 1.0]],
                "extensions": [
                    "VRMC_materials_mtoon": [
                        "specVersion": "1.0",
                        "renderQueueOffsetNumber": 60,
                        "shadeColorFactor": [0.55, 0.12, 0.20],
                        "shadingToonyFactor": 0.5,
                        "shadingShiftFactor": 0.0,
                    ]
                ],
            ])
            primitives.append([
                "attributes": ["POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "JOINTS_0": 3, "WEIGHTS_0": 4],
                "indices": 5,
                "material": 2,
            ])
            materials.append([
                "name": "Accessory_BLEND_Overlay",
                "alphaMode": "BLEND",
                "doubleSided": true,
                "pbrMetallicRoughness": ["baseColorFactor": [0.95, 0.90, 0.80, 0.35]],
                "extensions": [
                    "VRMC_materials_mtoon": [
                        "specVersion": "1.0",
                        "shadeColorFactor": [0.65, 0.60, 0.55],
                        "shadingToonyFactor": 0.5,
                        "shadingShiftFactor": 0.0,
                    ]
                ],
            ])
            primitives.append([
                "attributes": ["POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2, "JOINTS_0": 3, "WEIGHTS_0": 4],
                "indices": 5,
                "material": 3,
            ])
        }

        let json: [String: Any] = [
            "asset": ["version": "2.0"],
            "extensionsUsed": ["VRMC_vrm", "VRMC_materials_mtoon", "VRMC_springBone"],
            "scene": 0,
            "scenes": [["nodes": [0, 15]]],
            "nodes": [
                ["name": "Hips", "translation": [0.0, 0.90, 0.0], "children": [1, 3, 6]],
                ["name": "Spine", "translation": [0.0, 0.25, 0.0], "children": [2, 9, 12]],
                ["name": "Head", "translation": [0.0, 0.31, 0.0]],
                ["name": "LeftUpperLeg", "translation": [0.10, -0.05, 0.0], "children": [4]],
                ["name": "LeftLowerLeg", "translation": [0.0, -0.40, 0.0], "children": [5]],
                ["name": "LeftFoot", "translation": [0.0, -0.40, 0.0]],
                ["name": "RightUpperLeg", "translation": [-0.10, -0.05, 0.0], "children": [7]],
                ["name": "RightLowerLeg", "translation": [0.0, -0.40, 0.0], "children": [8]],
                ["name": "RightFoot", "translation": [0.0, -0.40, 0.0]],
                ["name": "LeftUpperArm", "translation": [0.18, 0.20, 0.0], "children": [10]],
                ["name": "LeftLowerArm", "translation": [0.25, 0.0, 0.0], "children": [11]],
                ["name": "LeftHand", "translation": [0.22, 0.0, 0.0]],
                ["name": "RightUpperArm", "translation": [-0.18, 0.20, 0.0], "children": [13]],
                ["name": "RightLowerArm", "translation": [-0.25, 0.0, 0.0], "children": [14]],
                ["name": "RightHand", "translation": [-0.22, 0.0, 0.0]],
                ["name": "HeadMeshNode", "mesh": 0, "skin": 0],
            ],
            "skins": [["joints": [2], "inverseBindMatrices": 7]],
            "materials": materials,
            "meshes": [[
                "name": "SyntheticHead",
                "primitives": primitives,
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
                 "min": [-0.11, 1.44, 0.08], "max": [0.11, 1.69, 0.115]],
                ["bufferView": 1, "componentType": 5126, "count": 8, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": 8, "type": "VEC2"],
                ["bufferView": 3, "componentType": 5123, "count": 8, "type": "VEC4"],
                ["bufferView": 4, "componentType": 5126, "count": 8, "type": "VEC4"],
                ["bufferView": 5, "componentType": 5123, "count": 6, "type": "SCALAR"],
                ["bufferView": 6, "componentType": 5123, "count": 6, "type": "SCALAR"],
                ["bufferView": 7, "componentType": 5126, "count": 1, "type": "MAT4"],
            ],
            "extensions": [
                "VRMC_vrm": [
                    "specVersion": "1.0",
                    "meta": ["name": "SyntheticHead", "authors": ["Test"], "licenseUrl": "https://example.com"],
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
                        ["node": 2, "shape": ["sphere": ["offset": [0.0, 0.10, -0.014], "radius": 0.10]]],
                    ],
                ],
            ],
        ]
        return try packGLB(json: json, bin: bin)
    }

    func testSyntheticHeadGPUHairTiersDyeShadowAndUltraMeshStrands() async throws {
        let glb = try makeSyntheticRenderableHeadVRM()
        let model = try await VRMModel.load(from: glb, device: device)
        let size = 256

        let (lowImg, _) = try renderHeadPortrait(model: model, quality: .low, sampleCount: 1, size: size)
        let (balancedImg, _) = try renderHeadPortrait(model: model, quality: .balanced, sampleCount: 4, size: size)
        let (highImg, _) = try renderHeadPortrait(model: model, quality: .high, sampleCount: 4, size: size)

        XCTAssertGreaterThan(meanPixelDelta(highImg, lowImg), 0.3,
                             "High tier dual-lobe shading + hair-on-face shadow should differ from Low")
        XCTAssertGreaterThan(meanPixelDelta(balancedImg, lowImg), 0.05,
                             "Balanced tier single-lobe shading should differ from Low")

        // Live non-destructive ombré dye
        model.setHostHairStyle(.ombre(
            root: SIMD3<Float>(0.18, 0.03, 0.09),
            mid: SIMD3<Float>(0.55, 0.12, 0.24),
            tip: SIMD3<Float>(0.92, 0.52, 0.34),
            strength: 0.95
        ))
        let (dyedImg, _) = try renderHeadPortrait(model: model, quality: .high, sampleCount: 4, size: size)
        XCTAssertGreaterThan(meanPixelDelta(dyedImg, highImg), 1.0, "Live hair dye should recolor hair pixels")
        model.setHostHairStyle(nil)

        // Ultra Metal 4 mesh-shader GPU strands + multi-frame ring-buffered skinning stress check.
        let waves = VRMHairStrandGenerator.layeredWaves(headRadiusM: 0.10, lengthM: 0.30, strandsPerGuide: 20)
        let waveHandle = model.attachHairStrands(waves, options: VRMHairStrandOptions(hideHostHair: true))
        let (ultraWavesImg, ultraRenderer) = try renderHeadPortrait(model: model, quality: .ultra, sampleCount: 4, size: size)
        if ultraRenderer.supportsMeshShaderHairStrands {
            XCTAssertGreaterThan(meanPixelDelta(ultraWavesImg, highImg), 1.5,
                                 "Ultra mesh-shader strands should produce distinct rendered pixels")

            // Exercise ring-buffered joint/skinnedPoint slots across > maxBufferedFrames draws.
            try renderMultiFrameRingStress(renderer: ultraRenderer, model: model, size: size, frameCount: 4)
        }
        _ = model.detachHairStrands(waveHandle)
    }

    private func renderMultiFrameRingStress(
        renderer: VRMRenderer,
        model: VRMModel,
        size: Int,
        frameCount: Int
    ) throws {
        let queue = try XCTUnwrap(MetalQueueFactory.makeCommandQueue(device: device))
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm_srgb, width: size, height: size, mipmapped: false
        )
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let resolveTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))
        let sampleCount = renderer.config.sampleCount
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

        var buffers: [MTLCommandBuffer] = []
        for frame in 0..<frameCount {
            if let headIdx = model.humanoid?.getBoneNode(.head), let headNode = model.nodes[safe: headIdx] {
                headNode.rotation = simd_quatf(angle: Float(frame) * 0.08, axis: SIMD3<Float>(0, 1, 0))
            }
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
            rpd.depthAttachment.texture = depthTex
            rpd.depthAttachment.loadAction = .clear
            rpd.depthAttachment.storeAction = .dontCare
            rpd.depthAttachment.clearDepth = 1.0
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            renderer.drawOffscreen(to: resolveTex, depth: depthTex, commandBuffer: cb, renderPassDescriptor: rpd)
            cb.commit()
            buffers.append(cb)
        }
        for cb in buffers {
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
    }

    func testAdvanceSimulationWithHighAndUltraHairQualityDoesNotConflictWithSharedComputeEncoder() async throws {
        let glb = try makeSyntheticRenderableHeadVRM()
        let model = try await VRMModel.load(from: glb, device: device)
        let waves = VRMHairStrandGenerator.layeredWaves(headRadiusM: 0.10, lengthM: 0.28, strandsPerGuide: 16)
        let handle = model.attachHairStrands(waves, options: VRMHairStrandOptions(hideHostHair: false))
        defer { _ = model.detachHairStrands(handle) }

        for quality in [VRMHairQuality.high, VRMHairQuality.ultra] {
            var config = RendererConfig(strict: .off, colorPixelFormat: .bgra8Unorm_srgb)
            config.applyHairQuality(quality)
            let renderer = VRMRenderer(device: device, config: config)
            renderer.enableSpringBone = true
            renderer.loadModelWithoutWarmup(model)
            try runAdvanceSimulationStep(renderer: renderer)
        }
    }

    private func runAdvanceSimulationStep(renderer: VRMRenderer) throws {
        let queue = try XCTUnwrap(MetalQueueFactory.makeCommandQueue(device: device))
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.advanceSimulation(commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "advanceSimulation failed with Metal encoder conflict: \(String(describing: cb.error))")
    }

    func testDrawCompositeEncodesHairShadowPassForMultiAvatarHighAndUltraRenderers() async throws {
        let glb = try makeSyntheticRenderableHeadVRM()
        let modelA = try await VRMModel.load(from: glb, device: device)
        let modelB = try await VRMModel.load(from: glb, device: device)
        let waves = VRMHairStrandGenerator.layeredWaves(headRadiusM: 0.10, lengthM: 0.28, strandsPerGuide: 16)
        let strandHandle = modelB.attachHairStrands(waves, options: VRMHairStrandOptions(hideHostHair: true))
        defer { _ = modelB.detachHairStrands(strandHandle) }

        let size = 128
        let effectiveSampleCount = device.supportsTextureSampleCount(4) ? 4 : 1
        var configA = RendererConfig(strict: .off, colorPixelFormat: .bgra8Unorm_srgb)
        configA.sampleCount = effectiveSampleCount
        configA.applyHairQuality(.high)
        var configB = RendererConfig(strict: .off, colorPixelFormat: .bgra8Unorm_srgb)
        configB.sampleCount = effectiveSampleCount
        configB.applyHairQuality(.ultra)

        let rendererA = VRMRenderer(device: device, config: configA)
        let rendererB = VRMRenderer(device: device, config: configB)
        rendererA.loadModelWithoutWarmup(modelA)
        rendererB.loadModelWithoutWarmup(modelB)

        let headPos = SIMD3<Float>(0, 1.52, 0)
        let view = makeLookAt(eye: headPos + SIMD3<Float>(0, 0.02, 0.85), target: headPos, up: SIMD3<Float>(0, 1, 0))
        let proj = makePerspective(fovYRadians: 42 * .pi / 180, aspect: 1.0, near: 0.05, far: 10.0)
        rendererA.viewMatrix = view
        rendererA.projectionMatrix = proj
        rendererB.viewMatrix = view
        rendererB.projectionMatrix = proj

        try runCompositeDraw(renderers: [rendererA, rendererB], sampleCount: effectiveSampleCount, size: size)
    }

    func testUltraStrandsFollowedByTexturelessMaskA2CDrawDoesNotClobberFragmentSlot0() async throws {
        // Reproduces the exact fallback-PSO slot-0 depth-texture hazard: Ultra strands render
        // before a renderOrder >= 3 MASK (A2C) and BLEND primitive whose baseColorTexture is nil.
        let glb = try makeSyntheticRenderableHeadVRM(includeTexturelessMaskOverlay: true)
        let model = try await VRMModel.load(from: glb, device: device)
        let waves = VRMHairStrandGenerator.layeredWaves(headRadiusM: 0.10, lengthM: 0.28, strandsPerGuide: 16)
        let handle = model.attachHairStrands(waves, options: VRMHairStrandOptions(hideHostHair: true))
        defer { _ = model.detachHairStrands(handle) }

        // Test both spec-driven (BLEND fallback via enableMToonFunctionConstants=false) and
        // legacy-heuristics (MASK renderOrder=4 A2C fallback) after Ultra strand draws.
        for useLegacyHeuristics in [false, true] {
            let (img, _) = try renderHeadPortrait(
                model: model,
                quality: .ultra,
                sampleCount: 4,
                size: 128,
                legacyMaterialHeuristics: useLegacyHeuristics,
                enableMToonFunctionConstants: useLegacyHeuristics
            )
            XCTAssertEqual(img.count, 128 * 128 * 4)
        }
    }

    private func runCompositeDraw(renderers: [VRMRenderer], sampleCount: Int, size: Int) throws {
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
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.1, green: 0.1, blue: 0.1, alpha: 1.0)
        rpd.depthAttachment.texture = depthTex
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .dontCare
        rpd.depthAttachment.clearDepth = 1.0

        let queue = try XCTUnwrap(MetalQueueFactory.makeCommandQueue(device: device))
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        VRMRenderer.drawComposite(
            renderers: renderers,
            to: resolveTex,
            depth: depthTex,
            commandBuffer: cb,
            renderPassDescriptor: rpd
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "drawComposite failed: \(String(describing: cb.error))")
    }

    private func renderHeadPortrait(
        model: VRMModel,
        quality: VRMHairQuality,
        sampleCount: Int = 4,
        size: Int = 512,
        lightDir: SIMD3<Float> = simd_normalize(SIMD3<Float>(0.35, -0.68, -0.64)),
        legacyMaterialHeuristics: Bool = false,
        enableMToonFunctionConstants: Bool = true
    ) throws -> (rgba: [UInt8], renderer: VRMRenderer) {
        let effectiveSampleCount = device.supportsTextureSampleCount(sampleCount) ? sampleCount : 1
        var config = RendererConfig(strict: .off, colorPixelFormat: .bgra8Unorm_srgb)
        config.sampleCount = effectiveSampleCount
        config.legacyMaterialHeuristics = legacyMaterialHeuristics
        config.enableMToonFunctionConstants = enableMToonFunctionConstants
        config.applyHairQuality(quality)

        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModelWithoutWarmup(model)
        renderer.setLight(0, direction: lightDir, color: SIMD3<Float>(1.0, 0.96, 0.90), intensity: 1.25)
        renderer.setLight(1, direction: simd_normalize(SIMD3<Float>(-0.55, -0.20, -0.80)), color: SIMD3<Float>(0.45, 0.52, 0.65), intensity: 0.55)
        renderer.setLight(2, direction: simd_normalize(SIMD3<Float>(0.15, -0.25, 0.95)), color: SIMD3<Float>(1.0, 0.92, 0.82), intensity: 0.95)
        renderer.setAmbientColor(SIMD3<Float>(0.18, 0.18, 0.21))

        // Frame head & upper shoulders tightly so hair highlights, shadows, and strands are clearly visible.
        let headPos: SIMD3<Float> = model.withLock {
            if let headIdx = model.humanoid?.getBoneNode(.head), let node = model.nodes[safe: headIdx] {
                let p = node.worldMatrix.columns.3
                return SIMD3<Float>(p.x, p.y + 0.05, p.z)
            }
            return SIMD3<Float>(0, 1.45, 0)
        }
        let eye = headPos + SIMD3<Float>(0.10, 0.02, 0.62)
        renderer.viewMatrix = makeLookAt(eye: eye, target: headPos, up: SIMD3<Float>(0, 1, 0))
        renderer.projectionMatrix = makePerspective(fovYRadians: 38 * .pi / 180, aspect: 1.0, near: 0.05, far: 10.0)

        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm_srgb, width: size, height: size, mipmapped: false
        )
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let resolveTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        var msaaColorTex: MTLTexture?
        if effectiveSampleCount > 1 {
            let msaaDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm_srgb, width: size, height: size, mipmapped: false
            )
            msaaDesc.textureType = .type2DMultisample
            msaaDesc.sampleCount = effectiveSampleCount
            msaaDesc.usage = .renderTarget
            msaaDesc.storageMode = .private
            msaaColorTex = device.makeTexture(descriptor: msaaDesc)
        }

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false
        )
        depthDesc.textureType = effectiveSampleCount > 1 ? .type2DMultisample : .type2D
        depthDesc.sampleCount = effectiveSampleCount
        depthDesc.usage = .renderTarget
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        let rpd = MTLRenderPassDescriptor()
        if let msaaColorTex {
            rpd.colorAttachments[0].texture = msaaColorTex
            rpd.colorAttachments[0].resolveTexture = resolveTex
            rpd.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            rpd.colorAttachments[0].texture = resolveTex
            rpd.colorAttachments[0].storeAction = .store
        }
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.09, green: 0.10, blue: 0.13, alpha: 1.0)
        rpd.depthAttachment.texture = depthTex
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .dontCare
        rpd.depthAttachment.clearDepth = 1.0

        let queue = try XCTUnwrap(MetalQueueFactory.makeCommandQueue(device: device))
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.drawOffscreen(to: resolveTex, depth: depthTex, commandBuffer: cb, renderPassDescriptor: rpd)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error, "GPU command buffer failed for quality \(quality): \(String(describing: cb.error))")

        var bgra = [UInt8](repeating: 0, count: size * size * 4)
        resolveTex.getBytes(&bgra, bytesPerRow: size * 4, from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        var rgba = [UInt8](repeating: 0, count: bgra.count)
        for i in stride(from: 0, to: bgra.count, by: 4) {
            rgba[i + 0] = bgra[i + 2]
            rgba[i + 1] = bgra[i + 1]
            rgba[i + 2] = bgra[i + 0]
            rgba[i + 3] = bgra[i + 3]
        }
        return (rgba, renderer)
    }

    func testHairQualityTiersAndUltraMeshShaderStrandsRenderCleanlyOnRealAvatar() async throws {
        guard let url = fixtureAvatarURL() else {
            throw XCTSkip("No VRM avatar fixture found via MUSE_RESOURCES_PATH, VRM_MODELS_PATH, or project root")
        }

        let size = 512
        let model = try await VRMModel.load(from: url, device: device)
        let (lowImg, _) = try renderHeadPortrait(model: model, quality: .low, sampleCount: 1, size: size)
        let (balancedImg, _) = try renderHeadPortrait(model: model, quality: .balanced, sampleCount: 4, size: size)
        let (highImg, _) = try renderHeadPortrait(model: model, quality: .high, sampleCount: 4, size: size)

        // High (dual-lobe + hair-on-face shadow + A2C) must visibly enhance over Low (plain MToon).
        let diffHighVsLow = meanPixelDelta(highImg, lowImg)
        XCTAssertGreaterThan(diffHighVsLow, 0.5, "High hair tier should visibly differ from Low tier")

        // Live non-destructive ombré dye on existing avatar hair.
        model.setHostHairStyle(.ombre(
            root: SIMD3<Float>(0.18, 0.03, 0.09),
            mid: SIMD3<Float>(0.55, 0.12, 0.24),
            tip: SIMD3<Float>(0.92, 0.52, 0.34),
            highlightTint: SIMD3<Float>(1.0, 0.94, 0.90),
            strength: 0.92
        ))
        let (dyedHighImg, _) = try renderHeadPortrait(model: model, quality: .high, sampleCount: 4, size: size)
        let diffDyedVsHigh = meanPixelDelta(dyedHighImg, highImg)
        XCTAssertGreaterThan(diffDyedVsHigh, 2.0, "Live hair dye gradient should clearly recolor hair")
        model.setHostHairStyle(nil)

        guard VRMHairStrandSystem.supportsMeshShaderStrands(device: device) else {
            throw XCTSkip("Ultra strands need mesh shaders, which are disabled on this device (simulator or paravirtual GPU)")
        }

        // Ultra Tier: Metal 4 object + mesh shader GPU Strand Hair replacing host hair cleanly!
        let waves = VRMHairStrandGenerator.layeredWaves(
            headRadiusM: 0.10,
            lengthM: 0.34,
            strandsPerGuide: 28
        )
        let waveHandle = model.attachHairStrands(waves, options: VRMHairStrandOptions(hideHostHair: true))
        let (ultraWavesImg, ultraRenderer) = try renderHeadPortrait(model: model, quality: .ultra, sampleCount: 4, size: size)
        XCTAssertTrue(ultraRenderer.supportsMeshShaderHairStrands, "Apple Silicon GPU should support Metal 4 mesh-shader hair strands")
        let diffWavesVsHigh = meanPixelDelta(ultraWavesImg, highImg)
        XCTAssertGreaterThan(diffWavesVsHigh, 3.0, "Ultra mesh-shader layered waves should render distinct strand geometry")

        // Swap to Sleek Bob cosmetic strand hairstyle with midnight-indigo dye!
        _ = model.detachHairStrands(waveHandle)
        let bob = VRMHairStrandGenerator.sleekBob(headRadiusM: 0.10, strandsPerGuide: 24)
        let bobHandle = model.attachHairStrands(bob, options: VRMHairStrandOptions(hideHostHair: true))
        let (ultraBobImg, _) = try renderHeadPortrait(model: model, quality: .ultra, sampleCount: 4, size: size)
        let diffBobVsWaves = meanPixelDelta(ultraBobImg, ultraWavesImg)
        XCTAssertGreaterThan(diffBobVsWaves, 2.0, "Swapping cosmetic strand hairstyle should change silhouette and color")
        _ = model.detachHairStrands(bobHandle)

        // Also verify SpringBone-extracted GPU strands augmenting the original avatar's hair chains!
        if let extracted = VRMHairStrandGenerator.extractFromSpringBones(model: model, strandsPerGuide: 16) {
            let extHandle = model.attachHairStrands(extracted, options: VRMHairStrandOptions(hideHostHair: false))
            let (ultraExtractedImg, _) = try renderHeadPortrait(model: model, quality: .ultra, sampleCount: 4, size: size)
            XCTAssertGreaterThan(meanPixelDelta(ultraExtractedImg, lowImg), 0.5)
            _ = model.detachHairStrands(extHandle)
        }

        // Save 6-panel visual QA contact sheet for human/agent inspection.
        let outDir = FileManager.default.temporaryDirectory.appendingPathComponent("vrmmetalkit-hair-qa", isDirectory: true)
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        saveContactSheet(
            panels: [lowImg, balancedImg, highImg, dyedHighImg, ultraWavesImg, ultraBobImg],
            panelSize: size,
            columns: 3,
            to: outDir.appendingPathComponent("hair-tiers-comparison.png")
        )
    }

    // MARK: - Math & Image Helpers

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

    private func saveContactSheet(panels: [[UInt8]], panelSize: Int, columns: Int, to url: URL) {
        let rows = (panels.count + columns - 1) / columns
        let w = panelSize * columns
        let h = panelSize * rows
        var sheet = [UInt8](repeating: 255, count: w * h * 4)
        for (idx, panel) in panels.enumerated() {
            let col = idx % columns
            let row = idx / columns
            for y in 0..<panelSize {
                let dstRow = ((row * panelSize + y) * w + col * panelSize) * 4
                let srcRow = y * panelSize * 4
                sheet.replaceSubrange(dstRow..<(dstRow + panelSize * 4), with: panel[srcRow..<(srcRow + panelSize * 4)])
            }
        }
        guard let provider = CGDataProvider(data: Data(sheet) as CFData),
              let cgImage = CGImage(
                  width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32,
                  bytesPerRow: w * 4, space: CGColorSpaceCreateDeviceRGB(),
                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ),
              let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            return
        }
        CGImageDestinationAddImage(dest, cgImage, nil)
        CGImageDestinationFinalize(dest)
    }
}
