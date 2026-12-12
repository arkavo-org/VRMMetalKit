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

final class VRM20ArchitectureTests: XCTestCase {

    func testHumanoidBoneOrdinalMatchesAllCasesOrder() {
        XCTAssertEqual(VRMHumanoidBone.allCases.count, VRMHumanoidBone.boneCount)
        for (index, bone) in VRMHumanoidBone.allCases.enumerated() {
            XCTAssertEqual(bone.ordinal, index, "\(bone)")
        }
    }

    func testUpdateNodeTransformsLeavesExternallyParentedSubtreeToItsParent() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let root = VRMNode(index: 0, name: "Root", translation: [0, 1, 0])
        let humanoid = VRMHumanoid()
        humanoid.humanBones[.hips] = .init(node: 0)
        let model = try VRMModel.make(
            meta: VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/"),
            humanoid: humanoid, nodes: [root], meshes: [], materials: [], skins: [], device: device)

        let sceneNode = VRMNode(index: 99, name: "HostScene", translation: [5, 0, 0])
        root.parent = sceneNode
        sceneNode.children = [root]
        sceneNode.updateWorldTransform()
        XCTAssertEqual(root.worldMatrix.columns.3.x, 5, accuracy: 1e-6)

        model.updateNodeTransforms()
        XCTAssertEqual(root.worldMatrix.columns.3.x, 5, accuracy: 1e-6,
                       "A model node parented outside model.nodes must keep its parent's transform")
        XCTAssertEqual(root.worldMatrix.columns.3.y, 1, accuracy: 1e-6)
    }

    /// An instance must simulate like a directly loaded avatar: same colliders, whether the
    /// asset was loaded with collider augmentation or without.
    func testInstancesKeepTheSynthesizedCollidersOfTheirAsset() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().appending(path: "AvatarSample_A_1.0.vrm.glb")
        guard FileManager.default.fileExists(atPath: url.path) else { throw XCTSkip("\(url.lastPathComponent) not found") }
        for augment in [true, false] {
            let blueprint = try await VRMModel.load(
                from: url, device: device, options: VRMLoadingOptions(augmentSpringBoneColliders: augment))
            let expected = try XCTUnwrap(blueprint.springBone).syntheticColliders
            XCTAssertEqual(expected.isEmpty, !augment)
            let instance = try VRMAsset(blueprintModel: blueprint, device: device).makeInstance().runtimeModel
            let actual = try XCTUnwrap(instance.springBone).syntheticColliders
            XCTAssertEqual(actual.map { "\($0)" }, expected.map { "\($0)" }, "augment: \(augment)")
            XCTAssertEqual(instance.springBoneBuffers?.numSpheres, blueprint.springBoneBuffers?.numSpheres)
            XCTAssertEqual(instance.springBoneBuffers?.numCapsules, blueprint.springBoneBuffers?.numCapsules)
        }
    }

    func testVRMAssetSharesGPUBuffersAcrossInstancesAndBuildsResidencySet() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device")
        }

        let root = VRMNode(index: 0, name: "Hips")
        let prim = VRMPrimitive()
        prim.uploadVertices([
            VRMVertex(position: [0, 0, 0], normal: [0, 0, 1], joints: [0, 0, 0, 0], weights: [1, 0, 0, 0]),
            VRMVertex(position: [1, 0, 0], normal: [0, 0, 1], joints: [0, 0, 0, 0], weights: [1, 0, 0, 0]),
            VRMVertex(position: [0, 1, 0], normal: [0, 0, 1], joints: [0, 0, 0, 0], weights: [1, 0, 0, 0])
        ], device: device)
        prim.uploadIndices([UInt16(0), 1, 2], device: device)
        let mesh = VRMMesh(name: "Tri")
        mesh.primitives = [prim]
        root.mesh = 0
        root.skin = 0

        let skin = VRMSkin(name: "Skin")
        skin.joints = [root]
        skin.inverseBindMatrices = [matrix_identity_float4x4]

        let humanoid = VRMHumanoid()
        humanoid.humanBones[.hips] = .init(node: 0)
        var meta = VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/")
        meta.name = "BlueprintTest"

        let blueprint = try VRMModel.make(
            meta: meta,
            humanoid: humanoid,
            nodes: [root],
            meshes: [mesh],
            materials: [VRMMaterial(name: "Mat")],
            skins: [skin],
            device: device
        )

        let asset = VRMAsset(blueprintModel: blueprint, device: device)
        let probe = MTLResidencySetDescriptor()
        probe.initialCapacity = 1
        if (try? device.makeResidencySet(descriptor: probe)) != nil {
            XCTAssertNotNil(asset.residencySet)
        } else {
            XCTAssertNil(asset.residencySet)
        }

        let instA = try asset.makeInstance(enableSpringBone: false)
        let instB = try asset.makeInstance(enableSpringBone: false)

        // Immutable GPU vertex/attribute/index buffers must be identical Metal objects.
        let primA = try XCTUnwrap(instA.runtimeModel.meshes.first?.primitives.first)
        let primB = try XCTUnwrap(instB.runtimeModel.meshes.first?.primitives.first)
        XCTAssertNotNil(primA.vertexBuffer)
        XCTAssertNotNil(primA.attributeBuffer)
        XCTAssertTrue(primA.vertexBuffer === primB.vertexBuffer)
        XCTAssertTrue(primA.attributeBuffer === primB.attributeBuffer)
        // Per-instance nodes and materials must be independent.
        let nodeA = try XCTUnwrap(instA.runtimeModel.nodes.first)
        let nodeB = try XCTUnwrap(instB.runtimeModel.nodes.first)
        XCTAssertFalse(nodeA === nodeB)
        let matA = try XCTUnwrap(instA.runtimeModel.materials.first)
        let matB = try XCTUnwrap(instB.runtimeModel.materials.first)
        XCTAssertFalse(matA === matB)

        let engine = try XCTUnwrap(VRMRenderEngine(device: device))
        let texDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 64, mipmapped: false)
        texDesc.usage = [.renderTarget, .shaderRead]
        texDesc.storageMode = .shared
        let color = try XCTUnwrap(device.makeTexture(descriptor: texDesc))
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 64, height: 64, mipmapped: false)
        depthDesc.usage = .renderTarget
        depthDesc.storageMode = .private
        let depth = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = color
        rpd.depthAttachment.texture = depth
        let cb = try XCTUnwrap(engine.commandQueue.makeCommandBuffer())

        engine.encodeFrame(
            instances: [instA, instB],
            to: color,
            depth: depth,
            viewMatrix: matrix_identity_float4x4,
            projectionMatrix: matrix_identity_float4x4,
            commandBuffer: cb,
            renderPassDescriptor: rpd
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
    }

    func testSkeletonFilterManagerSustainsRotationSmoothingAfterManyFrames() {
        let config = SkeletonSmoothingConfig(rotationFilter: .ema(alpha: 0.25))
        let manager = SkeletonFilterManager(config: config)
        let identity = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)

        // Feed 120 steady frames at identity; old t=filter.update(1.0) decayed to unsmoothed 1.0 here.
        for _ in 0..<120 {
            _ = manager.updateRotation(joint: "head", rotation: identity)
        }

        let step90 = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(0, 1, 0))
        let filtered = manager.updateRotation(joint: "head", rotation: step90)
        let remainingAngle = acos(min(1.0, abs(simd_dot(filtered, step90)))) * 2.0

        XCTAssertGreaterThan(remainingAngle, 0.5, "Rotation filter must still smooth step changes after 120 frames")
        XCTAssertLessThan(remainingAngle, .pi / 2)
    }

    func testARKitBlendShapeTypedLookupAndZeroCopyOSC() throws {
        let shapes = ARKitFaceBlendShapes(
            timestamp: 1.0,
            shapes: [ARKitFaceBlendShapes.jawOpen: 0.75, ARKitFaceBlendShapes.eyeBlinkLeft: 0.5]
        )
        XCTAssertEqual(shapes.weight(for: .jawOpen), 0.75, accuracy: 1e-6)
        XCTAssertEqual(shapes.weight(for: .eyeBlinkLeft), 0.5, accuracy: 1e-6)
        XCTAssertEqual(shapes.weight(for: .tongueOut), 0.0, accuracy: 1e-6)

        let bundle = OSCPacket.bundle(OSCBundle(timeTag: 42, elements: [
            .message(OSCMessage("/VMC/Ext/Blend/Val", .string("A"), .float32(0.8))),
            .message(OSCMessage("/VMC/Ext/Blend/Apply"))
        ]))
        let encoded = bundle.encode()
        let subslice = Data([0xFF, 0xFE]) + encoded + Data([0xFD])
        let sliced = subslice.subdata(in: 2..<(2 + encoded.count))
        let decoded = try OSCPacket.decode(sliced)
        XCTAssertEqual(decoded, bundle)
    }
}
