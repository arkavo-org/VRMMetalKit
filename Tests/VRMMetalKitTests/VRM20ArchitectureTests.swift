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

    func testVRMSkeletonTopologicalOrderAndLinearFKMatchesVRMNode() {
        let hips = VRMNode(index: 0, name: "Hips", translation: [0, 1.0, 0])
        let spine = VRMNode(index: 1, name: "Spine", translation: [0, 0.3, 0])
        let head = VRMNode(index: 2, name: "Head", translation: [0, 0.4, 0])
        hips.children = [spine]
        spine.parent = hips
        spine.children = [head]
        head.parent = spine
        hips.updateWorldTransform()

        let humanoid = VRMHumanoid()
        humanoid.humanBones = [
            .hips: .init(node: 0),
            .spine: .init(node: 1),
            .head: .init(node: 2)
        ]

        // Intentionally pass nodes in reverse order to verify topological sorting.
        var skeleton = VRMSkeleton(nodes: [head, spine, hips], humanoid: humanoid)
        XCTAssertEqual(skeleton.count, 3)
        for i in 0..<skeleton.count {
            XCTAssertLessThan(skeleton.parentIndex[i], Int32(i))
        }

        let rotSpine = simd_quatf(angle: 0.35, axis: simd_normalize(SIMD3<Float>(1, 0.5, 0)))
        let rotHead = simd_quatf(angle: -0.25, axis: SIMD3<Float>(0, 1, 0))
        spine.rotation = rotSpine
        head.rotation = rotHead
        hips.updateWorldTransform()

        skeleton.setRotation(rotSpine, for: .spine)
        skeleton.setRotation(rotHead, for: .head)
        skeleton.propagateWorldTransforms()

        let headSlot = skeleton.slot(for: .head)!
        for col in 0..<4 {
            for row in 0..<4 {
                XCTAssertEqual(
                    skeleton.worldMatrices[headSlot][col][row],
                    head.worldMatrix[col][row],
                    accuracy: 1e-5
                )
            }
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
        XCTAssertNotNil(asset.residencySet)

        let instA = try asset.makeInstance(enableSpringBone: false)
        let instB = try asset.makeInstance(enableSpringBone: false)

        // Immutable GPU vertex/attribute/index buffers must be identical Metal objects.
        XCTAssertTrue(
            instA.runtimeModel.meshes[0].primitives[0].vertexBuffer ===
            instB.runtimeModel.meshes[0].primitives[0].vertexBuffer
        )
        XCTAssertTrue(
            instA.runtimeModel.meshes[0].primitives[0].attributeBuffer ===
            instB.runtimeModel.meshes[0].primitives[0].attributeBuffer
        )
        // Per-instance nodes and materials must be independent.
        XCTAssertFalse(instA.runtimeModel.nodes[0] === instB.runtimeModel.nodes[0])
        XCTAssertFalse(instA.runtimeModel.materials[0] === instB.runtimeModel.materials[0])

        let engine = VRMRenderEngine(device: device)
        let texDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 64, mipmapped: false)
        texDesc.usage = [.renderTarget, .shaderRead]
        let color = try XCTUnwrap(device.makeTexture(descriptor: texDesc))
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 64, height: 64, mipmapped: false)
        depthDesc.usage = .renderTarget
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
