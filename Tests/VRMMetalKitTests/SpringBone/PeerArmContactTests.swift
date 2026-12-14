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

import Metal
import simd
import XCTest
@testable import VRMMetalKit

@MainActor
final class PeerArmContactTests: XCTestCase {
    private typealias V = SIMD3<Float>

    private struct Rig {
        let model: VRMModel
        let root = VRMNode(index: 0)
        let neck = VRMNode(index: 1, translation: V(0, 0.54, 0))
        let right = VRMNode(index: 2, translation: V(-0.16, 0.48, 0))
        let upper = VRMNode(index: 3, translation: V(0.16, 0.48, 0))
        let lower = VRMNode(index: 4, translation: V(0.2, -0.2, 0))
        let hand = VRMNode(index: 5, translation: V(0.17, -0.17, 0))
        let knuckle = VRMNode(index: 6, translation: V(0.05, -0.05, 0))
        let finger = VRMNode(index: 7, translation: V(0.05, -0.05, 0))

        init() throws {
            let doc = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"{"asset":{"version":"2.0"}}"#.utf8))
            let rig = VRMHumanoid()
            model = VRMModel(specVersion: .v1_0, meta: VRMMeta(licenseUrl: ""), humanoid: rig, gltf: doc)
            let bones: [VRMHumanoidBone] = [.hips, .neck, .rightUpperArm, .leftUpperArm, .leftLowerArm,
                                            .leftHand, .leftMiddleProximal, .leftMiddleDistal]
            model.nodes = [root, neck, right, upper, lower, hand, knuckle, finger]
            for (i, bone) in bones.enumerated() {
                rig.humanBones[bone] = .init(node: i)
            }
            for (child, parent) in [(neck, root), (right, root), (upper, root), (lower, upper),
                                    (hand, lower), (knuckle, hand), (finger, knuckle)] {
                child.parent = parent
                parent.children.append(child)
            }
            root.updateWorldTransform()
        }

        func pose(lift: simd_quatf, swing: simd_quatf) -> PeerArmContact {
            PeerArmContact(upper: upper.index, lower: lower.index, hand: hand.index,
                           shoulder: upper.worldPosition, elbow: lower.worldPosition, lift: lift, swing: swing)
        }
    }

    private func metal() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        return device
    }

    func testHandCapsuleTracksOpeningFingersAfterFirstExchange() throws {
        let rig = try Rig()
        let system = try SpringBoneComputeSystem(device: metal())
        let rest = rig.knuckle.rotation
        for pose in [simd_quatf(angle: 1.45, axis: V(0, 0, -1)), rest] {
            rig.knuckle.rotation = pose
            rig.root.updateWorldTransform()
            let snapshot = system.contactColliderSnapshot(model: rig.model)
            let palm = try XCTUnwrap(snapshot.capsules.first { distance($0.p0, rig.hand.worldPosition) < 1e-5 })
            XCTAssertLessThan(distance(palm.p1, rig.finger.worldPosition), 1e-5)
        }
    }

    func testAuthoredFingerCollidersFollowShoulderAndElbow() throws {
        let rig = try Rig()
        var spring = VRMSpringBone()
        spring.colliders = [
            VRMCollider(node: rig.finger.index, shape: .sphere(offset: .zero, radius: 0.02)),
            VRMCollider(node: rig.knuckle.index, shape: .capsule(
                offset: .zero, radius: 0.01, tail: rig.finger.translation))
        ]
        rig.model.springBone = spring
        let system = try SpringBoneComputeSystem(device: metal())
        let lift = simd_quatf(angle: 0.5, axis: V(0, 0, 1))
        let swing = simd_quatf(angle: 0.9, axis: V(0, 1, 0))
        let snapshot = system.contactColliderSnapshot(model: rig.model, arms: [rig.pose(lift: lift, swing: swing)])
        rig.upper.rotation = lift
        rig.lower.rotation = lift.inverse * swing * lift
        rig.root.updateWorldTransform()
        let ball = try XCTUnwrap(snapshot.spheres.first { $0.radius == 0.02 })
        let segment = try XCTUnwrap(snapshot.capsules.first { $0.radius == 0.01 })
        XCTAssertLessThan(distance(ball.center, rig.finger.worldPosition), 1e-5)
        XCTAssertLessThan(distance(segment.p0, rig.knuckle.worldPosition), 1e-5)
        XCTAssertLessThan(distance(segment.p1, rig.finger.worldPosition), 1e-5)
    }

    func testForwardSwingDoesNotIntroduceDiagonalTorsoContact() throws {
        let rig = try Rig()
        let peer = CapsuleCollider(p0: V(0.185, 0.11, 0.475), p1: V(0.185, 0.38, 0.475), radius: 0.135)
        let system = try SpringBoneComputeSystem(device: metal())
        func gap(_ arms: [PeerArmContact]) throws -> Float {
            let snapshot = system.contactColliderSnapshot(model: rig.model, arms: arms)
            let hand = try XCTUnwrap(snapshot.capsules.first { abs($0.radius - 0.17 * length(rig.hand.translation)) < 1e-5 })
            return CrowdContactClamp.segmentDistance(hand.p0, hand.p1, peer.p0, peer.p1) - hand.radius - peer.radius
        }
        XCTAssertGreaterThan(try gap([]), 0.2)
        let arms = PeerArmContact.solve(model: rig.model, peers: [(peer, 1)])
        XCTAssertGreaterThanOrEqual(try gap(arms), -1e-5)
    }

    func testRigidMarkerFollowsPosedHandAndRestoresAuthoredPose() throws {
        try checkMarker(scale: 1)
    }

    func testScaledParentPreservesContactRotation() throws {
        for scale: Float in [0.5, 2] { try checkMarker(scale: scale) }
    }

    private func checkMarker(scale: Float) throws {
        let device = try metal()
        let rig = try Rig()
        let model = rig.model
        model.device = device
        rig.root.scale = V(repeating: scale)
        rig.root.rotation = simd_quatf(angle: .pi / 2, axis: V(0, 1, 0))
        let marker = VRMNode(index: 8, mesh: 0)
        marker.parent = rig.hand
        rig.hand.children.append(marker)
        model.nodes.append(marker)
        rig.root.updateWorldTransform()
        let mesh = VRMMesh(name: "marker")
        let p = VRMPrimitive()
        let points = [V(0, -0.02, -0.02), V(0, 0.02, -0.02), V(0, 0, 0.02)]
        p.uploadVertices(points.map { point in
            var v = VRMVertex()
            v.position = point
            v.normal = V(-1, 0, 0)
            return v
        }, device: device)
        p.uploadIndices([UInt16(0), 1, 2], device: device)
        p.materialIndex = 0
        p.hasJoints = false
        p.hasWeights = false
        p.hasColors = false
        p.primitiveType = .triangle
        p.hasNormals = true
        p.localMin = V(repeating: -0.02)
        p.localMax = V(repeating: 0.02)
        mesh.primitives = [p]
        model.meshes = [mesh]
        let material = VRMMaterial(name: "marker")
        material.doubleSided = true
        material.mtoon = VRMMToonMaterial()
        model.materials = [material]
        var spring = VRMSpringBone()
        var chain = VRMSpring(name: "pendant")
        let tip = VRMNode(index: 9, translation: V(0, -0.1, 0))
        tip.parent = rig.neck
        rig.neck.children.append(tip)
        model.nodes.append(tip)
        rig.root.updateWorldTransform()
        chain.joints = [VRMSpringJoint(node: rig.neck.index), VRMSpringJoint(node: tip.index)]
        spring.springs = [chain]
        model.springBone = spring
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        XCTAssertNotNil(model.springBoneBuffers)
        let renderer = VRMRenderer(device: device, config: .init(colorPixelFormat: .rgba8Unorm, sampleCount: 1))
        renderer.loadModel(model)
        renderer.enableSpringBone = true
        renderer.setAmbientColor(V(repeating: 1))
        let original = marker.worldPosition
        let lift = simd_quatf(angle: 0.6, axis: V(0, 0, 1))
        let pose = rig.pose(lift: lift, swing: simd_quatf(angle: 0, axis: V(0, 1, 0)))
        let system = try XCTUnwrap(renderer.springBoneComputeSystem)
        renderer.projectionMatrix = float4x4(diagonal: SIMD4(10 / scale, 10 / scale, -0.1, 1))
        func draw(at center: V) throws -> UInt8 {
            renderer.viewMatrix = RenderTestSupport.makeLookAt(eye: center + V(0, 0, 1), center: center, up: V(0, 1, 0))
            let pixels = try RenderTestSupport.renderFrame(renderer: renderer, device: device, size: 64,
                                                           pixelFormat: .rgba8Unorm, clearColor: MTLClearColorMake(0, 0, 0, 0))
            return pixels[(32 * 64 + 32) * 4 + 3]
        }
        XCTAssertGreaterThan(try draw(at: original), 0, "Marker must be visible before contact")
        system.setForeignColliders(.init(), arms: [pose])
        let center = pose.shoulder + lift.act(original - pose.shoulder)
        XCTAssertGreaterThan(try draw(at: center), 0, "Marker missed the posed hand at scale \(scale)")
        XCTAssertFalse(system.peerArmContacts.isEmpty)
        XCTAssertLessThan(distance(marker.worldPosition, original), 1e-5)

        // The second eye reuses the first eye's pose without simulating again.
        let eyes = try (0..<2).map { _ in try EditorRenderTarget(device: device, size: 64) }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let buffer = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.encodeCompositorViews(commandBuffer: buffer, views: eyes.map { eye in
            let pass = eye.passDescriptor
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0)
            return CompositorViewTarget(colorTexture: eye.color, depthTexture: eye.depth,
                                        renderPassDescriptor: pass, viewMatrix: renderer.viewMatrix,
                                        projectionMatrix: renderer.projectionMatrix)
        })
        buffer.commit()
        buffer.waitUntilCompleted()
        XCTAssertNil(buffer.error)
        for eye in eyes {
            XCTAssertGreaterThan(eye.bytes()[(32 * 64 + 32) * 4 + 3], 0)
        }
        XCTAssertLessThan(distance(marker.worldPosition, original), 1e-5)
        system.setForeignColliders(.init())
        XCTAssertEqual(try draw(at: center), 0, "The marker must leave the corrected pose on separation")
    }
}
