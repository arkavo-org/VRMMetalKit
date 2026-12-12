//
// Copyright 2025 Arkavo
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

final class SkinMeshCoverageTests: XCTestCase {

    @MainActor func testRaisedAndLoweredWristPositions() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let path = getTestModelPath("AvatarSample_U_1.0.vrm.glb")
        try requireFixture(path, hint: "AvatarSample_U_1.0.vrm.glb")
        let model = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device,
            options: VRMLoadingOptions(augmentSpringBoneColliders: false))
        let humanoid = try XCTUnwrap(model.humanoid)

        for pose in [StressPose.armsRaised, .armsAtSides] {
            let player = AnimationPlayer()
            player.load(StressPoseFactory.clip(pose, duration: 1))
            player.play()
            player.update(deltaTime: 0.5, model: model)
            model.updateNodeTransforms()

            let hips = model.nodes[try XCTUnwrap(humanoid.getBoneNode(.hips))].worldPosition
            let arms: [(VRMHumanoidBone, VRMHumanoidBone)] = [
                (.leftHand, .leftUpperArm), (.rightHand, .rightUpperArm)
            ]
            for (hand, upperArm) in arms {
                let wrist = model.nodes[try XCTUnwrap(humanoid.getBoneNode(hand))].worldPosition
                let shoulder = model.nodes[try XCTUnwrap(humanoid.getBoneNode(upperArm))].worldPosition
                if pose == .armsRaised {
                    XCTAssertGreaterThan(wrist.y, shoulder.y + 0.2, "\(hand) above shoulder")
                } else {
                    XCTAssertLessThan(wrist.y, shoulder.y - 0.2, "\(hand) below shoulder")
                    XCTAssertLessThan(abs(wrist.y - hips.y), 0.25, "\(hand) at hip height")
                    XCTAssertLessThan(abs(wrist.x - hips.x), 0.30, "\(hand) beside hips")
                }
            }
        }
    }
}

extension SkinMeshCoverageTests {

    /// Finger half-thickness on both skinned fixtures ranges from 2.7 to 6.1 mm.
    /// The 5 mm body tolerance would miss contacts through the thinner fingers.
    private static let handTolerance: Float = 0.001
    private static let bodyTolerance: Float = 0.005

    private static let handBones: Set<VRMHumanoidBone> = {
        var s: Set<VRMHumanoidBone> = [.leftHand, .rightHand]
        for bone in VRMHumanoidBone.allCases where "\(bone)".contains("Thumb")
            || "\(bone)".contains("Index") || "\(bone)".contains("Middle")
            || "\(bone)".contains("Ring") || "\(bone)".contains("Little") {
            s.insert(bone)
        }
        return s
    }()

    private static func tolerance(for region: VRMHumanoidBone?) -> Float {
        guard let region else { return bodyTolerance }
        return handBones.contains(region) ? handTolerance : bodyTolerance
    }

    /// Bust joints are embedded inside the chest by design. Other chains can contact the hands.
    private func querySet(_ model: VRMModel) -> [(node: Int, radius: Float, chain: String)] {
        guard let springBone = model.springBone else { return [] }
        var out: [(Int, Float, String)] = []
        for spring in springBone.springs {
            let name = (spring.name ?? "").lowercased()
            guard !name.contains("bust") else { continue }
            for (i, joint) in spring.joints.enumerated() where i > 0 {
                // The segment ending at this joint uses the preceding joint’s settings.
                out.append((joint.node, spring.joints[i - 1].hitRadius, spring.name ?? "?"))
            }
        }
        return out
    }

    private struct Contacts {
        var worstHand: (depth: Float, region: VRMHumanoidBone?, chain: String)?
        var worstPerChain: [String: Float] = [:]
        var skirtBodyDepth: Float = 0
        var skirtHandDepth: Float = 0
        var sampledChains: Set<String> = []
    }

    @MainActor private func measure(_ fixture: String, pose: StressPose, segments: Bool = false) async throws -> Contacts {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let path = getTestModelPath(fixture)
        try requireFixture(path, hint: fixture)
        let model = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device,
            options: VRMLoadingOptions(enableSpringBoneSegmentCollision: segments, augmentSpringBoneColliders: true))

        var config = RendererConfig()
        config.sampleCount = 1
        config.strict = .off
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.enableSpringBone = true
        renderer.simulationDeltaTime = 1.0 / 30
        renderer.viewMatrix = matrix_identity_float4x4
        renderer.projectionMatrix = matrix_identity_float4x4

        let player = AnimationPlayer()
        player.load(StressPoseFactory.clip(pose, duration: 5))
        player.play()

        let queries = querySet(model)
        XCTAssertFalse(queries.isEmpty, "the fixture must simulate spring chains")

        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Sample three settled frames of the held pose, before playback loops.
        let frameCount = 150, fps: Float = 30
        var contacts = Contacts()

        for frame in 0..<frameCount {
            player.update(deltaTime: 1 / fps, model: model)
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            while cb.status != .completed && cb.status != .error { await Task.yield() }
            if let error = cb.error { throw error }
            XCTAssertEqual(cb.status, .completed)
            guard [75, 110, 145].contains(frame) else { continue }
            let oracle = try XCTUnwrap(SkinMeshOracle.build(
                model: model, expressionController: renderer.expressionController))
            for q in queries where q.node >= 0 && q.node < model.nodes.count {
                contacts.sampledChains.insert(q.chain)
                let node = model.nodes[q.node]
                var samples: [SIMD3<Float>] = [node.worldPosition]
                if let parent = node.parent {
                    let a = parent.worldPosition, b = node.worldPosition
                    for k in 1..<5 { samples.append(a + (b - a) * (Float(k) / 5)) }
                }
                for s in samples {
                    guard let pen = oracle.penetration(of: s, radius: q.radius) else { continue }
                    let atHand = Self.handBones.contains(pen.region ?? .hips)
                    if q.chain == "Skirt" {
                        if atHand {
                            contacts.skirtHandDepth = max(contacts.skirtHandDepth, pen.depth)
                        } else {
                            contacts.skirtBodyDepth = max(contacts.skirtBodyDepth, pen.depth)
                        }
                    }
                    guard pen.depth > Self.tolerance(for: pen.region) else { continue }
                    contacts.worstPerChain[q.chain] = max(contacts.worstPerChain[q.chain] ?? 0, pen.depth)
                    if atHand {
                        if pen.depth > (contacts.worstHand?.depth ?? 0) {
                            contacts.worstHand = (pen.depth, pen.region, q.chain)
                        }
                    }
                }
            }
        }

        return contacts
    }

    @MainActor func testHandsDoNotPenetrateTheDress() async throws {
        let contacts = try await measure("AvatarSample_U_1.0.vrm.glb", pose: .armsAtSides)
        XCTAssertTrue(contacts.sampledChains.contains("Sleeve"))
        XCTAssertNil(contacts.worstHand,
            "Hand contact above 1 mm. Reference hand depth on macOS was 0 mm. " +
            "Above-tolerance depths across all regions in metres \(contacts.worstPerChain). " +
            "Reference depths in mm were Hair 6.98, Sleeve 33.70, CatTail 40.99.")
    }

    @MainActor func testHairAndSkirtContacts() async throws {
        for pose in [StressPose.armsCrossed, .armsAtSides] {
            let contacts = try await measure("AvatarSample_M_1.0.vrm", pose: pose)
            XCTAssertTrue(contacts.sampledChains.isSuperset(of: ["Hair", "Skirt"]))
            XCTAssertLessThanOrEqual(contacts.skirtHandDepth, Self.handTolerance,
                "Skirt at hands in \(pose), metres. Reference depth on macOS was 0 mm.")
            XCTAssertLessThanOrEqual(contacts.skirtBodyDepth, Self.bodyTolerance,
                "Skirt at body in \(pose), metres. Reference depth on macOS was 0 mm.")
            let hairDepth = contacts.worstPerChain["Hair", default: 0]
            XCTAssertLessThan(hairDepth, 0.015,
                "Hair contact in \(pose), metres. Crossed-arm reference on macOS was 11.43 mm.")
        }
    }

    @MainActor func testSegmentContactsKeepHairAndSkirtWithinTolerance() async throws {
        for pose in [StressPose.armsCrossed, .armsAtSides] {
            let contacts = try await measure("AvatarSample_M_1.0.vrm", pose: pose, segments: true)
            XCTAssertTrue(contacts.sampledChains.isSuperset(of: ["Hair", "Skirt"]))
            XCTAssertNil(contacts.worstPerChain["Skirt"], "Skirt contact in \(pose)")
            XCTAssertNil(contacts.worstPerChain["Hair"], "Hair contact in \(pose)")
        }
    }
}
