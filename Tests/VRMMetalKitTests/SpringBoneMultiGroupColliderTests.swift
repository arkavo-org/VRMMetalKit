// Copyright 2025 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// The reference solver flattens group membership separately for each spring.
/// Every occurrence projects the tail back onto the bone-length sphere.
@MainActor
final class SpringBoneMultiGroupColliderTests: XCTestCase {
    private typealias Trace = VRMSpringBoneReferenceSegmentTrace
    private let modes: [VRMSpringBoneIntegrationMode] = [.vrm1Reference, .vrm1Fixed60]

    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
        self.commandQueue = queue
    }

    /// Each spring hangs from the same anchor with the second link's tail
    /// inside both overlapping spheres. Only the group order varies by spring.
    private func simulate(
        mode: VRMSpringBoneIntegrationMode,
        offsets: [Float],
        groups: [[Int]],
        orders: [[Int]],
        frames: Int,
        swing: Bool = false
    ) throws -> [[Trace]] {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        func addNode(y: Float, parent: VRMNode? = nil) throws -> VRMNode {
            let json = """
            {"name":"joint_\(model.nodes.count)", "translation":[0, \(y), 0]}
            """
            let gltfNode = try JSONDecoder().decode(GLTFNode.self, from: Data(json.utf8))
            let node = VRMNode(index: model.nodes.count, gltfNode: gltfNode)
            node.parent = parent
            parent?.children.append(node)
            model.nodes.append(node)
            return node
        }

        let anchor = try addNode(y: 1)
        var sb = VRMSpringBone()
        sb.colliders = offsets.map {
            VRMCollider(node: anchor.index, shape: .sphere(offset: [$0, -0.2, 0], radius: 0.06))
        }
        sb.colliderGroups = groups.map { VRMColliderGroup(colliders: $0) }
        for (index, order) in orders.enumerated() {
            var spring = VRMSpring(name: "Chain\(index)")
            spring.colliderGroups = order
            var parent = anchor
            for j in 0..<4 {
                let node = try addNode(y: j == 0 ? 0 : -0.1, parent: parent)
                var joint = VRMSpringJoint(node: node.index)
                joint.hitRadius = 0.02
                joint.stiffness = 0.5
                joint.gravityPower = 0.5
                joint.gravityDir = [0, -1, 0]
                joint.dragForce = 0.4
                spring.joints.append(joint)
                parent = node
            }
            sb.springs.append(spring)
        }
        anchor.updateWorldTransform()
        model.springBone = sb
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)

        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = mode
        system.collisionPolicy = .standard
        system.captureReferenceTrace = true
        try system.populateSpringBoneData(model: model)

        var traces: [[Trace]] = []
        for frame in 0..<frames {
            if swing {
                anchor.translation.x = 0.12 * sin(Float(frame) / 60 * 8)
                anchor.updateWorldTransform()
            }
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
            let trace = system.readReferenceStepTraceNow()
            XCTAssertEqual(trace.count, orders.count * 3)
            traces.append(trace)
        }
        return traces
    }

    func testUnassignedCollidersMatchColliderFreePlayback() throws {
        for mode in modes {
            let empty = try simulate(mode: mode, offsets: [], groups: [], orders: [[]], frames: 60)
            let unassigned = try simulate(mode: mode, offsets: [0.05], groups: [[0]], orders: [[]], frames: 60)
            XCTAssertEqual(unassigned, empty)
            XCTAssertTrue(unassigned.joined().allSatisfy { $0.tailsAfterEachCollider.isEmpty })

            let assigned = try simulate(mode: mode, offsets: [0.05], groups: [[0]], orders: [[0]], frames: 60)
            let movement = zip(assigned.joined(), empty.joined()).map { simd_distance($0.finalTail, $1.finalTail) }
            XCTAssertGreaterThan(movement.max() ?? 0, 1e-4)
        }
    }

    func testSharedColliderRunsOncePerMembershipIncludingRepeatedGroups() throws {
        for mode in modes {
            for swing in [false, true] {
                let frames = swing ? 90 : 60
                let shared = try simulate(
                    mode: mode, offsets: [0.05], groups: [[0], [0]], orders: [[0, 1]],
                    frames: frames, swing: swing)
                let explicit = try simulate(
                    mode: mode, offsets: [0.05, 0.05], groups: [[0, 1]], orders: [[0]],
                    frames: frames, swing: swing)
                let repeated = try simulate(
                    mode: mode, offsets: [0.05], groups: [[0]], orders: [[0, 0]],
                    frames: frames, swing: swing)
                XCTAssertEqual(shared, explicit)
                XCTAssertEqual(shared, repeated)
                XCTAssertTrue(shared.joined().allSatisfy { $0.tailsAfterEachCollider.count == 2 })
                let contact = try XCTUnwrap(shared.first?.first { $0.segmentIndex == 1 })
                let first = try XCTUnwrap(contact.tailsAfterEachCollider.first)
                XCTAssertGreaterThan(simd_distance(first, contact.finalTail), 1e-6,
                    "Projecting to bone length after the first hit should re-enter the sphere")
            }
        }
    }

    func testGroupMajorOrderingIsWhatMakesRepetitionObservable() throws {
        for mode in modes {
            // Groups 0 and 2 share X. Reordering just the spring's three
            // references changes X,Y,X into X,X,Y on the same collider buffer.
            let frames = try simulate(
                mode: mode, offsets: [0.05, -0.05], groups: [[0], [1], [0]],
                orders: [[0, 1, 2], [0, 2, 1]], frames: 90)
            let first = try XCTUnwrap(frames.first)
            let xyx = try XCTUnwrap(first.first { $0.chainIndex == 0 && $0.segmentIndex == 1 })
            let xxy = try XCTUnwrap(first.first { $0.chainIndex == 1 && $0.segmentIndex == 1 })
            XCTAssertEqual(xyx.tailBeforeColliders, xxy.tailBeforeColliders)
            XCTAssertEqual(xyx.tailsAfterEachCollider.map { $0.x.sign }, [.minus, .plus, .minus])
            XCTAssertEqual(xxy.tailsAfterEachCollider.map { $0.x.sign }, [.minus, .minus, .plus])
            XCTAssertGreaterThan(simd_distance(xyx.finalTail, xxy.finalTail), 1e-5)

            let flattened = try simulate(
                mode: mode, offsets: [0.05, -0.05], groups: [[0, 1, 0], [0, 0, 1]],
                orders: [[0], [1]], frames: 90)
            XCTAssertEqual(frames, flattened, "Group order must preserve every authored hit and repetition")
        }
    }
}
