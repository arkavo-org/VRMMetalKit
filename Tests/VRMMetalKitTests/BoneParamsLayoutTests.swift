// Copyright 2025 Arkavo
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Check the Metal ABI in SpringBoneTypes.h and the actual uploaded values.
final class BoneParamsLayoutTests: XCTestCase {
    func testJointDescriptorLayout() {
        typealias Joint = MemoryLayout<ReferenceJointDescGPU>
        XCTAssertEqual(Joint.size, 288)
        XCTAssertEqual(Joint.stride, 288)
        XCTAssertEqual(Joint.alignment, 16)
        XCTAssertEqual(Joint.offset(of: \.initialLocalRotation), 0)
        XCTAssertEqual(Joint.offset(of: \.initialLocalChildPos), 16)
        XCTAssertEqual(Joint.offset(of: \.boneAxis), 32)
        XCTAssertEqual(Joint.offset(of: \.initialTranslation), 48)
        XCTAssertEqual(Joint.offset(of: \.initialScale), 64)
        XCTAssertEqual(Joint.offset(of: \.stiffness), 80)
        XCTAssertEqual(Joint.offset(of: \.dragForce), 84)
        XCTAssertEqual(Joint.offset(of: \.hitRadius), 88)
        XCTAssertEqual(Joint.offset(of: \.gravityPower), 92)
        XCTAssertEqual(Joint.offset(of: \.gravityDir), 96)
        XCTAssertEqual(Joint.offset(of: \.angleLimit), 112)
        XCTAssertEqual(Joint.offset(of: \.traceHeaderIndex), 116)
        XCTAssertEqual(Joint.offset(of: \.traceTailOffset), 120)
        XCTAssertEqual(Joint.offset(of: \.maxDisplacement), 124)
        XCTAssertEqual(Joint.offset(of: \.initialLocalMatrix), 128)
        XCTAssertEqual(Joint.offset(of: \.childRelativePrefix), 192)
        XCTAssertEqual(Joint.offset(of: \.limitRotation), 256)
        XCTAssertEqual(Joint.offset(of: \.limitAngles), 272)
        XCTAssertEqual(Joint.offset(of: \.limitType), 280)
        XCTAssertEqual(Joint.offset(of: \.tipTravelFraction), 284)
    }

    func testColliderDescriptorLayout() {
        typealias Collider = MemoryLayout<ReferenceColliderGPU>
        XCTAssertEqual(Collider.stride, 48)
        XCTAssertEqual(Collider.alignment, 16)
        XCTAssertEqual(Collider.offset(of: \.p0), 0)
        XCTAssertEqual(Collider.offset(of: \.p1), 16)
        XCTAssertEqual(Collider.offset(of: \.radius), 32)
        XCTAssertEqual(Collider.offset(of: \.shapeType), 36)
    }

    func testUploadedJointSettingsAndGravityNormalization() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        var joints = (0..<4).map { VRMSpringJoint(node: $0) }
        joints[1].gravityPower = 0.3
        joints[1].gravityDir = [0, -2, 0]
        joints[2].gravityPower = 1.5
        joints[2].gravityDir = [1, -1, 0]
        joints[2].stiffness = 0.35
        joints[2].dragForce = 0.45
        joints[2].hitRadius = 0.02
        joints[2].angleLimit = 0.4
        joints[3].gravityDir = .zero
        let (_, system) = try SpringBoneTestFixtures.makePopulatedSystem(device: device, joints: joints)
        let buffer = try XCTUnwrap(system.referenceState.jointDescsBuffer)
        let uploaded = buffer.contents().bindMemory(to: ReferenceJointDescGPU.self, capacity: joints.count)
        XCTAssertEqual(uploaded[0].gravityPower, 0)
        XCTAssertEqual(uploaded[0].stiffness, 1)
        XCTAssertEqual(uploaded[0].dragForce, 0.4)
        XCTAssertEqual(uploaded[0].gravityDir, [0, -1, 0])
        XCTAssertEqual(uploaded[1].gravityPower, 0.3, accuracy: 0.001)
        XCTAssertEqual(simd_distance(uploaded[1].gravityDir, [0, -1, 0]), 0, accuracy: 1e-6)
        XCTAssertEqual(uploaded[2].gravityPower, 1.5, accuracy: 0.001)
        XCTAssertEqual(uploaded[2].stiffness, 0.35)
        XCTAssertEqual(uploaded[2].dragForce, 0.45)
        XCTAssertEqual(uploaded[2].hitRadius, 0.02)
        XCTAssertEqual(uploaded[2].angleLimit, 0.4)
        XCTAssertEqual(uploaded[2].gravityDir.x, 1 / sqrt(2), accuracy: 1e-6)
        XCTAssertEqual(uploaded[2].gravityDir.y, -1 / sqrt(2), accuracy: 1e-6)
        XCTAssertEqual(uploaded[2].gravityDir.z, 0, accuracy: 1e-6)
        XCTAssertEqual(uploaded[3].gravityDir, [0, -1, 0])
    }

    func testUploadedColliderGroupSelectionAndOrder() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let colliders = (0..<3).map {
            VRMCollider(node: 0, shape: .sphere(offset: [Float($0), 0, 0], radius: 0.05))
        }
        for groups in [[], [2, 0], [0, 1, 2]] {
            let (_, system) = try SpringBoneTestFixtures.makePopulatedSystem(
                device: device, colliders: colliders, colliderGroups: groups)
            let meta = try XCTUnwrap(system.referenceState.chainMeta.first)
            let buffer = try XCTUnwrap(system.referenceState.chainColliderIndicesBuffer)
            XCTAssertEqual(meta.colliderCount, groups.count)
            let indices = buffer.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual((0..<meta.colliderCount).map { Int(indices[meta.colliderStart + $0]) }, groups)
        }
    }

    // MARK: - Collider Struct Layout Tests

    func testSphereColliderLayout() {
        // SphereCollider: center (float3, 16 bytes with padding) + radius (4) + groupMask (4) + padding (8)
        // Total: 32 bytes (16-byte aligned)
        let expectedStride = 32
        let actualStride = MemoryLayout<SphereCollider>.stride

        XCTAssertEqual(actualStride, expectedStride,
                      "SphereCollider stride mismatch! Expected \(expectedStride), got \(actualStride)")
    }

    func testSphereColliderGroupIndex() {
        let collider = SphereCollider(center: SIMD3<Float>(0, 1, 0), radius: 0.1, groupMask: 1 << 5)
        XCTAssertEqual(collider.groupMask, 1 << 5)
        XCTAssertEqual(collider.center, SIMD3<Float>(0, 1, 0))
        XCTAssertEqual(collider.radius, 0.1, accuracy: 0.001)
    }

    func testCapsuleColliderLayout() {
        // CapsuleCollider: p0 (float3, 16) + p1 (float3, 16) + radius (4) + groupMask (4) + padding (8)
        // Total: 48 bytes (16-byte aligned)
        let expectedStride = 48
        let actualStride = MemoryLayout<CapsuleCollider>.stride

        XCTAssertEqual(actualStride, expectedStride,
                      "CapsuleCollider stride mismatch! Expected \(expectedStride), got \(actualStride)")
    }

    func testCapsuleColliderGroupIndex() {
        let collider = CapsuleCollider(
            p0: SIMD3<Float>(0, 0, 0),
            p1: SIMD3<Float>(0, 1, 0),
            radius: 0.05,
            groupMask: 1 << 3
        )
        XCTAssertEqual(collider.groupMask, 1 << 3)
        XCTAssertEqual(collider.p0, SIMD3<Float>(0, 0, 0))
        XCTAssertEqual(collider.p1, SIMD3<Float>(0, 1, 0))
    }

    func testPlaneColliderLayout() {
        // PlaneCollider: point (float3, 16) + normal (float3, 16) + groupMask (4) + padding (12)
        // Total: 48 bytes (16-byte aligned)
        let expectedStride = 48
        let actualStride = MemoryLayout<PlaneCollider>.stride

        XCTAssertEqual(actualStride, expectedStride,
                      "PlaneCollider stride mismatch! Expected \(expectedStride), got \(actualStride)")
    }

    func testPlaneColliderGroupIndex() {
        let collider = PlaneCollider(
            point: SIMD3<Float>(0, 0, 0),
            normal: SIMD3<Float>(0, 1, 0),
            groupMask: 1 << 2
        )
        XCTAssertEqual(collider.groupMask, 1 << 2)
        XCTAssertEqual(collider.point, SIMD3<Float>(0, 0, 0))
        XCTAssertEqual(collider.normal, SIMD3<Float>(0, 1, 0))
    }

    // MARK: - Collision Group Mask Tests

    func testCollisionGroupMaskBitOperations() {
        // Host collision group masks use one bit per group.
        let boneMask: UInt32 = 0b0101  // Groups 0 and 2
        let colliderMask0: UInt32 = 1 << 0  // Collider in group 0
        let colliderMask1: UInt32 = 1 << 1  // Collider in group 1
        let colliderMask2: UInt32 = 1 << 2  // Collider in group 2

        // Test mask check: boneMask & colliderGroupMask (colliders carry a full mask)
        XCTAssertTrue(boneMask & colliderMask0 != 0, "Should collide with group 0")
        XCTAssertFalse(boneMask & colliderMask1 != 0, "Should NOT collide with group 1")
        XCTAssertTrue(boneMask & colliderMask2 != 0, "Should collide with group 2")
    }

    func testAllGroupsMaskCollision() {
        // 0xFFFFFFFF should collide with all groups (backward compatibility)
        let allGroupsMask: UInt32 = 0xFFFFFFFF

        for group in 0..<32 {
            XCTAssertTrue(allGroupsMask & (1 << UInt32(group)) != 0,
                         "All groups mask should collide with group \(group)")
        }
    }

    func testNoGroupsMaskCollision() {
        // Empty mask (0) should collide with nothing
        let noGroupsMask: UInt32 = 0

        for group in 0..<32 {
            XCTAssertFalse(noGroupsMask & (1 << UInt32(group)) != 0,
                          "Empty mask should not collide with group \(group)")
        }
    }

    // MARK: - ARKit Floor Plane Helper Tests

    func testPlaneColliderFloorYInitializer() {
        // Test simple floor plane at a given Y height
        let floor = PlaneCollider(floorY: 0.5, groupMask: 1)

        XCTAssertEqual(floor.point.y, 0.5, accuracy: 0.001, "Floor Y should be 0.5")
        XCTAssertEqual(floor.point.x, 0.0, accuracy: 0.001, "Floor X should be 0")
        XCTAssertEqual(floor.point.z, 0.0, accuracy: 0.001, "Floor Z should be 0")
        XCTAssertEqual(floor.normal, SIMD3<Float>(0, 1, 0), "Normal should point up")
        XCTAssertEqual(floor.groupMask, 1, "Default group should be group 0 (bit 0)")
    }

    func testPlaneColliderFloorYWithGroup() {
        // Test floor plane with custom collision group
        let floor = PlaneCollider(floorY: -1.0, groupMask: 1 << 5)

        XCTAssertEqual(floor.point.y, -1.0, accuracy: 0.001)
        XCTAssertEqual(floor.normal, SIMD3<Float>(0, 1, 0))
        XCTAssertEqual(floor.groupMask, 1 << 5)
    }

    func testPlaneColliderARKitTransformHorizontal() {
        // Simulate ARKit horizontal plane transform
        // ARKit horizontal planes have Y-axis as the normal (pointing up)
        var transform = simd_float4x4(1)  // Identity
        transform.columns.3 = SIMD4<Float>(1.0, 0.25, 2.0, 1.0)  // Position at (1, 0.25, 2)

        let floor = PlaneCollider(arkitTransform: transform, groupMask: 1)

        XCTAssertEqual(floor.point.x, 1.0, accuracy: 0.001, "X position from transform")
        XCTAssertEqual(floor.point.y, 0.25, accuracy: 0.001, "Y position from transform")
        XCTAssertEqual(floor.point.z, 2.0, accuracy: 0.001, "Z position from transform")

        // Identity matrix has Y-axis = (0, 1, 0)
        XCTAssertEqual(floor.normal.x, 0.0, accuracy: 0.001, "Normal X")
        XCTAssertEqual(floor.normal.y, 1.0, accuracy: 0.001, "Normal Y (up)")
        XCTAssertEqual(floor.normal.z, 0.0, accuracy: 0.001, "Normal Z")
    }

    func testPlaneColliderARKitTransformTilted() {
        // Simulate a slightly tilted plane (rotated 30 degrees around Z)
        let angle: Float = .pi / 6  // 30 degrees
        var transform = simd_float4x4(1)

        // Rotate Y-axis (the normal) around Z-axis
        transform.columns.1 = SIMD4<Float>(-sin(angle), cos(angle), 0, 0)
        transform.columns.3 = SIMD4<Float>(0, 1.0, 0, 1.0)

        let plane = PlaneCollider(arkitTransform: transform, groupMask: 1)

        XCTAssertEqual(plane.point.y, 1.0, accuracy: 0.001)

        // Normal should be tilted
        XCTAssertEqual(plane.normal.x, -0.5, accuracy: 0.01, "Normal X tilted")
        XCTAssertEqual(plane.normal.y, 0.866, accuracy: 0.01, "Normal Y (cos 30)")
        XCTAssertEqual(plane.normal.z, 0.0, accuracy: 0.01, "Normal Z")

        // Verify normal is normalized
        let length = simd_length(plane.normal)
        XCTAssertEqual(length, 1.0, accuracy: 0.001, "Normal should be normalized")
    }

    func testPlaneColliderARKitTransformWithGroupIndex() {
        var transform = simd_float4x4(1)
        transform.columns.3 = SIMD4<Float>(0, 0.5, 0, 1.0)

        let floor = PlaneCollider(arkitTransform: transform, groupMask: 1 << 3)

        XCTAssertEqual(floor.groupMask, 1 << 3, "Should use provided group mask")
    }
}
