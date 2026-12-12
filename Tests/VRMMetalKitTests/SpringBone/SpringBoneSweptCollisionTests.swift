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

/// Continuous-collision (CCD / swept) guard for the SpringBone sphere kernel (#313).
///
/// The discrete collision kernel tests only the substep END position
/// (`bonePosCurr`) against the static collider. A joint whose per-substep
/// motion `prev → curr` passes clean through a collider lands OUTSIDE on the
/// far side, so the endpoint test finds no penetration and the joint tunnels
/// straight through. These tests dispatch the real `springBoneCollideSpheres`
/// kernel against a hand-built tunneling segment — they are RED for discrete
/// collision and GREEN once the kernel sweeps the `prev → curr` segment.
final class SpringBoneSweptCollisionTests: XCTestCase {

    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!
    private var collideSpheresPipeline: MTLComputePipelineState!
    private var collideCapsulesPipeline: MTLComputePipelineState!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not create Metal command queue")
        }
        self.device = device
        self.commandQueue = queue

        let library = try VRMShaderLibraryLoader.loadBundledLibrary(device: device)
        guard let sphereFn = library.makeFunction(name: "springBoneCollideSpheres"),
              let capsuleFn = library.makeFunction(name: "springBoneCollideCapsules") else {
            throw XCTSkip("springBone collision kernels not found in shader library")
        }
        self.collideSpheresPipeline = try device.makeComputePipelineState(function: sphereFn)
        self.collideCapsulesPipeline = try device.makeComputePipelineState(function: capsuleFn)
    }

    private struct SphereCollisionResult {
        var curr: [SIMD3<Float>]
        var prev: [SIMD3<Float>]
    }

    /// Dispatch the sphere-collision kernel once over `prev`/`curr` and return the
    /// resolved current and previous positions. Bone 0 is a kinematic root
    /// (skipped by the kernel); the bone under test is index 1 with parent 0.
    private func runSphereCollision(
        prev: [SIMD3<Float>],
        curr: [SIMD3<Float>],
        boneRadius: Float,
        sphere: SphereCollider,
        sweptGroupMask: UInt32? = nil,
        segments: Bool = false
    ) throws -> SphereCollisionResult {
        let numBones = prev.count
        precondition(curr.count == numBones)

        let prevBuf = device.makeBuffer(bytes: prev,
                                        length: MemoryLayout<SIMD3<Float>>.stride * numBones,
                                        options: .storageModeShared)!
        let currBuf = device.makeBuffer(bytes: curr,
                                        length: MemoryLayout<SIMD3<Float>>.stride * numBones,
                                        options: .storageModeShared)!

        var boneParams: [BoneParams] = []
        for i in 0..<numBones {
            boneParams.append(BoneParams(
                stiffness: 0.5,
                drag: 0.4,
                radius: boneRadius,
                parentIndex: i == 0 ? UInt32.max : UInt32(i - 1),
                gravityPower: 0.0,
                colliderGroupMask: 0xFFFFFFFF))
        }
        let boneParamsBuf = device.makeBuffer(bytes: boneParams,
                                              length: MemoryLayout<BoneParams>.stride * numBones,
                                              options: .storageModeShared)!

        var globalParams = SpringBoneGlobalParams(
            gravity: SIMD3<Float>(0, -9.8, 0),
            dtSub: Float(1.0 / 120.0),
            windAmplitude: 0, windFrequency: 0, windPhase: 0,
            windDirection: SIMD3<Float>(1, 0, 0),
            substeps: 1,
            numBones: UInt32(numBones),
            numSpheres: 1,
            numCapsules: 0,
            numPlanes: 0)
        let globalParamsBuf = device.makeBuffer(bytes: &globalParams,
                                                length: MemoryLayout<SpringBoneGlobalParams>.stride,
                                                options: .storageModeShared)!

        var spheres = [sphere]
        let sphereBuf = device.makeBuffer(bytes: &spheres,
                                          length: MemoryLayout<SphereCollider>.stride,
                                          options: .storageModeShared)!

        // Swept (continuous) collision is scoped to the synthetic collider group
        // (#313). Default the test's swept group mask to the sphere's own mask so
        // the swept path engages; callers override to exercise the scoping guard.
        var sweptGroup = sweptGroupMask ?? sphere.groupMask
        var chainIndex = [UInt32](repeating: 0, count: numBones)
        var chainSleep = [UInt32](repeating: 0, count: 1)
        let flags: UInt32 = segments ? SpringBoneCollisionAux.segmentContact : 0
        var collisionAux = [SpringBoneCollisionAux](repeating: SpringBoneCollisionAux(flags: flags), count: numBones)
        let snapshot = try XCTUnwrap(device.makeBuffer(bytes: curr, length: currBuf.length, options: .storageModeShared))
        let chainIndexBuf = device.makeBuffer(bytes: &chainIndex,
                                              length: MemoryLayout<UInt32>.stride * numBones,
                                              options: .storageModeShared)!
        let chainSleepBuf = device.makeBuffer(bytes: &chainSleep,
                                              length: MemoryLayout<UInt32>.stride,
                                              options: .storageModeShared)!
        let collisionAuxBuf = device.makeBuffer(bytes: &collisionAux,
                                                length: MemoryLayout<SpringBoneCollisionAux>.stride * numBones,
                                                options: .storageModeShared)!

        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw XCTSkip("Could not create command buffer/encoder")
        }
        enc.setComputePipelineState(collideSpheresPipeline)
        enc.setBuffer(prevBuf, offset: 0, index: 0)
        enc.setBuffer(currBuf, offset: 0, index: 1)
        enc.setBuffer(boneParamsBuf, offset: 0, index: 2)
        enc.setBuffer(globalParamsBuf, offset: 0, index: 3)
        enc.setBuffer(sphereBuf, offset: 0, index: 5)
        enc.setBytes(&sweptGroup, length: MemoryLayout<UInt32>.size, index: 15)
        enc.setBuffer(chainIndexBuf, offset: 0, index: 16)
        enc.setBuffer(chainSleepBuf, offset: 0, index: 17)
        enc.setBuffer(snapshot, offset: 0, index: 19)
        enc.setBuffer(collisionAuxBuf, offset: 0, index: 20)
        SpringBoneComputeSystem.dispatchCompute(
            enc,
            threadsPerGrid: MTLSize(width: numBones, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            supportsNonUniformThreadgroups: SpringBoneComputeSystem.deviceSupportsNonUniformThreadgroups(device)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let currPtr = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        let prevPtr = prevBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        return SphereCollisionResult(
            curr: Array(UnsafeBufferPointer(start: currPtr, count: numBones)),
            prev: Array(UnsafeBufferPointer(start: prevPtr, count: numBones)))
    }

    /// Dispatch the capsule-collision kernel once over `prev`/`curr` and return
    /// the resolved current positions. Mirrors `runSphereCollision`.
    private func runCapsuleCollision(
        prev: [SIMD3<Float>],
        curr: [SIMD3<Float>],
        boneRadius: Float,
        capsule: CapsuleCollider,
        sweptGroupMask: UInt32? = nil,
        segments: Bool = false
    ) throws -> [SIMD3<Float>] {
        let numBones = prev.count
        precondition(curr.count == numBones)

        let prevBuf = device.makeBuffer(bytes: prev,
                                        length: MemoryLayout<SIMD3<Float>>.stride * numBones,
                                        options: .storageModeShared)!
        let currBuf = device.makeBuffer(bytes: curr,
                                        length: MemoryLayout<SIMD3<Float>>.stride * numBones,
                                        options: .storageModeShared)!

        var boneParams: [BoneParams] = []
        for i in 0..<numBones {
            boneParams.append(BoneParams(
                stiffness: 0.5, drag: 0.4, radius: boneRadius,
                parentIndex: i == 0 ? UInt32.max : UInt32(i - 1),
                gravityPower: 0.0, colliderGroupMask: 0xFFFFFFFF))
        }
        let boneParamsBuf = device.makeBuffer(bytes: boneParams,
                                              length: MemoryLayout<BoneParams>.stride * numBones,
                                              options: .storageModeShared)!

        var globalParams = SpringBoneGlobalParams(
            gravity: SIMD3<Float>(0, -9.8, 0), dtSub: Float(1.0 / 120.0),
            windAmplitude: 0, windFrequency: 0, windPhase: 0,
            windDirection: SIMD3<Float>(1, 0, 0), substeps: 1,
            numBones: UInt32(numBones), numSpheres: 0, numCapsules: 1, numPlanes: 0)
        let globalParamsBuf = device.makeBuffer(bytes: &globalParams,
                                                length: MemoryLayout<SpringBoneGlobalParams>.stride,
                                                options: .storageModeShared)!

        var capsules = [capsule]
        let capsuleBuf = device.makeBuffer(bytes: &capsules,
                                           length: MemoryLayout<CapsuleCollider>.stride,
                                           options: .storageModeShared)!

        var sweptGroup = sweptGroupMask ?? capsule.groupMask
        var chainIndex = [UInt32](repeating: 0, count: numBones)
        var chainSleep = [UInt32](repeating: 0, count: 1)
        let flags: UInt32 = segments ? SpringBoneCollisionAux.segmentContact : 0
        var collisionAux = [SpringBoneCollisionAux](repeating: SpringBoneCollisionAux(flags: flags), count: numBones)
        let snapshot = try XCTUnwrap(device.makeBuffer(bytes: curr, length: currBuf.length, options: .storageModeShared))
        let chainIndexBuf = device.makeBuffer(bytes: &chainIndex,
                                              length: MemoryLayout<UInt32>.stride * numBones,
                                              options: .storageModeShared)!
        let chainSleepBuf = device.makeBuffer(bytes: &chainSleep,
                                              length: MemoryLayout<UInt32>.stride,
                                              options: .storageModeShared)!
        let collisionAuxBuf = device.makeBuffer(bytes: &collisionAux,
                                                length: MemoryLayout<SpringBoneCollisionAux>.stride * numBones,
                                                options: .storageModeShared)!

        guard let cb = commandQueue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder() else {
            throw XCTSkip("Could not create command buffer/encoder")
        }
        enc.setComputePipelineState(collideCapsulesPipeline)
        enc.setBuffer(prevBuf, offset: 0, index: 0)
        enc.setBuffer(currBuf, offset: 0, index: 1)
        enc.setBuffer(boneParamsBuf, offset: 0, index: 2)
        enc.setBuffer(globalParamsBuf, offset: 0, index: 3)
        enc.setBuffer(capsuleBuf, offset: 0, index: 6)
        enc.setBytes(&sweptGroup, length: MemoryLayout<UInt32>.size, index: 15)
        enc.setBuffer(chainIndexBuf, offset: 0, index: 16)
        enc.setBuffer(chainSleepBuf, offset: 0, index: 17)
        enc.setBuffer(snapshot, offset: 0, index: 19)
        enc.setBuffer(collisionAuxBuf, offset: 0, index: 20)
        SpringBoneComputeSystem.dispatchCompute(
            enc,
            threadsPerGrid: MTLSize(width: numBones, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1),
            supportsNonUniformThreadgroups: SpringBoneComputeSystem.deviceSupportsNonUniformThreadgroups(device)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let ptr = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        return Array(UnsafeBufferPointer(start: ptr, count: numBones))
    }

    // MARK: - Discrete spring segment contacts

    func testSpanCatchesSphereBetweenStationaryJointsWithoutAddingVelocity() throws {
        let points: [SIMD3<Float>] = [[-0.2, 0.03, 0], [0.2, 0.03, 0]]
        var sphere = SphereCollider(center: .zero, radius: 0.05)
        func collide(_ segments: Bool) throws -> SphereCollisionResult {
            try runSphereCollision(prev: points, curr: points, boneRadius: 0.01, sphere: sphere,
                                   sweptGroupMask: 0, segments: segments)
        }
        XCTAssertEqual(try collide(false).curr, points)
        let hit = try collide(true)
        XCTAssertEqual(hit.curr[0], points[0])
        XCTAssertEqual(hit.curr[1].y, 0.06, accuracy: 1e-5)
        XCTAssertEqual(hit.prev[1].y, hit.curr[1].y, accuracy: 1e-5)
        sphere.responseScale = 0
        XCTAssertEqual(try collide(true).curr, points)
        sphere.responseScale = 1
        sphere.groupMask = 0
        XCTAssertEqual(try collide(true).curr, points)
    }

    func testSpanSkipsContainmentAndHandlesExactCenterline() throws {
        let points: [SIMD3<Float>] = [[-0.2, 0, 0], [0.2, 0, 0]]
        let inside = SphereCollider(center: .zero, radius: 0.3, inside: true)
        let contained = try runSphereCollision(prev: points, curr: points, boneRadius: 0.01,
                                               sphere: inside, segments: true)
        XCTAssertEqual(contained.curr, points)
        let sphere = SphereCollider(center: .zero, radius: 0.05)
        let hit = try runSphereCollision(prev: points, curr: points, boneRadius: 0.01,
                                         sphere: sphere, segments: true)
        XCTAssertEqual(simd_distance(hit.curr[1], points[1]), 0.06, accuracy: 1e-5)
    }

    func testSpanCatchesCapsuleAndWeightsFreeParent() throws {
        let points: [SIMD3<Float>] = [[-0.4, 0.03, 0], [-0.2, 0.03, 0], [0.2, 0.03, 0]]
        let capsule = CapsuleCollider(p0: [0, 0, -0.2], p1: [0, 0, 0.2], radius: 0.05)
        func collide(_ segments: Bool) throws -> [SIMD3<Float>] {
            try runCapsuleCollision(prev: points, curr: points, boneRadius: 0.01,
                                    capsule: capsule, sweptGroupMask: 0, segments: segments)
        }
        XCTAssertEqual(try collide(false), points)
        let hit = try collide(true)
        XCTAssertEqual(hit[1], points[1])
        XCTAssertEqual(hit[2].y, 0.045, accuracy: 1e-5)
    }

    // MARK: - Capsule swept collision

    /// A joint sweeps bottom→top straight through the middle of a capsule (axis
    /// along x) in a single substep. Discrete collision sees only the far-side
    /// endpoint (outside the capsule) and lets it pass; swept collision must stop
    /// it at the entry surface on the near side.
    func testFastSegmentThroughCapsuleIsCaughtOnEntrySide() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2, groupMask: 1)
        // Path crosses perpendicular through the cylinder body, -y → +y.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, -0.5, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0.5, 0)]

        let result = try runCapsuleCollision(prev: prev, curr: curr,
                                             boneRadius: boneRadius, capsule: capsule)

        let bone = result[1]
        XCTAssertLessThan(bone.y, 0.0,
            "Swept capsule collision must catch the tunneling joint on the entry (-y) side; got y=\(bone.y). Discrete leaves it at +0.5 (tunneled through).")
        XCTAssertEqual(bone.y, -(capsule.radius + boneRadius), accuracy: 0.04,
            "Joint should rest at the capsule's entry surface (y≈-0.22), not pass through it.")
    }

    /// Shallow capsule penetration (endpoint inside) must still be pushed out by
    /// the discrete path, exactly as before — unchanged on every group.
    func testShallowCapsulePenetrationStillPushedOut() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2, groupMask: 1)
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, -0.25, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, -0.15, 0)]

        let result = try runCapsuleCollision(prev: prev, curr: curr,
                                             boneRadius: boneRadius, capsule: capsule)

        let bone = result[1]
        XCTAssertEqual(bone.y, -(capsule.radius + boneRadius), accuracy: 0.01,
            "Shallow penetration should be pushed out to the capsule surface (y≈-0.22).")
        XCTAssertLessThan(bone.y, 0.0, "Push-out must stay on the entry (-y) side.")
    }

    /// Scoping guard: a joint tunneling through a capsule in a non-synthetic
    /// group must be left to the discrete endpoint test (passes through).
    func testTunnelingThroughNonSweptGroupCapsuleNotCaught() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2, groupMask: 1)
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, -0.5, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0.5, 0)]

        let result = try runCapsuleCollision(prev: prev, curr: curr,
                                             boneRadius: boneRadius, capsule: capsule,
                                             sweptGroupMask: 1 << 7)  // no mask overlap → discrete only

        let bone = result[1]
        XCTAssertEqual(bone.y, 0.5, accuracy: 1e-5,
            "Non-synthetic group must use discrete collision; the tunneling joint passes through (y stays +0.5).")
    }

    /// A path that never reaches the capsule must be left untouched.
    func testCapsuleSegmentMissIsUntouched() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2, groupMask: 1)
        // A path well above the capsule — closest approach ~0.8, no contact.
        let prev = [SIMD3<Float>(0, 2, 0), SIMD3<Float>(-0.5, 1.0, 0)]
        let curr = [SIMD3<Float>(0, 2, 0), SIMD3<Float>(0.5, 1.0, 0)]

        let result = try runCapsuleCollision(prev: prev, curr: curr,
                                             boneRadius: boneRadius, capsule: capsule)

        let bone = result[1]
        XCTAssertEqual(bone.x, 0.5, accuracy: 1e-5, "Non-colliding path untouched (x).")
        XCTAssertEqual(bone.y, 1.0, accuracy: 1e-5, "Non-colliding path untouched (y).")
    }

    /// Depth gate (mirror of the sphere path): a segment that grazes the
    /// bone-inflated shell (R = capsule.radius + boneRadius) but whose centre
    /// never enters the SOLID capsule body must fall through to discrete and be
    /// left untouched — snapping a graze deflects stiff chains into adjacent
    /// geometry (the arm-swing re-entry class, #313/#315). The path here is
    /// perpendicular to the axis (so this isolates the depth gate, not the
    /// parallel-ray case) with closest approach 0.21 ∈ (radius 0.20, R 0.22).
    func testCapsuleGrazeOfInflatedShellNotSnapped() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2, groupMask: 1)
        // Perpendicular crossing offset in z so the centre's closest approach to
        // the axis is 0.21 — inside the inflated shell, outside the solid body.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, -0.5, 0.21)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0, 0.5, 0.21)]

        let result = try runCapsuleCollision(prev: prev, curr: curr,
                                             boneRadius: boneRadius, capsule: capsule)

        let bone = result[1]
        XCTAssertEqual(bone.y, 0.5, accuracy: 1e-4,
            "A graze of the inflated shell (centre never pierces the solid capsule) must not be snapped — it falls through to discrete (endpoint outside = no-op).")
        XCTAssertEqual(bone.z, 0.21, accuracy: 1e-4, "Graze path untouched (z).")
    }

    /// Parallel-axis tunneling: a joint sweeping ALONG the capsule axis tunnels
    /// straight through an end cap. The cylinder-body solve is degenerate when the
    /// ray is parallel to the axis (a ≈ 0); the end-cap fallback must still catch
    /// it.
    func testParallelAxisTunnelThroughCapIsCaught() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2, groupMask: 1)
        // Sweep along the axis from beyond +x cap to beyond -x cap.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.8, 0, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(-0.8, 0, 0)]

        let result = try runCapsuleCollision(prev: prev, curr: curr,
                                             boneRadius: boneRadius, capsule: capsule)

        let bone = result[1]
        XCTAssertGreaterThan(bone.x, 0.0,
            "Axis-parallel tunnel must be caught on the +x entry-cap side; got x=\(bone.x). Without the end-cap fallback the joint tunnels through to -0.8.")
    }

    /// A joint sweeps left→right straight through a sphere in a single substep.
    /// Discrete collision sees only the far-side endpoint (outside the sphere)
    /// and lets it pass; swept collision must stop it at the entry surface.
    func testFastSegmentThroughSphereIsCaughtOnEntrySide() throws {
        let boneRadius: Float = 0.02
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2, groupMask: 1)
        // prev on the -x side (outside), curr on the +x side (outside): the
        // segment passes clean through the sphere centre.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(-0.5, 0, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.5, 0, 0)]

        let result = try runSphereCollision(prev: prev, curr: curr,
                                            boneRadius: boneRadius, sphere: sphere)

        let bone = result.curr[1]
        // Tunneling guard: the bone must NOT end up on the far (+x) side. The
        // entry surface is at x = -(radius + boneRadius) = -0.22.
        XCTAssertLessThan(bone.x, 0.0,
            "Swept collision must catch the tunneling joint on the entry (-x) side; got x=\(bone.x). Discrete collision leaves it at +0.5 (tunneled through).")
        XCTAssertEqual(bone.x, -(sphere.radius + boneRadius), accuracy: 0.04,
            "Joint should rest at the sphere's entry surface, not pass through it.")
        // And it must not be left penetrating the sphere either.
        let dist = simd_length(bone - sphere.center)
        XCTAssertGreaterThanOrEqual(dist, sphere.radius + boneRadius - 0.02,
            "Resolved joint should sit on/outside the sphere surface.")
    }

    /// Regression guard: a joint that genuinely ends inside the sphere (no
    /// tunneling — a slow, shallow penetration) must still be pushed out along
    /// the outward normal exactly as discrete collision already does.
    func testShallowPenetrationStillPushedOut() throws {
        let boneRadius: Float = 0.02
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2, groupMask: 1)
        // prev just outside on +x, curr just inside on +x: a normal shallow hit.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.23, 0, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.15, 0, 0)]

        let result = try runSphereCollision(prev: prev, curr: curr,
                                            boneRadius: boneRadius, sphere: sphere)

        let bone = result.curr[1]
        let dist = simd_length(bone - sphere.center)
        XCTAssertEqual(dist, sphere.radius + boneRadius, accuracy: 0.01,
            "Shallow penetration should be pushed out to the sphere surface (x≈+0.22).")
        XCTAssertGreaterThan(bone.x, 0.0,
            "Push-out must stay on the entry (+x) side, not flip the joint across the sphere.")
    }

    /// Scoping guard: swept collision must engage ONLY for the synthetic
    /// collider group. A joint tunneling through a sphere in a DIFFERENT group
    /// (an authored body collider) must be left to the discrete endpoint test —
    /// i.e. it passes through, because clamping authored spheres deflects stiff
    /// cloth chains (the arm-swing re-entry regression, #313/#315).
    func testTunnelingThroughNonSweptGroupIsNotCaught() throws {
        let boneRadius: Float = 0.02
        // Sphere in group 0; swept group set to a non-matching index.
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2, groupMask: 1)
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(-0.5, 0, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.5, 0, 0)]

        let result = try runSphereCollision(prev: prev, curr: curr,
                                            boneRadius: boneRadius, sphere: sphere,
                                            sweptGroupMask: 1 << 7)  // no mask overlap → discrete only

        let bone = result.curr[1]
        XCTAssertEqual(bone.x, 0.5, accuracy: 1e-5,
            "Non-synthetic group must use discrete collision; the tunneling joint passes through (x stays +0.5).")
    }

    /// A segment that never reaches the sphere must be left untouched (no false
    /// catch from an over-eager sweep).
    func testSegmentMissingSphereIsUntouched() throws {
        let boneRadius: Float = 0.02
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2, groupMask: 1)
        // A segment well above the sphere — closest approach ~1.0, no contact.
        let prev = [SIMD3<Float>(0, 2, 0), SIMD3<Float>(-0.5, 1.0, 0)]
        let curr = [SIMD3<Float>(0, 2, 0), SIMD3<Float>(0.5, 1.0, 0)]

        let result = try runSphereCollision(prev: prev, curr: curr,
                                            boneRadius: boneRadius, sphere: sphere)

        let bone = result.curr[1]
        XCTAssertEqual(bone.x, 0.5, accuracy: 1e-5, "Non-colliding segment must be untouched (x).")
        XCTAssertEqual(bone.y, 1.0, accuracy: 1e-5, "Non-colliding segment must be untouched (y).")
    }

    /// A collision push is a position projection, not motion. Verlet velocity is
    /// `curr - prev`; leaving `prev` behind turns the push into outward speed and
    /// the joint coasts off the surface (#382).
    ///
    /// The joint here is inside a sphere and still moving inward. The push to the
    /// surface is larger than that inward speed, so the unfixed kernel leaves a
    /// positive outward velocity. After the fix the normal velocity is zero and
    /// the tangential component is unchanged.
    func testPushOutDoesNotManufactureOutwardVelocity() throws {
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2, groupMask: 1)
        // Inside, moving toward the centre (−x) and sliding in +y.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.15, 0.00, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.10, 0.05, 0)]

        let result = try runSphereCollision(prev: prev, curr: curr,
                                            boneRadius: 0, sphere: sphere)
        let newPos = result.curr[1]
        let newPrev = result.prev[1]
        let velocity = newPos - newPrev

        let surfaceDistance = simd_length(newPos - sphere.center)
        XCTAssertEqual(surfaceDistance, sphere.radius, accuracy: 1e-4,
            "Endpoint inside the sphere must be pushed to the surface.")

        let outward = simd_normalize(newPos - sphere.center)
        let normalSpeed = simd_dot(velocity, outward)
        XCTAssertEqual(normalSpeed, 0, accuracy: 1e-4,
            "Push-out must not leave outward velocity (got \(normalSpeed) m/substep). " +
            "The pre-push motion was inward, so the normal component should be cancelled, not reversed into a coast.")

        // Pre-push velocity is (−0.05, +0.05, 0). Its component perpendicular to
        // the contact normal must survive.
        let prePush = curr[1] - prev[1]
        let preTangential = prePush - outward * simd_dot(prePush, outward)
        let tangential = velocity - outward * normalSpeed
        XCTAssertEqual(tangential.x, preTangential.x, accuracy: 1e-4)
        XCTAssertEqual(tangential.y, preTangential.y, accuracy: 1e-4)
        XCTAssertEqual(tangential.z, preTangential.z, accuracy: 1e-4)
    }

    /// A joint already leaving the collider must keep that outward speed. The
    /// push may not add the correction on top of it.
    func testPushOutPreservesExistingOutwardVelocity() throws {
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2, groupMask: 1)
        // Both samples inside, moving outward along +x at 0.05 m/substep.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.05, 0, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.10, 0, 0)]

        let result = try runSphereCollision(prev: prev, curr: curr,
                                            boneRadius: 0, sphere: sphere)
        let velocity = result.curr[1] - result.prev[1]
        XCTAssertEqual(velocity.x, 0.05, accuracy: 1e-4,
            "Existing outward speed must be kept and not increased by the push. " +
            "Got vx=\(velocity.x); the unfixed kernel reports 0.15 (pre-push 0.05 plus the 0.10 push).")
        XCTAssertEqual(velocity.y, 0, accuracy: 1e-4)
        XCTAssertEqual(velocity.z, 0, accuracy: 1e-4)
    }
}
