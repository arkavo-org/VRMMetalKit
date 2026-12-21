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

/// Runs one Metal reference step with a prescribed free-flight destination.
/// Both passes come from the production source, including the synthetic sweep,
/// tangent-cone projection, chord response, and center-space velocity correction.
struct SpringBoneReferenceCollisionHarness {
    enum Group { case authored, synthetic, foreign, unassigned }

    struct Result {
        let curr: [SIMD3<Float>]
        let prev: [SIMD3<Float>]
    }

    private let queue: MTLCommandQueue
    private let step: MTLComputePipelineState
    private let chords: MTLComputePipelineState

    init(device: MTLDevice) throws {
        let library = try VRMShaderLibraryLoader.loadBundledLibrary(device: device)
        queue = try XCTUnwrap(device.makeCommandQueue())
        step = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "springBoneReferenceStep")))
        chords = try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: "springBoneReferenceRingChords")))
    }

    func run(
        prev: [SIMD3<Float>], curr: [SIMD3<Float>], boneRadius: Float,
        collider: ReferenceSyntheticColliderGPU, group: Group,
        aux: [SpringBoneCollisionAux], chainCount: Int = 1, stiffness: Float = 0,
        restLimits: [SIMD2<Float>]? = nil
    ) throws -> Result {
        precondition(chainCount > 0 && curr.count >= 2 * chainCount)
        let count = curr.count
        let chainSize = count / chainCount
        precondition(prev.count == count && aux.count == count && chainSize * chainCount == count)
        let identity = matrix_identity_float4x4
        let hasChords = aux.contains { $0.ringLeft != .max || $0.ringRight != .max }
        var flags: UInt32 = hasChords ? 2 : 0
        if group == .synthetic { flags |= 1 }
        if group == .foreign { flags |= 4 }
        let chains = (0..<chainCount).map { index in
            ReferenceChainDescGPU(
                boneStart: UInt32(index * chainSize), boneCount: UInt32(chainSize),
                colliderStart: 0, colliderCount: group == .authored ? 1 : 0,
                rootLiveTranslation: curr[index * chainSize], rootLiveScale: .one,
                parentDepBoneIndex: .max, enhancedFlags: flags, rootParentWorld: identity,
                parentDepRelativePrefix: identity, centerToWorld: identity, worldToCenter: identity,
                inertia: .zero, airflow: .zero, windScale: 1)
        }
        let joints = curr.indices.map { index in
            let terminal = (index + 1).isMultiple(of: chainSize)
            let child = terminal ? SIMD3<Float>(0, -1, 0) : curr[index + 1] - curr[index]
            let translation = index.isMultiple(of: chainSize) ? curr[index] : curr[index] - curr[index - 1]
            var matrix = identity
            matrix.columns.3 = SIMD4(translation, 1)
            return ReferenceJointDescGPU(
                initialLocalRotation: [0, 0, 0, 1], initialLocalChildPos: child,
                boneAxis: simd_normalize(child), initialTranslation: translation, initialScale: .one,
                stiffness: stiffness, dragForce: 0, hitRadius: boneRadius, gravityPower: 0, gravityDir: .zero,
                angleLimit: 0, traceHeaderIndex: 0, traceTailOffset: 0,
                initialLocalMatrix: matrix, childRelativePrefix: identity)
        }
        let params = ReferenceStepParamsGPU(
            externalForce: .zero, deltaTime: 1.0 / 60, numChains: UInt32(chainCount),
            traceEnabled: 0, numBones: UInt32(count), wind: .zero, dragMultiplier: 1)
        let enhancedEnabled: UInt32 = 1 | (restLimits != nil ? 2 : 0)
        let enhanced = ReferenceEnhancedParamsGPU(
            enabled: enhancedEnabled, numSyntheticColliders: group == .synthetic || group == .unassigned ? 1 : 0,
            hasPrevColliders: 0, numForeignColliders: group == .foreign ? 1 : 0)
        let authored = ReferenceColliderGPU(
            p0: collider.p0, p1: collider.p1, radius: collider.radius, shapeType: collider.shapeType)

        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        @discardableResult
        func bind<T>(_ index: Int, _ data: [T]) throws -> MTLBuffer {
            let buffer = try data.withUnsafeBytes { bytes in
                try XCTUnwrap(queue.device.makeBuffer(bytes: XCTUnwrap(bytes.baseAddress),
                                                     length: bytes.count, options: .storageModeShared))
            }
            enc.setBuffer(buffer, offset: 0, index: index)
            return buffer
        }
        func scratch<T>(_ index: Int, _ type: T.Type, count: Int) throws {
            let buffer = try XCTUnwrap(queue.device.makeBuffer(length: MemoryLayout<T>.stride * count))
            enc.setBuffer(buffer, offset: 0, index: index)
        }

        try bind(0, prev)
        try bind(1, prev)
        // At zero drag, Verlet predicts 2 * current - previous. Choose the
        // incoming history so the unimpeded step reaches the supplied curr.
        let previous = try bind(2, curr.indices.map { 2 * prev[$0] - curr[$0] })
        let current = try bind(3, prev)
        try scratch(4, SIMD4<Float>.self, count: count)
        try bind(5, [params])
        try bind(6, chains)
        try bind(7, joints)
        try bind(8, [UInt32(0)])
        try bind(9, [authored])
        try scratch(10, ReferenceSegmentTraceHeaderGPU.self, count: count)
        try scratch(11, SIMD3<Float>.self, count: count * 2)
        try scratch(12, simd_float4x4.self, count: count)
        try bind(13, [SIMD2<UInt32>(0, UInt32(chainCount))])
        try scratch(14, SIMD3<Float>.self, count: count * 4)
        try bind(15, [enhanced])
        try bind(16, [collider])
        try bind(17, aux)
        try scratch(18, SIMD3<Float>.self, count: count)
        try scratch(19, SIMD4<Float>.self, count: count)
        try bind(20, [SIMD4<Float>.zero])
        try scratch(21, ReferenceBodyContactTraceGPU.self, count: 1)
        try bind(22, restLimits ?? [SIMD2<Float>(-1, -1)])

        let size = MTLSize(width: chainCount, height: 1, depth: 1)
        for pipeline in hasChords ? [step, chords] : [step] {
            enc.setComputePipelineState(pipeline)
            enc.dispatchThreads(size, threadsPerThreadgroup: size)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed, "\(String(describing: cb.error))")
        func read(_ buffer: MTLBuffer) -> [SIMD3<Float>] {
            Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: SIMD3<Float>.self), count: count))
        }
        let result = Result(curr: read(current), prev: read(previous))
        for index in curr.indices where !index.isMultiple(of: chainSize) {
            XCTAssertEqual(simd_distance(result.curr[index - 1], result.curr[index]),
                           simd_distance(curr[index - 1], curr[index]), accuracy: 1e-5,
                           "Contact must preserve the authored length of segment \(index)")
        }
        return result
    }
}

final class SpringBoneSweptCollisionTests: XCTestCase {
    private var harness: SpringBoneReferenceCollisionHarness!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        harness = try SpringBoneReferenceCollisionHarness(device: device)
    }

    private func runSphereCollision(
        prev: [SIMD3<Float>], curr: [SIMD3<Float>], boneRadius: Float,
        sphere: SphereCollider, group: SpringBoneReferenceCollisionHarness.Group = .synthetic,
        segments: Bool = false
    ) throws -> SpringBoneReferenceCollisionHarness.Result {
        let collider = ReferenceSyntheticColliderGPU(
            p0: sphere.center, p1: sphere.center, prevP0: sphere.center, prevP1: sphere.center,
            radius: sphere.radius, shapeType: sphere.inside, responseScale: sphere.responseScale)
        let aux = SpringBoneCollisionAux(flags: segments ? SpringBoneCollisionAux.segmentContact : 0)
        return try harness.run(prev: prev, curr: curr, boneRadius: boneRadius,
                               collider: collider, group: group, aux: Array(repeating: aux, count: curr.count))
    }

    private func runCapsuleCollision(
        prev: [SIMD3<Float>], curr: [SIMD3<Float>], boneRadius: Float,
        capsule: CapsuleCollider, group: SpringBoneReferenceCollisionHarness.Group = .synthetic,
        segments: Bool = false
    ) throws -> [SIMD3<Float>] {
        let collider = ReferenceSyntheticColliderGPU(
            p0: capsule.p0, p1: capsule.p1, prevP0: capsule.p0, prevP1: capsule.p1,
            radius: capsule.radius, shapeType: 2 + capsule.inside, responseScale: capsule.responseScale)
        let aux = SpringBoneCollisionAux(flags: segments ? SpringBoneCollisionAux.segmentContact : 0)
        return try harness.run(prev: prev, curr: curr, boneRadius: boneRadius,
                               collider: collider, group: group, aux: Array(repeating: aux, count: curr.count)).curr
    }

    /// The closest point on the span must reach the tangent surface while
    /// both joints retain their bone length.
    private func assertSpanClearance(_ points: [SIMD3<Float>], radius: Float) {
        let head = points[points.count - 2]
        let segment = points[points.count - 1] - head
        let u = -simd_dot(head, segment) / simd_length_squared(segment)
        XCTAssertTrue((0...1).contains(u))
        XCTAssertEqual(simd_length(head + u * segment), radius, accuracy: 1e-5)

        // The starting span runs along +X. Rotate it through exactly the angle
        // between the starting ray and the nearest tangent ray from the head.
        let angle = asin(radius / simd_length(head)) - atan2(head.y, -head.x)
        let initial = SIMD3<Float>(0.5, 0, 0)
        let tangentTravel = 2 * simd_length(initial) * sin(angle / 2)
        XCTAssertEqual(simd_distance(initial, segment), tangentTravel, accuracy: 1e-5)
    }

    // MARK: - Discrete spring segment contacts

    func testShoulderSlideFollowsEitherArmOnlyForHeadAttachedBodyContacts() throws {
        func contact(elbowX: Float, head: Bool = true, upperArm: Bool = true,
                     terminal: Bool = false,
                     group: SpringBoneReferenceCollisionHarness.Group = .synthetic) throws -> SIMD3<Float> {
            var points: [SIMD3<Float>] = [[0, 0.09, -0.04], [0, 0.04, 0.018]]
            if !terminal { points.append([0, -0.01, 0.076]) }
            let elbow = SIMD3<Float>(elbowX, -0.15, 0)
            let collider = ReferenceSyntheticColliderGPU(
                p0: .zero, p1: elbow, prevP0: .zero, prevP1: elbow,
                radius: 0.04, shapeType: 2, responseScale: 1, isUpperArm: upperArm ? 1 : 0)
            let aux = SpringBoneCollisionAux(flags: head ? SpringBoneCollisionAux.headAttached : 0)
            let hit = try harness.run(
                prev: points, curr: points, boneRadius: 0.01, collider: collider, group: group,
                aux: Array(repeating: aux, count: points.count), stiffness: 0.5)
            XCTAssertEqual(simd_length(hit.curr[1]), 0.05, accuracy: 1e-5)
            return hit.curr[1]
        }
        let left = try contact(elbowX: 0.1)
        let right = try contact(elbowX: -0.1)
        XCTAssertGreaterThan(left.x, 0.001)
        XCTAssertEqual(left.x, -right.x, accuracy: 1e-6)
        XCTAssertLessThan(left.x, 0.5 / 60)
        XCTAssertEqual(try contact(elbowX: 0.1, head: false).x, 0)
        XCTAssertEqual(try contact(elbowX: 0.1, upperArm: false).x, 0)
        XCTAssertEqual(try contact(elbowX: 0.1, terminal: true).x, 0)
        XCTAssertEqual(try contact(elbowX: 0.1, group: .foreign).x, 0)
    }

    func testHeadAttachedSpanClearsBareArmWithoutSnappingGrazes() throws {
        let elbow = SIMD3<Float>(0, 0, 0.15)
        let arm = ReferenceSyntheticColliderGPU(
            p0: .zero, p1: elbow, prevP0: .zero, prevP1: elbow,
            radius: 0.04, shapeType: 2, responseScale: 1, isUpperArm: 1)
        let aux = SpringBoneCollisionAux(flags: SpringBoneCollisionAux.headAttached)
        for height: Float in [0.035, 0.045] {
            let points: [SIMD3<Float>] = [[-0.04, height, 0.075], [0.04, height, 0.075]]
            let hit = try harness.run(prev: points, curr: points, boneRadius: 0.01,
                                      collider: arm, group: .synthetic, aux: [aux, aux])
            let distance = CrowdContactClamp.segmentDistance(hit.curr[0], hit.curr[1], arm.p0, arm.p1)
            XCTAssertEqual(distance, max(height, arm.radius), accuracy: 1e-5)
            if height > arm.radius { XCTAssertEqual(hit.curr, points) }
        }
    }

    func testSpanCatchesSphereBetweenStationaryJointsWithoutAddingVelocity() throws {
        let points: [SIMD3<Float>] = [[-0.25, 0.03, 0], [0.25, 0.03, 0]]
        var sphere = SphereCollider(center: .zero, radius: 0.05)
        func collide(_ segments: Bool) throws -> SpringBoneReferenceCollisionHarness.Result {
            try runSphereCollision(prev: points, curr: points, boneRadius: 0.01, sphere: sphere,
                                   segments: segments)
        }
        XCTAssertEqual(try collide(false).curr, points)
        let hit = try collide(true)
        XCTAssertEqual(hit.curr[0], points[0])
        assertSpanClearance(hit.curr, radius: 0.06)
        XCTAssertGreaterThanOrEqual(hit.curr[1].y, 0.06 - 1e-5)
        XCTAssertEqual(hit.prev[1].y, hit.curr[1].y, accuracy: 1e-5)
        sphere.responseScale = 0
        XCTAssertEqual(try collide(true).curr, points)
        sphere.responseScale = 1
        let unassigned = try runSphereCollision(prev: points, curr: points, boneRadius: 0.01,
                                                sphere: sphere, group: .unassigned, segments: true)
        XCTAssertEqual(unassigned.curr, points)
        let authored = try runSphereCollision(prev: points, curr: points, boneRadius: 0.01,
                                              sphere: sphere, group: .authored, segments: true)
        assertSpanClearance(authored.curr, radius: 0.06)
    }

    func testSpanSkipsContainmentAndHandlesExactCenterline() throws {
        let points: [SIMD3<Float>] = [[-0.25, 0, 0], [0.25, 0, 0]]
        let inside = SphereCollider(center: .zero, radius: 0.3, inside: true)
        let contained = try runSphereCollision(prev: points, curr: points, boneRadius: 0.01,
                                               sphere: inside, segments: true)
        XCTAssertEqual(contained.curr, points)
        let sphere = SphereCollider(center: .zero, radius: 0.05)
        let hit = try runSphereCollision(prev: points, curr: points, boneRadius: 0.01,
                                         sphere: sphere, segments: true)
        assertSpanClearance(hit.curr, radius: 0.06)
        XCTAssertGreaterThanOrEqual(simd_distance(hit.curr[1], points[1]), 0.06 - 1e-5)
    }

    func testSpanCatchesCapsuleAndPreservesSolvedParent() throws {
        let points: [SIMD3<Float>] = [[-0.5, 0.03, 0], [-0.25, 0.03, 0], [0.25, 0.03, 0]]
        let capsule = CapsuleCollider(p0: [0, 0, -0.2], p1: [0, 0, 0.2], radius: 0.05)
        func collide(_ segments: Bool) throws -> [SIMD3<Float>] {
            try runCapsuleCollision(prev: points, curr: points, boneRadius: 0.01,
                                    capsule: capsule, segments: segments)
        }
        XCTAssertEqual(try collide(false), points)
        let hit = try collide(true)
        XCTAssertEqual(hit[1], points[1])
        assertSpanClearance(hit, radius: 0.06)
        XCTAssertGreaterThanOrEqual(hit[2].y, 0.045 - 1e-5)
    }

    // MARK: - Capsule swept collision

    /// A joint sweeps bottom→top straight through the middle of a capsule (axis
    /// along x) in a single substep. Discrete collision sees only the far-side
    /// endpoint (outside the capsule) and lets it pass; swept collision must stop
    /// it at the entry surface on the near side.
    func testFastSegmentThroughCapsuleIsCaughtOnEntrySide() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2)
        // Path crosses perpendicular through the cylinder body, -y → +y.
        let prev = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, -0.5, 0)]
        let curr = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, 0.5, 0)]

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
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2)
        let prev = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, -0.25, 0)]
        let curr = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, -0.15, 0)]

        for group in [SpringBoneReferenceCollisionHarness.Group.authored, .foreign, .synthetic] {
            let result = try runCapsuleCollision(prev: prev, curr: curr,
                                                 boneRadius: boneRadius, capsule: capsule, group: group)

            let bone = result[1]
            XCTAssertEqual(bone.y, -(capsule.radius + boneRadius), accuracy: 0.01,
                "Shallow penetration should be pushed out to the capsule surface (y≈-0.22).")
            XCTAssertLessThan(bone.y, 0.0, "Push-out must stay on the entry (-y) side.")
        }
    }

    /// Scoping guard: a joint tunneling through a capsule in a non-synthetic
    /// group must be left to the discrete endpoint test (passes through).
    func testTunnelingThroughNonSweptGroupCapsuleNotCaught() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2)
        let prev = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, -0.5, 0)]
        let curr = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, 0.5, 0)]

        for group in [SpringBoneReferenceCollisionHarness.Group.authored, .foreign] {
            let result = try runCapsuleCollision(prev: prev, curr: curr,
                                                 boneRadius: boneRadius, capsule: capsule,
                                                 group: group)

            let bone = result[1]
            XCTAssertEqual(bone.y, 0.5, accuracy: 1e-5,
                "Non-synthetic group must use discrete collision; the tunneling joint passes through (y stays +0.5).")
        }
    }

    /// A path that never reaches the capsule must be left untouched.
    func testCapsuleSegmentMissIsUntouched() throws {
        let boneRadius: Float = 0.02
        let capsule = CapsuleCollider(p0: SIMD3<Float>(-0.3, 0, 0),
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2)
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
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2)
        // Perpendicular crossing offset in z so the centre's closest approach to
        // the axis is 0.21 — inside the inflated shell, outside the solid body.
        let prev = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, -0.5, 0.21)]
        let curr = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0, 0.5, 0.21)]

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
                                      p1: SIMD3<Float>(0.3, 0, 0), radius: 0.2)
        // Sweep along the axis from beyond +x cap to beyond -x cap.
        let prev = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(0.8, 0, 0)]
        let curr = [SIMD3<Float>(0, 0, 1), SIMD3<Float>(-0.8, 0, 0)]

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
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2)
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
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2)
        // prev just outside on +x, curr just inside on +x: a normal shallow hit.
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.23, 0, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.15, 0, 0)]

        for group in [SpringBoneReferenceCollisionHarness.Group.authored, .foreign, .synthetic] {
            let result = try runSphereCollision(prev: prev, curr: curr,
                                                boneRadius: boneRadius, sphere: sphere, group: group)

            let bone = result.curr[1]
            let dist = simd_length(bone - sphere.center)
            XCTAssertEqual(dist, sphere.radius + boneRadius, accuracy: 0.01,
                "Shallow penetration should be pushed out to the sphere surface (x≈+0.22).")
            XCTAssertGreaterThan(bone.x, 0.0,
                "Push-out must stay on the entry (+x) side, not flip the joint across the sphere.")
        }
    }

    /// Scoping guard: swept collision must engage ONLY for the synthetic
    /// collider group. A joint tunneling through a sphere in a DIFFERENT group
    /// (an authored body collider) must be left to the discrete endpoint test —
    /// i.e. it passes through, because clamping authored spheres deflects stiff
    /// cloth chains (the arm-swing re-entry regression, #313/#315).
    func testTunnelingThroughNonSweptGroupIsNotCaught() throws {
        let boneRadius: Float = 0.02
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2)
        let prev = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(-0.5, 0, 0)]
        let curr = [SIMD3<Float>(0, 1, 0), SIMD3<Float>(0.5, 0, 0)]

        for group in [SpringBoneReferenceCollisionHarness.Group.authored, .foreign] {
            let result = try runSphereCollision(prev: prev, curr: curr,
                                                boneRadius: boneRadius, sphere: sphere,
                                                group: group)

            let bone = result.curr[1]
            XCTAssertEqual(bone.x, 0.5, accuracy: 1e-5,
                "Non-synthetic group must use discrete collision; the tunneling joint passes through (x stays +0.5).")
        }
    }

    /// A segment that never reaches the sphere must be left untouched (no false
    /// catch from an over-eager sweep).
    func testSegmentMissingSphereIsUntouched() throws {
        let boneRadius: Float = 0.02
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2)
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
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2)
        // Inside, moving toward the centre (−x) and sliding in +y.
        let predicted = SIMD3<Float>(0.10, 0.05, 0)
        // Place the head on the perpendicular bisector of the inward point
        // and its radial projection so a normal push preserves bone length.
        let projected = simd_normalize(predicted) * sphere.radius
        let head = 0.5 * (predicted + projected) + SIMD3<Float>(0, 0, 1)
        let prev = [head, SIMD3<Float>(0.15, 0.00, 0)]
        let curr = [head, predicted]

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
        let sphere = SphereCollider(center: SIMD3<Float>(0, 0, 0), radius: 0.2)
        // Both samples inside, moving outward along +x at 0.05 m/substep.
        let head = SIMD3<Float>(0.15, 0, 1)
        let prev = [head, SIMD3<Float>(0.05, 0, 0)]
        let curr = [head, SIMD3<Float>(0.10, 0, 0)]

        let result = try runSphereCollision(prev: prev, curr: curr,
                                            boneRadius: 0, sphere: sphere)
        let velocity = result.curr[1] - result.prev[1]
        XCTAssertEqual(velocity.x, 0.05, accuracy: 1e-4,
            "Existing outward speed must be kept and not increased by the push. " +
            "Got vx=\(velocity.x); the unfixed kernel reports 0.15 (pre-push 0.05 plus the 0.10 push).")
        XCTAssertEqual(velocity.y, 0, accuracy: 1e-4)
        XCTAssertEqual(velocity.z, 0, accuracy: 1e-4)
    }

    /// A joint starting right on its rest-capped surface (`d == effectiveR`, so `c == 0`)
    /// must still trigger swept entry-hemisphere blocking when crossing the sphere in one tick.
    func testRestCappedBoundarySphereSweepStopsTunnelingFromExactSurface() throws {
        let effectiveR: Float = 0.0625
        let head = SIMD3<Float>(0, 0.25, 0)
        let prev = [head, SIMD3<Float>(0, 0, effectiveR)]
        let curr = [head, SIMD3<Float>(0, 0, -0.08)]
        let collider = ReferenceSyntheticColliderGPU(
            p0: .zero, p1: .zero, prevP0: .zero, prevP1: .zero,
            radius: 0.072, shapeType: 0, responseScale: 1
        )
        let aux = [SpringBoneCollisionAux(), SpringBoneCollisionAux()]
        let limits = [SIMD2<Float>(-1, -1), SIMD2<Float>(effectiveR, effectiveR)]

        let result = try harness.run(
            prev: prev, curr: curr, boneRadius: 0.01,
            collider: collider, group: .synthetic, aux: aux, restLimits: limits
        )
        let tip = result.curr[1]
        XCTAssertGreaterThan(tip.z, 0.04,
            "Exact-boundary starting tail must be caught on the +Z entry hemisphere instead of tunneling to -0.08")
        XCTAssertGreaterThanOrEqual(simd_length(tip), effectiveR - 1e-3,
            "Resolved tail must stay outside the rest-capped sphere radius")
    }

    /// A joint starting right on its rest-capped capsule surface (`prevDist == effectiveR`)
    /// must still trigger swept entry-hemisphere blocking on a single-tick full crossing.
    func testRestCappedBoundaryCapsuleSweepStopsTunnelingFromExactSurface() throws {
        let effectiveR: Float = 0.055
        let head = SIMD3<Float>(0, 0.25, 0)
        let prev = [head, SIMD3<Float>(0, 0, effectiveR)]
        let curr = [head, SIMD3<Float>(0, 0, -0.08)]
        let collider = ReferenceSyntheticColliderGPU(
            p0: SIMD3<Float>(-0.2, 0, 0), p1: SIMD3<Float>(0.2, 0, 0),
            prevP0: SIMD3<Float>(-0.2, 0, 0), prevP1: SIMD3<Float>(0.2, 0, 0),
            radius: 0.070, shapeType: 2, responseScale: 1
        )
        let aux = [SpringBoneCollisionAux(), SpringBoneCollisionAux()]
        let limits = [SIMD2<Float>(-1, -1), SIMD2<Float>(effectiveR, effectiveR)]

        let result = try harness.run(
            prev: prev, curr: curr, boneRadius: 0.01,
            collider: collider, group: .synthetic, aux: aux, restLimits: limits
        )
        let tip = result.curr[1]
        XCTAssertGreaterThan(tip.z, 0.035,
            "Exact-boundary starting tail must be caught on the +Z entry side of the rest-capped capsule")
        XCTAssertGreaterThanOrEqual(simd_length(SIMD3<Float>(0, tip.y, tip.z)), effectiveR - 1e-3)
    }
}
