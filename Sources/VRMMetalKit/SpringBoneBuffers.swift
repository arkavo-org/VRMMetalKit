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


import Metal
import simd

/// Persistent position outputs and collision topology shared with the renderer.
/// The compute system owns frame-local transforms and solver history.
public final class SpringBoneBuffers: @unchecked Sendable {
    let device: MTLDevice

    // SoA buffers for SpringBone data (GPU-owned after allocation)
    var bonePosPrev: MTLBuffer?
    var bonePosCurr: MTLBuffer?
    var parentPosCurr: MTLBuffer?
    var collisionAux: MTLBuffer?
    internal private(set) var collisionAuxRevision: UInt64 = 0
    static let maxBufferedFrames = VRMConstants.Rendering.maxBufferedFrames
    var numBones: Int = 0
    var numSpheres: Int = 0
    var numCapsules: Int = 0
    var numPlanes: Int = 0

    init(device: MTLDevice) {
        self.device = device
    }

    func allocateBuffers(numBones: Int, numSpheres: Int, numCapsules: Int, numPlanes: Int = 0,
                         limits: VRMLoaderLimits) throws {
        if numBones > limits.maxSpringBones {
            throw VRMError.limitExceeded(
                kind: "springBones",
                limit: limits.maxSpringBones,
                observed: numBones
            )
        }
        allocateBuffers(
            numBones: numBones,
            numSpheres: numSpheres,
            numCapsules: numCapsules,
            numPlanes: numPlanes
        )
    }

    func allocateBuffers(numBones: Int, numSpheres: Int, numCapsules: Int, numPlanes: Int = 0) {
        self.numBones = numBones
        self.numSpheres = numSpheres
        self.numCapsules = numCapsules
        self.numPlanes = numPlanes
        // Allocate SoA buffers with proper alignment
        let collisionAuxSize = MemoryLayout<SpringBoneCollisionAux>.stride * numBones

        replacePositionBuffers()
        collisionAux = device.makeBuffer(length: max(collisionAuxSize, MemoryLayout<SpringBoneCollisionAux>.stride),
                                         options: [.storageModeShared])
        collisionAux?.label = "SpringBone CollisionAux"
        if let auxBuf = collisionAux, numBones > 0 {
            let ptr = auxBuf.contents().bindMemory(to: SpringBoneCollisionAux.self, capacity: numBones)
            let defaultAux = SpringBoneCollisionAux()
            for i in 0..<numBones { ptr[i] = defaultAux }
        }
        collisionAuxRevision &+= 1
    }

    /// A reset can be encoded while an earlier frame still owns its outputs.
    /// Swap storage before seeding so queued frames retain their original buffers.
    func replacePositionBuffers() {
        let bonePosSize = max(1, MemoryLayout<SIMD3<Float>>.stride * numBones)
        bonePosPrev = device.makeBuffer(length: bonePosSize, options: [.storageModeShared])
        bonePosPrev?.label = "SpringBone BonePos Prev"
        bonePosCurr = device.makeBuffer(length: bonePosSize, options: [.storageModeShared])
        bonePosCurr?.label = "SpringBone BonePos Curr"
        parentPosCurr = device.makeBuffer(length: max(bonePosSize, 1), options: [.storageModePrivate])
        parentPosCurr?.label = "SpringBone ParentPos Curr"
    }

    @discardableResult
    func updateCollisionAux(_ aux: [SpringBoneCollisionAux]) -> Bool {
        guard aux.count == numBones else {
            vrmLogPhysics("⚠️ [SpringBoneBuffers] CollisionAux count mismatch: expected \(numBones), got \(aux.count)")
            return false
        }
        if collisionAux == nil && numBones > 0 {
            collisionAux = device.makeBuffer(
                length: MemoryLayout<SpringBoneCollisionAux>.stride * numBones,
                options: [.storageModeShared]
            )
            collisionAux?.label = "SpringBone CollisionAux"
        }
        guard numBones > 0 else { return true }
        guard let buffer = collisionAux else { return false }
        buffer.contents().copyMemory(
            from: aux,
            byteCount: MemoryLayout<SpringBoneCollisionAux>.stride * numBones
        )
        collisionAuxRevision &+= 1
        return true
    }

    func getCurrentPositions() -> [SIMD3<Float>] {
        guard let buffer = bonePosCurr, numBones > 0 else {
            return []
        }

        let ptr = buffer.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        return Array(UnsafeBufferPointer(start: ptr, count: numBones))
    }
}


/// Ring neighbors and segment-contact metadata for each joint.
struct SpringBoneCollisionAux: Sendable, Equatable {
    static let segmentContact: UInt32 = 1 << 1
    static let headAttached: UInt32 = 1 << 2

    /// Left adjacent skirt ring neighbor bone index, or `0xFFFFFFFF` if none.
    var ringLeft: UInt32
    /// Right adjacent skirt ring neighbor bone index, or `0xFFFFFFFF` if none.
    var ringRight: UInt32
    /// Effective bone collision radius against synthetic colliders (inherits
    /// parent `hitRadius` when a VRM 1.0 terminal cloth joint omits `hitRadius`).
    var syntheticRadius: Float
    /// Bitflags for skirt ring chords, spring span contact and head attachment.
    var flags: UInt32

    init(
        ringLeft: UInt32 = 0xFFFFFFFF,
        ringRight: UInt32 = 0xFFFFFFFF,
        syntheticRadius: Float = 0.0,
        flags: UInt32 = 0
    ) {
        self.ringLeft = ringLeft
        self.ringRight = ringRight
        self.syntheticRadius = syntheticRadius
        self.flags = flags
    }
}

/// Sphere collider used by the SpringBone compute kernel.
public struct SphereCollider: Sendable {
    /// Sphere centre in world space (metres).
    public var center: SIMD3<Float>
    /// Sphere radius in world space (metres).
    public var radius: Float
    /// Bitmask of the collision groups this collider belongs to (bit `i` = group
    /// `i`). A collider may belong to several groups; a spring bone collides with
    /// it when the bone's mask and this mask share any bit. (`1 << 0` when the
    /// collider is in no explicit group — the legacy "group 0" default.)
    public var groupMask: UInt32
    /// Collision mode. `0` = outside-collision (joints pushed out of the
    /// sphere — the default and base-spec behaviour). `1` = containment
    /// (joints pushed *inside* the sphere — from
    /// `VRMC_springBone_extended_collider.shape.sphere.inside = true`).
    public var inside: UInt32
    /// Per-partner response scale (subsystem 4): scales how firmly this collider
    /// pushes a joint out. `1.0` = full push (default), `0.5` = gentle, `0.0` =
    /// ghost (no push). The cross-avatar coordinator sets it per partner; authored
    /// and synthetic colliders keep the default `1.0`, so the layout's former
    /// padding word now carries it without changing the struct stride.
    public var responseScale: Float = 1.0

    /// Creates an outside-collision sphere collider at the given centre and radius.
    public init(center: SIMD3<Float>, radius: Float, groupMask: UInt32 = 1) {
        self.center = center
        self.radius = radius
        self.groupMask = groupMask
        self.inside = 0
    }

    /// Creates a sphere collider with an explicit collision mode (used by
    /// the `VRMC_springBone_extended_collider` parser to plumb through
    /// `inside = true` containment shapes).
    public init(center: SIMD3<Float>, radius: Float, groupMask: UInt32 = 1, inside: Bool) {
        self.center = center
        self.radius = radius
        self.groupMask = groupMask
        self.inside = inside ? 1 : 0
    }
}

/// Capsule collider used by the SpringBone compute kernel.
///
/// A capsule is a swept sphere along the segment `p0`-`p1`.
public struct CapsuleCollider: Sendable {
    /// First endpoint of the capsule's centre segment.
    public var p0: SIMD3<Float>
    /// Second endpoint of the capsule's centre segment.
    public var p1: SIMD3<Float>
    /// Sweep radius (metres).
    public var radius: Float
    /// Bitmask of the collision groups this collider belongs to (bit `i` = group
    /// `i`). A collider may belong to several groups; a spring bone collides with
    /// it when the masks share any bit.
    public var groupMask: UInt32
    /// Collision mode. `0` = outside-collision (default). `1` = containment
    /// (joints pushed *inside* the capsule — from
    /// `VRMC_springBone_extended_collider.shape.capsule.inside = true`).
    public var inside: UInt32
    /// Per-partner response scale (subsystem 4): scales how firmly this collider
    /// pushes a joint out. `1.0` = full (default), `0.0` = ghost. Set per partner
    /// by the cross-avatar coordinator; fills the struct's former padding word.
    public var responseScale: Float = 1.0

    /// Creates an outside-collision capsule collider.
    public init(p0: SIMD3<Float>, p1: SIMD3<Float>, radius: Float, groupMask: UInt32 = 1) {
        self.p0 = p0
        self.p1 = p1
        self.radius = radius
        self.groupMask = groupMask
        self.inside = 0
    }

    /// Creates a capsule collider with an explicit collision mode.
    public init(p0: SIMD3<Float>, p1: SIMD3<Float>, radius: Float, groupMask: UInt32 = 1, inside: Bool) {
        self.p0 = p0
        self.p1 = p1
        self.radius = radius
        self.groupMask = groupMask
        self.inside = inside ? 1 : 0
    }
}

/// A world-space snapshot of one avatar's body contact set, handed across the
/// avatar boundary by `SpringBoneContactGroup`. `groupMask` is unset here (0);
/// the receiving avatar's injection sink assigns its own reserved foreign group
/// bit when writing these into its buffer tail (design §2.2, §7).
public struct ForeignColliderSnapshot: Sendable {
    public var spheres: [SphereCollider]
    public var capsules: [CapsuleCollider]
    public init(spheres: [SphereCollider] = [], capsules: [CapsuleCollider] = []) {
        self.spheres = spheres
        self.capsules = capsules
    }
}

/// Infinite plane collider used by the SpringBone compute kernel.
///
/// Useful for floor planes detected by ARKit or a fixed ground constraint.
/// Layout must match the `PlaneCollider` struct in the Metal shader source.
public struct PlaneCollider: Sendable {
    /// Point on the plane in world space.
    public var point: SIMD3<Float>
    /// Plane normal (normalized).
    public var normal: SIMD3<Float>
    /// Bitmask of the collision groups this collider belongs to (bit `i` = group
    /// `i`). A collider may belong to several groups; a spring bone collides with
    /// it when the masks share any bit.
    public var groupMask: UInt32

    /// Creates a plane collider from a point on the plane and its normal.
    public init(point: SIMD3<Float>, normal: SIMD3<Float>, groupMask: UInt32 = 1) {
        self.point = point
        self.normal = normal
        self.groupMask = groupMask
    }

    /// Create a floor plane collider from an ARKit plane anchor transform
    ///
    /// ARKit horizontal planes have their Y-axis pointing up (the plane normal).
    /// The transform's translation gives the plane's position in world space.
    ///
    /// - Parameters:
    ///   - transform: The ARPlaneAnchor's transform (simd_float4x4)
    ///   - groupMask: Collision group bitmask for this plane
    /// - Returns: A PlaneCollider configured for the detected floor
    ///
    /// ## Usage with ARKit
    /// ```swift
    /// func renderer(_ renderer: SCNSceneRenderer, didAdd node: SCNNode, for anchor: ARAnchor) {
    ///     guard let planeAnchor = anchor as? ARPlaneAnchor,
    ///           planeAnchor.alignment == .horizontal else { return }
    ///
    ///     model.setFloorPlane(arkitTransform: planeAnchor.transform)
    /// }
    /// ```
    public init(arkitTransform transform: simd_float4x4, groupMask: UInt32 = 1) {
        // Extract position from transform's translation column
        self.point = SIMD3<Float>(transform.columns.3.x, transform.columns.3.y, transform.columns.3.z)

        // For horizontal planes, the Y-axis (columns[1]) is the normal pointing up
        let rawNormal = SIMD3<Float>(transform.columns.1.x, transform.columns.1.y, transform.columns.1.z)
        self.normal = simd_length(rawNormal) > 0.001 ? simd_normalize(rawNormal) : SIMD3<Float>(0, 1, 0)

        self.groupMask = groupMask
    }

    /// Create a simple floor plane at a specified Y height
    ///
    /// Convenience initializer for creating a horizontal floor plane.
    ///
    /// - Parameters:
    ///   - floorY: The Y coordinate of the floor in world space
    ///   - groupMask: Collision group bitmask for this plane
    ///
    /// ## Usage
    /// ```swift
    /// // Floor at Y = 0 (world origin)
    /// let floor = PlaneCollider(floorY: 0)
    ///
    /// // Floor at ARKit-detected height
    /// let floor = PlaneCollider(floorY: detectedFloorHeight)
    /// model.setFloorPlane(at: detectedFloorHeight)
    /// ```
    public init(floorY: Float, groupMask: UInt32 = 1) {
        self.point = SIMD3<Float>(0, floorY, 0)
        self.normal = SIMD3<Float>(0, 1, 0)
        self.groupMask = groupMask
    }
}

/// Runtime inputs to SpringBone integration. The solver owns the timestep.
public struct SpringBoneGlobalParams: Sendable {
    /// World-space additive external force in m/s² (VRMC_springBone-1.0
    /// `model.ExternalForce` analog), added on top of each joint's
    /// `gravityDir · gravityPower`. Defaults to zero; per-joint gravity is the
    /// spec-exact gravity source (#324).
    public var gravity: SIMD3<Float>
    /// Wind amplitude in m/s for fixed-60 playback. Raw playback ignores wind.
    public var windAmplitude: Float
    /// Multiplier applied to the phase of both gust oscillations.
    public var windFrequency: Float
    /// Host-controlled gust phase. Advance by elapsed seconds once per presented pose.
    public var windPhase: Float
    /// Wind direction (normalized).
    public var windDirection: SIMD3<Float>
    /// Total flattened bone count.
    public var numBones: UInt32
    /// Sphere-collider count.
    public var numSpheres: UInt32
    /// Capsule-collider count.
    public var numCapsules: UInt32
    /// Plane-collider count.
    public var numPlanes: UInt32
    /// Global drag multiplier (1.0 = normal, >1.0 = braking).
    public var dragMultiplier: Float
    /// Character root velocity in m/s, used to inject inertia into the simulation.
    public var externalVelocity: SIMD3<Float>

    public init(gravity: SIMD3<Float>, windAmplitude: Float, windFrequency: Float,
                windPhase: Float, windDirection: SIMD3<Float>,
                numBones: UInt32, numSpheres: UInt32, numCapsules: UInt32, numPlanes: UInt32 = 0,
                externalVelocity: SIMD3<Float> = .zero, dragMultiplier: Float = 1.0) {
        self.gravity = gravity
        self.windAmplitude = windAmplitude
        self.windFrequency = windFrequency
        self.windPhase = windPhase
        self.windDirection = windDirection
        self.numBones = numBones
        self.numSpheres = numSpheres
        self.numCapsules = numCapsules
        self.numPlanes = numPlanes
        self.dragMultiplier = dragMultiplier
        self.externalVelocity = externalVelocity
    }
}
