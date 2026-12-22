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

import Foundation
@preconcurrency import Metal
import simd
import Synchronization

// MARK: - Metal ABI Mirrors (match SpringBoneTypes.h)

struct ReferenceStepParamsGPU: Sendable {
    var externalForce: SIMD3<Float>
    var deltaTime: Float
    var numChains: UInt32
    var traceEnabled: UInt32
    var numBones: UInt32
    var wind: SIMD3<Float>
    var dragMultiplier: Float
}

struct ReferenceChainDescGPU: Sendable {
    var boneStart: UInt32
    var boneCount: UInt32
    var colliderStart: UInt32
    var colliderCount: UInt32
    var rootLiveTranslation: SIMD3<Float>
    var rootLiveScale: SIMD3<Float>
    var parentDepBoneIndex: UInt32
    var enhancedFlags: UInt32 = 0
    var asleep: UInt32 = 0
    var hasDependents: UInt32 = 0
    var rootParentWorld: float4x4
    var parentDepRelativePrefix: float4x4
    var centerToWorld: float4x4
    var worldToCenter: float4x4
    var inertia: SIMD3<Float>
    var airflow: SIMD3<Float> = .zero
    var windScale: Float = 1
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
    var _pad2: UInt32 = 0
}

struct ReferenceJointDescGPU: Sendable {
    var initialLocalRotation: SIMD4<Float>
    var initialLocalChildPos: SIMD3<Float>
    var boneAxis: SIMD3<Float>
    var initialTranslation: SIMD3<Float>
    var initialScale: SIMD3<Float>
    var stiffness: Float
    var dragForce: Float
    var hitRadius: Float
    var gravityPower: Float
    var gravityDir: SIMD3<Float>
    var angleLimit: Float
    var traceHeaderIndex: UInt32
    var traceTailOffset: UInt32
    var maxDisplacement: Float = 0
    var initialLocalMatrix: float4x4
    var childRelativePrefix: float4x4
    var limitRotation: SIMD4<Float> = [0, 0, 0, 1]
    var limitAngles: SIMD2<Float> = .zero
    var limitType: UInt32 = 0
    var tipTravelFraction: Float = 0
}

extension VRMSpringBoneLimit {
    /// Matches the `kRefLimit*` constants in `SpringBoneReference.metal`.
    var gpuType: UInt32 {
        switch self {
        case .cone: return 1
        case .hinge: return 2
        case .spherical: return 3
        }
    }

    /// Angles clamped to the ranges in the specification: pitch, cone and hinge to π, yaw to π/2.
    var gpuAngles: SIMD2<Float> {
        func clamped(_ angle: Float, _ limit: Float) -> Float { angle.isNaN ? limit : min(max(angle, 0), limit) }
        switch self {
        case .cone(let angle, _), .hinge(let angle, _): return [clamped(angle, .pi), 0]
        case .spherical(let pitch, let yaw, _): return [clamped(pitch, .pi), clamped(yaw, .pi / 2)]
        }
    }

    /// Rotation from the limit's space to the joint's rest space. The default
    /// orientation takes +Y to `boneAxis` by the shortest path, or by a half turn
    /// about X when the bone points along -Y.
    func gpuRotation(boneAxis: SIMD3<Float>) -> SIMD4<Float> {
        let rotation: simd_quatf
        switch self {
        case .cone(_, let r), .hinge(_, let r), .spherical(_, _, let r): rotation = r
        }
        let toAxis = SIMD4<Float>(boneAxis.z, 0, -boneAxis.x, boneAxis.y + 1)
        let align = simd_length(toAxis) > 1e-6
            ? simd_quatf(vector: simd_normalize(toAxis))
            : simd_quatf(ix: 1, iy: 0, iz: 0, r: 0)
        let length = simd_length(rotation.vector)
        guard length.isFinite, length > 1e-6 else { return align.vector }
        return (align * simd_quatf(vector: rotation.vector / length)).vector
    }
}

struct ReferenceColliderGPU: Sendable {
    var p0: SIMD3<Float>
    var p1: SIMD3<Float>
    var radius: Float
    var shapeType: UInt32
    var _pad0: UInt32 = 0
    var _pad1: UInt32 = 0
}

struct ReferenceSegmentTraceHeaderGPU: Sendable {
    var headPosition: SIMD3<Float>
    var boneLength: Float
    var colliderCount: UInt32
    var tailOffset: UInt32
    var contactCount: UInt32 = 0
}

struct ReferenceBodyContactTraceGPU: Sendable {
    var colliderIndex: UInt32
    var timeOfImpact: Float
    var correctionDistance: Float
    var inflatedRadius: Float
    var fallbackReason: UInt32

    func decode(
        collider: ReferenceSyntheticColliderGPU,
        meta: SpringBoneReferenceState.SyntheticColliderMeta?,
        tail: SIMD3<Float>
    ) -> VRMSpringBoneBodyContactTrace {
        var center = collider.p0
        if collider.shapeType == 2 {
            let axis = collider.p1 - collider.p0
            let lengthSquared = simd_length_squared(axis)
            if lengthSquared > 1e-12 {
                center += axis * simd_clamp(simd_dot(tail - center, axis) / lengthSquared, 0, 1)
            }
        }
        return VRMSpringBoneBodyContactTrace(
            colliderIndex: Int(colliderIndex),
            timeOfImpact: timeOfImpact >= 0 ? timeOfImpact : nil,
            correctionDistance: correctionDistance,
            residualDepth: max(0, inflatedRadius - simd_distance(tail, center)),
            fallbackReason: .init(rawValue: fallbackReason),
            colliderNodeName: meta?.nodeName,
            colliderShape: meta?.shape,
            colliderRadius: collider.radius > 0 ? collider.radius : meta?.radius
        )
    }
}

struct ReferenceEnhancedParamsGPU: Sendable {
    var enabled: UInt32
    var numSyntheticColliders: UInt32
    var hasPrevColliders: UInt32
    var numForeignColliders: UInt32
}

struct ReferenceSyntheticColliderGPU: Sendable {
    var p0: SIMD3<Float>
    var p1: SIMD3<Float>
    var prevP0: SIMD3<Float>
    var prevP1: SIMD3<Float>
    var radius: Float
    var shapeType: UInt32
    var responseScale: Float
    var isUpperArm: UInt32 = 0
}

// MARK: - Reference State Container

final class SpringBoneReferenceState: @unchecked Sendable {
    enum IgnoredInputKind: String, Hashable, Sendable {
        case wind
        case externalVelocity
        case externalColliders
    }

    struct SyntheticColliderMeta: Sendable, Equatable {
        let nodeName: String?
        let shape: VRMSpringBoneBodyContactTrace.ColliderShape
        let radius: Float
    }

    struct ChainMeta {
        let layoutChainIndex: Int
        let boneStart: Int
        let boneCount: Int
        let colliderStart: Int
        let colliderCount: Int
        let rootNode: VRMNode?
        let centerNode: VRMNode?
        let parentLayoutIndex: Int?
        let hasDependents: Bool
        let parentDepBoneIndex: UInt32
        /// Non-spring intermediate nodes between the parent chain's joint and
        /// `rootNode.parent` (inclusive), ordered parent-to-child. Empty when
        /// `rootNode.parent` is the parent chain's joint directly (or independent).
        let parentDepIntermediates: [VRMNode]
        /// Per-chain enhanced-collision bitfield:
        /// bit 0 = synthetic colliders, bit 1 = ring chords, bit 2 = neighboring bodies.
        let enhancedFlags: UInt32
        /// Per-spring multiplier for ambient wind and relative locomotion airflow.
        let windScale: Float
    }

    struct SegmentMeta: Sendable {
        let chainIndex: Int
        let segmentIndex: Int
        let tailBoneIndex: Int
        let colliderCount: Int
        let tailOffset: Int
    }

    struct JointLimitMeta {
        let layoutChainIndex: Int
        let authoredAngleLimit: Float
        let authoredTipTravelFraction: Float
    }

    struct RestPoseNodeSnapshot {
        let worldMatrix: float4x4
        let translation: SIMD3<Float>
        let scale: SIMD3<Float>
    }

    struct Fixed60ChainTransform {
        let rootParentWorld: float4x4
        let rootLiveTranslation: SIMD3<Float>
        let rootLiveScale: SIMD3<Float>
        let depPrefix: float4x4
        let centerToWorld: float4x4
        let hasCenter: Bool
    }

    var builtLayoutGeneration: UInt64 = .max
    var builtSpringBoneRevision: UInt64 = .max
    var builtParentHierarchyRevision: UInt64 = .max
    var builtCollisionAuxRevision: UInt64 = .max
    var builtTravelLimitsRevision: UInt64 = .max

    /// Cached base joint descriptors (with authored `angleLimit`) and per-joint
    /// chain metadata so runtime `chainTravelLimits` updates can publish
    /// a fresh immutable `jointDescsBuffer` without rebuilding or reseeding tails.
    var baseJointDescs: [ReferenceJointDescGPU] = []
    var jointLimitMeta: [JointLimitMeta] = []

    /// Previous presentation samples bracket fixed ticks, even across zero-step frames.
    var fixed60TimeAccumulator: TimeInterval = 0
    var prevFixed60ChainTransforms: [Fixed60ChainTransform] = []
    var prevFixed60AuthoredColliders: [ReferenceColliderGPU] = []
    var previousWindPhase: Float?
    var prevFixed60Synthetics: [ReferenceSyntheticColliderGPU] = []
    var prevFixed60ExternalVelocity: SIMD3<Float> = .zero
    var prevChainUnrepVelocities: [SIMD3<Float>] = []
    var prevFrameUnrepVelocities: [SIMD3<Float>] = []
    var prevChainUnrepSeeded: [Bool] = []
    var airflowPhase: Float = 0

    func clearFixed60InterpolationHistory() {
        previousWindPhase = nil
        prevFixed60ChainTransforms.removeAll(keepingCapacity: true)
        prevFixed60AuthoredColliders.removeAll(keepingCapacity: true)
        prevFixed60Synthetics.removeAll(keepingCapacity: true)
        prevFixed60ExternalVelocity = .zero
        prevChainUnrepVelocities.removeAll(keepingCapacity: true)
        prevFrameUnrepVelocities.removeAll(keepingCapacity: true)
        prevChainUnrepSeeded.removeAll(keepingCapacity: true)
        airflowPhase = 0
    }

    /// Cached `(physicsLayoutGeneration, model.springBoneRevision)` whose spring
    /// setup no longer matched the allocated solver state, preventing repeated
    /// `ComposedSpringBoneLayout.build` retries on every frame until a full rebuild occurs.
    var failedLayoutGeneration: UInt64 = .max
    var failedSpringBoneRevision: UInt64 = .max
    var structureMismatchCount: Int = 0

    /// Categories of environmental inputs that have already logged a one-time
    /// diagnostic warning while running in `.vrm1Reference` mode.
    var warnedIgnoredInputs: Set<IgnoredInputKind> = []

    // Stateful ping-pong buffers (live simulation state across frames).
    var prevTailBuffer: MTLBuffer?
    var currTailBuffer: MTLBuffer?

    // Static per-layout descriptor buffers.
    var jointDescsBuffer: MTLBuffer?
    var chainColliderIndicesBuffer: MTLBuffer?
    /// Per-bone collision aux sanitized for reference Pass 2: cross-level ring
    /// neighbor indices are stripped to `noNeighbor` so Pass 2 only ever reads
    /// `preChordWorldPos` slots written by the immediately preceding Pass 1 level.
    var collisionAuxBuffer: MTLBuffer?
    /// Per-(bone, syntheticCollider) rest-pose clearance limits `(effectiveRadius, sweepCore)`.
    /// Sentinel `(-1, -1)` marks nominal pairs that compute live radii on the GPU.
    var syntheticRestLimitsBuffer: MTLBuffer?
    var syntheticRestLimitsCount: Int = 0
    var chainRestLimitsSignatures: [UInt64] = []
    /// Host skeleton node transforms captured at load/seed time so mid-animation spring
    /// edits and cosmetic equips always measure synthetic rest-clearance caps against the
    /// rest body pose rather than the current animated pose.
    var restPoseNodes: [ObjectIdentifier: RestPoseNodeSnapshot] = [:]
    var restPoseModelID: ObjectIdentifier?

    // Per-frame-slot (`maxBufferedFrames`) host-upload & GPU-readback buffers so
    // async in-flight frames never race each other's inputs or completion readbacks.
    var outRotationsBuffer: MTLBuffer?
    var outTailSnapshotBuffer: MTLBuffer?
    var jointWorldMatricesBuffer: MTLBuffer?
    var chainDescsBuffer: MTLBuffer?
    var collidersBuffer: MTLBuffer?
    var stepParamsBuffer: MTLBuffer?
    var enhancedParamsBuffer: MTLBuffer?
    var syntheticCollidersBuffer: MTLBuffer?
    var traceHeadersBuffer: MTLBuffer?
    var traceTailsBuffer: MTLBuffer?

    var outRotationsStride: Int = 0
    var outTailSnapshotStride: Int = 0
    var jointWorldMatricesStride: Int = 0
    var chainDescsStride: Int = 0
    var collidersStride: Int = 0
    var stepParamsStride: Int = 0
    var enhancedParamsStride: Int = 0
    var syntheticCollidersStride: Int = 0
    var traceHeadersStride: Int = 0
    var traceTailsStride: Int = 0
    var lastDispatchedFrameSlot: Int = 0

    /// Chains sorted in topological dependency-level order (parents before children).
    var chainMeta: [ChainMeta] = []
    /// Contiguous ranges in `chainMeta`, one per dependency level.
    var levelRanges: [Range<Int>] = []
    /// Parallel to `levelRanges`: `true` when at least one chain in that level has ring-chord neighbors.
    var levelHasRingNeighbors: [Bool] = []
    /// Topological rank (0..<chainCount) keyed by `layout.chains` index for writeback sorting.
    var layoutChainTopologicalRank: [Int] = []

    var authoredColliders: [ComposedCollider] = []
    /// Host synthetic colliders ordered spheres-first then capsules.
    var syntheticColliders: [(collider: ComposedCollider, isUpperArm: Bool)] = []
    /// Value metadata parallel to `syntheticColliders` for thread-safe trace decoding.
    var syntheticColliderMeta: [SyntheticColliderMeta] = []
    /// Per-layout-chain names and host flags for thread-safe trace and warmup diagnostics.
    var chainNames: [String?] = []
    var chainSourceIsHost: [Bool] = []
    /// Previous frame's world-space synthetic colliders for relative-motion swept detection.
    var previousSyntheticColliders: [ReferenceSyntheticColliderGPU] = []
    var segmentMeta: [SegmentMeta] = []
    var totalTraceTailEntries: Int = 0

    // Completed-frame readback snapshots (protected by SpringBoneComputeSystem.snapshotLock).
    var latestRotationsSnapshot: [SIMD4<Float>] = []
    var latestRefCurrTailsSnapshot: [SIMD3<Float>] = []
    var latestRefPrevTailsSnapshot: [SIMD3<Float>] = []
    var writebackRotations: [SIMD4<Float>] = []
    var latestTraceSnapshot: [VRMSpringBoneReferenceSegmentTrace] = []
    var latestWarmupDisplacements: [VRMSpringBoneWarmupDisplacement] = []

    func clear() {
        builtLayoutGeneration = .max
        builtSpringBoneRevision = .max
        builtParentHierarchyRevision = .max
        builtCollisionAuxRevision = .max
        builtTravelLimitsRevision = .max
        baseJointDescs.removeAll(keepingCapacity: true)
        jointLimitMeta.removeAll(keepingCapacity: true)
        fixed60TimeAccumulator = 0
        clearFixed60InterpolationHistory()
        failedLayoutGeneration = .max
        failedSpringBoneRevision = .max
        warnedIgnoredInputs.removeAll()
        prevTailBuffer = nil
        currTailBuffer = nil
        outRotationsBuffer = nil
        outTailSnapshotBuffer = nil
        jointWorldMatricesBuffer = nil
        jointDescsBuffer = nil
        chainColliderIndicesBuffer = nil
        collisionAuxBuffer = nil
        syntheticRestLimitsBuffer = nil
        syntheticRestLimitsCount = 0
        chainRestLimitsSignatures.removeAll(keepingCapacity: true)
        restPoseNodes.removeAll(keepingCapacity: true)
        restPoseModelID = nil
        chainDescsBuffer = nil
        collidersBuffer = nil
        stepParamsBuffer = nil
        enhancedParamsBuffer = nil
        syntheticCollidersBuffer = nil
        traceHeadersBuffer = nil
        traceTailsBuffer = nil
        outRotationsStride = 0
        outTailSnapshotStride = 0
        jointWorldMatricesStride = 0
        chainDescsStride = 0
        collidersStride = 0
        stepParamsStride = 0
        enhancedParamsStride = 0
        syntheticCollidersStride = 0
        traceHeadersStride = 0
        traceTailsStride = 0
        lastDispatchedFrameSlot = 0
        chainMeta.removeAll(keepingCapacity: true)
        levelRanges.removeAll(keepingCapacity: true)
        levelHasRingNeighbors.removeAll(keepingCapacity: true)
        layoutChainTopologicalRank.removeAll(keepingCapacity: true)
        authoredColliders.removeAll(keepingCapacity: true)
        syntheticColliders.removeAll(keepingCapacity: true)
        syntheticColliderMeta.removeAll(keepingCapacity: true)
        chainNames.removeAll(keepingCapacity: true)
        chainSourceIsHost.removeAll(keepingCapacity: true)
        previousSyntheticColliders.removeAll(keepingCapacity: true)
        segmentMeta.removeAll(keepingCapacity: true)
        totalTraceTailEntries = 0
        latestRotationsSnapshot.removeAll(keepingCapacity: true)
        latestRefCurrTailsSnapshot.removeAll(keepingCapacity: true)
        latestRefPrevTailsSnapshot.removeAll(keepingCapacity: true)
        latestTraceSnapshot.removeAll(keepingCapacity: true)
        latestWarmupDisplacements.removeAll(keepingCapacity: true)
    }
}

// MARK: - SpringBoneComputeSystem Reference Integration Path

extension SpringBoneComputeSystem {
    private static let refBufferAlignment = 256
    static let fixed60SubstepDuration: TimeInterval = 1.0 / 60.0
    static let maxFixed60SubstepsPerFrame = VRMConstants.Physics.maxSubstepsPerFrame
    private static let residentTicksPerFrame = 6

    private static func refAlignedStride(_ raw: Int) -> Int {
        guard raw > 0 else { return refBufferAlignment }
        return (raw + refBufferAlignment - 1) & ~(refBufferAlignment - 1)
    }

    /// Reads the latest GPU reference trace snapshot captured by the completion
    /// handler. On the synchronous path (`waitForPendingFrame`), this reflects
    /// the frame that just ran.
    var latestReferenceStepTrace: [VRMSpringBoneReferenceSegmentTrace] {
        snapshotLock.withLock { referenceState.latestTraceSnapshot }
    }

    var latestWarmupDisplacements: [VRMSpringBoneWarmupDisplacement] {
        snapshotLock.withLock { referenceState.latestWarmupDisplacements }
    }

    /// Reads the most recently dispatched reference step trace directly from the
    /// shared GPU trace buffers. Call only after the command buffer for that step
    /// has completed (`cb.waitUntilCompleted()` or `waitForPendingFrame()`).
    func readReferenceStepTraceNow() -> [VRMSpringBoneReferenceSegmentTrace] {
        let slot = referenceState.lastDispatchedFrameSlot % SpringBoneBuffers.maxBufferedFrames
        let numBones = referenceState.baseJointDescs.count
        let offset = slot * referenceState.outTailSnapshotStride
        let bytes = numBones * MemoryLayout<SIMD3<Float>>.stride
        guard let snapshot = referenceState.outTailSnapshotBuffer, numBones > 0,
              offset + 4 * bytes <= snapshot.length else { return [] }
        let worldCurr = snapshot.contents().advanced(by: offset + 3 * bytes)
            .bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        return Self.decodeReferenceTrace(
            headersBuffer: referenceState.traceHeadersBuffer,
            headersOffset: slot * referenceState.traceHeadersStride,
            bodyColliders: referenceState.previousSyntheticColliders,
            bodyColliderMeta: referenceState.syntheticColliderMeta,
            chainNames: referenceState.chainNames,
            tailsBuffer: referenceState.traceTailsBuffer,
            tailsOffset: slot * referenceState.traceTailsStride,
            worldPositions: UnsafeBufferPointer(start: worldCurr, count: numBones),
            segmentMeta: referenceState.segmentMeta,
            totalTailEntries: referenceState.totalTraceTailEntries
        )
    }

    func prepareAndSeedReferenceState(
        model: VRMModel,
        buffers: SpringBoneBuffers,
        layout: ComposedSpringBoneLayout
    ) {
        buildReferenceBuffers(model: model, buffers: buffers, layout: layout)
        captureRestPoseSkeleton(model: model)
        seedReferenceTails(model: model, layout: layout, buffers: buffers)
    }

    /// Populates reference buffers after initial load or a dynamic cosmetic
    /// attach/detach rebuild. Surviving chains (matched by `chainKey`) keep
    /// their exact live center-space `prevTail`/`currTail`, world positions, and
    /// rotations; only newly added chains are seeded and selectively warmed up
    /// using the reference kernel.
    func prepareReferenceStateForPopulate(
        model: VRMModel,
        buffers: SpringBoneBuffers,
        layout: ComposedSpringBoneLayout,
        preserving snapshot: DynamicRebuildSnapshot?,
        newChainIndices: [Int],
        warmupNewChainSteps: Int
    ) {
        buildReferenceBuffers(model: model, buffers: buffers, layout: layout)

        let numBones = buffers.numBones
        guard numBones > 0 else { return }
        replaceReferenceStateBuffers(numBones: numBones)
        guard let prevTailBuf = referenceState.prevTailBuffer,
              let currTailBuf = referenceState.currTailBuffer,
              let outRotBuf = referenceState.outRotationsBuffer,
              let bonePosPrev = buffers.bonePosPrev,
              let bonePosCurr = buffers.bonePosCurr else {
            return
        }

        let prevTailPtr = prevTailBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        let currTailPtr = currTailBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        let outRotPtr = outRotBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: numBones)
        let posPrevPtr = bonePosPrev.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        let posCurrPtr = bonePosCurr.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)

        let newChainSet = Set(newChainIndices)
        var survivingRanges: [Range<Int>] = []

        for (chainIdx, chain) in layout.chains.enumerated() where chainIdx < chainRanges.count {
            let range = chainRanges[chainIdx]
            guard range.upperBound <= numBones else { continue }

            if let saved = snapshot?.chainsByKey[chain.chainKey],
               !chain.chainKey.isEmpty,
               let savedCurrTails = saved.refCurrTails,
               let savedPrevTails = saved.refPrevTails,
               savedCurrTails.count == range.count,
               savedPrevTails.count == range.count,
               saved.currPositions.count == range.count,
               saved.prevPositions.count == range.count {
                for offset in 0..<range.count {
                    let b = range.lowerBound + offset
                    currTailPtr[b] = savedCurrTails[offset]
                    prevTailPtr[b] = savedPrevTails[offset]
                    posCurrPtr[b] = saved.currPositions[offset]
                    posPrevPtr[b] = saved.prevPositions[offset]
                    if let savedRots = saved.refRotations, offset < savedRots.count {
                        outRotPtr[b] = savedRots[offset]
                    } else {
                        let rot = chain.jointNodes[offset]?.rotation ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                        outRotPtr[b] = rot.vector
                    }
                }
                if !newChainSet.contains(chainIdx) {
                    survivingRanges.append(range)
                }
            } else {
                let worldToCenter: float4x4 = chain.centerNode?.worldMatrix.inverse ?? matrix_identity_float4x4
                for offset in 0..<range.count {
                    let b = range.lowerBound + offset
                    let worldPos = chain.jointNodes[offset]?.worldPosition ?? .zero
                    let centerPos4 = worldToCenter * SIMD4<Float>(worldPos, 1.0)
                    let centerPos = SIMD3<Float>(centerPos4.x, centerPos4.y, centerPos4.z)
                    prevTailPtr[b] = centerPos
                    currTailPtr[b] = centerPos
                    posPrevPtr[b] = worldPos
                    posCurrPtr[b] = worldPos
                    let rot = chain.jointNodes[offset]?.rotation ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                    outRotPtr[b] = rot.vector
                }
            }
        }

        // Preserve the load/rest-pose skeleton snapshot across mid-animation dynamic
        // rebuilds; capture fresh host transforms on initial load (no prior active layout).
        if let snapshot, snapshot.hadActiveLayout {
            if snapshot.restPoseModelID == ObjectIdentifier(model), !snapshot.restPoseNodes.isEmpty {
                referenceState.restPoseNodes = snapshot.restPoseNodes
                referenceState.restPoseModelID = snapshot.restPoseModelID
            } else {
                referenceState.restPoseNodes.removeAll(keepingCapacity: true)
                referenceState.restPoseModelID = nil
            }
        } else {
            captureRestPoseSkeleton(model: model)
        }

        // Selective reference warmup ONLY on newly attached chains, keeping surviving
        // chains' center-space tails, world positions, and rotations bit-identical.
        buildSyntheticRestLimits(model: model, layout: layout, buffers: buffers, preserving: snapshot)

        if snapshot != nil,
           warmupNewChainSteps > 0,
           !newChainIndices.isEmpty,
           let globalParams = model.springBoneGlobalParams {
            struct SavedSlice {
                let range: Range<Int>
                let currTails: [SIMD3<Float>]
                let prevTails: [SIMD3<Float>]
                let currPos: [SIMD3<Float>]
                let prevPos: [SIMD3<Float>]
                let rots: [SIMD4<Float>]
            }
            var preservedSlices: [SavedSlice] = []
            preservedSlices.reserveCapacity(survivingRanges.count)
            for range in survivingRanges {
                preservedSlices.append(SavedSlice(
                    range: range,
                    currTails: range.map { currTailPtr[$0] },
                    prevTails: range.map { prevTailPtr[$0] },
                    currPos: range.map { posCurrPtr[$0] },
                    prevPos: range.map { posPrevPtr[$0] },
                    rots: range.map { outRotPtr[$0] }
                ))
            }

            let savedTraceFlag = captureReferenceTrace
            captureReferenceTrace = false
            var remaining = warmupNewChainSteps
            while remaining > 0 {
                let ticks = min(Self.maxFixed60SubstepsPerFrame, remaining)
                remaining -= ticks
                var enc: MTLComputeCommandEncoder?
                updateReferenceCore(
                    model: model, buffers: buffers, globalParams: globalParams,
                    deltaTime: Double(ticks) * Self.fixed60SubstepDuration,
                    commandBuffer: nil, externalEncoder: &enc, ownsEncoderLifecycle: true,
                    warmupTicks: ticks
                )
                waitForPendingFrame()
            }
            captureReferenceTrace = savedTraceFlag

            // Restore surviving chains verbatim.
            for slice in preservedSlices {
                for (offset, b) in slice.range.enumerated() {
                    currTailPtr[b] = slice.currTails[offset]
                    prevTailPtr[b] = slice.prevTails[offset]
                    posCurrPtr[b] = slice.currPos[offset]
                    posPrevPtr[b] = slice.prevPos[offset]
                    outRotPtr[b] = slice.rots[offset]
                }
            }
            // Zero velocity only on newly attached chains.
            for c in newChainIndices where c < chainRanges.count {
                for b in chainRanges[c] where b < numBones {
                    prevTailPtr[b] = currTailPtr[b]
                    posPrevPtr[b] = posCurrPtr[b]
                }
            }
        }

        outRotBuf.contents().advanced(by: referenceState.outRotationsStride * SpringBoneBuffers.maxBufferedFrames)
            .copyMemory(from: outRotPtr, byteCount: numBones * MemoryLayout<SIMD4<Float>>.stride)
        do {
            let snapCurr = Array(UnsafeBufferPointer(start: posCurrPtr, count: numBones))
            let snapPrev = Array(UnsafeBufferPointer(start: posPrevPtr, count: numBones))
            let snapRefCurr = Array(UnsafeBufferPointer(start: currTailPtr, count: numBones))
            let snapRefPrev = Array(UnsafeBufferPointer(start: prevTailPtr, count: numBones))
            let snapRots = Array(UnsafeBufferPointer(start: outRotPtr, count: numBones))
            snapshotLock.lock()
            latestPositionsSnapshot = snapCurr
            latestPrevPositionsSnapshot = snapPrev
            referenceState.latestRefCurrTailsSnapshot = snapRefCurr
            referenceState.latestRefPrevTailsSnapshot = snapRefPrev
            referenceState.latestRotationsSnapshot = snapRots
            stateResetGeneration &+= 1
            referenceState.latestTraceSnapshot.removeAll(keepingCapacity: true)
            if snapshot != nil {
                referenceState.latestWarmupDisplacements.removeAll(keepingCapacity: true)
                simulationFrameCounter &+= 1
                latestCompletedFrame = simulationFrameCounter
            } else {
                latestCompletedFrame = 0
            }
            lastAppliedFrame = 0
            snapshotLock.unlock()
        }
        referenceState.fixed60TimeAccumulator = 0
        captureFixed60BaselineTransforms()

        // Preserve locomotion velocity history, turbulence phase, and prior-frame
        // baseline transforms/colliders across mid-run dynamic rebuilds so equipping a
        // cosmetic or editing spring settings does not inject a false acceleration kick,
        // double-count root travel, or drop an in-progress swept limb crossing.
        if let snapshot, snapshot.hadActiveLayout {
            referenceState.prevFixed60ExternalVelocity = snapshot.prevFixed60ExternalVelocity
            referenceState.airflowPhase = snapshot.airflowPhase
            let chainCount = referenceState.chainMeta.count
            var restoredApplied = Array(repeating: SIMD3<Float>.zero, count: chainCount)
            var restoredFrame = Array(repeating: SIMD3<Float>.zero, count: chainCount)
            var restoredSeeded = Array(repeating: false, count: chainCount)
            for (rank, meta) in referenceState.chainMeta.enumerated() {
                guard meta.layoutChainIndex < layout.chains.count else { continue }
                let key = layout.chains[meta.layoutChainIndex].chainKey
                if !key.isEmpty, let saved = snapshot.chainsByKey[key] {
                    if let appliedVel = saved.prevAppliedUnrepVelocity {
                        restoredApplied[rank] = appliedVel
                        restoredFrame[rank] = saved.prevFrameUnrepVelocity ?? appliedVel
                        restoredSeeded[rank] = true
                    }
                    if let savedPrevTransform = saved.prevFixed60Transform,
                       rank < referenceState.prevFixed60ChainTransforms.count {
                        referenceState.prevFixed60ChainTransforms[rank] = savedPrevTransform
                    }
                }
            }
            referenceState.prevChainUnrepVelocities = restoredApplied
            referenceState.prevFrameUnrepVelocities = restoredFrame
            referenceState.prevChainUnrepSeeded = restoredSeeded

            let currentIdentities = referenceState.syntheticColliders.map {
                (ObjectIdentifier($0.collider.node), $0.isUpperArm)
            }
            let sameSynthetics = currentIdentities.count == snapshot.prevSyntheticIdentities.count
                && zip(currentIdentities, snapshot.prevSyntheticIdentities).allSatisfy {
                    $0.0 == $1.0 && $0.1 == $1.1
                }
            if sameSynthetics {
                if snapshot.prevFixed60Synthetics.count == referenceState.prevFixed60Synthetics.count {
                    referenceState.prevFixed60Synthetics = snapshot.prevFixed60Synthetics
                }
                if snapshot.previousSyntheticColliders.count == referenceState.previousSyntheticColliders.count {
                    referenceState.previousSyntheticColliders = snapshot.previousSyntheticColliders
                }
            }
        }
    }

    private func ensureReferenceState(
        model: VRMModel,
        buffers: SpringBoneBuffers
    ) {
        let hierarchyRev = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
        if referenceState.builtLayoutGeneration == physicsLayoutGeneration,
           referenceState.builtSpringBoneRevision == model.springBoneRevision,
           referenceState.builtParentHierarchyRevision == hierarchyRev,
           referenceState.builtCollisionAuxRevision == buffers.collisionAuxRevision,
           referenceState.prevTailBuffer != nil,
           referenceState.currTailBuffer != nil {
            return
        }

        guard let layout = resolveReferenceLayout(model: model, buffers: buffers) else { return }

        let springBoneChanged = referenceState.builtSpringBoneRevision != model.springBoneRevision
            || referenceState.builtCollisionAuxRevision != buffers.collisionAuxRevision
        let needsSeed = referenceState.builtLayoutGeneration != physicsLayoutGeneration
            || referenceState.prevTailBuffer == nil
            || referenceState.currTailBuffer == nil
        buildReferenceBuffers(model: model, buffers: buffers, layout: layout)
        if needsSeed {
            seedReferenceTails(model: model, layout: layout, buffers: buffers)
        } else if springBoneChanged {
            buildSyntheticRestLimits(model: model, layout: layout, buffers: buffers, preserving: nil)
        }
    }

    /// The layout reference integration may run against `buffers`. An edit that keeps
    /// every chain's joints is adopted in place; any other edit pauses reference
    /// integration until `rebuildSpringBoneData` reallocates the solver state, so
    /// `activeLayout` never leaves the structure the solver state was populated for.
    private func resolveReferenceLayout(
        model: VRMModel,
        buffers: SpringBoneBuffers
    ) -> ComposedSpringBoneLayout? {
        if referenceState.failedLayoutGeneration == physicsLayoutGeneration,
           referenceState.failedSpringBoneRevision == model.springBoneRevision {
            return nil
        }

        var candidate = activeLayout
        if candidate == nil || referenceState.builtSpringBoneRevision != model.springBoneRevision {
            do {
                candidate = try ComposedSpringBoneLayout.build(model: model)
            } catch {
                vrmLogPhysics("⚠️ [SpringBone] Reference layout rebuild failed: \(error.localizedDescription)")
                referenceState.failedLayoutGeneration = physicsLayoutGeneration
                referenceState.failedSpringBoneRevision = model.springBoneRevision
                return nil
            }
        }

        guard let layout = candidate, layoutMatchesCommittedStructure(layout, buffers: buffers) else {
            recordStructureMismatch(layout: candidate, buffers: buffers, springBoneRevision: model.springBoneRevision)
            return nil
        }
        activeLayout = layout
        referenceState.failedLayoutGeneration = .max
        referenceState.failedSpringBoneRevision = .max
        return layout
    }

    private func recordStructureMismatch(
        layout: ComposedSpringBoneLayout?,
        buffers: SpringBoneBuffers,
        springBoneRevision: UInt64
    ) {
        referenceState.failedLayoutGeneration = physicsLayoutGeneration
        referenceState.failedSpringBoneRevision = springBoneRevision
        referenceState.structureMismatchCount += 1
        referenceState.chainMeta.removeAll(keepingCapacity: true)
        referenceState.levelRanges.removeAll(keepingCapacity: true)
        referenceState.levelHasRingNeighbors.removeAll(keepingCapacity: true)
        vrmLogPhysics(
            "⚠️ [SpringBone] Reference integration paused: the spring setup's joints, chain order or collider " +
            "counts changed (now \(layout?.totalBones ?? 0) bone(s) in \(layout?.chains.count ?? 0) chain(s); " +
            "solver state holds \(buffers.numBones) bone(s) in \(committedLayout?.chains.count ?? 0) chain(s)). " +
            "Call VRMRenderer.commitSpringBoneChanges() or SpringBoneComputeSystem.rebuildSpringBoneData(model:) " +
            "after structural spring-bone edits."
        )
    }

    private func buildReferenceBuffers(
        model: VRMModel,
        buffers: SpringBoneBuffers,
        layout: ComposedSpringBoneLayout
    ) {
        let numBones = buffers.numBones
        guard numBones > 0 else {
            referenceState.clear()
            return
        }

        ensureTargetCaptureCaches(model: model)

        // Step 1: Assign flat bone ranges and index every spring joint node by
        // ObjectIdentifier so we can detect nested/dependent spring chains.
        var jointDescs: [ReferenceJointDescGPU] = []
        jointDescs.reserveCapacity(numBones)
        var jointLimitMeta: [SpringBoneReferenceState.JointLimitMeta] = []
        jointLimitMeta.reserveCapacity(numBones)
        var chainColliderIndices: [UInt32] = []
        var unsortedChains: [(
            layoutChainIndex: Int,
            boneStart: Int,
            boneCount: Int,
            colliderStart: Int,
            colliderCount: Int,
            rootNode: VRMNode?,
            centerNode: VRMNode?,
            syntheticEnabled: Bool,
            foreignEnabled: Bool,
            windScale: Float
        )] = []
        unsortedChains.reserveCapacity(layout.chains.count)

        var nodeToOwner: [ObjectIdentifier: (unsortedIdx: Int, boneIdx: Int)] = [:]
        nodeToOwner.reserveCapacity(numBones)

        var segmentMeta: [SpringBoneReferenceState.SegmentMeta] = []
        var boneCursor = 0
        var traceTailCursor = 0

        for (chainIdx, chain) in layout.chains.enumerated() {
            guard !chain.jointNodes.isEmpty else { continue }
            let unsortedIdx = unsortedChains.count
            let boneStart = boneCursor
            let boneCount = chain.jointNodes.count
            let colliderStart = chainColliderIndices.count
            for colIdx in chain.orderedColliderIndices {
                chainColliderIndices.append(UInt32(colIdx))
            }
            let colliderCount = chain.orderedColliderIndices.count
            let syntheticEnabled = layout.syntheticGroupBit != 0
                && (chain.colliderGroupMask & layout.syntheticGroupBit) != 0

            unsortedChains.append((
                layoutChainIndex: chainIdx,
                boneStart: boneStart,
                boneCount: boneCount,
                colliderStart: colliderStart,
                colliderCount: colliderCount,
                rootNode: chain.jointNodes.first.flatMap { $0 },
                centerNode: chain.centerNode,
                syntheticEnabled: syntheticEnabled,
                foreignEnabled: (chain.colliderGroupMask & layout.foreignGroupBit) != 0,
                windScale: chain.windScale
            ))

            for j in 0..<boneCount {
                let headNode = chain.jointNodes[j]
                let joint = chain.jointSettings[j]

                if let headNode {
                    nodeToOwner[ObjectIdentifier(headNode)] = (unsortedIdx: unsortedIdx, boneIdx: boneCursor)
                }

                let geometry = solverGeometry.joints[boneCursor]
                let initialLocalChildPos = geometry.child
                let childRelativePrefix = geometry.prefix
                let childLen = simd_length(initialLocalChildPos)
                let boneAxis = childLen.isFinite && childLen > 1e-6
                    ? (initialLocalChildPos / childLen)
                    : SIMD3<Float>(0, -1, 0)

                let normalizedGravityDir = simd_length(joint.gravityDir) > 1e-6
                    ? simd_normalize(joint.gravityDir)
                    : SIMD3<Float>(0, -1, 0)

                let clamped = springBoneOverride.apply(
                    stiffness: joint.stiffness,
                    dragForce: joint.dragForce,
                    gravityPower: joint.gravityPower,
                    jointName: headNode?.name
                )

                let initRot = geometry.rotation
                let initT = headNode.map(Self.jointTranslation) ?? .zero
                let initS = geometry.scale
                let initLocalMat = geometry.local

                var traceHeaderIndex: UInt32 = 0
                var traceTailOffset: UInt32 = 0
                if j + 1 < boneCount {
                    traceHeaderIndex = UInt32(segmentMeta.count)
                    traceTailOffset = UInt32(traceTailCursor)
                    segmentMeta.append(SpringBoneReferenceState.SegmentMeta(
                        chainIndex: chainIdx,
                        segmentIndex: j,
                        tailBoneIndex: boneCursor + 1,
                        colliderCount: colliderCount,
                        tailOffset: traceTailCursor
                    ))
                    traceTailCursor += 1 + colliderCount
                }

                let authoredAngle = joint.limit == nil ? joint.angleLimit : 0
                let authoredTipTravel = chain.tipTravelLimit?.lengthFraction ?? 0
                let limit = chainTravelLimits[chainIdx]
                let effectiveAngle = limit?.effectiveAngleLimit(
                    boneLength: 0, authoredAngleLimit: authoredAngle
                ) ?? authoredAngle

                jointLimitMeta.append(SpringBoneReferenceState.JointLimitMeta(
                    layoutChainIndex: chainIdx,
                    authoredAngleLimit: authoredAngle,
                    authoredTipTravelFraction: authoredTipTravel
                ))

                jointDescs.append(ReferenceJointDescGPU(
                    initialLocalRotation: initRot.vector,
                    initialLocalChildPos: initialLocalChildPos,
                    boneAxis: boneAxis,
                    initialTranslation: initT,
                    initialScale: initS,
                    stiffness: clamped.stiffness,
                    dragForce: clamped.dragForce,
                    hitRadius: joint.hitRadius,
                    gravityPower: clamped.gravityPower,
                    gravityDir: normalizedGravityDir,
                    angleLimit: effectiveAngle,
                    traceHeaderIndex: traceHeaderIndex,
                    traceTailOffset: traceTailOffset,
                    maxDisplacement: limit?.maxDisplacementMeters ?? 0,
                    initialLocalMatrix: initLocalMat,
                    childRelativePrefix: childRelativePrefix,
                    limitRotation: joint.limit?.gpuRotation(boneAxis: boneAxis) ?? [0, 0, 0, 1],
                    limitAngles: joint.limit?.gpuAngles ?? .zero,
                    limitType: joint.limit?.gpuType ?? 0,
                    tipTravelFraction: limit == nil ? authoredTipTravel : 0
                ))

                boneCursor += 1
            }
        }

        // Step 2: Detect parent-chain dependencies for nested spring chains and
        // group chains into topological dependency levels (level 0 = independent,
        // level d = depends on a chain at level d - 1).
        let chainCount = unsortedChains.count
        var depChainIndex = [Int?](repeating: nil, count: chainCount)
        var depBoneIndex = [UInt32](repeating: 0xFFFFFFFF, count: chainCount)
        var depIntermediates = [[VRMNode]](repeating: [], count: chainCount)

        for i in 0..<chainCount {
            guard let rootNode = unsortedChains[i].rootNode else { continue }
            var intermediates: [VRMNode] = []
            var cursor = rootNode.parent
            while let ancestor = cursor {
                if let owner = nodeToOwner[ObjectIdentifier(ancestor)], owner.unsortedIdx != i {
                    depChainIndex[i] = owner.unsortedIdx
                    depBoneIndex[i] = UInt32(owner.boneIdx)
                    depIntermediates[i] = intermediates.reversed()
                    break
                }
                intermediates.append(ancestor)
                cursor = ancestor.parent
            }
        }

        // Compute topological depth for each chain with a cycle guard.
        var depths = [Int](repeating: 0, count: chainCount)
        for i in 0..<chainCount {
            var depth = 0
            var cursor = depChainIndex[i]
            var visited = Set<Int>([i])
            while let parentIdx = cursor {
                if visited.contains(parentIdx) {
                    depChainIndex[i] = nil
                    depBoneIndex[i] = 0xFFFFFFFF
                    depIntermediates[i] = []
                    depth = 0
                    break
                }
                visited.insert(parentIdx)
                depth += 1
                cursor = depChainIndex[parentIdx]
            }
            depths[i] = depth
        }

        // Build per-bone dependency levels and sanitize ring-chord links so Pass 2
        // only ever reads neighbor positions written by the same dependency level's Pass 1.
        var boneLevels = [Int](repeating: -1, count: numBones)
        for i in 0..<chainCount {
            let start = unsortedChains[i].boneStart
            let end = min(numBones, start + unsortedChains[i].boneCount)
            for b in start..<end {
                boneLevels[b] = depths[i]
            }
        }

        let auxPtr: UnsafePointer<SpringBoneCollisionAux>? = buffers.collisionAux.map {
            UnsafePointer($0.contents().bindMemory(to: SpringBoneCollisionAux.self, capacity: numBones))
        }
        let numBonesU32 = UInt32(numBones)
        var sanitizedAux = [SpringBoneCollisionAux](repeating: SpringBoneCollisionAux(), count: max(1, numBones))
        if let auxPtr {
            for b in 0..<numBones {
                var aux = auxPtr[b]
                let myLevel = boneLevels[b]
                if aux.ringLeft < numBonesU32 {
                    let nb = Int(aux.ringLeft)
                    if myLevel < 0 || nb >= numBones || boneLevels[nb] != myLevel {
                        aux.ringLeft = SpringBoneSkirtRingDetector.noNeighbor
                    }
                }
                if aux.ringRight < numBonesU32 {
                    let nb = Int(aux.ringRight)
                    if myLevel < 0 || nb >= numBones || boneLevels[nb] != myLevel {
                        aux.ringRight = SpringBoneSkirtRingDetector.noNeighbor
                    }
                }
                sanitizedAux[b] = aux
            }
        }

        let parentChains = Set(depChainIndex.compactMap { $0 })
        let maxDepth = depths.max() ?? 0
        var chainMeta: [SpringBoneReferenceState.ChainMeta] = []
        chainMeta.reserveCapacity(chainCount)
        var levelRanges: [Range<Int>] = []
        var levelHasRingNeighbors: [Bool] = []
        var layoutChainTopologicalRank = [Int](repeating: 0, count: layout.chains.count)

        for level in 0...maxDepth {
            let start = chainMeta.count
            var levelRing = false
            for i in 0..<chainCount where depths[i] == level {
                let raw = unsortedChains[i]
                let rank = chainMeta.count
                if raw.layoutChainIndex < layoutChainTopologicalRank.count {
                    layoutChainTopologicalRank[raw.layoutChainIndex] = rank
                }
                var enhancedFlags: UInt32 = raw.syntheticEnabled ? (1 << 0) : 0
                if raw.foreignEnabled { enhancedFlags |= 1 << 2 }
                if raw.syntheticEnabled || raw.foreignEnabled {
                    let end = min(numBones, raw.boneStart + raw.boneCount)
                    if raw.boneStart + 1 < end {
                        for b in (raw.boneStart + 1)..<end {
                            let aux = sanitizedAux[b]
                            if aux.ringLeft < numBonesU32 || aux.ringRight < numBonesU32 {
                                enhancedFlags |= 1 << 1
                                levelRing = true
                                break
                            }
                        }
                    }
                }
                chainMeta.append(SpringBoneReferenceState.ChainMeta(
                    layoutChainIndex: raw.layoutChainIndex,
                    boneStart: raw.boneStart,
                    boneCount: raw.boneCount,
                    colliderStart: raw.colliderStart,
                    colliderCount: raw.colliderCount,
                    rootNode: raw.rootNode,
                    centerNode: raw.centerNode,
                    parentLayoutIndex: depChainIndex[i].map { unsortedChains[$0].layoutChainIndex },
                    hasDependents: parentChains.contains(i),
                    parentDepBoneIndex: depBoneIndex[i],
                    parentDepIntermediates: depIntermediates[i],
                    enhancedFlags: enhancedFlags,
                    windScale: raw.windScale
                ))
            }
            if chainMeta.count > start {
                levelRanges.append(start..<chainMeta.count)
                levelHasRingNeighbors.append(levelRing)
            }
        }

        // Partition synthetic colliders spheres-first then capsules in stable
        // resolution ordering while preserving relative slot order within each group.
        var orderedSynthetics: [ComposedCollider] = []
        orderedSynthetics.reserveCapacity(layout.syntheticColliders.count)
        for collider in layout.syntheticColliders {
            switch collider.shape {
            case .sphere, .insideSphere:
                orderedSynthetics.append(collider)
            default:
                break
            }
        }
        for collider in layout.syntheticColliders {
            switch collider.shape {
            case .capsule, .insideCapsule:
                orderedSynthetics.append(collider)
            default:
                break
            }
        }

        // Step 3: Allocate GPU buffers (per-frame-slot for outputs; per-frame ×
        // per-substep for inputs so multi-substep `.vrm1Fixed60` frames never race).
        let frames = SpringBoneBuffers.maxBufferedFrames
        let inputSlots = frames * Self.residentTicksPerFrame
        let posBytes = MemoryLayout<SIMD3<Float>>.stride * numBones
        let outRotationsStride = Self.refAlignedStride(MemoryLayout<SIMD4<Float>>.stride * numBones)
        let outTailSnapshotStride = Self.refAlignedStride(MemoryLayout<SIMD3<Float>>.stride * numBones * 4)
        let jointWorldMatricesStride = Self.refAlignedStride(MemoryLayout<float4x4>.stride * numBones)
        let jointBytes = MemoryLayout<ReferenceJointDescGPU>.stride * max(1, jointDescs.count)
        let colIdxBytes = MemoryLayout<UInt32>.stride * max(1, chainColliderIndices.count)

        let chainDescsStride = Self.refAlignedStride(MemoryLayout<ReferenceChainDescGPU>.stride * max(1, chainMeta.count))
        let collidersStride = Self.refAlignedStride(MemoryLayout<ReferenceColliderGPU>.stride * max(1, layout.authoredColliders.count))
        let stepParamsStride = Self.refAlignedStride(MemoryLayout<ReferenceStepParamsGPU>.stride)
        let enhancedParamsStride = Self.refAlignedStride(MemoryLayout<ReferenceEnhancedParamsGPU>.stride)
        let protectionSlots = orderedSynthetics.count + Self.crowdSphereSlots + Self.crowdCapsuleSlots
            + VRMConstants.Physics.externalColliderSphereSlots + VRMConstants.Physics.externalColliderCapsuleSlots
        let syntheticCollidersStride = Self.refAlignedStride(
            MemoryLayout<ReferenceSyntheticColliderGPU>.stride * protectionSlots
        )

        if referenceState.prevTailBuffer?.length != posBytes {
            referenceState.prevTailBuffer = device.makeBuffer(length: posBytes, options: [.storageModeShared])
            referenceState.prevTailBuffer?.label = "SpringBone RefPrevTail"
        }
        if referenceState.currTailBuffer?.length != posBytes {
            referenceState.currTailBuffer = device.makeBuffer(length: posBytes, options: [.storageModeShared])
            referenceState.currTailBuffer?.label = "SpringBone RefCurrTail"
        }

        referenceState.outRotationsStride = outRotationsStride
        if referenceState.outRotationsBuffer?.length != outRotationsStride * (frames + 1) {
            referenceState.outRotationsBuffer = device.makeBuffer(length: outRotationsStride * (frames + 1), options: [.storageModeShared])
            referenceState.outRotationsBuffer?.label = "SpringBone RefOutRotations"
        }

        referenceState.outTailSnapshotStride = outTailSnapshotStride
        if referenceState.outTailSnapshotBuffer?.length != outTailSnapshotStride * frames {
            referenceState.outTailSnapshotBuffer = device.makeBuffer(length: outTailSnapshotStride * frames, options: [.storageModeShared])
            referenceState.outTailSnapshotBuffer?.label = "SpringBone RefOutTailSnapshot"
        }

        referenceState.jointWorldMatricesStride = jointWorldMatricesStride
        if referenceState.jointWorldMatricesBuffer?.length != jointWorldMatricesStride * frames {
            referenceState.jointWorldMatricesBuffer = device.makeBuffer(length: jointWorldMatricesStride * frames, options: [.storageModeShared])
            referenceState.jointWorldMatricesBuffer?.label = "SpringBone RefJointWorldMatrices"
        }

        referenceState.baseJointDescs = jointDescs
        referenceState.jointLimitMeta = jointLimitMeta
        referenceState.builtTravelLimitsRevision = travelLimitsRevision
        referenceState.jointDescsBuffer = device.makeBuffer(
            bytes: jointDescs,
            length: jointBytes,
            options: [.storageModeShared]
        )
        referenceState.jointDescsBuffer?.label = "SpringBone RefJointDescs"

        if chainColliderIndices.isEmpty {
            var zero: UInt32 = 0
            referenceState.chainColliderIndicesBuffer = device.makeBuffer(
                bytes: &zero,
                length: MemoryLayout<UInt32>.stride,
                options: [.storageModeShared]
            )
        } else {
            referenceState.chainColliderIndicesBuffer = device.makeBuffer(
                bytes: chainColliderIndices,
                length: colIdxBytes,
                options: [.storageModeShared]
            )
        }
        referenceState.chainColliderIndicesBuffer?.label = "SpringBone RefChainColliderIndices"

        let refAuxBytes = MemoryLayout<SpringBoneCollisionAux>.stride * sanitizedAux.count
        referenceState.collisionAuxBuffer = device.makeBuffer(
            bytes: sanitizedAux,
            length: refAuxBytes,
            options: [.storageModeShared]
        )
        referenceState.collisionAuxBuffer?.label = "SpringBone RefCollisionAux"

        referenceState.chainDescsStride = chainDescsStride
        referenceState.collidersStride = collidersStride
        referenceState.stepParamsStride = stepParamsStride
        referenceState.enhancedParamsStride = enhancedParamsStride
        referenceState.syntheticCollidersStride = syntheticCollidersStride

        referenceState.chainDescsBuffer = device.makeBuffer(
            length: chainDescsStride * inputSlots,
            options: [.storageModeShared]
        )
        referenceState.chainDescsBuffer?.label = "SpringBone RefChainDescs"

        referenceState.collidersBuffer = device.makeBuffer(
            length: collidersStride * inputSlots,
            options: [.storageModeShared]
        )
        referenceState.collidersBuffer?.label = "SpringBone RefColliders"

        referenceState.stepParamsBuffer = device.makeBuffer(
            length: stepParamsStride * inputSlots,
            options: [.storageModeShared]
        )
        referenceState.stepParamsBuffer?.label = "SpringBone RefStepParams"

        referenceState.enhancedParamsBuffer = device.makeBuffer(
            length: enhancedParamsStride * inputSlots,
            options: [.storageModeShared]
        )
        referenceState.enhancedParamsBuffer?.label = "SpringBone RefEnhancedParams"

        referenceState.syntheticCollidersBuffer = device.makeBuffer(
            length: syntheticCollidersStride * inputSlots,
            options: [.storageModeShared]
        )
        referenceState.syntheticCollidersBuffer?.label = "SpringBone RefSyntheticColliders"

        referenceState.chainMeta = chainMeta
        referenceState.levelRanges = levelRanges
        referenceState.levelHasRingNeighbors = levelHasRingNeighbors
        referenceState.layoutChainTopologicalRank = layoutChainTopologicalRank
        referenceState.authoredColliders = layout.authoredColliders
        if referenceState.syntheticColliders.count != orderedSynthetics.count {
            referenceState.previousSyntheticColliders.removeAll(keepingCapacity: true)
        }
        let leftArm = model.humanoid?.getBoneNode(.leftUpperArm)
        let rightArm = model.humanoid?.getBoneNode(.rightUpperArm)
        referenceState.syntheticColliders = orderedSynthetics.map {
            ($0, $0.node.index == leftArm || $0.node.index == rightArm)
        }
        referenceState.syntheticColliderMeta = orderedSynthetics.map { col in
            let shape: VRMSpringBoneBodyContactTrace.ColliderShape
            let radius: Float
            switch col.shape {
            case .sphere(_, let r): shape = .sphere; radius = r
            case .insideSphere(_, let r): shape = .insideSphere; radius = r
            case .capsule(_, let r, _): shape = .capsule; radius = r
            case .insideCapsule(_, let r, _): shape = .insideCapsule; radius = r
            case .plane: shape = .plane; radius = 0
            }
            return SpringBoneReferenceState.SyntheticColliderMeta(
                nodeName: col.node.name,
                shape: shape,
                radius: radius
            )
        }
        referenceState.chainNames = layout.chains.map(\.name)
        referenceState.chainSourceIsHost = layout.chains.map(\.sourceIsHost)
        referenceState.segmentMeta = segmentMeta
        referenceState.totalTraceTailEntries = traceTailCursor
        ensureReferenceTraceBuffers(fullSize: captureReferenceTrace)

        referenceState.builtLayoutGeneration = physicsLayoutGeneration
        referenceState.builtSpringBoneRevision = model.springBoneRevision
        referenceState.builtParentHierarchyRevision = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
        referenceState.builtCollisionAuxRevision = buffers.collisionAuxRevision
    }

    private static func traceContactOffset(headerCount: Int) -> Int {
        refAlignedStride(MemoryLayout<ReferenceSegmentTraceHeaderGPU>.stride * headerCount)
    }

    private func ensureReferenceTraceBuffers(fullSize: Bool) {
        let frames = SpringBoneBuffers.maxBufferedFrames
        let requiredHeaders = fullSize ? max(1, referenceState.segmentMeta.count) : 1
        let requiredTails = fullSize ? max(1, referenceState.totalTraceTailEntries) : 1
        // Each segment owns a slice after the headers, with at most one endpoint
        // projection per generated collider. No contact storage when tracing is off.
        let contactCount = fullSize ? requiredHeaders * referenceState.syntheticColliders.count : 0
        let headerStride = Self.refAlignedStride(
            Self.traceContactOffset(headerCount: requiredHeaders)
                + MemoryLayout<ReferenceBodyContactTraceGPU>.stride * contactCount
        )
        let tailStride = Self.refAlignedStride(MemoryLayout<SIMD3<Float>>.stride * requiredTails)
        let totalHeaderBytes = headerStride * frames
        let totalTailBytes = tailStride * frames

        if (referenceState.traceHeadersBuffer?.length ?? 0) != totalHeaderBytes ||
           referenceState.traceHeadersStride != headerStride {
            referenceState.traceHeadersStride = headerStride
            referenceState.traceHeadersBuffer = device.makeBuffer(length: totalHeaderBytes, options: [.storageModeShared])
            referenceState.traceHeadersBuffer?.label = "SpringBone RefTraceHeaders"
            if let buf = referenceState.traceHeadersBuffer {
                memset(buf.contents(), 0, totalHeaderBytes)
            }
        }
        if (referenceState.traceTailsBuffer?.length ?? 0) != totalTailBytes ||
           referenceState.traceTailsStride != tailStride {
            referenceState.traceTailsStride = tailStride
            referenceState.traceTailsBuffer = device.makeBuffer(length: totalTailBytes, options: [.storageModeShared])
            referenceState.traceTailsBuffer?.label = "SpringBone RefTraceTails"
            if let buf = referenceState.traceTailsBuffer {
                memset(buf.contents(), 0, totalTailBytes)
            }
        }
    }

    /// Gives the CPU new tail and per-frame buffers to seed, so a frame still running
    /// on the GPU (or a warmup on another queue) keeps the ones it was encoded with.
    private func replaceReferenceStateBuffers(numBones: Int) {
        let frames = SpringBoneBuffers.maxBufferedFrames
        func makeBuffer(length: Int, label: String) -> MTLBuffer? {
            guard length > 0 else { return nil }
            let buffer = device.makeBuffer(length: length, options: [.storageModeShared])
            buffer?.label = label
            return buffer
        }
        let posBytes = MemoryLayout<SIMD3<Float>>.stride * numBones
        referenceState.prevTailBuffer = makeBuffer(length: posBytes, label: "SpringBone RefPrevTail")
        referenceState.currTailBuffer = makeBuffer(length: posBytes, label: "SpringBone RefCurrTail")
        referenceState.outRotationsBuffer = makeBuffer(
            length: referenceState.outRotationsStride * (frames + 1), label: "SpringBone RefOutRotations")
        referenceState.outTailSnapshotBuffer = makeBuffer(
            length: referenceState.outTailSnapshotStride * frames, label: "SpringBone RefOutTailSnapshot")
        referenceState.jointWorldMatricesBuffer = makeBuffer(
            length: referenceState.jointWorldMatricesStride * frames, label: "SpringBone RefJointWorldMatrices")
        referenceState.traceHeadersBuffer = nil
        referenceState.traceTailsBuffer = nil
        referenceState.previousSyntheticColliders.removeAll(keepingCapacity: true)
        referenceState.fixed60TimeAccumulator = 0
        referenceState.clearFixed60InterpolationHistory()
        ensureReferenceTraceBuffers(fullSize: captureReferenceTrace)
    }

    private func seedReferenceTails(
        model: VRMModel,
        layout: ComposedSpringBoneLayout,
        buffers: SpringBoneBuffers,
        preserveRestLimits: Bool = false
    ) {
        let numBones = buffers.numBones
        guard numBones > 0 else { return }

        replaceReferenceStateBuffers(numBones: numBones)
        if !preserveRestLimits
            && (referenceState.restPoseNodes.isEmpty
                || referenceState.restPoseModelID != ObjectIdentifier(model)) {
            captureRestPoseSkeleton(model: model)
        }
        if !preserveRestLimits
            || referenceState.syntheticRestLimitsCount != referenceState.syntheticColliders.count
            || referenceState.syntheticRestLimitsBuffer == nil {
            buildSyntheticRestLimits(model: model, layout: layout, buffers: buffers, preserving: nil)
        }

        guard let prevTailBuf = referenceState.prevTailBuffer,
              let currTailBuf = referenceState.currTailBuffer,
              let outRotBuf = referenceState.outRotationsBuffer else {
            return
        }

        let prevTailPtr = prevTailBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        let currTailPtr = currTailBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        let outRotPtr = outRotBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: numBones)
        buffers.replacePositionBuffers()
        let posPrevPtr = buffers.bonePosPrev?.contents().assumingMemoryBound(to: SIMD3<Float>.self)
        let posCurrPtr = buffers.bonePosCurr?.contents().assumingMemoryBound(to: SIMD3<Float>.self)

        var boneIdx = 0
        for chain in layout.chains {
            let worldToCenter: float4x4 = chain.centerNode?.worldMatrix.inverse ?? matrix_identity_float4x4
            for jointNode in chain.jointNodes {
                guard boneIdx < numBones else { break }
                let worldPos = jointNode?.worldPosition ?? .zero
                let centerPos4 = worldToCenter * SIMD4<Float>(worldPos, 1.0)
                let centerPos = SIMD3<Float>(centerPos4.x, centerPos4.y, centerPos4.z)
                prevTailPtr[boneIdx] = centerPos
                currTailPtr[boneIdx] = centerPos
                posPrevPtr?[boneIdx] = worldPos
                posCurrPtr?[boneIdx] = worldPos
                let rot = jointNode?.rotation ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                outRotPtr[boneIdx] = rot.vector
                boneIdx += 1
            }
        }

        outRotBuf.contents().advanced(by: referenceState.outRotationsStride * SpringBoneBuffers.maxBufferedFrames)
            .copyMemory(from: outRotPtr, byteCount: numBones * MemoryLayout<SIMD4<Float>>.stride)

        snapshotLock.lock()
        stateResetGeneration &+= 1
        latestPositionsSnapshot.removeAll(keepingCapacity: true)
        latestPrevPositionsSnapshot.removeAll(keepingCapacity: true)
        referenceState.latestRefCurrTailsSnapshot.removeAll(keepingCapacity: true)
        referenceState.latestRefPrevTailsSnapshot.removeAll(keepingCapacity: true)
        referenceState.latestRotationsSnapshot.removeAll(keepingCapacity: true)
        referenceState.latestTraceSnapshot.removeAll(keepingCapacity: true)
        latestCompletedFrame = 0
        lastAppliedFrame = 0
        invalidateSolverSnapshotLocked()
        snapshotLock.unlock()
        captureFixed60BaselineTransforms()
    }

    private static func pointToColliderDistance(_ point: SIMD3<Float>, collider: ReferenceSyntheticColliderGPU) -> Float {
        if collider.shapeType == 2 {
            let ab = collider.p1 - collider.p0
            let lenSq = simd_length_squared(ab)
            let t = lenSq > 1e-12 ? simd_clamp(simd_dot(point - collider.p0, ab) / lenSq, 0, 1) : 0
            return simd_distance(point, collider.p0 + ab * t)
        }
        return simd_distance(point, collider.p0)
    }

    private static func authoredColliderClearance(
        _ point: SIMD3<Float>,
        hitRadius: Float,
        collider: ReferenceColliderGPU
    ) -> Float {
        switch collider.shapeType {
        case 0:
            return simd_distance(point, collider.p0) - collider.radius - hitRadius
        case 1:
            return collider.radius - hitRadius - simd_distance(point, collider.p0)
        case 2:
            let ab = collider.p1 - collider.p0
            let lenSq = simd_length_squared(ab)
            let t = lenSq > 1e-12 ? simd_clamp(simd_dot(point - collider.p0, ab) / lenSq, 0, 1) : 0
            return simd_distance(point, collider.p0 + ab * t) - collider.radius - hitRadius
        case 3:
            let ab = collider.p1 - collider.p0
            let lenSq = simd_length_squared(ab)
            let t = lenSq > 1e-12 ? simd_clamp(simd_dot(point - collider.p0, ab) / lenSq, 0, 1) : 0
            return collider.radius - hitRadius - simd_distance(point, collider.p0 + ab * t)
        default:
            return simd_dot(point - collider.p0, collider.p1) - hitRadius
        }
    }

    private static func authoredRegionNodeIDs(for node: VRMNode, model: VRMModel) -> Set<ObjectIdentifier> {
        var region = Set([ObjectIdentifier(node)])
        guard let humanoid = model.humanoid else { return region }
        if let leftArmIdx = humanoid.getBoneNode(.leftUpperArm),
           leftArmIdx < model.nodes.count,
           model.nodes[leftArmIdx] === node,
           let s = humanoid.getBoneNode(.leftShoulder), s < model.nodes.count {
            region.insert(ObjectIdentifier(model.nodes[s]))
        } else if let rightArmIdx = humanoid.getBoneNode(.rightUpperArm),
                  rightArmIdx < model.nodes.count,
                  model.nodes[rightArmIdx] === node,
                  let s = humanoid.getBoneNode(.rightShoulder), s < model.nodes.count {
            region.insert(ObjectIdentifier(model.nodes[s]))
        } else if let spineIdx = humanoid.getBoneNode(.spine),
                  spineIdx < model.nodes.count,
                  model.nodes[spineIdx] === node {
            if let c = humanoid.getBoneNode(.chest), c < model.nodes.count {
                region.insert(ObjectIdentifier(model.nodes[c]))
            }
            if let u = humanoid.getBoneNode(.upperChest), u < model.nodes.count {
                region.insert(ObjectIdentifier(model.nodes[u]))
            }
        }
        return region
    }

    private static func collidersOverlapSpatially(
        _ authored: ReferenceColliderGPU,
        _ synthetic: ReferenceSyntheticColliderGPU
    ) -> Bool {
        let coreDist: Float
        switch (authored.shapeType, synthetic.shapeType) {
        case (0, 0):
            coreDist = simd_distance(authored.p0, synthetic.p0)
        case (0, 2):
            coreDist = Self.pointToColliderDistance(authored.p0, collider: synthetic)
        case (2, 0):
            let ab = authored.p1 - authored.p0
            let lenSq = simd_length_squared(ab)
            let t = lenSq > 1e-12 ? simd_clamp(simd_dot(synthetic.p0 - authored.p0, ab) / lenSq, 0, 1) : 0
            coreDist = simd_distance(synthetic.p0, authored.p0 + ab * t)
        case (2, 2):
            coreDist = CrowdContactClamp.segmentDistance(authored.p0, authored.p1, synthetic.p0, synthetic.p1)
        default:
            return false
        }
        return coreDist <= authored.radius + synthetic.radius + 1e-4
    }

    private func captureRestPoseSkeleton(model: VRMModel) {
        var captured: [ObjectIdentifier: SpringBoneReferenceState.RestPoseNodeSnapshot] = [:]
        captured.reserveCapacity(model.nodes.count)
        for node in model.nodes {
            captured[ObjectIdentifier(node)] = SpringBoneReferenceState.RestPoseNodeSnapshot(
                worldMatrix: node.worldMatrix,
                translation: node.translation,
                scale: node.scale
            )
        }
        referenceState.restPoseNodes = captured
        referenceState.restPoseModelID = ObjectIdentifier(model)
    }

    private func restWorldMatrix(for node: VRMNode) -> float4x4 {
        let nodeID = ObjectIdentifier(node)
        if let snap = referenceState.restPoseNodes[nodeID] {
            return snap.worldMatrix
        }
        // Walk up the parent chain until we reach a captured host rest-pose node
        // (anchoring newly attached cosmetics into the exact rest-pose body frame)
        // or the scene root (falling back to the immutable authored bind pose).
        var chain: [VRMNode] = []
        var cursor: VRMNode? = node
        var visited = Set<ObjectIdentifier>()
        var baseWorld = matrix_identity_float4x4
        while let current = cursor {
            let id = ObjectIdentifier(current)
            if let snap = referenceState.restPoseNodes[id] {
                baseWorld = snap.worldMatrix
                break
            }
            guard visited.insert(id).inserted else { break }
            chain.append(current)
            cursor = current.parent
        }
        var world = baseWorld
        for item in chain.reversed() {
            world = simd_mul(world, VRMSkeletonRemapper.trsMatrix(
                translation: item.initialTranslation,
                rotation: item.initialRotation,
                scale: item.initialScale
            ))
        }
        return world
    }

    private func computeChainRestWorldPositions(
        chain: ComposedSpringChain,
        boneStart: Int
    ) -> [SIMD3<Float>] {
        let count = chain.jointNodes.count
        guard count > 0 else { return [] }
        let descs = referenceState.baseJointDescs
        guard boneStart + count <= descs.count,
              let rootNode = chain.jointNodes[0] else {
            return chain.jointNodes.map { node in
                guard let node else { return .zero }
                let wm = restWorldMatrix(for: node)
                return SIMD3<Float>(wm.columns.3.x, wm.columns.3.y, wm.columns.3.z)
            }
        }
        var positions = [SIMD3<Float>](repeating: .zero, count: count)
        var parentWorld = rootNode.parent.map { restWorldMatrix(for: $0) } ?? matrix_identity_float4x4
        let rootSnap = referenceState.restPoseNodes[ObjectIdentifier(rootNode)]
        let rootT = rootSnap?.translation ?? rootNode.initialTranslation
        let rootS = rootSnap?.scale ?? rootNode.initialScale
        for j in 0..<count {
            let b = boneStart + j
            let desc = descs[b]
            let localInit: float4x4
            if j == 0 {
                let q = simd_quatf(vector: desc.initialLocalRotation)
                localInit = Self.composeAffineTRS(
                    translation: rootT,
                    rotation: q,
                    scale: rootS
                )
            } else {
                localInit = desc.initialLocalMatrix
            }
            let worldM = parentWorld * localInit
            positions[j] = SIMD3<Float>(worldM.columns.3.x, worldM.columns.3.y, worldM.columns.3.z)
            parentWorld = worldM * desc.childRelativePrefix
        }
        return positions
    }

    private static func hashQuantizedVector(_ v: SIMD3<Float>, into hasher: inout Hasher) {
        func quantize(_ value: Float) -> Int64 {
            guard value.isFinite else { return Int64.min }
            let clamped = max(-1.0e5, min(1.0e5, Double(value)))
            return Int64((clamped * 10_000.0).rounded())
        }
        hasher.combine(quantize(v.x))
        hasher.combine(quantize(v.y))
        hasher.combine(quantize(v.z))
    }

    private static func restLimitsSignature(
        chain: ComposedSpringChain,
        boneStart: Int,
        restPositions: [SIMD3<Float>],
        auxPtr: UnsafePointer<SpringBoneCollisionAux>?,
        layout: ComposedSpringBoneLayout,
        restAuthored: [ReferenceColliderGPU],
        restSynthetics: [ReferenceSyntheticColliderGPU],
        syntheticColliders: [(collider: ComposedCollider, isUpperArm: Bool)]
    ) -> UInt64 {
        var hasher = Hasher()
        hasher.combine(chain.jointNodes.count)
        // Quantize all chain rest-space positions at 0.1 mm (with finite/range clamping) so
        // live animation never churns the cache while attachment transform edits
        // (`updateTransform(for:translation:rotation:scale:)`) and bind-pose edits invalidate it.
        for pos in restPositions {
            hashQuantizedVector(pos, into: &hasher)
        }
        for (j, setting) in chain.jointSettings.enumerated() {
            hasher.combine(setting.hitRadius.bitPattern)
            if let auxPtr {
                let aux = auxPtr[boneStart + j]
                hasher.combine(aux.syntheticRadius.bitPattern)
                hasher.combine(aux.flags)
            }
        }
        hasher.combine(chain.orderedColliderIndices.count)
        for colIdx in chain.orderedColliderIndices {
            guard colIdx < layout.authoredColliders.count, colIdx < restAuthored.count else { continue }
            hasher.combine(ObjectIdentifier(layout.authoredColliders[colIdx].node))
            let c = restAuthored[colIdx]
            hasher.combine(c.shapeType)
            hasher.combine(c.radius.bitPattern)
            switch layout.authoredColliders[colIdx].shape {
            case .sphere(let off, let r), .insideSphere(let off, let r):
                hasher.combine(off.x.bitPattern); hasher.combine(off.y.bitPattern); hasher.combine(off.z.bitPattern)
                hasher.combine(r.bitPattern)
            case .capsule(let off, let r, let tail), .insideCapsule(let off, let r, let tail):
                hasher.combine(off.x.bitPattern); hasher.combine(off.y.bitPattern); hasher.combine(off.z.bitPattern)
                hasher.combine(tail.x.bitPattern); hasher.combine(tail.y.bitPattern); hasher.combine(tail.z.bitPattern)
                hasher.combine(r.bitPattern)
            case .plane(let off, let n):
                hasher.combine(off.x.bitPattern); hasher.combine(off.y.bitPattern); hasher.combine(off.z.bitPattern)
                hasher.combine(n.x.bitPattern); hasher.combine(n.y.bitPattern); hasher.combine(n.z.bitPattern)
            }
        }
        hasher.combine(restSynthetics.count)
        for (si, col) in restSynthetics.enumerated() {
            hasher.combine(col.shapeType)
            hasher.combine(col.radius.bitPattern)
            hashQuantizedVector(col.p0, into: &hasher)
            hashQuantizedVector(col.p1, into: &hasher)
            if si < syntheticColliders.count {
                hasher.combine(ObjectIdentifier(syntheticColliders[si].collider.node))
                hasher.combine(syntheticColliders[si].isUpperArm)
            }
        }
        return UInt64(bitPattern: Int64(hasher.finalize()))
    }

    /// Computes per-(bone, syntheticCollider) `(effectiveRadius, sweepCore)` caps at
    /// the captured rest body pose so fitted hair or cloth locks that already clear the
    /// body surface are not shoved outward on frame 1 while preserving swept limb
    /// protection during movement — including when springs are edited or cosmetics are
    /// equipped mid-animation. Uncapped pairs store sentinel `(-1, -1)` so the GPU
    /// evaluates live radii directly.
    private func buildSyntheticRestLimits(
        model: VRMModel,
        layout: ComposedSpringBoneLayout,
        buffers: SpringBoneBuffers,
        preserving snapshot: DynamicRebuildSnapshot?
    ) {
        let numBones = buffers.numBones
        let numSynth = referenceState.syntheticColliders.count
        guard numBones > 0, numSynth > 0 else {
            var sentinel = SIMD2<Float>(-1, -1)
            referenceState.syntheticRestLimitsBuffer = device.makeBuffer(
                bytes: &sentinel,
                length: MemoryLayout<SIMD2<Float>>.stride,
                options: [.storageModeShared]
            )
            referenceState.syntheticRestLimitsBuffer?.label = "SpringBone RefSyntheticRestLimits"
            referenceState.syntheticRestLimitsCount = 0
            referenceState.chainRestLimitsSignatures.removeAll(keepingCapacity: true)
            return
        }

        let restSynthetics = sampleSyntheticReferenceColliders { self.restWorldMatrix(for: $0) }
        let restAuthored = sampleAuthoredReferenceColliders { self.restWorldMatrix(for: $0) }
        let auxPtr: UnsafePointer<SpringBoneCollisionAux>? = referenceState.collisionAuxBuffer.map {
            UnsafePointer($0.contents().bindMemory(to: SpringBoneCollisionAux.self, capacity: numBones))
        }
        let synthRegions = referenceState.syntheticColliders.map {
            Self.authoredRegionNodeIDs(for: $0.collider.node, model: model)
        }

        // Fail-safe sentinel: (-1, -1) tells the shader to evaluate live nominal radii.
        var table = [SIMD2<Float>](repeating: SIMD2<Float>(-1, -1), count: numBones * numSynth)
        var signatures = [UInt64](repeating: 0, count: layout.chains.count)
        var boneCursor = 0

        for (chainIdx, chain) in layout.chains.enumerated() {
            let count = chain.jointNodes.count
            guard count > 0 else { continue }
            guard boneCursor + count <= numBones else { break }

            let restPositions = computeChainRestWorldPositions(chain: chain, boneStart: boneCursor)
            let sig = Self.restLimitsSignature(
                chain: chain,
                boneStart: boneCursor,
                restPositions: restPositions,
                auxPtr: auxPtr,
                layout: layout,
                restAuthored: restAuthored,
                restSynthetics: restSynthetics,
                syntheticColliders: referenceState.syntheticColliders
            )
            signatures[chainIdx] = sig

            if let saved = snapshot?.chainsByKey[chain.chainKey],
               !chain.chainKey.isEmpty,
               saved.hasSameDynamics(as: chain),
               saved.restLimitsSignature == sig,
               saved.restLimitsSynthCount == numSynth,
               let savedLimits = saved.restLimits,
               savedLimits.count == count * numSynth {
                let dstBase = boneCursor * numSynth
                for k in 0..<savedLimits.count {
                    table[dstBase + k] = savedLimits[k]
                }
                boneCursor += count
                continue
            }

            let authoredIndices = chain.orderedColliderIndices

            // Determine per-synthetic-collider whether this chain authors spatially
            // overlapping outside colliders for that body region and whether the entire
            // chain clears their solid surfaces at rest.
            var chainHasRegionAuthored = [Bool](repeating: false, count: numSynth)
            var chainClearsRegionSolid = [Bool](repeating: true, count: numSynth)
            var chainMaxAuthoredR = [Float](repeating: 0, count: numSynth)
            var regionAuthoredIndices = [[Int]](repeating: [], count: numSynth)
            for si in 0..<numSynth {
                let col = restSynthetics[si]
                guard col.shapeType == 0 || col.shapeType == 2 else { continue }
                let region = synthRegions[si]
                var indices: [Int] = []
                var allSolidClear = true
                var maxR: Float = 0
                for colIdx in authoredIndices {
                    guard colIdx < layout.authoredColliders.count,
                          colIdx < restAuthored.count else { continue }
                    let aNodeID = ObjectIdentifier(layout.authoredColliders[colIdx].node)
                    guard region.contains(aNodeID) else { continue }
                    let aCol = restAuthored[colIdx]
                    guard aCol.shapeType == 0 || aCol.shapeType == 2 else { continue }
                    guard Self.collidersOverlapSpatially(aCol, col) else { continue }
                    indices.append(colIdx)
                    maxR = max(maxR, aCol.radius)
                    if allSolidClear {
                        for j in 1..<count {
                            let tailPos = restPositions[j]
                            if Self.authoredColliderClearance(tailPos, hitRadius: 0, collider: aCol) < -1e-4 {
                                allSolidClear = false
                                break
                            }
                        }
                    }
                }
                chainHasRegionAuthored[si] = !indices.isEmpty
                chainClearsRegionSolid[si] = allSolidClear
                chainMaxAuthoredR[si] = maxR
                regionAuthoredIndices[si] = indices
            }

            for j in 1..<count {
                let b = boneCursor + j
                let rowBase = b * numSynth
                let headPos = restPositions[j - 1]
                let tailPos = restPositions[j]
                let joint = chain.jointSettings[j - 1]
                let aux = auxPtr?[b] ?? SpringBoneCollisionAux()
                let nominalHit = max(joint.hitRadius, aux.syntheticRadius)
                let headAttached = (aux.flags & SpringBoneCollisionAux.headAttached) != 0
                let hasSegContact = (aux.flags & SpringBoneCollisionAux.segmentContact) != 0

                for si in 0..<numSynth {
                    let col = restSynthetics[si]
                    guard col.shapeType == 0 || col.shapeType == 2 else { continue }
                    let nominalR = col.radius + nominalHit
                    var effectiveR = nominalR
                    var sweepCore = col.radius

                    let dTail = Self.pointToColliderDistance(tailPos, collider: col)
                    let hasRegionAuthored = chainHasRegionAuthored[si]
                    var allowRestLimit = chainClearsRegionSolid[si]
                    if allowRestLimit {
                        for colIdx in regionAuthoredIndices[si] {
                            if Self.authoredColliderClearance(tailPos, hitRadius: joint.hitRadius, collider: restAuthored[colIdx]) < -1e-4 {
                                allowRestLimit = false
                                break
                            }
                        }
                    }
                    let maxAuthoredR = chainMaxAuthoredR[si]

                    if dTail >= nominalR {
                        effectiveR = nominalR
                        sweepCore = col.radius
                    } else if dTail >= col.radius && allowRestLimit {
                        effectiveR = dTail
                        sweepCore = col.radius
                    } else if hasRegionAuthored && allowRestLimit {
                        let safetyFloor = max(maxAuthoredR, 0.5 * col.radius)
                        effectiveR = min(nominalR, max(safetyFloor, dTail))
                        sweepCore = min(col.radius, effectiveR)
                    }

                    if (headAttached && col.shapeType == 2 && referenceState.syntheticColliders[si].isUpperArm) || hasSegContact {
                        let dSpan = col.shapeType == 2
                            ? CrowdContactClamp.segmentDistance(headPos, tailPos, col.p0, col.p1)
                            : CrowdContactClamp.segmentDistance(headPos, tailPos, col.p0, col.p0)
                        if dSpan < sweepCore && hasRegionAuthored && allowRestLimit {
                            let safetyFloor = max(maxAuthoredR, 0.5 * col.radius)
                            let cappedSpan = max(safetyFloor, dSpan)
                            sweepCore = min(sweepCore, cappedSpan)
                            if hasSegContact {
                                effectiveR = min(effectiveR, cappedSpan)
                            }
                        } else if dSpan >= col.radius && dSpan < effectiveR && allowRestLimit && hasSegContact {
                            effectiveR = min(effectiveR, dSpan)
                        }
                    }

                    // Store an entry only when this pair is actually capped; uncapped pairs
                    // remain at sentinel (-1, -1) so live GPU radii apply automatically.
                    if effectiveR < nominalR - 1e-5 || sweepCore < col.radius - 1e-5 {
                        table[rowBase + si] = SIMD2<Float>(effectiveR, sweepCore)
                    }
                }
            }
            boneCursor += count
        }

        let bytes = table.count * MemoryLayout<SIMD2<Float>>.stride
        if let buffer = device.makeBuffer(
            bytes: table,
            length: bytes,
            options: [.storageModeShared]
        ) {
            buffer.label = "SpringBone RefSyntheticRestLimits"
            referenceState.syntheticRestLimitsBuffer = buffer
            referenceState.syntheticRestLimitsCount = numSynth
            referenceState.chainRestLimitsSignatures = signatures
        } else {
            vrmLogPhysics("⚠️ [SpringBone] Failed to allocate syntheticRestLimitsBuffer (\(bytes) bytes); using live nominal radii.")
            referenceState.syntheticRestLimitsBuffer = nil
            referenceState.syntheticRestLimitsCount = 0
            referenceState.chainRestLimitsSignatures.removeAll(keepingCapacity: true)
        }
    }

    private func sampleReferenceChainTransforms() -> [SpringBoneReferenceState.Fixed60ChainTransform] {
        var chainTransforms: [SpringBoneReferenceState.Fixed60ChainTransform] = []
        chainTransforms.reserveCapacity(referenceState.chainMeta.count)
        for meta in referenceState.chainMeta {
            let rootParentWorld = meta.rootNode?.parent?.worldMatrix ?? matrix_identity_float4x4
            let rootT = meta.rootNode?.translation ?? .zero
            let rootS = meta.rootNode?.scale ?? SIMD3<Float>(repeating: 1)
            var depPrefix = matrix_identity_float4x4
            for node in meta.parentDepIntermediates {
                depPrefix = depPrefix * node.localMatrix
            }
            let hasCenter = meta.centerNode != nil
            let centerToWorld = meta.centerNode?.worldMatrix ?? matrix_identity_float4x4
            chainTransforms.append(SpringBoneReferenceState.Fixed60ChainTransform(
                rootParentWorld: rootParentWorld,
                rootLiveTranslation: rootT,
                rootLiveScale: rootS,
                depPrefix: depPrefix,
                centerToWorld: centerToWorld,
                hasCenter: hasCenter
            ))
        }
        return chainTransforms
    }

    func captureFixed60BaselineTransforms() {
        referenceState.prevFixed60ChainTransforms = sampleReferenceChainTransforms()
        referenceState.prevFixed60AuthoredColliders = sampleLiveAuthoredReferenceColliders()
        referenceState.prevFixed60Synthetics = effectiveCollisionPolicy == .enhanced
            ? sampleLiveSyntheticReferenceColliders() : []
        if integrationMode == .vrm1Fixed60 {
            referenceState.previousSyntheticColliders = referenceState.prevFixed60Synthetics
        }
    }

    private func syncReferenceTravelLimitsIfNeeded() {
        guard referenceState.builtTravelLimitsRevision != travelLimitsRevision else { return }
        referenceState.builtTravelLimitsRevision = travelLimitsRevision
        guard !referenceState.baseJointDescs.isEmpty,
              referenceState.baseJointDescs.count == referenceState.jointLimitMeta.count else {
            return
        }
        var updated = referenceState.baseJointDescs
        for i in 0..<updated.count {
            let meta = referenceState.jointLimitMeta[i]
            let limit = chainTravelLimits[meta.layoutChainIndex]
            updated[i].angleLimit = limit?.effectiveAngleLimit(
                boneLength: 0, authoredAngleLimit: meta.authoredAngleLimit
            ) ?? meta.authoredAngleLimit
            updated[i].maxDisplacement = limit?.maxDisplacementMeters ?? 0
            updated[i].tipTravelFraction = limit == nil ? meta.authoredTipTravelFraction : 0
        }
        let jointBytes = MemoryLayout<ReferenceJointDescGPU>.stride * updated.count
        referenceState.jointDescsBuffer = device.makeBuffer(
            bytes: updated,
            length: jointBytes,
            options: [.storageModeShared]
        )
        referenceState.jointDescsBuffer?.label = "SpringBone RefJointDescs"
    }

    private func sampleLiveAuthoredReferenceColliders() -> [ReferenceColliderGPU] {
        sampleAuthoredReferenceColliders { $0.worldMatrix }
    }

    private func sampleAuthoredReferenceColliders(
        worldMatrix: (VRMNode) -> float4x4
    ) -> [ReferenceColliderGPU] {
        guard !referenceState.authoredColliders.isEmpty else { return [] }
        var result: [ReferenceColliderGPU] = []
        result.reserveCapacity(referenceState.authoredColliders.count)
        var sphereIndex = 0
        for collider in referenceState.authoredColliders {
            let wm = worldMatrix(collider.node)
            switch collider.shape {
            case .sphere(let offset, let radius):
                let effectiveRadius = sphereColliderRadiusOverrides[sphereIndex] ?? radius
                sphereIndex += 1
                let p0 = wm * SIMD4<Float>(offset, 1.0)
                result.append(ReferenceColliderGPU(
                    p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                    p1: .zero,
                    radius: effectiveRadius,
                    shapeType: 0
                ))
            case .insideSphere(let offset, let radius):
                let effectiveRadius = sphereColliderRadiusOverrides[sphereIndex] ?? radius
                sphereIndex += 1
                let p0 = wm * SIMD4<Float>(offset, 1.0)
                result.append(ReferenceColliderGPU(
                    p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                    p1: .zero,
                    radius: effectiveRadius,
                    shapeType: 1
                ))
            case .capsule(let offset, let radius, let tail):
                let p0 = wm * SIMD4<Float>(offset, 1.0)
                let p1 = wm * SIMD4<Float>(tail, 1.0)
                result.append(ReferenceColliderGPU(
                    p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                    p1: SIMD3<Float>(p1.x, p1.y, p1.z),
                    radius: radius,
                    shapeType: 2
                ))
            case .insideCapsule(let offset, let radius, let tail):
                let p0 = wm * SIMD4<Float>(offset, 1.0)
                let p1 = wm * SIMD4<Float>(tail, 1.0)
                result.append(ReferenceColliderGPU(
                    p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                    p1: SIMD3<Float>(p1.x, p1.y, p1.z),
                    radius: radius,
                    shapeType: 3
                ))
            case .plane(let offset, let normal):
                let p0 = wm * SIMD4<Float>(offset, 1.0)
                let rawN4 = wm * SIMD4<Float>(normal, 0.0)
                let rawN = SIMD3<Float>(rawN4.x, rawN4.y, rawN4.z)
                let normN = simd_length(rawN) > 1e-6 ? simd_normalize(rawN) : SIMD3<Float>(0, 1, 0)
                result.append(ReferenceColliderGPU(
                    p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                    p1: normN,
                    radius: 0,
                    shapeType: 4
                ))
            }
        }
        return result
    }

    private static var crowdSphereSlots: Int {
        VRMConstants.Physics.maxContactPartners * VRMConstants.Physics.foreignSphereSlotsPerPartner
    }

    private static var crowdCapsuleSlots: Int {
        VRMConstants.Physics.maxContactPartners * VRMConstants.Physics.foreignCapsuleSlotsPerPartner
    }

    /// Partners can change identity between frames. Keep them out of the
    /// fixed-step interpolation and swept history of the wearer's own body.
    private func referenceContacts(_ neighbors: ForeignColliderSnapshot) -> [ReferenceSyntheticColliderGPU] {
        var result: [ReferenceSyntheticColliderGPU] = []
        result.reserveCapacity(neighbors.spheres.count + neighbors.capsules.count)
        for s in neighbors.spheres where s.responseScale > 0 {
            result.append(ReferenceSyntheticColliderGPU(
                p0: s.center, p1: .zero, prevP0: s.center, prevP1: .zero,
                radius: s.radius, shapeType: s.inside == 0 ? 0 : 1, responseScale: min(s.responseScale, 1)))
        }
        for c in neighbors.capsules where c.responseScale > 0 {
            result.append(ReferenceSyntheticColliderGPU(
                p0: c.p0, p1: c.p1, prevP0: c.p0, prevP1: c.p1,
                radius: c.radius, shapeType: c.inside == 0 ? 2 : 3, responseScale: min(c.responseScale, 1)))
        }
        return result
    }

    /// Every length-projected joint lies inside its chain's reach sphere.
    /// Their enclosing box also contains the segments and skirt chords.
    /// Use live, interpolated tick inputs. Leave nested roots and indirect
    /// chains unculled because their parent transforms can change on the GPU.
    private func reachableContacts(
        _ contacts: [ReferenceSyntheticColliderGPU],
        chains: UnsafePointer<ReferenceChainDescGPU>,
        aux: UnsafePointer<SpringBoneCollisionAux>
    ) -> [ReferenceSyntheticColliderGPU] {
        guard contacts.count > quality.contactCullingThreshold else { return contacts }
        let joints = referenceState.baseJointDescs
        var low = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var high = -low
        for (i, meta) in referenceState.chainMeta.enumerated() where meta.boneCount > 1 {
            let chain = chains[i]
            guard chain.parentDepBoneIndex == .max, chain.asleep == 0 else { return contacts }
            let parent = chain.rootParentWorld
            let root = parent * SIMD4<Float>(chain.rootLiveTranslation, 1)
            let center = SIMD3<Float>(root.x, root.y, root.z)

            // The largest absolute row sum of MᵀM bounds the squared stretch
            // even with rotated nonuniform scales and shear.
            let linear = simd_float3x3(
                SIMD3(parent[0].x, parent[0].y, parent[0].z),
                SIMD3(parent[1].x, parent[1].y, parent[1].z),
                SIMD3(parent[2].x, parent[2].y, parent[2].z)
            )
            let gram = linear.transpose * linear
            var scale = sqrt((simd_abs(gram[0]) + simd_abs(gram[1]) + simd_abs(gram[2])).max())
            var reach: Float = 0
            var radius: Float = 0
            for j in meta.boneStart..<(meta.boneStart + meta.boneCount - 1) {
                let joint = joints[j]
                guard joint.childRelativePrefix == matrix_identity_float4x4 else { return contacts }
                scale *= simd_abs(j == meta.boneStart ? chain.rootLiveScale : joint.initialScale).max()
                let segment = max(simd_length(joint.initialLocalChildPos), simd_length(joints[j + 1].initialTranslation))
                reach += scale * segment
                radius = max(radius, joint.hitRadius, aux[j + 1].syntheticRadius)
            }
            let extent = reach + radius + max(0.001, 32 * simd_abs(center).max().ulp)
            guard extent.isFinite else { return contacts }
            low = simd_min(low, center - extent)
            high = simd_max(high, center + extent)
        }

        // Preserve the multiple-collider refinement gate even when culling
        // leaves just one in range. Inside volumes also constrain distant tails.
        var result = Array(contacts.prefix(2))
        for contact in contacts.dropFirst(2) {
            if contact.shapeType == 0 || contact.shapeType == 2 {
                let end = contact.shapeType == 0 ? contact.p0 : contact.p1
                if (simd_min(contact.p0, end) - high).max() > contact.radius ||
                   (low - simd_max(contact.p0, end)).max() > contact.radius { continue }
            }
            result.append(contact)
        }
        return result
    }

    private func sampleLiveSyntheticReferenceColliders() -> [ReferenceSyntheticColliderGPU] {
        sampleSyntheticReferenceColliders { $0.worldMatrix }
    }

    private func sampleSyntheticReferenceColliders(
        worldMatrix: (VRMNode) -> float4x4
    ) -> [ReferenceSyntheticColliderGPU] {
        guard !referenceState.syntheticColliders.isEmpty else { return [] }
        var result: [ReferenceSyntheticColliderGPU] = []
        result.reserveCapacity(referenceState.syntheticColliders.count)
        for (collider, isUpperArm) in referenceState.syntheticColliders {
            let wm = worldMatrix(collider.node)
            let worldRotation = simd_float3x3(
                SIMD3<Float>(wm[0][0], wm[0][1], wm[0][2]),
                SIMD3<Float>(wm[1][0], wm[1][1], wm[1][2]),
                SIMD3<Float>(wm[2][0], wm[2][1], wm[2][2])
            )
            let worldPos = SIMD3<Float>(wm[3][0], wm[3][1], wm[3][2])
            switch collider.shape {
            case .sphere(let offset, let r):
                let p0 = worldPos + worldRotation * offset
                result.append(ReferenceSyntheticColliderGPU(p0: p0, p1: .zero, prevP0: p0, prevP1: .zero, radius: r, shapeType: 0, responseScale: 1.0))
            case .insideSphere(let offset, let r):
                let p0 = worldPos + worldRotation * offset
                result.append(ReferenceSyntheticColliderGPU(p0: p0, p1: .zero, prevP0: p0, prevP1: .zero, radius: r, shapeType: 1, responseScale: 1.0))
            case .capsule(let offset, let r, let tail):
                let p0 = worldPos + worldRotation * offset
                let p1 = worldPos + worldRotation * tail
                result.append(ReferenceSyntheticColliderGPU(
                    p0: p0, p1: p1, prevP0: p0, prevP1: p1, radius: r, shapeType: 2,
                    responseScale: 1.0, isUpperArm: isUpperArm ? 1 : 0))
            case .insideCapsule(let offset, let r, let tail):
                let p0 = worldPos + worldRotation * offset
                let p1 = worldPos + worldRotation * tail
                result.append(ReferenceSyntheticColliderGPU(p0: p0, p1: p1, prevP0: p0, prevP1: p1, radius: r, shapeType: 3, responseScale: 1.0))
            case .plane:
                assertionFailure("[SpringBone] Synthetic .plane collider is unsupported in reference enhanced path")
            }
        }
        return result
    }

    private static func decomposeAffineTRS(_ m: float4x4) -> (t: SIMD3<Float>, r: simd_quatf, s: SIMD3<Float>) {
        let t = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
        let c0 = SIMD3<Float>(m.columns.0.x, m.columns.0.y, m.columns.0.z)
        let c1 = SIMD3<Float>(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        let c2 = SIMD3<Float>(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        let sx = simd_dot(simd_cross(c0, c1), c2) < 0 ? -simd_length(c0) : simd_length(c0)
        let sy = simd_length(c1)
        let sz = simd_length(c2)
        let r0 = abs(sx) > 1e-6 ? (c0 / sx) : SIMD3<Float>(1, 0, 0)
        let r1 = sy > 1e-6 ? (c1 / sy) : SIMD3<Float>(0, 1, 0)
        let r2 = sz > 1e-6 ? (c2 / sz) : SIMD3<Float>(0, 0, 1)
        let q = simd_quatf(simd_float3x3(r0, r1, r2))
        return (t, q, SIMD3<Float>(sx, sy, sz))
    }

    private static func interpolateAffineMatrix(_ a: float4x4, _ b: float4x4, t: Float) -> float4x4 {
        if t >= 1.0 - 1e-6 { return b }
        if t <= 1e-6 || a == b { return a }
        let da = decomposeAffineTRS(a)
        let db = decomposeAffineTRS(b)
        let trans = simd_mix(da.t, db.t, SIMD3<Float>(repeating: t))
        let scale = simd_mix(da.s, db.s, SIMD3<Float>(repeating: t))
        var qb = db.r
        if simd_dot(da.r.vector, qb.vector) < 0 {
            qb = simd_quatf(vector: -qb.vector)
        }
        let rot = simd_slerp(da.r, qb, t)
        return composeAffineTRS(translation: trans, rotation: rot, scale: scale)
    }

    /// Only the portion of host locomotion missing from the chain's integration frame
    /// needs an airflow or inertial input. When a chain uses a `center` node that rides
    /// with the character, root travel is cancelled in center space so locomotion must
    /// still supply relative airflow and acceleration inertia; without a center node,
    /// root translation already represents world travel and is subtracted to avoid
    /// double-counting.
    internal static func unrepresentedVelocity(
        velocity: SIMD3<Float>, previous: SpringBoneReferenceState.Fixed60ChainTransform,
        current: SpringBoneReferenceState.Fixed60ChainTransform, dt: Float
    ) -> SIMD3<Float> {
        let speedSquared = simd_length_squared(velocity)
        guard speedSquared > 1e-12, dt > 0 else { return .zero }
        let start4 = previous.rootParentWorld * SIMD4<Float>(previous.rootLiveTranslation, 1)
        let end4 = current.rootParentWorld * SIMD4<Float>(current.rootLiveTranslation, 1)
        let deltaWorld: SIMD3<Float>
        if current.hasCenter && previous.hasCenter {
            let startCenter4 = previous.centerToWorld.inverse * start4
            let endCenter4 = current.centerToWorld.inverse * end4
            let deltaCenter = SIMD3<Float>(
                endCenter4.x - startCenter4.x,
                endCenter4.y - startCenter4.y,
                endCenter4.z - startCenter4.z
            )
            deltaWorld = SpringBoneBoneGeometry.upperLeft3x3(current.centerToWorld) * deltaCenter
        } else {
            deltaWorld = SIMD3<Float>(end4.x - start4.x, end4.y - start4.y, end4.z - start4.z)
        }
        let travel = simd_dot(deltaWorld, velocity)
        let fraction = travel / (speedSquared * dt)
        return fraction >= 0.9999 ? .zero : velocity * (1 - max(0, fraction))
    }

    private static let maxLocomotionDeltaVPerTick: Float = 0.40

    private func warnIgnoredReferenceInputsIfNeeded(globalParams: SpringBoneGlobalParams) {
        if integrationMode == .vrm1Reference, globalParams.windAmplitude > 0,
           referenceState.warnedIgnoredInputs.insert(.wind).inserted {
            vrmLogPhysics(
                "⚠️ [SpringBone] Wind force (windAmplitude=\(globalParams.windAmplitude)) is ignored in " +
                ".vrm1Reference mode (VRMC_springBone 1.0 defines per-joint gravity and additive global gravity only)."
            )
        }
        if integrationMode == .vrm1Reference, simd_length_squared(globalParams.externalVelocity) > 0,
           referenceState.warnedIgnoredInputs.insert(.externalVelocity).inserted {
            vrmLogPhysics(
                "⚠️ [SpringBone] characterVelocity / externalVelocity is ignored in .vrm1Reference mode " +
                "(use a VRMC_springBone center node or world-space root motion instead)."
            )
        }
        if effectiveCollisionPolicy == .standard, (!pendingExternalColliders.spheres.isEmpty || !pendingExternalColliders.capsules.isEmpty),
           referenceState.warnedIgnoredInputs.insert(.externalColliders).inserted {
            vrmLogPhysics(
                "⚠️ [SpringBone] External colliders (setExternalColliders) require enhanced protection."
            )
        }
    }

    func updateReferenceCore(
        model: VRMModel,
        buffers: SpringBoneBuffers,
        globalParams: SpringBoneGlobalParams,
        deltaTime: TimeInterval,
        commandBuffer: MTLCommandBuffer?,
        externalEncoder: inout MTLComputeCommandEncoder?,
        ownsEncoderLifecycle: Bool,
        warmupTicks: Int = 0
    ) {
        if commandBuffer == nil {
            waitForPendingFrame()
            currentFrameBufferSlot = 0
        }

        ensureReferenceState(
            model: model,
            buffers: buffers
        )
        syncReferenceTravelLimitsIfNeeded()

        if lastExecutedCollisionPolicy != effectiveCollisionPolicy {
            referenceState.previousSyntheticColliders.removeAll(keepingCapacity: true)
            referenceState.prevFixed60Synthetics.removeAll(keepingCapacity: true)
            lastExecutedCollisionPolicy = effectiveCollisionPolicy
        }
        warnIfAugmentationOptedOut(model: model)

        let teleported = warmupTicks == 0 && detectReferenceTeleport()
        if requestPhysicsReset || teleported {
            wakeAllBones()
            if let layout = activeLayout, layout.totalBones == buffers.numBones {
                seedReferenceTails(
                    model: model,
                    layout: layout,
                    buffers: buffers,
                    preserveRestLimits: true
                )
            }
            requestPhysicsReset = false
            if teleported { return }
        }

        warnIgnoredReferenceInputsIfNeeded(globalParams: globalParams)

        guard deltaTime.isFinite, deltaTime > 0, !referenceState.chainMeta.isEmpty else {
            lastExecutedSubstepCount = 0
            return
        }

        // Determine substep count and per-substep deltaTime:
        // - `.vrm1Reference`: single step with the caller's raw `deltaTime` (exact UniVRM / three-vrm parity).
        // - `.vrm1Fixed60`: fixed 60 Hz (`1/60 s`) accumulator with substep transform interpolation,
        //   invariant to both presentation frame rate and render quality tier.
        let isFixed60 = (integrationMode == .vrm1Fixed60)
        let contacts = appliedContacts()
        let previousPhase = referenceState.previousWindPhase ?? globalParams.windPhase
        referenceState.previousWindPhase = globalParams.windPhase
        let previousExternalVelocity = referenceState.prevFixed60ExternalVelocity
        if warmupTicks == 0 {
            referenceState.prevFixed60ExternalVelocity = globalParams.externalVelocity
        }
        let substepCount: Int
        let stepDeltaTime: Float
        if warmupTicks > 0 {
            substepCount = warmupTicks
            stepDeltaTime = Float(Self.fixed60SubstepDuration)
        } else if isFixed60 {
            let fixedDt = Self.fixed60SubstepDuration
            referenceState.fixed60TimeAccumulator += min(deltaTime, 3600)
            let rawSteps = Int((referenceState.fixed60TimeAccumulator + 1e-9) / fixedDt)
            let steps = min(max(0, rawSteps), Self.maxFixed60SubstepsPerFrame)
            // Drop the oldest whole ticks on a stall, retaining the fractional tick phase.
            referenceState.fixed60TimeAccumulator = max(
                0, referenceState.fixed60TimeAccumulator - Double(rawSteps) * fixedDt
            )
            substepCount = steps
            stepDeltaTime = Float(fixedDt)
        } else {
            substepCount = 1
            stepDeltaTime = Float(deltaTime)
        }

        let currChainTransforms = sampleReferenceChainTransforms()
        let asleep = updateReferenceSleep(
            model: model, params: globalParams, contacts: contacts,
            currChainTransforms: currChainTransforms,
            frameDeltaTime: Float(deltaTime),
            enabled: commandBuffer != nil && isFixed60 && !captureReferenceTrace,
            hasTick: substepCount > 0)
        guard substepCount > 0, asleep.contains(false) else {
            // Keep the last *tick* collider positions for the next relative sweep.
            if isFixed60 && warmupTicks == 0
                && referenceState.prevFixed60ChainTransforms.count == currChainTransforms.count
                && referenceState.prevFrameUnrepVelocities.count == currChainTransforms.count {
                let frameDt = Float(deltaTime)
                for i in 0..<currChainTransforms.count {
                    referenceState.prevFrameUnrepVelocities[i] = Self.unrepresentedVelocity(
                        velocity: globalParams.externalVelocity,
                        previous: referenceState.prevFixed60ChainTransforms[i],
                        current: currChainTransforms[i],
                        dt: frameDt
                    )
                }
            }
            referenceState.prevFixed60ChainTransforms = currChainTransforms
            referenceState.prevFixed60AuthoredColliders = sampleLiveAuthoredReferenceColliders()
            referenceState.prevFixed60Synthetics = effectiveCollisionPolicy == .enhanced
                ? sampleLiveSyntheticReferenceColliders() : []
            if substepCount > 0 {
                referenceState.previousSyntheticColliders = referenceState.prevFixed60Synthetics
            }
            return
        }

        guard let pipeline = referenceStepPipeline,
              let prevTailBuf = referenceState.prevTailBuffer,
              let currTailBuf = referenceState.currTailBuffer,
              let outRotBuf = referenceState.outRotationsBuffer,
              let outTailSnapshotBuf = referenceState.outTailSnapshotBuffer,
              let jointWorldMatricesBuf = referenceState.jointWorldMatricesBuffer,
              let jointDescsBuf = referenceState.jointDescsBuffer,
              let chainColliderIndicesBuf = referenceState.chainColliderIndicesBuffer,
              let preChordWorldBuf = buffers.parentPosCurr else {
            return
        }

        if captureReferenceTrace {
            ensureReferenceTraceBuffers(fullSize: true)
        }
        guard let traceHeadersBuf = referenceState.traceHeadersBuffer,
              let traceTailsBuf = referenceState.traceTailsBuffer else {
            return
        }

        let frameSlot = currentFrameBufferSlot % SpringBoneBuffers.maxBufferedFrames
        referenceState.lastDispatchedFrameSlot = frameSlot
        // Long frames must retain every solver tick without imposing the
        // worst-case upload footprint on every avatar in a crowd. Metal retains
        // overflow buffers for exactly the lifetime of this command buffer.
        let overflow = substepCount > Self.residentTicksPerFrame
        let baseInputSlot = overflow ? 0 : frameSlot * Self.residentTicksPerFrame
        func inputs(_ resident: MTLBuffer?, _ stride: Int) -> MTLBuffer? {
            overflow ? device.makeBuffer(length: stride * substepCount, options: .storageModeShared) : resident
        }
        guard let chainDescsBuf = inputs(referenceState.chainDescsBuffer, referenceState.chainDescsStride),
              let collidersBuf = inputs(referenceState.collidersBuffer, referenceState.collidersStride),
              let stepParamsBuf = inputs(referenceState.stepParamsBuffer, referenceState.stepParamsStride),
              let enhancedParamsBuf = inputs(referenceState.enhancedParamsBuffer, referenceState.enhancedParamsStride),
              let syntheticCollidersBuf = inputs(referenceState.syntheticCollidersBuffer, referenceState.syntheticCollidersStride)
        else { return }

        let outRotationsOffset = frameSlot * referenceState.outRotationsStride
        let outTailSnapshotOffset = frameSlot * referenceState.outTailSnapshotStride
        let jointWorldMatricesOffset = frameSlot * referenceState.jointWorldMatricesStride
        let traceHeadersOffset = frameSlot * referenceState.traceHeadersStride
        let traceTailsOffset = frameSlot * referenceState.traceTailsStride

        // Sample live collider transforms once for all substeps (chain transforms were sampled above).
        performanceTracker?.beginPhase(.springTargetCapture)
        let currAuthoredColliders = sampleLiveAuthoredReferenceColliders()
        let useEnhanced = effectiveCollisionPolicy == .enhanced
        let currSynthetics = useEnhanced ? sampleLiveSyntheticReferenceColliders() : []
        if !useEnhanced && !referenceState.previousSyntheticColliders.isEmpty {
            referenceState.previousSyntheticColliders.removeAll(keepingCapacity: true)
        }

        let prevChainTransforms: [SpringBoneReferenceState.Fixed60ChainTransform] =
            (isFixed60 && referenceState.prevFixed60ChainTransforms.count == currChainTransforms.count)
            ? referenceState.prevFixed60ChainTransforms
            : currChainTransforms
        let prevAuthoredColliders: [ReferenceColliderGPU] =
            (isFixed60 && referenceState.prevFixed60AuthoredColliders.count == currAuthoredColliders.count)
            ? referenceState.prevFixed60AuthoredColliders
            : currAuthoredColliders
        let hadPriorSynthetics = useEnhanced && !currSynthetics.isEmpty
            && referenceState.previousSyntheticColliders.count == currSynthetics.count
        let previousSample = isFixed60 ? referenceState.prevFixed60Synthetics : referenceState.previousSyntheticColliders
        let prevSynthetics = previousSample.count == currSynthetics.count ? previousSample : currSynthetics
        // The previous tick can predate the previous presentation frame.
        var sweepStart = hadPriorSynthetics ? referenceState.previousSyntheticColliders : currSynthetics

        performanceTracker?.endPhase(.springTargetCapture)
        guard let collisionAuxBuf = referenceState.collisionAuxBuffer else {
            return
        }

        // 4. Encode reference dispatches ordered by dependency level (single
        //    dispatch when no nested chains exist; parent levels finish before
        //    child levels on Metal's serial compute command encoder).
        let usingSharedBuffer = commandBuffer != nil
        let activeCB: MTLCommandBuffer
        if let shared = commandBuffer {
            activeCB = shared
        } else {
            #if DEBUG
            let cbDesc = MTLCommandBufferDescriptor()
            cbDesc.errorOptions = .encoderExecutionStatus
            guard let made = commandQueue.makeCommandBuffer(descriptor: cbDesc) else { return }
            #else
            guard let made = commandQueue.makeCommandBuffer() else { return }
            #endif
            made.label = "SpringBone Reference Step"
            activeCB = made
        }

        let computeEncoder: MTLComputeCommandEncoder
        let endEncoderHere: Bool
        if usingSharedBuffer {
            if let existing = externalEncoder {
                computeEncoder = existing
            } else {
                guard let created = activeCB.makeComputeCommandEncoder() else { return }
                created.label = "Shared Avatar Compute"
                externalEncoder = created
                computeEncoder = created
            }
            endEncoderHere = ownsEncoderLifecycle
        } else {
            guard let created = activeCB.makeComputeCommandEncoder() else { return }
            created.label = "SpringBone Reference Compute"
            computeEncoder = created
            endEncoderHere = true
        }

        computeEncoder.setBuffer(buffers.bonePosPrev, offset: 0, index: 0)
        computeEncoder.setBuffer(buffers.bonePosCurr, offset: 0, index: 1)
        computeEncoder.setBuffer(prevTailBuf, offset: 0, index: 2)
        computeEncoder.setBuffer(currTailBuf, offset: 0, index: 3)
        computeEncoder.setBuffer(outRotBuf, offset: outRotationsOffset, index: 4)
        computeEncoder.setBuffer(jointDescsBuf, offset: 0, index: 7)
        computeEncoder.setBuffer(chainColliderIndicesBuf, offset: 0, index: 8)
        computeEncoder.setBuffer(traceHeadersBuf, offset: traceHeadersOffset, index: 10)
        let contactOffset = captureReferenceTrace && !currSynthetics.isEmpty
            ? Self.traceContactOffset(headerCount: referenceState.segmentMeta.count) : 0
        computeEncoder.setBuffer(traceHeadersBuf, offset: traceHeadersOffset + contactOffset, index: 21)
        computeEncoder.setBuffer(traceTailsBuf, offset: traceTailsOffset, index: 11)
        computeEncoder.setBuffer(jointWorldMatricesBuf, offset: jointWorldMatricesOffset, index: 12)
        computeEncoder.setBuffer(outTailSnapshotBuf, offset: outTailSnapshotOffset, index: 14)
        computeEncoder.setBuffer(collisionAuxBuf, offset: 0, index: 17)
        computeEncoder.setBuffer(preChordWorldBuf, offset: 0, index: 18)
        computeEncoder.setBuffer(outRotBuf, offset: SpringBoneBuffers.maxBufferedFrames * referenceState.outRotationsStride, index: 19)

        var floor = Self.floorEquation(model)
        computeEncoder.setBytes(&floor, length: MemoryLayout<SIMD4<Float>>.stride, index: 20)
        if let restLimitsBuf = referenceState.syntheticRestLimitsBuffer {
            computeEncoder.setBuffer(restLimitsBuf, offset: 0, index: 22)
        } else {
            var zeroLimit = SIMD2<Float>.zero
            computeEncoder.setBytes(&zeroLimit, length: MemoryLayout<SIMD2<Float>>.stride, index: 22)
        }

        let chainCount = referenceState.chainMeta.count
        if referenceState.prevChainUnrepVelocities.count != chainCount {
            referenceState.prevChainUnrepVelocities = Array(repeating: .zero, count: chainCount)
            referenceState.prevFrameUnrepVelocities = Array(repeating: .zero, count: chainCount)
            referenceState.prevChainUnrepSeeded = Array(repeating: true, count: chainCount)
        } else if referenceState.prevFrameUnrepVelocities.count != chainCount {
            referenceState.prevFrameUnrepVelocities = referenceState.prevChainUnrepVelocities
            referenceState.prevChainUnrepSeeded = Array(repeating: true, count: chainCount)
        }

        // Compute temporally consistent frame-end unrepresented velocity per chain by
        // comparing this frame's characterVelocity against this frame's root displacement.
        // Interpolating from the previous frame's unrepresented velocity to this frame's
        // keeps multi-tick root-translated stops free of spurious braking pulses while
        // still smoothing in-place ramps across substeps.
        var frameStartUnrep = [SIMD3<Float>](repeating: .zero, count: chainCount)
        var frameEndUnrep = [SIMD3<Float>](repeating: .zero, count: chainCount)
        if isFixed60 && warmupTicks == 0 {
            let frameDt = Float(deltaTime)
            for i in 0..<chainCount {
                let vEnd = Self.unrepresentedVelocity(
                    velocity: globalParams.externalVelocity,
                    previous: prevChainTransforms[i],
                    current: currChainTransforms[i],
                    dt: frameDt
                )
                frameEndUnrep[i] = vEnd
                if referenceState.prevChainUnrepSeeded[i] {
                    frameStartUnrep[i] = referenceState.prevFrameUnrepVelocities[i]
                } else {
                    // Newly attached chain during live locomotion: seed with current velocity
                    // so equipping a cosmetic mid-run does not inject a synthetic impulse.
                    frameStartUnrep[i] = vEnd
                    referenceState.prevChainUnrepVelocities[i] = vEnd
                    referenceState.prevFrameUnrepVelocities[i] = vEnd
                    referenceState.prevChainUnrepSeeded[i] = true
                }
            }
        }

        performanceTracker?.beginPhase(.springSubsteps)
        let synthCount = currSynthetics.count
        let useRestLimits = useEnhanced
            && synthCount > 0
            && referenceState.syntheticRestLimitsCount == synthCount
            && referenceState.syntheticRestLimitsBuffer != nil
        let airflowConfig = (isFixed60 && warmupTicks == 0) ? locomotionAirflowMode.parameters : nil
        let contactsForFrame = referenceContacts(contacts.crowd) + referenceContacts(contacts.external)
        for substepIndex in 0..<substepCount {
            let inputSlot = baseInputSlot + substepIndex
            let paramsOffset = inputSlot * referenceState.stepParamsStride
            let enhancedParamsOffset = inputSlot * referenceState.enhancedParamsStride
            let syntheticCollidersOffset = inputSlot * referenceState.syntheticCollidersStride
            let chainsOffset = inputSlot * referenceState.chainDescsStride
            let collidersOffset = inputSlot * referenceState.collidersStride

            let tickAge = referenceState.fixed60TimeAccumulator
                + Double(substepCount - 1 - substepIndex) * Self.fixed60SubstepDuration
            let alphaCurr: Float = isFixed60 && warmupTicks == 0 ? Float(min(1, max(0, 1 - tickAge / deltaTime))) : 1
            let isLastSubstep = (substepIndex == substepCount - 1)

            let phase = previousPhase + (globalParams.windPhase - previousPhase) * alphaCurr
            let windTime = globalParams.windFrequency * phase
            let gust = 0.85 + 0.15 * sin(0.5 * windTime) + 0.045 * sin(1.3 * windTime)
            let wind: SIMD3<Float> = isFixed60 && globalParams.windAmplitude != 0
                ? globalParams.windDirection * (globalParams.windAmplitude * gust) : .zero

            let tickExternalVelocity: SIMD3<Float> = (isFixed60 && warmupTicks == 0)
                ? simd_mix(previousExternalVelocity, globalParams.externalVelocity, SIMD3<Float>(repeating: alphaCurr))
                : .zero
            if let airflowConfig {
                let hostSpeed = simd_length(tickExternalVelocity)
                if hostSpeed > 1e-4, airflowConfig.turbulenceFrequency.isFinite, airflowConfig.turbulenceFrequency > 0 {
                    let freqScale = min(max(hostSpeed / 4.0, 0.35), 2.5)
                    let period: Float = 40.0 * .pi
                    referenceState.airflowPhase = (referenceState.airflowPhase
                        + stepDeltaTime * airflowConfig.turbulenceFrequency * freqScale)
                        .truncatingRemainder(dividingBy: period)
                }
            }

            // 1. Upload step params for this substep.
            var stepParams = ReferenceStepParamsGPU(
                externalForce: globalParams.gravity,
                deltaTime: stepDeltaTime,
                numChains: UInt32(referenceState.chainMeta.count),
                traceEnabled: (captureReferenceTrace && isLastSubstep) ? 1 : 0,
                numBones: UInt32(buffers.numBones),
                wind: wind,
                dragMultiplier: isFixed60 ? max(0, globalParams.dragMultiplier) : 1
            )
            stepParamsBuf.contents()
                .advanced(by: paramsOffset)
                .copyMemory(from: &stepParams, byteCount: MemoryLayout<ReferenceStepParamsGPU>.stride)

            // 2. Upload per-chain transforms at the solver tick.
            let chainPtr = chainDescsBuf.contents()
                .advanced(by: chainsOffset)
                .bindMemory(to: ReferenceChainDescGPU.self, capacity: referenceState.chainMeta.count)
            for (i, meta) in referenceState.chainMeta.enumerated() {
                let prevT = prevChainTransforms[i]
                let currT = currChainTransforms[i]
                let rootParentWorld = Self.interpolateAffineMatrix(prevT.rootParentWorld, currT.rootParentWorld, t: alphaCurr)
                let rootT = simd_mix(prevT.rootLiveTranslation, currT.rootLiveTranslation, SIMD3<Float>(repeating: alphaCurr))
                let rootS = simd_mix(prevT.rootLiveScale, currT.rootLiveScale, SIMD3<Float>(repeating: alphaCurr))
                let depPrefix = Self.interpolateAffineMatrix(prevT.depPrefix, currT.depPrefix, t: alphaCurr)
                let centerToWorld = currT.hasCenter
                    ? Self.interpolateAffineMatrix(prevT.centerToWorld, currT.centerToWorld, t: alphaCurr)
                    : matrix_identity_float4x4
                let worldToCenter = currT.hasCenter ? centerToWorld.inverse : matrix_identity_float4x4

                var inertiaForce = SIMD3<Float>.zero
                var airflowForce = SIMD3<Float>.zero
                if isFixed60 && warmupTicks == 0 {
                    let vUnrep = simd_mix(frameStartUnrep[i], frameEndUnrep[i], SIMD3<Float>(repeating: alphaCurr))
                    let appliedVel = referenceState.prevChainUnrepVelocities[i]
                    let rawDelta = vUnrep - appliedVel
                    let dvLen = simd_length(rawDelta)
                    let stepDelta = dvLen > Self.maxLocomotionDeltaVPerTick
                        ? rawDelta * (Self.maxLocomotionDeltaVPerTick / dvLen)
                        : rawDelta
                    referenceState.prevChainUnrepVelocities[i] = appliedVel + stepDelta
                    inertiaForce = -stepDelta

                    if let airflowConfig {
                        let speed = simd_length(vUnrep)
                        let meanMag = airflowConfig.meanForce(forSpeed: speed)
                        if meanMag > 0 && speed > 1e-6 {
                            let amp = airflowConfig.turbulenceAmplitude.isFinite
                                ? max(0, airflowConfig.turbulenceAmplitude) : 0
                            let p = referenceState.airflowPhase
                            let airflowGust = max(0, 1.0 + amp * sin(0.5 * p) + 0.30 * amp * sin(1.3 * p))
                            airflowForce = (-vUnrep / speed) * (meanMag * airflowGust)
                        }
                    }
                }

                chainPtr[i] = ReferenceChainDescGPU(
                    boneStart: UInt32(meta.boneStart),
                    boneCount: UInt32(meta.boneCount),
                    colliderStart: UInt32(meta.colliderStart),
                    colliderCount: UInt32(meta.colliderCount),
                    rootLiveTranslation: rootT,
                    rootLiveScale: rootS,
                    parentDepBoneIndex: meta.parentDepBoneIndex,
                    enhancedFlags: meta.enhancedFlags,
                    asleep: asleep[meta.layoutChainIndex] ? 1 : 0,
                    hasDependents: meta.hasDependents ? 1 : 0,
                    rootParentWorld: rootParentWorld,
                    parentDepRelativePrefix: depPrefix,
                    centerToWorld: centerToWorld,
                    worldToCenter: worldToCenter,
                    inertia: inertiaForce,
                    airflow: airflowForce,
                    windScale: meta.windScale
                )
            }

            // 3. Upload authored colliders at the solver tick.
            if !currAuthoredColliders.isEmpty {
                let colPtr = collidersBuf.contents()
                    .advanced(by: collidersOffset)
                    .bindMemory(to: ReferenceColliderGPU.self, capacity: currAuthoredColliders.count)
                for i in 0..<currAuthoredColliders.count {
                    let prevC = prevAuthoredColliders[i]
                    let currC = currAuthoredColliders[i]
                    if alphaCurr == 1 {
                        colPtr[i] = currC
                    } else {
                        let p0 = simd_mix(prevC.p0, currC.p0, SIMD3<Float>(repeating: alphaCurr))
                        let p1: SIMD3<Float>
                        if currC.shapeType == 4 {
                            let rawN = simd_mix(prevC.p1, currC.p1, SIMD3<Float>(repeating: alphaCurr))
                            p1 = simd_length(rawN) > 1e-6 ? simd_normalize(rawN) : currC.p1
                        } else {
                            p1 = simd_mix(prevC.p1, currC.p1, SIMD3<Float>(repeating: alphaCurr))
                        }
                        let radius = prevC.radius + (currC.radius - prevC.radius) * alphaCurr
                        colPtr[i] = ReferenceColliderGPU(p0: p0, p1: p1, radius: radius, shapeType: currC.shapeType)
                    }
                }
            }

            // 3.5. Upload VMK enhanced collision parameters & synthetic colliders.
            let substepHasPrevSynthetics: UInt32 = (useEnhanced && synthCount > 0 && (hadPriorSynthetics || substepIndex > 0)) ? 1 : 0
            let neighbors = reachableContacts(
                contactsForFrame, chains: chainPtr,
                aux: collisionAuxBuf.contents().assumingMemoryBound(to: SpringBoneCollisionAux.self)
            )
            let protectionCount = synthCount + neighbors.count
            if protectionCount > 0 {
                let synthPtr = syntheticCollidersBuf.contents()
                    .advanced(by: syntheticCollidersOffset)
                    .bindMemory(to: ReferenceSyntheticColliderGPU.self, capacity: protectionCount)
                for i in 0..<synthCount {
                    let prevS = prevSynthetics[i]
                    let currS = currSynthetics[i]
                    var sample = currS
                    if alphaCurr < 1 {
                        let weight = SIMD3<Float>(repeating: alphaCurr)
                        sample.p0 = simd_mix(prevS.p0, currS.p0, weight)
                        sample.p1 = simd_mix(prevS.p1, currS.p1, weight)
                        sample.radius = prevS.radius + (currS.radius - prevS.radius) * alphaCurr
                    }
                    sample.prevP0 = sweepStart[i].p0
                    sample.prevP1 = sweepStart[i].p1
                    synthPtr[i] = sample
                    sweepStart[i] = sample
                }
                for (i, neighbor) in neighbors.enumerated() {
                    synthPtr[synthCount + i] = neighbor
                }
            }

            var enhancedFlagsBits: UInt32 = useEnhanced ? 1 : 0
            if useRestLimits { enhancedFlagsBits |= 2 }
            var enhancedParams = ReferenceEnhancedParamsGPU(
                enabled: enhancedFlagsBits,
                numSyntheticColliders: UInt32(synthCount),
                hasPrevColliders: substepHasPrevSynthetics,
                numForeignColliders: UInt32(neighbors.count)
            )
            enhancedParamsBuf.contents()
                .advanced(by: enhancedParamsOffset)
                .copyMemory(from: &enhancedParams, byteCount: MemoryLayout<ReferenceEnhancedParamsGPU>.stride)

            computeEncoder.setBuffer(stepParamsBuf, offset: paramsOffset, index: 5)
            computeEncoder.setBuffer(chainDescsBuf, offset: chainsOffset, index: 6)
            computeEncoder.setBuffer(collidersBuf, offset: collidersOffset, index: 9)
            computeEncoder.setBuffer(enhancedParamsBuf, offset: enhancedParamsOffset, index: 15)
            computeEncoder.setBuffer(syntheticCollidersBuf, offset: syntheticCollidersOffset, index: 16)

            for (levelIdx, levelRange) in referenceState.levelRanges.enumerated() where !levelRange.isEmpty {
                func dispatch(_ state: MTLComputePipelineState) {
                    computeEncoder.setComputePipelineState(state)
                    let width = testSerializeBoneDispatches ? 1 : levelRange.count
                    for start in stride(from: levelRange.lowerBound, to: levelRange.upperBound, by: width) {
                        var slice = SIMD2<UInt32>(UInt32(start), UInt32(width))
                        computeEncoder.setBytes(&slice, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 13)
                        let threads = min(width <= 32 ? 32 : 64, state.maxTotalThreadsPerThreadgroup)
                        Self.dispatchCompute(
                            computeEncoder,
                            threadsPerGrid: MTLSize(width: width, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1),
                            supportsNonUniformThreadgroups: supportsNonUniformThreadgroups
                        )
                    }
                }
                dispatch(pipeline)
                if useEnhanced, protectionCount > 0,
                   levelIdx < referenceState.levelHasRingNeighbors.count,
                   referenceState.levelHasRingNeighbors[levelIdx],
                   let ringPipeline = referenceRingChordsPipeline {
                    dispatch(ringPipeline)
                }
            }
        }

        if useEnhanced && synthCount > 0 {
            referenceState.previousSyntheticColliders = sweepStart
        }
        if isFixed60 {
            referenceState.prevFixed60ChainTransforms = currChainTransforms
            referenceState.prevFixed60AuthoredColliders = currAuthoredColliders
            referenceState.prevFixed60Synthetics = currSynthetics
            if warmupTicks == 0 {
                referenceState.prevFrameUnrepVelocities = frameEndUnrep
            }
        }

        if endEncoderHere {
            computeEncoder.endEncoding()
            if usingSharedBuffer {
                externalEncoder = nil
            }
        }

        performanceTracker?.endPhase(.springSubsteps)
        lastExecutedSubstepCount = substepCount

        // 5. Register readback completion handler reading from THIS frame's dedicated slots.
        simulationFrameCounter &+= 1
        let frameID = simulationFrameCounter
        let capturedOutRotations = outRotBuf
        let capturedOutTailSnapshot = outTailSnapshotBuf
        let capturedNumBones = buffers.numBones
        let capturedTraceEnabled = captureReferenceTrace
        let geometry = solverGeometry
        let mode = integrationMode
        let ranks = referenceState.layoutChainTopologicalRank
        let finalInputOffset = (baseInputSlot + substepCount - 1) * referenceState.chainDescsStride
        let trace = traceForCompletedStep(substeps: substepCount)
        let capturedTraceHeaders = traceHeadersBuf
        let capturedBodyColliders = captureReferenceTrace ? sweepStart : []
        let capturedBodyColliderMeta = captureReferenceTrace ? referenceState.syntheticColliderMeta : []
        let capturedChainNames = captureReferenceTrace ? referenceState.chainNames : []
        let capturedTraceTails = traceTailsBuf
        let capturedSegmentMeta = referenceState.segmentMeta
        let capturedTotalTailEntries = referenceState.totalTraceTailEntries
        let (capturedGeneration, capturedResetGeneration): (UInt64, UInt64) = snapshotLock.withLock {
            (physicsLayoutGeneration, stateResetGeneration)
        }

        let snapshotSemaphore: DispatchSemaphore? = usingSharedBuffer ? nil : DispatchSemaphore(value: 0)
        if let sem = snapshotSemaphore {
            pendingSnapshotSemaphore = sem
        }

        activeCB.addCompletedHandler { [weak self] buffer in
            defer { snapshotSemaphore?.signal() }
            guard let self else { return }
            defer { self.testReadbackHandled?() }
            if buffer.status == .error {
                if let error = buffer.error {
                    vrmLogPhysics("[SpringBone] Reference GPU command buffer failed: \(error.localizedDescription)")
                }
                return
            }
            // Use the exact final-tick inputs, including the GPU-solved
            // parent for chains that depend on an earlier dispatch level.
            let chains = chainDescsBuf.contents().advanced(by: finalInputOffset)
                .bindMemory(to: ReferenceChainDescGPU.self, capacity: ranks.count)
            let worlds = jointWorldMatricesBuf.contents().advanced(by: jointWorldMatricesOffset)
                .bindMemory(to: float4x4.self, capacity: capturedNumBones)
            let roots = ranks.map { rank in
                let chain = chains[rank]
                let parent = chain.parentDepBoneIndex == .max
                    ? chain.rootParentWorld
                    : worlds[Int(chain.parentDepBoneIndex)] * chain.parentDepRelativePrefix
                return SpringBoneSolverRoot(parent: parent, translation: chain.rootLiveTranslation,
                                            scale: chain.rootLiveScale)
            }
            self.captureReferenceCompletedState(
                frame: SpringBoneSolverFrame(geometry: geometry, mode: mode, roots: roots),
                trace: trace,
                outRotations: capturedOutRotations,
                outRotationsOffset: outRotationsOffset,
                outTailSnapshot: capturedOutTailSnapshot,
                outTailSnapshotOffset: outTailSnapshotOffset,
                numBones: capturedNumBones,
                frameID: frameID,
                generation: capturedGeneration,
                resetGeneration: capturedResetGeneration,
                traceEnabled: capturedTraceEnabled,
                traceHeaders: capturedTraceHeaders,
                traceHeadersOffset: traceHeadersOffset,
                bodyColliders: capturedBodyColliders,
                bodyColliderMeta: capturedBodyColliderMeta,
                chainNames: capturedChainNames,
                traceTails: capturedTraceTails,
                traceTailsOffset: traceTailsOffset,
                segmentMeta: capturedSegmentMeta,
                totalTailEntries: capturedTotalTailEntries
            )
        }

        if !usingSharedBuffer {
            pendingSelfOwnedCommandBuffer = activeCB
            activeCB.commit()
        }
    }

    private func captureReferenceCompletedState(
        frame: SpringBoneSolverFrame,
        trace: SpringBoneTraceFrame?,
        outRotations: MTLBuffer?,
        outRotationsOffset: Int,
        outTailSnapshot: MTLBuffer?,
        outTailSnapshotOffset: Int,
        numBones: Int,
        frameID: UInt64,
        generation: UInt64,
        resetGeneration: UInt64,
        traceEnabled: Bool,
        traceHeaders: MTLBuffer?,
        traceHeadersOffset: Int,
        bodyColliders: [ReferenceSyntheticColliderGPU],
        bodyColliderMeta: [SpringBoneReferenceState.SyntheticColliderMeta],
        chainNames: [String?],
        traceTails: MTLBuffer?,
        traceTailsOffset: Int,
        segmentMeta: [SpringBoneReferenceState.SegmentMeta],
        totalTailEntries: Int
    ) {
        guard let outRotations, let outTailSnapshot, numBones > 0 else { return }
        let rotBytes = numBones * MemoryLayout<SIMD4<Float>>.stride
        let tailSnapBytes = numBones * 4 * MemoryLayout<SIMD3<Float>>.stride
        guard outRotationsOffset + rotBytes <= outRotations.length,
              outTailSnapshotOffset + tailSnapBytes <= outTailSnapshot.length else { return }

        let rotPtr = outRotations.contents()
            .advanced(by: outRotationsOffset)
            .bindMemory(to: SIMD4<Float>.self, capacity: numBones)
        let tailBase = outTailSnapshot.contents()
            .advanced(by: outTailSnapshotOffset)
            .bindMemory(to: SIMD3<Float>.self, capacity: numBones * 4)
        let refPrevPtr = tailBase
        let refCurrPtr = tailBase.advanced(by: numBones)
        let worldPrevPtr = tailBase.advanced(by: 2 * numBones)
        let worldCurrPtr = tailBase.advanced(by: 3 * numBones)

        let decodedTrace: [VRMSpringBoneReferenceSegmentTrace]
        if traceEnabled {
            decodedTrace = Self.decodeReferenceTrace(
                headersBuffer: traceHeaders,
                headersOffset: traceHeadersOffset,
                bodyColliders: bodyColliders,
                bodyColliderMeta: bodyColliderMeta,
                chainNames: chainNames,
                tailsBuffer: traceTails,
                tailsOffset: traceTailsOffset,
                worldPositions: UnsafeBufferPointer(start: worldCurrPtr, count: numBones),
                segmentMeta: segmentMeta,
                totalTailEntries: totalTailEntries
            )
        } else {
            decodedTrace = []
        }

        snapshotLock.lock()
        guard generation == physicsLayoutGeneration, resetGeneration == stateResetGeneration, frameID > latestCompletedFrame else {
            snapshotLock.unlock()
            return
        }

        if latestPositionsSnapshot.count != numBones {
            latestPositionsSnapshot = Array(repeating: .zero, count: numBones)
        }
        latestPositionsSnapshot.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: worldCurrPtr, count: numBones)
        }

        if latestPrevPositionsSnapshot.count != numBones {
            latestPrevPositionsSnapshot = Array(repeating: .zero, count: numBones)
        }
        latestPrevPositionsSnapshot.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: worldPrevPtr, count: numBones)
        }

        if referenceState.latestRotationsSnapshot.count != numBones {
            referenceState.latestRotationsSnapshot = Array(repeating: SIMD4<Float>(0, 0, 0, 1), count: numBones)
        }
        referenceState.latestRotationsSnapshot.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: rotPtr, count: numBones)
        }

        if referenceState.latestRefPrevTailsSnapshot.count != numBones {
            referenceState.latestRefPrevTailsSnapshot = Array(repeating: .zero, count: numBones)
        }
        if referenceState.latestRefCurrTailsSnapshot.count != numBones {
            referenceState.latestRefCurrTailsSnapshot = Array(repeating: .zero, count: numBones)
        }
        referenceState.latestRefPrevTailsSnapshot.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: refPrevPtr, count: numBones)
        }
        referenceState.latestRefCurrTailsSnapshot.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: refCurrPtr, count: numBones)
        }

        if traceEnabled {
            referenceState.latestTraceSnapshot = decodedTrace
        } else if !referenceState.latestTraceSnapshot.isEmpty {
            referenceState.latestTraceSnapshot.removeAll(keepingCapacity: true)
        }

        latestCompletedFrame = frameID
        publishSolverFrameLocked(frame, trace: trace)
        snapshotLock.unlock()
    }

    private static func decodeReferenceTrace(
        headersBuffer: MTLBuffer?,
        headersOffset: Int,
        bodyColliders: [ReferenceSyntheticColliderGPU],
        bodyColliderMeta: [SpringBoneReferenceState.SyntheticColliderMeta],
        chainNames: [String?],
        tailsBuffer: MTLBuffer?,
        tailsOffset: Int,
        worldPositions: UnsafeBufferPointer<SIMD3<Float>>,
        segmentMeta: [SpringBoneReferenceState.SegmentMeta],
        totalTailEntries: Int
    ) -> [VRMSpringBoneReferenceSegmentTrace] {
        guard let headersBuffer,
              let tailsBuffer,
              !segmentMeta.isEmpty,
              totalTailEntries > 0 else {
            return []
        }
        let headerCount = segmentMeta.count
        let contactsOffset = headersOffset + traceContactOffset(headerCount: headerCount)
        let capacity = headerCount * bodyColliders.count
        guard contactsOffset + capacity * MemoryLayout<ReferenceBodyContactTraceGPU>.stride <= headersBuffer.length,
              tailsOffset + totalTailEntries * MemoryLayout<SIMD3<Float>>.stride <= tailsBuffer.length else {
            return []
        }

        let headerPtr = headersBuffer.contents()
            .advanced(by: headersOffset)
            .bindMemory(to: ReferenceSegmentTraceHeaderGPU.self, capacity: headerCount)
        let contacts = headersBuffer.contents().advanced(by: contactsOffset)
            .bindMemory(to: ReferenceBodyContactTraceGPU.self, capacity: capacity)
        let tailPtr = tailsBuffer.contents()
            .advanced(by: tailsOffset)
            .bindMemory(to: SIMD3<Float>.self, capacity: totalTailEntries)

        var result: [VRMSpringBoneReferenceSegmentTrace] = []
        result.reserveCapacity(headerCount)

        for (i, meta) in segmentMeta.enumerated() {
            let hdr = headerPtr[i]
            let base = Int(hdr.tailOffset)
            let count = Int(hdr.colliderCount)
            guard base == meta.tailOffset, count == meta.colliderCount,
                  base + count < totalTailEntries,
                  worldPositions.indices.contains(meta.tailBoneIndex) else { continue }
            let before = tailPtr[base]
            var after: [SIMD3<Float>] = []
            after.reserveCapacity(count)
            for c in 0..<count {
                after.append(tailPtr[base + 1 + c])
            }
            let finalTail = after.last ?? before
            let output = worldPositions[meta.tailBoneIndex]
            var bodyContacts: [VRMSpringBoneBodyContactTrace] = []
            for j in 0..<min(Int(hdr.contactCount), bodyColliders.count) {
                let contact = contacts[i * bodyColliders.count + j]
                let index = Int(contact.colliderIndex)
                guard bodyColliders.indices.contains(index) else { continue }
                let colMeta = bodyColliderMeta.indices.contains(index) ? bodyColliderMeta[index] : nil
                bodyContacts.append(contact.decode(collider: bodyColliders[index], meta: colMeta, tail: output))
            }
            let chainName = chainNames.indices.contains(meta.chainIndex) ? chainNames[meta.chainIndex] : nil
            result.append(VRMSpringBoneReferenceSegmentTrace(
                chainIndex: meta.chainIndex,
                chainName: chainName,
                segmentIndex: meta.segmentIndex,
                headPosition: hdr.headPosition,
                boneLength: hdr.boneLength,
                tailBeforeColliders: before,
                tailsAfterEachCollider: after,
                finalTail: finalTail,
                postProtectionTail: output,
                bodyContacts: bodyContacts,
                postProtectionHead: worldPositions[meta.tailBoneIndex - 1]
            ))
        }
        return result
    }

    func writeReferenceBonesToNodes(model: VRMModel) {
        guard let layout = activeLayout,
              let buffers = model.springBoneBuffers else {
            return
        }

        snapshotLock.lock()
        let readyFrame = latestCompletedFrame
        let canApply = readyFrame > lastAppliedFrame
            && referenceState.latestRotationsSnapshot.count >= buffers.numBones
            && !referenceState.latestRotationsSnapshot.isEmpty
        if canApply {
            lastAppliedFrame = readyFrame
            if referenceState.writebackRotations.count != referenceState.latestRotationsSnapshot.count {
                referenceState.writebackRotations = referenceState.latestRotationsSnapshot
            } else {
                referenceState.writebackRotations.withUnsafeMutableBufferPointer { dst in
                    referenceState.latestRotationsSnapshot.withUnsafeBufferPointer { src in
                        if let base = dst.baseAddress, let source = src.baseAddress {
                            base.update(from: source, count: src.count)
                        }
                    }
                }
            }
        }
        snapshotLock.unlock()

        guard canApply else {
            skippedReadbacks += 1
            return
        }
        skippedReadbacks = 0

        performanceTracker?.beginPhase(.springReadback)
        defer { performanceTracker?.endPhase(.springReadback) }

        refreshWritebackCacheIfNeeded(layout: layout, boneCount: referenceState.writebackRotations.count)

        let rotCount = referenceState.writebackRotations.count
        let rankTable = referenceState.layoutChainTopologicalRank
        let orderedChains: [CachedWritebackChain]
        if referenceState.levelRanges.count > 1 && !rankTable.isEmpty {
            orderedChains = cachedWritebackChains.sorted { a, b in
                let ra = a.chainIndex < rankTable.count ? rankTable[a.chainIndex] : a.chainIndex
                let rb = b.chainIndex < rankTable.count ? rankTable[b.chainIndex] : b.chainIndex
                return ra < rb
            }
        } else {
            orderedChains = cachedWritebackChains
        }

        for chain in orderedChains {
            let nodes = chain.nodes
            let parents = chain.parents
            let globalIndices = chain.globalIndices
            let isNextDirectChild = chain.isNextDirectChild
            let lastIndex = nodes.count - 1

            for i in 0..<lastIndex {
                let currentNode = nodes[i]
                let nextNode = nodes[i + 1]
                let globalIndex = globalIndices[i]
                guard globalIndex < rotCount else { break }

                let v = referenceState.writebackRotations[globalIndex]
                if v.x.isFinite && v.y.isFinite && v.z.isFinite && v.w.isFinite {
                    let q = simd_quatf(vector: v)
                    if currentNode.rotation != q {
                        currentNode.rotation = q
                        currentNode.updateLocalMatrix()
                    }
                }

                propagateChainNode(
                    currentNode,
                    parent: parents[i],
                    nextChainNode: nextNode,
                    isDirectChild: isNextDirectChild[i]
                )
            }

            if lastIndex >= 0 {
                if let tipParent = parents[lastIndex] {
                    nodes[lastIndex].updateWorldTransformFromParent(tipParent.worldMatrix)
                } else {
                    nodes[lastIndex].updateWorldTransform()
                }
            }
        }
    }

    func warmupReferencePhysics(model: VRMModel, steps: Int) {
        waitForPendingFrame()
        currentFrameBufferSlot = 0
        lastExecutedIntegrationMode = integrationMode
        lastExecutedCollisionPolicy = effectiveCollisionPolicy
        referenceState.fixed60TimeAccumulator = 0
        referenceState.clearFixed60InterpolationHistory()

        guard let buffers = model.springBoneBuffers,
              let globalParams = model.springBoneGlobalParams,
              buffers.numBones > 0,
              let layout = resolveReferenceLayout(model: model, buffers: buffers) else {
            return
        }

        // Reset chain nodes to initialRotation and propagate transforms before seeding.
        for chain in layout.chains {
            for case let node? in chain.jointNodes {
                node.rotation = node.initialRotation
                node.updateLocalMatrix()
            }
            if let root = chain.jointNodes.first ?? nil {
                if let parent = root.parent {
                    root.updateWorldTransformFromParent(parent.worldMatrix)
                } else {
                    root.updateWorldTransform()
                }
            }
        }

        prepareAndSeedReferenceState(model: model, buffers: buffers, layout: layout)

        if steps > 0 {
            let numBones = buffers.numBones
            func readPositions() -> [SIMD3<Float>] {
                guard let posCurr = buffers.bonePosCurr, numBones > 0 else { return [] }
                let ptr = posCurr.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
                return Array(UnsafeBufferPointer(start: ptr, count: numBones))
            }
            let seedPositions = readPositions()

            let savedTraceFlag = captureReferenceTrace
            captureReferenceTrace = true
            do {
                var enc: MTLComputeCommandEncoder?
                updateReferenceCore(
                    model: model, buffers: buffers, globalParams: globalParams,
                    deltaTime: Self.fixed60SubstepDuration,
                    commandBuffer: nil, externalEncoder: &enc, ownsEncoderLifecycle: true,
                    warmupTicks: 1
                )
                waitForPendingFrame()
            }
            let firstStepPositions = readPositions()
            let firstStepTrace = readReferenceStepTraceNow()
            captureReferenceTrace = savedTraceFlag
            if !savedTraceFlag {
                ensureReferenceTraceBuffers(fullSize: false)
            }

            var remaining = steps - 1
            while remaining > 0 {
                let ticks = min(Self.maxFixed60SubstepsPerFrame, remaining)
                remaining -= ticks
                var enc: MTLComputeCommandEncoder?
                updateReferenceCore(
                    model: model, buffers: buffers, globalParams: globalParams,
                    deltaTime: Double(ticks) * Self.fixed60SubstepDuration,
                    commandBuffer: nil, externalEncoder: &enc, ownsEncoderLifecycle: true,
                    warmupTicks: ticks
                )
                waitForPendingFrame()
            }
            if !savedTraceFlag {
                snapshotLock.withLock {
                    referenceState.latestTraceSnapshot.removeAll(keepingCapacity: true)
                }
            }

            let settledPositions = readPositions()
            let warmupDisplacements = Self.computeWarmupDisplacements(
                layout: layout,
                chainRanges: chainRanges,
                seedPositions: seedPositions,
                firstStepPositions: firstStepPositions,
                settledPositions: settledPositions,
                firstStepTrace: firstStepTrace
            )
            snapshotLock.withLock {
                referenceState.latestWarmupDisplacements = warmupDisplacements
            }
            for item in warmupDisplacements where (item.primaryBodyContact?.correctionDistance ?? 0) >= 0.005 {
                let contact = item.primaryBodyContact
                let chainLabel = item.chainName ?? "#\(item.chainIndex)"
                let colLabel = contact?.colliderNodeName ?? "#\(contact?.colliderIndex ?? -1)"
                let shapeLabel = contact?.colliderShape?.rawValue ?? "collider"
                vrmLogPhysics(
                    String(
                        format: "[SpringBone] Warm-up displacement on chain %d (%@): first=%.1f mm, settled=%.1f mm via synthetic collider %d (%@ %@, corr=%.1f mm)",
                        item.chainIndex, chainLabel,
                        item.firstStepDisplacement * 1000,
                        item.settledDisplacement * 1000,
                        contact?.colliderIndex ?? -1, colLabel, shapeLabel,
                        (contact?.correctionDistance ?? 0) * 1000
                    )
                )
            }

            // Zero velocity at the settled pose (prevTail = currTail, bonePosPrev = bonePosCurr).
            if let prevTail = referenceState.prevTailBuffer,
               let currTail = referenceState.currTailBuffer,
               let posPrev = buffers.bonePosPrev,
               let posCurr = buffers.bonePosCurr {
                let bytes = MemoryLayout<SIMD3<Float>>.stride * numBones
                prevTail.contents().copyMemory(from: currTail.contents(), byteCount: bytes)
                posPrev.contents().copyMemory(from: posCurr.contents(), byteCount: bytes)
                snapshotLock.lock()
                if referenceState.latestRefCurrTailsSnapshot.count == numBones {
                    referenceState.latestRefPrevTailsSnapshot = referenceState.latestRefCurrTailsSnapshot
                }
                if latestPositionsSnapshot.count == numBones {
                    latestPrevPositionsSnapshot = latestPositionsSnapshot
                }
                snapshotLock.unlock()
            }

            writeReferenceBonesToNodes(model: model)
        } else {
            snapshotLock.withLock {
                referenceState.latestWarmupDisplacements.removeAll(keepingCapacity: true)
            }
            seedSolverSnapshot(model: model)
        }
        referenceState.fixed60TimeAccumulator = 0
        referenceState.airflowPhase = 0
        referenceState.prevFixed60ExternalVelocity = .zero
        referenceState.prevChainUnrepVelocities.removeAll(keepingCapacity: true)
        referenceState.prevFrameUnrepVelocities.removeAll(keepingCapacity: true)
        referenceState.prevChainUnrepSeeded.removeAll(keepingCapacity: true)
        captureFixed60BaselineTransforms()
    }

    private static let warmupDisplacementReportThreshold: Float = 0.005

    private static func computeWarmupDisplacements(
        layout: ComposedSpringBoneLayout,
        chainRanges: [Range<Int>],
        seedPositions: [SIMD3<Float>],
        firstStepPositions: [SIMD3<Float>],
        settledPositions: [SIMD3<Float>],
        firstStepTrace: [VRMSpringBoneReferenceSegmentTrace]
    ) -> [VRMSpringBoneWarmupDisplacement] {
        guard seedPositions.count == firstStepPositions.count,
              seedPositions.count == settledPositions.count else { return [] }

        var traceByChain: [Int: [VRMSpringBoneReferenceSegmentTrace]] = [:]
        for seg in firstStepTrace {
            traceByChain[seg.chainIndex, default: []].append(seg)
        }

        var results: [VRMSpringBoneWarmupDisplacement] = []
        for (chainIdx, chain) in layout.chains.enumerated() where chainIdx < chainRanges.count {
            let range = chainRanges[chainIdx]
            guard range.count >= 2, range.upperBound <= seedPositions.count else { continue }
            var maxFirst: Float = 0
            var maxSettled: Float = 0
            var worstSegment = 0
            for offset in 1..<range.count {
                let b = range.lowerBound + offset
                let dFirst = simd_distance(firstStepPositions[b], seedPositions[b])
                let dSettled = simd_distance(settledPositions[b], seedPositions[b])
                if dFirst > maxFirst { maxFirst = dFirst }
                if dSettled > maxSettled {
                    maxSettled = dSettled
                    worstSegment = offset - 1
                }
            }
            guard max(maxFirst, maxSettled) >= warmupDisplacementReportThreshold else { continue }

            var primaryContact: VRMSpringBoneBodyContactTrace?
            var contactSegment: Int?
            if let segs = traceByChain[chainIdx] {
                for seg in segs {
                    for contact in seg.bodyContacts {
                        if let existing = primaryContact {
                            if contact.correctionDistance > existing.correctionDistance {
                                primaryContact = contact
                                contactSegment = seg.segmentIndex
                            }
                        } else {
                            primaryContact = contact
                            contactSegment = seg.segmentIndex
                        }
                    }
                }
            }
            results.append(VRMSpringBoneWarmupDisplacement(
                chainIndex: chainIdx,
                chainName: chain.name,
                sourceIsHost: chain.sourceIsHost,
                segmentIndex: contactSegment ?? worstSegment,
                firstStepDisplacement: maxFirst,
                settledDisplacement: maxSettled,
                primaryBodyContact: primaryContact
            ))
        }
        return results.sorted { lhs, rhs in
            if lhs.settledDisplacement != rhs.settledDisplacement {
                return lhs.settledDisplacement > rhs.settledDisplacement
            }
            if lhs.firstStepDisplacement != rhs.firstStepDisplacement {
                return lhs.firstStepDisplacement > rhs.firstStepDisplacement
            }
            return lhs.chainIndex < rhs.chainIndex
        }
    }
}
