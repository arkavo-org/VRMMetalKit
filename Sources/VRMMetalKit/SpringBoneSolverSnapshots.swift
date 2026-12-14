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

private extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3<Float>(x, y, z) }
}

/// Immutable layout data shared by in-flight frames. No scene nodes are
/// accessed from a Metal completion handler or a diagnostic getter.
struct SpringBoneSolverGeometry: Sendable {
    struct Joint: Sendable {
        let rotation: simd_quatf
        let scale: SIMD3<Float>
        let local: float4x4
        let child: SIMD3<Float>
        let prefix: float4x4
        let pbdRestAxis: SIMD3<Float>
    }

    var joints: [Joint] = []
    var names: [String?] = []
    var ranges: [Range<Int>] = []
    var restLengths: [Float] = []
}

struct SpringBoneSolverRoot: Sendable {
    let parent: float4x4
    let translation: SIMD3<Float>
    let scale: SIMD3<Float>

    init(parent: float4x4, translation: SIMD3<Float>, scale: SIMD3<Float>) {
        self.parent = parent
        self.translation = translation
        self.scale = scale
    }

    init(_ node: VRMNode?) {
        self.init(parent: node?.parent?.worldMatrix ?? matrix_identity_float4x4,
                  translation: node?.translation ?? .zero, scale: node?.scale ?? SIMD3<Float>(repeating: 1))
    }
}

struct SpringBoneSolverFrame: Sendable {
    let geometry: SpringBoneSolverGeometry
    let mode: VRMSpringBoneIntegrationMode
    let roots: [SpringBoneSolverRoot]

    func materialize(
        current: [SIMD3<Float>],
        previous: [SIMD3<Float>],
        rotations: [SIMD4<Float>]
    ) -> [VRMSpringBoneChainSolverSnapshot] {
        guard current.count == geometry.joints.count, previous.count == current.count,
              roots.count == geometry.ranges.count else { return [] }
        var snapshots: [VRMSpringBoneChainSolverSnapshot] = []
        snapshots.reserveCapacity(roots.count)
        for (index, range) in geometry.ranges.enumerated() {
            let root = roots[index]
            var restParent = root.parent
            var solvedParent = root.parent
            var orientation = SpringBoneComputeSystem.parentRotation(root.parent)
            var rest: [SIMD3<Float>] = []
            var axes: [SIMD3<Float>] = []
            var lengths = Array(geometry.restLengths[range])
            rest.reserveCapacity(range.count)
            axes.reserveCapacity(range.count)
            for i in range {
                let joint = geometry.joints[i]
                let isRoot = i == range.lowerBound
                let local = isRoot ? SpringBoneComputeSystem.composeAffineTRS(
                    translation: root.translation, rotation: joint.rotation, scale: root.scale
                ) : joint.local
                let restWorld = restParent * local
                rest.append(restWorld.columns.3.xyz)
                guard i + 1 < range.upperBound else { continue }
                restParent = restWorld * joint.prefix

                if mode.usesReferenceSolver {
                    let initial = solvedParent * local
                    let offset = (initial * SIMD4<Float>(joint.child, 0)).xyz
                    let radius = simd_length(offset)
                    axes.append(radius > 1e-7 ? offset / radius : SIMD3<Float>(0, -1, 0))
                    lengths[i + 1 - range.lowerBound] = radius
                    if i < rotations.count {
                        let rotation = simd_quatf(vector: rotations[i])
                        let scale = isRoot ? root.scale : joint.scale
                        let solved = SpringBoneComputeSystem.composeAffineTRS(
                            translation: local.columns.3.xyz, rotation: rotation, scale: scale
                        )
                        solvedParent = solvedParent * solved * joint.prefix
                    } else {
                        solvedParent = restParent
                    }
                } else {
                    let axis = simd_normalize(simd_act(orientation, joint.pbdRestAxis))
                    axes.append(axis)
                    let delta = current[i + 1] - current[i]
                    if simd_length_squared(delta) > 1e-12 {
                        let swing = SpringBoneComputeSystem.quaternionFromTo(from: axis, to: delta)
                        orientation = simd_normalize(swing * orientation)
                    }
                }
            }
            snapshots.append(VRMSpringBoneChainSolverSnapshot(
                chainIndex: index, chainName: geometry.names[index], integrationMode: mode,
                worldPositions: Array(current[range]), previousWorldPositions: Array(previous[range]),
                restWorldPositions: rest, segmentBindDirections: axes, restLengths: lengths
            ))
        }
        return snapshots
    }
}

struct SpringBoneTraceFrame: Sendable {
    let generation: UInt64
    var sample: VRMSpringBoneSolverTraceSample
}

extension SpringBoneComputeSystem {
    static func parentRotation(_ world: float4x4) -> simd_quatf {
        simd_normalize(simd_quatf(float3x3(world.columns.0.xyz, world.columns.1.xyz, world.columns.2.xyz)))
    }

    func solverRoots() -> [SpringBoneSolverRoot] {
        guard let layout = activeLayout else { return [] }
        return layout.chains.map { SpringBoneSolverRoot($0.jointNodes.first ?? nil) }
    }

    /// Used only after synchronous load, warmup or rebuild, while the CPU owns the buffers.
    func seedSolverSnapshot(model: VRMModel) {
        guard let buffers = model.springBoneBuffers, buffers.numBones > 0,
              let curr = buffers.bonePosCurr, let prev = buffers.bonePosPrev else { return }
        let frame = SpringBoneSolverFrame(geometry: solverGeometry, mode: integrationMode, roots: solverRoots())
        let count = buffers.numBones
        func read(_ buffer: MTLBuffer) -> [SIMD3<Float>] {
            let ptr = buffer.contents().bindMemory(to: SIMD3<Float>.self, capacity: count)
            return Array(UnsafeBufferPointer(start: ptr, count: count))
        }
        snapshotLock.withLock {
            if latestCompletedFrame == 0 {
                latestPositionsSnapshot = read(curr)
                latestPrevPositionsSnapshot = read(prev)
            }
            publishSolverFrameLocked(frame, trace: nil)
        }
    }

    func latestSolverSnapshot() -> [VRMSpringBoneChainSolverSnapshot] {
        snapshotLock.withLock { solverSnapshotLocked() }
    }

    private func solverSnapshotLocked() -> [VRMSpringBoneChainSolverSnapshot] {
        if let frame = latestSolverFrame {
            latestSolverSnapshotCache = frame.materialize(
                current: latestPositionsSnapshot, previous: latestPrevPositionsSnapshot,
                rotations: referenceState.latestRotationsSnapshot
            )
            latestSolverFrame = nil
        }
        return latestSolverSnapshotCache
    }

    func invalidateSolverSnapshotLocked() {
        latestSolverFrame = nil
        latestSolverSnapshotCache = []
    }

    func publishSolverFrameLocked(_ frame: SpringBoneSolverFrame, trace: SpringBoneTraceFrame?) {
        latestSolverFrame = frame
        latestSolverSnapshotCache = []
        if let trace { appendTraceLocked(trace) }
    }

    func beginSolverTraceFrame(deltaTime: TimeInterval) {
        pendingSolverTrace = snapshotLock.withLock {
            solverTraceElapsed += deltaTime
            return SpringBoneTraceFrame(
                generation: solverTraceGeneration,
                sample: VRMSpringBoneSolverTraceSample(
                    time: solverTraceElapsed, deltaTime: deltaTime, integrationMode: integrationMode,
                    quality: quality, substepsExecuted: 0, chains: []
                )
            )
        }
    }

    func traceForCompletedStep(substeps: Int) -> SpringBoneTraceFrame? {
        guard var trace = pendingSolverTrace else { return nil }
        trace.sample.substepsExecuted = substeps
        return trace
    }

    func clearSolverTrace() {
        snapshotLock.withLock {
            solverTraceGeneration &+= 1
            solverTraceElapsed = 0
            solverTrace.removeAll(keepingCapacity: true)
        }
    }

    private func appendTraceLocked(_ frame: SpringBoneTraceFrame) {
        guard frame.generation == solverTraceGeneration else { return }
        var sample = frame.sample
        sample.chains = solverSnapshotLocked()
        solverTrace.append(sample)
    }

    /// A zero-tick presentation frame reuses the last completed tick. On the
    /// shared queue it must wait its turn behind any earlier GPU work.
    func recordIdleSolverFrame(_ trace: SpringBoneTraceFrame, commandBuffer: MTLCommandBuffer?) {
        let (layout, reset) = snapshotLock.withLock { (physicsLayoutGeneration, stateResetGeneration) }
        guard let commandBuffer else {
            snapshotLock.withLock { appendTraceLocked(trace) }
            return
        }
        commandBuffer.addCompletedHandler { [weak self] buffer in
            guard let self, buffer.status == .completed else { return }
            self.snapshotLock.withLock {
                guard layout == self.physicsLayoutGeneration, reset == self.stateResetGeneration else { return }
                self.appendTraceLocked(trace)
            }
        }
    }
}
