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
    var _pad0: UInt32 = 0
}

struct ReferenceChainDescGPU: Sendable {
    var boneStart: UInt32
    var boneCount: UInt32
    var colliderStart: UInt32
    var colliderCount: UInt32
    var rootLiveTranslation: SIMD3<Float>
    var rootLiveScale: SIMD3<Float>
    var rootParentWorld: float4x4
    var centerToWorld: float4x4
    var worldToCenter: float4x4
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
    var _pad0: UInt32 = 0
    var initialLocalMatrix: float4x4
    var childRelativePrefix: float4x4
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
    var _pad0: UInt32 = 0
}

// MARK: - Reference State Container

final class SpringBoneReferenceState: @unchecked Sendable {
    struct ChainMeta {
        let boneStart: Int
        let boneCount: Int
        let colliderStart: Int
        let colliderCount: Int
        let rootNode: VRMNode?
        let centerNode: VRMNode?
    }

    struct SegmentMeta: Sendable {
        let chainIndex: Int
        let segmentIndex: Int
        let colliderCount: Int
        let tailOffset: Int
    }

    var builtLayoutGeneration: UInt64 = .max
    var builtSpringBoneRevision: UInt64 = .max
    var builtParentHierarchyRevision: UInt64 = .max

    var prevTailBuffer: MTLBuffer?
    var currTailBuffer: MTLBuffer?
    var outRotationsBuffer: MTLBuffer?
    var jointDescsBuffer: MTLBuffer?
    var chainColliderIndicesBuffer: MTLBuffer?
    var chainDescsBuffer: MTLBuffer?
    var collidersBuffer: MTLBuffer?
    var stepParamsBuffer: MTLBuffer?
    var traceHeadersBuffer: MTLBuffer?
    var traceTailsBuffer: MTLBuffer?

    var chainDescsStride: Int = 0
    var collidersStride: Int = 0
    var stepParamsStride: Int = 0

    var chainMeta: [ChainMeta] = []
    var authoredColliders: [ComposedCollider] = []
    var segmentMeta: [SegmentMeta] = []
    var totalTraceTailEntries: Int = 0

    var latestRotationsSnapshot: [SIMD4<Float>] = []
    var writebackRotations: [SIMD4<Float>] = []
    var latestTraceSnapshot: [VRMSpringBoneReferenceSegmentTrace] = []

    func clear() {
        builtLayoutGeneration = .max
        builtSpringBoneRevision = .max
        builtParentHierarchyRevision = .max
        prevTailBuffer = nil
        currTailBuffer = nil
        outRotationsBuffer = nil
        jointDescsBuffer = nil
        chainColliderIndicesBuffer = nil
        chainDescsBuffer = nil
        collidersBuffer = nil
        stepParamsBuffer = nil
        traceHeadersBuffer = nil
        traceTailsBuffer = nil
        chainDescsStride = 0
        collidersStride = 0
        stepParamsStride = 0
        chainMeta.removeAll(keepingCapacity: true)
        authoredColliders.removeAll(keepingCapacity: true)
        segmentMeta.removeAll(keepingCapacity: true)
        totalTraceTailEntries = 0
    }
}

// MARK: - SpringBoneComputeSystem Reference Integration Path

extension SpringBoneComputeSystem {
    private static let refBufferAlignment = 256

    private static func refAlignedStride(_ raw: Int) -> Int {
        guard raw > 0 else { return refBufferAlignment }
        return (raw + refBufferAlignment - 1) & ~(refBufferAlignment - 1)
    }

    /// Ensures the reference-mode GPU buffers match the current layout and are
    /// seeded from the model's current node transforms. Call this immediately
    /// after switching `integrationMode` to `.vrm1Reference` on an already-loaded
    /// model so frame 0's rest pose is captured before frame 1's pose is applied.
    func syncReferenceStateIfNeeded(model: VRMModel) {
        guard integrationMode == .vrm1Reference,
              let buffers = model.springBoneBuffers,
              buffers.numBones > 0 else {
            return
        }
        ensureReferenceState(model: model, buffers: buffers)
    }

    /// Reads the latest GPU reference trace snapshot captured by the completion
    /// handler. On the synchronous path (`waitForPendingFrame`), this reflects
    /// the frame that just ran.
    var latestReferenceStepTrace: [VRMSpringBoneReferenceSegmentTrace] {
        snapshotLock.withLock { referenceState.latestTraceSnapshot }
    }

    /// Reads the current reference step trace directly from the shared GPU
    /// trace buffers. Call only after the command buffer for the step has
    /// completed (`cb.waitUntilCompleted()` or `waitForPendingFrame()`).
    func readReferenceStepTraceNow() -> [VRMSpringBoneReferenceSegmentTrace] {
        Self.decodeReferenceTrace(
            headersBuffer: referenceState.traceHeadersBuffer,
            tailsBuffer: referenceState.traceTailsBuffer,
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
        seedReferenceTails(layout: layout, buffers: buffers)
    }

    private func ensureReferenceState(model: VRMModel, buffers: SpringBoneBuffers) {
        let hierarchyRev = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
        if referenceState.builtLayoutGeneration == physicsLayoutGeneration,
           referenceState.builtSpringBoneRevision == model.springBoneRevision,
           referenceState.builtParentHierarchyRevision == hierarchyRev,
           referenceState.prevTailBuffer != nil,
           referenceState.currTailBuffer != nil {
            return
        }
        if activeLayout == nil || referenceState.builtSpringBoneRevision != model.springBoneRevision {
            if let rebuilt = try? ComposedSpringBoneLayout.build(model: model),
               rebuilt.totalBones == buffers.numBones {
                activeLayout = rebuilt
            }
        }
        guard let layout = activeLayout, layout.totalBones == buffers.numBones else { return }
        let needsSeed = referenceState.builtLayoutGeneration != physicsLayoutGeneration
            || referenceState.prevTailBuffer == nil
            || referenceState.currTailBuffer == nil
        buildReferenceBuffers(model: model, buffers: buffers, layout: layout)
        if needsSeed {
            seedReferenceTails(layout: layout, buffers: buffers)
        }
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

        var jointDescs: [ReferenceJointDescGPU] = []
        jointDescs.reserveCapacity(numBones)
        var chainColliderIndices: [UInt32] = []
        var chainMeta: [SpringBoneReferenceState.ChainMeta] = []
        var segmentMeta: [SpringBoneReferenceState.SegmentMeta] = []
        chainMeta.reserveCapacity(layout.chains.count)

        var boneCursor = 0
        var traceTailCursor = 0

        for (chainIdx, chain) in layout.chains.enumerated() {
            guard !chain.jointNodes.isEmpty else { continue }
            let boneStart = boneCursor
            let boneCount = chain.jointNodes.count
            let colliderStart = chainColliderIndices.count
            for colIdx in chain.orderedColliderIndices {
                chainColliderIndices.append(UInt32(colIdx))
            }
            let colliderCount = chain.orderedColliderIndices.count

            chainMeta.append(SpringBoneReferenceState.ChainMeta(
                boneStart: boneStart,
                boneCount: boneCount,
                colliderStart: colliderStart,
                colliderCount: colliderCount,
                rootNode: chain.jointNodes.first.flatMap { $0 },
                centerNode: chain.centerNode
            ))

            for j in 0..<boneCount {
                let headNode = chain.jointNodes[j]
                let childNode = (j + 1 < boneCount) ? chain.jointNodes[j + 1] : nil
                let joint = chain.jointSettings[j]

                let (initialLocalChildPos, childRelativePrefix) = Self.computeReferenceChildGeometry(
                    head: headNode,
                    child: childNode
                )
                let childLen = simd_length(initialLocalChildPos)
                let boneAxis = childLen > 1e-6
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

                let initRot = headNode?.initialRotation ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                let initT = headNode?.initialTranslation ?? .zero
                let initS = headNode?.initialScale ?? SIMD3<Float>(repeating: 1)
                let initLocalMat = Self.composeReferenceTRS(
                    translation: initT,
                    rotation: initRot,
                    scale: initS
                )

                var traceHeaderIndex: UInt32 = 0
                var traceTailOffset: UInt32 = 0
                if j + 1 < boneCount {
                    traceHeaderIndex = UInt32(segmentMeta.count)
                    traceTailOffset = UInt32(traceTailCursor)
                    segmentMeta.append(SpringBoneReferenceState.SegmentMeta(
                        chainIndex: chainIdx,
                        segmentIndex: j,
                        colliderCount: colliderCount,
                        tailOffset: traceTailCursor
                    ))
                    traceTailCursor += 1 + colliderCount
                }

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
                    angleLimit: joint.angleLimit,
                    traceHeaderIndex: traceHeaderIndex,
                    traceTailOffset: traceTailOffset,
                    initialLocalMatrix: initLocalMat,
                    childRelativePrefix: childRelativePrefix
                ))

                boneCursor += 1
            }
        }

        let posBytes = MemoryLayout<SIMD3<Float>>.stride * numBones
        let rotBytes = MemoryLayout<SIMD4<Float>>.stride * numBones
        let jointBytes = MemoryLayout<ReferenceJointDescGPU>.stride * max(1, jointDescs.count)
        let colIdxBytes = MemoryLayout<UInt32>.stride * max(1, chainColliderIndices.count)

        let frames = SpringBoneBuffers.maxBufferedFrames
        let chainDescsStride = Self.refAlignedStride(MemoryLayout<ReferenceChainDescGPU>.stride * max(1, chainMeta.count))
        let collidersStride = Self.refAlignedStride(MemoryLayout<ReferenceColliderGPU>.stride * max(1, layout.authoredColliders.count))
        let stepParamsStride = Self.refAlignedStride(MemoryLayout<ReferenceStepParamsGPU>.stride)

        if referenceState.prevTailBuffer?.length != posBytes {
            referenceState.prevTailBuffer = device.makeBuffer(length: posBytes, options: [.storageModeShared])
            referenceState.prevTailBuffer?.label = "SpringBone RefPrevTail"
        }
        if referenceState.currTailBuffer?.length != posBytes {
            referenceState.currTailBuffer = device.makeBuffer(length: posBytes, options: [.storageModeShared])
            referenceState.currTailBuffer?.label = "SpringBone RefCurrTail"
        }
        if referenceState.outRotationsBuffer?.length != rotBytes {
            referenceState.outRotationsBuffer = device.makeBuffer(length: rotBytes, options: [.storageModeShared])
            referenceState.outRotationsBuffer?.label = "SpringBone RefOutRotations"
        }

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

        referenceState.chainDescsStride = chainDescsStride
        referenceState.collidersStride = collidersStride
        referenceState.stepParamsStride = stepParamsStride

        referenceState.chainDescsBuffer = device.makeBuffer(
            length: chainDescsStride * frames,
            options: [.storageModeShared]
        )
        referenceState.chainDescsBuffer?.label = "SpringBone RefChainDescs"

        referenceState.collidersBuffer = device.makeBuffer(
            length: collidersStride * frames,
            options: [.storageModeShared]
        )
        referenceState.collidersBuffer?.label = "SpringBone RefColliders"

        referenceState.stepParamsBuffer = device.makeBuffer(
            length: stepParamsStride * frames,
            options: [.storageModeShared]
        )
        referenceState.stepParamsBuffer?.label = "SpringBone RefStepParams"

        // Always allocate minimal placeholder trace buffers (1 element when tracing is off,
        // full size when tracing is enabled or lazily resized on enable) so Metal buffer
        // bindings 10 and 11 are always valid.
        referenceState.chainMeta = chainMeta
        referenceState.authoredColliders = layout.authoredColliders
        referenceState.segmentMeta = segmentMeta
        referenceState.totalTraceTailEntries = traceTailCursor
        ensureReferenceTraceBuffers(fullSize: captureReferenceTrace)

        referenceState.builtLayoutGeneration = physicsLayoutGeneration
        referenceState.builtSpringBoneRevision = model.springBoneRevision
        referenceState.builtParentHierarchyRevision = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
    }

    private func ensureReferenceTraceBuffers(fullSize: Bool) {
        let requiredHeaders = fullSize ? max(1, referenceState.segmentMeta.count) : 1
        let requiredTails = fullSize ? max(1, referenceState.totalTraceTailEntries) : 1
        let headerBytes = MemoryLayout<ReferenceSegmentTraceHeaderGPU>.stride * requiredHeaders
        let tailBytes = MemoryLayout<SIMD3<Float>>.stride * requiredTails

        if (referenceState.traceHeadersBuffer?.length ?? 0) < headerBytes {
            referenceState.traceHeadersBuffer = device.makeBuffer(length: headerBytes, options: [.storageModeShared])
            referenceState.traceHeadersBuffer?.label = "SpringBone RefTraceHeaders"
            if let buf = referenceState.traceHeadersBuffer {
                memset(buf.contents(), 0, headerBytes)
            }
        }
        if (referenceState.traceTailsBuffer?.length ?? 0) < tailBytes {
            referenceState.traceTailsBuffer = device.makeBuffer(length: tailBytes, options: [.storageModeShared])
            referenceState.traceTailsBuffer?.label = "SpringBone RefTraceTails"
            if let buf = referenceState.traceTailsBuffer {
                memset(buf.contents(), 0, tailBytes)
            }
        }
    }

    private static func computeReferenceChildGeometry(
        head: VRMNode?,
        child: VRMNode?
    ) -> (initialLocalChildPos: SIMD3<Float>, childRelativePrefix: float4x4) {
        guard let head, let child else {
            return (SIMD3<Float>(0, -0.07, 0), matrix_identity_float4x4)
        }
        if child.parent === head {
            return (child.initialTranslation, matrix_identity_float4x4)
        }
        // Walk from child.parent up to head to capture any skipped intermediate nodes.
        var intermediates: [VRMNode] = []
        var cursor = child.parent
        while let node = cursor, node !== head {
            intermediates.append(node)
            cursor = node.parent
        }
        if cursor === head {
            var prefix = matrix_identity_float4x4
            for node in intermediates.reversed() {
                prefix = prefix * Self.composeReferenceTRS(
                    translation: node.initialTranslation,
                    rotation: node.initialRotation,
                    scale: node.initialScale
                )
            }
            let pos4 = prefix * SIMD4<Float>(child.initialTranslation, 1.0)
            return (SIMD3<Float>(pos4.x, pos4.y, pos4.z), prefix)
        }
        // Fallback if hierarchy was disconnected: derive from bind world matrices.
        let headBindInv = VRMSkeletonRemapper.bindWorldMatrix(of: head).inverse
        let childBindPos = VRMSkeletonRemapper.bindWorldMatrix(of: child).columns.3
        let localPos4 = headBindInv * childBindPos
        return (SIMD3<Float>(localPos4.x, localPos4.y, localPos4.z), matrix_identity_float4x4)
    }

    private static func composeReferenceTRS(
        translation: SIMD3<Float>,
        rotation: simd_quatf,
        scale: SIMD3<Float>
    ) -> float4x4 {
        let x = rotation.imag.x
        let y = rotation.imag.y
        let z = rotation.imag.z
        let w = rotation.real
        let xx = x * x, yy = y * y, zz = z * z
        let xy = x * y, xz = x * z, yz = y * z
        let wx = w * x, wy = w * y, wz = w * z
        let col0 = SIMD4<Float>((1 - 2 * (yy + zz)) * scale.x, (2 * (xy + wz)) * scale.x, (2 * (xz - wy)) * scale.x, 0)
        let col1 = SIMD4<Float>((2 * (xy - wz)) * scale.y, (1 - 2 * (xx + zz)) * scale.y, (2 * (yz + wx)) * scale.y, 0)
        let col2 = SIMD4<Float>((2 * (xz + wy)) * scale.z, (2 * (yz - wx)) * scale.z, (1 - 2 * (xx + yy)) * scale.z, 0)
        let col3 = SIMD4<Float>(translation.x, translation.y, translation.z, 1)
        return float4x4(col0, col1, col2, col3)
    }

    private func seedReferenceTails(layout: ComposedSpringBoneLayout, buffers: SpringBoneBuffers) {
        let numBones = buffers.numBones
        guard numBones > 0,
              let prevTailBuf = referenceState.prevTailBuffer,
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
                posPrevPtr[boneIdx] = worldPos
                posCurrPtr[boneIdx] = worldPos
                let rot = jointNode?.rotation ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                outRotPtr[boneIdx] = rot.vector
                boneIdx += 1
            }
        }

        snapshotLock.lock()
        stateResetGeneration &+= 1
        latestPositionsSnapshot.removeAll(keepingCapacity: true)
        latestPrevPositionsSnapshot.removeAll(keepingCapacity: true)
        referenceState.latestRotationsSnapshot.removeAll(keepingCapacity: true)
        referenceState.latestTraceSnapshot.removeAll(keepingCapacity: true)
        latestCompletedFrame = 0
        lastAppliedFrame = 0
        snapshotLock.unlock()
    }

    func updateReferenceCore(
        model: VRMModel,
        buffers: SpringBoneBuffers,
        globalParams: SpringBoneGlobalParams,
        deltaTime: TimeInterval,
        commandBuffer: MTLCommandBuffer?,
        externalEncoder: inout MTLComputeCommandEncoder?,
        ownsEncoderLifecycle: Bool
    ) {
        if commandBuffer == nil {
            waitForPendingFrame()
            currentFrameBufferSlot = 0
        }

        ensureReferenceState(model: model, buffers: buffers)

        if requestPhysicsReset {
            if let layout = activeLayout {
                seedReferenceTails(layout: layout, buffers: buffers)
            }
            requestPhysicsReset = false
        }

        guard deltaTime > 0, !referenceState.chainMeta.isEmpty else {
            return
        }

        guard let pipeline = referenceStepPipeline,
              let prevTailBuf = referenceState.prevTailBuffer,
              let currTailBuf = referenceState.currTailBuffer,
              let outRotBuf = referenceState.outRotationsBuffer,
              let jointDescsBuf = referenceState.jointDescsBuffer,
              let chainColliderIndicesBuf = referenceState.chainColliderIndicesBuffer,
              let chainDescsBuf = referenceState.chainDescsBuffer,
              let collidersBuf = referenceState.collidersBuffer,
              let stepParamsBuf = referenceState.stepParamsBuffer else {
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
        let paramsOffset = frameSlot * referenceState.stepParamsStride
        let chainsOffset = frameSlot * referenceState.chainDescsStride
        let collidersOffset = frameSlot * referenceState.collidersStride

        // 1. Upload step params for this frame.
        var stepParams = ReferenceStepParamsGPU(
            externalForce: globalParams.gravity,
            deltaTime: Float(deltaTime),
            numChains: UInt32(referenceState.chainMeta.count),
            traceEnabled: captureReferenceTrace ? 1 : 0
        )
        stepParamsBuf.contents()
            .advanced(by: paramsOffset)
            .copyMemory(from: &stepParams, byteCount: MemoryLayout<ReferenceStepParamsGPU>.stride)

        // 2. Upload per-chain live root & center transforms.
        let chainPtr = chainDescsBuf.contents()
            .advanced(by: chainsOffset)
            .bindMemory(to: ReferenceChainDescGPU.self, capacity: referenceState.chainMeta.count)
        for (i, meta) in referenceState.chainMeta.enumerated() {
            let rootParentWorld = meta.rootNode?.parent?.worldMatrix ?? matrix_identity_float4x4
            let rootT = meta.rootNode?.translation ?? .zero
            let rootS = meta.rootNode?.scale ?? SIMD3<Float>(repeating: 1)
            let centerToWorld = meta.centerNode?.worldMatrix ?? matrix_identity_float4x4
            let worldToCenter = meta.centerNode != nil ? centerToWorld.inverse : matrix_identity_float4x4
            chainPtr[i] = ReferenceChainDescGPU(
                boneStart: UInt32(meta.boneStart),
                boneCount: UInt32(meta.boneCount),
                colliderStart: UInt32(meta.colliderStart),
                colliderCount: UInt32(meta.colliderCount),
                rootLiveTranslation: rootT,
                rootLiveScale: rootS,
                rootParentWorld: rootParentWorld,
                centerToWorld: centerToWorld,
                worldToCenter: worldToCenter
            )
        }

        // 3. Upload authored world-space colliders in exact composed order.
        if !referenceState.authoredColliders.isEmpty {
            let colPtr = collidersBuf.contents()
                .advanced(by: collidersOffset)
                .bindMemory(to: ReferenceColliderGPU.self, capacity: referenceState.authoredColliders.count)
            for (i, collider) in referenceState.authoredColliders.enumerated() {
                let wm = collider.node.worldMatrix
                switch collider.shape {
                case .sphere(let offset, let radius):
                    let p0 = wm * SIMD4<Float>(offset, 1.0)
                    colPtr[i] = ReferenceColliderGPU(
                        p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                        p1: .zero,
                        radius: radius,
                        shapeType: 0
                    )
                case .insideSphere(let offset, let radius):
                    let p0 = wm * SIMD4<Float>(offset, 1.0)
                    colPtr[i] = ReferenceColliderGPU(
                        p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                        p1: .zero,
                        radius: radius,
                        shapeType: 1
                    )
                case .capsule(let offset, let radius, let tail):
                    let p0 = wm * SIMD4<Float>(offset, 1.0)
                    let p1 = wm * SIMD4<Float>(tail, 1.0)
                    colPtr[i] = ReferenceColliderGPU(
                        p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                        p1: SIMD3<Float>(p1.x, p1.y, p1.z),
                        radius: radius,
                        shapeType: 2
                    )
                case .insideCapsule(let offset, let radius, let tail):
                    let p0 = wm * SIMD4<Float>(offset, 1.0)
                    let p1 = wm * SIMD4<Float>(tail, 1.0)
                    colPtr[i] = ReferenceColliderGPU(
                        p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                        p1: SIMD3<Float>(p1.x, p1.y, p1.z),
                        radius: radius,
                        shapeType: 3
                    )
                case .plane(let offset, let normal):
                    let p0 = wm * SIMD4<Float>(offset, 1.0)
                    let rawN4 = wm * SIMD4<Float>(normal, 0.0)
                    let rawN = SIMD3<Float>(rawN4.x, rawN4.y, rawN4.z)
                    let normN = simd_length(rawN) > 1e-6 ? simd_normalize(rawN) : SIMD3<Float>(0, 1, 0)
                    colPtr[i] = ReferenceColliderGPU(
                        p0: SIMD3<Float>(p0.x, p0.y, p0.z),
                        p1: normN,
                        radius: 0,
                        shapeType: 4
                    )
                }
            }
        }

        // 4. Encode single per-chain reference dispatch.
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

        computeEncoder.setComputePipelineState(pipeline)
        computeEncoder.setBuffer(buffers.bonePosPrev, offset: 0, index: 0)
        computeEncoder.setBuffer(buffers.bonePosCurr, offset: 0, index: 1)
        computeEncoder.setBuffer(prevTailBuf, offset: 0, index: 2)
        computeEncoder.setBuffer(currTailBuf, offset: 0, index: 3)
        computeEncoder.setBuffer(outRotBuf, offset: 0, index: 4)
        computeEncoder.setBuffer(stepParamsBuf, offset: paramsOffset, index: 5)
        computeEncoder.setBuffer(chainDescsBuf, offset: chainsOffset, index: 6)
        computeEncoder.setBuffer(jointDescsBuf, offset: 0, index: 7)
        computeEncoder.setBuffer(chainColliderIndicesBuf, offset: 0, index: 8)
        computeEncoder.setBuffer(collidersBuf, offset: collidersOffset, index: 9)
        computeEncoder.setBuffer(traceHeadersBuf, offset: 0, index: 10)
        computeEncoder.setBuffer(traceTailsBuf, offset: 0, index: 11)

        let chainCount = referenceState.chainMeta.count
        let tgWidth = max(1, min(chainCount <= 32 ? 32 : 64, pipeline.maxTotalThreadsPerThreadgroup))
        Self.dispatchCompute(
            computeEncoder,
            threadsPerGrid: MTLSize(width: chainCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgWidth, height: 1, depth: 1),
            supportsNonUniformThreadgroups: supportsNonUniformThreadgroups
        )

        if endEncoderHere {
            computeEncoder.endEncoding()
            if usingSharedBuffer {
                externalEncoder = nil
            }
        }

        // 5. Register readback completion handler.
        simulationFrameCounter &+= 1
        let frameID = simulationFrameCounter
        let capturedBonePosCurr = buffers.bonePosCurr
        let capturedBonePosPrev = buffers.bonePosPrev
        let capturedOutRotations = outRotBuf
        let capturedNumBones = buffers.numBones
        let capturedTraceEnabled = captureReferenceTrace
        let capturedTraceHeaders = traceHeadersBuf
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
            self.captureReferenceCompletedState(
                bonePosCurr: capturedBonePosCurr,
                bonePosPrev: capturedBonePosPrev,
                outRotations: capturedOutRotations,
                numBones: capturedNumBones,
                frameID: frameID,
                generation: capturedGeneration,
                resetGeneration: capturedResetGeneration,
                traceEnabled: capturedTraceEnabled,
                traceHeaders: capturedTraceHeaders,
                traceTails: capturedTraceTails,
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
        bonePosCurr: MTLBuffer?,
        bonePosPrev: MTLBuffer?,
        outRotations: MTLBuffer?,
        numBones: Int,
        frameID: UInt64,
        generation: UInt64,
        resetGeneration: UInt64,
        traceEnabled: Bool,
        traceHeaders: MTLBuffer?,
        traceTails: MTLBuffer?,
        segmentMeta: [SpringBoneReferenceState.SegmentMeta],
        totalTailEntries: Int
    ) {
        guard let bonePosCurr, let outRotations, numBones > 0 else { return }

        let currPtr = bonePosCurr.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
        let rotPtr = outRotations.contents().bindMemory(to: SIMD4<Float>.self, capacity: numBones)

        let decodedTrace: [VRMSpringBoneReferenceSegmentTrace]
        if traceEnabled {
            decodedTrace = Self.decodeReferenceTrace(
                headersBuffer: traceHeaders,
                tailsBuffer: traceTails,
                segmentMeta: segmentMeta,
                totalTailEntries: totalTailEntries
            )
        } else {
            decodedTrace = []
        }

        snapshotLock.lock()
        guard generation == physicsLayoutGeneration, resetGeneration == stateResetGeneration else {
            snapshotLock.unlock()
            return
        }

        if latestPositionsSnapshot.count != numBones {
            latestPositionsSnapshot = Array(repeating: .zero, count: numBones)
        }
        latestPositionsSnapshot.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: currPtr, count: numBones)
        }

        if let bonePosPrev {
            let prevPtr = bonePosPrev.contents().bindMemory(to: SIMD3<Float>.self, capacity: numBones)
            if latestPrevPositionsSnapshot.count != numBones {
                latestPrevPositionsSnapshot = Array(repeating: .zero, count: numBones)
            }
            latestPrevPositionsSnapshot.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.update(from: prevPtr, count: numBones)
            }
        }

        if referenceState.latestRotationsSnapshot.count != numBones {
            referenceState.latestRotationsSnapshot = Array(repeating: SIMD4<Float>(0, 0, 0, 1), count: numBones)
        }
        referenceState.latestRotationsSnapshot.withUnsafeMutableBufferPointer { dst in
            dst.baseAddress?.update(from: rotPtr, count: numBones)
        }

        if traceEnabled {
            referenceState.latestTraceSnapshot = decodedTrace
        } else if !referenceState.latestTraceSnapshot.isEmpty {
            referenceState.latestTraceSnapshot.removeAll(keepingCapacity: true)
        }

        latestCompletedFrame = frameID
        snapshotLock.unlock()
    }

    private static func decodeReferenceTrace(
        headersBuffer: MTLBuffer?,
        tailsBuffer: MTLBuffer?,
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
        guard headersBuffer.length >= headerCount * MemoryLayout<ReferenceSegmentTraceHeaderGPU>.stride,
              tailsBuffer.length >= totalTailEntries * MemoryLayout<SIMD3<Float>>.stride else {
            return []
        }

        let headerPtr = headersBuffer.contents().bindMemory(
            to: ReferenceSegmentTraceHeaderGPU.self,
            capacity: headerCount
        )
        let tailPtr = tailsBuffer.contents().bindMemory(
            to: SIMD3<Float>.self,
            capacity: totalTailEntries
        )

        var result: [VRMSpringBoneReferenceSegmentTrace] = []
        result.reserveCapacity(headerCount)

        for (i, meta) in segmentMeta.enumerated() {
            let hdr = headerPtr[i]
            let base = Int(hdr.tailOffset)
            let count = Int(hdr.colliderCount)
            guard base >= 0, base + count < totalTailEntries else { continue }
            let before = tailPtr[base]
            var after: [SIMD3<Float>] = []
            after.reserveCapacity(count)
            for c in 0..<count {
                after.append(tailPtr[base + 1 + c])
            }
            let finalTail = after.last ?? before
            result.append(VRMSpringBoneReferenceSegmentTrace(
                chainIndex: meta.chainIndex,
                segmentIndex: meta.segmentIndex,
                headPosition: hdr.headPosition,
                boneLength: hdr.boneLength,
                tailBeforeColliders: before,
                tailsAfterEachCollider: after,
                finalTail: finalTail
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
        for chain in cachedWritebackChains {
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

        guard let buffers = model.springBoneBuffers,
              let globalParams = model.springBoneGlobalParams,
              buffers.numBones > 0,
              let layout = activeLayout else {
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
            let warmupDelta: TimeInterval = 1.0 / 60.0
            for _ in 0..<steps {
                var enc: MTLComputeCommandEncoder?
                updateReferenceCore(
                    model: model,
                    buffers: buffers,
                    globalParams: globalParams,
                    deltaTime: warmupDelta,
                    commandBuffer: nil,
                    externalEncoder: &enc,
                    ownsEncoderLifecycle: true
                )
                waitForPendingFrame()
            }

            // Zero velocity at the settled pose (prevTail = currTail, bonePosPrev = bonePosCurr).
            let numBones = buffers.numBones
            if let prevTail = referenceState.prevTailBuffer,
               let currTail = referenceState.currTailBuffer,
               let posPrev = buffers.bonePosPrev,
               let posCurr = buffers.bonePosCurr {
                let bytes = MemoryLayout<SIMD3<Float>>.stride * numBones
                prevTail.contents().copyMemory(from: currTail.contents(), byteCount: bytes)
                posPrev.contents().copyMemory(from: posCurr.contents(), byteCount: bytes)
            }

            writeReferenceBonesToNodes(model: model)
        }
    }
}
