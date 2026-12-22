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


import Foundation
@preconcurrency import Metal
import simd
import Synchronization

/// GPU SpringBone integration. The render thread owns simulation inputs and
/// dispatch. GPU completion publishes immutable, generation-checked snapshots
/// under `snapshotLock` so a rebuild or reset cannot consume stale results.
final class SpringBoneComputeSystem: @unchecked Sendable {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let supportsNonUniformThreadgroups: Bool

    var referenceStepPipeline: MTLComputePipelineState?
    var referenceRingChordsPipeline: MTLComputePipelineState?

    var integrationMode: VRMSpringBoneIntegrationMode = .vrm1Fixed60
    /// Integration mode that last ran on this compute system; used inside
    /// `updateCore` to detect mode switches and transition solver state cleanly.
    var lastExecutedIntegrationMode: VRMSpringBoneIntegrationMode = .vrm1Fixed60
    /// Selects the collision-protection policy independently of `integrationMode`.
    /// Changes take effect cleanly on the next simulation, populate, or warmup step.
    var collisionPolicy: VRMSpringBoneCollisionPolicy = .automatic
    /// Concrete collision policy (`.standard` or `.enhanced`) active for the
    /// current `integrationMode`.
    var effectiveCollisionPolicy: VRMSpringBoneCollisionPolicy {
        collisionPolicy.resolved(for: integrationMode)
    }
    /// Concrete collision policy that last ran on this compute system.
    var lastExecutedCollisionPolicy: VRMSpringBoneCollisionPolicy = .enhanced
    /// Controls how `characterVelocity` / `externalVelocity` generates relative airflow
    /// during fixed-60 playback.
    var locomotionAirflowMode: VRMSpringBoneLocomotionAirflowMode = .automatic
    /// Per-chain runtime travel limits keyed by composed chain index, enforced on
    /// the final pose after collision and length projection across all modes.
    var chainTravelLimits: [Int: VRMSpringBoneChainTravelLimit] = [:]
    /// Monotonic revision bumped whenever `chainTravelLimits` changes.
    var travelLimitsRevision: UInt64 = 0
    private var previousTravelLimitsRevisionForSleep: UInt64 = 0
    /// Substep count executed on the most recent `updateCore` / `updateReferenceCore` call.
    var lastExecutedSubstepCount: Int = 0
    var solverGeometry = SpringBoneSolverGeometry()
    var pendingSolverTrace: SpringBoneTraceFrame?
    // Published frame and trace history are protected by snapshotLock.
    var latestSolverFrame: SpringBoneSolverFrame?
    var solverTraceGeneration: UInt64 = 0
    var solverTraceElapsed: TimeInterval = 0
    var solverTrace: [VRMSpringBoneSolverTraceSample] = []
    var latestSolverSnapshotCache: [VRMSpringBoneChainSolverSnapshot] = []
    /// Tracks whether the one-time diagnostic warning for `.enhanced` on a model
    /// loaded with `augmentSpringBoneColliders: false` has fired for the active load.
    internal private(set) var warnedAugmentationOptOut: Bool = false
    internal private(set) var augmentationOptOutWarningCount: Int = 0
    /// When `true` in reference solver modes, records pre-collider and per-collider
    /// length-projected tail positions for each segment into `latestReferenceStepTrace`.
    var captureReferenceTrace: Bool = false
    /// GPU buffers and metadata owned by the reference solver path.
    let referenceState = SpringBoneReferenceState()

    private var ringChainComponents: [[Int]] = []
    private(set) var garmentMasks: [VRMRenderer.PreSkinStreamKey: MTLBuffer] = [:]
    private var garmentThighs: [VRMCollider] = []

    /// Use the same generated thighs as the solver, including the load-time opt-out.
    func garmentContacts(model: VRMModel) -> [SIMD4<Float>] {
        guard !garmentMasks.isEmpty, let rig = model.humanoid,
              let hip = rig.getBoneNode(.hips).flatMap({ model.nodes[safe: $0] }),
              let head = rig.getBoneNode(.head).flatMap({ model.nodes[safe: $0] }) else { return [] }
        let down = simd_normalize(hip.worldPosition - head.worldPosition)
        var contacts: [SIMD4<Float>] = []
        for thigh in garmentThighs {
            guard let c = SpringBoneContactColliderSet.worldCapsule(thigh, model: model) else { continue }
            // Ease in between 26° and 50° of flexion relative to the torso.
            // Hanging fabric retains the original vertex-stage path at rest.
            let cosine = simd_dot(down, simd_normalize(c.p1 - c.p0))
            guard cosine < 0.90 else { continue }
            let weight = simd_clamp((0.90 - cosine) / 0.25, 0, 1)
            contacts.append(SIMD4(c.p0, c.radius * weight))
            contacts.append(SIMD4(c.p1, 0))
        }
        return contacts
    }

    /// Reserved collider-group index for cross-avatar FOREIGN colliders (design
    /// §7). Distinct from the synthetic group so foreign colliders stay OUT of
    /// the synthetic group's swept-CCD scoping (foreign contact is discrete).
    /// `colliderGroups.count + 1`, set at populate time; `0xFFFFFFFF` when the
    /// model has too many authored collider groups to safely reserve the slot
    /// (see the aliasing guard in `populateSpringBoneData`).
    private var foreignColliderGroupIndex: UInt32 = 0xFFFFFFFF
    var hasForeignColliderGroup: Bool { foreignColliderGroupIndex != 0xFFFFFFFF }
    enum IgnoredCrowdReason: Hashable {
        case standardPolicy
        case noReservedGroup
    }
    private(set) var warnedCrowdReasons: Set<IgnoredCrowdReason> = []

    /// Eligible inputs before spatial culling.
    var activeForeignSpheres: Int = 0
    var activeForeignCapsules: Int = 0
    /// This frame's foreign colliders, set by the coordinator each frame. The
    /// replace-or-clear contract is total over frames: every frame either
    /// replaces (non-empty) or clears (empty). Never accumulates (design §4.1).
    var pendingForeignSnapshot: ForeignColliderSnapshot = ForeignColliderSnapshot()
    private(set) var peerArmContacts: [PeerArmContact] = []
    /// This frame's EXTERNAL colliders (rigid-body props, external physics), set by
    /// `setExternalColliders`. An independent second foreign source: unioned with
    /// `pendingForeignSnapshot` at upload so an avatar can feel both
    /// cross-avatar contact and props in the same frame, and props work standalone
    /// with no contact group. Same replace-or-clear contract.
    var pendingExternalColliders: ForeignColliderSnapshot = ForeignColliderSnapshot()
    private var lastRootPositions: [SIMD3<Float>] = []
    private let teleportationThreshold: Float = 1.0  // 1 meter threshold (base, scaled by model size)
    private var targetRootPositions: [SIMD3<Float>] = []
    var currentFrameBufferSlot: Int = 0
    private var targetSphereColliders: [SphereCollider] = []
    private var targetCapsuleColliders: [CapsuleCollider] = []
    private var targetPlaneColliders: [PlaneCollider] = []
    private struct CachedSphereEntry {
        let node: VRMNode
        let offset: SIMD3<Float>
        let radius: Float
        let groupMask: UInt32
        let inside: Bool
        let isSynthetic: Bool
    }
    private struct CachedCapsuleEntry {
        let node: VRMNode
        let offset: SIMD3<Float>
        let tail: SIMD3<Float>
        let radius: Float
        let groupMask: UInt32
        let inside: Bool
        let isSynthetic: Bool
    }
    private struct CachedPlaneEntry {
        let node: VRMNode
        let offset: SIMD3<Float>
        let normal: SIMD3<Float>
        let groupMask: UInt32
    }
    private var cachedCacheModelID: ObjectIdentifier?
    private var cachedSpringBoneRevision: UInt64 = .max
    private var cachedParentHierarchyRevision: UInt64 = .max
    private var cachedRootNodes: [VRMNode] = []
    private var cachedSphereColliders: [CachedSphereEntry] = []
    private var cachedCapsuleColliders: [CachedCapsuleEntry] = []
    private var cachedPlaneColliders: [CachedPlaneEntry] = []
    // Reused scratch buffers for sleep/wake checks to avoid per-frame heap allocations.
    private var wakeMaskScratch: [Bool] = []
    private var wakeVelocitiesScratch: [Float] = []
    private var wakeMovedRootFlags: [Bool] = []

    // Cached model scale for scale-aware thresholds
    private var cachedModelScale: Float = 1.0

    // MARK: - Sleep gate state

    var chainRanges: [Range<Int>] = []
    /// Per-chain collider-group masks.
    internal private(set) var chainColliderMasks: [UInt32] = []
    /// Monotonically incremented on every layout rebuild under `snapshotLock` so
    /// in-flight async GPU completion handlers from an earlier layout are cleanly
    /// discarded even on the shared command-buffer path where `waitForPendingFrame()`
    /// is a no-op.
    internal var physicsLayoutGeneration: UInt64 = 0
    /// Currently active composed host + cosmetic SpringBone layout.
    internal var activeLayout: ComposedSpringBoneLayout?
    /// Layout last committed to GPU buffers by `populateSpringBoneData`; used by
    /// `captureDynamicRebuildSnapshot` so intermediate cache refreshes can never
    /// desynchronize snapshot capture from allocated buffers.
    internal var committedLayout: ComposedSpringBoneLayout?
    /// Honest sleep/wake policy. Velocities come from completed GPU snapshots.
    private var lastSleepSample: UInt64 = 0
    private var sleepOrientations: [float3x3] = []
    private var sleepGate = SpringBoneSleepGate(chainCount: 0)
    /// Velocity threshold in units/sec below which a chain may fall asleep.
    /// Host-settable via ``VRMRenderer/springBoneSleepThreshold``. Zero disables
    /// velocity-based sleep (wake conditions still apply). Written from the
    /// renderer setter, read from `update`; not synchronized.
    var sleepThreshold: Float = 0.001
    /// Number of consecutive frames below threshold required before sleeping.
    /// Host-settable via ``VRMRenderer/springBoneSleepDelayFrames``. Same
    /// single-writer-thread contract as `sleepThreshold`.
    var sleepDelayFrames: Int = 5
    /// Number of bones currently considered asleep.
    public var sleepingBoneCount: Int { sleepGate.sleepingBoneCount }
    /// Test hook: per-chain asleep flags.
    var testChainAsleep: [Bool] { sleepGate.asleep }
    var testSleepCounters: [Int] { sleepGate.counters }
    /// Test the level barriers by dispatching each chain separately.
    var testSerializeBoneDispatches = false
    /// Test hook: per-chain collider-group masks, same indexing as `testChainAsleep`.
    var testChainColliderMasks: [UInt32] { chainColliderMasks }
    /// Root/collider displacement from its wake anchor above which a sleeping
    /// chain is woken (`sleepThreshold` scaled by model size).
    var wakeMotionThreshold: Float {
        sleepThreshold * max(cachedModelScale, VRMConstants.Physics.minScaleForThreshold)
    }
    /// Test hook: per-chain root wake anchors, same indexing as `testChainAsleep`.
    var testRootWakeAnchors: [SIMD3<Float>] { previousRootPositionsForSleep }
    /// Test hook: authored sphere-collider wake anchors, in upload order.
    var testSphereWakeAnchors: [SphereCollider] { previousSphereCollidersForSleep }

    var testChainSleepBufferFlags: [UInt32] {
        guard let descriptors = referenceState.chainDescsBuffer else { return [] }
        let chains = descriptors.contents().assumingMemoryBound(to: ReferenceChainDescGPU.self)
        var result = [UInt32](repeating: 0, count: chainRanges.count)
        for (index, meta) in referenceState.chainMeta.enumerated() {
            result[meta.layoutChainIndex] = chains[index].asleep
        }
        return result
    }

    func testCorruptChainSleepBuffer() {
        writeInitialSleepFlags(Array(repeating: true, count: chainRanges.count))
    }

    private func writeInitialSleepFlags(_ flags: [Bool]) {
        guard let descriptors = referenceState.chainDescsBuffer else { return }
        let chains = descriptors.contents().assumingMemoryBound(to: ReferenceChainDescGPU.self)
        for (index, meta) in referenceState.chainMeta.enumerated() {
            chains[index].asleep = flags[meta.layoutChainIndex] ? 1 : 0
        }
    }

    /// Wake anchors for motion detection: a sleeping chain's root, and every
    /// collider while any chain sleeps, keep the pose from when sleep began so
    /// sub-threshold motion accumulates.
    private var previousRootPositionsForSleep: [SIMD3<Float>] = []
    private var previousSphereCollidersForSleep: [SphereCollider] = []
    private var previousCapsuleCollidersForSleep: [CapsuleCollider] = []
    private var previousPlaneCollidersForSleep: [PlaneCollider] = []
    /// Previous-frame global params for wake-on-force-change detection.
    private var previousGlobalParamsForSleep: SpringBoneGlobalParams?
    private var previousQualityForSleep: VRMConstants.SpringBoneQuality?
    private var previousCollisionPolicyForSleep: VRMSpringBoneCollisionPolicy?
    private var previousAirflowModeForSleep: VRMSpringBoneLocomotionAirflowMode?
    /// Previous-frame foreign (cross-avatar) collider set AS APPLIED (clamped to
    /// the reserved tail budget), for wake-on-foreign detection (F1). A moving or
    /// newly-appeared partner body wakes settled chains that the own-motion
    /// heuristics would otherwise leave asleep.
    private var previousForeignForSleep: ForeignColliderSnapshot = ForeignColliderSnapshot()
    /// Previous-frame external (prop) collider set AS APPLIED (clamped), for
    /// wake-on-external detection (the external-source counterpart to
    /// `previousForeignForSleep`).
    private var previousExternalForSleep: ForeignColliderSnapshot = ForeignColliderSnapshot()
    /// True when an explicit wake has been requested and not yet processed.
    private var forceWakePending: Bool = false
    /// What the last wake check saw cross the motion threshold. Drives which
    /// wake anchors `captureSleepSnapshots` refreshes after the substep loop.
    private struct WakeMotion {
        var refreshAll = false
        var roots: [Int] = []
        var spheres: [Int] = []
        var capsules: [Int] = []
        var planes: [Int] = []
        // The foreign/external sets diff as whole snapshots, not per index,
        // so their anchors carry a single moved flag each.
        var foreignMoved = false
        var externalMoved = false
    }
    private var lastWakeMotion = WakeMotion(refreshAll: true)

    /// Flag to request physics state reset on next update (e.g., when returning to idle)
    var requestPhysicsReset = false

    /// Runtime clamps applied to authored spring-bone joint parameters before they
    /// are uploaded to the GPU. Default is `.passthrough` (no-op).
    var springBoneOverride: VRMSpringBoneOverride = .passthrough

    // MARK: - Runtime Collider Radius Overrides

    /// Runtime overrides for sphere collider radii (index -> radius)
    /// Used to dynamically adjust collision boundaries, e.g., to prevent hair clipping
    var sphereColliderRadiusOverrides: [Int: Float] = [:]

    /// Sets a runtime radius override for a sphere collider
    /// - Parameters:
    ///   - index: The index of the sphere collider (0-based)
    ///   - radius: The new radius value
    func setSphereColliderRadius(index: Int, radius: Float) {
        sphereColliderRadiusOverrides[index] = radius
    }

    /// Clears a sphere collider radius override, reverting to the original value
    /// - Parameter index: The index of the sphere collider
    func clearSphereColliderRadiusOverride(index: Int) {
        sphereColliderRadiusOverrides.removeValue(forKey: index)
    }

    /// Clears all sphere collider radius overrides
    func clearAllColliderRadiusOverrides() {
        sphereColliderRadiusOverrides.removeAll()
    }

    /// Optional tracker used to attribute per-frame spring-bone CPU time to
    /// `springTargetCapture`, `springSubsteps`, and `springReadback`. Set by
    /// ``VRMRenderer`` each frame when a tracker is present; `nil` otherwise.
    weak var performanceTracker: PerformanceTracker?

    // Readback + synchronization (protected by snapshotLock)
    let snapshotLock = NSLock()
    var latestPositionsSnapshot: [SIMD3<Float>] = []
    /// Incremented under `snapshotLock` on every physics-state reset. Completion
    /// handlers capture it at encode time, so a readback from a frame encoded
    /// before a reset is discarded even when it completes after the reset.
    var stateResetGeneration: UInt64 = 0
    var testLatestPositionsSnapshot: [SIMD3<Float>] { snapshotLock.withLock { latestPositionsSnapshot } }
    /// Test hook: called on Metal's completion queue after each readback handler has
    /// accepted or discarded its snapshot. Set it before encoding frames.
    var testReadbackHandled: (@Sendable () -> Void)?
    var latestPrevPositionsSnapshot: [SIMD3<Float>] = []
    var simulationFrameCounter: UInt64 = 0
    var latestCompletedFrame: UInt64 = 0
    var lastAppliedFrame: UInt64 = 0
    var skippedReadbacks: Int = 0

    /// Most-recently-committed self-owned command buffer (only populated when
    /// `update(...)` is called with `commandBuffer: nil`). Held via an
    /// instance ref so `waitForPendingFrame()` can block on it.
    var pendingSelfOwnedCommandBuffer: MTLCommandBuffer?

    /// Signaled by the snapshot-capture completion handler so
    /// `waitForPendingFrame()` can block until the snapshot is actually
    /// populated — `MTLCommandBuffer.waitUntilCompleted` only waits for the
    /// GPU, not for completion handlers that run on a separate queue.
    var pendingSnapshotSemaphore: DispatchSemaphore?

    static func deviceSupportsNonUniformThreadgroups(_ device: MTLDevice) -> Bool {
        device.supportsFamily(.apple4) || device.supportsFamily(.mac2)
    }

    convenience init(device: MTLDevice) throws {
        try self.init(
            device: device,
            supportsNonUniformThreadgroups: Self.deviceSupportsNonUniformThreadgroups(device)
        )
    }

    init(device: MTLDevice, supportsNonUniformThreadgroups: Bool) throws {
        self.device = device
        self.commandQueue = MetalQueueFactory.makeCommandQueue(device: device)!
        self.supportsNonUniformThreadgroups = supportsNonUniformThreadgroups

        // Load compute shaders from pre-compiled .metallib
        var library: MTLLibrary?

        library = device.makeDefaultLibrary()
        if library?.makeFunction(name: "springBoneReferenceStep") == nil ||
            library?.makeFunction(name: "springBoneReferenceRingChords") == nil {
            library = try VRMShaderLibraryLoader.loadBundledLibrary(device: device)
        }
        guard let library,
              let referenceStepFunction = library.makeFunction(name: "springBoneReferenceStep"),
              let referenceRingChordsFunction = library.makeFunction(name: "springBoneReferenceRingChords") else {
            vrmLog("[SpringBone] ❌ Failed to find shader functions in library")
            throw SpringBoneError.failedToLoadShaders
        }

        #if DEBUG
        let makePipeline: (any MTLFunction) throws -> any MTLComputePipelineState = { fn in
            let desc = MTLComputePipelineDescriptor()
            desc.computeFunction = fn
            desc.shaderValidation = .enabled
            return try device.makeComputePipelineState(descriptor: desc, options: [], reflection: nil)
        }
        referenceStepPipeline = try makePipeline(referenceStepFunction)
        referenceRingChordsPipeline = try makePipeline(referenceRingChordsFunction)
        #else
        referenceStepPipeline = try (try? VRMPipelineCache.shared.getComputePipelineState(device: device, functionName: "springBoneReferenceStep"))
            ?? device.makeComputePipelineState(function: referenceStepFunction)
        referenceRingChordsPipeline = try (try? VRMPipelineCache.shared.getComputePipelineState(device: device, functionName: "springBoneReferenceRingChords"))
            ?? device.makeComputePipelineState(function: referenceRingChordsFunction)
        #endif
    }

    var quality: VRMConstants.SpringBoneQuality = .ultra

    /// Frame update divisor for LOD physics rate decimation (`1` = every frame / 60 Hz,
    /// `2` = every 2nd frame / 30 Hz, `3` = every 3rd frame / 20 Hz). Clamped to `>= 1`.
    var updateDivisor: Int = 1 {
        didSet {
            if updateDivisor < 1 { updateDivisor = 1 }
            if updateDivisor != oldValue {
                decimatedDeltaTimeAccumulator = 0
            }
        }
    }
    private var decimatedFrameCounter: UInt64 = 0
    private var decimatedDeltaTimeAccumulator: TimeInterval = 0

    /// Sets this frame's foreign colliders. Replace-or-clear: pass an empty
    /// snapshot to clear (a departed partner leaves no ghost). Clamps to the
    /// per-source capacity and logs any drop — never silently truncates
    /// (design §4.1, §6).
    func setForeignColliders(_ snapshot: ForeignColliderSnapshot, arms: [PeerArmContact] = []) {
        peerArmContacts = arms
        pendingForeignSnapshot = snapshot
    }

    /// Sets this frame's external colliders (rigid-body props, external physics).
    /// Same replace-or-clear contract as `setForeignColliders`, but an independent
    /// source. The per-tick upload combines both sets so props
    /// compose with a contact group rather than clobbering it (and work with no
    /// group at all). Public app entry point is `VRMRenderer.setExternalColliders`.
    func setExternalColliders(_ snapshot: ForeignColliderSnapshot) {
        pendingExternalColliders = snapshot
    }
    private var ignoredCrowdReason: IgnoredCrowdReason? {
        if effectiveCollisionPolicy == .standard { return .standardPolicy }
        return hasForeignColliderGroup ? nil : .noReservedGroup
    }

    private func warnIfCrowdIgnored() {
        guard !pendingForeignSnapshot.spheres.isEmpty || !pendingForeignSnapshot.capsules.isEmpty,
              let reason = ignoredCrowdReason, warnedCrowdReasons.insert(reason).inserted else { return }
        switch reason {
        case .standardPolicy:
            vrmLogPhysics("⚠️ [SpringBone] Standard collisions ignore cross-avatar contacts. Select .enhanced to enable them.")
        case .noReservedGroup:
            vrmLogPhysics("⚠️ [SpringBone] No group available for cross-avatar contacts. Use fewer than 30 authored collider groups.")
        }
    }

    func crowdColliders(sphereBudget: Int, capsuleBudget: Int) -> ForeignColliderSnapshot {
        guard ignoredCrowdReason == nil else { return ForeignColliderSnapshot() }
        return ForeignColliderSnapshot(
            spheres: clampForeign(pendingForeignSnapshot.spheres, to: sphereBudget, label: "cross-avatar spheres"),
            capsules: clampForeign(pendingForeignSnapshot.capsules, to: capsuleBudget, label: "cross-avatar capsules"))
    }

    /// Clamps a foreign collider list to its reserved budget, logging any drop so
    /// overflow is never silent (design §6). Generic over sphere/capsule.
    private func clampForeign<T>(_ colliders: [T], to budget: Int, label: String) -> [T] {
        guard colliders.count > budget else { return colliders }
        vrmLogPhysics("⚠️ [SpringBone] Foreign \(label) \(colliders.count) exceed reserved budget \(budget); dropping \(colliders.count - budget).")
        return Array(colliders.prefix(budget))
    }

    /// Logs a one-time diagnostic warning when `.enhanced` collision policy is
    /// active on a model explicitly loaded with `augmentSpringBoneColliders: false`.
    /// The load-time opt-out is preserved (no synthetic colliders are generated on demand).
    func warnIfAugmentationOptedOut(model: VRMModel) {
        guard effectiveCollisionPolicy == .enhanced,
              !model.springBoneColliderAugmentationRequested,
              (activeLayout?.syntheticColliders.isEmpty ?? true),
              !warnedAugmentationOptOut else {
            return
        }
        warnedAugmentationOptOut = true
        augmentationOptOutWarningCount += 1
        vrmLogPhysics(
            "⚠️ [SpringBone] Effective collision policy is .enhanced, but the model was loaded " +
            "with augmentSpringBoneColliders: false; synthetic body colliders remain disabled."
        )
    }

    func update(model: VRMModel, deltaTime: TimeInterval, commandBuffer: MTLCommandBuffer? = nil) {
        currentFrameBufferSlot = 0
        var localEncoder: MTLComputeCommandEncoder?
        updateCore(
            model: model,
            deltaTime: deltaTime,
            commandBuffer: commandBuffer,
            externalEncoder: &localEncoder,
            ownsEncoderLifecycle: true
        )
        localEncoder?.endEncoding()
    }

    func updateSharingEncoder(
        model: VRMModel,
        deltaTime: TimeInterval,
        commandBuffer: MTLCommandBuffer,
        sharedEncoder: inout MTLComputeCommandEncoder?,
        frameBufferSlot: Int
    ) {
        currentFrameBufferSlot = frameBufferSlot % SpringBoneBuffers.maxBufferedFrames
        updateCore(
            model: model,
            deltaTime: deltaTime,
            commandBuffer: commandBuffer,
            externalEncoder: &sharedEncoder,
            ownsEncoderLifecycle: false
        )
    }

    private func updateCore(
        model: VRMModel,
        deltaTime: TimeInterval,
        commandBuffer: MTLCommandBuffer?,
        externalEncoder: inout MTLComputeCommandEncoder?,
        ownsEncoderLifecycle: Bool
    ) {
        lastExecutedSubstepCount = 0
        defer {
            if let trace = pendingSolverTrace, lastExecutedSubstepCount == 0 {
                recordIdleSolverFrame(trace, commandBuffer: commandBuffer)
            }
            pendingSolverTrace = nil
        }
        guard let buffers = model.springBoneBuffers,
              let globalParams = model.springBoneGlobalParams,
              buffers.numBones > 0 else {
            return
        }

        guard quality != .off else { return }

        var effectiveDeltaTime = deltaTime
        if updateDivisor > 1 && !requestPhysicsReset {
            decimatedFrameCounter &+= 1
            decimatedDeltaTimeAccumulator += deltaTime
            if decimatedFrameCounter % UInt64(updateDivisor) != 0 {
                return
            }
            effectiveDeltaTime = min(decimatedDeltaTimeAccumulator, 1.0 / 15.0)
            decimatedDeltaTimeAccumulator = 0
        } else {
            decimatedDeltaTimeAccumulator = 0
        }

        if integrationMode != lastExecutedIntegrationMode {
            referenceState.fixed60TimeAccumulator = 0
            captureFixed60BaselineTransforms()
            wakeAllBones()
            lastExecutedIntegrationMode = integrationMode
        }
        warnIfCrowdIgnored()
        updateReferenceCore(
            model: model,
            buffers: buffers,
            globalParams: globalParams,
            deltaTime: effectiveDeltaTime,
            commandBuffer: commandBuffer,
            externalEncoder: &externalEncoder,
            ownsEncoderLifecycle: ownsEncoderLifecycle
        )
    }

    static func threadgroupGridSize(
        for threadsPerGrid: MTLSize,
        threadsPerThreadgroup: MTLSize
    ) -> MTLSize {
        MTLSize(
            width: (threadsPerGrid.width + threadsPerThreadgroup.width - 1) / threadsPerThreadgroup.width,
            height: (threadsPerGrid.height + threadsPerThreadgroup.height - 1) / threadsPerThreadgroup.height,
            depth: (threadsPerGrid.depth + threadsPerThreadgroup.depth - 1) / threadsPerThreadgroup.depth
        )
    }

    /// Dispatches compute work using non-uniform threadgroups when the device supports
    /// `.apple4` or `.mac2`, falling back to rounded-up whole threadgroups otherwise
    /// (e.g. on iOS/visionOS Simulator GPUs). Every SpringBone kernel guards on
    /// `id >= count`, so surplus tail lanes exit immediately.
    static func dispatchCompute(
        _ encoder: MTLComputeCommandEncoder,
        threadsPerGrid: MTLSize,
        threadsPerThreadgroup: MTLSize,
        supportsNonUniformThreadgroups: Bool
    ) {
        assert(threadsPerGrid.width > 0 && threadsPerGrid.height > 0 && threadsPerGrid.depth > 0,
               "SpringBone compute dispatch grid dimensions must be positive")
        guard threadsPerGrid.width > 0, threadsPerGrid.height > 0, threadsPerGrid.depth > 0 else {
            return
        }
        if supportsNonUniformThreadgroups {
            encoder.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerThreadgroup)
        } else {
            let threadgroups = threadgroupGridSize(
                for: threadsPerGrid,
                threadsPerThreadgroup: threadsPerThreadgroup
            )
            encoder.dispatchThreadgroups(threadgroups, threadsPerThreadgroup: threadsPerThreadgroup)
        }
    }
    func waitForPendingFrame() {
        guard let cb = pendingSelfOwnedCommandBuffer else { return }
        cb.waitUntilCompleted()
        // Then wait for the snapshot-capture completion handler — it runs on
        // Metal's own dispatch queue, so it may not have finished even though
        // the GPU is done.
        pendingSnapshotSemaphore?.wait()
        pendingSelfOwnedCommandBuffer = nil
        pendingSnapshotSemaphore = nil
    }

    // MARK: - Sleep gate

    /// Force every spring-bone chain to wake on the next update.
    /// Callers should use this after teleporting the avatar or applying any
    /// other discontinuous change that should not be treated as rest.
    public func wakeAllBones() {
        forceWakePending = true
    }

    private func wakeAllChains() {
        forceWakePending = false
        sleepGate.wakeAll()
    }

    /// Allocate independent budgets for nearby avatars and external props.
    func appliedContacts() -> (crowd: ForeignColliderSnapshot, external: ForeignColliderSnapshot) {
        let empty = ForeignColliderSnapshot()
        guard ignoredCrowdReason == nil else {
            activeForeignSpheres = 0
            activeForeignCapsules = 0
            return (empty, empty)
        }
        let crowd = crowdColliders(
            sphereBudget: VRMConstants.Physics.maxContactPartners * VRMConstants.Physics.foreignSphereSlotsPerPartner,
            capsuleBudget: VRMConstants.Physics.maxContactPartners * VRMConstants.Physics.foreignCapsuleSlotsPerPartner)
        let external = ForeignColliderSnapshot(
            spheres: clampForeign(pendingExternalColliders.spheres, to: VRMConstants.Physics.externalColliderSphereSlots,
                                  label: "external spheres"),
            capsules: clampForeign(pendingExternalColliders.capsules, to: VRMConstants.Physics.externalColliderCapsuleSlots,
                                   label: "external capsules"))
        func responding(_ snapshot: ForeignColliderSnapshot) -> ForeignColliderSnapshot {
            ForeignColliderSnapshot(spheres: snapshot.spheres.filter { $0.responseScale > 0 && $0.radius > 0 },
                                    capsules: snapshot.capsules.filter { $0.responseScale > 0 && $0.radius > 0 })
        }
        let applied = (responding(crowd), responding(external))
        activeForeignSpheres = applied.0.spheres.count + applied.1.spheres.count
        activeForeignCapsules = applied.0.capsules.count + applied.1.capsules.count
        return applied
    }

    func detectReferenceTeleport() -> Bool {
        guard integrationMode == .vrm1Fixed60 else {
            lastRootPositions.removeAll(keepingCapacity: true)
            return false
        }
        targetRootPositions.removeAll(keepingCapacity: true)
        for node in cachedRootNodes { targetRootPositions.append(node.worldPosition) }
        let threshold = teleportationThreshold * max(1, cachedModelScale)
        let jumped = lastRootPositions.count == targetRootPositions.count && zip(lastRootPositions, targetRootPositions)
            .contains { simd_distance_squared($0, $1) > threshold * threshold }
        lastRootPositions = targetRootPositions
        return jumped
    }

    private var lastFloor: SIMD4<Float> = .zero

    static func floorEquation(_ model: VRMModel) -> SIMD4<Float> {
        guard let floor = model.runtimeFloorPlanes.first, simd_length_squared(floor.normal) > 1e-10 else {
            return .zero
        }
        let n = simd_normalize(floor.normal)
        return SIMD4(n, simd_dot(n, floor.point))
    }

    func updateReferenceSleep(
        model: VRMModel, params: SpringBoneGlobalParams,
        contacts: (crowd: ForeignColliderSnapshot, external: ForeignColliderSnapshot),
        currChainTransforms: [SpringBoneReferenceState.Fixed60ChainTransform],
        frameDeltaTime: Float,
        enabled: Bool, hasTick: Bool
    ) -> [Bool] {
        guard enabled, sleepThreshold > 0 else {
            if sleepingBoneCount > 0 { wakeAllChains() }
            return sleepGate.asleep
        }
        ensureTargetCaptureCaches(model: model)
        populateTargetColliderTransforms()
        let floor = effectiveCollisionPolicy == .enhanced ? Self.floorEquation(model) : .zero
        let floorChanged = floor != lastFloor
        lastFloor = floor
        let inputs = params
        computeWakeMask(into: &wakeMaskScratch, globalParams: inputs,
                        foreign: contacts.crowd, external: contacts.external)
        // A rotating parent or changing scale can move every bind target
        // while leaving its chain's anchor stationary.
        if sleepOrientations.count != chainRanges.count {
            sleepOrientations = Array(repeating: matrix_identity_float3x3, count: chainRanges.count)
        }
        for (index, node) in cachedRootNodes.enumerated() where index < chainRanges.count {
            let parent = node.parent?.worldMatrix ?? matrix_identity_float4x4
            let basis = SpringBoneBoneGeometry.upperLeft3x3(parent) * float3x3(diagonal: node.scale)
            if basis != sleepOrientations[index] ||
                (floorChanged && activeLayout?.chains[index].allowsEnhancedContacts == true) {
                sleepOrientations[index] = basis
                wakeMaskScratch[index] = true
            }
        }
        let isFixed60 = (integrationMode == .vrm1Fixed60)
        let airflowConfig: VRMSpringBoneLocomotionAirflow? = {
            guard isFixed60,
                  let config = locomotionAirflowMode.parameters,
                  config.meanForce(forSpeed: simd_length(inputs.externalVelocity)) > 0 else { return nil }
            return config
        }()
        let previousTransforms = referenceState.prevFixed60ChainTransforms
        let prevAppliedVels = referenceState.prevChainUnrepVelocities
        let prevFrameVels = referenceState.prevFrameUnrepVelocities
        for (rank, meta) in referenceState.chainMeta.enumerated() {
            if isFixed60 {
                let chainUnrep: SIMD3<Float>
                if rank < previousTransforms.count && rank < currChainTransforms.count {
                    chainUnrep = Self.unrepresentedVelocity(
                        velocity: inputs.externalVelocity,
                        previous: previousTransforms[rank],
                        current: currChainTransforms[rank],
                        dt: frameDeltaTime
                    )
                } else {
                    chainUnrep = inputs.externalVelocity
                }
                let prevApplied = rank < prevAppliedVels.count ? prevAppliedVels[rank] : .zero
                let prevFrame = rank < prevFrameVels.count ? prevFrameVels[rank] : .zero
                if simd_distance_squared(chainUnrep, prevApplied) > 1e-6
                    || simd_distance_squared(chainUnrep, prevFrame) > 1e-6 {
                    wakeMaskScratch[meta.layoutChainIndex] = true
                } else if let airflowConfig,
                          meta.windScale > 0,
                          airflowConfig.meanForce(forSpeed: simd_length(chainUnrep)) > 0 {
                    wakeMaskScratch[meta.layoutChainIndex] = true
                }
            }
            guard let center = meta.centerNode else { continue }
            if rank >= previousTransforms.count || center.worldMatrix != previousTransforms[rank].centerToWorld {
                wakeMaskScratch[meta.layoutChainIndex] = true
            }
        }
        let fresh = snapshotLock.withLock {
            guard hasTick, latestCompletedFrame > lastSleepSample else { return false }
            lastSleepSample = latestCompletedFrame
            SpringBoneSleepGate.fillChainMaxVelocities(
                into: &wakeVelocitiesScratch, curr: latestPositionsSnapshot, prev: latestPrevPositionsSnapshot,
                ranges: chainRanges, invDt: 60)
            return true
        }
        if !fresh {
            wakeVelocitiesScratch = Array(repeating: .greatestFiniteMagnitude, count: chainRanges.count)
        }
        // An active parent can change its child's anchor on the GPU this tick.
        // Propagate wakes down the hierarchy, never from a prop back to an
        // excluded parent. Ring links connect peers within a dispatch level.
        let rings = effectiveCollisionPolicy == .enhanced && !ringChainComponents.isEmpty
        if rings { synchronizeRingSleepInputs() }
        for level in referenceState.levelRanges.dropFirst() {
            for rank in level {
                let meta = referenceState.chainMeta[rank]
                if let parent = meta.parentLayoutIndex, !sleepGate.asleep[parent] || wakeMaskScratch[parent] {
                    wakeMaskScratch[meta.layoutChainIndex] = true
                }
            }
            if rings { synchronizeRingSleepInputs() }
        }
        sleepGate.apply(velocities: wakeVelocitiesScratch, wakeMask: wakeMaskScratch,
                        ranges: chainRanges, threshold: sleepThreshold, delay: sleepDelayFrames, advance: fresh)
        captureSleepSnapshots(model: model, globalParams: inputs, foreign: contacts.crowd, external: contacts.external)
        return sleepGate.asleep
    }

    private func computeWakeMask(into mask: inout [Bool],
                                 globalParams: SpringBoneGlobalParams,
                                 foreign: ForeignColliderSnapshot,
                                 external: ForeignColliderSnapshot) {
        var globalWake = false
        if forceWakePending {
            forceWakePending = false
            globalWake = true
        }
        if let prevQuality = previousQualityForSleep, prevQuality != quality {
            globalWake = true
        }
        if let prevPolicy = previousCollisionPolicyForSleep, prevPolicy != effectiveCollisionPolicy {
            globalWake = true
        }
        if let prevAirflow = previousAirflowModeForSleep, prevAirflow != locomotionAirflowMode {
            globalWake = true
        }
        if previousTravelLimitsRevisionForSleep != travelLimitsRevision {
            globalWake = true
        }
        if let prev = previousGlobalParamsForSleep {
            if simd_distance_squared(prev.gravity, globalParams.gravity) > 0.001 * 0.001 ||
               abs(prev.windAmplitude - globalParams.windAmplitude) > 0.001 ||
               (globalParams.windAmplitude != 0 &&
                (prev.windFrequency != globalParams.windFrequency || prev.windPhase != globalParams.windPhase)) ||
               simd_distance_squared(prev.windDirection, globalParams.windDirection) > 0.01 * 0.01 ||
               simd_distance_squared(prev.externalVelocity, globalParams.externalVelocity) > 0.001 * 0.001 ||
               abs(prev.dragMultiplier - globalParams.dragMultiplier) > 0.001 {
                globalWake = true
            }
        }

        lastWakeMotion.refreshAll = globalWake
        lastWakeMotion.roots.removeAll(keepingCapacity: true)
        lastWakeMotion.spheres.removeAll(keepingCapacity: true)
        lastWakeMotion.capsules.removeAll(keepingCapacity: true)
        lastWakeMotion.planes.removeAll(keepingCapacity: true)
        lastWakeMotion.foreignMoved = false
        lastWakeMotion.externalMoved = false

        var combinedColliderMask: UInt32 = 0
        if !globalWake {
            let motionThreshold = wakeMotionThreshold
            let motionThresholdSq = motionThreshold * motionThreshold

            if !previousRootPositionsForSleep.isEmpty,
               previousRootPositionsForSleep.count == targetRootPositions.count {
                for i in 0..<targetRootPositions.count {
                    if simd_distance_squared(targetRootPositions[i], previousRootPositionsForSleep[i]) > motionThresholdSq {
                        lastWakeMotion.roots.append(i)
                    }
                }
            }

            combinedColliderMask |= scanMovedSpheres(
                previous: previousSphereCollidersForSleep,
                current: targetSphereColliders,
                threshold: motionThreshold,
                thresholdSq: motionThresholdSq,
                movedIndices: &lastWakeMotion.spheres)
            combinedColliderMask |= scanMovedCapsules(
                previous: previousCapsuleCollidersForSleep,
                current: targetCapsuleColliders,
                threshold: motionThreshold,
                thresholdSq: motionThresholdSq,
                movedIndices: &lastWakeMotion.capsules)
            combinedColliderMask |= scanMovedPlanes(
                previous: previousPlaneCollidersForSleep,
                current: targetPlaneColliders,
                thresholdSq: motionThresholdSq,
                movedIndices: &lastWakeMotion.planes)

            if foreignColliderGroupIndex != 0xFFFFFFFF {
                let foreignBit: UInt32 = 1 << foreignColliderGroupIndex
                if foreignCollidersChanged(previous: previousForeignForSleep,
                                           current: foreign,
                                           threshold: motionThreshold) {
                    combinedColliderMask |= foreignBit
                    lastWakeMotion.foreignMoved = true
                }
                if foreignCollidersChanged(previous: previousExternalForSleep,
                                           current: external,
                                           threshold: motionThreshold) {
                    combinedColliderMask |= foreignBit
                    lastWakeMotion.externalMoved = true
                }
            }
        }

        if effectiveCollisionPolicy == .standard {
            combinedColliderMask &= ~(activeLayout?.syntheticGroupBit ?? 0)
        }
        SpringBoneSleepGate.fillWakeMask(
            into: &mask,
            chainCount: chainRanges.count,
            globalWake: globalWake,
            movedRootIndices: lastWakeMotion.roots,
            combinedMovedColliderMask: combinedColliderMask,
            chainColliderMasks: chainColliderMasks
        )
    }

    /// Synchronizes sleep-gate inputs across each skirt ring connected component so
    /// coupled ring chains always wake and sleep in lockstep — preventing a sleeping
    /// neighbor from early-returning in `springBoneReferenceRingChords` and halving
    /// two-ended mid-span chord projection.
    private func synchronizeRingSleepInputs() {
        guard !ringChainComponents.isEmpty else { return }
        let limit = min(sleepGate.asleep.count, min(wakeMaskScratch.count, wakeVelocitiesScratch.count))
        for component in ringChainComponents {
            var anyWake = false
            var anyAwake = false
            var anyAsleep = false
            var maxVel: Float = 0
            for c in component where c >= 0 && c < limit {
                if wakeMaskScratch[c] { anyWake = true }
                if sleepGate.asleep[c] {
                    anyAsleep = true
                } else {
                    anyAwake = true
                    if wakeVelocitiesScratch[c] > maxVel {
                        maxVel = wakeVelocitiesScratch[c]
                    }
                }
            }
            if anyWake || (anyAwake && anyAsleep) {
                for c in component where c >= 0 && c < limit {
                    wakeMaskScratch[c] = true
                }
            } else if anyAwake {
                for c in component where c >= 0 && c < limit {
                    wakeVelocitiesScratch[c] = maxVel
                }
            }
        }
    }

    /// Foreign (cross-avatar / external) colliders wake physics like authored
    /// colliders do: a changed count (partner/prop appears or leaves), a moved
    /// centre/endpoint, or a changed radius beyond `threshold` wakes settled chains
    /// (F1). Radius parity matters — a collider that grows or shrinks in place (a
    /// body part or prop scaling without translating) still changes the contact
    /// surface and must wake, matching `collidersMoved` for authored colliders. A
    /// changed `responseScale` (ghost→firm via `setContactResponseScale`) also
    /// wakes: the push strength changes even though no geometry moved (subsystem
    /// 4). A static, unchanging set does NOT wake — chains that already deflected
    /// against it may sleep, so sustained contact doesn't pin the whole crowd awake.
    private func foreignCollidersChanged(previous: ForeignColliderSnapshot,
                                         current: ForeignColliderSnapshot,
                                         threshold: Float) -> Bool {
        if previous.spheres.count != current.spheres.count { return true }
        if previous.capsules.count != current.capsules.count { return true }
        let thresholdSq = threshold * threshold
        for i in current.spheres.indices {
            if simd_distance_squared(previous.spheres[i].center, current.spheres[i].center) > thresholdSq ||
               abs(previous.spheres[i].radius - current.spheres[i].radius) > threshold ||
               previous.spheres[i].responseScale != current.spheres[i].responseScale { return true }
        }
        for i in current.capsules.indices {
            if simd_distance_squared(previous.capsules[i].p0, current.capsules[i].p0) > thresholdSq ||
               simd_distance_squared(previous.capsules[i].p1, current.capsules[i].p1) > thresholdSq ||
               abs(previous.capsules[i].radius - current.capsules[i].radius) > threshold ||
               previous.capsules[i].responseScale != current.capsules[i].responseScale { return true }
        }
        return false
    }

    /// Scans colliders whose current transform differs from their wake anchor by more
    /// than `threshold`, appending moved indices into `movedIndices` and returning
    /// the bitwise OR of their group masks.
    private func scanMovedSpheres(previous: [SphereCollider],
                                  current: [SphereCollider],
                                  threshold: Float,
                                  thresholdSq: Float,
                                  movedIndices: inout [Int]) -> UInt32 {
        if previous.count != current.count {
            return (previous.isEmpty && current.isEmpty) ? 0 : 0xFFFFFFFF
        }
        var combinedMask: UInt32 = 0
        for i in previous.indices {
            if simd_distance_squared(previous[i].center, current[i].center) > thresholdSq ||
               abs(previous[i].radius - current[i].radius) > threshold {
                movedIndices.append(i)
                combinedMask |= current[i].groupMask
            }
        }
        return combinedMask
    }

    private func scanMovedCapsules(previous: [CapsuleCollider],
                                   current: [CapsuleCollider],
                                   threshold: Float,
                                   thresholdSq: Float,
                                   movedIndices: inout [Int]) -> UInt32 {
        if previous.count != current.count {
            return (previous.isEmpty && current.isEmpty) ? 0 : 0xFFFFFFFF
        }
        var combinedMask: UInt32 = 0
        for i in previous.indices {
            if simd_distance_squared(previous[i].p0, current[i].p0) > thresholdSq ||
               simd_distance_squared(previous[i].p1, current[i].p1) > thresholdSq ||
               abs(previous[i].radius - current[i].radius) > threshold {
                movedIndices.append(i)
                combinedMask |= current[i].groupMask
            }
        }
        return combinedMask
    }

    private func scanMovedPlanes(previous: [PlaneCollider],
                                 current: [PlaneCollider],
                                 thresholdSq: Float,
                                 movedIndices: inout [Int]) -> UInt32 {
        if previous.count != current.count {
            return (previous.isEmpty && current.isEmpty) ? 0 : 0xFFFFFFFF
        }
        var combinedMask: UInt32 = 0
        let normalThresholdSq: Float = 0.01 * 0.01
        for i in previous.indices {
            if simd_distance_squared(previous[i].point, current[i].point) > thresholdSq ||
               simd_distance_squared(previous[i].normal, current[i].normal) > normalThresholdSq {
                movedIndices.append(i)
                combinedMask |= current[i].groupMask
            }
        }
        return combinedMask
    }

    private func refreshAnchors<T>(_ anchors: inout [T], from current: [T], moved: [Int], refreshAll: Bool) {
        if refreshAll || anchors.count != current.count {
            anchors = current
            return
        }
        for i in moved where i < current.count {
            anchors[i] = current[i]
        }
    }

    private func captureSleepSnapshots(model: VRMModel, globalParams: SpringBoneGlobalParams,
                                       foreign: ForeignColliderSnapshot, external: ForeignColliderSnapshot) {
        // Wake anchors refresh when seen to cross the motion threshold, while
        // their chain is awake (roots), or while nothing sleeps (colliders).
        let motion = lastWakeMotion
        let asleep = sleepGate.asleep
        let anyAsleep = asleep.contains(true)
        if motion.refreshAll || !anyAsleep
            || previousRootPositionsForSleep.count != targetRootPositions.count {
            previousRootPositionsForSleep = targetRootPositions
        } else {
            let rootCount = targetRootPositions.count
            if wakeMovedRootFlags.count != rootCount {
                wakeMovedRootFlags = Array(repeating: false, count: rootCount)
            } else {
                for i in 0..<rootCount { wakeMovedRootFlags[i] = false }
            }
            for idx in motion.roots where idx >= 0 && idx < rootCount {
                wakeMovedRootFlags[idx] = true
            }
            for i in 0..<rootCount
            where !(i < asleep.count && asleep[i]) || wakeMovedRootFlags[i] {
                previousRootPositionsForSleep[i] = targetRootPositions[i]
            }
        }
        let refreshColliders = motion.refreshAll || !anyAsleep
        refreshAnchors(&previousSphereCollidersForSleep, from: targetSphereColliders,
                       moved: motion.spheres, refreshAll: refreshColliders)
        refreshAnchors(&previousCapsuleCollidersForSleep, from: targetCapsuleColliders,
                       moved: motion.capsules, refreshAll: refreshColliders)
        refreshAnchors(&previousPlaneCollidersForSleep, from: targetPlaneColliders,
                       moved: motion.planes, refreshAll: refreshColliders)
        previousGlobalParamsForSleep = globalParams
        previousQualityForSleep = quality
        previousCollisionPolicyForSleep = effectiveCollisionPolicy
        previousAirflowModeForSleep = locomotionAirflowMode
        previousTravelLimitsRevisionForSleep = travelLimitsRevision
        // Foreign/external anchors follow the collider rule. The stored sets
        // are the clamped inputs used by the solver, so
        // over-budget colliders that were never written can't trigger a wake.
        if refreshColliders || motion.foreignMoved {
            previousForeignForSleep = foreign
        }
        if refreshColliders || motion.externalMoved {
            previousExternalForSleep = external
        }
    }

    private var cachedContactModelID: ObjectIdentifier?
    private var cachedContactSpringRevision: UInt64 = .max
    private var cachedContactHierarchyRevision: UInt64 = .max
    private var cachedContactLocalColliders: [VRMCollider] = []

    /// Pure world-space snapshot of this avatar's skeleton-derived body contact
    /// set (torso + arms + hands + head + thigh capsules, plus up to 8 authored
    /// body colliders). Reuses the world-transform idiom of
    /// `appendSyntheticColliders` but mutates NOTHING — it does not read or write
    /// the interpolation mirror, so the coordinator can call it before this
    /// system's integrate without perturbing the subsequent frame (design §2.2).
    /// `groupMask` is left 0 (untagged); the receiving sink assigns the foreign
    /// group bit.
    func contactColliderSnapshot(model: VRMModel, arms: [PeerArmContact] = []) -> ForeignColliderSnapshot {
        let modelID = ObjectIdentifier(model)
        let hierarchyRev = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
        if cachedContactModelID != modelID
            || cachedContactSpringRevision != model.springBoneRevision
            || cachedContactHierarchyRevision != hierarchyRev {
            cachedContactLocalColliders = SpringBoneContactColliderSet.synthesize(model: model)
            cachedContactModelID = modelID
            cachedContactSpringRevision = model.springBoneRevision
            cachedContactHierarchyRevision = hierarchyRev
        }
        var spheres: [SphereCollider] = []
        var capsules: [CapsuleCollider] = []
        spheres.reserveCapacity(cachedContactLocalColliders.count)
        capsules.reserveCapacity(cachedContactLocalColliders.count + SpringBoneContactColliderSet.arms.count)

        // Authored shapes can be anchored to any finger. The nearest
        // corrected ancestor determines whether the elbow swing applies.
        func correction(for node: VRMNode) -> (pose: PeerArmContact, joint: Int)? {
            guard !arms.isEmpty else { return nil }
            var ancestor: VRMNode? = node
            while let joint = ancestor {
                if let pose = arms.first(where: { $0.lower == joint.index || $0.upper == joint.index }) {
                    return (pose, joint.index)
                }
                ancestor = joint.parent
            }
            return nil
        }
        func append(_ capsule: CapsuleCollider, at node: VRMNode) {
            var c = capsule
            if let (pose, joint) = correction(for: node) {
                c.p0 = pose.transform(c.p0, node: joint)
                c.p1 = pose.transform(c.p1, node: joint)
            }
            capsules.append(c)
        }
        for collider in cachedContactLocalColliders {
            guard let node = model.nodes[safe: collider.node] else { continue }
            switch collider.shape {
            case .sphere(let offset, let radius):
                var center = node.worldPosition + SpringBoneBoneGeometry.upperLeft3x3(node.worldMatrix) * offset
                if let (pose, joint) = correction(for: node) {
                    center = pose.transform(center, node: joint)
                }
                spheres.append(SphereCollider(center: center, radius: radius, groupMask: 0))
            case .capsule:
                if let c = SpringBoneContactColliderSet.worldCapsule(collider, model: model) {
                    append(c, at: node)
                }
            default:
                continue
            }
        }
        for arm in SpringBoneContactColliderSet.arms {
            if let palm = SpringBoneContactColliderSet.handCapsule(arm, model: model),
               let wrist = model.humanoid?.getBoneNode(arm.hand).flatMap({ model.nodes[safe: $0] }) {
                append(palm, at: wrist)
            }
        }
        return ForeignColliderSnapshot(spheres: spheres, capsules: capsules)
    }

    /// This avatar's torso capsule in world space (design §3.1): the single
    /// contact capsule the postural yield leans away from and the contact-aware
    /// clamp measures separation against. Built from
    /// `SpringBoneContactColliderSet.torsoCollider` — the same source of truth as
    /// the first capsule `contactColliderSnapshot` emits — so a consumer never has
    /// to guess which capsule in the snapshot bag is the trunk. Pure: reads world
    /// matrices only, mutates nothing. `nil` when the model has no humanoid.
    func contactTorsoCapsule(model: VRMModel) -> CapsuleCollider? {
        SpringBoneContactColliderSet.worldTorsoCapsule(model: model)
    }

    // MARK: - Dynamic Rebuild Continuity Snapshot

    struct PreservedChainState {
        let jointSettings: [VRMSpringJoint]
        let colliderGroupMask: UInt32
        let windScale: Float
        let tipTravelLimit: VRMSpringTipTravelLimit?
        let currPositions: [SIMD3<Float>]
        let prevPositions: [SIMD3<Float>]
        let refCurrTails: [SIMD3<Float>]?
        let refPrevTails: [SIMD3<Float>]?
        let refRotations: [SIMD4<Float>]?
        let restLimits: [SIMD2<Float>]?
        let restLimitsSynthCount: Int
        let restLimitsSignature: UInt64
        let prevAppliedUnrepVelocity: SIMD3<Float>?
        let prevFrameUnrepVelocity: SIMD3<Float>?
        let prevFixed60Transform: SpringBoneReferenceState.Fixed60ChainTransform?
        let isAsleep: Bool
        let sleepCounter: Int
        let lastRootPos: SIMD3<Float>?

        func hasSameDynamics(as chain: ComposedSpringChain) -> Bool {
            colliderGroupMask == chain.colliderGroupMask
                && windScale == chain.windScale
                && tipTravelLimit == chain.tipTravelLimit
                && jointSettings.count == chain.jointSettings.count
                && zip(jointSettings, chain.jointSettings).allSatisfy { old, new in
                    old.hitRadius == new.hitRadius && old.stiffness == new.stiffness
                        && old.gravityPower == new.gravityPower && old.gravityDir == new.gravityDir
                        && old.dragForce == new.dragForce && old.angleLimit == new.angleLimit
                        && old.limit == new.limit
                }
        }
    }

    struct DynamicRebuildSnapshot {
        var chainsByKey: [[ObjectIdentifier]: PreservedChainState]
        var pendingForeignSnapshot: ForeignColliderSnapshot
        var pendingExternalColliders: ForeignColliderSnapshot
        var previousForeignForSleep: ForeignColliderSnapshot
        var previousExternalForSleep: ForeignColliderSnapshot
        var prevFixed60ExternalVelocity: SIMD3<Float>
        var airflowPhase: Float
        var restPoseNodes: [ObjectIdentifier: SpringBoneReferenceState.RestPoseNodeSnapshot]
        var restPoseModelID: ObjectIdentifier?
        var hadActiveLayout: Bool
        var prevFixed60Synthetics: [ReferenceSyntheticColliderGPU]
        var previousSyntheticColliders: [ReferenceSyntheticColliderGPU]
        var prevSyntheticIdentities: [(ObjectIdentifier, Bool)]
    }

    private static func bindPosition(of matrix: float4x4) -> SIMD3<Float> {
        SIMD3<Float>(matrix.columns.3.x, matrix.columns.3.y, matrix.columns.3.z)
    }

    /// Computes bind-pose rest length between `parentNode` and `node` using immutable
    /// `initialTranslation/Rotation/Scale` (immune to live animation), falling back to
    /// live `worldPosition` only when a synthetic test node has zero initial separation.
    static func computeBindRestLength(parent: VRMNode, child: VRMNode) -> Float {
        let parentBindPos = bindPosition(of: VRMSkeletonRemapper.bindWorldMatrix(of: parent))
        let childBindPos = bindPosition(of: VRMSkeletonRemapper.bindWorldMatrix(of: child))
        let bindDist = simd_distance(childBindPos, parentBindPos)
        if bindDist > 1e-4 {
            return bindDist
        }
        return simd_distance(child.worldPosition, parent.worldPosition)
    }
    func clearSpringBoneLayout() {
        snapshotLock.lock()
        physicsLayoutGeneration &+= 1
        invalidateSolverSnapshotLocked()
        referenceState.clear()
        latestPositionsSnapshot.removeAll(keepingCapacity: true)
        latestPrevPositionsSnapshot.removeAll(keepingCapacity: true)
        latestCompletedFrame = 0
        lastAppliedFrame = 0
        snapshotLock.unlock()

        solverGeometry = SpringBoneSolverGeometry()
        peerArmContacts.removeAll()
        garmentMasks.removeAll()
        garmentThighs.removeAll()
        activeLayout = nil
        committedLayout = nil
        chainRanges = []
        chainColliderMasks = []
        sleepGate = SpringBoneSleepGate(chainCount: 0)
        cachedRootNodes.removeAll(keepingCapacity: true)
        cachedSphereColliders.removeAll(keepingCapacity: true)
        cachedCapsuleColliders.removeAll(keepingCapacity: true)
        cachedPlaneColliders.removeAll(keepingCapacity: true)
    }

    /// Dynamically rebuilds the single-solver GPU buffers and simulation tables after
    /// attaching or detaching SpringBone cosmetics, preserving live momentum, sleep
    /// state, center-frame history, foreign/external colliders, and floor planes for
    /// all surviving chains while selectively warming up ONLY newly attached chains.
    func rebuildSpringBoneData(
        model: VRMModel,
        warmupNewChainSteps: Int = 15,
        limits: VRMLoaderLimits = .default
    ) throws {
        // Drain any self-owned pending GPU work first.
        waitForPendingFrame()
        currentFrameBufferSlot = 0

        guard let device = model.device ?? self.device as MTLDevice? else { return }

        // 1. Capture live state of surviving chains before reallocating buffers.
        let snapshot = captureDynamicRebuildSnapshot(model: model)
        model.rebindNodeIDs.removeAll()

        // 2. Compose the unified host + attachment layout (enforcing <= 29 authored groups).
        let newLayout = try ComposedSpringBoneLayout.build(model: model)

        if newLayout.totalBones == 0 {
            // No chains remain (e.g. last physics cosmetic detached from a no-spring host).
            clearSpringBoneLayout()
            model.springBoneBuffers = nil
            return
        }

        // Enforce bone quota against limits.
        if newLayout.totalBones > limits.maxSpringBones {
            throw VRMError.limitExceeded(
                kind: "springBones",
                limit: limits.maxSpringBones,
                observed: newLayout.totalBones
            )
        }

        // 3. Allocate fresh GPU buffers sized for the composed layout.
        let counts = newLayout.colliderCounts()
        let authoredPlaneCount = counts.planes
        let floorPlaneCount = model.runtimeFloorPlanes.count
        let totalPlaneCount = authoredPlaneCount + floorPlaneCount

        let freshBuffers = SpringBoneBuffers(device: device)
        try freshBuffers.allocateBuffers(
            numBones: newLayout.totalBones,
            numSpheres: counts.spheres,
            numCapsules: counts.capsules,
            numPlanes: totalPlaneCount,
            limits: limits
        )
        model.springBoneBuffers = freshBuffers

        // Preserve existing global parameters (gravity, wind) if present.
        if var existingParams = model.springBoneGlobalParams {
            existingParams.numBones = UInt32(newLayout.totalBones)
            existingParams.numSpheres = UInt32(counts.spheres)
            existingParams.numCapsules = UInt32(counts.capsules)
            existingParams.numPlanes = UInt32(totalPlaneCount)
            model.springBoneGlobalParams = existingParams
        } else {
            model.springBoneGlobalParams = SpringBoneGlobalParams(
                gravity: VRMConstants.Physics.defaultGravity,
                windAmplitude: 0.0,
                windFrequency: 1.0,
                windPhase: 0.0,
                windDirection: SIMD3<Float>(1, 0, 0),
                numBones: UInt32(newLayout.totalBones),
                numSpheres: UInt32(counts.spheres),
                numCapsules: UInt32(counts.capsules),
                numPlanes: UInt32(totalPlaneCount)
            )
        }

        // 4. Populate composed layout, preserving surviving chains & selectively warming new ones.
        try populateSpringBoneData(
            model: model,
            layout: newLayout,
            preserving: snapshot,
            warmupNewChainSteps: warmupNewChainSteps
        )
    }

    /// `true` when the chain contains, or is parented below, a node whose bind pose changed.
    private static func hangsFromRebindNode(
        _ chain: ComposedSpringChain,
        rebindNodeIDs: Set<ObjectIdentifier>
    ) -> Bool {
        guard !rebindNodeIDs.isEmpty else { return false }
        for case let joint? in chain.jointNodes where rebindNodeIDs.contains(ObjectIdentifier(joint)) { return true }
        var ancestor = chain.jointNodes.first.flatMap { $0 }?.parent
        while let node = ancestor {
            if rebindNodeIDs.contains(ObjectIdentifier(node)) { return true }
            ancestor = node.parent
        }
        return false
    }

    private func captureDynamicRebuildSnapshot(model: VRMModel) -> DynamicRebuildSnapshot {
        var chainsByKey: [[ObjectIdentifier]: PreservedChainState] = [:]

        if let oldLayout = committedLayout,
           let oldBuffers = model.springBoneBuffers,
           oldBuffers.numBones == oldLayout.totalBones,
           oldLayout.totalBones > 0 {

            snapshotLock.lock()
            let liveCurr = latestPositionsSnapshot
            let livePrev = latestPrevPositionsSnapshot
            let liveRefCurrTails = referenceState.latestRefCurrTailsSnapshot
            let liveRefPrevTails = referenceState.latestRefPrevTailsSnapshot
            let liveRefRotations = referenceState.latestRotationsSnapshot
            snapshotLock.unlock()

            if [liveCurr.count, livePrev.count, liveRefCurrTails.count, liveRefPrevTails.count,
                liveRefRotations.count].allSatisfy({ $0 == oldLayout.totalBones }) {
                let synthCount = referenceState.syntheticRestLimitsCount
                let restLimitsPtr: UnsafePointer<SIMD2<Float>>? = {
                    guard synthCount > 0,
                          let buf = referenceState.syntheticRestLimitsBuffer,
                          buf.length >= oldLayout.totalBones * synthCount * MemoryLayout<SIMD2<Float>>.stride else {
                        return nil
                    }
                    return UnsafePointer(buf.contents().bindMemory(to: SIMD2<Float>.self, capacity: oldLayout.totalBones * synthCount))
                }()
                for (chainIdx, chain) in oldLayout.chains.enumerated() where chainIdx < chainRanges.count {
                    let range = chainRanges[chainIdx]
                    guard range.upperBound <= liveCurr.count else { continue }
                    guard !Self.hangsFromRebindNode(chain, rebindNodeIDs: model.rebindNodeIDs) else { continue }
                    let currSlice = Array(liveCurr[range])
                    let prevSlice = Array(livePrev[range])
                    let asleep = chainIdx < sleepGate.asleep.count ? sleepGate.asleep[chainIdx] : false
                    let counter = chainIdx < sleepGate.counters.count ? sleepGate.counters[chainIdx] : 0
                    let lastRoot = chainIdx < lastRootPositions.count ? lastRootPositions[chainIdx] : nil
                    var restSlice: [SIMD2<Float>]?
                    if let restLimitsPtr {
                        let start = range.lowerBound * synthCount
                        restSlice = Array(UnsafeBufferPointer(start: restLimitsPtr.advanced(by: start), count: range.count * synthCount))
                    }
                    let restSig = chainIdx < referenceState.chainRestLimitsSignatures.count
                        ? referenceState.chainRestLimitsSignatures[chainIdx] : 0
                    let rank = chainIdx < referenceState.layoutChainTopologicalRank.count
                        ? referenceState.layoutChainTopologicalRank[chainIdx] : chainIdx
                    let savedAppliedVel: SIMD3<Float>? = rank < referenceState.prevChainUnrepVelocities.count
                        ? referenceState.prevChainUnrepVelocities[rank] : nil
                    let savedFrameVel: SIMD3<Float>? = rank < referenceState.prevFrameUnrepVelocities.count
                        ? referenceState.prevFrameUnrepVelocities[rank] : nil
                    let savedPrevTransform: SpringBoneReferenceState.Fixed60ChainTransform? = rank < referenceState.prevFixed60ChainTransforms.count
                        ? referenceState.prevFixed60ChainTransforms[rank] : nil
                    chainsByKey[chain.chainKey] = PreservedChainState(
                        jointSettings: chain.jointSettings,
                        colliderGroupMask: chain.colliderGroupMask,
                        windScale: chain.windScale,
                        tipTravelLimit: chain.tipTravelLimit,
                        currPositions: currSlice,
                        prevPositions: prevSlice,
                        refCurrTails: Array(liveRefCurrTails[range]),
                        refPrevTails: Array(liveRefPrevTails[range]),
                        refRotations: Array(liveRefRotations[range]),
                        restLimits: restSlice,
                        restLimitsSynthCount: synthCount,
                        restLimitsSignature: restSig,
                        prevAppliedUnrepVelocity: savedAppliedVel,
                        prevFrameUnrepVelocity: savedFrameVel,
                        prevFixed60Transform: savedPrevTransform,
                        isAsleep: asleep,
                        sleepCounter: counter,
                        lastRootPos: lastRoot
                    )
                }
            }
        }

        // Drop rebound host subtrees from the captured rest-pose snapshot so bind-pose
        // edits (e.g. VRMModelEditor.updateNodeBindPose) recompute those subtrees from
        // their updated initial TRS while preserving unaffected host ancestors.
        var preservedRestNodes = referenceState.restPoseNodes
        if !model.rebindNodeIDs.isEmpty && !preservedRestNodes.isEmpty {
            let rebindIDs = model.rebindNodeIDs
            for node in model.nodes {
                var cursor: VRMNode? = node
                var visited = Set<ObjectIdentifier>()
                while let current = cursor {
                    let id = ObjectIdentifier(current)
                    if rebindIDs.contains(id) {
                        preservedRestNodes.removeValue(forKey: ObjectIdentifier(node))
                        break
                    }
                    guard visited.insert(id).inserted else { break }
                    cursor = current.parent
                }
            }
        }

        let syntheticIdentities = referenceState.syntheticColliders.map {
            (ObjectIdentifier($0.collider.node), $0.isUpperArm)
        }

        return DynamicRebuildSnapshot(
            chainsByKey: chainsByKey,
            pendingForeignSnapshot: pendingForeignSnapshot,
            pendingExternalColliders: pendingExternalColliders,
            previousForeignForSleep: previousForeignForSleep,
            previousExternalForSleep: previousExternalForSleep,
            prevFixed60ExternalVelocity: referenceState.prevFixed60ExternalVelocity,
            airflowPhase: referenceState.airflowPhase,
            restPoseNodes: preservedRestNodes,
            restPoseModelID: referenceState.restPoseModelID,
            hadActiveLayout: committedLayout != nil,
            prevFixed60Synthetics: referenceState.prevFixed60Synthetics,
            previousSyntheticColliders: referenceState.previousSyntheticColliders,
            prevSyntheticIdentities: syntheticIdentities
        )
    }

    /// Fills the buffers made at load. Call without holding the model's lock.
    func populateSpringBoneData(model: VRMModel) throws {
        guard model.hasAnySpringBoneLocked(),
              let buffers = model.springBoneBuffers,
              model.device != nil else {
            return
        }
        let layout = try ComposedSpringBoneLayout.build(model: model)
        let counts = layout.colliderCounts()
        // Springs changed in place keep the buffers of the previous setup until a rebuild.
        guard buffers.numBones == layout.totalBones, buffers.numSpheres == counts.spheres,
              buffers.numCapsules == counts.capsules else {
            return try model.withLock { try rebuildSpringBoneData(model: model, warmupNewChainSteps: 0) }
        }
        model.rebindNodeIDs.removeAll()
        try populateSpringBoneData(model: model, layout: layout, preserving: nil, warmupNewChainSteps: 0)
    }

    private func populateSpringBoneData(
        model: VRMModel,
        layout: ComposedSpringBoneLayout,
        preserving snapshot: DynamicRebuildSnapshot?,
        warmupNewChainSteps: Int
    ) throws {
        guard let buffers = model.springBoneBuffers else { return }

        // Advance layout generation immediately under snapshotLock so any in-flight
        // async GPU completion handler from a previous layout is cleanly discarded.
        snapshotLock.lock()
        physicsLayoutGeneration &+= 1
        invalidateSolverSnapshotLocked()
        latestPositionsSnapshot.removeAll(keepingCapacity: true)
        latestPrevPositionsSnapshot.removeAll(keepingCapacity: true)
        latestCompletedFrame = 0
        lastAppliedFrame = 0
        snapshotLock.unlock()

        activeLayout = layout
        committedLayout = layout

        if let snapshot {
            pendingForeignSnapshot = snapshot.pendingForeignSnapshot
            pendingExternalColliders = snapshot.pendingExternalColliders
            previousForeignForSleep = snapshot.previousForeignForSleep
            previousExternalForSleep = snapshot.previousExternalForSleep
        } else {
            warnedAugmentationOptOut = false
            warnedCrowdReasons.removeAll()
            previousCollisionPolicyForSleep = nil
            previousAirflowModeForSleep = nil
            peerArmContacts = []
            pendingForeignSnapshot = ForeignColliderSnapshot()
            pendingExternalColliders = ForeignColliderSnapshot()
            previousForeignForSleep = ForeignColliderSnapshot()
            previousExternalForSleep = ForeignColliderSnapshot()
        }
        activeForeignSpheres = 0
        activeForeignCapsules = 0

        let syntheticGroupBit = layout.syntheticGroupBit
        foreignColliderGroupIndex = layout.foreignColliderGroupIndex
        let boneIndex = layout.totalBones
        chainColliderMasks = layout.chains.map(\.colliderGroupMask)
        rebuildTargetCaptureCaches(model: model, layout: layout)
        chainRanges = solverGeometry.ranges
        lastSleepSample = 0
        sleepOrientations.removeAll(keepingCapacity: true)
        sleepGate = SpringBoneSleepGate(chainCount: chainRanges.count)
        let hostChainCount = layout.chains.prefix(while: { $0.sourceIsHost }).count
        let hostSyntheticEnabled = (0..<hostChainCount).map { (chainColliderMasks[$0] & syntheticGroupBit) != 0 }
        let ringDetection = SpringBoneSkirtRingDetector.buildCollisionAux(
            model: model,
            hasSyntheticColliders: layout.syntheticGroupBit != 0,
            chainSyntheticEnabled: hostSyntheticEnabled
        )
        var combinedAux = ringDetection.aux
        if combinedAux.count < boneIndex {
            combinedAux.append(contentsOf: repeatElement(SpringBoneCollisionAux(), count: boneIndex - combinedAux.count))
        } else if combinedAux.count > boneIndex {
            combinedAux = Array(combinedAux.prefix(boneIndex))
        }
        let useSegments = model.enableSpringBoneSegmentCollision && hostChainCount > 0
        if useSegments {
            var start = 0
            for chain in layout.chains.prefix(hostChainCount) {
                let end = start + chain.jointNodes.count
                if chain.allowsEnhancedContacts {
                    for i in start..<end { combinedAux[i].flags |= SpringBoneCollisionAux.segmentContact }
                }
                start = end
            }
        }
        let auxUploaded = buffers.updateCollisionAux(combinedAux)
        let hasRingNeighbors = auxUploaded && ringDetection.hasRingNeighbors
        ringChainComponents = hasRingNeighbors ? ringDetection.ringChainComponents : []
        let thighs = [VRMHumanoidBone.leftUpperLeg, .rightUpperLeg].compactMap { model.humanoid?.getBoneNode($0) }
        garmentThighs = thighs.compactMap { node in
            model.springBone?.syntheticColliders.first {
                if case .capsule = $0.shape { return $0.node == node }
                return false
            }
        }
        garmentMasks = garmentThighs.isEmpty ? [:] : ringDetection.garmentMasks.compactMapValues {
            device.makeBuffer(bytes: $0, length: $0.count, options: .storageModeShared)
        }
        cachedModelScale = calculateModelScaleFromRestLengths()
        var restoredAsleep = [Bool](repeating: false, count: chainRanges.count)
        var restoredCounters = [Int](repeating: 0, count: chainRanges.count)
        var newChainIndices: [Int] = []
        lastRootPositions = layout.chains.map { $0.jointNodes.first.flatMap { $0 }?.worldPosition ?? .zero }
        for (chainIdx, chain) in layout.chains.enumerated() where chainIdx < chainRanges.count {
            let range = chainRanges[chainIdx]
            if let saved = snapshot?.chainsByKey[chain.chainKey],
               !chain.chainKey.isEmpty,
               saved.currPositions.count == range.count,
               saved.prevPositions.count == range.count {
                if saved.hasSameDynamics(as: chain) {
                    restoredAsleep[chainIdx] = saved.isAsleep
                    restoredCounters[chainIdx] = saved.sleepCounter
                }
                lastRootPositions[chainIdx] = saved.lastRootPos ?? lastRootPositions[chainIdx]
            } else {
                newChainIndices.append(chainIdx)
            }
        }
        lastExecutedIntegrationMode = integrationMode
        lastExecutedCollisionPolicy = effectiveCollisionPolicy
        prepareReferenceStateForPopulate(
            model: model,
            buffers: buffers,
            layout: layout,
            preserving: snapshot,
            newChainIndices: newChainIndices,
            warmupNewChainSteps: warmupNewChainSteps
        )
        sleepGate.restoreState(asleep: restoredAsleep, counters: restoredCounters, ranges: chainRanges)
        writeInitialSleepFlags(restoredAsleep)
        seedSolverSnapshot(model: model)
    }

    struct CachedWritebackChain {
        let chainIndex: Int
        let nodes: [VRMNode]
        let parents: [VRMNode?]
        let globalIndices: [Int]
        let isNextDirectChild: [Bool]
    }
    var cachedWritebackChains: [CachedWritebackChain] = []
    private var writebackCacheGeneration: UInt64 = .max
    private var writebackCacheHierarchyRevision: UInt64 = .max

    func refreshWritebackCacheIfNeeded(layout: ComposedSpringBoneLayout, boneCount: Int) {
        let hierarchyRev = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
        if writebackCacheGeneration == physicsLayoutGeneration
            && writebackCacheHierarchyRevision == hierarchyRev
            && !cachedWritebackChains.isEmpty {
            return
        }
        cachedWritebackChains.removeAll(keepingCapacity: true)
        cachedWritebackChains.reserveCapacity(layout.chains.count)
        var globalBoneIndex = 0
        for (chainIndex, chain) in layout.chains.enumerated() {
            guard !chain.jointNodes.isEmpty else { continue }
            guard globalBoneIndex < boneCount else { break }

            var nodes: [VRMNode] = []
            var parents: [VRMNode?] = []
            var globalIndices: [Int] = []
            nodes.reserveCapacity(chain.jointNodes.count)
            parents.reserveCapacity(chain.jointNodes.count)
            globalIndices.reserveCapacity(chain.jointNodes.count)

            for node in chain.jointNodes {
                guard globalBoneIndex < boneCount else { break }
                defer { globalBoneIndex += 1 }
                guard let node else { continue }
                nodes.append(node)
                parents.append(node.parent)
                globalIndices.append(globalBoneIndex)
            }

            if nodes.count == chain.jointNodes.count, nodes.count >= 2 {
                var isDirect: [Bool] = []
                isDirect.reserveCapacity(nodes.count - 1)
                for i in 0..<(nodes.count - 1) {
                    isDirect.append(parents[i + 1] === nodes[i])
                }
                cachedWritebackChains.append(CachedWritebackChain(
                    chainIndex: chainIndex,
                    nodes: nodes,
                    parents: parents,
                    globalIndices: globalIndices,
                    isNextDirectChild: isDirect
                ))
            }
        }
        writebackCacheGeneration = physicsLayoutGeneration
        writebackCacheHierarchyRevision = hierarchyRev
    }

    /// Read back GPU-computed bone positions and update VRMNode transforms
    func writeBonesToNodes(model: VRMModel) {
        writeReferenceBonesToNodes(model: model)
    }

    /// Updates `node`'s world transform in O(1) without recursively walking `nextChainNode`
    /// (which will be updated in the next iteration of the chain loop), while still
    /// propagating to any side-branch children so the entire subtree remains consistent.
    @inline(__always)
    func propagateChainNode(
        _ node: VRMNode,
        parent: VRMNode?,
        nextChainNode: VRMNode,
        isDirectChild: Bool
    ) {
        if isDirectChild {
            if let parent {
                node.updateWorldTransformShallow(parentWorld: parent.worldMatrix)
            } else {
                node.updateWorldTransformShallow()
            }
            let children = node.children
            if children.count > 1 {
                let myWorld = node.worldMatrix
                for i in 0..<children.count {
                    let child = children[i]
                    if child !== nextChainNode {
                        child.updateWorldTransformFromParent(myWorld)
                    }
                }
            }
        } else {
            // Non-contiguous chain topology (intermediate non-spring bone): fall back to full walk.
            if let parent {
                node.updateWorldTransformFromParent(parent.worldMatrix)
            } else {
                node.updateWorldTransform()
            }
        }
    }

    // MARK: - Frame Interpolation State Capture

    /// `true` when `layout` has the joints, chain order and collider counts that the last
    /// `populateSpringBoneData` allocated `buffers` and the solver state for, so either
    /// solver can adopt it in place without a rebuild.
    func layoutMatchesCommittedStructure(
        _ layout: ComposedSpringBoneLayout,
        buffers: SpringBoneBuffers
    ) -> Bool {
        guard let committed = committedLayout,
              layout.totalBones == buffers.numBones,
              layout.chains.count == committed.chains.count,
              zip(layout.chains, committed.chains).allSatisfy({ $0.chainKey == $1.chainKey }) else {
            return false
        }
        let counts = layout.colliderCounts()
        return counts.spheres == buffers.numSpheres && counts.capsules == buffers.numCapsules
    }

    /// Ensures the pre-resolved flat caches match `model`'s current revisions.
    func ensureTargetCaptureCaches(model: VRMModel) {
        let modelID = ObjectIdentifier(model)
        let parentRev = VRMNode.parentHierarchyRevision.load(ordering: .relaxed)
        if cachedCacheModelID == modelID &&
           cachedSpringBoneRevision == model.springBoneRevision &&
           cachedParentHierarchyRevision == parentRev {
            return
        }
        // Re-compose layout whenever springBoneRevision or model changed so in-place
        // collider shape/node mutations (e.g. collider reattachment or offset edits)
        // propagate into the flat collider tables immediately — ONLY if the rebuilt
        // layout keeps the committed structure. Structural changes, including
        // same-size reorders, defer to rebuildSpringBoneData so activeLayout never desyncs.
        if cachedCacheModelID != modelID || cachedSpringBoneRevision != model.springBoneRevision || activeLayout == nil {
            if let buffers = model.springBoneBuffers,
               let rebuilt = try? ComposedSpringBoneLayout.build(model: model),
               layoutMatchesCommittedStructure(rebuilt, buffers: buffers) {
                activeLayout = rebuilt
            }
        }
        if let layout = activeLayout {
            rebuildTargetCaptureCaches(model: model, layout: layout, parentRev: parentRev)
        }
    }

    private func rebuildTargetCaptureCaches(
        model: VRMModel,
        layout: ComposedSpringBoneLayout,
        parentRev: UInt64? = nil
    ) {
        cachedCacheModelID = ObjectIdentifier(model)
        cachedSpringBoneRevision = model.springBoneRevision
        cachedParentHierarchyRevision = parentRev ?? VRMNode.parentHierarchyRevision.load(ordering: .relaxed)

        // 1. Flat root nodes
        cachedRootNodes.removeAll(keepingCapacity: true)
        cachedRootNodes.reserveCapacity(layout.chains.count)
        for chain in layout.chains {
            if let first = chain.jointNodes.first, let rootNode = first {
                cachedRootNodes.append(rootNode)
            }
        }

        rebuildSolverGeometry(layout: layout)

        cachedSphereColliders.removeAll(keepingCapacity: true)
        cachedCapsuleColliders.removeAll(keepingCapacity: true)
        cachedPlaneColliders.removeAll(keepingCapacity: true)

        func appendCached(_ collider: ComposedCollider) {
            switch collider.shape {
            case .sphere(let offset, let radius):
                cachedSphereColliders.append(CachedSphereEntry(
                    node: collider.node, offset: offset, radius: radius, groupMask: collider.groupMask, inside: false, isSynthetic: collider.isSynthetic))
            case .insideSphere(let offset, let radius):
                cachedSphereColliders.append(CachedSphereEntry(
                    node: collider.node, offset: offset, radius: radius, groupMask: collider.groupMask, inside: true, isSynthetic: collider.isSynthetic))
            case .capsule(let offset, let radius, let tail):
                cachedCapsuleColliders.append(CachedCapsuleEntry(
                    node: collider.node, offset: offset, tail: tail, radius: radius, groupMask: collider.groupMask, inside: false, isSynthetic: collider.isSynthetic))
            case .insideCapsule(let offset, let radius, let tail):
                cachedCapsuleColliders.append(CachedCapsuleEntry(
                    node: collider.node, offset: offset, tail: tail, radius: radius, groupMask: collider.groupMask, inside: true, isSynthetic: collider.isSynthetic))
            case .plane(let offset, let normal):
                cachedPlaneColliders.append(CachedPlaneEntry(
                    node: collider.node, offset: offset, normal: normal, groupMask: collider.groupMask))
            }
        }

        for collider in layout.authoredColliders {
            appendCached(collider)
        }
        for collider in layout.syntheticColliders {
            appendCached(collider)
        }
    }
    private func populateTargetColliderTransforms() {
        targetSphereColliders.removeAll(keepingCapacity: true)
        targetCapsuleColliders.removeAll(keepingCapacity: true)
        targetPlaneColliders.removeAll(keepingCapacity: true)

        let allowSynthetic = effectiveCollisionPolicy == .enhanced

        targetSphereColliders.reserveCapacity(cachedSphereColliders.count)
        for entry in cachedSphereColliders {
            let wm = entry.node.worldMatrix
            let worldRotation = simd_float3x3(
                SIMD3<Float>(wm[0][0], wm[0][1], wm[0][2]),
                SIMD3<Float>(wm[1][0], wm[1][1], wm[1][2]),
                SIMD3<Float>(wm[2][0], wm[2][1], wm[2][2])
            )
            let worldPos = SIMD3<Float>(wm[3][0], wm[3][1], wm[3][2])
            let worldCenter = worldPos + worldRotation * entry.offset
            let mask: UInt32 = (entry.isSynthetic && !allowSynthetic) ? 0 : entry.groupMask
            targetSphereColliders.append(SphereCollider(
                center: worldCenter, radius: entry.radius, groupMask: mask, inside: entry.inside))
        }

        targetCapsuleColliders.reserveCapacity(cachedCapsuleColliders.count)
        for entry in cachedCapsuleColliders {
            let wm = entry.node.worldMatrix
            let worldRotation = simd_float3x3(
                SIMD3<Float>(wm[0][0], wm[0][1], wm[0][2]),
                SIMD3<Float>(wm[1][0], wm[1][1], wm[1][2]),
                SIMD3<Float>(wm[2][0], wm[2][1], wm[2][2])
            )
            let worldPos = SIMD3<Float>(wm[3][0], wm[3][1], wm[3][2])
            let worldP0 = worldPos + worldRotation * entry.offset
            let worldP1 = worldPos + worldRotation * entry.tail
            let mask: UInt32 = (entry.isSynthetic && !allowSynthetic) ? 0 : entry.groupMask
            targetCapsuleColliders.append(CapsuleCollider(
                p0: worldP0, p1: worldP1, radius: entry.radius, groupMask: mask, inside: entry.inside))
        }

        targetPlaneColliders.reserveCapacity(cachedPlaneColliders.count)
        for entry in cachedPlaneColliders {
            let wm = entry.node.worldMatrix
            let worldRotation = simd_float3x3(
                SIMD3<Float>(wm[0][0], wm[0][1], wm[0][2]),
                SIMD3<Float>(wm[1][0], wm[1][1], wm[1][2]),
                SIMD3<Float>(wm[2][0], wm[2][1], wm[2][2])
            )
            let worldPos = SIMD3<Float>(wm[3][0], wm[3][1], wm[3][2])
            let worldPoint = worldPos + worldRotation * entry.offset
            let worldNormal = worldRotation * entry.normal
            let normalizedNormal = simd_length(worldNormal) > 0.001 ? simd_normalize(worldNormal) : SIMD3<Float>(0, 1, 0)
            targetPlaneColliders.append(PlaneCollider(
                point: worldPoint, normal: normalizedNormal, groupMask: entry.groupMask))
        }

        // Apply runtime radius overrides (e.g., for hair clipping prevention)
        if !sphereColliderRadiusOverrides.isEmpty {
            for (index, overrideRadius) in sphereColliderRadiusOverrides {
                if index < targetSphereColliders.count {
                    targetSphereColliders[index].radius = overrideRadius
                }
            }
        }
    }

    private func calculateModelScaleFromRestLengths() -> Float {
        // Use max non-zero rest length as a reasonable proxy for model scale
        // Typical VRM models have rest lengths of 0.05-0.15m for hair/cloth bones
        let nonZeroLengths = solverGeometry.restLengths.filter { $0 > 0.001 }
        guard !nonZeroLengths.isEmpty else {
            return 1.0 // Default scale if no valid rest lengths
        }

        // Average rest length, normalized so that ~0.1m = 1.0 scale
        let avgLength = nonZeroLengths.reduce(0, +) / Float(nonZeroLengths.count)
        let normalizedScale = avgLength / 0.1  // 0.1m is typical bone length at scale 1.0

        return max(normalizedScale, VRMConstants.Physics.minScaleForThreshold)
    }
    func warmupPhysics(model: VRMModel, steps: Int = 30) {
        warmupReferencePhysics(model: model, steps: steps)
    }

    func setChainTravelLimits(_ limits: [Int: VRMSpringBoneChainTravelLimit]) {
        guard chainTravelLimits != limits else { return }
        chainTravelLimits = limits
        travelLimitsRevision &+= 1
    }

    private func rebuildSolverGeometry(layout: ComposedSpringBoneLayout) {
        var geometry = SpringBoneSolverGeometry()
        geometry.joints.reserveCapacity(layout.totalBones)
        for chain in layout.chains {
            let start = geometry.joints.count
            for (i, node) in chain.jointNodes.enumerated() {
                let rotation = node?.initialRotation ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
                let scale = node?.initialScale ?? SIMD3<Float>(repeating: 1)
                let next = i + 1 < chain.jointNodes.count ? chain.jointNodes[i + 1] : nil
                let (child, prefix) = Self.computeChainChildRelativeGeometry(head: node, child: next)
                if i > 0, let parent = chain.jointNodes[i - 1], let node {
                    geometry.restLengths.append(Self.computeBindRestLength(parent: parent, child: node))
                } else {
                    geometry.restLengths.append(0)
                }
                geometry.joints.append(.init(
                    rotation: rotation, scale: scale,
                    local: Self.composeAffineTRS(translation: node.map(Self.jointTranslation) ?? .zero,
                                                 rotation: rotation, scale: scale),
                    child: child, prefix: prefix
                ))
            }
            geometry.names.append(chain.name)
            geometry.ranges.append(start..<geometry.joints.count)
        }
        solverGeometry = geometry
    }

    static func jointTranslation(_ node: VRMNode) -> SIMD3<Float> {
        let translation = node.initialTranslation == .zero ? node.translation : node.initialTranslation
        return simd_length_squared(translation).isFinite ? translation : .zero
    }

    static func composeAffineTRS(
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

    static func computeChainChildRelativeGeometry(
        head: VRMNode?,
        child: VRMNode?
    ) -> (initialLocalChildPos: SIMD3<Float>, childRelativePrefix: float4x4) {
        guard let head, let child else {
            return (.zero, matrix_identity_float4x4)
        }
        if child.parent === head {
            return (jointTranslation(child), matrix_identity_float4x4)
        }
        var intermediates: [VRMNode] = []
        var cursor = child.parent
        while let node = cursor, node !== head {
            intermediates.append(node)
            cursor = node.parent
        }
        if cursor === head {
            var prefix = matrix_identity_float4x4
            for node in intermediates.reversed() {
                prefix = prefix * Self.composeAffineTRS(
                    translation: node.initialTranslation,
                    rotation: node.initialRotation,
                    scale: node.initialScale
                )
            }
            let pos4 = prefix * SIMD4<Float>(jointTranslation(child), 1.0)
            return (SIMD3<Float>(pos4.x, pos4.y, pos4.z), prefix)
        }
        let headBindInv = VRMSkeletonRemapper.bindWorldMatrix(of: head).inverse
        let childBindPos = VRMSkeletonRemapper.bindWorldMatrix(of: child).columns.3
        let localPos4 = headBindInv * childBindPos
        return (SIMD3<Float>(localPos4.x, localPos4.y, localPos4.z), matrix_identity_float4x4)
    }
}

enum SpringBoneError: Error {
    case failedToLoadShaders
    case invalidBoneData
    case bufferAllocationFailed
}
