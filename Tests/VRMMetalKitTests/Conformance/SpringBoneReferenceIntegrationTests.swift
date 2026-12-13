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

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Cross-player calibration and parity tests for the explicit
/// `VRMC_springBone` 1.0 reference Verlet integration path
/// (`VRMSpringBoneIntegrationMode.vrm1Reference`, issue #530).
///
/// Validates:
/// 1. Metal GPU reference kernel vs. an independent CPU implementation of the
///    VRMC_springBone 1.0 reference algorithm (matching UniVRM and three-vrm)
///    on two-link chains driven by the same translated and rotating anchor.
/// 2. Frame-rate schedules: 30, 60, 90, 120 Hz plus alternating frame intervals.
/// 3. Center space, zero and nonzero gravity, capsule contact with nonzero
///    joint radius (plus a second collider in sequence), and a half-rotation
///    (`weight = 0.5`) `VRMC_node_constraint` helper on a separate sibling.
/// 4. Exact length-projected tail parity BEFORE colliders and AFTER EACH
///    collider on every link and every frame.
/// 5. Checked-in golden signed tip traces across all schedules and gravity modes.
/// 6. End-to-end `VRMRenderer` reference replay path and preservation of the
///    default `.pbd` behavior.
final class SpringBoneReferenceIntegrationTests: XCTestCase {

    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not create Metal command queue")
        }
        self.device = device
        self.commandQueue = queue
    }

    // MARK: - 1. Metal ABI Layout Parity

    func testReferenceStructLayoutsMatchMetalHeader() {
        XCTAssertEqual(MemoryLayout<ReferenceStepParamsGPU>.stride, 32)
        XCTAssertEqual(MemoryLayout<ReferenceStepParamsGPU>.alignment, 16)

        XCTAssertEqual(MemoryLayout<ReferenceChainDescGPU>.stride, 320)
        XCTAssertEqual(MemoryLayout<ReferenceChainDescGPU>.alignment, 16)

        XCTAssertEqual(MemoryLayout<ReferenceJointDescGPU>.stride, 256)
        XCTAssertEqual(MemoryLayout<ReferenceJointDescGPU>.alignment, 16)

        XCTAssertEqual(MemoryLayout<ReferenceColliderGPU>.stride, 48)
        XCTAssertEqual(MemoryLayout<ReferenceColliderGPU>.alignment, 16)

        XCTAssertEqual(MemoryLayout<ReferenceSegmentTraceHeaderGPU>.stride, 32)
        XCTAssertEqual(MemoryLayout<ReferenceSegmentTraceHeaderGPU>.alignment, 16)
    }

    // MARK: - 2. GPU vs CPU Parity (Before & After Each Collider)

    func testGPUReferenceMatchesCPUAcrossRatesAndAlternatingIntervals() throws {
        for gravityPower: Float in [0.0, 0.8] {
            for schedule in FrameSchedule.allCases {
                let gpu = try runGPUSimulation(
                    schedule: schedule,
                    gravityPower: gravityPower,
                    useCenter: true,
                    includeColliders: true
                )
                let cpu = try runCPUSimulation(
                    schedule: schedule,
                    gravityPower: gravityPower,
                    useCenter: true,
                    includeColliders: true
                )

                XCTAssertEqual(gpu.frames.count, cpu.frames.count,
                    "\(schedule.label) g=\(gravityPower): frame count mismatch")
                XCTAssertGreaterThan(gpu.frames.count, 0)

                var capsuleContactFrames = 0
                var maxCapsuleDeflection: Float = 0
                var secondColliderContactFrames = 0

                for (frameIdx, (gf, cf)) in zip(gpu.frames, cpu.frames).enumerated() {
                    let tag = "\(schedule.label) g=\(gravityPower) frame=\(frameIdx)"

                    // Half-rotation helper sibling must match exact slerp(rest, rest*delta, 0.5)
                    // and be undisturbed by SpringBone writeback.
                    let quatErr = min(
                        simd_length(gf.helperRotation.vector - cf.helperRotation.vector),
                        simd_length(gf.helperRotation.vector + cf.helperRotation.vector)
                    )
                    XCTAssertLessThan(quatErr, 1e-5,
                        "\(tag): half-rotation helper sibling drifted (GPU=\(gf.helperRotation), CPU=\(cf.helperRotation))")

                    // Signed tip offset (tipWorld - anchorWorld) must match GPU vs CPU.
                    let tipErr = simd_distance(gf.signedTipOffset, cf.signedTipOffset)
                    XCTAssertLessThan(tipErr, 2e-5,
                        "\(tag): signed tip offset GPU=\(gf.signedTipOffset) vs CPU=\(cf.signedTipOffset)")

                    // Written-back tip node world position must match GPU buffer position.
                    let nodeTipErr = simd_distance(gf.tipNodeWorldPos, gf.tipBufferWorldPos)
                    XCTAssertLessThan(nodeTipErr, 2e-5,
                        "\(tag): tip node writeback \(gf.tipNodeWorldPos) != buffer \(gf.tipBufferWorldPos)")

                    // Per-link traces: length-projected tails BEFORE colliders and AFTER EACH collider.
                    XCTAssertEqual(gf.segmentTraces.count, 2, "\(tag): expected 2 links")
                    XCTAssertEqual(cf.segmentTraces.count, 2, "\(tag): expected 2 CPU links")

                    for (segIdx, (gs, cs)) in zip(gf.segmentTraces, cf.segmentTraces).enumerated() {
                        let segTag = "\(tag) seg=\(segIdx)"
                        XCTAssertEqual(gs.boneLength, cs.boneLength, accuracy: 1e-5, "\(segTag): boneLength")
                        XCTAssertLessThan(simd_distance(gs.headPosition, cs.headPosition), 2e-5,
                            "\(segTag): headPosition mismatch")

                        // Before colliders: GPU == CPU and exact bone length.
                        XCTAssertLessThan(simd_distance(gs.tailBeforeColliders, cs.tailBeforeColliders), 2e-5,
                            "\(segTag): tailBeforeColliders GPU=\(gs.tailBeforeColliders) CPU=\(cs.tailBeforeColliders)")
                        let lenBefore = simd_distance(gs.tailBeforeColliders, gs.headPosition)
                        XCTAssertEqual(lenBefore, gs.boneLength, accuracy: 1e-5,
                            "\(segTag): pre-collider tail not projected to boneLength")

                        // After each collider: GPU == CPU and exact bone length after every collider.
                        XCTAssertEqual(gs.tailsAfterEachCollider.count, 2, "\(segTag): expected 2 colliders")
                        XCTAssertEqual(gs.tailsAfterEachCollider.count, cs.tailsAfterEachCollider.count)
                        for (colIdx, (gt, ct)) in zip(gs.tailsAfterEachCollider, cs.tailsAfterEachCollider).enumerated() {
                            XCTAssertLessThan(simd_distance(gt, ct), 2e-5,
                                "\(segTag) col=\(colIdx): post-collider tail GPU=\(gt) CPU=\(ct)")
                            let lenAfter = simd_distance(gt, gs.headPosition)
                            XCTAssertEqual(lenAfter, gs.boneLength, accuracy: 1e-5,
                                "\(segTag) col=\(colIdx): post-collider tail not projected to boneLength")
                        }

                        // Track capsule contact (collider 0 is the capsule on the half-rotation helper)
                        // and second collider contact (collider 1).
                        let capsuleDelta = simd_distance(gs.tailsAfterEachCollider[0], gs.tailBeforeColliders)
                        if capsuleDelta > 1e-4 {
                            capsuleContactFrames += 1
                            maxCapsuleDeflection = max(maxCapsuleDeflection, capsuleDelta)
                        }
                        let secondDelta = simd_distance(gs.tailsAfterEachCollider[1], gs.tailsAfterEachCollider[0])
                        if secondDelta > 1e-4 {
                            secondColliderContactFrames += 1
                        }
                    }
                }

                // Non-vacuity: capsule contact with nonzero joint radius must actually engage.
                XCTAssertGreaterThan(capsuleContactFrames, 0,
                    "\(schedule.label) g=\(gravityPower): capsule collider never contacted chain")
                XCTAssertGreaterThan(maxCapsuleDeflection, 0.005,
                    "\(schedule.label) g=\(gravityPower): capsule deflection too small (\(maxCapsuleDeflection) m)")
                XCTAssertGreaterThan(secondColliderContactFrames, 0,
                    "\(schedule.label) g=\(gravityPower): second collider never contacted chain")
            }
        }
    }

    // MARK: - 3. Center Space + Zero vs Nonzero Gravity Isolation

    func testCenterNodeIsolatesCenterMotionWhileWorldGravityStillActs() throws {
        let withCenterZeroG = try runGPUSimulation(
            schedule: .hz60, gravityPower: 0.0, useCenter: true, includeColliders: false
        )
        let withoutCenterZeroG = try runGPUSimulation(
            schedule: .hz60, gravityPower: 0.0, useCenter: false, includeColliders: false
        )
        let withCenterWithG = try runGPUSimulation(
            schedule: .hz60, gravityPower: 0.8, useCenter: true, includeColliders: false
        )
        let cpuWithoutCenterZeroG = try runCPUSimulation(
            schedule: .hz60, gravityPower: 0.0, useCenter: false, includeColliders: false
        )
        let cpuWithCenterWithG = try runCPUSimulation(
            schedule: .hz60, gravityPower: 0.8, useCenter: true, includeColliders: false
        )

        // GPU == CPU for both center=nil and center!=nil.
        for (i, (g, c)) in zip(withoutCenterZeroG.frames, cpuWithoutCenterZeroG.frames).enumerated() {
            XCTAssertLessThan(simd_distance(g.signedTipOffset, c.signedTipOffset), 2e-5,
                "withoutCenter frame \(i) diverged from CPU")
        }
        for (i, (g, c)) in zip(withCenterWithG.frames, cpuWithCenterWithG.frames).enumerated() {
            XCTAssertLessThan(simd_distance(g.signedTipOffset, c.signedTipOffset), 2e-5,
                "withCenter g=0.8 frame \(i) diverged from CPU")
        }

        // Center=0 vs center=nil must produce distinct trajectories under center motion.
        let maxCenterDivergence = zip(withCenterZeroG.frames, withoutCenterZeroG.frames)
            .map { simd_distance($0.signedTipOffset, $1.signedTipOffset) }
            .max() ?? 0
        XCTAssertGreaterThan(maxCenterDivergence, 0.01,
            "Moving center node must produce a distinct trajectory vs world space (got \(maxCenterDivergence) m)")

        // Zero vs nonzero gravity must produce lower (more negative Y) signed tip trace.
        let finalZeroG = try XCTUnwrap(withCenterZeroG.frames.last?.signedTipOffset)
        let finalWithG = try XCTUnwrap(withCenterWithG.frames.last?.signedTipOffset)
        XCTAssertLessThan(finalWithG.y, finalZeroG.y - 0.002,
            "Nonzero gravity must pull tip further in -Y (zeroG=\(finalZeroG), withG=\(finalWithG))")
    }

    // MARK: - 4. Golden Signed Tip Traces (30, 60, 90, 120 Hz + Alternating)

    func testGoldenSignedTipTracesAcrossRatesAndAlternatingIntervals() throws {
        // Each golden entry records the signed tip displacement (tipWorld - anchorWorld)
        // in metres at the final frame of the 0.5 s replay (plus mid-swing frame)
        // for the full calibration rig: two-link chain, moving center, translated &
        // rotating anchor, capsule contact with nonzero hitRadius, second collider,
        // and half-rotation helper on a separate sibling.
        let cases: [GoldenSignedCase] = Self.goldenSignedTipCases

        var midByScheduleZeroG: [FrameSchedule: SIMD3<Float>] = [:]
        var finalByScheduleZeroG: [FrameSchedule: SIMD3<Float>] = [:]

        for gCase in cases {
            let gpu = try runGPUSimulation(
                schedule: gCase.schedule,
                gravityPower: gCase.gravityPower,
                useCenter: true,
                includeColliders: true
            )
            let cpu = try runCPUSimulation(
                schedule: gCase.schedule,
                gravityPower: gCase.gravityPower,
                useCenter: true,
                includeColliders: true
            )

            let gpuMid = gpu.frames[gCase.midIndex].signedTipOffset
            let cpuMid = cpu.frames[gCase.midIndex].signedTipOffset
            let gpuFinal = try XCTUnwrap(gpu.frames.last?.signedTipOffset)
            let cpuFinal = try XCTUnwrap(cpu.frames.last?.signedTipOffset)

            if gCase.gravityPower == 0.0 {
                midByScheduleZeroG[gCase.schedule] = gpuMid
                finalByScheduleZeroG[gCase.schedule] = gpuFinal
            }

            let tag = "\(gCase.schedule.label) g=\(gCase.gravityPower)"
            assertSignedVectorEqual(gpuMid, gCase.expectedMid, accuracy: 5e-5, "\(tag) GPU mid[\(gCase.midIndex)]")
            assertSignedVectorEqual(cpuMid, gCase.expectedMid, accuracy: 5e-5, "\(tag) CPU mid[\(gCase.midIndex)]")
            assertSignedVectorEqual(gpuFinal, gCase.expectedFinal, accuracy: 5e-5, "\(tag) GPU final")
            assertSignedVectorEqual(cpuFinal, gCase.expectedFinal, accuracy: 5e-5, "\(tag) CPU final")
        }

        // Frame-rate dependence sanity check: in VRMC_springBone 1.0 reference Verlet,
        // drag is applied per update step without dt*60 scaling, so 30/60/90/120 Hz
        // genuinely produce distinct signed tip traces rather than resampling to 120 Hz.
        let m30 = try XCTUnwrap(midByScheduleZeroG[.hz30])
        let m60 = try XCTUnwrap(midByScheduleZeroG[.hz60])
        let m120 = try XCTUnwrap(midByScheduleZeroG[.hz120])
        let f30 = try XCTUnwrap(finalByScheduleZeroG[.hz30])
        let f120 = try XCTUnwrap(finalByScheduleZeroG[.hz120])
        XCTAssertGreaterThan(simd_distance(m30, m120), 1e-2,
            "30 Hz and 120 Hz reference mid-swing traces must reflect direct per-frame deltaTime stepping")
        XCTAssertGreaterThan(simd_distance(m60, m120), 1.5e-3,
            "60 Hz and 120 Hz reference mid-swing traces must reflect direct per-frame deltaTime stepping")
        XCTAssertGreaterThan(simd_distance(f30, f120), 1e-2,
            "30 Hz and 120 Hz reference final traces must reflect direct per-frame deltaTime stepping")
    }

    // MARK: - 5. End-to-End VRMRenderer Reference Replay Mode

    @MainActor
    func testVRMRendererReferenceReplayModeEndToEndWithHalfRotationHelper() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.8, useCenter: true, includeColliders: true)
        var config = RendererConfig()
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.springBoneIntegrationMode = .vrm1Reference
        renderer.captureSpringBoneReferenceTrace = true
        renderer.loadModelWithoutWarmup(rig.model)

        // Compare against independent CPU reference across alternating frame intervals.
        let schedule = FrameSchedule.alternating
        let cpu = try runCPUSimulation(
            schedule: schedule,
            gravityPower: 0.8,
            useCenter: true,
            includeColliders: true
        )

        var elapsed: Double = 0
        for (frameIdx, dt) in schedule.intervals.enumerated() {
            elapsed += dt
            // Drive ONLY center and anchor (do NOT manually call ConstraintSolver!):
            // VRMRenderer in .vrm1Reference mode must solve the half-rotation sibling
            // constraint automatically before stepping SpringBone.
            applyRigPose(rig: rig, time: elapsed, moveCenter: true, solveConstraints: false)

            renderer.simulationDeltaTime = dt
            guard let cb = commandQueue.makeCommandBuffer() else {
                throw XCTSkip("Could not create command buffer")
            }
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()

            let cf = cpu.frames[frameIdx]
            let tipPos = rig.tipNode.worldPosition
            let anchorPos = rig.anchorNode.worldPosition
            let signedTip = tipPos - anchorPos

            XCTAssertLessThan(simd_distance(signedTip, cf.signedTipOffset), 2e-5,
                "VRMRenderer frame \(frameIdx): signed tip \(signedTip) != CPU \(cf.signedTipOffset)")

            let helperErr = min(
                simd_length(rig.helperNode.rotation.vector - cf.helperRotation.vector),
                simd_length(rig.helperNode.rotation.vector + cf.helperRotation.vector)
            )
            XCTAssertLessThan(helperErr, 1e-5,
                "VRMRenderer frame \(frameIdx): half-rotation helper sibling mismatch")

            let traces = renderer.latestSpringBoneReferenceTrace
            XCTAssertEqual(traces.count, 2, "VRMRenderer frame \(frameIdx): expected 2 segment traces")
            for (segIdx, (gt, ct)) in zip(traces, cf.segmentTraces).enumerated() {
                XCTAssertLessThan(simd_distance(gt.tailBeforeColliders, ct.tailBeforeColliders), 2e-5,
                    "VRMRenderer frame \(frameIdx) seg \(segIdx): pre-collider mismatch")
                XCTAssertEqual(gt.tailsAfterEachCollider.count, ct.tailsAfterEachCollider.count)
                for (cIdx, (ga, ca)) in zip(gt.tailsAfterEachCollider, ct.tailsAfterEachCollider).enumerated() {
                    XCTAssertLessThan(simd_distance(ga, ca), 2e-5,
                        "VRMRenderer frame \(frameIdx) seg \(segIdx) col \(cIdx): post-collider mismatch")
                }
            }
        }
    }

    // MARK: - 6. Default PBD Behavior Preserved

    @MainActor
    func testDefaultPBDModeIsPreservedAndDistinctFromReferenceMode() throws {
        let renderer = VRMRenderer(device: device)
        XCTAssertEqual(renderer.springBoneIntegrationMode, .pbd,
            "Default integration mode must remain .pbd for existing clients")

        // Run the same rig in .pbd vs .vrm1Reference and verify PBD stays deterministic
        // and distinct from reference mode, and that dt == 0 is a no-op in reference mode.
        let rigPBD1 = try makeCalibrationRig(gravityPower: 0.0, useCenter: true, includeColliders: false)
        let rigPBD2 = try makeCalibrationRig(gravityPower: 0.0, useCenter: true, includeColliders: false)
        let rigRef = try makeCalibrationRig(gravityPower: 0.0, useCenter: true, includeColliders: false)

        let sysPBD1 = try SpringBoneComputeSystem(device: device)
        try sysPBD1.populateSpringBoneData(model: rigPBD1.model)

        let sysPBD2 = try SpringBoneComputeSystem(device: device)
        try sysPBD2.populateSpringBoneData(model: rigPBD2.model)

        let sysRef = try SpringBoneComputeSystem(device: device)
        sysRef.integrationMode = .vrm1Reference
        try sysRef.populateSpringBoneData(model: rigRef.model)

        // Zero deltaTime in reference mode must be a strict no-op.
        let preZeroTip = SpringBoneTestFixtures.readBonePosition(model: rigRef.model, boneIndex: 2)
        sysRef.update(model: rigRef.model, deltaTime: 0.0, commandBuffer: nil)
        sysRef.waitForPendingFrame()
        let postZeroTip = SpringBoneTestFixtures.readBonePosition(model: rigRef.model, boneIndex: 2)
        XCTAssertEqual(preZeroTip, postZeroTip, "deltaTime == 0 in .vrm1Reference must be a no-op")

        var t: Double = 0
        let dt: Double = 1.0 / 60.0
        for _ in 0..<20 {
            t += dt
            applyRigPose(rig: rigPBD1, time: t, moveCenter: true, solveConstraints: true)
            applyRigPose(rig: rigPBD2, time: t, moveCenter: true, solveConstraints: true)
            applyRigPose(rig: rigRef, time: t, moveCenter: true, solveConstraints: true)

            sysPBD1.update(model: rigPBD1.model, deltaTime: dt, commandBuffer: nil)
            sysPBD1.waitForPendingFrame()
            sysPBD1.writeBonesToNodes(model: rigPBD1.model)

            sysPBD2.update(model: rigPBD2.model, deltaTime: dt, commandBuffer: nil)
            sysPBD2.waitForPendingFrame()
            sysPBD2.writeBonesToNodes(model: rigPBD2.model)

            sysRef.update(model: rigRef.model, deltaTime: dt, commandBuffer: nil)
            sysRef.waitForPendingFrame()
            sysRef.writeBonesToNodes(model: rigRef.model)
        }

        let pbdTip1 = SpringBoneTestFixtures.readBonePosition(model: rigPBD1.model, boneIndex: 2)
        let pbdTip2 = SpringBoneTestFixtures.readBonePosition(model: rigPBD2.model, boneIndex: 2)
        let refTip = SpringBoneTestFixtures.readBonePosition(model: rigRef.model, boneIndex: 2)

        XCTAssertEqual(pbdTip1.x.bitPattern, pbdTip2.x.bitPattern, "PBD mode must stay bit-deterministic")
        XCTAssertEqual(pbdTip1.y.bitPattern, pbdTip2.y.bitPattern, "PBD mode must stay bit-deterministic")
        XCTAssertEqual(pbdTip1.z.bitPattern, pbdTip2.z.bitPattern, "PBD mode must stay bit-deterministic")
        XCTAssertGreaterThan(simd_distance(pbdTip1, refTip), 1e-3,
            "PBD and VRMC_springBone 1.0 reference paths must remain distinct algorithms")
    }

    @MainActor
    func testSwitchingToReferenceModeAfterLoadCapturesRestPose() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.0, useCenter: true, includeColliders: true)
        var config = RendererConfig()
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.loadModelWithoutWarmup(rig.model)

        // Opt in AFTER loadModelWithoutWarmup: didSet must seed reference state at frame 0.
        renderer.springBoneIntegrationMode = .vrm1Reference

        let cpu = try runCPUSimulation(
            schedule: .hz60,
            gravityPower: 0.0,
            useCenter: true,
            includeColliders: true
        )

        var elapsed: Double = 0
        for (i, dt) in FrameSchedule.hz60.intervals.prefix(10).enumerated() {
            elapsed += dt
            applyRigPose(rig: rig, time: elapsed, moveCenter: true, solveConstraints: false)
            renderer.simulationDeltaTime = dt
            guard let cb = commandQueue.makeCommandBuffer() else {
                throw XCTSkip("Could not create command buffer")
            }
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()

            let actual = rig.tipNode.worldPosition - rig.anchorNode.worldPosition
            XCTAssertLessThan(simd_distance(actual, cpu.frames[i].signedTipOffset), 2e-5,
                "Post-load mode switch frame \(i) diverged from CPU")
        }
    }

    // MARK: - 7. Review Regression Tests (Nested Chains, Cosmetics, Mode Switch, Warnings, Mismatch)

    /// Finding 1: Nested spring chains (a child chain rooted under a joint of a parent
    /// chain, both directly and via an intermediate non-spring node) must evaluate
    /// parent-before-child on the SAME frame even when authored in reverse order.
    func testNestedSpringChainsEvaluateParentBeforeChildOnSameFrame() throws {
        func makeNestedModel() throws -> (
            model: VRMModel,
            anchor: VRMNode,
            parentTip: VRMNode,
            directChildTip: VRMNode,
            indirectChildTip: VRMNode
        ) {
            let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
            model.nodes.removeAll()

            let anchor = VRMNode(index: 0, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "anchor", translation: SIMD3<Float>(0, 1.0, 0)))
            // Parent chain: p0 (1) -> p1 (2) -> p2 (3)
            let p0 = VRMNode(index: 1, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "parent_0", translation: SIMD3<Float>(0, -0.02, 0)))
            let p1 = VRMNode(index: 2, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "parent_1", translation: SIMD3<Float>(0, -0.12, 0)))
            let p2 = VRMNode(index: 3, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "parent_2", translation: SIMD3<Float>(0, -0.10, 0)))
            // Direct nested child chain hanging off parent_1: c0 (4) -> c1 (5)
            let c0 = VRMNode(index: 4, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "directChild_0", translation: SIMD3<Float>(0.04, 0, 0)))
            let c1 = VRMNode(index: 5, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "directChild_1", translation: SIMD3<Float>(0, -0.09, 0)))
            // Indirect nested child chain hanging off terminal parent_2 via intermediate node (6):
            // inter (6) -> d0 (7) -> d1 (8)
            let inter = VRMNode(index: 6, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "intermediate", translation: SIMD3<Float>(-0.03, -0.01, 0.02)))
            let d0 = VRMNode(index: 7, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "indirectChild_0", translation: SIMD3<Float>(0, -0.02, 0)))
            let d1 = VRMNode(index: 8, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
                name: "indirectChild_1", translation: SIMD3<Float>(0, -0.08, 0)))

            p0.parent = anchor; anchor.children.append(p0)
            p1.parent = p0; p0.children.append(p1)
            p2.parent = p1; p1.children.append(p2)
            c0.parent = p1; p1.children.append(c0)
            c1.parent = c0; c0.children.append(c1)
            inter.parent = p2; p2.children.append(inter)
            d0.parent = inter; inter.children.append(d0)
            d1.parent = d0; d0.children.append(d1)

            model.nodes = [anchor, p0, p1, p2, c0, c1, inter, d0, d1]
            anchor.updateWorldTransform()
            model.device = device

            func makeJoint(_ idx: Int, stiffness: Float, drag: Float, g: Float) -> VRMSpringJoint {
                var j = VRMSpringJoint(node: idx)
                j.stiffness = stiffness
                j.dragForce = drag
                j.gravityPower = g
                j.gravityDir = SIMD3<Float>(0, -1, 0)
                j.hitRadius = 0.01
                return j
            }

            // Intentionally author child chains BEFORE parent chain so naive index
            // ordering or parallel dispatch without dependency sorting fails.
            var directChildSpring = VRMSpring(name: "DirectChild")
            directChildSpring.joints = [makeJoint(4, stiffness: 0.8, drag: 0.35, g: 0.5), VRMSpringJoint(node: 5)]

            var indirectChildSpring = VRMSpring(name: "IndirectChild")
            indirectChildSpring.joints = [makeJoint(7, stiffness: 0.9, drag: 0.3, g: 0.4), VRMSpringJoint(node: 8)]

            var parentSpring = VRMSpring(name: "Parent")
            parentSpring.joints = [
                makeJoint(1, stiffness: 0.9, drag: 0.35, g: 0.6),
                makeJoint(2, stiffness: 0.7, drag: 0.35, g: 0.6),
                VRMSpringJoint(node: 3),
            ]

            var sb = VRMSpringBone()
            sb.springs = [directChildSpring, indirectChildSpring, parentSpring]
            model.springBone = sb

            let buffers = SpringBoneBuffers(device: device)
            buffers.allocateBuffers(numBones: 7, numSpheres: 0, numCapsules: 0)
            model.springBoneBuffers = buffers
            model.springBoneGlobalParams = SpringBoneTestFixtures.defaultGlobalParams(numBones: 7)
            return (model, anchor, p2, c1, d1)
        }

        let gpuRig = try makeNestedModel()
        let cpuRig = try makeNestedModel()

        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        try system.populateSpringBoneData(model: gpuRig.model)

        XCTAssertEqual(system.referenceState.levelRanges.count, 2,
            "Parent chain must sit in level 0 and dependent child chains in level 1")

        let cpuSolver = CPUReferenceSpringBoneSolver(model: cpuRig.model)
        let dt: Double = 1.0 / 60.0

        for frame in 1...20 {
            let t = Float(frame) * Float(dt)
            let offset = SIMD3<Float>(0.10 * sin(2 * .pi * 2.0 * t), 0.03 * cos(2 * .pi * 1.5 * t), 0.06 * sin(2 * .pi * t))
            let rot = simd_quatf(angle: 0.6 * sin(2 * .pi * 1.5 * t), axis: simd_normalize(SIMD3<Float>(0.3, 0.8, 0.5)))

            for anchor in [gpuRig.anchor, cpuRig.anchor] {
                anchor.translation = anchor.initialTranslation + offset
                anchor.rotation = rot
                anchor.updateLocalMatrix()
                anchor.updateWorldTransform()
            }

            system.update(model: gpuRig.model, deltaTime: dt, commandBuffer: nil)
            system.waitForPendingFrame()
            system.writeBonesToNodes(model: gpuRig.model)

            _ = cpuSolver.step(deltaTime: Float(dt))

            XCTAssertLessThan(simd_distance(gpuRig.parentTip.worldPosition, cpuRig.parentTip.worldPosition), 2e-5,
                "Frame \(frame): parent tip mismatch GPU vs CPU")
            XCTAssertLessThan(simd_distance(gpuRig.directChildTip.worldPosition, cpuRig.directChildTip.worldPosition), 2e-5,
                "Frame \(frame): direct nested child tip mismatch GPU vs CPU (must use same-frame parent pose)")
            XCTAssertLessThan(simd_distance(gpuRig.indirectChildTip.worldPosition, cpuRig.indirectChildTip.worldPosition), 2e-5,
                "Frame \(frame): indirect nested child tip mismatch GPU vs CPU (must use same-frame terminal parent pose)")
        }
    }

    /// Finding 2: Ignored PBD-only inputs (wind, externalVelocity, foreign/external colliders)
    /// emit one-time warnings in `.vrm1Reference` mode, while runtime sphere radius overrides apply.
    func testReferenceModeWarnsOnIgnoredInputsAndAppliesSphereRadiusOverride() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.0, useCenter: true, includeColliders: true)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        try system.populateSpringBoneData(model: rig.model)

        // Feed PBD-only inputs.
        rig.model.springBoneGlobalParams?.windAmplitude = 2.0
        rig.model.springBoneGlobalParams?.externalVelocity = SIMD3<Float>(1.0, 0, 0)
        system.setForeignColliders(ForeignColliderSnapshot(
            spheres: [SphereCollider(center: .zero, radius: 0.1)], capsules: []))
        system.setExternalColliders(ForeignColliderSnapshot(
            spheres: [SphereCollider(center: .zero, radius: 0.1)], capsules: []))

        system.update(model: rig.model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()

        XCTAssertEqual(
            system.referenceState.warnedIgnoredInputs,
            [.wind, .externalVelocity, .foreignColliders, .externalColliders],
            "All four PBD-only inputs must record a one-time diagnostic warning in .vrm1Reference mode"
        )

        // Verify runtime sphere collider radius override takes effect in .vrm1Reference mode.
        let baseRig = try makeCalibrationRig(gravityPower: 0.0, useCenter: false, includeColliders: true)
        let overrideRig = try makeCalibrationRig(gravityPower: 0.0, useCenter: false, includeColliders: true)

        let baseSys = try SpringBoneComputeSystem(device: device)
        baseSys.integrationMode = .vrm1Reference
        try baseSys.populateSpringBoneData(model: baseRig.model)

        let overrideSys = try SpringBoneComputeSystem(device: device)
        overrideSys.integrationMode = .vrm1Reference
        try overrideSys.populateSpringBoneData(model: overrideRig.model)
        // Sphere 0 is the only sphere collider (authored at offset (0.02, -0.22, 0.045), r=0.045);
        // inflating it to 0.12 pushes the tip strongly on frame 1.
        overrideSys.setSphereColliderRadius(index: 0, radius: 0.12)

        baseSys.update(model: baseRig.model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        baseSys.waitForPendingFrame()
        overrideSys.update(model: overrideRig.model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        overrideSys.waitForPendingFrame()

        let baseTip = SpringBoneTestFixtures.readBonePosition(model: baseRig.model, boneIndex: 2)
        let overrideTip = SpringBoneTestFixtures.readBonePosition(model: overrideRig.model, boneIndex: 2)
        XCTAssertGreaterThan(simd_distance(baseTip, overrideTip), 0.01,
            "setSphereColliderRadius must affect sphere collision in .vrm1Reference mode")
    }

    /// Finding 3: If `model.springBone` changes bone count without reallocating buffers,
    /// reference mode logs the mismatch once, caches the failed revision instead of rebuilding
    /// every frame, and recovers cleanly once `rebuildSpringBoneData` runs.
    func testReferenceModeBoneCountMismatchLogsOnceAndRecoversAfterRebuild() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.0, useCenter: false, includeColliders: false)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        try system.populateSpringBoneData(model: rig.model)

        // Mutate springBone in place to a mismatched bone count without reallocating buffers.
        let extraNode = VRMNode(index: 6, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "spring_3", translation: SIMD3<Float>(0, -0.08, 0)))
        extraNode.parent = rig.tipNode
        rig.tipNode.children.append(extraNode)
        rig.model.nodes.append(extraNode)
        rig.centerNode.updateWorldTransform()

        var sb = try XCTUnwrap(rig.model.springBone)
        sb.springs[0].joints.append(VRMSpringJoint(node: 6))
        rig.model.springBone = sb

        // Step 3 times: mismatch should be logged/recorded ONCE, not rebuilt every frame.
        for _ in 0..<3 {
            system.update(model: rig.model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
            system.waitForPendingFrame()
        }
        XCTAssertEqual(system.referenceState.structureMismatchCount, 1,
            "Bone-count mismatch must be recorded once per (layoutGeneration, springBoneRevision), not retried every frame")

        // Full rebuild reconciles buffer size and resumes simulation cleanly.
        try system.rebuildSpringBoneData(model: rig.model, warmupNewChainSteps: 0)
        XCTAssertEqual(rig.model.springBoneBuffers?.numBones, 4)
        XCTAssertEqual(system.referenceState.chainMeta.count, 1)
        system.update(model: rig.model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertEqual(system.referenceState.structureMismatchCount, 1)
    }

    /// Finding 4: Cosmetic attachment chains must collide with bound host body colliders
    /// in `.vrm1Reference` mode just as they do in `.pbd`.
    func testCosmeticAttachmentChainCollidesWithHostBodyInReferenceMode() throws {
        let gltf = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"{"asset":{"version":"2.0"}}"#.utf8))
        let humanoid = VRMHumanoid()
        humanoid.humanBones[.hips] = VRMHumanoid.VRMHumanBone(node: 0)
        humanoid.humanBones[.head] = VRMHumanoid.VRMHumanBone(node: 1)

        let model = VRMModel(specVersion: .v1_0, meta: VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/"),
                             humanoid: humanoid, gltf: gltf)
        model.device = device

        let hips = VRMNode(index: 0, name: "Hips", translation: SIMD3<Float>(0, 1.0, 0))
        let head = VRMNode(index: 1, name: "Head", translation: SIMD3<Float>(0, 0.5, 0))
        head.setParentOffline(hips); hips.children.append(head)
        hips.updateWorldTransform()
        model.nodes = [hips, head]

        // Host authored collider directly overlapping the attachment ponytail's hanging path.
        var hostSB = VRMSpringBone()
        hostSB.colliders = [
            VRMCollider(node: 1, shape: .sphere(offset: SIMD3<Float>(0.02, -0.12, -0.02), radius: 0.08))
        ]
        hostSB.colliderGroups = [VRMColliderGroup(name: "HeadBody", colliders: [0])]
        model.springBone = hostSB
        model.finalizeModelLocalBounds()

        // Build cosmetic ponytail attached to head with `.allHostColliders` binding.
        let p0 = VRMNode(index: 0, name: "Pony_0", translation: SIMD3<Float>(0, 0, -0.02))
        let p1 = VRMNode(index: 1, name: "Pony_1", translation: SIMD3<Float>(0, -0.12, 0))
        let p2 = VRMNode(index: 2, name: "Pony_2", translation: SIMD3<Float>(0, -0.12, 0))
        p1.setParentOffline(p0); p0.children.append(p1)
        p2.setParentOffline(p1); p1.children.append(p2)
        p0.updateWorldTransform()

        var attSB = VRMSpringBone()
        var sp = VRMSpring(name: "PonyChain")
        sp.joints = [0, 1, 2].map { idx in
            var j = VRMSpringJoint(node: idx)
            j.stiffness = 0.5
            j.dragForce = 0.4
            j.gravityPower = 0.5
            j.gravityDir = SIMD3<Float>(0, -1, 0)
            j.hitRadius = 0.02
            return j
        }
        attSB.springs = [sp]

        let asset = VRMCosmeticAsset(
            name: "Ponytail", specVersion: .v1_0, nodes: [p0, p1, p2],
            meshes: [], materials: [], textures: [], skins: [],
            rootNodeIndices: [0], humanoid: nil, springBone: attSB,
            faceLandmarks: nil, pbrFallbackMaterialIndices: [], estimatedBufferBytes: 512
        )
        _ = try model.attach(asset, to: .head)

        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        system.captureReferenceTrace = true
        try system.rebuildSpringBoneData(model: model, warmupNewChainSteps: 0)

        let layout = try XCTUnwrap(system.activeLayout)
        XCTAssertEqual(layout.chains.count, 1)
        XCTAssertEqual(layout.chains[0].orderedColliderIndices, [0],
            "Attachment chain must include bound host authored collider in orderedColliderIndices")

        system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        system.writeBonesToNodes(model: model)

        let traces = system.latestReferenceStepTrace
        XCTAssertEqual(traces.count, 2)
        XCTAssertEqual(traces[0].tailsAfterEachCollider.count, 1)
        let deflection = simd_distance(traces[0].tailsAfterEachCollider[0], traces[0].tailBeforeColliders)
        XCTAssertGreaterThan(deflection, 0.02,
            "Host body sphere must deflect cosmetic attachment chain in .vrm1Reference mode (got \(deflection) m)")
    }

    /// Finding 5: Attaching or detaching a cosmetic in `.vrm1Reference` mode must preserve
    /// surviving chains' live center-space momentum and trajectory (matching an un-swapped
    /// control avatar), seeding and warming up only newly added chains.
    func testDynamicCosmeticAttachDetachPreservesSurvivingChainStateInReferenceMode() throws {
        func makeHost() throws -> VRMModel {
            let gltf = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"{"asset":{"version":"2.0"}}"#.utf8))
            let humanoid = VRMHumanoid()
            humanoid.humanBones[.hips] = VRMHumanoid.VRMHumanBone(node: 0)
            humanoid.humanBones[.head] = VRMHumanoid.VRMHumanBone(node: 1)

            let model = VRMModel(specVersion: .v1_0, meta: VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/"),
                                 humanoid: humanoid, gltf: gltf)
            model.device = device

            let hips = VRMNode(index: 0, name: "Hips", translation: SIMD3<Float>(0, 1.0, 0))
            let head = VRMNode(index: 1, name: "Head", translation: SIMD3<Float>(0, 0.5, 0))
            let h0 = VRMNode(index: 2, name: "Host_0", translation: SIMD3<Float>(-0.1, 0, 0))
            let h1 = VRMNode(index: 3, name: "Host_1", translation: SIMD3<Float>(0, -0.12, 0))
            let h2 = VRMNode(index: 4, name: "Host_2", translation: SIMD3<Float>(0, -0.12, 0))
            head.setParentOffline(hips); hips.children.append(head)
            h0.setParentOffline(head); head.children.append(h0)
            h1.setParentOffline(h0); h0.children.append(h1)
            h2.setParentOffline(h1); h1.children.append(h2)
            hips.updateWorldTransform()
            model.nodes = [hips, head, h0, h1, h2]

            var sp = VRMSpring(name: "HostHair")
            sp.center = 0
            sp.joints = [2, 3, 4].map { idx in
                var j = VRMSpringJoint(node: idx)
                j.stiffness = 0.6
                j.dragForce = 0.3
                j.gravityPower = 0.5
                j.gravityDir = SIMD3<Float>(0, -1, 0)
                j.hitRadius = 0.02
                return j
            }
            var sb = VRMSpringBone()
            sb.springs = [sp]
            model.springBone = sb
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
            model.finalizeModelLocalBounds()
            return model
        }

        let control = try makeHost()
        let subject = try makeHost()

        let controlSys = try SpringBoneComputeSystem(device: device)
        controlSys.integrationMode = .vrm1Reference
        try controlSys.populateSpringBoneData(model: control)

        let subjectSys = try SpringBoneComputeSystem(device: device)
        subjectSys.integrationMode = .vrm1Reference
        try subjectSys.populateSpringBoneData(model: subject)

        func stepBoth(_ frame: Int) {
            let x = 0.12 * sin(Float(frame) * 0.35)
            for (m, sys) in [(control, controlSys), (subject, subjectSys)] {
                m.nodes[1].translation = SIMD3<Float>(x, 0.5, 0)
                m.updateNodeTransforms()
                sys.update(model: m, deltaTime: 1.0 / 60.0, commandBuffer: nil)
                sys.waitForPendingFrame()
                sys.writeBonesToNodes(model: m)
            }
        }

        // Build up genuine live momentum on both avatars.
        for f in 1...8 { stepBoth(f) }

        // Attach a new cosmetic chain mid-motion with selective warmup.
        let p0 = VRMNode(index: 0, name: "Cos_0", translation: SIMD3<Float>(0.1, 0, 0))
        let p1 = VRMNode(index: 1, name: "Cos_1", translation: SIMD3<Float>(0, -0.10, 0))
        p1.setParentOffline(p0); p0.children.append(p1)
        p0.updateWorldTransform()
        var attSB = VRMSpringBone()
        var attSp = VRMSpring(name: "CosChain")
        attSp.joints = [0, 1].map { idx in
            var j = VRMSpringJoint(node: idx)
            j.stiffness = 0.5; j.dragForce = 0.4; j.gravityPower = 0.5; j.hitRadius = 0.02
            return j
        }
        attSB.springs = [attSp]
        let cosmetic = VRMCosmeticAsset(
            name: "Charm", specVersion: .v1_0, nodes: [p0, p1],
            meshes: [], materials: [], textures: [], skins: [],
            rootNodeIndices: [0], humanoid: nil, springBone: attSB,
            faceLandmarks: nil, pbrFallbackMaterialIndices: [], estimatedBufferBytes: 256
        )

        let handle = try subject.attach(cosmetic, to: .head)
        try subjectSys.rebuildSpringBoneData(model: subject, warmupNewChainSteps: 8)

        // Continue stepping: surviving host chain must track the un-swapped control bit-for-bit!
        for f in 9...14 {
            stepBoth(f)
            let cPos = control.springBoneBuffers!.getCurrentPositions()
            let sPos = subject.springBoneBuffers!.getCurrentPositions()
            for b in 0..<3 {
                XCTAssertLessThan(simd_distance(cPos[b], sPos[b]), 2e-5,
                    "After attach frame \(f) bone \(b): surviving chain diverged from un-swapped control")
            }
        }

        // Detach the cosmetic and verify surviving chain still tracks control.
        subject.detach(handle)
        try subjectSys.rebuildSpringBoneData(model: subject, warmupNewChainSteps: 0)
        for f in 15...18 {
            stepBoth(f)
            let cPos = control.springBoneBuffers!.getCurrentPositions()
            let sPos = subject.springBoneBuffers!.getCurrentPositions()
            for b in 0..<3 {
                XCTAssertLessThan(simd_distance(cPos[b], sPos[b]), 2e-5,
                    "After detach frame \(f) bone \(b): surviving chain diverged from un-swapped control")
            }
        }
    }

    /// Finding 6: Switching `VRMRenderer.springBoneIntegrationMode` from `.vrm1Reference`
    /// back to `.pbd` resets stale PBD root/center/interpolation state and clears `referenceState`.
    @MainActor
    func testSwitchingBackFromReferenceToPBDResetsPBDStateCleanly() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.5, useCenter: true, includeColliders: false)
        var config = RendererConfig()
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.loadModelWithoutWarmup(rig.model)

        // Switch to reference mode and translate/rotate center + anchor far away so any
        // stale pre-switch PBD center/root history would cause a huge jump if not reset.
        renderer.springBoneIntegrationMode = .vrm1Reference
        var elapsed: Double = 0
        let dt: Double = 1.0 / 60.0
        for _ in 0..<12 {
            elapsed += dt
            applyRigPose(rig: rig, time: elapsed, moveCenter: true, solveConstraints: false)
            renderer.simulationDeltaTime = dt
            guard let cb = commandQueue.makeCommandBuffer() else { throw XCTSkip("No CB") }
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        // Switch back to .pbd at the displaced pose. The setter is lock-free and
        // defers teardown to the next simulation step under model.lock.
        renderer.springBoneIntegrationMode = .pbd
        XCTAssertNotNil(renderer.springBoneComputeSystem?.referenceState.currTailBuffer,
            "Setter must not race the render thread by clearing referenceState outside model.lock")

        // Step one PBD frame at the held pose: must clear referenceState under model.lock,
        // stay finite, exact length, and near anchor (no phantom center delta or catapult).
        renderer.simulationDeltaTime = dt
        guard let cb = commandQueue.makeCommandBuffer() else { throw XCTSkip("No CB") }
        renderer.advanceSimulation(commandBuffer: cb)
        cb.commit()
        cb.waitUntilCompleted()

        XCTAssertNil(renderer.springBoneComputeSystem?.referenceState.currTailBuffer,
            "Switching back to .pbd must release referenceState GPU buffers on the next step")

        SpringBoneTestFixtures.assertNoNaNPositions(model: rig.model)
        let tipPos = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 2)
        let midPos = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 1)
        let rootPos = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 0)
        XCTAssertEqual(simd_distance(midPos, rootPos), 0.12, accuracy: 2e-3,
            "First PBD frame after switching back from .vrm1Reference must preserve link 0 rest length")
        XCTAssertEqual(simd_distance(tipPos, midPos), 0.10, accuracy: 2e-3,
            "First PBD frame after switching back from .vrm1Reference must preserve link 1 rest length")
    }

    /// A spring edit that keeps the bone count but moves the joints to other nodes pauses
    /// reference integration on the allocated layout, then drives only the new nodes once
    /// `rebuildSpringBoneData` reallocates the solver state for them.
    func testSameSizeSpringReorderPausesReferenceUntilRebuildThenDrivesNewNodes() throws {
        let rig = try makeTwoBranchRig()
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        try system.populateSpringBoneData(model: rig.model)

        stepSystem(system, model: rig.model, frames: 5)
        XCTAssertGreaterThan(simd_angle(rig.branchA0.rotation), 0.05, "branchA0 should deflect under lateral gravity")
        XCTAssertEqual(simd_angle(rig.branchB0.rotation), 0, accuracy: 1e-5, "branchB0 must still be at rest")

        rig.branchA0.rotation = rig.branchA0.initialRotation
        rig.branchA0.updateLocalMatrix()
        rig.root.updateWorldTransform()
        var edited = VRMSpringBone()
        edited.springs = [rig.longChain]
        rig.model.springBone = edited

        stepSystem(system, model: rig.model, frames: 5)
        XCTAssertEqual(system.referenceState.structureMismatchCount, 1,
            "An unrebuilt same-size reorder must be recorded as a structure mismatch once")
        XCTAssertEqual(simd_angle(rig.branchB0.rotation), 0, accuracy: 1e-5,
            "New nodes must not be driven before the solver state is rebuilt for them")
        XCTAssertEqual(simd_angle(rig.branchA0.rotation), 0, accuracy: 1e-5,
            "Old nodes must not be written while reference integration is paused")

        try system.rebuildSpringBoneData(model: rig.model, warmupNewChainSteps: 0)
        stepSystem(system, model: rig.model, frames: 5)
        XCTAssertGreaterThan(simd_angle(rig.branchB0.rotation), 0.05,
            "After the rebuild, reference rotations must drive the new branch")
        XCTAssertEqual(simd_angle(rig.branchA0.rotation), 0, accuracy: 1e-5,
            "After the rebuild, the old branch must receive no rotations")
    }

    /// Reference mode must leave the layout the PBD solver state was built for in place:
    /// an unrebuilt same-size reorder keeps PBD's generation, chain ranges and layouts as
    /// allocated, and after the rebuild PBD drives the new chain with its own rest length.
    func testUnrebuiltSameSizeReorderInReferenceModeLeavesPBDLayoutUntouched() throws {
        let rig = try makeTwoBranchRig()
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        try system.populateSpringBoneData(model: rig.model)
        stepSystem(system, model: rig.model, frames: 3)

        let generation = system.physicsLayoutGeneration
        let ranges = system.chainRanges
        let committedKeys = system.committedLayout?.chains.map(\.chainKey)

        var edited = VRMSpringBone()
        edited.springs = [rig.longChain]
        rig.model.springBone = edited
        stepSystem(system, model: rig.model, frames: 3)

        XCTAssertEqual(system.physicsLayoutGeneration, generation,
            "Reference mode must not advance the layout generation for an unrebuilt edit")
        XCTAssertEqual(system.chainRanges, ranges,
            "Reference mode must not rewrite PBD chain ranges for an unrebuilt edit")
        XCTAssertEqual(system.committedLayout?.chains.map(\.chainKey), committedKeys,
            "Reference mode must not replace the committed layout for an unrebuilt edit")
        XCTAssertEqual(system.activeLayout?.chains.map(\.chainKey), committedKeys,
            "Reference mode must not adopt a layout with different joints without a rebuild")

        try system.rebuildSpringBoneData(model: rig.model, warmupNewChainSteps: 0)
        system.integrationMode = .pbd
        stepSystem(system, model: rig.model, frames: 10)

        SpringBoneTestFixtures.assertNoNaNPositions(model: rig.model)
        let head = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 0)
        let tail = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 1)
        XCTAssertEqual(simd_distance(head, tail), 0.30, accuracy: 2e-3,
            "PBD must simulate the rebuilt long chain with its own 30 cm rest length")
        XCTAssertGreaterThan(simd_angle(rig.branchB0.rotation), 0.05,
            "PBD must drive the rebuilt chain's nodes")
    }

    /// PBD's per-frame layout refresh must not adopt a same-size reorder either: until
    /// `rebuildSpringBoneData`, the kinematic root stays on the chain whose parameters
    /// and write-back PBD was populated for.
    func testUnrebuiltSameSizeReorderInPBDModeKeepsCommittedLayout() throws {
        let rig = try makeTwoBranchRig()
        let system = try SpringBoneComputeSystem(device: device)
        try system.populateSpringBoneData(model: rig.model)
        stepSystem(system, model: rig.model, frames: 3)
        let committedKeys = system.committedLayout?.chains.map(\.chainKey)

        var edited = VRMSpringBone()
        edited.springs = [rig.longChain]
        rig.model.springBone = edited
        stepSystem(system, model: rig.model, frames: 3)

        XCTAssertEqual(system.activeLayout?.chains.map(\.chainKey), committedKeys,
            "PBD must not adopt a layout with different joints without a rebuild")
        let head = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 0)
        XCTAssertLessThan(simd_distance(head, rig.branchA0.worldPosition), 1e-4,
            "The kinematic root must follow the committed chain's root, not the edited one")

        try system.rebuildSpringBoneData(model: rig.model, warmupNewChainSteps: 0)
        stepSystem(system, model: rig.model, frames: 10)

        let rebuiltHead = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 0)
        let rebuiltTail = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 1)
        XCTAssertLessThan(simd_distance(rebuiltHead, rig.branchB0.worldPosition), 1e-4,
            "After the rebuild, the kinematic root must follow the new chain's root")
        XCTAssertEqual(simd_distance(rebuiltHead, rebuiltTail), 0.30, accuracy: 2e-3,
            "After the rebuild, PBD must use the new chain's 30 cm rest length")
        XCTAssertGreaterThan(simd_angle(rig.branchB0.rotation), 0.05,
            "After the rebuild, PBD must drive the new chain's nodes")
    }

    /// Reference warmup must not seed or dispatch a layout the installed buffers cannot
    /// hold: an edit that installs buffers for a shorter spring pauses reference
    /// integration until a rebuild.
    func testReferenceWarmupSkipsLayoutThatNoLongerMatchesInstalledBuffers() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.5, useCenter: false, includeColliders: false)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        try system.populateSpringBoneData(model: rig.model)

        var sb = try XCTUnwrap(rig.model.springBone)
        sb.springs[0].joints.removeLast()
        rig.model.springBone = sb
        let shorter = SpringBoneBuffers(device: device)
        shorter.allocateBuffers(numBones: 2, numSpheres: 0, numCapsules: 0)
        rig.model.springBoneBuffers = shorter

        system.warmupPhysics(model: rig.model, steps: 0)

        let seededBones = system.referenceState.chainMeta.reduce(0) { $0 + $1.boneCount }
        guard seededBones <= shorter.numBones else {
            return XCTFail("Warmup built \(seededBones) reference bones for buffers that hold \(shorter.numBones)")
        }
        let framesBefore = system.simulationFrameCounter
        system.update(model: rig.model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
        system.waitForPendingFrame()
        XCTAssertEqual(system.simulationFrameCounter, framesBefore,
            "Reference integration must stay paused until the solver state is rebuilt")
        XCTAssertEqual(system.referenceState.structureMismatchCount, 1)
    }

    /// A normally loaded avatar, with authored and synthetic colliders, must pass the
    /// committed-structure check so reference integration runs instead of pausing,
    /// including after a reparent re-runs the check against the adopted layout.
    @MainActor
    func testLoadedAvatarsRunReferenceIntegrationWithoutStructureMismatch() async throws {
        for file in ["AvatarSample_A_1.0.vrm.glb", "AvatarSample_U_1.0.vrm.glb"] {
            let path = getTestModelPath(file)
            try requireFixture(path, hint: file)
            let model = try await VRMModel.load(
                from: URL(fileURLWithPath: path), device: device,
                options: VRMLoadingOptions(augmentSpringBoneColliders: true))

            var config = RendererConfig()
            config.synchronousSpringBone = true
            let renderer = VRMRenderer(device: device, config: config)
            renderer.enableSpringBone = true
            renderer.loadModelWithoutWarmup(model)
            renderer.springBoneIntegrationMode = .vrm1Reference
            let system = try XCTUnwrap(renderer.springBoneComputeSystem)

            func advance(frames: Int) throws {
                for _ in 0..<frames {
                    renderer.simulationDeltaTime = 1.0 / 60.0
                    guard let cb = commandQueue.makeCommandBuffer() else { throw XCTSkip("No CB") }
                    renderer.advanceSimulation(commandBuffer: cb)
                    cb.commit()
                    cb.waitUntilCompleted()
                }
            }

            try advance(frames: 3)
            XCTAssertEqual(system.referenceState.structureMismatchCount, 0, "\(file) must not pause reference integration")
            XCTAssertFalse(system.referenceState.chainMeta.isEmpty, "\(file) must run reference chains")

            VRMNode.parentHierarchyRevision.wrappingAdd(1, ordering: .relaxed)
            try advance(frames: 2)
            XCTAssertEqual(system.referenceState.structureMismatchCount, 0,
                "\(file) must still match its committed structure after a hierarchy revision")
            XCTAssertFalse(system.referenceState.chainMeta.isEmpty)
        }
    }

    /// Seeding reference state (an attach/detach rebuild or a warmup) must write new
    /// buffers, never ones a frame still running on the GPU was encoded with.
    func testReferenceSeedingWritesFreshBuffersInsteadOfInFlightOnes() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.5, useCenter: true, includeColliders: true)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        system.captureReferenceTrace = true
        try system.populateSpringBoneData(model: rig.model)
        stepSystem(system, model: rig.model, frames: 3)

        func liveBuffers() throws -> [(String, MTLBuffer)] {
            let state = system.referenceState
            return [
                ("prevTail", try XCTUnwrap(state.prevTailBuffer)),
                ("currTail", try XCTUnwrap(state.currTailBuffer)),
                ("outRotations", try XCTUnwrap(state.outRotationsBuffer)),
                ("outTailSnapshot", try XCTUnwrap(state.outTailSnapshotBuffer)),
                ("jointWorldMatrices", try XCTUnwrap(state.jointWorldMatricesBuffer)),
                ("traceHeaders", try XCTUnwrap(state.traceHeadersBuffer)),
                ("traceTails", try XCTUnwrap(state.traceTailsBuffer)),
            ]
        }
        let sentinel: UInt8 = 0x7F
        func poison(_ held: [(String, MTLBuffer)]) {
            for (_, buffer) in held { memset(buffer.contents(), Int32(sentinel), buffer.length) }
        }
        func assertUntouched(_ held: [(String, MTLBuffer)], after step: String) throws {
            let now = try liveBuffers()
            for ((name, old), (_, new)) in zip(held, now) {
                XCTAssertFalse(old === new, "\(step) must replace the in-flight \(name) buffer")
                let bytes = UnsafeBufferPointer(
                    start: old.contents().bindMemory(to: UInt8.self, capacity: old.length),
                    count: old.length)
                XCTAssertTrue(bytes.allSatisfy { $0 == sentinel }, "\(step) must not write the in-flight \(name) buffer")
            }
        }

        let beforeRebuild = try liveBuffers()
        poison(beforeRebuild)
        try system.rebuildSpringBoneData(model: rig.model, warmupNewChainSteps: 0)
        try assertUntouched(beforeRebuild, after: "A same-size rebuild")

        let beforeWarmup = try liveBuffers()
        poison(beforeWarmup)
        system.warmupPhysics(model: rig.model, steps: 2)
        try assertUntouched(beforeWarmup, after: "Warmup")
    }

    /// High-effort Finding 2: Per-frame-slot (`maxBufferedFrames`) readback buffers
    /// isolate concurrent async frames so frame N+1 never overwrites frame N's
    /// rotations, tail snapshots, or segment traces before frame N's completion handler runs.
    func testAsyncPerFrameSlotBuffersIsolateConcurrentReferenceFrames() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.8, useCenter: true, includeColliders: true)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        system.captureReferenceTrace = true
        try system.populateSpringBoneData(model: rig.model)

        let slots = SpringBoneBuffers.maxBufferedFrames
        XCTAssertGreaterThanOrEqual(slots, 3)

        let ref = system.referenceState
        XCTAssertGreaterThanOrEqual(ref.outRotationsBuffer?.length ?? 0, ref.outRotationsStride * slots)
        XCTAssertGreaterThanOrEqual(ref.outTailSnapshotBuffer?.length ?? 0, ref.outTailSnapshotStride * slots)
        XCTAssertGreaterThanOrEqual(ref.jointWorldMatricesBuffer?.length ?? 0, ref.jointWorldMatricesStride * slots)
        XCTAssertGreaterThanOrEqual(ref.traceHeadersBuffer?.length ?? 0, ref.traceHeadersStride * slots)
        XCTAssertGreaterThanOrEqual(ref.traceTailsBuffer?.length ?? 0, ref.traceTailsStride * slots)

        // Encode 3 distinct frames into slots 0, 1, 2 on separate command buffers before waiting.
        var commandBuffers: [MTLCommandBuffer] = []
        let dt: Double = 1.0 / 60.0
        for slot in 0..<slots {
            applyRigPose(rig: rig, time: Double(slot + 1) * 0.08, moveCenter: true, solveConstraints: true)
            guard let cb = commandQueue.makeCommandBuffer() else { throw XCTSkip("No CB") }
            var encoder: MTLComputeCommandEncoder?
            system.updateSharingEncoder(
                model: rig.model,
                deltaTime: dt,
                commandBuffer: cb,
                sharedEncoder: &encoder,
                frameBufferSlot: slot
            )
            encoder?.endEncoding()
            cb.commit()
            commandBuffers.append(cb)
        }
        for cb in commandBuffers {
            cb.waitUntilCompleted()
        }

        // Verify each slot retains its own distinct frame rotations and tail snapshots.
        guard let rotBuf = ref.outRotationsBuffer,
              let tailSnapBuf = ref.outTailSnapshotBuffer,
              let traceHdrBuf = ref.traceHeadersBuffer else {
            return XCTFail("Missing reference readback buffers")
        }

        var slotRootRots: [SIMD4<Float>] = []
        var slotTipCurrTails: [SIMD3<Float>] = []
        var slotHeadPositions: [SIMD3<Float>] = []
        let numBones = 3
        for slot in 0..<slots {
            let rotPtr = rotBuf.contents()
                .advanced(by: slot * ref.outRotationsStride)
                .bindMemory(to: SIMD4<Float>.self, capacity: numBones)
            let tailPtr = tailSnapBuf.contents()
                .advanced(by: slot * ref.outTailSnapshotStride)
                .bindMemory(to: SIMD3<Float>.self, capacity: numBones * 4)
            let hdrPtr = traceHdrBuf.contents()
                .advanced(by: slot * ref.traceHeadersStride)
                .bindMemory(to: ReferenceSegmentTraceHeaderGPU.self, capacity: 1)
            slotRootRots.append(rotPtr[0])
            slotTipCurrTails.append(tailPtr[numBones + 2]) // refCurrTail[tip]
            slotHeadPositions.append(hdrPtr[0].headPosition)
        }

        XCTAssertGreaterThan(simd_distance(slotHeadPositions[0], slotHeadPositions[1]), 1e-3,
            "Slot 0 and slot 1 trace headers must reflect their distinct frame poses")
        XCTAssertGreaterThan(simd_distance(slotHeadPositions[1], slotHeadPositions[2]), 1e-3,
            "Slot 1 and slot 2 trace headers must reflect their distinct frame poses")
        XCTAssertGreaterThan(simd_distance(slotTipCurrTails[0], slotTipCurrTails[2]), 1e-4,
            "Slot 0 and slot 2 tail snapshots must remain isolated across concurrent frames")
        XCTAssertGreaterThan(simd_length(slotRootRots[0] - slotRootRots[2]), 1e-4,
            "Slot 0 and slot 2 output rotations must remain isolated across concurrent frames")
    }

    /// High-effort Finding 3: On attach/detach rebuild in `.vrm1Reference` mode,
    /// `captureDynamicRebuildSnapshot` must restore surviving chains from the atomic
    /// completed snapshot under `snapshotLock`, not by reading live GPU buffers that
    /// an in-flight shared command buffer may be writing.
    func testDynamicRebuildSnapshotRestoresFromCompletedSnapshotNotLiveGPUBuffers() throws {
        let gltf = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"{"asset":{"version":"2.0"}}"#.utf8))
        let humanoid = VRMHumanoid()
        humanoid.humanBones[.hips] = VRMHumanoid.VRMHumanBone(node: 0)
        humanoid.humanBones[.head] = VRMHumanoid.VRMHumanBone(node: 1)

        let host = VRMModel(specVersion: .v1_0, meta: VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/"),
                            humanoid: humanoid, gltf: gltf)
        host.device = device

        let hips = VRMNode(index: 0, name: "Hips", translation: SIMD3<Float>(0, 1.0, 0))
        let head = VRMNode(index: 1, name: "Head", translation: SIMD3<Float>(0, 0.5, 0))
        let h0 = VRMNode(index: 2, name: "Host_0", translation: SIMD3<Float>(-0.1, 0, 0))
        let h1 = VRMNode(index: 3, name: "Host_1", translation: SIMD3<Float>(0, -0.12, 0))
        let h2 = VRMNode(index: 4, name: "Host_2", translation: SIMD3<Float>(0, -0.12, 0))
        head.setParentOffline(hips); hips.children.append(head)
        h0.setParentOffline(head); head.children.append(h0)
        h1.setParentOffline(h0); h0.children.append(h1)
        h2.setParentOffline(h1); h1.children.append(h2)
        hips.updateWorldTransform()
        host.nodes = [hips, head, h0, h1, h2]

        var sp = VRMSpring(name: "HostHair")
        sp.center = 0
        sp.joints = [2, 3, 4].map { idx in
            var j = VRMSpringJoint(node: idx)
            j.stiffness = 0.6; j.dragForce = 0.3; j.gravityPower = 0.8
            j.gravityDir = SIMD3<Float>(0, -1, 0); j.hitRadius = 0.02
            return j
        }
        var sb = VRMSpringBone()
        sb.springs = [sp]
        host.springBone = sb
        try host.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        host.finalizeModelLocalBounds()

        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        try system.populateSpringBoneData(model: host)

        // Step 6 frames so the completed snapshot holds genuine moving state.
        for f in 1...6 {
            host.nodes[1].translation = SIMD3<Float>(0.03 * Float(f), 0.5, 0)
            host.updateNodeTransforms()
            system.update(model: host, deltaTime: 1.0 / 60.0, commandBuffer: nil)
            system.waitForPendingFrame()
            system.writeBonesToNodes(model: host)
        }

        let (expectedRefCurr, expectedRefPrev) = system.snapshotLock.withLock {
            (system.referenceState.latestRefCurrTailsSnapshot,
             system.referenceState.latestRefPrevTailsSnapshot)
        }
        XCTAssertEqual(expectedRefCurr.count, 3)
        XCTAssertEqual(expectedRefPrev.count, 3)

        // Overwrite live GPU buffers with sentinel garbage to simulate an in-flight frame
        // writing live buffers concurrently with an attach/detach rebuild.
        let sentinel = SIMD3<Float>(999, 999, 999)
        let sentinelRot = SIMD4<Float>(999, 999, 999, 999)
        if let cBuf = system.referenceState.currTailBuffer,
           let pBuf = system.referenceState.prevTailBuffer,
           let rBuf = system.referenceState.outRotationsBuffer,
           let posC = host.springBoneBuffers?.bonePosCurr,
           let posP = host.springBoneBuffers?.bonePosPrev {
            let cPtr = cBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 3)
            let pPtr = pBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 3)
            let rPtr = rBuf.contents().bindMemory(to: SIMD4<Float>.self, capacity: 3)
            let pcPtr = posC.contents().bindMemory(to: SIMD3<Float>.self, capacity: 3)
            let ppPtr = posP.contents().bindMemory(to: SIMD3<Float>.self, capacity: 3)
            for i in 0..<3 {
                cPtr[i] = sentinel
                pPtr[i] = sentinel
                rPtr[i] = sentinelRot
                pcPtr[i] = sentinel
                ppPtr[i] = sentinel
            }
        }

        // Attach a cosmetic and rebuild: surviving host chain must restore from the
        // completed snapshot, never from the poisoned live GPU buffers.
        let p0 = VRMNode(index: 0, name: "Cos_0", translation: SIMD3<Float>(0.1, 0, 0))
        let p1 = VRMNode(index: 1, name: "Cos_1", translation: SIMD3<Float>(0, -0.10, 0))
        p1.setParentOffline(p0); p0.children.append(p1)
        p0.updateWorldTransform()
        var attSB = VRMSpringBone()
        var attSp = VRMSpring(name: "CosChain")
        attSp.joints = [0, 1].map { idx in
            var j = VRMSpringJoint(node: idx)
            j.stiffness = 0.5; j.dragForce = 0.4; j.gravityPower = 0.5; j.hitRadius = 0.02
            return j
        }
        attSB.springs = [attSp]
        let cosmetic = VRMCosmeticAsset(
            name: "Charm", specVersion: .v1_0, nodes: [p0, p1],
            meshes: [], materials: [], textures: [], skins: [],
            rootNodeIndices: [0], humanoid: nil, springBone: attSB,
            faceLandmarks: nil, pbrFallbackMaterialIndices: [], estimatedBufferBytes: 256
        )

        _ = try host.attach(cosmetic, to: .head)
        try system.rebuildSpringBoneData(model: host, warmupNewChainSteps: 0)

        guard let restoredCurrBuf = system.referenceState.currTailBuffer,
              let restoredPrevBuf = system.referenceState.prevTailBuffer else {
            return XCTFail("Missing restored tail buffers")
        }
        let restoredCurr = restoredCurrBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 5)
        let restoredPrev = restoredPrevBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 5)
        for i in 0..<3 {
            XCTAssertLessThan(simd_distance(restoredCurr[i], expectedRefCurr[i]), 1e-6,
                "Bone \(i) currTail must match completed snapshot, not poisoned live GPU buffer")
            XCTAssertLessThan(simd_distance(restoredPrev[i], expectedRefPrev[i]), 1e-6,
                "Bone \(i) prevTail must match completed snapshot, not poisoned live GPU buffer")
        }
    }

    /// High-effort Findings 4 & 5: Setting `VRMRenderer.springBoneIntegrationMode`
    /// while holding `model.lock` must not deadlock, and switching back to `.pbd`
    /// on the async (shared command-buffer) render path must safely defer cleanup
    /// and reset onto the command buffer without racing an in-flight frame.
    @MainActor
    func testSettingIntegrationModeUnderModelLockDoesNotDeadlockAndSwitchesSafelyAsync() throws {
        let rig = try makeCalibrationRig(gravityPower: 0.5, useCenter: true, includeColliders: false)
        var config = RendererConfig()
        config.synchronousSpringBone = false
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.loadModelWithoutWarmup(rig.model)

        // Setting the mode and trace flag while holding model.lock must return immediately (no deadlock).
        rig.model.withLock {
            renderer.springBoneIntegrationMode = .vrm1Reference
            renderer.springBoneIntegrationMode = .pbd
            renderer.springBoneIntegrationMode = .vrm1Reference
            renderer.captureSpringBoneReferenceTrace = true
        }

        let dt: Double = 1.0 / 60.0
        var elapsed: Double = 0
        for _ in 0..<4 {
            elapsed += dt
            applyRigPose(rig: rig, time: elapsed, moveCenter: true, solveConstraints: false)
            renderer.simulationDeltaTime = dt
            guard let cb = commandQueue.makeCommandBuffer() else { throw XCTSkip("No CB") }
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        XCTAssertNotNil(renderer.springBoneComputeSystem?.referenceState.currTailBuffer)

        // Switch back to .pbd while holding model.lock and step on the async path.
        rig.model.withLock {
            renderer.springBoneIntegrationMode = .pbd
            renderer.captureSpringBoneReferenceTrace = false
        }
        XCTAssertNotNil(renderer.springBoneComputeSystem?.referenceState.currTailBuffer,
            "Deferred mode switch must keep referenceState intact until the next step under model.lock")

        for _ in 0..<2 {
            renderer.simulationDeltaTime = dt
            guard let cb = commandQueue.makeCommandBuffer() else { throw XCTSkip("No CB") }
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }

        XCTAssertNil(renderer.springBoneComputeSystem?.referenceState.currTailBuffer,
            "Async step after switching back to .pbd must release referenceState buffers cleanly")
        SpringBoneTestFixtures.assertNoNaNPositions(model: rig.model)
        let rootPos = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 0)
        let midPos = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 1)
        let tipPos = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 2)
        XCTAssertEqual(simd_distance(midPos, rootPos), 0.12, accuracy: 2e-3)
        XCTAssertEqual(simd_distance(tipPos, midPos), 0.10, accuracy: 2e-3)
    }

    // MARK: - Frame Schedules & Golden Data

    private enum FrameSchedule: CaseIterable, Hashable {
        case hz30
        case hz60
        case hz90
        case hz120
        case alternating

        var label: String {
            switch self {
            case .hz30: return "30Hz"
            case .hz60: return "60Hz"
            case .hz90: return "90Hz"
            case .hz120: return "120Hz"
            case .alternating: return "alternating"
            }
        }

        /// Frame deltaTime sequence covering ~0.5 s of analytic anchor motion.
        var intervals: [Double] {
            switch self {
            case .hz30:
                return Array(repeating: 1.0 / 30.0, count: 15)
            case .hz60:
                return Array(repeating: 1.0 / 60.0, count: 30)
            case .hz90:
                return Array(repeating: 1.0 / 90.0, count: 45)
            case .hz120:
                return Array(repeating: 1.0 / 120.0, count: 60)
            case .alternating:
                let pattern: [Double] = [1.0 / 30.0, 1.0 / 120.0, 1.0 / 60.0, 1.0 / 90.0]
                var result: [Double] = []
                var total: Double = 0
                var i = 0
                while total < 0.5 - 1e-9 {
                    let dt = pattern[i % pattern.count]
                    result.append(dt)
                    total += dt
                    i += 1
                }
                return result
            }
        }
    }

    private struct GoldenSignedCase {
        let schedule: FrameSchedule
        let gravityPower: Float
        let midIndex: Int
        let expectedMid: SIMD3<Float>
        let expectedFinal: SIMD3<Float>
    }

    // Golden signed tip traces (tipWorld - anchorWorld, metres) verified against
    // both the Metal GPU reference kernel and the independent CPU VRMC_springBone 1.0
    // reference implementation across 30, 60, 90, 120 Hz and alternating intervals.
    private static let goldenSignedTipCases: [GoldenSignedCase] = [
        // Zero gravity (gravityPower = 0.0)
        GoldenSignedCase(
            schedule: .hz30, gravityPower: 0.0, midIndex: 7,
            expectedMid: SIMD3<Float>(-0.0058846, -0.2304553, -0.0018716),
            expectedFinal: SIMD3<Float>(0.0216428, -0.2371775, 0.0093263)
        ),
        GoldenSignedCase(
            schedule: .hz60, gravityPower: 0.0, midIndex: 15,
            expectedMid: SIMD3<Float>(0.0099458, -0.2333204, 0.0073848),
            expectedFinal: SIMD3<Float>(0.0105507, -0.2392496, 0.0021656)
        ),
        GoldenSignedCase(
            schedule: .hz90, gravityPower: 0.0, midIndex: 22,
            expectedMid: SIMD3<Float>(0.0017070, -0.2336894, 0.0051916),
            expectedFinal: SIMD3<Float>(0.0104226, -0.2393343, 0.0014566)
        ),
        GoldenSignedCase(
            schedule: .hz120, gravityPower: 0.0, midIndex: 30,
            expectedMid: SIMD3<Float>(0.0081242, -0.2347327, 0.0077329),
            expectedFinal: SIMD3<Float>(0.0104784, -0.2393354, 0.0016789)
        ),
        GoldenSignedCase(
            schedule: .alternating, gravityPower: 0.0, midIndex: 14,
            expectedMid: SIMD3<Float>(0.0107250, -0.2337294, 0.0082661),
            expectedFinal: SIMD3<Float>(0.0101731, -0.2393143, 0.0010179)
        ),
        // Nonzero gravity (gravityPower = 0.8)
        GoldenSignedCase(
            schedule: .hz30, gravityPower: 0.8, midIndex: 7,
            expectedMid: SIMD3<Float>(0.0440881, -0.2342308, 0.0162921),
            expectedFinal: SIMD3<Float>(0.0076079, -0.2393873, -0.0078619)
        ),
        GoldenSignedCase(
            schedule: .hz60, gravityPower: 0.8, midIndex: 15,
            expectedMid: SIMD3<Float>(0.0481890, -0.2339150, 0.0140459),
            expectedFinal: SIMD3<Float>(0.0099972, -0.2393274, -0.0001979)
        ),
        GoldenSignedCase(
            schedule: .hz90, gravityPower: 0.8, midIndex: 22,
            expectedMid: SIMD3<Float>(0.0404197, -0.2353713, 0.0136046),
            expectedFinal: SIMD3<Float>(0.0101348, -0.2393053, 0.0003541)
        ),
        GoldenSignedCase(
            schedule: .hz120, gravityPower: 0.8, midIndex: 30,
            expectedMid: SIMD3<Float>(0.0396469, -0.2355187, 0.0138312),
            expectedFinal: SIMD3<Float>(0.0102289, -0.2392808, 0.0007534)
        ),
        GoldenSignedCase(
            schedule: .alternating, gravityPower: 0.8, midIndex: 14,
            expectedMid: SIMD3<Float>(0.0476728, -0.2340382, 0.0140986),
            expectedFinal: SIMD3<Float>(0.0098807, -0.2393573, -0.0006618)
        ),
    ]

    // MARK: - Two-Branch Reorder Rig

    private struct TwoBranchRig {
        let model: VRMModel
        let root: VRMNode
        let branchA0: VRMNode
        let branchB0: VRMNode
        let longChain: VRMSpring
    }

    /// Two two-joint branches under one root with different link lengths (15 cm, 30 cm)
    /// and joint settings. The model starts with one spring on branch A; `longChain` is
    /// the same-size spring on branch B, so moving the spring keeps the bone count but
    /// changes every per-bone parameter and every target node.
    private func makeTwoBranchRig() throws -> TwoBranchRig {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()

        let root = VRMNode(index: 0, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "root", translation: SIMD3<Float>(0, 1.0, 0)))
        let branchA0 = VRMNode(index: 1, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "branchA0", translation: SIMD3<Float>(-0.2, 0, 0)))
        let branchA1 = VRMNode(index: 2, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "branchA1", translation: SIMD3<Float>(0, -0.15, 0)))
        let branchB0 = VRMNode(index: 3, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "branchB0", translation: SIMD3<Float>(0.2, 0, 0)))
        let branchB1 = VRMNode(index: 4, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "branchB1", translation: SIMD3<Float>(0, -0.30, 0)))

        branchA0.parent = root; root.children.append(branchA0)
        branchA1.parent = branchA0; branchA0.children.append(branchA1)
        branchB0.parent = root; root.children.append(branchB0)
        branchB1.parent = branchB0; branchB0.children.append(branchB1)
        model.nodes = [root, branchA0, branchA1, branchB0, branchB1]
        root.updateWorldTransform()
        model.device = device

        func makeSpring(head: Int, tail: Int, stiffness: Float, drag: Float, gravityPower: Float) -> VRMSpring {
            var j0 = VRMSpringJoint(node: head)
            j0.stiffness = stiffness
            j0.dragForce = drag
            j0.gravityPower = gravityPower
            j0.gravityDir = SIMD3<Float>(1, 0, 0)
            var spring = VRMSpring(name: "Chain_\(head)_\(tail)")
            spring.joints = [j0, VRMSpringJoint(node: tail)]
            return spring
        }

        var sb = VRMSpringBone()
        sb.springs = [makeSpring(head: 1, tail: 2, stiffness: 0.2, drag: 0.2, gravityPower: 3.0)]
        model.springBone = sb

        let buffers = SpringBoneBuffers(device: device)
        buffers.allocateBuffers(numBones: 2, numSpheres: 0, numCapsules: 0)
        model.springBoneBuffers = buffers
        model.springBoneGlobalParams = SpringBoneTestFixtures.defaultGlobalParams(numBones: 2)

        return TwoBranchRig(
            model: model,
            root: root,
            branchA0: branchA0,
            branchB0: branchB0,
            longChain: makeSpring(head: 3, tail: 4, stiffness: 0.6, drag: 0.5, gravityPower: 2.0)
        )
    }

    private func stepSystem(_ system: SpringBoneComputeSystem, model: VRMModel, frames: Int) {
        for _ in 0..<frames {
            system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
            system.waitForPendingFrame()
            system.writeBonesToNodes(model: model)
        }
    }

    // MARK: - Synthetic Calibration Rig

    private struct CalibrationRig {
        let model: VRMModel
        let centerNode: VRMNode      // node 0
        let anchorNode: VRMNode      // node 1 (child of center)
        let spring0Node: VRMNode     // node 2 (child of anchor, head of link 0)
        let spring1Node: VRMNode     // node 3 (child of spring0, tail 0 / head 1)
        let tipNode: VRMNode         // node 4 (child of spring1, tail 1)
        let helperNode: VRMNode      // node 5 (separate sibling of anchor under center, weight 0.5 rotation)
        let constraintSolver: ConstraintSolver
    }

    /// Builds a self-contained 6-node synthetic rig (no VRM file required):
    /// ```
    /// center (node 0) at (0, 1, 0)
    ///   ├── anchor (node 1) at (0.05, 0, 0)
    ///   │     └── spring_0 (node 2) at (0, -0.02, 0)
    ///   │           └── spring_1 (node 3) at (0, -0.12, 0)  [link 0 = 12 cm, hitRadius = 3.0 cm]
    ///   │                 └── spring_2 (node 4) at (0, -0.10, 0) [link 1 = 10 cm, hitRadius = 2.5 cm]
    ///   └── halfRotHelper (node 5) at (0.05, 0, 0) [rotation constraint from anchor, weight = 0.5]
    /// ```
    /// Collider 0 (capsule) is mounted on `halfRotHelper` so the two-link chain makes
    /// genuine multi-frame contact against a half-rotating sibling capsule with nonzero
    /// joint radius. Collider 1 (sphere) is mounted on `center` in a second collider group
    /// to exercise sequential multi-collider length projections.
    private func makeCalibrationRig(
        gravityPower: Float,
        useCenter: Bool,
        includeColliders: Bool
    ) throws -> CalibrationRig {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()

        let center = VRMNode(index: 0, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "center", translation: SIMD3<Float>(0, 1.0, 0)))
        let anchor = VRMNode(index: 1, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "anchor", translation: SIMD3<Float>(0.05, 0.0, 0.0)))
        let spring0 = VRMNode(index: 2, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "spring_0", translation: SIMD3<Float>(0, -0.02, 0)))
        let spring1 = VRMNode(index: 3, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "spring_1", translation: SIMD3<Float>(0, -0.12, 0)))
        let spring2 = VRMNode(index: 4, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "spring_2", translation: SIMD3<Float>(0, -0.10, 0)))
        let helper = VRMNode(index: 5, gltfNode: try SpringBoneTestFixtures.makeGLTFNode(
            name: "halfRotHelper", translation: SIMD3<Float>(0.05, 0.0, 0.0)))

        anchor.parent = center; center.children.append(anchor)
        helper.parent = center; center.children.append(helper)
        spring0.parent = anchor; anchor.children.append(spring0)
        spring1.parent = spring0; spring0.children.append(spring1)
        spring2.parent = spring1; spring1.children.append(spring2)

        model.nodes = [center, anchor, spring0, spring1, spring2, helper]
        center.updateWorldTransform()
        model.device = device

        // Half-rotation helper on separate sibling (VRMC_node_constraint-1.0).
        model.nodeConstraints = [
            VRMNodeConstraint(targetNode: 5, constraint: .rotation(sourceNode: 1, weight: 0.5))
        ]

        // Two-link spring chain: distinct lengths (12 cm, 10 cm) and nonzero joint radii.
        var j0 = VRMSpringJoint(node: 2)
        j0.hitRadius = 0.03
        j0.stiffness = 1.0
        j0.gravityPower = gravityPower
        j0.gravityDir = SIMD3<Float>(0, -1, 0)
        j0.dragForce = 0.4

        var j1 = VRMSpringJoint(node: 3)
        j1.hitRadius = 0.025
        j1.stiffness = 0.7
        j1.gravityPower = gravityPower
        j1.gravityDir = SIMD3<Float>(0, -1, 0)
        j1.dragForce = 0.35

        // Terminal tail entry (VRM 1.0: only node index is used).
        let j2 = VRMSpringJoint(node: 4)

        var spring = VRMSpring(name: "TwoLinkCalibrationChain")
        spring.joints = [j0, j1, j2]
        spring.center = useCenter ? 0 : nil

        var sb = VRMSpringBone()
        if includeColliders {
            // Collider 0: Capsule mounted on the half-rotation sibling helper.
            // Positioned laterally so anchor swing drives the two-link chain into contact.
            let capsule = VRMCollider(
                node: 5,
                shape: .capsule(
                    offset: SIMD3<Float>(0.075, -0.08, -0.015),
                    radius: 0.055,
                    tail: SIMD3<Float>(0.075, -0.25, 0.025)
                )
            )
            // Collider 1: Sphere mounted on center in a second collider group to test
            // multi-collider ordering and sequential length projection after each collider.
            let sphere = VRMCollider(
                node: 0,
                shape: .sphere(
                    offset: SIMD3<Float>(0.02, -0.22, 0.045),
                    radius: 0.045
                )
            )
            sb.colliders = [capsule, sphere]
            sb.colliderGroups = [
                VRMColliderGroup(name: "helperCapsuleGroup", colliders: [0]),
                VRMColliderGroup(name: "centerSphereGroup", colliders: [1]),
            ]
            spring.colliderGroups = [0, 1]
        }
        sb.springs = [spring]
        model.springBone = sb

        let buffers = SpringBoneBuffers(device: device)
        buffers.allocateBuffers(
            numBones: 3,
            numSpheres: includeColliders ? 1 : 0,
            numCapsules: includeColliders ? 1 : 0
        )
        model.springBoneBuffers = buffers
        model.springBoneGlobalParams = SpringBoneTestFixtures.defaultGlobalParams(
            numBones: 3,
            numSpheres: includeColliders ? 1 : 0,
            numCapsules: includeColliders ? 1 : 0
        )

        return CalibrationRig(
            model: model,
            centerNode: center,
            anchorNode: anchor,
            spring0Node: spring0,
            spring1Node: spring1,
            tipNode: spring2,
            helperNode: helper,
            constraintSolver: ConstraintSolver()
        )
    }

    /// Analytic translated + rotating anchor (and optional moving center) evaluated
    /// at wall-clock timestamp `t` (seconds). Active excitation for `t <= 0.30 s`,
    /// held at the final stop pose for `t > 0.30 s` to exercise both forced motion
    /// and free damped decay.
    private func applyRigPose(
        rig: CalibrationRig,
        time: Double,
        moveCenter: Bool,
        solveConstraints: Bool
    ) {
        let t = Float(time)
        let activeT = min(t, 0.30)

        if moveCenter {
            let centerOffset = SIMD3<Float>(
                0.18 * activeT,
                0.02 * sin(2.0 * Float.pi * 1.0 * activeT),
                0.12 * activeT
            )
            let centerYaw = simd_quatf(angle: 0.35 * activeT, axis: SIMD3<Float>(0, 1, 0))
            rig.centerNode.translation = rig.centerNode.initialTranslation + centerOffset
            rig.centerNode.rotation = centerYaw
            rig.centerNode.updateLocalMatrix()
        }

        let anchorOffset = SIMD3<Float>(
            0.075 * sin(2.0 * Float.pi * 1.5 * activeT),
            0.025 * (1.0 - cos(2.0 * Float.pi * 1.5 * activeT)),
            0.045 * sin(2.0 * Float.pi * 1.0 * activeT)
        )
        let rotAxis = simd_normalize(SIMD3<Float>(0.35, 0.85, 0.40))
        let rotAngle = 0.50 * sin(2.0 * Float.pi * 1.25 * activeT)
        let anchorRot = simd_quatf(angle: rotAngle, axis: rotAxis)

        rig.anchorNode.translation = rig.anchorNode.initialTranslation + anchorOffset
        rig.anchorNode.rotation = anchorRot
        rig.anchorNode.updateLocalMatrix()

        rig.centerNode.updateWorldTransform()
        if solveConstraints && !rig.model.nodeConstraints.isEmpty {
            rig.constraintSolver.solve(constraints: rig.model.nodeConstraints, nodes: rig.model.nodes)
            rig.centerNode.updateWorldTransform()
        }
    }

    // MARK: - Simulation Runners (GPU & Independent CPU)

    private struct RecordedFrame {
        let time: Double
        let signedTipOffset: SIMD3<Float>
        let tipNodeWorldPos: SIMD3<Float>
        let tipBufferWorldPos: SIMD3<Float>
        let helperRotation: simd_quatf
        let segmentTraces: [VRMSpringBoneReferenceSegmentTrace]
    }

    private struct SimulationTrace {
        let frames: [RecordedFrame]
    }

    private func runGPUSimulation(
        schedule: FrameSchedule,
        gravityPower: Float,
        useCenter: Bool,
        includeColliders: Bool
    ) throws -> SimulationTrace {
        let rig = try makeCalibrationRig(
            gravityPower: gravityPower,
            useCenter: useCenter,
            includeColliders: includeColliders
        )
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        system.captureReferenceTrace = true
        try system.populateSpringBoneData(model: rig.model)

        var frames: [RecordedFrame] = []
        frames.reserveCapacity(schedule.intervals.count)
        var elapsed: Double = 0

        for dt in schedule.intervals {
            elapsed += dt
            applyRigPose(rig: rig, time: elapsed, moveCenter: true, solveConstraints: true)

            system.update(model: rig.model, deltaTime: dt, commandBuffer: nil)
            system.waitForPendingFrame()
            system.writeBonesToNodes(model: rig.model)

            let tipNodePos = rig.tipNode.worldPosition
            let tipBufPos = SpringBoneTestFixtures.readBonePosition(model: rig.model, boneIndex: 2)
            let anchorPos = rig.anchorNode.worldPosition
            frames.append(RecordedFrame(
                time: elapsed,
                signedTipOffset: tipNodePos - anchorPos,
                tipNodeWorldPos: tipNodePos,
                tipBufferWorldPos: tipBufPos,
                helperRotation: rig.helperNode.rotation,
                segmentTraces: system.latestReferenceStepTrace
            ))
        }
        return SimulationTrace(frames: frames)
    }

    private func runCPUSimulation(
        schedule: FrameSchedule,
        gravityPower: Float,
        useCenter: Bool,
        includeColliders: Bool
    ) throws -> SimulationTrace {
        let rig = try makeCalibrationRig(
            gravityPower: gravityPower,
            useCenter: useCenter,
            includeColliders: includeColliders
        )
        let cpuSolver = CPUReferenceSpringBoneSolver(model: rig.model)

        var frames: [RecordedFrame] = []
        frames.reserveCapacity(schedule.intervals.count)
        var elapsed: Double = 0

        for dt in schedule.intervals {
            elapsed += dt
            applyRigPose(rig: rig, time: elapsed, moveCenter: true, solveConstraints: true)

            let traces = cpuSolver.step(deltaTime: Float(dt))
            let tipNodePos = rig.tipNode.worldPosition
            let anchorPos = rig.anchorNode.worldPosition
            frames.append(RecordedFrame(
                time: elapsed,
                signedTipOffset: tipNodePos - anchorPos,
                tipNodeWorldPos: tipNodePos,
                tipBufferWorldPos: tipNodePos,
                helperRotation: rig.helperNode.rotation,
                segmentTraces: traces
            ))
        }
        return SimulationTrace(frames: frames)
    }

    private func assertSignedVectorEqual(
        _ actual: SIMD3<Float>,
        _ expected: SIMD3<Float>,
        accuracy: Float,
        _ label: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.x, expected.x, accuracy: accuracy, "\(label).x", file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: accuracy, "\(label).y", file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: accuracy, "\(label).z", file: file, line: line)
    }
}

// MARK: - Independent CPU Implementation of VRMC_springBone 1.0 Reference Algorithm

/// Pure-Swift CPU implementation of the VRMC_springBone-1.0 reference Verlet
/// algorithm (matching `VRMC_springBone-1.0/README.md#springbone-algorithm`,
/// three-vrm `VRMSpringBoneJoint.ts`, and UniVRM `UpdateFastSpringBoneJob`).
/// Shares zero code with `SpringBoneReference.metal` or `SpringBoneReferenceSupport.swift`.
private final class CPUReferenceSpringBoneSolver {
    private struct JointState {
        let chainIndex: Int
        let segmentIndex: Int
        let headNode: VRMNode
        let tailNode: VRMNode
        let settings: VRMSpringJoint
        let centerNode: VRMNode?
        let colliders: [VRMCollider]
        let initialLocalMatrix: float4x4
        let initialLocalRotation: simd_quatf
        let boneAxis: SIMD3<Float>
        var currentTail: SIMD3<Float>
        var prevTail: SIMD3<Float>
    }

    private let model: VRMModel
    private var joints: [JointState] = []

    init(model: VRMModel) {
        self.model = model
        guard let sb = model.springBone else { return }

        // Sort springs in topological parent-before-child order (matching UniVRM & three-vrm)
        // so nested chains hanging off another chain's joint evaluate after their parent chain.
        var nodeToSpring: [ObjectIdentifier: Int] = [:]
        for (idx, spring) in sb.springs.enumerated() {
            for j in spring.joints {
                if let node = model.nodes[safe: j.node] {
                    nodeToSpring[ObjectIdentifier(node)] = idx
                }
            }
        }
        var depSpring = [Int?](repeating: nil, count: sb.springs.count)
        for (idx, spring) in sb.springs.enumerated() {
            guard let first = spring.joints.first, let rootNode = model.nodes[safe: first.node] else { continue }
            var cursor = rootNode.parent
            while let anc = cursor {
                if let owner = nodeToSpring[ObjectIdentifier(anc)], owner != idx {
                    depSpring[idx] = owner
                    break
                }
                cursor = anc.parent
            }
        }
        var springDepths = [Int](repeating: 0, count: sb.springs.count)
        for i in 0..<sb.springs.count {
            var d = 0
            var c = depSpring[i]
            var seen = Set<Int>([i])
            while let p = c, !seen.contains(p) {
                seen.insert(p); d += 1; c = depSpring[p]
            }
            springDepths[i] = d
        }
        let orderedSpringIndices = (0..<sb.springs.count).sorted { a, b in
            springDepths[a] != springDepths[b] ? springDepths[a] < springDepths[b] : a < b
        }

        for chainIdx in orderedSpringIndices {
            let spring = sb.springs[chainIdx]
            guard spring.joints.count >= 2 else { continue }
            let centerNode = spring.center.flatMap { model.nodes[safe: $0] }
            let worldToCenter = centerNode.map { simd_inverse($0.worldMatrix) } ?? matrix_identity_float4x4

            var orderedColliders: [VRMCollider] = []
            for groupIdx in spring.colliderGroups {
                guard let group = sb.colliderGroups[safe: groupIdx] else { continue }
                for colIdx in group.colliders {
                    if let col = sb.colliders[safe: colIdx] {
                        orderedColliders.append(col)
                    }
                }
            }

            for j in 0..<(spring.joints.count - 1) {
                let settings = spring.joints[j]
                guard let headNode = model.nodes[safe: settings.node],
                      let tailNode = model.nodes[safe: spring.joints[j + 1].node] else {
                    continue
                }
                let initLocalMat = headNode.localMatrix
                let initLocalRot = headNode.initialRotation
                let boneAxis = simd_normalize(tailNode.initialTranslation)
                let tailCenter4 = worldToCenter * SIMD4<Float>(tailNode.worldPosition, 1.0)
                let tailCenter = SIMD3<Float>(tailCenter4.x, tailCenter4.y, tailCenter4.z)

                joints.append(JointState(
                    chainIndex: chainIdx,
                    segmentIndex: j,
                    headNode: headNode,
                    tailNode: tailNode,
                    settings: settings,
                    centerNode: centerNode,
                    colliders: orderedColliders,
                    initialLocalMatrix: initLocalMat,
                    initialLocalRotation: initLocalRot,
                    boneAxis: boneAxis,
                    currentTail: tailCenter,
                    prevTail: tailCenter
                ))
            }
        }
    }

    func step(deltaTime: Float) -> [VRMSpringBoneReferenceSegmentTrace] {
        guard deltaTime > 0 else { return [] }
        var traces: [VRMSpringBoneReferenceSegmentTrace] = []
        traces.reserveCapacity(joints.count)

        for idx in joints.indices {
            var state = joints[idx]
            let parentWorldMatrix = state.headNode.parent?.worldMatrix ?? matrix_identity_float4x4
            let worldSpaceInitialMatrix = parentWorldMatrix * state.initialLocalMatrix
            let worldSpaceInitialMatrixInv = simd_inverse(worldSpaceInitialMatrix)
            let headWorldPos = state.headNode.worldPosition
            let boneLength = simd_distance(state.tailNode.worldPosition, headWorldPos)

            // worldSpaceBoneAxis = boneAxis.transformDirection(worldSpaceInitialMatrix)
            let axis4 = worldSpaceInitialMatrix * SIMD4<Float>(state.boneAxis, 0.0)
            let worldSpaceBoneAxis = simd_normalize(SIMD3<Float>(axis4.x, axis4.y, axis4.z))

            let centerToWorld = state.centerNode?.worldMatrix ?? matrix_identity_float4x4
            let worldToCenter = state.centerNode != nil ? simd_inverse(centerToWorld) : matrix_identity_float4x4

            // 1. Center-space inertia, then world-space stiffness + gravity.
            let inertia = (state.currentTail - state.prevTail) * (1.0 - state.settings.dragForce)
            let nextTailCenter = state.currentTail + inertia
            let nextTailWorld4 = centerToWorld * SIMD4<Float>(nextTailCenter, 1.0)
            var nextTail = SIMD3<Float>(nextTailWorld4.x, nextTailWorld4.y, nextTailWorld4.z)
            nextTail += worldSpaceBoneAxis * (state.settings.stiffness * deltaTime)
            let gravDir = simd_length(state.settings.gravityDir) > 1e-6
                ? simd_normalize(state.settings.gravityDir)
                : SIMD3<Float>(0, -1, 0)
            nextTail += gravDir * (state.settings.gravityPower * deltaTime)

            // 2. Length projection before collision.
            nextTail = headWorldPos + simd_normalize(nextTail - headWorldPos) * boneLength
            let tailBefore = nextTail

            // 3. Colliders in exact authored order, projecting length after EACH colliding collider.
            var tailsAfter: [SIMD3<Float>] = []
            tailsAfter.reserveCapacity(state.colliders.count)
            for col in state.colliders {
                if let colNode = model.nodes[safe: col.node] {
                    let (dir, dist) = evaluateCollider(col, node: colNode, tail: nextTail, hitRadius: state.settings.hitRadius)
                    if dist < 0.0 {
                        nextTail = nextTail - dir * dist
                        nextTail = headWorldPos + simd_normalize(nextTail - headWorldPos) * boneLength
                    }
                }
                tailsAfter.append(nextTail)
            }

            // 4. Update prevTail and currentTail in center space.
            state.prevTail = state.currentTail
            let saved4 = worldToCenter * SIMD4<Float>(nextTail, 1.0)
            state.currentTail = SIMD3<Float>(saved4.x, saved4.y, saved4.z)
            joints[idx] = state

            // 5. Apply rotation immediately so downstream link sees updated head worldMatrix.
            let localNext4 = worldSpaceInitialMatrixInv * SIMD4<Float>(nextTail, 1.0)
            let localDir = simd_normalize(SIMD3<Float>(localNext4.x, localNext4.y, localNext4.z))
            let fromTo = Self.fromToQuaternion(from: state.boneAxis, to: localDir)
            state.headNode.rotation = simd_normalize(state.initialLocalRotation * fromTo)
            state.headNode.updateLocalMatrix()
            state.headNode.updateWorldTransformFromParent(parentWorldMatrix)

            traces.append(VRMSpringBoneReferenceSegmentTrace(
                chainIndex: state.chainIndex,
                segmentIndex: state.segmentIndex,
                headPosition: headWorldPos,
                boneLength: boneLength,
                tailBeforeColliders: tailBefore,
                tailsAfterEachCollider: tailsAfter,
                finalTail: tailsAfter.last ?? tailBefore
            ))
        }

        return traces
    }

    private func evaluateCollider(
        _ collider: VRMCollider,
        node: VRMNode,
        tail: SIMD3<Float>,
        hitRadius: Float
    ) -> (direction: SIMD3<Float>, distance: Float) {
        let wm = node.worldMatrix
        switch collider.shape {
        case .sphere(let offset, let radius):
            let c4 = wm * SIMD4<Float>(offset, 1.0)
            let delta = tail - SIMD3<Float>(c4.x, c4.y, c4.z)
            let len = simd_length(delta)
            let dir = len > 1e-7 ? delta / len : .zero
            return (dir, len - radius - hitRadius)

        case .insideSphere(let offset, let radius):
            let c4 = wm * SIMD4<Float>(offset, 1.0)
            let delta = SIMD3<Float>(c4.x, c4.y, c4.z) - tail
            let len = simd_length(delta)
            let dir = len > 1e-7 ? delta / len : .zero
            return (dir, radius - hitRadius - len)

        case .capsule(let offset, let radius, let tailPt):
            let p0_4 = wm * SIMD4<Float>(offset, 1.0)
            let p1_4 = wm * SIMD4<Float>(tailPt, 1.0)
            let p0 = SIMD3<Float>(p0_4.x, p0_4.y, p0_4.z)
            let p1 = SIMD3<Float>(p1_4.x, p1_4.y, p1_4.z)
            let offsetToTail = p1 - p0
            var delta = tail - p0
            let d = simd_dot(offsetToTail, delta)
            let sqMag = simd_length_squared(offsetToTail)
            if d <= 0.0 {
                // head side
            } else if d >= sqMag {
                delta -= offsetToTail
            } else {
                delta -= offsetToTail * (d / sqMag)
            }
            let len = simd_length(delta)
            let dir = len > 1e-7 ? delta / len : .zero
            return (dir, len - radius - hitRadius)

        case .insideCapsule(let offset, let radius, let tailPt):
            let p0_4 = wm * SIMD4<Float>(offset, 1.0)
            let p1_4 = wm * SIMD4<Float>(tailPt, 1.0)
            let p0 = SIMD3<Float>(p0_4.x, p0_4.y, p0_4.z)
            let p1 = SIMD3<Float>(p1_4.x, p1_4.y, p1_4.z)
            let offsetToTail = p1 - p0
            var delta = tail - p0
            let d = simd_dot(offsetToTail, delta)
            let sqMag = simd_length_squared(offsetToTail)
            if d <= 0.0 {
                // head side
            } else if d >= sqMag {
                delta -= offsetToTail
            } else {
                delta -= offsetToTail * (d / sqMag)
            }
            let inward = -delta
            let len = simd_length(inward)
            let dir = len > 1e-7 ? inward / len : .zero
            return (dir, radius - hitRadius - len)

        case .plane(let offset, let normal):
            let p4 = wm * SIMD4<Float>(offset, 1.0)
            let n4 = wm * SIMD4<Float>(normal, 0.0)
            let n = simd_normalize(SIMD3<Float>(n4.x, n4.y, n4.z))
            let dist = simd_dot(tail - SIMD3<Float>(p4.x, p4.y, p4.z), n) - hitRadius
            return (n, dist)
        }
    }

    private static func fromToQuaternion(from: SIMD3<Float>, to: SIMD3<Float>) -> simd_quatf {
        let vFrom = simd_normalize(from)
        let vTo = simd_normalize(to)
        let r = simd_dot(vFrom, vTo) + 1.0
        if r < 1e-6 {
            let q: simd_quatf
            if abs(vFrom.x) > abs(vFrom.z) {
                q = simd_quatf(ix: -vFrom.y, iy: vFrom.x, iz: 0, r: 0)
            } else {
                q = simd_quatf(ix: 0, iy: -vFrom.z, iz: vFrom.y, r: 0)
            }
            return simd_normalize(q)
        }
        let c = simd_cross(vFrom, vTo)
        return simd_normalize(simd_quatf(ix: c.x, iy: c.y, iz: c.z, r: r))
    }
}
