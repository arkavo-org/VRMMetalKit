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

        XCTAssertEqual(MemoryLayout<ReferenceChainDescGPU>.stride, 240)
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

        for (chainIdx, spring) in sb.springs.enumerated() {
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
