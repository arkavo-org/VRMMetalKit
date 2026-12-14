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

import Metal
import XCTest
import simd
@testable import VRMMetalKit

/// Covers high-stiffness PBD clamping, issue #529's calibrated 60 Hz response
/// across presentation rates and quality tiers, per-chain post-collision travel
/// limits, and raw GPU solver position tracing.
@MainActor
final class SpringBoneCalibrationAndLimitsTests: XCTestCase {

    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!

    override func setUp() async throws {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue() else {
            throw XCTSkip("Metal GPU unavailable")
        }
        device = dev
        commandQueue = queue
    }

    // MARK: - Fixtures & Analysis

    /// Builds a gravity-free translated-anchor VRMModel containing one single-segment
    /// chain per requested length (e.g. 6 cm, 7 cm, 9 cm), all hanging vertically
    /// (`-Y`) below a shared animated `anchor` node at `(0, 1, 0)`.
    private func makeTranslatedAnchorModel(
        lengths: [Float],
        stiffness: Float = 1.0,
        dragForce: Float = 0.4,
        colliderOffset: SIMD3<Float>? = nil,
        colliderRadius: Float = 0.0
    ) throws -> (model: VRMModel, anchor: VRMNode, tipNodes: [VRMNode]) {
        var gltfNodes: [GLTFNode] = []
        // Node 0: shared moving anchor
        let childIndices = lengths.indices.map { 1 + $0 * 2 }
        gltfNodes.append(GLTFNode(
            name: "anchor",
            children: childIndices,
            translation: [0, 1.0, 0]
        ))

        var springs: [VRMSpring] = []
        for (i, length) in lengths.enumerated() {
            let rootIdx = 1 + i * 2
            let tipIdx = rootIdx + 1
            // Space chains apart along Z so they never interfere even if colliders exist.
            gltfNodes.append(GLTFNode(
                name: "chain\(i)_root",
                children: [tipIdx],
                translation: [0, 0, Float(i) * 0.25]
            ))
            gltfNodes.append(GLTFNode(
                name: "chain\(i)_tip",
                translation: [0, -length, 0]
            ))

            var headJoint = VRMSpringJoint(node: rootIdx)
            headJoint.stiffness = stiffness
            headJoint.dragForce = dragForce
            headJoint.hitRadius = 0.01
            headJoint.gravityPower = 0.0
            headJoint.gravityDir = SIMD3<Float>(0, -1, 0)
            headJoint.angleLimit = 0.0

            var tailJoint = VRMSpringJoint(node: tipIdx)
            tailJoint.stiffness = 0.0
            tailJoint.dragForce = 0.0
            tailJoint.hitRadius = 0.01
            tailJoint.gravityPower = 0.0
            tailJoint.gravityDir = SIMD3<Float>(0, -1, 0)
            tailJoint.angleLimit = 0.0

            var spring = VRMSpring(name: "seg_\(Int((length * 100).rounded()))cm")
            spring.joints = [headJoint, tailJoint]
            if colliderOffset != nil {
                spring.colliderGroups = [0]
            }
            springs.append(spring)
        }

        var springBone = VRMSpringBone()
        springBone.springs = springs
        if let colliderOffset {
            let collider = VRMCollider(
                node: 0,
                shape: .sphere(offset: colliderOffset, radius: colliderRadius)
            )
            springBone.colliders = [collider]
            springBone.colliderGroups = [VRMColliderGroup(name: "pushGroup", colliders: [0])]
        }

        let gltf = GLTFDocument(
            asset: GLTFAsset(version: "2.0"),
            nodes: gltfNodes
        )
        let model = VRMModel(
            specVersion: .v1_0,
            meta: VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/"),
            humanoid: nil,
            gltf: gltf
        )
        model.device = device
        model.nodes = gltfNodes.enumerated().map { idx, g in VRMNode(index: idx, gltfNode: g) }
        for (idx, g) in gltfNodes.enumerated() {
            for childIdx in g.children ?? [] {
                model.nodes[childIdx].parent = model.nodes[idx]
                model.nodes[idx].children.append(model.nodes[childIdx])
            }
        }
        model.updateNodeTransforms()
        model.springBone = springBone

        let totalBones = lengths.count * 2
        let buffers = SpringBoneBuffers(device: device)
        buffers.allocateBuffers(
            numBones: totalBones,
            numSpheres: colliderOffset != nil ? 1 : 0,
            numCapsules: 0
        )
        model.springBoneBuffers = buffers
        model.springBoneGlobalParams = SpringBoneGlobalParams(
            gravity: .zero,
            dtSub: 1.0 / 60.0,
            windAmplitude: 0.0,
            windFrequency: 0.0,
            windPhase: 0.0,
            windDirection: SIMD3<Float>(1, 0, 0),
            substeps: 1,
            numBones: UInt32(totalBones),
            numSpheres: colliderOffset != nil ? 1 : 0,
            numCapsules: 0,
            numPlanes: 0,
            settlingFrames: 0
        )

        let tipNodes = lengths.indices.map { model.nodes[2 + $0 * 2] }
        return (model, model.nodes[0], tipNodes)
    }

    func testEnhancedAsyncSleepAndSimultaneousContactSources() throws {
        let (model, _, _) = try makeTranslatedAnchorModel(lengths: Array(repeating: 0.08, count: 5))
        model.springBone?.springs[0].excludeSyntheticColliders = true
        model.springBone?.syntheticColliders = [
            VRMCollider(node: 0, shape: .sphere(offset: [-0.025, -0.08, 0], radius: 0.05)),
            VRMCollider(node: 0, shape: .sphere(offset: [-0.025, -0.08, 0.25], radius: 0.05))
        ]
        try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Fixed60
        system.collisionPolicy = .enhanced
        try system.populateSpringBoneData(model: model)
        var frame = 0
        func tick(_ times: Int = 1) throws {
            for _ in 0..<times {
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                var encoder: MTLComputeCommandEncoder?
                system.updateSharingEncoder(model: model, deltaTime: 1.0 / 60, commandBuffer: cb,
                                            sharedEncoder: &encoder, frameBufferSlot: frame % 3)
                encoder?.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                frame += 1
            }
        }
        try tick(120)
        XCTAssertTrue(system.testChainAsleep.allSatisfy { $0 })
        let offscreen = SphereCollider(center: [10, 0, 0], radius: 0.1)
        var ghost = SphereCollider(center: [-0.025, 0.92, 1], radius: 0.05)
        ghost.responseScale = 0
        system.setExternalColliders(.init(spheres: [ghost]))
        try tick()
        XCTAssertTrue(system.testChainAsleep.allSatisfy { $0 })
        let peers = VRMConstants.Physics.maxContactPartners
        XCTAssertEqual(peers, 6)
        var spheres = Array(repeating: offscreen, count: peers * VRMConstants.Physics.foreignSphereSlotsPerPartner)
        spheres[spheres.count - 1] = SphereCollider(center: [-0.025, 0.92, 0.5], radius: 0.05)
        let far = CapsuleCollider(p0: [10, 0, 0], p1: [10, 1, 0], radius: 0.1)
        let capsules = Array(repeating: far, count: peers * VRMConstants.Physics.foreignCapsuleSlotsPerPartner)
        system.setForeignColliders(.init(spheres: spheres, capsules: capsules))
        system.setExternalColliders(.init(spheres: [
            SphereCollider(center: [-0.025, 0.92, 0.75], radius: 0.05),
            SphereCollider(center: [-0.025, 0.92, 0], radius: 0.05)
        ], capsules: [CapsuleCollider(p0: [-0.025, 0.92, 0.95], p1: [-0.025, 0.92, 1.05], radius: 0.05)]))
        try tick(2)
        XCTAssertEqual(system.activeForeignSpheres, spheres.count + 2)
        XCTAssertEqual(system.activeForeignCapsules, capsules.count + 1)
        XCTAssertTrue(system.testChainAsleep[0])
        let samples = system.latestSolverSnapshot()
        XCTAssertEqual(samples.count, 5)
        XCTAssertLessThan(try XCTUnwrap(samples.first).tipDisplacementFromRest, 1e-6)
        for sample in samples.dropFirst() {
            XCTAssertGreaterThan(sample.tipDisplacementFromRest, 0.01)
            XCTAssertEqual(sample.segmentLength(at: 0), 0.08, accuracy: 1e-6)
        }
        system.setExternalColliders(.init())
        system.setForeignColliders(.init())
        try tick(120)
        XCTAssertTrue(system.testChainAsleep.allSatisfy { $0 })
        for sample in system.latestSolverSnapshot().dropFirst(2) {
            XCTAssertLessThan(sample.tipDisplacementFromRest, 0.001)
        }
        model.springBoneGlobalParams?.windAmplitude = 0.3
        model.springBoneGlobalParams?.windDirection = [1, 0, 0]
        try tick()
        XCTAssertFalse(system.testChainAsleep.contains(true))
    }

    func testVelocityDoesNotDuplicateRootTravelAndRawIgnoresEnvironment() throws {
        func run(_ mode: VRMSpringBoneIntegrationMode, speed: Float, moving: Bool,
                 wind: Float = 0, braking: Float = 1) throws -> [SIMD3<Float>] {
            let (model, anchor, _) = try makeTranslatedAnchorModel(lengths: [0.08])
            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = mode
            system.collisionPolicy = .standard
            try system.populateSpringBoneData(model: model)
            var tips: [SIMD3<Float>] = []
            for i in 1...20 {
                if moving { anchor.translation.x = Float(i) * 0.01 }
                model.updateNodeTransforms()
                model.springBoneGlobalParams?.externalVelocity = [speed, 0, 0]
                model.springBoneGlobalParams?.windAmplitude = wind
                model.springBoneGlobalParams?.windFrequency = 3
                model.springBoneGlobalParams?.windPhase = Float(i) / 60
                model.springBoneGlobalParams?.dragMultiplier = braking
                system.update(model: model, deltaTime: 1.0 / 60)
                system.waitForPendingFrame()
                tips.append(try XCTUnwrap(system.latestSolverSnapshot().first).tipOffsetFromRest)
            }
            return tips
        }
        let rootOnly = try run(.vrm1Fixed60, speed: 0, moving: true)
        XCTAssertEqual(try run(.vrm1Fixed60, speed: 0.6, moving: true), rootOnly)
        XCTAssertLessThan(try run(.vrm1Fixed60, speed: 0.6, moving: false)[0].x, -0.001)
        XCTAssertGreaterThan(try run(.vrm1Fixed60, speed: 0, moving: false, wind: 0.3)[0].x, 0.001)
        XCTAssertNotEqual(try run(.vrm1Fixed60, speed: 0, moving: true, braking: 2), rootOnly)
        XCTAssertEqual(try run(.vrm1Reference, speed: 0.6, moving: true, wind: 1, braking: 2),
                       try run(.vrm1Reference, speed: 0, moving: true))
    }

    /// Piecewise-linear anchor trajectory:
    /// - `0 <= t < moveDuration`: constant-velocity translation along `+X` (`x = speed * t`)
    /// - `t >= moveDuration`: sudden stop at `x = speed * moveDuration`, followed by free decay.
    /// Default `moveDuration = 8/30 s` places the stop corner on a shared sample timestamp
    /// of 30, 60, and 120 Hz presentation.
    private static func anchorX(at time: Double, speed: Double = 0.6, moveDuration: Double = 8.0 / 30.0) -> Float {
        Float(speed * min(max(time, 0), moveDuration))
    }

    struct DecayMetrics {
        let peakDisplacementMeters: Float
        let peakSignedOffsetX: Float
        let settlingTimeSeconds: Double
        let estimatedFrequencyHz: Double?
        let signedDecayAtFixedTimestamps: [(time: Double, offsetX: Float)]
    }

    /// Drives the translated-anchor fixture through `VRMRenderer.advanceSimulation`
    /// with synchronous GPU completion and records the raw solver trace.
    private func runTranslatedAnchorSimulation(
        lengths: [Float],
        stiffness: Float = 1.0,
        dragForce: Float = 0.4,
        mode: VRMSpringBoneIntegrationMode,
        quality: VRMConstants.SpringBoneQuality,
        presentationHz: Double,
        moveDuration: Double = 8.0 / 30.0,
        totalDuration: Double = 1.8
    ) throws -> (trace: [VRMSpringBoneSolverTraceSample], metricsByChain: [DecayMetrics]) {
        let (model, anchor, _) = try makeTranslatedAnchorModel(
            lengths: lengths,
            stiffness: stiffness,
            dragForce: dragForce
        )
        var config = RendererConfig(synchronousSpringBone: true)
        config.enableContactShadows = false
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.springBoneIntegrationMode = mode
        renderer.springBoneCollisionPolicy = .standard
        renderer.springBoneQuality = quality
        renderer.recordSpringBoneSolverTrace = true
        renderer.clearSpringBoneSolverTrace()
        renderer.loadModelWithoutWarmup(model)

        let dt = 1.0 / presentationHz
        let totalFrames = Int((totalDuration * presentationHz).rounded())

        for frame in 1...totalFrames {
            let t = Double(frame) * dt
            anchor.translation = SIMD3<Float>(Self.anchorX(at: t, moveDuration: moveDuration), 1.0, 0)
            anchor.updateLocalMatrix()
            model.updateNodeTransforms()
            renderer.simulationDeltaTime = dt

            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }

        let trace = renderer.springBoneSolverTrace
        let metrics = lengths.indices.map { chainIdx in
            analyzeDecay(trace: trace, chainIndex: chainIdx, stopTime: moveDuration)
        }
        return (trace, metrics)
    }

    private func analyzeDecay(
        trace: [VRMSpringBoneSolverTraceSample],
        chainIndex: Int,
        stopTime: Double
    ) -> DecayMetrics {
        var peakDisp: Float = 0
        var peakSignedX: Float = 0
        for sample in trace {
            let chain = sample.chains[chainIndex]
            let disp = chain.tipDisplacementFromRest
            if disp > peakDisp { peakDisp = disp }
            let ox = chain.tipOffsetFromRest.x
            if abs(ox) > abs(peakSignedX) { peakSignedX = ox }
        }

        // Settling time after stop: last timestamp where |offsetX| > 0.5 mm (0.0005 m).
        let settleThreshold: Float = 0.0005
        var lastAboveStop: Double = stopTime
        for sample in trace where sample.time >= stopTime - 1e-6 {
            if abs(sample.chains[chainIndex].tipOffsetFromRest.x) > settleThreshold {
                lastAboveStop = sample.time
            }
        }
        let settlingTime = max(0, lastAboveStop - stopTime)

        // Zero-crossing half-period frequency estimate during free decay after stop.
        let postStop = trace.filter { $0.time >= stopTime + 0.01 }
        var crossings: [Double] = []
        for i in 1..<postStop.count {
            let prev = postStop[i - 1].chains[chainIndex].tipOffsetFromRest.x
            let curr = postStop[i].chains[chainIndex].tipOffsetFromRest.x
            if abs(prev) < 1e-6 && abs(curr) < 1e-6 { continue }
            if (prev < 0 && curr >= 0) || (prev > 0 && curr <= 0) {
                let frac = Double(abs(prev) / max(abs(prev) + abs(curr), 1e-9))
                let tCross = postStop[i - 1].time + frac * (postStop[i].time - postStop[i - 1].time)
                crossings.append(tCross)
            }
        }
        let freqHz: Double?
        if crossings.count >= 2 {
            let halfPeriod = crossings[1] - crossings[0]
            freqHz = halfPeriod > 1e-4 ? (0.5 / halfPeriod) : nil
        } else {
            freqHz = nil
        }

        // Sample signed decay at common 30 Hz grid timestamps (multiples of 1/30 s) so
        // 30, 60, and 120 Hz presentation runs can be compared point-by-point.
        var gridSamples: [(Double, Float)] = []
        for k in 1...45 {
            let targetT = Double(k) / 30.0
            if let match = trace.min(by: { abs($0.time - targetT) < abs($1.time - targetT) }),
               abs(match.time - targetT) < 1e-4 {
                gridSamples.append((targetT, match.chains[chainIndex].tipOffsetFromRest.x))
            }
        }

        return DecayMetrics(
            peakDisplacementMeters: peakDisp,
            peakSignedOffsetX: peakSignedX,
            settlingTimeSeconds: settlingTime,
            estimatedFrequencyHz: freqHz,
            signedDecayAtFixedTimestamps: gridSamples
        )
    }

    // MARK: - 1. Unclamped PBD Stiffness Blend Fix

    /// High VRM 1.0 stiffness values (`> 6.67`, such as 10.8 or 20.0) previously
    /// fed `stiffness * 0.15 > 1.0` into `mix(newPos, stiffnessTargetPos, factor)`
    /// and inverted/overshot past rest every substep. With the clamp to `1.0`,
    /// high stiffness converges monotonically to the rest pose without sign flip
    /// or instability.
    func testHighPBDStiffnessClampsWithoutOvershootOrInversion() throws {
        for highStiffness: Float in [6.67, 10.8, 20.0, 100.0] {
            let (model, _, _) = try makeTranslatedAnchorModel(
                lengths: [0.07],
                stiffness: highStiffness,
                dragForce: 0.2
            )
            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = .pbd
            system.quality = .ultra
            try system.populateSpringBoneData(model: model)

            // Displace the tip 3 cm in +X with zero initial velocity.
            let buffers = try XCTUnwrap(model.springBoneBuffers)
            let currPtr = try XCTUnwrap(buffers.bonePosCurr).contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
            let prevPtr = try XCTUnwrap(buffers.bonePosPrev).contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)
            let restRoot = currPtr[0]
            let displaced = restRoot + simd_normalize(SIMD3<Float>(0.03, -0.07, 0)) * 0.07
            currPtr[1] = displaced
            prevPtr[1] = displaced

            var prevAbsX = abs(displaced.x - restRoot.x)
            for step in 0..<20 {
                system.update(model: model, deltaTime: 1.0 / 60.0, commandBuffer: nil)
                system.waitForPendingFrame()
                let snap = system.latestSolverSnapshot()
                let tip = snap[0].worldPositions[1]
                let offsetX = tip.x - restRoot.x

                XCTAssertTrue(tip.x.isFinite && tip.y.isFinite && tip.z.isFinite,
                    "stiffness=\(highStiffness) step=\(step): non-finite position \(tip)")
                // Must NEVER invert to the negative side of rest!
                XCTAssertGreaterThanOrEqual(offsetX, -1e-4,
                    "stiffness=\(highStiffness) step=\(step): inverted past rest (offsetX=\(offsetX))")
                // Must converge monotonically (within tiny numerical tolerance).
                XCTAssertLessThanOrEqual(abs(offsetX), prevAbsX + 1e-4,
                    "stiffness=\(highStiffness) step=\(step): diverged from \(prevAbsX) to \(abs(offsetX))")
                prevAbsX = abs(offsetX)
            }

            XCTAssertLessThan(prevAbsX, 1e-4,
                "stiffness=\(highStiffness): expected rapid convergence to rest, remaining offset=\(prevAbsX)")
        }
    }

    // MARK: - 2. Issue #529: Multi-Length Translated-Anchor Fixture (30/60/120 Hz Presentation)

    /// Gravity-free translated-anchor fixture at 6 cm, 7 cm, and 9 cm:
    /// In `.vrm1Fixed60`, signed free decay, peak displacement, and settling must
    /// match across 30, 60, and 120 Hz presentation, and shorter segments must
    /// oscillate faster than longer segments (`1 / L` dependence).
    func testFixed60ReferenceMatchesAcross30_60_120HzPresentationAndScalesWithLength() throws {
        let lengths: [Float] = [0.06, 0.07, 0.09]
        let run30 = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .vrm1Fixed60, quality: .ultra, presentationHz: 30)
        let run60 = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .vrm1Fixed60, quality: .ultra, presentationHz: 60)
        let run120 = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .vrm1Fixed60, quality: .ultra, presentationHz: 120)

        for (i, length) in lengths.enumerated() {
            let m30 = run30.metricsByChain[i]
            let m60 = run60.metricsByChain[i]
            let m120 = run120.metricsByChain[i]

            // Fixture must actually deflect meaningfully (non-vacuous).
            XCTAssertGreaterThan(m60.peakDisplacementMeters, 0.004,
                "L=\(length): fixture must deflect > 4 mm")

            // Peak displacement invariant across 30 / 60 / 120 Hz presentation.
            XCTAssertEqual(m30.peakDisplacementMeters, m60.peakDisplacementMeters, accuracy: 5e-4,
                "L=\(length): 30 Hz vs 60 Hz peak displacement drifted")
            XCTAssertEqual(m120.peakDisplacementMeters, m60.peakDisplacementMeters, accuracy: 2e-4,
                "L=\(length): 120 Hz vs 60 Hz peak displacement drifted")

            // Settling time invariant across 30 / 60 / 120 Hz presentation.
            XCTAssertEqual(m30.settlingTimeSeconds, m60.settlingTimeSeconds, accuracy: 1.0 / 30.0 + 1e-4,
                "L=\(length): 30 Hz vs 60 Hz settling time drifted")
            XCTAssertEqual(m120.settlingTimeSeconds, m60.settlingTimeSeconds, accuracy: 1.0 / 60.0 + 1e-4,
                "L=\(length): 120 Hz vs 60 Hz settling time drifted")

            // Signed free-decay trace matches point-by-point on the common 30 Hz grid.
            XCTAssertEqual(m30.signedDecayAtFixedTimestamps.count, m60.signedDecayAtFixedTimestamps.count)
            XCTAssertEqual(m120.signedDecayAtFixedTimestamps.count, m60.signedDecayAtFixedTimestamps.count)
            for idx in m60.signedDecayAtFixedTimestamps.indices {
                let refX = m60.signedDecayAtFixedTimestamps[idx].offsetX
                let x30 = m30.signedDecayAtFixedTimestamps[idx].offsetX
                let x120 = m120.signedDecayAtFixedTimestamps[idx].offsetX
                XCTAssertEqual(x30, refX, accuracy: 5e-4,
                    "L=\(length) t=\(m60.signedDecayAtFixedTimestamps[idx].time): 30 Hz signed decay diverged")
                XCTAssertEqual(x120, refX, accuracy: 2e-4,
                    "L=\(length) t=\(m60.signedDecayAtFixedTimestamps[idx].time): 120 Hz signed decay diverged")
            }
        }

        // Physical 1/L dependence: shorter segments oscillate faster and deflect less than longer ones.
        let f6 = try XCTUnwrap(run60.metricsByChain[0].estimatedFrequencyHz, "Expected oscillation on 6 cm chain")
        let f7 = try XCTUnwrap(run60.metricsByChain[1].estimatedFrequencyHz, "Expected oscillation on 7 cm chain")
        let f9 = try XCTUnwrap(run60.metricsByChain[2].estimatedFrequencyHz, "Expected oscillation on 9 cm chain")
        XCTAssertGreaterThan(f6, f7 + 0.15, "6 cm (\(f6) Hz) must oscillate faster than 7 cm (\(f7) Hz)")
        XCTAssertGreaterThan(f7, f9 + 0.15, "7 cm (\(f7) Hz) must oscillate faster than 9 cm (\(f9) Hz)")
    }

    /// With a fixed 60 Hz PBD solver (`.medium`), 30, 60, and 120 Hz presentation
    /// stay consistent; separately, changing the solver quality tier in `.pbd`
    /// shifts frequency and peak displacement while `.vrm1Fixed60` stays invariant
    /// across every active render quality tier.
    func testSolverRateEffectInPBDVsQualityInvarianceInFixed60() throws {
        let lengths: [Float] = [0.06, 0.07, 0.09]

        // 1. Fixed 60 Hz PBD (.medium) across 30 / 60 / 120 Hz presentation.
        let pbdMed30 = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .pbd, quality: .medium, presentationHz: 30)
        let pbdMed60 = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .pbd, quality: .medium, presentationHz: 60)
        let pbdMed120 = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .pbd, quality: .medium, presentationHz: 120)

        for i in lengths.indices {
            // 30 Hz samples every second 60 Hz substep (and PBD seeds root interpolation on frame 1),
            // so allow 1 mm for peak sampling while 120 Hz matches 60 Hz within 0.2 mm.
            XCTAssertEqual(
                pbdMed30.metricsByChain[i].peakDisplacementMeters,
                pbdMed60.metricsByChain[i].peakDisplacementMeters,
                accuracy: 1e-3,
                "PBD .medium 30 Hz vs 60 Hz presentation peak displacement"
            )
            XCTAssertEqual(
                pbdMed120.metricsByChain[i].peakDisplacementMeters,
                pbdMed60.metricsByChain[i].peakDisplacementMeters,
                accuracy: 2e-4,
                "PBD .medium 120 Hz vs 60 Hz presentation peak displacement"
            )
        }

        // 2. Changing solver rate in .pbd (.medium 60 Hz vs .ultra 120 Hz) changes frequency
        //    and peak displacement (documented compatibility behavior from #529).
        let pbdUltra60 = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .pbd, quality: .ultra, presentationHz: 60)
        let pbdMedFreq = try XCTUnwrap(pbdMed60.metricsByChain[1].estimatedFrequencyHz)
        let pbdUltraFreq = try XCTUnwrap(pbdUltra60.metricsByChain[1].estimatedFrequencyHz)
        XCTAssertGreaterThan(pbdUltraFreq, pbdMedFreq * 1.8,
            "Documented .pbd compatibility behavior: .ultra 120 Hz (\(pbdUltraFreq) Hz) oscillates much faster than .medium 60 Hz (\(pbdMedFreq) Hz)")
        XCTAssertLessThan(
            pbdUltra60.metricsByChain[1].peakDisplacementMeters,
            pbdMed60.metricsByChain[1].peakDisplacementMeters * 0.5,
            "Documented .pbd compatibility behavior: .ultra peak displacement is much smaller than .medium"
        )

        // 3. Changing render quality tier across .low / .medium / .high / .ultra / .extreme
        //    in .vrm1Fixed60 keeps the calibrated 60 Hz response bit/sub-micron invariant.
        let baseline = try runTranslatedAnchorSimulation(
            lengths: lengths, mode: .vrm1Fixed60, quality: .medium, presentationHz: 60)
        for tier: VRMConstants.SpringBoneQuality in [.low, .high, .ultra, .extreme] {
            let run = try runTranslatedAnchorSimulation(
                lengths: lengths, mode: .vrm1Fixed60, quality: tier, presentationHz: 60)
            for i in lengths.indices {
                XCTAssertEqual(
                    run.metricsByChain[i].peakDisplacementMeters,
                    baseline.metricsByChain[i].peakDisplacementMeters,
                    accuracy: 1e-5,
                    ".vrm1Fixed60 peak displacement must not change on quality=\(tier)"
                )
                XCTAssertEqual(
                    run.metricsByChain[i].settlingTimeSeconds,
                    baseline.metricsByChain[i].settlingTimeSeconds,
                    accuracy: 1e-5,
                    ".vrm1Fixed60 settling time must not change on quality=\(tier)"
                )
                for (a, b) in zip(run.metricsByChain[i].signedDecayAtFixedTimestamps,
                                  baseline.metricsByChain[i].signedDecayAtFixedTimestamps) {
                    XCTAssertEqual(a.offsetX, b.offsetX, accuracy: 1e-5,
                        ".vrm1Fixed60 signed decay must not change on quality=\(tier) at t=\(a.time)")
                }
            }
        }
    }

    // MARK: - 3. Issue #529: Per-Chain Travel Limit After Collision & Length Projection

    /// Verifies that per-chain angular and linear displacement travel limits are
    /// enforced on the FINAL pose after collision push and exact length projection,
    /// across `.pbd`, `.vrm1Reference`, and `.vrm1Fixed60`, without perturbing
    /// unconstrained sibling chains.
    func testPerChainTravelLimitEnforcedAfterCollisionAndLengthProjection() throws {
        let boneLength: Float = 0.08
        // Place a sphere collider right next to chain 0's rest tip `(0, 1 - 0.08, 0)`
        // pushing strongly toward +X (> 45° deflection when unconstrained).
        let colliderOffset = SIMD3<Float>(-0.04, -boneLength, 0)
        let colliderRadius: Float = 0.09

        for mode: VRMSpringBoneIntegrationMode in [.pbd, .vrm1Reference, .vrm1Fixed60] {
            // 1. Unconstrained baseline proves the collider pushes well past 15° (> 20 mm).
            let (unboundedModel, _, _) = try makeTranslatedAnchorModel(
                lengths: [boneLength, boneLength],
                stiffness: 0.2,
                dragForce: 0.4,
                colliderOffset: colliderOffset,
                colliderRadius: colliderRadius
            )
            var config = RendererConfig(synchronousSpringBone: true)
            config.enableContactShadows = false
            let unboundedRenderer = VRMRenderer(device: device, config: config)
            unboundedRenderer.enableSpringBone = true
            unboundedRenderer.springBoneIntegrationMode = mode
            unboundedRenderer.springBoneCollisionPolicy = .standard
            unboundedRenderer.loadModelWithoutWarmup(unboundedModel)
            for _ in 0..<20 {
                unboundedRenderer.simulationDeltaTime = 1.0 / 60.0
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                unboundedRenderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()
            }
            let unboundedAngle = unboundedRenderer.latestSpringBoneSolverSnapshot[0].segmentSwingAngleRadians(at: 0)
            XCTAssertGreaterThan(unboundedAngle, 25.0 * .pi / 180.0,
                "\(mode): collider must deflect unconstrained chain > 25° (got \(unboundedAngle * 180 / .pi)°)")

            // 2. Angular travel limit (12°) on chain 0 only; chain 1 stays unconstrained.
            let maxDegrees: Float = 12.0
            let maxRadians = maxDegrees * .pi / 180.0
            let (angleModel, _, angleTips) = try makeTranslatedAnchorModel(
                lengths: [boneLength, boneLength],
                stiffness: 0.2,
                dragForce: 0.4,
                colliderOffset: colliderOffset,
                colliderRadius: colliderRadius
            )
            let angleRenderer = VRMRenderer(device: device, config: config)
            angleRenderer.enableSpringBone = true
            angleRenderer.springBoneIntegrationMode = mode
            angleRenderer.springBoneCollisionPolicy = .standard
            angleRenderer.loadModelWithoutWarmup(angleModel)
            let updated = angleRenderer.setSpringBoneTravelLimit(.angle(degrees: maxDegrees), forChainNamed: "seg_8cm")
            XCTAssertEqual(updated, [0, 1])
            // Remove limit from chain 1 to prove per-chain scoping.
            angleRenderer.springBoneChainTravelLimits[1] = nil

            for step in 0..<20 {
                angleRenderer.simulationDeltaTime = 1.0 / 60.0
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                angleRenderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()

                let snap0 = angleRenderer.latestSpringBoneSolverSnapshot[0]
                XCTAssertEqual(snap0.segmentLength(at: 0), boneLength, accuracy: 2e-4,
                    "\(mode) step=\(step): final pose must preserve exact bone length after collision + limit")
                XCTAssertLessThanOrEqual(snap0.segmentSwingAngleRadians(at: 0), maxRadians + 2e-3,
                    "\(mode) step=\(step): final pose exceeded 12° angular limit after collision")

                // Also verify written-back scene node pose honors exact length and limit.
                let headNode = angleModel.nodes[1]
                let nodeDelta = angleTips[0].worldPosition - headNode.worldPosition
                XCTAssertEqual(simd_length(nodeDelta), boneLength, accuracy: 3e-4,
                    "\(mode) step=\(step): written-back node bone length")
                let nodeCos = min(max(simd_dot(simd_normalize(nodeDelta), SIMD3<Float>(0, -1, 0)), -1), 1)
                XCTAssertLessThanOrEqual(acos(nodeCos), maxRadians + 3e-3,
                    "\(mode) step=\(step): written-back node exceeded 12° angular limit")
            }

            // 3. Linear displacement travel limit (10 mm = 0.010 m) on chain 0.
            let maxDisp: Float = 0.010
            let (dispModel, _, _) = try makeTranslatedAnchorModel(
                lengths: [boneLength],
                stiffness: 0.2,
                dragForce: 0.4,
                colliderOffset: colliderOffset,
                colliderRadius: colliderRadius
            )
            let dispRenderer = VRMRenderer(device: device, config: config)
            dispRenderer.enableSpringBone = true
            dispRenderer.springBoneIntegrationMode = mode
            dispRenderer.springBoneCollisionPolicy = .standard
            dispRenderer.springBoneChainTravelLimits[0] = .displacement(meters: maxDisp)
            dispRenderer.loadModelWithoutWarmup(dispModel)

            for step in 0..<20 {
                dispRenderer.simulationDeltaTime = 1.0 / 60.0
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                dispRenderer.advanceSimulation(commandBuffer: cb)
                cb.commit()
                cb.waitUntilCompleted()

                let snap = dispRenderer.latestSpringBoneSolverSnapshot[0]
                XCTAssertEqual(snap.segmentLength(at: 0), boneLength, accuracy: 2e-4,
                    "\(mode) disp step=\(step): exact bone length")
                XCTAssertLessThanOrEqual(snap.segmentDisplacementFromBindTarget(at: 0), maxDisp + 2e-4,
                    "\(mode) disp step=\(step): final pose exceeded 10 mm displacement limit after collision")
            }
        }
    }

    // MARK: - 4. Issue #529: Solver Trace Reveals Sub-Millimetre Decay Hidden by PBD Writeback Deadzone

    /// Verifies that `springBoneSolverTrace` / `latestSpringBoneSolverSnapshot` exposes
    /// the raw GPU solver positions during the tail of free decay in `.pbd` mode even
    /// when PBD's rotation writeback threshold (`dotProduct > 0.9998`, ~1.4–1.8 mm on
    /// 7–9 cm chains) snaps the written-back `VRMNode.worldPosition` straight to rest.
    func testSolverTraceExposesSubMillimetreDecayPastPBDWritebackDeadzone() throws {
        let boneLength: Float = 0.09
        let (model, anchor, tipNodes) = try makeTranslatedAnchorModel(
            lengths: [boneLength],
            stiffness: 1.0,
            dragForce: 0.4
        )
        var config = RendererConfig(synchronousSpringBone: true)
        config.enableContactShadows = false
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.springBoneIntegrationMode = .pbd
        renderer.springBoneQuality = .medium
        renderer.recordSpringBoneSolverTrace = true
        renderer.clearSpringBoneSolverTrace()
        renderer.loadModelWithoutWarmup(model)

        var framesWhereNodeSnappedToZeroButSolverStillDecaying = 0
        let dt: Double = 1.0 / 60.0
        for frame in 1...120 {
            let t = Double(frame) * dt
            anchor.translation = SIMD3<Float>(Self.anchorX(at: t, speed: 0.4, moveDuration: 0.15), 1.0, 0)
            anchor.updateLocalMatrix()
            model.updateNodeTransforms()
            renderer.simulationDeltaTime = dt

            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()

            let snap = try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first)
            let solverDisp = snap.tipDisplacementFromRest
            let nodeRestTip = snap.restWorldPositions[1]
            let nodeDisp = simd_distance(tipNodes[0].worldPosition, nodeRestTip)

            if t > 0.15 && nodeDisp < 1e-5 && solverDisp > 0.0002 {
                framesWhereNodeSnappedToZeroButSolverStillDecaying += 1
            }
        }

        XCTAssertEqual(renderer.springBoneSolverTrace.count, 120)
        XCTAssertGreaterThan(
            framesWhereNodeSnappedToZeroButSolverStillDecaying, 0,
            "Solver trace must expose sub-millimetre free decay in frames where PBD's rotation writeback threshold snaps the node to exact rest"
        )
    }

    func testWarmupRefreshesLimitsAcrossEditsAndModelReplacement() throws {
        let renderer = VRMRenderer(device: device)
        renderer.enableSpringBone = true
        renderer.springBoneCollisionPolicy = .standard
        renderer.springBoneChainTravelLimits = [0: .angle(degrees: 12), 1: .angle(degrees: 8)]
        let (model, _, _) = try makeTranslatedAnchorModel(
            lengths: [0.08, 0.09], stiffness: 0.2,
            colliderOffset: SIMD3<Float>(-0.04, -0.08, 0), colliderRadius: 0.09
        )
        model.springBone?.springs.insert(VRMSpring(name: "empty"), at: 0)
        renderer.loadModel(model)
        func swing() throws -> Float {
            let chain = try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first)
            return chain.segmentSwingAngleRadians(at: 0) * 180 / .pi
        }
        XCTAssertEqual(try swing(), 12, accuracy: 0.1)
        XCTAssertEqual(renderer.setSpringBoneTravelLimit(.angle(degrees: 5), forChainNamed: "seg_8cm"), [0])
        renderer.warmupPhysics(steps: 3)
        XCTAssertEqual(try swing(), 5, accuracy: 0.1)
        renderer.springBoneChainTravelLimits.removeAll()
        renderer.warmupPhysics(steps: 3)
        XCTAssertGreaterThan(try swing(), 20)

        renderer.springBoneChainTravelLimits[1] = .angle(degrees: 10)
        renderer.warmupPhysics(steps: 1)
        let (smaller, _, _) = try makeTranslatedAnchorModel(
            lengths: [0.08], stiffness: 0.2,
            colliderOffset: SIMD3<Float>(-0.04, -0.08, 0), colliderRadius: 0.09
        )
        renderer.springBoneChainTravelLimits = [0: .angle(degrees: 7)]
        renderer.loadModel(smaller)
        XCTAssertEqual(renderer.latestSpringBoneSolverSnapshot.count, 1)
        XCTAssertEqual(try swing(), 7, accuracy: 0.1)

        let (empty, _, _) = try makeTranslatedAnchorModel(lengths: [0.09])
        empty.springBone = nil
        empty.springBoneBuffers = nil
        renderer.loadModelWithoutWarmup(empty)
        XCTAssertTrue(renderer.latestSpringBoneSolverSnapshot.isEmpty)
    }

    func testSelectiveWarmupAppliesNewChainLimitAndPreservesExistingChain() throws {
        let (model, _, _) = try makeTranslatedAnchorModel(
            lengths: [0.08, 0.08], stiffness: 0.2,
            colliderOffset: SIMD3<Float>(-0.04, -0.08, 0.25), colliderRadius: 0.09
        )
        let second = try XCTUnwrap(model.springBone?.springs.removeLast())
        let renderer = VRMRenderer(device: device)
        renderer.enableSpringBone = true
        renderer.springBoneCollisionPolicy = .standard
        renderer.loadModel(model)
        let first = try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first)
        model.springBone?.springs.append(second)
        renderer.springBoneChainTravelLimits[1] = .angle(degrees: 7)
        try renderer.commitSpringBoneChanges(warmupNewChainSteps: 5)
        let snapshots = renderer.latestSpringBoneSolverSnapshot
        XCTAssertEqual(snapshots.count, 2)
        XCTAssertEqual(snapshots.first, first)
        let added = try XCTUnwrap(snapshots.last)
        XCTAssertEqual(added.segmentSwingAngleRadians(at: 0) * 180 / .pi, 7, accuracy: 0.1)
    }

    func testPBDTravelConeFollowsCorrectedParentAcrossSteps() throws {
        let (model, _, tips) = try makeTranslatedAnchorModel(lengths: [0.08], stiffness: 0)
        let end = VRMNode(index: 3, gltfNode: GLTFNode(name: "end", translation: [0, -0.08, 0]))
        end.parent = tips[0]
        tips[0].children.append(end)
        model.nodes.append(end)
        var joint = VRMSpringJoint(node: 3)
        joint.stiffness = 0
        model.springBone?.springs[0].joints.append(joint)
        model.updateNodeTransforms()
        let system = try SpringBoneComputeSystem(device: device)
        system.quality = .medium
        system.setChainTravelLimits([0: .angle(degrees: 12)])
        try system.rebuildSpringBoneData(model: model, warmupNewChainSteps: 0)
        let buffers = try XCTUnwrap(model.springBoneBuffers)
        let limit = Float.pi / 15
        for _ in 0..<3 {
            for buffer in [buffers.bonePosCurr, buffers.bonePosPrev] {
                let p = try XCTUnwrap(buffer).contents().bindMemory(to: SIMD3<Float>.self, capacity: 3)
                p[1] = p[0] + SIMD3<Float>(sin(limit), -cos(limit), 0) * 0.08
                p[2] = p[1] + SIMD3<Float>(-sin(limit), -cos(limit), 0) * 0.08
            }
            system.update(model: model, deltaTime: 1.0 / 60)
            system.waitForPendingFrame()
            system.writeBonesToNodes(model: model)
            let chain = try XCTUnwrap(system.latestSolverSnapshot().first)
            let first = simd_normalize(chain.worldPositions[1] - chain.worldPositions[0])
            let second = simd_normalize(chain.worldPositions[2] - chain.worldPositions[1])
            XCTAssertEqual(first.x, sin(limit), accuracy: 0.001)
            XCTAssertEqual(acos(simd_dot(first, second)), limit, accuracy: 0.001)
            XCTAssertEqual(chain.segmentSwingAngleRadians(at: 1), limit, accuracy: 0.001)
            XCTAssertEqual(chain.segmentLength(at: 1), 0.08, accuracy: 1e-5)
        }
    }

    func testFixed60SamplesTickTimesWithRemainderAndReflectedParent() throws {
        let (model, anchor, _) = try makeTranslatedAnchorModel(lengths: [0.08])
        anchor.scale.x = -1
        model.nodes[1].translation.x = 0.06
        model.updateNodeTransforms()
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Fixed60
        try system.populateSpringBoneData(model: model)
        var elapsed = 0.0
        var tick = 0
        let intervals = [1.0 / 30, 1.0 / 90, 1.0 / 90, 1.0 / 90, 0.005, 0.029, 0.011, 0.024]
        for (i, dt) in intervals.enumerated() {
            elapsed += dt
            anchor.translation.x = Float(elapsed - intervals[0]) * 0.6
            model.updateNodeTransforms()
            system.update(model: model, deltaTime: dt)
            system.waitForPendingFrame()
            tick += system.lastExecutedSubstepCount
            let chain = try XCTUnwrap(system.latestSolverSnapshot().first)
            let expected = Float(tick - 2) * 0.01 - 0.06
            XCTAssertEqual(chain.worldPositions[0].x, expected, accuracy: 1e-5)
            XCTAssertEqual(chain.restWorldPositions[0].x, expected, accuracy: 1e-5)
            if i == 0 {
                XCTAssertEqual(chain.previousWorldPositions[0].x, -0.06, accuracy: 1e-5)
            }
        }
    }

    func testFixed60SyntheticSweepUsesSeedAndPriorTickAcrossZeroStepFrame() throws {
        let (model, anchor, _) = try makeTranslatedAnchorModel(lengths: [0.08])
        model.springBone?.syntheticColliders = [
            VRMCollider(node: 0, shape: .sphere(offset: SIMD3<Float>(0, 0.3, 0), radius: 0.01))
        ]
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Fixed60
        system.collisionPolicy = .enhanced
        try system.rebuildSpringBoneData(model: model, warmupNewChainSteps: 0)
        let state = system.referenceState
        func step(x: Float, dt: Double) {
            anchor.translation.x = x
            model.updateNodeTransforms()
            system.update(model: model, deltaTime: dt)
            system.waitForPendingFrame()
        }
        func check(slot: Int, from: Float, to: Float) throws {
            let params = try XCTUnwrap(state.enhancedParamsBuffer).contents()
                .advanced(by: slot * state.enhancedParamsStride).load(as: ReferenceEnhancedParamsGPU.self)
            let collider = try XCTUnwrap(state.syntheticCollidersBuffer).contents()
                .advanced(by: slot * state.syntheticCollidersStride).load(as: ReferenceSyntheticColliderGPU.self)
            XCTAssertEqual(params.hasPrevColliders, 1)
            XCTAssertEqual(collider.prevP0.x, from, accuracy: 1e-6)
            XCTAssertEqual(collider.p0.x, to, accuracy: 1e-6)
        }
        step(x: 0.04, dt: 1.0 / 30)
        try check(slot: 0, from: 0, to: 0.02)
        try check(slot: 1, from: 0.02, to: 0.04)
        step(x: 0.05, dt: 1.0 / 90)
        XCTAssertEqual(system.lastExecutedSubstepCount, 0)
        step(x: 0.08, dt: 1.0 / 90)
        try check(slot: 0, from: 0.04, to: 0.065)
        system.requestPhysicsReset = true
        step(x: 0.1, dt: 1.0 / 90)
        step(x: 0.12, dt: 1.0 / 90)
        try check(slot: 0, from: 0.1, to: 0.11)
    }

    func testReferenceLimitsUseLiveScaleAndClampAntiparallelTail() throws {
        for mode: VRMSpringBoneIntegrationMode in [.vrm1Reference, .vrm1Fixed60] {
            let (model, anchor, _) = try makeTranslatedAnchorModel(lengths: [0.08], stiffness: 0)
            let system = try SpringBoneComputeSystem(device: device)
            system.integrationMode = mode
            system.setChainTravelLimits([0: .angle(degrees: 12)])
            try system.populateSpringBoneData(model: model)
            anchor.translation.y = 0.8
            model.updateNodeTransforms()
            system.update(model: model, deltaTime: 1.0 / 60)
            system.waitForPendingFrame()
            let flipped = try XCTUnwrap(system.latestSolverSnapshot().first)
            XCTAssertLessThanOrEqual(flipped.segmentSwingAngleRadians(at: 0), .pi / 15 + 1e-4)

            system.setChainTravelLimits([0: .displacement(meters: 0.01)])
            anchor.translation.x = 0.08
            model.nodes[1].scale = SIMD3<Float>(repeating: 2)
            model.updateNodeTransforms()
            system.update(model: model, deltaTime: 1.0 / 60)
            system.waitForPendingFrame()
            let chain = try XCTUnwrap(system.latestSolverSnapshot().first)
            XCTAssertEqual(chain.segmentLength(at: 0), 0.16, accuracy: 1e-5)
            XCTAssertEqual(chain.restLengths[1], 0.16, accuracy: 1e-5)
            let target = chain.worldPositions[0] + SIMD3<Float>(0, -0.16, 0)
            XCTAssertEqual(simd_distance(chain.worldPositions[1], target), 0.01, accuracy: 1e-5)
            XCTAssertEqual(chain.segmentDisplacementFromBindTarget(at: 0), 0.01, accuracy: 1e-5)
        }
    }

    func testAsyncTracePublishesMatchingCompletedFramesAndIgnoresClearedRecordings() throws {
        for mode: VRMSpringBoneIntegrationMode in [.pbd, .vrm1Reference, .vrm1Fixed60] {
            let (model, anchor, _) = try makeTranslatedAnchorModel(lengths: [0.08])
            let renderer = VRMRenderer(device: device)
            renderer.enableSpringBone = true
            renderer.springBoneIntegrationMode = mode
            renderer.recordSpringBoneSolverTrace = true
            renderer.simulationDeltaTime = 1.0 / 60
            renderer.loadModelWithoutWarmup(model)
            let system = try XCTUnwrap(renderer.springBoneComputeSystem)
            let readback = DispatchSemaphore(value: 0)
            system.testReadbackHandled = { readback.signal() }

            func encode(_ x: Float) throws -> MTLCommandBuffer {
                anchor.translation.x = x
                model.updateNodeTransforms()
                let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
                renderer.advanceSimulation(commandBuffer: cb)
                return cb
            }

            let frames = try [encode(0.01), encode(0.02), encode(0.03)]
            XCTAssertTrue(renderer.springBoneSolverTrace.isEmpty)
            anchor.translation.x = 1
            model.updateNodeTransforms()
            for cb in frames { cb.commit() }
            for cb in frames {
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
                XCTAssertEqual(readback.wait(timeout: .now() + 5), .success)
            }

            let trace = renderer.springBoneSolverTrace
            XCTAssertEqual(trace.count, frames.count)
            for (index, sample) in trace.enumerated() {
                let expected = Float(index + 1) * 0.01
                let chain = try XCTUnwrap(sample.chains.first)
                XCTAssertEqual(sample.time, Double(index + 1) / 60, accuracy: 1e-6)
                XCTAssertEqual(sample.substepsExecuted, mode == .pbd ? 2 : 1)
                XCTAssertEqual(chain.integrationMode, mode)
                XCTAssertEqual(chain.worldPositions[0].x, expected, accuracy: 1e-5)
                XCTAssertEqual(chain.restWorldPositions[0].x, expected, accuracy: 1e-5)
            }
            XCTAssertEqual(renderer.latestSpringBoneSolverSnapshot, trace.last?.chains)

            let pending = try encode(0.04)
            renderer.clearSpringBoneSolverTrace()
            pending.commit()
            XCTAssertEqual(readback.wait(timeout: .now() + 5), .success)
            XCTAssertTrue(renderer.springBoneSolverTrace.isEmpty)
            XCTAssertEqual(try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first).worldPositions[0].x,
                           0.04, accuracy: 1e-5)
            renderer.recordSpringBoneSolverTrace = false
            let unrecorded = try encode(0.05)
            unrecorded.commit()
            XCTAssertEqual(readback.wait(timeout: .now() + 5), .success)
            XCTAssertTrue(system.snapshotLock.withLock { system.latestSolverSnapshotCache.isEmpty })
            XCTAssertEqual(try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first).worldPositions[0].x,
                           0.05, accuracy: 1e-5)
        }
    }

    func testOffQualityResetAndEmptyLayoutCannotReuseAnOldStep() throws {
        let (model, anchor, _) = try makeTranslatedAnchorModel(lengths: [0.08])
        let renderer = VRMRenderer(device: device, config: RendererConfig(synchronousSpringBone: true))
        renderer.enableSpringBone = true
        renderer.recordSpringBoneSolverTrace = true
        renderer.simulationDeltaTime = 1.0 / 60
        renderer.loadModelWithoutWarmup(model)
        func advance() throws {
            let cb = try XCTUnwrap(commandQueue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
        }
        try advance()
        let first = try XCTUnwrap(renderer.springBoneSolverTrace.last)
        XCTAssertEqual(first.substepsExecuted, 2)
        renderer.springBoneQuality = .off
        anchor.translation.x = 0.01
        model.updateNodeTransforms()
        try advance()
        XCTAssertEqual(renderer.springBoneSolverTrace.last?.substepsExecuted, 0)
        XCTAssertEqual(renderer.latestSpringBoneSolverSnapshot, first.chains)
        renderer.springBoneQuality = .ultra
        renderer.resetPhysics()
        try advance()
        XCTAssertTrue(renderer.latestSpringBoneSolverSnapshot.isEmpty)
        try advance()
        XCTAssertEqual(renderer.latestSpringBoneSolverSnapshot.count, 1)
        model.springBone?.springs.removeAll()
        try renderer.commitSpringBoneChanges()
        XCTAssertTrue(renderer.latestSpringBoneSolverSnapshot.isEmpty)
    }

    // MARK: - 5. Policy & Codable Sanity

    func testFixed60CollisionPolicyResolutionAndValueTypes() throws {
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.automatic.resolved(for: .vrm1Fixed60), .standard)
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.standard.resolved(for: .vrm1Fixed60), .standard)
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.enhanced.resolved(for: .vrm1Fixed60), .enhanced)

        let limit = VRMSpringBoneChainTravelLimit(maxAngleRadians: 0.25, maxDisplacementMeters: 0.015)
        let data = try JSONEncoder().encode(limit)
        let decoded = try JSONDecoder().decode(VRMSpringBoneChainTravelLimit.self, from: data)
        XCTAssertEqual(decoded, limit)

        // Effective angle limit takes tightest of authored, angle, and displacement.
        let dispOnly = VRMSpringBoneChainTravelLimit.displacement(meters: 0.01)
        let expectedDispAngle = 2.0 * asin(Float(0.01 / (2.0 * 0.10)))
        XCTAssertEqual(dispOnly.effectiveAngleLimit(boneLength: 0.10), expectedDispAngle, accuracy: 1e-6)
        XCTAssertEqual(
            VRMSpringBoneChainTravelLimit.angle(radians: 0.3).effectiveAngleLimit(boneLength: 0.10, authoredAngleLimit: 0.15),
            0.15,
            accuracy: 1e-6
        )
    }
}
