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

/// Covers high stiffness and the calibrated 60 Hz response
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
        model.springBoneGlobalParams = SpringBoneTestFixtures.defaultGlobalParams(
            numBones: totalBones, numSpheres: colliderOffset != nil ? 1 : 0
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

    // MARK: - High stiffness

    func testHighStiffnessUsesLengthProjectedReferencePull() throws {
        for stiffness: Float in [6.67, 10.8, 20, 100] {
            for drag: Float in [0.2, 1] {
                let (model, _, _) = try makeTranslatedAnchorModel(
                    lengths: [0.07], stiffness: stiffness, dragForce: drag
                )
                let system = try SpringBoneComputeSystem(device: device)
                try system.populateSpringBoneData(model: model)

                // With no center node the live Verlet history is in world space.
                let state = system.referenceState
                let curr = try XCTUnwrap(state.currTailBuffer).contents()
                    .bindMemory(to: SIMD3<Float>.self, capacity: 2)
                let prev = try XCTUnwrap(state.prevTailBuffer).contents()
                    .bindMemory(to: SIMD3<Float>.self, capacity: 2)
                let root = curr[0]
                let axis = SIMD3<Float>(0, -1, 0)
                let displaced = root + simd_normalize(SIMD3<Float>(0.03, -0.07, 0)) * 0.07
                curr[1] = displaced
                prev[1] = displaced
                var current = displaced
                var previous = displaced
                var prevAbsX = abs(displaced.x - root.x)
                for _ in 0..<20 {
                    let predicted = current + (current - previous) * (1 - drag) + axis * (stiffness / 60)
                    previous = current
                    current = root + simd_normalize(predicted - root) * 0.07

                    system.update(model: model, deltaTime: 1.0 / 60)
                    system.waitForPendingFrame()
                    let chain = try XCTUnwrap(system.latestSolverSnapshot().first)
                    let tip = chain.worldPositions[1]
                    let offsetX = tip.x - root.x
                    XCTAssertLessThan(simd_distance(tip, current), 1e-6)
                    XCTAssertEqual(chain.segmentLength(at: 0), 0.07, accuracy: 1e-6)
                    if drag == 1 {
                        // Without inertia, even a pull much longer than the link
                        // must approach rest monotonically from the same side.
                        XCTAssertGreaterThanOrEqual(offsetX, -1e-4)
                        XCTAssertLessThanOrEqual(abs(offsetX), prevAbsX + 1e-4)
                    }
                    prevAbsX = abs(offsetX)
                }
                XCTAssertLessThan(prevAbsX, 1e-4)
            }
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

    func testFixed60ResponseIsInvariantAcrossQualityTiers() throws {
        let lengths: [Float] = [0.06, 0.07, 0.09]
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
    /// across `.vrm1Reference` and `.vrm1Fixed60`, without perturbing
    /// unconstrained sibling chains.
    func testPerChainTravelLimitEnforcedAfterCollisionAndLengthProjection() throws {
        let boneLength: Float = 0.08
        // Place a sphere collider right next to chain 0's rest tip `(0, 1 - 0.08, 0)`
        // pushing strongly toward +X (> 45° deflection when unconstrained).
        let colliderOffset = SIMD3<Float>(-0.04, -boneLength, 0)
        let colliderRadius: Float = 0.09

        for mode: VRMSpringBoneIntegrationMode in [.vrm1Reference, .vrm1Fixed60] {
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

    // MARK: - Trace and writeback

    func testSolverTraceAndWrittenPoseAgreeDuringSubMillimetreDecay() throws {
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
        renderer.springBoneIntegrationMode = .vrm1Fixed60
        renderer.springBoneQuality = .medium
        renderer.recordSpringBoneSolverTrace = true
        renderer.clearSpringBoneSolverTrace()
        renderer.loadModelWithoutWarmup(model)

        var submillimetreFrames = 0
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

            if t > 0.15 && solverDisp > 0.0002 && solverDisp < 0.001 {
                submillimetreFrames += 1
                XCTAssertEqual(nodeDisp, solverDisp, accuracy: 1e-5)
                XCTAssertLessThan(simd_distance(tipNodes[0].worldPosition, snap.worldPositions[1]), 1e-5)
                XCTAssertEqual(renderer.springBoneSolverTrace.last?.chains.first, snap)
            }
        }

        XCTAssertEqual(renderer.springBoneSolverTrace.count, 120)
        XCTAssertGreaterThan(submillimetreFrames, 0)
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

    func testTravelConeFollowsCorrectedParentAcrossSteps() throws {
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
        let state = system.referenceState
        let limit = Float.pi / 15
        for _ in 0..<3 {
            for buffer in [state.currTailBuffer, state.prevTailBuffer] {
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

    func testFixed60RetainsTwelveTicksAcrossTwoHundredMillisecondStall() throws {
        func replay(_ intervals: [Double]) throws -> [VRMSpringBoneChainSolverSnapshot] {
            let (model, anchor, _) = try makeTranslatedAnchorModel(lengths: [0.06, 0.07, 0.09])
            let system = try SpringBoneComputeSystem(device: device)
            try system.populateSpringBoneData(model: model)
            var elapsed = 0.0
            var ticks = 0
            for dt in intervals {
                elapsed += dt
                anchor.translation.x = Float(elapsed) * 0.6
                model.updateNodeTransforms()
                let cb = try SpringBoneTestFixtures.runFrame(
                    system: system, model: model, commandQueue: commandQueue, deltaTime: dt)
                XCTAssertNil(cb.error)
                ticks += system.lastExecutedSubstepCount
            }
            XCTAssertEqual(ticks, 12)
            let result = system.latestSolverSnapshot()
            XCTAssertEqual(result.count, 3)
            return result
        }

        let control = try replay(Array(repeating: 1.0 / 60, count: 12))
        for schedule in [[0.2], Array(repeating: 1.0 / 90, count: 18),
                         [0.005, 0.029, 0.011, 0.024, 0.131]] {
            let observed = try replay(schedule)
            for (actual, expected) in zip(observed, control) {
                XCTAssertLessThan(simd_distance(actual.worldPositions[1], expected.worldPositions[1]), 1e-6)
                XCTAssertLessThan(simd_distance(actual.previousWorldPositions[1], expected.previousWorldPositions[1]), 1e-6)
                XCTAssertEqual(actual.worldPositions[0].x, 0.12, accuracy: 1e-6)
            }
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
        for mode: VRMSpringBoneIntegrationMode in [.vrm1Reference, .vrm1Fixed60] {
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
                XCTAssertEqual(sample.substepsExecuted, 1)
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
        XCTAssertEqual(first.substepsExecuted, 1)
        renderer.springBoneQuality = .off
        anchor.translation.x = 0.01
        model.updateNodeTransforms()
        try advance()
        XCTAssertEqual(renderer.springBoneSolverTrace.last?.substepsExecuted, 0)
        XCTAssertEqual(renderer.latestSpringBoneSolverSnapshot, first.chains)
        renderer.springBoneQuality = .ultra
        renderer.resetPhysics()
        renderer.simulationDeltaTime = 1.0 / 120
        try advance()
        XCTAssertEqual(renderer.springBoneSolverTrace.last?.substepsExecuted, 0)
        XCTAssertTrue(renderer.latestSpringBoneSolverSnapshot.isEmpty)
        try advance()
        XCTAssertEqual(renderer.springBoneSolverTrace.last?.substepsExecuted, 1)
        XCTAssertEqual(renderer.latestSpringBoneSolverSnapshot.count, 1)
        let reset = try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first)
        XCTAssertEqual(reset.worldPositions[0].x, 0.01, accuracy: 1e-6)
        XCTAssertLessThan(reset.tipDisplacementFromRest, 1e-6)
        model.springBone?.springs.removeAll()
        try renderer.commitSpringBoneChanges()
        XCTAssertTrue(renderer.latestSpringBoneSolverSnapshot.isEmpty)
    }

    // MARK: - 5. Policy & Codable Sanity

    func testFixed60CollisionPolicyResolutionAndValueTypes() throws {
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.automatic.resolved(for: .vrm1Fixed60), .enhanced)
        XCTAssertEqual(VRMSpringBoneCollisionPolicy.automatic.resolved(for: .vrm1Reference), .standard)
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
