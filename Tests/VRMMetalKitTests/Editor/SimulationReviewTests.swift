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
import GLTFCore
import XCTest
import Metal
import simd
@testable import VRMMetalKit

@MainActor
final class SimulationReviewTests: XCTestCase {
    private var device: MTLDevice!

    override func setUp() async throws { device = try EditorFixture.device() }

    private let swing = VRMReviewMotion(name: "swing", duration: 1) { time in
        var pose = VRMReviewPose()
        pose.rotate(.head, degrees: 40 * Float(sin(2 * .pi * time)), axis: [0, 0, 1])
        return pose
    }

    private func makeReview(
        _ motion: VRMReviewMotion, _ change: (VRMModel) throws -> Void = { _ in }
    ) throws -> VRMSimulationReview {
        let model = try EditorFixture.makeAvatar(device: device)
        try change(model)
        return try VRMSimulationReview(renderer: EditorFixture.makeRenderer(model, device: device), motion: motion)
    }

    private func positions(_ review: VRMSimulationReview) -> [SIMD3<Float>] {
        review.renderer.model!.nodes.map(\.worldPosition)
    }

    func testReplayAndSeekReachTheSameStrands() throws {
        let review = try makeReview(swing)
        let hair = EditorFixture.NodeIndex.hair2
        let start = positions(review)
        var history = [start]
        while review.frame < 40 { review.step(); history.append(positions(review)) }
        XCTAssertGreaterThan(simd_distance(history[15][hair], start[hair]), 0.02, "the strand moves")

        review.seek(to: 17)
        XCTAssertEqual(review.frame, 17)
        XCTAssertEqual(positions(review), history[17])
        review.seek(to: 31)
        XCTAssertEqual(positions(review), history[31])
        review.reset()
        XCTAssertEqual(positions(review), start)
    }

    /// Warm-up settles the strands in the pose the avatar is in, whatever it did before.
    func testWarmupSettlesInTheCurrentPose() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        let hair = model.nodes[EditorFixture.NodeIndex.hair2]
        for angle: Float in [1.2, -0.8] {
            turn(model, EditorFixture.NodeIndex.head, angle)
            renderer.warmupPhysics(steps: 120)
            _ = try EditorFixture.render(renderer, device: device)
            let settled = hair.worldPosition
            for _ in 0..<240 { _ = try EditorFixture.render(renderer, device: device) }
            XCTAssertLessThan(simd_distance(hair.worldPosition, settled), 0.01, "head at \(angle)")
        }
    }

    func testPauseHoldsTheFrameAndStepIgnoresIt() throws {
        let review = try makeReview(swing)
        review.advance()
        review.isPaused = true
        let held = positions(review)
        XCTAssertEqual(review.advance(), 1)
        XCTAssertEqual(positions(review), held)
        review.step()
        XCTAssertEqual(review.frame, 2)
        XCTAssertNotEqual(positions(review), held)
    }

    func testSecondRecordingIsIdenticalAndCodable() throws {
        let review = try makeReview(swing)
        review.camera = VRMReviewCamera(.front, subjectHeight: 1.6)
        let first = try review.record()
        var second = try review.record()
        // The fixture has no synthesised colliders, so each recording is a spring edit of its own.
        second.modelRevision = first.modelRevision
        XCTAssertEqual(first, second)
        XCTAssertEqual(first.frames.count, 61)
        XCTAssertEqual(first.joints.map(\.name), ["Hair_0", "Hair_1", "Hair_2"])
        XCTAssertEqual(first.joints[0].stiffness, 1)
        XCTAssertEqual(first.findings, [])
        XCTAssertEqual(try JSONDecoder().decode(VRMSimulationRecording.self, from: JSONEncoder().encode(first)), first)
    }

    func testStandardMotionsStartAndEndInTheirPose() {
        for motion in VRMReviewMotion.standard where motion.name != "speech" {
            XCTAssertEqual(motion.pose(0).rootTranslation, .zero, motion.name)
            XCTAssertLessThan(simd_length(motion.pose(motion.duration).rootTranslation), 1e-3, motion.name)
        }
        XCTAssertEqual(VRMReviewMotion.standard.count, 7)
    }

    func testNodeCyclesInAFileAreBroken() throws {
        let json = #"{"asset":{"version":"2.0"},"nodes":[{"children":[1]},{"children":[2,0]},{"children":[0,2,-1,9]}]}"#
        let document = try JSONDecoder().decode(GLTFDocument.self, from: Data(json.utf8))
        let nodes = VRMResourceLoader.buildNodeHierarchy(document: document, isVRM0: false, offline: true)
        XCTAssertEqual(nodes.map { $0.parent?.index }, [nil, 0, 1])
        XCTAssertFalse(nodes[2].isEffectivelyHidden)
    }

    func testUnusableTimingIsRejected() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device)
        for timestep in [0, -1, .nan, .infinity] as [Double] {
            XCTAssertThrowsError(try VRMSimulationReview(renderer: renderer, motion: swing, timestep: timestep))
        }
        let endless = VRMReviewMotion(name: "endless", duration: .infinity) { _ in VRMReviewPose() }
        XCTAssertThrowsError(try VRMSimulationReview(renderer: renderer, motion: endless))
    }

    func testAsynchronousRendererIsRejected() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device, config: RendererConfig())
        XCTAssertThrowsError(try VRMSimulationReview(renderer: renderer, motion: swing)) {
            XCTAssertEqual($0 as? VRMSimulationReviewError, .notRepeatable)
        }
    }

    // MARK: - Detectors

    private func analysis(_ model: VRMModel) -> VRMSimulationAnalysis {
        VRMSimulationAnalysis(model: model, tolerances: VRMSimulationTolerances(), timestep: 1 / 60)
    }

    private func turn(_ model: VRMModel, _ node: Int, _ angle: Float) {
        model.nodes[node].rotation = simd_quatf(angle: angle, axis: [0, 0, 1])
        model.nodes[EditorFixture.NodeIndex.hips].updateWorldTransform()
    }

    func testSuddenExcursionNamesFrameAndJoint() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        var analysis = analysis(model)
        for frame in 0..<10 { _ = analysis.observe(frame: frame, solver: []) }
        turn(model, EditorFixture.NodeIndex.hair1, 1.6)
        for frame in 10..<14 { _ = analysis.observe(frame: frame, solver: []) }
        let finding = try XCTUnwrap(analysis.finish().first { $0.kind == .strandExcursion })
        XCTAssertEqual(finding.frame, 10)
        XCTAssertEqual(finding.jointName, "Hair_2")
        XCTAssertEqual(finding.value, 2 * sin(0.8) * 0.15 / 0.3, accuracy: 1e-3)
    }

    func testHeadMotionAloneIsNotAnExcursion() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        var analysis = analysis(model)
        _ = analysis.observe(frame: 0, solver: [])
        turn(model, EditorFixture.NodeIndex.head, 1.6)
        _ = analysis.observe(frame: 1, solver: [])
        XCTAssertEqual(analysis.finish(), [])
    }

    func testNonFiniteTransformIsTheSolversWhenTheAnchorIsFinite() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        var analysis = analysis(model)
        _ = analysis.observe(frame: 0, solver: [])
        _ = analysis.observe(frame: 1, solver: [[0, 1, 0], [.nan, 1, 0], [0, 1, 0]])
        let finding = try XCTUnwrap(analysis.finish().first { $0.kind == .nonFiniteTransform })
        XCTAssertEqual(finding.frame, 1)
        XCTAssertEqual(finding.jointName, "Hair_1")
        XCTAssertEqual(finding.cause, .solver)
    }

    /// The same strand motion separates hair only when the root row is weighted to a lower joint.
    func testScalpSeparationIsBlamedOnWeightsNotOnTheSolver() throws {
        for detached in [false, true] {
            let model = try EditorFixture.makeAvatar(device: device)
            if detached {
                try model.edit { editor in
                    var card = EditorFixture.card(center: [0, 1.35], size: [0.02, 0.3], z: 0.1, columns: 1, rows: 2)
                    for index in card.vertices.indices { card.vertices[index].joints = [1, 0, 0, 0] }
                    editor.model.meshes[EditorFixture.hairMesh].primitives = [EditorFixture.primitive(
                        card, material: EditorFixture.hairMaterial, skinned: true, device: device)]
                    editor.markTopologyModified()
                }
            }
            var analysis = analysis(model)
            _ = analysis.observe(frame: 0, solver: [])
            turn(model, EditorFixture.NodeIndex.hair1, 0.3)
            _ = analysis.observe(frame: 1, solver: [])
            let finding = analysis.finish().first { $0.kind == .scalpSeparation }
            XCTAssertEqual(finding != nil, detached)
            if detached {
                XCTAssertEqual(finding?.cause, .authoredSetup)
                XCTAssertEqual(finding?.frame, 1)
                XCTAssertTrue(finding?.detail.contains("100%") ?? false)
            }
        }
    }

    func testPersistentPenetrationSeparatesRestOverlapFromSolverFailure() throws {
        // Hair_2 rests at (0, 1.2, 0.1).
        for (offset, cause) in [(SIMD3<Float>(0, 0.3, 0.1), VRMSimulationFinding.Cause.authoredSetup),
                                ([0.1, 0.3, 0.1], .solver)] {
            let model = try EditorFixture.makeAvatar(device: device)
            model.springBone?.colliders = [VRMCollider(node: EditorFixture.NodeIndex.hips, shape: .sphere(offset: offset, radius: 0.04))]
            model.springBone?.colliderGroups = [VRMColliderGroup(name: "body", colliders: [0])]
            model.springBone?.springs[0].colliderGroups = [0]
            var analysis = analysis(model)
            for frame in 0..<5 { _ = analysis.observe(frame: frame, solver: []) }
            if cause == .solver { turn(model, EditorFixture.NodeIndex.hair1, 0.7) }
            for frame in 5..<30 { _ = analysis.observe(frame: frame, solver: []) }
            let finding = try XCTUnwrap(analysis.finish().first { $0.kind == .persistentPenetration }, "\(cause)")
            XCTAssertEqual(finding.cause, cause)
            XCTAssertEqual(finding.frame, cause == .solver ? 5 : 0)
            XCTAssertEqual(finding.jointName, "Hair_2")
            XCTAssertEqual(finding.collider, 0)
        }
    }

    /// Only colliders the solver applies to a strand count, and a synthesised one is not the file's fault.
    func testContactsFollowTheSolversColliderRules() throws {
        let overlapping = VRMCollider(node: EditorFixture.NodeIndex.hips, shape: .sphere(offset: [0, 0.3, 0.1], radius: 0.04))
        func finding(_ change: (inout VRMSpringBone) -> Void) throws -> VRMSimulationFinding? {
            let model = try EditorFixture.makeAvatar(device: device)
            var springBone = try XCTUnwrap(model.springBone)
            change(&springBone)
            model.springBone = springBone
            var analysis = analysis(model)
            for frame in 0..<20 { _ = analysis.observe(frame: frame, solver: []) }
            return analysis.finish().first { $0.kind == .persistentPenetration }
        }
        XCTAssertEqual(try finding { $0.syntheticColliders = [overlapping] }?.cause, .runtimeAugmentation)
        XCTAssertNil(try finding {
            $0.syntheticColliders = [overlapping]
            $0.springs[0].name = "Bust"
        }, "bust strands do not collide with synthesised colliders")
        XCTAssertEqual(try finding {
            $0.colliders = [overlapping]
            $0.colliderGroups = [VRMColliderGroup(name: "body", colliders: [0])]
            $0.springs[0].colliderGroups = []
        }?.cause, .authoredSetup, "a strand without groups collides with everything")
        XCTAssertNil(try finding {
            $0.colliders = [overlapping]
            $0.colliderGroups = [VRMColliderGroup(name: "other", colliders: []), VRMColliderGroup(name: "body", colliders: [0])]
            $0.springs[0].colliderGroups = [0]
        })
    }

    func testStretchAgainstAnOverlappingColliderIsNotTheSolvers() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        model.springBone?.syntheticColliders = [
            VRMCollider(node: EditorFixture.NodeIndex.hips, shape: .sphere(offset: [0, 0.3, 0.1], radius: 0.04)),
        ]
        var analysis = analysis(model)
        _ = analysis.observe(frame: 0, solver: [[0, 1.5, 0.1], [0, 1.35, 0.1], [0, 1.1, 0.1]])
        let finding = try XCTUnwrap(analysis.finish().first { $0.kind == .segmentStretch })
        XCTAssertEqual(finding.cause, .runtimeAugmentation)
        XCTAssertEqual(finding.collider, 0)
    }

    /// Hair fully weighted to the first joint still moves when that joint turns.
    func testScalpMotionFromATurningRootIsNotBlamedOnWeights() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        try model.edit { editor in
            editor.model.meshes[EditorFixture.hairMesh].primitives = [EditorFixture.primitive(
                EditorFixture.card(center: [0, 1.35], size: [0.02, 0.3], z: 0.1, columns: 1, rows: 12),
                material: EditorFixture.hairMaterial, skinned: true, device: device)]
            editor.markTopologyModified()
        }
        var analysis = analysis(model)
        turn(model, EditorFixture.NodeIndex.hair0, 0.8)
        _ = analysis.observe(frame: 0, solver: [])
        let finding = try XCTUnwrap(analysis.finish().first { $0.kind == .scalpSeparation })
        XCTAssertEqual(finding.cause, .undetermined)
    }

    func testBriefContactIsNotPersistent() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        model.springBone?.colliders = [VRMCollider(node: EditorFixture.NodeIndex.hips, shape: .sphere(offset: [0.1, 0.3, 0.1], radius: 0.04))]
        model.springBone?.colliderGroups = [VRMColliderGroup(name: "body", colliders: [0])]
        model.springBone?.springs[0].colliderGroups = [0]
        var analysis = analysis(model)
        for frame in 0..<40 {
            turn(model, EditorFixture.NodeIndex.hair1, frame % 10 < 5 ? 0.7 : 0)
            _ = analysis.observe(frame: frame, solver: [])
        }
        XCTAssertFalse(analysis.finish().contains { $0.kind == .persistentPenetration })
    }

    func testStretchedSolverSegmentIsReported() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        var analysis = analysis(model)
        _ = analysis.observe(frame: 0, solver: [[0, 1.5, 0.1], [0, 1.35, 0.1], [0, 1.1, 0.1]])
        let finding = try XCTUnwrap(analysis.finish().first)
        XCTAssertEqual(finding.kind, .segmentStretch)
        XCTAssertEqual(finding.cause, .solver)
        XCTAssertEqual(finding.value, 0.25 / 0.15 - 1, accuracy: 1e-3)
    }

    func testMissingAndRepeatedJointsKeepSolverSlots() throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let hair = try XCTUnwrap(model.springBone?.springs.first)
        var broken = VRMSpring(name: "Missing")
        broken.joints = [VRMSpringJoint(node: 999)]
        var repeated = VRMSpring(name: "Repeated")
        repeated.joints = [hair.joints[0], hair.joints[0]]
        model.springBone?.springs = [broken, hair, repeated]
        var analysis = analysis(model)
        let solver: [SIMD3<Float>] = [[.nan, 0, 0], [0, 1.5, 0.1], [0, 1.35, 0.1], [0, 1.1, 0.1], .zero, .zero]
        for frame in 0...1 {
            XCTAssertEqual(analysis.observe(frame: frame, solver: solver).count, 5)
        }
        let findings = analysis.finish()
        XCTAssertEqual(findings.map(\.kind), [.segmentStretch])
        XCTAssertEqual(findings.first?.jointName, "Hair_2")
        XCTAssertEqual(analysis.jointDescriptions(override: .passthrough).map(\.spring),
                       ["Hair", "Hair", "Hair", "Repeated", "Repeated"])
    }

    func testComparisonRunsBothSetupsAndRestoresTheModel() throws {
        let review = try makeReview(swing) { model in
            var springs = try XCTUnwrap(model.springBone)
            springs.colliders = [VRMCollider(node: EditorFixture.NodeIndex.head, shape: .sphere(offset: .zero, radius: 0.03))]
            try model.edit { try $0.replaceSpringBone(springs, augmentColliders: true) }
        }
        review.renderer.springBoneOverride = VRMSpringBoneOverride(maxStiffness: 0.2)
        let before = review.renderer.model!.springBone!.syntheticColliders.count
        XCTAssertGreaterThan(before, 0)
        let comparison = try review.compare()
        XCTAssertEqual(comparison.runtimeFixes.synthesizedColliders, before)
        XCTAssertNil(comparison.authored.jointOverride)
        XCTAssertEqual(comparison.authored.synthesizedColliders, 0)
        XCTAssertEqual(comparison.authored.joints[0].stiffness, 1)
        XCTAssertEqual(comparison.runtimeFixes.jointOverride, "maxStiffness=0.2")
        XCTAssertEqual(comparison.runtimeFixes.joints[0].stiffness, 0.2)
        XCTAssertGreaterThan(comparison.largestJointDistance, 0.001, "the clamp changes the motion")
        XCTAssertEqual(review.renderer.model!.springBone!.syntheticColliders.count, before)
        XCTAssertEqual(review.renderer.springBoneOverride.maxStiffness, 0.2)
    }

    /// A joint's radius belongs to the segment below it, and the solver does not scale colliders.
    func testContactsUseTheSolversRadii() throws {
        // Hair_2 rests at (0, 1.2, 0.1), 0.1 m from this collider's centre.
        func depth(middle: Float, tip: Float, size: Float = 0.08, scale: Float = 1) throws -> Float? {
            let model = try EditorFixture.makeAvatar(device: device)
            let hips = model.nodes[EditorFixture.NodeIndex.hips]
            let anchor = VRMNode(index: model.nodes.count, name: "Anchor", translation: hips.worldPosition + [0.1, 0.3, 0.1])
            anchor.initialScale = SIMD3(repeating: scale)
            anchor.scale = anchor.initialScale
            anchor.updateLocalMatrix()
            anchor.updateWorldTransform()
            model.nodes.append(anchor)
            var springBone = try XCTUnwrap(model.springBone)
            springBone.springs[0].joints[0].hitRadius = 0
            springBone.springs[0].joints[1].hitRadius = middle
            springBone.springs[0].joints[2].hitRadius = tip
            springBone.colliders = [VRMCollider(node: anchor.index, shape: .sphere(offset: .zero, radius: size))]
            springBone.colliderGroups = [VRMColliderGroup(name: "body", colliders: [0])]
            springBone.springs[0].colliderGroups = [0]
            model.springBone = springBone
            var analysis = analysis(model)
            for frame in 0..<30 { _ = analysis.observe(frame: frame, solver: []) }
            return analysis.finish().first { $0.kind == .persistentPenetration && $0.jointName == "Hair_2" }?.value
        }
        XCTAssertEqual(try XCTUnwrap(try depth(middle: 0.04, tip: 0)), 0.02, accuracy: 1e-4)
        XCTAssertNil(try depth(middle: 0, tip: 0.04), "the last joint's own settings are ignored")
        XCTAssertNil(try depth(middle: 0, tip: 0, scale: 2))
    }

    /// The solver can hold a joint clear by stretching its segment. The drawn joint keeps the
    /// segment's length and ends up inside, which is not a constraint the solver broke.
    func testColliderOutOfReachOfTheSegmentIsNotTheSolversFault() throws {
        let shape = VRMColliderShape.sphere(offset: [0, 0.3, 0.1], radius: 0.04)
        for synthetic in [true, false] {
            let model = try EditorFixture.makeAvatar(device: device)
            let collider = VRMCollider(node: EditorFixture.NodeIndex.head, shape: shape)
            if synthetic {
                model.springBone?.syntheticColliders = [collider]
            } else {
                model.springBone?.colliders = [collider]
                model.springBone?.colliderGroups = [VRMColliderGroup(name: "body", colliders: [0])]
                model.springBone?.springs[0].colliderGroups = [0]
            }
            var analysis = analysis(model)
            // After the bind pose was judged clear, the collider moves onto the strand's tip.
            let head = model.nodes[EditorFixture.NodeIndex.head]
            let tip = model.nodes[EditorFixture.NodeIndex.hair2].worldPosition
            let hair = model.nodes[EditorFixture.NodeIndex.hair0]
            head.translation.y -= 0.5
            head.updateLocalMatrix()
            hair.translation.y += 0.5
            hair.updateLocalMatrix()
            model.nodes[EditorFixture.NodeIndex.hips].updateWorldTransform()
            XCTAssertLessThan(simd_distance(model.nodes[EditorFixture.NodeIndex.hair2].worldPosition, tip), 1e-4)
            let held: [SIMD3<Float>] = [[0, 1.5, 0.1], [0, 1.35, 0.1], [0, 1.149, 0.1]]
            for frame in 0..<30 { _ = analysis.observe(frame: frame, solver: held) }
            let findings = analysis.finish()
            let expected: VRMSimulationFinding.Cause = synthetic ? .runtimeAugmentation : .undetermined
            for kind in [VRMSimulationFinding.Kind.persistentPenetration, .segmentStretch] {
                let finding = try XCTUnwrap(findings.first { $0.kind == kind }, "\(kind)")
                XCTAssertEqual(finding.cause, expected, "\(kind) synthetic: \(synthetic)")
                XCTAssertEqual(finding.collider, 0)
            }
        }
    }

    /// Colliders are resolved in turn, so the last one can push a joint back into another.
    /// That is a conflict between the two, not a constraint the solver broke.
    func testJointPushedIntoOneColliderByAnotherIsNotTheSolversFault() throws {
        typealias Case = (insideSynthetic: Bool, pusherSynthetic: Bool?, expected: VRMSimulationFinding.Cause)
        let cases: [Case] = [
            (false, false, .undetermined), (false, true, .runtimeAugmentation), (true, false, .runtimeAugmentation),
            (true, true, .runtimeAugmentation), (false, nil, .solver), (true, nil, .solver),
        ]
        for (insideSynthetic, pusherSynthetic, expected) in cases {
            let model = try EditorFixture.makeAvatar(device: device)
            let head = model.nodes[EditorFixture.NodeIndex.head]
            let tip = model.nodes[EditorFixture.NodeIndex.hair2].worldPosition
            let radius = try XCTUnwrap(model.springBone?.springs[0].joints[1].hitRadius)
            // Clear at bind pose; they reach the tip once the head moves down.
            let drop = SIMD3<Float>(0, 0.5, 0)
            func sphere(_ center: SIMD3<Float>, _ size: Float) -> VRMCollider {
                VRMCollider(node: head.index, shape: .sphere(offset: center + drop - head.worldPosition, radius: size))
            }
            let inside = sphere(tip + [0.03, 0, 0], 0.04), pusher = sphere(tip - [0.05, 0, 0], 0.05 - radius)
            let all = [(inside, insideSynthetic)] + (pusherSynthetic.map { [(pusher, $0)] } ?? [])
            let authored = all.filter { !$0.1 }.map(\.0)
            model.springBone?.colliders = authored
            model.springBone?.syntheticColliders = all.filter(\.1).map(\.0)
            model.springBone?.colliderGroups = [VRMColliderGroup(name: "body", colliders: Array(authored.indices))]
            model.springBone?.springs[0].colliderGroups = [0]
            var analysis = analysis(model)
            let hair = model.nodes[EditorFixture.NodeIndex.hair0]
            head.translation -= drop
            head.updateLocalMatrix()
            hair.translation += drop
            hair.updateLocalMatrix()
            model.nodes[EditorFixture.NodeIndex.hips].updateWorldTransform()
            let held = [EditorFixture.NodeIndex.hair0, EditorFixture.NodeIndex.hair1, EditorFixture.NodeIndex.hair2]
                .map { model.nodes[$0].worldPosition }
            for frame in 0..<30 { _ = analysis.observe(frame: frame, solver: held) }
            let found = analysis.finish().filter { $0.kind == .persistentPenetration && $0.jointName == "Hair_2" }
            XCTAssertEqual(found.map(\.cause), [expected], "inside \(insideSynthetic), pusher \(String(describing: pusherSynthetic))")
        }
    }

    func testRecordingAnotherSetupLeavesTheReviewAtItsFrame() throws {
        let review = try makeReview(swing)
        review.renderer.springBoneOverride = VRMSpringBoneOverride(maxStiffness: 0.2)
        // Clamps reach the solver with the next spring edit.
        review.renderer.model?.edit { $0.markPhysicsModified() }
        review.reset()
        review.seek(to: review.lastFrame)
        let expected = positions(review)
        _ = try review.record(variant: .authored)
        review.seek(to: review.lastFrame)
        XCTAssertEqual(review.frame, review.lastFrame)
        for (position, other) in zip(positions(review), expected) { XCTAssertLessThan(simd_distance(position, other), 1e-4) }
    }
}
