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

@MainActor
final class PreviewSessionTests: XCTestCase {
    private var device: MTLDevice!

    override func setUp() async throws { device = try EditorFixture.device() }

    private func makeSession(viewport: VRMEditorViewport? = nil) throws -> VRMPreviewSession {
        let model = try EditorFixture.makeAvatar(device: device)
        return VRMPreviewSession(
            renderer: EditorFixture.makeRenderer(model, device: device), model: model, revision: 1, viewport: viewport)
    }

    @discardableResult
    private func draw(_ session: VRMPreviewSession) throws -> [UInt8] {
        session.prepareFrame()
        return try EditorFixture.render(session.renderer, device: device)
    }

    private func build(
        rows: Int = 2, _ change: @escaping @Sendable (VRMModelEditor) throws -> Void = { _ in }
    ) -> @Sendable () async throws -> VRMModel {
        let box = UncheckedBox(value: device!)
        return {
            let model = try EditorFixture.makeAvatar(device: box.value, hairRows: rows)
            try model.edit(change)
            return model
        }
    }

    private struct UncheckedBox<T>: @unchecked Sendable { let value: T }

    nonisolated private static let tintHair: @Sendable (VRMModelEditor) throws -> Void = { editor in
        editor.mutateMaterial(at: EditorFixture.hairMaterial) {
            $0.baseColorFactor = [1, 0, 0, 1]
            $0.mtoon?.shadeColorFactor = [1, 0, 0]
        }
    }

    func testPublicationIsVisibleBeforeModelUnlock() throws {
        let viewport = try EditorFixture.viewport(device: device)
        let session = try makeSession(viewport: viewport)
        let model = session.model
        var observed: [UInt64] = []
        func check(_ revision: VRMModelRevision) {
            if model.lock.try() {
                model.lock.unlock()
                XCTFail("the edited model is already drawable")
                return
            }
            XCTAssertEqual(revision, model.revisionLocked)
            let frame = VRMDrawnFrame(model: ObjectIdentifier(model), revision: revision, frameIndex: 1,
                                      viewMatrix: matrix_identity_float4x4, projectionMatrix: matrix_identity_float4x4)
            if let host = session.hostRevision(of: frame) { observed.append(host) }
        }
        _ = try session.update(revision: 2, Self.tintHair, didCommit: check)
        let candidate = try EditorFixture.makeAvatar(device: device)
        let map = VRMSurfaceSourceMap(entries: [.init(mesh: 0, primitive: 0, source: "body")])
        viewport.setSourceMap(map, for: candidate)
        let outcome = try session.stage(candidate, revision: 3) { revision in
            check(revision)
            XCTAssertEqual(viewport.sourceMap(for: model), map)
        }
        XCTAssertEqual(outcome, .patched)
        XCTAssertEqual(observed, [2, 3])
    }

    func testCancellationWhileStagingIsOccupied() async throws {
        let session = try makeSession()
        let candidate = try await build(Self.tintHair)()
        let attempting = DispatchSemaphore(value: 0)
        var pending: Task<VRMPreviewOutcome, Error>?
        try session.update(revision: 2) { _ in
            let task = Task.detached {
                attempting.signal()
                return try session.stage(candidate, revision: 3)
            }
            XCTAssertEqual(attempting.wait(timeout: .now() + 10), .success)
            task.cancel()
            pending = task
        }
        let task = try XCTUnwrap(pending)
        do {
            _ = try await task.value
            XCTFail("cancelled build was staged")
        } catch is CancellationError {}
        XCTAssertEqual(session.statistics.patched, 1)
        XCTAssertEqual(try session.update(revision: 3, Self.tintHair), .patched)
    }

    func testReplacementWithoutGazeReleasesPreviousEyes() async throws {
        let old = try EditorFixture.makeAvatar(device: device, spring: false)
        let eye = old.nodes[EditorFixture.NodeIndex.hair0]
        old.humanoid?.humanBones[.leftEye] = .init(node: eye.index)
        old.lookAt = VRMLookAt()
        let renderer = EditorFixture.makeRenderer(old, device: device)
        let gaze = try XCTUnwrap(renderer.lookAtController)
        gaze.enabled = true
        gaze.target = .point([2, 1.4, 2])
        gaze.applyImmediately()
        XCTAssertGreaterThan(eye.rotation.angle, 0.001)
        let session = VRMPreviewSession(renderer: renderer, model: old)
        try await session.submit(revision: 1, build: build(rows: 6))
        XCTAssertTrue(session.prepareFrame())
        XCTAssertFalse(gaze.enabled)
        let held = eye.rotation.vector
        gaze.target = .point([-2, 1.4, 2])
        gaze.applyImmediately()
        XCTAssertEqual(eye.rotation.vector, held)
    }

    func testConcurrentPreviewSettings() throws {
        let viewport = try EditorFixture.viewport(device: device)
        let session = try makeSession(viewport: viewport)
        DispatchQueue.concurrentPerform(iterations: 1000) { index in
            let policy = VRMBlendedSelectionPolicy.frontmost(minimumAlpha: 0.5)
            session.replacementWarmupSteps = index % 2
            viewport.blendedSelectionPolicy = index.isMultiple(of: 2) ? policy : .dominantContribution
            XCTAssertTrue((0...1).contains(session.replacementWarmupSteps))
            XCTAssertTrue([policy, .dominantContribution].contains(viewport.blendedSelectionPolicy))
        }
    }

    func testTintDragKeepsModelGeometryPoseAndStrands() throws {
        let session = try makeSession()
        let model = session.model
        model.nodes[EditorFixture.NodeIndex.head].rotation = simd_quatf(angle: 0.4, axis: [0, 0, 1])
        session.renderer.setExpression(.happy, weight: 0.6)
        for _ in 0..<5 { try draw(session) }

        let buffers = BufferIdentities(model)
        let start = model.revision
        let strand = model.nodes[EditorFixture.NodeIndex.hair1].worldPosition
        let allocated = device.currentAllocatedSize
        for step in 0..<60 {
            let tint = Float(step) / 60
            let outcome = try session.update(revision: UInt64(step + 2)) { editor in
                editor.mutateMaterial(at: EditorFixture.hairMaterial) { $0.baseColorFactor = [tint, 0.2, 0.1, 1] }
            }
            XCTAssertEqual(outcome, .patched)
            try draw(session)
            let frame = try XCTUnwrap(session.renderer.lastDrawnFrame)
            XCTAssertEqual(session.hostRevision(of: frame), UInt64(step + 2))
        }

        XCTAssertTrue(session.model === model)
        XCTAssertEqual(BufferIdentities(model), buffers)
        var expected = start
        expected.material += 60
        XCTAssertEqual(model.revision, expected)
        XCTAssertEqual(session.statistics, VRMPreviewStatistics(patched: 60))
        XCTAssertEqual(model.nodes[EditorFixture.NodeIndex.head].rotation.angle, 0.4, accuracy: 1e-5)
        XCTAssertEqual(session.renderer.expressionController?.weight(for: .happy), 0.6)
        XCTAssertLessThan(simd_distance(model.nodes[EditorFixture.NodeIndex.hair1].worldPosition, strand), 0.02)
        XCTAssertLessThan(device.currentAllocatedSize - allocated, 4 << 20)
    }

    func testRebuildWithTheSameContentChangesNothing() async throws {
        let session = try makeSession()
        let before = session.model.revision
        let outcome = try await session.submit(revision: 2, build: build())
        XCTAssertEqual(outcome, .unchanged)
        XCTAssertEqual(session.model.revision, before)
        XCTAssertFalse(session.prepareFrame())
    }

    func testRebuildMovesOverOnlyWhatDiffers() async throws {
        let session = try makeSession()
        let model = session.model
        try draw(session)
        let before = model.revision, buffers = BufferIdentities(model)
        let body = model.meshes[EditorFixture.bodyMesh].primitives[0].vertexBuffer

        let tinted = try await session.submit(revision: 2, build: build(Self.tintHair))
        XCTAssertEqual(tinted, .patched)
        XCTAssertEqual(BufferIdentities(model), buffers)
        XCTAssertEqual(model.revision.material, before.material + 1)
        XCTAssertEqual(model.revision.geometry, before.geometry)
        XCTAssertEqual(model.materials[EditorFixture.hairMaterial].baseColorFactor, [1, 0, 0, 1])

        let reshaped = try await session.submit(revision: 3, build: build { editor in
            try Self.tintHair(editor)
            try editor.updatePositions(
                EditorFixture.card(center: [0, 1.35], size: [0.3, 0.3], z: 0.1, columns: 1, rows: 2)
                    .vertices.map(\.position),
                meshIndex: EditorFixture.hairMesh, primitiveIndex: 0)
        })
        XCTAssertEqual(reshaped, .patched)
        XCTAssertEqual(model.revision.geometry, before.geometry + 1)
        XCTAssertTrue(model.meshes[EditorFixture.bodyMesh].primitives[0].vertexBuffer === body)
        XCTAssertTrue(session.model === model)
        XCTAssertGreaterThan(EditorFixture.pixel(try draw(session), 72, 41).x, 60)
    }

    /// Even while time stands still, strands take their settled shape on the new rig instead
    /// of keeping the one they had on the old.
    func testMovingTheRigSettlesStrandsBeforeTheNextFrame() async throws {
        let soften: @Sendable (VRMModelEditor) throws -> Void = { editor in
            var springBone = try XCTUnwrap(editor.model.springBone)
            for joint in springBone.springs[0].joints.indices {
                springBone.springs[0].joints[joint].stiffness = 0.05
                springBone.springs[0].joints[joint].gravityPower = 1
            }
            try editor.replaceSpringBone(springBone, augmentColliders: false)
        }
        let session = try makeSession()
        let model = session.model
        try model.edit(soften)
        model.nodes[EditorFixture.NodeIndex.head].rotation = simd_quatf(angle: 0.9, axis: [0, 0, 1])
        model.updateNodeTransforms()
        for _ in 0..<120 { try draw(session) }

        // The strand now leaves the head sideways instead of hanging down.
        let outcome = try await session.submit(revision: 2, build: build { editor in
            try soften(editor)
            editor.updateNodeBindPose(at: EditorFixture.NodeIndex.hair1, translation: [0.15, 0, 0])
            editor.updateNodeBindPose(at: EditorFixture.NodeIndex.hair2, translation: [0.15, 0, 0])
        })
        XCTAssertEqual(outcome, .patched)
        XCTAssertTrue(session.model === model)
        XCTAssertEqual(model.nodes[EditorFixture.NodeIndex.head].rotation.angle, 0.9, accuracy: 1e-5, "the pose stays")
        session.renderer.simulationDeltaTime = 0
        try draw(session)
        let paused = model.nodes[EditorFixture.NodeIndex.hair2].worldPosition
        session.renderer.simulationDeltaTime = 1.0 / 60
        for _ in 0..<240 { try draw(session) }
        XCTAssertLessThan(simd_distance(model.nodes[EditorFixture.NodeIndex.hair2].worldPosition, paused), 0.02)
    }

    /// Only a rig change restarts strands; tuning a spring keeps them moving.
    func testSpringTuningDoesNotRestartStrands() throws {
        let tuned = try makeSession(), control = try makeSession()
        for session in [tuned, control] {
            for _ in 0..<60 { try draw(session) }
            session.model.nodes[EditorFixture.NodeIndex.head].rotation = simd_quatf(angle: 0.9, axis: [0, 0, 1])
            session.model.updateNodeTransforms()
            for _ in 0..<3 { try draw(session) }
        }
        let before = control.model.nodes[EditorFixture.NodeIndex.hair2].worldPosition
        try tuned.update(revision: 2) { editor in
            var springBone = try XCTUnwrap(editor.model.springBone)
            springBone.springs[0].joints[0].dragForce += 0.01
            try editor.replaceSpringBone(springBone, augmentColliders: false)
        }
        try draw(tuned)
        try draw(control)
        let expected = control.model.nodes[EditorFixture.NodeIndex.hair2].worldPosition
        XCTAssertGreaterThan(simd_distance(expected, before), 0.01, "the strand is in motion")
        XCTAssertLessThan(simd_distance(tuned.model.nodes[EditorFixture.NodeIndex.hair2].worldPosition, expected), 0.002)
    }

    func testTopologyChangeDuringPlaybackSwapsOneCoherentModel() async throws {
        let viewport = try EditorFixture.viewport(device: device)
        let session = try makeSession(viewport: viewport)
        let old = session.model
        viewport.overlay.selection = VRMSurfaceSelection(
            model: old, node: EditorFixture.NodeIndex.hairMesh, mesh: EditorFixture.hairMesh, primitive: 0)
        session.renderer.setExpression(.happy, weight: 0.6)
        session.renderer.expressionController?.setCustomExpressionWeight("smirk", weight: 0.3)
        let camera = session.renderer.viewMatrix
        for step in 0..<10 {
            old.nodes[EditorFixture.NodeIndex.head].rotation = simd_quatf(angle: Float(step) * 0.04, axis: [0, 1, 0])
            try draw(session)
        }

        let outcome = try await session.submit(revision: 2, build: build(rows: 6))
        XCTAssertEqual(outcome, .replacing(reason: "mesh layout"))
        XCTAssertTrue(session.model === old)
        XCTAssertTrue(session.renderer.model === old, "the live model stays until a frame boundary")

        XCTAssertTrue(session.prepareFrame())
        let new = session.model
        XCTAssertFalse(new === old)
        XCTAssertTrue(session.renderer.model === new)
        XCTAssertEqual(new.nodes[EditorFixture.NodeIndex.head].rotation.angle, 0.36, accuracy: 1e-4)
        XCTAssertEqual(session.renderer.expressionController?.weight(for: .happy), 0.6)
        XCTAssertEqual(session.renderer.expressionController?.weight(forCustom: "smirk"), 0.3)
        XCTAssertEqual(session.renderer.viewMatrix, camera)
        XCTAssertEqual(viewport.overlay.selection?.model, ObjectIdentifier(new))
        XCTAssertEqual(viewport.overlay.selection?.mesh, EditorFixture.hairMesh)

        let first = try XCTUnwrap(new.nodes[EditorFixture.NodeIndex.hair2].worldPosition as SIMD3<Float>?)
        for _ in 0..<20 {
            try draw(session)
            let position = new.nodes[EditorFixture.NodeIndex.hair2].worldPosition
            XCTAssertTrue(position.x.isFinite && position.y.isFinite && position.z.isFinite)
            XCTAssertLessThan(simd_distance(position, first), 0.1, "strands start settled")
        }
        XCTAssertEqual(session.hostRevision(of: try XCTUnwrap(session.renderer.lastDrawnFrame)), 2)
    }

    func testReplacementPreservesSpringPoseWhenPhysicsIsDisabled() async throws {
        let session = try makeSession()
        session.renderer.enableSpringBone = false
        let pose = simd_quatf(angle: 0.7, axis: [0, 0, 1])
        let outcome = try await session.submit(revision: 2, build: build(rows: 6) { editor in
            editor.model.nodes[EditorFixture.NodeIndex.hair1].rotation = pose
            editor.model.updateNodeTransforms()
        })
        XCTAssertEqual(outcome, .replacing(reason: "mesh layout"))
        XCTAssertTrue(session.prepareFrame())
        let joint = session.model.nodes[EditorFixture.NodeIndex.hair1]
        XCTAssertEqual(joint.rotation.vector, pose.vector)
        try draw(session)
        XCTAssertEqual(joint.rotation.vector, pose.vector)
    }

    func testSelectionIsDroppedWhenItsTargetIsGone() async throws {
        let viewport = try EditorFixture.viewport(device: device)
        let session = try makeSession(viewport: viewport)
        viewport.overlay.selection = VRMSurfaceSelection(
            model: session.model, node: EditorFixture.NodeIndex.hairMesh, mesh: EditorFixture.hairMesh, primitive: 0)
        try await session.submit(revision: 2, build: build { editor in
            editor.model.meshes[EditorFixture.hairMesh].primitives.removeAll()
            editor.markTopologyModified()
        })
        XCTAssertTrue(session.prepareFrame())
        XCTAssertNil(viewport.overlay.selection)
        try draw(session)
    }

    func testFailedUpdatesLeaveTheLastFrame() async throws {
        let session = try makeSession()
        session.renderer.enableSpringBone = false
        let before = session.model.revision, image = try draw(session)

        do {
            try await session.submit(revision: 2) { throw EditorFixture.InjectedFailure() }
            XCTFail("expected the build error")
        } catch is EditorFixture.InjectedFailure {}
        XCTAssertThrowsError(try session.update(revision: 3) { editor in
            try Self.tintHair(editor)
            throw EditorFixture.InjectedFailure()
        })
        XCTAssertThrowsError(try session.update(revision: 4) { editor in
            editor.mutateMaterial(at: EditorFixture.hairMaterial) { $0.baseColorFactor.x = .nan }
        })

        XCTAssertEqual(session.model.revision, before)
        XCTAssertEqual(try draw(session), image)
        XCTAssertEqual(session.statistics.failed, 3)
        XCTAssertEqual(try session.update(revision: 2, Self.tintHair), .patched, "a failed revision does not block retries")
    }

    func testCancelledBuildIsDiscarded() async throws {
        let session = try makeSession()
        let before = session.model.revision
        let started = expectation(description: "build started")
        let gate = AsyncStream<Void>.makeStream()
        let inner = build(Self.tintHair)
        let task = Task.detached {
            try await session.submit(revision: 2) {
                started.fulfill()
                for await _ in gate.stream { break }
                return try await inner()
            }
        }
        await fulfillment(of: [started], timeout: 10)
        task.cancel()
        gate.continuation.yield()
        gate.continuation.finish()
        do {
            _ = try await task.value
            XCTFail("expected cancellation")
        } catch is CancellationError {}
        XCTAssertEqual(session.model.revision, before)
    }

    func testOlderSlowResultArrivingLastIsDiscarded() async throws {
        let session = try makeSession()
        let started = expectation(description: "slow build started")
        let gate = AsyncStream<Void>.makeStream()
        let slowBuild = build(rows: 6)
        let slow = Task.detached {
            try await session.submit(revision: 2) {
                started.fulfill()
                for await _ in gate.stream { break }
                return try await slowBuild()
            }
        }
        await fulfillment(of: [started], timeout: 10)
        let fast = try await session.submit(revision: 3, build: build(Self.tintHair))
        XCTAssertEqual(fast, .patched)
        gate.continuation.yield()
        gate.continuation.finish()
        let late = try await slow.value
        XCTAssertEqual(late, .superseded)

        XCTAssertFalse(session.prepareFrame())
        XCTAssertEqual(session.model.materials[EditorFixture.hairMaterial].baseColorFactor, [1, 0, 0, 1])
        XCTAssertEqual(session.statistics, VRMPreviewStatistics(patched: 1, superseded: 1))
    }

    func testChangeMadeWhileAReplacementWaitsAppliesToIt() async throws {
        let session = try makeSession()
        let old = session.model
        try await session.submit(revision: 2, build: build(rows: 6))
        XCTAssertEqual(try session.update(revision: 3, Self.tintHair), .patched)
        XCTAssertNotEqual(old.materials[EditorFixture.hairMaterial].baseColorFactor, [1, 0, 0, 1])
        try draw(session)
        XCTAssertFalse(session.model === old)
        XCTAssertEqual(session.model.materials[EditorFixture.hairMaterial].baseColorFactor, [1, 0, 0, 1])
        XCTAssertEqual(session.hostRevision(of: try XCTUnwrap(session.renderer.lastDrawnFrame)), 3)
    }

    /// A change made on another thread while a replacement goes on screen is in the new model.
    func testChangeMadeDuringTheSwapIsNotLost() async throws {
        let session = try makeSession()
        for round in 0..<40 {
            let base = UInt64(round * 2 + 2)
            try await session.submit(revision: base, build: build(rows: round % 2 == 0 ? 6 : 2))
            let red = Float(round + 1) / 64
            let started = expectation(description: "thread running"), finished = expectation(description: "updated")
            let outcome = UncheckedBox(value: NSMutableArray())
            Thread.detachNewThread {
                started.fulfill()
                let result = try? session.update(revision: base + 1) { editor in
                    editor.mutateMaterial(at: EditorFixture.hairMaterial) { $0.baseColorFactor = [red, 0, 0, 1] }
                }
                outcome.value.add(result == .patched)
                finished.fulfill()
            }
            await fulfillment(of: [started], timeout: 10)
            session.prepareFrame()
            await fulfillment(of: [finished], timeout: 10)
            try draw(session)
            XCTAssertEqual(outcome.value.firstObject as? Bool, true)
            XCTAssertEqual(session.model.materials[EditorFixture.hairMaterial].baseColorFactor.x, red, "round \(round)")
            XCTAssertEqual(session.hostRevision(of: try XCTUnwrap(session.renderer.lastDrawnFrame)), base + 1, "round \(round)")
        }
    }

    /// The solver leaves buffers alone that were made for a different set of joints.
    func testWarmupIgnoresBuffersItHasNotPrepared() throws {
        let session = try makeSession()
        try draw(session)
        let model = session.model
        try model.edit { editor in
            var springBone = try XCTUnwrap(editor.model.springBone)
            springBone.springs[0].joints.removeLast()
            try editor.replaceSpringBone(springBone, augmentColliders: false)
        }
        let directions = try XCTUnwrap(session.renderer.springBoneComputeSystem?.referenceState.jointDescsBuffer)
        let before = Data(bytes: directions.contents(), count: directions.length)
        session.renderer.warmupPhysics(steps: 1)
        XCTAssertEqual(Data(bytes: directions.contents(), count: directions.length), before)
        try draw(session)
        XCTAssertTrue(model.nodes[EditorFixture.NodeIndex.hair1].worldPosition.x.isFinite)
    }

    /// Settling waits for the solver's last frame, which in the default configuration is
    /// still running on the GPU when the next one is prepared.
    func testSettlingDoesNotBlockWithAsynchronousSprings() async throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device, config: RendererConfig())
        renderer.enableSpringBone = true
        renderer.simulationDeltaTime = 1.0 / 60
        let session = VRMPreviewSession(renderer: renderer, model: model, revision: 0)
        let target = try EditorRenderTarget(device: device, size: 64)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let drawn = expectation(description: "every frame finished")
        drawn.expectedFulfillmentCount = 180
        var rows = 2
        for round in 0..<60 {
            if round % 10 == 9 { rows = rows == 2 ? 6 : 2 }
            let offset = Float(round % 3) * 0.02
            let short = rows == 6
            let outcome = try await session.submit(revision: UInt64(round * 2 + 1), build: build(rows: rows) { editor in
                editor.updateNodeBindPose(at: EditorFixture.NodeIndex.hair1, translation: [offset, -0.15, 0])
                if short {
                    var springs = try XCTUnwrap(editor.model.springBone)
                    springs.springs[0].joints.removeLast()
                    springs.colliders = [VRMCollider(node: EditorFixture.NodeIndex.hips, shape: .sphere(offset: .zero, radius: 0.05))]
                    springs.colliderGroups = [VRMColliderGroup(name: "hips", colliders: [0])]
                    springs.springs[0].colliderGroups = [0]
                    try editor.replaceSpringBone(springs, augmentColliders: false)
                }
            })
            XCTAssertNotEqual(outcome, .superseded)
            let tinted = expectation(description: "tinted")
            Thread.detachNewThread {
                _ = try? session.update(revision: UInt64(round * 2 + 2), Self.tintHair)
                tinted.fulfill()
            }
            for _ in 0..<3 {
                session.prepareFrame()
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                renderer.drawOffscreen(
                    to: target.color, depth: target.depth, commandBuffer: commandBuffer,
                    renderPassDescriptor: target.passDescriptor)
                commandBuffer.addCompletedHandler { _ in drawn.fulfill() }
                commandBuffer.commit()
            }
            await fulfillment(of: [tinted], timeout: 20)
            session.prepareFrame()
            XCTAssertEqual(session.model.springBoneBuffers?.numBones, short ? 2 : 3)
            XCTAssertEqual(session.model.springBone?.colliders.count, short ? 1 : 0)
        }
        await fulfillment(of: [drawn], timeout: 20)
        XCTAssertEqual(session.statistics.replaced, 6)
        XCTAssertEqual(session.statistics.failed, 0)
        XCTAssertTrue(session.model.nodes.allSatisfy { $0.worldPosition.x.isFinite })
    }

    /// The host's map arrives with the build it describes, whichever way that build is applied.
    func testSourceMapFollowsTheBuildIntoTheLiveModel() async throws {
        let viewport = try EditorFixture.viewport(device: device)
        let session = try makeSession(viewport: viewport)
        @Sendable nonisolated func map(_ source: String) -> VRMSurfaceSourceMap {
            VRMSurfaceSourceMap(entries: [.init(mesh: EditorFixture.hairMesh, primitive: 0, source: source)])
        }
        viewport.setSourceMap(map("first"), for: session.model)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        func pickedSource() async throws -> String? {
            session.prepareFrame()
            viewport.requestHit(at: [64, 41])
            let target = try EditorRenderTarget(device: device, size: 128)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            viewport.draw([session.renderer], to: target.color, depth: target.depth,
                          commandBuffer: commandBuffer, renderPassDescriptor: target.passDescriptor)
            let done = expectation(description: "frame")
            commandBuffer.addCompletedHandler { _ in done.fulfill() }
            commandBuffer.commit()
            await fulfillment(of: [done], timeout: 10)
            return viewport.latestHit?.source?.source
        }
        func submit(_ revision: UInt64, rows: Int = 2, source: String?) async throws -> VRMPreviewOutcome {
            let make = build(rows: rows)
            return try await session.submit(revision: revision) {
                let model = try await make()
                if let source { viewport.setSourceMap(map(source), for: model) }
                return model
            }
        }
        var picked = try await pickedSource()
        XCTAssertEqual(picked, "first")
        var outcome = try await submit(2, source: "second")
        XCTAssertEqual(outcome, .unchanged)
        picked = try await pickedSource()
        XCTAssertEqual(picked, "second")
        outcome = try await submit(3, source: nil)
        picked = try await pickedSource()
        XCTAssertEqual(picked, "second", "a build without a map keeps the live one")
        _ = try await submit(4, rows: 6, source: "third")
        picked = try await pickedSource()
        XCTAssertEqual(picked, "third")
        for revision in 5..<25 { _ = try await submit(UInt64(revision), rows: 6, source: "r\(revision)") }
        picked = try await pickedSource()
        XCTAssertEqual(picked, "r24")
        XCTAssertLessThanOrEqual(viewport.sourceMapCount, 2, "maps of discarded builds go away")
    }

    func testComparisonSeesEveryKindOfMaterialAndSpringField() throws {
        func checkApply(_ reference: VRMModel, _ candidate: VRMModel, _ name: String) throws {
            try reference.editAtomically { editor in
                VRMModelDifference(from: editor.model, to: candidate).apply(candidate, to: editor)
            }
            XCTAssertTrue(VRMModelDifference(from: reference, to: candidate).isEmpty, "after applying \(name)")
        }
        let hair = EditorFixture.hairMaterial
        let changes: [(String, (VRMMaterial) -> Void)] = [
            ("SIMD4", { $0.baseColorFactor.w = 0.5 }), ("SIMD3", { $0.emissiveFactor.y = 0.25 }),
            ("Float", { $0.alphaCutoff = 0.31 }), ("Bool", { $0.doubleSided.toggle() }),
            ("enum", { $0.alphaMode = .blend }), ("Int", { $0.renderQueue += 1 }),
            ("optional transform", { $0.khrTextureTransform = GLTFKHRTextureTransform(offset: [0.1, 0]) }),
            ("nested SIMD3", { $0.mtoon?.shadeColorFactor.z += 0.01 }), ("nested Float", { $0.mtoon?.shadingToonyFactor = 0.123 }),
            ("nested enum", { $0.mtoon?.outlineWidthMode = .screenCoordinates }), ("texture", { $0.emissiveTexture = $0.baseColorTexture }),
        ]
        for (name, change) in changes {
            let reference = try EditorFixture.makeAvatar(device: device)
            let candidate = try EditorFixture.makeAvatar(device: device)
            XCTAssertTrue(VRMModelDifference(from: reference, to: candidate).isEmpty, name)
            change(candidate.materials[hair])
            XCTAssertEqual(VRMModelDifference(from: reference, to: candidate).materials, [hair], name)
            try checkApply(reference, candidate, name)
        }
        let reference = try EditorFixture.makeAvatar(device: device)
        let candidate = try EditorFixture.makeAvatar(device: device)
        candidate.springBone?.springs[0].joints[1].gravityDir = [0, -1, 0.01]
        XCTAssertTrue(VRMModelDifference(from: reference, to: candidate).springBone)
        try checkApply(reference, candidate, "gravityDir")
        let description = ContentDescription.describe(
            [reference.materials as Any, reference.springBone as Any, reference.expressions as Any], textures: [:])
        XCTAssertFalse(description.contains("Opaque"))
    }

    /// Alpha mode, culling and draw order are cached by the renderer, not read per frame.
    func testRebuildWithOtherBlendStateDrawsLikeAFreshLoad() async throws {
        let session = try makeSession()
        try draw(session)
        let change: @Sendable (VRMModelEditor) throws -> Void = { editor in
            editor.mutateMaterial(at: EditorFixture.hairMaterial) {
                $0.alphaMode = .blend
                $0.baseColorFactor = [1, 0, 0, 0.4]
                $0.doubleSided = true
                $0.renderQueue += 1
            }
        }
        let before = session.model.revision
        let outcome = try await session.submit(revision: 2, build: build(change))
        XCTAssertEqual(outcome, .patched)
        XCTAssertEqual(session.model.revision.topology, before.topology + 1)
        session.renderer.enableSpringBone = false
        let live = try draw(session)

        let fresh = EditorFixture.makeRenderer(try await build(change)(), device: device)
        fresh.enableSpringBone = false
        XCTAssertEqual(live, try EditorFixture.render(fresh, device: device))
    }

    func testVisibilityComesFromTheBuild() async throws {
        let session = try makeSession()
        let hair = EditorFixture.NodeIndex.hairMesh
        func hidden() -> [Bool] {
            [session.model.nodes[hair].isHidden, session.model.meshes[EditorFixture.bodyMesh].primitives[0].isHidden]
        }
        let hide: @Sendable (VRMModelEditor) throws -> Void = { editor in
            editor.setNodeHidden(true, at: EditorFixture.NodeIndex.hairMesh)
            editor.setPrimitiveHidden(true, meshIndex: EditorFixture.bodyMesh, primitiveIndex: 0)
        }
        try session.update(revision: 2, hide)
        XCTAssertEqual(hidden(), [true, true])
        var outcome = try await session.submit(revision: 3, build: build())
        XCTAssertEqual(outcome, .patched)
        XCTAssertEqual(hidden(), [false, false])
        outcome = try await session.submit(revision: 4, build: build(hide))
        XCTAssertEqual(outcome, .patched)
        XCTAssertEqual(hidden(), [true, true])
        outcome = try await session.submit(revision: 5, build: build(hide))
        XCTAssertEqual(outcome, .unchanged)

        outcome = try await session.submit(revision: 6, build: build(rows: 6))
        XCTAssertEqual(outcome, .replacing(reason: "mesh layout"))
        XCTAssertTrue(session.prepareFrame())
        XCTAssertEqual(hidden(), [false, false])
    }

    /// A host frame may still be running when strands settle, so its buffers are left alone.
    func testSettlingLeavesTheBuffersOfEarlierFramesAlone() async throws {
        let model = try EditorFixture.makeAvatar(device: device)
        let renderer = EditorFixture.makeRenderer(model, device: device, config: RendererConfig())
        let session = VRMPreviewSession(renderer: renderer, model: model, revision: 1)
        for _ in 0..<4 { try draw(session) }
        func bytes(_ buffer: MTLBuffer) -> Data { Data(bytes: buffer.contents(), count: buffer.length) }

        for replaces in [false, true] {
            let solver = try XCTUnwrap(renderer.springBoneComputeSystem)
            if replaces {
                _ = try await session.submit(revision: 4, build: build(rows: 6))
            } else {
                try session.update(revision: 2) { editor in
                    editor.updateNodeBindPose(at: EditorFixture.NodeIndex.hair1, translation: [0.03, -0.15, 0])
                }
                // The draw picks the new rig up before the session settles it.
                _ = try EditorFixture.render(renderer, device: device)
                try session.update(revision: 3) { editor in
                    editor.updateNodeBindPose(at: EditorFixture.NodeIndex.hair1, translation: [0.05, -0.15, 0])
                }
                _ = try EditorFixture.render(renderer, device: device)
            }
            let buffers = try XCTUnwrap(session.model.springBoneBuffers)
            let used = try [
                XCTUnwrap(solver.referenceState.stepParamsBuffer), XCTUnwrap(buffers.bonePosCurr), XCTUnwrap(buffers.bonePosPrev),
            ]
            let before = used.map(bytes)
            session.prepareFrame()
            XCTAssertEqual(used.map(bytes), before, "replaces: \(replaces)")
        }
    }

    func testReloadingAFileIsUnchanged() async throws {
        let avatar = try ParityAvatar()
        let model = try await avatar.reload(device)
        let session = VRMPreviewSession(
            renderer: EditorFixture.makeRenderer(model, device: device), model: model, revision: 1)
        let box = UncheckedBox(value: (avatar.glb, device!))
        let outcome = try await session.submit(revision: 2) {
            try await VRMModel.load(from: box.value.0, device: box.value.1)
        }
        XCTAssertEqual(outcome, .unchanged)
    }

    func testSharedColourAndOcclusionReloadKeepsLiveTexture() async throws {
        let avatar = try ParityAvatar(.init(sharedOcclusion: true))
        let model = try await avatar.reload(device)
        let material = model.materials[ParityAvatar.material("Skin")]
        let linear = try XCTUnwrap(material.occlusionTexture)
        XCTAssertFalse(model.textures.contains { $0 === linear })
        let session = VRMPreviewSession(renderer: EditorFixture.makeRenderer(model, device: device), model: model)
        let box = UncheckedBox(value: (avatar, device!))
        var outcome = try await session.submit(revision: 1) { try await box.value.0.reload(box.value.1) }
        XCTAssertEqual(outcome, .unchanged)
        outcome = try await session.submit(revision: 2) {
            let build = try await box.value.0.reload(box.value.1)
            build.materials[0].occlusionStrength = 0.25
            return build
        }
        XCTAssertEqual(outcome, .patched)
        XCTAssertEqual(material.occlusionStrength, 0.25)
        XCTAssertTrue(material.occlusionTexture === linear)
        let candidate = try await avatar.reload(device)
        candidate.materials[0].occlusionStrength = 0.25
        let other = try XCTUnwrap(candidate.materials[0].occlusionTexture)
        other.sampler = nil
        XCTAssertEqual(VRMModelDifference(from: model, to: candidate).materials, [0])
        other.sampler = linear.sampler
        other.mtlTexture = try EditorFixture.texture([1, 2, 3, 4], name: "other", device: device).mtlTexture
        XCTAssertEqual(VRMModelDifference(from: model, to: candidate).materials, [0])
    }

    func testReloadingARealAvatarIsUnchanged() async throws {
        try await checkReload("vroid_default_F_1_0.vrm")
    }

    func testReloadingAvatarSampleAIsUnchanged() async throws {
        try await checkReload("AvatarSample_A_1.0.vrm.glb")
    }

    func testReloadingAvatarSampleUIsUnchanged() async throws {
        try await checkReload("AvatarSample_U_1.0.vrm.glb")
    }

    private func checkReload(_ name: String) async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent(name)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "\(name) not at the repo root")
        let box = UncheckedBox(value: device!)
        let model = try await VRMModel.load(from: url, device: device)
        let session = VRMPreviewSession(
            renderer: EditorFixture.makeRenderer(model, device: device), model: model, revision: 1)
        _ = try EditorFixture.render(session.renderer, device: device)
        let outcome = try await session.submit(revision: 2) { try await VRMModel.load(from: url, device: box.value) }
        XCTAssertEqual(outcome, .unchanged)
    }
}
