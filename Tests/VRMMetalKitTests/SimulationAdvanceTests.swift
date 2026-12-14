// Copyright 2026 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
import Metal
import QuartzCore
import simd
@testable import VRMMetalKit

/// `VRMRenderer.advanceSimulation(commandBuffer:)` must leave the renderer and
/// model in the state a draw would, without encoding a render pass.
final class SimulationAdvanceTests: XCTestCase {

    private var device: MTLDevice!
    private var queue: MTLCommandQueue!

    private static let timestep: TimeInterval = 1.0 / 60.0
    /// More steps than the in-flight ring holds, so an unreleased slot blocks.
    private static let stepCount = 30

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
        self.queue = queue
    }

    func testWallClockStallsBoundOnlyTheSingleRawStep() throws {
        let renderer = VRMRenderer(device: device)
        renderer.springBoneIntegrationMode = .vrm1Reference
        XCTAssertEqual(renderer.simulationTimesteps(at: 1).physics, Self.timestep)
        XCTAssertEqual(renderer.simulationTimesteps(at: 3).physics, 1.0 / 30.0)
        XCTAssertEqual(renderer.simulationTimesteps(at: 3.01).physics, 0.01, accuracy: 1e-12)
        renderer.springBoneIntegrationMode = .vrm1Fixed60
        let stalled = renderer.simulationTimesteps(at: 5.01)
        XCTAssertEqual(stalled.physics, 2, accuracy: 1e-12)
        XCTAssertEqual(stalled.frame, 1.0 / 30.0)
    }

    func testRawStepAndTraceBoundWallClockStallsButPreserveExplicitDeltas() throws {
        try assertRawStep(synchronous: false, override: nil, expected: 1.0 / 30.0)
        try assertRawStep(synchronous: true, override: nil, expected: Self.timestep)
        try assertRawStep(synchronous: false, override: 0.2, expected: 0.2)
        try assertRawStep(synchronous: true, override: 0.2, expected: 0.2)
    }

    private func assertRawStep(synchronous: Bool, override: TimeInterval?, expected: TimeInterval) throws {
        let renderer = makeRenderer(model: try makeChainModel(),
                                    config: RendererConfig(synchronousSpringBone: synchronous))
        renderer.springBoneIntegrationMode = .vrm1Reference
        renderer.recordSpringBoneSolverTrace = true
        renderer.simulationDeltaTime = override
        _ = renderer.simulationTimesteps(at: CACurrentMediaTime() - 2)
        try advance(renderer)
        let sample = try XCTUnwrap(renderer.springBoneSolverTrace.last)
        XCTAssertEqual(sample.deltaTime, expected)
        XCTAssertEqual(sample.substepsExecuted, 1)
        let state = try XCTUnwrap(renderer.springBoneComputeSystem?.referenceState)
        let params = try XCTUnwrap(state.stepParamsBuffer)
        let frameStride = params.length / SpringBoneBuffers.maxBufferedFrames
        let step = params.contents().advanced(by: state.lastDispatchedFrameSlot * frameStride)
            .load(as: ReferenceStepParamsGPU.self)
        XCTAssertEqual(step.deltaTime, Float(expected))
    }

    func testAdvanceSimulationMovesSpringJointsLikeOffscreenDraws() throws {
        let drawn = try makeChainModel()
        let stepped = try makeChainModel()
        let bindTip = try XCTUnwrap(drawn.nodes.last).worldPosition
        let drawRenderer = makeRenderer(model: drawn)
        let stepRenderer = makeRenderer(model: stepped)
        let targets = try makeTargets()

        for _ in 0..<Self.stepCount {
            try draw(drawRenderer, targets: targets)
            try advance(stepRenderer)
        }

        let drawnTip = try XCTUnwrap(drawn.nodes.last).worldPosition
        XCTAssertLessThan(drawnTip.y, bindTip.y - 0.01,
            "The chain did not fall under drawOffscreen, so the comparison below is vacuous")
        for (index, (a, b)) in zip(drawn.nodes, stepped.nodes).enumerated() {
            XCTAssertLessThan(simd_distance(a.worldPosition, b.worldPosition), 1e-4,
                "Joint \(index): drawOffscreen left it at \(a.worldPosition), advanceSimulation at \(b.worldPosition)")
        }
    }

    func testAdvanceSimulationMatchesOffscreenDrawsOnTheAsynchronousSpringPath() throws {
        let drawn = try makeChainModel()
        let stepped = try makeChainModel()
        let drawRenderer = makeRenderer(model: drawn, config: RendererConfig())
        let stepRenderer = makeRenderer(model: stepped, config: RendererConfig())
        let bind = springPositions(drawn)
        let targets = try makeTargets()

        for _ in 0..<Self.stepCount {
            try draw(drawRenderer, targets: targets)
            try advance(stepRenderer)
        }

        let drawnPositions = springPositions(drawn)
        let steppedPositions = springPositions(stepped)
        let tip = try XCTUnwrap(drawnPositions.indices.last)
        XCTAssertLessThan(drawnPositions[tip].y, bind[tip].y - 0.01,
            "The chain did not fall under drawOffscreen, so the comparison below is vacuous")
        XCTAssertEqual(drawnPositions.count, steppedPositions.count)
        for (index, (a, b)) in zip(drawnPositions, steppedPositions).enumerated() {
            XCTAssertLessThan(simd_distance(a, b), 1e-4,
                "Joint \(index): drawOffscreen simulated it to \(a), advanceSimulation to \(b)")
        }
    }

    func testAdvanceSimulationAdvancesUVAnimationTimeByTheSimulationStep() throws {
        let renderer = makeRenderer(model: try makeChainModel())

        for _ in 0..<6 { try advance(renderer) }

        XCTAssertEqual(renderer.uvAnimationTime, 0.1, accuracy: 1e-6)
    }

    func testStepOnlyFrameIsExemptFromTheMinimumDrawCallCheck() throws {
        let config = RendererConfig(strict: .warn, minDrawCallsPerFrame: 1, synchronousSpringBone: true)
        let drawRenderer = makeRenderer(model: try makeChainModel(), config: config)
        let stepRenderer = makeRenderer(model: try makeChainModel(), config: config)

        try draw(drawRenderer, targets: try makeTargets())
        try advance(stepRenderer)

        XCTAssertTrue(reportedMissingDrawCalls(drawRenderer),
            "A draw of a meshless model should report the violation, or this test cannot fail")
        XCTAssertFalse(reportedMissingDrawCalls(stepRenderer),
            "A step-only frame encodes no draws by design")
    }

    @MainActor
    func testDrawAfterAdvanceRendersTheFrameConsecutiveDrawsWould() async throws {
        let size = 256
        let clear = MTLClearColor(red: 1, green: 1, blue: 1, alpha: 1)
        func frame(_ renderer: VRMRenderer) throws -> [UInt8] {
            try RenderTestSupport.renderFrame(
                renderer: renderer, device: device, size: size, pixelFormat: .rgba8Unorm, clearColor: clear)
        }
        let drawRenderer = try await makeScrollingSwatchRenderer()
        let stepRenderer = try await makeScrollingSwatchRenderer()

        let firstDraw = try frame(drawRenderer)
        let secondDraw = try frame(drawRenderer)
        try advance(stepRenderer)
        let drawAfterAdvance = try frame(stepRenderer)

        XCTAssertGreaterThan(SwatchScene.differingBytes(firstDraw, secondDraw), 1000,
            "The scene does not change between frames, so the comparison below is vacuous")
        XCTAssertEqual(SwatchScene.differingBytes(secondDraw, drawAfterAdvance), 0,
            "A draw after one advanceSimulation differs from the second of two draws")
    }

    // MARK: - Helpers

    /// The skinned swatch fixture with a four-colour texture scrolling on the
    /// middle sphere, so each simulated frame renders differently.
    @MainActor
    private func makeScrollingSwatchRenderer() async throws -> VRMRenderer {
        let model = try await SwatchScene.load(.skinned, device: device)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: 2, height: 2, mipmapped: false)
        descriptor.usage = .shaderRead
        let texture = try XCTUnwrap(device.makeTexture(descriptor: descriptor))
        var pixels: [UInt8] = [
            255, 0, 0, 255, 0, 255, 0, 255,
            0, 0, 255, 255, 255, 255, 0, 255,
        ]
        texture.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0, withBytes: &pixels, bytesPerRow: 8)
        let sphere = model.materials[1]
        sphere.baseColorTexture = VRMTexture(name: "scroll", mtlTexture: texture)
        sphere.mtoon?.uvAnimationScrollXSpeedFactor = 0.5
        sphere.mtoon?.uvAnimationScrollYSpeedFactor = 0.25
        sphere.mtoon?.outlineWidthMode = .none

        let renderer = SwatchScene.makeRenderer(model: model, device: device, setup: SwatchScene.Setup())
        renderer.simulationDeltaTime = 0.5
        return renderer
    }

    private struct Targets {
        let colour: MTLTexture
        let depth: MTLTexture
        let descriptor: MTLRenderPassDescriptor
    }

    /// Simulated joint positions read from the GPU-side spring state, which does
    /// not depend on when the asynchronous readback reaches the model's nodes.
    private func springPositions(_ model: VRMModel) -> [SIMD3<Float>] {
        guard let buffers = model.springBoneBuffers, let current = buffers.bonePosCurr else { return [] }
        let pointer = current.contents().bindMemory(to: SIMD3<Float>.self, capacity: buffers.numBones)
        return Array(UnsafeBufferPointer(start: pointer, count: buffers.numBones))
    }

    private func reportedMissingDrawCalls(_ renderer: VRMRenderer) -> Bool {
        (renderer.strictValidator?.frameErrors ?? []).contains {
            if case .noDrawCalls = $0 { return true }
            return false
        }
    }

    private func makeRenderer(
        model: VRMModel,
        config: RendererConfig = RendererConfig(synchronousSpringBone: true)
    ) -> VRMRenderer {
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModelWithoutWarmup(model)
        renderer.enableSpringBone = true
        renderer.simulationDeltaTime = Self.timestep
        return renderer
    }

    private func makeTargets() throws -> Targets {
        let colourDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 8, height: 8, mipmapped: false)
        colourDescriptor.usage = .renderTarget
        colourDescriptor.storageMode = .private
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 8, height: 8, mipmapped: false)
        depthDescriptor.usage = .renderTarget
        depthDescriptor.storageMode = .private
        let colour = try XCTUnwrap(device.makeTexture(descriptor: colourDescriptor))
        let depth = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = colour
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .dontCare
        descriptor.depthAttachment.texture = depth
        descriptor.depthAttachment.loadAction = .clear
        descriptor.depthAttachment.clearDepth = 1.0
        descriptor.depthAttachment.storeAction = .dontCare
        return Targets(colour: colour, depth: depth, descriptor: descriptor)
    }

    private func draw(_ renderer: VRMRenderer, targets: Targets) throws {
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.drawOffscreen(to: targets.colour, depth: targets.depth,
                               commandBuffer: commandBuffer, renderPassDescriptor: targets.descriptor)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    private func advance(_ renderer: VRMRenderer) throws {
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.advanceSimulation(commandBuffer: commandBuffer)
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
    }

    /// A five-joint chain extending along +X from (0, 1, 0) with no stiffness,
    /// so gravity swings it down within a few steps.
    private func makeChainModel() throws -> VRMModel {
        let jointCount = 5
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.nodes.removeAll()

        var parent: VRMNode?
        for index in 0..<jointCount {
            let translation = index == 0 ? "[0.0, 1.0, 0.0]" : "[0.1, 0.0, 0.0]"
            let json = """
            {"name": "chain_\(index)", "translation": \(translation), "rotation": [0.0, 0.0, 0.0, 1.0], "scale": [1.0, 1.0, 1.0]}
            """
            let node = VRMNode(index: index, gltfNode: try JSONDecoder().decode(GLTFNode.self, from: Data(json.utf8)))
            if let parent {
                node.parent = parent
                parent.children.append(node)
            }
            model.nodes.append(node)
            parent = node
        }
        for node in model.nodes where node.parent == nil {
            node.updateWorldTransform()
        }

        var spring = VRMSpring(name: "Chain")
        spring.joints = (0..<jointCount).map { index in
            var joint = VRMSpringJoint(node: index)
            joint.hitRadius = 0.02
            joint.stiffness = 0
            joint.gravityPower = 1
            joint.gravityDir = SIMD3<Float>(0, -1, 0)
            joint.dragForce = 0.4
            return joint
        }
        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        model.springBone = springBone
        model.device = device

        let buffers = SpringBoneBuffers(device: device)
        buffers.allocateBuffers(numBones: jointCount, numSpheres: 0, numCapsules: 0)
        model.springBoneBuffers = buffers
        model.springBoneGlobalParams = SpringBoneGlobalParams(
            gravity: SIMD3<Float>(0, -9.8, 0),
            windAmplitude: 0,
            windFrequency: 0,
            windPhase: 0,
            windDirection: SIMD3<Float>(1, 0, 0),
            numBones: UInt32(jointCount),
            numSpheres: 0,
            numCapsules: 0,
            numPlanes: 0
        )
        return model
    }
}
