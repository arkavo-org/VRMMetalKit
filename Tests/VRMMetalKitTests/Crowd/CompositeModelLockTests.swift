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

/// `drawComposite` builds joint palettes and pre-skin output in its compute phase
/// and reads node transforms again in its render phase. Every avatar's model lock
/// must stay held across both, or an animation thread can move nodes in between and
/// rigid draws disagree with the skinned ones.
final class CompositeModelLockTests: XCTestCase {

    override func tearDown() {
        VRMRenderer.testHookBetweenCompositePhases = nil
        super.tearDown()
    }

    func testCompositeHoldsEveryModelLockBetweenComputeAndRender() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let renderers = [try await makeRenderer(device: device), try await makeRenderer(device: device)]

        var heldBetweenPhases: [Bool] = []
        VRMRenderer.testHookBetweenCompositePhases = { ordered in
            for renderer in ordered {
                guard let model = renderer.model else { continue }
                heldBetweenPhases.append(!Self.lockIsFree(model))
            }
        }

        let (color, depth, pass) = try makeTargets(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        VRMRenderer.drawComposite(renderers: renderers, to: color, depth: depth,
                                  commandBuffer: cb, renderPassDescriptor: pass)
        cb.commit()
        await cb.completed()
        XCTAssertNil(cb.error)

        XCTAssertEqual(heldBetweenPhases, [true, true],
                       "Each avatar's model lock must be held from the compute phase through the render phase")
        for renderer in renderers {
            let model = try XCTUnwrap(renderer.model)
            XCTAssertTrue(Self.lockIsFree(model), "drawComposite must release every model lock when it returns")
        }
    }

    /// The wait for a free uniform buffer lasts as long as the GPU is behind. Holding the
    /// model locks through it stalls every animation thread for the same time (#215).
    func testCompositeWaitsForInFlightSlotsWithoutHoldingModelLocks() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let renderers = [try await makeRenderer(device: device), try await makeRenderer(device: device)]
        let models = try renderers.map { try XCTUnwrap($0.model) }

        var waits: [ObjectIdentifier] = []
        var freeAtWait: [Bool] = []
        for renderer in renderers {
            let id = ObjectIdentifier(renderer)
            renderer.testHookBeforeInflightWait = {
                waits.append(id)
                freeAtWait.append(models.allSatisfy(Self.lockIsFree))
            }
        }

        let (color, depth, pass) = try makeTargets(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        VRMRenderer.drawComposite(renderers: renderers, to: color, depth: depth,
                                  commandBuffer: cb, renderPassDescriptor: pass)
        cb.commit()
        await cb.completed()
        XCTAssertNil(cb.error)

        XCTAssertEqual(waits, renderers.map(ObjectIdentifier.init), "Each renderer waits for exactly one slot")
        XCTAssertEqual(freeAtWait, [true, true], "No model lock may be held during a wait")
    }

    func testAnotherThreadCanLockModelsWhileCompositeIsBlockedOnTheGPU() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let a = try await makeRenderer(device: device)
        let b = try await makeRenderer(device: device)
        let models = [try XCTUnwrap(a.model), try XCTUnwrap(b.model)]
        let queue = try XCTUnwrap(device.makeCommandQueue())
        nonisolated(unsafe) let targets = try makeTargets(device: device)
        nonisolated(unsafe) let cb = try XCTUnwrap(queue.makeCommandBuffer())

        // Leave b without a free slot, as if the GPU still had all of its frames.
        XCTAssertEqual(Self.takeSlots(b), VRMRenderer.maxBufferedFrames)
        let reachedWait = expectation(description: "composite waits for b's slot")
        b.testHookBeforeInflightWait = { reachedWait.fulfill() }
        let returned = expectation(description: "composite returned")
        DispatchQueue.global().async {
            VRMRenderer.drawComposite(renderers: [a, b], to: targets.0, depth: targets.1,
                                      commandBuffer: cb, renderPassDescriptor: targets.2)
            returned.fulfill()
        }
        await fulfillment(of: [reachedWait], timeout: 30)

        for model in models {
            XCTAssertTrue(Self.canLock(model, within: 5), "A blocked composite must not hold a model lock")
        }

        for _ in 0..<VRMRenderer.maxBufferedFrames { b.inflightSemaphore.signal() }
        await fulfillment(of: [returned], timeout: 30)
        cb.commit()
        await cb.completed()
        XCTAssertNil(cb.error)
        for renderer in [a, b] {
            XCTAssertEqual(Self.availableSlots(renderer), VRMRenderer.maxBufferedFrames)
        }
    }

    func testSkippedRendererReturnsItsSlot() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let a = try await makeRenderer(device: device)
        let broken = try await makeRenderer(device: device)
        broken.opaquePipelineState = nil
        XCTAssertFalse(broken.pipelinesReadyForDraw())
        try await assertSlotsBalance([a, broken])
    }

    func testRenderEncoderFailureReturnsEverySlot() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let a = try await makeRenderer(device: device)
        let b = try await makeRenderer(device: device)
        b.testHookFailCompositeRenderEncoder = true
        try await assertSlotsBalance([a, b])
        b.testHookFailCompositeRenderEncoder = false
        try await assertSlotsBalance([a, b])
    }

    func testCompositeReturnsEveryInFlightSlot() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let a = try await makeRenderer(device: device)
        let b = try await makeRenderer(device: device)
        try await assertSlotsBalance([a, b])
    }

    func testRepeatedRendererTakesAndReturnsOneSlot() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let a = try await makeRenderer(device: device)
        let b = try await makeRenderer(device: device)
        try await assertSlotsBalance([a, a])
        try await assertSlotsBalance([a, b, a])
    }

    func testRenderersSharingOneModelEachReturnTheirSlot() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let a = try await makeRenderer(device: device)
        let b = try await makeRenderer(device: device)
        b.loadModel(try XCTUnwrap(a.model))
        try await assertSlotsBalance([a, b])
    }

    private func assertSlotsBalance(_ renderers: [VRMRenderer], line: UInt = #line) async throws {
        let device = renderers[0].device
        let (color, depth, pass) = try makeTargets(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        for frame in 0..<(VRMRenderer.maxBufferedFrames * 2) {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            VRMRenderer.drawComposite(renderers: renderers, to: color, depth: depth,
                                      commandBuffer: cb, renderPassDescriptor: pass)
            cb.commit()
            await cb.completed()
            XCTAssertNil(cb.error)
            // Stop at the first imbalance: a leaked slot would block a later draw forever.
            for renderer in renderers {
                let slots = Self.availableSlots(renderer)
                XCTAssertEqual(slots, VRMRenderer.maxBufferedFrames, "frame \(frame)", line: line)
                if slots != VRMRenderer.maxBufferedFrames { return }
            }
        }
    }

    private static func availableSlots(_ renderer: VRMRenderer) -> Int {
        let taken = takeSlots(renderer)
        for _ in 0..<taken { renderer.inflightSemaphore.signal() }
        return taken
    }

    private static func takeSlots(_ renderer: VRMRenderer) -> Int {
        var taken = 0
        while taken <= VRMRenderer.maxBufferedFrames,
              renderer.inflightSemaphore.wait(timeout: .now() + (taken < VRMRenderer.maxBufferedFrames ? 5 : 0)) == .success {
            taken += 1
        }
        return taken
    }

    private static func canLock(_ model: VRMModel, within seconds: TimeInterval) -> Bool {
        let acquired = model.lock.lock(before: Date(timeIntervalSinceNow: seconds))
        if acquired { model.lock.unlock() }
        return acquired
    }

    private static func lockIsFree(_ model: VRMModel) -> Bool {
        let acquired = model.lock.try()
        if acquired { model.lock.unlock() }
        return acquired
    }

    private func makeRenderer(device: MTLDevice) async throws -> VRMRenderer {
        guard let url = Bundle.module.url(forResource: "finish_swatches_skinned", withExtension: "vrm",
                                          subdirectory: "TestData/MToon") else {
            throw XCTSkip("finish_swatches_skinned.vrm fixture missing")
        }
        let model = try await VRMModel.load(from: url, device: device)
        var config = RendererConfig()
        config.colorPixelFormat = .rgba8Unorm
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.viewMatrix = RenderTestSupport.makeLookAt(
            eye: SIMD3<Float>(0.4, 0.5, 5), center: SIMD3<Float>(0, 0, 0), up: SIMD3<Float>(0, 1, 0))
        renderer.projectionMatrix = RenderTestSupport.makePerspective(
            fovRadians: Float.pi / 4, aspect: 1, near: 0.1, far: 100)
        return renderer
    }

    private func makeTargets(device: MTLDevice) throws -> (MTLTexture, MTLTexture, MTLRenderPassDescriptor) {
        let cd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 64, height: 64, mipmapped: false)
        cd.usage = .renderTarget
        cd.storageMode = .private
        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: 64, height: 64, mipmapped: false)
        dd.usage = .renderTarget
        dd.storageMode = .private
        let color = try XCTUnwrap(device.makeTexture(descriptor: cd))
        let depth = try XCTUnwrap(device.makeTexture(descriptor: dd))
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        return (color, depth, pass)
    }
}
