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
        VRMRenderer.testHookBeforeInflightWait = nil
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

        var freeAtWait: [Bool] = []
        VRMRenderer.testHookBeforeInflightWait = { _ in
            freeAtWait.append(models.allSatisfy(Self.lockIsFree))
        }

        let (color, depth, pass) = try makeTargets(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        VRMRenderer.drawComposite(renderers: renderers, to: color, depth: depth,
                                  commandBuffer: cb, renderPassDescriptor: pass)
        cb.commit()
        await cb.completed()
        XCTAssertNil(cb.error)

        XCTAssertEqual(freeAtWait, [true, true],
                       "Each renderer waits for one slot, before any model lock is taken")
    }

    func testCompositeReturnsEveryInFlightSlot() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal not available") }
        let renderers = [try await makeRenderer(device: device), try await makeRenderer(device: device)]
        let (color, depth, pass) = try makeTargets(device: device)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        for _ in 0..<(VRMRenderer.maxBufferedFrames * 2) {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            VRMRenderer.drawComposite(renderers: renderers, to: color, depth: depth,
                                      commandBuffer: cb, renderPassDescriptor: pass)
            cb.commit()
            await cb.completed()
            XCTAssertNil(cb.error)
        }

        for renderer in renderers {
            XCTAssertEqual(Self.availableSlots(renderer), VRMRenderer.maxBufferedFrames)
        }
    }

    private static func availableSlots(_ renderer: VRMRenderer) -> Int {
        var taken = 0
        while taken <= VRMRenderer.maxBufferedFrames,
              renderer.inflightSemaphore.wait(timeout: .now() + (taken < VRMRenderer.maxBufferedFrames ? 5 : 0)) == .success {
            taken += 1
        }
        for _ in 0..<taken { renderer.inflightSemaphore.signal() }
        return taken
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
