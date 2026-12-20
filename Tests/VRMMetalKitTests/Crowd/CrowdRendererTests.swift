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

final class CrowdRendererTests: XCTestCase {
    private let size = 128

    func testFullPolicyMatchesPlainDrawComposite() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        for sampleCount in [1, 4] {
            var crowdRenderers: [VRMRenderer] = []
            var plainRenderers: [VRMRenderer] = []
            for index in 0..<3 {
                for list in 0..<2 {
                    let renderer = try await makeRenderer(device: device, sampleCount: sampleCount)
                    renderer.viewMatrix.columns.3.x += Float(index - 1) * 0.35
                    renderer.simulationDeltaTime = 1.0 / 60
                    if list == 0 { crowdRenderers.append(renderer) } else { plainRenderers.append(renderer) }
                }
            }
            let crowd = VRMCrowdRenderer(avatars: crowdRenderers.map { .init(renderer: $0) }, policy: .full)
            let crowdTarget = try target(device: device, samples: sampleCount)
            let plainTarget = try target(device: device, samples: sampleCount)
            for _ in 0..<4 {
                let cb = try XCTUnwrap(queue.makeCommandBuffer())
                crowd.draw(deltaTime: 1.0 / 60, to: crowdTarget.color, depth: crowdTarget.depth,
                           commandBuffer: cb, renderPassDescriptor: crowdTarget.pass)
                cb.commit()
                await cb.completed()
                XCTAssertNil(cb.error)

                let plainCB = try XCTUnwrap(queue.makeCommandBuffer())
                VRMRenderer.drawComposite(renderers: plainRenderers, to: plainTarget.color, depth: plainTarget.depth,
                                          commandBuffer: plainCB, renderPassDescriptor: plainTarget.pass)
                plainCB.commit()
                await plainCB.completed()
                XCTAssertNil(plainCB.error)
            }
            let crowdPixels = try pixels(crowdTarget.pass, device: device, queue: queue)
            let plainPixels = try pixels(plainTarget.pass, device: device, queue: queue)
            XCTAssertEqual(crowdPixels, plainPixels,
                           "MSAA \(sampleCount): the full policy must not change drawComposite's output")
            XCTAssertGreaterThan(crowdPixels.filter { $0 != 0 }.count, size * size,
                                 "Comparison must contain drawn geometry, not just the clear color")
        }
    }

    func testSharedPassMatchesIndividualPassesIncludingMSAA() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        for sampleCount in [1, 4] {
            var avatars: [VRMCrowdRenderer.Avatar] = []
            for index in 0..<4 {
                let renderer = try await makeRenderer(device: device, sampleCount: sampleCount)
                renderer.viewMatrix.columns.3.x += Float(index - 2) * 0.35
                renderer.outlineScale = index.isMultiple(of: 2) ? 1 : 0
                renderer.setAmbientColor(SIMD3<Float>(repeating: 0.04 * Float(index + 1)))
                avatars.append(.init(renderer: renderer))
            }
            let crowd = VRMCrowdRenderer(avatars: avatars)
            let individual = try target(device: device, samples: sampleCount)
            let shared = try target(device: device, samples: sampleCount)
            // More frames than uniform-ring slots, with more avatars than slots.
            for _ in 0..<4 {
                for (t, submission) in [(individual, VRMCrowdRenderer.Submission.individualPasses),
                                        (shared, .sharedPass)] {
                    let cb = try XCTUnwrap(queue.makeCommandBuffer())
                    crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth,
                               commandBuffer: cb, renderPassDescriptor: t.pass, submission: submission)
                    cb.commit()
                    await cb.completed()
                    XCTAssertNil(cb.error)
                    XCTAssertEqual(crowd.visibleAvatarCount, 4)
                }
            }
            let actual = try pixels(shared.pass, device: device, queue: queue)
            let expected = try pixels(individual.pass, device: device, queue: queue)
            XCTAssertEqual(actual, expected, "MSAA \(sampleCount): shared-pass state must not leak between avatars")
            XCTAssertGreaterThan(actual.filter { $0 != 0 }.count, size * size,
                                 "Comparison must contain drawn geometry, not just the clear color")
            for avatar in avatars { XCTAssertEqual(avatar.renderer.frameCounter, 8) }
        }
    }

    func testAllOffscreenFrameStillClearsTheTarget() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let renderer = try await makeRenderer(device: device, sampleCount: 1)
        let crowd = VRMCrowdRenderer(avatars: [.init(renderer: renderer)])
        let t = try target(device: device, samples: 1)

        let visibleCB = try XCTUnwrap(queue.makeCommandBuffer())
        crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth, commandBuffer: visibleCB, renderPassDescriptor: t.pass)
        visibleCB.commit()
        await visibleCB.completed()
        XCTAssertGreaterThan(try pixels(t.pass, device: device, queue: queue).filter { $0 != 0 && $0 != 255 }.count, 0)

        renderer.viewMatrix.columns.3.x = 1000
        let hiddenCB = try XCTUnwrap(queue.makeCommandBuffer())
        crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth, commandBuffer: hiddenCB, renderPassDescriptor: t.pass)
        hiddenCB.commit()
        await hiddenCB.completed()
        XCTAssertNil(hiddenCB.error)
        XCTAssertEqual(crowd.visibleAvatarCount, 0)

        let cleared = try pixels(t.pass, device: device, queue: queue)
        let clearPixel: [UInt8] = [0, 0, 0, 255]
        for i in stride(from: 0, to: cleared.count, by: 4) where Array(cleared[i..<i + 4]) != clearPixel {
            return XCTFail("A frame with no active avatar must still clear the target (pixel \(i / 4))")
        }
    }

    func testVisibilitySkipsComputeAndBackgroundSamplingKeepsPlaybackSpeed() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let renderer = try await makeRenderer(device: device, sampleCount: 1)
        let model = try XCTUnwrap(renderer.model)
        let head = try XCTUnwrap(model.humanoid?.getBoneNode(.head))
        let player = makeHeadTurnPlayer()
        let crowd = VRMCrowdRenderer(avatars: [.init(renderer: renderer, player: player)],
                                     policy: .init(maxFullQualityAvatars: 0, backgroundAnimationFPS: 30))
        let t = try target(device: device, samples: 1)
        func frame() async throws {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth, commandBuffer: cb, renderPassDescriptor: t.pass)
            cb.commit()
            await cb.completed()
            XCTAssertNil(cb.error)
        }
        try await frame()
        let first = model.nodes[head].rotation
        try await frame()
        XCTAssertEqual(crowd.animationUpdates, 0)
        XCTAssertEqual(model.nodes[head].rotation.vector, first.vector)
        try await frame()
        XCTAssertEqual(crowd.animationUpdates, 1)
        XCTAssertEqual(model.nodes[head].rotation.angle, 3.0 / 60, accuracy: 0.0001)
        XCTAssertEqual(crowd.fullQualityAvatarCount, 0)
        XCTAssertEqual(renderer.springBoneQuality, .low)

        let visibleView = renderer.viewMatrix
        renderer.viewMatrix.columns.3.x = 1000
        let before = renderer.frameCounter
        for _ in 0..<3 { try await frame() }
        XCTAssertEqual(crowd.visibleAvatarCount, 0)
        XCTAssertEqual(renderer.frameCounter, before, "Hidden avatars must not prepare morphs, skinning, or physics")

        renderer.viewMatrix = visibleView
        crowd.policy = .full
        try await frame()
        XCTAssertEqual(crowd.fullQualityAvatarCount, 1)
        XCTAssertEqual(renderer.springBoneQuality, .ultra)
        XCTAssertEqual(model.nodes[head].rotation.angle, 7.0 / 60, accuracy: 0.0001,
                       "Promotion must consume the accumulated animation time")
        XCTAssertFalse(renderer.skipPreDrawTransformUpdate, "Host flags must be restored")
        XCTAssertFalse(renderer.crowdSkipsPhysicsStep)
        XCTAssertFalse(renderer.crowdFreezesMorphs)
    }

    func testAlwaysUpdateAvatarSurvivesOffscreenCulling() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let renderer = try await makeRenderer(device: device, sampleCount: 1)
        renderer.viewMatrix.columns.3.x = 1000
        let crowd = VRMCrowdRenderer(avatars: [.init(renderer: renderer, alwaysUpdate: true)],
                                     policy: .init(maxFullQualityAvatars: 0))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let t = try target(device: device, samples: 1)
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth, commandBuffer: cb, renderPassDescriptor: t.pass)
        cb.commit()
        await cb.completed()
        XCTAssertNil(cb.error)
        XCTAssertEqual(crowd.visibleAvatarCount, 0)
        XCTAssertEqual(crowd.fullQualityAvatarCount, 1)
        XCTAssertEqual(renderer.frameCounter, 1)
    }

    func testRuntimeAvatarSettingsPreservePlaybackAndOffscreenPromotion() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let renderer = try await makeRenderer(device: device, sampleCount: 1)
        let model = try XCTUnwrap(renderer.model)
        let head = try XCTUnwrap(model.humanoid?.getBoneNode(.head))
        let player = makeHeadTurnPlayer()
        let crowd = VRMCrowdRenderer(avatars: [.init(renderer: renderer, player: player)],
                                     policy: .init(maxFullQualityAvatars: 0))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let t = try target(device: device, samples: 1)
        func frame() async throws {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth, commandBuffer: cb, renderPassDescriptor: t.pass)
            cb.commit()
            await cb.completed()
            XCTAssertNil(cb.error)
        }
        try await frame()
        try await frame()
        XCTAssertEqual(crowd.animationUpdates, 0)
        renderer.viewMatrix.columns.3.x = 1000
        crowd.updateAvatar(at: 0, alwaysUpdate: true, springBoneQuality: .medium)
        try await frame()
        XCTAssertEqual(crowd.fullQualityAvatarCount, 1)
        XCTAssertEqual(renderer.springBoneQuality, .medium)
        XCTAssertEqual(model.nodes[head].rotation.angle, 3.0 / 60, accuracy: 0.0001,
                       "Promotion must consume time accumulated before the settings change")
        XCTAssertTrue(crowd.avatars[0].renderer === renderer)
        XCTAssertTrue(crowd.avatars[0].player === player)

        let before = renderer.frameCounter
        crowd.updateAvatar(at: 0, alwaysUpdate: false)
        try await frame()
        XCTAssertEqual(renderer.frameCounter, before, "Clearing the override must restore offscreen skipping")
        XCTAssertEqual(crowd.avatars[0].springBoneQuality, .medium, "Omitted settings must be retained")
        crowd.updateAvatar(at: 0, alwaysUpdate: true)
        try await frame()
        XCTAssertEqual(model.nodes[head].rotation.angle, 5.0 / 60, accuracy: 0.0001)
        XCTAssertEqual(renderer.springBoneQuality, .medium)
    }

    func testRuntimePhysicsQualitySurvivesBackgroundAndFullTransitions() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let renderer = try await makeRenderer(device: device, sampleCount: 1)
        let crowd = VRMCrowdRenderer(avatars: [.init(renderer: renderer)], policy: .init(maxFullQualityAvatars: 0))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let t = try target(device: device, samples: 1)
        func frame() async throws {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth, commandBuffer: cb, renderPassDescriptor: t.pass)
            cb.commit()
            await cb.completed()
            XCTAssertNil(cb.error)
        }
        crowd.updateAvatar(at: 0, springBoneQuality: .high)
        try await frame()
        XCTAssertEqual(renderer.springBoneQuality, .low)
        XCTAssertEqual(crowd.avatars[0].springBoneQuality, .high)
        XCTAssertFalse(crowd.avatars[0].alwaysUpdate)
        crowd.policy = .full
        try await frame()
        XCTAssertEqual(renderer.springBoneQuality, .high, "Promotion must use the updated full-quality setting")
        crowd.updateAvatar(at: 0, springBoneQuality: .off)
        try await frame()
        XCTAssertEqual(renderer.springBoneQuality, .off)
        XCTAssertEqual(renderer.frameCounter, 3, "Updating settings must keep the renderer's frame state")
    }

    func testDrawAdvancesAfterSubmissionsStopWithAndWithoutAnExplicitTick() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let renderer = try await makeRenderer(device: device, sampleCount: 1)
        let crowd = VRMCrowdRenderer(avatars: [.init(renderer: renderer, player: makeHeadTurnPlayer())],
                                    policy: .full)
        let t = try target(device: device, samples: 1)
        let c = CrowdReactionController()
        crowd.reactions = c
        func draw(_ tick: UInt64?) async throws -> Int {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth,
                       commandBuffer: cb, renderPassDescriptor: t.pass, simulationTick: tick)
            cb.commit()
            await cb.completed()
            XCTAssertNil(cb.error)
            return crowd.animationUpdates
        }
        c.submit(contacts: [], tick: 20)
        let first = try await draw(nil)
        let secondEye = try await draw(20)
        let next = try await draw(21)
        let nextEye = try await draw(21)
        c.submit(contacts: [], tick: 22)
        let scripted = try await draw(nil)
        let automatic = try await draw(nil)
        XCTAssertEqual([first, secondEye, next, nextEye, scripted, automatic], [1, 0, 1, 0, 1, 1])
        XCTAssertEqual(c.time, 4.0 / 60, accuracy: 0.00001)
    }

    func testReactionRunsOncePerStereoTickIncludingPausedAndThrottledFrames() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let a = try await makeRenderer(device: device, sampleCount: 1)
        let b = try await makeRenderer(device: device, sampleCount: 1)
        let model = try XCTUnwrap(a.model)
        let source = try XCTUnwrap(model.humanoid?.getBoneNode(.leftUpperArm))
        let targetArm = try XCTUnwrap(model.humanoid?.getBoneNode(.rightUpperArm))
        model.nodeConstraints = [.init(targetNode: targetArm, constraint: .rotation(sourceNode: source, weight: 1))]
        let player = makeHeadTurnPlayer()
        let crowd = VRMCrowdRenderer(avatars: [.init(renderer: a, player: player), .init(renderer: b)],
                                    policy: .init(maxFullQualityAvatars: 0, backgroundAnimationFPS: 15))
        let t = try target(device: device, samples: 1)
        let c = CrowdReactionController()
        var events = 0, samples = 0
        c.onContact = { _ in events += 1 }
        c.reactionFor = { event in
            guard event.avatarID == 0 else { return .suppressGesture }
            var clip = AnimationClip(duration: 1)
            clip.addEulerTrack(bone: .leftUpperArm, axis: .z) { elapsed in
                samples += 1
                return 0.4 + elapsed
            }
            return .clip(clip, blendIn: 0)
        }
        crowd.reactions = c
        for tick in 0..<3 {
            if tick == 1 { player.pause() }
            c.submit(contacts: [.init(a: 0, b: 1, point: .zero, normalForA: .init(1, 0, 0),
                                       depth: 0.02, closingSpeed: 0)], tick: UInt64(tick))
            for eye in 0...1 {
                let cb = try XCTUnwrap(queue.makeCommandBuffer())
                crowd.draw(deltaTime: 1.0 / 60, to: t.color, depth: t.depth,
                           commandBuffer: cb, renderPassDescriptor: t.pass, simulationTick: UInt64(tick))
                cb.commit()
                await cb.completed()
                XCTAssertNil(cb.error)
                if eye == 1 || tick == 1 { XCTAssertEqual(crowd.animationUpdates, 0) }
                XCTAssertEqual(events, 2 * (tick + 1))
                XCTAssertEqual(samples, tick + 1)
                let arm = model.nodes[source]
                XCTAssertEqual(arm.rotation.angle, 0.4 + Float(tick) / 60, accuracy: 0.001)
                let expected = model.nodes[targetArm].initialRotation * arm.initialRotation.inverse * arm.rotation
                XCTAssertLessThan(simd_angle(expected.inverse * model.nodes[targetArm].rotation), 0.001)
            }
        }
        crowd.reactions = nil
        XCTAssertEqual(events, 8)
        XCTAssertEqual(model.nodes[source].rotation.vector, model.nodes[source].initialRotation.vector)
    }

    // MARK: - Helpers

    private func makeHeadTurnPlayer() -> AnimationPlayer {
        var clip = AnimationClip(duration: 10)
        clip.addEulerTrack(bone: .head, axis: .y) { $0 }
        let player = AnimationPlayer()
        player.load(clip)
        player.play()
        return player
    }

    private func makeRenderer(device: MTLDevice, sampleCount: Int) async throws -> VRMRenderer {
        let path = getTestVRM10ModelPath()
        try requireFixture(path, hint: "AvatarSample_A_1.0.vrm.glb")
        let model = try await VRMModel.load(from: URL(fileURLWithPath: path), device: device)
        var config = RendererConfig()
        config.colorPixelFormat = .rgba8Unorm
        config.sampleCount = sampleCount
        config.enableDepthPrepass = true
        config.strict = .fail
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.enableSpringBone = false
        renderer.springBoneQuality = .ultra
        renderer.performanceTracker = PerformanceTracker()
        renderer.viewMatrix = RenderTestSupport.makeLookAt(
            eye: SIMD3<Float>(0, 1, 4), center: SIMD3<Float>(0, 1, 0), up: SIMD3<Float>(0, 1, 0))
        renderer.projectionMatrix = makePerspectiveProjection(fovY: .pi / 3, aspectRatio: 1, nearZ: 0.01, farZ: 100)
        return renderer
    }

    private struct Target {
        let pass: MTLRenderPassDescriptor
        let color: MTLTexture
        let depth: MTLTexture
    }

    private func target(device: MTLDevice, samples: Int) throws -> Target {
        func texture(_ format: MTLPixelFormat, _ samples: Int) throws -> MTLTexture {
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: size, height: size, mipmapped: false)
            desc.sampleCount = samples
            desc.textureType = samples > 1 ? .type2DMultisample : .type2D
            desc.storageMode = .private
            desc.usage = .renderTarget
            return try XCTUnwrap(device.makeTexture(descriptor: desc))
        }
        let pass = MTLRenderPassDescriptor()
        let color = try texture(.rgba8Unorm, samples)
        let depth = try texture(.depth32Float, samples)
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.colorAttachments[0].storeAction = samples > 1 ? .multisampleResolve : .store
        if samples > 1 { pass.colorAttachments[0].resolveTexture = try texture(.rgba8Unorm, 1) }
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.clearDepth = 1
        pass.depthAttachment.storeAction = .dontCare
        return Target(pass: pass, color: color, depth: depth)
    }

    private func pixels(_ pass: MTLRenderPassDescriptor, device: MTLDevice, queue: MTLCommandQueue) throws -> [UInt8] {
        let color = try XCTUnwrap(pass.colorAttachments[0].resolveTexture ?? pass.colorAttachments[0].texture)
        let length = size * size * 4
        let buffer = try XCTUnwrap(device.makeBuffer(length: length, options: .storageModeShared))
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(cb.makeBlitCommandEncoder())
        blit.copy(from: color, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(),
                  sourceSize: MTLSize(width: size, height: size, depth: 1), to: buffer,
                  destinationOffset: 0, destinationBytesPerRow: size * 4, destinationBytesPerImage: length)
        blit.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: UInt8.self), count: length))
    }
}
