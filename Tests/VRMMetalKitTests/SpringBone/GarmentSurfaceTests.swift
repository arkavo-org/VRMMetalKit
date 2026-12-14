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
import simd
import XCTest
@testable import VRMMetalKit

/// Read the same post-skinning stream used by depth, colour and outline passes.
/// A vertex or joint distance alone misses a hand crossing a triangle interior.
@MainActor
final class GarmentSurfaceTests: XCTestCase {
    typealias V = SIMD3<Float>

    struct Triangle {
        let a, b, c, lo, hi: V

        init(_ a: V, _ b: V, _ c: V) {
            self.a = a
            self.b = b
            self.c = c
            lo = min(a, min(b, c))
            hi = max(a, max(b, c))
        }

        // Two-sided Möller–Trumbore, restricted to the open segment.
        func crosses(_ p: V, _ q: V) -> Bool {
            let dir = q - p, u = b - a, v = c - a
            let h = cross(dir, v)
            let det = dot(u, h)
            guard abs(det) > 1e-12 else { return false }
            let r = p - a
            let x = dot(r, h) / det
            guard x >= 0, x <= 1 else { return false }
            let k = cross(r, u)
            let y = dot(dir, k) / det
            guard y >= 0, x + y <= 1 else { return false }
            let t = dot(v, k) / det
            return t > 0 && t < 1
        }

        static func crossings(_ cloth: [Triangle], _ body: [Triangle]) -> Int {
            let lo = body.reduce(V(repeating: .infinity)) { min($0, $1.lo) }
            let hi = body.reduce(V(repeating: -.infinity)) { max($0, $1.hi) }
            return cloth.count { triangle in
                !any(triangle.hi .< lo) && !any(triangle.lo .> hi)
                    && body.contains { triangle.intersects($0) }
            }
        }

        func intersects(_ other: Triangle) -> Bool {
            guard !any(hi .< other.lo), !any(lo .> other.hi) else { return false }
            return crosses(other.a, other.b) || crosses(other.b, other.c) || crosses(other.c, other.a)
                || other.crosses(a, b) || other.crosses(b, c) || other.crosses(c, a)
        }
    }

    struct Surface {
        let triangles: [SIMD3<Int>]

        init(_ primitives: [VRMPrimitive], where include: (Int) -> Bool) throws {
            var result: [SIMD3<Int>] = []
            for primitive in primitives {
                let buffer = try XCTUnwrap(primitive.indexBuffer)
                let base = buffer.contents().advanced(by: primitive.indexBufferOffset)
                func index(_ i: Int) -> Int {
                    primitive.indexType == .uint16
                        ? Int(base.load(fromByteOffset: i * 2, as: UInt16.self))
                        : Int(base.load(fromByteOffset: i * 4, as: UInt32.self))
                }
                for i in stride(from: 0, to: primitive.indexCount, by: 3) {
                    let a = index(i), b = index(i + 1), c = index(i + 2)
                    if include(a) || include(b) || include(c) { result.append(SIMD3(a, b, c)) }
                }
            }
            XCTAssertFalse(result.isEmpty)
            triangles = result
        }

        func deformed(_ buffer: MTLBuffer) -> [Triangle] {
            let floats = buffer.contents().assumingMemoryBound(to: Float.self)
            func position(_ i: Int) -> V {
                let p = floats + i * 6
                return V(p[0], p[1], p[2])
            }
            return triangles.map { Triangle(position($0.x), position($0.y), position($0.z)) }
        }
    }

    private func readback(_ renderer: VRMRenderer, _ model: VRMModel, _ cb: MTLCommandBuffer) throws -> MTLBuffer {
        let node = try XCTUnwrap(model.nodes.first { $0.mesh == 1 })
        let skin = model.skins[try XCTUnwrap(node.skin)]
        let key = VRMRenderer.PreSkinStreamKey(
            streamID: model.meshes[1].primitives[0].morphStreamID, skinID: ObjectIdentifier(skin))
        let stream = try XCTUnwrap(renderer.activePreSkinnedBuffers[key])
        let result = try XCTUnwrap(cb.device.makeBuffer(length: stream.length, options: .storageModeShared))
        let blit = try XCTUnwrap(cb.makeBlitCommandEncoder())
        blit.copy(from: stream, sourceOffset: 0, to: result, destinationOffset: 0, size: stream.length)
        blit.endEncoding()
        return result
    }

    func testRaisedThighsClearSkirtThroughJump() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let avatar = getTestModelPath("AvatarSample_U_1.0.vrm.glb")
        let motion = getTestModelPath("VRMA_Avatar_Mega_Pack/Action_Jump.vrma")
        try requireFixture(avatar, hint: "AvatarSample U")
        try requireFixture(motion, hint: "Action_Jump")
        let model = try await VRMModel.load(from: URL(fileURLWithPath: avatar), device: device,
                                             options: .init(augmentSpringBoneColliders: true))
        let player = AnimationPlayer()
        player.load(try VRMAnimationLoader.loadVRMA(from: URL(fileURLWithPath: motion), model: model))
        player.applyRootMotion = true
        player.isLooping = false
        player.update(deltaTime: 0, model: model)
        let renderer = VRMRenderer(device: device, config: .init(synchronousSpringBone: true))
        renderer.simulationDeltaTime = 1.0 / 60
        renderer.loadModel(model)
        renderer.enableSpringBone = true

        let parts = model.meshes[1].primitives
        let rest = parts[0].interleavedVertices()
        // U's inner and outer skirt share a POSITION stream with its body.
        // Include the waistband and spans between chains, down to the hem.
        let skirt = try Surface([parts[2], parts[3]]) { rest[$0].position.y < 1.08 }
        let legs = try Surface([parts[0]]) {
            let p = rest[$0].position
            return p.y > 0.52 && p.y < 0.92 && abs(p.x) < 0.20
        }
        for frame in 0..<300 {
            player.update(deltaTime: frame < 40 ? 0 : 1.0 / 60, model: model)
            model.updateNodeTransforms()
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: cb)
            if frame == 39 || frame == 299 {
                XCTAssertTrue(renderer.activePreSkinnedBuffers.isEmpty, "Leave the hanging drape untouched")
            }
            let sample = [75, 85, 116, 125, 161].contains(frame)
            let stream = sample ? try readback(renderer, model, cb) : nil
            cb.commit()
            while cb.status != .completed && cb.status != .error { await Task.yield() }
            if let error = cb.error { throw error }
            guard let stream else { continue }
            let thighs = legs.deformed(stream)
            let cloth = skirt.deformed(stream)
            let hits = Triangle.crossings(cloth, thighs)
            XCTAssertEqual(hits, 0, "frame \(frame) has \(hits) crossing triangles")
        }
    }

    /// Reproduce just the two interacting walkers. Keep the body-spacing
    /// response independent of the contact group, as in the full 18-way pass.
    private final class Walker {
        let model: VRMModel
        let renderer: VRMRenderer
        let player = AnimationPlayer()
        let slot: Int
        let spine: VRMNode
        let roots: [(VRMNode, V)]
        var shove = StaggerShoveSolver(params: .init(shoveGain: 1, velocityCap: 0.48))
        var bend = simd_quatf(angle: 0, axis: V(0, 1, 0))
        var speed: Float { 1.04 + 0.055 * sin(Float(slot) * 7.33) }

        @MainActor init(device: MTLDevice, slot: Int, avatar: String, clip: String) async throws {
            self.slot = slot
            model = try await VRMModel.load(from: URL(fileURLWithPath: avatar), device: device)
            spine = model.nodes[try XCTUnwrap(model.humanoid?.getBoneNode(.spine))]
            roots = model.nodes.filter { $0.parent == nil }.map { ($0, $0.translation) }
            renderer = VRMRenderer(device: device, config: .init(synchronousSpringBone: true, enableComputePreSkinning: true))
            player.load(try VRMAnimationLoader.loadVRMA(from: URL(fileURLWithPath: clip), model: model))
            player.play()
            player.speed = speed / 1.04
            player.seek(to: Float(slot) * 0.371)
            player.applyRootMotion = true
            player.update(deltaTime: 0, model: model)
            place(0, offset: .zero)
            model.updateNodeTransforms()
            renderer.simulationDeltaTime = 1.0 / 60
            renderer.loadModel(model)
            renderer.enableSpringBone = true
        }

        func position(_ time: Float) -> SIMD2<Float> {
            let sign: Float = slot.isMultiple(of: 2) ? 1 : -1
            let start = 0.87 + Float(slot / 6) * 1.16 + 0.21 * sin(Float(slot) * 73.87)
            let x = sign * (time * speed - start)
            let p = simd_clamp((abs(x) - 0.15) / 1.77, 0, 1)
            let width = 0.166 + 0.17 * p * p * (3 - 2 * p)
            let drift = 0.019 * sin(Float(slot) * 2.42 + time * 1.7)
            return SIMD2(x, Float(slot / 2 % 3 - 1) * 1.145 + sign * width + drift)
        }

        @discardableResult
        func place(_ time: Float, offset: SIMD2<Float>) -> simd_quatf {
            let tangent = position(time + 0.08) - position(time - 0.08)
            let rotation = simd_quatf(angle: atan2(tangent.x, tangent.y), axis: V(0, 1, 0))
            let p = position(time) + offset
            for (root, base) in roots {
                root.translation = base + V(p.x, 0, p.y)
                root.rotation = rotation
            }
            return rotation
        }

        @MainActor func pose(_ time: Float, relativeTo other: Walker) {
            let dt: Float = 1 / 60
            player.update(deltaTime: dt, model: model)
            let delta = position(time) - other.position(time)
            let depth = max(0, 0.496 - length(delta)) * 0.38
            let dir = normalize(SIMD2(delta.x * 0.4, delta.y))
            let offset = shove.update(depth: depth, pushDirXZ: dir, dt: dt)
            let rotation = place(time, offset: offset)
            let target = PosturalContactSolver.targetLean(
                depth: depth, pushDir: rotation.inverse.act(V(dir.x, 0, dir.y)), spineUp: V(0, 1, 0),
                params: .init(kGain: 2.45, maxLeanAngle: 0.22))
            bend = simd_slerp(bend, target, dt * 10)
            spine.rotation = bend * spine.rotation
            model.updateNodeTransforms()
        }
    }

    func testNeighborHandsClearSkinnedSleeves() async throws {
        try await crossing(slot: 11, neighbor: 10, avatar: "AvatarSample_A_1.0.vrm.glb", frames: 120...140)
        try await crossing(slot: 2, neighbor: 9, avatar: "AvatarSample_M_1.0.vrm", frames: 65...82)
    }

    private func crossing(slot: Int, neighbor: Int, avatar: String, frames: ClosedRange<Int>) async throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let u = getTestModelPath("AvatarSample_U_1.0.vrm.glb")
        let other = getTestModelPath(avatar)
        let clip = getTestModelPath("VRMA_Avatar_Mega_Pack/Locomotion_Walk.vrma")
        for path in [u, other, clip] { try requireFixture(path, hint: path) }
        let a = try await Walker(device: device, slot: slot, avatar: u, clip: clip)
        let b = try await Walker(device: device, slot: neighbor, avatar: other, clip: clip)
        let group = SpringBoneContactGroup()
        for walker in [a, b] { walker.renderer.joinContactGroup(group) }
        let system = try XCTUnwrap(a.renderer.springBoneComputeSystem)
        let elbow = a.model.nodes[try XCTUnwrap(a.model.humanoid?.getBoneNode(.leftLowerArm))]
        let skin = a.model.meshes[1].primitives[0]
        let rest = skin.interleavedVertices()
        let hand = try Surface([skin]) { rest[$0].position.x > 0.538 }
        let parts = b.model.meshes[1].primitives
        let clothing = try Surface((neighbor == 10 ? [1, 3] : [2, 4, 5, 6, 9]).map { parts[$0] }) { _ in true }
        for frame in 0...frames.upperBound {
            let time = Float(frame) / 60
            a.pose(time, relativeTo: b)
            b.pose(time, relativeTo: a)
            let initial = elbow.rotation
            if frame == (neighbor == 10 ? 129 : 75) {
                a.renderer.springBoneCollisionPolicy = .standard
                group.exchange()
                XCTAssertTrue(system.peerArmContacts.isEmpty)
                a.renderer.springBoneCollisionPolicy = .enhanced
                b.renderer.setContactResponseScale(0, in: group)
                group.exchange()
                XCTAssertTrue(system.peerArmContacts.isEmpty)
                b.renderer.setContactResponseScale(1, in: group)
                group.exchange()
                XCTAssertFalse(system.peerArmContacts.isEmpty)
                b.renderer.leaveContactGroup(group)
                group.exchange()
                XCTAssertTrue(system.peerArmContacts.isEmpty)
                b.renderer.joinContactGroup(group)
            }
            group.exchange()
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            a.renderer.advanceSimulation(commandBuffer: cb)
            b.renderer.advanceSimulation(commandBuffer: cb)
            XCTAssertEqual(elbow.rotation.vector, initial.vector)
            let hands = frames.contains(frame) ? try readback(a.renderer, a.model, cb) : nil
            let sleeves = frames.contains(frame) ? try readback(b.renderer, b.model, cb) : nil
            cb.commit()
            while cb.status != .completed && cb.status != .error { await Task.yield() }
            if let error = cb.error { throw error }
            guard let hands, let sleeves else { continue }
            let palm = hand.deformed(hands)
            let cloth = clothing.deformed(sleeves)
            let hits = Triangle.crossings(cloth, palm)
            XCTAssertEqual(hits, 0, "slot \(neighbor) frame \(frame) has \(hits) crossings")
        }
    }
}
