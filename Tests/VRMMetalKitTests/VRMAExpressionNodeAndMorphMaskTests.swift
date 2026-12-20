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

final class VRMAExpressionNodeAndMorphMaskTests: XCTestCase {

    // MARK: - Helpers

    private func makeModelWithJawBone() throws -> VRMModel {
        let nodesJSON: [[String: Any]] = [
            ["name": "root", "children": [1]],
            ["name": "hips", "children": [2], "translation": [0, 0.9, 0]],
            ["name": "head", "children": [3], "translation": [0, 0.5, 0]],
            ["name": "jaw", "translation": [0, -0.05, 0.04]],
        ]
        let docJSON: [String: Any] = ["asset": ["version": "2.0"], "nodes": nodesJSON]
        let gltfData = try JSONSerialization.data(withJSONObject: docJSON)
        let gltf = try JSONDecoder().decode(GLTFDocument.self, from: gltfData)

        let humanoid = VRMHumanoid()
        humanoid.humanBones = [
            .hips: VRMHumanoid.VRMHumanBone(node: 1),
            .head: VRMHumanoid.VRMHumanBone(node: 2),
            .jaw: VRMHumanoid.VRMHumanBone(node: 3),
        ]
        let model = VRMModel(
            specVersion: .v1_0,
            meta: VRMMeta(licenseUrl: "https://example.com/license"),
            humanoid: humanoid,
            gltf: gltf
        )
        let gltfNodes = gltf.nodes ?? []
        model.nodes = gltfNodes.enumerated().map { VRMNode(index: $0.offset, gltfNode: $0.element) }
        return model
    }

    private func writeFaceOnlyVRMAGLB(endWeight: Float = 0.9) throws -> URL {
        // Binary buffer:
        // [0..8):   times: [0.0, 1.0] (2 floats = 8 bytes)
        // [8..32):  expression translation: [(0.7, 0, 0), (endWeight, 0, 0)] (6 floats = 24 bytes)
        // [32..56): lookAt translation: [(0.2, 0.1, 1.0), (0.3, -0.1, 1.0)] (6 floats = 24 bytes)
        var bin = Data()
        func appendFloats(_ values: [Float]) {
            for var v in values {
                withUnsafeBytes(of: &v) { bin.append(contentsOf: $0) }
            }
        }
        appendFloats([0.0, 1.0])
        appendFloats([0.7, 0.0, 0.0, endWeight, 0.0, 0.0])
        appendFloats([0.2, 0.1, 1.0, 0.3, -0.1, 1.0])
        while bin.count % 4 != 0 { bin.append(0) }

        let exprNames = ["aa", "jawOpen", "jawForward", "jawLeft", "jawRight", "mouthSmileLeft", "tongueOut"]
        var nodes: [[String: Any]] = [["name": "root", "translation": [0, 0, 0], "rotation": [0, 0, 0, 1]]]
        for name in exprNames {
            nodes.append(["name": "Expression_\(name)", "translation": [0, 0, 0]])
        }
        let lookAtNodeIndex = nodes.count
        nodes.append(["name": "LookAt", "translation": [0, 0, 1]])

        var channels: [[String: Any]] = []
        var samplers: [[String: Any]] = []
        for idx in 1...exprNames.count {
            samplers.append(["input": 0, "output": 1, "interpolation": "LINEAR"])
            channels.append(["sampler": samplers.count - 1, "target": ["node": idx, "path": "translation"]])
        }
        samplers.append(["input": 0, "output": 2, "interpolation": "LINEAR"])
        channels.append(["sampler": samplers.count - 1, "target": ["node": lookAtNodeIndex, "path": "translation"]])

        let json: [String: Any] = [
            "asset": ["version": "2.0", "generator": "VRMAExpressionNodeAndMorphMaskTests"],
            "scene": 0,
            "scenes": [["nodes": [0]]],
            "nodes": nodes,
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [
                ["buffer": 0, "byteOffset": 0, "byteLength": 8],
                ["buffer": 0, "byteOffset": 8, "byteLength": 24],
                ["buffer": 0, "byteOffset": 32, "byteLength": 24],
            ],
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]],
                ["bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"],
            ],
            "animations": [["name": "FaceOnly", "channels": channels, "samplers": samplers]],
            "extensionsUsed": ["VRMC_vrm_animation"],
            "extensions": [
                "VRMC_vrm_animation": [
                    "specVersion": "1.0",
                    "humanoid": ["humanBones": [String: Any]()],
                    "expressions": [
                        "preset": ["aa": ["node": 1]],
                        "custom": [
                            "jawOpen": ["node": 2],
                            "jawForward": ["node": 3],
                            "jawLeft": ["node": 4],
                            "jawRight": ["node": 5],
                            "mouthSmileLeft": ["node": 6],
                            "tongueOut": ["node": 7],
                        ],
                    ],
                    "lookAt": ["node": lookAtNodeIndex],
                ]
            ],
        ]

        var jsonData = try JSONSerialization.data(withJSONObject: json)
        while jsonData.count % 4 != 0 { jsonData.append(0x20) }

        var glb = Data()
        func appendU32(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { glb.append(contentsOf: $0) }
        }
        let totalLength = UInt32(12 + 8 + jsonData.count + 8 + bin.count)
        appendU32(0x46546C67) // "glTF"
        appendU32(2)
        appendU32(totalLength)
        appendU32(UInt32(jsonData.count))
        appendU32(0x4E4F534A) // "JSON"
        glb.append(jsonData)
        appendU32(UInt32(bin.count))
        appendU32(0x004E4942) // "BIN\0"
        glb.append(bin)

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("face-only-jaw-test-\(UUID().uuidString).vrma")
        try glb.write(to: url)
        return url
    }

    // MARK: - VRMA Expression & LookAt Node Isolation

    func testFaceOnlyVRMAWithJawExpressionsDoesNotCreatePhantomJawJointTrack() throws {
        let model = try makeModelWithJawBone()
        let url = try writeFaceOnlyVRMAGLB()
        defer { try? FileManager.default.removeItem(at: url) }

        let clip = try VRMAnimationLoader.loadVRMA(from: url, model: model)

        XCTAssertTrue(
            clip.jointTracks.isEmpty,
            "Expression_jaw* and LookAt nodes must not match humanoid bones; got: \(clip.jointTracks.map(\.bone.rawValue))"
        )
        XCTAssertTrue(
            clip.nodeTracks.isEmpty,
            "VRMA expression and lookAt nodes must not leak into non-humanoid nodeTracks; got: \(clip.nodeTracks.map(\.nodeName))"
        )
        let jawTrack = clip.morphTracks.first { $0.key == "jawOpen" }
        let smileTrack = clip.morphTracks.first { $0.key == "mouthSmileLeft" }
        XCTAssertNotNil(jawTrack)
        XCTAssertNotNil(smileTrack)
        XCTAssertEqual(jawTrack?.sample(at: 0.0) ?? -1, 0.7, accuracy: 1e-4)
        XCTAssertEqual(jawTrack?.sample(at: 1.0) ?? -1, 0.9, accuracy: 1e-4)
        XCTAssertNotNil(clip.lookAtTargetSampler)
        let lookAt0 = clip.lookAtTargetSampler?(0.0) ?? .zero
        XCTAssertEqual(lookAt0.x, 0.2, accuracy: 1e-4)
        XCTAssertEqual(lookAt0.z, 1.0, accuracy: 1e-4)
    }

    @MainActor
    func testCrowdPlaybackForwardsTongueOutAndPresetThroughRelease() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let model = try makeModelWithJawBone()
        let url = try writeFaceOnlyVRMAGLB(endWeight: 0)
        defer { try? FileManager.default.removeItem(at: url) }
        let player = AnimationPlayer()
        player.isLooping = false
        player.load(try VRMAnimationLoader.loadVRMA(from: url, model: model))
        let renderer = VRMRenderer(device: device)
        let controller = try XCTUnwrap(renderer.expressionController)
        var tongue = VRMExpression(name: "tongueOut")
        tongue.morphTargetBinds = [VRMMorphTargetBind(node: 3, index: 64, weight: 1, meshIndex: 0)]
        controller.registerCustomExpression(tongue, name: "tongueOut")
        renderer.setExpression(.blink, weight: 0.25)
        let driver = CrowdMotionDriver(startSep: 1, holdSep: 1, approachStart: 0,
                                       approachEnd: 0.25, holdEnd: 0.75, partEnd: 1)
        let avatar = CrowdFrameStepper.Avatar(renderer: renderer, model: model, player: player, index: 0)
        let stepper = CrowdFrameStepper(avatars: [avatar], driver: driver, group: nil, fps: 2)

        stepper.step(frameTime: 0.5)
        XCTAssertEqual(controller.weight(for: .aa), 0.35, accuracy: 1e-5)
        XCTAssertEqual(controller.weightsForMesh(0, morphCount: 65)[64], 0.35, accuracy: 1e-5)
        XCTAssertNil(controller.weight(forCustom: "jawForward"))
        stepper.step(frameTime: 1)
        XCTAssertEqual(controller.weightsForMesh(0, morphCount: 65)[64], 0, accuracy: 1e-5)
        XCTAssertEqual(controller.weight(for: .aa), 0, accuracy: 1e-5)
        XCTAssertEqual(controller.weight(for: .blink), 0.25)
    }

    func testNonHipsTranslationOnlyCandidateIsDroppedWithoutBlockingFallbackRotation() throws {
        // Build a VRMA with two nodes matching `.head`:
        // node 0: mapped via VRMC_vrm_animation.humanoid (higher priority) with translation-only (spec-illegal for non-hips).
        // node 1: named "head" (lower heuristic priority) with a valid rotation track.
        var bin = Data()
        func appendFloats(_ vals: [Float]) -> (offset: Int, byteLength: Int) {
            while bin.count % 4 != 0 { bin.append(0) }
            let offset = bin.count
            for v in vals {
                var bits = v.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { bin.append(contentsOf: $0) }
            }
            return (offset, bin.count - offset)
        }
        let timeBuf = appendFloats([0.0, 1.0])
        let transBuf = appendFloats([0, 0, 0, 0, 1, 0])
        let rot = simd_quatf(angle: .pi / 4, axis: [0, 1, 0])
        let rotBuf = appendFloats([0, 0, 0, 1, rot.imag.x, rot.imag.y, rot.imag.z, rot.real])
        while bin.count % 4 != 0 { bin.append(0) }

        let jsonDict: [String: Any] = [
            "asset": ["version": "2.0"],
            "scene": 0,
            "scenes": [["nodes": [0, 1]]],
            "nodes": [
                ["name": "mapped_head_trans_only"],
                ["name": "head"],
            ],
            "buffers": [["byteLength": bin.count]],
            "bufferViews": [
                ["buffer": 0, "byteOffset": timeBuf.offset, "byteLength": timeBuf.byteLength],
                ["buffer": 0, "byteOffset": transBuf.offset, "byteLength": transBuf.byteLength],
                ["buffer": 0, "byteOffset": rotBuf.offset, "byteLength": rotBuf.byteLength],
            ],
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0.0], "max": [1.0]],
                ["bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC4"],
            ],
            "animations": [[
                "name": "fallback_head",
                "samplers": [
                    ["input": 0, "output": 1, "interpolation": "LINEAR"],
                    ["input": 0, "output": 2, "interpolation": "LINEAR"],
                ],
                "channels": [
                    ["sampler": 0, "target": ["node": 0, "path": "translation"]],
                    ["sampler": 1, "target": ["node": 1, "path": "rotation"]],
                ],
            ]],
            "extensions": [
                "VRMC_vrm_animation": [
                    "specVersion": "1.0",
                    "humanoid": ["humanBones": ["head": ["node": 0]]],
                ]
            ],
        ]
        var jsonData = try JSONSerialization.data(withJSONObject: jsonDict)
        while jsonData.count % 4 != 0 { jsonData.append(0x20) }
        var glb = Data()
        func u32(_ v: UInt32) { var le = v.littleEndian; withUnsafeBytes(of: &le) { glb.append(contentsOf: $0) } }
        u32(0x46546C67); u32(2); u32(UInt32(12 + 8 + jsonData.count + 8 + bin.count))
        u32(UInt32(jsonData.count)); u32(0x4E4F534A); glb.append(jsonData)
        u32(UInt32(bin.count)); u32(0x004E4942); glb.append(bin)

        let url = FileManager.default.temporaryDirectory.appendingPathComponent("empty-fallback-\(UUID().uuidString).vrma")
        try glb.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }

        let clip = try VRMAnimationLoader.loadVRMA(from: url, model: nil)
        let headTrack = try XCTUnwrap(clip.jointTracks.first { $0.bone == .head })
        XCTAssertNotNil(headTrack.rotationSampler, "fallback rotation candidate must not be blocked by empty higher-priority candidate")
        XCTAssertNil(headTrack.translationSampler)
    }

    // MARK: - Stream Non-Zero Mask, Cache, Clone & Chunked Multi-Pass Morph Compute

    func testPerStreamNonZeroMorphMaskAndStreamKeyedCache() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device not available")
        }

        // Simulate a separate-stream primitive with 11 targets: 0..8 zero deltas, 9..10 gaze deltas.
        let primitive = VRMPrimitive()
        primitive.vertexCount = 4
        let zeroDeltas = [SIMD3<Float>](repeating: .zero, count: 4)
        let irisDeltas = [SIMD3<Float>](repeating: SIMD3<Float>(0.008, 0, 0), count: 4)
        var targets: [VRMMorphTarget] = (0..<9).map { i in
            var t = VRMMorphTarget(name: "faceShape_\(i)")
            t.positionDeltas = zeroDeltas
            return t
        }
        for name in ["eyeLookOutLeft", "eyeLookInRight"] {
            var t = VRMMorphTarget(name: name)
            t.positionDeltas = irisDeltas
            targets.append(t)
        }
        primitive.morphTargets = targets
        primitive.createMorphTargetBuffers(device: device)

        let expectedMask = [false, false, false, false, false, false, false, false, false, true, true]
        XCTAssertEqual(primitive.nonZeroMorphMask, expectedMask)

        // Verify adoptGeometry propagates nonZeroMorphMask.
        let adopted = VRMPrimitive()
        adopted.adoptGeometry(from: primitive)
        XCTAssertEqual(adopted.nonZeroMorphMask, expectedMask)

        let morphSys = try VRMMorphTargetSystem(device: device)
        let streamKey = primitive.morphStreamID
        var weights: [Float] = [0.90, 0.85, 0.85, 0.75, 0.75, 0.70, 0.65, 0.65, 0.55, 0.45, 0.45]

        // Stream-less public API respects maxActiveMorphs cap (8) and masks zero-delta targets.
        let unmasked = morphSys.buildActiveSet(weights: weights)
        XCTAssertEqual(unmasked.count, VRMMorphTargetSystem.maxActiveMorphs)
        XCTAssertFalse(unmasked.contains { $0.index == 9 || $0.index == 10 })

        // Stream-keyed renderer path masks zero-delta targets and caches masked weights.
        let first = morphSys.buildActiveSet(weights: weights[...], nonZeroMask: primitive.nonZeroMorphMask, streamKey: streamKey, limit: nil)
        XCTAssertEqual(first.map(\.index), [9, 10])

        // Changing a masked-out face weight keeps the cached set intact.
        weights[0] = 0.12
        let cached = morphSys.buildActiveSet(weights: weights[...], nonZeroMask: primitive.nonZeroMorphMask, streamKey: streamKey, limit: nil)
        XCTAssertEqual(cached.map(\.index), [9, 10])
        XCTAssertEqual(cached[0].weight, 0.45, accuracy: 1e-5)

        // Changing an unmasked gaze weight rebuilds the active set.
        weights[10] = 0.80
        let rebuilt = morphSys.buildActiveSet(weights: weights[...], nonZeroMask: primitive.nonZeroMorphMask, streamKey: streamKey, limit: nil)
        XCTAssertEqual(rebuilt.map(\.index), [10, 9])
        XCTAssertEqual(rebuilt[0].weight, 0.80, accuracy: 1e-5)

        // Renderer stream helper applies primitive.nonZeroMorphMask and unlimited active set.
        let renderer = VRMRenderer(device: device)
        let rendererSet = renderer.buildActiveMorphsForStream(primitive: primitive, rawMeshWeights: weights)
        XCTAssertEqual(rendererSet.map(\.index), [10, 9])
    }

    func testChunkedMultiPassMorphDispatchAppliesAllTwelveMorphsOnSharedFaceEyeStream() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal device not available")
        }

        // Simulate a VRoid-style shared face+eye vertex stream where ALL 12 targets are non-zero:
        // targets 0..7 deform face vertex 0 (weights 0.90..0.55)
        // targets 8..11 deform eye vertex 1 (weights 0.40..0.25) — would be evicted under single-pass top-8.
        let vertexCount = 4
        let primitive = VRMPrimitive()
        primitive.vertexCount = vertexCount

        let basePositions: [SIMD3<Float>] = [
            SIMD3<Float>(1, 0, 0),
            SIMD3<Float>(0, 2, 0),
            SIMD3<Float>(0, 0, 3),
            SIMD3<Float>(1, 1, 1),
        ]
        guard let baseBuf = device.makeBuffer(
            bytes: basePositions,
            length: vertexCount * MemoryLayout<SIMD3<Float>>.stride,
            options: .storageModeShared
        ),
        let sparseOutBuf = device.makeBuffer(
            length: vertexCount * MemoryLayout<SIMD3<Float>>.stride,
            options: .storageModeShared
        ),
        let denseOutBuf = device.makeBuffer(
            length: vertexCount * MemoryLayout<SIMD3<Float>>.stride,
            options: .storageModeShared
        ) else {
            XCTFail("Failed to allocate Metal test buffers")
            return
        }

        var targets: [VRMMorphTarget] = []
        var denseDeltas: [SIMD3<Float>] = []
        for i in 0..<12 {
            var deltas = [SIMD3<Float>](repeating: .zero, count: vertexCount)
            if i < 8 {
                deltas[0] = SIMD3<Float>(0.1, 0, 0)
            } else {
                deltas[1] = SIMD3<Float>(0, 0.25, 0)
            }
            var t = VRMMorphTarget(name: i < 8 ? "face_\(i)" : "eyeGaze_\(i)")
            t.positionDeltas = deltas
            targets.append(t)
            denseDeltas.append(contentsOf: deltas)
        }
        primitive.morphTargets = targets
        primitive.createMorphTargetBuffers(device: device)
        XCTAssertEqual(primitive.nonZeroMorphMask, [Bool](repeating: true, count: 12))

        guard let deltaBlocks = primitive.morphPositionsSoA,
              let blockMap = primitive.morphBlockMapBuffer,
              let denseDeltaBuf = device.makeBuffer(
                bytes: denseDeltas,
                length: denseDeltas.count * MemoryLayout<SIMD3<Float>>.stride,
                options: .storageModeShared
              ) else {
            XCTFail("Morph buffers missing")
            return
        }

        let weights: [Float] = [0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.40, 0.35, 0.30, 0.25]
        let expectedFaceX: Float = 1.0 + weights[0..<8].reduce(0, +) * 0.1
        let expectedEyeY: Float = 2.0 + weights[8..<12].reduce(0, +) * 0.25

        let morphSys = try VRMMorphTargetSystem(device: device)
        let active = morphSys.buildActiveSet(
            weights: weights[...],
            nonZeroMask: primitive.nonZeroMorphMask,
            streamKey: primitive.morphStreamID,
            limit: nil
        )
        XCTAssertEqual(active.count, 12, "shared-stream active set must retain all 12 non-zero morphs for chunked dispatch")
        XCTAssertEqual(morphSys.getActiveCount(), 12)
        let activeBuf = try XCTUnwrap(morphSys.getActiveSetBuffer())
        XCTAssertGreaterThanOrEqual(
            activeBuf.length,
            12 * MemoryLayout<ActiveMorph>.stride,
            "getActiveSetBuffer() must grow to hold all getActiveCount() entries without OOB read"
        )
        let bufEntries = activeBuf.contents().bindMemory(to: ActiveMorph.self, capacity: 12)
        for i in 0..<12 {
            XCTAssertEqual(bufEntries[i].index, active[i].index)
            XCTAssertEqual(bufEntries[i].weight, active[i].weight, accuracy: 1e-6)
        }

        guard let cmdBuf = queue.makeCommandBuffer(),
              let enc = cmdBuf.makeComputeCommandEncoder() else {
            XCTFail("Failed to create command encoder")
            return
        }
        XCTAssertTrue(morphSys.applyMorphsBlockSparseCompute(
            encoder: enc,
            basePositions: baseBuf,
            deltaBlocks: deltaBlocks,
            blockMap: blockMap,
            blocksPerTarget: primitive.morphBlocksPerTarget,
            outputPositions: sparseOutBuf,
            vertexCount: vertexCount
        ))
        XCTAssertTrue(morphSys.applyMorphsCompute(
            encoder: enc,
            basePositions: baseBuf,
            deltaPositions: denseDeltaBuf,
            outputPositions: denseOutBuf,
            vertexCount: vertexCount,
            morphCount: 12
        ))
        enc.endEncoding()
        cmdBuf.commit()
        cmdBuf.waitUntilCompleted()

        let sparsePtr = sparseOutBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: vertexCount)
        XCTAssertEqual(sparsePtr[0].x, expectedFaceX, accuracy: 1e-4, "block-sparse pass 0 must accumulate face morphs 0..7")
        XCTAssertEqual(sparsePtr[1].y, expectedEyeY, accuracy: 1e-4, "block-sparse pass 1 must accumulate gaze morphs 8..11 without eviction")
        XCTAssertEqual(sparsePtr[2].z, 3.0, accuracy: 1e-5)

        let densePtr = denseOutBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: vertexCount)
        XCTAssertEqual(densePtr[0].x, expectedFaceX, accuracy: 1e-4, "dense SoA pass 0 must accumulate face morphs 0..7")
        XCTAssertEqual(densePtr[1].y, expectedEyeY, accuracy: 1e-4, "dense SoA pass 1 must accumulate gaze morphs 8..11 without eviction")
    }
}
