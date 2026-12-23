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
@testable import GLTFMetalKit

/// glTF 2.0 requires the node hierarchy to be a set of strict trees. Files
/// that break this must be rejected without crashing or hanging the host.
final class GLTFNodeHierarchyTests: XCTestCase {

    // MARK: - Valid graphs

    func testLoadsValidTree() async throws {
        _ = try await load(nodes: [[1], []])
    }

    func testLoadsDeepChain() async throws {
        let depth = 200_000
        let asset = try await load(nodes: (0..<depth).map { $0 + 1 < depth ? [$0 + 1] : [] })
        XCTAssertEqual(asset.worldBounds.min, SIMD3<Float>(-1, -1, -1))
    }

    func testAnimatedDrawCallsWalkDeepChain() async throws {
        let depth = 200_000
        let asset = try await load(
            nodes: (0..<depth).map { $0 + 1 < depth ? [$0 + 1] : [] },
            extra: #","animations":[{"channels":[],"samplers":[]}]"#
        )
        XCTAssertEqual(asset.animations.count, 1)
        XCTAssertTrue(asset.drawCalls(animationIndex: 0, time: 0).isEmpty)
    }

    func testNodeMayBeSharedBetweenScenes() async throws {
        _ = try await load(nodes: [[1], []], scenes: [[0], [0, 1]])
    }

    // MARK: - Invalid graphs

    func testRejectsCycle() async throws {
        try await assertRejected(nodes: [[1], [0]], nodeIndex: 0)
    }

    func testRejectsSelfParent() async throws {
        try await assertRejected(nodes: [[0]], nodeIndex: 0)
    }

    func testRejectsNegativeChild() async throws {
        try await assertRejected(nodes: [[-1], []], nodeIndex: -1)
    }

    func testRejectsChildPastEnd() async throws {
        try await assertRejected(nodes: [[2], []], nodeIndex: 2)
    }

    func testRejectsNegativeRoot() async throws {
        try await assertRejected(nodes: [[]], scenes: [[-1]], nodeIndex: -1)
    }

    func testRejectsRootPastEnd() async throws {
        try await assertRejected(nodes: [[]], scenes: [[1]], nodeIndex: 1)
    }

    func testRejectsDuplicateRoot() async throws {
        try await assertRejected(nodes: [[]], scenes: [[0, 0]], nodeIndex: 0)
    }

    func testRejectsSharedChild() async throws {
        try await assertRejected(nodes: [[1, 2], [3], [3], []], nodeIndex: 3)
    }

    func testRejectsExponentialFanOut() async throws {
        let nodes = (0..<40).map { [$0 + 1, $0 + 1] } + [[]]
        try await assertRejected(nodes: nodes, nodeIndex: 40)
    }

    func testNegativeSceneIndexLoadsNothing() async throws {
        let asset = try await load(nodes: [[]], scene: -1)
        XCTAssertTrue(asset.drawCalls.isEmpty)
    }

    // MARK: - computeWorldMatrices

    func testComputeWorldMatricesPropagatesParents() throws {
        let document = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"""
        {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[
            {"translation":[1,0,0],"children":[1,2]},
            {"translation":[0,2,0]},
            {"translation":[0,0,3]}
        ]}
        """#.utf8))
        var matrices = [simd_float4x4](repeating: matrix_identity_float4x4, count: 3)
        GLTFSceneGraph.computeWorldMatrices(document: document, into: &matrices)
        XCTAssertEqual(matrices[0].columns.3, SIMD4<Float>(1, 0, 0, 1))
        XCTAssertEqual(matrices[1].columns.3, SIMD4<Float>(1, 2, 0, 1))
        XCTAssertEqual(matrices[2].columns.3, SIMD4<Float>(1, 0, 3, 1))
    }

    func testComputeWorldMatricesSkipsInvalidLinks() throws {
        let document = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"""
        {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[-1,0]}],"nodes":[
            {"translation":[1,0,0],"children":[1,-1,9]},
            {"translation":[0,2,0],"children":[0]}
        ]}
        """#.utf8))
        var matrices = [simd_float4x4](repeating: matrix_identity_float4x4, count: 2)
        GLTFSceneGraph.computeWorldMatrices(document: document, into: &matrices)
        XCTAssertEqual(matrices[0].columns.3, SIMD4<Float>(1, 0, 0, 1))
        XCTAssertEqual(matrices[1].columns.3, SIMD4<Float>(1, 2, 0, 1))
    }

    // MARK: - Helpers

    private func assertRejected(
        nodes: [[Int]],
        scenes: [[Int]] = [[0]],
        nodeIndex expected: Int,
        file: StaticString = #filePath,
        line: UInt = #line
    ) async throws {
        do {
            _ = try await load(nodes: nodes, scenes: scenes)
            XCTFail("Expected GLTFError.invalidNodeHierarchy", file: file, line: line)
        } catch let error as GLTFError {
            guard case .invalidNodeHierarchy(let nodeIndex, _, let filePath) = error else {
                return XCTFail("Expected invalidNodeHierarchy, got \(error)", file: file, line: line)
            }
            XCTAssertEqual(nodeIndex, expected, file: file, line: line)
            XCTAssertNotNil(filePath, file: file, line: line)
        }
    }

    private func load(
        nodes: [[Int]],
        scenes: [[Int]] = [[0]],
        scene: Int = 0,
        extra: String = ""
    ) async throws -> GLTFAsset {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available (CI without GPU)")
        }
        let nodeJSON = nodes.map { $0.isEmpty ? "{}" : "{\"children\":\($0)}" }.joined(separator: ",")
        let sceneJSON = scenes.map { "{\"nodes\":\($0)}" }.joined(separator: ",")
        let json = "{\"asset\":{\"version\":\"2.0\"},\"scene\":\(scene),\"scenes\":[\(sceneJSON)],\"nodes\":[\(nodeJSON)]\(extra)}"

        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("node-hierarchy-\(UUID().uuidString).glb")
        try Self.glb(json: json).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try await GLTFAssetLoader().load(from: url, device: device)
    }

    private static func glb(json: String) -> Data {
        var chunk = Data(json.utf8)
        while chunk.count % 4 != 0 { chunk.append(0x20) }
        var data = Data()
        for word in [0x46546C67, 2, UInt32(20 + chunk.count), UInt32(chunk.count), 0x4E4F534A] as [UInt32] {
            withUnsafeBytes(of: word.littleEndian) { data.append(contentsOf: $0) }
        }
        data.append(chunk)
        return data
    }
}
