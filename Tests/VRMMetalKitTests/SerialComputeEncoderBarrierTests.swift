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

/// VMK#495: `memoryBarrier(scope:)` on a serial compute encoder is a no-op on hardware but
/// aborts under iOS Simulator Metal API Validation. Every compute encoder in the module is
/// serial, so the call must not appear anywhere in the module sources.
final class SerialComputeEncoderBarrierTests: XCTestCase {
    func testModuleSourcesNeverCallMemoryBarrierOnSerialEncoders() throws {
        let sourcesRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VRMMetalKit")
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(at: sourcesRoot, includingPropertiesForKeys: nil))

        var concurrentEncoders: [String] = []
        var barrierSites: [String] = []
        for case let url as URL in enumerator where url.pathExtension == "swift" {
            let text = try String(contentsOf: url, encoding: .utf8)
            for (lineNumber, line) in text.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                let code = line.split(separator: "//", maxSplits: 1, omittingEmptySubsequences: false).first ?? ""
                if code.contains("memoryBarrier(") {
                    barrierSites.append("\(url.lastPathComponent):\(lineNumber + 1)")
                }
                if code.contains("dispatchType: .concurrent") {
                    concurrentEncoders.append("\(url.lastPathComponent):\(lineNumber + 1)")
                }
            }
        }

        XCTAssertTrue(concurrentEncoders.isEmpty,
            "A concurrent compute encoder was introduced at \(concurrentEncoders); revisit this guard together with its barriers.")
        XCTAssertTrue(barrierSites.isEmpty,
            "memoryBarrier(scope:) on a serial compute encoder aborts under iOS Simulator API validation (VMK#495): \(barrierSites)")
    }
}
