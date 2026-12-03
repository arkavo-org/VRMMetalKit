//
// Copyright 2025 Arkavo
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
@testable import GLTFMetalKit

final class GLTFShaderLibraryLoaderTests: XCTestCase {
    func testAllPlatformShaderSlicesAreBundled() throws {
        for sliceName in GLTFShaderLibraryLoader.allSliceNames {
            let url = GLTFShaderLibraryLoader.bundledSliceURL(named: sliceName)
            XCTAssertNotNil(url, "Missing bundled GLTFMetalKit shader slice: \(sliceName).metallib")
            if let url {
                let data = try Data(contentsOf: url)
                XCTAssertGreaterThan(data.count, 1024, "Shader slice \(sliceName).metallib looks unexpectedly small")
            }
        }
    }

    func testCurrentPlatformSliceResolves() {
        XCTAssertNotNil(GLTFShaderLibraryLoader.bundledSliceURL(named: GLTFShaderLibraryLoader.bundledLibraryName))
    }
}
