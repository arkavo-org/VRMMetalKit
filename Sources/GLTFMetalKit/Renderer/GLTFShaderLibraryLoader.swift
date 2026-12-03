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

import Foundation
import Metal

/// Resolves the platform-specific bundled `.metallib` slice for `GLTFMetalKit`.
///
/// Five slices are shipped as package resources (built by `make gltf-shaders`):
/// - `GLTFMetalKitShaders.metallib` — macOS
/// - `GLTFMetalKitShaders_iOS.metallib` — iOS device
/// - `GLTFMetalKitShaders_iOSSimulator.metallib` — iOS Simulator
/// - `GLTFMetalKitShaders_visionOS.metallib` — visionOS device
/// - `GLTFMetalKitShaders_visionOSSimulator.metallib` — visionOS Simulator
enum GLTFShaderLibraryLoader {
    /// All five resource names (without extension) expected in the package resource bundle.
    static let allSliceNames: [String] = [
        "GLTFMetalKitShaders",
        "GLTFMetalKitShaders_iOS",
        "GLTFMetalKitShaders_iOSSimulator",
        "GLTFMetalKitShaders_visionOS",
        "GLTFMetalKitShaders_visionOSSimulator",
    ]

    /// The resource name (without extension) of the `.metallib` slice for the current build target.
    static var bundledLibraryName: String {
        #if os(iOS) && targetEnvironment(simulator)
        return "GLTFMetalKitShaders_iOSSimulator"
        #elseif os(iOS)
        return "GLTFMetalKitShaders_iOS"
        #elseif os(visionOS) && targetEnvironment(simulator)
        return "GLTFMetalKitShaders_visionOSSimulator"
        #elseif os(visionOS)
        return "GLTFMetalKitShaders_visionOS"
        #else
        return "GLTFMetalKitShaders"
        #endif
    }

    /// Returns the URL of a named `.metallib` slice inside the `GLTFMetalKit` resource bundle.
    static func bundledSliceURL(named name: String) -> URL? {
        GLTFMetalKit.bundle.url(forResource: name, withExtension: "metallib")
    }

    /// Loads the bundled shader library for the current platform from the package resource bundle.
    static func loadBundledLibrary(device: MTLDevice) throws -> MTLLibrary {
        guard let metallibURL = bundledSliceURL(named: bundledLibraryName) else {
            throw GLTFRendererError.missingShaderLibrary
        }
        return try device.makeLibrary(URL: metallibURL)
    }
}
