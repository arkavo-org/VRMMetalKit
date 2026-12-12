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

import Foundation
import GLTFCore
import Metal
import VRMAuthorKit
import VRMMetalKit

extension PreviewGLTFPackage {
    /// Builds the previewed model from memory, without PNG encoding or a file.
    func makeModel(device: MTLDevice) async throws -> VRMModel {
        let document = try JSONDecoder().decode(GLTFCore.GLTFDocument.self, from: jsonData)
        return try await VRMModel.load(
            document: document, binaryData: bin, device: device,
            options: VRMLoadingOptions(preloadedTextures: rawTexturesByIndex.mapValues {
                // Colour space, mip levels and alpha handling follow the document, as they
                // will when the exported file is loaded.
                .rgba8(data: $0.rgba8, width: $0.width, height: $0.height)
            }))
    }

    /// Names the recipe object behind every mesh primitive, for picking.
    var sourceMap: VRMSurfaceSourceMap {
        let materials = Dictionary(idMap.materials.map { ($1, $0) }, uniquingKeysWith: { first, _ in first })
        var entries: [VRMSurfaceSourceMap.Entry] = []
        for (mesh, object) in (json["meshes"]?.array ?? []).enumerated() {
            for (primitive, description) in (object["primitives"]?.array ?? []).enumerated() {
                guard let material = description["material"]?.int, let id = materials[Int(material)] else { continue }
                entries.append(.init(mesh: mesh, primitive: primitive, source: id))
            }
        }
        return VRMSurfaceSourceMap(entries: entries)
    }
}

/// One editor document with a live preview.
///
/// Recipes, undo and export stay in the host and VRMAuthorKit. VRMMetalKit gets built models
/// and small edits, each with a revision number the host chose.
final class PreviewDocument: Sendable {
    let compiler: AvatarCompileSession
    let session: VRMPreviewSession
    let viewport: VRMEditorViewport
    let renderer: VRMRenderer
    let device: MTLDevice

    init(recipe: Recipe, compiler: AvatarCompileSession, device: MTLDevice, config: RendererConfig) async throws {
        self.compiler = compiler
        self.device = device
        let package = try compiler.previewPackage(recipe)
        let model = try await package.makeModel(device: device)
        renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        viewport = try VRMEditorViewport(device: device, colorPixelFormat: config.colorPixelFormat)
        session = VRMPreviewSession(renderer: renderer, model: model, revision: 1, viewport: viewport)
        viewport.setSourceMap(package.sourceMap, for: model)
    }

    /// Applies a whole recipe. Call it from a background task after each edit; when several
    /// overlap, the newest revision wins whatever order they finish in.
    func apply(_ recipe: Recipe, revision: UInt64) async throws -> VRMPreviewOutcome {
        try await session.submit(revision: revision) { [compiler, device, viewport] in
            let package = try compiler.previewPackage(recipe)
            let model = try await package.makeModel(device: device)
            // Used if the model replaces the current one; a patch keeps the current map.
            viewport.setSourceMap(package.sourceMap, for: model)
            return model
        }
    }

    /// Applies one step of a colour drag without compiling anything. The next full recipe
    /// must contain the final value.
    func drag(material id: String, tint: SIMD4<Float>, in package: PreviewGLTFPackage, revision: UInt64) throws -> VRMPreviewOutcome {
        guard let index = package.idMap.materials[id] else { return .unchanged }
        return try session.update(revision: revision) { editor in
            editor.mutateMaterial(at: index) { $0.baseColorFactor = tint }
        }
    }
}
