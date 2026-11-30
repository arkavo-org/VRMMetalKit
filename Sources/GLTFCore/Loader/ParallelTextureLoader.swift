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

//
//  ParallelTextureLoader.swift
//  VRMMetalKit
//
//  High-performance parallel texture loading with optimization support.
//

@preconcurrency import Foundation
@preconcurrency import Metal
@preconcurrency import MetalKit

/// Decodes and uploads many glTF textures to `MTLTexture` concurrently.
///
/// ## Discussion
/// Texture loading combines `CGImageSource` decode (PNG, JPEG, HEIC, and
/// other formats registered by ImageIO),
/// premultiplied-alpha-aware CPU-side blit, and a single
/// `MTLTexture.replace(...)` upload per image. The image-decode step is the
/// dominant cost; running it across a `TaskGroup` reduces wall-clock time
/// roughly linearly with core count.
///
/// Linear-vs-sRGB upload format is driven by the caller. Failure to flag a
/// linear texture (normal, metallic-roughness, occlusion, mask) produces
/// visibly wrong shading after a gamma curve is applied twice. For glTF
/// PBR pipelines, callers should pass *every* non-color slot (normal, MR,
/// occlusion) via ``loadTexturesParallel(indices:linearTextureIndices:progressCallback:)``;
/// the older ``loadTexturesParallel(indices:normalMapIndices:progressCallback:)``
/// is preserved for VRM/MToon callers but only covers normal maps.
///
/// The loader is `@unchecked Sendable`. Completion order is indeterminate;
/// the returned map is keyed by source texture index. A Metal device is required.
public final class ParallelTextureLoader: @unchecked Sendable {
    private let device: MTLDevice
    private let bufferLoader: BufferLoader
    private let document: GLTFDocument
    private let baseURL: URL?

    private let maxConcurrentLoads: Int

    /// When `true`, sRGB color textures are re-encoded as BC7 / ASTC 4x4 at load
    /// (``VRMLoadingOptimization/aggressiveTextureCompression``). Linear
    /// maps are never compressed.
    public var compressColorTextures: Bool = false

    /// Optional decode-time cap on texture width/height (e.g., 1024 or 2048 for iOS memory budgets).
    public var maxTextureDimension: Int? = nil

    public init(
        device: MTLDevice,
        bufferLoader: BufferLoader,
        document: GLTFDocument,
        baseURL: URL? = nil,
        maxConcurrentLoads: Int = 4
    ) {
        self.device = device
        self.bufferLoader = bufferLoader
        self.document = document
        self.baseURL = baseURL
        self.maxConcurrentLoads = max(1, maxConcurrentLoads)
    }

    /// Decodes and uploads the requested glTF textures in parallel (best-effort).
    ///
    /// VRM/MToon variant — only flags normal maps as linear. PBR consumers
    /// should use ``loadTexturesParallel(indices:linearTextureIndices:progressCallback:)``
    /// instead, which accepts the full set of linear-data slots
    /// (normal + metallic-roughness + occlusion).
    ///
    /// - Parameters:
    ///   - indices: Texture indices to load. Out-of-range indices are skipped silently.
    ///   - normalMapIndices: Indices that must be uploaded as linear (not sRGB). All indices not in this set default to sRGB.
    ///   - progressCallback: Invoked on the main actor as each texture completes. Receives `(loaded, total)`.
    /// - Returns: Map from glTF texture index to allocated `MTLTexture`. Failed loads are omitted.
    public func loadTexturesParallel(
        indices: [Int],
        normalMapIndices: Set<Int>,
        progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    ) async -> [Int: MTLTexture] {
        await loadTexturesParallel(
            indices: indices,
            linearTextureIndices: normalMapIndices,
            progressCallback: progressCallback
        )
    }

    /// Decodes and uploads the requested glTF textures in parallel with explicit
    /// per-texture color-space control (best-effort).
    ///
    /// Concurrency is bounded to `maxConcurrentLoads` using a rolling task window
    /// so peak decoded image memory stays proportional to the window size rather
    /// than the total texture count. Individual texture failures are omitted from
    /// the returned map; use ``loadTexturesParallelThrowing(indices:linearTextureIndices:progressCallback:)``
    /// for strict error propagation matching ``TextureLoader``.
    ///
    /// - Parameters:
    ///   - indices: Texture indices to load. Out-of-range indices are skipped silently.
    ///   - linearTextureIndices: Indices that must be uploaded as linear (`.rgba8Unorm`). Everything else defaults to sRGB (`.rgba8Unorm_srgb`).
    ///   - progressCallback: Invoked on the main actor as each texture completes. Receives `(loaded, total)`.
    /// - Returns: Map from glTF texture index to allocated `MTLTexture`. Failed loads are omitted.
    public func loadTexturesParallel(
        indices: [Int],
        linearTextureIndices: Set<Int>,
        progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    ) async -> [Int: MTLTexture] {
        let totalCount = indices.count
        var results: [Int: MTLTexture] = [:]
        var loaded = 0
        let concurrencyLimit = max(1, maxConcurrentLoads)

        await withTaskGroup(of: (Int, MTLTexture?).self) { group in
            let reporter = CoalescedProgressReporter(total: totalCount, callback: progressCallback)
            var nextIndex = 0

            while nextIndex < min(concurrencyLimit, totalCount) {
                let textureIndex = indices[nextIndex]
                nextIndex += 1
                let isLinear = linearTextureIndices.contains(textureIndex)
                group.addTask { [weak self] in
                    guard let self else { return (textureIndex, nil) }
                    let texture = try? await self.loadTexture(at: textureIndex, sRGB: !isLinear)
                    return (textureIndex, texture)
                }
            }

            for await (index, texture) in group {
                loaded += 1
                if let texture {
                    results[index] = texture
                }
                await reporter.reportIfNeeded(completed: loaded)

                if nextIndex < totalCount {
                    let textureIndex = indices[nextIndex]
                    nextIndex += 1
                    let isLinear = linearTextureIndices.contains(textureIndex)
                    group.addTask { [weak self] in
                        guard let self else { return (textureIndex, nil) }
                        let texture = try? await self.loadTexture(at: textureIndex, sRGB: !isLinear)
                        return (textureIndex, texture)
                    }
                }
            }
        }

        return results
    }

    /// Decodes and uploads the requested glTF textures in parallel, propagating
    /// the first decode, buffer, path, or cancellation error.
    ///
    /// Uses the same bounded rolling window (`maxConcurrentLoads`) as
    /// ``loadTexturesParallel(indices:linearTextureIndices:progressCallback:)``
    /// while preserving strict error semantics matching sequential ``TextureLoader``.
    private struct DeduplicatedTextureKey: Hashable, Sendable {
        let sourceIndex: Int
        let sRGB: Bool
        let mipmapped: Bool
        let alphaIsCoverage: Bool
    }

    public func loadTexturesParallelThrowing(
        indices: [Int],
        linearTextureIndices: Set<Int>,
        progressCallback: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws -> [Int: MTLTexture] {
        let totalCount = indices.count
        guard totalCount > 0 else { return [:] }

        // Deduplicate glTF texture slots that reference the exact same GLTFImage with identical upload flags.
        var leaderByKey: [DeduplicatedTextureKey: Int] = [:]
        var followersByLeader: [Int: [Int]] = [:]
        var uniqueIndices: [Int] = []
        uniqueIndices.reserveCapacity(totalCount)

        for textureIndex in indices {
            if let gltfTex = document.textures?[safe: textureIndex],
               let sourceIndex = gltfTex.source,
               sourceIndex >= 0 {
                let sRGB = !linearTextureIndices.contains(textureIndex)
                let sampler = gltfTex.sampler.flatMap { document.samplers?[safe: $0] }
                let mipmapped = TextureLoader.samplerRequestsMipmaps(sampler)
                let alphaIsCoverage = sRGB && TextureLoader.textureAlphaIsCoverage(textureIndex, in: document)
                let key = DeduplicatedTextureKey(
                    sourceIndex: sourceIndex,
                    sRGB: sRGB,
                    mipmapped: mipmapped,
                    alphaIsCoverage: alphaIsCoverage
                )
                if let existingLeader = leaderByKey[key] {
                    followersByLeader[existingLeader, default: []].append(textureIndex)
                    continue
                }
                leaderByKey[key] = textureIndex
            }
            uniqueIndices.append(textureIndex)
        }

        let uniqueCount = uniqueIndices.count
        var results: [Int: MTLTexture] = [:]
        results.reserveCapacity(totalCount)
        var completedTotal = 0
        let concurrencyLimit = max(1, maxConcurrentLoads)

        try await withThrowingTaskGroup(of: (Int, MTLTexture?).self) { group in
            let reporter = CoalescedProgressReporter(total: totalCount, callback: progressCallback)
            var nextIndex = 0

            while nextIndex < min(concurrencyLimit, uniqueCount) {
                try Task.checkCancellation()
                let textureIndex = uniqueIndices[nextIndex]
                nextIndex += 1
                let isLinear = linearTextureIndices.contains(textureIndex)
                group.addTask { [weak self] in
                    guard let self else { return (textureIndex, nil) }
                    let texture = try await self.loadTexture(at: textureIndex, sRGB: !isLinear)
                    return (textureIndex, texture)
                }
            }

            for try await (index, texture) in group {
                let followers = followersByLeader[index] ?? []
                completedTotal += 1 + followers.count
                if let texture {
                    results[index] = texture
                    for follower in followers {
                        results[follower] = texture
                    }
                }
                await reporter.reportIfNeeded(completed: completedTotal)

                if nextIndex < uniqueCount {
                    try Task.checkCancellation()
                    let textureIndex = uniqueIndices[nextIndex]
                    nextIndex += 1
                    let isLinear = linearTextureIndices.contains(textureIndex)
                    group.addTask { [weak self] in
                        guard let self else { return (textureIndex, nil) }
                        let texture = try await self.loadTexture(at: textureIndex, sRGB: !isLinear)
                        return (textureIndex, texture)
                    }
                }
            }
        }

        return results
    }

    private func loadTexture(at index: Int, sRGB: Bool = true) async throws -> MTLTexture? {
        guard let gltfTexture = document.textures?[safe: index],
              let sourceIndex = gltfTexture.source,
              let images = document.images,
              let image = images[safe: sourceIndex] else {
            return nil
        }

        let imageData: Data
        if let bufferViewIndex = image.bufferView {
            imageData = try loadImageFromBufferView(bufferViewIndex, textureIndex: index)
        } else if let uri = image.uri {
            if uri.hasPrefix("data:") {
                imageData = try loadImageFromDataURI(uri, textureIndex: index)
            } else {
                imageData = try loadImageFromExternalFile(uri, textureIndex: index)
            }
        } else {
            return nil
        }

        // Whether to build a mip chain is the sampler's call; whether alpha
        // weights it is the material's.
        let sampler = gltfTexture.sampler.flatMap { document.samplers?[safe: $0] }
        let mipmapped = TextureLoader.samplerRequestsMipmaps(sampler)
        let alphaIsCoverage = sRGB && TextureLoader.textureAlphaIsCoverage(index, in: document)

        return try await createTexture(from: imageData, textureIndex: index, sRGB: sRGB,
                                       mipmapped: mipmapped, alphaIsCoverage: alphaIsCoverage)
    }

    private func loadImageFromBufferView(_ bufferViewIndex: Int, textureIndex: Int) throws -> Data {
        guard let bufferView = document.bufferViews?[safe: bufferViewIndex],
              document.buffers?[safe: bufferView.buffer] != nil else {
            throw GLTFError.missingBuffer(
                bufferIndex: bufferViewIndex,
                requiredBy: "texture[\(textureIndex)] loading from bufferView",
                expectedSize: nil,
                filePath: baseURL?.path
            )
        }

        let bufferData = try bufferLoader.getBufferData(bufferIndex: bufferView.buffer)
        let offset = bufferView.byteOffset ?? 0
        let length = bufferView.byteLength

        guard offset >= 0, offset <= bufferData.count,
              length >= 0, length <= bufferData.count - offset else {
            throw GLTFError.missingBuffer(
                bufferIndex: bufferView.buffer,
                requiredBy: "texture[\(textureIndex)] bufferView[\(bufferViewIndex)] range validation (offset: \(offset), length: \(length), available: \(bufferData.count))",
                expectedSize: nil,
                filePath: baseURL?.path
            )
        }

        let start = bufferData.startIndex + offset
        return bufferData[start..<(start + length)]
    }
    
    private func loadImageFromDataURI(_ uri: String, textureIndex: Int) throws -> Data {
        guard let commaIndex = uri.firstIndex(of: ",") else {
            throw GLTFError.invalidImageData(
                textureIndex: textureIndex,
                reason: "Data URI missing comma separator",
                filePath: baseURL?.path
            )
        }
        
        let base64String = String(uri[uri.index(after: commaIndex)...])
        guard let data = Data(base64Encoded: base64String) else {
            throw GLTFError.invalidImageData(
                textureIndex: textureIndex,
                reason: "Failed to decode base64 data",
                filePath: baseURL?.path
            )
        }
        
        return data
    }
    
    private func loadImageFromExternalFile(_ uri: String, textureIndex: Int) throws -> Data {
        guard let baseURL = baseURL else {
            throw GLTFError.missingTexture(
                textureIndex: textureIndex,
                materialName: nil,
                uri: uri,
                filePath: nil
            )
        }
        
        let fileURL = uri.hasPrefix("/") ? URL(fileURLWithPath: uri) : baseURL.appendingPathComponent(uri)
        
        let basePath = baseURL.standardized.resolvingSymlinksInPath().path
        let filePath = fileURL.standardized.resolvingSymlinksInPath().path
        let directoryPrefix = basePath.hasSuffix("/") ? basePath : basePath + "/"
        guard filePath.hasPrefix(directoryPrefix) else {
            throw GLTFError.invalidPath(
                path: uri,
                reason: "Path resolves outside base directory",
                filePath: baseURL.path
            )
        }
        
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            throw GLTFError.missingTexture(
                textureIndex: textureIndex,
                materialName: nil,
                uri: uri,
                filePath: baseURL.path
            )
        }
        
        return try Data(contentsOf: fileURL)
    }
    
    private func createTexture(from imageData: Data, textureIndex: Int, sRGB: Bool, mipmapped: Bool, alphaIsCoverage: Bool) async throws -> MTLTexture? {
        guard let cgImage = TextureUploader.decodeImage(from: imageData, maxDimension: maxTextureDimension) else {
            throw GLTFError.invalidImageData(
                textureIndex: textureIndex,
                reason: "Failed to decode image data",
                filePath: baseURL?.path
            )
        }
        
        let pixelFormat: MTLPixelFormat = sRGB ? .rgba8Unorm_srgb : .rgba8Unorm

        // Decodes straight-alpha (the pipelines blend with straight-alpha
        // factors); the sampler decides whether a mip chain is built and the
        // material's use of the texture whether alpha weights it. See
        // TextureUploader / TextureMipUploader.
        return TextureUploader.makeTexture(
            cgImage: cgImage,
            pixelFormat: pixelFormat,
            device: device,
            mipmapped: mipmapped,
            alphaIsCoverage: alphaIsCoverage,
            blockCompress: compressColorTextures && sRGB
        )
    }
}

