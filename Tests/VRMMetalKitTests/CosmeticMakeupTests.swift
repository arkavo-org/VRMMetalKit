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
import CoreGraphics
import ImageIO
import Metal
import UniformTypeIdentifiers
import simd
@testable import VRMMetalKit

@MainActor
final class CosmeticMakeupTests: XCTestCase {
    private var device: MTLDevice!

    override func setUp() async throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal not available")
        }
        self.device = device
    }

    // MARK: - Helpers

    private func makeSolidTexture(
        width: Int = 16,
        height: Int = 16,
        rgba: (UInt8, UInt8, UInt8, UInt8),
        pixelFormat: MTLPixelFormat = .rgba8Unorm_srgb,
        name: String = "solid"
    ) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        let tex = try XCTUnwrap(device.makeTexture(descriptor: desc))
        tex.label = name
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            pixels[i * 4 + 0] = rgba.0
            pixels[i * 4 + 1] = rgba.1
            pixels[i * 4 + 2] = rgba.2
            pixels[i * 4 + 3] = rgba.3
        }
        tex.replace(
            region: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes: &pixels,
            bytesPerRow: width * 4
        )
        return tex
    }

    private func readPixel(_ texture: MTLTexture, x: Int, y: Int, mipLevel: Int = 0) -> (r: UInt8, g: UInt8, b: UInt8, a: UInt8) {
        var px: [UInt8] = [0, 0, 0, 0]
        texture.getBytes(&px, bytesPerRow: 4, from: MTLRegionMake2D(x, y, 1, 1), mipmapLevel: mipLevel)
        return (px[0], px[1], px[2], px[3])
    }

    private func makeInMemoryPNG(width: Int, height: Int, rgba: (UInt8, UInt8, UInt8, UInt8)) throws -> Data {
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            // Premultiply for CGContext
            let a = Float(rgba.3) / 255.0
            pixels[i * 4 + 0] = UInt8((Float(rgba.0) * a).rounded())
            pixels[i * 4 + 1] = UInt8((Float(rgba.1) * a).rounded())
            pixels[i * 4 + 2] = UInt8((Float(rgba.2) * a).rounded())
            pixels[i * 4 + 3] = rgba.3
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue)
        let cgImage: CGImage = try pixels.withUnsafeMutableBytes { ptr in
            let ctx = try XCTUnwrap(CGContext(
                data: ptr.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: colorSpace,
                bitmapInfo: bitmapInfo.rawValue
            ))
            return try XCTUnwrap(ctx.makeImage())
        }
        let data = NSMutableData()
        let dest = try XCTUnwrap(CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(dest, cgImage, nil)
        XCTAssertTrue(CGImageDestinationFinalize(dest))
        return data as Data
    }

    private func makeQuadModel(material: VRMMaterial) throws -> VRMModel {
        let verts: [VRMVertex] = [
            VRMVertex(position: [-0.8, -0.8, 0], normal: [0, 0, 1], texCoord: [0, 1], color: [1, 1, 1, 1]),
            VRMVertex(position: [ 0.8, -0.8, 0], normal: [0, 0, 1], texCoord: [1, 1], color: [1, 1, 1, 1]),
            VRMVertex(position: [ 0.8,  0.8, 0], normal: [0, 0, 1], texCoord: [1, 0], color: [1, 1, 1, 1]),
            VRMVertex(position: [-0.8,  0.8, 0], normal: [0, 0, 1], texCoord: [0, 0], color: [1, 1, 1, 1]),
        ]
        let indices: [UInt16] = [0, 1, 2, 0, 2, 3]
        let prim = VRMPrimitive()
        prim.materialIndex = 0
        prim.hasNormals = true
        prim.hasTexCoords = true
        prim.hasColors = true
        prim.localMin = [-0.8, -0.8, 0]
        prim.localMax = [ 0.8,  0.8, 0]
        prim.uploadVertices(verts, device: device)
        prim.indexCount = indices.count
        prim.indexType = .uint16
        prim.indexBuffer = indices.withUnsafeBytes {
            device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
        }
        let mesh = VRMMesh(name: "FaceQuad")
        mesh.primitives = [prim]
        let node = VRMNode(index: 0, name: "FaceNode", mesh: 0)
        node.updateWorldTransform()

        let gltf = try JSONDecoder().decode(GLTFDocument.self, from: Data(#"{"asset":{"version":"2.0"}}"#.utf8))
        let model = VRMModel(specVersion: .v1_0, meta: VRMMeta(licenseUrl: ""), humanoid: nil, gltf: gltf)
        model.device = device
        model.materials = [material]
        model.meshes = [mesh]
        model.nodes = [node]
        model.finalizeModelLocalBounds()
        return model
    }

    private func renderOffscreen(
        renderer: VRMRenderer,
        size: Int = 64,
        clearColor: MTLClearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
    ) throws -> [UInt8] {
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: size, height: size, mipmapped: false
        )
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared
        let colorTex = try XCTUnwrap(device.makeTexture(descriptor: colorDesc))

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: size, height: size, mipmapped: false
        )
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private
        let depthTex = try XCTUnwrap(device.makeTexture(descriptor: depthDesc))

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = colorTex
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = clearColor
        rpd.depthAttachment.texture = depthTex
        rpd.depthAttachment.loadAction = .clear
        rpd.depthAttachment.storeAction = .dontCare
        rpd.depthAttachment.clearDepth = 1.0

        renderer.viewMatrix = RenderTestSupport.makeLookAt(eye: [0, 0, 2.5], center: [0, 0, 0], up: [0, 1, 0])
        renderer.projectionMatrix = renderer.makeProjectionMatrix(aspectRatio: 1.0)

        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        renderer.drawOffscreen(to: colorTex, depth: depthTex, commandBuffer: cb, renderPassDescriptor: rpd)
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)

        var rgba = [UInt8](repeating: 0, count: size * size * 4)
        colorTex.getBytes(&rgba, bytesPerRow: size * 4, from: MTLRegionMake2D(0, 0, size, size), mipmapLevel: 0)
        return rgba
    }

    // MARK: - 1. Zero-Disk In-Memory PNG Decoding

    func testInMemoryPNGDecodingAndErrorHandling() throws {
        let png = try makeInMemoryPNG(width: 8, height: 8, rgba: (200, 100, 50, 128))
        let tex = try VRMTextureLayerStack.makeTexture(from: png, device: device, sRGB: true, label: "lips_png")
        XCTAssertEqual(tex.width, 8)
        XCTAssertEqual(tex.height, 8)
        XCTAssertEqual(tex.pixelFormat, .rgba8Unorm_srgb)

        let px = readPixel(tex, x: 4, y: 4)
        XCTAssertEqual(Int(px.r), 200, accuracy: 3)
        XCTAssertEqual(Int(px.g), 100, accuracy: 3)
        XCTAssertEqual(Int(px.b), 50, accuracy: 3)
        XCTAssertEqual(Int(px.a), 128, accuracy: 2)

        XCTAssertThrowsError(try VRMTextureLayerStack.makeTexture(from: Data("not-a-png".utf8), device: device)) { error in
            guard case VRMCosmeticError.imageDecodingFailed = error else {
                return XCTFail("Expected imageDecodingFailed, got \(error)")
            }
            XCTAssertNotNil(error.localizedDescription)
        }
    }

    // MARK: - 2. All 6 Blend Modes + Out-of-Rect UV Clipping

    func testAllSixBlendModes() throws {
        let stack = try VRMTextureLayerStack(device: device)
        let base = try makeSolidTexture(width: 16, height: 16, rgba: (128, 128, 128, 255), pixelFormat: .rgba8Unorm)
        let redHalf = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm)
        let midGray = try makeSolidTexture(width: 16, height: 16, rgba: (128, 128, 128, 255), pixelFormat: .rgba8Unorm)

        // normal (opacity 0.5): mix(0.5, 1.0, 0.5) = 0.75 -> ~191, green -> 64
        stack.layers = [VRMTextureLayer(texture: redHalf, blendMode: .normal, opacity: 0.5)]
        let normOut = try stack.composite(baseTexture: base, sRGB: false).color
        let pNorm = readPixel(normOut, x: 8, y: 8)
        XCTAssertEqual(Int(pNorm.r), 191, accuracy: 3)
        XCTAssertEqual(Int(pNorm.g), 64, accuracy: 3)

        // multiply: 0.5 * (1, 0, 0) = (0.5, 0, 0)
        stack.layers = [VRMTextureLayer(texture: redHalf, blendMode: .multiply, opacity: 1.0)]
        let mulOut = try stack.composite(baseTexture: base, sRGB: false).color
        let pMul = readPixel(mulOut, x: 8, y: 8)
        XCTAssertEqual(Int(pMul.r), 128, accuracy: 3)
        XCTAssertLessThan(pMul.g, 5)

        // screen: 1 - (1 - 0.5) * (1 - 0.5) = 0.75 -> ~191
        stack.layers = [VRMTextureLayer(texture: midGray, blendMode: .screen, opacity: 1.0)]
        let scrOut = try stack.composite(baseTexture: base, sRGB: false).color
        let pScr = readPixel(scrOut, x: 8, y: 8)
        XCTAssertEqual(Int(pScr.r), 191, accuracy: 3)

        // overlay: base 0.5 >= 0.5 -> 1 - 2*(0.5)*(0.5) = 0.5 -> ~128; on bright base (200/255) -> brighter
        let brightBase = try makeSolidTexture(width: 16, height: 16, rgba: (200, 200, 200, 255), pixelFormat: .rgba8Unorm)
        stack.layers = [VRMTextureLayer(texture: redHalf, blendMode: .overlay, opacity: 1.0)]
        let ovOut = try stack.composite(baseTexture: brightBase, sRGB: false).color
        let pOv = readPixel(ovOut, x: 8, y: 8)
        XCTAssertGreaterThan(pOv.r, 240)
        XCTAssertLessThan(pOv.g, 160)

        // additive: 0.5 + 0.5 * 0.5 = 0.75 -> ~191
        stack.layers = [VRMTextureLayer(texture: midGray, blendMode: .additive, opacity: 0.5)]
        let addOut = try stack.composite(baseTexture: base, sRGB: false).color
        let pAdd = readPixel(addOut, x: 8, y: 8)
        XCTAssertEqual(Int(pAdd.r), 191, accuracy: 3)

        // eraseAlpha: opacity 1.0 -> alpha becomes 0, RGB preserved
        stack.layers = [VRMTextureLayer(texture: redHalf, blendMode: .eraseAlpha, opacity: 1.0)]
        let eraseOut = try stack.composite(baseTexture: base, sRGB: false).color
        let pErase = readPixel(eraseOut, x: 8, y: 8)
        XCTAssertEqual(pErase.a, 0)
        XCTAssertEqual(Int(pErase.r), 128, accuracy: 3)
    }

    func testStrictUVRectClippingLeavesOutsidePixelsUntouched() throws {
        let stack = try VRMTextureLayerStack(device: device, faceLandmarks: .vroidDefault)
        let base = try makeSolidTexture(width: 64, height: 64, rgba: (40, 80, 200, 255), pixelFormat: .rgba8Unorm)
        let lipsDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 20, 60, 255), pixelFormat: .rgba8Unorm)

        stack.layers = [
            VRMTextureLayer(name: "lips", texture: lipsDecal, blendMode: .normal, opacity: 1.0, landmarkRegion: .lips)
        ]
        let out = try stack.composite(baseTexture: base, sRGB: false).color

        // Inside vroidDefault.lips (u in [0.42, 0.58], v in [0.72, 0.80]) -> (32, 49)
        let inside = readPixel(out, x: 32, y: 49)
        XCTAssertGreaterThan(inside.r, 240)
        XCTAssertLessThan(inside.b, 80)

        // Outside lips (corner 2, 2) -> untouched base blue
        let outside = readPixel(out, x: 2, y: 2)
        XCTAssertEqual(Int(outside.r), 40, accuracy: 2)
        XCTAssertEqual(Int(outside.g), 80, accuracy: 2)
        XCTAssertEqual(Int(outside.b), 200, accuracy: 2)
    }

    // MARK: - 3. Complete Mipmaps, BC7/sRGB Sampling & Typed Format Errors (#485 §2)

    func testCompleteMipmapChainAndUnsupportedFormatRejection() throws {
        let stack = try VRMTextureLayerStack(device: device)
        let base = try makeSolidTexture(width: 64, height: 64, rgba: (100, 150, 200, 255), pixelFormat: .rgba8Unorm_srgb)
        let decal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        stack.layers = [VRMTextureLayer(texture: decal, blendMode: .normal, opacity: 1.0)]

        let out = try stack.composite(baseTexture: base, sRGB: true).color
        // 64 -> 7 mip levels (64, 32, 16, 8, 4, 2, 1)
        XCTAssertEqual(out.mipmapLevelCount, 7)
        XCTAssertEqual(out.pixelFormat, .rgba8Unorm_srgb)
        let mipTop = readPixel(out, x: 0, y: 0, mipLevel: 6)
        XCTAssertGreaterThan(mipTop.r, 230, "Lowest 1x1 mip level must be generated, not blank")

        // Unsupported pixel format (.r32Uint) must throw typed error, NEVER substitute a flat fallback
        let badDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Uint, width: 8, height: 8, mipmapped: false)
        badDesc.usage = [.shaderRead]
        badDesc.storageMode = .shared
        let badTex = try XCTUnwrap(device.makeTexture(descriptor: badDesc))
        XCTAssertThrowsError(try stack.composite(baseTexture: badTex, sRGB: true)) { error in
            guard case VRMCosmeticError.unsupportedPixelFormat(let fmt, _) = error else {
                return XCTFail("Expected unsupportedPixelFormat, got \(error)")
            }
            XCTAssertEqual(fmt, .r32Uint)
        }
    }

    #if os(macOS)
    func testBC7SRGBCompressedBaseTextureSamplesCleanly() throws {
        // Allocate a valid 4x4 BC7 sRGB block (16 bytes) and verify hardware sampling works.
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bc7_rgbaUnorm_srgb,
            width: 4,
            height: 4,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        guard let bc7Tex = device.makeTexture(descriptor: desc) else {
            throw XCTSkip("Device does not support BC7 textures")
        }
        // BC7 Mode 6 solid white block (bit 6 = 1 -> 0x40, endpoints = max)
        var block: [UInt8] = [0x40, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                              0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00]
        bc7Tex.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, withBytes: &block, bytesPerRow: 16)

        let stack = try VRMTextureLayerStack(device: device)
        let tintLayer = try makeSolidTexture(width: 4, height: 4, rgba: (0, 255, 0, 128), pixelFormat: .rgba8Unorm_srgb)
        stack.layers = [VRMTextureLayer(texture: tintLayer, blendMode: .normal, opacity: 1.0)]
        let out = try stack.composite(baseTexture: bc7Tex, sRGB: true).color
        XCTAssertEqual(out.width, 4)
        XCTAssertEqual(out.mipmapLevelCount, 3)
        let px = readPixel(out, x: 2, y: 2)
        XCTAssertGreaterThan(px.g, 180)
    }
    #endif

    // MARK: - 4. Linked shadeMultiplyTexture Sync & Clean Restore (#485 §1)

    func testLinkedShadeMultiplyTextureSyncAndRestore() throws {
        let origMTL = try makeSolidTexture(width: 16, height: 16, rgba: (200, 200, 200, 255))
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255))

        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(texture: redDecal)])

        // Case A: Same VRMTexture wrapper shared by baseColorTexture and shadeMultiplyTexture
        let sharedWrapper = VRMTexture(name: "face_atlas", mtlTexture: origMTL)
        let matA = VRMMaterial(from: gltfMat, textures: [])
        matA.baseColorTexture = sharedWrapper
        matA.mtoon = VRMMToonMaterial()
        matA.mtoon?.shadeMultiplyTexture = sharedWrapper
        let modelA = try makeQuadModel(material: matA)

        let revBefore = modelA.materialRevision
        try stack.apply(to: matA, slot: .baseColor, in: modelA)
        XCTAssertEqual(modelA.materialRevision, revBefore + 1)
        XCTAssertTrue(matA.baseColorTexture?.mtlTexture === matA.mtoon?.shadeMultiplyTexture?.mtlTexture)
        XCTAssertFalse(matA.baseColorTexture?.mtlTexture === origMTL)

        stack.clear(from: matA, slot: .baseColor, in: modelA)
        XCTAssertTrue(matA.baseColorTexture?.mtlTexture === origMTL)
        XCTAssertTrue(matA.mtoon?.shadeMultiplyTexture?.mtlTexture === origMTL)

        // Case B: Distinct VRMTexture wrappers referencing the same original MTLTexture
        let baseWrapperB = VRMTexture(name: "base", mtlTexture: origMTL)
        let shadeWrapperB = VRMTexture(name: "shade", mtlTexture: origMTL)
        let matB = VRMMaterial(from: gltfMat, textures: [])
        matB.baseColorTexture = baseWrapperB
        matB.mtoon = VRMMToonMaterial()
        matB.mtoon?.shadeMultiplyTexture = shadeWrapperB

        try stack.apply(to: matB, slot: .baseColor)
        XCTAssertTrue(matB.baseColorTexture?.mtlTexture === matB.mtoon?.shadeMultiplyTexture?.mtlTexture,
                      "Distinct wrappers sharing the original MTLTexture must both sync so shadeUsesBaseColor stays active")
        stack.clear(from: matB, slot: .baseColor)
        XCTAssertTrue(matB.baseColorTexture?.mtlTexture === origMTL)
        XCTAssertTrue(matB.mtoon?.shadeMultiplyTexture?.mtlTexture === origMTL)

        // Case C: Unlinked distinct shade texture is left untouched
        let separateShadeMTL = try makeSolidTexture(width: 16, height: 16, rgba: (50, 50, 255, 255))
        let matC = VRMMaterial(from: gltfMat, textures: [])
        matC.baseColorTexture = VRMTexture(name: "base", mtlTexture: origMTL)
        matC.mtoon = VRMMToonMaterial()
        matC.mtoon?.shadeMultiplyTexture = VRMTexture(name: "separateShade", mtlTexture: separateShadeMTL)

        try stack.apply(to: matC, slot: .baseColor)
        XCTAssertTrue(matC.mtoon?.shadeMultiplyTexture?.mtlTexture === separateShadeMTL)
    }

    // MARK: - 5. ARKAVO_vrm_cosmetics 0.1 Landmarks (#485 §6)

    func testFaceLandmarksExtensionAndExtrasParsingAndVRoidDefault() throws {
        // vroidDefault covers every region with valid UV rects and native-anime-v1 face materials
        for region in VRMFaceLandmarkRegion.allCases {
            XCTAssertNotNil(VRMFaceLandmarks.vroidDefault.rect(for: region), "Missing vroidDefault rect for \(region)")
        }
        XCTAssertTrue(VRMFaceLandmarks.vroidDefault.faceMaterialNames.contains("Face_00_SKIN"))
        XCTAssertTrue(VRMFaceLandmarks.vroidDefault.faceMaterialNames.contains("EyeIris_00"))

        // Parse from glTF root extension ARKAVO_vrm_cosmetics 0.1
        let extJSON = """
        {
          "asset": { "version": "2.0" },
          "extensions": {
            "ARKAVO_vrm_cosmetics": {
              "schemaVersion": "0.1",
              "faceMaterialNames": ["Face_00_SKIN", "Eyeline_00"],
              "faceLandmarks": {
                "lips": { "minU": 0.41, "minV": 0.65, "maxU": 0.59, "maxV": 0.75 },
                "leftEye": [0.51, 0.43, 0.69, 0.53]
              }
            }
          }
        }
        """
        let docExt = try JSONDecoder().decode(GLTFDocument.self, from: Data(extJSON.utf8))
        let parsedExt = try XCTUnwrap(VRMFaceLandmarks.parse(from: docExt))
        XCTAssertEqual(parsedExt.schemaVersion, "0.1")
        XCTAssertEqual(parsedExt.faceMaterialNames, ["Face_00_SKIN", "Eyeline_00"])
        XCTAssertEqual(parsedExt.rect(for: .lips)?.minU ?? 0, 0.41, accuracy: 1e-5)
        XCTAssertEqual(parsedExt.rect(for: .leftEye)?.maxV ?? 0, 0.53, accuracy: 1e-5)

        // Fallback to extras.vrmFaceLandmarks
        let extrasJSON = """
        {
          "asset": { "version": "2.0" },
          "extras": {
            "vrmFaceLandmarks": {
              "lips": { "minU": 0.35, "minV": 0.60, "maxU": 0.65, "maxV": 0.72 }
            }
          }
        }
        """
        let docExtras = try JSONDecoder().decode(GLTFDocument.self, from: Data(extrasJSON.utf8))
        let parsedExtras = try XCTUnwrap(VRMFaceLandmarks.parse(from: docExtras))
        XCTAssertEqual(parsedExtras.rect(for: .lips)?.minU ?? 0, 0.35, accuracy: 1e-5)
    }

    // MARK: - 6. Per-Pixel Finish Map in MToonShader.metal (texture(9) + fc_hasFinishMapTexture)

    func testPerPixelFinishMapRendersLocalizedSpecularOnlyOnPaintedRegion() throws {
        // Dark matte face base so specular highlight pops clearly on the painted right half
        let baseMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 80, 255))
        let decalMTL = try makeSolidTexture(width: 16, height: 16, rgba: (60, 60, 80, 255))

        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let mat = VRMMaterial(from: gltfMat, textures: [])
        mat.baseColorTexture = VRMTexture(name: "face", mtlTexture: baseMTL)
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeColorFactor = [0.2, 0.2, 0.2]
        mat.mtoon?.outlineWidthMode = .none
        let model = try makeQuadModel(material: mat)

        // Place a metallic glossy finish strictly on the right half (u in [0.55, 0.95], v in [0.1, 0.9])
        let customLandmarks = VRMFaceLandmarks(regions: [
            .lips: VRMUVRect(minU: 0.55, minV: 0.10, maxU: 0.95, maxV: 0.90)
        ])
        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [
                VRMTextureLayer(
                    name: "gloss_patch",
                    texture: decalMTL,
                    blendMode: .normal,
                    opacity: 1.0,
                    finish: VRMFinishOverride(metallic: 0.95, roughness: 0.15),
                    landmarkRegion: .lips
                )
            ],
            faceLandmarks: customLandmarks
        )
        try stack.apply(to: mat, slot: .baseColor, in: model)
        XCTAssertNotNil(mat.metallicRoughnessTexture?.mtlTexture)

        // Notice config.enableMaterialFinish is FALSE — per-pixel finish map activates automatically!
        var cfg = RendererConfig()
        cfg.colorPixelFormat = .rgba8Unorm
        cfg.enableMaterialFinish = false
        let renderer = VRMRenderer(device: device, config: cfg)
        renderer.loadModelWithoutWarmup(model)
        // Front light along -Z matches view direction from +Z -> peak NdotH = 1.0 on the quad!
        renderer.setLight(0, direction: [0, 0, -1], color: [1, 1, 1], intensity: 2.0)
        renderer.disableLight(1)
        renderer.disableLight(2)
        renderer.setAmbientColor([0, 0, 0])

        let rgba = try renderOffscreen(renderer: renderer, size: 64)
        // Left half of quad (x=22, y=32): matte unpainted skin (B=0 in finish map)
        let leftIdx = (32 * 64 + 22) * 4
        let leftLuma = Int(rgba[leftIdx]) + Int(rgba[leftIdx + 1]) + Int(rgba[leftIdx + 2])
        // Right half of quad (x=42, y=32): painted glossy metallic region (B=0.95, G=0.15)
        let rightIdx = (32 * 64 + 42) * 4
        let rightLuma = Int(rgba[rightIdx]) + Int(rgba[rightIdx + 1]) + Int(rgba[rightIdx + 2])

        XCTAssertGreaterThan(rightLuma, leftLuma + 40,
            "Painted finish region (luma=\(rightLuma)) must produce specular highlight over matte region (luma=\(leftLuma))")

        // Clearing restores original matte state (no finish map)
        stack.clear(from: mat, slot: .baseColor, in: model)
        XCTAssertNil(mat.metallicRoughnessTexture)
        let clearedRGBA = try renderOffscreen(renderer: renderer, size: 64)
        let clearedRightLuma = Int(clearedRGBA[rightIdx]) + Int(clearedRGBA[rightIdx + 1]) + Int(clearedRGBA[rightIdx + 2])
        XCTAssertEqual(clearedRightLuma, leftLuma, accuracy: 5, "Clearing stack must restore uniform matte appearance")
    }

    // MARK: - 7. Body MASK + .eraseAlpha Cutout Rendering

    func testEraseAlphaCreatesPixelExactMaskCutout() throws {
        let baseMTL = try makeSolidTexture(width: 32, height: 32, rgba: (255, 220, 200, 255))
        let holeMTL = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 255, 255))

        let gltfMat = try JSONDecoder().decode(
            GLTFMaterial.self,
            from: Data(#"{"name":"Body_00_SKIN","alphaMode":"MASK","alphaCutoff":0.5}"#.utf8)
        )
        let mat = VRMMaterial(from: gltfMat, textures: [])
        mat.baseColorTexture = VRMTexture(name: "body", mtlTexture: baseMTL)
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.outlineWidthMode = .none
        let model = try makeQuadModel(material: mat)

        // Cut a centered hole in the body texture using .eraseAlpha
        let centerRect = VRMFaceLandmarks(regions: [
            .nose: VRMUVRect(minU: 0.35, minV: 0.35, maxU: 0.65, maxV: 0.65)
        ])
        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [VRMTextureLayer(texture: holeMTL, blendMode: .eraseAlpha, opacity: 1.0, landmarkRegion: .nose)],
            faceLandmarks: centerRect
        )
        try stack.apply(to: mat, slot: .baseColor, in: model)

        var cfg = RendererConfig()
        cfg.colorPixelFormat = .rgba8Unorm
        let renderer = VRMRenderer(device: device, config: cfg)
        renderer.loadModelWithoutWarmup(model)
        renderer.setLight(0, direction: [0, 0, -1], color: [1, 1, 1], intensity: 1.0)
        renderer.disableLight(1)
        renderer.disableLight(2)
        renderer.setAmbientColor([1, 1, 1])

        // Bright green background shows through the erased center cutout!
        let rgba = try renderOffscreen(
            renderer: renderer,
            size: 64,
            clearColor: MTLClearColor(red: 0, green: 1, blue: 0, alpha: 1)
        )
        let centerIdx = (32 * 64 + 32) * 4
        XCTAssertLessThan(rgba[centerIdx], 20, "Center cutout must discard and reveal green clear color")
        XCTAssertGreaterThan(rgba[centerIdx + 1], 240)

        // Uncut body pixel outside the hole (x=18, y=32) stays warm skin tone (high red)
        let edgeIdx = (32 * 64 + 18) * 4
        XCTAssertGreaterThan(rgba[edgeIdx], 180)
    }

    // MARK: - 8. PR Review Regressions (Finish Gating, Per-Binding Pools, Authored MR Factor Preservation)

    func testAuthoredMetallicRoughnessTextureRespectsEnableMaterialFinishFlag() throws {
        let baseMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 60, 255))
        // Authored glTF MR texture with full metallic (B=255) and low roughness (G=38)
        let authoredMR = try makeSolidTexture(width: 32, height: 32, rgba: (0, 38, 255, 255), pixelFormat: .rgba8Unorm)

        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"AuthoredPBR"}"#.utf8))
        let mat = VRMMaterial(from: gltfMat, textures: [])
        mat.baseColorTexture = VRMTexture(name: "base", mtlTexture: baseMTL)
        mat.metallicRoughnessTexture = VRMTexture(name: "authored_mr", mtlTexture: authoredMR)
        mat.metallicFactor = 1.0
        mat.roughnessFactor = 1.0
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeColorFactor = [0.2, 0.2, 0.2]
        mat.mtoon?.outlineWidthMode = .none
        XCTAssertFalse(mat.hasCosmeticFinishMap)

        let model = try makeQuadModel(material: mat)

        // With enableMaterialFinish == false, authored MR texture MUST NOT produce MToon specular
        var offCfg = RendererConfig()
        offCfg.colorPixelFormat = .rgba8Unorm
        offCfg.enableMaterialFinish = false
        let offRenderer = VRMRenderer(device: device, config: offCfg)
        offRenderer.loadModelWithoutWarmup(model)
        offRenderer.setLight(0, direction: [0, 0, -1], color: [1, 1, 1], intensity: 2.0)
        offRenderer.disableLight(1)
        offRenderer.disableLight(2)
        offRenderer.setAmbientColor([0, 0, 0])
        let offRGBA = try renderOffscreen(renderer: offRenderer, size: 64)

        // Compare against identical material without any MR texture
        let plainMat = VRMMaterial(from: gltfMat, textures: [])
        plainMat.baseColorTexture = VRMTexture(name: "base", mtlTexture: baseMTL)
        plainMat.mtoon = VRMMToonMaterial()
        plainMat.mtoon?.shadeColorFactor = [0.2, 0.2, 0.2]
        plainMat.mtoon?.outlineWidthMode = .none
        let plainModel = try makeQuadModel(material: plainMat)
        offRenderer.loadModelWithoutWarmup(plainModel)
        let plainRGBA = try renderOffscreen(renderer: offRenderer, size: 64)

        let centerIdx = (32 * 64 + 32) * 4
        let offLuma = Int(offRGBA[centerIdx]) + Int(offRGBA[centerIdx + 1]) + Int(offRGBA[centerIdx + 2])
        let plainLuma = Int(plainRGBA[centerIdx]) + Int(plainRGBA[centerIdx + 1]) + Int(plainRGBA[centerIdx + 2])
        XCTAssertEqual(offLuma, plainLuma, accuracy: 2,
            "Authored metallicRoughnessTexture must stay inactive when enableMaterialFinish is false")

        // Opting in via enableMaterialFinish == true activates the authored MR finish
        var onCfg = RendererConfig()
        onCfg.colorPixelFormat = .rgba8Unorm
        onCfg.enableMaterialFinish = true
        let onRenderer = VRMRenderer(device: device, config: onCfg)
        onRenderer.loadModelWithoutWarmup(model)
        onRenderer.setLight(0, direction: [0, 0, -1], color: [1, 1, 1], intensity: 2.0)
        onRenderer.disableLight(1)
        onRenderer.disableLight(2)
        onRenderer.setAmbientColor([0, 0, 0])
        let onRGBA = try renderOffscreen(renderer: onRenderer, size: 64)
        let onLuma = Int(onRGBA[centerIdx]) + Int(onRGBA[centerIdx + 1]) + Int(onRGBA[centerIdx + 2])
        XCTAssertGreaterThan(onLuma, offLuma + 40,
            "Enabling enableMaterialFinish must activate authored metallicRoughnessTexture specular")
    }

    func testSharedLayerStackAcrossThreeMaterialsNeverAliasesBoundTextures() throws {
        let baseA = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255))
        let baseB = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255))
        let baseC = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255))
        let subtleDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 255, 32))

        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Mat"}"#.utf8))
        let matA = VRMMaterial(from: gltfMat, textures: [])
        matA.baseColorTexture = VRMTexture(name: "A", mtlTexture: baseA)
        let matB = VRMMaterial(from: gltfMat, textures: [])
        matB.baseColorTexture = VRMTexture(name: "B", mtlTexture: baseB)
        let matC = VRMMaterial(from: gltfMat, textures: [])
        matC.baseColorTexture = VRMTexture(name: "C", mtlTexture: baseC)

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [
                VRMTextureLayer(
                    texture: subtleDecal,
                    blendMode: .normal,
                    opacity: 0.1,
                    finish: VRMFinishOverride(metallic: 0.8, roughness: 0.2)
                )
            ]
        )

        try stack.apply(to: matA)
        try stack.apply(to: matB)
        try stack.apply(to: matC)

        let texA = try XCTUnwrap(matA.baseColorTexture?.mtlTexture)
        let texB = try XCTUnwrap(matB.baseColorTexture?.mtlTexture)
        let texC = try XCTUnwrap(matC.baseColorTexture?.mtlTexture)
        XCTAssertFalse(texA === texB)
        XCTAssertFalse(texA === texC)
        XCTAssertFalse(texB === texC)

        let finA = try XCTUnwrap(matA.metallicRoughnessTexture?.mtlTexture)
        let finB = try XCTUnwrap(matB.metallicRoughnessTexture?.mtlTexture)
        let finC = try XCTUnwrap(matC.metallicRoughnessTexture?.mtlTexture)
        XCTAssertFalse(finA === finB)
        XCTAssertFalse(finA === finC)
        XCTAssertFalse(finB === finC)

        // Material A must still contain its red pixels after applying to B and C
        let pxA = readPixel(texA, x: 8, y: 8)
        let pxB = readPixel(texB, x: 8, y: 8)
        let pxC = readPixel(texC, x: 8, y: 8)
        XCTAssertGreaterThan(pxA.r, 230)
        XCTAssertLessThan(pxA.b, 80)
        XCTAssertGreaterThan(pxB.g, 230)
        XCTAssertLessThan(pxB.r, 80)
        XCTAssertGreaterThan(pxC.b, 230)
        XCTAssertLessThan(pxC.r, 80)
    }

    func testFinishLayerPreservesAuthoredMetallicRoughnessFactorsOnUnpaintedPixels() throws {
        let baseMTL = try makeSolidTexture(width: 32, height: 32, rgba: (80, 80, 80, 255))
        // Authored MR texture has B=255 (1.0) and G=204 (0.8), but material authored metallicFactor = 0.0, roughnessFactor = 0.5.
        let authoredMR = try makeSolidTexture(width: 32, height: 32, rgba: (0, 204, 255, 255), pixelFormat: .rgba8Unorm)
        let decalMTL = try makeSolidTexture(width: 16, height: 16, rgba: (80, 80, 80, 255))

        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_MR"}"#.utf8))
        let mat = VRMMaterial(from: gltfMat, textures: [])
        mat.baseColorTexture = VRMTexture(name: "face", mtlTexture: baseMTL)
        mat.metallicRoughnessTexture = VRMTexture(name: "authored_mr", mtlTexture: authoredMR)
        mat.metallicFactor = 0.0
        mat.roughnessFactor = 0.5
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeColorFactor = [0.2, 0.2, 0.2]
        mat.mtoon?.outlineWidthMode = .none

        let landmarks = VRMFaceLandmarks(regions: [
            .lips: VRMUVRect(minU: 0.55, minV: 0.10, maxU: 0.95, maxV: 0.90)
        ])
        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [
                VRMTextureLayer(
                    name: "lip_gloss",
                    texture: decalMTL,
                    blendMode: .normal,
                    opacity: 1.0,
                    finish: VRMFinishOverride(metallic: 0.9, roughness: 0.15),
                    landmarkRegion: .lips
                )
            ],
            faceLandmarks: landmarks
        )

        try stack.apply(to: mat, preserveAuthoredFinish: true)
        XCTAssertTrue(mat.hasCosmeticFinishMap)
        let finishTex = try XCTUnwrap(mat.metallicRoughnessTexture?.mtlTexture)

        // Unpainted left region (u = 0.25 -> x = 8): must preserve G ≈ 0.8 * 0.5 = 0.40 (~102) and B == 1.0 * 0.0 = 0
        let unpainted = readPixel(finishTex, x: 8, y: 16)
        XCTAssertEqual(unpainted.b, 0, accuracy: 2, "Unpainted region must preserve authored metallicFactor=0")
        XCTAssertEqual(unpainted.g, 102, accuracy: 4, "Unpainted region must preserve authored roughnessFactor * mr.g")

        // Painted right region (u = 0.75 -> x = 24): reflects cosmetic finish override (metallic=0.9 -> ~230, roughness=0.15 -> ~38)
        let painted = readPixel(finishTex, x: 24, y: 16)
        XCTAssertEqual(painted.b, 230, accuracy: 4)
        XCTAssertEqual(painted.g, 38, accuracy: 4)

        // Clearing restores original MR texture, factors, and clears hasCosmeticFinishMap
        stack.clear(from: mat)
        XCTAssertFalse(mat.hasCosmeticFinishMap)
        XCTAssertEqual(mat.metallicFactor, 0.0, accuracy: 1e-6)
        XCTAssertEqual(mat.roughnessFactor, 0.5, accuracy: 1e-6)
        XCTAssertTrue(mat.metallicRoughnessTexture?.mtlTexture === authoredMR)
    }

    func testFinishLayerOnVRoidDefaultMetallicOneKeepsUnpaintedFaceMatteByDefault() throws {
        let baseMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 60, 255))
        let decalMTL = try makeSolidTexture(width: 16, height: 16, rgba: (60, 60, 60, 255))

        // VRoid/UniVRM exports routinely leave metallicFactor = 1.0 on face/skin materials.
        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"F00_000_00_Face_00_SKIN"}"#.utf8))
        let mat = VRMMaterial(from: gltfMat, textures: [])
        mat.baseColorTexture = VRMTexture(name: "face", mtlTexture: baseMTL)
        mat.metallicFactor = 1.0
        mat.roughnessFactor = 0.5
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeColorFactor = [0.2, 0.2, 0.2]
        mat.mtoon?.outlineWidthMode = .none

        let landmarks = VRMFaceLandmarks(regions: [
            .lips: VRMUVRect(minU: 0.55, minV: 0.10, maxU: 0.95, maxV: 0.90)
        ])
        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [
                VRMTextureLayer(
                    name: "lip_gloss",
                    texture: decalMTL,
                    blendMode: .normal,
                    opacity: 1.0,
                    finish: VRMFinishOverride(metallic: 0.95, roughness: 0.15),
                    landmarkRegion: .lips
                )
            ],
            faceLandmarks: landmarks
        )

        // Default apply (preserveAuthoredFinish == false) must seed unpainted face matte (B=0, G=255)
        try stack.apply(to: mat)
        let finishTex = try XCTUnwrap(mat.metallicRoughnessTexture?.mtlTexture)
        let unpainted = readPixel(finishTex, x: 8, y: 16)
        XCTAssertEqual(unpainted.b, 0, accuracy: 2, "VRoid default metallicFactor=1.0 must NOT bake metallic into unpainted face")
        XCTAssertEqual(unpainted.g, 255, accuracy: 2, "Unpainted face must stay matte (roughness=1.0) by default")

        let painted = readPixel(finishTex, x: 24, y: 16)
        XCTAssertEqual(painted.b, 242, accuracy: 4)
        XCTAssertEqual(painted.g, 38, accuracy: 4)

        // Clearing still restores original authored factors
        stack.clear(from: mat)
        XCTAssertEqual(mat.metallicFactor, 1.0, accuracy: 1e-6)
        XCTAssertEqual(mat.roughnessFactor, 0.5, accuracy: 1e-6)
    }

    // MARK: - 9. Face Region Vertical Orientation (+v/-v) & Multi-Material Routing (#162, #163)

    private func makeTopHalfTexture(
        width: Int = 16,
        height: Int = 16,
        topRGBA: (UInt8, UInt8, UInt8, UInt8),
        bottomRGBA: (UInt8, UInt8, UInt8, UInt8) = (0, 0, 0, 0),
        pixelFormat: MTLPixelFormat = .rgba8Unorm,
        name: String = "topHalf"
    ) throws -> MTLTexture {
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: pixelFormat,
            width: width,
            height: height,
            mipmapped: false
        )
        desc.usage = [.shaderRead]
        desc.storageMode = .shared
        let tex = try XCTUnwrap(device.makeTexture(descriptor: desc))
        tex.label = name
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            let c = (y < height / 2) ? topRGBA : bottomRGBA
            for x in 0..<width {
                let idx = (y * width + x) * 4
                pixels[idx + 0] = c.0
                pixels[idx + 1] = c.1
                pixels[idx + 2] = c.2
                pixels[idx + 3] = c.3
            }
        }
        tex.replace(
            region: MTLRegionMake2D(0, 0, width, height),
            mipmapLevel: 0,
            withBytes: &pixels,
            bytesPerRow: width * 4
        )
        return tex
    }

    func testFaceLandmarksMaterialAndUpParsing() throws {
        // Verify Swift/Metal uniform struct strides match 16-byte aligned Metal definitions
        XCTAssertEqual(VRMTextureLayerStack.cosmeticLayerParamsStride, 96)
        XCTAssertEqual(VRMTextureLayerStack.cosmeticFusedStackParamsStride, 448)

        // vroidDefault preserves nil material & nil up (effectiveUp == .negV)
        for region in VRMFaceLandmarkRegion.allCases {
            let rect = try XCTUnwrap(VRMFaceLandmarks.vroidDefault.rect(for: region))
            XCTAssertNil(rect.material)
            XCTAssertNil(rect.up)
            XCTAssertEqual(rect.effectiveUp, .negV)
            XCTAssertEqual(VRMFaceLandmarks.vroidDefault.materialName(for: region), "Face_00_SKIN")
        }

        let extJSON = """
        {
          "asset": { "version": "2.0" },
          "extensions": {
            "ARKAVO_vrm_cosmetics": {
              "schemaVersion": "0.1",
              "faceMaterialNames": ["Face_00_SKIN", "FaceMouth_00"],
              "regions": {
                "lips": { "minU": 0.10, "minV": 0.20, "maxU": 0.90, "maxV": 0.80, "material": "FaceMouth_00", "up": " -V " },
                "leftEye": { "minU": 0.55, "minV": 0.46, "maxU": 0.78, "maxV": 0.61, "material": "  Face_00_SKIN  ", "up": " +V " },
                "rightEye": { "minU": 0.22, "minV": 0.46, "maxU": 0.45, "maxV": 0.61, "material": "   ", "up": "diagonal" },
                "nose": { "minU": 0.45, "minV": 0.60, "maxU": 0.55, "maxV": 0.70 },
                "forehead": [0.26, 0.22, 0.74, 0.41]
              }
            }
          }
        }
        """
        let doc = try JSONDecoder().decode(GLTFDocument.self, from: Data(extJSON.utf8))
        let parsed = try XCTUnwrap(VRMFaceLandmarks.parse(from: doc))

        let lips = try XCTUnwrap(parsed.rect(for: .lips))
        XCTAssertEqual(lips.material, "FaceMouth_00")
        XCTAssertEqual(lips.up, .negV)
        XCTAssertEqual(lips.effectiveUp, .negV)
        XCTAssertEqual(parsed.materialName(for: .lips), "FaceMouth_00")

        let leftEye = try XCTUnwrap(parsed.rect(for: .leftEye))
        XCTAssertEqual(leftEye.material, "Face_00_SKIN")
        XCTAssertEqual(leftEye.up, .posV)
        XCTAssertEqual(leftEye.effectiveUp, .posV)
        XCTAssertEqual(parsed.materialName(for: .leftEye), "Face_00_SKIN")

        // Empty/whitespace material -> nil; unrecognized up -> nil (effectiveUp == .negV)
        let rightEye = try XCTUnwrap(parsed.rect(for: .rightEye))
        XCTAssertNil(rightEye.material)
        XCTAssertNil(rightEye.up)
        XCTAssertEqual(rightEye.effectiveUp, .negV)
        XCTAssertEqual(parsed.materialName(for: .rightEye), "Face_00_SKIN")

        // Omitted optional fields
        let nose = try XCTUnwrap(parsed.rect(for: .nose))
        XCTAssertNil(nose.material)
        XCTAssertNil(nose.up)
        XCTAssertEqual(nose.effectiveUp, .negV)
        XCTAssertEqual(parsed.materialName(for: .nose), "Face_00_SKIN")

        // Array rect form
        let forehead = try XCTUnwrap(parsed.rect(for: .forehead))
        XCTAssertNil(forehead.material)
        XCTAssertNil(forehead.up)
        XCTAssertEqual(forehead.effectiveUp, .negV)
        XCTAssertEqual(parsed.materialName(for: .forehead), "Face_00_SKIN")

        // Unmapped region falls back to faceMaterialNames.first
        XCTAssertEqual(parsed.materialName(for: .leftCheek), "Face_00_SKIN")

        // Invalid rect ignores its material override and falls back to faceMaterialNames.first
        let invalidLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN"],
            regions: [
                .lips: VRMUVRect(minU: 0.8, minV: 0.2, maxU: 0.2, maxV: 0.8, material: "InvalidRectMat")
            ]
        )
        XCTAssertEqual(invalidLandmarks.materialName(for: .lips), "Face_00_SKIN")

        // Codable round-trip preserves material and up
        let encoded = try JSONEncoder().encode(parsed)
        let decoded = try JSONDecoder().decode(VRMFaceLandmarks.self, from: encoded)
        XCTAssertEqual(decoded, parsed)
    }

    func testFaceRegionVerticalOrientationAcrossFusedMultiLayerAndFinishPaths() throws {
        let base = try makeSolidTexture(width: 64, height: 64, rgba: (100, 100, 100, 255), pixelFormat: .rgba8Unorm)
        let topHalfRed = try makeTopHalfTexture(width: 16, height: 16, topRGBA: (255, 0, 0, 255))
        let solidRed = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm)
        let transparent = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 0, 0), pixelFormat: .rgba8Unorm)

        // Region covers x in [16, 48), y in [16, 48): minV half = y=22, maxV half = y=42
        let landmarksNegV = VRMFaceLandmarks(regions: [
            .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, up: .negV)
        ])
        let landmarksPosV = VRMFaceLandmarks(regions: [
            .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, up: .posV)
        ])

        let finish = VRMFinishOverride(metallic: 0.9, roughness: 0.15)
        let topLayer = VRMTextureLayer(
            name: "top_half_decal",
            texture: topHalfRed,
            blendMode: .normal,
            opacity: 1.0,
            finish: finish,
            landmarkRegion: .leftEye
        )

        // 1. Fused color stack (1 layer) + finish pass (cosmetic_composite_finish)
        let stackNeg = try VRMTextureLayerStack(device: device, layers: [topLayer], faceLandmarks: landmarksNegV)
        let negRes = try stackNeg.composite(baseTexture: base, sRGB: false)
        let negMinV = readPixel(negRes.color, x: 32, y: 22)
        let negMaxV = readPixel(negRes.color, x: 32, y: 42)
        XCTAssertGreaterThan(negMinV.r, 240, "up == -v must place top-half decal in minV half")
        XCTAssertLessThan(negMinV.g, 20)
        XCTAssertEqual(Int(negMaxV.r), 100, accuracy: 3, "up == -v must leave maxV half untouched")
        XCTAssertEqual(Int(negMaxV.g), 100, accuracy: 3)

        let negFin = try XCTUnwrap(negRes.finish)
        let negFinMinV = readPixel(negFin, x: 32, y: 22)
        let negFinMaxV = readPixel(negFin, x: 32, y: 42)
        XCTAssertEqual(Int(negFinMinV.b), 230, accuracy: 5, "Finish pass must place metallic in minV half for up == -v")
        XCTAssertEqual(Int(negFinMinV.g), 38, accuracy: 5)
        XCTAssertEqual(Int(negFinMaxV.b), 0, accuracy: 3)
        XCTAssertEqual(Int(negFinMaxV.g), 255, accuracy: 3)

        let stackPos = try VRMTextureLayerStack(device: device, layers: [topLayer], faceLandmarks: landmarksPosV)
        let posRes = try stackPos.composite(baseTexture: base, sRGB: false)
        let posMinV = readPixel(posRes.color, x: 32, y: 22)
        let posMaxV = readPixel(posRes.color, x: 32, y: 42)
        XCTAssertEqual(Int(posMinV.r), 100, accuracy: 3, "up == +v must leave minV half untouched")
        XCTAssertEqual(Int(posMinV.g), 100, accuracy: 3)
        XCTAssertGreaterThan(posMaxV.r, 240, "up == +v must place top-half decal in maxV half")
        XCTAssertLessThan(posMaxV.g, 20)

        let posFin = try XCTUnwrap(posRes.finish)
        let posFinMinV = readPixel(posFin, x: 32, y: 22)
        let posFinMaxV = readPixel(posFin, x: 32, y: 42)
        XCTAssertEqual(Int(posFinMinV.b), 0, accuracy: 3, "Finish pass must leave minV half matte for up == +v")
        XCTAssertEqual(Int(posFinMinV.g), 255, accuracy: 3)
        XCTAssertEqual(Int(posFinMaxV.b), 230, accuracy: 5, "Finish pass must place metallic in maxV half for up == +v")
        XCTAssertEqual(Int(posFinMaxV.g), 38, accuracy: 5)

        // 2. uvOffset.y < 0 shifts toward the upper side in BOTH orientations
        let offsetLayer = VRMTextureLayer(
            name: "shifted_up",
            texture: solidRed,
            blendMode: .normal,
            opacity: 1.0,
            landmarkRegion: .leftEye,
            uvOffset: SIMD2<Float>(0.0, -0.25),
            uvScale: SIMD2<Float>(0.5, 0.25)
        )
        stackNeg.layers = [offsetLayer]
        let negOff = try stackNeg.composite(baseTexture: base, sRGB: false).color
        XCTAssertGreaterThan(readPixel(negOff, x: 32, y: 24).r, 240, "uvOffset.y < 0 must shift toward minV when up == -v")
        XCTAssertEqual(Int(readPixel(negOff, x: 32, y: 40).r), 100, accuracy: 3)

        stackPos.layers = [offsetLayer]
        let posOff = try stackPos.composite(baseTexture: base, sRGB: false).color
        XCTAssertGreaterThan(readPixel(posOff, x: 32, y: 40).r, 240, "uvOffset.y < 0 must shift toward maxV when up == +v")
        XCTAssertEqual(Int(readPixel(posOff, x: 32, y: 24).r), 100, accuracy: 3)

        // 3. Multi-layer non-fused path (> 4 visible layers -> exercises cosmetic_composite_layer)
        let fillerLayers = (0..<4).map { idx in
            VRMTextureLayer(name: "filler_\(idx)", texture: transparent, blendMode: .normal, opacity: 1.0, landmarkRegion: .leftEye)
        }
        stackNeg.layers = fillerLayers + [topLayer]
        let multiNeg = try stackNeg.composite(baseTexture: base, sRGB: false).color
        XCTAssertGreaterThan(readPixel(multiNeg, x: 32, y: 22).r, 240, "Multi-layer path must honor up == -v")
        XCTAssertEqual(Int(readPixel(multiNeg, x: 32, y: 42).r), 100, accuracy: 3)

        stackPos.layers = fillerLayers + [topLayer]
        let multiPos = try stackPos.composite(baseTexture: base, sRGB: false).color
        XCTAssertEqual(Int(readPixel(multiPos, x: 32, y: 22).r), 100, accuracy: 3, "Multi-layer path must honor up == +v")
        XCTAssertGreaterThan(readPixel(multiPos, x: 32, y: 42).r, 240)
    }

    func testMultiMaterialModelRoutingAndCleanRestore() async throws {
        let origSkinMTL = try makeSolidTexture(width: 64, height: 64, rgba: (80, 100, 180, 255), pixelFormat: .rgba8Unorm_srgb, name: "skin_base")
        let origMouthMTL = try makeSolidTexture(width: 64, height: 64, rgba: (80, 180, 100, 255), pixelFormat: .rgba8Unorm_srgb, name: "mouth_base")
        let eyeDecal = try makeTopHalfTexture(width: 16, height: 16, topRGBA: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb, name: "eye_red")
        let lipDecal = try makeTopHalfTexture(width: 16, height: 16, topRGBA: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb, name: "lip_yellow")

        let skinGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let mouthGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"FaceMouth_00"}"#.utf8))
        let skinMat = VRMMaterial(from: skinGLTF, textures: [])
        let skinWrapper = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        skinMat.baseColorTexture = skinWrapper
        skinMat.mtoon = VRMMToonMaterial()
        skinMat.mtoon?.shadeMultiplyTexture = skinWrapper

        let mouthMat = VRMMaterial(from: mouthGLTF, textures: [])
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "Face_00_SKIN", up: .posV),
                .lips: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "FaceMouth_00", up: .negV),
            ]
        )

        let eyeLayer = VRMTextureLayer(name: "eyeshadow", texture: eyeDecal, blendMode: .normal, opacity: 1.0, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(
            name: "gloss_lips",
            texture: lipDecal,
            blendMode: .normal,
            opacity: 1.0,
            finish: VRMFinishOverride(metallic: 0.85, roughness: 0.15),
            landmarkRegion: .lips
        )

        // Stack has faceLandmarks == nil so it resolves directly from model.faceLandmarks
        let stack = try VRMTextureLayerStack(device: device, layers: [eyeLayer, lipLayer])
        try stack.apply(to: model, slot: .baseColor)

        // Face_00_SKIN: RED eye makeup in maxV half (up == +v), untouched blue-ish skin in minV half, NO finish map
        let skinOut = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        XCTAssertFalse(skinOut === origSkinMTL)
        XCTAssertTrue(skinMat.mtoon?.shadeMultiplyTexture?.mtlTexture === skinOut)
        XCTAssertNil(skinMat.metallicRoughnessTexture, "Skin material must NOT receive lips finish map")
        XCTAssertFalse(skinMat.hasCosmeticFinishMap)

        let skinMaxV = readPixel(skinOut, x: 32, y: 42)
        let skinMinV = readPixel(skinOut, x: 32, y: 22)
        XCTAssertGreaterThan(skinMaxV.r, 230, "Eye makeup (up == +v) must land in maxV half of Face_00_SKIN")
        XCTAssertLessThan(skinMaxV.g, 30, "Lipstick yellow must NOT bleed onto Face_00_SKIN")
        XCTAssertEqual(Int(skinMinV.r), 80, accuracy: 5)
        XCTAssertEqual(Int(skinMinV.b), 180, accuracy: 5)

        // FaceMouth_00: YELLOW lipstick in minV half (up == -v), untouched green-ish mouth in maxV half, glossy finish map
        let mouthOut = try XCTUnwrap(mouthMat.baseColorTexture?.mtlTexture)
        XCTAssertFalse(mouthOut === origMouthMTL)
        XCTAssertTrue(mouthMat.hasCosmeticFinishMap)
        let mouthFin = try XCTUnwrap(mouthMat.metallicRoughnessTexture?.mtlTexture)

        let mouthMinV = readPixel(mouthOut, x: 32, y: 22)
        let mouthMaxV = readPixel(mouthOut, x: 32, y: 42)
        XCTAssertGreaterThan(mouthMinV.r, 230, "Lips (up == -v) must land in minV half of FaceMouth_00")
        XCTAssertGreaterThan(mouthMinV.g, 230)
        XCTAssertLessThan(mouthMinV.b, 30)
        XCTAssertEqual(Int(mouthMaxV.r), 80, accuracy: 5, "Eye makeup must NOT bleed onto FaceMouth_00")
        XCTAssertEqual(Int(mouthMaxV.g), 180, accuracy: 5)

        let mouthFinMinV = readPixel(mouthFin, x: 32, y: 22)
        let mouthFinMaxV = readPixel(mouthFin, x: 32, y: 42)
        XCTAssertEqual(Int(mouthFinMinV.b), 217, accuracy: 5)
        XCTAssertEqual(Int(mouthFinMinV.g), 38, accuracy: 5)
        XCTAssertEqual(Int(mouthFinMaxV.b), 0, accuracy: 3)
        XCTAssertEqual(Int(mouthFinMaxV.g), 255, accuracy: 3)

        // Removing .lips and re-applying must automatically restore FaceMouth_00 while keeping Face_00_SKIN painted
        stack.layers = [eyeLayer]
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)
        XCTAssertNil(mouthMat.metallicRoughnessTexture)
        XCTAssertFalse(mouthMat.hasCosmeticFinishMap)
        XCTAssertFalse(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)

        // Verify non-blocking encodeApply(to: model) and applyAsync(to: model)
        stack.layers = [eyeLayer, lipLayer]
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        let encoded = try stack.encodeApply(to: model, slot: .baseColor, commandBuffer: cb)
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            cb.addCompletedHandler { _ in cont.resume() }
            cb.commit()
        }
        XCTAssertNil(cb.error)
        XCTAssertEqual(encoded.count, 2)
        XCTAssertTrue(encoded[0].material === skinMat)
        XCTAssertTrue(encoded[1].material === mouthMat)
        XCTAssertTrue(mouthMat.hasCosmeticFinishMap)

        let asyncOut = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue)
        XCTAssertEqual(asyncOut.count, 2)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === asyncOut[0].color)
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === asyncOut[1].color)

        // clear(from: model) restores BOTH materials cleanly
        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)
        XCTAssertTrue(skinMat.mtoon?.shadeMultiplyTexture?.mtlTexture === origSkinMTL)
        XCTAssertNil(skinMat.metallicRoughnessTexture)
        XCTAssertFalse(skinMat.hasCosmeticFinishMap)
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)
        XCTAssertNil(mouthMat.metallicRoughnessTexture)
        XCTAssertFalse(mouthMat.hasCosmeticFinishMap)
    }

    func testSingleMaterialApplyFiltersMismatchedRegionMaterialsAndHandlesZeroMatches() throws {
        let origSkinMTL = try makeSolidTexture(width: 64, height: 64, rgba: (80, 100, 180, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 64, height: 64, rgba: (80, 180, 100, 255), pixelFormat: .rgba8Unorm_srgb)
        let eyeDecal = try makeTopHalfTexture(width: 16, height: 16, topRGBA: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let lipDecal = try makeTopHalfTexture(width: 16, height: 16, topRGBA: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let mouthGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"FaceMouth_00"}"#.utf8))
        let skinMat = VRMMaterial(from: skinGLTF, textures: [])
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(from: mouthGLTF, textures: [])
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "Face_00_SKIN", up: .posV),
                .lips: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "FaceMouth_00", up: .negV),
            ]
        )
        model.faceLandmarks = landmarks

        let eyeLayer = VRMTextureLayer(name: "eyeshadow", texture: eyeDecal, blendMode: .normal, opacity: 1.0, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(
            name: "gloss_lips",
            texture: lipDecal,
            blendMode: .normal,
            opacity: 1.0,
            finish: VRMFinishOverride(metallic: 0.9, roughness: 0.12),
            landmarkRegion: .lips
        )

        // Single-material apply(to: skinMat) with a mixed stack must NOT splatter .lips or its finish map onto Face_00_SKIN
        let stack = try VRMTextureLayerStack(device: device, layers: [eyeLayer, lipLayer], faceLandmarks: landmarks)
        try stack.apply(to: skinMat, slot: .baseColor, in: model)

        let skinOut = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(skinOut, x: 32, y: 42).r, 230)
        XCTAssertLessThan(readPixel(skinOut, x: 32, y: 42).g, 30)
        XCTAssertEqual(Int(readPixel(skinOut, x: 32, y: 22).r), 80, accuracy: 5, ".lips must NOT paint onto Face_00_SKIN")
        XCTAssertEqual(Int(readPixel(skinOut, x: 32, y: 22).b), 180, accuracy: 5)
        XCTAssertNil(skinMat.metallicRoughnessTexture)
        XCTAssertFalse(skinMat.hasCosmeticFinishMap)
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)

        // Removing the skin layer so 0 layers match Face_00_SKIN restores Face_00_SKIN cleanly
        stack.layers = [lipLayer]
        try stack.apply(to: skinMat, slot: .baseColor, in: model)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)
        XCTAssertNil(skinMat.metallicRoughnessTexture)
        XCTAssertFalse(skinMat.hasCosmeticFinishMap)

        // Fresh stack with ONLY .lips applied to untouched Face_00_SKIN leaves it completely untouched
        let revBefore = model.materialRevision
        let lipsOnlyStack = try VRMTextureLayerStack(device: device, layers: [lipLayer], faceLandmarks: landmarks)
        try lipsOnlyStack.apply(to: skinMat, slot: .baseColor, in: model)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)
        XCTAssertNil(skinMat.metallicRoughnessTexture)
        XCTAssertFalse(skinMat.hasCosmeticFinishMap)
        XCTAssertEqual(model.materialRevision, revBefore)
    }

    // MARK: - 10. Review Crew Regressions (Wrapper Isolation, Lock Ordering, In-Flight Ring, Staging, Clipping)

    func testSharedVRMTextureWrapperAcrossTwoMaterialsNeverCrossContaminates() throws {
        let origMTL = try makeSolidTexture(width: 64, height: 64, rgba: (90, 120, 160, 255), pixelFormat: .rgba8Unorm_srgb)
        let eyeDecal = try makeTopHalfTexture(width: 16, height: 16, topRGBA: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let lipDecal = try makeTopHalfTexture(width: 16, height: 16, topRGBA: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let samplerDesc = MTLSamplerDescriptor()
        samplerDesc.minFilter = .linear
        samplerDesc.magFilter = .linear
        let sharedSampler = device.makeSamplerState(descriptor: samplerDesc)

        // Two materials sharing the EXACT SAME VRMTexture wrapper (as glTF loader produces for shared texture indices)
        let sharedWrapper = VRMTexture(name: "shared_face_atlas", mtlTexture: origMTL)
        sharedWrapper.sampler = sharedSampler

        let skinGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let mouthGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"FaceMouth_00"}"#.utf8))
        let skinMat = VRMMaterial(from: skinGLTF, textures: [])
        skinMat.baseColorTexture = sharedWrapper
        skinMat.mtoon = VRMMToonMaterial()
        skinMat.mtoon?.shadeMultiplyTexture = sharedWrapper

        let mouthMat = VRMMaterial(from: mouthGLTF, textures: [])
        mouthMat.baseColorTexture = sharedWrapper

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "Face_00_SKIN", up: .posV),
                .lips: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "FaceMouth_00", up: .negV),
            ]
        )

        let eyeLayer = VRMTextureLayer(name: "eye", texture: eyeDecal, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(name: "lips", texture: lipDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [eyeLayer])

        // Stage 1: eye-only apply must NOT mutate sharedWrapper or affect FaceMouth_00
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(sharedWrapper.mtlTexture === origMTL, "Shared source VRMTexture wrapper must never be mutated in place")
        XCTAssertTrue(mouthMat.baseColorTexture === sharedWrapper)
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMTL)
        XCTAssertFalse(skinMat.baseColorTexture === sharedWrapper)
        XCTAssertTrue(skinMat.baseColorTexture?.sampler === sharedSampler, "Material-local wrapper must preserve original sampler")
        XCTAssertTrue(skinMat.mtoon?.shadeMultiplyTexture?.mtlTexture === skinMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture), x: 32, y: 42).r, 230)

        // Stage 2: simultaneous eye + lips apply keeps wrappers isolated per material
        stack.layers = [eyeLayer, lipLayer]
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(sharedWrapper.mtlTexture === origMTL)
        XCTAssertFalse(skinMat.baseColorTexture === mouthMat.baseColorTexture)
        let skinTex = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        let mouthTex = try XCTUnwrap(mouthMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(skinTex, x: 32, y: 42).r, 230)
        XCTAssertLessThan(readPixel(skinTex, x: 32, y: 22).r, 120)
        XCTAssertGreaterThan(readPixel(mouthTex, x: 32, y: 22).r, 230)
        XCTAssertGreaterThan(readPixel(mouthTex, x: 32, y: 22).g, 230)
        XCTAssertLessThan(readPixel(mouthTex, x: 32, y: 42).r, 120)

        // Stage 3: remove eye, keep lips -> Face_00_SKIN restores original sharedWrapper while FaceMouth_00 stays painted
        stack.layers = [lipLayer]
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(skinMat.baseColorTexture === sharedWrapper)
        XCTAssertTrue(skinMat.mtoon?.shadeMultiplyTexture === sharedWrapper)
        XCTAssertFalse(mouthMat.baseColorTexture === sharedWrapper)

        // Stage 4: clear restores both back to original sharedWrapper
        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(skinMat.baseColorTexture === sharedWrapper)
        XCTAssertTrue(skinMat.mtoon?.shadeMultiplyTexture === sharedWrapper)
        XCTAssertTrue(mouthMat.baseColorTexture === sharedWrapper)
        XCTAssertTrue(sharedWrapper.mtlTexture === origMTL)
    }

    func testConcurrentApplyAndClearStressNeverLosesOriginalBaseTexture() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (40, 80, 200, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (40, 200, 80, 255), pixelFormat: .rgba8Unorm_srgb)
        let eyeDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let lipDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let mouthGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"FaceMouth_00"}"#.utf8))
        let origSkinWrapper = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let origMouthWrapper = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let skinMat = VRMMaterial(from: skinGLTF, textures: [])
        skinMat.baseColorTexture = origSkinWrapper
        let mouthMat = VRMMaterial(from: mouthGLTF, textures: [])
        mouthMat.baseColorTexture = origMouthWrapper

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "Face_00_SKIN", up: .posV),
                .lips: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "FaceMouth_00", up: .negV),
            ]
        )

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [
                VRMTextureLayer(name: "eye", texture: eyeDecal, landmarkRegion: .leftEye),
                VRMTextureLayer(name: "lips", texture: lipDecal, landmarkRegion: .lips),
            ]
        )

        try await withThrowingTaskGroup(of: Void.self) { group in
            group.addTask {
                for _ in 0..<40 {
                    try stack.apply(to: model, slot: .baseColor)
                }
            }
            group.addTask {
                for _ in 0..<40 {
                    _ = try await stack.applyAsync(to: model, slot: .baseColor)
                }
            }
            group.addTask {
                for _ in 0..<60 {
                    stack.clear(from: model, slot: .baseColor)
                    try? await Task.sleep(nanoseconds: 200_000)
                }
            }
            try await group.waitForAll()
        }

        // Final clear must ALWAYS restore the true original wrappers and textures (never captured a painted texture!)
        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(skinMat.baseColorTexture === origSkinWrapper)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)
        XCTAssertTrue(mouthMat.baseColorTexture === origMouthWrapper)
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)

        let skinPx = readPixel(origSkinMTL, x: 16, y: 16)
        XCTAssertEqual(Int(skinPx.r), 40, accuracy: 2)
        XCTAssertEqual(Int(skinPx.b), 200, accuracy: 2)

        // Subsequent apply + clear still works cleanly from true original
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture), x: 16, y: 16).r, 230)
        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)
    }

    func testUncommittedExternalEncodeApplyDoesNotCorruptSubsequentAppliesOnLateCommit() async throws {
        let baseMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let gltfMat = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let mat = VRMMaterial(from: gltfMat, textures: [])
        mat.baseColorTexture = VRMTexture(name: "face", mtlTexture: baseMTL)

        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // 1. Encode RED onto an uncommitted external command buffer
        let cbRed = try XCTUnwrap(queue.makeCommandBuffer())
        _ = try stack.encodeApply(to: mat, slot: .baseColor, commandBuffer: cbRed)

        // 2. Complete 3 synchronous GREEN applies (would previously wrap around 3-slot ring and reuse cbRed's slot!)
        stack.layers = [VRMTextureLayer(name: "green", texture: greenDecal)]
        for _ in 0..<3 {
            try stack.apply(to: mat, slot: .baseColor, commandQueue: queue)
        }
        let boundGreenTex = try XCTUnwrap(mat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(boundGreenTex, x: 16, y: 16).g, 230)
        XCTAssertLessThan(readPixel(boundGreenTex, x: 16, y: 16).r, 30)

        // 3. Now commit cbRed late and wait for completion: boundGreenTex MUST stay pure GREEN!
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            cbRed.addCompletedHandler { _ in cont.resume() }
            cbRed.commit()
        }
        XCTAssertNil(cbRed.error)
        let afterLateCommitPx = readPixel(boundGreenTex, x: 16, y: 16)
        XCTAssertGreaterThan(afterLateCommitPx.g, 230, "Late commit of uncommitted encodeApply must NOT overwrite currently bound green texture")
        XCTAssertLessThan(afterLateCommitPx.r, 30)
    }

    func testFailedOverlappingBatchDoesNotCancelPendingValidBatchOrPolluteBindings() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 80, 180, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 180, 80, 255), pixelFormat: .rgba8Unorm_srgb)
        let eyeDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let lipDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let badDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Uint, width: 8, height: 8, mipmapped: false)
        badDesc.usage = [.shaderRead]
        badDesc.storageMode = .shared
        let badTex = try XCTUnwrap(device.makeTexture(descriptor: badDesc))

        let skinGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let mouthGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"FaceMouth_00"}"#.utf8))
        let skinMat = VRMMaterial(from: skinGLTF, textures: [])
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(from: mouthGLTF, textures: [])
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "Face_00_SKIN", up: .posV),
                .lips: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "FaceMouth_00", up: .negV),
            ]
        )

        let eyeLayer = VRMTextureLayer(name: "eye", texture: eyeDecal, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(name: "lips", texture: lipDecal, landmarkRegion: .lips)
        let badLipLayer = VRMTextureLayer(name: "bad_lips", texture: badTex, landmarkRegion: .lips)

        // 1. Failing multi-material batch (good skin + invalid mouth layer) must throw AND leave skin untouched
        let stack = try VRMTextureLayerStack(device: device, layers: [eyeLayer, badLipLayer])
        XCTAssertThrowsError(try stack.apply(to: model, slot: .baseColor)) { error in
            guard case VRMCosmeticError.unsupportedPixelFormat(.r32Uint, _) = error else {
                return XCTFail("Expected unsupportedPixelFormat, got \(error)")
            }
        }
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === origSkinMTL, "Failed batch must not mutate first material")
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)

        // 2. Establish committed [skin, mouth], then start valid async batch removing lips while a failing batch runs
        stack.layers = [eyeLayer, lipLayer]
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertFalse(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)

        stack.layers = [eyeLayer]
        let validTask = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor)
        }
        // Fire overlapping failing batches (invalid canvas size) while validTask is in flight;
        // none of them may bump generations, disturb modelBindings, or cancel validTask!
        for _ in 0..<8 {
            XCTAssertThrowsError(try stack.apply(to: model, slot: .baseColor, width: 0, height: 0)) { error in
                guard case VRMCosmeticError.invalidCanvasSize = error else {
                    return XCTFail("Expected invalidCanvasSize, got \(error)")
                }
            }
        }

        try await validTask.value
        // Valid batch must have completed cleanly (not cancelled by the failed batches), restoring mouthMat!
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL, "Failed batch must not cancel valid batch stale restore")
        XCTAssertFalse(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)
    }

    func testUntexturedMaterialZeroMatchEncodeApplyAndApplyAsyncRemainUntouched() async throws {
        let lipDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 20, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let skinGLTF = try JSONDecoder().decode(GLTFMaterial.self, from: Data(#"{"name":"Face_00_SKIN"}"#.utf8))
        let skinMat = VRMMaterial(from: skinGLTF, textures: [])
        XCTAssertNil(skinMat.baseColorTexture)

        let model = try makeQuadModel(material: skinMat)
        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .lips: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, material: "FaceMouth_00", up: .negV)
            ]
        )
        model.faceLandmarks = landmarks
        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [VRMTextureLayer(name: "lips", texture: lipDecal, finish: VRMFinishOverride(metallic: 0.8, roughness: 0.2), landmarkRegion: .lips)],
            faceLandmarks: landmarks
        )

        let queue = try XCTUnwrap(device.makeCommandQueue())
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        let revBefore = model.materialRevision

        let enc = try stack.encodeApply(to: skinMat, slot: .baseColor, in: model, commandBuffer: cb)
        XCTAssertNil(skinMat.baseColorTexture, "Untextured material with 0 matching layers must remain untextured")
        XCTAssertNil(enc.finish)
        XCTAssertFalse(skinMat.hasCosmeticFinishMap)
        XCTAssertEqual(enc.color.width, 1)
        XCTAssertEqual(readPixel(enc.color, x: 0, y: 0).a, 0)
        XCTAssertEqual(model.materialRevision, revBefore)

        let asyncRes = try await stack.applyAsync(to: skinMat, slot: .baseColor, in: model, commandQueue: queue)
        XCTAssertNil(skinMat.baseColorTexture)
        XCTAssertNil(asyncRes.finish)
        XCTAssertFalse(skinMat.hasCosmeticFinishMap)
        XCTAssertEqual(asyncRes.color.width, 1)
        XCTAssertEqual(readPixel(asyncRes.color, x: 0, y: 0).a, 0)
        XCTAssertEqual(model.materialRevision, revBefore)
    }

    func testUnnamedMaterialSecondaryMaterialFilteringAndPerNamePrimaryPriority() throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (70, 90, 170, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (70, 170, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let origEyelineMTL = try makeSolidTexture(width: 32, height: 32, rgba: (30, 30, 30, 255), pixelFormat: .rgba8Unorm_srgb)
        let origUnnamedMTL = try makeSolidTexture(width: 32, height: 32, rgba: (120, 120, 120, 255), pixelFormat: .rgba8Unorm_srgb)
        let eyeDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let lipDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let eyelineMat = VRMMaterial(name: "Eyeline_00")
        eyelineMat.baseColorTexture = VRMTexture(name: "eyeline", mtlTexture: origEyelineMTL)
        let vroidSkinMat = VRMMaterial(name: "F00_000_00_Face_00_SKIN")
        vroidSkinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)
        let unnamedMat = VRMMaterial(name: nil)
        unnamedMat.baseColorTexture = VRMTexture(name: "unnamed", mtlTexture: origUnnamedMTL)

        // Note: Eyeline_00 is exact match for a LOWER-priority name in defaultFaceMaterialNames,
        // while F00_000_00_Face_00_SKIN is a substring match for the HIGHER-priority "Face_00_SKIN".
        let model = try makeQuadModel(material: vroidSkinMat)
        model.materials = [eyelineMat, vroidSkinMat, mouthMat, unnamedMat]
        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: VRMFaceLandmarks.defaultFaceMaterialNames,
            regions: [
                // Disjoint regions: leftEye on left half (omits explicit "material" -> targets primary skin),
                // lips on right half (explicit "FaceMouth_00").
                .leftEye: VRMUVRect(minU: 0.10, minV: 0.25, maxU: 0.45, maxV: 0.75, material: nil, up: .negV),
                .lips: VRMUVRect(minU: 0.55, minV: 0.25, maxU: 0.90, maxV: 0.75, material: "FaceMouth_00", up: .negV),
            ]
        )
        model.faceLandmarks = landmarks

        let eyeLayer = VRMTextureLayer(name: "eye", texture: eyeDecal, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(name: "lips", texture: lipDecal, landmarkRegion: .lips)

        // 1. Unnamed material must NOT match a layer with explicit target material ("FaceMouth_00")
        let lipsOnlyStack = try VRMTextureLayerStack(device: device, layers: [lipLayer], faceLandmarks: landmarks)
        try lipsOnlyStack.apply(to: unnamedMat, slot: .baseColor)
        XCTAssertTrue(unnamedMat.baseColorTexture?.mtlTexture === origUnnamedMTL)

        // 2. Secondary material (FaceMouth_00) passed directly with `in: model` must NOT receive untargeted primary skin layers (.leftEye)
        // Put eyeLayer AFTER lipLayer on disjoint rects so any leak would unambiguously turn left half RED!
        let mixedStack = try VRMTextureLayerStack(device: device, layers: [lipLayer, eyeLayer], faceLandmarks: landmarks)
        try mixedStack.apply(to: mouthMat, slot: .baseColor, in: model)
        let mouthOut = try XCTUnwrap(mouthMat.baseColorTexture?.mtlTexture)
        let mouthLipsPx = readPixel(mouthOut, x: 23, y: 16) // right half (u ~ 0.72) -> .lips yellow
        let mouthEyeAreaPx = readPixel(mouthOut, x: 8, y: 16) // left half (u ~ 0.25) -> untouched green mouth base
        XCTAssertGreaterThan(mouthLipsPx.r, 230, "FaceMouth_00 must receive .lips yellow")
        XCTAssertGreaterThan(mouthLipsPx.g, 230)
        XCTAssertEqual(Int(mouthEyeAreaPx.r), 70, accuracy: 5, "Untargeted .leftEye red must NOT bleed onto FaceMouth_00")
        XCTAssertEqual(Int(mouthEyeAreaPx.g), 170, accuracy: 5)
        mixedStack.clear(from: mouthMat, slot: .baseColor, in: model)

        // 3. Per-name priority in model-level apply selects F00_000_00_Face_00_SKIN over Eyeline_00
        try mixedStack.apply(to: model, slot: .baseColor)
        XCTAssertFalse(vroidSkinMat.baseColorTexture?.mtlTexture === origSkinMTL, "F00_000_00_Face_00_SKIN must win primary resolution over Eyeline_00")
        XCTAssertTrue(eyelineMat.baseColorTexture?.mtlTexture === origEyelineMTL, "Eyeline_00 must remain untouched")
        mixedStack.clear(from: model, slot: .baseColor)
    }

    func testShiftedPosVDecalStrictlyClipsToLandmarkRegionBounds() throws {
        let base = try makeSolidTexture(width: 64, height: 64, rgba: (100, 100, 100, 255), pixelFormat: .rgba8Unorm)
        let solidRed = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm)

        // Region covers y in [16, 48) (minV=0.25, maxV=0.75) with up == +v
        let landmarksPosV = VRMFaceLandmarks(regions: [
            .leftEye: VRMUVRect(minU: 0.25, minV: 0.25, maxU: 0.75, maxV: 0.75, up: .posV)
        ])

        // Large negative uvOffset.y shifts strongly upward (toward maxV = 0.75 on +v);
        // strict region clipping must prevent ANY bleed past y >= 48 or y < 16!
        let shiftedLayer = VRMTextureLayer(
            name: "shifted_up_posv",
            texture: solidRed,
            blendMode: .normal,
            opacity: 1.0,
            landmarkRegion: .leftEye,
            uvOffset: SIMD2<Float>(0.0, -0.45),
            uvScale: SIMD2<Float>(1.0, 1.0)
        )
        let stack = try VRMTextureLayerStack(device: device, layers: [shiftedLayer], faceLandmarks: landmarksPosV)
        let out = try stack.composite(baseTexture: base, sRGB: false).color

        // Inside upper edge of +v region (y = 44) -> RED
        let insideUpper = readPixel(out, x: 32, y: 44)
        XCTAssertGreaterThan(insideUpper.r, 240)
        XCTAssertLessThan(insideUpper.g, 20)

        // Outside maxV boundary (y = 50, y = 56) -> MUST stay untouched base GRAY (no bleed!)
        let outsideAbove = readPixel(out, x: 32, y: 50)
        XCTAssertEqual(Int(outsideAbove.r), 100, accuracy: 2, "Shifted +v decal must strictly clip at maxV boundary")
        XCTAssertEqual(Int(outsideAbove.g), 100, accuracy: 2)
        XCTAssertEqual(Int(outsideAbove.b), 100, accuracy: 2)

        // Outside minV boundary (y = 12) -> untouched base GRAY
        let outsideBelow = readPixel(out, x: 32, y: 12)
        XCTAssertEqual(Int(outsideBelow.r), 100, accuracy: 2)
        XCTAssertEqual(Int(outsideBelow.g), 100, accuracy: 2)
    }

    // MARK: - 11. Round 2 Review Regressions (Source Compat, replaceTexture, Read-Leases, Cross-Slot, GPU-Fail Survival, Pool Cap)

    func testVRMUVRectInitOverloadsAndUnappliedReference() {
        let ctor: (Float, Float, Float, Float) -> VRMUVRect = VRMUVRect.init(minU:minV:maxU:maxV:)
        let r4 = ctor(0.1, 0.2, 0.8, 0.9)
        XCTAssertNil(r4.material)
        XCTAssertNil(r4.up)
        XCTAssertEqual(r4.effectiveUp, .negV)

        let rMat = VRMUVRect(minU: 0.1, minV: 0.2, maxU: 0.8, maxV: 0.9, material: "FaceMouth_00")
        XCTAssertEqual(rMat.material, "FaceMouth_00")
        XCTAssertNil(rMat.up)

        let rUp = VRMUVRect(minU: 0.1, minV: 0.2, maxU: 0.8, maxV: 0.9, up: .posV)
        XCTAssertNil(rUp.material)
        XCTAssertEqual(rUp.up, .posV)

        let rBoth = VRMUVRect(minU: 0.1, minV: 0.2, maxU: 0.8, maxV: 0.9, material: "Face_00_SKIN", up: .posV)
        XCTAssertEqual(rBoth.material, "Face_00_SKIN")
        XCTAssertEqual(rBoth.up, .posV)
    }

    func testReplaceTextureOnPaintedMaterialReCompositesAndClearsToReplacement() throws {
        let blueBase = try makeSolidTexture(width: 64, height: 64, rgba: (30, 60, 220, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenBase = try makeSolidTexture(width: 64, height: 64, rgba: (30, 220, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let sharedTexWrapper = VRMTexture(name: "face_atlas", mtlTexture: blueBase)
        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = sharedTexWrapper

        let model = try makeQuadModel(material: skinMat)
        model.textures = [sharedTexWrapper]
        model.faceLandmarks = VRMFaceLandmarks(regions: [
            .lips: VRMUVRect(minU: 0.40, minV: 0.40, maxU: 0.60, maxV: 0.60, material: "Face_00_SKIN", up: .negV)
        ])

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [VRMTextureLayer(name: "lips", texture: redDecal, landmarkRegion: .lips)]
        )

        // 1. Initial apply onto blueBase: outside lips is blue, inside lips is red
        try stack.apply(to: model, slot: .baseColor)
        let out1 = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(out1, x: 4, y: 4).b, 200)
        XCTAssertGreaterThan(readPixel(out1, x: 32, y: 32).r, 230)

        // 2. Replace underlying texture via VRMModelEditor.replaceTexture while painted, then re-apply
        model.edit { editor in
            editor.replaceTexture(at: 0, mtlTexture: greenBase)
        }
        try stack.apply(to: model, slot: .baseColor)
        let out2 = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        let outsidePx = readPixel(out2, x: 4, y: 4)
        XCTAssertGreaterThan(outsidePx.g, 200, "Re-applying after replaceTexture must composite onto the new green base")
        XCTAssertLessThan(outsidePx.b, 80)
        XCTAssertGreaterThan(readPixel(out2, x: 32, y: 32).r, 230)

        // 3. Clear restores the replacement greenBase wrapper
        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(skinMat.baseColorTexture === sharedTexWrapper)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === greenBase)
    }

    func testReadLeaseAndInputDestinationExclusionOnStandaloneEncodeComposite() async throws {
        let blueBase = try makeSolidTexture(width: 32, height: 32, rgba: (20, 40, 220, 255), pixelFormat: .rgba8Unorm)
        let yellowBase = try makeSolidTexture(width: 32, height: 32, rgba: (240, 220, 20, 255), pixelFormat: .rgba8Unorm)
        let subtleRed = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 64), pixelFormat: .rgba8Unorm)

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [VRMTextureLayer(name: "tint", texture: subtleRed, blendMode: .normal, opacity: 0.25)]
        )
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // 1. Produce a ring output texture (blue + subtle red)
        let firstRingOut = try stack.composite(baseTexture: blueBase, sRGB: false, commandQueue: queue).color
        let origFirstPx = readPixel(firstRingOut, x: 16, y: 16)
        XCTAssertGreaterThan(origFirstPx.b, 150)

        // 2. Encode an uncommitted composite READING firstRingOut as baseTexture
        let cbRead = try XCTUnwrap(queue.makeCommandBuffer())
        let chainedOut = try stack.encodeComposite(baseTexture: firstRingOut, sRGB: false, commandBuffer: cbRead).color
        XCTAssertFalse(chainedOut === firstRingOut, "Destination slot must never alias an input texture")

        // 3. Run 4 synchronous composites with yellowBase — read-lease on firstRingOut must prevent overwriting it!
        for _ in 0..<4 {
            let yellowOut = try stack.composite(baseTexture: yellowBase, sRGB: false, commandQueue: queue).color
            XCTAssertFalse(yellowOut === firstRingOut, "Read-leased ring slot must not be reused while reader is uncommitted")
        }

        // 4. Now commit cbRead late and verify chainedOut read the original BLUE firstRingOut (not yellow!)
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            cbRead.addCompletedHandler { _ in cont.resume() }
            cbRead.commit()
        }
        XCTAssertNil(cbRead.error)
        let chainedPx = readPixel(chainedOut, x: 16, y: 16)
        XCTAssertGreaterThan(chainedPx.b, 140, "Uncommitted reader must still read original blue ring slot")
        XCTAssertLessThan(chainedPx.g, 80, "Yellow must not have overwritten read-leased input slot")
    }

    func testPartialEncodeFailureOnCallerCommandBufferRetainsLeasesUntilCommit() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [
                VRMTextureLayer(name: "eye", texture: greenDecal, landmarkRegion: .leftEye),
                VRMTextureLayer(name: "lips", texture: greenDecal, landmarkRegion: .lips),
            ]
        )
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Establish initial committed bindings so skinMat already owns its TextureRing
        try stack.apply(to: model, slot: .baseColor, commandQueue: queue)

        // Inject a failure AFTER group 0 (skinMat) has already encoded RED GPU work into caller-owned cbFail
        stack.layers = [
            VRMTextureLayer(name: "eye_red", texture: redDecal, landmarkRegion: .leftEye),
            VRMTextureLayer(name: "lips_red", texture: redDecal, landmarkRegion: .lips),
        ]
        stack.testingFailAfterEncodedGroupIndex = 0
        let cbFail = try XCTUnwrap(queue.makeCommandBuffer())
        XCTAssertThrowsError(try stack.encodeApply(to: model, slot: .baseColor, commandBuffer: cbFail))
        stack.testingFailAfterEncodedGroupIndex = nil

        // Run 3 synchronous GREEN applies — must NOT alias the ring slot already written by cbFail's group 0!
        stack.layers = [
            VRMTextureLayer(name: "eye_green", texture: greenDecal, landmarkRegion: .leftEye),
            VRMTextureLayer(name: "lips_green", texture: greenDecal, landmarkRegion: .lips),
        ]
        for _ in 0..<3 {
            try stack.apply(to: model, slot: .baseColor, commandQueue: queue)
        }
        let boundGreenSkin = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(boundGreenSkin, x: 16, y: 16).g, 230)

        // Commit cbFail late: partially recorded RED GPU pass must NOT corrupt boundGreenSkin!
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            cbFail.addCompletedHandler { _ in cont.resume() }
            cbFail.commit()
        }
        let afterLateCommit = readPixel(boundGreenSkin, x: 16, y: 16)
        XCTAssertGreaterThan(afterLateCommit.g, 230, "Partially encoded failing caller CB must retain leases until completion")
        XCTAssertLessThan(afterLateCommit.r, 30)
    }

    func testCrossSlotBaseColorAndShadeMultiplyCoordinationBothClearOrders() throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (120, 120, 120, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let origWrapper = VRMTexture(name: "shared_base_shade", mtlTexture: origMTL)
        let mat = VRMMaterial(name: "Face_00_SKIN")
        mat.baseColorTexture = origWrapper
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = origWrapper

        let stack = try VRMTextureLayerStack(device: device)

        // Order A: apply .baseColor (red) -> apply .shadeMultiply (blue) -> clear .baseColor -> clear .shadeMultiply
        stack.layers = [VRMTextureLayer(name: "red", texture: redDecal)]
        try stack.apply(to: mat, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture?.mtlTexture === mat.mtoon?.shadeMultiplyTexture?.mtlTexture)

        stack.layers = [VRMTextureLayer(name: "blue", texture: blueDecal)]
        try stack.apply(to: mat, slot: .shadeMultiply)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.baseColorTexture?.mtlTexture), x: 16, y: 16).r, 230)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.mtoon?.shadeMultiplyTexture?.mtlTexture), x: 16, y: 16).b, 230)
        XCTAssertTrue(origWrapper.mtlTexture === origMTL)

        stack.clear(from: mat, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture === origWrapper)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.mtoon?.shadeMultiplyTexture?.mtlTexture), x: 16, y: 16).b, 230,
                             "Clearing .baseColor after .shadeMultiply handoff must leave .shadeMultiply intact")

        stack.clear(from: mat, slot: .shadeMultiply)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === origWrapper,
                      "Clearing .shadeMultiply must restore the true pre-cosmetic shade wrapper, not .baseColor's wrapper")
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === origMTL)

        // Order B: apply .shadeMultiply (blue) FIRST -> apply .baseColor (red) -> clear .shadeMultiply -> clear .baseColor
        stack.layers = [VRMTextureLayer(name: "blue", texture: blueDecal)]
        try stack.apply(to: mat, slot: .shadeMultiply)
        stack.layers = [VRMTextureLayer(name: "red", texture: redDecal)]
        try stack.apply(to: mat, slot: .baseColor)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.baseColorTexture?.mtlTexture), x: 16, y: 16).r, 230)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.mtoon?.shadeMultiplyTexture?.mtlTexture), x: 16, y: 16).b, 230,
                             ".baseColor apply must not overwrite independently managed .shadeMultiply")

        stack.clear(from: mat, slot: .shadeMultiply)
        // Clearing .shadeMultiply while .baseColor is still committed re-enables .baseColor shade sync!
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === mat.baseColorTexture?.mtlTexture,
                      "Clearing .shadeMultiply while .baseColor is active must re-link shade to .baseColor's painted texture")
        stack.clear(from: mat, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture === origWrapper)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === origWrapper)
    }

    func testNewerBatchGPUFailurePreservesEarlierValidBatchAndOrphanTrackersPruneCleanly() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 60, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let yellowDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )

        let stack = try VRMTextureLayerStack(device: device)
        let queue1 = try XCTUnwrap(device.makeCommandQueue())
        let queue2 = try XCTUnwrap(device.makeCommandQueue())

        // Case 1: Batch 1 (RED/YELLOW) pauses in completion handler until Batch 2 (BLUE) fails on GPU.
        // Batch 1 MUST still commit cleanly!
        let batch1Entered = DispatchSemaphore(value: 0)
        let releaseBatch1 = DispatchSemaphore(value: 0)
        stack.testingOnModelAsyncComplete = { idx in
            if idx == 1 {
                batch1Entered.signal()
                _ = releaseBatch1.wait(timeout: .now() + 5)
                return nil
            } else if idx == 2 {
                return VRMCosmeticError.commandEncodingFailed("Simulated GPU failure on batch 2")
            }
            return nil
        }

        stack.layers = [
            VRMTextureLayer(name: "red", texture: redDecal, landmarkRegion: .leftEye),
            VRMTextureLayer(name: "yellow", texture: yellowDecal, landmarkRegion: .lips),
        ]
        let batch1Task = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue1)
        }
        XCTAssertEqual(batch1Entered.wait(timeout: .now() + 5), .success)

        stack.layers = [VRMTextureLayer(name: "blue", texture: blueDecal, landmarkRegion: .leftEye)]
        do {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue2)
            XCTFail("Expected simulated GPU error on batch 2")
        } catch {
            // Expected failure
        }

        releaseBatch1.signal()
        try await batch1Task.value

        let skinAfterFail = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        let mouthAfterFail = try XCTUnwrap(mouthMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(skinAfterFail, x: 16, y: 16).r, 230, "Earlier valid batch 1 must survive newer batch 2 GPU failure")
        XCTAssertGreaterThan(readPixel(mouthAfterFail, x: 16, y: 16).g, 230)

        // Case 2: Batch 3 (RED) pauses until Batch 4 (GREEN) SUCCEEDS and commits.
        // When Batch 3 wakes up, it MUST be skipped so skin stays GREEN!
        let batch3Entered = DispatchSemaphore(value: 0)
        let releaseBatch3 = DispatchSemaphore(value: 0)
        stack.testingOnModelAsyncComplete = { idx in
            if idx == 3 {
                batch3Entered.signal()
                _ = releaseBatch3.wait(timeout: .now() + 5)
            }
            return nil
        }

        stack.layers = [VRMTextureLayer(name: "red", texture: redDecal, landmarkRegion: .leftEye)]
        let batch3Task = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue1)
        }
        XCTAssertEqual(batch3Entered.wait(timeout: .now() + 5), .success)

        stack.layers = [VRMTextureLayer(name: "green", texture: greenDecal, landmarkRegion: .leftEye)]
        _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue2)
        releaseBatch3.signal()
        try await batch3Task.value

        let skinAfterSuccess = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(skinAfterSuccess, x: 16, y: 16).g, 230, "Newer committed batch 4 must not be overwritten by older batch 3")
        XCTAssertLessThan(readPixel(skinAfterSuccess, x: 16, y: 16).r, 30)

        // Clear must prune orphan trackers down to (0, 0)
        stack.testingOnModelAsyncComplete = nil
        stack.clear(from: model, slot: .baseColor)
        let counts = stack.trackedGenerationCounts
        XCTAssertEqual(counts.materials, 0, "Idle material generation trackers must be pruned on clear")
        XCTAssertEqual(counts.models, 0, "Idle model generation trackers must be pruned on clear")
    }

    func testMixedScopePendingSingleMaterialInvalidatedBySkinOnlyAndEmptyModelBatches() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 80, 180, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (60, 180, 80, 255), pixelFormat: .rgba8Unorm_srgb)
        let eyeDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let lipDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )

        let eyeLayer = VRMTextureLayer(name: "eye", texture: eyeDecal, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(name: "lips", texture: lipDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [lipLayer])
        let queue1 = try XCTUnwrap(device.makeCommandQueue())
        let queue2 = try XCTUnwrap(device.makeCommandQueue())

        // Case 1: Single-material applyAsync(to: mouthMat, in: model) is IN FLIGHT when a skin-only model batch commits
        let lipPending = DispatchSemaphore(value: 0)
        let releaseLip = DispatchSemaphore(value: 0)
        stack.testingOnSingleAsyncComplete = {
            lipPending.signal()
            _ = releaseLip.wait(timeout: .now() + 5)
            return nil
        }

        let lipTask1 = Task.detached {
            _ = try await stack.applyAsync(to: mouthMat, slot: .baseColor, in: model, commandQueue: queue1)
        }
        XCTAssertEqual(lipPending.wait(timeout: .now() + 5), .success)

        // Commit a skin-only model batch while mouthMat's single-material apply is still pending
        stack.layers = [eyeLayer]
        try stack.apply(to: model, slot: .baseColor, commandQueue: queue2)

        // Now let the pending single-material mouth apply resume and attempt to commit
        releaseLip.signal()
        try await lipTask1.value

        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL,
                      "Skin-only model batch must invalidate earlier pending single-material lip apply on the same model")
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture), x: 16, y: 16).r, 230)

        // Case 2: Pending single-material lip apply invalidated by an EMPTY model batch
        stack.clear(from: model, slot: .baseColor)
        stack.layers = [lipLayer]
        let lipPending2 = DispatchSemaphore(value: 0)
        let releaseLip2 = DispatchSemaphore(value: 0)
        stack.testingOnSingleAsyncComplete = {
            lipPending2.signal()
            _ = releaseLip2.wait(timeout: .now() + 5)
            return nil
        }

        let lipTask2 = Task.detached {
            _ = try await stack.applyAsync(to: mouthMat, slot: .baseColor, in: model, commandQueue: queue1)
        }
        XCTAssertEqual(lipPending2.wait(timeout: .now() + 5), .success)

        stack.layers = []
        try stack.apply(to: model, slot: .baseColor, commandQueue: queue2)

        releaseLip2.signal()
        try await lipTask2.value

        stack.testingOnSingleAsyncComplete = nil
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL,
                      "Empty model batch must invalidate pending single-material apply registered on the same model")
    }

    func testWorkingCanvasPoolStrictlyBoundedAndWithLayersAtomic() async throws {
        let base = try makeSolidTexture(width: 16, height: 16, rgba: (100, 100, 100, 255), pixelFormat: .rgba8Unorm)
        let decal = try makeSolidTexture(width: 8, height: 8, rgba: (255, 0, 0, 64), pixelFormat: .rgba8Unorm)

        // 5 layers forces non-fused path which acquires working canvases
        let fiveLayers = (0..<5).map { i in
            VRMTextureLayer(name: "L\(i)", texture: decal, blendMode: .normal, opacity: 0.5)
        }
        let stack = try VRMTextureLayerStack(device: device, layers: fiveLayers)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Encode 10 distinct sizes onto uncommitted command buffers so all pooled buckets stay busy
        var pendingCBs: [MTLCommandBuffer] = []
        for idx in 0..<10 {
            let dim = 8 + idx * 4
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            _ = try stack.encodeComposite(baseTexture: base, width: dim, height: dim, sRGB: false, commandBuffer: cb)
            pendingCBs.append(cb)
        }
        XCTAssertLessThanOrEqual(stack.workingCanvasPoolBucketCount, 8,
                                 "workingCanvasPool must never exceed its strict 8-bucket bound")

        for cb in pendingCBs {
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                cb.addCompletedHandler { _ in cont.resume() }
                cb.commit()
            }
        }

        // Verify atomic compound mutation via withLayers under concurrent writers
        stack.layers = []
        let templateLayer = VRMTextureLayer(name: "template", texture: decal)
        await withTaskGroup(of: Void.self) { group in
            for worker in 0..<8 {
                group.addTask {
                    for i in 0..<10 {
                        var copy = templateLayer
                        copy.name = "w\(worker)_\(i)"
                        stack.withLayers { layers in
                            layers.append(copy)
                        }
                    }
                }
            }
        }
        XCTAssertEqual(stack.layers.count, 80, "withLayers must serialize concurrent compound mutations with zero lost updates")
    }

    // MARK: - 12. Round 3 Review Regressions (Output-Lease Publication, Cross-Group Inputs, Texture Views, Deferred Stale, Shade Re-Eval)

    func testAsyncOutputRingLeaseHeldUntilPublication() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (50, 50, 50, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let model = try makeQuadModel(material: skinMat)
        model.faceLandmarks = VRMFaceLandmarks(regions: [
            .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN")
        ])

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [VRMTextureLayer(name: "red", texture: redDecal, landmarkRegion: .leftEye)]
        )
        let queue1 = try XCTUnwrap(device.makeCommandQueue())
        let queue2 = try XCTUnwrap(device.makeCommandQueue())

        // Pause batch 1 (RED) AFTER GPU completion AND GPU-work lease release, strictly BEFORE Phase 3 publishes.
        // Its output ring slot must remain leased across the post-GPU / pre-publish window so subsequent applies
        // cannot overwrite it before return!
        let prePublishReached = DispatchSemaphore(value: 0)
        let releasePublish = DispatchSemaphore(value: 0)
        stack.testingBeforeModelAsyncPublish = { idx in
            if idx == 1 {
                prePublishReached.signal()
                _ = releasePublish.wait(timeout: .now() + 5)
            }
        }

        let redTask = Task.detached { () -> (UInt8, UInt8, UInt8) in
            let results = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue1)
            let tex = results[0].color
            var px: [UInt8] = [0, 0, 0, 0]
            tex.getBytes(&px, bytesPerRow: 4, from: MTLRegionMake2D(16, 16, 1, 1), mipmapLevel: 0)
            return (px[0], px[1], px[2])
        }
        XCTAssertEqual(prePublishReached.wait(timeout: .now() + 5), .success)

        // Run 4 synchronous GREEN applies while batch 1's output slot is still unpublished
        stack.layers = [VRMTextureLayer(name: "green", texture: greenDecal, landmarkRegion: .leftEye)]
        for _ in 0..<4 {
            try stack.apply(to: model, slot: .baseColor, commandQueue: queue2)
        }

        releasePublish.signal()
        let returnedRedPx = try await redTask.value
        stack.testingBeforeModelAsyncPublish = nil
        XCTAssertGreaterThan(returnedRedPx.0, 230, "Batch 1's unpublished output ring slot must remain pinned and still contain RED")
        XCTAssertLessThan(returnedRedPx.1, 30)
    }

    func testModelBatchReservesAllGroupsInputTexturesBeforeAllocatingDestinations() throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (40, 40, 40, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (40, 40, 40, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [VRMTextureLayer(name: "red_skin", texture: redDecal, landmarkRegion: .leftEye)]
        )
        // Step 1: Produce a ring output on Face_00_SKIN (slot 0 = RED)
        try stack.apply(to: model, slot: .baseColor)
        let skinSlot0Red = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        // Step 2: Advance Face_00_SKIN twice more so slot 0 is no longer avoidTexture and would be next in ring!
        try stack.apply(to: model, slot: .baseColor)
        try stack.apply(to: model, slot: .baseColor)

        // Step 3: Now Group 0 writes GREEN to Face_00_SKIN while Group 1 READS skinSlot0Red as its layer texture!
        stack.layers = [
            VRMTextureLayer(name: "green_skin", texture: greenDecal, landmarkRegion: .leftEye),
            VRMTextureLayer(name: "copy_old_skin_to_mouth", texture: skinSlot0Red, landmarkRegion: .lips),
        ]
        try stack.apply(to: model, slot: .baseColor)

        let newSkinOut = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        let newMouthOut = try XCTUnwrap(mouthMat.baseColorTexture?.mtlTexture)
        XCTAssertFalse(newSkinOut === skinSlot0Red, "Group 0 must NOT overwrite a ring slot reserved as input by Group 1")
        XCTAssertGreaterThan(readPixel(newSkinOut, x: 16, y: 16).g, 230)
        XCTAssertGreaterThan(readPixel(newMouthOut, x: 16, y: 16).r, 230, "Group 1 must read Group 0's original RED ring slot, not GREEN")
        XCTAssertLessThan(readPixel(newMouthOut, x: 16, y: 16).g, 30)
    }

    func testTextureViewInputRetainsParentRingSlotReadLeaseAndExcludesDestination() async throws {
        let blueBase = try makeSolidTexture(width: 32, height: 32, rgba: (20, 40, 220, 255), pixelFormat: .rgba8Unorm)
        let yellowBase = try makeSolidTexture(width: 32, height: 32, rgba: (240, 220, 20, 255), pixelFormat: .rgba8Unorm)
        let subtleRed = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 64), pixelFormat: .rgba8Unorm)

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [VRMTextureLayer(name: "tint", texture: subtleRed, blendMode: .normal, opacity: 0.25)]
        )
        let queue = try XCTUnwrap(device.makeCommandQueue())

        let firstRingOut = try stack.composite(baseTexture: blueBase, sRGB: false, commandQueue: queue).color
        // Pass a texture VIEW of firstRingOut (distinct ObjectIdentifier, same parent texture!)
        let textureView = try XCTUnwrap(firstRingOut.makeTextureView(pixelFormat: .rgba8Unorm))
        XCTAssertFalse(textureView === firstRingOut)

        let cbRead = try XCTUnwrap(queue.makeCommandBuffer())
        let chainedOut = try stack.encodeComposite(baseTexture: textureView, sRGB: false, commandBuffer: cbRead).color
        XCTAssertFalse(chainedOut === firstRingOut, "Destination must exclude parent of input texture view")

        for _ in 0..<4 {
            let yellowOut = try stack.composite(baseTexture: yellowBase, sRGB: false, commandQueue: queue).color
            XCTAssertFalse(yellowOut === firstRingOut, "Parent ring slot must remain read-leased while view reader is uncommitted")
        }

        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            cbRead.addCompletedHandler { _ in cont.resume() }
            cbRead.commit()
        }
        let chainedPx = readPixel(chainedOut, x: 16, y: 16)
        XCTAssertGreaterThan(chainedPx.b, 140, "Texture view input must read original blue ring slot")
        XCTAssertLessThan(chainedPx.g, 80)
    }

    func testCommittedSkinOnlyBatchPlusFailedNewerLipsBatchRestoresStaleLips() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (50, 60, 170, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (50, 170, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let yellowDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )

        let stack = try VRMTextureLayerStack(
            device: device,
            layers: [
                VRMTextureLayer(name: "red", texture: redDecal, landmarkRegion: .leftEye),
                VRMTextureLayer(name: "yellow", texture: yellowDecal, landmarkRegion: .lips),
            ]
        )
        let queue1 = try XCTUnwrap(device.makeCommandQueue())
        let queue2 = try XCTUnwrap(device.makeCommandQueue())

        // Step 1: Establish committed [skinMat (RED), mouthMat (YELLOW)]
        try stack.apply(to: model, slot: .baseColor, commandQueue: queue1)
        XCTAssertFalse(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)

        // Step 2: Stage Batch 1 (skin-only GREEN, removes lips) AND pause it BEFORE commit so Batch 2
        // (skin+lips, which will FAIL on GPU) can stage while Batch 1 is still in flight!
        let batch1Ready = DispatchSemaphore(value: 0)
        let releaseBatch1 = DispatchSemaphore(value: 0)
        let batch2Ready = DispatchSemaphore(value: 0)
        let releaseBatch2 = DispatchSemaphore(value: 0)

        stack.testingOnModelAsyncComplete = { idx in
            if idx == 1 {
                batch1Ready.signal()
                _ = releaseBatch1.wait(timeout: .now() + 5)
                return nil
            } else if idx == 2 {
                batch2Ready.signal()
                _ = releaseBatch2.wait(timeout: .now() + 5)
                return VRMCosmeticError.commandEncodingFailed("Simulated GPU failure on newer lips batch")
            }
            return nil
        }

        // Launch Batch 1 (skin-only GREEN)
        stack.layers = [VRMTextureLayer(name: "green", texture: greenDecal, landmarkRegion: .leftEye)]
        let batch1Task = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue1)
        }
        XCTAssertEqual(batch1Ready.wait(timeout: .now() + 5), .success)

        // Launch Batch 2 (re-adds lips, will fail!) BEFORE Batch 1 commits
        stack.layers = [
            VRMTextureLayer(name: "red", texture: redDecal, landmarkRegion: .leftEye),
            VRMTextureLayer(name: "yellow", texture: yellowDecal, landmarkRegion: .lips),
        ]
        let batch2Task = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue2)
        }
        XCTAssertEqual(batch2Ready.wait(timeout: .now() + 5), .success)

        // Let Batch 1 (skin-only) commit FIRST while Batch 2 is still pending -> Batch 1 defers stale mouth restore!
        releaseBatch1.signal()
        try await batch1Task.value
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture), x: 16, y: 16).g, 230)

        // Now let Batch 2 fail on GPU -> deferred stale restore MUST immediately restore mouthMat to origMouthMTL!
        releaseBatch2.signal()
        do {
            try await batch2Task.value
            XCTFail("Expected simulated GPU error on batch 2")
        } catch {
            // Expected
        }
        stack.testingOnModelAsyncComplete = nil

        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL,
                      "When newer lips batch fails after skin-only batch committed, stale mouthMat must be restored")
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture), x: 16, y: 16).g, 230)
    }

    func testFailedPendingShadeMultiplyDoesNotBreakBaseColorShadeSync() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (100, 100, 100, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let origWrapper = VRMTexture(name: "shared_base_shade", mtlTexture: origMTL)
        let mat = VRMMaterial(name: "Face_00_SKIN")
        mat.baseColorTexture = origWrapper
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = origWrapper

        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "blue", texture: blueDecal)])
        let queue1 = try XCTUnwrap(device.makeCommandQueue())
        let queue2 = try XCTUnwrap(device.makeCommandQueue())

        // Start a pending .shadeMultiply applyAsync that will FAIL on GPU, and while it is pending, apply .baseColor!
        let shadePending = DispatchSemaphore(value: 0)
        let releaseShade = DispatchSemaphore(value: 0)
        stack.testingOnSingleAsyncComplete = {
            shadePending.signal()
            _ = releaseShade.wait(timeout: .now() + 5)
            return VRMCosmeticError.commandEncodingFailed("Simulated shade GPU error")
        }

        let shadeTask = Task.detached {
            _ = try await stack.applyAsync(to: mat, slot: .shadeMultiply, commandQueue: queue1)
        }
        XCTAssertEqual(shadePending.wait(timeout: .now() + 5), .success)

        // Apply .baseColor while .shadeMultiply is ONLY pending (uncommitted): .baseColor MUST still sync shade!
        stack.layers = [VRMTextureLayer(name: "red", texture: redDecal)]
        try stack.apply(to: mat, slot: .baseColor, commandQueue: queue2)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === mat.baseColorTexture?.mtlTexture)

        // Release failing .shadeMultiply: .baseColor shade sync remains intact!
        releaseShade.signal()
        do {
            try await shadeTask.value
            XCTFail("Expected simulated shade error")
        } catch {
            // Expected
        }
        stack.testingOnSingleAsyncComplete = nil

        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === mat.baseColorTexture?.mtlTexture,
                      "Failed pending .shadeMultiply must not break .baseColor shade sync")
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.mtoon?.shadeMultiplyTexture?.mtlTexture), x: 16, y: 16).r, 230)

        // Clearing .baseColor restores both baseColor and shadeMultiply cleanly
        stack.clear(from: mat, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture === origWrapper)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === origWrapper)
    }

    func testReplaceTextureChangingDistinctShadeArtOrSamplerReEvaluatesBaseColorSync() throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let independentPurpleMTL = try makeSolidTexture(width: 32, height: 32, rgba: (180, 20, 220, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let sDescA = MTLSamplerDescriptor()
        sDescA.minFilter = .linear
        let samplerA = try XCTUnwrap(device.makeSamplerState(descriptor: sDescA))
        let sDescB = MTLSamplerDescriptor()
        sDescB.minFilter = .nearest
        let samplerB = try XCTUnwrap(device.makeSamplerState(descriptor: sDescB))

        // Distinct wrappers initially referencing the same origMTL and same samplerA
        let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
        baseWrapper.sampler = samplerA
        let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)
        shadeWrapper.sampler = samplerA

        let mat = VRMMaterial(name: "Face_00_SKIN")
        mat.baseColorTexture = baseWrapper
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = shadeWrapper

        let model = try makeQuadModel(material: mat)
        model.textures = [baseWrapper, shadeWrapper]

        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])

        // 1. Initial apply: linked same sampler -> shares cosmetic color wrapper
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === mat.baseColorTexture)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.sampler === samplerA)

        // 2. Update shadeWrapper's sampler (same underlying origMTL) and re-apply -> distinct wrapper with samplerB, synced RED texture!
        model.edit { editor in
            editor.replaceTexture(at: 1, mtlTexture: origMTL, sampler: samplerB)
        }
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertFalse(mat.mtoon?.shadeMultiplyTexture === mat.baseColorTexture,
                       "Different shade sampler must use a distinct material-local shade wrapper")
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.sampler === samplerB)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === mat.baseColorTexture?.mtlTexture,
                      "Shade texture must stay synced for shadeUsesBaseColor fast path")

        // 3. Replace shadeWrapper with independent purple art and re-apply -> shade decouples and restores to shadeWrapper!
        model.edit { editor in
            editor.replaceTexture(at: 1, mtlTexture: independentPurpleMTL, sampler: samplerB)
        }
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper,
                      "Independent shade art via replaceTexture must decouple shade sync and restore shadeWrapper")
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === independentPurpleMTL)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.baseColorTexture?.mtlTexture), x: 16, y: 16).r, 230)

        // 4. Clear restores baseColorTexture cleanly while keeping shadeWrapper intact
        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture === baseWrapper)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper)
    }

    // MARK: - 13. Round 4 Review Regressions (Deferred Stale vs Older Single, Standalone Failure Restore, Shade Release Decouple)

    func testOlderSingleMaterialLipCannotDefeatDeferredRestoreWhenNewerBatchFails() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (50, 60, 170, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (50, 170, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let yellowDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        model.faceLandmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )

        let eyeLayer = VRMTextureLayer(name: "eye", texture: greenDecal, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(name: "lips", texture: yellowDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [lipLayer])
        let queue1 = try XCTUnwrap(device.makeCommandQueue())
        let queue2 = try XCTUnwrap(device.makeCommandQueue())
        let queue3 = try XCTUnwrap(device.makeCommandQueue())

        // 1. Stage older single-material lip apply (gen 1) and pause before publication
        let oldLipReady = DispatchSemaphore(value: 0)
        let releaseOldLip = DispatchSemaphore(value: 0)
        stack.testingOnSingleAsyncComplete = {
            oldLipReady.signal()
            _ = releaseOldLip.wait(timeout: .now() + 5)
            return nil
        }
        let oldLipTask = Task.detached {
            _ = try await stack.applyAsync(to: mouthMat, slot: .baseColor, in: model, commandQueue: queue1)
        }
        XCTAssertEqual(oldLipReady.wait(timeout: .now() + 5), .success)

        // 2. Stage skin-only batch (batch 1) paused before commit AND newer failing skin+lips batch (batch 2)
        let batch1Ready = DispatchSemaphore(value: 0)
        let releaseBatch1 = DispatchSemaphore(value: 0)
        let batch2Ready = DispatchSemaphore(value: 0)
        let releaseBatch2 = DispatchSemaphore(value: 0)
        stack.testingOnModelAsyncComplete = { idx in
            if idx == 1 {
                batch1Ready.signal()
                _ = releaseBatch1.wait(timeout: .now() + 5)
                return nil
            } else if idx == 2 {
                batch2Ready.signal()
                _ = releaseBatch2.wait(timeout: .now() + 5)
                return VRMCosmeticError.commandEncodingFailed("Simulated newer batch 2 failure")
            }
            return nil
        }

        stack.layers = [eyeLayer]
        let batch1Task = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue2)
        }
        XCTAssertEqual(batch1Ready.wait(timeout: .now() + 5), .success)

        stack.layers = [eyeLayer, lipLayer]
        let batch2Task = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue3)
        }
        XCTAssertEqual(batch2Ready.wait(timeout: .now() + 5), .success)

        // 3. Commit skin-only batch 1 (defers stale mouth restore because batch 2 is pending, prunes old gen 1)
        releaseBatch1.signal()
        try await batch1Task.value

        // 4. Older single-material lip (gen 1) wakes up and attempts to commit -> MUST BE REJECTED!
        releaseOldLip.signal()
        try await oldLipTask.value
        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL,
                      "Older single-material lip apply must not commit over deferred stale mouthMat")

        // 5. Newer batch 2 fails on GPU -> mouthMat stays cleanly restored at origMouthMTL!
        releaseBatch2.signal()
        do {
            try await batch2Task.value
            XCTFail("Expected simulated failure on batch 2")
        } catch {
            // Expected
        }
        stack.testingOnSingleAsyncComplete = nil
        stack.testingOnModelAsyncComplete = nil

        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture), x: 16, y: 16).g, 230)
    }

    func testStandaloneSingleMaterialFailureTriggersOwningModelDeferredRestoration() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (50, 60, 170, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (50, 170, 60, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let greenDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let yellowDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 255, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth", mtlTexture: origMouthMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, mouthMat]
        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )
        model.faceLandmarks = landmarks

        let eyeRed = VRMTextureLayer(name: "eye_red", texture: redDecal, landmarkRegion: .leftEye)
        let eyeGreen = VRMTextureLayer(name: "eye_green", texture: greenDecal, landmarkRegion: .leftEye)
        let lipYellow = VRMTextureLayer(name: "lips", texture: yellowDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [eyeRed, lipYellow], faceLandmarks: landmarks)
        let queue1 = try XCTUnwrap(device.makeCommandQueue())
        let queue2 = try XCTUnwrap(device.makeCommandQueue())

        // 1. Establish committed [skinMat, mouthMat]
        try stack.apply(to: model, slot: .baseColor, commandQueue: queue1)
        XCTAssertFalse(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)

        // 2. Stage skin-only model batch (paused before commit)
        let batchReady = DispatchSemaphore(value: 0)
        let releaseBatch = DispatchSemaphore(value: 0)
        stack.testingOnModelAsyncComplete = { _ in
            batchReady.signal()
            _ = releaseBatch.wait(timeout: .now() + 5)
            return nil
        }
        stack.layers = [eyeGreen]
        let skinOnlyTask = Task.detached {
            _ = try await stack.applyAsync(to: model, slot: .baseColor, commandQueue: queue1)
        }
        XCTAssertEqual(batchReady.wait(timeout: .now() + 5), .success)

        // 3. Stage a STANDALONE (`in: nil`) single-material applyAsync on mouthMat that will FAIL on GPU!
        let standaloneReady = DispatchSemaphore(value: 0)
        let releaseStandalone = DispatchSemaphore(value: 0)
        stack.testingOnSingleAsyncComplete = {
            standaloneReady.signal()
            _ = releaseStandalone.wait(timeout: .now() + 5)
            return VRMCosmeticError.commandEncodingFailed("Simulated standalone mouth failure")
        }
        stack.layers = [lipYellow]
        let standaloneMouthTask = Task.detached {
            _ = try await stack.applyAsync(to: mouthMat, slot: .baseColor, in: nil, commandQueue: queue2)
        }
        XCTAssertEqual(standaloneReady.wait(timeout: .now() + 5), .success)

        // 4. Commit skin-only model batch -> defers restoring mouthMat because standalone mouth op is pending
        releaseBatch.signal()
        try await skinOnlyTask.value
        XCTAssertFalse(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL)

        // 5. Standalone (`model: nil`) mouth op fails -> MUST discover owning model and restore mouthMat!
        releaseStandalone.signal()
        do {
            try await standaloneMouthTask.value
            XCTFail("Expected simulated standalone mouth failure")
        } catch {
            // Expected
        }
        stack.testingOnSingleAsyncComplete = nil
        stack.testingOnModelAsyncComplete = nil

        XCTAssertTrue(mouthMat.baseColorTexture?.mtlTexture === origMouthMTL,
                      "Standalone model:nil failure must trigger owning model's deferred stale restoration")
    }

    func testFailedShadeApplyAfterReplaceTextureDecouplesBaseShadeSyncImmediately() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let independentPurpleMTL = try makeSolidTexture(width: 32, height: 32, rgba: (180, 20, 220, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
        let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)

        let mat = VRMMaterial(name: "Face_00_SKIN")
        mat.baseColorTexture = baseWrapper
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = shadeWrapper

        let model = try makeQuadModel(material: mat)
        model.textures = [baseWrapper, shadeWrapper]

        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])

        // 1. Apply .baseColor -> linked distinct wrappers sync shade to red cosmetic wrapper
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === mat.baseColorTexture)

        // 2. Replace shadeWrapper's underlying texture with independent purple art (breaking linkage)
        model.edit { editor in
            editor.replaceTexture(at: 1, mtlTexture: independentPurpleMTL)
        }

        // 3. A failing .shadeMultiply apply triggers resyncBaseShadeAfterShadeReleaseLocked:
        //    since linkage broke, shade MUST immediately restore to shadeWrapper (independent purple art)!
        stack.layers = [VRMTextureLayer(name: "blue", texture: blueDecal)]
        stack.testingOnSingleAsyncComplete = {
            VRMCosmeticError.commandEncodingFailed("Simulated shade failure")
        }
        do {
            _ = try await stack.applyAsync(to: mat, slot: .shadeMultiply, in: model)
            XCTFail("Expected simulated shade failure")
        } catch {
            // Expected
        }
        stack.testingOnSingleAsyncComplete = nil

        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper,
                      "Failed .shadeMultiply after replaceTexture broke linkage must immediately restore originalShadeWrapper")
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === independentPurpleMTL)

        // 4. Re-apply .baseColor and clear -> base restores cleanly while shade stays independentPurpleMTL
        stack.layers = [VRMTextureLayer(name: "red", texture: redDecal)]
        try stack.apply(to: model, slot: .baseColor)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper)
        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture === baseWrapper)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper)
    }

    func testStandaloneShadeFailureRespectsOwningModelLockAndAdvancesMaterialRevision() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let independentPurpleMTL = try makeSolidTexture(width: 32, height: 32, rgba: (180, 20, 220, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
        let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)

        let mat = VRMMaterial(name: "Face_00_SKIN")
        mat.baseColorTexture = baseWrapper
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = shadeWrapper

        let model = try makeQuadModel(material: mat)
        model.textures = [baseWrapper, shadeWrapper]

        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])
        try stack.apply(to: model, slot: .baseColor)
        let paintedWrapper = try XCTUnwrap(mat.baseColorTexture)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === paintedWrapper)

        // Break linkage via replaceTexture
        model.edit { editor in
            editor.replaceTexture(at: 1, mtlTexture: independentPurpleMTL)
        }
        let revBefore = model.materialRevision

        // Hold model.withLock on a background thread while standalone (`in: nil`) .shadeMultiply fails
        let lockAcquired = DispatchSemaphore(value: 0)
        let releaseLock = DispatchSemaphore(value: 0)
        let shadeFailedInCB = DispatchSemaphore(value: 0)

        let lockHolder = Task.detached {
            model.withLock {
                lockAcquired.signal()
                _ = releaseLock.wait(timeout: .now() + 5)
            }
        }
        XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

        stack.layers = [VRMTextureLayer(name: "blue", texture: blueDecal)]
        stack.testingOnSingleAsyncComplete = {
            shadeFailedInCB.signal()
            return VRMCosmeticError.commandEncodingFailed("Simulated standalone shade failure")
        }

        let shadeTask = Task.detached { () -> Bool in
            do {
                _ = try await stack.applyAsync(to: mat, slot: .shadeMultiply, in: nil)
                return false
            } catch {
                return true
            }
        }
        XCTAssertEqual(shadeFailedInCB.wait(timeout: .now() + 5), .success)
        // Give the error path time to reach owner.edit — it MUST block on model.lock rather than mutating mat!
        try await Task.sleep(nanoseconds: 20_000_000)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === paintedWrapper,
                      "Standalone shade failure must NOT mutate material while another thread holds model.withLock")
        XCTAssertEqual(model.materialRevision, revBefore)

        // Release model.withLock -> restoration proceeds inside owner.edit and advances materialRevision!
        releaseLock.signal()
        await lockHolder.value
        let didThrow = await shadeTask.value
        stack.testingOnSingleAsyncComplete = nil

        XCTAssertTrue(didThrow)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === independentPurpleMTL)
        XCTAssertGreaterThan(model.materialRevision, revBefore,
                             "Standalone shade failure resync must advance owning model.materialRevision")
    }

    func testUncommittedShadeBindingRefreshesAuthoredShadeWhenMToonAttachedLater() throws {
        let authoredShadeMTL = try makeSolidTexture(width: 32, height: 32, rgba: (160, 80, 200, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let mat = VRMMaterial(name: "Face_00_SKIN")
        XCTAssertNil(mat.mtoon)

        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "blue", texture: blueDecal)])
        // First apply while mtoon == nil (no-op mutation, hasCommittedMutation stays false)
        try stack.apply(to: mat, slot: .shadeMultiply, width: 32, height: 32)
        XCTAssertNil(mat.mtoon)

        // Later attach MToon with an authored shade wrapper, re-apply, then clear -> restores authoredShadeWrapper!
        let authoredShadeWrapper = VRMTexture(name: "authored_shade", mtlTexture: authoredShadeMTL)
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = authoredShadeWrapper

        try stack.apply(to: mat, slot: .shadeMultiply)
        XCTAssertGreaterThan(readPixel(try XCTUnwrap(mat.mtoon?.shadeMultiplyTexture?.mtlTexture), x: 16, y: 16).b, 230)

        stack.clear(from: mat, slot: .shadeMultiply)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === authoredShadeWrapper,
                      "Clearing after late MToon attachment must restore the authored shade wrapper")
    }

    func testStandaloneZeroMatchApplyApplyAsyncAndEncodeApplyRespectModelLockAndReturnResyncedTexture() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let origWrapper = VRMTexture(name: "shared_base_shade", mtlTexture: origMTL)
        let mat = VRMMaterial(name: "Face_00_SKIN")
        mat.baseColorTexture = origWrapper
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = origWrapper

        let model = try makeQuadModel(material: mat)
        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )
        model.faceLandmarks = landmarks

        let redEyeLayer = VRMTextureLayer(name: "red_eye", texture: redDecal, landmarkRegion: .leftEye)
        let blueEyeLayer = VRMTextureLayer(name: "blue_eye", texture: blueDecal, landmarkRegion: .leftEye)
        let mismatchedLipLayer = VRMTextureLayer(name: "lips_other", texture: blueDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [redEyeLayer], faceLandmarks: landmarks)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Establish linked .baseColor (RED) on model
        try stack.apply(to: model, slot: .baseColor, commandQueue: queue)
        let redPaintedMTL = try XCTUnwrap(mat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(redPaintedMTL, x: 16, y: 16).r, 230)

        // Helper to re-paint .shadeMultiply BLUE, hold model.withLock, trigger standalone (`in: nil`) zero-match,
        // verify zero mutation while locked, then release and verify resync + revision + returned texture!
        enum Mode { case syncApply, asyncApply, encodeApply }
        for mode in [Mode.syncApply, .asyncApply, .encodeApply] {
            stack.layers = [blueEyeLayer]
            try stack.apply(to: mat, slot: .shadeMultiply, in: model, commandQueue: queue)
            let blueShadeWrapper = try XCTUnwrap(mat.mtoon?.shadeMultiplyTexture)
            XCTAssertGreaterThan(readPixel(try XCTUnwrap(blueShadeWrapper.mtlTexture), x: 16, y: 16).b, 230)

            // Switch to zero-matching layer for Face_00_SKIN
            stack.layers = [mismatchedLipLayer]
            let revBefore = model.materialRevision

            let lockAcquired = DispatchSemaphore(value: 0)
            let releaseLock = DispatchSemaphore(value: 0)
            let lockHolder = Task.detached {
                model.withLock {
                    lockAcquired.signal()
                    _ = releaseLock.wait(timeout: .now() + 5)
                }
            }
            XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

            let taskQueue = try XCTUnwrap(device.makeCommandQueue())
            let zeroMatchTask = Task.detached { () throws -> ObjectIdentifier? in
                let tex: MTLTexture?
                switch mode {
                case .syncApply:
                    try stack.apply(to: mat, slot: .shadeMultiply, in: nil, commandQueue: taskQueue)
                    tex = stack.lastOutputTexture
                case .asyncApply:
                    tex = try await stack.applyAsync(to: mat, slot: .shadeMultiply, in: nil, commandQueue: taskQueue).color
                case .encodeApply:
                    let cb = try XCTUnwrap(taskQueue.makeCommandBuffer())
                    tex = try stack.encodeApply(to: mat, slot: .shadeMultiply, in: nil, commandBuffer: cb).color
                }
                return tex.map(ObjectIdentifier.init)
            }

            // While model.withLock is held, shadeMultiplyTexture MUST NOT mutate!
            try await Task.sleep(nanoseconds: 20_000_000)
            XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === blueShadeWrapper,
                          "Standalone zero-match (\(mode)) must wait for model.withLock before mutating material")
            XCTAssertEqual(model.materialRevision, revBefore)

            // Release lock -> zero-match restores .shadeMultiply AND re-syncs to .baseColor's RED painted texture!
            releaseLock.signal()
            await lockHolder.value
            let returnedTexID = try await zeroMatchTask.value

            XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === redPaintedMTL,
                          "Standalone zero-match (\(mode)) must re-sync shade to active .baseColor texture")
            XCTAssertEqual(returnedTexID, ObjectIdentifier(redPaintedMTL),
                           "Standalone zero-match (\(mode)) must return the final re-synced RED texture, not stale authored texture")
            XCTAssertTrue(stack.lastOutputTexture === redPaintedMTL)
            XCTAssertGreaterThan(model.materialRevision, revBefore,
                                 "Standalone zero-match (\(mode)) must advance owning model.materialRevision")
        }

        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture === origWrapper)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === origWrapper)
    }

    func testMultiOwnerStandaloneZeroMatchWaitsForEveryOwnerLockAndAdvancesBothRevisions() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let origWrapper = VRMTexture(name: "shared_base_shade", mtlTexture: origMTL)
        let sharedMat = VRMMaterial(name: "Face_00_SKIN")
        sharedMat.baseColorTexture = origWrapper
        sharedMat.mtoon = VRMMToonMaterial()
        sharedMat.mtoon?.shadeMultiplyTexture = origWrapper

        let baseModel = try makeQuadModel(material: sharedMat)
        let shadeModel = try makeQuadModel(material: sharedMat)
        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )
        baseModel.faceLandmarks = landmarks
        shadeModel.faceLandmarks = landmarks

        let redEyeLayer = VRMTextureLayer(name: "red_eye", texture: redDecal, landmarkRegion: .leftEye)
        let blueEyeLayer = VRMTextureLayer(name: "blue_eye", texture: blueDecal, landmarkRegion: .leftEye)
        let mismatchedLipLayer = VRMTextureLayer(name: "lips_other", texture: blueDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [redEyeLayer], faceLandmarks: landmarks)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // Bind .baseColor via baseModel (RED)
        try stack.apply(to: sharedMat, slot: .baseColor, in: baseModel, commandQueue: queue)
        let redPaintedMTL = try XCTUnwrap(sharedMat.baseColorTexture?.mtlTexture)
        XCTAssertGreaterThan(readPixel(redPaintedMTL, x: 16, y: 16).r, 230)

        enum Mode { case syncApply, asyncApply, encodeApply }
        for mode in [Mode.syncApply, .asyncApply, .encodeApply] {
            // Bind .shadeMultiply via shadeModel (BLUE) — separate owner from baseModel!
            stack.layers = [blueEyeLayer]
            try stack.apply(to: sharedMat, slot: .shadeMultiply, in: shadeModel, commandQueue: queue)
            let blueShadeWrapper = try XCTUnwrap(sharedMat.mtoon?.shadeMultiplyTexture)
            XCTAssertGreaterThan(readPixel(try XCTUnwrap(blueShadeWrapper.mtlTexture), x: 16, y: 16).b, 230)

            stack.layers = [mismatchedLipLayer]
            let baseRevBefore = baseModel.materialRevision
            let shadeRevBefore = shadeModel.materialRevision

            // Hold baseModel.withLock (the SECOND owner in [shadeModel, baseModel]) while standalone zero-match runs
            let lockAcquired = DispatchSemaphore(value: 0)
            let releaseLock = DispatchSemaphore(value: 0)
            let lockHolder = Task.detached {
                baseModel.withLock {
                    lockAcquired.signal()
                    _ = releaseLock.wait(timeout: .now() + 5)
                }
            }
            XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

            let taskQueue = try XCTUnwrap(device.makeCommandQueue())
            let zeroMatchTask = Task.detached { () throws -> ObjectIdentifier? in
                let tex: MTLTexture?
                switch mode {
                case .syncApply:
                    try stack.apply(to: sharedMat, slot: .shadeMultiply, in: nil, commandQueue: taskQueue)
                    tex = stack.lastOutputTexture
                case .asyncApply:
                    tex = try await stack.applyAsync(to: sharedMat, slot: .shadeMultiply, in: nil, commandQueue: taskQueue).color
                case .encodeApply:
                    let cb = try XCTUnwrap(taskQueue.makeCommandBuffer())
                    tex = try stack.encodeApply(to: sharedMat, slot: .shadeMultiply, in: nil, commandBuffer: cb).color
                }
                return tex.map(ObjectIdentifier.init)
            }

            // While baseModel.withLock is held, sharedMat MUST NOT mutate and neither revision may change!
            try await Task.sleep(nanoseconds: 20_000_000)
            XCTAssertTrue(sharedMat.mtoon?.shadeMultiplyTexture === blueShadeWrapper,
                          "Multi-owner standalone zero-match (\(mode)) must wait for baseModel.withLock before mutating")
            XCTAssertEqual(baseModel.materialRevision, baseRevBefore)
            XCTAssertEqual(shadeModel.materialRevision, shadeRevBefore)

            // Release baseModel.withLock -> restore + shade resync commits and bumps BOTH models' revisions!
            releaseLock.signal()
            await lockHolder.value
            let returnedTexID = try await zeroMatchTask.value

            XCTAssertTrue(sharedMat.mtoon?.shadeMultiplyTexture?.mtlTexture === redPaintedMTL,
                          "Multi-owner standalone zero-match (\(mode)) must re-sync shade to baseModel's RED texture")
            XCTAssertEqual(returnedTexID, ObjectIdentifier(redPaintedMTL))
            XCTAssertGreaterThan(baseModel.materialRevision, baseRevBefore,
                                 "baseModel.materialRevision must advance on multi-owner zero-match (\(mode))")
            XCTAssertGreaterThan(shadeModel.materialRevision, shadeRevBefore,
                                 "shadeModel.materialRevision must advance on multi-owner zero-match (\(mode))")
        }

        stack.clear(from: sharedMat, slot: .baseColor, in: baseModel)
        XCTAssertTrue(sharedMat.baseColorTexture === origWrapper)
        XCTAssertTrue(sharedMat.mtoon?.shadeMultiplyTexture === origWrapper)
    }

    func testZeroMatchShadeApplyWithoutPriorShadeBindingRestoresDecoupledShadeAfterReplaceTexture() throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let independentPurpleMTL = try makeSolidTexture(width: 32, height: 32, rgba: (180, 20, 220, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
        let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)
        let mat = VRMMaterial(name: "Face_00_SKIN")
        mat.baseColorTexture = baseWrapper
        mat.mtoon = VRMMToonMaterial()
        mat.mtoon?.shadeMultiplyTexture = shadeWrapper

        let model = try makeQuadModel(material: mat)
        model.textures = [baseWrapper, shadeWrapper]
        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0.0, minV: 0.0, maxU: 1.0, maxV: 1.0, material: "FaceMouth_00"),
            ]
        )
        model.faceLandmarks = landmarks

        let redEyeLayer = VRMTextureLayer(name: "red_eye", texture: redDecal, landmarkRegion: .leftEye)
        let mismatchedLipLayer = VRMTextureLayer(name: "lips_other", texture: redDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [redEyeLayer], faceLandmarks: landmarks)
        let queue = try XCTUnwrap(device.makeCommandQueue())

        // 1. Apply .baseColor only (NO .shadeMultiply binding exists!)
        try stack.apply(to: model, slot: .baseColor, commandQueue: queue)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === mat.baseColorTexture)

        // 2. Break linkage via replaceTexture on shadeWrapper
        model.edit { editor in
            editor.replaceTexture(at: 1, mtlTexture: independentPurpleMTL)
        }
        let revBefore = model.materialRevision

        // 3. Zero-match .shadeMultiply apply (with NO prior .shadeMultiply binding) MUST restore shadeWrapper and bump revision!
        stack.layers = [mismatchedLipLayer]
        try stack.apply(to: mat, slot: .shadeMultiply, in: model, commandQueue: queue)

        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper,
                      "Zero-match .shadeMultiply without prior shade binding must restore decoupled shadeWrapper")
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture?.mtlTexture === independentPurpleMTL)
        XCTAssertTrue(stack.lastOutputTexture === independentPurpleMTL)
        XCTAssertGreaterThan(model.materialRevision, revBefore,
                             "Restoring decoupled shadeWrapper must advance model.materialRevision")

        stack.clear(from: model, slot: .baseColor)
        XCTAssertTrue(mat.baseColorTexture === baseWrapper)
        XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper)
    }

    func testModelWideClearWithSeparateBaseOwnerWaitsForBaseLockAndAdvancesBothRevisions() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let independentPurpleMTL = try makeSolidTexture(width: 32, height: 32, rgba: (180, 20, 220, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
        let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)
        let sharedMat = VRMMaterial(name: "Face_00_SKIN")
        sharedMat.baseColorTexture = baseWrapper
        sharedMat.mtoon = VRMMToonMaterial()
        sharedMat.mtoon?.shadeMultiplyTexture = shadeWrapper

        let baseModel = try makeQuadModel(material: sharedMat)
        baseModel.textures = [baseWrapper, shadeWrapper]
        let shadeModel = try makeQuadModel(material: sharedMat)
        shadeModel.textures = [baseWrapper, shadeWrapper]

        let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])
        try stack.apply(to: sharedMat, slot: .baseColor, in: baseModel)
        let paintedWrapper = try XCTUnwrap(sharedMat.baseColorTexture)
        XCTAssertTrue(sharedMat.mtoon?.shadeMultiplyTexture === paintedWrapper)

        baseModel.edit { editor in
            editor.replaceTexture(at: 1, mtlTexture: independentPurpleMTL)
        }
        let baseRevBefore = baseModel.materialRevision
        let shadeRevBefore = shadeModel.materialRevision

        let lockAcquired = DispatchSemaphore(value: 0)
        let releaseLock = DispatchSemaphore(value: 0)
        let lockHolder = Task.detached {
            baseModel.withLock {
                lockAcquired.signal()
                _ = releaseLock.wait(timeout: .now() + 5)
            }
        }
        XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

        let clearTask = Task.detached {
            stack.clear(from: shadeModel, slot: .shadeMultiply)
        }

        // Must block on baseModel.withLock without mutating sharedMat!
        try await Task.sleep(nanoseconds: 25_000_000)
        XCTAssertTrue(sharedMat.mtoon?.shadeMultiplyTexture === paintedWrapper,
                      "Model-wide clear(from: shadeModel, slot: .shadeMultiply) must wait for separate baseModel.withLock")
        XCTAssertEqual(baseModel.materialRevision, baseRevBefore)

        releaseLock.signal()
        await lockHolder.value
        await clearTask.value

        XCTAssertTrue(sharedMat.mtoon?.shadeMultiplyTexture === shadeWrapper)
        XCTAssertTrue(sharedMat.mtoon?.shadeMultiplyTexture?.mtlTexture === independentPurpleMTL)
        XCTAssertGreaterThan(baseModel.materialRevision, baseRevBefore)
        XCTAssertGreaterThan(shadeModel.materialRevision, shadeRevBefore)
    }

    func testModelScopedShadeFailureWithSeparateBaseOwnerWaitsForBaseLockAndAdvancesBothRevisions() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (80, 90, 120, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (120, 80, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin_base", mtlTexture: origSkinMTL)
        skinMat.mtoon = VRMMToonMaterial()
        skinMat.mtoon?.shadeMultiplyTexture = VRMTexture(name: "skin_shade", mtlTexture: origSkinMTL)

        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth_base", mtlTexture: origMouthMTL)
        mouthMat.mtoon = VRMMToonMaterial()
        mouthMat.mtoon?.shadeMultiplyTexture = VRMTexture(name: "mouth_shade", mtlTexture: origMouthMTL)

        // Sort models deterministically by ObjectIdentifier so baseModel is locked BEFORE shadeModel
        // by withOrderedModelEdits — preventing shadeModel.withLock below from self-blocking on failTask.
        let orderedModels = try [makeQuadModel(material: skinMat), makeQuadModel(material: skinMat)].sorted {
            UInt(bitPattern: ObjectIdentifier($0)) < UInt(bitPattern: ObjectIdentifier($1))
        }
        let baseModel = orderedModels[0]
        baseModel.materials = [skinMat, mouthMat]
        let shadeModel = orderedModels[1]
        shadeModel.materials = [skinMat, mouthMat]

        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0, minV: 0, maxU: 1, maxV: 1, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0, minV: 0, maxU: 1, maxV: 1, material: "FaceMouth_00"),
            ]
        )
        baseModel.faceLandmarks = landmarks
        shadeModel.faceLandmarks = landmarks

        let eyeLayer = VRMTextureLayer(name: "eye", texture: blueDecal, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(name: "lips", texture: redDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [lipLayer], faceLandmarks: landmarks)
        let qSetup = try XCTUnwrap(device.makeCommandQueue())
        let qBatch = try XCTUnwrap(device.makeCommandQueue())
        let qFail = try XCTUnwrap(device.makeCommandQueue())

        // 1. baseModel owns (mouthMat, .baseColor)
        try stack.apply(to: mouthMat, slot: .baseColor, in: baseModel, commandQueue: qSetup)
        let paintedBaseWrapper = try XCTUnwrap(mouthMat.baseColorTexture)
        XCTAssertTrue(mouthMat.mtoon?.shadeMultiplyTexture === paintedBaseWrapper)

        // 2. shadeModel owns (skinMat, .shadeMultiply) & (mouthMat, .shadeMultiply)
        stack.layers = [eyeLayer, lipLayer]
        try stack.apply(to: shadeModel, slot: .shadeMultiply, commandQueue: qSetup)
        let paintedShadeWrapper = try XCTUnwrap(mouthMat.mtoon?.shadeMultiplyTexture)
        XCTAssertFalse(paintedShadeWrapper === paintedBaseWrapper)

        // 3. Stage skin-only batch on shadeModel + failing model-scoped lip apply on shadeModel
        let batchReady = DispatchSemaphore(value: 0)
        let releaseBatch = DispatchSemaphore(value: 0)
        let failReady = DispatchSemaphore(value: 0)
        let releaseFail = DispatchSemaphore(value: 0)
        stack.testingOnModelAsyncComplete = { _ in
            batchReady.signal()
            _ = releaseBatch.wait(timeout: .now() + 5)
            return nil
        }
        stack.layers = [eyeLayer]
        let batchTask = Task.detached {
            _ = try await stack.applyAsync(to: shadeModel, slot: .shadeMultiply, commandQueue: qBatch)
        }
        XCTAssertEqual(batchReady.wait(timeout: .now() + 5), .success)

        stack.testingOnSingleAsyncComplete = {
            failReady.signal()
            _ = releaseFail.wait(timeout: .now() + 5)
            return VRMCosmeticError.commandEncodingFailed("Simulated model-scoped shade failure")
        }
        stack.layers = [lipLayer]
        let failTask = Task.detached { () -> Bool in
            do {
                _ = try await stack.applyAsync(to: mouthMat, slot: .shadeMultiply, in: shadeModel, commandQueue: qFail)
                return false
            } catch {
                return true
            }
        }
        XCTAssertEqual(failReady.wait(timeout: .now() + 5), .success)

        // Commit skin-only batch -> defers restoring mouthMat
        releaseBatch.signal()
        try await batchTask.value
        XCTAssertTrue(mouthMat.mtoon?.shadeMultiplyTexture === paintedShadeWrapper)

        // Hold baseModel.withLock while model-scoped failure triggers deferred stale restore + shade resync
        let baseRevBefore = baseModel.materialRevision
        let shadeRevBefore = shadeModel.materialRevision
        let lockAcquired = DispatchSemaphore(value: 0)
        let releaseLock = DispatchSemaphore(value: 0)
        let lockHolder = Task.detached {
            baseModel.withLock {
                lockAcquired.signal()
                _ = releaseLock.wait(timeout: .now() + 5)
            }
        }
        XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

        releaseFail.signal()
        try await Task.sleep(nanoseconds: 30_000_000)
        let mutatedEarly = shadeModel.withLock { mouthMat.mtoon?.shadeMultiplyTexture !== paintedShadeWrapper }
        XCTAssertFalse(mutatedEarly, "Model-scoped shade failure must wait for separate baseModel.withLock before restoring/resyncing")

        releaseLock.signal()
        await lockHolder.value
        let didThrow = await failTask.value
        stack.testingOnModelAsyncComplete = nil
        stack.testingOnSingleAsyncComplete = nil

        XCTAssertTrue(didThrow)
        XCTAssertTrue(mouthMat.mtoon?.shadeMultiplyTexture === paintedBaseWrapper)
        XCTAssertGreaterThan(baseModel.materialRevision, baseRevBefore)
        XCTAssertGreaterThan(shadeModel.materialRevision, shadeRevBefore)
    }

    func testShadeDecoupleDoesNotBumpMaterialRevisionWhenNilMToonOrAlreadyOriginalWrapper() throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let replacementMTL = try makeSolidTexture(width: 32, height: 32, rgba: (180, 20, 220, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        for mode in ["preRestored", "nilMToon"] {
            let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
            let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)
            let mat = VRMMaterial(name: "Face_00_SKIN")
            mat.baseColorTexture = baseWrapper
            mat.mtoon = VRMMToonMaterial()
            mat.mtoon?.shadeMultiplyTexture = shadeWrapper

            let model = try makeQuadModel(material: mat)
            model.textures = [baseWrapper, shadeWrapper]

            let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])
            try stack.apply(to: mat, slot: .baseColor, in: model)
            XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === mat.baseColorTexture)

            model.edit { editor in
                editor.replaceTexture(at: 1, mtlTexture: replacementMTL)
                if mode == "preRestored" {
                    editor.mutateMaterial(at: 0) { $0.mtoon?.shadeMultiplyTexture = shadeWrapper }
                } else {
                    editor.mutateMaterial(at: 0) { $0.mtoon = nil }
                }
            }
            let revBefore = model.materialRevision

            stack.layers = []
            try stack.apply(to: mat, slot: .shadeMultiply, in: model)
            XCTAssertEqual(model.materialRevision, revBefore,
                           "Decouple under '\(mode)' must not emit spurious materialRevision bump")
        }
    }

    func testBaseColorClearAndZeroMatchWaitForPendingShadeOwnerAndAdvanceBothRevisions() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        for mode in ["modelClear", "materialClear", "zeroMatch", "emptyModel"] {
            let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
            let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)
            let mat = VRMMaterial(name: "Face_00_SKIN")
            mat.baseColorTexture = baseWrapper
            mat.mtoon = VRMMToonMaterial()
            mat.mtoon?.shadeMultiplyTexture = shadeWrapper

            let orderedModels = try [makeQuadModel(material: mat), makeQuadModel(material: mat)].sorted {
                UInt(bitPattern: ObjectIdentifier($0)) < UInt(bitPattern: ObjectIdentifier($1))
            }
            let shadeModel = orderedModels[0]
            let baseModel = orderedModels[1]

            let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])
            let qBase = try XCTUnwrap(device.makeCommandQueue())
            let qShade = try XCTUnwrap(device.makeCommandQueue())
            let qClear = try XCTUnwrap(device.makeCommandQueue())

            try stack.apply(to: mat, slot: .baseColor, in: baseModel, commandQueue: qBase)
            let paintedWrapper = try XCTUnwrap(mat.baseColorTexture)
            XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === paintedWrapper)

            let shadeReady = DispatchSemaphore(value: 0)
            let releaseShadeOp = DispatchSemaphore(value: 0)
            stack.testingOnSingleAsyncComplete = {
                shadeReady.signal()
                _ = releaseShadeOp.wait(timeout: .now() + 5)
                return VRMCosmeticError.commandEncodingFailed("Simulated pending shade failure")
            }
            let pendingShade = Task.detached { () -> Bool in
                do {
                    _ = try await stack.applyAsync(to: mat, slot: .shadeMultiply, in: shadeModel, commandQueue: qShade)
                    return false
                } catch {
                    return true
                }
            }
            XCTAssertEqual(shadeReady.wait(timeout: .now() + 5), .success)

            let baseRevBefore = baseModel.materialRevision
            let shadeRevBefore = shadeModel.materialRevision
            let lockAcquired = DispatchSemaphore(value: 0)
            let releaseLock = DispatchSemaphore(value: 0)
            let lockHolder = Task.detached {
                shadeModel.withLock {
                    lockAcquired.signal()
                    _ = releaseLock.wait(timeout: .now() + 5)
                }
            }
            XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

            stack.layers = []
            let clearDone = DispatchSemaphore(value: 0)
            let clearTask = Task.detached {
                defer { clearDone.signal() }
                switch mode {
                case "modelClear":
                    stack.clear(from: baseModel, slot: .baseColor)
                case "materialClear":
                    stack.clear(from: mat, slot: .baseColor, in: baseModel)
                case "zeroMatch":
                    try stack.apply(to: mat, slot: .baseColor, in: baseModel, commandQueue: qClear)
                default:
                    try stack.apply(to: baseModel, slot: .baseColor, commandQueue: qClear)
                }
            }

            let finishedEarly = waitForSemaphore(clearDone, timeout: 0.06)
            XCTAssertFalse(finishedEarly, "'\(mode)' must wait for pending shadeModel.withLock")
            let changedEarly = baseModel.withLock { mat.mtoon?.shadeMultiplyTexture !== paintedWrapper }
            XCTAssertFalse(changedEarly, "'\(mode)' must not mutate shade texture while shadeModel holds lock")

            releaseLock.signal()
            await lockHolder.value
            try await clearTask.value

            XCTAssertGreaterThan(baseModel.materialRevision, baseRevBefore)
            XCTAssertEqual(shadeModel.materialRevision - shadeRevBefore, 1,
                           "'\(mode)' must advance pending shadeModel.materialRevision")
            XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper)

            releaseShadeOp.signal()
            let didThrow = await pendingShade.value
            stack.testingOnSingleAsyncComplete = nil
            XCTAssertTrue(didThrow)
            XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === shadeWrapper)
        }
    }

    func testModelBatchPublicationWaitsForSeparateBaseOwnerWhenRestoringStaleShadeMaterial() async throws {
        let origSkinMTL = try makeSolidTexture(width: 32, height: 32, rgba: (80, 90, 120, 255), pixelFormat: .rgba8Unorm_srgb)
        let origMouthMTL = try makeSolidTexture(width: 32, height: 32, rgba: (120, 80, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)
        let blueDecal = try makeSolidTexture(width: 16, height: 16, rgba: (0, 0, 255, 255), pixelFormat: .rgba8Unorm_srgb)

        let skinMat = VRMMaterial(name: "Face_00_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin_base", mtlTexture: origSkinMTL)
        skinMat.mtoon = VRMMToonMaterial()
        skinMat.mtoon?.shadeMultiplyTexture = VRMTexture(name: "skin_shade", mtlTexture: origSkinMTL)

        let mouthMat = VRMMaterial(name: "FaceMouth_00")
        mouthMat.baseColorTexture = VRMTexture(name: "mouth_base", mtlTexture: origMouthMTL)
        mouthMat.mtoon = VRMMToonMaterial()
        mouthMat.mtoon?.shadeMultiplyTexture = VRMTexture(name: "mouth_shade", mtlTexture: origMouthMTL)

        let orderedModels = try [makeQuadModel(material: skinMat), makeQuadModel(material: skinMat)].sorted {
            UInt(bitPattern: ObjectIdentifier($0)) < UInt(bitPattern: ObjectIdentifier($1))
        }
        let baseModel = orderedModels[0]
        baseModel.materials = [skinMat, mouthMat]
        let shadeModel = orderedModels[1]
        shadeModel.materials = [skinMat, mouthMat]

        let landmarks = VRMFaceLandmarks(
            faceMaterialNames: ["Face_00_SKIN", "FaceMouth_00"],
            regions: [
                .leftEye: VRMUVRect(minU: 0, minV: 0, maxU: 1, maxV: 1, material: "Face_00_SKIN"),
                .lips: VRMUVRect(minU: 0, minV: 0, maxU: 1, maxV: 1, material: "FaceMouth_00"),
            ]
        )
        baseModel.faceLandmarks = landmarks
        shadeModel.faceLandmarks = landmarks

        let eyeLayer = VRMTextureLayer(name: "eye", texture: blueDecal, landmarkRegion: .leftEye)
        let lipLayer = VRMTextureLayer(name: "lips", texture: redDecal, landmarkRegion: .lips)

        let stack = try VRMTextureLayerStack(device: device, layers: [lipLayer], faceLandmarks: landmarks)
        let qSetup = try XCTUnwrap(device.makeCommandQueue())
        let qBatch = try XCTUnwrap(device.makeCommandQueue())

        try stack.apply(to: mouthMat, slot: .baseColor, in: baseModel, commandQueue: qSetup)
        let paintedBaseWrapper = try XCTUnwrap(mouthMat.baseColorTexture)
        stack.layers = [eyeLayer, lipLayer]
        try stack.apply(to: shadeModel, slot: .shadeMultiply, commandQueue: qSetup)
        let paintedShadeWrapper = try XCTUnwrap(mouthMat.mtoon?.shadeMultiplyTexture)
        XCTAssertFalse(paintedShadeWrapper === paintedBaseWrapper)

        let batchReady = DispatchSemaphore(value: 0)
        let releaseBatch = DispatchSemaphore(value: 0)
        stack.testingOnModelAsyncComplete = { _ in
            batchReady.signal()
            _ = releaseBatch.wait(timeout: .now() + 5)
            return nil
        }
        stack.layers = [eyeLayer]
        let published = DispatchSemaphore(value: 0)
        let batchTask = Task.detached {
            defer { published.signal() }
            _ = try await stack.applyAsync(to: shadeModel, slot: .shadeMultiply, commandQueue: qBatch)
        }
        XCTAssertEqual(batchReady.wait(timeout: .now() + 5), .success)

        let baseRevBefore = baseModel.materialRevision
        let shadeRevBefore = shadeModel.materialRevision
        let lockAcquired = DispatchSemaphore(value: 0)
        let releaseLock = DispatchSemaphore(value: 0)
        let lockHolder = Task.detached {
            baseModel.withLock {
                lockAcquired.signal()
                _ = releaseLock.wait(timeout: .now() + 5)
            }
        }
        XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

        releaseBatch.signal()
        let publishedEarly = waitForSemaphore(published, timeout: 0.06)
        XCTAssertFalse(publishedEarly, "Model batch publication restoring stale mouthMat must wait for baseModel.withLock")
        let changedEarly = shadeModel.withLock { mouthMat.mtoon?.shadeMultiplyTexture !== paintedShadeWrapper }
        XCTAssertFalse(changedEarly)

        releaseLock.signal()
        await lockHolder.value
        try await batchTask.value
        stack.testingOnModelAsyncComplete = nil

        XCTAssertTrue(mouthMat.mtoon?.shadeMultiplyTexture === paintedBaseWrapper)
        XCTAssertGreaterThan(baseModel.materialRevision, baseRevBefore)
        XCTAssertGreaterThan(shadeModel.materialRevision, shadeRevBefore)
    }

    func testSharedMaterialPublicationWaitsForOtherOwnerAcrossApplyApplyAsyncAndEncodeApply() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        for sameSlot in [true, false] {
            for mode in ["syncExplicit", "asyncExplicit", "encodeExplicit", "encodeStandalone"] {
                let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
                let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)
                let sharedMat = VRMMaterial(name: "Face_00_SKIN")
                sharedMat.baseColorTexture = baseWrapper
                sharedMat.mtoon = VRMMToonMaterial()
                sharedMat.mtoon?.shadeMultiplyTexture = shadeWrapper

                let orderedModels = try [makeQuadModel(material: sharedMat), makeQuadModel(material: sharedMat)].sorted {
                    UInt(bitPattern: ObjectIdentifier($0)) < UInt(bitPattern: ObjectIdentifier($1))
                }
                let modelA = orderedModels[0]
                let modelB = orderedModels[1]

                let stack = try VRMTextureLayerStack(device: device, layers: [VRMTextureLayer(name: "red", texture: redDecal)])
                let qSetup = try XCTUnwrap(device.makeCommandQueue())
                let qRun = try XCTUnwrap(device.makeCommandQueue())

                try stack.apply(to: sharedMat, slot: .baseColor, in: modelA, commandQueue: qSetup)
                if sameSlot {
                    try stack.apply(to: modelB, slot: .baseColor, commandQueue: qSetup)
                }

                let targetSlot: VRMTextureSlot = sameSlot ? .baseColor : .shadeMultiply
                let oldTex = try XCTUnwrap(
                    sameSlot ? sharedMat.baseColorTexture?.mtlTexture : sharedMat.mtoon?.shadeMultiplyTexture?.mtlTexture
                )
                let revA = modelA.materialRevision
                let revB = modelB.materialRevision

                let lockAcquired = DispatchSemaphore(value: 0)
                let releaseLock = DispatchSemaphore(value: 0)
                let lockHolder = Task.detached {
                    modelA.withLock {
                        lockAcquired.signal()
                        _ = releaseLock.wait(timeout: .now() + 5)
                    }
                }
                XCTAssertEqual(lockAcquired.wait(timeout: .now() + 5), .success)

                let done = DispatchSemaphore(value: 0)
                let runTask = Task.detached {
                    defer { done.signal() }
                    switch mode {
                    case "syncExplicit":
                        try stack.apply(to: sharedMat, slot: targetSlot, in: modelB, commandQueue: qRun)
                    case "asyncExplicit":
                        _ = try await stack.applyAsync(to: sharedMat, slot: targetSlot, in: modelB, commandQueue: qRun)
                    case "encodeExplicit":
                        let cb = try XCTUnwrap(qRun.makeCommandBuffer())
                        _ = try stack.encodeApply(to: sharedMat, slot: targetSlot, in: modelB, commandBuffer: cb)
                        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                            cb.addCompletedHandler { _ in cont.resume() }
                            cb.commit()
                        }
                    default:
                        let cb = try XCTUnwrap(qRun.makeCommandBuffer())
                        _ = try stack.encodeApply(to: sharedMat, slot: targetSlot, in: nil, commandBuffer: cb)
                        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                            cb.addCompletedHandler { _ in cont.resume() }
                            cb.commit()
                        }
                    }
                }

                let finishedEarly = waitForSemaphore(done, timeout: 0.06)
                XCTAssertFalse(finishedEarly, "\(sameSlot ? "shared base" : "shade handoff") \(mode) must wait for modelA.withLock")
                let changedEarly = modelB.withLock {
                    (sameSlot ? sharedMat.baseColorTexture?.mtlTexture : sharedMat.mtoon?.shadeMultiplyTexture?.mtlTexture) !== oldTex
                }
                XCTAssertFalse(changedEarly)

                releaseLock.signal()
                await lockHolder.value
                try await runTask.value

                let newTex = sameSlot ? sharedMat.baseColorTexture?.mtlTexture : sharedMat.mtoon?.shadeMultiplyTexture?.mtlTexture
                XCTAssertFalse(newTex === oldTex)
                XCTAssertEqual(modelA.materialRevision - revA, 1,
                               "\(sameSlot ? "shared base" : "shade handoff") \(mode) must advance modelA.materialRevision")
                let expectedB: UInt64 = (!sameSlot && mode == "encodeStandalone") ? 0 : 1
                XCTAssertEqual(modelB.materialRevision - revB, expectedB,
                               "\(sameSlot ? "shared base" : "shade handoff") \(mode) modelB.materialRevision delta")
            }
        }
    }

    func testLateThirdOwnerJoiningDuringBlockedZeroMatchOrClearForcesStableRetryAndLocksThirdOwner() async throws {
        let origMTL = try makeSolidTexture(width: 32, height: 32, rgba: (90, 90, 90, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        for mode in ["zeroMatch", "materialClear"] {
            let baseWrapper = VRMTexture(name: "base", mtlTexture: origMTL)
            let shadeWrapper = VRMTexture(name: "shade", mtlTexture: origMTL)
            let mat = VRMMaterial(name: "Face_00_SKIN")
            mat.baseColorTexture = baseWrapper
            mat.mtoon = VRMMToonMaterial()
            mat.mtoon?.shadeMultiplyTexture = shadeWrapper

            let orderedModels = try [
                makeQuadModel(material: mat),
                makeQuadModel(material: mat),
                makeQuadModel(material: mat),
            ].sorted {
                UInt(bitPattern: ObjectIdentifier($0)) < UInt(bitPattern: ObjectIdentifier($1))
            }
            let (modelA, modelB, modelC) = (orderedModels[0], orderedModels[1], orderedModels[2])

            let layer = VRMTextureLayer(name: "red", texture: redDecal)
            let stack = try VRMTextureLayerStack(device: device, layers: [layer])
            let qSetup = try XCTUnwrap(device.makeCommandQueue())
            let qClear = try XCTUnwrap(device.makeCommandQueue())
            let qLateC = try XCTUnwrap(device.makeCommandQueue())

            try stack.apply(to: mat, slot: .baseColor, in: modelB, commandQueue: qSetup)
            try stack.apply(to: mat, slot: .shadeMultiply, in: modelA, commandQueue: qSetup)
            XCTAssertFalse(mat.mtoon?.shadeMultiplyTexture === mat.baseColorTexture)

            // Hold modelB.withLock while standalone zero-match/clear acquires modelA and blocks on modelB
            let bAcquired = DispatchSemaphore(value: 0)
            let releaseB = DispatchSemaphore(value: 0)
            let holdB = Task.detached {
                modelB.withLock {
                    bAcquired.signal()
                    _ = releaseB.wait(timeout: .now() + 5)
                }
            }
            XCTAssertEqual(bAcquired.wait(timeout: .now() + 5), .success)

            stack.layers = []
            let done = DispatchSemaphore(value: 0)
            let restoreTask = Task.detached {
                defer { done.signal() }
                if mode == "zeroMatch" {
                    try stack.apply(to: mat, slot: .shadeMultiply, in: nil, commandQueue: qClear)
                } else {
                    stack.clear(from: mat, slot: .shadeMultiply, in: nil)
                }
            }

            // Wait until restoreTask holds modelA.lock (blocked on modelB.lock)
            var aContended = false
            for _ in 0..<2000 {
                if isModelLockHeld(modelA) {
                    aContended = true
                    break
                }
                try await Task.sleep(nanoseconds: 1_000_000)
            }
            XCTAssertTrue(aContended, "restoreTask (\(mode)) did not reach modelA contention")

            // Stage a late 3rd owner modelC asynchronously (Phase 1 registers modelC while A and B are locked)
            let cReady = DispatchSemaphore(value: 0)
            let releaseLateC = DispatchSemaphore(value: 0)
            stack.testingOnSingleAsyncComplete = {
                cReady.signal()
                _ = releaseLateC.wait(timeout: .now() + 5)
                return nil
            }
            stack.layers = [layer]
            let lateCTask = Task.detached {
                _ = try await stack.applyAsync(to: mat, slot: .shadeMultiply, in: modelC, commandQueue: qLateC)
            }
            XCTAssertEqual(cReady.wait(timeout: .now() + 5), .success)
            stack.layers = []

            let revA = modelA.materialRevision
            let revB = modelB.materialRevision
            let revC = modelC.materialRevision

            // Hold modelC.withLock, then release modelB -> restoreTask MUST discover modelC, retry, and block on modelC!
            let cAcquired = DispatchSemaphore(value: 0)
            let releaseC = DispatchSemaphore(value: 0)
            let holdC = Task.detached {
                modelC.withLock {
                    cAcquired.signal()
                    _ = releaseC.wait(timeout: .now() + 5)
                }
            }
            XCTAssertEqual(cAcquired.wait(timeout: .now() + 5), .success)

            releaseB.signal()
            await holdB.value

            let finishedEarly = waitForSemaphore(done, timeout: 0.08)
            XCTAssertFalse(finishedEarly, "\(mode) must detect late 3rd owner modelC and wait for modelC.withLock")

            releaseC.signal()
            await holdC.value
            try await restoreTask.value

            releaseLateC.signal()
            try await lateCTask.value
            stack.testingOnSingleAsyncComplete = nil

            XCTAssertTrue(mat.mtoon?.shadeMultiplyTexture === mat.baseColorTexture,
                          "\(mode) must restore shade to modelB's baseColorTexture")
            XCTAssertGreaterThan(modelA.materialRevision, revA)
            XCTAssertGreaterThan(modelB.materialRevision, revB)
            XCTAssertGreaterThan(modelC.materialRevision, revC,
                                 "\(mode) must advance late 3rd owner modelC.materialRevision")
        }
    }

    func testRenamedFaceSkinMaterialWithVRoidDefaultNotOverruledByEyelineOnSingleMaterialApply() throws {
        let origSkinMTL = try makeSolidTexture(width: 64, height: 64, rgba: (120, 120, 120, 255), pixelFormat: .rgba8Unorm_srgb)
        let origEyelineMTL = try makeSolidTexture(width: 64, height: 64, rgba: (30, 30, 30, 255), pixelFormat: .rgba8Unorm_srgb)
        let redDecal = try makeSolidTexture(width: 16, height: 16, rgba: (255, 0, 0, 255), pixelFormat: .rgba8Unorm_srgb)

        // Model has renamed face skin ("Face_SKIN" — does not match "Face_00_SKIN") AND "Eyeline_00"
        // (which DOES match vroidDefault.faceMaterialNames). Explicit single-material apply(to: skinMat, in: model)
        // must still honor skinMat when no region explicitly targets another secondary material matching skinMat.
        let skinMat = VRMMaterial(name: "Face_SKIN")
        skinMat.baseColorTexture = VRMTexture(name: "skin", mtlTexture: origSkinMTL)
        let eyelineMat = VRMMaterial(name: "Eyeline_00")
        eyelineMat.baseColorTexture = VRMTexture(name: "eyeline", mtlTexture: origEyelineMTL)

        let model = try makeQuadModel(material: skinMat)
        model.materials = [skinMat, eyelineMat]
        model.faceLandmarks = .vroidDefault

        let eyeRect = try XCTUnwrap(VRMFaceLandmarks.vroidDefault.rect(for: .leftEye))
        let eyeLayer = VRMTextureLayer(name: "eye_shadow", texture: redDecal, landmarkRegion: .leftEye)
        let stack = try VRMTextureLayerStack(device: device, layers: [eyeLayer], faceLandmarks: .vroidDefault)

        try stack.apply(to: skinMat, slot: .baseColor, in: model)
        let skinOut = try XCTUnwrap(skinMat.baseColorTexture?.mtlTexture)
        XCTAssertFalse(skinOut === origSkinMTL, "Explicit single-material apply onto renamed Face_SKIN must not be dropped when Eyeline_00 exists")
        let cx = Int(((eyeRect.minU + eyeRect.maxU) * 0.5) * 64)
        let cy = Int(((eyeRect.minV + eyeRect.maxV) * 0.5) * 64)
        let px = readPixel(skinOut, x: cx, y: cy)
        XCTAssertGreaterThan(px.r, 230, "Untargeted .leftEye layer must composite onto renamed Face_SKIN")
        XCTAssertTrue(eyelineMat.baseColorTexture?.mtlTexture === origEyelineMTL, "Eyeline_00 must remain untouched")

        stack.clear(from: skinMat, slot: .baseColor, in: model)
        XCTAssertTrue(skinMat.baseColorTexture?.mtlTexture === origSkinMTL)
    }

    private nonisolated func waitForSemaphore(_ semaphore: DispatchSemaphore, timeout: TimeInterval) -> Bool {
        semaphore.wait(timeout: .now() + timeout) == .success
    }

    private nonisolated func isModelLockHeld(_ model: VRMModel) -> Bool {
        if model.lock.try() {
            model.lock.unlock()
            return false
        }
        return true
    }
}
