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
import Metal
import simd
import CryptoKit
@testable import VRMMetalKit

/// GPU-based MToon shader tests that verify:
/// 1. The compiled metallib matches the source .metal file (hash comparison)
/// 2. The shader produces correct toon shading boundaries (GPU pixel sampling)
///
/// These tests catch issues like:
/// - Editing source but forgetting to recompile metallib
/// - linearstep vs smoothstep producing wrong shadow boundaries
///
/// Related: GitHub Issues #104, #105
@MainActor
final class MToonShaderGPUTests: XCTestCase {

    var device: MTLDevice!

    override func setUp() async throws {
        device = MTLCreateSystemDefaultDevice()
        guard device != nil else {
            throw XCTSkip("Metal device not available")
        }
    }

    override func tearDown() async throws {
        device = nil
    }

    // MARK: - Metallib Hash Verification Tests

    /// Known-good hash of the MToon shader sources: MToonShader.metal
    /// followed by MToonShared.h, which holds the uniform/material layouts and
    /// the outline extrusion it includes. Update this hash when intentionally
    /// changing either file.
    ///
    /// To get the current hash, run: `swift test --filter testPrintCurrentShaderHash`
    static let knownGoodShaderHash = "da6bc340859f04c00f66422b1dcda179f59912b9a39a7a3ae0184132c63f05a2"

    /// Test that the MToonShader.metal source file hash matches expected.
    /// This catches accidental shader modifications.
    func testShaderSourceHashMatchesKnownGood() throws {
        let shaderPath = findShaderSourcePath()
        guard let path = shaderPath else {
            throw XCTSkip("MToonShader.metal source file not found")
        }

        let sourceData = try shaderSourceData(mainPath: path)
        let hash = SHA256.hash(data: sourceData)
        let hashString = hash.compactMap { String(format: "%02x", $0) }.joined()

        print("=== Shader Source Hash ===")
        print("Path: \(path)")
        print("Hash: \(hashString)")

        if Self.knownGoodShaderHash == "NEEDS_UPDATE" {
            print("WARNING: Update knownGoodShaderHash to: \(hashString)")
            // Don't fail - just warn during initial setup
        } else {
            XCTAssertEqual(
                hashString,
                Self.knownGoodShaderHash,
                "Shader source hash mismatch! Source was modified. If intentional, update knownGoodShaderHash to: \(hashString)"
            )
        }
    }

    /// Helper test to print current shader hash - run this after intentional changes
    func testPrintCurrentShaderHash() throws {
        let shaderPath = findShaderSourcePath()
        guard let path = shaderPath else {
            throw XCTSkip("MToonShader.metal source file not found")
        }

        let sourceData = try shaderSourceData(mainPath: path)
        let hash = SHA256.hash(data: sourceData)
        let hashString = hash.compactMap { String(format: "%02x", $0) }.joined()

        print("========================================")
        print("CURRENT SHADER HASH (copy to knownGoodShaderHash):")
        print(hashString)
        print("========================================")
    }

    /// Test that metallib contains the linearstep function.
    /// This verifies the metallib was compiled from updated source.
    func testMetallibContainsLinearstepFunction() throws {
        let library = try VRMPipelineCache.shared.getLibrary(device: device)

        // Get all function names in the library
        let functionNames = library.functionNames

        print("=== Metallib Functions ===")
        for name in functionNames {
            print("  - \(name)")
        }

        // Verify key MToon functions exist
        XCTAssertTrue(functionNames.contains("mtoon_vertex"), "Missing mtoon_vertex function")
        XCTAssertTrue(functionNames.contains("mtoon_fragment_v2"), "Missing mtoon_fragment_v2 function")
        XCTAssertTrue(functionNames.contains("mtoon_fragment_debug"), "Missing mtoon_fragment_debug function")
        XCTAssertTrue(functionNames.contains("mtoon_debug_ramp"), "Missing mtoon_debug_ramp function")

        // Note: linearstep is inlined, so we can't directly check for it.
        // Instead, we verify the fragment function exists and test its output.
    }

    /// CRITICAL: Test that metallib is complete and contains ALL required shader functions.
    /// This test would have caught the bug where only 1 of 10 .metal files was compiled,
    /// causing the metallib to shrink from 288KB to 70KB and missing critical functions.
    func testMetallibIsComplete() throws {
        let library = try VRMPipelineCache.shared.getLibrary(device: device)
        let functionNames = Set(library.functionNames)

        // All required shader functions that must be present for rendering to work
        let requiredFunctions = [
            // MToonShader.metal
            "mtoon_vertex",
            "mtoon_fragment_v2",
            "mtoon_fragment_debug",
            "mtoon_outline_vertex",
            "mtoon_outline_fragment",
            // SkinnedShader.metal - CRITICAL for animated VRM rendering
            "skinned_mtoon_vertex",
            "skinned_vertex",
            // SpringBone compute shaders
            "springBoneReferenceStep",
            "springBoneReferenceRingChords",
            // Morph compute shaders
            "morph_accumulate_positions",
            "morph_accumulate_normals",
            // Debug shaders
            "debug_unlit_vertex",
            "debug_unlit_fragment",
            // Sprite shaders
            "sprite_vertex",
            "sprite_fragment",
        ]

        print("=== Metallib Integrity Check ===")
        print("Total functions: \(functionNames.count)")

        var missingFunctions: [String] = []
        for func_ in requiredFunctions {
            if !functionNames.contains(func_) {
                missingFunctions.append(func_)
                print("  ❌ MISSING: \(func_)")
            } else {
                print("  ✅ Found: \(func_)")
            }
        }

        // Check minimum function count. A correctly compiled metallib has ~37
        // functions (was ~41 before #127 removed 4 dead morph kernels); a broken
        // "only 1 of 10 .metal files compiled" build had ~15. The 30 floor still
        // catches gross incompleteness while accommodating the post-#127 count.
        XCTAssertGreaterThanOrEqual(
            functionNames.count,
            30,
            "Metallib has too few functions (\(functionNames.count)). Expected ~37. Did you forget to compile all .metal files? Use 'make shaders' in VRMMetalKit."
        )

        // Check all required functions are present
        XCTAssertEqual(
            missingFunctions.count,
            0,
            "Metallib is missing required functions: \(missingFunctions.joined(separator: ", ")). Run 'make shaders' to recompile all shader files."
        )
    }

    /// Expected exact set of shader functions in the bundled `VRMMetalKitShaders`
    /// library. Update this list intentionally when adding or removing shader entry
    /// points; both stale leftover kernels (e.g., from an uncleaned temp dir) and
    /// accidentally dropped functions must fail CI immediately.
    static let expectedMetallibFunctionNames: Set<String> = [
        // CosmeticComposite.metal
        "cosmetic_composite_finish",
        "cosmetic_composite_layer",
        "cosmetic_copy_base",
        "cosmetic_finalize_output",
        "cosmetic_fused_color_stack",
        // DebugShaders.metal
        "debug_alpha_probe_fragment",
        "debug_clip_space_fragment",
        "debug_clip_space_vertex",
        "debug_depth_fragment",
        "debug_joints_fragment",
        "debug_joints_weights_vertex",
        "debug_skinned_vertex",
        "debug_texture_fragment",
        "debug_unlit_fragment",
        "debug_unlit_vertex",
        "debug_weights_fragment",
        // EditorShaders.metal
        "editor_color_fragment",
        "editor_fullscreen_vertex",
        "editor_mask_fragment",
        "editor_pick_depth",
        "editor_pick_fragment",
        "editor_segment_vertex",
        "editor_selection_fragment",
        "editor_triangle_vertex",
        // HairStrandShader.metal
        "hair_strand_fragment",
        "hair_strand_mesh",
        "hair_strand_object",
        "hair_strand_shadow_mesh",
        "hair_strand_shadow_object",
        "hair_strand_skin_guides",
        // MorphAccumulate.metal
        "morph_accumulate_combined",
        "morph_accumulate_normals",
        "morph_accumulate_positions",
        "morph_accumulate_positions_block_sparse",
        "morph_accumulate_positions_block_sparse_vertex",
        "morph_accumulate_positions_vertex",
        // MToonShader.metal
        "hair_shadow_alpha_fragment",
        "hair_shadow_vertex",
        "mtoon_debug_matcap_uv",
        "mtoon_debug_nl",
        "mtoon_debug_outline_width",
        "mtoon_debug_ramp",
        "mtoon_debug_rim",
        "mtoon_depth_vertex",
        "mtoon_fragment_debug",
        "mtoon_fragment_v2",
        "mtoon_outline_fragment",
        "mtoon_outline_vertex",
        "mtoon_vertex",
        // SkinnedShader.metal
        "skinned_deform_stream",
        "skinned_deform_stream_vertex",
        "skinned_hair_shadow_vertex",
        "skinned_mtoon_depth_vertex",
        "skinned_mtoon_outline_vertex",
        "skinned_mtoon_vertex",
        "skinned_vertex",
        // SpringBone*.metal
        "springBoneReferenceRingChords",
        "springBoneReferenceStep",
        // SpriteShader.metal
        "sprite_fragment",
        "sprite_instanced_vertex",
        "sprite_premultiplied_fragment",
        "sprite_vertex",
    ]

    /// Asserts exact set equality between `MTLLibrary.functionNames` in the
    /// bundled `VRMMetalKitShaders` library and `expectedMetallibFunctionNames`,
    /// catching both stale leftover kernels and missing functions.
    func testMetallibFunctionNamesEqualExpectedList() throws {
        let library = try VRMPipelineCache.shared.getLibrary(device: device)
        let actual = Set(library.functionNames)
        let expected = Self.expectedMetallibFunctionNames

        let missing = expected.subtracting(actual).sorted()
        let unexpected = actual.subtracting(expected).sorted()

        XCTAssertEqual(
            actual,
            expected,
            "Bundled VRMMetalKitShaders function manifest mismatch. " +
            "Missing: [\(missing.joined(separator: ", "))]; " +
            "Unexpected/stale: [\(unexpected.joined(separator: ", "))]. " +
            "Run 'make shaders' and update expectedMetallibFunctionNames if intentional."
        )
    }

    /// Test metallib file size as a quick sanity check.
    /// An incomplete metallib (compiling only 1 of 10 files) was 70KB.
    /// A complete metallib should be ~280KB+.
    func testMetallibFileSizeIsReasonable() throws {
        // Find the metallib in the bundle
        guard let bundleURL = Bundle.module.url(forResource: "VRMMetalKitShaders", withExtension: "metallib") else {
            throw XCTSkip("Metallib not found in bundle")
        }

        let attributes = try FileManager.default.attributesOfItem(atPath: bundleURL.path)
        guard let fileSize = attributes[.size] as? Int else {
            throw XCTSkip("Could not get metallib file size")
        }

        print("=== Metallib File Size ===")
        print("Path: \(bundleURL.path)")
        print("Size: \(fileSize) bytes (\(fileSize / 1024)KB)")

        // Minimum expected size for complete metallib (all 10 .metal files)
        let minimumExpectedSize = 200_000  // 200KB

        XCTAssertGreaterThan(
            fileSize,
            minimumExpectedSize,
            "Metallib is too small (\(fileSize / 1024)KB). Expected >200KB. This suggests incomplete compilation. Run 'make shaders' to compile all .metal files."
        )
    }

    // MARK: - GPU Pixel Sampling Tests

    /// Test that toon shading produces SHARP boundaries (linearstep) not soft gradients (smoothstep).
    ///
    /// With toony=0.9 and linearstep formula:
    /// - Shadow boundary width = 2 * (1 - 0.9) = 0.2 in NdotL space
    /// - Transition should be sharp: few intermediate gray values
    ///
    /// With smoothstep (WRONG):
    /// - Transition would be smooth: many intermediate gray values
    func testToonShadingProducesSharpBoundaries() async throws {
        let renderer = try MToonTestRenderer(device: device, width: 128, height: 128)

        // Render a sphere with high toony value (should have sharp shadows)
        let frameData = try renderer.renderToonShadedSphere(
            toonyFactor: 0.9,
            shadingShift: 0.0,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707) // 45 degree light
        )

        // Analyze the grayscale distribution
        let histogram = analyzeGrayscaleHistogram(frameData: frameData, width: 128, height: 128)

        print("=== Toon Shading Histogram (toony=0.9) ===")
        print("Dark pixels (0-60): \(histogram.darkCount)")
        print("Mid pixels (61-77): \(histogram.midCount)")
        print("Light pixels (78-255): \(histogram.lightCount)")
        print("Mid ratio: \(histogram.midRatio)")

        // With linearstep (CORRECT): Few mid-tone pixels (sharp transition)
        // With smoothstep (WRONG): Many mid-tone pixels (gradient)
        //
        // Sharp toon shading should have < 15% mid-tones
        // Smooth gradient would have > 30% mid-tones
        XCTAssertLessThan(
            histogram.midRatio,
            0.20,
            "Toon shading has too many mid-tones (\(histogram.midRatio * 100)%). Expected sharp boundary with linearstep. Did you forget to recompile the metallib?"
        )
    }

    /// Test comparing toony=0.9 (sharp) vs toony=0.1 (soft) boundaries.
    /// Both should work, but 0.9 should be MUCH sharper.
    func testToonyFactorAffectsBoundarySharpness() async throws {
        let renderer = try MToonTestRenderer(device: device, width: 128, height: 128)

        // Render with high toony (sharp)
        let sharpFrame = try renderer.renderToonShadedSphere(
            toonyFactor: 0.9,
            shadingShift: 0.0,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707)
        )
        let sharpHistogram = analyzeGrayscaleHistogram(frameData: sharpFrame, width: 128, height: 128)

        // Render with low toony (soft gradient allowed)
        let softFrame = try renderer.renderToonShadedSphere(
            toonyFactor: 0.1,
            shadingShift: 0.0,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707)
        )
        let softHistogram = analyzeGrayscaleHistogram(frameData: softFrame, width: 128, height: 128)

        print("=== Toony Factor Comparison ===")
        print("High toony (0.9) mid-ratio: \(sharpHistogram.midRatio)")
        print("Low toony (0.1) mid-ratio: \(softHistogram.midRatio)")

        // High toony should have fewer or equal mid-tones compared to low toony
        // With ambient lighting, both may be 0 when all shade values exceed the mid bucket
        XCTAssertLessThanOrEqual(
            sharpHistogram.midRatio,
            softHistogram.midRatio,
            "High toony (0.9) should have fewer mid-tones than low toony (0.1)"
        )
    }

    /// Test that toony=1.0 doesn't cause division by zero (edge case).
    /// This was a bug where linearstep(0, 0, t) caused NaN and black screen.
    func testToonyOneDoesNotCauseDivisionByZero() async throws {
        let renderer = try MToonTestRenderer(device: device, width: 128, height: 128)

        // Render with toony=1.0 (maximum sharpness, caused division by zero)
        let frameData = try renderer.renderToonShadedSphere(
            toonyFactor: 1.0,  // This caused linearstep(0, 0, t) = NaN
            shadingShift: 0.0,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707)
        )

        let brightness = averageBrightness(frameData: frameData, width: 128, height: 128)

        print("=== Toony=1.0 Edge Case Test ===")
        print("Average brightness: \(brightness)")

        // Should NOT be zero (black) or NaN
        XCTAssertFalse(brightness.isNaN, "toony=1.0 caused NaN (division by zero)")
        XCTAssertGreaterThan(brightness, 0.1, "toony=1.0 caused black screen")
        XCTAssertLessThan(brightness, 0.9, "toony=1.0 caused white screen")
    }

    /// Test MToon lighting output at half-precision boundary cases:
    /// - HDR light intensity near 65504 (half-precision limit)
    /// - Extremely low shadingToonyFactor (0.01)
    /// - Ambient light intensity near 65504
    func testHalfPrecisionLightingBoundaries() async throws {
        let renderer = try MToonTestRenderer(device: device, width: 128, height: 128)

        // Render with extreme HDR values to verify clamping protects against half-precision overflow (Inf/NaN)
        let frameData = try renderer.renderToonShadedSphere(
            toonyFactor: 0.01, // extremely low shadingToonyFactor
            shadingShift: 0.0,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707),
            lightColor: SIMD3<Float>(1.0, 1.0, 1.0),
            lightIntensity: 65000.0, // Near half-precision max
            ambientColor: SIMD3<Float>(1000.0, 1000.0, 1000.0) // Extreme ambient
        )

        let brightness = averageBrightness(frameData: frameData, width: 128, height: 128)

        print("=== Half Precision Lighting Boundary Test ===")
        print("Average brightness under extreme HDR: \(brightness)")

        // The sphere should be fully saturated white due to clamp and saturate() in shader, but NOT NaN/black (0.0) or corrupted.
        // Average brightness of 0.44 reflects a fully saturated white sphere against the dark clear background (0.2).
        XCTAssertFalse(brightness.isNaN, "Extreme lighting caused NaN")
        XCTAssertGreaterThan(brightness, 0.40, "Sphere should be fully saturated white")
    }

    /// Test that shading shift moves the shadow boundary position.
    func testShadingShiftMovesBoundary() async throws {
        let renderer = try MToonTestRenderer(device: device, width: 128, height: 128)

        // Render with no shift (angled light creates visible shadow boundary)
        let noShiftFrame = try renderer.renderToonShadedSphere(
            toonyFactor: 0.9,
            shadingShift: 0.0,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707)
        )
        let noShiftBrightness = averageBrightness(frameData: noShiftFrame, width: 128, height: 128)

        // Render with positive shift (more lit area)
        let positiveShiftFrame = try renderer.renderToonShadedSphere(
            toonyFactor: 0.9,
            shadingShift: 0.3,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707)
        )
        let positiveShiftBrightness = averageBrightness(frameData: positiveShiftFrame, width: 128, height: 128)

        // Render with negative shift (more shadow area)
        let negativeShiftFrame = try renderer.renderToonShadedSphere(
            toonyFactor: 0.9,
            shadingShift: -0.3,
            lightDirection: SIMD3<Float>(0.5, 0.5, 0.707)
        )
        let negativeShiftBrightness = averageBrightness(frameData: negativeShiftFrame, width: 128, height: 128)

        print("=== Shading Shift Comparison ===")
        print("No shift brightness: \(noShiftBrightness)")
        print("Positive shift (+0.3) brightness: \(positiveShiftBrightness)")
        print("Negative shift (-0.3) brightness: \(negativeShiftBrightness)")

        // Positive shift should make image brighter (more lit area)
        XCTAssertGreaterThan(
            positiveShiftBrightness,
            noShiftBrightness,
            "Positive shading shift should increase brightness"
        )

        // Negative shift should make image darker (more shadow)
        XCTAssertLessThan(
            negativeShiftBrightness,
            noShiftBrightness,
            "Negative shading shift should decrease brightness"
        )
    }

    // MARK: - Helper Functions

    /// MToonShader.metal plus the shared header it includes.
    private func shaderSourceData(mainPath: String) throws -> Data {
        let main = URL(fileURLWithPath: mainPath)
        let header = main.deletingLastPathComponent().appendingPathComponent("MToonShared.h")
        return try Data(contentsOf: main) + Data(contentsOf: header)
    }

    private func findShaderSourcePath() -> String? {
        // Try environment variable first
        if let envPath = ProcessInfo.processInfo.environment["VRM_SHADER_PATH"],
           FileManager.default.fileExists(atPath: envPath) {
            return envPath
        }

        // From test file location (relative path resolution)
        let relativePath = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/VRMMetalKit/Shaders/MToonShader.metal")
            .path

        if FileManager.default.fileExists(atPath: relativePath) {
            return relativePath
        }

        return nil
    }

    struct GrayscaleHistogram {
        // After #205 (1/π BRDF Lambert on direct lighting) the test rig's lit
        // hemisphere lands near 0.348 linear (~89 in 8-bit linear), the shadow
        // hemisphere near 0.126 (~32), and the clear background at 0.2 (~51).
        // Pick bucket boundaries that put lit pixels in `light`, shadow pixels
        // in `dark`, and ONLY the toon-ramp transition band in `mid` — that
        // keeps the sharpness signal the bucketed-histogram test depends on.
        let darkCount: Int      // 0-60   (background + shadow side)
        let midCount: Int       // 61-77  (transition band)
        let lightCount: Int     // 78-255 (lit hemisphere)
        let totalPixels: Int

        var midRatio: Float {
            guard totalPixels > 0 else { return 0 }
            return Float(midCount) / Float(totalPixels)
        }
    }

    private func analyzeGrayscaleHistogram(frameData: Data, width: Int, height: Int) -> GrayscaleHistogram {
        var darkCount = 0
        var midCount = 0
        var lightCount = 0

        let bytes = [UInt8](frameData)
        let pixelCount = width * height

        for i in 0..<pixelCount {
            let offset = i * 4
            guard offset + 2 < bytes.count else { continue }

            // BGRA format - convert to grayscale
            let b = Float(bytes[offset])
            let g = Float(bytes[offset + 1])
            let r = Float(bytes[offset + 2])
            let gray = UInt8((r * 0.299 + g * 0.587 + b * 0.114))

            if gray <= 60 {
                darkCount += 1
            } else if gray >= 78 {
                lightCount += 1
            } else {
                midCount += 1
            }
        }

        return GrayscaleHistogram(
            darkCount: darkCount,
            midCount: midCount,
            lightCount: lightCount,
            totalPixels: pixelCount
        )
    }

    private func averageBrightness(frameData: Data, width: Int, height: Int) -> Float {
        let bytes = [UInt8](frameData)
        let pixelCount = width * height
        var total: Float = 0

        for i in 0..<pixelCount {
            let offset = i * 4
            guard offset + 2 < bytes.count else { continue }

            let b = Float(bytes[offset])
            let g = Float(bytes[offset + 1])
            let r = Float(bytes[offset + 2])
            let gray = (r * 0.299 + g * 0.587 + b * 0.114) / 255.0
            total += gray
        }

        return total / Float(pixelCount)
    }
}

// MARK: - MToon Test Renderer

/// Minimal renderer for testing MToon shader output
final class MToonTestRenderer {
    let device: MTLDevice
    let commandQueue: MTLCommandQueue
    let pipelineState: MTLRenderPipelineState
    let colorTexture: MTLTexture
    let depthTexture: MTLTexture
    let width: Int
    let height: Int

    // Sphere geometry
    let vertexBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    let indexCount: Int

    init(device: MTLDevice, width: Int, height: Int) throws {
        self.device = device
        self.width = width
        self.height = height

        guard let queue = device.makeCommandQueue() else {
            throw TestError.commandQueueCreationFailed
        }
        self.commandQueue = queue

        // Create render target textures
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: width,
            height: height,
            mipmapped: false
        )
        colorDesc.usage = [.renderTarget, .shaderRead]
        colorDesc.storageMode = .shared

        guard let colorTex = device.makeTexture(descriptor: colorDesc) else {
            throw TestError.textureCreationFailed
        }
        self.colorTexture = colorTex

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        depthDesc.usage = [.renderTarget]
        depthDesc.storageMode = .private

        guard let depthTex = device.makeTexture(descriptor: depthDesc) else {
            throw TestError.textureCreationFailed
        }
        self.depthTexture = depthTex

        // Create pipeline using VRMPipelineCache
        let library = try VRMPipelineCache.shared.getLibrary(device: device)

        guard let vertexFunc = library.makeFunction(name: "mtoon_vertex") else {
            throw TestError.shaderFunctionNotFound
        }
        // mtoon_fragment_v2 carries [[function_constant]] flags (#193), so it must
        // be specialized with constant values before it can build a pipeline.
        let fragmentFunc = try library.makeFunction(
            name: "mtoon_fragment_v2",
            constantValues: MToonFunctionConstantKey.fallback.makeFunctionConstantValues())

        let pipelineDesc = MTLRenderPipelineDescriptor()
        pipelineDesc.vertexFunction = vertexFunc
        pipelineDesc.fragmentFunction = fragmentFunc
        pipelineDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipelineDesc.depthAttachmentPixelFormat = .depth32Float

        // Vertex descriptor matching VRMVertex
        let vertexDescriptor = MTLVertexDescriptor()
        vertexDescriptor.attributes[0].format = .float3  // position
        vertexDescriptor.attributes[0].offset = 0
        vertexDescriptor.attributes[0].bufferIndex = 0
        vertexDescriptor.attributes[1].format = .float3  // normal
        vertexDescriptor.attributes[1].offset = MemoryLayout<SIMD3<Float>>.stride
        vertexDescriptor.attributes[1].bufferIndex = 0
        vertexDescriptor.attributes[2].format = .float2  // texCoord
        vertexDescriptor.attributes[2].offset = MemoryLayout<SIMD3<Float>>.stride * 2
        vertexDescriptor.attributes[2].bufferIndex = 0
        vertexDescriptor.attributes[3].format = .float4  // color
        vertexDescriptor.attributes[3].offset = MemoryLayout<SIMD3<Float>>.stride * 2 + MemoryLayout<SIMD2<Float>>.stride
        vertexDescriptor.attributes[3].bufferIndex = 0
        vertexDescriptor.layouts[0].stride = MemoryLayout<VRMVertex>.stride

        pipelineDesc.vertexDescriptor = vertexDescriptor

        self.pipelineState = try device.makeRenderPipelineState(descriptor: pipelineDesc)

        // Create sphere geometry
        let (vertices, indices) = Self.createSphere(radius: 0.5, segments: 32)

        guard let vbuf = device.makeBuffer(bytes: vertices, length: vertices.count * MemoryLayout<VRMVertex>.stride, options: .storageModeShared),
              let ibuf = device.makeBuffer(bytes: indices, length: indices.count * MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
            throw TestError.bufferCreationFailed
        }

        self.vertexBuffer = vbuf
        self.indexBuffer = ibuf
        self.indexCount = indices.count
    }

    func renderToonShadedSphere(
        toonyFactor: Float,
        shadingShift: Float,
        lightDirection: SIMD3<Float>,
        lightColor: SIMD3<Float> = SIMD3<Float>(1, 1, 1),
        lightIntensity: Float? = nil,
        ambientColor: SIMD3<Float> = SIMD3<Float>(0.1, 0.1, 0.1)
    ) throws -> Data {
        guard let commandBuffer = commandQueue.makeCommandBuffer() else {
            throw TestError.commandBufferCreationFailed
        }

        let renderPassDesc = MTLRenderPassDescriptor()
        renderPassDesc.colorAttachments[0].texture = colorTexture
        renderPassDesc.colorAttachments[0].loadAction = .clear
        renderPassDesc.colorAttachments[0].storeAction = .store
        renderPassDesc.colorAttachments[0].clearColor = MTLClearColor(red: 0.2, green: 0.2, blue: 0.2, alpha: 1.0)
        renderPassDesc.depthAttachment.texture = depthTexture
        renderPassDesc.depthAttachment.loadAction = .clear
        renderPassDesc.depthAttachment.storeAction = .dontCare
        renderPassDesc.depthAttachment.clearDepth = 1.0

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: renderPassDesc) else {
            throw TestError.encoderCreationFailed
        }

        encoder.setRenderPipelineState(pipelineState)
        encoder.setCullMode(.back)
        encoder.setFrontFacing(.counterClockwise)

        // Create uniforms
        var uniforms = Uniforms()
        uniforms.modelMatrix = matrix_identity_float4x4
        uniforms.viewMatrix = simd_float4x4(translation: SIMD3<Float>(0, 0, -2))
        uniforms.projectionMatrix = simd_float4x4(
            perspectiveWithAspect: Float(width) / Float(height),
            fovy: Float.pi / 4,
            near: 0.1,
            far: 100
        )
        uniforms.normalMatrix = matrix_identity_float4x4
        uniforms.lightDirection = normalize(lightDirection)
        uniforms.lightColor = lightColor
        if let lightIntensity = lightIntensity {
            uniforms.lightColor_packed.w = lightIntensity
        }
        uniforms.ambientColor = ambientColor
        uniforms.light1Color = SIMD3<Float>(0, 0, 0)
        uniforms.light2Color = SIMD3<Float>(0, 0, 0)
        uniforms.lightNormalizationFactor = 1.0

        // Create MToon material uniforms
        var material = MToonMaterialUniforms()
        material.baseColorFactor = SIMD4<Float>(1, 1, 1, 1)  // White
        material.shadeColorFactor = SIMD3<Float>(0.3, 0.3, 0.3)  // Dark gray shade
        material.shadingToonyFactor = toonyFactor
        material.shadingShiftFactor = shadingShift
        material.giEqualizationFactor = 0.0

        encoder.setVertexBuffer(vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        encoder.setVertexBytes(&material, length: MemoryLayout<MToonMaterialUniforms>.stride, index: 8)

        // Set hasMorphed flag to 0 (no morphs)
        var hasMorphed: UInt32 = 0
        encoder.setVertexBytes(&hasMorphed, length: MemoryLayout<UInt32>.stride, index: 22)

        // Create dummy morph buffer (required by shader)
        var dummyMorph = SIMD3<Float>(0, 0, 0)
        encoder.setVertexBytes(&dummyMorph, length: MemoryLayout<SIMD3<Float>>.stride, index: 20)

        encoder.setFragmentBytes(&material, length: MemoryLayout<MToonMaterialUniforms>.stride, index: 8)
        encoder.setFragmentBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)

        // Create 1x1 white texture for baseColorTexture
        let texDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
        texDesc.usage = .shaderRead
        guard let whiteTex = device.makeTexture(descriptor: texDesc) else {
            throw TestError.textureCreationFailed
        }
        var whitePixel: [UInt8] = [255, 255, 255, 255]
        whiteTex.replace(region: MTLRegion(origin: MTLOrigin(x: 0, y: 0, z: 0), size: MTLSize(width: 1, height: 1, depth: 1)), mipmapLevel: 0, withBytes: &whitePixel, bytesPerRow: 4)

        // Bind textures (all slots need something)
        for i in 0..<8 {
            encoder.setFragmentTexture(whiteTex, index: i)
        }

        // Create sampler
        let samplerDesc = MTLSamplerDescriptor()
        samplerDesc.minFilter = .linear
        samplerDesc.magFilter = .linear
        guard let sampler = device.makeSamplerState(descriptor: samplerDesc) else {
            throw TestError.samplerCreationFailed
        }
        encoder.setFragmentSamplerState(sampler, index: 0)

        encoder.drawIndexedPrimitives(
            type: .triangle,
            indexCount: indexCount,
            indexType: .uint32,
            indexBuffer: indexBuffer,
            indexBufferOffset: 0
        )

        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()

        // Read back pixels
        let bytesPerRow = width * 4
        let dataSize = bytesPerRow * height
        var pixelData = Data(count: dataSize)

        pixelData.withUnsafeMutableBytes { ptr in
            colorTexture.getBytes(
                ptr.baseAddress!,
                bytesPerRow: bytesPerRow,
                from: MTLRegion(origin: MTLOrigin(x: 0, y: 0, z: 0), size: MTLSize(width: width, height: height, depth: 1)),
                mipmapLevel: 0
            )
        }

        return pixelData
    }

    private static func createSphere(radius: Float, segments: Int) -> ([VRMVertex], [UInt32]) {
        var vertices: [VRMVertex] = []
        var indices: [UInt32] = []

        for lat in 0...segments {
            let theta = Float(lat) * Float.pi / Float(segments)
            let sinTheta = sin(theta)
            let cosTheta = cos(theta)

            for lon in 0...segments {
                let phi = Float(lon) * 2 * Float.pi / Float(segments)
                let sinPhi = sin(phi)
                let cosPhi = cos(phi)

                let x = cosPhi * sinTheta
                let y = cosTheta
                let z = sinPhi * sinTheta

                let position = SIMD3<Float>(x * radius, y * radius, z * radius)
                let normal = SIMD3<Float>(x, y, z)
                let texCoord = SIMD2<Float>(Float(lon) / Float(segments), Float(lat) / Float(segments))

                vertices.append(VRMVertex(
                    position: position,
                    normal: normal,
                    texCoord: texCoord,
                    color: SIMD4<Float>(1, 1, 1, 1)
                ))
            }
        }

        for lat in 0..<segments {
            for lon in 0..<segments {
                let first = UInt32(lat * (segments + 1) + lon)
                let second = first + UInt32(segments + 1)

                indices.append(first)
                indices.append(second)
                indices.append(first + 1)

                indices.append(second)
                indices.append(second + 1)
                indices.append(first + 1)
            }
        }

        return (vertices, indices)
    }

    enum TestError: Error {
        case commandQueueCreationFailed
        case textureCreationFailed
        case shaderFunctionNotFound
        case bufferCreationFailed
        case commandBufferCreationFailed
        case encoderCreationFailed
        case samplerCreationFailed
    }
}

// MARK: - Matrix Helpers

extension simd_float4x4 {
    init(translation: SIMD3<Float>) {
        self.init(
            SIMD4<Float>(1, 0, 0, 0),
            SIMD4<Float>(0, 1, 0, 0),
            SIMD4<Float>(0, 0, 1, 0),
            SIMD4<Float>(translation.x, translation.y, translation.z, 1)
        )
    }

    init(perspectiveWithAspect aspect: Float, fovy: Float, near: Float, far: Float) {
        let yScale = 1 / tan(fovy * 0.5)
        let xScale = yScale / aspect
        let zRange = far - near
        let zScale = -(far + near) / zRange
        let wzScale = -2 * far * near / zRange

        self.init(
            SIMD4<Float>(xScale, 0, 0, 0),
            SIMD4<Float>(0, yScale, 0, 0),
            SIMD4<Float>(0, 0, zScale, -1),
            SIMD4<Float>(0, 0, wzScale, 0)
        )
    }
}
