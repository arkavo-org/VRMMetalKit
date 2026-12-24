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
#if os(macOS)
import IOKit
#endif
import Metal
import QuartzCore
import simd
import VRMMetalKit

// MARK: - CLI

struct BenchmarkOptions {
    var mode: String = "render"
    var inputPath: String = ""
    var vrmaPath: String? = nil
    var frames: Int = 500
    var warmup: Int = 30
    var width: Int = 1024
    var height: Int = 1024
    var sampleCount: Int = 1
    var fps: Double = 60
    var label: String = "baseline"
    var loadingPreset: String = "default"
    var outlineWidthFactor: Float = 1.0
    var outlineScale: Float = 1.0
    var outlineMinPixels: Float = 0
    var hairHighlight: Bool = false
    var ssao: Bool = false
    var contactShadow: Bool = false
    var materialFinish: Bool = false
    var enableSpringBone: Bool = false
    var wireframe: Bool = false
    var depthPrepass: Bool = false
    var lighting: String = "standard"
    var debugUVs: Int32 = 0
    var cameraOffsetY: Float = 0  // Shift camera target/eye in Y to push avatar off-screen for cull tests
    var springBoneQuality: String = "ultra"  // off, low, medium, high, ultra
    var fixedStep: Bool = false
    var skipPreDrawTransform: Bool = false   // opt out of renderer's safety-net root transform pass
    var jsonOutPath: String? = nil           // --json [PATH]; nil = no JSON, "-" = stdout
    var baselinePath: String? = nil          // --baseline FILE
    var thresholdMedianPct: Double = 10.0    // --threshold MEDIAN:P95
    var thresholdP95Pct: Double = 15.0
    var archiveDir: String? = nil            // --archive-dir DIR (pipeline mode)
    var avatarCount: Int = 1                  // --avatar-count N (Game of Mods multi-avatar)
    var avatarSpacing: Float = 1.2            // --avatar-spacing M (meters between avatars)
    var visionOSSubmit: String = "preferred"  // preferred | host
    var visionOSViews: Int = 2
    var crowdPolicy: String = "full"          // --crowd-policy full | balanced
    var crowdSubmit: String = "shared"        // --crowd-submit shared | individual
    var crowdLayout: String = "grid"          // --crowd-layout grid | stack
    var crowdLoad: String = "instance"        // --crowd-load instance | separate
    var framesInFlight: Int = 3               // --frames-in-flight 1...3 (crowd mode)
    var paced: Bool = false                   // --paced (crowd mode)
    var backgroundGPUMilliseconds: Double = 0 // --background-gpu-ms MS (crowd mode)
    var movingExpression: Bool = false        // --moving-expression (crowd mode)
    var vertexStageDeformation: Bool = false  // --vertex-stage-deformation
}

extension BenchmarkOptions {
    /// Renderer-config switches for the opt-in surface features.
    func applySurfaceFeatures(to config: inout RendererConfig) {
        config.enableMaterialFinish = materialFinish
        config.hairHighlight = HairHighlightConfig(isEnabled: hairHighlight)
        config.enableSSAO = ssao
        config.enableContactShadows = contactShadow
        config.vertexStageDeformation = vertexStageDeformation
    }

    var effectiveOutlineScale: Float {
        outlineWidthFactor * outlineScale
    }

    /// Outline settings that live on the renderer rather than its config.
    func applyOutlineFeatures(to renderer: VRMRenderer) {
        renderer.outlineScale = effectiveOutlineScale
        renderer.outlineMinimumPixels = outlineMinPixels
    }

    /// Record non-default settings that change the work performed by each mode.
    var enabledFeatureLabels: [String] {
        var labels: [String] = []
        if materialFinish { labels.append("materialFinish") }
        if hairHighlight { labels.append("hairHighlight") }
        if ssao { labels.append("creaseAO") }
        if contactShadow { labels.append("contactShadow") }
        if vertexStageDeformation { labels.append("vertexStageDeformation") }
        if paced { labels.append("paced") }
        if movingExpression { labels.append("movingExpression") }
        if backgroundGPUMilliseconds > 0 { labels.append("backgroundGPU=\(backgroundGPUMilliseconds)ms") }
        if effectiveOutlineScale != 1 { labels.append("outlineScale=\(effectiveOutlineScale)") }
        if outlineMinPixels != 0 { labels.append("outlineMinPixels=\(outlineMinPixels)") }
        if mode == "render" || mode == "visionos" {
            if enableSpringBone { labels.append("springBone") }
            if skipPreDrawTransform { labels.append("skipPreDraw") }
            if depthPrepass { labels.append("depthPrepass") }
            if wireframe { labels.append("wireframe") }
            if debugUVs != 0 { labels.append("debugUVs=\(debugUVs)") }
            if cameraOffsetY != 0 { labels.append("cameraOffsetY=\(cameraOffsetY)") }
        }
        if mode == "visionos" {
            labels.append("views=\(visionOSViews)")
            labels.append("submit=\(visionOSSubmit)")
        }
        if mode == "render" {
            if fixedStep { labels.append("fixedStep") }
            if avatarCount > 1 { labels.append("avatars=\(avatarCount),spacing=\(avatarSpacing)") }
        }
        if (mode == "render" || mode == "animation") && fps != 60 { labels.append("fps=\(fps)") }
        return labels
    }
}

func usage() {
    print("""
    Usage: VRMBenchmark <path-to-vrm> [options]
           VRMBenchmark --render-summary A.json B.json C.json (--json OUT | --baseline REF)

    Runs N frames of drawOffscreen against a VRM model and reports
    CPU frame-time percentiles plus renderer counters.

    Options:
      --vrma PATH      Optional VRMA animation file; enables per-frame
                       animation playback so skinning and spring physics
                       do real work each frame (recommended).
      --mode NAME      Benchmark mode: render, animation, transforms, load,
                       pipeline, visionos, crowd (default render). 'pipeline' needs
                       no input model. 'visionos' is a stereo reverse-Z
                       compositor-shaped offscreen path (see --visionos-submit).
      --loading NAME   Loading options preset: default, safe, or max
                       (default default).
      --frames N       Number of measured frames (default 500)
      --warmup N       Warm-up frames (default 30)
      --fps N          Animation playback rate in frames/sec (default 60)
      --fixed-step     Step spring-bone physics by 1/fps per frame instead of
                       wall-clock time (renderer.simulationDeltaTime); without
                       it an unpaced offline loop runs near-zero substeps
      --width W        Render width  (default 1024)
      --height H       Render height (default 1024)
      --sample-count N MSAA sample count (default 1)
      --outline-width N Global MToon outline width (default 0.02, use 0 to disable)
      --outline-scale N Explicit authored-width multiplier, 1.0 = authored
      --outline-min-pixels N Minimum screen-space outline width in pixels
      --hair-highlight  Enable the opt-in anisotropic hair band
      --ssao            Enable the opt-in screen-space crease AO
      --contact-shadow  Enable the opt-in soft contact shadow
      --material-finish Enable the opt-in glTF metallic/roughness finish
      --spring-bone    Enable GPU spring-bone physics during render mode
      --spring-bone-quality NAME  off|low|medium|high|ultra (default ultra)
      --skip-pre-draw  Set renderer.skipPreDrawTransformUpdate=true (opts out of safety-net hierarchy walk)
      --wireframe      Enable wireframe rendering during render mode
      --lighting MODE  Lighting mode: standard, single, ambient (default standard)
      --debug-uvs N    Set renderer debugUVs mode for fragment isolation (default 0)
      --label NAME     Tag printed in the report header (default "baseline")
      --json [PATH]    Emit a machine-readable JSON report. With a path, writes
                       to that file; without (or "-"), writes to stdout after
                       the human report.
      --baseline FILE  Compare the current run against a previously-emitted
                       JSON report. Prints a delta table; exits 1 if any gated
                       metric regresses past --threshold.
      --threshold M:P  Regression thresholds as "MEDIAN:P95" percent
                       (default 10:15 → median +10 %, p95 +15 %).
      --archive-dir D  (pipeline mode) Persist compiled pipelines to an on-disk
                       binary archive in D. Run twice with the same D to compare
                       a cold first launch against a warm archive-loaded relaunch.
      --avatar-count N  Number of avatars to render (default 1).
                         N copies of the model are placed in a row; tests
                         multi-avatar throughput for Game of Mods.
      --avatar-spacing M Distance between avatars in meters (default 1.2).
      --crowd-policy P full or balanced (8 nearest at full quality; the rest
                       sample animation at 30 Hz, use low physics and freeze
                       morphs). Crowd mode only. Default full.
      --crowd-submit S shared (one pass) or individual (one pass per avatar,
                       same order). Default shared.
      --crowd-layout L grid or stack (overdraw stress). Default grid.
      --crowd-load L   instance (VRMInstances of one VRMAsset) or separate
                       (one load per avatar). Default instance.
      --frames-in-flight N  1...3 command buffers in flight (crowd mode,
                       default 3). Physics advances by 1/fps per frame.
      --paced          Submit one frame every 1/fps seconds (crowd mode).
      --moving-expression  Change an expression every frame, so morphs run
                       every frame (crowd mode).
      --background-gpu-ms MS  Keep another queue busy with compute command
                       buffers of about MS milliseconds (crowd mode).
      --vertex-stage-deformation  Set RendererConfig.vertexStageDeformation.
      --visionos-submit S  preferred (simulate once, raster per eye) or
                         host (one drawOffscreen per eye). Default preferred.
      --visionos-views N Stereo view count for --mode visionos (default 2).

    Recommended invocation:
      swift run -c release VRMBenchmark <vrm-path> --vrma <vrma-path> --frames 500

    Env fallback: if no <path> argument is given, AVATAR_SAMPLE_A is used.
    """)
}

func parseArguments() -> BenchmarkOptions? {
    var opts = BenchmarkOptions()
    let args = Array(CommandLine.arguments.dropFirst())

    var i = 0
    // Reads the value following a value-flag, returns nil if the flag was
    // the last token so we fail cleanly instead of index-out-of-range.
    func nextValue(for flag: String) -> String? {
        i += 1
        guard i < args.count else {
            print("ERROR: missing value for \(flag)")
            return nil
        }
        return args[i]
    }

    while i < args.count {
        let a = args[i]
        switch a {
        case "-h", "--help":
            usage(); return nil
        case "--frames":
            guard let v = nextValue(for: a) else { return nil }
            opts.frames = Int(v) ?? opts.frames
        case "--mode":
            guard let v = nextValue(for: a) else { return nil }
            opts.mode = v.lowercased()
        case "--warmup":
            guard let v = nextValue(for: a) else { return nil }
            opts.warmup = Int(v) ?? opts.warmup
        case "--width":
            guard let v = nextValue(for: a) else { return nil }
            opts.width = Int(v) ?? opts.width
        case "--height":
            guard let v = nextValue(for: a) else { return nil }
            opts.height = Int(v) ?? opts.height
        case "--sample-count":
            guard let v = nextValue(for: a) else { return nil }
            opts.sampleCount = Int(v) ?? opts.sampleCount
        case "--outline-width":
            guard let v = nextValue(for: a) else { return nil }
            guard let w = Float(v), w.isFinite, w >= 0 else {
                print("ERROR: --outline-width expects a non-negative number, got '\(v)'")
                return nil
            }
            opts.outlineWidthFactor = w / 0.02
        case "--outline-scale":
            guard let v = nextValue(for: a) else { return nil }
            guard let scale = Float(v), scale.isFinite, scale >= 0 else {
                print("ERROR: --outline-scale expects a non-negative number, got '\(v)'")
                return nil
            }
            opts.outlineScale = scale
        case "--outline-min-pixels":
            guard let v = nextValue(for: a) else { return nil }
            guard let pixels = Float(v), pixels.isFinite, pixels >= 0 else {
                print("ERROR: --outline-min-pixels expects a non-negative number, got '\(v)'")
                return nil
            }
            opts.outlineMinPixels = pixels
        case "--hair-highlight":
            opts.hairHighlight = true
        case "--ssao":
            opts.ssao = true
        case "--contact-shadow":
            opts.contactShadow = true
        case "--material-finish":
            opts.materialFinish = true
        case "--fixed-step":
            opts.fixedStep = true
        case "--spring-bone":
            opts.enableSpringBone = true
        case "--wireframe":
            opts.wireframe = true
        case "--depth-prepass":
            opts.depthPrepass = true
        case "--lighting":
            guard let v = nextValue(for: a) else { return nil }
            opts.lighting = v.lowercased()
        case "--debug-uvs":
            guard let v = nextValue(for: a) else { return nil }
            opts.debugUVs = Int32(v) ?? opts.debugUVs
        case "--camera-offset-y":
            guard let v = nextValue(for: a) else { return nil }
            opts.cameraOffsetY = Float(v) ?? opts.cameraOffsetY
        case "--spring-bone-quality":
            guard let v = nextValue(for: a) else { return nil }
            opts.springBoneQuality = v.lowercased()
        case "--skip-pre-draw":
            opts.skipPreDrawTransform = true
        case "--vrma":
            guard let v = nextValue(for: a) else { return nil }
            opts.vrmaPath = v
        case "--fps":
            guard let v = nextValue(for: a) else { return nil }
            opts.fps = Double(v) ?? opts.fps
        case "--label":
            guard let v = nextValue(for: a) else { return nil }
            opts.label = v
        case "--loading":
            guard let v = nextValue(for: a) else { return nil }
            opts.loadingPreset = v.lowercased()
        case "--json":
            // Optional path argument: present and not another flag → file path.
            // Absent or "-" → stdout.
            if i + 1 < args.count, !args[i + 1].hasPrefix("--") {
                i += 1
                opts.jsonOutPath = args[i]
            } else {
                opts.jsonOutPath = "-"
            }
        case "--baseline":
            guard let v = nextValue(for: a) else { return nil }
            opts.baselinePath = v
        case "--archive-dir":
            guard let v = nextValue(for: a) else { return nil }
            opts.archiveDir = v
        case "--avatar-count":
            guard let v = nextValue(for: a) else { return nil }
            opts.avatarCount = max(1, Int(v) ?? 1)
        case "--avatar-spacing":
            guard let v = nextValue(for: a) else { return nil }
            opts.avatarSpacing = Float(v) ?? 1.2
        case "--visionos-submit":
            guard let v = nextValue(for: a) else { return nil }
            opts.visionOSSubmit = v.lowercased()
        case "--visionos-views":
            guard let v = nextValue(for: a) else { return nil }
            opts.visionOSViews = max(1, Int(v) ?? 2)
        case "--crowd-policy":
            guard let v = nextValue(for: a) else { return nil }
            opts.crowdPolicy = v.lowercased()
        case "--crowd-submit":
            guard let v = nextValue(for: a) else { return nil }
            opts.crowdSubmit = v.lowercased()
        case "--crowd-layout":
            guard let v = nextValue(for: a) else { return nil }
            opts.crowdLayout = v.lowercased()
        case "--crowd-load":
            guard let v = nextValue(for: a) else { return nil }
            opts.crowdLoad = v.lowercased()
        case "--paced":
            opts.paced = true
        case "--moving-expression":
            opts.movingExpression = true
        case "--vertex-stage-deformation":
            opts.vertexStageDeformation = true
        case "--background-gpu-ms":
            guard let v = nextValue(for: a) else { return nil }
            opts.backgroundGPUMilliseconds = Double(v) ?? 0
        case "--frames-in-flight":
            guard let v = nextValue(for: a) else { return nil }
            opts.framesInFlight = Int(v) ?? 0
        case "--threshold":
            guard let v = nextValue(for: a) else { return nil }
            let parts = v.split(separator: ":").map(String.init)
            guard parts.count == 2,
                  let m = Double(parts[0]), let p = Double(parts[1]) else {
                FileHandle.standardError.write(Data("ERROR: --threshold expects MEDIAN:P95, got '\(v)'\n".utf8))
                return nil
            }
            opts.thresholdMedianPct = m
            opts.thresholdP95Pct = p
        default:
            if opts.inputPath.isEmpty && !a.hasPrefix("--") {
                opts.inputPath = a
            }
        }
        i += 1
    }

    guard (1...3).contains(opts.framesInFlight),
          ["full", "balanced"].contains(opts.crowdPolicy),
          ["shared", "individual"].contains(opts.crowdSubmit),
          ["grid", "stack"].contains(opts.crowdLayout),
          ["instance", "separate"].contains(opts.crowdLoad) else {
        FileHandle.standardError.write(Data("ERROR: invalid crowd option (see --help)\n".utf8))
        return nil
    }

    if opts.inputPath.isEmpty && opts.mode != "pipeline" {
        if let envPath = ProcessInfo.processInfo.environment["AVATAR_SAMPLE_A"] {
            opts.inputPath = envPath
        } else {
            usage(); return nil
        }
    }
    return opts
}

// MARK: - Math helpers (duplicated from VRMRender/main.swift to keep target standalone)

func lookAtMatrix(eye: SIMD3<Float>, center: SIMD3<Float>, up: SIMD3<Float>) -> matrix_float4x4 {
    let f = simd_normalize(center - eye)
    let s = simd_normalize(simd_cross(f, up))
    let u = simd_cross(s, f)
    var r = matrix_float4x4(diagonal: SIMD4<Float>(1, 1, 1, 1))
    r.columns.0 = SIMD4<Float>(s.x, u.x, -f.x, 0)
    r.columns.1 = SIMD4<Float>(s.y, u.y, -f.y, 0)
    r.columns.2 = SIMD4<Float>(s.z, u.z, -f.z, 0)
    r.columns.3 = SIMD4<Float>(-simd_dot(s, eye), -simd_dot(u, eye), simd_dot(f, eye), 1)
    return r
}

func perspectiveMatrix(fovRadians: Float, aspect: Float, near: Float, far: Float) -> matrix_float4x4 {
    let t = tan(fovRadians / 2)
    var r = matrix_float4x4()
    r.columns.0 = SIMD4<Float>(1 / (aspect * t), 0, 0, 0)
    r.columns.1 = SIMD4<Float>(0, 1 / t, 0, 0)
    r.columns.2 = SIMD4<Float>(0, 0, -(far + near) / (far - near), -1)
    r.columns.3 = SIMD4<Float>(0, 0, -(2 * far * near) / (far - near), 0)
    return r
}

// MARK: - Statistics

struct FrameStats {
    let count: Int
    let minMs: Double
    let maxMs: Double
    let meanMs: Double
    let medianMs: Double
    let p95Ms: Double
    let p99Ms: Double
    let stddevMs: Double

    static func compute(_ samples: [Double]) -> FrameStats {
        precondition(!samples.isEmpty)
        let sorted = samples.sorted()
        let n = sorted.count
        let mean = sorted.reduce(0, +) / Double(n)
        let variance = sorted.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(n)
        func pct(_ p: Double) -> Double {
            let idx = min(n - 1, max(0, Int((p * Double(n - 1)).rounded())))
            return sorted[idx]
        }
        return FrameStats(
            count: n,
            minMs: sorted.first!,
            maxMs: sorted.last!,
            meanMs: mean,
            medianMs: pct(0.50),
            p95Ms: pct(0.95),
            p99Ms: pct(0.99),
            stddevMs: sqrt(variance)
        )
    }
}

struct RenderFrameSample {
    let animationMs: Double
    let encodeMs: Double
    let waitMs: Double
    let totalMs: Double
}

/// Validate the buffer after its normal retirement, without adding an extra GPU wait.
func measuredGPUTime(_ buffer: MTLCommandBuffer) -> Double {
    let milliseconds = (buffer.gpuEndTime - buffer.gpuStartTime) * 1000
    guard buffer.status == .completed, milliseconds.isFinite, milliseconds > 0 else {
        print("ERROR: invalid GPU sample. \(buffer.error?.localizedDescription ?? "Check Metal timestamp availability.")")
        exit(1)
    }
    return milliseconds
}

func printStats(title: String, label: String, unit: String, stats: FrameStats, wallMs: Double) {
    print("""

    ======================================================================
    \(title) — \(label)
    ======================================================================
    Samples        : \(stats.count)
    Total wall time: \(String(format: "%.1f ms", wallMs))

    Per-sample time (\(unit))
    ----------------------------------------------------------------------
      min    : \(String(format: "%7.3f ms", stats.minMs))
      median : \(String(format: "%7.3f ms", stats.medianMs))
      mean   : \(String(format: "%7.3f ms", stats.meanMs))   (±\(String(format: "%.3f", stats.stddevMs)) stddev)
      p95    : \(String(format: "%7.3f ms", stats.p95Ms))
      p99    : \(String(format: "%7.3f ms", stats.p99Ms))
      max    : \(String(format: "%7.3f ms", stats.maxMs))
    ======================================================================

    """)
}

func printCompactStats(label: String, samples: [Double]) {
    let stats = FrameStats.compute(samples)
    print("  \(label.padding(toLength: 10, withPad: " ", startingAt: 0)): mean \(String(format: "%7.3f ms", stats.meanMs))  median \(String(format: "%7.3f ms", stats.medianMs))  p95 \(String(format: "%7.3f ms", stats.p95Ms))")
}

// MARK: - JSON report helpers

func snapshot(_ s: FrameStats) -> BenchmarkReport.FrameStatsSnapshot {
    BenchmarkReport.FrameStatsSnapshot(
        count: s.count,
        minMs: s.minMs,
        medianMs: s.medianMs,
        meanMs: s.meanMs,
        p95Ms: s.p95Ms,
        p99Ms: s.p99Ms,
        maxMs: s.maxMs,
        stddevMs: s.stddevMs)
}

/// Hardware configuration, for example "Mac16,10 Apple M4, 10 CPU cores, 10 GPU cores, 16 GB".
/// Core counts separate configurations that share a model and chip name. Unlike the host
/// name it survives a rename or network change, and it is safe to publish in a report.
private func hardwareIdentifier() -> String {
    #if os(macOS)
    let modelKey = "hw.model"
    #else
    let modelKey = "hw.machine"
    #endif
    var size = 0
    var bytes: [UInt8] = []
    if sysctlbyname(modelKey, nil, &size, nil, 0) == 0, size > 0 {
        bytes = [UInt8](repeating: 0, count: size)
        if sysctlbyname(modelKey, &bytes, &size, nil, 0) != 0 { bytes = [] }
    }
    let model = String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
    let info = ProcessInfo.processInfo
    var parts = [
        "\(model.isEmpty ? "unknown" : model) \(MTLCreateSystemDefaultDevice()?.name ?? "no GPU")",
        "\(info.processorCount) CPU cores",
    ]
    #if os(macOS)
    let gpu = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"))
    if gpu != 0 {
        defer { IOObjectRelease(gpu) }
        if let cores = IORegistryEntryCreateCFProperty(gpu, "gpu-core-count" as CFString, kCFAllocatorDefault, 0)?
            .takeRetainedValue() as? Int {
            parts.append("\(cores) GPU cores")
        }
    }
    #endif
    parts.append("\(info.physicalMemory >> 30) GB")
    return parts.joined(separator: ", ")
}

private func systemDescriptor() -> BenchmarkReport.System {
    let osName: String
    #if os(macOS)
    osName = "macOS"
    #elseif os(iOS)
    osName = "iOS"
    #else
    osName = "unknown"
    #endif
    return BenchmarkReport.System(
        os: osName,
        host: hardwareIdentifier())
}

func makeReport(
    opts: BenchmarkOptions,
    stats: [String: BenchmarkReport.FrameStatsSnapshot],
    crowd: BenchmarkReport.Crowd? = nil
) -> BenchmarkReport {
    BenchmarkReport(
        timestamp: Date(),
        label: opts.label,
        input: .init(
            vrm: opts.inputPath.isEmpty ? nil : opts.inputPath,
            vrma: opts.vrmaPath,
            frames: opts.frames,
            warmup: opts.warmup),
        config: .init(
            mode: opts.mode,
            width: opts.width,
            height: opts.height,
            sampleCount: opts.sampleCount,
            loading: opts.loadingPreset,
            springBoneQuality: ["render", "visionos", "crowd"].contains(opts.mode) ? opts.springBoneQuality : nil,
            lighting: ["render", "visionos", "crowd"].contains(opts.mode) ? opts.lighting : nil,
            features: opts.enabledFeatureLabels.isEmpty ? nil : opts.enabledFeatureLabels),
        system: systemDescriptor(),
        stats: stats,
        crowd: crowd)
}

/// Writes the JSON report to `--json` destination (file path or stdout) and,
/// if `--baseline` was supplied, loads the baseline and compares. Returns the
/// process exit code (0 = pass, 1 = regression).
func finalizeReport(opts: BenchmarkOptions, report: BenchmarkReport) -> Int32 {
    // 1. Emit JSON (file or stdout) if requested.
    if let dest = opts.jsonOutPath {
        do {
            let data = try report.encodeJSON()
            if dest == "-" {
                FileHandle.standardOutput.write(data)
                FileHandle.standardOutput.write(Data("\n".utf8))
            } else {
                try data.write(to: URL(fileURLWithPath: dest), options: .atomic)
            }
        } catch {
            FileHandle.standardError.write(Data("ERROR: failed to write JSON report: \(error)\n".utf8))
            return 1
        }
    }

    // 2. Compare against baseline if requested.
    guard let basePath = opts.baselinePath else { return 0 }
    do {
        let baseData = try Data(contentsOf: URL(fileURLWithPath: basePath))
        let baseline = try BenchmarkReport.decode(from: baseData)
        let threshold = BenchmarkComparison.Threshold(
            medianPercent: opts.thresholdMedianPct,
            p95Percent: opts.thresholdP95Pct)
        let comparison = BenchmarkComparison.compare(
            baseline: baseline, current: report, threshold: threshold)
        print("\nBaseline comparison (\(basePath))")
        print(comparison.renderTable())
        if comparison.invalidReason != nil { return 1 }
        if comparison.passed {
            print("\nResult: PASS — all gated metrics within threshold.")
            return 0
        } else {
            print("\nResult: FAIL — one or more gated metrics regressed past threshold.")
            return 1
        }
    } catch {
        FileHandle.standardError.write(Data("ERROR: failed to load baseline '\(basePath)': \(error.localizedDescription)\n".utf8))
        return 1
    }
}

func loadingOptions(for preset: String) -> VRMLoadingOptions {
    switch preset {
    case "default":
        return .default
    case "safe", "parallel":
        return VRMLoadingOptions(optimizations: [
            .skipVerboseLogging,
            .parallelTextureLoading,
            .parallelMeshLoading,
            .preloadBuffers,
            .parallelMaterialLoading
        ])
    case "max", "maximum", "maximumperformance":
        return VRMLoadingOptions(optimizations: .maximumPerformance)
    default:
        FileHandle.standardError.write(Data("ERROR: unknown --loading preset '\(preset)'. Expected default, safe, or max.\n".utf8))
        exit(1)
    }
}

// MARK: - Main

/// Measures the cost the on-disk pipeline binary archive is meant to remove:
/// building every MToon render-pipeline variant from a cold cache in a fresh
/// process. Reports the cold build (first renderer, cache empty) against a warm
/// build (second renderer, in-memory cache hit) so the compile component is
/// isolated from fixed renderer-construction overhead.
@MainActor
func runPipelineBaseline(device: MTLDevice, label: String, archiveDir: String?) {
    var config = RendererConfig()
    config.colorPixelFormat = .bgra8Unorm
    config.sampleCount = 1
    config.strict = .off

    // When an archive directory is supplied, route builds through the on-disk
    // archive. Run the same command twice with one --archive-dir to compare a
    // cold first launch (writes the archive) against a warm relaunch (loads it).
    var archivePreloaded = false
    if let dir = archiveDir {
        let dirURL = URL(fileURLWithPath: dir)
        try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
        let shaderHash = VRMPipelineCache.bundledShaderHash() ?? "bench"
        let archiveURL = PipelineBinaryArchive.cacheURL(
            in: dirURL, deviceName: device.name, shaderHash: shaderHash)
        archivePreloaded = FileManager.default.fileExists(atPath: archiveURL.path)
        do {
            try VRMPipelineCache.shared.enablePersistentArchive(
                device: device, directory: dirURL, shaderHash: shaderHash)
        } catch {
            print("WARNING: failed to enable persistent archive: \(error)")
        }
    }

    VRMPipelineCache.shared.clearCache()

    let coldStart = CACurrentMediaTime()
    _ = VRMRenderer(device: device, config: config)
    let coldMs = (CACurrentMediaTime() - coldStart) * 1000.0
    let coldStats = VRMPipelineCache.shared.getStatistics()

    let warmStart = CACurrentMediaTime()
    _ = VRMRenderer(device: device, config: config)
    let warmMs = (CACurrentMediaTime() - warmStart) * 1000.0

    if archiveDir != nil {
        _ = try? VRMPipelineCache.shared.flushPersistentArchive()
    }

    let archiveLine: String
    if archiveDir == nil {
        archiveLine = "      archive:            (disabled)\n"
    } else if archivePreloaded {
        archiveLine = "      archive:            LOADED from disk (warm relaunch)\n"
    } else {
        archiveLine = "      archive:            written this run (cold first launch)\n"
    }

    print("""

    VRMMetalKit Pipeline Compile Baseline
      label:            \(label)
      device:           \(device.name)
      pipeline variants: \(coldStats.pipelineStateCount)
    \(archiveLine)  cold build (cache empty):   \(String(format: "%8.2f ms", coldMs))
      warm build (in-memory hit): \(String(format: "%8.2f ms", warmMs))
      compile component:          \(String(format: "%8.2f ms", coldMs - warmMs))
    """)
}

/// Offline comparison uses the same validation, thresholds and exit codes as a live run.
private func summarizeRenderTrials(_ args: [String]) -> Int32 {
    guard args.count == 7, Set(args[2...4]).count == 3, ["--json", "--baseline"].contains(args[5]) else {
        usage()
        return 1
    }
    do {
        let reports = try args[2...4].map {
            try BenchmarkReport.decode(from: Data(contentsOf: URL(fileURLWithPath: $0)))
        }
        guard let summary = BenchmarkReport.medianRenderReport(reports) else {
            print("Invalid render trials. Use three complete runs on the same machine with identical inputs and phases.")
            return 1
        }
        var opts = BenchmarkOptions()
        if args[5] == "--json" { opts.jsonOutPath = args[6] } else { opts.baselinePath = args[6] }
        return finalizeReport(opts: opts, report: summary)
    } catch {
        print("Could not read render trials. \(error.localizedDescription)")
        return 1
    }
}

struct VRMBenchmarkCLI {
    @MainActor
    static func main() async {
        if CommandLine.arguments.dropFirst().first == "--render-summary" {
            exit(summarizeRenderTrials(CommandLine.arguments))
        }
        guard let opts = parseArguments() else {
            exit(CommandLine.arguments.contains("--baseline") ? 1 : 0)
        }
        guard opts.frames > 0, opts.warmup >= 0, opts.fps.isFinite, opts.fps > 0 else {
            print("ERROR: frames and fps must be positive and warmup must be nonnegative.")
            exit(1)
        }

        // The pipeline-compile baseline measures only shader/pipeline build cost,
        // so it needs no input model.
        if opts.mode != "pipeline" {
            guard FileManager.default.fileExists(atPath: opts.inputPath) else {
                print("ERROR: file not found: \(opts.inputPath)")
                exit(1)
            }
        }

        guard let device = MTLCreateSystemDefaultDevice() else {
            print("ERROR: Metal device not available")
            exit(1)
        }

        if opts.mode == "pipeline" {
            guard opts.baselinePath == nil else {
                print("ERROR: pipeline mode does not produce a comparable timing report.")
                exit(1)
            }
            runPipelineBaseline(device: device, label: opts.label, archiveDir: opts.archiveDir)
            exit(0)
        }

        guard let commandQueue = device.makeCommandQueue() else {
            print("ERROR: failed to create command queue")
            exit(1)
        }

        if opts.mode == "crowd" {
            do {
                let report = try await runCrowdBenchmark(opts: opts, device: device, commandQueue: commandQueue)
                exit(finalizeReport(opts: opts, report: report))
            } catch {
                print("ERROR: crowd benchmark failed: \(error)")
                exit(1)
            }
        }

        if opts.mode == "load" {
            let loadOptions = loadingOptions(for: opts.loadingPreset)
            var samples: [Double] = []
            samples.reserveCapacity(opts.frames)
            var benchStart = CACurrentMediaTime()
            for index in -opts.warmup..<opts.frames {
                if index == 0 { benchStart = CACurrentMediaTime() }
                let t0 = CACurrentMediaTime()
                do {
                    let loaded = try await VRMModel.load(
                        from: URL(fileURLWithPath: opts.inputPath),
                        device: device,
                        options: loadOptions)
                    if index >= 0 {
                        withExtendedLifetime(loaded) {
                            samples.append((CACurrentMediaTime() - t0) * 1000.0)
                        }
                    }
                } catch {
                    print("ERROR: failed to load VRM: \(error)")
                    exit(1)
                }
            }
            let wallMs = (CACurrentMediaTime() - benchStart) * 1000.0
            let stats = FrameStats.compute(samples)
            printStats(
                title: "VRMMetalKit Load Benchmark",
                label: opts.label,
                unit: "VRMModel.load",
                stats: stats,
                wallMs: wallMs)
            let report = makeReport(opts: opts, stats: ["load": snapshot(stats)])
            exit(finalizeReport(opts: opts, report: report))
        }

        // Load model
        let url = URL(fileURLWithPath: opts.inputPath)
        let loadStart = CFAbsoluteTimeGetCurrent()
        let model: VRMModel
        do {
            model = try await VRMModel.load(from: url, device: device, options: loadingOptions(for: opts.loadingPreset))
        } catch {
            print("ERROR: failed to load VRM: \(error)")
            exit(1)
        }
        let loadMs = (CFAbsoluteTimeGetCurrent() - loadStart) * 1000.0

        // Optional VRMA animation. When supplied, we run the animation player
        // every frame so skinning, spring physics, and morph paths do real
        // work (a static pose skips most of the per-frame CPU cost).
        let player: AnimationPlayer?
        let sharedClip: AnimationClip?
        let animDurationSec: Double
        if let vrmaPath = opts.vrmaPath {
            guard FileManager.default.fileExists(atPath: vrmaPath) else {
                print("ERROR: VRMA file not found: \(vrmaPath)"); exit(1)
            }
            do {
                let clip = try VRMAnimationLoader.loadVRMA(
                    from: URL(fileURLWithPath: vrmaPath), model: model)
                let p = AnimationPlayer()
                p.load(clip)
                p.play()
                player = p
                sharedClip = clip
                animDurationSec = Double(clip.duration)
            } catch {
                print("ERROR: failed to load VRMA: \(error)"); exit(1)
            }
        } else {
            player = nil
            sharedClip = nil
            animDurationSec = 0
        }

        if opts.mode == "animation" {
            guard let player = player else {
                print("ERROR: --mode animation requires --vrma PATH")
                exit(1)
            }
            let dt = Float(1.0 / opts.fps)
            for _ in 0..<opts.warmup {
                player.update(deltaTime: dt, model: model)
            }
            var samples: [Double] = []
            samples.reserveCapacity(opts.frames)
            let benchStart = CACurrentMediaTime()
            for _ in 0..<opts.frames {
                let t0 = CACurrentMediaTime()
                player.update(deltaTime: dt, model: model)
                samples.append((CACurrentMediaTime() - t0) * 1000.0)
            }
            let wallMs = (CACurrentMediaTime() - benchStart) * 1000.0
            let stats = FrameStats.compute(samples)
            printStats(
                title: "VRMMetalKit Animation Benchmark",
                label: opts.label,
                unit: "AnimationPlayer.update",
                stats: stats,
                wallMs: wallMs)
            let report = makeReport(opts: opts, stats: ["animation": snapshot(stats)])
            exit(finalizeReport(opts: opts, report: report))
        }

        if opts.mode == "transforms" {
            for _ in 0..<opts.warmup {
                model.updateNodeTransforms()
            }
            var samples: [Double] = []
            samples.reserveCapacity(opts.frames)
            let benchStart = CACurrentMediaTime()
            for _ in 0..<opts.frames {
                let t0 = CACurrentMediaTime()
                model.updateNodeTransforms()
                samples.append((CACurrentMediaTime() - t0) * 1000.0)
            }
            let wallMs = (CACurrentMediaTime() - benchStart) * 1000.0
            let stats = FrameStats.compute(samples)
            printStats(
                title: "VRMMetalKit Transform Propagation Benchmark",
                label: opts.label,
                unit: "VRMModel.updateNodeTransforms",
                stats: stats,
                wallMs: wallMs)
            let report = makeReport(opts: opts, stats: ["transforms": snapshot(stats)])
            exit(finalizeReport(opts: opts, report: report))
        }

        if opts.mode == "visionos" {
            runVisionOSBenchmark(
                opts: opts,
                device: device,
                commandQueue: commandQueue,
                model: model,
                player: player,
                loadMs: loadMs,
                animDurationSec: animDurationSec)
            return
        }

        guard opts.mode == "render" else {
            print("ERROR: unknown --mode \(opts.mode). Expected render, animation, transforms, load, or visionos.")
            exit(1)
        }

        // Configure renderer(s)
        var config = RendererConfig()
        config.sampleCount = opts.sampleCount
        config.strict = .off
        config.enableDepthPrepass = opts.depthPrepass
        opts.applySurfaceFeatures(to: &config)

        let avatarCount = opts.avatarCount
        let spacing = opts.avatarSpacing

        // Multi-avatar: create N renderers, each with its own model copy.
        // For single avatar (the default), this is just one renderer.
        struct AvatarInstance {
            let renderer: VRMRenderer
            let model: VRMModel
            let player: AnimationPlayer?
            let xOffset: Float
        }

        var avatars: [AvatarInstance] = []
        avatars.reserveCapacity(avatarCount)

        let sharedAsset: VRMAsset? = avatarCount > 1 ? VRMAsset(blueprintModel: model, device: device) : nil
        sharedAsset?.attachResidency(to: commandQueue)

        let totalWidth = spacing * Float(avatarCount - 1)
        for i in 0..<avatarCount {
            let xOffset = avatarCount == 1 ? 0 : (spacing * Float(i) - totalWidth * 0.5)

            let avatarModel: VRMModel
            if i == 0 {
                avatarModel = model
            } else {
                do {
                    let instance = try sharedAsset!.makeInstance(enableSpringBone: opts.enableSpringBone)
                    avatarModel = instance.runtimeModel
                } catch {
                    print("ERROR: failed to spawn avatar instance \(i): \(error)")
                    exit(1)
                }
            }

            let r = VRMRenderer(device: device, config: config)
            if i == 0 { r.performanceTracker = PerformanceTracker() }
            r.loadModel(avatarModel)
            opts.applyOutlineFeatures(to: r)
            r.enableSpringBone = opts.enableSpringBone
            if opts.fixedStep { r.simulationDeltaTime = 1.0 / opts.fps }
            r.skipPreDrawTransformUpdate = opts.skipPreDrawTransform
            switch opts.springBoneQuality {
            case "off":    r.springBoneQuality = .off
            case "low":    r.springBoneQuality = .low
            case "medium": r.springBoneQuality = .medium
            case "high":   r.springBoneQuality = .high
            case "ultra":  r.springBoneQuality = .ultra
            default:
                FileHandle.standardError.write(Data("ERROR: unknown --spring-bone-quality '\(opts.springBoneQuality)'. Expected off/low/medium/high/ultra.\n".utf8))
                exit(1)
            }
            r.debugWireframe = opts.wireframe
            r.debugUVs = opts.debugUVs
            switch opts.lighting {
            case "ambient":
                r.disableLight(0); r.disableLight(1); r.disableLight(2)
            case "single":
                r.setLight(0, direction: SIMD3<Float>(-0.2, 0.5, -0.85),
                          color: SIMD3<Float>(1, 1, 1), intensity: 0.3183)
                r.disableLight(1); r.disableLight(2)
            default:
                r.setLight(0, direction: SIMD3<Float>(-0.2, 0.5, -0.85),
                          color: SIMD3<Float>(1, 1, 1), intensity: 0.3183)
                r.disableLight(1)
                r.setLight(2, direction: SIMD3<Float>(0, 0.2, 1),
                          color: SIMD3<Float>(1, 1, 1), intensity: 0.0955)
            }
            r.setAmbientColor(SIMD3<Float>(0.04, 0.04, 0.04))
            r.setLightNormalizationMode(.radiometric)

            let aspect = Float(opts.width) / Float(opts.height)
            r.projectionMatrix = perspectiveMatrix(
                fovRadians: 45.0 * .pi / 180.0, aspect: aspect, near: 0.01, far: 100.0)
            // Pull camera back to fit all avatars
            let camDist = max(1.8, Float(avatarCount) * spacing * 0.8)
            r.viewMatrix = lookAtMatrix(
                eye: SIMD3<Float>(0, 1.3 + opts.cameraOffsetY, camDist),
                center: SIMD3<Float>(0, 1.3 + opts.cameraOffsetY, 0),
                up: SIMD3<Float>(0, 1, 0))

            // Offset avatar in world space by translating root nodes
            if xOffset != 0 {
                for node in avatarModel.nodes where node.parent == nil {
                    node.translation.x += xOffset
                }
                avatarModel.updateNodeTransforms()
            }

            // Animation player per avatar (staggered phase for visual variety)
            let p: AnimationPlayer?
            if let clip = sharedClip {
                let player = AnimationPlayer()
                player.load(clip)
                player.play()
                player.seek(to: Float(i) * 0.3)
                p = player
            } else {
                p = nil
            }

            avatars.append(AvatarInstance(renderer: r, model: avatarModel, player: p, xOffset: xOffset))
        }

        let renderer = avatars[0].renderer // primary renderer for metrics
        let avatarRenderers = avatars.map(\.renderer)

        // Offscreen targets (reused every frame)
        let useMSAA = opts.sampleCount > 1
        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm, width: opts.width, height: opts.height, mipmapped: false)
        colorDesc.textureType = useMSAA ? .type2DMultisample : .type2D
        colorDesc.sampleCount = max(1, opts.sampleCount)
        // Multisample textures aren't sampleable; only the resolve target needs .shaderRead.
        colorDesc.usage = useMSAA ? .renderTarget : [.renderTarget, .shaderRead]
        colorDesc.storageMode = .private
        guard let colorTex = device.makeTexture(descriptor: colorDesc) else {
            print("ERROR: failed to create color texture"); exit(1)
        }

        let resolveTex: MTLTexture?
        if useMSAA {
            let resolveDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .rgba8Unorm, width: opts.width, height: opts.height, mipmapped: false)
            resolveDesc.usage = [.renderTarget, .shaderRead]
            resolveDesc.storageMode = .private
            guard let texture = device.makeTexture(descriptor: resolveDesc) else {
                print("ERROR: failed to create resolve texture"); exit(1)
            }
            resolveTex = texture
        } else {
            resolveTex = nil
        }

        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: opts.width, height: opts.height, mipmapped: false)
        depthDesc.textureType = useMSAA ? .type2DMultisample : .type2D
        depthDesc.sampleCount = max(1, opts.sampleCount)
        depthDesc.usage = .renderTarget
        depthDesc.storageMode = .private
        guard let depthTex = device.makeTexture(descriptor: depthDesc) else {
            print("ERROR: failed to create depth texture"); exit(1)
        }

        let dt = Float(1.0 / opts.fps)

        func renderOnce(_ sample: inout RenderFrameSample) {
            var animationMs = 0.0
            var encodeMs = 0.0
            var waitMs = 0.0
            var totalMs = 0.0
            // Suppress Swift 6.2 sending-race diagnostics: all Metal texture
            // and command buffer access is serialised on @MainActor.
            nonisolated(unsafe) let _colorTex = colorTex
            nonisolated(unsafe) let _depthTex = depthTex
            nonisolated(unsafe) let _resolveTex = resolveTex
            autoreleasepool {
                let rpd = MTLRenderPassDescriptor()
                rpd.colorAttachments[0].texture = _colorTex
                rpd.colorAttachments[0].loadAction = .clear
                if let _resolveTex {
                    rpd.colorAttachments[0].resolveTexture = _resolveTex
                    rpd.colorAttachments[0].storeAction = .multisampleResolve
                } else {
                    rpd.colorAttachments[0].storeAction = .store
                }
                rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.12, green: 0.14, blue: 0.18, alpha: 1)
                rpd.depthAttachment.texture = _depthTex
                rpd.depthAttachment.loadAction = .clear
                rpd.depthAttachment.storeAction = .dontCare
                rpd.depthAttachment.clearDepth = 1.0

                guard let cb = commandQueue.makeCommandBuffer() else {
                    print("ERROR: could not allocate the render command buffer.")
                    exit(1)
                }

                let t0 = CACurrentMediaTime()
                let animationStart = CACurrentMediaTime()
                for avatar in avatars {
                    avatar.player?.update(deltaTime: dt, model: avatar.model)
                    avatar.player?.applyMorphWeights(to: avatar.renderer.expressionController)
                }
                animationMs = (CACurrentMediaTime() - animationStart) * 1000.0

                let encodeStart = CACurrentMediaTime()
                if avatarRenderers.count == 1 {
                    avatarRenderers[0].drawOffscreen(
                        to: _colorTex, depth: _depthTex,
                        commandBuffer: cb, renderPassDescriptor: rpd)
                } else {
                    VRMRenderer.drawComposite(
                        renderers: avatarRenderers,
                        to: _colorTex,
                        depth: _depthTex,
                        commandBuffer: cb,
                        renderPassDescriptor: rpd)
                }
                encodeMs = (CACurrentMediaTime() - encodeStart) * 1000.0

                let waitStart = CACurrentMediaTime()
                cb.commit()
                cb.waitUntilCompleted()
                guard cb.status == .completed else {
                    print("ERROR: render submission failed. \(cb.error?.localizedDescription ?? "No GPU diagnostic.")")
                    exit(1)
                }
                waitMs = (CACurrentMediaTime() - waitStart) * 1000.0
                totalMs = (CACurrentMediaTime() - t0) * 1000.0
            }
            sample = RenderFrameSample(
                animationMs: animationMs,
                encodeMs: encodeMs,
                waitMs: waitMs,
                totalMs: totalMs)
        }

        // Warm-up
        var discard = RenderFrameSample(animationMs: 0, encodeMs: 0, waitMs: 0, totalMs: 0)
        for _ in 0..<opts.warmup {
            renderOnce(&discard)
        }
        renderer.resetPerformanceMetrics()

        // Measure
        var samples: [RenderFrameSample] = []
        samples.reserveCapacity(opts.frames)
        let benchStart = CACurrentMediaTime()
        for _ in 0..<opts.frames {
            var sample = RenderFrameSample(animationMs: 0, encodeMs: 0, waitMs: 0, totalMs: 0)
            renderOnce(&sample)
            samples.append(sample)
        }
        let wallMs = (CACurrentMediaTime() - benchStart) * 1000.0

        // Report
        let totalSamples = samples.map(\.totalMs)
        let stats = FrameStats.compute(totalSamples)
        let rendererMetrics = renderer.getPerformanceMetrics()

        // CPU budget = animation + encode (excludes GPU wait).
        // This is the time that competes with concurrent LLM inference on the
        // same CPU cores, and directly correlates with battery drain on iOS.
        let cpuBudgetSamples = samples.map { $0.animationMs + $0.encodeMs }
        let cpuStats = FrameStats.compute(cpuBudgetSamples)
        let frameBudget60 = 16.67
        let cpuBudgetPct = cpuStats.medianMs / frameBudget60 * 100.0

        print("""

        ======================================================================
        VRMMetalKit Render Benchmark — \(opts.label)
        ======================================================================
        Model          : \(url.lastPathComponent)
        Avatars        : \(avatarCount)\(avatarCount > 1 ? " (spacing \(String(format: "%.1f", spacing))m)" : "")
        Animation      : \(opts.vrmaPath.map { "\(($0 as NSString).lastPathComponent) (\(String(format: "%.2f", animDurationSec))s @ \(opts.fps) fps)" } ?? "none (static pose)")
        Load time      : \(String(format: "%.1f ms", loadMs))
        Resolution     : \(opts.width)x\(opts.height) (MSAA \(opts.sampleCount)x)
        Outline scale  : \(opts.effectiveOutlineScale) (min \(opts.outlineMinPixels) px)
        Material finish: \(opts.materialFinish ? "on" : "off")
        Hair highlight : \(opts.hairHighlight ? "on" : "off")
        Crease AO      : \(opts.ssao ? "on" : "off")
        Contact shadow : \(opts.contactShadow ? "on" : "off")
        Spring bone    : \(opts.enableSpringBone ? "enabled" : "disabled")
        Wireframe      : \(opts.wireframe ? "enabled" : "disabled")
        Lighting       : \(opts.lighting)
        Debug UVs      : \(opts.debugUVs)
        Warmup frames  : \(opts.warmup)
        Measured frames: \(opts.frames)
        Total wall time: \(String(format: "%.1f ms", wallMs))

        Per-frame CPU time (drawOffscreen + commit + wait)
        ----------------------------------------------------------------------
          min    : \(String(format: "%7.3f ms", stats.minMs))
          median : \(String(format: "%7.3f ms", stats.medianMs))
          mean   : \(String(format: "%7.3f ms", stats.meanMs))   (±\(String(format: "%.3f", stats.stddevMs)) stddev)
          p95    : \(String(format: "%7.3f ms", stats.p95Ms))
          p99    : \(String(format: "%7.3f ms", stats.p99Ms))
          max    : \(String(format: "%7.3f ms", stats.maxMs))
          eff FPS: \(String(format: "%.1f", 1000.0 / max(stats.meanMs, 0.0001)))

        CPU budget (animation + encode, excludes GPU wait)
        ----------------------------------------------------------------------
          median : \(String(format: "%7.3f ms", cpuStats.medianMs))  (\(String(format: "%.1f", cpuBudgetPct))% of \(String(format: "%.2f", frameBudget60))ms 60fps frame)
          mean   : \(String(format: "%7.3f ms", cpuStats.meanMs))
          p95    : \(String(format: "%7.3f ms", cpuStats.p95Ms))
          Remaining for LLM/system at 60fps: \(String(format: "%.2f", frameBudget60 - cpuStats.medianMs)) ms/frame
        """)

        print("""

        Render phase breakdown (per frame)
        ----------------------------------------------------------------------
        """)
        printCompactStats(label: "animation", samples: samples.map(\.animationMs))
        printCompactStats(label: "encode", samples: samples.map(\.encodeMs))
        printCompactStats(label: "gpu wait", samples: samples.map(\.waitMs))

        // Sub-phase CPU breakdown captured inside drawOffscreen by the
        // PerformanceTracker. These attribute the `encode` span to morph setup,
        // spring-bone dispatch, render-item build, and command encoding. A phase
        // with no samples (e.g. spring bone when disabled) is omitted.
        // The list is every `PerformanceTracker.Phase` except `.total`; the
        // persisted/gated JSON key is the phase's case name and the label is the
        // short human-report column. Hotspot phases attribute frame CPU to the
        // individual stages under review (morph active-set build, per-frame
        // spring target capture / substeps / readback, skin-palette rebuilds,
        // world-transform propagation, depth prepass, outline pass) so a change
        // can be judged against the stage it targets, not just total frame time.
        let phaseLabels: [PerformanceTracker.Phase: String] = [
            .transformUpdate: "transform",
            .springTargetCapture: "springCap",
            .springSubsteps: "springStep",
            .springReadback: "springRead",
            .renderItemBuild: "renderItem",
            .depthPrepass: "depthPre",
            .outlinePass: "outline",
            .contactShadowPass: "contact",
            .commandEncode: "cmdEncode",
        ]
        let subPhaseSamples: [(key: String, label: String, samples: [Double])] =
            PerformanceTracker.Phase.allCases.filter { $0 != .total }.compactMap { phase in
                guard let s = renderer.performanceTracker?.samples(for: phase), !s.isEmpty else { return nil }
                return (key: "\(phase)", label: phaseLabels[phase] ?? "\(phase)", samples: s)
            }
        if !subPhaseSamples.isEmpty {
            print("""

            Sub-phase CPU breakdown (per frame)
            ----------------------------------------------------------------------
            """)
            for entry in subPhaseSamples {
                printCompactStats(label: entry.label, samples: entry.samples)
            }
        }

        if let m = rendererMetrics {
            // PerformanceTracker returns counters averaged per frame.
            let perFrame: (Int) -> String = { value in
                String(format: "%d", value)
            }
            print("""

            Renderer counters (per frame, averaged)
            ----------------------------------------------------------------------
              draw calls        : \(perFrame(m.drawCalls))
              culled draws      : \(perFrame(m.culledDraws))
              pipeline changes  : \(perFrame(m.pipelineChanges))
              state changes     : \(perFrame(m.stateChanges))
              texture bindings  : \(perFrame(m.textureBindings))
              buffer bindings   : \(perFrame(m.bufferBindings))
              morph computes    : \(perFrame(m.morphComputes))
              triangles         : \(perFrame(m.triangleCount))
              vertices          : \(perFrame(m.vertexCount))
              gpu p95           : \(String(format: "%.3f ms", m.gpuTimeP95Ms))
            """)
        }
        print("======================================================================\n")

        var statsDict: [String: BenchmarkReport.FrameStatsSnapshot] = [
            "render":    snapshot(stats),
            "animation": snapshot(FrameStats.compute(samples.map(\.animationMs))),
            "encode":    snapshot(FrameStats.compute(samples.map(\.encodeMs))),
            "wait":      snapshot(FrameStats.compute(samples.map(\.waitMs))),
            "cpuBudget": snapshot(cpuStats),
        ]
        for entry in subPhaseSamples {
            statsDict[entry.key] = snapshot(FrameStats.compute(entry.samples))
        }
        let report = makeReport(opts: opts, stats: statsDict)
        exit(finalizeReport(opts: opts, report: report))
    }
}

await VRMBenchmarkCLI.main()
