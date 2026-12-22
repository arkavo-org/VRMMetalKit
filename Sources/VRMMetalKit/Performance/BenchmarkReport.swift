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

// MARK: - Report

/// Machine-readable snapshot of a single `VRMBenchmark` run.
///
/// Written by `VRMBenchmark --json` and consumed by `VRMBenchmark --baseline`
/// for regression gating. Decodes from JSON with a schema version field so a
/// future incompatible change can be detected at load time.
public struct BenchmarkReport: Codable, Equatable, Sendable {
    /// Schema version emitted by the current code path. Bump when fields are
    /// renamed, removed, or have semantics that older consumers cannot infer.
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let timestamp: Date
    public let label: String
    public let input: Input
    public let config: Config
    public let system: System
    /// Per-phase frame-time statistics keyed by phase name. Top-level phases:
    /// `render`, `animation`, `encode`, `wait`, `load`, `transforms`. Render mode
    /// also emits sub-phases measured by `PerformanceTracker`, attributing frame
    /// CPU to the stage under review: `transformUpdate`, `skinPalette`,
    /// `morphSetup`, `morphActiveSet`, `springBone`, `springTargetCapture`,
    /// `springSubsteps`, `springReadback`, `renderItemBuild`, `depthPrepass`,
    /// `outlinePass`, `commandEncode`. Adding new phase keys is
    /// backward-compatible (the comparator gates the intersection), so it does
    /// not require a schema bump.
    public let stats: [String: FrameStatsSnapshot]
    /// Present for crowd runs (`--mode crowd`); absent in other and older reports.
    public let crowd: Crowd?

    public struct Crowd: Codable, Equatable, Sendable {
        /// Everything that changes the work a crowd frame does. Baselines are only
        /// compared when these match.
        public struct Workload: Codable, Equatable, Sendable {
            public let avatarCount: Int
            public let spacing: Float
            public let layout: String
            /// `instance` (VRMInstances of one VRMAsset) or `separate` (one load per avatar).
            public let load: String
            public let policy: String
            public let submission: String
            public let framesInFlight: Int
            public let fps: Double
            public let springBoneEnabled: Bool
            public let outlineScale: Float
            public let cameraOffsetY: Float
            public let depthPrepass: Bool
            public let wireframe: Bool
            public let debugUVs: Int32

            public init(avatarCount: Int, spacing: Float, layout: String, load: String, policy: String,
                        submission: String, framesInFlight: Int, fps: Double,
                        springBoneEnabled: Bool, outlineScale: Float, cameraOffsetY: Float,
                        depthPrepass: Bool, wireframe: Bool, debugUVs: Int32) {
                self.avatarCount = avatarCount
                self.spacing = spacing
                self.layout = layout
                self.load = load
                self.policy = policy
                self.submission = submission
                self.framesInFlight = framesInFlight
                self.fps = fps
                self.springBoneEnabled = springBoneEnabled
                self.outlineScale = outlineScale
                self.cameraOffsetY = cameraOffsetY
                self.depthPrepass = depthPrepass
                self.wireframe = wireframe
                self.debugUVs = debugUVs
            }
        }

        public let workload: Workload
        public let device: String
        public let osVersion: String
        public let metalAllocatedBytes: Int
        public let loadMilliseconds: Double
        public let wallMilliseconds: Double
        /// Mean counters per scene frame, including avatars the scheduler skipped.
        public let counters: [String: Double]

        public init(workload: Workload, device: String, osVersion: String, metalAllocatedBytes: Int,
                    loadMilliseconds: Double, wallMilliseconds: Double, counters: [String: Double]) {
            self.workload = workload
            self.device = device
            self.osVersion = osVersion
            self.metalAllocatedBytes = metalAllocatedBytes
            self.loadMilliseconds = loadMilliseconds
            self.wallMilliseconds = wallMilliseconds
            self.counters = counters
        }
    }

    /// Whether both runs used the same inputs, sample schedule and recorded settings.
    public static func workloadsMatch(baseline: BenchmarkReport, current: BenchmarkReport) -> Bool {
        baseline.input == current.input
            && baseline.config == current.config
            && baseline.system == current.system
            && baseline.crowd?.workload == current.crowd?.workload
            && baseline.crowd?.device == current.crowd?.device
            && baseline.crowd?.osVersion == current.crowd?.osVersion
    }

    public struct Input: Codable, Equatable, Sendable {
        public let vrm: String?
        public let vrma: String?
        public let frames: Int
        public let warmup: Int

        public init(vrm: String?, vrma: String?, frames: Int, warmup: Int) {
            self.vrm = vrm
            self.vrma = vrma
            self.frames = frames
            self.warmup = warmup
        }
    }

    public struct Config: Codable, Equatable, Sendable {
        public let mode: String
        public let width: Int
        public let height: Int
        public let sampleCount: Int
        public let loading: String
        public let springBoneQuality: String?
        public let lighting: String?
        /// Opt-in renderer features enabled for the run (for example
        /// `"materialFinish"`, `"outlineMinPixels=1.5"`). `nil` when none are.
        public let features: [String]?

        public init(mode: String, width: Int, height: Int, sampleCount: Int,
                    loading: String, springBoneQuality: String?, lighting: String?,
                    features: [String]? = nil) {
            self.mode = mode
            self.width = width
            self.height = height
            self.sampleCount = sampleCount
            self.loading = loading
            self.springBoneQuality = springBoneQuality
            self.lighting = lighting
            self.features = features
        }
    }

    public struct System: Codable, Equatable, Sendable {
        public let os: String
        /// Identifies the hardware. `VRMBenchmark` writes the model, chip,
        /// core counts and memory size.
        /// Older reports hold a network host name, which never matches.
        public let host: String

        public init(os: String, host: String) {
            self.os = os
            self.host = host
        }
    }

    public struct FrameStatsSnapshot: Codable, Equatable, Sendable {
        public let count: Int
        public let minMs: Double
        public let medianMs: Double
        public let meanMs: Double
        public let p95Ms: Double
        public let p99Ms: Double
        public let maxMs: Double
        public let stddevMs: Double

        public init(count: Int, minMs: Double, medianMs: Double, meanMs: Double,
                    p95Ms: Double, p99Ms: Double, maxMs: Double, stddevMs: Double) {
            self.count = count
            self.minMs = minMs
            self.medianMs = medianMs
            self.meanMs = meanMs
            self.p95Ms = p95Ms
            self.p99Ms = p99Ms
            self.maxMs = maxMs
            self.stddevMs = stddevMs
        }
    }

    public init(timestamp: Date, label: String, input: Input, config: Config,
                system: System, stats: [String: FrameStatsSnapshot], crowd: Crowd? = nil) {
        self.schemaVersion = Self.currentSchemaVersion
        self.timestamp = timestamp
        self.label = label
        self.input = input
        self.config = config
        self.system = system
        self.stats = stats
        self.crowd = crowd
    }

    /// Median of three independent trials per statistic, including the sample count.
    /// Validate before aggregation so an incomplete trial cannot disappear as an outlier.
    package static func medianRenderReport(_ trials: [BenchmarkReport]) -> BenchmarkReport? {
        guard trials.count == 3, let first = trials.first, first.config.mode == "render",
              trials.allSatisfy({ trial in
                  trial.crowd == nil && workloadsMatch(baseline: first, current: trial)
                      && trial.stats.keys == first.stats.keys
                      && BenchmarkComparison.compare(baseline: first, current: trial).invalidReason == nil
              }) else { return nil }

        // The render loop samples every frame. Tracker phases only record frames
        // they ran on and keep a bounded history, even in longer trials.
        let tracked = Set(PerformanceTracker.Phase.allCases.filter { $0 != .total }.map { "\($0)" })
        let frames = first.input.frames
        var summary: [String: FrameStatsSnapshot] = [:]
        for key in first.stats.keys {
            let samples = trials.compactMap { $0.stats[key] }
            let minimumCount = tracked.contains(key) ? 1 : frames
            guard samples.allSatisfy({
                (minimumCount...frames).contains($0.count) && $0.medianMs.isFinite &&
                    $0.medianMs >= 0 && $0.p95Ms.isFinite && $0.p95Ms >= $0.medianMs
            }) else { return nil }
            func median<T: Comparable>(_ field: KeyPath<FrameStatsSnapshot, T>) -> T {
                samples.map { $0[keyPath: field] }.sorted()[1]
            }
            summary[key] = .init(count: median(\.count), minMs: median(\.minMs),
                                 medianMs: median(\.medianMs), meanMs: median(\.meanMs),
                                 p95Ms: median(\.p95Ms), p99Ms: median(\.p99Ms),
                                 maxMs: median(\.maxMs), stddevMs: median(\.stddevMs))
        }
        return .init(timestamp: first.timestamp, label: "\(first.label) (median of 3)",
                     input: first.input, config: first.config, system: first.system, stats: summary)
    }

    /// Encodes the report as pretty JSON with sorted keys and ISO-8601 timestamps.
    public func encodeJSON() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.dateEncodingStrategy = .iso8601
        return try encoder.encode(self)
    }

    /// Decodes a report from JSON bytes. Throws ``BenchmarkReportError`` on
    /// schema-version mismatch so callers can surface a clear message.
    public static func decode(from data: Data) throws -> BenchmarkReport {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        let report = try decoder.decode(BenchmarkReport.self, from: data)
        guard report.schemaVersion == currentSchemaVersion else {
            throw BenchmarkReportError.unsupportedSchema(
                got: report.schemaVersion, supported: currentSchemaVersion)
        }
        return report
    }
}

public enum BenchmarkReportError: Error, LocalizedError {
    case unsupportedSchema(got: Int, supported: Int)

    public var errorDescription: String? {
        switch self {
        case .unsupportedSchema(let got, let supported):
            return "Unsupported benchmark report schema version \(got); this build understands v\(supported). Regenerate the baseline."
        }
    }
}

// MARK: - Comparator

/// Result of comparing two reports for regression-gate purposes.
public struct BenchmarkComparison: Equatable, Sendable {
    /// Regression thresholds expressed as percentages above baseline.
    public struct Threshold: Equatable, Sendable {
        /// Allowed median regression in percent (e.g. `10.0` = baseline + 10 %).
        public let medianPercent: Double
        /// Allowed p95 regression in percent (e.g. `15.0`).
        public let p95Percent: Double

        public init(medianPercent: Double, p95Percent: Double) {
            self.medianPercent = medianPercent
            self.p95Percent = p95Percent
        }

        public static let `default` = Threshold(medianPercent: 10.0, p95Percent: 15.0)
    }

    /// Per-metric comparison row.
    public struct StatDelta: Equatable, Sendable {
        public let metricName: String        // e.g. "render.median"
        public let baselineMs: Double
        public let currentMs: Double
        public let deltaPercent: Double      // signed; positive = slower than baseline
        public let limitPercent: Double      // gate threshold for this metric
        public let passed: Bool
    }

    public let deltas: [StatDelta]

    /// Why no meaningful comparison was possible, distinct from a timing regression.
    public let invalidReason: String?

    public var passed: Bool { invalidReason == nil && !deltas.isEmpty && deltas.allSatisfy(\.passed) }

    /// Require complete primary samples, then compare shared optional phases.
    public static func compare(
        baseline: BenchmarkReport,
        current: BenchmarkReport,
        threshold: Threshold = .default
    ) -> BenchmarkComparison {
        func invalid(_ reason: String) -> BenchmarkComparison {
            BenchmarkComparison(deltas: [], invalidReason: reason)
        }
        guard baseline.system == current.system else {
            return invalid("Different host or OS (baseline: \(baseline.system.host), \(baseline.system.os); current: \(current.system.host), \(current.system.os)). Record a reference on this machine from a known-good revision.")
        }
        guard BenchmarkReport.workloadsMatch(baseline: baseline, current: current) else {
            return invalid("Use the same mode, inputs, machine, sample counts and renderer settings.")
        }
        let mode = baseline.config.mode
        let required = ["crowd", "visionos"].contains(mode) ? ["render", "cpuBudget", "gpu"] : [mode]
        for (name, report) in [("baseline", baseline), ("current", current)] {
            if mode == "crowd" && report.crowd == nil {
                return invalid("Missing crowd workload in the \(name) report.")
            }
            for phase in required {
                guard let stat = report.stats[phase], stat.count > 0, stat.count == report.input.frames else {
                    return invalid("Missing or incomplete \(phase) samples in the \(name) report.")
                }
                guard stat.medianMs.isFinite, stat.medianMs > 0,
                      stat.p95Ms.isFinite, stat.p95Ms >= stat.medianMs else {
                    return invalid("Invalid \(phase) median or p95 in the \(name) report.")
                }
            }
        }
        var deltas: [StatDelta] = []
        let commonPhases = Set(baseline.stats.keys).intersection(current.stats.keys).sorted()
        for phase in commonPhases {
            guard let base = baseline.stats[phase], let cur = current.stats[phase] else { continue }
            // Inactive optional phases have no meaningful percentage change.
            if base.medianMs > 0 {
                deltas.append(makeDelta(metric: "\(phase).median", base: base.medianMs,
                                        current: cur.medianMs, limit: threshold.medianPercent))
            }
            if base.p95Ms > 0 {
                deltas.append(makeDelta(metric: "\(phase).p95", base: base.p95Ms,
                                        current: cur.p95Ms, limit: threshold.p95Percent))
            }
        }
        return BenchmarkComparison(deltas: deltas, invalidReason: nil)
    }

    private static func makeDelta(metric: String, base: Double, current: Double, limit: Double) -> StatDelta {
        let delta = ((current - base) / base) * 100.0
        return StatDelta(metricName: metric, baselineMs: base, currentMs: current,
                         deltaPercent: delta, limitPercent: limit, passed: delta <= limit)
    }

    /// Renders the comparison as a fixed-width table for human consumption.
    /// Each row is `metric  baseline  current  delta  gate`.
    public func renderTable() -> String {
        if let invalidReason { return "Invalid comparison. \(invalidReason)" }
        func pad(_ s: String, to width: Int, align: PadAlign = .left) -> String {
            if s.count >= width { return s }
            let padding = String(repeating: " ", count: width - s.count)
            switch align {
            case .left:  return s + padding
            case .right: return padding + s
            }
        }
        var lines: [String] = []
        lines.append(
            pad("metric", to: 22) + " " +
            pad("baseline", to: 12, align: .right) + " " +
            pad("current", to: 12, align: .right) + " " +
            pad("delta", to: 9, align: .right) + " " +
            "gate")
        lines.append(String(repeating: "-", count: 72))
        for d in deltas {
            let status = d.passed ? "ok" : "FAIL"
            let baselineStr = String(format: "%.3f ms", d.baselineMs)
            let currentStr  = String(format: "%.3f ms", d.currentMs)
            let deltaStr    = String(format: "%+.1f%%", d.deltaPercent)
            let gateStr     = "\(status) (<=+\(String(format: "%.1f", d.limitPercent))%)"
            lines.append(
                pad(d.metricName, to: 22) + " " +
                pad(baselineStr, to: 12, align: .right) + " " +
                pad(currentStr,  to: 12, align: .right) + " " +
                pad(deltaStr,    to: 9,  align: .right) + " " +
                gateStr)
        }
        return lines.joined(separator: "\n")
    }

    private enum PadAlign { case left, right }
}
