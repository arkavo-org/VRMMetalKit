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
@testable import VRMMetalKit

/// Coverage for the `BenchmarkReport` JSON envelope and the `BenchmarkComparison`
/// gate logic. These types back the `VRMBenchmark --json` / `--baseline` flow
/// added for issue #156 (Benchmark CI regression gate).
final class BenchmarkReportTests: XCTestCase {

    // MARK: - Fixtures

    private func makeStats(median: Double, p95: Double, count: Int = 500) -> BenchmarkReport.FrameStatsSnapshot {
        BenchmarkReport.FrameStatsSnapshot(
            count: count,
            minMs: median * 0.5,
            medianMs: median,
            meanMs: median * 1.05,
            p95Ms: p95,
            p99Ms: p95 * 1.5,
            maxMs: p95 * 2.0,
            stddevMs: median * 0.2)
    }

    private func makeReport(label: String, render: (Double, Double), encode: (Double, Double))
        -> BenchmarkReport
    {
        BenchmarkReport(
            timestamp: Date(timeIntervalSince1970: 1_715_558_400), // deterministic
            label: label,
            input: .init(vrm: "/tmp/a.vrm", vrma: nil, frames: 500, warmup: 30),
            config: .init(mode: "render", width: 1024, height: 1024, sampleCount: 1,
                          loading: "default", springBoneQuality: "ultra", lighting: "standard"),
            system: .init(os: "macOS", host: "ci-host"),
            stats: [
                "render": makeStats(median: render.0, p95: render.1),
                "encode": makeStats(median: encode.0, p95: encode.1),
            ])
    }

    // MARK: - JSON round-trip

    func testJSONRoundTripPreservesValues() throws {
        let report = makeReport(label: "test", render: (1.50, 3.10), encode: (1.10, 2.60))
        let data = try report.encodeJSON()
        let decoded = try BenchmarkReport.decode(from: data)
        XCTAssertEqual(decoded, report)
    }

    func testJSONIsPrettyAndKeysSorted() throws {
        let report = makeReport(label: "fmt", render: (1.0, 2.0), encode: (0.5, 1.0))
        let data = try report.encodeJSON()
        let str = String(data: data, encoding: .utf8) ?? ""
        // Pretty-printed → contains newlines and indentation.
        XCTAssertTrue(str.contains("\n  "), "JSON should be pretty-printed")
        // Sorted keys → "config" appears before "input" appears before "stats".
        let configIdx = str.range(of: "\"config\"")?.lowerBound
        let inputIdx  = str.range(of: "\"input\"")?.lowerBound
        let statsIdx  = str.range(of: "\"stats\"")?.lowerBound
        XCTAssertNotNil(configIdx); XCTAssertNotNil(inputIdx); XCTAssertNotNil(statsIdx)
        XCTAssertLessThan(configIdx!, inputIdx!)
        XCTAssertLessThan(inputIdx!,  statsIdx!)
    }

    func testDecodeRejectsUnsupportedSchemaVersion() throws {
        let report = makeReport(label: "v9", render: (1.0, 2.0), encode: (0.5, 1.0))
        var data = try report.encodeJSON()
        let str = String(data: data, encoding: .utf8)!
        let bumped = str.replacingOccurrences(
            of: "\"schemaVersion\" : 1",
            with: "\"schemaVersion\" : 999")
        data = bumped.data(using: .utf8)!
        XCTAssertThrowsError(try BenchmarkReport.decode(from: data)) { error in
            guard case BenchmarkReportError.unsupportedSchema(let got, let supported) = error else {
                return XCTFail("expected unsupportedSchema, got \(error)")
            }
            XCTAssertEqual(got, 999)
            XCTAssertEqual(supported, BenchmarkReport.currentSchemaVersion)
        }
    }

    // MARK: - Comparator: pass cases

    func testRenderSummaryUsesMedianOfEachMetricAndStillRejectsRepeatRegressions() throws {
        let a = makeReport(label: "a", render: (1, 2), encode: (1, 2))
        let b = makeReport(label: "b", render: (1.05, 2.1), encode: (1.5, 2.1))
        let c = makeReport(label: "c", render: (4, 6), encode: (1.2, 4))
        let summary = try XCTUnwrap(BenchmarkReport.medianRenderReport([a, b, c]))
        XCTAssertEqual(summary.stats["render"]?.medianMs, 1.05)
        XCTAssertEqual(summary.stats["encode"]?.medianMs, 1.2)
        XCTAssertEqual(summary.stats["encode"]?.p95Ms, 2.1)
        XCTAssertEqual(summary.stats["render"]?.count, 500)
        XCTAssertFalse(BenchmarkComparison.compare(baseline: a, current: summary).passed)
    }

    func testRenderSummaryRetainsCappedAndIntermittentPhaseCounts() throws {
        let base = makeReport(label: "base", render: (1, 2), encode: (1, 2))
        let trials = [24, 7, 19].map { readbacks in
            BenchmarkReport(timestamp: base.timestamp, label: "long",
                            input: .init(vrm: base.input.vrm, vrma: nil, frames: 1_000, warmup: 30),
                            config: base.config, system: base.system, stats: [
                                "render": makeStats(median: 1, p95: 2, count: 1_000),
                                "encode": makeStats(median: 1, p95: 2, count: 1_000),
                                "commandEncode": makeStats(median: 0.2, p95: 0.3, count: 600),
                                "springReadback": makeStats(median: 0.1, p95: 0.2, count: readbacks)
                            ])
        }
        let summary = try XCTUnwrap(BenchmarkReport.medianRenderReport(trials))
        XCTAssertEqual(summary.stats["render"]?.count, 1_000)
        XCTAssertEqual(summary.stats["encode"]?.count, 1_000)
        XCTAssertEqual(summary.stats["commandEncode"]?.count, 600)
        XCTAssertEqual(summary.stats["springReadback"]?.count, 19)
        XCTAssertTrue(BenchmarkComparison.compare(baseline: trials[0], current: summary).passed)
    }

    func testRenderSummaryRejectsInvalidCountsEvenInOneTrial() {
        let base = makeReport(label: "base", render: (1, 2), encode: (1, 2))
        func trial(_ key: String, _ count: Int) -> BenchmarkReport {
            var stats = base.stats
            stats[key] = makeStats(median: 1, p95: 2, count: count)
            return BenchmarkReport(timestamp: base.timestamp, label: "trial", input: base.input,
                                   config: base.config, system: base.system, stats: stats)
        }
        for key in ["render", "animation", "encode", "wait", "cpuBudget"] {
            let full = trial(key, 500)
            XCTAssertNil(BenchmarkReport.medianRenderReport([full, trial(key, 499), full]))
        }
        let partial = trial("morphActiveSet", 12)
        for badCount in [-1, 0, 501] {
            XCTAssertNil(BenchmarkReport.medianRenderReport([partial, trial("morphActiveSet", badCount), partial]))
        }
    }

    func testRenderSummaryRejectsAnInvalidOrIncomparableTrial() {
        let a = makeReport(label: "a", render: (1, 2), encode: (1, 2))
        let invalid = makeReport(label: "bad", render: (0, 1), encode: (1, 2))
        let foreign = BenchmarkReport(timestamp: a.timestamp, label: "other", input: a.input,
                                      config: a.config, system: .init(os: "macOS", host: "other"), stats: a.stats)
        var stats = a.stats
        stats["encode"] = nil
        let missing = BenchmarkReport(timestamp: a.timestamp, label: "bad", input: a.input,
                                      config: a.config, system: a.system, stats: stats)
        for trial in [invalid, foreign, missing] {
            XCTAssertNil(BenchmarkReport.medianRenderReport([a, trial, a]))
        }
        XCTAssertNil(BenchmarkReport.medianRenderReport([a, a]))
    }

    func testDifferentMachineRequiresItsOwnReference() throws {
        let base = makeReport(label: "base", render: (1, 2), encode: (1, 2))
        for system in [BenchmarkReport.System(os: "macOS", host: "other"),
                       BenchmarkReport.System(os: "iOS", host: "ci-host")] {
            let current = BenchmarkReport(timestamp: base.timestamp, label: "current", input: base.input,
                                          config: base.config, system: system, stats: base.stats)
            let comparison = BenchmarkComparison.compare(baseline: base, current: current)
            XCTAssertFalse(comparison.passed)
            XCTAssertTrue(comparison.deltas.isEmpty)
            XCTAssertTrue(try XCTUnwrap(comparison.invalidReason).contains("host or OS"))
        }
    }

    func testComparisonPassesWhenWithinThreshold() {
        // Baseline: render median 1.5 / p95 3.0. Current: 1.6 (+6.7 %) / 3.2 (+6.7 %).
        // Thresholds (default): median 10 %, p95 15 %. Both pass.
        let base    = makeReport(label: "base",    render: (1.5, 3.0), encode: (1.0, 2.0))
        let current = makeReport(label: "current", render: (1.6, 3.2), encode: (1.0, 2.0))

        let comparison = BenchmarkComparison.compare(baseline: base, current: current)
        XCTAssertTrue(comparison.passed)
        XCTAssertEqual(comparison.deltas.count, 4) // 2 phases × {median, p95}
        for delta in comparison.deltas {
            XCTAssertTrue(delta.passed, "\(delta.metricName) should pass")
        }
    }

    func testImprovementHasNegativeDeltaAndPasses() {
        // Faster current run → negative delta.
        let base    = makeReport(label: "base",    render: (2.0, 4.0), encode: (1.0, 2.0))
        let current = makeReport(label: "current", render: (1.5, 3.0), encode: (0.8, 1.6))

        let comparison = BenchmarkComparison.compare(baseline: base, current: current)
        XCTAssertTrue(comparison.passed)
        let renderMedian = comparison.deltas.first { $0.metricName == "render.median" }
        XCTAssertNotNil(renderMedian)
        XCTAssertEqual(renderMedian!.deltaPercent, -25.0, accuracy: 1e-6)
    }

    // MARK: - Comparator: fail cases

    func testMedianRegressionPastThresholdFails() {
        // Baseline median 1.5, current 1.8 → +20 %; default threshold 10 % → FAIL.
        let base    = makeReport(label: "base",    render: (1.5, 3.0), encode: (1.0, 2.0))
        let current = makeReport(label: "current", render: (1.8, 3.0), encode: (1.0, 2.0))

        let comparison = BenchmarkComparison.compare(baseline: base, current: current)
        XCTAssertFalse(comparison.passed)
        let renderMedian = comparison.deltas.first { $0.metricName == "render.median" }
        XCTAssertNotNil(renderMedian)
        XCTAssertFalse(renderMedian!.passed)
        XCTAssertEqual(renderMedian!.deltaPercent, 20.0, accuracy: 1e-6)
    }

    func testP95RegressionPastThresholdFails() {
        let base    = makeReport(label: "base",    render: (1.5, 3.0), encode: (1.0, 2.0))
        let current = makeReport(label: "current", render: (1.5, 3.6), encode: (1.0, 2.0)) // +20 % p95
        let comparison = BenchmarkComparison.compare(baseline: base, current: current)
        XCTAssertFalse(comparison.passed)
        let renderP95 = comparison.deltas.first { $0.metricName == "render.p95" }
        XCTAssertNotNil(renderP95)
        XCTAssertFalse(renderP95!.passed)
    }

    func testCustomThresholdIsRespected() {
        // With a relaxed 25 % median threshold, the same +20 % regression passes.
        let base    = makeReport(label: "base",    render: (1.5, 3.0), encode: (1.0, 2.0))
        let current = makeReport(label: "current", render: (1.8, 3.0), encode: (1.0, 2.0))
        let lenient = BenchmarkComparison.Threshold(medianPercent: 25.0, p95Percent: 25.0)
        let comparison = BenchmarkComparison.compare(baseline: base, current: current, threshold: lenient)
        XCTAssertTrue(comparison.passed)
    }

    // MARK: - Comparator: edge cases

    func testPhasesOnlyInOneReportAreSkipped() {
        let base = makeReport(label: "base", render: (1.5, 3.0), encode: (1.0, 2.0))
        let currentExtra = BenchmarkReport(
            timestamp: Date(),
            label: "current",
            input: base.input, config: base.config, system: base.system,
            stats: ["render": makeStats(median: 1.5, p95: 3.0)]) // no "encode"
        let comparison = BenchmarkComparison.compare(baseline: base, current: currentExtra)
        // Only the shared "render" phase compared → 2 deltas, not 4.
        XCTAssertEqual(comparison.deltas.count, 2)
        XCTAssertTrue(comparison.passed)
    }

    func testRejectsInvalidPrimaryTimingsOnEitherSide() {
        let valid = makeReport(label: "valid", render: (1, 2), encode: (0, 0))
        XCTAssertTrue(BenchmarkComparison.compare(baseline: valid, current: valid).passed)
        for pair: (Double, Double) in [(0, 0), (0, 1), (1, 0), (-1, 1), (.nan, 1), (1, .infinity)] {
            let invalid = makeReport(label: "invalid", render: pair, encode: (0, 0))
            XCTAssertFalse(BenchmarkComparison.compare(baseline: valid, current: invalid).passed)
            XCTAssertFalse(BenchmarkComparison.compare(baseline: invalid, current: valid).passed)
            XCTAssertFalse(BenchmarkComparison.compare(baseline: invalid, current: invalid).passed)
        }
    }

    func testRejectsMissingOrIncompletePrimarySamplesEvenWithSharedOptionalStats() {
        let base = makeReport(label: "base", render: (1, 2), encode: (1, 2))
        for stats: [String: BenchmarkReport.FrameStatsSnapshot] in [
            [:], ["load": makeStats(median: 1, p95: 2)], ["encode": makeStats(median: 1, p95: 2)],
            ["render": makeStats(median: 1, p95: 2, count: 0)],
            ["render": makeStats(median: 1, p95: 2, count: 499)]
        ] {
            let report = BenchmarkReport(timestamp: Date(), label: "missing", input: base.input,
                                         config: base.config, system: base.system, stats: stats)
            XCTAssertFalse(BenchmarkComparison.compare(baseline: base, current: report).passed)
            XCTAssertFalse(BenchmarkComparison.compare(baseline: report, current: base).passed)
        }
    }

    func testNonCrowdWorkloadMismatchFailsEvenWhenTimingsMatch() {
        let base = makeReport(label: "base", render: (1, 2), encode: (1, 2))
        let load = BenchmarkReport.Config(mode: "load", width: 1024, height: 1024, sampleCount: 1,
                                          loading: "default", springBoneQuality: "ultra", lighting: "standard")
        let other = BenchmarkReport.Input(vrm: "other.vrm", vrma: nil, frames: 500, warmup: 30)
        for (input, config) in [(other, base.config), (base.input, load)] {
            let report = BenchmarkReport(timestamp: Date(), label: "mismatch", input: input,
                                         config: config, system: base.system, stats: base.stats)
            XCTAssertFalse(BenchmarkReport.workloadsMatch(baseline: base, current: report))
            XCTAssertFalse(BenchmarkComparison.compare(baseline: base, current: report).passed)
        }
    }

    func testRenderTableContainsExpectedColumns() {
        let base    = makeReport(label: "base",    render: (1.5, 3.0), encode: (1.0, 2.0))
        let current = makeReport(label: "current", render: (1.8, 3.0), encode: (1.0, 2.0))
        let table = BenchmarkComparison.compare(baseline: base, current: current).renderTable()
        XCTAssertTrue(table.contains("metric"))
        XCTAssertTrue(table.contains("baseline"))
        XCTAssertTrue(table.contains("current"))
        XCTAssertTrue(table.contains("delta"))
        XCTAssertTrue(table.contains("render.median"))
        XCTAssertTrue(table.contains("FAIL"))
    }

    func testCrowdMetadataRoundTripsAndLegacyReportsRemainReadable() throws {
        let legacy = makeReport(label: "legacy", render: (1, 2), encode: (0.5, 1))
        XCTAssertNil(try BenchmarkReport.decode(from: legacy.encodeJSON()).crowd)
        let crowd = BenchmarkReport.Crowd(
            workload: .init(avatarCount: 64, spacing: 1.2, layout: "grid", load: "instance", policy: "full",
                            submission: "shared", framesInFlight: 3, fps: 60, springBoneEnabled: true,
                            outlineScale: 1, cameraOffsetY: 0, depthPrepass: false, wireframe: false, debugUVs: 0),
            device: "Test GPU", osVersion: "Test OS", metalAllocatedBytes: 1024,
            loadMilliseconds: 10, wallMilliseconds: 100,
            counters: ["drawCalls": 1280, "visibleAvatars": 64])
        let report = BenchmarkReport(timestamp: legacy.timestamp, label: legacy.label, input: legacy.input,
                                     config: legacy.config, system: legacy.system, stats: legacy.stats, crowd: crowd)
        XCTAssertEqual(try BenchmarkReport.decode(from: report.encodeJSON()), report)
    }

    func testCrowdBaselineWithADifferentWorkloadIsRejected() {
        let base = makeReport(label: "base", render: (1, 2), encode: (0.5, 1))
        func crowd(load: String) -> BenchmarkReport.Crowd {
            .init(workload: .init(avatarCount: 8, spacing: 1.2, layout: "grid", load: load, policy: "full",
                                  submission: "shared", framesInFlight: 3, fps: 60, springBoneEnabled: true,
                                  outlineScale: 1, cameraOffsetY: 0, depthPrepass: false, wireframe: false, debugUVs: 0),
                  device: "GPU", osVersion: "OS", metalAllocatedBytes: 0,
                  loadMilliseconds: 0, wallMilliseconds: 0, counters: [:])
        }
        func with(_ crowd: BenchmarkReport.Crowd?) -> BenchmarkReport {
            BenchmarkReport(timestamp: base.timestamp, label: base.label, input: base.input,
                            config: base.config, system: base.system, stats: base.stats, crowd: crowd)
        }
        XCTAssertTrue(BenchmarkReport.workloadsMatch(baseline: with(crowd(load: "instance")), current: with(crowd(load: "instance"))))
        XCTAssertFalse(BenchmarkReport.workloadsMatch(baseline: with(crowd(load: "instance")), current: with(crowd(load: "separate"))))
        XCTAssertFalse(BenchmarkReport.workloadsMatch(baseline: with(nil), current: with(crowd(load: "instance"))))
        XCTAssertTrue(BenchmarkReport.workloadsMatch(baseline: with(nil), current: with(nil)))
    }
}
