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

import Accelerate
import Foundation
import simd

/// Stack-allocated tuple of the five VRM viseme weights (`aa`, `ih`, `ou`, `ee`, `oh`).
public struct VRMVisemeWeights: Sendable, Equatable {
    public var aa: Float
    public var ih: Float
    public var ou: Float
    public var ee: Float
    public var oh: Float

    public static let zero = VRMVisemeWeights(aa: 0, ih: 0, ou: 0, ee: 0, oh: 0)

    public init(aa: Float = 0, ih: Float = 0, ou: Float = 0, ee: Float = 0, oh: Float = 0) {
        self.aa = aa
        self.ih = ih
        self.ou = ou
        self.ee = ee
        self.oh = oh
    }

    @inline(__always)
    public subscript(_ preset: VRMExpressionPreset) -> Float {
        switch preset {
        case .aa: return aa
        case .ih: return ih
        case .ou: return ou
        case .ee: return ee
        case .oh: return oh
        default: return 0
        }
    }
}

/// One analysed window of microphone audio expressed as VRM viseme weights.
public struct VisemeFrame: Sendable, Equatable {
    /// Gated, normalised loudness in `0...1`. Zero means below the noise gate.
    public var volume: Float
    /// Weights for the five VRM visemes (`aa`, `ih`, `ou`, `ee`, `oh`), already scaled by ``volume``.
    public var weights: [VRMExpressionPreset: Float]
    /// Stack-friendly value representation of the five viseme weights.
    public var fastWeights: VRMVisemeWeights
    /// The viseme with the largest weight, or `nil` when silent.
    public var dominant: VRMExpressionPreset?
    /// First-formant estimate in Hz, `nil` when silent.
    public var f1: Float?
    /// Second-formant estimate in Hz, `nil` when silent.
    public var f2: Float?

    /// A silent frame: zero volume, zero weights.
    public static let silent = VisemeFrame(
        volume: 0,
        weights: [:],
        fastWeights: .zero,
        dominant: nil,
        f1: nil,
        f2: nil
    )

    public init(
        volume: Float,
        weights: [VRMExpressionPreset: Float],
        fastWeights: VRMVisemeWeights? = nil,
        dominant: VRMExpressionPreset?,
        f1: Float?,
        f2: Float?
    ) {
        self.volume = volume
        self.weights = weights
        self.fastWeights = fastWeights ?? VRMVisemeWeights(
            aa: weights[.aa] ?? 0,
            ih: weights[.ih] ?? 0,
            ou: weights[.ou] ?? 0,
            ee: weights[.ee] ?? 0,
            oh: weights[.oh] ?? 0
        )
        self.dominant = dominant
        self.f1 = f1
        self.f2 = f2
    }
}

/// Classifies a window of PCM audio into VRM viseme weights from a formant estimate
/// accelerated with Apple `Accelerate` (`vDSP`).
public final class AudioVisemeAnalyzer: @unchecked Sendable {

    public struct Config: Sendable, Equatable {
        /// Sample rate of the incoming PCM in Hz.
        public var sampleRate: Double
        /// Analysis window in samples. 1024 at 48 kHz is about 21 ms.
        public var windowSize: Int
        /// RMS amplitude below which the frame is treated as silence.
        public var noiseGate: Float
        /// RMS amplitude at which ``VisemeFrame/volume`` reaches 1.
        public var fullScaleRMS: Float
        /// Exponent applied to the normalised loudness; values below 1 open the mouth sooner on quiet speech.
        public var volumeCurve: Float
        /// Softmax sharpness for viseme scoring. Higher values pick a single viseme more decisively.
        public var sharpness: Float
        /// Frequency band searched for the first formant.
        public var f1Band: ClosedRange<Float>
        /// Frequency band searched for the second formant.
        public var f2Band: ClosedRange<Float>

        public init(
            sampleRate: Double,
            windowSize: Int = 1024,
            noiseGate: Float = 0.01,
            fullScaleRMS: Float = 0.15,
            volumeCurve: Float = 0.6,
            sharpness: Float = 5.0,
            f1Band: ClosedRange<Float> = 150...800,
            f2Band: ClosedRange<Float> = 800...3500
        ) {
            self.sampleRate = sampleRate
            self.windowSize = windowSize
            self.noiseGate = noiseGate
            self.fullScaleRMS = fullScaleRMS
            self.volumeCurve = volumeCurve
            self.sharpness = sharpness
            self.f1Band = f1Band
            self.f2Band = f2Band
        }
    }

    /// Canonical (F1, F2) pairs in Hz for the five VRM visemes.
    public static let formantPrototypes: [VRMExpressionPreset: SIMD2<Float>] = [
        .aa: SIMD2<Float>(730, 1090),
        .ih: SIMD2<Float>(270, 2290),
        .ou: SIMD2<Float>(300, 870),
        .ee: SIMD2<Float>(530, 1840),
        .oh: SIMD2<Float>(570, 840)
    ]

    private static let orderedPrototypes: (
        SIMD2<Float>, SIMD2<Float>, SIMD2<Float>, SIMD2<Float>, SIMD2<Float>
    ) = (
        SIMD2<Float>(730, 1090),
        SIMD2<Float>(270, 2290),
        SIMD2<Float>(300, 870),
        SIMD2<Float>(530, 1840),
        SIMD2<Float>(570, 840)
    )

    /// The five visemes this analyser emits.
    public static let visemes: [VRMExpressionPreset] = [.aa, .ih, .ou, .ee, .oh]

    public let config: Config

    private let window: [Float]
    private let binFrequencies: [Float]
    private let f1Bins: Range<Int>
    private let f2Bins: Range<Int>

    private let dftSetup: vDSP_DFT_Setup?
    private let fallbackCosTable: [Float]
    private let fallbackSinTable: [Float]

    private let scratchLock = NSLock()
    private var frameScratch: [Float]
    private var splitInRe: [Float]
    private var splitInIm: [Float]
    private var splitOutRe: [Float]
    private var splitOutIm: [Float]
    private var powerScratch: [Float]

    public init(config: Config) {
        precondition(config.windowSize >= 64, "windowSize must be at least 64 samples")
        precondition(config.sampleRate > 0, "sampleRate must be positive")
        self.config = config

        let n = config.windowSize
        window = (0..<n).map { i in 0.5 - 0.5 * cos(2 * Float.pi * Float(i) / Float(n - 1)) }

        let binHz = Float(config.sampleRate) / Float(n)
        let maxHz = max(config.f1Band.upperBound, config.f2Band.upperBound)
        let binCount = min(n / 2, Int((maxHz / binHz).rounded(.up)) + 1)
        let frequencies = (0..<binCount).map { Float($0) * binHz }
        binFrequencies = frequencies

        func bins(for band: ClosedRange<Float>) -> Range<Int> {
            let lo = frequencies.firstIndex { $0 >= band.lowerBound } ?? binCount
            let hi = frequencies.lastIndex { $0 <= band.upperBound }.map { $0 + 1 } ?? lo
            return lo..<max(lo, hi)
        }
        f1Bins = bins(for: config.f1Band)
        f2Bins = bins(for: config.f2Band)

        let isValidDFTLength: Bool = {
            var m = n
            while m % 2 == 0 { m /= 2 }
            return m == 1 || m == 3 || m == 5 || m == 15
        }()

        if isValidDFTLength && n % 2 == 0,
           let setup = vDSP_DFT_zrop_CreateSetup(nil, vDSP_Length(n), .FORWARD) {
            self.dftSetup = setup
            self.fallbackCosTable = []
            self.fallbackSinTable = []
            let halfN = n / 2
            self.splitInRe = [Float](repeating: 0, count: halfN)
            self.splitInIm = [Float](repeating: 0, count: halfN)
            self.splitOutRe = [Float](repeating: 0, count: halfN)
            self.splitOutIm = [Float](repeating: 0, count: halfN)
            self.powerScratch = [Float](repeating: 0, count: max(binCount, halfN))
        } else {
            self.dftSetup = nil
            var cosT = [Float](repeating: 0, count: binCount * n)
            var sinT = [Float](repeating: 0, count: binCount * n)
            for k in 0..<binCount {
                for i in 0..<n {
                    let phase = 2 * Float.pi * Float(k * i) / Float(n)
                    cosT[k * n + i] = cos(phase)
                    sinT[k * n + i] = sin(phase)
                }
            }
            self.fallbackCosTable = cosT
            self.fallbackSinTable = sinT
            self.splitInRe = []
            self.splitInIm = []
            self.splitOutRe = []
            self.splitOutIm = []
            self.powerScratch = [Float](repeating: 0, count: binCount)
        }
        self.frameScratch = [Float](repeating: 0, count: n)
    }

    deinit {
        if let dftSetup {
            vDSP_DFT_DestroySetup(dftSetup)
        }
    }

    public convenience init(sampleRate: Double) {
        self.init(config: Config(sampleRate: sampleRate))
    }

    public func analyze(_ samples: [Float]) -> VisemeFrame {
        samples.withUnsafeBufferPointer { analyze($0) }
    }

    public func analyze(_ samples: UnsafeBufferPointer<Float>) -> VisemeFrame {
        let n = config.windowSize
        let count = samples.count
        guard count > 0, let sampleBase = samples.baseAddress else { return .silent }

        let offset = max(0, count - n)
        let used = count - offset
        let srcPtr = sampleBase.advanced(by: offset)

        var sumSquares: Float = 0
        vDSP_svesq(srcPtr, 1, &sumSquares, vDSP_Length(used))
        let rms = (sumSquares / Float(used)).squareRoot()
        guard rms > config.noiseGate else { return .silent }

        let normalised = min(1, (rms - config.noiseGate) / max(1e-6, config.fullScaleRMS - config.noiseGate))
        let volume = pow(normalised, config.volumeCurve)

        let binCount = binFrequencies.count
        guard binCount > 0 else {
            return VisemeFrame(volume: volume, weights: [:], fastWeights: .zero, dominant: nil, f1: nil, f2: nil)
        }

        let (f1Opt, f2Opt): (Float?, Float?) = scratchLock.withLock {
            let pad = n - used
            frameScratch.withUnsafeMutableBufferPointer { frameBuf in
                guard let fBase = frameBuf.baseAddress else { return }
                if pad > 0 {
                    vDSP_vclr(fBase, 1, vDSP_Length(pad))
                }
                window.withUnsafeBufferPointer { winBuf in
                    vDSP_vmul(
                        srcPtr, 1,
                        winBuf.baseAddress!.advanced(by: pad), 1,
                        fBase.advanced(by: pad), 1,
                        vDSP_Length(used)
                    )
                }
            }

            if let dftSetup {
                let halfN = n / 2
                frameScratch.withUnsafeBufferPointer { frameBuf in
                    splitInRe.withUnsafeMutableBufferPointer { inRe in
                        splitInIm.withUnsafeMutableBufferPointer { inIm in
                            var splitIn = DSPSplitComplex(realp: inRe.baseAddress!, imagp: inIm.baseAddress!)
                            frameBuf.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: halfN) { cplx in
                                vDSP_ctoz(cplx, 2, &splitIn, 1, vDSP_Length(halfN))
                            }
                            splitOutRe.withUnsafeMutableBufferPointer { outRe in
                                splitOutIm.withUnsafeMutableBufferPointer { outIm in
                                    vDSP_DFT_Execute(
                                        dftSetup,
                                        inRe.baseAddress!,
                                        inIm.baseAddress!,
                                        outRe.baseAddress!,
                                        outIm.baseAddress!
                                    )
                                    outIm[0] = 0
                                    var splitOut = DSPSplitComplex(realp: outRe.baseAddress!, imagp: outIm.baseAddress!)
                                    powerScratch.withUnsafeMutableBufferPointer { powBuf in
                                        vDSP_zvmags(&splitOut, 1, powBuf.baseAddress!, 1, vDSP_Length(binCount))
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                frameScratch.withUnsafeBufferPointer { f in
                    fallbackCosTable.withUnsafeBufferPointer { c in
                        fallbackSinTable.withUnsafeBufferPointer { s in
                            for k in 0..<binCount {
                                var re: Float = 0
                                var im: Float = 0
                                let base = k * n
                                vDSP_dotpr(f.baseAddress!, 1, c.baseAddress!.advanced(by: base), 1, &re, vDSP_Length(n))
                                vDSP_dotpr(f.baseAddress!, 1, s.baseAddress!.advanced(by: base), 1, &im, vDSP_Length(n))
                                powerScratch[k] = re * re + im * im
                            }
                        }
                    }
                }
            }

            return (
                centroid(powerScratch, bins: f1Bins),
                centroid(powerScratch, bins: f2Bins)
            )
        }

        guard let f1 = f1Opt, let f2 = f2Opt else {
            return VisemeFrame(volume: volume, weights: [:], fastWeights: .zero, dominant: nil, f1: nil, f2: nil)
        }

        @inline(__always)
        func score(for proto: SIMD2<Float>) -> Float {
            let d1 = log2(f1 / proto.x)
            let d2 = log2(f2 / proto.y)
            return -config.sharpness * (d1 * d1 + d2 * d2).squareRoot()
        }

        let p = Self.orderedPrototypes
        let s0 = score(for: p.0)
        let s1 = score(for: p.1)
        let s2 = score(for: p.2)
        let s3 = score(for: p.3)
        let s4 = score(for: p.4)
        let maxS = max(max(max(s0, s1), max(s2, s3)), s4)

        let e0 = exp(s0 - maxS)
        let e1 = exp(s1 - maxS)
        let e2 = exp(s2 - maxS)
        let e3 = exp(s3 - maxS)
        let e4 = exp(s4 - maxS)
        let invTotal = volume / (e0 + e1 + e2 + e3 + e4)

        let wAA = e0 * invTotal
        let wIH = e1 * invTotal
        let wOU = e2 * invTotal
        let wEE = e3 * invTotal
        let wOH = e4 * invTotal

        let fast = VRMVisemeWeights(aa: wAA, ih: wIH, ou: wOU, ee: wEE, oh: wOH)
        let presets: [(VRMExpressionPreset, Float)] = [
            (.aa, wAA), (.ih, wIH), (.ou, wOU), (.ee, wEE), (.oh, wOH)
        ]
        var dominant: VRMExpressionPreset?
        var best: Float = 0
        for (preset, w) in presets where w > best {
            best = w
            dominant = preset
        }

        let weights: [VRMExpressionPreset: Float] = [
            .aa: wAA, .ih: wIH, .ou: wOU, .ee: wEE, .oh: wOH
        ]
        return VisemeFrame(volume: volume, weights: weights, fastWeights: fast, dominant: dominant, f1: f1, f2: f2)
    }

    private func centroid(_ power: [Float], bins: Range<Int>) -> Float? {
        let count = bins.count
        guard count > 0 else { return nil }
        var weighted: Float = 0
        var total: Float = 0
        power.withUnsafeBufferPointer { pBuf in
            binFrequencies.withUnsafeBufferPointer { fBuf in
                let pStart = pBuf.baseAddress!.advanced(by: bins.lowerBound)
                let fStart = fBuf.baseAddress!.advanced(by: bins.lowerBound)
                vDSP_dotpr(pStart, 1, fStart, 1, &weighted, vDSP_Length(count))
                vDSP_sve(pStart, 1, &total, vDSP_Length(count))
            }
        }
        guard total > 1e-12 else { return nil }
        return weighted / total
    }
}
