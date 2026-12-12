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
import simd

/// A gesture clock is shared by all the controls of one tail. Sampling has no
/// side effects, so adding a control cannot change the sequence of gestures.
struct VRMTailGesture {
    typealias State = VRMAppendageController.State
    private var random: UInt64
    private var seconds: Double = 0
    private var rate: Double = 1
    private var amplitude: Float = 1
    private var flourish = true
    private var phrasing: Float = 0

    init(seed: UInt64) { random = seed }

    private mutating func unit() -> Float {
        random = random &* 6364136223846793005 &+ 1442695040888963407
        return Float(random >> 40) / 16777216
    }

    mutating func begin() {
        seconds = 0
        rate = 1
        amplitude = 1
        flourish = true
        phrasing = 0
    }

    private static func duration(_ state: State) -> Double? {
        switch state {
        case .idle: return 10
        case .flirtatious: return 6.2
        case .cute: return 2.6
        default: return nil
        }
    }

    mutating func advance(_ state: State, by dt: Double) {
        guard let period = Self.duration(state) else { return }
        seconds += dt
        // Retain the overshoot in wall time to avoid phase drift at low FPS.
        if seconds >= period * rate {
            seconds -= period * rate
            rate = 0.91 + 0.18 * Double(unit())
            amplitude = 0.86 + 0.14 * unit()
            flourish = unit() > 0.45
            phrasing = (unit() - 0.5) * 0.26
        }
    }

    struct Curve {
        let time: Float

        func ease(_ a: Float, _ b: Float) -> Float {
            let x = min(1, max(0, (time - a) / (b - a)))
            return x * x * (3 - 2 * x)
        }

        func pulse(_ a: Float, _ peak: Float, _ b: Float) -> Float {
            ease(a, peak) - ease(peak, b)
        }

        // One turn in depth and two in the image plane. Ease into both ends.
        func loop(_ a: Float, _ b: Float) -> SIMD2<Float> {
            let u = ease(a, b)
            let angle = 2 * Float.pi * u
            return SIMD2(sin(angle), sin(2 * angle)) * sin(.pi * u)
        }
    }

    /// Angles are local *increments*. Summed sweep reaches 10/25/50/75/100%
    /// along the chain. Roll and hook flexion peak farther down the tail.
    struct Segment {
        let index: Int
        let sweep: Float
        let curl: Float
        let flick: Float
        let wave: Float

        static let chain: [Segment] = [
            .init(index: 0, sweep: 0.10, curl: 0, flick: 0, wave: 0.14),
            .init(index: 1, sweep: 0.15, curl: 0, flick: 0, wave: 0.49),
            .init(index: 2, sweep: 0.25, curl: 0.08, flick: 0, wave: 0.08),
            .init(index: 3, sweep: 0.25, curl: 0.32, flick: 0.15, wave: -0.34),
            .init(index: 4, sweep: 0.25, curl: 0.60, flick: 0.85, wave: -0.37)
        ]
        static let base = Segment(index: 0, sweep: 1, curl: 0, flick: 0, wave: 0)
        static let tip = Segment(index: 4, sweep: 0, curl: 1, flick: 1, wave: 0)
    }

    func sample(_ state: State, segment: Segment) -> SIMD3<Float> {
        let progress = Float(segment.index) / 4
        let delay: Float = state == .cute ? 0.048 : 0.080
        let t = Float(seconds / rate) - delay * Float(segment.index)
        // Vary the spacing between accents without shifting either cycle boundary.
        guard let period = Self.duration(state).map(Float.init) else { return .zero }
        let phase = min(1, max(0, t / period))
        let curve = Curve(time: t + phrasing * period * phase * (1 - phase))
        let ease = curve.ease
        let pulse = curve.pulse
        let sway, depth, curl, flick: Float
        switch state {
        case .idle:
            // Quiet at the crest from 3 to 3.6 s, then one and two flicks.
            let loop = curve.loop(6.85, 9.00)
            sway = 19 * ease(0, 2) - 36 * ease(3.9, 6.14) + 17 * ease(7, 9.65) + 8 * loop.y
            depth = 11 * pulse(0.2, 1.58, 2.65) - 10 * pulse(3.92, 5.48, 6.6) + 12 * loop.x
            curl = -16 * pulse(0.2, 1.54, 2.65) + 25 * (ease(1.7, 2.68) - ease(3.85, 4.9))
                - 10 * pulse(4.55, 6.2, 8.9)
            flick = 17 * pulse(3.28, 3.43, 3.68) + 21 * pulse(6.18, 6.26, 6.39)
                - 14 * pulse(6.41, 6.51, 6.68)
        case .flirtatious:
            let loop = flourish ? curve.loop(3.72, 5.65) : .zero
            // Anticipation, a held hook, then an asymmetric release.
            sway = -20 * ease(0.08, 1.21) + 40 * ease(2.45, 4.05) - 20 * ease(4.62, 5.82)
            depth = -12 * pulse(0.1, 0.82, 1.55) + 10 * (ease(0.97, 1.55) - ease(2.5, 3.76))
                + 12 * loop.x
            curl = 42 * (ease(0.62, 1.55) - ease(2.5, 4.18)) - 2.1 * pulse(4.18, 4.42, 5.3)
            flick = 20 * pulse(3.94, 4.08, 4.32) - 14 * pulse(4.34, 4.47, 4.65) + 16 * loop.y
        case .cute:
            let bounce = pulse(0.58, 0.77, 1.02)
            sway = -29 * ease(0, 0.33) + 56 * ease(0.61, 1.35) - 27 * ease(1.49, 2.34) - 4 * bounce
            depth = 14 * pulse(0, 0.31, 0.96) - 12 * pulse(0.95, 1.43, 2.23)
            curl = 48 * pulse(0.05, 0.38, 1.17) - 28 * pulse(1.17, 1.39, 1.86)
                + 5.76 * pulse(1.86, 2.03, 2.37)
            flick = 18 * pulse(0.36, 0.43, 0.54) - 12 * pulse(0.57, 0.63, 0.73)
        default:
            return .zero
        }
        // As the shaft turns over and points down, the depth axis must
        // turn with it. Otherwise depth impulses on the tip cancel the base.
        let angle = progress * .pi
        // A zero-sum travelling bend slides the hook as a unit. The shaft
        // leads, the far side counters, and the tip retains its curl.
        let wave: Float
        switch state {
        case .idle: wave = 17 * pulse(0, 1.58, 2.65) - 5 * pulse(4.6, 6.1, 8.8)
        case .cute: wave = sway * 0.63
        default: wave = sway
        }
        let bend = sway * segment.sweep + wave * segment.wave
        // Roll through the middle with an opposing flexion at each end.
        let counterBend = (0.65 - progress) * segment.sweep * depth * 1.65
        let flex = curl * segment.curl + flick * segment.flick + counterBend
        let roll = depth * segment.sweep + flick * segment.flick * 0.49
        return SIMD3(roll * cos(angle), roll * sin(angle), bend + flex) * amplitude
    }
}
