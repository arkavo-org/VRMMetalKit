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
    }

    mutating func advance(_ state: State, by dt: Double) {
        let period: Double
        switch state {
        case .idle: period = 10
        case .flirtatious: period = 6.2
        case .cute: period = 2.6
        default: return
        }
        seconds += dt
        // Retain the overshoot in wall time to avoid phase drift at low FPS.
        if seconds >= period * rate {
            seconds -= period * rate
            rate = 0.91 + 0.18 * Double(unit())
            amplitude = 0.86 + 0.14 * unit()
            flourish = unit() > 0.45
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

        static let chain: [Segment] = [
            .init(index: 0, sweep: 0.10, curl: 0, flick: 0),
            .init(index: 1, sweep: 0.15, curl: 0, flick: 0),
            .init(index: 2, sweep: 0.25, curl: 0.08, flick: 0),
            .init(index: 3, sweep: 0.25, curl: 0.32, flick: 0.15),
            .init(index: 4, sweep: 0.25, curl: 0.60, flick: 0.85)
        ]
        static let base = Segment(index: 0, sweep: 1, curl: 0, flick: 0)
        static let tip = Segment(index: 4, sweep: 0, curl: 1, flick: 1)
    }

    func sample(_ state: State, segment: Segment) -> SIMD3<Float> {
        let progress = Float(segment.index) / 4
        let delay: Float = state == .cute ? 0.048 : 0.080
        let t = Float(seconds / rate) - delay * Float(segment.index)
        let curve = Curve(time: t)
        let ease = curve.ease
        let pulse = curve.pulse
        let sway, depth, curl, flick: Float
        switch state {
        case .idle:
            // Quiet at the crest from 3 to 3.6 s, then one and two flicks.
            let loop = curve.loop(6.85, 9.00)
            sway = 17 * ease(0, 2) - 31 * ease(3.9, 6.14) + 14 * ease(7, 9.65) + 6 * loop.y
            depth = 9 * pulse(0.2, 1.58, 2.65) - 8 * pulse(3.92, 5.48, 6.6) + 11 * loop.x
            curl = 23 * (ease(1.7, 2.68) - ease(3.85, 4.9)) - 10 * pulse(4.55, 6.2, 8.9)
            flick = 15 * pulse(3.28, 3.43, 3.68) + 18 * pulse(6.18, 6.26, 6.39)
                - 12 * pulse(6.41, 6.51, 6.68)
        case .flirtatious:
            let loop = flourish ? curve.loop(3.72, 5.65) : .zero
            // Anticipation, a held hook, then an asymmetric release.
            sway = -20 * ease(0.12, 1.55) + 39 * ease(2.42, 4.32) - 19 * ease(4.66, 5.82)
            depth = 11 * pulse(0.35, 1.62, 3.8) + 10 * loop.x
            curl = 39 * (ease(0.45, 1.56) - ease(2.45, 4.56)) - 1.95 * pulse(4.56, 4.8, 5.35)
            flick = 17 * pulse(3.93, 4.06, 4.30) - 11 * pulse(4.32, 4.44, 4.63) + 14 * loop.y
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
        // Roll the bend axis from the rising shaft onto the transverse hook.
        // Opposed proximal and distal bends make the silhouette an S-curve.
        let angle = progress * .pi / 2
        let bend = sway * segment.sweep
        let counterBend = (0.60 - progress) * segment.sweep * depth
        let flex = curl * segment.curl + flick * segment.flick + counterBend
        let roll = depth * segment.sweep + flick * segment.flick * 0.28
        return SIMD3(roll * cos(angle), roll * sin(angle), bend + flex) * amplitude
    }
}
