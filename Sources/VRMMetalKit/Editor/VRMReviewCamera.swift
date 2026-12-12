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

/// An orthographic review camera with a measurable scale.
///
/// All positions are world space in metres, +Y up. `height` metres span the image
/// vertically, so ``metresPerPixel(viewport:)`` is constant across the frame and
/// measurements made on a capture are exact. Two cameras with equal values produce the same
/// matrices on every machine.
public struct VRMReviewCamera: Sendable, Equatable, Codable {
    /// Standard framings, named from the avatar's own point of view.
    public enum View: String, Sendable, Codable, CaseIterable {
        case front
        /// Camera on the avatar's left side: the image shows the left profile.
        case leftProfile
        case rightProfile
        case rear
    }

    /// World point at the image centre.
    public var target: SIMD3<Float>
    /// Unit vector from ``target`` toward the camera.
    public var direction: SIMD3<Float>
    /// World metres covered by the image height.
    public var height: Float
    /// Distance from ``target`` to the camera. It does not affect scale; it only has to
    /// keep the avatar between the renderer's 0.1 m and 100 m clip planes.
    public var distance: Float

    public init(target: SIMD3<Float>, direction: SIMD3<Float>, height: Float, distance: Float = 20) {
        self.target = target
        self.direction = simd_normalize(direction)
        self.height = height
        self.distance = distance
    }

    /// Frames an avatar standing on `floorY`.
    ///
    /// The floor sits exactly `margin` × the framed height above the bottom edge in every
    /// view, so captures of different views, revisions or growth stages line up.
    ///
    /// - Parameters:
    ///   - view: Which side to look at.
    ///   - facing: Unit vector the avatar faces. VRM 1.0 avatars face +Z.
    ///   - subjectHeight: Height above the floor to fit, metres.
    ///   - floorY: World height of the floor.
    ///   - margin: Empty space below the floor and above the subject, as a fraction of `subjectHeight`.
    public init(
        _ view: View,
        facing: SIMD3<Float> = [0, 0, 1],
        subjectHeight: Float,
        floorY: Float = 0,
        margin: Float = 0.06
    ) {
        let forward = simd_normalize(SIMD3(facing.x, 0, facing.z))
        let left = simd_cross(SIMD3<Float>(0, 1, 0), forward)
        let direction: SIMD3<Float> = switch view {
        case .front: forward
        case .rear: -forward
        case .leftProfile: left
        case .rightProfile: -left
        }
        self.init(
            target: [0, floorY + subjectHeight * 0.5, 0],
            direction: direction,
            height: subjectHeight * (1 + margin * 2))
    }

    /// Framing for `model` from its bind-pose bounds.
    public static func framing(_ model: VRMModel, _ view: View, floorY: Float = 0, margin: Float = 0.06) -> VRMReviewCamera {
        let bounds = model.modelLocalBounds
        return VRMReviewCamera(
            view,
            facing: model.specVersion == .v0_0 ? [0, 0, -1] : [0, 0, 1],
            subjectHeight: max(bounds.max.y - floorY, 0.1),
            floorY: floorY,
            margin: margin)
    }

    /// World-to-view transform.
    public var viewMatrix: float4x4 {
        let eye = target + direction * distance
        let up: SIMD3<Float> = abs(direction.y) > 0.999 ? [0, 0, -1] : [0, 1, 0]
        let z = direction
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        return float4x4(columns: (
            SIMD4(x.x, y.x, z.x, 0),
            SIMD4(x.y, y.y, z.y, 0),
            SIMD4(x.z, y.z, z.z, 0),
            SIMD4(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)))
    }

    /// World metres covered by one pixel of an image `viewport` pixels in size.
    public func metresPerPixel(viewport: SIMD2<Int>) -> Float { height / Float(viewport.y) }

    /// Pixel position (origin top-left, pixel centres at .5) of a world point.
    public func pixel(of world: SIMD3<Float>, viewport: SIMD2<Int>) -> SIMD2<Float> {
        let view = viewMatrix * SIMD4(world, 1)
        let scale = Float(viewport.y) / height
        return SIMD2(Float(viewport.x) * 0.5 + view.x * scale, Float(viewport.y) * 0.5 - view.y * scale)
    }

    /// World point at `pixel` on the plane through ``target`` facing the camera.
    public func world(at pixel: SIMD2<Float>, viewport: SIMD2<Int>) -> SIMD3<Float> {
        let scale = height / Float(viewport.y)
        let x = (pixel.x - Float(viewport.x) * 0.5) * scale
        let y = (Float(viewport.y) * 0.5 - pixel.y) * scale
        let view = viewMatrix
        let right = SIMD3(view[0].x, view[1].x, view[2].x)
        let up = SIMD3(view[0].y, view[1].y, view[2].y)
        return target + right * x + up * y
    }

    /// Points `renderer` through this camera for an image `viewport` pixels in size.
    public func apply(to renderer: VRMRenderer, viewport: SIMD2<Int>) {
        renderer.useOrthographic = true
        renderer.orthoSize = height
        renderer.viewMatrix = viewMatrix
        renderer.projectionMatrix = renderer.makeProjectionMatrix(
            aspectRatio: Float(viewport.x) / Float(viewport.y))
    }
}
