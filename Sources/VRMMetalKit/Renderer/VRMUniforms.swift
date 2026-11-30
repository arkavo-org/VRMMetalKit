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

import simd

/// Uniform data structure for VRM rendering shaders.
/// Metal requires 16-byte alignment for all struct members.
struct Uniforms {
    // Transform matrices (64 bytes each)
    var modelMatrix = matrix_identity_float4x4                    // 64 bytes, offset 0
    var viewMatrix = matrix_identity_float4x4                     // 64 bytes, offset 64
    var projectionMatrix = matrix_identity_float4x4               // 64 bytes, offset 128
    var normalMatrix = matrix_identity_float4x4                   // 64 bytes, offset 192

    // Light 0 (key light) - Balanced lighting for VRM 0.0 and 1.0
    // Compromise: front-dominant with moderate top component
    // After shader negation (-lightDir), effective direction is (0.25, 0.5, 0.83)
    // This provides front lighting for VRM 1.0 while not breaking VRM 0.0 eyebrows
    var lightDirection_packed = SIMD4<Float>(-0.25, -0.5, -0.83, 0.0) // 16 bytes, offset 256 (xyz = direction)
    var lightColor_packed = SIMD4<Float>(1.0, 1.0, 1.0, 1.732)    // 16 bytes, offset 272 (xyz = color, w = intensity)
    var ambientColor_packed = SIMD4<Float>(0.05, 0.05, 0.05, 0.0)   // 16 bytes, offset 288 (SIMD3 + padding)

    // Light 1 (fill light)
    var light1Direction_packed = SIMD4<Float>(0, 0, 0, 0)         // 16 bytes, offset 304 (xyz = direction)
    var light1Color_packed = SIMD4<Float>(0, 0, 0, 0)             // 16 bytes, offset 320 (xyz = color, w = intensity)

    // Light 2 (rim/back light)
    var light2Direction_packed = SIMD4<Float>(0, 0, 0, 0)         // 16 bytes, offset 336 (xyz = direction)
    var light2Color_packed = SIMD4<Float>(0, 0, 0, 0)             // 16 bytes, offset 352 (xyz = color, w = intensity)

    // Other fields
    var viewportSize_packed = SIMD4<Float>(1280, 720, 0.0, 0.0)   // 16 bytes, offset 368 (SIMD2 + padding)
    var nearPlane_packed = SIMD4<Float>(0.1, 100.0, 0.0, 0.0)    // 16 bytes, offset 384 (2 floats + padding)
    var debugUVs: Int32 = 0                                       // 4 bytes, offset 400
    var lightNormalizationFactor: Float = 1.0                     // 4 bytes, offset 404
    var vrmVersion: Int32 = 0                                     // 0 = VRM 0.x (Half-Lambert), 1 = VRM 1.0 (raw dot)
    var useDualQuaternionSkinning: Float = 0          // #197: >0.5 = dual-quaternion skinning (opt-in), else LBS
    var toonBands: Int32 = 3                                      // 4 bytes, offset 416
    /// 0 = legacy MToon rim only. >0.5 = enable an additive directional rim
    /// term in the fragment shader:
    /// `pow(1 - N·V, power) * max(0, N·L) * lightColor * intensity`, summed
    /// over all enabled lights and added on top of the lit pass independently
    /// of base albedo. Lets a pure-black silhouette still show a directional
    /// warm edge.
    var additiveDirectionalRimEnabled: Float = 0                  // 4 bytes, offset 420
    /// Fresnel exponent for the additive rim. Higher = narrower rim. Typical 4..12.
    var additiveDirectionalRimPower: Float = 5                    // 4 bytes, offset 424
    /// 0 = third-person (default), 1 = first-person. Controls per-vertex head-bone culling.
    var cameraMode: UInt32 = 0                                    // 4 bytes, offset 428

    // Materialization (avatar spawn effect) — VMK#materialize.
    /// x = progress (0…1; >= 1 disables), y = style (VRMMaterializationStyle
    /// rawValue; 0 = off), z = world-space min Y, w = world-space max Y of the
    /// body, used to normalise the vertical sweep.
    var materializeParams = SIMD4<Float>(1.0, 0.0, 0.0, 1.0)      // 16 bytes, offset 432
    /// xyz = accent colour for edge glow / shell / glyphs, w = per-avatar seed.
    var materializeColor_packed = SIMD4<Float>(0.0, 1.0, 1.0, 0.0) // 16 bytes, offset 448
    /// xyz = world-space focus point for radial styles (chrome / hex / frost),
    /// w = boil phase (low 16 bits of VRMMaterialization.boilPhase).
    var materializeOrigin_packed = SIMD4<Float>(0.0, 0.85, 0.0, 0.0) // 16 bytes, offset 464
    /// Hemisphere ambient: `ambientColor` lights surfaces facing world +Y,
    /// this colour surfaces facing -Y. Equal to `ambientColor` for a uniform
    /// ambient.
    var groundAmbientColor_packed = SIMD4<Float>(0.05, 0.05, 0.05, 0.0) // 16 bytes, offset 480
    // Total: 496 bytes (31 x 16-byte blocks)

    // Computed properties for easy access
    var lightDirection: SIMD3<Float> {
        get { SIMD3<Float>(lightDirection_packed.x, lightDirection_packed.y, lightDirection_packed.z) }
        set { lightDirection_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, 0.0) }
    }

    var lightColor: SIMD3<Float> {
        get { SIMD3<Float>(lightColor_packed.x, lightColor_packed.y, lightColor_packed.z) }
        set { lightColor_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, simd_length(newValue)) }
    }

    /// Uniform ambient colour. Setting it also sets ``groundAmbientColor``,
    /// so the ambient is the same from every direction.
    var ambientColor: SIMD3<Float> {
        get { SIMD3<Float>(ambientColor_packed.x, ambientColor_packed.y, ambientColor_packed.z) }
        set {
            ambientColor_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, 0.0)
            groundAmbientColor_packed = ambientColor_packed
        }
    }

    var groundAmbientColor: SIMD3<Float> {
        get { SIMD3<Float>(groundAmbientColor_packed.x, groundAmbientColor_packed.y, groundAmbientColor_packed.z) }
        set { groundAmbientColor_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, 0.0) }
    }

    var light1Direction: SIMD3<Float> {
        get { SIMD3<Float>(light1Direction_packed.x, light1Direction_packed.y, light1Direction_packed.z) }
        set { light1Direction_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, 0.0) }
    }

    var light1Color: SIMD3<Float> {
        get { SIMD3<Float>(light1Color_packed.x, light1Color_packed.y, light1Color_packed.z) }
        set { light1Color_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, simd_length(newValue)) }
    }

    var light2Direction: SIMD3<Float> {
        get { SIMD3<Float>(light2Direction_packed.x, light2Direction_packed.y, light2Direction_packed.z) }
        set { light2Direction_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, 0.0) }
    }

    var light2Color: SIMD3<Float> {
        get { SIMD3<Float>(light2Color_packed.x, light2Color_packed.y, light2Color_packed.z) }
        set { light2Color_packed = SIMD4<Float>(newValue.x, newValue.y, newValue.z, simd_length(newValue)) }
    }

    var viewportSize: SIMD2<Float> {
        get { SIMD2<Float>(viewportSize_packed.x, viewportSize_packed.y) }
        set {
            viewportSize_packed.x = newValue.x
            viewportSize_packed.y = newValue.y
        }
    }

    var cameraWorldPosition: SIMD3<Float> {
        get { SIMD3<Float>(viewportSize_packed.z, viewportSize_packed.w, nearPlane_packed.z) }
        set {
            viewportSize_packed.z = newValue.x
            viewportSize_packed.w = newValue.y
            nearPlane_packed.z = newValue.z
            nearPlane_packed.w = 1.0
        }
    }

    @inline(__always)
    static func extractCameraWorldPosition(from viewMatrix: matrix_float4x4) -> SIMD3<Float> {
        let c0 = SIMD3<Float>(viewMatrix.columns.0.x, viewMatrix.columns.0.y, viewMatrix.columns.0.z)
        let c1 = SIMD3<Float>(viewMatrix.columns.1.x, viewMatrix.columns.1.y, viewMatrix.columns.1.z)
        let c2 = SIMD3<Float>(viewMatrix.columns.2.x, viewMatrix.columns.2.y, viewMatrix.columns.2.z)
        let t  = SIMD3<Float>(viewMatrix.columns.3.x, viewMatrix.columns.3.y, viewMatrix.columns.3.z)
        if abs(simd_length_squared(c0) - 1.0) < 1e-3 &&
           abs(simd_length_squared(c1) - 1.0) < 1e-3 &&
           abs(simd_length_squared(c2) - 1.0) < 1e-3 {
            let rT = simd_transpose(simd_float3x3(c0, c1, c2))
            return -(rT * t)
        }
        let inv = viewMatrix.inverse
        return SIMD3<Float>(inv.columns.3.x, inv.columns.3.y, inv.columns.3.z)
    }

    var nearPlane: Float {
        get { nearPlane_packed.x }
        set { nearPlane_packed.x = newValue }
    }

    var farPlane: Float {
        get { nearPlane_packed.y }
        set { nearPlane_packed.y = newValue }
    }
}
