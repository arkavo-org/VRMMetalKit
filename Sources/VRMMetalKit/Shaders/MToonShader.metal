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


#include <metal_stdlib>
using namespace metal;

#include "MToonShared.h"

#ifndef MTOON_USE_HALF_PRECISION
#define MTOON_USE_HALF_PRECISION 0
#endif

#if MTOON_USE_HALF_PRECISION
typedef half mtoon_float;
typedef half2 mtoon_float2;
typedef half3 mtoon_float3;
typedef half4 mtoon_float4;
#else
typedef float mtoon_float;
typedef float2 mtoon_float2;
typedef float3 mtoon_float3;
typedef float4 mtoon_float4;
#endif

// BRDF Lambert normalization constant: a perfectly diffuse surface
// reflects `albedo/π` per steradian under unit irradiance. Applied to
// MToon direct lighting only — matches three-vrm's `BRDF_Lambert` and
// UniVRM Built-in RP's implicit `/π`. Indirect/rim/matcap/emissive are
// stylistic additive terms (not Lambert BRDFs) and intentionally skip it.
constant float BRDF_LAMBERT_NORM = 1.0 / M_PI_F;

struct VertexIn {
 float3 position [[attribute(0)]];
 float3 normal [[attribute(1)]];
 float2 texCoord [[attribute(2)]];
 float4 color [[attribute(3)]];
};

// MARK: - Function constants for per-material MToon specialization
//
// These specialization constants let the compiler dead-strip unused texture
// samples and alpha-mode branches for each material variant. The dynamic
// fallback path sets `fc_useMaterialFlags` to true so the shader reads feature
// flags from the uniform buffer exactly as before.

constant bool fc_useMaterialFlags [[function_constant(0)]];

// Texture presence flags (ids 1-9)
constant bool fc_hasBaseColorTexture [[function_constant(1)]];
constant bool fc_hasShadeMultiplyTexture [[function_constant(2)]];
constant bool fc_hasShadingShiftTexture [[function_constant(3)]];
constant bool fc_hasNormalTexture [[function_constant(4)]];
constant bool fc_hasMatcapTexture [[function_constant(5)]];
constant bool fc_hasRimMultiplyTexture [[function_constant(6)]];
constant bool fc_hasEmissiveTexture [[function_constant(7)]];
constant bool fc_hasOcclusionTexture [[function_constant(8)]];
constant bool fc_hasUvAnimationMaskTexture [[function_constant(9)]];

// Alpha mode (0=OPAQUE, 1=MASK, 2=BLEND, 3=MASK_A2C)
constant uint fc_alphaMode [[function_constant(10)]];

// Outline width multiplier texture presence
constant bool fc_hasOutlineWidthMultiplyTexture [[function_constant(11)]];

// Parametric rim color presence
constant bool fc_hasParametricRim [[function_constant(12)]];

// Active 3-point lights, 1...3. Unused fill/rim lights are compiled out
// of specialized pipelines (issue #361). The fallback path always uses 3.
constant uint fc_lightCount [[function_constant(13)]];

// Materialization spawn effect (VMK#materialize): when false, the whole
// mat_resolve block dead-strips from the specialized fragment. Defaults to
// true when the constant is not provided so externally-built pipelines keep
// the pre-specialization behavior.
constant bool fc_materializationEnabled [[function_constant(14)]];
constant bool fc_hasMaterialization = is_function_constant_defined(fc_materializationEnabled)
    ? fc_materializationEnabled : true;

// Opt-in surface extensions (stylized metallic/roughness finish, hair band,
// crease AO). When false the extension blocks dead-strip and the fragment is
// the plain MToon fragment. Defaults to true when the constant is not
// provided, like fc_materializationEnabled.
constant bool fc_surfaceExtensionsEnabled [[function_constant(15)]];
constant bool fc_hasSurfaceExtensions = is_function_constant_defined(fc_surfaceExtensionsEnabled)
    ? fc_surfaceExtensionsEnabled : true;

// Per-pixel metallic/roughness finish map at texture(9) (glTF G=roughness, B=metallic).
// Dead-stripped to zero cost when false.
constant bool fc_finishMapTexture [[function_constant(16)]];
constant bool fc_hasFinishMapTexture = is_function_constant_defined(fc_finishMapTexture)
    ? fc_finishMapTexture : false;

// Retains per-triangle 2x2 pixel-quad derivatives on single-sample opaque passes
// when running on virtualized/simulator GPUs where Apple TBDR cross-triangle HSR
// quad merging is non-deterministic across otherwise-identical passes.
// Dead-stripped to zero cost when false.
constant bool fc_preserveTriangleQuadDerivatives [[function_constant(17)]];
constant bool fc_hasPreserveTriangleQuadDerivatives = is_function_constant_defined(fc_preserveTriangleQuadDerivatives)
    ? fc_preserveTriangleQuadDerivatives : false;

// Opt-in dual-lobe Marschner/Kajiya-Kay hair shading + live root-mid-tip dye gradient.
// Dead-stripped to zero cost when false.
constant bool fc_advancedHairEnabled [[function_constant(18)]];
constant bool fc_hasAdvancedHair = is_function_constant_defined(fc_advancedHairEnabled)
    ? fc_advancedHairEnabled : false;

// Opt-in head-local soft PCF hair-on-face and hair self-shadowing (texture(10)).
// Dead-stripped to zero cost when false.
constant bool fc_hairShadowReceiveEnabled [[function_constant(19)]];
constant bool fc_hasHairShadowReceive = is_function_constant_defined(fc_hairShadowReceiveEnabled)
    ? fc_hairShadowReceiveEnabled : false;

static inline uint mtoonEffectiveLightCount() {
    return fc_useMaterialFlags ? 3u : max(1u, min(fc_lightCount, 3u));
}

// KHR_texture_transform: apply static scale, rotation and offset to UV
// Must be applied BEFORE animateUV (transform is static; UV animation is dynamic on top)
// Rotation is counter-clockwise in glTF's U-right / V-down UV space
// (KhronosGroup/glTF#1563; same matrix as VRMC_materials_mtoon and three.js
// Matrix3.setUvTransform): uv' = (c*u + s*v, -s*u + c*v).
static inline float2 applyTextureTransform(float2 uv, constant MToonMaterial& material) {
 float c = (material.baseColorTrigValid > 0.5f) ? material.baseColorCos : cos(material.textureTransformRotation);
 float s = (material.baseColorTrigValid > 0.5f) ? material.baseColorSin : sin(material.textureTransformRotation);
 float2 scaled = uv * float2(material.textureTransformScaleX, material.textureTransformScaleY);
 float2 rotated = float2(c * scaled.x + s * scaled.y, -s * scaled.x + c * scaled.y);
 return rotated + float2(material.textureTransformOffsetX, material.textureTransformOffsetY);
}

// MatCap coordinate calculation
float2 calculateMatCapUV(float3 viewNormal) {
 // Textures are uploaded with row 0 = image top (v = 0), so an upward view
 // normal must sample the top of the matcap: negate y (three-vrm mtoon.frag
 // `sphereUv = 0.5 + 0.5 * vec2(dot(x, n), -dot(y, n))`).
 return float2(viewNormal.x, -viewNormal.y) * 0.5 + 0.5;
}

// MARK: - Opt-in surface extensions
//
// Everything in this section runs only in pipelines compiled with
// fc_hasSurfaceExtensions (RendererConfig.enableMaterialFinish, hairHighlight
// or enableSSAO). Each term is additive light or an indirect-only occlusion
// factor, so a disabled term leaves the MToon result untouched.

// Stylized finish thresholds. MToonSpecularMode in MToonShader.swift mirrors
// these values; change both together.
static inline bool mtoonFinishActive(float metallic) {
    return metallic > 0.0001;
}

static inline float mtoonFinishMetalMask(float metallic) {
    return smoothstep(0.6, 0.8, metallic);
}

// Peak reflectance of the sheen lobe. Dielectrics reflect roughly 4-10% of the
// incident light at normal incidence; a brighter sheen reads as polished metal.
constant float kMToonSheenReflectance = 0.10;

// The base colour's hue at full value: each channel divided by the largest, so
// the sheen keeps the material's colour without inheriting its darkness.
// Neutral and black base colours give white.
static inline float3 mtoonSheenHue(float3 baseColor) {
    float3 c = max(baseColor, float3(0.0)) + 1e-3;
    return c / max(max(c.r, c.g), c.b);
}

// glTF metallic/roughness as two stylized lobes instead of a microfacet BRDF:
// a tight, base-colour-tinted band for metal and, for leather-like low
// metallic values, a broad dielectric-strength sheen in the base colour's hue.
// Lower roughness narrows both lobes over the whole [0, 1] range. Light
// scaling follows the rim convention (light colour times the normalization
// factor, no Lambert 1/pi), so the band is linear in light intensity like the
// diffuse term.
static inline float3 mtoonStylizedSpecular(
    float3 N,
    float3 V,
    constant Uniforms& uniforms,
    float metallic,
    float roughness,
    float3 baseColor,
    float intensity0,
    float intensity1,
    float intensity2,
    float totalIntensity,
    uint nLights
) {
    metallic = saturate(metallic);
    roughness = saturate(roughness);
    float metalMask = mtoonFinishMetalMask(metallic);
    float sheenMask = saturate(metallic * 3.0) * (1.0 - metalMask);
    float metalExponent = exp2(mix(8.0, 4.0, roughness));
    float sheenExponent = exp2(mix(4.0, 1.0, roughness));
    float3 metalTint = mix(float3(1.0), baseColor, metalMask);
    float3 sheenTint = mtoonSheenHue(baseColor) * kMToonSheenReflectance;

    // Fade near the silhouette so the band cannot sparkle at grazing angles
    // and does not read as a second parametric rim.
    float grazing = smoothstep(0.0, 0.20, saturate(dot(N, V)));

    float3 result = float3(0.0);
    for (uint lightIndex = 0u; lightIndex < 3u; ++lightIndex) {
        if (lightIndex >= nLights) { break; }
        float intensity = lightIndex == 0u ? intensity0 : (lightIndex == 1u ? intensity1 : intensity2);
        if (intensity <= 0.0) { continue; }
        float3 L;
        float3 lightColor;
        if (lightIndex == 0u) {
            L = normalize(-uniforms.lightDirection.xyz);
            lightColor = uniforms.lightColor.xyz;
        } else if (lightIndex == 1u) {
            L = normalize(-uniforms.light1Direction.xyz);
            lightColor = uniforms.light1Color.xyz;
        } else {
            L = normalize(-uniforms.light2Direction.xyz);
            lightColor = uniforms.light2Color.xyz;
        }
        float NdotL = saturate(dot(N, L));
        if (NdotL <= 0.0) { continue; }
        float3 halfSum = L + V;
        float halfLength = length(halfSum);
        if (halfLength < 1e-4) { continue; }
        float NdotH = saturate(dot(N, halfSum / halfLength));
        float3 lobes = float3(0.0);
        if (metalMask > 0.0) {
            lobes += smoothstep(0.30, 0.50, pow(NdotH, metalExponent)) * metalMask * metalTint;
        }
        if (sheenMask > 0.0) {
            lobes += pow(NdotH, sheenExponent) * sheenMask * sheenTint;
        }
        float weight = intensity / totalIntensity;
        result += lobes * NdotL * weight * clamp(lightColor, 0.0f, 65500.0f);
    }
    return result * grazing * uniforms.lightNormalizationFactor;
}

// Direction of increasing v across the surface, from screen-space derivatives
// (the bitangent of the cotangent frame). Hair strands are laid out along v on
// VRoid-style hair UVs. Returns zero where the UVs do not vary.
static inline float3 mtoonStrandDirection(float3 N, float3 worldPos, float2 uv) {
    float3 dp1 = dfdx(worldPos);
    float3 dp2 = dfdy(worldPos);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);
    float3 B = cross(dp2, N) * duv1.y + cross(N, dp1) * duv2.y;
    float3 projected = B - N * dot(N, B);
    float len = length(projected);
    return len > 1e-8 ? projected / len : float3(0.0);
}

// Kajiya-Kay style band around the strand direction. Falls back to the
// N x V tangent where the UVs give no strand direction. Scaled like the finish.
// The tint follows the base colour more closely as the hair darkens: light
// hair keeps a pale band, while dark hair is brightened in its own hue
// instead of getting a grey streak.
static inline float3 mtoonHairHighlight(
    float3 N,
    float3 V,
    float3 strand,
    constant Uniforms& uniforms,
    constant MToonMaterial& material,
    float3 baseColor,
    float weight0
) {
    float strength = clamp(material.hairHighlightStrength, 0.0, 2.0);
    float sharpness = clamp(material.hairHighlightSharpness, 1.0, 64.0);
    float NdotV = saturate(dot(N, V));
    if (NdotV <= 0.0 || weight0 <= 0.0) { return float3(0.0); }

    float3 T = strand;
    if (dot(T, T) < 0.5) {
        T = cross(N, V);
        float tangentLength = length(T);
        if (tangentLength < 1e-4) { return float3(0.0); }
        T /= tangentLength;
    }

    float3 L = normalize(-uniforms.lightDirection.xyz);
    float NdotL = saturate(dot(N, L));
    if (NdotL <= 0.0) { return float3(0.0); }
    float3 halfSum = L + V;
    float halfLength = length(halfSum);
    if (halfLength < 1e-4) { return float3(0.0); }
    float TdotH = dot(T, halfSum / halfLength);
    float sinTH = sqrt(saturate(1.0 - TdotH * TdotH));

    // The smoothstep lifts the low end into a broad painted sweep; pow alone
    // reads as a wet-plastic spot at the sharpness values hair usually wants.
    float band = smoothstep(0.15, 0.85, pow(sinTH, sharpness));
    float grazing = smoothstep(0.0, 0.25, NdotV);
    float luma = dot(max(baseColor, float3(0.0)), float3(0.2126, 0.7152, 0.0722));
    float follow = mix(1.0, 0.35, smoothstep(0.05, 0.5, luma));
    float3 tint = mix(float3(1.0), baseColor, follow);
    float3 lightColor = clamp(uniforms.lightColor.xyz, 0.0f, 65500.0f);
    return tint * (band * NdotL * grazing * strength * weight0)
        * lightColor * uniforms.lightNormalizationFactor;
}

// Applies a live 3-stop root -> mid -> tip hair gradient while preserving
// authored texture luminance variation (lock grooves and painted strands).
static inline float3 mtoonHairDyeColor(
    float3 authoredRGB,
    float2 uv,
    constant HairExtensionUniforms& hairExt
) {
    float strength = saturate(hairExt.midColorAndStrength.w);
    if (strength <= 0.0f) { return authoredRGB; }
    float v = saturate(uv.y);
    float rootExtent = clamp(hairExt.rootColorAndExtent.w, 0.05f, 0.60f);
    float tipStart = clamp(hairExt.tipColorAndStart.w, max(rootExtent + 0.05f, 0.40f), 0.95f);
    float rootMix = 1.0f - smoothstep(0.0f, rootExtent, v);
    float tipMix = smoothstep(tipStart, 1.0f, v);
    float3 grad = mix(hairExt.midColorAndStrength.xyz, hairExt.rootColorAndExtent.xyz, rootMix);
    grad = mix(grad, hairExt.tipColorAndStart.xyz, tipMix);
    float luma = dot(max(authoredRGB, float3(0.0f)), float3(0.2126f, 0.7152f, 0.0722f));
    float detail = clamp(luma / max(luma + 0.25f, 0.25f) * 1.45f, 0.45f, 1.40f);
    return mix(authoredRGB, grad * detail, strength);
}

// Evaluates dual-lobe Kajiya-Kay / stylized Marschner specular (primary R silk band +
// shifted colored TRT internal scatter + TT backlit rim translucency) with procedural
// multi-frequency strand shift jitter across all active scene lights.
static inline float3 mtoonAdvancedHairLighting(
    float3 N,
    float3 V,
    float3 strand,
    float2 uv,
    constant Uniforms& uniforms,
    constant HairExtensionUniforms& hairExt,
    float3 baseColor,
    float i0,
    float i1,
    float i2,
    float totalIntensity,
    uint nLights
) {
    float tier = hairExt.primaryParams.w;
    if (tier < 0.5f) { return float3(0.0f); }

    float3 T = strand;
    if (dot(T, T) < 0.5f) {
        T = cross(N, V);
        float lenT = length(T);
        if (lenT < 1e-4f) { return float3(0.0f); }
        T /= lenT;
    }

    float jitterAmt = clamp(hairExt.secondaryParams.w, 0.0f, 1.0f);
    float jitter = (sin(uv.x * 113.0f + uv.y * 5.0f) * 0.55f
                  + sin(uv.x * 271.0f - uv.y * 9.0f) * 0.30f
                  + sin(uv.x * 521.0f + uv.y * 13.0f) * 0.15f) * (0.14f * jitterAmt);

    float3 T1 = normalize(T + N * (clamp(hairExt.primaryParams.z, -0.5f, 0.5f) + jitter));
    float3 T2 = normalize(T + N * (clamp(hairExt.secondaryParams.z, -0.5f, 0.5f) + jitter * 1.35f));

    float pStrength = clamp(hairExt.primaryParams.x, 0.0f, 2.0f);
    float pSharpness = clamp(hairExt.primaryParams.y, 1.0f, 128.0f);
    float sStrength = (tier >= 1.5f) ? clamp(hairExt.secondaryParams.x, 0.0f, 2.0f) : 0.0f;
    float sSharpness = clamp(hairExt.secondaryParams.y, 1.0f, 128.0f);
    float backlitStrength = clamp(hairExt.lightingParams.x, 0.0f, 2.0f);

    float NdotV = saturate(dot(N, V));
    float grazing = smoothstep(0.0f, 0.25f, NdotV);
    float luma = dot(max(baseColor, float3(0.0f)), float3(0.2126f, 0.7152f, 0.0722f));
    float follow = mix(0.82f, 0.24f, smoothstep(0.04f, 0.50f, luma));
    float3 primaryTint = mix(float3(1.0f), baseColor, follow) * hairExt.highlightTintAndTexel.xyz;
    float3 pigmentWarm = saturate(pow(max(baseColor, float3(0.002f)), float3(0.82f)) * float3(1.18f, 0.97f, 0.86f));
    float3 secondaryTint = pigmentWarm;
    float3 backlitTint = saturate(pow(max(baseColor, float3(0.002f)), float3(0.76f)) * float3(1.26f, 1.02f, 0.84f));
    float tipTrans = mix(0.25f, 1.0f, smoothstep(0.25f, 0.92f, saturate(uv.y)));

    float3 dirs[3] = { uniforms.lightDirection.xyz, uniforms.light1Direction.xyz, uniforms.light2Direction.xyz };
    float3 cols[3] = { uniforms.lightColor.xyz, uniforms.light1Color.xyz, uniforms.light2Color.xyz };
    float ints[3] = { i0, i1, i2 };

    float3 result = float3(0.0f);
    for (uint k = 0; k < nLights; ++k) {
        if (ints[k] <= 0.0f) { continue; }
        float3 L = normalize(-dirs[k]);
        float3 lightCol = clamp(cols[k], 0.0f, 65500.0f);
        float weight = ints[k] / max(totalIntensity, 0.001f);

        float NdotL = saturate(dot(N, L));
        if (NdotL > 0.0f) {
            float3 halfSum = L + V;
            float halfLen = length(halfSum);
            if (halfLen > 1e-4f) {
                float3 H = halfSum / halfLen;
                float T1dotH = dot(T1, H);
                float sinTH1 = sqrt(saturate(1.0f - T1dotH * T1dotH));
                float lobeR = smoothstep(0.16f, 0.96f, pow(sinTH1, pSharpness)) * pStrength;

                float3 spec = primaryTint * lobeR;
                if (sStrength > 0.0f) {
                    float T2dotH = dot(T2, H);
                    float sinTH2 = sqrt(saturate(1.0f - T2dotH * T2dotH));
                    float lobeTRT = pow(sinTH2, sSharpness) * sStrength;
                    spec += secondaryTint * lobeTRT;
                }
                result += spec * (NdotL * grazing * weight) * lightCol;
            }
        }

        if (backlitStrength > 0.0f) {
            float rimFresnel = pow(saturate(1.0f - NdotV), 2.8f);
            float forwardScatter = pow(saturate(dot(V, -L)), 3.2f);
            float wrapBack = saturate(dot(-N, L) * 0.5f + 0.5f);
            float tt = rimFresnel * (0.20f * wrapBack + 0.85f * forwardScatter) * tipTrans * backlitStrength;
            result += backlitTint * (tt * weight) * lightCol;
        }
    }

    return result * (uniforms.lightNormalizationFactor * BRDF_LAMBERT_NORM);
}

// 9-tap rotated Vogel-disk hardware PCF against the head-local orthographic hair shadow map.
// Returns shadow occlusion in [0, 1] (0 = lit, 1 = fully shadowed by hair).
static inline float mtoonSampleHairShadow(
    float3 worldPos,
    float3 worldNormal,
    constant HairExtensionUniforms& hairExt,
    depth2d<float> shadowMap
) {
    float texel = hairExt.highlightTintAndTexel.w;
    if (texel <= 0.0f) { return 0.0f; }

    float3 biasedPos = worldPos + worldNormal * 0.0035f;
    float4 clip = hairExt.shadowViewProjection * float4(biasedPos, 1.0f);
    if (clip.w <= 1e-5f) { return 0.0f; }
    float3 ndc = clip.xyz / clip.w;
    float2 uv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
    if (uv.x <= 0.0f || uv.x >= 1.0f || uv.y <= 0.0f || uv.y >= 1.0f || ndc.z <= 0.0f || ndc.z >= 1.0f) {
        return 0.0f;
    }

    // Smoothly fade near shadow-frustum borders so no hard rectangle ever appears on shoulders.
    float2 edgeDist = min(uv, float2(1.0f) - uv);
    float borderFade = smoothstep(0.0f, 0.08f, min(edgeDist.x, edgeDist.y));

    constexpr sampler shadowSampler(
        coord::normalized,
        address::clamp_to_edge,
        filter::linear,
        compare_func::less_equal
    );

    float refDepth = ndc.z - 0.0025f;
    float radius = texel * 2.2f;
    float angle = fract(sin(dot(worldPos.xy, float2(12.9898f, 78.233f))) * 43758.5453f) * 6.2831853f;
    float ca = cos(angle);
    float sa = sin(angle);
    float2x2 rot = float2x2(float2(ca, -sa), float2(sa, ca));

    const float2 disk[9] = {
        float2( 0.000f,  0.000f),
        float2( 0.354f,  0.000f),
        float2(-0.265f,  0.459f),
        float2(-0.112f, -0.640f),
        float2( 0.654f, -0.378f),
        float2(-0.775f, -0.208f),
        float2( 0.258f,  0.830f),
        float2( 0.720f,  0.580f),
        float2(-0.620f,  0.710f)
    };

    float litSum = 0.0f;
    for (int i = 0; i < 9; ++i) {
        float2 offset = (rot * disk[i]) * radius;
        litSum += shadowMap.sample_compare(shadowSampler, uv + offset, refDepth);
    }
    float shadow = 1.0f - (litSum / 9.0f);
    return saturate(smoothstep(0.10f, 0.95f, shadow) * borderFade);
}

// Depth-free crease occlusion: clothing and hair creases change the geometric
// normal quickly between neighbouring fragments, so the screen-space normal
// gradient is a cheap occlusion proxy. Applied to the indirect term only, like
// a glTF occlusion map.
static inline float mtoonCreaseAO(float3 geometricNormal, float strength) {
    float curvature = length(dfdx(geometricNormal)) + length(dfdy(geometricNormal));
    curvature = min(curvature, 1.5);
    return saturate(1.0 - curvature * clamp(strength, 0.0, 2.0) * 0.5);
}

// Tangent-space normal map with Christian Schüler's screen-space-derivative
// TBN (2010), which needs no TANGENT vertex attribute.
//
// The frame is unnormalised by the UV Jacobian's determinant, so its sign
// follows the screen's y direction. Metal's dfdy points down the screen, which
// makes T and B come out as -dP/du and -dP/dv. glTF maps +X to dP/du and +Y to
// -dP/dv (UVs start at the top left and green points up), so T is negated and
// B is used as is.
static inline float3 mtoonApplyNormalMap(float3 N, float3 nMap, float3 worldPos, float2 uv) {
    float3 dp1 = dfdx(worldPos);
    float3 dp2 = dfdy(worldPos);
    float2 duv1 = dfdx(uv);
    float2 duv2 = dfdy(uv);

    float3 dp2perp = cross(dp2, N);
    float3 dp1perp = cross(N, dp1);
    float3 T = -(dp2perp * duv1.x + dp1perp * duv2.x);
    float3 B = dp2perp * duv1.y + dp1perp * duv2.y;

    float invmax = rsqrt(max(dot(T, T), dot(B, B)));
    float3x3 TBN = float3x3(T * invmax, B * invmax, N);
    return normalize(TBN * nMap);
}

// VRM 1.0 MToon spec uses linearstep for toon shading
// Creates sharp anime-style shadow boundaries (not smooth gradients)
static inline float linearstep(float a, float b, float t) {
 float range = b - a;
 // Guard against division by zero when toony=1.0 (range becomes 0)
 if (range <= 0.0001) {
     return t >= b ? 1.0 : 0.0;
 }
 return saturate((t - a) / range);
}

#if MTOON_USE_HALF_PRECISION
static inline half linearstep(half a, half b, half t) {
 half range = b - a;
 if (range <= 0.0001h) {
     return t >= b ? 1.0h : 0.0h;
 }
 return saturate((t - a) / range);
}
#endif

// Vertex shader with optional morphed positions buffer
// When morphs are active: morphed positions at buffer(20), original vertex at stage_in
// When no morphs: only original vertex at stage_in
// Position-only stage_in for the non-skinned depth prepass.
struct DepthVertexIn {
    float3 position [[attribute(0)]];
};

// Non-skinned depth-prepass vertex shader: emits clip position only, matching
// mtoon_vertex's position transform exactly so the prepass writes the same Z the
// main pass tests against.
vertex float4 mtoon_depth_vertex(DepthVertexIn in [[stage_in]],
                       constant Uniforms& uniforms [[buffer(1)]],
                       device const float3* morphedPositions [[buffer(20)]],
                       constant uint& hasMorphed [[buffer(22)]],
                       uint vertexID [[vertex_id]]) {
 float3 morphedPosition = (hasMorphed > 0) ? float3(morphedPositions[vertexID]) : in.position;
 float4 worldPosition = uniforms.modelMatrix * float4(morphedPosition, 1.0);
 return uniforms.projectionMatrix * uniforms.viewMatrix * worldPosition;
}

vertex HairShadowVertexOut hair_shadow_vertex(VertexIn in [[stage_in]],
                       constant HairShadowPassUniforms& shadowUniforms [[buffer(1)]],
                       device const float3* morphedPositions [[buffer(20)]],
                       constant uint& hasMorphed [[buffer(22)]],
                       uint vertexID [[vertex_id]]) {
 HairShadowVertexOut out;
 float3 morphedPosition = (hasMorphed > 0) ? float3(morphedPositions[vertexID]) : in.position;
 float4 worldPosition = shadowUniforms.modelMatrix * float4(morphedPosition, 1.0);
 out.position = shadowUniforms.shadowViewProjection * worldPosition;
 out.texCoord = in.texCoord;
 return out;
}

fragment void hair_shadow_alpha_fragment(HairShadowVertexOut in [[stage_in]],
                       constant HairShadowPassUniforms& shadowUniforms [[buffer(1)]],
                       texture2d<half> baseColorTexture [[texture(0)]],
                       sampler textureSampler [[sampler(0)]]) {
 if (shadowUniforms.hasBaseColorTexture != 0u) {
     float alpha = float(baseColorTexture.sample(textureSampler, in.texCoord).a);
     if (alpha < shadowUniforms.alphaCutoff) {
         discard_fragment();
     }
 }
}

vertex VertexOut mtoon_vertex(VertexIn in [[stage_in]],
                       constant Uniforms& uniforms [[buffer(1)]],
                       constant MToonMaterial& material [[buffer(8)]],
                       device const float3* morphedPositions [[buffer(20)]],
                       constant uint& hasMorphed [[buffer(22)]],
                       texture2d<float> outlineWidthMultiplyTexture [[texture(0)]],
                       texture2d<float> uvAnimationMaskTexture [[texture(1)]],
                       sampler outlineWidthSampler [[sampler(0)]],
                       uint vertexID [[vertex_id]],
                       uint instanceId [[instance_id]]) {
 VertexOut out;
 out.instanceId = instanceId;

 // Use morphed positions if available, otherwise use original
 float3 morphedPosition;
 // Use explicit flag to avoid relying on nullptr checks (Metal debug requires bound buffers)
 if (hasMorphed > 0) {
 // Positions from compute shader output
 morphedPosition = float3(morphedPositions[vertexID]);
 } else {
 // No morphs - use original position
 morphedPosition = in.position;
 }

 // Normals always from original (will add morphed normals in Phase B)
 float3 morphedNormal = normalize(in.normal);

 float4 worldPosition = uniforms.modelMatrix * float4(morphedPosition, 1.0);
 out.worldPosition = worldPosition.xyz;

 // Transform to clip space
 out.position = uniforms.projectionMatrix * uniforms.viewMatrix * worldPosition;

 // Transform normal to world space
 out.worldNormal = normalize((uniforms.normalMatrix * float4(morphedNormal, 0.0)).xyz);

 // `texCoord` carries the mesh UV. Each texture applies its own
 // KHR_texture_transform when it is sampled (glTF 2.0, three-vrm), after UV
 // animation.
 out.texCoord = in.texCoord;
 out.color = in.color;

 if (needsViewNormal(material, uniforms)) {
 out.viewNormal = float3(normalize((uniforms.viewMatrix * float4(out.worldNormal, 0.0)).xyz));
 } else {
 out.viewNormal = float3(0.0, 0.0, 1.0);
 }

 if (needsViewDirection(material, uniforms)) {
 float3 cameraPos = resolveCameraWorldPosition(uniforms);
 out.viewDirection = float3(normalize(cameraPos - out.worldPosition));
 } else {
 out.viewDirection = float3(0.0, 0.0, 1.0);
 }

 if (instanceId == 1u) {
 applyMToonOutlineExtrusion(out.worldPosition, out.position, out.worldNormal,
                            out.texCoord, uniforms, material,
                            outlineWidthMultiplyTexture, uvAnimationMaskTexture, outlineWidthSampler,
                            material.hasOutlineWidthMultiplyTexture > 0);
 }

 return out;
}

// Debug visualization helper — isolated in its own function so the main
// fragment shader's register count and instruction footprint stay lean
// in production (debugUVs == 0 means this is never called).
//
// Modes 11 and 35 are deliberately absent: they visualize state that only
// exists part way through production shading, so `mtoon_fragment_v2` answers
// them and `MToonDebugMode` keeps their draws off this fragment.
static float4 mtoon_debug_visualize(
    VertexOut in,
    bool isFrontFace,
    constant MToonMaterial& material,
    constant Uniforms& uniforms,
    texture2d<half> baseColorTexture,
    texture2d<half> shadeMultiplyTexture,
    texture2d<half> matcapTexture,
    sampler textureSampler) {
    if (uniforms.debugUVs == 1) {
        return float4(in.texCoord.x, in.texCoord.y, 0.0, 1.0);
    } else if (uniforms.debugUVs == 2) {
        return float4(material.hasBaseColorTexture > 0 ? 0.0 : 1.0,
                      material.hasBaseColorTexture > 0 ? 1.0 : 0.0, 0.0, 1.0);
    } else if (uniforms.debugUVs == 3) {
        return material.baseColorFactor;
    } else if (uniforms.debugUVs == 4) {
        float4 texColor = float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        return float4(texColor.rgb, 1.0);
    } else if (uniforms.debugUVs == 5) {
        return float4(normalize(in.worldNormal) * 0.5 + 0.5, 1.0);
    } else if (uniforms.debugUVs == 6) {
        return float4(uniforms.lightColor.xyz, 1.0);
    } else if (uniforms.debugUVs == 7) {
        float3 normal = normalize(in.worldNormal);
        float NdotL = dot(normal, -uniforms.lightDirection.xyz);
        float mapped = NdotL * 0.5 + 0.5;
        return float4(mapped, mapped, mapped, 1.0);
    } else if (uniforms.debugUVs == 8) {
        return float4(uniforms.lightDirection.xyz * 0.5 + 0.5, 1.0);
    } else if (uniforms.debugUVs == 9) {
        return float4(isFrontFace ? 0.0 : 1.0, isFrontFace ? 1.0 : 0.0, 0.0, 1.0);
    } else if (uniforms.debugUVs == 10) {
        return float4(normalize(float3(in.viewDirection)) * 0.5 + 0.5, 1.0);
    } else if (uniforms.debugUVs == 12) {
        float4 debugBaseColor = material.baseColorFactor;
        if (material.hasBaseColorTexture > 0) {
            debugBaseColor *= float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        return float4(debugBaseColor.rgb, 1.0);
    } else if (uniforms.debugUVs == 13) {
        return float4(float3(in.color.rgb), 1.0);
    } else if (uniforms.debugUVs == 14 || uniforms.debugUVs == 15) {
        float3 normal = normalize(in.worldNormal);
        float rawNdotL = dot(normal, -uniforms.lightDirection.xyz);
        float NdotL = (uniforms.vrmVersion == 1) ? rawNdotL : rawNdotL * 0.5 + 0.5;
        float shadingShift = material.shadingShiftFactor;
        float toony = material.shadingToonyFactor;
        float shading = NdotL + shadingShift;
        float lightingFactor = linearstep(-1.0 + toony, 1.0 - toony, shading);
        return float4(lightingFactor, lightingFactor, lightingFactor, 1.0);
    } else if (uniforms.debugUVs == 16) {
        float3 normal = normalize(in.worldNormal);
        float NdotL = dot(normal, -uniforms.lightDirection.xyz);
        if (NdotL >= 0.0) {
            return float4(0.0, NdotL, 0.0, 1.0);
        } else {
            return float4(-NdotL, 0.0, 0.0, 1.0);
        }
    } else if (uniforms.debugUVs == 24) {
        if (material.alphaMode == 0) return float4(1.0, 0.0, 0.0, 1.0);
        if (material.alphaMode == 1) return float4(0.0, 1.0, 0.0, 1.0);
        return float4(0.0, 0.0, 1.0, 1.0);
    } else if (uniforms.debugUVs == 25) {
        float4 texSample(1.0);
        if (material.hasBaseColorTexture > 0) {
            texSample = float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        float4 dbgBase25 = material.baseColorFactor * texSample;
        if (material.alphaMode == 1 && dbgBase25.a < material.alphaCutoff) {
            discard_fragment();
        }
        return float4(texSample.r, texSample.g, texSample.a, 1.0);
    } else if (uniforms.debugUVs == 26) {
        float4 dbgBase26 = material.baseColorFactor;
        if (material.hasBaseColorTexture > 0) {
            dbgBase26 *= float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        if (material.alphaMode == 1 && dbgBase26.a < material.alphaCutoff) {
            discard_fragment();
        }
        return float4(dbgBase26.a, dbgBase26.a, dbgBase26.a, 1.0);
    } else if (uniforms.debugUVs == 27) {
        float4 dbgBase27 = material.baseColorFactor;
        if (material.hasBaseColorTexture > 0) {
            dbgBase27 *= float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        if (material.alphaMode == 1 && dbgBase27.a < material.alphaCutoff) {
            discard_fragment();
        }
        return float4(material.shadeColorR, material.shadeColorG, material.shadeColorB, 1.0);
    } else if (uniforms.debugUVs == 28) {
        float4 dbgBase28 = material.baseColorFactor;
        if (material.hasBaseColorTexture > 0) {
            dbgBase28 *= float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        if (material.alphaMode == 1 && dbgBase28.a < material.alphaCutoff) {
            discard_fragment();
        }
        if (material.alphaMode == 0) return float4(1.0, 0.0, 0.0, 1.0);
        if (material.alphaMode == 1) return float4(0.0, 1.0, 0.0, 1.0);
        return float4(0.0, 0.0, 1.0, 1.0);
    } else if (uniforms.debugUVs == 30) {
        float4 dbgBase30 = material.baseColorFactor;
        if (material.hasBaseColorTexture > 0) {
            dbgBase30 *= float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        if (material.alphaMode == 1 && dbgBase30.a < material.alphaCutoff) {
            discard_fragment();
        }
        return float4(dbgBase30.rgb, 1.0);
    } else if (uniforms.debugUVs == 31) {
        float4 dbgBase31 = material.baseColorFactor;
        if (material.hasBaseColorTexture > 0) {
            dbgBase31 *= float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        if (material.alphaMode == 1 && dbgBase31.a < material.alphaCutoff) {
            discard_fragment();
        }
        if (material.hasShadeMultiplyTexture > 0) {
            return float4(float3(shadeMultiplyTexture.sample(textureSampler, applyUvRows(in.texCoord, material.shadeMultiplyUvRow0, material.shadeMultiplyUvRow1)).rgb), 1.0);
        }
        return float4(0.5, 0.5, 0.5, 1.0);
    } else if (uniforms.debugUVs == 32) {
        float4 dbgBase32 = material.baseColorFactor;
        if (material.hasBaseColorTexture > 0) {
            dbgBase32 *= float4(baseColorTexture.sample(textureSampler, applyTextureTransform(in.texCoord, material)));
        }
        if (material.alphaMode == 1 && dbgBase32.a < material.alphaCutoff) {
            discard_fragment();
        }
        if (material.hasMatcapTexture > 0) {
            float3 vn = normalize(float3(in.viewNormal));
            float2 mcUV = vn.xy * 0.5 + 0.5;
            return float4(float3(matcapTexture.sample(textureSampler, mcUV).rgb), 1.0);
        }
        return float4(0.0, 0.0, 0.0, 1.0);
    } else if (uniforms.debugUVs == 33) {
        float3 sc(material.shadeColorR, material.shadeColorG, material.shadeColorB);
        return float4(sc, 1.0);
    } else if (uniforms.debugUVs == 34) {
        if (material.hasShadeMultiplyTexture > 0) {
            return float4(1.0, 0.0, 0.0, 1.0);
        } else {
            return float4(0.0, 0.0, 0.0, 1.0);
        }
    }
    return float4(1.0, 0.0, 1.0, 1.0); // magenta = unknown debug mode
}

// Isolated debug fragment so production `mtoon_fragment_v2` does not keep
// the ~180-line visualize cascade in its instruction stream (#361).
fragment float4 mtoon_fragment_debug(VertexOut in [[stage_in]],
                        bool isFrontFace [[front_facing]],
                        constant MToonMaterial& material [[buffer(8)]],
                        constant Uniforms& uniforms [[buffer(1)]],
                        texture2d<half> baseColorTexture [[texture(0)]],
                        texture2d<half> shadeMultiplyTexture [[texture(1)]],
                        texture2d<half> matcapTexture [[texture(5)]],
                        sampler textureSampler [[sampler(0)]]) {
    return mtoon_debug_visualize(in, isFrontFace, material, uniforms,
                                 baseColorTexture, shadeMultiplyTexture,
                                 matcapTexture, textureSampler);
}

static inline void accumulateMToonDirectLight(
    thread mtoon_float3& litAcc,
    thread mtoon_float3& lightingAcc,
    mtoon_float3 normal,
    mtoon_float3 shadeColor,
    mtoon_float3 litAlbedo,
    mtoon_float shadingShift,
    mtoon_float toony,
    mtoon_float intensity,
    mtoon_float totalIntensity,
    float3 lightDirectionFrom,
    float3 lightColor,
    int vrmVersion
) {
    if (intensity <= 0.0) return;
    mtoon_float rawNdotL = dot(normal, mtoon_float3(-lightDirectionFrom));
    mtoon_float NdotL = (vrmVersion == 1) ? rawNdotL : rawNdotL * 0.5 + 0.5;
    mtoon_float shading = NdotL + shadingShift;
    mtoon_float shadowStep = linearstep(mtoon_float(-1.0) + toony, mtoon_float(1.0) - toony, shading);
    mtoon_float weight = intensity / totalIntensity;
    float3 safeLightColor = clamp(lightColor, 0.0f, 65500.0f);
    litAcc += mix(shadeColor, litAlbedo, shadowStep) * mtoon_float3(safeLightColor) * weight;
    lightingAcc += shadowStep * weight * mtoon_float3(safeLightColor);
}

// MARK: - Materialization spawn effect (VMK#materialize)
//
// Field m vs progress t. `killed` (not discard_fragment here) so the
// fragment can return before shading. Emissive band where t − m < ε;
// ghost shell where m − t < δ.

// Cheap hashes for materialization noise. Deterministic per (position, seed)
// so patterns are stable across the frames of one spawn.
static inline float mat_hash21(float2 p) {
    p = fract(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

static inline float mat_hash31(float3 p) {
    // Hoskins hash13: intermediates stay small enough that fract() keeps
    // fractional bits (a large-product hash degenerates to 0 in float).
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

// 2D Worley/Voronoi: F1 (distance to nearest feature), F2 (second nearest),
// and the winning cell id. Distances are in cell units (cell size 1).
static void mat_worley(float2 p, float seed,
                       thread float& F1, thread float& F2, thread float2& cellId) {
    float2 ip = floor(p);
    F1 = 1e9; F2 = 1e9; cellId = ip;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            float2 c = ip + float2(dx, dy);
            float2 fp = c + float2(mat_hash21(c + seed), mat_hash21(c + seed + 17.0));
            float d = distance(p, fp);
            if (d < F1) { F2 = F1; F1 = d; cellId = c; }
            else        { F2 = min(F2, d); }
        }
    }
}

// Pointy-top hex tiling (iq). Returns the cell id; borderDist is positive
// inside the hex, 0 at the border, in the same units as p.
static float2 mat_hexCell(float2 p, thread float& borderDist) {
    const float2 s = float2(1.0, 1.7320508);
    float4 hC = floor(float4(p, p - float2(0.5, 1.0)) / s.xyxy) + 0.5;
    float4 h = float4(p - hC.xy * s, p - (hC.zw + 0.5) * s);
    bool a = dot(h.xy, h.xy) < dot(h.zw, h.zw);
    float2 off = a ? h.xy : h.zw;
    float2 id  = a ? hC.xy : hC.zw + 0.5;
    float2 q = abs(off);
    borderDist = 0.5 - max(dot(q, normalize(s)), q.x);
    return id;
}

// Dominant-axis planar projection of a world position — a one-sample stand-in
// for triplanar mapping, good enough for effect fields (hex/worley cells).
static float2 mat_dominantPlane(float3 wp, float3 wn) {
    float3 an = abs(wn);
    if (an.y >= an.x && an.y >= an.z) { return wp.xz; }
    if (an.x >= an.z)                 { return wp.zy; }
    return wp.xy;
}

// Per-fragment materialization state, resolved before shading so discard
// styles skip the whole lighting path for not-yet-materialized pixels.
struct MatState {
    bool active;         // effect running this frame
    bool killed;         // caller must discard_fragment and return
    bool shell;          // render as unlit accent shell (ghost preview)
    float3 shellColor;   // color for the shell early-out
    float edge;          // 0..1 additive mask near the materialization front
    float3 edgeColor;    // band tint (accent by default; white-hot for flashes)
    float2 uvShift;      // horizontal slice tearing / signal jitter
    float brightness;    // scanline/flicker multiplier
    float overlayMix;    // 0..1 blend of overlayColor over the lit result
    float3 overlayColor; // chrome mirror / frost ice replacement surface
    float sketch;        // 1 when the charcoal style owns the composite
    float sketchS;       // charcoal drawing progress, 0..0.6
    float sketchReveal;      // charcoal colour arrival across the ember band (0..1)
    float sketchRevealSlow;  // slower settle of the colour arrival (0..1)
    float sketchFront;       // local progress of the colour front (0..1)
    float sketchEmberOn;     // 1 when the accent colour is non-zero
    float sketchHullDrawn;   // hull contour: 0 ahead of the drawing front, 1 once drawn
};

// MARK: Charcoal sketch (style 13)

constant float3 kSketchPaper = float3(0.86, 0.83, 0.77);
constant float3 kSketchInk = float3(0.030, 0.028, 0.026);
constant float kSketchDrawBand = 0.35;
constant float kSketchColourBand = 0.25;
constant float kSketchFieldNoise = 0.06;

// Bilinear value noise in 0..1.
static inline float mat_vnoise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = mat_hash21(i);
    float b = mat_hash21(i + float2(1.0, 0.0));
    float c = mat_hash21(i + float2(0.0, 1.0));
    float d = mat_hash21(i + float2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Coarse rubbed-in blotch, 0..1: the low-frequency half of the tooth.
static inline float mat_sketchBlotch(float2 px) {
    return 0.6 * mat_vnoise(px / 11.0) + 0.4 * mat_vnoise(px / 30.0);
}

// Paper tooth: 0 = valley (catches no charcoal), 1 = peak.
static inline float mat_sketchTooth(float2 px) {
    return 0.32 * mat_hash21(floor(px * 0.42))
         + 0.23 * mat_vnoise(px * 0.13)
         + 0.45 * mat_sketchBlotch(px);
}

// Charcoal deposits where stroke pressure exceeds the depth of the paper
// valley: light pressure only catches the peaks, heavy pressure fills the
// tooth to a solid black.
static inline float mat_sketchDeposit(float pressure, float tooth) {
    float grain = smoothstep(0.0, 0.42, pressure - (1.0 - tooth));
    return mix(grain, 1.0, smoothstep(0.78, 1.05, pressure));
}

// One hatch layer: loose, soft-edged strokes that wobble, wander and vary in
// length and weight, whose width follows `weight` (0..1). Returns the stroke
// pressure in x and the rubbed-in haze around the stroke in y, not coverage.
static inline float2 mat_sketchHatch(float2 px, float angleDeg, float spacing, float weight, float seed) {
    float a = (angleDeg + (mat_hash21(float2(seed, 2.7)) - 0.5) * 6.0) * 0.017453292;
    px += spacing * (float2(mat_hash21(float2(seed, 4.1)), mat_hash21(float2(seed, 9.3))) - 0.5);
    float2 dir = float2(cos(a), sin(a));
    float wobble = (mat_vnoise(px / (spacing * 6.0) + seed) - 0.5) * 2.0
                 + (mat_vnoise(px / (spacing * 19.0) + seed + 4.0) - 0.5) * 1.6;
    float u = dot(px, float2(-dir.y, dir.x)) / spacing + wobble;
    float id = floor(u);
    float v = dot(px, dir) / (spacing * mix(4.0, 11.0, mat_hash21(float2(id, seed + 5.0))));
    float stroke = mat_vnoise(float2(v + mat_hash21(float2(id, seed)) * 37.0, id * 0.37 + seed));
    float wander = (mat_vnoise(float2(v * 0.6 + id * 1.7, seed + 2.0)) - 0.5) * 0.2;
    float d = abs(fract(u) - 0.5 - wander);
    float halfWidth = mix(0.18, 0.45, saturate(weight)) * smoothstep(0.18, 0.42, stroke);
    float strength = 0.45 + 0.55 * mat_hash21(float2(id, seed + 3.0));
    float pressure = (1.0 - smoothstep(halfWidth * 0.20, halfWidth * 1.30 + 1e-3, d)) * strength;
    float haze = (1.0 - smoothstep(halfWidth * 0.5, halfWidth * 0.5 + 0.45, d))
        * smoothstep(0.10, 0.35, stroke) * strength;
    return float2(pressure, haze);
}

static inline float mat_sketchLuma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// Seed for the marks (contours, construction dashes, hatch strokes, dropout),
// which re-seed on every boil step. Rubbed-in tone takes the materialization
// seed alone and holds still; the paper tooth, the blotch and the field noise
// take none. The boil phase wraps to 64 steps so the value fed to mat_hash21
// keeps its fractional bits.
static inline float mat_sketchStrokeSeed(constant Uniforms& uniforms) {
    return uniforms.materializeColor.w + float(uint(max(uniforms.materializeOrigin.w, 0.0) + 0.5) & 63u) * 1.37;
}

// Stroke-order noise: contours land in patches as s crosses 0..0.3.
static inline float mat_sketchContourGate(float2 px, float s, float seed) {
    float n = mat_vnoise(px / 46.0 + seed * 1.7);
    return smoothstep(n * 0.24, n * 0.24 + 0.05, s);
}

// World-space V from the view matrix — independent of the vertex interpolator,
// which is dummy (0,0,1) unless needsViewDirection is true.
static inline float3 mat_viewDir(constant Uniforms& uniforms, float3 worldPos) {
    return normalize(resolveCameraWorldPosition(uniforms) - worldPos);
}

// View direction for the charcoal contour terms: per-fragment under a
// perspective projection, the camera's forward axis under an orthographic one.
static inline float3 mat_sketchViewDir(constant Uniforms& uniforms, float3 worldPos) {
    if (uniforms.projectionMatrix[3][3] == 1.0) {
        return normalize(float3(uniforms.viewMatrix[0].z, uniforms.viewMatrix[1].z, uniforms.viewMatrix[2].z));
    }
    return mat_viewDir(uniforms, worldPos);
}

// Hull colour under the charcoal style: faint grey construction ahead of the
// drawing front, ink once the contour is drawn, the authored outline colour
// once the colour settles.
static inline float3 mat_sketchOutlineColor(MatState mat, float3 outlineColor) {
    if (mat.sketch < 0.5) { return outlineColor; }
    float3 drawn = mix(mix(kSketchPaper, kSketchInk, 0.20), kSketchInk, mat.sketchHullDrawn);
    return mix(drawn, outlineColor, mat.sketchRevealSlow);
}

// Computes discard + state for all styles. `progress` doubles as the time
// base: it advances linearly over the spawn (the renderer does not tick
// `material.time`), so pulses are expressed in progress-space.
static MatState mat_resolve(constant Uniforms& uniforms, VertexOut in, bool isOutlineInstance) {
    MatState st;
    st.active = false;
    st.killed = false;
    st.shell = false;
    st.shellColor = float3(0.0);
    st.edge = 0.0;
    st.edgeColor = float3(0.0);
    st.uvShift = float2(0.0);
    st.brightness = 1.0;
    st.overlayMix = 0.0;
    st.overlayColor = float3(0.0);
    st.sketch = 0.0;
    st.sketchS = 0.6;
    st.sketchReveal = 1.0;
    st.sketchRevealSlow = 1.0;
    st.sketchFront = 1.0;
    st.sketchEmberOn = 0.0;
    st.sketchHullDrawn = 1.0;
    // Compile-time gate: pipelines specialized without materialization
    // dead-strip everything below (and, through constant propagation, the
    // shell/composite consumers in the fragment).
    if (!fc_hasMaterialization) { return st; }

    float4 mp = uniforms.materializeParams;
    int style = int(mp.y + 0.5);
    if (style == 0 || mp.x >= 1.0) { return st; }
    st.active = true;

    float t = clamp(mp.x, 0.0, 1.0);
    float heightSpan = max(mp.w - mp.z, 1e-4);
    float hNorm = saturate((in.worldPosition.y - mp.z) / heightSpan);
    float seed = uniforms.materializeColor.w;
    float3 accent = uniforms.materializeColor.xyz;
    float3 origin = uniforms.materializeOrigin.xyz;
    st.edgeColor = accent;

    if (style == 1) {
        float n = mat_hash21(floor(in.worldPosition.xz * 90.0) + floor(in.worldPosition.yy * 140.0) + seed);
        float m = hNorm * 0.7 + n * 0.3;
        float front = t * 1.15;
        if (m > front) { st.killed = true; return st; }
        st.edge = 1.0 - saturate((front - m) / 0.08);
    } else if (style == 2) {
        float front = t * 1.1;
        if (hNorm > front) {
            if (isOutlineInstance) { st.killed = true; return st; }
            float3 N = normalize(in.worldNormal);
            float3 V = mat_viewDir(uniforms, in.worldPosition);
            float fresnel = pow(saturate(1.0 - abs(dot(N, V))), 1.6);
            if (fresnel < 0.18) { st.killed = true; return st; }
            float pulse = 0.75 + 0.25 * sin(t * 55.0 + hNorm * 20.0);
            st.shell = true;
            st.shellColor = accent * fresnel * pulse * 1.6;
            return st;
        }
        st.edge = 1.0 - saturate((front - hNorm) / 0.05);
    } else if (style == 3) {
        float col = floor(in.position.x / 6.0);
        float r = mat_hash21(float2(col, seed));
        float front = saturate(t * 1.35 - r * 0.35);
        if (hNorm > front) {
            if (isOutlineInstance) { st.killed = true; return st; }
            float streak = mat_hash21(float2(col, floor(in.position.y / 6.0 - t * 260.0)));
            if (streak < 0.92) { st.killed = true; return st; }
            float glyphFlicker = 0.6 + 0.4 * mat_hash21(float2(col, floor(t * 160.0)));
            st.shell = true;
            st.shellColor = accent * glyphFlicker;
            return st;
        }
        st.edge = 1.0 - saturate((front - hNorm) / 0.10);
    } else if (style == 4) {
        // Glitch never discards — tearing/scanlines decay as t → 1.
        float instability = 1.0 - t;
        float band = floor(hNorm * 28.0);
        float rb = mat_hash21(float2(band, floor(t * 110.0) + seed));
        if (rb > 1.0 - 0.35 * instability) {
            st.uvShift.x = (rb - 0.5) * 0.12 * instability;
        }
        float scan = 0.85 + 0.15 * sin(in.position.y * 1.9 + t * 200.0);
        float flick = mix(1.0, 0.55 + 0.45 * mat_hash21(float2(floor(t * 130.0), seed)), instability);
        st.brightness = mix(1.0, scan * flick, instability);
        st.edge = 0.35 * instability;
    } else if (style == 5) {
        float3 cell = floor(in.worldPosition * 18.0);
        float m = mat_hash31(cell + seed) * 0.9 + hNorm * 0.1;
        float front = t * 1.08;
        if (m > front) { st.killed = true; return st; }
        float flash = 1.0 - saturate((front - m) / 0.05);
        st.edge = flash;
        st.edgeColor = mix(accent, float3(1.6), flash * flash);
    } else if (style == 6) {
        float3 wp = in.worldPosition * 24.0;
        float3 g = abs(fract(wp) - 0.5);
        float3 fw = max(fwidth(wp), 0.0001);
        float3 lineD = g / fw;
        float wire = 1.0 - saturate(min(min(lineD.x, lineD.y), lineD.z) - 1.0);
        float distToWire = min(min(g.x, g.y), g.z);
        float flood = saturate((t - 0.4) / 0.4) * 0.5;
        if (t < 0.4 || distToWire > flood) {
            if (wire < 0.5) { st.killed = true; return st; }
            if (isOutlineInstance) { st.killed = true; return st; }
            st.shell = true;
            st.shellColor = accent * (1.2 + 0.5 * sin(t * 40.0 + hNorm * 12.0));
            return st;
        }
        float lineFade = 1.0 - saturate((t - 0.8) / 0.2);
        st.edge = max(wire * lineFade,
                      1.0 - saturate((flood - distToWire) / 0.06));
    } else if (style == 7) {
        float maxR = heightSpan * 1.3;
        float m = distance(in.worldPosition, origin) / maxR;
        float front = t * 1.05;
        if (m > front) { st.killed = true; return st; }
        float bead = 1.0 - saturate((front - m) / 0.04);
        float mirrorness = saturate(1.0 - (front - m) / 0.45);
        float3 N = normalize(in.worldNormal);
        float3 V = mat_viewDir(uniforms, in.worldPosition);
        float3 R = reflect(-V, N);
        float fres = pow(1.0 - saturate(abs(dot(N, V))), 3.0);
        float3 chromeCol = mix(float3(0.18, 0.19, 0.22),
                               float3(0.90, 0.95, 1.05),
                               saturate(R.y * 0.8 + 0.55));
        chromeCol += fres * 0.5;
        st.overlayColor = chromeCol * accent;
        st.overlayMix = mirrorness;
        st.edge = bead;
        st.edgeColor = float3(1.5);
    } else if (style == 8) {
        float slab = floor(hNorm * 14.0);
        float m = mat_hash21(float2(slab, seed));
        float front = t * 1.1;
        if (m > front) { st.killed = true; return st; }
        float flash = 1.0 - saturate((front - m) / 0.07);
        st.edge = flash;
        st.edgeColor = mix(accent, float3(1.5), flash);
    } else if (style == 9) {
        float2 p = mat_dominantPlane(in.worldPosition, in.worldNormal) * 14.0;
        float borderDist;
        float2 cellId = mat_hexCell(p, borderDist);
        float maxR = heightSpan * 1.3;
        float m = distance(in.worldPosition, origin) / maxR
                + mat_hash21(cellId + seed) * 0.15;
        float front = t * 1.15;
        if (m > front) { st.killed = true; return st; }
        float landing = 1.0 - saturate((front - m) / 0.12);
        float lattice = 1.0 - saturate(borderDist / 0.12);
        float cool = saturate((front - m) / 0.5);
        st.edge = max(landing * 0.8, lattice * (1.0 - cool * 0.85));
    } else if (style == 10) {
        float2 pix = floor(in.position.xy / 2.0);
        float frame = floor(t * 40.0);
        float n = mat_hash21(pix + float2(frame * 13.7, seed));
        float gate = smoothstep(0.0, 0.85, t);
        if (n > gate + 0.02) { st.killed = true; return st; }
        st.uvShift.x = (mat_hash21(float2(floor(in.position.y / 3.0), frame)) - 0.5)
                     * 0.05 * (1.0 - t);
        float bar = fract(hNorm - t * 2.5);
        float hum = smoothstep(0.95, 1.0, bar) * (1.0 - t);
        st.edge = hum * 0.8 + 0.15 * (1.0 - t);
        st.brightness = mix(0.75 + 0.25 * mat_hash21(float2(frame, seed)), 1.0, t);
    } else if (style == 11) {
        float bestD = 1e9;
        for (int i = 0; i < 4; i++) {
            float3 sp = origin
                + (float3(mat_hash21(float2(i, seed)),
                          mat_hash21(float2(i + 7, seed)),
                          mat_hash21(float2(i + 13, seed))) - 0.5)
                * float3(heightSpan * 0.35, heightSpan, heightSpan * 0.25);
            bestD = min(bestD, distance(in.worldPosition, sp));
        }
        float2 p = mat_dominantPlane(in.worldPosition, in.worldNormal) * 16.0;
        float F1, F2; float2 cellId;
        mat_worley(p, seed, F1, F2, cellId);
        float facet = mat_hash21(cellId + seed + 31.0);
        float m = bestD / (heightSpan * 0.9) + (facet - 0.5) * 0.12;
        float front = t * 1.15;
        if (m > front) { st.killed = true; return st; }
        float frontBand = 1.0 - saturate((front - m) / 0.08);
        float sparkle = step(0.92, mat_hash21(cellId + floor(t * 30.0))) * frontBand;
        float clarity = saturate((front - m) / 0.5);
        float3 N = normalize(in.worldNormal);
        float3 V = mat_viewDir(uniforms, in.worldPosition);
        float fres = pow(1.0 - saturate(abs(dot(N, V))), 2.0);
        st.overlayColor = accent * 0.9 + fres * 0.8 + (F2 - F1) * 0.15;
        st.overlayMix = (1.0 - clarity) * 0.85;
        st.edge = frontBand * 0.7 + sparkle;
        st.edgeColor = mix(accent, float3(1.4), sparkle);
    } else if (style == 12) {
        float2 p = mat_dominantPlane(in.worldPosition, in.worldNormal) * 6.0;
        float F1, F2; float2 cellId;
        mat_worley(p, seed, F1, F2, cellId);
        float fillOrder = mat_hash21(cellId + seed);
        float fillPhase = saturate((t - 0.55) / 0.45);
        if (fillOrder >= fillPhase * 1.05) {
            float starPhase = smoothstep(0.0, 0.30, t);
            float edgePhase = smoothstep(0.30, 0.60, t);
            float star = 1.0 - saturate(F1 / 0.10);
            float edgeLine = 1.0 - saturate((F2 - F1) / 0.05);
            float lum = star * star * starPhase * 2.0 + edgeLine * edgePhase * 0.9;
            if (lum < 0.05) { st.killed = true; return st; }
            if (isOutlineInstance) { st.killed = true; return st; }
            st.shell = true;
            st.shellColor = accent * lum * (0.8 + 0.4 * sin(t * 30.0 + fillOrder * 20.0));
            return st;
        }
        float landing = 1.0 - saturate((fillPhase * 1.05 - fillOrder) / 0.1);
        float edgeLine = 1.0 - saturate((F2 - F1) / 0.05);
        st.edge = landing * 0.7 + edgeLine * 0.5 * (1.0 - fillPhase);
    } else if (style == 13) {
        // Two head-down fronts with ragged edges: the drawing front finishes
        // the whole sketch by t = 0.6, the colour front sweeps after it.
        float n = (mat_vnoise(in.worldPosition.xz * 9.0 + in.worldPosition.yy * 6.0 + seed) * 2.0 - 1.0)
            * kSketchFieldNoise;
        float f = mix(kSketchFieldNoise, 1.0 - kSketchFieldNoise, 1.0 - hNorm) + n;
        float tDraw = saturate(t / 0.6);
        float tColour = saturate((t - 0.6) / 0.4);
        float sDraw = saturate((tDraw * (1.0 + kSketchDrawBand) - f) / kSketchDrawBand);
        float sColour = saturate((tColour * (1.0 + kSketchColourBand) - f) / kSketchColourBand);
        st.sketch = 1.0;
        st.sketchS = 0.6 * sDraw;
        st.sketchReveal = smoothstep(0.05, 0.25, sColour);
        st.sketchRevealSlow = smoothstep(0.10, 0.70, sColour);
        st.sketchFront = sColour;
        st.sketchEmberOn = any(uniforms.materializeColor.xyz > 0.0) ? 1.0 : 0.0;
        if (isOutlineInstance) {
            float pxScale = max(uniforms.viewportSize.y / 1080.0, 0.25);
            float2 px = in.position.xy / pxScale;
            float strokeSeed = mat_sketchStrokeSeed(uniforms);
            float settle = st.sketchRevealSlow;
            float drawn = mat_sketchContourGate(px, st.sketchS, strokeSeed);
            st.sketchHullDrawn = drawn;
            float pressure = 0.40 + 0.60 * mat_vnoise(px / 70.0 + strokeSeed + 11.0);
            float dash = smoothstep(0.42, 0.58, mat_vnoise(px / 30.0 + strokeSeed + 9.0));
            float facing = abs(dot(normalize(in.worldNormal), mat_sketchViewDir(uniforms, in.worldPosition)));
            float rim = 1.0 - smoothstep(0.25, 0.50, facing);
            float hullPressure = mix(dash * 0.9 * rim, 0.62 + 0.6 * pressure, drawn);
            float grainField = mix(mat_sketchBlotch(px), mat_sketchTooth(px), drawn);
            float dropout = mat_vnoise(px / 17.0 + strokeSeed + 5.0);
            if (dropout < 0.12 * (1.0 - settle)) { st.killed = true; return st; }
            if (mat_sketchDeposit(mix(hullPressure, 2.5, settle), grainField) < 0.4) { st.killed = true; return st; }
        }
    }
    return st;
}

// Charcoal composite for a shaded surface fragment: paper, contour and
// texture-edge ink, tonal hatching over a smudge, then the lit colour once
// the colour front arrives.
// `toonStep` is the visible MToon shading: the ramped direct light as a
// fraction of the base colour, clamped to 1. It scales with the lights'
// intensity-weighted luminance (about 0.77 fully lit under Creator's rig), and
// a ramp whose shade colour equals the base colour holds that value everywhere.
static float4 mat_sketchSurface(constant Uniforms& uniforms, VertexOut in, MatState mat,
                                float3 N, float3 albedo, float alpha, float3 lit,
                                float toonStep, bool isBlend) {
    float s = mat.sketchS;
    float seed = mat_sketchStrokeSeed(uniforms);
    float toneSeed = uniforms.materializeColor.w;
    float pxScale = max(uniforms.viewportSize.y / 1080.0, 0.25);
    float2 px = in.position.xy / pxScale;
    float tooth = mat_sketchTooth(px);
    float drawn = mat_sketchContourGate(px, s, seed);
    float albedoLuma = mat_sketchLuma(albedo);

    if (isBlend) {
        float chroma = max(albedo.r, max(albedo.g, albedo.b)) - min(albedo.r, min(albedo.g, albedo.b));
        bool highlight = albedoLuma > 0.78 && chroma < 0.12;
        bool solidFeature = alpha >= float(mtoon_float(0.55));
        float tonalInk = mix(0.35, 0.95, 1.0 - sqrt(saturate(albedoLuma)));
        float detailInk = smoothstep(0.03, 0.10, fwidth(albedoLuma)) * 0.35;
        float darkInk = 1.0 - smoothstep(0.10, 0.30, albedoLuma);
        float3 sketchColor = highlight ? kSketchPaper
            : mix(kSketchPaper, kSketchInk, max(darkInk, saturate(tonalInk + detailInk)));
        float sketchAlpha = (highlight || solidFeature) ? alpha * drawn : 0.0;
        return float4(mix(sketchColor, lit, mat.sketchReveal), mix(sketchAlpha, alpha, mat.sketchReveal));
    }
    float NdotV = abs(dot(N, mat_sketchViewDir(uniforms, in.worldPosition)));

    float pressure = 0.40 + 0.60 * mat_vnoise(px / 70.0 + seed + 11.0);

    float wobble = (mat_vnoise(px / 30.0 + seed) - 0.5) * 0.14;
    float thr = 0.50 * pressure + wobble;
    float core = 1.0 - smoothstep(thr * 0.50, thr * 0.70, NdotV);
    float feather = (1.0 - smoothstep(thr * 0.55, thr * 1.25, NdotV)) * 0.6;
    float contour = max(core, feather);
    float curvature = length(fwidth(N));
    float crease = smoothstep(0.30, 0.55, curvature) * 0.8;
    float lineDropout = smoothstep(0.10, 0.28, mat_vnoise(px / 19.0 + seed + 3.0));
    float lineRaw = max(contour, crease) * lineDropout * (0.6 + 0.5 * pressure);
    float lineInk = lineRaw * drawn;
    float dash = smoothstep(0.42, 0.58, mat_vnoise(px / 30.0 + seed + 9.0));
    float gesture = lineRaw * (1.0 - drawn) * dash * 0.19;

    float texEdge = smoothstep(0.03, 0.10, fwidth(albedoLuma)) * lineDropout * (0.6 + 0.5 * pressure);

    float3 L = normalize(-uniforms.lightDirection.xyz);
    float light = mix(dot(N, L) * 0.5 + 0.5, toonStep, 0.8);
    light *= mix(0.70, 1.0, saturate(N.y * 0.5 + 0.75));
    float albedoValue = smoothstep(0.15, 0.75, sqrt(albedoLuma));
    float tone = light * mix(1.0, albedoValue, 0.8);
    float dark = 1.0 - tone;

    float h1 = smoothstep(0.30, 0.38, s + (mat_vnoise(px / 80.0 + toneSeed + 21.0) - 0.5) * 0.08);
    float h2 = smoothstep(0.38, 0.48, s + (mat_vnoise(px / 80.0 + toneSeed + 22.0) - 0.5) * 0.08);
    float h3 = smoothstep(0.46, 0.58, s + (mat_vnoise(px / 80.0 + toneSeed + 23.0) - 0.5) * 0.08);
    float paleGate = 1.0 - smoothstep(0.65, 0.80, albedoValue);
    float w1 = 1.0 - smoothstep(mix(0.18, 0.30, paleGate), mix(0.48, 0.62, paleGate), tone);
    float w2 = 1.0 - smoothstep(0.15, 0.50, tone);
    float w3 = 1.0 - smoothstep(0.03, 0.20, tone);
    const float spacing = 7.0;
    float2 layer1 = mat_sketchHatch(px, 35.0, spacing, w1, seed) * step(0.001, w1) * h1;
    float2 layer2 = mat_sketchHatch(px, -55.0, spacing, w2, seed + 7.0) * step(0.001, w2) * h2 * paleGate;
    float2 layer3 = mat_sketchHatch(px, 80.0, spacing * 0.9, w3, seed + 13.0) * step(0.001, w3) * h3 * paleGate;
    float hatch = max(layer1.x, max(layer2.x, layer3.x)) * mix(0.62, 0.90, w2);
    float hatchHaze = max(layer1.y, max(layer2.y, layer3.y));

    // Rubbed-in tone: streaked along the first hatch direction and blotchy, with
    // a haze under the hatching and inside the contours.
    const float2 rubAxis = float2(0.82, 0.57);
    float rub = mat_vnoise(float2(dot(px, rubAxis) / 150.0, dot(px, float2(-rubAxis.y, rubAxis.x)) / 36.0)
                           + toneSeed);
    float rubbed = 0.55 + 0.70 * rub + 0.45 * mat_vnoise(px / 90.0 + toneSeed + 31.0);
    float hazeThr = 0.50 * (0.40 + 0.60 * mat_vnoise(px / 70.0 + toneSeed + 11.0));
    float edgeHaze = (1.0 - smoothstep(hazeThr * 0.7, hazeThr * 1.9 + 0.1, NdotV)) * 0.20;
    float smudge = smoothstep(0.10, 0.50, dark) * 0.20 + smoothstep(0.45, 0.90, dark) * 0.42;
    float smear = smoothstep(0.50, 0.85, mat_vnoise(float2(dot(px, float2(0.34, 0.94)) / 240.0,
                                                           dot(px, float2(-0.94, 0.34)) / 52.0) + toneSeed + 51.0)) * 0.12;
    float smudgeCeiling = mix(0.58, mix(0.58, 0.42, NdotV), 1.0 - albedoValue);
    smudge = min(max(max(smudge, smear), max(hatchHaze * 0.34, edgeHaze)) * rubbed, smudgeCeiling) * h1;
    float scrub = 0.78 + 0.50 * mat_vnoise(px / 55.0 + toneSeed + 41.0);
    float fill = smoothstep(0.40, 1.0, dark) * 0.50 * h1;

    float inkPressure = max(max(lineInk, texEdge * drawn * scrub), max(hatch, fill) * scrub) * 1.15;
    float coverage = mat_sketchDeposit(inkPressure, tooth);

    float3 sketchColor = mix(kSketchPaper, kSketchInk, max(smudge, gesture));
    sketchColor = mix(sketchColor, kSketchInk, coverage);
    float3 c = mix(sketchColor, lit, mat.sketchReveal);

    float settle = mat.sketchRevealSlow;
    c = mix(c, kSketchInk, mat_sketchDeposit(lineInk, tooth) * 0.55 * mat.sketchReveal * (1.0 - settle));

    // The ember ramp is laid out along the colour front. Where the front runs
    // flatter than on an upright surface (field noise, or a surface lying along
    // it) the ramp is compressed so it stays an edge and does not pool.
    float sColour = mat.sketchFront;
    float frontSlope = length(float2(dfdx(sColour), dfdy(sColour)))
        / max(max(length(dfdx(in.worldPosition)), length(dfdy(in.worldPosition))), 1e-6);
    if (mat.sketchEmberOn > 0.5 && sColour > 0.0) {
        float3 emberColor = uniforms.materializeColor.xyz;
        float3 charColor = float3(0.02, 0.015, 0.01);
        float3 hotColor = mix(emberColor, float3(1.0, 1.0, 0.41), 0.65);
        float3 coalColor = emberColor * float3(0.95, 0.595, 0.40);
        const float uprightSlope = (1.0 - 2.0 * kSketchFieldNoise) / kSketchColourBand;
        float nominalSlope = uprightSlope / max(uniforms.materializeParams.w - uniforms.materializeParams.z, 1e-4);
        float stretch = clamp(nominalSlope / max(frontSlope, 1e-4), 1.0, 6.0);
        float e = 0.02 + (sColour - 0.02) * stretch + (mat_vnoise(px / 14.0) - 0.5) * 0.03;
        float charW = smoothstep(0.02, 0.035, e) * (1.0 - smoothstep(0.05, 0.06, e));
        float hotW = smoothstep(0.05, 0.065, e) * (1.0 - smoothstep(0.085, 0.11, e));
        float coalFall = 1.0 - smoothstep(0.09, 0.18, e);
        float coalW = smoothstep(0.085, 0.11, e) * coalFall * coalFall;
        c = mix(c, charColor, charW * 0.9);
        c = mix(c, coalColor, coalW);
        c = mix(c, hotColor, hotW);
    }
    return float4(saturate(c), alpha);
}


// Fragment shader with complete MToon 1.0 shading
// VERSION 2: Fixed white textures
fragment float4 mtoon_fragment_v2(VertexOut in [[stage_in]],
                        bool isFrontFace [[front_facing]],
                        constant MToonMaterial& material [[buffer(8)]],
                        constant Uniforms& uniforms [[buffer(1)]],
                        // half returns: every bound texture is 8-bit Unorm/sRGB
                        // content, so half4 is lossless while halving the
                        // texture-unit return bandwidth (the top GPU limiter
                        // for the bundled avatar) and register pressure.
                        // Lighting math stays in mtoon_float.
                        texture2d<half> baseColorTexture [[texture(0)]],
                        texture2d<half> shadeMultiplyTexture [[texture(1)]],
                        texture2d<half> shadingShiftTexture [[texture(2)]],
                        texture2d<half> normalTexture [[texture(3)]],
                        texture2d<half> emissiveTexture [[texture(4)]],
                        texture2d<half> matcapTexture [[texture(5)]],
                        texture2d<half> rimMultiplyTexture [[texture(6)]],
                        texture2d<half> uvAnimationMaskTexture [[texture(7)]],
                        texture2d<half> occlusionTexture [[texture(8)]],
                        texture2d<half> finishMapTexture [[texture(9)]],
                        constant HairExtensionUniforms& hairExt [[buffer(10)]],
                        depth2d<float> hairShadowMap [[texture(10)]],
                        sampler textureSampler [[sampler(0)]]) {

 // Materialization runs first so not-yet-materialized pixels (including the
 // merged-outline hull) discard before any shading work; the tron/rain
 // "shell" regions return an unlit accent early. discard_fragment does not
 // return — `killed` is the control-flow signal.
 MatState mat = mat_resolve(uniforms, in, in.instanceId == 1u);
 if (mat.killed) { discard_fragment(); return float4(0.0); }
 if (mat.shell) {
     bool shellHasBaseColor = fc_useMaterialFlags ? (material.hasBaseColorTexture > 0) : fc_hasBaseColorTexture;
     uint shellAlphaMode = fc_useMaterialFlags ? material.alphaMode : fc_alphaMode;
     float2 shellUV = in.texCoord;
     if (material.uvOffsetX != 0.0 || material.uvOffsetY != 0.0 || material.uvScale != 1.0) {
         shellUV = shellUV * material.uvScale + float2(material.uvOffsetX, material.uvOffsetY);
     }
     shellUV += mat.uvShift;
     float shellAlpha = float(material.baseColorFactor.w);
     if (shellHasBaseColor) {
         shellAlpha *= float(baseColorTexture.sample(textureSampler, applyTextureTransform(shellUV, material)).a);
     }
     if (shellAlphaMode == 0) {
         return float4(mat.shellColor, 1.0);
     }
     if (shellAlphaMode == 1) {
         if (shellAlpha < material.alphaCutoff) { discard_fragment(); return float4(0.0); }
         return float4(mat.shellColor, 1.0);
     }
     return float4(mat.shellColor, shellAlpha);
 }

 // Hardware cullMode (.front for outline hull draws, .back for single-sided surface draws)
 // already rejects opposite-facing primitives before fragment shading. Avoiding redundant
 // runtime `discard_fragment()` here keeps specialized OPAQUE PSOs free of discard instructions
 // so Apple TBDR GPUs retain full Hardware Early-Z / Hidden Surface Removal (HSR).
 // On virtualized/simulator single-sample targets, `fc_hasPreserveTriangleQuadDerivatives`
 // retains a statically reachable (never-taken) discard so TBDR shades each triangle in
 // its own 2x2 quad deterministically.
 if (fc_hasPreserveTriangleQuadDerivatives && uniforms.viewportSize.x < 0.0f) {
     discard_fragment();
 }
 if (in.instanceId == 1u) {
     float3 outlineColor = float3(material.outlineColorR, material.outlineColorG, material.outlineColorB);
     if (material.outlineLightingMixFactor < 1.0) {
         float3 lightInfluence = uniforms.lightColor.xyz * uniforms.ambientColor.xyz;
         outlineColor = mix(outlineColor * lightInfluence, outlineColor, material.outlineLightingMixFactor);
     }
     return float4(mat_sketchOutlineColor(mat, outlineColor), 1.0);
 }

 // Resolve effective feature flags for the main shading path. When
 // `fc_useMaterialFlags` is true (fallback/dynamic path) the shader reads the
 // flags from the uniform buffer, preserving the historical behavior. When
 // false, the function constants specialize the compiled pipeline so the
 // compiler can dead-strip unused texture samples and alpha-mode branches.
 bool effectiveHasBaseColorTexture = fc_useMaterialFlags ? (material.hasBaseColorTexture > 0) : fc_hasBaseColorTexture;
 bool effectiveHasShadeMultiplyTexture = fc_useMaterialFlags ? (material.hasShadeMultiplyTexture > 0) : fc_hasShadeMultiplyTexture;
 bool effectiveHasShadingShiftTexture = fc_useMaterialFlags ? (material.hasShadingShiftTexture > 0) : fc_hasShadingShiftTexture;
 bool effectiveHasNormalTexture = fc_useMaterialFlags ? (material.hasNormalTexture > 0) : fc_hasNormalTexture;
 bool effectiveHasMatcapTexture = fc_useMaterialFlags ? (material.hasMatcapTexture > 0) : fc_hasMatcapTexture;
 bool effectiveHasRimMultiplyTexture = fc_useMaterialFlags ? (material.hasRimMultiplyTexture > 0) : fc_hasRimMultiplyTexture;
 bool effectiveHasEmissiveTexture = fc_useMaterialFlags ? (material.hasEmissiveTexture > 0) : fc_hasEmissiveTexture;
 bool effectiveHasOcclusionTexture = fc_useMaterialFlags ? (material.hasOcclusionTexture > 0) : fc_hasOcclusionTexture;
 bool effectiveHasUvAnimationMaskTexture = fc_useMaterialFlags ? (material.hasUvAnimationMaskTexture > 0) : fc_hasUvAnimationMaskTexture;
 // Keep in sync with `hasParametricRim` in MToonShared.h.
 bool effectiveHasParametricRim = fc_useMaterialFlags ? (material.parametricRimColorR > 0.0 || material.parametricRimColorG > 0.0 || material.parametricRimColorB > 0.0) : fc_hasParametricRim;
 uint effectiveAlphaMode = fc_useMaterialFlags ? material.alphaMode : fc_alphaMode;

 // Choose UV coordinates (animated or static)
 float2 uv = in.texCoord;
 
 // Apply optional Block 12 UV offset/scale when explicitly populated on uniforms
 if (material.uvOffsetX != 0.0 || material.uvOffsetY != 0.0 || material.uvScale != 1.0) {
     uv = uv * material.uvScale + float2(material.uvOffsetX, material.uvOffsetY);
 }
 
 // UV animation runs here rather than in the vertex stage so rigid and
 // skinned meshes share it. The mask's B channel scales time
 // (VRMC_materials_mtoon-1.0 uvAnimationMaskTexture).
 if (material.uvAnimationScrollXSpeedFactor != 0.0 ||
     material.uvAnimationScrollYSpeedFactor != 0.0 ||
     material.uvAnimationRotationSpeedFactor != 0.0) {
 float animationTime = material.time;
 if (effectiveHasUvAnimationMaskTexture) {
     float2 maskUV = applyUvRows(in.texCoord, material.uvAnimationMaskUvRow0, material.uvAnimationMaskUvRow1);
     animationTime *= uvAnimationMaskTexture.sample(textureSampler, maskUV).b;
 }
 uv = animateUV(uv, material, animationTime);
 }

 // Glitch materialization: horizontal slice tearing on all texture reads.
 uv += mat.uvShift;

 // Sample base color
 mtoon_float4 baseColor = mtoon_float4(material.baseColorFactor);
 mtoon_float4 texColor(1.0, 1.0, 1.0, 1.0);
 if (effectiveHasBaseColorTexture) {
     texColor = mtoon_float4(baseColorTexture.sample(textureSampler, applyTextureTransform(uv, material)));

 #if 0  // DEBUG: Output raw texture value (before material factor multiplication) - DISABLED
 return float4(texColor.rgb, 1.0);
 #endif

     baseColor *= texColor;
 }

 // Force full opacity for OPAQUE mode materials
 // This fixes materials that were converted from MASK to OPAQUE
 if (effectiveAlphaMode == 0) {
     baseColor.a = 1.0;
 }

 // Alpha test for MASK mode - do this early before expensive lighting calculations
 // We copy to an explicit float to guarantee single-precision comparison for crisp cutout edges
 float alphaVal = float(baseColor.a);
 if (effectiveAlphaMode == 1 && alphaVal < material.alphaCutoff) {
     discard_fragment();
 }

 // Calculate shade color
 mtoon_float3 shadeColor = mtoon_float3(material.shadeColorR, material.shadeColorG, material.shadeColorB);
 if (material.shadeUsesBaseColor != 0 && effectiveHasBaseColorTexture) {
     // shadeMultiplyTexture is the same image as baseColorTexture — reuse the
     // sample already in registers instead of fetching tex[1] again.
     shadeColor *= mtoon_float3(texColor.rgb);
 } else if (effectiveHasShadeMultiplyTexture) {
     float2 shadeUV = applyUvRows(uv, material.shadeMultiplyUvRow0, material.shadeMultiplyUvRow1);
     mtoon_float3 shadeTexColor = mtoon_float3(shadeMultiplyTexture.sample(textureSampler, shadeUV).rgb);
     shadeColor *= shadeTexColor;
 }

 // Live non-destructive cosmetic hair dye / 3-stop root-to-tip gradient.
 if (fc_hasAdvancedHair && hairExt.midColorAndStrength.w > 0.0f) {
     float3 originalBase = max(float3(baseColor.rgb), float3(1e-4f));
     float3 dyedBase = mtoonHairDyeColor(float3(baseColor.rgb), uv, hairExt);
     float3 shadeRatio = clamp(float3(shadeColor) / originalBase, float3(0.25f), float3(1.0f));
     baseColor.rgb = mtoon_float3(dyedBase);
     shadeColor = mtoon_float3(dyedBase * shadeRatio);
 }

 mtoon_float3 normal = mtoon_float3(normalize(in.worldNormal));
 mtoon_float3 viewNormal = mtoon_float3(in.viewNormal);

 if (!isFrontFace) {
     normal = -normal;
     viewNormal = -viewNormal;
 }

 if (effectiveHasNormalTexture) {
     // Tangent-space normal map. Models without baked TANGENT vertex attributes
     // (which is most VRM 1.0 content — see validator
     // MESH_PRIMITIVE_GENERATED_TANGENT_SPACE) require synthesizing a TBN basis.
     // Christian Schüler's screen-space-derivative TBN (2010) builds the basis
     // per-fragment from worldPos and uv derivatives — no per-vertex tangents.
     float2 normalUV = applyUvRows(uv, material.normalUvRow0, material.normalUvRow1);
     mtoon_float3 nMap = mtoon_float3(float3(normalTexture.sample(textureSampler, normalUV).xyz) * 2.0 - 1.0);
     // glTF 2.0 normalTextureInfo.scale — `scaledNormal = normalize((sample
     // * 2.0 - 1.0) * vec3(scale, scale, 1.0))`. Defaults to 1.0 so existing
     // assets without an authored `scale` field are unaffected. VMK#290.
     nMap.xy *= mtoon_float(material.normalScale);
     nMap = mtoon_float3(normalize(float3(nMap)));

     normal = mtoon_float3(mtoonApplyNormalMap(float3(normal), float3(nMap), in.worldPosition, normalUV));
 }

 // Debug 11: magenta where the normal was flipped for a back face, normal
 // shading everywhere else. Answered here rather than in
 // `mtoon_debug_visualize` because the fall-through half of the mode *is* the
 // production shading path.
 if (uniforms.debugUVs == 11 && !isFrontFace) {
     return float4(1.0, 0.0, 1.0, 1.0);
 }

 // Shading shift calculation
 mtoon_float shadingShift = mtoon_float(material.shadingShiftFactor);
 if (effectiveHasShadingShiftTexture) {
     float2 shiftUV = applyUvRows(uv, material.shadingShiftUvRow0, material.shadingShiftUvRow1);
     mtoon_float shiftTexValue = mtoon_float(shadingShiftTexture.sample(textureSampler, shiftUV).r);
     shadingShift += (shiftTexValue - 0.5) * mtoon_float(material.shadingShiftTextureScale);
 }

 // MToon toon shading with energy-conserving 3-point lighting
 mtoon_float toony = mtoon_float(material.shadingToonyFactor);

 // Use pre-calculated intensities from CPU (stored in lightColor.w).
 // Specialized pipelines compile only the first `nLights` slots (#361).
 constexpr mtoon_float MIN_TOTAL_INTENSITY = 0.001;
 uint nLights = mtoonEffectiveLightCount();
 mtoon_float intensity0 = mtoon_float(uniforms.lightColor.w);
 mtoon_float intensity1 = nLights > 1 ? mtoon_float(uniforms.light1Color.w) : mtoon_float(0.0);
 mtoon_float intensity2 = nLights > 2 ? mtoon_float(uniforms.light2Color.w) : mtoon_float(0.0);
 mtoon_float totalIntensity = max(intensity0 + intensity1 + intensity2, MIN_TOTAL_INTENSITY);

 // Calculate weighted light contributions with version-aware shading formula.
 // VRM 1.0 (vrm-conformance #213): raw dot(N,L) in [-1,1] + linearstep,
 // matching the MToon 1.0 spec and three-vrm's implementation.
 // VRM 0.x: Half-Lambert remap (`NdotL * 0.5 + 0.5`) preserves the look of
 // legacy assets whose `shadingShiftFactor` was authored for [0,1] input.
 // `lightingAcc` is the pre-albedo radiance term so the rim modulator can
 // multiply by `directLight + indirectLight` per MToon-1.0
 // (vrm-conformance #228, matches UniVRM's `directLightingFactor`).
 mtoon_float3 litAcc = mtoon_float3(0.0);
 mtoon_float3 lightingAcc = mtoon_float3(0.0);
 accumulateMToonDirectLight(litAcc, lightingAcc, normal, shadeColor, baseColor.rgb,
                            shadingShift, toony, intensity0, totalIntensity,
                            uniforms.lightDirection.xyz, uniforms.lightColor.xyz,
                            uniforms.vrmVersion);
 if (nLights > 1) {
     accumulateMToonDirectLight(litAcc, lightingAcc, normal, shadeColor, baseColor.rgb,
                                shadingShift, toony, intensity1, totalIntensity,
                                uniforms.light1Direction.xyz, uniforms.light1Color.xyz,
                                uniforms.vrmVersion);
 }
 if (nLights > 2) {
     accumulateMToonDirectLight(litAcc, lightingAcc, normal, shadeColor, baseColor.rgb,
                                shadingShift, toony, intensity2, totalIntensity,
                                uniforms.light2Direction.xyz, uniforms.light2Color.xyz,
                                uniforms.vrmVersion);
 }

 // Accumulate weighted contributions (manual normalization factor allows artistic control).
 // Direct lighting uses BRDF_LAMBERT_NORM (1/π) to match three-vrm's
 // `BRDF_Lambert` + UniVRM's Built-in RP convention. Without it,
 // `mix(shade, base, shadowStep) * lightColor` reaches unit albedo at the
 // brightest point and ambient stacks on top, clamping to 1.0 across the
 // visible hemisphere and collapsing the soft Lambert gradient at low
 // `shadingToonyFactor` (vrm-conformance #205). `setLightNormalizationMode(.manual(f))`
 // multiplies on top — `.manual(1.0)` is now ~1/π × the pre-#205 brightness.
 float hairShadowOcclusion = 0.0f;
 if (fc_hasHairShadowReceive && hairExt.highlightTintAndTexel.w > 0.0f) {
     float3 geomNormal = normalize(in.worldNormal);
     if (!isFrontFace) { geomNormal = -geomNormal; }
     hairShadowOcclusion = mtoonSampleHairShadow(in.worldPosition, geomNormal, hairExt, hairShadowMap);
     if (hairShadowOcclusion > 0.0f) {
         if (hairExt.primaryParams.w < 0.5f) {
             // Face/skin receiver: shift direct lighting smoothly toward a warm MToon skin shade.
             float faceShadow = saturate(hairShadowOcclusion * hairExt.lightingParams.z);
             mtoon_float3 warmShade = shadeColor * mtoon_float3(1.04, 0.96, 0.92);
             mtoon_float3 shadedDirect = warmShade * lightingAcc;
             litAcc = mix(litAcc, shadedDirect, mtoon_float(faceShadow));
         } else {
             // Hair self-shadowing: soften direct light on inner strands beneath bangs/outer locks.
             float selfShadow = saturate(hairShadowOcclusion * hairExt.lightingParams.w);
             litAcc *= mtoon_float(1.0f - selfShadow);
         }
     }
 }

 mtoon_float3 litColor = litAcc * mtoon_float(uniforms.lightNormalizationFactor) * mtoon_float(BRDF_LAMBERT_NORM);

 // Aggregate pre-albedo radiance for the rim modulator. No /π — UniVRM's
 // `directLightingFactor` doesn't apply the Lambert BRDF normalization to
 // the rim path (rim is a stylistic edge highlight, not a diffuse BRDF).
 mtoon_float3 directLight = lightingAcc * mtoon_float(uniforms.lightNormalizationFactor);

 // Opt-in stylized finish and hair band. Both read a float-precision shading
 // normal (the half-precision `normal` quantizes NdotH more coarsely than the
 // tight metal band) and a world-space V from the camera position, which is
 // valid on every vertex path regardless of needsViewDirection.
 if (fc_hasSurfaceExtensions || fc_hasAdvancedHair) {
     bool effectiveHasFinishMapTexture = fc_useMaterialFlags
         ? (material.hasFinishMapTexture > 0)
         : fc_hasFinishMapTexture;
     float finishMetallic = saturate(material.metallicFactor);
     float finishRoughness = saturate(material.roughnessFactor);
     if (fc_hasSurfaceExtensions && effectiveHasFinishMapTexture) {
         float2 finishUV = applyUvRows(uv, material.finishMapUvRow0, material.finishMapUvRow1);
         float4 mrSample = float4(finishMapTexture.sample(textureSampler, finishUV));
         finishMetallic = saturate(material.metallicFactor * mrSample.b);
         finishRoughness = saturate(material.roughnessFactor * mrSample.g);
     }
     bool finishOn = fc_hasSurfaceExtensions && mtoonFinishActive(finishMetallic);
     bool advHairOn = fc_hasAdvancedHair && (hairExt.primaryParams.w >= 0.5f);
     bool legacyHairOn = !advHairOn && fc_hasSurfaceExtensions && (material.hairHighlightStrength > 0.0);
     if (finishOn || advHairOn || legacyHairOn) {
         float3 extNormal = normalize(in.worldNormal);
         if (!isFrontFace) { extNormal = -extNormal; }
         if (effectiveHasNormalTexture) {
             float2 extNormalUV = applyUvRows(uv, material.normalUvRow0, material.normalUvRow1);
             float3 nMapF = float3(normalTexture.sample(textureSampler, extNormalUV).xyz) * 2.0 - 1.0;
             nMapF.xy *= material.normalScale;
             extNormal = mtoonApplyNormalMap(extNormal, normalize(nMapF), in.worldPosition, extNormalUV);
         }
         float3 extView = mat_viewDir(uniforms, in.worldPosition);
         if (finishOn) {
             litColor += mtoon_float3(mtoonStylizedSpecular(
                 extNormal, extView, uniforms, finishMetallic, finishRoughness, float3(baseColor.rgb),
                 float(intensity0), float(intensity1), float(intensity2),
                 float(totalIntensity), nLights));
         }
         if (advHairOn) {
             float3 strand = mtoonStrandDirection(extNormal, in.worldPosition, uv);
             float3 hairSpec = mtoonAdvancedHairLighting(
                 extNormal, extView, strand, uv, uniforms, hairExt, float3(baseColor.rgb),
                 float(intensity0), float(intensity1), float(intensity2),
                 float(totalIntensity), nLights);
             float specAtten = 1.0f - saturate(hairShadowOcclusion * hairExt.lightingParams.w * 0.75f);
             litColor += mtoon_float3(hairSpec * specAtten);
         } else if (legacyHairOn) {
             float3 strand = mtoonStrandDirection(extNormal, in.worldPosition, uv);
             litColor += mtoon_float3(mtoonHairHighlight(
                 extNormal, extView, strand, uniforms, material, float3(baseColor.rgb),
                 float(intensity0 / totalIntensity)));
         }
     }
 }

 // Indirect diffuse (MToon 1.0 §GI Equalization): `gi(n) * litColor`, with
 // `gi(n) = lerp(rawGi(n), uniformedGi, giEqualizationFactor)` and
 // `uniformedGi = (rawGi(up) + rawGi(down)) / 2`. rawGi is the hemisphere
 // ambient: ambientColor facing world +Y, groundAmbientColor facing -Y,
 // blended by the normal's Y (three.js HemisphereLight). With a uniform
 // ambient the two colours are equal and gi is that colour for any factor.
 // Indirect / emissive / matcap / rim are NOT scaled by BRDF_LAMBERT_NORM;
 // the /π applies only to the direct Lambert term, and the spec's indirect
 // term has none.
 // glTF 2.0 occlusion (VMK#310, was VMK#293): the AO map attenuates only
 // the INDIRECT / ambient (GI) term — never the direct toon-shaded term.
 // UniVRM, three-vrm and godot all confine occlusion to the indirect
 // lighting factor; multiplying it into the composed lit color (incl. the
 // direct toon lit-cap) crushed directly-lit surfaces into a hard AO band
 // and broke conformance against the UniVRM golden. Per glTF the R channel
 // carries the occlusion value and `occlusionTextureInfo.strength` remaps
 // it as `1 + strength * (sample - 1)`.
 mtoon_float occlusionFactor = mtoon_float(1.0);
 if (effectiveHasOcclusionTexture) {
     float2 occlusionUV = applyUvRows(uv, material.occlusionUvRow0, material.occlusionUvRow1);
     mtoon_float ao = mtoon_float(occlusionTexture.sample(textureSampler, occlusionUV).r);
     occlusionFactor = mtoon_float(1.0) + mtoon_float(material.occlusionStrength) * (ao - mtoon_float(1.0));
 }
 // Opt-in crease AO. Like an authored occlusion map, it only attenuates the
 // indirect/ambient term. The geometric normal (pre-normal-map) keeps texture
 // detail from turning into per-pixel noise.
 if (fc_hasSurfaceExtensions && material.ssaoStrength > 0.0) {
     occlusionFactor *= mtoon_float(mtoonCreaseAO(normalize(in.worldNormal), material.ssaoStrength));
 }
 // Root-to-tip scalp depth occlusion for advanced hair materials.
 if (fc_hasAdvancedHair && hairExt.lightingParams.y > 0.0f) {
     float rootAO = 1.0f - clamp(hairExt.lightingParams.y, 0.0f, 1.0f) * (1.0f - smoothstep(0.0f, 0.34f, saturate(uv.y)));
     occlusionFactor *= mtoon_float(rootAO);
 }

 float3 skyAmbient = clamp(uniforms.ambientColor.xyz, 0.0f, 65500.0f);
 float3 groundAmbient = clamp(uniforms.groundAmbientColor.xyz, 0.0f, 65500.0f);
 float3 rawGi = skyAmbient;
 float3 gi = skyAmbient;
 // A uniform ambient skips the blend so its result is exact.
 if (any(skyAmbient != groundAmbient)) {
     rawGi = mix(groundAmbient, skyAmbient, saturate(0.5f * float(normal.y) + 0.5f));
     float3 uniformedGi = 0.5f * (skyAmbient + groundAmbient);
     gi = mix(rawGi, uniformedGi, material.giEqualizationFactor);
 }
 mtoon_float3 indirectDiffuse = mtoon_float3(gi) * baseColor.rgb * occlusionFactor;
 litColor += indirectDiffuse;

 // Indirect radiance for the rim modulator: rawGi(n) without the base colour
 // or equalization. It mirrors UniVRM's `indirectLightingFactor` (the
 // unequalized SH sample), which is itself occlusion-attenuated, so apply the
 // same factor here.
 mtoon_float3 indirectLight = mtoon_float3(rawGi) * occlusionFactor;

 // Emissive
 mtoon_float3 emissive = mtoon_float3(material.emissiveR, material.emissiveG, material.emissiveB);
 if (effectiveHasEmissiveTexture) {
     float2 emissiveUV = applyUvRows(uv, material.emissiveUvRow0, material.emissiveUvRow1);
     mtoon_float3 emissiveTexColor = mtoon_float3(emissiveTexture.sample(textureSampler, emissiveUV).rgb);
     emissive *= emissiveTexColor;
 }
 litColor += emissive;

 // Rim lighting (MatCap + Parametric Rim) per VRMC_materials_mtoon-1.0 §Rim Lighting:
 //   rim = (matcapFactor * matcap + parametricRim)
 //         * rimMultiplyTexture
 //         * mix(1, lighting, rimLightingMixFactor)
 // Both MatCap and parametric rim share `rimMultiplyTexture` and `rimLightingMixFactor`,
 // matching the MToon 1.0 spec, three-vrm (`mtoon.frag`), and UniVRM (`vrmc_materials_mtoon_lighting_mtoon.hlsl`).
 mtoon_float3 rimColor = mtoon_float3(0.0);

 // MatCap (use flipped viewNormal for back faces)
 if (effectiveHasMatcapTexture) {
     mtoon_float2 matcapUV = mtoon_float2(calculateMatCapUV(float3(viewNormal)));
     float2 matcapSampleUV = applyUvRows(float2(matcapUV), material.matcapUvRow0, material.matcapUvRow1);
     mtoon_float3 matcapColor = mtoon_float3(matcapTexture.sample(textureSampler, matcapSampleUV).rgb);
     rimColor += matcapColor * mtoon_float3(material.matcapR, material.matcapG, material.matcapB);
 }

 // Parametric rim lighting — fresnel computed in world space per MToon-1.0
 // spec (matches three-vrm + UniVRM Built-in RP). The previous view-space
 // implementation went through `viewMatrix * normalMatrix * float4(N, 0)`,
 // which carries a w-component leak: `normalMatrix = inverse(modelMatrix).transpose`
 // for a translated model has non-zero w entries in its rotation columns, so
 // the intermediate `normalMatrix * float4(N, 0)` returns a vec4 with non-zero
 // w, and `viewMatrix * …` then multiplies that w against viewMatrix's
 // translation column — corrupting xyz. The bug bit any realistic camera +
 // model translation combination; it was asymptomatic for tests at the origin
 // with identity view matrix, which is why VMK's own tests passed while the
 // conformance corpus rendered rim only at one specific normal direction
 // (vrm-conformance #226). `worldNormal` is the correctly-computed normal
 // from the vertex shader (single matrix multiply with explicit `.xyz`
 // extraction); `viewDirection` is already world-space. This block mirrors
 // the `additiveDirectionalRim` path's coordinate-space handling below.
 if (effectiveHasParametricRim) {
     mtoon_float3 parametricRimColorFactor = mtoon_float3(material.parametricRimColorR, material.parametricRimColorG, material.parametricRimColorB);
     float3 Nrim = normalize(in.worldNormal);
     if (!isFrontFace) Nrim = -Nrim;
     float3 Vrim = normalize(float3(in.viewDirection));
     float NdotV = saturate(dot(Nrim, Vrim));
     float vf = 1.0f - NdotV;
     // Compute rimF in single-precision float to protect against FP16 underflow/subnormal precision issues near 1e-4.
     float rimF = pow(saturate(vf + material.parametricRimLiftFactor),
                      max(material.parametricRimFresnelPowerFactor, 1e-4f));

     rimColor += parametricRimColorFactor * mtoon_float(rimF);
 }

 // Apply shared rim multiply mask and rim lighting mix to the combined
 // (matcap + parametric rim) term per VRMC_materials_mtoon-1.0 §Rim Lighting:
 // at `rimLightingMixFactor`=0 rim is unaffected by scene light (unlit), at
 // 1.0 rim is modulated by direct+indirect radiance (lit) (vrm-conformance #228).
 if (effectiveHasMatcapTexture || effectiveHasParametricRim) {
     if (effectiveHasRimMultiplyTexture) {
         float2 rimUV = applyUvRows(uv, material.rimMultiplyUvRow0, material.rimMultiplyUvRow1);
         mtoon_float3 rimMask = saturate(mtoon_float3(rimMultiplyTexture.sample(textureSampler, rimUV).rgb));
         rimColor *= rimMask;
     }

     if (any(rimColor > 0.0)) {
         mtoon_float3 rimLightingFactor = mix(mtoon_float3(1.0),
                                              directLight + indirectLight,
                                              saturate(mtoon_float(material.rimLightingMixFactor)));
         litColor += rimColor * rimLightingFactor;
     }
 }

 // Additive directional rim — opt-in via uniforms.additiveDirectionalRimEnabled.
 // Computes `pow(1 - N·V, power) * max(0, N·L) * lightColor * intensity` for
 // each enabled scene light and adds the result on top of litColor, completely
 // independent of base albedo. Lets a fully crushed (base = 0) material still
 // show a warm directional edge — silhouette + rim aesthetic.
 if (uniforms.additiveDirectionalRimEnabled > 0.5) {
     mtoon_float3 Nworld = mtoon_float3(normalize(in.worldNormal));
     if (!isFrontFace) Nworld = -Nworld;
     mtoon_float3 Vworld = mtoon_float3(normalize(float3(in.viewDirection)));
     mtoon_float NdotV_world = saturate(dot(Nworld, Vworld));
     mtoon_float fresnel = pow(saturate(mtoon_float(1.0) - NdotV_world),
                          max(mtoon_float(uniforms.additiveDirectionalRimPower), mtoon_float(0.0001)));

     mtoon_float3 dirRim = mtoon_float3(0.0);
     if (intensity0 > 0.0) {
         mtoon_float NdotL = saturate(dot(Nworld, mtoon_float3(-uniforms.lightDirection.xyz)));
         dirRim += fresnel * NdotL * mtoon_float3(uniforms.lightColor.xyz) * intensity0;
     }
     if (nLights > 1 && intensity1 > 0.0) {
         mtoon_float NdotL = saturate(dot(Nworld, mtoon_float3(-uniforms.light1Direction.xyz)));
         dirRim += fresnel * NdotL * mtoon_float3(uniforms.light1Color.xyz) * intensity1;
     }
     if (nLights > 2 && intensity2 > 0.0) {
         mtoon_float NdotL = saturate(dot(Nworld, mtoon_float3(-uniforms.light2Direction.xyz)));
         dirRim += fresnel * NdotL * mtoon_float3(uniforms.light2Color.xyz) * intensity2;
     }
     litColor += dirRim;
 }

 // Debug 35: the accumulated lit color, read before the minimum-light floor
 // and the final saturate below — the state this mode exists to expose, which
 // only lives inside this fragment.
 if (uniforms.debugUVs == 35) {
     return float4(float3(litColor), 1.0);
 }

 #if 1  // ENABLED: Full MToon lighting for all materials (textured and non-textured)
 // Minimum light floor to prevent completely black surfaces
 // This handles edge cases where NdotL is negative for all lights and ambient is zero
 mtoon_float3 minLight = baseColor.rgb * mtoon_float(0.08);  // 8% of base color as minimum
 litColor = max(litColor, minLight);

 // Final color output
 litColor = saturate(litColor);

 #if 0  // DEBUG: Output unlit baseColor to diagnose clipping (DISABLED - using raw texture debug instead)
 return float4(float3(baseColor.rgb) * 0.5, float(baseColor.a));
 #endif

 #if 0  // DEBUG: Visualize vertex attributes
 // Show joint indices and weights to verify skinning data
 return float4(float(in.joints[0]) / 255.0, in.weights[0], 0.0, 1.0);
 #endif

 if (mat.sketch > 0.5) {
     float3 sketchNormal = normalize(in.worldNormal);
     if (!isFrontFace) { sketchNormal = -sketchNormal; }
     return mat_sketchSurface(uniforms, in, mat, sketchNormal, float3(baseColor.rgb),
                              float(baseColor.a), float3(litColor),
                              saturate((mat_sketchLuma(float3(litAcc)) + 0.02 * mat_sketchLuma(float3(lightingAcc)))
                                       / (mat_sketchLuma(float3(baseColor.rgb)) + 0.02)),
                              effectiveAlphaMode == 2);
 }

 // Materialization composite: overlay surface (chrome mirror / frost ice),
 // scanline/flicker attenuation, then the additive band at the front.
 if (mat.active) {
     float3 outColor = float3(litColor);
     outColor = mix(outColor, mat.overlayColor, saturate(mat.overlayMix));
     outColor *= mat.brightness;
     outColor += mat.edgeColor * mat.edge * 1.8;
     return float4(saturate(outColor), float(baseColor.a));
 }

 // Use the alpha from baseColor which has been corrected for OPAQUE mode
 return float4(float3(litColor), float(baseColor.a));
 #endif
}

// Outline vertex shader with advanced features
vertex VertexOut mtoon_outline_vertex(VertexIn in [[stage_in]],
                               constant Uniforms& uniforms [[buffer(1)]],
                               constant MToonMaterial& material [[buffer(8)]],
                               device const float3* morphedPositions [[buffer(20)]],
                               constant uint& hasMorphed [[buffer(22)]],
                               texture2d<float> outlineWidthMultiplyTexture [[texture(0)]],
                               texture2d<float> uvAnimationMaskTexture [[texture(1)]],
                               sampler textureSampler [[sampler(0)]],
                               uint vertexID [[vertex_id]]) {
 VertexOut out;
 out.instanceId = 0;

 // Match `mtoon_vertex`: the hull extrudes from the morphed surface, not the
 // rest surface, so an active expression does not detach the outline.
 float3 basePosition = (hasMorphed > 0) ? float3(morphedPositions[vertexID]) : in.position;

 // Resolve effective feature flags (see the equivalent block in the
 // fragment shader). For the fallback path the uniform-buffer flags are
 // used, preserving the historical behavior.
 bool effectiveHasOutlineWidthMultiplyTexture = fc_useMaterialFlags ? (material.hasOutlineWidthMultiplyTexture > 0) : fc_hasOutlineWidthMultiplyTexture;

 // Calculate outline width
 //
 // VRMC_materials_mtoon-1.0 §outlineWidthMultiplyTexture: "The G
 // component of the texture is referred to." Sampling .r here would
 // pull the wrong channel and produce per-vertex modulation that
 // doesn't match the spec / three-vrm / UniVRM. VMK#289.
 float widthMask = 1.0;
 if (effectiveHasOutlineWidthMultiplyTexture) {
 float2 maskUV = mtoonOutlineMaskUV(in.texCoord, material, uvAnimationMaskTexture, textureSampler);
 widthMask = outlineWidthMultiplyTexture.sample(textureSampler, maskUV).g;
 }
 float outlineWidth = material.outlineWidthFactor * widthMask;

 // Pre-calculate world normal and camera position for edge attenuation
 float3 worldNormal = normalize((uniforms.normalMatrix * float4(in.normal, 0.0)).xyz);
 float3 cameraPos = resolveCameraWorldPosition(uniforms);
 float3 worldPos = (uniforms.modelMatrix * float4(basePosition, 1.0)).xyz;

 // Calculate view direction
 float3 viewDir = normalize(cameraPos - worldPos);

 // Minimum-width guard band, shared with the other hull paths. It only
 // engages when RendererConfig/VRMRenderer.outlineMinimumPixels is set.
 float4 guardClip = float4(0.0);
 bool guarded = material.outlineMinPixels > 0.0;
 if (guarded) {
 guardClip = uniforms.projectionMatrix * uniforms.viewMatrix * float4(worldPos, 1.0);
 guarded = applyMToonOutlineGuardBand(guardClip, worldNormal,
                                      material.outlineWidthFactor, widthMask,
                                      uniforms, material);
 }

 // Calculate final position with outline extrusion
 if (guarded) {
 out.worldPosition = worldPos;
 out.position = guardClip;
 } else if (material.outlineMode == 1.0) {
 // World coordinates mode: outlineWidthFactor is in metres.
 worldPos += worldNormal * outlineWidth;
 out.worldPosition = worldPos;
 out.position = uniforms.projectionMatrix * uniforms.viewMatrix * float4(worldPos, 1.0);

 } else if (material.outlineMode == 2.0) {
 // Screen coordinates mode - extrude in screen space
 float4 worldPos4 = uniforms.modelMatrix * float4(basePosition, 1.0);
 out.worldPosition = worldPos4.xyz;

 // Transform to clip space
 float4 clipPos = uniforms.projectionMatrix * uniforms.viewMatrix * worldPos4;

 // Calculate screen-space normal from worldNormal (w = 0) to avoid normalMatrix w-leak
 float3 viewNormal = normalize((uniforms.viewMatrix * float4(worldNormal, 0.0)).xyz);
 float2 screenNormal = normalize(viewNormal.xy);

 // Screen coordinates mode: outlineWidthFactor is a ratio to the
 // screen height, converted to pixels and then to NDC.
 float2 pixelsToNDC = 2.0 / uniforms.viewportSize.xy;
 float2 offsetNDC = screenNormal * (outlineWidth * uniforms.viewportSize.y) * pixelsToNDC;

 // Apply screen-space offset, scaled by clip.w for perspective-correct width
 clipPos.xy += offsetNDC * clipPos.w;
 out.position = clipPos;

 } else {
 // No outline (mode 0)
 float4 worldPos4 = uniforms.modelMatrix * float4(basePosition, 1.0);
 out.worldPosition = worldPos4.xyz;
 out.position = uniforms.projectionMatrix * uniforms.viewMatrix * worldPos4;
 }

 if (material.outlineWidthFactor > 0.0) {
 mtoonSketchHullBoost(out.position, out.worldPosition, worldNormal, widthMask, uniforms);
 }

 out.worldNormal = worldNormal;
 out.viewNormal = float3(normalize((uniforms.viewMatrix * float4(worldNormal, 0.0)).xyz));
 out.texCoord = in.texCoord;
 out.color = in.color;

 // View direction already calculated above for edge attenuation
 out.viewDirection = float3(viewDir);

 return out;
}

// Advanced outline fragment shader
fragment float4 mtoon_outline_fragment([[maybe_unused]] VertexOut in [[stage_in]],
                                constant MToonMaterial& material [[buffer(8)]],
                                constant Uniforms& uniforms [[buffer(1)]]) {
 // Materialization: outlines dissolve with the body — treat the dedicated
 // outline pass like the merged-outline hull (discard-only, no shell/edge).
 MatState mat = mat_resolve(uniforms, in, true);
 if (mat.killed || mat.shell) { discard_fragment(); return float4(0.0); }

 float3 outlineColor = float3(material.outlineColorR, material.outlineColorG, material.outlineColorB);

 // Apply outline lighting mix
 if (material.outlineLightingMixFactor < 1.0) {
 float3 lightInfluence = uniforms.lightColor.xyz * uniforms.ambientColor.xyz;
 outlineColor = mix(outlineColor * lightInfluence, outlineColor, material.outlineLightingMixFactor);
 }

 return float4(mat_sketchOutlineColor(mat, outlineColor), 1.0);
}

// Debug fragment shaders for visualizing individual MToon components
fragment float4 mtoon_debug_nl(VertexOut in [[stage_in]],
                        [[maybe_unused]] constant MToonMaterial& material [[buffer(8)]],
                        constant Uniforms& uniforms [[buffer(1)]]) {
 float3 normal = normalize(in.worldNormal);
 float nl = saturate(dot(normal, -uniforms.lightDirection.xyz));  // Negate for correct convention
 return float4(nl, nl, nl, 1.0);
}

fragment float4 mtoon_debug_ramp(VertexOut in [[stage_in]],
                          constant MToonMaterial& material [[buffer(8)]],
                          constant Uniforms& uniforms [[buffer(1)]],
                          texture2d<float> shadingShiftTexture [[texture(2)]],
                          sampler textureSampler [[sampler(0)]]) {
 float3 normal = normalize(in.worldNormal);
 float nl = saturate(dot(normal, -uniforms.lightDirection.xyz));  // Negate for correct convention

 float shadingShift = material.shadingShiftFactor;
 if (material.hasShadingShiftTexture > 0) {
 float shiftTexValue = shadingShiftTexture.sample(textureSampler, applyUvRows(in.texCoord, material.shadingShiftUvRow0, material.shadingShiftUvRow1)).r;
 shadingShift += (shiftTexValue - 0.5) * material.shadingShiftTextureScale;
 }

 float shading = nl + shadingShift;
 float ramp = linearstep(-1.0 + material.shadingToonyFactor, 1.0 - material.shadingToonyFactor, shading);
 return float4(ramp, ramp, ramp, 1.0);
}

fragment float4 mtoon_debug_rim(VertexOut in [[stage_in]],
                         constant MToonMaterial& material [[buffer(8)]],
                         constant Uniforms& uniforms [[buffer(1)]]) {
 float3 rimColorFactor = float3(material.parametricRimColorR, material.parametricRimColorG, material.parametricRimColorB);
 if (all(rimColorFactor <= 0.0)) {
 return float4(0, 0, 0, 1);
 }

 float3 Nv = float3(in.viewNormal);
 float3 Vv = normalize(float3(in.viewDirection));  // Correct: use vertex shader's viewDirection
 float3 viewDirViewSpace = normalize((uniforms.viewMatrix * float4(Vv, 0.0)).xyz);
 float NdotV = saturate(dot(Nv, viewDirViewSpace));
 float vf = 1.0 - NdotV;
 float rimF = pow(saturate(vf + material.parametricRimLiftFactor),
                  material.parametricRimFresnelPowerFactor);
 return float4(rimF, rimF, rimF, 1.0);
}

fragment float4 mtoon_debug_matcap_uv(VertexOut in [[stage_in]]) {
 float2 matcapUV = calculateMatCapUV(float3(in.viewNormal));
 return float4(matcapUV.x, matcapUV.y, 0.0, 1.0);
}

fragment float4 mtoon_debug_outline_width([[maybe_unused]] VertexOut in [[stage_in]],
                                   constant MToonMaterial& material [[buffer(8)]]) {
 float width = material.outlineWidthFactor * 10.0; // Scale for visibility
 return float4(width, width, width, 1.0);
}
