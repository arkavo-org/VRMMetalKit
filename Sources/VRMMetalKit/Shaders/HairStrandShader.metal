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

#include <metal_stdlib>
using namespace metal;

struct HairGuideControlPoint {
    float4 posAndRadius;   // xyz = bind-space position, w = base strand radius (m)
    uint4 joints;          // skin joint palette indices
    float4 weights;        // normalized skin weights
};

struct HairGuideDescriptor {
    uint firstPoint;
    uint pointCount;
    uint strandsInClump;
    uint seed;
    float4 clumpParams;    // x = clumpRadius, y = curlAmp, z = curlFreq, w = frizzAmp
    float4 colorAndWidth;  // xyz = guide tint multiplier, w = width multiplier
};

struct HairSkinnedGuidePoint {
    float4 worldPosAndRadius; // xyz = skinned world pos, w = radius
    float4 tangentAndT;       // xyz = unit tangent, w = normalized t in [0, 1]
};

struct HairStrandFrameUniforms {
    float4x4 viewMatrix;
    float4x4 projectionMatrix;
    float4x4 viewProjectionMatrix;
    float4x4 shadowViewProjection;
    float4x4 modelMatrix;
    float4 cameraPosAndDensity;     // xyz = camera world pos, w = densityScale
    float4 viewportAndSegments;     // xy = viewport px, z = maxSegments (4..14), w = minPixelWidth
    float4 light0DirAndInt;
    float4 light0ColorAndNorm;
    float4 light1DirAndInt;
    float4 light1ColorAndPad;
    float4 light2DirAndInt;
    float4 light2ColorAndPad;
    float4 ambientAndGI;            // xyz = skyAmbient, w = giEqualization
    float4 groundAmbientAndTexel;   // xyz = groundAmbient, w = shadowTexelSize (0 = off)
    float4 rootColorAndExtent;      // xyz = rootRGB, w = rootExtent
    float4 midColorAndPrimaryStr;   // xyz = midRGB, w = primaryStrength
    float4 tipColorAndStart;        // xyz = tipRGB, w = tipStart
    float4 shadingParams0;          // x = primarySharp, y = primaryShift, z = secStrength, w = secSharp
    float4 shadingParams1;          // x = secShift, y = backlitStrength, z = rootAO, w = selfShadowStrength
    float4 highlightTintAndJitter;  // xyz = highlightTint, w = strandJitter
    float4 skinMeta;                // x = guideCount, y = totalPoints, z = jointCount, w = useDQS
    float4 headCenterAndPad;        // xyz = world-space cranium center for macro lock normals
};

struct HairObjectPayload {
    uint guideIndex;
    uint totalStrands;
    uint segments;
    float widthBoost;
};

struct HairStrandVertexOut {
    float4 position [[position]];
    float3 worldPosition;
    float3 tangent;
    float3 ribbonSide;
    float3 lockNormal;
    float3 strandColor;
    float4 uvAndCoverage; // x = across [-1, 1], y = t [0, 1], z = coverage, w = strandHash [0, 1]
};

struct HairShadowStrandVertexOut {
    float4 position [[position]];
};

// Deterministic hash in [0, 1).
static inline float hairHash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return float(x & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

static inline float3 hairCatmullRom(float3 p0, float3 p1, float3 p2, float3 p3, float u) {
    float u2 = u * u;
    float u3 = u2 * u;
    return 0.5f * ((2.0f * p1)
        + (-p0 + p2) * u
        + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * u2
        + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * u3);
}

static inline float3 hairCatmullRomTangent(float3 p0, float3 p1, float3 p2, float3 p3, float u) {
    float u2 = u * u;
    float3 d = 0.5f * ((-p0 + p2)
        + 2.0f * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * u
        + 3.0f * (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * u2);
    float len = length(d);
    return len > 1e-5f ? (d / len) : float3(0.0f, -1.0f, 0.0f);
}

static inline void hairSampleGuide(
    device const HairSkinnedGuidePoint* pts,
    uint first,
    uint count,
    float t,
    thread float3& outPos,
    thread float3& outTan,
    thread float& outRadius
) {
    float f = clamp(t, 0.0f, 1.0f) * float(count - 1u);
    uint seg = min(uint(floor(f)), count - 2u);
    float u = f - float(seg);
    uint i0 = (seg > 0u) ? (seg - 1u) : 0u;
    uint i1 = seg;
    uint i2 = seg + 1u;
    uint i3 = min(seg + 2u, count - 1u);
    float3 p0 = pts[first + i0].worldPosAndRadius.xyz;
    float3 p1 = pts[first + i1].worldPosAndRadius.xyz;
    float3 p2 = pts[first + i2].worldPosAndRadius.xyz;
    float3 p3 = pts[first + i3].worldPosAndRadius.xyz;
    outPos = hairCatmullRom(p0, p1, p2, p3, u);
    outTan = hairCatmullRomTangent(p0, p1, p2, p3, u);
    outRadius = mix(pts[first + i1].worldPosAndRadius.w, pts[first + i2].worldPosAndRadius.w, u);
}

static inline void hairBishopBasis(float3 tangent, thread float3& outU, thread float3& outV) {
    float3 ref = (abs(tangent.z) < 0.85f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
    outU = normalize(cross(tangent, ref));
    outV = normalize(cross(tangent, outU));
}

// Compute Stage: skins every guide curve control point using live skeleton + SpringBone joint matrices.
kernel void hair_strand_skin_guides(
    device const HairGuideDescriptor* guides [[buffer(0)]],
    device const HairGuideControlPoint* srcPoints [[buffer(1)]],
    device const float4x4* jointMatrices [[buffer(2)]],
    constant HairStrandFrameUniforms& u [[buffer(3)]],
    device HairSkinnedGuidePoint* dstPoints [[buffer(4)]],
    uint guideIdx [[thread_position_in_grid]]
) {
    uint guideCount = uint(u.skinMeta.x + 0.5f);
    if (guideIdx >= guideCount) { return; }

    HairGuideDescriptor desc = guides[guideIdx];
    uint count = desc.pointCount;
    if (count < 2u) { return; }
    uint jointCount = uint(u.skinMeta.z + 0.5f);

    for (uint k = 0u; k < count; ++k) {
        uint idx = desc.firstPoint + k;
        HairGuideControlPoint cp = srcPoints[idx];
        float4 localPos = float4(cp.posAndRadius.xyz, 1.0f);
        float4 worldPos;
        float wSum = cp.weights.x + cp.weights.y + cp.weights.z + cp.weights.w;
        if (jointCount > 0u && wSum > 1e-5f) {
            float4 w = cp.weights / wSum;
            float4x4 m = float4x4(0.0f);
            if (w.x > 0.0f && cp.joints.x < jointCount) { m += jointMatrices[cp.joints.x] * w.x; }
            if (w.y > 0.0f && cp.joints.y < jointCount) { m += jointMatrices[cp.joints.y] * w.y; }
            if (w.z > 0.0f && cp.joints.z < jointCount) { m += jointMatrices[cp.joints.z] * w.z; }
            if (w.w > 0.0f && cp.joints.w < jointCount) { m += jointMatrices[cp.joints.w] * w.w; }
            worldPos = u.modelMatrix * (m * localPos);
        } else {
            worldPos = u.modelMatrix * localPos;
        }
        float t = float(k) / float(count - 1u);
        dstPoints[idx].worldPosAndRadius = float4(worldPos.xyz, cp.posAndRadius.w);
        dstPoints[idx].tangentAndT = float4(0.0f, -1.0f, 0.0f, t);
    }

    for (uint k = 0u; k < count; ++k) {
        uint idx = desc.firstPoint + k;
        uint prevIdx = desc.firstPoint + (k > 0u ? (k - 1u) : 0u);
        uint nextIdx = desc.firstPoint + min(k + 1u, count - 1u);
        float3 d = dstPoints[nextIdx].worldPosAndRadius.xyz - dstPoints[prevIdx].worldPosAndRadius.xyz;
        float len = length(d);
        float3 tan = len > 1e-5f ? (d / len) : float3(0.0f, -1.0f, 0.0f);
        dstPoints[idx].tangentAndT.xyz = tan;
    }
}

// Object Shader: per-guide frustum culling and distance-adaptive LOD strand density dispatch.
[[object]]
void hair_strand_object(
    object_data HairObjectPayload& payload [[payload]],
    mesh_grid_properties mgp,
    device const HairGuideDescriptor* guides [[buffer(0)]],
    device const HairSkinnedGuidePoint* skinnedPoints [[buffer(1)]],
    constant HairStrandFrameUniforms& u [[buffer(2)]],
    uint guideIdx [[threadgroup_position_in_grid]]
) {
    uint guideCount = uint(u.skinMeta.x + 0.5f);
    if (guideIdx >= guideCount) {
        mgp.set_threadgroups_per_grid(uint3(0u, 1u, 1u));
        return;
    }

    HairGuideDescriptor desc = guides[guideIdx];
    if (desc.pointCount < 2u || desc.strandsInClump == 0u || u.cameraPosAndDensity.w <= 0.0f) {
        mgp.set_threadgroups_per_grid(uint3(0u, 1u, 1u));
        return;
    }

    float3 rootPos = skinnedPoints[desc.firstPoint].worldPosAndRadius.xyz;
    float3 midPos = skinnedPoints[desc.firstPoint + (desc.pointCount >> 1)].worldPosAndRadius.xyz;
    float3 tipPos = skinnedPoints[desc.firstPoint + desc.pointCount - 1u].worldPosAndRadius.xyz;
    float3 center = (rootPos + midPos + tipPos) * (1.0f / 3.0f);

    float4 clip = u.viewProjectionMatrix * float4(center, 1.0f);
    float bound = max(length(tipPos - rootPos), 0.15f) + desc.clumpParams.x + 0.15f;
    if (clip.w < -bound) {
        mgp.set_threadgroups_per_grid(uint3(0u, 1u, 1u));
        return;
    }

    float dist = length(center - u.cameraPosAndDensity.xyz);
    float lodDensity = clamp(2.2f / max(dist, 0.75f), 0.25f, 1.0f);
    float scaled = float(desc.strandsInClump) * u.cameraPosAndDensity.w * lodDensity;
    uint totalStrands = clamp(uint(round(scaled)), 1u, 32u);
    uint maxSegs = clamp(uint(u.viewportAndSegments.z + 0.5f), 4u, 14u);
    uint segs = (dist > 3.5f) ? max(4u, maxSegs >> 1) : maxSegs;

    payload.guideIndex = guideIdx;
    payload.totalStrands = totalStrands;
    payload.segments = segs;
    payload.widthBoost = mix(1.0f, 1.35f, saturate((dist - 1.5f) * 0.25f));

    uint meshGroups = (totalStrands + 3u) >> 2;
    mgp.set_threadgroups_per_grid(uint3(meshGroups, 1u, 1u));
}

using HairStrandMesh = metal::mesh<HairStrandVertexOut, void, 128, 128, topology::triangle>;

// Mesh Shader: emits up to 4 camera-facing, sub-pixel antialiased Catmull-Rom hair ribbons
// per mesh threadgroup (64 threads = 4 strands x 16 rings in lockstep without barriers).
[[mesh]]
void hair_strand_mesh(
    HairStrandMesh outMesh,
    object_data const HairObjectPayload& payload [[payload]],
    device const HairGuideDescriptor* guides [[buffer(0)]],
    device const HairSkinnedGuidePoint* skinnedPoints [[buffer(1)]],
    constant HairStrandFrameUniforms& u [[buffer(2)]],
    uint mgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint baseStrand = mgid * 4u;
    uint strandCount = (baseStrand < payload.totalStrands)
        ? min(4u, payload.totalStrands - baseStrand)
        : 0u;
    uint segs = min(payload.segments, 14u);

    if (tid == 0u) {
        outMesh.set_primitive_count(strandCount * segs * 2u);
    }

    uint localStrand = tid >> 4;   // 0..3
    uint ring = tid & 15u;         // 0..15
    if (localStrand >= strandCount || ring > segs) { return; }

    HairGuideDescriptor desc = guides[payload.guideIndex];
    uint globalStrand = baseStrand + localStrand;
    uint hSeed = desc.seed ^ (globalStrand * 0x9e3779b9u + 0x517cc1b7u);

    float h0 = hairHash(hSeed);
    float h1 = hairHash(hSeed + 17u);
    float h2 = hairHash(hSeed + 43u);
    float h3 = hairHash(hSeed + 97u);

    float t = float(ring) / float(segs);
    float3 basePos, baseTan;
    float baseRadius;
    hairSampleGuide(skinnedPoints, desc.firstPoint, desc.pointCount, t, basePos, baseTan, baseRadius);

    float3 basisU, basisV;
    hairBishopBasis(baseTan, basisU, basisV);

    // Coherent polar clump distribution (full crown root -> soft mid-body -> tapered silky lock tip).
    float radialFrac = sqrt(h0);
    float radial = radialFrac * desc.clumpParams.x;
    float angle = h1 * 6.2831853f;
    float clumpProfile = mix(0.86f, 1.0f, smoothstep(0.0f, 0.18f, t))
        * mix(1.0f, 0.14f, smoothstep(0.42f, 1.0f, t));
    float2 diskOffset = float2(cos(angle), sin(angle)) * (radial * clumpProfile);

    // Guide-coherent helical wave so strands within a lock flow together as sleek silk tresses.
    float guidePhase = hairHash(desc.seed) * 6.2831853f;
    float curlPhase = t * desc.clumpParams.z * 6.2831853f + guidePhase + (h2 - 0.5f) * 0.42f;
    float curlEnv = smoothstep(0.14f, 0.70f, t) * (1.0f - 0.15f * t);
    float2 curlOffset = float2(cos(curlPhase), sin(curlPhase)) * (desc.clumpParams.y * curlEnv);
    float flyaway = (h3 > 0.90f ? 1.5f : 0.18f) * desc.clumpParams.w * (t * t);
    float2 frizzOffset = float2(sin(t * 11.0f + h0 * 19.0f), cos(t * 13.0f + h1 * 19.0f)) * flyaway;

    float2 totalOffset = diskOffset + curlOffset + frizzOffset;
    float3 worldPos = basePos + basisU * totalOffset.x + basisV * totalOffset.y;

    // Perturb tangent gently by lock wave derivative so highlights ripple smoothly down waves.
    float curlSlope = desc.clumpParams.y * desc.clumpParams.z * 2.0f * curlEnv;
    float3 strandTan = normalize(baseTan + (-basisU * sin(curlPhase) + basisV * cos(curlPhase)) * curlSlope);

    // Smooth macro lock normal pointing outward from the cranium center, orthogonal to the strand.
    float3 radialOut = worldPos - u.headCenterAndPad.xyz;
    float3 lockN = radialOut - strandTan * dot(radialOut, strandTan);
    float lockLen = length(lockN);
    lockN = (lockLen > 1e-4f) ? (lockN / lockLen) : basisU;

    float3 viewDir = normalize(u.cameraPosAndDensity.xyz - worldPos);
    float3 side = cross(strandTan, viewDir);
    float sideLen = length(side);
    side = (sideLen > 1e-4f) ? (side / sideLen) : basisU;

    float4 centerClip = u.viewProjectionMatrix * float4(worldPos, 1.0f);
    float authoredHalfW = baseRadius * desc.colorAndWidth.w * payload.widthBoost
        * mix(1.05f, 1.0f, smoothstep(0.0f, 0.12f, t))
        * (1.0f - 0.88f * pow(t, 1.85f));

    float projScale = max(u.viewportAndSegments.y * abs(u.projectionMatrix[1][1]), 1.0f);
    float pixelWorld = (2.0f * max(abs(centerClip.w), 0.05f)) / projScale;
    float minHalfW = 0.5f * max(u.viewportAndSegments.w, 1.0f) * pixelWorld;
    float effectiveHalfW = max(authoredHalfW, minHalfW);
    float coverage = saturate(pow(authoredHalfW / max(effectiveHalfW, 1e-6f), 0.72f));

    // Per-strand melanin variation + subtle inner-clump volumetric depth shading.
    float melaninVar = mix(0.88f, 1.10f, h2) * mix(0.80f, 1.06f, radialFrac);
    float3 strandTint = desc.colorAndWidth.xyz * melaninVar;

    uint ringsPerStrand = segs + 1u;
    uint vBase = (localStrand * ringsPerStrand + ring) * 2u;

    for (uint s = 0u; s < 2u; ++s) {
        float across = (s == 0u) ? -1.0f : 1.0f;
        float3 p = worldPos + side * (across * effectiveHalfW);
        HairStrandVertexOut v;
        v.position = u.viewProjectionMatrix * float4(p, 1.0f);
        v.worldPosition = p;
        v.tangent = strandTan;
        v.ribbonSide = side;
        v.lockNormal = lockN;
        v.strandColor = strandTint;
        v.uvAndCoverage = float4(across, t, coverage, h3);
        outMesh.set_vertex(vBase + s, v);
    }

    if (ring < segs) {
        uint triBase = (localStrand * segs + ring) * 6u;
        uint v0 = vBase;
        uint v1 = vBase + 1u;
        uint v2 = vBase + 2u;
        uint v3 = vBase + 3u;
        outMesh.set_index(triBase + 0u, v0);
        outMesh.set_index(triBase + 1u, v2);
        outMesh.set_index(triBase + 2u, v1);
        outMesh.set_index(triBase + 3u, v1);
        outMesh.set_index(triBase + 4u, v2);
        outMesh.set_index(triBase + 5u, v3);
    }
}

// Ultra Strand Fragment Shader: cylindrical strand normal + dual-lobe Marschner/Kajiya-Kay +
// backlit TT glow + 5-tap cross PCF volumetric self-shadowing + smooth antialiased coverage.
fragment float4 hair_strand_fragment(
    HairStrandVertexOut in [[stage_in]],
    constant HairStrandFrameUniforms& u [[buffer(0)]],
    depth2d<float> hairShadowMap [[texture(0)]]
) {
    float across = in.uvAndCoverage.x;
    float t = saturate(in.uvAndCoverage.y);
    float coverage = in.uvAndCoverage.z;
    float strandHash = in.uvAndCoverage.w;

    // Solid silky strand core with smooth anti-aliased edge feathering (avoids MSAA stipple).
    float edgeMask = 1.0f - smoothstep(0.76f, 1.0f, abs(across));
    float alpha = saturate(coverage * edgeMask);
    if (alpha < 0.08f) {
        discard_fragment();
        return float4(0.0f);
    }

    float3 T = normalize(in.tangent);
    float3 side = normalize(in.ribbonSide);
    float3 lockN = normalize(in.lockNormal);
    float3 V = normalize(u.cameraPosAndDensity.xyz - in.worldPosition);

    // Blend smooth macro lock normal with cylindrical micro-strand normal for sweeping silk bands + micro glints.
    float3 faceN = normalize(cross(T, side));
    if (dot(faceN, V) < 0.0f) { faceN = -faceN; }
    float cylZ = sqrt(saturate(1.0f - across * across));
    float3 cylN = normalize(faceN * cylZ + side * (across * 0.65f));
    float3 N = normalize(mix(lockN, cylN, 0.36f));

    // 3-stop root -> mid -> tip pigment + per-strand melanin shimmer.
    float rootExtent = clamp(u.rootColorAndExtent.w, 0.05f, 0.60f);
    float tipStart = clamp(u.tipColorAndStart.w, max(rootExtent + 0.05f, 0.40f), 0.95f);
    float rootMix = 1.0f - smoothstep(0.0f, rootExtent, t);
    float tipMix = smoothstep(tipStart, 1.0f, t);
    float3 albedo = mix(u.midColorAndPrimaryStr.xyz, u.rootColorAndExtent.xyz, rootMix);
    albedo = mix(albedo, u.tipColorAndStart.xyz, tipMix) * in.strandColor;

    // Soft volumetric self-shadowing against the head-local shadow map.
    float shadowOcc = 0.0f;
    float texel = u.groundAmbientAndTexel.w;
    if (texel > 0.0f && u.shadingParams1.w > 0.0f) {
        float4 clip = u.shadowViewProjection * float4(in.worldPosition + lockN * 0.0025f, 1.0f);
        if (clip.w > 1e-5f) {
            float3 ndc = clip.xyz / clip.w;
            float2 suv = float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
            if (suv.x > 0.0f && suv.x < 1.0f && suv.y > 0.0f && suv.y < 1.0f && ndc.z > 0.0f && ndc.z < 1.0f) {
                constexpr sampler sSampler(
                    coord::normalized,
                    address::clamp_to_edge,
                    filter::linear,
                    compare_func::less_equal
                );
                float refD = ndc.z - 0.0035f;
                float r = texel * 2.0f;
                float lit = 0.0f;
                lit += hairShadowMap.sample_compare(sSampler, suv, refD);
                lit += hairShadowMap.sample_compare(sSampler, suv + float2( r,  0.0f), refD);
                lit += hairShadowMap.sample_compare(sSampler, suv + float2(-r,  0.0f), refD);
                lit += hairShadowMap.sample_compare(sSampler, suv + float2(0.0f,  r), refD);
                lit += hairShadowMap.sample_compare(sSampler, suv + float2(0.0f, -r), refD);
                shadowOcc = 1.0f - (lit * 0.2f);
            }
        }
    }

    float jitter = (strandHash - 0.5f) * 0.08f * clamp(u.highlightTintAndJitter.w, 0.0f, 1.0f);
    float3 T1 = normalize(T + N * (u.shadingParams0.y + jitter));
    float3 T2 = normalize(T + N * (u.shadingParams1.x + jitter * 1.20f));

    float pStr = clamp(u.midColorAndPrimaryStr.w, 0.0f, 2.0f);
    float pExp = clamp(u.shadingParams0.x, 1.0f, 128.0f);
    float sStr = clamp(u.shadingParams0.z, 0.0f, 2.0f);
    float sExp = clamp(u.shadingParams0.w, 1.0f, 128.0f);
    float ttStr = clamp(u.shadingParams1.y, 0.0f, 2.0f);

    float luma = dot(max(albedo, float3(0.0f)), float3(0.2126f, 0.7152f, 0.0722f));
    float follow = mix(0.75f, 0.22f, smoothstep(0.02f, 0.35f, luma));
    float3 rTint = mix(float3(1.0f), pow(max(albedo, float3(0.002f)), float3(0.55f)), follow) * u.highlightTintAndJitter.xyz;
    float3 trtTint = saturate(pow(max(albedo, float3(0.002f)), float3(0.78f)) * float3(1.22f, 0.98f, 0.86f));
    float3 ttTint = saturate(pow(max(albedo, float3(0.002f)), float3(0.72f)) * float3(1.30f, 1.04f, 0.85f));

    float3 dirs[3] = { u.light0DirAndInt.xyz, u.light1DirAndInt.xyz, u.light2DirAndInt.xyz };
    float3 cols[3] = { u.light0ColorAndNorm.xyz, u.light1ColorAndPad.xyz, u.light2ColorAndPad.xyz };
    float ints[3] = { u.light0DirAndInt.w, u.light1DirAndInt.w, u.light2DirAndInt.w };
    float totalInt = max(ints[0] + ints[1] + ints[2], 0.001f);
    float normFactor = u.light0ColorAndNorm.w;

    // Rich pigment-saturated multiple-scattering shadow floor (deep dark volume, never grey).
    float selfShadow = saturate(shadowOcc * u.shadingParams1.w);
    float3 deepScatter = pow(max(albedo, float3(0.001f)), float3(1.22f)) * 0.55f;
    float3 litAlbedo = mix(albedo, deepScatter, selfShadow * 0.65f);

    float3 direct = float3(0.0f);
    for (uint k = 0u; k < 3u; ++k) {
        if (ints[k] <= 0.0f) { continue; }
        float3 L = normalize(-dirs[k]);
        float3 lCol = clamp(cols[k], 0.0f, 65500.0f);
        float w = ints[k] / totalInt;

        // Smooth directional hemisphere wrap + Kajiya-Kay cylindrical diffuse.
        float TdotL = dot(T, L);
        float sinTL = sqrt(saturate(1.0f - TdotL * TdotL));
        float lockNdotL = dot(lockN, L);
        float hemi = smoothstep(-0.45f, 0.70f, lockNdotL);
        float wrapDiff = mix(0.24f, 1.0f, hemi * 0.72f + sinTL * 0.28f);
        float3 diffuseTerm = litAlbedo * wrapDiff * (1.0f / M_PI_F);

        float3 halfSum = L + V;
        float halfLen = length(halfSum);
        float3 specTerm = float3(0.0f);
        if (halfLen > 1e-4f) {
            float3 H = halfSum / halfLen;
            float sinTH1 = sqrt(saturate(1.0f - dot(T1, H) * dot(T1, H)));
            float sinTH2 = sqrt(saturate(1.0f - dot(T2, H) * dot(T2, H)));
            float lobeR = smoothstep(0.12f, 0.96f, pow(sinTH1, pExp)) * (pStr * 1.45f);
            float lobeTRT = pow(sinTH2, sExp) * (sStr * 1.15f);
            float specVis = smoothstep(-0.18f, 0.55f, lockNdotL) * sinTL * (1.0f - selfShadow * 0.78f);
            specTerm = (rTint * lobeR + trtTint * lobeTRT) * (specVis * (1.0f / M_PI_F));
        }

        // Backlit transmission (TT lobe) glowing softly along silhouettes without washing tips grey.
        float forward = pow(saturate(dot(V, -L)), 3.2f);
        float rim = pow(saturate(1.0f - abs(dot(lockN, V))), 2.6f);
        float ttEnv = smoothstep(0.15f, 0.72f, t) * (1.0f - 0.35f * smoothstep(0.85f, 1.0f, t));
        float3 ttTerm = ttTint * ((0.14f * rim + 0.65f * forward * rim) * ttEnv * ttStr * (1.0f / M_PI_F));

        direct += (diffuseTerm + specTerm + ttTerm) * (w * normFactor) * lCol;
    }

    float rootAO = 1.0f - clamp(u.shadingParams1.z, 0.0f, 1.0f) * (1.0f - smoothstep(0.0f, 0.32f, t));
    float3 rawGI = mix(u.groundAmbientAndTexel.xyz, u.ambientAndGI.xyz, saturate(0.5f * lockN.y + 0.5f));
    float3 uniformGI = 0.5f * (u.ambientAndGI.xyz + u.groundAmbientAndTexel.xyz);
    float3 gi = mix(rawGI, uniformGI, saturate(u.ambientAndGI.w));
    float3 indirect = gi * litAlbedo * rootAO;

    float3 color = max(direct + indirect, deepScatter * (0.14f * rootAO));
    return float4(saturate(color), alpha);
}

// Shadow-pass Object + Mesh Shaders: projects GPU strands into the 512x512 head shadow map.
[[object]]
void hair_strand_shadow_object(
    object_data HairObjectPayload& payload [[payload]],
    mesh_grid_properties mgp,
    device const HairGuideDescriptor* guides [[buffer(0)]],
    constant HairStrandFrameUniforms& u [[buffer(2)]],
    uint guideIdx [[threadgroup_position_in_grid]]
) {
    uint guideCount = uint(u.skinMeta.x + 0.5f);
    if (guideIdx >= guideCount || u.cameraPosAndDensity.w <= 0.0f) {
        mgp.set_threadgroups_per_grid(uint3(0u, 1u, 1u));
        return;
    }
    HairGuideDescriptor desc = guides[guideIdx];
    if (desc.pointCount < 2u || desc.strandsInClump == 0u) {
        mgp.set_threadgroups_per_grid(uint3(0u, 1u, 1u));
        return;
    }
    uint shadowStrands = clamp(uint(round(float(desc.strandsInClump) * u.cameraPosAndDensity.w * 0.5f)), 1u, 16u);
    payload.guideIndex = guideIdx;
    payload.totalStrands = shadowStrands;
    payload.segments = min(uint(u.viewportAndSegments.z + 0.5f), 8u);
    payload.widthBoost = 1.6f;
    mgp.set_threadgroups_per_grid(uint3((shadowStrands + 3u) >> 2, 1u, 1u));
}

using HairShadowStrandMesh = metal::mesh<HairShadowStrandVertexOut, void, 128, 128, topology::triangle>;

[[mesh]]
void hair_strand_shadow_mesh(
    HairShadowStrandMesh outMesh,
    object_data const HairObjectPayload& payload [[payload]],
    device const HairGuideDescriptor* guides [[buffer(0)]],
    device const HairSkinnedGuidePoint* skinnedPoints [[buffer(1)]],
    constant HairStrandFrameUniforms& u [[buffer(2)]],
    uint mgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint baseStrand = mgid * 4u;
    uint strandCount = (baseStrand < payload.totalStrands)
        ? min(4u, payload.totalStrands - baseStrand)
        : 0u;
    uint segs = min(payload.segments, 8u);

    if (tid == 0u) {
        outMesh.set_primitive_count(strandCount * segs * 2u);
    }

    uint localStrand = tid >> 4;
    uint ring = tid & 15u;
    if (localStrand >= strandCount || ring > segs) { return; }

    HairGuideDescriptor desc = guides[payload.guideIndex];
    uint globalStrand = baseStrand + localStrand;
    uint hSeed = desc.seed ^ (globalStrand * 0x9e3779b9u + 0x517cc1b7u);
    float h0 = hairHash(hSeed);
    float h1 = hairHash(hSeed + 17u);
    float h2 = hairHash(hSeed + 43u);

    float t = float(ring) / float(segs);
    float3 basePos, baseTan;
    float baseRadius;
    hairSampleGuide(skinnedPoints, desc.firstPoint, desc.pointCount, t, basePos, baseTan, baseRadius);

    float3 basisU, basisV;
    hairBishopBasis(baseTan, basisU, basisV);

    float radial = sqrt(h0) * desc.clumpParams.x;
    float angle = h1 * 6.2831853f;
    float clumpProfile = mix(0.86f, 1.0f, smoothstep(0.0f, 0.18f, t))
        * mix(1.0f, 0.14f, smoothstep(0.42f, 1.0f, t));
    float2 diskOffset = float2(cos(angle), sin(angle)) * (radial * clumpProfile);
    float guidePhase = hairHash(desc.seed) * 6.2831853f;
    float curlPhase = t * desc.clumpParams.z * 6.2831853f + guidePhase + (h2 - 0.5f) * 0.42f;
    float curlEnv = smoothstep(0.14f, 0.70f, t) * (1.0f - 0.15f * t);
    float2 curlOffset = float2(cos(curlPhase), sin(curlPhase)) * (desc.clumpParams.y * curlEnv);
    float2 totalOffset = diskOffset + curlOffset;
    float3 worldPos = basePos + basisU * totalOffset.x + basisV * totalOffset.y;

    float3 lightDir = normalize(-u.light0DirAndInt.xyz);
    float3 side = cross(baseTan, lightDir);
    float sideLen = length(side);
    side = (sideLen > 1e-4f) ? (side / sideLen) : basisU;

    float halfW = max(baseRadius * desc.colorAndWidth.w * payload.widthBoost * (1.0f - 0.70f * t * t), 0.0020f);
    uint ringsPerStrand = segs + 1u;
    uint vBase = (localStrand * ringsPerStrand + ring) * 2u;

    for (uint s = 0u; s < 2u; ++s) {
        float across = (s == 0u) ? -1.0f : 1.0f;
        HairShadowStrandVertexOut v;
        v.position = u.shadowViewProjection * float4(worldPos + side * (across * halfW), 1.0f);
        outMesh.set_vertex(vBase + s, v);
    }

    if (ring < segs) {
        uint triBase = (localStrand * segs + ring) * 6u;
        uint v0 = vBase;
        uint v1 = vBase + 1u;
        uint v2 = vBase + 2u;
        uint v3 = vBase + 3u;
        outMesh.set_index(triBase + 0u, v0);
        outMesh.set_index(triBase + 1u, v2);
        outMesh.set_index(triBase + 2u, v1);
        outMesh.set_index(triBase + 3u, v1);
        outMesh.set_index(triBase + 4u, v2);
        outMesh.set_index(triBase + 5u, v3);
    }
}
