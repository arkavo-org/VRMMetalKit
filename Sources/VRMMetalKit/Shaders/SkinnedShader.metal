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

constant uint kMaxSafeJointIndex = 1023;

// Pre-skinned object-space vertex written once per frame by `skinned_deform_stream`
// and reused across depth prepass, main pass, merged/dedicated outline passes, and stereo views.
struct PreSkinnedVertex {
    packed_float3 position;
    packed_float3 normal;
};

// 64-byte attribute layout matching `VRMAttributeVertex` in `VRMVertexStreams.swift`.
struct AttributeVertexGPU {
    float4 weights;
    float4 color;
    float2 texCoord;
    ushort4 joints;
    packed_float3 normal;
};

static inline float4 dqsQuatFromMatrix(float4x4 m) {
    float3 c0 = normalize(m[0].xyz), c1 = normalize(m[1].xyz), c2 = normalize(m[2].xyz);
    float tr = c0.x + c1.y + c2.z;
    float4 q;
    if (tr > 0.0) {
        float s = sqrt(tr + 1.0) * 2.0;
        q = float4((c1.z - c2.y)/s, (c2.x - c0.z)/s, (c0.y - c1.x)/s, 0.25*s);
    } else if (c0.x > c1.y && c0.x > c2.z) {
        float s = sqrt(1.0 + c0.x - c1.y - c2.z) * 2.0;
        q = float4(0.25*s, (c1.x + c0.y)/s, (c2.x + c0.z)/s, (c1.z - c2.y)/s);
    } else if (c1.y > c2.z) {
        float s = sqrt(1.0 + c1.y - c0.x - c2.z) * 2.0;
        q = float4((c1.x + c0.y)/s, 0.25*s, (c2.y + c1.z)/s, (c2.x - c0.z)/s);
    } else {
        float s = sqrt(1.0 + c2.z - c0.x - c1.y) * 2.0;
        q = float4((c2.x + c0.z)/s, (c2.y + c1.z)/s, 0.25*s, (c0.y - c1.x)/s);
    }
    return normalize(q);
}

static inline float4 dqsQuatMul(float4 a, float4 b) {
    return float4(a.w*b.xyz + b.w*a.xyz + cross(a.xyz, b.xyz),
                  a.w*b.w - dot(a.xyz, b.xyz));
}

static inline float3 dqsQuatRotate(float4 q, float3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

static inline void dqsSkin(float4x4 m0, float4x4 m1, float4x4 m2, float4x4 m3,
                           float4 w, thread float3& pos, thread float3& nrm) {
    float4 q0 = dqsQuatFromMatrix(m0);
    float4 qr = float4(0.0), qd = float4(0.0);
    float4x4 mats[4] = { m0, m1, m2, m3 };
    for (uint i = 0; i < 4; ++i) {
        if (w[i] <= 0.0) { continue; }
        float4 qj = dqsQuatFromMatrix(mats[i]);
        if (dot(qj, q0) < 0.0) { qj = -qj; }
        float4 qdj = 0.5 * dqsQuatMul(float4(mats[i][3].xyz, 0.0), qj);
        qr += w[i] * qj;
        qd += w[i] * qdj;
    }
    float n = length(qr);
    if (n < 1e-8) {
        pos = (m0 * float4(pos, 1.0)).xyz;
        nrm = (m0 * float4(nrm, 0.0)).xyz;
        return;
    }
    qr /= n; qd /= n;
    float3 t = 2.0 * dqsQuatMul(qd, float4(-qr.xyz, qr.w)).xyz;
    pos = dqsQuatRotate(qr, pos) + t;
    nrm = dqsQuatRotate(qr, nrm);
}

struct VertexIn {
    float3 position [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float2 texCoord [[attribute(2)]];
    float4 color [[attribute(3)]];
    ushort4 joints [[attribute(4)]];
    float4 weights [[attribute(5)]];
};

static inline void vrm_skin(float3 basePosition,
                            float3 baseNormal,
                            uint4 joints,
                            float4 weights,
                            device const float4x4* jointMatrices,
                            bool useDQS,
                            thread float4& outPosition,
                            thread float3& outNormal) {
    // Every weight counts: dropping a small one leaves a sum below 1, which pulls
    // the vertex toward the origin.
    float4 normWeights = max(weights, 0.0);
    float weightSum = dot(normWeights, float4(1.0));
    normWeights = (weightSum > 1e-6) ? normWeights / weightSum : float4(1.0, 0.0, 0.0, 0.0);

    uint4 safeJoints = min(joints, uint4(kMaxSafeJointIndex));

    float4 skinnedPosition;
    float3 skinnedNormal;
    if (useDQS) {
        float3 dqPos = basePosition;
        float3 dqNrm = baseNormal;
        dqsSkin(jointMatrices[safeJoints[0]], jointMatrices[safeJoints[1]],
                jointMatrices[safeJoints[2]], jointMatrices[safeJoints[3]],
                normWeights, dqPos, dqNrm);
        skinnedPosition = float4(dqPos, 1.0);
        skinnedNormal = dqNrm;
    } else {
        float4x4 skinMatrix = jointMatrices[safeJoints[0]] * normWeights[0]
                            + jointMatrices[safeJoints[1]] * normWeights[1]
                            + jointMatrices[safeJoints[2]] * normWeights[2]
                            + jointMatrices[safeJoints[3]] * normWeights[3];
        if (skinMatrix[0][0] == 0.0 && skinMatrix[1][1] == 0.0 && skinMatrix[2][2] == 0.0) {
            skinMatrix = jointMatrices[safeJoints[0]];
        }
        skinnedPosition = skinMatrix * float4(basePosition, 1.0);
        skinnedNormal = (skinMatrix * float4(baseNormal, 0.0)).xyz;
    }

    // Detect NaN/Inf or extreme skinned positions and fall back to original.
    bool posHasNaN = any(isnan(skinnedPosition.xyz)) || any(isinf(skinnedPosition.xyz));
    bool posHasExtreme = length(skinnedPosition.xyz) > 50.0;
    bool normalHasNaN = any(isnan(skinnedNormal)) || any(isinf(skinnedNormal));
    if (posHasNaN || posHasExtreme || normalHasNaN) {
        skinnedPosition = float4(basePosition, 1.0);
        skinnedNormal = baseNormal;
    }
    outPosition = skinnedPosition;
    outNormal = normalize(skinnedNormal);
}

// Compute deformation kernel: skins each unique (vertexStream, skin) once per frame into
// `outVertices` so depth prepass, main color, merged/dedicated outline, and stereo views
// fetch pre-skinned positions & normals without repeating LBS/DQS per pass.
static inline PreSkinnedVertex deformSkinnedVertex(
    device const float3* inputPositions,
    device const AttributeVertexGPU* attributes,
    device const float4x4* jointMatrices,
    uint useDQS,
    uint thighCount,
    device const uchar* garmentMask,
    constant float4* thighs,
    uint vid
) {
    AttributeVertexGPU attr = attributes[vid];
    float3 basePos = inputPositions[vid];
    float3 baseNrm = float3(attr.normal);
    uint4 joints = uint4(attr.joints);
    float4 weights = attr.weights;

    float4 skinnedPos;
    float3 skinnedNrm;
    vrm_skin(basePos, baseNrm, joints, weights, jointMatrices, useDQS != 0u, skinnedPos, skinnedNrm);

    // Skin blends can cross a raised thigh even when every spring and chord
    // clears it. Leave a small margin for the flat spans between vertices.
    if (thighCount > 0 && garmentMask[vid]) {
        for (uint i = 0; i < thighCount; ++i) {
            float3 a = thighs[2*i].xyz;
            float3 axis = thighs[2*i+1].xyz - a;
            float radius = thighs[2*i].w * 1.12f;
            float t = saturate(dot(skinnedPos.xyz - a, axis) / max(dot(axis, axis), 1e-8f));
            float3 delta = skinnedPos.xyz - (a + axis * t);
            float d2 = dot(delta, delta);
            if (d2 < radius * radius && d2 > 1e-12f) {
                skinnedPos.xyz += delta * (radius * rsqrt(d2) - 1.0f);
            }
        }
    }

    PreSkinnedVertex outV;
    outV.position = packed_float3(skinnedPos.xyz);
    outV.normal = packed_float3(skinnedNrm);
    return outV;
}

kernel void skinned_deform_stream(
    device const float3* inputPositions [[buffer(0)]],
    device const AttributeVertexGPU* attributes [[buffer(1)]],
    device const float4x4* jointMatrices [[buffer(2)]],
    constant uint& vertexCount [[buffer(3)]],
    constant uint& useDQS [[buffer(4)]],
    device PreSkinnedVertex* outVertices [[buffer(5)]],
    constant uint& thighCount [[buffer(6)]],
    device const uchar* garmentMask [[buffer(7)]],
    constant float4* thighs [[buffer(8)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= vertexCount) return;
    outVertices[vid] = deformSkinnedVertex(inputPositions, attributes, jointMatrices, useDQS,
                                           thighCount, garmentMask, thighs, vid);
}

// Same work with rasterization disabled, for RendererConfig.vertexStageDeformation.
vertex void skinned_deform_stream_vertex(
    device const float3* inputPositions [[buffer(0)]],
    device const AttributeVertexGPU* attributes [[buffer(1)]],
    device const float4x4* jointMatrices [[buffer(2)]],
    constant uint& useDQS [[buffer(4)]],
    device PreSkinnedVertex* outVertices [[buffer(5)]],
    constant uint& thighCount [[buffer(6)]],
    device const uchar* garmentMask [[buffer(7)]],
    constant float4* thighs [[buffer(8)]],
    uint vid [[vertex_id]]
) {
    outVertices[vid] = deformSkinnedVertex(inputPositions, attributes, jointMatrices, useDQS,
                                           thighCount, garmentMask, thighs, vid);
}

struct DepthVertexInSkinned {
    float3  position [[attribute(0)]];
    ushort4 joints   [[attribute(4)]];
    float4  weights  [[attribute(5)]];
};

vertex float4 skinned_mtoon_depth_vertex(DepthVertexInSkinned in [[stage_in]],
                               constant Uniforms& uniforms [[buffer(1)]],
                               device const float4x4* jointMatrices [[buffer(25)]],
                               device const float3* morphedPositions [[buffer(20)]],
                               constant uint& hasMorphed [[buffer(22)]],
                               device const uint8_t* firstPersonHiddenFlags [[buffer(26)]],
                               uint vertexID [[vertex_id]]) {
    float4 skinnedPosition;
    if (hasMorphed == 2u) {
        PreSkinnedVertex pv = ((device const PreSkinnedVertex*)morphedPositions)[vertexID];
        skinnedPosition = float4(float3(pv.position), 1.0);
    } else {
        float3 basePosition = (hasMorphed > 0u) ? float3(morphedPositions[vertexID]) : in.position;
        float3 skinnedNormal;
        vrm_skin(basePosition, float3(0.0, 0.0, 1.0), uint4(in.joints), in.weights,
                 jointMatrices, uniforms.useDualQuaternionSkinning > 0.5,
                 skinnedPosition, skinnedNormal);
    }
    float4 worldPos = uniforms.modelMatrix * skinnedPosition;
    float4 clip = uniforms.projectionMatrix * (uniforms.viewMatrix * worldPos);
    uint8_t hideMask = (uniforms.cameraMode == 1u) ? 0x03u : 0x02u;
    if ((firstPersonHiddenFlags[vertexID] & hideMask) != 0u) {
        clip = float4(0.0, 0.0, -2.0, 0.0);
    }
    return clip;
}

vertex HairShadowVertexOut skinned_hair_shadow_vertex(VertexIn in [[stage_in]],
                               constant HairShadowPassUniforms& shadowUniforms [[buffer(1)]],
                               device const float4x4* jointMatrices [[buffer(25)]],
                               device const float3* morphedPositions [[buffer(20)]],
                               constant uint& hasMorphed [[buffer(22)]],
                               device const uint8_t* firstPersonHiddenFlags [[buffer(26)]],
                               uint vertexID [[vertex_id]]) {
    HairShadowVertexOut out;
    float4 skinnedPosition;
    if (hasMorphed == 2u) {
        PreSkinnedVertex pv = ((device const PreSkinnedVertex*)morphedPositions)[vertexID];
        skinnedPosition = float4(float3(pv.position), 1.0);
    } else {
        float3 basePosition = (hasMorphed > 0u) ? float3(morphedPositions[vertexID]) : in.position;
        float3 skinnedNormal;
        vrm_skin(basePosition, float3(0.0, 0.0, 1.0), uint4(in.joints), in.weights,
                 jointMatrices, shadowUniforms.useDualQuaternionSkinning != 0u,
                 skinnedPosition, skinnedNormal);
    }
    float4 worldPos = shadowUniforms.modelMatrix * skinnedPosition;
    float4 clip = shadowUniforms.shadowViewProjection * worldPos;
    uint8_t hideMask = (shadowUniforms.cameraMode == 1u) ? 0x03u : 0x02u;
    if ((firstPersonHiddenFlags[vertexID] & hideMask) != 0u) {
        clip = float4(0.0, 0.0, -2.0, 0.0);
    }
    out.position = clip;
    out.texCoord = in.texCoord;
    return out;
}

vertex VertexOut skinned_mtoon_vertex(VertexIn in [[stage_in]],
                               constant Uniforms& uniforms [[buffer(1)]],
                               constant MToonMaterial& material [[buffer(8)]],
                               device const float4x4* jointMatrices [[buffer(25)]],
                               device const float3* morphedPositions [[buffer(20)]],
                               constant uint& hasMorphed [[buffer(22)]],
                               device const uint8_t* firstPersonHiddenFlags [[buffer(26)]],
                               texture2d<float> outlineWidthMultiplyTexture [[texture(0)]],
                               texture2d<float> uvAnimationMaskTexture [[texture(1)]],
                               sampler outlineWidthSampler [[sampler(0)]],
                               uint vertexID [[vertex_id]],
                               uint instanceId [[instance_id]]) {
    VertexOut out;
    out.instanceId = instanceId;

    float4 skinnedPosition;
    float3 skinnedNormal;
    if (hasMorphed == 2u) {
        PreSkinnedVertex pv = ((device const PreSkinnedVertex*)morphedPositions)[vertexID];
        skinnedPosition = float4(float3(pv.position), 1.0);
        skinnedNormal = float3(pv.normal);
    } else {
        float3 basePosition = (hasMorphed > 0u) ? float3(morphedPositions[vertexID]) : in.position;
        vrm_skin(basePosition, in.normal, uint4(in.joints), in.weights,
                 jointMatrices, uniforms.useDualQuaternionSkinning > 0.5,
                 skinnedPosition, skinnedNormal);
    }

    float4 worldPos = uniforms.modelMatrix * skinnedPosition;
    out.worldPosition = worldPos.xyz;
    out.worldNormal = normalize((uniforms.normalMatrix * float4(skinnedNormal, 0.0)).xyz);

    float4 viewPosition = uniforms.viewMatrix * worldPos;
    out.position = uniforms.projectionMatrix * viewPosition;

    if (needsViewDirection(material, uniforms)) {
        float3 cameraWorldPos = resolveCameraWorldPosition(uniforms);
        out.viewDirection = float3(normalize(cameraWorldPos - out.worldPosition));
    } else {
        out.viewDirection = float3(0.0, 0.0, 1.0);
    }

    if (needsViewNormal(material, uniforms)) {
        out.viewNormal = float3(normalize((uniforms.viewMatrix * float4(out.worldNormal, 0.0)).xyz));
    } else {
        out.viewNormal = float3(0.0, 0.0, 1.0);
    }

    out.texCoord = in.texCoord;
    out.color = in.color;

    if (instanceId == 1u) {
        applyMToonOutlineExtrusion(out.worldPosition, out.position, out.worldNormal,
                                   out.texCoord, uniforms, material,
                                   outlineWidthMultiplyTexture, uvAnimationMaskTexture, outlineWidthSampler,
                                   material.hasOutlineWidthMultiplyTexture > 0);
    }

    uint8_t hideMask = (uniforms.cameraMode == 1u) ? 0x03u : 0x02u;
    if ((firstPersonHiddenFlags[vertexID] & hideMask) != 0u) {
        out.position = float4(0.0, 0.0, -2.0, 0.0);
    }

    return out;
}

vertex VertexOut skinned_vertex(VertexIn in [[stage_in]],
                         constant Uniforms& uniforms [[buffer(1)]],
                         device const float4x4* jointMatrices [[buffer(25)]],
                         [[maybe_unused]] uint vertexID [[vertex_id]]) {
    VertexOut out;
    out.instanceId = 0;

    float4 skinnedPosition;
    float3 skinnedNormal;
    vrm_skin(in.position, in.normal, uint4(in.joints), in.weights,
             jointMatrices, uniforms.useDualQuaternionSkinning > 0.5,
             skinnedPosition, skinnedNormal);

    float4 worldPos = uniforms.modelMatrix * skinnedPosition;
    out.worldPosition = worldPos.xyz;
    out.worldNormal = normalize((uniforms.normalMatrix * float4(skinnedNormal, 0.0)).xyz);

    float4 viewPosition = uniforms.viewMatrix * worldPos;
    out.position = uniforms.projectionMatrix * viewPosition;

    float3 cameraWorldPos = resolveCameraWorldPosition(uniforms);
    out.viewDirection = float3(normalize(cameraWorldPos - out.worldPosition));
    out.viewNormal = float3(normalize((uniforms.viewMatrix * float4(out.worldNormal, 0.0)).xyz));

    out.texCoord = in.texCoord;
    out.color = in.color;

    return out;
}

vertex VertexOut skinned_mtoon_outline_vertex(VertexIn in [[stage_in]],
                                              constant Uniforms& uniforms [[buffer(1)]],
                                              constant MToonMaterial& material [[buffer(8)]],
                                              device const float4x4* jointMatrices [[buffer(25)]],
                                              device const float3* morphedPositions [[buffer(20)]],
                                              constant uint& hasMorphed [[buffer(22)]],
                                              device const uint8_t* firstPersonHiddenFlags [[buffer(26)]],
                                              texture2d<float> outlineWidthMultiplyTexture [[texture(0)]],
                                              texture2d<float> uvAnimationMaskTexture [[texture(1)]],
                                              sampler outlineWidthSampler [[sampler(0)]],
                                              uint vertexID [[vertex_id]]) {
    VertexOut out;
    out.instanceId = 0;

    float4 skinnedPosition;
    float3 skinnedNormal;
    if (hasMorphed == 2u) {
        PreSkinnedVertex pv = ((device const PreSkinnedVertex*)morphedPositions)[vertexID];
        skinnedPosition = float4(float3(pv.position), 1.0);
        skinnedNormal = float3(pv.normal);
    } else {
        float3 basePosition = (hasMorphed > 0u) ? float3(morphedPositions[vertexID]) : in.position;
        vrm_skin(basePosition, in.normal, uint4(in.joints), in.weights,
                 jointMatrices, uniforms.useDualQuaternionSkinning > 0.5,
                 skinnedPosition, skinnedNormal);
    }

    float4 worldPos = uniforms.modelMatrix * skinnedPosition;
    float3 worldNormal = normalize((uniforms.normalMatrix * float4(skinnedNormal, 0.0)).xyz);
    float3 cameraWorldPos = resolveCameraWorldPosition(uniforms);

    out.worldPosition = worldPos.xyz;
    out.worldNormal = worldNormal;
    out.position = uniforms.projectionMatrix * (uniforms.viewMatrix * worldPos);
    out.texCoord = in.texCoord;
    out.color = in.color;

    // The dedicated skinned hull draws back faces of double-sided cloth.
    // At a fold the winding can flip while the blended normals still point
    // at the camera. In orthographic projection we can reflect the depth
    // component behind the surface without changing the projected silhouette.
    // Perspective extrusion depends on depth, so keep its authored direction.
    float3 hullNormal = worldNormal;
    if (material.outlineMode == 1.0 && uniforms.projectionMatrix[3][3] == 1.0) {
        float3 towardEye = normalize(transpose(uniforms.viewMatrix)[2].xyz);
        hullNormal -= 2.0 * max(dot(worldNormal, towardEye), 0.0) * towardEye;
    }
    applyMToonOutlineExtrusion(out.worldPosition, out.position, hullNormal,
                               out.texCoord, uniforms, material,
                               outlineWidthMultiplyTexture, uvAnimationMaskTexture, outlineWidthSampler,
                               material.hasOutlineWidthMultiplyTexture > 0);

    out.viewDirection = float3(normalize(cameraWorldPos - out.worldPosition));
    out.viewNormal = float3(normalize((uniforms.viewMatrix * float4(out.worldNormal, 0.0)).xyz));

    uint8_t hideMask = (uniforms.cameraMode == 1u) ? 0x03u : 0x02u;
    if ((firstPersonHiddenFlags[vertexID] & hideMask) != 0u) {
        out.position = float4(0.0, 0.0, -2.0, 0.0);
    }

    return out;
}
