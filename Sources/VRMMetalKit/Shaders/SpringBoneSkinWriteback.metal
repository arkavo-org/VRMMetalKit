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

#include "SpringBoneTypes.h"

struct SpringChainWritebackDesc {
    uint nodeStart;
    uint nodeCount;
    uint _pad0;
    uint _pad1;
    float4x4 rootParentWorld;
};

struct SpringNodeWritebackInfo {
    uint globalBoneIndex;
    uint skinBindStart;
    uint skinBindCount;
    uint flags;
    float4 initialRotation;
    float4 initialRotInv;
    float3 initialAxis;
    float3 initialAxisNorm;
    float3 translation;
    float3 scale;
};

struct SpringSkinBindEntry {
    uint paletteIndex;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    float4x4 inverseBindMatrix;
};

static inline float4 sbQuatMul(float4 a, float4 b) {
    return float4(
        a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz),
        a.w * b.w - dot(a.xyz, b.xyz)
    );
}

static inline float3 sbQuatRotate(float4 q, float3 v) {
    return v + 2.0f * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

static inline float4 sbQuatFromMatrix(float4x4 m) {
    float3 c0 = m[0].xyz;
    float3 c1 = m[1].xyz;
    float3 c2 = m[2].xyz;
    float l0 = length(c0), l1 = length(c1), l2 = length(c2);
    if (l0 > 1e-6f) c0 /= l0;
    if (l1 > 1e-6f) c1 /= l1;
    if (l2 > 1e-6f) c2 /= l2;

    float tr = c0.x + c1.y + c2.z;
    float4 q;
    if (tr > 0.0f) {
        float s = sqrt(tr + 1.0f) * 2.0f;
        q = float4((c1.z - c2.y) / s, (c2.x - c0.z) / s, (c0.y - c1.x) / s, 0.25f * s);
    } else if (c0.x > c1.y && c0.x > c2.z) {
        float s = sqrt(1.0f + c0.x - c1.y - c2.z) * 2.0f;
        q = float4(0.25f * s, (c1.x + c0.y) / s, (c2.x + c0.z) / s, (c1.z - c2.y) / s);
    } else if (c1.y > c2.z) {
        float s = sqrt(1.0f + c1.y - c0.x - c2.z) * 2.0f;
        q = float4((c1.x + c0.y) / s, 0.25f * s, (c2.y + c1.z) / s, (c2.x - c0.z) / s);
    } else {
        float s = sqrt(1.0f + c2.z - c0.x - c1.y) * 2.0f;
        q = float4((c2.x + c0.z) / s, (c2.y + c1.z) / s, 0.25f * s, (c0.y - c1.x) / s);
    }
    return normalize(q);
}

static inline float4 sbQuatFromTo(float3 fromVec, float3 toVec) {
    float fromLen = length(fromVec);
    float toLen = length(toVec);
    if (fromLen < 0.0001f || toLen < 0.0001f || !isfinite(fromLen) || !isfinite(toLen)) {
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    float3 vFrom = fromVec / fromLen;
    float3 vTo = toVec / toLen;
    float r = dot(vFrom, vTo) + 1.0f;
    float3 axis;
    if (r < 1e-6f) {
        r = 0.0f;
        if (abs(vFrom.x) > abs(vFrom.z)) {
            axis = float3(-vFrom.y, vFrom.x, 0.0f);
        } else {
            axis = float3(0.0f, -vFrom.z, vFrom.y);
        }
    } else {
        axis = cross(vFrom, vTo);
    }
    float4 q = float4(axis, r);
    float qLen = length(q);
    return (qLen > 1e-8f) ? (q / qLen) : float4(0.0f, 0.0f, 0.0f, 1.0f);
}

static inline float4 sbQuatSlerp(float4 q0, float4 q1, float t) {
    float cosHalfTheta = dot(q0, q1);
    float4 endQ = q1;
    if (cosHalfTheta < 0.0f) {
        endQ = -q1;
        cosHalfTheta = -cosHalfTheta;
    }
    if (cosHalfTheta > 0.9995f) {
        return normalize(mix(q0, endQ, t));
    }
    float halfTheta = acos(clamp(cosHalfTheta, -1.0f, 1.0f));
    float sinHalfTheta = sqrt(max(1.0f - cosHalfTheta * cosHalfTheta, 1e-10f));
    float a = sin((1.0f - t) * halfTheta) / sinHalfTheta;
    float b = sin(t * halfTheta) / sinHalfTheta;
    return a * q0 + b * endQ;
}

static inline float4x4 sbMakeTRS(float3 t, float4 q, float3 s) {
    float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
    float xx = q.x * x2, xy = q.x * y2, xz = q.x * z2;
    float yy = q.y * y2, yz = q.y * z2, zz = q.z * z2;
    float wx = q.w * x2, wy = q.w * y2, wz = q.w * z2;

    float3 c0 = float3(1.0f - (yy + zz), xy + wz, xz - wy) * s.x;
    float3 c1 = float3(xy - wz, 1.0f - (xx + zz), yz + wx) * s.y;
    float3 c2 = float3(xz + wy, yz - wx, 1.0f - (xx + yy)) * s.z;
    return float4x4(
        float4(c0, 0.0f),
        float4(c1, 0.0f),
        float4(c2, 0.0f),
        float4(t, 1.0f)
    );
}

// Writes posed SpringBone skinning matrices (`worldMatrix * IBM`) directly into
// `VRMSkinningSystem`'s GPU joint palette in the same command buffer as the XPBD step,
// eliminating 1-frame physics lag (#267) and avoiding CPU readback on render-only frames.
kernel void springBoneWriteSkinningMatrices(
    device const float3* bonePosCurr [[buffer(0)]],
    constant SpringChainWritebackDesc* chains [[buffer(1)]],
    constant SpringNodeWritebackInfo* nodeInfos [[buffer(2)]],
    constant SpringSkinBindEntry* skinBinds [[buffer(3)]],
    constant uint& numChains [[buffer(4)]],
    device float4x4* jointMatrices [[buffer(5)]],
    uint chainIdx [[thread_position_in_grid]]
) {
    if (chainIdx >= numChains) return;

    SpringChainWritebackDesc chain = chains[chainIdx];
    float4x4 parentWorld = chain.rootParentWorld;

    for (uint i = 0; i < chain.nodeCount; ++i) {
        SpringNodeWritebackInfo info = nodeInfos[chain.nodeStart + i];
        float4 finalQuat = info.initialRotation;

        if (i + 1 < chain.nodeCount && (info.flags & 1u) != 0u) {
            SpringNodeWritebackInfo nextInfo = nodeInfos[chain.nodeStart + i + 1];
            float3 currPos = bonePosCurr[info.globalBoneIndex];
            float3 nextPos = bonePosCurr[nextInfo.globalBoneIndex];

            if (all(isfinite(currPos)) && all(isfinite(nextPos))) {
                float3 toNext = nextPos - currPos;
                float dist = length(toNext);
                if (dist >= 0.001f) {
                    float3 targetDir = toNext / dist;
                    float4 parentRot = sbQuatFromMatrix(parentWorld);
                    if (all(isfinite(parentRot))) {
                        float4 parentRotInv = float4(-parentRot.xyz, parentRot.w);
                        float3 targetDirParent = sbQuatRotate(parentRotInv, targetDir);
                        float3 targetDirRest = sbQuatRotate(info.initialRotInv, targetDirParent);
                        float3 targetDirNorm = normalize(targetDirRest);
                        float displacement = length(targetDirNorm - info.initialAxisNorm);
                        float physicsWeight = clamp((displacement - 0.001f) / 0.005f, 0.0f, 1.0f);
                        float dotProd = dot(info.initialAxisNorm, targetDirNorm);

                        if (dotProd <= 0.9998f && physicsWeight >= 0.001f) {
                            float4 swing = sbQuatFromTo(info.initialAxis, targetDirRest);
                            float4 physRot = sbQuatMul(info.initialRotation, swing);
                            float4 candidate = (physicsWeight > 0.999f)
                                ? physRot
                                : sbQuatSlerp(info.initialRotation, physRot, physicsWeight);
                            if (all(isfinite(candidate))) {
                                finalQuat = candidate;
                            }
                        }
                    }
                }
            }
        }

        float4x4 localMat = sbMakeTRS(info.translation, finalQuat, info.scale);
        float4x4 worldMat = parentWorld * localMat;

        for (uint b = 0; b < info.skinBindCount; ++b) {
            SpringSkinBindEntry bind = skinBinds[info.skinBindStart + b];
            float4x4 skinMat = worldMat * bind.inverseBindMatrix;
            if (isfinite(skinMat[0][0]) && isfinite(skinMat[1][1]) &&
                isfinite(skinMat[2][2]) && isfinite(skinMat[3][3])) {
                jointMatrices[bind.paletteIndex] = skinMat;
            }
        }

        parentWorld = worldMat;
    }
}
