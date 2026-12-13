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

static inline float4 refQuatMul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

static inline float4 refQuatFromTo(float3 vFrom, float3 vTo) {
    float r = dot(vFrom, vTo) + 1.0f;
    float4 q;
    if (r < 1e-6f) {
        if (abs(vFrom.x) > abs(vFrom.z)) {
            q = float4(-vFrom.y, vFrom.x, 0.0f, 0.0f);
        } else {
            q = float4(0.0f, -vFrom.z, vFrom.y, 0.0f);
        }
    } else {
        float3 c = cross(vFrom, vTo);
        q = float4(c.x, c.y, c.z, r);
    }
    float len = length(q);
    return (len > 1e-7f) ? (q / len) : float4(0.0f, 0.0f, 0.0f, 1.0f);
}

static inline float4x4 refComposeTRS(float3 t, float4 q, float3 s) {
    float x = q.x;
    float y = q.y;
    float z = q.z;
    float w = q.w;
    float x2 = x + x;
    float y2 = y + y;
    float z2 = z + z;
    float xx = x * x2;
    float xy = x * y2;
    float xz = x * z2;
    float yy = y * y2;
    float yz = y * z2;
    float zz = z * z2;
    float wx = w * x2;
    float wy = w * y2;
    float wz = w * z2;

    float4 c0 = float4((1.0f - (yy + zz)) * s.x, (xy + wz) * s.x, (xz - wy) * s.x, 0.0f);
    float4 c1 = float4((xy - wz) * s.y, (1.0f - (xx + zz)) * s.y, (yz + wx) * s.y, 0.0f);
    float4 c2 = float4((xz + wy) * s.z, (yz - wx) * s.z, (1.0f - (xx + yy)) * s.z, 0.0f);
    float4 c3 = float4(t.x, t.y, t.z, 1.0f);
    return float4x4(c0, c1, c2, c3);
}

static inline float4x4 refInverseAffine(float4x4 m) {
    float3 c0 = m[0].xyz;
    float3 c1 = m[1].xyz;
    float3 c2 = m[2].xyz;
    float3 t  = m[3].xyz;

    float3 r0 = cross(c1, c2);
    float3 r1 = cross(c2, c0);
    float3 r2 = cross(c0, c1);
    float det = dot(c0, r0);
    if (abs(det) < 1e-12f) {
        return float4x4(1.0f);
    }
    float invDet = 1.0f / det;
    float3 invRow0 = r0 * invDet;
    float3 invRow1 = r1 * invDet;
    float3 invRow2 = r2 * invDet;

    float3 invC0 = float3(invRow0.x, invRow1.x, invRow2.x);
    float3 invC1 = float3(invRow0.y, invRow1.y, invRow2.y);
    float3 invC2 = float3(invRow0.z, invRow1.z, invRow2.z);
    float3 invT  = float3(-dot(invRow0, t), -dot(invRow1, t), -dot(invRow2, t));

    return float4x4(
        float4(invC0, 0.0f),
        float4(invC1, 0.0f),
        float4(invC2, 0.0f),
        float4(invT,  1.0f)
    );
}

static inline float3 refProjectTail(float3 tail,
                                    float3 headPos,
                                    float boneLength,
                                    float3 worldAxis,
                                    float angleLimit) {
    float3 toTail = tail - headPos;
    float toLen = length(toTail);
    float3 dir = (toLen > 1e-7f) ? (toTail / toLen) : worldAxis;

    if (angleLimit > 1e-4f) {
        float cosTheta = dot(dir, worldAxis);
        float cosLimit = cos(angleLimit);
        if (cosTheta < cosLimit) {
            float3 perp = dir - worldAxis * cosTheta;
            float perpLen = length(perp);
            if (perpLen > 1e-6f) {
                float sinLimit = sqrt(max(0.0f, 1.0f - cosLimit * cosLimit));
                dir = worldAxis * cosLimit + (perp / perpLen) * sinLimit;
            }
        }
    }

    return headPos + dir * boneLength;
}

static inline void refEvaluateCollider(ReferenceCollider col,
                                       float3 tail,
                                       float hitRadius,
                                       thread float3& outDir,
                                       thread float& outDist) {
    const float eps = 1e-7f;
    if (col.shapeType == 0u) {
        // Outside sphere (VRMC_springBone-1.0)
        float3 delta = tail - col.p0;
        float len = length(delta);
        outDist = len - col.radius - hitRadius;
        outDir = (len > eps) ? (delta / len) : float3(0.0f);
    } else if (col.shapeType == 1u) {
        // Inside sphere (VRMC_springBone_extended_collider)
        float3 delta = col.p0 - tail;
        float len = length(delta);
        outDist = col.radius - hitRadius - len;
        outDir = (len > eps) ? (delta / len) : float3(0.0f);
    } else if (col.shapeType == 2u) {
        // Outside capsule (VRMC_springBone-1.0)
        float3 ab = col.p1 - col.p0;
        float abLenSq = dot(ab, ab);
        float3 delta = tail - col.p0;
        float d = dot(ab, delta);
        if (d <= 0.0f) {
            // Head hemisphere
        } else if (d >= abLenSq) {
            delta -= ab;
        } else {
            delta -= ab * (d / abLenSq);
        }
        float len = length(delta);
        outDist = len - col.radius - hitRadius;
        outDir = (len > eps) ? (delta / len) : float3(0.0f);
    } else if (col.shapeType == 3u) {
        // Inside capsule (VRMC_springBone_extended_collider)
        float3 ab = col.p1 - col.p0;
        float abLenSq = dot(ab, ab);
        float3 delta = tail - col.p0;
        float d = dot(ab, delta);
        if (d <= 0.0f) {
            // Head side
        } else if (d >= abLenSq) {
            delta -= ab;
        } else {
            delta -= ab * (d / abLenSq);
        }
        float3 inward = -delta;
        float len = length(inward);
        outDist = col.radius - hitRadius - len;
        outDir = (len > eps) ? (inward / len) : float3(0.0f);
    } else {
        // Plane (VRMC_springBone_extended_collider)
        outDist = dot(tail - col.p0, col.p1) - hitRadius;
        outDir = col.p1;
    }
}

// Per-chain VRMC_springBone 1.0 reference Verlet integration kernel.
// Chains are ordered by hierarchy dependency level and dispatched one level
// at a time (`levelSlice = (startIndex, count)`). Each thread advances one
// chain strictly from root to tip and records every joint's updated world
// matrix into `jointWorldMatrices` so any nested child chain in a later level
// observes its parent chain's same-frame pose.
kernel void springBoneReferenceStep(
    device float3* bonePosPrev [[buffer(0)]],
    device float3* bonePosCurr [[buffer(1)]],
    device float3* refPrevTail [[buffer(2)]],
    device float3* refCurrTail [[buffer(3)]],
    device float4* outRotations [[buffer(4)]],
    constant ReferenceStepParams& params [[buffer(5)]],
    constant ReferenceChainDesc* chains [[buffer(6)]],
    constant ReferenceJointDesc* joints [[buffer(7)]],
    constant uint* chainColliderIndices [[buffer(8)]],
    constant ReferenceCollider* colliders [[buffer(9)]],
    device ReferenceSegmentTraceHeader* traceHeaders [[buffer(10)]],
    device float3* traceTails [[buffer(11)]],
    device float4x4* jointWorldMatrices [[buffer(12)]],
    constant uint2& levelSlice [[buffer(13)]],
    device float3* outTailSnapshot [[buffer(14)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= levelSlice.y) return;
    uint chainIdx = levelSlice.x + tid;
    if (chainIdx >= params.numChains) return;
    if (params.deltaTime <= 0.0f) return;

    ReferenceChainDesc chain = chains[chainIdx];
    float4x4 parentWorldMatrix = (chain.parentDepBoneIndex != 0xFFFFFFFFu)
        ? (jointWorldMatrices[chain.parentDepBoneIndex] * chain.parentDepRelativePrefix)
        : chain.rootParentWorld;

    if (chain.boneCount < 2u) {
        if (chain.boneCount == 1u) {
            ReferenceJointDesc rootJoint = joints[chain.boneStart];
            float4x4 localInit = refComposeTRS(chain.rootLiveTranslation,
                                               rootJoint.initialLocalRotation,
                                               chain.rootLiveScale);
            float4x4 rootWorld = parentWorldMatrix * localInit;
            float3 rootPos = rootWorld[3].xyz;
            float3 prevRootPos = bonePosCurr[chain.boneStart];
            bonePosPrev[chain.boneStart] = prevRootPos;
            bonePosCurr[chain.boneStart] = rootPos;
            jointWorldMatrices[chain.boneStart] = rootWorld;
            outRotations[chain.boneStart] = rootJoint.initialLocalRotation;
            outTailSnapshot[chain.boneStart] = refPrevTail[chain.boneStart];
            outTailSnapshot[params.numBones + chain.boneStart] = refCurrTail[chain.boneStart];
            outTailSnapshot[2u * params.numBones + chain.boneStart] = prevRootPos;
            outTailSnapshot[3u * params.numBones + chain.boneStart] = rootPos;
        }
        return;
    }

    for (uint j = 0u; j + 1u < chain.boneCount; ++j) {
        uint headIdx = chain.boneStart + j;
        uint tailIdx = headIdx + 1u;
        ReferenceJointDesc joint = joints[headIdx];

        float3 headT = (j == 0u) ? chain.rootLiveTranslation : joint.initialTranslation;
        float3 headS = (j == 0u) ? chain.rootLiveScale : joint.initialScale;
        float4x4 localInit = (j == 0u)
            ? refComposeTRS(headT, joint.initialLocalRotation, headS)
            : joint.initialLocalMatrix;

        float4x4 worldSpaceInitialMatrix = parentWorldMatrix * localInit;
        float3 headWorldPos = worldSpaceInitialMatrix[3].xyz;

        if (j == 0u) {
            float3 prevHeadPos = bonePosCurr[headIdx];
            bonePosPrev[headIdx] = prevHeadPos;
            bonePosCurr[headIdx] = headWorldPos;
            outTailSnapshot[headIdx] = refPrevTail[headIdx];
            outTailSnapshot[params.numBones + headIdx] = refCurrTail[headIdx];
            outTailSnapshot[2u * params.numBones + headIdx] = prevHeadPos;
            outTailSnapshot[3u * params.numBones + headIdx] = headWorldPos;
        }

        float3 restChildWorldPos = (worldSpaceInitialMatrix * float4(joint.initialLocalChildPos, 1.0f)).xyz;
        float boneLength = length(restChildWorldPos - headWorldPos);

        float3 rawAxis = (worldSpaceInitialMatrix * float4(joint.boneAxis, 0.0f)).xyz;
        float rawAxisLen = length(rawAxis);
        float3 worldSpaceBoneAxis = (rawAxisLen > 1e-7f)
            ? (rawAxis / rawAxisLen)
            : float3(0.0f, -1.0f, 0.0f);

        // 1. Center-space Verlet inertia, then convert to world space and add
        //    world-space stiffness and gravity/external forces.
        float3 currTailCenter = refCurrTail[tailIdx];
        float3 prevTailCenter = refPrevTail[tailIdx];
        float3 nextTailCenter = currTailCenter + (currTailCenter - prevTailCenter) * (1.0f - joint.dragForce);
        float3 nextTail = (chain.centerToWorld * float4(nextTailCenter, 1.0f)).xyz;
        nextTail += worldSpaceBoneAxis * (joint.stiffness * params.deltaTime);
        nextTail += (joint.gravityDir * joint.gravityPower + params.externalForce) * params.deltaTime;

        // 2. Length projection before collision.
        nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, joint.angleLimit);

        if (params.traceEnabled != 0u) {
            ReferenceSegmentTraceHeader hdr;
            hdr.headPosition = headWorldPos;
            hdr.boneLength = boneLength;
            hdr.colliderCount = chain.colliderCount;
            hdr.tailOffset = joint.traceTailOffset;
            hdr._pad0 = 0u;
            traceHeaders[joint.traceHeaderIndex] = hdr;
            traceTails[joint.traceTailOffset] = nextTail;
        }

        // 3. Per-collider push + length projection after each colliding collider.
        for (uint ci = 0u; ci < chain.colliderCount; ++ci) {
            uint colIdx = chainColliderIndices[chain.colliderStart + ci];
            ReferenceCollider col = colliders[colIdx];
            float3 dir;
            float dist;
            refEvaluateCollider(col, nextTail, joint.hitRadius, dir, dist);
            if (dist < 0.0f) {
                nextTail = nextTail - dir * dist;
                nextTail = refProjectTail(nextTail, headWorldPos, boneLength, worldSpaceBoneAxis, joint.angleLimit);
            }
            if (params.traceEnabled != 0u) {
                traceTails[joint.traceTailOffset + 1u + ci] = nextTail;
            }
        }

        // 4. Persist center-space tail state, per-frame readback snapshot, and world-space positions.
        float3 newCurrTailCenter = (chain.worldToCenter * float4(nextTail, 1.0f)).xyz;
        float3 prevTailWorld = bonePosCurr[tailIdx];
        refPrevTail[tailIdx] = currTailCenter;
        refCurrTail[tailIdx] = newCurrTailCenter;
        bonePosPrev[tailIdx] = prevTailWorld;
        bonePosCurr[tailIdx] = nextTail;
        outTailSnapshot[tailIdx] = currTailCenter;
        outTailSnapshot[params.numBones + tailIdx] = newCurrTailCenter;
        outTailSnapshot[2u * params.numBones + tailIdx] = prevTailWorld;
        outTailSnapshot[3u * params.numBones + tailIdx] = nextTail;

        // 5. Compute exact head rotation (no deadzone) and propagate parentWorldMatrix.
        float4x4 worldSpaceInitialMatrixInv = refInverseAffine(worldSpaceInitialMatrix);
        float3 localNextTail = (worldSpaceInitialMatrixInv * float4(nextTail, 1.0f)).xyz;
        float localLen = length(localNextTail);
        float4 newRot = joint.initialLocalRotation;
        if (localLen > 1e-7f) {
            float4 swing = refQuatFromTo(joint.boneAxis, localNextTail / localLen);
            newRot = normalize(refQuatMul(joint.initialLocalRotation, swing));
        }
        outRotations[headIdx] = newRot;

        float4x4 headLocalMatrix = refComposeTRS(headT, newRot, headS);
        float4x4 headWorldMatrix = parentWorldMatrix * headLocalMatrix;
        jointWorldMatrices[headIdx] = headWorldMatrix;
        parentWorldMatrix = headWorldMatrix * joint.childRelativePrefix;
    }

    // Record the terminal tail node's updated world matrix and initial rotation so a nested chain
    // rooted at or below the terminal tail joint also sees the same-frame pose.
    uint lastIdx = chain.boneStart + chain.boneCount - 1u;
    jointWorldMatrices[lastIdx] = parentWorldMatrix * joints[lastIdx].initialLocalMatrix;
    outRotations[lastIdx] = joints[lastIdx].initialLocalRotation;
}
