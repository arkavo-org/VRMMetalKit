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

#ifndef SPRING_BONE_TYPES_H
#define SPRING_BONE_TYPES_H

#include <metal_stdlib>
using namespace metal;

// Canonical 96-byte global parameter payload matching Swift `SpringBoneGlobalParams`.
struct SpringBoneParams {
    float3 gravity;          // offset 0, size 12, padded to 16
    float dtSub;             // offset 16
    float windAmplitude;     // offset 20
    float windFrequency;     // offset 24
    float windPhase;         // offset 28
    float3 windDirection;    // offset 32, size 12, padded to 16
    uint substeps;           // offset 48
    uint numBones;           // offset 52
    uint numSpheres;         // offset 56
    uint numCapsules;        // offset 60
    uint numPlanes;          // offset 64
    uint settlingFrames;     // offset 68
    float dragMultiplier;    // offset 72
    uint _padding1;          // offset 76
    float3 externalVelocity; // offset 80, size 12, padded to 96
};

struct BoneParams {
    float stiffness;
    float drag;
    float radius;
    uint parentIndex;
    float gravityPower;
    uint colliderGroupMask;
    float3 gravityDir;
    float angleLimit;
};

struct SphereCollider {
    float3 center;
    float radius;
    uint groupMask;
    uint inside;
    float responseScale;
};

struct CapsuleCollider {
    float3 p0;
    float3 p1;
    float radius;
    uint groupMask;
    uint inside;
    float responseScale;
};

struct PlaneCollider {
    float3 point;
    float3 normal;
    uint groupMask;
};

struct SpringBoneCollisionAux {
    uint ringLeft;
    uint ringRight;
    float syntheticRadius;
    uint flags;
};

struct CenterDeltaRecord {
    uint boneStart;
    uint boneCount;
    uint _pad0;
    uint _pad1;
    float4x4 delta;
};

static inline float4 springQuatMul(float4 a, float4 b) {
    return float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

static inline float4 springQuatFromTo(float3 vFrom, float3 vTo) {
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

struct TravelLimitChainDesc {
    float4 rootParentRotation;
    uint boneStart;
    uint boneCount;
};

// VRMC_springBone 1.0 reference integration payload types.
// Layouts must match the Swift *GPU mirrors in SpringBoneComputeSystem.swift.
struct ReferenceStepParams {
    float3 externalForce;    // offset 0 (padded to 16)
    float deltaTime;         // offset 16
    uint numChains;          // offset 20
    uint traceEnabled;       // offset 24
    uint numBones;           // offset 28
    float3 wind;
    float dragMultiplier;
};                           // stride 64

struct ReferenceChainDesc {
    uint boneStart;                   // offset 0
    uint boneCount;                   // offset 4
    uint colliderStart;               // offset 8
    uint colliderCount;               // offset 12
    float3 rootLiveTranslation;       // offset 16 (padded to 32)
    float3 rootLiveScale;             // offset 32 (padded to 48)
    uint parentDepBoneIndex;          // offset 48 (0xFFFFFFFF = independent)
    uint enhancedFlags;               // offset 52: bit 0 = syntheticEnabled, bit 1 = hasRingNeighbors
    uint asleep;                      // offset 56
    uint _pad2;                       // offset 60
    float4x4 rootParentWorld;         // offset 64 (64 bytes -> 128)
    float4x4 parentDepRelativePrefix; // offset 128 (64 bytes -> 192)
    float4x4 centerToWorld;           // offset 192 (64 bytes -> 256)
    float4x4 worldToCenter;           // offset 256 (64 bytes -> 320)
    float3 inertia;                   // velocity not represented in skeletal motion
};                                    // stride 336

struct ReferenceJointDesc {
    float4 initialLocalRotation;  // offset 0 (x, y, z, w)
    float3 initialLocalChildPos;  // offset 16 (padded to 32)
    float3 boneAxis;              // offset 32 (padded to 48)
    float3 initialTranslation;    // offset 48 (padded to 64)
    float3 initialScale;          // offset 64 (padded to 80)
    float stiffness;              // offset 80
    float dragForce;              // offset 84
    float hitRadius;              // offset 88
    float gravityPower;           // offset 92
    float3 gravityDir;            // offset 96 (padded to 112)
    float angleLimit;             // offset 112
    uint traceHeaderIndex;        // offset 116
    uint traceTailOffset;         // offset 120
    float maxDisplacement;        // offset 124
    float4x4 initialLocalMatrix;  // offset 128 (64 bytes -> 192)
    float4x4 childRelativePrefix; // offset 192 (64 bytes -> 256)
};                                // stride 256

struct ReferenceCollider {
    float3 p0;               // offset 0 (padded to 16)
    float3 p1;               // offset 16 (padded to 32)
    float radius;            // offset 32
    uint shapeType;          // offset 36: 0=sphere, 1=insideSphere, 2=capsule, 3=insideCapsule, 4=plane
    uint _pad0;              // offset 40
    uint _pad1;              // offset 44
};                           // stride 48

struct ReferenceSegmentTraceHeader {
    float3 headPosition;     // offset 0 (padded to 16)
    float boneLength;        // offset 16
    uint colliderCount;      // offset 20
    uint tailOffset;         // offset 24
    uint _pad0;              // offset 28
};                           // stride 32

struct ReferenceEnhancedParams {
    uint enabled;                // offset 0: 0 = authored-only standard, 1 = VMK enhanced
    uint numSyntheticColliders;  // offset 4
    uint hasPrevColliders;       // offset 8: 1 when prevP0/prevP1 carry previous-frame world positions
    uint numForeignColliders;    // offset 12: discrete neighbors after the synthetic prefix
};                               // stride 16

struct ReferenceSyntheticCollider {
    float3 p0;                   // offset 0 (padded to 16)
    float3 p1;                   // offset 16 (padded to 32)
    float3 prevP0;               // offset 32 (padded to 48)
    float3 prevP1;               // offset 48 (padded to 64)
    float radius;                // offset 64
    uint shapeType;              // offset 68: 0=sphere, 1=insideSphere, 2=capsule, 3=insideCapsule
    float responseScale;         // offset 72
    uint _pad0;                  // offset 76
};                               // stride 80

#endif // SPRING_BONE_TYPES_H
