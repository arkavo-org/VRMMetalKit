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

#endif // SPRING_BONE_TYPES_H
