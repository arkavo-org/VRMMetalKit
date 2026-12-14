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


#include "SpringBoneTypes.h"

kernel void springBoneDistance(
    device float3* bonePosCurr [[buffer(1)]],
    constant BoneParams* boneParams [[buffer(2)]],
    constant float* restLengths [[buffer(4)]],
    constant SpringBoneParams& globalParams [[buffer(3)]],
    constant float3* bindDirections [[buffer(11)]],
    constant uint* boneChainIndex [[buffer(16)]],
    constant uint* chainSleep [[buffer(17)]],
    device const float3* parentPosCurr [[buffer(19)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= globalParams.numBones) return;
    if (chainSleep[boneChainIndex[id]] != 0) return;

    uint parentIndex = boneParams[id].parentIndex;
    if (parentIndex == 0xFFFFFFFF) return; // Skip root bones

    // The parent's thread moves its own joint in this same dispatch, so read
    // the copy taken before it (#452).
    float3 parentPos = parentPosCurr[parentIndex];
    float3 delta = bonePosCurr[id] - parentPos;
    float currentLength = length(delta);
    float restLength = restLengths[id];

    const float epsilon = 1e-6;
    if (currentLength > epsilon && restLength > epsilon) {
        // HARD DISTANCE CONSTRAINT: Always project to exact rest length
        // Matches three-vrm behavior - no tolerance band that allows compression/stretch
        // This prevents the "tightening" issue where clothes compress to 95% and stick
        float3 direction = delta / currentLength;
        bonePosCurr[id] = parentPos + direction * restLength;
    } else if (restLength > epsilon && currentLength < epsilon) {
        // If bone fully collapsed to parent position, push out along the
        // parent→child direction stored at the parent's slot. bindDirections[N]
        // points from N toward N's child — so for bone `id`, the relevant bind
        // direction lives at bindDirections[parentIndex], not bindDirections[id]
        // (which points toward `id`'s OWN child / grandchild of parent).
        float3 bindDir = bindDirections[parentIndex];
        float bindLen = length(bindDir);
        float3 pushDir = (bindLen > 0.001) ? (bindDir / bindLen) : float3(0, -1, 0);
        bonePosCurr[id] = parentPos + pushDir * restLength;
    }
}

// Post-collision length projection + per-chain travel-limit clamp for PBD mode.
// Dispatched only when at least one chain has an active runtime travel limit.
// Runs root-to-tip per chain so parent adjustments propagate cleanly to children
// while enforcing exact bone length and cone bounds on the final pose.
kernel void springBoneEnforceTravelLimit(
    device float3* bonePosCurr [[buffer(1)]],
    constant float* restLengths [[buffer(4)]],
    constant uint* chainSleep [[buffer(17)]],
    constant TravelLimitChainDesc* chains [[buffer(21)]],
    constant float4* restAxesAndLimits [[buffer(22)]],
    constant uint& numChains [[buffer(23)]],
    uint chainIdx [[thread_position_in_grid]]
) {
    if (chainIdx >= numChains) return;
    if (chainSleep[chainIdx] != 0u) return;

    TravelLimitChainDesc chain = chains[chainIdx];
    if (chain.boneCount < 2u) return;

    bool chainHasLimit = false;
    for (uint j = 1u; j < chain.boneCount; ++j) {
        if (restAxesAndLimits[chain.boneStart + j].w > 1e-4f) {
            chainHasLimit = true;
            break;
        }
    }
    if (!chainHasLimit) return;

    // Axes are in the unbent chain's root-parent frame. Accumulate each
    // solved swing so a downstream cone follows its newly rotated parent.
    float4 orientation = chain.rootParentRotation;

    for (uint j = 1u; j < chain.boneCount; ++j) {
        uint idx = chain.boneStart + j;
        uint parentIdx = idx - 1u;
        float restLength = restLengths[idx];
        if (restLength <= 1e-6f) continue;

        float3 parentPos = bonePosCurr[parentIdx];
        float4 segment = restAxesAndLimits[idx];
        float3 axis = segment.xyz;
        float3 t = 2.0f * cross(orientation.xyz, axis);
        float3 safeBindDir = normalize(axis + orientation.w * t + cross(orientation.xyz, t));

        float3 toBone = bonePosCurr[idx] - parentPos;
        float toLen = length(toBone);
        float3 dir = (toLen > 1e-6f) ? (toBone / toLen) : safeBindDir;

        float limit = segment.w;
        if (limit > 1e-4f) {
            float cosTheta = clamp(dot(dir, safeBindDir), -1.0f, 1.0f);
            float cosLimit = cos(limit);
            if (cosTheta < cosLimit) {
                float3 perp = dir - safeBindDir * cosTheta;
                float perpLen = length(perp);
                if (perpLen > 1e-6f) {
                    float sinLimit = sqrt(max(0.0f, 1.0f - cosLimit * cosLimit));
                    dir = safeBindDir * cosLimit + (perp / perpLen) * sinLimit;
                } else {
                    dir = safeBindDir;
                }
            }
        }

        bonePosCurr[idx] = parentPos + dir * restLength;
        float4 swing = springQuatFromTo(safeBindDir, dir);
        orientation = normalize(springQuatMul(swing, orientation));
    }
}
