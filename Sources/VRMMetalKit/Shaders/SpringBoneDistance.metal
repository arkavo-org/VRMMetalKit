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