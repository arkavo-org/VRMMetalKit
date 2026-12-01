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

// Apply each record's `delta` to every bone in `[boneStart,
// boneStart+boneCount)`, on both bonePosCurr and bonePosPrev. PBD's
// velocity-from-positions invariant requires the same delta on both
// so the apparent velocity is preserved (no phantom inertia from the
// rigid frame shift). One thread per record is sufficient — record
// counts are tiny (typically 1-8 per model) and per-record bone
// loops are short (4-16 joints per chain).
kernel void springBoneApplyCenterDelta(
    device float3* bonePosPrev [[buffer(0)]],
    device float3* bonePosCurr [[buffer(1)]],
    constant CenterDeltaRecord* records [[buffer(13)]],
    constant uint& numRecords [[buffer(14)]],
    constant uint* boneChainIndex [[buffer(16)]],
    constant uint* chainSleep [[buffer(17)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= numRecords) return;
    CenterDeltaRecord r = records[id];
    if (chainSleep[boneChainIndex[r.boneStart]] != 0) return;
    float4x4 d = r.delta;
    for (uint i = r.boneStart; i < r.boneStart + r.boneCount; i++) {
        float4 pc = float4(bonePosCurr[i], 1.0);
        float4 pp = float4(bonePosPrev[i], 1.0);
        pc = d * pc;
        pp = d * pp;
        bonePosCurr[i] = float3(pc.xyz);
        bonePosPrev[i] = float3(pp.xyz);
    }
}
