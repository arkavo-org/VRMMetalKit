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

struct ActiveMorph {
    uint index;
    float weight;
};

struct PackedMorphDelta {
    packed_float3 xyz;
};

// 2.0 Block-sparse morph position accumulation (64 vertices per block).
// `blockMap` is indexed as `morphIdx * blocksPerTarget + (vid >> 6)`.
// `0xFFFFFFFFu` marks an all-zero 64-vertex block so the entire 64-thread
// threadgroup skips global memory fetches uniformly without divergence.
kernel void morph_accumulate_positions_block_sparse(
    device const float3* basePos [[buffer(0)]],
    device const PackedMorphDelta* deltaBlocks [[buffer(1)]],
    constant ActiveMorph* activeSet [[buffer(2)]],
    constant uint& vertexCount [[buffer(3)]],
    constant uint& blocksPerTarget [[buffer(4)]],
    constant uint& activeCount [[buffer(5)]],
    device float3* outPos [[buffer(6)]],
    device const uint* blockMap [[buffer(7)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= vertexCount) return;

    float3 pos = basePos[vid];
    uint blockIdx = vid >> 6;
    uint laneIdx = vid & 63u;

    for (uint k = 0; k < activeCount; ++k) {
        uint morphIdx = activeSet[k].index;
        uint physBlock = blockMap[morphIdx * blocksPerTarget + blockIdx];
        if (physBlock != 0xFFFFFFFFu) {
            float weight = activeSet[k].weight;
            pos += float3(deltaBlocks[(physBlock << 6) + laneIdx].xyz) * weight;
        }
    }

    outPos[vid] = pos;
}

// Vertex-stage counterparts of the two position kernels, run with rasterization
// disabled for RendererConfig.vertexStageDeformation. One draw covers every active morph.
vertex void morph_accumulate_positions_block_sparse_vertex(
    device const float3* basePos [[buffer(0)]],
    device const PackedMorphDelta* deltaBlocks [[buffer(1)]],
    constant ActiveMorph* activeSet [[buffer(2)]],
    constant uint& blocksPerTarget [[buffer(4)]],
    constant uint& activeCount [[buffer(5)]],
    device float3* outPos [[buffer(6)]],
    device const uint* blockMap [[buffer(7)]],
    uint vid [[vertex_id]]
) {
    float3 pos = basePos[vid];
    for (uint k = 0; k < activeCount; ++k) {
        uint physBlock = blockMap[activeSet[k].index * blocksPerTarget + (vid >> 6)];
        if (physBlock != 0xFFFFFFFFu) {
            pos += float3(deltaBlocks[(physBlock << 6) + (vid & 63u)].xyz) * activeSet[k].weight;
        }
    }
    outPos[vid] = pos;
}

vertex void morph_accumulate_positions_vertex(
    device const float3* basePos [[buffer(0)]],
    device const float3* deltaPos [[buffer(1)]],
    constant ActiveMorph* activeSet [[buffer(2)]],
    constant uint& vertexCount [[buffer(3)]],
    constant uint& activeCount [[buffer(5)]],
    device float3* outPos [[buffer(6)]],
    uint vid [[vertex_id]]
) {
    float3 pos = basePos[vid];
    for (uint k = 0; k < activeCount; ++k) {
        pos += deltaPos[activeSet[k].index * vertexCount + vid] * activeSet[k].weight;
    }
    outPos[vid] = pos;
}

// Legacy dense SoA morph position accumulation kernel (retained for custom buffer callers).
kernel void morph_accumulate_positions(
    device const float3* basePos [[buffer(0)]],
    device const float3* deltaPos [[buffer(1)]],
    constant ActiveMorph* activeSet [[buffer(2)]],
    constant uint& vertexCount [[buffer(3)]],
    [[maybe_unused]] constant uint& morphCount [[buffer(4)]],
    constant uint& activeCount [[buffer(5)]],
    device float3* outPos [[buffer(6)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= vertexCount) return;

    float3 pos = basePos[vid];

    for (uint k = 0; k < activeCount; ++k) {
        uint morphIdx = activeSet[k].index;
        float weight = activeSet[k].weight;
        uint deltaIdx = morphIdx * vertexCount + vid;
        pos += deltaPos[deltaIdx] * weight;
    }

    outPos[vid] = pos;
}

kernel void morph_accumulate_normals(
    device const float3* baseNrm [[buffer(0)]],
    device const float3* deltaNrm [[buffer(1)]],
    constant ActiveMorph* activeSet [[buffer(2)]],
    constant uint& vertexCount [[buffer(3)]],
    [[maybe_unused]] constant uint& morphCount [[buffer(4)]],
    constant uint& activeCount [[buffer(5)]],
    device float3* outNrm [[buffer(6)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= vertexCount) return;

    float3 nrm = baseNrm[vid];

    for (uint k = 0; k < activeCount; ++k) {
        uint morphIdx = activeSet[k].index;
        float weight = activeSet[k].weight;
        uint deltaIdx = morphIdx * vertexCount + vid;
        nrm += deltaNrm[deltaIdx] * weight;
    }

    outNrm[vid] = normalize(nrm);
}

kernel void morph_accumulate_combined(
    device const float3* basePos [[buffer(0)]],
    device const float3* baseNrm [[buffer(1)]],
    device const float3* deltaPos [[buffer(2)]],
    device const float3* deltaNrm [[buffer(3)]],
    constant ActiveMorph* activeSet [[buffer(4)]],
    constant uint& vertexCount [[buffer(5)]],
    [[maybe_unused]] constant uint& morphCount [[buffer(6)]],
    constant uint& activeCount [[buffer(7)]],
    device float3* outPos [[buffer(8)]],
    device float3* outNrm [[buffer(9)]],
    uint vid [[thread_position_in_grid]]
) {
    if (vid >= vertexCount) return;

    float3 pos = basePos[vid];
    float3 nrm = baseNrm ? baseNrm[vid] : float3(0, 1, 0);

    for (uint k = 0; k < activeCount; ++k) {
        uint morphIdx = activeSet[k].index;
        float weight = activeSet[k].weight;
        uint deltaIdx = morphIdx * vertexCount + vid;

        pos += deltaPos[deltaIdx] * weight;
        if (deltaNrm) {
            nrm += deltaNrm[deltaIdx] * weight;
        }
    }

    outPos[vid] = pos;
    if (outNrm) {
        outNrm[vid] = normalize(nrm);
    }
}
