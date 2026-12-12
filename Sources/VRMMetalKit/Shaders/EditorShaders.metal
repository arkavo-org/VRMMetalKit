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

#include "MToonShared.h"

// Passes for an editor viewport: surface picking, selection outline and world-space
// overlays. They replay draws the beauty pass already issued (same vertex functions,
// buffers, depth state, cull mode and bias), so they see exactly the displayed geometry.

// MARK: - Coverage

// Keep in sync with `applyTextureTransform` in MToonShader.metal.
static inline float2 editorBaseColorTransform(float2 uv, constant MToonMaterial& material) {
 float c = (material.baseColorTrigValid > 0.5f) ? material.baseColorCos : cos(material.textureTransformRotation);
 float s = (material.baseColorTrigValid > 0.5f) ? material.baseColorSin : sin(material.textureTransformRotation);
 float2 scaled = uv * float2(material.textureTransformScaleX, material.textureTransformScaleY);
 float2 rotated = float2(c * scaled.x + s * scaled.y, -s * scaled.x + c * scaled.y);
 return rotated + float2(material.textureTransformOffsetX, material.textureTransformOffsetY);
}

// Alpha the beauty pass gives this fragment, from the same UV chain as `mtoon_fragment_v2`.
static inline float editorSurfaceAlpha(
    float2 texCoord,
    constant MToonMaterial& material,
    texture2d<half> baseColorTexture,
    texture2d<half> uvAnimationMaskTexture,
    sampler textureSampler
) {
 float2 uv = texCoord;
 if (material.uvOffsetX != 0.0 || material.uvOffsetY != 0.0 || material.uvScale != 1.0) {
     uv = uv * material.uvScale + float2(material.uvOffsetX, material.uvOffsetY);
 }
 if (material.uvAnimationScrollXSpeedFactor != 0.0 ||
     material.uvAnimationScrollYSpeedFactor != 0.0 ||
     material.uvAnimationRotationSpeedFactor != 0.0) {
     float time = material.time;
     if (material.hasUvAnimationMaskTexture > 0) {
         float2 maskUV = applyUvRows(texCoord, material.uvAnimationMaskUvRow0, material.uvAnimationMaskUvRow1);
         time *= uvAnimationMaskTexture.sample(textureSampler, maskUV).b;
     }
     uv = animateUV(uv, material, time);
 }
 float alpha = material.baseColorFactor.w;
 if (material.hasBaseColorTexture > 0) {
     alpha *= float(baseColorTexture.sample(textureSampler, editorBaseColorTransform(uv, material)).a);
 }
 return alpha;
}

// Mirrors `EditorDrawConstants` in VRMDrawRecorder.swift.
struct EditorDrawConstants {
 uint drawID;          // 1-based; 0 means no surface
 uint alphaMode;       // 0 opaque, 1 mask, 2 blend
 uint isOutline;
 uint texel;
 float minimumAlpha;
 uint capacity;
};

// Coverage of this fragment in the beauty image, or -1 when the beauty pass discards it.
static inline float editorCoverage(
    float2 texCoord,
    constant EditorDrawConstants& draw,
    constant MToonMaterial& material,
    texture2d<half> baseColorTexture,
    texture2d<half> uvAnimationMaskTexture,
    sampler textureSampler
) {
 if (draw.isOutline != 0u || draw.alphaMode == 0u) { return 1.0; }
 float alpha = editorSurfaceAlpha(texCoord, material, baseColorTexture, uvAnimationMaskTexture, textureSampler);
 if (draw.alphaMode == 1u) { return alpha < material.alphaCutoff ? -1.0 : 1.0; }
 return saturate(alpha);
}

// MARK: - Picking

struct PickRecord {
 uint4 surface;   // drawID | front-facing bit, primitive, barycentric yz bits
 float4 position; // world position and coverage
 float depth;
};

fragment void editor_pick_depth(
    VertexOut in [[stage_in]],
    constant MToonMaterial& material [[buffer(8)]],
    constant EditorDrawConstants& draw [[buffer(9)]],
    texture2d<half> baseColorTexture [[texture(0)]],
    texture2d<half> uvAnimationMaskTexture [[texture(7)]],
    sampler textureSampler [[sampler(0)]]
) {
 if (editorCoverage(in.texCoord, draw, material, baseColorTexture, uvAnimationMaskTexture, textureSampler) < 0.0) {
     discard_fragment();
 }
}

[[early_fragment_tests]]
fragment void editor_pick_fragment(
    VertexOut in [[stage_in]],
    bool isFrontFace [[front_facing]],
    uint primitiveID [[primitive_id]],
    float3 barycentrics [[barycentric_coord]],
    device atomic_uint& count [[buffer(10)]],
    device PickRecord* records [[buffer(11)]],
    constant MToonMaterial& material [[buffer(8)]],
    constant EditorDrawConstants& draw [[buffer(9)]],
    texture2d<half> baseColorTexture [[texture(0)]],
    texture2d<half> uvAnimationMaskTexture [[texture(7)]],
    sampler textureSampler [[sampler(0)]]
) {
 // Sample the whole quad before selecting a lane so implicit derivatives are valid.
 float coverage = editorCoverage(in.texCoord, draw, material, baseColorTexture, uvAnimationMaskTexture, textureSampler);
 if (coverage < 0.0 || uint(in.position.y) * 2u + uint(in.position.x) != draw.texel) { return; }
 uint index = atomic_fetch_add_explicit(&count, 1u, memory_order_relaxed);
 if (index >= draw.capacity) { return; }
 records[index].surface = uint4(draw.drawID | (isFrontFace ? 0x80000000u : 0u), primitiveID,
                                as_type<uint>(barycentrics.y), as_type<uint>(barycentrics.z));
 records[index].position = float4(in.worldPosition, coverage);
 records[index].depth = in.position.z;
}

// MARK: - Selection outline

fragment float4 editor_mask_fragment(
    VertexOut in [[stage_in]],
    constant MToonMaterial& material [[buffer(8)]],
    constant EditorDrawConstants& draw [[buffer(9)]],
    texture2d<half> baseColorTexture [[texture(0)]],
    texture2d<half> uvAnimationMaskTexture [[texture(7)]],
    sampler textureSampler [[sampler(0)]]
) {
 float coverage = editorCoverage(in.texCoord, draw, material, baseColorTexture, uvAnimationMaskTexture, textureSampler);
 if (coverage < draw.minimumAlpha) { discard_fragment(); }
 return float4(1.0);
}

struct EditorFullscreenOut {
 float4 position [[position]];
};

vertex EditorFullscreenOut editor_fullscreen_vertex(uint vertexID [[vertex_id]]) {
 EditorFullscreenOut out;
 float2 uv = float2(float((vertexID << 1) & 2), float(vertexID & 2));
 out.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
 return out;
}

// Mirrors `EditorOutlineUniforms` in VRMViewportOverlay.swift.
struct EditorOutlineUniforms {
 float4 color;
 float width;
 float padding0;
 float padding1;
 float padding2;
};

fragment float4 editor_selection_fragment(
    EditorFullscreenOut in [[stage_in]],
    constant EditorOutlineUniforms& outline [[buffer(0)]],
    texture2d<float, access::read> mask [[texture(0)]]
) {
 int2 size = int2(int(mask.get_width()), int(mask.get_height()));
 int2 pixel = int2(in.position.xy);
 if (mask.read(uint2(pixel)).r > 0.5) { discard_fragment(); return float4(0.0); }
 int radius = int(ceil(outline.width));
 float nearest = outline.width + 1.0;
 for (int y = -radius; y <= radius; ++y) {
     for (int x = -radius; x <= radius; ++x) {
         int2 p = pixel + int2(x, y);
         if (any(p < int2(0)) || any(p >= size)) { continue; }
         if (mask.read(uint2(p)).r > 0.5) { nearest = min(nearest, length(float2(float(x), float(y)))); }
     }
 }
 float coverage = saturate(outline.width + 0.5 - nearest);
 if (coverage <= 0.0) { discard_fragment(); return float4(0.0); }
 return float4(outline.color.rgb, outline.color.a * coverage);
}

// MARK: - World-space overlays

// Mirrors `EditorOverlayUniforms` in VRMViewportOverlay.swift.
struct EditorOverlayUniforms {
 float4x4 view;
 float4x4 projection;
 float4 viewport;   // xy = size in pixels, z = metres toward the viewer
};

// Mirrors `VRMOverlayGeometry.Segment`.
struct EditorSegment {
 float4 start;   // xyz = world position in metres, w = line width in pixels
 float4 end;     // xyz = world position in metres
 float4 color;
};

// Mirrors `VRMOverlayGeometry.Vertex`.
struct EditorColoredVertex {
 float4 position;
 float4 color;
};

struct EditorColorOut {
 float4 position [[position]];
 float4 color;
};

vertex EditorColorOut editor_segment_vertex(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    constant EditorOverlayUniforms& uniforms [[buffer(0)]],
    device const EditorSegment* segments [[buffer(1)]]
) {
 constexpr float minimumW = 1e-3;
 EditorSegment segment = segments[instanceID];
 float4 a = uniforms.projection * uniforms.view * float4(segment.start.xyz, 1.0);
 float4 b = uniforms.projection * uniforms.view * float4(segment.end.xyz, 1.0);
 EditorColorOut out;
 out.color = segment.color;
 if (a.w < minimumW && b.w < minimumW) {
     out.position = float4(0.0, 0.0, -2.0, 1.0);
     return out;
 }
 if (a.w < minimumW) { a = mix(a, b, (minimumW - a.w) / (b.w - a.w)); }
 if (b.w < minimumW) { b = mix(b, a, (minimumW - b.w) / (a.w - b.w)); }

 float2 direction = (b.xy / b.w - a.xy / a.w) * uniforms.viewport.xy;
 float extent = length(direction);
 direction = extent > 1e-5 ? direction / extent : float2(1.0, 0.0);
 float2 normal = float2(-direction.y, direction.x);

 bool atEnd = vertexID == 1u || vertexID == 2u || vertexID == 4u;
 bool positive = vertexID == 2u || vertexID == 4u || vertexID == 5u;
 float4 clip = atEnd ? b : a;
 float halfWidth = segment.start.w * 0.5;
 float2 offset = normal * (positive ? halfWidth : -halfWidth) + direction * (atEnd ? halfWidth : -halfWidth);
 clip.xy += offset * 2.0 / uniforms.viewport.xy * clip.w;
 out.position = clip;
 return out;
}

vertex EditorColorOut editor_triangle_vertex(
    uint vertexID [[vertex_id]],
    constant EditorOverlayUniforms& uniforms [[buffer(0)]],
    device const EditorColoredVertex* vertices [[buffer(1)]]
) {
 EditorColorOut out;
 float4 view = uniforms.view * float4(vertices[vertexID].position.xyz, 1.0);
 view.z += uniforms.viewport.z;
 out.position = uniforms.projection * view;
 out.color = vertices[vertexID].color;
 return out;
}

fragment float4 editor_color_fragment(EditorColorOut in [[stage_in]]) {
 return in.color;
}
