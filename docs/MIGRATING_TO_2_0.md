# Migrating to VRMMetalKit 2.0

This guide covers everything that changes between **1.2.x** and **2.0**: API breaks, behaviour that changes without a compile error, and APIs removed with no replacement. If you are on 1.3.x or 1.4.0, the items marked **[1.3/1.4]** describe a different delta for you than for 1.2.x users; everything else applies to both. If you are on a 2.0 beta, read [Changes since 2.0.0-beta.4](#changes-since-200-beta4) first.

2.0 changes default rendering on purpose in a few places (spec-driven material order, MToon fixes, VRM 0.x thumbs); [Default behaviour changes](#default-behaviour-changes) lists them all. The performance work in the final release follows one rule: **it must not change default output.** Lossy or approximate trade-offs are opt-in, and the golden render tests stay byte-identical to the previous 2.0 beta. The one exception is item 2 in that list.

## Quick checklist

Most projects hit only these:

| 1.x | 2.0 |
|---|---|
| `renderer.config.strict = .warn` | `renderer.strict = .warn` (`config` is immutable; see [Rendering](#rendering)) |
| `renderer.config.enableX = true` after init | `VRMRenderer(device:config: RendererConfig(enableX: true))` |
| `renderer.outlineWidth = w` | `renderer.outlineScale = w / 0.02` |
| `renderer.drawOffscreenHeadless(...)` | `renderer.drawOffscreen(...)` |
| `material.alphaMode == "BLEND"` | `material.alphaMode == .blend` |
| `mtoon.matcapTexture = 3` | `mtoon.matcapTexture = model.textures[3]` |
| `model.nodes.append(node)` | `try model.edit { try $0.addNode(node, parentIndex: 0) }` |
| `model.gltf.nodes` | load with `VRMLoadingOptions(retainGLTFDocument: true)`, then `model.gltf?.nodes` |
| `SphereCollider(..., groupIndex: 3)` | `SphereCollider(..., groupMask: 1 << 3)` |
| `func evaluate() -> LayerOutput` in a custom `AnimationLayer` | `func evaluate(into output: inout LayerOutput)` |
| `skinningSystem.updateJointMatrices(for: skin, skinIndex: i)` | `skinningSystem.updateJointMatrices(for: skin)` |
| `VRMModel.load(from:device:options:limits:)` **[1.3/1.4]** | `VRMModel.load(from:device:options: VRMLoadingOptions(limits:))` |
| `vertex.joints` stored as `SIMD4<UInt32>` in `VRMAttributeVertex` | still readable as `joints`; stored as `jointIndices: SIMD4<UInt16>` |

## Loading

- **`VRMModel.gltf` is optional and `nil` after load** unless you pass `VRMLoadingOptions(retainGLTFDocument: true)`. The parsed AST is freed once resources exist.
  ```swift
  let model = try await VRMModel.load(from: url, device: device,
                                      options: VRMLoadingOptions(retainGLTFDocument: true))
  let nodeCount = model.gltf?.nodes?.count
  ```
- **`VRMModel.load` overloads are unified.** All three (`URL`, `Data`, and the new `load(document:binaryData:filePath:baseURL:device:options:)`) take a non-optional `options: VRMLoadingOptions = .default`. **[1.3/1.4]** The `limits:` parameter is gone; pass `VRMLoadingOptions(limits:)`. Passing `options: nil` no longer compiles.
- **Loads run off the caller's actor.** `VRMModel.load(...)` and `VRMCosmeticAsset.load(...)` are `@concurrent`; `await` them as before, but they no longer execute on `@MainActor`.
- **`VRMLoadingOptions`** gained `limits`, `preloadedTextures`, `retainCPUMorphDeltas` and `retainGLTFDocument`, all defaulted. Labelled calls compile unchanged.
- **Loader quotas are enforced by default** (`VRMLoaderLimits.default`; presets `.permissive`, `.strict`). Exceeding a quota throws `VRMError.limitExceeded` / `GLTFError.limitExceeded`. Defaults: 10,000,000 accessor elements, 256 MiB of buffers, 4,096 animation samplers, 100,000 keyframes per sampler, 1,024 spring bones, 256 custom expressions.
- **`VRMLoadingOptimization`:** the no-op bits `.skipSecondaryUVs`, `.parallelTextureDecoding` and `.lazyTextureLoading` are removed. `.default` is now `[.skipVerboseLogging, .parallelTextureLoading, .parallelMeshLoading]`. Corrupt images throw `GLTFError.invalidImageData` instead of leaving an empty slot.
- **Textures that point at the same image share one `MTLTexture`** when their color space, mip policy and alpha handling match (`TextureLoader.deduplicationKey(forTextureAt:sRGB:in:)`). VRoid models that bind one image as both base color and MToon shade load it once. Both the parallel and the sequential loader do this.
- **`.aggressiveTextureCompression` stays BC7-only.** Devices that cannot sample BC (most iPhones and iPads) keep RGBA8, as in 1.x. Single-level textures are now BC7-encoded straight from the decoded bytes, without an intermediate RGBA8 texture.
- **CPU morph deltas are dropped after GPU upload** (`retainCPUMorphDeltas` defaults to `false`). `morphTargets[i].positionDeltas` is `nil` on GPU loads; use `primitive.morphPositionDelta(targetIndex:vertexIndex:)`, which reads the GPU buffer when CPU deltas are gone.
- **Signatures that gained defaulted parameters** (labelled calls compile; function references to the old signature do not): `VRMExtensionParser.parseVRMExtension(_:document:filePath:limits:)`, `VRMModel.initializeSpringBoneGPUSystem(device:augmentColliders:limits:)`, `VRMAnimationLoader.loadVRMA(from:model:limits:stripRuntimeOwnedTracks:rejectEmptyAnimation:)`, `AnimationLibrary.loadClip(...)`.
- **`VRM0MaterialProperty.toMToonMaterial()` is now `toMToonMaterial(textures:)`.** Pass the model's textures, or texture slots resolve to `nil`.
- **New error cases** break exhaustive `switch`es: `VRMError.limitExceeded`, `.emptyAnimation`, `.unsupportedSkinnedAttachment`, `.anchorBoneNotFound`, `.colliderGroupLimitExceeded`, `.invalidEdit`; `GLTFError.limitExceeded`.

## Scene types

- **Core classes are `final`:** `VRMModel`, `VRMNode`, `VRMMesh`, `VRMPrimitive`, `VRMSkin`, `VRMTexture`, `VRMMaterial`, `VRMHumanoid`, `VRMFirstPerson`, `VRMLookAt`, `VRMExpressions`, `VRMExpressionController`, `VRMExpressionMixer`, `VRMLookAtController`, `VRMMorphTargetSystem`, `VRMSkinningSystem`, `AnimationLayerCompositor`, the built-in animation layers, `VRMExtensionParser`, `StrictValidator`, `PerformanceTracker`, `CharacterPrioritySystem`, `SpriteCacheSystem`, and in GLTFCore `GLTFParser`, `BufferLoader`, `GLTFDocumentBuilder`, `TextureLoader`. Replace subclassing with composition.
- **`VRMModel`'s structural arrays are read-only** (`nodes`, `meshes`, `materials`, `textures`, `skins` are `public internal(set)`). Edit through `model.edit { editor in ... }` (`VRMModelEditor`: `addNode`, `addMesh`, `addMaterial`, `addTexture`, `addSkin`, `replaceTexture`, `updatePositions`, `updateVertices`, `updateNodeBindPose`, `updateSkinInverseBindMatrices`, `replaceSpringBone`, `mutateMaterial(at:_:)`, `setTint`, `setNodeHidden`, `setPrimitiveHidden`). Build a model without a glTF document with `VRMModel.make(...)`.
- **`VRMNode`:** `localRotation` is removed (set `rotation`, then call `updateLocalMatrix()`). `localMatrix` and `worldMatrix` are read-only outside the module: set `translation`/`rotation`/`scale` and call `updateLocalMatrix()` / `updateWorldTransform()`. `normalMatrix` is computed lazily.
- **`VRMPrimitive` GPU buffers are read-only** (`public internal(set)`). Upload indices with `uploadIndices(_:device:)` (`[UInt16]` or `[UInt32]`).
- **`VRMPrimitive` morph buffers:**
  - Removed: `morphPositionBuffers`, `morphNormalBuffers`, `morphTangentBuffers` (never read by a shader), and `morphNormalsSoA` / `baseNormalsBuffer` (morph normals were never applied; shading uses base normals, as in 1.x).
  - `morphPositionsSoA` now holds **64-vertex block-sparse** deltas: only blocks with a non-zero delta are stored, as packed 12-byte deltas, with a per-(target, block) map. Read single deltas with `morphPositionDelta(targetIndex:vertexIndex:)`; do not index the buffer as a dense `[target][vertex]` array.
  - `basePositionsBuffer` is now an alias of `vertexBuffer` (it used to be an identical copy).
  - Primitives of one mesh that share all vertex and morph accessors (VRoid's split face and body meshes) now share one set of vertex, attribute and morph buffers. Each keeps its own index buffer and material.
- **`VRMAttributeVertex` is 64 bytes, down from 80, and still lossless.** Stored fields are `weights: SIMD4<Float>`, `color: SIMD4<Float>`, `texCoord: SIMD2<Float>`, `jointIndices: SIMD4<UInt16>` and `packedNormal: VRMPackedFloat3`. `normal` (`SIMD3<Float>`) and `joints` (`SIMD4<UInt32>`) remain as computed properties, and the `init(normal:texCoord:color:joints:weights:)` initializer is unchanged. Joint indices above 65,535 clamp; glTF cannot author them (`JOINTS_0` is `UNSIGNED_BYTE` or `UNSIGNED_SHORT`). Code that reads attribute buffers directly, or mirrors the layout in its own shader, must use the new offsets:

  | Offset | Field | Metal vertex format |
  |---:|---|---|
  | 0 | `weights` | `.float4` |
  | 16 | `color` | `.float4` |
  | 32 | `texCoord` | `.float2` |
  | 40 | `jointIndices` | `.ushort4` |
  | 48 | `packedNormal` | `.float3` |

- **`VRMSkinningSystem` is keyed by skin object:** `updateJointMatrices(for:)`, `markSkinUpdated(for:)`, `markSkinDirty(for:)`, `clearSkinDirty(for:)`, `isSkinDirty(for:)`, `verifySkinFreshness(for:frameNumber:)`, `validateJointMatricesGPU(for:expectNonIdentity:)` replace the `skinIndex:` variants.
- **`VRMMorphTargetSystem` is keyed by primitive:** `getOrCreateMorphedPositionBuffer(for:vertexCount:frameSlot:)` replaces `getOrCreateMorphedPositionBuffer(primitiveID:vertexCount:)`. Outputs are triple-buffered per frame slot. The dense `applyMorphsCompute(...)` overloads are now internal; the renderer uses `applyMorphsBlockSparseCompute(...)`.
- **`MorphTargetShader` and `SkinnedShader` classes are removed** (dead embedded MSL; the real shaders ship in the bundled `.metallib`).
- **`VRMHumanoidBone`** gained `ordinal` (its index in `allCases`) and `boneCount`, and `VRMHumanoidBone(vrm0Name:)` / `vrm0Name` for VRM 0.x names.
- **Sendable:** many value types are now `Sendable` (`VRMSpecVersion`, `VRMMeta`, `VRMExpression`, the SpringBone and collider types, `VRMVertex`, `VRMPositionVertex`, `VRMAttributeVertex`, `MToonMaterialUniforms`, `RendererConfig`, `ResourceIndices`, and others). `VRMTexture` and `VRMShadingShiftTexture` are not.

## Rendering

- **`VRMRenderer.config` is immutable** (`public let`). Runtime knobs moved onto the renderer, seeded from `config` at init: `strict`, `renderFilter`, `drawUntil`, `drawOnlyIndex`, `testIdentityPalette`, `depthBiasScale`, `hairHighlight`, `contactShadowOpacity`, `contactShadowScale`, `ssaoStrength`. Everything else (`sampleCount`, `colorPixelFormat`, `enableContactShadows`, `enableSSAO`, `enableMaterialization`, `enableMaterialFinish`, `enableDepthPrepass`, `dualQuaternionSkinning`, `synchronousSpringBone`, `legacyMaterialHeuristics`, …) is set through `RendererConfig` at init.
  ```swift
  // 1.x
  renderer.config.strict = .warn
  renderer.config.enableContactShadows = true
  // 2.0
  let renderer = VRMRenderer(device: device, config: RendererConfig(enableContactShadows: true))
  renderer.strict = .warn
  ```
- **`RendererConfig.init`** gained `enableMetalValidation`, `checkCommandBufferErrors`, `minDrawCallsPerFrame`, `maxFrameLuma`, `enableDepthPrepass`, `enablePipelineArchive`, `pipelineArchiveDirectory`, `enableMaterialization` and `legacyMaterialHeuristics`, all defaulted.
- **Removed from `VRMRenderer`:** `outlineWidth` (use `outlineScale = oldOutlineWidth / 0.02`), `drawOffscreenHeadless` (use `drawOffscreen`; same parameters, callable from any one thread), `disableAutoMaterialOverrides` (inverse of `RendererConfig.legacyMaterialHeuristics`), `animationState` and `disableLegacyAnimation` (use `AnimationPlayer` / `AnimationLayerCompositor`), and the no-op `resetSpringBone()`.
- **`ResourceIndices.skinDataBuffer` is removed.** New constants: `occlusionTexture = 8`, `finishMapTexture = 9`.
- **`MToonMaterialUniforms` is 592 bytes** (`MetalSizeConstants.mtoonMaterialSize`). Shaders that mirror the struct must be updated.
- **The renderer's MSAA color texture is memoryless on Apple GPUs** (it falls back to private storage on Intel Macs and simulators). A pass built from `getMultisampleRenderPassDescriptor()` must keep its `.multisampleResolve` store action; a separate resolve pass cannot read the samples.
- **Skinning runs once per frame in a compute pass.** Skinned vertices (with morphs applied) are written to a per-frame buffer, and the depth prepass, color pass, outlines and every stereo view read it instead of re-skinning in each vertex stage. Nothing to change in your code; see [Default behaviour changes](#default-behaviour-changes) for the edge-pixel difference this causes.
- **New: `VRMRenderer.drawComposite(renderers:to:depth:commandBuffer:renderPassDescriptor:)`** draws several avatars in one compute pass plus one render pass. Like `drawOffscreen`, it takes attachments and load/store actions from your descriptor unchanged.
- **`CrowdFrameStepper.drawComposite`** now renders every avatar in that single pass (1.x used one pass per avatar with `.load`/`.store` between them). It still clears, resolves color into the descriptor's resolve texture when one is set, and discards depth. Avatars are drawn far to near.

## Multiple avatars of one VRM (new)

`VRMAsset` loads a VRM once; each `VRMInstance` is an avatar that shares the asset's textures and its vertex, index and morph-delta buffers, and owns its pose, expressions, gaze and SpringBone state. `VRMRenderEngine` draws a set of instances into one render pass.

```swift
let asset = try await VRMAsset.load(from: url, device: device)
let engine = VRMRenderEngine(device: device)
let dancers = try (0..<4).map { _ in try asset.makeInstance() }

for (i, dancer) in dancers.enumerated() {
    // Place and animate instances exactly like a 1.x VRMModel.
    let model = dancer.runtimeModel
    for root in model.nodes where root.parent == nil {
        root.translation.x += Float(i) * 1.2
    }
    model.updateNodeTransforms()
}

// Per frame, with a render pass descriptor you configured (clear, store/resolve):
engine.encodeFrame(instances: dancers, to: colorTexture, depth: depthTexture,
                   viewMatrix: view, projectionMatrix: projection,
                   commandBuffer: commandBuffer, renderPassDescriptor: passDescriptor)
```

What an instance costs: its own nodes, skins, materials and controllers, plus one `VRMRenderer` with per-frame joint palettes, morph outputs, pre-skinned vertices (about 1.4–2.4 MiB for VRoid-sized avatars) and SpringBone buffers. What it saves: the textures and mesh buffers, which dominate an avatar's memory (see [Performance](#performance)).

Treat the asset as read-only once instances exist: an edit to it (for example `VRMPrimitive.sanitizeJoints`, or editing the template model) is seen by every instance that shares the edited buffer. For stereo (visionOS) rendering of a single avatar, use `engine.renderer(for: instance).encodeCompositorViews(commandBuffer:views:)`. Multi-avatar stereo is not part of 2.0.

## Materials and MToon

- **`VRMMToonMaterial` is a `final class`,** so copies alias. Use `clone(remapTexture:)` for an independent copy; `var m = material.mtoon; m.x = …` now mutates the shared material.
- **MToon texture slots hold `VRMTexture?`, not indices:** `shadeMultiplyTexture`, `matcapTexture`, `rimMultiplyTexture`, `outlineWidthMultiplyTexture`, `uvAnimationMaskTexture`. `VRMShadingShiftTexture(index:texCoord:scale:)` becomes `VRMShadingShiftTexture(texture:texCoord:scale:)`.
- **`VRMMaterial.alphaMode` is `VRMAlphaMode`** (`.opaque`, `.mask`, `.blend`; `rawValue` is the glTF string). The same change applies to `pipelineCategory(alphaMode:transparentWithZWrite:)` and the renderer's alpha-mode helpers.
- **`VRMMaterial.zWriteEnabled` and `blendMode` are removed.** The VRM 0.x `_ZWrite`/`_BlendMode` inference happens at load and surfaces as `transparentWithZWrite`.

## Animation

- **Custom `AnimationLayer`s implement `evaluate(into output: inout LayerOutput)`.** The compositor resets `output` before each layer (empty, `.blend(1.0)`), so set `output.blendMode` if you need another mode. Callers can still use `evaluate() -> LayerOutput`.
  ```swift
  func evaluate(into output: inout LayerOutput) {
      output.bones[.head] = headTransform
  }
  ```
- **`LayerOutput`** gained `presetWeights` and `reset(blendMode:)`; `AnimationLayerCompositor` gained `getCompositedPresetMorphs()`.
- **VRMA hygiene (additive):** `AnimationClip.stripRuntimeOwnedTracks(for:)`, `isEmpty`, `diagnostics`.

## SpringBone

- **The deprecated `groupIndex` collider API is removed.** Use `groupMask` (bit *i* = group *i*); every `groupMask:` initializer defaults to `1`.
  ```swift
  SphereCollider(center: c, radius: r, groupMask: 1 << 3)   // was groupIndex: 3
  ```
- New: `VRMRenderer.commitSpringBoneChanges(warmupNewChainSteps:limits:)`, `VRMModelEditor.replaceSpringBone`, `VRMCosmeticColliderBinding`.

## ARKit, audio and VMC

- **`PerfectSyncCapability.detectCapabilityOnly(from:)` is removed;** use `PerfectSyncCapability.detect(from: model).capability`.
- **Typed blend shapes (additive):** `ARKitBlendShape` enumerates the 52 ARKit shapes; `ARKitFaceBlendShapes` gained `flatWeights`, `init(timestamp:flatWeights:headTransform:)` and `weight(for: ARKitBlendShape)`. The `[String: Float]` API is unchanged.
- **Viseme weights (additive):** `VisemeFrame.fastWeights` (`VRMVisemeWeights`) carries the five mouth weights without a dictionary. `VisemeFrame.init` gained a defaulted `fastWeights:`. The analyzer now uses an Accelerate FFT; weights match 1.x to within 3e-6.
- **`VMCDriver.receive(_ packet:)`** processes a whole bundle under one lock.

## Cosmetics and authoring

All new in 2.0: `VRMCosmeticAsset`, attachments (`VRMModel.attach`, `attachSkinned`, `detach`), body masks, `VRMTextureLayerStack` (`encodeApply`, `applyAsync`, `makeTexture(rgba8Data:)`), `VRMFaceLandmarks`, `VRMLoadingOptions.preloadedTextures`, `VRMModel.make(...)`, `VRMModelEditor`, and revision counters on `VRMModel`.

## GLTFCore

- `GLTFParser`, `BufferLoader`, `GLTFDocumentBuilder` and `TextureLoader` are `final`.
- `BufferLoader.init` gained `maxAccessorElements:` and `maxTotalBufferBytes:` (defaulted), and `clearAccessorCaches()`.
- `GLTFDocument` and its model structs have public memberwise initializers and are `Sendable`; `encode(to:)` now writes `extensions`, `extras` and `KHR_texture_transform`. `GLTFDocumentBuilder` builds directly and preserves morph targets, materials, extensions and extras.

## Default behaviour changes

These compile unchanged but behave differently.

1. **Spec-driven rendering.** `RendererConfig.legacyMaterialHeuristics` defaults to `false`: no material-name heuristics for face/eye/body ordering, no forced double-sided faces, no skin MASK→OPAQUE demotion, no non-MToon face white-albedo override. Draw order is OPAQUE, MASK, BLEND+ZWrite, BLEND, with per-view transparent sorting. `RendererConfig(legacyMaterialHeuristics: true)` restores 1.x.
2. **Skinning in a compute pass** changes a handful of silhouette pixels. The math is the same as the vertex-stage skinning it replaces, but the GPU compiler contracts floating-point operations differently in a compute kernel, so skinned positions can differ in the last bit. Against the previous 2.0 beta, the AvatarSample_U reference render (1024×1024, 4× MSAA) differs in 29 edge pixels and is otherwise byte-identical; the MToon golden tests are byte-identical.
3. **ARKit body smoothing works.** In 1.x, `SkeletonFilterManager.updateRotation` fed a constant into the filter, so rotation smoothing switched itself off after about 20 frames. It now filters the quaternion (hemisphere-aligned, renormalized). With `ARKitBodyDriver`'s default rotation EMA (α = 0.2) that adds roughly 4–5 frames of smoothing lag; lower the filter strength in `SkeletonSmoothingConfig` if you relied on unsmoothed tracking.
4. **`renderer.disableSkinning` and `renderer.disableMorphs` take effect.** Both were declared but never read in 1.x.
5. **Crowd compositing is one pass, far to near.** `CrowdFrameStepper` used array order with one pass per avatar; overlapping translucent parts of different avatars now blend back to front.
6. **Cosmetic layer compositing keeps full precision between layers.** 1.x rounded each layer through an `rgba16Float` canvas; the fused pass does not, so composited texels can differ by 1–2/255. Unpremultiplying layer images now rounds exact .5 ties correctly (±1 on a few texels).
7. **Texture sharing reaches cosmetics.** When base color and MToon shade use the same image, they now share one `MTLTexture`, so a `VRMTextureLayerStack` applied to base color also shows on the shade texture (as it already did for models that bound the same texture index to both).
8. **`VRMLookAtController.update` no longer walks the whole model.** It updates the eye bones and their subtrees only. If you drive it outside the renderer and also need the rest of the hierarchy refreshed, call `model.updateNodeTransforms()` yourself.
9. **Parallel mesh loading is on by default** (`.parallelMeshLoading`). Mesh order and errors are unchanged.
10. **`VRMModel.gltf` is `nil` after load** and **CPU morph deltas are released** (see [Loading](#loading)).
11. **Loader quotas are enforced** and **loads run off the caller's actor** (see [Loading](#loading)).
12. **VRM 0.x thumbs** map `ThumbProximal`/`ThumbIntermediate` to the VRM 1.0 `ThumbMetacarpal`/`ThumbProximal` bones (1.2.x bound the wrong joint and dropped the intermediate one).
13. **[1.3.x]** MToon fixes (authored mouth UVs are sampled, `rimMultiplyTexture` uses RGB, matcap and screen-space outlines on translated rigid meshes), wider VRMA bone-name matching, extra synthetic SpringBone colliders (hand paddles, skirt rings, hem radius inheritance), and stricter accessor and image bounds checks.
14. **[1.4.0]** `LocomotionIngest.process` / the `VRMAProcess` CLI strip constant eye channels and normalise the rest pose by default (`--keep-eye-channels`, `--no-normalize-rest` opt out).

## Removed with no replacement

- `VRMLoadingOptimization.skipSecondaryUVs`, `.parallelTextureDecoding`, `.lazyTextureLoading` (were no-ops)
- `VRMRenderer.animationState`, `disableLegacyAnimation`, `resetSpringBone()`
- `ResourceIndices.skinDataBuffer`
- `MorphTargetShader`, `SkinnedShader`
- `VRMMaterial.zWriteEnabled`, `VRMMaterial.blendMode`
- `VRMNode.localRotation`
- `VRMPrimitive.morphPositionBuffers`, `morphNormalBuffers`, `morphTangentBuffers`, `morphNormalsSoA`, `baseNormalsBuffer`

## Changes since 2.0.0-beta.4

Everything below landed after the `2.0.0-beta.4` tag. Details are in the sections above.

**API cleanup and core types (#501, #503, #504):**
- `VRMRenderer.config` is immutable; runtime knobs moved onto the renderer; `RendererConfig` gained nine init parameters and is `Sendable` ([Rendering](#rendering)).
- Removed: `outlineWidth`, `drawOffscreenHeadless`, `animationState`, `disableLegacyAnimation`, `resetSpringBone()`, the `groupIndex` collider API, `PerfectSyncCapability.detectCapabilityOnly`, the no-op `VRMLoadingOptimization` bits, `MorphTargetShader`/`SkinnedShader`, `ResourceIndices.skinDataBuffer`.
- `VRMModel.load` overloads take a non-optional `options:` and no `limits:` ([Loading](#loading)).
- `VRMModel.gltf` is optional and released after load; `VRMModel.make(...)`; structural arrays are read-only and edited through `VRMModelEditor` ([Scene types](#scene-types)).
- Core classes are `final`; `VRMMToonMaterial` is a class; `VRMMaterial.alphaMode` is `VRMAlphaMode`; `zWriteEnabled`/`blendMode` removed ([Materials and MToon](#materials-and-mtoon)).
- `AnimationLayer` conformers implement `evaluate(into:)` ([Animation](#animation)).
- `VRMNode.localRotation` removed; `localMatrix`/`worldMatrix` read-only; `VRMPrimitive` GPU buffers read-only; AoS morph buffers removed; CPU morph deltas released after upload.
- `GLTFDocument` memberwise initializers and direct `GLTFDocumentBuilder`; `VRMTextureLayerStack.encodeApply`/`applyAsync`/`makeTexture(rgba8Data:)`.

**Performance release:**
- `VRMAttributeVertex` layout changed (64 bytes).
- `morphPositionsSoA` is block-sparse; `morphNormalsSoA` and `baseNormalsBuffer` are removed; `basePositionsBuffer` aliases `vertexBuffer`; the dense `applyMorphsCompute` overloads are internal; `getOrCreateMorphedPositionBuffer(for:vertexCount:)` gained `frameSlot:`.
- New: `VRMAsset`, `VRMInstance`, `VRMRenderEngine`, `VRMRenderer.drawComposite`, `ARKitBlendShape`, `VRMVisemeWeights`, `TextureLoader.deduplicationKey`, `BufferLoader.clearAccessorCaches()`, `VRMHumanoidBone.ordinal`.
- Behaviour: compute pre-skinning, ARKit rotation smoothing, `disableSkinning`/`disableMorphs`, single-pass crowd compositing, parallel mesh loading by default, texture dedupe, memoryless MSAA (items 2–9 in [Default behaviour changes](#default-behaviour-changes)).

## Performance

Measured with `VRMBenchmark` (release build) on an Apple M4 Max, macOS 27.2, comparing 2.0.0-beta.4+#504 (`b8cf1a2`) against this release. Each scenario ran three times, alternating builds; figures are medians. Render runs used `Walk.vrma` with SpringBone on, 1024×1024, 600 frames (400 for the crowd).

| Scenario | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| AvatarSample_U, 1 avatar | peak process memory | 825 MiB | 663 MiB | −20% |
| | CPU per frame (animation + encode) | 0.143 ms | 0.122 ms | −14% |
| | animation update | 0.036 ms | 0.016 ms | −56% |
| | node transform update | 0.020 ms | 0.011 ms | −47% |
| | GPU wait | 0.428 ms | 0.418 ms | −2% |
| AvatarSample_U, 4× MSAA | peak process memory | 843 MiB | 698 MiB | −17% |
| AvatarSample_U, 4 avatars | peak process memory | 1,641 MiB | 682 MiB | −58% |
| | CPU per frame | 0.595 ms | 0.448 ms | −25% |
| | GPU wait | 0.720 ms | 0.544 ms | −24% |
| vroid_default_F, 1 avatar | peak process memory | 792 MiB | 647 MiB | −18% |
| AvatarSample_U, load | time / peak memory | 201 ms / 406 MiB | 192 ms / 250 MiB | −4% / −38% |
| vroid_default_F, load | time / peak memory | 218 ms / 405 MiB | 208 ms / 236 MiB | −5% / −42% |

Notes:

- **The 4-avatar row compares two different ways of building a crowd.** "Before" loads the VRM four times and draws four render passes; "after" makes four `VRMInstance`s of one `VRMAsset` and draws them with `drawComposite`. That is the change 2.0 is for, but a 2.0 app that still loads four separate models keeps most of the 1.x memory cost.
- Single-avatar memory drops because VRoid's split meshes now share one set of vertex and morph buffers, morph deltas are stored block-sparse, unused morph-normal and base-position copies are gone, and vertex attributes shrink from 80 to 64 bytes.
- GPU time on the M4 Max is flat for one avatar. Work removed by compute pre-skinning (skinning once instead of once per pass) and by keeping opaque MToon pipelines free of `discard_fragment` (so tile-based GPUs keep hidden-surface removal) matters most on iPhone, iPad and Vision Pro. Those devices were not measured for this guide.
