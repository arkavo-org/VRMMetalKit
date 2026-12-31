# VRMMetalKit

A high-performance Swift Package for loading and rendering 3D assets on Apple's Metal framework. It includes four libraries and the `VRMAProcess` CLI.

- **VRMMetalKit** — VRM 1.0 avatars with humanoid bones, MToon shading, spring physics, expressions, runtime cosmetics, multi-avatar instancing, live authoring, and ARKit drivers.
- **GLTFMetalKit** — glTF 2.0 PBR renderer for static / skinned / morphed / animated assets across macOS, iOS, and visionOS (PBR + IBL + skinning + morph + animation + `KHR_lights_punctual` + `KHR_materials_unlit`).
- **GLTFCore** — the glTF document types, parser, and buffer and texture loaders shared by both renderers.
- **VRMAProcessKit** — standalone VRMA animation hygiene, rest-pose normalization, loop trimming, and stride measurement (also exposed as the `VRMAProcess` executable).

[![Swift](https://img.shields.io/badge/Swift-6.3-orange.svg)](https://swift.org)
[![Platforms](https://img.shields.io/badge/Platforms-macOS%2026%2B%20%7C%20iOS%2026%2B%20%7C%20visionOS%2026%2B-blue.svg)](https://developer.apple.com)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Models License](https://img.shields.io/badge/Models-VPL%201.0-green.svg)](LICENSE-MODELS.md)

## Products

### VRMMetalKit
- **VRM 1.0 Specification Support** — full VRMC_vrm with VRM 0.0 fallback, MToon shader, 55 humanoid bones, 18 facial expressions, and complete metadata.
- **Animation System** — VRMA loader with rest-pose retargeting, humanoid bone mapping, non-humanoid node animation, and an AnimationPlayer with looping and speed control.
- **Procedural Ears & Tails** — [VRMAppendageController](docs/ProceduralAppendages.md) supports eleven gesture states, a five-control articulated tail, speaker tracking and per-control rotation limits.
- **Hand Clearance** — opt-in `VRMHandClearanceController` keeps hands outside the avatar's own body, clothes and face.
- **GPU-Accelerated Physics** — [SpringBone](docs/SpringBonePhysicsGuide.md) uses fixed 60 Hz VRM integration with generated body protection, prop contacts and up to six nearby avatars. Raw frame-delta playback is available for conformance.
- **Advanced Rendering** — MToon NPR with matcap, rim, and outline passes; block-sparse GPU morph targets; skinning up to 1024 joints; triple-buffered uniforms; async pipeline warm-up (`VRMRenderer.createAsync`, `warmUpPipelines`); step-only `advanceSimulation(commandBuffer:)`.
- **Multi-Avatar Instancing & Crowds** — `VRMAsset` / `VRMInstance` shared-asset instancing, single-pass `VRMRenderEngine` / `VRMRenderer.drawComposite`, and `VRMCrowdRenderer` with offscreen culling and full-quality budgets.
- **Runtime Cosmetics & Live Authoring** — layered GPU makeup (`VRMTextureLayerStack`), face UV landmarks (`ARKAVO_vrm_cosmetics`), rigid and skinned attachments (`VRMCosmeticAsset`, 2-bit body masks, single-solver cosmetic SpringBones), and direct construction/editing (`VRMModel.make`, `VRMModelEditor`).
- **Editor Viewport** — live document revisions that patch or swap the running avatar (`VRMPreviewSession`), GPU surface picking and inspection overlays (`VRMEditorViewport`), measured review cameras, per-term captures, and repeatable SpringBone review. Try `VRMEditorReview workflow avatar.vrm`.
- **Device-Driven Input** — `ArmIKLayer` hand targets with finger curl, `AudioVisemeDriver` microphone lip-sync, and `VMCDriver`/`VMCReceiver` for VMC Protocol.
- **Performance & Debugging** — built-in metrics, three-level StrictMode validation, enforced `VRMLoaderLimits` quotas, `@concurrent` off-main-thread loads, and zero-cost conditional debug logging.

### GLTFMetalKit
- **glTF 2.0 PBR** — Lambert + GGX/Trowbridge-Reitz with Schlick Fresnel, Khronos PBR Neutral tonemap, spec-correct sRGB/linear texture pipeline, and precompiled Metal shader slices for macOS, iOS, and visionOS (device and simulator).
- **Image-Based Lighting** — split-sum approximation with a runtime-generated procedural sky environment (no HDR asset shipping required); BRDF LUT auto-generated at renderer init.
- **Asset Loading** — full glTF 2.0 scene-graph + materials + textures + skinning (`JOINTS_0`/`WEIGHTS_0` + IBM joint palettes) + morph targets + animation playback (`LINEAR`/`STEP`/`CUBICSPLINE` samplers, TRS + weights channels).
- **Extensions** — `KHR_materials_unlit`, `KHR_lights_punctual` (directional/point/spot, max 8).
- **Sibling CLI** — `GLTFRender` for headless rendering of static or animated glTF assets.

```swift
import GLTFMetalKit

let renderer = try GLTFRenderer(device: device)
renderer.environment = try GLTFEnvironment.makeProcedural(device: device, library: renderer.library)

let loader = GLTFAssetLoader()
let asset = try await loader.load(from: url, device: device)

let pipelines = try renderer.makePipelineStates(colorFormat: .bgra8Unorm, depthFormat: .depth32Float)
renderer.encodeOpaqueDrawCalls(
    asset.drawCalls(animationIndex: 0, time: currentTime),
    scene: scene,
    pipelineStates: pipelines,
    depthState: depthState,
    encoder: encoder
)
```

## Installation

### Swift Package Manager

Add VRMMetalKit to your `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/arkavo-org/VRMMetalKit", from: "1.4.0")
]
```

1.4.0 is the latest stable release. 2.0 is in beta: to try it, pin an exact
[pre-release](https://github.com/arkavo-org/VRMMetalKit/releases), for example
`exact: "2.0.0-beta.19"`.

If your target uses `GLTFDocument`, `GLTFImage` or `GLTFParser` directly, add
[`GLTFCore` as a target dependency](docs/MIGRATING_TO_2_0.md#gltfcore) so Xcode
links it when running hosted tests.

Upgrading from 1.x? Read the [2.0 Migration Guide](docs/MIGRATING_TO_2_0.md).

Or in Xcode: **File → Add Package Dependencies** and enter the repository URL.

## Command Line Rendering

### VRMRender (avatars)

`VRMRender` is a CLI for headless VRM rendering — batch thumbnails, CI/CD pipelines, etc.

![AvatarSample_U Render](AvatarSample_U.png)

```bash
# Basic render
swift run VRMRender model.vrm output.png

# High-quality render with MSAA
swift run VRMRender --msaa 4 model.vrm output.png

# Custom resolution and camera position
swift run VRMRender -w 2048 -h 2048 --camera-pos 0,1.5,-2 model.vrm output.png
```

**Options:**
- `-w, --width <pixels>` - Output width (default: 1024)
- `-h, --height <pixels>` - Output height (default: 1024)
- `--camera-pos <x,y,z>` - Camera position (default: 0,1.5,2)
- `--camera-target <x,y,z>` - Camera look-at target (default: 0,1.5,0)
- `--msaa <samples>` - MSAA sample count: 1, 2, or 4 (default: 1)

### VRMVideoRenderer (VRMA animation + SpringBone physics)

`VRMVideoRenderer` renders a VRM avatar driven by a `.vrma` clip directly to video. GPU SpringBone physics for hair, ears, cloth and tails runs at a fixed 60 Hz with enhanced collisions, independent of the output frame rate.

![AvatarSample_U VRMA animation with SpringBone physics](AvatarSample_U_physics.webp)

*`AvatarSample_U_1.0.vrm.glb` animated with `VRMA_01.vrma` and GPU SpringBone physics (4 s, 20 fps animated WebP, ~480 KB).*

```bash
swift run VRMVideoRenderer AvatarSample_U_1.0.vrm.glb VRMA_01.vrma preview.mov \
  -w 720 -h 720 -f 30 -d 5.0
```

### GLTFRender (glTF 2.0 assets)

`GLTFRender` is the inanimate-objects counterpart — single PNG output from any glTF 2.0 `.glb`. Loads + animates + renders in one call.

```bash
# Basic render
swift run GLTFRender Box.glb -o box.png

# Sample an animation at a specific time
swift run GLTFRender BoxAnimated.glb --time 1.5 -o anim_mid.png

# Use the gray fallback environment instead of the procedural sky
swift run GLTFRender RiggedSimple.glb --no-ibl -o rigged.png
```

**Options:**
- `-o <path>` — output PNG path (default: `out.png`)
- `-w <px>` / `--height <px>` — output size (default: 1024×1024)
- `--time <sec>` — sample animation at this time (default: rest pose)
- `--animation <idx>` — animation clip index (default: 0)
- `--no-ibl` — skip the procedural IBL environment
- `--camera-distance <s>` — frame scale relative to asset bounds diagonal (default: 1.5)

## Documentation

Full API reference, integration guides, and migration notes:
**https://arkavo-org.github.io/VRMMetalKit/**

- **Getting Started** — install and first render
- **Loading VRM Models** — entry points, options, version detection
- **Rendering Avatars** — renderer config, MSAA, outlines
- **Animation and Retargeting** — VRMA loading and playback
- **ARKit Integration** — face and body driving
- **Device-Driven Avatars** — arm IK for keyboard/mouse hands, microphone lip-sync, VMC Protocol
- **SpringBone Physics** — hair and cloth simulation
- **Strict Mode** — runtime validation
- **[Migrating to 2.0](docs/MIGRATING_TO_2_0.md)** — API changes, behaviour deltas, and performance benchmarks
- **Migrating from VRM 0.x** — automatic 0.x compatibility notes
- **[visionOS](#visionos)** — CompositorServices host path, mixed-immersion sample

Or build locally:

```bash
make docs        # local preview server
make docs-static # static site under .build/docs
```

## visionOS

VRMMetalKit targets **visionOS 26+**. Immersive scenes have no `MTKView`. The host owns CompositorServices and submits with `VRMRenderer.encodeCompositorViews` — one simulation step, then one raster per eye. Reverse-Z is required (`VRMRenderer.useReverseZ`) *and* the depth attachment must clear to `0.0` (Metal defaults to `1.0`); without both the depth test rejects every fragment.

A mixed-immersion sample composites an avatar over passthrough:

![AvatarSample_U standing in the visionOS simulator's living room, composited over passthrough](VisionHost/docs/mixed-immersion.png)

*`AvatarSample_U` in the visionOS 26.5 simulator. The room is passthrough; the avatar is VRMMetalKit rendering through CompositorServices.* See [`VisionHost`](VisionHost/README.md) to run it. Vision Pro hardware validation of `1.1.0` passed ([#87](https://github.com/arkavo-org/VRMMetalKit/issues/87)).

- [Getting Started — On visionOS](Sources/VRMMetalKit/VRMMetalKit.docc/Articles/GettingStarted.md#on-visionos) — `encodeCompositorViews`, reverse-Z, foveation, MSAA recipe, mixed vs full
- [Performance guide](docs/PERFORMANCE_OPTIMIZATION_GUIDE.md#visionos--compositorservices) — preferred submit vs. per-eye `drawOffscreen`, Mac stand-in benchmark
- Follow-ups: [issue #423](https://github.com/arkavo-org/VRMMetalKit/issues/423). Automated render assertion: [issue #399](https://github.com/arkavo-org/VRMMetalKit/issues/399). Tens of concurrent avatars in a spatial scene: [issue #337](https://github.com/arkavo-org/VRMMetalKit/issues/337).

## Used by

VRMMetalKit renders the avatars in [Arkavo](https://arkavo.com)'s apps — real products putting the loader, MToon shading, expressions, and SpringBone physics through their paces:

- **[Avatar Muse](https://apps.apple.com/us/app/avatar-muse/id6755342276)** — *out now on iOS.* An AI companion whose avatar reacts to the conversation with real-time facial expressions and lookAt gaze, then drops into your physical space — VRMMetalKit renders and animates the character while ARKit world tracking anchors it in the room around you.
- **[Arkavo Creator](https://apps.apple.com/us/app/arkavo-creator/id6738845556?mt=12)** — *coming soon on macOS.* A streaming and content-creation studio that puts a live, expressive avatar on camera — virtual-presenter performance for your broadcasts and screen recordings, rendered in real time by VRMMetalKit.
- **[Game of Mods](https://store.steampowered.com/app/4029870/Game_of_Mods/)** — *coming soon on Steam.* A contemplative mod-creation platform with AI dialogue running **locally**. Its crowded, many-character scenes lean on VRMMetalKit's full performance stack to render many avatars at once while leaving CPU headroom free for on-device inference.

Building something with VRMMetalKit? Open a PR adding it here.

## Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) and [Code of Conduct](CODE_OF_CONDUCT.md).

**Quick checklist:**
1. Follow existing code style and architecture
2. Add tests for new features
3. Update documentation
4. Add Apache 2.0 license headers to new files
5. Use descriptive commit messages
6. Submit pull requests against `main` branch

For security issues, see [SECURITY.md](SECURITY.md).

## Licensing

VRMMetalKit uses a **dual licensing structure** to clearly distinguish between code and content:

### Source Code - Apache License 2.0

All source code (`.swift`, `.metal` files) is licensed under the **Apache License 2.0**.

```
Copyright 2025 Arkavo

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

See [LICENSE](LICENSE) for the full Apache 2.0 license text.

### VRM Models and Assets - VPL 1.0

VRM model files (`.vrm`) and 3D avatar assets follow the **VRM Platform License 1.0** (VPL 1.0) as defined by the VRM Consortium.

Each VRM model contains its own licensing metadata:
- **Author attribution** (required)
- **Commercial use permissions** (varies per model)
- **Modification rights** (varies per model)
- **Redistribution terms** (varies per model)

See [LICENSE-MODELS.md](LICENSE-MODELS.md) for details on VRM Platform License 1.0.

**Key Point**: When using VRMMetalKit, you must comply with:
1. **Apache 2.0** for the library code
2. **VPL 1.0** and model-specific licenses for any VRM models you use

### Attribution

VRMMetalKit implements the [VRM specification](https://github.com/vrm-c/vrm-specification) developed by the VRM Consortium. The VRM specification is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0).

See [NOTICE](NOTICE) for complete attribution information.

## Credits

**Developed by**: [Arkavo](https://arkavo.org)

**Based on**: [VRM Specification](https://github.com/vrm-c/vrm-specification) by the VRM Consortium

**Built with**: Apple's Metal framework for high-performance GPU rendering

## Version History

See [GitHub Releases](https://github.com/arkavo-org/VRMMetalKit/releases) for detailed version history.

### 2.0.0 (Current)

Runtime cosmetics (layered GPU makeup, face landmarks, rigid and skinned
attachments, body masking, single-solver cosmetic SpringBones), shared-asset
multi-avatar instancing and crowd scheduling (`VRMAsset`, `VRMInstance`,
`VRMRenderEngine`, `VRMCrowdRenderer`), direct authoring and live editing
(`VRMModel.make`, `VRMModelEditor`), major memory and CPU reductions
(block-sparse morphs, 64-byte attributes, mesh-stream and texture dedupe,
memoryless MSAA), `@concurrent` off-main-thread loading and async pipeline
warm-up (`VRMRenderer.createAsync`, `warmUpPipelines`), spec-driven rendering by
default, and multi-platform shader slices for `GLTFMetalKit`. See
[the 2.0.0 release note](docs/releases/2.0.0.md) and the
[2.0 Migration Guide](docs/MIGRATING_TO_2_0.md).

### 1.4.0

Exports `VRMAProcessKit` and the `VRMAProcess` CLI for VRMA locomotion hygiene,
rest-pose normalization, and empty-animation diagnostics.

### 1.3.x

Mesh-fitted hand paddles, skirt ring chord collision, MToon fixes, and stricter
loader bounds validation.

### 1.2.x

Opt-in presentation features: a stylized glTF metallic/roughness finish, an
explicit `outlineScale` plus an outline minimum width, a hair highlight, a
contact shadow, and crease AO, all default off. `transparentWithZWrite`
materials now write depth (behaviour change). See
[the 1.2.0 release note](docs/releases/1.2.0.md) and
[the 1.2.1 release note](docs/releases/1.2.1.md).

### 1.1.0

Vision Pro / visionOS rendering, CompositorServices stereo and foveation, and
the VisionHost sample. See the GitHub releases for the full 1.1.x history.

### 1.0.0

VRM 1.0 + VRMA support, MToon shading, GPU SpringBone physics, performance metrics, StrictMode validation, and the full DocC catalog.

---

**Questions?** Open an issue on GitHub.
