# Metal shader compilation

VRMMetalKit ships precompiled libraries in [Sources/VRMMetalKit/Resources](../Sources/VRMMetalKit/Resources). Swift Package Manager copies those resources. After editing a Metal source or shared header, rebuild the libraries before testing the package.

## Build and verify

Use Xcode with the Metal toolchain and the SDKs for the platforms you build. From the repository root, run

```sh
make shaders
swift build
swift test --filter VRMShaderLibraryLoaderTests --disable-sandbox
```

For local iteration, build the slice for the target that will run your code. Regenerate and commit all five slices together with the sources before distribution.

| Make target | SDK | Resource |
| --- | --- | --- |
| `shaders-macos` | `macosx` | `VRMMetalKitShaders.metallib` |
| `shaders-ios` | `iphoneos` | `VRMMetalKitShaders_iOS.metallib` |
| `shaders-iossim` | `iphonesimulator` | `VRMMetalKitShaders_iOSSimulator.metallib` |
| `shaders-visionos` | `xros` | `VRMMetalKitShaders_visionOS.metallib` |
| `shaders-visionossim` | `xrsimulator` | `VRMMetalKitShaders_visionOSSimulator.metallib` |

The [Makefile](../Makefile) compiles every `.metal` file in [Shaders](../Sources/VRMMetalKit/Shaders) to an intermediate `.air` file for each SDK. It links the results with `metallib`. All slices target OS 26.0 and use Metal 4.0, half precision for MToon and warnings as errors.

## Shader files

| Source | Purpose |
| --- | --- |
| `SpringBoneReference.metal` | `springBoneReferenceStep` integrates chains and resolves contacts. Bind buffer 21 for generated body contact traces, even when tracing is disabled. `springBoneReferenceRingChords` protects the spans between connected garment chains. |
| `MorphAccumulate.metal` | Morph target accumulation, including `morph_accumulate_positions` |
| `SkinnedShader.metal` | Skinned mesh deformation and rendering |
| `MToonShader.metal` | MToon shading and outlines |
| `CosmeticComposite.metal` | Texture layer composition |
| `DebugShaders.metal` | Debug visualization |
| `EditorShaders.metal` | Editor rendering |
| `SpriteShader.metal` | Sprite rendering |

Both SpringBone playback modes use the same kernels. See the [physics guide](SpringBonePhysicsGuide.md) for cadence and contact policies.

## Manual command line

To isolate a compiler error, build just the SpringBone kernels for macOS in a temporary directory. This example leaves the bundled library intact.

```sh
(
  set -e
  out=$(mktemp -d)
  if ! xcrun -sdk macosx metal -v >/dev/null 2>&1; then
    tc=$(xcodebuild -showComponent MetalToolchain | awk -F': ' '/Toolchain Identifier:/{print $2}')
    export TOOLCHAINS="$tc"
  fi
  xcrun -sdk macosx metal -Wall -Wextra -Werror -std=metal4.0 \
    -mmacos-version-min=26.0 -DMTOON_USE_HALF_PRECISION=1 \
    -c Sources/VRMMetalKit/Shaders/SpringBoneReference.metal \
    -o "$out/SpringBoneReference.air"
  xcrun -sdk macosx metallib "$out/SpringBoneReference.air" \
    -o "$out/SpringBoneReference.metallib"
  ls -lh "$out/SpringBoneReference.metallib"
)
```

## Runtime loading and troubleshooting

[VRMShaderLibraryLoader](../Sources/VRMMetalKit/Renderer/VRMShaderLibraryLoader.swift) selects the slice at compile time using the target OS and simulator environment. It loads the resource from `Bundle.module`. [VRMPipelineCache](../Sources/VRMMetalKit/Renderer/VRMPipelineCache.swift) reuses the loaded library.

- **Compiler missing.** Check `xcode-select -p` and `xcodebuild -showComponent MetalToolchain`. If the toolchain is absent, install the Metal component in Xcode. The Makefile also handles installations that require an explicit toolchain identifier.
- **Missing or incompatible library.** Check the resource name in the error against the table. Rebuild the matching SDK slice and rebuild the consuming app. Device and simulator builds use separate libraries even on the same CPU architecture.
- **Missing function.** Check the spelling against the kernel declaration and inspect `MTLLibrary.functionNames` on the target device. The loader tests check both SpringBone entry points and the position morph kernel. The load test skips when Metal is unavailable.
- **Incorrect rendering or physics.** Capture a frame in Xcode's Metal debugger and inspect the bound buffers and dispatch dimensions. Use Metal System Trace in Instruments to measure GPU execution and synchronization.
