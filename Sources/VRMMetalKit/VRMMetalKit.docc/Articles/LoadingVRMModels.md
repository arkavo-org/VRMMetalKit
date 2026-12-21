# Loading VRM Models

Pick the right loader entry point, drive a progress bar, cancel mid-load, and handle errors.

## Overview

VRMMetalKit exposes two loader surfaces. ``VRMMetalKit/VRMMetalKit/loadModel(from:device:)-(URL,_)`` and its `Data` overload are the convenience facade — one line, default options, no progress hook. ``VRMModel/load(from:device:options:)`` is the underlying entry point; reach for it when you need a progress callback, cancellation, or one of the ``VRMLoadingOptimization`` presets (for example, ``VRMLoadingOptimization/maximumPerformance`` for crowds).

Version detection is transparent. The loader parses the `VRMC_vrm` extension on VRM 1.0 files and the legacy `VRM` extension on VRM 0.x files in the same code path, so the same call site works for both. Material parameter conversion for 0.x is also handled internally — see <doc:MigratingFromVRM0> for the gotchas (MASK demotion, shade-texture aliasing, linearstep vs. smoothstep).

## Two ways to load

Use the facade for the happy path:

```swift
let model = try await VRMMetalKit.loadModel(from: url, device: device)
```

Use ``VRMModel/load(from:device:options:)`` or ``VRMModel/load(from:filePath:device:options:)`` directly whenever you need to pass a ``VRMLoadingOptions`` value (for progress, cancellation, ``VRMLoaderLimits``, or preloaded textures). Both overloads are marked `@concurrent` so `@MainActor` callers run parsing and texture decoding off the main thread. The facade does not forward options — it is the *only* reason to choose one entry point over the other.

## Loading with progress and cancellation

Large avatars with many 4K textures can take several hundred milliseconds to decode. For UI scenarios, wire the load into a `Task` and pass a ``VRMLoadingOptions`` value with a progress callback. The callback fires on the `MainActor` no more often than ``VRMLoadingOptions/progressUpdateInterval``, so it is safe to update SwiftUI state from inside it.

```swift
import VRMMetalKit
import Metal

let device = MTLCreateSystemDefaultDevice()!

let options = VRMLoadingOptions(
    progressCallback: { progress in
        // Runs on MainActor. `percentage` is 0...100.
        print("Loading: \(progress.percentage)% — \(progress.currentPhase.rawValue)")
    },
    progressUpdateInterval: 0.1,
    enableCancellation: true,
    optimizations: .default
)

let loadTask = Task {
    try await VRMModel.load(from: modelURL, device: device, options: options)
}

// To cancel from elsewhere (e.g. a Cancel button):
//     loadTask.cancel()
// The loader throws `GLTFError.loadingCancelled` at the next phase boundary,
// or `CancellationError` if the cancel lands inside a primitive decode.

let model = try await loadTask.value
```

The ``VRMLoadingProgress`` value passed in carries both per-phase fields (``VRMLoadingProgress/currentPhase``, ``VRMLoadingProgress/phaseProgress``) and an aggregated ``VRMLoadingProgress/overallProgress`` weighted by ``VRMLoadingPhase/weight``. Textures dominate the budget at 34% of the total.

## Choosing an optimization preset

Start with ``VRMLoadingOptimization/default``. It decodes several textures at once, then several meshes at once, and keeps full texture quality.

``VRMLoadingOptimization/maximumPerformance`` also compresses color textures to BC7. That lowers GPU memory and texture bandwidth, but the encoding runs on the CPU during the load, so the load can take longer. Devices that cannot sample BC formats keep uncompressed textures. Measure both on your own models with `VRMBenchmark avatar.vrm --mode load --loading default` and `VRMBenchmark avatar.vrm --mode load --loading max`.

To show one avatar many times, load a single ``VRMAsset`` and make instances from it. Parse each animation once as well: an `AnimationClip` can drive any number of players whose models share the same bone mapping and rest pose.

## Version detection

Detection is automatic. Loading a VRM 0.x `.vrm` file works without any flag — the internal `VRMExtensionParser` inspects `extensions.VRMC_vrm` then falls back to `extensions.VRM`, and the rest of the pipeline branches on the result. You do not call the parser yourself. For the material-side caveats when targeting 0.x assets, see <doc:MigratingFromVRM0>.

## Error handling

Loader failures throw ``VRMError`` (VRM-specific: missing VRM extension, missing required humanoid bone, invalid meta) or ``GLTFError`` (glTF spec: invalid JSON, missing buffer/accessor/texture, unsupported version, cooperative cancellation, etc.). Both conform to `LocalizedError` so `errorDescription` is suitable for direct display. Most cases are recoverable at the UI level (invalid file, missing required extension, unsupported VRM version — show the user a message and move on). `GLTFError.loadingCancelled` is the expected cooperative cancellation throw and should be treated as a non-error in your UI. A cancel that lands inside a primitive decode surfaces Swift's `CancellationError` instead, so match both when special-casing cancellation. Out-of-memory and I/O failures bubble up as the underlying `Foundation` errors and warrant aborting the load entirely.

## Topics

### Loading entry points

- ``VRMMetalKit/VRMMetalKit``
- ``VRMModel``
- ``VRMModel/load(from:device:options:)``

### Configuration

- ``VRMLoadingOptions``
- ``VRMLoadingProgress``
- ``VRMLoadingPhase``
- ``VRMLoadingOptimization``

### Errors

- ``VRMError``
