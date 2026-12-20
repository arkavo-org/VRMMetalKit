<!-- Copyright 2026 Arkavo. Licensed under the Apache License, Version 2.0. -->

# SpringBone 2.0 playback verification

[Issue #540](https://github.com/arkavo-org/VRMMetalKit/issues/540) tracks the
migration. [PR #541](https://github.com/arkavo-org/VRMMetalKit/pull/541)
has the calibration and solver comparisons. These measurements cover the
release build with [body contact diagnostics](../../Sources/VRMMetalKit/VRMMetalKit.docc/Articles/SpringBonePhysics.md#inspect-generated-body-contacts).

## GPU time

Each cell shows p50 / p95 in **microseconds**, taking the median of each
percentile across three trials. The baseline predates the default switch.
The middle column measures the merged solver before the trace additions.

| Device and workload | Baseline `8e33fd7` | Main `c1008fa` | With diagnostics available |
| --- | ---: | ---: | ---: |
| M4 Max, moving | 58.67 / 61.88 | 25.83 / 28.13 | 18.13 / 19.88 |
| M4 Max, idle | 0 / 0.125 | 0 / 0.083 | 0 / 0.125 |
| M4 Max, 18 avatars | 6,697 / 6,869 | 4,238 / 6,957 | 3,824 / 4,882 |
| iPhone 16 Pro Max, moving | 108.38 / 166.50 | 42.29 / 61.50 | 42.83 / 48.75 |
| iPhone 16 Pro Max, idle | 0.042 / 0.083 | 0.042 / 0.083 | 0.042 / 0.083 |
| iPhone 16 Pro Max, 18 avatars | 7,829 / 9,067 | 7,968 / 11,109 | 7,848 / 10,143 |

The iPhone crowd median was within 0.3% of the baseline. Its p95 rose by
1.08 ms over the baseline and was 0.97 ms below main. Trials ran in separate
processes and GPU clocks varied. These samples provide no evidence of an iPhone
crowd speedup. The idle intervals measure effectively empty command buffers.

The [benchmark](../../Examples/SpringBoneBenchmark/SpringBoneBenchmark.swift)
uses `advanceSimulation` at 60 fps, one shared command buffer per frame,
and waits for completion before sampling Metal GPU timestamps. CPU pose
updates and contact exchange happen before submission. Draws are excluded.
Solver snapshots count active frames and ticks. Detailed reference tracing
is disabled so that idle chains can sleep.

| Workload | Warmup | Measured per trial | Observed ticks |
| --- | ---: | ---: | --- |
| Moving T03-100, renderer default | 120 frames | 360 frames | 720 baseline, 360 fixed |
| Stationary T03-100, renderer default | 360 frames | 240 frames | Zero on every build |
| Nine A and nine U instances crossing in three lanes | 60 frames | 300 frames | 5,400 on every build |

The crowd explicitly uses fixed 60 Hz and enhanced contacts on all builds.
This is a repeatable crossing with scripted root motion. The mixed animated
crowd in #541 uses different poses and assets.

### Run the benchmark

With the Swift build layout used by Xcode 27, run from the repository root
on macOS with a Metal device.

```sh
swift build -c release --target VRMMetalKit
swiftc -O -parse-as-library -I .build/release \
  .build/release/VRMMetalKit.o .build/release/GLTFCore.o \
  Examples/SpringBoneBenchmark/SpringBoneBenchmark.swift \
  -o .build/release/SpringBoneBenchmark
.build/release/SpringBoneBenchmark
```

For iOS, run `xcodegen generate --spec Examples/SpringBoneBenchmark/project.yml`,
open the generated project, select a development team and run the Release
configuration on a physical device. Read the results in the app or console.

By default the solo workload uses the bundled AvatarSample A. To reproduce the
T03-100 workload with your own copy, add it as `avatar.vrm` next to the two
bundled models on macOS or in the example directory before generating the
iOS project. The macOS executable also accepts a directory containing all
three files. Check the active counts before comparing idle measurements.

## Visual check

AvatarSample A by pixiv VRoid Project, [model license](../../LICENSE-MODELS.md).
The top row uses raw playback with authored contacts. The bottom row uses
the production default. Each column shows the same presentation frame
(12, 55, 81 and 117, zero-based) of Action_Greeting at 30 fps.

![Raw and protected hair and sleeve silhouettes during the greeting](images/springbone-greeting.png)

The Mac and iPhone independently rendered byte-identical comparison sheets.
Across 200 frames per device, the final tick of each protected frame yielded
2,690 endpoint contacts in total, including seven swept entries and zero
geometric fallbacks. Maximum final length error was below 0.0003 mm.
The separate four-rate Mac test found four deep hair samples in raw playback
at 30 fps and zero with production protection at 30, 60, 90 and 120 fps.
The samples measure joints against chest spheres. They cannot establish
clearance of every skinned triangle.

## Consumer checks

- **VRMAuthorKit** at `7dda557` replayed the same T03-100 export through
  PortableReplay, raw playback and production playback using both the adopted
  `2.0.0-beta.12` and this build. Each comparison against PortableReplay covered
  4,080 joint rotations in 240 frames. Maximum error was 0.001308° and RMS
  error was 0.000076°. Raw and production PNGs matched byte for byte on
  every frame, as did the two builds. Export SHA-256
  `c69f2f32029a6584b4ec714167b8b0ef9f7c3bc45735673242ab08ad74126015`.
- **Muse integration probe** on the iPhone used a copy of its adaptive
  quality manager with the removed iteration diagnostic omitted. The device
  selected ultra. Injecting fair, serious and critical thermal states, low
  power and then nominal conditions produced high, medium, low, low and
  ultra. All 840 trace samples matched the selected tier with finite tip
  displacements. Each run exercised 0.3 m/s root motion and character velocity,
  wind amplitude and phase, eight frames of 3× drag with reset, and recovery.
- **AvatarMuse playback** on iPhone 16 Pro Max used a Release build of the
  Muse working tree with its locked MuseCore 0.48.0, a local VRMMetalKit and
  an isolated [test scene](../../Examples/MusePlayback/PlaybackScene.swift).
  Muse loaded AvatarSample A and its VRMA clips and completed its standard
  walk-in. The test then drove the real renderer and adaptive quality callback.
  Nominal, fair, serious, critical, low power and restored nominal inputs
  produced ultra, high, medium, low, low and ultra. Each stage returned 90
  GPU samples with matching quality and finite tip offsets. Character velocity,
  wind, braking and drag recovery passed. The thermal and power inputs were
  injected. This validates the playback path with a local dependency. Shipping
  adoption still requires compatible VRMMetalKit and MuseCore tags.

### Reproduce the Muse playback check

Use a resolved Muse checkout, an Apple9-or-newer iPhone and its development
signing setup. Set `MUSE_PACKAGES` to the Muse build's Xcode `SourcePackages`
directory and `DEVICE` to the connected iPhone identifier. The preparation
script copies the project and pinned MuseCore, points both at the local SDK,
and removes obsolete iteration diagnostics in the copy. The separate app ID
keeps the installed Muse app and its data intact. The test scene replaces
the interactive UI and excludes the asset pack extension.

```sh
stage=$(python3 Examples/MusePlayback/prepare.py ../Muse "$MUSE_PACKAGES")
xcodebuild -project "$stage/AvatarMuse.xcodeproj" -scheme AvatarMuse \
  -configuration Release -destination 'generic/platform=iOS' \
  -derivedDataPath "$stage/Derived" build
xcrun devicectl device install app --device "$DEVICE" \
  "$stage/Derived/Build/Products/Release-iphoneos/AvatarMuse.app"
xcrun devicectl device process launch --device "$DEVICE" --console \
  --timeout 75 com.arkavo.VMKMusePlayback
```

Require six `MUSE_PLAYBACK_STAGE` lines and `MUSE_PLAYBACK_PASS`. The scene
fails on missing GPU steps, empty chains, invalid tips or incorrect quality.
After release, include `--muse` with `--musecore` in stage two of
[`sync_consumer_pins.sh`](../../scripts/sync_consumer_pins.sh). Use
`--dry-run` to check the tags, exact pins and diagnostics first.
