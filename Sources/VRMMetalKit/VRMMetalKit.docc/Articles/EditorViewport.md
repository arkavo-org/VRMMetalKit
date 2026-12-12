# Building an Editor Viewport

Show a document that changes while the avatar moves, and ask what is under the pointer.

## Overview

The editor services know about models, frames and pixels. They know nothing about recipes, projects, undo or export: the host owns those and identifies each state of its document with a `UInt64` revision that only goes up.

| The host | VRMMetalKit |
| --- | --- |
| builds a ``VRMModel`` for a revision | patches or replaces the live model |
| says which revision a change is | says which revision a frame shows |
| maps triangles to its own objects (optional) | returns the mapped object with each hit |

All lengths are metres. World space is +Y up and VRM 1.0 avatars face +Z. Pixels have their origin at the top left and count drawable pixels, not points. Left and right are the avatar's own.

### Apply a revision

```swift
let renderer = VRMRenderer(device: device, config: config)
let viewport = try VRMEditorViewport(device: device, colorPixelFormat: config.colorPixelFormat)
let session = VRMPreviewSession(renderer: renderer, model: model, revision: 1, viewport: viewport)

// One step of a slider drag.
try session.update(revision: 2) { editor in
    editor.mutateMaterial(at: hair) { $0.baseColorFactor = tint }
}

// The whole document, rebuilt on a background task.
let outcome = try await session.submit(revision: 3) { try await buildModel(document) }
```

`update` carries one change and `submit` carries everything. A build that started before an `update` does not contain that change, so it is discarded when it finishes. The host's next full build must include the change. That covers visibility too: nodes and primitives are shown or hidden as in the submitted model.

``VRMPreviewOutcome`` says what happened:

- `unchanged`: the build equals what is on screen.
- `patched`: the live model received only what differs. Other GPU resources, the pose, expressions and camera stay.
- `replacing(reason:)`: the structure differs, so the new model takes over at the next `prepareFrame()`, or the one after if another change is being applied at that moment. Pose, expressions, gaze settings and the selection carry over where the new model has a counterpart.
- `superseded`: a newer revision arrived first.

When ``VRMRenderer/enableSpringBone`` is on, `prepareFrame()` settles strands after a replacement or a patch that moves bind poses or spring chains. With simulation off, replacement strands keep the pose supplied by the build.

An error or a cancelled task leaves the last valid avatar on screen. Keep using `session.model` rather than the model you passed in, because a replacement changes it.

### Draw, and identify what was drawn

On the render thread, for each frame:

```swift
session.prepareFrame()
viewport.draw([renderer], to: color, depth: depth,
              commandBuffer: commandBuffer, renderPassDescriptor: pass)
if let frame = renderer.lastDrawnFrame {
    shownRevision = session.hostRevision(of: frame)
}
```

``VRMDrawnFrame`` holds the model instance, its ``VRMModelRevision`` and the exact camera matrices. Hits and captures carry one too, so a late answer can be matched with the document state it describes.

### Query a hit

```swift
viewport.setSourceMap(map, for: session.model)      // optional
viewport.requestHit(at: [x, y]) { hit in … }        // returns at once
```

The next frame drawn answers the request, on a Metal completion thread. The CPU never waits for the GPU. Only the newest request survives until that frame. ``VRMSurfaceHit`` describes the surface as displayed, after morphs, skinning, alpha cutouts and depth testing: node, mesh, primitive, material, triangle, barycentrics, UV, world position and joint influences. Use ``VRMModel/springs(moving:)`` to find the spring chain.

``VRMEditorViewport/blendedSelectionPolicy`` decides between translucent layers under one pixel. By default the layer that contributes most to the final colour wins, so a faint hair margin does not take a click meant for the skin behind it.

A ``VRMSurfaceSourceMap`` belongs to one model instance. Set it for a built model before returning that model from `submit`; the session carries it over when it patches the live model instead. Set a new one when an `update` changes which triangles belong to what.

### Set the review camera

```swift
let camera = VRMReviewCamera.framing(session.model, .leftProfile)
camera.apply(to: renderer, viewport: [width, height])
let scale = camera.metresPerPixel(viewport: [width, height])
```

The projection is orthographic, so the scale is the same across the image. The floor sits at the same height in every view.

### Inspect

Set ``VRMViewportOverlay/options`` and ``VRMViewportOverlay/selection`` on `viewport.overlay`. With no options, no selection and no pending query, `draw` encodes the same commands as `drawOffscreen`.

### Capture a frame

```swift
let capture = try VRMFrameCapture(device: device, width: 1024, height: 1024, config: config)
let live = try capture.capture([renderer], viewport: viewport)
let saved = try capture.capture([reloadedRenderer])
let difference = VRMFrameDifference(live, saved)
```

A capture does not advance the simulation. Pass a ``VRMCaptureLayer`` to see a single shading term, which locates the pass behind a difference.

### Review springs repeatably

Create the renderer with `RendererConfig(synchronousSpringBone: true)`:

```swift
let review = try VRMSimulationReview(renderer: renderer, motion: .headTurn)
review.seek(to: 90)                     // the same result every time
let comparison = try review.compare()   // authored setup against VRMMetalKit's added colliders
```

Findings name the frame, spring, joint, measured value, ``VRMSimulationTolerances`` limit and a cause. `solver` means the runtime broke a constraint. `authoredSetup` means the file's weights, rest pose or collider groups are at fault. `runtimeAugmentation` means a collider that VRMMetalKit added is, and other runtimes will not show the problem. `undetermined` means the recording cannot tell, for example when the motion brings one of the file's colliders to where a strand cannot get clear of it, or pushes it into another.

## Limitations

- ``VRMEditorViewport`` runs in the simulator. Physical devices need shader barycentric coordinates (Apple7, such as A14 or M1, or newer). A pixel covered by more than 4,096 layers returns `nil`, with a log message. Picking tests the pixel centre once, so under MSAA a partly covered edge pixel can answer for its neighbour.
- Frames drawn through the compositor or with several views are not recorded for picking.
- The selection outline, bones and colliders draw on top of nearer surfaces. UV and weight fills are hidden by them.
- A replacement drops attached cosmetics. Attach them again to `session.model`.
- Settling strands happens inside `prepareFrame()`. Lower ``VRMPreviewSession/replacementWarmupSteps`` if that call takes too long.
- An edit that switches a block-compressed texture between opaque and cutout use keeps the loaded mip levels. RGBA8 textures are refiltered as the loader would.
- A review covers the avatar's own springs, not those of attachments. Penetration and stretch are measured from joints, not from the rendered hair surface.

## Try It

`VRMEditorReview` runs all of this on a file and writes captures, a movie and JSON measurements:

```bash
swift build -c release --product VRMEditorReview
.build/release/VRMEditorReview workflow avatar.vrm --out review
.build/release/VRMEditorReview parity avatar.vrm --against exported.vrm --out review
.build/release/VRMEditorReview movie avatar.vrm --motion head-turn --out review
.build/release/VRMEditorReview review avatar.vrm --out review
.build/release/VRMEditorReview benchmark avatar.vrm --out review
```

`Examples/EditorHost` is a host that feeds VRMAuthorKit's `PreviewGLTFPackage` to a session. It depends on both packages. VRMMetalKit does not depend on VRMAuthorKit.

## Topics

### Live Document

- ``VRMPreviewSession``
- ``VRMPreviewOutcome``
- ``VRMPreviewStatistics``
- ``VRMModelRevision``
- ``VRMStagedEdit``
- ``VRMStagedEditError``

### Viewport

- ``VRMEditorViewport``
- ``VRMDrawnFrame``
- ``VRMSurfaceHit``
- ``VRMSurfaceSpring``
- ``VRMSurfaceSourceMap``
- ``VRMBlendedSelectionPolicy``
- ``VRMViewportOverlay``
- ``VRMInspectionOptions``
- ``VRMSurfaceSelection``
- ``VRMReviewCamera``
- ``VRMEditorViewportError``

### Captures and Simulation Review

- ``VRMFrameCapture``
- ``VRMCaptureLayer``
- ``VRMCapturedFrame``
- ``VRMFrameDifference``
- ``VRMSimulationReview``
- ``VRMReviewMotion``
- ``VRMReviewPose``
- ``VRMSimulationRecording``
- ``VRMSimulationFinding``
- ``VRMSimulationComparison``
- ``VRMSimulationTolerances``
- ``VRMSimulationReviewError``
