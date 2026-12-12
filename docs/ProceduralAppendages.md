<!-- Copyright 2026 Arkavo. Licensed under the Apache License, Version 2.0. -->
# Procedural ears and tails

An application chooses a state, intensity and speaker direction. VRMAppendageController drives named transforms on a single VRMModel. SpringBone continues to simulate the flexible segments. The application can use its own face expressions, dialogue and gaze independently.

## Author a rig

Give each movable ear a unique control under the head. Parent its spring chain to that control. Do the same for the tail under the hips. For a separate tip flick, add a curl control downstream of the last simulated segment and weight the distal geometry to it. Set the pivot at the base of the curl. Weight the attachment seams to the head or hips so they stay in place. No extra VRM extension is required.

Map only parts present on the model. A left ear and a right ear need separate nodes. Bind by exact node name. A missing name, duplicate, humanoid bone, simulated joint or constraint target throws a binding error. Reserve those control nodes exclusively for this controller. Recreate the binding when the avatar, hierarchy, constraints or spring configuration changes. The controller works on the host model. Separate runtime attachments have their own node graphs.

## Drive a frame

Create the controller once after loading. This example assumes a tail curving toward the avatar's right, with local +Y up and +Z forward. Names come from your asset. The angle limit bounds the magnitude of the local rotation relative to the initial bind pose.

```swift
let gestures = try VRMAppendageController(model: model, controls: [
    .leftEar: .init("EarLeftControl"),
    .rightEar: .init("EarRightControl"),
    .tail: .init("TailBaseControl", limitDegrees: 24),
    .tailTip: .init("TailCurlControl", limitDegrees: 28)
])
renderer.enableSpringBone = true
```

On the animation executor, apply the body and face pose first. Then run the following once per frame before rendering and spring simulation. Supply elapsed seconds from the frame clock.

```swift
gestures.update(state: .listening, deltaTime: deltaSeconds,
                intensity: 0.85, speakerDirection: -0.6)
model.updateNodeTransforms()
```

Use negative speaker values for the avatar's right and positive for its left. A change of speaker eases the ears across. Call `gestures.reset()` followed by `model.updateNodeTransforms()` when relinquishing control. Reset affects only the mapped local rotations and gesture clock. Physics may take additional frames to settle.

For differently oriented controls, supply a unit quaternion as `basis` on each control. It rotates the gesture axis into the control's local bind space. For example, a half turn about Y reverses the direction of a Z-axis curl. Preview the result and adjust limits for the mesh and its colliders.

| State | Ears | Tail |
| --- | --- | --- |
| idle | Staggered twitches | Slow sway |
| curious | Prick forward | Lift and curl |
| happy | Upright with bounce | Wave |
| angry | Flatten back | Rapid flick |
| sad | Droop outward | Lower |
| surprised | Snap upright | Lift and uncurl |
| listening | Follow speaker | Return to rest |
| thinking | Tilt asymmetrically | Small movement at the base, flick at the tip |
