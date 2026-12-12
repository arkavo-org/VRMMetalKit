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
| mischievous | Hold an asymmetric tilt | Hold a question mark |
| flirtatious | Staggered twitches | Curl inward, sweep outward and flick twice |
| cute | Lift and twitch | Perk up, bounce and spring back |

## Articulated upper tail

For a flexible hook, map five successive controls along the upper half of the tail. Keep the lower tail under the hips or an inertial chain. Place a short SpringBone chain **after** the curl control for secondary follow-through. Blend the skin across adjacent controls. Give the last ring some direct influence from the curl control so physics cannot completely cancel a short flick.

```swift
let gestures = try VRMAppendageController(model: model, controls: [
    .leftEar: .init("EarLeftControl"),
    .rightEar: .init("EarRightControl"),
    .tail: .init("TailBaseControl", limitDegrees: 10),
    .tailLift: .init("TailLiftControl", limitDegrees: 16),
    .tailRoll: .init("TailRollControl", limitDegrees: 20),
    .tailBend: .init("TailBendControl", limitDegrees: 28),
    .tailTip: .init("TailCurlControl", limitDegrees: 50)
], seed: 725)
```

The three middle controls are optional as a group. Including any one requires mapping all five tail controls. The caller supplies controls in anatomical order. Bindings validate names and joint ownership. They do not infer anatomy or verify ancestry.

Sweep is distributed in local increments of 10%, 15%, 25%, 25% and 25%. These sum to 10%, 25%, 50%, 75% and 100% down the chain. Flexion is concentrated toward the hook. Each segment samples the same gesture clock at a different delay. An additional bend travels up the shaft and back through the hook. Its five weights sum to zero so it can translate the hook without forcing the tip to rotate by the same amount. The depth axis follows the hook through 180 degrees. Adjust each control basis for a different rest shape.

| State | First cycle | Per-segment delay | Action |
| --- | --- | --- | --- |
| idle | 10 s | 80 ms | Sweep, lift, hold, flick, reverse, double flick, shallow loop, release |
| flirtatious | 6.2 s | 80 ms | Delayed lift, inward curl, hold, slow outward sweep and double flick with an occasional figure eight |
| cute | 2.6 s | 48 ms | Perk, two quick unequal flicks, bounce, straighten, elastic return |
| mischievous | Sustained | Blended entry | Asymmetric ears and a raised question mark |

The first cycle is a fixed cue for synchronizing a glance or head tilt. Keep calling update with the same state as long as it is active. Subsequent cycles vary in length by up to 9% and in amplitude from 86% to 100%. The spacing between gestures also varies within the cycle while the endpoints stay fixed. A seed makes variations reproducible for capture. Omit it for a random seed per controller. Reset rewinds the seeded sequence. The host owns gaze, facial expressions, props and body motion.
