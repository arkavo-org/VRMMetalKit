# SpringBone Physics Guide

## Enable secondary motion

```swift
let renderer = VRMRenderer(device: device)
renderer.enableSpringBone = true
renderer.loadModel(model)
```

Use the [SpringBone API guide](../Sources/VRMMetalKit/VRMMetalKit.docc/Articles/SpringBonePhysics.md) for contact setup, wind, movement, travel limits and completed-frame diagnostics. The [2.0 migration guide](MIGRATING_TO_2_0.md#springbone) lists removed APIs.

## Compare playback against the VRM algorithm

```swift
let config = RendererConfig(synchronousSpringBone: true)
let renderer = VRMRenderer(device: device, config: config)
renderer.enableSpringBone = true
renderer.springBoneIntegrationMode = .vrm1Reference
renderer.springBoneCollisionPolicy = .standard
renderer.simulationDeltaTime = 1.0 / 60.0
renderer.loadModelWithoutWarmup(model)
```

The [VRMC_springBone 1.0 reference algorithm](https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_springBone-1.0/README.md#springbone-algorithm) advances once per input delta. For a production comparison keep the same initial state, select `.vrm1Fixed60` and pass the actual interval between presented poses. Compare frames at matching accumulated simulation ticks. To measure the additional effect of protection, repeat with `.enhanced`.

Set `simulationDeltaTime` for each recorded frame to replay its exact raw timestep, including intervals longer than 1/30 s. Without an override, synchronous playback uses 1/60 s. Live playback caps a single raw step at 1/30 s after a stall. Fixed playback accumulates elapsed time and processes up to 60 ticks per update.

## Choose collision eligibility

| Chain | Authored groups | Generated body | Neighbors | Props and runtime floor |
| --- | --- | --- | --- | --- |
| Hair, skirts, sleeves, accessories | In listed order | Yes | Yes | Yes |
| Excluded internal chains | In listed order | No | No | No |

This table describes enhanced playback with augmentation enabled and available group slots. A spring with no authored groups has no authored collisions. An explicit `excludeSyntheticColliders` setting overrides the metadata and name defaults. Configure it before loading or commit an edit before settling again. Keep body spacing independent of contact exchange.

## Diagnose penetration

Check the collider group list and order first. Compare joint positions against each collider in the same coordinate space and include the joint hit radius. Measure penetration and the correction at that tick separately from the difference between two complete trajectories. A past collision can change a swinging tip’s direction long after the two bodies separate. Check segment interiors and the rendered mesh as well as the endpoints.

For a moving camera or a crowd, use the asynchronous renderer and consume only completed snapshots. For a deterministic replay, enable synchronous SpringBone and set the time interval explicitly. A full trace stores every presentation update, so clear it after the measurement.
