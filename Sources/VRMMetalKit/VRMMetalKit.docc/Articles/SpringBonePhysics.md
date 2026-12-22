# SpringBone Physics

Secondary motion for hair, accessories, and clothing, simulated on the GPU.

## Overview

One Metal integrator implements the VRM 1.0 SpringBone algorithm. Each chain advances from root to tip. The solver carries inertia in center space, applies stiffness and gravity, projects the tail to the live bone length and evaluates authored colliders in the order listed by the spring. Every colliding contact is followed by another length projection. Repeated collider references remain significant.

## Playback

| Setting | Production default | Raw conformance |
| --- | --- | --- |
| `springBoneIntegrationMode` | `.vrm1Fixed60` | `.vrm1Reference` |
| `springBoneCollisionPolicy` | `.automatic` selects `.enhanced` | `.automatic` selects `.standard` |
| Time | Accumulated 1/60 s ticks | One step per positive frame delta |
| Extra inputs | Wind, character velocity and braking | Authored forces and VRM external force |

Enable ``VRMRenderer/enableSpringBone`` to run physics. Override either setting independently to isolate timing or collision effects. For example, compare `.standard` and `.enhanced` at fixed cadence using identical inputs, including the load pose and warmup history.

Set ``VRMRenderer/simulationDeltaTime`` to replay an explicit timestep. Raw playback uses that value unchanged. Without an override, synchronous playback uses 1/60 s. Live playback caps the raw step at 1/30 s and passes the full elapsed interval to the fixed-step accumulator.

In fixed playback at 90 Hz some presentation frames have no simulation tick. At 30 Hz two ticks are due per frame. The solver samples root, parent, center and collider transforms at the actual tick times, retaining the fractional remainder. After a stall it processes at most 60 ticks and drops older whole ticks. Interpolation cannot reconstruct animation events that fall entirely between input samples. Supply a pose per simulation tick for exact offline comparisons.

All active quality tiers preserve the same timestep and authored parameters. They change the amount of conservative CPU contact culling. `.off` suspends integration. Call ``VRMRenderer/resetPhysics()`` after a discontinuous pose change to seed the next update from that pose.

## Configuration on disk

Spring configuration is authored as part of the VRM file, under the `VRMC_springBone` glTF extension. The loader parses it into ``VRMSpringBone`` (the top-level container), ``VRMSpring`` (one chain of joints), ``VRMSpringJoint`` (the per-joint parameters such as stiffness, drag, gravity, and hit radius), and ``VRMCollider`` shapes referenced through ``VRMColliderGroup``. At model load the renderer translates these spec types into the GPU-side buffers in ``SpringBoneBuffers`` and uploads them once.

## Colliders

Sphere and capsule colliders are selected by the authored group lists. Extended colliders support planes and containment. Use `model.setFloorPlane(at:)` or `model.setFloorPlane(arkitTransform:)` for a runtime floor and `model.removeFloorPlane()` to clear it. Runtime floors only affect eligible chains under enhanced protection.

## Runtime controls

Most applications never touch the spring system at runtime: it is configured at load and stepped automatically. For transient effects — a wind gust, an impact, a jump landing — use ``VRMRenderer/applySpringBoneForce(gravity:wind:duration:)``. The `gravity` channel is an additive *external force* (VRMC_springBone-1.0 `model.ExternalForce`) layered on top of each joint's spec-scale `gravityDir · gravityPower`; it overrides the external force and/or wind for `duration` seconds and then restores the external force to zero and clears the wind amplitude. Either input can be `nil` to leave that channel untouched.

```swift
// Apply a 2-second wind gust while keeping default gravity.
renderer.applySpringBoneForce(
    gravity: nil,
    wind: simd_float3(2.5, 0, 0),
    duration: 2.0
)
```

On the async (shared command-buffer) path, a still chain sleeps after ``VRMRenderer/springBoneSleepDelayFrames`` consecutive frames under ``VRMRenderer/springBoneSleepThreshold`` (defaults 5 frames at 1 mm/s). Sleeping chains skip integration until a wake condition fires (root motion, a reachable collider moving, a global param change). The sync/offline path never sleeps, so conformance renders stay bit-deterministic. Set the threshold to `0` to pin the gate off for A/B; raise the delay to make settle slower. ``VRMRenderer/wakeAllBones()`` forces every chain awake on the next update.

## External and cross-avatar colliders

Call ``VRMRenderer/setExternalColliders(spheres:capsules:)`` with world-space shapes before simulation. Each call replaces the previous set. An empty call clears it. Up to eight spheres and eight capsules are available independently of the six neighboring avatars. Only eligible chains wake on these inputs.

For a crowd, set up each renderer before warmup and join a shared group after loading the model.

```swift
renderer.springBoneIntegrationMode = .vrm1Fixed60
renderer.springBoneCollisionPolicy = .enhanced
renderer.simulationDeltaTime = 1.0 / 60.0  // Use the actual presentation interval.
renderer.loadModelWithoutWarmup(model)
renderer.enableSpringBone = true
renderer.warmupPhysics(steps: 30)
renderer.joinContactGroup(group)
```

Update all characters' poses and body responses, then call `group.exchange()` once before simulating the frame. Each avatar receives up to six nearest neighbors. A member's `setContactResponseScale(_:in:)` controls how firmly its body pushes other members' springs. Zero makes that body a ghost. Use `leaveContactGroup(_:)` when removing a participant.

All integration modes accept neighbor spheres and capsules with `.enhanced`. Only generated colliders on the wearer use swept collision. Neighbor contacts are discrete, so changing nearest partners cannot sweep an old partner across the scene. The reference modes sample one neighbor snapshot per presentation frame, including when multiple fixed ticks are due. `.standard` ignores the group. External props also use discrete contact. Body-level spacing remains the host’s responsibility.

Neighbor contact includes the forearms and hands. Hand capsules follow the current finger pose. During a close pass, enhanced protection can rotate a hanging arm forward to clear a nearby avatar, including a fitted sleeve with no cloth springs. The solver limits the rotation if it would push the hand into a neighboring torso. The same correction applies to authored finger colliders, skinned meshes and rigid objects held in the hand. The renderer restores the animation pose after encoding each pass. The response follows each neighbor's firmness and clears on the next exchange after separation.

Set `excludeSyntheticColliders` on internal springs or fitted locks before warmup to retain authored collisions and skip generated and foreign bodies. VRMAuthorKit exports with `extras.adultMotion.chains` do this automatically when the spring name, first joint pair and tissue region agree. Motion from the animated parent still drives the spring. Hair and garment chains retain protection.

For wearable hair or other attached cosmetics, apply per-chain overrides on the attachment before calling `loadModel(_:)` or `warmupPhysics(steps:)` using ``VRMModel/setSpringBoneExcludeSyntheticColliders(_:for:springNamed:)`` (or ``VRMModel/updateSpringBone(for:_:)``):

```swift
let handle = try model.attachHairCosmetic(hairAsset)
model.setSpringBoneExcludeSyntheticColliders(true, for: handle, springNamed: "FrontShoulderLock")
renderer.loadModel(model)
```

An excluded spring, including a legacy spring whose name contains `bust`, uses only its listed local collider groups. An empty list contributes no authored contacts. For a cosmetic, ``VRMCosmeticColliderBinding`` independently selects authored host contacts. Use ``VRMCosmeticColliderBinding/cosmeticOnly`` to omit those as well.

### Rest-pose preservation and warm-up diagnostics

At seed time, enhanced protection records per-joint resting clearance limits against the wearer's generated outside spheres and capsules. When a hair or cloth lock already clears the solid body surface and the chain's authored colliders for that body region at rest, its effective synthetic collision radius is capped to the resting clearance so fitted locks (such as front hair hanging in front of a shoulder) are not pushed outward on frame 1 while retaining swept limb protection during movement.

After `loadModel(_:)` or `warmupPhysics(steps:)`, inspect ``VRMRenderer/latestSpringBoneWarmupDisplacements`` to see any chains that moved significantly (`>= 5 mm`) during warm-up together with the responsible synthetic collider (`colliderIndex`, `colliderNodeName`, `colliderShape`, `colliderRadius`, and `correctionDistance`) and matching `segmentIndex`.

When a nonempty crowd snapshot cannot be applied, the solver logs one warning per reason per model. Standard collision policy disables crowd contact. Enhanced contact requires a free group slot, which layouts with 30 or more authored groups cannot reserve.

## Procedural collider augmentation (#309)

VRM files rarely include colliders for every body part that animated geometry can reach, which leads to hair sinking into the forehead, skirt panels clipping through thighs, or sleeves passing through arms. To close the most common gaps, the loader can synthesize additional colliders at load time from bone positions and a stored head-radius estimate.

This behaviour is controlled by ``VRMLoadingOptions/augmentSpringBoneColliders`` (default `true`). The flag is purely additive: authored colliders are never mutated or removed. Set it to `false` to restore authored-only colliders — useful when A/B-testing a newly rigged model or bisecting a physics regression.

```swift
// Authored-only colliders — disable augmentation.
let options = VRMLoadingOptions(augmentSpringBoneColliders: false)
let model = try await VRMModel.load(from: url, device: device, options: options)
```

### What is synthesized

**Forward head/brow capsule.** A single capsule oriented along the forward axis of the head bone, sized from the model's stored head-reference radius. It closes the persistent front-hair-into-forehead clipping (#309 primary repro).

**Lateral skull sphere.** One midline sphere lifted toward the cranium, giving the head lateral coverage the brow capsule cannot reach (temple side-bang strands).

**End-to-end leg capsules.** One capsule per leg spanning from the upper-leg to the ankle joint. These substantially reduce skirt-panel-into-thigh clipping (peak penetration drops from roughly 23 mm to roughly 10 mm in the worst dynamic case and is never worse), though a single-frame transient can remain during fast leg swings.

**Lower-arm→hand capsules and palm spheres (#321).** Forearm capsules plus one sphere capping each palm, so a slow hand gesture into the chest ribbon, hair, or skirt collides instead of interpenetrating.

**Torso and upper-arm capsules.** One capsule over the spine→chest segment and one per upper arm, closing the hair-into-chest/breast and hair-into-upper-arm gap. Their radii floor at the model's own authored collider hints (an authored chest sphere still wins), so they hug the body rather than reading as an invisible forcefield.

### Contact scope

Only the wearer’s generated sphere and capsule colliders use continuous collision detection. Authored colliders retain discrete projection. Enhanced garment contact can also test spans between adjacent joints and chords between neighboring skirt chains. When protection makes no correction, it leaves the reference trajectory and velocity history unchanged.

During thigh flexion, enhanced protection also checks skinned vertices on connected lower-body panels and their waistband against generated thigh capsules. The renderer runs compute skinning on affected streams even when general compute skinning is disabled. This correction affects rendered positions only. Hanging skirts and `.standard` playback retain their original skinning path.

### Known limitation

Models whose authored VRM file already contains 32 or more collider groups cause augmentation to be skipped entirely, because the GPU-side group-bitmask is 32 bits and at least one slot must remain free for the synthetic group. Up to 31 authored groups are supported.

## Environmental inputs

In `.vrm1Fixed60` playback, set `windDirection`, `windAmplitude` and `windFrequency` on `model.springBoneGlobalParams` and advance `windPhase` using elapsed time. Set `dragMultiplier` above one for temporary braking and restore it to one when finished.

### Per-spring wind and airflow exposure

Each spring's exposure to ambient wind and relative locomotion airflow is controlled by ``VRMSpring/windScale`` (instead of being gated by authored `dragForce`). Leave `windScale` at `nil` to use the default (`1.0` for hair, ribbons, and cloth; `0.0` for legacy `bust` springs and imported `extras.adultMotion.chains` body-tissue springs), or assign an explicit non-negative scale per spring (for example `0.0` to shield a stiff lock or `> 1.0` for a light streamer).

### Locomotion airflow and inertia

Set ``VRMRenderer/characterVelocity`` to the character's world-space locomotion velocity in metres per second. On each fixed 60 Hz tick, the solver computes the unrepresented portion of that velocity — subtracting animated world root travel for chains without a `center` node (which inherit world-space Verlet drag directly from root motion, avoiding double-counting), while preserving relative airflow for chains anchored in a moving `center` space (so in-place and root-translated runners behave identically) — and derives two inputs:

1. **Acceleration inertia** from the slew-limited per-tick change in unrepresented velocity, which vanishes at steady speed and provides natural follow-through on acceleration and braking.
2. **Relative locomotion airflow**, controlled by ``VRMRenderer/springBoneLocomotionAirflowMode`` (default `.automatic`): a smoothstep-ramped quadratic aerodynamic drag curve with turbulent gusting that stays gentle at walking speeds (`~1.3 m/s`), streams hair and ribbons dynamically during running (`~4.1 m/s`), and superposes linearly with ambient `wind`.

Hosts that drive their own locomotion wind curve can opt out via `renderer.springBoneLocomotionAirflowMode = .disabled` (keeping acceleration inertia and ambient wind), or tune the curve with `.custom(VRMSpringBoneLocomotionAirflow(...))`. Raw `.vrm1Reference` playback ignores ambient wind, `characterVelocity`, locomotion airflow, and `dragMultiplier`.

## Limits stored in the file

The loader reads joint limits from `VRMC_springBone_limit` 1.0 into ``VRMSpringJoint/limit``. Cone, hinge and spherical limits all work, with or without a rotation. Angles are in radians, and an angle of zero allows no swing in that direction. The solver applies the limit after inertia and after each collision. It takes precedence over ``VRMSpringJoint/angleLimit``, which holds the older `VRMC_springBone_extended_collider.angleLimit` value.

VRMAuthorKit can also cap how far the end of a chain moves from its rest position. The loader reads `travelLimitM` and `lengthM` from `extras.springTravelLimits` into ``VRMSpring/tipTravelLimit`` when the spring name, first node and last node match. A `travelLimitM` of zero means no cap. To hold a chain still, give each joint a cone limit of zero. The cap covers the whole chain and scales with the avatar. Joints nearer the root get a smaller share, in proportion to their distance along the chain. If a joint limit and the cap can't both be met, the cap wins. The cap also wins over colliders, so a tight cap can let a leg or arm pass through cloth.

Limits work the same way on attached cosmetics. Data the loader can't use is ignored and listed in ``VRMModel/loadDiagnostics`` or ``VRMCosmeticAsset/loadDiagnostics``.

## Per-chain travel limits and solver position trace

For offline tuning and bounded secondary motion, configure per-chain travel limits via ``VRMRenderer/springBoneChainTravelLimits`` (or ``VRMRenderer/setSpringBoneTravelLimit(_:forChainNamed:)``) using ``VRMSpringBoneChainTravelLimit``:

```swift
// Bound chain 0 to 12° of swing (or 15 mm of chordal travel on its bone sphere).
renderer.springBoneChainTravelLimits[0] = .angle(degrees: 12)
renderer.springBoneChainTravelLimits[1] = .displacement(meters: 0.015)
```

An entry here replaces the chain's authored `tipTravelLimit`. Assign an empty `VRMSpringBoneChainTravelLimit()` to remove the authored cap, or remove the entry to restore it. Joint limits from the file still apply. `maxDisplacementMeters` applies to each segment, so a chain with several joints can move further than that at its end.

Both cadences enforce the tightest authored or runtime limit after collisions and length projection. Linear caps use the live scaled radius. Downstream cones follow the solved parent orientation.

Read `latestSpringBoneSolverSnapshot` for the last completed GPU frame. Its transforms, positions and rotations come from the same tick. Recording is opt-in and retains one sample per presentation update, including the number of executed substeps. An update with no tick carries the prior completed pose. Resetting or replacing the layout invalidates stale readbacks.

```swift
renderer.recordSpringBoneSolverTrace = true
renderer.clearSpringBoneSolverTrace()
// Step offline frames via advanceSimulation(commandBuffer:)...
for sample in renderer.springBoneSolverTrace {
    let tipOffset = sample.chains[0].tipOffsetFromRest
    // Exact signed tip offset in metres relative to the current anchor rest pose.
}
```

### Inspect generated body contacts

Set `renderer.captureSpringBoneReferenceTrace = true` before advancing a frame.
After GPU completion, `renderer.latestSpringBoneReferenceTrace` describes the
last executed tick. At 30 fps, the default solver generally runs two ticks per
frame and records the second. Capture keeps chains awake and reserves space for
one contact per segment and generated collider. Turn it off for timing runs.

Each segment retains its `chainName` and the authored projections in order. Its `bodyContacts`
list covers the wearer's generated outside spheres and capsules from the first
endpoint pass — plus head-attached upper-arm span projections (which record
`timeOfImpact == nil`, set `inflatedRadius` to the solid sweep core, and fold
span displacement into `correctionDistance`) — in solver order, including
optional collider metadata (`colliderNodeName`, `colliderShape`, and
`colliderRadius`). Authored colliders, peers, props, garment segment-span
passes and refinement passes do not add entries. A collider index is local to
the current physics layout.

For each contact, `timeOfImpact` is the fraction along the relative path to
the inflated surface. A discrete projection has no impact time. A fast crossing
can have an impact time and zero correction when the entry surface is out of
reach. Check `fallbackReason` even when `residualDepth` is zero.

`correctionDistance` measures the individual projection. Later contacts can
change the result. Use `residualDepth` and `finalLengthError` to check the
completed pose in metres. Compare `finalTail` and `postProtectionTail` for
the net change, including span, ring and travel constraints.

## Topics

### Spec types

- ``VRMSpringBone``
- ``VRMSpring``
- ``VRMSpringJoint``
- ``VRMCollider``
- ``VRMColliderShape``
- ``VRMColliderGroup``

### GPU layer

- ``SpringBoneBuffers``
- ``SphereCollider``
- ``CapsuleCollider``
- ``SpringBoneGlobalParams``

### Renderer controls

- ``VRMRenderer/applySpringBoneForce(gravity:wind:duration:)``
- ``VRMSpringBoneIntegrationMode``
- ``VRMSpringBoneCollisionPolicy``
- ``VRMSpringBoneLocomotionAirflow``
- ``VRMSpringBoneLocomotionAirflowMode``
- ``VRMSpringBoneWarmupDisplacement``
- ``VRMSpringBoneChainTravelLimit``
- ``VRMSpringTipTravelLimit``
- ``VRMSpringBoneChainSolverSnapshot``
- ``VRMSpringBoneSolverTraceSample``
- ``VRMSpringBoneReferenceSegmentTrace``
- ``VRMSpringBoneBodyContactTrace``
- ``VRMRenderer/characterVelocity``
- ``VRMRenderer/springBoneLocomotionAirflowMode``
- ``VRMRenderer/latestSpringBoneWarmupDisplacements``
- ``VRMRenderer/captureSpringBoneReferenceTrace``
- ``VRMRenderer/latestSpringBoneReferenceTrace``
- ``VRMRenderer/springBoneChainTravelLimits``
- ``VRMRenderer/setSpringBoneTravelLimit(_:forChainNamed:)``
- ``VRMRenderer/latestSpringBoneSolverSnapshot``
- ``VRMRenderer/recordSpringBoneSolverTrace``
- ``VRMRenderer/springBoneSolverTrace``
- ``VRMRenderer/clearSpringBoneSolverTrace()``
- ``VRMModel/setSpringBoneExcludeSyntheticColliders(_:for:springNamed:)``
- ``VRMModel/updateSpringBone(for:_:)``

### Cross-avatar & external collision

- ``VRMRenderer/setExternalColliders(spheres:capsules:)``
- ``VRMRenderer/joinContactGroup(_:)``
- ``VRMRenderer/leaveContactGroup(_:)``
- ``VRMRenderer/setContactResponseScale(_:in:)``
- ``SpringBoneContactGroup``
