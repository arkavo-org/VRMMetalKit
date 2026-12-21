# SpringBone wind setup

Wind runs in `.vrm1Fixed60`, the production default, with either collision policy. Raw `.vrm1Reference` playback always sends zero wind to the solver. Changing the collision policy alone cannot enable wind in raw playback.

## Configure and animate wind

Enable SpringBone on the renderer. After loading a model, set its wind parameters before the first simulation step. The following example uses a 0.3 m/s wind in the positive world X direction, as in the [directional drift test](../Tests/VRMMetalKitTests/SpringBoneWindBehaviorTests.swift).

```swift
import VRMMetalKit

func configureWind(renderer: VRMRenderer, model: VRMModel) {
    renderer.enableSpringBone = true
    renderer.springBoneIntegrationMode = .vrm1Fixed60
    guard var params = model.springBoneGlobalParams else { return }
    params.windAmplitude = 0.3
    params.windDirection = SIMD3<Float>(1, 0, 0)
    params.windFrequency = 1
    params.windPhase = 0
    model.springBoneGlobalParams = params
}

func advanceWind(model: VRMModel, elapsedSeconds: Float) {
    model.springBoneGlobalParams?.windPhase += elapsedSeconds
}
```

Call `advanceWind` once per presented pose before drawing or advancing the simulation. Pass the time since the previous pose, including frames with no physics tick. For offline playback, use the same interval as `renderer.simulationDeltaTime`. The solver interpolates phase at each fixed tick. At 30 fps it samples two ticks per frame.

- Use a unit vector for `windDirection`. Normalize nonzero inputs before assigning them.
- Set `windAmplitude` to zero to turn wind off. Hold `windPhase` constant for a steady wind. At phase zero the gust factor is **0.85**.
- Increase `windFrequency` for faster gusts. It scales the phase of two sine terms, so it does not specify a single cycle rate in Hz.

## How much wind reaches a joint?

[SpringBoneReferenceSupport.swift](../Sources/VRMMetalKit/SpringBoneReferenceSupport.swift) evaluates the gust on the CPU using the interpolated phase for the current tick.

```swift
let windTime = globalParams.windFrequency * phase
let gust = 0.85 + 0.15 * sin(0.5 * windTime) + 0.045 * sin(1.3 * windTime)
let wind = globalParams.windDirection * (globalParams.windAmplitude * gust)
```

The gust factor stays within 0.655–1.045, so gusts preserve the direction of a positive wind. [SpringBoneReference.metal](../Sources/VRMMetalKit/Shaders/SpringBoneReference.metal) scales ambient wind (and automatic locomotion airflow) by each chain's `VRMSpring.windScale` (`chain.windScale`), rather than gating exposure on authored `dragForce`. Low-drag chains such as ribbon ends therefore receive full wind by default.

| `VRMSpring.windScale` | Wind exposure |
| --- | --- |
| `nil` (default for hair, ribbons, cloth) | Full (`1.0`) |
| `nil` (legacy `bust` springs) | None (`0.0`) |
| `0.0` (including imported `adultMotion` tissue chains at load) | None |
| `0.5` | Half |
| `1.0` | Full |

The shader adds `windScale × (wind + airflow) × deltaTime` to the predicted tail **once per 1/60 s tick** before length projection and contacts. At phase zero with zero locomotion velocity, the example contributes 4.25 mm per tick at full exposure (`windScale = 1.0`) before constraints. Actual displacement also depends on inertia, stiffness, length, travel limits and contacts.

Set amplitude directly in m/s. Remove any inverse-timestep or presentation-rate scaling from older integrations. Tune against the intended model and pose with an otherwise identical zero-wind run.

## Troubleshooting

If a chain stays still, check the integration mode, `enableSpringBone`, active quality tier, model spring data, direction, amplitude and `VRMSpring.windScale`. For chains whose effective `windScale` is `0.0` (such as bust or `adultMotion` tissue chains by default), raising amplitude has no effect until `windScale` is set to a positive value. If gusts vary with frame rate, verify that the host advances phase only once per pose using actual elapsed time.

For temporary gusts and other runtime inputs, see the [SpringBone physics article](../Sources/VRMMetalKit/VRMMetalKit.docc/Articles/SpringBonePhysics.md#runtime-controls) and the [2.0 migration guide](MIGRATING_TO_2_0.md#springbone).
