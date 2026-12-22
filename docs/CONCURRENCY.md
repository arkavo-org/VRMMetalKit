# Concurrency and Thread Safety Guide

Drive each `VRMRenderer` from one thread. You can animate its `VRMModel` from
another thread, because the renderer and `AnimationPlayer` share the model's
lock. Everything else needs the confinement described below.

## Thread safety by type

| Type | Concurrent use | Rule |
|------|----------------|------|
| `VRMModel` | Coordinated by a lock | `AnimationPlayer` and `VRMRenderer` take the lock for you. Wrap direct access to nodes, meshes and materials in `withLock(_:)`. |
| `AnimationPlayer` | Partly locked | `load`, `play`, `pause`, `stop`, `seek`, `speed` and `update` may be called from different threads. Set `isLooping`, `applyRootMotion` and `lookAtController` on the thread that calls `update`. |
| `VRMRenderer` | One thread per instance | `draw(in:...)` is `@MainActor`. Use `drawOffscreen`, `drawComposite` or `encodeCompositorViews` from any single thread. |
| `VRMRenderEngine`, `VRMCrowdRenderer` | One thread per instance | They drive the renderers of their avatars from the calling thread. |
| `VRMExpressionController` | Not synchronized | Write weights on the thread that draws. `blink()` and `speak(duration:)` use timers that change weights on the main thread, so draw there if you use them. |
| `VRMExpressionMixer` | Main thread only | Uses `Timer`. |
| `VRMPipelineCache` | Safe | Internally locked. |

`@unchecked Sendable` on these types lets you store them in `Sendable`
contexts. It does not make them safe to call from several threads at once.

## The model lock

The lock is not recursive. Code inside `model.withLock` deadlocks if it calls
anything that takes the lock again:

- another `withLock`, `edit(_:)` or `markMaterialsModified()`
- `setLocalRotation`, `getLocalRotation`, `setHipsTranslation` or `getHipsTranslation`
- `AnimationPlayer.update` or any draw method

Call those directly. They lock for themselves.

```swift
model.withLock {
    model.nodes[headIndex].rotation = simd_quatf(angle: 0.1, axis: [0, 1, 0])
}
```

The renderer holds the lock while it encodes the model's draw commands. An
animation update that arrives during encoding waits for it to finish.
`drawComposite` holds the locks of all its avatars from the start of compute
encoding to the end of render encoding, so the wait grows with crowd size.
The renderer waits for a free in-flight frame slot before it takes any lock.
Waiting for that slot does not block animation threads.

`RendererConfig.synchronousSpringBone` is the exception. It waits for the
SpringBone GPU work while holding the lock. Use it for offline rendering.

Keep your own critical sections short. Work done inside `withLock` delays
the next frame.

## Patterns

### Load in the background, draw on the main thread

`VRMModel.load` runs off the main actor.

```swift
let model = try await VRMModel.load(from: url, device: device)
renderer.loadModel(model)
```

### Animate and draw on one thread

This is the simplest arrangement and has no lock contention.

```swift
player.update(deltaTime: deltaTime, model: model)
player.applyMorphWeights(to: renderer.expressionController)
renderer.drawOffscreen(to: color, depth: depth,
                       commandBuffer: commandBuffer,
                       renderPassDescriptor: pass)
commandBuffer.commit()
```

### Animate on another thread

Update the pose anywhere. Apply morph weights on the drawing thread, because
the expression controller has no lock.

```swift
// Animation queue
player.update(deltaTime: deltaTime, model: model)

// Render thread
player.applyMorphWeights(to: renderer.expressionController)
renderer.drawOffscreen(to: color, depth: depth,
                       commandBuffer: commandBuffer,
                       renderPassDescriptor: pass)
commandBuffer.commit()
```

## Patterns to avoid

- **Two render loops on one renderer.** A preview calling `draw(in:)` while a
  compositor thread calls `encodeCompositorViews` corrupts per-frame state.
  Create a second `VRMRenderer`.
- **Changing renderer properties during a draw.** `viewMatrix`,
  `projectionMatrix`, lights and quality settings are read while encoding. Set
  them on the drawing thread.
- **Holding back command buffers.** Each frame keeps one of three in-flight
  slots until its command buffer completes. With three uncommitted buffers
  outstanding, the next draw blocks forever.

## Metal objects

Command queues are thread-safe. Command buffers and encoders are not, so use
each one from a single thread at a time.

## Testing

Run the concurrency tests under Thread Sanitizer:

```bash
swift test --sanitize=thread --disable-sandbox \
  --filter 'CompositeModelLockTests|VRMRendererOffscreenThreadSafetyTests|ConcurrencyStressTests'
```

Pass `--sanitize=thread` directly, not through `-Xswiftc`.
