<!-- Guidance for .github/workflows/claude-code-review.yml, read from the base branch. -->

# Review guidance: VRMMetalKit

Read CLAUDE.md and, for the area changed, docs/adr/.

- Buffers, counts and layouts that describe the same mesh must change together, on the CPU, on the
  GPU and across the triple-buffered frames. Check resize, reload and release of CPU copies.
- Swift structs shared with Metal must match the shader's layout. Buffer and texture indices are
  declared in `ResourceIndices` (`StrictMode.swift`).
- Shaders are not built by SwiftPM. A `.metal` change needs the rebuilt metallibs for every platform
  in the same pull request.
- SpringBone: the host and shader predicates must agree on when a chain is active, and behavior
  that VRM 0.x and VRM 1.0 models rely on by default must not change silently.
- Command queues inside the VRMMetalKit module come from `MetalQueueFactory.makeCommandQueue`.
- Many tests skip without a GPU. Say so if a change depends on tests that CI does not run.
