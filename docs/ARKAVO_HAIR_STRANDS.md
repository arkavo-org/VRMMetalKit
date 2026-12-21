<!-- Copyright 2026 Arkavo. Licensed under the Apache License, Version 2.0. -->
# `ARKAVO_hair_strands` Extension Wire Format (`0.1`)

`ARKAVO_hair_strands` is an optional glTF 2.0 root extension that embeds Ultra-tier GPU hair guide curves (`VRMHairStrandAsset`) directly inside a VRM 1.0 (`.vrm`) file alongside `VRMC_vrm`. A finished avatar stays self-contained when moved, renamed, or loaded from in-memory bytes, while viewers that ignore the extension continue to display the regular hair mesh and its SpringBone motion unchanged.

## Extension Declaration

Place the guide asset object directly at `extensions.ARKAVO_hair_strands` on the glTF root object alongside `extensions.VRMC_vrm`.

- **Writers MUST** declare `"ARKAVO_hair_strands"` in `extensionsUsed` only.
- **Writers MUST NOT** declare `"ARKAVO_hair_strands"` in `extensionsRequired`. Lower quality tiers (`.off`, `.low`, `.balanced`, `.high`), CPU-only loads, and GPUs without Metal 3/4 mesh shaders do not render strand geometry and rely on the regular hair mesh; listing `ARKAVO_hair_strands` in `extensionsRequired` causes glTF loaders (including `VRMMetalKit`) to reject the file with `GLTFError.unsupportedRequiredExtension`.
- **Readers:** `VRMMetalKit` reads `extensions.ARKAVO_hair_strands` tolerantly when present on VRM 1.0 (`VRMC_vrm`) files even if a writer omitted `extensionsUsed`, and rejects files that place it in `extensionsRequired`. VRM 0.x files are not supported for embedded strands and emit a non-fatal diagnostic while retaining the ordinary VRM.

```json
{
  "asset": { "version": "2.0" },
  "extensionsUsed": ["VRMC_vrm", "ARKAVO_hair_strands"],
  "extensions": {
    "VRMC_vrm": { "...": "standard VRM 1.0 extension" },
    "ARKAVO_hair_strands": { "...": "VRMHairStrandAsset object (schema below)" }
  }
}
```

## Root Schema (`schemaVersion: "0.1"`)

The object at `extensions.ARKAVO_hair_strands` matches the `Codable` wire representation of `VRMHairStrandAsset` (using VRM 1.0 right-handed `+Y` up, `+Z` forward coordinates):

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `schemaVersion` | `string` | Yes | Must be `"0.1"`. Unsupported versions emit a diagnostic on `VRMModel.loadDiagnostics` and leave the ordinary VRM intact. |
| `name` | `string` | No (default `""`) | Human-readable asset name. Must be a string when present (never `null`). |
| `space` | `string` | Yes | `"headLocal"` (control points relative to the humanoid `head` bone; `jointNodeIndices` must be empty or omitted) or `"modelBindSpace"` (control points in VRM 1.0 model bind space skinned by `jointNodeIndices`). |
| `guides` | `Guide[]` | Yes | Non-empty array of guide curves (bounded by `VRMLoaderLimits.maxHairStrandGuides` and `maxHairStrandControlPoints`). |
| `jointNodeIndices` | `int[]` | Required for `"modelBindSpace"`; empty/omitted for `"headLocal"` | Indices into the glTF root `nodes` array (bounded by `VRMLoaderLimits.maxHairStrandJoints`). Every index must satisfy `0 <= index < nodes.count` and resolve to a node with a finite, well-conditioned inverse bind-pose transform. |
| `headFit` | `HairFit \| null` | No | Optional cranium fit metadata (`headRadiusM` in `(0.02, 0.5)`, `headCenterOffset` `[x, y, z]`) used to scale and align `"headLocal"` guides to the host's head. |
| `defaultStyle` | `HairStyle` | No | Optional pigment and sheen settings (`gradientEnabled`, `rootColor`, `midColor`, `tipColor`, `highlightTint`, `tintStrength`, `rootExtent`, `tipStart`, `sheenMultiplier`). Defaults to `VRMHairStrandAsset.defaultOmbreStyle`. Note: the Ultra mesh-shader strand renderer always shades strands with the 3-stop `rootColor`/`midColor`/`tipColor` gradient, `rootExtent`, `tipStart`, `highlightTint`, and `sheenMultiplier`; `gradientEnabled` and `tintStrength` are preserved on the asset for card-material style interoperability. |

Explicit `null` values (or non-finite/overflowing numeric literals) on non-nullable optional fields are rejected with a diagnostic rather than silently replaced by defaults.

### `Guide` Object (`VRMHairStrandGuide`)

| Field | Type | Required | Default | Constraints |
| --- | --- | --- | --- | --- |
| `controlPoints` | `ControlPoint[]` | Yes | — | At least 2 control points per guide. |
| `strandsInClump` | `int` | No | `20` | Integer in `1...32`. |
| `clumpRadiusM` | `number` | No | `0.016` | Finite, `>= 0`. |
| `curlAmplitudeM` | `number` | No | `0.004` | Finite, `>= 0`. |
| `curlFrequency` | `number` | No | `1.5` | Finite, `>= 0`. |
| `frizzAmplitudeM` | `number` | No | `0.003` | Finite, `>= 0`. |
| `colorTint` | `number[3]` | No | `[1, 1, 1]` | 3 finite numbers, each `>= 0`. |
| `widthMultiplier` | `number` | No | `1.0` | Finite, `> 0`. |
| `seed` | `uint32` | No | `1` | Integer in `0...4294967295`. |

### `ControlPoint` Object (`VRMHairStrandControlPoint`)

| Field | Type | Required | Default | Constraints |
| --- | --- | --- | --- | --- |
| `position` | `number[3]` | Yes | — | 3 finite floats `[x, y, z]` in `space`. |
| `radius` | `number` | No | `0.0022` | Finite, `> 0` (base individual strand radius in meters). |
| `joints` | `uint32[4]` | Required for `"modelBindSpace"` | `[0, 0, 0, 0]` | 4 unsigned 32-bit integers indexing `jointNodeIndices`. For `"modelBindSpace"`, every lane must be `< jointNodeIndices.count`; for `"headLocal"`, every lane must be `0`. |
| `weights` | `number[4]` | Required for `"modelBindSpace"` | `[1, 0, 0, 0]` | 4 finite non-negative floats normalized so `sum(weights)` is within `1.0 ± 0.02`. |

## Minimal Shareable Fixtures

Each fixture below is a standalone `VRMHairStrandAsset` JSON object that decodes directly with `JSONDecoder().decode(VRMHairStrandAsset.self, from: data)` and loads automatically when placed at `extensions.ARKAVO_hair_strands` in a VRM 1.0 glTF root.

### `headLocal` Fixture (with `headFit`)

<!-- fixture:headLocal -->
```json
{
  "schemaVersion": "0.1",
  "name": "MinimalHeadLocalBangs",
  "space": "headLocal",
  "jointNodeIndices": [],
  "headFit": {
    "headRadiusM": 0.1,
    "headCenterOffset": [0.0, 0.085, -0.014]
  },
  "defaultStyle": {
    "gradientEnabled": true,
    "rootColor": [0.08, 0.05, 0.04],
    "midColor": [0.22, 0.13, 0.09],
    "tipColor": [0.36, 0.22, 0.14],
    "highlightTint": [1.0, 0.98, 0.95],
    "tintStrength": 0.9,
    "rootExtent": 0.28,
    "tipStart": 0.65,
    "sheenMultiplier": 1.0
  },
  "guides": [
    {
      "controlPoints": [
        {
          "position": [0.0, 0.18, 0.06],
          "radius": 0.0022,
          "joints": [0, 0, 0, 0],
          "weights": [1.0, 0.0, 0.0, 0.0]
        },
        {
          "position": [0.0, 0.12, 0.1],
          "radius": 0.002,
          "joints": [0, 0, 0, 0],
          "weights": [1.0, 0.0, 0.0, 0.0]
        },
        {
          "position": [0.0, 0.05, 0.11],
          "radius": 0.0016,
          "joints": [0, 0, 0, 0],
          "weights": [1.0, 0.0, 0.0, 0.0]
        }
      ],
      "strandsInClump": 16,
      "clumpRadiusM": 0.014,
      "curlAmplitudeM": 0.003,
      "curlFrequency": 1.2,
      "frizzAmplitudeM": 0.001,
      "colorTint": [1.0, 1.0, 1.0],
      "widthMultiplier": 1.0,
      "seed": 1001
    }
  ]
}
```

### `modelBindSpace` Fixture (Driven by SpringBone Joints)

<!-- fixture:modelBindSpace -->
```json
{
  "schemaVersion": "0.1",
  "name": "SpringDrivenLock",
  "space": "modelBindSpace",
  "jointNodeIndices": [2, 15, 16],
  "defaultStyle": {
    "gradientEnabled": true,
    "rootColor": [0.04, 0.03, 0.08],
    "midColor": [0.12, 0.09, 0.24],
    "tipColor": [0.24, 0.18, 0.42],
    "highlightTint": [0.95, 0.96, 1.0],
    "tintStrength": 0.9,
    "rootExtent": 0.28,
    "tipStart": 0.65,
    "sheenMultiplier": 1.0
  },
  "guides": [
    {
      "controlPoints": [
        {
          "position": [0.0, 1.6, 0.08],
          "radius": 0.0022,
          "joints": [0, 0, 0, 0],
          "weights": [1.0, 0.0, 0.0, 0.0]
        },
        {
          "position": [0.0, 1.52, 0.1],
          "radius": 0.002,
          "joints": [1, 0, 0, 0],
          "weights": [0.78, 0.22, 0.0, 0.0]
        },
        {
          "position": [0.0, 1.42, 0.11],
          "radius": 0.0016,
          "joints": [2, 1, 0, 0],
          "weights": [0.78, 0.22, 0.0, 0.0]
        }
      ],
      "strandsInClump": 20,
      "clumpRadiusM": 0.02,
      "curlAmplitudeM": 0.004,
      "curlFrequency": 1.4,
      "frizzAmplitudeM": 0.002,
      "colorTint": [1.0, 1.0, 1.0],
      "widthMultiplier": 1.0,
      "seed": 202
    }
  ]
}
```

## Runtime Loading, Validation, and Quality Tiers

- **Unified load path:** `VRMModel.load(from: URL, ...)`, `VRMModel.load(from: Data, ...)`, and `VRMModel.load(document: GLTFDocument, ...)` all validate and mount `extensions.ARKAVO_hair_strands` once after the final node graph, humanoid mapping, and SpringBone setup are available.
- **Augmentation by default:** Unlike manual `attachHairStrands(_:options:)` (whose default `VRMHairStrandOptions` hides host hair), embedded guides are mounted with `hideHostHair: false`, `muteHostHairSpringBones: false`, and `firstPersonFlag: .thirdPersonOnly`. Both the authored hair mesh and its SpringBone chains remain unmuted and visible.
- **Pre-allocation strand validation:** Schema version, coordinate space, guide/point/joint counts, finite coordinates and radii, normalized non-negative weights, `jointNodeIndices` bounds, control-point `joints` references, finite well-conditioned bind-pose inverses, finite head-fit transforms, and cumulative GPU buffer footprint (`VRMLoaderLimits.maxTotalBufferBytes`) are validated before mounting or allocating any strand GPU buffers in `VRMHairStrandSystem`. An unsupported or invalid optional payload appends a `VRMLoadDiagnostic` to `VRMModel.loadDiagnostics`, logs a warning, skips mounting, and retains the ordinary VRM. A missing extension leaves existing behavior unchanged.
- **Quality scaling, camera visibility, and hardware fallback:**
  - On `.ultra` with Metal 3/4 mesh shader support, mounted strands skin on GPU compute and render via object + mesh shaders (respecting reverse-Z depth, anchor-node visibility, and `firstPersonFlag`).
  - On `.off`, `.balanced`, `.high`, or GPUs without mesh shader support (`VRMRenderer.supportsMeshShaderHairStrands == false`), strand passes are skipped, strand GPU buffers are released, and the authored hair mesh and its SpringBone motion run according to the active `VRMHairQualityProfile`. (The `.low` background-NPC tier keeps the authored hair mesh visible while intentionally setting `maxActiveHairSpringChains = 0`, restoring full hair SpringBone chains when switched back to `.balanced`, `.high`, `.ultra`, or `.off`.)
  - Switching tiers in either direction or reloading the model into `VRMRenderer` never mounts duplicate strands.
- **Instancing (`VRMAsset`):** Cloning a blueprint via `VRMAsset.makeInstance()` restores base host-hair visibility (stripping transient cosmetic hiding on the source blueprint) and re-binds embedded strand guides to each instance's cloned nodes.
- **Concurrency:** Read `VRMModel.hairStrandInstances`, `embeddedHairStrandHandle`, `loadDiagnostics`, and `VRMHairStrandInstance` state inside `model.withLock { ... }` when accessing a model shared across threads.

## Explicit Cosmetic Override Precedence

Explicit runtime cosmetics always take precedence over embedded `ARKAVO_hair_strands` guides:

1. **Replacement hair cosmetic (`model.attachHairCosmetic(asset, options:)` with `hideHostHair: true`, the default):**
   - Atomically attaches the cosmetic, hides host hair mesh primitives, mutes host hair SpringBone chains (when `muteHostHairSpringBones == true`), and suppresses the embedded strand instance (`isSuppressedByOverride == true`, `isEffectivelyHidden == true`) so old strands never draw on top of the equipped cosmetic hairstyle.
   - Detaching the cosmetic via `model.detach(handle)` or `model.detachAll()` restores host hair primitives, SpringBone chains, and embedded strand guides once no other overriding hair cosmetic or strand replacement remains active.
2. **Replacement strand hairstyle (`model.attachHairStrands(asset, options:)` with `hideHostHair: true`, the default):**
   - Hides host hair mesh primitives (claiming ownership alongside any stacked hair cosmetics) and suppresses the embedded strand instance so only the explicit strand hairstyle renders.
   - Detaching via `model.detachHairStrands(handle)` restores host hair primitives and embedded strand guides once no other overriding replacement remains active.
3. **Stacked replacements:**
   - Host hair hiding, SpringBone muting, and embedded strand suppression are reference-counted across both `attachHairCosmetic` and `attachHairStrands` replacements. Detaching one replacement in any order (or calling `detachAll()` while an explicit strand override remains attached) keeps host hair hidden and embedded strands suppressed until the last replacement is detached.
4. **Additive cosmetics (`hideHostHair: false`):**
   - Both `attachHairCosmetic` and `attachHairStrands` with `hideHostHair: false` leave the host hair mesh, SpringBone chains, and embedded strand guides active so clips, ribbons, or supplementary strand locks augment the base hair.
5. **Direct control of the embedded instance:**
   - Callers can inspect, restyle, hide, or permanently detach the embedded guides using `model.embeddedHairStrandHandle` with `setHairStrandStyle(_:for:)`, `setHairStrandsHidden(_:for:)`, and `detachHairStrands(_:)`. Once explicitly detached, `embeddedHairStrandHandle` becomes `nil` and reloads or quality tier changes do not re-mount it.
