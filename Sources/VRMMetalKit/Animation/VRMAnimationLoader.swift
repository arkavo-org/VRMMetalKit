//
// Copyright 2025 Arkavo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//


import Foundation
import simd

private enum Interpolation: String {
    case linear = "LINEAR"
    case step = "STEP"
    case cubicSpline = "CUBICSPLINE"

    init(_ raw: String?) {
        if let raw, let value = Interpolation(rawValue: raw.uppercased()) {
            self = value
        } else {
            self = .linear
        }
    }

    var description: String { rawValue }
}

private struct KeyTrack {
    let times: [Float]
    let values: [Float]
    let path: String
    let interpolation: Interpolation
    let componentCount: Int
}

/// Loads VRMC_vrm_animation-1.0 (`.vrma`) clips and retargets their tracks onto a target ``VRMModel``.
///
/// ## Discussion
/// `VRMAnimationLoader` is the retargeting nerve centre. VRMA files store
/// animation in their own skeleton's rest pose, which is typically *not* the
/// rest pose of the avatar the animation is being applied to. The loader
/// resolves this by producing per-frame closures that bake the retargeting
/// math at load time, so playback (via ``AnimationPlayer``) only has to
/// sample and write.
///
/// ### Rest-pose retargeting formula
/// Animation rest pose and model rest pose are treated as two independent,
/// immutable sources of truth — neither is inferred from the other. For
/// every humanoid bone, the loader emits a rotation closure of the form:
///
/// ```text
/// delta  = inverse(animationRestRotation) * animationRotation
/// result = modelRestRotation * delta
/// ```
///
/// This works whether the two rest poses are identical (delta collapses to
/// `animationRotation` and `result = modelRest * animationRotation`) or
/// different (T-pose model receiving an A-pose animation, etc.). When the
/// model rest is unavailable (non-humanoid nodes, model-less load), the
/// closure passes the animation rotation through directly.
///
/// Translation deltas use the additive form
/// `result = modelRest + (animTranslation - animRest)` and are emitted only
/// for the `Hips` bone per the VRMC_vrm_animation spec.
///
/// ### Bone mapping precedence
/// Humanoid node-to-bone mapping is resolved in this order:
/// 1. The VRMC_vrm_animation extension's `humanoid.humanBones` table on the
///    animation file (per-spec source of truth).
/// 2. The model's `humanoid.getBoneNode` table matched by normalised name
///    (lowercased, alphanumeric-only).
/// 3. A relaxed substring match against the model's normalised name table.
/// 4. A heuristic that recognises both VRM 1.0 (`leftUpperArm`) and Unity /
///    VRM 0.0 (`J_Bip_L_UpperArm`) naming.
///
/// Nodes that resolve to no humanoid bone are emitted as ``NodeTrack``
/// entries (hair, bust, accessories).
///
/// ### VRM 0.0 coordinate conversion
/// VRMA files use VRM 1.0 (glTF right-handed) coordinates. When the target
/// model is VRM 0.0 (Unity left-handed), every sampled rotation and
/// translation has its X and Z components negated before retargeting. This
/// matches the conversion done by `three-vrm`'s `createVRMAnimationClip.ts`.
///
/// ### Spec-mandated skips
/// The loader silently drops tracks that the spec forbids:
/// - Rotation/translation/scale on `leftEye` / `rightEye` (gaze is driven
///   by ``VRMLookAtController`` or the lookAt block).
/// - The `lookUp` / `lookDown` / `lookLeft` / `lookRight` expression
///   presets.
/// - Translation tracks on humanoid bones other than `Hips`.
/// - Scale tracks on any humanoid bone.
///
/// ### See Also
/// - <doc:AnimationAndRetargeting>
/// - <doc:MigratingFromVRM0>
public enum VRMAnimationLoader {
    /// Loads a `.vrma` GLB file from `url` and returns an ``AnimationClip`` retargeted to `model`.
    ///
    /// Uses the first animation in the file. Duration is the max input time
    /// across all samplers, falling back to `1.0` when no samplers carry
    /// time data. The resulting clip's closures embed coordinate conversion
    /// and rest-pose retargeting per the formulas described in the
    /// type-level Discussion.
    ///
    /// When `model` is `nil`, only the animation's own rest pose is used
    /// (no model-side retargeting); bone resolution falls back to the
    /// animation's VRMC_vrm_animation humanoid mapping if present.
    ///
    /// - Parameters:
    ///   - url: Local file URL to the `.vrma` GLB.
    ///   - model: Optional target ``VRMModel`` whose rest pose drives
    ///     retargeting. VRM 0.0 → 1.0 coordinate conversion is applied at
    ///     model load time (`VRMModel.buildNodeHierarchy()`), so VRMA
    ///     samplers can apply directly without per-format conversion.
    ///   - limits: Resource quotas enforced while parsing the VRMA archive.
    ///   - stripRuntimeOwnedTracks: When `true`, drops non-humanoid / eye tracks
    ///     that runtime drivers own (such as gaze or SpringBone chains).
    ///   - rejectEmptyAnimation: When `true`, throws
    ///     ``VRMError/emptyAnimation(filePath:channelCount:samplerCount:duration:)``
    ///     if the animation contains no usable tracks.
    /// - Returns: An ``AnimationClip`` with retargeted samplers populated.
    /// - Throws: An `NSError` (domain `"VRMAnimationLoader"`) when the file
    ///   contains no animations, or any error thrown by ``GLTFParser`` /
    ///   ``BufferLoader`` during parsing.
    public static func loadVRMA(
        from url: URL,
        model: VRMModel? = nil,
        limits: VRMLoaderLimits = .default,
        stripRuntimeOwnedTracks: Bool = false,
        rejectEmptyAnimation: Bool = false
    ) throws -> AnimationClip {
        let data = try Data(contentsOf: url)

        let parser = GLTFParser()
        let (document, binary) = try parser.parseZeroCopy(data: data)
        let buffer = BufferLoader(
            document: document,
            binaryData: binary,
            baseURL: url.deletingLastPathComponent(),
            limits: limits
        )
        do {
            try buffer.validateTotalBufferBytes()
        } catch GLTFError.limitExceeded(let kind, let limit, let observed) {
            throw VRMError.limitExceeded(kind: kind, limit: limit, observed: observed)
        }

        guard let animations = document.animations, !animations.isEmpty else {
            throw NSError(domain: "VRMAnimationLoader", code: 400, userInfo: [NSLocalizedDescriptionKey: "No animations in VRMA"])
        }

        // Use first animation for now
        let anim = animations[0]

        if anim.samplers.count > limits.maxAnimationSamplers {
            throw VRMError.limitExceeded(
                kind: "animationSamplers",
                limit: limits.maxAnimationSamplers,
                observed: anim.samplers.count
            )
        }

        // Determine duration as the max of input time tracks
        var duration: Float = 0
        for sampler in anim.samplers {
            if let inputAccessor = document.accessors?[safe: sampler.input],
               inputAccessor.count > limits.maxKeyframesPerSampler {
                throw VRMError.limitExceeded(
                    kind: "keyframesPerSampler",
                    limit: limits.maxKeyframesPerSampler,
                    observed: inputAccessor.count
                )
            }
            let times: [Float]
            do {
                times = try buffer.loadAccessorAsFloat(sampler.input)
            } catch GLTFError.limitExceeded(let kind, let limit, let observed) {
                throw VRMError.limitExceeded(kind: kind, limit: limit, observed: observed)
            }
            if times.count > limits.maxKeyframesPerSampler {
                throw VRMError.limitExceeded(
                    kind: "keyframesPerSampler",
                    limit: limits.maxKeyframesPerSampler,
                    observed: times.count
                )
            }
            if let last = times.last { duration = max(duration, last) }
        }
        let rawDuration = duration
        if duration <= 0 { duration = 1.0 }

        var clip = AnimationClip(duration: duration)
        if rawDuration <= 0 {
            clip.diagnostics.append(.zeroDuration(rawDuration: rawDuration))
        }

        // Parse locomotion metadata from extras.arkavo on animations[0].
        //
        // GLTFAnimation is a Codable struct without an `extras` field, so
        // JSONDecoder.decode(GLTFDocument.self, ...) silently drops per-animation
        // extras. We re-parse the raw `data` bytes with JSONSerialization here
        // (zero extra I/O — `data` is already in memory) to reach the extras dict.
        // Only version 1 is understood; unknown version or absent block → nil.
        if let glbJson = try? JSONSerialization.jsonObject(with: glbJsonChunk(from: data)) as? [String: Any],
           let animations = glbJson["animations"] as? [[String: Any]],
           let firstAnimation = animations.first,
           let extras = firstAnimation["extras"] as? [String: Any],
           let arkavo = extras["arkavo"] as? [String: Any],
           let version = arkavo["version"] as? Int, version == 1,
           let stride = (arkavo["strideSpeed"] as? NSNumber)?.floatValue,
           let inPlace = arkavo["inPlace"] as? Bool,
           let hipsH = (arkavo["sourceHipsHeight"] as? NSNumber)?.floatValue {
            clip.locomotion = LocomotionMetadata(version: version, strideSpeed: stride, inPlace: inPlace, sourceHipsHeight: hipsH)
        }

        // Build tracks grouped by node and path
        var nodeTracks: [Int: [String: KeyTrack]] = [:]

        for channel in anim.channels {
            guard channel.sampler < anim.samplers.count else { continue }
            let sampler = anim.samplers[channel.sampler]

            let times: [Float]
            let values: [Float]
            do {
                times = try buffer.loadAccessorAsFloat(sampler.input)
                values = try buffer.loadAccessorAsFloat(sampler.output)
            } catch GLTFError.limitExceeded(let kind, let limit, let observed) {
                throw VRMError.limitExceeded(kind: kind, limit: limit, observed: observed)
            }
            let path = channel.target.path // "rotation", "translation", "scale", or morph weights (ignored)
            guard let nodeIndex = channel.target.node else { continue }

            let interpolation = Interpolation(sampler.interpolation)
            guard let componentCount = componentCount(for: path) else { continue }

            var tracksForNode = nodeTracks[nodeIndex] ?? [:]
            tracksForNode[path] = KeyTrack(times: times,
                                           values: values,
                                           path: path,
                                           interpolation: interpolation,
                                           componentCount: componentCount)
            nodeTracks[nodeIndex] = tracksForNode
        }

        let animationRestTransforms = buildAnimationRestTransforms(document: document)
        let modelRestTransforms = buildModelRestTransforms(model: model)

        // VRM 0.0 → 1.0 coordinate conversion is now applied at model load time
        // (see VRMModel.buildNodeHierarchy), so animation data can be applied
        // directly without per-format conversion.

        // Map animation node indices to humanoid bones using the VRMA extension data first.
        var excludedEyeNodes: Set<Int> = []
        let animationNodeToBone: [Int: VRMHumanoidBone] = {
            guard
                let extensionDict = document.extensions?["VRMC_vrm_animation"] as? [String: Any],
                let humanoid = extensionDict["humanoid"] as? [String: Any],
                let humanBones = humanoid["humanBones"] as? [String: Any]
            else {
                return [:]
            }

            var map: [Int: VRMHumanoidBone] = [:]
            for (boneName, value) in humanBones {
                guard let bone = VRMHumanoidBone(rawValue: boneName) else { continue }
                guard let boneDict = value as? [String: Any],
                      let nodeAny = boneDict["node"],
                      let nodeIndex = intValue(from: nodeAny) else {
                    continue
                }
                // Spec (VRMC_vrm_animation-1.0): leftEye and rightEye must not have animation data.
                if bone == .leftEye || bone == .rightEye {
                    excludedEyeNodes.insert(nodeIndex)
                    #if VRM_METALKIT_ENABLE_LOGS
                    vrmLogLoader("[VRMAnimationLoader] Skipping eye bone '\(boneName)' per VRMC_vrm_animation spec")
                    #endif
                    continue
                }

                map[nodeIndex] = bone
            }
            return map
        }()

        // Map expression names to their node indices from VRMC_vrm_animation extension
        var expressionNodeIndices: Set<Int> = []
        let animationExpressionNodes: [String: Int] = {
            guard
                let extensionDict = document.extensions?["VRMC_vrm_animation"] as? [String: Any],
                let expressions = extensionDict["expressions"] as? [String: Any]
            else {
                return [:]
            }

            var map: [String: Int] = [:]

            // Spec (VRMC_vrm_animation-1.0): gaze presets must not have animation data.
            let gazePresets: Set<String> = ["lookUp", "lookDown", "lookLeft", "lookRight"]

            // Parse preset expressions
            if let preset = expressions["preset"] as? [String: Any] {
                for (expressionName, value) in preset {
                    if let expressionDict = value as? [String: Any],
                       let nodeAny = expressionDict["node"],
                       let nodeIndex = intValue(from: nodeAny) {
                        expressionNodeIndices.insert(nodeIndex)
                        if gazePresets.contains(expressionName) {
                            #if VRM_METALKIT_ENABLE_LOGS
                            vrmLogLoader("[VRMAnimationLoader] Skipping gaze preset '\(expressionName)' per VRMC_vrm_animation spec")
                            #endif
                            continue
                        }
                        map[expressionName] = nodeIndex
                    }
                }
            }

            // Parse custom expressions
            if let custom = expressions["custom"] as? [String: Any] {
                for (expressionName, value) in custom {
                    if let expressionDict = value as? [String: Any],
                       let nodeAny = expressionDict["node"],
                       let nodeIndex = intValue(from: nodeAny) {
                        expressionNodeIndices.insert(nodeIndex)
                        map[expressionName] = nodeIndex
                    }
                }
            }

            return map
        }()

        // Spec (VRMC_vrm_animation-1.0): lookAt node drives gaze, not a humanoid or scene bone.
        let lookAtNodeIndex: Int? = {
            guard let extensionDict = document.extensions?["VRMC_vrm_animation"] as? [String: Any],
                  let lookAtBlock = extensionDict["lookAt"] as? [String: Any],
                  let lookAtNodeAny = lookAtBlock["node"] else {
                return nil
            }
            return intValue(from: lookAtNodeAny)
        }()

        // Map VRMA node names to bones using the target model's humanoid mapping when extension data isn't available.
        let modelNameToBone: [String: VRMHumanoidBone] = {
            guard let model, let humanoid = model.humanoid else { return [:] }
            var map: [String: VRMHumanoidBone] = [:]
            for bone in VRMHumanoidBone.allCases {
                // Spec (VRMC_vrm_animation-1.0): leftEye and rightEye must not have animation data.
                if bone == .leftEye || bone == .rightEye { continue }
                if let nodeIndex = humanoid.getBoneNode(bone),
                   nodeIndex < model.nodes.count,
                   let nodeName = model.nodes[nodeIndex].name {
                    let normalized = normalize(nodeName)
                    if !normalized.isEmpty {
                        map[normalized] = bone
                    }
                }
            }
            return map
        }()

        let nodeDepths = buildNodeDepths(document: document)

        // Resolve all animated nodes deterministically, deduplicating to one track per
        // humanoid bone (priority: VRMA extension > exact model name > heuristic > unique
        // relaxed match; ties broken by shallower hierarchy depth, then lower nodeIndex).
        struct HumanoidCandidate {
            let nodeIndex: Int
            let nodeName: String
            let tracks: [String: KeyTrack]
            let bone: VRMHumanoidBone
            let priority: Int
            let depth: Int
        }

        var humanoidCandidates: [HumanoidCandidate] = []
        var nonHumanoidNodes: [(nodeIndex: Int, nodeName: String, tracks: [String: KeyTrack])] = []

        for nodeIndex in nodeTracks.keys.sorted() {
            if excludedEyeNodes.contains(nodeIndex) { continue }
            if expressionNodeIndices.contains(nodeIndex) && animationNodeToBone[nodeIndex] == nil { continue }
            if lookAtNodeIndex == nodeIndex && animationNodeToBone[nodeIndex] == nil { continue }
            guard let tracks = nodeTracks[nodeIndex] else { continue }
            let nodeName = document.nodes?[safe: nodeIndex]?.name ?? ""
            if let resolved = Self.resolveHumanoidBone(
                nodeIndex: nodeIndex,
                nodeName: nodeName,
                animationNodeToBone: animationNodeToBone,
                modelNameToBone: modelNameToBone
            ) {
                humanoidCandidates.append(HumanoidCandidate(
                    nodeIndex: nodeIndex,
                    nodeName: nodeName,
                    tracks: tracks,
                    bone: resolved.bone,
                    priority: resolved.priority,
                    depth: nodeDepths[nodeIndex] ?? Int.max
                ))
            } else {
                nonHumanoidNodes.append((nodeIndex, nodeName, tracks))
            }
        }

        humanoidCandidates.sort { lhs, rhs in
            if lhs.priority != rhs.priority { return lhs.priority < rhs.priority }
            if lhs.depth != rhs.depth { return lhs.depth < rhs.depth }
            return lhs.nodeIndex < rhs.nodeIndex
        }

        // Build JointTracks by sampling functions
        #if DEBUG
        var debugLoggedBones: Set<VRMHumanoidBone> = []
        #endif
        var assignedBones: Set<VRMHumanoidBone> = []

        for candidate in humanoidCandidates {
            if !assignedBones.contains(candidate.bone) {
                let added = processHumanoidTrack(bone: candidate.bone, nodeName: candidate.nodeName, tracks: candidate.tracks,
                                                 animationRestTransforms: animationRestTransforms,
                                                 modelRestTransforms: modelRestTransforms,
                                                 nodeIndex: candidate.nodeIndex,
                                                 clip: &clip)
                if added {
                    assignedBones.insert(candidate.bone)
                    #if DEBUG
                    if debugLoggedBones.insert(candidate.bone).inserted {
                        vrmLogLoader("[VRMAnimationLoader] Retargeted node \(candidate.nodeName) -> bone \(candidate.bone)")
                    }
                    #endif
                }
            } else {
                #if DEBUG
                vrmLogLoader("[VRMAnimationLoader] Skipping duplicate humanoid candidate '\(candidate.nodeName)' for bone \(candidate.bone)")
                #endif
            }
        }

        nonHumanoidNodes.sort { $0.nodeIndex < $1.nodeIndex }
        for node in nonHumanoidNodes {
            processNonHumanoidTrack(nodeName: node.nodeName, tracks: node.tracks,
                                   animationRestTransforms: animationRestTransforms,
                                   nodeIndex: node.nodeIndex,
                                   clip: &clip)
        }

        // Process expression tracks from VRMC_vrm_animation extension
        for (expressionName, nodeIndex) in animationExpressionNodes {
            guard let tracks = nodeTracks[nodeIndex],
                  let translationTrack = tracks["translation"] else {
                continue
            }

            let sampler = makeExpressionWeightSampler(track: translationTrack)
            
            // Add as both morph track (for backward compatibility) and expression track
            clip.addMorphTrack(key: expressionName, sample: sampler)
            
            // Also add to expression tracks if it's a known preset
            if let preset = VRMExpressionPreset(rawValue: expressionName) {
                let expressionTrack = ExpressionTrack(expression: preset, sampler: sampler)
                clip.addExpressionTrack(expressionTrack)
            }

            #if DEBUG
            vrmLogLoader("[VRMAnimationLoader] Added expression track '\(expressionName)' from node \(nodeIndex)")
            #endif
        }

        // B1: Parse lookAt block from VRMC_vrm_animation extension.
        // Two encodings appear in the wild:
        //   1) translation track on the lookAt node — the spec-literal
        //      reading ("difference between the head position and the
        //      position of the node specified by `node`") of
        //      VRMC_vrm_animation-1.0 §lookAt.
        //   2) rotation track on the lookAt node — what
        //      `@pixiv/three-vrm-animation` and Pixiv's distributed VRMA
        //      samples use. VRMC_vrm_animation-1.0: "The initial eye gaze is
        //      directed toward the +Z axis in the model space", with yaw about
        //      Y and pitch about X, so the rotation is applied to +Z to derive
        //      the gaze direction. Any loader claiming VRMA support needs to
        //      accept this encoding too (VMK#286).
        //
        // Distance for the head-local target is 1.0 by convention because
        // VRMLookAtController normalises the direction internally; only the
        // direction matters for the eventual yaw/pitch.
        if let lookAtNodeIndex,
           let lookAtTracks = nodeTracks[lookAtNodeIndex] {
            if let translationTrack = lookAtTracks["translation"] {
                clip.lookAtTargetSampler = { t in sampleVector3(translationTrack, at: t) }
            } else if let rotationTrack = lookAtTracks["rotation"] {
                clip.lookAtTargetSampler = { t in
                    let q = sampleQuaternion(rotationTrack, at: t)
                    return q.act(SIMD3<Float>(0, 0, 1))
                }
            }
            #if VRM_METALKIT_ENABLE_LOGS
            vrmLogLoader("[VRMAnimationLoader] Parsed lookAt block -> node \(lookAtNodeIndex)")
            #endif
        }

        if stripRuntimeOwnedTracks {
            clip.stripRuntimeOwnedTracks(for: model)
        }

        if clip.isEmpty {
            clip.diagnostics.append(.emptyAnimation(channelCount: anim.channels.count, samplerCount: anim.samplers.count))
            vrmLogLoader("[VRMAnimationLoader] WARNING: VRMA '\(url.lastPathComponent)' has 0 playable tracks (channels=\(anim.channels.count), samplers=\(anim.samplers.count), rawDuration=\(rawDuration)s)")
            if rejectEmptyAnimation {
                throw VRMError.emptyAnimation(
                    filePath: url.path,
                    channelCount: anim.channels.count,
                    samplerCount: anim.samplers.count,
                    duration: rawDuration
                )
            }
        }

        return clip
    }

    // MARK: - Humanoid Track Processing

    @discardableResult
    private static func processHumanoidTrack(
        bone: VRMHumanoidBone,
        nodeName: String,
        tracks: [String: KeyTrack],
        animationRestTransforms: [Int: RestTransform],
        modelRestTransforms: [VRMHumanoidBone: RestTransform],
        nodeIndex: Int,
        clip: inout AnimationClip
    ) -> Bool {
        // Prepare samplers
        let animationRest = animationRestTransforms[nodeIndex] ?? RestTransform.identity
        let modelRest = modelRestTransforms[bone]

        // VRMA HUMANOID BONE RETARGETING POLICY (Normalized Rig Approach):
        //
        // VRM 0.0 → 1.0 coordinate conversion is applied at model load time
        // (see VRMModel.buildNodeHierarchy), so animation and model rest poses
        // are already in the same space.
        //
        // Formula: delta = inverse(animationRest) * animRotation
        //          result = modelRest * delta

        // Use animation rest pose from node hierarchy (NOT from animation keyframes)
        // Rest pose and animation data are separate sources of truth:
        // - animationRest: the skeleton's bind pose from VRMA node transforms
        // - tracks: the actual animation data (rotations relative to bind pose)
        let rotationRest = animationRest.rotation
        let translationRest = animationRest.translation

        // Validate rest pose mismatch for debugging
        if let modelRest = modelRest {
            // Calculate angle between quaternions using dot product
            let dot = abs(simd_dot(rotationRest, modelRest.rotation))
            let rotationDiff = acos(min(1.0, dot)) * 2.0  // Angle in radians
            if rotationDiff > 0.1 {  // ~5.7 degrees
                vrmLogAnimation("[VRMA Retargeting] Bone \(bone): rest pose mismatch detected")
                vrmLogAnimation("  Animation rest rotation: \(rotationRest)")
                vrmLogAnimation("  Model rest rotation: \(modelRest.rotation)")
                vrmLogAnimation("  Angle difference: \(String(format: "%.2f", rotationDiff * 180.0 / .pi))°")
                vrmLogAnimation("  → Retargeting will be applied")
            }
        }

        var rotationSampler: ((Float) -> simd_quatf)? = nil
        if let rot = tracks["rotation"] {
            rotationSampler = makeRotationSampler(track: rot,
                                                  animationRestRotation: rotationRest,
                                                  animationRestWorldRotation: animationRest.worldRotation,
                                                  modelRestRotation: modelRest?.rotation,
                                                  modelRestWorldRotation: modelRest?.worldRotation)
        }

        var translationSampler: ((Float) -> simd_float3)? = nil
        if let trans = tracks["translation"] {
            if bone == .hips {
                translationSampler = makeTranslationSampler(track: trans,
                                                            animationRestTranslation: translationRest,
                                                            modelRestTranslation: modelRest?.translation)
            } else {
                // Spec (VRMC_vrm_animation-1.0): only Hips may carry a translation track.
                #if VRM_METALKIT_ENABLE_LOGS
                vrmLogLoader("[VRMAnimationLoader] Ignoring translation track on non-hips bone '\(bone)' per VRMC_vrm_animation spec")
                #endif
            }
        }

        let scaleSampler: ((Float) -> simd_float3)? = nil
        if tracks["scale"] != nil {
            // Spec (VRMC_vrm_animation-1.0): humanoid bones must not include scale animation.
            #if VRM_METALKIT_ENABLE_LOGS
            vrmLogLoader("[VRMAnimationLoader] Ignoring scale track on humanoid bone '\(bone)' per VRMC_vrm_animation spec")
            #endif
        }

        #if DEBUG
        if debugBonesToLog.contains(bone) {
            vrmLogLoader("[VRMAnimationLoader] node \(nodeIndex) (\(nodeName)) → \(bone)")
            if rotationSampler != nil {
                vrmLogLoader("  rotation sampler ready (interpolation: \(tracks["rotation"]?.interpolation.description ?? "none"))")
            }
            if translationSampler != nil {
                vrmLogLoader("  translation sampler ready (interpolation: \(tracks["translation"]?.interpolation.description ?? "none"))")
            }
        }
        #endif

        guard rotationSampler != nil || translationSampler != nil else {
            return false
        }

        let jointTrack = JointTrack(
            bone: bone,
            rotationSampler: rotationSampler,
            translationSampler: translationSampler,
            scaleSampler: scaleSampler
        )
        clip.addJointTrack(jointTrack)
        return true
    }

    // MARK: - Bone-Name Fallback Heuristics

    /// Strips namespace prefixes such as `mixamorig:`, `mixamorig1:`, or `Armature|`.
    internal static func stripNamespacePrefix(_ name: String) -> String {
        var result = name[...]
        if let colonIndex = result.lastIndex(of: ":") {
            result = result[result.index(after: colonIndex)...]
        }
        if let pipeIndex = result.lastIndex(of: "|") {
            result = result[result.index(after: pipeIndex)...]
        }
        return String(result).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Returns `true` for leaf end-effectors, rig helper bones (twist/roll/IK/FK/nub,
    /// Blender `.001` numeric duplicates), and unmapped finger sub-bones so neither
    /// fallback heuristics nor relaxed model-name matching can bind them over real joints.
    internal static func isExcludedFallbackNode(_ name: String) -> Bool {
        let base = stripNamespacePrefix(name).lowercased()
        guard !base.isEmpty else { return true }

        let tokens = base.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        let compact = tokens.joined()

        let helperTokens: Set<String> = ["end", "nub", "twist", "roll", "ik", "fk"]
        if tokens.contains(where: { helperTokens.contains($0) }) {
            return true
        }
        // VRoid secondary physics bones (e.g. J_Sec_L_Arm_01, J_Sec_L_CoatSkirt_01)
        // must never match humanoid limbs during fallback heuristics.
        if base.hasPrefix("j_sec") || base.contains("_sec_") || (tokens.count >= 2 && tokens[0] == "j" && tokens[1] == "sec") {
            return true
        }
        if compact.hasSuffix("headtop") || compact.hasSuffix("nub") {
            return true
        }
        if tokens.contains(where: { $0.count >= 3 && $0.allSatisfy(\.isNumber) }) {
            return true
        }
        if compact.contains("thumb") || compact.contains("index") || compact.contains("middle")
            || compact.contains("ring") || compact.contains("pinky") || compact.contains("little")
            || compact.contains("finger") {
            return true
        }
        return false
    }

    private static func resolveHumanoidBone(
        nodeIndex: Int,
        nodeName: String,
        animationNodeToBone: [Int: VRMHumanoidBone],
        modelNameToBone: [String: VRMHumanoidBone]
    ) -> (bone: VRMHumanoidBone, priority: Int)? {
        if let mappedBone = animationNodeToBone[nodeIndex] {
            return (mappedBone, 0)
        }
        let norm = normalize(nodeName)
        if !norm.isEmpty, let exactBone = modelNameToBone[norm] {
            return (exactBone, 1)
        }
        if isExcludedFallbackNode(nodeName) {
            return nil
        }
        if let heuristic = heuristicBone(forNodeName: nodeName) {
            return (heuristic, 2)
        }
        guard norm.count >= 3 else { return nil }

        // Unique relaxed fallback against the target model's humanoid node names:
        // prefer suffix matches, then general substring matches, only when unambiguous.
        let suffixMatches = Set(modelNameToBone.compactMap { key, bone in
            (key.hasSuffix(norm) || norm.hasSuffix(key)) ? bone : nil
        })
        if suffixMatches.count == 1, let unique = suffixMatches.first {
            return (unique, 3)
        }
        let containsMatches = Set(modelNameToBone.compactMap { key, bone in
            (key.contains(norm) || norm.contains(key)) ? bone : nil
        })
        if containsMatches.count == 1, let unique = containsMatches.first {
            return (unique, 3)
        }
        return nil
    }

    private static func buildNodeDepths(document: GLTFDocument) -> [Int: Int] {
        guard let nodes = document.nodes, !nodes.isEmpty else { return [:] }
        var parentOf: [Int: Int] = [:]
        for (parentIdx, node) in nodes.enumerated() {
            for childIdx in node.children ?? [] {
                parentOf[childIdx] = parentIdx
            }
        }
        var depths: [Int: Int] = [:]
        for idx in 0..<nodes.count {
            var depth = 0
            var cursor = idx
            var visited: Set<Int> = [idx]
            while let parent = parentOf[cursor], visited.insert(parent).inserted {
                depth += 1
                cursor = parent
            }
            depths[idx] = depth
        }
        return depths
    }

    /// Fallback heuristic mapping node names to `VRMHumanoidBone` when the VRMA
    /// extension and target model humanoid map do not supply an exact match.
    ///
    /// Recognizes VRM 1.0 (`leftUpperArm`), Unity/VRM 0.0 (`J_Bip_L_UpperArm`),
    /// Mixamo (`mixamorig:Spine`/`Spine1`/`Spine2`, `mixamorig:LeftArm`, `mixamorig:LeftForeArm`,
    /// `mixamorig:LeftUpLeg`), and Blender (`arm.L`, `thigh.R`, `Armature|Hips`) conventions.
    internal static func heuristicBone(forNodeName name: String) -> VRMHumanoidBone? {
        guard !isExcludedFallbackNode(name) else { return nil }

        let base = stripNamespacePrefix(name).lowercased()
        let tokens = base.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
        let compact = tokens.joined()

        let isLeft = base.contains("left")
            || base.contains("_l_")
            || base.hasSuffix(".l") || base.contains(".l.") || base.contains(".l_")
            || base.hasSuffix("_l") || base.hasSuffix("-l") || base.contains("-l-")
            || base.hasPrefix("l_") || base.hasPrefix("l.") || base.hasPrefix("l-")
            || tokens.contains("l")
        let isRight = base.contains("right")
            || base.contains("_r_")
            || base.hasSuffix(".r") || base.contains(".r.") || base.contains(".r_")
            || base.hasSuffix("_r") || base.hasSuffix("-r") || base.contains("-r-")
            || base.hasPrefix("r_") || base.hasPrefix("r.") || base.hasPrefix("r-")
            || tokens.contains("r")

        // Torso (unilateral)
        if !isLeft && !isRight {
            if compact.contains("hips") || compact.contains("pelvis") { return .hips }
            if compact.contains("upperchest") || (compact.contains("upper") && compact.contains("chest")) { return .upperChest }
            if compact.contains("chest") { return .chest }
            if compact.hasSuffix("spine2") || compact.hasSuffix("spine02") { return .upperChest }
            if compact.hasSuffix("spine1") || compact.hasSuffix("spine01") { return .chest }
            if compact.contains("spine") { return .spine }
            if compact.contains("neck") { return .neck }
            if compact.contains("head") { return .head }
            return nil
        }

        // Ambiguous side indicators
        guard isLeft != isRight else { return nil }

        // Build side-stripped stem for unambiguous synonym matching (e.g. "LeftArm" -> "arm",
        // "arm.L" -> "arm", "LeftUpLeg" -> "upleg", "thigh.R" -> "thigh").
        let nonSideTokens = tokens.filter { token in
            token != "l" && token != "r" && token != "left" && token != "right"
        }
        let stem = nonSideTokens
            .joined()
            .replacingOccurrences(of: "left", with: "")
            .replacingOccurrences(of: "right", with: "")

        if stem.contains("shoulder") || stem.contains("clavicle") {
            return isLeft ? .leftShoulder : .rightShoulder
        }
        if stem.contains("lowerarm") || stem.contains("forearm") {
            return isLeft ? .leftLowerArm : .rightLowerArm
        }
        if stem.contains("upperarm") || stem == "arm" || nonSideTokens.contains("arm") {
            return isLeft ? .leftUpperArm : .rightUpperArm
        }
        if stem.contains("hand") && !stem.contains("arm") {
            return isLeft ? .leftHand : .rightHand
        }
        if stem.contains("upperleg") || stem.contains("upleg") || stem.contains("thigh") {
            return isLeft ? .leftUpperLeg : .rightUpperLeg
        }
        if stem.contains("lowerleg") || stem.contains("shin") || stem.contains("calf")
            || stem == "leg" || nonSideTokens.contains("leg") {
            return isLeft ? .leftLowerLeg : .rightLowerLeg
        }
        if stem.contains("toe") {
            return isLeft ? .leftToes : .rightToes
        }
        if stem.contains("foot") {
            return isLeft ? .leftFoot : .rightFoot
        }

        return nil
    }

    // MARK: - Non-Humanoid Track Processing

    private static func processNonHumanoidTrack(
        nodeName: String,
        tracks: [String: KeyTrack],
        animationRestTransforms: [Int: RestTransform],
        nodeIndex: Int,
        clip: inout AnimationClip
    ) {
        // For non-humanoid nodes, we don't do rest-pose retargeting.
        // VRM 0.0 → 1.0 conversion is already applied at model load time.
        let animationRest = animationRestTransforms[nodeIndex] ?? RestTransform.identity

        // Use animation rest pose from node hierarchy (NOT from animation keyframes)
        let rotationRest = animationRest.rotation
        let translationRest = animationRest.translation
        let scaleRest = animationRest.scale

        var rotationSampler: ((Float) -> simd_quatf)? = nil
        if let rot = tracks["rotation"] {
            // No model rest for non-humanoid - use animation data directly
            rotationSampler = makeRotationSampler(track: rot,
                                                  animationRestRotation: rotationRest,
                                                  animationRestWorldRotation: animationRest.worldRotation,
                                                  modelRestRotation: nil,
                                                  modelRestWorldRotation: nil)
        }

        var translationSampler: ((Float) -> simd_float3)? = nil
        if let trans = tracks["translation"] {
            translationSampler = makeTranslationSampler(track: trans,
                                                        animationRestTranslation: translationRest,
                                                        modelRestTranslation: nil)
        }

        var scaleSampler: ((Float) -> simd_float3)? = nil
        if let scl = tracks["scale"] {
            scaleSampler = makeScaleSampler(track: scl,
                                            animationRestScale: scaleRest,
                                            modelRestScale: nil)
        }

        #if DEBUG
        // Log first few non-humanoid nodes for debugging
        if nodeIndex < 5 || nodeName.contains("Hair") || nodeName.contains("Bust") {
            vrmLogLoader("[VRMAnimationLoader] NON-HUMANOID node \(nodeIndex) (\(nodeName))")
        }
        #endif

        let nodeTrack = NodeTrack(
            nodeName: nodeName,
            rotationSampler: rotationSampler,
            translationSampler: translationSampler,
            scaleSampler: scaleSampler
        )
        clip.addNodeTrack(nodeTrack)
    }

}

// MARK: - Helpers

/// Extracts the JSON chunk bytes from a GLB container for supplementary raw
/// parsing (e.g. per-animation `extras` fields not surfaced by `GLTFDocument`).
/// Returns an empty `Data` on any format error so callers can `try?`-elide it.
private func glbJsonChunk(from data: Data) -> Data {
    guard data.count >= 12 else { return Data() }
    let magic = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 0, as: UInt32.self) }
    guard magic == 0x46546C67 else { return Data() } // "glTF"
    var offset = 12
    while offset + 8 <= data.count {
        let chunkLength = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self) })
        let chunkType = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset + 4, as: UInt32.self) }
        let start = offset + 8
        let end = start + chunkLength
        guard end <= data.count else { break }
        if chunkType == 0x4E4F534A { // "JSON"
            return data.subdata(in: start..<end)
        }
        offset = end
    }
    return Data()
}

private func mix(_ a: SIMD3<Float>, _ b: SIMD3<Float>, t: Float) -> SIMD3<Float> {
    return a + (b - a) * t
}

private func normalize(_ name: String) -> String {
    // Strip namespace prefixes, lowercase, and keep alphanumerics to make matching resilient across pipelines
    let lower = VRMAnimationLoader.stripNamespacePrefix(name).lowercased()
    let filtered = lower.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }
    return String(String.UnicodeScalarView(filtered))
}

private func intValue(from any: Any) -> Int? {
    if let int = any as? Int {
        return int
    }
    if let double = any as? Double {
        return Int(double)
    }
    if let string = any as? String, let int = Int(string) {
        return int
    }
    return nil
}

#if DEBUG
private let debugBonesToLog: Set<VRMHumanoidBone> = [
    .hips, .spine, .chest, .upperChest, .neck, .head,
    .leftUpperArm, .leftLowerArm, .rightUpperArm, .rightLowerArm
]
#endif

private func componentCount(for path: String) -> Int? {
    switch path {
    case "rotation": return 4
    case "translation", "scale": return 3
    default: return nil
    }
}

// Rotation Retargeting (Delta-Based)
//
// VRM ANIMATION SPEC:
// ------------------
// VRMA animations target humanoid bones identified by extension data.
// Retargeting transforms animation from animation's rest space to model's rest space.
//
// Spec: https://github.com/vrm-c/vrm-specification/blob/master/specification/VRMC_vrm_animation-1.0/
//
// Formula (per VRMC_node_constraint-1.0):
//   delta = inverse(animationRestRotation) * animationRotation
//   result = modelRestRotation * delta
//
// This works for all cases:
// - Identical rest poses: delta = animRotation, result = modelRest * animRotation
// - Different rest poses: delta transforms animation to model's coordinate frame
//
private func makeRotationSampler(track: KeyTrack,
                                 animationRestRotation: simd_quatf,
                                 animationRestWorldRotation: simd_quatf,
                                 modelRestRotation: simd_quatf?,
                                 modelRestWorldRotation: simd_quatf?) -> ((Float) -> simd_quatf)? {
    let L_A = simd_normalize(animationRestRotation)
    let W_A = simd_normalize(animationRestWorldRotation)

    // Non-humanoid tracks pass nil for model rest — there's no model-
    // side bone to normalise against, so the animation rotation flows
    // through unchanged.
    guard let modelRest = modelRestRotation,
          let modelWorld = modelRestWorldRotation else {
        return { t in sampleQuaternion(track, at: t) }
    }
    let L_B = simd_normalize(modelRest)
    let W_B = simd_normalize(modelWorld)

    // VRM 1.0 pose-normalisation (`how_to_transform_human_pose.md`):
    //
    //   Normalized       = W_A · L_A⁻¹ · A.LocalRotation · W_A⁻¹
    //   B.LocalRotation  = L_B · W_B⁻¹ · Normalized · W_B
    //
    // Combined: B = L_B · W_B⁻¹ · W_A · L_A⁻¹ · A · W_A⁻¹ · W_B
    //
    // For two rigs that share the same world-rest orientation
    // (`W_A == W_B`), the W terms cancel and the formula collapses to
    // `B = L_B · L_A⁻¹ · A` — the previous "delta retargeting" formula.
    // For VRMAs authored on a different rest pose (e.g. arms-forward
    // when the model is T-pose) the W terms perform the change-of-
    // basis that aligns the animation's world frame with the model's.
    // VMK#269 was the regression where the W terms were missing.
    let invL_A = simd_inverse(L_A)
    let invW_A = simd_inverse(W_A)
    let invW_B = simd_inverse(W_B)
    let cLeft = simd_normalize(L_B * invW_B * W_A * invL_A)
    let cRight = simd_normalize(invW_A * W_B)
    return { t in
        let A = sampleQuaternion(track, at: t)
        return simd_normalize(cLeft * A * cRight)
    }
}

// Translation Retargeting with Delta-Based Alignment
//
// ROOT MOTION POLICY:
// -------------------
// Translation deltas (including hips XYZ) are applied in LOCAL humanoid space.
// This means hips translation from the animation moves the character relative to
// its own coordinate frame, not the scene/world.
//
// Current Behavior:
//   • Hips XZ translation = character-relative horizontal movement (walk cycles, shifts)
//   • Hips Y translation = vertical movement (crouch, jump, body bounce)
//   • All deltas preserve animation intent while adapting to different skeleton proportions
//
// For Scene Locomotion (Future):
//   If you need the character to move through the world based on animation:
//   1. Extract hips XZ deltas separately (before applying to bone)
//   2. Accumulate as "root motion" vector
//   3. Apply to character's scene transform (not skeleton)
//   4. Optionally zero out the hips XZ in the skeleton to prevent "double movement"
//
// See also: AnimationPlayer.update() for frame-by-frame sampling
//
private func makeTranslationSampler(track: KeyTrack,
                                    animationRestTranslation: SIMD3<Float>,
                                    modelRestTranslation: SIMD3<Float>?) -> ((Float) -> SIMD3<Float>)? {
    guard let modelRest = modelRestTranslation else {
        return { t in sampleVector3(track, at: t) }
    }

    let restDelta = modelRest - animationRestTranslation
    return { t in
        sampleVector3(track, at: t) + restDelta
    }
}

private func makeScaleSampler(track: KeyTrack,
                              animationRestScale: SIMD3<Float>,
                              modelRestScale: SIMD3<Float>?) -> ((Float) -> SIMD3<Float>)? {
    guard let modelRest = modelRestScale else {
        return { t in sampleVector3(track, at: t) }
    }

    return { t in
        let animScale = sampleVector3(track, at: t)
        let ratio = safeDivide(animScale, by: animationRestScale)
        return modelRest * ratio
    }
}

// Expression Weight Sampler
// Extracts the X component of a translation track as the expression weight.
// VRMA expression tracks encode weight as translation.x (0.0 to 1.0).
// Spec (VRMC_vrm_animation-1.0): "The implementation must clamp the value to [0, 1]."
private func makeExpressionWeightSampler(track: KeyTrack) -> (Float) -> Float {
    return { t in
        let translation = sampleVector3(track, at: t)
        return simd_clamp(translation.x, 0, 1)
    }
}

// Quaternion + Vector3 keyframe sampling delegates to GLTFCore's shared
// `gltfSampleQuaternion` / `gltfSampleVector3` so both VRMMetalKit (VRMA
// playback) and GLTFMetalKit (glTF animation) interpolate via the same
// spec-correct math — including `simd_slerp` for LINEAR rotations and
// shortest-arc fixup on CUBICSPLINE rotation tangents.

private func sampleQuaternion(_ track: KeyTrack, at time: Float) -> simd_quatf {
    guard track.componentCount == 4, !track.times.isEmpty else {
        return simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    }
    return gltfSampleQuaternion(
        times: track.times,
        values: track.values,
        interpolation: track.interpolation.asGLTFCore,
        at: time
    )
}

private func sampleVector3(_ track: KeyTrack, at time: Float) -> SIMD3<Float> {
    guard track.componentCount == 3, !track.times.isEmpty else {
        return SIMD3<Float>(repeating: 0)
    }
    return gltfSampleVector3(
        times: track.times,
        values: track.values,
        interpolation: track.interpolation.asGLTFCore,
        at: time
    )
}

private extension Interpolation {
    var asGLTFCore: GLTFKeyframeInterpolation {
        switch self {
        case .linear:      return .linear
        case .step:        return .step
        case .cubicSpline: return .cubicSpline
        }
    }
}

private func buildAnimationRestTransforms(document: GLTFDocument) -> [Int: RestTransform] {
    guard let nodes = document.nodes else { return [:] }
    var map: [Int: RestTransform] = [:]
    for (index, node) in nodes.enumerated() {
        map[index] = RestTransform(node: node)
    }
    // Compute world rest rotation `W` for every node by walking up the
    // parent chain. Required for the VMK#269 fix: the VRM 1.0 spec's
    // pose-normalisation formula needs both the local and world rest
    // rotations on each side of the retargeting transform.
    let parents = buildGLTFParentMap(nodes: nodes)
    // Snapshot the local-only map so the W computation reads a frozen
    // copy while we mutate `worldRotation` in `map`. Swift exclusivity
    // forbids overlapping inout + read access to the same dictionary.
    let localOnly = map
    for index in nodes.indices {
        map[index]?.worldRotation = computeWorldRotation(nodeIndex: index,
                                                          parents: parents,
                                                          restMap: localOnly)
    }
    return map
}

func buildModelRestTransforms(model: VRMModel?) -> [VRMHumanoidBone: RestTransform] {
    guard let model, let humanoid = model.humanoid else { return [:] }

    // Build all-node rest transforms first so we can compute `W` for any
    // humanoid bone by walking up the parent chain — humanoid bones
    // generally have non-humanoid ancestors (armature root, scene root)
    // whose rotations contribute to `W`.
    // The rest (bind) pose is `VRMNode.initial*`: it is captured at load and,
    // for VRM 0.x, carries the Ry180 conversion the runtime skeleton uses.
    // The raw glTF node data is pre-conversion and would retarget VRM0 models
    // onto the wrong frame. Fall back to the glTF node only when the runtime
    // node is absent.
    var allRest: [Int: RestTransform] = [:]
    let parents: [Int: Int]
    let nodeCount: Int

    if let gltfNodes = model.gltf?.nodes {
        nodeCount = gltfNodes.count
        for (index, node) in gltfNodes.enumerated() {
            if let runtimeNode = model.nodes[safe: index] {
                allRest[index] = RestTransform(bindPoseOf: runtimeNode)
            } else {
                allRest[index] = RestTransform(node: node)
            }
        }
        parents = buildGLTFParentMap(nodes: gltfNodes)
    } else {
        guard !model.nodes.isEmpty else { return [:] }
        nodeCount = model.nodes.count
        var nodeIndexByID: [ObjectIdentifier: Int] = [:]
        nodeIndexByID.reserveCapacity(nodeCount)
        for (index, runtimeNode) in model.nodes.enumerated() {
            nodeIndexByID[ObjectIdentifier(runtimeNode)] = index
            allRest[index] = RestTransform(bindPoseOf: runtimeNode)
        }
        var runtimeParents: [Int: Int] = [:]
        for (index, runtimeNode) in model.nodes.enumerated() {
            if let parent = runtimeNode.parent,
               let parentIdx = nodeIndexByID[ObjectIdentifier(parent)] {
                runtimeParents[index] = parentIdx
            }
        }
        parents = runtimeParents
    }

    let localOnly = allRest
    for index in 0..<nodeCount {
        allRest[index]?.worldRotation = computeWorldRotation(nodeIndex: index,
                                                             parents: parents,
                                                             restMap: localOnly)
    }

    var map: [VRMHumanoidBone: RestTransform] = [:]
    for bone in VRMHumanoidBone.allCases {
        guard let nodeIndex = humanoid.getBoneNode(bone),
              nodeIndex < nodeCount else { continue }
        // Bind pose only, never the runtime transform (which animations mutate).
        map[bone] = allRest[nodeIndex]
    }
    return map
}

/// Build a child→parent index map from a glTF node array's `children`
/// fields. Nodes without a parent (scene roots) are absent from the map.
private func buildGLTFParentMap(nodes: [GLTFNode]) -> [Int: Int] {
    var parents: [Int: Int] = [:]
    for (parentIdx, node) in nodes.enumerated() {
        guard let children = node.children else { continue }
        for childIdx in children {
            parents[childIdx] = parentIdx
        }
    }
    return parents
}

/// Walk up the parent chain from `nodeIndex` and compute the cumulative
/// world-space rest rotation: `W_node = W_parent · L_node`.
///
/// Iterates parent-first so we don't recurse for deep hierarchies. The
/// terminating root contributes its own local rotation as the seed.
private func computeWorldRotation(nodeIndex: Int,
                                  parents: [Int: Int],
                                  restMap: [Int: RestTransform]) -> simd_quatf {
    // Collect the chain from root to this node.
    var chain: [Int] = [nodeIndex]
    var current = nodeIndex
    while let parent = parents[current] {
        chain.append(parent)
        current = parent
    }
    // Compose root → leaf: W_node = L_root · L_a · L_b · … · L_node
    var w = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
    for idx in chain.reversed() {
        if let local = restMap[idx]?.rotation {
            w = simd_normalize(w * local)
        }
    }
    return w
}

struct RestTransform {
    var rotation: simd_quatf
    var translation: SIMD3<Float>
    var scale: SIMD3<Float>
    /// World-space rest rotation `W` — cumulative product of this node's
    /// rest rotation with every ancestor's rest rotation back to the root.
    /// Defaults to the local rotation; callers must set this after
    /// constructing the per-node map so the parent chain is known.
    ///
    /// Used by `makeRotationSampler` to implement the VRM 1.0 spec's
    /// world-space normalisation (see `how_to_transform_human_pose.md` in
    /// the spec repo). Without `W` the retargeting formula assumes
    /// `W_A == W_B`, which fails as soon as a VRMA's authored rest pose
    /// differs from the model's T-pose orientation (VMK#269).
    var worldRotation: simd_quatf

    static let identity = RestTransform(rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
                                         translation: SIMD3<Float>(repeating: 0),
                                         scale: SIMD3<Float>(repeating: 1),
                                         worldRotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))

    init(rotation: simd_quatf,
         translation: SIMD3<Float>,
         scale: SIMD3<Float>,
         worldRotation: simd_quatf? = nil) {
        self.rotation = rotation
        self.translation = translation
        self.scale = scale
        // Default world rotation to the local — callers that have parent
        // hierarchy must overwrite this with the cumulative product.
        self.worldRotation = worldRotation ?? rotation
    }

    init(node: GLTFNode) {
        if let matrix = node.matrix, matrix.count == 16 {
            let components = decomposeMatrix(GLTFSceneGraph.localMatrix(for: node))
            self.init(rotation: components.rotation,
                      translation: components.translation,
                      scale: components.scale)
        } else {
            let rotation: simd_quatf
            if let r = node.rotation, r.count == 4 {
                rotation = simd_normalize(simd_quatf(ix: r[0], iy: r[1], iz: r[2], r: r[3]))
            } else {
                rotation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            }

            let translation: SIMD3<Float>
            if let t = node.translation, t.count == 3 {
                translation = SIMD3<Float>(t[0], t[1], t[2])
            } else {
                translation = SIMD3<Float>(repeating: 0)
            }

            let scale: SIMD3<Float>
            if let s = node.scale, s.count == 3 {
                scale = SIMD3<Float>(s[0], s[1], s[2])
            } else {
                scale = SIMD3<Float>(repeating: 1)
            }

            self.init(rotation: rotation, translation: translation, scale: scale)
        }
    }

    init(node: VRMNode) {
        self.init(rotation: simd_normalize(node.rotation),
                  translation: node.translation,
                  scale: node.scale)
    }

    /// The node's bind pose as captured at load (post VRM 0.x conversion).
    init(bindPoseOf node: VRMNode) {
        self.init(rotation: simd_normalize(node.initialRotation),
                  translation: node.initialTranslation,
                  scale: node.initialScale)
    }
}

private func safeDivide(_ numerator: SIMD3<Float>, by denominator: SIMD3<Float>) -> SIMD3<Float> {
    let epsilon: Float = 1e-6
    return SIMD3<Float>(
        numerator.x / (abs(denominator.x) > epsilon ? denominator.x : 1),
        numerator.y / (abs(denominator.y) > epsilon ? denominator.y : 1),
        numerator.z / (abs(denominator.z) > epsilon ? denominator.z : 1)
    )
}

// MARK: - VRM 0.0 Coordinate Conversion
private func decomposeMatrix(_ matrix: float4x4) -> (translation: SIMD3<Float>, rotation: simd_quatf, scale: SIMD3<Float>) {
    let translation = SIMD3<Float>(matrix.columns.3.x, matrix.columns.3.y, matrix.columns.3.z)

    var column0 = SIMD3<Float>(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z)
    var column1 = SIMD3<Float>(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z)
    var column2 = SIMD3<Float>(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z)

    var scaleX = length(column0)
    var scaleY = length(column1)
    var scaleZ = length(column2)

    if scaleX > 1e-6 { column0 /= scaleX } else { scaleX = 1 }
    if scaleY > 1e-6 { column1 /= scaleY } else { scaleY = 1 }
    if scaleZ > 1e-6 { column2 /= scaleZ } else { scaleZ = 1 }

    var rotationMatrix = float3x3(columns: (column0, column1, column2))

    // Correct for negative scale
    if simd_determinant(rotationMatrix) < 0 {
        scaleX = -scaleX
        rotationMatrix.columns.0 = -rotationMatrix.columns.0
    }

    let rotation = simd_quatf(rotationMatrix)
    let scale = SIMD3<Float>(scaleX, scaleY, scaleZ)

    return (translation, rotation, scale)
}
