//
// Copyright 2026 Arkavo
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
import GLTFCore
import simd

/// One control vertex along a GPU hair guide curve.
public struct VRMHairStrandControlPoint: Codable, Equatable, Hashable, Sendable {
    /// Position in head-local bind space (when `space == .headLocal`) or model bind space.
    public var position: SIMD3<Float>
    /// Base individual strand radius in meters (typically `0.0012...0.0032`).
    public var radius: Float
    /// Indices into the strand asset's joint node table.
    public var joints: SIMD4<UInt32>
    /// Normalized skinning weights corresponding to `joints`.
    public var weights: SIMD4<Float>

    public init(
        position: SIMD3<Float>,
        radius: Float = 0.0022,
        joints: SIMD4<UInt32> = .zero,
        weights: SIMD4<Float> = SIMD4<Float>(1, 0, 0, 0)
    ) {
        self.position = position
        self.radius = radius
        self.joints = joints
        self.weights = weights
    }

    enum CodingKeys: String, CodingKey {
        case position, radius, joints, weights
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let position = try c.decode(SIMD3<Float>.self, forKey: .position)
        let radius = try c.decodeIfPresent(Float.self, forKey: .radius) ?? 0.0022
        let joints = try c.decodeIfPresent(SIMD4<UInt32>.self, forKey: .joints) ?? .zero
        let weights = try c.decodeIfPresent(SIMD4<Float>.self, forKey: .weights) ?? SIMD4<Float>(1, 0, 0, 0)
        self.init(position: position, radius: radius, joints: joints, weights: weights)
    }
}

/// Guide curve driving a procedural clump of GPU-tessellated hair strands in Metal mesh shaders.
public struct VRMHairStrandGuide: Codable, Equatable, Hashable, Sendable {
    public var controlPoints: [VRMHairStrandControlPoint]
    /// Number of child strands emitted around this guide at `strandDensityScale == 1.0` (`1...32`).
    public var strandsInClump: Int
    /// Cross-sectional radius of the clump around the guide curve in meters.
    public var clumpRadiusM: Float
    /// Helical wave / curl displacement amplitude in meters.
    public var curlAmplitudeM: Float
    /// Curl turns along the full length of the guide.
    public var curlFrequency: Float
    /// Random tip/outer flyaway displacement amplitude in meters.
    public var frizzAmplitudeM: Float
    /// Per-clump linear RGB tint multiplier.
    public var colorTint: SIMD3<Float>
    /// Per-clump ribbon width multiplier.
    public var widthMultiplier: Float
    /// Deterministic RNG seed for repeatable strand placement.
    public var seed: UInt32

    public init(
        controlPoints: [VRMHairStrandControlPoint],
        strandsInClump: Int = 20,
        clumpRadiusM: Float = 0.016,
        curlAmplitudeM: Float = 0.004,
        curlFrequency: Float = 1.5,
        frizzAmplitudeM: Float = 0.003,
        colorTint: SIMD3<Float> = SIMD3<Float>(1, 1, 1),
        widthMultiplier: Float = 1.0,
        seed: UInt32 = 1
    ) {
        self.controlPoints = controlPoints
        self.strandsInClump = max(1, min(strandsInClump, 32))
        self.clumpRadiusM = clumpRadiusM
        self.curlAmplitudeM = curlAmplitudeM
        self.curlFrequency = curlFrequency
        self.frizzAmplitudeM = frizzAmplitudeM
        self.colorTint = colorTint
        self.widthMultiplier = widthMultiplier
        self.seed = seed
    }

    enum CodingKeys: String, CodingKey {
        case controlPoints, strandsInClump, clumpRadiusM, curlAmplitudeM
        case curlFrequency, frizzAmplitudeM, colorTint, widthMultiplier, seed
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let controlPoints = try c.decode([VRMHairStrandControlPoint].self, forKey: .controlPoints)
        let strandsInClump = try c.decodeIfPresent(Int.self, forKey: .strandsInClump) ?? 20
        let clumpRadiusM = try c.decodeIfPresent(Float.self, forKey: .clumpRadiusM) ?? 0.016
        let curlAmplitudeM = try c.decodeIfPresent(Float.self, forKey: .curlAmplitudeM) ?? 0.004
        let curlFrequency = try c.decodeIfPresent(Float.self, forKey: .curlFrequency) ?? 1.5
        let frizzAmplitudeM = try c.decodeIfPresent(Float.self, forKey: .frizzAmplitudeM) ?? 0.003
        let colorTint = try c.decodeIfPresent(SIMD3<Float>.self, forKey: .colorTint) ?? SIMD3<Float>(1, 1, 1)
        let widthMultiplier = try c.decodeIfPresent(Float.self, forKey: .widthMultiplier) ?? 1.0
        let seed = try c.decodeIfPresent(UInt32.self, forKey: .seed) ?? 1
        self.init(
            controlPoints: controlPoints,
            strandsInClump: strandsInClump,
            clumpRadiusM: clumpRadiusM,
            curlAmplitudeM: curlAmplitudeM,
            curlFrequency: curlFrequency,
            frizzAmplitudeM: frizzAmplitudeM,
            colorTint: colorTint,
            widthMultiplier: widthMultiplier,
            seed: seed
        )
    }
}

/// Coordinate space of a ``VRMHairStrandAsset``'s guide control points.
public enum VRMHairStrandSpace: String, Codable, Equatable, Hashable, Sendable {
    /// Control points are authored relative to the host's `head` humanoid bone.
    case headLocal
    /// Control points are authored in host model bind space and driven by explicit host node indices.
    case modelBindSpace
}

/// Portable guide-curve hair asset for the Ultra Metal 4 `object` + `mesh` shader strand pipeline
/// (`ARKAVO_hair_strands` extension payload).
public struct VRMHairStrandAsset: Codable, Equatable, Hashable, Sendable {
    public static let extensionName = "ARKAVO_hair_strands"
    public static let currentSchemaVersion = "0.1"

    public static let defaultOmbreStyle = VRMHairStyle.ombre(
        root: SIMD3<Float>(0.08, 0.05, 0.04),
        mid: SIMD3<Float>(0.22, 0.13, 0.09),
        tip: SIMD3<Float>(0.36, 0.22, 0.14)
    )

    public var schemaVersion: String
    public var name: String
    public var space: VRMHairStrandSpace
    public var guides: [VRMHairStrandGuide]
    /// Optional host node indices (into `VRMModel.nodes`) driving skinned guides in `.modelBindSpace`.
    public var jointNodeIndices: [Int]
    /// Optional skull fit metadata enabling automatic scaling across adult, teen, and chibi heads.
    public var headFit: VRMHairFitMetadata?
    /// Default 3-stop pigment and highlight styling for this strand hairstyle.
    public var defaultStyle: VRMHairStyle

    public init(
        name: String,
        space: VRMHairStrandSpace = .headLocal,
        guides: [VRMHairStrandGuide],
        jointNodeIndices: [Int] = [],
        headFit: VRMHairFitMetadata? = VRMHairFitMetadata(),
        defaultStyle: VRMHairStyle = VRMHairStrandAsset.defaultOmbreStyle,
        schemaVersion: String = VRMHairStrandAsset.currentSchemaVersion
    ) {
        self.schemaVersion = schemaVersion
        self.name = name
        self.space = space
        self.guides = guides
        self.jointNodeIndices = jointNodeIndices
        self.headFit = headFit
        self.defaultStyle = defaultStyle
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion, name, space, guides, jointNodeIndices, headFit, defaultStyle
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let schemaVersion = try c.decode(String.self, forKey: .schemaVersion)
        let name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
        let space = try c.decode(VRMHairStrandSpace.self, forKey: .space)
        let guides = try c.decode([VRMHairStrandGuide].self, forKey: .guides)
        let jointNodeIndices = try c.decodeIfPresent([Int].self, forKey: .jointNodeIndices) ?? []
        let headFit = try c.decodeIfPresent(VRMHairFitMetadata.self, forKey: .headFit)
        let defaultStyle = try c.decodeIfPresent(VRMHairStyle.self, forKey: .defaultStyle) ?? Self.defaultOmbreStyle
        self.init(
            name: name,
            space: space,
            guides: guides,
            jointNodeIndices: jointNodeIndices,
            headFit: headFit,
            defaultStyle: defaultStyle,
            schemaVersion: schemaVersion
        )
    }

    public var totalControlPoints: Int {
        guides.reduce(0) { $0 + $1.controlPoints.count }
    }

    public var maxStrandCount: Int {
        guides.reduce(0) { $0 + $1.strandsInClump }
    }

    internal enum ParseResult {
        case absent
        case valid(VRMHairStrandAsset)
        case invalid(String)
    }

    /// Parses and validates an optional `extensions.ARKAVO_hair_strands` payload from a glTF root document.
    /// Defaults `nodeCount` to `document.nodes?.count` when omitted. Returns `nil` when the extension is
    /// absent or fails validation.
    public static func parse(
        from document: GLTFDocument,
        nodeCount: Int? = nil,
        limits: VRMLoaderLimits = .default
    ) -> VRMHairStrandAsset? {
        let effectiveNodeCount = nodeCount ?? document.nodes?.count
        switch parseExtension(from: document, nodeCount: effectiveNodeCount, hostBufferBytes: 0, limits: limits) {
        case .valid(let asset):
            return asset
        case .absent:
            return nil
        case .invalid(let reason):
            vrmLog("[VRMHairStrandAsset] WARNING: Ignoring invalid \(extensionName) extension: \(reason)", level: .warning)
            return nil
        }
    }

    internal static func parseExtension(
        from document: GLTFDocument,
        nodeCount: Int?,
        hostBufferBytes: Int = 0,
        limits: VRMLoaderLimits
    ) -> ParseResult {
        guard let rawExtension = document.extensions?[extensionName] else {
            return .absent
        }
        guard let dict = rawExtension as? [String: Any] else {
            return .invalid("extension payload must be a JSON object")
        }

        guard let schemaVersion = dict["schemaVersion"] as? String else {
            return .invalid("missing or non-string 'schemaVersion'")
        }
        guard schemaVersion == currentSchemaVersion else {
            return .invalid("unsupported schemaVersion '\(schemaVersion)' (supported: '\(currentSchemaVersion)')")
        }

        let name: String
        if let rawName = dict["name"] {
            guard let s = rawName as? String else {
                return .invalid("'name' must be a string")
            }
            name = s
        } else {
            name = ""
        }

        guard let spaceRaw = dict["space"] as? String,
              let space = VRMHairStrandSpace(rawValue: spaceRaw) else {
            return .invalid("missing or unsupported 'space' (expected 'headLocal' or 'modelBindSpace')")
        }

        var jointNodeIndices: [Int] = []
        if let rawJoints = dict["jointNodeIndices"] {
            guard let arr = rawJoints as? [Any] else {
                return .invalid("'jointNodeIndices' must be an array of integers")
            }
            let maxJointEntries = max(0, limits.maxHairStrandJoints)
            guard arr.count <= maxJointEntries else {
                return .invalid("'jointNodeIndices' count \(arr.count) exceeds limit \(maxJointEntries)")
            }
            jointNodeIndices.reserveCapacity(arr.count)
            for (idx, elem) in arr.enumerated() {
                guard let nodeIdx = parseStrictInt(elem), nodeIdx >= 0 else {
                    return .invalid("'jointNodeIndices[\(idx)]' must be a non-negative integer")
                }
                if let nodeCount, nodeIdx >= nodeCount {
                    return .invalid("'jointNodeIndices[\(idx)]' (\(nodeIdx)) is out of range for \(nodeCount) model nodes")
                }
                jointNodeIndices.append(nodeIdx)
            }
        }

        switch space {
        case .modelBindSpace:
            guard !jointNodeIndices.isEmpty else {
                return .invalid("'modelBindSpace' requires at least one entry in 'jointNodeIndices'")
            }
        case .headLocal:
            guard jointNodeIndices.isEmpty else {
                return .invalid("'headLocal' must not specify non-empty 'jointNodeIndices'")
            }
        }

        var headFit: VRMHairFitMetadata? = nil
        if let rawFit = dict["headFit"], !(rawFit is NSNull) {
            guard let fitDict = rawFit as? [String: Any] else {
                return .invalid("'headFit' must be an object")
            }
            guard let radius = parseStrictFiniteFloat(fitDict["headRadiusM"]) else {
                return .invalid("'headFit.headRadiusM' must be a finite number")
            }
            let centerOffset: SIMD3<Float>
            if let rawOffset = fitDict["headCenterOffset"] {
                guard let vec = parseFiniteSIMD3(rawOffset) else {
                    return .invalid("'headFit.headCenterOffset' must be an array of 3 finite numbers")
                }
                centerOffset = vec
            } else {
                centerOffset = SIMD3<Float>(0, 0.085, 0)
            }
            let parsedFit = VRMHairFitMetadata(headRadiusM: radius, headCenterOffset: centerOffset)
            guard parsedFit.isValid else {
                return .invalid("'headFit' values out of valid range (headRadiusM must be in (0.02, 0.5))")
            }
            headFit = parsedFit
        }

        let defaultStyle: VRMHairStyle
        if let rawStyle = dict["defaultStyle"] {
            guard let styleDict = rawStyle as? [String: Any] else {
                return .invalid("'defaultStyle' must be an object")
            }
            switch parseHairStyle(styleDict) {
            case .success(let parsed):
                defaultStyle = parsed
            case .failure(let err):
                return .invalid(err.message)
            }
        } else {
            defaultStyle = defaultOmbreStyle
        }

        guard let rawGuides = dict["guides"] as? [Any] else {
            return .invalid("missing or non-array 'guides'")
        }
        guard !rawGuides.isEmpty else {
            return .invalid("'guides' must contain at least one guide curve")
        }
        guard rawGuides.count <= limits.maxHairStrandGuides else {
            return .invalid("guide count \(rawGuides.count) exceeds limit \(limits.maxHairStrandGuides)")
        }

        var guides: [VRMHairStrandGuide] = []
        guides.reserveCapacity(rawGuides.count)
        var totalControlPoints = 0
        let hasJointTable = !jointNodeIndices.isEmpty

        for (guideIdx, rawGuide) in rawGuides.enumerated() {
            guard let guideDict = rawGuide as? [String: Any] else {
                return .invalid("guides[\(guideIdx)] must be an object")
            }
            guard let rawPoints = guideDict["controlPoints"] as? [Any] else {
                return .invalid("guides[\(guideIdx)].controlPoints must be an array")
            }
            guard rawPoints.count >= 2 else {
                return .invalid("guides[\(guideIdx)].controlPoints must contain at least 2 points (got \(rawPoints.count))")
            }
            let (nextTotal, overflow) = totalControlPoints.addingReportingOverflow(rawPoints.count)
            if overflow || nextTotal > limits.maxHairStrandControlPoints {
                return .invalid("total control point count exceeds limit \(limits.maxHairStrandControlPoints)")
            }
            totalControlPoints = nextTotal

            let strandsInClump: Int
            if let rawStrands = guideDict["strandsInClump"] {
                guard let count = parseStrictInt(rawStrands), (1...32).contains(count) else {
                    return .invalid("guides[\(guideIdx)].strandsInClump must be an integer in 1...32")
                }
                strandsInClump = count
            } else {
                strandsInClump = 20
            }

            let clumpRadiusM: Float
            if let rawVal = guideDict["clumpRadiusM"] {
                guard let v = parseStrictFiniteFloat(rawVal), v >= 0 else {
                    return .invalid("guides[\(guideIdx)].clumpRadiusM must be a finite number >= 0")
                }
                clumpRadiusM = v
            } else {
                clumpRadiusM = 0.016
            }

            let curlAmplitudeM: Float
            if let rawVal = guideDict["curlAmplitudeM"] {
                guard let v = parseStrictFiniteFloat(rawVal), v >= 0 else {
                    return .invalid("guides[\(guideIdx)].curlAmplitudeM must be a finite number >= 0")
                }
                curlAmplitudeM = v
            } else {
                curlAmplitudeM = 0.004
            }

            let curlFrequency: Float
            if let rawVal = guideDict["curlFrequency"] {
                guard let v = parseStrictFiniteFloat(rawVal), v >= 0 else {
                    return .invalid("guides[\(guideIdx)].curlFrequency must be a finite number >= 0")
                }
                curlFrequency = v
            } else {
                curlFrequency = 1.5
            }

            let frizzAmplitudeM: Float
            if let rawVal = guideDict["frizzAmplitudeM"] {
                guard let v = parseStrictFiniteFloat(rawVal), v >= 0 else {
                    return .invalid("guides[\(guideIdx)].frizzAmplitudeM must be a finite number >= 0")
                }
                frizzAmplitudeM = v
            } else {
                frizzAmplitudeM = 0.003
            }

            let colorTint: SIMD3<Float>
            if let rawVal = guideDict["colorTint"] {
                guard let vec = parseFiniteSIMD3(rawVal),
                      vec.x >= 0, vec.y >= 0, vec.z >= 0 else {
                    return .invalid("guides[\(guideIdx)].colorTint must be 3 non-negative finite numbers")
                }
                colorTint = vec
            } else {
                colorTint = SIMD3<Float>(1, 1, 1)
            }

            let widthMultiplier: Float
            if let rawVal = guideDict["widthMultiplier"] {
                guard let v = parseStrictFiniteFloat(rawVal), v > 0 else {
                    return .invalid("guides[\(guideIdx)].widthMultiplier must be a finite number > 0")
                }
                widthMultiplier = v
            } else {
                widthMultiplier = 1.0
            }

            let seed: UInt32
            if let rawVal = guideDict["seed"] {
                guard let s = parseStrictUInt32(rawVal) else {
                    return .invalid("guides[\(guideIdx)].seed must be an unsigned 32-bit integer")
                }
                seed = s
            } else {
                seed = 1
            }

            var controlPoints: [VRMHairStrandControlPoint] = []
            controlPoints.reserveCapacity(rawPoints.count)

            for (ptIdx, rawPoint) in rawPoints.enumerated() {
                guard let ptDict = rawPoint as? [String: Any] else {
                    return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)] must be an object")
                }
                guard let position = parseFiniteSIMD3(ptDict["position"]) else {
                    return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].position must be 3 finite numbers")
                }

                let radius: Float
                if let rawRadius = ptDict["radius"] {
                    guard let r = parseStrictFiniteFloat(rawRadius), r > 0 else {
                        return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].radius must be a finite number > 0")
                    }
                    radius = r
                } else {
                    radius = 0.0022
                }

                let joints: SIMD4<UInt32>
                if let rawJoints = ptDict["joints"] {
                    guard let j = parseStrictSIMD4UInt32(rawJoints) else {
                        return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].joints must be 4 unsigned 32-bit integers")
                    }
                    joints = j
                } else if space == .modelBindSpace {
                    return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)] is missing 'joints' for skinned modelBindSpace asset")
                } else {
                    joints = .zero
                }

                let weights: SIMD4<Float>
                if let rawWeights = ptDict["weights"] {
                    guard let w = parseFiniteSIMD4(rawWeights) else {
                        return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].weights must be 4 finite numbers")
                    }
                    guard w.x >= 0, w.y >= 0, w.z >= 0, w.w >= 0 else {
                        return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].weights must be non-negative")
                    }
                    let sum = w.x + w.y + w.z + w.w
                    guard sum.isFinite, abs(sum - 1.0) <= 0.02 else {
                        return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].weights must sum to 1.0 (got \(sum))")
                    }
                    weights = w
                } else if space == .modelBindSpace {
                    return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)] is missing 'weights' for skinned modelBindSpace asset")
                } else {
                    weights = SIMD4<Float>(1, 0, 0, 0)
                }

                if hasJointTable {
                    let maxSlot = jointNodeIndices.count
                    for lane in 0..<4 {
                        let slot = Int(joints[lane])
                        if slot >= maxSlot {
                            return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].joints[\(lane)] (\(slot)) is out of range for jointNodeIndices.count = \(maxSlot)")
                        }
                    }
                } else {
                    for lane in 0..<4 where joints[lane] != 0 {
                        return .invalid("guides[\(guideIdx)].controlPoints[\(ptIdx)].joints[\(lane)] (\(joints[lane])) must be 0 when jointNodeIndices is empty")
                    }
                }

                controlPoints.append(VRMHairStrandControlPoint(
                    position: position,
                    radius: radius,
                    joints: joints,
                    weights: weights
                ))
            }

            guides.append(VRMHairStrandGuide(
                controlPoints: controlPoints,
                strandsInClump: strandsInClump,
                clumpRadiusM: clumpRadiusM,
                curlAmplitudeM: curlAmplitudeM,
                curlFrequency: curlFrequency,
                frizzAmplitudeM: frizzAmplitudeM,
                colorTint: colorTint,
                widthMultiplier: widthMultiplier,
                seed: seed
            ))
        }

        // Validate estimated cumulative GPU buffer footprint before allowing upload.
        let ringCount = max(1, VRMConstants.Rendering.maxBufferedFrames)
        let guideBytes = guides.count.multipliedReportingOverflow(by: MemoryLayout<HairGuideDescriptorGPU>.stride)
        let srcPointBytes = totalControlPoints.multipliedReportingOverflow(by: MemoryLayout<HairGuideControlPointGPU>.stride)
        let skinnedPerFrame = totalControlPoints.multipliedReportingOverflow(by: MemoryLayout<HairSkinnedGuidePointGPU>.stride)
        let skinnedTotal = skinnedPerFrame.partialValue.multipliedReportingOverflow(by: ringCount)
        let jointPerFrame = max(1, jointNodeIndices.count).multipliedReportingOverflow(by: MemoryLayout<float4x4>.stride)
        let jointTotal = jointPerFrame.partialValue.multipliedReportingOverflow(by: ringCount)
        if guideBytes.overflow || srcPointBytes.overflow || skinnedPerFrame.overflow || skinnedTotal.overflow || jointPerFrame.overflow || jointTotal.overflow {
            return .invalid("estimated GPU buffer footprint overflows integer bounds")
        }
        let estimatedTotal: Int
        do {
            estimatedTotal = try VRMModel.checkedSumBufferBytes(
                [max(0, hostBufferBytes), guideBytes.partialValue, srcPointBytes.partialValue, skinnedTotal.partialValue, jointTotal.partialValue],
                limit: limits.maxTotalBufferBytes
            )
        } catch {
            return .invalid("estimated GPU buffer footprint exceeds maxTotalBufferBytes (\(limits.maxTotalBufferBytes))")
        }
        if estimatedTotal > limits.maxTotalBufferBytes {
            return .invalid("estimated GPU buffer footprint (\(estimatedTotal) bytes) exceeds maxTotalBufferBytes (\(limits.maxTotalBufferBytes))")
        }

        return .valid(VRMHairStrandAsset(
            name: name,
            space: space,
            guides: guides,
            jointNodeIndices: jointNodeIndices,
            headFit: headFit,
            defaultStyle: defaultStyle,
            schemaVersion: schemaVersion
        ))
    }

    private struct StyleParseError: Error {
        let message: String
    }

    private static func parseHairStyle(_ dict: [String: Any]) -> Result<VRMHairStyle, StyleParseError> {
        var style = defaultOmbreStyle
        if let raw = dict["gradientEnabled"] {
            guard let b = parseStrictBool(raw) else {
                return .failure(StyleParseError(message: "'defaultStyle.gradientEnabled' must be a boolean"))
            }
            style.gradientEnabled = b
        }
        if let raw = dict["rootColor"] {
            guard let v = parseFiniteSIMD3(raw), v.x >= 0, v.y >= 0, v.z >= 0 else {
                return .failure(StyleParseError(message: "'defaultStyle.rootColor' must be 3 non-negative finite numbers"))
            }
            style.rootColor = v
        }
        if let raw = dict["midColor"] {
            guard let v = parseFiniteSIMD3(raw), v.x >= 0, v.y >= 0, v.z >= 0 else {
                return .failure(StyleParseError(message: "'defaultStyle.midColor' must be 3 non-negative finite numbers"))
            }
            style.midColor = v
        }
        if let raw = dict["tipColor"] {
            guard let v = parseFiniteSIMD3(raw), v.x >= 0, v.y >= 0, v.z >= 0 else {
                return .failure(StyleParseError(message: "'defaultStyle.tipColor' must be 3 non-negative finite numbers"))
            }
            style.tipColor = v
        }
        if let raw = dict["highlightTint"] {
            guard let v = parseFiniteSIMD3(raw), v.x >= 0, v.y >= 0, v.z >= 0 else {
                return .failure(StyleParseError(message: "'defaultStyle.highlightTint' must be 3 non-negative finite numbers"))
            }
            style.highlightTint = v
        }
        if let raw = dict["tintStrength"] {
            guard let v = parseStrictFiniteFloat(raw), v >= 0, v <= 1 else {
                return .failure(StyleParseError(message: "'defaultStyle.tintStrength' must be a finite number in 0...1"))
            }
            style.tintStrength = v
        }
        if let raw = dict["rootExtent"] {
            guard let v = parseStrictFiniteFloat(raw), v >= 0, v <= 1 else {
                return .failure(StyleParseError(message: "'defaultStyle.rootExtent' must be a finite number in 0...1"))
            }
            style.rootExtent = v
        }
        if let raw = dict["tipStart"] {
            guard let v = parseStrictFiniteFloat(raw), v >= 0, v <= 1 else {
                return .failure(StyleParseError(message: "'defaultStyle.tipStart' must be a finite number in 0...1"))
            }
            style.tipStart = v
        }
        if let raw = dict["sheenMultiplier"] {
            guard let v = parseStrictFiniteFloat(raw), v >= 0, v <= 2 else {
                return .failure(StyleParseError(message: "'defaultStyle.sheenMultiplier' must be a finite number in 0...2"))
            }
            style.sheenMultiplier = v
        }
        return .success(style)
    }

    private static func isBooleanValue(_ value: Any) -> Bool {
        if type(of: value) == Bool.self { return true }
        if let n = value as? NSNumber {
            return CFGetTypeID(n) == CFBooleanGetTypeID()
        }
        return false
    }

    private static func parseStrictBool(_ value: Any?) -> Bool? {
        guard let value else { return nil }
        if type(of: value) == Bool.self, let b = value as? Bool { return b }
        if let n = value as? NSNumber, CFGetTypeID(n) == CFBooleanGetTypeID() {
            return n.boolValue
        }
        return nil
    }

    private static func parseStrictFiniteFloat(_ value: Any?) -> Float? {
        guard let value, !isBooleanValue(value) else { return nil }
        let f: Float
        if let v = value as? Float {
            f = v
        } else if let v = value as? Double {
            guard v.isFinite else { return nil }
            f = Float(v)
        } else if let v = value as? Int {
            f = Float(v)
        } else if let v = value as? Int64 {
            f = Float(v)
        } else if let v = value as? UInt32 {
            f = Float(v)
        } else if let v = value as? UInt64 {
            f = Float(v)
        } else if let n = value as? NSNumber {
            let d = n.doubleValue
            guard d.isFinite else { return nil }
            f = Float(d)
        } else {
            return nil
        }
        return f.isFinite ? f : nil
    }

    private static func parseStrictInt(_ value: Any?) -> Int? {
        guard let value, !isBooleanValue(value) else { return nil }
        if let i = value as? Int { return i }
        if let i = value as? Int64 { return Int(exactly: i) }
        if let i = value as? Int32 { return Int(i) }
        if let u = value as? UInt32 { return Int(exactly: u) }
        if let u = value as? UInt64 { return Int(exactly: u) }
        if let d = value as? Double {
            guard d.isFinite, d.rounded(.towardZero) == d,
                  d >= -9_007_199_254_740_992.0, d <= 9_007_199_254_740_992.0 else { return nil }
            return Int(d)
        }
        if let f = value as? Float {
            guard f.isFinite, f.rounded(.towardZero) == f,
                  f >= -16_777_216.0, f <= 16_777_216.0 else { return nil }
            return Int(f)
        }
        if let n = value as? NSNumber {
            let d = n.doubleValue
            guard d.isFinite, d.rounded(.towardZero) == d,
                  d >= -9_007_199_254_740_992.0, d <= 9_007_199_254_740_992.0 else { return nil }
            return Int(d)
        }
        return nil
    }

    private static func parseStrictUInt32(_ value: Any?) -> UInt32? {
        guard let value, !isBooleanValue(value) else { return nil }
        if let u = value as? UInt32 { return u }
        if let i = value as? Int { return UInt32(exactly: i) }
        if let i = value as? Int64 { return UInt32(exactly: i) }
        if let u = value as? UInt64 { return UInt32(exactly: u) }
        if let d = value as? Double {
            guard d.isFinite, d.rounded(.towardZero) == d,
                  d >= 0, d <= Double(UInt32.max) else { return nil }
            return UInt32(d)
        }
        if let n = value as? NSNumber {
            let d = n.doubleValue
            guard d.isFinite, d.rounded(.towardZero) == d,
                  d >= 0, d <= Double(UInt32.max) else { return nil }
            return UInt32(d)
        }
        return nil
    }

    private static func parseFiniteSIMD3(_ value: Any?) -> SIMD3<Float>? {
        if let vec = value as? SIMD3<Float> {
            return (vec.x.isFinite && vec.y.isFinite && vec.z.isFinite) ? vec : nil
        }
        guard let arr = value as? [Any], arr.count == 3,
              let x = parseStrictFiniteFloat(arr[0]),
              let y = parseStrictFiniteFloat(arr[1]),
              let z = parseStrictFiniteFloat(arr[2]) else {
            return nil
        }
        return SIMD3<Float>(x, y, z)
    }

    private static func parseFiniteSIMD4(_ value: Any?) -> SIMD4<Float>? {
        if let vec = value as? SIMD4<Float> {
            return (vec.x.isFinite && vec.y.isFinite && vec.z.isFinite && vec.w.isFinite) ? vec : nil
        }
        guard let arr = value as? [Any], arr.count == 4,
              let x = parseStrictFiniteFloat(arr[0]),
              let y = parseStrictFiniteFloat(arr[1]),
              let z = parseStrictFiniteFloat(arr[2]),
              let w = parseStrictFiniteFloat(arr[3]) else {
            return nil
        }
        return SIMD4<Float>(x, y, z, w)
    }

    private static func parseStrictSIMD4UInt32(_ value: Any?) -> SIMD4<UInt32>? {
        if let vec = value as? SIMD4<UInt32> {
            return vec
        }
        guard let arr = value as? [Any], arr.count == 4,
              let x = parseStrictUInt32(arr[0]),
              let y = parseStrictUInt32(arr[1]),
              let z = parseStrictUInt32(arr[2]),
              let w = parseStrictUInt32(arr[3]) else {
            return nil
        }
        return SIMD4<UInt32>(x, y, z, w)
    }
}

/// Opaque handle identifying an active GPU strand hair attachment on a ``VRMModel``.
public struct VRMHairStrandHandle: Hashable, Sendable {
    public let id: UUID
    public init(id: UUID = UUID()) { self.id = id }
}

/// Options for equipping a ``VRMHairStrandAsset`` onto a ``VRMModel``.
public struct VRMHairStrandOptions: Sendable {
    /// Automatically hides host base hair primitives while this strand hairstyle is equipped.
    /// Set to `false` when using extracted strands to augment an existing card hairstyle.
    public var hideHostHair: Bool
    /// Mutes hidden host hair SpringBone chains when `hideHostHair == true`.
    public var muteHostHairSpringBones: Bool
    /// Optional custom predicate identifying host hair materials to hide.
    public var hostHairMaterialMatcher: (@Sendable (String?) -> Bool)?
    /// Live style override (defaults to `asset.defaultStyle`).
    public var style: VRMHairStyle?
    /// Local transform offset applied relative to the head anchor for `.headLocal` assets.
    public var transform: VRMAttachmentTransform
    /// First-person camera visibility policy (defaults to `.thirdPersonOnly`, matching head-mounted hair cosmetics).
    public var firstPersonFlag: VRMFirstPersonFlag

    public init(
        hideHostHair: Bool = true,
        muteHostHairSpringBones: Bool = false,
        hostHairMaterialMatcher: (@Sendable (String?) -> Bool)? = nil,
        style: VRMHairStyle? = nil,
        transform: VRMAttachmentTransform = .identity,
        firstPersonFlag: VRMFirstPersonFlag = .thirdPersonOnly
    ) {
        self.hideHostHair = hideHostHair
        self.muteHostHairSpringBones = muteHostHairSpringBones
        self.hostHairMaterialMatcher = hostHairMaterialMatcher
        self.style = style
        self.transform = transform
        self.firstPersonFlag = firstPersonFlag
    }
}

/// Live mounted strand hair instance owned by a ``VRMModel``.
public final class VRMHairStrandInstance: @unchecked Sendable {
    public let handle: VRMHairStrandHandle
    public let asset: VRMHairStrandAsset
    public internal(set) var style: VRMHairStyle
    public internal(set) var isHidden: Bool = false
    /// First-person camera visibility policy for this strand hairstyle.
    public internal(set) var firstPersonFlag: VRMFirstPersonFlag
    /// `true` when this instance was mounted automatically from the VRM's embedded
    /// `ARKAVO_hair_strands` extension rather than attached manually.
    public let isEmbedded: Bool
    /// `true` while an explicit cosmetic hairstyle or strand override with `hideHostHair == true`
    /// temporarily suppresses this embedded strand instance.
    public internal(set) var isSuppressedByOverride: Bool = false
    /// `true` when this instance should not be skinned or rendered (`isHidden || isSuppressedByOverride`).
    public var isEffectivelyHidden: Bool { isHidden || isSuppressedByOverride }
    public internal(set) var transform: VRMAttachmentTransform
    /// Resolved uniform scale adapting `.headLocal` guides to the host's cranium radius.
    public let fitScale: Float
    /// Resolved head-local translation aligning the authored cranium center to the host's cranium center.
    public let fitTranslation: SIMD3<Float>
    /// Cranium center in host `.head`-local space (used to compute smooth macro lock normals).
    internal let hostHeadCenterLocal: SIMD3<Float>
    /// Joint nodes resolved from `asset.jointNodeIndices` (empty for pure head-anchored guides).
    internal let jointNodes: [VRMNode]
    /// Inverse bind matrices for `jointNodes` (in host model bind space).
    internal let jointInverseBindMatrices: [float4x4]
    /// Anchor node (typically host `.head`) for `.headLocal` strand guides.
    internal weak var anchorNode: VRMNode?

    internal init(
        handle: VRMHairStrandHandle,
        asset: VRMHairStrandAsset,
        style: VRMHairStyle,
        transform: VRMAttachmentTransform,
        fitScale: Float,
        fitTranslation: SIMD3<Float>,
        hostHeadCenterLocal: SIMD3<Float>,
        jointNodes: [VRMNode],
        jointInverseBindMatrices: [float4x4],
        anchorNode: VRMNode?,
        firstPersonFlag: VRMFirstPersonFlag = .thirdPersonOnly,
        isEmbedded: Bool = false
    ) {
        self.handle = handle
        self.asset = asset
        self.style = style
        self.firstPersonFlag = firstPersonFlag
        self.transform = transform
        self.fitScale = fitScale
        self.fitTranslation = fitTranslation
        self.hostHeadCenterLocal = hostHeadCenterLocal
        self.jointNodes = jointNodes
        self.jointInverseBindMatrices = jointInverseBindMatrices
        self.anchorNode = anchorNode
        self.isEmbedded = isEmbedded
    }
}

// MARK: - VRMModel GPU Strand Hair APIs

extension VRMModel {
    /// Attaches a ``VRMHairStrandAsset`` for Ultra-tier Metal 4 mesh-shader strand rendering.
    @discardableResult
    public func attachHairStrands(
        _ asset: VRMHairStrandAsset,
        options: VRMHairStrandOptions = VRMHairStrandOptions()
    ) -> VRMHairStrandHandle {
        var changedVisibility = false
        let handle = withLock {
            mountHairStrandsLocked(
                asset,
                options: options,
                isEmbedded: false,
                precomputedIBMs: nil,
                changedVisibility: &changedVisibility
            )
        }
        if changedVisibility {
            finalizeModelLocalBounds()
        }
        return handle
    }

    internal func loadEmbeddedHairStrands(
        from document: GLTFDocument,
        limits: VRMLoaderLimits
    ) {
        guard document.extensions?[VRMHairStrandAsset.extensionName] != nil else {
            return
        }
        if isVRM0 {
            recordEmbeddedHairStrandDiagnostic("ARKAVO_hair_strands requires VRM 1.0 (VRMC_vrm); VRM 0.x coordinate space is not supported")
            return
        }
        let (nodeCount, hostBytes) = withLock { (nodes.count, estimatedHostBufferBytes) }
        switch VRMHairStrandAsset.parseExtension(
            from: document,
            nodeCount: nodeCount,
            hostBufferBytes: hostBytes,
            limits: limits
        ) {
        case .absent:
            return
        case .invalid(let reason):
            recordEmbeddedHairStrandDiagnostic(reason)
            return
        case .valid(let asset):
            var diagnostic: String?
            withLock {
                if embeddedHairStrandHandle != nil { return }
                switch validateAndPrecomputeEmbeddedBindingsLocked(asset) {
                case .failure(let err):
                    diagnostic = err.message
                case .success(let precomputedIBMs):
                    var changedVisibility = false
                    let options = VRMHairStrandOptions(
                        hideHostHair: false,
                        muteHostHairSpringBones: false
                    )
                    let handle = mountHairStrandsLocked(
                        asset,
                        options: options,
                        isEmbedded: true,
                        precomputedIBMs: precomputedIBMs,
                        changedVisibility: &changedVisibility
                    )
                    embeddedHairStrandHandle = handle
                    _ = syncEmbeddedHairStrandSuppressionLocked()
                }
            }
            if let diagnostic {
                recordEmbeddedHairStrandDiagnostic(diagnostic)
            }
        }
    }

    private struct BindingValidationError: Error {
        let message: String
    }

    private func recordEmbeddedHairStrandDiagnostic(_ reason: String) {
        let diag = VRMLoadDiagnostic(extensionName: VRMHairStrandAsset.extensionName, message: reason)
        withLock {
            loadDiagnostics.append(diag)
        }
        vrmLog("[VRMModel] WARNING: Ignoring optional \(VRMHairStrandAsset.extensionName) extension: \(reason)", level: .warning)
    }

    private static func isMatrixFinite(_ m: float4x4) -> Bool {
        for c in 0..<4 {
            let col = m[c]
            if !col.x.isFinite || !col.y.isFinite || !col.z.isFinite || !col.w.isFinite {
                return false
            }
        }
        return true
    }

    private static func validatedInverseBindMatrix(of bindWorld: float4x4) -> float4x4? {
        guard isMatrixFinite(bindWorld) else { return nil }
        let det = simd_determinant(bindWorld)
        guard det.isFinite, det != 0 else { return nil }
        let inv = simd_inverse(bindWorld)
        guard isMatrixFinite(inv) else { return nil }
        let product = simd_mul(bindWorld, inv)
        guard isMatrixFinite(product) else { return nil }
        let identity = matrix_identity_float4x4
        for c in 0..<4 {
            let diff = simd_abs(product[c] - identity[c])
            if max(max(diff.x, diff.y), max(diff.z, diff.w)) > 1e-2 {
                return nil
            }
        }
        return inv
    }

    private func validateAndPrecomputeEmbeddedBindingsLocked(
        _ asset: VRMHairStrandAsset
    ) -> Result<[float4x4], BindingValidationError> {
        if asset.space == .headLocal {
            guard let headIdx = humanoid?.getBoneNode(.head),
                  nodes[safe: headIdx] != nil else {
                return .failure(BindingValidationError(
                    message: "headLocal strand guides require a valid humanoid 'head' bone node"
                ))
            }
            var boneToNode: [VRMHumanoidBone: VRMNode] = [:]
            var bindWorlds: [ObjectIdentifier: float4x4] = [:]
            if let humanoid {
                for (bone, entry) in humanoid.humanBones where entry.node >= 0 && entry.node < nodes.count {
                    let node = nodes[entry.node]
                    boneToNode[bone] = node
                    bindWorlds[ObjectIdentifier(node)] = VRMSkeletonRemapper.bindWorldMatrix(of: node)
                }
            }
            if let fit = asset.headFit, fit.headRadiusM > 0.02,
               let hostFit = estimateHostHeadFitLocked(boneToNode: boneToNode, bindWorlds: bindWorlds) {
                let fitScale = max(0.45, min(2.0, hostFit.radius / fit.headRadiusM))
                let fitTranslation = hostFit.center - fit.headCenterOffset * fitScale
                guard fitScale.isFinite,
                      fitTranslation.x.isFinite, fitTranslation.y.isFinite, fitTranslation.z.isFinite else {
                    return .failure(BindingValidationError(
                        message: "headLocal headFit produced non-finite fit transform"
                    ))
                }
            }
            return .success([])
        }

        var cachedInvByNodeIndex: [Int: float4x4] = [:]
        var ibms: [float4x4] = []
        ibms.reserveCapacity(asset.jointNodeIndices.count)
        for (slot, nodeIdx) in asset.jointNodeIndices.enumerated() {
            guard let node = nodes[safe: nodeIdx] else {
                return .failure(BindingValidationError(
                    message: "jointNodeIndices[\(slot)] (\(nodeIdx)) is out of range for \(nodes.count) model nodes"
                ))
            }
            if let cached = cachedInvByNodeIndex[nodeIdx] {
                ibms.append(cached)
            } else {
                let bindWorld = VRMSkeletonRemapper.bindWorldMatrix(of: node)
                guard let inv = Self.validatedInverseBindMatrix(of: bindWorld) else {
                    return .failure(BindingValidationError(
                        message: "jointNodeIndices[\(slot)] (node \(nodeIdx)) has a singular or non-invertible bind-pose transform"
                    ))
                }
                cachedInvByNodeIndex[nodeIdx] = inv
                ibms.append(inv)
            }
        }
        return .success(ibms)
    }

    @discardableResult
    internal func mountEmbeddedHairStrands(
        _ asset: VRMHairStrandAsset,
        style: VRMHairStyle? = nil,
        transform: VRMAttachmentTransform = .identity,
        firstPersonFlag: VRMFirstPersonFlag = .thirdPersonOnly,
        precomputedIBMs: [float4x4]? = nil
    ) -> VRMHairStrandHandle? {
        var changedVisibility = false
        let handle = withLock { () -> VRMHairStrandHandle in
            if let existing = embeddedHairStrandHandle {
                return existing
            }
            let options = VRMHairStrandOptions(
                hideHostHair: false,
                muteHostHairSpringBones: false,
                style: style,
                transform: transform,
                firstPersonFlag: firstPersonFlag
            )
            let mounted = mountHairStrandsLocked(
                asset,
                options: options,
                isEmbedded: true,
                precomputedIBMs: precomputedIBMs,
                changedVisibility: &changedVisibility
            )
            embeddedHairStrandHandle = mounted
            if syncEmbeddedHairStrandSuppressionLocked() {
                changedVisibility = true
            }
            return mounted
        }
        if changedVisibility {
            finalizeModelLocalBounds()
        }
        return handle
    }

    internal func syncEmbeddedHairStrandSuppressionLocked() -> Bool {
        guard let embeddedHandle = embeddedHairStrandHandle,
              let embedded = hairStrandInstances.first(where: { $0.handle == embeddedHandle }) else {
            return false
        }
        let shouldSuppress = !embeddedHairStrandSuppressors.isEmpty
        if embedded.isSuppressedByOverride != shouldSuppress {
            embedded.isSuppressedByOverride = shouldSuppress
            return true
        }
        return false
    }

    private func mountHairStrandsLocked(
        _ asset: VRMHairStrandAsset,
        options: VRMHairStrandOptions,
        isEmbedded: Bool,
        precomputedIBMs: [float4x4]?,
        changedVisibility: inout Bool
    ) -> VRMHairStrandHandle {
        let handle = VRMHairStrandHandle()
        let matcher = options.hostHairMaterialMatcher ?? VRMHairCosmeticOptions.defaultMatchesHostHairMaterial

        let headNode = humanoid?.getBoneNode(.head).flatMap { nodes[safe: $0] }
        var boneToNode: [VRMHumanoidBone: VRMNode] = [:]
        var bindWorlds: [ObjectIdentifier: float4x4] = [:]
        if let humanoid {
            for (bone, entry) in humanoid.humanBones where entry.node >= 0 && entry.node < nodes.count {
                let node = nodes[entry.node]
                boneToNode[bone] = node
                bindWorlds[ObjectIdentifier(node)] = VRMSkeletonRemapper.bindWorldMatrix(of: node)
            }
        }

        var fitScale: Float = 1.0
        var fitTranslation: SIMD3<Float> = .zero
        let hostFit = estimateHostHeadFitLocked(boneToNode: boneToNode, bindWorlds: bindWorlds)
        let hostHeadCenterLocal = hostFit?.center ?? SIMD3<Float>(0, 0.10, -0.014)
        if asset.space == .headLocal,
           let fit = asset.headFit, fit.headRadiusM > 0.02,
           let hostFit {
            fitScale = max(0.45, min(2.0, hostFit.radius / fit.headRadiusM))
            fitTranslation = hostFit.center - fit.headCenterOffset * fitScale
        }

        var jointNodes: [VRMNode] = []
        var ibms: [float4x4] = []
        if asset.space == .modelBindSpace && !asset.jointNodeIndices.isEmpty {
            jointNodes.reserveCapacity(asset.jointNodeIndices.count)
            ibms.reserveCapacity(asset.jointNodeIndices.count)
            if let precomputedIBMs, precomputedIBMs.count == asset.jointNodeIndices.count {
                for (slot, nodeIdx) in asset.jointNodeIndices.enumerated() {
                    jointNodes.append(nodes[nodeIdx])
                    ibms.append(precomputedIBMs[slot])
                }
            } else {
                var cachedIBM: [Int: float4x4] = [:]
                let fallbackHeadIBM = headNode.flatMap {
                    Self.validatedInverseBindMatrix(of: VRMSkeletonRemapper.bindWorldMatrix(of: $0))
                } ?? matrix_identity_float4x4
                for nodeIdx in asset.jointNodeIndices {
                    if let node = nodes[safe: nodeIdx] {
                        jointNodes.append(node)
                        if let cached = cachedIBM[nodeIdx] {
                            ibms.append(cached)
                        } else {
                            let inv = Self.validatedInverseBindMatrix(
                                of: VRMSkeletonRemapper.bindWorldMatrix(of: node)
                            ) ?? matrix_identity_float4x4
                            cachedIBM[nodeIdx] = inv
                            ibms.append(inv)
                        }
                    } else if let headNode {
                        jointNodes.append(headNode)
                        ibms.append(fallbackHeadIBM)
                    }
                }
            }
        }

        let instance = VRMHairStrandInstance(
            handle: handle,
            asset: asset,
            style: options.style ?? asset.defaultStyle,
            transform: options.transform,
            fitScale: fitScale,
            fitTranslation: fitTranslation,
            hostHeadCenterLocal: hostHeadCenterLocal,
            jointNodes: jointNodes,
            jointInverseBindMatrices: ibms,
            anchorNode: headNode,
            firstPersonFlag: options.firstPersonFlag,
            isEmbedded: isEmbedded
        )
        hairStrandInstances.append(instance)

        let recordKey = VRMAttachmentHandle(id: handle.id)
        var hiddenPrims: [(meshIndex: Int, primitiveIndex: Int)] = []
        if options.hideHostHair {
            let alreadyOwned = hostHairOwnedPrimitiveKeysLocked()
            for (meshIndex, mesh) in meshes.enumerated() {
                for (primIndex, prim) in mesh.primitives.enumerated() {
                    let key = "\(meshIndex):\(primIndex)"
                    guard (!prim.isHidden || alreadyOwned.contains(key)),
                          let matIdx = prim.materialIndex,
                          let mat = materials[safe: matIdx],
                          matcher(mat.name) else { continue }
                    if !prim.isHidden {
                        prim.isHidden = true
                        changedVisibility = true
                    }
                    hiddenPrims.append((meshIndex, primIndex))
                }
            }
            if !isEmbedded {
                embeddedHairStrandSuppressors.insert(recordKey)
                if syncEmbeddedHairStrandSuppressionLocked() {
                    changedVisibility = true
                }
            }
        }
        var mutedChains: Set<Int> = []
        if options.muteHostHairSpringBones && !hiddenPrims.isEmpty {
            mutedChains = hostHairSpringChainIndicesLocked(materialMatcher: matcher)
        }
        if !hiddenPrims.isEmpty {
            hiddenHostHairRecords[recordKey] = HiddenHostHairRecord(
                hiddenPrimitives: hiddenPrims,
                mutedSpringChainIndices: mutedChains
            )
            if !mutedChains.isEmpty { bumpPhysicsRevisionLocked() }
        }
        bumpTopologyRevisionLocked()
        if changedVisibility { bumpVisibilityRevisionLocked() }
        return handle
    }

    /// Detaches a mounted GPU strand hairstyle and restores any host hair hidden by it.
    @discardableResult
    public func detachHairStrands(_ handle: VRMHairStrandHandle) -> Bool {
        var restoredVisibility = false
        let removed: Bool = withLock {
            let before = hairStrandInstances.count
            hairStrandInstances.removeAll { $0.handle == handle }
            guard hairStrandInstances.count != before else { return false }
            if embeddedHairStrandHandle == handle {
                embeddedHairStrandHandle = nil
            }
            let recordKey = VRMAttachmentHandle(id: handle.id)
            if embeddedHairStrandSuppressors.remove(recordKey) != nil {
                if syncEmbeddedHairStrandSuppressionLocked() {
                    restoredVisibility = true
                }
            }
            if let record = hiddenHostHairRecords.removeValue(forKey: recordKey) {
                if restoreHostHairRecordLocked(record) {
                    restoredVisibility = true
                }
                if !record.mutedSpringChainIndices.isEmpty {
                    bumpPhysicsRevisionLocked()
                }
            }
            if restoredVisibility {
                bumpVisibilityRevisionLocked()
            }
            bumpTopologyRevisionLocked()
            return true
        }
        if restoredVisibility {
            finalizeModelLocalBounds()
        }
        return removed
    }

    /// Updates the live dye/gradient/sheen styling of a mounted GPU strand hairstyle.
    @discardableResult
    public func setHairStrandStyle(_ style: VRMHairStyle, for handle: VRMHairStrandHandle) -> Bool {
        withLock {
            guard let inst = hairStrandInstances.first(where: { $0.handle == handle }) else {
                return false
            }
            inst.style = style
            bumpMaterialRevisionLocked()
            return true
        }
    }

    /// Shows or hides a mounted GPU strand hairstyle without rebuilding GPU buffers.
    @discardableResult
    public func setHairStrandsHidden(_ hidden: Bool, for handle: VRMHairStrandHandle) -> Bool {
        withLock {
            guard let inst = hairStrandInstances.first(where: { $0.handle == handle }) else {
                return false
            }
            if inst.isHidden != hidden {
                inst.isHidden = hidden
                bumpVisibilityRevisionLocked()
            }
            return true
        }
    }
}

// MARK: - Procedural & SpringBone-Extracted Strand Generators

/// Built-in generator producing Ultra-tier ``VRMHairStrandAsset`` guide curves either
/// from parametric cosmetic hairstyles or directly from an existing avatar's SpringBone hair chains.
public enum VRMHairStrandGenerator {
    /// Extracts live-skinned GPU strand guides directly from an avatar's existing hair
    /// SpringBone chains so Ultra strand hair animates with the model's exact hair physics.
    public static func extractFromSpringBones(
        model: VRMModel,
        strandsPerGuide: Int = 20,
        clumpRadiusM: Float = 0.022,
        strandRadiusM: Float = 0.0020,
        style: VRMHairStyle? = nil
    ) -> VRMHairStrandAsset? {
        model.withLock {
            guard let sb = model.springBone, !sb.springs.isEmpty else { return nil }
            let hairIndices = model.hostHairSpringChainIndicesLocked(
                materialMatcher: VRMHairCosmeticOptions.defaultMatchesHostHairMaterial
            )
            let chosenIndices = hairIndices.isEmpty
                ? Array(sb.springs.indices)
                : hairIndices.sorted()

            var jointNodeIndices: [Int] = []
            var nodeToSlot: [Int: UInt32] = [:]
            func slot(for nodeIndex: Int) -> UInt32 {
                if let existing = nodeToSlot[nodeIndex] { return existing }
                let next = UInt32(jointNodeIndices.count)
                jointNodeIndices.append(nodeIndex)
                nodeToSlot[nodeIndex] = next
                return next
            }

            var guides: [VRMHairStrandGuide] = []
            var seedCounter: UInt32 = 101
            for chainIdx in chosenIndices {
                let spring = sb.springs[chainIdx]
                let validNodes = spring.joints.compactMap { model.nodes[safe: $0.node] }
                guard validNodes.count >= 2 else { continue }

                var controlPoints: [VRMHairStrandControlPoint] = []
                controlPoints.reserveCapacity(validNodes.count + 1)

                // Extend a short scalp root stub if the parent node is available.
                if let rootParent = validNodes[0].parent, rootParent.index >= 0 {
                    let parentPos = VRMSkeletonRemapper.bindWorldMatrix(of: rootParent).columns.3
                    let firstPos = VRMSkeletonRemapper.bindWorldMatrix(of: validNodes[0]).columns.3
                    let p0 = SIMD3<Float>(parentPos.x, parentPos.y, parentPos.z)
                    let p1 = SIMD3<Float>(firstPos.x, firstPos.y, firstPos.z)
                    let scalpPos = simd_mix(p0, p1, SIMD3<Float>(repeating: 0.72))
                    let rootSlot = slot(for: rootParent.index)
                    controlPoints.append(VRMHairStrandControlPoint(
                        position: scalpPos,
                        radius: strandRadiusM * 0.9,
                        joints: SIMD4<UInt32>(rootSlot, 0, 0, 0),
                        weights: SIMD4<Float>(1, 0, 0, 0)
                    ))
                }

                for (k, node) in validNodes.enumerated() {
                    let m = VRMSkeletonRemapper.bindWorldMatrix(of: node)
                    let pos = SIMD3<Float>(m.columns.3.x, m.columns.3.y, m.columns.3.z)
                    let s0 = slot(for: node.index)
                    let sPrev = (k > 0) ? slot(for: validNodes[k - 1].index) : s0
                    let weights = (k > 0)
                        ? SIMD4<Float>(0.78, 0.22, 0, 0)
                        : SIMD4<Float>(1, 0, 0, 0)
                    controlPoints.append(VRMHairStrandControlPoint(
                        position: pos,
                        radius: strandRadiusM,
                        joints: SIMD4<UInt32>(s0, sPrev, 0, 0),
                        weights: weights
                    ))
                }

                // Append a soft tip continuation following the final bone segment.
                if controlPoints.count >= 2 {
                    let last = controlPoints[controlPoints.count - 1]
                    let prev = controlPoints[controlPoints.count - 2]
                    let extDir = last.position - prev.position
                    let extLen = simd_length(extDir)
                    if extLen > 1e-4 {
                        controlPoints.append(VRMHairStrandControlPoint(
                            position: last.position + extDir * 0.45,
                            radius: strandRadiusM * 0.65,
                            joints: last.joints,
                            weights: last.weights
                        ))
                    }
                }

                guides.append(VRMHairStrandGuide(
                    controlPoints: controlPoints,
                    strandsInClump: strandsPerGuide,
                    clumpRadiusM: clumpRadiusM,
                    curlAmplitudeM: 0.005,
                    curlFrequency: 1.4,
                    frizzAmplitudeM: 0.0035,
                    colorTint: SIMD3<Float>(1, 1, 1),
                    widthMultiplier: 1.0,
                    seed: seedCounter
                ))
                seedCounter &+= 37
            }

            guard !guides.isEmpty else { return nil }
            let resolvedStyle = style ?? inferDominantHairStyleLocked(model: model)
            return VRMHairStrandAsset(
                name: "ExtractedSpringStrands",
                space: .modelBindSpace,
                guides: guides,
                jointNodeIndices: jointNodeIndices,
                headFit: nil,
                defaultStyle: resolvedStyle
            )
        }
    }

    private static func clampOutsideEllipsoid(
        _ point: SIMD3<Float>,
        center: SIMD3<Float>,
        radii: SIMD3<Float>
    ) -> SIMD3<Float> {
        let d = point - center
        let q = SIMD3<Float>(d.x / radii.x, d.y / radii.y, d.z / radii.z)
        let len = simd_length(q)
        if len < 1.0 && len > 1e-5 {
            let pushed = q / len
            return center + SIMD3<Float>(pushed.x * radii.x, pushed.y * radii.y, pushed.z * radii.z)
        }
        return point
    }

    private static func sculptStylizedHair(
        name: String,
        headRadiusM: Float,
        lengthM: Float,
        strandsPerGuide: Int,
        curlAmplitudeM: Float,
        curlFrequency: Float,
        frizzAmplitudeM: Float,
        clumpScale: Float,
        inwardHemCurve: Float,
        bangCenterDropRatio: Float,
        style: VRMHairStyle
    ) -> VRMHairStrandAsset {
        var guides: [VRMHairStrandGuide] = []
        let R = max(headRadiusM, 0.05)
        let C = SIMD3<Float>(0, R, -R * 0.14)
        // Outer scalp shell slightly larger than the inner SpringBone skull collider so strands
        // glide cleanly over the forehead, temples, and crown apex with zero poke-through.
        let skullRadii = SIMD3<Float>(R * 1.07, R * 1.13, R * 1.08)
        let innerCapRadii = SIMD3<Float>(R * 1.04, R * 1.10, R * 1.05)
        var seed: UInt32 = 1001

        // 1. Inner crown root fill layer (dense scalp coverage from apex across top & upper forehead).
        let capRings: [(elevDeg: Float, count: Int, drop: Float)] = [
            (84, 14, R * 0.85),
            (68, 22, R * 0.92),
        ]
        for ring in capRings {
            let elev = ring.elevDeg * .pi / 180
            for i in 0..<ring.count {
                let az = (Float(i) + 0.5) / Float(ring.count) * (.pi * 2.0)
                let isFront = cos(az) > 0.35
                let dir = SIMD3<Float>(sin(az) * cos(elev), sin(elev), cos(az) * cos(elev))
                let root = C + SIMD3<Float>(dir.x * innerCapRadii.x, dir.y * innerCapRadii.y, dir.z * innerCapRadii.z)
                let outXZ = simd_length(SIMD2<Float>(dir.x, dir.z)) > 1e-4
                    ? simd_normalize(SIMD3<Float>(dir.x, 0, dir.z))
                    : SIMD3<Float>(0, 0, -1)
                let dropLen = isFront ? min(ring.drop, R * 0.92) : min(lengthM * 0.65, R * 1.45)

                var pts: [VRMHairStrandControlPoint] = []
                for s in 0..<6 {
                    let t = Float(s) / 5.0
                    var p = root
                        + outXZ * (R * 0.36 * sin(min(1, t * 1.7) * .pi * 0.5))
                        + SIMD3<Float>(0, R * 0.06 * sin(t * .pi) * (1 - t) - dropLen * pow(t, 1.25), 0)
                    p = clampOutsideEllipsoid(p, center: C, radii: innerCapRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.0019))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: max(12, strandsPerGuide - 6),
                    clumpRadiusM: 0.014 * clumpScale,
                    curlAmplitudeM: curlAmplitudeM * 0.35,
                    curlFrequency: curlFrequency,
                    frizzAmplitudeM: frizzAmplitudeM * 0.35,
                    colorTint: SIMD3<Float>(repeating: 0.82),
                    widthMultiplier: 1.15,
                    seed: seed
                ))
                seed &+= 41
            }
        }

        // 2. Crown part-line & full 360° upper volume draping smoothly over the cranium.
        let partX: Float = R * 0.06
        let partSteps = 14
        for sideSign in [-1.0 as Float, 1.0 as Float] {
            for i in 0..<partSteps {
                let frac = Float(i) / Float(partSteps - 1) // 0 (front crown) .. 1 (rear crown)
                let zPart = simd_mix(R * 0.56, -R * 0.42, frac)
                let xPart = partX + sideSign * R * 0.015
                let yCrown = C.y + skullRadii.y * sqrt(max(0.15, 1.0 - (xPart * xPart) / (skullRadii.x * skullRadii.x) - ((zPart) * (zPart)) / (skullRadii.z * skullRadii.z)))
                let root = SIMD3<Float>(xPart, yCrown, C.z + zPart)

                let drapeDir = simd_normalize(SIMD3<Float>(
                    sideSign * (0.92 - 0.35 * frac),
                    0,
                    simd_mix(0.35, -0.82, frac)
                ))
                let tangentXZ = SIMD3<Float>(-drapeDir.z, 0, drapeDir.x)
                let len = lengthM * (0.94 + 0.10 * sin(Float(i) * 1.7))

                var pts: [VRMHairStrandControlPoint] = []
                let steps = 9
                for s in 0..<steps {
                    let t = Float(s) / Float(steps - 1)
                    // Natural root lift at the part, arch gracefully over temple/parietal, then cascade down.
                    let lift = R * (0.11 - 0.03 * inwardHemCurve) * sin(min(1, t * 2.5) * .pi) * (1 - t)
                    let arch = R * ((1.02 - 0.14 * inwardHemCurve) * sin(min(1, t * 1.95) * .pi * 0.5))
                    let shoulderFlare = (t > 0.48) ? (t - 0.48) * (0.028 - inwardHemCurve * 0.08) : 0
                    let hemTuck = (t > 0.60) ? -inwardHemCurve * pow((t - 0.60) / 0.40, 1.65) * R * 0.36 : 0
                    let wave = sin(t * .pi * 2.4 + Float(i) * 0.65) * (curlAmplitudeM * 1.15) * t
                    var p = root
                        + drapeDir * (arch + shoulderFlare + hemTuck)
                        + tangentXZ * wave
                        + SIMD3<Float>(0, lift - len * pow(t, 1.24), 0)
                    p = clampOutsideEllipsoid(p, center: C, radii: skullRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.00185))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: strandsPerGuide,
                    clumpRadiusM: 0.0135 * clumpScale,
                    curlAmplitudeM: curlAmplitudeM,
                    curlFrequency: curlFrequency,
                    frizzAmplitudeM: frizzAmplitudeM,
                    seed: seed
                ))
                seed &+= 59
            }
        }

        // 3. Layered side & back cascade rings (rich silhouette volume behind ears & neck).
        let backRings: [(elevDeg: Float, count: Int, lenMul: Float, clump: Float, curlMul: Float)] = [
            (62, 26, 1.02, 0.0145, 1.0),
            (38, 28, 0.90, 0.0140, 0.9),
            (16, 22, 0.74, 0.0130, 0.7),
        ]
        for ring in backRings {
            let elev = ring.elevDeg * .pi / 180
            for i in 0..<ring.count {
                // Span from right temple (+52°) around back (180°) to left temple (308°).
                let frac = Float(i) / Float(max(1, ring.count - 1))
                let az = (52.0 + frac * 256.0) * .pi / 180.0
                let dir = SIMD3<Float>(sin(az) * cos(elev), sin(elev), cos(az) * cos(elev))
                let root = C + SIMD3<Float>(dir.x * skullRadii.x, dir.y * skullRadii.y, dir.z * skullRadii.z)
                let outXZ = simd_normalize(SIMD3<Float>(dir.x, 0, dir.z))
                let tangentXZ = SIMD3<Float>(-outXZ.z, 0, outXZ.x)
                let len = lengthM * ring.lenMul * (0.93 + 0.14 * sin(Float(i) * 2.1))

                var pts: [VRMHairStrandControlPoint] = []
                let steps = 8
                for s in 0..<steps {
                    let t = Float(s) / Float(steps - 1)
                    let arch = R * ((0.24 - 0.09 * inwardHemCurve) * sin(min(1, t * 2.0) * .pi * 0.5))
                    let flare = (t > 0.52) ? (t - 0.52) * (0.030 - inwardHemCurve * 0.07) : 0
                    let hemTuck = (t > 0.60) ? -inwardHemCurve * pow((t - 0.60) / 0.40, 1.65) * R * 0.34 : 0
                    let wave = sin(t * .pi * 2.2 + Float(i) * 0.75) * (curlAmplitudeM * 1.1) * t
                    var p = root
                        + outXZ * (arch + flare + hemTuck)
                        + tangentXZ * wave
                        + SIMD3<Float>(0, R * 0.05 * sin(t * .pi) * (1 - t) - len * pow(t, 1.18), 0)
                    p = clampOutsideEllipsoid(p, center: C, radii: skullRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.00185))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: strandsPerGuide,
                    clumpRadiusM: ring.clump * clumpScale,
                    curlAmplitudeM: curlAmplitudeM * ring.curlMul,
                    curlFrequency: curlFrequency,
                    frizzAmplitudeM: frizzAmplitudeM,
                    seed: seed
                ))
                seed &+= 53
            }
        }

        // 4a. Feathered, organic crown-originated forehead bangs (grouped into lush tapered salon locks).
        let bangSpecs: [(u: Float, dropAdd: Float, clump: Float, strands: Int, sweep: Float)] = [
            (-0.96, 0.24, 0.0115, 22, -0.04),
            (-0.78, 0.16, 0.0120, 22, -0.03),
            (-0.56, 0.11, 0.0130, 24, -0.02),
            (-0.34, 0.04, 0.0135, 24, -0.01),
            (-0.14, 0.09, 0.0130, 24,  0.00),
            ( 0.06, 0.02, 0.0135, 24,  0.01),
            ( 0.26, 0.10, 0.0130, 24,  0.02),
            ( 0.48, 0.06, 0.0125, 22,  0.03),
            ( 0.70, 0.15, 0.0120, 22,  0.03),
            ( 0.92, 0.23, 0.0115, 22,  0.04),
        ]
        for (i, spec) in bangSpecs.enumerated() {
            let u = spec.u
            let absU = abs(u)
            let rootX = u * R * 0.34
            let rootZ = C.z + R * (0.26 - 0.08 * absU)
            let rootY = C.y + skullRadii.y * sqrt(max(0.20, 1.0 - (rootX * rootX) / (skullRadii.x * skullRadii.x) - ((rootZ - C.z) * (rootZ - C.z)) / (skullRadii.z * skullRadii.z)))
            let root = SIMD3<Float>(rootX, rootY, rootZ)

            let targetTipY = C.y - R * (bangCenterDropRatio + spec.dropAdd)
            let targetTipX = u * R * 0.72 + spec.sweep * R
            let targetTipZ = C.z + R * (1.13 - 0.16 * absU * absU)
            let totalDrop = max(root.y - targetTipY, R * 0.78)

            var pts: [VRMHairStrandControlPoint] = []
            let steps = 8
            for s in 0..<steps {
                let t = Float(s) / Float(steps - 1)
                let archT = sin(min(1, t * 1.38) * .pi * 0.5)
                let x = simd_mix(root.x, targetTipX, pow(t, 0.85))
                let z = simd_mix(root.z, targetTipZ, archT) + R * 0.055 * sin(t * .pi) - R * 0.06 * pow(t, 2.3)
                let y = root.y + R * 0.045 * sin(min(1, t * 2.2) * .pi) * (1 - t) - totalDrop * pow(t, 1.40)
                let p = clampOutsideEllipsoid(SIMD3<Float>(x, y, z), center: C, radii: skullRadii)
                pts.append(VRMHairStrandControlPoint(position: p, radius: 0.00165))
            }
            guides.append(VRMHairStrandGuide(
                controlPoints: pts,
                strandsInClump: min(30, max(16, spec.strands)),
                clumpRadiusM: spec.clump * clumpScale,
                curlAmplitudeM: curlAmplitudeM * 0.12,
                curlFrequency: 1.0,
                frizzAmplitudeM: frizzAmplitudeM * 0.25,
                seed: seed &+ UInt32(i * 19)
            ))
            seed &+= 67
        }

        // 4b. Graceful cheek- and jaw-framing temple side locks (strictly outside the eyes).
        let sideLocksPerSide = 5
        for sideSign in [-1.0 as Float, 1.0 as Float] {
            for j in 0..<sideLocksPerSide {
                let frac = Float(j) / Float(sideLocksPerSide - 1) // 0 (front temple) .. 1 (behind cheekbone)
                let rootX = sideSign * R * simd_mix(0.32, 0.54, frac)
                let rootZ = C.z + R * simd_mix(0.26, -0.02, frac)
                let rootY = C.y + skullRadii.y * sqrt(max(0.18, 1.0 - (rootX * rootX) / (skullRadii.x * skullRadii.x) - ((rootZ - C.z) * (rootZ - C.z)) / (skullRadii.z * skullRadii.z)))
                let root = SIMD3<Float>(rootX, rootY, rootZ)

                let dropLen = R * simd_mix(1.72, min(2.35, lengthM / R * 0.88), frac)
                let outerX = sideSign * R * simd_mix(0.96, 1.14, frac)
                let jawTipX = sideSign * R * simd_mix(0.76, 0.94, frac)
                let cheekZ = C.z + R * simd_mix(0.74, 0.32, frac)

                var pts: [VRMHairStrandControlPoint] = []
                let steps = 8
                for s in 0..<steps {
                    let t = Float(s) / Float(steps - 1)
                    let arch = sin(min(1, t * 1.75) * .pi * 0.5)
                    let jawTuck = pow(max(0, t - 0.52) / 0.48, 1.6)
                    let x = simd_mix(simd_mix(root.x, outerX, arch), jawTipX, jawTuck)
                    let z = simd_mix(root.z, cheekZ, arch) - R * 0.08 * jawTuck
                    let y = root.y + R * 0.06 * sin(min(1, t * 2.2) * .pi) * (1 - t) - dropLen * pow(t, 1.28)
                    let p = clampOutsideEllipsoid(SIMD3<Float>(x, y, z), center: C, radii: skullRadii)
                    pts.append(VRMHairStrandControlPoint(position: p, radius: 0.0016))
                }
                guides.append(VRMHairStrandGuide(
                    controlPoints: pts,
                    strandsInClump: max(16, strandsPerGuide - 4),
                    clumpRadiusM: 0.011 * clumpScale,
                    curlAmplitudeM: curlAmplitudeM * 0.42,
                    curlFrequency: curlFrequency * 0.85,
                    frizzAmplitudeM: frizzAmplitudeM * 0.40,
                    seed: seed
                ))
                seed &+= 73
            }
        }

        return VRMHairStrandAsset(
            name: name,
            space: .headLocal,
            guides: guides,
            headFit: VRMHairFitMetadata(headRadiusM: R, headCenterOffset: C),
            defaultStyle: style
        )
    }

    /// Generates a lush layered shoulder-length wavy cosmetic strand hairstyle in head-local space.
    public static func layeredWaves(
        headRadiusM: Float = 0.10,
        lengthM: Float = 0.34,
        strandsPerGuide: Int = 28,
        style: VRMHairStyle = .ombre(
            root: SIMD3<Float>(0.012, 0.006, 0.003),
            mid: SIMD3<Float>(0.044, 0.019, 0.009),
            tip: SIMD3<Float>(0.092, 0.044, 0.018)
        )
    ) -> VRMHairStrandAsset {
        sculptStylizedHair(
            name: "LayeredWavesStrands",
            headRadiusM: headRadiusM,
            lengthM: lengthM,
            strandsPerGuide: strandsPerGuide,
            curlAmplitudeM: 0.0062,
            curlFrequency: 1.5,
            frizzAmplitudeM: 0.0012,
            clumpScale: 1.0,
            inwardHemCurve: 0.0,
            bangCenterDropRatio: 0.28,
            style: style
        )
    }

    /// Generates a sleek chin-length bob cosmetic strand hairstyle in head-local space.
    public static func sleekBob(
        headRadiusM: Float = 0.10,
        strandsPerGuide: Int = 26,
        style: VRMHairStyle = .ombre(
            root: SIMD3<Float>(0.005, 0.007, 0.014),
            mid: SIMD3<Float>(0.013, 0.020, 0.044),
            tip: SIMD3<Float>(0.026, 0.036, 0.078),
            highlightTint: SIMD3<Float>(0.88, 0.93, 1.0)
        )
    ) -> VRMHairStrandAsset {
        sculptStylizedHair(
            name: "SleekBobStrands",
            headRadiusM: headRadiusM,
            lengthM: 0.21,
            strandsPerGuide: strandsPerGuide,
            curlAmplitudeM: 0.0015,
            curlFrequency: 0.8,
            frizzAmplitudeM: 0.0005,
            clumpScale: 0.84,
            inwardHemCurve: 1.0,
            bangCenterDropRatio: 0.26,
            style: style
        )
    }

    private static func inferDominantHairStyleLocked(model: VRMModel) -> VRMHairStyle {
        for mat in model.materials where VRMHairCosmeticOptions.defaultMatchesHostHairMaterial(mat.name) {
            let base = SIMD3<Float>(mat.baseColorFactor.x, mat.baseColorFactor.y, mat.baseColorFactor.z)
            let root = base * 0.52
            let tip = simd_clamp(base * 1.25, .zero, SIMD3<Float>(repeating: 1))
            return VRMHairStyle.ombre(root: root, mid: base, tip: tip)
        }
        return VRMHairStyle.ombre(
            root: SIMD3<Float>(0.015, 0.007, 0.004),
            mid: SIMD3<Float>(0.052, 0.022, 0.010),
            tip: SIMD3<Float>(0.118, 0.058, 0.024)
        )
    }
}
