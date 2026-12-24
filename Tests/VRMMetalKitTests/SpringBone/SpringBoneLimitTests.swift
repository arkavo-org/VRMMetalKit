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

import Metal
import XCTest
import simd
@testable import VRMMetalKit

/// `VRMC_springBone_limit` 1.0 and VRMAuthorKit's `extras.springTravelLimits`.
final class SpringBoneLimitTests: XCTestCase {
    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!

    override func setUpWithError() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        self.device = device
        commandQueue = queue
    }

    // MARK: - Parsing

    private func parse(joints: String, extras: String = "{}") throws -> VRMExtensionParser.CosmeticExtensionData {
        let json = """
        {"asset":{"version":"2.0"},"extras":\(extras),"extensions":{"VRMC_springBone":{"specVersion":"1.0",
        "springs":[{"name":"Skirt","joints":[\(joints)]}]}}}
        """
        let document = try JSONDecoder().decode(GLTFDocument.self, from: Data(json.utf8))
        return try VRMExtensionParser().parseCosmeticExtensions(document: document)
    }

    private func joint(_ node: Int, limit: String? = nil, degrees: Float? = nil, version: String = "1.0") -> String {
        var extensions: [String] = []
        if let limit {
            extensions.append(#""VRMC_springBone_limit":{"specVersion":"\#(version)","limit":\#(limit)}"#)
        }
        if let degrees {
            extensions.append(#""VRMC_springBone_extended_collider":{"specVersion":"1.0","angleLimit":\#(degrees)}"#)
        }
        return #"{"node":\#(node),"extensions":{\#(extensions.joined(separator: ","))}}"#
    }

    private func parsedJoints(_ joints: String...) throws -> [VRMSpringJoint] {
        try XCTUnwrap(parse(joints: joints.joined(separator: ",")).springBone?.springs.first).joints
    }

    func testStandardConeIsRadiansAndLegacyLimitIsDegrees() throws {
        let joints = try parsedJoints(joint(0, limit: #"{"cone":{"angle":0.5}}"#), joint(1, degrees: 30), joint(2))
        XCTAssertEqual(joints[0].limit, .cone(angle: 0.5))
        XCTAssertEqual(joints[0].angleLimit, 0)
        XCTAssertNil(joints[1].limit)
        XCTAssertEqual(joints[1].angleLimit, .pi / 6, accuracy: 1e-6)
    }

    func testStandardLimitWinsOverLegacyField() throws {
        let joints = try parsedJoints(joint(0, limit: #"{"cone":{"angle":0.5}}"#, degrees: 10), joint(1))
        XCTAssertEqual(joints[0].limit, .cone(angle: 0.5))
        XCTAssertEqual(joints[0].angleLimit, .pi / 18, accuracy: 1e-6, "The older value is kept but not applied")
        let offset: SIMD3<Float> = [0, 0.1, 0]
        var head = joints[0]
        let bone = try directionAfterPush([1, 0, 0], offset: offset, joint: head)
        XCTAssertEqual(acos(bone.y), 0.5, accuracy: 1e-3)
        head.limit = nil
        let legacy = try directionAfterPush([1, 0, 0], offset: offset, joint: head)
        XCTAssertEqual(acos(legacy.y), .pi / 18, accuracy: 1e-3)
    }

    func testLimitOnLastJointIsIgnored() throws {
        let joints = try parsedJoints(joint(0), joint(1, limit: #"{"cone":{"angle":0.5}}"#))
        XCTAssertNil(joints[1].limit)
    }

    func testLastJointHasNoLimitAfterDuplicatesAreRemoved() throws {
        let limit = #"{"cone":{"angle":0.5}}"#
        let joints = try parsedJoints(joint(0, limit: limit), joint(1, limit: limit), joint(0))
        XCTAssertEqual(joints.map(\.node), [0, 1])
        XCTAssertNotNil(joints[0].limit)
        XCTAssertNil(joints[1].limit)
    }

    func testBooleanAngleIsReportedInsteadOfLockingTheJoint() throws {
        let result = try parse(joints: [joint(0, limit: #"{"cone":{"angle":false}}"#), joint(1)].joined(separator: ","))
        XCTAssertNil(try XCTUnwrap(result.springBone?.springs.first?.joints.first).limit)
        XCTAssertEqual(result.loadDiagnostics.map(\.extensionName), ["VRMC_springBone_limit"])
    }

    func testZeroAngleIsALimit() throws {
        let joints = try parsedJoints(joint(0, limit: #"{"cone":{"angle":0}}"#), joint(1))
        XCTAssertEqual(joints[0].limit, .cone(angle: 0))
    }

    func testHingeSphericalAndRotation() throws {
        let joints = try parsedJoints(
            joint(0, limit: #"{"hinge":{"angle":1,"rotation":[0,1,0,0]}}"#),
            joint(1, limit: #"{"spherical":{"pitch":0.25,"yaw":0.75,"rotation":[0.6,0,0,0.8]}}"#),
            joint(2))
        XCTAssertEqual(joints[0].limit, .hinge(angle: 1, rotation: simd_quatf(ix: 0, iy: 1, iz: 0, r: 0)))
        guard case .spherical(let pitch, let yaw, let rotation) = joints[1].limit else { return XCTFail("Expected spherical") }
        XCTAssertEqual([pitch, yaw], [0.25, 0.75])
        XCTAssertEqual(simd_distance(rotation.vector, [0.6, 0, 0, 0.8]), 0, accuracy: 1e-6)
    }

    func testMalformedLimitIsReportedAndFallsBackToLegacyField() throws {
        let malformed = [
            #"{}"#,
            #"{"cone":{"angle":1},"hinge":{"angle":1}}"#,
            #"{"cone":{}}"#,
            #"{"cone":{"angle":-1}}"#,
            #"{"spherical":{"pitch":1}}"#,
            #"{"cone":{"angle":1,"rotation":[0,0,0,0]}}"#,
            #"{"cone":{"angle":1,"rotation":[0,0,1]}}"#,
            #"{"cone":{"angle":1,"rotation":[0,0,0,2]}}"#,
            #"{"cone":{"angle":1,"rotation":[0,0,"x",0,1]}}"#,
        ]
        for limit in malformed {
            let result = try parse(joints: [joint(0, limit: limit, degrees: 30), joint(1)].joined(separator: ","))
            let first = try XCTUnwrap(result.springBone?.springs.first?.joints.first)
            XCTAssertNil(first.limit, limit)
            XCTAssertEqual(first.angleLimit, .pi / 6, accuracy: 1e-6, limit)
            XCTAssertEqual(result.loadDiagnostics.map(\.extensionName), ["VRMC_springBone_limit"], limit)
            XCTAssertTrue(result.loadDiagnostics[0].message.contains("springs[0].joints[0]"), limit)
        }
    }

    func testUnknownVersionIsReadAndReported() throws {
        let result = try parse(
            joints: [joint(0, limit: #"{"cone":{"angle":1}}"#, version: "1.1"), joint(1)].joined(separator: ","))
        XCTAssertEqual(result.springBone?.springs.first?.joints.first?.limit, .cone(angle: 1))
        XCTAssertEqual(result.loadDiagnostics.count, 1)
    }

    func testMissingDragForceUsesSpecDefault() throws {
        XCTAssertEqual(try parsedJoints(joint(0), joint(1))[0].dragForce, 0.5)
    }

    func testTravelLimitNeedsMatchingNameRootAndTip() throws {
        func entry(root: Int, tip: Int, travel: String = "0.05") -> String {
            #"{"id":"x","root":\#(root),"tip":\#(tip),"lengthM":0.3,"travelLimitM":\#(travel),"angleLimitRad":0.16}"#
        }
        func load(_ name: String, _ entry: String, schema: String = "1.0") throws -> (VRMSpringTipTravelLimit?, Int) {
            let result = try parse(
                joints: [joint(4), joint(5), joint(6)].joined(separator: ","),
                extras: #"{"springTravelLimits":{"schemaVersion":"\#(schema)","chains":{"\#(name)":\#(entry)}}}"#)
            return (result.springBone?.springs.first?.tipTravelLimit, result.loadDiagnostics.count)
        }
        let matched = try load("Skirt", entry(root: 4, tip: 6))
        XCTAssertEqual(matched.0, VRMSpringTipTravelLimit(maxDisplacementMeters: 0.05, chainLengthMeters: 0.3))
        XCTAssertEqual(matched.1, 0)

        let unlimited = try load("Skirt", entry(root: 4, tip: 6, travel: "0"))
        XCTAssertNil(unlimited.0)
        XCTAssertEqual(unlimited.1, 0)

        for rejected in [
            try load("Other", entry(root: 4, tip: 6)),
            try load("Skirt", entry(root: 3, tip: 6)),
            try load("Skirt", entry(root: 4, tip: 5)),
            try load("Skirt", entry(root: 4, tip: 6, travel: "-1")),
            try load("Skirt", entry(root: 4, tip: 6), schema: "2.0"),
        ] {
            XCTAssertNil(rejected.0)
            XCTAssertEqual(rejected.1, 1)
        }
    }

    // MARK: - Joint limits on the GPU

    /// The specification's reference implementation, in the limit's local space.
    private func specLimit(_ limit: VRMSpringBoneLimit, _ dir: SIMD3<Double>) -> SIMD3<Double> {
        var d = dir
        switch limit {
        case .cone(let angle, _):
            let c = cos(min(Double(angle), .pi))
            guard d.y < c else { return d }
            let across = 1 - d.y * d.y
            let s = sqrt(1 - c * c)
            return across < 1e-9 ? [0, c, s] : [d.x * s / sqrt(across), c, d.z * s / sqrt(across)]
        case .hinge(let angle, _):
            let inPlane = d.y * d.y + d.z * d.z
            guard inPlane > 1e-9 else { return [0, 1, 0] }
            d = SIMD3(0, d.y, d.z) / sqrt(inPlane)
            let c = cos(min(Double(angle), .pi))
            return d.y < c ? [0, c, sqrt(1 - c * c) * (d.z < 0 ? -1 : 1)] : d
        case .spherical(let pitchLimit, let yawLimit, _):
            let p = min(Double(pitchLimit), .pi), w = min(Double(yawLimit), .pi / 2)
            var pitch = atan2(d.z, d.y)
            if d.y < -1 + 1e-9 { pitch = .pi } else if abs(d.x) > 1 - 1e-9 { pitch = 0 }
            pitch = min(max(pitch, -p), p)
            let yaw = min(max(asin(min(max(d.x, -1), 1)), -w), w)
            return [sin(yaw), cos(yaw) * cos(pitch), cos(yaw) * sin(pitch)]
        }
    }

    private func rotation(of limit: VRMSpringBoneLimit) -> simd_quatf {
        switch limit {
        case .cone(_, let r), .hinge(_, let r), .spherical(_, _, let r): return r
        }
    }

    /// World direction of the bone after one raw-delta tick that throws it toward `push`.
    private func directionAfterPush(
        _ push: SIMD3<Float>, offset: SIMD3<Float>, initialRotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        scale: SIMD3<Float> = .one, limit: VRMSpringBoneLimit? = nil, joint: VRMSpringJoint? = nil,
        appLimit: VRMSpringBoneChainTravelLimit? = nil, travelLimit: VRMSpringTipTravelLimit? = nil
    ) throws -> SIMD3<Float> {
        let model = try SpringBoneTestFixtures.makeChainModel(
            device: device, names: ["head", "tail"], translations: [[0, 1, 0], offset])
        model.nodes[0].initialRotation = initialRotation
        model.nodes[0].rotation = initialRotation
        model.nodes[0].scale = scale
        model.nodes[0].initialScale = scale
        model.nodes[0].updateLocalMatrix()
        model.nodes[0].updateWorldTransform()
        var head = joint ?? VRMSpringJoint(node: 0)
        head.stiffness = 0
        head.gravityPower = 1e5
        head.gravityDir = push
        if let limit { head.limit = limit }
        var spring = VRMSpring(name: "Limited")
        spring.joints = [head, VRMSpringJoint(node: 1)]
        spring.tipTravelLimit = travelLimit
        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        model.springBone = springBone
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        let system = try SpringBoneComputeSystem(device: device)
        system.integrationMode = .vrm1Reference
        if let appLimit { system.setChainTravelLimits([0: appLimit]) }
        try system.populateSpringBoneData(model: model)
        try SpringBoneTestFixtures.runFrame(system: system, model: model, commandQueue: commandQueue)
        let bone = SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: 1)
            - SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: 0)
        XCTAssertEqual(simd_length(bone), simd_length(offset * scale), accuracy: 1e-5)
        return simd_normalize(bone)
    }

    func testLimitsMatchSpecificationReference() throws {
        let tilt = simd_quatf(angle: 0.7, axis: simd_normalize([1, 2, 3]))
        let limits: [VRMSpringBoneLimit] = [
            .cone(angle: 0), .cone(angle: 0.4), .cone(angle: 2.5, rotation: tilt), .cone(angle: 9),
            .hinge(angle: 0), .hinge(angle: 0.6), .hinge(angle: 9, rotation: tilt),
            .spherical(pitch: 0, yaw: 0), .spherical(pitch: 0.3, yaw: 0.9),
            .spherical(pitch: 2.8, yaw: 0.2, rotation: tilt), .spherical(pitch: 9, yaw: 9),
        ]
        let offsets: [SIMD3<Float>] = [[0, 0.1, 0], [0, -0.1, 0], [0.06, -0.08, 0], [0.02, 0.05, -0.09]]
        let pushes: [SIMD3<Float>] = [[1, 0.2, 0.1], [-0.3, -1, 0.4], [0.2, 0.5, -1], [-1, 0.6, 0.7]]
        let initial = simd_quatf(angle: 0.5, axis: simd_normalize([-1, 0.5, 2]))
        for offset in offsets {
            let axis = simd_normalize(offset)
            let align = axis.y < -0.999_999
                ? simd_quatf(ix: 1, iy: 0, iz: 0, r: 0) : simd_quatf(from: [0, 1, 0], to: axis)
            for push in pushes {
                let push = simd_normalize(push)
                let free = try directionAfterPush(push, offset: offset, initialRotation: initial, limit: nil)
                for limit in limits {
                    let toWorld = initial * align * rotation(of: limit)
                    let expected = toWorld.act(SIMD3<Float>(specLimit(limit, SIMD3<Double>(toWorld.inverse.act(free)))))
                    let actual = try directionAfterPush(push, offset: offset, initialRotation: initial, limit: limit)
                    XCTAssertLessThan(simd_distance(actual, expected), 2e-3, "\(limit) offset=\(offset) push=\(push)")
                }
            }
        }
    }

    func testSingularDirectionsMatchSpecification() throws {
        let cases: [(VRMSpringBoneLimit, SIMD3<Float>, SIMD3<Float>)] = [
            (.cone(angle: 0.5), [0, -1, 0], [0, cos(0.5), sin(0.5)]),
            (.hinge(angle: 0.5), [1, 0, 0], [0, 1, 0]),
            (.hinge(angle: 0.5), [0, -1, 0], [0, cos(0.5), sin(0.5)]),
            (.spherical(pitch: 0.5, yaw: 0.3), [-1, 0, 0], [-sin(0.3), cos(0.3), 0]),
            (.spherical(pitch: 0.5, yaw: 0.3), [0, -1, 0], [0, cos(0.5), sin(0.5)]),
        ]
        for (limit, push, expected) in cases {
            // Cancel the starting offset so that the thrown direction is exactly along the axis.
            let offset: SIMD3<Float> = [0, 0.1, 0]
            let aimed = simd_normalize(push * (1e5 / 60) - offset)
            let actual = try directionAfterPush(aimed, offset: offset, limit: limit)
            XCTAssertLessThan(simd_distance(actual, expected), 2e-3, "\(limit) push=\(push)")
        }
    }

    func testHingeKeepsTheSideOfASmallNegativeDirection() throws {
        // Straight down except for a hair toward -Z, well above float rounding.
        let actual = try directionAfterPush([0, -1, -5e-5], offset: [0, 0.1, 0], limit: .hinge(angle: 0.5))
        XCTAssertLessThan(simd_distance(actual, [0, cos(0.5), -sin(0.5)]), 2e-3)
    }

    func testZeroAngleLeavesNoSmallSwing() throws {
        for limit in [VRMSpringBoneLimit.cone(angle: 0), .hinge(angle: 0), .spherical(pitch: 0, yaw: 0)] {
            // Small enough that the cosine rounds to one.
            for push: SIMD3<Float> in [[1.5e-4, 1, 0], [0, 1, 1.5e-4]] {
                let actual = try directionAfterPush(push, offset: [0, 0.1, 0], limit: limit)
                XCTAssertLessThan(simd_length(SIMD2(actual.x, actual.z)), 2e-6, "\(limit) push=\(push)")
            }
        }
    }

    func testUnevenScaleDoesNotBendTheLimit() throws {
        let tilt = simd_quatf(angle: .pi / 4, axis: [0, 0, 1])
        let actual = try directionAfterPush(
            [1, 0, 0], offset: [0, 0.1, 0], scale: [2, 1, 1], limit: .cone(angle: 0, rotation: tilt))
        XCTAssertLessThan(simd_distance(actual, tilt.act([0, 1, 0])), 1e-3)
    }

    func testCombinedLimitsAgreeWhenADirectionFitsBoth() throws {
        let tilt = simd_quatf(angle: 0.4, axis: [0, 0, 1])
        let pushes: [SIMD3<Float>] = [[0, 0, 1], [1, 0.1, 0.4], [-1, -0.5, 0.2], [0.3, -1, -0.6], [0.7, 0.2, -1]]
        let limits: [VRMSpringBoneLimit] = [
            .hinge(angle: .pi, rotation: tilt), .cone(angle: 0.3, rotation: tilt),
            .spherical(pitch: 1, yaw: 0.1, rotation: tilt),
        ]
        for limit in limits {
            for push in pushes {
                let push = simd_normalize(push)
                let actual = try directionAfterPush(
                    push, offset: [0, 0.1, 0], limit: limit, appLimit: .angle(radians: 0.6))
                XCTAssertLessThanOrEqual(acos(min(actual.y, 1)), 0.6 + 2e-3, "\(limit) push=\(push)")
                let local = SIMD3<Double>(tilt.inverse.act(actual))
                XCTAssertLessThan(simd_distance(specLimit(limit, local), local), 2e-3, "\(limit) push=\(push)")
            }
        }
    }

    func testPlaneContactIsLimitedBeforeTheNextCollider() throws {
        // The plane wants the bone out of the hinge's plane, next to a sphere the hinge never reaches.
        var head = VRMSpringJoint(node: 0)
        head.limit = .hinge(angle: .pi)
        let (model, system) = try SpringBoneTestFixtures.makePopulatedSystem(
            device: device, joints: [head, VRMSpringJoint(node: 1)], boneOffset: [0, 0.1, 0],
            colliders: [VRMCollider(node: 0, shape: .plane(offset: [0.05, 0, 0], normal: [1, 0, 0]))],
            colliderGroups: [0], mode: .vrm1Reference)
        system.collisionPolicy = .enhanced
        system.setExternalColliders(ForeignColliderSnapshot(
            spheres: [SphereCollider(center: [0.05, 1.0866, 0.01], radius: 0.02)], capsules: []))
        try SpringBoneTestFixtures.runFrame(system: system, model: model, commandQueue: commandQueue)
        let tail = SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: 1)
        XCTAssertLessThan(simd_distance(tail, [0, 1.1, 0]), 1e-4)
    }

    func testBarelyOverlappingLimitsAgree() throws {
        let toLimit = simd_quatf(angle: 2.2, axis: [0, 0, 1])
        let push = toLimit.act(simd_normalize([-1, 0.2, 0.1]))
        let limit = VRMSpringBoneLimit.cone(angle: 1.1, rotation: toLimit)
        let actual = try directionAfterPush(push, offset: [0, 0.1, 0], limit: limit, appLimit: .angle(radians: 1.2))
        XCTAssertLessThanOrEqual(acos(actual.y), 1.2 + 2e-3)
        XCTAssertLessThanOrEqual(acos(simd_dot(actual, toLimit.act([0, 1, 0]))), 1.1 + 2e-3)

        // From here the hinge alone settles on the side the other limit rules out.
        let across = simd_quatf(angle: 1.3, axis: [1, 0, 0]) * simd_quatf(angle: 0.2, axis: [0, 0, 1])
        let hinge = VRMSpringBoneLimit.hinge(angle: 1, rotation: across)
        let settled = try directionAfterPush([0, -0.3, -1], offset: [0, 0.1, 0], limit: hinge, appLimit: .angle(radians: 0.5))
        let local = SIMD3<Double>(across.inverse.act(settled))
        XCTAssertLessThan(simd_distance(specLimit(hinge, local), local), 2e-3)
    }

    func testHingeAndTravelLimitBothHoldWhenTheFirstTryBouncesBetweenThem() throws {
        let tilt = simd_quatf(angle: 2.8, axis: [1, 0, 0])
        let hinge = VRMSpringBoneLimit.hinge(angle: 2.4, rotation: tilt)
        let offset: SIMD3<Float> = [0, 0.1, 0]
        // Chord of a 0.5 rad swing on a 0.1 m bone.
        let travel = VRMSpringTipTravelLimit(maxDisplacementMeters: 0.2 * sin(0.25), chainLengthMeters: 0.1)
        let results = [
            "app": try directionAfterPush([0, 0.8, -0.6], offset: offset, limit: hinge, appLimit: .angle(radians: 0.5)),
            "file": try directionAfterPush([0, 0.8, -0.6], offset: offset, limit: hinge, travelLimit: travel),
        ]
        for (source, actual) in results {
            XCTAssertLessThanOrEqual(acos(min(actual.y, 1)), 0.5 + 2e-3, "\(source) \(actual)")
            let local = SIMD3<Double>(tilt.inverse.act(actual))
            XCTAssertLessThan(simd_distance(specLimit(hinge, local), local), 2e-3, "\(source) \(actual)")
        }
    }

    func testRotatedHingePointingBackwardsPicksPositiveZ() throws {
        for step in 0..<24 {
            let tilt = simd_quatf(angle: Float(step) * 0.26 + 0.1, axis: simd_normalize([1, Float(step % 5) - 2, 0.7]))
            let hinge = VRMSpringBoneLimit.hinge(angle: 0.5, rotation: tilt)
            let offset: SIMD3<Float> = [0, 0.1, 0]
            let aimed = simd_normalize(tilt.act([0, -1, 0]) * (1e5 / 60) - offset)
            let actual = try directionAfterPush(aimed, offset: offset, limit: hinge)
            XCTAssertLessThan(simd_distance(actual, tilt.act([0, cos(0.5), sin(0.5)])), 2e-3, "step \(step)")
        }
    }

    func testVerySmallAngleLimitStillSwings() throws {
        var legacy = VRMSpringJoint(node: 0)
        legacy.angleLimit = 2e-4
        let results = [
            "app": try directionAfterPush([1, 0, 0], offset: [0, 0.1, 0], appLimit: .angle(radians: 2e-4)),
            "legacy": try directionAfterPush([1, 0, 0], offset: [0, 0.1, 0], joint: legacy),
        ]
        for (source, actual) in results {
            XCTAssertEqual(simd_length(SIMD2(actual.x, actual.z)), 2e-4, accuracy: 5e-6, source)
        }
    }

    func testFloorContactActsOnALimitedBone() throws {
        // The plane pushes the bone out of the hinge's plane and below the floor.
        // Once the hinge has pulled it back, it clears the floor.
        var head = VRMSpringJoint(node: 0)
        head.limit = .hinge(angle: .pi)
        let (model, system) = try SpringBoneTestFixtures.makePopulatedSystem(
            device: device, joints: [head, VRMSpringJoint(node: 1)], boneOffset: [0, 0.08, 0.06],
            colliders: [VRMCollider(node: 0, shape: .plane(offset: [0.05, 0, 0], normal: [1, 0, 0]))],
            colliderGroups: [0], mode: .vrm1Reference)
        system.collisionPolicy = .enhanced
        system.setExternalColliders(ForeignColliderSnapshot(
            spheres: [SphereCollider(center: [9, 9, 9], radius: 0.01)], capsules: []))
        model.setFloorPlane(at: 1.075)
        try SpringBoneTestFixtures.runFrame(system: system, model: model, commandQueue: commandQueue)
        let tail = SpringBoneTestFixtures.readBonePosition(model: model, boneIndex: 1)
        XCTAssertLessThan(simd_distance(tail, [0, 1.08, 0.06]), 1e-4, "\(tail)")
    }

    // MARK: - Chain travel on the GPU

    private struct Swing {
        var peakTravel: Float = 0
        var finalTravel: Float = 0
        var worstLengthError: Float = 0
    }

    private let restLinks: [SIMD3<Float>] = [[0, -0.08, 0.01], [0, -0.09, 0.02], [0.01, -0.07, 0.02], [0, -0.06, 0.03]]

    private func makeCurvedChain(cap: Float?, scale: Float = 1, collider: Bool = false) throws -> VRMModel {
        let names = ["anchor"] + (0...restLinks.count).map { "link\($0)" }
        let model = try SpringBoneTestFixtures.makeChainModel(
            device: device, names: names, translations: [[0, 1, 0], .zero] + restLinks)
        model.nodes[0].scale = SIMD3(repeating: scale)
        model.nodes[0].updateLocalMatrix()
        model.nodes[0].updateWorldTransform()
        var spring = VRMSpring(name: "Skirt")
        spring.joints = (1..<names.count).map {
            var joint = VRMSpringJoint(node: $0)
            joint.stiffness = 0.2
            joint.dragForce = 0.1
            joint.gravityPower = 1.5
            joint.gravityDir = simd_normalize([1, 0.3, 0.4])
            joint.hitRadius = 0.01
            return joint
        }
        var springBone = VRMSpringBone()
        if let cap {
            spring.tipTravelLimit = VRMSpringTipTravelLimit(
                maxDisplacementMeters: cap, chainLengthMeters: restLinks.reduce(0) { $0 + simd_length($1) })
        }
        if collider {
            springBone.colliders = [VRMCollider(node: 0, shape: .sphere(offset: [-0.05, -0.15, 0.03], radius: 0.08))]
            springBone.colliderGroups = [VRMColliderGroup(colliders: [0])]
            spring.colliderGroups = [0]
        }
        springBone.springs = [spring]
        model.springBone = springBone
        try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        return model
    }

    private func makeRenderer(_ mode: VRMSpringBoneIntegrationMode = .vrm1Fixed60) -> VRMRenderer {
        var config = RendererConfig(synchronousSpringBone: true)
        config.enableContactShadows = false
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = true
        renderer.springBoneIntegrationMode = mode
        return renderer
    }

    private func swing(_ renderer: VRMRenderer, _ model: VRMModel, frames: Int = 90, shake: Float = 0.1) throws -> Swing {
        var result = Swing()
        for frame in 0..<frames {
            model.nodes[0].translation = [shake * sin(Float(frame) * 0.35), 1, 0]
            model.nodes[0].updateLocalMatrix()
            model.updateNodeTransforms()
            renderer.simulationDeltaTime = 1.0 / 60.0
            let commandBuffer = try XCTUnwrap(commandQueue.makeCommandBuffer())
            renderer.advanceSimulation(commandBuffer: commandBuffer)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            let snapshot = try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first)
            result.finalTravel = snapshot.tipDisplacementFromRest
            result.peakTravel = max(result.peakTravel, result.finalTravel)
            for segment in 0..<(snapshot.worldPositions.count - 1) {
                result.worstLengthError = max(
                    result.worstLengthError,
                    abs(snapshot.segmentLength(at: segment) - snapshot.restLengths[segment + 1]))
            }
        }
        return result
    }

    func testMultiJointChainStaysInsideTravelLimit() throws {
        for mode in [VRMSpringBoneIntegrationMode.vrm1Reference, .vrm1Fixed60] {
            for collider in [false, true] {
                let context = "\(mode) collider=\(collider)"
                let free = try makeCurvedChain(cap: nil, collider: collider)
                let freeRenderer = makeRenderer(mode)
                freeRenderer.loadModelWithoutWarmup(free)
                XCTAssertGreaterThan(try swing(freeRenderer, free).peakTravel, 0.15, context)

                for cap: Float in [0.01, 0.05] {
                    let model = try makeCurvedChain(cap: cap, collider: collider)
                    let renderer = makeRenderer(mode)
                    renderer.loadModelWithoutWarmup(model)
                    let result = try swing(renderer, model)
                    XCTAssertLessThanOrEqual(result.peakTravel, cap + 2e-4, context)
                    XCTAssertGreaterThan(result.peakTravel, cap * 0.95, "\(context): the full cap must be reachable")
                    XCTAssertLessThan(result.worstLengthError, 2e-4, context)
                }
            }
        }
    }

    func testTravelLimitHoldsOnAFastSwingingArm() throws {
        let cap: Float = 0.05
        for mode in [VRMSpringBoneIntegrationMode.vrm1Reference, .vrm1Fixed60] {
            for rate in [30.0, 60.0, 90.0] {
                let model = try makeCurvedChain(cap: cap, collider: true)
                let renderer = makeRenderer(mode)
                renderer.loadModelWithoutWarmup(model)
                let restTip = model.nodes[5].worldPosition - model.nodes[0].worldPosition
                var peak: Float = 0
                for frame in 0..<Int(rate) {
                    // Four full arm swings a second, through 140 degrees.
                    let phase = Float(Double(frame) / rate) * 8 * .pi
                    let arm = simd_quatf(angle: 1.2 * sin(phase), axis: simd_normalize([0.3, 0.1, 1]))
                    model.nodes[0].rotation = arm
                    model.nodes[0].translation = [0.4 * sin(phase), 1 - 0.4 * cos(phase), 0]
                    model.nodes[0].updateLocalMatrix()
                    model.updateNodeTransforms()
                    renderer.simulationDeltaTime = 1 / rate
                    let commandBuffer = try XCTUnwrap(commandQueue.makeCommandBuffer())
                    renderer.advanceSimulation(commandBuffer: commandBuffer)
                    commandBuffer.commit()
                    commandBuffer.waitUntilCompleted()
                    // Measure the drawn pose from where the arm would carry an unmoving chain.
                    let rest = model.nodes[0].worldPosition + arm.act(restTip)
                    peak = max(peak, simd_distance(model.nodes[5].worldPosition, rest))
                }
                XCTAssertLessThanOrEqual(peak, cap + 5e-4, "\(mode) at \(rate) fps")
                XCTAssertGreaterThan(peak, cap * 0.95, "\(mode) at \(rate) fps")
            }
        }
    }

    func testTravelLimitScalesWithAvatar() throws {
        let model = try makeCurvedChain(cap: 0.05, scale: 0.5)
        let renderer = makeRenderer()
        renderer.loadModelWithoutWarmup(model)
        let peak = try swing(renderer, model).peakTravel
        XCTAssertLessThanOrEqual(peak, 0.025 + 2e-4)
        XCTAssertGreaterThan(peak, 0.023)
    }

    func testAppLimitReplacesAuthoredTravelLimitAndRemovalRestoresIt() throws {
        let model = try makeCurvedChain(cap: 0.02)
        let renderer = makeRenderer()
        renderer.loadModelWithoutWarmup(model)
        XCTAssertLessThanOrEqual(try swing(renderer, model).peakTravel, 0.02 + 2e-4)

        // Eight degrees at every joint moves the end of this chain by 0.1 m at most.
        renderer.setSpringBoneTravelLimit(.angle(degrees: 8), forChainNamed: "Skirt")
        let loose = try swing(renderer, model).peakTravel
        XCTAssertGreaterThan(loose, 0.05, "A looser app limit must win")
        XCTAssertLessThan(loose, 0.105, "The app limit itself must hold")

        renderer.setSpringBoneTravelLimit(VRMSpringBoneChainTravelLimit(), forChainNamed: "Skirt")
        XCTAssertGreaterThan(try swing(renderer, model).peakTravel, 0.15, "An empty app limit removes the cap")

        renderer.setSpringBoneTravelLimit(nil, forChainNamed: "Skirt")
        XCTAssertLessThanOrEqual(try swing(renderer, model).peakTravel, 0.02 + 2e-4)
    }

    func testNamedAppLimitSkipsChainsTheSolverLeavesOut() throws {
        let model = try makeCurvedChain(cap: nil)
        model.humanoid?.humanBones.removeAll()
        var hair = VRMSpring(name: "Hair")
        hair.joints = [VRMSpringJoint(node: 1), VRMSpringJoint(node: 2)]
        var skirt = VRMSpring(name: "Skirt")
        skirt.joints = [VRMSpringJoint(node: 3), VRMSpringJoint(node: 4), VRMSpringJoint(node: 5)]
        model.springBone?.springs = [hair, skirt]
        let renderer = makeRenderer()
        renderer.loadModelWithoutWarmup(model)
        XCTAssertEqual(renderer.setSpringBoneTravelLimit(.angle(degrees: 5), forChainNamed: "Skirt"), [1])
        model.maxActiveHairSpringChains = 0
        XCTAssertEqual(renderer.setSpringBoneTravelLimit(.angle(degrees: 5), forChainNamed: "Skirt"), [0])
    }

    func testLockedJointsKeepTheChainRigid() throws {
        let model = try makeCurvedChain(cap: nil)
        for index in 0..<restLinks.count {
            model.springBone?.springs[0].joints[index].limit = .cone(angle: 0)
        }
        let renderer = makeRenderer()
        renderer.loadModelWithoutWarmup(model)
        XCTAssertLessThan(try swing(renderer, model).peakTravel, 1e-4)
    }

    // MARK: - Files

    private func springGLB(isAvatar: Bool, coneAngle: Float = 1.2, travelLimit: Float = 0.03) throws -> Data {
        let first = isAvatar ? 1 : 0
        let chain = """
        {"name":"Root","translation":[0,1.2,0],"children":[\(first + 1)]},
        {"name":"Mid","translation":[0,-0.1,0],"children":[\(first + 2)]},{"name":"Tip","translation":[0,-0.1,0]}
        """
        let limit = #""extensions":{"VRMC_springBone_limit":{"specVersion":"1.0","limit":{"cone":{"angle":\#(coneAngle)}}}}"#
        let tuning = #""stiffness":0.1,"gravityPower":2,"gravityDir":[1,0,0]"#
        let springs = """
        "VRMC_springBone":{"specVersion":"1.0","springs":[{"name":"Ribbon","joints":[
        {"node":\(first),\(tuning),\(limit)},{"node":\(first + 1),\(tuning),\(limit)},{"node":\(first + 2)}]}]}
        """
        let bones = VRMHumanoidBone.allCases.filter(\.isRequired).map { #""\#($0.rawValue)":{"node":0}"# }
        let avatar = """
        "VRMC_vrm":{"specVersion":"1.0","meta":{"name":"Test","authors":["Test"],
        "licenseUrl":"https://vrm.dev/licenses/1.0/"},"humanoid":{"humanBones":{\(bones.joined(separator: ","))}}},
        """
        let json = """
        {"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[\(isAvatar ? "0,1" : "0")]}],
        "nodes":[\(isAvatar ? #"{"name":"Body"},"# : "")\(chain)],
        "extensionsUsed":["VRMC_springBone","VRMC_springBone_limit"],
        "extensionsRequired":["VRMC_springBone_limit"],
        "extensions":{\(isAvatar ? avatar : "")\(springs)},
        "extras":{"springTravelLimits":{"schemaVersion":"1.0","chains":{"Ribbon":
        {"root":\(first),"tip":\(first + 2),"lengthM":0.2,"travelLimitM":\(travelLimit)}}}}}
        """
        var chunk = Data(json.utf8)
        while chunk.count % 4 != 0 { chunk.append(0x20) }
        var glb = Data()
        for word in [0x4654_6C67, 2, UInt32(20 + chunk.count), UInt32(chunk.count), 0x4E4F_534A] as [UInt32] {
            withUnsafeBytes(of: word.littleEndian) { glb.append(contentsOf: $0) }
        }
        return glb + chunk
    }

    func testAvatarFileAppliesLimitsAtLoad() async throws {
        let model = try await VRMModel.load(from: springGLB(isAvatar: true), device: device)
        let spring = try XCTUnwrap(model.springBone?.springs.first)
        XCTAssertEqual(spring.joints.map(\.limit), [.cone(angle: 1.2), .cone(angle: 1.2), nil])
        XCTAssertEqual(spring.tipTravelLimit?.maxDisplacementMeters, 0.03)
        XCTAssertEqual(model.loadDiagnostics, [])
        let renderer = makeRenderer()
        renderer.loadModelWithoutWarmup(model)
        let peak = try swing(renderer, model, shake: 0).peakTravel
        XCTAssertLessThanOrEqual(peak, 0.03 + 2e-4)
        XCTAssertGreaterThan(peak, 0.028)
    }

    func testJointLimitsFromFilesBindOnAvatarsAndCosmetics() async throws {
        let avatar = try await VRMModel.load(
            from: springGLB(isAvatar: true, coneAngle: 0.2, travelLimit: 0), device: device)
        let host = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        host.device = device
        host.updateNodeTransforms()
        let asset = try await VRMCosmeticAsset.load(
            from: springGLB(isAvatar: false, coneAngle: 0.2, travelLimit: 0), device: device)
        _ = try host.attach(asset, to: .head)
        for (model, nodes) in [(avatar, avatar.nodes), (host, try XCTUnwrap(host.attachments.first).nodes)] {
            let renderer = makeRenderer()
            renderer.loadModelWithoutWarmup(model)
            _ = try swing(renderer, model, shake: 0)
            let snapshot = try XCTUnwrap(renderer.latestSpringBoneSolverSnapshot.first)
            for segment in 0..<2 {
                XCTAssertEqual(snapshot.segmentSwingAngleRadians(at: segment), 0.2, accuracy: 2e-3)
            }
            let tip = try XCTUnwrap(nodes.first { $0.name == "Tip" })
            XCTAssertLessThan(simd_distance(tip.worldPosition, snapshot.worldPositions[2]), 1e-3)
        }
    }

    func testAttachedCosmeticKeepsItsLimits() async throws {
        let asset = try await VRMCosmeticAsset.load(from: springGLB(isAvatar: false), device: device)
        XCTAssertEqual(asset.loadDiagnostics, [])
        let host = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        host.device = device
        host.updateNodeTransforms()
        _ = try host.attach(asset, to: .head)
        XCTAssertEqual(host.attachments.first?.springBone?.springs.first?.joints.first?.limit, .cone(angle: 1.2))
        let renderer = makeRenderer()
        renderer.loadModelWithoutWarmup(host)
        let peak = try swing(renderer, host, shake: 0).peakTravel
        XCTAssertLessThanOrEqual(peak, 0.03 + 2e-4)
        XCTAssertGreaterThan(peak, 0.028)
    }
}
