//
// Copyright 2025 Arkavo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Regression for #377 — hair must not pierce the FRONT of the authored
/// chest/breast spheres. The discrete inside-sphere push-out is entry-blind: a
/// hair joint that tunnels in near the collarbone and drifts past the sphere
/// centre is ejected radially out the FRONT of the breast mesh. The fix (A′)
/// emits a synthetic SWEPT twin co-located with each authored chest/upperChest/
/// spine sphere; because synthetic colliders are the only group the compute path
/// sweeps, the twin clamps the fast tunnel-in at the entry surface before the
/// strand can settle inside and get lofted through the front.
///
/// The twins matter specifically at the OFFSET breast spheres (VRoid authors two
/// `J_Bip_C_UpperChest` spheres at ±x): the synthetic midline torso capsule
/// (`HairChestPenetrationTests`) covers the central trunk but NOT the breast
/// bulge, so that bulge only gets swept coverage from the twins.
///
/// Metric: oracle = the authored chest/upperChest/spine spheres (re-projected to
/// world each frame, the same math the GPU upload path uses). A (frame × non-root
/// hair joint) sample is a `deepInside` when the joint centre is MORE THAN 5 mm
/// inside an authored chest sphere — the settled-inside precursor to the visible
/// front-pierce. Contact non-vacuity includes the driving segment's `hitRadius`
/// (`d < s.r + hitRadius`), matching the collision kernel's inflated radius `R`.
@MainActor
final class HairChestFrontPierceTests: XCTestCase {

    private var device: MTLDevice!

    override func setUp() async throws {
        guard let d = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device not available")
        }
        device = d
    }

    private let penetrationMargin: Float = 0.005

    struct FrontPierceMeasurement {
        var totalSamples = 0
        var deepInside = 0                  // joint centre > 5 mm inside bare chest sphere
        var rawInside = 0                   // joint centre inside bare chest sphere (diagnostic)
        var surfaceContacts = 0             // joint surface touches sphere: d < s.r + hitRadius
        var worstDepth: Float = 0           // deepest joint-centre penetration into bare sphere (m)
        var worstInflatedDepth: Float = 0   // deepest penetration into inflated sphere s.r + hitRadius (m)
        var minBareClearance: Float = .greatestFiniteMagnitude // closest d - s.r (m)
        var segTotal = 0
        var segDeep = 0                     // strand SEGMENT spans an authored chest sphere >5 mm
        var segWorst: Float = 0             // deepest segment penetration (m)
        var syntheticCount = 0
        var breastTwinCount = 0
        var authoredChestSpheres = 0
        var hairJoints = 0
        var rate: Float { totalSamples > 0 ? Float(deepInside) / Float(totalSamples) : 0 }
        var segRate: Float { segTotal > 0 ? Float(segDeep) / Float(segTotal) : 0 }
    }

    /// Shortest distance from point `p` to segment [a,b].
    private func pointSegmentDistance(_ p: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
        let ab = b - a
        let len2 = simd_length_squared(ab)
        if len2 < 1e-12 { return simd_length(p - a) }
        let t = max(0, min(1, simd_dot(p - a, ab) / len2))
        return simd_length(p - (a + t * ab))
    }

    /// Authored chest/upperChest/spine (+ VRoid `*_Bust`/`*_Breast`) OUTSIDE
    /// spheres — the same predicate `SpringBoneBoneGeometry.breastTwinSpheres`
    /// twins. Returned in LOCAL space (node, offset, radius); world-projected per
    /// frame by the caller.
    private func authoredChestSpheres(model: VRMModel, humanoid: VRMHumanoid)
        -> [(node: Int, offset: SIMD3<Float>, radius: Float)] {
        let chestNodes = Set([VRMHumanoidBone.chest, .upperChest, .spine]
            .compactMap { humanoid.getBoneNode($0) })
        var out: [(node: Int, offset: SIMD3<Float>, radius: Float)] = []
        for c in model.springBone?.colliders ?? [] {
            guard c.node >= 0, c.node < model.nodes.count else { continue }
            let name = (model.nodes[c.node].name ?? "").lowercased()
            let isBust = name.contains("bust") || name.contains("breast")
            guard chestNodes.contains(c.node) || isBust else { continue }
            if case let .sphere(off, r) = c.shape { out.append((c.node, off, r)) }
        }
        return out
    }

    private func measureFrontPierce(
        modelFile: String, vrmaRelPath: String, augment: Bool
    ) async throws -> FrontPierceMeasurement {
        let modelPath = getTestModelPath(modelFile)
        let vrmaPath = getTestModelPath(vrmaRelPath)
        try requireFixture(modelPath, hint: modelFile)
        try requireFixture(vrmaPath, hint: vrmaRelPath)

        let model = try await VRMModel.load(
            from: URL(fileURLWithPath: modelPath), device: device,
            options: VRMLoadingOptions(augmentSpringBoneColliders: augment))
        let clip = try VRMAnimationLoader.loadVRMA(from: URL(fileURLWithPath: vrmaPath), model: model)
        let player = AnimationPlayer()
        player.load(clip)
        player.play()

        var config = RendererConfig()
        config.sampleCount = 1
        config.strict = .off
        config.synchronousSpringBone = true
        let renderer = VRMRenderer(device: device, config: config)
        renderer.loadModel(model)
        renderer.enableSpringBone = true
        renderer.springBoneQuality = .ultra
        renderer.viewMatrix = matrix_identity_float4x4
        renderer.projectionMatrix = matrix_identity_float4x4

        let humanoid = try XCTUnwrap(model.humanoid, "fixture must rig a humanoid")
        let springBone = try XCTUnwrap(model.springBone, "fixture must declare spring bones")

        let oracle = authoredChestSpheres(model: model, humanoid: humanoid)
        XCTAssertFalse(oracle.isEmpty, "\(modelFile) must author chest spheres for the #377 oracle")

        var hairJoints: [(node: Int, hitRadius: Float)] = []
        var hairSegments: [(a: Int, b: Int)] = []
        for spring in springBone.springs {
            guard let name = spring.name, name.lowercased().contains("hair") else { continue }
            for (i, joint) in spring.joints.enumerated() where i > 0 {
                // Per VRM 1.0, segment (i-1 -> i) reads hitRadius from parent joint i-1.
                let drivingHitRadius = spring.joints[i - 1].hitRadius
                hairJoints.append((joint.node, drivingHitRadius))
                hairSegments.append((spring.joints[i - 1].node, joint.node))
            }
        }
        XCTAssertGreaterThan(hairJoints.count, 0,
            "\(modelFile) must declare Hair spring chains with child joints")

        let colorDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 64, height: 64, mipmapped: false)
        colorDesc.usage = [.renderTarget, .shaderRead]; colorDesc.storageMode = .private
        let depthDesc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float, width: 64, height: 64, mipmapped: false)
        depthDesc.usage = .renderTarget; depthDesc.storageMode = .private
        guard let colorTex = device.makeTexture(descriptor: colorDesc),
              let depthTex = device.makeTexture(descriptor: depthDesc),
              let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not allocate Metal resources")
        }

        var m = FrontPierceMeasurement()
        m.syntheticCount = springBone.syntheticColliders.count
        m.breastTwinCount = SpringBoneBoneGeometry.breastTwinSpheres(humanoid: humanoid, model: model).count
        m.authoredChestSpheres = oracle.count
        m.hairJoints = hairJoints.count

        for _ in 0..<200 {
            player.update(deltaTime: 1.0 / 30.0, model: model)
            guard let cb = queue.makeCommandBuffer() else { break }
            let rpd = MTLRenderPassDescriptor()
            rpd.colorAttachments[0].texture = colorTex
            rpd.colorAttachments[0].loadAction = .clear
            rpd.colorAttachments[0].storeAction = .store
            rpd.depthAttachment.texture = depthTex
            rpd.depthAttachment.loadAction = .clear
            rpd.depthAttachment.clearDepth = 1.0
            rpd.depthAttachment.storeAction = .dontCare
            renderer.drawOffscreen(to: colorTex, depth: depthTex, commandBuffer: cb, renderPassDescriptor: rpd)
            cb.commit()
            while cb.status != .completed && cb.status != .error { await Task.yield() }

            // World-project the authored chest spheres this frame (node world
            // transform × local offset), the same math the upload path uses.
            var worldSpheres: [(center: SIMD3<Float>, r: Float)] = []
            for o in oracle {
                guard o.node < model.nodes.count else { continue }
                let node = model.nodes[o.node]
                let rot = SpringBoneBoneGeometry.upperLeft3x3(node.worldMatrix)
                worldSpheres.append((node.worldPosition + rot * o.offset, o.radius))
            }
            for hj in hairJoints {
                guard hj.node < model.nodes.count else { continue }
                let p = model.nodes[hj.node].worldPosition
                m.totalSamples += 1
                var contacted = false
                for s in worldSpheres {
                    let d = simd_length(p - s.center)
                    let bareClearance = d - s.r
                    if bareClearance < m.minBareClearance { m.minBareClearance = bareClearance }
                    let depth = -bareClearance        // >0 ⇒ centre inside bare sphere
                    if depth > 0 { m.rawInside += 1 }
                    if depth > penetrationMargin {
                        m.deepInside += 1
                        if depth > m.worstDepth { m.worstDepth = depth }
                    }
                    let inflatedDepth = (s.r + hj.hitRadius) - d
                    if inflatedDepth > 0 {
                        contacted = true
                        if inflatedDepth > m.worstInflatedDepth { m.worstInflatedDepth = inflatedDepth }
                    }
                }
                if contacted { m.surfaceContacts += 1 }
            }

            // Segment-spanning (#376 leading indicator): a strand SEGMENT can cut
            // the sphere while BOTH endpoint joints stay legal (outside). The
            // joint-centre metric above cannot see this; the twins' swept
            // entry-clamp cannot cure it either (it acts on joints, not segments).
            for seg in hairSegments {
                guard seg.a < model.nodes.count, seg.b < model.nodes.count else { continue }
                let pa = model.nodes[seg.a].worldPosition
                let pb = model.nodes[seg.b].worldPosition
                m.segTotal += 1
                for s in worldSpheres {
                    let depth = s.r - pointSegmentDistance(s.center, pa, pb)
                    if depth > penetrationMargin {
                        m.segDeep += 1
                        if depth > m.segWorst { m.segWorst = depth }
                    }
                }
            }
        }
        return m
    }

    private func makeSyntheticNode(
        index: Int, name: String, translation: SIMD3<Float>, parent: VRMNode?
    ) throws -> VRMNode {
        let json = """
        {"name":"\(name)","translation":[\(translation.x),\(translation.y),\(translation.z)],"rotation":[0,0,0,1],"scale":[1,1,1]}
        """
        let gltfNode = try JSONDecoder().decode(GLTFNode.self, from: Data(json.utf8))
        let node = VRMNode(index: index, gltfNode: gltfNode)
        if let parent {
            node.parent = parent
            parent.children.append(node)
        }
        return node
    }

    private enum SyntheticTwinMode {
        case augmentOn
        case augmentOff
        case twinsRemoved
        case twinsDiscreteOnly
    }

    private struct SyntheticSweepResult {
        var tipZRelative: Float
        var sweepPenetration: Float
        var syntheticCount: Int
        var breastTwinCount: Int
    }

    private func runSyntheticBreastTwinSweep(mode: SyntheticTwinMode) throws -> SyntheticSweepResult {
        let model = try VRMBuilder().setSkeleton(.defaultHumanoid).build()
        model.device = device
        let humanoid = try XCTUnwrap(model.humanoid)
        let upperChestIdx = try XCTUnwrap(humanoid.getBoneNode(.upperChest))
        let upperChestNode = model.nodes[upperChestIdx]
        for n in model.nodes where n.parent == nil { n.updateWorldTransform() }

        // Offset authored breast sphere on upperChest, clear of the midline torso capsule.
        let localOffset = SIMD3<Float>(0.12, 0.0, 0.0)
        let sphereRadius: Float = 0.03
        let hitRadius: Float = 0.005
        let sphereCenter = upperChestNode.worldPosition
            + SpringBoneBoneGeometry.upperLeft3x3(upperChestNode.worldMatrix) * localOffset

        let baseIndex = model.nodes.count
        let rootNode = try makeSyntheticNode(
            index: baseIndex, name: "HairRoot",
            translation: sphereCenter + SIMD3<Float>(0, 0.04, -0.045), parent: nil)
        let tipNode = try makeSyntheticNode(
            index: baseIndex + 1, name: "HairTip",
            translation: SIMD3<Float>(0, -0.04, 0), parent: rootNode)
        rootNode.updateWorldTransform()
        model.nodes.append(contentsOf: [rootNode, tipNode])

        var j0 = VRMSpringJoint(node: baseIndex)
        j0.stiffness = 1.0
        j0.dragForce = 0.0
        j0.gravityPower = 0.0
        j0.hitRadius = hitRadius
        let j1 = VRMSpringJoint(node: baseIndex + 1)

        var spring = VRMSpring(name: "Hair")
        spring.joints = [j0, j1]
        spring.colliderGroups = [0]

        let authoredSphere = VRMCollider(
            node: upperChestIdx, shape: .sphere(offset: localOffset, radius: sphereRadius))
        var springBone = VRMSpringBone()
        springBone.colliders = [authoredSphere]
        springBone.colliderGroups = [VRMColliderGroup(name: "UpperChest", colliders: [0])]
        springBone.springs = [spring]
        model.springBone = springBone

        let twins = SpringBoneBoneGeometry.breastTwinSpheres(humanoid: humanoid, model: model)
        let twinKeys = Set(twins.compactMap { collider -> String? in
            if case let .sphere(off, r) = collider.shape {
                return "\(collider.node):\(off.x),\(off.y),\(off.z):\(r)"
            }
            return nil
        })

        switch mode {
        case .augmentOn:
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: true)
        case .augmentOff:
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: false)
        case .twinsRemoved:
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: true)
            model.springBone?.syntheticColliders.removeAll { collider in
                if case let .sphere(off, r) = collider.shape {
                    return twinKeys.contains("\(collider.node):\(off.x),\(off.y),\(off.z):\(r)")
                }
                return false
            }
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)
        case .twinsDiscreteOnly:
            try model.initializeSpringBoneGPUSystem(device: device, augmentColliders: true)
            if var sb = model.springBone {
                sb.syntheticColliders.removeAll { collider in
                    if case let .sphere(off, r) = collider.shape {
                        return twinKeys.contains("\(collider.node):\(off.x),\(off.y),\(off.z):\(r)")
                    }
                    return false
                }
                let startIdx = sb.colliders.count
                sb.colliders.append(contentsOf: twins)
                let groupIdx = sb.colliderGroups.count
                sb.colliderGroups.append(
                    VRMColliderGroup(name: "DiscreteTwins", colliders: Array(startIdx..<sb.colliders.count)))
                sb.springs[0].colliderGroups.append(groupIdx)
                model.springBone = sb
            }
            try model.initializeSpringBoneGPUSystem(device: device, syntheticColliders: .keep)
        }

        let system = try SpringBoneComputeSystem(device: device)
        system.quality = .ultra
        try system.populateSpringBoneData(model: model)
        model.springBoneGlobalParams?.settlingFrames = 0
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("Could not allocate Metal command queue")
        }

        func stepSync(_ dt: TimeInterval) throws {
            let cb = try XCTUnwrap(queue.makeCommandBuffer())
            system.update(model: model, deltaTime: dt, commandBuffer: cb)
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        for _ in 0..<2 { try stepSync(1.0 / 120.0) }

        let currBuf = try XCTUnwrap(model.springBoneBuffers?.bonePosCurr)
        let prevTip = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)[1]

        // Drive the hair root across the offset breast sphere in one 120 Hz substep so the
        // predicted tip exits past R on the front (+z) side while sweeping through the sphere core.
        rootNode.translation = sphereCenter + SIMD3<Float>(0, 0.04, 0.085)
        rootNode.updateWorldTransform()
        try stepSync(1.0 / 120.0)

        let tipPos = currBuf.contents().bindMemory(to: SIMD3<Float>.self, capacity: 2)[1]
        let sweepDist = pointSegmentDistance(sphereCenter, prevTip, tipPos)
        return SyntheticSweepResult(
            tipZRelative: tipPos.z - sphereCenter.z,
            sweepPenetration: sphereRadius - sweepDist,
            syntheticCount: model.springBone?.syntheticColliders.count ?? 0,
            breastTwinCount: twins.count)
    }

    /// GATE: with augmentation ON, hair must stay OUT of the authored chest
    /// spheres — no joint centre and no strand segment more than 5 mm inside —
    /// during a fast greeting emote that drives front hair into surface contact
    /// with the chest spheres (`d < s.r + hitRadius`).
    ///
    /// Measured baseline (AvatarSample_A × Action_Greeting, 200 f, 4800 samples):
    ///   augment OFF: contact 459 (9.6%, worst inflated 8.0 mm, min bare +2.7 mm), joint 0.00%, segment 0.00%
    ///   augment ON : contact 6 (0.1%, worst inflated 3.9 mm, min bare +6.8 mm), joint 0.00%, segment 0.00%
    /// Since #516, augment OFF also yields 0.00% deep penetration on this clip;
    /// `testBreastTwinSweptClampCatchesDisabledTwinsAndDiscreteFallback` is the #377 discriminator.
    func testAugmentationKeepsHairOutOfAuthoredChestSpheres_A() async throws {
        let emote = "VRMA_Avatar_Mega_Pack/Action_Greeting.vrma"
        try requireFixture(getTestModelPath(emote), hint: emote)

        let on = try await measureFrontPierce(modelFile: testVRM10Filename, vrmaRelPath: emote, augment: true)
        let off = try await measureFrontPierce(modelFile: testVRM10Filename, vrmaRelPath: emote, augment: false)
        print(String(format: "[FrontPierce A greet] OFF joint=%.2f%%/seg=%.2f%% contact=%d (infWorst=%.1fmm minBare=%.1fmm)  ON joint=%.2f%%/seg=%.2f%% contact=%d (infWorst=%.1fmm minBare=%.1fmm) synth=%d twins=%d chest=%d",
            off.rate * 100, off.segRate * 100, off.surfaceContacts, off.worstInflatedDepth * 1000, off.minBareClearance * 1000,
            on.rate * 100, on.segRate * 100, on.surfaceContacts, on.worstInflatedDepth * 1000, on.minBareClearance * 1000,
            on.syntheticCount, on.breastTwinCount, on.authoredChestSpheres))

        XCTAssertGreaterThan(on.breastTwinCount, 0, "fixture must author chest spheres to twin")
        XCTAssertGreaterThan(on.surfaceContacts + off.surfaceContacts, 0,
            "greet emote must drive hair into surface contact with the chest spheres (d < s.r + hitRadius)")
        XCTAssertEqual(on.deepInside, 0,
            "augment ON: no hair joint may sit >5 mm inside an authored chest sphere (#377)")
        XCTAssertEqual(on.segDeep, 0,
            "augment ON: no hair segment may span an authored chest sphere >5 mm (#377)")
    }

    /// DISCRIMINATOR (#377): fixture-free end-to-end reproducer proving the
    /// synthetic SWEPT breast twin stops fast tunneling through an offset
    /// `upperChest` sphere and that disabling augmentation, removing the twins,
    /// or demoting the twins to the discrete-only authored group all reproduce
    /// deep front-pierce (>5 mm through the bare sphere core).
    func testBreastTwinSweptClampCatchesDisabledTwinsAndDiscreteFallback() throws {
        let on = try runSyntheticBreastTwinSweep(mode: .augmentOn)
        let off = try runSyntheticBreastTwinSweep(mode: .augmentOff)
        let noTwins = try runSyntheticBreastTwinSweep(mode: .twinsRemoved)
        let discrete = try runSyntheticBreastTwinSweep(mode: .twinsDiscreteOnly)

        XCTAssertEqual(on.breastTwinCount, 1, "authored upperChest sphere must emit one breast twin")
        XCTAssertGreaterThan(on.syntheticCount, noTwins.syntheticCount, "twinsRemoved must strip the breast twin")

        // Swept breast twin clamps the tip at the -z entry surface (zero bare-sphere penetration).
        XCTAssertLessThan(on.tipZRelative, -0.025,
            "augment ON: swept breast twin must clamp hair tip on the -z entry side (#377)")
        XCTAssertLessThanOrEqual(on.sweepPenetration, 0,
            "augment ON: swept motion must not cut into the bare chest sphere (#377)")

        // Without the twins or without the swept branch, the tip tunnels >5 mm deep through
        // the sphere core and emerges on the +z front side.
        for (label, res) in [("augment OFF", off), ("twins removed", noTwins), ("discrete-only twin", discrete)] {
            XCTAssertGreaterThan(res.sweepPenetration, penetrationMargin,
                "\(label): fast sweep must penetrate bare sphere >5 mm when swept twins are absent")
            XCTAssertGreaterThan(res.tipZRelative, 0.025,
                "\(label): tip must emerge on the +z front side when swept twins are absent")
        }
    }
}
