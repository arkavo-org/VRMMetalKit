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

import XCTest
import Metal
import simd
@testable import VRMMetalKit

/// Synthetic avatars for editor tests: a humanoid stub with a rigged body card
/// and a lock of hair on its own skin and spring chain, all facing +Z.
enum EditorFixture {
    struct InjectedFailure: Error {}

    enum NodeIndex {
        static let hips = 0, head = 1, hair0 = 2, hair1 = 3, hair2 = 4, bodyMesh = 5, hairMesh = 6
    }
    static let bodyMesh = 0
    static let hairMesh = 1
    static let bodyMaterial = 0
    static let hairMaterial = 1

    static func device() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal device unavailable") }
        return device
    }

    /// Skips where the GPU cannot pick.
    @MainActor
    static func viewport(device: MTLDevice) throws -> VRMEditorViewport {
        #if !targetEnvironment(simulator)
        guard VRMSurfacePicker.isSupported(device) else { throw XCTSkip("No barycentric coordinates") }
        #endif
        return try VRMEditorViewport(device: device, colorPixelFormat: .rgba8Unorm)
    }

    /// Grid of `columns` x `rows` quads in the XY plane at `z`, facing +Z.
    /// UV (0,0) is the top-left corner, as in glTF.
    static func card(
        center: SIMD2<Float>,
        size: SIMD2<Float>,
        z: Float,
        columns: Int = 1,
        rows: Int = 1,
        joints: (SIMD2<Float>) -> (SIMD4<UInt32>, SIMD4<Float>) = { _ in ([0, 0, 0, 0], [1, 0, 0, 0]) }
    ) -> (vertices: [VRMVertex], indices: [UInt16]) {
        var vertices: [VRMVertex] = []
        for row in 0...rows {
            for column in 0...columns {
                let uv = SIMD2<Float>(Float(column) / Float(columns), Float(row) / Float(rows))
                let position = SIMD3<Float>(
                    center.x + (uv.x - 0.5) * size.x, center.y + (0.5 - uv.y) * size.y, z)
                let (joint, weight) = joints(uv)
                vertices.append(VRMVertex(
                    position: position, normal: [0, 0, 1], texCoord: uv, joints: joint, weights: weight))
            }
        }
        var indices: [UInt16] = []
        let stride = columns + 1
        for row in 0..<rows {
            for column in 0..<columns {
                let a = UInt16(row * stride + column), b = a + 1
                let c = a + UInt16(stride), d = c + 1
                indices += [a, c, b, b, c, d]
            }
        }
        return (vertices, indices)
    }

    /// UV sphere with outward normals, weighted to joint 0.
    static func sphere(center: SIMD3<Float>, radius: Float, segments: Int = 24) -> (vertices: [VRMVertex], indices: [UInt16]) {
        var vertices: [VRMVertex] = []
        let rings = segments / 2
        for ring in 0...rings {
            for segment in 0...segments {
                let uv = SIMD2<Float>(Float(segment) / Float(segments), Float(ring) / Float(rings))
                let theta = uv.x * 2 * .pi, phi = uv.y * .pi
                let normal = SIMD3<Float>(sin(phi) * sin(theta), cos(phi), sin(phi) * cos(theta))
                vertices.append(VRMVertex(
                    position: center + normal * radius, normal: normal, texCoord: uv,
                    joints: [0, 0, 0, 0], weights: [1, 0, 0, 0]))
            }
        }
        var indices: [UInt16] = []
        let stride = segments + 1
        for ring in 0..<rings {
            for segment in 0..<segments {
                let a = UInt16(ring * stride + segment), b = a + 1
                let c = a + UInt16(stride), d = c + 1
                indices += [a, c, b, b, c, d]
            }
        }
        return (vertices, indices)
    }

    static func primitive(
        _ geometry: (vertices: [VRMVertex], indices: [UInt16]),
        material: Int,
        skinned: Bool,
        device: MTLDevice
    ) -> VRMPrimitive {
        let primitive = VRMPrimitive()
        primitive.materialIndex = material
        primitive.hasNormals = true
        primitive.hasTexCoords = true
        primitive.hasJoints = skinned
        primitive.hasWeights = skinned
        primitive.uploadVertices(geometry.vertices, device: device)
        primitive.uploadIndices(geometry.indices, device: device)
        primitive.localMin = geometry.vertices.reduce(SIMD3<Float>(repeating: .infinity)) { simd_min($0, $1.position) }
        primitive.localMax = geometry.vertices.reduce(SIMD3<Float>(repeating: -.infinity)) { simd_max($0, $1.position) }
        if skinned {
            primitive.requiredPaletteSize = Int(geometry.vertices.map { $0.joints.max() }.max() ?? 0) + 1
        }
        return primitive
    }

    static func material(_ name: String, color: SIMD4<Float>) -> VRMMaterial {
        let material = VRMMaterial(name: name)
        material.baseColorFactor = color
        let mtoon = VRMMToonMaterial()
        mtoon.shadeColorFactor = [color.x, color.y, color.z] * 0.6
        material.mtoon = mtoon
        return material
    }

    /// Solid straight-alpha RGBA8 image.
    static func rgba(_ color: SIMD4<UInt8>, side: Int = 4) -> Data {
        var data = Data(capacity: side * side * 4)
        for _ in 0..<(side * side) { data.append(contentsOf: [color.x, color.y, color.z, color.w]) }
        return data
    }

    static func texture(_ color: SIMD4<UInt8>, name: String, device: MTLDevice) throws -> VRMTexture {
        try VRMTexture.makeRGBA8(data: rgba(color), width: 4, height: 4, mipmapped: false, name: name, device: device)
    }

    /// Body card on a 2-joint skin, hair lock on a separate 3-joint skin with a spring chain.
    static func makeAvatar(device: MTLDevice, spring: Bool = true, hairRows: Int = 2) throws -> VRMModel {
        let hips = VRMNode(index: NodeIndex.hips, name: "Hips", translation: [0, 0.9, 0])
        let head = VRMNode(index: NodeIndex.head, name: "Head", translation: [0, 0.5, 0])
        let hair0 = VRMNode(index: NodeIndex.hair0, name: "Hair_0", translation: [0, 0.1, 0.1])
        let hair1 = VRMNode(index: NodeIndex.hair1, name: "Hair_1", translation: [0, -0.15, 0])
        let hair2 = VRMNode(index: NodeIndex.hair2, name: "Hair_2", translation: [0, -0.15, 0])
        let bodyNode = VRMNode(index: NodeIndex.bodyMesh, name: "BodyMesh", mesh: bodyMesh, skin: 0)
        let hairNode = VRMNode(index: NodeIndex.hairMesh, name: "HairMesh", mesh: hairMesh, skin: 1)
        for (child, parent) in [(head, hips), (hair0, head), (hair1, hair0), (hair2, hair1)] {
            child.parent = parent
            parent.children.append(child)
        }
        hips.updateWorldTransform()

        let body = VRMMesh(name: "Body")
        body.primitives = [primitive(
            card(center: [0, 1.0], size: [0.8, 1.2], z: 0, columns: 2, rows: 4) { uv in
                ([0, 1, 0, 0], [uv.y, 1 - uv.y, 0, 0])
            }, material: bodyMaterial, skinned: true, device: device)]

        let hair = VRMMesh(name: "Hair")
        hair.primitives = [primitive(
            card(center: [0, 1.35], size: [0.2, 0.3], z: 0.1, columns: 1, rows: hairRows) { uv in
                uv.y < 0.5
                    ? ([0, 1, 0, 0], [1 - uv.y * 2, uv.y * 2, 0, 0])
                    : ([1, 2, 0, 0], [2 - uv.y * 2, uv.y * 2 - 1, 0, 0])
            }, material: hairMaterial, skinned: true, device: device)]

        func skin(_ name: String, _ joints: [VRMNode]) -> VRMSkin {
            let skin = VRMSkin(name: name)
            skin.joints = joints
            skin.inverseBindMatrices = joints.map { simd_inverse($0.worldMatrix) }
            return skin
        }

        let humanoid = VRMHumanoid()
        humanoid.humanBones[.hips] = VRMHumanoid.VRMHumanBone(node: NodeIndex.hips)
        humanoid.humanBones[.head] = VRMHumanoid.VRMHumanBone(node: NodeIndex.head)

        let textures = [
            try texture([255, 255, 255, 255], name: "body", device: device),
            try texture([255, 255, 255, 255], name: "hair", device: device),
        ]
        let bodyMat = material("Body", color: [0.8, 0.6, 0.5, 1])
        bodyMat.baseColorTexture = textures[0]
        let hairMat = material("Hair", color: [0.4, 0.2, 0.1, 1])
        hairMat.baseColorTexture = textures[1]

        let expressions = VRMExpressions()
        for preset in [VRMExpressionPreset.happy, .blink] { expressions.preset[preset] = VRMExpression(preset: preset) }
        expressions.custom["smirk"] = VRMExpression(name: "smirk")

        return try VRMModel.make(
            meta: VRMMeta(licenseUrl: "https://vrm.dev/licenses/1.0/"),
            humanoid: humanoid,
            nodes: [hips, head, hair0, hair1, hair2, bodyNode, hairNode],
            meshes: [body, hair],
            materials: [bodyMat, hairMat],
            textures: textures,
            skins: [skin("BodySkin", [hips, head]), skin("HairSkin", [hair0, hair1, hair2])],
            expressions: expressions,
            springBone: spring ? hairSpring() : nil,
            device: device,
            augmentSpringBoneColliders: false)
    }

    /// Adds a rigid mesh drawn by its own node, in front of the body card.
    @discardableResult
    static func add(
        _ name: String, _ geometry: (vertices: [VRMVertex], indices: [UInt16]), material: VRMMaterial,
        morph: ((VRMVertex) -> SIMD3<Float>)? = nil, to model: VRMModel, device: MTLDevice
    ) throws -> VRMSurfaceSelection {
        let primitive = primitive(geometry, material: model.materials.count, skinned: false, device: device)
        if let morph {
            var target = VRMMorphTarget(name: "morph")
            target.positionDeltas = geometry.vertices.map(morph)
            primitive.morphTargets = [target]
            primitive.createMorphTargetBuffers(device: device)
        }
        let mesh = VRMMesh(name: name)
        mesh.primitives = [primitive]
        let node = VRMNode(index: model.nodes.count, name: name, mesh: model.meshes.count)
        node.updateWorldTransform()
        let selection = VRMSurfaceSelection(model: model, node: node.index, mesh: model.meshes.count, primitive: 0)
        model.materials.append(material)
        model.meshes.append(mesh)
        model.nodes.append(node)
        try model.edit { $0.markTopologyModified() }
        return selection
    }

    /// Eyelash strip with a fringe cut into its texture, lowered 0.1 m by the blink expression.
    static func addEyelash(to model: VRMModel, device: MTLDevice) throws -> VRMSurfaceSelection {
        var data = Data()
        for _ in 0..<4 { for x in 0..<4 { data.append(contentsOf: [255, 255, 255, x % 2 == 0 ? 255 : 0]) } }
        let lash = material("Eyelash", color: [0.1, 0.05, 0.05, 1])
        lash.baseColorTexture = try VRMTexture.makeRGBA8(
            data: data, width: 4, height: 4, mipmapped: false, name: "lash", device: device)
        lash.alphaMode = .mask
        lash.alphaCutoff = 0.5
        let selection = try add(
            "Eyelash", card(center: [-0.25, 1.2], size: [0.2, 0.04], z: 0.02), material: lash,
            morph: { _ in [0, -0.1, 0] }, to: model, device: device)
        model.expressions?.preset[.blink]?.morphTargetBinds = [
            VRMMorphTargetBind(node: selection.node, index: 0, weight: 1, meshIndex: selection.mesh),
        ]
        return selection
    }

    static func hairSpring(stiffness: Float = 1) -> VRMSpringBone {
        var spring = VRMSpring(name: "Hair")
        spring.joints = [NodeIndex.hair0, NodeIndex.hair1, NodeIndex.hair2].map { index in
            var joint = VRMSpringJoint(node: index)
            joint.stiffness = stiffness
            joint.gravityPower = 0.2
            joint.gravityDir = [0, -1, 0]
            joint.dragForce = 0.4
            joint.hitRadius = 0.01
            return joint
        }
        var springBone = VRMSpringBone()
        springBone.springs = [spring]
        return springBone
    }

    /// Renderer with a front orthographic camera covering `height` metres around `center`.
    static func makeRenderer(
        _ model: VRMModel,
        device: MTLDevice,
        config: RendererConfig = RendererConfig(synchronousSpringBone: true),
        center: SIMD2<Float> = [0, 1],
        height: Float = 2
    ) -> VRMRenderer {
        var config = config
        config.colorPixelFormat = .rgba8Unorm
        let renderer = VRMRenderer(device: device, config: config)
        renderer.enableSpringBone = model.springBone != nil
        renderer.loadModel(model)
        renderer.simulationDeltaTime = 1.0 / 60.0
        renderer.useOrthographic = true
        renderer.orthoSize = height
        renderer.viewMatrix = RenderTestSupport.makeLookAt(
            eye: [center.x, center.y, 5], center: [center.x, center.y, 0], up: [0, 1, 0])
        renderer.projectionMatrix = renderer.makeProjectionMatrix(aspectRatio: 1)
        renderer.setLight(0, direction: [0, 0, -1], color: [1, 1, 1], intensity: 1)
        renderer.disableLight(1)
        renderer.disableLight(2)
        renderer.setAmbientColor([0.2, 0.2, 0.2])
        return renderer
    }

    @MainActor
    static func render(_ renderer: VRMRenderer, device: MTLDevice, size: Int = 128) throws -> [UInt8] {
        try RenderTestSupport.renderFrame(
            renderer: renderer, device: device, size: size, pixelFormat: .rgba8Unorm,
            clearColor: MTLClearColor(red: 0, green: 0, blue: 1, alpha: 1))
    }

    static func pixel(_ bytes: [UInt8], _ x: Int, _ y: Int, size: Int = 128) -> SIMD4<UInt8> {
        let i = (y * size + x) * 4
        return [bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]
    }
}

/// Every revision counter a renderer keys its caches on.
struct RevisionSnapshot: Equatable {
    var topology, material, visibility, skinLayout, skinContent, physics, geometry: UInt64

    init(_ model: VRMModel) {
        topology = model.topologyRevision
        material = model.materialRevision
        visibility = model.visibilityRevision
        skinLayout = model.skinLayoutRevision
        skinContent = model.skinContentRevision
        physics = model.physicsRevision
        geometry = model.geometryRevision
    }
}
