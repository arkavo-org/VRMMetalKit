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


import MetalKit
import MuseCore
import UIKit
import VRMMetalKit

/// Test scene for the AvatarMuse target. Use Muse's own model loader, draw loop and quality callback.
final class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?
    private typealias Quality = VRMConstants.SpringBoneQuality

    func scene(_ scene: UIScene, willConnectTo session: UISceneSession, options: UIScene.ConnectionOptions) {
        guard let scene = scene as? UIWindowScene else { return }
        let window = UIWindow(windowScene: scene)
        self.window = window
        let view = MTKView(frame: window.bounds, device: MTLCreateSystemDefaultDevice())
        view.isPaused = true
        let controller = UIViewController()
        controller.view = view
        window.rootViewController = controller
        window.makeKeyAndVisible()
        RenderingSettings.shared.avatarSource = .bundled(.female)
        guard let renderer = Renderer(metalKitView: view) else { fail("Renderer setup failed") }
        view.delegate = renderer
        Task { await run(renderer, view) }
    }

    private func fail(_ reason: String) -> Never {
        print("MUSE_PLAYBACK_FAIL \(reason)")
        exit(1)
    }

    private func run(_ renderer: Renderer, _ view: MTKView) async {
        for _ in 0..<600 where renderer.proceduralController == nil {
            try? await Task.sleep(for: .milliseconds(50))
        }
        guard renderer.proceduralController != nil, let vrm = renderer.vrmRenderer,
              let model = vrm.model, vrm.enableSpringBone else { fail("AvatarSample A failed to load") }
        // Muse starts its walk asynchronously after loading VRMA clips. Let it
        // finish owning the root before driving the repeatable movement probe.
        var entered = false
        for _ in 0..<900 {
            view.draw()
            try? await Task.sleep(for: .milliseconds(17))
            if renderer.proceduralController?.welcomeController.isEntranceActive == true {
                entered = true
            } else if entered {
                break
            }
        }
        guard entered, renderer.proceduralController?.welcomeController.isEntranceActive == false else {
            fail("Muse entrance did not finish")
        }
        print("MUSE_PLAYBACK_ENTRANCE complete")
        let manager = PhysicsQualityManager.shared
        let cases: [(ProcessInfo.ThermalState, Bool, Quality)] = [
            (.nominal, false, .ultra), (.fair, false, .high), (.serious, false, .medium),
            (.critical, false, .low), (.nominal, true, .low), (.nominal, false, .ultra)
        ]
        renderer.windStrength = 3
        renderer.windEnabled = true
        vrm.recordSpringBoneSolverTrace = true
        var total = 0
        for (state, lowPower, expected) in cases {
            manager.simulate(state, lowPower: lowPower)
            guard manager.currentQuality == expected, vrm.springBoneQuality == expected else {
                fail("Quality callback failed for \(state), low power \(lowPower)")
            }
            vrm.clearSpringBoneSolverTrace()
            let phase = model.springBoneGlobalParams?.windPhase ?? 0
            var moved = false
            for frame in 0..<90 {
                renderer.setModelPosition(SIMD3(Float(min(frame, 40)) * 0.005, 0, 0), rotationY: 0)
                if frame == 40 { renderer.applyPhysicsBraking() }
                view.draw()
                try? await Task.sleep(for: .milliseconds(17))
                guard let params = model.springBoneGlobalParams, params.windAmplitude == 60,
                      params.windPhase > phase else { fail("Wind did not advance") }
                if frame > 1 && frame < 40 && vrm.characterVelocity.x > 0 { moved = true }
                if frame >= 40 {
                    let braking = frame < 40 + AnimationTimingConfig.physicsBrakingFrames
                    let drag: Float = braking ? AnimationTimingConfig.physicsBrakingDragMultiplier : 1
                    guard params.dragMultiplier == drag else { fail("Brake or recovery failed at \(frame)") }
                }
            }
            try? await Task.sleep(for: .milliseconds(150))
            let samples = vrm.springBoneSolverTrace
            guard moved else { fail("No character velocity at \(expected)") }
            guard samples.count >= 30, samples.contains(where: { $0.substepsExecuted > 0 }) else {
                fail("Insufficient GPU steps at \(expected), received \(samples.count)")
            }
            for (i, sample) in samples.enumerated() {
                guard sample.quality == expected else { fail("Sample \(i) expected \(expected), got \(sample.quality)") }
                guard !sample.chains.isEmpty else { fail("Sample \(i) has no chains at \(expected)") }
                for chain in sample.chains where chain.worldPositions.isEmpty || !chain.tipDisplacementFromRest.isFinite {
                    fail("Invalid chain \(chain.chainIndex) in sample \(i) at \(expected)")
                }
            }
            total += samples.count
            print("MUSE_PLAYBACK_STAGE \(manager.qualityReason) \(expected) samples=\(samples.count)")
        }
        print("MUSE_PLAYBACK_PASS samples=\(total)")
        exit(0)
    }
}
