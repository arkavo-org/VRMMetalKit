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

/// Selects the collision-protection policy applied by the SpringBone solver,
/// independently of ``VRMSpringBoneIntegrationMode``.
///
/// Automatic selects enhanced protection at fixed 60 Hz and authored contacts
/// alone for raw frame deltas.
///
/// Select ``standard`` to evaluate authored `VRMC_springBone` colliders only
/// (disabling synthetic body colliders, swept continuous collision, skirt
/// ring-span chords, and segment contacts) without reloading the model.
///
/// Select ``enhanced`` to enable VRMMetalKit's collision protection layer in
/// addition to authored `VRMC_springBone` colliders. Models loaded with
/// `VRMLoadingOptions(augmentSpringBoneColliders: false)` keep their load-time
/// opt-out (no synthetic colliders are generated on demand) and log a one-time
/// diagnostic warning when evaluated under ``enhanced``.
///
/// Enhanced protection also accepts nearby body colliders when the renderer
/// joins a contact group. These are resolved discretely after authored contacts.
/// To keep hair and garment protection while excluding an internal deformation
/// chain or a fitted wearable hair lock, set ``VRMSpring/excludeSyntheticColliders``
/// before renderer warmup (or call
/// ``VRMModel/setSpringBoneExcludeSyntheticColliders(_:for:springNamed:)``
/// for attached hair cosmetics).
/// ```swift
/// model.springBone?.springs[tissueIndex].excludeSyntheticColliders = true
/// model.setSpringBoneExcludeSyntheticColliders(true, for: hairHandle, springNamed: "FrontLock")
/// ```
public enum VRMSpringBoneCollisionPolicy: String, Sendable, Equatable, Codable, CaseIterable {
    /// Resolve from the integration cadence.
    case automatic
    /// Evaluates authored `VRMC_springBone` colliders only.
    case standard
    /// Applies VRMMetalKit's enhanced collision protection alongside authored
    /// `VRMC_springBone` colliders.
    case enhanced

    /// Resolves ``automatic`` to a concrete policy (``standard`` or ``enhanced``)
    /// for `integrationMode`.
    public func resolved(for integrationMode: VRMSpringBoneIntegrationMode) -> VRMSpringBoneCollisionPolicy {
        switch self {
        case .automatic:
            switch integrationMode {
            case .vrm1Fixed60:
                return .enhanced
            case .vrm1Reference:
                return .standard
            }
        case .standard:
            return .standard
        case .enhanced:
            return .enhanced
        }
    }
}
