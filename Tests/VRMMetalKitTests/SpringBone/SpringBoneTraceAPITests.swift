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
import VRMMetalKit

final class SpringBoneTraceAPITests: XCTestCase {
    func testPublicBodyContactInitializerPreservesMeasurements() {
        let contact = VRMSpringBoneBodyContactTrace(
            colliderIndex: 3,
            timeOfImpact: 0.25,
            correctionDistance: 0.012,
            residualDepth: 0.004,
            fallbackReason: .enclosedLink
        )

        XCTAssertEqual(contact.colliderIndex, 3)
        XCTAssertEqual(contact.timeOfImpact, 0.25)
        XCTAssertEqual(contact.correctionDistance, 0.012)
        XCTAssertEqual(contact.residualDepth, 0.004)
        XCTAssertEqual(contact.fallbackReason, .enclosedLink)
        XCTAssertNil(contact.colliderNodeName)
        XCTAssertNil(contact.colliderShape)
        XCTAssertNil(contact.colliderRadius)
    }

    func testBodyContactMetadataAndWarmupDisplacementAPI() {
        let contact = VRMSpringBoneBodyContactTrace(
            colliderIndex: 7,
            timeOfImpact: 0.4,
            correctionDistance: 0.015,
            residualDepth: 0.0,
            fallbackReason: .none,
            colliderNodeName: "J_Bip_R_UpperArm",
            colliderShape: .sphere,
            colliderRadius: 0.068
        )
        let displacement = VRMSpringBoneWarmupDisplacement(
            chainIndex: 2,
            chainName: "FrontLock",
            sourceIsHost: false,
            segmentIndex: 1,
            firstStepDisplacement: 0.018,
            settledDisplacement: 0.016,
            primaryBodyContact: contact
        )
        XCTAssertEqual(displacement.chainIndex, 2)
        XCTAssertEqual(displacement.chainName, "FrontLock")
        XCTAssertFalse(displacement.sourceIsHost)
        XCTAssertEqual(displacement.segmentIndex, 1)
        XCTAssertEqual(displacement.primaryBodyContact?.colliderNodeName, "J_Bip_R_UpperArm")
        XCTAssertEqual(displacement.primaryBodyContact?.colliderShape, .sphere)
        XCTAssertEqual(displacement.primaryBodyContact?.colliderRadius, 0.068)
    }

    func testLocomotionAirflowCurveAndModeDefaults() {
        let airflow = VRMSpringBoneLocomotionAirflow.default
        XCTAssertEqual(VRMSpringBoneLocomotionAirflowMode.automatic.parameters, airflow)
        XCTAssertNil(VRMSpringBoneLocomotionAirflowMode.disabled.parameters)
        XCTAssertEqual(airflow.meanForce(forSpeed: 0.0), 0.0)
        XCTAssertEqual(airflow.meanForce(forSpeed: 0.8), 0.0)
        let walkForce = airflow.meanForce(forSpeed: 1.3)
        let runForce = airflow.meanForce(forSpeed: 4.1)
        XCTAssertLessThan(walkForce, 0.05, "Walk airflow must remain gentle")
        XCTAssertGreaterThan(runForce, 0.70, "Run airflow must be lively")
        XCTAssertLessThan(runForce, 1.05, "Run airflow must not over-pin long braids")
        XCTAssertLessThanOrEqual(airflow.meanForce(forSpeed: 50.0), airflow.maxForce)

        // maxForce <= 0 or non-finite must produce zero airflow instead of uncapped force.
        var zeroCap = airflow
        zeroCap.maxForce = 0
        XCTAssertEqual(zeroCap.meanForce(forSpeed: 4.1), 0)
        zeroCap.maxForce = -1
        XCTAssertEqual(zeroCap.meanForce(forSpeed: 4.1), 0)
        zeroCap.maxForce = .nan
        XCTAssertEqual(zeroCap.meanForce(forSpeed: 4.1), 0)

        // VRMSpringBoneLocomotionAirflowMode Codable round-trip.
        let modes: [VRMSpringBoneLocomotionAirflowMode] = [.disabled, .automatic, .custom(airflow)]
        let data = try? JSONEncoder().encode(modes)
        let decoded = data.flatMap { try? JSONDecoder().decode([VRMSpringBoneLocomotionAirflowMode].self, from: $0) }
        XCTAssertEqual(decoded, modes)
        XCTAssertEqual(VRMSpringBoneBodyContactTrace.ColliderShape.plane.rawValue, "plane")
    }
}
