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
    }
}
