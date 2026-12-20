// Copyright 2026 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import XCTest
@testable import LinkHost

final class LinkTests: XCTestCase {
    func testDecodeThroughStaticClient() throws {
        XCTAssertEqual(try previewImage(), "albedo.png")
    }
}
