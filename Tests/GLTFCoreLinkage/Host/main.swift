// Copyright 2026 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import AppKit
import PreviewClient

func previewImage() throws -> String? {
    let json = #"{"asset":{"version":"2.0"},"images":[{"uri":"albedo.png"}]}"#
    return try previewImageURI(in: Data(json.utf8))
}

NSApplication.shared.run()
