// Copyright 2026 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import Foundation
import GLTFCore
import VRMMetalKit

public func previewImageURI(in data: Data) throws -> String? {
    let document = try JSONDecoder().decode(GLTFDocument.self, from: data)
    let images: [GLTFImage] = document.images ?? []
    return images.first?.uri
}
