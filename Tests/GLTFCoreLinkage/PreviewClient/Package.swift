// swift-tools-version: 6.3
// Copyright 2026 Arkavo Inc. and contributors
// Licensed under the Apache License, Version 2.0

import PackageDescription

let package = Package(
    name: "PreviewClient",
    platforms: [.macOS(.v26)],
    products: [.library(name: "PreviewClient", targets: ["PreviewClient"])],
    dependencies: [.package(name: "VRMMetalKit", path: "../../..")],
    targets: [
        .target(name: "PreviewClient", dependencies: [
            .product(name: "VRMMetalKit", package: "VRMMetalKit"),
            .product(name: "GLTFCore", package: "VRMMetalKit")
        ])
    ]
)
